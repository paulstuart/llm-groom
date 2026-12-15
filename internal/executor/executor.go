package executor

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"net/http"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"time"

	"github.com/paulstuart/llm-groom/internal/canonical"
	"github.com/paulstuart/llm-groom/internal/config"
	"github.com/paulstuart/llm-groom/internal/db"
	"github.com/paulstuart/llm-groom/internal/lemonade"
	"github.com/paulstuart/llm-groom/internal/model"
	"github.com/paulstuart/llm-groom/internal/scanner"
)

// ProgressFunc receives download progress updates.
type ProgressFunc func(filename string, written, total int64)

// LemonadeRuntime is the optional subset of lemonade-server operations used during apply.
type LemonadeRuntime interface {
	Pull(ctx context.Context, req lemonade.PullRequest) error
	Unload(ctx context.Context, modelName string) error
	Delete(ctx context.Context, modelName string) error
}

// Executor applies grooming plans safely: verifies disk space, downloads & verifies first,
// then soft-deletes (with HF-cache blob awareness) or unregisters old models.
type Executor struct {
	Config        *config.Config
	Store         *db.Store
	HTTPClient    *http.Client
	Lemonade      LemonadeRuntime // Optional; nil when lemonade-server integration is disabled
	HFToken       string
	Normalizer    *canonical.Normalizer
	Progress      ProgressFunc
	SkipDiskCheck bool
}

// ApplySummary summarizes the result of executing a GroomPlan.
type ApplySummary struct {
	Downloaded int
	Trashed    int
	Skipped    int
	Errors     int
	BytesAdded int64
	BytesFreed int64
}

var reShardFile = regexp.MustCompile(`(?i)^(.+)-(\d{4,5})-of-(\d{4,5})\.gguf$`)

// Apply executes downloads/pulls first, then executes trash/delete actions only for models
// whose replacement succeeded (or that have no replacement dependency).
func (e *Executor) Apply(ctx context.Context, plan *model.GroomPlan) (*ApplySummary, error) {
	if plan == nil {
		return nil, errors.New("plan is nil")
	}

	// Pre-flight disk space check for direct disk downloads.
	if !e.SkipDiskCheck && e.Config != nil && e.Config.Storage.DownloadDir != "" {
		var diskNeeded int64
		for _, act := range plan.Actions {
			if (act.Action == model.ActionDownload || act.Action == model.ActionDownloadForEval) && act.Runtime != model.SourceLemonade {
				if len(act.Files) > 0 {
					for _, f := range act.Files {
						diskNeeded += f.SizeBytes
					}
				} else {
					diskNeeded += act.SizeBytes
				}
			}
		}
		if diskNeeded > 0 {
			if avail, err := AvailableBytes(e.Config.Storage.DownloadDir); err == nil && avail > 0 {
				if uint64(diskNeeded) > avail {
					return nil, fmt.Errorf("insufficient disk space in %s: need %d bytes, only %d bytes available",
						e.Config.Storage.DownloadDir, diskNeeded, avail)
				}
			}
		}
	}

	summary := &ApplySummary{}
	failedReplacements := make(map[string]bool)

	// Phase 1: Downloads / Pulls first.
	for _, act := range plan.Actions {
		if act.Action != model.ActionDownload && act.Action != model.ActionDownloadForEval {
			continue
		}

		if act.Runtime == model.SourceLemonade {
			if err := e.pullViaLemonade(ctx, plan.PlanID, act); err != nil {
				summary.Errors++
				failedReplacements[act.CanonicalID] = true
				e.log(ctx, plan.PlanID, string(act.Action), act.RuntimeModelID, act.SizeBytes, "error", err.Error())
				continue
			}
			summary.Downloaded++
			summary.BytesAdded += act.SizeBytes
			e.log(ctx, plan.PlanID, string(act.Action), act.RuntimeModelID, act.SizeBytes, "ok", fmt.Sprintf("pulled via lemonade (%s)", act.Checkpoint))
			continue
		}

		files := actionDownloadFiles(act)
		if len(files) == 0 {
			summary.Skipped++
			e.log(ctx, plan.PlanID, string(act.Action), act.TargetPath, act.SizeBytes, "skip", "missing download_url or target_path")
			if act.CanonicalID != "" {
				failedReplacements[act.CanonicalID] = true
			}
			continue
		}

		written, err := e.downloadAllFiles(ctx, files)
		if err != nil {
			summary.Errors++
			failedReplacements[act.CanonicalID] = true
			e.log(ctx, plan.PlanID, string(act.Action), files[0].TargetPath, written, "error", err.Error())
			continue
		}

		summary.Downloaded++
		summary.BytesAdded += written
		e.log(ctx, plan.PlanID, string(act.Action), files[0].TargetPath, written, "ok", fmt.Sprintf("downloaded %s (%d file(s))", act.QuantLevel, len(files)))

		if e.Store != nil {
			now := time.Now().UTC()
			norm := e.Normalizer
			if norm == nil {
				norm = canonical.New(nil)
			}
			primaryPath := files[0].TargetPath
			meta := norm.NormalizePair(act.RepoID, filepath.Base(primaryPath))
			canonID := act.CanonicalID
			if canonID == "" {
				canonID = meta.CanonicalID
			}
			_ = e.Store.UpsertLocalModel(ctx, model.LocalModel{
				ID:           scanner.ModelID(model.SourceDirectory, primaryPath),
				SourceType:   model.SourceDirectory,
				Path:         primaryPath,
				RepoID:       act.RepoID,
				Filename:     filepath.Base(primaryPath),
				CanonicalID:  canonID,
				QuantLevel:   act.QuantLevel,
				SizeBytes:    written,
				LastUsedAt:   &now,
				DiscoveredAt: now,
			})
		}
	}

	// Phase 2: Soft-deletes (trash) or Lemonade deletes only after verified downloads.
	for _, act := range plan.Actions {
		if act.Action != model.ActionTrash && act.Action != model.ActionDelete {
			continue
		}
		if act.ReplacesID != "" && failedReplacements[act.ReplacesID] {
			summary.Skipped++
			e.log(ctx, plan.PlanID, string(act.Action), act.TargetPath, act.SizeBytes, "skip", fmt.Sprintf("skipped because replacement %s failed", act.ReplacesID))
			continue
		}

		// Lemonade-managed deletion: unload first, then delete via Lemonade API.
		if act.Runtime == model.SourceLemonade && act.RuntimeModelID != "" {
			if e.Lemonade == nil {
				summary.Errors++
				e.log(ctx, plan.PlanID, string(act.Action), act.RuntimeModelID, act.SizeBytes, "error", "lemonade-server client not configured")
				continue
			}
			_ = e.Lemonade.Unload(ctx, act.RuntimeModelID)
			if err := e.Lemonade.Delete(ctx, act.RuntimeModelID); err != nil {
				summary.Errors++
				e.log(ctx, plan.PlanID, string(act.Action), act.RuntimeModelID, act.SizeBytes, "error", err.Error())
				continue
			}
			summary.Trashed++
			summary.BytesFreed += act.SizeBytes
			e.log(ctx, plan.PlanID, string(act.Action), act.RuntimeModelID, act.SizeBytes, "ok", "deleted via lemonade-server: "+act.Reason)
			if e.Store != nil && act.TargetPath != "" {
				_ = e.Store.DeleteLocalModelByPath(ctx, act.TargetPath)
			}
			continue
		}

		// If Lemonade is configured and knows about this disk model (e.g. via extra_models_dir),
		// best-effort unload it before moving the file to trash.
		if e.Lemonade != nil && act.RuntimeModelID != "" {
			_ = e.Lemonade.Unload(ctx, act.RuntimeModelID)
		}

		var err error
		if act.Action == model.ActionTrash {
			_, err = MoveToTrash(act.TargetPath, e.Config.Storage.TrashDir)
		} else {
			for _, p := range expandShardPaths(act.TargetPath) {
				if rErr := os.Remove(p); rErr != nil && !errors.Is(rErr, os.ErrNotExist) {
					err = rErr
					break
				}
			}
		}
		if err != nil {
			summary.Errors++
			e.log(ctx, plan.PlanID, string(act.Action), act.TargetPath, act.SizeBytes, "error", err.Error())
			continue
		}

		summary.Trashed++
		summary.BytesFreed += act.SizeBytes
		e.log(ctx, plan.PlanID, string(act.Action), act.TargetPath, act.SizeBytes, "ok", act.Reason)
		if e.Store != nil {
			_ = e.Store.DeleteLocalModelByPath(ctx, act.TargetPath)
		}
	}

	if e.Store != nil && summary.Errors == 0 {
		_ = e.Store.UpdatePlanStatus(ctx, plan.PlanID, model.PlanApplied)
	}
	if summary.Errors > 0 {
		return summary, fmt.Errorf("plan %s completed with %d error(s)", plan.PlanID, summary.Errors)
	}
	return summary, nil
}

func actionDownloadFiles(act model.PlanAction) []model.PlanFile {
	if len(act.Files) > 0 {
		out := make([]model.PlanFile, 0, len(act.Files))
		for _, f := range act.Files {
			if f.DownloadURL != "" && f.TargetPath != "" {
				out = append(out, f)
			}
		}
		return out
	}
	if act.DownloadURL != "" && act.TargetPath != "" {
		return []model.PlanFile{{
			Filename:       act.Filename,
			DownloadURL:    act.DownloadURL,
			TargetPath:     act.TargetPath,
			ExpectedSHA256: act.ExpectedSHA256,
			SizeBytes:      act.SizeBytes,
		}}
	}
	return nil
}

// downloadAllFiles downloads and SHA-256 verifies every file to .part before promoting all files atomically.
func (e *Executor) downloadAllFiles(ctx context.Context, files []model.PlanFile) (int64, error) {
	partPaths := make([]string, 0, len(files))
	var totalWritten int64
	for _, f := range files {
		partPath, written, err := e.downloadPartWithResume(ctx, f)
		totalWritten += written
		if err != nil {
			return totalWritten, err
		}
		partPaths = append(partPaths, partPath)
	}

	var finalBytes int64
	for i, f := range files {
		if err := os.Rename(partPaths[i], f.TargetPath); err != nil {
			return finalBytes, fmt.Errorf("rename %s -> %s: %w", partPaths[i], f.TargetPath, err)
		}
		if fi, err := os.Stat(f.TargetPath); err == nil {
			finalBytes += fi.Size()
		} else {
			finalBytes += f.SizeBytes
		}
	}
	return finalBytes, nil
}

func (e *Executor) pullViaLemonade(ctx context.Context, _ string, act model.PlanAction) error {
	if e.Lemonade == nil {
		return errors.New("lemonade-server client not configured")
	}
	if act.RuntimeModelID == "" || act.Checkpoint == "" {
		return errors.New("lemonade pull requires runtime_model_id and checkpoint")
	}
	recipe := act.Recipe
	if recipe == "" {
		recipe = "llamacpp"
	}
	if err := e.Lemonade.Pull(ctx, lemonade.PullRequest{
		ModelName:  act.RuntimeModelID,
		Checkpoint: act.Checkpoint,
		Recipe:     recipe,
	}); err != nil {
		return fmt.Errorf("lemonade pull %s: %w", act.RuntimeModelID, err)
	}
	if e.Store != nil {
		now := time.Now().UTC()
		base := "localhost:13305"
		if e.Config != nil && e.Config.Lemonade.BaseURL != "" {
			base = strings.TrimPrefix(strings.TrimPrefix(strings.TrimRight(e.Config.Lemonade.BaseURL, "/"), "http://"), "https://")
		}
		virtualPath := fmt.Sprintf("lemonade://%s/%s", base, act.RuntimeModelID)
		_ = e.Store.UpsertLocalModel(ctx, model.LocalModel{
			ID:           scanner.ModelID(model.SourceLemonade, virtualPath),
			SourceType:   model.SourceLemonade,
			Path:         virtualPath,
			RepoID:       act.RepoID,
			Filename:     act.RuntimeModelID,
			CanonicalID:  act.CanonicalID,
			QuantLevel:   act.QuantLevel,
			SizeBytes:    act.SizeBytes,
			LastUsedAt:   &now,
			DiscoveredAt: now,
		})
	}
	return nil
}

func (e *Executor) downloadPartWithResume(ctx context.Context, f model.PlanFile) (string, int64, error) {
	target := f.TargetPath
	if err := os.MkdirAll(filepath.Dir(target), 0o755); err != nil {
		return "", 0, fmt.Errorf("mkdir %s: %w", filepath.Dir(target), err)
	}

	partPath := target + ".part"
	var offset int64
	if fi, err := os.Stat(partPath); err == nil {
		offset = fi.Size()
	}

	client := e.HTTPClient
	if client == nil {
		client = &http.Client{Timeout: 0}
	}

	req, err := http.NewRequestWithContext(ctx, http.MethodGet, f.DownloadURL, nil)
	if err != nil {
		return "", 0, err
	}
	if e.HFToken != "" {
		req.Header.Set("Authorization", "Bearer "+e.HFToken)
	}
	if offset > 0 {
		req.Header.Set("Range", fmt.Sprintf("bytes=%d-", offset))
	}

	resp, err := client.Do(req)
	if err != nil {
		return "", 0, fmt.Errorf("download %s: %w", f.DownloadURL, err)
	}
	defer func() { _ = resp.Body.Close() }()

	var outFile *os.File
	var totalBytes int64

	switch resp.StatusCode {
	case http.StatusPartialContent:
		outFile, err = os.OpenFile(partPath, os.O_WRONLY|os.O_APPEND, 0o644)
		if err != nil {
			return "", 0, err
		}
		if resp.ContentLength > 0 {
			totalBytes = offset + resp.ContentLength
		}
	case http.StatusOK:
		offset = 0
		outFile, err = os.OpenFile(partPath, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o644)
		if err != nil {
			return "", 0, err
		}
		totalBytes = resp.ContentLength
	case http.StatusRequestedRangeNotSatisfiable:
		if fi, statErr := os.Stat(partPath); statErr == nil {
			totalBytes = fi.Size()
		}
	default:
		return "", 0, fmt.Errorf("download %s returned HTTP %d", f.DownloadURL, resp.StatusCode)
	}

	if totalBytes <= 0 && f.SizeBytes > 0 {
		totalBytes = f.SizeBytes
	}

	written := offset
	if outFile != nil {
		buf := make([]byte, 256*1024)
		for {
			n, readErr := resp.Body.Read(buf)
			if n > 0 {
				if _, wErr := outFile.Write(buf[:n]); wErr != nil {
					_ = outFile.Close()
					return "", written, wErr
				}
				written += int64(n)
				if e.Progress != nil {
					e.Progress(filepath.Base(target), written, totalBytes)
				}
			}
			if errors.Is(readErr, io.EOF) {
				break
			}
			if readErr != nil {
				_ = outFile.Close()
				return "", written, readErr
			}
		}
		if err := outFile.Sync(); err != nil {
			_ = outFile.Close()
			return "", written, err
		}
		if err := outFile.Close(); err != nil {
			return "", written, err
		}
	}

	if f.ExpectedSHA256 != "" {
		actual, err := fileSHA256(partPath)
		if err != nil {
			return "", written, fmt.Errorf("hash %s: %w", partPath, err)
		}
		if !strings.EqualFold(actual, f.ExpectedSHA256) {
			_ = os.Remove(partPath)
			return "", written, fmt.Errorf("sha256 mismatch for %s: got %s, want %s", filepath.Base(target), actual, f.ExpectedSHA256)
		}
	}

	return partPath, written, nil
}

// MoveToTrash soft-deletes srcPath (and any sibling split GGUF shards) into trashDir.
// For Hugging Face Hub cache snapshot symlinks pointing into blobs/<sha256>, it removes the symlink
// and moves the underlying blob into trashDir when no other snapshot references that blob.
func MoveToTrash(srcPath, trashDir string) (string, error) {
	if trashDir == "" {
		return "", errors.New("trash_dir is not configured")
	}
	if _, err := os.Lstat(srcPath); err != nil {
		return "", fmt.Errorf("stat %s: %w", srcPath, err)
	}
	if err := os.MkdirAll(trashDir, 0o755); err != nil {
		return "", fmt.Errorf("create trash_dir %s: %w", trashDir, err)
	}

	stamp := time.Now().UTC().Format("20060102-150405")
	paths := expandShardPaths(srcPath)
	var lastDest string

	for _, p := range paths {
		dest, err := moveSinglePathToTrash(p, trashDir, stamp)
		if err != nil {
			return lastDest, err
		}
		if dest != "" {
			lastDest = dest
		}
	}
	return lastDest, nil
}

func moveSinglePathToTrash(srcPath, trashDir, stamp string) (string, error) {
	lfi, err := os.Lstat(srcPath)
	if err != nil {
		return "", fmt.Errorf("lstat %s: %w", srcPath, err)
	}

	// HF cache blob-aware trashing for snapshot symlinks.
	if lfi.Mode()&os.ModeSymlink != 0 {
		resolved, rErr := filepath.EvalSymlinks(srcPath)
		if rErr == nil {
			resolved = filepath.Clean(resolved)
			blobsDir := filepath.Dir(resolved)
			if filepath.Base(blobsDir) == "blobs" {
				repoDir := filepath.Dir(blobsDir)
				snapshotsDir := filepath.Join(repoDir, "snapshots")
				if fi, sErr := os.Stat(snapshotsDir); sErr == nil && fi.IsDir() {
					// Remove the snapshot symlink first, then check if any other snapshot references the blob.
					if err := os.Remove(srcPath); err != nil {
						return "", fmt.Errorf("remove hf symlink %s: %w", srcPath, err)
					}
					if isBlobReferencedInSnapshots(snapshotsDir, resolved) {
						return "", nil
					}
					return relocateFileToTrash(resolved, filepath.Base(srcPath), trashDir, stamp)
				}
			}
		}
	}

	return relocateFileToTrash(srcPath, filepath.Base(srcPath), trashDir, stamp)
}

func relocateFileToTrash(actualPath, displayName, trashDir, stamp string) (string, error) {
	dest := filepath.Join(trashDir, fmt.Sprintf("%s_%s", stamp, displayName))
	if err := os.Rename(actualPath, dest); err != nil {
		if err := copyFile(actualPath, dest); err != nil {
			return "", fmt.Errorf("copy to trash %s: %w", dest, err)
		}
		if err := os.Remove(actualPath); err != nil {
			return "", fmt.Errorf("remove original %s after copy: %w", actualPath, err)
		}
	}
	now := time.Now()
	_ = os.Chtimes(dest, now, now)
	return dest, nil
}

func isBlobReferencedInSnapshots(snapshotsDir, blobPath string) bool {
	found := false
	_ = filepath.WalkDir(snapshotsDir, func(p string, d fs.DirEntry, err error) error {
		if err != nil || d.IsDir() || found {
			return nil
		}
		resolved, rErr := filepath.EvalSymlinks(p)
		if rErr == nil && filepath.Clean(resolved) == blobPath {
			found = true
			return filepath.SkipAll
		}
		return nil
	})
	return found
}

// expandShardPaths returns all sibling GGUF shard paths in the same directory if srcPath is a split shard.
func expandShardPaths(srcPath string) []string {
	base := filepath.Base(srcPath)
	m := reShardFile.FindStringSubmatch(base)
	if len(m) != 4 {
		return []string{srcPath}
	}
	prefix := strings.ToLower(m[1])
	total := m[3]
	dir := filepath.Dir(srcPath)

	entries, err := os.ReadDir(dir)
	if err != nil {
		return []string{srcPath}
	}

	var matched []string
	for _, entry := range entries {
		if entry.IsDir() {
			continue
		}
		em := reShardFile.FindStringSubmatch(entry.Name())
		if len(em) == 4 && strings.ToLower(em[1]) == prefix && em[3] == total {
			matched = append(matched, filepath.Join(dir, entry.Name()))
		}
	}
	if len(matched) == 0 {
		return []string{srcPath}
	}
	return matched
}

// PurgeResult summarizes files permanently deleted from trash_dir.
type PurgeResult struct {
	FilesRemoved int
	BytesFreed   int64
	RemovedPaths []string
}

// Purge permanently deletes files in trashDir older than retentionDays.
func Purge(trashDir string, retentionDays int, dryRun bool, now time.Time) (*PurgeResult, error) {
	res := &PurgeResult{}
	if trashDir == "" {
		return res, nil
	}
	entries, err := os.ReadDir(trashDir)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return res, nil
		}
		return nil, err
	}

	cutoff := now.Add(-time.Duration(retentionDays) * 24 * time.Hour)
	for _, entry := range entries {
		if entry.IsDir() {
			continue
		}
		fullPath := filepath.Join(trashDir, entry.Name())
		fi, err := entry.Info()
		if err != nil {
			continue
		}
		if fi.ModTime().Before(cutoff) {
			if !dryRun {
				if err := os.Remove(fullPath); err != nil {
					return res, fmt.Errorf("remove %s: %w", fullPath, err)
				}
			}
			res.FilesRemoved++
			res.BytesFreed += fi.Size()
			res.RemovedPaths = append(res.RemovedPaths, fullPath)
		}
	}
	return res, nil
}

func (e *Executor) log(ctx context.Context, planID, action, target string, size int64, result, detail string) {
	if e.Store == nil {
		return
	}
	_ = e.Store.InsertExecutionLog(ctx, model.ExecutionLogEntry{
		PlanID:     planID,
		Action:     action,
		TargetPath: target,
		SizeBytes:  size,
		Result:     result,
		Detail:     detail,
		ExecutedAt: time.Now().UTC(),
	})
}

func fileSHA256(path string) (string, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer func() { _ = f.Close() }()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return "", err
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

func copyFile(src, dst string) error {
	in, err := os.Open(src)
	if err != nil {
		return err
	}
	defer func() { _ = in.Close() }()

	out, err := os.OpenFile(dst, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o644)
	if err != nil {
		return err
	}
	if _, err := io.Copy(out, in); err != nil {
		_ = out.Close()
		_ = os.Remove(dst)
		return err
	}
	if err := out.Sync(); err != nil {
		_ = out.Close()
		return err
	}
	return out.Close()
}
