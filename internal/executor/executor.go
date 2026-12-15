package executor

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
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

// Executor applies grooming plans safely: downloads & verifies first, then soft-deletes or unregisters old models.
type Executor struct {
	Config     *config.Config
	Store      *db.Store
	HTTPClient *http.Client
	Lemonade   LemonadeRuntime // Optional; nil when lemonade-server integration is disabled
	HFToken    string
	Normalizer *canonical.Normalizer
	Progress   ProgressFunc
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

// Apply executes downloads/pulls first, then executes trash/delete actions only for models
// whose replacement succeeded (or that have no replacement dependency).
func (e *Executor) Apply(ctx context.Context, plan *model.GroomPlan) (*ApplySummary, error) {
	if plan == nil {
		return nil, errors.New("plan is nil")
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

		if act.DownloadURL == "" || act.TargetPath == "" {
			summary.Skipped++
			e.log(ctx, plan.PlanID, string(act.Action), act.TargetPath, act.SizeBytes, "skip", "missing download_url or target_path")
			if act.CanonicalID != "" {
				failedReplacements[act.CanonicalID] = true
			}
			continue
		}

		written, err := e.downloadWithResume(ctx, act)
		if err != nil {
			summary.Errors++
			failedReplacements[act.CanonicalID] = true
			e.log(ctx, plan.PlanID, string(act.Action), act.TargetPath, written, "error", err.Error())
			continue
		}

		summary.Downloaded++
		summary.BytesAdded += written
		e.log(ctx, plan.PlanID, string(act.Action), act.TargetPath, written, "ok", fmt.Sprintf("downloaded %s", act.QuantLevel))

		if e.Store != nil {
			now := time.Now().UTC()
			norm := e.Normalizer
			if norm == nil {
				norm = canonical.New(nil)
			}
			meta := norm.NormalizePair(act.RepoID, act.Filename)
			canonID := act.CanonicalID
			if canonID == "" {
				canonID = meta.CanonicalID
			}
			_ = e.Store.UpsertLocalModel(ctx, model.LocalModel{
				ID:           scanner.ModelID(model.SourceDirectory, act.TargetPath),
				SourceType:   model.SourceDirectory,
				Path:         act.TargetPath,
				RepoID:       act.RepoID,
				Filename:     filepath.Base(act.TargetPath),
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
			err = os.Remove(act.TargetPath)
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

func (e *Executor) downloadWithResume(ctx context.Context, act model.PlanAction) (int64, error) {
	target := act.TargetPath
	if err := os.MkdirAll(filepath.Dir(target), 0o755); err != nil {
		return 0, fmt.Errorf("mkdir %s: %w", filepath.Dir(target), err)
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

	req, err := http.NewRequestWithContext(ctx, http.MethodGet, act.DownloadURL, nil)
	if err != nil {
		return 0, err
	}
	if e.HFToken != "" {
		req.Header.Set("Authorization", "Bearer "+e.HFToken)
	}
	if offset > 0 {
		req.Header.Set("Range", fmt.Sprintf("bytes=%d-", offset))
	}

	resp, err := client.Do(req)
	if err != nil {
		return 0, fmt.Errorf("download %s: %w", act.DownloadURL, err)
	}
	defer func() { _ = resp.Body.Close() }()

	var outFile *os.File
	var totalBytes int64

	switch resp.StatusCode {
	case http.StatusPartialContent:
		outFile, err = os.OpenFile(partPath, os.O_WRONLY|os.O_APPEND, 0o644)
		if err != nil {
			return 0, err
		}
		if resp.ContentLength > 0 {
			totalBytes = offset + resp.ContentLength
		}
	case http.StatusOK:
		offset = 0
		outFile, err = os.OpenFile(partPath, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o644)
		if err != nil {
			return 0, err
		}
		totalBytes = resp.ContentLength
	case http.StatusRequestedRangeNotSatisfiable:
		if fi, statErr := os.Stat(partPath); statErr == nil {
			totalBytes = fi.Size()
		}
	default:
		return 0, fmt.Errorf("download %s returned HTTP %d", act.DownloadURL, resp.StatusCode)
	}

	if totalBytes <= 0 && act.SizeBytes > 0 {
		totalBytes = act.SizeBytes
	}

	if outFile != nil {
		written := offset
		buf := make([]byte, 256*1024)
		for {
			n, readErr := resp.Body.Read(buf)
			if n > 0 {
				if _, wErr := outFile.Write(buf[:n]); wErr != nil {
					_ = outFile.Close()
					return written, wErr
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
				return written, readErr
			}
		}
		if err := outFile.Sync(); err != nil {
			_ = outFile.Close()
			return written, err
		}
		if err := outFile.Close(); err != nil {
			return written, err
		}
	}

	if act.ExpectedSHA256 != "" {
		actual, err := fileSHA256(partPath)
		if err != nil {
			return 0, fmt.Errorf("hash %s: %w", partPath, err)
		}
		if !strings.EqualFold(actual, act.ExpectedSHA256) {
			_ = os.Remove(partPath)
			return 0, fmt.Errorf("sha256 mismatch for %s: got %s, want %s", filepath.Base(target), actual, act.ExpectedSHA256)
		}
	}

	if err := os.Rename(partPath, target); err != nil {
		return 0, fmt.Errorf("rename %s -> %s: %w", partPath, target, err)
	}

	fi, err := os.Stat(target)
	if err != nil {
		return act.SizeBytes, nil
	}
	return fi.Size(), nil
}

// MoveToTrash soft-deletes srcPath into trashDir, falling back to copy+remove across filesystems.
func MoveToTrash(srcPath, trashDir string) (string, error) {
	if trashDir == "" {
		return "", errors.New("trash_dir is not configured")
	}
	if _, err := os.Stat(srcPath); err != nil {
		return "", fmt.Errorf("stat %s: %w", srcPath, err)
	}
	if err := os.MkdirAll(trashDir, 0o755); err != nil {
		return "", fmt.Errorf("create trash_dir %s: %w", trashDir, err)
	}

	stamp := time.Now().UTC().Format("20060102-150405")
	dest := filepath.Join(trashDir, fmt.Sprintf("%s_%s", stamp, filepath.Base(srcPath)))

	if err := os.Rename(srcPath, dest); err != nil {
		if err := copyFile(srcPath, dest); err != nil {
			return "", fmt.Errorf("copy to trash %s: %w", dest, err)
		}
		if err := os.Remove(srcPath); err != nil {
			return "", fmt.Errorf("remove original %s after copy: %w", srcPath, err)
		}
	}

	now := time.Now()
	_ = os.Chtimes(dest, now, now)
	return dest, nil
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
