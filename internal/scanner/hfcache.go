package scanner

import (
	"context"
	"errors"
	"io/fs"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"

	"github.com/paulstuart/llm-groom/internal/canonical"
	"github.com/paulstuart/llm-groom/internal/model"
)

// HFCacheScanner inspects a Hugging Face Hub cache directory (~/.cache/huggingface/hub)
// for cached GGUF models, resolving snapshot symlinks and deduplicating shared blobs.
type HFCacheScanner struct {
	CacheDir   string
	Normalizer *canonical.Normalizer
}

func (s *HFCacheScanner) Name() string       { return "hf_cache" }
func (s *HFCacheScanner) SourceType() string { return model.SourceHFCache }

func (s *HFCacheScanner) Scan(ctx context.Context) ([]model.LocalModel, error) {
	if s.CacheDir == "" {
		return nil, nil
	}
	norm := s.Normalizer
	if norm == nil {
		norm = canonical.New(nil)
	}

	entries, err := os.ReadDir(s.CacheDir)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return nil, nil
		}
		return nil, err
	}

	now := time.Now().UTC()
	seenBlobs := make(map[string]struct{})
	groups := make(map[string]*shardGroup)
	var singles []model.LocalModel

	for _, entry := range entries {
		select {
		case <-ctx.Done():
			return nil, ctx.Err()
		default:
		}
		if !entry.IsDir() || !strings.HasPrefix(entry.Name(), "models--") {
			continue
		}

		repoID := parseHFRepoDirName(entry.Name())
		snapshotsDir := filepath.Join(s.CacheDir, entry.Name(), "snapshots")
		if _, err := os.Stat(snapshotsDir); err != nil {
			continue
		}

		err := filepath.WalkDir(snapshotsDir, func(path string, d fs.DirEntry, walkErr error) error {
			if walkErr != nil || d.IsDir() {
				return nil
			}
			if !IsModelFile(d.Name()) {
				return nil
			}

			resolved, err := filepath.EvalSymlinks(path)
			if err != nil {
				resolved = path
			}
			resolved = filepath.Clean(resolved)

			// Deduplicate identical blob targets across multiple snapshots.
			if _, dup := seenBlobs[resolved]; dup {
				return nil
			}
			seenBlobs[resolved] = struct{}{}

			fi, err := os.Stat(resolved)
			if err != nil {
				return nil
			}
			modTime := fi.ModTime().UTC()
			meta := norm.NormalizePair(repoID, d.Name())

			m := model.LocalModel{
				ID:           ModelID(model.SourceHFCache, resolved),
				SourceType:   model.SourceHFCache,
				Path:         path,
				RepoID:       repoID,
				Filename:     d.Name(),
				CanonicalID:  meta.CanonicalID,
				QuantLevel:   meta.QuantLevel,
				SizeBytes:    fi.Size(),
				LastUsedAt:   &modTime,
				DiscoveredAt: now,
			}

			if meta.ShardTotal > 1 {
				groupKey := repoID + "|" + meta.CanonicalID + "|" + meta.QuantLevel
				g, ok := groups[groupKey]
				if !ok {
					groups[groupKey] = &shardGroup{primary: m, shardIndex: meta.ShardIndex}
				} else {
					g.primary.SizeBytes += m.SizeBytes
					if meta.ShardIndex > 0 && (g.shardIndex == 0 || meta.ShardIndex < g.shardIndex) {
						totalSize := g.primary.SizeBytes
						g.primary = m
						g.primary.SizeBytes = totalSize
						g.shardIndex = meta.ShardIndex
					}
				}
				return nil
			}

			singles = append(singles, m)
			return nil
		})
		if err != nil {
			return nil, err
		}
	}

	out := make([]model.LocalModel, 0, len(singles)+len(groups))
	out = append(out, singles...)
	for _, g := range groups {
		out = append(out, g.primary)
	}
	sort.Slice(out, func(i, j int) bool {
		return out[i].Path < out[j].Path
	})
	return out, nil
}

// parseHFRepoDirName converts "models--bartowski--Qwen2.5-Coder-32B-Instruct-GGUF"
// into "bartowski/Qwen2.5-Coder-32B-Instruct-GGUF".
func parseHFRepoDirName(dirName string) string {
	trimmed := strings.TrimPrefix(dirName, "models--")
	parts := strings.SplitN(trimmed, "--", 2)
	if len(parts) == 2 {
		return parts[0] + "/" + parts[1]
	}
	return trimmed
}
