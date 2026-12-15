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

// DirectoryScanner scans one or more local directories for GGUF model files.
type DirectoryScanner struct {
	Dirs       []string
	IgnoreDirs []string
	Normalizer *canonical.Normalizer
}

func (s *DirectoryScanner) Name() string       { return "directory" }
func (s *DirectoryScanner) SourceType() string { return model.SourceDirectory }

type shardGroup struct {
	primary    model.LocalModel
	shardIndex int
}

func (s *DirectoryScanner) Scan(ctx context.Context) ([]model.LocalModel, error) {
	norm := s.Normalizer
	if norm == nil {
		norm = canonical.New(nil)
	}

	ignoreSet := make(map[string]struct{}, len(s.IgnoreDirs))
	for _, d := range s.IgnoreDirs {
		if d != "" {
			ignoreSet[filepath.Clean(d)] = struct{}{}
		}
	}

	now := time.Now().UTC()
	seenPaths := make(map[string]struct{})
	groups := make(map[string]*shardGroup)
	var singles []model.LocalModel

	for _, root := range s.Dirs {
		if root == "" {
			continue
		}
		root = filepath.Clean(root)
		info, err := os.Stat(root)
		if err != nil {
			if errors.Is(err, os.ErrNotExist) {
				continue
			}
			return nil, err
		}
		if !info.IsDir() {
			continue
		}

		err = filepath.WalkDir(root, func(path string, d fs.DirEntry, walkErr error) error {
			if walkErr != nil {
				return nil // skip unreadable entries gracefully
			}
			select {
			case <-ctx.Done():
				return ctx.Err()
			default:
			}

			cleanPath := filepath.Clean(path)
			if d.IsDir() {
				if _, ignored := ignoreSet[cleanPath]; ignored {
					return filepath.SkipDir
				}
				if d.Name() == ".trash" || strings.HasPrefix(d.Name(), ".git") {
					return filepath.SkipDir
				}
				return nil
			}

			if !IsModelFile(d.Name()) {
				return nil
			}
			if _, dup := seenPaths[cleanPath]; dup {
				return nil
			}
			seenPaths[cleanPath] = struct{}{}

			fi, err := d.Info()
			if err != nil {
				return nil
			}
			// Follow symlinks to measure actual file bytes.
			size := fi.Size()
			modTime := fi.ModTime().UTC()
			if fi.Mode()&os.ModeSymlink != 0 {
				if targetInfo, err := os.Stat(cleanPath); err == nil {
					size = targetInfo.Size()
					modTime = targetInfo.ModTime().UTC()
				}
			}

			meta := norm.Parse(d.Name())
			m := model.LocalModel{
				ID:           ModelID(model.SourceDirectory, cleanPath),
				SourceType:   model.SourceDirectory,
				Path:         cleanPath,
				Filename:     d.Name(),
				CanonicalID:  meta.CanonicalID,
				QuantLevel:   meta.QuantLevel,
				SizeBytes:    size,
				LastUsedAt:   &modTime,
				DiscoveredAt: now,
			}

			// Group split GGUF shards in the same directory so size and inventory count accurately.
			if meta.ShardTotal > 1 {
				groupKey := filepath.Dir(cleanPath) + "|" + meta.CanonicalID + "|" + meta.QuantLevel
				g, ok := groups[groupKey]
				if !ok {
					groups[groupKey] = &shardGroup{primary: m, shardIndex: meta.ShardIndex}
				} else {
					g.primary.SizeBytes += m.SizeBytes
					if meta.ShardIndex > 0 && (g.shardIndex == 0 || meta.ShardIndex < g.shardIndex) {
						// Prefer shard 00001 as the primary entry path/filename.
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
