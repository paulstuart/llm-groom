package scanner

import (
	"context"
	"fmt"
	"net/http"
	"strings"
	"time"

	"github.com/paulstuart/llm-groom/internal/canonical"
	"github.com/paulstuart/llm-groom/internal/lemonade"
	"github.com/paulstuart/llm-groom/internal/model"
)

// LemonadeScanner queries an optional local Lemonade Server API for downloaded/hosted models.
type LemonadeScanner struct {
	BaseURL    string
	HTTPClient *http.Client
	Normalizer *canonical.Normalizer
}

func (s *LemonadeScanner) Name() string       { return "lemonade" }
func (s *LemonadeScanner) SourceType() string { return model.SourceLemonade }

func (s *LemonadeScanner) Scan(ctx context.Context) ([]model.LocalModel, error) {
	if s.BaseURL == "" {
		return nil, nil
	}
	norm := s.Normalizer
	if norm == nil {
		norm = canonical.New(nil)
	}

	client := lemonade.New(s.BaseURL)
	if s.HTTPClient != nil {
		client.HTTPClient = s.HTTPClient
	}

	items, err := client.ListModels(ctx)
	if err != nil {
		return nil, fmt.Errorf("query lemonade server: %w", err)
	}

	// Best-effort health check to record which models are currently loaded in memory.
	loaded := map[string]bool{}
	if health, err := client.Health(ctx); err == nil && health != nil {
		loaded = health.LoadedModelIDs()
	}

	now := time.Now().UTC()
	host := strings.TrimPrefix(strings.TrimPrefix(strings.TrimRight(s.BaseURL, "/"), "http://"), "https://")
	var out []model.LocalModel
	for _, item := range items {
		if item.Downloaded != nil && !*item.Downloaded {
			continue
		}
		repoID := ""
		variant := item.ID
		if item.Checkpoint != "" {
			// Lemonade checkpoints look like "org/repo:QUANT" or "org/repo:file.gguf" or "org/repo".
			cp := item.Checkpoint
			if idx := strings.IndexByte(cp, ':'); idx > 0 {
				repoID = cp[:idx]
				variant = cp[idx+1:]
			} else {
				repoID = cp
			}
		}

		meta := norm.NormalizePair(repoID, item.ID)
		if meta.QuantLevel == "" && variant != "" {
			if q := norm.Parse(variant).QuantLevel; q != "" {
				meta.QuantLevel = q
			}
		}

		sizeBytes := item.SizeBytes
		if sizeBytes == 0 && item.SizeGB > 0 {
			sizeBytes = int64(item.SizeGB * 1024 * 1024 * 1024)
		}

		var lastUsed *time.Time
		if loaded[item.ID] {
			ts := now
			lastUsed = &ts
		}

		virtualPath := fmt.Sprintf("lemonade://%s/%s", host, item.ID)
		out = append(out, model.LocalModel{
			ID:           ModelID(model.SourceLemonade, virtualPath),
			SourceType:   model.SourceLemonade,
			Path:         virtualPath,
			RepoID:       repoID,
			Filename:     item.ID,
			CanonicalID:  meta.CanonicalID,
			QuantLevel:   meta.QuantLevel,
			SizeBytes:    sizeBytes,
			LastUsedAt:   lastUsed,
			DiscoveredAt: now,
		})
	}
	return out, nil
}
