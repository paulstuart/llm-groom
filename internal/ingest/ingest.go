package ingest

import (
	"context"
	"strings"

	"github.com/paulstuart/llm-groom/internal/canonical"
	"github.com/paulstuart/llm-groom/internal/model"
)

// Ingestor fetches benchmark ranking records from a single upstream or local source.
type Ingestor interface {
	Name() string
	Fetch(ctx context.Context) ([]model.RankEntry, error)
}

func normalizeLicense(raw string, openWeights *bool) string {
	if openWeights != nil {
		if *openWeights {
			return "open"
		}
		return "closed"
	}
	l := strings.ToLower(strings.TrimSpace(raw))
	switch {
	case l == "":
		return ""
	case strings.Contains(l, "closed"), strings.Contains(l, "proprietary"), strings.Contains(l, "api"):
		return "closed"
	case strings.Contains(l, "open"), strings.Contains(l, "apache"), strings.Contains(l, "mit"),
		strings.Contains(l, "llama"), strings.Contains(l, "gemma"), strings.Contains(l, "qwen"),
		strings.Contains(l, "bsd"), strings.Contains(l, "cc-by"):
		return "open"
	default:
		return l
	}
}

func normalizeStatus(raw string) string {
	s := strings.ToLower(strings.TrimSpace(raw))
	switch s {
	case "superseded", "deprecated", "legacy", "obsolete", "retired":
		return model.StatusSuperseded
	case "current", "active", "latest", "sota":
		return model.StatusCurrent
	case "":
		return model.StatusUnknown
	default:
		return s
	}
}

func normalizeArch(raw string, isMoE *bool, meta canonical.Metadata) string {
	if isMoE != nil {
		if *isMoE {
			return model.ArchMoE
		}
		return model.ArchDense
	}
	a := strings.ToLower(strings.TrimSpace(raw))
	switch {
	case strings.Contains(a, "moe"), strings.Contains(a, "mixture"):
		return model.ArchMoE
	case a == "dense":
		return model.ArchDense
	case meta.Architecture != "":
		return meta.Architecture
	default:
		return ""
	}
}

// dedupByCanonical keeps the highest-scoring entry per canonical ID.
func dedupByCanonical(entries []model.RankEntry) []model.RankEntry {
	byID := make(map[string]model.RankEntry, len(entries))
	order := make([]string, 0, len(entries))
	for _, e := range entries {
		if e.CanonicalID == "" {
			continue
		}
		existing, ok := byID[e.CanonicalID]
		if !ok {
			byID[e.CanonicalID] = e
			order = append(order, e.CanonicalID)
			continue
		}
		// Prefer "current" over "superseded" only if scores tie, otherwise higher overall score.
		if e.ScoreOverall > existing.ScoreOverall {
			byID[e.CanonicalID] = e
		}
	}
	out := make([]model.RankEntry, 0, len(order))
	for _, id := range order {
		out = append(out, byID[id])
	}
	return out
}
