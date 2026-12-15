package ingest

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"time"

	"github.com/paulstuart/llm-groom/internal/canonical"
	"github.com/paulstuart/llm-groom/internal/model"
)

// BenchLMIngestor fetches model rankings and lifecycle status (current vs superseded) from BenchLM JSON.
type BenchLMIngestor struct {
	URL        string
	HTTPClient *http.Client
	Normalizer *canonical.Normalizer
}

func (b *BenchLMIngestor) Name() string { return "benchlm" }

type benchLMRecord struct {
	Name           string  `json:"name"`
	Model          string  `json:"model"`
	ModelName      string  `json:"model_name"`
	License        string  `json:"license"`
	OpenWeights    *bool   `json:"open_weights"`
	Status         string  `json:"status"`
	Architecture   string  `json:"architecture"`
	IsMoE          *bool   `json:"is_moe"`
	ParamsTotalB   float64 `json:"params_total_b"`
	ParamsB        float64 `json:"params_b"`
	ParamsActiveB  float64 `json:"params_active_b"`
	ActiveParamsB  float64 `json:"active_params_b"`
	ContextLength  int     `json:"context_length"`
	ContextWindow  int     `json:"context_window"`
	ScoreOverall   float64 `json:"score_overall"`
	Overall        float64 `json:"overall"`
	ScoreCoding    float64 `json:"score_coding"`
	Coding         float64 `json:"coding"`
	ScoreReasoning float64 `json:"score_reasoning"`
	Reasoning      float64 `json:"reasoning"`
	ScoreMath      float64 `json:"score_math"`
	Math           float64 `json:"math"`
	ScoreInstruct  float64 `json:"score_instruct"`
	Instruction    float64 `json:"instruction"`
}

func (b *BenchLMIngestor) Fetch(ctx context.Context) ([]model.RankEntry, error) {
	if b.URL == "" {
		return nil, fmt.Errorf("benchlm url is empty")
	}
	client := b.HTTPClient
	if client == nil {
		client = &http.Client{Timeout: 30 * time.Second}
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, b.URL, nil)
	if err != nil {
		return nil, err
	}
	req.Header.Set("Accept", "application/json")

	resp, err := client.Do(req)
	if err != nil {
		return nil, fmt.Errorf("fetch benchlm: %w", err)
	}
	defer func() { _ = resp.Body.Close() }()

	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return nil, fmt.Errorf("benchlm HTTP %d", resp.StatusCode)
	}

	body, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, err
	}

	return b.Parse(body)
}

// Parse decodes BenchLM JSON payloads (array or wrapped object) into RankEntries.
func (b *BenchLMIngestor) Parse(data []byte) ([]model.RankEntry, error) {
	norm := b.Normalizer
	if norm == nil {
		norm = canonical.New(nil)
	}

	var recs []benchLMRecord
	if err := json.Unmarshal(data, &recs); err != nil {
		var wrapped struct {
			Models []benchLMRecord `json:"models"`
			Data   []benchLMRecord `json:"data"`
		}
		if err2 := json.Unmarshal(data, &wrapped); err2 != nil {
			return nil, fmt.Errorf("decode benchlm json: %w", err)
		}
		if len(wrapped.Models) > 0 {
			recs = wrapped.Models
		} else {
			recs = wrapped.Data
		}
	}

	now := time.Now().UTC()
	out := make([]model.RankEntry, 0, len(recs))
	for _, r := range recs {
		name := firstNonEmpty(r.ModelName, r.Name, r.Model)
		if name == "" {
			continue
		}
		meta := norm.Parse(name)
		if meta.CanonicalID == "" {
			continue
		}
		totalParams := firstPositive(r.ParamsTotalB, r.ParamsB, meta.TotalParamsB)
		activeParams := firstPositive(r.ParamsActiveB, r.ActiveParamsB, meta.ActiveParamsB)
		ctxLen := r.ContextLength
		if ctxLen == 0 {
			ctxLen = r.ContextWindow
		}
		overall := firstPositive(r.ScoreOverall, r.Overall)
		coding := firstPositive(r.ScoreCoding, r.Coding)
		reasoning := firstPositive(r.ScoreReasoning, r.Reasoning)
		mathScore := firstPositive(r.ScoreMath, r.Math)
		instruct := firstPositive(r.ScoreInstruct, r.Instruction)
		if overall == 0 {
			overall = avgNonZero(coding, reasoning, mathScore, instruct)
		}

		out = append(out, model.RankEntry{
			Source:         "benchlm",
			ModelName:      name,
			CanonicalID:    meta.CanonicalID,
			License:        normalizeLicense(r.License, r.OpenWeights),
			Status:         normalizeStatus(r.Status),
			Architecture:   normalizeArch(r.Architecture, r.IsMoE, meta),
			ParamsTotalB:   totalParams,
			ParamsActiveB:  activeParams,
			ContextLength:  ctxLen,
			ScoreOverall:   overall,
			ScoreCoding:    coding,
			ScoreReasoning: reasoning,
			ScoreMath:      mathScore,
			ScoreInstruct:  instruct,
			FetchedAt:      now,
		})
	}
	return dedupByCanonical(out), nil
}

func firstNonEmpty(vals ...string) string {
	for _, v := range vals {
		if v != "" {
			return v
		}
	}
	return ""
}

func firstPositive(vals ...float64) float64 {
	for _, v := range vals {
		if v > 0 {
			return v
		}
	}
	return 0
}

func avgNonZero(vals ...float64) float64 {
	var sum float64
	var count int
	for _, v := range vals {
		if v > 0 {
			sum += v
			count++
		}
	}
	if count == 0 {
		return 0
	}
	return sum / float64(count)
}
