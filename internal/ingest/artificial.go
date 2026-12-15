package ingest

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"time"

	"github.com/paulstuart/llm-groom/internal/canonical"
	"github.com/paulstuart/llm-groom/internal/model"
)

// ArtificialAnalysisIngestor fetches model quality indices from the Artificial Analysis API.
type ArtificialAnalysisIngestor struct {
	URL        string
	APIKeyEnv  string
	APIKey     string
	HTTPClient *http.Client
	Normalizer *canonical.Normalizer
}

func (a *ArtificialAnalysisIngestor) Name() string { return "artificial" }

type aaResponse struct {
	Data []aaModel `json:"data"`
}

type aaModel struct {
	Name          string `json:"name"`
	Slug          string `json:"slug"`
	ContextWindow int    `json:"context_window"`
	OpenWeights   *bool  `json:"open_weights"`
	Evaluations   struct {
		IntelligenceIndex float64 `json:"artificial_analysis_intelligence_index"`
		CodingIndex       float64 `json:"artificial_analysis_coding_index"`
		MathIndex         float64 `json:"artificial_analysis_math_index"`
		LiveCodeBench     float64 `json:"livecodebench"`
		GPQA              float64 `json:"gpqa"`
		IFBench           float64 `json:"ifbench"`
	} `json:"evaluations"`
}

func (a *ArtificialAnalysisIngestor) Fetch(ctx context.Context) ([]model.RankEntry, error) {
	if a.URL == "" {
		return nil, fmt.Errorf("artificial_analysis url is empty")
	}
	apiKey := a.APIKey
	if apiKey == "" && a.APIKeyEnv != "" {
		apiKey = os.Getenv(a.APIKeyEnv)
	}
	if apiKey == "" {
		return nil, fmt.Errorf("artificial_analysis api key not set (env %q)", a.APIKeyEnv)
	}

	client := a.HTTPClient
	if client == nil {
		client = &http.Client{Timeout: 30 * time.Second}
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, a.URL, nil)
	if err != nil {
		return nil, err
	}
	req.Header.Set("x-api-key", apiKey)
	req.Header.Set("Accept", "application/json")

	resp, err := client.Do(req)
	if err != nil {
		return nil, fmt.Errorf("fetch artificial analysis: %w", err)
	}
	defer func() { _ = resp.Body.Close() }()

	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return nil, fmt.Errorf("artificial analysis HTTP %d", resp.StatusCode)
	}
	body, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, err
	}
	return a.Parse(body)
}

func (a *ArtificialAnalysisIngestor) Parse(data []byte) ([]model.RankEntry, error) {
	norm := a.Normalizer
	if norm == nil {
		norm = canonical.New(nil)
	}

	var payload aaResponse
	if err := json.Unmarshal(data, &payload); err != nil {
		return nil, fmt.Errorf("decode artificial analysis json: %w", err)
	}

	now := time.Now().UTC()
	out := make([]model.RankEntry, 0, len(payload.Data))
	for _, item := range payload.Data {
		name := firstNonEmpty(item.Name, item.Slug)
		if name == "" {
			continue
		}
		meta := norm.Parse(name)
		if meta.CanonicalID == "" {
			continue
		}
		coding := firstPositive(item.Evaluations.CodingIndex, item.Evaluations.LiveCodeBench)
		reasoning := firstPositive(item.Evaluations.GPQA, item.Evaluations.IntelligenceIndex)
		mathScore := item.Evaluations.MathIndex
		instruct := item.Evaluations.IFBench
		overall := firstPositive(item.Evaluations.IntelligenceIndex, avgNonZero(coding, reasoning, mathScore, instruct))

		out = append(out, model.RankEntry{
			Source:         "artificial",
			ModelName:      name,
			CanonicalID:    meta.CanonicalID,
			License:        normalizeLicense("", item.OpenWeights),
			Status:         model.StatusCurrent,
			Architecture:   meta.Architecture,
			ParamsTotalB:   meta.TotalParamsB,
			ParamsActiveB:  meta.ActiveParamsB,
			ContextLength:  item.ContextWindow,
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
