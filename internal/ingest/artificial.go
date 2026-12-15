package ingest

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"strconv"
	"time"

	"github.com/paulstuart/llm-groom/internal/canonical"
	"github.com/paulstuart/llm-groom/internal/model"
)

// ArtificialAnalysisIngestor fetches model quality indices from the Artificial Analysis v2 API,
// following paginated responses across pages.
type ArtificialAnalysisIngestor struct {
	URL        string
	APIKeyEnv  string
	APIKey     string
	HTTPClient *http.Client
	Normalizer *canonical.Normalizer
}

func (a *ArtificialAnalysisIngestor) Name() string { return "artificial" }

type aaResponse struct {
	Pagination *struct {
		Page       int  `json:"page"`
		PageSize   int  `json:"page_size"`
		TotalPages int  `json:"total_pages"`
		HasMore    bool `json:"has_more"`
	} `json:"pagination,omitempty"`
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

const maxAAPages = 50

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

	var allEntries []model.RankEntry
	for page := 1; page <= maxAAPages; page++ {
		pageURL, err := withPageParam(a.URL, page)
		if err != nil {
			return nil, err
		}

		req, err := http.NewRequestWithContext(ctx, http.MethodGet, pageURL, nil)
		if err != nil {
			return nil, err
		}
		req.Header.Set("x-api-key", apiKey)
		req.Header.Set("Accept", "application/json")

		resp, err := client.Do(req)
		if err != nil {
			return nil, fmt.Errorf("fetch artificial analysis page %d: %w", page, err)
		}
		body, readErr := io.ReadAll(resp.Body)
		_ = resp.Body.Close()
		if readErr != nil {
			return nil, readErr
		}
		if resp.StatusCode < 200 || resp.StatusCode >= 300 {
			return nil, fmt.Errorf("artificial analysis HTTP %d", resp.StatusCode)
		}

		entries, hasMore, err := a.parsePage(body)
		if err != nil {
			return nil, err
		}
		allEntries = append(allEntries, entries...)
		if !hasMore {
			break
		}
	}

	return dedupByCanonical(allEntries), nil
}

// Parse decodes a single Artificial Analysis JSON payload into RankEntries.
func (a *ArtificialAnalysisIngestor) Parse(data []byte) ([]model.RankEntry, error) {
	entries, _, err := a.parsePage(data)
	if err != nil {
		return nil, err
	}
	return dedupByCanonical(entries), nil
}

func (a *ArtificialAnalysisIngestor) parsePage(data []byte) ([]model.RankEntry, bool, error) {
	norm := a.Normalizer
	if norm == nil {
		norm = canonical.New(nil)
	}

	var payload aaResponse
	if err := json.Unmarshal(data, &payload); err != nil {
		return nil, false, fmt.Errorf("decode artificial analysis json: %w", err)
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

	hasMore := payload.Pagination != nil && payload.Pagination.HasMore
	return out, hasMore, nil
}

func withPageParam(rawURL string, page int) (string, error) {
	if page <= 1 {
		return rawURL, nil
	}
	u, err := url.Parse(rawURL)
	if err != nil {
		return "", err
	}
	q := u.Query()
	q.Set("page", strconv.Itoa(page))
	u.RawQuery = q.Encode()
	return u.String(), nil
}
