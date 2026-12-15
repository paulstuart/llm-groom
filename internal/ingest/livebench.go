package ingest

import (
	"bytes"
	"context"
	"encoding/csv"
	"fmt"
	"io"
	"net/http"
	"strconv"
	"strings"
	"time"

	"github.com/paulstuart/llm-groom/internal/canonical"
	"github.com/paulstuart/llm-groom/internal/model"
)

// LiveBenchIngestor fetches monthly benchmark results from a LiveBench CSV table.
type LiveBenchIngestor struct {
	URL        string
	HTTPClient *http.Client
	Normalizer *canonical.Normalizer
}

func (l *LiveBenchIngestor) Name() string { return "livebench" }

func (l *LiveBenchIngestor) Fetch(ctx context.Context) ([]model.RankEntry, error) {
	if l.URL == "" {
		return nil, fmt.Errorf("livebench url is empty")
	}
	client := l.HTTPClient
	if client == nil {
		client = &http.Client{Timeout: 30 * time.Second}
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, l.URL, nil)
	if err != nil {
		return nil, err
	}
	resp, err := client.Do(req)
	if err != nil {
		return nil, fmt.Errorf("fetch livebench: %w", err)
	}
	defer func() { _ = resp.Body.Close() }()

	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return nil, fmt.Errorf("livebench HTTP %d", resp.StatusCode)
	}
	body, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, err
	}
	return l.Parse(body)
}

// Parse parses LiveBench CSV bytes into RankEntries.
func (l *LiveBenchIngestor) Parse(data []byte) ([]model.RankEntry, error) {
	norm := l.Normalizer
	if norm == nil {
		norm = canonical.New(nil)
	}

	r := csv.NewReader(bytes.NewReader(data))
	r.FieldsPerRecord = -1
	rows, err := r.ReadAll()
	if err != nil {
		return nil, fmt.Errorf("parse livebench csv: %w", err)
	}
	if len(rows) < 2 {
		return nil, nil
	}

	header := make(map[string]int, len(rows[0]))
	for i, col := range rows[0] {
		key := strings.ToLower(strings.TrimSpace(strings.TrimPrefix(col, "\ufeff")))
		header[key] = i
	}

	colModel := findCol(header, "model", "model_name", "name")
	if colModel < 0 {
		return nil, fmt.Errorf("livebench csv missing model column")
	}
	colOverall := findCol(header, "global_average", "global average", "average", "overall", "score_overall")
	colCoding := findCol(header, "coding_average", "coding average", "coding", "code")
	colReasoning := findCol(header, "reasoning_average", "reasoning average", "reasoning")
	colMath := findCol(header, "math_average", "math average", "mathematics", "math")
	colInstruct := findCol(header, "if_average", "if average", "instruction_following", "instruction following", "if", "instruct")
	colLicense := findCol(header, "license", "open_weights", "type")

	now := time.Now().UTC()
	out := make([]model.RankEntry, 0, len(rows)-1)
	for _, row := range rows[1:] {
		name := cell(row, colModel)
		if name == "" {
			continue
		}
		meta := norm.Parse(name)
		if meta.CanonicalID == "" {
			continue
		}

		overall := parseFloatCell(row, colOverall)
		coding := parseFloatCell(row, colCoding)
		reasoning := parseFloatCell(row, colReasoning)
		mathScore := parseFloatCell(row, colMath)
		instruct := parseFloatCell(row, colInstruct)
		if overall == 0 {
			overall = avgNonZero(coding, reasoning, mathScore, instruct)
		}

		out = append(out, model.RankEntry{
			Source:         "livebench",
			ModelName:      name,
			CanonicalID:    meta.CanonicalID,
			License:        normalizeLicense(cell(row, colLicense), nil),
			Status:         model.StatusCurrent,
			Architecture:   meta.Architecture,
			ParamsTotalB:   meta.TotalParamsB,
			ParamsActiveB:  meta.ActiveParamsB,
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

func findCol(header map[string]int, candidates ...string) int {
	for _, c := range candidates {
		if idx, ok := header[c]; ok {
			return idx
		}
	}
	return -1
}

func cell(row []string, idx int) string {
	if idx < 0 || idx >= len(row) {
		return ""
	}
	return strings.TrimSpace(row[idx])
}

func parseFloatCell(row []string, idx int) float64 {
	raw := cell(row, idx)
	if raw == "" {
		return 0
	}
	raw = strings.TrimSuffix(raw, "%")
	v, err := strconv.ParseFloat(raw, 64)
	if err != nil {
		return 0
	}
	return v
}
