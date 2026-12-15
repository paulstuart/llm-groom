package ingest

import (
	"context"
	"database/sql"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"testing"

	_ "modernc.org/sqlite"

	"github.com/paulstuart/llm-groom/internal/canonical"
	"github.com/paulstuart/llm-groom/internal/model"
)

func TestBenchLMParse(t *testing.T) {
	payload := []byte(`{
		"models": [
			{
				"model_name": "Qwen/Qwen2.5-Coder-32B-Instruct",
				"license": "Apache-2.0",
				"status": "superseded",
				"architecture": "dense",
				"params_total_b": 32,
				"context_length": 131072,
				"score_coding": 78.2,
				"score_reasoning": 71.0
			},
			{
				"model_name": "Qwen/Qwen3-Coder-30B-A3B-Instruct",
				"open_weights": true,
				"status": "current",
				"is_moe": true,
				"params_total_b": 30,
				"params_active_b": 3,
				"context_length": 262144,
				"score_coding": 86.5,
				"score_reasoning": 80.1
			}
		]
	}`)

	ing := &BenchLMIngestor{Normalizer: canonical.New(nil)}
	entries, err := ing.Parse(payload)
	if err != nil {
		t.Fatalf("Parse: %v", err)
	}
	if len(entries) != 2 {
		t.Fatalf("expected 2 entries, got %d", len(entries))
	}
	if entries[0].CanonicalID != "qwen2.5-coder-32b" || entries[0].Status != model.StatusSuperseded {
		t.Errorf("unexpected entry[0]: %+v", entries[0])
	}
	if entries[1].CanonicalID != "qwen3-coder-30b-a3b" || entries[1].Architecture != model.ArchMoE || entries[1].License != "open" {
		t.Errorf("unexpected entry[1]: %+v", entries[1])
	}
}

func TestLiveBenchParse(t *testing.T) {
	csvData := []byte("model,global_average,coding_average,reasoning_average,math_average,if_average\n" +
		"Qwen/Qwen3-32B,74.2,80.1,76.5,79.0,72.0\n")

	ing := &LiveBenchIngestor{Normalizer: canonical.New(nil)}
	entries, err := ing.Parse(csvData)
	if err != nil {
		t.Fatalf("Parse: %v", err)
	}
	if len(entries) != 1 {
		t.Fatalf("expected 1 entry, got %d", len(entries))
	}
	if entries[0].CanonicalID != "qwen3-32b" || entries[0].ScoreCoding != 80.1 || entries[0].ScoreMath != 79.0 {
		t.Errorf("unexpected livebench entry: %+v", entries[0])
	}
}

func TestLocalBenchIngestorLongAndWide(t *testing.T) {
	tmp := t.TempDir()
	dbPath := filepath.Join(tmp, "results.db")

	conn, err := sql.Open("sqlite", dbPath)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = conn.Close() }()

	_, err = conn.Exec(`
		CREATE TABLE results (
			model_name TEXT,
			category TEXT,
			score REAL
		);
		INSERT INTO results VALUES ('Qwen2.5-Coder-32B-Instruct-Q5_K_M.gguf', 'coding', 91.0);
		INSERT INTO results VALUES ('Qwen2.5-Coder-32B-Instruct-Q5_K_M.gguf', 'coding', 93.0);
		INSERT INTO results VALUES ('Qwen2.5-Coder-32B-Instruct-Q5_K_M.gguf', 'reasoning', 82.0);
	`)
	if err != nil {
		t.Fatal(err)
	}

	ing := &LocalBenchIngestor{DBPath: dbPath, Normalizer: canonical.New(nil)}
	entries, err := ing.Fetch(context.Background())
	if err != nil {
		t.Fatalf("Fetch: %v", err)
	}
	if len(entries) != 1 {
		t.Fatalf("expected 1 entry, got %d", len(entries))
	}
	if entries[0].CanonicalID != "qwen2.5-coder-32b" || entries[0].ScoreCoding != 92.0 || entries[0].ScoreReasoning != 82.0 {
		t.Errorf("unexpected local entry: %+v", entries[0])
	}
}

func TestArtificialAnalysisPagination(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("x-api-key") != "test-key" {
			http.Error(w, "unauthorized", http.StatusUnauthorized)
			return
		}
		if r.URL.Query().Get("page") == "2" {
			_, _ = w.Write([]byte(`{
				"pagination": {"page": 2, "total_pages": 2, "has_more": false},
				"data": [{"name": "Qwen3-32B", "open_weights": true, "evaluations": {"artificial_analysis_intelligence_index": 72.0, "artificial_analysis_coding_index": 76.0}}]
			}`))
			return
		}
		_, _ = w.Write([]byte(`{
			"pagination": {"page": 1, "total_pages": 2, "has_more": true},
			"data": [{"name": "Llama-3.3-70B-Instruct", "open_weights": true, "evaluations": {"artificial_analysis_intelligence_index": 68.0, "artificial_analysis_coding_index": 70.0}}]
		}`))
	}))
	defer srv.Close()

	ing := &ArtificialAnalysisIngestor{
		URL:        srv.URL + "/api/v2/language/models",
		APIKey:     "test-key",
		HTTPClient: srv.Client(),
		Normalizer: canonical.New(nil),
	}
	entries, err := ing.Fetch(context.Background())
	if err != nil {
		t.Fatalf("Fetch: %v", err)
	}
	if len(entries) != 2 {
		t.Fatalf("expected 2 entries across 2 pages, got %d", len(entries))
	}
}
