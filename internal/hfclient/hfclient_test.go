package hfclient

import (
	"context"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"

	"github.com/paulstuart/llm-groom/internal/canonical"
	"github.com/paulstuart/llm-groom/internal/config"
)

func TestResolveBestQuantRespectsBudgetAndOrder(t *testing.T) {
	const giB = 1024 * 1024 * 1024

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/models":
			if r.URL.Query().Get("author") == "bartowski" {
				_, _ = w.Write([]byte(`[
					{"id": "bartowski/Qwen2.5-Coder-32B-Instruct-GGUF", "downloads": 50000}
				]`))
				return
			}
			_, _ = w.Write([]byte(`[]`))
		case "/api/models/bartowski/Qwen2.5-Coder-32B-Instruct-GGUF/tree/main":
			_, _ = w.Write([]byte(`[
				{"type":"file","path":"Qwen2.5-Coder-32B-Instruct-Q6_K.gguf","size":28000000000,"lfs":{"oid":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","size":28000000000}},
				{"type":"file","path":"Qwen2.5-Coder-32B-Instruct-Q5_K_M.gguf","size":23000000000,"lfs":{"oid":"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb","size":23000000000}},
				{"type":"file","path":"Qwen2.5-Coder-32B-Instruct-Q4_K_M.gguf","size":19800000000,"lfs":{"oid":"cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc","size":19800000000}}
			]`))
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()

	client := &Client{
		BaseURL:    srv.URL,
		HTTPClient: srv.Client(),
		Normalizer: canonical.New(nil),
	}
	prefs := config.QuantPreferences{
		TrustedUploaders: []string{"bartowski"},
		PreferredOrder:   []string{"Q6_K", "Q5_K_M", "Q4_K_M"},
		AllowImatrix:     true,
	}

	// Budget of 21 GiB (~22.5 GB) excludes Q6_K (28 GB) and Q5_K_M (23 GB), picking Q4_K_M (19.8 GB).
	got, err := client.ResolveBestQuant(context.Background(), "qwen2.5-coder-32b", prefs, 21*giB)
	if err != nil {
		t.Fatalf("ResolveBestQuant: %v", err)
	}
	if got == nil {
		t.Fatal("expected resolved quant, got nil")
	}
	if got.QuantLevel != "Q4_K_M" {
		t.Errorf("QuantLevel = %q, want Q4_K_M", got.QuantLevel)
	}
	if got.SHA256 != "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc" {
		t.Errorf("unexpected SHA256: %q", got.SHA256)
	}
}

func TestSelectBestFileSubdirSplitShardsAndCache(t *testing.T) {
	const giB = 1024 * 1024 * 1024
	var treeHits int

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/models":
			_, _ = w.Write([]byte(`[{"id":"unsloth/Qwen3-235B-A22B-GGUF","downloads":99999}]`))
		case "/api/models/unsloth/Qwen3-235B-A22B-GGUF/tree/main":
			treeHits++
			if r.URL.Query().Get("recursive") != "true" {
				t.Errorf("expected recursive=true query param")
			}
			_, _ = w.Write([]byte(`[
				{"type":"file","path":"Q4_K_M/Qwen3-235B-A22B-Q4_K_M-00001-of-00002.gguf","size":30000000000,"lfs":{"oid":"1111111111111111111111111111111111111111111111111111111111111111","size":30000000000}},
				{"type":"file","path":"Q4_K_M/Qwen3-235B-A22B-Q4_K_M-00002-of-00002.gguf","size":25000000000,"lfs":{"oid":"2222222222222222222222222222222222222222222222222222222222222222","size":25000000000}},
				{"type":"file","path":"Q5_K_M/Qwen3-235B-A22B-Q5_K_M-00001-of-00003.gguf","size":20000000000}
			]`))
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()

	baseClient := &Client{
		BaseURL:    srv.URL,
		HTTPClient: srv.Client(),
		Normalizer: canonical.New(nil),
	}

	memCache := make(map[string]string)
	cache := &CachingResolver{
		Inner: baseClient,
		Store: &memCacheStore{data: memCache},
	}

	prefs := config.QuantPreferences{
		TrustedUploaders: []string{"unsloth"},
		PreferredOrder:   []string{"Q5_K_M", "Q4_K_M"},
		AllowImatrix:     true,
	}

	// Q5_K_M is incomplete (only 1 of 3 shards), so resolver must select complete 2-shard Q4_K_M (55 GB < 60 GiB).
	got, err := cache.ResolveBestQuant(context.Background(), "qwen3-235b-a22b", prefs, 60*giB)
	if err != nil || got == nil {
		t.Fatalf("ResolveBestQuant: got=%+v err=%v", got, err)
	}
	if got.QuantLevel != "Q4_K_M" || len(got.Files) != 2 || got.SizeBytes != 55_000_000_000 {
		t.Fatalf("unexpected split-shard quant: %+v", got)
	}

	// Second call must hit cache without making another HTTP tree request.
	got2, err := cache.ResolveBestQuant(context.Background(), "qwen3-235b-a22b", prefs, 60*giB)
	if err != nil || got2 == nil || len(got2.Files) != 2 {
		t.Fatalf("cached ResolveBestQuant: got=%+v err=%v", got2, err)
	}
	if treeHits != 1 {
		t.Errorf("expected 1 HTTP tree fetch due to cache, got %d", treeHits)
	}
}

type memCacheStore struct {
	data map[string]string
}

func (m *memCacheStore) GetHFQuantCache(_ context.Context, key string, _ time.Duration, _ time.Time) (string, bool, error) {
	v, ok := m.data[key]
	return v, ok, nil
}

func (m *memCacheStore) SetHFQuantCache(_ context.Context, key, payload string, _ time.Time) error {
	m.data[key] = payload
	return nil
}
