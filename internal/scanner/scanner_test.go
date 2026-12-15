package scanner

import (
	"context"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"

	"github.com/paulstuart/llm-groom/internal/canonical"
)

func TestDirectoryScannerAndShards(t *testing.T) {
	tmp := t.TempDir()
	trashDir := filepath.Join(tmp, ".trash")
	if err := os.MkdirAll(trashDir, 0o755); err != nil {
		t.Fatal(err)
	}

	writeDummy := func(rel string, size int) {
		t.Helper()
		p := filepath.Join(tmp, rel)
		if err := os.WriteFile(p, make([]byte, size), 0o644); err != nil {
			t.Fatal(err)
		}
	}

	writeDummy("Qwen2.5-Coder-32B-Instruct-Q5_K_M.gguf", 1024)
	writeDummy("mmproj-model-f16.gguf", 512) // should be skipped
	writeDummy("Qwen3-Coder-30B-A3B-Instruct-Q4_K_M-00001-of-00002.gguf", 2000)
	writeDummy("Qwen3-Coder-30B-A3B-Instruct-Q4_K_M-00002-of-00002.gguf", 1500)
	writeDummy(".trash/old-model-Q4_K_M.gguf", 999) // should be ignored

	sc := &DirectoryScanner{
		Dirs:       []string{tmp},
		IgnoreDirs: []string{trashDir},
		Normalizer: canonical.New(nil),
	}
	models, err := sc.Scan(context.Background())
	if err != nil {
		t.Fatalf("Scan: %v", err)
	}
	if len(models) != 2 {
		t.Fatalf("expected 2 models (single + grouped shard), got %d: %+v", len(models), models)
	}

	sizes := make(map[string]int64)
	for _, m := range models {
		sizes[m.CanonicalID] = m.SizeBytes
	}
	if sizes["qwen2.5-coder-32b"] != 1024 {
		t.Errorf("qwen2.5-coder-32b size = %d, want 1024", sizes["qwen2.5-coder-32b"])
	}
	if sizes["qwen3-coder-30b-a3b"] != 3500 {
		t.Errorf("qwen3-coder-30b-a3b grouped shard size = %d, want 3500", sizes["qwen3-coder-30b-a3b"])
	}
}

func TestHFCacheScannerDeduplicatesBlobs(t *testing.T) {
	cacheDir := t.TempDir()
	repoDir := filepath.Join(cacheDir, "models--bartowski--Qwen2.5-Coder-32B-Instruct-GGUF")
	blobsDir := filepath.Join(repoDir, "blobs")
	snap1 := filepath.Join(repoDir, "snapshots", "rev1")
	snap2 := filepath.Join(repoDir, "snapshots", "rev2")

	for _, d := range []string{blobsDir, snap1, snap2} {
		if err := os.MkdirAll(d, 0o755); err != nil {
			t.Fatal(err)
		}
	}

	blobPath := filepath.Join(blobsDir, "abcdef123456")
	if err := os.WriteFile(blobPath, make([]byte, 4096), 0o644); err != nil {
		t.Fatal(err)
	}
	for _, snap := range []string{snap1, snap2} {
		link := filepath.Join(snap, "Qwen2.5-Coder-32B-Instruct-Q5_K_M.gguf")
		if err := os.Symlink(blobPath, link); err != nil {
			t.Fatal(err)
		}
	}

	sc := &HFCacheScanner{CacheDir: cacheDir, Normalizer: canonical.New(nil)}
	models, err := sc.Scan(context.Background())
	if err != nil {
		t.Fatalf("Scan: %v", err)
	}
	if len(models) != 1 {
		t.Fatalf("expected 1 deduplicated HF cache model, got %d", len(models))
	}
	if models[0].RepoID != "bartowski/Qwen2.5-Coder-32B-Instruct-GGUF" {
		t.Errorf("RepoID = %q", models[0].RepoID)
	}
	if models[0].CanonicalID != "qwen2.5-coder-32b" || models[0].QuantLevel != "Q5_K_M" || models[0].SizeBytes != 4096 {
		t.Errorf("unexpected model: %+v", models[0])
	}
}

func TestLemonadeScanner(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/api/v1/models" {
			http.NotFound(w, r)
			return
		}
		_, _ = w.Write([]byte(`{
			"data": [
				{"id": "Qwen3-Coder-30B-A3B-GGUF", "checkpoint": "bartowski/Qwen3-Coder-30B-A3B-Instruct-GGUF:Q5_K_M", "size": 20.5, "downloaded": true},
				{"id": "NotDownloaded", "checkpoint": "org/NotDownloaded", "size": 10.0, "downloaded": false}
			]
		}`))
	}))
	defer srv.Close()

	sc := &LemonadeScanner{BaseURL: srv.URL, HTTPClient: srv.Client(), Normalizer: canonical.New(nil)}
	models, err := sc.Scan(context.Background())
	if err != nil {
		t.Fatalf("Scan: %v", err)
	}
	if len(models) != 1 {
		t.Fatalf("expected 1 downloaded model, got %d", len(models))
	}
	if models[0].CanonicalID != "qwen3-coder-30b-a3b" || models[0].QuantLevel != "Q5_K_M" {
		t.Errorf("unexpected model: %+v", models[0])
	}
}
