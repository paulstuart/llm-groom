package hfclient

import (
	"context"
	"net/http"
	"net/http/httptest"
	"testing"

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
