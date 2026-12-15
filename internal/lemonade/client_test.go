package lemonade

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"
)

func TestClientEndpoints(t *testing.T) {
	var pulled PullRequest
	var unloaded, deleted string

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.Method == http.MethodGet && r.URL.Path == "/api/v1/health":
			_, _ = w.Write([]byte(`{
				"status": "ok",
				"model_loaded": "user.qwen3-coder-30b-a3b-Q5_K_M",
				"all_models_loaded": [
					{"model_name": "user.qwen3-coder-30b-a3b-Q5_K_M", "recipe": "llamacpp"}
				]
			}`))
		case r.Method == http.MethodGet && r.URL.Path == "/api/v1/models":
			_, _ = w.Write([]byte(`{
				"data": [
					{"id": "user.qwen3-coder-30b-a3b-Q5_K_M", "checkpoint": "bartowski/Qwen3-Coder-30B-A3B-Instruct-GGUF:Q5_K_M", "recipe": "llamacpp", "size": 20.5, "downloaded": true}
				]
			}`))
		case r.Method == http.MethodPost && r.URL.Path == "/api/v1/pull":
			_ = json.NewDecoder(r.Body).Decode(&pulled)
			_, _ = w.Write([]byte(`{"status":"ok"}`))
		case r.Method == http.MethodPost && r.URL.Path == "/api/v1/unload":
			var body map[string]string
			_ = json.NewDecoder(r.Body).Decode(&body)
			unloaded = body["model_name"]
			_, _ = w.Write([]byte(`{"status":"ok"}`))
		case r.Method == http.MethodPost && r.URL.Path == "/api/v1/delete":
			var body map[string]string
			_ = json.NewDecoder(r.Body).Decode(&body)
			deleted = body["model_name"]
			_, _ = w.Write([]byte(`{"status":"ok"}`))
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()

	c := New(srv.URL)
	c.HTTPClient = srv.Client()
	ctx := context.Background()

	health, err := c.Health(ctx)
	if err != nil {
		t.Fatalf("Health: %v", err)
	}
	loaded := health.LoadedModelIDs()
	if !loaded["user.qwen3-coder-30b-a3b-Q5_K_M"] {
		t.Fatalf("expected loaded model in health response, got %+v", loaded)
	}

	models, err := c.ListModels(ctx)
	if err != nil || len(models) != 1 {
		t.Fatalf("ListModels: len=%d err=%v", len(models), err)
	}

	if err := c.Pull(ctx, PullRequest{
		ModelName:  UserModelName("qwen3-coder-30b-a3b", "Q5_K_M"),
		Checkpoint: CheckpointRef("bartowski/Qwen3-Coder-30B-A3B-Instruct-GGUF", "Q5_K_M", ""),
		Recipe:     "llamacpp",
	}); err != nil {
		t.Fatalf("Pull: %v", err)
	}
	if pulled.ModelName != "user.qwen3-coder-30b-a3b-Q5_K_M" || pulled.Checkpoint != "bartowski/Qwen3-Coder-30B-A3B-Instruct-GGUF:Q5_K_M" {
		t.Errorf("unexpected pull payload: %+v", pulled)
	}

	if err := c.Unload(ctx, "user.old-model"); err != nil {
		t.Fatalf("Unload: %v", err)
	}
	if unloaded != "user.old-model" {
		t.Errorf("unloaded = %q, want user.old-model", unloaded)
	}

	if err := c.Delete(ctx, "user.old-model"); err != nil {
		t.Fatalf("Delete: %v", err)
	}
	if deleted != "user.old-model" {
		t.Errorf("deleted = %q, want user.old-model", deleted)
	}
}
