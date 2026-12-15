package lemonade

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"
)

const DefaultBaseURL = "http://localhost:13305"

// Client talks to an optional local Lemonade Server (lemond) instance.
type Client struct {
	BaseURL    string
	HTTPClient *http.Client
}

// New creates a Lemonade Server API client.
func New(baseURL string) *Client {
	if strings.TrimSpace(baseURL) == "" {
		baseURL = DefaultBaseURL
	}
	return &Client{
		BaseURL:    strings.TrimRight(baseURL, "/"),
		HTTPClient: &http.Client{Timeout: 15 * time.Second},
	}
}

// ModelInfo describes a model reported by GET /api/v1/models.
type ModelInfo struct {
	ID         string   `json:"id"`
	Checkpoint string   `json:"checkpoint"`
	Recipe     string   `json:"recipe"`
	SizeGB     float64  `json:"size"`
	SizeBytes  int64    `json:"size_bytes"`
	Downloaded *bool    `json:"downloaded"`
	Labels     []string `json:"labels"`
}

// LoadedModel describes a model currently resident in memory as reported by /api/v1/health.
type LoadedModel struct {
	ModelName  string `json:"model_name"`
	Checkpoint string `json:"checkpoint"`
	Recipe     string `json:"recipe"`
	Type       string `json:"type"`
}

// HealthStatus summarizes GET /api/v1/health.
type HealthStatus struct {
	Status          string        `json:"status"`
	ModelLoaded     string        `json:"model_loaded"`
	Checkpoint      string        `json:"checkpoint_loaded"`
	AllModelsLoaded []LoadedModel `json:"all_models_loaded"`
}

// LoadedModelIDs returns a deduplicated set of model names currently loaded in Lemonade Server.
func (h *HealthStatus) LoadedModelIDs() map[string]bool {
	out := make(map[string]bool)
	if h == nil {
		return out
	}
	if h.ModelLoaded != "" {
		out[h.ModelLoaded] = true
	}
	for _, m := range h.AllModelsLoaded {
		if m.ModelName != "" {
			out[m.ModelName] = true
		}
	}
	return out
}

// PullRequest is the JSON payload for POST /api/v1/pull.
type PullRequest struct {
	ModelName  string `json:"model_name"`
	Checkpoint string `json:"checkpoint,omitempty"`
	Recipe     string `json:"recipe,omitempty"`
	Reasoning  bool   `json:"reasoning,omitempty"`
	Vision     bool   `json:"vision,omitempty"`
	MMProj     string `json:"mmproj,omitempty"`
}

// Health checks whether Lemonade Server is reachable and which models are currently loaded.
func (c *Client) Health(ctx context.Context) (*HealthStatus, error) {
	body, err := c.doWithFallback(ctx, http.MethodGet, []string{"/api/v1/health", "/v1/health"}, nil)
	if err != nil {
		return nil, err
	}
	var status HealthStatus
	if err := json.Unmarshal(body, &status); err != nil {
		return nil, fmt.Errorf("decode lemonade health: %w", err)
	}
	return &status, nil
}

// ListModels returns downloaded models known to Lemonade Server.
func (c *Client) ListModels(ctx context.Context) ([]ModelInfo, error) {
	body, err := c.doWithFallback(ctx, http.MethodGet, []string{"/api/v1/models", "/v1/models"}, nil)
	if err != nil {
		return nil, err
	}
	var payload struct {
		Data []ModelInfo `json:"data"`
	}
	if err := json.Unmarshal(body, &payload); err != nil {
		return nil, fmt.Errorf("decode lemonade models: %w", err)
	}
	return payload.Data, nil
}

// Pull registers and downloads a model via POST /api/v1/pull.
// Because pulls can download tens of gigabytes, this uses a client without a short request timeout.
func (c *Client) Pull(ctx context.Context, req PullRequest) error {
	raw, err := json.Marshal(req)
	if err != nil {
		return err
	}
	longClient := c.httpClient()
	if longClient.Timeout > 0 {
		clone := *longClient
		clone.Timeout = 0
		longClient = &clone
	}
	_, err = c.doWithClient(ctx, longClient, http.MethodPost, []string{"/api/v1/pull", "/v1/pull"}, raw)
	return err
}

// Unload unloads a model from memory via POST /api/v1/unload.
func (c *Client) Unload(ctx context.Context, modelName string) error {
	payload := map[string]string{}
	if modelName != "" {
		payload["model_name"] = modelName
	}
	raw, err := json.Marshal(payload)
	if err != nil {
		return err
	}
	_, err = c.doWithFallback(ctx, http.MethodPost, []string{"/api/v1/unload", "/v1/unload"}, raw)
	return err
}

// Delete removes a downloaded model and its user_models.json entry via POST /api/v1/delete.
func (c *Client) Delete(ctx context.Context, modelName string) error {
	raw, err := json.Marshal(map[string]string{"model_name": modelName})
	if err != nil {
		return err
	}
	_, err = c.doWithFallback(ctx, http.MethodPost, []string{"/api/v1/delete", "/v1/delete"}, raw)
	return err
}

// UserModelName formats a custom Lemonade user model name (`user.<name>`).
func UserModelName(canonicalID, quant string) string {
	name := strings.TrimSpace(canonicalID)
	name = strings.TrimPrefix(name, "user.")
	if quant != "" {
		name = name + "-" + strings.ToUpper(quant)
	}
	return "user." + name
}

// CheckpointRef builds a Lemonade checkpoint identifier (`org/repo:QUANT` or `org/repo:filename.gguf`).
func CheckpointRef(repoID, quant, filename string) string {
	if repoID == "" {
		return filename
	}
	if quant != "" {
		return repoID + ":" + quant
	}
	if filename != "" {
		return repoID + ":" + filename
	}
	return repoID
}

func (c *Client) httpClient() *http.Client {
	if c.HTTPClient != nil {
		return c.HTTPClient
	}
	return &http.Client{Timeout: 15 * time.Second}
}

func (c *Client) baseURL() string {
	if strings.TrimSpace(c.BaseURL) == "" {
		return DefaultBaseURL
	}
	return strings.TrimRight(c.BaseURL, "/")
}

func (c *Client) doWithFallback(ctx context.Context, method string, paths []string, body []byte) ([]byte, error) {
	return c.doWithClient(ctx, c.httpClient(), method, paths, body)
}

func (c *Client) doWithClient(ctx context.Context, hc *http.Client, method string, paths []string, body []byte) ([]byte, error) {
	var lastErr error
	for _, p := range paths {
		var r io.Reader
		if body != nil {
			r = bytes.NewReader(body)
		}
		req, err := http.NewRequestWithContext(ctx, method, c.baseURL()+p, r)
		if err != nil {
			return nil, err
		}
		req.Header.Set("Accept", "application/json")
		if body != nil {
			req.Header.Set("Content-Type", "application/json")
		}
		resp, err := hc.Do(req)
		if err != nil {
			lastErr = err
			continue
		}
		respBody, readErr := io.ReadAll(resp.Body)
		_ = resp.Body.Close()
		if readErr != nil {
			lastErr = readErr
			continue
		}
		if resp.StatusCode >= 200 && resp.StatusCode < 300 {
			return respBody, nil
		}
		lastErr = fmt.Errorf("lemonade %s %s returned HTTP %d: %s", method, p, resp.StatusCode, strings.TrimSpace(string(respBody)))
		// Only try fallback path on 404/405.
		if resp.StatusCode != http.StatusNotFound && resp.StatusCode != http.StatusMethodNotAllowed {
			return nil, lastErr
		}
	}
	return nil, lastErr
}
