package executor

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/paulstuart/llm-groom/internal/config"
	"github.com/paulstuart/llm-groom/internal/db"
	"github.com/paulstuart/llm-groom/internal/lemonade"
	"github.com/paulstuart/llm-groom/internal/model"
)

func TestExecutorApplyResumeVerifyTrashAndPurge(t *testing.T) {
	tmp := t.TempDir()
	downloadDir := filepath.Join(tmp, "models")
	trashDir := filepath.Join(tmp, ".trash")
	if err := os.MkdirAll(downloadDir, 0o755); err != nil {
		t.Fatal(err)
	}

	oldModelPath := filepath.Join(downloadDir, "old-model-Q4_K_M.gguf")
	if err := os.WriteFile(oldModelPath, []byte("old-weights-data"), 0o644); err != nil {
		t.Fatal(err)
	}

	payload := []byte("0123456789abcdefghijklmnopqrstuvwxyz-new-gguf-payload")
	sum := sha256.Sum256(payload)
	wantSHA := hex.EncodeToString(sum[:])

	// Pre-create partial file to verify HTTP Range resume support.
	newModelPath := filepath.Join(downloadDir, "new-model-Q5_K_M.gguf")
	if err := os.WriteFile(newModelPath+".part", payload[:10], 0o644); err != nil {
		t.Fatal(err)
	}

	var sawRange bool
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		rng := r.Header.Get("Range")
		if strings.HasPrefix(rng, "bytes=") {
			sawRange = true
			startStr := strings.TrimSuffix(strings.TrimPrefix(rng, "bytes="), "-")
			start, _ := strconv.Atoi(startStr)
			w.Header().Set("Content-Length", strconv.Itoa(len(payload)-start))
			w.WriteHeader(http.StatusPartialContent)
			_, _ = w.Write(payload[start:])
			return
		}
		_, _ = w.Write(payload)
	}))
	defer srv.Close()

	store, err := db.Open(":memory:")
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = store.Close() }()

	cfg := config.Default()
	cfg.Storage.DownloadDir = downloadDir
	cfg.Storage.TrashDir = trashDir
	cfg.Storage.TrashRetentionDays = 7

	plan := &model.GroomPlan{
		PlanID:    "plan-apply-1",
		CreatedAt: time.Now().UTC(),
		Status:    model.PlanPending,
		Actions: []model.PlanAction{
			{
				SlotName:       "coding",
				Action:         model.ActionDownload,
				CanonicalID:    "new-model",
				Filename:       "new-model-Q5_K_M.gguf",
				DownloadURL:    srv.URL + "/new-model-Q5_K_M.gguf",
				TargetPath:     newModelPath,
				ExpectedSHA256: wantSHA,
				QuantLevel:     "Q5_K_M",
				SizeBytes:      int64(len(payload)),
			},
			{
				SlotName:    "coding",
				Action:      model.ActionTrash,
				CanonicalID: "old-model",
				Filename:    "old-model-Q4_K_M.gguf",
				TargetPath:  oldModelPath,
				SizeBytes:   16,
				ReplacesID:  "new-model",
				Reason:      "replaced by new-model",
			},
		},
	}
	if err := store.SavePlan(context.Background(), *plan); err != nil {
		t.Fatal(err)
	}

	exec := &Executor{
		Config:     cfg,
		Store:      store,
		HTTPClient: srv.Client(),
	}
	summary, err := exec.Apply(context.Background(), plan)
	if err != nil {
		t.Fatalf("Apply failed: %v", err)
	}
	if !sawRange {
		t.Error("expected resumed download to send HTTP Range header")
	}
	if summary.Downloaded != 1 || summary.Trashed != 1 || summary.Errors != 0 {
		t.Fatalf("unexpected summary: %+v", summary)
	}

	gotBytes, err := os.ReadFile(newModelPath)
	if err != nil || string(gotBytes) != string(payload) {
		t.Fatalf("downloaded file mismatch: err=%v content=%q", err, string(gotBytes))
	}
	if _, err := os.Stat(oldModelPath); !os.IsNotExist(err) {
		t.Fatal("expected old model to be moved out of download dir")
	}

	// Verify purge does not delete freshly trashed files, then deletes when time advances past retention.
	now := time.Now()
	p1, err := Purge(trashDir, 7, false, now)
	if err != nil || p1.FilesRemoved != 0 {
		t.Fatalf("expected 0 purged today, got %+v err=%v", p1, err)
	}
	p2, err := Purge(trashDir, 7, false, now.Add(8*24*time.Hour))
	if err != nil || p2.FilesRemoved != 1 {
		t.Fatalf("expected 1 purged after 8 days, got %+v err=%v", p2, err)
	}
}

func TestExecutorSkipsTrashWhenDownloadFailsChecksum(t *testing.T) {
	tmp := t.TempDir()
	oldPath := filepath.Join(tmp, "incumbent.gguf")
	if err := os.WriteFile(oldPath, []byte("keep-me"), 0o644); err != nil {
		t.Fatal(err)
	}

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte("corrupted-download"))
	}))
	defer srv.Close()

	cfg := config.Default()
	cfg.Storage.TrashDir = filepath.Join(tmp, ".trash")

	plan := &model.GroomPlan{
		PlanID: "plan-bad-sha",
		Actions: []model.PlanAction{
			{
				Action:         model.ActionDownload,
				CanonicalID:    "candidate",
				DownloadURL:    srv.URL + "/bad.gguf",
				TargetPath:     filepath.Join(tmp, "candidate.gguf"),
				ExpectedSHA256: strings.Repeat("0", 64),
			},
			{
				Action:      model.ActionTrash,
				CanonicalID: "incumbent",
				TargetPath:  oldPath,
				ReplacesID:  "candidate",
			},
		},
	}

	exec := &Executor{Config: cfg, HTTPClient: srv.Client()}
	summary, err := exec.Apply(context.Background(), plan)
	if err == nil {
		t.Fatal("expected checksum error")
	}
	if summary.Errors != 1 || summary.Skipped != 1 || summary.Trashed != 0 {
		t.Fatalf("unexpected summary: %+v", summary)
	}
	if _, err := os.Stat(oldPath); err != nil {
		t.Fatalf("incumbent file should remain untouched when replacement download fails: %v", err)
	}
}

type mockLemonade struct {
	pulled   []lemonade.PullRequest
	unloaded []string
	deleted  []string
	pullErr  error
}

func (m *mockLemonade) Pull(_ context.Context, req lemonade.PullRequest) error {
	if m.pullErr != nil {
		return m.pullErr
	}
	m.pulled = append(m.pulled, req)
	return nil
}

func (m *mockLemonade) Unload(_ context.Context, name string) error {
	m.unloaded = append(m.unloaded, name)
	return nil
}

func (m *mockLemonade) Delete(_ context.Context, name string) error {
	m.deleted = append(m.deleted, name)
	return nil
}

func TestExecutorLemonadeManagedLifecycle(t *testing.T) {
	ml := &mockLemonade{}
	cfg := config.Default()
	cfg.Lemonade.Enabled = true
	cfg.Lemonade.ManageLifecycle = true

	plan := &model.GroomPlan{
		PlanID: "plan-lemonade-1",
		Actions: []model.PlanAction{
			{
				SlotName:       "coding",
				Action:         model.ActionDownload,
				Runtime:        model.SourceLemonade,
				RuntimeModelID: "user.qwen3-coder-32b-Q4_K_M",
				Checkpoint:     "bartowski/Qwen3-Coder-32B-GGUF:Q4_K_M",
				Recipe:         "llamacpp",
				CanonicalID:    "qwen3-coder-32b",
				SizeBytes:      19_000_000_000,
			},
			{
				SlotName:       "coding",
				Action:         model.ActionDelete,
				Runtime:        model.SourceLemonade,
				RuntimeModelID: "user.qwen2.5-coder-32b-Q4_K_M",
				CanonicalID:    "qwen2.5-coder-32b",
				ReplacesID:     "qwen3-coder-32b",
				SizeBytes:      18_000_000_000,
				Reason:         "replaced by qwen3-coder-32b",
			},
		},
	}

	exec := &Executor{Config: cfg, Lemonade: ml}
	summary, err := exec.Apply(context.Background(), plan)
	if err != nil {
		t.Fatalf("Apply: %v", err)
	}
	if summary.Downloaded != 1 || summary.Trashed != 1 || summary.Errors != 0 {
		t.Fatalf("unexpected summary: %+v", summary)
	}
	if len(ml.pulled) != 1 || ml.pulled[0].ModelName != "user.qwen3-coder-32b-Q4_K_M" {
		t.Errorf("unexpected pulls: %+v", ml.pulled)
	}
	if len(ml.unloaded) != 1 || ml.unloaded[0] != "user.qwen2.5-coder-32b-Q4_K_M" {
		t.Errorf("expected unload before delete, got %+v", ml.unloaded)
	}
	if len(ml.deleted) != 1 || ml.deleted[0] != "user.qwen2.5-coder-32b-Q4_K_M" {
		t.Errorf("unexpected deletes: %+v", ml.deleted)
	}
}
