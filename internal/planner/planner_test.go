package planner

import (
	"context"
	"testing"
	"time"

	"github.com/paulstuart/llm-groom/internal/canonical"
	"github.com/paulstuart/llm-groom/internal/config"
	"github.com/paulstuart/llm-groom/internal/hfclient"
	"github.com/paulstuart/llm-groom/internal/model"
)

type stubResolver struct {
	quants map[string]*hfclient.ResolvedQuant
}

func (s *stubResolver) ResolveBestQuant(_ context.Context, canonicalID string, _ config.QuantPreferences, _ int64) (*hfclient.ResolvedQuant, error) {
	return s.quants[canonicalID], nil
}

func TestPlannerAntiChurnUpgradeAndLocalEvalVeto(t *testing.T) {
	const giB = 1024 * 1024 * 1024

	cfg := config.Default()
	cfg.Storage.DownloadDir = "/models"
	cfg.Slots = []config.SlotConfig{
		{
			Name:          "coding-3090",
			Category:      "coding",
			MaxDiskGB:     22.0,
			MaxVRAMGB:     24.0,
			Architecture:  model.ArchDense,
			KeepCount:     1,
			MinScoreDelta: 3.0,
			Weights:       map[string]float64{"coding": 1.0},
		},
	}

	resolver := &stubResolver{
		quants: map[string]*hfclient.ResolvedQuant{
			"qwen3-coder-32b": {
				RepoID:      "bartowski/Qwen3-Coder-32B-GGUF",
				Filename:    "Qwen3-Coder-32B-Q4_K_M.gguf",
				DownloadURL: "https://example.test/qwen3.gguf",
				SizeBytes:   19 * giB,
				QuantLevel:  "Q4_K_M",
			},
		},
	}

	pl := &Planner{
		Config:     cfg,
		Resolver:   resolver,
		Normalizer: canonical.New(nil),
		Now:        func() time.Time { return time.Date(2026, 12, 13, 12, 0, 0, 0, time.UTC) },
	}

	locals := []model.LocalModel{
		{
			ID:          "loc-1",
			SourceType:  model.SourceDirectory,
			Path:        "/models/Qwen2.5-Coder-32B-Instruct-Q4_K_M.gguf",
			Filename:    "Qwen2.5-Coder-32B-Instruct-Q4_K_M.gguf",
			CanonicalID: "qwen2.5-coder-32b",
			QuantLevel:  "Q4_K_M",
			SizeBytes:   18 * giB,
		},
	}

	// Case 1: Candidate beats incumbent by only +1.5 (< MinScoreDelta 3.0) -> anti-churn keeps incumbent.
	ranksSmallDelta := []model.RankEntry{
		{Source: "benchlm", ModelName: "Qwen2.5-Coder-32B", CanonicalID: "qwen2.5-coder-32b", License: "open", Status: model.StatusCurrent, Architecture: model.ArchDense, ScoreCoding: 80.0},
		{Source: "benchlm", ModelName: "Qwen3-Coder-32B", CanonicalID: "qwen3-coder-32b", License: "open", Status: model.StatusCurrent, Architecture: model.ArchDense, ScoreCoding: 81.5},
	}
	plan1, err := pl.Generate(context.Background(), locals, ranksSmallDelta)
	if err != nil {
		t.Fatalf("Generate case 1: %v", err)
	}
	if len(plan1.Actions) != 1 || plan1.Actions[0].Action != model.ActionKeep {
		t.Fatalf("expected KEEP due to anti-churn, got %+v", plan1.Actions)
	}

	// Case 2: Incumbent is superseded -> triggers DOWNLOAD + TRASH.
	ranksSuperseded := []model.RankEntry{
		{Source: "benchlm", ModelName: "Qwen2.5-Coder-32B", CanonicalID: "qwen2.5-coder-32b", License: "open", Status: model.StatusSuperseded, Architecture: model.ArchDense, ScoreCoding: 80.0},
		{Source: "benchlm", ModelName: "Qwen3-Coder-32B", CanonicalID: "qwen3-coder-32b", License: "open", Status: model.StatusCurrent, Architecture: model.ArchDense, ScoreCoding: 86.0},
	}
	plan2, err := pl.Generate(context.Background(), locals, ranksSuperseded)
	if err != nil {
		t.Fatalf("Generate case 2: %v", err)
	}
	var gotDownload, gotTrash bool
	for _, a := range plan2.Actions {
		if a.Action == model.ActionDownload && a.CanonicalID == "qwen3-coder-32b" {
			gotDownload = true
		}
		if a.Action == model.ActionTrash && a.CanonicalID == "qwen2.5-coder-32b" {
			gotTrash = true
		}
	}
	if !gotDownload || !gotTrash {
		t.Fatalf("expected download+trash, got %+v", plan2.Actions)
	}
	if plan2.BytesToAdd != 19*giB || plan2.BytesToFree != 18*giB {
		t.Errorf("unexpected disk delta: add=%d free=%d", plan2.BytesToAdd, plan2.BytesToFree)
	}

	// Case 3: Local Eval Veto -> incumbent has local eval, candidate doesn't -> download_for_eval, NO trash!
	ranksLocalVeto := append(ranksSuperseded, model.RankEntry{
		Source:      "local",
		ModelName:   "Qwen2.5-Coder-32B",
		CanonicalID: "qwen2.5-coder-32b",
		ScoreCoding: 81.0,
	})
	plan3, err := pl.Generate(context.Background(), locals, ranksLocalVeto)
	if err != nil {
		t.Fatalf("Generate case 3: %v", err)
	}
	var gotEvalDL, gotAnyTrash bool
	for _, a := range plan3.Actions {
		if a.Action == model.ActionDownloadForEval && a.CanonicalID == "qwen3-coder-32b" {
			gotEvalDL = true
		}
		if a.Action == model.ActionTrash {
			gotAnyTrash = true
		}
	}
	if !gotEvalDL || gotAnyTrash {
		t.Fatalf("expected download_for_eval with no trash under local eval veto, got %+v", plan3.Actions)
	}
}

func TestPlannerLemonadeDedupProtectLoadedAndLifecycle(t *testing.T) {
	const giB = 1024 * 1024 * 1024

	cfg := config.Default()
	cfg.Lemonade.Enabled = true
	cfg.Lemonade.ManageLifecycle = true
	cfg.Slots = []config.SlotConfig{
		{
			Name:          "coding-3090",
			MaxDiskGB:     22.0,
			MaxVRAMGB:     24.0,
			Architecture:  model.ArchDense,
			KeepCount:     1,
			MinScoreDelta: 2.0,
			Weights:       map[string]float64{"coding": 1.0},
		},
	}

	// Same model present in both hf_cache and lemonade should deduplicate into 1 inventory row.
	locals := []model.LocalModel{
		{
			ID:          "hf-1",
			SourceType:  model.SourceHFCache,
			Path:        "/cache/Qwen2.5-Coder-32B-Instruct-Q4_K_M.gguf",
			Filename:    "Qwen2.5-Coder-32B-Instruct-Q4_K_M.gguf",
			CanonicalID: "qwen2.5-coder-32b",
			QuantLevel:  "Q4_K_M",
			SizeBytes:   18 * giB,
		},
		{
			ID:          "lem-1",
			SourceType:  model.SourceLemonade,
			Path:        "lemonade://localhost:13305/user.qwen2.5-coder-32b-Q4_K_M",
			Filename:    "user.qwen2.5-coder-32b-Q4_K_M",
			CanonicalID: "qwen2.5-coder-32b",
			QuantLevel:  "Q4_K_M",
			SizeBytes:   18 * giB,
		},
	}
	ranks := []model.RankEntry{
		{Source: "benchlm", ModelName: "Qwen2.5-Coder-32B", CanonicalID: "qwen2.5-coder-32b", License: "open", Status: model.StatusSuperseded, Architecture: model.ArchDense, ScoreCoding: 80.0},
		{Source: "benchlm", ModelName: "Qwen3-Coder-32B", CanonicalID: "qwen3-coder-32b", License: "open", Status: model.StatusCurrent, Architecture: model.ArchDense, ScoreCoding: 88.0},
	}

	rows := AssignInventory(cfg, locals, ranks, canonical.New(nil), map[string]bool{"user.qwen2.5-coder-32b-Q4_K_M": true})
	if len(rows) != 1 {
		t.Fatalf("expected 1 deduplicated inventory row, got %d", len(rows))
	}
	if !rows[0].Loaded || rows[0].RuntimeModelID != "user.qwen2.5-coder-32b-Q4_K_M" {
		t.Fatalf("expected loaded Lemonade metadata on merged row: %+v", rows[0])
	}

	resolver := &stubResolver{
		quants: map[string]*hfclient.ResolvedQuant{
			"qwen3-coder-32b": {
				RepoID:      "bartowski/Qwen3-Coder-32B-GGUF",
				Filename:    "Qwen3-Coder-32B-Q4_K_M.gguf",
				DownloadURL: "https://example.test/qwen3.gguf",
				SizeBytes:   19 * giB,
				QuantLevel:  "Q4_K_M",
			},
		},
	}

	// Case A: Model is currently loaded in lemonade-server -> protect_loaded keeps it.
	plLoaded := &Planner{
		Config:       cfg,
		Resolver:     resolver,
		Normalizer:   canonical.New(nil),
		LoadedModels: map[string]bool{"user.qwen2.5-coder-32b-Q4_K_M": true},
	}
	planA, err := plLoaded.Generate(context.Background(), locals, ranks)
	if err != nil {
		t.Fatalf("Generate loaded: %v", err)
	}
	if len(planA.Actions) != 1 || planA.Actions[0].Action != model.ActionKeep {
		t.Fatalf("expected loaded model to be kept, got %+v", planA.Actions)
	}

	// Case B: Model is NOT loaded + manage_lifecycle=true -> emits Lemonade pull + Lemonade delete.
	plUnloaded := &Planner{
		Config:     cfg,
		Resolver:   resolver,
		Normalizer: canonical.New(nil),
	}
	planB, err := plUnloaded.Generate(context.Background(), locals, ranks)
	if err != nil {
		t.Fatalf("Generate unloaded: %v", err)
	}
	var gotLemPull, gotLemDel bool
	for _, a := range planB.Actions {
		if a.Action == model.ActionDownload && a.Runtime == model.SourceLemonade && a.RuntimeModelID == "user.qwen3-coder-32b-Q4_K_M" && a.Checkpoint == "bartowski/Qwen3-Coder-32B-GGUF:Q4_K_M" {
			gotLemPull = true
		}
		if a.Action == model.ActionDelete && a.Runtime == model.SourceLemonade && a.RuntimeModelID == "user.qwen2.5-coder-32b-Q4_K_M" {
			gotLemDel = true
		}
	}
	if !gotLemPull || !gotLemDel {
		t.Fatalf("expected Lemonade pull + delete actions, got %+v", planB.Actions)
	}
}

func TestBuildProfilesNormalizesHeterogeneousScales(t *testing.T) {
	entries := []model.RankEntry{
		// Fractional 0..1 source -> should scale x100 (0.80 -> 80.0, 0.90 -> 90.0)
		{Source: "frac_bench", ModelName: "Model-A-7B", CanonicalID: "model-a-7b", ScoreCoding: 0.80},
		{Source: "frac_bench", ModelName: "Model-B-7B", CanonicalID: "model-b-7b", ScoreCoding: 0.90},
		// High-scale Elo source (>100) -> scales proportionally to 0..100 (1000/1250*100 = 80.0, 1250/1250*100 = 100.0)
		{Source: "elo_bench", ModelName: "Model-A-7B", CanonicalID: "model-a-7b", ScoreCoding: 1000},
		{Source: "elo_bench", ModelName: "Model-B-7B", CanonicalID: "model-b-7b", ScoreCoding: 1250},
	}

	profiles := BuildProfiles(entries)
	gotA := profiles["model-a-7b"].ExternalScores.Coding
	gotB := profiles["model-b-7b"].ExternalScores.Coding
	if gotA != 80.0 {
		t.Errorf("model-a-7b normalized coding = %v, want 80.0", gotA)
	}
	if gotB != 95.0 {
		t.Errorf("model-b-7b normalized coding = %v, want 95.0", gotB)
	}
}
