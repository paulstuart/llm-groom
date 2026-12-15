package db

import (
	"context"
	"testing"
	"time"

	"github.com/paulstuart/llm-groom/internal/model"
)

func TestStoreCRUDAndPinPreservation(t *testing.T) {
	store, err := Open(":memory:")
	if err != nil {
		t.Fatalf("Open memory db: %v", err)
	}
	defer func() { _ = store.Close() }()

	ctx := context.Background()
	now := time.Now().UTC().Truncate(time.Second)

	models := []model.LocalModel{
		{
			ID:           "id-1",
			SourceType:   model.SourceDirectory,
			Path:         "/models/qwen3-coder-30b-a3b-Q5_K_M.gguf",
			Filename:     "qwen3-coder-30b-a3b-Q5_K_M.gguf",
			CanonicalID:  "qwen3-coder-30b-a3b",
			QuantLevel:   "Q5_K_M",
			SizeBytes:    20_000_000_000,
			DiscoveredAt: now,
		},
	}

	if err := store.ReplaceSourceModels(ctx, model.SourceDirectory, models); err != nil {
		t.Fatalf("ReplaceSourceModels: %v", err)
	}

	n, err := store.SetModelPinned(ctx, "qwen3-coder-30b-a3b", true)
	if err != nil || n != 1 {
		t.Fatalf("SetModelPinned: n=%d err=%v", n, err)
	}

	// Rescanning same source must preserve pinned=true.
	if err := store.ReplaceSourceModels(ctx, model.SourceDirectory, models); err != nil {
		t.Fatalf("ReplaceSourceModels rescan: %v", err)
	}

	listed, err := store.ListLocalModels(ctx)
	if err != nil || len(listed) != 1 {
		t.Fatalf("ListLocalModels: len=%d err=%v", len(listed), err)
	}
	if !listed[0].Pinned {
		t.Fatal("expected pin flag to be preserved across rescans")
	}

	// Rank entries upsert & list.
	if err := store.UpsertRankEntries(ctx, []model.RankEntry{
		{
			Source:       "benchlm",
			ModelName:    "Qwen/Qwen3-Coder-30B-A3B-Instruct",
			CanonicalID:  "qwen3-coder-30b-a3b",
			License:      "open",
			Status:       model.StatusCurrent,
			Architecture: model.ArchMoE,
			ScoreCoding:  88.5,
			ScoreOverall: 85.0,
			FetchedAt:    now,
		},
	}); err != nil {
		t.Fatalf("UpsertRankEntries: %v", err)
	}
	ranks, err := store.ListRankEntries(ctx)
	if err != nil || len(ranks) != 1 || ranks[0].ScoreCoding != 88.5 {
		t.Fatalf("ListRankEntries: %+v err=%v", ranks, err)
	}

	// Plan save & retrieve.
	plan := model.GroomPlan{
		PlanID:      "plan-test-1",
		CreatedAt:   now,
		Status:      model.PlanPending,
		BytesToAdd:  1000,
		BytesToFree: 500,
		Actions: []model.PlanAction{
			{SlotName: "coding", Action: model.ActionKeep, CanonicalID: "qwen3-coder-30b-a3b", Reason: "pinned"},
		},
	}
	if err := store.SavePlan(ctx, plan); err != nil {
		t.Fatalf("SavePlan: %v", err)
	}
	gotPlan, err := store.GetPlan(ctx, "plan-test-1")
	if err != nil || gotPlan == nil || len(gotPlan.Actions) != 1 {
		t.Fatalf("GetPlan: %+v err=%v", gotPlan, err)
	}

	// Sync state tracking.
	if err := store.SetSourceLastSynced(ctx, "benchlm", now, 42); err != nil {
		t.Fatalf("SetSourceLastSynced: %v", err)
	}
	ts, ok, err := store.GetSourceLastSynced(ctx, "benchlm")
	if err != nil || !ok || !ts.Equal(now) {
		t.Fatalf("GetSourceLastSynced: ts=%v ok=%v err=%v", ts, ok, err)
	}

	// HF quant cache hit and TTL expiry.
	if err := store.SetHFQuantCache(ctx, "key-1", `{"found":true}`, now); err != nil {
		t.Fatalf("SetHFQuantCache: %v", err)
	}
	val, hit, err := store.GetHFQuantCache(ctx, "key-1", time.Hour, now.Add(30*time.Minute))
	if err != nil || !hit || val != `{"found":true}` {
		t.Fatalf("expected cache hit, got val=%q hit=%v err=%v", val, hit, err)
	}
	_, hitExpired, err := store.GetHFQuantCache(ctx, "key-1", time.Hour, now.Add(2*time.Hour))
	if err != nil || hitExpired {
		t.Fatalf("expected expired cache miss, got hit=%v err=%v", hitExpired, err)
	}
}
