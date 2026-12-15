package model

import "time"

// SourceType identifies where a local model was discovered.
const (
	SourceHFCache   = "hf_cache"
	SourceDirectory = "directory"
	SourceLemonade  = "lemonade"
)

// RankStatus reflects the lifecycle state of a model on external leaderboards.
const (
	StatusCurrent    = "current"
	StatusSuperseded = "superseded"
	StatusUnknown    = "unknown"
)

// Architecture categorizes model architecture.
const (
	ArchDense = "dense"
	ArchMoE   = "moe"
	ArchAny   = "any"
)

// PlanStatus tracks the lifecycle of a generated grooming plan.
const (
	PlanPending   = "pending"
	PlanApplied   = "applied"
	PlanDiscarded = "discarded"
)

// ActionType defines an executable grooming action.
type ActionType string

const (
	ActionDownload        ActionType = "download"
	ActionDownloadForEval ActionType = "download_for_eval"
	ActionTrash           ActionType = "trash"
	ActionDelete          ActionType = "delete"
	ActionKeep            ActionType = "keep"
	ActionSkip            ActionType = "skip"
)

// LocalModel represents a model file discovered locally.
type LocalModel struct {
	ID           string     `json:"id"`
	SourceType   string     `json:"source_type"`
	Path         string     `json:"path"`
	RepoID       string     `json:"repo_id,omitempty"`
	Filename     string     `json:"filename"`
	CanonicalID  string     `json:"canonical_id"`
	QuantLevel   string     `json:"quant_level,omitempty"`
	SizeBytes    int64      `json:"size_bytes"`
	LastUsedAt   *time.Time `json:"last_used_at,omitempty"`
	DiscoveredAt time.Time  `json:"discovered_at"`
	Pinned       bool       `json:"pinned"`
}

// RankEntry represents a benchmark ranking record from an external or local source.
type RankEntry struct {
	Source         string    `json:"source"`
	ModelName      string    `json:"model_name"`
	CanonicalID    string    `json:"canonical_id"`
	License        string    `json:"license,omitempty"`
	Status         string    `json:"status,omitempty"`
	Architecture   string    `json:"architecture,omitempty"`
	ParamsTotalB   float64   `json:"params_total_b,omitempty"`
	ParamsActiveB  float64   `json:"params_active_b,omitempty"`
	ContextLength  int       `json:"context_length,omitempty"`
	ScoreOverall   float64   `json:"score_overall,omitempty"`
	ScoreCoding    float64   `json:"score_coding,omitempty"`
	ScoreReasoning float64   `json:"score_reasoning,omitempty"`
	ScoreMath      float64   `json:"score_math,omitempty"`
	ScoreInstruct  float64   `json:"score_instruct,omitempty"`
	FetchedAt      time.Time `json:"fetched_at"`
}

// PlanFile describes an individual file within a single-file or multi-shard download action.
type PlanFile struct {
	Filename       string `json:"filename"`
	DownloadURL    string `json:"download_url"`
	TargetPath     string `json:"target_path"`
	ExpectedSHA256 string `json:"expected_sha256,omitempty"`
	SizeBytes      int64  `json:"size_bytes"`
}

// PlanAction is a single proposed change in a GroomPlan.
type PlanAction struct {
	SlotName       string     `json:"slot_name"`
	Action         ActionType `json:"action"`
	Runtime        string     `json:"runtime,omitempty"`          // "" (disk) or "lemonade"
	RuntimeModelID string     `json:"runtime_model_id,omitempty"` // e.g. "user.qwen3-coder-30b-a3b-Q5_K_M"
	Checkpoint     string     `json:"checkpoint,omitempty"`       // e.g. "bartowski/Repo-GGUF:Q5_K_M"
	Recipe         string     `json:"recipe,omitempty"`           // e.g. "llamacpp"
	CanonicalID    string     `json:"canonical_id"`
	RepoID         string     `json:"repo_id,omitempty"`
	Filename       string     `json:"filename,omitempty"`
	DownloadURL    string     `json:"download_url,omitempty"`
	TargetPath     string     `json:"target_path,omitempty"`
	ExpectedSHA256 string     `json:"expected_sha256,omitempty"`
	Files          []PlanFile `json:"files,omitempty"` // Populated for multi-shard GGUF downloads
	QuantLevel     string     `json:"quant_level,omitempty"`
	SizeBytes      int64      `json:"size_bytes"`
	Score          float64    `json:"score,omitempty"`
	ScoreDelta     float64    `json:"score_delta,omitempty"`
	ReplacesID     string     `json:"replaces_id,omitempty"`
	ReplacesPath   string     `json:"replaces_path,omitempty"`
	Reason         string     `json:"reason"`
}

// GroomPlan is a deterministic, reviewable set of grooming actions.
type GroomPlan struct {
	PlanID      string       `json:"plan_id"`
	CreatedAt   time.Time    `json:"created_at"`
	Status      string       `json:"status"`
	BytesToAdd  int64        `json:"bytes_to_add"`
	BytesToFree int64        `json:"bytes_to_free"`
	Actions     []PlanAction `json:"actions"`
}

// NetBytes returns the net disk delta (positive = grows disk, negative = frees disk).
func (p GroomPlan) NetBytes() int64 {
	return p.BytesToAdd - p.BytesToFree
}

// ExecutionLogEntry records an individual applied action for auditability.
type ExecutionLogEntry struct {
	ID         int64     `json:"id"`
	PlanID     string    `json:"plan_id"`
	Action     string    `json:"action"`
	TargetPath string    `json:"target_path"`
	SizeBytes  int64     `json:"size_bytes"`
	Result     string    `json:"result"`
	Detail     string    `json:"detail,omitempty"`
	ExecutedAt time.Time `json:"executed_at"`
}
