# `llm-groom`: Automated Local LLM Lifecycle & Disk Grooming Utility

**Language:** Go (Golang 1.23+)  
**Storage:** SQLite (pure Go via `modernc.org/sqlite` — no CGO required)  
**Primary Goal:** Maintain an optimal, disk-efficient collection of locally hostable LLMs by ingesting machine-readable benchmark rankings, detecting superseded models, resolving matching quantizations on Hugging Face Hub, and producing safe, confirmable upgrade/prune plans tailored to local hardware slots.

---

## 1. Core Design Philosophy

1. **Declarative Hardware Slots, Not Blind Upgrades:**  
   Instead of trying to rank every model globally, the user defines *hardware slots* (e.g., `coding-3090`, `reasoning-strix-halo`, `fast-draft`). Each slot specifies a category, max memory/disk budget, architecture preference (dense vs. MoE), and acceptable quant range.
2. **Safety First (Plan/Apply Model):**  
   Inspired by Terraform, `llm-groom` strictly separates discovery and planning from disk mutation. Deletions never happen silently; `plan` writes a deterministic diff, and `apply` executes it with optional soft-delete/quarantine.
3. **Local Reality Overrides Cloud Hype:**  
   Public leaderboards propose candidates, but local benchmark databases (e.g., `lemon-bench` SQLite results) can pin or override eviction decisions so a leaderboard winner never replaces a model that actually performs better on local prompts.
4. **Zero-CGO Single Binary:**  
   Built as a clean Go binary with minimal dependencies so it can be run easily on Linux/macOS/Windows servers and scheduled via cron or systemd timers.

---

## 2. System Architecture

```text
                       ┌─────────────────────────────┐
                       │    Config (YAML / TOML)     │
                       │  Hardware Slots, Quant      │
                       │  Prefs, Trusted Uploaders   │
                       └──────────────┬──────────────┘
                                      │
┌──────────────────┐   ┌──────────────▼──────────────┐   ┌──────────────────┐
│  Local Scanners  │──▶│      Core Groom Engine      │◀──│  Rank Ingestors  │
│ - HF Cache       │   │                             │   │ - BenchLM JSON   │
│ - Lemonade Svr   │   │  1. Canonical ID Mapper     │   │ - Artificial An. │
│ - Ollama / Dir   │   │  2. Slot Eligibility Filter │   │ - LiveBench CSV  │
└──────────────────┘   │  3. Diff & Eviction Planner │   │ - Local SQLite   │
                       └──────────────┬──────────────┘   └──────────────────┘
                                      │
                       ┌──────────────▼──────────────┐
                       │     SQLite State Store      │
                       │  inventory, rankings,       │
                       │  canonical_map, plans, runs │
                       └──────────────┬──────────────┘
                                      │
                       ┌──────────────▼──────────────┐
                       │    HF Hub Quant Resolver    │
                       │  Resolves exact .gguf files │
                       │  & byte sizes for winners   │
                       └──────────────┬──────────────┘
                                      │
                       ┌──────────────▼──────────────┐
                       │   CLI Executor (Plan/Apply) │
                       │  Dry-run tables, downloads, │
                       │  verified sha256, pruning   │
                       └─────────────────────────────┘
```

---

## 3. Recommended Go Project Layout

```text
llm-groom/
├── cmd/
│   └── llm-groom/
│       └── main.go              # Entrypoint, Cobra/Kong CLI wiring
├── internal/
│   ├── config/                  # YAML/TOML config loader & validation
│   ├── db/                      # SQLite schema, migrations, queries
│   ├── model/                   # Shared domain structs (LocalModel, RankEntry, Plan)
│   ├── scanner/                 # Local disk & server inventory scanners
│   │   ├── hfcache.go           # Scans ~/.cache/huggingface/hub
│   │   ├── directory.go         # Scans custom GGUF directories
│   │   └── lemonade.go          # Queries local Lemonade Server API
│   ├── ingest/                  # External leaderboard & local eval fetchers
│   │   ├── benchlm.go           # BenchLM (Status: Current vs Superseded)
│   │   ├── artificial.go        # Artificial Analysis API
│   │   ├── livebench.go         # LiveBench monthly results
│   │   └── localbench.go        # Reads local eval SQLite (e.g. lemon-bench)
│   ├── canonical/               # Normalizes repo names & quant tags to base IDs
│   ├── planner/                 # Slot matching, scoring, eviction & diff engine
│   ├── hfclient/                # Hugging Face Hub API client (repo files, sizes)
│   └── executor/                # Safe downloader (resume/sha256) & pruner
├── configs/
│   └── example.yaml             # Sample multi-GPU / Strix Halo config
├── go.mod
└── Makefile
```

---

## 4. Configuration Schema (`~/.config/llm-groom/config.yaml`)

```yaml
storage:
  db_path: "~/.local/share/llm-groom/state.db"
  download_dir: "/mnt/models/gguf"
  hf_cache_dir: "~/.cache/huggingface/hub"
  trash_dir: "/mnt/models/.trash"       # Soft-delete target before permanent rm
  trash_retention_days: 7

sources:
  benchlm:
    enabled: true
    url: "https://benchlm.ai/api/models.json"
    refresh_interval: "24h"
  artificial_analysis:
    enabled: true
    api_key_env: "AA_API_KEY"
  livebench:
    enabled: true
    url: "https://livebench.ai/table_latest.csv"
  local_eval_db:
    enabled: true
    path: "~/projects/lemon-bench/results.db"

quant_preferences:
  trusted_uploaders:
    - "bartowski"
    - "unsloth"
    - "lmstudio-community"
    - "Qwen"
  preferred_order: ["Q6_K", "Q5_K_M", "Q4_K_M", "IQ4_XS"]
  allow_imatrix: true

slots:
  - name: "coding-dense-3090"
    category: "coding"
    max_disk_gb: 22.0
    max_vram_gb: 23.0
    architecture: "dense"               # dense | moe | any
    min_context: 32768
    keep_count: 1
    weights:
      coding: 0.65
      reasoning: 0.20
      instruction: 0.15
    pinned_models: []                   # Never auto-evict these canonical IDs

  - name: "reasoning-moe-halo"
    category: "reasoning"
    max_disk_gb: 60.0
    max_vram_gb: 96.0
    architecture: "moe"
    min_context: 65536
    keep_count: 2
    weights:
      reasoning: 0.50
      coding: 0.30
      math: 0.20
```

---

## 5. SQLite Schema

```sql
-- Locally discovered model files
CREATE TABLE local_models (
    id              TEXT PRIMARY KEY,       -- sha256 or path hash
    source_type     TEXT NOT NULL,          -- 'hf_cache' | 'directory' | 'lemonade'
    path            TEXT NOT NULL,
    repo_id         TEXT,                   -- e.g. 'bartowski/Qwen2.5-Coder-32B-Instruct-GGUF'
    filename        TEXT NOT NULL,
    canonical_id    TEXT,                   -- normalized family/version/size
    quant_level     TEXT,                   -- e.g. 'Q5_K_M'
    size_bytes      INTEGER NOT NULL,
    last_used_at    DATETIME,
    discovered_at   DATETIME NOT NULL,
    pinned          BOOLEAN DEFAULT 0
);

-- External leaderboard snapshots
CREATE TABLE rank_entries (
    source          TEXT NOT NULL,          -- 'benchlm' | 'livebench' | 'artificial' | 'local'
    model_name      TEXT NOT NULL,
    canonical_id    TEXT NOT NULL,
    license         TEXT,                   -- 'open' | 'closed'
    status          TEXT,                   -- 'current' | 'superseded'
    architecture    TEXT,                   -- 'dense' | 'moe'
    params_total_b  REAL,
    params_active_b REAL,
    context_length  INTEGER,
    score_overall   REAL,
    score_coding    REAL,
    score_reasoning REAL,
    score_math      REAL,
    score_instruct  REAL,
    fetched_at      DATETIME NOT NULL,
    PRIMARY KEY (source, canonical_id)
);

-- Generated grooming plans
CREATE TABLE groom_plans (
    plan_id         TEXT PRIMARY KEY,
    created_at      DATETIME NOT NULL,
    status          TEXT NOT NULL,          -- 'pending' | 'applied' | 'discarded'
    bytes_to_add    INTEGER NOT NULL,
    bytes_to_free   INTEGER NOT NULL,
    plan_json       TEXT NOT NULL           -- serialized actions[]
);

-- Audit log of actual downloads/deletions
CREATE TABLE execution_log (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    plan_id         TEXT NOT NULL,
    action          TEXT NOT NULL,          -- 'download' | 'trash' | 'delete' | 'skip'
    target_path     TEXT NOT NULL,
    size_bytes      INTEGER,
    result          TEXT NOT NULL,          -- 'ok' | 'error'
    detail          TEXT,
    executed_at     DATETIME NOT NULL
);
```

---

## 6. Key Algorithmic Challenges & Solutions

### A. Canonical Model ID Normalization (`internal/canonical`)
The hardest problem in the entire system is matching:
* `Qwen/Qwen3-Coder-30B-A3B-Instruct` (Leaderboard)
* `bartowski/Qwen3-Coder-30B-A3B-Instruct-GGUF` (HF Repo)
* `Qwen3-Coder-30B-A3B-Instruct-Q5_K_M.gguf` (Local File)

**Strategy:**
1. Strip uploader prefix (`bartowski/`, `unsloth/`).
2. Strip suffixes (`-GGUF`, `-Instruct`, `-Chat`, `-AWQ`, `-EXL2`, quant regex `-(I?Q\d_[A-Z0-9_]+|F16|BF16)\.gguf$`).
3. Extract structured metadata: `{family, version, total_params, active_params}`.
4. Maintain an optional small user-editable `aliases.yaml` for edge cases where leaderboard names diverge from HF repo names.

### B. Quant Resolution (`internal/hfclient`)
Once a winning `canonical_id` is selected for a slot:
1. Query `https://huggingface.co/api/models` filtering by `trusted_uploaders` and `gguf` tag.
2. Fetch file tree (`/api/models/{repo}/tree/main`) to get exact `.gguf` filenames and byte sizes.
3. Walk `preferred_order` (`Q6_K` → `Q5_K_M` → `Q4_K_M` → `IQ4_XS`).
4. Pick the **highest-quality quant** whose `size_bytes` fits inside `slot.max_disk_gb` (and `slot.max_vram_gb` minus KV-cache headroom).

### C. Eviction & Anti-Churn Logic (`internal/planner`)
To prevent downloading 40 GB every week for a +0.2% benchmark fluctuation:
* **Minimum Score Delta Threshold:** Require a candidate to beat the incumbent by at least `Δ >= 2.0` weighted points (configurable per slot), OR for the incumbent to be explicitly marked `superseded` on BenchLM.
* **Local Eval Veto:** If the incumbent has a local `lemon-bench` score and the candidate does not, flag the action as `download_for_eval` rather than `replace`.

---

## 7. CLI Command Surface

| Command | Purpose |
| :--- | :--- |
| `llm-groom scan` | Scans local HF cache, directories, and Lemonade Server; updates `local_models`. |
| `llm-groom sync` | Fetches latest rankings from configured external sources & local eval DB. |
| `llm-groom status` | Displays current local inventory mapped to slots, disk usage, and superseded flags. |
| `llm-groom plan` | Generates a dry-run diff showing upgrades, downloads, evictions, and net disk delta. |
| `llm-groom plan --json` | Emits machine-readable plan JSON for scripting or notifications. |
| `llm-groom apply <plan-id>` | Executes downloads first (with resume & SHA-256 check), verifies, then moves old files to `trash_dir`. |
| `llm-groom purge` | Permanently deletes files in `trash_dir` older than `trash_retention_days`. |
| `llm-groom pin <model>` | Marks a local model as pinned so it is never auto-evicted. |

---

## 8. Phased Implementation Roadmap

### Phase 1: Inventory & Disk Visibility (MVP)
* Set up Go module, Cobra CLI, YAML config, and `modernc.org/sqlite` migrations.
* Implement `scanner/directory.go` and `scanner/hfcache.go`.
* Implement `internal/canonical` regex parser for GGUF filenames and quant tags.
* Deliver working `llm-groom scan` and `llm-groom status` commands.

### Phase 2: Leaderboard Ingestion & Superseded Detection
* Implement `ingest/benchlm.go` (JSON) and `ingest/livebench.go` (CSV).
* Map `rank_entries` to `local_models` via `canonical_id`.
* Highlight superseded local models and reclaimable gigabytes in `status`.

### Phase 3: Quant Resolution & Dry-Run Planner
* Implement `internal/hfclient` using Hugging Face Hub REST API.
* Implement `internal/planner` with slot scoring, `keep_count`, minimum score delta, and exact byte-size matching.
* Deliver `llm-groom plan` with clear terminal tables (net disk delta, score delta, uploader, quant).

### Phase 4: Safe Execution & Local Integration
* Implement resumable HTTP downloads with progress bars and checksum verification.
* Implement `trash_dir` soft-delete and `llm-groom purge`.
* Add `scanner/lemonade.go` and `ingest/localbench.go` so local benchmarks act as the ultimate tie-breaker.