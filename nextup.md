# Next Up for `llm-groom`

All P1 functional gaps (HF cache blob-aware trashing, split-shard/subdirectory GGUF resolution & multi-shard apply, SQLite HF cache & `refresh_interval` enforcement, cross-source score scale normalization, Artificial Analysis v2 pagination, and pre-flight free disk space checks) are now implemented and covered by race-enabled unit tests.

Below is what remains.

---

## P0: Validate Against Real Local & Upstream Data

1. **Smoke-test against your real box (`scan`, `status`, `lemonade-server`)**
   - Copy `configs/example.yaml` to `~/.config/llm-groom/config.yaml` with your actual model dirs, hardware slots, and `lemonade.enabled: true`.
   - Verify `GET /api/v1/health` and `GET /api/v1/models` payloads against your installed `lemonade-server` version, and verify whether `POST /api/v1/pull` returns blocking JSON or streams SSE progress chunks.
2. **Align external leaderboard ingestors with live endpoints & save golden fixtures**
   - **BenchLM (`internal/ingest/benchlm.go`):** Confirm the exact live JSON/CSV export endpoint (`benchlm.ai/data` / API) and field names for `status` (`current` vs. `superseded`) and category scores.
   - **LiveBench (`internal/ingest/livebench.go`):** Verify the current live CSV URL (or Hugging Face dataset export) for LiveBench / LiveBench 2.0 and add fallback/auto-discovery if filenames include release dates.
   - **Local eval DB (`internal/ingest/localbench.go`):** Test against your actual `lemon-bench` SQLite database and verify quant-level vs. model-level score mapping.
3. **Commit the v0.1 baseline**
   - Review and commit the current working tree so future changes have a clean git history.

---

## P2: Ergonomics, Diagnostics & Automation

1. **Canonical Matching Diagnostics (`status --unmatched` / `doctor`)**
   - Surface local models that failed to match any leaderboard entry and suggest candidate `aliases.yaml` mappings so canonical ID drift is easy to resolve.
2. **Config Bootstrap & Plan Lifecycle Commands**
   - `llm-groom init`: Generate a starter `~/.config/llm-groom/config.yaml`, optionally detecting local `lemonade-server` on `:13305` and existing HF cache paths.
   - `llm-groom plans`, `llm-groom discard <plan-id>`, `llm-groom history`: Inspect pending/applied plans and `execution_log` audit history without querying SQLite manually.
3. **Cron / Systemd Timer Friendliness**
   - Add `--detailed-exitcode` to `llm-groom plan` (`0` = no changes, `2` = changes proposed, `1` = error) so scheduled systemd timers or cron jobs only notify when an upgrade or cleanup is available.
   - Ship example `systemd` user unit/timer files in `configs/`.
4. **CLI End-to-End Tests & `README.md`**
   - Add tests in `cmd/llm-groom/main_test.go` covering the full `scan -> sync -> status -> plan -> apply -> purge` loop against `httptest` mocks (both standalone and Lemonade-managed modes).
   - Expand `README.md` with install instructions, config examples (standalone vs. Lemonade `extra_models_dir` vs. Lemonade `manage_lifecycle`), and CLI usage.

---

## Completed

- [x] HF cache blob-aware trashing & split-shard sibling trashing (`internal/executor`)
- [x] Recursive subdirectory & split-shard GGUF resolution (`internal/hfclient`, `internal/planner`) and atomic multi-shard downloads (`internal/executor`)
- [x] Pre-flight free disk space check before downloads (`internal/executor/disk_unix.go`)
- [x] SQLite HF quant lookup cache (`plan --no-cache`) and `refresh_interval` tracking (`sync --force`) (`internal/db`, `internal/hfclient/cache.go`, `cmd/llm-groom`)
- [x] Cross-source score scale normalization for `0..1` fractional and `>100` Elo leaderboards (`internal/planner`)
- [x] Artificial Analysis v2 `/api/v2/language/models` endpoint with multi-page pagination (`internal/ingest/artificial.go`)
