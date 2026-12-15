package db

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"time"

	_ "modernc.org/sqlite"

	"github.com/paulstuart/llm-groom/internal/model"
)

// Store wraps the SQLite database used by llm-groom.
type Store struct {
	sqlDB *sql.DB
}

// Open opens or creates the SQLite database at path and applies migrations.
func Open(path string) (*Store, error) {
	if path != ":memory:" {
		dir := filepath.Dir(path)
		if err := os.MkdirAll(dir, 0o755); err != nil {
			return nil, fmt.Errorf("create db directory %s: %w", dir, err)
		}
	}

	dsn := path
	if path != ":memory:" {
		dsn = fmt.Sprintf("file:%s?_pragma=busy_timeout(5000)&_pragma=journal_mode(WAL)", path)
	}

	sqlDB, err := sql.Open("sqlite", dsn)
	if err != nil {
		return nil, fmt.Errorf("open sqlite %s: %w", path, err)
	}
	sqlDB.SetMaxOpenConns(1)

	s := &Store{sqlDB: sqlDB}
	if err := s.migrate(context.Background()); err != nil {
		_ = sqlDB.Close()
		return nil, err
	}
	return s, nil
}

// Close closes the underlying database handle.
func (s *Store) Close() error {
	return s.sqlDB.Close()
}

var migrations = []string{
	`CREATE TABLE IF NOT EXISTS local_models (
		id              TEXT PRIMARY KEY,
		source_type     TEXT NOT NULL,
		path            TEXT NOT NULL,
		repo_id         TEXT,
		filename        TEXT NOT NULL,
		canonical_id    TEXT,
		quant_level     TEXT,
		size_bytes      INTEGER NOT NULL,
		last_used_at    DATETIME,
		discovered_at   DATETIME NOT NULL,
		pinned          BOOLEAN DEFAULT 0
	);`,
	`CREATE INDEX IF NOT EXISTS idx_local_models_canonical ON local_models(canonical_id);`,
	`CREATE INDEX IF NOT EXISTS idx_local_models_source ON local_models(source_type);`,
	`CREATE TABLE IF NOT EXISTS rank_entries (
		source          TEXT NOT NULL,
		model_name      TEXT NOT NULL,
		canonical_id    TEXT NOT NULL,
		license         TEXT,
		status          TEXT,
		architecture    TEXT,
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
	);`,
	`CREATE INDEX IF NOT EXISTS idx_rank_entries_canonical ON rank_entries(canonical_id);`,
	`CREATE TABLE IF NOT EXISTS groom_plans (
		plan_id         TEXT PRIMARY KEY,
		created_at      DATETIME NOT NULL,
		status          TEXT NOT NULL,
		bytes_to_add    INTEGER NOT NULL,
		bytes_to_free   INTEGER NOT NULL,
		plan_json       TEXT NOT NULL
	);`,
	`CREATE TABLE IF NOT EXISTS execution_log (
		id              INTEGER PRIMARY KEY AUTOINCREMENT,
		plan_id         TEXT NOT NULL,
		action          TEXT NOT NULL,
		target_path     TEXT NOT NULL,
		size_bytes      INTEGER,
		result          TEXT NOT NULL,
		detail          TEXT,
		executed_at     DATETIME NOT NULL
	);`,
	`CREATE INDEX IF NOT EXISTS idx_execution_log_plan ON execution_log(plan_id);`,
	`CREATE TABLE IF NOT EXISTS source_sync_state (
		source          TEXT PRIMARY KEY,
		last_synced_at  DATETIME NOT NULL,
		entry_count     INTEGER NOT NULL
	);`,
	`CREATE TABLE IF NOT EXISTS hf_quant_cache (
		cache_key       TEXT PRIMARY KEY,
		payload_json    TEXT NOT NULL,
		fetched_at      DATETIME NOT NULL
	);`,
}

func (s *Store) migrate(ctx context.Context) error {
	for i, stmt := range migrations {
		if _, err := s.sqlDB.ExecContext(ctx, stmt); err != nil {
			return fmt.Errorf("migration %d failed: %w", i, err)
		}
	}
	return nil
}

// ReplaceSourceModels replaces all local_models rows for a given sourceType while preserving pinned flags.
func (s *Store) ReplaceSourceModels(ctx context.Context, sourceType string, models []model.LocalModel) error {
	tx, err := s.sqlDB.BeginTx(ctx, nil)
	if err != nil {
		return err
	}
	defer func() { _ = tx.Rollback() }()

	// Remember previously pinned IDs and paths so rescans never lose user pins.
	pinnedIDs := make(map[string]bool)
	pinnedPaths := make(map[string]bool)
	rows, err := tx.QueryContext(ctx, `SELECT id, path FROM local_models WHERE source_type = ? AND pinned = 1`, sourceType)
	if err != nil {
		return err
	}
	for rows.Next() {
		var id, p string
		if err := rows.Scan(&id, &p); err != nil {
			_ = rows.Close()
			return err
		}
		pinnedIDs[id] = true
		pinnedPaths[p] = true
	}
	if err := rows.Close(); err != nil {
		return err
	}

	if _, err := tx.ExecContext(ctx, `DELETE FROM local_models WHERE source_type = ?`, sourceType); err != nil {
		return err
	}

	stmt, err := tx.PrepareContext(ctx, `
		INSERT INTO local_models (
			id, source_type, path, repo_id, filename, canonical_id, quant_level,
			size_bytes, last_used_at, discovered_at, pinned
		) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
		ON CONFLICT(id) DO UPDATE SET
			source_type = excluded.source_type,
			path = excluded.path,
			repo_id = excluded.repo_id,
			filename = excluded.filename,
			canonical_id = excluded.canonical_id,
			quant_level = excluded.quant_level,
			size_bytes = excluded.size_bytes,
			last_used_at = COALESCE(excluded.last_used_at, local_models.last_used_at),
			discovered_at = excluded.discovered_at,
			pinned = local_models.pinned OR excluded.pinned
	`)
	if err != nil {
		return err
	}
	defer func() { _ = stmt.Close() }()

	for _, m := range models {
		pinned := m.Pinned || pinnedIDs[m.ID] || pinnedPaths[m.Path]
		var lastUsed any
		if m.LastUsedAt != nil {
			lastUsed = m.LastUsedAt.UTC().Format(time.RFC3339)
		}
		if _, err := stmt.ExecContext(ctx,
			m.ID, m.SourceType, m.Path, m.RepoID, m.Filename, m.CanonicalID, m.QuantLevel,
			m.SizeBytes, lastUsed, m.DiscoveredAt.UTC().Format(time.RFC3339), boolToInt(pinned),
		); err != nil {
			return err
		}
	}

	return tx.Commit()
}

// UpsertLocalModel inserts or updates a single local model.
func (s *Store) UpsertLocalModel(ctx context.Context, m model.LocalModel) error {
	var lastUsed any
	if m.LastUsedAt != nil {
		lastUsed = m.LastUsedAt.UTC().Format(time.RFC3339)
	}
	_, err := s.sqlDB.ExecContext(ctx, `
		INSERT INTO local_models (
			id, source_type, path, repo_id, filename, canonical_id, quant_level,
			size_bytes, last_used_at, discovered_at, pinned
		) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
		ON CONFLICT(id) DO UPDATE SET
			source_type = excluded.source_type,
			path = excluded.path,
			repo_id = excluded.repo_id,
			filename = excluded.filename,
			canonical_id = excluded.canonical_id,
			quant_level = excluded.quant_level,
			size_bytes = excluded.size_bytes,
			last_used_at = COALESCE(excluded.last_used_at, local_models.last_used_at),
			discovered_at = excluded.discovered_at,
			pinned = local_models.pinned OR excluded.pinned
	`, m.ID, m.SourceType, m.Path, m.RepoID, m.Filename, m.CanonicalID, m.QuantLevel,
		m.SizeBytes, lastUsed, m.DiscoveredAt.UTC().Format(time.RFC3339), boolToInt(m.Pinned))
	return err
}

// DeleteLocalModelByPath removes a model entry by its path after trash/delete.
func (s *Store) DeleteLocalModelByPath(ctx context.Context, path string) error {
	_, err := s.sqlDB.ExecContext(ctx, `DELETE FROM local_models WHERE path = ?`, path)
	return err
}

// ListLocalModels returns all discovered local models ordered by size descending.
func (s *Store) ListLocalModels(ctx context.Context) ([]model.LocalModel, error) {
	rows, err := s.sqlDB.QueryContext(ctx, `
		SELECT id, source_type, path, COALESCE(repo_id, ''), filename, COALESCE(canonical_id, ''),
		       COALESCE(quant_level, ''), size_bytes, last_used_at, discovered_at, pinned
		FROM local_models
		ORDER BY size_bytes DESC, filename ASC
	`)
	if err != nil {
		return nil, err
	}
	defer func() { _ = rows.Close() }()

	var out []model.LocalModel
	for rows.Next() {
		var m model.LocalModel
		var lastUsed sql.NullString
		var discovered string
		var pinned int
		if err := rows.Scan(
			&m.ID, &m.SourceType, &m.Path, &m.RepoID, &m.Filename, &m.CanonicalID,
			&m.QuantLevel, &m.SizeBytes, &lastUsed, &discovered, &pinned,
		); err != nil {
			return nil, err
		}
		if lastUsed.Valid && lastUsed.String != "" {
			if t, err := parseTime(lastUsed.String); err == nil {
				m.LastUsedAt = &t
			}
		}
		if t, err := parseTime(discovered); err == nil {
			m.DiscoveredAt = t
		}
		m.Pinned = pinned != 0
		out = append(out, m)
	}
	return out, rows.Err()
}

// SetModelPinned updates the pinned state of local models matching id, canonical_id, filename, or path.
func (s *Store) SetModelPinned(ctx context.Context, query string, pinned bool) (int64, error) {
	res, err := s.sqlDB.ExecContext(ctx, `
		UPDATE local_models
		SET pinned = ?
		WHERE id = ? OR canonical_id = ? OR filename = ? OR path = ?
	`, boolToInt(pinned), query, query, query, query)
	if err != nil {
		return 0, err
	}
	return res.RowsAffected()
}

// UpsertRankEntries writes a batch of rank entries inside a transaction.
func (s *Store) UpsertRankEntries(ctx context.Context, entries []model.RankEntry) error {
	if len(entries) == 0 {
		return nil
	}
	tx, err := s.sqlDB.BeginTx(ctx, nil)
	if err != nil {
		return err
	}
	defer func() { _ = tx.Rollback() }()

	stmt, err := tx.PrepareContext(ctx, `
		INSERT INTO rank_entries (
			source, model_name, canonical_id, license, status, architecture,
			params_total_b, params_active_b, context_length,
			score_overall, score_coding, score_reasoning, score_math, score_instruct,
			fetched_at
		) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
		ON CONFLICT(source, canonical_id) DO UPDATE SET
			model_name = excluded.model_name,
			license = excluded.license,
			status = excluded.status,
			architecture = excluded.architecture,
			params_total_b = excluded.params_total_b,
			params_active_b = excluded.params_active_b,
			context_length = excluded.context_length,
			score_overall = excluded.score_overall,
			score_coding = excluded.score_coding,
			score_reasoning = excluded.score_reasoning,
			score_math = excluded.score_math,
			score_instruct = excluded.score_instruct,
			fetched_at = excluded.fetched_at
	`)
	if err != nil {
		return err
	}
	defer func() { _ = stmt.Close() }()

	for _, e := range entries {
		fetched := e.FetchedAt
		if fetched.IsZero() {
			fetched = time.Now().UTC()
		}
		if _, err := stmt.ExecContext(ctx,
			e.Source, e.ModelName, e.CanonicalID, e.License, e.Status, e.Architecture,
			e.ParamsTotalB, e.ParamsActiveB, e.ContextLength,
			e.ScoreOverall, e.ScoreCoding, e.ScoreReasoning, e.ScoreMath, e.ScoreInstruct,
			fetched.UTC().Format(time.RFC3339),
		); err != nil {
			return err
		}
	}

	return tx.Commit()
}

// ListRankEntries returns all stored rank entries.
func (s *Store) ListRankEntries(ctx context.Context) ([]model.RankEntry, error) {
	rows, err := s.sqlDB.QueryContext(ctx, `
		SELECT source, model_name, canonical_id, COALESCE(license, ''), COALESCE(status, ''),
		       COALESCE(architecture, ''), COALESCE(params_total_b, 0), COALESCE(params_active_b, 0),
		       COALESCE(context_length, 0), COALESCE(score_overall, 0), COALESCE(score_coding, 0),
		       COALESCE(score_reasoning, 0), COALESCE(score_math, 0), COALESCE(score_instruct, 0),
		       fetched_at
		FROM rank_entries
		ORDER BY score_overall DESC, canonical_id ASC
	`)
	if err != nil {
		return nil, err
	}
	defer func() { _ = rows.Close() }()

	var out []model.RankEntry
	for rows.Next() {
		var e model.RankEntry
		var fetched string
		if err := rows.Scan(
			&e.Source, &e.ModelName, &e.CanonicalID, &e.License, &e.Status,
			&e.Architecture, &e.ParamsTotalB, &e.ParamsActiveB,
			&e.ContextLength, &e.ScoreOverall, &e.ScoreCoding,
			&e.ScoreReasoning, &e.ScoreMath, &e.ScoreInstruct,
			&fetched,
		); err != nil {
			return nil, err
		}
		if t, err := parseTime(fetched); err == nil {
			e.FetchedAt = t
		}
		out = append(out, e)
	}
	return out, rows.Err()
}

// SavePlan persists a generated grooming plan.
func (s *Store) SavePlan(ctx context.Context, p model.GroomPlan) error {
	raw, err := json.Marshal(p.Actions)
	if err != nil {
		return err
	}
	_, err = s.sqlDB.ExecContext(ctx, `
		INSERT INTO groom_plans (plan_id, created_at, status, bytes_to_add, bytes_to_free, plan_json)
		VALUES (?, ?, ?, ?, ?, ?)
		ON CONFLICT(plan_id) DO UPDATE SET
			status = excluded.status,
			bytes_to_add = excluded.bytes_to_add,
			bytes_to_free = excluded.bytes_to_free,
			plan_json = excluded.plan_json
	`, p.PlanID, p.CreatedAt.UTC().Format(time.RFC3339), p.Status, p.BytesToAdd, p.BytesToFree, string(raw))
	return err
}

// GetPlan retrieves a plan by its ID.
func (s *Store) GetPlan(ctx context.Context, planID string) (*model.GroomPlan, error) {
	row := s.sqlDB.QueryRowContext(ctx, `
		SELECT plan_id, created_at, status, bytes_to_add, bytes_to_free, plan_json
		FROM groom_plans
		WHERE plan_id = ?
	`, planID)
	return scanPlan(row)
}

// LatestPendingPlan returns the most recently created pending plan, if any.
func (s *Store) LatestPendingPlan(ctx context.Context) (*model.GroomPlan, error) {
	row := s.sqlDB.QueryRowContext(ctx, `
		SELECT plan_id, created_at, status, bytes_to_add, bytes_to_free, plan_json
		FROM groom_plans
		WHERE status = ?
		ORDER BY created_at DESC
		LIMIT 1
	`, model.PlanPending)
	return scanPlan(row)
}

func scanPlan(row *sql.Row) (*model.GroomPlan, error) {
	var p model.GroomPlan
	var created, raw string
	if err := row.Scan(&p.PlanID, &created, &p.Status, &p.BytesToAdd, &p.BytesToFree, &raw); err != nil {
		if errors.Is(err, sql.ErrNoRows) {
			return nil, nil
		}
		return nil, err
	}
	if t, err := parseTime(created); err == nil {
		p.CreatedAt = t
	}
	if err := json.Unmarshal([]byte(raw), &p.Actions); err != nil {
		return nil, fmt.Errorf("unmarshal plan %s actions: %w", p.PlanID, err)
	}
	return &p, nil
}

// UpdatePlanStatus updates the status column of a saved plan.
func (s *Store) UpdatePlanStatus(ctx context.Context, planID, status string) error {
	_, err := s.sqlDB.ExecContext(ctx, `UPDATE groom_plans SET status = ? WHERE plan_id = ?`, status, planID)
	return err
}

// InsertExecutionLog writes an audit entry.
func (s *Store) InsertExecutionLog(ctx context.Context, entry model.ExecutionLogEntry) error {
	ts := entry.ExecutedAt
	if ts.IsZero() {
		ts = time.Now().UTC()
	}
	_, err := s.sqlDB.ExecContext(ctx, `
		INSERT INTO execution_log (plan_id, action, target_path, size_bytes, result, detail, executed_at)
		VALUES (?, ?, ?, ?, ?, ?, ?)
	`, entry.PlanID, entry.Action, entry.TargetPath, entry.SizeBytes, entry.Result, entry.Detail, ts.UTC().Format(time.RFC3339))
	return err
}

// ListExecutionLogs returns audit entries for a given plan ID.
func (s *Store) ListExecutionLogs(ctx context.Context, planID string) ([]model.ExecutionLogEntry, error) {
	rows, err := s.sqlDB.QueryContext(ctx, `
		SELECT id, plan_id, action, target_path, COALESCE(size_bytes, 0), result, COALESCE(detail, ''), executed_at
		FROM execution_log
		WHERE plan_id = ?
		ORDER BY id ASC
	`, planID)
	if err != nil {
		return nil, err
	}
	defer func() { _ = rows.Close() }()

	var out []model.ExecutionLogEntry
	for rows.Next() {
		var e model.ExecutionLogEntry
		var ts string
		if err := rows.Scan(&e.ID, &e.PlanID, &e.Action, &e.TargetPath, &e.SizeBytes, &e.Result, &e.Detail, &ts); err != nil {
			return nil, err
		}
		if t, err := parseTime(ts); err == nil {
			e.ExecutedAt = t
		}
		out = append(out, e)
	}
	return out, rows.Err()
}

// GetSourceLastSynced returns the timestamp of the last successful sync for a ranking source.
func (s *Store) GetSourceLastSynced(ctx context.Context, source string) (time.Time, bool, error) {
	var raw string
	err := s.sqlDB.QueryRowContext(ctx, `SELECT last_synced_at FROM source_sync_state WHERE source = ?`, source).Scan(&raw)
	if errors.Is(err, sql.ErrNoRows) {
		return time.Time{}, false, nil
	}
	if err != nil {
		return time.Time{}, false, err
	}
	t, err := parseTime(raw)
	if err != nil {
		return time.Time{}, false, err
	}
	return t, true, nil
}

// SetSourceLastSynced records a successful sync timestamp and entry count for a ranking source.
func (s *Store) SetSourceLastSynced(ctx context.Context, source string, syncedAt time.Time, entryCount int) error {
	_, err := s.sqlDB.ExecContext(ctx, `
		INSERT INTO source_sync_state (source, last_synced_at, entry_count)
		VALUES (?, ?, ?)
		ON CONFLICT(source) DO UPDATE SET
			last_synced_at = excluded.last_synced_at,
			entry_count = excluded.entry_count
	`, source, syncedAt.UTC().Format(time.RFC3339), entryCount)
	return err
}

// GetHFQuantCache retrieves a cached HF quant resolution JSON payload if it is newer than maxAge.
func (s *Store) GetHFQuantCache(ctx context.Context, key string, maxAge time.Duration, now time.Time) (string, bool, error) {
	var payload, fetchedRaw string
	err := s.sqlDB.QueryRowContext(ctx, `SELECT payload_json, fetched_at FROM hf_quant_cache WHERE cache_key = ?`, key).Scan(&payload, &fetchedRaw)
	if errors.Is(err, sql.ErrNoRows) {
		return "", false, nil
	}
	if err != nil {
		return "", false, err
	}
	fetchedAt, err := parseTime(fetchedRaw)
	if err != nil {
		return "", false, nil
	}
	if maxAge > 0 && now.Sub(fetchedAt) > maxAge {
		return "", false, nil
	}
	return payload, true, nil
}

// SetHFQuantCache stores a cached HF quant resolution JSON payload.
func (s *Store) SetHFQuantCache(ctx context.Context, key, payloadJSON string, fetchedAt time.Time) error {
	_, err := s.sqlDB.ExecContext(ctx, `
		INSERT INTO hf_quant_cache (cache_key, payload_json, fetched_at)
		VALUES (?, ?, ?)
		ON CONFLICT(cache_key) DO UPDATE SET
			payload_json = excluded.payload_json,
			fetched_at = excluded.fetched_at
	`, key, payloadJSON, fetchedAt.UTC().Format(time.RFC3339))
	return err
}

func boolToInt(b bool) int {
	if b {
		return 1
	}
	return 0
}

func parseTime(v string) (time.Time, error) {
	if t, err := time.Parse(time.RFC3339, v); err == nil {
		return t, nil
	}
	return time.Parse("2006-01-02 15:04:05", v)
}
