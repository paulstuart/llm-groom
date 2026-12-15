package ingest

import (
	"context"
	"database/sql"
	"errors"
	"fmt"
	"os"
	"strings"
	"time"

	_ "modernc.org/sqlite"

	"github.com/paulstuart/llm-groom/internal/canonical"
	"github.com/paulstuart/llm-groom/internal/model"
)

// LocalBenchIngestor reads local evaluation scores from a SQLite database (e.g. lemon-bench).
type LocalBenchIngestor struct {
	DBPath     string
	Normalizer *canonical.Normalizer
}

func (l *LocalBenchIngestor) Name() string { return "local" }

// Fetch opens the external SQLite database read-only and extracts per-model scores.
// It inspects table/column names flexibly to support common local benchmark schemas:
//   - wide table: (model / model_name, score_overall / score, score_coding, score_reasoning, score_math, score_instruct)
//   - long table: (model / model_name, category, score)
func (l *LocalBenchIngestor) Fetch(ctx context.Context) ([]model.RankEntry, error) {
	if l.DBPath == "" {
		return nil, nil
	}
	if _, err := os.Stat(l.DBPath); errors.Is(err, os.ErrNotExist) {
		return nil, fmt.Errorf("local eval db not found: %s", l.DBPath)
	}

	norm := l.Normalizer
	if norm == nil {
		norm = canonical.New(nil)
	}

	dsn := fmt.Sprintf("file:%s?mode=ro&_pragma=busy_timeout(3000)", l.DBPath)
	conn, err := sql.Open("sqlite", dsn)
	if err != nil {
		return nil, fmt.Errorf("open local eval db: %w", err)
	}
	defer func() { _ = conn.Close() }()

	tableName, cols, err := discoverEvalTable(ctx, conn)
	if err != nil {
		return nil, err
	}
	if tableName == "" {
		return nil, fmt.Errorf("no recognizable benchmark results table found in %s", l.DBPath)
	}

	modelCol := firstCol(cols, "model_name", "model", "model_id", "canonical_id")
	if modelCol == "" {
		return nil, fmt.Errorf("table %q in %s has no model column", tableName, l.DBPath)
	}

	now := time.Now().UTC()

	// Case 1: Long-form table with category + score columns.
	catCol := firstCol(cols, "category", "task", "benchmark", "suite")
	scoreCol := firstCol(cols, "score", "score_overall", "overall", "accuracy", "pass_rate")
	if catCol != "" && scoreCol != "" {
		return readLongEvalTable(ctx, conn, tableName, modelCol, catCol, scoreCol, norm, now)
	}

	// Case 2: Wide-form table with per-dimension score columns.
	return readWideEvalTable(ctx, conn, tableName, modelCol, cols, norm, now)
}

func discoverEvalTable(ctx context.Context, conn *sql.DB) (string, map[string]string, error) {
	preferred := []string{"results", "eval_results", "benchmarks", "benchmark_results", "runs"}
	rows, err := conn.QueryContext(ctx, `SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'`)
	if err != nil {
		return "", nil, err
	}
	defer func() { _ = rows.Close() }()

	var tables []string
	for rows.Next() {
		var name string
		if err := rows.Scan(&name); err != nil {
			return "", nil, err
		}
		tables = append(tables, name)
	}

	ordered := make([]string, 0, len(tables))
	tableSet := make(map[string]bool, len(tables))
	for _, t := range tables {
		tableSet[t] = true
	}
	for _, p := range preferred {
		if tableSet[p] {
			ordered = append(ordered, p)
		}
	}
	for _, t := range tables {
		found := false
		for _, o := range ordered {
			if o == t {
				found = true
				break
			}
		}
		if !found {
			ordered = append(ordered, t)
		}
	}

	for _, t := range ordered {
		cols, err := tableColumns(ctx, conn, t)
		if err != nil {
			continue
		}
		if firstCol(cols, "model_name", "model", "model_id", "canonical_id") != "" {
			return t, cols, nil
		}
	}
	return "", nil, nil
}

func tableColumns(ctx context.Context, conn *sql.DB, table string) (map[string]string, error) {
	rows, err := conn.QueryContext(ctx, fmt.Sprintf(`PRAGMA table_info("%s")`, strings.ReplaceAll(table, `"`, `""`)))
	if err != nil {
		return nil, err
	}
	defer func() { _ = rows.Close() }()

	cols := make(map[string]string)
	for rows.Next() {
		var cid int
		var name, ctype string
		var notnull int
		var dflt sql.NullString
		var pk int
		if err := rows.Scan(&cid, &name, &ctype, &notnull, &dflt, &pk); err != nil {
			return nil, err
		}
		cols[strings.ToLower(name)] = name
	}
	return cols, rows.Err()
}

func firstCol(cols map[string]string, names ...string) string {
	for _, n := range names {
		if orig, ok := cols[n]; ok {
			return orig
		}
	}
	return ""
}

func quoteIdent(ident string) string {
	return `"` + strings.ReplaceAll(ident, `"`, `""`) + `"`
}

func readLongEvalTable(ctx context.Context, conn *sql.DB, table, modelCol, catCol, scoreCol string, norm *canonical.Normalizer, now time.Time) ([]model.RankEntry, error) {
	query := fmt.Sprintf(
		`SELECT %s, COALESCE(%s, 'overall'), AVG(CAST(%s AS REAL)) FROM %s GROUP BY %s, COALESCE(%s, 'overall')`,
		quoteIdent(modelCol), quoteIdent(catCol), quoteIdent(scoreCol), quoteIdent(table),
		quoteIdent(modelCol), quoteIdent(catCol),
	)
	rows, err := conn.QueryContext(ctx, query)
	if err != nil {
		return nil, err
	}
	defer func() { _ = rows.Close() }()

	byID := make(map[string]*model.RankEntry)
	for rows.Next() {
		var modelName, category string
		var avgScore float64
		if err := rows.Scan(&modelName, &category, &avgScore); err != nil {
			return nil, err
		}
		meta := norm.Parse(modelName)
		if meta.CanonicalID == "" {
			continue
		}
		entry, ok := byID[meta.CanonicalID]
		if !ok {
			entry = &model.RankEntry{
				Source:        "local",
				ModelName:     modelName,
				CanonicalID:   meta.CanonicalID,
				License:       "open",
				Status:        model.StatusCurrent,
				Architecture:  meta.Architecture,
				ParamsTotalB:  meta.TotalParamsB,
				ParamsActiveB: meta.ActiveParamsB,
				FetchedAt:     now,
			}
			byID[meta.CanonicalID] = entry
		}
		switch strings.ToLower(strings.TrimSpace(category)) {
		case "coding", "code":
			entry.ScoreCoding = avgScore
		case "reasoning", "logic":
			entry.ScoreReasoning = avgScore
		case "math", "mathematics":
			entry.ScoreMath = avgScore
		case "instruction", "instruct", "if":
			entry.ScoreInstruct = avgScore
		default:
			entry.ScoreOverall = avgScore
		}
	}
	if err := rows.Err(); err != nil {
		return nil, err
	}

	out := make([]model.RankEntry, 0, len(byID))
	for _, e := range byID {
		if e.ScoreOverall == 0 {
			e.ScoreOverall = avgNonZero(e.ScoreCoding, e.ScoreReasoning, e.ScoreMath, e.ScoreInstruct)
		}
		out = append(out, *e)
	}
	return out, nil
}

func readWideEvalTable(ctx context.Context, conn *sql.DB, table, modelCol string, cols map[string]string, norm *canonical.Normalizer, now time.Time) ([]model.RankEntry, error) {
	exprOrZero := func(candidates ...string) string {
		if c := firstCol(cols, candidates...); c != "" {
			return fmt.Sprintf("AVG(COALESCE(CAST(%s AS REAL), 0))", quoteIdent(c))
		}
		return "0.0"
	}

	query := fmt.Sprintf(
		`SELECT %s, %s, %s, %s, %s, %s FROM %s GROUP BY %s`,
		quoteIdent(modelCol),
		exprOrZero("score_overall", "overall", "score", "accuracy"),
		exprOrZero("score_coding", "coding", "code"),
		exprOrZero("score_reasoning", "reasoning"),
		exprOrZero("score_math", "math"),
		exprOrZero("score_instruct", "instruction", "instruct", "if_score"),
		quoteIdent(table),
		quoteIdent(modelCol),
	)
	rows, err := conn.QueryContext(ctx, query)
	if err != nil {
		return nil, err
	}
	defer func() { _ = rows.Close() }()

	var out []model.RankEntry
	for rows.Next() {
		var modelName string
		var overall, coding, reasoning, mathScore, instruct float64
		if err := rows.Scan(&modelName, &overall, &coding, &reasoning, &mathScore, &instruct); err != nil {
			return nil, err
		}
		meta := norm.Parse(modelName)
		if meta.CanonicalID == "" {
			continue
		}
		if overall == 0 {
			overall = avgNonZero(coding, reasoning, mathScore, instruct)
		}
		out = append(out, model.RankEntry{
			Source:         "local",
			ModelName:      modelName,
			CanonicalID:    meta.CanonicalID,
			License:        "open",
			Status:         model.StatusCurrent,
			Architecture:   meta.Architecture,
			ParamsTotalB:   meta.TotalParamsB,
			ParamsActiveB:  meta.ActiveParamsB,
			ScoreOverall:   overall,
			ScoreCoding:    coding,
			ScoreReasoning: reasoning,
			ScoreMath:      mathScore,
			ScoreInstruct:  instruct,
			FetchedAt:      now,
		})
	}
	return dedupByCanonical(out), rows.Err()
}
