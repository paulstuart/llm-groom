package planner

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"math"
	"path/filepath"
	"sort"
	"strings"
	"time"

	"github.com/paulstuart/llm-groom/internal/canonical"
	"github.com/paulstuart/llm-groom/internal/config"
	"github.com/paulstuart/llm-groom/internal/hfclient"
	"github.com/paulstuart/llm-groom/internal/lemonade"
	"github.com/paulstuart/llm-groom/internal/model"
)

const giB = 1024 * 1024 * 1024

// QuantResolver resolves a winning canonical model ID to a downloadable GGUF artifact.
type QuantResolver interface {
	ResolveBestQuant(ctx context.Context, canonicalID string, prefs config.QuantPreferences, maxBytes int64) (*hfclient.ResolvedQuant, error)
}

// ModelProfile merges rankings for a single canonical_id across all ingested sources.
type ModelProfile struct {
	CanonicalID    string
	DisplayName    string
	License        string
	Superseded     bool
	Architecture   string
	ParamsTotalB   float64
	ParamsActiveB  float64
	ContextLength  int
	HasLocalEval   bool
	ExternalScores ScoreSet
	LocalScores    ScoreSet
	Sources        []string
}

type ScoreSet struct {
	Overall   float64
	Coding    float64
	Reasoning float64
	Math      float64
	Instruct  float64
}

// InventoryRow joins a LocalModel with its aggregated ranking profile, assigned slot, and optional runtime state.
type InventoryRow struct {
	Local          model.LocalModel
	Profile        *ModelProfile
	SlotName       string
	SlotScore      float64
	Superseded     bool
	Pinned         bool
	RuntimeModelID string // Optional runtime model name (e.g. Lemonade "user.Qwen3-...")
	Loaded         bool   // True when currently loaded in an active runtime (e.g. lemonade-server)
}

// Planner generates deterministic grooming plans from local inventory, rankings, and slot config.
type Planner struct {
	Config       *config.Config
	Resolver     QuantResolver
	Normalizer   *canonical.Normalizer
	LoadedModels map[string]bool // Optional set of runtime model IDs currently loaded in memory
	Now          func() time.Time
}

// BuildProfiles aggregates rank entries by canonical_id across sources.
// Heterogeneous source scales are normalized into 0..100:
//   - Fractional sources (max <= 1.0) are scaled x100 (e.g. 0.85 -> 85.0).
//   - High-scale sources (max > 100.0, e.g. Elo indices) are scaled proportionally to 0..100.
//   - Standard 0..100 leaderboards keep their exact values so min_score_delta remains intuitive.
func BuildProfiles(entries []model.RankEntry) map[string]*ModelProfile {
	// Measure max value per (source, metric) to detect non-0..100 scales.
	type sourceStats struct {
		maxVal [5]float64
	}
	statsBySource := make(map[string]*sourceStats)
	for _, e := range entries {
		if e.CanonicalID == "" {
			continue
		}
		st, ok := statsBySource[e.Source]
		if !ok {
			st = &sourceStats{}
			statsBySource[e.Source] = st
		}
		vals := [5]float64{e.ScoreOverall, e.ScoreCoding, e.ScoreReasoning, e.ScoreMath, e.ScoreInstruct}
		for i, v := range vals {
			if v > st.maxVal[i] {
				st.maxVal[i] = v
			}
		}
	}

	normalizeScore := func(source string, metricIdx int, v float64) float64 {
		if v <= 0 {
			return 0
		}
		st := statsBySource[source]
		if st == nil {
			return v
		}
		mx := st.maxVal[metricIdx]
		switch {
		case mx > 0 && mx <= 1.0:
			return v * 100.0
		case mx > 100.0:
			return (v / mx) * 100.0
		default:
			return v
		}
	}

	type accum struct {
		profile   *ModelProfile
		extCounts [5]int
		extSums   [5]float64
	}
	accMap := make(map[string]*accum)

	for _, e := range entries {
		if e.CanonicalID == "" {
			continue
		}
		a, ok := accMap[e.CanonicalID]
		if !ok {
			a = &accum{
				profile: &ModelProfile{
					CanonicalID: e.CanonicalID,
					DisplayName: e.ModelName,
				},
			}
			accMap[e.CanonicalID] = a
		}
		p := a.profile
		p.Sources = appendUnique(p.Sources, e.Source)

		if e.License == "closed" {
			p.License = "closed"
		} else if p.License == "" && e.License != "" {
			p.License = e.License
		}
		if e.Status == model.StatusSuperseded {
			p.Superseded = true
		}
		if p.Architecture == "" && e.Architecture != "" {
			p.Architecture = e.Architecture
		}
		if e.ParamsTotalB > p.ParamsTotalB {
			p.ParamsTotalB = e.ParamsTotalB
		}
		if e.ParamsActiveB > p.ParamsActiveB {
			p.ParamsActiveB = e.ParamsActiveB
		}
		if e.ContextLength > p.ContextLength {
			p.ContextLength = e.ContextLength
		}

		vals := [5]float64{
			normalizeScore(e.Source, 0, e.ScoreOverall),
			normalizeScore(e.Source, 1, e.ScoreCoding),
			normalizeScore(e.Source, 2, e.ScoreReasoning),
			normalizeScore(e.Source, 3, e.ScoreMath),
			normalizeScore(e.Source, 4, e.ScoreInstruct),
		}

		if e.Source == "local" {
			p.HasLocalEval = true
			p.LocalScores = ScoreSet{
				Overall:   vals[0],
				Coding:    vals[1],
				Reasoning: vals[2],
				Math:      vals[3],
				Instruct:  vals[4],
			}
			continue
		}

		for i, v := range vals {
			if v > 0 {
				a.extSums[i] += v
				a.extCounts[i]++
			}
		}
	}

	profiles := make(map[string]*ModelProfile, len(accMap))
	for id, a := range accMap {
		p := a.profile
		if a.extCounts[0] > 0 {
			p.ExternalScores.Overall = a.extSums[0] / float64(a.extCounts[0])
		}
		if a.extCounts[1] > 0 {
			p.ExternalScores.Coding = a.extSums[1] / float64(a.extCounts[1])
		}
		if a.extCounts[2] > 0 {
			p.ExternalScores.Reasoning = a.extSums[2] / float64(a.extCounts[2])
		}
		if a.extCounts[3] > 0 {
			p.ExternalScores.Math = a.extSums[3] / float64(a.extCounts[3])
		}
		if a.extCounts[4] > 0 {
			p.ExternalScores.Instruct = a.extSums[4] / float64(a.extCounts[4])
		}
		profiles[id] = p
	}
	return profiles
}

// WeightedScore computes the weighted score for a profile in a given slot.
// Local eval scores take precedence over external leaderboard scores when available.
func (p *ModelProfile) WeightedScore(weights map[string]float64) float64 {
	if p == nil {
		return 0
	}
	if p.HasLocalEval {
		if s := computeWeighted(p.LocalScores, weights); s > 0 {
			return s
		}
	}
	return computeWeighted(p.ExternalScores, weights)
}

func computeWeighted(sc ScoreSet, weights map[string]float64) float64 {
	if len(weights) == 0 {
		return sc.Overall
	}
	var sum, totalW float64
	for metric, w := range weights {
		if w <= 0 {
			continue
		}
		val := scoreForMetric(sc, metric)
		if val > 0 {
			sum += val * w
			totalW += w
		}
	}
	if totalW == 0 {
		return sc.Overall
	}
	return sum / totalW
}

func scoreForMetric(sc ScoreSet, metric string) float64 {
	switch strings.ToLower(strings.TrimSpace(metric)) {
	case "coding", "code":
		return sc.Coding
	case "reasoning", "logic":
		return sc.Reasoning
	case "math", "mathematics":
		return sc.Math
	case "instruction", "instruct", "if":
		return sc.Instruct
	case "overall", "global":
		return sc.Overall
	default:
		return 0
	}
}

// SlotMaxBytes returns the effective byte budget for a slot considering both disk and VRAM limits.
func SlotMaxBytes(slot config.SlotConfig, prefs config.QuantPreferences) int64 {
	var limits []int64
	if slot.MaxDiskGB > 0 {
		limits = append(limits, int64(slot.MaxDiskGB*giB))
	}
	if slot.MaxVRAMGB > 0 {
		usableVRAM := slot.MaxVRAMGB - prefs.VRAMHeadroomGB
		if usableVRAM < 1.0 {
			usableVRAM = slot.MaxVRAMGB
		}
		limits = append(limits, int64(usableVRAM*giB))
	}
	if len(limits) == 0 {
		return 0
	}
	minLimit := limits[0]
	for _, l := range limits[1:] {
		if l < minLimit {
			minLimit = l
		}
	}
	return minLimit
}

// AssignInventory maps each local model to its best-matching configured slot, enriches it with rank status,
// and deduplicates Lemonade runtime entries that correspond to already-scanned disk/HF-cache models.
func AssignInventory(cfg *config.Config, locals []model.LocalModel, ranks []model.RankEntry, norm *canonical.Normalizer, loadedModels ...map[string]bool) []InventoryRow {
	if norm == nil {
		norm = canonical.New(nil)
	}
	var loaded map[string]bool
	if len(loadedModels) > 0 {
		loaded = loadedModels[0]
	}

	profiles := BuildProfiles(ranks)

	// Separate disk/cache entries from Lemonade runtime entries so we can correlate them
	// without double-counting disk usage.
	var diskModels []model.LocalModel
	var lemonadeModels []model.LocalModel
	for _, lm := range locals {
		if lm.SourceType == model.SourceLemonade {
			lemonadeModels = append(lemonadeModels, lm)
		} else {
			diskModels = append(diskModels, lm)
		}
	}

	matchedLemonade := make(map[string]bool)
	rows := make([]InventoryRow, 0, len(locals))

	buildRow := func(lm model.LocalModel, runtimeID string) InventoryRow {
		prof := profiles[lm.CanonicalID]
		meta := norm.Parse(lm.Filename)
		arch := meta.Architecture
		if prof != nil && prof.Architecture != "" {
			arch = prof.Architecture
		}

		bestSlot := ""
		bestScore := -1.0
		pinned := lm.Pinned

		for _, slot := range cfg.Slots {
			if isPinnedInSlot(slot, lm.CanonicalID) {
				pinned = true
			}
			if !localFitsSlot(lm, arch, prof, slot, cfg.QuantPreferences) {
				continue
			}
			score := 0.0
			if prof != nil {
				score = prof.WeightedScore(slot.Weights)
			}
			if bestSlot == "" || score > bestScore {
				bestSlot = slot.Name
				bestScore = score
			}
		}

		if bestScore < 0 {
			bestScore = 0
		}
		superseded := prof != nil && prof.Superseded
		isLoaded := runtimeID != "" && loaded[runtimeID]
		return InventoryRow{
			Local:          lm,
			Profile:        prof,
			SlotName:       bestSlot,
			SlotScore:      bestScore,
			Superseded:     superseded,
			Pinned:         pinned,
			RuntimeModelID: runtimeID,
			Loaded:         isLoaded,
		}
	}

	for _, dm := range diskModels {
		runtimeID := ""
		for _, lem := range lemonadeModels {
			if matchedLemonade[lem.ID] {
				continue
			}
			if modelsCorrelate(dm, lem) {
				matchedLemonade[lem.ID] = true
				runtimeID = lem.Filename
				if lem.Pinned {
					dm.Pinned = true
				}
				break
			}
		}
		rows = append(rows, buildRow(dm, runtimeID))
	}

	// Keep any Lemonade-only models that were not matched to a local disk/HF cache file.
	for _, lem := range lemonadeModels {
		if matchedLemonade[lem.ID] {
			continue
		}
		rows = append(rows, buildRow(lem, lem.Filename))
	}

	return rows
}

func modelsCorrelate(disk, lem model.LocalModel) bool {
	if disk.CanonicalID == "" || disk.CanonicalID != lem.CanonicalID {
		return false
	}
	if disk.QuantLevel != "" && lem.QuantLevel != "" {
		return strings.EqualFold(disk.QuantLevel, lem.QuantLevel)
	}
	return true
}

// Generate computes a deterministic GroomPlan across all configured slots.
func (pl *Planner) Generate(ctx context.Context, locals []model.LocalModel, ranks []model.RankEntry) (*model.GroomPlan, error) {
	nowFn := pl.Now
	if nowFn == nil {
		nowFn = func() time.Time { return time.Now().UTC() }
	}
	now := nowFn().UTC()

	norm := pl.Normalizer
	if norm == nil {
		norm = canonical.New(nil)
	}

	profiles := BuildProfiles(ranks)
	inventory := AssignInventory(pl.Config, locals, ranks, norm, pl.LoadedModels)
	lemonadeManaged := pl.Config.Lemonade.Enabled && pl.Config.Lemonade.ManageLifecycle
	protectLoaded := pl.Config.Lemonade.Enabled && pl.Config.Lemonade.ShouldProtectLoaded()

	// Index local inventory by slot and by canonical ID.
	bySlot := make(map[string][]InventoryRow)
	localByCanonical := make(map[string][]InventoryRow)
	for _, row := range inventory {
		if row.SlotName != "" {
			bySlot[row.SlotName] = append(bySlot[row.SlotName], row)
		}
		if row.Local.CanonicalID != "" {
			localByCanonical[row.Local.CanonicalID] = append(localByCanonical[row.Local.CanonicalID], row)
		}
	}

	var actions []model.PlanAction
	scheduledDownloads := make(map[string]bool)
	scheduledEvict := make(map[string]bool)

	for _, slot := range pl.Config.Slots {
		maxBytes := SlotMaxBytes(slot, pl.Config.QuantPreferences)
		incumbents := bySlot[slot.Name]

		isProtected := func(r InventoryRow) bool {
			return r.Pinned || (protectLoaded && r.Loaded)
		}

		// Sort incumbents: protected first, then score descending, then size ascending.
		sort.Slice(incumbents, func(i, j int) bool {
			pi, pj := isProtected(incumbents[i]), isProtected(incumbents[j])
			if pi != pj {
				return pi
			}
			if incumbents[i].SlotScore != incumbents[j].SlotScore {
				return incumbents[i].SlotScore > incumbents[j].SlotScore
			}
			return incumbents[i].Local.SizeBytes < incumbents[j].Local.SizeBytes
		})

		// Build ranked candidate list from profiles.
		type scoredCandidate struct {
			profile *ModelProfile
			score   float64
		}
		var candidates []scoredCandidate
		for _, prof := range profiles {
			if !profileEligibleForSlot(prof, slot, maxBytes) {
				continue
			}
			score := prof.WeightedScore(slot.Weights)
			if score <= 0 {
				continue
			}
			candidates = append(candidates, scoredCandidate{profile: prof, score: score})
		}
		sort.Slice(candidates, func(i, j int) bool {
			if candidates[i].score != candidates[j].score {
				return candidates[i].score > candidates[j].score
			}
			return candidates[i].profile.CanonicalID < candidates[j].profile.CanonicalID
		})

		// Separate protected incumbents (pinned or loaded-in-Lemonade) from replaceable ones.
		var protectedIncumbents []InventoryRow
		var replaceableIncumbents []InventoryRow
		for _, inc := range incumbents {
			if isProtected(inc) {
				protectedIncumbents = append(protectedIncumbents, inc)
			} else {
				replaceableIncumbents = append(replaceableIncumbents, inc)
			}
		}

		for _, inc := range protectedIncumbents {
			reason := "pinned"
			if !inc.Pinned && inc.Loaded {
				reason = "currently loaded in lemonade-server"
			}
			actions = append(actions, model.PlanAction{
				SlotName:       slot.Name,
				Action:         model.ActionKeep,
				RuntimeModelID: inc.RuntimeModelID,
				CanonicalID:    inc.Local.CanonicalID,
				RepoID:         inc.Local.RepoID,
				Filename:       inc.Local.Filename,
				TargetPath:     inc.Local.Path,
				QuantLevel:     inc.Local.QuantLevel,
				SizeBytes:      inc.Local.SizeBytes,
				Score:          round2(inc.SlotScore),
				Reason:         reason,
			})
		}

		openSlots := slot.KeepCount - len(protectedIncumbents)
		if openSlots < 0 {
			openSlots = 0
		}

		keptIncumbentPaths := make(map[string]bool)
		usedCandidateIDs := make(map[string]bool)
		for _, inc := range protectedIncumbents {
			usedCandidateIDs[inc.Local.CanonicalID] = true
		}

		filled := 0
		// First check if top candidates are already locally installed in this slot.
		for _, cand := range candidates {
			if filled >= openSlots {
				break
			}
			if usedCandidateIDs[cand.profile.CanonicalID] {
				continue
			}
			if inc, found := findIncumbentByCanonical(replaceableIncumbents, cand.profile.CanonicalID); found && !inc.Superseded {
				keptIncumbentPaths[inc.Local.Path] = true
				usedCandidateIDs[cand.profile.CanonicalID] = true
				filled++
				actions = append(actions, model.PlanAction{
					SlotName:       slot.Name,
					Action:         model.ActionKeep,
					RuntimeModelID: inc.RuntimeModelID,
					CanonicalID:    inc.Local.CanonicalID,
					RepoID:         inc.Local.RepoID,
					Filename:       inc.Local.Filename,
					TargetPath:     inc.Local.Path,
					QuantLevel:     inc.Local.QuantLevel,
					SizeBytes:      inc.Local.SizeBytes,
					Score:          round2(cand.score),
					Reason:         "top ranked in slot",
				})
			}
		}

		// Collect remaining unkept replaceable incumbents (sorted best -> worst).
		var remainingIncumbents []InventoryRow
		for _, inc := range replaceableIncumbents {
			if !keptIncumbentPaths[inc.Local.Path] {
				remainingIncumbents = append(remainingIncumbents, inc)
			}
		}

		// Fill remaining openSlots with top candidates that beat remaining incumbents or fill empty spots.
		incIdx := 0
		for _, cand := range candidates {
			if filled >= openSlots {
				break
			}
			if usedCandidateIDs[cand.profile.CanonicalID] {
				continue
			}
			if len(localByCanonical[cand.profile.CanonicalID]) > 0 {
				continue
			}

			var targetInc *InventoryRow
			if incIdx < len(remainingIncumbents) {
				targetInc = &remainingIncumbents[incIdx]
			}

			if targetInc != nil {
				delta := cand.score - targetInc.SlotScore
				if !targetInc.Superseded && delta < slot.MinScoreDelta {
					keptIncumbentPaths[targetInc.Local.Path] = true
					incIdx++
					filled++
					actions = append(actions, model.PlanAction{
						SlotName:       slot.Name,
						Action:         model.ActionKeep,
						RuntimeModelID: targetInc.RuntimeModelID,
						CanonicalID:    targetInc.Local.CanonicalID,
						RepoID:         targetInc.Local.RepoID,
						Filename:       targetInc.Local.Filename,
						TargetPath:     targetInc.Local.Path,
						QuantLevel:     targetInc.Local.QuantLevel,
						SizeBytes:      targetInc.Local.SizeBytes,
						Score:          round2(targetInc.SlotScore),
						ScoreDelta:     round2(delta),
						Reason:         fmt.Sprintf("below min_score_delta (%.1f < %.1f vs %s)", delta, slot.MinScoreDelta, cand.profile.CanonicalID),
					})
					continue
				}
			}

			resolved, err := pl.resolveQuant(ctx, cand.profile.CanonicalID, maxBytes)
			if err != nil {
				return nil, err
			}
			if resolved == nil && pl.Resolver != nil {
				continue
			}

			if scheduledDownloads[cand.profile.CanonicalID] {
				continue
			}
			scheduledDownloads[cand.profile.CanonicalID] = true
			usedCandidateIDs[cand.profile.CanonicalID] = true
			filled++

			dlAction := model.ActionDownload
			reason := fmt.Sprintf("fills slot %s (score %.1f)", slot.Name, cand.score)
			var delta float64
			var replacesID, replacesPath string

			if targetInc != nil {
				delta = cand.score - targetInc.SlotScore
				replacesID = targetInc.Local.CanonicalID
				replacesPath = targetInc.Local.Path

				incHasLocal := targetInc.Profile != nil && targetInc.Profile.HasLocalEval
				if incHasLocal && !cand.profile.HasLocalEval {
					dlAction = model.ActionDownloadForEval
					reason = fmt.Sprintf("local eval veto: evaluate before replacing %s (+%.1f ext)", targetInc.Local.CanonicalID, delta)
					keptIncumbentPaths[targetInc.Local.Path] = true
				} else {
					if targetInc.Superseded {
						reason = fmt.Sprintf("replaces superseded %s (+%.1f)", targetInc.Local.CanonicalID, delta)
					} else {
						reason = fmt.Sprintf("upgrade over %s (+%.1f)", targetInc.Local.CanonicalID, delta)
					}
					if !scheduledEvict[targetInc.Local.Path] {
						if evict, ok := buildEvictAction(slot.Name, *targetInc, cand.profile.CanonicalID, trashReason(targetInc, cand.profile.CanonicalID, delta), lemonadeManaged); ok {
							scheduledEvict[targetInc.Local.Path] = true
							actions = append(actions, evict)
						}
					}
				}
				incIdx++
			}

			pa := model.PlanAction{
				SlotName:     slot.Name,
				Action:       dlAction,
				CanonicalID:  cand.profile.CanonicalID,
				Score:        round2(cand.score),
				ScoreDelta:   round2(delta),
				ReplacesID:   replacesID,
				ReplacesPath: replacesPath,
				Reason:       reason,
			}
			if resolved != nil {
				pa.RepoID = resolved.RepoID
				pa.Filename = resolved.Filename
				pa.DownloadURL = resolved.DownloadURL
				pa.TargetPath = filepath.Join(pl.Config.Storage.DownloadDir, resolved.Filename)
				pa.ExpectedSHA256 = resolved.SHA256
				pa.QuantLevel = resolved.QuantLevel
				pa.SizeBytes = resolved.SizeBytes
				if len(resolved.Files) > 1 {
					pa.Files = make([]model.PlanFile, 0, len(resolved.Files))
					for _, rf := range resolved.Files {
						pa.Files = append(pa.Files, model.PlanFile{
							Filename:       rf.Filename,
							DownloadURL:    rf.DownloadURL,
							TargetPath:     filepath.Join(pl.Config.Storage.DownloadDir, rf.Filename),
							ExpectedSHA256: rf.SHA256,
							SizeBytes:      rf.SizeBytes,
						})
					}
				}
				if lemonadeManaged {
					pa.Runtime = model.SourceLemonade
					pa.RuntimeModelID = lemonade.UserModelName(cand.profile.CanonicalID, resolved.QuantLevel)
					pa.Checkpoint = lemonade.CheckpointRef(resolved.RepoID, resolved.QuantLevel, resolved.Filename)
					pa.Recipe = pl.Config.Lemonade.DefaultRecipe
				}
			}
			actions = append(actions, pa)
		}

		// Any leftover replaceable incumbents beyond keep_count are candidates for pruning if superseded or over budget.
		for ; incIdx < len(remainingIncumbents); incIdx++ {
			inc := remainingIncumbents[incIdx]
			if keptIncumbentPaths[inc.Local.Path] || scheduledEvict[inc.Local.Path] {
				continue
			}
			if filled < openSlots && !inc.Superseded {
				filled++
				actions = append(actions, model.PlanAction{
					SlotName:       slot.Name,
					Action:         model.ActionKeep,
					RuntimeModelID: inc.RuntimeModelID,
					CanonicalID:    inc.Local.CanonicalID,
					RepoID:         inc.Local.RepoID,
					Filename:       inc.Local.Filename,
					TargetPath:     inc.Local.Path,
					QuantLevel:     inc.Local.QuantLevel,
					SizeBytes:      inc.Local.SizeBytes,
					Score:          round2(inc.SlotScore),
					Reason:         "retained (no qualifying replacement)",
				})
				continue
			}
			reason := fmt.Sprintf("exceeds slot keep_count (%d)", slot.KeepCount)
			if inc.Superseded {
				reason = "superseded on leaderboard"
			}
			if evict, ok := buildEvictAction(slot.Name, inc, "", reason, lemonadeManaged); ok {
				scheduledEvict[inc.Local.Path] = true
				actions = append(actions, evict)
			}
		}
	}

	var bytesToAdd, bytesToFree int64
	for _, a := range actions {
		switch a.Action {
		case model.ActionDownload, model.ActionDownloadForEval:
			bytesToAdd += a.SizeBytes
		case model.ActionTrash, model.ActionDelete:
			bytesToFree += a.SizeBytes
		}
	}

	planID := makePlanID(now, actions)
	return &model.GroomPlan{
		PlanID:      planID,
		CreatedAt:   now,
		Status:      model.PlanPending,
		BytesToAdd:  bytesToAdd,
		BytesToFree: bytesToFree,
		Actions:     actions,
	}, nil
}

func buildEvictAction(slotName string, inc InventoryRow, replacedByID, reason string, lemonadeManaged bool) (model.PlanAction, bool) {
	// If Lemonade manages lifecycle and the model is registered in Lemonade (not an external extra.* dir file),
	// emit a Lemonade API delete so user_models.json stays clean.
	if lemonadeManaged && inc.RuntimeModelID != "" && !strings.HasPrefix(strings.ToLower(inc.RuntimeModelID), "extra.") {
		return model.PlanAction{
			SlotName:       slotName,
			Action:         model.ActionDelete,
			Runtime:        model.SourceLemonade,
			RuntimeModelID: inc.RuntimeModelID,
			CanonicalID:    inc.Local.CanonicalID,
			RepoID:         inc.Local.RepoID,
			Filename:       inc.Local.Filename,
			TargetPath:     inc.Local.Path,
			QuantLevel:     inc.Local.QuantLevel,
			SizeBytes:      inc.Local.SizeBytes,
			Score:          round2(inc.SlotScore),
			ReplacesID:     replacedByID,
			Reason:         reason,
		}, true
	}
	if !canTrashLocal(inc.Local) {
		return model.PlanAction{}, false
	}
	return model.PlanAction{
		SlotName:       slotName,
		Action:         model.ActionTrash,
		RuntimeModelID: inc.RuntimeModelID, // lets executor unload before moving to trash if Lemonade is active
		CanonicalID:    inc.Local.CanonicalID,
		RepoID:         inc.Local.RepoID,
		Filename:       inc.Local.Filename,
		TargetPath:     inc.Local.Path,
		QuantLevel:     inc.Local.QuantLevel,
		SizeBytes:      inc.Local.SizeBytes,
		Score:          round2(inc.SlotScore),
		ReplacesID:     replacedByID,
		Reason:         reason,
	}, true
}

func (pl *Planner) resolveQuant(ctx context.Context, canonicalID string, maxBytes int64) (*hfclient.ResolvedQuant, error) {
	if pl.Resolver == nil {
		return nil, nil
	}
	return pl.Resolver.ResolveBestQuant(ctx, canonicalID, pl.Config.QuantPreferences, maxBytes)
}

func localFitsSlot(lm model.LocalModel, arch string, prof *ModelProfile, slot config.SlotConfig, prefs config.QuantPreferences) bool {
	maxBytes := SlotMaxBytes(slot, prefs)
	if maxBytes > 0 && lm.SizeBytes > maxBytes {
		return false
	}
	if slot.Architecture != "" && slot.Architecture != model.ArchAny && arch != "" && arch != slot.Architecture {
		return false
	}
	if slot.MinContext > 0 && prof != nil && prof.ContextLength > 0 && prof.ContextLength < slot.MinContext {
		return false
	}
	return true
}

func profileEligibleForSlot(prof *ModelProfile, slot config.SlotConfig, maxBytes int64) bool {
	if prof == nil || prof.Superseded {
		return false
	}
	if prof.License == "closed" {
		return false
	}
	if slot.Architecture != "" && slot.Architecture != model.ArchAny {
		if prof.Architecture != "" && prof.Architecture != slot.Architecture {
			return false
		}
	}
	if slot.MinContext > 0 && prof.ContextLength > 0 && prof.ContextLength < slot.MinContext {
		return false
	}
	if maxBytes > 0 && prof.ParamsTotalB > 0 {
		minPossibleBytes := int64(prof.ParamsTotalB * 0.45 * giB)
		if minPossibleBytes > maxBytes {
			return false
		}
	}
	return true
}

func isPinnedInSlot(slot config.SlotConfig, canonicalID string) bool {
	for _, p := range slot.PinnedModels {
		if strings.EqualFold(strings.TrimSpace(p), canonicalID) {
			return true
		}
	}
	return false
}

func findIncumbentByCanonical(incumbents []InventoryRow, canonicalID string) (InventoryRow, bool) {
	for _, inc := range incumbents {
		if inc.Local.CanonicalID == canonicalID {
			return inc, true
		}
	}
	return InventoryRow{}, false
}

func canTrashLocal(lm model.LocalModel) bool {
	return lm.Path != "" && !strings.HasPrefix(lm.Path, "lemonade://")
}

func trashReason(inc *InventoryRow, newID string, delta float64) string {
	if inc.Superseded {
		return fmt.Sprintf("superseded; replaced by %s (+%.1f)", newID, delta)
	}
	return fmt.Sprintf("replaced by %s (+%.1f)", newID, delta)
}

func makePlanID(now time.Time, actions []model.PlanAction) string {
	h := sha256.New()
	_, _ = fmt.Fprintf(h, "%d|", now.UnixNano())
	for _, a := range actions {
		_, _ = fmt.Fprintf(h, "%s:%s:%s:%s:%s|", a.SlotName, a.Action, a.Runtime, a.CanonicalID, a.TargetPath)
	}
	short := hex.EncodeToString(h.Sum(nil))[:8]
	return fmt.Sprintf("plan-%s-%s", now.Format("20060102-150405"), short)
}

func appendUnique(slice []string, val string) []string {
	for _, s := range slice {
		if s == val {
			return slice
		}
	}
	return append(slice, val)
}

func round2(v float64) float64 {
	return math.Round(v*100) / 100
}
