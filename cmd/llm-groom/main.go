package main

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"strings"
	"text/tabwriter"
	"time"

	"github.com/spf13/cobra"

	"github.com/paulstuart/llm-groom/internal/canonical"
	"github.com/paulstuart/llm-groom/internal/config"
	"github.com/paulstuart/llm-groom/internal/db"
	"github.com/paulstuart/llm-groom/internal/executor"
	"github.com/paulstuart/llm-groom/internal/hfclient"
	"github.com/paulstuart/llm-groom/internal/ingest"
	"github.com/paulstuart/llm-groom/internal/lemonade"
	"github.com/paulstuart/llm-groom/internal/model"
	"github.com/paulstuart/llm-groom/internal/planner"
	"github.com/paulstuart/llm-groom/internal/scanner"
)

var version = "0.1.0-dev"

type appEnv struct {
	configPath string
	cfg        *config.Config
	store      *db.Store
	norm       *canonical.Normalizer
}

func (a *appEnv) init() error {
	cfg, _, err := config.LoadOrDefault(a.configPath)
	if err != nil {
		return err
	}
	aliases, err := config.LoadAliases(cfg.Storage.AliasesPath)
	if err != nil {
		return err
	}
	store, err := db.Open(cfg.Storage.DBPath)
	if err != nil {
		return err
	}
	a.cfg = cfg
	a.store = store
	a.norm = canonical.New(aliases)
	return nil
}

func (a *appEnv) close() {
	if a.store != nil {
		_ = a.store.Close()
	}
}

func (a *appEnv) lemonadeClient() *lemonade.Client {
	if a.cfg == nil || !a.cfg.Lemonade.Enabled {
		return nil
	}
	return lemonade.New(a.cfg.Lemonade.BaseURL)
}

func (a *appEnv) loadedLemonadeModels(ctx context.Context) map[string]bool {
	client := a.lemonadeClient()
	if client == nil {
		return nil
	}
	hctx, cancel := context.WithTimeout(ctx, 2*time.Second)
	defer cancel()
	health, err := client.Health(hctx)
	if err != nil || health == nil {
		return nil
	}
	return health.LoadedModelIDs()
}

func main() {
	if err := newRootCmd().Execute(); err != nil {
		fmt.Fprintf(os.Stderr, "error: %v\n", err)
		os.Exit(1)
	}
}

func newRootCmd() *cobra.Command {
	env := &appEnv{}

	root := &cobra.Command{
		Use:           "llm-groom",
		Short:         "Automated local LLM lifecycle & disk grooming utility",
		Long:          "llm-groom maintains an optimal, disk-efficient collection of locally hostable LLMs tailored to hardware slots using a Terraform-style plan/apply workflow.",
		Version:       version,
		SilenceUsage:  true,
		SilenceErrors: true,
	}

	root.PersistentFlags().StringVarP(&env.configPath, "config", "c", "", "Path to YAML config file (default ~/.config/llm-groom/config.yaml)")

	root.AddCommand(
		newScanCmd(env),
		newSyncCmd(env),
		newStatusCmd(env),
		newPlanCmd(env),
		newApplyCmd(env),
		newPurgeCmd(env),
		newPinCmd(env, true),
		newPinCmd(env, false),
	)
	return root
}

func newScanCmd(env *appEnv) *cobra.Command {
	return &cobra.Command{
		Use:   "scan",
		Short: "Scan local HF cache, directories, and Lemonade Server for models",
		RunE: func(cmd *cobra.Command, args []string) error {
			if err := env.init(); err != nil {
				return err
			}
			defer env.close()

			ctx := cmd.Context()
			var scanners []scanner.Scanner
			if env.cfg.Scanners.HFCache.Enabled {
				scanners = append(scanners, &scanner.HFCacheScanner{
					CacheDir:   env.cfg.Storage.HFCacheDir,
					Normalizer: env.norm,
				})
			}
			if env.cfg.Scanners.Directories.Enabled {
				dirs := append([]string{env.cfg.Storage.DownloadDir}, env.cfg.Storage.ExtraDirs...)
				scanners = append(scanners, &scanner.DirectoryScanner{
					Dirs:       dirs,
					IgnoreDirs: []string{env.cfg.Storage.TrashDir},
					Normalizer: env.norm,
				})
			}
			if env.cfg.Lemonade.Enabled {
				scanners = append(scanners, &scanner.LemonadeScanner{
					BaseURL:    env.cfg.Lemonade.BaseURL,
					Normalizer: env.norm,
				})
			}

			var totalCount int
			var totalBytes int64
			for _, sc := range scanners {
				found, err := sc.Scan(ctx)
				if err != nil {
					fmt.Fprintf(cmd.ErrOrStderr(), "warn: scanner %s failed: %v\n", sc.Name(), err)
					continue
				}
				if err := env.store.ReplaceSourceModels(ctx, sc.SourceType(), found); err != nil {
					return fmt.Errorf("store %s models: %w", sc.Name(), err)
				}
				var srcBytes int64
				for _, m := range found {
					srcBytes += m.SizeBytes
				}
				totalCount += len(found)
				totalBytes += srcBytes
				fmt.Fprintf(cmd.OutOrStdout(), "scanned %-10s: %d model(s) (%s)\n", sc.Name(), len(found), formatBytes(srcBytes))
			}

			fmt.Fprintf(cmd.OutOrStdout(), "total inventory   : %d model(s) (%s)\n", totalCount, formatBytes(totalBytes))
			return nil
		},
	}
}

func newSyncCmd(env *appEnv) *cobra.Command {
	var force bool
	cmd := &cobra.Command{
		Use:   "sync",
		Short: "Fetch latest rankings from configured leaderboards and local eval DB",
		RunE: func(cmd *cobra.Command, args []string) error {
			if err := env.init(); err != nil {
				return err
			}
			defer env.close()

			ctx := cmd.Context()
			type scheduledSource struct {
				ing             ingest.Ingestor
				refreshInterval time.Duration
			}
			parseRefresh := func(raw string) time.Duration {
				if raw == "" {
					return 0
				}
				d, err := time.ParseDuration(raw)
				if err != nil {
					return 0
				}
				return d
			}

			var sources []scheduledSource
			if env.cfg.Sources.BenchLM.Enabled {
				sources = append(sources, scheduledSource{
					ing:             &ingest.BenchLMIngestor{URL: env.cfg.Sources.BenchLM.URL, Normalizer: env.norm},
					refreshInterval: parseRefresh(env.cfg.Sources.BenchLM.RefreshInterval),
				})
			}
			if env.cfg.Sources.LiveBench.Enabled {
				sources = append(sources, scheduledSource{
					ing:             &ingest.LiveBenchIngestor{URL: env.cfg.Sources.LiveBench.URL, Normalizer: env.norm},
					refreshInterval: parseRefresh(env.cfg.Sources.LiveBench.RefreshInterval),
				})
			}
			if env.cfg.Sources.ArtificialAnalysis.Enabled {
				sources = append(sources, scheduledSource{
					ing: &ingest.ArtificialAnalysisIngestor{
						URL:        env.cfg.Sources.ArtificialAnalysis.URL,
						APIKeyEnv:  env.cfg.Sources.ArtificialAnalysis.APIKeyEnv,
						Normalizer: env.norm,
					},
				})
			}
			if env.cfg.Sources.LocalEvalDB.Enabled {
				sources = append(sources, scheduledSource{
					ing: &ingest.LocalBenchIngestor{
						DBPath:     env.cfg.Sources.LocalEvalDB.Path,
						Normalizer: env.norm,
					},
				})
			}

			if len(sources) == 0 {
				fmt.Fprintln(cmd.OutOrStdout(), "no ranking sources enabled in config")
				return nil
			}

			now := time.Now().UTC()
			var totalEntries int
			var errCount, attempted int
			for _, src := range sources {
				name := src.ing.Name()
				if !force && src.refreshInterval > 0 {
					if lastSync, ok, err := env.store.GetSourceLastSynced(ctx, name); err == nil && ok {
						age := now.Sub(lastSync)
						if age < src.refreshInterval {
							fmt.Fprintf(cmd.OutOrStdout(), "skipped %-11s: fresh (synced %s ago; pass --force to refresh)\n", name, age.Truncate(time.Minute))
							continue
						}
					}
				}

				attempted++
				entries, err := src.ing.Fetch(ctx)
				if err != nil {
					errCount++
					fmt.Fprintf(cmd.ErrOrStderr(), "warn: source %-12s failed: %v\n", name, err)
					continue
				}
				if err := env.store.UpsertRankEntries(ctx, entries); err != nil {
					return fmt.Errorf("store %s entries: %w", name, err)
				}
				_ = env.store.SetSourceLastSynced(ctx, name, now, len(entries))
				totalEntries += len(entries)
				fmt.Fprintf(cmd.OutOrStdout(), "synced %-12s: %d rank entries\n", name, len(entries))
			}

			if attempted > 0 && errCount == attempted {
				return fmt.Errorf("all %d ranking source(s) failed", errCount)
			}
			fmt.Fprintf(cmd.OutOrStdout(), "total synced       : %d entries\n", totalEntries)
			return nil
		},
	}
	cmd.Flags().BoolVarP(&force, "force", "f", false, "Ignore refresh_interval and fetch all enabled sources")
	return cmd
}

func newStatusCmd(env *appEnv) *cobra.Command {
	var asJSON bool
	cmd := &cobra.Command{
		Use:   "status",
		Short: "Display local model inventory mapped to slots, disk usage, and superseded flags",
		RunE: func(cmd *cobra.Command, args []string) error {
			if err := env.init(); err != nil {
				return err
			}
			defer env.close()

			ctx := cmd.Context()
			locals, err := env.store.ListLocalModels(ctx)
			if err != nil {
				return err
			}
			ranks, err := env.store.ListRankEntries(ctx)
			if err != nil {
				return err
			}

			loaded := env.loadedLemonadeModels(ctx)
			rows := planner.AssignInventory(env.cfg, locals, ranks, env.norm, loaded)
			if asJSON {
				enc := json.NewEncoder(cmd.OutOrStdout())
				enc.SetIndent("", "  ")
				return enc.Encode(rows)
			}

			if len(rows) == 0 {
				fmt.Fprintln(cmd.OutOrStdout(), "No local models discovered yet. Run `llm-groom scan` first.")
				return nil
			}

			tw := tabwriter.NewWriter(cmd.OutOrStdout(), 0, 0, 2, ' ', 0)
			fmt.Fprintln(tw, "SLOT\tCANONICAL ID\tQUANT\tSIZE\tSCORE\tSOURCE\tSTATUS")

			var totalBytes, reclaimBytes int64
			var supersededCount int
			for _, r := range rows {
				totalBytes += r.Local.SizeBytes
				slot := r.SlotName
				if slot == "" {
					slot = "(unassigned)"
				}
				quant := r.Local.QuantLevel
				if quant == "" {
					quant = "-"
				}
				scoreStr := "-"
				if r.SlotScore > 0 {
					scoreStr = fmt.Sprintf("%.1f", r.SlotScore)
				}
				var flags []string
				if r.Pinned {
					flags = append(flags, "PINNED")
				}
				if r.Loaded {
					flags = append(flags, "LOADED")
				}
				if r.RuntimeModelID != "" && r.Local.SourceType != model.SourceLemonade {
					flags = append(flags, "LEMONADE")
				}
				if r.Superseded {
					flags = append(flags, "SUPERSEDED")
					supersededCount++
					if !r.Pinned {
						reclaimBytes += r.Local.SizeBytes
					}
				}
				if r.Profile != nil && r.Profile.HasLocalEval {
					flags = append(flags, "LOCAL_EVAL")
				}
				status := "ok"
				if len(flags) > 0 {
					status = strings.Join(flags, ",")
				}

				fmt.Fprintf(tw, "%s\t%s\t%s\t%s\t%s\t%s\t%s\n",
					slot, r.Local.CanonicalID, quant, formatBytes(r.Local.SizeBytes),
					scoreStr, r.Local.SourceType, status)
			}
			_ = tw.Flush()

			fmt.Fprintf(cmd.OutOrStdout(), "\nTotal: %d model(s), %s on disk", len(rows), formatBytes(totalBytes))
			if supersededCount > 0 {
				fmt.Fprintf(cmd.OutOrStdout(), " | %d superseded (%s reclaimable)", supersededCount, formatBytes(reclaimBytes))
			}
			fmt.Fprintln(cmd.OutOrStdout())
			return nil
		},
	}
	cmd.Flags().BoolVar(&asJSON, "json", false, "Emit inventory status as JSON")
	return cmd
}

func newPlanCmd(env *appEnv) *cobra.Command {
	var asJSON bool
	var offline bool
	var noCache bool
	cmd := &cobra.Command{
		Use:   "plan",
		Short: "Generate a dry-run grooming plan showing downloads, upgrades, evictions, and disk delta",
		RunE: func(cmd *cobra.Command, args []string) error {
			if err := env.init(); err != nil {
				return err
			}
			defer env.close()

			ctx := cmd.Context()
			locals, err := env.store.ListLocalModels(ctx)
			if err != nil {
				return err
			}
			ranks, err := env.store.ListRankEntries(ctx)
			if err != nil {
				return err
			}

			var resolver planner.QuantResolver
			if !offline {
				client := hfclient.New(env.norm)
				if noCache {
					resolver = client
				} else {
					resolver = &hfclient.CachingResolver{
						Inner: client,
						Store: env.store,
						TTL:   24 * time.Hour,
					}
				}
			}

			pl := &planner.Planner{
				Config:       env.cfg,
				Resolver:     resolver,
				Normalizer:   env.norm,
				LoadedModels: env.loadedLemonadeModels(ctx),
			}
			plan, err := pl.Generate(ctx, locals, ranks)
			if err != nil {
				return err
			}
			if err := env.store.SavePlan(ctx, *plan); err != nil {
				return fmt.Errorf("save plan: %w", err)
			}

			if asJSON {
				enc := json.NewEncoder(cmd.OutOrStdout())
				enc.SetIndent("", "  ")
				return enc.Encode(plan)
			}

			printPlanTable(cmd.OutOrStdout(), plan)
			return nil
		},
	}
	cmd.Flags().BoolVar(&asJSON, "json", false, "Emit machine-readable plan JSON")
	cmd.Flags().BoolVar(&offline, "offline", false, "Skip Hugging Face Hub quant resolution")
	cmd.Flags().BoolVar(&noCache, "no-cache", false, "Bypass SQLite HF Hub quant cache")
	return cmd
}

func newApplyCmd(env *appEnv) *cobra.Command {
	var autoApprove bool
	var useLatest bool
	cmd := &cobra.Command{
		Use:   "apply [plan-id]",
		Short: "Execute a saved grooming plan (downloads & verifies first, then soft-deletes old files)",
		Args:  cobra.MaximumNArgs(1),
		RunE: func(cmd *cobra.Command, args []string) error {
			if err := env.init(); err != nil {
				return err
			}
			defer env.close()

			ctx := cmd.Context()
			var plan *model.GroomPlan
			var err error
			if len(args) == 1 {
				plan, err = env.store.GetPlan(ctx, args[0])
			} else if useLatest {
				plan, err = env.store.LatestPendingPlan(ctx)
			} else {
				return fmt.Errorf("specify a <plan-id> or pass --latest")
			}
			if err != nil {
				return err
			}
			if plan == nil {
				return fmt.Errorf("plan not found")
			}
			if plan.Status == model.PlanApplied {
				return fmt.Errorf("plan %s has already been applied", plan.PlanID)
			}

			printPlanTable(cmd.OutOrStdout(), plan)

			if !autoApprove {
				fmt.Fprintf(cmd.OutOrStdout(), "\nApply plan %s? [y/N]: ", plan.PlanID)
				reader := bufio.NewReader(cmd.InOrStdin())
				answer, _ := reader.ReadString('\n')
				answer = strings.ToLower(strings.TrimSpace(answer))
				if answer != "y" && answer != "yes" {
					fmt.Fprintln(cmd.OutOrStdout(), "aborted.")
					return nil
				}
			}

			lastPct := -1
			exec := &executor.Executor{
				Config:     env.cfg,
				Store:      env.store,
				Lemonade:   env.lemonadeClient(),
				HFToken:    os.Getenv("HF_TOKEN"),
				Normalizer: env.norm,
				Progress: func(filename string, written, total int64) {
					if total <= 0 {
						return
					}
					pct := int(written * 100 / total)
					if pct/5 != lastPct/5 || pct == 100 {
						lastPct = pct
						fmt.Fprintf(cmd.OutOrStdout(), "\rdownloading %-40s %3d%% (%s / %s)",
							truncate(filename, 40), pct, formatBytes(written), formatBytes(total))
						if pct == 100 {
							fmt.Fprintln(cmd.OutOrStdout())
						}
					}
				},
			}

			summary, err := exec.Apply(ctx, plan)
			if summary != nil {
				fmt.Fprintf(cmd.OutOrStdout(), "\nApply complete: %d downloaded (+%s), %d trashed (-%s), %d skipped, %d error(s)\n",
					summary.Downloaded, formatBytes(summary.BytesAdded),
					summary.Trashed, formatBytes(summary.BytesFreed),
					summary.Skipped, summary.Errors)
			}
			return err
		},
	}
	cmd.Flags().BoolVarP(&autoApprove, "yes", "y", false, "Apply without interactive confirmation")
	cmd.Flags().BoolVar(&useLatest, "latest", false, "Apply the latest pending plan")
	return cmd
}

func newPurgeCmd(env *appEnv) *cobra.Command {
	var dryRun bool
	var daysOverride int
	cmd := &cobra.Command{
		Use:   "purge",
		Short: "Permanently delete files in trash_dir older than trash_retention_days",
		RunE: func(cmd *cobra.Command, args []string) error {
			if err := env.init(); err != nil {
				return err
			}
			defer env.close()

			days := env.cfg.Storage.TrashRetentionDays
			if daysOverride >= 0 {
				days = daysOverride
			}
			res, err := executor.Purge(env.cfg.Storage.TrashDir, days, dryRun, time.Now())
			if err != nil {
				return err
			}
			prefix := "Purged"
			if dryRun {
				prefix = "Would purge"
			}
			fmt.Fprintf(cmd.OutOrStdout(), "%s %d file(s) (%s) older than %d day(s) from %s\n",
				prefix, res.FilesRemoved, formatBytes(res.BytesFreed), days, env.cfg.Storage.TrashDir)
			return nil
		},
	}
	cmd.Flags().BoolVar(&dryRun, "dry-run", false, "List reclaimable trash without deleting")
	cmd.Flags().IntVar(&daysOverride, "days", -1, "Override trash_retention_days (0 purges all trashed files)")
	return cmd
}

func newPinCmd(env *appEnv, pin bool) *cobra.Command {
	use := "pin <model>"
	short := "Pin a local model so it is never auto-evicted"
	verb := "Pinned"
	if !pin {
		use = "unpin <model>"
		short = "Remove pin protection from a local model"
		verb = "Unpinned"
	}
	return &cobra.Command{
		Use:   use,
		Short: short,
		Args:  cobra.ExactArgs(1),
		RunE: func(cmd *cobra.Command, args []string) error {
			if err := env.init(); err != nil {
				return err
			}
			defer env.close()

			query := args[0]
			n, err := env.store.SetModelPinned(context.Background(), query, pin)
			if err != nil {
				return err
			}
			if n == 0 {
				// Also try normalized canonical ID in case user passed a filename or repo ID.
				canon := env.norm.Normalize(query)
				if canon != "" && canon != query {
					n, err = env.store.SetModelPinned(context.Background(), canon, pin)
					if err != nil {
						return err
					}
				}
			}
			if n == 0 {
				return fmt.Errorf("no local model matched %q (run `llm-groom status` to inspect inventory)", query)
			}
			fmt.Fprintf(cmd.OutOrStdout(), "%s %d local model entry(s) matching %q\n", verb, n, query)
			return nil
		},
	}
}

func printPlanTable(w io.Writer, plan *model.GroomPlan) {
	fmt.Fprintf(w, "Plan ID: %s (%s)\n\n", plan.PlanID, plan.Status)
	if len(plan.Actions) == 0 {
		fmt.Fprintln(w, "No slots or actions to plan. Configure slots in config.yaml and run `llm-groom scan` & `llm-groom sync`.")
		return
	}

	tw := tabwriter.NewWriter(w, 0, 0, 2, ' ', 0)
	fmt.Fprintln(tw, "SLOT\tACTION\tMODEL\tQUANT\tSIZE\tSCORE\tREASON")
	for _, a := range plan.Actions {
		quant := a.QuantLevel
		if quant == "" {
			quant = "-"
		}
		scoreStr := "-"
		if a.Score > 0 {
			if a.ScoreDelta != 0 {
				scoreStr = fmt.Sprintf("%.1f (%+.1f)", a.Score, a.ScoreDelta)
			} else {
				scoreStr = fmt.Sprintf("%.1f", a.Score)
			}
		}
		actLabel := strings.ToUpper(string(a.Action))
		if a.Runtime != "" {
			actLabel = fmt.Sprintf("%s (%s)", actLabel, a.Runtime)
		}
		fmt.Fprintf(tw, "%s\t%s\t%s\t%s\t%s\t%s\t%s\n",
			a.SlotName, actLabel, a.CanonicalID, quant,
			formatBytes(a.SizeBytes), scoreStr, a.Reason)
	}
	_ = tw.Flush()

	net := plan.NetBytes()
	sign := "+"
	absNet := net
	if net < 0 {
		sign = "-"
		absNet = -net
	}
	fmt.Fprintf(w, "\nDisk delta: +%s to download, -%s to free (net %s%s)\n",
		formatBytes(plan.BytesToAdd), formatBytes(plan.BytesToFree), sign, formatBytes(absNet))
	fmt.Fprintf(w, "Run `llm-groom apply %s` to execute.\n", plan.PlanID)
}

func formatBytes(b int64) string {
	const (
		kiB = 1024
		miB = 1024 * kiB
		giB = 1024 * miB
	)
	switch {
	case b >= giB:
		return fmt.Sprintf("%.2f GiB", float64(b)/float64(giB))
	case b >= miB:
		return fmt.Sprintf("%.1f MiB", float64(b)/float64(miB))
	case b >= kiB:
		return fmt.Sprintf("%.1f KiB", float64(b)/float64(kiB))
	default:
		return fmt.Sprintf("%d B", b)
	}
}

func truncate(s string, max int) string {
	if len(s) <= max {
		return s
	}
	if max <= 3 {
		return s[:max]
	}
	return s[:max-3] + "..."
}
