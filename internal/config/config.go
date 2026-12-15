package config

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"time"

	"gopkg.in/yaml.v3"

	"github.com/paulstuart/llm-groom/internal/model"
)

// Config is the top-level YAML configuration for llm-groom.
type Config struct {
	Storage          StorageConfig    `yaml:"storage"`
	Lemonade         LemonadeConfig   `yaml:"lemonade"`
	Scanners         ScannersConfig   `yaml:"scanners"`
	Sources          SourcesConfig    `yaml:"sources"`
	QuantPreferences QuantPreferences `yaml:"quant_preferences"`
	Slots            []SlotConfig     `yaml:"slots"`
}

// LemonadeConfig configures optional integration with a local lemonade-server instance.
// Lemonade Server is never a hard dependency; when disabled or unreachable, llm-groom
// operates purely on local disk directories and Hugging Face cache.
type LemonadeConfig struct {
	Enabled         bool   `yaml:"enabled"`
	BaseURL         string `yaml:"base_url"`
	ManageLifecycle bool   `yaml:"manage_lifecycle"`
	ProtectLoaded   *bool  `yaml:"protect_loaded,omitempty"`
	DefaultRecipe   string `yaml:"default_recipe"`
}

// ShouldProtectLoaded reports whether models currently loaded in Lemonade should be protected from auto-eviction.
func (l LemonadeConfig) ShouldProtectLoaded() bool {
	if l.ProtectLoaded == nil {
		return true
	}
	return *l.ProtectLoaded
}

type StorageConfig struct {
	DBPath             string   `yaml:"db_path"`
	DownloadDir        string   `yaml:"download_dir"`
	HFCacheDir         string   `yaml:"hf_cache_dir"`
	ExtraDirs          []string `yaml:"extra_dirs"`
	TrashDir           string   `yaml:"trash_dir"`
	TrashRetentionDays int      `yaml:"trash_retention_days"`
	AliasesPath        string   `yaml:"aliases_path"`
}

type ScannersConfig struct {
	HFCache     ToggleConfig         `yaml:"hf_cache"`
	Directories ToggleConfig         `yaml:"directories"`
	Lemonade    LemonadeScannerConfig `yaml:"lemonade"`
}

type ToggleConfig struct {
	Enabled bool `yaml:"enabled"`
}

type LemonadeScannerConfig struct {
	Enabled bool   `yaml:"enabled"`
	BaseURL string `yaml:"base_url"`
}

type SourcesConfig struct {
	BenchLM            HTTPSourceConfig   `yaml:"benchlm"`
	ArtificialAnalysis APISourceConfig    `yaml:"artificial_analysis"`
	LiveBench          HTTPSourceConfig   `yaml:"livebench"`
	LocalEvalDB        LocalEvalDBConfig  `yaml:"local_eval_db"`
}

type HTTPSourceConfig struct {
	Enabled         bool   `yaml:"enabled"`
	URL             string `yaml:"url"`
	RefreshInterval string `yaml:"refresh_interval"`
}

type APISourceConfig struct {
	Enabled   bool   `yaml:"enabled"`
	URL       string `yaml:"url"`
	APIKeyEnv string `yaml:"api_key_env"`
}

type LocalEvalDBConfig struct {
	Enabled bool   `yaml:"enabled"`
	Path    string `yaml:"path"`
}

type QuantPreferences struct {
	TrustedUploaders []string `yaml:"trusted_uploaders"`
	PreferredOrder   []string `yaml:"preferred_order"`
	AllowImatrix     bool     `yaml:"allow_imatrix"`
	VRAMHeadroomGB   float64  `yaml:"vram_headroom_gb"`
}

type SlotConfig struct {
	Name          string             `yaml:"name"`
	Category      string             `yaml:"category"`
	MaxDiskGB     float64            `yaml:"max_disk_gb"`
	MaxVRAMGB     float64            `yaml:"max_vram_gb"`
	Architecture  string             `yaml:"architecture"`
	MinContext    int                `yaml:"min_context"`
	KeepCount     int                `yaml:"keep_count"`
	MinScoreDelta float64            `yaml:"min_score_delta"`
	Weights       map[string]float64 `yaml:"weights"`
	PinnedModels  []string           `yaml:"pinned_models"`
}

// DefaultConfigPath returns the standard user config path.
func DefaultConfigPath() string {
	if xdg := os.Getenv("XDG_CONFIG_HOME"); xdg != "" {
		return filepath.Join(xdg, "llm-groom", "config.yaml")
	}
	home, err := os.UserHomeDir()
	if err != nil {
		return "config.yaml"
	}
	return filepath.Join(home, ".config", "llm-groom", "config.yaml")
}

// Default returns a populated Config with safe defaults.
func Default() *Config {
	cfg := &Config{
		Storage: StorageConfig{
			DBPath:             "~/.local/share/llm-groom/state.db",
			DownloadDir:        "~/.local/share/llm-groom/models",
			HFCacheDir:         "~/.cache/huggingface/hub",
			TrashDir:           "~/.local/share/llm-groom/.trash",
			TrashRetentionDays: 7,
			AliasesPath:        "~/.config/llm-groom/aliases.yaml",
		},
		Lemonade: LemonadeConfig{
			Enabled:         false,
			BaseURL:         "http://localhost:13305",
			ManageLifecycle: false,
			DefaultRecipe:   "llamacpp",
		},
		Scanners: ScannersConfig{
			HFCache:     ToggleConfig{Enabled: true},
			Directories: ToggleConfig{Enabled: true},
			Lemonade: LemonadeScannerConfig{
				Enabled: false,
				BaseURL: "http://localhost:13305",
			},
		},
		Sources: SourcesConfig{
			BenchLM: HTTPSourceConfig{
				Enabled:         true,
				URL:             "https://benchlm.ai/api/models.json",
				RefreshInterval: "24h",
			},
			ArtificialAnalysis: APISourceConfig{
				Enabled:   false,
				URL:       "https://artificialanalysis.ai/api/v2/data/llms/models",
				APIKeyEnv: "AA_API_KEY",
			},
			LiveBench: HTTPSourceConfig{
				Enabled: true,
				URL:     "https://livebench.ai/table_latest.csv",
			},
			LocalEvalDB: LocalEvalDBConfig{
				Enabled: false,
			},
		},
		QuantPreferences: QuantPreferences{
			TrustedUploaders: []string{"bartowski", "unsloth", "lmstudio-community", "Qwen"},
			PreferredOrder:   []string{"Q6_K", "Q5_K_M", "Q4_K_M", "IQ4_XS"},
			AllowImatrix:     true,
			VRAMHeadroomGB:   2.0,
		},
	}
	cfg.normalize()
	return cfg
}

// Load reads and validates configuration from path. If path is empty, DefaultConfigPath is used.
func Load(path string) (*Config, error) {
	if path == "" {
		path = DefaultConfigPath()
	}
	path = ExpandPath(path)

	data, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("read config %s: %w", path, err)
	}

	cfg := Default()
	// Reset slices that YAML may explicitly override to avoid merging with defaults.
	var raw Config
	if err := yaml.Unmarshal(data, &raw); err != nil {
		return nil, fmt.Errorf("parse config %s: %w", path, err)
	}
	if err := yaml.Unmarshal(data, cfg); err != nil {
		return nil, fmt.Errorf("parse config %s: %w", path, err)
	}
	if len(raw.QuantPreferences.TrustedUploaders) > 0 {
		cfg.QuantPreferences.TrustedUploaders = raw.QuantPreferences.TrustedUploaders
	}
	if len(raw.QuantPreferences.PreferredOrder) > 0 {
		cfg.QuantPreferences.PreferredOrder = raw.QuantPreferences.PreferredOrder
	}

	cfg.normalize()
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	return cfg, nil
}

// LoadOrDefault loads config if present, or returns Default() when no explicit path was given and the default file does not exist.
func LoadOrDefault(path string) (*Config, bool, error) {
	if path == "" {
		defPath := DefaultConfigPath()
		if _, err := os.Stat(defPath); errors.Is(err, os.ErrNotExist) {
			return Default(), false, nil
		}
		cfg, err := Load(defPath)
		return cfg, true, err
	}
	cfg, err := Load(path)
	return cfg, true, err
}

func (c *Config) normalize() {
	c.Storage.DBPath = ExpandPath(c.Storage.DBPath)
	c.Storage.DownloadDir = ExpandPath(c.Storage.DownloadDir)
	c.Storage.HFCacheDir = ExpandPath(c.Storage.HFCacheDir)
	c.Storage.TrashDir = ExpandPath(c.Storage.TrashDir)
	c.Storage.AliasesPath = ExpandPath(c.Storage.AliasesPath)
	for i, d := range c.Storage.ExtraDirs {
		c.Storage.ExtraDirs[i] = ExpandPath(d)
	}
	if c.Storage.TrashRetentionDays <= 0 {
		c.Storage.TrashRetentionDays = 7
	}
	if c.Sources.LocalEvalDB.Path != "" {
		c.Sources.LocalEvalDB.Path = ExpandPath(c.Sources.LocalEvalDB.Path)
	}
	if c.QuantPreferences.VRAMHeadroomGB < 0 {
		c.QuantPreferences.VRAMHeadroomGB = 0
	}

	// Reconcile top-level lemonade config with scanners.lemonade for ergonomic YAML.
	if c.Lemonade.Enabled && !c.Scanners.Lemonade.Enabled {
		c.Scanners.Lemonade.Enabled = true
	}
	if c.Scanners.Lemonade.Enabled && !c.Lemonade.Enabled {
		c.Lemonade.Enabled = true
	}
	if c.Lemonade.BaseURL == "" {
		if c.Scanners.Lemonade.BaseURL != "" {
			c.Lemonade.BaseURL = c.Scanners.Lemonade.BaseURL
		} else {
			c.Lemonade.BaseURL = "http://localhost:13305"
		}
	}
	if c.Scanners.Lemonade.BaseURL == "" || c.Scanners.Lemonade.BaseURL == "http://localhost:13305" {
		c.Scanners.Lemonade.BaseURL = c.Lemonade.BaseURL
	}
	if c.Lemonade.DefaultRecipe == "" {
		c.Lemonade.DefaultRecipe = "llamacpp"
	}

	for i := range c.Slots {
		s := &c.Slots[i]
		if s.Architecture == "" {
			s.Architecture = model.ArchAny
		}
		s.Architecture = strings.ToLower(s.Architecture)
		if s.KeepCount <= 0 {
			s.KeepCount = 1
		}
		if s.MinScoreDelta <= 0 {
			s.MinScoreDelta = 2.0
		}
		if len(s.Weights) == 0 {
			s.Weights = map[string]float64{"overall": 1.0}
		}
	}
}

// Validate verifies configuration invariants.
func (c *Config) Validate() error {
	if c.Storage.DBPath == "" {
		return errors.New("storage.db_path must not be empty")
	}
	if c.Sources.BenchLM.RefreshInterval != "" {
		if _, err := time.ParseDuration(c.Sources.BenchLM.RefreshInterval); err != nil {
			return fmt.Errorf("invalid sources.benchlm.refresh_interval %q: %w", c.Sources.BenchLM.RefreshInterval, err)
		}
	}

	seen := make(map[string]struct{}, len(c.Slots))
	for _, s := range c.Slots {
		if strings.TrimSpace(s.Name) == "" {
			return errors.New("every slot must have a non-empty name")
		}
		if _, dup := seen[s.Name]; dup {
			return fmt.Errorf("duplicate slot name %q", s.Name)
		}
		seen[s.Name] = struct{}{}

		switch s.Architecture {
		case model.ArchDense, model.ArchMoE, model.ArchAny:
		default:
			return fmt.Errorf("slot %q has invalid architecture %q (expected dense, moe, or any)", s.Name, s.Architecture)
		}
		if s.MaxDiskGB < 0 || s.MaxVRAMGB < 0 {
			return fmt.Errorf("slot %q max_disk_gb and max_vram_gb must be >= 0", s.Name)
		}
		for metric, w := range s.Weights {
			if w < 0 {
				return fmt.Errorf("slot %q has negative weight for %q", s.Name, metric)
			}
		}
	}
	return nil
}

// LoadAliases loads an optional YAML map of alias -> canonical_id.
func LoadAliases(path string) (map[string]string, error) {
	if path == "" {
		return map[string]string{}, nil
	}
	path = ExpandPath(path)
	data, err := os.ReadFile(path)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return map[string]string{}, nil
		}
		return nil, fmt.Errorf("read aliases %s: %w", path, err)
	}
	out := make(map[string]string)
	if err := yaml.Unmarshal(data, &out); err != nil {
		return nil, fmt.Errorf("parse aliases %s: %w", path, err)
	}
	return out, nil
}

// ExpandPath expands a leading ~/ to the user's home directory.
func ExpandPath(p string) string {
	if p == "" {
		return ""
	}
	if p == "~" {
		if home, err := os.UserHomeDir(); err == nil {
			return home
		}
		return p
	}
	if strings.HasPrefix(p, "~/") {
		if home, err := os.UserHomeDir(); err == nil {
			return filepath.Join(home, p[2:])
		}
	}
	return p
}
