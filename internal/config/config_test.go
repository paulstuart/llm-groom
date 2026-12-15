package config

import (
	"path/filepath"
	"testing"
)

func TestLoadExampleConfig(t *testing.T) {
	path := filepath.Join("..", "..", "configs", "example.yaml")
	cfg, err := Load(path)
	if err != nil {
		t.Fatalf("Load example.yaml failed: %v", err)
	}
	if len(cfg.Slots) != 2 {
		t.Fatalf("expected 2 slots, got %d", len(cfg.Slots))
	}
	if cfg.Slots[0].Name != "coding-dense-3090" {
		t.Errorf("slot[0].Name = %q", cfg.Slots[0].Name)
	}
	if cfg.Storage.TrashRetentionDays != 7 {
		t.Errorf("TrashRetentionDays = %d, want 7", cfg.Storage.TrashRetentionDays)
	}
	if len(cfg.QuantPreferences.TrustedUploaders) != 4 {
		t.Errorf("TrustedUploaders = %v", cfg.QuantPreferences.TrustedUploaders)
	}
}

func TestValidateRejectsInvalidSlot(t *testing.T) {
	cfg := Default()
	cfg.Slots = []SlotConfig{
		{Name: "bad", Architecture: "quantum"},
	}
	if err := cfg.Validate(); err == nil {
		t.Fatal("expected validation error for invalid architecture")
	}
}
