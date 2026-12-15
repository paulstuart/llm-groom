package scanner

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"path/filepath"
	"strings"

	"github.com/paulstuart/llm-groom/internal/model"
)

// Scanner discovers local models from a particular source (directory, HF cache, server).
type Scanner interface {
	Name() string
	SourceType() string
	Scan(ctx context.Context) ([]model.LocalModel, error)
}

// ModelID produces a stable deterministic ID for a local model.
func ModelID(sourceType, path string) string {
	sum := sha256.Sum256([]byte(sourceType + ":" + filepath.Clean(path)))
	return hex.EncodeToString(sum[:16])
}

// IsModelFile returns true if filename is a hostable GGUF model file (excluding multimodal projectors and temp partials).
func IsModelFile(filename string) bool {
	lower := strings.ToLower(filename)
	if !strings.HasSuffix(lower, ".gguf") {
		return false
	}
	if strings.Contains(lower, "mmproj") {
		return false
	}
	return true
}
