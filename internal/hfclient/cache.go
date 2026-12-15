package hfclient

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"strings"
	"time"

	"github.com/paulstuart/llm-groom/internal/config"
)

// QuantResolver matches the planner.QuantResolver interface so CachingResolver can wrap any resolver.
type QuantResolver interface {
	ResolveBestQuant(ctx context.Context, canonicalID string, prefs config.QuantPreferences, maxBytes int64) (*ResolvedQuant, error)
}

// CacheStore is the persistence contract implemented by db.Store.
type CacheStore interface {
	GetHFQuantCache(ctx context.Context, key string, maxAge time.Duration, now time.Time) (string, bool, error)
	SetHFQuantCache(ctx context.Context, key, payloadJSON string, fetchedAt time.Time) error
}

// CachingResolver caches HF Hub quant resolution results (including negative lookups) in SQLite.
type CachingResolver struct {
	Inner QuantResolver
	Store CacheStore
	TTL   time.Duration
	Now   func() time.Time
}

type cachedQuantEntry struct {
	Found bool           `json:"found"`
	Quant *ResolvedQuant `json:"quant,omitempty"`
}

// ResolveBestQuant checks the SQLite cache before delegating to Inner.
func (c *CachingResolver) ResolveBestQuant(ctx context.Context, canonicalID string, prefs config.QuantPreferences, maxBytes int64) (*ResolvedQuant, error) {
	if c.Inner == nil {
		return nil, nil
	}
	nowFn := c.Now
	if nowFn == nil {
		nowFn = func() time.Time { return time.Now().UTC() }
	}
	now := nowFn().UTC()
	ttl := c.TTL
	if ttl <= 0 {
		ttl = 24 * time.Hour
	}

	key := cacheKey(canonicalID, prefs, maxBytes)
	if c.Store != nil {
		if raw, hit, err := c.Store.GetHFQuantCache(ctx, key, ttl, now); err == nil && hit {
			var entry cachedQuantEntry
			if err := json.Unmarshal([]byte(raw), &entry); err == nil {
				if !entry.Found {
					return nil, nil
				}
				return entry.Quant, nil
			}
		}
	}

	res, err := c.Inner.ResolveBestQuant(ctx, canonicalID, prefs, maxBytes)
	if err != nil {
		return nil, err
	}

	if c.Store != nil {
		entry := cachedQuantEntry{Found: res != nil, Quant: res}
		if raw, mErr := json.Marshal(entry); mErr == nil {
			_ = c.Store.SetHFQuantCache(ctx, key, string(raw), now)
		}
	}
	return res, nil
}

func cacheKey(canonicalID string, prefs config.QuantPreferences, maxBytes int64) string {
	h := sha256.New()
	_, _ = fmt.Fprintf(h, "id=%s|max=%d|up=%s|ord=%s|imat=%v",
		canonicalID,
		maxBytes,
		strings.Join(prefs.TrustedUploaders, ","),
		strings.Join(prefs.PreferredOrder, ","),
		prefs.AllowImatrix,
	)
	return hex.EncodeToString(h.Sum(nil))
}
