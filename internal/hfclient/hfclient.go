package hfclient

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/url"
	"os"
	"path"
	"sort"
	"strings"
	"time"

	"github.com/paulstuart/llm-groom/internal/canonical"
	"github.com/paulstuart/llm-groom/internal/config"
	"github.com/paulstuart/llm-groom/internal/scanner"
)

const DefaultBaseURL = "https://huggingface.co"

// Client queries the Hugging Face Hub REST API to find trusted GGUF repos and resolve exact files.
type Client struct {
	BaseURL    string
	Token      string
	HTTPClient *http.Client
	Normalizer *canonical.Normalizer
}

// New creates a Hugging Face Hub API client, reading HF_TOKEN from the environment if present.
func New(norm *canonical.Normalizer) *Client {
	if norm == nil {
		norm = canonical.New(nil)
	}
	return &Client{
		BaseURL:    DefaultBaseURL,
		Token:      os.Getenv("HF_TOKEN"),
		HTTPClient: &http.Client{Timeout: 30 * time.Second},
		Normalizer: norm,
	}
}

// RepoSummary is a minimal model repository record returned by /api/models.
type RepoSummary struct {
	ID        string   `json:"id"`
	Downloads int      `json:"downloads"`
	Likes     int      `json:"likes"`
	Tags      []string `json:"tags"`
}

// TreeEntry represents a file or directory entry returned by /api/models/{repo}/tree/main.
type TreeEntry struct {
	Type string `json:"type"`
	Path string `json:"path"`
	Size int64  `json:"size"`
	OID  string `json:"oid"`
	LFS  *struct {
		OID  string `json:"oid"`
		Size int64  `json:"size"`
	} `json:"lfs,omitempty"`
}

// ResolvedFile represents a single downloadable GGUF file (either standalone or one shard of a split model).
type ResolvedFile struct {
	RepoPath    string `json:"repo_path"`
	Filename    string `json:"filename"`
	DownloadURL string `json:"download_url"`
	SizeBytes   int64  `json:"size_bytes"`
	SHA256      string `json:"sha256,omitempty"`
}

// ResolvedQuant represents a concrete downloadable GGUF artifact (single-file or multi-shard) matching a slot's budget.
type ResolvedQuant struct {
	RepoID      string         `json:"repo_id"`
	Uploader    string         `json:"uploader"`
	Filename    string         `json:"filename"`
	DownloadURL string         `json:"download_url"`
	SizeBytes   int64          `json:"size_bytes"`
	SHA256      string         `json:"sha256,omitempty"`
	QuantLevel  string         `json:"quant_level"`
	IsImatrix   bool           `json:"is_imatrix"`
	Files       []ResolvedFile `json:"files,omitempty"`
}

// SearchGGUFRepos searches Hugging Face Hub for GGUF repos under a given author/uploader.
func (c *Client) SearchGGUFRepos(ctx context.Context, uploader, search string) ([]RepoSummary, error) {
	u, err := url.Parse(c.baseURL() + "/api/models")
	if err != nil {
		return nil, err
	}
	q := u.Query()
	if uploader != "" {
		q.Set("author", uploader)
	}
	if search != "" {
		q.Set("search", search)
	}
	q.Set("filter", "gguf")
	q.Set("limit", "15")
	q.Set("sort", "downloads")
	q.Set("direction", "-1")
	u.RawQuery = q.Encode()

	var repos []RepoSummary
	if err := c.getJSON(ctx, u.String(), &repos); err != nil {
		return nil, err
	}
	return repos, nil
}

// ListRepoFiles recursively fetches files from /api/models/{repo}/tree/main?recursive=true
// so split-shard quant subdirectories (e.g. Q4_K_M/, UD-Q4_K_XL/) are discovered.
func (c *Client) ListRepoFiles(ctx context.Context, repoID string) ([]TreeEntry, error) {
	endpoint := fmt.Sprintf("%s/api/models/%s/tree/main?recursive=true", c.baseURL(), repoID)
	var entries []TreeEntry
	if err := c.getJSON(ctx, endpoint, &entries); err != nil {
		return nil, err
	}
	return entries, nil
}

// ResolveBestQuant locates the highest-priority quant (single-file or complete split-shard set)
// from trusted uploaders that fits within maxBytes. If maxBytes <= 0, no size ceiling is enforced.
func (c *Client) ResolveBestQuant(ctx context.Context, canonicalID string, prefs config.QuantPreferences, maxBytes int64) (*ResolvedQuant, error) {
	if canonicalID == "" {
		return nil, fmt.Errorf("canonicalID is empty")
	}
	uploaders := prefs.TrustedUploaders
	if len(uploaders) == 0 {
		uploaders = []string{""}
	}

	norm := c.Normalizer
	if norm == nil {
		norm = canonical.New(nil)
	}

	for _, uploader := range uploaders {
		repos, err := c.SearchGGUFRepos(ctx, uploader, canonicalID)
		if err != nil {
			continue
		}
		for _, repo := range repos {
			if norm.Normalize(repo.ID) != canonicalID {
				continue
			}
			files, err := c.ListRepoFiles(ctx, repo.ID)
			if err != nil {
				continue
			}
			if best := SelectBestFile(c.baseURL(), repo.ID, uploader, files, norm, prefs, maxBytes); best != nil {
				return best, nil
			}
		}
	}
	return nil, nil
}

// SelectBestFile chooses the highest-quality single-file or complete split-shard GGUF
// matching prefs.PreferredOrder within maxBytes.
func SelectBestFile(baseURL, repoID, uploader string, files []TreeEntry, norm *canonical.Normalizer, prefs config.QuantPreferences, maxBytes int64) *ResolvedQuant {
	if norm == nil {
		norm = canonical.New(nil)
	}

	type shardPiece struct {
		index int
		file  ResolvedFile
	}
	type candidate struct {
		quantLevel string
		isImatrix  bool
		totalSize  int64
		files      []ResolvedFile
	}

	cleanBase := strings.TrimRight(baseURL, "/")
	var candidates []candidate

	type shardGroup struct {
		quantLevel string
		isImatrix  bool
		shardTotal int
		pieces     []shardPiece
	}
	shardGroups := make(map[string]*shardGroup)

	for _, f := range files {
		if f.Type != "" && f.Type != "file" {
			continue
		}
		baseName := path.Base(f.Path)
		if !scanner.IsModelFile(baseName) {
			continue
		}

		meta := norm.Parse(baseName)
		dirName := path.Dir(f.Path)
		if dirName == "." {
			dirName = ""
		}
		// Some repos place split quants inside a quant-named directory (e.g. "Q4_K_M/model-00001-of-00003.gguf").
		if (meta.QuantLevel == "" || !meta.IsImatrix) && dirName != "" {
			dirMeta := norm.Parse(path.Base(dirName))
			if meta.QuantLevel == "" && dirMeta.QuantLevel != "" {
				meta.QuantLevel = dirMeta.QuantLevel
			}
			if dirMeta.IsImatrix {
				meta.IsImatrix = true
			}
		}
		if meta.IsImatrix && !prefs.AllowImatrix {
			continue
		}

		size := f.Size
		sha := ""
		if f.LFS != nil {
			if f.LFS.Size > 0 {
				size = f.LFS.Size
			}
			if len(f.LFS.OID) == 64 {
				sha = f.LFS.OID
			}
		}

		rf := ResolvedFile{
			RepoPath:    f.Path,
			Filename:    baseName,
			DownloadURL: fmt.Sprintf("%s/%s/resolve/main/%s", cleanBase, repoID, f.Path),
			SizeBytes:   size,
			SHA256:      sha,
		}

		if meta.ShardTotal > 1 {
			key := fmt.Sprintf("%s|%s|%s|%v|%d", dirName, meta.CanonicalID, meta.QuantLevel, meta.IsImatrix, meta.ShardTotal)
			g, ok := shardGroups[key]
			if !ok {
				g = &shardGroup{
					quantLevel: meta.QuantLevel,
					isImatrix:  meta.IsImatrix,
					shardTotal: meta.ShardTotal,
				}
				shardGroups[key] = g
			}
			g.pieces = append(g.pieces, shardPiece{index: meta.ShardIndex, file: rf})
			continue
		}

		if maxBytes > 0 && size > maxBytes {
			continue
		}
		candidates = append(candidates, candidate{
			quantLevel: meta.QuantLevel,
			isImatrix:  meta.IsImatrix,
			totalSize:  size,
			files:      []ResolvedFile{rf},
		})
	}

	// Materialize complete shard groups whose combined size fits maxBytes.
	for _, g := range shardGroups {
		if len(g.pieces) != g.shardTotal {
			continue // incomplete shard set
		}
		sort.Slice(g.pieces, func(i, j int) bool {
			return g.pieces[i].index < g.pieces[j].index
		})
		var total int64
		ordered := make([]ResolvedFile, 0, len(g.pieces))
		for _, p := range g.pieces {
			total += p.file.SizeBytes
			ordered = append(ordered, p.file)
		}
		if maxBytes > 0 && total > maxBytes {
			continue
		}
		candidates = append(candidates, candidate{
			quantLevel: g.quantLevel,
			isImatrix:  g.isImatrix,
			totalSize:  total,
			files:      ordered,
		})
	}

	if len(candidates) == 0 {
		return nil
	}

	order := prefs.PreferredOrder
	if len(order) == 0 {
		order = []string{"Q6_K", "Q5_K_M", "Q4_K_M", "IQ4_XS"}
	}

	for _, desired := range order {
		desiredUpper := strings.ToUpper(strings.TrimSpace(desired))
		var best *candidate
		for i := range candidates {
			cand := &candidates[i]
			if !quantMatches(cand.quantLevel, desiredUpper) {
				continue
			}
			if best == nil {
				best = cand
				continue
			}
			// Prefer single-file over multi-shard for the same quant; then prefer imatrix if allowed.
			if len(cand.files) == 1 && len(best.files) > 1 {
				best = cand
			} else if len(cand.files) == len(best.files) && cand.isImatrix && !best.isImatrix {
				best = cand
			}
		}
		if best != nil {
			primary := best.files[0]
			sha := ""
			if len(best.files) == 1 {
				sha = primary.SHA256
			}
			return &ResolvedQuant{
				RepoID:      repoID,
				Uploader:    uploader,
				Filename:    primary.Filename,
				DownloadURL: primary.DownloadURL,
				SizeBytes:   best.totalSize,
				SHA256:      sha,
				QuantLevel:  best.quantLevel,
				IsImatrix:   best.isImatrix,
				Files:       best.files,
			}
		}
	}

	return nil
}

func quantMatches(actual, desired string) bool {
	if actual == desired {
		return true
	}
	return strings.TrimPrefix(actual, "UD-") == desired
}

func (c *Client) baseURL() string {
	if c.BaseURL == "" {
		return DefaultBaseURL
	}
	return strings.TrimRight(c.BaseURL, "/")
}

func (c *Client) getJSON(ctx context.Context, rawURL string, out any) error {
	client := c.HTTPClient
	if client == nil {
		client = &http.Client{Timeout: 30 * time.Second}
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, rawURL, nil)
	if err != nil {
		return err
	}
	req.Header.Set("Accept", "application/json")
	if c.Token != "" {
		req.Header.Set("Authorization", "Bearer "+c.Token)
	}
	resp, err := client.Do(req)
	if err != nil {
		return err
	}
	defer func() { _ = resp.Body.Close() }()

	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return fmt.Errorf("hf api %s returned HTTP %d", rawURL, resp.StatusCode)
	}
	return json.NewDecoder(resp.Body).Decode(out)
}
