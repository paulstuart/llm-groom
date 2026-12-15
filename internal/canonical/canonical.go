package canonical

import (
	"path/filepath"
	"regexp"
	"strconv"
	"strings"

	"github.com/paulstuart/llm-groom/internal/model"
)

// Metadata contains normalized identity and extracted properties from a model name, repo ID, or filename.
type Metadata struct {
	CanonicalID   string
	Family        string
	Version       string
	TotalParamsB  float64
	ActiveParamsB float64
	Architecture  string
	QuantLevel    string
	IsImatrix     bool
	ShardIndex    int
	ShardTotal    int
}

// Normalizer maps diverse model identifiers (leaderboard names, HF repos, GGUF filenames) to canonical IDs.
type Normalizer struct {
	aliases map[string]string
}

// New creates a Normalizer with an optional alias map (alias -> canonical_id).
func New(aliases map[string]string) *Normalizer {
	norm := make(map[string]string, len(aliases))
	for k, v := range aliases {
		norm[strings.ToLower(strings.TrimSpace(k))] = strings.ToLower(strings.TrimSpace(v))
	}
	return &Normalizer{aliases: norm}
}

var (
	reShardSuffix = regexp.MustCompile(`(?i)-(\d{4,5})-of-(\d{4,5})$`)
	reQuantTag    = regexp.MustCompile(`(?i)(?:^|[-_.])((?:UD-)?(?:IQ[1-4]_[A-Z0-9]+|TQ[1-2]_[0-9]+|Q[2-8]_(?:K(?:_[SML]|_XL)?|[01]|K)|BF16|F16|F32|FP16|FP8|MXFP4|INT[48]))(?:$|[-_.])`)
	reImatrix     = regexp.MustCompile(`(?i)(?:^|[-_.])(imatrix|imat)(?:$|[-_.])`)
	reFormatTag   = regexp.MustCompile(`(?i)[-_.]?(gguf|awq|exl2|gptq|mlx|fp8|fp16|bf16|bnb-4bit|4bit|8bit|ggml)$`)
	reChatTag     = regexp.MustCompile(`(?i)[-_.]?(instruct|chat|it)$`)
	reDateTag     = regexp.MustCompile(`(?i)[-_](?:20\d{6}|2[4-9](?:0[1-9]|1[0-2]))$`)
	reActiveParam = regexp.MustCompile(`(?i)(?:^|[-_.])a(\d+(?:\.\d+)?)b(?:$|[-_.])`)
	reMoEMult     = regexp.MustCompile(`(?i)(?:^|[-_.])(\d+)x(\d+(?:\.\d+)?)b(?:$|[-_.])`)
	reTotalParam  = regexp.MustCompile(`(?i)(?:^|[-_.])(\d+(?:\.\d+)?)b(?:$|[-_.])`)
	reFamilyVer   = regexp.MustCompile(`^([a-z]+)[-_]?(\d+(?:\.\d+)?)`)
	reMultiSep    = regexp.MustCompile(`[-_\s]+`)
	reNonAlphaNum = regexp.MustCompile(`[^a-z0-9.\-]+`)
	reOrgPrefix   = regexp.MustCompile(`(?i)^(qwen|meta-llama|deepseek-ai|mistralai|google|microsoft|nvidia|cohereforai|allenai|ibm-granite|zai-org|moonshotai|openai)_`)
	reLemonadeNS  = regexp.MustCompile(`(?i)^(user|extra|builtin)\.`)
)

// Parse extracts structured metadata and a normalized CanonicalID from raw input.
func (n *Normalizer) Parse(raw string) Metadata {
	rawTrim := strings.TrimSpace(raw)
	if rawTrim == "" {
		return Metadata{}
	}

	var meta Metadata

	// Check direct alias on raw string before stripping.
	if alias, ok := n.lookupAlias(rawTrim); ok {
		meta.CanonicalID = alias
		populateDerived(&meta, alias)
		return meta
	}

	// Strip directory components if it's a path, or org/ prefix if it's a repo ID.
	name := rawTrim
	if strings.Contains(name, "/") {
		parts := strings.Split(name, "/")
		name = parts[len(parts)-1]
	}
	name = filepath.Base(name)

	// Strip Lemonade Server namespace prefixes (user., extra., builtin.).
	name = reLemonadeNS.ReplaceAllString(name, "")

	// Strip file extension (.gguf, .safetensors, .bin).
	lower := strings.ToLower(name)
	for _, ext := range []string{".gguf", ".safetensors", ".bin"} {
		if strings.HasSuffix(lower, ext) {
			name = name[:len(name)-len(ext)]
			break
		}
	}

	// Extract and strip split shard suffix (e.g., -00001-of-00003).
	if m := reShardSuffix.FindStringSubmatch(name); len(m) == 3 {
		meta.ShardIndex, _ = strconv.Atoi(m[1])
		meta.ShardTotal, _ = strconv.Atoi(m[2])
		name = name[:len(name)-len(m[0])]
	}

	// Detect imatrix marker and strip it.
	if loc := reImatrix.FindStringSubmatchIndex(name); loc != nil {
		meta.IsImatrix = true
		name = name[:loc[2]] + name[loc[3]:]
	}

	// Detect quant level (walk all matches and take the last one, as it usually appears at the end).
	if matches := reQuantTag.FindAllStringSubmatchIndex(name, -1); len(matches) > 0 {
		last := matches[len(matches)-1]
		meta.QuantLevel = strings.ToUpper(name[last[2]:last[3]])
		name = name[:last[2]] + name[last[3]:]
	}

	// Strip Bartowski-style embedded org prefix (e.g., Qwen_Qwen2.5-... -> Qwen2.5-...).
	name = reOrgPrefix.ReplaceAllString(name, "")

	// Iteratively strip trailing packaging/tuning tags (-GGUF, -Instruct, -Chat, -it, etc.).
	for {
		before := name
		name = strings.TrimRight(name, "-_. ")
		name = reFormatTag.ReplaceAllString(name, "")
		name = strings.TrimRight(name, "-_. ")
		name = reChatTag.ReplaceAllString(name, "")
		name = strings.TrimRight(name, "-_. ")
		if name == before {
			break
		}
	}

	// Normalize separators and casing.
	clean := strings.ToLower(name)
	clean = strings.ReplaceAll(clean, "_", "-")
	clean = reMultiSep.ReplaceAllString(clean, "-")
	clean = reNonAlphaNum.ReplaceAllString(clean, "")
	clean = strings.Trim(clean, "-.")

	// Strip trailing date tags only if stripping doesn't empty the name.
	if stripped := reDateTag.ReplaceAllString(clean, ""); stripped != "" {
		// Keep date tag out of canonical ID unless explicitly aliased.
		clean = strings.Trim(stripped, "-.")
	}

	// Check alias on normalized canonical ID.
	if alias, ok := n.lookupAlias(clean); ok {
		clean = alias
	}

	meta.CanonicalID = clean
	populateDerived(&meta, clean)
	return meta
}

// Normalize returns just the canonical ID string.
func (n *Normalizer) Normalize(raw string) string {
	return n.Parse(raw).CanonicalID
}

// NormalizePair combines a repo ID and filename, taking the canonical ID from whichever is cleaner
// and quant metadata from the filename.
func (n *Normalizer) NormalizePair(repoID, filename string) Metadata {
	fileMeta := n.Parse(filename)
	if repoID == "" {
		return fileMeta
	}
	repoMeta := n.Parse(repoID)
	// Prefer repo canonical ID when available because filenames sometimes abbreviate the model name,
	// while keeping quant/shard/imatrix info from the filename.
	if repoMeta.CanonicalID != "" {
		fileMeta.CanonicalID = repoMeta.CanonicalID
		if fileMeta.Family == "" {
			fileMeta.Family = repoMeta.Family
		}
		if fileMeta.Version == "" {
			fileMeta.Version = repoMeta.Version
		}
		if fileMeta.TotalParamsB == 0 {
			fileMeta.TotalParamsB = repoMeta.TotalParamsB
		}
		if fileMeta.ActiveParamsB == 0 {
			fileMeta.ActiveParamsB = repoMeta.ActiveParamsB
		}
		if fileMeta.Architecture == "" {
			fileMeta.Architecture = repoMeta.Architecture
		}
	}
	return fileMeta
}

func (n *Normalizer) lookupAlias(key string) (string, bool) {
	if n == nil || len(n.aliases) == 0 {
		return "", false
	}
	v, ok := n.aliases[strings.ToLower(strings.TrimSpace(key))]
	return v, ok
}

func populateDerived(meta *Metadata, clean string) {
	if clean == "" {
		return
	}

	if m := reFamilyVer.FindStringSubmatch(clean); len(m) == 3 {
		meta.Family = m[1]
		meta.Version = m[2]
	} else if idx := strings.IndexByte(clean, '-'); idx > 0 {
		meta.Family = clean[:idx]
	} else {
		meta.Family = clean
	}

	// Check MoE formats: "8x7b" or "30b-a3b".
	if m := reMoEMult.FindStringSubmatch(clean); len(m) == 3 {
		experts, _ := strconv.ParseFloat(m[1], 64)
		each, _ := strconv.ParseFloat(m[2], 64)
		meta.TotalParamsB = experts * each
		meta.ActiveParamsB = each * 2 // typical top-2 routing heuristic if active not explicit
		meta.Architecture = model.ArchMoE
	}
	if m := reActiveParam.FindStringSubmatch(clean); len(m) == 2 {
		meta.ActiveParamsB, _ = strconv.ParseFloat(m[1], 64)
		meta.Architecture = model.ArchMoE
	}
	if meta.TotalParamsB == 0 {
		if m := reTotalParam.FindStringSubmatch(clean); len(m) == 2 {
			meta.TotalParamsB, _ = strconv.ParseFloat(m[1], 64)
		}
	}
	if meta.Architecture == "" {
		if strings.Contains(clean, "moe") {
			meta.Architecture = model.ArchMoE
		} else if meta.TotalParamsB > 0 {
			meta.Architecture = model.ArchDense
		}
	}
}
