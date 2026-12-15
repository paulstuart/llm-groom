package canonical

import (
	"testing"

	"github.com/paulstuart/llm-groom/internal/model"
)

func TestNormalizeExamplesFromPlan(t *testing.T) {
	n := New(nil)
	inputs := []string{
		"Qwen/Qwen3-Coder-30B-A3B-Instruct",
		"bartowski/Qwen3-Coder-30B-A3B-Instruct-GGUF",
		"Qwen3-Coder-30B-A3B-Instruct-Q5_K_M.gguf",
		"Qwen3-Coder-30B-A3B-Instruct-Q5_K_M-00001-of-00003.gguf",
		"bartowski/Qwen_Qwen3-Coder-30B-A3B-Instruct-GGUF",
		"user.Qwen3-Coder-30B-A3B-Instruct-Q5_K_M",
		"extra.Qwen3-Coder-30B-A3B-GGUF",
		"builtin.Qwen3-Coder-30B-A3B-Instruct",
	}

	want := "qwen3-coder-30b-a3b"
	for _, in := range inputs {
		meta := n.Parse(in)
		if meta.CanonicalID != want {
			t.Errorf("Parse(%q).CanonicalID = %q, want %q", in, meta.CanonicalID, want)
		}
		if meta.Architecture != model.ArchMoE {
			t.Errorf("Parse(%q).Architecture = %q, want moe", in, meta.Architecture)
		}
		if meta.TotalParamsB != 30 {
			t.Errorf("Parse(%q).TotalParamsB = %v, want 30", in, meta.TotalParamsB)
		}
		if meta.ActiveParamsB != 3 {
			t.Errorf("Parse(%q).ActiveParamsB = %v, want 3", in, meta.ActiveParamsB)
		}
	}
}

func TestParseQuantImatrixAndShards(t *testing.T) {
	n := New(map[string]string{
		"deepseek-r1-distill-qwen-32b": "deepseek-r1-qwen-32b",
	})

	cases := []struct {
		input      string
		wantID     string
		wantQuant  string
		wantArch   string
		wantImat   bool
		wantShardI int
		wantShardT int
	}{
		{
			input:     "Qwen2.5-Coder-32B-Instruct-Q6_K.gguf",
			wantID:    "qwen2.5-coder-32b",
			wantQuant: "Q6_K",
			wantArch:  model.ArchDense,
		},
		{
			input:     "DeepSeek-R1-Distill-Qwen-32B-UD-Q4_K_XL.gguf",
			wantID:    "deepseek-r1-qwen-32b",
			wantQuant: "UD-Q4_K_XL",
			wantArch:  model.ArchDense,
		},
		{
			input:     "Llama-3.3-70B-Instruct-IQ4_XS-imatrix.gguf",
			wantID:    "llama-3.3-70b",
			wantQuant: "IQ4_XS",
			wantArch:  model.ArchDense,
			wantImat:  true,
		},
		{
			input:      "Mixtral-8x7B-Instruct-v0.1-Q4_K_M-00002-of-00004.gguf",
			wantID:     "mixtral-8x7b-instruct-v0.1",
			wantQuant:  "Q4_K_M",
			wantArch:   model.ArchMoE,
			wantShardI: 2,
			wantShardT: 4,
		},
	}

	for _, tc := range cases {
		got := n.Parse(tc.input)
		if got.CanonicalID != tc.wantID {
			t.Errorf("Parse(%q).CanonicalID = %q, want %q", tc.input, got.CanonicalID, tc.wantID)
		}
		if got.QuantLevel != tc.wantQuant {
			t.Errorf("Parse(%q).QuantLevel = %q, want %q", tc.input, got.QuantLevel, tc.wantQuant)
		}
		if got.Architecture != tc.wantArch {
			t.Errorf("Parse(%q).Architecture = %q, want %q", tc.input, got.Architecture, tc.wantArch)
		}
		if got.IsImatrix != tc.wantImat {
			t.Errorf("Parse(%q).IsImatrix = %v, want %v", tc.input, got.IsImatrix, tc.wantImat)
		}
		if got.ShardIndex != tc.wantShardI || got.ShardTotal != tc.wantShardT {
			t.Errorf("Parse(%q) shards = %d/%d, want %d/%d", tc.input, got.ShardIndex, got.ShardTotal, tc.wantShardI, tc.wantShardT)
		}
	}
}
