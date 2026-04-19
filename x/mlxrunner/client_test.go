package mlxrunner

import "testing"

func TestEstimateKVCacheBytesFromConfig(t *testing.T) {
	// formula: 2 (K+V) * layers * kvHeads * headDim * ctx * 2 (bytes/elem)
	const expectQwen36x8x128 = uint64(2) * 36 * 8 * 128 * 4096 * 2 // 603,979,776

	tests := []struct {
		name   string
		config string
		numCtx int
		want   uint64
	}{
		{
			name: "qwen3 style with explicit kv heads and head_dim",
			config: `{
				"num_hidden_layers": 36,
				"num_attention_heads": 64,
				"num_key_value_heads": 8,
				"head_dim": 128,
				"hidden_size": 8192,
				"max_position_embeddings": 262144
			}`,
			numCtx: 4096,
			want:   expectQwen36x8x128,
		},
		{
			name: "fallback num_kv_heads -> num_attention_heads",
			config: `{
				"num_hidden_layers": 2,
				"num_attention_heads": 4,
				"head_dim": 8,
				"max_position_embeddings": 1024
			}`,
			numCtx: 10,
			want:   uint64(2) * 2 * 4 * 8 * 10 * 2, // 2560
		},
		{
			name: "fallback head_dim -> hidden_size/num_attention_heads",
			config: `{
				"num_hidden_layers": 2,
				"num_attention_heads": 4,
				"num_key_value_heads": 4,
				"hidden_size": 32,
				"max_position_embeddings": 1024
			}`,
			numCtx: 10,
			want:   uint64(2) * 2 * 4 * 8 * 10 * 2, // head_dim resolves to 32/4=8
		},
		{
			name: "multimodal: dims pulled from text_config",
			config: `{
				"vision_config": {"image_size": 896},
				"text_config": {
					"num_hidden_layers": 4,
					"num_attention_heads": 8,
					"num_key_value_heads": 2,
					"head_dim": 16,
					"hidden_size": 128,
					"max_position_embeddings": 8192
				}
			}`,
			numCtx: 512,
			want:   uint64(2) * 4 * 2 * 16 * 512 * 2, // 262,144
		},
		{
			name:   "invalid JSON returns 0",
			config: `{not json`,
			numCtx: 4096,
			want:   0,
		},
		{
			name:   "empty config returns 0",
			config: `{}`,
			numCtx: 4096,
			want:   0,
		},
		{
			name: "missing num_kv_heads and num_attention_heads returns 0",
			config: `{
				"num_hidden_layers": 4,
				"head_dim": 16
			}`,
			numCtx: 4096,
			want:   0,
		},
		{
			name: "numCtx<=0 falls back to max_position_embeddings",
			config: `{
				"num_hidden_layers": 2,
				"num_key_value_heads": 2,
				"head_dim": 4,
				"max_position_embeddings": 1024
			}`,
			numCtx: 0,
			want:   uint64(2) * 2 * 2 * 4 * 1024 * 2, // 65,536
		},
		{
			name: "numCtx > max_position_embeddings is capped",
			config: `{
				"num_hidden_layers": 2,
				"num_key_value_heads": 2,
				"head_dim": 4,
				"max_position_embeddings": 1024
			}`,
			numCtx: 99999,
			want:   uint64(2) * 2 * 2 * 4 * 1024 * 2,
		},
		{
			name: "numCtx<=0 with no max_position_embeddings returns 0",
			config: `{
				"num_hidden_layers": 2,
				"num_key_value_heads": 2,
				"head_dim": 4
			}`,
			numCtx: 0,
			want:   0,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := estimateKVCacheBytesFromConfig([]byte(tt.config), tt.numCtx)
			if got != tt.want {
				t.Errorf("estimateKVCacheBytesFromConfig() = %d, want %d", got, tt.want)
			}
		})
	}
}

// gemma3-style: explicit layer_types mix. Sliding layers cap at sw, full
// layers grow to ctx. Verified against x/models/gemma3.NewCachesWithCtx.
func TestEstimateKVCacheBytesGemma3LayerTypes(t *testing.T) {
	// 6 layers: 5 sliding + 1 full (matches gemma-3-270m's pattern).
	// Per-token bytes = 2 (K+V) * 1 kvHead * 256 headDim * 2 (bf16) = 1024.
	cfg := []byte(`{
		"num_hidden_layers": 6,
		"num_attention_heads": 4,
		"num_key_value_heads": 1,
		"head_dim": 256,
		"max_position_embeddings": 32768,
		"sliding_window": 512,
		"layer_types": [
			"sliding_attention","sliding_attention","sliding_attention",
			"sliding_attention","sliding_attention","full_attention"
		],
		"torch_dtype": "bfloat16"
	}`)
	const numCtx = 4096
	const perToken = uint64(2 * 1 * 256 * 2)
	want := perToken * (5*512 + 1*4096) // sliding capped at sw=512
	if got := estimateKVCacheBytesFromConfig(cfg, numCtx); got != want {
		t.Errorf("gemma3 layer_types estimate = %d, want %d", got, want)
	}
}

// gemma3-style fallback: no layer_types, sliding_window_pattern=6 means
// 1 in 6 layers (indices 5, 11, 17, ...) is full attention.
func TestEstimateKVCacheBytesGemma3PatternFallback(t *testing.T) {
	cfg := []byte(`{
		"num_hidden_layers": 18,
		"num_attention_heads": 4,
		"num_key_value_heads": 1,
		"head_dim": 256,
		"max_position_embeddings": 32768,
		"sliding_window": 512,
		"sliding_window_pattern": 6,
		"torch_dtype": "bfloat16"
	}`)
	const numCtx = 4096
	const perToken = uint64(2 * 1 * 256 * 2)
	// 18 layers / 6 = 3 full layers, 15 sliding.
	want := perToken * (15*512 + 3*4096)
	if got := estimateKVCacheBytesFromConfig(cfg, numCtx); got != want {
		t.Errorf("gemma3 pattern fallback estimate = %d, want %d", got, want)
	}
}

// gemma4 E2B-style: 35 layers, 20 shared (last 20 reuse donor KV from
// earlier same-type layers). Borrowed from x/models/gemma4/gemma4_test.go.
func TestEstimateKVCacheBytesGemma4E2BSharing(t *testing.T) {
	cfg := []byte(`{
		"text_config": {
			"num_hidden_layers": 35,
			"num_attention_heads": 8,
			"num_key_value_heads": 1,
			"head_dim": 256,
			"max_position_embeddings": 131072,
			"sliding_window": 512,
			"sliding_window_pattern": 5,
			"num_kv_shared_layers": 20,
			"layer_types": [
				"sliding_attention","sliding_attention","sliding_attention","sliding_attention","full_attention",
				"sliding_attention","sliding_attention","sliding_attention","sliding_attention","full_attention",
				"sliding_attention","sliding_attention","sliding_attention","sliding_attention","full_attention",
				"sliding_attention","sliding_attention","sliding_attention","sliding_attention","full_attention",
				"sliding_attention","sliding_attention","sliding_attention","sliding_attention","full_attention",
				"sliding_attention","sliding_attention","sliding_attention","sliding_attention","full_attention",
				"sliding_attention","sliding_attention","sliding_attention","sliding_attention","full_attention"
			],
			"torch_dtype": "bfloat16"
		}
	}`)
	const numCtx = 4096
	const perToken = uint64(2 * 1 * 256 * 2)
	// 35 layers, 20 shared -> 15 own KV. With pattern of 4 sliding + 1
	// full per group of 5, the first 15 layers are 12 sliding + 3 full.
	want := perToken * (12*512 + 3*4096)
	if got := estimateKVCacheBytesFromConfig(cfg, numCtx); got != want {
		t.Errorf("gemma4 E2B estimate = %d, want %d", got, want)
	}
}

// torch_dtype=float32 doubles the per-element size.
func TestEstimateKVCacheBytesFloat32Dtype(t *testing.T) {
	cfgBF16 := `{
		"num_hidden_layers": 4,
		"num_key_value_heads": 2,
		"head_dim": 8,
		"max_position_embeddings": 1024,
		"torch_dtype": "bfloat16"
	}`
	cfgFP32 := `{
		"num_hidden_layers": 4,
		"num_key_value_heads": 2,
		"head_dim": 8,
		"max_position_embeddings": 1024,
		"torch_dtype": "float32"
	}`
	bf16 := estimateKVCacheBytesFromConfig([]byte(cfgBF16), 256)
	fp32 := estimateKVCacheBytesFromConfig([]byte(cfgFP32), 256)
	if bf16 == 0 || fp32 != 2*bf16 {
		t.Errorf("expected fp32 to be 2x bf16: bf16=%d fp32=%d", bf16, fp32)
	}
}

func TestEstimateKVCacheBytesScalesLinearlyWithCtx(t *testing.T) {
	cfg := []byte(`{
		"num_hidden_layers": 36,
		"num_key_value_heads": 8,
		"head_dim": 128,
		"max_position_embeddings": 262144
	}`)

	at4k := estimateKVCacheBytesFromConfig(cfg, 4096)
	at2k := estimateKVCacheBytesFromConfig(cfg, 2048)
	at1k := estimateKVCacheBytesFromConfig(cfg, 1024)

	if at4k == 0 || at2k == 0 || at1k == 0 {
		t.Fatalf("unexpected zero estimate: at1k=%d at2k=%d at4k=%d", at1k, at2k, at4k)
	}
	if at4k != 2*at2k {
		t.Errorf("expected 4k estimate to be 2x 2k: at4k=%d at2k=%d", at4k, at2k)
	}
	if at2k != 2*at1k {
		t.Errorf("expected 2k estimate to be 2x 1k: at2k=%d at1k=%d", at2k, at1k)
	}
}

// qwen3.5 9b-style hybrid: 32 hidden layers, every 4th is full attention
// (8 full, 24 linear). Full layers scale with ctx; linear layers pin to a
// fixed RecurrentCache footprint regardless of num_ctx.
func TestEstimateKVCacheBytesQwen35Hybrid9B(t *testing.T) {
	cfg := []byte(`{
		"text_config": {
			"num_hidden_layers": 32,
			"num_attention_heads": 32,
			"num_key_value_heads": 4,
			"head_dim": 128,
			"max_position_embeddings": 262144,
			"full_attention_interval": 4,
			"linear_num_key_heads": 16,
			"linear_num_value_heads": 32,
			"linear_key_head_dim": 128,
			"linear_value_head_dim": 128,
			"linear_conv_kernel_dim": 4,
			"torch_dtype": "bfloat16"
		}
	}`)
	const numCtx = 32768
	const dtype = uint64(2)
	const perToken = 2 * 4 * 128 * dtype                                   // full-layer per-token
	const recurrent = uint64(3)*(2*16*128+32*128)*dtype + 32*128*128*dtype // linear per-layer
	want := 8*perToken*numCtx + 24*recurrent
	if got := estimateKVCacheBytesFromConfig(cfg, numCtx); got != want {
		t.Errorf("qwen3.5 9b hybrid estimate = %d, want %d", got, want)
	}
}

// qwen3.5 27b-style hybrid: 64 hidden layers, every 4th is full attention
// (16 full, 48 linear). Same linear dims as 9b; full layers have wider GQA.
func TestEstimateKVCacheBytesQwen35Hybrid27B(t *testing.T) {
	cfg := []byte(`{
		"text_config": {
			"num_hidden_layers": 64,
			"num_attention_heads": 40,
			"num_key_value_heads": 8,
			"head_dim": 128,
			"max_position_embeddings": 262144,
			"full_attention_interval": 4,
			"linear_num_key_heads": 16,
			"linear_num_value_heads": 32,
			"linear_key_head_dim": 128,
			"linear_value_head_dim": 128,
			"linear_conv_kernel_dim": 4,
			"torch_dtype": "bfloat16"
		}
	}`)
	const numCtx = 16384
	const dtype = uint64(2)
	const perToken = 2 * 8 * 128 * dtype
	const recurrent = uint64(3)*(2*16*128+32*128)*dtype + 32*128*128*dtype
	want := 16*perToken*numCtx + 48*recurrent
	if got := estimateKVCacheBytesFromConfig(cfg, numCtx); got != want {
		t.Errorf("qwen3.5 27b hybrid estimate = %d, want %d", got, want)
	}
}

// Without a complete set of linear_* dims the estimator must fall back to
// the pre-hybrid behaviour (every non-sliding layer counted as full
// attention) so unknown configs stay conservative rather than under-count.
func TestEstimateKVCacheBytesFallsBackWhenLinearDimsMissing(t *testing.T) {
	// Missing linear_conv_kernel_dim: hasLinearConfig should be false.
	cfg := []byte(`{
		"num_hidden_layers": 32,
		"num_attention_heads": 32,
		"num_key_value_heads": 4,
		"head_dim": 128,
		"max_position_embeddings": 262144,
		"full_attention_interval": 4,
		"linear_num_key_heads": 16,
		"linear_num_value_heads": 32,
		"linear_key_head_dim": 128,
		"linear_value_head_dim": 128,
		"torch_dtype": "bfloat16"
	}`)
	const numCtx = 4096
	const perToken = uint64(2 * 4 * 128 * 2)
	want := perToken * 32 * numCtx // every layer counted as full
	if got := estimateKVCacheBytesFromConfig(cfg, numCtx); got != want {
		t.Errorf("fallback estimate = %d, want %d", got, want)
	}
}
