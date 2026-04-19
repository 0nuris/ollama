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
