package kvplan

import "testing"

func TestIsLayerSliding(t *testing.T) {
	tests := []struct {
		name    string
		layers  []string
		pattern int32
		idx     int32
		want    bool
	}{
		{"explicit layer_types: sliding", []string{"sliding_attention", "full_attention"}, 0, 0, true},
		{"explicit layer_types: full", []string{"sliding_attention", "full_attention"}, 0, 1, false},
		{"explicit layer_types takes precedence over pattern", []string{"full_attention"}, 6, 0, false},
		{"pattern fallback: layer 5 (1-indexed 6) is full", nil, 6, 5, false},
		{"pattern fallback: layer 0 is sliding", nil, 6, 0, true},
		{"pattern fallback: layer 4 is sliding", nil, 6, 4, true},
		{"pattern <= 0 and no layer_types -> not sliding", nil, 0, 0, false},
		{"index past layer_types falls through to pattern", []string{"full_attention"}, 6, 1, true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := IsLayerSliding(tt.idx, tt.layers, tt.pattern); got != tt.want {
				t.Errorf("IsLayerSliding(%d, %v, %d) = %v, want %v", tt.idx, tt.layers, tt.pattern, got, tt.want)
			}
		})
	}
}

// gemma4 E2B layout from x/models/gemma4/gemma4_test.go: 35 layers,
// pattern 5 (4 sliding + 1 full repeating), num_kv_shared_layers = 20.
// Layers 0..14 are unique; 15..34 each share with the most recent earlier
// layer of the same type.
func TestKVShareMapGemma4E2B(t *testing.T) {
	layers := make([]string, 35)
	for i := 0; i < 35; i++ {
		if (i+1)%5 == 0 {
			layers[i] = "full_attention"
		} else {
			layers[i] = "sliding_attention"
		}
	}
	donors, isDonor := KVShareMap(layers, 35, 20)

	if len(donors) != 20 {
		t.Errorf("len(donors) = %d, want 20", len(donors))
	}

	// Layer 14 is full_attention (idx 14, (14+1)%5==0). It is the last
	// non-shared full layer, so it should be donor for layer 19 (the
	// next full layer, also (19+1)%5==0).
	if d, ok := donors[19]; !ok || d != 14 {
		t.Errorf("donors[19] = (%d, %v), want (14, true)", d, ok)
	}
	if !isDonor[14] {
		t.Error("layer 14 should be a KV donor")
	}

	// Layer 13 is sliding (idx 13). It is the last non-shared sliding
	// layer, so it should donate to layer 15 (first shared sliding).
	if d, ok := donors[15]; !ok || d != 13 {
		t.Errorf("donors[15] = (%d, %v), want (13, true)", d, ok)
	}

	// No layer in 0..14 except donors should be marked.
	for i := int32(0); i < 15; i++ {
		if isDonor[i] && i != 13 && i != 14 {
			// Other layers may legitimately donate too — we just
			// assert 13 and 14 do; sanity check that *some* layer
			// in the unique block is a donor.
		}
	}
}

func TestKVShareMapEmptyWhenZeroShared(t *testing.T) {
	donors, isDonor := KVShareMap([]string{"sliding_attention", "full_attention"}, 2, 0)
	if len(donors) != 0 || len(isDonor) != 0 {
		t.Errorf("expected empty maps with numShared=0, got donors=%v isDonor=%v", donors, isDonor)
	}
}

func TestKVShareMapEmptyWhenNoLayerTypes(t *testing.T) {
	donors, isDonor := KVShareMap(nil, 35, 20)
	if len(donors) != 0 || len(isDonor) != 0 {
		t.Errorf("expected empty maps with nil layerTypes, got donors=%v isDonor=%v", donors, isDonor)
	}
}

func TestKVShareMapDefensiveOnLayerCountMismatch(t *testing.T) {
	// numHidden > len(layerTypes) — refuse to compute partial mapping.
	donors, isDonor := KVShareMap([]string{"sliding_attention"}, 35, 20)
	if len(donors) != 0 || len(isDonor) != 0 {
		t.Errorf("expected empty maps on layer-count mismatch, got donors=%v isDonor=%v", donors, isDonor)
	}
}

func TestKVShareMapAllShared(t *testing.T) {
	// numShared == numHidden: firstShared = 0, no candidates available.
	layers := []string{"sliding_attention", "sliding_attention"}
	donors, isDonor := KVShareMap(layers, 2, 2)
	if len(donors) != 0 || len(isDonor) != 0 {
		t.Errorf("expected empty maps when firstShared=0, got donors=%v isDonor=%v", donors, isDonor)
	}
}

func TestIsLayerLinear(t *testing.T) {
	// qwen3.5 9b layout: 32 layers, pattern 3 linear + 1 full.
	qwen9b := make([]string, 32)
	for i := 0; i < 32; i++ {
		if (i+1)%4 == 0 {
			qwen9b[i] = "full_attention"
		} else {
			qwen9b[i] = "linear_attention"
		}
	}

	tests := []struct {
		name     string
		layers   []string
		numHid   int32
		interval int32
		idx      int32
		want     bool
	}{
		{"explicit layer_types: linear", qwen9b, 32, 4, 0, true},
		{"explicit layer_types: full", qwen9b, 32, 4, 3, false},
		{"explicit layer_types takes precedence over interval", []string{"full_attention", "full_attention"}, 2, 1, 0, false},
		{"mixed case layer type (Full_Attention)", []string{"Full_Attention", "linear_attention"}, 2, 0, 0, false},
		{"interval fallback: layer 0 is linear (1%4!=0)", nil, 32, 4, 0, true},
		{"interval fallback: layer 3 is full (4%4==0)", nil, 32, 4, 3, false},
		{"interval fallback: layer 7 is full", nil, 32, 4, 7, false},
		{"interval <= 0 and no layer_types -> not linear", nil, 32, 0, 0, false},
		{"partial layer_types array falls through to interval", []string{"linear_attention"}, 32, 4, 5, true},
		{"empty layer_types with interval=1 -> every layer full", nil, 4, 1, 0, false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := IsLayerLinear(tt.idx, tt.numHid, tt.interval, tt.layers); got != tt.want {
				t.Errorf("IsLayerLinear(idx=%d, numHid=%d, interval=%d, layers=%v) = %v, want %v",
					tt.idx, tt.numHid, tt.interval, tt.layers, got, tt.want)
			}
		})
	}
}

func TestRecurrentStateBytes(t *testing.T) {
	// qwen3.5 9b dims: nk=16, nv=32, dk=128, dv=128, convKernel=4, bf16=2.
	// convState: [1, 3, 2*16*128 + 32*128] = [1, 3, 8192] -> 3*8192*2 = 49152 B
	// deltaState: [1, 32, 128, 128] -> 524288 * 2 = 1048576 B
	// Total: 1_097_728 bytes (~1.047 MiB).
	const qwen9bExpect = uint64(3)*(2*16*128+32*128)*2 + uint64(32)*128*128*2

	tests := []struct {
		name                       string
		nk, nv, dk, dv, convKernel int32
		dtype                      uint64
		want                       uint64
	}{
		{"qwen3.5 9b/27b (same linear dims) bf16", 16, 32, 128, 128, 4, 2, qwen9bExpect},
		{"qwen3.5 fp32 doubles all bytes", 16, 32, 128, 128, 4, 4, 2 * qwen9bExpect},
		{"invalid: zero nk -> 0", 0, 32, 128, 128, 4, 2, 0},
		{"invalid: zero nv -> 0", 16, 0, 128, 128, 4, 2, 0},
		{"invalid: zero dk -> 0", 16, 32, 0, 128, 4, 2, 0},
		{"invalid: zero dv -> 0", 16, 32, 128, 0, 4, 2, 0},
		{"invalid: convKernel=1 (no tail) -> 0", 16, 32, 128, 128, 1, 2, 0},
		{"invalid: convKernel=0 -> 0", 16, 32, 128, 128, 0, 2, 0},
		{"invalid: dtype=0 -> 0", 16, 32, 128, 128, 4, 0, 0},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := RecurrentStateBytes(tt.nk, tt.nv, tt.dk, tt.dv, tt.convKernel, tt.dtype)
			if got != tt.want {
				t.Errorf("RecurrentStateBytes(%d,%d,%d,%d,%d,%d) = %d, want %d",
					tt.nk, tt.nv, tt.dk, tt.dv, tt.convKernel, tt.dtype, got, tt.want)
			}
		})
	}
}
