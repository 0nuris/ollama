// Package kvplan derives per-layer KV-cache classification from a
// HuggingFace-style model config. It contains the small bit of logic that
// must agree between the inference path (x/models/gemma3, x/models/gemma4,
// x/models/qwen3_5) and the pre-load memory estimator in x/mlxrunner.
//
// Everything here is pure Go over plain types so the package builds and
// tests without MLX/cgo and is safe to consume from estimators that run
// before the runner subprocess starts.
package kvplan

import "strings"

// IsLayerSliding reports whether the layer at idx uses sliding-window
// attention. Mirrors the classification used by gemma3 and gemma4: prefer
// an explicit per-layer layer_types array if present; otherwise fall back
// to the legacy sliding_window_pattern (every Nth layer is full attention,
// the rest are sliding).
//
// slidingWindowPattern <= 0 with empty layerTypes means "no sliding"
// (matches the model code which then allocates only KVCache, not
// RotatingKVCache).
func IsLayerSliding(idx int32, layerTypes []string, slidingWindowPattern int32) bool {
	if len(layerTypes) > 0 && int(idx) < len(layerTypes) {
		return layerTypes[idx] == "sliding_attention"
	}
	if slidingWindowPattern <= 0 {
		return false
	}
	return (idx+1)%slidingWindowPattern != 0
}

// KVShareMap computes the gemma4-style KV-sharing layout. The last
// numShared layers each pick a donor: the most recent earlier layer of the
// same attention type (sliding or full). Returns:
//
//	donors  – maps shared-layer index -> donor-layer index
//	isDonor – set of layer indices whose KV is shared by some later layer
//
// When numShared <= 0 or layerTypes is empty (older models without the
// hybrid metadata), both maps are empty and every layer owns its own KV.
func KVShareMap(layerTypes []string, numHidden, numShared int32) (donors map[int32]int32, isDonor map[int32]bool) {
	donors = make(map[int32]int32)
	isDonor = make(map[int32]bool)
	if numShared <= 0 || len(layerTypes) == 0 || numHidden <= 0 {
		return donors, isDonor
	}
	if int(numHidden) > len(layerTypes) {
		// Defensive: layer_types must cover all hidden layers; if it
		// doesn't, refuse to compute a partial mapping rather than
		// guessing.
		return donors, isDonor
	}

	firstShared := numHidden - numShared
	if firstShared <= 0 {
		return donors, isDonor
	}
	prev := layerTypes[:firstShared]

	for i := firstShared; i < numHidden; i++ {
		layerType := layerTypes[i]
		donor := int32(-1)
		for j := len(prev) - 1; j >= 0; j-- {
			if prev[j] == layerType {
				donor = int32(j)
				break
			}
		}
		if donor >= 0 {
			donors[i] = donor
			isDonor[donor] = true
		}
	}
	return donors, isDonor
}

// IsLayerLinear reports whether the layer at idx uses recurrent/linear
// attention (e.g. qwen3.5 gated-delta-net). Linear layers allocate a
// constant-size recurrent state rather than a KV cache that grows with
// context length.
//
// Mirrors x/models/qwen3_5.layerIsLinear:
//   - If layerTypes covers all hidden layers, a layer is linear iff its
//     entry does not contain "full" (case-insensitive).
//   - Otherwise fall back to the full_attention_interval pattern: every
//     Nth layer (1-indexed) is full attention, the rest are linear.
//   - fullAttentionInterval <= 0 with an incomplete layerTypes array
//     means "not a hybrid model" — returns false for every index.
func IsLayerLinear(idx, numHidden, fullAttentionInterval int32, layerTypes []string) bool {
	if int(numHidden) > 0 && len(layerTypes) == int(numHidden) && int(idx) < len(layerTypes) {
		return !strings.Contains(strings.ToLower(layerTypes[idx]), "full")
	}
	if fullAttentionInterval <= 0 {
		return false
	}
	return (idx+1)%fullAttentionInterval != 0
}

// RecurrentStateBytes returns the fixed per-layer state footprint for a
// qwen3.5-style gated-delta-net linear attention layer at batch=1. Mirrors
// the allocation in x/mlxrunner/cache.RecurrentCache.ensure():
//
//	convState:  [1, convKernel-1, 2*Nk*Dk + Nv*Dv]
//	deltaState: [1, Nv, Dv, Dk]
//
// Returns 0 if any required dimension is invalid; callers should then
// omit the recurrent contribution rather than over-count.
func RecurrentStateBytes(linearNumKeyHeads, linearNumValueHeads, linearKeyHeadDim, linearValueHeadDim, linearConvKernelDim int32, dtypeBytes uint64) uint64 {
	if linearNumKeyHeads <= 0 || linearNumValueHeads <= 0 ||
		linearKeyHeadDim <= 0 || linearValueHeadDim <= 0 ||
		linearConvKernelDim <= 1 || dtypeBytes == 0 {
		return 0
	}
	convTail := uint64(linearConvKernelDim - 1)
	convDim := uint64(2)*uint64(linearNumKeyHeads)*uint64(linearKeyHeadDim) +
		uint64(linearNumValueHeads)*uint64(linearValueHeadDim)
	convBytes := convTail * convDim * dtypeBytes
	deltaBytes := uint64(linearNumValueHeads) *
		uint64(linearValueHeadDim) * uint64(linearKeyHeadDim) * dtypeBytes
	return convBytes + deltaBytes
}
