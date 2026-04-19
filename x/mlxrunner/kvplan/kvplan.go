// Package kvplan derives per-layer KV-cache classification from a
// HuggingFace-style model config. It contains the small bit of logic that
// must agree between the inference path (x/models/gemma3, x/models/gemma4)
// and the pre-load memory estimator in x/mlxrunner.
//
// Everything here is pure Go over plain types so the package builds and
// tests without MLX/cgo and is safe to consume from estimators that run
// before the runner subprocess starts.
package kvplan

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
