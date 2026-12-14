// TurboQuant KV-cache codec (Zandieh et al., "TurboQuant: Online Vector Quantization with Near-optimal
// Distortion Rate", ICLR 2026), MSE variant: a 128-dim head vector x is rotated by the randomized Hadamard
// transform u = H D x / sqrt(128) (orthonormal), each coordinate of u / (|x| / sqrt(128)) ~ N(0, 1) is coded
// with the Lloyd-Max quantizer for N(0, 1) at KV_TQ bits, and a least-squares scale s minimises |u - s c|.
// Attention works in the rotated domain: q.k = (R q).(s c); sum_j p_j v_j = R^T sum_j p_j s_j c_j.
// Requires: workgroup of 128 invocations, subgroup size 32 (invocation i holds coordinate i).
//
// Row layout per (cell, kv head): codes (KV_TQ == 4: 64 B, nibble i in byte i/2; KV_TQ == 3: three
// 16-byte bit planes) in the codes plane, f32 scale in the scale plane.
// TQ_CODEBOOK_ONLY: only the codebook (no s_rht shared array or subgroup transform), for kernels with
// other workgroup / subgroup shapes.

#if KV_TQ == 4
#define TQ_LEVELS 16u
#define TQ_ROW_BYTES 64u
const float TQ_CB[16] = float[16](-2.7326, -2.0690, -1.6181, -1.2562, -0.9424, -0.6568, -0.3881, -0.1284,
                                  0.1284, 0.3881, 0.6568, 0.9424, 1.2562, 1.6181, 2.0690, 2.7326);
#elif KV_TQ == 3
#define TQ_LEVELS 8u
#define TQ_ROW_BYTES 48u
const float TQ_CB[8] = float[8](-2.1520, -1.3440, -0.7560, -0.2451, 0.2451, 0.7560, 1.3440, 2.1520);
#endif

float rht_sign(uint i) { return ((i * 0x9E3779B1u) & 0x10000u) != 0u ? -1.0 : 1.0; }

#ifndef TQ_CODEBOOK_ONLY
shared float s_rht[128];

// unnormalized Walsh-Hadamard transform of the 128 values held one per invocation
float fwht128(float v, uint i) {
    [[unroll]] for (uint h = 1u; h < 32u; h <<= 1u) {
        const float o = subgroupShuffleXor(v, h);
        v = (i & h) != 0u ? o - v : v + o;
    }
    [[unroll]] for (uint h = 32u; h < 128u; h <<= 1u) {
        s_rht[i] = v;
        barrier();
        const float o = s_rht[i ^ h];
        barrier();
        v = (i & h) != 0u ? o - v : v + o;
    }
    return v;
}
float rht_forward(float x, uint i) { return fwht128(x * rht_sign(i), i) * 0.08838834764831845; }
float rht_inverse(float u, uint i) { return fwht128(u, i) * rht_sign(i) * 0.08838834764831845; }
#endif

#ifdef KV_TQ
// code of coordinate z (in units of the expected coordinate std): number of decision thresholds below z
uint tq_code(float z) {
    uint c = 0u;
    [[unroll]] for (uint k = 0u; k + 1u < TQ_LEVELS; ++k) c += z > 0.5 * (TQ_CB[k] + TQ_CB[k + 1u]) ? 1u : 0u;
    return c;
}
#endif
