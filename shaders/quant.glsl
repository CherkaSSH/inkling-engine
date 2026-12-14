// Repacked weight layouts (src/model.cpp upload_mat) and row addressing. Exactly one TYPE_* is defined.
//   Q4_K   : native 144 B blocks                                  (q)
//   Q6_K   : 212 B blocks = ql[128] qh[64] scales[16] d f16 pad  (q)
//   Q8_0   : planes  d f16 (s) | qs 32 B (q)                       per 32-block
//   Q5_0   : planes  d f16 (s) | qh u32 (h) | qs 16 B (q)          per 32-block
//   Q2_0   : planes  d f16 (s) | qs 16 B (q), bits reordered       per 64-block
//   IQ1_S  : planes  d f16 (s) | qs 32 B (q) | qh 8xu16 (h)        per 256-block, grid table (g)
//   F16    : plain halves (q)
// row_base() turns plane bases + row into row pointers once; the dot kernels then use 32-bit offsets
// (64-bit integer math is emulated on this GPU). Integer-dot kernels live in quantq.glsl; the float
// path below exists only for F16 (the router).
// R, NT, LPR are macros in the including kernels; do not use them as identifiers here.

struct rowp { uint64_t q, s, h; };

#if defined(TYPE_Q4_K)
#define BQ 144u
#define BS 0u
#define BH 0u
#elif defined(TYPE_Q5_K)
#define BQ 176u    // native 176 B block_q5_K: d f16, dmin f16, scales[12], qh[32], qs[128] (256 elements)
#define BS 0u
#define BH 0u
#elif defined(TYPE_IQ4_NL)
#define BQ 18u     // native block_iq4_nl: d f16, qs[16] (32 elements)
#define BS 0u
#define BH 0u
#elif defined(TYPE_IQ4_XS)
#define BQ 136u    // native 136 B block_iq4_xs: d f16, scales_h u16, scales_l[4], qs[128] (256 elements)
#define BS 0u
#define BH 0u
#elif defined(TYPE_Q6_K)
#define BQ 212u
#define BS 0u
#define BH 0u
#elif defined(TYPE_Q8_0)
#define BQ 32u
#define BS 2u
#define BH 0u
#elif defined(TYPE_Q8_0_RAW)
#define BQ 34u     // native 34 B block_q8_0: d f16 (2 B) + qs[32] i8 (32 B)
#define BS 0u
#define BH 0u
#elif defined(TYPE_Q5_0)
#define BQ 16u
#define BS 2u
#define BH 4u
#elif defined(TYPE_Q2_0)
#define BQ 16u
#define BS 2u
#define BH 0u
#elif defined(TYPE_Q2_K)
#define BQ 84u     // native 84 B block_q2_K: scales[16], qs[64], d f16, dmin f16 (256 elements)
#define BS 0u
#define BH 0u
#elif defined(TYPE_IQ1_S)
#define BQ 64u
#define BS 2u
#define BH 4u
#elif defined(TYPE_IQ1_M)
#define BQ 56u     // native 56 B block_iq1_m: qs[32], qh[16], scales[8] (256 elements), grid table (g)
#define BS 0u
#define BH 0u
#elif defined(TYPE_IQ2_XXS)
#define BQ 66u     // native 66 B block_iq2_xxs: d f16, qs[32] u16 (256 elements), grid table (g)
#define BS 0u
#define BH 0u
#elif defined(TYPE_IQ2_XS)
#define BQ 74u     // native 74 B block_iq2_xs: d f16, qs[32] u16, scales[8] (256 elements), grid table (g)
#define BS 0u
#define BH 0u
#elif defined(TYPE_IQ2_S)
#define BQ 82u     // native 82 B block_iq2_s: d f16, qs[32], signs[32], qh[8], scales[8] (256 elements), grid table (g)
#define BS 0u
#define BH 0u
#elif defined(TYPE_IQ3_XXS)
#define BQ 98u     // native 98 B block_iq3_xxs: d f16, qs[64], scales_and_signs[32] (256 elements), grid table (g)
#define BS 0u
#define BH 0u
#elif defined(TYPE_IQ3_S)
#define BQ 110u    // native 110 B block_iq3_s: d f16, qs[64], qh[8], signs[32], scales[4] (256 elements), grid table (g)
#define BS 0u
#define BH 0u
#elif defined(TYPE_NVFP4)
#define BQ 36u     // native 36 B block_nvfp4: d[4] UE4M3 scales + qs[32] nibbles (64 elements)
#define BS 0u
#define BH 0u
#elif defined(TYPE_BF16)
#define BQ 32u     // "block" = one unit of 16 bf16s; blk_row = K/16
#define BS 0u
#define BH 0u
#elif defined(TYPE_F16)
#define BQ 32u     // "block" = one unit of 16 halves; blk_row = K/16
#define BS 0u
#define BH 0u
#elif defined(TYPE_F32)
#define BQ 64u     // "block" = one unit of 16 floats; blk_row = K/16
#define BS 0u
#define BH 0u
#else
#error "no TYPE_* defined"
#endif

rowp row_base(uint64_t Wq, uint64_t Ws, uint64_t Wh, uint row, uint blk_row) {
    const uint nb = row * blk_row;   // < 2^32 for every tensor of this model
    rowp p;
    p.q = Wq + uint64_t(nb) * BQ;
    p.s = Ws + uint64_t(nb) * BS;
    p.h = Wh + uint64_t(nb) * BH;
    return p;
}

#if defined(TYPE_F16)
// 16 weights of unit u as two runs of 8 consecutive elements (k0.., k1..)
void dq(rowp P, uint64_t Wg, uint u, out float w[16], out uint k0, out uint k1) {
    const uvec4 p0 = PU32x4(P.q).v[2u * u];
    const uvec4 p1 = PU32x4(P.q).v[2u * u + 1u];
    const uint pw[8] = uint[8](p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w);
    [[unroll]] for (uint i = 0; i < 8u; ++i) {
        const vec2 v = unpackHalf2x16(pw[i]);
        w[2u * i] = v.x;
        w[2u * i + 1u] = v.y;
    }
    k0 = u * 16u;
    k1 = k0 + 8u;
}
#endif
#if defined(TYPE_F32)
void dq(rowp P, uint64_t Wg, uint u, out float w[16], out uint k0, out uint k1) {
    [[unroll]] for (uint i = 0; i < 4u; ++i) {
        const vec4 v = PF32x4(P.q).v[4u * u + i];
        w[4u * i] = v.x; w[4u * i + 1u] = v.y; w[4u * i + 2u] = v.z; w[4u * i + 3u] = v.w;
    }
    k0 = u * 16u;
    k1 = k0 + 8u;
}
#endif
