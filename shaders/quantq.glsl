// Integer dot products of weight units with int8 activation blobs (layout in common.glsl).
// Split into three steps so one unpacked weight unit can serve many tokens:
//   wload(P, Wg, u) -> WU : packed signed int8 weight lanes + f32 scale factors of unit u of a row
//   xload(t, u)     -> XU : the matching activation quants + (scale, sum) pairs of token t
//   wdot(WU, XU)    -> f32 contribution of the unit to W[row] . x
// The including kernel defines the activation accessors (global memory or a shared-memory tile):
//   XQ(t, g) -> uvec4 : quants of 16-group g of token t;   XM(t, g) -> vec2 : (scale, sum) of group g
// UNIT = elements per unit. R, NT, LPR are macros in the including kernels; do not use them here.

struct WU { uvec4 a; uvec4 b; vec4 f; };
struct XU { uvec4 a; uvec4 b; vec4 m; };

#if defined(TYPE_Q4_K)
#define UNIT 32u
// unit u: 16 qs bytes = 16 elements of sub-block 2c (low nibbles) and of sub-block 2c+1 (high nibbles)
WU wload(rowp P, uint64_t Wg, uint u) {
    const uint b = u >> 3, c = (u >> 1) & 3u, hf = u & 1u;
    const uint64_t a = P.q + b * 144u;
    const uvec4 h = PU32x4(a).v[0];
    const uvec4 q = PU32x4(a).v[1u + 2u * c + hf];
    const vec2 dm = unpackHalf2x16(h.x);
    const bool lo = c < 2u;
    const uint sh0 = 16u * (c & 1u), sh1 = sh0 + 8u;
    const uint wA = lo ? h.y : h.w, wB = lo ? h.z : h.y, wC = h.z;
    const uint a0 = (wA >> sh0) & 0xFFu, a1 = (wA >> sh1) & 0xFFu;
    const uint b0 = (wB >> sh0) & 0xFFu, b1 = (wB >> sh1) & 0xFFu;
    const uint c0 = (wC >> sh0) & 0xFFu, c1 = (wC >> sh1) & 0xFFu;
    WU w;
    w.a = q & 0x0F0F0F0Fu;
    w.b = (q >> 4) & 0x0F0F0F0Fu;
    w.f = vec4(dm.x * float(lo ? (a0 & 63u) : ((a0 & 15u) | ((b0 >> 6) << 4))),
               dm.x * float(lo ? (a1 & 63u) : ((a1 & 15u) | ((b1 >> 6) << 4))),
               dm.y * float(lo ? (b0 & 63u) : ((a0 >> 4) | ((c0 >> 6) << 4))),
               dm.y * float(lo ? (b1 & 63u) : ((a1 >> 4) | ((c1 >> 6) << 4))));
    return w;
}
XU xload(uint t, uint u) {
    const uint g = ((u >> 3) * 256u + 64u * ((u >> 1) & 3u) + 16u * (u & 1u)) >> 4;   // 16-group of the low half
    XU x;
    x.a = XQ(t, g);
    x.b = XQ(t, g + 2u);
    x.m = vec4(XM(t, g), XM(t, g + 2u));
    return x;
}
float wdot(WU w, XU x) {
    const int i0 = sdot4(w.a.x, x.a.x) + sdot4(w.a.y, x.a.y) + sdot4(w.a.z, x.a.z) + sdot4(w.a.w, x.a.w);
    const int i1 = sdot4(w.b.x, x.b.x) + sdot4(w.b.y, x.b.y) + sdot4(w.b.z, x.b.z) + sdot4(w.b.w, x.b.w);
    return w.f.x * x.m.x * float(i0) + w.f.y * x.m.z * float(i1) - (w.f.z * x.m.y + w.f.w * x.m.w);
}
#elif defined(TYPE_Q6_K)
#define UNIT 16u
// unit u: runs of 8 elements at kA and kB = kA + 64 (two quarters sharing ql/qh bytes)
uint q6_ka(uint u) { const uint r = u & 15u; return (u >> 4) * 256u + 128u * (r >> 3) + 32u * (r & 1u) + ((r >> 1) & 3u) * 8u; }
WU wload(rowp P, uint64_t Wg, uint u) {
    const uint b = u >> 4, r = u & 15u;
    const uint n = r >> 3, l0 = ((r >> 1) & 3u) * 8u, qp = r & 1u;
    const uint64_t a = P.q + b * 212u;
    const uvec2 ql = PU32x2(a + (64u * n + 32u * qp + l0)).v[0];
    const uvec2 qh = PU32x2(a + (128u + 32u * n + l0)).v[0];
    const uvec4 scw = PU32x4(a + 192u).v[0];
    const float d = unpackHalf2x16(PU32(a + 208u).v[0]).x;
    const uint is = 8u * n + l0 / 16u + 2u * qp, isb = is + 4u;
    const uint wa = is < 4u ? scw.x : (is < 8u ? scw.y : (is < 12u ? scw.z : scw.w));
    const uint wb = isb < 8u ? scw.y : (isb < 12u ? scw.z : scw.w);
    const uint sh = 2u * qp;
    WU w;
    w.a = uvec4(sub_bytes((ql.x & 0x0F0F0F0Fu) | (((qh.x >> sh) & 0x03030303u) << 4), 0x20202020u),
                sub_bytes((ql.y & 0x0F0F0F0Fu) | (((qh.y >> sh) & 0x03030303u) << 4), 0x20202020u),
                sub_bytes(((ql.x >> 4) & 0x0F0F0F0Fu) | (((qh.x >> (sh + 4u)) & 0x03030303u) << 4), 0x20202020u),
                sub_bytes(((ql.y >> 4) & 0x0F0F0F0Fu) | (((qh.y >> (sh + 4u)) & 0x03030303u) << 4), 0x20202020u));
    w.b = uvec4(0u);
    w.f = vec4(d * float(sbyte_of(wa, is & 3u)), d * float(sbyte_of(wb, isb & 3u)), 0.0, 0.0);
    return w;
}
XU xload(uint t, uint u) {
    const uint kA = q6_ka(u), kB = kA + 64u;
    const uvec4 qa = XQ(t, kA >> 4), qb = XQ(t, kB >> 4);
    XU x;
    x.a = uvec4((kA & 8u) != 0u ? qa.zw : qa.xy, (kB & 8u) != 0u ? qb.zw : qb.xy);
    x.b = uvec4(0u);
    x.m = vec4(XM(t, kA >> 4).x, XM(t, kB >> 4).x, 0.0, 0.0);
    return x;
}
float wdot(WU w, XU x) {
    const int iA = sdot4(w.a.x, x.a.x) + sdot4(w.a.y, x.a.y);
    const int iB = sdot4(w.a.z, x.a.z) + sdot4(w.a.w, x.a.w);
    return w.f.x * x.m.x * float(iA) + w.f.y * x.m.y * float(iB);
}
#elif defined(TYPE_Q8_0)
#define UNIT 32u
WU wload(rowp P, uint64_t Wg, uint u) {
    WU w;
    w.a = PU32x4(P.q).v[2u * u];
    w.b = PU32x4(P.q).v[2u * u + 1u];
    w.f = vec4(float(PF16(P.s).v[u]), 0.0, 0.0, 0.0);
    return w;
}
XU xload(uint t, uint u) {
    XU x;
    x.a = XQ(t, 2u * u);
    x.b = XQ(t, 2u * u + 1u);
    x.m = vec4(XM(t, 2u * u).x, 0.0, 0.0, 0.0);
    return x;
}
float wdot(WU w, XU x) {
    const int i = sdot4(w.a.x, x.a.x) + sdot4(w.a.y, x.a.y) + sdot4(w.a.z, x.a.z) + sdot4(w.a.w, x.a.w)
                + sdot4(w.b.x, x.b.x) + sdot4(w.b.y, x.b.y) + sdot4(w.b.z, x.b.z) + sdot4(w.b.w, x.b.w);
    return w.f.x * x.m.x * float(i);
}
#elif defined(TYPE_Q8_0_RAW)
#define UNIT 32u
WU wload(rowp P, uint64_t Wg, uint u) {
    const uint64_t a = P.q + uint64_t(u) * 34ul;
    const uint64_t a4 = a & ~3ul;
    const uint w0 = PU32(a4).v[0];
    const uint w1 = PU32(a4).v[1];
    const uint w2 = PU32(a4).v[2];
    const uint w3 = PU32(a4).v[3];
    const uint w4 = PU32(a4).v[4];
    const uint w5 = PU32(a4).v[5];
    const uint w6 = PU32(a4).v[6];
    const uint w7 = PU32(a4).v[7];
    const uint w8 = PU32(a4).v[8];
    WU w;
    if ((a & 2ul) == 0ul) {
        w.f = vec4(unpackHalf2x16(w0).x, 0.0, 0.0, 0.0);
        w.a = uvec4((w0 >> 16) | (w1 << 16), (w1 >> 16) | (w2 << 16),
                    (w2 >> 16) | (w3 << 16), (w3 >> 16) | (w4 << 16));
        w.b = uvec4((w4 >> 16) | (w5 << 16), (w5 >> 16) | (w6 << 16),
                    (w6 >> 16) | (w7 << 16), (w7 >> 16) | (w8 << 16));
    } else {
        w.f = vec4(unpackHalf2x16(w0).y, 0.0, 0.0, 0.0);
        w.a = uvec4(w1, w2, w3, w4);
        w.b = uvec4(w5, w6, w7, w8);
    }
    return w;
}
XU xload(uint t, uint u) {
    XU x;
    x.a = XQ(t, 2u * u);
    x.b = XQ(t, 2u * u + 1u);
    x.m = vec4(XM(t, 2u * u).x, 0.0, 0.0, 0.0);
    return x;
}
float wdot(WU w, XU x) {
    const int i = sdot4(w.a.x, x.a.x) + sdot4(w.a.y, x.a.y) + sdot4(w.a.z, x.a.z) + sdot4(w.a.w, x.a.w)
                + sdot4(w.b.x, x.b.x) + sdot4(w.b.y, x.b.y) + sdot4(w.b.z, x.b.z) + sdot4(w.b.w, x.b.w);
    return w.f.x * x.m.x * float(i);
}
#elif defined(TYPE_Q5_0)
#define UNIT 32u
uint spread4(uint b) { return (((b & 0xFu) * 0x00204081u) & 0x01010101u) << 4; }
WU wload(rowp P, uint64_t Wg, uint u) {
    const uint qh = PU32(P.h).v[u];
    const uvec4 q = PU32x4(P.q).v[u];
    WU w;
    [[unroll]] for (uint k = 0; k < 4u; ++k) {
        w.a[k] = sub_bytes((q[k] & 0x0F0F0F0Fu) | spread4(qh >> (4u * k)), 0x10101010u);
        w.b[k] = sub_bytes(((q[k] >> 4) & 0x0F0F0F0Fu) | spread4(qh >> (16u + 4u * k)), 0x10101010u);
    }
    w.f = vec4(float(PF16(P.s).v[u]), 0.0, 0.0, 0.0);
    return w;
}
XU xload(uint t, uint u) {
    XU x;
    x.a = XQ(t, 2u * u);
    x.b = XQ(t, 2u * u + 1u);
    x.m = vec4(XM(t, 2u * u).x, 0.0, 0.0, 0.0);
    return x;
}
float wdot(WU w, XU x) {
    const int i = sdot4(w.a.x, x.a.x) + sdot4(w.a.y, x.a.y) + sdot4(w.a.z, x.a.z) + sdot4(w.a.w, x.a.w)
                + sdot4(w.b.x, x.b.x) + sdot4(w.b.y, x.b.y) + sdot4(w.b.z, x.b.z) + sdot4(w.b.w, x.b.w);
    return w.f.x * x.m.x * float(i);
}
#elif defined(TYPE_Q2_0)
#define UNIT 16u
// repacked: (w >> 2k) & 0x03030303 holds elements 4k..4k+3 of the unit (src/model.cpp)
WU wload(rowp P, uint64_t Wg, uint u) {
    const uint q = PU32(P.q).v[u];
    WU w;
    w.a = uvec4(sub_bytes(q & 0x03030303u, 0x01010101u), sub_bytes((q >> 2) & 0x03030303u, 0x01010101u),
                sub_bytes((q >> 4) & 0x03030303u, 0x01010101u), sub_bytes((q >> 6) & 0x03030303u, 0x01010101u));
    w.b = uvec4(0u);
    w.f = vec4(float(PF16(P.s).v[u >> 2]), 0.0, 0.0, 0.0);
    return w;
}
XU xload(uint t, uint u) {
    XU x;
    x.a = XQ(t, u);
    x.b = uvec4(0u);
    x.m = vec4(XM(t, u).x, 0.0, 0.0, 0.0);
    return x;
}
float wdot(WU w, XU x) {
    const int i = sdot4(w.a.x, x.a.x) + sdot4(w.a.y, x.a.y) + sdot4(w.a.z, x.a.z) + sdot4(w.a.w, x.a.w);
    return w.f.x * x.m.x * float(i);
}
#elif defined(TYPE_IQ1_S)
#define UNIT 16u
#ifdef IQ1S_SLM_GRID
shared uint s_iq1s[1024];
#endif
uvec2 iq1s_grid_load(uint64_t Wg, uint idx) {
#ifdef IQ1S_SLM_GRID
    const uint p = (s_iq1s[idx >> 1] >> ((idx & 1u) << 4)) & 0xFFFFu;
#else
    const uint p = uint(PU16(Wg).v[idx]);
#endif
    const uint lo = p & 0xFFu, hi = p >> 8;
    const uint w0 = (lo & 0x03u) | ((lo & 0x0Cu) << 6) | ((lo & 0x30u) << 12) | ((lo & 0xC0u) << 18);
    const uint w1 = (hi & 0x03u) | ((hi & 0x0Cu) << 6) | ((hi & 0x30u) << 12) | ((hi & 0xC0u) << 18);
    return uvec2(sub_bytes(w0, 0x01010101u), sub_bytes(w1, 0x01010101u));
}
WU wload(rowp P, uint64_t Wg, uint u) {
    const uint b = u >> 4, ib = (u & 15u) >> 1, hf = u & 1u;
    const float d = float(PF16(P.s).v[b]);
    const uint qh = uint(PU16(P.h).v[b * 8u + ib]);
    const uint qs = uint(PU16(P.q).v[u]);
    const float dl = d * float(2u * ((qh >> 12) & 7u) + 1u);
    const float delta = (qh & 0x8000u) != 0u ? -0.125 : 0.125;
    const uint l0 = 2u * hf;
    const uvec2 g0 = iq1s_grid_load(Wg, (qs & 0xFFu) | (((qh >> (3u * l0)) & 7u) << 8));
    const uvec2 g1 = iq1s_grid_load(Wg, (qs >> 8) | (((qh >> (3u * l0 + 3u)) & 7u) << 8));
    WU w;
    w.a = uvec4(g0, g1);
    w.b = uvec4(0u);
    w.f = vec4(dl, dl * delta, 0.0, 0.0);
    return w;
}
XU xload(uint t, uint u) {
    XU x;
    x.a = XQ(t, u);
    x.b = uvec4(0u);
    x.m = vec4(XM(t, u), 0.0, 0.0);
    return x;
}
float wdot(WU w, XU x) {
    const int i = sdot4(w.a.x, x.a.x) + sdot4(w.a.y, x.a.y) + sdot4(w.a.z, x.a.z) + sdot4(w.a.w, x.a.w);
    return w.f.x * x.m.x * float(i) + w.f.y * x.m.y;
}
#elif defined(TYPE_NVFP4)
#define UNIT 16u
// UE4M3 (unsigned, 4 exp bias 7, 3 mantissa) * 0.5 to match doubled E2M1 integer values (matches ggml_ue4m3_to_fp32)
float ue4m3_to_f32(uint x) {
    if (x == 0u || x == 0x7Fu) return 0.0;
    const uint e = (x >> 3) & 0xFu;
    const uint m = x & 7u;
    return e == 0u ? float(m) * 0.0009765625 : uintBitsToFloat(((e + 119u) << 23) | (m << 20));
}
// Branchless SWAR: decode 4 E2M1 nibbles (in low nibble of each byte) into 4 packed signed int8s in {-12..12}
uint fp4_nib4(uint q) {
    const uint m = q & 0x07070707u;
    const uint b0 = m & 0x01010101u;
    const uint b1 = (m >> 1) & 0x01010101u;
    const uint b2 = (m >> 2) & 0x01010101u;
    const uint mag = m + (b2 & b0) + ((b2 & b1) << 1) + ((b2 & b1 & b0) << 1);
    const uint s = ((q >> 3) & (b0 | b1 | b2)) & 0x01010101u;
    return (mag ^ (s * 0xFFu)) + s;
}
WU wload(rowp P, uint64_t Wg, uint u) {
    const uint b = u >> 2, s = u & 3u;
    const uint64_t a = P.q + b * 36u;
    const uint d4 = PU32(a).v[0];
    const uint q0 = PU32(a).v[1u + 2u * s];
    const uint q1 = PU32(a).v[2u + 2u * s];
    WU w;
    w.a = uvec4(fp4_nib4(q0), fp4_nib4(q1), fp4_nib4(q0 >> 4), fp4_nib4(q1 >> 4));
    w.b = uvec4(0u);
    w.f = vec4(ue4m3_to_f32((d4 >> (8u * s)) & 0xFFu), 0.0, 0.0, 0.0);
    return w;
}
XU xload(uint t, uint u) {
    XU x;
    x.a = XQ(t, u);
    x.b = uvec4(0u);
    x.m = vec4(XM(t, u).x, 0.0, 0.0, 0.0);
    return x;
}
float wdot(WU w, XU x) {
    const int i = sdot4(w.a.x, x.a.x) + sdot4(w.a.y, x.a.y) + sdot4(w.a.z, x.a.z) + sdot4(w.a.w, x.a.w);
    return w.f.x * x.m.x * float(i);
}
#elif defined(TYPE_BF16)
#define UNIT 16u
WU wload(rowp P, uint64_t Wg, uint u) {
    WU w;
    w.a = PU32x4(P.q).v[2u * u];
    w.b = PU32x4(P.q).v[2u * u + 1u];
    w.f = vec4(0.0);
    return w;
}
XU xload(uint t, uint u) {
    XU x;
    x.a = XQ(t, u);
    x.b = uvec4(0u);
    x.m = vec4(XM(t, u).x, 0.0, 0.0, 0.0);
    return x;
}
float bf16_dot4(uint w01, uint w23, uint xq) {
    const vec4 wf = vec4(uintBitsToFloat(w01 << 16), uintBitsToFloat(w01 & 0xFFFF0000u),
                         uintBitsToFloat(w23 << 16), uintBitsToFloat(w23 & 0xFFFF0000u));
    const vec4 xf = vec4(ivec4(int(xq << 24), int(xq << 16), int(xq << 8), int(xq)) >> 24);
    return dot(wf, xf);
}
float wdot(WU w, XU x) {
    const float s = bf16_dot4(w.a.x, w.a.y, x.a.x) + bf16_dot4(w.a.z, w.a.w, x.a.y)
                  + bf16_dot4(w.b.x, w.b.y, x.a.z) + bf16_dot4(w.b.z, w.b.w, x.a.w);
    return x.m.x * s;
}
#elif defined(TYPE_F16)
#define UNIT 16u
WU wload(rowp P, uint64_t Wg, uint u) {
    WU w;
    w.a = PU32x4(P.q).v[2u * u];
    w.b = PU32x4(P.q).v[2u * u + 1u];
    w.f = vec4(0.0);
    return w;
}
XU xload(uint t, uint u) {
    XU x;
    x.a = XQ(t, u);
    x.b = uvec4(0u);
    x.m = vec4(XM(t, u).x, 0.0, 0.0, 0.0);
    return x;
}
float f16_dot4(uint w01, uint w23, uint xq) {
    const vec4 wf = vec4(unpackHalf2x16(w01), unpackHalf2x16(w23));
    const vec4 xf = vec4(ivec4(int(xq << 24), int(xq << 16), int(xq << 8), int(xq)) >> 24);
    return dot(wf, xf);
}
float wdot(WU w, XU x) {
    const float s = f16_dot4(w.a.x, w.a.y, x.a.x) + f16_dot4(w.a.z, w.a.w, x.a.y)
                  + f16_dot4(w.b.x, w.b.y, x.a.z) + f16_dot4(w.b.z, w.b.w, x.a.w);
    return x.m.x * s;
}
#else
#error "no integer-dot kernel for this type"
#endif

// ---- f16 expansion of a weight unit (XMX path), in chunks of 8 halves packed into a uvec4.
// A unit is WRUNS runs of WRUNLEN chunks; run r starts at row element wpos(u, r). wexp(w, r, c) packs
// run r's chunk c: s * q + m over its 8 quant bytes.
uvec4 pk8(uint w0, uint w1, bool sgn, float s, float m) {
    const vec4 a = sgn ? vec4(ivec4(int(w0 << 24), int(w0 << 16), int(w0 << 8), int(w0)) >> 24) : vec4((uvec4(w0) >> uvec4(0, 8, 16, 24)) & 0xFFu);
    const vec4 b = sgn ? vec4(ivec4(int(w1 << 24), int(w1 << 16), int(w1 << 8), int(w1)) >> 24) : vec4((uvec4(w1) >> uvec4(0, 8, 16, 24)) & 0xFFu);
    const vec4 x = a * s + m, y = b * s + m;
    return uvec4(packHalf2x16(x.xy), packHalf2x16(x.zw), packHalf2x16(y.xy), packHalf2x16(y.zw));
}
#if defined(TYPE_Q4_K)
#define WRUNS 2u
#define WRUNLEN 2u
uint wpos(uint u, uint r) { return (u >> 3) * 256u + 64u * ((u >> 1) & 3u) + 16u * (u & 1u) + 32u * r; }
uvec4 wexp(WU w, uint r, uint c) {
    const uvec4 q = r == 0u ? w.a : w.b;
    return pk8(q[2u * c], q[2u * c + 1u], false, r == 0u ? w.f.x : w.f.y, r == 0u ? -w.f.z : -w.f.w);
}
#elif defined(TYPE_Q6_K)
#define WRUNS 2u
#define WRUNLEN 1u
uint wpos(uint u, uint r) { return q6_ka(u) + 64u * r; }
uvec4 wexp(WU w, uint r, uint c) { return pk8(w.a[2u * r], w.a[2u * r + 1u], true, r == 0u ? w.f.x : w.f.y, 0.0); }
#elif defined(TYPE_Q8_0) || defined(TYPE_Q8_0_RAW) || defined(TYPE_Q5_0)
#define WRUNS 1u
#define WRUNLEN 4u
uint wpos(uint u, uint r) { return 32u * u; }
uvec4 wexp(WU w, uint r, uint c) {
    const uvec4 q = c < 2u ? w.a : w.b;
    return pk8(q[2u * (c & 1u)], q[2u * (c & 1u) + 1u], true, w.f.x, 0.0);
}
#elif defined(TYPE_Q2_0) || defined(TYPE_IQ1_S) || defined(TYPE_NVFP4)
#define WRUNS 1u
#define WRUNLEN 2u
uint wpos(uint u, uint r) { return 16u * u; }
uvec4 wexp(WU w, uint r, uint c) { return pk8(w.a[2u * c], w.a[2u * c + 1u], true, w.f.x, w.f.y); }
#elif defined(TYPE_BF16)
#define WRUNS 1u
#define WRUNLEN 2u
uint wpos(uint u, uint r) { return 16u * u; }
uvec4 wexp(WU w, uint r, uint c) {
    const uvec4 q = c == 0u ? w.a : w.b;
    return uvec4(packHalf2x16(vec2(uintBitsToFloat(q.x << 16), uintBitsToFloat(q.x & 0xFFFF0000u))),
                 packHalf2x16(vec2(uintBitsToFloat(q.y << 16), uintBitsToFloat(q.y & 0xFFFF0000u))),
                 packHalf2x16(vec2(uintBitsToFloat(q.z << 16), uintBitsToFloat(q.z & 0xFFFF0000u))),
                 packHalf2x16(vec2(uintBitsToFloat(q.w << 16), uintBitsToFloat(q.w & 0xFFFF0000u))));
}
#elif defined(TYPE_F16)
#define WRUNS 1u
#define WRUNLEN 2u
uint wpos(uint u, uint r) { return 16u * u; }
uvec4 wexp(WU w, uint r, uint c) { return c == 0u ? w.a : w.b; }
#endif
