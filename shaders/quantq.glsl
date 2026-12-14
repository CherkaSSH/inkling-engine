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

// Byte offsets inside the packed IQ grid buffer (src/iq_grids.rs) passed via pc.Wg.
#define IQ_OFF_1S    0ul
#define IQ_OFF_2XXS  16384ul
#define IQ_OFF_2XS   18432ul
#define IQ_OFF_2S    22528ul
#define IQ_OFF_3XXS  30720ul
#define IQ_OFF_3S    31744ul
#define IQ_OFF_SIGNS 33792ul

// 2-byte aligned little-endian u32 load for native IQ blocks.
uint rd_u32_a2(uint64_t p) {
    const u16vec2 h = PU16x2(p).v[0];
    return uint(h.x) | (uint(h.y) << 16);
}

// Exact K_SIGNS_IQ2XS[idx] (idx in 0..127): bit 7 = even parity of bits 0..6 (zero memory load).
uint iq_signs(uint idx) {
    return idx | ((uint(bitCount(idx)) & 1u) << 7);
}

// Branchless SWAR: negate each non-zero byte i in [1..127] of g where bit i of s4 is 1 (all IQ2/IQ3 grid bytes >= 1).
uint iq_sign4(uint g, uint s4) {
    const uint sb = ((s4 & 0xFu) * 0x00204081u) & 0x01010101u;
    return (g ^ (sb * 0xFFu)) + sb;
}

// Branchless SWAR: turn 4 signed int8 grid trits in {-1,0,+1} into 8*g + (dneg ? -1 : +1) in {-9,-7,-1,+1,+7,+9}.
uint iq1m_pack4(uint g, bool dneg) {
    const uint neg = (g >> 7) & 0x01010101u;
    const uint pos = (g & 0x01010101u) ^ neg;
    const uint t = (pos << 1) | (0x01010101u ^ pos ^ neg);
    return sub_bytes((t << 3) | (dneg ? 0u : 0x02020202u), 0x09090909u);
}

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
#elif defined(TYPE_Q5_K)
#define UNIT 32u
WU wload(rowp P, uint64_t Wg, uint u) {
    const uint b = u >> 3, c = (u >> 1) & 3u, hf = u & 1u;
    const uint64_t a = P.q + b * 176u;
    const uvec4 h = PU32x4(a).v[0];
    const uvec4 qh = PU32x4(a).v[1u + hf];
    const uvec4 ql = PU32x4(a).v[3u + 2u * c + hf];
    const vec2 dm = unpackHalf2x16(h.x);
    const bool lo = c < 2u;
    const uint sh0 = 16u * (c & 1u), sh1 = sh0 + 8u;
    const uint wA = lo ? h.y : h.w, wB = lo ? h.z : h.y, wC = h.z;
    const uint a0 = (wA >> sh0) & 0xFFu, a1 = (wA >> sh1) & 0xFFu;
    const uint b0 = (wB >> sh0) & 0xFFu, b1 = (wB >> sh1) & 0xFFu;
    const uint c0 = (wC >> sh0) & 0xFFu, c1 = (wC >> sh1) & 0xFFu;
    WU w;
    w.a = (ql & 0x0F0F0F0Fu) | (((qh >> (2u * c)) & 0x01010101u) << 4);
    w.b = ((ql >> 4) & 0x0F0F0F0Fu) | (((qh >> (2u * c + 1u)) & 0x01010101u) << 4);
    w.f = vec4(dm.x * float(lo ? (a0 & 63u) : ((a0 & 15u) | ((b0 >> 6) << 4))),
               dm.x * float(lo ? (a1 & 63u) : ((a1 & 15u) | ((b1 >> 6) << 4))),
               dm.y * float(lo ? (b0 & 63u) : ((a0 >> 4) | ((c0 >> 6) << 4))),
               dm.y * float(lo ? (b1 & 63u) : ((a1 >> 4) | ((c1 >> 6) << 4))));
    return w;
}
XU xload(uint t, uint u) {
    const uint g = ((u >> 3) * 256u + 64u * ((u >> 1) & 3u) + 16u * (u & 1u)) >> 4;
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
#elif defined(TYPE_IQ4_XS) || defined(TYPE_IQ4_NL)
#define UNIT 32u
uint iq4nl_one(uint n) {
    const uint w = (n < 8u) ? ((n < 4u) ? 0xBFAD9881u : 0xF6EADDCFu)
                            : ((n < 12u) ? 0x26190D01u : 0x71594535u);
    return (w >> ((n & 3u) << 3)) & 0xFFu;
}
#if defined(IQ_SLM_LUT)
shared uint s_iq4nl[256];
void wload_init(uint64_t Wg) {
    for (uint i = gl_LocalInvocationID.x; i < 256u; i += gl_WorkGroupSize.x)
        s_iq4nl[i] = iq4nl_one(i & 15u) | (iq4nl_one(i >> 4) << 16);
    barrier();
}
void iq4nl_pair4(uint q, out uint lo, out uint hi) {
    const uint p0 = s_iq4nl[q & 0xFFu];
    const uint p1 = s_iq4nl[(q >> 8) & 0xFFu];
    const uint p2 = s_iq4nl[(q >> 16) & 0xFFu];
    const uint p3 = s_iq4nl[q >> 24];
    const uint t01 = p0 | (p1 << 8);
    const uint t23 = p2 | (p3 << 8);
    lo = (t01 & 0xFFFFu) | (t23 << 16);
    hi = (t01 >> 16) | (t23 & 0xFFFF0000u);
}
#else
void wload_init(uint64_t Wg) {}
uint iq4nl_nib4(uint q) {
    return iq4nl_one(q & 0xFu)
         | (iq4nl_one((q >> 8) & 0xFu) << 8)
         | (iq4nl_one((q >> 16) & 0xFu) << 16)
         | (iq4nl_one((q >> 24) & 0xFu) << 24);
}
#endif
WU wload(rowp P, uint64_t Wg, uint u) {
#ifdef TYPE_IQ4_NL
    // The 18-byte stride alternates alignment. Read exactly the 16 nibble bytes after d.
    const uint64_t a = P.q + u * BQ;
    const float scale = float(PF16(a).v[0]);
    const uvec2 q0 = uvec2(rd_u32_a2(a + 2u), rd_u32_a2(a + 6u));
    const uvec2 q1 = uvec2(rd_u32_a2(a + 10u), rd_u32_a2(a + 14u));
#else
    const uint b = u >> 3, ib = u & 7u;
    const uint64_t a = P.q + b * 136u;
    const uvec2 hdr = PU32x2(a).v[0];
    const float d = unpackHalf2x16(hdr.x).x;
    const uint sh = hdr.x >> 16;
    const uint sl = hdr.y;
    const uint ls = ((sl >> (4u * ib)) & 0xFu) | (((sh >> (2u * ib)) & 3u) << 4);
    const uint64_t qp = a + 8u + 16u * ib;
    const uvec2 q0 = PU32x2(qp).v[0];
    const uvec2 q1 = PU32x2(qp).v[1];
    const float scale = d * float(int(ls) - 32);
#endif
    WU w;
#if defined(IQ_SLM_LUT)
    iq4nl_pair4(q0.x, w.a.x, w.b.x);
    iq4nl_pair4(q0.y, w.a.y, w.b.y);
    iq4nl_pair4(q1.x, w.a.z, w.b.z);
    iq4nl_pair4(q1.y, w.a.w, w.b.w);
#else
    w.a = uvec4(iq4nl_nib4(q0.x), iq4nl_nib4(q0.y), iq4nl_nib4(q1.x), iq4nl_nib4(q1.y));
    w.b = uvec4(iq4nl_nib4(q0.x >> 4), iq4nl_nib4(q0.y >> 4), iq4nl_nib4(q1.x >> 4), iq4nl_nib4(q1.y >> 4));
#endif
    w.f = vec4(scale, 0.0, 0.0, 0.0);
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
#elif defined(TYPE_Q2_K)
#define UNIT 32u
// unit u: 32 contiguous elements [32*u .. 32*u + 32) in 256-elem native 84 B block b = u >> 3.
// sub = u & 7: half = sub >> 2 (qs[0..32] or qs[32..64]), shift = 2*(sub & 3) in {0, 2, 4, 6}.
// Sub-blocks 2*sub (elems 0..16) and 2*sub+1 (elems 16..32) use scales[2*sub..2*sub+2] (lo=scale, hi=min).
WU wload(rowp P, uint64_t Wg, uint u) {
    const uint b = u >> 3, sub = u & 7u, hf = sub >> 2, sh = 2u * (sub & 3u);
    const uint64_t a = P.q + uint64_t(b) * 84ul;
    const uint sw = PU32(a).v[sub >> 1];
    const uint sh_sc = 16u * (sub & 1u);
    const uint s0 = (sw >> sh_sc) & 0xFFu;
    const uint s1 = (sw >> (sh_sc + 8u)) & 0xFFu;
    const vec2 dm = unpackHalf2x16(PU32(a + 80ul).v[0]);
    const uint64_t qb = a + 16ul + uint64_t(hf) * 32ul;
    const uvec4 q0 = uvec4(PU32(qb).v[0], PU32(qb).v[1], PU32(qb).v[2], PU32(qb).v[3]);
    const uvec4 q1 = uvec4(PU32(qb).v[4], PU32(qb).v[5], PU32(qb).v[6], PU32(qb).v[7]);
    WU w;
    w.a = (q0 >> sh) & 0x03030303u;
    w.b = (q1 >> sh) & 0x03030303u;
    w.f = vec4(dm.x * float(s0 & 15u), dm.x * float(s1 & 15u),
               dm.y * float(s0 >> 4),  dm.y * float(s1 >> 4));
    return w;
}
XU xload(uint t, uint u) {
    XU x;
    x.a = XQ(t, 2u * u);
    x.b = XQ(t, 2u * u + 1u);
    x.m = vec4(XM(t, 2u * u), XM(t, 2u * u + 1u));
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
WU wload(rowp P, uint64_t Wg, uint u) {
    const uint b = u >> 4, ib = (u & 15u) >> 1;
    const uint q = PU32(P.q).v[u];
    const float d = float(PF16(P.s).v[b]);
    const uint hb = (PU32(P.h).v[b] >> (4u * ib)) & 15u;
    const float dl = d * float(2u * (hb & 7u) + 1u);
    const float delta = (hb & 8u) != 0u ? -0.125 : 0.125;
    WU w;
    w.a = uvec4(sub_bytes(q & 0x03030303u, 0x01010101u), sub_bytes((q >> 2) & 0x03030303u, 0x01010101u),
                sub_bytes((q >> 4) & 0x03030303u, 0x01010101u), sub_bytes((q >> 6) & 0x03030303u, 0x01010101u));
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
#elif defined(TYPE_IQ1_M)
#define UNIT 16u
WU wload(rowp P, uint64_t Wg, uint u) {
    const uint b = u >> 4, su = u & 15u, ib = su >> 1, hf = su & 1u;
    const uint64_t a = P.q + b * 56u;
    const uvec2 scu = PU32x2(a + 48u).v[0];
    const uint sc0 = scu.x & 0xFFFFu, sc1 = scu.x >> 16, sc2 = scu.y & 0xFFFFu, sc3 = scu.y >> 16;
    const uint d_bits = (sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) | ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u);
    const float d = unpackHalf2x16(d_bits).x;
    const uint sc_word = uint(PU16(a + 48u).v[ib >> 1]);
    const float dl = d * float(2u * ((sc_word >> (6u * (ib & 1u) + 3u * hf)) & 7u) + 1u) * 0.125;
    const uint q2 = uint(PU16(a).v[su]);
    const uint h = uint(PU8(a + 32u).v[su]);
    const uint idx0 = (q2 & 0xFFu) | ((h << 8) & 0x700u);
    const uint idx1 = (q2 >> 8)    | ((h << 4) & 0x700u);
    const uvec2 g0 = PU32x2(Wg + IQ_OFF_1S).v[idx0];
    const uvec2 g1 = PU32x2(Wg + IQ_OFF_1S).v[idx1];
    const bool dneg0 = (h & 0x08u) != 0u;
    const bool dneg1 = (h & 0x80u) != 0u;
    WU w;
    w.a = uvec4(iq1m_pack4(g0.x, dneg0), iq1m_pack4(g0.y, dneg0), iq1m_pack4(g1.x, dneg1), iq1m_pack4(g1.y, dneg1));
    w.b = uvec4(0u);
    w.f = vec4(dl, 0.0, 0.0, 0.0);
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
#elif defined(TYPE_IQ2_XXS)
#define UNIT 32u
#if defined(IQ_SLM_LUT)
shared uvec2 s_iq_grid[256];
void wload_init(uint64_t Wg) {
    for (uint i = gl_LocalInvocationID.x; i < 256u; i += gl_WorkGroupSize.x)
        s_iq_grid[i] = PU32x2(Wg + IQ_OFF_2XXS).v[i];
    barrier();
}
#define IQ2XXS_G(idx) s_iq_grid[idx]
#else
void wload_init(uint64_t Wg) {}
#define IQ2XXS_G(idx) PU32x2(Wg + IQ_OFF_2XXS).v[idx]
#endif
WU wload(rowp P, uint64_t Wg, uint u) {
    const uint b = u >> 3, ib32 = u & 7u;
    const uint64_t a = P.q + b * 66u;
    const float d = float(PF16(a).v[0]);
    const uint64_t gp = a + 2u + ib32 * 8u;
    const uint aux0 = rd_u32_a2(gp);
    const uint aux1 = rd_u32_a2(gp + 4u);
    const float db = d * (0.5 + float(aux1 >> 28)) * 0.25;
    const uvec2 g0 = IQ2XXS_G(aux0 & 0xFFu);
    const uvec2 g1 = IQ2XXS_G((aux0 >> 8) & 0xFFu);
    const uvec2 g2 = IQ2XXS_G((aux0 >> 16) & 0xFFu);
    const uvec2 g3 = IQ2XXS_G(aux0 >> 24);
    const uint s0 = iq_signs(aux1 & 127u);
    const uint s1 = iq_signs((aux1 >> 7) & 127u);
    const uint s2 = iq_signs((aux1 >> 14) & 127u);
    const uint s3 = iq_signs((aux1 >> 21) & 127u);
    WU w;
    w.a = uvec4(iq_sign4(g0.x, s0), iq_sign4(g0.y, s0 >> 4), iq_sign4(g1.x, s1), iq_sign4(g1.y, s1 >> 4));
    w.b = uvec4(iq_sign4(g2.x, s2), iq_sign4(g2.y, s2 >> 4), iq_sign4(g3.x, s3), iq_sign4(g3.y, s3 >> 4));
    w.f = vec4(db, 0.0, 0.0, 0.0);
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
#elif defined(TYPE_IQ2_XS)
#define UNIT 16u
#if defined(IQ_SLM_LUT)
shared uvec2 s_iq_grid[512];
void wload_init(uint64_t Wg) {
    for (uint i = gl_LocalInvocationID.x; i < 512u; i += gl_WorkGroupSize.x)
        s_iq_grid[i] = PU32x2(Wg + IQ_OFF_2XS).v[i];
    barrier();
}
#define IQ2XS_G(idx) s_iq_grid[idx]
#else
void wload_init(uint64_t Wg) {}
#define IQ2XS_G(idx) PU32x2(Wg + IQ_OFF_2XS).v[idx]
#endif
WU wload(rowp P, uint64_t Wg, uint u) {
    const uint b = u >> 4, su = u & 15u, ib32 = su >> 1, hf = su & 1u;
    const uint64_t a = P.q + b * 74u;
    const float d = float(PF16(a).v[0]);
    const uint scb = uint(PU8(a + 66u).v[ib32]);
    const float db = d * (0.5 + float(hf == 0u ? (scb & 0xFu) : (scb >> 4))) * 0.25;
    const uint q01 = rd_u32_a2(a + 2u + 4u * su);
    const uint q0 = q01 & 0xFFFFu, q1 = q01 >> 16;
    const uvec2 g0 = IQ2XS_G(q0 & 511u);
    const uvec2 g1 = IQ2XS_G(q1 & 511u);
    const uint s0 = iq_signs(q0 >> 9);
    const uint s1 = iq_signs(q1 >> 9);
    WU w;
    w.a = uvec4(iq_sign4(g0.x, s0), iq_sign4(g0.y, s0 >> 4), iq_sign4(g1.x, s1), iq_sign4(g1.y, s1 >> 4));
    w.b = uvec4(0u);
    w.f = vec4(db, 0.0, 0.0, 0.0);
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
#elif defined(TYPE_IQ2_S)
#define UNIT 16u
#if defined(IQ_SLM_LUT) && IQ_SLM_LUT >= 8192
shared uvec2 s_iq_grid[1024];
void wload_init(uint64_t Wg) {
    for (uint i = gl_LocalInvocationID.x; i < 1024u; i += gl_WorkGroupSize.x)
        s_iq_grid[i] = PU32x2(Wg + IQ_OFF_2S).v[i];
    barrier();
}
#define IQ2S_G(idx) s_iq_grid[idx]
#else
void wload_init(uint64_t Wg) {}
#define IQ2S_G(idx) PU32x2(Wg + IQ_OFF_2S).v[idx]
#endif
WU wload(rowp P, uint64_t Wg, uint u) {
    const uint b = u >> 4, su = u & 15u, ib32 = su >> 1, hf = su & 1u;
    const uint64_t a = P.q + b * 82u;
    const float d = float(PF16(a).v[0]);
    const uint scb = uint(PU8(a + 74u).v[ib32]);
    const float db = d * (0.5 + float(hf == 0u ? (scb & 0xFu) : (scb >> 4))) * 0.25;
    const uint q2 = uint(PU16(a + 2u).v[su]);
    const uint sg2 = uint(PU16(a + 34u).v[su]);
    const uint h = uint(PU8(a + 66u).v[ib32]);
    const uint idx0 = (q2 & 0xFFu) | ((h << (8u - 4u * hf)) & 0x300u);
    const uint idx1 = (q2 >> 8)    | ((h << (6u - 4u * hf)) & 0x300u);
    const uvec2 g0 = IQ2S_G(idx0);
    const uvec2 g1 = IQ2S_G(idx1);
    const uint s0 = sg2 & 0xFFu, s1 = sg2 >> 8;
    WU w;
    w.a = uvec4(iq_sign4(g0.x, s0), iq_sign4(g0.y, s0 >> 4), iq_sign4(g1.x, s1), iq_sign4(g1.y, s1 >> 4));
    w.b = uvec4(0u);
    w.f = vec4(db, 0.0, 0.0, 0.0);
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
#elif defined(TYPE_IQ3_XXS)
#define UNIT 32u
#if defined(IQ_SLM_LUT)
shared uint s_iq_grid[256];
void wload_init(uint64_t Wg) {
    for (uint i = gl_LocalInvocationID.x; i < 256u; i += gl_WorkGroupSize.x)
        s_iq_grid[i] = PU32(Wg + IQ_OFF_3XXS).v[i];
    barrier();
}
#define IQ3XXS_G(idx) s_iq_grid[idx]
#else
void wload_init(uint64_t Wg) {}
#define IQ3XXS_G(idx) PU32(Wg + IQ_OFF_3XXS).v[idx]
#endif
WU wload(rowp P, uint64_t Wg, uint u) {
    const uint b = u >> 3, ib32 = u & 7u;
    const uint64_t a = P.q + b * 98u;
    const float d = float(PF16(a).v[0]);
    const uint aux = rd_u32_a2(a + 66u + 4u * ib32);
    const float db = d * (0.5 + float(aux >> 28)) * 0.5;
    const uint q0 = rd_u32_a2(a + 2u + 8u * ib32);
    const uint q1 = rd_u32_a2(a + 6u + 8u * ib32);
    const uint s0 = iq_signs(aux & 127u);
    const uint s1 = iq_signs((aux >> 7) & 127u);
    const uint s2 = iq_signs((aux >> 14) & 127u);
    const uint s3 = iq_signs((aux >> 21) & 127u);
    WU w;
    w.a = uvec4(iq_sign4(IQ3XXS_G(q0 & 0xFFu), s0),
                iq_sign4(IQ3XXS_G((q0 >> 8) & 0xFFu), s0 >> 4),
                iq_sign4(IQ3XXS_G((q0 >> 16) & 0xFFu), s1),
                iq_sign4(IQ3XXS_G(q0 >> 24), s1 >> 4));
    w.b = uvec4(iq_sign4(IQ3XXS_G(q1 & 0xFFu), s2),
                iq_sign4(IQ3XXS_G((q1 >> 8) & 0xFFu), s2 >> 4),
                iq_sign4(IQ3XXS_G((q1 >> 16) & 0xFFu), s3),
                iq_sign4(IQ3XXS_G(q1 >> 24), s3 >> 4));
    w.f = vec4(db, 0.0, 0.0, 0.0);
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
#elif defined(TYPE_IQ3_S)
#define UNIT 32u
#if defined(IQ_SLM_LUT)
shared uint s_iq_grid[512];
void wload_init(uint64_t Wg) {
    for (uint i = gl_LocalInvocationID.x; i < 512u; i += gl_WorkGroupSize.x)
        s_iq_grid[i] = PU32(Wg + IQ_OFF_3S).v[i];
    barrier();
}
#define IQ3S_G(idx) s_iq_grid[idx]
#else
void wload_init(uint64_t Wg) {}
#define IQ3S_G(idx) PU32(Wg + IQ_OFF_3S).v[idx]
#endif
WU wload(rowp P, uint64_t Wg, uint u) {
    const uint b = u >> 3, ib32 = u & 7u;
    const uint64_t a = P.q + b * 110u;
    const float d = float(PF16(a).v[0]);
    const uint scb = uint(PU8(a + 106u).v[ib32 >> 1]);
    const uint scn = (ib32 & 1u) == 0u ? (scb & 0xFu) : (scb >> 4);
    const float db = d * float(1u + 2u * scn);
    const uint h = uint(PU8(a + 66u).v[ib32]);
    const uint q0 = rd_u32_a2(a + 2u + 8u * ib32);
    const uint q1 = rd_u32_a2(a + 6u + 8u * ib32);
    const uint sg = rd_u32_a2(a + 74u + 4u * ib32);
    WU w;
    w.a = uvec4(iq_sign4(IQ3S_G((q0 & 0xFFu) | ((h & 1u) << 8)), sg),
                iq_sign4(IQ3S_G(((q0 >> 8) & 0xFFu) | (((h >> 1) & 1u) << 8)), sg >> 4),
                iq_sign4(IQ3S_G(((q0 >> 16) & 0xFFu) | (((h >> 2) & 1u) << 8)), sg >> 8),
                iq_sign4(IQ3S_G((q0 >> 24) | (((h >> 3) & 1u) << 8)), sg >> 12));
    w.b = uvec4(iq_sign4(IQ3S_G((q1 & 0xFFu) | (((h >> 4) & 1u) << 8)), sg >> 16),
                iq_sign4(IQ3S_G(((q1 >> 8) & 0xFFu) | (((h >> 5) & 1u) << 8)), sg >> 20),
                iq_sign4(IQ3S_G(((q1 >> 16) & 0xFFu) | (((h >> 6) & 1u) << 8)), sg >> 24),
                iq_sign4(IQ3S_G((q1 >> 24) | (((h >> 7) & 1u) << 8)), sg >> 28));
    w.f = vec4(db, 0.0, 0.0, 0.0);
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
#if !defined(TYPE_IQ4_XS) && !defined(TYPE_IQ4_NL) && !defined(TYPE_IQ2_XXS) && !defined(TYPE_IQ2_XS) && !defined(TYPE_IQ2_S) && !defined(TYPE_IQ3_XXS) && !defined(TYPE_IQ3_S)
void wload_init(uint64_t Wg) {}
#endif

// An odd number of IQ4_NL blocks leaves half a 64-element XMX tile. Pad in SLM,
// not in the GGUF rows or the activation stride.
WU wload_xmx(rowp P, uint64_t Wg, uint u, uint blk_row) {
#ifdef TYPE_IQ4_NL
    if (u >= blk_row) return WU(uvec4(0u), uvec4(0u), vec4(0.0));
#endif
    return wload(P, Wg, u);
}
uvec4 xload_xmx(uint64_t X, uint row8, uint k8, uint K) {
#ifdef TYPE_IQ4_NL
    if (k8 >= (K >> 3)) return uvec4(0u);
#endif
    return PU32x4(X).v[row8 + k8];
}

// ---- f16 expansion of a weight unit (XMX path), in chunks of 8 halves packed into a uvec4.
// A unit is WRUNS runs of WRUNLEN chunks; run r starts at row element wpos(u, r). wexp(w, r, c) packs
// run r's chunk c: s * q + m over its 8 quant bytes.
uvec4 pk8(uint w0, uint w1, bool sgn, float s, float m) {
    const vec4 a = sgn ? vec4(ivec4(int(w0 << 24), int(w0 << 16), int(w0 << 8), int(w0)) >> 24) : vec4((uvec4(w0) >> uvec4(0, 8, 16, 24)) & 0xFFu);
    const vec4 b = sgn ? vec4(ivec4(int(w1 << 24), int(w1 << 16), int(w1 << 8), int(w1)) >> 24) : vec4((uvec4(w1) >> uvec4(0, 8, 16, 24)) & 0xFFu);
    const vec4 x = a * s + m, y = b * s + m;
    return uvec4(packHalf2x16(x.xy), packHalf2x16(x.zw), packHalf2x16(y.xy), packHalf2x16(y.zw));
}
#if defined(TYPE_Q4_K) || defined(TYPE_Q5_K)
#define WRUNS 2u
#define WRUNLEN 2u
uint wpos(uint u, uint r) { return (u >> 3) * 256u + 64u * ((u >> 1) & 3u) + 16u * (u & 1u) + 32u * r; }
uvec4 wexp(WU w, uint r, uint c) {
    const uvec4 q = r == 0u ? w.a : w.b;
    return pk8(q[2u * c], q[2u * c + 1u], false, r == 0u ? w.f.x : w.f.y, r == 0u ? -w.f.z : -w.f.w);
}
#elif defined(TYPE_Q2_K)
#define WRUNS 2u
#define WRUNLEN 2u
uint wpos(uint u, uint r) { return 32u * u + 16u * r; }
uvec4 wexp(WU w, uint r, uint c) {
    const uvec4 q = r == 0u ? w.a : w.b;
    return pk8(q[2u * c], q[2u * c + 1u], false, r == 0u ? w.f.x : w.f.y, r == 0u ? -w.f.z : -w.f.w);
}
#elif defined(TYPE_Q6_K)
#define WRUNS 2u
#define WRUNLEN 1u
uint wpos(uint u, uint r) { return q6_ka(u) + 64u * r; }
uvec4 wexp(WU w, uint r, uint c) { return pk8(w.a[2u * r], w.a[2u * r + 1u], true, r == 0u ? w.f.x : w.f.y, 0.0); }
#elif defined(TYPE_Q8_0) || defined(TYPE_Q8_0_RAW) || defined(TYPE_Q5_0) || defined(TYPE_IQ4_XS) || defined(TYPE_IQ4_NL) || defined(TYPE_IQ2_XXS) || defined(TYPE_IQ3_XXS) || defined(TYPE_IQ3_S)
#define WRUNS 1u
#define WRUNLEN 4u
uint wpos(uint u, uint r) { return 32u * u; }
uvec4 wexp(WU w, uint r, uint c) {
    const uvec4 q = c < 2u ? w.a : w.b;
    return pk8(q[2u * (c & 1u)], q[2u * (c & 1u) + 1u], true, w.f.x, 0.0);
}
#elif defined(TYPE_Q2_0) || defined(TYPE_IQ1_S) || defined(TYPE_IQ1_M) || defined(TYPE_IQ2_XS) || defined(TYPE_IQ2_S) || defined(TYPE_NVFP4)
#define WRUNS 1u
#define WRUNLEN 2u
uint wpos(uint u, uint r) { return 16u * u; }
uvec4 wexp(WU w, uint r, uint c) { return pk8(w.a[2u * c], w.a[2u * c + 1u], true, w.f.x, w.f.y); }
#elif defined(TYPE_BF16)
#define WRUNS 1u
#define WRUNLEN 2u
uint wpos(uint u, uint r) { return 16u * u; }
uvec4 wexp(WU w, uint r, uint c) {
    const uvec4 v = c == 0u ? w.a : w.b;
    const vec4 lo = vec4(uintBitsToFloat(v.x << 16), uintBitsToFloat(v.x & 0xFFFF0000u),
                         uintBitsToFloat(v.y << 16), uintBitsToFloat(v.y & 0xFFFF0000u));
    const vec4 hi = vec4(uintBitsToFloat(v.z << 16), uintBitsToFloat(v.z & 0xFFFF0000u),
                         uintBitsToFloat(v.w << 16), uintBitsToFloat(v.w & 0xFFFF0000u));
    return uvec4(packHalf2x16(lo.xy), packHalf2x16(lo.zw), packHalf2x16(hi.xy), packHalf2x16(hi.zw));
}
#elif defined(TYPE_F16)
#define WRUNS 1u
#define WRUNLEN 2u
uint wpos(uint u, uint r) { return 16u * u; }
uvec4 wexp(WU w, uint r, uint c) { return c == 0u ? w.a : w.b; }
#endif
