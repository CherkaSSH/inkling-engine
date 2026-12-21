//! NoPE multi-query attention. Store the index keys even during the dense prefix,
//! then rank only the visible keys for each query beyond that prefix.
use std::sync::Arc;

use super::{GpuMat, Graph};
use crate::vk::{VkBuffer, VkContext};

const DIM: usize = 3072;
const HEADS: usize = 16;
const D: usize = 256;
const INDEX_D: usize = 128;
const INDEX_HEADS: usize = 4;
const TOP_K: usize = 2048;
const SPLIT: usize = 128;
const ATTN_BATCH: usize = 64;

pub(super) struct Weights {
    pub(super) q: GpuMat,
    pub(super) k: GpuMat,
    pub(super) v: GpuMat,
    pub(super) index_q: GpuMat,
    pub(super) index_k: GpuMat,
    pub(super) index_proj: GpuMat,
    pub(super) q_norm: u64,
    pub(super) q_bias: u64,
    pub(super) k_norm: u64,
    pub(super) k_bias: u64,
}

pub(super) struct Cache {
    kv: VkBuffer,
    index: u64,
}

impl Cache {
    pub(super) fn new(vk: &Arc<VkContext>, ctx: usize, tq4: bool) -> Self {
        // Interleave K and V. TQ4 uses 32 packed words plus two half-head scales per vector.
        let kv_bytes = ctx * 2 * if tq4 { 34 * 4 } else { D * 2 };
        let index_bytes = if ctx > TOP_K { ctx * INDEX_D * 2 } else { 0 };
        let kv = vk.alloc(kv_bytes + index_bytes, "Nano MQA cache", false);
        Self { index: kv.addr + kv_bytes as u64, kv }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CachePush {
    q: u64,
    k: u64,
    v: u64,
    kv: u64,
    pos: u32,
    tq4: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct NormPush {
    x: u64,
    weight: u64,
    bias: u64,
    y: u64,
    dim: u32,
    pos: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ScorePush {
    q: u64,
    k: u64,
    weights: u64,
    scores: u64,
    pos: u32,
    stride: u32,
    n: u32,
    pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SelectPush {
    scores: u64,
    ids: u64,
    tmp: u64,
    pos: u32,
    stride: u32,
    chunks: u32,
    phase: u32,
    shift: u32,
    pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct AttnPush {
    q: u64,
    kv: u64,
    ids: u64,
    part: u64,
    pos: u32,
    splits: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MergePush {
    part: u64,
    out: u64,
    pos: u32,
    splits: u32,
    tq4: u32,
    pad: u32,
}

fn chunks(len: usize) -> usize {
    if len <= 16384 { 1 } else { len.div_ceil(4096) }
}

// A long row also needs its radix prefix, rank and per-chunk histogram and offsets.
fn score_words(len: usize) -> usize {
    let c = chunks(len);
    len + if c == 1 { 0 } else { 2 + c * 259 }
}

pub(super) struct Attention {
    q: VkBuffer,
    ids: u64,
    work: VkBuffer,
    ctx: usize,
    max_t: usize,
    tq4: bool,
}

impl Attention {
    pub(super) fn new(vk: &Arc<VkContext>, ctx: usize, max_t: usize, tq4: bool) -> Self {
        let sparse = ctx > TOP_K;
        let q_words = max_t * HEADS * D;
        let ids_words = if sparse { max_t * TOP_K } else { 0 };
        let q = vk.alloc((q_words + ids_words) * 4, "Nano MQA queries", false);
        // Reuse the same storage for KV projections, indexer and split numerators.
        // Tile scores and partials separately so a long context never costs ctx * max_t.
        let splits = ctx.min(TOP_K).div_ceil(SPLIT);
        let mut words = max_t.min(ATTN_BATCH) * HEADS * splits * (D + 4);
        words = words.max(max_t * 2 * D);
        if sparse {
            let scores = (score_words(ctx) * max_t).min(8 << 20);
            let inputs = max_t * INDEX_HEADS * (INDEX_D + 1);
            words = words.max(inputs + scores.max(max_t * DIM));
        }
        Self {
            ids: q.addr + (q_words * 4) as u64,
            q,
            work: vk.alloc(words * 4, "Nano MQA scratch", false),
            ctx,
            max_t,
            tq4,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward(&self, g: &mut Graph, w: &Weights, cache: &Cache, x: u64, out: u64, pos: usize, n: usize) {
        if n == 0 {
            return;
        }
        assert!(n <= self.max_t && pos + n <= self.ctx);
        self.store_inner(g, w, cache, x, pos, n, true, self.tq4);
        if pos + n > TOP_K {
            let skip = TOP_K.saturating_sub(pos);
            let rows = n - skip;
            let x = x + (skip * DIM * 4) as u64;
            let (iq, weights, norm) = self.index_buffers(rows);
            let p = NormPush { x, weight: w.q_norm, bias: w.q_bias, y: norm, dim: DIM as u32, pos: 0 };
            g.dispatch("nano_attn_norm", &p, [rows as u32, 1, 1]);
            g.project(w.index_q, norm, iq, rows);
            g.project(w.index_proj, x, weights, rows);
            self.select(g, cache, pos, n);
        }
        self.attend(g, cache, out, pos, n);
    }

    /// The MTP prefix needs the same cache entries but never consumes queries.
    pub(super) fn store(&self, g: &mut Graph, w: &Weights, cache: &Cache, x: u64, pos: usize, n: usize) {
        if n == 0 {
            return;
        }
        assert!(n <= self.max_t && pos + n <= self.ctx);
        self.store_inner(g, w, cache, x, pos, n, false, false);
    }

    #[allow(clippy::too_many_arguments)]
    fn store_inner(&self, g: &mut Graph, w: &Weights, cache: &Cache, x: u64, pos: usize, n: usize, with_q: bool, rotate_q: bool) {
        let k = self.work.addr;
        let v = k + (n * D * 4) as u64;
        // Convert `x` once for Q, K, V and (after caching) index_k, which never overwrites packed scratch.
        let (packed, xmx) = if with_q {
            g.prepare_projections(w.q.k, x, n)
        } else {
            g.prepare_projections(w.k.k, x, n)
        };
        if with_q {
            g.project_packed(&[(&[w.q], self.q.addr), (&[w.k], k), (&[w.v], v)], packed, n, xmx);
        } else {
            g.project_packed(&[(&[w.k], k), (&[w.v], v)], packed, n, xmx);
        }
        let p = CachePush { q: self.q.addr, k, v, kv: cache.kv.addr, pos: pos as u32, tq4: self.tq4.into() };
        // TQ4 rotates the queries in place alongside K and V.
        g.dispatch("nano_attn_cache", &p, [if rotate_q { 36 } else { 4 }, n as u32, 1]);
        if self.ctx > TOP_K {
            g.project_packed(&[(&[w.index_k], k)], packed, n, xmx);
            let p = NormPush {
                x: k,
                weight: w.k_norm,
                bias: w.k_bias,
                y: cache.index,
                dim: INDEX_D as u32,
                pos: pos as u32,
            };
            g.dispatch("nano_attn_norm", &p, [n as u32, 1, 1]);
        }
    }

    fn index_buffers(&self, rows: usize) -> (u64, u64, u64) {
        let q = self.work.addr;
        let weights = q + (rows * INDEX_HEADS * INDEX_D * 4) as u64;
        (q, weights, weights + (rows * INDEX_HEADS * 4) as u64)
    }

    fn select(&self, g: &mut Graph, cache: &Cache, pos: usize, n: usize) {
        let skip = TOP_K.saturating_sub(pos);
        let (q, weights, scores) = self.index_buffers(n - skip);
        let available = (self.work.size - (scores - self.work.addr) as usize) / 4;
        let stride = pos + n;
        let tile = available / score_words(stride);
        let chunks = chunks(stride) as u32;
        for start in (skip..n).step_by(tile) {
            let rows = tile.min(n - start);
            let first = start - skip;
            let p = ScorePush {
                q: q + (first * INDEX_HEADS * INDEX_D * 4) as u64,
                k: cache.index,
                weights: weights + (first * INDEX_HEADS * 4) as u64,
                scores,
                pos: (pos + start) as u32,
                stride: stride as u32,
                n: rows as u32,
                pad: 0,
            };
            g.dispatch("nano_attn_score", &p, [p.stride.div_ceil(32), p.n.div_ceil(4), 1]);
            let mut select = |phase, shift, groups| {
                let sel = SelectPush {
                    scores,
                    ids: self.ids + (start * TOP_K * 4) as u64,
                    tmp: scores + (stride * rows * 4) as u64,
                    pos: p.pos,
                    stride: p.stride,
                    chunks,
                    phase,
                    shift,
                    pad: 0,
                };
                g.dispatch("nano_attn_topk", &sel, [groups, p.n, 1]);
            };
            if chunks == 1 {
                select(0, 24, 1);
            } else {
                for shift in [24, 16, 8, 0] {
                    select(1, shift, chunks);
                    select(2, shift, 1);
                }
                select(3, 0, chunks);
            }
        }
    }

    fn attend(&self, g: &mut Graph, cache: &Cache, out: u64, pos: usize, n: usize) {
        let kernel = if self.tq4 { "nano_attn_tq4" } else { "nano_attn_f16" };
        for start in (0..n).step_by(ATTN_BATCH) {
            let rows = ATTN_BATCH.min(n - start);
            let splits = (pos + start + rows).min(TOP_K).div_ceil(SPLIT) as u32;
            let offset = (start * HEADS * D * 4) as u64;
            let p = AttnPush {
                q: self.q.addr + offset,
                kv: cache.kv.addr,
                ids: self.ids + (start * TOP_K * 4) as u64,
                part: self.work.addr,
                pos: (pos + start) as u32,
                splits,
            };
            g.dispatch(kernel, &p, [HEADS as u32, splits, rows as u32]);
            let merge = MergePush { part: p.part, out: out + offset, pos: p.pos, splits, tq4: self.tq4.into(), pad: 0 };
            g.dispatch("nano_attn_merge", &merge, [(HEADS * 2) as u32, rows as u32, 1]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::f32_to_fp16;
    use std::cmp::Reverse;

    fn put(dst: &mut VkBuffer, index: usize, x: f32) {
        dst.as_mut_slice()[4 * index..4 * index + 4].copy_from_slice(&x.to_ne_bytes());
    }

    #[test]
    #[ignore = "requires a Vulkan device with subgroup16"]
    fn nano_sparse_boundary() {
        let vk = VkContext::init(false);
        let mut g = Graph::new(&vk, 6);
        // Straddle the dense cutoff, then exercise cross-workgroup selection with a partial last chunk.
        for (pos, n, tq4) in [(2046usize, 6usize, false), (2046, 6, true), (16384, 5, false)] {
            let ctx = pos + n;
            let mut cache = Cache::new(&vk, ctx, tq4);
            let mut a = Attention::new(&vk, ctx, n, tq4);
            let mut k = vk.alloc(ctx * D * 4, "test K", false);
            let mut v = vk.alloc(ctx * D * 4, "test V", false);
            let out = vk.alloc(n * HEADS * D * 4, "test output", true);
            let index = (cache.index - cache.kv.addr) as usize;
            cache.kv.as_mut_slice()[index..].fill(0);
            k.as_mut_slice().fill(0);
            v.as_mut_slice().fill(0);
            a.q.as_mut_slice().fill(0);
            a.work.as_mut_slice().fill(0);
            // One nonzero per half makes the rotated TQ4 coordinates equal in magnitude,
            // so the same CPU reference applies to both cache formats.
            let key = |p: usize| (p * 37 % 1009) as i32 - 504;
            let k0 = |p: usize| (p % 19) as f32 - 9.0;
            let k1 = |p: usize| (p % 13) as f32 - 6.0;
            let v0 = |p: usize| (p % 29) as f32 - 14.0;
            let v1 = |p: usize| (p % 7) as f32 - 3.0;
            for p in 0..ctx {
                let b = index + 2 * p * INDEX_D;
                cache.kv.as_mut_slice()[b..b + 2].copy_from_slice(&f32_to_fp16(key(p) as f32).to_ne_bytes());
                put(&mut k, p * D + 3, k0(p));
                put(&mut k, p * D + 157, k1(p));
                put(&mut v, p * D + 42, v0(p));
                put(&mut v, p * D + 199, v1(p));
            }
            let skip = TOP_K.saturating_sub(pos);
            let sign = |t: usize| (t % 3) as i32 - 1;
            let (_, weights, _) = a.index_buffers(n - skip);
            for t in skip..n {
                let row = t - skip;
                let w = (weights - a.work.addr) as usize / 4 + row * INDEX_HEADS;
                put(&mut a.work, row * INDEX_HEADS * INDEX_D, 1.0);
                put(&mut a.work, row * INDEX_HEADS * INDEX_D + INDEX_D, -1.0);
                put(&mut a.work, w, sign(t) as f32);
                put(&mut a.work, w + 1, -sign(t) as f32);
            }
            for t in 0..n {
                for h in 0..HEADS {
                    let row = (t * HEADS + h) * D;
                    put(&mut a.q, row + 3, h as f32 - 8.0);
                    put(&mut a.q, row + 157, t as f32 + 1.0);
                }
            }
            let mut p = CachePush { q: a.q.addr, k: k.addr, v: v.addr, kv: cache.kv.addr, pos: 0, tq4: tq4.into() };
            g.dispatch("nano_attn_cache", &p, [4, pos as u32, 1]);
            p.pos = pos as u32;
            p.k += (pos * D * 4) as u64;
            p.v += (pos * D * 4) as u64;
            g.dispatch("nano_attn_cache", &p, [if tq4 { 36 } else { 4 }, n as u32, 1]);
            a.select(&mut g, &cache, pos, n);
            a.attend(&mut g, &cache, out.addr, pos, n);
            g.sync();

            let ids = &a.q.as_u32_slice(n * (HEADS * D + TOP_K))[n * HEADS * D..];
            let got = out.as_f32_slice(n * HEADS * D);
            for t in 0..n {
                let mut keep: Vec<u32> = (0..=(pos + t) as u32).collect();
                if t >= skip {
                    keep.sort_unstable_by_key(|&p| (Reverse(sign(t) * key(p as usize)), p));
                    keep.truncate(TOP_K);
                    keep.sort_unstable();
                    assert_eq!(&ids[t * TOP_K..(t + 1) * TOP_K], keep, "pos={pos} t={t}");
                }
                for h in 0..HEADS {
                    let (mut sum, mut x, mut y) = (0.0, 0.0, 0.0);
                    for &p in &keep {
                        let p = p as usize;
                        let dot = (h as f32 - 8.0) * k0(p) + (t as f32 + 1.0) * k1(p);
                        let e = (f64::from(dot) / 16.0).exp();
                        sum += e;
                        x += e * f64::from(v0(p));
                        y += e * f64::from(v1(p));
                    }
                    for d in 0..D {
                        let want = match d {
                            42 => x / sum,
                            199 => y / sum,
                            _ => 0.0,
                        };
                        let value = got[(t * HEADS + h) * D + d];
                        assert!(
                            (f64::from(value) - want).abs() < 1e-4,
                            "tq4={tq4} t={t} h={h} d={d}: {value} vs {want}"
                        );
                    }
                }
            }
        }
    }
}
