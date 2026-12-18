//! Nano's routed FFN, from latent vectors and router logits to the unnormalized latent sum.
use std::sync::Arc;

use crate::engine::{RoutePush, blob, tname};
use crate::model::GpuMat;
use crate::vk::{VkBuffer, VkContext};

use super::Graph;

const EXPERTS: usize = 512;
const USED: usize = 10;
const LATENT: usize = 768;
const HIDDEN: usize = 4096;
const BATCH: usize = 512;
const TILE: usize = 64; // entries per work item in moe_route.comp

#[repr(C)]
#[derive(Clone, Copy)]
struct Projection {
    planes: [u64; 3],
    grids: u64,
    strides: [u64; 3],
    scale: u64,
    x: u64,
    y: u64,
    slots: u64,
    ids: u64,
    cnt: u64,
    off: u64,
    list: u64,
    tiles: u64,
    ind: u64,
    blk_row: u32,
    pad: u32,
}

/// The q4x_moe_sum operation reads A, B, C, N0, N1 and GUARD only.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Sum {
    outputs: u64,
    weights: u64,
    result: u64,
    d: u64,
    width: u32,
    used: u32,
    unused: [u64; 4],
    guard: u64,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Routing {
    Deferred,
    Ready,
    Loading,
}

pub(super) struct Experts {
    batch: usize,
    ids: VkBuffer,
    scratch: VkBuffer,
}

impl Experts {
    pub(super) fn new(vk: &Arc<VkContext>, max_t: usize) -> Self {
        let batch = max_t.min(BATCH);
        let entries = batch * USED;
        let work = entries * (blob(HIDDEN as u32) as usize + LATENT * 4);
        // Weights, grouped entries, counts, offsets, tile descriptors and two dispatch records.
        let routing = (2 * entries + 3 * EXPERTS + entries / TILE + 6) * 4;
        Self {
            batch,
            ids: vk.alloc(entries * 4, "nano expert ids", true),
            scratch: vk.alloc(work + routing, "nano expert scratch", false),
        }
    }

    fn weights(&self, n: usize) -> u64 {
        self.scratch.addr + (n * USED * (blob(HIDDEN as u32) as usize + LATENT * 4)) as u64
    }

    fn route(&self, g: &mut Graph, logits: u64, bias: u64, n: usize) {
        g.dispatch("nano_moe_topk", &[logits, bias, self.ids.addr, self.weights(n)], [n as u32, 1, 1]);
    }

    /// Only the first tile can overlap the mixer. Later tiles reuse its routing scratch.
    pub(super) fn prefetch(&self, g: &mut Graph, logits: u64, bias: u64, n: usize, slots: u64) -> Routing {
        let nt = n.min(self.batch);
        self.route(g, logits, bias, nt);
        if g.route_slots(slots, &self.ids, nt) { Routing::Loading } else { Routing::Ready }
    }

    /// Nonzero `slots` points to one [up.q,s,h, down.q,s,h] address record per expert.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward(
        &self,
        g: &mut Graph,
        up: GpuMat,
        down: GpuMat,
        logits: u64,
        bias: u64,
        latent: u64,
        out: u64,
        n: usize,
        slots: u64,
        routing: Routing,
    ) {
        let up_name = format!("nano_moe_up_{}", tname(up.ty));
        let down_name = format!("nano_moe_down_{}", tname(down.ty));
        for start in (0..n).step_by(self.batch) {
            let nt = self.batch.min(n - start);
            let entries = nt * USED;
            let act = self.scratch.addr;
            let outputs = act + (entries * blob(HIDDEN as u32) as usize) as u64;
            let weights = self.weights(nt);
            let list = weights + (entries * 4) as u64;
            let cnt = list + (entries * 4) as u64;
            let off = cnt + (EXPERTS * 4) as u64;
            let tiles = off + (EXPERTS * 4) as u64;
            let ids = self.ids.addr;
            let logits = logits + (start * EXPERTS * 4) as u64;
            let latent = latent + (start * LATENT * 4) as u64;
            let result = out + (start * LATENT * 4) as u64;
            let tile = if start == 0 { routing } else { Routing::Deferred };
            if tile == Routing::Deferred {
                self.route(g, logits, bias, nt);
            }
            let x = g.quant(latent, LATENT, nt);

            // Skip the histogram for decode and short verification batches. Larger batches
            // need at most one partial tile per expert in addition to the full tiles.
            let (ind, groups) = if nt <= 8 {
                (0, entries)
            } else {
                let bound = entries.min(EXPERTS + entries / TILE);
                let ind = tiles + (bound * 4) as u64;
                let route = RoutePush {
                    ids,
                    cnt,
                    off,
                    list,
                    tiles,
                    ind,
                    n_entries: entries as u32,
                    n_expert: EXPERTS as u32,
                    n_gu_blk: (HIDDEN / 32) as u32,
                    n_dn_blk: (LATENT / 8) as u32,
                };
                g.dispatch("nano_route_counts", &route, [1, 1, 1]);
                g.dispatch("nano_route_list", &route, [(EXPERTS / 16) as u32, 1, 1]);
                (ind, bound)
            };
            match tile {
                Routing::Loading => g.sync_loading(),
                Routing::Deferred if slots != 0 => {
                    if g.route_slots(slots, &self.ids, nt) {
                        g.cache.as_mut().unwrap().finish_load();
                    }
                }
                Routing::Deferred | Routing::Ready => {}
            }
            let grids = g.grids;
            let projection = |w: GpuMat, x, y| Projection {
                planes: [w.q, w.s, w.h],
                grids,
                strides: [w.es_q, w.es_s, w.es_h],
                scale: w.exp_scale,
                x,
                y,
                slots,
                ids,
                cnt,
                off,
                list,
                tiles,
                ind,
                blk_row: w.blk_row,
                pad: 0,
            };
            g.dispatch(&up_name, &projection(up, x, act), [(HIDDEN / 32) as u32, groups as u32, 1]);
            g.dispatch(&down_name, &projection(down, act, outputs), [(LATENT / 8) as u32, groups as u32, 1]);
            let sum = Sum { outputs, weights, result, width: LATENT as u32, used: USED as u32, ..Default::default() };
            g.dispatch("q4x_moe_sum", &sum, [(LATENT / 256) as u32, nt as u32, 1]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::T_IQ1_S;
    use crate::iq1s_grid::K_IQ1S_GRID;
    use crate::util::f32_to_fp16;

    const ACTIVE: usize = 12;

    // Alternate two row patterns every 32 rows. Both inputs to the DP4A kernels
    // are constant within a 32-block, so quantizing them introduces no rounding error.
    fn iq1_matrix(vk: &Arc<VkContext>, k: usize, m: usize, d: f32) -> (VkBuffer, GpuMat, Vec<[Vec<f32>; 2]>) {
        let row_bytes = k / 256 * 50;
        let mut buf = vk.alloc(ACTIVE * m * row_bytes, "test IQ1_S experts", true);
        let mut sums = Vec::new();
        for e in 0..ACTIVE {
            sums.push(std::array::from_fn(|pattern| {
                let mut row = vec![0u8; row_bytes];
                let mut coeff = Vec::with_capacity(k / 32);
                for (b, block) in row.chunks_exact_mut(50).enumerate() {
                    block[..2].copy_from_slice(&f32_to_fp16(d).to_le_bytes());
                    for group in 0..8 {
                        let seed = (2 * e + pattern) * 131 + b * 8 + group;
                        let flags = (5 * seed % 16) as u16;
                        let mut high = flags << 12;
                        let mut sum = if flags & 8 == 0 { 4 } else { -4 }; // 32 * delta
                        for j in 0..4 {
                            let idx = (seed * 701 + j * 911) % 2048;
                            block[2 + 4 * group + j] = idx as u8;
                            high |= ((idx >> 8) as u16) << (3 * j);
                            for v in K_IQ1S_GRID[idx].to_le_bytes() {
                                sum += i32::from(v as i8);
                            }
                        }
                        block[34 + 2 * group..36 + 2 * group].copy_from_slice(&high.to_le_bytes());
                        coeff.push(sum as f32 * f32::from(2 * (flags & 7) + 1) * d);
                    }
                }
                for r in (pattern * 32..m).step_by(64) {
                    let pos = (e * m + r) * row_bytes;
                    for dst in buf.as_mut_slice()[pos..pos + 32 * row_bytes].chunks_exact_mut(row_bytes) {
                        dst.copy_from_slice(&row);
                    }
                }
                coeff
            }));
        }
        let mat = GpuMat {
            ty: T_IQ1_S,
            q: buf.addr,
            k: k as u32,
            m: m as u32,
            blk_row: (k / 256) as u32,
            es_q: (row_bytes * m) as u64,
            raw_layout: true,
            ..Default::default()
        };
        (buf, mat, sums)
    }

    #[test]
    #[ignore = "requires Vulkan with subgroup size 16"]
    fn nano_experts_iq1() {
        const N: usize = 9;
        let vk = VkContext::init(false);
        let mut g = Graph::new(&vk, N);
        let experts = Experts::new(&vk, N);
        let (_up, up, u) = iq1_matrix(&vk, LATENT, HIDDEN, 1.0 / 32.0);
        let (_down, down, d) = iq1_matrix(&vk, HIDDEN, LATENT, 1.0 / 8192.0);
        let upload = |vals: &[f32]| {
            let mut buf = vk.alloc(std::mem::size_of_val(vals), "test input", true);
            for (dst, x) in buf.as_mut_slice().chunks_exact_mut(4).zip(vals) {
                dst.copy_from_slice(&x.to_ne_bytes());
            }
            buf
        };
        let mut logits = vec![-20.0; N * EXPERTS];
        let mut bias = [0.0; EXPERTS];
        bias[0] = 1.0;
        bias[3] = -1.0;
        let mut latent = vec![0.0; N * LATENT];
        for t in 0..N {
            for e in 0..ACTIVE {
                logits[t * EXPERTS + e] = ((e + 3 * t) % ACTIVE) as f32 * 0.3 - 2.0;
            }
            for c in 0..LATENT {
                latent[t * LATENT + c] = ((c / 32 + t) % 5) as f32 - 2.0;
            }
        }
        let (l, b, x) = (upload(&logits), upload(&bias), upload(&latent));
        let out = vk.alloc(N * LATENT * 4, "test output", true);
        for n in [1, N] {
            experts.forward(&mut g, up, down, l.addr, b.addr, x.addr, out.addr, n, 0, Routing::Deferred);
            g.sync();
            let got = out.as_f32_slice(n * LATENT);
            for t in 0..n {
                let p = |e: usize| 1.0 / (1.0 + (-logits[t * EXPERTS + e]).exp());
                let score = |e: usize| p(e) + bias[e];
                let mut ids: Vec<_> = (0..EXPERTS).collect();
                ids.sort_by(|&a, &b| score(b).total_cmp(&score(a)));
                let total: f32 = ids[..USED].iter().map(|&e| p(e)).sum();
                let mut want = [0.0; 2];
                for (rank, &e) in ids[..USED].iter().enumerate() {
                    assert_eq!(experts.ids.as_u32_slice(n * USED)[t * USED + rank] as usize, e);
                    let hidden = u[e].each_ref().map(|row| {
                        let y: f32 = row.iter().enumerate().map(|(i, w)| w * latent[t * LATENT + 32 * i]).sum();
                        (16.0 * (y / 16.0).tanh().max(0.0)).powi(2)
                    });
                    for (dst, row) in want.iter_mut().zip(&d[e]) {
                        let y: f32 = row.iter().enumerate().map(|(i, w)| w * hidden[i % 2]).sum();
                        *dst += p(e) / total * 3.16 * y;
                    }
                }
                for c in 0..LATENT {
                    let y = got[t * LATENT + c];
                    let expected = want[(c / 32) % 2];
                    assert!(
                        (y - expected).abs() < 1e-3 + 2e-4 * expected.abs(),
                        "token {t}, channel {c}: {y} vs {expected}"
                    );
                }
            }
        }
        // All winners in the second half, with ties spanning multiple subgroups.
        let mut high = [-10.0; EXPERTS];
        for i in 0..USED {
            high[511 - i * 23] = 1.0;
        }
        let (l, b) = (upload(&high), upload(&[0.0; EXPERTS]));
        g.dispatch("nano_moe_topk", &[l.addr, b.addr, experts.ids.addr, out.addr], [1, 1, 1]);
        g.sync();
        for (i, &id) in experts.ids.as_u32_slice(USED).iter().enumerate() {
            assert_eq!(id as usize, 511 - (USED - i - 1) * 23);
        }
    }
}
