//! Nano's gated delta product. State is three raw convolution rows (oldest
//! first), followed by 24 rectangular matrices in [head, value, key] order.
use std::sync::Arc;

use super::Graph;
use crate::vk::{VkBuffer, VkContext};

const HEADS: usize = 24;
const D: usize = 128;
const DV: usize = 64;
const STEPS: usize = 3;
const Q: usize = HEADS * D;
const INNER: usize = HEADS * DV;
const K: usize = STEPS * Q;
const V: usize = STEPS * INNER;
const CHANNELS: usize = Q + K + V;
const AB: usize = (1 + STEPS) * HEADS;
const HISTORY: usize = 3 * CHANNELS;
const RECUR_GRID: [u32; 3] = [(INNER / 8) as u32, 1, 1];

pub(super) const STATE_BYTES: usize = (HISTORY + INNER * D) * 4;

// Verification writes raw inputs, normalized keys + gates, then the three
// delta vectors. Replaying a prefix needs only the decay and outer products.
const MAX_REPLAY: usize = 8;
const KG_OFFSET: usize = MAX_REPLAY * CHANNELS * 4;
const DELTA_OFFSET: usize = KG_OFFSET + MAX_REPLAY * (K + AB) * 4;
pub(super) const REPLAY_BYTES: usize = DELTA_OFFSET + MAX_REPLAY * V * 4;

#[derive(Clone, Copy)]
pub(super) struct Weights {
    pub(super) conv: u64,
    pub(super) a: u64,
    pub(super) dt: u64,
    pub(super) norm: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ConvPush {
    qkv: u64,
    ab: u64,
    hist: u64,
    conv: u64,
    a: u64,
    dt: u64,
    qv: u64,
    kg: u64,
    raw: u64,
    n: u32,
    pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RecurPush {
    hist: u64,
    matrix: u64,
    qv: u64,
    kg: u64,
    out: u64,
    raw: u64,
    delta: u64,
    n: u32,
    mode: u32,
}

pub(super) struct Gdp {
    scratch: VkBuffer,
    max_t: usize,
}

impl Gdp {
    pub(super) fn new(vk: &Arc<VkContext>, max_t: usize) -> Self {
        Self { scratch: vk.alloc(max_t * (CHANNELS + AB) * 4, "Nano GDP", false), max_t }
    }

    /// A nonzero replay address records a speculative batch without advancing state.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward(
        &self,
        g: &mut Graph,
        w: &Weights,
        state: u64,
        qkv: u64,
        gate: u64,
        ab: u64,
        out: u64,
        n: usize,
        replay: u64,
    ) {
        if n == 0 {
            return;
        }
        assert!(n <= self.max_t && (replay == 0 || n <= MAX_REPLAY));
        let qv = self.scratch.addr;
        let kg = if replay == 0 { qv + (n * (Q + V) * 4) as u64 } else { replay + KG_OFFSET as u64 };
        let conv =
            ConvPush { qkv, ab, hist: state, conv: w.conv, a: w.a, dt: w.dt, qv, kg, raw: replay, n: n as u32, pad: 0 };
        g.dispatch("nano_gdp_conv", &conv, [(CHANNELS + n * HEADS).div_ceil(128) as u32, 1, 1]);
        let recur = RecurPush {
            hist: state,
            matrix: state + (HISTORY * 4) as u64,
            qv,
            kg,
            out,
            raw: replay,
            delta: replay + DELTA_OFFSET as u64,
            n: n as u32,
            mode: u32::from(replay != 0),
        };
        g.dispatch("nano_gdp_recur", &recur, RECUR_GRID);
        g.dispatch("nano_gdp_norm", &[out, gate, w.norm], [(HEADS / 8) as u32, n as u32, 1]);
    }

    /// Apply exactly the first `n` verified tokens to their original state.
    pub(super) fn commit(&self, g: &mut Graph, _w: &Weights, state: u64, replay: u64, n: usize) {
        if n == 0 {
            return;
        }
        assert!(replay != 0 && n <= MAX_REPLAY);
        let recur = RecurPush {
            hist: state,
            matrix: state + (HISTORY * 4) as u64,
            qv: 0,
            kg: replay + KG_OFFSET as u64,
            out: 0,
            raw: replay,
            delta: replay + DELTA_OFFSET as u64,
            n: n as u32,
            mode: 2,
        };
        g.dispatch("nano_gdp_recur", &recur, RECUR_GRID);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write(buf: &mut VkBuffer, src: &[f32]) {
        for (dst, x) in buf.as_mut_slice().chunks_exact_mut(4).zip(src) {
            dst.copy_from_slice(&x.to_ne_bytes());
        }
    }

    fn compare(label: &str, n: usize, got: &[f32], expected: &[f32]) {
        assert_eq!(got.len(), expected.len());
        for (i, (&x, &y)) in got.iter().zip(expected).enumerate() {
            assert!((x - y).abs() < 5e-5 * (1.0 + y.abs()), "{label}, n={n}, index {i}: {x} vs {y}");
        }
    }

    #[test]
    #[ignore = "requires the engine's Vulkan device and subgroup support"]
    fn nano_gdp_matches_cpu_and_commits_prefixes() {
        let vk = VkContext::init(false);
        let mut g = Graph::new(&vk, MAX_REPLAY);
        let gdp = Gdp::new(&vk, MAX_REPLAY);
        let upload = |x: &[f32]| {
            let mut buf = vk.alloc(std::mem::size_of_val(x), "GDP input", true);
            write(&mut buf, x);
            buf
        };
        let mut seed = 0x85e2_771bu32;
        let mut samples = |len: usize| -> Vec<f32> {
            (0..len)
                .map(|_| {
                    seed ^= seed << 13;
                    seed ^= seed >> 17;
                    seed ^= seed << 5;
                    seed as i32 as f32 / i32::MAX as f32
                })
                .collect()
        };
        let timeline = samples(HISTORY + MAX_REPLAY * CHANNELS);
        let mut matrix = samples(INNER * D);
        let initial = [&timeline[..HISTORY], matrix.as_slice()].concat();
        let mut conv = samples(CHANNELS * 4);
        conv[..D * 4].fill(0.0); // zero query, then a query near the L2 epsilon
        for x in &mut conv[D * 4..D * 8] {
            *x *= 1e-4;
        }
        let mut a = samples(HEADS);
        for x in &mut a {
            *x = -x.abs();
        }
        a[2] = -0.001;
        let mut dt = samples(HEADS);
        dt[2] = 100.0;
        dt[3] = -100.0;
        let norm = samples(INNER);
        let ab = samples(MAX_REPLAY * AB);
        let gate = samples(MAX_REPLAY * INNER);
        let (wc, wa, wd, wn) = (upload(&conv), upload(&a), upload(&dt), upload(&norm));
        let w = Weights { conv: wc.addr, a: wa.addr, dt: wd.addr, norm: wn.addr };
        let (x, z, p) = (upload(&timeline[HISTORY..]), upload(&gate), upload(&ab));
        let mut state = upload(&initial);
        let replay = vk.alloc(REPLAY_BYTES, "GDP replay", false);
        let out = vk.alloc(MAX_REPLAY * INNER * 4, "GDP output", true);
        gdp.forward(&mut g, &w, state.addr, x.addr, z.addr, p.addr, out.addr, MAX_REPLAY, replay.addr);
        g.sync();
        assert_eq!(state.as_f32_slice(initial.len()), &initial);
        let verified = out.as_f32_slice(MAX_REPLAY * INNER).to_vec();

        // Ordinary decode followed by a batch must match verification. Both
        // overwrite scratch before any replay, as other layers would do.
        for (t, n) in [(0usize, 1), (1, MAX_REPLAY - 1)] {
            let addr = |buf: &VkBuffer, stride: usize| buf.addr + (t * stride * 4) as u64;
            gdp.forward(
                &mut g,
                &w,
                state.addr,
                addr(&x, CHANNELS),
                addr(&z, INNER),
                addr(&p, AB),
                addr(&out, INNER),
                n,
                0,
            );
        }
        g.sync();
        compare("decode", MAX_REPLAY, out.as_f32_slice(verified.len()), &verified);
        let final_state = state.as_f32_slice(initial.len()).to_vec();

        let mut mixed = vec![0.0; CHANNELS];
        let mut output = [0.0; INNER];
        let dot = |x: &[f32], y: &[f32]| x.iter().zip(y).map(|(a, b)| a * b).sum::<f32>();
        let silu = |x: f32| x / (1.0 + (-x).exp());
        for n in 0..=MAX_REPLAY {
            write(&mut state, &initial);
            gdp.commit(&mut g, &w, state.addr, replay.addr, n);
            g.sync();
            let got = state.as_f32_slice(initial.len());
            assert_eq!(&got[..HISTORY], &timeline[n * CHANNELS..][..HISTORY]);
            if n == 0 {
                assert_eq!(got, &initial);
                continue;
            }
            let t = n - 1;
            for (c, y) in mixed.iter_mut().enumerate() {
                *y = silu((0..4).map(|k| conv[4 * c + k] * timeline[(t + k) * CHANNELS + c]).sum());
            }
            for x in mixed[..Q + K].chunks_exact_mut(D) {
                let scale = (dot(x, x) + 1e-6).sqrt().recip();
                for v in x {
                    *v *= scale;
                }
            }
            for h in 0..HEADS {
                let x = ab[t * AB + h] + dt[h];
                let sp = if x > 20.0 { x } else { x.exp().ln_1p() };
                let decay = (a[h] * sp).exp();
                let s = &mut matrix[h * DV * D..][..DV * D];
                for v in &mut *s {
                    *v *= decay;
                }
                for r in 0..STEPS {
                    let i = r * HEADS + h;
                    let beta = (1.0 + (-ab[t * AB + HEADS + i]).exp()).recip();
                    let k = &mixed[Q + i * D..][..D];
                    let v = &mixed[Q + K + i * DV..][..DV];
                    for (col, value) in s.chunks_exact_mut(D).zip(v) {
                        let delta = beta * (value - dot(col, k));
                        for (a, b) in col.iter_mut().zip(k) {
                            *a += b * delta;
                        }
                    }
                }
                let y = &mut output[h * DV..][..DV];
                for (j, col) in s.chunks_exact(D).enumerate() {
                    y[j] = dot(col, &mixed[h * D..][..D]) / (D as f32).sqrt() * silu(gate[t * INNER + h * DV + j]);
                }
                let inv = (dot(y, y) / DV as f32 + 1e-5).sqrt().recip();
                for (j, v) in y.iter_mut().enumerate() {
                    *v *= inv * norm[h * DV + j];
                }
            }
            compare("state", n, &got[HISTORY..], &matrix);
            compare("output", n, &verified[t * INNER..][..INNER], &output);
            if n == MAX_REPLAY {
                compare("committed", n, got, &final_state);
            }
        }
    }
}
