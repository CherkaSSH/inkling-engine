//! Specialized W4A8 for Meta's group-256 INT4 checkpoint. Other Q4_K files
//! can have eight independent scales and minima and need the generic path.
use super::engine::H;
use crate::die;
use crate::gguf::GgufFile;
use crate::model::GpuMat;
use crate::nano::graph::Graph;

fn uniform(block: &[u8]) -> bool {
    // Each sub-block's scale is one. The low six bits of min are
    // repeated four times; the high two bits also encode min[4..8].
    let m = block[8] & 63;
    block[4..8] == [1; 4] && block[8..12] == [m | ((m >> 4) << 6); 4] && block[12..16] == [(m << 4) | 1; 4]
}

pub(super) fn validate(file: &GgufFile, name: &str) {
    let t = file.tensor(name);
    if !file.tensor_data(t).chunks_exact(144).all(uniform) {
        die!(
            "{name}: --int8 requires Meta's uniform group-256 INT4 weights; use the default kernels for other Q4_K files"
        );
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Quant {
    x: u64,
    q: u64,
    k: u32,
    rows: u32,
    swiglu: u32,
    pad: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct Project {
    w: u64,
    x: u64,
    meta: u64,
    y: u64,
    blocks: u32,
    n: u32,
    stride: u32,
    offset: u32,
}

/// Glimmer's dense projections concatenate all output rows at upload.
/// Only the target FFN down projection consumes a [gate, up] pair.
pub(super) fn project(g: &mut Graph, w: GpuMat, x: u64, y: u64, n: usize, swiglu: bool) {
    debug_assert_eq!(w.blk_row * 256, w.k);
    debug_assert!(w.m.is_multiple_of(64));
    debug_assert!(!swiglu || w.k as usize == 3 * H);
    let n = n as u32;
    // Pad the last cooperative matrix to eight columns, not the entire
    // 128-column workgroup. Unused columns cannot affect the other lanes.
    let rows = if n > 16 { n.next_multiple_of(8) } else { n };
    let q = g.activation_scratch(rows as usize * w.blk_row as usize * 264);
    let quant = Quant {
        x,
        q,
        k: w.k,
        rows: n,
        swiglu: swiglu as u32,
        pad: 0,
    };
    g.dispatch("glimmer_quant", &quant, [w.blk_row, rows, 1]);
    let pc = Project {
        w: w.q,
        x: q,
        meta: q + u64::from(rows * w.k),
        y,
        blocks: w.blk_row,
        n,
        stride: w.m,
        offset: 0,
    };
    if n > 16 {
        g.launch("glimmer_mm", 0, 8, &pc, [n.div_ceil(128), w.m / 64, 1]);
    } else {
        let name = match n {
            1 => "glimmer_mv1",
            2..=4 => "glimmer_mv4",
            5..=6 => "glimmer_mv6",
            7..=8 => "glimmer_mv8",
            9..=12 => "glimmer_mv12",
            _ => "glimmer_mv16",
        };
        g.dispatch(name, &pc, [1, w.m / 16, 1]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::T_Q4_K;
    use crate::util::f32_to_fp16;
    use crate::vk::VkContext;

    #[test]
    fn different_high_min_bits_require_generic_q4_k() {
        let mut block = [0u8; 144];
        block[4..8].fill(1);
        block[8..12].fill(0x53);
        block[12..16].fill(0x31);
        assert!(uniform(&block));
        block[10] ^= 0x80;
        assert!(!uniform(&block));
    }

    #[test]
    #[ignore = "requires Intel Arc Vulkan cooperative matrices"]
    fn groupwise_tail_and_swiglu_match_scalar_dots() {
        let vk = VkContext::init(false);
        let mut g = Graph::with_width(&vk, 136, 3 * H);
        for (k, swiglu) in [(512, false), (3 * H, true)] {
            let m = 64;
            let mut weights = vk.alloc(k * m / 256 * 144, "INT4 test", false);
            for (i, b) in weights.as_mut_slice()[..k * m / 256 * 144]
                .chunks_exact_mut(144)
                .enumerate()
            {
                let scale = 1.0 / 128.0;
                let min = (i % 64) as u8;
                b[..2].copy_from_slice(&f32_to_fp16(scale).to_le_bytes());
                b[2..4].copy_from_slice(&f32_to_fp16(scale / 4.).to_le_bytes());
                b[4..8].fill(1);
                b[8..12].fill(min | ((min >> 4) << 6));
                b[12..16].fill((min << 4) | 1);
                for (j, v) in b[16..].iter_mut().enumerate() {
                    *v = (i * 23 + j * 11) as u8;
                }
            }
            let w = GpuMat {
                ty: T_Q4_K,
                k: k as u32,
                m: m as u32,
                q: weights.addr,
                blk_row: (k / 256) as u32,
                ..Default::default()
            };
            let stride = if swiglu { 2 * k } else { k };
            let mut x = vk.alloc(stride * 129 * 4, "groupwise input", false);
            let y = vk.alloc(m * 129 * 4, "groupwise result", true);
            let value = |t: usize, i: usize| ((i * 19 + t * 37) % 255) as f32 - 127.;
            for (i, b) in x.as_mut_slice()[..stride * 129 * 4].chunks_exact_mut(4).enumerate() {
                let v = if swiglu && i % stride < k {
                    1.0
                } else {
                    value(i / stride, i % k)
                };
                b.copy_from_slice(&v.to_ne_bytes());
            }
            for n in [1, 3, 7, 11, 15, 17, 128, 129] {
                project(&mut g, w, x.addr, y.addr, n, swiglu);
                g.sync();
                for t in [0, n - 1] {
                    for r in [0, 1, 7, 23, 47, 63] {
                        let mut dot = 0f64;
                        for i in 0..k {
                            let b = (r * k + i) / 256;
                            let byte = (b * 23 + (i % 256 / 64 * 32 + i % 32) * 11) as u8;
                            let q = (byte >> (i / 32 % 2 * 4)) & 15;
                            dot += (q as f64 - (b % 64) as f64 / 4.) / 128. * value(t, i) as f64;
                        }
                        if swiglu {
                            dot /= 1.0 + (-1.0f64).exp();
                        }
                        let got = y.as_f32_slice(m * n)[t * m + r] as f64;
                        assert!((got - dot).abs() < 0.005, "n={n}, t={t}, row={r}: {got} vs {dot}");
                    }
                }
            }
        }
    }
}
