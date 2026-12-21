//! Inkling 2 (inkling2_loop) weights repacked into GPU-friendly layouts (see shaders/quant.glsl),
//! plus the MoE expert streaming cache (LRU/LRFU pools fed by an io_uring + O_DIRECT reader).

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::ffi::CString;
use std::ptr;
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicI32, AtomicU32, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

use crate::die;
use crate::gguf::{
    GgufFile, GgufTensor, GgufValue, T_BF16, T_F16, T_F32, T_IQ1_M, T_IQ1_S, T_IQ2_S, T_IQ2_XS, T_IQ2_XXS, T_IQ3_S,
    T_IQ3_XXS, T_IQ4_NL, T_IQ4_XS, T_NVFP4, T_Q2_0, T_Q2_K, T_Q3_K, T_Q4_0, T_Q4_K, T_Q5_0, T_Q5_K, T_Q6_K, T_Q8_0,
    qtype, row_bytes,
};
use crate::iq1s_grid::{K_IQ1S_GRID, repack_iq1s_block};
use crate::iq_grids::{K_IQ2S_GRID, K_IQ2XS_GRID, K_IQ2XXS_GRID, K_IQ3S_GRID, K_IQ3XXS_GRID, K_SIGNS_IQ2XS, pack_iq_grids};
use crate::util::{bf16_to_f32, f32_to_fp16, fp16_to_f32, now_s};
use crate::vk::{VkBuffer, VkContext};

pub(crate) const CHUNK_BYTES: usize = 2 << 30; // 2 GiB buffers (maxBufferSize is 4 GiB)
const GIB: f64 = 1073741824.0;

#[derive(Clone, Debug, Default)]
pub struct HParams {
    pub n_layer: usize, // physical layers
    pub n_embd: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub n_ff_exp: usize,
    pub n_vocab: usize,
    pub n_vocab_padded: usize,
    pub n_swa: usize,
    pub n_rel: usize,
    pub n_rel_extent: usize,
    pub n_conv: usize,
    pub block_size: usize,
    pub eps: f32,
    pub qk_clip: f32,
    pub rel_clip: f32,
    pub log_alpha: f32,
    pub log_floor: f32,
    pub situ_beta: f32,
    pub situ_lb: f32,
    pub expert_scale: f32,
    pub softcap: f32,
    pub is_swa: Vec<bool>,
    pub loop_start: usize,
    pub loop_end: usize,
    pub n_passes: usize,
    /// variable-loop checkpoint (TML-d24-varloop-research): trained with 1..5 passes; at a given loop.count the
    /// graph is the fixed-loop one (llama.cpp only relaxes the minimum pass count), but the weights differ
    pub loop_varying: bool,
    pub gate_rank: usize,
}

impl HParams {
    pub fn n_slots(&self) -> usize {
        self.n_layer + (self.n_passes - 1) * (self.loop_end - self.loop_start)
    }
}

/// A weight matrix on the GPU, in the engine's repacked layout.
#[derive(Clone, Copy, Debug, Default)]
pub struct GpuMat {
    pub ty: u32,
    /// plane device addresses
    pub q: u64,
    pub s: u64,
    pub h: u64,
    /// input dim
    pub k: u32,
    /// rows (per expert)
    pub m: u32,
    /// blocks per row (BF16/F16: K/16)
    pub blk_row: u32,
    pub es_q: u64,
    pub es_s: u64,
    pub es_h: u64,
    /// optional per-expert f32 scale[n_expert] (NVFP4)
    pub exp_scale: u64,
    /// true when experts are served from the MoE LRU cache
    pub streamed: bool,
    /// true when streamed experts stay in native GGUF layout (e.g. Q8_0_RAW)
    pub raw_layout: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct ModelOptions {
    pub requant_attn: bool,
    /// -1 = auto (Vulkan heap), >0 = total memory cap in bytes (--mem)
    pub mem_limit_bytes: i64,
    /// -1 = auto, 0 = resident only (--no-stream), >0 = explicit MoE budget (--stream N)
    pub moe_cache_mib: i64,
    /// true when --stream without size forces all MoE layers to stream
    pub stream_all: bool,
    /// load/reload streamed experts from SSD with O_DIRECT (zero page-cache growth)
    pub direct_io: bool,
    pub n_ctx: usize,
    /// KV-cache storage; sizes each slot's planes
    pub kv: crate::engine::KvType,
    /// server prompt-cache checkpoints
    pub cache_slots: usize,
    pub with_dspark: bool,
    /// allocated prefill chunk (Engine::alloc_t of --ubatch): sizes activations, SWA KV and DSpark taps
    pub max_t: usize,
}

impl Default for ModelOptions {
    fn default() -> Self {
        Self {
            requant_attn: false,
            mem_limit_bytes: -1,
            moe_cache_mib: -1,
            stream_all: false,
            direct_io: true,
            n_ctx: 16384,
            kv: crate::engine::KvType::F16,
            cache_slots: 0,
            with_dspark: false,
            max_t: crate::engine::Engine::MAX_T,
        }
    }
}

/// rows of several projections sharing an input-dim and a type, concatenated
#[derive(Clone, Copy, Debug, Default)]
pub struct MatGroup {
    pub w: GpuMat,
    /// output offset in the canonical QKV layout
    pub yoff: u32,
    pub b1: u32,
    pub b2: u32,
}

#[derive(Clone, Debug, Default)]
pub struct LayerWeights {
    pub attn_in: Vec<MatGroup>,
    pub wo: GpuMat,
    pub router: GpuMat,
    pub gate_up: GpuMat,
    pub down: GpuMat,
    pub attn_norm: u64,
    pub q_norm: u64,
    pub k_norm: u64,
    pub v_norm: u64,
    pub ffn_norm: u64,
    pub q_clip: u64,
    pub rel_clip: u64,
    pub rel_bias: u64,
    pub k_conv: u64,
    pub v_conv: u64,
    pub attn_post_conv: u64,
    pub ffn_post_conv: u64,
    pub attn_res_query: u64,
    pub ffn_res_query: u64,
    pub attn_res_nq: usize,
    pub probs_b: u64,
    /// host copy of exp_probs_b.bias (size n_expert)
    pub probs_b_cpu: Vec<f32>,
    /// loop layers only
    pub msg_query: u64,
    pub ctrl: u64,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct MoeCacheStats {
    pub hits: u64,
    pub misses: u64,
    pub bytes_streamed: u64,
    pub bytes_io: u64,
    pub prefetch_issued: u64,
    pub prefetch_hits: u64,
    pub skipped: u64,
    pub standins: u64,
    pub stream_s: f64,
    pub io_s: f64,
    pub repack_s: f64,
}

// ---- small helpers ------------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct SendPtr(*mut u8);
// SAFETY: used only to hand disjoint destination regions of host-mapped GPU memory to worker threads.
unsafe impl Send for SendPtr {}
unsafe impl Sync for SendPtr {}
impl SendPtr {
    #[inline]
    fn get(self) -> *mut u8 {
        self.0
    }
}

#[inline]
fn rd16(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}

#[inline]
pub(crate) fn align256(n: usize) -> usize {
    (n + 255) & !255usize
}

fn hw_threads() -> usize {
    std::thread::available_parallelism().map(|n| n.get()).unwrap_or(0)
}

fn f32_vec(b: &[u8], n: usize) -> Vec<f32> {
    b[..n * 4].as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

// ---- CPU dequantization (embedding lookup only) -------------------------------------------------

fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        ((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4))
    }
}

pub(crate) fn dequant_row(ty: u32, src: &[u8], y: &mut [f32], k: usize) {
    match ty {
        T_F32 => {
            for i in 0..k {
                y[i] = f32::from_le_bytes([src[4 * i], src[4 * i + 1], src[4 * i + 2], src[4 * i + 3]]);
            }
        }
        T_F16 => {
            for (i, dst) in y.iter_mut().enumerate().take(k) {
                *dst = fp16_to_f32(rd16(src, 2 * i));
            }
        }
        T_BF16 => {
            for (i, dst) in y.iter_mut().enumerate().take(k) {
                *dst = bf16_to_f32(rd16(src, 2 * i));
            }
        }
        T_Q8_0 => {
            for b in 0..k / 32 {
                let blk = &src[b * 34..];
                let d = fp16_to_f32(rd16(blk, 0));
                for i in 0..32 {
                    y[b * 32 + i] = d * (blk[2 + i] as i8) as f32;
                }
            }
        }
        T_Q4_K => {
            for b in 0..k / 256 {
                let blk = &src[b * 144..];
                let d = fp16_to_f32(rd16(blk, 0));
                let dmin = fp16_to_f32(rd16(blk, 2));
                let sc = &blk[4..16];
                let mut q = &blk[16..];
                let o = &mut y[b * 256..b * 256 + 256];
                let mut is = 0;
                for j in (0..256).step_by(64) {
                    let (s0, m0) = get_scale_min_k4(is, sc);
                    let (s1, m1) = get_scale_min_k4(is + 1, sc);
                    for l in 0..32 {
                        o[j + l] = d * s0 as f32 * (q[l] & 0xF) as f32 - dmin * m0 as f32;
                    }
                    for l in 0..32 {
                        o[j + 32 + l] = d * s1 as f32 * (q[l] >> 4) as f32 - dmin * m1 as f32;
                    }
                    q = &q[32..];
                    is += 2;
                }
            }
        }
        T_Q2_K => {
            for b in 0..k / 256 {
                let blk = &src[b * 84..b * 84 + 84];
                let sc = &blk[0..16];
                let qs = &blk[16..80];
                let d = fp16_to_f32(rd16(blk, 80));
                let dmin = fp16_to_f32(rd16(blk, 82));
                let o = &mut y[b * 256..b * 256 + 256];
                let mut is = 0usize;
                for half in 0..2 {
                    let q2 = &qs[half * 32..half * 32 + 32];
                    for s in 0..4 {
                        let sh = 2 * s;
                        let dl0 = d * (sc[is] & 0xF) as f32;
                        let ml0 = dmin * (sc[is] >> 4) as f32;
                        is += 1;
                        let base0 = half * 128 + s * 32;
                        for l in 0..16 {
                            o[base0 + l] = dl0 * ((q2[l] >> sh) & 3) as f32 - ml0;
                        }
                        let dl1 = d * (sc[is] & 0xF) as f32;
                        let ml1 = dmin * (sc[is] >> 4) as f32;
                        is += 1;
                        for l in 0..16 {
                            o[base0 + 16 + l] = dl1 * ((q2[16 + l] >> sh) & 3) as f32 - ml1;
                        }
                    }
                }
            }
        }
        T_Q6_K => {
            for b in 0..k / 256 {
                let blk = &src[b * 210..b * 210 + 210];
                let d = fp16_to_f32(rd16(blk, 208));
                for half in 0..2 {
                    let ql = &blk[half * 64..];
                    let qh = &blk[128 + half * 32..];
                    let sc = &blk[192 + half * 8..];
                    let o = &mut y[b * 256 + half * 128..b * 256 + half * 128 + 128];
                    for l in 0..32 {
                        let is = l / 16;
                        let scv = |i: usize| sc[i] as i8 as f32;
                        let q1 = ((ql[l] & 0xF) | ((qh[l] & 3) << 4)) as i32 - 32;
                        let q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32;
                        let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32;
                        let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32;
                        o[l] = d * scv(is) * q1 as f32;
                        o[l + 32] = d * scv(is + 2) * q2 as f32;
                        o[l + 64] = d * scv(is + 4) * q3 as f32;
                        o[l + 96] = d * scv(is + 6) * q4 as f32;
                    }
                }
            }
        }
        T_Q5_0 => {
            for b in 0..k / 32 {
                let blk = &src[b * 22..b * 22 + 22];
                let d = fp16_to_f32(rd16(blk, 0));
                let qh = u32::from_le_bytes([blk[2], blk[3], blk[4], blk[5]]);
                for j in 0..16 {
                    let h0 = (((qh >> j) << 4) & 0x10) as i32;
                    let h1 = ((qh >> (j + 12)) & 0x10) as i32;
                    y[b * 32 + j] = d * (((blk[6 + j] & 0xF) as i32 | h0) - 16) as f32;
                    y[b * 32 + j + 16] = d * (((blk[6 + j] >> 4) as i32 | h1) - 16) as f32;
                }
            }
        }
        T_Q5_K => {
            for b in 0..k / 256 {
                let blk = &src[b * 176..b * 176 + 176];
                let d = fp16_to_f32(rd16(blk, 0));
                let dmin = fp16_to_f32(rd16(blk, 2));
                let sc = &blk[4..16];
                let qh = &blk[16..48];
                let mut ql = &blk[48..];
                let o = &mut y[b * 256..b * 256 + 256];
                let (mut is, mut u1, mut u2) = (0, 1u8, 2u8);
                for j in (0..256).step_by(64) {
                    let (s0, m0) = get_scale_min_k4(is, sc);
                    let (s1, m1) = get_scale_min_k4(is + 1, sc);
                    for l in 0..32 {
                        let h = if qh[l] & u1 != 0 { 16 } else { 0 };
                        o[j + l] = d * s0 as f32 * ((ql[l] & 0xF) + h) as f32 - dmin * m0 as f32;
                    }
                    for l in 0..32 {
                        let h = if qh[l] & u2 != 0 { 16 } else { 0 };
                        o[j + 32 + l] = d * s1 as f32 * ((ql[l] >> 4) + h) as f32 - dmin * m1 as f32;
                    }
                    ql = &ql[32..];
                    is += 2;
                    u1 <<= 2;
                    u2 <<= 2;
                }
            }
        }
        T_IQ4_XS => {
            const KV: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];
            for b in 0..k / 256 {
                let blk = &src[b * 136..b * 136 + 136];
                let d = fp16_to_f32(rd16(blk, 0));
                let sh = rd16(blk, 2) as u32;
                let sl = &blk[4..8];
                for ib in 0..8 {
                    let ls = ((sl[ib / 2] >> (4 * (ib % 2))) & 0xF) as i32 | ((((sh >> (2 * ib)) & 3) << 4) as i32);
                    let dl = d * (ls - 32) as f32;
                    let qs = &blk[8 + 16 * ib..8 + 16 * ib + 16];
                    let o = &mut y[b * 256 + 32 * ib..b * 256 + 32 * ib + 32];
                    for j in 0..16 {
                        o[j] = dl * KV[(qs[j] & 0xF) as usize] as f32;
                        o[j + 16] = dl * KV[(qs[j] >> 4) as usize] as f32;
                    }
                }
            }
        }
        T_Q4_0 => {
            for b in 0..k / 32 {
                let blk = &src[b * 18..b * 18 + 18];
                let d = fp16_to_f32(rd16(blk, 0));
                for j in 0..16 {
                    y[b * 32 + j] = d * ((blk[2 + j] & 0xF) as i32 - 8) as f32;
                    y[b * 32 + j + 16] = d * ((blk[2 + j] >> 4) as i32 - 8) as f32;
                }
            }
        }
        T_IQ4_NL => {
            const KV: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];
            for b in 0..k / 32 {
                let blk = &src[b * 18..b * 18 + 18];
                let d = fp16_to_f32(rd16(blk, 0));
                for j in 0..16 {
                    y[b * 32 + j] = d * KV[(blk[2 + j] & 0xF) as usize] as f32;
                    y[b * 32 + j + 16] = d * KV[(blk[2 + j] >> 4) as usize] as f32;
                }
            }
        }
        T_Q3_K => {
            // ggml dequantize_row_q3_K: hmask[32] | qs[64] | scales[12] (6-bit, packed) | d
            const M1: u32 = 0x0303_0303;
            const M2: u32 = 0x0f0f_0f0f;
            for b in 0..k / 256 {
                let blk = &src[b * 110..b * 110 + 110];
                let (hm, qs, sc) = (&blk[..32], &blk[32..96], &blk[96..108]);
                let d = fp16_to_f32(rd16(blk, 108));
                let w = |i: usize| u32::from_le_bytes([sc[4 * i], sc[4 * i + 1], sc[4 * i + 2], sc[4 * i + 3]]);
                let (a0, a1, tmp) = (w(0), w(1), w(2));
                let aux = [
                    (a0 & M2) | ((tmp & M1) << 4),
                    (a1 & M2) | (((tmp >> 2) & M1) << 4),
                    ((a0 >> 4) & M2) | (((tmp >> 4) & M1) << 4),
                    ((a1 >> 4) & M2) | (((tmp >> 6) & M1) << 4),
                ];
                let scale = |i: usize| ((aux[i / 4] >> (8 * (i % 4))) & 0xFF) as u8 as i8 as i32 - 32;
                let o = &mut y[b * 256..b * 256 + 256];
                let (mut is, mut n) = (0usize, 0usize);
                let mut m = 1u8;
                for half in 0..2 {
                    let q = &qs[half * 32..half * 32 + 32];
                    for j in 0..4 {
                        let shift = 2 * j;
                        for part in 0..2 {
                            let dl = d * scale(is) as f32;
                            is += 1;
                            for l in 0..16 {
                                let i = l + 16 * part;
                                let v = ((q[i] >> shift) & 3) as i32 - if hm[i] & m != 0 { 0 } else { 4 };
                                o[n] = dl * v as f32;
                                n += 1;
                            }
                        }
                        m <<= 1;
                    }
                }
            }
        }
        T_IQ1_M => {
            for b in 0..k / 256 {
                let blk = &src[b * 56..b * 56 + 56];
                let (qs, qh, sc_b) = (&blk[..32], &blk[32..48], &blk[48..56]);
                let sc = [rd16(sc_b, 0), rd16(sc_b, 2), rd16(sc_b, 4), rd16(sc_b, 6)];
                let d_bits = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
                let d = fp16_to_f32(d_bits);
                let o = &mut y[b * 256..b * 256 + 256];
                for ib in 0..8 {
                    let dl1 = d * (2 * ((sc[ib / 2] >> (6 * (ib % 2))) & 7) + 1) as f32;
                    let dl2 = d * (2 * ((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 7) + 1) as f32;
                    let q = &qs[4 * ib..4 * ib + 4];
                    let h = &qh[2 * ib..2 * ib + 2];
                    let idx = [
                        q[0] as usize | (((h[0] as usize) << 8) & 0x700),
                        q[1] as usize | (((h[0] as usize) << 4) & 0x700),
                        q[2] as usize | (((h[1] as usize) << 8) & 0x700),
                        q[3] as usize | (((h[1] as usize) << 4) & 0x700),
                    ];
                    let delta = [
                        if h[0] & 0x08 != 0 { -0.125f32 } else { 0.125f32 },
                        if h[0] & 0x80 != 0 { -0.125f32 } else { 0.125f32 },
                        if h[1] & 0x08 != 0 { -0.125f32 } else { 0.125f32 },
                        if h[1] & 0x80 != 0 { -0.125f32 } else { 0.125f32 },
                    ];
                    for l in 0..4 {
                        let dl = if l < 2 { dl1 } else { dl2 };
                        let g = K_IQ1S_GRID[idx[l]].to_le_bytes();
                        for j in 0..8 {
                            o[ib * 32 + l * 8 + j] = dl * (g[j] as i8 as f32 + delta[l]);
                        }
                    }
                }
            }
        }
        T_IQ2_XXS => {
            for b in 0..k / 256 {
                let blk = &src[b * 66..b * 66 + 66];
                let d = fp16_to_f32(rd16(blk, 0));
                let o = &mut y[b * 256..b * 256 + 256];
                for ib32 in 0..8 {
                    let off = 2 + ib32 * 8;
                    let aux1 = u32::from_le_bytes([blk[off + 4], blk[off + 5], blk[off + 6], blk[off + 7]]);
                    let db = d * (0.5 + (aux1 >> 28) as f32) * 0.25;
                    for l in 0..4 {
                        let g = K_IQ2XXS_GRID[blk[off + l] as usize].to_le_bytes();
                        let signs = K_SIGNS_IQ2XS[((aux1 >> (7 * l)) & 127) as usize];
                        for j in 0..8 {
                            let s = if signs & (1u8 << j) != 0 { -1.0f32 } else { 1.0f32 };
                            o[ib32 * 32 + l * 8 + j] = db * g[j] as f32 * s;
                        }
                    }
                }
            }
        }
        T_IQ2_XS => {
            for b in 0..k / 256 {
                let blk = &src[b * 74..b * 74 + 74];
                let d = fp16_to_f32(rd16(blk, 0));
                let scales = &blk[66..74];
                let o = &mut y[b * 256..b * 256 + 256];
                for ib32 in 0..8 {
                    let db = [
                        d * (0.5 + (scales[ib32] & 0xf) as f32) * 0.25,
                        d * (0.5 + (scales[ib32] >> 4) as f32) * 0.25,
                    ];
                    for l in 0..4 {
                        let q = rd16(blk, 2 + (4 * ib32 + l) * 2);
                        let g = K_IQ2XS_GRID[(q & 511) as usize].to_le_bytes();
                        let signs = K_SIGNS_IQ2XS[(q >> 9) as usize];
                        let dl = db[l / 2];
                        for j in 0..8 {
                            let s = if signs & (1u8 << j) != 0 { -1.0f32 } else { 1.0f32 };
                            o[ib32 * 32 + l * 8 + j] = dl * g[j] as f32 * s;
                        }
                    }
                }
            }
        }
        T_IQ2_S => {
            for b in 0..k / 256 {
                let blk = &src[b * 82..b * 82 + 82];
                let d = fp16_to_f32(rd16(blk, 0));
                let (qs, signs, qh, scales) = (&blk[2..34], &blk[34..66], &blk[66..74], &blk[74..82]);
                let o = &mut y[b * 256..b * 256 + 256];
                for ib32 in 0..8 {
                    let db = [
                        d * (0.5 + (scales[ib32] & 0xf) as f32) * 0.25,
                        d * (0.5 + (scales[ib32] >> 4) as f32) * 0.25,
                    ];
                    for l in 0..4 {
                        let dl = db[l / 2];
                        let idx = qs[4 * ib32 + l] as usize | (((qh[ib32] as usize) << (8 - 2 * l)) & 0x300);
                        let g = K_IQ2S_GRID[idx].to_le_bytes();
                        let sg = signs[4 * ib32 + l];
                        for j in 0..8 {
                            let s = if sg & (1u8 << j) != 0 { -1.0f32 } else { 1.0f32 };
                            o[ib32 * 32 + l * 8 + j] = dl * g[j] as f32 * s;
                        }
                    }
                }
            }
        }
        T_IQ3_XXS => {
            for b in 0..k / 256 {
                let blk = &src[b * 98..b * 98 + 98];
                let d = fp16_to_f32(rd16(blk, 0));
                let (qs, sc_sg) = (&blk[2..66], &blk[66..98]);
                let o = &mut y[b * 256..b * 256 + 256];
                for ib32 in 0..8 {
                    let aux = u32::from_le_bytes([sc_sg[4 * ib32], sc_sg[4 * ib32 + 1], sc_sg[4 * ib32 + 2], sc_sg[4 * ib32 + 3]]);
                    let db = d * (0.5 + (aux >> 28) as f32) * 0.5;
                    for l in 0..4 {
                        let sg = K_SIGNS_IQ2XS[((aux >> (7 * l)) & 127) as usize];
                        let g1 = K_IQ3XXS_GRID[qs[8 * ib32 + 2 * l] as usize].to_le_bytes();
                        let g2 = K_IQ3XXS_GRID[qs[8 * ib32 + 2 * l + 1] as usize].to_le_bytes();
                        for j in 0..4 {
                            o[ib32 * 32 + l * 8 + j] = db * g1[j] as f32 * if sg & (1u8 << j) != 0 { -1.0 } else { 1.0 };
                            o[ib32 * 32 + l * 8 + j + 4] = db * g2[j] as f32 * if sg & (1u8 << (j + 4)) != 0 { -1.0 } else { 1.0 };
                        }
                    }
                }
            }
        }
        T_IQ3_S => {
            for b in 0..k / 256 {
                let blk = &src[b * 110..b * 110 + 110];
                let d = fp16_to_f32(rd16(blk, 0));
                let (qs, qh, signs, scales) = (&blk[2..66], &blk[66..74], &blk[74..106], &blk[106..110]);
                let o = &mut y[b * 256..b * 256 + 256];
                for ib32 in 0..8 {
                    let sc_n = if ib32 & 1 == 0 { scales[ib32 / 2] & 0xf } else { scales[ib32 / 2] >> 4 };
                    let db = d * (1 + 2 * sc_n as i32) as f32;
                    let h = qh[ib32] as usize;
                    for l in 0..4 {
                        let g1 = K_IQ3S_GRID[qs[8 * ib32 + 2 * l] as usize | ((h << (8 - 2 * l)) & 256)].to_le_bytes();
                        let g2 = K_IQ3S_GRID[qs[8 * ib32 + 2 * l + 1] as usize | ((h << (7 - 2 * l)) & 256)].to_le_bytes();
                        let sg = signs[4 * ib32 + l];
                        for j in 0..4 {
                            o[ib32 * 32 + l * 8 + j] = db * g1[j] as f32 * if sg & (1u8 << j) != 0 { -1.0 } else { 1.0 };
                            o[ib32 * 32 + l * 8 + j + 4] = db * g2[j] as f32 * if sg & (1u8 << (j + 4)) != 0 { -1.0 } else { 1.0 };
                        }
                    }
                }
            }
        }
        _ => die!("type {} not supported on CPU", qtype(ty).name),
    }
}

/// Weight types the GPU matvec / matmul kernels read natively; others are upcast to F16 at load.
pub(crate) fn has_gpu_kernel(ty: u32) -> bool {
    matches!(
        ty,
        T_Q4_K | T_Q5_K | T_Q6_K | T_Q8_0 | T_Q5_0 | T_Q2_0 | T_Q2_K | T_IQ1_S | T_IQ1_M
            | T_IQ2_XXS | T_IQ2_XS | T_IQ2_S | T_IQ3_XXS | T_IQ3_S | T_IQ4_NL | T_IQ4_XS | T_NVFP4 | T_BF16 | T_F16
    )
}

// ---- parallel helper ----------------------------------------------------------------------------

fn parallel_for<F: Fn(i64, i64) + Sync>(n: i64, min_chunk: i64, f: F) {
    let hw = hw_threads().max(1) as i64;
    let nt = hw.min((n / min_chunk.max(1)).max(1));
    if nt == 1 {
        f(0, n);
        return;
    }
    std::thread::scope(|sc| {
        for i in 0..nt {
            let (a, b) = (n * i / nt, n * (i + 1) / nt);
            let f = &f;
            sc.spawn(move || f(a, b));
        }
    });
}

fn parallel_rows<F: Fn(i64, i64) + Sync>(n: i64, f: F) {
    parallel_for(n, 64, f);
}

// ---- requantization (--requant-attn: Q8_0 -> Q4_K) -----------------------------------------------

#[inline]
fn round_clamp(v: f32, hi: i32) -> i32 {
    if v <= 0.0 {
        return 0;
    }
    let i = (v + 0.5) as i32;
    if i > hi { hi } else { i }
}

/// Weighted least-squares 4-bit asymmetric quantizer for one 32-element sub-block (matches llama.cpp make_qkx2_quants).
/// Returns (scale, min).
fn make_q4_subblock(x: &[f32]) -> (f32, f32) {
    let (mut xmin, mut xmax) = (x[0], x[0]);
    let (mut sum_w, mut sum_x, mut sum_x2) = (0.0f32, 0.0f32, 0.0f32);
    for &v in &x[..32] {
        xmin = xmin.min(v);
        xmax = xmax.max(v);
        sum_x2 += v * v;
    }
    if xmin > 0.0 {
        xmin = 0.0;
    }
    if xmax == xmin {
        return (0.0, 0.0);
    }
    let av_x = (sum_x2 * (1.0 / 32.0)).sqrt();
    let mut w = [0.0f32; 32];
    let mut sum_wx2 = 0.0f32;
    for i in 0..32 {
        let wi = av_x + x[i].abs();
        w[i] = wi;
        sum_w += wi;
        let wx = wi * x[i];
        sum_x += wx;
        sum_wx2 += wx * x[i];
    }
    let inv_range = 1.0 / (xmax - xmin);
    let (mut best_scale, mut best_min, mut best_mad) = ((xmax - xmin) * (1.0 / 15.0), xmin, 1e30f32);
    for step in -4..=4 {
        let is = (15.0 + 0.2 * step as f32) * inv_range;
        let (mut sum_l, mut sum_l2, mut sum_xl) = (0.0f32, 0.0f32, 0.0f32);
        for i in 0..32 {
            let l = round_clamp(is * (x[i] - xmin), 15) as f32;
            let wl = w[i] * l;
            sum_l += wl;
            sum_l2 += wl * l;
            sum_xl += wl * x[i];
        }
        let dd = sum_w * sum_l2 - sum_l * sum_l;
        if dd <= 0.0 {
            continue;
        }
        let mut sc = (sum_w * sum_xl - sum_x * sum_l) / dd;
        let mut mn = (sum_l2 * sum_x - sum_l * sum_xl) / dd;
        if mn > 0.0 {
            mn = 0.0;
            sc = sum_xl / sum_l2;
        }
        if sc <= 0.0 {
            continue;
        }
        // Exact identity: sum_i w_i (sc*l_i + mn - x_i)^2
        let mad = sum_wx2 + sc * sc * sum_l2 + mn * mn * sum_w + 2.0 * (sc * mn * sum_l - sc * sum_xl - mn * sum_x);
        if mad < best_mad {
            best_mad = mad;
            best_scale = sc;
            best_min = mn;
        }
    }
    (best_scale, -best_min)
}

fn quantize_row_to_q4_k(ty: u32, src: &[u8], dst: &mut [u8], k: usize) {
    let mut xbuf = [0.0f32; 3072];
    let mut xvec;
    let xrow: &mut [f32] = if k <= xbuf.len() {
        &mut xbuf[..k]
    } else {
        xvec = vec![0.0f32; k];
        &mut xvec
    };
    dequant_row(ty, src, xrow, k);
    for b in 0..k / 256 {
        let x = &xrow[b * 256..b * 256 + 256];
        let mut scales = [0.0f32; 8];
        let mut mins = [0.0f32; 8];
        let (mut max_scale, mut max_min) = (0.0f32, 0.0f32);
        for sb in 0..8 {
            let (s, m) = make_q4_subblock(&x[sb * 32..sb * 32 + 32]);
            scales[sb] = s;
            mins[sb] = m;
            max_scale = max_scale.max(s);
            max_min = max_min.max(m);
        }
        let d_h = f32_to_fp16(max_scale * (1.0 / 63.0));
        let dmin_h = f32_to_fp16(max_min * (1.0 / 63.0));
        let d = fp16_to_f32(d_h);
        let dmin = fp16_to_f32(dmin_h);
        let inv_d = if d > 0.0 { 1.0 / d } else { 0.0 };
        let inv_dm = if dmin > 0.0 { 1.0 / dmin } else { 0.0 };
        let mut ls = [0u8; 8];
        let mut lm = [0u8; 8];
        for sb in 0..8 {
            ls[sb] = round_clamp(scales[sb] * inv_d, 63) as u8;
            lm[sb] = round_clamp(mins[sb] * inv_dm, 63) as u8;
        }
        // Stage 144-byte Q4_K block in cached stack RAM before one contiguous copy to WC GPU memory
        let mut out = [0u8; 144];
        out[0..2].copy_from_slice(&d_h.to_le_bytes());
        out[2..4].copy_from_slice(&dmin_h.to_le_bytes());
        for j in 0..4 {
            out[4 + j] = ls[j] | ((ls[j + 4] >> 4) << 6);
            out[4 + j + 4] = lm[j] | ((lm[j + 4] >> 4) << 6);
            out[4 + j + 8] = (ls[j + 4] & 0xF) | ((lm[j + 4] & 0xF) << 4);
        }
        for c in 0..4 {
            let sc0 = d * ls[2 * c] as f32;
            let mn0 = dmin * lm[2 * c] as f32;
            let sc1 = d * ls[2 * c + 1] as f32;
            let mn1 = dmin * lm[2 * c + 1] as f32;
            let is0 = if sc0 > 0.0 { 1.0 / sc0 } else { 0.0 };
            let is1 = if sc1 > 0.0 { 1.0 / sc1 } else { 0.0 };
            let x0 = &x[c * 64..c * 64 + 32];
            let x1 = &x[c * 64 + 32..c * 64 + 64];
            let q = &mut out[16 + c * 32..16 + c * 32 + 32];
            for l in 0..32 {
                let q0 = round_clamp((x0[l] + mn0) * is0, 15) as u8;
                let q1 = round_clamp((x1[l] + mn1) * is1, 15) as u8;
                q[l] = q0 | (q1 << 4);
            }
        }
        dst[b * 144..b * 144 + 144].copy_from_slice(&out);
    }
}

// ---- repacking ----------------------------------------------------------------------------------

/// Compute repacked GPU plane sizes for one expert (or dense matrix) of shape [K, M]:
/// returns (blk_row, es_q, es_s, es_h).
pub(crate) fn mat_plane_sizes(ty: u32, k: u32, m: u32, name: &str) -> (u32, u64, u64, u64) {
    let (blk_row, bq, bs, bh): (u32, u64, u64, u64);
    if ty == T_BF16 || ty == T_F16 {
        if !k.is_multiple_of(16) {
            die!("{name}: K={k} not divisible by 16");
        }
        blk_row = k / 16;
        (bq, bs, bh) = (32, 0, 0);
    } else {
        let qi = qtype(ty);
        if !k.is_multiple_of(qi.block_elems) {
            die!("{name}: K={k} not divisible by {} block", qi.name);
        }
        blk_row = k / qi.block_elems;
        (bq, bs, bh) = match ty {
            T_Q4_K => (144, 0, 0),
            T_Q5_K => (176, 0, 0),
            T_IQ4_NL => (18, 0, 0),
            T_IQ4_XS => (136, 0, 0),
            T_Q6_K => (212, 0, 0),
            T_Q8_0 => (32, 2, 0),
            T_Q5_0 => (16, 2, 4),
            T_Q2_0 => (16, 2, 0),
            T_Q2_K => (84, 0, 0),
            T_IQ1_S => (64, 2, 4),
            T_IQ1_M => (56, 0, 0),
            T_IQ2_XXS => (66, 0, 0),
            T_IQ2_XS => (74, 0, 0),
            T_IQ2_S => (82, 0, 0),
            T_IQ3_XXS => (98, 0, 0),
            T_IQ3_S => (110, 0, 0),
            T_NVFP4 => (36, 0, 0),
            _ => die!("{name}: weight type {} not supported", qi.name),
        };
    }
    let nb = m as u64 * blk_row as u64;
    (blk_row, nb * bq, nb * bs, nb * bh)
}

#[inline]
fn is_native_copy_type(ty: u32) -> bool {
    matches!(
        ty,
        T_BF16 | T_F16 | T_NVFP4 | T_Q4_K | T_Q5_K | T_IQ4_NL | T_IQ4_XS | T_Q2_K | T_IQ1_M | T_IQ2_XXS
            | T_IQ2_XS | T_IQ2_S | T_IQ3_XXS | T_IQ3_S
    )
}

pub(crate) fn is_raw_copy_type(ty: u32, raw_layout: bool) -> bool {
    is_native_copy_type(ty) || (ty == T_Q8_0 && raw_layout)
}

/// Repack one source block into global block index `g` of the destination planes.
///
/// # Safety
/// The destination planes must be valid for writes at block `g` for type `ty`.
unsafe fn repack_block(ty: u32, blk: &[u8], g: usize, dq: *mut u8, ds: *mut u8, dh: *mut u8) {
    unsafe {
        match ty {
            T_Q6_K => {
                ptr::copy_nonoverlapping(blk.as_ptr(), dq.add(g * 212), 210);
                ptr::write_bytes(dq.add(g * 212 + 210), 0, 2);
            }
            T_Q8_0 => {
                ptr::copy_nonoverlapping(blk.as_ptr(), ds.add(g * 2), 2);
                ptr::copy_nonoverlapping(blk.as_ptr().add(2), dq.add(g * 32), 32);
            }
            T_Q5_0 => {
                ptr::copy_nonoverlapping(blk.as_ptr(), ds.add(g * 2), 2);
                ptr::copy_nonoverlapping(blk.as_ptr().add(2), dh.add(g * 4), 4);
                ptr::copy_nonoverlapping(blk.as_ptr().add(6), dq.add(g * 16), 16);
            }
            T_Q2_0 => {
                repack_q2_0_block(blk.as_ptr(), dq.add(g * 16), ds.add(g * 2));
            }
            T_IQ1_S => {
                repack_iq1s_block(
                    blk,
                    std::slice::from_raw_parts_mut(dq.add(g * 64), 64),
                    std::slice::from_raw_parts_mut(ds.add(g * 2), 2),
                    std::slice::from_raw_parts_mut(dh.add(g * 4), 4),
                );
            }
            _ => {}
        }
    }
}

#[inline(always)]
fn transpose_q2_0_u32(mut x: u32) -> u32 {
    let t = (x ^ (x >> 6)) & 0x00cc_00cc;
    x ^= t ^ (t << 6);
    let t = (x ^ (x >> 12)) & 0x0000_f0f0;
    x ^= t ^ (t << 12);
    x
}

#[inline(always)]
unsafe fn repack_q2_0_block(src: *const u8, dq: *mut u8, ds: *mut u8) {
    unsafe {
        ptr::copy_nonoverlapping(src, ds, 2);
        let q_src = src.add(2);
        for wi in 0..4 {
            let src_w = u32::from_le(ptr::read_unaligned(q_src.add(wi * 4) as *const u32));
            ptr::write_unaligned(dq.add(wi * 4) as *mut u32, transpose_q2_0_u32(src_w).to_le());
        }
    }
}

#[inline]
unsafe fn repack_q2_0_contiguous(mut src: *const u8, blocks: usize, mut dq: *mut u8, mut ds: *mut u8) {
    unsafe {
        for _ in 0..blocks {
            repack_q2_0_block(src, dq, ds);
            src = src.add(18);
            dq = dq.add(16);
            ds = ds.add(2);
        }
    }
}

/// Repack rows [r0, r1) of a single expert e from tensor bytes `data` into destination plane pointers.
///
/// # Safety
/// Destination planes must cover the addressed rows; concurrent callers must use disjoint rows.
#[allow(clippy::too_many_arguments)]
unsafe fn repack_rows(
    t: &GgufTensor,
    data: &[u8],
    e: i64,
    r0: i64,
    r1: i64,
    dst_row0: i64,
    dst_m: i64,
    blk_row: u32,
    dq: *mut u8,
    ds: *mut u8,
    dh: *mut u8,
) {
    let ty = t.ty;
    let rows = t.ne[1];
    let src_row = row_bytes(ty, t.ne[0]);
    if is_native_copy_type(ty) {
        // 1:1 native layout: contiguous copy across rows [r0, r1)
        let so = (e * rows + r0) as usize * src_row;
        let n = (r1 - r0) as usize * src_row;
        unsafe {
            ptr::copy_nonoverlapping(data[so..so + n].as_ptr(), dq.add((e * dst_m + dst_row0 + r0) as usize * src_row), n);
        }
        return;
    }
    let bb = qtype(ty).block_bytes as usize;
    let nb = blk_row as i64;
    if ty == T_Q2_0 {
        let so = (e * rows + r0) as usize * src_row;
        let g0 = ((e * dst_m + dst_row0 + r0) * nb) as usize;
        let blocks = (r1 - r0) as usize * blk_row as usize;
        unsafe { repack_q2_0_contiguous(data.as_ptr().add(so), blocks, dq.add(g0 * 16), ds.add(g0 * 2)) };
        return;
    }
    for r in r0..r1 {
        let src = &data[(e * rows + r) as usize * src_row..][..src_row];
        let g0 = (e * dst_m + dst_row0 + r) * nb;
        for b in 0..nb {
            unsafe { repack_block(ty, &src[b as usize * bb..][..bb], (g0 + b) as usize, dq, ds, dh) };
        }
    }
}

/// Repack one complete expert from raw bytes into a single contiguous GPU slot.
///
/// # Safety
/// `exp_src` must be valid for `rows * row_bytes` bytes and the destination planes must cover one expert.
#[allow(clippy::too_many_arguments)]
unsafe fn repack_one_expert(
    ty: u32,
    ne0: i64,
    rows: i64,
    exp_src: *const u8,
    blk_row: u32,
    dq: *mut u8,
    ds: *mut u8,
    dh: *mut u8,
) {
    let src_row = row_bytes(ty, ne0);
    let src = unsafe { std::slice::from_raw_parts(exp_src, rows as usize * src_row) };
    if is_native_copy_type(ty) {
        unsafe { ptr::copy_nonoverlapping(src.as_ptr(), dq, src.len()) };
        return;
    }
    if ty == T_Q2_0 {
        unsafe { repack_q2_0_contiguous(exp_src, rows as usize * blk_row as usize, dq, ds) };
        return;
    }
    let bb = qtype(ty).block_bytes as usize;
    let nb = blk_row as usize;
    for r in 0..rows as usize {
        let row = &src[r * src_row..][..src_row];
        let g0 = r * nb;
        for b in 0..nb {
            unsafe { repack_block(ty, &row[b * bb..][..bb], g0 + b, dq, ds, dh) };
        }
    }
}

#[test]
fn q2_0_swar_transpose_matches_scalar() {
    for &src_w in &[0u32, 0xffff_ffff, 0x1234_5678, 0xdead_beef, 0x55aa_33cc, 0x0123_89ab, 0xfe01_7654] {
        let mut scalar = 0u32;
        for k in 0..16u32 {
            scalar |= ((src_w >> (2 * k)) & 3) << (8 * (k % 4) + 2 * (k / 4));
        }
        assert_eq!(transpose_q2_0_u32(src_w), scalar);
    }
}

#[test]
fn iq4_nl_resident_and_streamed_layout() {
    const ROW_BYTES: usize = 36 * 18;
    const EXP_BYTES: usize = 3 * ROW_BYTES;
    let t = GgufTensor {
        name: "ffn_down_exps.weight".into(),
        ty: T_IQ4_NL,
        ne: [1152, 3, 2, 1],
        n_dims: 3,
        offset: 0,
        file_offset: 0,
        nbytes: 2 * EXP_BYTES,
    };
    let (blk_row, es_q, es_s, es_h) = mat_plane_sizes(t.ty, 1152, 3, &t.name);
    assert_eq!((blk_row, es_q, es_s, es_h), (36, EXP_BYTES as u64, 0, 0));
    assert_eq!(expert_bytes(&t), EXP_BYTES);
    let m = GpuMat { ty: t.ty, blk_row, es_q, es_s, es_h, ..Default::default() };
    let src: Vec<u8> = (0..t.nbytes).map(|i| (i % 251) as u8).collect();
    let mut resident = vec![0; t.nbytes];
    let mut slot = vec![0; EXP_BYTES];
    let raw = is_raw_copy_type(m.ty, m.raw_layout);
    let job = make_job(0, EXP_BYTES, &t, &m, slot.as_mut_ptr(), raw, ptr::null());
    // SAFETY: both buffers cover expert 1 in their respective layouts. IQ4_NL has only a q plane.
    unsafe {
        repack_rows(&t, &src, 1, 0, 3, 0, 3, blk_row, resident.as_mut_ptr(), ptr::null_mut(), ptr::null_mut());
        run_job(&job, src[EXP_BYTES..].as_ptr());
    }
    assert!(resident[..EXP_BYTES].iter().all(|&v| v == 0));
    assert_eq!(&resident[EXP_BYTES..], &src[EXP_BYTES..]);
    assert_eq!(slot, &src[EXP_BYTES..]);
}

fn errno() -> i32 {
    std::io::Error::last_os_error().raw_os_error().unwrap_or(0)
}

fn errstr(e: i32) -> String {
    std::io::Error::from_raw_os_error(e).to_string()
}

/// Read one expert's raw bytes from SSD without polluting the OS page cache.
///
/// # Safety
/// `buf` must be valid for `cap` bytes (4096-aligned when `direct_io`).
unsafe fn read_expert_ssd(fd: i32, direct_io: bool, file_off: u64, nbytes: usize, buf: *mut u8, cap: usize) -> *const u8 {
    unsafe {
        if direct_io {
            let aoff = file_off & !4095u64;
            let lead = (file_off - aoff) as usize;
            let alen = (lead + nbytes + 4095) & !4095usize;
            if alen > cap {
                die!("moe stream: O_DIRECT read {alen} > scratch {cap}");
            }
            let mut got = 0usize;
            while got < lead + nbytes {
                let r = libc::pread(fd, buf.add(got) as *mut libc::c_void, alen - got, (aoff + got as u64) as libc::off_t);
                if r < 0 {
                    let e = errno();
                    if e == libc::EINTR {
                        continue;
                    }
                    die!("moe stream: O_DIRECT pread failed: {}", errstr(e));
                }
                if r == 0 {
                    die!("moe stream: unexpected EOF at offset {}", aoff + got as u64);
                }
                got += r as usize;
            }
            return buf.add(lead);
        }
        if nbytes > cap {
            die!("moe stream: pread {nbytes} > scratch {cap}");
        }
        let mut got = 0usize;
        while got < nbytes {
            let r = libc::pread(fd, buf.add(got) as *mut libc::c_void, nbytes - got, (file_off + got as u64) as libc::off_t);
            if r < 0 {
                let e = errno();
                if e == libc::EINTR {
                    continue;
                }
                die!("moe stream: pread failed: {}", errstr(e));
            }
            if r == 0 {
                die!("moe stream: unexpected EOF at offset {}", file_off + got as u64);
            }
            got += r as usize;
        }
        let aoff = file_off & !4095u64;
        let alen = ((file_off - aoff) as usize + nbytes + 4095) & !4095usize;
        libc::posix_fadvise(fd, aoff as libc::off_t, alen as libc::off_t, libc::POSIX_FADV_DONTNEED);
        buf
    }
}

// ---- io_uring ABI (linux/io_uring.h) ------------------------------------------------------------

#[repr(C)]
#[derive(Default)]
struct IoSqringOffsets {
    head: u32,
    tail: u32,
    ring_mask: u32,
    ring_entries: u32,
    flags: u32,
    dropped: u32,
    array: u32,
    resv1: u32,
    user_addr: u64,
}

#[repr(C)]
#[derive(Default)]
struct IoCqringOffsets {
    head: u32,
    tail: u32,
    ring_mask: u32,
    ring_entries: u32,
    overflow: u32,
    cqes: u32,
    flags: u32,
    resv1: u32,
    user_addr: u64,
}

#[repr(C)]
#[derive(Default)]
struct IoUringParams {
    sq_entries: u32,
    cq_entries: u32,
    flags: u32,
    sq_thread_cpu: u32,
    sq_thread_idle: u32,
    features: u32,
    wq_fd: u32,
    resv: [u32; 3],
    sq_off: IoSqringOffsets,
    cq_off: IoCqringOffsets,
}

#[repr(C)]
struct IoUringSqe {
    opcode: u8,
    flags: u8,
    ioprio: u16,
    fd: i32,
    off: u64,
    addr: u64,
    len: u32,
    rw_flags: u32,
    user_data: u64,
    buf_index: u16,
    personality: u16,
    splice_fd_in: i32,
    addr3: u64,
    pad: u64,
}

#[repr(C)]
struct IoUringCqe {
    user_data: u64,
    res: i32,
    flags: u32,
}

const _: () = assert!(size_of::<IoUringParams>() == 120);
const _: () = assert!(size_of::<IoUringSqe>() == 64);
const _: () = assert!(size_of::<IoUringCqe>() == 16);

const IORING_OP_READ: u8 = 22;
const IORING_FEAT_SINGLE_MMAP: u32 = 1;
const IORING_OFF_SQ_RING: libc::off_t = 0;
const IORING_OFF_CQ_RING: libc::off_t = 0x8000000;
const IORING_OFF_SQES: libc::off_t = 0x10000000;
const IORING_ENTER_GETEVENTS: u32 = 1;

// A short enter returns before waiting. Leave the SQ tail published and the CQ
// untouched, so retries submit only the suffix and keep the same completion target.
fn enter_pending(pending: &mut u32, mut enter: impl FnMut(u32) -> std::io::Result<u32>) -> std::io::Result<()> {
    loop {
        let consumed = match enter(*pending) {
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            result => result?,
        };
        // These rings have a single submitter and no SQPOLL. An empty SQ is
        // expected for a wait-only call, but not with published entries left.
        if consumed == 0 && *pending != 0 {
            return Err(std::io::Error::other("io_uring consumed no pending entries"));
        }
        *pending -= consumed;
        if *pending == 0 {
            return Ok(());
        }
    }
}

/// # Safety
/// The caller must publish the SQEs and keep their buffers live until completion.
unsafe fn uring_enter(rfd: i32, pending: &mut u32, min_complete: u32) -> std::io::Result<()> {
    let flags = if min_complete == 0 { 0 } else { IORING_ENTER_GETEVENTS };
    enter_pending(pending, |to_submit| {
        // SAFETY: the caller owns the ring and the submitted buffers.
        let ret = unsafe {
            libc::syscall(
                libc::SYS_io_uring_enter,
                rfd,
                to_submit,
                min_complete,
                flags,
                ptr::null::<libc::c_void>(),
                0usize,
            )
        };
        if ret < 0 { Err(std::io::Error::last_os_error()) } else { Ok(ret as u32) }
    })
}

/// Lightweight synchronous-batch Direct I/O row gatherer over Linux `io_uring` (with `pread` fallback).
/// Used by `qwen4exp` to read 16..128 random 4 KiB PLE N-gram rows per step in parallel without touching OS page cache.
pub(crate) struct DirectGather {
    fd: i32,
    direct: bool,
    rfd: i32,
    use_uring: bool,
    single_mmap: bool,
    sq_ptr: *mut u8,
    cq_ptr: *mut u8,
    sqes: *mut IoUringSqe,
    sq_sz: usize,
    cq_sz: usize,
    sqes_sz: usize,
    sq_tail: *const AtomicU32,
    sq_mask: u32,
    sq_arr: *mut u32,
    cq_head: *const AtomicU32,
    cq_tail: *const AtomicU32,
    cq_mask: u32,
    cqes: *const IoUringCqe,
    sq_tail_local: u32,
    buf: *mut u8,
    buf_bytes: usize,
    slot_bytes: usize,
    max_batch: usize,
}

// SAFETY: owned exclusively by Q4Engine on the inference thread.
unsafe impl Send for DirectGather {}

impl DirectGather {
    pub(crate) fn new(path: &str, direct_io: bool, max_row_bytes: usize) -> Option<Self> {
        let cpath = std::ffi::CString::new(path).ok()?;
        let flags = libc::O_RDONLY | if direct_io { libc::O_DIRECT } else { 0 };
        // SAFETY: NUL-terminated path
        let mut fd = unsafe { libc::open(cpath.as_ptr(), flags) };
        let mut direct = direct_io && fd >= 0;
        if fd < 0 && direct_io {
            // SAFETY: retry without O_DIRECT
            fd = unsafe { libc::open(cpath.as_ptr(), libc::O_RDONLY) };
            direct = false;
        }
        if fd < 0 {
            return None;
        }
        let slot_bytes = (max_row_bytes + 4096).next_multiple_of(4096);
        let max_batch = 128usize;
        let buf_bytes = max_batch * slot_bytes;
        let mut raw: *mut libc::c_void = ptr::null_mut();
        // SAFETY: 4096-byte aligned buffer for O_DIRECT
        if unsafe { libc::posix_memalign(&mut raw, 4096, buf_bytes) } != 0 || raw.is_null() {
            unsafe { libc::close(fd) };
            return None;
        }
        let mut g = Self {
            fd,
            direct,
            rfd: -1,
            use_uring: false,
            single_mmap: false,
            sq_ptr: ptr::null_mut(),
            cq_ptr: ptr::null_mut(),
            sqes: ptr::null_mut(),
            sq_sz: 0,
            cq_sz: 0,
            sqes_sz: 0,
            sq_tail: ptr::null(),
            sq_mask: 0,
            sq_arr: ptr::null_mut(),
            cq_head: ptr::null(),
            cq_tail: ptr::null(),
            cq_mask: 0,
            cqes: ptr::null(),
            sq_tail_local: 0,
            buf: raw as *mut u8,
            buf_bytes,
            slot_bytes,
            max_batch,
        };
        let mut p = IoUringParams::default();
        g.rfd = unsafe { libc::syscall(libc::SYS_io_uring_setup, max_batch as u32, &mut p as *mut IoUringParams) } as i32;
        if g.rfd >= 0 {
            unsafe {
                let rfd = g.rfd;
                let map = |sz: usize, off: libc::off_t| {
                    libc::mmap(
                        ptr::null_mut(),
                        sz,
                        libc::PROT_READ | libc::PROT_WRITE,
                        libc::MAP_SHARED | libc::MAP_POPULATE,
                        rfd,
                        off,
                    ) as *mut u8
                };
                g.single_mmap = (p.features & IORING_FEAT_SINGLE_MMAP) != 0;
                g.sq_sz = p.sq_off.array as usize + p.sq_entries as usize * 4;
                g.cq_sz = p.cq_off.cqes as usize + p.cq_entries as usize * size_of::<IoUringCqe>();
                if g.single_mmap {
                    let m = g.sq_sz.max(g.cq_sz);
                    g.sq_sz = m;
                    g.cq_sz = m;
                }
                g.sq_ptr = map(g.sq_sz, IORING_OFF_SQ_RING);
                g.cq_ptr = if g.single_mmap { g.sq_ptr } else { map(g.cq_sz, IORING_OFF_CQ_RING) };
                g.sqes_sz = p.sq_entries as usize * size_of::<IoUringSqe>();
                g.sqes = map(g.sqes_sz, IORING_OFF_SQES) as *mut IoUringSqe;
                let failed = libc::MAP_FAILED as *mut u8;
                if g.sq_ptr != failed && g.cq_ptr != failed && g.sqes as *mut u8 != failed {
                    g.sq_tail = g.sq_ptr.add(p.sq_off.tail as usize) as *const AtomicU32;
                    g.sq_mask = *(g.sq_ptr.add(p.sq_off.ring_mask as usize) as *const u32);
                    g.sq_arr = g.sq_ptr.add(p.sq_off.array as usize) as *mut u32;
                    g.cq_head = g.cq_ptr.add(p.cq_off.head as usize) as *const AtomicU32;
                    g.cq_tail = g.cq_ptr.add(p.cq_off.tail as usize) as *const AtomicU32;
                    g.cq_mask = *(g.cq_ptr.add(p.cq_off.ring_mask as usize) as *const u32);
                    g.cqes = g.cq_ptr.add(p.cq_off.cqes as usize) as *const IoUringCqe;
                    g.sq_tail_local = (*g.sq_tail).load(Ordering::Relaxed);
                    g.use_uring = true;
                }
            }
        }
        Some(g)
    }

    /// Read `offsets.len()` rows of `row_len` bytes in parallel batches and invoke `on_row(idx, slice)`.
    /// Consecutive offsets landing inside the previous aligned read share that page read.
    pub(crate) fn read_rows(&mut self, offsets: &[u64], row_len: usize, mut on_row: impl FnMut(usize, &[u8])) {
        let mut slots = [(0usize, 0u64, 0usize); 128]; // first row, aligned offset, bytes read
        let mut pos = 0usize;
        while pos < offsets.len() {
            let mut n_sqe = 0usize;
            while pos < offsets.len() && n_sqe < self.max_batch {
                let off = offsets[pos];
                let aoff = if self.direct { off & !4095 } else { off };
                let head = (off - aoff) as usize;
                let alen = if self.direct { (head + row_len).next_multiple_of(4096) } else { row_len };
                let slot = n_sqe;
                n_sqe += 1;
                slots[slot] = (pos, aoff, 0);
                let last = aoff + (alen - row_len) as u64;
                pos += 1;
                while pos < offsets.len() && (aoff..=last).contains(&offsets[pos]) {
                    pos += 1;
                }
                if self.use_uring {
                    let idx = (self.sq_tail_local & self.sq_mask) as usize;
                    // SAFETY: valid sqe slot and aligned scratch buffer
                    unsafe {
                        let sqe = &mut *self.sqes.add(idx);
                        ptr::write_bytes(sqe, 0, 1);
                        sqe.opcode = IORING_OP_READ;
                        sqe.fd = self.fd;
                        sqe.off = aoff;
                        sqe.addr = self.buf.add(slot * self.slot_bytes) as u64;
                        sqe.len = alen as u32;
                        sqe.user_data = slot as u64;
                        *self.sq_arr.add(idx) = idx as u32;
                    }
                    self.sq_tail_local = self.sq_tail_local.wrapping_add(1);
                } else {
                    let dst = unsafe { self.buf.add(slot * self.slot_bytes) };
                    let r = unsafe { libc::pread(self.fd, dst as *mut libc::c_void, alen, aoff as libc::off_t) };
                    if r < (head + row_len) as isize {
                        die!("ple: pread failed at offset {off}");
                    }
                    slots[slot].2 = r as usize;
                }
            }
            if self.use_uring {
                unsafe {
                    (*self.sq_tail).store(self.sq_tail_local, Ordering::Release);
                    let mut done = 0usize;
                    let mut pending = n_sqe as u32;
                    while done < n_sqe {
                        if let Err(e) = uring_enter(self.rfd, &mut pending, (n_sqe - done) as u32) {
                            die!("ple: io_uring_enter failed: {e}");
                        }
                        let mut head = (*self.cq_head).load(Ordering::Relaxed);
                        let tail = (*self.cq_tail).load(Ordering::Acquire);
                        while head != tail {
                            let cqe = &*self.cqes.add((head & self.cq_mask) as usize);
                            if cqe.res < 0 {
                                die!("ple: io_uring read failed: {}", errstr(-cqe.res));
                            }
                            slots[cqe.user_data as usize].2 = cqe.res as usize;
                            head = head.wrapping_add(1);
                            done += 1;
                        }
                        (*self.cq_head).store(head, Ordering::Release);
                    }
                }
            }
            for (slot, &(start, base, bytes)) in slots[..n_sqe].iter().enumerate() {
                let end = if slot + 1 < n_sqe { slots[slot + 1].0 } else { pos };
                for (j, &off) in offsets[start..end].iter().enumerate() {
                    let head = (off - base) as usize;
                    if head + row_len > bytes {
                        die!("ple: short read at offset {off}");
                    }
                    // SAFETY: the completed read covers this row, including a partial last page.
                    let slice = unsafe { std::slice::from_raw_parts(self.buf.add(slot * self.slot_bytes + head), row_len) };
                    on_row(start + j, slice);
                }
            }
        }
    }
}

#[cfg(test)]
mod gather_tests {
    use super::{DirectGather, enter_pending};
    use std::io::{ErrorKind, Write};

    #[test]
    fn short_submissions_and_interrupts_complete_each_row_once() {
        let mut rows = [0u8; 5];
        let mut pending = rows.len() as u32;
        let mut replies = [Ok(2), Err(ErrorKind::Interrupted), Ok(1), Ok(2)].into_iter();
        enter_pending(&mut pending, |to_submit| {
            let start = rows.len() - to_submit as usize;
            let consumed = replies.next().unwrap()?;
            for row in &mut rows[start..start + consumed as usize] {
                *row += 1;
            }
            Ok(consumed)
        })
        .unwrap();
        assert_eq!(pending, 0);
        assert_eq!(rows, [1; 5]);
    }

    #[test]
    fn interrupted_wait_retries_without_resubmitting_rows() {
        let mut pending = 0;
        let mut replies = [Err(ErrorKind::Interrupted), Ok(0)].into_iter();
        enter_pending(&mut pending, |to_submit| {
            assert_eq!(to_submit, 0);
            Ok(replies.next().unwrap()?)
        })
        .unwrap();
        assert_eq!(replies.len(), 0);
    }

    #[test]
    fn stalled_submission_reports_the_unconsumed_suffix() {
        let mut pending = 3;
        let mut replies = [1, 0].into_iter();
        let result = enter_pending(&mut pending, |_| Ok(replies.next().unwrap()));
        assert!(result.is_err());
        assert_eq!(pending, 2);
    }

    #[test]
    fn page_crossing_and_partial_final_page_preserve_row_order() {
        let path = std::env::temp_dir().join(format!("inkling-gather-{}", std::process::id()));
        let mut file = std::fs::File::create_new(&path).unwrap();
        let data: Vec<_> = (0..(4096 * 130 + 177)).map(|i| (i % 251) as u8).collect();
        file.write_all(&data).unwrap();
        drop(file);
        let mut direct = DirectGather::new(path.to_str().unwrap(), true, 136).unwrap();
        let mut buffered = DirectGather::new(path.to_str().unwrap(), false, 136).unwrap();
        std::fs::remove_file(path).unwrap();
        let mut offsets = vec![0, 136, 4080, 4288];
        offsets.extend((2..130).map(|i| i * 4096 + 8));
        offsets.push((data.len() - 136) as u64);
        for reader in [&mut direct, &mut buffered] {
            let mut next = 0;
            reader.read_rows(&offsets, 136, |i, row| {
                assert_eq!(i, next);
                let off = offsets[i] as usize;
                assert_eq!(row, &data[off..off + 136]);
                next += 1;
            });
            assert_eq!(next, offsets.len());
        }
    }
}

impl Drop for DirectGather {
    fn drop(&mut self) {
        unsafe {
            if !self.sqes.is_null() && self.sqes as *mut u8 != libc::MAP_FAILED as *mut u8 {
                libc::munmap(self.sqes as *mut libc::c_void, self.sqes_sz);
            }
            if !self.cq_ptr.is_null() && self.cq_ptr != self.sq_ptr && self.cq_ptr != libc::MAP_FAILED as *mut u8 {
                libc::munmap(self.cq_ptr as *mut libc::c_void, self.cq_sz);
            }
            if !self.sq_ptr.is_null() && self.sq_ptr != libc::MAP_FAILED as *mut u8 {
                libc::munmap(self.sq_ptr as *mut libc::c_void, self.sq_sz);
            }
            if self.rfd >= 0 {
                libc::close(self.rfd);
            }
            if self.fd >= 0 {
                libc::close(self.fd);
            }
            if !self.buf.is_null() {
                let _ = self.buf_bytes;
                libc::free(self.buf as *mut libc::c_void);
            }
        }
    }
}

// ---- async SSD reader ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
pub(crate) struct IoJob {
    pub(crate) file_off: u64,
    pub(crate) nbytes: usize,
    pub(crate) ty: u32,
    pub(crate) ne0: i64,
    pub(crate) rows: i64,
    pub(crate) blk_row: u32,
    pub(crate) dst_q: *mut u8,
    pub(crate) dst_s: *mut u8,
    pub(crate) dst_h: *mut u8,
    pub(crate) raw_copy: bool,
    pub(crate) pending_counter: *const AtomicI32,
}

// SAFETY: destinations are host-mapped GPU slots kept alive (and drained) by the owning Model.
unsafe impl Send for IoJob {}
unsafe impl Sync for IoJob {}

const EMPTY_JOB: IoJob = IoJob {
    file_off: 0,
    nbytes: 0,
    ty: 0,
    ne0: 0,
    rows: 0,
    blk_row: 0,
    dst_q: ptr::null_mut(),
    dst_s: ptr::null_mut(),
    dst_h: ptr::null_mut(),
    raw_copy: false,
    pending_counter: ptr::null(),
};

/// Copy or repack a fully read expert, then release its pending counter.
///
/// # Safety
/// `raw` must hold `j.nbytes` bytes and `j`'s destinations must be valid.
unsafe fn run_job(j: &IoJob, raw: *const u8) {
    unsafe {
        if j.raw_copy {
            ptr::copy_nonoverlapping(raw, j.dst_q, j.nbytes);
        } else {
            repack_one_expert(j.ty, j.ne0, j.rows, raw, j.blk_row, j.dst_q, j.dst_s, j.dst_h);
        }
        if !j.pending_counter.is_null() {
            (*j.pending_counter).fetch_sub(1, Ordering::Release);
        }
    }
}

#[derive(Clone, Copy)]
struct CopyTask {
    job: IoJob,
    raw: *const u8,
    buf_idx: i32,
}

struct CopyState {
    stop: bool,
    ring: [CopyTask; 64],
    head: i32,
    tail: i32,
    pending: i32,
    freed_bufs: Vec<i32>,
}
// SAFETY: see IoJob.
unsafe impl Send for CopyState {}

struct CopyShared {
    mu: Mutex<CopyState>,
    cv: Condvar,
    done_cv: Condvar,
}

fn copy_worker_loop(cs: Arc<CopyShared>) {
    loop {
        let t = {
            let g = cs.mu.lock().unwrap();
            let mut g = cs.cv.wait_while(g, |s| !s.stop && s.head == s.tail).unwrap();
            if g.stop {
                return;
            }
            let t = g.ring[(g.head & 63) as usize];
            g.head += 1;
            t
        };
        unsafe { run_job(&t.job, t.raw) };
        let mut g = cs.mu.lock().unwrap();
        if t.buf_idx >= 0 {
            g.freed_bufs.push(t.buf_idx);
        }
        g.pending -= 1;
        cs.done_cv.notify_all();
    }
}

struct PoolState {
    stop: bool,
    jobs: *const IoJob,
    n: i32,
    pending: i32,
    gen_: u64,
    io: [f64; 16],
    rep: [f64; 16],
}
// SAFETY: `jobs` points at the caller's array, alive while run_batch_fallback blocks.
unsafe impl Send for PoolState {}

struct PoolShared {
    mu: Mutex<PoolState>,
    cv_work: Condvar,
    cv_done: Condvar,
    next: AtomicI32,
    fd: i32,
    direct_io: bool,
    buf_bytes: usize,
    bufs: Vec<SendPtr>,
}

fn pool_worker_loop(ps: Arc<PoolShared>, tid: usize) {
    let mut my_gen = 0u64;
    loop {
        let (jobs, n) = {
            let g = ps.mu.lock().unwrap();
            let g = ps.cv_work.wait_while(g, |s| !s.stop && s.gen_ == my_gen).unwrap();
            if g.stop {
                return;
            }
            my_gen = g.gen_;
            (g.jobs, g.n)
        };
        let (mut t_io, mut t_rep) = (0.0f64, 0.0f64);
        let sbuf = ps.bufs[tid].get();
        loop {
            let idx = ps.next.fetch_add(1, Ordering::Relaxed);
            if idx >= n {
                break;
            }
            let j = unsafe { &*jobs.add(idx as usize) };
            let s0 = now_s();
            let raw = unsafe { read_expert_ssd(ps.fd, ps.direct_io, j.file_off, j.nbytes, sbuf, ps.buf_bytes) };
            let s1 = now_s();
            unsafe { run_job(j, raw) };
            let s2 = now_s();
            t_io += s1 - s0;
            t_rep += s2 - s1;
        }
        let mut g = ps.mu.lock().unwrap();
        g.io[tid] = t_io;
        g.rep[tid] = t_rep;
        g.pending -= 1;
        if g.pending == 0 {
            ps.cv_done.notify_one();
        }
    }
}

#[derive(Clone, Copy)]
struct Inflight {
    job: IoJob,
    buf_idx: i32,
    aoff: u64,
    lead: usize,
    alen: usize,
    done: usize,
    dst: *mut u8,
}

const MAX_QD: usize = 32;

/// Persistent async SSD reader: Linux io_uring + O_DIRECT at deep queue depth (QD=12..32),
/// overlapping CPU copy/repack with remaining in-flight NVMe reads as each CQE completes.
/// Falls back cleanly to a persistent worker pool if io_uring_setup is unavailable.
pub(crate) struct UringReader {
    fd: i32,
    direct_io: bool,
    pub(crate) use_uring: bool,
    rfd: i32,
    sq_ptr: *mut u8,
    cq_ptr: *mut u8,
    sq_sz: usize,
    cq_sz: usize,
    single_mmap: bool,
    sqes: *mut IoUringSqe,
    sqes_sz: usize,
    sq_tail: *const AtomicU32,
    sq_mask: u32,
    sq_arr: *mut u32,
    cq_head: *const AtomicU32,
    cq_tail: *const AtomicU32,
    cq_mask: u32,
    cqes: *const IoUringCqe,

    buf_bytes: usize,
    bufs: Vec<SendPtr>, // 4096-aligned staging buffers

    // Persistent io_uring async state (single-threaded owner: inference thread)
    inf: [Inflight; MAX_QD],
    free_inf: Vec<i32>,
    free_buf: Vec<i32>,
    io_inflight: i32,
    pending_sub: u32,
    sq_tail_local: u32,
    demand_q: VecDeque<IoJob>,   // high priority: always submitted ahead of prefetch_q
    prefetch_q: VecDeque<IoJob>, // low priority: speculative look-ahead reads

    copy: Arc<CopyShared>,
    copy_workers: Vec<JoinHandle<()>>,

    // Persistent worker-pool fallback (only spawned if io_uring_setup fails)
    pool: Option<Arc<PoolShared>>,
    workers: Vec<JoinHandle<()>>,
}

// SAFETY: owned and driven by the inference thread; raw pointers reference its own mappings.
unsafe impl Send for UringReader {}
unsafe impl Sync for UringReader {}

impl UringReader {
    pub(crate) fn new(fd: i32, direct_io: bool, max_exp_bytes: usize) -> Box<Self> {
        let buf_bytes = (max_exp_bytes + 8192 + 4095) & !4095usize;
        // Keep staging pool <= 128 MiB while maintaining deep QD=12..32
        let n_bufs = ((128usize << 20) / buf_bytes.max(4096)).clamp(12, MAX_QD);
        let mut bufs = Vec::with_capacity(n_bufs);
        for _ in 0..n_bufs {
            let mut p: *mut libc::c_void = ptr::null_mut();
            if unsafe { libc::posix_memalign(&mut p, 4096, buf_bytes) } != 0 || p.is_null() {
                die!("moe stream: aligned staging alloc failed");
            }
            unsafe { ptr::write_bytes(p as *mut u8, 0, buf_bytes) }; // pre-fault staging pages once
            bufs.push(SendPtr(p as *mut u8));
        }
        let empty_inf = Inflight { job: EMPTY_JOB, buf_idx: -1, aoff: 0, lead: 0, alen: 0, done: 0, dst: ptr::null_mut() };
        let empty_task = CopyTask { job: EMPTY_JOB, raw: ptr::null(), buf_idx: -1 };
        let mut r = Box::new(Self {
            fd,
            direct_io,
            use_uring: false,
            rfd: -1,
            sq_ptr: ptr::null_mut(),
            cq_ptr: ptr::null_mut(),
            sq_sz: 0,
            cq_sz: 0,
            single_mmap: false,
            sqes: ptr::null_mut(),
            sqes_sz: 0,
            sq_tail: ptr::null(),
            sq_mask: 0,
            sq_arr: ptr::null_mut(),
            cq_head: ptr::null(),
            cq_tail: ptr::null(),
            cq_mask: 0,
            cqes: ptr::null(),
            buf_bytes,
            bufs,
            inf: [empty_inf; MAX_QD],
            free_inf: (0..MAX_QD as i32).rev().collect(),
            free_buf: (0..n_bufs as i32).rev().collect(),
            io_inflight: 0,
            pending_sub: 0,
            sq_tail_local: 0,
            demand_q: VecDeque::new(),
            prefetch_q: VecDeque::new(),
            copy: Arc::new(CopyShared {
                mu: Mutex::new(CopyState {
                    stop: false,
                    ring: [empty_task; 64],
                    head: 0,
                    tail: 0,
                    pending: 0,
                    freed_bufs: Vec::with_capacity(MAX_QD),
                }),
                cv: Condvar::new(),
                done_cv: Condvar::new(),
            }),
            copy_workers: Vec::new(),
            pool: None,
            workers: Vec::new(),
        });

        let mut p = IoUringParams::default();
        r.rfd = unsafe { libc::syscall(libc::SYS_io_uring_setup, 128u32, &mut p as *mut IoUringParams) } as i32;
        if r.rfd >= 0 {
            unsafe {
                let rfd = r.rfd;
                let map = |sz: usize, off: libc::off_t| {
                    libc::mmap(
                        ptr::null_mut(),
                        sz,
                        libc::PROT_READ | libc::PROT_WRITE,
                        libc::MAP_SHARED | libc::MAP_POPULATE,
                        rfd,
                        off,
                    ) as *mut u8
                };
                r.single_mmap = (p.features & IORING_FEAT_SINGLE_MMAP) != 0;
                r.sq_sz = p.sq_off.array as usize + p.sq_entries as usize * 4;
                r.cq_sz = p.cq_off.cqes as usize + p.cq_entries as usize * size_of::<IoUringCqe>();
                if r.single_mmap {
                    let m = r.sq_sz.max(r.cq_sz);
                    r.sq_sz = m;
                    r.cq_sz = m;
                }
                r.sq_ptr = map(r.sq_sz, IORING_OFF_SQ_RING);
                r.cq_ptr = if r.single_mmap { r.sq_ptr } else { map(r.cq_sz, IORING_OFF_CQ_RING) };
                r.sqes_sz = p.sq_entries as usize * size_of::<IoUringSqe>();
                r.sqes = map(r.sqes_sz, IORING_OFF_SQES) as *mut IoUringSqe;
                let failed = libc::MAP_FAILED as *mut u8;
                if r.sq_ptr != failed && r.cq_ptr != failed && r.sqes as *mut u8 != failed {
                    r.sq_tail = r.sq_ptr.add(p.sq_off.tail as usize) as *const AtomicU32;
                    r.sq_mask = *(r.sq_ptr.add(p.sq_off.ring_mask as usize) as *const u32);
                    r.sq_arr = r.sq_ptr.add(p.sq_off.array as usize) as *mut u32;
                    r.cq_head = r.cq_ptr.add(p.cq_off.head as usize) as *const AtomicU32;
                    r.cq_tail = r.cq_ptr.add(p.cq_off.tail as usize) as *const AtomicU32;
                    r.cq_mask = *(r.cq_ptr.add(p.cq_off.ring_mask as usize) as *const u32);
                    r.cqes = r.cq_ptr.add(p.cq_off.cqes as usize) as *const IoUringCqe;
                    r.sq_tail_local = (*r.sq_tail).load(Ordering::Relaxed);
                    r.use_uring = true;
                    let ncw = (hw_threads() / 2).clamp(2, 4);
                    for _ in 0..ncw {
                        let cs = r.copy.clone();
                        r.copy_workers.push(std::thread::spawn(move || copy_worker_loop(cs)));
                    }
                    return r;
                }
            }
            r.cleanup_uring();
        }

        // Fallback: persistent worker threads (no per-miss thread spawn)
        let nw = hw_threads().clamp(2, 8.min(n_bufs));
        let ps = Arc::new(PoolShared {
            mu: Mutex::new(PoolState {
                stop: false,
                jobs: ptr::null(),
                n: 0,
                pending: 0,
                gen_: 0,
                io: [0.0; 16],
                rep: [0.0; 16],
            }),
            cv_work: Condvar::new(),
            cv_done: Condvar::new(),
            next: AtomicI32::new(0),
            fd,
            direct_io,
            buf_bytes,
            bufs: r.bufs.clone(),
        });
        for tid in 0..nw {
            let ps = ps.clone();
            r.workers.push(std::thread::spawn(move || pool_worker_loop(ps, tid)));
        }
        r.pool = Some(ps);
        r
    }

    fn cleanup_uring(&mut self) {
        let failed = libc::MAP_FAILED as *mut u8;
        unsafe {
            if !self.sqes.is_null() && self.sqes as *mut u8 != failed {
                libc::munmap(self.sqes as *mut libc::c_void, self.sqes_sz);
            }
            if !self.cq_ptr.is_null() && self.cq_ptr != failed && !self.single_mmap {
                libc::munmap(self.cq_ptr as *mut libc::c_void, self.cq_sz);
            }
            if !self.sq_ptr.is_null() && self.sq_ptr != failed {
                libc::munmap(self.sq_ptr as *mut libc::c_void, self.sq_sz);
            }
            if self.rfd >= 0 {
                libc::close(self.rfd);
            }
        }
        self.sqes = ptr::null_mut();
        self.sq_ptr = ptr::null_mut();
        self.cq_ptr = ptr::null_mut();
        self.rfd = -1;
        self.use_uring = false;
    }

    fn push_sqe(&mut self, slot: usize, off: u64, addr: *mut u8, len: usize) {
        let idx = self.sq_tail_local & self.sq_mask;
        unsafe {
            let sqe = self.sqes.add(idx as usize);
            ptr::write_bytes(sqe, 0, 1);
            (*sqe).opcode = IORING_OP_READ;
            (*sqe).fd = self.fd;
            (*sqe).off = off;
            (*sqe).addr = addr as u64;
            (*sqe).len = len as u32;
            (*sqe).user_data = slot as u64;
            *self.sq_arr.add(idx as usize) = idx;
        }
        self.sq_tail_local = self.sq_tail_local.wrapping_add(1);
        self.pending_sub += 1;
    }

    fn reclaim_bufs(&mut self) {
        let mut g = self.copy.mu.lock().unwrap();
        while let Some(b) = g.freed_bufs.pop() {
            self.free_buf.push(b);
        }
    }

    fn reap_cqes(&mut self) {
        let cq_head = unsafe { &*self.cq_head };
        let cq_tail = unsafe { &*self.cq_tail };
        let mut h = cq_head.load(Ordering::Relaxed);
        let t = cq_tail.load(Ordering::Acquire);
        if h == t {
            return;
        }
        let mut enqueued_copies = 0;
        while h != t {
            let cqe = unsafe { &*self.cqes.add((h & self.cq_mask) as usize) };
            let s = cqe.user_data as usize;
            let res = cqe.res;
            h = h.wrapping_add(1);
            if res < 0 {
                die!("moe stream: io_uring read failed: {}", errstr(-res));
            }
            if res == 0 {
                die!("moe stream: io_uring unexpected EOF");
            }
            self.inf[s].done += res as usize;
            let f = self.inf[s];
            if f.done < f.lead + f.job.nbytes {
                self.push_sqe(s, f.aoff + f.done as u64, unsafe { f.dst.add(f.done) }, f.alen - f.done);
                continue;
            }
            if !self.direct_io {
                let pa = f.job.file_off & !4095u64;
                let pl = ((f.job.file_off - pa) as usize + f.job.nbytes + 4095) & !4095usize;
                unsafe { libc::posix_fadvise(self.fd, pa as libc::off_t, pl as libc::off_t, libc::POSIX_FADV_DONTNEED) };
            }
            {
                let mut g = self.copy.mu.lock().unwrap();
                let ti = (g.tail & 63) as usize;
                g.ring[ti] = CopyTask { job: f.job, raw: unsafe { f.dst.add(f.lead) }, buf_idx: f.buf_idx };
                g.tail += 1;
                g.pending += 1;
                enqueued_copies += 1;
            }
            self.inf[s].buf_idx = -1;
            self.free_inf.push(s as i32);
            self.io_inflight -= 1;
        }
        cq_head.store(h, Ordering::Release);
        if enqueued_copies == 1 {
            self.copy.cv.notify_one();
        } else if enqueued_copies > 1 {
            self.copy.cv.notify_all();
        }
    }

    fn fill_sqes(&mut self) {
        self.reclaim_bufs();
        while !self.free_inf.is_empty()
            && !self.free_buf.is_empty()
            && (!self.demand_q.is_empty() || !self.prefetch_q.is_empty())
        {
            let j = match self.demand_q.pop_front() {
                Some(j) => j,
                None => self.prefetch_q.pop_front().unwrap(),
            };
            let s = self.free_inf.pop().unwrap() as usize;
            let buf_idx = self.free_buf.pop().unwrap();
            let dst = self.bufs[buf_idx as usize].get();
            let (aoff, lead, alen) = if self.direct_io {
                let aoff = j.file_off & !4095u64;
                let lead = (j.file_off - aoff) as usize;
                (aoff, lead, (lead + j.nbytes + 4095) & !4095usize)
            } else {
                (j.file_off, 0, j.nbytes)
            };
            if alen > self.buf_bytes {
                die!("moe stream: io_uring read {alen} > buf {}", self.buf_bytes);
            }
            self.inf[s] = Inflight { job: j, buf_idx, aoff, lead, alen, done: 0, dst };
            self.push_sqe(s, aoff, dst, alen);
            self.io_inflight += 1;
        }
    }

    fn flush_sqes_nonblock(&mut self) {
        if self.pending_sub != 0 {
            self.enter(0, "submit");
        }
    }

    fn enter(&mut self, min_complete: u32, what: &str) {
        if self.pending_sub != 0 {
            // SAFETY: the inference thread is the only writer of this mapped SQ tail.
            unsafe { (*self.sq_tail).store(self.sq_tail_local, Ordering::Release) };
        }
        // SAFETY: the inflight slots retain their staging buffers until reap_cqes.
        if let Err(e) = unsafe { uring_enter(self.rfd, &mut self.pending_sub, min_complete) } {
            die!("moe stream: io_uring_enter {what} failed: {e}");
        }
    }

    pub(crate) fn poll(&mut self) {
        if !self.use_uring {
            return;
        }
        self.reap_cqes();
        self.fill_sqes();
        self.flush_sqes_nonblock();
    }

    fn has_active_io(&self) -> bool {
        self.use_uring && (self.io_inflight > 0 || !self.demand_q.is_empty() || !self.prefetch_q.is_empty())
    }

    pub(crate) fn enqueue(&mut self, jobs: &[IoJob], is_prefetch: bool) {
        if jobs.is_empty() || !self.use_uring {
            return;
        }
        let q = if is_prefetch { &mut self.prefetch_q } else { &mut self.demand_q };
        q.extend(jobs.iter().copied());
        self.poll();
    }

    pub(crate) fn wait_for(&mut self, counters: &[*const AtomicI32], out_io_s: &mut f64, out_repack_s: &mut f64) {
        if counters.is_empty() || !self.use_uring {
            return;
        }
        let is_target = |c: *const AtomicI32| counters.contains(&c);
        // Promote any matching queued prefetches ahead of remaining prefetches
        if !self.prefetch_q.is_empty() {
            let mut keep = VecDeque::new();
            while let Some(j) = self.prefetch_q.pop_front() {
                if is_target(j.pending_counter) {
                    self.demand_q.push_front(j);
                } else {
                    keep.push_back(j);
                }
            }
            self.prefetch_q = keep;
        }
        let all_done = || counters.iter().all(|&c| unsafe { (*c).load(Ordering::Acquire) } <= 0);
        loop {
            self.reap_cqes();
            self.fill_sqes();
            if all_done() {
                self.flush_sqes_nonblock();
                return;
            }
            let target_in_io = !self.demand_q.is_empty()
                || self.inf.iter().any(|f| f.buf_idx >= 0 && is_target(f.job.pending_counter));
            if self.io_inflight > 0 && target_in_io {
                let t_enter = now_s();
                self.enter(1, "wait");
                *out_io_s += now_s() - t_enter;
            } else {
                self.flush_sqes_nonblock();
                let tw0 = now_s();
                let g = self.copy.mu.lock().unwrap();
                let _g = self
                    .copy
                    .done_cv
                    .wait_while(g, |s| !(!s.freed_bufs.is_empty() || s.pending == 0 || all_done()))
                    .unwrap();
                *out_repack_s += now_s() - tw0;
            }
        }
    }

    pub(crate) fn drain_all(&mut self) {
        if !self.use_uring {
            return;
        }
        loop {
            self.reap_cqes();
            self.fill_sqes();
            if self.io_inflight > 0 {
                self.enter(1, "drain");
                continue;
            }
            self.flush_sqes_nonblock();
            let g = self.copy.mu.lock().unwrap();
            if g.pending == 0 && self.demand_q.is_empty() && self.prefetch_q.is_empty() {
                return;
            }
            let _g = self.copy.done_cv.wait_while(g, |s| !(!s.freed_bufs.is_empty() || s.pending == 0)).unwrap();
        }
    }

    pub(crate) fn run_batch_fallback(&mut self, jobs: &[IoJob], out_io_s: &mut f64, out_repack_s: &mut f64) {
        if jobs.is_empty() {
            return;
        }
        let ps = self.pool.as_ref().unwrap();
        {
            let mut g = ps.mu.lock().unwrap();
            g.jobs = jobs.as_ptr();
            g.n = jobs.len() as i32;
            ps.next.store(0, Ordering::Relaxed);
            g.pending = self.workers.len() as i32;
            g.gen_ += 1;
        }
        ps.cv_work.notify_all();
        let g = ps.mu.lock().unwrap();
        let g = ps.cv_done.wait_while(g, |s| s.pending != 0).unwrap();
        let nw = self.workers.len().min(jobs.len()).max(1) as f64;
        let (mut sio, mut srep) = (0.0f64, 0.0f64);
        for i in 0..self.workers.len() {
            sio += g.io[i];
            srep += g.rep[i];
        }
        *out_io_s += sio / nw;
        *out_repack_s += srep / nw;
    }
}

impl Drop for UringReader {
    fn drop(&mut self) {
        if self.use_uring {
            self.drain_all();
        }
        if !self.copy_workers.is_empty() {
            self.copy.mu.lock().unwrap().stop = true;
            self.copy.cv.notify_all();
            for t in self.copy_workers.drain(..) {
                let _ = t.join();
            }
        }
        if let Some(ps) = &self.pool {
            ps.mu.lock().unwrap().stop = true;
            ps.cv_work.notify_all();
            for t in self.workers.drain(..) {
                let _ = t.join();
            }
        }
        self.cleanup_uring();
        for p in &self.bufs {
            unsafe { libc::free(p.get() as *mut libc::c_void) };
        }
    }
}

// ---- GPU allocation -----------------------------------------------------------------------------

pub(crate) struct Chunk {
    buf: VkBuffer,
    used: usize,
}

/// Bump allocator over a pool of large Vulkan buffers.
pub(crate) struct Allocator<'a> {
    vk: &'a Arc<VkContext>,
    pool: &'a mut Vec<Chunk>,
    gpu_bytes: &'a mut usize,
    label: &'static str,
    pub(crate) min_chunk: usize,
}

impl Allocator<'_> {
    pub(crate) fn alloc(&mut self, bytes: usize) -> (u64, *mut u8) {
        let bytes = align256(bytes);
        if bytes > CHUNK_BYTES {
            die!("tensor of {bytes} bytes exceeds chunk size");
        }
        if self.pool.last().is_none_or(|c| c.used + bytes > c.buf.size) {
            let csz = bytes.max(self.min_chunk);
            self.pool.push(Chunk { buf: self.vk.alloc(csz, self.label, false), used: 0 });
        }
        let c = self.pool.last_mut().unwrap();
        let a = (c.buf.addr + c.used as u64, unsafe { c.buf.host.add(c.used) });
        c.used += bytes;
        *self.gpu_bytes += bytes;
        a
    }

    pub(crate) fn upload_f32(&mut self, file: &GgufFile, t: &GgufTensor) -> u64 {
        if t.ty != T_F32 {
            die!("{}: expected f32", t.name);
        }
        let (addr, host) = self.alloc(t.nbytes);
        let src = file.tensor_data(t);
        unsafe { ptr::copy_nonoverlapping(src.as_ptr(), host, t.nbytes) };
        addr
    }
}

pub(crate) fn dense_alloc<'a>(vk: &'a Arc<VkContext>, pool: &'a mut Vec<Chunk>, gpu_bytes: &'a mut usize) -> Allocator<'a> {
    Allocator { vk, pool, gpu_bytes, label: "weights", min_chunk: 256 << 20 }
}

fn moe_alloc<'a>(vk: &'a Arc<VkContext>, pool: &'a mut Vec<Chunk>, gpu_bytes: &'a mut usize) -> Allocator<'a> {
    Allocator { vk, pool, gpu_bytes, label: "moe weights", min_chunk: CHUNK_BYTES }
}

/// `--requant-attn` sidecar cache: Q4_K planes of requantized matrices, one file per matrix, in a directory
/// keyed by the model file (size, mtime, first 64 KiB) and the quantizer version.
pub(crate) struct RequantQ4k {
    dir: Option<PathBuf>,
}

impl RequantQ4k {
    const VERSION: &'static str = "q4k_attn_v1";

    pub(crate) fn new(file: &GgufFile) -> Self {
        let root = std::env::var_os("XDG_CACHE_HOME")
            .map(PathBuf::from)
            .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache")));
        let mtime = std::fs::metadata(&file.path)
            .and_then(|m| m.modified())
            .ok()
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map_or(0, |d| d.as_secs());
        let mut h = std::collections::hash_map::DefaultHasher::new();
        (file.map_size, mtime, Self::VERSION).hash(&mut h);
        file.as_slice()[..file.map_size.min(65536)].hash(&mut h);
        let dir = root.map(|r| r.join("inkling").join(format!("{:016x}.q4k", h.finish())));
        let dir = dir.filter(|d| std::fs::create_dir_all(d).is_ok());
        Self { dir }
    }

    fn path(&self, parts: &[&GgufTensor]) -> Option<PathBuf> {
        let name: Vec<&str> = parts.iter().map(|p| p.name.as_str()).collect();
        self.dir.as_ref().map(|d| d.join(name.join("+")))
    }
}

/// Fill `dst` from a cache file of exactly `dst.len()` bytes; false on a miss or size mismatch.
fn read_cached(path: &Path, dst: &mut [u8]) -> bool {
    use std::io::Read;
    let Ok(mut f) = std::fs::File::open(path) else { return false };
    f.metadata().is_ok_and(|m| m.len() == dst.len() as u64) && f.read_exact(dst).is_ok()
}

/// Atomically write a cache file (temp file, then rename); failures only cost the next startup a requant.
fn write_cached(path: &Path, data: &[u8]) {
    let tmp = path.with_extension(format!("tmp{}", std::process::id()));
    if std::fs::write(&tmp, data).and_then(|_| std::fs::rename(&tmp, path)).is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
}

/// Upload a (non-expert) row-stacked matrix requantized to Q8_0 (per-32 int8, fp16 scale; ggml quantize_row_q8_0)
/// from any CPU-dequantizable type. Used for types without a GPU kernel instead of the 2x larger F16 upcast.
pub(crate) fn upload_mat_q8(file: &GgufFile, parts: &[&GgufTensor], al: &mut Allocator) -> GpuMat {
    let p0 = parts[0];
    let mut m = GpuMat { k: p0.ne[0] as u32, ty: T_Q8_0, ..Default::default() };
    if parts.iter().any(|p| p.ne[0] != p0.ne[0] || p.ne[2] > 1) || !m.k.is_multiple_of(32) {
        die!("{}: cannot requantize to Q8_0", p0.name);
    }
    m.m = parts.iter().map(|p| p.ne[1]).sum::<i64>() as u32;
    (m.blk_row, m.es_q, m.es_s, m.es_h) = mat_plane_sizes(T_Q8_0, m.k, m.m, &p0.name);
    let (qa, qh) = al.alloc(m.es_q as usize);
    let (sa, sh) = al.alloc(m.es_s as usize);
    (m.q, m.s) = (qa, sa);
    let (qp, sp) = (SendPtr(qh), SendPtr(sh));
    let kk = m.k as usize;
    let nb = kk / 32;
    let mut row0 = 0usize;
    for p in parts {
        let data = file.tensor_data(p);
        let rb = row_bytes(p.ty, p.ne[0]);
        let pty = p.ty;
        parallel_rows(p.ne[1], |r0, r1| {
            let mut x = vec![0f32; kk];
            for r in r0 as usize..r1 as usize {
                dequant_row(pty, &data[r * rb..(r + 1) * rb], &mut x, kk);
                let g0 = (row0 + r) * nb;
                for b in 0..nb {
                    let v = &x[b * 32..b * 32 + 32];
                    let amax = v.iter().fold(0f32, |a, &y| a.max(y.abs()));
                    let d = amax / 127.0;
                    let id = if d != 0.0 { 1.0 / d } else { 0.0 };
                    // SAFETY: block g0 + b lies in this row's disjoint slice of the planes
                    unsafe {
                        let q = qp.get().add((g0 + b) * 32) as *mut i8;
                        for (i, &y) in v.iter().enumerate() {
                            *q.add(i) = (y * id).round() as i8;
                        }
                        ptr::copy_nonoverlapping(f32_to_fp16(d).to_le_bytes().as_ptr(), sp.get().add((g0 + b) * 2), 2);
                    }
                }
            }
        });
        row0 += p.ne[1] as usize;
    }
    m
}

pub(crate) fn upload_mat(file: &GgufFile, parts: &[&GgufTensor], force_f16: bool, requant: Option<&RequantQ4k>, al: &mut Allocator) -> GpuMat {
    let p0 = parts[0];
    let mut m = GpuMat { k: p0.ne[0] as u32, ..Default::default() };
    let e_cnt = p0.ne[2];
    let mut mm: i64 = 0;
    for p in parts {
        if p.ne[0] != p0.ne[0] || p.ty != p0.ty || p.ne[2] != e_cnt {
            die!("mat group mismatch at {}", p.name);
        }
        mm += p.ne[1];
    }
    m.m = mm as u32;
    let ty = p0.ty;
    let kk = m.k as usize;
    let force_f16 = force_f16 || !has_gpu_kernel(ty);
    // the f16 and requant paths lay rows out by part only; per-expert concatenation goes through repack_rows
    if e_cnt > 1 && parts.len() > 1 && (ty == T_F32 || force_f16 || requant.is_some()) {
        die!("{}: cannot concatenate expert tensors of type {}", p0.name, qtype(ty).name);
    }
    if ty == T_F32 || force_f16 {
        m.ty = T_F16;
        m.blk_row = m.k / 16;
        m.es_q = mm as u64 * m.k as u64 * 2;
        let (addr, host) = al.alloc((m.es_q * e_cnt as u64) as usize);
        m.q = addr;
        let host = SendPtr(host);
        let mut row0: i64 = 0;
        for p in parts {
            let rows = p.ne[1] * e_cnt;
            let data = file.tensor_data(p);
            let pty = p.ty;
            parallel_rows(rows, |r0, r1| {
                for r in r0..r1 {
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut(host.get().add((row0 + r) as usize * kk * 2) as *mut u16, kk)
                    };
                    let r = r as usize;
                    match pty {
                        T_F32 => {
                            let s = &data[r * kk * 4..(r + 1) * kk * 4];
                            for (i, d) in dst.iter_mut().enumerate() {
                                *d = f32_to_fp16(f32::from_le_bytes([s[4 * i], s[4 * i + 1], s[4 * i + 2], s[4 * i + 3]]));
                            }
                        }
                        T_BF16 => {
                            let s = &data[r * kk * 2..(r + 1) * kk * 2];
                            for (i, d) in dst.iter_mut().enumerate() {
                                *d = f32_to_fp16(bf16_to_f32(rd16(s, 2 * i)));
                            }
                        }
                        T_F16 => {
                            let s = &data[r * kk * 2..(r + 1) * kk * 2];
                            for (i, d) in dst.iter_mut().enumerate() {
                                *d = rd16(s, 2 * i);
                            }
                        }
                        _ => {
                            let rb = row_bytes(pty, kk as i64);
                            let mut x = vec![0f32; kk];
                            dequant_row(pty, &data[r * rb..(r + 1) * rb], &mut x, kk);
                            for (d, &v) in dst.iter_mut().zip(&x) {
                                *d = f32_to_fp16(v);
                            }
                        }
                    }
                }
            });
            row0 += p.ne[1];
        }
        return m;
    }

    if let Some(rq) = requant
        && (ty == T_Q8_0 || ty == T_Q6_K)
        && m.k.is_multiple_of(256)
    {
        m.ty = T_Q4_K;
        m.blk_row = m.k / 256;
        let nb = m.blk_row as usize;
        m.es_q = mm as u64 * nb as u64 * 144;
        let bytes = (m.es_q * e_cnt as u64) as usize;
        let (addr, host) = al.alloc(bytes);
        m.q = addr;
        // SAFETY: host-mapped allocation of `bytes`; only written here (never read back: WC memory)
        let dst = unsafe { std::slice::from_raw_parts_mut(host, bytes) };
        let cache = rq.path(parts);
        if cache.as_deref().is_some_and(|p| read_cached(p, dst)) {
            return m;
        }
        // quantize into cached RAM, then one copy each to the GPU and the cache file
        let mut stage = vec![0u8; bytes];
        let sp = SendPtr(stage.as_mut_ptr());
        let mut row0: i64 = 0;
        for p in parts {
            let rows = p.ne[1];
            let src_row = row_bytes(ty, p.ne[0]);
            let data = file.tensor_data(p);
            parallel_rows(rows * e_cnt, |r0, r1| {
                for rr in r0..r1 {
                    let (e, r) = (rr / rows, rr % rows);
                    let src = &data[rr as usize * src_row..(rr as usize + 1) * src_row];
                    let off = (e * mm + row0 + r) as usize * nb * 144;
                    // SAFETY: disjoint rows of `stage` per thread
                    let out = unsafe { std::slice::from_raw_parts_mut(sp.get().add(off), nb * 144) };
                    quantize_row_to_q4_k(ty, src, out, kk);
                }
            });
            row0 += rows;
        }
        dst.copy_from_slice(&stage);
        if let Some(p) = cache {
            write_cached(&p, &stage);
        }
        return m;
    }

    m.ty = ty;
    (m.blk_row, m.es_q, m.es_s, m.es_h) = mat_plane_sizes(ty, m.k, m.m, &p0.name);
    let (qa, qh) = al.alloc((m.es_q * e_cnt as u64) as usize);
    m.q = qa;
    let (mut sh, mut hh) = (ptr::null_mut(), ptr::null_mut());
    if m.es_s != 0 {
        let (a, h) = al.alloc((m.es_s * e_cnt as u64) as usize);
        m.s = a;
        sh = h;
    }
    if m.es_h != 0 {
        let (a, h) = al.alloc((m.es_h * e_cnt as u64) as usize);
        m.h = a;
        hh = h;
    }
    let (qp, sp, hp) = (SendPtr(qh), SendPtr(sh), SendPtr(hh));
    let blk_row = m.blk_row;
    let mut row0: i64 = 0;
    for p in parts {
        let rows = p.ne[1];
        let data = file.tensor_data(p);
        if e_cnt == 1 {
            parallel_rows(rows, |r0, r1| unsafe {
                repack_rows(p, data, 0, r0, r1, row0, mm, blk_row, qp.get(), sp.get(), hp.get());
            });
        } else {
            parallel_for(e_cnt, 1, |e0, e1| {
                for e in e0..e1 {
                    unsafe { repack_rows(p, data, e, 0, rows, row0, mm, blk_row, qp.get(), sp.get(), hp.get()) };
                }
            });
        }
        row0 += rows;
    }
    m
}

/// Requantize the first `rows` rows of a 2-D GGUF tensor to raw Q4_K blocks at `dst` (`rows * K/256 * 144` bytes).
/// Used for drafter-only copies of target weights; the target keeps its own layout.
pub(crate) fn requant_rows_q4k(file: &GgufFile, t: &GgufTensor, rows: usize, dst: *mut u8) {
    let kk = t.ne[0] as usize;
    if !kk.is_multiple_of(256) || rows as i64 > t.ne[1] {
        die!("{}: cannot requantize {rows} rows of K={kk} to Q4_K", t.name);
    }
    let nb = kk / 256;
    let src_row = row_bytes(t.ty, t.ne[0]);
    let data = file.tensor_data(t);
    let host = SendPtr(dst);
    parallel_rows(rows as i64, |r0, r1| {
        for r in r0 as usize..r1 as usize {
            let src = &data[r * src_row..(r + 1) * src_row];
            // SAFETY: caller provides rows * nb * 144 writable bytes; rows are disjoint per thread
            let out = unsafe { std::slice::from_raw_parts_mut(host.get().add(r * nb * 144), nb * 144) };
            quantize_row_to_q4_k(t.ty, src, out, kk);
        }
    });
}

// ---- model --------------------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct MoeSlot {
    addr_gu: u64,
    addr_dn: u64,
    host_gu: *mut u8,
    host_dn: *mut u8,
    layer: i32,
    expert: i32,
    last_use: u64,
    prefetched: bool,
}

#[derive(Default)]
struct MoePool {
    gu_bytes: usize,
    #[allow(dead_code)]
    dn_bytes: usize,
    slot_bytes: usize,
    n_slots: usize,
    bufs: Vec<VkBuffer>,
    slots: Vec<MoeSlot>,
    slot_pending: Box<[AtomicI32]>,
}

#[derive(Clone)]
struct StreamedLayer {
    pool_idx: i32,
    visit_weight: f32,
    src_gu: Option<GgufTensor>,
    src_dn: Option<GgufTensor>,
    /// expert -> slot index in moe_pools[pool_idx], -1 if not cached
    slot_of: Vec<i32>,
    /// exponentially decayed activation frequency (LRFU)
    freq: Vec<f32>,
}

impl Default for StreamedLayer {
    fn default() -> Self {
        Self { pool_idx: -1, visit_weight: 1.0, src_gu: None, src_dn: None, slot_of: Vec::new(), freq: Vec::new() }
    }
}

pub struct Model {
    pub file: GgufFile,
    pub hp: HParams,
    pub layers: Vec<LayerWeights>,
    pub output: GpuMat,
    pub output_norm: u64,
    pub output_res_query: u64,
    pub iq1s_grid: u64,
    /// stays in the mmap (CPU lookup)
    pub tok_embd: GgufTensor,
    pub tok_norm: Vec<f32>,
    pub gpu_bytes: usize,
    pub moe_stats: MoeCacheStats,

    vk: Arc<VkContext>,
    #[allow(dead_code)]
    chunks: Vec<Chunk>,     // dense weights (stay resident)
    moe_chunks: Vec<Chunk>, // pinned resident MoE weights (can be unloaded on idle)
    moe_pools: Vec<MoePool>,
    streamed_layers: Vec<StreamedLayer>,
    pinned_layers: Vec<bool>,
    moe_src_gu: Vec<GgufTensor>,
    moe_src_dn: Vec<GgufTensor>,
    experts_loaded: bool,
    cache_lambda: f32, // LRFU decay per token (0 = plain LRU)
    lru_tick: u64,
    gpu_pinned_tick: u64, // slots with last_use >= gpu_pinned_tick are currently read by GPU
    direct_fd: i32,       // O_DIRECT fd for zero-page-cache SSD expert streaming (-1 = pread+FADV_DONTNEED)
    use_direct_io: bool,
    reader: Option<Box<UringReader>>,
}

// SAFETY: raw host pointers reference GPU buffers owned by this Model; access is single-owner.
unsafe impl Send for Model {}
unsafe impl Sync for Model {}

fn make_job(file_off: u64, nbytes: usize, t: &GgufTensor, m: &GpuMat, host: *mut u8, raw: bool, cnt: *const AtomicI32) -> IoJob {
    IoJob {
        file_off,
        nbytes,
        ty: t.ty,
        ne0: t.ne[0],
        rows: t.ne[1],
        blk_row: m.blk_row,
        dst_q: host,
        dst_s: host.wrapping_add(m.es_q as usize),
        dst_h: host.wrapping_add((m.es_q + m.es_s) as usize),
        raw_copy: raw,
        pending_counter: cnt,
    }
}

fn expert_bytes(t: &GgufTensor) -> usize {
    t.ne[1] as usize * row_bytes(t.ty, t.ne[0])
}

impl Model {
    pub fn load(path: &str, vk: Arc<VkContext>, verbose: bool, opts: ModelOptions) -> Self {
        let t0 = now_s();
        let file = GgufFile::open(path);
        let f = &file;
        let requant = opts.requant_attn.then(|| RequantQ4k::new(f));
        let arch = f.get_str("general.architecture").to_string();
        if arch != "inkling2_loop" && arch != "inkling2" {
            die!("unsupported architecture {arch}");
        }
        let map_ptr = f.as_slice().as_ptr() as *mut libc::c_void;
        unsafe { libc::madvise(map_ptr, f.map_size, libc::MADV_SEQUENTIAL) };
        let key = |k: &str| format!("{arch}.{k}");

        let mut hp = HParams { n_passes: 1, ..Default::default() };
        let geti = |k: &str| f.get_int(&key(k)) as usize;
        let getf = |k: &str| f.get_float(&key(k)) as f32;
        let first = |k: &str| -> usize {
            match f.kv.get(&key(k)) {
                None => die!("missing {k}"),
                Some(GgufValue::Int(v)) => *v as usize,
                Some(GgufValue::IntArr(a)) => {
                    if a.iter().any(|&x| x != a[0]) {
                        die!("{k} varies per layer: unsupported");
                    }
                    a[0] as usize
                }
                Some(_) => die!("{k}: unexpected value type"),
            }
        };
        hp.n_layer = geti("block_count");
        hp.n_embd = geti("embedding_length");
        hp.n_head = first("attention.head_count");
        hp.n_head_kv = first("attention.head_count_kv");
        hp.head_dim = geti("attention.key_length");
        hp.n_expert = geti("expert_count");
        hp.n_expert_used = geti("expert_used_count");
        hp.n_ff_exp = first("expert_feed_forward_length");
        hp.n_vocab = geti("vocab_size_unpadded");
        hp.n_vocab_padded = geti("vocab_size");
        hp.n_swa = geti("attention.sliding_window");
        hp.n_rel = geti("attention.relative_length");
        hp.n_rel_extent = geti("attention.relative_extent");
        hp.n_conv = geti("shortconv.l_cache");
        hp.block_size = geti("attn_res.block_size");
        hp.eps = getf("attention.layer_norm_rms_epsilon");
        hp.qk_clip = getf("attention.qk_clip");
        hp.rel_clip = getf("attention.relative_clip");
        hp.log_alpha = getf("attention.log_scale_alpha");
        hp.log_floor = getf("attention.log_scale_floor");
        hp.situ_beta = getf("activation.situ_beta");
        hp.situ_lb = getf("activation.situ_linear_beta");
        hp.expert_scale = f.get_float_or(&key("expert_weights_scale"), 1.0) as f32;
        hp.softcap = f.get_float_or(&key("final_logit_softcapping"), 0.0) as f32;
        hp.is_swa = f.get_bool_arr(&key("attention.sliding_window_pattern")).to_vec();
        if arch == "inkling2_loop" {
            hp.loop_start = geti("loop.start");
            hp.loop_end = geti("loop.end");
            hp.n_passes = geti("loop.count");
            hp.gate_rank = geti("loop.gate_rank");
            hp.loop_varying = f.get_bool_or(&key("loop.varying"), false);
            if hp.n_passes < if hp.loop_varying { 1 } else { 2 } {
                die!("loop.count {} too small", hp.n_passes);
            }
        }
        if hp.n_embd != 2304
            || hp.n_head != 24
            || hp.n_head_kv != 8
            || hp.head_dim != 128
            || hp.n_rel != 16
            || hp.n_conv != 4
            || hp.n_expert_used != 8
            || hp.n_expert != 128
            || hp.n_swa != 1024
            || hp.n_rel_extent != 1024
            || (hp.gate_rank != 0 && hp.gate_rank != 64)
        {
            die!("model dimensions differ from the Inkling 2 Mini shapes the kernels are specialised for");
        }
        let is_loop = |il: usize| il >= hp.loop_start && il < hp.loop_end && hp.n_passes > 1;

        let mut chunks: Vec<Chunk> = Vec::new();
        let mut gpu_bytes = 0usize;
        let mut al = dense_alloc(&vk, &mut chunks, &mut gpu_bytes);

        // Packed IQ1/IQ2/IQ3 lookup tables (33,920 B) passed via pc.Wg (IQ_OFF_* offsets in shaders/quantq.glsl).
        let iq1s_grid = {
            let grids = pack_iq_grids();
            let (addr, host) = al.alloc(grids.len());
            unsafe { std::ptr::copy_nonoverlapping(grids.as_ptr(), host, grids.len()) };
            addr
        };

        let tok_embd = f.tensor("token_embd.weight").clone();
        let tok_norm = {
            let tn = f.tensor("token_embd_norm.weight");
            f32_vec(f.tensor_data(tn), hp.n_embd)
        };
        let output = upload_mat(f, &[f.tensor("output.weight")], false, None, &mut al);
        let output_norm = al.upload_f32(f, f.tensor("output_norm.weight"));
        let output_res_query = al.upload_f32(f, f.tensor("output_res_query.weight"));

        // Pass 1: upload all dense / attention / router / norm / controller / MoE-scale tensors (always GPU-resident)
        let n_layer = hp.n_layer;
        let mut layers = vec![LayerWeights::default(); n_layer];
        let mut gu_src: Vec<&GgufTensor> = Vec::with_capacity(n_layer);
        let mut dn_src: Vec<&GgufTensor> = Vec::with_capacity(n_layer);
        let mut gu_slot_sz = vec![0usize; n_layer];
        let mut dn_slot_sz = vec![0usize; n_layer];
        let mut exp_slot_sz = vec![0usize; n_layer];
        let mut total_moe_bytes = 0usize;

        for il in 0..n_layer {
            let l = &mut layers[il];
            let tn = |n: &str| f.tensor(&format!("blk.{il}.{n}"));
            let tf = |n: &str| f.find(&format!("blk.{il}.{n}"));
            let swa = hp.is_swa[il];

            // attention input projections, canonical order Q R S G | K KP | V VP, grouped by type
            struct Part<'a> {
                t: &'a GgufTensor,
                off: u32,
                seg: i32,
            }
            let mut ps = vec![
                Part { t: tn("attn_q.weight"), off: 0, seg: 0 },
                Part { t: tn("attn_rel.weight"), off: 3072, seg: 0 },
                Part { t: tn("attn_sink_proj.weight"), off: 3456, seg: 0 },
                Part { t: tn("attn_gate.weight"), off: 3480, seg: 0 },
                Part { t: tn("attn_k.weight"), off: 6552, seg: 1 },
            ];
            if !swa {
                ps.push(Part { t: tn("attn_k_conv_proj.weight"), off: 7576, seg: 1 });
            }
            ps.push(Part { t: tn("attn_v.weight"), off: 7608, seg: 2 });
            if !swa {
                ps.push(Part { t: tn("attn_v_conv_proj.weight"), off: 8632, seg: 2 });
            }
            let mut i = 0;
            while i < ps.len() {
                let mut j = i + 1;
                let mut end_off = ps[i].off + ps[i].t.ne[1] as u32;
                while j < ps.len() && ps[j].t.ty == ps[i].t.ty && ps[j].off == end_off {
                    end_off += ps[j].t.ne[1] as u32;
                    j += 1;
                }
                let mut g = MatGroup { b1: u32::MAX, b2: u32::MAX, ..Default::default() };
                let mut ts: Vec<&GgufTensor> = Vec::new();
                let mut row = 0u32;
                for p in &ps[i..j] {
                    if p.seg >= 1 && g.b1 == u32::MAX {
                        g.b1 = row;
                    }
                    if p.seg >= 2 && g.b2 == u32::MAX {
                        g.b2 = row;
                    }
                    ts.push(p.t);
                    row += p.t.ne[1] as u32;
                }
                if g.b2 == u32::MAX {
                    g.b2 = row;
                }
                if g.b1 == u32::MAX {
                    g.b1 = g.b2;
                }
                g.yoff = ps[i].off;
                g.w = upload_mat(f, &ts, false, requant.as_ref(), &mut al);
                l.attn_in.push(g);
                i = j;
            }
            l.wo = upload_mat(f, &[tn("attn_output.weight")], false, requant.as_ref(), &mut al);
            l.q_clip = al.upload_f32(f, tn("attn_q_clip.weight"));
            l.rel_clip = al.upload_f32(f, tn("attn_rel_clip.weight"));
            l.rel_bias = al.upload_f32(f, tn("attn_rel_bias.weight"));
            l.k_conv = al.upload_f32(f, tn("attn_k_conv.weight"));
            l.v_conv = al.upload_f32(f, tn("attn_v_conv.weight"));
            l.attn_post_conv = al.upload_f32(f, tn("attn_post_conv.weight"));
            l.ffn_post_conv = al.upload_f32(f, tn("ffn_post_conv.weight"));
            if swa {
                l.attn_norm = al.upload_f32(f, tn("attn_norm.weight"));
            } else {
                l.q_norm = al.upload_f32(f, tn("attn_q_inp_norm.weight"));
                l.k_norm = al.upload_f32(f, tn("attn_k_inp_norm.weight"));
                l.v_norm = al.upload_f32(f, tn("attn_v_inp_norm.weight"));
            }
            if let Some(rq) = tf("attn_res_query.weight") {
                l.attn_res_query = al.upload_f32(f, rq);
                l.attn_res_nq = rq.ne[1] as usize;
            }
            l.ffn_res_query = al.upload_f32(f, tn("ffn_res_query.weight"));
            l.ffn_norm = al.upload_f32(f, tn("ffn_norm.weight"));
            {
                // the reference runs the router in f32 (expert_router_f32): f16 weights flip near-tied expert choices
                let t = tn("ffn_gate_inp.weight");
                if t.ty != T_F32 {
                    die!("router weights are {}, expected f32", qtype(t.ty).name);
                }
                l.router.ty = T_F32;
                l.router.k = t.ne[0] as u32;
                l.router.m = t.ne[1] as u32;
                l.router.blk_row = l.router.k / 16;
                l.router.q = al.upload_f32(f, t);
            }
            l.probs_b_cpu = vec![0.0; hp.n_expert];
            if let Some(pb) = tf("exp_probs_b.bias") {
                l.probs_b = al.upload_f32(f, pb);
                dequant_row(pb.ty, f.tensor_data(pb), &mut l.probs_b_cpu, hp.n_expert);
            } else {
                let (addr, host) = al.alloc(hp.n_expert * 4);
                unsafe { ptr::write_bytes(host, 0, hp.n_expert * 4) };
                l.probs_b = addr;
            }

            // MoE tensor geometry & optional per-expert NVFP4 scales
            let gu = tn("ffn_gate_up_exps.weight");
            let dn = tn("ffn_down_exps.weight");
            gu_src.push(gu);
            dn_src.push(dn);
            let init_moe_meta = |m: &mut GpuMat, t: &GgufTensor| {
                m.ty = t.ty;
                m.k = t.ne[0] as u32;
                m.m = t.ne[1] as u32;
                (m.blk_row, m.es_q, m.es_s, m.es_h) = mat_plane_sizes(t.ty, m.k, m.m, &t.name);
            };
            init_moe_meta(&mut l.gate_up, gu);
            init_moe_meta(&mut l.down, dn);
            if let Some(s) = tf("ffn_gate_up_exps.scale") {
                l.gate_up.exp_scale = al.upload_f32(f, s);
            }
            if let Some(s) = tf("ffn_down_exps.scale") {
                l.down.exp_scale = al.upload_f32(f, s);
            }

            gu_slot_sz[il] = align256((l.gate_up.es_q + l.gate_up.es_s + l.gate_up.es_h) as usize);
            dn_slot_sz[il] = align256((l.down.es_q + l.down.es_s + l.down.es_h) as usize);
            exp_slot_sz[il] = gu_slot_sz[il] + dn_slot_sz[il];
            total_moe_bytes += exp_slot_sz[il] * hp.n_expert;

            if is_loop(il) {
                l.msg_query = al.upload_f32(f, tn("loop_msg_query.weight"));
                // controllers q, k, v, ffn: down[rank][2n], gain[n][rank], forget[n][rank] as f16, contiguous
                let names = ["q", "k", "v", "ffn"];
                let (n, r) = (hp.n_embd, hp.gate_rank);
                let per = r * 2 * n + 2 * n * r;
                let (addr, host) = al.alloc(per * 4 * 2);
                l.ctrl = addr;
                let dst = unsafe { std::slice::from_raw_parts_mut(host as *mut u16, per * 4) };
                for (c, nm) in names.iter().enumerate() {
                    let base = format!("loop_{nm}_ctrl_");
                    let ws = [
                        tn(&format!("{base}down.weight")),
                        tn(&format!("{base}gain.weight")),
                        tn(&format!("{base}forget.weight")),
                    ];
                    let mut off = 0usize;
                    for w in ws {
                        let mut tmp = vec![0.0f32; w.nelements() as usize];
                        let data = f.tensor_data(w);
                        let rb = row_bytes(w.ty, w.ne[0]);
                        let ne0 = w.ne[0] as usize;
                        for row in 0..w.ne[1] as usize {
                            dequant_row(w.ty, &data[row * rb..], &mut tmp[row * ne0..(row + 1) * ne0], ne0);
                        }
                        for (k, &v) in tmp.iter().enumerate() {
                            dst[c * per + off + k] = f32_to_fp16(v);
                        }
                        off += tmp.len();
                    }
                    if off != per {
                        die!("loop controller size mismatch");
                    }
                }
            }
        }

        // Pass 2: exact memory accounting (KV cache, activations, checkpoints, DSpark, dense weights, page cache)
        let dense_gpu = vk.allocated(); // actual Vulkan bytes allocated for dense weights
        let n_slots = hp.n_slots();
        let swa_cells = hp.n_swa + opts.max_t;
        let (mut kv_bytes, mut swa_kv_bytes) = (0usize, 0usize);
        for s in 0..n_slots {
            let p = if s < n_layer { s } else { hp.loop_start + (s - n_layer) % (hp.loop_end - hp.loop_start) };
            let cells = if hp.is_swa[p] { swa_cells } else { opts.n_ctx };
            let plane = align256(cells * hp.n_head_kv * opts.kv.code_bytes(hp.is_swa[p]));
            kv_bytes += 2 * plane;
            if hp.is_swa[p] {
                swa_kv_bytes += 2 * plane;
            }
        }
        let conv_bytes = n_slots * 16 * 6656 * 4;
        let act_bytes = crate::engine::Engine::activation_bytes(&hp, opts.max_t)
            + if opts.with_dspark { 4 * opts.max_t * hp.n_embd * 4 } else { 0 };
        let ckpt_bytes = opts.cache_slots * (conv_bytes + swa_kv_bytes);
        let mut dspark_bytes = 0usize;
        if opts.with_dspark {
            let d_swa_kv = 2 * (2 * align256((1024 + opts.max_t) * 8 * 256));
            let d_full_kv = 2 * align256(opts.n_ctx * 8 * 256);
            dspark_bytes = (880usize << 20) + d_swa_kv + d_full_kv + opts.cache_slots * ((1usize << 20) + d_swa_kv);
        }
        let runtime_gpu = kv_bytes + conv_bytes + act_bytes + ckpt_bytes + dspark_bytes;
        let tok_bytes = tok_embd.nbytes;
        let sys_overhead = 256usize << 20; // Vulkan driver + host RSS + O_DIRECT scratch buffers
        let fixed_gpu = dense_gpu + runtime_gpu;
        let fixed_total = fixed_gpu + tok_bytes + sys_overhead;

        let min_pool_bytes = |pin: &[bool]| -> usize {
            let classes: BTreeSet<(usize, usize)> =
                (0..n_layer).filter(|&il| !pin[il]).map(|il| (gu_slot_sz[il], dn_slot_sz[il])).collect();
            classes.iter().map(|&(g, d)| (g + d) * hp.n_expert).sum()
        };

        let mut use_streaming = false;
        let mut moe_budget = total_moe_bytes;
        if opts.moe_cache_mib == 0 && opts.mem_limit_bytes <= 0 {
            use_streaming = false;
        } else if opts.mem_limit_bytes > 0 {
            let limit = opts.mem_limit_bytes as usize;
            let avail_total = limit.saturating_sub(fixed_total);
            let avail_gpu = if vk.heap_bytes > fixed_gpu + sys_overhead { vk.heap_bytes - fixed_gpu - sys_overhead } else { 0 };
            moe_budget = if vk.heap_bytes > 0 { avail_total.min(avail_gpu) } else { avail_total };
            if opts.moe_cache_mib > 0 {
                moe_budget = moe_budget.min((opts.moe_cache_mib as usize) << 20);
            }
            use_streaming = opts.stream_all || moe_budget < total_moe_bytes;
            if use_streaming {
                let none_pinned = vec![false; n_layer];
                let min_all = min_pool_bytes(&none_pinned[..]);
                if min_all > moe_budget {
                    die!(
                        "memory limit {:.2} GiB is too small (minimum {:.2} GiB: {:.2} GiB dense + {:.2} GiB kv/runtime + {:.2} GiB embd/sys + {:.2} GiB min MoE cache; try larger --mem, smaller -c, or --kv tq4)",
                        limit as f64 / GIB,
                        (fixed_total + min_all) as f64 / GIB,
                        dense_gpu as f64 / GIB,
                        runtime_gpu as f64 / GIB,
                        (tok_bytes + sys_overhead) as f64 / GIB,
                        min_all as f64 / GIB
                    );
                }
            }
        } else if opts.moe_cache_mib > 0 {
            moe_budget = (opts.moe_cache_mib as usize) << 20;
            use_streaming = opts.stream_all || moe_budget < total_moe_bytes;
        } else {
            // Auto-streaming: activate when full model + KV/runtime would exceed safe Vulkan heap budget
            if vk.heap_bytes > 0 && fixed_gpu + total_moe_bytes + sys_overhead > vk.heap_bytes {
                use_streaming = true;
                moe_budget = if vk.heap_bytes > fixed_gpu + sys_overhead {
                    vk.heap_bytes - fixed_gpu - sys_overhead
                } else {
                    4usize << 30
                };
            }
        }

        let mut pinned_layers = vec![true; n_layer];
        if use_streaming {
            // Priority order for pinning resident layers: looped layers (3x visits/token) first, then smallest layers first
            let mut order: Vec<usize> = (0..n_layer).collect();
            order.sort_by(|&a, &b| {
                is_loop(b).cmp(&is_loop(a)).then(exp_slot_sz[a].cmp(&exp_slot_sz[b])).then(a.cmp(&b))
            });
            let mut best_k = 0;
            if !opts.stream_all {
                let mut acc = 0usize;
                for k in 0..=n_layer {
                    let mut cand = vec![false; n_layer];
                    for &o in &order[..k] {
                        cand[o] = true;
                    }
                    if acc + min_pool_bytes(&cand[..]) <= moe_budget {
                        best_k = k;
                    }
                    if k < n_layer {
                        acc += exp_slot_sz[order[k]] * hp.n_expert;
                    }
                }
            }
            pinned_layers.fill(false);
            for &o in &order[..best_k] {
                pinned_layers[o] = true;
            }
        }

        // Configure GPU LRU pools for streamed MoE layers (grouped by (gu_bytes, dn_bytes) size class)
        let mut streamed_layers = vec![StreamedLayer::default(); n_layer];
        let mut n_pinned = 0usize;
        let mut pinned_moe_bytes = 0usize;
        for il in 0..n_layer {
            if pinned_layers[il] {
                n_pinned += 1;
                pinned_moe_bytes += exp_slot_sz[il] * hp.n_expert;
            }
        }

        let mut moe_pools: Vec<MoePool> = Vec::new();
        let mut cache_slots_total = 0usize;
        let mut max_src_exp_bytes = 0usize;
        let use_q8_raw = std::env::var_os("INKLING_NO_Q8_RAW").is_none();
        let mut cache_lambda = 0.95f32;
        if let Ok(s) = std::env::var("INKLING_CACHE_LAMBDA") {
            cache_lambda = parse_f32_prefix(&s).clamp(0.0, 0.9999);
        }
        let mut direct_fd = -1i32;
        let mut use_direct_io = false;
        let mut reader: Option<Box<UringReader>> = None;
        if n_pinned < n_layer {
            let mut groups: BTreeMap<(usize, usize), Vec<usize>> = BTreeMap::new();
            for il in 0..n_layer {
                if pinned_layers[il] {
                    continue;
                }
                let l = &mut layers[il];
                if use_q8_raw {
                    for m in [&mut l.gate_up, &mut l.down] {
                        if m.ty == T_Q8_0 {
                            m.raw_layout = true;
                            m.es_q = m.m as u64 * m.blk_row as u64 * 34;
                            m.es_s = 0;
                            m.es_h = 0;
                        }
                    }
                }
                if (l.gate_up.es_q & 255) != 0 || (l.gate_up.es_s & 255) != 0 || (l.down.es_q & 255) != 0 || (l.down.es_s & 255) != 0 {
                    die!("layer {il}: streamed MoE planes must be 256-byte aligned");
                }
                groups.entry((gu_slot_sz[il], dn_slot_sz[il])).or_default().push(il);
                max_src_exp_bytes = max_src_exp_bytes.max(expert_bytes(gu_src[il]));
                max_src_exp_bytes = max_src_exp_bytes.max(expert_bytes(dn_src[il]));
            }

            // Open O_DIRECT fd first and probe alignment so reader knows if O_DIRECT is active
            if opts.direct_io {
                let cpath = CString::new(path).unwrap_or_else(|_| die!("bad path {path}"));
                direct_fd = unsafe { libc::open(cpath.as_ptr(), libc::O_RDONLY | libc::O_DIRECT) };
                if direct_fd >= 0 {
                    let mut probe: *mut libc::c_void = ptr::null_mut();
                    unsafe {
                        if libc::posix_memalign(&mut probe, 4096, 4096) == 0
                            && !probe.is_null()
                            && libc::pread(direct_fd, probe, 4096, 0) == 4096
                        {
                            use_direct_io = true;
                        } else {
                            libc::close(direct_fd);
                            direct_fd = -1;
                        }
                        libc::free(probe);
                    }
                }
            }

            let min_need: usize = groups.keys().map(|&(g, d)| (g + d) * hp.n_expert).sum();
            let avail_cache = moe_budget.saturating_sub(pinned_moe_bytes);
            let eff_cache = avail_cache.max(min_need);
            if eff_cache > avail_cache && opts.moe_cache_mib > 0 && verbose {
                eprintln!(
                    "\nmoe stream: raising cache from {:.0} MiB to {:.0} MiB (minimum 128 slots per active type for prefill)",
                    avail_cache as f64 / 1048576.0,
                    eff_cache as f64 / 1048576.0
                );
            }
            let extra_budget = eff_cache - min_need;

            let visits_of = |il: usize| -> f64 { if is_loop(il) { hp.n_passes as f64 } else { 1.0 } };
            let mut total_weight = 0.0f64;
            let mut weights = Vec::new();
            for (&(g, d), ls) in &groups {
                let mut w = 0.0f64;
                for &il in ls {
                    w += visits_of(il) * (g + d) as f64;
                }
                weights.push(w);
                total_weight += w;
            }

            for (gi, (&(g, d), ls)) in groups.iter().enumerate() {
                let pidx = moe_pools.len() as i32;
                let mut pool = MoePool { gu_bytes: g, dn_bytes: d, slot_bytes: g + d, ..Default::default() };
                let share = if total_weight > 0.0 { (extra_budget as f64 * (weights[gi] / total_weight)) as usize } else { 0 };
                let max_slots = ls.len() * hp.n_expert;
                pool.n_slots = max_slots.min(hp.n_expert + share / pool.slot_bytes);
                cache_slots_total += pool.n_slots;
                for &il in ls {
                    layers[il].gate_up.streamed = true;
                    layers[il].down.streamed = true;
                    let sl = &mut streamed_layers[il];
                    sl.pool_idx = pidx;
                    sl.visit_weight = visits_of(il) as f32;
                    sl.src_gu = Some(gu_src[il].clone());
                    sl.src_dn = Some(dn_src[il].clone());
                    sl.slot_of = vec![-1; hp.n_expert];
                    sl.freq = vec![0.0; hp.n_expert];
                }
                moe_pools.push(pool);
            }

            reader = Some(UringReader::new(
                if use_direct_io { direct_fd } else { file.fd },
                use_direct_io,
                max_src_exp_bytes,
            ));
        }

        let moe_src_gu: Vec<GgufTensor> = gu_src.iter().map(|&t| t.clone()).collect();
        let moe_src_dn: Vec<GgufTensor> = dn_src.iter().map(|&t| t.clone()).collect();

        let mut m = Model {
            file,
            hp,
            layers,
            output,
            output_norm,
            output_res_query,
            iq1s_grid,
            tok_embd,
            tok_norm,
            gpu_bytes,
            moe_stats: MoeCacheStats::default(),
            vk,
            chunks,
            moe_chunks: Vec::new(),
            moe_pools,
            streamed_layers,
            pinned_layers,
            moe_src_gu,
            moe_src_dn,
            experts_loaded: false,
            cache_lambda,
            lru_tick: 0,
            gpu_pinned_tick: 0,
            direct_fd,
            use_direct_io,
            reader,
        };

        // Upload resident MoE layers (exact-sized chunks) + allocate LRFU cache pools
        m.reload_experts(false);

        if verbose {
            let est_total = m.vk.allocated() + runtime_gpu + tok_bytes + sys_overhead;
            if n_pinned < n_layer {
                let cache_bytes_total: usize = m.moe_pools.iter().flat_map(|p| p.bufs.iter()).map(|b| b.size).sum();
                eprintln!(
                    "moe stream: {}/{} layers resident ({:.2} GiB), {} layers streamed via {:.2} GiB cache ({} slots, {}{}, {})",
                    n_pinned,
                    n_layer,
                    pinned_moe_bytes as f64 / GIB,
                    n_layer - n_pinned,
                    cache_bytes_total as f64 / GIB,
                    cache_slots_total,
                    if m.reader.as_ref().is_some_and(|r| r.use_uring) { "io_uring+" } else { "pool+" },
                    if m.use_direct_io { "O_DIRECT" } else { "pread" },
                    if m.cache_lambda > 0.0 { "LRFU" } else { "LRU" }
                );
                if opts.mem_limit_bytes > 0 {
                    eprintln!(
                        "memory budget: est total {:.2} / {:.2} GiB (model {:.2} + kv {:.2} + runtime {:.2} + embd/sys {:.2} GiB)",
                        est_total as f64 / GIB,
                        opts.mem_limit_bytes as f64 / GIB,
                        m.vk.allocated() as f64 / GIB,
                        kv_bytes as f64 / GIB,
                        (runtime_gpu - kv_bytes) as f64 / GIB,
                        (tok_bytes + sys_overhead) as f64 / GIB
                    );
                }
            }
            eprintln!(
                "model: {}, {:.2} GiB on GPU, loaded in {:.1} s; memory estimate {:.2} GiB (kv {:.2} + runtime {:.2})",
                m.file.get_str("general.name"),
                m.gpu_bytes as f64 / GIB,
                now_s() - t0,
                est_total as f64 / GIB,
                kv_bytes as f64 / GIB,
                (runtime_gpu - kv_bytes) as f64 / GIB
            );
        }
        m
    }

    /// CPU: dequantized + RMS-normalized embedding of token id into out[n_embd]
    pub fn embed(&self, id: i32, out: &mut [f32]) {
        let t = &self.tok_embd;
        let rb = row_bytes(t.ty, t.ne[0]);
        let n = self.hp.n_embd;
        let data = self.file.tensor_data(t);
        // Stage in cached CPU RAM: `out` is typically uncached write-combining GPU memory (~16 MB/s reads).
        let mut tmp = [0.0f32; 2304];
        let buf: &mut [f32] = if n <= tmp.len() { &mut tmp[..n] } else { out };
        dequant_row(t.ty, &data[id as usize * rb..], buf, n);
        let mut ss = 0.0f64;
        for &v in &buf[..n] {
            ss += v as f64 * v as f64;
        }
        let inv = 1.0f32 / ((ss / n as f64) as f32 + self.hp.eps).sqrt();
        for i in 0..n {
            buf[i] = buf[i] * inv * self.tok_norm[i];
        }
        if n <= tmp.len() {
            out[..n].copy_from_slice(&tmp[..n]);
        }
    }

    pub fn has_streamed(&self) -> bool {
        !self.moe_pools.is_empty()
    }

    pub fn experts_unloaded(&self) -> bool {
        !self.experts_loaded
    }

    pub fn is_expert_cached(&self, il: usize, e: u32) -> bool {
        il < self.streamed_layers.len() && {
            let sl = &self.streamed_layers[il];
            sl.pool_idx >= 0 && (e as usize) < sl.slot_of.len() && sl.slot_of[e as usize] >= 0
        }
    }

    pub fn is_expert_ready(&self, il: usize, e: u32) -> bool {
        if il >= self.streamed_layers.len() {
            return false;
        }
        let sl = &self.streamed_layers[il];
        if sl.pool_idx < 0 || e as usize >= sl.slot_of.len() {
            return false;
        }
        let s = sl.slot_of[e as usize];
        s >= 0 && self.moe_pools[sl.pool_idx as usize].slot_pending[s as usize].load(Ordering::Acquire) == 0
    }

    pub fn on_gpu_idle(&mut self) {
        self.gpu_pinned_tick = 0;
    }

    fn alloc_moe_pools(&mut self) {
        for pool in &mut self.moe_pools {
            let per_buf = (CHUNK_BYTES / pool.slot_bytes).max(1);
            pool.slots.clear();
            pool.slots.reserve(pool.n_slots);
            pool.slot_pending = (0..pool.n_slots).map(|_| AtomicI32::new(0)).collect();
            let mut rem = pool.n_slots;
            while rem > 0 {
                let take = rem.min(per_buf);
                let bbytes = take * pool.slot_bytes;
                let buf = self.vk.alloc(bbytes, "moe cache", false);
                self.gpu_bytes += buf.size;
                for s in 0..take {
                    let off = s * pool.slot_bytes;
                    let addr_gu = buf.addr + off as u64;
                    let host_gu = unsafe { buf.host.add(off) };
                    pool.slots.push(MoeSlot {
                        addr_gu,
                        addr_dn: addr_gu + pool.gu_bytes as u64,
                        host_gu,
                        host_dn: unsafe { host_gu.add(pool.gu_bytes) },
                        layer: -1,
                        expert: -1,
                        last_use: 0,
                        prefetched: false,
                    });
                }
                pool.bufs.push(buf);
                rem -= take;
            }
        }
        for sl in &mut self.streamed_layers {
            if sl.pool_idx >= 0 {
                sl.slot_of.fill(-1);
            }
        }
    }

    fn drop_page_cache(&self, keep_tok_embd: bool) {
        let f = &self.file;
        let map = f.as_slice().as_ptr() as *mut u8;
        let pg = 4096usize;
        unsafe {
            if !keep_tok_embd {
                libc::madvise(map as *mut libc::c_void, f.map_size, libc::MADV_DONTNEED);
                libc::posix_fadvise(f.fd, 0, f.map_size as libc::off_t, libc::POSIX_FADV_DONTNEED);
                return;
            }
            let off = self.tok_embd.file_offset;
            let lo = off & !(pg - 1);
            let hi = f.map_size.min((off + self.tok_embd.nbytes + pg - 1) & !(pg - 1));
            if lo > 0 {
                libc::madvise(map as *mut libc::c_void, lo, libc::MADV_DONTNEED);
                libc::posix_fadvise(f.fd, 0, lo as libc::off_t, libc::POSIX_FADV_DONTNEED);
            }
            if hi < f.map_size {
                libc::madvise(map.add(hi) as *mut libc::c_void, f.map_size - hi, libc::MADV_DONTNEED);
                libc::posix_fadvise(f.fd, hi as libc::off_t, (f.map_size - hi) as libc::off_t, libc::POSIX_FADV_DONTNEED);
            }
            libc::madvise(map.add(lo) as *mut libc::c_void, hi - lo, libc::MADV_WILLNEED);
        }
    }

    pub fn unload_experts(&mut self, verbose: bool) {
        if !self.experts_loaded {
            return;
        }
        self.drain_prefetch();
        unsafe {
            let _ = self.vk.device().device_wait_idle();
        }
        let mut freed = 0usize;
        for c in self.moe_chunks.drain(..) {
            freed += c.buf.size;
            self.gpu_bytes -= c.used;
        }
        for il in 0..self.hp.n_layer {
            if !self.pinned_layers[il] {
                continue;
            }
            let l = &mut self.layers[il];
            (l.gate_up.q, l.gate_up.s, l.gate_up.h) = (0, 0, 0);
            (l.down.q, l.down.s, l.down.h) = (0, 0, 0);
        }
        for p in &mut self.moe_pools {
            for b in p.bufs.drain(..) {
                freed += b.size;
                self.gpu_bytes -= b.size;
            }
            p.slots.clear();
            p.slot_pending = Box::new([]);
        }
        for sl in &mut self.streamed_layers {
            if sl.pool_idx >= 0 {
                sl.slot_of.fill(-1);
            }
        }
        self.experts_loaded = false;
        self.drop_page_cache(true);
        if verbose {
            eprintln!(
                "[server] unloaded MoE experts (freed {:.2} GiB, {:.2} GiB remaining on GPU)",
                freed as f64 / GIB,
                self.vk.allocated() as f64 / GIB
            );
        }
    }

    pub fn reload_experts(&mut self, verbose: bool) {
        if self.experts_loaded {
            return;
        }
        let t0 = now_s();
        // Pre-size moe_chunks tightly around pinned layers so there is zero wasted chunk slack
        let mut pin_list = Vec::new();
        let mut layer_sz = vec![0usize; self.hp.n_layer];
        let e = self.hp.n_expert as u64;
        for il in 0..self.hp.n_layer {
            if !self.pinned_layers[il] {
                continue;
            }
            pin_list.push(il);
            let lg = &self.layers[il].gate_up;
            let ld = &self.layers[il].down;
            layer_sz[il] = [lg.es_q, lg.es_s, lg.es_h, ld.es_q, ld.es_s, ld.es_h]
                .iter()
                .map(|&x| align256((x * e) as usize))
                .sum();
        }
        let mut idx = 0;
        while idx < pin_list.len() {
            let mut bin_sz = 0usize;
            let mut j = idx;
            while j < pin_list.len() && (bin_sz == 0 || bin_sz + layer_sz[pin_list[j]] <= CHUNK_BYTES) {
                bin_sz += layer_sz[pin_list[j]];
                j += 1;
            }
            self.moe_chunks.push(Chunk { buf: self.vk.alloc(bin_sz, "moe weights", false), used: 0 });
            let mut al = moe_alloc(&self.vk, &mut self.moe_chunks, &mut self.gpu_bytes);
            for &il in &pin_list[idx..j] {
                let l = &mut self.layers[il];
                let esc_gu = l.gate_up.exp_scale;
                let esc_dn = l.down.exp_scale;
                l.gate_up = upload_mat(&self.file, &[&self.moe_src_gu[il]], false, None, &mut al);
                l.down = upload_mat(&self.file, &[&self.moe_src_dn[il]], false, None, &mut al);
                l.gate_up.exp_scale = esc_gu;
                l.down.exp_scale = esc_dn;
            }
            idx = j;
        }
        self.alloc_moe_pools();
        self.drop_page_cache(true);
        self.experts_loaded = true;
        if verbose {
            eprintln!(
                "[server] reloaded MoE experts ({:.2} GiB on GPU) in {:.2} s",
                self.vk.allocated() as f64 / GIB,
                now_s() - t0
            );
        }
    }

    /// Pick the lowest-priority evictable slot of pool `pidx` (empty slots first), or -1.
    /// `skip(slot)` excludes slots currently pinned for this batch / read by the GPU.
    fn pick_victim(&self, pidx: usize, skip: impl Fn(&MoeSlot) -> bool) -> i32 {
        let pool = &self.moe_pools[pidx];
        let mut best = -1i32;
        let mut best_t = u64::MAX;
        let mut best_score = 1e30f32;
        for (s, cand) in pool.slots.iter().enumerate() {
            if skip(cand) {
                continue;
            }
            if pool.slot_pending[s].load(Ordering::Acquire) > 0 {
                continue;
            }
            if cand.layer < 0 {
                return s as i32; // empty slot
            }
            if self.cache_lambda > 0.0 {
                let csl = &self.streamed_layers[cand.layer as usize];
                let score = csl.visit_weight * csl.freq[cand.expert as usize];
                if score < best_score || (score == best_score && cand.last_use < best_t) {
                    best_score = score;
                    best_t = cand.last_use;
                    best = s as i32;
                }
            } else if cand.last_use < best_t {
                best_t = cand.last_use;
                best = s as i32;
            }
        }
        best
    }

    /// Build the gate_up + down read jobs for expert `e` landing in slot `slot` of layer `il`'s pool.
    fn expert_jobs(&self, il: usize, e: u32, slot: usize, jobs: &mut Vec<IoJob>) {
        let sl = &self.streamed_layers[il];
        let pool = &self.moe_pools[sl.pool_idx as usize];
        let (gu, dn) = (&self.layers[il].gate_up, &self.layers[il].down);
        let (src_gu, src_dn) = (sl.src_gu.as_ref().unwrap(), sl.src_dn.as_ref().unwrap());
        let (egu, edn) = (expert_bytes(src_gu), expert_bytes(src_dn));
        let sp = &pool.slots[slot];
        let cnt = &pool.slot_pending[slot] as *const AtomicI32;
        jobs.push(make_job(
            src_gu.file_offset as u64 + e as u64 * egu as u64,
            egu,
            src_gu,
            gu,
            sp.host_gu,
            is_raw_copy_type(gu.ty, gu.raw_layout),
            cnt,
        ));
        jobs.push(make_job(
            src_dn.file_offset as u64 + e as u64 * edn as u64,
            edn,
            src_dn,
            dn,
            sp.host_dn,
            is_raw_copy_type(dn.ty, dn.raw_layout),
            cnt,
        ));
    }

    /// Assign slot `best` to expert `e` of layer `il`, evicting its previous occupant.
    fn assign_slot(&mut self, il: usize, pidx: usize, best: usize, e: u32, last_use: u64, prefetched: bool) {
        let old = self.moe_pools[pidx].slots[best];
        if old.layer >= 0 {
            self.streamed_layers[old.layer as usize].slot_of[old.expert as usize] = -1;
        }
        let slot = &mut self.moe_pools[pidx].slots[best];
        slot.layer = il as i32;
        slot.expert = e as i32;
        slot.last_use = last_use;
        slot.prefetched = prefetched;
        self.streamed_layers[il].slot_of[e as usize] = best as i32;
        self.moe_pools[pidx].slot_pending[best].store(2, Ordering::Relaxed);
    }

    pub fn ensure_experts(
        &mut self,
        il: usize,
        unique_ids: &[u32],
        counts: &[u16],
        n_tok: usize,
        out_gu: &mut [u64],
        out_dn: &mut [u64],
    ) {
        let n_unique = unique_ids.len();
        if n_unique == 0 {
            return;
        }
        if !self.experts_loaded {
            self.reload_experts(true);
        }
        if n_tok > 1 {
            self.drain_prefetch();
        }
        let pidx = self.streamed_layers[il].pool_idx as usize;
        self.lru_tick += 1;
        let tick = self.lru_tick;

        // Update exponentially decayed activation frequency (LRFU), scale-invariant across prefill and decode
        if self.cache_lambda > 0.0 && n_tok > 0 {
            let lam = self.cache_lambda;
            let dec = if n_tok == 1 { lam } else { lam.powf(n_tok as f32) };
            let add_scale = if n_tok == 1 { 1.0 } else { (1.0 - dec) / (n_tok as f32 * (1.0 - lam)) };
            for (e, fr) in self.streamed_layers[il].freq.iter_mut().enumerate() {
                *fr = *fr * dec + counts[e] as f32 * add_scale;
            }
        }

        if let Some(r) = self.reader.as_mut()
            && r.use_uring
        {
            r.poll();
        }

        let mut misses: Vec<(u32, usize)> = Vec::with_capacity(n_unique);
        let mut wait_ptrs: Vec<*const AtomicI32> = Vec::with_capacity(n_unique);

        // 1. Pin all hits (including already-completed or in-flight prefetches) first so they cannot be evicted
        for &e in unique_ids {
            let s = self.streamed_layers[il].slot_of[e as usize];
            if s >= 0 {
                let pool = &mut self.moe_pools[pidx];
                let slot = &mut pool.slots[s as usize];
                slot.last_use = tick;
                if slot.prefetched {
                    slot.prefetched = false;
                    self.moe_stats.prefetch_hits += 1;
                }
                out_gu[e as usize] = slot.addr_gu;
                out_dn[e as usize] = slot.addr_dn;
                self.moe_stats.hits += 1;
                if pool.slot_pending[s as usize].load(Ordering::Acquire) > 0 {
                    wait_ptrs.push(&pool.slot_pending[s as usize]);
                }
            } else {
                misses.push((e, usize::MAX));
            }
        }
        if misses.is_empty() && wait_ptrs.is_empty() {
            self.gpu_pinned_tick = tick;
            return;
        }

        let t0 = now_s();
        let (exp_gu_bytes, exp_dn_bytes) = {
            let sl = &self.streamed_layers[il];
            (expert_bytes(sl.src_gu.as_ref().unwrap()), expert_bytes(sl.src_dn.as_ref().unwrap()))
        };

        // 2. Evict lowest-priority ready slots (last_use < tick and slot_pending == 0) for each demand miss
        for miss in &mut misses {
            let mut best = self.pick_victim(pidx, |c| c.last_use >= tick);
            if best < 0 {
                // Fallback: drain any straggler prefetches if every non-pinned slot happened to be in-flight
                self.drain_prefetch();
                let pool = &self.moe_pools[pidx];
                best = pool.slots.iter().position(|s| s.last_use < tick).map_or(-1, |s| s as i32);
                if best < 0 {
                    die!("moe cache exhausted (slots={}, need={})", pool.slots.len(), n_unique);
                }
            }
            let best = best as usize;
            let e = miss.0;
            self.assign_slot(il, pidx, best, e, tick, false);
            let slot = &self.moe_pools[pidx].slots[best];
            out_gu[e as usize] = slot.addr_gu;
            out_dn[e as usize] = slot.addr_dn;
            miss.1 = best;
            wait_ptrs.push(&self.moe_pools[pidx].slot_pending[best]);
        }

        // 3. Submit demand misses at top priority & wait ONLY for this layer's needed slots
        let mut jobs: Vec<IoJob> = Vec::with_capacity(misses.len() * 2);
        for &(e, s) in &misses {
            self.expert_jobs(il, e, s, &mut jobs);
        }
        let (mut batch_io, mut batch_rep) = (0.0f64, 0.0f64);
        let reader = self.reader.as_mut().unwrap();
        if reader.use_uring {
            if !jobs.is_empty() {
                reader.enqueue(&jobs, false);
            }
            reader.wait_for(&wait_ptrs, &mut batch_io, &mut batch_rep);
        } else {
            reader.run_batch_fallback(&jobs, &mut batch_io, &mut batch_rep);
        }

        let n_miss = misses.len() as u64;
        self.gpu_pinned_tick = tick;
        self.moe_stats.misses += n_miss;
        self.moe_stats.bytes_streamed += n_miss * self.moe_pools[pidx].slot_bytes as u64;
        self.moe_stats.bytes_io += n_miss * (exp_gu_bytes + exp_dn_bytes) as u64;
        self.moe_stats.io_s += batch_io;
        self.moe_stats.repack_s += batch_rep;
        self.moe_stats.stream_s += now_s() - t0;
    }

    pub fn prefetch_experts(&mut self, il: usize, pred_ids: &[u32], max_prefetch: usize) {
        if max_prefetch == 0 || pred_ids.is_empty() || !self.experts_loaded {
            return;
        }
        if !self.reader.as_ref().is_some_and(|r| r.use_uring) {
            return;
        }
        if il >= self.streamed_layers.len() || self.streamed_layers[il].pool_idx < 0 {
            return;
        }
        let pidx = self.streamed_layers[il].pool_idx as usize;
        self.reader.as_mut().unwrap().poll();

        let (exp_gu_bytes, exp_dn_bytes) = {
            let sl = &self.streamed_layers[il];
            (expert_bytes(sl.src_gu.as_ref().unwrap()), expert_bytes(sl.src_dn.as_ref().unwrap()))
        };
        let mut jobs: Vec<IoJob> = Vec::with_capacity(32);
        let mut n_iss = 0usize;
        let cap = max_prefetch.min(16);
        let pin = self.gpu_pinned_tick;

        for &e in pred_ids {
            if n_iss >= cap {
                break;
            }
            if e as usize >= self.hp.n_expert || self.streamed_layers[il].slot_of[e as usize] >= 0 {
                continue;
            }
            // pinned slots (last_use >= pin) are currently read by GPU
            let best = self.pick_victim(pidx, |c| pin > 0 && c.last_use >= pin);
            if best < 0 {
                break;
            }
            let best = best as usize;
            let last_use = if pin > 0 { pin - 1 } else { self.lru_tick };
            self.assign_slot(il, pidx, best, e, last_use, true);
            self.expert_jobs(il, e, best, &mut jobs);
            n_iss += 1;
        }
        if n_iss > 0 {
            self.reader.as_mut().unwrap().enqueue(&jobs, true);
            let n = n_iss as u64;
            self.moe_stats.prefetch_issued += n;
            self.moe_stats.bytes_streamed += n * self.moe_pools[pidx].slot_bytes as u64;
            self.moe_stats.bytes_io += n * (exp_gu_bytes + exp_dn_bytes) as u64;
        }
    }

    pub fn poll_prefetch(&mut self) {
        if let Some(r) = self.reader.as_mut() {
            r.poll();
        }
    }

    pub fn has_active_prefetch(&self) -> bool {
        self.reader.as_ref().is_some_and(|r| r.has_active_io())
    }

    pub fn drain_prefetch(&mut self) {
        if let Some(r) = self.reader.as_mut() {
            r.drain_all();
        }
    }
}

impl Drop for Model {
    fn drop(&mut self) {
        // Drain and stop the reader before the GPU slots it writes into are released.
        self.reader = None;
        if self.direct_fd >= 0 {
            unsafe { libc::close(self.direct_fd) };
            self.direct_fd = -1;
        }
    }
}

/// strtof-like: parse the longest valid float prefix (0.0 if none).
fn parse_f32_prefix(s: &str) -> f32 {
    let s = s.trim_start();
    (1..=s.len()).rev().filter(|&i| s.is_char_boundary(i)).find_map(|i| s[..i].parse::<f32>().ok()).unwrap_or(0.0)
}

