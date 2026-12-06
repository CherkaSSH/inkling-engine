// DSpark speculative drafter for Inkling-2-Mini (DFlare 4-tap mixing + 3-layer bidirectional block transformer +
// recurrent RNNHead Markov sampler with folded output projection).
use std::sync::Arc;

use ash::vk;

use crate::die;
use crate::engine::Engine;
use crate::gguf::{
    GgufFile, GgufTensor, T_BF16, T_F16, T_F32, T_IQ1_S, T_NVFP4, T_Q2_0, T_Q2_K, T_Q4_K, T_Q5_0, T_Q6_K,
    T_Q8_0, qtype, row_bytes,
};
use crate::iq1s_grid::repack_iq1s_block;
use crate::model::{GpuMat, Model};
use crate::util::{as_bytes, bf16_to_f32, f32_to_fp16, fp16_to_f32, now_s};
use crate::vk::{VkBuffer, VkContext, VkPipeline};

pub use crate::sampler::DsparkDraw;

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct MvPush {
    wq: u64,
    ws: u64,
    wh: u64,
    wg: u64,
    x0: u64,
    x1: u64,
    x2: u64,
    y: u64,
    e0: u64,
    e1: u64,
    e2: u64,
    e3: u64,
    k: u32,
    m: u32,
    b1: u32,
    b2: u32,
    xstride: u32,
    ystride: u32,
    blk_row: u32,
    yoff: u32,
    pos0: u32,
    chan_off: u32,
    ring: u32,
    blockstart: u32,
    cap: f32,
    ntok: u32,
    ring_stride: u32,
    nwg: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct XmxPush {
    wq: u64,
    ws: u64,
    wh: u64,
    wg: u64,
    x: u64,
    y: u64,
    k: u32,
    m: u32,
    blk_row: u32,
    ntok: u32,
    xstride: u32,
    ystride: u32,
    yoff: u32,
    r_begin: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct MixPush {
    taps: u64,
    alpha: u64,
    nw: [u64; 4],
    outq: u64,
    out16: u64,
    frnn: u64,
    tap_stride: u32,
    ntok: u32,
    pos0: u32,
    frnn_ring: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct KvStorePush {
    kv: u64,
    knorm: u64,
    kc: u64,
    vc: u64,
    pos0: u32,
    cells: u32,
    rope_theta: f32,
    pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct QkRopePush {
    qkv: u64,
    qnorm: u64,
    knorm: u64,
    pos0: u32,
    rope_theta: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct AttnPush {
    qkv: u64,
    kc: u64,
    vc: u64,
    part: u64,
    pos0: u32,
    cells: u32,
    window: u32,
    nsplit: u32,
    scale: f32,
    pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct CombPush {
    part: u64,
    outq: u64,
    nsplit: u32,
    pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct ElemNormPush {
    x: u64,
    add: u64,
    nw: u64,
    o: u64,
    oq: u64,
    x_off: u32,
    pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct ElemSwigluPush {
    gu: u64,
    oq: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct ElemFoldPush {
    src: u64,
    wq: u64,
    ws: u64,
    n_vocab: u32,
    blk_off: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct RnnStaticPush {
    wrnn: u64,
    bias: u64,
    hid: u64,
    frnn: u64,
    stat: u64,
    frnn_slot: u32,
    pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct RnnStepPush {
    wrnn: u64,
    w1: u64,
    stat: u64,
    state: u64,
    prev: u64,
    latent_q8: u64,
    step: u32,
    pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct MarkovP0Push {
    wq: u64,
    ws: u64,
    bfold: u64,
    base: u64,
    latent_q8: u64,
    logits: u64,
    wg_max_v: u64,
    wg_max_i: u64,
    n_vocab: u32,
    softcap: f32,
    inv_temp: f32,
    pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct MarkovP1Push {
    wg_max_v: u64,
    wg_max_i: u64,
    prev: u64,
    out_toks: u64,
    cand_v: u64,
    cand_i: u64,
    cand_cnt: u64,
    step: u32,
    inv_temp: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct MarkovP2Push {
    logits: u64,
    cand_v: u64,
    cand_i: u64,
    cand_cnt: u64,
    n_vocab: u32,
    inv_temp: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct MarkovP3Push {
    cand_v: u64,
    cand_i: u64,
    cand_cnt: u64,
    prev: u64,
    out_toks: u64,
    out_draws: u64,
    step: u32,
    inv_temp: f32,
    uniform_u: f32,
    pad0: u32,
}

const _: () = {
    assert!(size_of::<MvPush>() == 160);
    assert!(size_of::<XmxPush>() == 80);
    assert!(size_of::<MixPush>() == 88);
    assert!(size_of::<KvStorePush>() == 48);
    assert!(size_of::<QkRopePush>() == 32);
    assert!(size_of::<AttnPush>() == 56);
    assert!(size_of::<CombPush>() == 24);
    assert!(size_of::<ElemNormPush>() == 48);
    assert!(size_of::<ElemSwigluPush>() == 16);
    assert!(size_of::<ElemFoldPush>() == 32);
    assert!(size_of::<RnnStaticPush>() == 48);
    assert!(size_of::<RnnStepPush>() == 56);
    assert!(size_of::<MarkovP0Push>() == 80);
    assert!(size_of::<MarkovP1Push>() == 64);
    assert!(size_of::<MarkovP2Push>() == 40);
    assert!(size_of::<MarkovP3Push>() == 64);
    assert!(size_of::<DsparkDraw>() == 520);
};

const MV_WG: u32 = 64;
const R_ROWS: u32 = 2;

#[inline]
const fn blob(k: u32) -> u32 {
    k + k / 2
}

#[inline]
const fn align256(n: usize) -> usize {
    (n + 255) & !255usize
}

fn tname(t: u32) -> &'static str {
    match t {
        T_Q4_K => "Q4_K",
        T_Q6_K => "Q6_K",
        T_Q8_0 => "Q8_0",
        T_Q5_0 => "Q5_0",
        T_Q2_0 => "Q2_0",
        T_Q2_K => "Q2_K",
        T_IQ1_S => "IQ1_S",
        T_NVFP4 => "NVFP4",
        T_BF16 => "BF16",
        T_F16 => "F16",
        _ => die!("dspark: no kernel for weight type {t}"),
    }
}

fn unit_of(t: u32) -> u32 {
    match t {
        T_Q4_K | T_Q2_K | T_Q8_0 | T_Q5_0 => 32,
        T_Q6_K | T_Q2_0 | T_IQ1_S | T_NVFP4 | T_BF16 | T_F16 => 16,
        _ => die!("dspark: no unit size for type {t}"),
    }
}

fn lpr_for(t: u32, k: u32) -> u32 {
    let units = k / unit_of(t);
    if units.is_multiple_of(8) && units >= 48 {
        8
    } else if units.is_multiple_of(16) {
        16
    } else {
        4
    }
}

fn mvq_name(t: u32, nt: usize, epi: i32, lpr: u32, r: u32) -> String {
    format!("mvq_{}_n{nt}_e{epi}_l{lpr}_r{r}", tname(t))
}

fn parallel_rows<F: Fn(i64, i64) + Sync>(n: i64, f: F) {
    let nt = 8.min(1.max(n / 64));
    if nt == 1 {
        f(0, n);
        return;
    }
    std::thread::scope(|s| {
        for i in 0..nt {
            let (a, b) = (n * i / nt, n * (i + 1) / nt);
            let f = &f;
            s.spawn(move || f(a, b));
        }
    });
}

#[inline]
fn rd_u16(d: &[u8], i: usize) -> u16 {
    u16::from_le_bytes([d[2 * i], d[2 * i + 1]])
}

#[inline]
fn rd_f32(d: &[u8], i: usize) -> f32 {
    f32::from_le_bytes(d[4 * i..4 * i + 4].try_into().unwrap())
}

/// Reads element `i` of a BF16/F16/F32 tensor as f32 (None for other types).
#[inline]
fn rd_float(ty: u32, d: &[u8], i: usize) -> Option<f32> {
    match ty {
        T_BF16 => Some(bf16_to_f32(rd_u16(d, i))),
        T_F16 => Some(fp16_to_f32(rd_u16(d, i))),
        T_F32 => Some(rd_f32(d, i)),
        _ => None,
    }
}

/// C lrintf (round half to even) followed by clamp to [-127, 127].
#[inline]
fn q8(v: f32) -> i32 {
    (v.round_ties_even() as i32).clamp(-127, 127)
}

/// Host pointer that may be shared across row-parallel workers writing disjoint ranges.
#[derive(Clone, Copy)]
struct HostPtr(*mut u8);
unsafe impl Send for HostPtr {}
unsafe impl Sync for HostPtr {}

impl HostPtr {
    /// SAFETY: caller guarantees [off, off + len) lies in the mapped allocation and is not aliased concurrently.
    #[inline]
    unsafe fn slice(self, off: usize, len: usize) -> &'static mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.0.add(off), len) }
    }
}

#[derive(Clone, Copy)]
struct Alloc {
    addr: u64,
    host: HostPtr,
}

#[derive(Clone, Copy, Default)]
struct LayerT {
    kv_ctx: GpuMat,
    qkv: GpuMat,
    wo: GpuMat,
    gate_up: GpuMat,
    down: GpuMat,
    attn_norm: u64,
    ffn_norm: u64,
    dflare_norm: u64,
    q_norm: u64,
    k_norm: u64,
    k_ctx_norm: u64,
    is_swa: bool,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct DsparkTiming {
    pub inject_s: f64,
    pub draft_s: f64,
    pub inject_calls: i32,
    pub draft_calls: i32,
}

pub struct Dspark {
    pub block_size: usize,
    pub n_vocab: usize,
    pub timing: DsparkTiming,

    vk: Arc<VkContext>,
    n_layer: usize,
    n_embd: usize,
    n_head: usize,
    n_head_kv: usize,
    head_dim: usize,
    swa_window: usize,
    softcap: f32,
    rope_theta: f32,
    markov_rank: usize,

    layers: Vec<LayerT>,
    mask_embd: Vec<f32>,

    weights_buf: VkBuffer,
    w_used: usize,

    b_alpha: u64,
    b_dspark_norm: u64,
    b_output_norm: u64,
    b_w1: u64,
    b_wrnn: u64,
    b_brnn: u64,
    b_wfold_q: u64,
    b_wfold_s: u64,
    b_bfold: u64,

    kv_bufs: Vec<VkBuffer>,
    k_cache: Vec<u64>,
    v_cache: Vec<u64>,
    cells: Vec<u32>,
    frnn_buf: VkBuffer,
    saved: Vec<Option<VkBuffer>>,

    act_buf: VkBuffer,
    out_buf: VkBuffer,
    b_mix16: u64,
    b_mixq: u64,
    b_kv_tmp: u64,
    b_x: u64,
    iq1s_grid: u64,
    b_tmp: u64,
    b_xq: u64,
    b_qkv: u64,
    b_part: u64,
    b_attnq: u64,
    b_gu: u64,
    b_actq: u64,
    b_hid_f32: u64,
    b_hid_q: u64,
    b_base_logits: u64,
    b_static: u64,
    b_rnn_state: u64,
    b_prev: u64,
    b_latent_q8: u64,
    b_logits: u64,
    b_wg_max_v: u64,
    b_wg_max_i: u64,
    b_cand_v: u64,
    b_cand_i: u64,
    b_cand_cnt: u64,
    o_x: usize,
    o_prev: usize,
    b_out_toks: u64,
    b_out_draws: u64,
    o_out_toks: usize,
    o_out_draws: usize,
}

impl Dspark {
    pub const BLOCK: usize = 8;
    pub const MAX_DRAFT: usize = 7;
    pub const FRNN_RING: usize = 16;
    pub const NSPLIT_MAX: usize = 64;

    pub fn new(
        path: &str,
        m: &Model,
        e: &mut Engine,
        vk: Arc<VkContext>,
        n_ctx: usize,
        verbose: bool,
    ) -> Self {
        let t0 = now_s();
        let f = GgufFile::open(path);
        let arch = f.get_str("general.architecture").to_string();
        if arch != "dflash" {
            die!("dspark: expected architecture 'dflash', got '{arch}'");
        }
        let key = |k: &str| format!("{arch}.{k}");
        let n_layer = f.get_int(&key("block_count")) as usize;
        let n_embd = f.get_int(&key("embedding_length")) as usize;
        let n_ff = f.get_int(&key("feed_forward_length")) as usize;
        let n_head = f.get_int(&key("attention.head_count")) as usize;
        let n_head_kv = f.get_int(&key("attention.head_count_kv")) as usize;
        let head_dim = f.get_int(&key("attention.key_length")) as usize;
        let rope_theta = f.get_float_or(&key("rope.freq_base"), 1e6) as f32;
        let softcap =
            f.get_float_or(&key("final_logit_softcapping"), m.hp.softcap as f64) as f32;
        let block_size = f.get_int_or(&key("block_size"), Self::BLOCK as i64) as usize;
        let swa_window = f.get_int_or(&key("attention.sliding_window"), 1024) as usize;
        let swa_cells = swa_window + e.max_t;
        let n_vocab = m.hp.n_vocab;

        if n_layer != 3
            || n_embd != 2304
            || n_ff != 9216
            || n_head != 24
            || n_head_kv != 8
            || head_dim != 128
            || block_size != Self::BLOCK
        {
            die!(
                "dspark: unsupported drafter dimensions (L={n_layer} E={n_embd} FF={n_ff} H={n_head}/{n_head_kv} D={head_dim} B={block_size})"
            );
        }

        let mut swa_pat = vec![false; n_layer];
        if f.has(&key("attention.sliding_window_pattern")) {
            let pat = f.get_bool_arr(&key("attention.sliding_window_pattern"));
            for (l, p) in swa_pat.iter_mut().zip(pat.iter()) {
                *l = *p;
            }
        }

        let t_w1 = f.tensor("markov_w1.weight");
        let t_joint_w = f.tensor("joint_proj.weight");
        let t_joint_b = f.tensor("joint_proj.bias");
        let t_ho_w = f.tensor("dspark_hidden_out.weight");
        let t_ho_b = f.tensor("dspark_hidden_out.bias");
        let t_fuse = f.tensor("dspark_fuse.weight");
        let t_mask = f.tensor("mask_embd.weight");
        let markov_rank = t_w1.ne[0] as usize;
        if markov_rank != 256 {
            die!("dspark: expected markov_rank 256, got {markov_rank}");
        }

        // Mask embedding stays on CPU for direct copy into block slots 1..7
        let md = f.tensor_data(t_mask);
        let mask_embd: Vec<f32> = (0..n_embd)
            .map(|i| {
                rd_float(t_mask.ty, md, i).unwrap_or_else(|| {
                    die!("dspark: unsupported mask_embd type {}", qtype(t_mask.ty).name)
                })
            })
            .collect();

        // Compute exact weight buffer size
        let mut w_cap = 0usize;
        w_cap += align256(16 * 4);
        w_cap += align256(n_embd * 4) * 2;
        w_cap += align256(t_w1.ne[1] as usize * markov_rank * 2);
        w_cap += align256(768 * 5120 * 2);
        w_cap += align256(768 * 4);
        w_cap += align256(n_vocab * 8 * 32);
        w_cap += align256(n_vocab * 8 * 2);
        w_cap += align256(n_vocab * 4);
        for _ in 0..n_layer {
            w_cap += align256(n_embd * 4) * 3 + align256(head_dim * 4) * 3;
            w_cap += align256(n_embd * 2048 * 2)
                + align256(n_embd * 5120 * 2)
                + align256(3072 * n_embd * 2)
                + align256(n_embd * 18432 * 2)
                + align256(9216 * n_embd * 2);
        }
        let weights_buf = vk.alloc(w_cap, "dspark weights", false);

        // Placeholder buffers are replaced below; construct struct progressively.
        let mut d = Dspark {
            block_size,
            n_vocab,
            timing: DsparkTiming::default(),
            vk: vk.clone(),
            n_layer,
            n_embd,
            n_head,
            n_head_kv,
            head_dim,
            swa_window,
            softcap,
            rope_theta,
            markov_rank,
            layers: Vec::new(),
            mask_embd,
            weights_buf,
            w_used: 0,
            b_alpha: 0,
            b_dspark_norm: 0,
            b_output_norm: 0,
            b_w1: 0,
            b_wrnn: 0,
            b_brnn: 0,
            b_wfold_q: 0,
            b_wfold_s: 0,
            b_bfold: 0,
            kv_bufs: Vec::new(),
            k_cache: Vec::new(),
            v_cache: Vec::new(),
            cells: Vec::new(),
            frnn_buf: vk.alloc(Self::FRNN_RING * n_embd * 4, "dspark frnn", false),
            saved: Vec::new(),
            act_buf: vk.alloc(1, "dspark act placeholder", false),
            out_buf: vk.alloc(1, "dspark out placeholder", true),
            b_mix16: 0,
            b_mixq: 0,
            b_kv_tmp: 0,
            b_x: 0,
            b_tmp: 0,
            b_xq: 0,
            b_qkv: 0,
            b_part: 0,
            b_attnq: 0,
            b_gu: 0,
            b_actq: 0,
            b_hid_f32: 0,
            b_hid_q: 0,
            b_base_logits: 0,
            b_static: 0,
            b_rnn_state: 0,
            b_prev: 0,
            b_latent_q8: 0,
            b_logits: 0,
            b_wg_max_v: 0,
            b_wg_max_i: 0,
            b_cand_v: 0,
            b_cand_i: 0,
            b_cand_cnt: 0,
            o_x: 0,
            o_prev: 0,
            iq1s_grid: m.iq1s_grid,
            b_out_toks: 0,
            b_out_draws: 0,
            o_out_toks: 0,
            o_out_draws: 0,
        };

        // Softmax dspark_fuse [4, 4] along ne0 (each row sums to 1)
        {
            let a = d.w_alloc(16 * 4);
            d.b_alpha = a.addr;
            let src = f.tensor_data(t_fuse);
            let dst = unsafe { a.host.slice(0, 64) };
            let mut out = [0f32; 16];
            for r in 0..4 {
                let mut mx = -1e30f32;
                for k in 0..4 {
                    mx = mx.max(rd_f32(src, r * 4 + k));
                }
                let mut sum = 0.0f32;
                for k in 0..4 {
                    out[r * 4 + k] = (rd_f32(src, r * 4 + k) - mx).exp();
                    sum += out[r * 4 + k];
                }
                for k in 0..4 {
                    out[r * 4 + k] /= sum;
                }
            }
            for (i, v) in out.iter().enumerate() {
                dst[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
        }

        d.b_dspark_norm = d.upload_f32(&f, f.tensor("dspark_norm.weight"));
        d.b_output_norm = d.upload_f32(&f, f.tensor("output_norm.weight"));

        // Upload markov_w1 as raw BF16 [n_vocab_padded][256]
        {
            if t_w1.ty != T_BF16 {
                die!("dspark: markov_w1.weight expected BF16, got {}", qtype(t_w1.ty).name);
            }
            let a = d.w_alloc(t_w1.nbytes);
            d.b_w1 = a.addr;
            unsafe { a.host.slice(0, t_w1.nbytes) }.copy_from_slice(f.tensor_data(t_w1));
        }

        // Upload joint_proj.weight [768][5120] as F16
        {
            if t_joint_w.ne[0] != 5120 || t_joint_w.ne[1] != 768 {
                die!(
                    "dspark: unexpected joint_proj.weight shape [{}, {}]",
                    t_joint_w.ne[0],
                    t_joint_w.ne[1]
                );
            }
            const N: usize = 768 * 5120;
            let a = d.w_alloc(N * 2);
            d.b_wrnn = a.addr;
            let dst = unsafe { a.host.slice(0, N * 2) };
            let src = f.tensor_data(t_joint_w);
            match t_joint_w.ty {
                T_BF16 => {
                    for i in 0..N {
                        let h = f32_to_fp16(bf16_to_f32(rd_u16(src, i)));
                        dst[2 * i..2 * i + 2].copy_from_slice(&h.to_le_bytes());
                    }
                }
                T_F16 => dst.copy_from_slice(&src[..N * 2]),
                T_F32 => {
                    for i in 0..N {
                        let h = f32_to_fp16(rd_f32(src, i));
                        dst[2 * i..2 * i + 2].copy_from_slice(&h.to_le_bytes());
                    }
                }
                t => die!("dspark: unsupported joint_proj.weight type {}", qtype(t).name),
            }
        }
        d.b_brnn = d.upload_f32(&f, t_joint_b);

        // Allocate folded output head buffers
        d.b_wfold_q = d.w_alloc(n_vocab * 8 * 32).addr;
        d.b_wfold_s = d.w_alloc(n_vocab * 8 * 2).addr;
        d.b_bfold = d.w_alloc(n_vocab * 4).addr;

        // Upload 3 draft transformer layers
        let mut layers = vec![LayerT::default(); n_layer];
        for (l, lw) in layers.iter_mut().enumerate() {
            lw.is_swa = swa_pat[l];
            let tn = |suf: &str| f.tensor(&format!("blk.{l}.{suf}"));
            lw.attn_norm = d.upload_f32(&f, tn("attn_norm.weight"));
            lw.ffn_norm = d.upload_f32(&f, tn("ffn_norm.weight"));
            lw.dflare_norm = d.upload_f32(&f, tn("dflare_norm.weight"));
            lw.q_norm = d.upload_f32(&f, tn("attn_q_norm.weight"));
            lw.k_norm = d.upload_f32(&f, tn("attn_k_norm.weight"));
            lw.k_ctx_norm = d.upload_f32(&f, tn("attn_k_ctx_norm.weight"));
            lw.kv_ctx = d.upload_mat(&f, &[tn("attn_k_ctx.weight"), tn("attn_v_ctx.weight")]);
            lw.qkv = d.upload_mat(
                &f,
                &[tn("attn_q.weight"), tn("attn_k.weight"), tn("attn_v.weight")],
            );
            lw.wo = d.upload_mat(&f, &[tn("attn_output.weight")]);
            lw.gate_up = d.upload_mat(&f, &[tn("ffn_gate.weight"), tn("ffn_up.weight")]);
            lw.down = d.upload_mat(&f, &[tn("ffn_down.weight")]);
        }
        d.layers = layers;

        // Allocate persistent KV caches (f_rnn ring allocated above)
        let mut kv_total = 0usize;
        for l in 0..n_layer {
            let c = if d.layers[l].is_swa { swa_cells as u32 } else { n_ctx as u32 };
            d.cells.push(c);
            let half = align256(c as usize * n_head_kv * head_dim * 2);
            let b = vk.alloc(2 * half, "dspark kv", false);
            d.k_cache.push(b.addr);
            d.v_cache.push(b.addr + half as u64);
            d.kv_bufs.push(b);
            kv_total += 2 * half;
        }

        // Allocate scratch activation buffer
        let mut off = 0usize;
        let mut take = |bytes: usize| {
            let o = off;
            off += align256(bytes);
            o
        };
        let t = e.max_t;
        let bl = Self::BLOCK;
        let be = blob(n_embd as u32) as usize;
        let o_mix16 = take(3 * t * n_embd * 2);
        let o_mixq = take(3 * t * be);
        let o_kv_tmp = take(t * 2048 * 4);
        let o_x = take(bl * n_embd * 4);
        let o_tmp = take(bl * n_embd * 4);
        let o_xq = take(bl * be);
        let o_qkv = take(bl * 5120 * 4);
        let o_part = take(bl * n_head * Self::NSPLIT_MAX * 130 * 4);
        let o_attnq = take(bl * blob(3072) as usize);
        let o_gu = take(bl * 18432 * 4);
        let o_actq = take(bl * blob(9216) as usize);
        let o_hid_f32 = take(bl * n_embd * 4);
        let o_hid_q = take(bl * be);
        let o_base_logits = take(Self::MAX_DRAFT * n_vocab * 4);
        let o_static = take(Self::MAX_DRAFT * 768 * 4);
        let o_rnn_state = take(256 * 4);
        let o_prev = take(4);
        let o_latent_q8 = take(blob(256) as usize);
        let o_logits = take(n_vocab * 4);
        let o_wg_max_v = take(256 * 4);
        let o_wg_max_i = take(256 * 4);
        let o_cand_v = take(1024 * 4);
        let o_cand_i = take(1024 * 4);
        let o_cand_cnt = take(4);

        d.act_buf = vk.alloc(off, "dspark act", false);
        let ba = d.act_buf.addr;
        let at = |o: usize| ba + o as u64;
        d.b_mix16 = at(o_mix16);
        d.b_mixq = at(o_mixq);
        d.b_kv_tmp = at(o_kv_tmp);
        d.b_x = at(o_x);
        d.b_tmp = at(o_tmp);
        d.b_xq = at(o_xq);
        d.b_qkv = at(o_qkv);
        d.b_part = at(o_part);
        d.b_attnq = at(o_attnq);
        d.b_gu = at(o_gu);
        d.b_actq = at(o_actq);
        d.b_hid_f32 = at(o_hid_f32);
        d.b_hid_q = at(o_hid_q);
        d.b_base_logits = at(o_base_logits);
        d.b_static = at(o_static);
        d.b_rnn_state = at(o_rnn_state);
        d.b_prev = at(o_prev);
        d.b_latent_q8 = at(o_latent_q8);
        d.b_logits = at(o_logits);
        d.b_wg_max_v = at(o_wg_max_v);
        d.b_wg_max_i = at(o_wg_max_i);
        d.b_cand_v = at(o_cand_v);
        d.b_cand_i = at(o_cand_i);
        d.b_cand_cnt = at(o_cand_cnt);
        d.o_x = o_x;
        d.o_prev = o_prev;

        // Host-cached tiny output buffer for drafted tokens & draw distributions
        let o_toks = 0usize;
        let o_draws = align256(Self::BLOCK * 4);
        d.out_buf = vk.alloc(
            o_draws + align256(Self::BLOCK * size_of::<DsparkDraw>()),
            "dspark out",
            true,
        );
        d.b_out_toks = d.out_buf.addr + o_toks as u64;
        d.b_out_draws = d.out_buf.addr + o_draws as u64;
        d.o_out_toks = o_toks;
        d.o_out_draws = o_draws;

        // Enable target engine tap capture and fold W_fold / b_fold on GPU
        e.enable_taps();
        d.fold_output_proj(m, e, &f, t_ho_w, t_ho_b);

        if verbose {
            eprintln!(
                "dspark: {} layers, weights {:.0} MiB, kv {:.0} MiB, act {:.0} MiB, ready in {:.2} s",
                n_layer,
                d.w_used as f64 / 1048576.0,
                kv_total as f64 / 1048576.0,
                d.act_buf.size as f64 / 1048576.0,
                now_s() - t0
            );
        }
        d
    }

    fn w_alloc(&mut self, bytes: usize) -> Alloc {
        let bytes = align256(bytes);
        if self.w_used + bytes > self.weights_buf.size {
            die!(
                "dspark: weights buffer overflow ({} + {} > {})",
                self.w_used,
                bytes,
                self.weights_buf.size
            );
        }
        let a = Alloc {
            addr: self.weights_buf.addr + self.w_used as u64,
            host: HostPtr(unsafe { self.weights_buf.host.add(self.w_used) }),
        };
        self.w_used += bytes;
        a
    }

    fn upload_f32(&mut self, f: &GgufFile, t: &GgufTensor) -> u64 {
        let n = t.nelements() as usize;
        let a = self.w_alloc(n * 4);
        let dst = unsafe { a.host.slice(0, n * 4) };
        let src = f.tensor_data(t);
        match t.ty {
            T_F32 => dst[..t.nbytes].copy_from_slice(&src[..t.nbytes]),
            T_BF16 | T_F16 => {
                for i in 0..n {
                    let v = rd_float(t.ty, src, i).unwrap();
                    dst[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
                }
            }
            ty => die!(
                "dspark: {} unsupported float tensor type {}",
                t.name,
                qtype(ty).name
            ),
        }
        a.addr
    }

    fn upload_mat(&mut self, f: &GgufFile, parts: &[&GgufTensor]) -> GpuMat {
        let p0 = parts[0];
        let mut m = GpuMat { k: p0.ne[0] as u32, ..Default::default() };
        let mut m_rows: i64 = 0;
        for p in parts {
            if p.ne[0] != p0.ne[0] || p.ty != p0.ty {
                die!("dspark: mat group mismatch at {}", p.name);
            }
            m_rows += p.ne[1];
        }
        m.m = m_rows as u32;
        let kk = m.k as i64;

        // Quantize BF16/F16/F32 draft layer weights to Q8_0 on the fly so all draft kernels use uniform DP4A/XMX paths.
        if p0.ty == T_BF16 || p0.ty == T_F16 || p0.ty == T_F32 {
            m.ty = T_Q8_0;
            m.blk_row = m.k / 32;
            let nb = m.blk_row as i64;
            m.es_q = (m_rows * nb * 32) as u64;
            m.es_s = (m_rows * nb * 2) as u64;
            let aq = self.w_alloc(m.es_q as usize);
            let as_ = self.w_alloc(m.es_s as usize);
            m.q = aq.addr;
            m.s = as_.addr;
            let mut row0: i64 = 0;
            for p in parts {
                let rows = p.ne[1];
                let data = f.tensor_data(p);
                let ty = p.ty;
                parallel_rows(rows, |r0, r1| {
                    for r in r0..r1 {
                        let g0 = (row0 + r) * nb;
                        for b in 0..nb {
                            let mut tmp = [0f32; 32];
                            let mut amax = 0.0f32;
                            let base = (r * kk + b * 32) as usize;
                            for (i, t) in tmp.iter_mut().enumerate() {
                                let v = rd_float(ty, data, base + i).unwrap();
                                *t = v;
                                amax = amax.max(v.abs());
                            }
                            let d = amax / 127.0;
                            let id = if d > 0.0 { 1.0 / d } else { 0.0 };
                            let dh = f32_to_fp16(d);
                            let g = (g0 + b) as usize;
                            // SAFETY: each (row, block) is written by exactly one worker.
                            unsafe { as_.host.slice(g * 2, 2) }.copy_from_slice(&dh.to_le_bytes());
                            let dst = unsafe { aq.host.slice(g * 32, 32) };
                            for i in 0..32 {
                                dst[i] = q8(tmp[i] * id) as i8 as u8;
                            }
                        }
                    }
                });
                row0 += rows;
            }
            return m;
        }

        m.ty = p0.ty;
        let qi = qtype(m.ty);
        m.blk_row = m.k / qi.block_elems;
        let nb = m.blk_row as i64;
        let (bq, bs, bh): (usize, usize, usize) = match m.ty {
            T_Q4_K => (144, 0, 0),
            T_Q6_K => (212, 0, 0),
            T_Q8_0 => (32, 2, 0),
            T_Q5_0 => (16, 2, 4),
            T_Q2_0 => (16, 2, 0),
            T_Q2_K => (84, 0, 0),
            T_IQ1_S => (64, 2, 4),
            _ => die!("dspark: {} unsupported weight type {}", p0.name, qi.name),
        };
        let nblk = (m_rows * nb) as usize;
        m.es_q = (nblk * bq) as u64;
        m.es_s = (nblk * bs) as u64;
        m.es_h = (nblk * bh) as u64;
        let aq = self.w_alloc(m.es_q as usize);
        m.q = aq.addr;
        let mut as_ = Alloc { addr: 0, host: HostPtr(std::ptr::null_mut()) };
        let mut ah = as_;
        if bs != 0 {
            as_ = self.w_alloc(m.es_s as usize);
            m.s = as_.addr;
        }
        if bh != 0 {
            ah = self.w_alloc(m.es_h as usize);
            m.h = ah.addr;
        }

        let ty = m.ty;
        let block_bytes = qi.block_bytes as usize;
        let mut row0: i64 = 0;
        for p in parts {
            let rows = p.ne[1];
            let src_row = row_bytes(ty, p.ne[0]);
            let data = f.tensor_data(p);
            parallel_rows(rows, |r0, r1| {
                for r in r0..r1 {
                    let src = &data[r as usize * src_row..];
                    let g0 = (row0 + r) * nb;
                    for b in 0..nb as usize {
                        let blk = &src[b * block_bytes..(b + 1) * block_bytes];
                        let g = g0 as usize + b;
                        // SAFETY: each (row, block) is written by exactly one worker.
                        unsafe {
                            match ty {
                                T_Q4_K => aq.host.slice(g * 144, 144).copy_from_slice(&blk[..144]),
                                T_Q2_K => aq.host.slice(g * 84, 84).copy_from_slice(&blk[..84]),
                                T_Q6_K => {
                                    let d = aq.host.slice(g * 212, 212);
                                    d[..210].copy_from_slice(&blk[..210]);
                                    d[210..].fill(0);
                                }
                                T_Q8_0 => {
                                    as_.host.slice(g * 2, 2).copy_from_slice(&blk[..2]);
                                    aq.host.slice(g * 32, 32).copy_from_slice(&blk[2..34]);
                                }
                                T_Q5_0 => {
                                    as_.host.slice(g * 2, 2).copy_from_slice(&blk[..2]);
                                    ah.host.slice(g * 4, 4).copy_from_slice(&blk[2..6]);
                                    aq.host.slice(g * 16, 16).copy_from_slice(&blk[6..22]);
                                }
                                T_Q2_0 => {
                                    as_.host.slice(g * 2, 2).copy_from_slice(&blk[..2]);
                                    let dq = aq.host.slice(g * 16, 16);
                                    for wi in 0..4 {
                                        let src_w = u32::from_le_bytes(
                                            blk[2 + wi * 4..6 + wi * 4].try_into().unwrap(),
                                        );
                                        let mut dst_w = 0u32;
                                        for e in 0..16 {
                                            dst_w |= ((src_w >> (2 * e)) & 3)
                                                << (8 * (e % 4) + 2 * (e / 4));
                                        }
                                        dq[wi * 4..wi * 4 + 4].copy_from_slice(&dst_w.to_le_bytes());
                                    }
                                }
                                T_IQ1_S => repack_iq1s_block(
                                    blk,
                                    aq.host.slice(g * 64, 64),
                                    as_.host.slice(g * 2, 2),
                                    ah.host.slice(g * 4, 4),
                                ),
                                _ => {}
                            }
                        }
                    }
                }
            });
            row0 += rows;
        }
        m
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch<T: Copy>(
        &self,
        cb: vk::CommandBuffer,
        p: &VkPipeline,
        push: &T,
        gx: u32,
        gy: u32,
        gz: u32,
        barrier: bool,
    ) {
        let mut buf = [0u8; 192];
        let src = as_bytes(push);
        let n = src.len().min(buf.len());
        buf[..n].copy_from_slice(&src[..n]);
        self.vk.dispatch_bytes(cb, p, &buf, gx, gy, gz);
        if barrier {
            self.vk.barrier(cb);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn mvq_run(
        &self,
        e: &mut Engine,
        cb: vk::CommandBuffer,
        w: &GpuMat,
        x: u64,
        xstride: u32,
        y: u64,
        ystride: u32,
        m_rows: u32,
        n: usize,
        barrier: bool,
    ) {
        let mut p = MvPush {
            wq: w.q,
            ws: w.s,
            wh: w.h,
            wg: self.iq1s_grid,
            x0: x,
            x1: x,
            x2: x,
            y,
            k: w.k,
            m: if m_rows != 0 { m_rows } else { w.m },
            xstride,
            ystride,
            blk_row: w.blk_row,
            yoff: 0,
            ntok: n as u32,
            ..Default::default()
        };
        p.b1 = p.m;
        p.b2 = p.m;
        let r = if n == 1 { R_ROWS } else { 1 };
        let lpr = lpr_for(w.ty, w.k);
        let rows = MV_WG / lpr * r;
        let pipe = e.pipe(
            &mvq_name(w.ty, if n == 1 { 1 } else { Engine::NT }, 0, lpr, r),
            MV_WG,
            16,
            &[],
        );
        self.dispatch(cb, &pipe, &p, p.m.div_ceil(rows), 1, 1, barrier);
    }

    #[allow(clippy::too_many_arguments)]
    fn xmx_run(
        &self,
        e: &mut Engine,
        cb: vk::CommandBuffer,
        w: &GpuMat,
        x16: u64,
        xstride: u32,
        r_end: u32,
        y: u64,
        ystride: u32,
        n: usize,
        barrier: bool,
    ) {
        let p = XmxPush {
            wq: w.q,
            ws: w.s,
            wh: w.h,
            wg: self.iq1s_grid,
            x: x16,
            y,
            k: w.k,
            m: r_end,
            blk_row: w.blk_row,
            ntok: n as u32,
            xstride,
            ystride,
            yoff: 0,
            r_begin: 0,
        };
        let pipe = e.pipe(&format!("mm_dense_{}", tname(w.ty)), 256, 8, &[]);
        self.dispatch(
            cb,
            &pipe,
            &p,
            (n as u32).div_ceil(128),
            r_end.div_ceil(64),
            1,
            barrier,
        );
    }

    fn fold_output_proj(
        &mut self,
        m: &Model,
        e: &mut Engine,
        f: &GgufFile,
        w_ho: &GgufTensor,
        b_ho: &GgufTensor,
    ) {
        // Fold W_fold = M.output[n_vocab, 2304] @ dspark_hidden_out.weight[2304, 256] into Q8_0 [n_vocab, 256]
        // and b_fold = M.output[n_vocab, 2304] @ dspark_hidden_out.bias[2304] into f32 [n_vocab].
        let n_embd = self.n_embd;
        let n_vocab = self.n_vocab;
        let rank = self.markov_rank;
        if w_ho.ne[0] as usize != rank || w_ho.ne[1] as usize != n_embd {
            die!(
                "dspark: unexpected dspark_hidden_out.weight shape [{}, {}]",
                w_ho.ne[0],
                w_ho.ne[1]
            );
        }
        if b_ho.ne[0] as usize != n_embd {
            die!("dspark: unexpected dspark_hidden_out.bias shape [{}]", b_ho.ne[0]);
        }

        let be = blob(n_embd as u32) as usize;
        let y_bytes = align256(64 * n_vocab * 4);
        let x_bytes = align256(64 * n_embd * 2);
        let xq_bytes = align256(64 * be);
        let tmp = self.vk.alloc(y_bytes + x_bytes + xq_bytes, "dspark fold tmp", false);
        let y_addr = tmp.addr;
        let x16_addr = tmp.addr + y_bytes as u64;
        let xq_addr = tmp.addr + (y_bytes + x_bytes) as u64;
        let host = HostPtr(tmp.host);
        // SAFETY: disjoint regions of the mapped temp buffer, only touched while the GPU is idle.
        let h_x16 = unsafe { host.slice(y_bytes, x_bytes) };
        let h_xq = unsafe { host.slice(y_bytes + x_bytes, xq_bytes) };

        let wd = f.tensor_data(w_ho);
        let bd = f.tensor_data(b_ho);
        let read_ho_w = |e: usize, c: usize| -> f32 {
            rd_float(w_ho.ty, wd, e * rank + c).unwrap_or_else(|| {
                die!(
                    "dspark: unsupported dspark_hidden_out.weight type {}",
                    qtype(w_ho.ty).name
                )
            })
        };
        let read_ho_b = |e: usize| -> f32 {
            rd_float(b_ho.ty, bd, e).unwrap_or_else(|| {
                die!(
                    "dspark: unsupported dspark_hidden_out.bias type {}",
                    qtype(b_ho.ty).name
                )
            })
        };

        let quantize_col_q8_1 = |h_xq: &mut [u8], col: usize, v: &[f32]| {
            let dst = &mut h_xq[col * be..(col + 1) * be];
            let (qi, meta) = dst.split_at_mut(n_embd);
            for b in 0..n_embd / 32 {
                let mut amax = 0.0f32;
                for i in 0..32 {
                    amax = amax.max(v[b * 32 + i].abs());
                }
                let d = amax / 127.0;
                let id = if d > 0.0 { 1.0 / d } else { 0.0 };
                for h in 0..2 {
                    let mut s16 = 0i32;
                    for i in 0..16 {
                        let q = q8(v[b * 32 + h * 16 + i] * id);
                        qi[b * 32 + h * 16 + i] = q as i8 as u8;
                        s16 += q;
                    }
                    let mo = ((b * 2 + h) * 2) * 4;
                    meta[mo..mo + 4].copy_from_slice(&d.to_le_bytes());
                    meta[mo + 4..mo + 8].copy_from_slice(&(d * s16 as f32).to_le_bytes());
                }
            }
        };

        let use_xmx = self.vk.has_coopmat;
        let mut col_f32 = vec![0f32; n_embd];
        let output = m.output;
        let nv = n_vocab as u32;

        for chunk in 0..4usize {
            let c0 = chunk * 64;
            for c in 0..64 {
                for (ei, slot) in col_f32.iter_mut().enumerate().take(n_embd) {
                    let v = read_ho_w(ei, c0 + c);
                    *slot = v;
                    let o = (c * n_embd + ei) * 2;
                    h_x16[o..o + 2].copy_from_slice(&f32_to_fp16(v).to_le_bytes());
                }
                if !use_xmx {
                    quantize_col_q8_1(h_xq, c, &col_f32);
                }
            }
            let cb = self.vk.begin(true);
            if use_xmx {
                self.xmx_run(e, cb, &output, x16_addr, n_embd as u32, nv, y_addr, nv, 64, true);
            } else {
                self.mvq_run(e, cb, &output, xq_addr, be as u32, y_addr, nv, nv, 64, true);
            }
            let fp = ElemFoldPush {
                src: y_addr,
                wq: self.b_wfold_q,
                ws: self.b_wfold_s,
                n_vocab: nv,
                blk_off: (chunk * 2) as u32,
            };
            let pipe = e.pipe("dspark_elem_fold", 0, 32, &[]);
            self.dispatch(cb, &pipe, &fp, nv.div_ceil(4), 1, 1, true);
            self.vk.end(cb);
            self.vk.submit_wait(cb);
            self.vk.free_cmd(cb);
        }

        // b_fold = M.output @ b_ho
        for ei in 0..n_embd {
            let v = read_ho_b(ei);
            col_f32[ei] = v;
            h_x16[ei * 2..ei * 2 + 2].copy_from_slice(&f32_to_fp16(v).to_le_bytes());
        }
        if !use_xmx {
            quantize_col_q8_1(h_xq, 0, &col_f32);
        }
        {
            let cb = self.vk.begin(true);
            if use_xmx {
                self.xmx_run(e, cb, &output, x16_addr, n_embd as u32, nv, self.b_bfold, nv, 1, true);
            } else {
                self.mvq_run(e, cb, &output, xq_addr, be as u32, self.b_bfold, nv, nv, 1, true);
            }
            self.vk.end(cb);
            self.vk.submit_wait(cb);
            self.vk.free_cmd(cb);
        }
        drop(tmp);
    }

    pub fn reset(&mut self) {}

    pub fn state_bytes(&self) -> usize {
        let mut n = self.frnn_buf.size;
        for (l, b) in self.layers.iter().zip(&self.kv_bufs) {
            if l.is_swa {
                n += b.size;
            }
        }
        n
    }

    fn copy_state(&mut self, slot: usize, save: bool) {
        if save {
            if self.saved.len() <= slot {
                self.saved.resize_with(slot + 1, || None);
            }
            if self.saved[slot].is_none() {
                let bytes = self.state_bytes();
                self.saved[slot] = Some(self.vk.alloc(bytes, "dspark checkpoint", false));
            }
        } else if slot >= self.saved.len() || self.saved[slot].is_none() {
            die!("dspark: load_state: empty slot {slot}");
        }
        let sbuf = self.saved[slot].as_ref().unwrap().buf;
        let dev = self.vk.device();
        let cb = self.vk.begin(true);
        let cp = |a: vk::Buffer, off_dst: u64, sz: u64| {
            let r = vk::BufferCopy {
                src_offset: if save { 0 } else { off_dst },
                dst_offset: if save { off_dst } else { 0 },
                size: sz,
            };
            let (src, dst) = if save { (a, sbuf) } else { (sbuf, a) };
            unsafe { dev.cmd_copy_buffer(cb, src, dst, &[r]) };
        };
        let mut off = 0u64;
        cp(self.frnn_buf.buf, off, self.frnn_buf.size as u64);
        off += self.frnn_buf.size as u64;
        for (l, b) in self.layers.iter().zip(&self.kv_bufs) {
            if !l.is_swa {
                continue;
            }
            cp(b.buf, off, b.size as u64);
            off += b.size as u64;
        }
        self.vk.end(cb);
        self.vk.submit_wait(cb);
        self.vk.free_cmd(cb);
    }

    pub fn save_state(&mut self, slot: usize) {
        self.copy_state(slot, true);
    }

    pub fn load_state(&mut self, slot: usize) {
        self.copy_state(slot, false);
    }

    /// Inject n target token taps (from `Engine::taps_addr()`) at context positions [pos0, pos0 + n).
    pub fn inject(&mut self, e: &mut Engine, taps_addr: u64, tap_stride: u32, pos0: i32, n: i32) {
        self.inject_impl(e, taps_addr, tap_stride, pos0, n);
    }

    fn inject_impl(&mut self, e: &mut Engine, taps_addr: u64, tap_stride: u32, pos0: i32, n: i32) {
        if n <= 0 {
            return;
        }
        if n as usize > e.max_t {
            die!("dspark::inject: n={n} > max_t {}", e.max_t);
        }
        let t0 = now_s();
        let n = n as usize;
        let use_xmx = n > Engine::NT && self.vk.has_coopmat;

        let cb = self.vk.begin(true);

        // 1. DFlare 4-tap mixing + RMSNorm for all 3 draft layers + f_rnn ring
        let mp = MixPush {
            taps: taps_addr,
            alpha: self.b_alpha,
            nw: [
                self.layers[0].dflare_norm,
                self.layers[1].dflare_norm,
                self.layers[2].dflare_norm,
                self.b_dspark_norm,
            ],
            outq: if use_xmx { 0 } else { self.b_mixq },
            out16: if use_xmx { self.b_mix16 } else { 0 },
            frnn: self.frnn_buf.addr,
            tap_stride,
            ntok: n as u32,
            pos0: pos0 as u32,
            frnn_ring: Self::FRNN_RING as u32,
        };
        let pipe = e.pipe("dspark_mix", 0, 16, &[]);
        self.dispatch(cb, &pipe, &mp, n as u32, 4, 1, true);

        // 2. For each draft layer, project K_ctx/V_ctx and write normed+RoPE K_ctx and V_ctx into KV cache
        let be = blob(self.n_embd as u32);
        for l in 0..self.n_layer {
            let lw = self.layers[l];
            if use_xmx {
                let x16 = self.b_mix16 + (l * n * self.n_embd * 2) as u64;
                self.xmx_run(e, cb, &lw.kv_ctx, x16, self.n_embd as u32, 2048, self.b_kv_tmp, 2048, n, true);
            } else {
                let xq = self.b_mixq + (l * n) as u64 * be as u64;
                self.mvq_run(e, cb, &lw.kv_ctx, xq, be, self.b_kv_tmp, 2048, 2048, n, true);
            }
            let kp = KvStorePush {
                kv: self.b_kv_tmp,
                knorm: lw.k_ctx_norm,
                kc: self.k_cache[l],
                vc: self.v_cache[l],
                pos0: pos0 as u32,
                cells: self.cells[l],
                rope_theta: self.rope_theta,
                pad0: 0,
            };
            let pipe = e.pipe("dspark_kv_store", 0, 16, &[]);
            self.dispatch(cb, &pipe, &kp, n as u32, self.n_head_kv as u32, 1, true);
        }

        self.vk.end(cb);
        self.vk.submit_wait(cb);
        self.vk.free_cmd(cb);
        self.timing.inject_s += now_s() - t0;
        self.timing.inject_calls += 1;
    }

    /// Draft n_draft (1..7) tokens starting from anchor at position pos0.
    /// temp <= 0: greedy; temp > 0: probabilistic top-64 softmax sampling using uniforms[0..n_draft-1].
    #[allow(clippy::too_many_arguments)]
    pub fn draft(
        &mut self,
        m: &Model,
        e: &mut Engine,
        anchor: i32,
        pos0: i32,
        n_draft: i32,
        temp: f32,
        uniforms: Option<&[f32]>,
        out_toks: &mut Vec<i32>,
        out_draws: Option<&mut Vec<DsparkDraw>>,
    ) {
        if n_draft < 1 || n_draft as usize > Self::MAX_DRAFT {
            die!(
                "dspark::draft: n_draft={n_draft} out of range [1..{}]",
                Self::MAX_DRAFT
            );
        }
        let t0 = now_s();
        let nd = n_draft as usize;
        let n_embd = self.n_embd;
        let bl = Self::BLOCK as u32;
        let be = blob(n_embd as u32);

        // Populate block input on host: slot 0 = embed(anchor), slots 1..7 = mask_embd
        {
            // SAFETY: b_x region holds BLOCK * n_embd f32; GPU is idle between submissions.
            let h_x = unsafe {
                std::slice::from_raw_parts_mut(
                    self.act_buf.host.add(self.o_x) as *mut f32,
                    Self::BLOCK * n_embd,
                )
            };
            m.embed(anchor, &mut h_x[..n_embd]);
            for s in 1..Self::BLOCK {
                h_x[s * n_embd..(s + 1) * n_embd].copy_from_slice(&self.mask_embd);
            }
            unsafe { (self.act_buf.host.add(self.o_prev) as *mut u32).write(anchor as u32) };
        }

        let cb = self.vk.begin(true);

        // 1. 3-layer bidirectional block transformer (full trained block B = 8)
        for l in 0..self.n_layer {
            let lw = self.layers[l];

            // Pre-attention norm (fuses previous layer's FFN residual add for l > 0)
            let np0 = ElemNormPush {
                x: self.b_x,
                add: if l == 0 { 0 } else { self.b_tmp },
                nw: lw.attn_norm,
                o: 0,
                oq: self.b_xq,
                x_off: 0,
                pad0: 0,
            };
            let pipe = e.pipe("dspark_elem_norm", 0, 16, &[]);
            self.dispatch(cb, &pipe, &np0, bl, 1, 1, true);

            // QKV projection [8][5120]
            self.mvq_run(e, cb, &lw.qkv, self.b_xq, be, self.b_qkv, 5120, 5120, Self::BLOCK, true);

            // Per-head Q/K RMSNorm + NeoX RoPE in-place
            let rp = QkRopePush {
                qkv: self.b_qkv,
                qnorm: lw.q_norm,
                knorm: lw.k_norm,
                pos0: pos0 as u32,
                rope_theta: self.rope_theta,
            };
            let pipe = e.pipe("dspark_qk_rope", 0, 16, &[]);
            self.dispatch(cb, &pipe, &rp, bl, (self.n_head + self.n_head_kv) as u32, 1, true);

            // Split-K bidirectional attention over context [lo, pos0) + block [0..7]
            let window = if lw.is_swa { self.swa_window as u32 } else { 0 };
            let p0u = pos0 as u32;
            let lo = if window != 0 && p0u > window { p0u - window } else { 0 };
            let nctx = p0u - lo;
            let nsplit = (Self::NSPLIT_MAX as u32).min(1u32.max(nctx.wrapping_add(127) / 128));

            let ap = AttnPush {
                qkv: self.b_qkv,
                kc: self.k_cache[l],
                vc: self.v_cache[l],
                part: self.b_part,
                pos0: p0u,
                cells: self.cells[l],
                window,
                nsplit,
                scale: 1.0 / (self.head_dim as f32).sqrt(),
                pad0: 0,
            };
            let pipe = e.pipe("dspark_attn", 0, 16, &[]);
            self.dispatch(cb, &pipe, &ap, self.n_head_kv as u32, nsplit, 1, true);

            // Combine splits + quantize to q8_1
            let cp = CombPush { part: self.b_part, outq: self.b_attnq, nsplit, pad0: 0 };
            let pipe = e.pipe("dspark_attn_combine", 0, 32, &[]);
            self.dispatch(cb, &pipe, &cp, self.n_head as u32, bl, 1, true);

            // Attention output projection -> b_tmp
            let ne = n_embd as u32;
            self.mvq_run(e, cb, &lw.wo, self.b_attnq, blob(3072), self.b_tmp, ne, ne, Self::BLOCK, true);

            // Residual add (X += b_tmp) + FFN norm -> b_xq
            let np1 = ElemNormPush {
                x: self.b_x,
                add: self.b_tmp,
                nw: lw.ffn_norm,
                o: 0,
                oq: self.b_xq,
                x_off: 0,
                pad0: 0,
            };
            let pipe = e.pipe("dspark_elem_norm", 0, 16, &[]);
            self.dispatch(cb, &pipe, &np1, bl, 1, 1, true);

            // FFN gate+up -> SwiGLU (q8_1) -> FFN down -> b_tmp
            self.mvq_run(e, cb, &lw.gate_up, self.b_xq, be, self.b_gu, 18432, 18432, Self::BLOCK, true);
            let sp = ElemSwigluPush { gu: self.b_gu, oq: self.b_actq };
            let pipe = e.pipe("dspark_elem_swiglu", 0, 32, &[]);
            self.dispatch(cb, &pipe, &sp, 36, bl, 1, true);
            self.mvq_run(e, cb, &lw.down, self.b_actq, blob(9216), self.b_tmp, ne, ne, Self::BLOCK, true);
        }

        // 2. Final residual add + output_norm on draft slots [1..n_draft] -> b_hid_f32[0..n_draft-1], b_hid_q[0..n_draft-1]
        let npf = ElemNormPush {
            x: self.b_x,
            add: self.b_tmp,
            nw: self.b_output_norm,
            o: self.b_hid_f32,
            oq: self.b_hid_q,
            x_off: 1,
            pad0: 0,
        };
        let pipe = e.pipe("dspark_elem_norm", 0, 16, &[]);
        self.dispatch(cb, &pipe, &npf, nd as u32, 1, 1, true);

        // 3. Base logits via target LM head (no softcap!) + Markov static context
        let nv = self.n_vocab as u32;
        let output = m.output;
        self.mvq_run(e, cb, &output, self.b_hid_q, be, self.b_base_logits, nv, nv, nd, true);

        let rsp = RnnStaticPush {
            wrnn: self.b_wrnn,
            bias: self.b_brnn,
            hid: self.b_hid_f32,
            frnn: self.frnn_buf.addr,
            stat: self.b_static,
            frnn_slot: if pos0 > 0 { ((pos0 - 1) % Self::FRNN_RING as i32) as u32 } else { 0 },
            pad0: 0,
        };
        let pipe = e.pipe("dspark_rnn_static", 0, 16, &[]);
        self.dispatch(cb, &pipe, &rsp, 768, nd as u32, 1, true);

        // 4. Recurrent Markov head + GPU greedy or top-64 probabilistic sampling (all n_draft steps in 1 CB!)
        let inv_temp = if temp > 0.0 { 1.0 / temp } else { 0.0 };
        for s in 0..nd {
            let stp = RnnStepPush {
                wrnn: self.b_wrnn,
                w1: self.b_w1,
                stat: self.b_static,
                state: self.b_rnn_state,
                prev: self.b_prev,
                latent_q8: self.b_latent_q8,
                step: s as u32,
                pad0: 0,
            };
            let pipe = e.pipe("dspark_rnn_step", 0, 32, &[]);
            self.dispatch(cb, &pipe, &stp, 1, 1, 1, true);

            let p0 = MarkovP0Push {
                wq: self.b_wfold_q,
                ws: self.b_wfold_s,
                bfold: self.b_bfold,
                base: self.b_base_logits + (s * self.n_vocab * 4) as u64,
                latent_q8: self.b_latent_q8,
                logits: self.b_logits,
                wg_max_v: self.b_wg_max_v,
                wg_max_i: self.b_wg_max_i,
                n_vocab: nv,
                softcap: self.softcap,
                inv_temp,
                pad0: 0,
            };
            let pipe = e.pipe("dspark_markov_p0", 0, 16, &[]);
            self.dispatch(cb, &pipe, &p0, 256, 1, 1, true);

            let p1 = MarkovP1Push {
                wg_max_v: self.b_wg_max_v,
                wg_max_i: self.b_wg_max_i,
                prev: self.b_prev,
                out_toks: self.b_out_toks,
                cand_v: self.b_cand_v,
                cand_i: self.b_cand_i,
                cand_cnt: self.b_cand_cnt,
                step: s as u32,
                inv_temp,
            };
            let pipe = e.pipe("dspark_markov_p1", 0, 16, &[]);
            self.dispatch(cb, &pipe, &p1, 1, 1, 1, true);

            if inv_temp > 0.0 {
                let p2 = MarkovP2Push {
                    logits: self.b_logits,
                    cand_v: self.b_cand_v,
                    cand_i: self.b_cand_i,
                    cand_cnt: self.b_cand_cnt,
                    n_vocab: nv,
                    inv_temp,
                };
                let pipe = e.pipe("dspark_markov_p2", 0, 16, &[]);
                self.dispatch(cb, &pipe, &p2, 64, 1, 1, true);

                let p3 = MarkovP3Push {
                    cand_v: self.b_cand_v,
                    cand_i: self.b_cand_i,
                    cand_cnt: self.b_cand_cnt,
                    prev: self.b_prev,
                    out_toks: self.b_out_toks,
                    out_draws: self.b_out_draws,
                    step: s as u32,
                    inv_temp,
                    uniform_u: uniforms.map_or(0.5, |u| u[s]),
                    pad0: 0,
                };
                let pipe = e.pipe("dspark_markov_p3", 0, 16, &[]);
                self.dispatch(cb, &pipe, &p3, 1, 1, 1, true);
            }
        }

        self.vk.end(cb);
        self.vk.submit_wait(cb);
        self.vk.free_cmd(cb);

        // SAFETY: host-readable output buffer, GPU work completed above.
        let h_out_toks = unsafe {
            std::slice::from_raw_parts(self.out_buf.host.add(self.o_out_toks) as *const u32, nd)
        };
        out_toks.clear();
        out_toks.extend(h_out_toks.iter().map(|&t| t as i32));
        if let Some(od) = out_draws {
            od.resize(nd, DsparkDraw::default());
            if inv_temp > 0.0 {
                let h_out_draws = unsafe {
                    std::slice::from_raw_parts(
                        self.out_buf.host.add(self.o_out_draws) as *const DsparkDraw,
                        nd,
                    )
                };
                od.copy_from_slice(h_out_draws);
            }
        }

        self.timing.draft_s += now_s() - t0;
        self.timing.draft_calls += 1;
    }
}
