//! Forward pass of Inkling 2 Mini on the GPU: one command buffer per call, recorded on the fly.
#![allow(clippy::too_many_arguments)]

use std::collections::HashMap;
use std::sync::{Arc, LazyLock};

use ash::vk as avk;

use crate::die;
use crate::gguf::{
    T_BF16, T_F16, T_IQ1_M, T_IQ1_S, T_IQ2_S, T_IQ2_XS, T_IQ2_XXS, T_IQ3_S, T_IQ3_XXS, T_IQ4_NL, T_IQ4_XS,
    T_MXFP4, T_NVFP4, T_Q2_0, T_Q2_K, T_Q4_K, T_Q5_0, T_Q5_K, T_Q6_K, T_Q8_0,
};
use crate::model::{GpuMat, HParams, Model};
use crate::shaders::find_shader;
use crate::util::{as_bytes, now_s};
use crate::vk::{VkBuffer, VkContext, VkPipeline};

/// KV-cache storage: f16, or TurboQuant (rotated Lloyd-Max codes, shaders/turboquant.glsl) at 4 / 3 bits.
/// `Mixed` keeps the sliding-window slots f16 and codes the full-attention slots as tq4.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvType {
    F16,
    Tq4,
    Tq3,
    Mixed,
}

impl KvType {
    pub fn name(self) -> &'static str {
        match self {
            KvType::F16 => "f16",
            KvType::Tq4 => "tq4",
            KvType::Tq3 => "tq3",
            KvType::Mixed => "mixed",
        }
    }
    /// storage of one cache slot (sliding-window or full attention); never `Mixed`
    pub fn slot(self, swa: bool) -> KvType {
        match self {
            KvType::Mixed if swa => KvType::F16,
            KvType::Mixed => KvType::Tq4,
            k => k,
        }
    }
    /// bytes per cached kv-head row (codes + scale) at head_dim 128 of a sliding-window or full-attention slot
    pub fn code_bytes(self, swa: bool) -> usize {
        match self.slot(swa) {
            KvType::F16 => 256,
            KvType::Tq4 => 68,
            KvType::Tq3 => 52,
            KvType::Mixed => unreachable!("slot() resolves Mixed"),
        }
    }
}

/// host-side seconds per phase
#[derive(Clone, Copy, Debug, Default)]
pub struct EngineTiming {
    pub embed: f64,
    pub record: f64,
    pub gpu: f64,
    pub gpu_exec: f64,
    pub gpu_sync: f64,
    pub stream: f64,
    pub calls: i32,
    pub syncs: i32,
}

// push-constant blocks, mirroring the GLSL declarations
#[repr(C)]
#[derive(Clone, Copy, Default)]
#[allow(dead_code)]
pub(crate) struct MvPush {
    // mvq.comp and mv.comp (router)
    pub wq: u64, pub ws: u64, pub wh: u64, pub wg: u64, pub x0: u64, pub x1: u64, pub x2: u64, pub y: u64,
    pub e0: u64, pub e1: u64, pub e2: u64, pub e3: u64,
    pub k: u32, pub m: u32, pub b1: u32, pub b2: u32, pub xstride: u32, pub ystride: u32, pub blk_row: u32,
    pub yoff: u32, pub pos0: u32, pub chan_off: u32, pub ring: u32, pub blockstart: u32,
    pub cap: f32,
    pub ntok: u32, pub ring_stride: u32, pub nwg: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
#[allow(dead_code)]
pub(crate) struct GuPush {
    pub wq: u64, pub ws: u64, pub wh: u64, pub wg: u64, pub x: u64, pub act: u64, pub ids: u64,
    pub es_q: u64, pub es_s: u64, pub es_h: u64, pub esc: u64, pub slot: u64,
    pub k: u32, pub n_ff: u32, pub blk_row: u32, pub n_used: u32,
    pub beta: f32, pub lb: f32,
    pub xstride: u32, pub astride: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
#[allow(dead_code)]
pub(crate) struct DownPush {
    pub wq: u64, pub ws: u64, pub wh: u64, pub wg: u64, pub act: u64, pub ids: u64, pub wts: u64, pub y: u64,
    pub es_q: u64, pub es_s: u64, pub es_h: u64, pub ring_addr: u64, pub cw: u64, pub res: u64, pub esc: u64, pub slot: u64,
    pub k: u32, pub m: u32, pub blk_row: u32, pub n_used: u32, pub ntok: u32, pub pos0: u32, pub ring: u32,
    pub ring_stride: u32, pub chan_off: u32, pub astride: u32, pub pad1: u32, pub pad2: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
#[allow(dead_code)]
pub(crate) struct MixPush {
    pub s: [u64; 6], pub q: u64, pub o: u64, pub nw: [u64; 4], pub inv: u64, pub oq: u64,
    pub s_stride: u32, pub o_stride: u32, pub o_qstride: u32, pub pad0: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
#[allow(dead_code)]
pub(crate) struct CtrlPush {
    pub w: u64, pub cur: u64, pub msg: u64, pub g: u64, pub out: u64, pub invc: u64, pub invm: u64,
    pub cur_cs: u32, pub cur_ts: u32, pub cbase: u32, pub out_cs: u32, pub out_ts: u32, pub n: u32, pub rank: u32,
    pub invc_cs: u32, pub invc_ts: u32, pub ntok: u32, pub pad1: u32, pub pad2: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
#[allow(dead_code)]
pub(crate) struct PrepPush {
    pub qkv: u64, pub kc: u64, pub vc: u64, pub ring_addr: u64, pub kconv: u64, pub vconv: u64, pub qclip: u64,
    pub rclip: u64, pub qout: u64, pub rout: u64,
    pub pos0: u32, pub ntok: u32, pub cells: u32, pub ring: u32, pub full: u32, pub pad0: u32,
    pub alpha: f32, pub inv_floor: f32, pub qk_clip: f32, pub rel_clip: f32,
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
#[allow(dead_code)]
pub(crate) struct AttnPush {
    pub q: u64, pub r: u64, pub qkv: u64, pub kc: u64, pub vc: u64, pub relb: u64, pub part: u64,
    pub pos0: u32, pub ntok: u32, pub cells: u32, pub window: u32, pub extent: u32, pub nsplit: u32, pub pad0: u32,
    pub pad1: u32,
    pub scale: f32, pub pad2: f32,
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
#[allow(dead_code)]
pub(crate) struct AttnPrefillPush {
    pub q: u64, pub r: u64, pub qkv: u64, pub kc: u64, pub vc: u64, pub relb: u64, pub out16: u64,
    pub pos0: u32, pub ntok: u32, pub cells: u32, pub window: u32,
    pub extent: u32, pub pad0: u32,
    pub scale: f32, pub pad1: f32,
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
#[allow(dead_code)]
pub(crate) struct CombPush {
    pub part: u64, pub qkv: u64, pub out: u64, pub outq: u64, pub nsplit: u32, pub pad: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
#[allow(dead_code)]
pub(crate) struct RouterMmPush {
    pub w: u64, pub x: u64, pub y: u64, pub k: u32, pub m: u32, pub blk_row: u32, pub ntok: u32, pub xstride: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
#[allow(dead_code)]
pub(crate) struct TopkPush {
    pub logits: u64, pub bias: u64, pub ids: u64, pub wts: u64, pub n_expert: u32, pub scale: f32, pub n_used: u32,
    pub pad: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
#[allow(dead_code)]
pub(crate) struct RouterPush {
    pub w: u64, pub x: u64, pub y: u64, pub bias: u64, pub ids: u64, pub wts: u64, pub counter: u64,
    pub k: u32, pub m: u32, pub blk_row: u32, pub ntok: u32, pub xstride: u32, pub nwg: u32,
    pub scale: f32, pub n_used: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
#[allow(dead_code)]
pub(crate) struct RoutePush {
    pub ids: u64, pub cnt: u64, pub off: u64, pub list: u64, pub tiles: u64, pub ind: u64,
    pub n_entries: u32, pub n_expert: u32, pub n_gu_blk: u32, pub n_dn_blk: u32,
}
/// moe_gu_mm (DP4A) and moe_gu_xmx (X = X16, ACT = ACT16) share this layout
#[repr(C)]
#[derive(Clone, Copy, Default)]
#[allow(dead_code)]
pub(crate) struct GuMmPush {
    pub wq: u64, pub ws: u64, pub wh: u64, pub wg: u64, pub x: u64, pub act: u64, pub cnt: u64, pub off: u64,
    pub list: u64, pub tiles: u64, pub es_q: u64, pub es_s: u64, pub es_h: u64, pub esc: u64, pub slot: u64,
    pub k: u32, pub n_ff: u32, pub blk_row: u32, pub n_used: u32,
    pub beta: f32, pub lb: f32,
    pub xstride: u32, pub astride: u32,
}
pub(crate) type GuXmxPush = GuMmPush;
/// moe_down_mm (DP4A) and moe_down_xmx (ACT = ACT16) share this layout
#[repr(C)]
#[derive(Clone, Copy, Default)]
#[allow(dead_code)]
pub(crate) struct DMmPush {
    pub wq: u64, pub ws: u64, pub wh: u64, pub wg: u64, pub act: u64, pub mo: u64, pub cnt: u64, pub off: u64,
    pub list: u64, pub tiles: u64, pub es_q: u64, pub es_s: u64, pub es_h: u64, pub esc: u64, pub slot: u64,
    pub k: u32, pub m: u32, pub blk_row: u32, pub astride: u32,
}
pub(crate) type DnXmxPush = DMmPush;
/// mm_xmx.comp
#[repr(C)]
#[derive(Clone, Copy, Default)]
#[allow(dead_code)]
pub(crate) struct XmxPush {
    pub wq: u64, pub ws: u64, pub wh: u64, pub wg: u64, pub x: u64, pub y: u64,
    pub k: u32, pub m: u32, pub blk_row: u32, pub ntok: u32, pub xstride: u32, pub ystride: u32, pub yoff: u32,
    pub r_begin: u32,
}
/// moe_combine.comp
#[repr(C)]
#[derive(Clone, Copy, Default)]
#[allow(dead_code)]
pub(crate) struct ConvPush {
    pub mo: u64, pub y: u64, pub res: u64, pub ring_addr: u64, pub cw: u64, pub wts: u64,
    pub m: u32, pub n_used: u32, pub ntok: u32, pub pos0: u32, pub ring: u32, pub ring_stride: u32, pub chan_off: u32,
    pub pad: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
#[allow(dead_code)]
pub(crate) struct ToF16Push {
    pub x: u64, pub y: u64, pub n8: u32, pub pad: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
#[allow(dead_code)]
struct StreamPush {
    src: u64, dst: u64, n_vec4: u32, iters: u32,
}

const _: () = {
    assert!(size_of::<MvPush>() == 160);
    assert!(size_of::<GuPush>() == 128);
    assert!(size_of::<DownPush>() == 176);
    assert!(size_of::<MixPush>() == 128);
    assert!(size_of::<CtrlPush>() == 104);
    assert!(size_of::<PrepPush>() == 120);
    assert!(size_of::<AttnPush>() == 96);
    assert!(size_of::<AttnPrefillPush>() == 88);
    assert!(size_of::<CombPush>() == 40);
    assert!(size_of::<RouterMmPush>() == 48);
    assert!(size_of::<TopkPush>() == 48);
    assert!(size_of::<RouterPush>() == 88);
    assert!(size_of::<RoutePush>() == 64);
    assert!(size_of::<GuMmPush>() == 152);
    assert!(size_of::<DMmPush>() == 136);
    assert!(size_of::<XmxPush>() == 80);
    assert!(size_of::<ConvPush>() == 80);
    assert!(size_of::<ToF16Push>() == 24);
    assert!(size_of::<StreamPush>() == 24);
};

pub(crate) const QKV_STRIDE: u32 = 8664;
pub(crate) const CONV_CH: u32 = 6656;
pub(crate) const MV_WG: u32 = 64; // matvec workgroup size
pub(crate) const R_ROWS: u32 = 2; // rows per lane group
/// routing limits of the router / topk / moe_route / moe_down_q shaders and the CPU streaming bookkeeping
pub(crate) const MAX_EXPERT: usize = 512;
pub(crate) const MAX_USED: usize = 16;
pub(crate) const MOE_MM_MAX: usize = 64; // max tokens for DP4A moe_gu_mm/moe_down_mm (guarantees <=1 64-entry tile/expert)

/// int8 activation blob bytes for K elements: K quants + K/16 (scale, sum) pairs
#[inline]
pub(crate) const fn blob(k: u32) -> u32 {
    k + k / 2
}

pub(crate) fn tname(t: u32) -> &'static str {
    match t {
        T_Q4_K => "Q4_K",
        T_Q5_K => "Q5_K",
        T_Q6_K => "Q6_K",
        T_Q8_0 => "Q8_0",
        T_Q5_0 => "Q5_0",
        T_Q2_0 => "Q2_0",
        T_Q2_K => "Q2_K",
        T_IQ1_S => "IQ1_S",
        T_IQ1_M => "IQ1_M",
        T_IQ2_XXS => "IQ2_XXS",
        T_IQ2_XS => "IQ2_XS",
        T_IQ2_S => "IQ2_S",
        T_IQ3_XXS => "IQ3_XXS",
        T_IQ3_S => "IQ3_S",
        T_IQ4_NL => "IQ4_NL",
        T_IQ4_XS => "IQ4_XS",
        T_MXFP4 => "MXFP4",
        T_NVFP4 => "NVFP4",
        T_BF16 => "BF16",
        T_F16 => "F16",
        _ => die!("no kernel for type {t}"),
    }
}

pub(crate) fn moe_tname(w: &GpuMat) -> &'static str {
    if w.raw_layout && w.ty == T_Q8_0 {
        return "Q8_0_RAW";
    }
    tname(w.ty)
}

/// elements per integer-dot unit (shaders/quantq.glsl)
pub(crate) fn unit_of(t: u32) -> u32 {
    match t {
        T_Q4_K | T_Q5_K | T_IQ4_NL | T_IQ4_XS | T_Q2_K | T_Q8_0 | T_Q5_0 | T_IQ2_XXS | T_IQ3_XXS | T_IQ3_S | T_MXFP4 => 32,
        T_Q6_K | T_Q2_0 | T_IQ1_S | T_IQ1_M | T_IQ2_XS | T_IQ2_S | T_NVFP4 | T_BF16 | T_F16 => 16,
        _ => die!("no integer-dot kernel for type {t}"),
    }
}

/// lanes per row: keep ~6-12 units per lane and an even split
pub(crate) fn lpr_for(t: u32, k: u32) -> u32 {
    let units = k / unit_of(t);
    if units.is_multiple_of(8) && units >= 48 {
        return 8; // measured best for Q4_K/Q6_K/IQ1_S at K=2304..3072
    }
    if units.is_multiple_of(16) {
        return 16;
    }
    4
}

pub(crate) fn mvq_name(t: u32, nt: usize, epi: u32, lpr: u32, r: u32) -> String {
    format!("mvq_{}_n{nt}_e{epi}_l{lpr}_r{r}", tname(t))
}

/// C `atoi`: optional whitespace and sign, then leading digits; 0 when none
fn atoi(s: &str) -> i32 {
    let s = s.trim_start();
    let (neg, rest) = match s.as_bytes().first() {
        Some(b'-') => (true, &s[1..]),
        Some(b'+') => (false, &s[1..]),
        _ => (false, s),
    };
    let mut v: i64 = 0;
    for c in rest.bytes() {
        if !c.is_ascii_digit() {
            break;
        }
        v = (v * 10 + (c - b'0') as i64).min(i64::from(i32::MAX) + 1);
    }
    (if neg { -v } else { v }) as i32
}

fn env_int(name: &str, default: i32) -> i32 {
    std::env::var(name).map(|v| atoi(&v)).unwrap_or(default)
}

static STANDIN_GAP: LazyLock<i32> = LazyLock::new(|| env_int("INKLING_STANDIN_GAP", 0));
static STANDIN_REWT: LazyLock<i32> = LazyLock::new(|| env_int("INKLING_STANDIN_REWT", 0));
static TAIL_RENORM: LazyLock<i32> = LazyLock::new(|| env_int("INKLING_TAIL_RENORM", 1));
/// TurboQuant-4 prefill chunks (> NT tokens) use the XMX flash kernel; 0 falls back to the split-K kernel
static TQ4_XMX: LazyLock<i32> = LazyLock::new(|| env_int("INKLING_TQ4_XMX", 1));
/// tokens per workgroup of the grouped TurboQuant-4 verify attention (4 or 8; anything else disables it)
static KV_GROUP: LazyLock<i32> = LazyLock::new(|| env_int("INKLING_KV_GROUP", 0));
/// visible keys of the last verify token from which the grouped kernel replaces the per-token one
static KV_GROUP_MIN: LazyLock<i32> = LazyLock::new(|| env_int("INKLING_KV_GROUP_MIN", 1024));

/// `blocks` + one extra state, on the stack (mix() rejects more than 6)
#[inline]
pub(crate) fn states_with(blocks: &[u64], x: u64) -> ([u64; 8], usize) {
    if blocks.len() >= 8 {
        die!("mix: too many states");
    }
    let mut s = [0u64; 8];
    s[..blocks.len()].copy_from_slice(blocks);
    s[blocks.len()] = x;
    (s, blocks.len() + 1)
}

/// epilogue operands of mvq: EPI 2 = short conv (ring, conv_w, channel offset) + residual unless blockstart
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct MvqEpi {
    pub ring: u64,
    pub conv_w: u64,
    pub res: u64,
    pub chan_off: u32,
    pub blockstart: u32,
    pub rows: u32, // override M (0 = all rows)
}

pub struct Engine {
    pub pos: usize,
    pub n_ctx: usize,
    pub kv: KvType,
    /// allocated chunk: activations, SWA KV and DSpark taps hold this many tokens per forward call
    pub max_t: usize,
    /// prefill chunk, <= max_t
    pub ubatch: usize,
    /// --stream-tail-skip K (0..7, opt-in): skip missed experts at ranks 8-K..7 on decode
    pub stream_tail_skip: i32,
    /// --stream-standin BUDGET (opt-in): substitute resident expert if weight*gap <= BUDGET
    pub stream_standin: f32,
    pub profile: bool,
    /// per-dispatch-kind GPU time (ms), when profile
    pub prof: Vec<(String, f64)>,
    pub timing: EngineTiming,

    pub(crate) vk: Arc<VkContext>,
    pub(crate) hp: HParams,
    pub(crate) has_streamed: bool,
    pub(crate) iq1s_grid: u64,
    pub(crate) pipes: HashMap<String, Arc<VkPipeline>>,

    // buffers
    pub(crate) act: VkBuffer,
    pub(crate) conv: VkBuffer,
    pub(crate) out_logits: VkBuffer,
    pub(crate) taps_buf: Option<VkBuffer>,
    pub(crate) ids_host: Option<VkBuffer>,
    pub(crate) ihl: IdsHostLayout,
    /// byte offsets of the speculative router outputs in b_logit and b_ids / b_wts
    spec_logit_off: u64,
    spec_ids_off: u64,
    pub(crate) slot_tbl: Option<VkBuffer>,
    /// prompt-cache checkpoints
    pub(crate) saved: Vec<Option<VkBuffer>>,
    /// one K+V buffer per cache slot
    pub(crate) kv_bufs: Vec<VkBuffer>,
    pub(crate) b_emb: u64,
    pub(crate) b_a: u64,
    pub(crate) b_b: u64,
    pub(crate) b_f: u64,
    pub(crate) b_h6: u64,
    pub(crate) b_h12: [u64; 2],
    pub(crate) b_out17: [u64; 2],
    pub(crate) b_mix: u64,
    pub(crate) b_msg: u64,
    pub(crate) b_ctl: u64,
    pub(crate) b_g: u64,
    pub(crate) b_moe_in: u64,
    pub(crate) b_moe_ctl: u64,
    pub(crate) b_xn: u64,
    pub(crate) b_moe_xn: u64,
    pub(crate) b_inv_mix: u64,
    pub(crate) b_inv_msg: u64,
    pub(crate) b_inv_ffn: u64,
    pub(crate) b_qkv: u64,
    pub(crate) b_q: u64,
    pub(crate) b_r: u64,
    pub(crate) b_attn: u64,
    pub(crate) b_part: u64,
    pub(crate) b_logit: u64,
    pub(crate) b_ids: u64,
    pub(crate) b_wts: u64,
    pub(crate) b_counter: u64,
    pub(crate) b_fin: u64,
    // int8 activation blobs (shaders/common.glsl)
    pub(crate) b_xnq: u64,
    pub(crate) b_moeq: u64,
    pub(crate) b_attnq: u64,
    pub(crate) b_actq: u64,
    pub(crate) b_finq: u64,
    // f16 activations for the XMX matmuls
    pub(crate) b_x16: u64,
    pub(crate) b_act16: u64,
    // batched MoE: routing groups, tile worklist, indirect args, per-entry outputs
    pub(crate) b_cnt: u64,
    pub(crate) b_off: u64,
    pub(crate) b_list: u64,
    pub(crate) b_tiles: u64,
    pub(crate) b_ind: u64,
    pub(crate) b_mo: u64,
    pub(crate) o_ind: u64,
    /// host mapping of b_emb
    pub(crate) h_emb: *mut u8,
    // per slot
    pub(crate) k_cache: Vec<u64>,
    pub(crate) v_cache: Vec<u64>,
    pub(crate) ring: Vec<u64>,
    pub(crate) cells: Vec<u32>,
    pub(crate) slot_swa: Vec<bool>,
    pub(crate) swa_cells: usize,

    // look-ahead expert prefetching (decode ntok=1)
    pub(crate) prefetch_k: i32,
    pub(crate) prefetch_max: i32,
    pub(crate) prefetch_res: bool,
    pub(crate) prefetch_mix: bool,

    // recording state
    pub(crate) cb: avk::CommandBuffer,
    pub(crate) ntok: usize,
    pub(crate) t_rec0: f64,
    pub(crate) ts_names: Vec<String>,
}

// SAFETY: h_emb points into `act`'s persistent host mapping, owned by this engine.
unsafe impl Send for Engine {}

/// Byte offsets of the activation buffers for a chunk of `t` tokens; `total` is the allocation size.
struct ActLayout {
    emb: usize,
    a: usize,
    b: usize,
    f: usize,
    h6: usize,
    h12a: usize,
    h12b: usize,
    o17a: usize,
    o17b: usize,
    mix: usize,
    msg: usize,
    ctl: usize,
    g: usize,
    xn: usize,
    moe_xn: usize,
    inv: usize,
    moe_in: usize,
    moe_ctl: usize,
    qkv: usize,
    q: usize,
    r: usize,
    attn: usize,
    part: usize,
    logit: usize,
    ids: usize,
    wts: usize,
    counter: usize,
    fin: usize,
    xnq: usize,
    moeq: usize,
    attnq: usize,
    actq: usize,
    finq: usize,
    x16: usize,
    act16: usize,
    cnt: usize,
    off: usize,
    list: usize,
    tiles: usize,
    ind: usize,
    mo: usize,
    total: usize,
}

/// Byte offset of the speculative next-layer router logits within `b_logit` (past one token's logits).
fn spec_logit_off(hp: &HParams) -> usize {
    (hp.n_expert * 4).next_multiple_of(256)
}

/// Byte offset of the speculative router ids / weights within `b_ids` / `b_wts` (past one token's).
fn spec_ids_off(hp: &HParams) -> usize {
    (hp.n_expert_used * 4).next_multiple_of(64)
}

/// Byte layout of the host-visible `ids_host` readback (streamed MoE): routing ids for a full chunk, then the
/// decode step's weights, the speculative next-layer router logits and the current router logits.
#[derive(Clone, Copy, Default)]
pub(crate) struct IdsHostLayout {
    pub wts: usize,
    pub spec: usize,
    pub cur: usize,
    pub total: usize,
}

impl IdsHostLayout {
    fn new(max_t: usize, n_used: usize, n_expert: usize) -> Self {
        let wts = (max_t * n_used * 4).next_multiple_of(64);
        let spec = (wts + n_used * 4).next_multiple_of(64);
        let cur = (spec + n_expert * 4).next_multiple_of(64);
        Self { wts, spec, cur, total: cur + n_expert * 4 }
    }
}

impl ActLayout {
    fn new(hp: &HParams, t: usize) -> Self {
        let e = hp.n_embd;
        let mut off = 0usize;
        let mut take = |bytes: usize| {
            let o = off;
            off += (bytes + 255) & !255usize;
            o
        };
        let v = t * e * 4; // one f32 vector per token
        let mut l = ActLayout {
            emb: take(v),
            a: take(v),
            b: take(v),
            f: take(v),
            h6: take(v),
            h12a: take(v),
            h12b: take(v),
            o17a: take(v),
            o17b: take(v),
            mix: take(3 * v),
            msg: take(4 * v),
            ctl: take(3 * v),
            g: take(t * 4 * 64 * 4),
            xn: take(3 * v),
            moe_xn: take(v),
            inv: take(t * 16 * 4),
            moe_in: take(v),
            moe_ctl: take(v),
            qkv: take(t * QKV_STRIDE as usize * 4),
            q: take(t * 3072 * 4),
            // attention partials: decode uses up to NSPLIT_MAX splits for <= NT tokens, batches use one split
            r: take(t * 384 * 4),
            attn: take(t * 3072 * 4),
            part: take((Engine::NT * Engine::NSPLIT_MAX).max(t) * 24 * 130 * 4),
            // decode also holds the speculative next-layer router outputs past the current ones
            logit: take((t * hp.n_expert * 4).max(spec_logit_off(hp) + hp.n_expert * 4)),
            ids: take((t * hp.n_expert_used * 4).max(spec_ids_off(hp) + hp.n_expert_used * 4)),
            wts: take((t * hp.n_expert_used * 4).max(spec_ids_off(hp) + hp.n_expert_used * 4)),
            counter: take(64),
            fin: take(v),
            xnq: take(t * 3 * blob(e as u32) as usize),
            moeq: take(t * blob(e as u32) as usize),
            attnq: take(t * blob(3072) as usize),
            actq: take(t * hp.n_expert_used * blob(hp.n_ff_exp as u32) as usize),
            finq: take(t * blob(e as u32) as usize),
            x16: take(t * (3 * e).max(3072) * 2), // f16 activations for the XMX matmuls
            act16: take(t * hp.n_expert_used * hp.n_ff_exp * 2), // f16 MoE intermediate activations for XMX
            cnt: take(hp.n_expert * 4),
            off: take(hp.n_expert * 4),
            list: take(t * hp.n_expert_used * 4),
            tiles: take((t * hp.n_expert_used / 32 + hp.n_expert + 16) * 4),
            ind: take(64),
            mo: take(hp.n_expert_used * v),
            total: 0,
        };
        l.total = off;
        l
    }
}

impl Engine {
    /// Largest prefill chunk (tokens per forward call). 1024 fills the MoE kernels' 64-entry expert tiles (~64
    /// entries per expert); measured +14% prefill over 512, while 2048 adds only ~3% for twice the activations and
    /// SWA KV. The per-engine chunk (`max_t`) is set from --ubatch and sizes the activations and SWA KV.
    pub const MAX_T: usize = 1024;
    /// Smallest allocated chunk: the 2DSD tree verify runs up to TwodsdRunner::MAX_NODES (128) tokens per call.
    pub const MIN_T: usize = 128;
    /// token tile of the batched kernels; the decode MoE path takes <= NT tokens
    pub const NT: usize = 8;
    /// conv history ring (positions)
    pub const RING: usize = 16;
    pub const NSPLIT_MAX: usize = 64;

    /// Allocated chunk for a --ubatch value.
    pub fn alloc_t(ubatch: usize) -> usize {
        ubatch.clamp(Self::MIN_T, Self::MAX_T)
    }

    /// Bytes of the activation buffer for an allocated chunk of `t` tokens (excludes the DSpark taps).
    pub fn activation_bytes(hp: &HParams, t: usize) -> usize {
        ActLayout::new(hp, t).total
    }

    /// `ubatch`: prefill chunk (1..=MAX_T); buffers are sized for `alloc_t(ubatch)` tokens.
    pub fn new(m: &Model, vk: Arc<VkContext>, n_ctx: usize, kv: KvType, ubatch: usize, verbose: bool) -> Self {
        if !(1..=Self::MAX_T).contains(&ubatch) {
            die!("--ubatch must be 1..{}", Self::MAX_T);
        }
        let hp = m.hp.clone();
        if hp.n_expert > MAX_EXPERT || hp.n_expert_used > MAX_USED || hp.n_expert_used > hp.n_expert {
            die!("MoE {} experts / {} used exceeds the kernels' {MAX_EXPERT} / {MAX_USED}", hp.n_expert, hp.n_expert_used);
        }
        let n_slots = hp.n_slots();
        let t = Self::alloc_t(ubatch);
        let swa_cells = hp.n_swa + t;

        let lay = ActLayout::new(&hp, t);
        let off = lay.total;
        let act = vk.alloc(off, "activations", false);
        // SAFETY: act.host maps `off` bytes
        unsafe { std::ptr::write_bytes(act.host, 0, off) };
        let a = act.addr;
        let b_inv_mix = a + lay.inv as u64;
        let b_inv_msg = b_inv_mix + (t * 4 * 4) as u64;
        let b_inv_ffn = b_inv_msg + (t * 4 * 4) as u64;
        // SAFETY: lay.emb < off
        let h_emb = unsafe { act.host.add(lay.emb) };

        // KV cache and conv rings, per cache slot (one buffer per slot keeps long contexts under maxBufferSize).
        // Row = one kv head of one cell: f16 = 256 B; TurboQuant = codes (64 / 48 B) + f32 scale in a scale plane
        let mut kv_bytes = 0usize;
        let mut slot_swa = vec![false; n_slots];
        let mut cells = vec![0u32; n_slots];
        let conv = vk.alloc(n_slots * Self::RING * CONV_CH as usize * 4, "conv state", false);
        let mut kv_bufs = Vec::with_capacity(n_slots);
        let mut k_cache = Vec::with_capacity(n_slots);
        let mut v_cache = Vec::with_capacity(n_slots);
        let mut ring = Vec::with_capacity(n_slots);
        for s in 0..n_slots {
            let p = if s < hp.n_layer {
                s
            } else {
                hp.loop_start + (s - hp.n_layer) % (hp.loop_end - hp.loop_start)
            };
            slot_swa[s] = hp.is_swa[p];
            cells[s] = if slot_swa[s] { swa_cells as u32 } else { n_ctx as u32 };
            let rows = cells[s] as usize * hp.n_head_kv;
            let plane = (rows * kv.code_bytes(slot_swa[s]) + 255) & !255usize;
            let b = vk.alloc(2 * plane, "kv cache", false);
            kv_bytes += 2 * plane;
            k_cache.push(b.addr);
            v_cache.push(b.addr + plane as u64);
            kv_bufs.push(b);
            ring.push(conv.addr + (s * Self::RING * CONV_CH as usize * 4) as u64);
        }
        let out_logits = vk.alloc(Self::NT * hp.n_vocab_padded * 4, "logits", true);
        let has_streamed = m.has_streamed();
        let ihl = IdsHostLayout::new(t, hp.n_expert_used, hp.n_expert);
        let mut ids_host = None;
        let mut slot_tbl = None;
        let mut prefetch_k = 6;
        let mut prefetch_max = 2;
        let mut prefetch_res = true;
        let mut prefetch_mix = false;
        if has_streamed {
            ids_host = Some(vk.alloc(ihl.total, "moe ids host", true));
            slot_tbl = Some(vk.alloc(2 * hp.n_expert * 8, "moe slot table", false));
            if let Ok(v) = std::env::var("INKLING_PREFETCH_K") {
                prefetch_k = atoi(&v).clamp(0, 16);
            }
            if let Ok(v) = std::env::var("INKLING_PREFETCH_MAX") {
                prefetch_max = atoi(&v).clamp(0, 16);
            }
            if let Ok(v) = std::env::var("INKLING_PREFETCH_RES") {
                prefetch_res = atoi(&v) != 0;
            }
            if let Ok(v) = std::env::var("INKLING_PREFETCH_MIX") {
                prefetch_mix = atoi(&v) != 0;
            }
        }
        if verbose {
            eprintln!(
                "engine: ctx {}, kv cache {} {:.0} MiB, conv state {:.0} MiB, activations {:.0} MiB",
                n_ctx,
                kv.name(),
                kv_bytes as f64 / 1048576.0,
                conv.size as f64 / 1048576.0,
                act.size as f64 / 1048576.0
            );
        }

        let at = |o: usize| a + o as u64;
        Engine {
            pos: 0,
            n_ctx,
            kv,
            max_t: t,
            ubatch,
            stream_tail_skip: 0,
            stream_standin: 0.0,
            profile: false,
            prof: Vec::new(),
            timing: EngineTiming::default(),
            vk,
            iq1s_grid: m.iq1s_grid,
            has_streamed,
            pipes: HashMap::new(),
            b_emb: at(lay.emb),
            b_a: at(lay.a),
            b_b: at(lay.b),
            b_f: at(lay.f),
            b_h6: at(lay.h6),
            b_h12: [at(lay.h12a), at(lay.h12b)],
            b_out17: [at(lay.o17a), at(lay.o17b)],
            b_mix: at(lay.mix),
            b_msg: at(lay.msg),
            b_ctl: at(lay.ctl),
            b_g: at(lay.g),
            b_moe_in: at(lay.moe_in),
            b_moe_ctl: at(lay.moe_ctl),
            b_xn: at(lay.xn),
            b_moe_xn: at(lay.moe_xn),
            b_inv_mix,
            b_inv_msg,
            b_inv_ffn,
            b_qkv: at(lay.qkv),
            b_q: at(lay.q),
            b_r: at(lay.r),
            b_attn: at(lay.attn),
            b_part: at(lay.part),
            b_logit: at(lay.logit),
            b_ids: at(lay.ids),
            b_wts: at(lay.wts),
            b_counter: at(lay.counter),
            b_fin: at(lay.fin),
            b_xnq: at(lay.xnq),
            b_moeq: at(lay.moeq),
            b_attnq: at(lay.attnq),
            b_actq: at(lay.actq),
            b_finq: at(lay.finq),
            b_x16: at(lay.x16),
            b_act16: at(lay.act16),
            b_cnt: at(lay.cnt),
            b_off: at(lay.off),
            b_list: at(lay.list),
            b_tiles: at(lay.tiles),
            b_ind: at(lay.ind),
            b_mo: at(lay.mo),
            o_ind: lay.ind as u64,
            h_emb,
            act,
            conv,
            out_logits,
            taps_buf: None,
            ids_host,
            ihl,
            spec_logit_off: spec_logit_off(&hp) as u64,
            spec_ids_off: spec_ids_off(&hp) as u64,
            slot_tbl,
            saved: Vec::new(),
            kv_bufs,
            k_cache,
            v_cache,
            ring,
            cells,
            slot_swa,
            swa_cells,
            prefetch_k,
            prefetch_max,
            prefetch_res,
            prefetch_mix,
            hp,
            cb: avk::CommandBuffer::null(),
            ntok: 0,
            t_rec0: 0.0,
            ts_names: Vec::new(),
        }
    }

    pub fn reset(&mut self) {
        self.pos = 0;
    }

    /// Enable capturing DSpark target feature taps (visits 5, 23, 41, and final norm 48) in forward().
    pub fn enable_taps(&mut self) {
        if self.taps_buf.is_none() {
            self.taps_buf = Some(self.vk.alloc(4 * self.max_t * self.hp.n_embd * 4, "dspark taps", false));
        }
    }

    pub fn taps_addr(&self) -> u64 {
        self.taps_buf.as_ref().map_or(0, |b| b.addr)
    }

    pub fn tap_stride(&self) -> u32 {
        (self.max_t * self.hp.n_embd) as u32
    }

    /// Logits written by the last forward(): `count` floats from the start of the logits buffer.
    pub fn out_logits_slice(&self, count: usize) -> &[f32] {
        self.out_logits.as_f32_slice(count)
    }

    /// Prompt-cache checkpoints: copies of the state that a later position can overwrite for an earlier one, i.e.
    /// the conv rings and the sliding-window KV slots. Full-attention cells are indexed by position, so a saved
    /// state at position p stays usable as long as cells [0, p) still hold the same tokens (the caller tracks that).
    pub fn state_bytes(&self) -> usize {
        let mut bytes = self.conv.size;
        for (s, b) in self.kv_bufs.iter().enumerate() {
            if self.slot_swa[s] {
                bytes += b.size;
            }
        }
        bytes
    }

    pub(crate) fn copy_state(&mut self, slot: usize, save: bool) {
        if self.saved.len() <= slot {
            self.saved.resize_with(slot + 1, || None);
        }
        if self.saved[slot].is_none() {
            let bytes = self.state_bytes();
            self.saved[slot] = Some(self.vk.alloc(bytes, "prompt-cache checkpoint", false));
        }
        let dst = self.saved[slot].as_ref().unwrap().buf;
        let mut parts: Vec<(avk::Buffer, usize)> = vec![(self.conv.buf, self.conv.size)];
        for (s, b) in self.kv_bufs.iter().enumerate() {
            if self.slot_swa[s] {
                parts.push((b.buf, b.size));
            }
        }
        let c = self.vk.begin(true);
        self.vk.barrier_full(c);
        let mut off = 0u64;
        for (buf, size) in parts {
            let r = [avk::BufferCopy {
                src_offset: if save { 0 } else { off },
                dst_offset: if save { off } else { 0 },
                size: size as u64,
            }];
            let (src, dstb) = if save { (buf, dst) } else { (dst, buf) };
            // SAFETY: valid recording command buffer and live buffers
            unsafe { self.vk.device().cmd_copy_buffer(c, src, dstb, &r) };
            off += size as u64;
        }
        self.vk.barrier_full(c);
        self.vk.end(c);
        self.vk.submit_wait(c);
        self.vk.free_cmd(c);
    }

    pub fn save_state(&mut self, slot: usize) {
        self.copy_state(slot, true);
    }

    pub fn load_state(&mut self, slot: usize) {
        self.copy_state(slot, false);
    }

    pub fn pipe(&mut self, name: &str, wg: u32, subgroup: u32, extra: &[u32]) -> Arc<VkPipeline> {
        let mut key = format!("{name}/{wg}");
        for v in extra {
            key.push(',');
            key.push_str(&v.to_string());
        }
        if let Some(p) = self.pipes.get(&key) {
            return Arc::clone(p);
        }
        let Some(code) = find_shader(name) else {
            die!("shader {name} not built");
        };
        let mut spec: Vec<u32> = Vec::with_capacity(extra.len() + 1);
        if wg > 0 {
            spec.push(wg);
        }
        spec.extend_from_slice(extra);
        let p = Arc::new(self.vk.pipeline(name, code, 192, &spec, subgroup));
        self.pipes.insert(key, Arc::clone(&p));
        p
    }

    pub(crate) fn begin_cb(&mut self) {
        self.cb = self.vk.begin(true);
        self.ts_names.clear();
        if self.profile || self.has_streamed {
            self.vk.timestamp(self.cb, 0, if self.profile { 4096 } else { 2 });
        }
        self.t_rec0 = now_s();
    }

    pub(crate) fn flush_cb(&mut self, m: &mut Model) {
        let ts_pair = !self.profile && self.has_streamed;
        if ts_pair {
            self.vk.timestamp(self.cb, 1, 4096);
        }
        self.vk.end(self.cb);
        let t_end = now_s();
        if m.has_active_prefetch() {
            self.vk.submit(self.cb);
            loop {
                m.poll_prefetch();
                let timeout_ns = if m.has_active_prefetch() { 50000u64 } else { u64::MAX };
                if self.vk.wait_timeout(timeout_ns) {
                    break;
                }
            }
            m.poll_prefetch();
        } else {
            self.vk.submit_wait(self.cb);
        }
        m.on_gpu_idle();
        let t_done = now_s();
        self.timing.record += t_end - self.t_rec0;
        let gpu_wall = t_done - t_end;
        self.timing.gpu += gpu_wall;
        self.timing.syncs += 1;
        if ts_pair {
            let exec_s = self.vk.read_timestamps(2)[1] * 1e-3;
            self.timing.gpu_exec += exec_s;
            self.timing.gpu_sync += (gpu_wall - exec_s).max(0.0);
        }
        self.vk.free_cmd(self.cb);
        self.cb = avk::CommandBuffer::null();
        if self.profile && !self.ts_names.is_empty() {
            let ms = self.vk.read_timestamps(self.ts_names.len() as u32 + 1);
            for (i, n) in self.ts_names.drain(..).enumerate() {
                self.prof.push((n, ms[i + 1] - ms[i]));
            }
        }
    }

    pub(crate) fn dispatch<T: Copy>(&mut self, p: &VkPipeline, push: &T, gx: u32, gy: u32, gz: u32, barrier: bool) {
        self.vk.dispatch(self.cb, p, push, gx, gy, gz);
        self.after_dispatch(p, barrier);
    }

    pub(crate) fn dispatch_indirect<T: Copy>(
        &mut self,
        p: &VkPipeline,
        push: &T,
        ind_off: u64,
        barrier: bool,
        pre_barrier: bool,
    ) {
        if pre_barrier {
            self.vk.barrier_full(self.cb); // the indirect arguments were written by an earlier dispatch
        }
        self.vk.dispatch_indirect(self.cb, p, push, self.act.buf, ind_off);
        self.after_dispatch(p, barrier);
    }

    #[inline]
    fn after_dispatch(&mut self, p: &VkPipeline, barrier: bool) {
        if self.profile {
            self.ts_names.push(p.name.clone());
            self.vk.barrier(self.cb);
            self.vk.timestamp(self.cb, self.ts_names.len() as u32, 4096);
        } else if barrier {
            self.vk.barrier(self.cb);
        }
    }

    pub(crate) fn mix(
        &mut self,
        states: &[u64],
        query: u64,
        nq: usize,
        out: u64,
        nw: Option<&[u64]>,
        inv: u64,
        outq: u64,
        barrier: bool,
    ) {
        if states.len() > 6 {
            die!("mix: too many states");
        }
        let mut p = MixPush::default();
        p.s[..states.len()].copy_from_slice(states);
        for q in 0..nq {
            p.nw[q] = nw.map_or(0, |w| w[q]);
        }
        p.q = query;
        p.o = out;
        p.inv = inv;
        p.oq = outq;
        let e = self.hp.n_embd as u32;
        p.s_stride = e;
        p.o_stride = nq as u32 * e;
        p.o_qstride = e;
        let pp = self.pipe("mix", 576, 16, &[states.len() as u32, nq as u32]);
        self.dispatch(&pp, &p, self.ntok as u32, 1, 1, barrier);
    }

    /// RMSNorm (weighted) of n vectors src[q] (token stride s_stride floats) into out[t][q][n_embd] (+ int8 blobs)
    pub(crate) fn norm(&mut self, src: &[u64], s_stride: u32, nw: &[u64], n: usize, out: u64, outq: u64) {
        let mut p = MixPush::default();
        p.s[..n].copy_from_slice(&src[..n]);
        p.nw[..n].copy_from_slice(&nw[..n]);
        let e = self.hp.n_embd as u32;
        p.o = out;
        p.oq = outq;
        p.s_stride = s_stride;
        p.o_stride = n as u32 * e;
        p.o_qstride = e;
        let pp = self.pipe("norm", 576, 16, &[1, n as u32]);
        self.dispatch(&pp, &p, self.ntok as u32, 1, 1, true);
    }

    /// batched dense matmul on XMX: Y[t][yoff + r] = W[r] . X[t] for rows [r_begin, r_end), f16 X with stride xstride halves
    pub(crate) fn xmx_dense(
        &mut self,
        w: &GpuMat,
        x: u64,
        xstride: u32,
        r_begin: u32,
        r_end: u32,
        y: u64,
        ystride: u32,
        yoff: u32,
        barrier: bool,
    ) {
        let ntok = self.ntok as u32;
        let p = XmxPush {
            wq: w.q,
            ws: w.s,
            wh: w.h,
            wg: self.iq1s_grid,
            x,
            y,
            k: w.k,
            m: r_end,
            blk_row: w.blk_row,
            ntok,
            xstride,
            ystride,
            yoff,
            r_begin,
        };
        let pp = self.pipe(&format!("mm_dense_{}", tname(w.ty)), 256, 8, &[]);
        self.dispatch(&pp, &p, ntok.div_ceil(128), (r_end - r_begin).div_ceil(64), 1, barrier);
    }

    /// f16 copy of n f32 values (n a multiple of 8) for the XMX matmul's activation loads
    #[allow(clippy::wrong_self_convention)]
    pub(crate) fn to_f16(&mut self, x: u64, n: u32, y: u64) {
        let p = ToF16Push { x, y, n8: n / 8, pad: 0 };
        let pp = self.pipe("to_f16", 256, 16, &[]);
        self.dispatch(&pp, &p, (n / 8).div_ceil(256), 1, 1, true);
    }

    /// batched short conv (+ residual) over raw sums of n_used per-token slices of MO (weighted by WTS if set)
    pub(crate) fn conv_res(
        &mut self,
        mo: u64,
        n_used: u32,
        wts: u64,
        res: u64,
        ring_slot: u64,
        conv_w: u64,
        chan_off: u32,
        y: u64,
    ) {
        let e = self.hp.n_embd as u32;
        let c = ConvPush {
            mo,
            y,
            res,
            ring_addr: ring_slot,
            cw: conv_w,
            wts,
            m: e,
            n_used,
            ntok: self.ntok as u32,
            pos0: self.pos as u32,
            ring: Self::RING as u32,
            ring_stride: CONV_CH,
            chan_off,
            pad: 0,
        };
        let pp = self.pipe("moe_combine", 256, 32, &[]);
        self.dispatch(&pp, &c, e.div_ceil(32), (self.ntok as u32).div_ceil(32), 1, true);
    }

    pub(crate) fn mvq(
        &mut self,
        w: &GpuMat,
        x: &[u64; 3],
        xstride: u32,
        b1: u32,
        b2: u32,
        y: u64,
        ystride: u32,
        yoff: u32,
        epi: u32,
        e: &MvqEpi,
        n: usize,
        barrier: bool,
    ) {
        let p = MvPush {
            wq: w.q,
            ws: w.s,
            wh: w.h,
            wg: self.iq1s_grid,
            x0: x[0],
            x1: x[1],
            x2: x[2],
            y,
            e0: e.ring,
            e1: e.conv_w,
            e2: e.res,
            e3: 0,
            k: w.k,
            m: if e.rows != 0 { e.rows } else { w.m },
            b1,
            b2,
            xstride,
            ystride,
            blk_row: w.blk_row,
            yoff,
            pos0: self.pos as u32,
            chan_off: e.chan_off,
            ring: Self::RING as u32,
            blockstart: e.blockstart,
            cap: self.hp.softcap,
            ntok: n as u32,
            ring_stride: CONV_CH,
            nwg: 0,
        };
        let r = if n == 1 { R_ROWS } else { 1 };
        let lpr = lpr_for(w.ty, w.k);
        let rows = MV_WG / lpr * r;
        let pp = self.pipe(&mvq_name(w.ty, if n == 1 { 1 } else { Self::NT }, epi, lpr, r), MV_WG, 16, &[]);
        self.dispatch(&pp, &p, p.m.div_ceil(rows), 1, 1, barrier);
    }

    /// q/k/v (n = 3) or ffn (n = 1) loop controllers
    fn ctrl(&mut self, c: &CtrlPush, n: u32) {
        let e = self.hp.n_embd as u32;
        let ntok = self.ntok as u32;
        if self.ntok > Self::NT {
            let ttiles = ntok.div_ceil(64);
            let p = self.pipe("ctrl_down_xmx", 256, 16, &[]);
            self.dispatch(&p, c, ttiles, n, 1, true);
            let p = self.pipe("ctrl_apply_xmx", 256, 16, &[]);
            self.dispatch(&p, c, ttiles, e / 32, n, true);
        } else {
            let tt: u32 = if self.ntok == 1 { 1 } else { 8 }; // ctrl.comp TT
            let tiles = ntok.div_ceil(tt);
            let p = self.pipe(&format!("ctrl_down_t{tt}"), 64, 16, &[]);
            self.dispatch(&p, c, self.hp.gate_rank as u32, n, tiles, true);
            let p = self.pipe(&format!("ctrl_apply_t{tt}"), 256, 16, &[]);
            self.dispatch(&p, c, e.div_ceil(256), n, tiles, true);
        }
    }

    /// speculative router of the next layer on this layer's MoE input (look-ahead prefetching)
    fn dispatch_spec_router(&mut self, m: &Model, target_ip: usize, blocks: &[u64]) {
        let tl = &m.layers[target_ip];
        let mut x_addr = self.b_moe_xn;
        if self.prefetch_mix {
            let (s, n) = states_with(blocks, self.b_f);
            self.mix(&s[..n], tl.ffn_res_query, 1, self.b_mix, Some(&[tl.ffn_norm]), 0, 0, true);
            x_addr = self.b_mix;
        }
        let rp = RouterPush {
            w: tl.router.q,
            x: x_addr,
            y: self.b_logit + self.spec_logit_off,
            bias: tl.probs_b,
            ids: self.b_ids + self.spec_ids_off,
            wts: self.b_wts + self.spec_ids_off,
            counter: self.b_counter,
            k: tl.router.k,
            m: tl.router.m,
            blk_row: tl.router.blk_row,
            ntok: 1,
            xstride: self.hp.n_embd as u32,
            nwg: tl.router.m.div_ceil(2),
            scale: self.hp.expert_scale,
            n_used: self.hp.n_expert_used as u32,
        };
        let p = self.pipe("router_n1", 16, 16, &[]);
        self.dispatch(&p, &rp, rp.nwg, 1, 1, true);
    }

    fn issue_prefetch(&mut self, m: &mut Model, target_ip: usize) {
        let ne = self.hp.n_expert;
        let host = self.ids_host.as_ref().unwrap().host;
        // SAFETY: ids_host is sized by ihl; the speculative logits were just copied to ihl.spec
        let plg = unsafe { std::slice::from_raw_parts(host.add(self.ihl.spec) as *const f32, ne) };
        let pb = &m.layers[target_ip].probs_b_cpu;
        let mut sc = [(0.0f32, 0u32); MAX_EXPERT];
        for e in 0..ne {
            let p = 1.0f32 / (1.0 + (-plg[e]).exp());
            sc[e] = (p + pb[e], e as u32);
        }
        let mut eff_k = self.prefetch_k;
        if self.stream_tail_skip > 0 {
            eff_k = eff_k.min((self.hp.n_expert_used as i32 - self.stream_tail_skip).max(1));
        }
        let k = (eff_k.max(0) as usize).min(ne);
        sc[..ne].sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut pred = [0u32; 16];
        for i in 0..k {
            pred[i] = sc[i].1;
        }
        m.prefetch_experts(target_ip, &pred[..k], self.prefetch_max as usize);
    }

    /// one transformer layer in cache slot `slot` (physical weights ip). Returns the output buffer.
    pub(crate) fn layer(
        &mut self,
        m: &mut Model,
        slot: usize,
        ip: usize,
        inp: u64,
        out: u64,
        blocks: &mut Vec<u64>,
        bank: Option<&[u64]>,
        bank_out: u64,
        next_ip: Option<usize>,
    ) -> u64 {
        const NT: usize = Engine::NT;
        let swa = self.hp.is_swa[ip];
        let e = self.hp.n_embd as u32;
        let ntok = self.ntok;
        let ntok32 = ntok as u32;
        let nt = if ntok == 1 { 1 } else { NT };
        let pos0 = self.pos as u32;
        let l = &m.layers[ip];

        // ---- attention inputs: depth mix (+ loop controllers), normalized, as int8 blobs -----------
        let nw = if swa { [l.attn_norm; 3] } else { [l.q_norm, l.k_norm, l.v_norm] };
        let nin: usize = if swa && bank.is_none() { 1 } else { 3 }; // distinct attention inputs
        let xnq = if ntok <= NT { self.b_xnq } else { 0 };
        match bank {
            None => {
                if l.attn_res_query != 0 {
                    let (s, n) = states_with(blocks, inp);
                    if l.attn_res_nq != nin {
                        die!("layer {ip}: unexpected attn_res_query width");
                    }
                    self.mix(&s[..n], l.attn_res_query, nin, self.b_xn, Some(&nw), 0, xnq, true);
                } else {
                    self.norm(&[inp; 3], e, &nw, nin, self.b_xn, xnq);
                }
            }
            Some(bk) => {
                let (s, n) = states_with(blocks, inp);
                self.mix(&s[..n], l.attn_res_query, l.attn_res_nq, self.b_mix, None, self.b_inv_mix, 0, false);
                let (s, n) = states_with(bk, bank_out);
                self.mix(&s[..n], l.msg_query, 4, self.b_msg, None, self.b_inv_msg, 0, true);
                // q, k, v controllers: cur = mixed input j, msg = b_msg[t][j]
                let nq = l.attn_res_nq as u32;
                let c = CtrlPush {
                    w: l.ctrl,
                    cur: self.b_mix,
                    msg: self.b_msg,
                    g: self.b_g,
                    out: self.b_ctl,
                    invc: self.b_inv_mix,
                    invm: self.b_inv_msg,
                    cur_cs: if nq == 3 { e } else { 0 },
                    cur_ts: nq * e,
                    cbase: 0,
                    out_cs: e,
                    out_ts: 3 * e,
                    n: e,
                    rank: self.hp.gate_rank as u32,
                    invc_cs: if nq == 3 { 1 } else { 0 },
                    invc_ts: nq,
                    ntok: ntok32,
                    pad1: 0,
                    pad2: 0,
                };
                self.ctrl(&c, 3);
                let src = [self.b_ctl, self.b_ctl + e as u64 * 4, self.b_ctl + 2 * e as u64 * 4];
                self.norm(&src, 3 * e, &nw, 3, self.b_xn, xnq);
            }
        }
        let mut x = [0u64; 3];
        for (j, xj) in x.iter_mut().enumerate() {
            *xj = self.b_xnq + (if nin == 3 { j as u64 } else { 0 }) * blob(e) as u64;
        }

        // ---- fused projections ----------------------------------------------------------------------
        if ntok <= NT {
            // DP4A matvec, rows pick their input segment
            let n_in = l.attn_in.len();
            for (gi, g) in l.attn_in.iter().enumerate() {
                self.mvq(
                    &g.w,
                    &x,
                    nin as u32 * blob(e),
                    g.b1,
                    g.b2,
                    self.b_qkv,
                    QKV_STRIDE,
                    g.yoff,
                    0,
                    &MvqEpi::default(),
                    ntok,
                    gi + 1 == n_in,
                );
            }
        } else {
            // XMX matmul on f16 activations, one dispatch per input segment
            self.to_f16(self.b_xn, ntok32 * nin as u32 * e, self.b_x16);
            for g in &l.attn_in {
                if nin == 1 {
                    self.xmx_dense(&g.w, self.b_x16, e, 0, g.w.m, self.b_qkv, QKV_STRIDE, g.yoff, false);
                } else {
                    let bounds = [0, g.b1, g.b2, g.w.m];
                    for s in 0..3 {
                        if bounds[s] == bounds[s + 1] {
                            continue;
                        }
                        self.xmx_dense(
                            &g.w,
                            self.b_x16 + (s as u64) * e as u64 * 2,
                            nin as u32 * e,
                            bounds[s],
                            bounds[s + 1],
                            self.b_qkv,
                            QKV_STRIDE,
                            g.yoff,
                            false,
                        );
                    }
                }
            }
            self.vk.barrier(self.cb);
        }

        // ---- conv / clip / cache write -------------------------------------------------------------
        let kvt = self.kv.slot(swa);
        let kvn = kvt.name();
        {
            let p = PrepPush {
                qkv: self.b_qkv,
                kc: self.k_cache[slot],
                vc: self.v_cache[slot],
                ring_addr: self.ring[slot],
                kconv: l.k_conv,
                vconv: l.v_conv,
                qclip: l.q_clip,
                rclip: l.rel_clip,
                qout: self.b_q,
                rout: self.b_r,
                pos0,
                ntok: ntok32,
                cells: self.cells[slot],
                ring: Self::RING as u32,
                full: if swa { 0 } else { 1 },
                pad0: 0,
                alpha: self.hp.log_alpha,
                inv_floor: 1.0f32 / self.hp.log_floor,
                qk_clip: self.hp.qk_clip,
                rel_clip: self.hp.rel_clip,
            };
            let pp = self.pipe(&format!("attn_prep_{kvn}"), 128, 32, &[]);
            self.dispatch(&pp, &p, 41, ntok32.div_ceil(16), 1, true);
        }
        // ---- attention ---------------------------------------------------------------------------
        let attn_scale = 1.0f32 / (self.hp.head_dim as f32).sqrt();
        let attn_xmx = ntok > NT && (kvt == KvType::F16 || (kvt == KvType::Tq4 && *TQ4_XMX != 0));
        if attn_xmx {
            let p = AttnPrefillPush {
                q: self.b_q,
                r: self.b_r,
                qkv: self.b_qkv,
                kc: self.k_cache[slot],
                vc: self.v_cache[slot],
                relb: l.rel_bias,
                out16: self.b_x16,
                pos0,
                ntok: ntok32,
                cells: self.cells[slot],
                window: if swa { self.hp.n_swa as u32 } else { 0 },
                extent: self.hp.n_rel_extent as u32,
                pad0: 0,
                scale: attn_scale,
                pad1: 0.0,
            };
            let pp = self.pipe(&format!("attn_prefill_{kvn}"), 256, 8, &[]);
            self.dispatch(&pp, &p, self.hp.n_head as u32, ntok32.div_ceil(32), 1, true);
        } else {
            let mut n = pos0 + ntok32;
            if swa && n > self.hp.n_swa as u32 {
                n = self.hp.n_swa as u32;
            }
            let nsplit =
                if ntok > NT { 1 } else { (Self::NSPLIT_MAX as u32).min(n.div_ceil(128).max(1)) };
            let p = AttnPush {
                q: self.b_q,
                r: self.b_r,
                qkv: self.b_qkv,
                kc: self.k_cache[slot],
                vc: self.v_cache[slot],
                relb: l.rel_bias,
                part: self.b_part,
                pos0,
                ntok: ntok32,
                cells: self.cells[slot],
                window: if swa { self.hp.n_swa as u32 } else { 0 },
                extent: self.hp.n_rel_extent as u32,
                nsplit,
                pad0: 0,
                pad1: 0,
                scale: attn_scale,
                pad2: 0.0,
            };
            // TurboQuant-4 verify rows: one workgroup dequantizes each K/V row once for a group of tokens
            let tg = *KV_GROUP as u32;
            if kvt == KvType::Tq4 && ntok > 1 && ntok <= NT && (tg == 4 || tg == 8) && n >= *KV_GROUP_MIN as u32 {
                let pp = self.pipe(&format!("attn_tq4_g{tg}"), 128, 16, &[]);
                self.dispatch(&pp, &p, self.hp.n_head_kv as u32, nsplit, ntok32.div_ceil(tg), true);
            } else {
                let pp = self.pipe(&format!("attn_{kvn}"), 128, 16, &[]);
                self.dispatch(&pp, &p, self.hp.n_head_kv as u32, nsplit, ntok32, true);
            }

            let c = CombPush {
                part: self.b_part,
                qkv: self.b_qkv,
                out: self.b_attn,
                outq: self.b_attnq,
                nsplit,
                pad: 0,
            };
            let pp = self.pipe(&format!("attn_combine_{kvn}"), 128, 32, &[]);
            self.dispatch(&pp, &c, self.hp.n_head as u32, ntok32, 1, true);
        }
        // ---- output projection + post-conv + residual (or new block) -------------------------------
        let block_start = ip.is_multiple_of(self.hp.block_size);
        if ntok <= NT {
            let xa = [self.b_attnq; 3];
            let ep = MvqEpi {
                ring: self.ring[slot],
                conv_w: l.attn_post_conv,
                res: inp,
                chan_off: 2048,
                blockstart: block_start as u32,
                rows: 0,
            };
            self.mvq(&l.wo, &xa, blob(3072), l.wo.m, l.wo.m, self.b_f, e, 0, 2, &ep, ntok, true);
        } else {
            // XMX matmul to raw outputs, then the short conv + residual
            if !attn_xmx {
                self.to_f16(self.b_attn, ntok32 * 3072, self.b_x16);
            }
            self.xmx_dense(&l.wo, self.b_x16, 3072, 0, l.wo.m, self.b_mo, e, 0, true);
            self.conv_res(
                self.b_mo,
                1,
                0,
                if block_start { 0 } else { inp },
                self.ring[slot],
                l.attn_post_conv,
                2048,
                self.b_f,
            );
        }
        if block_start {
            blocks.push(inp);
        }

        // ---- MoE ----------------------------------------------------------------------------------
        let moeq = if ntok <= MOE_MM_MAX { self.b_moeq } else { 0 };
        {
            let (s, n) = states_with(blocks, self.b_f);
            if bank.is_none() {
                self.mix(&s[..n], l.ffn_res_query, 1, self.b_moe_xn, Some(&[l.ffn_norm]), 0, moeq, true);
            } else {
                self.mix(&s[..n], l.ffn_res_query, 1, self.b_moe_in, None, self.b_inv_ffn, 0, true);
            }
        }
        if bank.is_some() {
            let c = CtrlPush {
                w: l.ctrl,
                cur: self.b_moe_in,
                msg: self.b_msg,
                g: self.b_g,
                out: self.b_moe_ctl,
                invc: self.b_inv_ffn,
                invm: self.b_inv_msg,
                cur_cs: 0,
                cur_ts: e,
                cbase: 3,
                out_cs: 0,
                out_ts: e,
                n: e,
                rank: self.hp.gate_rank as u32,
                invc_cs: 0,
                invc_ts: 1,
                ntok: ntok32,
                pad1: 0,
                pad2: 0,
            };
            self.ctrl(&c, 1);
            self.norm(&[self.b_moe_ctl], e, &[l.ffn_norm], 1, self.b_moe_xn, moeq);
        }
        if ntok <= NT {
            // router (f32 weights and input, as the reference); its last workgroup does the top-k
            let p = RouterPush {
                w: l.router.q,
                x: self.b_moe_xn,
                y: self.b_logit,
                bias: l.probs_b,
                ids: self.b_ids,
                wts: self.b_wts,
                counter: self.b_counter,
                k: l.router.k,
                m: l.router.m,
                blk_row: l.router.blk_row,
                ntok: ntok32,
                xstride: e,
                // one 16-lane group per workgroup (2 rows): 64 workgroups keep the 1.2 MB of router weights streaming
                nwg: l.router.m.div_ceil(2),
                scale: self.hp.expert_scale,
                n_used: self.hp.n_expert_used as u32,
            };
            let pp = self.pipe(&format!("router_n{nt}"), if nt == 1 { 16 } else { 32 }, 16, &[]);
            self.dispatch(&pp, &p, p.nwg, 1, 1, true);
        } else {
            // batch: (row tile, token tile) workgroups, then a per-token top-k
            let p = RouterMmPush {
                w: l.router.q,
                x: self.b_moe_xn,
                y: self.b_logit,
                k: l.router.k,
                m: l.router.m,
                blk_row: l.router.blk_row,
                ntok: ntok32,
                xstride: e,
            };
            let pp = self.pipe("router_mm", 64, 16, &[]);
            self.dispatch(&pp, &p, l.router.m / 8, ntok32.div_ceil(NT as u32), 1, true);
            let k = TopkPush {
                logits: self.b_logit,
                bias: l.probs_b,
                ids: self.b_ids,
                wts: self.b_wts,
                n_expert: self.hp.n_expert as u32,
                scale: self.hp.expert_scale,
                n_used: self.hp.n_expert_used as u32,
                pad: 0,
            };
            let pp = self.pipe("topk", 32, 32, &[]);
            self.dispatch(&pp, &k, ntok32, 1, 1, true);
        }
        let wg = l.gate_up;
        let wd = l.down;
        let ffn_post_conv = l.ffn_post_conv;
        let lpr_g = lpr_for(wg.ty, wg.k);
        let lpr_d = lpr_for(wd.ty, wd.k);
        let n_ff = wg.m / 2;
        let n_used = self.hp.n_expert_used as u32;
        let n_expert = self.hp.n_expert as u32;

        if ntok > MOE_MM_MAX {
            let r = RoutePush {
                ids: self.b_ids,
                cnt: self.b_cnt,
                off: self.b_off,
                list: self.b_list,
                tiles: self.b_tiles,
                ind: self.b_ind,
                n_entries: ntok32 * n_used,
                n_expert,
                n_gu_blk: n_ff / 64,
                n_dn_blk: wd.m.div_ceil(128),
            };
            let pp = self.pipe("moe_route", 256, 32, &[]);
            self.dispatch(&pp, &r, 1, 1, 1, false);
            self.to_f16(self.b_moe_xn, ntok32 * e, self.b_x16);
        } else if ntok > 1 {
            let rows = MV_WG / lpr_d * R_ROWS;
            let r = RoutePush {
                ids: self.b_ids,
                cnt: self.b_cnt,
                off: self.b_off,
                list: self.b_list,
                tiles: self.b_tiles,
                ind: self.b_ind,
                n_entries: ntok32 * n_used,
                n_expert,
                n_gu_blk: n_ff / 32,
                n_dn_blk: wd.m.div_ceil(rows),
            };
            let pp = self.pipe("moe_route", 256, 32, &[]);
            self.dispatch(&pp, &r, 1, 1, 1, false);
        }

        let prefetch_ip = next_ip
            .filter(|&n| ntok == 1 && self.prefetch_k > 0 && m.layers[n].gate_up.streamed);
        let do_approx = ntok == 1 && (self.stream_tail_skip > 0 || self.stream_standin > 0.0);
        let mut slot_gu = 0u64;
        let mut slot_dn = 0u64;
        if wg.streamed {
            if let Some(nip) = prefetch_ip {
                self.dispatch_spec_router(m, nip, blocks);
            }
            self.vk.barrier_full(self.cb);
            let ih = self.ids_host.as_ref().unwrap();
            let (ih_buf, ih_host) = (ih.buf, ih.host);
            let ihl = self.ihl;
            let act_addr = self.act.addr;
            let mut rs = [avk::BufferCopy::default(); 4];
            let mut n_rs = 0;
            let mut region = |src: u64, dst: u64, size: u64| {
                rs[n_rs] = avk::BufferCopy { src_offset: src, dst_offset: dst, size };
                n_rs += 1;
            };
            region(self.b_ids - act_addr, 0, ntok as u64 * n_used as u64 * 4);
            if do_approx {
                region(self.b_wts - act_addr, ihl.wts as u64, n_used as u64 * 4);
            }
            if prefetch_ip.is_some() {
                region(self.b_logit + self.spec_logit_off - act_addr, ihl.spec as u64, n_expert as u64 * 4);
            }
            if do_approx && self.stream_standin > 0.0 {
                region(self.b_logit - act_addr, ihl.cur as u64, n_expert as u64 * 4);
            }
            // SAFETY: recording command buffer, live buffers, in-bounds regions
            unsafe { self.vk.device().cmd_copy_buffer(self.cb, self.act.buf, ih_buf, &rs[..n_rs]) };
            self.flush_cb(m);
            let ts0 = now_s();
            let mut cnt = [0u16; MAX_EXPERT];
            let mut uniq = [0u32; MAX_EXPERT];
            let mut n_uniq = 0usize;
            if do_approx {
                m.poll_prefetch();
                let nu = self.hp.n_expert_used;
                let ne = self.hp.n_expert;
                let mut ids_loc = [0u32; 16];
                let mut wts_loc = [0f32; 16];
                // SAFETY: ids_host is sized by ihl; the regions above were just copied
                unsafe {
                    std::ptr::copy_nonoverlapping(ih_host as *const u32, ids_loc.as_mut_ptr(), nu);
                    std::ptr::copy_nonoverlapping(ih_host.add(ihl.wts) as *const f32, wts_loc.as_mut_ptr(), nu);
                }
                let mut modified = false;
                let mut used = [false; MAX_EXPERT];
                for &id in &ids_loc[..nu] {
                    if (id as usize) < ne {
                        used[id as usize] = true;
                    }
                }

                // 1. Strata-HotRod resident stand-in substitution (when router_weight * gap <= stream_standin)
                if self.stream_standin > 0.0 {
                    let gap_mode = *STANDIN_GAP;
                    let rewt_mode = *STANDIN_REWT;
                    // SAFETY: see above
                    let lg = unsafe { std::slice::from_raw_parts(ih_host.add(ihl.cur) as *const f32, ne) };
                    let pb = &m.layers[ip].probs_b_cpu;
                    let mut prob = [0f32; MAX_EXPERT];
                    let mut sel = [0f32; MAX_EXPERT];
                    for e in 0..ne {
                        prob[e] = 1.0f32 / (1.0 + (-lg[e]).exp());
                        sel[e] = prob[e] + pb[e];
                    }
                    let es = self.hp.expert_scale;
                    let inv_scale = if es > 0.0 { 1.0 / es } else { 1.0 };
                    let mut sub_any = false;
                    for k in 0..nu {
                        let e = ids_loc[k] as usize;
                        if e >= ne || m.is_expert_cached(ip, e as u32) {
                            continue;
                        }
                        let mut best_r: Option<usize> = None;
                        let mut best_sel = -1e30f32;
                        for r in 0..ne {
                            if !used[r] && m.is_expert_ready(ip, r as u32) && sel[r] > best_sel {
                                best_sel = sel[r];
                                best_r = Some(r);
                            }
                        }
                        if let Some(br) = best_r {
                            let rw = wts_loc[k] * inv_scale;
                            let gap = if gap_mode == 1 {
                                (sel[e] - sel[br]).max(0.0)
                            } else {
                                (lg[e] - lg[br]).max(0.0)
                            };
                            if rw * gap <= self.stream_standin {
                                used[e] = false;
                                used[br] = true;
                                ids_loc[k] = br as u32;
                                modified = true;
                                sub_any = true;
                                m.moe_stats.standins += 1;
                            }
                        }
                    }
                    if sub_any && rewt_mode != 0 {
                        let mut wsum = 0.0f32;
                        for &id in &ids_loc[..nu] {
                            wsum += prob[id as usize];
                        }
                        if wsum > 1e-12 {
                            let inv = es / wsum;
                            for k in 0..nu {
                                wts_loc[k] = prob[ids_loc[k] as usize] * inv;
                            }
                        }
                    }
                }

                // 2. Tail skipping: skip non-resident experts at router ranks [nu - K, nu)
                if self.stream_tail_skip > 0 {
                    let renorm = *TAIL_RENORM;
                    let first_skip = (nu as i32 - self.stream_tail_skip).max(1) as usize;
                    let mut n_sk = 0;
                    for k in first_skip..nu {
                        let e = ids_loc[k];
                        if (e as usize) < ne && !m.is_expert_cached(ip, e) {
                            ids_loc[k] = ids_loc[0];
                            wts_loc[k] = 0.0;
                            modified = true;
                            n_sk += 1;
                            m.moe_stats.skipped += 1;
                        }
                    }
                    if n_sk > 0 && renorm != 0 {
                        let mut wsum = 0.0f32;
                        for &w in &wts_loc[..nu] {
                            wsum += w;
                        }
                        if wsum > 1e-12 {
                            let scale = self.hp.expert_scale / wsum;
                            for w in &mut wts_loc[..nu] {
                                *w *= scale;
                            }
                        }
                    }
                }

                if modified {
                    // SAFETY: b_ids / b_wts lie inside the host-mapped activation buffer
                    unsafe {
                        let h = self.act.host;
                        std::ptr::copy_nonoverlapping(
                            ids_loc.as_ptr(),
                            h.add((self.b_ids - act_addr) as usize) as *mut u32,
                            nu,
                        );
                        std::ptr::copy_nonoverlapping(
                            wts_loc.as_ptr(),
                            h.add((self.b_wts - act_addr) as usize) as *mut f32,
                            nu,
                        );
                    }
                }
                for k in 0..nu {
                    if k > 0 && wts_loc[k] == 0.0 {
                        continue; // skipped tail slot
                    }
                    let e = ids_loc[k];
                    if (e as usize) < ne {
                        if cnt[e as usize] == 0 {
                            uniq[n_uniq] = e;
                            n_uniq += 1;
                        }
                        cnt[e as usize] += 1;
                    }
                }
            } else {
                let n_entries = ntok * self.hp.n_expert_used;
                // SAFETY: ids_host holds max_t * n_expert_used u32s
                let ids = unsafe { std::slice::from_raw_parts(ih_host as *const u32, n_entries) };
                for &e in ids {
                    if e < n_expert {
                        if cnt[e as usize] == 0 {
                            uniq[n_uniq] = e;
                            n_uniq += 1;
                        }
                        cnt[e as usize] += 1;
                    }
                }
            }
            let (st_host, st_addr) = {
                let st = self.slot_tbl.as_ref().unwrap();
                (st.host, st.addr)
            };
            let ne = self.hp.n_expert;
            // SAFETY: slot_tbl holds 2 * n_expert u64s, host-mapped
            let tbl = unsafe { std::slice::from_raw_parts_mut(st_host as *mut u64, 2 * ne) };
            let (out_gu, out_dn) = tbl.split_at_mut(ne);
            m.ensure_experts(ip, &uniq[..n_uniq], &cnt, ntok, out_gu, out_dn);
            if let Some(nip) = prefetch_ip {
                self.issue_prefetch(m, nip);
            }
            self.timing.stream += now_s() - ts0;
            slot_gu = st_addr;
            slot_dn = st_addr + ne as u64 * 8;
            self.begin_cb();
        } else if let Some(nip) = prefetch_ip.filter(|_| self.prefetch_res) {
            self.dispatch_spec_router(m, nip, blocks);
            self.vk.barrier_full(self.cb);
            let r1 = [avk::BufferCopy {
                src_offset: self.b_logit + self.spec_logit_off - self.act.addr,
                dst_offset: self.ihl.spec as u64,
                size: n_expert as u64 * 4,
            }];
            let ih_buf = self.ids_host.as_ref().unwrap().buf;
            // SAFETY: recording command buffer, live buffers, in-bounds region
            unsafe { self.vk.device().cmd_copy_buffer(self.cb, self.act.buf, ih_buf, &r1) };
            self.flush_cb(m);
            let ts0 = now_s();
            self.issue_prefetch(m, nip);
            self.timing.stream += now_s() - ts0;
            self.begin_cb();
        }

        let grid = self.iq1s_grid;
        let hp = &self.hp;
        let (beta, lb) = (hp.situ_beta, hp.situ_lb);
        if ntok == 1 {
            // single token: stream the 8 active experts directly
            let p = GuPush {
                wq: wg.q,
                ws: wg.s,
                wh: wg.h,
                wg: grid,
                x: self.b_moeq,
                act: self.b_actq,
                ids: self.b_ids,
                es_q: wg.es_q,
                es_s: wg.es_s,
                es_h: wg.es_h,
                esc: wg.exp_scale,
                slot: slot_gu,
                k: wg.k,
                n_ff,
                blk_row: wg.blk_row,
                n_used,
                beta,
                lb,
                xstride: blob(e),
                astride: blob(n_ff),
            };
            let pp = self.pipe(&format!("moe_gu_{}_l{lpr_g}", moe_tname(&wg)), 16 * lpr_g, 16, &[]);
            self.dispatch(&pp, &p, n_ff / 32, n_used, ntok32, true);

            let d = DownPush {
                wq: wd.q,
                ws: wd.s,
                wh: wd.h,
                wg: grid,
                act: self.b_actq,
                ids: self.b_ids,
                wts: self.b_wts,
                y: out,
                es_q: wd.es_q,
                es_s: wd.es_s,
                es_h: wd.es_h,
                ring_addr: self.ring[slot],
                cw: ffn_post_conv,
                res: self.b_f,
                esc: wd.exp_scale,
                slot: slot_dn,
                k: wd.k,
                m: wd.m,
                blk_row: wd.blk_row,
                n_used,
                ntok: ntok32,
                pos0,
                ring: Self::RING as u32,
                ring_stride: CONV_CH,
                chan_off: 4352,
                astride: blob(wd.k),
                pad1: 0,
                pad2: 0,
            };
            let rpw = 16 / lpr_d * R_ROWS;
            let pp = self.pipe(&format!("moe_down_{}_n{nt}_l{lpr_d}_r{R_ROWS}", moe_tname(&wd)), 16 * n_used, 16, &[]);
            self.dispatch(&pp, &d, wd.m.div_ceil(rpw), 1, 1, true);
        } else if ntok > MOE_MM_MAX {
            // XMX MoE grouped by expert: 64-entry tile worklist + indirect dispatch
            let p = GuXmxPush {
                wq: wg.q,
                ws: wg.s,
                wh: wg.h,
                wg: grid,
                x: self.b_x16,
                act: self.b_act16,
                cnt: self.b_cnt,
                off: self.b_off,
                list: self.b_list,
                tiles: self.b_tiles,
                es_q: wg.es_q,
                es_s: wg.es_s,
                es_h: wg.es_h,
                esc: wg.exp_scale,
                slot: slot_gu,
                k: wg.k,
                n_ff,
                blk_row: wg.blk_row,
                n_used,
                beta,
                lb,
                xstride: e,
                astride: n_ff,
            };
            let pp = self.pipe(&format!("moe_gu_xmx_{}", moe_tname(&wg)), 256, 8, &[]);
            self.dispatch_indirect(&pp, &p, self.o_ind, true, true);

            let d = DnXmxPush {
                wq: wd.q,
                ws: wd.s,
                wh: wd.h,
                wg: grid,
                act: self.b_act16,
                mo: self.b_mo,
                cnt: self.b_cnt,
                off: self.b_off,
                list: self.b_list,
                tiles: self.b_tiles,
                es_q: wd.es_q,
                es_s: wd.es_s,
                es_h: wd.es_h,
                esc: wd.exp_scale,
                slot: slot_dn,
                k: wd.k,
                m: wd.m,
                blk_row: wd.blk_row,
                astride: wd.k,
            };
            let pp = self.pipe(&format!("moe_down_xmx_{}", moe_tname(&wd)), 256, 8, &[]);
            self.dispatch_indirect(&pp, &d, self.o_ind + 12, true, false);
            self.conv_res(self.b_mo, n_used, self.b_wts, self.b_f, self.ring[slot], ffn_post_conv, 4352, out);
        } else {
            // small batch (2..16): DP4A grouped by expert via indirect active-expert dispatch
            let p = GuMmPush {
                wq: wg.q,
                ws: wg.s,
                wh: wg.h,
                wg: grid,
                x: self.b_moeq,
                act: self.b_actq,
                cnt: self.b_cnt,
                off: self.b_off,
                list: self.b_list,
                tiles: self.b_tiles,
                es_q: wg.es_q,
                es_s: wg.es_s,
                es_h: wg.es_h,
                esc: wg.exp_scale,
                slot: slot_gu,
                k: wg.k,
                n_ff,
                blk_row: wg.blk_row,
                n_used,
                beta,
                lb,
                xstride: blob(e),
                astride: blob(n_ff),
            };
            let pp = self.pipe(&format!("moe_gu_mm_{}_l{lpr_g}", moe_tname(&wg)), 32 * lpr_g, 16, &[]);
            self.dispatch_indirect(&pp, &p, self.o_ind, true, true);

            let d = DMmPush {
                wq: wd.q,
                ws: wd.s,
                wh: wd.h,
                wg: grid,
                act: self.b_actq,
                mo: self.b_mo,
                cnt: self.b_cnt,
                off: self.b_off,
                list: self.b_list,
                tiles: self.b_tiles,
                es_q: wd.es_q,
                es_s: wd.es_s,
                es_h: wd.es_h,
                esc: wd.exp_scale,
                slot: slot_dn,
                k: wd.k,
                m: wd.m,
                blk_row: wd.blk_row,
                astride: blob(wd.k),
            };
            let pp = self.pipe(&format!("moe_down_mm_{}_l{lpr_d}_r{R_ROWS}", moe_tname(&wd)), MV_WG, 16, &[]);
            self.dispatch_indirect(&pp, &d, self.o_ind + 12, true, false);
            self.conv_res(self.b_mo, n_used, self.b_wts, self.b_f, self.ring[slot], ffn_post_conv, 4352, out);
        }
        out
    }

    fn final_features(&mut self, m: &Model, cur: u64, blocks: &[u64], quantized: u64) {
        let e = self.hp.n_embd;
        let (s, n) = states_with(blocks, cur);
        self.mix(&s[..n], m.output_res_query, 1, self.b_fin, Some(&[m.output_norm]), 0, quantized, true);
        if let Some(tb) = &self.taps_buf {
            let r = [avk::BufferCopy {
                src_offset: self.b_fin - self.act.addr,
                dst_offset: (3 * self.max_t * e * 4) as u64,
                size: (self.ntok * e * 4) as u64,
            }];
            self.vk.barrier_full(self.cb);
            // SAFETY: recording command buffer, live buffers, in-bounds region
            unsafe { self.vk.device().cmd_copy_buffer(self.cb, self.act.buf, tb.buf, &r) };
        }
    }

    pub(crate) fn output(&mut self, m: &Model, cur: u64, blocks: &[u64], all_logits: bool) {
        self.final_features(m, cur, blocks, self.b_finq);
        let e = self.hp.n_embd;
        let first = if all_logits { 0 } else { self.ntok - 1 };
        let x = self.b_finq + first as u64 * blob(e as u32) as u64;
        let ep = MvqEpi { rows: self.hp.n_vocab as u32, ..MvqEpi::default() }; // padded vocabulary rows are skipped
        let nv = self.hp.n_vocab as u32;
        let epi = if self.hp.softcap > 0.0 { 1 } else { 0 };
        let w = m.output;
        self.mvq(&w, &[x; 3], blob(e as u32), nv, nv, self.out_logits.addr, nv, 0, epi, &ep, self.ntok - first, true);
    }

    fn tap_copy(&mut self, tap_idx: usize, src_addr: u64) {
        let Some(tb) = &self.taps_buf else { return };
        let e = self.hp.n_embd;
        let r = [avk::BufferCopy {
            src_offset: src_addr - self.act.addr,
            dst_offset: (tap_idx * self.max_t * e * 4) as u64,
            size: (self.ntok * e * 4) as u64,
        }];
        self.vk.barrier_full(self.cb);
        // SAFETY: recording command buffer, live buffers, in-bounds region
        unsafe { self.vk.device().cmd_copy_buffer(self.cb, self.act.buf, tb.buf, &r) };
        self.vk.barrier_full(self.cb);
    }

    /// Runs tokens at positions [pos, pos+n). Logits of the last token (all n if all_logits), unpadded vocab.
    pub fn forward(&mut self, m: &mut Model, toks: &[i32], all_logits: bool) -> &[f32] {
        let rows = if all_logits { toks.len() } else { 1 };
        self.forward_chunk(m, toks, rows);
        self.out_logits.as_f32_slice(rows * self.hp.n_vocab)
    }

    fn forward_chunk(&mut self, m: &mut Model, toks: &[i32], rows: usize) {
        let n = toks.len();
        if !(1..=self.max_t).contains(&n) {
            die!("forward: 1..{} tokens per call", self.max_t);
        }
        if rows > Self::NT {
            die!("forward: all_logits needs <= {} tokens", Self::NT);
        }
        if self.pos + n > self.n_ctx {
            die!("context full ({})", self.n_ctx);
        }
        if m.experts_unloaded() {
            m.reload_experts(true);
        }
        self.ntok = n;
        let e = self.hp.n_embd;
        let t0 = now_s();
        {
            // SAFETY: h_emb maps max_t * n_embd f32s inside the activation buffer
            let emb = unsafe { std::slice::from_raw_parts_mut(self.h_emb as *mut f32, n * e) };
            for (t, &tok) in toks.iter().enumerate() {
                m.embed(tok, &mut emb[t * e..(t + 1) * e]);
            }
        }
        self.timing.embed += now_s() - t0;

        self.begin_cb();

        let mut blocks: Vec<u64> = Vec::new();
        let mut cur = self.b_emb;
        let (b_a, b_b) = (self.b_a, self.b_b);
        let next_buf = |avoid: u64| if avoid == b_a { b_b } else { b_a };
        let s = self.hp.loop_start;
        let eend = self.hp.loop_end;
        let p = self.hp.n_passes;
        let n_layer = self.hp.n_layer;
        let block_size = self.hp.block_size;
        let mut visit = 0;
        // prelude
        for ip in 0..s {
            if visit == 5 {
                self.tap_copy(0, cur);
            }
            visit += 1;
            let out = if ip + 1 == s { self.b_h6 } else { next_buf(cur) };
            let next_ip = (ip + 1 < n_layer).then_some(ip + 1);
            cur = self.layer(m, ip, ip, cur, out, &mut blocks, None, 0, next_ip);
        }
        let prelude = cur;
        let prelude_blocks = blocks.clone();
        let mut bank: Vec<u64> = Vec::new();
        let mut bank_out = 0u64;
        for pass in 0..p {
            if pass > 0 {
                bank.clear();
                bank.extend_from_slice(&blocks[prelude_blocks.len() + 1..]);
                bank_out = cur;
                cur = prelude;
                blocks.clear();
                blocks.extend_from_slice(&prelude_blocks);
            }
            for ip in s..eend {
                if visit == 23 {
                    self.tap_copy(1, cur);
                } else if visit == 41 {
                    self.tap_copy(2, cur);
                }
                visit += 1;
                let slot = if pass == 0 { ip } else { n_layer + (pass - 1) * (eend - s) + (ip - s) };
                let out = if ip + 1 == eend {
                    self.b_out17[pass & 1]
                } else if (ip + 1) % block_size == 0 {
                    self.b_h12[pass & 1]
                } else {
                    next_buf(cur)
                };
                let next_ip = if ip + 1 < eend {
                    Some(ip + 1)
                } else if pass + 1 == p && eend < n_layer {
                    Some(eend)
                } else {
                    None
                };
                let bk = if pass > 0 { Some(bank.as_slice()) } else { None };
                cur = self.layer(m, slot, ip, cur, out, &mut blocks, bk, bank_out, next_ip);
            }
        }
        for ip in eend..n_layer {
            let next_ip = (ip + 1 < n_layer).then_some(ip + 1);
            cur = self.layer(m, ip, ip, cur, next_buf(cur), &mut blocks, None, 0, next_ip);
        }
        if rows > 0 {
            self.output(m, cur, &blocks, rows == n);
        } else if self.taps_buf.is_some() {
            self.final_features(m, cur, &blocks, 0);
        }

        self.flush_cb(m);
        self.timing.calls += 1;
        self.pos += n;
    }

    /// process a long prompt in chunks of ubatch (<= max_t) tokens; returns the last token's logits
    /// `on_chunk(engine, p0, n)` runs after each chunk (e.g. DSpark tap injection).
    pub fn prefill<F: FnMut(&mut Engine, usize, usize)>(&mut self, m: &mut Model, toks: &[i32], mut on_chunk: F) -> &[f32] {
        let ub = self.ubatch.max(1);
        let mut chunks = toks.chunks(ub);
        while let Some(chunk) = chunks.next() {
            let p0 = self.pos;
            self.forward_chunk(m, chunk, usize::from(chunks.len() == 0));
            on_chunk(self, p0, chunk.len());
        }
        if toks.is_empty() {
            return &[];
        }
        self.out_logits.as_f32_slice(self.hp.n_vocab)
    }

    /// record `reps` dispatches of one kernel between two timestamps; returns ms per dispatch
    fn kb_time(&mut self, p: &VkPipeline, push: &[u8], gx: u32, gy: u32, reps: u32) -> f64 {
        self.cb = self.vk.begin(true);
        self.vk.timestamp(self.cb, 0, 4096);
        for _ in 0..reps {
            self.vk.dispatch_bytes(self.cb, p, push, gx, gy, 1);
            self.vk.barrier(self.cb);
        }
        self.vk.timestamp(self.cb, 1, 4096);
        self.vk.end(self.cb);
        self.vk.submit_wait(self.cb);
        self.vk.free_cmd(self.cb);
        self.cb = avk::CommandBuffer::null();
        self.vk.read_timestamps(2)[1] / reps as f64
    }

    fn kb_run(&mut self, label: &str, name: &str, wg: u32, push: &[u8], gx: u32, gy: u32, bytes: f64) {
        let p = self.pipe(name, wg, 16, &[]);
        let ms = self.kb_time(&p, push, gx, gy, 20);
        println!("{label:<10} {name:<30} wg {wg:>4}: {:>8.1} us  {:>6.1} GB/s", ms * 1e3, bytes / (ms * 1e-3) / 1e9);
    }

    fn kb_run_sg(&mut self, label: &str, name: &str, wg: u32, sg: u32, extra: &[u32], push: &[u8], gx: u32) {
        let p = self.pipe(name, wg, sg, extra);
        let ms = self.kb_time(&p, push, gx, 1, 50);
        println!("{label:<10} {name:<30}: {:>8.1} us", ms * 1e3);
    }

    fn kb_sweep_mv(&mut self, label: &str, w: &GpuMat, m_rows: u32, x: u64, xstride: u32, epi: u32) {
        let p = MvPush {
            wq: w.q,
            ws: w.s,
            wh: w.h,
            wg: self.iq1s_grid,
            x0: x,
            x1: x,
            x2: x,
            y: self.out_logits.addr,
            k: w.k,
            m: m_rows,
            b1: m_rows,
            b2: m_rows,
            xstride,
            ystride: m_rows,
            blk_row: w.blk_row,
            ntok: 1,
            cap: self.hp.softcap,
            ..MvPush::default()
        };
        let bytes = (w.es_q + w.es_s + w.es_h) as f64 * m_rows as f64 / w.m as f64;
        for lpr in [4u32, 8, 16] {
            for r in [1u32, 2] {
                for wg in [64u32, 128, 256] {
                    let rows = wg / lpr * r;
                    self.kb_run(label, &mvq_name(w.ty, 1, epi, lpr, r), wg, as_bytes(&p), m_rows.div_ceil(rows), 1, bytes);
                }
            }
        }
    }

    /// development aid: isolated kernel timing on real weights; sweeps launch shapes per kernel
    pub fn kbench(&mut self, m: &mut Model) {
        self.forward(m, &[0], false); // fills ids/activations
        self.ntok = 1;
        let m: &Model = m;
        let l = &m.layers[6];
        if l.gate_up.streamed {
            die!("kbench requires resident layer 6");
        }
        let e = self.hp.n_embd as u32;
        let n_used = self.hp.n_expert_used as u32;
        {
            // MoE gate/up, 8 experts
            let w = &l.gate_up;
            let n_ff = w.m / 2;
            let p = GuPush {
                wq: w.q,
                ws: w.s,
                wh: w.h,
                wg: self.iq1s_grid,
                x: self.b_moeq,
                act: self.b_actq,
                ids: self.b_ids,
                es_q: w.es_q,
                es_s: w.es_s,
                es_h: w.es_h,
                esc: w.exp_scale,
                k: w.k,
                n_ff,
                blk_row: w.blk_row,
                n_used,
                beta: self.hp.situ_beta,
                lb: self.hp.situ_lb,
                xstride: blob(e),
                astride: blob(n_ff),
                ..GuPush::default()
            };
            let bytes = 8.0 * (w.es_q + w.es_s + w.es_h) as f64;
            for lpr in [4u32, 8, 16] {
                let name = format!("moe_gu_{}_l{lpr}", tname(w.ty));
                self.kb_run("moe_gu", &name, 16 * lpr, as_bytes(&p), n_ff / 32, 8, bytes);
            }
        }
        {
            // MoE down, 8 experts
            let w = &l.down;
            let p = DownPush {
                wq: w.q,
                ws: w.s,
                wh: w.h,
                wg: self.iq1s_grid,
                act: self.b_actq,
                ids: self.b_ids,
                wts: self.b_wts,
                y: self.b_a,
                es_q: w.es_q,
                es_s: w.es_s,
                es_h: w.es_h,
                ring_addr: self.ring[6],
                cw: l.ffn_post_conv,
                res: self.b_f,
                esc: w.exp_scale,
                k: w.k,
                m: w.m,
                blk_row: w.blk_row,
                n_used,
                ntok: 1,
                pos0: self.pos as u32,
                ring: Self::RING as u32,
                ring_stride: CONV_CH,
                chan_off: 4352,
                astride: blob(w.k),
                ..DownPush::default()
            };
            let bytes = 8.0 * (w.es_q + w.es_s + w.es_h) as f64;
            for lpr in [4u32, 8, 16] {
                for r in [1u32, 2] {
                    let rpw = 16 / lpr * r;
                    let name = format!("moe_down_{}_n1_l{lpr}_r{r}", tname(w.ty));
                    self.kb_run("moe_down", &name, 16 * self.hp.n_expert_used as u32, as_bytes(&p), w.m.div_ceil(rpw), 1, bytes);
                }
            }
        }
        {
            // fixed cost: trivial dispatch (attention combine over 1 split) and the depth mix
            let c = CombPush {
                part: self.b_part,
                qkv: self.b_qkv,
                out: self.b_attn,
                outq: self.b_attnq,
                nsplit: 1,
                pad: 0,
            };
            let name = format!("attn_combine_{}", self.kv.slot(false).name());
            self.kb_run_sg("fixed", &name, 128, 32, &[], as_bytes(&c), self.hp.n_head as u32);
            let mut mp = MixPush::default();
            for s in &mut mp.s[..5] {
                *s = self.b_a;
            }
            mp.q = if l.attn_res_query != 0 { l.attn_res_query } else { m.output_res_query };
            mp.o = self.b_xn;
            mp.oq = self.b_xnq;
            mp.s_stride = e;
            mp.o_stride = e;
            mp.o_qstride = e;
            self.kb_run_sg("mix", "mix", 576, 16, &[5, 1], as_bytes(&mp), 1);
            mp.nw[0] = l.ffn_norm;
            self.kb_run_sg("mix+norm", "mix", 576, 16, &[5, 1], as_bytes(&mp), 1);
            {
                // alternate 6 different pipelines (as the real graph does) vs repeating one
                let reps = 20;
                let ps: Vec<Arc<VkPipeline>> = (1..=6u32).map(|ns| self.pipe("mix", 576, 16, &[ns, 1])).collect();
                self.cb = self.vk.begin(true);
                self.vk.timestamp(self.cb, 0, 4096);
                for _ in 0..reps {
                    for p in &ps {
                        self.vk.dispatch(self.cb, p, &mp, 1, 1, 1);
                        self.vk.barrier(self.cb);
                    }
                }
                self.vk.timestamp(self.cb, 1, 4096);
                self.vk.end(self.cb);
                self.vk.submit_wait(self.cb);
                self.vk.free_cmd(self.cb);
                self.cb = avk::CommandBuffer::null();
                println!(
                    "{:<10} {:<30}: {:>8.1} us",
                    "switching",
                    "mix ns=1..6 alternating",
                    self.vk.read_timestamps(2)[1] / (reps * 6) as f64 * 1e3
                );
            }
        }
        {
            // raw read bandwidth over 256 MiB of expert weights
            let mut p = StreamPush { src: l.gate_up.q, dst: self.b_a, n_vec4: (256u32 << 20) / 16, iters: 0 };
            for iters in [1u32, 4, 16, 64] {
                for wg in [64u32, 256, 1024] {
                    p.iters = iters;
                    let threads = p.n_vec4 / iters;
                    self.kb_run("stream", "stream", wg, as_bytes(&p), threads.div_ceil(wg), 1, 256.0 * 1048576.0);
                }
            }
        }
        let out = m.output;
        self.kb_sweep_mv("lm_head", &out, self.hp.n_vocab as u32, self.b_finq, blob(e), 1);
        let w0 = l.attn_in[0].w;
        self.kb_sweep_mv("attn_in", &w0, w0.m, self.b_xnq, blob(e), 0);
    }
}
