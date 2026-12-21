//! `qwen4exp` forward pass on Vulkan.
//!
//! Residual: `hc` streams [T][hc][n_embd]. Each layer: attention mixer -> token mixer (GDN or QSA) -> combine,
//! FFN mixer -> MoE + shared expert -> combine. The head mixer feeds the LM head.
//! Matvecs use the DP4A `mvq` kernels on int8 activation blobs; everything else is `q4x.comp`.
//! Routed experts are resident or streamed from the SSD through `ExpertCache` (synced per MoE layer).
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use ash::vk;

use crate::die;
use crate::engine::{DMmPush, DnXmxPush, DownPush, GuMmPush, GuPush, GuXmxPush, MV_WG, RoutePush, ToF16Push, XmxPush, lpr_for, mvq_name, tname, unit_of};
use crate::model::GpuMat;
use crate::qwen4::dflash::Q4DFlash;
use crate::qwen4::experts::ExpertCache;
use crate::qwen4::model::{HcMix, PleRows, Q4Model, Stacked};
use crate::sampler::argmax;
use crate::shaders::find_shader;
use crate::shortlist::{DraftHead, GATHER_SHADER};
use crate::util::as_bytes;
use crate::vk::{VkBuffer, VkContext, VkPipeline};

/// mvq.comp push constants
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
    e: [u64; 4],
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

/// q4x.comp push constants
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct OpPush {
    a: u64,
    b: u64,
    c: u64,
    d: u64,
    n: [u32; 4],
    f: [f32; 2],
    /// conv ops during verification: per-token history snapshots (see `Q4Engine::snap_of`)
    snap: u64,
    snap_stride: u32,
    nsnap: u32,
    /// optimistic multi-layer decode guard: skip when != 0 && *guard != 0xffffffff
    guard: u64,
    /// extra buffer addresses for fused ops
    e: u64,
    f2: u64,
}

/// moe_gu_q.comp (ACT_SILU) push constants: GuPush + guard
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Q4GuPush {
    base: GuPush,
    guard: u64,
}

/// moe_route.comp (WITH_GUARD) push constants: RoutePush + guard
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Q4RoutePush {
    base: RoutePush,
    guard: u64,
}

/// gdn_recur.comp push constants (normal / verify read-only / commit replay)
#[repr(C)]
#[derive(Clone, Copy)]
struct RecPush {
    qkv: u64,
    ba: u64,
    state: u64,
    out: u64,
    dt: u64,
    a: u64,
    ntok: u32,
    hk: u32,
    hv: u32,
    stride: u32,
    mode: u32,
    pad0: u32,
    guard: u64,
}

const fn blob(k: usize) -> usize {
    k + k / 2
}

/// Batches above this many tokens use the XMX kernels (f16 activations): `mm_dense_*` for dense matrices and
/// the expert-grouped `moe_*_xmx_*` for the routed experts. Smaller batches use the DP4A int8 kernels.
const XMX_MIN: usize = 64;

/// Most tokens one speculative verification pass checks (pending token + drafts); it stays on the DP4A kernels, whose
/// per-token results are bit-identical to single-token decode.
pub const MAX_VERIFY: usize = 8;

/// Rows per MTP pass (prompt ingestion runs in slices of this many). With hc streams the eh_proj input has
/// MTP_T * hc rows, which must stay <= XMX_MIN (DP4A path; its activation region has no f16 copy).
const MTP_T: usize = 16;

// The second reduction pass consumes one record per lane in a single workgroup.
const SELECT_GROUPS: usize = 256;
const SELECT_RECORD: usize = 16;

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct MtpSelectPush {
    src: u64,
    dst: u64,
    count: u32,
    merge: u32,
    confidence: u32,
    pad: u32,
}

/// Output at `scratch`: row index and (when requested) sum of exp(logit - max).
pub(crate) fn mtp_select(logits: u64, scratch: u64, count: usize, confidence: bool, mut dispatch: impl FnMut(&MtpSelectPush, u32)) {
    let groups = count.div_ceil(1024).min(SELECT_GROUPS) as u32;
    let parts = scratch + SELECT_RECORD as u64;
    let p = MtpSelectPush {
        src: logits,
        dst: if groups == 1 { scratch } else { parts },
        count: count as u32,
        merge: 0,
        confidence: u32::from(confidence),
        pad: 0,
    };
    dispatch(&p, groups);
    if groups > 1 {
        dispatch(&MtpSelectPush { src: parts, dst: scratch, count: groups, merge: 1, ..p }, 1);
    }
}

/// Preserve the serial f32 decision at the cutoff. The two reduction orders can
/// differ by O(n * epsilon) relative error, even when every exponential agrees.
fn mtp_confident(logits: &[f32], best: usize, threshold: f32, gpu_sum: Option<f32>) -> bool {
    if let Some(sum) = gpu_sum {
        let prob = 1.0 / sum.max(1.0);
        let margin = (logits.len() as f32 + 256.0) * f32::EPSILON * prob;
        if (prob - threshold).abs() > margin {
            return prob >= threshold;
        }
    }
    let max = logits[best];
    let sum: f32 = logits.iter().map(|&v| (v - max).exp()).sum();
    1.0 / sum.max(1.0) >= threshold
}

/// Bytes of an int8 activation region for `t` tokens of `k` values plus its f16 copy (see `Q4Engine::x16_of`).
const fn qregion(t: usize, k: usize) -> usize {
    t * blob(k) + t * k * 2
}

/// qsa.comp push constants
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct QsaPush {
    addr: [u64; 8],
    n: [u32; 8],
    f: [f32; 4],
    guard: u64,
}
/// Byte offsets of the activation buffer, sized for `t` tokens.
struct Layout {
    res: usize,
    xn: usize,
    xnq: usize,
    lo: usize,
    loq: usize,
    /// raw [down | inject] mixer rows [t][hc_rank + hc]
    lodi: usize,
    gate: usize,
    mix: usize,
    mixq: usize,
    out: usize,
    // GDN: [qkv | z] per token (stride conv_dim + v_dim)
    qkvz: usize,
    conv: usize,
    ba: usize,
    gout: usize,
    goutq: usize,
    // MoE + shared expert
    rlog: usize,
    ids: usize,
    wts: usize,
    eact: usize,
    moe: usize,
    sgu: usize,
    sact: usize,
    sactq: usize,
    sh: usize,
    sg: usize,
    // QSA
    qfull: usize,
    kvo: usize,
    iqk: usize,
    q: usize,
    qgate: usize,
    iq: usize,
    scores: usize,
    /// per-token selected QSA blocks [t][sel_stride]: count (0xFFFFFFFF: every visible block), ascending block ids
    sel: usize,
    aout: usize,
    aoutq: usize,
    // PLE (layer-1 n-gram embedding)
    ple_emb: usize,
    ple_embq: usize,
    ple_key: usize,
    ple_val: usize,
    ple_g: usize,
    ple_gated: usize,
    ple_norm: usize,
    // expert-grouped XMX MoE (moe_route.comp worklist), batches > XMX_MIN
    cnt: usize,
    eoff: usize,
    list: usize,
    tiles: usize,
    ind: usize,
    act16: usize,
    mo: usize,
    // Trunk embeddings (alias `out` without MTP), eh_proj inputs and shifted trunk residuals.
    input: usize,
    mtp_x: usize,
    mtp_xq: usize,
    mtp_h: usize,
    total: usize,
    /// row stride of `scores`: QSA blocks in the context
    n_blocks: usize,
    /// row stride (u32) of `sel`: count + top-k blocks, padded to 16 B
    sel_stride: usize,
}

/// Small host-cached readback regions (CPU-read after GPU sync), kept separate from GPU-local `act`.
struct ReadbackLayout {
    /// routed expert ids for streamed layers (resident mode keeps `ids` GPU-local in `act`)
    ids: usize,
    /// optimistic multi-layer decode: first missed layer (0xffffffff = none) and per-layer routed ids
    miss: usize,
    ids_all: usize,
    mtp_sel: usize,
    logits: usize,
    total: usize,
}

impl ReadbackLayout {
    fn new(m: &Q4Model, t: usize, streamed: bool) -> Self {
        let hp = &m.hp;
        let mut off = 0usize;
        let take = |off: &mut usize, b: usize| {
            let o = *off;
            *off += b.next_multiple_of(256);
            o
        };
        let ids = take(&mut off, if streamed { t * hp.n_used * 4 } else { 0 });
        let miss = take(&mut off, if streamed { 4 } else { 0 });
        let ids_all = take(&mut off, if streamed { hp.n_layer * MAX_VERIFY * hp.n_used * 4 } else { 0 });
        let select_bytes = (SELECT_GROUPS + 1) * SELECT_RECORD;
        let mtp_sel = take(&mut off, if m.mtp.is_some() { select_bytes } else { 0 });
        let logits = take(&mut off, MAX_VERIFY * hp.n_vocab * 4);
        Self { ids, miss, ids_all, mtp_sel, logits, total: off }
    }
}

impl Layout {
    fn new(m: &Q4Model, t: usize, n_ctx: usize) -> Self {
        let ple_in = m.hp.ple.as_ref().map_or(32, |p| p.n_heads * p.head_dim);
        let hp = &m.hp;
        let (e, hc) = (hp.n_embd, hp.hc);
        let mut off = 0usize;
        let take = |off: &mut usize, b: usize| {
            let o = *off;
            *off += b.next_multiple_of(256);
            o
        };
        // Persistent across a layer / chunk
        let res = take(&mut off, t * hc * e * 4);
        let xn = take(&mut off, t * hc * e * 4);
        let xnq = take(&mut off, qregion(t, hc * e));
        let lo = take(&mut off, t * hp.hc_rank * 4);
        let loq = take(&mut off, qregion(t, hp.hc_rank));
        let lodi = take(&mut off, t * (hp.hc_rank + hc) * 4);
        let gate = take(&mut off, t * hc * e * 4);
        let mix = take(&mut off, t * e * 4);
        let mixq = take(&mut off, qregion(t, e));
        let out = take(&mut off, t * e * 4);
        let ple_emb = take(&mut off, t * ple_in * 4);
        // MTP reuses verified token embeddings, appending one new anchor.
        let input = if m.mtp.is_some() { take(&mut off, (t + 1) * e * 4) } else { out };
        let mtp_x = take(&mut off, if m.mtp.is_some() { MTP_T * hc * 2 * e * 4 } else { 0 });
        let mtp_xq = take(&mut off, if m.mtp.is_some() { qregion(MTP_T * hc, 2 * e) } else { 0 });
        let mtp_h = take(&mut off, if m.mtp.is_some() { t * hc * e * 4 } else { 0 });

        // Mutually-exclusive scratch union: GDN | QSA | MoE+shared | PLE (never overlap in time)
        let scratch0 = off;
        let mut gdn_off = scratch0;
        let qkvz = take(&mut gdn_off, t * (hp.conv_dim() + hp.v_dim()) * 4);
        let conv = take(&mut gdn_off, t * hp.conv_dim() * 4);
        let ba = take(&mut gdn_off, t * 2 * hp.ssm_v_heads * 4);
        let gout = take(&mut gdn_off, t * hp.v_dim() * 4);
        let goutq = take(&mut gdn_off, qregion(t, hp.v_dim()));

        let mut moe_off = scratch0;
        let rlog = take(&mut moe_off, t * hp.n_expert * 4);
        let ids = take(&mut moe_off, t * hp.n_used * 4);
        let wts = take(&mut moe_off, t * hp.n_used * 4);
        let eact = take(&mut moe_off, t * hp.n_used * blob(hp.n_ff_exp));
        let moe = take(&mut moe_off, t * e * 4);
        let sgu = take(&mut moe_off, t * 2 * hp.n_ff_shexp.max(1) * 4);
        let sact = take(&mut moe_off, t * hp.n_ff_shexp.max(32) * 4);
        let sactq = take(&mut moe_off, qregion(t, hp.n_ff_shexp.max(32)));
        let sh = take(&mut moe_off, t * e * 4);
        let sg = take(&mut moe_off, t * 4);
        let cnt = take(&mut moe_off, hp.n_expert * 4);
        let eoff = take(&mut moe_off, hp.n_expert * 4);
        let list = take(&mut moe_off, t * hp.n_used * 4);
        let tiles = take(&mut moe_off, (t * hp.n_used / 64 + hp.n_expert) * 4);
        let ind = take(&mut moe_off, 6 * 4);
        let act16 = take(&mut moe_off, if t > XMX_MIN { t * hp.n_used * hp.n_ff_exp * 2 } else { 0 });
        let mo = take(&mut moe_off, t * hp.n_used * e * 4);

        let mut qsa_off = scratch0;
        let qfull = take(&mut qsa_off, t * hp.n_head * 2 * hp.head_dim * 4);
        let kvo = take(&mut qsa_off, t * 2 * hp.n_head_kv * hp.head_dim * 4);
        let iqk = take(&mut qsa_off, t * (hp.idx_heads + 1) * hp.idx_dim * 4);
        let q = take(&mut qsa_off, t * hp.n_head * hp.head_dim * 4);
        let qgate = take(&mut qsa_off, t * hp.n_head * hp.head_dim * 4);
        let iq = take(&mut qsa_off, t * hp.idx_heads * hp.idx_dim * 4);
        let scores = take(&mut qsa_off, t * (n_ctx / hp.kpool.max(1)).max(1) * 4);
        let sel_stride = (hp.idx_top_k / hp.kpool.max(1) + 1).next_multiple_of(4);
        let sel = take(&mut qsa_off, t * sel_stride * 4);
        let aout = take(&mut qsa_off, t * hp.n_head * hp.head_dim * 4);
        let aoutq = take(&mut qsa_off, qregion(t, hp.n_head * hp.head_dim));

        let mut ple_off = scratch0;
        let ple_embq = take(&mut ple_off, qregion(t, ple_in));
        let ple_key = take(&mut ple_off, t * hc * e * 4);
        let ple_val = take(&mut ple_off, t * e * 4);
        let ple_g = take(&mut ple_off, t * hc * 4);
        let ple_gated = take(&mut ple_off, t * hc * e * 4);
        let ple_norm = take(&mut ple_off, t * hc * e * 4);

        let total = gdn_off.max(moe_off).max(qsa_off).max(ple_off);
        Layout {
            res, xn, xnq, lo, loq, lodi, gate, mix, mixq, out,
            qkvz, conv, ba, gout, goutq,
            rlog, ids, wts, eact, moe, sgu, sact, sactq, sh, sg,
            qfull, kvo, iqk, q, qgate, iq, scores, sel, aout, aoutq,
            ple_emb, ple_embq, ple_key, ple_val, ple_g, ple_gated, ple_norm,
            cnt, eoff, list, tiles, ind, act16, mo,
            input, mtp_x, mtp_xq, mtp_h,
            total,
            n_blocks: (n_ctx / hp.kpool.max(1)).max(1),
            sel_stride,
        }
    }
}

/// Per-layer recurrent state (GDN conv history + delta-rule state), in one device buffer.
#[derive(Clone, Copy)]
struct GdnState {
    idx: usize,
    conv: u64,
    ssm: u64,
}

/// Per-QSA-layer caches (f16): K and V [ctx][n_head_kv][head_dim], raw indexer keys [ctx][idx_dim], pooled
/// indexer keys [ctx / kpool][idx_dim].
struct QsaCache {
    k: u64,
    v: u64,
    raw: u64,
    pooled: u64,
}

/// Timestamp queries per command buffer (the VkContext query pool size).
const PROF_QUERIES: usize = 4096;

#[derive(Default)]
struct Prof {
    /// kernel of each timestamp written into the current command buffer (timestamp i + 1 ends names[i])
    names: Vec<String>,
    /// kernel -> (GPU ms, dispatches)
    acc: HashMap<String, (f64, u64)>,
    syncs: u64,
    /// label for the next dispatch instead of its pipeline name
    tag: Option<String>,
}

pub struct Q4Engine {
    vk: Arc<VkContext>,
    /// owns the recurrent state that `gdn_state` addresses
    _state: VkBuffer,
    /// byte size of the contiguous conv-history prefix of `_state` (GDN convs + PLE conv)
    conv_state_size: usize,
    gdn_state: Vec<Option<GdnState>>,
    /// PLE conv history, f32 [hc * n_embd][(kernel - 1) * ngram], oldest first
    ple_state: u64,
    /// Last committed trunk residual, at this byte offset in `_state` when MTP is active.
    mtp_hprev: usize,
    mtp_gpu: bool,
    /// the tokens before the current chunk (the PLE n-gram predecessors), at most ngram - 1
    history: Vec<i32>,
    _kv: VkBuffer,
    qsa_cache: Vec<Option<QsaCache>>,
    pub n_ctx: usize,
    saved: Vec<Option<VkBuffer>>,
    /// PLE token history of each checkpoint
    saved_hist: Vec<Vec<i32>>,
    pipes: HashMap<(u32, u32), HashMap<String, Arc<VkPipeline>>>,
    cb: vk::CommandBuffer,
    bound: vk::Pipeline,
    pub max_t: usize,
    act: VkBuffer,
    lay: Layout,
    rb: VkBuffer,
    rb_lay: ReadbackLayout,
    ntok: usize,
    dump: Option<PathBuf>,
    /// dump only names containing one of these (empty: all)
    dump_only: Vec<String>,
    dump_seen: HashMap<String, usize>,
    /// streamed routed experts (None: resident)
    experts: Option<ExpertCache>,
    prof: Option<Prof>,
    /// verification snapshots of the conv-history prefix (`conv_state_size` per verified token but the last)
    snap: Option<VkBuffer>,
    /// per-GDN-layer verify inputs `[qkv | ba]` for exact SSM replay on `commit(k)` (avoids 7x SSM state snapshots)
    gdn_replay: Option<VkBuffer>,
    gdn_replay_qkv_stride: usize,
    gdn_replay_layer_stride: usize,
    nsnap: usize,
    verify_hist: Vec<i32>,
    verify_toks: Vec<i32>,
    /// active miss-guard GPU address during optimistic multi-layer decode (0 = disabled)
    guard: u64,
    /// adaptive layer chunk size for optimistic single-token decode
    opt_k: usize,
    /// command buffers submitted without a fence (freed on the next full sync)
    pending_cbs: Vec<vk::CommandBuffer>,
    /// --stream-standin BUDGET (opt-in LOSSY): substitute cached expert when weight * logit_gap <= budget
    pub stream_standin: f32,
    /// opt-in LOSSY verify-pass unique expert cap per layer (0 = off)
    pub moe_spec_budget: usize,
    /// opt-in LOSSY router weight tail-skip threshold per token (0 = off)
    pub route_tail_skip: f32,
    /// previous layer's routed expert IDs (for online transition prefetcher)
    prev_ids: Vec<u32>,
    /// optional routing trace file (--trace-experts)
    trace: Option<std::io::BufWriter<std::fs::File>>,
    /// TurboQuant 4-bit KV cache for QSA layers (--kv tq4)
    kv_tq4: bool,
    /// cumulative PLE lookup time and GDN rollback copy time (reset with expert stats)
    pub ple_s: f64,
    pub commit_s: f64,
    /// Host scratch can be refilled as soon as the chunk has been copied into `act`.
    emb: Vec<f32>,
    ple_emb: Vec<f32>,
    ple_rows: PleRows,
    ple_io: Option<crate::model::DirectGather>,
    /// DFlash2 target hidden-state taps: [n_taps][max_t][n_embd] f32 (HC-averaged completed layer outputs)
    taps: Option<VkBuffer>,
    tap_layers: Vec<usize>,
    /// Packed IQ1/IQ2/IQ3 lookup tables (33,920 B) passed via `pc.Wg` to matvec/MoE/XMX shaders.
    iq_grids: VkBuffer,
    /// optional draft-vocabulary shortlist over the MTP draft head
    draft_vocab: DraftHead,
}

/// Default expert-cache sizing: total GPU allocation to aim for, and MemAvailable to leave to the system.
const GPU_TARGET: usize = 22 << 30;
const MIN_FREE: usize = 2 << 30;

/// /proc/meminfo MemAvailable + GPUReclaim (Xe KMD reclaimable TTM pool) in bytes
pub fn mem_available() -> Option<usize> {
    let s = std::fs::read_to_string("/proc/meminfo").ok()?;
    let mut avail: Option<usize> = None;
    let mut gpu_reclaim: usize = 0;
    for line in s.lines() {
        if line.starts_with("MemAvailable:") {
            avail = line.split_whitespace().nth(1)?.parse().ok();
        } else if line.starts_with("GPUReclaim:") {
            gpu_reclaim = line.split_whitespace().nth(1).and_then(|v| v.parse().ok()).unwrap_or(0);
        }
    }
    Some((avail? + gpu_reclaim) << 10)
}

/// /proc/self/status VmRSS in bytes
pub fn process_rss() -> Option<usize> {
    let s = std::fs::read_to_string("/proc/self/status").ok()?;
    let kib: usize = s.lines().find(|l| l.starts_with("VmRSS:"))?.split_whitespace().nth(1)?.parse().ok()?;
    Some(kib << 10)
}

impl Q4Engine {
    /// `cache_mib` / `mem_cap_bytes` / `direct_io` apply when the model streams its routed experts;
    /// explicit `cache_mib` overrides `mem_cap_bytes`, which otherwise caps GPU + RSS <= `mem_cap_bytes`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(m: &Q4Model, vk: Arc<VkContext>, max_t: usize, n_ctx: usize, cache_mib: Option<usize>, mem_cap_bytes: Option<usize>, direct_io: bool, kv_tq4: bool) -> Self {
        Self::with_checkpoints(m, vk, max_t, n_ctx, cache_mib, mem_cap_bytes, direct_io, kv_tq4, 0)
    }

    /// Leave room for lazy prompt checkpoints when sizing the streamed expert cache.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn with_checkpoints(
        m: &Q4Model, vk: Arc<VkContext>, max_t: usize, n_ctx: usize, cache_mib: Option<usize>,
        mem_cap_bytes: Option<usize>, direct_io: bool, kv_tq4: bool, slots: usize,
    ) -> Self {
        let hp = &m.hp;
        if hp.kpool == 0 || !hp.idx_top_k.is_multiple_of(hp.kpool) || hp.head_dim != 256 || hp.idx_dim > 256 {
            die!("qwen4exp: QSA kernels need kpool > 0 dividing top_k, head_dim 256, indexer dim <= 256");
        }
        let n_ctx = n_ctx.next_multiple_of(hp.kpool);
        let has_streamed = !m.expert_src.is_empty();
        let lay = Layout::new(m, max_t, n_ctx);
        let act = vk.alloc(lay.total, "qwen4 act", false);
        let rb_lay = ReadbackLayout::new(m, max_t, has_streamed);
        let rb = vk.alloc(rb_lay.total.max(256), "qwen4 readback", true);
        // f16: head_dim * 2 = 512 B per (pos, kv_head); tq4: 34 u32 = 136 B (3.76x smaller)
        let kv_row_bytes = if kv_tq4 { 34 * 4 } else { hp.head_dim * 2 };
        let kvb = (n_ctx * hp.n_head_kv * kv_row_bytes).next_multiple_of(256);
        let rawb = (n_ctx * hp.idx_dim * 2).next_multiple_of(256);
        let poolb = (n_ctx / hp.kpool * hp.idx_dim * 2).next_multiple_of(256);
        let per = 2 * kvb + rawb + poolb;
        // trunk QSA layers and the MTP layer (m.layers[n_layer]) each get their caches
        let n_qsa = m.layers.iter().filter(|l| l.qsa.is_some()).count();
        let kv = vk.alloc((n_qsa * per).max(256), "qwen4 kv", false);
        let mut koff = kv.addr;
        let qsa_cache = m
            .layers
            .iter()
            .map(|l| {
                l.qsa.is_some().then(|| {
                    let c = QsaCache { k: koff, v: koff + kvb as u64, raw: koff + 2 * kvb as u64, pooled: koff + (2 * kvb + rawb) as u64 };
                    koff += per as u64;
                    c
                })
            })
            .collect();
        let conv_b = (hp.conv_dim() * (hp.ssm_conv - 1) * 4).next_multiple_of(256);
        let ssm_b = (hp.ssm_v_heads * hp.ssm_state * hp.ssm_state * 4).next_multiple_of(256);
        let n_gdn = hp.is_recurrent.iter().filter(|&&r| r).count();
        // PLE conv history: (kernel - 1) * ngram inputs per residual channel
        let ple_hist = hp.ple.as_ref().map_or(0, |p| (p.conv_kernel - 1) * p.ngram);
        if ple_hist > 32 || hp.ple.as_ref().is_some_and(|p| p.conv_kernel > 8) {
            die!("qwen4exp: PLE conv kernel/history too long for q4x_ple_conv");
        }
        let ple_b = (hp.hc * hp.n_embd * ple_hist * 4).next_multiple_of(256);
        let conv_state_size = n_gdn * conv_b + ple_b;
        let mtp_hprev = conv_state_size + n_gdn * ssm_b;
        let mtp_bytes = if m.mtp.is_some() { hp.hc * hp.n_embd * 4 } else { 0 };
        let state = vk.alloc((mtp_hprev + mtp_bytes).max(256), "qwen4 state", false);
        let ple_state = state.addr + (n_gdn * conv_b) as u64;
        let mut gdn_idx = 0usize;
        let gdn_state = (0..hp.n_layer)
            .map(|il| {
                hp.is_recurrent[il].then(|| {
                    let idx = gdn_idx;
                    gdn_idx += 1;
                    GdnState {
                        idx,
                        conv: state.addr + (idx * conv_b) as u64,
                        ssm: state.addr + (conv_state_size + idx * ssm_b) as u64,
                    }
                })
            })
            .collect();
        let gdn_replay_qkv_stride = (MAX_VERIFY * hp.conv_dim() * 4).next_multiple_of(256);
        let gdn_replay_ba_stride = (MAX_VERIFY * 2 * hp.ssm_v_heads * 4).next_multiple_of(256);
        let gdn_replay_layer_stride = gdn_replay_qkv_stride + gdn_replay_ba_stride;
        // SAFETY: fresh host-visible buffer; recurrent state starts at zero
        unsafe { std::ptr::write_bytes(state.host, 0, state.size) };
        let iq_grids = {
            let data = crate::iq_grids::pack_iq_grids();
            let b = vk.alloc(data.len(), "qwen4 iq_grids", false);
            // SAFETY: fresh host-visible buffer sized to data.len()
            unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), b.host, data.len()) };
            b
        };
        let cb = vk.begin(true);
        let experts = (!m.expert_src.is_empty()).then(|| {
            let mib = cache_mib.unwrap_or_else(|| {
                let gpu_reserve = slots.saturating_mul(state.size);
                let reserve = slots.saturating_mul(state.size + (hp.n_vocab + n_ctx) * 4);
                let left = if let Some(cap) = mem_cap_bytes {
                    let used = vk.allocated() + process_rss().unwrap_or(0);
                    cap.saturating_sub(used).saturating_sub(reserve)
                } else {
                    GPU_TARGET.saturating_sub(vk.allocated()).saturating_sub(gpu_reserve)
                };
                let free = mem_available().map_or(usize::MAX, |a| a.saturating_sub(MIN_FREE).saturating_sub(reserve));
                left.min(free) >> 20
            });
            ExpertCache::new(m, &vk, mib, direct_io, mem_cap_bytes)
        });
        if let Some(c) = experts.as_ref() {
            eprintln!(
                "qwen4exp: expert cache {} slots x {:.2} MiB = {:.2} GiB ({:.1}% of all experts)",
                c.n_slots(),
                c.slot_bytes() as f64 / 1048576.0,
                (c.n_slots() * c.slot_bytes()) as f64 / (1u64 << 30) as f64,
                100.0 * c.n_slots() as f64 / (hp.n_expert * hp.n_layer) as f64
            );
        }
        Self {
            vk,
            _state: state,
            conv_state_size,
            gdn_state,
            ple_state,
            mtp_hprev,
            mtp_gpu: m.mtp.is_some() && std::env::var("QWEN_MTP_GPU").as_deref() != Ok("0"),
            history: Vec::new(),
            _kv: kv,
            qsa_cache,
            n_ctx,
            saved: Vec::new(),
            saved_hist: Vec::new(),
            pipes: HashMap::new(),
            cb,
            bound: vk::Pipeline::null(),
            max_t,
            act,
            lay,
            rb,
            rb_lay,
            ntok: 0,
            dump: None,
            dump_only: Vec::new(),
            dump_seen: HashMap::new(),
            experts,
            prof: None,
            snap: None,
            gdn_replay: None,
            gdn_replay_qkv_stride,
            gdn_replay_layer_stride,
            nsnap: 0,
            verify_hist: Vec::new(),
            verify_toks: Vec::new(),
            guard: 0,
            opt_k: 8,
            pending_cbs: Vec::new(),
            stream_standin: 0.0,
            moe_spec_budget: 0,
            route_tail_skip: 0.0,
            prev_ids: Vec::new(),
            trace: None,
            kv_tq4,
            ple_s: 0.0,
            commit_s: 0.0,
            emb: Vec::new(),
            ple_emb: Vec::new(),
            ple_rows: PleRows::default(),
            ple_io: m.ple_table.as_ref().and_then(|(fi, t)| {
                let rb = crate::gguf::row_bytes(t.ty, m.hp.ple.as_ref()?.head_dim as i64);
                crate::model::DirectGather::new(&m.files[*fi].path, direct_io, rb)
            }),
            taps: None,
            tap_layers: Vec::new(),
            iq_grids,
            draft_vocab: DraftHead::new(m.draft_head.unwrap_or(m.output), hp.n_vocab),
        }
    }

    /// Device address of the packed IQ1/IQ2/IQ3 lookup table buffer (`pc.Wg`).
    pub fn iq_grids_addr(&self) -> u64 {
        self.iq_grids.addr
    }

    /// Allocate GPU buffer to capture HC-averaged completed layer outputs for DFlash2.
    pub fn enable_taps(&mut self, n_embd: usize, layers: &[usize]) {
        let bytes = layers.len() * self.max_t * n_embd * 4;
        self.taps = Some(self.vk.alloc(bytes, "qwen4 dflash taps", false));
        self.tap_layers = layers.to_vec();
    }

    pub fn taps_addr(&self) -> u64 {
        self.taps.as_ref().expect("qwen4: taps not enabled").addr
    }

    pub fn tap_stride(&self, n_embd: usize) -> u32 {
        (self.max_t * n_embd) as u32
    }

    /// Enable routing trace logging (`il: e0 e1 ...` per layer per forward step) to `path`.
    pub fn set_trace(&mut self, path: &str) {
        let f = std::fs::File::create(path).unwrap_or_else(|e| die!("--trace-experts {path}: {e}"));
        self.trace = Some(std::io::BufWriter::new(f));
    }

    /// ", experts: hit% (hits/total), uniq/L, prefetch useful/issued, MiB read, stream/ple/commit time"
    pub fn expert_report(&self) -> String {
        let Some(c) = self.experts.as_ref() else { return String::new() };
        let s = c.stats;
        let tot = (s.hits + s.misses).max(1);
        let uniq_l = if s.layers > 0 { format!(", {:.1} uniq/L", tot as f64 / s.layers as f64) } else { String::new() };
        let ple = if self.ple_s > 0.001 { format!(", ple {:.2} s", self.ple_s) } else { String::new() };
        let com = if self.commit_s > 0.001 { format!(", gdn_rb {:.2} s", self.commit_s) } else { String::new() };
        format!(
            ", experts {:.1}% hit ({}/{}){uniq_l}, prefetch {}/{} used, {:.0} MiB read, stream wait {:.2} s{ple}{com}{}{}",
            100.0 * s.hits as f64 / tot as f64,
            s.hits,
            tot,
            s.prefetch_hits,
            s.prefetch_issued,
            s.bytes_io as f64 / 1048576.0,
            s.stream_s,
            {
                let mut lossy = String::new();
                if s.standins > 0 {
                    lossy.push_str(&format!(", sub {} [LOSSY]", s.standins));
                }
                if s.skipped > 0 {
                    lossy.push_str(&format!(", skip {} [LOSSY]", s.skipped));
                }
                lossy
            },
            if s.released > 0 { format!(", {} cache segments released", s.released) } else { String::new() }
        )
    }

    pub fn reset_expert_stats(&mut self) {
        if let Some(c) = self.experts.as_mut() {
            c.stats = Default::default();
        }
        self.ple_s = 0.0;
        self.commit_s = 0.0;
    }

    /// `only`: comma-separated name substrings to dump (empty: everything)
    pub fn set_dump(&mut self, dir: &str, only: &str) {
        std::fs::create_dir_all(dir).unwrap_or_else(|e| die!("--dump {dir}: {e}"));
        let _ = std::fs::remove_file(Path::new(dir).join("index.txt"));
        self.dump = Some(PathBuf::from(dir));
        self.dump_only = only.split(',').filter(|s| !s.is_empty()).map(str::to_string).collect();
    }

    fn at(&self, off: usize) -> u64 {
        self.act.addr + off as u64
    }

    pub fn pipe(&mut self, name: &str, wg: u32, subgroup: u32) -> Arc<VkPipeline> {
        let pipes = self.pipes.entry((wg, subgroup)).or_default();
        if let Some(p) = pipes.get(name) {
            return Arc::clone(p);
        }
        let code = find_shader(name).unwrap_or_else(|| die!("shader {name} not built"));
        let spec = if wg > 0 { std::slice::from_ref(&wg) } else { &[] };
        let p = Arc::new(self.vk.pipeline(name, code, 192, spec, subgroup));
        pipes.insert(name.to_owned(), Arc::clone(&p));
        p
    }

    fn dispatch<T: Copy>(&mut self, name: &str, wg: u32, sg: u32, p: &T, g: [u32; 3]) {
        let pipe = self.pipe(name, wg, sg);
        let mut buf = [0u8; 192];
        let src = as_bytes(p);
        buf[..src.len()].copy_from_slice(src);
        self.vk.dispatch_bytes_cached(self.cb, &mut self.bound, &pipe, &buf, g[0], g[1], g[2]);
        self.vk.barrier(self.cb);
        if let Some(pr) = self.prof.as_mut()
            && pr.names.len() + 2 < PROF_QUERIES
        {
            pr.names.push(pr.tag.take().unwrap_or_else(|| name.to_string()));
            self.vk.timestamp(self.cb, pr.names.len() as u32, 0);
        }
    }

    pub fn is_streaming(&self) -> bool {
        self.experts.is_some()
    }

    fn dispatch_nobar<T: Copy>(&mut self, name: &str, wg: u32, sg: u32, p: &T, g: [u32; 3]) {
        let pipe = self.pipe(name, wg, sg);
        let mut buf = [0u8; 192];
        let src = as_bytes(p);
        buf[..src.len()].copy_from_slice(src);
        self.vk.dispatch_bytes_cached(self.cb, &mut self.bound, &pipe, &buf, g[0], g[1], g[2]);
    }

    /// start profiling (GPU timestamps after every dispatch); `profile_report` prints the totals per kernel
    pub fn enable_profile(&mut self) {
        self.sync();
        self.prof = Some(Prof::default());
        self.vk.timestamp(self.cb, 0, PROF_QUERIES as u32);
    }

    /// per-kernel GPU ms since `enable_profile`, largest first
    pub fn profile_report(&mut self) -> String {
        self.sync();
        let Some(pr) = self.prof.as_mut() else { return String::new() };
        let mut v: Vec<(&String, &(f64, u64))> = pr.acc.iter().collect();
        v.sort_by(|a, b| b.1.0.total_cmp(&a.1.0));
        let gpu: f64 = v.iter().map(|x| x.1.0).sum();
        let mut s = format!("GPU {gpu:.1} ms in {} syncs\n", pr.syncs);
        for (n, (ms, c)) in v.iter().take(24) {
            s += &format!("  {ms:9.2} ms {:5.1}%  {c:7}x  {n}\n", 100.0 * ms / gpu.max(1e-9));
        }
        s
    }

    fn op(&mut self, op: &str, abcd: [u64; 4], n: [u32; 4], f: [f32; 2], g: [u32; 3]) {
        let p = OpPush { a: abcd[0], b: abcd[1], c: abcd[2], d: abcd[3], n, f, guard: self.guard, ..Default::default() };
        self.dispatch(&format!("q4x_{op}"), 0, 16, &p, g);
    }

    /// recurrent-state op (convolution histories) that also snapshots its state per verified token
    fn op_state(&mut self, op: &str, abcd: [u64; 4], n: [u32; 4], g: [u32; 3]) {
        let (snap, snap_stride, nsnap) = self.snap_of(abcd[3]);
        let p = OpPush { a: abcd[0], b: abcd[1], c: abcd[2], d: abcd[3], n, f: [0.0; 2], snap, snap_stride, nsnap, guard: self.guard, ..Default::default() };
        self.dispatch(&format!("q4x_{op}"), 0, 16, &p, g);
    }

    /// (snapshot address of the live state at `state`, bytes between token snapshots, snapshot count); all zero
    /// outside verification. Snapshot t is a full copy of the state buffer after token t.
    fn snap_of(&self, state: u64) -> (u64, u32, u32) {
        match self.snap.as_ref() {
            Some(b) if self.nsnap > 0 => (b.addr + (state - self._state.addr), self.conv_state_size as u32, self.nsnap as u32),
            _ => (0, 0, 0),
        }
    }

    /// Submit everything recorded so far without waiting; must be paired with `wait_cb()`.
    fn submit_cb(&mut self) {
        self.vk.end(self.cb);
        self.vk.submit(self.cb);
    }

    /// Wait for the command buffer submitted by `submit_cb()` and start a fresh one.
    fn wait_cb(&mut self) {
        self.vk.wait();
        self.vk.free_cmd(self.cb);
        self.free_pending();
        self.cb = self.vk.begin(true);
        self.bound = vk::Pipeline::null();
        if let Some(pr) = self.prof.as_mut() {
            if !pr.names.is_empty() {
                let ts = self.vk.read_timestamps(pr.names.len() as u32 + 1);
                for (i, n) in pr.names.drain(..).enumerate() {
                    let e = pr.acc.entry(n).or_insert((0.0, 0));
                    e.0 += ts[i + 1] - ts[i];
                    e.1 += 1;
                }
                pr.syncs += 1;
            }
            self.vk.timestamp(self.cb, 0, PROF_QUERIES as u32);
        }
    }

    fn free_pending(&mut self) {
        for cb in self.pending_cbs.drain(..) {
            self.vk.free_cmd(cb);
        }
    }

    /// A final commit may have no subsequent fenced submission to retire it.
    pub(super) fn drain_commits(&mut self) {
        if !self.pending_cbs.is_empty() {
            // SAFETY: this engine has exclusive use of the live compute queue.
            crate::vk::vk_check(unsafe { self.vk.device().queue_wait_idle(self.vk.queue) }, "vkQueueWaitIdle");
            self.free_pending();
        }
    }

    /// submit everything recorded so far and wait (start of a fresh command buffer)
    fn sync(&mut self) {
        self.submit_cb();
        self.wait_cb();
    }

    fn rb_at(&self, off: usize) -> u64 {
        self.rb.addr + off as u64
    }

    fn ids_addr(&self) -> u64 {
        if self.experts.is_some() { self.rb_at(self.rb_lay.ids) } else { self.at(self.lay.ids) }
    }

    /// The target and draft heads share this mapped region. Borrow only
    /// after sync; recording the next pass requires an exclusive borrow.
    fn logits(&self, count: usize) -> &[f32] {
        let off = self.rb_lay.logits;
        assert!(count <= (self.rb.size - off) / 4);
        // SAFETY: ReadbackLayout aligns the mapped logits to 256 bytes. Both heads
        // finish writing before sync returns. MTP ingestion never runs a head.
        unsafe { std::slice::from_raw_parts(self.rb.host.add(off).cast::<f32>(), count) }
    }

    fn read(&mut self, off: usize, n: usize) -> Vec<f32> {
        let mut v = vec![0f32; n];
        // SAFETY: act is host-visible and idle after sync (used by debug --dump)
        unsafe { std::ptr::copy_nonoverlapping(self.act.host.add(off) as *const f32, v.as_mut_ptr(), n) };
        v
    }

    fn write(&self, off: usize, v: &[f32]) {
        // SAFETY: act is host-visible; the GPU is idle between submits
        unsafe { std::ptr::copy_nonoverlapping(v.as_ptr(), self.act.host.add(off) as *mut f32, v.len()) };
    }

    fn read_rb(&mut self, off: usize, n: usize) -> Vec<f32> {
        let mut v = vec![0f32; n];
        // SAFETY: rb is host-visible (cached, host_read) and idle after sync
        unsafe { std::ptr::copy_nonoverlapping(self.rb.host.add(off) as *const f32, v.as_mut_ptr(), n) };
        v
    }

    fn write_rb(&self, off: usize, v: &[f32]) {
        // SAFETY: rb is host-visible; the GPU is idle between submits
        unsafe { std::ptr::copy_nonoverlapping(v.as_ptr(), self.rb.host.add(off) as *mut f32, v.len()) };
    }

    fn read_rb_u32(&self, off: usize) -> u32 {
        // SAFETY: rb is host-visible (cached, host_read) and idle after sync
        unsafe { *(self.rb.host.add(off) as *const u32) }
    }

    fn write_rb_u32(&mut self, off: usize, v: u32) {
        // SAFETY: rb is host-visible; the GPU is idle between submits
        unsafe { *(self.rb.host.add(off) as *mut u32) = v };
    }

    /// write `n` floats per token at `off` to the dump dir as `name` (a repeated name gets ~1, ~2, ...)
    fn dump(&mut self, name: &str, off: usize, per_tok: usize) {
        self.dump_buf(false, name, off, per_tok);
    }

    fn dump_rb(&mut self, name: &str, off: usize, per_tok: usize) {
        self.dump_buf(true, name, off, per_tok);
    }

    fn dump_buf(&mut self, from_rb: bool, name: &str, off: usize, per_tok: usize) {
        let Some(dir) = self.dump.clone() else { return };
        if !self.dump_only.is_empty() && !self.dump_only.iter().any(|f| name.contains(f.as_str())) {
            return;
        }
        self.sync();
        let k = self.dump_seen.entry(name.to_string()).or_insert(0);
        let full = if *k == 0 { name.to_string() } else { format!("{name}~{k}") };
        *k += 1;
        let v = if from_rb { self.read_rb(off, per_tok * self.ntok) } else { self.read(off, per_tok * self.ntok) };
        let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        std::fs::write(dir.join(format!("{full}.f32")), bytes).unwrap_or_else(|e| die!("dump {full}: {e}"));
        let line = format!("{full} {per_tok} {} 1 1\n", self.ntok);
        use std::io::Write;
        let mut f = std::fs::OpenOptions::new().create(true).append(true).open(dir.join("index.txt")).unwrap();
        f.write_all(line.as_bytes()).unwrap();
    }

    /// f16 copy of the int8 activation region `q` of `k` values per token (filled by `quant` for XMX batches)
    fn x16_of(&self, q: u64, k: usize) -> u64 {
        q + (self.max_t * blob(k)) as u64
    }

    /// XMX batches: dense matrices of these shapes run on `mm_dense_*` (BK 64, 128 for Q6_K)
    fn use_xmx(&self, w: &GpuMat) -> bool {
        self.ntok > XMX_MIN && w.k.is_multiple_of(if w.ty == crate::gguf::T_Q6_K { 128 } else { 64 })
    }

    /// Y[t][0..w.m] = W . blob[t] for the current tokens (ystride floats per token); `xq` is a region base
    fn mv(&mut self, w: &GpuMat, xq: u64, k: usize, y: u64, ystride: usize) {
        self.mv_bar(w, xq, k, y, ystride, true);
    }

    fn mv_bar(&mut self, w: &GpuMat, xq: u64, k: usize, y: u64, ystride: usize, bar: bool) {
        let ntok = self.ntok;
        if self.use_xmx(w) {
            let p = XmxPush {
                wq: w.q,
                ws: w.s,
                wh: w.h,
                wg: self.iq_grids.addr,
                x: self.x16_of(xq, k),
                y,
                k: w.k,
                m: w.m,
                blk_row: w.blk_row,
                ntok: ntok as u32,
                xstride: k as u32,
                ystride: ystride as u32,
                ..Default::default()
            };
            let name = format!("mm_dense_{}", tname(w.ty));
            if let Some(pr) = self.prof.as_mut() {
                pr.tag = Some(format!("{name} K{} M{}", w.k, w.m));
            }
            if bar || self.prof.is_some() {
                self.dispatch(&name, 256, 8, &p, [(ntok as u32).div_ceil(128), w.m.div_ceil(64), 1]);
            } else {
                self.dispatch_nobar(&name, 256, 8, &p, [(ntok as u32).div_ceil(128), w.m.div_ceil(64), 1]);
            }
            return;
        }
        let mut p = MvPush {
            wq: w.q,
            ws: w.s,
            wh: w.h,
            wg: self.iq_grids.addr,
            x0: xq,
            x1: xq,
            x2: xq,
            y,
            e: [0, 0, 0, self.guard],
            k: w.k,
            m: w.m,
            xstride: blob(k) as u32,
            ystride: ystride as u32,
            blk_row: w.blk_row,
            ntok: ntok as u32,
            ..Default::default()
        };
        if w.k as usize != k {
            die!("mv: weight K {} != activation K {k}", w.k);
        }
        p.b1 = p.m;
        p.b2 = p.m;
        let r = if ntok == 1 && !(w.ty == crate::gguf::T_BF16 && p.m <= 512) { 2 } else { 1 };
        let mut lpr = lpr_for(w.ty, w.k);
        let mut wg = MV_WG;
        if p.m <= 512 && (w.k / unit_of(w.ty)).is_multiple_of(16) {
            lpr = 16;
            while wg > lpr && p.m.div_ceil((wg / lpr) * r) < 64 {
                wg /= 2;
            }
        }
        let rows = (wg / lpr) * r;
        let nt = if ntok == 1 { 1 } else if ntok <= 4 { 4 } else if ntok <= 5 { 5 } else { 8 };
        let name = mvq_name(w.ty, nt, 0, lpr, r);
        if let Some(pr) = self.prof.as_mut() {
            pr.tag = Some(format!("{name} K{} M{}", w.k, w.m));
        }
        let g = p.m.div_ceil(rows);
        if bar || self.prof.is_some() {
            self.dispatch(&name, wg, 16, &p, [g, 1, 1]);
        } else {
            self.dispatch_nobar(&name, wg, 16, &p, [g, 1, 1]);
        }
    }

    /// [a | b] rows of a `Stacked` weight into Y[t][0..a.m + b.m]
    fn mv_stacked(&mut self, w: &Stacked, xq: u64, k: usize, y: u64, ystride: usize) {
        self.mv_stacked_bar(w, xq, k, y, ystride, true);
    }

    fn mv_stacked_bar(&mut self, w: &Stacked, xq: u64, k: usize, y: u64, ystride: usize, bar: bool) {
        if w.b.m != 0 {
            self.mv_bar(&w.a, xq, k, y, ystride, false);
            self.mv_bar(&w.b, xq, k, y + w.a.m as u64 * 4, ystride, bar);
        } else {
            self.mv_bar(&w.a, xq, k, y, ystride, bar);
        }
    }

    /// blob[t] = int8(X[t][0..k]) for the current tokens; XMX batches also get the f16 copy at `x16_of(q, k)`
    fn quant(&mut self, x: u64, xstride: usize, k: usize, q: u64) {
        self.quant_inner(x, xstride, k, q, false);
    }

    fn quant_for(&mut self, x: u64, xstride: usize, k: usize, q: u64, w: &GpuMat) {
        self.quant_inner(x, xstride, k, q, self.use_xmx(w));
    }

    fn quant_inner(&mut self, x: u64, xstride: usize, k: usize, q: u64, xmx_only: bool) {
        if !k.is_multiple_of(32) {
            die!("quant: K={k} is not a multiple of 32");
        }
        if !xmx_only {
            let n = [k as u32, xstride as u32, blob(k) as u32, 0];
            self.op("quant", [x, q, 0, 0], n, [0.0; 2], [k.div_ceil(256) as u32, self.ntok as u32, 1]);
        }
        if self.ntok > XMX_MIN {
            if xstride != k {
                die!("quant: XMX batches need contiguous rows (K={k}, stride {xstride})");
            }
            let n = (self.ntok * k) as u32;
            let p = ToF16Push { x, y: self.x16_of(q, k), n8: n / 8, pad: 0 };
            self.dispatch("to_f16", 256, 16, &p, [(n / 8).div_ceil(256), 1, 1]);
        }
    }

    /// grouped RMSNorm (groups of `d` within rows of `xstride`), weight index modulo `wmod`
    #[allow(clippy::too_many_arguments)]
    fn rms(&mut self, x: u64, xstride: usize, w: u64, wmod: usize, y: u64, ystride: usize, d: usize, groups: usize, eps: f32) {
        let n = [d as u32, xstride as u32, ystride as u32, wmod as u32];
        self.op("rms", [x, w, y, 0], n, [eps, 0.0], [groups as u32, self.ntok as u32, 1]);
    }

    /// hyper-connection mixer over `res`: writes the mixed stream to `mix` (+ blob); the raw inject stays in `lodi`
    fn hc_mix(&mut self, m: &Q4Model, mx: &HcMix, il: i32) {
        let hp = &m.hp;
        let (e, hc) = (hp.n_embd, hp.hc);
        let he = hc * e;
        let (res, xn, xnq) = (self.at(self.lay.res), self.at(self.lay.xn), self.at(self.lay.xnq));
        let tag = |s: &str| if il >= 0 { format!("{s}-{il}") } else { s.to_string() };
        let fuse = self.ntok <= XMX_MIN && self.dump.is_none();
        if fuse {
            let n = [e as u32, he as u32, he as u32, he as u32];
            self.op("rms", [res, mx.norm, xn, xnq], n, [hp.eps, 0.0], [hc as u32, self.ntok as u32, 1]);
        } else {
            self.rms(res, he, mx.norm, he, xn, he, e, hc, hp.eps);
            self.dump(&tag("hc_norm"), self.lay.xn, he);
            self.quant(xn, he, he, xnq);
        }
        self.hc_mix_tail(m, mx, il);
    }

    /// Fused `hc_combine` + next `hc_mix` (single pass over `res` for `ntok <= XMX_MIN`).
    fn hc_combine_mix(&mut self, m: &Q4Model, mx: &HcMix, il_comb: i32, il_mix: i32) {
        if self.ntok <= XMX_MIN && self.dump.is_none() {
            let hp = &m.hp;
            let (e, hc, lr) = (hp.n_embd, hp.hc, hp.hc_rank);
            let ld = lr + hc;
            let p = OpPush {
                a: self.at(self.lay.res),
                b: self.at(self.lay.out),
                c: self.at(self.lay.lodi + lr * 4),
                d: mx.norm,
                n: [e as u32, hc as u32, ld as u32, 0],
                f: [hp.eps, 1.0 / hc as f32],
                guard: self.guard,
                e: self.at(self.lay.xn),
                f2: self.at(self.lay.xnq),
                ..Default::default()
            };
            self.dispatch("q4x_hc_post_rms", 0, 16, &p, [hc as u32, self.ntok as u32, 1]);
            self.hc_mix_tail(m, mx, il_mix);
        } else {
            self.hc_combine(m, il_comb);
            self.hc_mix(m, mx, il_mix);
        }
    }

    fn hc_mix_tail(&mut self, m: &Q4Model, mx: &HcMix, il: i32) {
        let hp = &m.hp;
        let (e, hc, lr) = (hp.n_embd, hp.hc, hp.hc_rank);
        let (he, ld) = (hc * e, lr + hc);
        let (xn, xnq, lo, loq, lodi, gate, mix, mixq) = (
            self.at(self.lay.xn),
            self.at(self.lay.xnq),
            self.at(self.lay.lo),
            self.at(self.lay.loq),
            self.at(self.lay.lodi),
            self.at(self.lay.gate),
            self.at(self.lay.mix),
            self.at(self.lay.mixq),
        );
        let tag = |s: &str| if il >= 0 { format!("{s}-{il}") } else { s.to_string() };
        let fuse = self.ntok <= XMX_MIN && self.dump.is_none();
        self.mv_stacked(&mx.down, xnq, he, lodi, ld);
        let g = [lr.div_ceil(256) as u32, self.ntok as u32, 1];
        if fuse {
            self.op("silu", [lodi, 0, 0, loq], [lr as u32, ld as u32, lr as u32, 0], [1.0 / hc as f32, 0.0], g);
        } else {
            self.op("silu", [lodi, 0, lo, 0], [lr as u32, ld as u32, lr as u32, 0], [1.0 / hc as f32, 0.0], g);
            self.quant(lo, lr, lr, loq);
        }
        self.mv(&mx.up, loq, lr, gate, he);
        self.dump(&tag("hc_gate"), self.lay.gate, he);
        let g = [e.div_ceil(256) as u32, self.ntok as u32, 1];
        if fuse {
            self.op("hc_pre", [xn, gate, mix, mixq], [e as u32, hc as u32, 0, 0], [0.0; 2], g);
        } else {
            self.op("hc_pre", [xn, gate, mix, 0], [e as u32, hc as u32, 0, 0], [0.0; 2], g);
            self.dump(&tag("hc_mixed"), self.lay.mix, e);
            self.quant(mix, e, e, mixq);
        }
        if mx.inject && self.dump.is_some() {
            // llama.cpp dumps the inject already scaled by 1/hc
            self.sync();
            let rows = self.read(self.lay.lodi, ld * self.ntok);
            let v: Vec<f32> = rows.chunks(ld).flat_map(|r| r[lr..].iter().map(|x| x / hc as f32)).collect();
            let tmp = self.lay.lo;
            let saved = self.read(tmp, hc * self.ntok);
            self.write(tmp, &v);
            self.dump(&tag("hc_inject"), tmp, hc);
            self.write(tmp, &saved);
        }
    }

    /// res[t][s] += out[t] * 2 sigmoid(inject[t][s] / hc)
    fn hc_combine(&mut self, m: &Q4Model, il: i32) {
        let hp = &m.hp;
        let (e, hc) = (hp.n_embd, hp.hc);
        let (lr, ld) = (hp.hc_rank, hp.hc_rank + hc);
        let (res, out, inj) = (self.at(self.lay.res), self.at(self.lay.out), self.at(self.lay.lodi + lr * 4));
        let g = [e.div_ceil(256) as u32, hc as u32, self.ntok as u32];
        self.op("hc_post", [res, out, inj, 0], [e as u32, hc as u32, ld as u32, 0], [1.0 / hc as f32, 0.0], g);
        self.dump(&format!("hc_combine-{il}"), self.lay.res, hc * e);
    }

    /// Gated DeltaNet token mixer on `mix` -> `out`
    fn gdn(&mut self, m: &Q4Model, il: usize) {
        let hp = &m.hp;
        let g = m.layers[il].gdn.unwrap();
        let (e, c, vd, sd) = (hp.n_embd, hp.conv_dim(), hp.v_dim(), hp.ssm_state);
        let (hk, hv) = (hp.ssm_k_heads, hp.ssm_v_heads);
        let st = self.gdn_state[il].unwrap();
        let (mixq, qkvz, gout, goutq, out) = (
            self.at(self.lay.mixq),
            self.at(self.lay.qkvz),
            self.at(self.lay.gout),
            self.at(self.lay.goutq),
            self.at(self.lay.out),
        );
        let (conv, ba, rec_mode) = if self.nsnap > 0 {
            let base = self.gdn_replay.as_ref().unwrap().addr + (st.idx * self.gdn_replay_layer_stride) as u64;
            (base, base + self.gdn_replay_qkv_stride as u64, 1u32)
        } else {
            (self.at(self.lay.conv), self.at(self.lay.ba), 0u32)
        };
        let z = qkvz + (c * 4) as u64;
        let n = self.ntok as u32;
        let cv = c + vd;
        self.mv_stacked_bar(&g.qkvz, mixq, e, qkvz, cv, false);
        self.mv_stacked(&g.ba, mixq, e, ba, 2 * hv);
        if self.nsnap == 0 {
            self.dump(&format!("q4_beta_alpha-{il}"), self.lay.ba, 2 * hv);
        }
        let qk_dim = 2 * hk * sd;
        let fuse_conv_norm = self.ntok <= XMX_MIN
            && self.dump.is_none()
            && qk_dim > 0
            && qk_dim.is_multiple_of(256)
            && qk_dim <= c
            && (16..=256).contains(&sd)
            && sd.is_power_of_two();
        if fuse_conv_norm {
            let (snap, snap_stride, nsnap) = self.snap_of(st.conv);
            let p = OpPush {
                a: qkvz,
                b: g.conv,
                c: conv,
                d: st.conv,
                n: [c as u32, hp.ssm_conv as u32, n, cv as u32],
                f: [hp.eps / sd as f32, 1.0 / (sd as f32).sqrt()],
                snap,
                snap_stride,
                nsnap,
                guard: self.guard,
                e: qk_dim as u64,
                f2: sd as u64,
            };
            self.dispatch("q4x_gdn_conv", 0, 16, &p, [c.div_ceil(256) as u32, 1, 1]);
        } else {
            self.op_state("gdn_conv", [qkvz, g.conv, conv, st.conv], [c as u32, hp.ssm_conv as u32, n, cv as u32], [c.div_ceil(256) as u32, 1, 1]);
            // L2-normalize the q and k heads in place: x / sqrt(sum x^2 + eps) == rms_norm(x, eps / S) / sqrt(S)
            let n4 = [sd as u32, c as u32, c as u32, 1];
            self.op("rms", [conv, 0, conv, 0], n4, [hp.eps / sd as f32, 1.0 / (sd as f32).sqrt()], [(2 * hk) as u32, n, 1]);
        }
        if self.nsnap == 0 {
            self.dump(&format!("q_conv_predelta-{il}"), self.lay.conv, c);
        }
        let rp = RecPush {
            qkv: conv,
            ba,
            state: st.ssm,
            out: gout,
            dt: g.dt_bias,
            a: g.a,
            ntok: n,
            hk: hk as u32,
            hv: hv as u32,
            stride: c as u32,
            mode: rec_mode,
            pad0: 0,
            guard: self.guard,
        };
        let cols = 512 / (sd / 8);
        self.dispatch(&format!("gdn_recur_s{sd}"), 0, 16, &rp, [hv as u32, sd.div_ceil(cols) as u32, 1]);
        let fuse = self.ntok <= XMX_MIN && self.dump.is_none();
        if fuse {
            self.op("gnorm", [gout, g.norm, goutq, z], [sd as u32, hv as u32, cv as u32, blob(vd) as u32], [hp.eps, 0.0], [hv as u32, n, 1]);
        } else {
            self.op("gnorm", [gout, g.norm, gout, z], [sd as u32, hv as u32, cv as u32, 0], [hp.eps, 0.0], [hv as u32, n, 1]);
            self.dump(&format!("final_output-{il}"), self.lay.gout, vd);
            self.quant(gout, vd, vd, goutq);
        }
        self.mv(&g.out, goutq, vd, out, e);
        self.dump(&format!("linear_attn_out-{il}"), self.lay.out, e);
    }

    /// routed MoE + gated shared expert on `mix` -> `out`
    fn ffn(&mut self, m: &Q4Model, il: usize) {
        let hp = &m.hp;
        let l = m.layers[il];
        let (e, ne, nu) = (hp.n_embd, hp.n_expert, hp.n_used);
        let n = self.ntok as u32;
        let (mix, rlog, ids, wts) = (self.at(self.lay.mix), self.at(self.lay.rlog), self.ids_addr(), self.at(self.lay.wts));
        // decode and verification batches: guess the next layer's experts by running its router on this layer's FFN
        // input; the guesses land in token slots [n, 2n) of the routing buffers (free for such small batches)
        let streamed = self.experts.is_some() && il < m.expert_src.len();
        let nt = self.ntok;
        let spec = streamed && nt <= MAX_VERIFY && 2 * nt <= self.max_t && il + 1 < m.expert_src.len();
        let r_op = if l.router_bf16 { "mv_bf16" } else { "mv_f32" };
        if spec {
            let nl = &m.layers[il + 1];
            if nl.router_bf16 == l.router_bf16 {
                self.op(r_op, [l.router, mix, rlog, nl.router], [e as u32, ne as u32, e as u32, n], [0.0; 2], [ne.div_ceil(4) as u32, n.div_ceil(8), 2]);
            } else {
                let n_op = if nl.router_bf16 { "mv_bf16" } else { "mv_f32" };
                self.op(r_op, [l.router, mix, rlog, 0], [e as u32, ne as u32, e as u32, n], [0.0; 2], [ne.div_ceil(4) as u32, n.div_ceil(8), 1]);
                self.op(n_op, [nl.router, mix, rlog + (n as usize * ne * 4) as u64, 0], [e as u32, ne as u32, e as u32, n], [0.0; 2], [ne.div_ceil(4) as u32, n.div_ceil(8), 1]);
            }
            self.dump(&format!("ffn_moe_logits-{il}"), self.lay.rlog, ne);
            self.op("route", [rlog, ids, wts, 0], [ne as u32, nu as u32, 2 * n, 0], [hp.expert_weights_scale, 0.0], [2 * n, 1, 1]);
            self.dump(&format!("ffn_moe_weights_norm-{il}"), self.lay.wts, nu);
        } else {
            self.op(r_op, [l.router, mix, rlog, 0], [e as u32, ne as u32, e as u32, n], [0.0; 2], [ne.div_ceil(4) as u32, n.div_ceil(8), 1]);
            self.dump(&format!("ffn_moe_logits-{il}"), self.lay.rlog, ne);
            self.op("route", [rlog, ids, wts, 0], [ne as u32, nu as u32, n, 0], [hp.expert_weights_scale, 0.0], [n, 1, 1]);
            self.dump(&format!("ffn_moe_weights_norm-{il}"), self.lay.wts, nu);
        }
        // When profiling/dumping is off and a shared expert is present, submit the shared-expert body in a
        // second command buffer BEFORE waiting on the routing fence so GPU compute overlaps with CPU ensure().
        let overlap_sh = streamed && l.sh_gu.a.m != 0 && self.prof.is_none() && self.dump.is_none();
        let (slot_gu, slot_dn) = match streamed {
            true => {
                if overlap_sh {
                    let cb_route = self.cb;
                    self.vk.end(cb_route);
                    self.vk.submit(cb_route);
                    self.cb = self.vk.begin(true);
                    self.bound = vk::Pipeline::null();
                    self.shared_expert_body(m, il);
                    let cb_sh = self.cb;
                    self.vk.end(cb_sh);
                    self.vk.submit_nofence(cb_sh);
                    self.vk.wait();
                    self.vk.free_cmd(cb_route);
                    self.free_pending();
                    self.pending_cbs.push(cb_sh);
                    self.cb = self.vk.begin(true);
                    self.bound = vk::Pipeline::null();
                    self.vk.barrier(self.cb);
                } else {
                    self.sync();
                }
                let mut raw = self.read_rb(self.rb_lay.ids, self.ntok * nu);
                // Optional LOSSY routing pruning: --route-tail-skip (drop low-weight experts per token) and
                // --moe-spec-budget (cap unique routed experts per layer during speculative verification).
                let do_tail = self.route_tail_skip > 0.0;
                let do_budget = self.moe_spec_budget > 0 && self.ntok > 1 && self.ntok <= MAX_VERIFY;
                if do_tail || do_budget {
                    let mut wts_all = self.read(self.lay.wts, self.ntok * nu);
                    let inv_scale = if hp.expert_weights_scale != 0.0 && hp.expert_weights_scale != 1.0 {
                        1.0 / hp.expert_weights_scale
                    } else {
                        1.0
                    };
                    let mut best_k = vec![0usize; self.ntok];
                    let mut orig_sum = vec![0.0f32; self.ntok];
                    for t in 0..self.ntok {
                        let mut bk = 0usize;
                        let mut bw = -1.0f32;
                        let mut s = 0.0f32;
                        for k in 0..nu {
                            let w = wts_all[t * nu + k];
                            s += w;
                            if w > bw {
                                bw = w;
                                bk = k;
                            }
                        }
                        best_k[t] = bk;
                        orig_sum[t] = s;
                    }
                    let mut tok_mod = vec![false; self.ntok];
                    let mut skipped = 0u64;
                    if do_tail {
                        for t in 0..self.ntok {
                            let bk = best_k[t];
                            let best_raw = raw[t * nu + bk];
                            for k in 0..nu {
                                if k == bk {
                                    continue;
                                }
                                let rw = wts_all[t * nu + k] * inv_scale;
                                if rw < self.route_tail_skip {
                                    wts_all[t * nu + k] = 0.0;
                                    raw[t * nu + k] = best_raw;
                                    tok_mod[t] = true;
                                    skipped += 1;
                                }
                            }
                        }
                    }
                    if do_budget {
                        let c = self.experts.as_ref().unwrap();
                        let mut score = vec![0.0f32; ne];
                        let mut must_keep = vec![false; ne];
                        for t in 0..self.ntok {
                            let be = raw[t * nu + best_k[t]].to_bits() as usize;
                            if be < ne {
                                must_keep[be] = true;
                            }
                            for k in 0..nu {
                                let w = wts_all[t * nu + k];
                                if w > 0.0 {
                                    let e = raw[t * nu + k].to_bits() as usize;
                                    if e < ne {
                                        score[e] += w * inv_scale;
                                    }
                                }
                            }
                        }
                        let active = score.iter().filter(|&&s| s > 0.0).count();
                        if active > self.moe_spec_budget {
                            let mut kept = must_keep.clone();
                            let must_cnt = kept.iter().filter(|&&k| k).count();
                            let rem = self.moe_spec_budget.saturating_sub(must_cnt);
                            if rem > 0 {
                                let mut cand: Vec<(usize, f32, bool)> = (0..ne)
                                    .filter(|&e| score[e] > 0.0 && !kept[e])
                                    .map(|e| (e, score[e], c.is_cached(il, e)))
                                    .collect();
                                cand.sort_by(|a, b| {
                                    b.1.total_cmp(&a.1)
                                        .then_with(|| b.2.cmp(&a.2))
                                        .then_with(|| a.0.cmp(&b.0))
                                });
                                for &(e, _, _) in cand.iter().take(rem) {
                                    kept[e] = true;
                                }
                            }
                            for t in 0..self.ntok {
                                let bk = best_k[t];
                                let best_raw = raw[t * nu + bk];
                                for k in 0..nu {
                                    if wts_all[t * nu + k] == 0.0 {
                                        continue;
                                    }
                                    let e = raw[t * nu + k].to_bits() as usize;
                                    if e < ne && !kept[e] {
                                        wts_all[t * nu + k] = 0.0;
                                        raw[t * nu + k] = best_raw;
                                        tok_mod[t] = true;
                                        skipped += 1;
                                    }
                                }
                            }
                        }
                    }
                    if skipped > 0 {
                        for t in 0..self.ntok {
                            if !tok_mod[t] {
                                continue;
                            }
                            let kept_sum: f32 = (0..nu).map(|k| wts_all[t * nu + k]).sum();
                            if kept_sum > 0.0 {
                                let renorm = orig_sum[t] / kept_sum;
                                for k in 0..nu {
                                    wts_all[t * nu + k] *= renorm;
                                }
                            }
                        }
                        self.experts.as_mut().unwrap().stats.skipped += skipped;
                        self.write_rb(self.rb_lay.ids, &raw);
                        self.write(self.lay.wts, &wts_all);
                    }
                }
                // Optional LOSSY stand-in substitution (Strata-HotRod): replace uncached experts with the
                // highest-logit ready cached expert when router_weight * logit_gap <= stream_standin.
                if self.stream_standin > 0.0 && self.ntok <= MAX_VERIFY {
                    let wts_all = self.read(self.lay.wts, self.ntok * nu);
                    let lg_all = self.read(self.lay.rlog, self.ntok * ne);
                    let inv_scale = if hp.expert_weights_scale != 0.0 && hp.expert_weights_scale != 1.0 {
                        1.0 / hp.expert_weights_scale
                    } else {
                        1.0
                    };
                    let c = self.experts.as_mut().unwrap();
                    let mut modified = false;
                    for t in 0..self.ntok {
                        let mut used = vec![false; ne];
                        for k in 0..nu {
                            let id = raw[t * nu + k].to_bits() as usize;
                            if id < ne {
                                used[id] = true;
                            }
                        }
                        let lg = &lg_all[t * ne..(t + 1) * ne];
                        for k in 0..nu {
                            let e = raw[t * nu + k].to_bits() as usize;
                            if e >= ne || c.is_cached(il, e) {
                                continue;
                            }
                            let mut best_r: Option<usize> = None;
                            let mut best_lg = -1e30f32;
                            for (r, &u) in used.iter().enumerate() {
                                if !u && c.is_ready(il, r) && lg[r] > best_lg {
                                    best_lg = lg[r];
                                    best_r = Some(r);
                                }
                            }
                            if let Some(br) = best_r {
                                let rw = wts_all[t * nu + k] * inv_scale;
                                let gap = (lg[e] - best_lg).max(0.0);
                                if rw * gap <= self.stream_standin {
                                    used[e] = false;
                                    used[br] = true;
                                    raw[t * nu + k] = f32::from_bits(br as u32);
                                    c.stats.standins += 1;
                                    modified = true;
                                }
                            }
                        }
                    }
                    if modified {
                        self.write_rb(self.rb_lay.ids, &raw);
                    }
                }
                let mut seen = vec![false; ne];
                let mut uniq = Vec::with_capacity(ne.min(self.ntok * nu));
                for v in raw {
                    let id = v.to_bits() as usize;
                    if id >= ne {
                        die!("qwen4exp: layer {il}: routed expert id {id} out of range");
                    }
                    if !seen[id] {
                        seen[id] = true;
                        uniq.push(id as u32);
                    }
                }
                let mut guess: Vec<u32> = Vec::new();
                if spec {
                    // token order: with a nearly full cache the first token's guesses get slots before the drafts'
                    let g = self.read_rb(self.rb_lay.ids + nt * nu * 4, nt * nu);
                    let mut gseen = vec![false; ne];
                    for id in g.iter().map(|v| v.to_bits() as usize) {
                        if id < ne && !std::mem::replace(&mut gseen[id], true) {
                            guess.push(id as u32);
                        }
                    }
                }
                if let Some(tr) = self.trace.as_mut() {
                    use std::io::Write;
                    let _ = write!(tr, "{il}:");
                    for &e in &uniq {
                        let _ = write!(tr, " {e}");
                    }
                    let _ = writeln!(tr);
                }
                let c = self.experts.as_mut().unwrap();
                if il > 0 && !self.prev_ids.is_empty() && self.ntok <= MAX_VERIFY {
                    c.observe_transition(il - 1, &self.prev_ids, &uniq);
                }
                c.ensure(m, il, &uniq);
                if spec {
                    c.prefetch_ranked(m, il + 1, &uniq, &guess, guess.len());
                }
                self.prev_ids = uniq;
                (c.table_gu(il), c.table_dn(il))
            }
            false => (0, 0),
        };
        if self.ntok > XMX_MIN {
            self.moe_xmx(m, il, slot_gu, slot_dn);
        } else {
            let ids = self.ids_addr();
            self.moe_dp4a(m, il, slot_gu, slot_dn, ids);
        }
        self.dump(&format!("ffn_moe_out-{il}"), self.lay.moe, e);
        if overlap_sh {
            self.shared_expert_add(m, il);
        } else {
            self.shared_expert(m, il);
        }
    }

    /// Optimistic FFN: route using the per-layer GPU slot table (setting `miss` on any uncached expert),
    /// then immediately dispatch MoE + shared expert guarded by `self.guard`.
    fn ffn_opt(&mut self, m: &Q4Model, il: usize) {
        let hp = &m.hp;
        let l = m.layers[il];
        let (e, ne, nu) = (hp.n_embd, hp.n_expert, hp.n_used);
        let n = self.ntok as u32;
        let (mix, rlog, wts) = (self.at(self.lay.mix), self.at(self.lay.rlog), self.at(self.lay.wts));
        let ids = self.rb_at(self.rb_lay.ids_all + il * MAX_VERIFY * nu * 4);
        let (slot_gu, slot_dn) = {
            let c = self.experts.as_ref().unwrap();
            (c.table_gu(il), c.table_dn(il))
        };
        let r_op = if l.router_bf16 { "mv_bf16" } else { "mv_f32" };
        self.op(r_op, [l.router, mix, rlog, 0], [e as u32, ne as u32, e as u32, n], [0.0; 2], [ne.div_ceil(4) as u32, n.div_ceil(8), 1]);
        self.op("route", [rlog, ids, wts, slot_gu], [ne as u32, nu as u32, n, il as u32], [hp.expert_weights_scale, 0.0], [n, 1, 1]);
        self.moe_dp4a(m, il, slot_gu, slot_dn, ids);
        self.shared_expert(m, il);
    }

    /// Read deduplicated routed expert IDs for layer `il` from `ids_all`.
    fn read_layer_ids(&mut self, il: usize, ne: usize, nu: usize) -> Vec<u32> {
        let raw = self.read_rb(self.rb_lay.ids_all + il * MAX_VERIFY * nu * 4, self.ntok * nu);
        let mut seen = vec![false; ne];
        let mut uniq = Vec::with_capacity(ne.min(self.ntok * nu));
        for v in raw {
            let id = v.to_bits() as usize;
            if id >= ne {
                die!("qwen4exp: layer {il}: routed expert id {id} out of range");
            }
            if !seen[id] {
                seen[id] = true;
                uniq.push(id as u32);
            }
        }
        uniq
    }

    /// routed experts, expert-grouped on XMX (f16 activations): moe_route worklist -> gate/up -> down -> weighted sum
    fn moe_xmx(&mut self, m: &Q4Model, il: usize, slot_gu: u64, slot_dn: u64) {
        let hp = &m.hp;
        let l = m.layers[il];
        let (e, ne, nu, ff) = (hp.n_embd, hp.n_expert, hp.n_used, hp.n_ff_exp);
        let (wg, wd) = (l.exp_gu, l.exp_down);
        let n = self.ntok as u32;
        let at = |o: usize| self.at(o);
        let (ids, wts, mixq, moe) = (self.ids_addr(), at(self.lay.wts), at(self.lay.mixq), at(self.lay.moe));
        let (cnt, off, list, tiles, ind, act16, mo) =
            (at(self.lay.cnt), at(self.lay.eoff), at(self.lay.list), at(self.lay.tiles), at(self.lay.ind), at(self.lay.act16), at(self.lay.mo));
        let r = RoutePush {
            ids,
            cnt,
            off,
            list,
            tiles,
            ind,
            n_entries: n * nu as u32,
            n_expert: ne as u32,
            n_gu_blk: (ff / 64) as u32,
            n_dn_blk: wd.m.div_ceil(128),
        };
        if self.prof.is_none() {
            self.dispatch_nobar("moe_route", 256, 32, &r, [1, 1, 1]);
        } else {
            self.dispatch("moe_route", 256, 32, &r, [1, 1, 1]);
        }
        self.vk.barrier_full(self.cb);
        let gp = GuXmxPush {
            wq: wg.q,
            ws: wg.s,
            wh: wg.h,
            wg: self.iq_grids.addr,
            x: self.x16_of(mixq, e),
            act: act16,
            cnt,
            off,
            list,
            tiles,
            es_q: wg.es_q,
            es_s: wg.es_s,
            es_h: wg.es_h,
            slot: slot_gu,
            k: wg.k,
            n_ff: ff as u32,
            blk_row: wg.blk_row,
            n_used: nu as u32,
            xstride: e as u32,
            astride: ff as u32,
            ..Default::default()
        };
        self.dispatch_indirect(&format!("moe_gu_xmx_silu_{}", tname(wg.ty)), 256, 8, &gp, self.lay.ind as u64, false);
        let dp = DnXmxPush {
            wq: wd.q,
            ws: wd.s,
            wh: wd.h,
            wg: self.iq_grids.addr,
            act: act16,
            mo,
            cnt,
            off,
            list,
            tiles,
            es_q: wd.es_q,
            es_s: wd.es_s,
            es_h: wd.es_h,
            slot: slot_dn,
            k: wd.k,
            m: wd.m,
            blk_row: wd.blk_row,
            astride: wd.k,
            ..Default::default()
        };
        self.dispatch_indirect(&format!("moe_down_xmx_{}", tname(wd.ty)), 256, 8, &dp, self.lay.ind as u64 + 12, false);
        self.op("moe_sum", [mo, wts, moe, 0], [e as u32, nu as u32, 0, 0], [0.0; 2], [e.div_ceil(256) as u32, n, 1]);
    }

    /// indirect dispatch whose group counts an earlier dispatch wrote into the activation buffer at `off`
    fn dispatch_indirect<T: Copy>(&mut self, name: &str, wg: u32, sg: u32, p: &T, off: u64, ind_bar: bool) {
        let pipe = self.pipe(name, wg, sg);
        if ind_bar {
            self.vk.barrier_full(self.cb);
        }
        self.vk.dispatch_indirect_bytes_cached(self.cb, &mut self.bound, &pipe, as_bytes(p), self.act.buf, off);
        self.vk.barrier(self.cb);
        if let Some(pr) = self.prof.as_mut()
            && pr.names.len() + 2 < PROF_QUERIES
        {
            pr.names.push(name.to_string());
            self.vk.timestamp(self.cb, pr.names.len() as u32, 0);
        }
    }

    /// routed experts on DP4A, per (token, slot) for gate/up and in chunks of <= 8 tokens for down
    fn moe_dp4a(&mut self, m: &Q4Model, il: usize, slot_gu: u64, slot_dn: u64, ids: u64) {
        let hp = &m.hp;
        let l = m.layers[il];
        let (e, ne, nu, ff) = (hp.n_embd, hp.n_expert, hp.n_used, hp.n_ff_exp);
        let (wg, wd) = (l.exp_gu, l.exp_down);
        let n = self.ntok as u32;
        let (mixq, wts, eact, moe) =
            (self.at(self.lay.mixq), self.at(self.lay.wts), self.at(self.lay.eact), self.at(self.lay.moe));
        let lpr_g = lpr_for(wg.ty, wg.k);
        let lpr_d = lpr_for(wd.ty, wd.k);
        let dn_lpr = if (wd.k / unit_of(wd.ty)).is_multiple_of(8) && wd.k / unit_of(wd.ty) >= 16 {
            8
        } else {
            lpr_d
        };
        if self.ntok >= 2 && self.ntok <= XMX_MIN {
            // Expert-grouped DP4A: reads each unique expert weight once across all tokens routed to it.
            let (cnt, off, list, tiles, ind, mo) = (
                self.at(self.lay.cnt),
                self.at(self.lay.eoff),
                self.at(self.lay.list),
                self.at(self.lay.tiles),
                self.at(self.lay.ind),
                self.at(self.lay.mo),
            );
            let dn_wg = if dn_lpr <= 8 { 256u32 } else { 128u32 };
            let dn_rpw = dn_wg / dn_lpr;
            let rp = Q4RoutePush {
                base: RoutePush {
                    ids,
                    cnt,
                    off,
                    list,
                    tiles,
                    ind,
                    n_entries: n * nu as u32,
                    n_expert: ne as u32,
                    n_gu_blk: (ff / 32) as u32,
                    n_dn_blk: wd.m.div_ceil(dn_rpw),
                },
                guard: self.guard,
            };
            self.dispatch("moe_route_guard", 256, 32, &rp, [1, 1, 1]);
            let gp = GuMmPush {
                wq: wg.q,
                ws: wg.s,
                wh: wg.h,
                wg: self.iq_grids.addr,
                x: mixq,
                act: eact,
                cnt,
                off,
                list,
                tiles,
                es_q: wg.es_q,
                es_s: wg.es_s,
                es_h: wg.es_h,
                slot: slot_gu,
                k: wg.k,
                n_ff: ff as u32,
                blk_row: wg.blk_row,
                n_used: nu as u32,
                xstride: blob(e) as u32,
                astride: blob(ff) as u32,
                ..Default::default()
            };
            self.dispatch_indirect(&format!("moe_gu_mm_silu_{}_l{lpr_g}", tname(wg.ty)), 32 * lpr_g, 16, &gp, self.lay.ind as u64, true);
            let dp = DMmPush {
                wq: wd.q,
                ws: wd.s,
                wh: wd.h,
                wg: self.iq_grids.addr,
                act: eact,
                mo,
                cnt,
                off,
                list,
                tiles,
                es_q: wd.es_q,
                es_s: wd.es_s,
                es_h: wd.es_h,
                slot: slot_dn,
                k: wd.k,
                m: wd.m,
                blk_row: wd.blk_row,
                astride: blob(wd.k as usize) as u32,
                ..Default::default()
            };
            self.dispatch_indirect(&format!("moe_down_mm_{}_l{dn_lpr}_r1", tname(wd.ty)), dn_wg, 16, &dp, self.lay.ind as u64 + 12, false);
            self.op("moe_sum", [mo, wts, moe, 0], [e as u32, nu as u32, 0, 0], [0.0; 2], [e.div_ceil(256) as u32, n, 1]);
            return;
        }
        let gp = Q4GuPush {
            base: GuPush {
                wq: wg.q,
                ws: wg.s,
                wh: wg.h,
                wg: self.iq_grids.addr,
                x: mixq,
                act: eact,
                ids,
                es_q: wg.es_q,
                es_s: wg.es_s,
                es_h: wg.es_h,
                k: wg.k,
                slot: slot_gu,
                n_ff: ff as u32,
                blk_row: wg.blk_row,
                n_used: nu as u32,
                xstride: blob(e) as u32,
                astride: blob(ff) as u32,
                ..Default::default()
            },
            guard: self.guard,
        };
        self.dispatch(&format!("moe_gu_silu_{}_l{lpr_g}", tname(wg.ty)), 16 * lpr_g, 16, &gp, [(ff / 32) as u32, nu as u32, n]);
        let rpw = 16 / dn_lpr;
        let nt = if n == 1 { 1 } else { 8 };
        let mut t0 = 0usize;
        while t0 < self.ntok {
            let c = (self.ntok - t0).min(nt);
            let dp = DownPush {
                wq: wd.q,
                ws: wd.s,
                wh: wd.h,
                wg: self.iq_grids.addr,
                act: eact + (t0 * nu * blob(ff)) as u64,
                ids: ids + (t0 * nu * 4) as u64,
                wts: wts + (t0 * nu * 4) as u64,
                y: moe + (t0 * e * 4) as u64,
                es_q: wd.es_q,
                es_s: wd.es_s,
                es_h: wd.es_h,
                ring_addr: self.guard,
                k: wd.k,
                slot: slot_dn,
                m: wd.m,
                blk_row: wd.blk_row,
                n_used: nu as u32,
                ntok: c as u32,
                astride: blob(ff) as u32,
                ..Default::default()
            };
            let name = format!("moe_down_plain_{}_n{nt}_l{dn_lpr}_r1", tname(wd.ty));
            self.dispatch(&name, 16 * nu as u32, 16, &dp, [wd.m.div_ceil(rpw), 1, 1]);
            t0 += c;
        }
    }

    /// shared expert matvecs + gate (depends only on `mix`/`mixq`, not on routed `moe`)
    fn shared_expert_body(&mut self, m: &Q4Model, il: usize) {
        let hp = &m.hp;
        let l = m.layers[il];
        let (e, sf) = (hp.n_embd, hp.n_ff_shexp);
        let n = self.ntok as u32;
        let (mix, mixq, sgu, sact, sactq, sh, sg) = (
            self.at(self.lay.mix),
            self.at(self.lay.mixq),
            self.at(self.lay.sgu),
            self.at(self.lay.sact),
            self.at(self.lay.sactq),
            self.at(self.lay.sh),
            self.at(self.lay.sg),
        );
        let fuse = self.ntok <= XMX_MIN && self.dump.is_none();
        self.mv_stacked(&l.sh_gu, mixq, e, sgu, 2 * sf);
        if fuse {
            self.op("swiglu", [sgu, 0, 0, sactq], [sf as u32, 0, 0, 0], [0.0; 2], [sf.div_ceil(256) as u32, n, 1]);
        } else {
            self.op("swiglu", [sgu, 0, sact, 0], [sf as u32, 0, 0, 0], [0.0; 2], [sf.div_ceil(256) as u32, n, 1]);
            self.quant(sact, sf, sf, sactq);
        }
        self.mv_bar(&l.sh_down, sactq, sf, sh, e, self.dump.is_some());
        self.dump(&format!("ffn_shexp-{il}"), self.lay.sh, e);
        self.op("mv_f32", [l.sh_gate, mix, sg, 0], [e as u32, 1, e as u32, n], [0.0; 2], [1, n.div_ceil(8), 1]);
    }

    /// combine routed `moe` with already-computed `sh` and `sg` -> `out`
    fn shared_expert_add(&mut self, m: &Q4Model, il: usize) {
        let e = m.hp.n_embd;
        let n = self.ntok as u32;
        let (moe, sh, out, sg) = (self.at(self.lay.moe), self.at(self.lay.sh), self.at(self.lay.out), self.at(self.lay.sg));
        self.op("shexp_add", [moe, sh, out, sg], [e as u32, 0, 0, 0], [0.0; 2], [e.div_ceil(256) as u32, n, 1]);
        self.dump(&format!("ffn_out-{il}"), self.lay.out, e);
    }

    /// gated shared expert added to the routed output: `moe` -> `out`
    fn shared_expert(&mut self, m: &Q4Model, il: usize) {
        let l = m.layers[il];
        let e = m.hp.n_embd;
        let n = self.ntok as u32;
        if l.sh_gu.a.m == 0 {
            let (moe, out) = (self.at(self.lay.moe), self.at(self.lay.out));
            let g = [e.div_ceil(256) as u32, n, 1];
            self.op("bcast", [moe, 0, out, 0], [e as u32, 1, 0, 0], [0.0; 2], [g[0], 1, n]);
            return;
        }
        self.shared_expert_body(m, il);
        self.shared_expert_add(m, il);
    }

    /// Snapshot GDN, PLE history and the MTP residual into checkpoint `slot`.
    /// The caller must retain the corresponding prefix in the trunk and draft KV caches.
    pub fn save_state(&mut self, slot: usize) {
        self.copy_state(slot, true);
    }

    /// Restore checkpoint `slot` written by `save_state`.
    pub fn load_state(&mut self, slot: usize) {
        self.copy_state(slot, false);
    }

    fn copy_state(&mut self, slot: usize, save: bool) {
        if slot >= self.saved.len() {
            self.saved.resize_with(slot + 1, || None);
            self.saved_hist.resize_with(slot + 1, Vec::new);
        }
        if save && self.saved[slot].is_none() {
            self.saved[slot] = Some(self.vk.alloc(self._state.size, "qwen4 checkpoint", false));
        }
        let Some(sb) = self.saved[slot].as_ref() else { die!("qwen4exp: load_state: empty slot {slot}") };
        let (src, dst) = if save { (self._state.buf, sb.buf) } else { (sb.buf, self._state.buf) };
        let r = vk::BufferCopy { src_offset: 0, dst_offset: 0, size: self._state.size as u64 };
        self.vk.barrier_full(self.cb);
        // SAFETY: recording command buffer, live buffers of equal size
        unsafe { self.vk.device().cmd_copy_buffer(self.cb, src, dst, &[r]) };
        self.vk.barrier_full(self.cb);
        self.sync();
        if save {
            self.saved_hist[slot].clone_from(&self.history);
        } else {
            self.history.clone_from(&self.saved_hist[slot]);
        }
    }

    /// start a new sequence: zero the recurrent state and the PLE token history
    fn reset(&mut self) {
        self.sync();
        // SAFETY: host-visible state buffer, GPU idle after sync
        unsafe { std::ptr::write_bytes(self._state.host, 0, self._state.size) };
        self.history.clear();
    }

    /// Populate QSA K/V and indexer caches only (used by MTP prompt ingestion, which discards layer outputs).
    fn qsa_store_only(&mut self, m: &Q4Model, il: usize, pos0: usize) {
        let hp = &m.hp;
        let a = m.layers[il].qsa.unwrap();
        let (e, nkv, d, nih, di, kp) = (hp.n_embd, hp.n_head_kv, hp.head_dim, hp.idx_heads, hp.idx_dim, hp.kpool);
        if pos0 + self.ntok > self.n_ctx {
            die!("qwen4exp: context full ({} cells)", self.n_ctx);
        }
        let c = self.qsa_cache[il].as_ref().map(|c| (c.k, c.v, c.raw, c.pooled)).unwrap();
        let (mixq, kvo, iqk, iq) = (self.at(self.lay.mixq), self.at(self.lay.kvo), self.at(self.lay.iqk), self.at(self.lay.iq));
        let n = self.ntok as u32;
        self.mv_stacked_bar(&a.wkv, mixq, e, kvo, 2 * nkv * d, false);
        self.mv_stacked(&a.idx_qk, mixq, e, iqk, (nih + 1) * di);
        let base = hp.rope_base;
        let guard = self.guard;
        let qp = |addr: [u64; 8], n: [u32; 8], f: [f32; 4]| QsaPush { addr, n, f, guard };
        let (p0, nr, tq) = (pos0 as u32, hp.n_rot as u32, u32::from(self.kv_tq4));
        let p = qp([0, kvo, 0, a.k_norm, 0, 0, c.0, c.1], [0, nkv as u32, d as u32, p0, nr, tq, 0, 0], [hp.eps, base, 0.0, 0.0]);
        if self.prof.is_none() {
            self.dispatch_nobar("qsa_qk", 0, 16, &p, [nkv as u32, n, 1]);
        } else {
            self.dispatch("qsa_qk", 0, 16, &p, [nkv as u32, n, 1]);
        }
        let p = qp([iqk, 0, a.idx_q_norm, 0, iq, 0, c.2, 0], [nih as u32, 0, di as u32, p0, nr, 0, 0, 0], [hp.eps, base, 0.0, 0.0]);
        self.dispatch("qsa_idx", 0, 16, &p, [nih as u32 + 1, n, 1]);
        let (b0, b1) = (pos0 / kp, (pos0 + self.ntok) / kp);
        if b1 > b0 {
            let p = qp([0, 0, a.idx_k_norm, 0, 0, 0, c.2, c.3], [0, 0, di as u32, b0 as u32, nr, kp as u32, 0, 0], [hp.eps, base, 0.0, 0.0]);
            self.dispatch("qsa_pool", 0, 16, &p, [(b1 - b0) as u32, 1, 1]);
        }
    }

    /// QSA full-attention token mixer on `mix` -> `out`, tokens at [pos0, pos0 + ntok)
    fn qsa(&mut self, m: &Q4Model, il: usize, pos0: usize) {
        let hp = &m.hp;
        let a = m.layers[il].qsa.unwrap();
        let (e, nh, nkv, d, nih, di, kp) = (hp.n_embd, hp.n_head, hp.n_head_kv, hp.head_dim, hp.idx_heads, hp.idx_dim, hp.kpool);
        if pos0 + self.ntok > self.n_ctx {
            die!("qwen4exp: context full ({} cells)", self.n_ctx);
        }
        let c = self.qsa_cache[il].as_ref().map(|c| (c.k, c.v, c.raw, c.pooled)).unwrap();
        let (mixq, qfull, kvo, iqk, q, qgate, iq, scores, sel, aout, aoutq, out) = (
            self.at(self.lay.mixq),
            self.at(self.lay.qfull),
            self.at(self.lay.kvo),
            self.at(self.lay.iqk),
            self.at(self.lay.q),
            self.at(self.lay.qgate),
            self.at(self.lay.iq),
            self.at(self.lay.scores),
            self.at(self.lay.sel),
            self.at(self.lay.aout),
            self.at(self.lay.aoutq),
            self.at(self.lay.out),
        );
        let n = self.ntok as u32;
        let dump = self.dump.is_some();
        self.mv_bar(&a.wq, mixq, e, qfull, nh * 2 * d, dump);
        self.mv_stacked_bar(&a.wkv, mixq, e, kvo, 2 * nkv * d, dump);
        self.mv_stacked(&a.idx_qk, mixq, e, iqk, (nih + 1) * di);
        self.dump(&format!("q4_qfull-{il}"), self.lay.qfull, nh * 2 * d);
        self.dump(&format!("q4_kv-{il}"), self.lay.kvo, 2 * nkv * d);
        self.dump(&format!("q4_iqk-{il}"), self.lay.iqk, (nih + 1) * di);
        let base = hp.rope_base;
        let nb = self.lay.n_blocks as u32;
        let guard = self.guard;
        let qp = |addr: [u64; 8], n: [u32; 8], f: [f32; 4]| QsaPush { addr, n, f, guard };
        let (p0, nr, tq) = (pos0 as u32, hp.n_rot as u32, u32::from(self.kv_tq4));
        let p = qp([qfull, kvo, a.q_norm, a.k_norm, q, qgate, c.0, c.1], [nh as u32, nkv as u32, d as u32, p0, nr, tq, 0, 0], [hp.eps, base, 0.0, 0.0]);
        if self.prof.is_none() && self.dump.is_none() {
            self.dispatch_nobar("qsa_qk", 0, 16, &p, [(nh + nkv) as u32, n, 1]);
        } else {
            self.dispatch("qsa_qk", 0, 16, &p, [(nh + nkv) as u32, n, 1]);
        }
        self.dump(&format!("Qcur-{il}"), self.lay.q, nh * d);
        let p = qp([iqk, 0, a.idx_q_norm, 0, iq, 0, c.2, 0], [nih as u32, 0, di as u32, p0, nr, 0, 0, 0], [hp.eps, base, 0.0, 0.0]);
        self.dispatch("qsa_idx", 0, 16, &p, [nih as u32 + 1, n, 1]);
        self.dump(&format!("indexer_q-{il}"), self.lay.iq, nih * di);
        // pool the blocks this chunk completes
        let (b0, b1) = (pos0 / kp, (pos0 + self.ntok) / kp);
        if b1 > b0 {
            let p = qp([0, 0, a.idx_k_norm, 0, 0, 0, c.2, c.3], [0, 0, di as u32, b0 as u32, nr, kp as u32, 0, 0], [hp.eps, base, 0.0, 0.0]);
            self.dispatch("qsa_pool", 0, 16, &p, [(b1 - b0) as u32, 1, 1]);
        }
        let topn = (hp.idx_top_k / kp) as u32;
        if topn > 512 {
            die!("qwen4exp: qsa_select keeps at most 512 blocks (top_k / kpool = {topn})");
        }
        let need_sparse = pos0 + self.ntok > hp.idx_top_k || self.dump.is_some();
        let sel_stride = self.lay.sel_stride as u32;
        if need_sparse {
            let nblk = ((pos0 + self.ntok) / kp).max(1) as u32;
            let p = qp([scores, 0, 0, 0, iq, 0, 0, c.3], [nih as u32, 0, di as u32, p0, 0, kp as u32, nb, topn], [1.0 / (di as f32).sqrt(), 0.0, 0.0, 0.0]);
            self.dispatch("qsa_score", 0, 16, &p, [nblk.div_ceil(256), n, 1]);
            self.dump(&format!("q4_score-{il}"), self.lay.scores, nb as usize);
            // N0 = 1 rewrites the score rows as the 1 / -1 selection mask (--dump only); attention reads `sel`
            let p = qp([scores, sel, 0, 0, 0, 0, 0, 0], [u32::from(self.dump.is_some()), 0, sel_stride, p0, n, kp as u32, nb, topn], [0.0; 4]);
            self.dispatch("qsa_select", 0, 16, &p, [n, 1, 1]);
            self.dump(&format!("q4_sel-{il}"), self.lay.scores, nb as usize);
        }
        // Wider groups share KV loads but keep 32 additional floats per lane and head alive.
        static QSA_HEADS: std::sync::LazyLock<usize> =
            std::sync::LazyLock::new(|| std::env::var("QWEN_QSA_HEADS").ok().and_then(|v| v.parse().ok()).unwrap_or(1));
        let hg = [8usize, 4, 2].into_iter().find(|&g| g <= *QSA_HEADS && (nh / nkv).is_multiple_of(g)).unwrap_or(1);
        const ATTN: [[&str; 4]; 2] = [
            ["qsa_attn_f16_g1", "qsa_attn_f16_g2", "qsa_attn_f16_g4", "qsa_attn_f16_g8"],
            ["qsa_attn_tq4_g1", "qsa_attn_tq4_g2", "qsa_attn_tq4_g4", "qsa_attn_tq4_g8"],
        ];
        let attn = ATTN[tq as usize][hg.trailing_zeros() as usize];
        let p = qp([sel, 0, aout, 0, q, qgate, c.0, c.1], [nh as u32, nkv as u32, d as u32, p0, tq, kp as u32, sel_stride, if need_sparse { topn } else { 0 }], [1.0 / (d as f32).sqrt(), 0.0, 0.0, 0.0]);
        self.dispatch(attn, 0, 16, &p, [(nh / hg) as u32, n, 1]);
        self.dump(&format!("attn_gated-{il}"), self.lay.aout, nh * d);
        self.quant_for(aout, nh * d, nh * d, aoutq, &a.wo);
        self.mv(&a.wo, aoutq, nh * d, out, e);
        self.dump(&format!("attn_output-{il}"), self.lay.out, e);
    }

    /// PLE n-gram embedding module on `res` (before the layer's token-mixer HC mix)
    fn ple(&mut self, m: &Q4Model, il: usize) {
        let (hp, Some(w)) = (&m.hp, m.layers[il].ple) else { return };
        let p = hp.ple.as_ref().unwrap();
        let (e, hc) = (hp.n_embd, hp.hc);
        let he = hc * e;
        let nin = p.n_heads * p.head_dim;
        self.dump("ple_embd", self.lay.ple_emb, nin);
        let (pe, peq, key, val, pg, gated, norm, res, xn) = (
            self.at(self.lay.ple_emb),
            self.at(self.lay.ple_embq),
            self.at(self.lay.ple_key),
            self.at(self.lay.ple_val),
            self.at(self.lay.ple_g),
            self.at(self.lay.ple_gated),
            self.at(self.lay.ple_norm),
            self.at(self.lay.res),
            self.at(self.lay.xn),
        );
        let nt = self.ntok as u32;
        self.dump(&format!("q4_ple_in-{il}"), self.lay.res, he);
        self.quant(pe, nin, nin, peq);
        self.mv(&w.key, peq, nin, key, he);
        self.mv(&w.value, peq, nin, val, e);
        self.rms(key, he, w.norm_key, he, key, he, e, hc, hp.eps);
        self.rms(res, he, w.norm_query, he, xn, he, e, hc, hp.eps);
        self.dump(&format!("q4_ple_key-{il}"), self.lay.ple_key, he);
        self.dump(&format!("q4_ple_val-{il}"), self.lay.ple_val, e);
        self.dump(&format!("q4_ple_query-{il}"), self.lay.xn, he);
        self.op("ple_gate", [key, xn, pg, 0], [e as u32, hc as u32, 0, 0], [0.0; 2], [hc as u32, nt, 1]);
        self.dump(&format!("ple_gate-{il}"), self.lay.ple_g, hc);
        let ge = e.div_ceil(256) as u32;
        self.op("ple_gated", [val, pg, gated, 0], [e as u32, hc as u32, 0, 0], [0.0; 2], [ge, hc as u32, nt]);
        self.dump(&format!("ple_gated_value-{il}"), self.lay.ple_gated, he);
        self.rms(gated, he, w.norm_conv, he, norm, he, e, hc, hp.eps);
        let n = [he as u32, p.conv_kernel as u32, p.ngram as u32, nt];
        self.op_state("ple_conv", [norm, w.conv, 0, self.ple_state], n, [he.div_ceil(256) as u32, 1, 1]);
        self.dump(&format!("ple_conv_out-{il}"), self.lay.ple_norm, he);
        self.op("add2", [gated, norm, res, 0], [he as u32, 0, 0, 0], [0.0; 2], [he.div_ceil(256) as u32, nt, 1]);
    }

    /// Development aid: decode (1 token) matvec bandwidth per weight class, over every layer's matrix of that class
    /// in sequence (as a decode step reads them, so the LLC does not hold them), for each mvq launch shape.
    pub fn kbench(&mut self, m: &Q4Model) {
        self.forward(m, &[0], 0);
        self.ntok = 1;
        let hp = &m.hp;
        let (e, he, lr) = (hp.n_embd, hp.hc * hp.n_embd, hp.hc_rank);
        let (xnq, loq, mixq, goutq, aoutq) =
            (self.at(self.lay.xnq), self.at(self.lay.loq), self.at(self.lay.mixq), self.at(self.lay.goutq), self.at(self.lay.aoutq));
        let y = self.at(self.lay.gate);
        type MvJob = (GpuMat, u64, usize);
        let mut classes: Vec<(&str, Vec<MvJob>)> = vec![
            ("hc_down", m.layers.iter().flat_map(|l| [l.attn_mix.down.a, l.ffn_mix.down.a]).map(|w| (w, xnq, he)).collect()),
            ("hc_up", m.layers.iter().flat_map(|l| [l.attn_mix.up, l.ffn_mix.up]).map(|w| (w, loq, lr)).collect()),
            ("gdn_qkvz", m.layers.iter().filter_map(|l| l.gdn).map(|g| (g.qkvz.a, mixq, e)).collect()),
            ("gdn_out", m.layers.iter().filter_map(|l| l.gdn).map(|g| (g.out, goutq, hp.v_dim())).collect()),
            ("qsa_wq", m.layers.iter().filter_map(|l| l.qsa).map(|a| (a.wq, mixq, e)).collect()),
            ("qsa_wo", m.layers.iter().filter_map(|l| l.qsa).map(|a| (a.wo, aoutq, hp.n_head * hp.head_dim)).collect()),
            ("lm_head", vec![(m.output, mixq, e)]),
        ];
        for (name, mats) in &mut classes {
            // one type per sweep: the most common type of the class
            let ty = mats[0].0.ty;
            mats.retain(|x| x.0.ty == ty);
            let bytes: f64 = mats.iter().map(|(w, _, _)| (w.m as f64) * (w.k as f64) * crate::gguf::qtype(w.ty).block_bytes as f64 / crate::gguf::qtype(w.ty).block_elems as f64).sum();
            let mut best = (f64::MAX, String::new());
            let mut line = String::new();
            for wg in [64u32, 128, 256, 512] {
                for lpr in [4u32, 8, 16] {
                    for r in [1u32, 2] {
                        if mats.iter().any(|(w, _, _)| !(w.k / crate::engine::unit_of(w.ty)).is_multiple_of(lpr)) {
                            continue;
                        }
                        let kname = mvq_name(ty, 1, 0, lpr, r);
                        let pipe = self.pipe(&kname, wg, 16);
                        let reps = 3;
                        self.sync();
                        self.vk.timestamp(self.cb, 0, 2);
                        for _ in 0..reps {
                            for &(w, xq, k) in mats.iter() {
                                let mut p = MvPush {
                                    wq: w.q,
                                    ws: w.s,
                                    wh: w.h,
                                    wg: self.iq_grids.addr,
                                    x0: xq,
                                    x1: xq,
                                    x2: xq,
                                    y,
                                    k: w.k,
                                    m: w.m,
                                    xstride: blob(k) as u32,
                                    ystride: w.m,
                                    blk_row: w.blk_row,
                                    ntok: 1,
                                    ..Default::default()
                                };
                                p.b1 = p.m;
                                p.b2 = p.m;
                                let mut buf = [0u8; 192];
                                let src = as_bytes(&p);
                                buf[..src.len()].copy_from_slice(src);
                                self.vk.dispatch_bytes(self.cb, &pipe, &buf, w.m.div_ceil(wg / lpr * r), 1, 1);
                                self.vk.barrier(self.cb);
                            }
                        }
                        self.vk.timestamp(self.cb, 1, 0);
                        self.sync();
                        let ms = self.vk.read_timestamps(2)[1] / reps as f64;
                        let gbs = bytes / (ms * 1e-3) / 1e9;
                        line += &format!(" {wg}/{lpr}/{r}:{gbs:.0}");
                        if ms < best.0 {
                            best = (ms, format!("wg {wg} lpr {lpr} r {r}"));
                        }
                    }
                }
            }
            let cur = format!("{}/{}/{}", MV_WG, lpr_for(ty, mats[0].0.k), 2);
            println!(
                "{name:<10} {} x{} K{} M{} {:.1} MB: best {:.3} ms ({:.0} GB/s, {}); current {cur}\n   GB/s by wg/lpr/r:{line}",
                crate::gguf::qtype(ty).name,
                mats.len(),
                mats[0].0.k,
                mats[0].0.m,
                bytes / 1e6,
                best.0,
                bytes / (best.0 * 1e-3) / 1e9,
                best.1
            );
        }
    }

    /// Preserve the last committed trunk row before the MTP layer reuses `res`.
    fn mtp_save_residual(&self, index: usize, row: usize) {
        let r = vk::BufferCopy {
            src_offset: (self.lay.res + index * row) as u64,
            dst_offset: self.mtp_hprev as u64,
            size: row as u64,
        };
        self.vk.barrier_full(self.cb);
        // SAFETY: `index` is a committed trunk row; `_state` ends with one MTP residual.
        unsafe { self.vk.device().cmd_copy_buffer(self.cb, self.act.buf, self._state.buf, &[r]) };
        self.vk.barrier_full(self.cb);
    }

    /// Ingest the trunk embeddings together with the preceding residual for
    /// each token. The initial residual is zeroed by `reset` with the rest of `_state`.
    fn mtp_ingest(&mut self, m: &Q4Model, n: usize, p0: usize) {
        let e = m.hp.n_embd;
        let row = m.hp.hc * e * 4;
        let h = self.lay.mtp_h;
        let prev = vk::BufferCopy { src_offset: self.mtp_hprev as u64, dst_offset: h as u64, size: row as u64 };
        self.vk.barrier_full(self.cb);
        // SAFETY: `mtp_h` holds n rows disjoint from `res`. Read hprev before overwriting it.
        unsafe {
            self.vk.device().cmd_copy_buffer(self.cb, self._state.buf, self.act.buf, &[prev]);
            if n > 1 {
                let r = vk::BufferCopy { src_offset: self.lay.res as u64, dst_offset: (h + row) as u64, size: ((n - 1) * row) as u64 };
                self.vk.device().cmd_copy_buffer(self.cb, self.act.buf, self.act.buf, &[r]);
            }
        }
        self.mtp_save_residual(n - 1, row);
        let cache_only = self.dump.is_none();
        for j in (0..n).step_by(MTP_T) {
            self.mtp_pass_inner(m, (n - j).min(MTP_T), self.at(self.lay.input + j * e * 4), self.at(h + j * row), p0 + j, cache_only);
        }
        self.ntok = n;
    }

    /// Read `n` embeddings and their preceding residuals. `h` may point into
    /// `res`: RMSNorm consumes it before eh_proj writes the new residuals.
    fn mtp_pass(&mut self, m: &Q4Model, n: usize, emb: u64, h: u64, pos0: usize) {
        self.mtp_pass_inner(m, n, emb, h, pos0, false);
    }

    fn mtp_pass_inner(&mut self, m: &Q4Model, n: usize, emb: u64, h: u64, pos0: usize, cache_only: bool) {
        let hp = &m.hp;
        let mh = m.mtp.unwrap();
        let (e, hc, il) = (hp.n_embd, hp.hc, hp.n_layer);
        let he = hc * e;
        self.ntok = n;
        let (mix, xn, x, xq, res) =
            (self.at(self.lay.mix), self.at(self.lay.xn), self.at(self.lay.mtp_x), self.at(self.lay.mtp_xq), self.at(self.lay.res));
        self.rms(emb, e, mh.enorm, e, mix, e, e, 1, hp.eps);
        self.rms(h, he, mh.hnorm, he, xn, he, e, hc, hp.eps);
        self.op("cat2", [mix, xn, x, 0], [e as u32, hc as u32, 0, 0], [0.0; 2], [(2 * e).div_ceil(256) as u32, hc as u32, n as u32]);
        self.ntok = n * hc;
        self.quant_for(x, 2 * e, 2 * e, xq, &mh.eh_proj);
        self.mv(&mh.eh_proj, xq, 2 * e, res, e);
        self.ntok = n;
        self.dump("mtp_eh_proj", self.lay.res, he);
        let l = m.layers[il];
        self.hc_mix(m, &l.attn_mix, il as i32);
        if cache_only {
            self.qsa_store_only(m, il, pos0);
            return;
        }
        self.qsa(m, il, pos0);
        self.hc_combine(m, il as i32);
        self.hc_mix(m, &l.ffn_mix, il as i32);
        self.ffn(m, il);
        self.hc_combine(m, il as i32);
    }

    fn mtp_embed(&mut self, m: &Q4Model, id: i32, index: usize) {
        let e = m.hp.n_embd;
        assert!(m.mtp.is_some() && index <= self.max_t);
        let off = self.lay.input + index * e * 4;
        // SAFETY: `input` has max_t + 1 mapped, aligned rows. The previous
        // prediction/verification has finished and GDN commit never reads `input`.
        let row = unsafe { std::slice::from_raw_parts_mut(self.act.host.add(off).cast::<f32>(), e) };
        m.embed(id, row);
    }

    /// After verification `toks` contains accepted drafts (input rows 1..n)
    /// followed by one new anchor. Only the anchor needs a new embedding.
    fn mtp_start(&mut self, m: &Q4Model, toks: &[i32], pos0: usize, from_res: bool) {
        let n = toks.len();
        let e = m.hp.n_embd;
        let (first, h) = if from_res {
            self.mtp_save_residual(n - 1, m.hp.hc * e * 4);
            (1, self.at(self.lay.res))
        } else {
            debug_assert_eq!(n, 1);
            (0, self._state.addr + self.mtp_hprev as u64)
        };
        self.mtp_embed(m, toks[n - 1], first + n - 1);
        self.mtp_pass(m, n, self.at(self.lay.input + first * e * 4), h, pos0);
    }

    /// Project the last MTP row, then wait once for the prediction. The CPU
    /// oracle and the GPU reduction both resolve ties in projection-row order.
    fn mtp_predict(&mut self, m: &Q4Model, threshold: f32) -> (i32, bool) {
        let n = self.ntok;
        let e = m.hp.n_embd;
        self.hc_mix(m, &m.mtp.unwrap().head_mix, -1);
        let (mixq, lg) = (self.at(self.lay.mixq + (n - 1) * blob(e)), self.rb_at(self.rb_lay.logits));
        self.ntok = 1;
        // The preceding head pass synced, so the shortlist gather list is idle.
        let (head, rows, compact) = match self.draft_vocab.prepare(&self.vk) {
            Some(s) => {
                if let Some(g) = s.gather {
                    self.dispatch(GATHER_SHADER, 0, 16, &g, [s.gather_groups, 1, 1]);
                }
                (s.head, s.rows as usize, true)
            }
            None => (m.draft_head.unwrap_or(m.output), m.hp.n_vocab, false),
        };
        self.mv(&head, mixq, e, lg, rows);
        self.ntok = n;
        let scratch = self.rb_lay.mtp_sel;
        if self.mtp_gpu {
            mtp_select(lg, self.rb_at(scratch), rows, threshold > 0.0, |p, groups| {
                self.dispatch("mtp_select", 0, 16, p, [groups, 1, 1]);
            });
        }
        self.sync();
        let logits = self.logits(rows);
        let best = if self.mtp_gpu { self.read_rb_u32(scratch) } else { argmax(logits) as u32 };
        let chain = threshold <= 0.0 || {
            let sum = self.mtp_gpu.then(|| f32::from_bits(self.read_rb_u32(scratch + 4)));
            mtp_confident(logits, best as usize, threshold, sum)
        };
        let id = if compact { self.draft_vocab.token(best) } else { best };
        (id as i32, chain)
    }

    /// Greedy MTP drafts, stopping when top-1 probability falls below `conf_thresh`.
    pub fn draft(&mut self, m: &Q4Model, toks: &[i32], pos0: usize, k: usize, from_res: bool, conf_thresh: f32) -> Vec<i32> {
        if k == 0 {
            return Vec::new();
        }
        self.mtp_start(m, toks, pos0, from_res);
        let row = m.hp.hc * m.hp.n_embd * 4;
        let mut out = Vec::with_capacity(k);
        loop {
            let threshold = if out.len() + 1 < k && conf_thresh > 0.0 { conf_thresh } else { 0.0 };
            let (id, chain) = self.mtp_predict(m, threshold);
            out.push(id);
            if out.len() == k || !chain {
                break;
            }
            let h = self.at(self.lay.res + (self.ntok - 1) * row);
            self.mtp_embed(m, id, 0);
            self.mtp_pass(m, 1, self.at(self.lay.input), h, pos0 + toks.len() - 1 + out.len());
        }
        out
    }

    /// MTP draft-vocabulary shortlist (see `crate::shortlist`): call at prompt start with `limit` rows (0 = full
    /// draft head, no per-step overhead). The target still verifies with its full head.
    pub fn set_draft_vocab(&mut self, limit: usize, prompt: &[i32]) {
        self.draft_vocab.set(limit, prompt);
    }

    /// Call with every committed token after the prompt (coverage guard, frequency prior, row inserts).
    pub fn observe_tokens(&mut self, tokens: &[i32]) {
        self.draft_vocab.observe(tokens);
    }

    /// Add a tokenized corpus to the MTP shortlist's frequency prior (takes effect at the next `set_draft_vocab`).
    pub fn seed_draft_vocab(&mut self, tokens: &[i32]) {
        self.draft_vocab.seed(tokens);
    }

    /// One-line MTP shortlist state for logs.
    pub fn draft_vocab_status(&self) -> String {
        self.draft_vocab.status()
    }

    /// The anchor was ingested while drafting. On the final round there is no
    /// next draft to replace speculative MTP rows with the accepted residuals.
    pub(crate) fn finish_mtp(&mut self, m: &Q4Model, committed: &[i32], pos: usize) {
        let row = m.hp.hc * m.hp.n_embd * 4;
        let n = committed.len() - 1;
        self.mtp_save_residual(n, row);
        if n > 0 {
            self.mtp_pass(m, n, self.at(self.lay.input + m.hp.n_embd * 4), self.at(self.lay.res), pos + 1);
        }
        self.sync();
    }

    /// Keep MTP KV cache and `mtp_hprev` in sync after a CPU-suffix step (no LM head, no chaining).
    pub fn mtp_advance(&mut self, m: &Q4Model, toks: &[i32], pos0: usize, from_res: bool) {
        self.mtp_start(m, toks, pos0, from_res);
        self.sync();
    }

    /// Run `toks` at positions [pos0, pos0 + n); returns the last token's logits.
    pub fn forward(&mut self, m: &Q4Model, toks: &[i32], pos0: usize) -> Vec<f32> {
        self.forward_with_dflash(m, None, toks, pos0)
    }

    /// Inject taps after each prompt chunk, but only read back the final prediction.
    pub(crate) fn forward_with_dflash(&mut self, m: &Q4Model, df: Option<&mut Q4DFlash>, toks: &[i32], pos0: usize) -> Vec<f32> {
        self.forward_out(m, toks, pos0, 1, df);
        self.logits(if toks.is_empty() { 0 } else { m.hp.n_vocab }).to_vec()
    }

    /// Speculative verification: run `toks` (at most `MAX_VERIFY`) at positions [pos0, pos0 + n) keeping a snapshot
    /// of the recurrent state after every token, and return the logits of every token (n x n_vocab).
    /// `commit(k)` then keeps the first k tokens.
    pub fn verify(&mut self, m: &Q4Model, toks: &[i32], pos0: usize) -> Vec<f32> {
        self.verify_view(m, toks, pos0).to_vec()
    }

    /// Verification rows for sampling before commit, without a vocabulary-sized copy per draft.
    pub(crate) fn verify_view(&mut self, m: &Q4Model, toks: &[i32], pos0: usize) -> &[f32] {
        let n = toks.len();
        if n == 0 || n > MAX_VERIFY || n > self.max_t || pos0 == 0 {
            die!("qwen4exp: verify needs 1..={} tokens after the prompt", MAX_VERIFY.min(self.max_t));
        }
        if n > 1 {
            let need_snap = (n - 1) * self.conv_state_size;
            if need_snap > 0 && self.snap.as_ref().is_none_or(|b| b.size < need_snap) {
                // The preceding rollback may still be reading the smaller allocation.
                self.drain_commits();
                self.snap = None;
                self.snap = Some(self.vk.alloc(need_snap, "qwen4 verify conv snapshots", false));
            }
            let n_gdn = self.gdn_state.iter().filter(|s| s.is_some()).count();
            let need_rep = n_gdn * self.gdn_replay_layer_stride;
            if need_rep > 0 && self.gdn_replay.is_none() {
                self.gdn_replay = Some(self.vk.alloc(need_rep, "qwen4 verify gdn replay", false));
            }
        }
        self.verify_hist.clone_from(&self.history);
        self.verify_toks.clear();
        self.verify_toks.extend_from_slice(toks);
        self.nsnap = n - 1;
        self.forward_out(m, toks, pos0, n, None);
        self.nsnap = 0;
        self.logits(n * m.hp.n_vocab)
    }

    /// Keep the first `k` tokens of the last `verify`: restore conv snapshots (if `k < n`) and replay
    /// the `k` accepted tokens into the GDN SSM states in one batched submission.
    pub fn commit(&mut self, m: &Q4Model, k: usize) {
        let n = self.verify_toks.len();
        if k == 0 || k > n {
            die!("qwen4exp: commit {k} of {n} verified tokens");
        }
        if n > 1 {
            let t0 = crate::util::now_s();
            if k < n && self.conv_state_size > 0 {
                let src = self.snap.as_ref().unwrap().buf;
                let r = vk::BufferCopy {
                    src_offset: ((k - 1) * self.conv_state_size) as u64,
                    dst_offset: 0,
                    size: self.conv_state_size as u64,
                };
                self.vk.barrier_full(self.cb);
                // SAFETY: recording command buffer, live buffers, in-bounds regions
                unsafe { self.vk.device().cmd_copy_buffer(self.cb, src, self._state.buf, &[r]) };
                self.vk.barrier_full(self.cb);
            }
            if let Some(rep_buf) = self.gdn_replay.as_ref() {
                let rep_addr = rep_buf.addr;
                let hp = &m.hp;
                let (c, sd, hk, hv) = (hp.conv_dim(), hp.ssm_state, hp.ssm_k_heads, hp.ssm_v_heads);
                let cols = 512 / (sd / 8);
                let sname = format!("gdn_recur_s{sd}");
                for il in 0..hp.n_layer {
                    if let Some(st) = self.gdn_state[il] {
                        let g = m.layers[il].gdn.unwrap();
                        let base = rep_addr + (st.idx * self.gdn_replay_layer_stride) as u64;
                        let rp = RecPush {
                            qkv: base,
                            ba: base + self.gdn_replay_qkv_stride as u64,
                            state: st.ssm,
                            out: 0,
                            dt: g.dt_bias,
                            a: g.a,
                            ntok: k as u32,
                            hk: hk as u32,
                            hv: hv as u32,
                            stride: c as u32,
                            mode: 2,
                            pad0: 0,
                            guard: 0,
                        };
                        self.dispatch_nobar(&sname, 0, 16, &rp, [hv as u32, sd.div_ceil(cols) as u32, 1]);
                    }
                }
                self.vk.barrier(self.cb);
                if let Some(pr) = self.prof.as_mut()
                    && pr.names.len() + 2 < PROF_QUERIES
                {
                    pr.names.push(format!("gdn_commit_s{sd}"));
                    self.vk.timestamp(self.cb, pr.names.len() as u32, 0);
                }
            }
            if self.prof.is_none() && self.dump.is_none() {
                let cb_commit = self.cb;
                self.vk.end(cb_commit);
                self.vk.submit_nofence(cb_commit);
                self.pending_cbs.push(cb_commit);
                self.cb = self.vk.begin(true);
                self.bound = vk::Pipeline::null();
            } else {
                self.sync();
            }
            self.commit_s += crate::util::now_s() - t0;
            if k < n
                && let Some(p) = m.hp.ple.as_ref()
            {
                let mut h = std::mem::take(&mut self.verify_hist);
                h.extend_from_slice(&self.verify_toks[..k]);
                let keep = h.len().saturating_sub(p.ngram - 1);
                h.drain(..keep);
                self.history = h;
            }
        }
        self.verify_toks.clear();
    }

    fn output_head(&mut self, m: &Q4Model, n_out: usize, pending: Option<i32>) {
        if let Some(prev) = pending {
            self.hc_combine_mix(m, &m.head_mix, prev, -1);
        } else {
            self.hc_mix(m, &m.head_mix, -1);
        }
        let n = self.ntok;
        let e = m.hp.n_embd;
        let mixq = self.at(self.lay.mixq + (n - n_out) * blob(e));
        self.ntok = n_out;
        self.mv(&m.output, mixq, e, self.rb_at(self.rb_lay.logits), m.hp.n_vocab);
        self.dump_rb("result_output", self.rb_lay.logits, m.hp.n_vocab);
        self.ntok = n;
    }

    fn gather_inputs(&mut self, m: &Q4Model, chunk: &[i32]) {
        let e = m.hp.n_embd;
        self.emb.resize(chunk.len() * e, 0.0);
        for (&id, row) in chunk.iter().zip(self.emb.chunks_exact_mut(e)) {
            m.embed(id, row);
        }
        if let Some(p) = m.hp.ple.as_ref() {
            let tp = crate::util::now_s();
            self.ple_emb.resize(chunk.len() * p.n_heads * p.head_dim, 0.0);
            m.ple_embed(&self.history, chunk, &mut self.ple_emb, self.ple_io.as_mut(), &mut self.ple_rows);
            self.ple_s += crate::util::now_s() - tp;
            let tail = p.ngram - 1;
            let keep = tail.saturating_sub(chunk.len());
            self.history.drain(..self.history.len().saturating_sub(keep));
            self.history.extend_from_slice(&chunk[chunk.len().saturating_sub(tail)..]);
        }
    }

    /// Write the last `n_out` predictions to the mapped logits region.
    fn forward_out(&mut self, m: &Q4Model, toks: &[i32], pos0: usize, n_out: usize, mut df: Option<&mut Q4DFlash>) {
        let hp = &m.hp;
        let (e, hc) = (hp.n_embd, hp.hc);
        let mut prefetched = false;
        for (c, chunk) in toks.chunks(self.max_t).enumerate() {
            self.ntok = chunk.len();
            let p0 = pos0 + c * self.max_t;
            if p0 == 0 {
                self.reset();
            }
            if !prefetched {
                self.gather_inputs(m, chunk);
            }
            // Forward and MTP passes finish before returning. An asynchronous
            // GDN commit only touches the state, snapshots and replay buffers.
            prefetched = false;
            self.write(self.lay.input, &self.emb);
            if hp.ple.is_some() {
                self.write(self.lay.ple_emb, &self.ple_emb);
            }
            let g = [e.div_ceil(256) as u32, hc as u32, self.ntok as u32];
            let (input, res) = (self.at(self.lay.input), self.at(self.lay.res));
            self.op("bcast", [input, 0, res, 0], [e as u32, hc as u32, 0, 0], [0.0; 2], g);
            self.dump("hc_init", self.lay.res, hc * e);
            let n = self.ntok;
            let need_logits = c * self.max_t + n == toks.len() || self.dump.is_some();
            let ingest = m.mtp.is_some() && self.verify_toks.is_empty();
            // Use optimistic multi-layer execution when the cache holds almost all experts (>= 95%), where
            // multi-layer hit streaks outweigh skipped-dispatch overhead; otherwise use pipelined per-layer FFN
            // with next-layer prefetch and shared-expert overlap.
            let cache_full = self.experts.as_ref().is_some_and(|c| c.n_slots() * 100 >= hp.n_expert * hp.n_layer * 95);
            let cache_warm = self.experts.as_ref().is_some_and(|c| c.stats.hits >= c.stats.misses.saturating_mul(19));
            let lossy_route = self.stream_standin > 0.0 || self.route_tail_skip > 0.0 || self.moe_spec_budget > 0;
            let optimistic = cache_full && (n == 1 || cache_warm) && n <= MAX_VERIFY && self.dump.is_none() && !lossy_route;
            if optimistic {
                self.experts.as_mut().unwrap().publish_ready();
                self.write_rb_u32(self.rb_lay.miss, u32::MAX);
                let (ne, nu) = (hp.n_expert, hp.n_used);
                let mut il = 0usize;
                let mut chunk_k = if n == 1 { self.opt_k } else { 4 };
                while il < hp.n_layer {
                    let l1 = (il + chunk_k).min(hp.n_layer);
                    self.guard = self.rb_at(self.rb_lay.miss);
                    for j in il..l1 {
                        let l = m.layers[j];
                        self.ple(m, j);
                        self.hc_mix(m, &l.attn_mix, j as i32);
                        if l.gdn.is_some() {
                            self.gdn(m, j);
                        } else {
                            self.qsa(m, j, p0);
                        }
                        self.hc_combine(m, j as i32);
                        self.hc_mix(m, &l.ffn_mix, j as i32);
                        self.ffn_opt(m, j);
                        self.hc_combine(m, j as i32);
                        if let Some(ti) = self.tap_layers.iter().position(|&tl| tl == j) {
                            let dst = self.taps.as_ref().unwrap().addr + (ti * self.max_t * e * 4) as u64;
                            let res = self.at(self.lay.res);
                            self.op("hc_mean", [res, 0, dst, 0], [e as u32, hc as u32, 0, 0], [0.0; 2], [e.div_ceil(256) as u32, self.ntok as u32, 1]);
                        }
                    }
                    if l1 == hp.n_layer && need_logits {
                        self.output_head(m, n_out, None);
                    }
                    self.guard = 0;
                    self.sync();
                    let ml = self.read_rb_u32(self.rb_lay.miss);
                    let done_end = if ml == u32::MAX { l1 } else { ml as usize };
                    for j in il..done_end {
                        let uniq = self.read_layer_ids(j, ne, nu);
                        self.experts.as_mut().unwrap().touch_hits(j, &uniq);
                    }
                    if ml == u32::MAX {
                        if n == 1 {
                            chunk_k = (chunk_k * 2).min(hp.n_layer);
                        }
                        il = l1;
                    } else {
                        let ml = ml as usize;
                        let uniq = self.read_layer_ids(ml, ne, nu);
                        let (slot_gu, slot_dn) = {
                            let c = self.experts.as_mut().unwrap();
                            c.ensure(m, ml, &uniq);
                            (c.table_gu(ml), c.table_dn(ml))
                        };
                        self.write_rb_u32(self.rb_lay.miss, u32::MAX);
                        if n == 1 {
                            chunk_k = ((ml - il) + 2).clamp(2, 16);
                        } else {
                            chunk_k = 1;
                        }
                        let ids = self.rb_at(self.rb_lay.ids_all + ml * MAX_VERIFY * nu * 4);
                        self.moe_dp4a(m, ml, slot_gu, slot_dn, ids);
                        self.shared_expert(m, ml);
                        self.hc_combine(m, ml as i32);
                        if let Some(ti) = self.tap_layers.iter().position(|&tl| tl == ml) {
                            let dst = self.taps.as_ref().unwrap().addr + (ti * self.max_t * e * 4) as u64;
                            let res = self.at(self.lay.res);
                            self.op("hc_mean", [res, 0, dst, 0], [e as u32, hc as u32, 0, 0], [0.0; 2], [e.div_ceil(256) as u32, self.ntok as u32, 1]);
                        }
                        il = ml + 1;
                        if il == hp.n_layer {
                            if need_logits {
                                self.output_head(m, n_out, None);
                            }
                            self.sync();
                        }
                    }
                }
                if n == 1 {
                    self.opt_k = chunk_k.clamp(4, 48);
                }
                if ingest {
                    // Only ingest once the guarded trunk has succeeded.
                    self.mtp_ingest(m, n, p0);
                    self.sync();
                }
            } else {
                let mut pend_combine: Option<i32> = None;
                for il in 0..hp.n_layer {
                    let l = m.layers[il];
                    if l.ple.is_some() {
                        if let Some(prev) = pend_combine.take() {
                            self.hc_combine(m, prev);
                        }
                        self.ple(m, il);
                    }
                    if let Some(prev) = pend_combine.take() {
                        self.hc_combine_mix(m, &l.attn_mix, prev, il as i32);
                    } else {
                        self.hc_mix(m, &l.attn_mix, il as i32);
                    }
                    if l.gdn.is_some() {
                        self.gdn(m, il);
                    } else {
                        self.qsa(m, il, p0);
                    }
                    self.hc_combine_mix(m, &l.ffn_mix, il as i32, il as i32);
                    self.ffn(m, il);
                    if let Some(ti) = self.tap_layers.iter().position(|&tl| tl == il) {
                        self.hc_combine(m, il as i32);
                        let dst = self.taps.as_ref().unwrap().addr + (ti * self.max_t * e * 4) as u64;
                        let res = self.at(self.lay.res);
                        self.op("hc_mean", [res, 0, dst, 0], [e as u32, hc as u32, 0, 0], [0.0; 2], [e.div_ceil(256) as u32, self.ntok as u32, 1]);
                    } else {
                        pend_combine = Some(il as i32);
                    }
                }
                if need_logits {
                    self.output_head(m, n_out, pend_combine);
                } else if let Some(prev) = pend_combine {
                    // MTP still consumes the committed trunk residual.
                    self.hc_combine(m, prev);
                }
                if ingest {
                    self.mtp_ingest(m, n, p0);
                }
                let next_off = (c + 1) * self.max_t;
                if next_off < toks.len() {
                    let next_chunk = &toks[next_off..(next_off + self.max_t).min(toks.len())];
                    self.submit_cb();
                    self.gather_inputs(m, next_chunk);
                    prefetched = true;
                    self.wait_cb();
                } else {
                    self.sync();
                }
            }
            if let Some(d) = df.as_deref_mut()
                && d.needs_chunk(p0 + n, pos0 + toks.len())
            {
                d.inject(self, p0, n);
            }
        }
    }
}

impl Drop for Q4Engine {
    fn drop(&mut self) {
        self.drain_commits();
        self.vk.end(self.cb);
        self.vk.free_cmd(self.cb);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mtp_confidence_preserves_cutoff_and_small_terms_lost_to_serial_rounding() {
        let tie = [0.0, 0.0];
        assert!(mtp_confident(&tie, 0, 0.5, Some(2.0f32.next_up())));
        assert!(!mtp_confident(&tie, 0, 0.5f32.next_up(), Some(2.0f32.next_down())));

        // Each term is below half an ulp at 1. A parallel sum can retain
        // thousands of these terms that the serial oracle rounds away.
        let mut tail = vec![-17.0f32; 8193];
        tail[0] = 0.0;
        let parallel = 1.0 + 8192.0 * (-17.0f32).exp();
        assert!(mtp_confident(&tail, 0, 0.9999, Some(parallel)));
    }

    #[test]
    #[ignore = "requires the engine's Vulkan device and subgroup support"]
    fn mtp_select_matches_cpu_on_ties_and_partial_workgroups() {
        let vk = VkContext::init(false);
        let code = find_shader("mtp_select").unwrap();
        let pipe = vk.pipeline("mtp_select", code, size_of::<MtpSelectPush>() as u32, &[], 16);
        let result = vk.alloc((SELECT_GROUPS + 1) * SELECT_RECORD, "MTP selection", true);
        for n in [1usize, 17, 1024, 1025, 248_320, 262_147] {
            let mut logits = vec![-12.0f32; n];
            logits[n - 1] = 0.0;
            if n == 1025 || n == 248_320 {
                logits[257] = -0.0;
            }
            let mut src = vk.alloc(n * 4, "MTP logits", true);
            for (word, v) in src.as_mut_slice().chunks_exact_mut(4).zip(&logits) {
                word.copy_from_slice(&v.to_ne_bytes());
            }
            let expected = argmax(&logits) as u32;
            let sum = logits.iter().map(|&v| f64::from(v).exp()).sum::<f64>();
            for confidence in [false, true] {
                let cb = vk.begin(true);
                mtp_select(src.addr, result.addr, n, confidence, |p, groups| {
                    vk.dispatch(cb, &pipe, p, groups, 1, 1);
                    vk.barrier(cb);
                });
                vk.end(cb);
                vk.submit_wait(cb);
                vk.free_cmd(cb);
                let words = result.as_u32_slice(2);
                assert_eq!(words[0], expected, "rows={n}, confidence={confidence}");
                if confidence {
                    let actual = f64::from(f32::from_bits(words[1]));
                    assert!((actual - sum).abs() < 1e-5 * sum, "rows={n}, {actual} vs {sum}");
                }
            }
        }
    }
}
