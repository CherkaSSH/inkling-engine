// DFlash2 speculative drafter for Inkling-2-Mini (incoai/Inkling-2-Mini-DFlash2):
// 4-tap target feature concat -> fc + hidden_norm -> context KV of a 5-layer bidirectional block transformer
// with 2-tap grouped dynamic depthwise convs (attention_conv, mlp_conv) -> target LM head top-16 candidates ->
// pairwise candidate path selector (softcap after the correction).
use std::path::Path;
use std::sync::{Arc, LazyLock};

use ash::vk;

use crate::die;
use crate::engine::{Engine, MV_WG, R_ROWS, ToF16Push, XmxPush, lpr_for, mvq_name};
use crate::gguf::{T_Q4_K, T_Q8_0};
use crate::model::{GpuMat, Model, requant_rows_q4k};
use crate::sampler::DsparkDraw;
use crate::shortlist::{DraftHead, DraftRows, GATHER_SHADER};
use crate::st_weights::{SafetensorsFile, StDtype, StTensor, WAlloc};
use crate::util::{as_bytes, bf16_to_f32, now_s};
use crate::vk::{VkBuffer, VkContext, VkPipeline};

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
struct ConcatPush {
    taps: u64,
    out: u64,
    tap_stride: u32,
    n_embd: u32,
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
struct ConvPush {
    x: u64,
    delta: u64,
    base: u64,
    o: u64,
    oq: u64,
    side: u32,
    pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Topk16Push {
    in_val: u64,
    in_idx: u64,
    out_val: u64,
    out_idx: u64,
    n_items: u32,
    n_blocks: u32,
}

#[derive(Clone, Copy, Default)]
struct LayerW {
    attn_norm: u64,
    ffn_norm: u64,
    q_norm: u64,
    k_norm: u64,
    attn_conv_base: u64,
    mlp_conv_base: u64,
    attn_conv_kp: GpuMat,
    mlp_conv_kp: GpuMat,
    qkv: GpuMat,
    /// K/V rows of `qkv` (context KV projection)
    kv: GpuMat,
    wo: GpuMat,
    gate_up: GpuMat,
    down: GpuMat,
}

#[inline]
const fn align256(n: usize) -> usize {
    (n + 255) & !255
}

#[inline]
const fn blob(k: u32) -> u32 {
    k + k / 2
}

static DFLASH_XMX: LazyLock<bool> =
    LazyLock::new(|| std::env::var("INKLING_DFLASH_XMX").as_deref() == Ok("1"));

/// FC consumes the concatenated taps before normalization or KV projection starts.
/// Reuse that storage for the normalized hidden rows followed by the KV output.
pub(crate) struct InjectScratch {
    pub packed: u64,
    pub hidden: u64,
    pub kv: u64,
}

impl InjectScratch {
    pub fn allocate(take: &mut impl FnMut(usize) -> usize, t: usize, taps: usize, ne: usize, kv: usize) -> Self {
        let stride = if Self::use_xmx(t) { 2 * ne } else { blob(ne as u32) as usize };
        let kv_off = align256(t * stride);
        let packed = take((t * taps * stride).max(kv_off + t * kv * 4));
        Self { packed: packed as u64, hidden: take(t * ne * 4) as u64, kv: (packed + kv_off) as u64 }
    }

    pub fn bind(mut self, base: u64) -> Self {
        self.packed += base;
        self.hidden += base;
        self.kv += base;
        self
    }

    pub fn use_xmx(n: usize) -> bool {
        n > 64 && *DFLASH_XMX
    }

    // All supported draft backbones use one weight type for FC and KV and K divisible by 64.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_xmx(
        &self,
        vk: &VkContext,
        cb: vk::CommandBuffer,
        mut pipe: impl FnMut(&str, u32, u32) -> Arc<VkPipeline>,
        fc: &GpuMat,
        norm_shader: &str,
        norm: u64,
        taps: u64,
        tap_stride: u32,
        ntok: u32,
    ) -> Arc<VkPipeline> {
        let ne = fc.m;
        let cp = ConcatPush { taps, out: self.packed, tap_stride, n_embd: ne };
        let concat = pipe("dflash_concat_f16", 0, 16);
        vk.dispatch_bytes(cb, &concat, as_bytes(&cp), ne.div_ceil(512), ntok, fc.k / ne);
        vk.barrier(cb);

        let dense = pipe(match fc.ty {
            T_Q4_K => "mm_dense_Q4_K",
            T_Q8_0 => "mm_dense_Q8_0",
            _ => unreachable!("unsupported draft backbone"),
        }, 256, 8);
        self.project(vk, cb, &dense, fc, ntok, self.hidden);

        let np = ElemNormPush { x: self.hidden, nw: norm, o: self.hidden, ..Default::default() };
        vk.dispatch_bytes(cb, &pipe(norm_shader, 0, 16), as_bytes(&np), ntok, 1, 1);
        vk.barrier(cb);
        let hp = ToF16Push { x: self.hidden, y: self.packed, n8: ntok * (ne / 8), pad: 0 };
        vk.dispatch_bytes(cb, &pipe("to_f16", 256, 16), as_bytes(&hp), hp.n8.div_ceil(256), 1, 1);
        vk.barrier(cb);
        dense
    }

    pub fn project(&self, vk: &VkContext, cb: vk::CommandBuffer, pipe: &VkPipeline, w: &GpuMat, ntok: u32, y: u64) {
        let p = XmxPush {
            wq: w.q, ws: w.s, wh: w.h, x: self.packed, y,
            k: w.k, m: w.m, blk_row: w.blk_row, ntok, xstride: w.k, ystride: w.m,
            ..Default::default()
        };
        vk.dispatch_bytes(cb, pipe, as_bytes(&p), ntok.div_ceil(128), w.m.div_ceil(64), 1);
        vk.barrier(cb);
    }
}

#[test]
fn injection_scratch_separates_live_rows_for_partial_tiles() {
    for (taps, ne, kv) in [(4, 2304, 2048), (5, 2048, 512), (5, 2560, 2048)] {
        for t in [63, 65, 129] {
            let mut end = 0;
            let mut take = |bytes| {
                let start = end;
                end += align256(bytes);
                start
            };
            let s = InjectScratch::allocate(&mut take, t, taps, ne, kv).bind(0);
            let stride = if InjectScratch::use_xmx(t) { 2 * ne } else { 3 * ne / 2 };
            assert!(s.packed + (t * taps * stride) as u64 <= s.hidden);
            assert!(s.packed + (t * stride) as u64 <= s.kv);
            assert!(s.kv + (t * kv * 4) as u64 <= s.hidden);
            assert!(s.hidden + (t * ne * 4) as u64 <= end as u64);
        }
    }
}

pub(crate) fn copy_draft_state(
    vk: &Arc<VkContext>,
    kv: &VkBuffer,
    saved: &mut Vec<Option<VkBuffer>>,
    slot: usize,
    save: bool,
) {
    if save && saved.len() <= slot {
        saved.resize_with(slot + 1, || None);
    }
    let checkpoint = if save {
        saved[slot].get_or_insert_with(|| vk.alloc(kv.size, "dflash checkpoint", false)).buf
    } else {
        saved.get(slot).and_then(Option::as_ref).unwrap_or_else(|| die!("dflash: load_state: empty slot {slot}")).buf
    };
    let (src, dst) = if save { (kv.buf, checkpoint) } else { (checkpoint, kv.buf) };
    let region = vk::BufferCopy { src_offset: 0, dst_offset: 0, size: kv.size as u64 };
    let cb = vk.begin(true);
    vk.barrier_full(cb);
    unsafe { vk.device().cmd_copy_buffer(cb, src, dst, &[region]) };
    vk.barrier_full(cb);
    vk.end(cb);
    vk.submit_wait(cb);
    vk.free_cmd(cb);
}

/// Rows [r0, r0 + rows) of a packed matrix (Q8_0 / Q4_K planes are row-major).
fn row_slice(w: &GpuMat, r0: usize, rows: usize) -> GpuMat {
    let m = w.m as usize;
    GpuMat {
        q: w.q + (r0 * (w.es_q as usize / m)) as u64,
        s: if w.s != 0 { w.s + (r0 * (w.es_s as usize / m)) as u64 } else { 0 },
        m: rows as u32,
        es_q: (rows * (w.es_q as usize / m)) as u64,
        es_s: (rows * (w.es_s as usize / m)) as u64,
        ..*w
    }
}

const CODEBOOK_PRED: &str = "candidate_selector.predecessor_codebook";
const CODEBOOK_SUCC: &str = "candidate_selector.successor_codebook";

pub struct DFlash {
    vk: Arc<VkContext>,
    /// mmap of model.safetensors: the selector codebooks are read from it directly
    st: SafetensorsFile,
    /// owns the packed weights
    _wa: WAlloc,

    n_layer: usize,
    n_embd: usize,
    n_head: usize,
    n_head_kv: usize,
    head_dim: usize,
    n_ff: usize,
    n_vocab: usize,
    swa_window: usize,
    rope_theta: f32,
    softcap: f32,
    selector_rank: usize,
    selector_top_k: usize,
    /// LM head used for drafting only (Q4_K copy of the target's, or the target's own)
    head: GpuMat,
    mask_embd: Vec<f32>,

    fc: GpuMat,
    b_hidden_norm: u64,
    b_output_norm: u64,
    sel_proj: GpuMat,
    layers: Vec<LayerW>,

    /// owns the KV cache memory addressed by k_cache / v_cache
    kv_buf: VkBuffer,
    /// prompt-cache checkpoints (lazily allocated per slot)
    saved: Vec<Option<VkBuffer>>,
    k_cache: Vec<u64>,
    v_cache: Vec<u64>,
    cells: u32,

    act_buf: VkBuffer,
    injection: InjectScratch,
    b_x: u64,
    b_norm: u64,
    b_tmp: u64,
    b_xq: u64,
    b_delta: u64,
    b_qkv: u64,
    b_part: u64,
    b_attnq: u64,
    b_gu: u64,
    b_actq: u64,
    b_hid_q: u64,
    b_base_logits: u64,
    b_topk_val: u64,
    b_topk_idx: u64,
    topk_blocks: u32,
    o_x: usize,

    /// host-visible readback: selector hidden projections [MAX_DRAFT][rank] + GPU top-16 (val, idx)
    read_buf: VkBuffer,
    b_hproj: u64,
    b_top_val: u64,
    b_top_idx: u64,
    o_hproj: usize,
    o_top_val: usize,
    o_top_idx: usize,
    pub t_inject_s: f64,
    pub t_draft_s: f64,
    /// part of t_draft_s spent recording + running the GPU block forward and heads (rest: CPU selector)
    pub t_draft_gpu_s: f64,
    pub n_draft_calls: usize,
    /// adaptive draft length: grows after a fully accepted draft, drops to accepted+2 after a miss
    cap: usize,
    max_cap: usize,
    budget: Option<crate::generate::DraftBudget>,
    /// measured throughput (tokens/s, EMA) of speculative steps and of plain single-token steps
    spec_rate: f64,
    plain_rate: f64,
    spec_samples: usize,
    /// remaining plain steps before drafting resumes (speculation measured slower than plain decode), and the
    /// length of the next such pause (doubles while speculation keeps losing)
    plain_left: usize,
    plain_run: usize,
    /// optional draft-vocabulary shortlist over `head`
    vocab: DraftHead,
}

impl DFlash {
    pub const BLOCK: usize = 8;
    pub const MAX_DRAFT: usize = 7;
    const NSPLIT_MAX: usize = 16;
    const TOP_K: usize = 16;
    /// plain steps measured before the first draft, and plain steps run after speculation lost to plain decoding
    const PLAIN_PROBE: usize = 2;
    const PLAIN_RUN: usize = 32;
    const PLAIN_RUN_MAX: usize = 512;
    /// speculative steps measured before comparing against the plain rate
    const MIN_SPEC_SAMPLES: usize = 4;

    /// `q4`: pack the backbone projections as Q4_K (about half the bytes of Q8_0 per draft step).
    /// `full_head`: draft with the target's own LM head instead of a drafter-only Q4_K copy of it. The copy only
    /// changes the drafted candidates; target verification still uses the untouched `m.output`.
    pub fn new(dir: &str, m: &Model, e: &mut Engine, vk: Arc<VkContext>, q4: bool, full_head: bool, verbose: bool) -> Self {
        let t0 = now_s();
        let dir_p = Path::new(dir);
        let cfg_str = std::fs::read_to_string(dir_p.join("config.json"))
            .unwrap_or_else(|err| die!("dflash: read config.json in {dir}: {err}"));
        let cfg: serde_json::Value =
            serde_json::from_str(&cfg_str).unwrap_or_else(|err| die!("dflash: parse config.json: {err}"));
        let dcfg = cfg.get("dflash_config").unwrap_or_else(|| die!("dflash: config.json missing dflash_config"));
        let geti = |v: &serde_json::Value, k: &str| -> usize {
            v[k].as_u64().unwrap_or_else(|| die!("dflash: config.json missing '{k}'")) as usize
        };

        let n_layer = geti(&cfg, "num_hidden_layers");
        let n_embd = geti(&cfg, "hidden_size");
        let n_head = geti(&cfg, "num_attention_heads");
        let n_head_kv = geti(&cfg, "num_key_value_heads");
        let head_dim = geti(&cfg, "head_dim");
        let n_ff = geti(&cfg, "intermediate_size");
        let swa_window = geti(&cfg, "sliding_window");
        let rope_theta = cfg["rope_parameters"]["rope_theta"].as_f64().unwrap_or(10000.0) as f32;
        let softcap = dcfg["final_logit_softcapping"].as_f64().unwrap_or(0.0) as f32;
        let mask_token_id = geti(dcfg, "mask_token_id") as i32;
        let selector_rank = geti(dcfg, "selector_rank");
        let selector_top_k = geti(dcfg, "selector_top_k");
        let block = geti(dcfg, "block_size");
        let taps: Vec<i64> = dcfg["target_layer_ids"]
            .as_array()
            .map(|a| a.iter().filter_map(|x| x.as_i64()).collect())
            .unwrap_or_default();
        let gcfg = (geti(dcfg, "conv_kernel_size"), geti(dcfg, "conv_group_size"));

        // The shaders hard-code these: dflash_* variants (32 heads, FF 6912), 2-tap/16-wide convs, the engine's
        // four taps (visits 5, 23, 41 and the final norm), and the softcap-after-correction selector.
        let mode = dcfg["selector_softcap_mode"].as_str().unwrap_or("");
        if n_embd != m.hp.n_embd
            || n_embd != 2304
            || n_head != 32
            || n_head_kv != 8
            || head_dim != 128
            || n_ff != 6912
            || block != Self::BLOCK
            || gcfg != (2, 16)
            || taps != [5, 23, 41, 48]
            || mode != "after_correction"
            || selector_top_k != Self::TOP_K
        {
            die!(
                "dflash: unsupported config (embd {n_embd}, heads {n_head}/{n_head_kv}x{head_dim}, ff {n_ff}, block {block}, \
                 conv {gcfg:?}, taps {taps:?}, softcap mode '{mode}', top_k {selector_top_k})"
            );
        }
        if cfg["vocab_size"].as_u64() != Some(m.hp.n_vocab_padded as u64) {
            die!("dflash: drafter vocab {:?} does not match the target ({})", cfg["vocab_size"], m.hp.n_vocab_padded);
        }

        let st = SafetensorsFile::open(&dir_p.join("model.safetensors").to_string_lossy());
        for cb in [CODEBOOK_PRED, CODEBOOK_SUCC] {
            let t = st.get(cb);
            if t.dtype != StDtype::Bf16 || t.shape != [m.hp.n_vocab_padded as i64, selector_rank as i64] {
                die!("dflash: unexpected {cb} ({:?})", t.shape);
            }
        }

        let mut mask_embd = vec![0.0f32; n_embd];
        m.embed(mask_token_id, &mut mask_embd);

        // ---- weights --------------------------------------------------------------------------------------
        let mat_bytes = |rows: usize, cols: usize| -> usize {
            if q4 && cols.is_multiple_of(256) {
                align256(rows * (cols / 256) * 144)
            } else {
                align256(rows * cols) + align256(rows * (cols / 32) * 2)
            }
        };
        let q8_bytes = |rows: usize, cols: usize| align256(rows * cols) + align256(rows * (cols / 32) * 2);
        let f32_bytes = |n: usize| align256(n * 4);
        let qkv_rows = (n_head + 2 * n_head_kv) * head_dim;
        let mut w_cap = mat_bytes(n_embd, 4 * n_embd) + 2 * f32_bytes(n_embd) + q8_bytes(selector_rank, n_embd);
        w_cap += n_layer
            * (2 * f32_bytes(n_embd)
                + 2 * f32_bytes(head_dim)
                + 2 * f32_bytes(4 * n_embd)
                + 2 * mat_bytes(4 * (n_embd / 16), n_embd)
                + mat_bytes(qkv_rows, n_embd)
                + mat_bytes(n_embd, n_head * head_dim)
                + mat_bytes(2 * n_ff, n_embd)
                + mat_bytes(n_embd, n_ff));
        let n_vocab = m.hp.n_vocab;
        let out_t = m.file.tensor("output.weight");
        let fast_head = !full_head && m.output.ty != T_Q4_K && n_embd.is_multiple_of(256);
        let head_bytes = n_vocab * (n_embd / 256) * 144;
        if fast_head {
            w_cap += align256(head_bytes);
        }
        let mut wa = WAlloc { buf: vk.alloc(w_cap, "dflash weights", false), used: 0 };
        // unpadded vocabulary only: the padded rows sit at the end and would spill into the next slot
        let head = if fast_head {
            let (addr, host) = wa.alloc(head_bytes);
            requant_rows_q4k(&m.file, out_t, n_vocab, host.0);
            GpuMat { ty: T_Q4_K, q: addr, k: n_embd as u32, m: n_vocab as u32, blk_row: (n_embd / 256) as u32, ..Default::default() }
        } else {
            GpuMat { m: n_vocab as u32, ..m.output }
        };

        let vec_f32 = |wa: &mut WAlloc, name: &str, n: usize| -> u64 {
            let t = st.get(name);
            if t.nelements() as usize != n {
                die!("dflash: {name} has {} elements, expected {n}", t.nelements());
            }
            wa.upload_f32(&t)
        };
        let mat = |wa: &mut WAlloc, names: &[String]| -> GpuMat {
            let parts: Vec<StTensor> = names.iter().map(|n| st.get(n)).collect();
            wa.upload_bb(&parts, q4)
        };

        let fc = mat(&mut wa, &["fc.weight".into()]);
        if fc.m as usize != n_embd || fc.k as usize != 4 * n_embd {
            die!("dflash: unexpected fc shape {}x{}", fc.m, fc.k);
        }
        let b_hidden_norm = vec_f32(&mut wa, "hidden_norm.weight", n_embd);
        let b_output_norm = vec_f32(&mut wa, "norm.weight", n_embd);
        let sel_proj = wa.upload_q8(&[st.get("candidate_selector.hidden_projection.weight")]);
        let mut layers = Vec::with_capacity(n_layer);
        for l in 0..n_layer {
            let p = format!("layers.{l}");
            let qkv = mat(
                &mut wa,
                &[
                    format!("{p}.self_attn.q_proj.weight"),
                    format!("{p}.self_attn.k_proj.weight"),
                    format!("{p}.self_attn.v_proj.weight"),
                ],
            );
            if qkv.m as usize != qkv_rows || qkv.k as usize != n_embd {
                die!("dflash: unexpected QKV shape {}x{}", qkv.m, qkv.k);
            }
            let kv = row_slice(&qkv, n_head * head_dim, 2 * n_head_kv * head_dim);
            layers.push(LayerW {
                attn_norm: vec_f32(&mut wa, &format!("{p}.input_layernorm.weight"), n_embd),
                ffn_norm: vec_f32(&mut wa, &format!("{p}.post_attention_layernorm.weight"), n_embd),
                q_norm: vec_f32(&mut wa, &format!("{p}.self_attn.q_norm.weight"), head_dim),
                k_norm: vec_f32(&mut wa, &format!("{p}.self_attn.k_norm.weight"), head_dim),
                attn_conv_base: vec_f32(&mut wa, &format!("{p}.attention_conv.base_kernel"), 4 * n_embd),
                mlp_conv_base: vec_f32(&mut wa, &format!("{p}.mlp_conv.base_kernel"), 4 * n_embd),
                attn_conv_kp: mat(&mut wa, &[format!("{p}.attention_conv.kernel_projection.weight")]),
                mlp_conv_kp: mat(&mut wa, &[format!("{p}.mlp_conv.kernel_projection.weight")]),
                qkv,
                kv,
                wo: mat(&mut wa, &[format!("{p}.self_attn.o_proj.weight")]),
                gate_up: mat(&mut wa, &[format!("{p}.mlp.gate_proj.weight"), format!("{p}.mlp.up_proj.weight")]),
                down: mat(&mut wa, &[format!("{p}.mlp.down_proj.weight")]),
            });
        }

        // ---- KV cache: every layer is sliding-window (window + one prefill chunk of headroom) ----------------
        let cells = (swa_window + e.max_t).min(e.n_ctx.max(1));
        let kv_layer = align256(cells * n_head_kv * head_dim * 2);
        let kv_total = n_layer * 2 * kv_layer;
        let kv_buf = vk.alloc(kv_total, "dflash kv", false);
        let k_cache: Vec<u64> = (0..n_layer).map(|l| kv_buf.addr + (l * 2 * kv_layer) as u64).collect();
        let v_cache: Vec<u64> = (0..n_layer).map(|l| kv_buf.addr + ((l * 2 + 1) * kv_layer) as u64).collect();

        // ---- scratch activations ----------------------------------------------------------------------------
        let t = e.max_t;
        let bl = Self::BLOCK;
        let be = blob(n_embd as u32) as usize;
        let mut off = 0usize;
        let mut take = |bytes: usize| -> usize {
            let o = off;
            off += align256(bytes);
            o
        };
        let injection = InjectScratch::allocate(&mut take, t, 4, n_embd, 2 * n_head_kv * head_dim);
        let o_x = take(bl * n_embd * 4);
        let o_norm = take(bl * n_embd * 4);
        let o_tmp = take(bl * n_embd * 4);
        let o_xq = take(bl * be);
        let o_delta = take(bl * 4 * (n_embd / 16) * 4);
        let o_qkv = take(bl * qkv_rows * 4);
        let o_part = take(bl * n_head * Self::NSPLIT_MAX * 130 * 4);
        let o_attnq = take(bl * blob((n_head * head_dim) as u32) as usize);
        let o_gu = take(bl * 2 * n_ff * 4);
        let o_actq = take(bl * blob(n_ff as u32) as usize);
        let o_hid_q = take(bl * be);
        let topk_blocks = n_vocab.div_ceil(4096);
        let o_base_logits = take(Self::MAX_DRAFT * n_vocab * 4);
        let o_topk_val = take(Self::MAX_DRAFT * topk_blocks * Self::TOP_K * 4);
        let o_topk_idx = take(Self::MAX_DRAFT * topk_blocks * Self::TOP_K * 4);
        let act_buf = vk.alloc(off, "dflash act", false);
        let at = |o: usize| act_buf.addr + o as u64;

        let o_hproj = 0usize;
        let o_top_val = align256(Self::MAX_DRAFT * selector_rank * 4);
        let o_top_idx = o_top_val + align256(Self::MAX_DRAFT * Self::TOP_K * 4);
        let read_buf =
            vk.alloc(o_top_idx + align256(Self::MAX_DRAFT * Self::TOP_K * 4), "dflash readback", true);

        e.enable_taps();

        if verbose {
            eprintln!(
                "dflash: {n_layer} layers ({}, {} draft head), weights {:.0} MiB, kv {:.0} MiB, act {:.0} MiB, ready in {:.2} s",
                if q4 { "Q4_K" } else { "Q8_0" },
                if fast_head { "Q4_K" } else { "target" },
                wa.used as f64 / 1048576.0,
                kv_total as f64 / 1048576.0,
                (act_buf.size + read_buf.size) as f64 / 1048576.0,
                now_s() - t0
            );
        }

        Self {
            vk: Arc::clone(&vk),
            st,
            _wa: wa,
            n_layer,
            n_embd,
            n_head,
            n_head_kv,
            head_dim,
            n_ff,
            n_vocab,
            swa_window,
            rope_theta,
            softcap,
            selector_rank,
            selector_top_k,
            mask_embd,
            fc,
            head,
            b_hidden_norm,
            b_output_norm,
            sel_proj,
            layers,
            kv_buf,
            saved: Vec::new(),
            k_cache,
            v_cache,
            cells: cells as u32,
            injection: injection.bind(act_buf.addr),
            b_x: at(o_x),
            b_norm: at(o_norm),
            b_tmp: at(o_tmp),
            b_xq: at(o_xq),
            b_delta: at(o_delta),
            b_qkv: at(o_qkv),
            b_part: at(o_part),
            b_attnq: at(o_attnq),
            b_gu: at(o_gu),
            b_actq: at(o_actq),
            b_hid_q: at(o_hid_q),
            b_base_logits: at(o_base_logits),
            b_topk_val: at(o_topk_val),
            b_topk_idx: at(o_topk_idx),
            topk_blocks: topk_blocks as u32,
            o_x,
            act_buf,
            b_hproj: read_buf.addr + o_hproj as u64,
            b_top_val: read_buf.addr + o_top_val as u64,
            b_top_idx: read_buf.addr + o_top_idx as u64,
            o_hproj,
            o_top_val,
            o_top_idx,
            read_buf,
            t_inject_s: 0.0,
            t_draft_s: 0.0,
            t_draft_gpu_s: 0.0,
            n_draft_calls: 0,
            cap: Self::MAX_DRAFT,
            max_cap: Self::MAX_DRAFT,
            budget: None,
            spec_rate: 0.0,
            plain_rate: 0.0,
            spec_samples: 0,
            plain_left: Self::PLAIN_PROBE,
            plain_run: Self::PLAIN_RUN,
            vocab: DraftHead::new(head, n_vocab),
        }
    }

    /// Upper bound for the adaptive draft length (1..=MAX_DRAFT).
    pub fn set_max_draft(&mut self, n: usize) {
        self.max_cap = n.clamp(1, Self::MAX_DRAFT);
        self.cap = self.max_cap;
    }

    pub fn set_draft_auto(&mut self, enabled: bool) {
        self.budget = enabled.then(|| crate::generate::DraftBudget::new(self.max_cap));
    }

    /// Reset adaptive length / throughput-fallback state for a fresh request.
    pub fn reset_adaptive(&mut self) {
        self.cap = self.max_cap;
        self.spec_rate = 0.0;
        self.plain_rate = 0.0;
        self.spec_samples = 0;
        self.plain_left = Self::PLAIN_PROBE;
        self.plain_run = Self::PLAIN_RUN;
    }

    /// Reset adaptive state and timing counters (e.g. after warmup).
    pub fn reset(&mut self) {
        self.reset_adaptive();
        self.t_inject_s = 0.0;
        self.t_draft_s = 0.0;
        self.t_draft_gpu_s = 0.0;
        self.n_draft_calls = 0;
    }

    pub fn state_bytes(&self) -> usize {
        self.kv_buf.size
    }

    pub fn save_state(&mut self, slot: usize) {
        copy_draft_state(&self.vk, &self.kv_buf, &mut self.saved, slot, true);
    }

    pub fn load_state(&mut self, slot: usize) {
        copy_draft_state(&self.vk, &self.kv_buf, &mut self.saved, slot, false);
    }

    /// Draft length for the next step, at most `limit`; 0 = run a plain single-token step.
    pub fn draft_len(&self, limit: usize) -> usize {
        if self.plain_left > 0 { 0 } else { self.cap.min(limit) }
    }

    /// Feed back a speculative step that took `dt` seconds: `n_acc` of `n_draft` drafted tokens were accepted.
    /// When speculation runs slower than plain decoding (prose on a fast target), drafting pauses for a run of
    /// plain steps that doubles while speculation keeps losing, then probes again.
    pub fn record(&mut self, n_draft: usize, n_acc: usize, dt: f64) {
        let next = if n_acc == n_draft { self.cap + 1 } else { n_acc + 2 };
        self.cap = next.min(self.max_cap);
        if let Some(budget) = &mut self.budget {
            self.cap = budget.next(n_draft, n_acc, dt, self.cap);
        }
        let rate = (n_acc + 1) as f64 / dt.max(1e-6);
        self.spec_rate = if self.spec_samples == 0 { rate } else { 0.75 * self.spec_rate + 0.25 * rate };
        self.spec_samples += 1;
        if self.spec_samples < Self::MIN_SPEC_SAMPLES || self.plain_rate == 0.0 {
            return;
        }
        if self.spec_rate < self.plain_rate {
            self.plain_left = self.plain_run;
            self.plain_run = (2 * self.plain_run).min(Self::PLAIN_RUN_MAX);
            self.spec_samples = 0;
            self.cap = self.max_cap;
        } else if self.spec_samples == Self::MIN_SPEC_SAMPLES {
            self.plain_run = Self::PLAIN_RUN;
        }
    }

    /// Feed back a plain single-token step that took `dt` seconds (context still injected).
    pub fn record_plain(&mut self, dt: f64) {
        let rate = 1.0 / dt.max(1e-6);
        self.plain_rate = if self.plain_rate == 0.0 { rate } else { 0.75 * self.plain_rate + 0.25 * rate };
        self.plain_left = self.plain_left.saturating_sub(1);
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch<T: Copy>(&self, cb: vk::CommandBuffer, pipe: &VkPipeline, pc: &T, gx: u32, gy: u32, gz: u32, bar: bool) {
        let mut buf = [0u8; 192];
        let src = as_bytes(pc);
        let n = src.len().min(buf.len());
        buf[..n].copy_from_slice(&src[..n]);
        self.vk.dispatch_bytes(cb, pipe, &buf, gx, gy, gz);
        if bar {
            self.vk.barrier(cb);
        }
    }

    /// y[t][0..rows] = W . xq[t] for `ntok` int8 activation blobs (DP4A matvec; the kernel loops over tokens).
    #[allow(clippy::too_many_arguments)]
    fn mvq_run(
        &self,
        e: &mut Engine,
        cb: vk::CommandBuffer,
        w: &GpuMat,
        xq: u64,
        xstride: u32,
        y: u64,
        ystride: u32,
        ntok: usize,
        bar: bool,
    ) {
        let mut p = MvPush {
            wq: w.q,
            ws: w.s,
            wh: w.h,
            x0: xq,
            x1: xq,
            x2: xq,
            y,
            k: w.k,
            m: w.m,
            xstride,
            ystride,
            blk_row: w.blk_row,
            ntok: ntok as u32,
            ..Default::default()
        };
        p.b1 = p.m;
        p.b2 = p.m;
        let r = if ntok == 1 { R_ROWS } else { 1 };
        // Q8_0 down (K = n_ff) and wo (K = n_head * head_dim) over the block: 16 lanes per row, one row per lane
        // group, measured 0.7-0.8 ms per draft step faster than the engine default (lpr 8; opt/PLAN.md mvq sweep)
        let wide = ntok > 1 && w.ty == T_Q8_0 && (w.k as usize == self.n_ff || w.k as usize == self.n_head * self.head_dim);
        let (wg, lpr, r) = if wide {
            (if w.k as usize == self.n_ff { 128 } else { MV_WG }, 16, 1)
        } else {
            (MV_WG, lpr_for(w.ty, w.k), r)
        };
        let rows = wg / lpr * r;
        let name = mvq_name(w.ty, if ntok == 1 { 1 } else { Engine::NT }, 0, lpr, r);
        let pipe = e.pipe(&name, wg, 16, &[]);
        self.dispatch(cb, &pipe, &p, p.m.div_ceil(rows), 1, 1, bar);
    }

    fn submit(&self, cb: vk::CommandBuffer) {
        self.vk.end(cb);
        self.vk.submit_wait(cb);
        self.vk.free_cmd(cb);
    }

    fn record_inject(&self, e: &mut Engine, cb: vk::CommandBuffer, taps_addr: u64, tap_stride: u32, pos0: i32, n: i32) {
        let nu = n as u32;
        let ne = self.n_embd as u32;
        let s = &self.injection;
        let dense = if InjectScratch::use_xmx(n as usize) {
            Some(s.prepare_xmx(
                &self.vk, cb, |name, wg, sg| e.pipe(name, wg, sg, &[]),
                &self.fc, "dspark_elem_norm", self.b_hidden_norm, taps_addr, tap_stride, nu,
            ))
        } else {
            let cp = ConcatPush { taps: taps_addr, out: s.packed, tap_stride, n_embd: ne };
            let pipe = e.pipe("dflash_concat_q8", 0, 32, &[]);
            self.dispatch(cb, &pipe, &cp, 4 * ne / 256, nu, 1, true);
            self.mvq_run(e, cb, &self.fc, s.packed, blob(4 * ne), s.hidden, ne, n as usize, true);
            let np = ElemNormPush { x: s.hidden, nw: self.b_hidden_norm, oq: s.packed, ..Default::default() };
            let pipe = e.pipe("dspark_elem_norm", 0, 16, &[]);
            self.dispatch(cb, &pipe, &np, nu, 1, 1, true);
            None
        };

        let kv_dim = (2 * self.n_head_kv * self.head_dim) as u32;
        for l in 0..self.n_layer {
            let lw = self.layers[l];
            if let Some(pipe) = &dense {
                s.project(&self.vk, cb, pipe, &lw.kv, nu, s.kv);
            } else {
                self.mvq_run(e, cb, &lw.kv, s.packed, blob(ne), s.kv, kv_dim, n as usize, true);
            }
            let ksp = KvStorePush {
                kv: s.kv,
                knorm: lw.k_norm,
                kc: self.k_cache[l],
                vc: self.v_cache[l],
                pos0: pos0 as u32,
                cells: self.cells,
                rope_theta: self.rope_theta,
                pad0: 0,
            };
            let pipe = e.pipe("dspark_kv_store", 0, 16, &[]);
            self.dispatch(cb, &pipe, &ksp, nu, self.n_head_kv as u32, 1, true);
        }
    }

    /// The draft attention ring only needs the final window at a prompt checkpoint.
    pub fn inject_prefill(&mut self, e: &mut Engine, p0: usize, n: usize, end: usize) {
        if crate::generate::draft_chunk_visible(p0 + n, end, self.swa_window) {
            self.inject(e, e.taps_addr(), e.tap_stride(), p0 as i32, n as i32);
        }
    }

    /// Inject target feature taps for `n` committed tokens at positions `[pos0, pos0 + n)`.
    pub fn inject(&mut self, e: &mut Engine, taps_addr: u64, tap_stride: u32, pos0: i32, n: i32) {
        if n <= 0 {
            return;
        }
        if n as usize > e.max_t {
            die!("dflash::inject: n={n} > max_t {}", e.max_t);
        }
        let t0 = now_s();
        let cb = self.vk.begin(true);
        self.record_inject(e, cb, taps_addr, tap_stride, pos0, n);
        self.submit(cb);
        self.t_inject_s += now_s() - t0;
    }

    /// Draft `n_draft` (1..=7) tokens after `anchor`, which sits at position `pos0` (context [0, pos0) injected).
    /// `temp <= 0` walks the selector argmax; otherwise samples each step with `uniforms` and records the
    /// candidate distribution in `out_draws` for the rejection-sampling verify.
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
        self.inject_and_draft(m, e, None, anchor, pos0, n_draft, temp, uniforms, out_toks, out_draws);
    }

    /// Optionally inject committed target taps `(taps_addr, tap_stride, inj_pos0, inj_n)` and immediately draft
    /// `n_draft` tokens in one GPU submission.
    #[allow(clippy::too_many_arguments)]
    pub fn inject_and_draft(
        &mut self,
        m: &Model,
        e: &mut Engine,
        pending_inj: Option<(u64, u32, i32, i32)>,
        anchor: i32,
        pos0: i32,
        n_draft: i32,
        temp: f32,
        uniforms: Option<&[f32]>,
        out_toks: &mut Vec<i32>,
        out_draws: Option<&mut Vec<DsparkDraw>>,
    ) {
        if n_draft < 1 || n_draft as usize > Self::MAX_DRAFT {
            die!("dflash::draft: n_draft={n_draft} out of range [1..{}]", Self::MAX_DRAFT);
        }
        let t0 = now_s();
        let nd = n_draft as usize;
        let n_embd = self.n_embd;
        let ne = n_embd as u32;
        let bl = Self::BLOCK as u32;
        let be = blob(ne);

        // block input: slot 0 = embed(anchor), slots 1..7 = mask token embedding (both with the target tok_norm)
        {
            // SAFETY: act_buf is host-mapped; o_x holds BLOCK * n_embd f32 and the GPU is idle between submits
            let h_x = unsafe {
                std::slice::from_raw_parts_mut(self.act_buf.host.add(self.o_x) as *mut f32, Self::BLOCK * n_embd)
            };
            m.embed(anchor, &mut h_x[..n_embd]);
            for s in 1..Self::BLOCK {
                h_x[s * n_embd..(s + 1) * n_embd].copy_from_slice(&self.mask_embd);
            }
        }

        // draft-vocabulary shortlist: compact head rows (stale rows refreshed first in this submission)
        let short = self.vocab.prepare(&self.vk);
        let cb = self.vk.begin(true);
        if let Some(DraftRows { gather: Some(g), gather_groups, .. }) = short {
            let pipe = e.pipe(GATHER_SHADER, 0, 16, &[]);
            self.dispatch(cb, &pipe, &g, gather_groups, 1, 1, true);
        }
        if let Some((taps_addr, tap_stride, inj_pos0, inj_n)) = pending_inj
            && inj_n > 0
        {
            if inj_n as usize > e.max_t {
                die!("dflash::inject: n={inj_n} > max_t {}", e.max_t);
            }
            self.record_inject(e, cb, taps_addr, tap_stride, inj_pos0, inj_n);
        }
        let q_dim = (self.n_head * self.head_dim) as u32;
        let qkv_dim = q_dim + (2 * self.n_head_kv * self.head_dim) as u32;
        let kp_dim = 4 * ne / 16;
        let gu_dim = (2 * self.n_ff) as u32;
        let p0u = pos0 as u32;
        let win = self.swa_window as u32;
        let nctx = p0u - p0u.saturating_sub(win);
        let nsplit = (Self::NSPLIT_MAX as u32).min(nctx.div_ceil(128).max(1));
        let conv = |x: u64, delta: u64, base: u64, o: u64, oq: u64, side: u32| ConvPush { x, delta, base, o, oq, side, pad0: 0 };

        for l in 0..self.n_layer {
            let lw = self.layers[l];

            // residual add of the previous layer's MLP output + input_layernorm
            let np0 = ElemNormPush {
                x: self.b_x,
                add: if l == 0 { 0 } else { self.b_tmp },
                nw: lw.attn_norm,
                o: self.b_norm,
                oq: self.b_xq,
                ..Default::default()
            };
            let pipe = e.pipe("dspark_elem_norm", 0, 16, &[]);
            self.dispatch(cb, &pipe, &np0, bl, 1, 1, true);

            // attention_conv.prepare: kernel deltas from the normed input, then the input-side conv
            self.mvq_run(e, cb, &lw.attn_conv_kp, self.b_xq, be, self.b_delta, kp_dim, Self::BLOCK, true);
            let pipe = e.pipe("dflash_conv", 0, 16, &[]);
            let c = conv(self.b_norm, self.b_delta, lw.attn_conv_base, 0, self.b_xq, 0);
            self.dispatch(cb, &pipe, &c, bl, 1, 1, true);

            // QKV -> q/k norm + RoPE -> bidirectional attention over context + block -> o_proj
            self.mvq_run(e, cb, &lw.qkv, self.b_xq, be, self.b_qkv, qkv_dim, Self::BLOCK, true);
            let rp = QkRopePush {
                qkv: self.b_qkv,
                qnorm: lw.q_norm,
                knorm: lw.k_norm,
                pos0: p0u,
                rope_theta: self.rope_theta,
            };
            let pipe = e.pipe("dflash_qk_rope", 0, 16, &[]);
            self.dispatch(cb, &pipe, &rp, bl, (self.n_head + self.n_head_kv) as u32, 1, true);
            let ap = AttnPush {
                qkv: self.b_qkv,
                kc: self.k_cache[l],
                vc: self.v_cache[l],
                part: self.b_part,
                pos0: p0u,
                cells: self.cells,
                window: win,
                nsplit,
                scale: 1.0 / (self.head_dim as f32).sqrt(),
                pad0: 0,
            };
            let pipe = e.pipe("dflash_attn", 0, 16, &[]);
            self.dispatch(cb, &pipe, &ap, self.n_head_kv as u32, nsplit, 1, true);
            let combp = CombPush { part: self.b_part, outq: self.b_attnq, nsplit, pad0: 0 };
            let pipe = e.pipe("dflash_attn_combine", 0, 32, &[]);
            self.dispatch(cb, &pipe, &combp, self.n_head as u32, bl, 1, true);
            self.mvq_run(e, cb, &lw.wo, self.b_attnq, blob(q_dim), self.b_norm, ne, Self::BLOCK, true);

            // attention_conv.finish, residual add + post_attention_layernorm
            let pipe = e.pipe("dflash_conv", 0, 16, &[]);
            let c = conv(self.b_norm, self.b_delta, lw.attn_conv_base, self.b_tmp, 0, 1);
            self.dispatch(cb, &pipe, &c, bl, 1, 1, true);
            let np1 =
                ElemNormPush { x: self.b_x, add: self.b_tmp, nw: lw.ffn_norm, o: self.b_norm, oq: self.b_xq, ..Default::default() };
            let pipe = e.pipe("dspark_elem_norm", 0, 16, &[]);
            self.dispatch(cb, &pipe, &np1, bl, 1, 1, true);

            // mlp_conv.prepare -> SwiGLU MLP -> mlp_conv.finish (into b_tmp, added by the next norm)
            self.mvq_run(e, cb, &lw.mlp_conv_kp, self.b_xq, be, self.b_delta, kp_dim, Self::BLOCK, true);
            let pipe = e.pipe("dflash_conv", 0, 16, &[]);
            let c = conv(self.b_norm, self.b_delta, lw.mlp_conv_base, 0, self.b_xq, 0);
            self.dispatch(cb, &pipe, &c, bl, 1, 1, true);
            self.mvq_run(e, cb, &lw.gate_up, self.b_xq, be, self.b_gu, gu_dim, Self::BLOCK, true);
            let sp = ElemSwigluPush { gu: self.b_gu, oq: self.b_actq };
            let pipe = e.pipe("dflash_elem_swiglu", 0, 32, &[]);
            self.dispatch(cb, &pipe, &sp, (self.n_ff / 256) as u32, bl, 1, true);
            self.mvq_run(e, cb, &lw.down, self.b_actq, blob(self.n_ff as u32), self.b_norm, ne, Self::BLOCK, true);
            let pipe = e.pipe("dflash_conv", 0, 16, &[]);
            let c = conv(self.b_norm, self.b_delta, lw.mlp_conv_base, self.b_tmp, 0, 1);
            self.dispatch(cb, &pipe, &c, bl, 1, 1, true);
        }

        // final residual add + norm on the draft slots 1..=nd, then the selector hidden projection and the target
        // LM head (raw logits: the softcap comes after the selector correction)
        let npf = ElemNormPush { x: self.b_x, add: self.b_tmp, nw: self.b_output_norm, oq: self.b_hid_q, x_off: 1, ..Default::default() };
        let pipe = e.pipe("dspark_elem_norm", 0, 16, &[]);
        self.dispatch(cb, &pipe, &npf, nd as u32, 1, 1, true);
        let sel = self.sel_proj;
        self.mvq_run(e, cb, &sel, self.b_hid_q, be, self.b_hproj, self.selector_rank as u32, nd, false);
        let (head, n_rows) = short.map_or((self.head, self.n_vocab as u32), |s| (s.head, s.rows));
        let topk_blocks = short.map_or(self.topk_blocks, |s| s.rows.div_ceil(4096));
        self.mvq_run(e, cb, &head, self.b_hid_q, be, self.b_base_logits, n_rows, nd, true);
        let tk0 = Topk16Push {
            in_val: self.b_base_logits,
            in_idx: 0,
            out_val: self.b_topk_val,
            out_idx: self.b_topk_idx,
            n_items: n_rows,
            n_blocks: topk_blocks,
        };
        let pipe = e.pipe("dflash_topk16_p0", 0, 16, &[]);
        self.dispatch(cb, &pipe, &tk0, topk_blocks, nd as u32, 1, true);
        let tk1 = Topk16Push {
            in_val: self.b_topk_val,
            in_idx: self.b_topk_idx,
            out_val: self.b_top_val,
            out_idx: self.b_top_idx,
            n_items: topk_blocks * Self::TOP_K as u32,
            n_blocks: topk_blocks,
        };
        let pipe = e.pipe("dflash_topk16_p1", 0, 16, &[]);
        self.dispatch(cb, &pipe, &tk1, 1, nd as u32, 1, false);
        self.submit(cb);
        self.t_draft_gpu_s += now_s() - t0;

        // CPU: walk the selector path over GPU-extracted top-16 candidates per slot
        let k = self.selector_top_k;
        let rank = self.selector_rank;
        // SAFETY: read_buf is host-visible and the GPU has finished; regions sized in new()
        let h_proj = unsafe { std::slice::from_raw_parts(self.read_buf.host.add(self.o_hproj) as *const f32, nd * rank) };
        let top_val = unsafe {
            std::slice::from_raw_parts(self.read_buf.host.add(self.o_top_val) as *const f32, nd * Self::TOP_K)
        };
        let top_idx = unsafe {
            std::slice::from_raw_parts(self.read_buf.host.add(self.o_top_idx) as *const u32, nd * Self::TOP_K)
        };
        let pred = self.st.get(CODEBOOK_PRED).data;
        let succ = self.st.get(CODEBOOK_SUCC).data;
        let row = |cb: &[u8], tok: u32, r: usize| -> f32 {
            let o = (tok as usize * rank + r) * 2;
            bf16_to_f32(u16::from_le_bytes([cb[o], cb[o + 1]]))
        };

        out_toks.clear();
        let mut draws_out = out_draws;
        if let Some(d) = draws_out.as_deref_mut() {
            d.clear();
        }
        let mut prev_tok = anchor as u32;
        let mut ph = vec![0.0f32; rank];
        for slot in 0..nd {
            let tvals = &top_val[slot * Self::TOP_K..(slot + 1) * Self::TOP_K];
            // candidates as vocabulary IDs (shortlist rows map back before the selector)
            let mut tidxs = [0u32; Self::TOP_K];
            tidxs.copy_from_slice(&top_idx[slot * Self::TOP_K..(slot + 1) * Self::TOP_K]);
            if short.is_some() {
                for t in &mut tidxs {
                    *t = self.vocab.token(*t);
                }
            }

            // score[c] = softcap(unary[c] + <A[prev] * P h, B[cand c]>)
            let hp = &h_proj[slot * rank..(slot + 1) * rank];
            for (r, v) in ph.iter_mut().enumerate() {
                *v = row(pred, prev_tok, r) * hp[r];
            }
            let mut scores = [0.0f32; Self::TOP_K];
            for (c, sc) in scores.iter_mut().enumerate().take(k) {
                let dot: f32 = ph.iter().enumerate().map(|(r, &v)| v * row(succ, tidxs[c], r)).sum();
                let s = tvals[c] + dot;
                *sc = if self.softcap > 0.0 { self.softcap * (s / self.softcap).tanh() } else { s };
            }
            let mut probs = [0.0f32; Self::TOP_K];
            let chosen = if temp <= 0.0 {
                let best = (1..k).fold(0, |b, c| if scores[c] > scores[b] { c } else { b });
                probs[best] = 1.0;
                best
            } else {
                let inv_t = 1.0 / temp;
                let mx = scores[..k].iter().fold(f32::NEG_INFINITY, |a, &s| a.max(s * inv_t));
                let mut sum = 0.0f32;
                for (p, &s) in probs.iter_mut().zip(&scores).take(k) {
                    *p = (s * inv_t - mx).exp();
                    sum += *p;
                }
                for p in &mut probs[..k] {
                    *p /= sum;
                }
                let u = uniforms.map_or(0.5, |us| us[slot]);
                let mut acc = 0.0f32;
                let mut pick = k - 1;
                for (c, &p) in probs[..k].iter().enumerate() {
                    acc += p;
                    if u < acc {
                        pick = c;
                        break;
                    }
                }
                pick
            };
            if let Some(d) = draws_out.as_deref_mut() {
                let mut dr = DsparkDraw { k: k as u32, ..Default::default() };
                dr.ids[..k].copy_from_slice(&tidxs[..k]);
                dr.probs[..k].copy_from_slice(&probs[..k]);
                d.push(dr);
            }
            prev_tok = tidxs[chosen];
            out_toks.push(prev_tok as i32);
        }

        self.t_draft_s += now_s() - t0;
        self.n_draft_calls += 1;
    }
}

/// Draft-vocabulary shortlist (see `crate::shortlist`): drafts project onto at most `limit` rows of the draft
/// head; the target still verifies with its full head.
impl DFlash {
    /// Call at prompt start: `limit` rows (0 = full head, no per-step overhead), refilled from `prompt`.
    pub fn set_draft_vocab(&mut self, limit: usize, prompt: &[i32]) {
        self.vocab.set(limit, prompt);
    }

    /// Call with every committed token after the prompt (coverage guard, frequency prior, row inserts).
    pub fn observe_tokens(&mut self, tokens: &[i32]) {
        self.vocab.observe(tokens);
    }

    /// Add a tokenized corpus to the frequency prior (any time; takes effect at the next `set_draft_vocab`).
    pub fn seed_draft_vocab(&mut self, tokens: &[i32]) {
        self.vocab.seed(tokens);
    }

    /// One-line shortlist state for logs.
    pub fn draft_vocab_status(&self) -> String {
        self.vocab.status()
    }
}
