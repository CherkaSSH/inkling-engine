//! DFlash 2 speculative drafter for `qwen4exp` (`incoai/Qwen3.8-Flash-Next-DFlash2` and `RadixArk/Qwen4-35B-A3B-Dflash2`):
//! 5-tap HC-averaged target feature concat -> fc + hidden_norm -> context KV of a 5-layer (bidirectional or causal)
//! block transformer with 2-tap grouped dynamic depthwise convs -> target LM head top-16 candidates -> pairwise selector.
use std::path::Path;
use std::sync::Arc;

use ash::vk;

use crate::dflash::{InjectScratch, copy_draft_state};
use crate::die;
use crate::engine::{MV_WG, R_ROWS, lpr_for, mvq_name};
use crate::gguf::T_Q8_0;
use crate::model::GpuMat;
use crate::qwen4::engine::Q4Engine;
use crate::qwen4::model::Q4Model;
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
struct ConcatQ8Push {
    taps: u64,
    outq: u64,
    tap_stride: u32,
    pad0: u32,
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

fn row_slice(w: &GpuMat, r0: usize, rows: usize) -> GpuMat {
    let mut s = *w;
    s.m = rows as u32;
    if w.ty == T_Q8_0 {
        s.q += (r0 * w.k as usize) as u64;
        s.s += (r0 * (w.k as usize / 32) * 2) as u64;
    } else {
        s.q += (r0 * w.blk_row as usize * 144) as u64;
    }
    s
}

const CODEBOOK_PRED: &str = "candidate_selector.predecessor_codebook";
const CODEBOOK_SUCC: &str = "candidate_selector.successor_codebook";
const N_TAPS: usize = 5;

#[derive(Clone, Copy)]
struct DFlashShaders {
    concat_q8: &'static str,
    elem_norm: &'static str,
    elem_swiglu: &'static str,
    conv: &'static str,
    kv_store: &'static str,
    qk_rope: &'static str,
    attn: &'static str,
    attn_combine: &'static str,
}

pub struct Q4DFlash {
    vk: Arc<VkContext>,
    st: SafetensorsFile,
    _wa: WAlloc,
    n_layer: usize,
    n_embd: usize,
    n_head: usize,
    n_head_kv: usize,
    head_dim: usize,
    n_ff: usize,
    n_vocab: usize,
    tap_layers: Vec<usize>,
    shaders: DFlashShaders,
    swa_window: usize,
    rope_theta: f32,
    softcap: f32,
    selector_rank: usize,
    selector_top_k: usize,
    mask_embd: Vec<f32>,
    fc: GpuMat,
    head: GpuMat,
    b_hidden_norm: u64,
    b_output_norm: u64,
    sel_proj: GpuMat,
    layers: Vec<LayerW>,
    kv_buf: VkBuffer,
    saved: Vec<Option<VkBuffer>>,
    k_cache: Vec<u64>,
    v_cache: Vec<u64>,
    cells: u32,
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
    o_x: usize,
    b_base_logits: u64,
    b_topk_val: u64,
    b_topk_idx: u64,
    topk_blocks: u32,
    act_buf: VkBuffer,
    b_hproj: u64,
    b_top_val: u64,
    b_top_idx: u64,
    o_hproj: usize,
    o_top_val: usize,
    o_top_idx: usize,
    read_buf: VkBuffer,
    pub t_inject_s: f64,
    pub t_draft_s: f64,
    /// optional draft-vocabulary shortlist over `head`
    vocab: DraftHead,
}

impl Q4DFlash {
    pub const BLOCK: usize = 8;
    pub const MAX_DRAFT: usize = 7;
    const NSPLIT_MAX: usize = 16;
    const TOP_K: usize = 16;

    pub fn new(dir: &str, m: &Q4Model, vk: Arc<VkContext>, max_t: usize, n_ctx: usize, q4: bool) -> Self {
        let t0 = now_s();
        let dir_p = Path::new(dir);
        let cfg_str = std::fs::read_to_string(dir_p.join("config.json"))
            .unwrap_or_else(|err| die!("q4 dflash: read config.json in {dir}: {err}"));
        let cfg: serde_json::Value =
            serde_json::from_str(&cfg_str).unwrap_or_else(|err| die!("q4 dflash: parse config.json: {err}"));
        let dcfg = cfg.get("dflash_config").unwrap_or_else(|| die!("q4 dflash: config.json missing dflash_config"));
        let geti = |v: &serde_json::Value, k: &str| -> usize {
            v[k].as_u64().unwrap_or_else(|| die!("q4 dflash: config.json missing '{k}'")) as usize
        };

        let n_layer = geti(&cfg, "num_hidden_layers");
        let n_embd = geti(&cfg, "hidden_size");
        let n_head = geti(&cfg, "num_attention_heads");
        let n_head_kv = geti(&cfg, "num_key_value_heads");
        let head_dim = geti(&cfg, "head_dim");
        let n_ff = geti(&cfg, "intermediate_size");
        let swa_window = geti(&cfg, "sliding_window");
        let rope_theta = cfg["rope_parameters"]["rope_theta"]
            .as_f64()
            .or_else(|| cfg["rope_theta"].as_f64())
            .unwrap_or(10000.0) as f32;
        let is_causal = cfg["is_causal"].as_bool().unwrap_or(false);
        let softcap = dcfg["final_logit_softcapping"].as_f64().unwrap_or(0.0) as f32;
        let mask_token_id = geti(dcfg, "mask_token_id") as i32;
        let selector_rank = geti(dcfg, "selector_rank");
        let selector_top_k = geti(dcfg, "selector_top_k");
        let block = geti(dcfg, "block_size");
        let taps: Vec<usize> = dcfg["target_layer_ids"]
            .as_array()
            .map(|a| a.iter().filter_map(|x| x.as_u64().map(|u| u as usize)).collect())
            .unwrap_or_default();
        let gcfg = (geti(dcfg, "conv_kernel_size"), geti(dcfg, "conv_group_size"));

        let shaders = match (n_embd, n_head, n_head_kv, n_ff, is_causal) {
            (2560, 32, 8, 7680, false) => DFlashShaders {
                concat_q8: "dflash_concat_q8_q4",
                elem_norm: "dflash_elem_norm_q4",
                elem_swiglu: "dflash_elem_swiglu_q4",
                conv: "dflash_conv_q4",
                kv_store: "dspark_kv_store",
                qk_rope: "dflash_qk_rope",
                attn: "dflash_attn",
                attn_combine: "dflash_attn_combine",
            },
            (2048, 16, 2, 6144, causal) => DFlashShaders {
                concat_q8: "dflash_concat_q8_q4_2048",
                elem_norm: "dflash_elem_norm_q4_2048",
                elem_swiglu: "dflash_elem_swiglu_q4_6144",
                conv: "dflash_conv_q4_2048",
                kv_store: "dflash_kv_store_kv2",
                qk_rope: "dflash_qk_rope_h16_kv2",
                attn: if causal { "dflash_attn_h16_kv2_causal" } else { "dflash_attn_h16_kv2" },
                attn_combine: "dflash_attn_combine_h16",
            },
            _ => die!(
                "q4 dflash: unsupported config (embd {n_embd}, heads {n_head}/{n_head_kv}x{head_dim}, ff {n_ff}, causal {is_causal})"
            ),
        };
        if n_embd != m.hp.n_embd
            || head_dim != 128
            || block != Self::BLOCK
            || gcfg != (2, 16)
            || taps.len() != N_TAPS
            || taps.iter().any(|&l| l >= m.hp.n_layer)
            || selector_top_k != Self::TOP_K
        {
            die!(
                "q4 dflash: incompatible config (embd {n_embd} vs target {}, head_dim {head_dim}, block {block}, \
                 conv {gcfg:?}, taps {taps:?}, top_k {selector_top_k})",
                m.hp.n_embd
            );
        }
        let n_vocab = m.hp.n_vocab;
        if cfg["vocab_size"].as_u64() != Some(n_vocab as u64) {
            die!("q4 dflash: drafter vocab {:?} != target ({n_vocab})", cfg["vocab_size"]);
        }

        let st = SafetensorsFile::open(&dir_p.join("model.safetensors").to_string_lossy());
        for cb in [CODEBOOK_PRED, CODEBOOK_SUCC] {
            let t = st.get(cb);
            if t.dtype != StDtype::Bf16 || t.shape != [n_vocab as i64, selector_rank as i64] {
                die!("q4 dflash: unexpected {cb} ({:?})", t.shape);
            }
        }

        let mut mask_embd = vec![0.0f32; n_embd];
        m.embed(mask_token_id, &mut mask_embd);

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
        let mut w_cap = mat_bytes(n_embd, N_TAPS * n_embd) + 2 * f32_bytes(n_embd) + q8_bytes(selector_rank, n_embd);
        w_cap += n_layer
            * (2 * f32_bytes(n_embd)
                + 2 * f32_bytes(head_dim)
                + 2 * f32_bytes(4 * n_embd)
                + 2 * mat_bytes(4 * (n_embd / 16), n_embd)
                + mat_bytes(qkv_rows, n_embd)
                + mat_bytes(n_embd, n_head * head_dim)
                + mat_bytes(2 * n_ff, n_embd)
                + mat_bytes(n_embd, n_ff));
        let mut wa = WAlloc { buf: vk.alloc(w_cap, "q4 dflash weights", false), used: 0 };
        let head = GpuMat { m: n_vocab as u32, ..m.output };

        let vec_f32 = |wa: &mut WAlloc, name: &str, n: usize| -> u64 {
            let t = st.get(name);
            if t.nelements() as usize != n {
                die!("q4 dflash: {name} has {} elements, expected {n}", t.nelements());
            }
            wa.upload_f32(&t)
        };
        let mat = |wa: &mut WAlloc, names: &[String]| -> GpuMat {
            let parts: Vec<StTensor> = names.iter().map(|n| st.get(n)).collect();
            wa.upload_bb(&parts, q4)
        };

        let fc = mat(&mut wa, &["fc.weight".into()]);
        if fc.m as usize != n_embd || fc.k as usize != N_TAPS * n_embd {
            die!("q4 dflash: unexpected fc shape {}x{}", fc.m, fc.k);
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
                die!("q4 dflash: unexpected QKV shape {}x{}", qkv.m, qkv.k);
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

        let cells = (swa_window + max_t).min(n_ctx.max(1));
        let kv_layer = align256(cells * n_head_kv * head_dim * 2);
        let kv_total = n_layer * 2 * kv_layer;
        let kv_buf = vk.alloc(kv_total, "q4 dflash kv", false);
        let k_cache: Vec<u64> = (0..n_layer).map(|l| kv_buf.addr + (l * 2 * kv_layer) as u64).collect();
        let v_cache: Vec<u64> = (0..n_layer).map(|l| kv_buf.addr + ((l * 2 + 1) * kv_layer) as u64).collect();

        let t = max_t;
        let bl = Self::BLOCK;
        let be = blob(n_embd as u32) as usize;
        let mut off = 0usize;
        let mut take = |bytes: usize| -> usize {
            let o = off;
            off += align256(bytes);
            o
        };
        let injection = InjectScratch::allocate(&mut take, t, N_TAPS, n_embd, 2 * n_head_kv * head_dim);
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
        let act_buf = vk.alloc(off, "q4 dflash act", false);
        let at = |o: usize| act_buf.addr + o as u64;

        let o_hproj = 0usize;
        let o_top_val = align256(Self::MAX_DRAFT * selector_rank * 4);
        let o_top_idx = o_top_val + align256(Self::MAX_DRAFT * Self::TOP_K * 4);
        let read_buf =
            vk.alloc(o_top_idx + align256(Self::MAX_DRAFT * Self::TOP_K * 4), "q4 dflash readback", true);

        eprintln!(
            "qwen4exp: dflash2 {n_layer}L ({}, {}, taps {taps:?}), weights {:.0} MiB, kv {:.0} MiB, act {:.0} MiB, ready in {:.2} s",
            if q4 { "Q4_K" } else { "Q8_0" },
            if is_causal { "causal" } else { "bidir" },
            wa.used as f64 / 1048576.0,
            kv_total as f64 / 1048576.0,
            (act_buf.size + read_buf.size) as f64 / 1048576.0,
            now_s() - t0
        );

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
            tap_layers: taps,
            shaders,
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
            o_x,
            b_base_logits: at(o_base_logits),
            b_topk_val: at(o_topk_val),
            b_topk_idx: at(o_topk_idx),
            topk_blocks: topk_blocks as u32,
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
            vocab: DraftHead::new(head, n_vocab),
        }
    }

    pub fn tap_layers(&self) -> &[usize] {
        &self.tap_layers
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

    #[allow(clippy::too_many_arguments)]
    fn mvq_run(
        &self,
        e: &mut Q4Engine,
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
            wg: e.iq_grids_addr(),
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
        let wide = ntok > 1 && w.ty == T_Q8_0 && (w.k as usize == self.n_ff || w.k as usize == self.n_head * self.head_dim);
        let (wg, lpr, r) = if wide {
            (if w.k as usize == self.n_ff { 128 } else { MV_WG }, 16, 1)
        } else {
            (MV_WG, lpr_for(w.ty, w.k), r)
        };
        let rows = wg / lpr * r;
        let nt = if ntok == 1 { 1 } else if ntok <= 4 { 4 } else if ntok <= 5 { 5 } else { 8 };
        let name = mvq_name(w.ty, nt, 0, lpr, r);
        let pipe = e.pipe(&name, wg, 16);
        self.dispatch(cb, &pipe, &p, p.m.div_ceil(rows), 1, 1, bar);
    }

    fn submit(&self, cb: vk::CommandBuffer) {
        self.vk.end(cb);
        self.vk.submit_wait(cb);
        self.vk.free_cmd(cb);
    }

    pub(crate) fn save_state(&mut self, slot: usize) {
        copy_draft_state(&self.vk, &self.kv_buf, &mut self.saved, slot, true);
    }

    pub(crate) fn load_state(&mut self, slot: usize) {
        copy_draft_state(&self.vk, &self.kv_buf, &mut self.saved, slot, false);
    }

    fn record_inject(&self, e: &mut Q4Engine, cb: vk::CommandBuffer, pos0: usize, n: usize) {
        let taps_addr = e.taps_addr();
        let tap_stride = e.tap_stride(self.n_embd);
        let nu = n as u32;
        let ne = self.n_embd as u32;

        let s = &self.injection;
        let dense = if InjectScratch::use_xmx(n) {
            Some(s.prepare_xmx(
                &self.vk, cb, |name, wg, sg| e.pipe(name, wg, sg),
                &self.fc, self.shaders.elem_norm, self.b_hidden_norm, taps_addr, tap_stride, nu,
            ))
        } else {
            let cp = ConcatQ8Push { taps: taps_addr, outq: s.packed, tap_stride, pad0: 0 };
            let pipe = e.pipe(self.shaders.concat_q8, 0, 32);
            self.dispatch(cb, &pipe, &cp, (N_TAPS as u32) * ne / 256, nu, 1, true);
            self.mvq_run(e, cb, &self.fc, s.packed, blob((N_TAPS as u32) * ne), s.hidden, ne, n, true);
            let np = ElemNormPush { x: s.hidden, nw: self.b_hidden_norm, oq: s.packed, ..Default::default() };
            let pipe = e.pipe(self.shaders.elem_norm, 0, 16);
            self.dispatch(cb, &pipe, &np, nu, 1, 1, true);
            None
        };

        let kv_dim = (2 * self.n_head_kv * self.head_dim) as u32;
        for l in 0..self.n_layer {
            let lw = self.layers[l];
            if let Some(pipe) = &dense {
                s.project(&self.vk, cb, pipe, &lw.kv, nu, s.kv);
            } else {
                self.mvq_run(e, cb, &lw.kv, s.packed, blob(ne), s.kv, kv_dim, n, true);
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
            let pipe = e.pipe(self.shaders.kv_store, 0, 16);
            self.dispatch(cb, &pipe, &ksp, nu, self.n_head_kv as u32, 1, true);
        }
    }

    pub(crate) fn needs_chunk(&self, chunk_end: usize, prompt_end: usize) -> bool {
        crate::generate::draft_chunk_visible(chunk_end, prompt_end, self.swa_window)
    }

    /// Inject target feature taps for `n` committed tokens at positions `[pos0, pos0 + n)`.
    pub fn inject(&mut self, e: &mut Q4Engine, pos0: usize, n: usize) {
        if n == 0 {
            return;
        }
        if n > e.max_t {
            die!("q4 dflash::inject: n={n} > max_t {}", e.max_t);
        }
        let t0 = now_s();
        let cb = self.vk.begin(true);
        self.record_inject(e, cb, pos0, n);
        self.submit(cb);
        self.t_inject_s += now_s() - t0;
    }

    /// Draft `n_draft` (1..=7) greedy tokens after `anchor` sitting at `pos0` (context `[0, pos0)` injected).
    pub fn draft(&mut self, m: &Q4Model, e: &mut Q4Engine, anchor: i32, pos0: usize, n_draft: usize) -> Vec<i32> {
        self.inject_and_draft(m, e, 0, 0, anchor, pos0, n_draft)
    }

    /// Inject `inj_n` committed target taps at `inj_pos0` (when `inj_n > 0`) and immediately draft `n_draft`
    /// tokens after `anchor` at `pos0` in a single GPU submission.
    #[allow(clippy::too_many_arguments)]
    pub fn inject_and_draft(
        &mut self,
        m: &Q4Model,
        e: &mut Q4Engine,
        inj_pos0: usize,
        inj_n: usize,
        anchor: i32,
        pos0: usize,
        n_draft: usize,
    ) -> Vec<i32> {
        let nd = n_draft.clamp(1, Self::MAX_DRAFT);
        let t0 = now_s();
        let n_embd = self.n_embd;
        let ne = n_embd as u32;
        let bl = Self::BLOCK as u32;
        let be = blob(ne);

        {
            // SAFETY: act_buf is host-mapped; o_x holds BLOCK * n_embd f32 and inject does not touch o_x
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
            let pipe = e.pipe(GATHER_SHADER, 0, 16);
            self.dispatch(cb, &pipe, &g, gather_groups, 1, 1, true);
        }
        if inj_n > 0 {
            if inj_n > e.max_t {
                die!("q4 dflash::inject: n={inj_n} > max_t {}", e.max_t);
            }
            self.record_inject(e, cb, inj_pos0, inj_n);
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

            let np0 = ElemNormPush {
                x: self.b_x,
                add: if l == 0 { 0 } else { self.b_tmp },
                nw: lw.attn_norm,
                o: self.b_norm,
                oq: self.b_xq,
                ..Default::default()
            };
            let pipe = e.pipe(self.shaders.elem_norm, 0, 16);
            self.dispatch(cb, &pipe, &np0, bl, 1, 1, true);

            self.mvq_run(e, cb, &lw.attn_conv_kp, self.b_xq, be, self.b_delta, kp_dim, Self::BLOCK, true);
            let pipe = e.pipe(self.shaders.conv, 0, 16);
            let c = conv(self.b_norm, self.b_delta, lw.attn_conv_base, 0, self.b_xq, 0);
            self.dispatch(cb, &pipe, &c, bl, 1, 1, true);

            self.mvq_run(e, cb, &lw.qkv, self.b_xq, be, self.b_qkv, qkv_dim, Self::BLOCK, true);
            let rp = QkRopePush { qkv: self.b_qkv, qnorm: lw.q_norm, knorm: lw.k_norm, pos0: p0u, rope_theta: self.rope_theta };
            let pipe = e.pipe(self.shaders.qk_rope, 0, 16);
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
            let pipe = e.pipe(self.shaders.attn, 0, 16);
            self.dispatch(cb, &pipe, &ap, self.n_head_kv as u32, nsplit, 1, true);
            let combp = CombPush { part: self.b_part, outq: self.b_attnq, nsplit, pad0: 0 };
            let pipe = e.pipe(self.shaders.attn_combine, 0, 32);
            self.dispatch(cb, &pipe, &combp, self.n_head as u32, bl, 1, true);
            self.mvq_run(e, cb, &lw.wo, self.b_attnq, blob(q_dim), self.b_norm, ne, Self::BLOCK, true);

            let pipe = e.pipe(self.shaders.conv, 0, 16);
            let c = conv(self.b_norm, self.b_delta, lw.attn_conv_base, self.b_tmp, 0, 1);
            self.dispatch(cb, &pipe, &c, bl, 1, 1, true);
            let np1 =
                ElemNormPush { x: self.b_x, add: self.b_tmp, nw: lw.ffn_norm, o: self.b_norm, oq: self.b_xq, ..Default::default() };
            let pipe = e.pipe(self.shaders.elem_norm, 0, 16);
            self.dispatch(cb, &pipe, &np1, bl, 1, 1, true);

            self.mvq_run(e, cb, &lw.mlp_conv_kp, self.b_xq, be, self.b_delta, kp_dim, Self::BLOCK, true);
            let pipe = e.pipe(self.shaders.conv, 0, 16);
            let c = conv(self.b_norm, self.b_delta, lw.mlp_conv_base, 0, self.b_xq, 0);
            self.dispatch(cb, &pipe, &c, bl, 1, 1, true);
            self.mvq_run(e, cb, &lw.gate_up, self.b_xq, be, self.b_gu, gu_dim, Self::BLOCK, true);
            let sp = ElemSwigluPush { gu: self.b_gu, oq: self.b_actq };
            let pipe = e.pipe(self.shaders.elem_swiglu, 0, 32);
            self.dispatch(cb, &pipe, &sp, (self.n_ff / 256) as u32, bl, 1, true);
            self.mvq_run(e, cb, &lw.down, self.b_actq, blob(self.n_ff as u32), self.b_norm, ne, Self::BLOCK, true);
            let pipe = e.pipe(self.shaders.conv, 0, 16);
            let c = conv(self.b_norm, self.b_delta, lw.mlp_conv_base, self.b_tmp, 0, 1);
            self.dispatch(cb, &pipe, &c, bl, 1, 1, true);
        }

        let npf = ElemNormPush { x: self.b_x, add: self.b_tmp, nw: self.b_output_norm, oq: self.b_hid_q, x_off: 1, ..Default::default() };
        let pipe = e.pipe(self.shaders.elem_norm, 0, 16);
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
        let pipe = e.pipe("dflash_topk16_p0", 0, 16);
        self.dispatch(cb, &pipe, &tk0, topk_blocks, nd as u32, 1, true);
        let tk1 = Topk16Push {
            in_val: self.b_topk_val,
            in_idx: self.b_topk_idx,
            out_val: self.b_top_val,
            out_idx: self.b_top_idx,
            n_items: topk_blocks * Self::TOP_K as u32,
            n_blocks: topk_blocks,
        };
        let pipe = e.pipe("dflash_topk16_p1", 0, 16);
        self.dispatch(cb, &pipe, &tk1, 1, nd as u32, 1, false);
        self.submit(cb);

        let k = self.selector_top_k;
        let rank = self.selector_rank;
        // SAFETY: read_buf is host-visible and GPU has finished; regions sized in new()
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

        let mut out_toks = Vec::with_capacity(nd);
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
            let hp = &h_proj[slot * rank..(slot + 1) * rank];
            for (r, v) in ph.iter_mut().enumerate() {
                *v = row(pred, prev_tok, r) * hp[r];
            }
            let mut best = 0usize;
            let mut best_s = f32::NEG_INFINITY;
            for c in 0..k {
                let tid = tidxs[c];
                let dot: f32 = ph.iter().enumerate().map(|(r, &v)| v * row(succ, tid, r)).sum();
                let raw = tvals[c] + dot;
                let s = if self.softcap > 0.0 { self.softcap * (raw / self.softcap).tanh() } else { raw };
                if s > best_s {
                    best_s = s;
                    best = c;
                }
            }
            prev_tok = tidxs[best];
            out_toks.push(prev_tok as i32);
        }
        self.t_draft_s += now_s() - t0;
        out_toks
    }
}

/// Draft-vocabulary shortlist (see `crate::shortlist`): drafts project onto at most `limit` rows of the target
/// LM head; the target still verifies with its full head.
impl Q4DFlash {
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
