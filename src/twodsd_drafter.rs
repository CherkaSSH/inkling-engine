//! 2DSD loop-context DFlash / DSpark drafter (native safetensors + mask_embedding.pt loader, GPU execution).

use std::sync::Arc;

use ash::vk;

use crate::die;
use crate::engine::Engine;
use crate::gguf::{T_BF16, T_F16, T_IQ1_S, T_NVFP4, T_Q2_0, T_Q4_K, T_Q5_0, T_Q6_K, T_Q8_0};
use crate::model::{GpuMat, Model};
use crate::shaders::find_shader;
use crate::st_weights::{HostPtr, SafetensorsFile, StDtype, WAlloc, parallel_rows, quant_q8_block};
use crate::util::{as_bytes, fp16_to_f32, now_s};
use crate::vk::{VkBuffer, VkContext, VkPipeline};

#[derive(Clone, Copy, Debug, Default)]
pub struct TwodsdDraftReq {
    /// anchor token ID
    pub head: i32,
    /// block width including anchor (drafts k - 1 tokens)
    pub k: usize,
    /// row offset into drafter.span_feat_addr()
    pub span_off: usize,
    /// number of in-flight span rows at [prefix_len, prefix_len + span_len)
    pub span_len: usize,
}

#[derive(Clone, Debug, Default)]
pub struct TwodsdDraftOut {
    /// k - 1 drafted token IDs
    pub tokens: Vec<i32>,
    /// k - 1 acceptance probabilities (1.0 if no confidence head)
    pub confidence: Vec<f32>,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct TwodsdDrafterTiming {
    pub extend_s: f64,
    pub draft_s: f64,
    pub extend_calls: i32,
    pub extend_rows: i32,
    pub draft_batches: i32,
    pub draft_leaves: i32,
}

// ---------------------------------------------------------------------------------------------------------------
// push-constant layouts (must match the GLSL shaders)

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct MvPush {
    wq: u64, ws: u64, wh: u64, wg: u64, x0: u64, x1: u64, x2: u64, y: u64, e0: u64, e1: u64, e2: u64, e3: u64,
    k: u32, m: u32, b1: u32, b2: u32, xstride: u32, ystride: u32, blk_row: u32, yoff: u32, pos0: u32,
    chan_off: u32, ring: u32, blockstart: u32,
    cap: f32,
    ntok: u32, ring_stride: u32, nwg: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct XmxPush {
    wq: u64, ws: u64, wh: u64, wg: u64, x: u64, y: u64,
    k: u32, m: u32, blk_row: u32, ntok: u32, xstride: u32, ystride: u32, yoff: u32, r_begin: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct ElemNormPush { x: u64, add: u64, nw: u64, o: u64, oq: u64, x_off: u32, pad0: u32 }

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct ElemSwigluPush { gu: u64, oq: u64 }

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct CombPush { part: u64, outq: u64, nsplit: u32, pad0: u32 }

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct GatherPush {
    src: u64, dst: u64, idx: u64,
    dim: u32, n: u32, src_stride: u32, src_off: u32, dst_stride: u32, dst_off: u32, pad0: u32, pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct ArgmaxPush { logits: u64, out_ids: u64, n_rows: u32, n_vocab: u32, softcap: f32, pad0: u32 }

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct FcQuantPush { x: u64, oq: u64, k: u32, n: u32, x_stride: u32, pad0: u32 }

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct KvRopePush {
    kv: u64, knorm: u64, kc: u64, vc: u64, pos: u64, dst_row: u64,
    pos0: u32, dst0: u32, n: u32, pad0: u32,
    rope_theta: f32, eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct QkRopeVarPush { qkv: u64, qnorm: u64, knorm: u64, pos: u64, total_q: u32, pad0: u32, rope_theta: f32, eps: f32 }

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct DrafterAttnPush {
    qkv: u64, pk: u64, pv: u64, sk: u64, sv: u64, leaves: u64, part: u64,
    prefix_len: u32, nsplit: u32, scale: f32, pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct MarkovP0Push {
    w1: u64, w2q: u64, w2s: u64, base: u64, prev: u64, leaf_info: u64, wg_max_v: u64, wg_max_i: u64,
    n_vocab: u32, slot: u32, pad0: u32, pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct MarkovP1Push {
    wg_max_v: u64, wg_max_i: u64, prev: u64, leaf_info: u64, hid: u64, w1: u64, conf_w: u64, out_toks: u64,
    out_conf: u64, ind_next: u64, hot_ids: u64,
    slot: u32, max_slots: u32, gate_mode: u32, pad0: u32,
    conf_b: f32, conf_thresh: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct MarkovGatePush {
    hid: u64, w1: u64, conf_w: u64, prev: u64, leaf_info: u64, out_conf: u64, ind: u64,
    n_leaves: u32, max_slots: u32, lm_gx: u32, lm_gy: u32,
    conf_b: f32, conf_thresh: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct ToF16Push { x: u64, y: u64, n8: u32, pad: u32 }

const _: () = {
    assert!(size_of::<MvPush>() == 160);
    assert!(size_of::<XmxPush>() == 80);
    assert!(size_of::<ElemNormPush>() == 48);
    assert!(size_of::<ElemSwigluPush>() == 16);
    assert!(size_of::<CombPush>() == 24);
    assert!(size_of::<GatherPush>() == 56);
    assert!(size_of::<ArgmaxPush>() == 32);
    assert!(size_of::<FcQuantPush>() == 32);
    assert!(size_of::<KvRopePush>() == 72);
    assert!(size_of::<QkRopeVarPush>() == 48);
    assert!(size_of::<DrafterAttnPush>() == 72);
    assert!(size_of::<MarkovP0Push>() == 80);
    assert!(size_of::<MarkovP1Push>() == 112);
    assert!(size_of::<MarkovGatePush>() == 80);
    assert!(size_of::<ToF16Push>() == 24);
};

const MV_WG: u32 = 64;
const R_ROWS: u32 = 2;
const PUSH_BYTES: usize = 192;

#[inline]
const fn blob(k: u32) -> u32 {
    k + k / 2
}

#[inline]
const fn align256(n: usize) -> usize {
    (n + 255) & !255usize
}

#[inline]
fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// Round-to-nearest-even without NaN special-casing (matches the C++ helper in twodsd_drafter.cpp).
#[inline]
fn f32_to_bf16(f: f32) -> u16 {
    let mut u = f.to_bits();
    let lsb = (u >> 16) & 1;
    u = u.wrapping_add(0x7FFF + lsb);
    (u >> 16) as u16
}

fn tname(t: u32) -> &'static str {
    match t {
        T_Q4_K => "Q4_K",
        T_Q6_K => "Q6_K",
        T_Q8_0 => "Q8_0",
        T_Q5_0 => "Q5_0",
        T_Q2_0 => "Q2_0",
        T_IQ1_S => "IQ1_S",
        T_NVFP4 => "NVFP4",
        T_BF16 => "BF16",
        T_F16 => "F16",
        _ => die!("twodsd_drafter: no kernel for weight type {}", t),
    }
}

fn unit_of(t: u32) -> u32 {
    match t {
        T_Q4_K | T_Q8_0 | T_Q5_0 => 32,
        T_Q6_K | T_Q2_0 | T_IQ1_S | T_NVFP4 | T_BF16 | T_F16 => 16,
        _ => die!("twodsd_drafter: no unit size for type {}", t),
    }
}

fn lpr_for(t: u32, k: u32) -> u32 {
    let units = k / unit_of(t);
    if units.is_multiple_of(8) && units >= 48 {
        return 8;
    }
    if units.is_multiple_of(16) {
        return 16;
    }
    4
}

fn mvq_name(t: u32, nt: usize, epi: i32, lpr: u32, r: u32) -> String {
    format!("mvq_{}_n{}_e{}_l{}_r{}", tname(t), nt, epi, lpr, r)
}

#[inline]
fn rd16(b: &[u8], p: usize) -> u16 {
    u16::from_le_bytes([b[p], b[p + 1]])
}

#[inline]
fn rd32(b: &[u8], p: usize) -> u32 {
    u32::from_le_bytes([b[p], b[p + 1], b[p + 2], b[p + 3]])
}

fn contains(hay: &[u8], needle: &[u8]) -> bool {
    hay.windows(needle.len()).any(|w| w == needle)
}

/// Parse PyTorch uncompressed ZIP archive (mask_embedding.pt) natively without libtorch.
fn load_mask_embedding_pt(path: &str, expected_dim: usize) -> Option<Vec<f32>> {
    let buf = std::fs::read(path).ok()?;
    if buf.len() < 22 {
        die!("twodsd_drafter: truncated {}", path);
    }

    // Find End of Central Directory (0x06054b50)
    let mut eocd = None;
    let min_pos = if buf.len() > 65557 { buf.len() - 65557 } else { 0 };
    let mut i = buf.len() - 22;
    loop {
        if rd32(&buf, i) == 0x06054b50 {
            eocd = Some(i);
            break;
        }
        if i == min_pos {
            break;
        }
        i -= 1;
    }
    let eocd = eocd.unwrap_or_else(|| die!("twodsd_drafter: {} is not a valid ZIP archive", path));

    let n_entries = rd16(&buf, eocd + 10);
    let cd_off = rd32(&buf, eocd + 16) as usize;
    let mut pkl_bytes: &[u8] = &[];
    let mut raw: Option<&[u8]> = None;

    let mut p = cd_off;
    for _ in 0..n_entries {
        if p + 46 > buf.len() || rd32(&buf, p) != 0x02014b50 {
            die!("twodsd_drafter: corrupt ZIP central directory in {}", path);
        }
        let method = rd16(&buf, p + 10);
        let uncomp = rd32(&buf, p + 24) as usize;
        let name_len = rd16(&buf, p + 28) as usize;
        let extra_len = rd16(&buf, p + 30) as usize;
        let comm_len = rd16(&buf, p + 32) as usize;
        let lh_off = rd32(&buf, p + 42) as usize;
        if p + 46 + name_len > buf.len() {
            die!("twodsd_drafter: corrupt ZIP central directory in {}", path);
        }
        let name = String::from_utf8_lossy(&buf[p + 46..p + 46 + name_len]).into_owned();
        p += 46 + name_len + extra_len + comm_len;

        if lh_off + 30 > buf.len() || rd32(&buf, lh_off) != 0x04034b50 {
            die!("twodsd_drafter: corrupt ZIP local header in {}", path);
        }
        let lh_name = rd16(&buf, lh_off + 26) as usize;
        let lh_extra = rd16(&buf, lh_off + 28) as usize;
        let data_off = lh_off + 30 + lh_name + lh_extra;
        if data_off + uncomp > buf.len() {
            die!("twodsd_drafter: truncated entry {} in {}", name, path);
        }
        if method != 0 {
            die!("twodsd_drafter: compressed ZIP entry {} not supported", name);
        }

        if name.ends_with("/data.pkl") || name == "data.pkl" {
            pkl_bytes = &buf[data_off..data_off + uncomp];
        } else if name.ends_with("/data/0") || name == "data/0" {
            raw = Some(&buf[data_off..data_off + uncomp]);
        }
    }
    let raw = raw.unwrap_or_else(|| die!("twodsd_drafter: data/0 not found in {}", path));

    let mut out = vec![0.0f32; expected_dim];
    if contains(pkl_bytes, b"BFloat16Storage") {
        if raw.len() != expected_dim * 2 {
            die!("twodsd_drafter: mask_embedding BF16 size mismatch ({})", raw.len());
        }
        for (i, o) in out.iter_mut().enumerate() {
            *o = bf16_to_f32(rd16(raw, i * 2));
        }
    } else if contains(pkl_bytes, b"HalfStorage") {
        if raw.len() != expected_dim * 2 {
            die!("twodsd_drafter: mask_embedding F16 size mismatch ({})", raw.len());
        }
        for (i, o) in out.iter_mut().enumerate() {
            *o = fp16_to_f32(rd16(raw, i * 2));
        }
    } else if contains(pkl_bytes, b"FloatStorage") {
        if raw.len() != expected_dim * 4 {
            die!("twodsd_drafter: mask_embedding F32 size mismatch ({})", raw.len());
        }
        for (i, o) in out.iter_mut().enumerate() {
            *o = f32::from_bits(rd32(raw, i * 4));
        }
    } else {
        die!("twodsd_drafter: unknown storage dtype in {}", path);
    }
    Some(out)
}

#[inline]
fn push_buf<T: Copy>(p: &T) -> [u8; PUSH_BYTES] {
    let mut buf = [0u8; PUSH_BYTES];
    let b = as_bytes(p);
    let n = b.len().min(PUSH_BYTES);
    buf[..n].copy_from_slice(&b[..n]);
    buf
}

fn cfg_int(v: &serde_json::Value, key: &str) -> i64 {
    v.get(key)
        .and_then(|x| x.as_i64().or_else(|| x.as_f64().map(|f| f as i64)))
        .unwrap_or_else(|| die!("twodsd_drafter: config.json missing integer '{}'", key))
}

fn cfg_int_or(v: &serde_json::Value, key: &str, def: i64) -> i64 {
    match v.get(key) {
        None | Some(serde_json::Value::Null) => def,
        Some(x) => x
            .as_i64()
            .or_else(|| x.as_f64().map(|f| f as i64))
            .unwrap_or_else(|| die!("twodsd_drafter: config.json '{}' is not a number", key)),
    }
}

fn cfg_f32_or(v: &serde_json::Value, key: &str, def: f32) -> f32 {
    match v.get(key) {
        None | Some(serde_json::Value::Null) => def,
        Some(x) => x.as_f64().unwrap_or_else(|| die!("twodsd_drafter: config.json '{}' is not a number", key)) as f32,
    }
}

fn cfg_str_or(v: &serde_json::Value, key: &str, def: &str) -> String {
    match v.get(key) {
        None | Some(serde_json::Value::Null) => def.to_string(),
        Some(x) => x
            .as_str()
            .unwrap_or_else(|| die!("twodsd_drafter: config.json '{}' is not a string", key))
            .to_string(),
    }
}

fn cfg_bool_or(v: &serde_json::Value, key: &str, def: bool) -> bool {
    match v.get(key) {
        None | Some(serde_json::Value::Null) => def,
        Some(x) => x.as_bool().unwrap_or_else(|| die!("twodsd_drafter: config.json '{}' is not a bool", key)),
    }
}

// ---------------------------------------------------------------------------------------------------------------

#[derive(Clone, Copy, Default)]
struct LayerT {
    qkv: GpuMat,
    kv: GpuMat,
    wo: GpuMat,
    gate_up: GpuMat,
    down: GpuMat,
    input_norm: u64,
    post_norm: u64,
    q_norm: u64,
    k_norm: u64,
}

pub struct TwodsdDrafter {
    // Metadata from config.json
    /// physical target layers whose pre-layer inputs are tapped
    pub feature_layers: Vec<i32>,
    /// whether final-norm output is appended to features
    pub final_feature: bool,
    pub target_loops: i32,
    pub block_size: usize,
    /// (feature_layers.len() + final_feature) * n_embd
    pub feat_dim: usize,
    pub has_dspark: bool,
    pub has_confidence: bool,
    /// 1 = anchor at 0, draft slots 1..k-1; 0 = sample_from_anchor
    pub first_slot: usize,
    pub cached_prefix: usize,
    pub timing: TwodsdDrafterTiming,

    vk: Arc<VkContext>,
    iq1s_grid: u64,
    n_ctx: usize,
    n_layer: usize,
    n_embd: usize,
    n_head: usize,
    n_head_kv: usize,
    head_dim: usize,
    draft_n_vocab: usize,
    rope_theta: f32,
    eps: f32,

    fc: GpuMat,
    draft_output: GpuMat,
    b_hidden_norm: u64,
    b_norm: u64,
    b_w1: u64,
    b_w2_q: u64,
    b_w2_s: u64,
    b_conf_w: u64,
    b_hot_ids: u64,
    conf_b: f32,
    layers: Vec<LayerT>,
    mask_embd: Vec<f32>,

    _weights_buf: VkBuffer,

    // Persistent verified prefix KV cache: one buffer per layer ([n_ctx][8][128] f16 for K, then V)
    _kv_bufs: Vec<VkBuffer>,
    k_cache: Vec<u64>,
    v_cache: Vec<u64>,

    // In-flight span KV cache: [n_layer] x [MAX_TOTAL_SPAN][8][128] f16 K+V
    _span_kv_buf: VkBuffer,
    sk_cache: Vec<u64>,
    sv_cache: Vec<u64>,

    act_buf: VkBuffer,
    out_buf: VkBuffer,
    b_span_feat: u64,
    b_fcq: u64,
    b_fc16: u64,
    b_ctx_raw: u64,
    b_ctx_norm: u64,
    b_ctx_normq: u64,
    b_ctx16: u64,
    b_kv_tmp: u64,
    b_x: u64,
    b_tmp: u64,
    b_x_norm: u64,
    b_xq: u64,
    b_x16: u64,
    b_qkv: u64,
    b_part: u64,
    b_attnq: u64,
    b_gu: u64,
    b_actq: u64,
    b_hid_f32: u64,
    b_hidq: u64,
    b_hid16: u64,
    b_base_logits: u64,
    b_qpos: u64,
    b_span_pos: u64,
    b_leaves: u64,
    b_slot_src: u64,
    b_prev: u64,
    b_leaf_info: u64,
    b_wg_max_v: u64,
    b_wg_max_i: u64,
    b_ind: u64,
    o_ind: usize,
    // host offsets into act_buf
    o_x: usize,
    o_qpos: usize,
    o_span_pos: usize,
    o_leaves: usize,
    o_slot_src: usize,
    o_prev: usize,
    o_leaf_info: usize,

    b_out_toks: u64,
    b_out_conf: u64,
    o_out_toks: usize,
    o_out_conf: usize,
}

impl TwodsdDrafter {
    pub const MAX_BATCH_LEAVES: usize = 8;
    pub const MAX_BLOCK: usize = 8;
    pub const MAX_TOTAL_Q: usize = Self::MAX_BATCH_LEAVES * Self::MAX_BLOCK;
    pub const MAX_TOTAL_SLOTS: usize = Self::MAX_BATCH_LEAVES * (Self::MAX_BLOCK - 1);
    pub const MAX_TOTAL_SPAN: usize = 256;
    pub const MAX_CTX_CHUNK: usize = 256;
    pub const NSPLIT_MAX: usize = 64;

    pub fn new(
        dir: &str,
        m: &Model,
        vk: Arc<VkContext>,
        n_ctx: usize,
        verbose: bool,
        draft_vocab: usize,
        draft_q4: bool,
    ) -> Self {
        let t0 = now_s();

        // 1. Parse config.json
        let cfg_path = format!("{dir}/config.json");
        let cfg_txt =
            std::fs::read_to_string(&cfg_path).unwrap_or_else(|_| die!("twodsd_drafter: cannot open {}", cfg_path));
        let cfg: serde_json::Value = serde_json::from_str(&cfg_txt)
            .unwrap_or_else(|e| die!("twodsd_drafter: cannot parse {}: {}", cfg_path, e));

        let n_layer = cfg_int(&cfg, "num_hidden_layers");
        let n_embd = cfg_int(&cfg, "hidden_size");
        let n_ff = cfg_int(&cfg, "intermediate_size");
        let n_head = cfg_int(&cfg, "num_attention_heads");
        let n_head_kv = cfg_int(&cfg, "num_key_value_heads");
        let head_dim = cfg_int(&cfg, "head_dim");
        let rope_theta = cfg_f32_or(&cfg, "rope_theta", 1e6);
        let eps = cfg_f32_or(&cfg, "rms_norm_eps", 1e-6);
        let block_size = cfg_int_or(&cfg, "block_size", 8);
        let n_vocab = m.hp.n_vocab;

        if n_embd != 2304 || n_ff != 9216 || n_head != 24 || n_head_kv != 8 || head_dim != 128 {
            die!(
                "twodsd_drafter: unsupported dims (E={} FF={} H={}/{} D={})",
                n_embd, n_ff, n_head, n_head_kv, head_dim
            );
        }
        if block_size < 2 || block_size > Self::MAX_BLOCK as i64 {
            die!("twodsd_drafter: unsupported block_size={} (max {})", block_size, Self::MAX_BLOCK);
        }
        let cfg_vocab = cfg_int_or(&cfg, "vocab_size", n_vocab as i64);
        if cfg_vocab != n_vocab as i64 {
            die!("twodsd_drafter: vocab mismatch ({} vs target {})", cfg_vocab, n_vocab);
        }
        let n_layer = n_layer as usize;
        let n_embd = n_embd as usize;
        let n_ff = n_ff as usize;
        let n_head = n_head as usize;
        let n_head_kv = n_head_kv as usize;
        let head_dim = head_dim as usize;
        let block_size = block_size as usize;

        let lcfg = cfg
            .get("loopedtf_drafter")
            .unwrap_or_else(|| die!("twodsd_drafter: config.json missing 'loopedtf_drafter'"));
        let fmt = cfg_str_or(lcfg, "input_format", "");
        if fmt != "loop-context" {
            die!("twodsd_drafter: expected input_format 'loop-context', got '{}'", fmt);
        }
        // A drafter trained on the variable-loop checkpoint reads early-loop features that only that checkpoint
        // learned to make useful; on fixed-loop Inkling 2 Mini its drafts are mostly rejected (output stays exact,
        // but speculation costs more than it saves).
        let target = format!("{} {}", cfg_str_or(lcfg, "target", ""), cfg_str_or(lcfg, "target_checkpoint", ""));
        if target.contains("varloop") && !m.hp.loop_varying {
            eprintln!(
                "twodsd_drafter: WARNING: drafter was trained for a variable-loop target ({}), but the loaded model is \
                 fixed-loop Inkling 2 Mini; expect low acceptance (output stays exact). Load a TML-d24-varloop-research \
                 GGUF, or use DSpark or plain decode.",
                target.trim()
            );
        }
        let target_loops = cfg_int_or(lcfg, "target_loops", m.hp.n_passes as i64) as i32;
        let mut feature_layers: Vec<i32> = lcfg
            .get("feature_layers_per_loop")
            .and_then(|x| x.as_array())
            .unwrap_or_else(|| die!("twodsd_drafter: config.json missing 'feature_layers_per_loop'"))
            .iter()
            .map(|x| x.as_i64().unwrap_or_else(|| die!("twodsd_drafter: bad feature_layers_per_loop")) as i32)
            .collect();
        let mut final_feature = false;
        if feature_layers.last().is_some_and(|&l| l as i64 == m.hp.n_layer as i64) {
            final_feature = true;
            feature_layers.pop();
        }
        let feat_dim = (feature_layers.len() + final_feature as usize) * n_embd;

        let mut has_dspark = false;
        let mut first_slot = 1usize;
        let mut markov_rank = 256usize;
        if let Some(dcfg) = lcfg.get("dspark").filter(|d| !d.is_null()) {
            has_dspark = true;
            let kind = cfg_str_or(dcfg, "markov_head_type", "vanilla");
            if kind != "vanilla" {
                die!("twodsd_drafter: unsupported dspark markov_head_type '{}' (expected 'vanilla')", kind);
            }
            let r = cfg_int_or(dcfg, "markov_rank", 256);
            if r != 256 {
                die!("twodsd_drafter: unsupported markov_rank={} (expected 256)", r);
            }
            markov_rank = r as usize;
            first_slot = if cfg_bool_or(dcfg, "sample_from_anchor", false) { 0 } else { 1 };
        }

        // 2. Load mask embedding (mask_embedding.pt or fallback to target token embedding)
        let mask_path = format!("{dir}/mask_embedding.pt");
        let mask_embd = load_mask_embedding_pt(&mask_path, n_embd).unwrap_or_else(|| {
            let mask_id = cfg
                .get("dflash_config")
                .and_then(|d| d.get("mask_token_id"))
                .and_then(|x| x.as_i64())
                .unwrap_or_else(|| die!("twodsd_drafter: config.json missing dflash_config.mask_token_id"));
            let mut v = vec![0.0f32; n_embd];
            m.embed(mask_id as i32, &mut v);
            v
        });

        // 3. Open model.safetensors and size GPU weights buffer
        let sf = SafetensorsFile::open(&format!("{dir}/model.safetensors"));
        let t_fc = sf.get("fc.weight");
        if t_fc.shape.len() != 2 || t_fc.shape[0] != n_embd as i64 || t_fc.shape[1] != feat_dim as i64 {
            die!(
                "twodsd_drafter: unexpected fc.weight shape [{}, {}] (expected [{}, {}])",
                t_fc.shape.first().copied().unwrap_or(-1),
                t_fc.shape.get(1).copied().unwrap_or(-1),
                n_embd,
                feat_dim
            );
        }

        let q8_bytes = |rows: usize, cols: usize| -> usize {
            let nb = cols / 32;
            align256(rows * nb * 32) + align256(rows * nb * 2)
        };
        let q4k_bytes = |rows: usize, cols: usize| -> usize { align256(rows * (cols / 256) * 144) };
        let bb_bytes = |rows: usize, cols: usize| -> usize {
            if draft_q4 && cols.is_multiple_of(256) { q4k_bytes(rows, cols) } else { q8_bytes(rows, cols) }
        };

        let mut draft_n_vocab = n_vocab;
        let mo = &m.output;
        let out_row_q = if mo.m != 0 { (mo.es_q / mo.m as u64) as usize } else { 0 };
        let out_row_s = if mo.m != 0 { (mo.es_s / mo.m as u64) as usize } else { 0 };
        let out_row_h = if mo.m != 0 { (mo.es_h / mo.m as u64) as usize } else { 0 };
        let use_hot_vocab = has_dspark
            && draft_vocab > 0
            && draft_vocab < n_vocab
            && out_row_q % 4 == 0
            && out_row_s % 4 == 0
            && out_row_h % 4 == 0;
        if use_hot_vocab {
            draft_n_vocab = n_vocab.min(512usize.max((draft_vocab + 255) & !255usize));
        }

        let mut has_confidence = false;
        let mut w_cap = 0usize;
        w_cap += bb_bytes(n_embd, feat_dim); // fc
        w_cap += align256(n_embd * 4) * 2; // hidden_norm, norm
        for _ in 0..n_layer {
            w_cap += align256(n_embd * 4) * 2; // input_layernorm, post_attention_layernorm
            w_cap += align256(head_dim * 4) * 2; // q_norm, k_norm
            w_cap += bb_bytes(5120, n_embd); // qkv (kv aliases rows 3072..5119)
            w_cap += bb_bytes(n_embd, 3072); // wo
            w_cap += bb_bytes(18432, n_embd); // gate_up
            w_cap += bb_bytes(n_embd, n_ff); // down
        }
        if has_dspark {
            w_cap += align256(n_vocab * markov_rank * 2); // markov_w1 BF16
            w_cap += q8_bytes(draft_n_vocab, markov_rank); // markov_w2 Q8_0 (full or hot)
            if use_hot_vocab {
                w_cap += align256(draft_n_vocab * 4); // b_hot_ids
                w_cap += align256(draft_n_vocab * out_row_q); // draft_output.q
                if out_row_s != 0 {
                    w_cap += align256(draft_n_vocab * out_row_s);
                }
                if out_row_h != 0 {
                    w_cap += align256(draft_n_vocab * out_row_h);
                }
            }
            if sf.has("confidence_head.proj.weight") {
                has_confidence = true;
                w_cap += align256((n_embd + markov_rank) * 4);
            }
        }
        let mut wa = WAlloc { buf: vk.alloc(w_cap, "2dsd drafter weights", false), used: 0 };

        let fc = wa.upload_bb(&[t_fc], draft_q4);
        let b_hidden_norm = wa.upload_f32(&sf.get("hidden_norm.weight"));
        let b_norm = wa.upload_f32(&sf.get("norm.weight"));

        let mut layers = vec![LayerT::default(); n_layer];
        for (l, ly) in layers.iter_mut().enumerate() {
            let p = format!("layers.{l}.");
            let a = format!("{p}self_attn.");
            ly.input_norm = wa.upload_f32(&sf.get(&format!("{p}input_layernorm.weight")));
            ly.post_norm = wa.upload_f32(&sf.get(&format!("{p}post_attention_layernorm.weight")));
            ly.q_norm = wa.upload_f32(&sf.get(&format!("{a}q_norm.weight")));
            ly.k_norm = wa.upload_f32(&sf.get(&format!("{a}k_norm.weight")));
            ly.qkv = wa.upload_bb(
                &[
                    sf.get(&format!("{a}q_proj.weight")),
                    sf.get(&format!("{a}k_proj.weight")),
                    sf.get(&format!("{a}v_proj.weight")),
                ],
                draft_q4,
            );
            // Alias KV to rows [3072..5119] of QKV — zero duplicate memory
            ly.kv = ly.qkv;
            ly.kv.m = 2048;
            if ly.qkv.ty == T_Q4_K {
                ly.kv.q = ly.qkv.q + 3072u64 * ly.qkv.blk_row as u64 * 144;
                ly.kv.s = 0;
            } else {
                ly.kv.q = ly.qkv.q + 3072u64 * ly.qkv.blk_row as u64 * 32;
                ly.kv.s = ly.qkv.s + 3072u64 * ly.qkv.blk_row as u64 * 2;
            }
            ly.wo = wa.upload_bb(&[sf.get(&format!("{a}o_proj.weight"))], draft_q4);
            ly.gate_up = wa.upload_bb(
                &[sf.get(&format!("{p}mlp.gate_proj.weight")), sf.get(&format!("{p}mlp.up_proj.weight"))],
                draft_q4,
            );
            ly.down = wa.upload_bb(&[sf.get(&format!("{p}mlp.down_proj.weight"))], draft_q4);
        }

        let (mut b_w1, mut b_w2_q, mut b_w2_s, mut b_conf_w, mut b_hot_ids) = (0u64, 0u64, 0u64, 0u64, 0u64);
        let mut conf_b = 0.0f32;
        let mut draft_output = GpuMat::default();
        if has_dspark {
            let t_w1 = sf.get("markov_head.markov_w1.weight");
            if t_w1.shape.len() != 2 || t_w1.shape[0] != n_vocab as i64 || t_w1.shape[1] != markov_rank as i64 {
                die!("twodsd_drafter: unexpected markov_w1 shape");
            }
            let ne = n_vocab * markov_rank;
            let (a1, h1) = wa.alloc(ne * 2);
            b_w1 = a1;
            let dst1 = unsafe { std::slice::from_raw_parts_mut(h1.0, ne * 2) };
            if t_w1.dtype == StDtype::Bf16 {
                dst1.copy_from_slice(&t_w1.data[..ne * 2]);
            } else {
                for i in 0..ne {
                    dst1[i * 2..i * 2 + 2].copy_from_slice(&f32_to_bf16(t_w1.read_f32(i)).to_le_bytes());
                }
            }

            let t_w2 = sf.get("markov_head.markov_w2.weight");
            if t_w2.shape.len() != 2 || t_w2.shape[0] != n_vocab as i64 || t_w2.shape[1] != markov_rank as i64 {
                die!("twodsd_drafter: unexpected markov_w2 shape");
            }

            if use_hot_vocab {
                // Rank tokens by ||W1[v]||^2 (learned token frequency proxy), always preserving specials & ASCII 0..255.
                let mut scores = vec![0.0f32; n_vocab];
                {
                    let sp = HostPtr(scores.as_mut_ptr() as *mut u8);
                    parallel_rows(n_vocab as i64, |r0, r1| {
                        let sp_ref = &sp;
                        for r in r0..r1 {
                            let mut s = 0.0f32;
                            let base = r as usize * markov_rank;
                            for j in 0..markov_rank {
                                let v = t_w1.read_f32(base + j);
                                s += v * v;
                            }
                            unsafe { *(sp_ref.0 as *mut f32).add(r as usize) = s };
                        }
                    });
                }
                for s in scores.iter_mut().take(256.min(n_vocab)) {
                    *s = 1e30;
                }
                if m.file.has("tokenizer.ggml.token_type") {
                    let tt = m.file.get_int_arr("tokenizer.ggml.token_type");
                    for v in 0..tt.len().min(n_vocab) {
                        if tt[v] == 3 || tt[v] == 4 {
                            scores[v] = 1e30;
                        }
                    }
                }
                let mut hot_ids: Vec<u32> = (0..n_vocab as u32).collect();
                if draft_n_vocab < n_vocab {
                    hot_ids.select_nth_unstable_by(draft_n_vocab, |&a, &b| {
                        scores[b as usize].partial_cmp(&scores[a as usize]).unwrap_or(std::cmp::Ordering::Equal)
                    });
                }
                hot_ids.truncate(draft_n_vocab);
                hot_ids.sort_unstable();

                let (ah, hh) = wa.alloc(draft_n_vocab * 4);
                unsafe { std::ptr::copy_nonoverlapping(hot_ids.as_ptr() as *const u8, hh.0, draft_n_vocab * 4) };
                b_hot_ids = ah;

                // Upload compact Q8_0 W2_hot [draft_n_vocab, markov_rank]
                let nb = markov_rank / 32;
                let (aq, qh) = wa.alloc(draft_n_vocab * nb * 32);
                let (asc, sh) = wa.alloc(draft_n_vocab * nb * 2);
                b_w2_q = aq;
                b_w2_s = asc;
                let hot = &hot_ids;
                parallel_rows(draft_n_vocab as i64, |r0, r1| {
                    for r in r0..r1 {
                        let src_r = hot[r as usize] as usize;
                        let g0 = r as usize * nb;
                        for b in 0..nb {
                            let base = src_r * markov_rank + b * 32;
                            let blk = g0 + b;
                            unsafe { quant_q8_block(|i| t_w2.read_f32(base + i), qh.at(blk * 32), sh.at(blk * 2)) };
                        }
                    }
                });

                // Gather compact draft_output [draft_n_vocab, n_embd] from m.output on GPU (<1 ms)
                draft_output = m.output;
                draft_output.m = draft_n_vocab as u32;
                draft_output.es_q = (draft_n_vocab * out_row_q) as u64;
                draft_output.es_s = (draft_n_vocab * out_row_s) as u64;
                draft_output.es_h = (draft_n_vocab * out_row_h) as u64;
                draft_output.q = wa.alloc(draft_output.es_q as usize).0;
                draft_output.s = if out_row_s != 0 { wa.alloc(draft_output.es_s as usize).0 } else { 0 };
                draft_output.h = if out_row_h != 0 { wa.alloc(draft_output.es_h as usize).0 } else { 0 };

                let spv = find_shader("tree_gather_f32")
                    .unwrap_or_else(|| die!("shader tree_gather_f32 not built"));
                let gpipe = vk.pipeline("tree_gather_f32", spv, PUSH_BYTES as u32, &[256], 16);
                let gcb = vk.begin(true);
                let gather_plane = |src: u64, dst: u64, rbytes: usize| {
                    if rbytes == 0 {
                        return;
                    }
                    let dim_u32 = (rbytes / 4) as u32;
                    const CHUNK: usize = 16384;
                    let mut off = 0usize;
                    while off < draft_n_vocab {
                        let cnt = CHUNK.min(draft_n_vocab - off);
                        let gp = GatherPush {
                            src,
                            dst: dst + (off * rbytes) as u64,
                            idx: b_hot_ids + off as u64 * 4,
                            dim: dim_u32,
                            n: cnt as u32,
                            src_stride: dim_u32,
                            src_off: 0,
                            dst_stride: dim_u32,
                            dst_off: 0,
                            pad0: 0,
                            pad1: 0,
                        };
                        vk.dispatch_bytes(gcb, &gpipe, &push_buf(&gp), dim_u32.div_ceil(256), cnt as u32, 1);
                        off += CHUNK;
                    }
                };
                gather_plane(m.output.q, draft_output.q, out_row_q);
                gather_plane(m.output.s, draft_output.s, out_row_s);
                gather_plane(m.output.h, draft_output.h, out_row_h);
                vk.end(gcb);
                vk.submit_wait(gcb);
                vk.free_cmd(gcb);
            } else {
                let m_w2 = wa.upload_q8(&[t_w2]);
                b_w2_q = m_w2.q;
                b_w2_s = m_w2.s;
            }

            if has_confidence {
                let t_cw = sf.get("confidence_head.proj.weight");
                let t_cb = sf.get("confidence_head.proj.bias");
                b_conf_w = wa.upload_f32(&t_cw);
                conf_b = t_cb.read_f32(0);
            }
        }
        drop(sf);

        // 4. Allocate persistent verified prefix KV caches (full attention across n_ctx)
        let mut kv_bufs = Vec::with_capacity(n_layer);
        let mut k_cache = Vec::with_capacity(n_layer);
        let mut v_cache = Vec::with_capacity(n_layer);
        let mut kv_total = 0usize;
        let half = align256(n_ctx * n_head_kv * head_dim * 2);
        for _ in 0..n_layer {
            let b = vk.alloc(2 * half, "2dsd drafter kv", false);
            k_cache.push(b.addr);
            v_cache.push(b.addr + half as u64);
            kv_bufs.push(b);
            kv_total += 2 * half;
        }

        // 5. Allocate reusable in-flight span KV buffer across all layers
        let span_half = align256(Self::MAX_TOTAL_SPAN * n_head_kv * head_dim * 2);
        let span_kv_buf = vk.alloc(n_layer * 2 * span_half, "2dsd drafter span kv", false);
        let mut sk_cache = Vec::with_capacity(n_layer);
        let mut sv_cache = Vec::with_capacity(n_layer);
        for l in 0..n_layer {
            let sk = span_kv_buf.addr + (l * 2 * span_half) as u64;
            sk_cache.push(sk);
            sv_cache.push(sk + span_half as u64);
        }

        // 6. Allocate scratch activation buffer
        let mut off = 0usize;
        let mut take = |bytes: usize| {
            let o = off;
            off += align256(bytes);
            o
        };
        let max_ctx = Self::MAX_CTX_CHUNK.max(Self::MAX_TOTAL_SPAN);
        let mtq = Self::MAX_TOTAL_Q;
        let mts = Self::MAX_TOTAL_SLOTS;
        let mbl = Self::MAX_BATCH_LEAVES;
        let bl = |k: usize| blob(k as u32) as usize;

        let o_span_feat = take(Self::MAX_TOTAL_SPAN * feat_dim * 4);
        let o_fcq = take(max_ctx * bl(feat_dim));
        let o_fc16 = take(max_ctx * feat_dim * 2);
        let o_ctx_raw = take(max_ctx * n_embd * 4);
        let o_ctx_norm = take(max_ctx * n_embd * 4);
        let o_ctx_normq = take(max_ctx * bl(n_embd));
        let o_ctx16 = take(max_ctx * n_embd * 2);
        let o_kv_tmp = take(max_ctx * 2048 * 4);

        let o_x = take(mtq * n_embd * 4);
        let o_tmp = take(mtq * n_embd * 4);
        let o_x_norm = take(mtq * n_embd * 4);
        let o_xq = take(mtq * bl(n_embd));
        let o_x16 = take(mtq * n_embd.max(3072) * 2);
        let o_qkv = take(mtq * 5120 * 4);
        let o_part = take(mtq * n_head * Self::NSPLIT_MAX * 130 * 4);
        let o_attnq = take(mtq * bl(3072));
        let o_gu = take(mtq * 18432 * 4);
        let o_actq = take(mtq * bl(9216));

        let o_hid_f32 = take(mts * n_embd * 4);
        let o_hidq = take(mts * bl(n_embd));
        let o_hid16 = take(mts * n_embd * 2);
        let o_base_logits = take(mts * draft_n_vocab * 4);

        let o_qpos = take(mtq * 4);
        let o_span_pos = take(Self::MAX_TOTAL_SPAN * 4);
        let o_leaves = take(mbl * 16);
        let o_slot_src = take(mts * 4);
        let o_prev = take(mbl * 4);
        let o_leaf_info = take(mbl * 8);
        let o_wg_max_v = take(mbl * 256 * 4);
        let o_wg_max_i = take(mbl * 256 * 4);
        let o_ind = take((1 + Self::MAX_BLOCK) * 12);

        let act_buf = vk.alloc(off, "2dsd drafter act", false);
        let ba = act_buf.addr;
        let at = |o: usize| ba + o as u64;

        // Host-cached output buffer for drafted tokens & confidences
        let o_out_toks = 0usize;
        let o_out_conf = align256(mts * 4);
        let out_buf = vk.alloc(o_out_conf + align256(mts * 4), "2dsd drafter out", true);

        if verbose {
            eprintln!(
                "2dsd drafter: {} layers, block {}, feat {} ({} taps{}), {}{}, vocab {}{}, weights {:.0} MiB, kv {:.0} MiB, act {:.0} MiB, ready in {:.2} s",
                n_layer,
                block_size,
                feat_dim,
                feature_layers.len(),
                if final_feature { "+final" } else { "" },
                if has_dspark { "dspark-vanilla" } else { "dflash" },
                if has_confidence { "+conf" } else { "" },
                draft_n_vocab,
                if b_hot_ids != 0 { " (hot)" } else { "" },
                wa.used as f64 / 1048576.0,
                kv_total as f64 / 1048576.0,
                act_buf.size as f64 / 1048576.0,
                now_s() - t0
            );
        }

        TwodsdDrafter {
            feature_layers,
            final_feature,
            target_loops,
            block_size,
            feat_dim,
            has_dspark,
            has_confidence,
            first_slot,
            cached_prefix: 0,
            timing: TwodsdDrafterTiming::default(),
            iq1s_grid: m.iq1s_grid,
            n_ctx,
            n_layer,
            n_embd,
            n_head,
            n_head_kv,
            head_dim,
            draft_n_vocab,
            rope_theta,
            eps,
            fc,
            draft_output,
            b_hidden_norm,
            b_norm,
            b_w1,
            b_w2_q,
            b_w2_s,
            b_conf_w,
            b_hot_ids,
            conf_b,
            layers,
            mask_embd,
            _weights_buf: wa.buf,
            _kv_bufs: kv_bufs,
            k_cache,
            v_cache,
            _span_kv_buf: span_kv_buf,
            sk_cache,
            sv_cache,
            b_span_feat: at(o_span_feat),
            b_fcq: at(o_fcq),
            b_fc16: at(o_fc16),
            b_ctx_raw: at(o_ctx_raw),
            b_ctx_norm: at(o_ctx_norm),
            b_ctx_normq: at(o_ctx_normq),
            b_ctx16: at(o_ctx16),
            b_kv_tmp: at(o_kv_tmp),
            b_x: at(o_x),
            b_tmp: at(o_tmp),
            b_x_norm: at(o_x_norm),
            b_xq: at(o_xq),
            b_x16: at(o_x16),
            b_qkv: at(o_qkv),
            b_part: at(o_part),
            b_attnq: at(o_attnq),
            b_gu: at(o_gu),
            b_actq: at(o_actq),
            b_hid_f32: at(o_hid_f32),
            b_hidq: at(o_hidq),
            b_hid16: at(o_hid16),
            b_base_logits: at(o_base_logits),
            b_qpos: at(o_qpos),
            b_span_pos: at(o_span_pos),
            b_leaves: at(o_leaves),
            b_slot_src: at(o_slot_src),
            b_prev: at(o_prev),
            b_leaf_info: at(o_leaf_info),
            b_wg_max_v: at(o_wg_max_v),
            b_wg_max_i: at(o_wg_max_i),
            b_ind: at(o_ind),
            o_ind,
            o_x,
            o_qpos,
            o_span_pos,
            o_leaves,
            o_slot_src,
            o_prev,
            o_leaf_info,
            b_out_toks: out_buf.addr + o_out_toks as u64,
            b_out_conf: out_buf.addr + o_out_conf as u64,
            o_out_toks,
            o_out_conf,
            act_buf,
            out_buf,
            vk,
        }
    }

    pub fn reset(&mut self) {
        self.cached_prefix = 0;
    }

    pub fn truncate(&mut self, n: usize) {
        if n < self.cached_prefix {
            self.cached_prefix = n;
        }
    }

    /// GPU address of contiguous span-feature staging buffer [MAX_TOTAL_SPAN][feat_dim] f32.
    /// The caller (twodsd_runner) gathers all leaves' in-flight span features here before calling draft_many().
    pub fn span_feat_addr(&self) -> u64 {
        self.b_span_feat
    }

    pub fn max_span_rows(&self) -> usize {
        Self::MAX_TOTAL_SPAN
    }

    // ---- host views into act_buf / out_buf ----

    #[inline]
    #[allow(clippy::mut_from_ref)]
    fn act_u32(&self, off: usize, n: usize) -> &mut [u32] {
        // SAFETY: host-visible mapping owned by self; regions are disjoint aligned scratch areas.
        unsafe { std::slice::from_raw_parts_mut(self.act_buf.host.add(off) as *mut u32, n) }
    }

    #[inline]
    #[allow(clippy::mut_from_ref)]
    fn act_f32(&self, off: usize, n: usize) -> &mut [f32] {
        unsafe { std::slice::from_raw_parts_mut(self.act_buf.host.add(off) as *mut f32, n) }
    }

    #[inline]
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
        self.vk.dispatch_bytes(cb, p, &push_buf(push), gx, gy, gz);
        if barrier {
            self.vk.barrier(cb);
        }
    }

    #[inline]
    fn dispatch_indirect<T: Copy>(
        &self,
        cb: vk::CommandBuffer,
        p: &VkPipeline,
        push: &T,
        ind_off: usize,
        barrier: bool,
    ) {
        self.vk.dispatch_indirect_bytes(cb, p, &push_buf(push), self.act_buf.buf, ind_off as u64);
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
        ind_off: Option<usize>,
    ) {
        let mm = if m_rows != 0 { m_rows } else { w.m };
        let p = MvPush {
            wq: w.q,
            ws: w.s,
            wh: w.h,
            wg: self.iq1s_grid,
            x0: x,
            x1: x,
            x2: x,
            y,
            k: w.k,
            m: mm,
            b1: mm,
            b2: mm,
            xstride,
            ystride,
            blk_row: w.blk_row,
            yoff: 0,
            ntok: n as u32,
            ..Default::default()
        };
        let r = if n == 1 { R_ROWS } else { 1 };
        let lpr = lpr_for(w.ty, w.k);
        let rows = MV_WG / lpr * r;
        let pipe = e.pipe(&mvq_name(w.ty, if n == 1 { 1 } else { Engine::NT }, 0, lpr, r), MV_WG, 16, &[]);
        match ind_off {
            Some(o) => self.dispatch_indirect(cb, &pipe, &p, o, barrier),
            None => self.dispatch(cb, &pipe, &p, mm.div_ceil(rows), 1, 1, barrier),
        }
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
        ind_off: Option<usize>,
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
        match ind_off {
            Some(o) => self.dispatch_indirect(cb, &pipe, &p, o, barrier),
            None => self.dispatch(cb, &pipe, &p, (n as u32).div_ceil(128), r_end.div_ceil(64), 1, barrier),
        }
    }

    fn to_f16_run(&self, e: &mut Engine, cb: vk::CommandBuffer, x: u64, n_elems: u32, y: u64) {
        let p = ToF16Push { x, y, n8: n_elems / 8, pad: 0 };
        let pipe = e.pipe("to_f16", 256, 16, &[]);
        self.dispatch(cb, &pipe, &p, p.n8.div_ceil(256), 1, 1, true);
    }

    #[allow(clippy::too_many_arguments)]
    fn project_context_cb(
        &self,
        e: &mut Engine,
        cb: vk::CommandBuffer,
        feat_addr: u64,
        feat_stride_floats: u32,
        n: usize,
        pos_addr: u64,
        pos0: u32,
        dst0: u32,
        to_prefix: bool,
    ) {
        let feat_dim = self.feat_dim as u32;
        let n_embd = self.n_embd as u32;
        let use_xmx = n > Engine::NT && self.vk.has_coopmat && feat_stride_floats == feat_dim;
        // 1. fc: [n, feat_dim] -> [n, 2304]
        if use_xmx {
            self.to_f16_run(e, cb, feat_addr, n as u32 * feat_dim, self.b_fc16);
            self.xmx_run(e, cb, &self.fc, self.b_fc16, feat_dim, n_embd, self.b_ctx_raw, n_embd, n, true, None);
        } else {
            let qp = FcQuantPush { x: feat_addr, oq: self.b_fcq, k: feat_dim, n: n as u32, x_stride: feat_stride_floats, pad0: 0 };
            let pipe = e.pipe("twodsd_fc_quant", 256, 32, &[]);
            self.dispatch(cb, &pipe, &qp, feat_dim.div_ceil(256), n as u32, 1, true);
            self.mvq_run(e, cb, &self.fc, self.b_fcq, blob(feat_dim), self.b_ctx_raw, n_embd, n_embd, n, true, None);
        }

        // 2. hidden_norm
        let np = ElemNormPush {
            x: self.b_ctx_raw,
            add: 0,
            nw: self.b_hidden_norm,
            o: if use_xmx { self.b_ctx_norm } else { 0 },
            oq: if use_xmx { 0 } else { self.b_ctx_normq },
            x_off: 0,
            pad0: 0,
        };
        let pipe = e.pipe("dspark_elem_norm", 576, 16, &[]);
        self.dispatch(cb, &pipe, &np, n as u32, 1, 1, true);
        if use_xmx {
            self.to_f16_run(e, cb, self.b_ctx_norm, n as u32 * n_embd, self.b_ctx16);
        }

        // 3. Per-layer KV projection + K RMSNorm + NeoX RoPE + f16 store
        for l in 0..self.n_layer {
            let ly = &self.layers[l];
            if use_xmx {
                self.xmx_run(e, cb, &ly.kv, self.b_ctx16, n_embd, 2048, self.b_kv_tmp, 2048, n, true, None);
            } else {
                self.mvq_run(e, cb, &ly.kv, self.b_ctx_normq, blob(n_embd), self.b_kv_tmp, 2048, 2048, n, true, None);
            }
            let kp = KvRopePush {
                kv: self.b_kv_tmp,
                knorm: ly.k_norm,
                kc: if to_prefix { self.k_cache[l] } else { self.sk_cache[l] },
                vc: if to_prefix { self.v_cache[l] } else { self.sv_cache[l] },
                pos: pos_addr,
                dst_row: 0,
                pos0,
                dst0,
                n: n as u32,
                pad0: 0,
                rope_theta: self.rope_theta,
                eps: self.eps,
            };
            let pipe = e.pipe("twodsd_kv_rope_store", 128, 16, &[]);
            self.dispatch(cb, &pipe, &kp, n as u32, self.n_head_kv as u32, 1, true);
        }
    }

    /// Project n verified loop-R feature rows [n][feat_dim] (GPU address) into prefix KV cache at [pos0, pos0 + n).
    pub fn extend_prefix(&mut self, e: &mut Engine, feat_addr: u64, feat_stride_floats: u32, pos0: usize, n: usize) {
        if n == 0 {
            return;
        }
        if pos0 + n > self.n_ctx {
            die!("twodsd_drafter::extend_prefix: pos {} + {} > n_ctx {}", pos0, n, self.n_ctx);
        }
        let t0 = now_s();
        let mut off = 0usize;
        while off < n {
            let c = (n - off).min(Self::MAX_CTX_CHUNK);
            let src = feat_addr + off as u64 * feat_stride_floats as u64 * 4;
            let cb = self.vk.begin(true);
            self.project_context_cb(e, cb, src, feat_stride_floats, c, 0, (pos0 + off) as u32, (pos0 + off) as u32, true);
            self.vk.end(cb);
            self.vk.submit_wait(cb);
            self.vk.free_cmd(cb);
            off += Self::MAX_CTX_CHUNK;
        }
        self.cached_prefix = self.cached_prefix.max(pos0 + n);
        self.timing.extend_s += now_s() - t0;
        self.timing.extend_calls += 1;
        self.timing.extend_rows += n as i32;
    }

    fn draft_batch_chunk(
        &mut self,
        m: &Model,
        e: &mut Engine,
        prefix_len: usize,
        reqs: &[TwodsdDraftReq],
        outs: &mut [TwodsdDraftOut],
        conf_thresh: f32,
    ) {
        let n_leaves = reqs.len();
        let n_embd = self.n_embd;
        // 1. Pack query rows, positions, leaf descriptors, span positions, and output slot indices on host
        let mut total_q = 0usize;
        let mut total_slots = 0usize;
        let mut max_slots = 0usize;

        let mut min_span_off = usize::MAX;
        let mut max_span_end = 0usize;
        for r in reqs {
            if r.span_len > 0 {
                min_span_off = min_span_off.min(r.span_off);
                max_span_end = max_span_end.max(r.span_off + r.span_len);
            }
        }
        let chunk_span = max_span_end.saturating_sub(min_span_off);
        if chunk_span > Self::MAX_TOTAL_SPAN {
            die!("twodsd_drafter: chunk_span {} > {}", chunk_span, Self::MAX_TOTAL_SPAN);
        }
        let h_span_pos = self.act_u32(self.o_span_pos, Self::MAX_TOTAL_SPAN);
        h_span_pos[..chunk_span].fill(0);
        let h_x = self.act_f32(self.o_x, Self::MAX_TOTAL_Q * n_embd);
        let h_qpos = self.act_u32(self.o_qpos, Self::MAX_TOTAL_Q);
        let h_leaves = self.act_u32(self.o_leaves, Self::MAX_BATCH_LEAVES * 4);
        let h_prev = self.act_u32(self.o_prev, Self::MAX_BATCH_LEAVES);
        let h_leaf_info = self.act_u32(self.o_leaf_info, Self::MAX_BATCH_LEAVES * 2);
        let h_slot_src = self.act_u32(self.o_slot_src, Self::MAX_TOTAL_SLOTS);

        for (li, r) in reqs.iter().enumerate() {
            if r.k < 2 || r.k > self.block_size {
                die!("twodsd_drafter: invalid k={} (block_size={})", r.k, self.block_size);
            }
            let n_draft = r.k - 1;
            let q_len = if self.first_slot == 1 { r.k } else { n_draft };
            let anchor_pos = prefix_len + r.span_len;
            let rel_span_off = if r.span_len > 0 { r.span_off - min_span_off } else { 0 };

            // Span positions: [prefix_len, prefix_len + span_len)
            for s in 0..r.span_len {
                h_span_pos[rel_span_off + s] = (prefix_len + s) as u32;
            }

            // Block embeddings: row 0 = embed(head), rows 1..q_len-1 = mask_embd
            m.embed(r.head, &mut h_x[total_q * n_embd..(total_q + 1) * n_embd]);
            h_qpos[total_q] = anchor_pos as u32;
            for q in 1..q_len {
                h_x[(total_q + q) * n_embd..(total_q + q + 1) * n_embd].copy_from_slice(&self.mask_embd);
                h_qpos[total_q + q] = (anchor_pos + q) as u32;
            }

            h_leaves[li * 4] = total_q as u32;
            h_leaves[li * 4 + 1] = q_len as u32;
            h_leaves[li * 4 + 2] = rel_span_off as u32;
            h_leaves[li * 4 + 3] = r.span_len as u32;

            h_prev[li] = r.head as u32;
            h_leaf_info[li * 2] = total_slots as u32;
            h_leaf_info[li * 2 + 1] = n_draft as u32;

            for s in 0..n_draft {
                h_slot_src[total_slots + s] = (total_q + self.first_slot + s) as u32;
            }

            total_q += q_len;
            total_slots += n_draft;
            max_slots = max_slots.max(n_draft);
        }

        let vkc = Arc::clone(&self.vk);
        let cb = vkc.begin(true);
        let n_embd_u = n_embd as u32;
        let tq = total_q as u32;

        // 2. Project in-flight span features (if any) into sk_cache / sv_cache
        if chunk_span > 0 {
            let span_src = self.b_span_feat + (min_span_off * self.feat_dim * 4) as u64;
            self.project_context_cb(e, cb, span_src, self.feat_dim as u32, chunk_span, self.b_span_pos, 0, 0, false);
        }

        // 3. 5-layer bidirectional block transformer across all leaves
        let nsplit = (Self::NSPLIT_MAX as u32).min(1u32.max((prefix_len as u32).div_ceil(128)));
        let q_xmx = total_q > 16 && vkc.has_coopmat;

        for l in 0..self.n_layer {
            let ly = self.layers[l];

            let np0 = ElemNormPush {
                x: self.b_x,
                add: if l == 0 { 0 } else { self.b_tmp },
                nw: ly.input_norm,
                o: if q_xmx { self.b_x_norm } else { 0 },
                oq: if q_xmx { 0 } else { self.b_xq },
                x_off: 0,
                pad0: 0,
            };
            let pipe = e.pipe("dspark_elem_norm", 576, 16, &[]);
            self.dispatch(cb, &pipe, &np0, tq, 1, 1, true);

            if q_xmx {
                self.to_f16_run(e, cb, self.b_x_norm, tq * n_embd_u, self.b_x16);
                self.xmx_run(e, cb, &ly.qkv, self.b_x16, n_embd_u, 5120, self.b_qkv, 5120, total_q, true, None);
            } else {
                self.mvq_run(e, cb, &ly.qkv, self.b_xq, blob(n_embd_u), self.b_qkv, 5120, 5120, total_q, true, None);
            }

            let rp = QkRopeVarPush {
                qkv: self.b_qkv,
                qnorm: ly.q_norm,
                knorm: ly.k_norm,
                pos: self.b_qpos,
                total_q: tq,
                pad0: 0,
                rope_theta: self.rope_theta,
                eps: self.eps,
            };
            let pipe = e.pipe("twodsd_qk_rope_var", 128, 16, &[]);
            self.dispatch(cb, &pipe, &rp, tq, (self.n_head + self.n_head_kv) as u32, 1, true);

            let ap = DrafterAttnPush {
                qkv: self.b_qkv,
                pk: self.k_cache[l],
                pv: self.v_cache[l],
                sk: self.sk_cache[l],
                sv: self.sv_cache[l],
                leaves: self.b_leaves,
                part: self.b_part,
                prefix_len: prefix_len as u32,
                nsplit,
                scale: 1.0 / (self.head_dim as f32).sqrt(),
                pad0: 0,
            };
            let pipe = e.pipe("twodsd_attn", 384, 16, &[]);
            self.dispatch(cb, &pipe, &ap, self.n_head_kv as u32, nsplit, n_leaves as u32, true);

            let cp = CombPush { part: self.b_part, outq: self.b_attnq, nsplit, pad0: 0 };
            let pipe = e.pipe("dspark_attn_combine", 128, 32, &[]);
            self.dispatch(cb, &pipe, &cp, self.n_head as u32, tq, 1, true);

            self.mvq_run(e, cb, &ly.wo, self.b_attnq, blob(3072), self.b_tmp, n_embd_u, n_embd_u, total_q, true, None);

            let np1 = ElemNormPush {
                x: self.b_x,
                add: self.b_tmp,
                nw: ly.post_norm,
                o: if q_xmx { self.b_x_norm } else { 0 },
                oq: if q_xmx { 0 } else { self.b_xq },
                x_off: 0,
                pad0: 0,
            };
            let pipe = e.pipe("dspark_elem_norm", 576, 16, &[]);
            self.dispatch(cb, &pipe, &np1, tq, 1, 1, true);

            if q_xmx {
                self.to_f16_run(e, cb, self.b_x_norm, tq * n_embd_u, self.b_x16);
                self.xmx_run(e, cb, &ly.gate_up, self.b_x16, n_embd_u, 18432, self.b_gu, 18432, total_q, true, None);
            } else {
                self.mvq_run(e, cb, &ly.gate_up, self.b_xq, blob(n_embd_u), self.b_gu, 18432, 18432, total_q, true, None);
            }

            let sp = ElemSwigluPush { gu: self.b_gu, oq: self.b_actq };
            let pipe = e.pipe("dspark_elem_swiglu", 256, 32, &[]);
            self.dispatch(cb, &pipe, &sp, 36, tq, 1, true);

            self.mvq_run(e, cb, &ly.down, self.b_actq, blob(9216), self.b_tmp, n_embd_u, n_embd_u, total_q, true, None);
        }

        // 4. Final residual + norm across all total_q rows -> gather the total_slots draft hidden states
        let npf = ElemNormPush { x: self.b_x, add: self.b_tmp, nw: self.b_norm, o: self.b_x_norm, oq: 0, x_off: 0, pad0: 0 };
        let pipe = e.pipe("dspark_elem_norm", 576, 16, &[]);
        self.dispatch(cb, &pipe, &npf, tq, 1, 1, true);

        let gp = GatherPush {
            src: self.b_x_norm,
            dst: self.b_hid_f32,
            idx: self.b_slot_src,
            dim: n_embd_u,
            n: total_slots as u32,
            src_stride: n_embd_u,
            src_off: 0,
            dst_stride: n_embd_u,
            dst_off: 0,
            pad0: 0,
            pad1: 0,
        };
        let pipe = e.pipe("tree_gather_f32", 256, 16, &[]);
        self.dispatch(cb, &pipe, &gp, n_embd_u.div_ceil(256), total_slots as u32, 1, true);

        // 5. Project draft hidden states through target LM head (or compact hot-vocab LM head; raw logits, NO softcap!)
        // When confidence gating is enabled, pre-check conf[0] on GPU: if all leaves fail, skip LM head + all Markov scans!
        let lm_mat = if self.b_hot_ids != 0 { self.draft_output } else { m.output };
        let use_gate = self.has_dspark && self.has_confidence && conf_thresh > 0.0;
        let lm_xmx = total_slots > Engine::NT && vkc.has_coopmat;
        let dnv = self.draft_n_vocab as u32;
        if use_gate {
            let (lm_gx, lm_gy) = if lm_xmx {
                ((total_slots as u32).div_ceil(128), dnv.div_ceil(64))
            } else {
                let r = if total_slots == 1 { R_ROWS } else { 1 };
                let lpr = lpr_for(lm_mat.ty, lm_mat.k);
                let rows = MV_WG / lpr * r;
                (dnv.div_ceil(rows), 1)
            };
            let mg = MarkovGatePush {
                hid: self.b_hid_f32,
                w1: self.b_w1,
                conf_w: self.b_conf_w,
                prev: self.b_prev,
                leaf_info: self.b_leaf_info,
                out_conf: self.b_out_conf,
                ind: self.b_ind,
                n_leaves: n_leaves as u32,
                max_slots: max_slots as u32,
                lm_gx,
                lm_gy,
                conf_b: self.conf_b,
                conf_thresh,
            };
            let pipe = e.pipe("twodsd_markov_gate", 256, 16, &[]);
            self.dispatch(cb, &pipe, &mg, 1, 1, 1, false);
            vkc.barrier_full(cb);
        }

        let lm_ind = if use_gate { Some(self.o_ind) } else { None };
        if lm_xmx {
            self.to_f16_run(e, cb, self.b_hid_f32, total_slots as u32 * n_embd_u, self.b_hid16);
            self.xmx_run(e, cb, &lm_mat, self.b_hid16, n_embd_u, dnv, self.b_base_logits, dnv, total_slots, true, lm_ind);
        } else {
            let hqp = FcQuantPush {
                x: self.b_hid_f32,
                oq: self.b_hidq,
                k: n_embd_u,
                n: total_slots as u32,
                x_stride: n_embd_u,
                pad0: 0,
            };
            let pipe = e.pipe("twodsd_fc_quant", 256, 32, &[]);
            self.dispatch(cb, &pipe, &hqp, n_embd_u.div_ceil(256), total_slots as u32, 1, true);
            self.mvq_run(e, cb, &lm_mat, self.b_hidq, blob(n_embd_u), self.b_base_logits, dnv, dnv, total_slots, true, lm_ind);
        }

        // 6. Sequential Markov head (+ confidence head) or plain argmax
        if self.has_dspark {
            for s in 0..max_slots {
                let mp0 = MarkovP0Push {
                    w1: self.b_w1,
                    w2q: self.b_w2_q,
                    w2s: self.b_w2_s,
                    base: self.b_base_logits,
                    prev: self.b_prev,
                    leaf_info: self.b_leaf_info,
                    wg_max_v: self.b_wg_max_v,
                    wg_max_i: self.b_wg_max_i,
                    n_vocab: dnv,
                    slot: s as u32,
                    pad0: 0,
                    pad1: 0,
                };
                let pipe = e.pipe("twodsd_markov_p0", 128, 16, &[]);
                if use_gate {
                    self.dispatch_indirect(cb, &pipe, &mp0, self.o_ind + (1 + s) * 12, true);
                } else {
                    self.dispatch(cb, &pipe, &mp0, 256, n_leaves as u32, 1, true);
                }

                let chain = use_gate && s + 1 < max_slots;
                let mp1 = MarkovP1Push {
                    wg_max_v: self.b_wg_max_v,
                    wg_max_i: self.b_wg_max_i,
                    prev: self.b_prev,
                    leaf_info: self.b_leaf_info,
                    hid: self.b_hid_f32,
                    w1: self.b_w1,
                    conf_w: if self.has_confidence { self.b_conf_w } else { 0 },
                    out_toks: self.b_out_toks,
                    out_conf: self.b_out_conf,
                    ind_next: if chain { self.b_ind + (1 + s + 1) as u64 * 12 } else { 0 },
                    hot_ids: self.b_hot_ids,
                    slot: s as u32,
                    max_slots: max_slots as u32,
                    gate_mode: use_gate as u32,
                    pad0: 0,
                    conf_b: self.conf_b,
                    conf_thresh,
                };
                let pipe = e.pipe("twodsd_markov_p1", 256, 16, &[]);
                if chain {
                    self.dispatch(cb, &pipe, &mp1, 1, n_leaves as u32, 1, false);
                    vkc.barrier_full(cb);
                } else {
                    self.dispatch(cb, &pipe, &mp1, 1, n_leaves as u32, 1, true);
                }
            }
        } else {
            let ap = ArgmaxPush {
                logits: self.b_base_logits,
                out_ids: self.b_out_toks,
                n_rows: total_slots as u32,
                n_vocab: dnv,
                softcap: 0.0,
                pad0: 0,
            };
            let pipe = e.pipe("tree_softcap_argmax", 256, 16, &[]);
            self.dispatch(cb, &pipe, &ap, total_slots as u32, 1, 1, true);
        }

        vkc.end(cb);
        vkc.submit_wait(cb);
        vkc.free_cmd(cb);

        // 7. Unpack results on host
        let mts = Self::MAX_TOTAL_SLOTS;
        let (h_out_toks, h_out_conf) = unsafe {
            (
                std::slice::from_raw_parts(self.out_buf.host.add(self.o_out_toks) as *const u32, mts),
                std::slice::from_raw_parts(self.out_buf.host.add(self.o_out_conf) as *const f32, mts),
            )
        };
        let mut slot_cursor = 0usize;
        for (li, (r, out)) in reqs.iter().zip(outs.iter_mut()).enumerate() {
            let n_draft = r.k - 1;
            out.tokens.resize(n_draft, 0);
            out.confidence.resize(n_draft, 0.0);
            for s in 0..n_draft {
                if self.has_dspark {
                    out.tokens[s] = h_out_toks[li * max_slots + s] as i32;
                    out.confidence[s] = h_out_conf[li * max_slots + s];
                } else {
                    out.tokens[s] = h_out_toks[slot_cursor + s] as i32;
                    out.confidence[s] = 1.0;
                }
            }
            slot_cursor += n_draft;
        }
    }

    /// Draft multiple leaves in one (or chunked <= MAX_BATCH_LEAVES) GPU batch.
    /// All leaves share verified prefix [0, prefix_len); each leaf reads its span rows from span_feat_addr()
    /// at [req.span_off, req.span_off + req.span_len).
    pub fn draft_many(
        &mut self,
        m: &Model,
        e: &mut Engine,
        prefix_len: usize,
        reqs: &[TwodsdDraftReq],
        conf_thresh: f32,
    ) -> Vec<TwodsdDraftOut> {
        let mut outs = vec![TwodsdDraftOut::default(); reqs.len()];
        if reqs.is_empty() {
            return outs;
        }
        let t0 = now_s();
        for (rc, oc) in reqs.chunks(Self::MAX_BATCH_LEAVES).zip(outs.chunks_mut(Self::MAX_BATCH_LEAVES)) {
            self.draft_batch_chunk(m, e, prefix_len, rc, oc, conf_thresh);
        }
        self.timing.draft_s += now_s() - t0;
        self.timing.draft_batches += 1;
        self.timing.draft_leaves += reqs.len() as i32;
        outs
    }
}
