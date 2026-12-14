//! Multi-pass Inkling 2 tree runner for 2DSD (prelude, mixed-pass core 1..R, per-depth coda readouts,
//! tree KV & short-conv planes, feature-tap capture, commit/release).

use std::collections::HashMap;
use std::sync::Arc;

use ash::vk as avk;

use crate::die;
use crate::engine::{
    CombPush, CtrlPush, DMmPush, DnXmxPush, Engine, GuMmPush, GuPush, GuXmxPush, KvType, MvqEpi, QKV_STRIDE,
    RoutePush, RouterMmPush, RouterPush, TopkPush, CONV_CH, MAX_EXPERT, MV_WG, R_ROWS, blob, lpr_for, moe_tname, states_with,
};
use crate::model::{HParams, Model};
use crate::twodsd_drafter::TwodsdDrafter;
use crate::util::now_s;
use crate::vk::{VkBuffer, VkContext};

#[derive(Clone, Copy, Debug, Default)]
pub struct TwodsdNodeReg {
    pub node_id: i32,
    /// -1 => parent is the last verified prefix token
    pub parent_id: i32,
    pub token: i32,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct TwodsdRunnerTiming {
    pub prefill_s: f64,
    pub advance_s: f64,
    pub commit_s: f64,
    pub span_s: f64,
    pub advance_calls: i32,
    pub advance_cells: i32,
    pub peak_live_nodes: i32,
}

/// Result of [`TwodsdRunner::advance_nodes`].
#[derive(Clone, Debug, Default)]
pub struct AdvanceOut {
    /// indices into `node_ids` whose new depth is a readout depth
    pub readout_rows: Vec<usize>,
    /// argmax token per readout row
    pub argmax: Vec<i32>,
    /// `[readout_rows.len() * n_vocab]` softcapped logits (only when `need_logits`)
    pub logits: Vec<f32>,
}

/// Result of [`TwodsdRunner::advance_full`].
#[derive(Clone, Debug, Default)]
pub struct AdvanceFullOut {
    pub argmax: Vec<i32>,
    pub logits: Vec<f32>,
}

#[derive(Clone, Copy, Debug)]
struct NodeInfo {
    slot: i32,
    parent_id: i32,
    token: i32,
    pos: i32,
    depth: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct PlaneDescGpu {
    pk: u64,
    pv: u64,
    pconv: u64,
    tk: u64,
    tv: u64,
    tconv: u64,
    cells: u64,
    tree_cells: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct CommitJobGpu {
    plane_desc: u64,
    slot: u32,
    pos: u32,
}

#[derive(Clone, Copy, Default)]
struct LaterCtx {
    /// 0 = all fresh, n_rows = all later, else mixed
    n_later: usize,
    /// [n_later] u32 indices into the active batch (mixed)
    b_idx: u64,
    /// [n_later][E] f32
    b_h12: u64,
    /// [n_later][E] f32
    b_o17: u64,
}

// ---- push constants (shaders/tree_ops.comp, attn_prep_tree.comp, attn_tree.comp, conv_res_tree.comp) ----

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct GatherScatterPush {
    src: u64,
    dst: u64,
    idx: u64,
    dim: u32,
    n: u32,
    src_stride: u32,
    src_off: u32,
    dst_stride: u32,
    dst_off: u32,
    pad0: u32,
    pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct CommitPush {
    jobs: u64,
    n_jobs: u32,
    ring: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct ArgmaxPush {
    logits: u64,
    out_ids: u64,
    n_rows: u32,
    n_vocab: u32,
    softcap: f32,
    pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct AttnPrepTreePush {
    qkv: u64,
    planes: u64,
    meta: u64,
    kconv: u64,
    vconv: u64,
    qclip: u64,
    rclip: u64,
    qout: u64,
    rout: u64,
    ntok: u32,
    ring: u32,
    full: u32,
    pad0: u32,
    alpha: f32,
    inv_floor: f32,
    qk_clip: f32,
    rel_clip: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct AttnTreePush {
    q: u64,
    r: u64,
    qkv: u64,
    planes: u64,
    meta: u64,
    relb: u64,
    part: u64,
    prefix_len: u32,
    ntok: u32,
    window: u32,
    extent: u32,
    nsplit: u32,
    pad0: u32,
    scale: f32,
    pad1: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct ConvResTreePush {
    mo: u64,
    y: u64,
    res: u64,
    planes: u64,
    meta: u64,
    cw: u64,
    wts: u64,
    m: u32,
    n_used: u32,
    ntok: u32,
    ring: u32,
    chan_off: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

const _: () = {
    assert!(size_of::<PlaneDescGpu>() == 64);
    assert!(size_of::<CommitJobGpu>() == 16);
    assert!(size_of::<GatherScatterPush>() == 56);
    assert!(size_of::<CommitPush>() == 16);
    assert!(size_of::<ArgmaxPush>() == 32);
    assert!(size_of::<AttnPrepTreePush>() == 104);
    assert!(size_of::<AttnTreePush>() == 88);
    assert!(size_of::<ConvResTreePush>() == 88);
};

const META_STRIDE: usize = 80;
const IDX_CAP: usize = 8192;
const MOE_MM_MAX: usize = 64;

#[inline]
fn align256(n: usize) -> usize {
    (n + 255) & !255usize
}

/// Tree-runner dispatch helpers on the engine's open command buffer (methods so call sites may read engine fields
/// in their arguments).
trait TreeOps {
    #[allow(clippy::too_many_arguments)]
    fn push<T: Copy>(&mut self, name: &str, wg: u32, sg: u32, push: &T, gx: u32, gy: u32, gz: u32, barrier: bool);
    #[allow(clippy::too_many_arguments)]
    fn push_indirect<T: Copy>(&mut self, name: &str, wg: u32, sg: u32, push: &T, ind_off: u64, barrier: bool, pre_barrier: bool);
    #[allow(clippy::too_many_arguments)]
    fn gather_f32(&mut self, src: u64, dst: u64, idx: u64, dim: u32, n: u32, src_stride: u32, src_off: u32, dst_stride: u32, dst_off: u32);
    #[allow(clippy::too_many_arguments)]
    fn scatter_f32(&mut self, src: u64, dst: u64, idx: u64, dim: u32, n: u32, src_stride: u32, src_off: u32, dst_stride: u32, dst_off: u32);
    fn tree_ctrl(&mut self, c: &CtrlPush, nc: usize, nchan: u32);
}

impl TreeOps for Engine {
    fn push<T: Copy>(&mut self, name: &str, wg: u32, sg: u32, push: &T, gx: u32, gy: u32, gz: u32, barrier: bool) {
        let p = self.pipe(name, wg, sg, &[]);
        self.dispatch(&p, push, gx, gy, gz, barrier);
    }

    fn push_indirect<T: Copy>(&mut self, name: &str, wg: u32, sg: u32, push: &T, ind_off: u64, barrier: bool, pre_barrier: bool) {
        let p = self.pipe(name, wg, sg, &[]);
        self.dispatch_indirect(&p, push, ind_off, barrier, pre_barrier);
    }

    /// DST[t] = SRC[IDX[t]] (IDX = 0: identity), `dim` floats per row
    fn gather_f32(&mut self, src: u64, dst: u64, idx: u64, dim: u32, n: u32, src_stride: u32, src_off: u32, dst_stride: u32, dst_off: u32) {
        if n == 0 || dim == 0 {
            return;
        }
        let p = GatherScatterPush { src, dst, idx, dim, n, src_stride, src_off, dst_stride, dst_off, pad0: 0, pad1: 0 };
        self.push("tree_gather_f32", 256, 16, &p, dim.div_ceil(256), n, 1, true);
    }


    /// DST[IDX[t]] = SRC[t] (IDX = 0: identity), `dim` floats per row
    fn scatter_f32(&mut self, src: u64, dst: u64, idx: u64, dim: u32, n: u32, src_stride: u32, src_off: u32, dst_stride: u32, dst_off: u32) {
        if n == 0 || dim == 0 {
            return;
        }
        let p = GatherScatterPush { src, dst, idx, dim, n, src_stride, src_off, dst_stride, dst_off, pad0: 0, pad1: 0 };
        self.push("tree_scatter_f32", 256, 16, &p, dim.div_ceil(256), n, 1, true);
    }

    /// q/k/v (nchan = 3) or ffn (nchan = 1) loop controllers over `nc` rows
    fn tree_ctrl(&mut self, c: &CtrlPush, nc: usize, nchan: u32) {
        let emb = self.hp.n_embd as u32;
        if nc > Engine::NT {
            let ttiles = (nc as u32).div_ceil(64);
            self.push("ctrl_down_xmx", 256, 16, c, ttiles, nchan, 1, true);
            self.push("ctrl_apply_xmx", 256, 16, c, ttiles, emb / 32, nchan, true);
        } else {
            let tt: u32 = if nc == 1 { 1 } else { 8 };
            let tiles = (nc as u32).div_ceil(tt);
            let rank = self.hp.gate_rank as u32;
            self.push(&format!("ctrl_down_t{tt}"), 64, 16, c, rank, nchan, tiles, true);
            self.push(&format!("ctrl_apply_t{tt}"), 256, 16, c, emb.div_ceil(256), nchan, tiles, true);
        }
    }
}

pub struct TwodsdRunner {
    pub r: i32,
    pub prefix_length: usize,
    pub max_len: usize,
    pub feat_dim: usize,
    pub readout_depths: Vec<i32>,
    pub timing: TwodsdRunnerTiming,

    vk: Arc<VkContext>,
    hp: HParams,

    tap_of_layer: Vec<i32>,
    final_feature: bool,
    final_tap_idx: i32,

    depth_to_ro_idx: Vec<i32>,
    depth_to_early_idx: Vec<i32>,
    n_planes: usize,
    /// per plane: sliding-window layer (selects the plane's KV storage under `KvType::Mixed`)
    plane_swa: Vec<bool>,

    extra_kv_bufs: Vec<VkBuffer>,
    extra_conv_buf: Option<VkBuffer>,
    _tree_kv_bufs: Vec<VkBuffer>,
    _tree_conv_buf: VkBuffer,
    planes_buf: VkBuffer,

    state_buf: VkBuffer,
    b_node_b0: u64,
    b_node_pre: u64,
    b_node_h12: u64,
    b_node_o17: u64,
    b_node_feat: u64,
    b_prefill_feat: u64,
    b_commit_feat: u64,
    b_work_b0: u64,
    b_work_pre: u64,
    b_work_h12: u64,
    b_work_o17: u64,
    b_later_h12: u64,
    b_later_o17: u64,
    b_sub_cur: u64,
    b_sub_invc: u64,
    b_sub_ctl: u64,
    b_row_meta: u64,
    b_idx_buf: u64,
    b_commit_jobs: u64,

    o_row_meta: usize,
    o_idx: usize,
    o_commit_jobs: usize,
    idx_cursor: usize,

    logits_buf: VkBuffer,
    logits_host_buf: Option<VkBuffer>,
    argmax_buf: VkBuffer,
    prefill_last_logits: Vec<f32>,

    nodes: HashMap<i32, NodeInfo>,
    free_slots: Vec<i32>,
}

impl TwodsdRunner {
    pub const MAX_NODES: usize = 128;
    pub const MAX_PATH: usize = 64;
    pub const LOGIT_CHUNK: usize = 32;
    pub const PREFILL_FEAT_CHUNK: usize = 512;

    pub fn new(
        m: &Model,
        e: &Engine,
        vk: Arc<VkContext>,
        readout_depths: &[i32],
        feature_layers: &[i32],
        final_feature: bool,
        verbose: bool,
    ) -> Self {
        const MN: usize = TwodsdRunner::MAX_NODES;
        let hp = m.hp.clone();
        let r = hp.n_passes as i32;
        let n_layer = hp.n_layer;
        let loop_end = hp.loop_end;

        let mut readout_depths = readout_depths.to_vec();
        readout_depths.sort_unstable();
        readout_depths.dedup();
        if readout_depths.is_empty() || *readout_depths.last().unwrap() != r || readout_depths[0] < 1 {
            die!("twodsd_runner: invalid readout_depths (must be in [1..R] and include R={r})");
        }

        let mut depth_to_ro_idx = vec![-1i32; r as usize + 1];
        let mut depth_to_early_idx = vec![-1i32; r as usize + 1];
        let mut early_depths: Vec<i32> = Vec::new();
        for (i, &d) in readout_depths.iter().enumerate() {
            depth_to_ro_idx[d as usize] = i as i32;
            if d < r {
                depth_to_early_idx[d as usize] = early_depths.len() as i32;
                early_depths.push(d);
            }
        }

        let mut tap_of_layer = vec![-1i32; n_layer];
        for (i, &fl) in feature_layers.iter().enumerate() {
            if fl < 0 || fl as usize >= n_layer {
                die!("twodsd_runner: invalid feature layer {fl}");
            }
            tap_of_layer[fl as usize] = i as i32;
        }
        let final_tap_idx = if final_feature { feature_layers.len() as i32 } else { -1 };
        let feat_dim = (feature_layers.len() + usize::from(final_feature)) * hp.n_embd;

        let base_slots = hp.n_slots();
        let coda_len = n_layer - loop_end;
        let n_extra = early_depths.len() * coda_len;
        let n_planes = base_slots + n_extra;
        let ring = Engine::RING;
        let conv_ch = CONV_CH as usize;
        let n_head_kv = hp.n_head_kv;

        // 1. extra prefix KV/conv buffers for early coda depths (< R)
        let mut extra_kv_bytes = 0usize;
        let mut extra_kv_bufs: Vec<VkBuffer> = Vec::with_capacity(n_extra);
        let mut extra_conv_buf: Option<VkBuffer> = None;
        if n_extra > 0 {
            let b = vk.alloc(n_extra * ring * conv_ch * 4, "2dsd extra conv", false);
            // SAFETY: host-mapped allocation of b.size bytes
            unsafe { std::ptr::write_bytes(b.host, 0, b.size) };
            extra_conv_buf = Some(b);
            for _ in 0..early_depths.len() {
                for c in 0..coda_len {
                    let ip = loop_end + c;
                    let pcells = if hp.is_swa[ip] { e.swa_cells } else { e.n_ctx };
                    let rows = pcells * n_head_kv;
                    let plane_sz = align256(rows * e.kv.code_bytes(hp.is_swa[ip]));
                    extra_kv_bufs.push(vk.alloc(2 * plane_sz, "2dsd extra kv", false));
                    extra_kv_bytes += 2 * plane_sz;
                }
            }
        }

        // 2. tree KV + tree conv buffers for all planes (MAX_NODES cells per plane)
        let tree_rows = MN * n_head_kv;
        let plane_swa: Vec<bool> = (0..n_planes)
            .map(|p| if p < base_slots { e.slot_swa[p] } else { hp.is_swa[loop_end + (p - base_slots) % coda_len] })
            .collect();
        let mut tree_kv_bufs: Vec<VkBuffer> = Vec::with_capacity(n_planes);
        let mut tree_kv_bytes = 0usize;
        for &swa in &plane_swa {
            let tree_plane_sz = align256(tree_rows * e.kv.code_bytes(swa));
            tree_kv_bufs.push(vk.alloc(2 * tree_plane_sz, "2dsd tree kv", false));
            tree_kv_bytes += 2 * tree_plane_sz;
        }
        let tree_conv_buf = vk.alloc(n_planes * MN * conv_ch * 4, "2dsd tree conv", false);
        // SAFETY: host-mapped allocation of size bytes
        unsafe { std::ptr::write_bytes(tree_conv_buf.host, 0, tree_conv_buf.size) };

        // 3. GPU plane descriptor table (64 B / plane)
        let planes_buf = vk.alloc(n_planes * size_of::<PlaneDescGpu>(), "2dsd planes", false);
        {
            // SAFETY: planes_buf holds n_planes descriptors, host-mapped and 256-aligned
            let pd = unsafe { std::slice::from_raw_parts_mut(planes_buf.host as *mut PlaneDescGpu, n_planes) };
            for (p, d) in pd.iter_mut().enumerate() {
                if p < base_slots {
                    d.pk = e.k_cache[p];
                    d.pv = e.v_cache[p];
                    d.pconv = e.ring[p];
                    d.cells = e.cells[p] as u64;
                } else {
                    let ex = p - base_slots;
                    let ip = loop_end + ex % coda_len;
                    let pcells = if hp.is_swa[ip] { e.swa_cells } else { e.n_ctx };
                    let plane_sz = (extra_kv_bufs[ex].size / 2) as u64;
                    d.pk = extra_kv_bufs[ex].addr;
                    d.pv = extra_kv_bufs[ex].addr + plane_sz;
                    d.pconv = extra_conv_buf.as_ref().unwrap().addr + (ex * ring * conv_ch * 4) as u64;
                    d.cells = pcells as u64;
                }
                d.tk = tree_kv_bufs[p].addr;
                d.tv = tree_kv_bufs[p].addr + (tree_kv_bufs[p].size / 2) as u64;
                d.tconv = tree_conv_buf.addr + (p * MN * conv_ch * 4) as u64;
                d.tree_cells = MN as u64;
            }
        }

        // 4. node state, feature banks, scratch work buffers, RowMeta, index arrays, commit jobs
        let mut off = 0usize;
        let mut take = |bytes: usize| {
            let o = off;
            off += align256(bytes);
            o
        };
        let emb = hp.n_embd;
        let nv = MN * emb * 4;
        let (o_nb0, o_npre, o_nh12, o_no17) = (take(nv), take(nv), take(nv), take(nv));
        let (mut o_nfeat, mut o_pfeat, mut o_cfeat) = (0, 0, 0);
        if feat_dim > 0 {
            o_nfeat = take((readout_depths.len() + 1) * MN * feat_dim * 4);
            o_pfeat = take(Self::PREFILL_FEAT_CHUNK * feat_dim * 4);
            o_cfeat = take(MN * feat_dim * 4);
        }
        let (o_wb0, o_wpre, o_wh12, o_wo17) = (take(nv), take(nv), take(nv), take(nv));
        let (o_lh12, o_lo17) = (take(nv), take(nv));
        let (o_scur, o_sinvc, o_sctl) = (take(3 * nv), take(MN * 4 * 4), take(3 * nv));
        let o_rmeta = take(base_slots * MN * META_STRIDE * 4);
        let o_idx = take(IDX_CAP * 4);
        let o_cjobs = take(n_planes * MN * size_of::<CommitJobGpu>());

        let state_buf = vk.alloc(off, "2dsd runner state", false);
        // SAFETY: host-mapped allocation of at least `off` bytes
        unsafe { std::ptr::write_bytes(state_buf.host, 0, off) };
        let ba = state_buf.addr;
        let at = |o: usize| ba + o as u64;
        let (b_node_feat, b_prefill_feat, b_commit_feat) =
            if feat_dim > 0 { (at(o_nfeat), at(o_pfeat), at(o_cfeat)) } else { (0, 0, 0) };

        // 5. logits staging chunk (device-local) + host-readback argmax
        let logits_buf = vk.alloc(Self::LOGIT_CHUNK * hp.n_vocab * 4, "2dsd logits", false);
        let argmax_buf = vk.alloc(MN * 4, "2dsd argmax", true);

        if verbose {
            eprintln!(
                "2dsd runner: R={r}, planes={n_planes} ({n_extra} extra coda), extra_kv={:.0} MiB, tree_kv={:.0} MiB, tree_conv={:.0} MiB, state={:.0} MiB",
                extra_kv_bytes as f64 / 1048576.0,
                tree_kv_bytes as f64 / 1048576.0,
                tree_conv_buf.size as f64 / 1048576.0,
                (state_buf.size + logits_buf.size) as f64 / 1048576.0
            );
        }

        let mut rn = TwodsdRunner {
            r,
            prefix_length: 0,
            max_len: e.n_ctx,
            feat_dim,
            readout_depths,
            timing: TwodsdRunnerTiming::default(),
            vk,
            hp,
            tap_of_layer,
            final_feature,
            final_tap_idx,
            depth_to_ro_idx,
            depth_to_early_idx,
            n_planes,
            plane_swa,
            extra_kv_bufs,
            extra_conv_buf,
            _tree_kv_bufs: tree_kv_bufs,
            _tree_conv_buf: tree_conv_buf,
            planes_buf,
            state_buf,
            b_node_b0: at(o_nb0),
            b_node_pre: at(o_npre),
            b_node_h12: at(o_nh12),
            b_node_o17: at(o_no17),
            b_node_feat,
            b_prefill_feat,
            b_commit_feat,
            b_work_b0: at(o_wb0),
            b_work_pre: at(o_wpre),
            b_work_h12: at(o_wh12),
            b_work_o17: at(o_wo17),
            b_later_h12: at(o_lh12),
            b_later_o17: at(o_lo17),
            b_sub_cur: at(o_scur),
            b_sub_invc: at(o_sinvc),
            b_sub_ctl: at(o_sctl),
            b_row_meta: at(o_rmeta),
            b_idx_buf: at(o_idx),
            b_commit_jobs: at(o_cjobs),
            o_row_meta: o_rmeta,
            o_idx,
            o_commit_jobs: o_cjobs,
            idx_cursor: 0,
            logits_buf,
            logits_host_buf: None,
            argmax_buf,
            prefill_last_logits: Vec::new(),
            nodes: HashMap::new(),
            free_slots: Vec::new(),
        };
        rn.reset();
        rn
    }

    /// Clears the prefix and all tree nodes. The engine position restarts at the next [`Self::prefill`].
    pub fn reset(&mut self) {
        self.prefix_length = 0;
        self.nodes.clear();
        self.free_slots.clear();
        self.free_slots.extend((0..Self::MAX_NODES as i32).rev());
        self.idx_cursor = 0;
    }

    fn plane_id(&self, ip: usize, idx: i32) -> u32 {
        let hp = &self.hp;
        let (s, eend, n_layer) = (hp.loop_start, hp.loop_end, hp.n_layer);
        if ip < s {
            return ip as u32;
        }
        if ip < eend {
            return if idx == 1 { ip as u32 } else { (n_layer + (idx as usize - 2) * (eend - s) + (ip - s)) as u32 };
        }
        if idx == self.r {
            return ip as u32;
        }
        let ei = self.depth_to_early_idx[idx as usize];
        if ei < 0 {
            die!("twodsd_runner: coda depth {idx} not in readout_depths");
        }
        (hp.n_slots() + ei as usize * (n_layer - eend) + (ip - eend)) as u32
    }

    fn upload_u32_vec(&mut self, v: &[u32]) -> u64 {
        if v.is_empty() {
            return 0;
        }
        let align4 = (self.idx_cursor + 3) & !3usize;
        if align4 + v.len() > IDX_CAP {
            die!("twodsd_runner: idx_buf overflow");
        }
        // SAFETY: the index region holds IDX_CAP u32s inside the host-mapped state buffer; bounds checked above
        unsafe {
            let dst = (self.state_buf.host.add(self.o_idx) as *mut u32).add(align4);
            std::ptr::copy_nonoverlapping(v.as_ptr(), dst, v.len());
        }
        self.idx_cursor = align4 + v.len();
        self.b_idx_buf + align4 as u64 * 4
    }

    #[inline]
    fn row_meta_ptr(&self, ip: usize, row: usize) -> *mut u32 {
        // SAFETY (callers): ip < n_slots and row < MAX_NODES keep the pointer inside the RowMeta region
        unsafe {
            (self.state_buf.host.add(self.o_row_meta) as *mut u32)
                .add((ip * Self::MAX_NODES + row) * META_STRIDE)
        }
    }

    fn capture_prefill_feat(&self, e: &mut Engine, on: bool, tap_idx: i32, src: u64, n: usize) {
        if !on || self.feat_dim == 0 || tap_idx < 0 {
            return;
        }
        let emb = self.hp.n_embd as u32;
        e.scatter_f32(src, self.b_prefill_feat, 0, emb, n as u32, emb, 0, self.feat_dim as u32, tap_idx as u32 * emb);
    }

    /// Prefill prompt tokens through prelude, core 1..R, and coda for ALL readout depths. With a drafter,
    /// captures loop-R feature taps and calls `drafter.extend_prefix()`. Returns the final-token logits.
    pub fn prefill(&mut self, m: &mut Model, e: &mut Engine, toks: &[i32], mut drafter: Option<&mut TwodsdDrafter>) -> &[f32] {
        if toks.is_empty() {
            die!("twodsd_runner::prefill: empty prompt");
        }
        if toks.len() > self.max_len {
            die!("twodsd_runner::prefill: prompt {} > ctx {}", toks.len(), self.max_len);
        }
        if m.experts_unloaded() {
            m.reload_experts(true);
        }
        if self.prefix_length == 0 {
            e.reset(); // runner reset implies an engine reset
        }
        let t0 = now_s();

        let has_drafter = drafter.is_some();
        let chunk_max = if has_drafter && self.feat_dim > 0 { e.ubatch.min(Self::PREFILL_FEAT_CHUNK) } else { e.ubatch };
        let s = self.hp.loop_start;
        let eend = self.hp.loop_end;
        let n_layer = self.hp.n_layer;
        let block_size = self.hp.block_size;
        let coda_len = n_layer - eend;
        let emb = self.hp.n_embd;
        let r = self.r as usize;
        let n_vocab = self.hp.n_vocab;
        let (b_a, b_b) = (e.b_a, e.b_b);
        let next_buf = |avoid: u64| if avoid == b_a { b_b } else { b_a };

        let mut off = 0usize;
        while off < toks.len() {
            let n = chunk_max.min(toks.len() - off);
            let is_last = off + n == toks.len();
            let pos0 = self.prefix_length;

            e.ntok = n;
            {
                // SAFETY: h_emb maps MAX_T * n_embd f32s inside the activation buffer; n <= MAX_T
                let h = unsafe { std::slice::from_raw_parts_mut(e.h_emb as *mut f32, n * emb) };
                for (t, &tok) in toks[off..off + n].iter().enumerate() {
                    m.embed(tok, &mut h[t * emb..(t + 1) * emb]);
                }
            }

            e.begin_cb();

            let mut blocks: Vec<u64> = Vec::new();
            let mut cur = e.b_emb;

            // 1. prelude
            for ip in 0..s {
                self.capture_prefill_feat(e, has_drafter, self.tap_of_layer[ip], cur, n);
                let out = if ip + 1 == s { e.b_h6 } else { next_buf(cur) };
                let next_ip = (ip + 1 < n_layer).then_some(ip + 1);
                cur = e.layer(m, ip, ip, cur, out, &mut blocks, None, 0, next_ip);
            }
            let prelude = cur;
            let prelude_blocks = blocks.clone();

            // 2. core passes 0..R-1 (depths 1..R), plus early coda for readout depths < R
            let mut bank: Vec<u64> = Vec::new();
            let mut bank_out = 0u64;
            for pass in 0..r {
                let depth = pass + 1;
                if pass > 0 {
                    bank.clear();
                    bank.extend_from_slice(&blocks[prelude_blocks.len() + 1..]);
                    bank_out = cur;
                    cur = prelude;
                    blocks.clone_from(&prelude_blocks);
                }
                for ip in s..eend {
                    if depth == r {
                        self.capture_prefill_feat(e, has_drafter, self.tap_of_layer[ip], cur, n);
                    }
                    let slot = if pass == 0 { ip } else { n_layer + (pass - 1) * (eend - s) + (ip - s) };
                    let out = if ip + 1 == eend {
                        e.b_out17[pass & 1]
                    } else if (ip + 1) % block_size == 0 {
                        e.b_h12[pass & 1]
                    } else {
                        next_buf(cur)
                    };
                    let next_ip = if ip + 1 < eend {
                        Some(ip + 1)
                    } else if pass + 1 == r && eend < n_layer {
                        Some(eend)
                    } else {
                        None
                    };
                    let bk = if pass > 0 { Some(bank.as_slice()) } else { None };
                    cur = e.layer(m, slot, ip, cur, out, &mut blocks, bk, bank_out, next_ip);
                }

                // populate early-coda prefix KV & conv caches for depth < R
                if depth < r && self.depth_to_early_idx[depth] >= 0 {
                    let ei = self.depth_to_early_idx[depth] as usize;
                    let mut early_blocks = blocks.clone();
                    let mut early_cur = cur;
                    let mut saved = Vec::with_capacity(coda_len);
                    for c in 0..coda_len {
                        let ip = eend + c;
                        let ex = ei * coda_len + c;
                        saved.push((e.k_cache[ip], e.v_cache[ip], e.ring[ip]));
                        let b = &self.extra_kv_bufs[ex];
                        let plane_sz = (b.size / 2) as u64;
                        e.k_cache[ip] = b.addr;
                        e.v_cache[ip] = b.addr + plane_sz;
                        e.ring[ip] = self.extra_conv_buf.as_ref().unwrap().addr
                            + (ex * Engine::RING * CONV_CH as usize * 4) as u64;
                    }
                    for ip in eend..n_layer {
                        let next_ip = (ip + 1 < n_layer).then_some(ip + 1);
                        early_cur = e.layer(m, ip, ip, early_cur, next_buf(early_cur), &mut early_blocks, None, 0, next_ip);
                    }
                    for (c, &(k, v, rg)) in saved.iter().enumerate() {
                        let ip = eend + c;
                        e.k_cache[ip] = k;
                        e.v_cache[ip] = v;
                        e.ring[ip] = rg;
                    }
                }
            }

            // 3. final coda (depth R)
            for ip in eend..n_layer {
                self.capture_prefill_feat(e, has_drafter, self.tap_of_layer[ip], cur, n);
                let next_ip = (ip + 1 < n_layer).then_some(ip + 1);
                cur = e.layer(m, ip, ip, cur, next_buf(cur), &mut blocks, None, 0, next_ip);
            }

            // 4. final output (logits on the last chunk; norm only when final_feature needs it earlier)
            if is_last {
                e.output(m, cur, &blocks, false);
                if has_drafter && self.final_feature {
                    let fin = e.b_fin;
                    self.capture_prefill_feat(e, true, self.final_tap_idx, fin, n);
                }
            } else if has_drafter && self.final_feature {
                let (st, k) = states_with(&blocks, cur);
                e.mix(&st[..k], m.output_res_query, 1, e.b_fin, Some(&[m.output_norm]), 0, 0, true);
                let fin = e.b_fin;
                self.capture_prefill_feat(e, true, self.final_tap_idx, fin, n);
            }

            e.flush_cb(m);
            e.pos += n;
            self.prefix_length += n;

            if is_last {
                self.prefill_last_logits.clear();
                self.prefill_last_logits.extend_from_slice(e.out_logits_slice(n_vocab));
            }

            if self.feat_dim > 0
                && let Some(d) = drafter.as_deref_mut() {
                    d.extend_prefix(e, self.b_prefill_feat, self.feat_dim as u32, pos0, n);
                }
            off += n;
        }

        self.timing.prefill_s += now_s() - t0;
        &self.prefill_last_logits
    }

    pub fn register_many(&mut self, regs: &[TwodsdNodeReg]) {
        for rg in regs {
            if self.nodes.contains_key(&rg.node_id) {
                die!("twodsd_runner: duplicate node_id {}", rg.node_id);
            }
            let Some(slot) = self.free_slots.pop() else {
                die!("twodsd_runner: out of tree node slots (MAX_NODES={})", Self::MAX_NODES);
            };
            let pos = if rg.parent_id < 0 {
                self.prefix_length as i32
            } else {
                match self.nodes.get(&rg.parent_id) {
                    Some(p) => p.pos + 1,
                    None => die!("twodsd_runner: missing parent {} for node {}", rg.parent_id, rg.node_id),
                }
            };
            self.nodes.insert(rg.node_id, NodeInfo { slot, parent_id: rg.parent_id, token: rg.token, pos, depth: 0 });
        }
        self.timing.peak_live_nodes = self.timing.peak_live_nodes.max(self.nodes.len() as i32);
    }

    pub fn release(&mut self, node_ids: &[i32]) {
        for id in node_ids {
            if let Some(ni) = self.nodes.remove(id) {
                self.free_slots.push(ni.slot);
            }
        }
    }

    /// Commit verified tree nodes in path order [prefix_length, prefix_length + n) into the prefix KV/conv planes.
    /// With a drafter, gathers the committed loop-R feature taps and calls `drafter.extend_prefix()`.
    pub fn commit(&mut self, e: &mut Engine, node_ids: &[i32], drafter: Option<&mut TwodsdDrafter>) {
        let Some(&last_committed) = node_ids.last() else { return };
        let t0 = now_s();
        self.idx_cursor = 0;

        let mn = Self::MAX_NODES;
        let m = node_ids.len();
        let old_prefix = self.prefix_length;
        let r_ro_idx = self.depth_to_ro_idx[self.r as usize] as usize;
        let mut slots = Vec::with_capacity(m);
        let mut feat_src_idx = Vec::with_capacity(m);
        for (i, id) in node_ids.iter().enumerate() {
            let Some(ni) = self.nodes.get(id) else { die!("twodsd_runner::commit: unknown node {id}") };
            if ni.pos as usize != old_prefix + i {
                die!("twodsd_runner::commit: non-contiguous pos {} (expected {})", ni.pos, old_prefix + i);
            }
            if ni.depth != self.r {
                die!("twodsd_runner::commit: node {id} at depth {} != R={}", ni.depth, self.r);
            }
            slots.push(ni.slot as u32);
            feat_src_idx.push((r_ro_idx * mn) as u32 + ni.slot as u32);
        }

        // build all commit jobs on host (contiguous chunks of <= RING to avoid conv ring collisions)
        let ring = Engine::RING;
        let mut chunks: Vec<(usize, usize, KvType)> = Vec::new();
        {
            // SAFETY: the commit-job region holds n_planes * MAX_NODES jobs; m <= MAX_NODES live nodes
            let jobs = unsafe {
                std::slice::from_raw_parts_mut(
                    self.state_buf.host.add(self.o_commit_jobs) as *mut CommitJobGpu,
                    self.n_planes * mn,
                )
            };
            // one dispatch per KV storage kind (two under --kv mixed)
            let kinds = [e.kv.slot(true), e.kv.slot(false)];
            let kinds = if kinds[0] == kinds[1] { &kinds[..1] } else { &kinds[..] };
            let mut job_cursor = 0usize;
            for c0 in (0..m).step_by(ring) {
                let cn = ring.min(m - c0);
                for &kind in kinds {
                    let start = job_cursor;
                    for i in 0..cn {
                        let slot = slots[c0 + i];
                        let pos = (old_prefix + c0 + i) as u32;
                        for p in (0..self.n_planes).filter(|&p| e.kv.slot(self.plane_swa[p]) == kind) {
                            jobs[job_cursor] = CommitJobGpu {
                                plane_desc: self.planes_buf.addr + (p * size_of::<PlaneDescGpu>()) as u64,
                                slot,
                                pos,
                            };
                            job_cursor += 1;
                        }
                    }
                    chunks.push((start, job_cursor - start, kind));
                }
            }
        }

        let with_feat = drafter.is_some() && self.feat_dim > 0;
        let feat_idx_addr = if with_feat { self.upload_u32_vec(&feat_src_idx) } else { 0 };

        e.begin_cb();
        for &(start, count, kind) in &chunks {
            let cp = CommitPush {
                jobs: self.b_commit_jobs + (start * size_of::<CommitJobGpu>()) as u64,
                n_jobs: count as u32,
                ring: ring as u32,
            };
            e.push(&format!("tree_commit_{}", kind.name()), 256, 16, &cp, count as u32, 3, 1, true);
        }
        if with_feat {
            let fd = self.feat_dim as u32;
            e.gather_f32(self.b_node_feat, self.b_commit_feat, feat_idx_addr, fd, m as u32, fd, 0, fd, 0);
        }
        // the engine's flush needs the model only for expert prefetch polling; none is in flight here
        self.flush_no_model(e);

        // update prefix length, detach surviving children of the last committed node, release committed slots
        self.prefix_length += m;
        e.pos = self.prefix_length;
        for id in node_ids {
            if let Some(ni) = self.nodes.remove(id) {
                self.free_slots.push(ni.slot);
            }
        }
        for ni in self.nodes.values_mut() {
            if ni.parent_id == last_committed {
                ni.parent_id = -1;
            }
        }

        if with_feat
            && let Some(d) = drafter {
                d.extend_prefix(e, self.b_commit_feat, self.feat_dim as u32, old_prefix, m);
            }
        self.timing.commit_s += now_s() - t0;
    }

    /// Gather in-flight span features for multiple draft requests into `dst_addr`. Each entry of `spans` is
    /// (depth, path node ids); rows are written contiguously. Returns the row offset of each span.
    pub fn gather_span_features(&mut self, e: &mut Engine, spans: &[(i32, Vec<i32>)], dst_addr: u64) -> Vec<usize> {
        let t0 = now_s();
        self.idx_cursor = 0;
        let mut offs = Vec::with_capacity(spans.len());
        let mut src_idx: Vec<u32> = Vec::new();
        for (depth, ids) in spans {
            offs.push(src_idx.len());
            if ids.is_empty() {
                continue;
            }
            let ro_idx = self.depth_to_ro_idx[*depth as usize];
            if ro_idx < 0 {
                die!("twodsd_runner::gather_span_features: depth {depth} not a readout depth");
            }
            for nid in ids {
                let Some(ni) = self.nodes.get(nid) else {
                    die!("twodsd_runner::gather_span_features: missing node {nid}")
                };
                src_idx.push((ro_idx as usize * Self::MAX_NODES) as u32 + ni.slot as u32);
            }
        }
        if !src_idx.is_empty() {
            if src_idx.len() > TwodsdDrafter::MAX_TOTAL_SPAN {
                die!("twodsd_runner::gather_span_features: {} > MAX_TOTAL_SPAN", src_idx.len());
            }
            let idx_addr = self.upload_u32_vec(&src_idx);
            let fd = self.feat_dim as u32;
            e.begin_cb();
            e.gather_f32(self.b_node_feat, dst_addr, idx_addr, fd, src_idx.len() as u32, fd, 0, fd, 0);
            self.flush_no_model(e);
        }
        self.timing.span_s += now_s() - t0;
        offs
    }

    /// Submits and waits for the engine's open command buffer without a model (no expert prefetch in flight).
    fn flush_no_model(&self, e: &mut Engine) {
        let cb = e.cb;
        self.vk.end(cb);
        let t_end = now_s();
        self.vk.submit_wait(cb);
        e.timing.record += t_end - e.t_rec0;
        e.timing.gpu += now_s() - t_end;
        e.timing.syncs += 1;
        self.vk.free_cmd(cb);
        e.cb = avk::CommandBuffer::null();
        e.ts_names.clear();
    }

    fn build_row_meta(&self, ip: usize, row_idx: usize, ni: &NodeInfo, plane: u32) {
        // reconstruct the tree path prefix_length..ni.pos (reversed walk via parent_id)
        let mut path_slots = [0i32; Self::MAX_PATH];
        let mut path_len = 0usize;
        let mut cur = ni;
        loop {
            if path_len >= Self::MAX_PATH {
                die!("twodsd_runner: path length exceeded {}", Self::MAX_PATH);
            }
            path_slots[path_len] = cur.slot;
            path_len += 1;
            if cur.parent_id < 0 {
                break;
            }
            match self.nodes.get(&cur.parent_id) {
                Some(p) => cur = p,
                None => die!("twodsd_runner: broken parent link {}", cur.parent_id),
            }
        }
        path_slots[..path_len].reverse();
        let prefix = self.prefix_length as i32;
        if ni.pos - prefix + 1 != path_len as i32 {
            die!("twodsd_runner: path_len mismatch (pos={}, prefix={prefix}, path_len={path_len})", ni.pos);
        }

        // SAFETY: (ip, row_idx) addresses one META_STRIDE row inside the RowMeta region
        let m = unsafe { std::slice::from_raw_parts_mut(self.row_meta_ptr(ip, row_idx), META_STRIDE) };
        m[0] = ni.slot as u32;
        m[1] = ni.pos as u32;
        m[2] = plane;

        let mut hmask = 0u32;
        for k in 0..3 {
            let hpos = ni.pos - 3 + k as i32;
            m[4 + k] = if hpos < 0 {
                0xFFFF_FFFF
            } else if hpos < prefix {
                hpos as u32
            } else {
                hmask |= 1 << k;
                path_slots[(hpos - prefix) as usize] as u32
            };
        }
        m[3] = hmask;
        m[7] = path_len as u32;
        for (j, &ps) in path_slots[..path_len].iter().enumerate() {
            m[8 + j] = ps as u32;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn tree_layer(
        &self,
        m: &mut Model,
        e: &mut Engine,
        ip: usize,
        n_rows: usize,
        meta_addr: u64,
        max_pos: u32,
        inp: u64,
        out: u64,
        blocks: &mut Vec<u64>,
        later: &LaterCtx,
    ) -> u64 {
        let hp = &self.hp;
        let swa = hp.is_swa[ip];
        let emb = hp.n_embd as u32;
        let nt = if n_rows == 1 { 1 } else { Engine::NT };
        let nrows32 = n_rows as u32;
        let ring = Engine::RING as u32;
        let rank = hp.gate_rank as u32;
        let kvn = e.kv.slot(swa).name();

        e.ntok = n_rows;
        let l = &m.layers[ip];

        // ---- 1. attention inputs (fresh / all-later / mixed) -------------------------------------
        let nw = if swa { [l.attn_norm; 3] } else { [l.q_norm, l.k_norm, l.v_norm] };
        let has_later = later.n_later > 0;
        let all_later = later.n_later == n_rows;
        let nin: usize = if swa && !has_later { 1 } else { 3 };
        let xnq = if n_rows <= Engine::NT { e.b_xnq } else { 0 };
        let nq = l.attn_res_nq as u32;
        let (b_g, b_msg, b_inv_msg) = (e.b_g, e.b_msg, e.b_inv_msg);
        let ctrl3 = |cur: u64, invc: u64, msg: u64, invm: u64, outp: u64, cur_ts: u32, nc: usize| CtrlPush {
            w: l.ctrl,
            cur,
            msg,
            g: b_g,
            out: outp,
            invc,
            invm,
            cur_cs: if nq == 3 { emb } else { 0 },
            cur_ts,
            cbase: 0,
            out_cs: emb,
            out_ts: 3 * emb,
            n: emb,
            rank,
            invc_cs: if nq == 3 { 1 } else { 0 },
            invc_ts: nq,
            ntok: nc as u32,
            pad1: 0,
            pad2: 0,
        };

        if !has_later {
            if l.attn_res_query != 0 {
                let (st, k) = states_with(blocks, inp);
                e.mix(&st[..k], l.attn_res_query, nin, e.b_xn, Some(&nw), 0, xnq, true);
            } else {
                e.norm(&[inp; 3], emb, &nw, nin, e.b_xn, xnq);
            }
        } else if all_later {
            let (st, k) = states_with(blocks, inp);
            e.mix(&st[..k], l.attn_res_query, l.attn_res_nq, e.b_mix, None, e.b_inv_mix, 0, false);
            e.mix(&[later.b_h12, later.b_o17], l.msg_query, 4, e.b_msg, None, e.b_inv_msg, 0, true);
            let c = ctrl3(e.b_mix, e.b_inv_mix, e.b_msg, e.b_inv_msg, e.b_ctl, nq * emb, n_rows);
            e.tree_ctrl(&c, n_rows, 3);
            let src = [e.b_ctl, e.b_ctl + emb as u64 * 4, e.b_ctl + 2 * emb as u64 * 4];
            e.norm(&src, 3 * emb, &nw, 3, e.b_xn, xnq);
        } else {
            // mixed-pass core: mix all rows, broadcast into b_ctl[n_rows][3*E], ctrl on the later subset, scatter back
            let (st, k) = states_with(blocks, inp);
            e.mix(&st[..k], l.attn_res_query, l.attn_res_nq, e.b_mix, None, e.b_inv_mix, 0, true);
            if nq == 3 {
                e.scatter_f32(e.b_mix, e.b_ctl, 0, 3 * emb, nrows32, 3 * emb, 0, 3 * emb, 0);
            } else {
                for j in 0..3u32 {
                    e.scatter_f32(e.b_mix, e.b_ctl, 0, emb, nrows32, emb, 0, 3 * emb, j * emb);
                }
            }
            let mix_dim = nq * emb;
            let nl = later.n_later as u32;
            e.gather_f32(e.b_mix, self.b_sub_cur, later.b_idx, mix_dim, nl, mix_dim, 0, mix_dim, 0);
            e.gather_f32(e.b_inv_mix, self.b_sub_invc, later.b_idx, nq, nl, nq, 0, nq, 0);

            e.ntok = later.n_later;
            e.mix(&[later.b_h12, later.b_o17], l.msg_query, 4, e.b_msg, None, e.b_inv_msg, 0, true);
            let c = ctrl3(self.b_sub_cur, self.b_sub_invc, e.b_msg, e.b_inv_msg, self.b_sub_ctl, mix_dim, later.n_later);
            e.tree_ctrl(&c, later.n_later, 3);
            e.scatter_f32(self.b_sub_ctl, e.b_ctl, later.b_idx, 3 * emb, nl, 3 * emb, 0, 3 * emb, 0);

            e.ntok = n_rows;
            let src = [e.b_ctl, e.b_ctl + emb as u64 * 4, e.b_ctl + 2 * emb as u64 * 4];
            e.norm(&src, 3 * emb, &nw, 3, e.b_xn, xnq);
        }

        let mut x = [0u64; 3];
        for (j, xj) in x.iter_mut().enumerate() {
            *xj = e.b_xnq + (if nin == 3 { j as u64 } else { 0 }) * blob(emb) as u64;
        }

        // ---- 2. fused QKV projections -------------------------------------------------------------
        if n_rows <= Engine::NT {
            let n_in = l.attn_in.len();
            for (gi, g) in l.attn_in.iter().enumerate() {
                e.mvq(&g.w, &x, nin as u32 * blob(emb), g.b1, g.b2, e.b_qkv, QKV_STRIDE, g.yoff, 0, &MvqEpi::default(), n_rows, gi + 1 == n_in);
            }
        } else {
            e.to_f16(e.b_xn, nrows32 * nin as u32 * emb, e.b_x16);
            for g in &l.attn_in {
                if nin == 1 {
                    e.xmx_dense(&g.w, e.b_x16, emb, 0, g.w.m, e.b_qkv, QKV_STRIDE, g.yoff, false);
                } else {
                    let bounds = [0, g.b1, g.b2, g.w.m];
                    for s in 0..3 {
                        if bounds[s] == bounds[s + 1] {
                            continue;
                        }
                        e.xmx_dense(&g.w, e.b_x16 + s as u64 * emb as u64 * 2, nin as u32 * emb, bounds[s], bounds[s + 1], e.b_qkv, QKV_STRIDE, g.yoff, false);
                    }
                }
            }
            self.vk.barrier(e.cb);
        }

        // ---- 3. tree conv / clip / tree KV write (2-phase: avoids a parent-child race in one batch) -
        {
            let p = AttnPrepTreePush {
                qkv: e.b_qkv,
                planes: self.planes_buf.addr,
                meta: meta_addr,
                kconv: l.k_conv,
                vconv: l.v_conv,
                qclip: l.q_clip,
                rclip: l.rel_clip,
                qout: e.b_q,
                rout: e.b_r,
                ntok: nrows32,
                ring,
                full: if swa { 0 } else { 1 },
                pad0: 0,
                alpha: hp.log_alpha,
                inv_floor: 1.0f32 / hp.log_floor,
                qk_clip: hp.qk_clip,
                rel_clip: hp.rel_clip,
            };
            e.push("attn_prep_tree_p0", 128, 16, &p, 16, nrows32, 1, true);
            e.push(&format!("attn_prep_tree_p1_{kvn}"), 128, 32, &p, 41, nrows32, 1, true);
        }

        // ---- 4. tree split-K attention + combine --------------------------------------------------
        {
            let mut max_k = max_pos + 1;
            if swa && max_k > hp.n_swa as u32 {
                max_k = hp.n_swa as u32;
            }
            let nsplit_cap = (Engine::NSPLIT_MAX as u32).min(1024 / nrows32.max(1));
            let nsplit = nsplit_cap.min(max_k.div_ceil(128).max(1));

            let ap = AttnTreePush {
                q: e.b_q,
                r: e.b_r,
                qkv: e.b_qkv,
                planes: self.planes_buf.addr,
                meta: meta_addr,
                relb: l.rel_bias,
                part: e.b_part,
                prefix_len: self.prefix_length as u32,
                ntok: nrows32,
                window: if swa { hp.n_swa as u32 } else { 0 },
                extent: hp.n_rel_extent as u32,
                nsplit,
                pad0: 0,
                scale: 1.0f32 / (hp.head_dim as f32).sqrt(),
                pad1: 0.0,
            };
            e.push(&format!("attn_tree_{kvn}"), 128, 16, &ap, hp.n_head_kv as u32, nsplit, nrows32, true);

            let cp = CombPush { part: e.b_part, qkv: e.b_qkv, out: e.b_attn, outq: e.b_attnq, nsplit, pad: 0 };
            e.push(&format!("attn_combine_{kvn}"), 128, 32, &cp, hp.n_head as u32, nrows32, 1, true);
        }

        // ---- 5. output projection + tree post-conv + residual (or new block) ----------------------
        let block_start = ip.is_multiple_of(hp.block_size);
        if n_rows <= Engine::NT {
            let xa = [e.b_attnq; 3];
            e.mvq(&l.wo, &xa, blob(3072), l.wo.m, l.wo.m, e.b_mo, emb, 0, 0, &MvqEpi::default(), n_rows, true);
        } else {
            e.to_f16(e.b_attn, nrows32 * 3072, e.b_x16);
            e.xmx_dense(&l.wo, e.b_x16, 3072, 0, l.wo.m, e.b_mo, emb, 0, true);
        }
        {
            let cp = ConvResTreePush {
                mo: e.b_mo,
                y: e.b_f,
                res: if block_start { 0 } else { inp },
                planes: self.planes_buf.addr,
                meta: meta_addr,
                cw: l.attn_post_conv,
                wts: 0,
                m: emb,
                n_used: 1,
                ntok: nrows32,
                ring,
                chan_off: 2048,
                pad0: 0,
                pad1: 0,
                pad2: 0,
            };
            e.push("conv_res_tree_p0", 256, 16, &cp, emb.div_ceil(256), nrows32, 1, true);
            e.push("conv_res_tree_p1", 256, 16, &cp, emb.div_ceil(256), nrows32, 1, true);
        }
        if block_start {
            blocks.push(inp);
        }

        // ---- 6. MoE (fresh / all-later / mixed) ----------------------------------------------------
        let moeq = if n_rows <= MOE_MM_MAX { e.b_moeq } else { 0 };
        let ctrl1 = |cur: u64, invc: u64, outp: u64, nc: usize| CtrlPush {
            w: l.ctrl,
            cur,
            msg: b_msg,
            g: b_g,
            out: outp,
            invc,
            invm: b_inv_msg,
            cur_cs: 0,
            cur_ts: emb,
            cbase: 3,
            out_cs: 0,
            out_ts: emb,
            n: emb,
            rank,
            invc_cs: 0,
            invc_ts: 1,
            ntok: nc as u32,
            pad1: 0,
            pad2: 0,
        };
        {
            let (st, k) = states_with(blocks, e.b_f);
            if !has_later {
                e.mix(&st[..k], l.ffn_res_query, 1, e.b_moe_xn, Some(&[l.ffn_norm]), 0, moeq, true);
            } else if all_later {
                e.mix(&st[..k], l.ffn_res_query, 1, e.b_moe_in, None, e.b_inv_ffn, 0, true);
                let c = ctrl1(e.b_moe_in, e.b_inv_ffn, e.b_moe_ctl, n_rows);
                e.tree_ctrl(&c, n_rows, 1);
                e.norm(&[e.b_moe_ctl], emb, &[l.ffn_norm], 1, e.b_moe_xn, moeq);
            } else {
                e.mix(&st[..k], l.ffn_res_query, 1, e.b_moe_in, None, e.b_inv_ffn, 0, true);
                let nl = later.n_later as u32;
                e.gather_f32(e.b_moe_in, self.b_sub_cur, later.b_idx, emb, nl, emb, 0, emb, 0);
                e.gather_f32(e.b_inv_ffn, self.b_sub_invc, later.b_idx, 1, nl, 1, 0, 1, 0);
                let c = ctrl1(self.b_sub_cur, self.b_sub_invc, self.b_sub_ctl, later.n_later);
                e.tree_ctrl(&c, later.n_later, 1);
                e.scatter_f32(self.b_sub_ctl, e.b_moe_in, later.b_idx, emb, nl, emb, 0, emb, 0);
                e.norm(&[e.b_moe_in], emb, &[l.ffn_norm], 1, e.b_moe_xn, moeq);
            }
        }

        // router
        if n_rows <= Engine::NT {
            let rp = RouterPush {
                w: l.router.q,
                x: e.b_moe_xn,
                y: e.b_logit,
                bias: l.probs_b,
                ids: e.b_ids,
                wts: e.b_wts,
                counter: e.b_counter,
                k: l.router.k,
                m: l.router.m,
                blk_row: l.router.blk_row,
                ntok: nrows32,
                xstride: emb,
                nwg: l.router.m.div_ceil(2),
                scale: hp.expert_scale,
                n_used: hp.n_expert_used as u32,
            };
            e.push(&format!("router_n{nt}"), if nt == 1 { 16 } else { 32 }, 16, &rp, rp.nwg, 1, 1, true);
        } else {
            let rp = RouterMmPush {
                w: l.router.q,
                x: e.b_moe_xn,
                y: e.b_logit,
                k: l.router.k,
                m: l.router.m,
                blk_row: l.router.blk_row,
                ntok: nrows32,
                xstride: emb,
            };
            e.push("router_mm", 64, 16, &rp, l.router.m / 8, nrows32.div_ceil(Engine::NT as u32), 1, true);
            let kp = TopkPush {
                logits: e.b_logit,
                bias: l.probs_b,
                ids: e.b_ids,
                wts: e.b_wts,
                n_expert: hp.n_expert as u32,
                scale: hp.expert_scale,
                n_used: hp.n_expert_used as u32,
                pad: 0,
            };
            e.push("topk", 32, 32, &kp, nrows32, 1, 1, true);
        }

        let wg = l.gate_up;
        let wd = l.down;
        let ffn_post_conv = l.ffn_post_conv;
        let lpr_g = lpr_for(wg.ty, wg.k);
        let lpr_d = lpr_for(wd.ty, wd.k);
        let n_ff = wg.m / 2;
        let n_used = hp.n_expert_used as u32;
        let n_expert = hp.n_expert as u32;

        let n_gu_blk = if n_rows > MOE_MM_MAX { n_ff / 64 } else { n_ff / 32 };
        let n_dn_blk = if n_rows > MOE_MM_MAX { wd.m.div_ceil(128) } else { wd.m.div_ceil(MV_WG / lpr_d * R_ROWS) };
        let rt = RoutePush {
            ids: e.b_ids,
            cnt: e.b_cnt,
            off: e.b_off,
            list: e.b_list,
            tiles: e.b_tiles,
            ind: e.b_ind,
            n_entries: nrows32 * n_used,
            n_expert,
            n_gu_blk,
            n_dn_blk,
        };
        e.push("moe_route", 256, 32, &rt, 1, 1, 1, false);
        if n_rows > MOE_MM_MAX {
            e.to_f16(e.b_moe_xn, nrows32 * emb, e.b_x16);
        }

        // streamed MoE expert loading (when the layer is streamed)
        let mut slot_gu = 0u64;
        let mut slot_dn = 0u64;
        if wg.streamed {
            self.vk.barrier_full(e.cb);
            let ih = e.ids_host.as_ref().unwrap();
            let (ih_buf, ih_host) = (ih.buf, ih.host);
            let rc = [avk::BufferCopy {
                src_offset: e.b_ids - e.act.addr,
                dst_offset: 0,
                size: (n_rows * hp.n_expert_used * 4) as u64,
            }];
            // SAFETY: recording command buffer, live buffers, in-bounds region
            unsafe { self.vk.device().cmd_copy_buffer(e.cb, e.act.buf, ih_buf, &rc) };
            e.flush_cb(m);
            let ts0 = now_s();
            let mut cnt = [0u16; MAX_EXPERT];
            let mut uniq = [0u32; MAX_EXPERT];
            let mut n_uniq = 0usize;
            let n_entries = n_rows * hp.n_expert_used;
            // SAFETY: ids_host holds MAX_T * n_expert_used u32s, just copied
            let ids = unsafe { std::slice::from_raw_parts(ih_host as *const u32, n_entries) };
            for &ex in ids {
                if ex < n_expert {
                    if cnt[ex as usize] == 0 {
                        uniq[n_uniq] = ex;
                        n_uniq += 1;
                    }
                    cnt[ex as usize] += 1;
                }
            }
            let st = e.slot_tbl.as_ref().unwrap();
            let ne = hp.n_expert;
            // SAFETY: slot_tbl holds 2 * n_expert u64s, host-mapped
            let tbl = unsafe { std::slice::from_raw_parts_mut(st.host as *mut u64, 2 * ne) };
            let (out_gu, out_dn) = tbl.split_at_mut(ne);
            m.ensure_experts(ip, &uniq[..n_uniq], &cnt, n_rows, out_gu, out_dn);
            e.timing.stream += now_s() - ts0;
            slot_gu = st.addr;
            slot_dn = st.addr + ne as u64 * 8;
            e.begin_cb();
        }

        let grid = e.iq1s_grid;
        let (beta, lb) = (hp.situ_beta, hp.situ_lb);
        let down_mm = format!("moe_down_mm_{}_l{lpr_d}_r{R_ROWS}", moe_tname(&wd));
        if n_rows > MOE_MM_MAX {
            let p: GuXmxPush = GuMmPush {
                wq: wg.q,
                ws: wg.s,
                wh: wg.h,
                wg: grid,
                x: e.b_x16,
                act: e.b_act16,
                cnt: e.b_cnt,
                off: e.b_off,
                list: e.b_list,
                tiles: e.b_tiles,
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
                xstride: emb,
                astride: n_ff,
            };
            e.push_indirect(&format!("moe_gu_xmx_{}", moe_tname(&wg)), 256, 8, &p, e.o_ind, true, true);

            let d: DnXmxPush = DMmPush {
                wq: wd.q,
                ws: wd.s,
                wh: wd.h,
                wg: grid,
                act: e.b_act16,
                mo: e.b_mo,
                cnt: e.b_cnt,
                off: e.b_off,
                list: e.b_list,
                tiles: e.b_tiles,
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
            e.push_indirect(&format!("moe_down_xmx_{}", moe_tname(&wd)), 256, 8, &d, e.o_ind + 12, true, false);
        } else {
            let d = DMmPush {
                wq: wd.q,
                ws: wd.s,
                wh: wd.h,
                wg: grid,
                act: e.b_actq,
                mo: e.b_mo,
                cnt: e.b_cnt,
                off: e.b_off,
                list: e.b_list,
                tiles: e.b_tiles,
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
            if n_rows == 1 {
                // single row: direct moe_gu_q runs concurrently with moe_route (no pre-barrier); one barrier_full
                // before the indirect moe_down_mm covers both b_ind/b_list and b_actq
                let p = GuPush {
                    wq: wg.q,
                    ws: wg.s,
                    wh: wg.h,
                    wg: grid,
                    x: e.b_moeq,
                    act: e.b_actq,
                    ids: e.b_ids,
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
                    xstride: blob(emb),
                    astride: blob(n_ff),
                };
                e.push(&format!("moe_gu_{}_l{lpr_g}", moe_tname(&wg)), 16 * lpr_g, 16, &p, n_ff / 32, n_used, 1, false);
                e.push_indirect(&down_mm, MV_WG, 16, &d, e.o_ind + 12, true, true);
            } else {
                let p = GuMmPush {
                    wq: wg.q,
                    ws: wg.s,
                    wh: wg.h,
                    wg: grid,
                    x: e.b_moeq,
                    act: e.b_actq,
                    cnt: e.b_cnt,
                    off: e.b_off,
                    list: e.b_list,
                    tiles: e.b_tiles,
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
                    xstride: blob(emb),
                    astride: blob(n_ff),
                };
                e.push_indirect(&format!("moe_gu_mm_{}_l{lpr_g}", moe_tname(&wg)), 32 * lpr_g, 16, &p, e.o_ind, true, true);
                e.push_indirect(&down_mm, MV_WG, 16, &d, e.o_ind + 12, true, false);
            }
        }

        // tree MoE post-conv + residual -> out
        {
            let cp = ConvResTreePush {
                mo: e.b_mo,
                y: out,
                res: e.b_f,
                planes: self.planes_buf.addr,
                meta: meta_addr,
                cw: ffn_post_conv,
                wts: e.b_wts,
                m: emb,
                n_used,
                ntok: nrows32,
                ring,
                chan_off: 4352,
                pad0: 0,
                pad1: 0,
                pad2: 0,
            };
            e.push("conv_res_tree_p0", 256, 16, &cp, emb.div_ceil(256), nrows32, 1, true);
            e.push("conv_res_tree_p1", 256, 16, &cp, emb.div_ceil(256), nrows32, 1, true);
        }
        out
    }

    #[inline]
    fn meta_of(&self, slot: usize) -> u64 {
        self.b_row_meta + (slot * Self::MAX_NODES * META_STRIDE * 4) as u64
    }

    /// Advance active nodes by one loop pass (`loops[i]` -> `loops[i] + 1`). Readout rows are those whose new
    /// depth is a readout depth; logits (softcapped) are returned only when `need_logits`.
    pub fn advance_nodes(&mut self, m: &mut Model, e: &mut Engine, node_ids: &[i32], loops: &[i32], need_logits: bool) -> AdvanceOut {
        const MN: usize = TwodsdRunner::MAX_NODES;
        let n_active = node_ids.len();
        if n_active == 0 {
            die!("twodsd_runner::advance_nodes: empty batch");
        }
        if loops.len() != n_active {
            die!("twodsd_runner::advance_nodes: loops size mismatch");
        }
        if n_active > MN {
            die!("twodsd_runner::advance_nodes: n_active {n_active} > MAX_NODES");
        }
        if m.experts_unloaded() {
            m.reload_experts(true);
        }

        let t0 = now_s();
        self.idx_cursor = 0;

        let s = self.hp.loop_start;
        let eend = self.hp.loop_end;
        let n_layer = self.hp.n_layer;
        let block_size = self.hp.block_size;
        let emb = self.hp.n_embd as u32;
        let embz = emb as usize;
        let fd = self.feat_dim as u32;

        // 1. classify rows: fresh (depth 0), later (depth > 0), readout (new depth is a readout depth)
        let mut active: Vec<NodeInfo> = Vec::with_capacity(n_active);
        let mut active_slots: Vec<u32> = Vec::with_capacity(n_active);
        let mut fresh_slots: Vec<u32> = Vec::new();
        let mut fresh_rows: Vec<usize> = Vec::new();
        let mut later_idx: Vec<u32> = Vec::new();
        let mut later_slots: Vec<u32> = Vec::new();
        let mut core_feat_dst: Vec<u32> = Vec::with_capacity(n_active);
        let mut ro_rows: Vec<usize> = Vec::new();
        let mut ro_slots: Vec<u32> = Vec::new();
        let mut coda_feat_dst: Vec<u32> = Vec::new();

        let (mut max_pos_fresh, mut max_pos_active, mut max_pos_ro) = (0u32, 0u32, 0u32);
        let sink_base = (self.readout_depths.len() * MN) as u32;

        for (i, (&id, &lp)) in node_ids.iter().zip(loops).enumerate() {
            let Some(&ni) = self.nodes.get(&id) else { die!("twodsd_runner::advance_nodes: unknown node {id}") };
            if ni.depth != lp {
                die!("twodsd_runner::advance_nodes: node {id} depth {} != loop {lp}", ni.depth);
            }
            if ni.depth >= self.r {
                die!("twodsd_runner::advance_nodes: node {id} already at R={}", self.r);
            }
            let slot = ni.slot as u32;
            let pos = ni.pos as u32;
            active.push(ni);
            active_slots.push(slot);
            max_pos_active = max_pos_active.max(pos);

            if ni.depth == 0 {
                fresh_rows.push(i);
                fresh_slots.push(slot);
                max_pos_fresh = max_pos_fresh.max(pos);
            } else {
                later_idx.push(i as u32);
                later_slots.push(slot);
            }

            let ro_idx = self.depth_to_ro_idx[(ni.depth + 1) as usize];
            if ro_idx >= 0 {
                let dst = (ro_idx as usize * MN) as u32 + slot;
                core_feat_dst.push(dst);
                ro_rows.push(i);
                ro_slots.push(slot);
                coda_feat_dst.push(dst);
                max_pos_ro = max_pos_ro.max(pos);
            } else {
                core_feat_dst.push(sink_base + i as u32);
            }
        }

        let n_fresh = fresh_rows.len();
        let n_later = later_idx.len();
        let n_ro = ro_rows.len();

        // 2. embed fresh tokens on host
        {
            // SAFETY: h_emb maps MAX_T * n_embd f32s; n_fresh <= MAX_NODES <= MAX_T
            let h = unsafe { std::slice::from_raw_parts_mut(e.h_emb as *mut f32, n_fresh * embz) };
            for (f, &row) in fresh_rows.iter().enumerate() {
                m.embed(active[row].token, &mut h[f * embz..(f + 1) * embz]);
            }
        }

        // 3. per-layer RowMeta on host
        for ip in 0..s {
            let plane = self.plane_id(ip, 0);
            for (f, &row) in fresh_rows.iter().enumerate() {
                self.build_row_meta(ip, f, &active[row], plane);
            }
        }
        for ip in s..eend {
            for (i, ni) in active.iter().enumerate() {
                self.build_row_meta(ip, i, ni, self.plane_id(ip, loops[i] + 1));
            }
        }
        for ip in eend..n_layer {
            for (rr, &i) in ro_rows.iter().enumerate() {
                self.build_row_meta(ip, rr, &active[i], self.plane_id(ip, loops[i] + 1));
            }
        }

        // 4. index arrays
        let idx_fresh_slots = self.upload_u32_vec(&fresh_slots);
        let mut idx_fresh_feat = vec![0u64; self.readout_depths.len()];
        if self.feat_dim > 0 && n_fresh > 0 {
            for (d, slot_addr) in idx_fresh_feat.iter_mut().enumerate() {
                let tmp: Vec<u32> = fresh_slots.iter().map(|&fs| (d * MN) as u32 + fs).collect();
                *slot_addr = self.upload_u32_vec(&tmp);
            }
        }
        let idx_active_slots = self.upload_u32_vec(&active_slots);
        let idx_later_idx = self.upload_u32_vec(&later_idx);
        let idx_later_slots = self.upload_u32_vec(&later_slots);
        let idx_core_feat = if self.feat_dim > 0 { self.upload_u32_vec(&core_feat_dst) } else { 0 };
        let idx_ro_slots = self.upload_u32_vec(&ro_slots);
        let idx_coda_feat = if self.feat_dim > 0 { self.upload_u32_vec(&coda_feat_dst) } else { 0 };

        let (b_a, b_b) = (e.b_a, e.b_b);
        let next_buf = |avoid: u64| if avoid == b_a { b_b } else { b_a };

        e.begin_cb();

        // ---- stage A: prelude (fresh rows only) ---------------------------------------------------
        if n_fresh > 0 {
            let nf = n_fresh as u32;
            e.scatter_f32(e.b_emb, self.b_node_b0, idx_fresh_slots, emb, nf, emb, 0, emb, 0);
            let mut blocks: Vec<u64> = Vec::new();
            let mut cur = e.b_emb;
            let no_later = LaterCtx::default();
            for ip in 0..s {
                let tap = self.tap_of_layer[ip];
                if self.feat_dim > 0 && tap >= 0 {
                    for &ff in &idx_fresh_feat {
                        e.scatter_f32(cur, self.b_node_feat, ff, emb, nf, emb, 0, fd, tap as u32 * emb);
                    }
                }
                let out = if ip + 1 == s { e.b_h6 } else { next_buf(cur) };
                cur = self.tree_layer(m, e, ip, n_fresh, self.meta_of(ip), max_pos_fresh, cur, out, &mut blocks, &no_later);
            }
            e.scatter_f32(cur, self.b_node_pre, idx_fresh_slots, emb, nf, emb, 0, emb, 0);
        }

        // ---- stage B: mixed-pass core (all active rows) -------------------------------------------
        {
            let na = n_active as u32;
            e.gather_f32(self.b_node_b0, self.b_work_b0, idx_active_slots, emb, na, emb, 0, emb, 0);
            e.gather_f32(self.b_node_pre, self.b_work_pre, idx_active_slots, emb, na, emb, 0, emb, 0);
            let mut lctx = LaterCtx { n_later, ..LaterCtx::default() };
            if n_later > 0 {
                lctx.b_idx = idx_later_idx;
                lctx.b_h12 = self.b_later_h12;
                lctx.b_o17 = self.b_later_o17;
                let nl = n_later as u32;
                e.gather_f32(self.b_node_h12, self.b_later_h12, idx_later_slots, emb, nl, emb, 0, emb, 0);
                e.gather_f32(self.b_node_o17, self.b_later_o17, idx_later_slots, emb, nl, emb, 0, emb, 0);
            }

            let mut blocks: Vec<u64> = vec![self.b_work_b0];
            let mut cur = self.b_work_pre;
            for ip in s..eend {
                let tap = self.tap_of_layer[ip];
                if self.feat_dim > 0 && tap >= 0 {
                    e.scatter_f32(cur, self.b_node_feat, idx_core_feat, emb, na, emb, 0, fd, tap as u32 * emb);
                }
                let out = if ip + 1 == eend {
                    self.b_work_o17
                } else if (ip + 1) % block_size == 0 {
                    self.b_work_h12
                } else {
                    next_buf(cur)
                };
                cur = self.tree_layer(m, e, ip, n_active, self.meta_of(ip), max_pos_active, cur, out, &mut blocks, &lctx);
            }
            e.scatter_f32(self.b_work_h12, self.b_node_h12, idx_active_slots, emb, na, emb, 0, emb, 0);
            e.scatter_f32(self.b_work_o17, self.b_node_o17, idx_active_slots, emb, na, emb, 0, emb, 0);
        }

        // ---- stage C: mixed-depth coda + LM head readout (readout rows only) ----------------------
        let mut out = AdvanceOut { readout_rows: ro_rows, argmax: vec![0; n_ro], logits: Vec::new() };
        if need_logits {
            out.logits.resize(n_ro * self.hp.n_vocab, 0.0);
        }

        if n_ro > 0 {
            let nr = n_ro as u32;
            e.gather_f32(self.b_node_b0, self.b_work_b0, idx_ro_slots, emb, nr, emb, 0, emb, 0);
            e.gather_f32(self.b_node_pre, self.b_work_pre, idx_ro_slots, emb, nr, emb, 0, emb, 0);
            e.gather_f32(self.b_node_h12, self.b_work_h12, idx_ro_slots, emb, nr, emb, 0, emb, 0);
            e.gather_f32(self.b_node_o17, self.b_work_o17, idx_ro_slots, emb, nr, emb, 0, emb, 0);

            let mut blocks: Vec<u64> = vec![self.b_work_b0, self.b_work_pre, self.b_work_h12];
            let mut cur = self.b_work_o17;
            let no_later = LaterCtx::default();
            for ip in eend..n_layer {
                let tap = self.tap_of_layer[ip];
                if self.feat_dim > 0 && tap >= 0 {
                    e.scatter_f32(cur, self.b_node_feat, idx_coda_feat, emb, nr, emb, 0, fd, tap as u32 * emb);
                }
                cur = self.tree_layer(m, e, ip, n_ro, self.meta_of(ip), max_pos_ro, cur, next_buf(cur), &mut blocks, &no_later);
            }

            e.ntok = n_ro;
            let (st, k) = states_with(&blocks, cur);
            e.mix(&st[..k], m.output_res_query, 1, e.b_fin, Some(&[m.output_norm]), 0, e.b_finq, true);
            if self.feat_dim > 0 && self.final_feature {
                e.scatter_f32(e.b_fin, self.b_node_feat, idx_coda_feat, emb, nr, emb, 0, fd, self.final_tap_idx as u32 * emb);
            }

            self.run_lm_head(m, e, n_ro, need_logits, &mut out.logits);
        }

        if e.cb != avk::CommandBuffer::null() {
            e.flush_cb(m);
        }

        for id in node_ids {
            if let Some(ni) = self.nodes.get_mut(id) {
                ni.depth += 1;
            }
        }
        for (dst, &v) in out.argmax.iter_mut().zip(self.argmax_buf.as_u32_slice(n_ro)) {
            *dst = v as i32;
        }

        self.timing.advance_s += now_s() - t0;
        self.timing.advance_calls += 1;
        self.timing.advance_cells += n_active as i32;
        out
    }

    fn run_lm_head(&mut self, m: &mut Model, e: &mut Engine, n_ro: usize, need_logits: bool, out_logits: &mut [f32]) {
        let emb = self.hp.n_embd as u32;
        let n_vocab = self.hp.n_vocab;
        let nv = n_vocab as u32;
        if need_logits && self.logits_host_buf.is_none() {
            self.logits_host_buf = Some(self.vk.alloc(Self::LOGIT_CHUNK * n_vocab * 4, "2dsd logits host", true));
        }
        let output = m.output;
        for c0 in (0..n_ro).step_by(Self::LOGIT_CHUNK) {
            let cn = Self::LOGIT_CHUNK.min(n_ro - c0);
            if cn > Engine::NT && self.vk.has_coopmat {
                e.ntok = cn;
                e.to_f16(e.b_fin + (c0 * emb as usize * 4) as u64, cn as u32 * emb, e.b_x16);
                e.xmx_dense(&output, e.b_x16, emb, 0, nv, self.logits_buf.addr, nv, 0, true);
            } else {
                let x = e.b_finq + c0 as u64 * blob(emb) as u64;
                let ep = MvqEpi { rows: nv, ..MvqEpi::default() };
                e.mvq(&output, &[x; 3], blob(emb), nv, nv, self.logits_buf.addr, nv, 0, 0, &ep, cn, true);
            }
            // softcap (30*tanh(v/30)) is strictly monotonic: skipped on greedy decode
            let ap = ArgmaxPush {
                logits: self.logits_buf.addr,
                out_ids: self.argmax_buf.addr + c0 as u64 * 4,
                n_rows: cn as u32,
                n_vocab: nv,
                softcap: if need_logits { self.hp.softcap } else { 0.0 },
                pad0: 0,
            };
            e.push("tree_softcap_argmax", 256, 16, &ap, cn as u32, 1, 1, true);

            if need_logits {
                let hb = self.logits_host_buf.as_ref().unwrap();
                self.vk.barrier_full(e.cb);
                let rc = [avk::BufferCopy { src_offset: 0, dst_offset: 0, size: (cn * n_vocab * 4) as u64 }];
                // SAFETY: recording command buffer, live buffers, in-bounds region
                unsafe { self.vk.device().cmd_copy_buffer(e.cb, self.logits_buf.buf, hb.buf, &rc) };
                e.flush_cb(m);
                out_logits[c0 * n_vocab..(c0 + cn) * n_vocab].copy_from_slice(hb.as_f32_slice(cn * n_vocab));
                if c0 + cn < n_ro {
                    e.begin_cb();
                }
            }
        }
    }

    /// Fast path when all active nodes start at depth 0 and readout_depths == {R}: prelude + core(0..R-1) +
    /// coda + LM head in one command buffer without intermediate node copies.
    pub fn advance_full(&mut self, m: &mut Model, e: &mut Engine, node_ids: &[i32], need_logits: bool) -> AdvanceFullOut {
        const MN: usize = TwodsdRunner::MAX_NODES;
        let n_active = node_ids.len();
        if n_active == 0 {
            die!("twodsd_runner::advance_full: empty batch");
        }
        if n_active > MN {
            die!("twodsd_runner::advance_full: n_active {n_active} > MAX_NODES");
        }
        if self.readout_depths.len() != 1 || self.readout_depths[0] != self.r {
            die!("twodsd_runner::advance_full: requires readout_depths == {{R}}");
        }
        if m.experts_unloaded() {
            m.reload_experts(true);
        }

        let t0 = now_s();
        self.idx_cursor = 0;

        let s = self.hp.loop_start;
        let eend = self.hp.loop_end;
        let n_layer = self.hp.n_layer;
        let block_size = self.hp.block_size;
        let n_slots = self.hp.n_slots();
        let emb = self.hp.n_embd as u32;
        let embz = emb as usize;
        let fd = self.feat_dim as u32;
        let na = n_active as u32;
        let r = self.r as usize;
        let r_ro_idx = self.depth_to_ro_idx[r] as usize;

        let mut active: Vec<NodeInfo> = Vec::with_capacity(n_active);
        let mut feat_dst: Vec<u32> = Vec::with_capacity(n_active);
        let mut max_pos = 0u32;
        for &id in node_ids {
            let Some(&ni) = self.nodes.get(&id) else { die!("twodsd_runner::advance_full: unknown node {id}") };
            if ni.depth != 0 {
                die!("twodsd_runner::advance_full: node {id} depth {} != 0", ni.depth);
            }
            feat_dst.push((r_ro_idx * MN) as u32 + ni.slot as u32);
            max_pos = max_pos.max(ni.pos as u32);
            active.push(ni);
        }

        // 1. embed all tokens on host
        {
            // SAFETY: h_emb maps MAX_T * n_embd f32s; n_active <= MAX_NODES <= MAX_T
            let h = unsafe { std::slice::from_raw_parts_mut(e.h_emb as *mut f32, n_active * embz) };
            for (i, ni) in active.iter().enumerate() {
                m.embed(ni.token, &mut h[i * embz..(i + 1) * embz]);
            }
        }

        // 2. RowMeta once per row (slot 0), replicated across slots 1..n_slots-1 (only the plane id differs)
        for (i, ni) in active.iter().enumerate() {
            self.build_row_meta(0, i, ni, 0);
            let src = self.row_meta_ptr(0, i);
            // SAFETY: src/dst are distinct META_STRIDE rows of the RowMeta region; m[7] <= MAX_PATH
            unsafe {
                let words = 8 + *src.add(7) as usize;
                for sl in 1..n_slots {
                    let dst = self.row_meta_ptr(sl, i);
                    std::ptr::copy_nonoverlapping(src, dst, words);
                    *dst.add(2) = sl as u32;
                }
            }
        }

        let idx_feat = if self.feat_dim > 0 { self.upload_u32_vec(&feat_dst) } else { 0 };
        let (b_a, b_b) = (e.b_a, e.b_b);
        let next_buf = |avoid: u64| if avoid == b_a { b_b } else { b_a };

        e.begin_cb();

        // ---- stage A: prelude (layers 0..S-1) ----------------------------------------------------
        let mut blocks: Vec<u64> = Vec::new();
        let mut cur = e.b_emb;
        let no_later = LaterCtx::default();
        for ip in 0..s {
            let tap = self.tap_of_layer[ip];
            if self.feat_dim > 0 && tap >= 0 {
                e.scatter_f32(cur, self.b_node_feat, idx_feat, emb, na, emb, 0, fd, tap as u32 * emb);
            }
            let out = if ip + 1 == s { e.b_h6 } else { next_buf(cur) };
            let meta = self.meta_of(self.plane_id(ip, 0) as usize);
            cur = self.tree_layer(m, e, ip, n_active, meta, max_pos, cur, out, &mut blocks, &no_later);
        }
        let prelude = cur;
        let prelude_blocks = blocks.clone();

        // ---- stage B: core passes 0..R-1 (ping-pong h12/o17 in work/later buffers, zero copies) ---
        let h12_buf = [self.b_work_h12, self.b_later_h12];
        let o17_buf = [self.b_work_o17, self.b_later_o17];
        for pass in 0..r {
            let depth = pass + 1;
            blocks.clone_from(&prelude_blocks);
            cur = prelude;
            let mut lctx = LaterCtx::default();
            if pass > 0 {
                lctx.n_later = n_active;
                lctx.b_h12 = h12_buf[(pass - 1) & 1];
                lctx.b_o17 = o17_buf[(pass - 1) & 1];
            }
            for ip in s..eend {
                let tap = self.tap_of_layer[ip];
                if depth == r && self.feat_dim > 0 && tap >= 0 {
                    e.scatter_f32(cur, self.b_node_feat, idx_feat, emb, na, emb, 0, fd, tap as u32 * emb);
                }
                let out = if ip + 1 == eend {
                    o17_buf[pass & 1]
                } else if (ip + 1) % block_size == 0 {
                    h12_buf[pass & 1]
                } else {
                    next_buf(cur)
                };
                let meta = self.meta_of(self.plane_id(ip, depth as i32) as usize);
                cur = self.tree_layer(m, e, ip, n_active, meta, max_pos, cur, out, &mut blocks, &lctx);
            }
        }

        // ---- stage C: coda (layers Eend..n_layer-1) + LM head + argmax ----------------------------
        for ip in eend..n_layer {
            let tap = self.tap_of_layer[ip];
            if self.feat_dim > 0 && tap >= 0 {
                e.scatter_f32(cur, self.b_node_feat, idx_feat, emb, na, emb, 0, fd, tap as u32 * emb);
            }
            let meta = self.meta_of(self.plane_id(ip, self.r) as usize);
            cur = self.tree_layer(m, e, ip, n_active, meta, max_pos, cur, next_buf(cur), &mut blocks, &no_later);
        }

        e.ntok = n_active;
        let (st, k) = states_with(&blocks, cur);
        e.mix(&st[..k], m.output_res_query, 1, e.b_fin, Some(&[m.output_norm]), 0, e.b_finq, true);
        if self.feat_dim > 0 && self.final_feature {
            e.scatter_f32(e.b_fin, self.b_node_feat, idx_feat, emb, na, emb, 0, fd, self.final_tap_idx as u32 * emb);
        }

        let mut out = AdvanceFullOut { argmax: vec![0; n_active], logits: Vec::new() };
        if need_logits {
            out.logits.resize(n_active * self.hp.n_vocab, 0.0);
        }
        self.run_lm_head(m, e, n_active, need_logits, &mut out.logits);
        if e.cb != avk::CommandBuffer::null() {
            e.flush_cb(m);
        }

        for id in node_ids {
            if let Some(ni) = self.nodes.get_mut(id) {
                ni.depth = self.r;
            }
        }
        for (dst, &v) in out.argmax.iter_mut().zip(self.argmax_buf.as_u32_slice(n_active)) {
            *dst = v as i32;
        }

        self.timing.advance_s += now_s() - t0;
        self.timing.advance_calls += self.r;
        self.timing.advance_cells += n_active as i32 * self.r;
        out
    }
}
