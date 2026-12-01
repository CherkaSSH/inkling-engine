//! `qwen4exp` forward pass on Vulkan.
//!
//! Residual: `hc` streams [T][hc][n_embd]. Each layer: attention mixer -> token mixer (GDN or QSA) -> combine,
//! FFN mixer -> MoE + shared expert -> combine. The head mixer feeds the LM head.
//! Matvecs use the DP4A `mvq` kernels on int8 activation blobs; everything else is `q4x.comp`.
//! Stages not implemented yet can be fed from llama.cpp reference dumps (`--ref DIR`, tools/ref_dump.cpp).
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use ash::vk;

use crate::die;
use crate::engine::{DownPush, GuPush, MV_WG, lpr_for, mvq_name, tname};
use crate::model::GpuMat;
use crate::qwen4::model::{HcMix, Q4Model};
use crate::shaders::find_shader;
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
}

const fn blob(k: usize) -> usize {
    k + k / 2
}

/// qsa.comp push constants
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct QsaPush {
    addr: [u64; 8],
    n: [u32; 8],
    f: [f32; 4],
}
/// Byte offsets of the activation buffer, sized for `t` tokens.
struct Layout {
    res: usize,
    xn: usize,
    xnq: usize,
    lo: usize,
    loq: usize,
    inj: usize,
    gate: usize,
    mix: usize,
    mixq: usize,
    out: usize,
    // GDN
    qkv: usize,
    conv: usize,
    z: usize,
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
    thr: usize,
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
    logits: usize,
    total: usize,
    /// row stride of `scores`: QSA blocks in the context
    n_blocks: usize,
}

impl Layout {
    fn new(m: &Q4Model, t: usize, n_ctx: usize) -> Self {
        let ple_in = m.hp.ple.as_ref().map_or(32, |p| p.n_heads * p.head_dim);
        let hp = &m.hp;
        let (e, hc) = (hp.n_embd, hp.hc);
        let mut off = 0usize;
        let mut take = |b: usize| {
            let o = off;
            off += b.next_multiple_of(256);
            o
        };
        let mut l = Layout {
            res: take(t * hc * e * 4),
            xn: take(t * hc * e * 4),
            xnq: take(t * blob(hc * e)),
            lo: take(t * hp.hc_rank * 4),
            loq: take(t * blob(hp.hc_rank)),
            inj: take(t * hc * 4),
            gate: take(t * hc * e * 4),
            mix: take(t * e * 4),
            mixq: take(t * blob(e)),
            out: take(t * e * 4),
            qkv: take(t * hp.conv_dim() * 4),
            conv: take(t * hp.conv_dim() * 4),
            z: take(t * hp.v_dim() * 4),
            ba: take(t * 2 * hp.ssm_v_heads * 4),
            gout: take(t * hp.v_dim() * 4),
            goutq: take(t * blob(hp.v_dim())),
            rlog: take(t * hp.n_expert * 4),
            ids: take(t * hp.n_used * 4),
            wts: take(t * hp.n_used * 4),
            eact: take(t * hp.n_used * blob(hp.n_ff_exp)),
            moe: take(t * e * 4),
            sgu: take(t * 2 * hp.n_ff_shexp.max(1) * 4),
            sact: take(t * hp.n_ff_shexp.max(32) * 4),
            sactq: take(t * blob(hp.n_ff_shexp.max(32))),
            sh: take(t * e * 4),
            sg: take(t * 4),
            qfull: take(t * hp.n_head * 2 * hp.head_dim * 4),
            kvo: take(t * 2 * hp.n_head_kv * hp.head_dim * 4),
            iqk: take(t * (hp.idx_heads + 1) * hp.idx_dim * 4),
            q: take(t * hp.n_head * hp.head_dim * 4),
            qgate: take(t * hp.n_head * hp.head_dim * 4),
            iq: take(t * hp.idx_heads * hp.idx_dim * 4),
            scores: take(t * (n_ctx / hp.kpool.max(1)).max(1) * 4),
            thr: take(t * 4),
            aout: take(t * hp.n_head * hp.head_dim * 4),
            aoutq: take(t * blob(hp.n_head * hp.head_dim)),
            ple_emb: take(t * ple_in * 4),
            ple_embq: take(t * blob(ple_in)),
            ple_key: take(t * hc * e * 4),
            ple_val: take(t * e * 4),
            ple_g: take(t * hc * 4),
            ple_gated: take(t * hc * e * 4),
            ple_norm: take(t * hc * e * 4),
            logits: take(hp.n_vocab * 4),
            total: 0,
            n_blocks: (n_ctx / hp.kpool.max(1)).max(1),
        };
        l.total = off;
        l
    }
}

/// Per-layer recurrent state (GDN conv history + delta-rule state), in one device buffer.
struct GdnState {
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

pub struct Q4Engine {
    vk: Arc<VkContext>,
    /// owns the recurrent state that `gdn_state` addresses
    _state: VkBuffer,
    gdn_state: Vec<Option<GdnState>>,
    /// PLE conv history, f32 [hc * n_embd][(kernel - 1) * ngram], oldest first
    ple_state: u64,
    /// the tokens before the current chunk (the PLE n-gram predecessors), at most ngram - 1
    history: Vec<i32>,
    _kv: VkBuffer,
    qsa_cache: Vec<Option<QsaCache>>,
    pub n_ctx: usize,
    saved: Vec<Option<VkBuffer>>,
    /// PLE token history of each checkpoint
    saved_hist: Vec<Vec<i32>>,
    pipes: HashMap<String, Arc<VkPipeline>>,
    cb: vk::CommandBuffer,
    pub max_t: usize,
    act: VkBuffer,
    lay: Layout,
    ntok: usize,
    dump: Option<PathBuf>,
    /// dump only names containing one of these (empty: all)
    dump_only: Vec<String>,
    dump_seen: HashMap<String, usize>,
}

impl Q4Engine {
    pub fn new(m: &Q4Model, vk: Arc<VkContext>, max_t: usize, n_ctx: usize) -> Self {
        let hp = &m.hp;
        if hp.kpool == 0 || !hp.idx_top_k.is_multiple_of(hp.kpool) || hp.head_dim != 256 || hp.idx_dim > 256 {
            die!("qwen4exp: QSA kernels need kpool > 0 dividing top_k, head_dim 256, indexer dim <= 256");
        }
        let n_ctx = n_ctx.next_multiple_of(hp.kpool);
        let lay = Layout::new(m, max_t, n_ctx);
        let act = vk.alloc(lay.total, "qwen4 act", true);
        let kvb = (n_ctx * hp.n_head_kv * hp.head_dim * 2).next_multiple_of(256);
        let rawb = (n_ctx * hp.idx_dim * 2).next_multiple_of(256);
        let poolb = (n_ctx / hp.kpool * hp.idx_dim * 2).next_multiple_of(256);
        let per = 2 * kvb + rawb + poolb;
        let n_qsa = hp.is_recurrent.iter().filter(|&&r| !r).count();
        let kv = vk.alloc((n_qsa * per).max(256), "qwen4 kv", false);
        let mut koff = kv.addr;
        let qsa_cache = (0..hp.n_layer)
            .map(|il| {
                (!hp.is_recurrent[il]).then(|| {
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
        let state = vk.alloc((n_gdn * (conv_b + ssm_b) + ple_b).max(256), "qwen4 state", true);
        let ple_state = state.addr + (n_gdn * (conv_b + ssm_b)) as u64;
        let mut off = 0u64;
        let gdn_state = (0..hp.n_layer)
            .map(|il| {
                hp.is_recurrent[il].then(|| {
                    let s = GdnState { conv: state.addr + off, ssm: state.addr + off + conv_b as u64 };
                    off += (conv_b + ssm_b) as u64;
                    s
                })
            })
            .collect();
        // SAFETY: fresh host-visible buffer; recurrent state starts at zero
        unsafe { std::ptr::write_bytes(state.host, 0, state.size) };
        let cb = vk.begin(true);
        Self {
            vk,
            _state: state,
            gdn_state,
            ple_state,
            history: Vec::new(),
            _kv: kv,
            qsa_cache,
            n_ctx,
            saved: Vec::new(),
            saved_hist: Vec::new(),
            pipes: HashMap::new(),
            cb,
            max_t,
            act,
            lay,
            ntok: 0,
            dump: None,
            dump_only: Vec::new(),
            dump_seen: HashMap::new(),
        }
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

    fn pipe(&mut self, name: &str, wg: u32, subgroup: u32) -> Arc<VkPipeline> {
        let key = format!("{name}/{wg}");
        if let Some(p) = self.pipes.get(&key) {
            return Arc::clone(p);
        }
        let code = find_shader(name).unwrap_or_else(|| die!("shader {name} not built"));
        let spec: Vec<u32> = if wg > 0 { vec![wg] } else { vec![] };
        let p = Arc::new(self.vk.pipeline(name, code, 192, &spec, subgroup));
        self.pipes.insert(key, Arc::clone(&p));
        p
    }

    fn dispatch<T: Copy>(&mut self, name: &str, wg: u32, sg: u32, p: &T, g: [u32; 3]) {
        let pipe = self.pipe(name, wg, sg);
        let mut buf = [0u8; 192];
        let src = as_bytes(p);
        buf[..src.len()].copy_from_slice(src);
        self.vk.dispatch_bytes(self.cb, &pipe, &buf, g[0], g[1], g[2]);
        self.vk.barrier(self.cb);
    }

    fn op(&mut self, op: &str, abcd: [u64; 4], n: [u32; 4], f: [f32; 2], g: [u32; 3]) {
        let p = OpPush { a: abcd[0], b: abcd[1], c: abcd[2], d: abcd[3], n, f };
        self.dispatch(&format!("q4x_{op}"), 0, 16, &p, g);
    }

    /// submit everything recorded so far and wait (start of a fresh command buffer)
    fn sync(&mut self) {
        self.vk.end(self.cb);
        self.vk.submit_wait(self.cb);
        self.vk.free_cmd(self.cb);
        self.cb = self.vk.begin(true);
    }

    fn read(&mut self, off: usize, n: usize) -> Vec<f32> {
        let mut v = vec![0f32; n];
        // SAFETY: act is host-visible (cached, host_read) and idle after sync
        unsafe { std::ptr::copy_nonoverlapping(self.act.host.add(off) as *const f32, v.as_mut_ptr(), n) };
        v
    }

    fn write(&mut self, off: usize, v: &[f32]) {
        // SAFETY: act is host-visible; the GPU is idle between submits
        unsafe { std::ptr::copy_nonoverlapping(v.as_ptr(), self.act.host.add(off) as *mut f32, v.len()) };
    }

    /// write `n` floats per token at `off` to the dump dir as `name` (a repeated name gets ~1, ~2, ...)
    fn dump(&mut self, name: &str, off: usize, per_tok: usize) {
        let Some(dir) = self.dump.clone() else { return };
        if !self.dump_only.is_empty() && !self.dump_only.iter().any(|f| name.contains(f.as_str())) {
            return;
        }
        self.sync();
        let k = self.dump_seen.entry(name.to_string()).or_insert(0);
        let full = if *k == 0 { name.to_string() } else { format!("{name}~{k}") };
        *k += 1;
        let v = self.read(off, per_tok * self.ntok);
        let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        std::fs::write(dir.join(format!("{full}.f32")), bytes).unwrap_or_else(|e| die!("dump {full}: {e}"));
        let line = format!("{full} {per_tok} {} 1 1\n", self.ntok);
        use std::io::Write;
        let mut f = std::fs::OpenOptions::new().create(true).append(true).open(dir.join("index.txt")).unwrap();
        f.write_all(line.as_bytes()).unwrap();
    }

    /// Y[t][0..w.m] = W . blob[t] for the current tokens (ystride floats per token)
    fn mv(&mut self, w: &GpuMat, xq: u64, k: usize, y: u64, ystride: usize) {
        let ntok = self.ntok;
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
        let r = if ntok == 1 { 2 } else { 1 };
        let lpr = lpr_for(w.ty, w.k);
        let rows = MV_WG / lpr * r;
        let name = mvq_name(w.ty, if ntok == 1 { 1 } else { 8 }, 0, lpr, r);
        let g = p.m.div_ceil(rows);
        self.dispatch(&name, MV_WG, 16, &p, [g, 1, 1]);
    }

    /// blob[t] = int8(X[t][0..k]) for the current tokens
    fn quant(&mut self, x: u64, xstride: usize, k: usize, q: u64) {
        if !k.is_multiple_of(32) {
            die!("quant: K={k} is not a multiple of 32");
        }
        let n = [k as u32, xstride as u32, blob(k) as u32, 0];
        self.op("quant", [x, q, 0, 0], n, [0.0; 2], [(k / 32).div_ceil(256) as u32, self.ntok as u32, 1]);
    }

    /// grouped RMSNorm (groups of `d` within rows of `xstride`), weight index modulo `wmod`
    #[allow(clippy::too_many_arguments)]
    fn rms(&mut self, x: u64, xstride: usize, w: u64, wmod: usize, y: u64, ystride: usize, d: usize, groups: usize, eps: f32) {
        let n = [d as u32, xstride as u32, ystride as u32, wmod as u32];
        self.op("rms", [x, w, y, 0], n, [eps, 0.0], [groups as u32, self.ntok as u32, 1]);
    }

    /// hyper-connection mixer over `res`: writes the mixed stream to `mix` (+ blob) and the raw inject
    fn hc_mix(&mut self, m: &Q4Model, mx: &HcMix, il: i32) {
        let hp = &m.hp;
        let (e, hc, lr) = (hp.n_embd, hp.hc, hp.hc_rank);
        let he = hc * e;
        let (res, xn, xnq, lo, loq, inj, gate, mix, mixq) = (
            self.at(self.lay.res),
            self.at(self.lay.xn),
            self.at(self.lay.xnq),
            self.at(self.lay.lo),
            self.at(self.lay.loq),
            self.at(self.lay.inj),
            self.at(self.lay.gate),
            self.at(self.lay.mix),
            self.at(self.lay.mixq),
        );
        let tag = |s: &str| if il >= 0 { format!("{s}-{il}") } else { s.to_string() };
        self.rms(res, he, mx.norm, he, xn, he, e, hc, hp.eps);
        self.dump(&tag("hc_norm"), self.lay.xn, he);
        self.quant(xn, he, he, xnq);
        self.mv(&mx.down, xnq, he, lo, lr);
        let g = [lr.div_ceil(256) as u32, self.ntok as u32, 1];
        self.op("silu", [lo, 0, lo, 0], [lr as u32, lr as u32, lr as u32, 0], [1.0 / hc as f32, 0.0], g);
        self.quant(lo, lr, lr, loq);
        self.mv(&mx.up, loq, lr, gate, he);
        self.dump(&tag("hc_gate"), self.lay.gate, he);
        let g = [e.div_ceil(256) as u32, self.ntok as u32, 1];
        self.op("hc_pre", [xn, gate, mix, 0], [e as u32, hc as u32, 0, 0], [0.0; 2], g);
        self.dump(&tag("hc_mixed"), self.lay.mix, e);
        self.quant(mix, e, e, mixq);
        if let Some(w) = mx.inject {
            self.mv(&w, xnq, he, inj, hc);
            if self.dump.is_some() {
                // llama.cpp dumps the inject already scaled by 1/hc
                self.sync();
                let v: Vec<f32> = self.read(self.lay.inj, hc * self.ntok).iter().map(|x| x / hc as f32).collect();
                let tmp = self.lay.lo;
                let saved = self.read(tmp, hc * self.ntok);
                self.write(tmp, &v);
                self.dump(&tag("hc_inject"), tmp, hc);
                self.write(tmp, &saved);
            }
        }
    }

    /// res[t][s] += out[t] * 2 sigmoid(inject[t][s] / hc)
    fn hc_combine(&mut self, m: &Q4Model, il: i32) {
        let hp = &m.hp;
        let (e, hc) = (hp.n_embd, hp.hc);
        let (res, out, inj) = (self.at(self.lay.res), self.at(self.lay.out), self.at(self.lay.inj));
        let g = [e.div_ceil(256) as u32, hc as u32, self.ntok as u32];
        self.op("hc_post", [res, out, inj, 0], [e as u32, hc as u32, hc as u32, 0], [1.0 / hc as f32, 0.0], g);
        self.dump(&format!("hc_combine-{il}"), self.lay.res, hc * e);
    }

    /// Gated DeltaNet token mixer on `mix` -> `out`
    fn gdn(&mut self, m: &Q4Model, il: usize) {
        let hp = &m.hp;
        let g = m.layers[il].gdn.unwrap();
        let (e, c, vd, sd) = (hp.n_embd, hp.conv_dim(), hp.v_dim(), hp.ssm_state);
        let (hk, hv) = (hp.ssm_k_heads, hp.ssm_v_heads);
        let st = self.gdn_state[il].as_ref().map(|s| (s.conv, s.ssm)).unwrap();
        let (mixq, qkv, conv, z, ba, gout, goutq, out) = (
            self.at(self.lay.mixq),
            self.at(self.lay.qkv),
            self.at(self.lay.conv),
            self.at(self.lay.z),
            self.at(self.lay.ba),
            self.at(self.lay.gout),
            self.at(self.lay.goutq),
            self.at(self.lay.out),
        );
        let n = self.ntok as u32;
        self.mv(&g.qkv, mixq, e, qkv, c);
        self.dump(&format!("linear_attn_qkv_mixed-{il}"), self.lay.qkv, c);
        self.mv(&g.z, mixq, e, z, vd);
        self.mv(&g.ba, mixq, e, ba, 2 * hv);
        self.dump(&format!("z-{il}"), self.lay.z, vd);
        self.dump(&format!("q4_beta_alpha-{il}"), self.lay.ba, 2 * hv);
        self.op("gdn_conv", [qkv, g.conv, conv, st.0], [c as u32, hp.ssm_conv as u32, n, 0], [0.0; 2], [c.div_ceil(256) as u32, 1, 1]);
        self.dump(&format!("conv_output_silu-{il}"), self.lay.conv, c);
        // L2-normalize the q and k heads in place: x / sqrt(sum x^2 + eps) == rms_norm(x, eps / S) / sqrt(S)
        let n4 = [sd as u32, c as u32, c as u32, 1];
        self.op("rms", [conv, 0, conv, 0], n4, [hp.eps / sd as f32, 1.0 / (sd as f32).sqrt()], [(2 * hk) as u32, n, 1]);
        self.dump(&format!("q_conv_predelta-{il}"), self.lay.conv, c);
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
        }
        let rp = RecPush { qkv: conv, ba, state: st.1, out: gout, dt: g.dt_bias, a: g.a, ntok: n, hk: hk as u32, hv: hv as u32, stride: c as u32 };
        // columns per workgroup: 512 lanes / (sd / 8 lanes per column)
        let cols = 512 / (sd / 8);
        self.dispatch(&format!("gdn_recur_s{sd}"), 0, 16, &rp, [hv as u32, sd.div_ceil(cols) as u32, 1]);
        self.op("gnorm", [gout, g.norm, gout, z], [sd as u32, hv as u32, 0, 0], [hp.eps, 0.0], [hv as u32, n, 1]);
        self.dump(&format!("final_output-{il}"), self.lay.gout, vd);
        self.quant(gout, vd, vd, goutq);
        self.mv(&g.out, goutq, vd, out, e);
        self.dump(&format!("linear_attn_out-{il}"), self.lay.out, e);
    }

    /// routed MoE + gated shared expert on `mix` -> `out`
    fn ffn(&mut self, m: &Q4Model, il: usize) {
        let hp = &m.hp;
        let l = m.layers[il];
        let (e, ne, nu, ff) = (hp.n_embd, hp.n_expert, hp.n_used, hp.n_ff_exp);
        let n = self.ntok as u32;
        let (mix, mixq, rlog, ids, wts, eact, moe, out) = (
            self.at(self.lay.mix),
            self.at(self.lay.mixq),
            self.at(self.lay.rlog),
            self.at(self.lay.ids),
            self.at(self.lay.wts),
            self.at(self.lay.eact),
            self.at(self.lay.moe),
            self.at(self.lay.out),
        );
        self.op("mv_f32", [l.router, mix, rlog, 0], [e as u32, ne as u32, e as u32, 0], [0.0; 2], [ne as u32, n, 1]);
        self.dump(&format!("ffn_moe_logits-{il}"), self.lay.rlog, ne);
        self.op("route", [rlog, ids, wts, 0], [ne as u32, nu as u32, n, 0], [hp.expert_weights_scale, 0.0], [n.div_ceil(256), 1, 1]);
        self.dump(&format!("ffn_moe_weights_norm-{il}"), self.lay.wts, nu);
        let (wg, wd) = (l.exp_gu, l.exp_down);
        let gp = GuPush {
            wq: wg.q,
            ws: wg.s,
            wh: wg.h,
            x: mixq,
            act: eact,
            ids,
            es_q: wg.es_q,
            es_s: wg.es_s,
            es_h: wg.es_h,
            k: wg.k,
            n_ff: ff as u32,
            blk_row: wg.blk_row,
            n_used: nu as u32,
            xstride: blob(e) as u32,
            astride: blob(ff) as u32,
            ..Default::default()
        };
        let lpr_g = lpr_for(wg.ty, wg.k);
        self.dispatch(&format!("moe_gu_silu_{}_l{lpr_g}", tname(wg.ty)), 16 * lpr_g, 16, &gp, [(ff / 32) as u32, nu as u32, n]);
        let lpr_d = lpr_for(wd.ty, wd.k);
        let rpw = 16 / lpr_d;
        let nt = if n == 1 { 1 } else { 8 };
        let mut t0 = 0usize;
        while t0 < self.ntok {
            let c = (self.ntok - t0).min(nt);
            let dp = DownPush {
                wq: wd.q,
                ws: wd.s,
                wh: wd.h,
                act: eact + (t0 * nu * blob(ff)) as u64,
                ids: ids + (t0 * nu * 4) as u64,
                wts: wts + (t0 * nu * 4) as u64,
                y: moe + (t0 * e * 4) as u64,
                es_q: wd.es_q,
                es_s: wd.es_s,
                es_h: wd.es_h,
                k: wd.k,
                m: wd.m,
                blk_row: wd.blk_row,
                n_used: nu as u32,
                ntok: c as u32,
                astride: blob(ff) as u32,
                ..Default::default()
            };
            let name = format!("moe_down_plain_{}_n{nt}_l{lpr_d}_r1", tname(wd.ty));
            self.dispatch(&name, 16 * nu as u32, 16, &dp, [wd.m.div_ceil(rpw), 1, 1]);
            t0 += c;
        }
        self.dump(&format!("ffn_moe_out-{il}"), self.lay.moe, e);
        if l.sh_gu.m == 0 {
            let g = [e.div_ceil(256) as u32, n, 1];
            self.op("bcast", [moe, 0, out, 0], [e as u32, 1, 0, 0], [0.0; 2], [g[0], 1, n]);
            return;
        }
        let sf = hp.n_ff_shexp;
        let (sgu, sact, sactq, sh, sg) =
            (self.at(self.lay.sgu), self.at(self.lay.sact), self.at(self.lay.sactq), self.at(self.lay.sh), self.at(self.lay.sg));
        self.mv(&l.sh_gu, mixq, e, sgu, 2 * sf);
        self.op("swiglu", [sgu, 0, sact, 0], [sf as u32, 0, 0, 0], [0.0; 2], [sf.div_ceil(256) as u32, n, 1]);
        self.quant(sact, sf, sf, sactq);
        self.mv(&l.sh_down, sactq, sf, sh, e);
        self.dump(&format!("ffn_shexp-{il}"), self.lay.sh, e);
        self.op("mv_f32", [l.sh_gate, mix, sg, 0], [e as u32, 1, e as u32, 0], [0.0; 2], [1, n, 1]);
        self.op("shexp_add", [moe, sh, out, sg], [e as u32, 0, 0, 0], [0.0; 2], [e.div_ceil(256) as u32, n, 1]);
        self.dump(&format!("ffn_out-{il}"), self.lay.out, e);
    }

    /// Snapshot the recurrent state (GDN conv + delta-rule, PLE conv, PLE token history) into checkpoint `slot`
    /// (prompt cache, draft rollback).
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
        self.sync();
        // SAFETY: recording command buffer, live buffers of equal size
        unsafe { self.vk.device().cmd_copy_buffer(self.cb, src, dst, &[r]) };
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

    /// QSA full-attention token mixer on `mix` -> `out`, tokens at [pos0, pos0 + ntok)
    fn qsa(&mut self, m: &Q4Model, il: usize, pos0: usize) {
        let hp = &m.hp;
        let a = m.layers[il].qsa.unwrap();
        let (e, nh, nkv, d, nih, di, kp) = (hp.n_embd, hp.n_head, hp.n_head_kv, hp.head_dim, hp.idx_heads, hp.idx_dim, hp.kpool);
        if pos0 + self.ntok > self.n_ctx {
            die!("qwen4exp: context full ({} cells)", self.n_ctx);
        }
        let c = self.qsa_cache[il].as_ref().map(|c| (c.k, c.v, c.raw, c.pooled)).unwrap();
        let (mixq, qfull, kvo, iqk, q, qgate, iq, scores, thr, aout, aoutq, out) = (
            self.at(self.lay.mixq),
            self.at(self.lay.qfull),
            self.at(self.lay.kvo),
            self.at(self.lay.iqk),
            self.at(self.lay.q),
            self.at(self.lay.qgate),
            self.at(self.lay.iq),
            self.at(self.lay.scores),
            self.at(self.lay.thr),
            self.at(self.lay.aout),
            self.at(self.lay.aoutq),
            self.at(self.lay.out),
        );
        let n = self.ntok as u32;
        self.mv(&a.wq, mixq, e, qfull, nh * 2 * d);
        self.mv(&a.wkv, mixq, e, kvo, 2 * nkv * d);
        self.mv(&a.idx_qk, mixq, e, iqk, (nih + 1) * di);
        self.dump(&format!("q4_qfull-{il}"), self.lay.qfull, nh * 2 * d);
        self.dump(&format!("q4_kv-{il}"), self.lay.kvo, 2 * nkv * d);
        self.dump(&format!("q4_iqk-{il}"), self.lay.iqk, (nih + 1) * di);
        let base = hp.rope_base;
        let nb = self.lay.n_blocks as u32;
        let qp = |addr: [u64; 8], n: [u32; 8], f: [f32; 4]| QsaPush { addr, n, f };
        let (p0, nr) = (pos0 as u32, hp.n_rot as u32);
        let p = qp([qfull, kvo, a.q_norm, a.k_norm, q, qgate, c.0, c.1], [nh as u32, nkv as u32, d as u32, p0, nr, 0, 0, 0], [hp.eps, base, 0.0, 0.0]);
        self.dispatch("qsa_qk", 0, 16, &p, [(nh + nkv) as u32, n, 1]);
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
        let nblk = ((pos0 + self.ntok) / kp).max(1) as u32;
        let p = qp([scores, 0, 0, 0, iq, 0, 0, c.3], [nih as u32, 0, di as u32, p0, 0, kp as u32, nb, topn], [1.0 / (di as f32).sqrt(), 0.0, 0.0, 0.0]);
        self.dispatch("qsa_score", 0, 16, &p, [nblk.div_ceil(256), n, 1]);
        self.dump(&format!("q4_score-{il}"), self.lay.scores, nb as usize);
        let p = qp([scores, thr, 0, 0, 0, 0, 0, 0], [0, 0, 0, p0, n, kp as u32, nb, topn], [0.0; 4]);
        self.dispatch("qsa_select", 0, 16, &p, [n, 1, 1]);
        self.dump(&format!("q4_sel-{il}"), self.lay.scores, nb as usize);
        let p = qp([scores, thr, aout, 0, q, qgate, c.0, c.1], [nh as u32, nkv as u32, d as u32, p0, 0, kp as u32, nb, topn], [1.0 / (d as f32).sqrt(), 0.0, 0.0, 0.0]);
        self.dispatch("qsa_attn", 0, 16, &p, [nh as u32, n, 1]);
        self.dump(&format!("attn_gated-{il}"), self.lay.aout, nh * d);
        self.quant(aout, nh * d, nh * d, aoutq);
        self.mv(&a.wo, aoutq, nh * d, out, e);
        self.dump(&format!("attn_output-{il}"), self.lay.out, e);
    }

    /// PLE n-gram embedding module on `res` (before the layer's token-mixer HC mix)
    fn ple(&mut self, m: &Q4Model, il: usize, toks: &[i32]) {
        let (hp, Some(w)) = (&m.hp, m.layers[il].ple) else { return };
        let p = hp.ple.as_ref().unwrap();
        let (e, hc) = (hp.n_embd, hp.hc);
        let he = hc * e;
        let nin = p.n_heads * p.head_dim;
        let mut emb = vec![0f32; toks.len() * nin];
        m.ple_embed(&self.history, toks, &mut emb);
        self.sync();
        self.write(self.lay.ple_emb, &emb);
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
        self.op("ple_conv", [norm, w.conv, 0, self.ple_state], n, [0.0; 2], [he.div_ceil(256) as u32, 1, 1]);
        self.dump(&format!("ple_conv_out-{il}"), self.lay.ple_norm, he);
        self.op("add2", [gated, norm, res, 0], [he as u32, 0, 0, 0], [0.0; 2], [he.div_ceil(256) as u32, nt, 1]);
    }

    /// Run `toks` at positions [pos0, pos0 + n); returns the last token's logits.
    pub fn forward(&mut self, m: &Q4Model, toks: &[i32], pos0: usize) -> Vec<f32> {
        let hp = &m.hp;
        let (e, hc) = (hp.n_embd, hp.hc);
        let mut logits = Vec::new();
        for (c, chunk) in toks.chunks(self.max_t).enumerate() {
            self.ntok = chunk.len();
            let p0 = pos0 + c * self.max_t;
            if p0 == 0 {
                self.reset();
            }
            // embeddings -> hc identical streams
            let mut emb = vec![0f32; self.ntok * e];
            for (t, &id) in chunk.iter().enumerate() {
                m.embed(id, &mut emb[t * e..(t + 1) * e]);
            }
            self.sync();
            self.write(self.lay.out, &emb);
            let g = [e.div_ceil(256) as u32, hc as u32, self.ntok as u32];
            let (out, res) = (self.at(self.lay.out), self.at(self.lay.res));
            self.op("bcast", [out, 0, res, 0], [e as u32, hc as u32, 0, 0], [0.0; 2], g);
            self.dump("hc_init", self.lay.res, hc * e);
            for il in 0..hp.n_layer {
                let l = m.layers[il];
                self.ple(m, il, chunk);
                self.hc_mix(m, &l.attn_mix, il as i32);
                if l.gdn.is_some() {
                    self.gdn(m, il);
                } else {
                    self.qsa(m, il, p0);
                }
                self.hc_combine(m, il as i32);
                self.hc_mix(m, &l.ffn_mix, il as i32);
                self.ffn(m, il);
                self.hc_combine(m, il as i32);
            }
            // head mixer on the last token only (llama.cpp keeps the output row) -> LM head
            self.hc_mix(m, &m.head_mix, -1);
            self.dump("result_norm", self.lay.mix, e);
            let last = self.ntok - 1;
            let (mixq, lg) = (self.at(self.lay.mixq + last * blob(e)), self.at(self.lay.logits));
            let n = self.ntok;
            self.ntok = 1;
            self.mv(&m.output, mixq, e, lg, hp.n_vocab);
            self.dump("result_output", self.lay.logits, hp.n_vocab);
            self.ntok = n;
            self.sync();
            logits = self.read(self.lay.logits, hp.n_vocab);
            if let Some(p) = hp.ple.as_ref() {
                self.history.extend_from_slice(chunk);
                let keep = self.history.len().saturating_sub(p.ngram - 1);
                self.history.drain(..keep);
            }
        }
        logits
    }
}

impl Drop for Q4Engine {
    fn drop(&mut self) {
        self.vk.end(self.cb);
        self.vk.free_cmd(self.cb);
    }
}
