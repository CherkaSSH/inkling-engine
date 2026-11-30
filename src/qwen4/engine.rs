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
use crate::engine::{MV_WG, lpr_for, mvq_name};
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

/// llama.cpp reference tensors (tools/ref_dump.cpp output): name -> (ne, data)
pub struct RefDump {
    dir: PathBuf,
    shapes: HashMap<String, [usize; 4]>,
}

impl RefDump {
    pub fn open(dir: &str) -> Self {
        let dir = PathBuf::from(dir);
        let idx = std::fs::read_to_string(dir.join("index.txt")).unwrap_or_else(|e| die!("--ref {}: {e}", dir.display()));
        let mut shapes = HashMap::new();
        for line in idx.lines() {
            let f: Vec<&str> = line.rsplitn(5, ' ').collect();
            if f.len() == 5 {
                let ne = [f[3], f[2], f[1], f[0]].map(|v| v.parse().unwrap_or(1));
                shapes.insert(f[4].to_string(), ne);
            }
        }
        Self { dir, shapes }
    }

    pub fn get(&self, name: &str) -> Option<Vec<f32>> {
        self.shapes.get(name)?;
        let b = std::fs::read(self.dir.join(format!("{name}.f32"))).ok()?;
        Some(b.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect())
    }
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
    logits: usize,
    total: usize,
}

impl Layout {
    fn new(m: &Q4Model, t: usize) -> Self {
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
            logits: take(hp.n_vocab * 4),
            total: 0,
        };
        l.total = off;
        l
    }
}

pub struct Q4Engine {
    vk: Arc<VkContext>,
    pipes: HashMap<String, Arc<VkPipeline>>,
    cb: vk::CommandBuffer,
    pub max_t: usize,
    act: VkBuffer,
    lay: Layout,
    ntok: usize,
    dump: Option<PathBuf>,
    dump_seen: HashMap<String, usize>,
    pub refs: Option<RefDump>,
}

impl Q4Engine {
    pub fn new(m: &Q4Model, vk: Arc<VkContext>, max_t: usize) -> Self {
        let lay = Layout::new(m, max_t);
        let act = vk.alloc(lay.total, "qwen4 act", true);
        let cb = vk.begin(true);
        Self {
            vk,
            pipes: HashMap::new(),
            cb,
            max_t,
            act,
            lay,
            ntok: 0,
            dump: None,
            dump_seen: HashMap::new(),
            refs: None,
        }
    }

    pub fn set_dump(&mut self, dir: &str) {
        std::fs::create_dir_all(dir).unwrap_or_else(|e| die!("--dump {dir}: {e}"));
        let _ = std::fs::remove_file(Path::new(dir).join("index.txt"));
        self.dump = Some(PathBuf::from(dir));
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
        self.dispatch(&format!("q4x_{op}"), 0, 32, &p, g);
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

    /// Feed a block output from the reference dump (stages not implemented yet). The reference holds all tokens
    /// of one ubatch; at the last layer llama.cpp keeps only the output row, so take the last `ntok` rows.
    fn feed_ref(&mut self, name: &str, e: usize, pos0: usize) {
        let Some(r) = self.refs.as_ref() else { die!("{name}: stage not implemented; pass --ref DIR") };
        let Some(v) = r.get(name) else { die!("{name}: missing from the reference dump") };
        let rows = v.len() / e;
        let (a, n) = if rows >= pos0 + self.ntok { (pos0, self.ntok) } else { (rows - self.ntok.min(rows), self.ntok.min(rows)) };
        let slice = v[a * e..(a + n) * e].to_vec();
        self.sync();
        self.write(self.lay.out + (self.ntok - n) * e * 4, &slice);
    }

    /// Run `toks` at positions [pos0, pos0 + n); returns the last token's logits.
    pub fn forward(&mut self, m: &Q4Model, toks: &[i32], pos0: usize) -> Vec<f32> {
        let hp = &m.hp;
        let (e, hc) = (hp.n_embd, hp.hc);
        let mut logits = Vec::new();
        for (c, chunk) in toks.chunks(self.max_t).enumerate() {
            self.ntok = chunk.len();
            let p0 = pos0 + c * self.max_t;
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
                self.hc_mix(m, &l.attn_mix, il as i32);
                let name = if l.gdn.is_some() { format!("linear_attn_out-{il}") } else { format!("attn_output-{il}") };
                self.feed_ref(&name, e, p0);
                self.hc_combine(m, il as i32);
                self.hc_mix(m, &l.ffn_mix, il as i32);
                self.feed_ref(&format!("ffn_out-{il}"), e, p0);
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
