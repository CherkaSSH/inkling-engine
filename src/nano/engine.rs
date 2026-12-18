use super::{
    Graph,
    attention::{Attention, Cache},
    experts::{Experts, Routing},
    gdp::{Gdp, REPLAY_BYTES, STATE_BYTES},
    model::{Ffn, Mixer, Model, Options},
    storage,
};
use crate::die;
use crate::gguf::GgufFile;
use crate::qwen4::engine::{mem_available, mtp_select};
use crate::shortlist::{DraftHead, GATHER_SHADER};
use crate::vk::{VkBuffer, VkContext};
use std::sync::Arc;

const D: usize = 3072;
const ROW: usize = D * 4;

struct Work {
    attn: Attention,
    gdp: Gdp,
    experts: Experts,
    kv: Vec<Cache>,
    streams: VkBuffer,
    x: VkBuffer,
    shortcut: VkBuffer,
    qkv: VkBuffer,
    gate: VkBuffer,
    ab: VkBuffer,
    update: VkBuffer,
    shared: VkBuffer,
    ff: VkBuffer,
    scores: VkBuffer,
    latent: VkBuffer,
    sum: VkBuffer,
}

impl Work {
    fn new(vk: &Arc<VkContext>, t: usize, ctx: usize, tq4: bool, n_kv: usize) -> Self {
        let alloc = |width| vk.alloc(t * width * 4, "Nano scratch", false);
        Self {
            attn: Attention::new(vk, ctx, t, tq4),
            gdp: Gdp::new(vk, t),
            experts: Experts::new(vk, t),
            kv: (0..n_kv).map(|_| Cache::new(vk, ctx, tq4)).collect(),
            streams: alloc(3 * D),
            x: alloc(D),
            shortcut: alloc(D),
            qkv: alloc(16896),
            gate: alloc(1536),
            ab: alloc(96),
            update: alloc(D),
            shared: alloc(D),
            ff: alloc(12288),
            scores: alloc(512),
            latent: alloc(768),
            sum: alloc(768),
        }
    }

    fn router(&self, g: &mut Graph, weight: u64, route: u64, n: usize) {
        g.op(
            "q4x_mv_f32",
            [weight, route, self.scores.addr, 0],
            [3072, 512, 3072, n as u32],
            [128, (n as u32).div_ceil(8), 1],
        );
    }

    /// Shared FFN consumes the post-attention read. The router and compressed
    /// experts consume the independent pre-attention shortcut, never that read.
    fn feed(&self, g: &mut Graph, m: &Model, ff: &Ffn, n: usize, routing: Routing) -> u64 {
        g.project(ff.up, self.x.addr, self.ff.addr, n);
        g.dispatch("nano_relu2", &[self.ff.addr], [(n as u32 * ff.up.m) / 256, 1, 1]);
        g.project(ff.down, self.ff.addr, self.shared.addr, n);
        let Some(moe) = &ff.moe else { return 0 };
        let route = if moe.pre_norm == 0 { self.x.addr } else { self.shortcut.addr };
        if routing == Routing::Deferred {
            self.router(g, moe.router, route, n);
        }
        g.project(moe.down, route, self.latent.addr, n);
        let ([up, down], slots) = m.projections[moe.experts];
        self.experts.forward(
            g,
            up,
            down,
            self.scores.addr,
            moe.bias,
            self.latent.addr,
            self.sum.addr,
            n,
            slots,
            routing,
        );
        g.rms(self.sum.addr, moe.norm, self.latent.addr, 768, n);
        g.project(moe.up, self.latent.addr, self.update.addr, n);
        self.update.addr
    }

    fn target(&self, g: &mut Graph, m: &Model, emb: u64, state: u64, replay: u64, pos: usize, n: usize) {
        let res = self.streams.addr;
        let x = self.x.addr;
        g.op("q4x_bcast", [emb, 0, res, 0], [D as u32, 3, 0, 0], [12, 3, n as u32]);
        let mut r = 0;
        let mut a = 0;
        let rows = [n as u32, 1, 1];
        let elems = [12, n as u32, 1];
        for l in &m.layers {
            g.dispatch("nano_read", &[res, l.attn.read, l.attn.norm, x], rows);
            let mut routing = Routing::Deferred;
            if let Some((_, ff)) = &l.ffn
                && let Some(moe) = &ff.moe
            {
                g.dispatch("nano_read", &[res, moe.shortcut, moe.pre_norm, self.shortcut.addr], rows);
                let slots = m.projections[moe.experts].1;
                if m.prefetch && slots != 0 {
                    self.router(g, moe.router, self.shortcut.addr, n);
                    routing = self.experts.prefetch(g, self.scores.addr, moe.bias, n, slots);
                }
            }
            match &l.mixer {
                Mixer::Gdp { w, qkv, gate, ab } => {
                    g.projections(
                        &[(qkv, self.qkv.addr), (std::slice::from_ref(gate), self.gate.addr), (ab, self.ab.addr)],
                        x,
                        n,
                    );
                    let save = if replay == 0 { 0 } else { replay + (r * REPLAY_BYTES) as u64 };
                    self.gdp.forward(
                        g,
                        w,
                        state + (r * STATE_BYTES) as u64,
                        self.qkv.addr,
                        self.gate.addr,
                        self.ab.addr,
                        self.ff.addr,
                        n,
                        save,
                    );
                    r += 1;
                }
                Mixer::Mqa(w) => {
                    self.attn.forward(g, w, &self.kv[a], x, self.ff.addr, pos, n);
                    a += 1;
                }
            }
            g.project(l.out, self.ff.addr, self.update.addr, n);
            g.dispatch("nano_write", &[res, l.attn.mix, l.attn.write, self.update.addr, 0], elems);
            if let Some((mix, ff)) = &l.ffn {
                g.dispatch("nano_read", &[res, mix.read, mix.norm, x], rows);
                let other = self.feed(g, m, ff, n, routing);
                g.dispatch("nano_write", &[res, mix.mix, mix.write, self.shared.addr, other], elems);
            }
        }
    }

    // MTP pairs target h[t-1] with embedding[t]. No position encoding: store
    // pair t in cell t-1; the first real pair starts at token 1, not BOS.
    fn mtp(&self, g: &mut Graph, m: &Model, emb: u64, prev: u64, pos: usize, n: usize, out: Option<u64>) {
        let w = m.draft.as_ref().unwrap();
        let cache = self.kv.last().unwrap();
        let x = self.x.addr;
        let residual = self.streams.addr;
        g.rms(emb, w.enorm, x, 3072, n);
        g.rms(prev, w.hnorm, self.shortcut.addr, 3072, n);
        g.op("q4x_cat2", [x, self.shortcut.addr, self.qkv.addr, 0], [3072, 1, 0, 0], [24, 1, n as u32]);
        g.project(w.proj, self.qkv.addr, residual, n);
        g.rms(residual, w.attn_norm, x, 3072, n);
        let Some(out) = out else {
            self.attn.store(g, &w.attn, cache, x, pos - 1, n);
            return;
        };
        self.attn.forward(g, &w.attn, cache, x, self.ff.addr, pos - 1, n);
        let moe = w.ffn.moe.as_ref().unwrap();
        if moe.pre_norm != 0 {
            g.rms(residual, moe.pre_norm, self.shortcut.addr, 3072, n);
        }
        g.project(w.out, self.ff.addr, self.update.addr, n);
        g.dispatch("nano_pair", &[residual, self.update.addr, residual], [12 * n as u32, 1, 1]);
        g.rms(residual, w.ffn_norm, x, 3072, n);
        let other = self.feed(g, m, &w.ffn, n, Routing::Deferred);
        g.op("q4x_add2", [self.shared.addr, other, residual, 0], [3072, 0, 0, 0], [12, n as u32, 1]);
        g.rms(residual, w.norm, out, 3072, n);
    }
}

pub(crate) struct Engine {
    g: Graph,
    m: Model,
    w: Work,
    emb: VkBuffer,
    logits: VkBuffer,
    state: VkBuffer,
    replay: Option<VkBuffer>,
    snapshots: Vec<VkBuffer>,
    hidden: VkBuffer,
    draft_hidden: VkBuffer,
    select: VkBuffer,
    head: DraftHead,
    vision: Option<super::vision::Vision>,
    pub(super) opt: Options,
    pub(crate) vocab: usize,
}

impl Engine {
    pub(super) fn load(file: GgufFile, vk: Arc<VkContext>, opt: Options, vocab: usize) -> Self {
        let available = mem_available().unwrap_or(vk.heap_bytes);
        let cap = opt.mem.unwrap_or(24 << 30).min(vk.heap_bytes).min(available.saturating_sub(2 << 30));
        let t = opt.batch;
        let mut m = Model::load(file, &vk, &opt, vocab);
        let vision = opt.mmproj.as_deref().map(|path| super::vision::Vision::load(path, &vk));
        let recurrent = m.layers.iter().filter(|l| matches!(l.mixer, Mixer::Gdp { .. })).count();
        let layers = m.layers.len() - recurrent + usize::from(m.draft.is_some());
        let state_bytes = recurrent * STATE_BYTES + ROW;
        let reserve = opt.slots.saturating_mul(state_bytes.next_multiple_of(4096));
        let kv_min = layers * opt.ctx * if opt.tq4 { 528 } else { 1280 };
        if reserve.saturating_add(vk.allocated() + kv_min + state_bytes) > cap {
            die!("Nano context, weights and checkpoints exceed available memory; reduce -c or --cache-slots");
        }
        let mut g = Graph::new(&vk, t);
        let w = Work::new(&vk, t, opt.ctx, opt.tq4, layers);
        let state = vk.alloc(state_bytes, "Nano GDP and last hidden", false);
        let replay = (opt.draft > 0 && (m.draft.is_some() || opt.suffix || opt.ngram) && recurrent > 0)
            .then(|| vk.alloc(recurrent * REPLAY_BYTES, "Nano verification", false));
        let emb = vk.alloc(t * ROW, "Nano embeddings", false);
        let logits = vk.alloc(8 * vocab * 4, "Nano logits", true);
        let hidden = vk.alloc((t + 1) * ROW, "Nano target hidden", false);
        let draft_hidden = vk.alloc(ROW, "Nano nextn hidden", false);
        let select = vk.alloc(257 * 16, "Nano MTP selection", true);
        let head = DraftHead::new(m.draft_output, vocab);
        let overhead = (256 << 20)
            + if vision.is_some() { 384 << 20 } else { 0 }
            + reserve
            + opt.vocab.min(vocab)
                * ((m.draft_output.es_q + m.draft_output.es_s + m.draft_output.es_h) as usize / vocab + 8);
        if vk.allocated() + overhead > cap {
            die!("Nano runtime exceeds memory budget");
        }
        g.cache = storage::place(&mut m, &vk, &opt, cap - overhead);
        for f in &m.files {
            f.drop_page_cache(None);
        }
        eprintln!(
            "Nano: {} layers, {recurrent} GDP, {} MQA, MTP {}, {:.2} GiB allocated, ctx {}, batch {}",
            m.layers.len(),
            m.layers.len() - recurrent,
            m.draft.is_some(),
            vk.allocated() as f64 / 1073741824.,
            opt.ctx,
            t
        );
        Self {
            g,
            m,
            w,
            emb,
            logits,
            state,
            replay,
            snapshots: vec![],
            hidden,
            draft_hidden,
            select,
            head,
            vision,
            opt,
            vocab,
        }
    }

    pub fn reset(&mut self) {
        self.state.as_mut_slice().fill(0);
    }

    pub fn snapshot(&mut self, slot: usize, restore: bool) {
        if slot == self.snapshots.len() {
            self.snapshots.push(self.g.vk.alloc(self.state.size, "Nano prompt checkpoint", false));
        }
        let (a, b) = if restore { (&self.snapshots[slot], &self.state) } else { (&self.state, &self.snapshots[slot]) };
        self.g.copy(a, 0, b, 0, self.state.size);
        self.g.sync();
    }

    pub fn profile(&mut self) {
        self.g.profile = self.opt.profile;
    }
    pub fn report(&self) {
        self.g.report();
    }
    pub fn has_mtp(&self) -> bool {
        self.m.draft.is_some()
    }
    pub fn set_prompt(&mut self, ids: &[i32]) {
        self.head.set(self.opt.vocab, ids);
    }
    pub fn observe(&mut self, ids: &[i32]) {
        self.head.observe(ids);
    }
    pub fn logits(&self, n: usize) -> &[f32] {
        self.logits.as_f32_slice(n * self.vocab)
    }

    /// Before advancing MTP, hidden[0] is the previous chunk's last hidden.
    /// Overwrite speculative KV with the exact target states of accepted tokens.
    fn advance(&mut self, pos: usize, n: usize) {
        if !self.has_mtp() {
            return;
        }
        let skip = usize::from(pos == 0);
        if n > skip {
            self.w.mtp(
                &mut self.g,
                &self.m,
                self.emb.addr + (skip * ROW) as u64,
                self.hidden.addr + (skip * ROW) as u64,
                pos + skip,
                n - skip,
                None,
            );
        }
        self.g.copy(&self.hidden, n * ROW, &self.state, 0, ROW);
    }

    pub fn encode_images(&mut self, images: &[super::image::Image]) -> Vec<f32> {
        let mut values = Vec::new();
        for img in images {
            let features = self.vision.as_ref().expect("missing --mmproj").encode(&mut self.g, img);
            assert_eq!(features.len(), img.tokens() * D);
            if values.is_empty() {
                values = features;
            } else {
                values.extend(features);
            }
        }
        values
    }

    pub fn forward(&mut self, ids: &[i32], pos: usize, verify: bool, head: bool, images: &mut &[f32]) {
        let n = ids.len();
        assert!(n > 0 && n <= self.opt.batch && pos + n <= self.opt.ctx && (!verify || n <= 8));
        self.m.embed(ids, self.emb.as_mut_slice());
        if !images.is_empty() {
            for (i, &id) in ids.iter().enumerate() {
                if matches!(id, 10 | 12) {
                    let (row, rest) = images.split_at(D);
                    // SAFETY: a full row of initialized f32 values, copied before submission.
                    let bytes = unsafe { std::slice::from_raw_parts(row.as_ptr().cast::<u8>(), ROW) };
                    self.emb.as_mut_slice()[i * ROW..(i + 1) * ROW].copy_from_slice(bytes);
                    *images = rest;
                }
            }
        }
        let replay = if verify { self.replay.as_ref().map_or(0, |r| r.addr) } else { 0 };
        self.w.target(&mut self.g, &self.m, self.emb.addr, self.state.addr + ROW as u64, replay, pos, n);
        if self.has_mtp() {
            self.g.copy(&self.state, 0, &self.hidden, 0, ROW);
        }
        if head || self.has_mtp() {
            let first = if verify || self.has_mtp() { 0 } else { n - 1 };
            let src = self.w.streams.addr + (first * ROW * 3) as u64;
            let dst = self.hidden.addr + ((first + 1) * ROW) as u64;
            self.g.dispatch("nano_read", &[src, self.m.read, self.m.norm, dst], [(n - first) as u32, 1, 1]);
            if head {
                let rows = if verify { n } else { 1 };
                self.g.project(self.m.output, self.hidden.addr + ((n + 1 - rows) * ROW) as u64, self.logits.addr, rows);
            }
        }
        if !verify {
            self.advance(pos, n);
        }
        self.g.sync();
    }

    pub fn commit(&mut self, pos: usize, n: usize) {
        if let Some(replay) = &self.replay {
            let mut r = 0;
            for l in &self.m.layers {
                if let Mixer::Gdp { w, .. } = &l.mixer {
                    self.w.gdp.commit(
                        &mut self.g,
                        w,
                        self.state.addr + (ROW + r * STATE_BYTES) as u64,
                        replay.addr + (r * REPLAY_BYTES) as u64,
                        n,
                    );
                    r += 1;
                }
            }
        }
        self.advance(pos, n);
        self.g.sync();
    }

    pub fn propose(&mut self, anchor: i32, pos: usize, k: usize, out: &mut Vec<i32>) {
        let mut token = anchor;
        for i in 0..k {
            self.m.embed(&[token], self.emb.as_mut_slice());
            let prev = if i == 0 { self.state.addr } else { self.draft_hidden.addr };
            self.w.mtp(&mut self.g, &self.m, self.emb.addr, prev, pos + i, 1, Some(self.draft_hidden.addr));
            let compact = self.head.prepare(&self.g.vk);
            let head = if let Some(c) = compact {
                if let Some(p) = c.gather {
                    self.g.dispatch(GATHER_SHADER, &p, [c.gather_groups, 1, 1]);
                }
                c.head
            } else {
                self.m.draft_output
            };
            self.g.project(head, self.draft_hidden.addr, self.logits.addr, 1);
            mtp_select(self.logits.addr, self.select.addr, head.m as usize, self.opt.confidence > 0., |p, groups| {
                self.g.dispatch("mtp_select", p, [groups, 1, 1])
            });
            self.g.sync();
            let values = self.select.as_u32_slice(2);
            if self.opt.confidence > 0. && 1. / f32::from_bits(values[1]) < self.opt.confidence {
                break;
            }
            token = if compact.is_some() { self.head.token(values[0]) as i32 } else { values[0] as i32 };
            out.push(token);
        }
    }
}
