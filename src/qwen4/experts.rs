//! Routed-expert slot cache for `qwen4exp`: experts stay on the SSD and are read into GPU-visible slots on demand
//! (io_uring + O_DIRECT through `model::UringReader`), LRU eviction. A per-call slot table (expert -> slot base)
//! feeds the `SLOT` path of `moe_gu_*` / `moe_down_*`.
use std::collections::BTreeSet;
use std::ffi::CString;
use std::sync::Arc;
use std::sync::atomic::{AtomicI32, Ordering};

use crate::die;
use crate::gguf::{GgufTensor, row_bytes};
use crate::model::{CHUNK_BYTES, GpuMat, IoJob, UringReader, is_raw_copy_type};
use crate::qwen4::model::Q4Model;
use crate::util::now_s;
use crate::vk::{VkBuffer, VkContext};

#[derive(Clone, Copy, Debug, Default)]
pub struct ExpertStats {
    pub hits: u64,
    pub misses: u64,
    pub bytes_io: u64,
    pub stream_s: f64,
    pub prefetch_issued: u64,
    /// demanded experts that a prefetch had already placed
    pub prefetch_hits: u64,
    /// cache segments released under memory pressure
    pub released: u64,
    /// lossy stand-in substitutions (--stream-standin)
    pub standins: u64,
    /// lossy skipped routing entries (--route-tail-skip / --moe-spec-budget)
    pub skipped: u64,
    /// streamed MoE layer invocations (for mean unique experts/layer)
    pub layers: u64,
}

/// Cache segment size: the pool is several buffers so cold segments can be released under memory pressure.
const SEG_BYTES: usize = 1 << 30;
/// Release a segment when MemAvailable drops below this.
const MEM_FLOOR: usize = 1536 << 20;

struct ShardReader {
    file: usize,
    fd: i32,
    reader: Option<Box<UringReader>>,
}

pub struct ExpertCache {
    readers: Vec<ShardReader>,
    segs: Vec<(VkBuffer, usize)>,
    /// slot base (GPU address, host pointer); a slot holds [gate|up planes][down planes]
    slots: Vec<(u64, *mut u8)>,
    pending: Box<[AtomicI32]>,
    /// (layer, expert) held by each slot, -1 when empty
    owner: Vec<(i32, i32)>,
    last_use: Vec<u64>,
    /// idle (non-pending) slots ordered by (occupied, last_use, slot_idx)
    lru: BTreeSet<(u8, u64, usize)>,
    /// whether slot is currently indexed in `lru` (false while pending)
    in_lru: Vec<bool>,
    /// slots removed from `lru` while their async read completes
    pending_slots: Vec<usize>,
    /// filled by a prefetch and not demanded yet
    prefetched: Vec<bool>,
    /// slot's GPU address is published in `table` (pending == 0)
    published: Vec<bool>,
    /// prefetched slots not yet published to `table`
    unpublished: Vec<usize>,
    /// per layer: expert -> slot, -1 if not cached
    slot_of: Vec<Vec<i32>>,
    /// gate|up plane bytes of a slot (down planes follow)
    gu_bytes: usize,
    slot_bytes: usize,
    tick: u64,
    /// host-visible per-layer table: [layer][gate|up bases (n_expert u64)][down bases (n_expert u64)]
    /// 0 means uncached or still loading; non-zero is a ready slot GPU address.
    table: VkBuffer,
    n_expert: usize,
    vk: Arc<VkContext>,
    mem_cap_bytes: Option<usize>,
    /// online transition table: [il][e] -> top-8 (next_expert, count) in layer il + 1
    trans: Vec<Vec<[(u16, u16); 8]>>,
    pub stats: ExpertStats,
}

// SAFETY: slot host pointers reference GPU buffers owned by this cache; one inference thread drives it.
unsafe impl Send for ExpertCache {}

/// Planes of a streamed matrix of `m` rows, per row of the block grid (q, s, h bytes per row).
fn row_planes(g: &GpuMat) -> (usize, usize, usize) {
    let m = g.m as usize;
    (g.es_q as usize / m, g.es_s as usize / m, g.es_h as usize / m)
}

fn expert_bytes(t: &GgufTensor) -> usize {
    t.ne[1] as usize * row_bytes(t.ty, t.ne[0])
}

impl ExpertCache {
    /// Cache of `mib` MiB (at least one full layer of experts) over the model's streamed experts.
    pub fn new(m: &Q4Model, vk: &Arc<VkContext>, mib: usize, direct_io: bool, mem_cap_bytes: Option<usize>) -> Self {
        let hp = &m.hp;
        let streamed = &m.layers[..m.expert_src.len()];
        let gu_bytes = streamed.iter().map(|l| (l.exp_gu.es_q + l.exp_gu.es_s + l.exp_gu.es_h) as usize).max().unwrap();
        let dn_bytes = streamed.iter().map(|l| (l.exp_down.es_q + l.exp_down.es_s + l.exp_down.es_h) as usize).max().unwrap();
        let slot_bytes = gu_bytes + dn_bytes;
        let n_slots = ((mib << 20) / slot_bytes).clamp(hp.n_expert, hp.n_expert * hp.n_layer);
        let per_seg = (SEG_BYTES / slot_bytes).max(1).min(CHUNK_BYTES / slot_bytes);
        let mut segs = Vec::new();
        let mut slots = Vec::with_capacity(n_slots);
        while slots.len() < n_slots {
            let take = (n_slots - slots.len()).min(per_seg);
            let b = vk.alloc(take * slot_bytes, "qwen4 expert cache", false);
            let first = slots.len();
            for s in 0..take {
                // SAFETY: in-bounds offset of a fresh host-mapped buffer
                slots.push((b.addr + (s * slot_bytes) as u64, unsafe { b.host.add(s * slot_bytes) }));
            }
            segs.push((b, first));
        }
        let mut shard_files: Vec<usize> = Vec::new();
        for s in &m.expert_src {
            for fi in [s.gate.0, s.up.0, s.down.0] {
                if !shard_files.contains(&fi) {
                    shard_files.push(fi);
                }
            }
        }
        let max_src = m.expert_src.iter().flat_map(|s| [&s.gate.1, &s.up.1, &s.down.1]).map(expert_bytes).max().unwrap();
        let readers: Vec<ShardReader> = shard_files
            .into_iter()
            .map(|fi| {
                let path = &m.files[fi].path;
                let cpath = CString::new(path.as_str()).unwrap_or_else(|_| die!("bad path {path}"));
                let flags = libc::O_RDONLY | if direct_io { libc::O_DIRECT } else { 0 };
                // SAFETY: plain open of a NUL-terminated path
                let mut fd = unsafe { libc::open(cpath.as_ptr(), flags) };
                let mut direct = direct_io && fd >= 0;
                if fd < 0 && direct_io {
                    // SAFETY: as above, without O_DIRECT
                    fd = unsafe { libc::open(cpath.as_ptr(), libc::O_RDONLY) };
                    direct = false;
                }
                if fd < 0 {
                    die!("qwen4exp: cannot open {path} for expert streaming");
                }
                ShardReader { file: fi, fd, reader: Some(UringReader::new(fd, direct, max_src)) }
            })
            .collect();
        let table = vk.alloc(hp.n_layer * 2 * hp.n_expert * 8, "qwen4 expert table", false);
        // SAFETY: fresh host-visible buffer; 0 marks uncached experts
        unsafe { std::ptr::write_bytes(table.host, 0, table.size) };
        Self {
            readers,
            segs,
            pending: (0..n_slots).map(|_| AtomicI32::new(0)).collect(),
            owner: vec![(-1, -1); n_slots],
            last_use: vec![0; n_slots],
            lru: (0..n_slots).map(|s| (0u8, 0u64, s)).collect(),
            in_lru: vec![true; n_slots],
            pending_slots: Vec::new(),
            prefetched: vec![false; n_slots],
            published: vec![false; n_slots],
            unpublished: Vec::new(),
            slots,
            slot_of: vec![vec![-1; hp.n_expert]; hp.n_layer],
            gu_bytes,
            slot_bytes,
            tick: 0,
            table,
            n_expert: hp.n_expert,
            vk: Arc::clone(vk),
            mem_cap_bytes,
            trans: vec![vec![[(u16::MAX, 0); 8]; hp.n_expert]; hp.n_layer.saturating_sub(1)],
            stats: ExpertStats::default(),
        }
    }

    pub fn n_slots(&self) -> usize {
        self.slots.len()
    }

    pub fn slot_bytes(&self) -> usize {
        self.slot_bytes
    }

    #[inline]
    pub fn is_cached(&self, il: usize, e: usize) -> bool {
        self.slot_of[il][e] >= 0
    }

    #[inline]
    pub fn is_ready(&self, il: usize, e: usize) -> bool {
        let s = self.slot_of[il][e];
        s >= 0 && self.pending[s as usize].load(Ordering::Acquire) == 0
    }
    /// GPU address of layer `il`'s slot table: [gate|up bases (n_expert u64)][down bases (n_expert u64)]
    pub fn table_gu(&self, il: usize) -> u64 {
        self.table.addr + (il * 2 * self.n_expert * 8) as u64
    }

    pub fn table_dn(&self, il: usize) -> u64 {
        self.table.addr + ((il * 2 + 1) * self.n_expert * 8) as u64
    }

    #[inline]
    fn set_table(&mut self, il: usize, e: usize, base: u64) {
        // SAFETY: host-mapped table of n_layer * 2 * n_expert u64; il < n_layer, e < n_expert
        unsafe {
            let t = (self.table.host as *mut u64).add(il * 2 * self.n_expert);
            *t.add(e) = base;
            *t.add(self.n_expert + e) = if base != 0 { base + self.gu_bytes as u64 } else { 0 };
        }
    }
    /// The three read jobs (gate rows, up rows, down) of expert `e` of layer `il` into slot `s`.
    fn shard_idx(&self, file: usize) -> usize {
        self.readers.iter().position(|r| r.file == file).unwrap()
    }

    /// The three read jobs (gate rows, up rows, down) of expert `e` of layer `il` into slot `s`, routed per shard.
    fn jobs(&self, m: &Q4Model, il: usize, e: usize, s: usize, out: &mut [Vec<IoJob>]) -> u64 {
        let src = &m.expert_src[il];
        let (gu, dn) = (&m.layers[il].exp_gu, &m.layers[il].exp_down);
        let host = self.slots[s].1;
        let cnt = &self.pending[s] as *const AtomicI32;
        let mut bytes = 0u64;
        let mut push_job = |fi: usize, t: &GgufTensor, g: &GpuMat, base: *mut u8, row0: usize| {
            let (rq, rs, rh) = row_planes(g);
            let eb = expert_bytes(t);
            bytes += eb as u64;
            // SAFETY (pointer math only): row0 rows into planes that lie inside this slot
            out[self.shard_idx(fi)].push(IoJob {
                file_off: (t.file_offset + e * eb) as u64,
                nbytes: eb,
                ty: t.ty,
                ne0: t.ne[0],
                rows: t.ne[1],
                blk_row: g.blk_row,
                dst_q: base.wrapping_add(row0 * rq),
                dst_s: base.wrapping_add(g.es_q as usize + row0 * rs),
                dst_h: base.wrapping_add((g.es_q + g.es_s) as usize + row0 * rh),
                raw_copy: is_raw_copy_type(t.ty, false),
                pending_counter: cnt,
            });
        };
        push_job(src.gate.0, &src.gate.1, gu, host, 0);
        push_job(src.up.0, &src.up.1, gu, host, src.gate.1.ne[1] as usize);
        push_job(src.down.0, &src.down.1, dn, host.wrapping_add(self.gu_bytes), 0);
        bytes
    }

    #[inline]
    fn lru_key(&self, s: usize) -> (u8, u64, usize) {
        (u8::from(self.owner[s].0 >= 0), self.last_use[s], s)
    }

    #[inline]
    fn touch_slot(&mut self, s: usize, tick: u64) {
        if self.in_lru[s] {
            self.lru.remove(&self.lru_key(s));
            self.last_use[s] = tick;
            self.lru.insert(self.lru_key(s));
        } else {
            self.last_use[s] = tick;
        }
    }

    fn reclaim_completed(&mut self) {
        let mut i = 0;
        while i < self.pending_slots.len() {
            let s = self.pending_slots[i];
            if s >= self.slots.len() || self.in_lru[s] {
                self.pending_slots.swap_remove(i);
                continue;
            }
            if self.pending[s].load(Ordering::Acquire) == 0 {
                let key = self.lru_key(s);
                self.lru.insert(key);
                self.in_lru[s] = true;
                self.pending_slots.swap_remove(i);
            } else {
                i += 1;
            }
        }
    }

    /// Least recently used slot not touched at `tick` and not being filled (empty slots first).
    fn victim(&mut self, tick: u64) -> Option<usize> {
        self.reclaim_completed();
        self.lru.first().copied().filter(|&(_, lu, _)| lu < tick).map(|(_, _, s)| s)
    }

    /// Give slot `s` to expert `e` of layer `il` and queue its reads.
    fn assign(&mut self, m: &Q4Model, il: usize, e: usize, s: usize, last_use: u64, jobs: &mut [Vec<IoJob>]) {
        if self.in_lru[s] {
            self.lru.remove(&self.lru_key(s));
            self.in_lru[s] = false;
        }
        let (ol, oe) = self.owner[s];
        if ol >= 0 {
            self.slot_of[ol as usize][oe as usize] = -1;
            self.set_table(ol as usize, oe as usize, 0);
        }
        self.published[s] = false;
        self.owner[s] = (il as i32, e as i32);
        self.last_use[s] = last_use;
        self.slot_of[il][e] = s as i32;
        self.pending[s].store(3, Ordering::Relaxed);
        self.pending_slots.push(s);
        self.stats.bytes_io += self.jobs(m, il, e, s, jobs);
    }

    /// Poll io_uring completions and publish any finished prefetches into the GPU slot table.
    pub fn publish_ready(&mut self) {
        for sr in &mut self.readers {
            if let Some(r) = sr.reader.as_mut()
                && r.use_uring
            {
                r.poll();
            }
        }
        self.reclaim_completed();
        let mut i = 0;
        while i < self.unpublished.len() {
            let s = self.unpublished[i];
            if s >= self.slots.len() || self.published[s] {
                self.unpublished.swap_remove(i);
                continue;
            }
            if self.pending[s].load(Ordering::Acquire) == 0 {
                let (ol, oe) = self.owner[s];
                if ol >= 0 {
                    let base = self.slots[s].0;
                    self.set_table(ol as usize, oe as usize, base);
                    self.published[s] = true;
                }
                self.unpublished.swap_remove(i);
            } else {
                i += 1;
            }
        }
    }

    /// Record LRU/stats for an optimistic layer whose routed experts all hit in the GPU slot table.
    pub fn touch_hits(&mut self, il: usize, ids: &[u32]) {
        self.stats.layers += 1;
        self.tick += 1;
        if self.tick.is_multiple_of(64) {
            self.trim();
        }
        let tick = self.tick;
        for &e in ids {
            let s = self.slot_of[il][e as usize];
            if s >= 0 {
                let s = s as usize;
                self.touch_slot(s, tick);
                self.stats.hits += 1;
                if std::mem::take(&mut self.prefetched[s]) {
                    self.stats.prefetch_hits += 1;
                }
            }
        }
    }

    /// Make the distinct experts `ids` of layer `il` resident and write their slot bases into the table.
    /// The GPU must not be reading the table or any slot of an earlier call (the caller syncs per layer).
    pub fn ensure(&mut self, m: &Q4Model, il: usize, ids: &[u32]) {
        let t0 = now_s();
        self.stats.layers += 1;
        self.tick += 1;
        if self.tick.is_multiple_of(64) {
            self.trim();
        }
        let tick = self.tick;
        let mut jobs: Vec<Vec<IoJob>> = vec![Vec::new(); self.readers.len()];
        let mut wait: Vec<*const AtomicI32> = Vec::new();
        // pin hits first so this call cannot evict them
        for &e in ids {
            let s = self.slot_of[il][e as usize];
            if s >= 0 {
                let s = s as usize;
                self.touch_slot(s, tick);
                self.stats.hits += 1;
                if std::mem::take(&mut self.prefetched[s]) {
                    self.stats.prefetch_hits += 1;
                }
            }
        }
        for &e in ids {
            let e = e as usize;
            let mut s = self.slot_of[il][e];
            if s < 0 {
                let v = self.victim(tick).or_else(|| {
                    // every free slot is still being filled by a prefetch: let those land
                    for sr in &mut self.readers {
                        sr.reader.as_mut().unwrap().drain_all();
                    }
                    self.victim(tick)
                });
                let v = v.unwrap_or_else(|| die!("qwen4exp: expert cache of {} slots is too small for one layer", self.slots.len()));
                self.assign(m, il, e, v, tick, &mut jobs);
                self.prefetched[v] = false;
                self.stats.misses += 1;
                s = v as i32;
            }
            if self.pending[s as usize].load(Ordering::Acquire) > 0 {
                wait.push(&self.pending[s as usize]);
            }
        }
        let (mut io, mut rep) = (0.0, 0.0);
        for (sr, sj) in self.readers.iter_mut().zip(&jobs) {
            if sj.is_empty() {
                continue;
            }
            let r = sr.reader.as_mut().unwrap();
            if r.use_uring {
                r.enqueue(sj, false);
            } else {
                r.run_batch_fallback(sj, &mut io, &mut rep);
            }
        }
        // Wait until every demanded slot's pending counter reaches zero.
        // When all three expert tensors of layer `il` live in one shard (the common case), use blocking wait_all.
        let has_pending = |w: &[*const AtomicI32]| w.iter().any(|&p| unsafe { (*p).load(Ordering::Acquire) } > 0);
        if has_pending(&wait) {
            let src = &m.expert_src[il];
            if src.gate.0 == src.up.0 && src.up.0 == src.down.0 {
                let idx = self.shard_idx(src.gate.0);
                let r = self.readers[idx].reader.as_mut().unwrap();
                if r.use_uring {
                    r.wait_for(&wait, &mut io, &mut rep);
                }
            }
            while has_pending(&wait) {
                let mut any_uring = false;
                for sr in &mut self.readers {
                    let r = sr.reader.as_mut().unwrap();
                    if r.use_uring {
                        any_uring = true;
                        r.poll();
                    }
                }
                if !any_uring {
                    break;
                }
                if has_pending(&wait) {
                    std::thread::yield_now();
                }
            }
        }
        self.reclaim_completed();
        for &e in ids {
            let e = e as usize;
            let s = self.slot_of[il][e] as usize;
            if !self.published[s] {
                let base = self.slots[s].0;
                self.set_table(il, e, base);
                self.published[s] = true;
            }
        }
        self.stats.stream_s += now_s() - t0;
    }

    /// Start reading the predicted experts `ids` of layer `il` without waiting (at most `max` of them). Slots
    /// touched by the current `ensure` are never taken, so the GPU work recorded for it stays valid.
    pub fn prefetch(&mut self, m: &Q4Model, il: usize, ids: &[u32], max: usize) {
        if !self.readers.iter().all(|sr| sr.reader.as_ref().unwrap().use_uring) {
            return;
        }
        for sr in &mut self.readers {
            sr.reader.as_mut().unwrap().poll();
        }
        let tick = self.tick;
        let mut jobs: Vec<Vec<IoJob>> = vec![Vec::new(); self.readers.len()];
        let mut issued = 0usize;
        for &e in ids {
            if issued >= max {
                break;
            }
            let e = e as usize;
            if self.slot_of[il][e] >= 0 {
                continue;
            }
            let Some(v) = self.victim(tick) else { break };
            // older than this call's pins, newer than anything evictable before it
            self.assign(m, il, e, v, tick - 1, &mut jobs);
            self.prefetched[v] = true;
            self.unpublished.push(v);
            self.stats.prefetch_issued += 1;
            issued += 1;
        }
        for (sr, sj) in self.readers.iter_mut().zip(&jobs) {
            if !sj.is_empty() {
                sr.reader.as_mut().unwrap().enqueue(sj, true);
            }
        }
    }

    /// Update online (il -> il+1) expert transition counts from observed routed sets.
    pub fn observe_transition(&mut self, il: usize, prev: &[u32], cur: &[u32]) {
        if il >= self.trans.len() {
            return;
        }
        let row = &mut self.trans[il];
        for &pe in prev {
            let slots = &mut row[pe as usize];
            for &ce in cur {
                let ce = ce as u16;
                if let Some(idx) = slots.iter().position(|x| x.0 == ce) {
                    if slots[idx].1 == u16::MAX {
                        for x in slots.iter_mut() {
                            x.1 >>= 1;
                        }
                    }
                    slots[idx].1 = slots[idx].1.saturating_add(1);
                } else if let Some(min_slot) = slots.iter_mut().min_by_key(|x| x.1) {
                    if min_slot.1 <= 1 {
                        *min_slot = (ce, 1);
                    } else {
                        min_slot.1 -= 1;
                    }
                }
            }
        }
    }

    /// Combine spec-router guesses with learned (il -> il+1) transitions and prefetch the highest-confidence misses.
    pub fn prefetch_ranked(&mut self, m: &Q4Model, il: usize, prev: &[u32], spec_guess: &[u32], max: usize) {
        if il == 0 || il > self.trans.len() {
            self.prefetch(m, il, spec_guess, max);
            return;
        }
        // Score candidates: spec_router rank + learned transition counts from `prev`
        let mut scores: Vec<(u32, u32)> = Vec::with_capacity(spec_guess.len() + 16);
        let row = &self.trans[il - 1];
        for (rank, &e) in spec_guess.iter().enumerate() {
            let mut sc = (spec_guess.len().saturating_sub(rank) as u32) * 2;
            for &pe in prev {
                if let Some(entry) = row[pe as usize].iter().find(|x| x.0 == e as u16) {
                    sc += entry.1 as u32;
                }
            }
            scores.push((e, sc));
        }
        // Also include high-confidence transition targets not in spec_guess
        for &pe in prev {
            for &(ne, cnt) in &row[pe as usize] {
                if ne == u16::MAX || cnt < 3 {
                    continue;
                }
                let e = ne as u32;
                if let Some(s) = scores.iter_mut().find(|x| x.0 == e) {
                    s.1 += cnt as u32;
                } else {
                    scores.push((e, cnt as u32));
                }
            }
        }
        scores.sort_unstable_by_key(|a| std::cmp::Reverse(a.1));
        let ranked: Vec<u32> = scores.into_iter().map(|(e, _)| e).collect();
        self.prefetch(m, il, &ranked, max);
    }

    /// Release the last pool segment while MemAvailable is under `MEM_FLOOR` or GPU+RSS exceeds `mem_cap_bytes`.
    fn trim(&mut self) {
        let avail = crate::qwen4::engine::mem_available().unwrap_or(usize::MAX);
        let used = self.vk.allocated() + crate::qwen4::engine::process_rss().unwrap_or(0);
        let over_cap = self.mem_cap_bytes.is_some_and(|cap| used > cap);
        if (avail >= MEM_FLOOR && !over_cap) || self.segs.len() < 2 {
            return;
        }
        let first = self.segs.last().unwrap().1;
        if first < self.n_expert {
            return;
        }
        // no read may still target the segment; the GPU is idle at ensure time
        for sr in &mut self.readers {
            sr.reader.as_mut().unwrap().drain_all();
        }
        self.reclaim_completed();
        for s in first..self.slots.len() {
            if self.in_lru[s] {
                self.lru.remove(&self.lru_key(s));
            }
            let (ol, oe) = self.owner[s];
            if ol >= 0 {
                self.slot_of[ol as usize][oe as usize] = -1;
                self.set_table(ol as usize, oe as usize, 0);
            }
        }
        self.slots.truncate(first);
        self.owner.truncate(first);
        self.last_use.truncate(first);
        self.in_lru.truncate(first);
        self.pending_slots.retain(|&s| s < first);
        self.prefetched.truncate(first);
        self.published.truncate(first);
        self.unpublished.retain(|&s| s < first);
        self.segs.pop();
        self.stats.released += 1;
        if over_cap {
            eprintln!(
                "\nqwen4exp: GPU+RSS {} MiB > --mem {} MiB: released an expert cache segment ({} slots left)",
                used >> 20,
                self.mem_cap_bytes.unwrap() >> 20,
                self.slots.len()
            );
        } else {
            eprintln!(
                "\nqwen4exp: MemAvailable {} MiB < {} MiB: released an expert cache segment ({} slots left)",
                avail >> 20,
                MEM_FLOOR >> 20,
                self.slots.len()
            );
        }
    }
}

impl Drop for ExpertCache {
    fn drop(&mut self) {
        // each reader drains in-flight reads before its fd closes
        for sr in &mut self.readers {
            sr.reader = None;
            // SAFETY: fd opened by `new`, closed once
            unsafe { libc::close(sr.fd) };
        }
    }
}
