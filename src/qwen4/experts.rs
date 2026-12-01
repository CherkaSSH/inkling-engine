//! Routed-expert slot cache for `qwen4exp`: experts stay on the SSD and are read into GPU-visible slots on demand
//! (io_uring + O_DIRECT through `model::UringReader`), LRU eviction. A per-call slot table (expert -> slot base)
//! feeds the `SLOT` path of `moe_gu_*` / `moe_down_*`.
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
}

/// Cache segment size: the pool is several buffers so cold segments can be released under memory pressure.
const SEG_BYTES: usize = 1 << 30;
/// Release a segment when MemAvailable drops below this.
const MEM_FLOOR: usize = 1536 << 20;

pub struct ExpertCache {
    reader: Option<Box<UringReader>>,
    fd: i32,
    /// pool segments with their first slot index (slots of later segments follow)
    segs: Vec<(VkBuffer, usize)>,
    /// slot base (GPU address, host pointer); a slot holds [gate|up planes][down planes]
    slots: Vec<(u64, *mut u8)>,
    pending: Box<[AtomicI32]>,
    /// (layer, expert) held by each slot, -1 when empty
    owner: Vec<(i32, i32)>,
    last_use: Vec<u64>,
    /// filled by a prefetch and not demanded yet
    prefetched: Vec<bool>,
    /// per layer: expert -> slot, -1 if not cached
    slot_of: Vec<Vec<i32>>,
    /// gate|up plane bytes of a slot (down planes follow)
    gu_bytes: usize,
    slot_bytes: usize,
    tick: u64,
    /// host-visible [gate|up bases][down bases], n_expert u64 each
    table: VkBuffer,
    n_expert: usize,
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
    pub fn new(m: &Q4Model, vk: &Arc<VkContext>, mib: usize, direct_io: bool) -> Self {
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
        let src = &m.expert_src[0];
        let path = &m.files[src.file].path;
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
        let max_src = m.expert_src.iter().flat_map(|s| [&s.gate, &s.up, &s.down]).map(expert_bytes).max().unwrap();
        let reader = UringReader::new(fd, direct, max_src);
        let table = vk.alloc(2 * hp.n_expert * 8, "qwen4 expert table", false);
        Self {
            reader: Some(reader),
            fd,
            segs,
            pending: (0..n_slots).map(|_| AtomicI32::new(0)).collect(),
            owner: vec![(-1, -1); n_slots],
            last_use: vec![0; n_slots],
            prefetched: vec![false; n_slots],
            slots,
            slot_of: vec![vec![-1; hp.n_expert]; hp.n_layer],
            gu_bytes,
            slot_bytes,
            tick: 0,
            table,
            n_expert: hp.n_expert,
            stats: ExpertStats::default(),
        }
    }

    pub fn n_slots(&self) -> usize {
        self.slots.len()
    }

    pub fn slot_bytes(&self) -> usize {
        self.slot_bytes
    }

    /// GPU address of the slot table: [gate|up bases (n_expert u64)][down bases (n_expert u64)]
    pub fn table_gu(&self) -> u64 {
        self.table.addr
    }

    pub fn table_dn(&self) -> u64 {
        self.table.addr + self.n_expert as u64 * 8
    }

    /// The three read jobs (gate rows, up rows, down) of expert `e` of layer `il` into slot `s`.
    fn jobs(&self, m: &Q4Model, il: usize, e: usize, s: usize, out: &mut Vec<IoJob>) {
        let src = &m.expert_src[il];
        let (gu, dn) = (&m.layers[il].exp_gu, &m.layers[il].exp_down);
        let host = self.slots[s].1;
        let cnt = &self.pending[s] as *const AtomicI32;
        let job = |t: &GgufTensor, g: &GpuMat, base: *mut u8, row0: usize| {
            let (rq, rs, rh) = row_planes(g);
            let eb = expert_bytes(t);
            // SAFETY (pointer math only): row0 rows into planes that lie inside this slot
            IoJob {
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
            }
        };
        out.push(job(&src.gate, gu, host, 0));
        out.push(job(&src.up, gu, host, src.gate.ne[1] as usize));
        out.push(job(&src.down, dn, host.wrapping_add(self.gu_bytes), 0));
    }

    /// Least recently used slot not touched at `tick` and not being filled (empty slots first).
    fn victim(&self, tick: u64) -> Option<usize> {
        (0..self.slots.len())
            .filter(|&i| self.last_use[i] < tick && self.pending[i].load(Ordering::Acquire) == 0)
            .min_by_key(|&i| (self.owner[i].0 >= 0, self.last_use[i]))
    }

    /// Give slot `s` to expert `e` of layer `il` and queue its reads.
    fn assign(&mut self, m: &Q4Model, il: usize, e: usize, s: usize, last_use: u64, jobs: &mut Vec<IoJob>) {
        let (ol, oe) = self.owner[s];
        if ol >= 0 {
            self.slot_of[ol as usize][oe as usize] = -1;
        }
        self.owner[s] = (il as i32, e as i32);
        self.last_use[s] = last_use;
        self.slot_of[il][e] = s as i32;
        self.pending[s].store(3, Ordering::Relaxed);
        self.jobs(m, il, e, s, jobs);
        self.stats.bytes_io += jobs[jobs.len() - 3..].iter().map(|j| j.nbytes as u64).sum::<u64>();
    }

    /// Make the distinct experts `ids` of layer `il` resident and write their slot bases into the table.
    /// The GPU must not be reading the table or any slot of an earlier call (the caller syncs per layer).
    pub fn ensure(&mut self, m: &Q4Model, il: usize, ids: &[u32]) {
        let t0 = now_s();
        self.tick += 1;
        if self.tick.is_multiple_of(64) {
            self.trim();
        }
        let tick = self.tick;
        let mut jobs = Vec::new();
        let mut wait: Vec<*const AtomicI32> = Vec::new();
        // pin hits first so this call cannot evict them
        for &e in ids {
            let s = self.slot_of[il][e as usize];
            if s >= 0 {
                let s = s as usize;
                self.last_use[s] = tick;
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
                    self.reader.as_mut().unwrap().drain_all();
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
            let base = self.slots[s as usize].0;
            // SAFETY: host-mapped table of 2 * n_expert u64; e < n_expert
            unsafe {
                let t = self.table.host as *mut u64;
                *t.add(e) = base;
                *t.add(self.n_expert + e) = base + self.gu_bytes as u64;
            }
        }
        let r = self.reader.as_mut().unwrap();
        let (mut io, mut rep) = (0.0, 0.0);
        if r.use_uring {
            r.enqueue(&jobs, false);
            r.wait_for(&wait, &mut io, &mut rep);
        } else {
            r.run_batch_fallback(&jobs, &mut io, &mut rep);
        }
        self.stats.stream_s += now_s() - t0;
    }

    /// Start reading the predicted experts `ids` of layer `il` without waiting (at most `max` of them). Slots
    /// touched by the current `ensure` are never taken, so the GPU work recorded for it stays valid.
    pub fn prefetch(&mut self, m: &Q4Model, il: usize, ids: &[u32], max: usize) {
        let r = self.reader.as_mut().unwrap();
        if !r.use_uring {
            return;
        }
        r.poll();
        let tick = self.tick;
        let mut jobs = Vec::new();
        for &e in ids.iter().take(max) {
            let e = e as usize;
            if self.slot_of[il][e] >= 0 {
                continue;
            }
            let Some(v) = self.victim(tick) else { break };
            // older than this call's pins, newer than anything evictable before it
            self.assign(m, il, e, v, tick - 1, &mut jobs);
            self.prefetched[v] = true;
            self.stats.prefetch_issued += 1;
        }
        self.reader.as_mut().unwrap().enqueue(&jobs, true);
    }

    /// Release the last pool segment while MemAvailable is under `MEM_FLOOR` (keeping one layer's worth).
    fn trim(&mut self) {
        let avail = crate::qwen4::engine::mem_available().unwrap_or(usize::MAX);
        if avail >= MEM_FLOOR || self.segs.len() < 2 {
            return;
        }
        let first = self.segs.last().unwrap().1;
        if first < self.n_expert {
            return;
        }
        // no read may still target the segment; the GPU is idle at ensure time
        self.reader.as_mut().unwrap().drain_all();
        for s in first..self.slots.len() {
            let (ol, oe) = self.owner[s];
            if ol >= 0 {
                self.slot_of[ol as usize][oe as usize] = -1;
            }
        }
        self.slots.truncate(first);
        self.owner.truncate(first);
        self.last_use.truncate(first);
        self.prefetched.truncate(first);
        self.segs.pop();
        self.stats.released += 1;
        eprintln!(
            "\nqwen4exp: MemAvailable {} MiB < {} MiB: released an expert cache segment ({} slots left)",
            avail >> 20,
            MEM_FLOOR >> 20,
            self.slots.len()
        );
    }
}

impl Drop for ExpertCache {
    fn drop(&mut self) {
        // the reader drains in-flight reads before the fd closes
        self.reader = None;
        // SAFETY: fd opened by `new`, closed once
        unsafe { libc::close(self.fd) };
    }
}
