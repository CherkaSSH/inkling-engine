//! Nano's experts have no gate matrix. Keep the compact GGUF IQ1_S and MXFP4 blocks
//! intact, including on SSD misses. Every published slot contains both projections.
use std::collections::BTreeSet;
use std::fs::{File, OpenOptions};
use std::os::fd::AsRawFd;
use std::os::unix::fs::OpenOptionsExt;
use std::sync::Arc;

use super::model::{Model, Options};
use crate::die;
use crate::gguf::{GgufTensor, T_IQ1_S, T_MXFP4, qtype};
use crate::model::{
    GpuMat, IoJob, UringReader, dense_alloc, has_gpu_kernel, is_raw_copy_type, mat_plane_sizes, upload_mat,
};
use crate::vk::{VkBuffer, VkContext};

const N: usize = 512;
const TABLE_BYTES: usize = N * 6 * 8;

#[derive(Clone, Copy)]
pub(super) struct Source {
    pub file: usize,
    tensor: usize,
    offset: usize,
    bytes_on_disk: usize,
    mat: GpuMat,
}

impl Source {
    pub fn new(file: usize, tensor: usize, t: &GgufTensor) -> Self {
        let (k, m) = (t.ne[0] as u32, t.ne[1] as u32);
        let raw_layout = matches!(t.ty, T_IQ1_S | T_MXFP4);
        let (blk_row, es_q, es_s, es_h) = if raw_layout {
            (k / qtype(t.ty).block_elems, (t.nbytes / N) as u64, 0, 0)
        } else {
            if !has_gpu_kernel(t.ty) {
                die!("{}: unsupported expert type {}", t.name, qtype(t.ty).name);
            }
            mat_plane_sizes(t.ty, k, m, &t.name)
        };
        let mat = GpuMat { k, m, blk_row, es_q, es_s, es_h, ty: t.ty, raw_layout, ..GpuMat::default() };
        Self { file, tensor, offset: t.file_offset, bytes_on_disk: t.nbytes / N, mat }
    }

    fn bytes(self) -> usize {
        (self.mat.es_q + self.mat.es_s + self.mat.es_h) as usize
    }
}

struct Reader {
    io: Box<UringReader>,
    _file: File,
    jobs: Vec<IoJob>,
}

struct Slot {
    segment: usize,
    offset: usize,
    owner: Option<usize>,
    tick: u64,
}

pub(super) struct Cache {
    sources: Vec<[Source; 2]>,
    readers: Vec<Option<Reader>>,
    buffers: Vec<VkBuffer>,
    table: VkBuffer,
    slots: Vec<Slot>,
    index: Vec<Option<usize>>,
    lru: BTreeSet<(u64, usize)>,
    tick: u64,
    pub misses: usize,
    pub hits: usize,
}

/// Pin whole layers first to avoid a GPU/CPU rendezvous on every router. Reserve
/// room for the worst-case union of a prompt batch in the remaining shared LRU.
pub(super) fn place(m: &mut Model, vk: &Arc<VkContext>, opt: &Options, cap: usize) -> Option<Cache> {
    let mut pairs = std::mem::take(&mut m.sources);
    if pairs.is_empty() {
        return None;
    }
    let size = |p: &[Source; 2]| p[0].bytes() + p[1].bytes();
    let max_slot = pairs.iter().map(size).max().unwrap();
    let total = pairs.iter().map(size).sum::<usize>() * N;
    let free = cap.saturating_sub(vk.allocated());
    if opt.cache == Some(0) && total > free {
        die!(
            "Nano: resident experts need {} MiB, {} MiB free; allow streaming or raise --mem",
            total >> 20,
            free >> 20
        );
    }
    let stream = opt.cache.is_some_and(|x| x > 0) || total > free;
    let cache_bytes = if stream {
        opt.cache.map_or((free / 4).max(max_slot * N), |n| n.saturating_mul(1 << 20)).min(free)
    } else {
        0
    };
    if stream && cache_bytes < max_slot * N {
        die!("Nano: reserve at least {} MiB for one layer of experts", (max_slot * N).div_ceil(1 << 20));
    }

    let mut resident = free - cache_bytes;
    // Pin largest expert layers first (e.g. Q2_K / IQ2_XXS) so the shared streamed
    // LRU slots shrink to the smaller common IQ1_S expert size instead of wasting VRAM.
    let mut pin = vec![false; pairs.len()];
    if !stream || opt.cache.is_none() {
        let mut order: Vec<usize> = (0..pairs.len()).collect();
        order.sort_by(|&a, &b| size(&pairs[b]).cmp(&size(&pairs[a])).then(a.cmp(&b)));
        for i in order {
            let cost = size(&pairs[i]) * N;
            if cost <= resident {
                resident -= cost;
                pin[i] = true;
            }
        }
    }
    let mut bytes = 0;
    let mut al = dense_alloc(vk, &mut m.weights, &mut bytes);
    al.min_chunk = 0;
    let mut streamed = Vec::new();
    let table = stream.then(|| vk.alloc(TABLE_BYTES * pairs.len(), "nano expert addresses", false));
    for (i, pair) in pairs.drain(..).enumerate() {
        let mut mats = pair.map(|s| s.mat);
        let mut addr = 0;
        if pin[i] {
            for (mat, s) in mats.iter_mut().zip(pair) {
                let f = &m.files[s.file];
                let t = &f.tensors[s.tensor];
                if mat.raw_layout {
                    let (q, dst) = al.alloc(t.nbytes);
                    // SAFETY: fresh, disjoint mapped allocation exactly covering the raw tensor.
                    unsafe { std::ptr::copy_nonoverlapping(f.tensor_data(t).as_ptr(), dst, t.nbytes) };
                    mat.q = q;
                } else {
                    *mat = upload_mat(f, &[t], false, None, &mut al);
                }
            }
        } else {
            addr = table.as_ref().unwrap().addr + (streamed.len() * TABLE_BYTES) as u64;
            streamed.push(pair);
        }
        m.projections.push((mats, addr));
        debug_assert_eq!(m.projections.len(), i + 1);
    }
    if streamed.is_empty() {
        return None;
    }
    let table = table.unwrap();
    let slot_bytes = streamed.iter().map(size).max().unwrap();
    let budget = if opt.cache.is_some() { cache_bytes } else { cache_bytes + resident };
    let count = (budget / slot_bytes).min(streamed.len() * N);
    let mut buffers = vec![];
    let mut slots = Vec::with_capacity(count);
    while slots.len() < count {
        let take = (count - slots.len()).min((1 << 30) / slot_bytes);
        slots.extend((0..take).map(|i| Slot { segment: buffers.len(), offset: i * slot_bytes, owner: None, tick: 0 }));
        buffers.push(vk.alloc(take * slot_bytes, "nano expert slots", false));
    }
    let readers = m
        .files
        .iter()
        .enumerate()
        .map(|(i, f)| {
            let max =
                streamed.iter().flatten().filter(|s| s.file == i).map(|s| f.tensors[s.tensor].nbytes / N).max()?;
            let direct = OpenOptions::new().read(true).custom_flags(libc::O_DIRECT).open(&f.path);
            let is_direct = direct.is_ok();
            let file = direct.or_else(|_| File::open(&f.path)).unwrap_or_else(|e| die!("{}: {e}", f.path));
            Some(Reader { io: UringReader::new(file.as_raw_fd(), is_direct, max), _file: file, jobs: vec![] })
        })
        .collect();
    eprintln!(
        "nano: {} resident, {} streamed MoE layers, {} slots ({} MiB)",
        m.projections.len() - streamed.len(),
        streamed.len(),
        count,
        count * slot_bytes >> 20
    );
    Some(Cache {
        index: vec![None; streamed.len() * N],
        sources: streamed,
        readers,
        buffers,
        table,
        slots,
        lru: (0..count).map(|i| (0, i)).collect(),
        tick: 0,
        misses: 0,
        hits: 0,
    })
}

impl Cache {
    /// The caller has fenced all earlier reads of the table and cache. Pin all
    /// hits before choosing victims so the current union cannot evict itself.
    pub fn begin_load(&mut self, table: u64, ids: &[u32]) -> bool {
        let before = self.misses;
        let layer = (table - self.table.addr) as usize / TABLE_BYTES;
        self.tick += 1;
        let tick = self.tick;
        let mut seen = [false; N];
        for &id in ids {
            let id = id as usize;
            if std::mem::replace(&mut seen[id], true) {
                continue;
            }
            if let Some(slot) = self.index[layer * N + id] {
                let s = &mut self.slots[slot];
                self.lru.remove(&(s.tick, slot));
                s.tick = tick;
                self.lru.insert((tick, slot));
                self.hits += 1;
            }
        }
        for (id, needed) in seen.into_iter().enumerate() {
            let key = layer * N + id;
            if !needed || self.index[key].is_some() {
                continue;
            }
            let (old, slot) = self.lru.pop_first().unwrap();
            assert!(old < tick);
            let s = &mut self.slots[slot];
            if let Some(prev) = s.owner.replace(key) {
                self.index[prev] = None;
            }
            self.index[key] = Some(slot);
            s.tick = tick;
            self.lru.insert((tick, slot));
            self.misses += 1;
            let b = &self.buffers[s.segment];
            let mut off = s.offset;
            let mut bases = [0u64; 6];
            for (j, src) in self.sources[layer].iter().enumerate() {
                let a = src.mat;
                let bytes = src.bytes_on_disk;
                let q = b.addr + off as u64;
                bases[3 * j..3 * j + 3].copy_from_slice(&[q, q + a.es_q, q + a.es_q + a.es_s]);
                // SAFETY: each miss has a distinct slot large enough for both projections;
                // the worker batch drains below before reuse or dispatch.
                let dst = unsafe { b.host.add(off) };
                self.readers[src.file].as_mut().unwrap().jobs.push(IoJob {
                    file_off: (src.offset + id * bytes) as u64,
                    nbytes: bytes,
                    ty: a.ty,
                    ne0: a.k as i64,
                    rows: a.m as i64,
                    blk_row: a.blk_row,
                    dst_q: dst,
                    dst_s: dst.wrapping_add(a.es_q as usize),
                    dst_h: dst.wrapping_add((a.es_q + a.es_s) as usize),
                    raw_copy: a.raw_layout || is_raw_copy_type(a.ty, false),
                    pending_counter: std::ptr::null(),
                });
                off += src.bytes();
            }
            self.table.as_mut_slice()[key * 48..key * 48 + 48].copy_from_slice(crate::util::as_bytes(&bases));
        }
        if before == self.misses {
            return false;
        }
        for r in self.readers.iter_mut().flatten() {
            if r.io.use_uring && !r.jobs.is_empty() {
                r.io.enqueue(&r.jobs, false);
            }
        }
        true
    }

    /// The table and its slot buffers must not be read by the GPU before this returns.
    pub fn finish_load(&mut self) {
        for r in self.readers.iter_mut().flatten() {
            if r.jobs.is_empty() {
                continue;
            }
            if r.io.use_uring {
                r.io.drain_all();
            } else {
                r.io.run_batch_fallback(&r.jobs, &mut 0.0, &mut 0.0);
            }
            r.jobs.clear();
        }
    }
}
