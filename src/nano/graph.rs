use super::storage::Cache;
use crate::die;
use crate::engine::{MvPush, ToF16Push, XmxPush, blob, lpr_for, mvq_name, tname};
use crate::iq_grids::pack_iq_grids;
use crate::model::GpuMat;
use crate::shaders::find_shader;
use crate::vk::{VkBuffer, VkContext, VkPipeline};
use ash::vk;
use std::collections::HashMap;
use std::sync::Arc;

// q4x.comp push block. Always clear the optional guard and snapshot fields.
#[repr(C)]
#[derive(Copy, Clone, Default)]
struct Op {
    addr: [u64; 4],
    shape: [u32; 4],
    eps: f32,
    pad: u32,
    extra: [u64; 5],
}

pub(crate) struct Graph {
    pub vk: Arc<VkContext>,
    cb: vk::CommandBuffer,
    bound: vk::Pipeline,
    pipes: HashMap<(u32, u32), HashMap<String, VkPipeline>>,
    names: HashMap<(u32, usize, u32, u32), Arc<str>>,
    pub grids: u64,
    _lut: VkBuffer,
    packed: VkBuffer,
    pub(super) cache: Option<Cache>,
    pub profile: bool,
    timings: HashMap<String, f64>,
    tags: Vec<String>,
}

impl Graph {
    pub fn new(vk: &Arc<VkContext>, max_t: usize) -> Self {
        Self::with_width(vk, max_t, 12288)
    }

    pub(crate) fn with_width(vk: &Arc<VkContext>, max_t: usize, width: usize) -> Self {
        let lut = pack_iq_grids();
        let mut buf = vk.alloc(lut.len(), "Nano IQ tables", false);
        buf.as_mut_slice()[..lut.len()].copy_from_slice(&lut);
        Self {
            vk: vk.clone(),
            cb: vk.begin(true),
            bound: vk::Pipeline::null(),
            pipes: HashMap::new(),
            names: HashMap::new(),
            grids: buf.addr,
            _lut: buf,
            packed: vk.alloc(max_t * width * 2, "activation staging", false),
            cache: None,
            profile: false,
            timings: HashMap::new(),
            tags: vec![],
        }
    }

    pub fn dispatch<P: Copy>(&mut self, name: &str, p: &P, grid: [u32; 3]) {
        self.launch(name, 0, 16, p, grid);
    }

    pub(crate) fn launch<P: Copy>(&mut self, name: &str, wg: u32, sg: u32, p: &P, grid: [u32; 3]) {
        self.launch_bar(name, wg, sg, p, grid, true);
    }

    pub(crate) fn launch_bar<P: Copy>(&mut self, name: &str, wg: u32, sg: u32, p: &P, grid: [u32; 3], bar: bool) {
        assert!(size_of::<P>() <= 192);
        let pipes = self.pipes.entry((wg, sg)).or_default();
        if !pipes.contains_key(name) {
            let code = find_shader(name).unwrap_or_else(|| die!("missing shader {name}"));
            let spec = if wg == 0 { &[][..] } else { std::slice::from_ref(&wg) };
            pipes.insert(name.to_owned(), self.vk.pipeline(name, code, 192, spec, sg));
        }
        if self.profile && self.tags.is_empty() {
            self.vk.timestamp(self.cb, 0, 4096);
        }
        let pipe = &pipes[name];
        self.vk.dispatch_cached(self.cb, &mut self.bound, pipe, p, grid[0], grid[1], grid[2]);
        if bar || self.profile {
            self.vk.barrier(self.cb);
        }
        if self.profile && self.tags.len() < 4095 {
            self.tags.push(name.to_string());
            self.vk.timestamp(self.cb, self.tags.len() as u32, 0);
        }
    }

    pub fn sync(&mut self) {
        self.vk.end(self.cb);
        self.vk.submit_wait(self.cb);
        self.retire();
    }

    /// The submitted mixer, shared FFN and route grouping never read expert slots.
    /// Drain the outstanding SSD reads before recording the first slot consumer.
    pub fn sync_loading(&mut self) {
        let cache = self.cache.as_mut().unwrap();
        self.vk.end(self.cb);
        self.vk.submit(self.cb);
        cache.finish_load();
        self.vk.wait();
        self.retire();
    }

    fn retire(&mut self) {
        self.vk.free_cmd(self.cb);
        self.cb = self.vk.begin(true);
        self.bound = vk::Pipeline::null();
        if !self.tags.is_empty() {
            let ts = self.vk.read_timestamps((self.tags.len() + 1) as u32);
            for (name, t) in self.tags.drain(..).zip(ts.windows(2)) {
                *self.timings.entry(name).or_default() += t[1] - t[0];
            }
        }
    }

    pub fn report(&self) {
        let mut times: Vec<_> = self.timings.iter().collect();
        times.sort_by(|a, b| b.1.total_cmp(a.1));
        for (name, ms) in times {
            eprintln!("{name:36} {ms:9.3} ms");
        }
        if let Some(c) = &self.cache {
            eprintln!("expert hits {} misses {}", c.hits, c.misses);
        }
    }

    /// Fence the router and all prior slot reads before the CPU picks victims.
    /// On a miss, finish the reads directly or overlap them via `sync_loading`.
    pub fn route_slots(&mut self, slots: u64, ids: &VkBuffer, n: usize) -> bool {
        self.sync();
        self.cache.as_mut().unwrap().begin_load(slots, ids.as_u32_slice(n * 10))
    }

    pub fn copy(&mut self, src: &VkBuffer, off: usize, dst: &VkBuffer, to: usize, bytes: usize) {
        assert!(off + bytes <= src.size && to + bytes <= dst.size);
        let region = vk::BufferCopy::default().src_offset(off as u64).dst_offset(to as u64).size(bytes as u64);
        self.vk.barrier_full(self.cb);
        // SAFETY: both ranges are live and disjoint, and the barriers order compute and transfer.
        unsafe {
            self.vk.device().cmd_copy_buffer(self.cb, src.buf, dst.buf, &[region]);
        }
        self.vk.barrier_full(self.cb);
    }

    pub fn copy_batch(&mut self, f: impl FnOnce(&mut dyn FnMut(&VkBuffer, &VkBuffer, &[vk::BufferCopy]))) {
        let vk = &self.vk;
        let cb = self.cb;
        vk.barrier_full(cb);
        let mut emit = |src: &VkBuffer, dst: &VkBuffer, regions: &[vk::BufferCopy]| {
            if regions.is_empty() {
                return;
            }
            for r in regions {
                assert!(r.src_offset as usize + r.size as usize <= src.size);
                assert!(r.dst_offset as usize + r.size as usize <= dst.size);
            }
            // SAFETY: caller ensures disjoint ranges; enclosing barrier_full orders compute and transfer.
            unsafe {
                vk.device().cmd_copy_buffer(cb, src.buf, dst.buf, regions);
            }
        };
        f(&mut emit);
        vk.barrier_full(cb);
    }

    pub fn op(&mut self, name: &str, addr: [u64; 4], shape: [u32; 4], grid: [u32; 3]) {
        self.dispatch(name, &Op { addr, shape, eps: 1e-5, ..Default::default() }, grid);
    }

    pub fn rms(&mut self, x: u64, w: u64, y: u64, k: u32, n: usize) {
        self.op("q4x_rms", [x, w, y, 0], [k; 4], [1, n as u32, 1]);
    }

    pub(crate) fn activation_scratch(&self, bytes: usize) -> u64 {
        assert!(bytes <= self.packed.size);
        self.packed.addr
    }

    pub fn quant(&mut self, x: u64, k: usize, n: usize) -> u64 {
        let q = self.packed.addr;
        let k = k as u32;
        self.op("q4x_quant", [x, q, 0, 0], [k, k, blob(k), 0], [k.div_ceil(256), n as u32, 1]);
        q
    }

    pub(crate) fn prepare_projections(&mut self, k: u32, x: u64, n: usize) -> (u64, bool) {
        let xmx = n > 64 && self.vk.has_coopmat;
        let q = if xmx {
            let p = ToF16Push { x, y: self.packed.addr, n8: n as u32 * k / 8, pad: 0 };
            self.dispatch("to_f16", &p, [p.n8.div_ceil(256), 1, 1]);
            p.y
        } else {
            self.quant(x, k as usize, n)
        };
        (q, xmx)
    }

    pub fn project(&mut self, w: GpuMat, x: u64, y: u64, n: usize) {
        self.stack(std::slice::from_ref(&w), x, y, n);
    }

    pub fn stack(&mut self, parts: &[GpuMat], x: u64, y: u64, n: usize) {
        self.projections(&[(parts, y)], x, n);
    }

    /// Convert one activation once for all projections consuming it.
    pub fn projections(&mut self, groups: &[(&[GpuMat], u64)], x: u64, n: usize) {
        let k = groups[0].0[0].k;
        let (q, xmx) = self.prepare_projections(k, x, n);
        self.project_packed(groups, q, n, xmx);
    }

    /// The activation producer can write the DP4A blob directly instead of
    /// materializing a float matrix and immediately quantizing it again.
    pub(crate) fn swiglu_down(&mut self, w: GpuMat, gu: u64, tmp: u64, y: u64, n: usize) {
        let grid = [w.k.div_ceil(256), n as u32, 1];
        if n > 64 && self.vk.has_coopmat {
            self.op("q4x_swiglu", [gu, 0, tmp, 0], [w.k; 4], grid);
            self.project(w, tmp, y, n);
        } else {
            let q = self.packed.addr;
            self.op("q4x_swiglu", [gu, 0, 0, q], [w.k; 4], grid);
            self.project_packed(&[(&[w], y)], q, n, false);
        }
    }

    pub(crate) fn project_packed(&mut self, groups: &[(&[GpuMat], u64)], q: u64, n: usize, xmx: bool) {
        let k = groups[0].0[0].k;
        let total: usize = groups.iter().map(|(parts, _)| parts.len()).sum();
        let mut idx = 0;
        for &(parts, y) in groups {
            let stride = parts.iter().map(|w| w.m).sum();
            let mut off = 0;
            for &w in parts {
                idx += 1;
                let last = idx == total;
                debug_assert_eq!(k, w.k);
                let nt = match n {
                    1 => 1,
                    2..=4 => 4,
                    5 => 5,
                    _ if xmx => 0,
                    _ => 8,
                };
                let lpr = if w.m <= 512 && k.is_multiple_of(512) { 16 } else { lpr_for(w.ty, k) };
                let r = if n == 1 && w.m > 512 { 2 } else { 1 };
                let name = self
                    .names
                    .entry((w.ty, nt, lpr, r))
                    .or_insert_with(|| {
                        if xmx { format!("mm_dense_{}", tname(w.ty)) } else { mvq_name(w.ty, nt, 0, lpr, r) }.into()
                    })
                    .clone();
                if xmx {
                    let p = XmxPush {
                        wq: w.q,
                        ws: w.s,
                        wh: w.h,
                        wg: self.grids,
                        x: q,
                        y,
                        k,
                        m: w.m,
                        blk_row: w.blk_row,
                        ntok: n as u32,
                        xstride: k,
                        ystride: stride,
                        yoff: off,
                        r_begin: 0,
                    };
                    self.launch_bar(&name, 0, 8, &p, [(n as u32).div_ceil(128), w.m.div_ceil(64), 1], last);
                } else {
                    let p = MvPush {
                        wq: w.q,
                        ws: w.s,
                        wh: w.h,
                        wg: self.grids,
                        x0: q,
                        x1: q,
                        x2: q,
                        y,
                        k,
                        m: w.m,
                        b1: w.m,
                        b2: w.m,
                        xstride: blob(k),
                        ystride: stride,
                        blk_row: w.blk_row,
                        yoff: off,
                        ntok: n as u32,
                        ..Default::default()
                    };
                    let wg = if w.m <= 512 {
                        32
                    } else if n == 1 {
                        256
                    } else {
                        64
                    };
                    self.launch_bar(&name, wg, 16, &p, [w.m.div_ceil(wg / lpr * r), 1, 1], last);
                }
                off += w.m;
            }
        }
    }
}

impl Drop for Graph {
    fn drop(&mut self) {
        self.vk.free_cmd(self.cb);
    }
}
