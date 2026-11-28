//! Safetensors drafter weights: mmap reader, bump allocator over a host-visible Vulkan buffer, and the
//! row-parallel BF16/F16/F32 -> Q8_0 / Q4_K packers shared by the 2DSD and DFlash2 drafters.
use std::collections::HashMap;

use crate::die;
use crate::gguf::{T_Q4_K, T_Q8_0};
use crate::model::GpuMat;
use crate::util::{bf16_to_f32, f32_to_fp16, fp16_to_f32};
use crate::vk::VkBuffer;

#[inline]
const fn align256(n: usize) -> usize {
    (n + 255) & !255
}

/// `std::lrintf` under the default rounding mode (ties to even), then `(int)`.
#[inline]
pub(crate) fn lrint(v: f32) -> i32 {
    v.round_ties_even() as i32
}

pub(crate) fn parallel_rows<F: Fn(i64, i64) + Sync>(n: i64, f: F) {
    let nt = 8i64.min(1i64.max(n / 64));
    if nt == 1 {
        f(0, n);
        return;
    }
    std::thread::scope(|s| {
        for i in 0..nt {
            let (a, b) = (n * i / nt, n * (i + 1) / nt);
            let f = &f;
            s.spawn(move || f(a, b));
        }
    });
}

/// Raw host pointer shareable across the row-parallel quantization threads (rows write disjoint ranges).
#[derive(Clone, Copy)]
pub(crate) struct HostPtr(pub(crate) *mut u8);
unsafe impl Send for HostPtr {}
unsafe impl Sync for HostPtr {}

impl HostPtr {
    #[inline]
    pub(crate) unsafe fn at(self, off: usize) -> *mut u8 {
        unsafe { self.0.add(off) }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// safetensors

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum StDtype {
    Bf16,
    F16,
    F32,
}

struct StMeta {
    dtype: StDtype,
    shape: Vec<i64>,
    off: usize,
    nbytes: usize,
}

#[derive(Clone, Copy)]
pub(crate) struct StTensor<'a> {
    pub(crate) name: &'a str,
    pub(crate) dtype: StDtype,
    pub(crate) shape: &'a [i64],
    pub(crate) data: &'a [u8],
}

impl StTensor<'_> {
    pub(crate) fn nelements(&self) -> i64 {
        self.shape.iter().product()
    }

    #[inline]
    pub(crate) fn read_f32(&self, idx: usize) -> f32 {
        match self.dtype {
            StDtype::Bf16 => bf16_to_f32(u16::from_le_bytes([self.data[idx * 2], self.data[idx * 2 + 1]])),
            StDtype::F16 => fp16_to_f32(u16::from_le_bytes([self.data[idx * 2], self.data[idx * 2 + 1]])),
            StDtype::F32 => {
                let p = idx * 4;
                f32::from_le_bytes([self.data[p], self.data[p + 1], self.data[p + 2], self.data[p + 3]])
            }
        }
    }
}

pub(crate) struct SafetensorsFile {
    fd: i32,
    map: *mut u8,
    size: usize,
    pub(crate) data_base: usize,
    tensors: HashMap<String, StMeta>,
}

// SAFETY: read-only private mmap; ownership can move across threads and reads are immutable.
unsafe impl Send for SafetensorsFile {}
unsafe impl Sync for SafetensorsFile {}

impl SafetensorsFile {
    pub(crate) fn open(path: &str) -> Self {
        let cpath = std::ffi::CString::new(path).unwrap_or_else(|_| die!("safetensors: cannot open {}", path));
        let fd = unsafe { libc::open(cpath.as_ptr(), libc::O_RDONLY) };
        if fd < 0 {
            die!("safetensors: cannot open {}", path);
        }
        let mut st: libc::stat = unsafe { std::mem::zeroed() };
        if unsafe { libc::fstat(fd, &mut st) } != 0 || st.st_size < 8 {
            die!("safetensors: invalid file {}", path);
        }
        let size = st.st_size as usize;
        let map = unsafe { libc::mmap(std::ptr::null_mut(), size, libc::PROT_READ, libc::MAP_PRIVATE, fd, 0) };
        if map == libc::MAP_FAILED {
            die!("safetensors: mmap failed on {}", path);
        }
        let mut f = SafetensorsFile { fd, map: map as *mut u8, size, data_base: 0, tensors: HashMap::new() };
        let bytes = f.bytes();
        let hdr_len = u64::from_le_bytes(bytes[0..8].try_into().unwrap());
        if 8u64.saturating_add(hdr_len) > size as u64 {
            die!("safetensors: corrupt header in {}", path);
        }
        let hdr_len = hdr_len as usize;
        let j: serde_json::Value = serde_json::from_slice(&bytes[8..8 + hdr_len])
            .unwrap_or_else(|e| die!("safetensors: bad header in {}: {}", path, e));
        let data_size = size - 8 - hdr_len;
        let obj = j.as_object().unwrap_or_else(|| die!("safetensors: bad header in {}", path));
        let mut tensors = HashMap::new();
        for (key, v) in obj {
            if key == "__metadata__" {
                continue;
            }
            let dt = v
                .get("dtype")
                .and_then(|d| d.as_str())
                .unwrap_or_else(|| die!("safetensors: tensor {} missing dtype", key));
            let dtype = match dt {
                "BF16" => StDtype::Bf16,
                "F16" => StDtype::F16,
                "F32" => StDtype::F32,
                _ => continue,
            };
            let shape: Vec<i64> = v
                .get("shape")
                .and_then(|s| s.as_array())
                .unwrap_or_else(|| die!("safetensors: tensor {} missing shape", key))
                .iter()
                .map(|d| d.as_i64().unwrap_or_else(|| die!("safetensors: bad shape in {}", key)))
                .collect();
            let offs = v
                .get("data_offsets")
                .and_then(|o| o.as_array())
                .unwrap_or_else(|| die!("safetensors: tensor {} missing data_offsets", key));
            let get_off = |i: usize| -> usize {
                offs.get(i)
                    .and_then(|x| x.as_u64())
                    .unwrap_or_else(|| die!("safetensors: bad data_offsets in {}", key)) as usize
            };
            let (a, b) = (get_off(0), get_off(1));
            if b > data_size || a > b {
                die!("safetensors: out-of-range tensor {}", key);
            }
            tensors.insert(key.clone(), StMeta { dtype, shape, off: a, nbytes: b - a });
        }
        f.data_base = 8 + hdr_len;
        f.tensors = tensors;
        f
    }

    pub(crate) fn bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.map, self.size) }
    }

    pub(crate) fn has(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub(crate) fn get(&self, name: &str) -> StTensor<'_> {
        let (k, m) = self
            .tensors
            .get_key_value(name)
            .unwrap_or_else(|| die!("safetensors: missing tensor '{}'", name));
        let a = self.data_base + m.off;
        StTensor { name: k.as_str(), dtype: m.dtype, shape: &m.shape, data: &self.bytes()[a..a + m.nbytes] }
    }
}

impl Drop for SafetensorsFile {
    fn drop(&mut self) {
        unsafe {
            if !self.map.is_null() {
                libc::munmap(self.map as *mut libc::c_void, self.size);
            }
            if self.fd >= 0 {
                libc::close(self.fd);
            }
        }
    }
}
// ---------------------------------------------------------------------------------------------------------------
// weight packing

/// Bump allocator over the host-visible drafter weights buffer.
pub(crate) struct WAlloc {
    pub(crate) buf: VkBuffer,
    pub(crate) used: usize,
}

impl WAlloc {
    pub(crate) fn alloc(&mut self, bytes: usize) -> (u64, HostPtr) {
        let bytes = align256(bytes);
        if self.used + bytes > self.buf.size {
            die!("drafter: weights buffer overflow ({} + {} > {})", self.used, bytes, self.buf.size);
        }
        let a = (self.buf.addr + self.used as u64, HostPtr(unsafe { self.buf.host.add(self.used) }));
        self.used += bytes;
        a
    }

    pub(crate) fn upload_f32(&mut self, t: &StTensor) -> u64 {
        let ne = t.nelements() as usize;
        let (addr, host) = self.alloc(ne * 4);
        let dst = unsafe { std::slice::from_raw_parts_mut(host.0 as *mut f32, ne) };
        for (i, d) in dst.iter_mut().enumerate() {
            *d = t.read_f32(i);
        }
        addr
    }

    fn check_parts(parts: &[StTensor]) -> i64 {
        let p0 = &parts[0];
        let mut rows = 0i64;
        for p in parts {
            if p.shape.len() != 2 || p.shape[1] != p0.shape[1] {
                die!("drafter: mat shape mismatch at {}", p.name);
            }
            rows += p.shape[0];
        }
        rows
    }

    pub(crate) fn upload_q8(&mut self, parts: &[StTensor]) -> GpuMat {
        let mut m = GpuMat { ty: T_Q8_0, k: parts[0].shape[1] as u32, ..Default::default() };
        let m_rows = Self::check_parts(parts);
        m.m = m_rows as u32;
        m.blk_row = m.k / 32;
        let nb = m.blk_row as i64;
        m.es_q = (m_rows * nb * 32) as u64;
        m.es_s = (m_rows * nb * 2) as u64;
        let (q_addr, qh) = self.alloc(m.es_q as usize);
        let (s_addr, sh) = self.alloc(m.es_s as usize);
        m.q = q_addr;
        m.s = s_addr;

        let kk = m.k as usize;
        let mut row0 = 0i64;
        for p in parts {
            let rows = p.shape[0];
            parallel_rows(rows, |r0, r1| {
                for r in r0..r1 {
                    let g0 = (row0 + r) * nb;
                    for b in 0..nb {
                        let base = r as usize * kk + b as usize * 32;
                        let blk = (g0 + b) as usize;
                        unsafe { quant_q8_block(|i| p.read_f32(base + i), qh.at(blk * 32), sh.at(blk * 2)) };
                    }
                }
            });
            row0 += rows;
        }
        m
    }

    pub(crate) fn upload_q4k(&mut self, parts: &[StTensor]) -> GpuMat {
        let mut m = GpuMat { ty: T_Q4_K, k: parts[0].shape[1] as u32, ..Default::default() };
        let m_rows = Self::check_parts(parts);
        m.m = m_rows as u32;
        m.blk_row = m.k / 256;
        let nb = m.blk_row as i64;
        m.es_q = (m_rows * nb * 144) as u64;
        let (q_addr, qh) = self.alloc(m.es_q as usize);
        m.q = q_addr;

        let kk = m.k as usize;
        let mut row0 = 0i64;
        for p in parts {
            let rows = p.shape[0];
            parallel_rows(rows, |r0, r1| {
                let mut x = [0.0f32; 256];
                for r in r0..r1 {
                    let g0 = (row0 + r) * nb;
                    for b in 0..nb {
                        let base = r as usize * kk + b as usize * 256;
                        for (i, xv) in x.iter_mut().enumerate() {
                            *xv = p.read_f32(base + i);
                        }
                        let out = unsafe {
                            std::slice::from_raw_parts_mut(qh.at((g0 + b) as usize * 144), 144)
                        };
                        quant_q4k_block(&x, out);
                    }
                }
            });
            row0 += rows;
        }
        m
    }

    pub(crate) fn upload_bb(&mut self, parts: &[StTensor], draft_q4: bool) -> GpuMat {
        if draft_q4 && parts[0].shape[1] % 256 == 0 { self.upload_q4k(parts) } else { self.upload_q8(parts) }
    }
}

/// Q8_0 block: 32 int8 codes at `q`, fp16 scale at `s`.
#[inline]
pub(crate) unsafe fn quant_q8_block(read: impl Fn(usize) -> f32, q: *mut u8, s: *mut u8) {
    let mut tmp = [0.0f32; 32];
    let mut amax = 0.0f32;
    for (i, t) in tmp.iter_mut().enumerate() {
        let v = read(i);
        *t = v;
        amax = amax.max(v.abs());
    }
    let d = amax / 127.0;
    let id = if d > 0.0 { 1.0 / d } else { 0.0 };
    let dh = f32_to_fp16(d).to_le_bytes();
    unsafe {
        *s = dh[0];
        *s.add(1) = dh[1];
        for (i, &t) in tmp.iter().enumerate() {
            *q.add(i) = lrint(t * id).clamp(-127, 127) as i8 as u8;
        }
    }
}

pub(crate) fn quant_q4k_block(x: &[f32; 256], out: &mut [u8]) {
    let mut scales = [0.0f32; 8];
    let mut mins = [0.0f32; 8];
    let (mut max_scale, mut max_min) = (0.0f32, 0.0f32);
    for sb in 0..8 {
        let (mut vmin, mut vmax) = (0.0f32, 0.0f32);
        for &v in &x[sb * 32..sb * 32 + 32] {
            vmin = vmin.min(v);
            vmax = vmax.max(v);
        }
        scales[sb] = (vmax - vmin) * (1.0 / 15.0);
        mins[sb] = -vmin;
        max_scale = max_scale.max(scales[sb]);
        max_min = max_min.max(mins[sb]);
    }
    let d_h = f32_to_fp16(max_scale * (1.0 / 63.0));
    let dmin_h = f32_to_fp16(max_min * (1.0 / 63.0));
    let d = fp16_to_f32(d_h);
    let dmin = fp16_to_f32(dmin_h);
    let inv_d = if d > 0.0 { 1.0 / d } else { 0.0 };
    let inv_dm = if dmin > 0.0 { 1.0 / dmin } else { 0.0 };

    let mut ls = [0u8; 8];
    let mut lm = [0u8; 8];
    for sb in 0..8 {
        ls[sb] = lrint(scales[sb] * inv_d).clamp(0, 63) as u8;
        lm[sb] = lrint(mins[sb] * inv_dm).clamp(0, 63) as u8;
    }
    out[0..2].copy_from_slice(&d_h.to_le_bytes());
    out[2..4].copy_from_slice(&dmin_h.to_le_bytes());
    let sc = &mut out[4..16];
    for j in 0..4 {
        sc[j] = ls[j] | ((ls[j + 4] >> 4) << 6);
        sc[j + 4] = lm[j] | ((lm[j + 4] >> 4) << 6);
        sc[j + 8] = (ls[j + 4] & 0xF) | ((lm[j + 4] & 0xF) << 4);
    }
    let qs = &mut out[16..144];
    for c in 0..4 {
        let sc0 = d * ls[2 * c] as f32;
        let mn0 = dmin * lm[2 * c] as f32;
        let sc1 = d * ls[2 * c + 1] as f32;
        let mn1 = dmin * lm[2 * c + 1] as f32;
        let is0 = if sc0 > 0.0 { 1.0 / sc0 } else { 0.0 };
        let is1 = if sc1 > 0.0 { 1.0 / sc1 } else { 0.0 };
        let x0 = &x[c * 64..c * 64 + 32];
        let x1 = &x[c * 64 + 32..c * 64 + 64];
        let q = &mut qs[c * 32..c * 32 + 32];
        for l in 0..32 {
            let q0 = lrint((x0[l] + mn0) * is0).clamp(0, 15) as u8;
            let q1 = lrint((x1[l] + mn1) * is1).clamp(0, 15) as u8;
            q[l] = q0 | (q1 << 4);
        }
    }
}
