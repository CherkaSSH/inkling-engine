// Minimal mmap-backed GGUF reader: metadata + tensor directory, zero-copy tensor data.
use std::collections::HashMap;
use std::ffi::CString;
use std::os::unix::ffi::OsStrExt;
use std::path::Path;

use crate::die;

pub const T_F32: u32 = 0;
pub const T_F16: u32 = 1;
pub const T_Q4_0: u32 = 2;
pub const T_Q4_1: u32 = 3;
pub const T_Q5_0: u32 = 6;
pub const T_Q5_1: u32 = 7;
pub const T_Q8_0: u32 = 8;
pub const T_Q2_K: u32 = 10;
pub const T_Q3_K: u32 = 11;
pub const T_Q4_K: u32 = 12;
pub const T_Q5_K: u32 = 13;
pub const T_Q6_K: u32 = 14;
pub const T_Q8_K: u32 = 15;
pub const T_IQ2_XXS: u32 = 16;
pub const T_IQ2_XS: u32 = 17;
pub const T_IQ3_XXS: u32 = 18;
pub const T_IQ1_S: u32 = 19;
pub const T_IQ4_NL: u32 = 20;
pub const T_IQ3_S: u32 = 21;
pub const T_IQ2_S: u32 = 22;
pub const T_IQ4_XS: u32 = 23;
pub const T_IQ1_M: u32 = 29;
pub const T_BF16: u32 = 30;
pub const T_TQ1_0: u32 = 34;
pub const T_TQ2_0: u32 = 35;
pub const T_MXFP4: u32 = 39;
pub const T_NVFP4: u32 = 40;
pub const T_Q2_0: u32 = 42;

#[derive(Clone, Copy, Debug)]
pub struct QTypeInfo {
    pub block_elems: u32,
    pub block_bytes: u32,
    pub name: &'static str,
}

pub fn qtype(t: u32) -> QTypeInfo {
    match t {
        T_F32 => QTypeInfo { block_elems: 1, block_bytes: 4, name: "f32" },
        T_F16 => QTypeInfo { block_elems: 1, block_bytes: 2, name: "f16" },
        T_BF16 => QTypeInfo { block_elems: 1, block_bytes: 2, name: "bf16" },
        T_Q4_0 => QTypeInfo { block_elems: 32, block_bytes: 18, name: "q4_0" },
        T_Q4_1 => QTypeInfo { block_elems: 32, block_bytes: 20, name: "q4_1" },
        T_Q5_0 => QTypeInfo { block_elems: 32, block_bytes: 22, name: "q5_0" },
        T_Q5_1 => QTypeInfo { block_elems: 32, block_bytes: 24, name: "q5_1" },
        T_Q8_0 => QTypeInfo { block_elems: 32, block_bytes: 34, name: "q8_0" },
        T_Q2_K => QTypeInfo { block_elems: 256, block_bytes: 84, name: "q2_K" },
        T_Q3_K => QTypeInfo { block_elems: 256, block_bytes: 110, name: "q3_K" },
        T_Q4_K => QTypeInfo { block_elems: 256, block_bytes: 144, name: "q4_K" },
        T_Q5_K => QTypeInfo { block_elems: 256, block_bytes: 176, name: "q5_K" },
        T_Q6_K => QTypeInfo { block_elems: 256, block_bytes: 210, name: "q6_K" },
        T_IQ2_XXS => QTypeInfo { block_elems: 256, block_bytes: 66, name: "iq2_xxs" },
        T_IQ2_XS => QTypeInfo { block_elems: 256, block_bytes: 74, name: "iq2_xs" },
        T_IQ3_XXS => QTypeInfo { block_elems: 256, block_bytes: 98, name: "iq3_xxs" },
        T_IQ1_S => QTypeInfo { block_elems: 256, block_bytes: 50, name: "iq1_s" },
        T_IQ4_NL => QTypeInfo { block_elems: 32, block_bytes: 18, name: "iq4_nl" },
        T_IQ3_S => QTypeInfo { block_elems: 256, block_bytes: 110, name: "iq3_s" },
        T_IQ2_S => QTypeInfo { block_elems: 256, block_bytes: 82, name: "iq2_s" },
        T_IQ4_XS => QTypeInfo { block_elems: 256, block_bytes: 136, name: "iq4_xs" },
        T_IQ1_M => QTypeInfo { block_elems: 256, block_bytes: 56, name: "iq1_m" },
        T_TQ1_0 => QTypeInfo { block_elems: 256, block_bytes: 54, name: "tq1_0" },
        T_TQ2_0 => QTypeInfo { block_elems: 256, block_bytes: 66, name: "tq2_0" },
        T_MXFP4 => QTypeInfo { block_elems: 32, block_bytes: 17, name: "mxfp4" },
        T_NVFP4 => QTypeInfo { block_elems: 64, block_bytes: 36, name: "nvfp4" },
        T_Q2_0 => QTypeInfo { block_elems: 64, block_bytes: 18, name: "q2_0" },
        _ => die!("unsupported ggml type {t}"),
    }
}

pub fn row_bytes(t: u32, ne0: i64) -> usize {
    let q = qtype(t);
    if ne0 % (q.block_elems as i64) != 0 {
        die!("row of {ne0} not divisible by {} block", q.name);
    }
    (ne0 as usize / q.block_elems as usize) * q.block_bytes as usize
}

#[derive(Clone, Debug)]
pub struct GgufTensor {
    pub name: String,
    pub ty: u32,
    pub ne: [i64; 4],
    pub n_dims: usize,
    pub offset: u64, // relative to data_offset
    pub file_offset: usize,
    pub nbytes: usize,
}

impl GgufTensor {
    #[inline]
    pub fn nelements(&self) -> i64 {
        self.ne[0] * self.ne[1] * self.ne[2] * self.ne[3]
    }
}

#[derive(Clone, Debug)]
pub enum GgufValue {
    Int(i64),
    Float(f64),
    Bool(bool),
    Str(String),
    IntArr(Vec<i64>),
    FloatArr(Vec<f64>),
    StrArr(Vec<String>),
    BoolArr(Vec<bool>),
}

pub struct GgufFile {
    pub tensors: Vec<GgufTensor>,
    pub kv: HashMap<String, GgufValue>,
    pub path: String,
    pub fd: i32,
    map: *mut u8,
    pub map_size: usize,
    pub data_offset: usize,
    index: HashMap<String, usize>,
}

// SAFETY: The mmap is read-only (PROT_READ, MAP_SHARED) and immutable for the lifetime of GgufFile.
unsafe impl Send for GgufFile {}
unsafe impl Sync for GgufFile {}

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn read_bytes(&mut self, n: usize) -> &'a [u8] {
        if self.pos + n > self.data.len() {
            die!("gguf: truncated");
        }
        let s = &self.data[self.pos..self.pos + n];
        self.pos += n;
        s
    }
    fn u8(&mut self) -> u8 { self.read_bytes(1)[0] }
    fn i8(&mut self) -> i8 { self.u8() as i8 }
    fn u16(&mut self) -> u16 { u16::from_le_bytes(self.read_bytes(2).try_into().unwrap()) }
    fn i16(&mut self) -> i16 { i16::from_le_bytes(self.read_bytes(2).try_into().unwrap()) }
    fn u32(&mut self) -> u32 { u32::from_le_bytes(self.read_bytes(4).try_into().unwrap()) }
    fn i32(&mut self) -> i32 { i32::from_le_bytes(self.read_bytes(4).try_into().unwrap()) }
    fn u64(&mut self) -> u64 { u64::from_le_bytes(self.read_bytes(8).try_into().unwrap()) }
    fn i64(&mut self) -> i64 { i64::from_le_bytes(self.read_bytes(8).try_into().unwrap()) }
    fn f32(&mut self) -> f32 { f32::from_le_bytes(self.read_bytes(4).try_into().unwrap()) }
    fn f64(&mut self) -> f64 { f64::from_le_bytes(self.read_bytes(8).try_into().unwrap()) }
    fn str(&mut self) -> String {
        let n = self.u64() as usize;
        if self.pos + n > self.data.len() {
            die!("gguf: truncated string");
        }
        let s = &self.data[self.pos..self.pos + n];
        self.pos += n;
        String::from_utf8_lossy(s).into_owned()
    }
}

const G_U8: u32 = 0;
const G_I8: u32 = 1;
const G_U16: u32 = 2;
const G_I16: u32 = 3;
const G_U32: u32 = 4;
const G_I32: u32 = 5;
const G_F32: u32 = 6;
const G_BOOL: u32 = 7;
const G_STR: u32 = 8;
const G_ARR: u32 = 9;
const G_U64: u32 = 10;
const G_I64: u32 = 11;
const G_F64: u32 = 12;

fn is_int(t: u32) -> bool {
    t <= G_I32 || t == G_U64 || t == G_I64
}

fn read_int(r: &mut Reader<'_>, t: u32) -> i64 {
    match t {
        G_U8 => r.u8() as i64,
        G_I8 => r.i8() as i64,
        G_U16 => r.u16() as i64,
        G_I16 => r.i16() as i64,
        G_U32 => r.u32() as i64,
        G_I32 => r.i32() as i64,
        G_U64 => r.u64() as i64,
        G_I64 => r.i64(),
        _ => die!("gguf: not an int type {t}"),
    }
}

fn read_value(r: &mut Reader<'_>, t: u32) -> GgufValue {
    if is_int(t) {
        return GgufValue::Int(read_int(r, t));
    }
    match t {
        G_F32 => GgufValue::Float(r.f32() as f64),
        G_F64 => GgufValue::Float(r.f64()),
        G_BOOL => GgufValue::Bool(r.u8() != 0),
        G_STR => GgufValue::Str(r.str()),
        G_ARR => {
            let at = r.u32();
            let n = r.u64() as usize;
            if is_int(at) {
                let mut v = Vec::with_capacity(n);
                for _ in 0..n {
                    v.push(read_int(r, at));
                }
                GgufValue::IntArr(v)
            } else if at == G_F32 {
                let mut v = Vec::with_capacity(n);
                for _ in 0..n {
                    v.push(r.f32() as f64);
                }
                GgufValue::FloatArr(v)
            } else if at == G_F64 {
                let mut v = Vec::with_capacity(n);
                for _ in 0..n {
                    v.push(r.f64());
                }
                GgufValue::FloatArr(v)
            } else if at == G_BOOL {
                let mut v = Vec::with_capacity(n);
                for _ in 0..n {
                    v.push(r.u8() != 0);
                }
                GgufValue::BoolArr(v)
            } else if at == G_STR {
                let mut v = Vec::with_capacity(n);
                for _ in 0..n {
                    v.push(r.str());
                }
                GgufValue::StrArr(v)
            } else {
                die!("gguf: unsupported array type {at}");
            }
        }
        _ => die!("gguf: unsupported value type {t}"),
    }
}

impl GgufFile {
    pub fn open(path: impl AsRef<Path>) -> Self {
        let p_str = path.as_ref().to_string_lossy().into_owned();
        let cpath = CString::new(path.as_ref().as_os_str().as_bytes())
            .unwrap_or_else(|_| die!("invalid path {p_str}"));
        let fd = unsafe { libc::open(cpath.as_ptr(), libc::O_RDONLY | libc::O_CLOEXEC) };
        if fd < 0 {
            die!("cannot open {p_str}");
        }
        let mut st: libc::stat = unsafe { std::mem::zeroed() };
        if unsafe { libc::fstat(fd, &mut st) } != 0 {
            unsafe { libc::close(fd) };
            die!("fstat {p_str} failed");
        }
        let map_size = st.st_size as usize;
        let map = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                map_size,
                libc::PROT_READ,
                libc::MAP_SHARED,
                fd,
                0,
            )
        };
        if map == libc::MAP_FAILED {
            unsafe { libc::close(fd) };
            die!("mmap {p_str} failed");
        }
        let map_ptr = map as *mut u8;
        let slice = unsafe { std::slice::from_raw_parts(map_ptr as *const u8, map_size) };
        let mut r = Reader { data: slice, pos: 0 };

        if r.u32() != 0x4655_4747 {
            die!("{p_str}: not a GGUF file");
        }
        let version = r.u32();
        if version < 2 {
            die!("gguf v{version} unsupported");
        }
        let n_tensors = r.u64() as usize;
        let n_kv = r.u64() as usize;

        let mut kv = HashMap::with_capacity(n_kv);
        for _ in 0..n_kv {
            let k = r.str();
            let t = r.u32();
            kv.insert(k, read_value(&mut r, t));
        }

        let mut tensors = Vec::with_capacity(n_tensors);
        for _ in 0..n_tensors {
            let name = r.str();
            let n_dims = r.u32() as usize;
            let mut ne = [1i64; 4];
            for dim in ne.iter_mut().take(n_dims) {
                *dim = r.u64() as i64;
            }
            let ty = r.u32();
            let offset = r.u64();
            tensors.push(GgufTensor {
                name,
                ty,
                ne,
                n_dims,
                offset,
                file_offset: 0,
                nbytes: 0,
            });
        }

        let align = match kv.get("general.alignment") {
            Some(GgufValue::Int(v)) => *v as usize,
            _ => 32,
        };
        let data_offset = r.pos.div_ceil(align) * align;

        let mut index = HashMap::with_capacity(n_tensors);
        for (i, t) in tensors.iter_mut().enumerate() {
            t.nbytes = row_bytes(t.ty, t.ne[0]) * (t.ne[1] * t.ne[2] * t.ne[3]) as usize;
            t.file_offset = data_offset + t.offset as usize;
            if t.file_offset + t.nbytes > map_size {
                die!("tensor {} out of file bounds", t.name);
            }
            index.insert(t.name.clone(), i);
        }

        Self {
            tensors,
            kv,
            path: p_str,
            fd,
            map: map_ptr,
            map_size,
            data_offset,
            index,
        }
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.map as *const u8, self.map_size) }
    }

    #[inline]
    pub fn tensor_data(&self, t: &GgufTensor) -> &[u8] {
        &self.as_slice()[t.file_offset..t.file_offset + t.nbytes]
    }

    #[inline]
    pub fn has(&self, k: &str) -> bool {
        self.kv.contains_key(k)
    }

    pub fn get_int(&self, k: &str) -> i64 {
        match self.kv.get(k) {
            Some(GgufValue::Int(v)) => *v,
            Some(_) => die!("key {k} is not an int"),
            None => die!("missing key {k}"),
        }
    }

    pub fn get_int_or(&self, k: &str, def: i64) -> i64 {
        if self.has(k) { self.get_int(k) } else { def }
    }

    pub fn get_float(&self, k: &str) -> f64 {
        match self.kv.get(k) {
            Some(GgufValue::Float(v)) => *v,
            Some(GgufValue::Int(v)) => *v as f64,
            Some(_) => die!("key {k} is not a float"),
            None => die!("missing key {k}"),
        }
    }

    pub fn get_float_or(&self, k: &str, def: f64) -> f64 {
        if self.has(k) { self.get_float(k) } else { def }
    }

    pub fn get_bool_or(&self, k: &str, def: bool) -> bool {
        match self.kv.get(k) {
            None => def,
            Some(GgufValue::Bool(v)) => *v,
            Some(_) => die!("key {k} is not a bool"),
        }
    }

    pub fn get_str(&self, k: &str) -> &str {
        match self.kv.get(k) {
            Some(GgufValue::Str(s)) => s.as_str(),
            Some(_) => die!("key {k} is not a string"),
            None => die!("missing key {k}"),
        }
    }

    pub fn get_int_arr(&self, k: &str) -> &[i64] {
        match self.kv.get(k) {
            Some(GgufValue::IntArr(v)) => v.as_slice(),
            Some(_) => die!("key {k} is not an int array"),
            None => die!("missing key {k}"),
        }
    }

    pub fn get_str_arr(&self, k: &str) -> &[String] {
        match self.kv.get(k) {
            Some(GgufValue::StrArr(v)) => v.as_slice(),
            Some(_) => die!("key {k} is not a string array"),
            None => die!("missing key {k}"),
        }
    }

    pub fn get_bool_arr(&self, k: &str) -> &[bool] {
        match self.kv.get(k) {
            Some(GgufValue::BoolArr(v)) => v.as_slice(),
            Some(_) => die!("key {k} is not a bool array"),
            None => die!("missing key {k}"),
        }
    }

    pub fn find(&self, name: &str) -> Option<&GgufTensor> {
        self.index.get(name).map(|&i| &self.tensors[i])
    }

    pub fn tensor(&self, name: &str) -> &GgufTensor {
        self.find(name).unwrap_or_else(|| die!("missing tensor {name}"))
    }

    /// Drop page cache for mmap ranges (optionally preserving `keep_range = Some((off, len))`).
    pub fn drop_page_cache(&self, keep_range: Option<(usize, usize)>) {
        let drop_range = |off: usize, len: usize| {
            if len == 0 {
                return;
            }
            unsafe {
                libc::madvise(
                    self.map.add(off) as *mut libc::c_void,
                    len,
                    libc::MADV_DONTNEED,
                );
                libc::posix_fadvise(self.fd, off as libc::off_t, len as libc::off_t, libc::POSIX_FADV_DONTNEED);
            }
        };
        if let Some((k_off, k_len)) = keep_range {
            let page = 4096usize;
            let k_start = k_off & !(page - 1);
            let k_end = ((k_off + k_len + page - 1) & !(page - 1)).min(self.map_size);
            drop_range(0, k_start);
            drop_range(k_end, self.map_size.saturating_sub(k_end));
        } else {
            drop_range(0, self.map_size);
        }
    }
}

impl Drop for GgufFile {
    fn drop(&mut self) {
        unsafe {
            if !self.map.is_null() {
                libc::munmap(self.map as *mut libc::c_void, self.map_size);
            }
            if self.fd >= 0 {
                libc::close(self.fd);
            }
        }
    }
}
