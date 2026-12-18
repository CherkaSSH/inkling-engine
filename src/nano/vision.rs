//! Nano's Pixtral tower. Only the residual and the rotated Q/K/V planes span
//! the image. All projections, including the 6144-wide SwiGLU, run in tiles.
use std::sync::Arc;

use super::{Graph, image::Image};
use crate::die;
use crate::engine::{ToF16Push, XmxPush};
use crate::gguf::{GgufFile, GgufTensor, T_BF16, T_F16, T_F32};
use crate::model::{Allocator, Chunk, GpuMat, dense_alloc, dequant_row, upload_mat};
use crate::vk::VkContext;

const D: usize = 2048;
const TEXT: usize = 3072;
const TILE: usize = 512;
const PATCH: usize = 14;
const LAYERS: usize = 30;

struct Block {
    ln1: u64,
    qkv: [GpuMat; 3],
    out: GpuMat,
    ln2: u64,
    gate_up: [GpuMat; 2],
    down: GpuMat,
}

pub(super) struct Vision {
    _weights: Vec<Chunk>,
    patch: GpuMat,
    pre: u64,
    blocks: Vec<Block>,
    norm: u64,
    merger: GpuMat,
    projector: [GpuMat; 2],
    img_break: Vec<f32>,
}

struct Loader<'a> {
    file: &'a GgufFile,
    al: Allocator<'a>,
}

impl<'a> Loader<'a> {
    fn tensor(&self, name: &str, dims: [i64; 4]) -> &'a GgufTensor {
        let t = self.file.tensor(name);
        if t.ne != dims {
            die!("{name}: expected {dims:?}, got {:?}", t.ne);
        }
        if !matches!(t.ty, T_F32 | T_BF16 | T_F16) {
            die!("{name}: expected F32, BF16 or F16 vision weights, got GGML type {}", t.ty);
        }
        t
    }

    fn floats(&mut self, t: &GgufTensor) -> u64 {
        if t.ty == T_F32 {
            return self.al.upload_f32(self.file, t);
        }
        let n = t.nelements() as usize;
        let (addr, ptr) = self.al.alloc(n * 4);
        // SAFETY: this fresh 256-byte-aligned allocation holds exactly n f32s.
        let dst = unsafe { std::slice::from_raw_parts_mut(ptr.cast(), n) };
        dequant_row(t.ty, self.file.tensor_data(t), dst, n);
        addr
    }

    fn norm(&mut self, name: &str) -> u64 {
        self.floats(self.tensor(name, [D as i64, 1, 1, 1]))
    }

    fn matrix(&mut self, name: &str, k: i64, m: i64) -> GpuMat {
        let t = self.tensor(name, [k, m, 1, 1]);
        if t.ty == T_F32 {
            // In particular, keep the 2x2 merger in its original precision.
            GpuMat { q: self.floats(t), k: k as u32, m: m as u32, ty: T_F32, ..Default::default() }
        } else {
            upload_mat(self.file, &[t], false, None, &mut self.al)
        }
    }

    fn block(&mut self, i: usize) -> Block {
        let name = |suffix: &str| format!("v.blk.{i}.{suffix}.weight");
        Block {
            ln1: self.norm(&name("ln1")),
            qkv: ["attn_q", "attn_k", "attn_v"].map(|s| self.matrix(&name(s), 2048, 2048)),
            out: self.matrix(&name("attn_out"), 2048, 2048),
            ln2: self.norm(&name("ln2")),
            gate_up: ["ffn_gate", "ffn_up"].map(|s| self.matrix(&name(s), 2048, 6144)),
            down: self.matrix(&name("ffn_down"), 6144, 2048),
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MmPush {
    w: u64,
    x: u64,
    y: u64,
    k: u32,
    m: u32,
    n: u32,
    ty: u32,
    stride: u32,
    offset: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct TilePush {
    x: u64,
    y: u64,
    n: u32,
    first: u32,
    second: u32,
    pad: u32,
}

// Unlike language-model prefill we must not int8-quantize activations on small
// images or in the last tile. Use the same f32 fallback for the 588-wide conv.
fn project(g: &mut Graph, weights: &[GpuMat], x: u64, y: u64, n: usize, packed: u64) {
    let n = n as u32;
    let k = weights[0].k;
    let stride = weights.iter().map(|w| w.m).sum();
    let xmx = g.vk.has_coopmat && weights.iter().all(|w| w.ty != T_F32);
    if xmx {
        let p = ToF16Push { x, y: packed, n8: n * k / 8, pad: 0 };
        g.dispatch("to_f16", &p, [p.n8.div_ceil(256), 1, 1]);
    }
    let mut offset = 0;
    for w in weights {
        if xmx {
            let name = if w.ty == T_BF16 { "mm_dense_BF16" } else { "mm_dense_F16" };
            let p = XmxPush {
                wq: w.q,
                x: packed,
                y,
                k,
                m: w.m,
                blk_row: w.blk_row,
                ntok: n,
                xstride: k,
                ystride: stride,
                yoff: offset,
                ..Default::default()
            };
            g.launch(name, 0, 8, &p, [n.div_ceil(128), w.m.div_ceil(64), 1]);
        } else {
            let p = MmPush { w: w.q, x, y, k, m: w.m, n, ty: w.ty, stride, offset };
            g.dispatch("nano_vision_mm", &p, [n.div_ceil(32), w.m.div_ceil(32), 1]);
        }
        offset += w.m;
    }
}

fn rotate(g: &mut Graph, x: u64, qkv: u64, n: usize, width: usize, start: usize, rows: usize) {
    let p = TilePush { x, y: qkv, n: n as u32, first: width as u32, second: start as u32, pad: 0 };
    g.dispatch("nano_vision_rope", &p, [4, rows as u32, 1]);
}

fn attend(g: &mut Graph, qkv: u64, y: u64, n: usize, start: usize, rows: usize, xmx: bool) {
    let p = TilePush { x: qkv, y, n: n as u32, first: start as u32, second: rows as u32, pad: 0 };
    if xmx {
        g.launch("nano_vision_attn_xmx", 0, 8, &p, [16, (rows as u32).div_ceil(32), 1]);
    } else {
        g.dispatch("nano_vision_attn", &p, [16, (rows as u32).div_ceil(16), 1]);
    }
}

fn residual(g: &mut Graph, x: u64, hidden: u64, rows: usize) {
    g.op("nano_vision_ops", [x, hidden, 0, 0], [1, 0, 0, 0], [2, rows as u32, 1]);
}

impl Vision {
    pub(super) fn load(path: &str, vk: &Arc<VkContext>) -> Self {
        let file = GgufFile::open(path);
        if file.get_str("clip.projector_type") != "pixtral"
            || !file.get_bool_or("clip.use_silu", false)
            || file.get_float("clip.rope.freq_base") != 10000.0
            || file.get_float("clip.vision.attention.layer_norm_epsilon") as f32 != 1e-5
        {
            die!("{path}: incompatible Nano Pixtral projector");
        }
        for (key, want) in [
            ("projection_dim", TEXT),
            ("patch_size", PATCH),
            ("embedding_length", D),
            ("feed_forward_length", 3 * D),
            ("block_count", LAYERS),
            ("attention.head_count", 16),
            ("spatial_merge_size", 2),
        ] {
            if file.get_int(&format!("clip.vision.{key}")) != want as i64 {
                die!("{path}: Nano vision requires {key}={want}");
            }
        }
        let mut weights = Vec::new();
        let mut bytes = 0;
        let mut loader = Loader { file: &file, al: dense_alloc(vk, &mut weights, &mut bytes) };
        // One 16-bit block per allocation, without slack between blocks.
        loader.al.min_chunk = 13 * D * D * 2 + 2 * D * 4;
        let blocks = (0..LAYERS).map(|i| loader.block(i)).collect();
        let patch = loader.tensor("v.patch_embd.weight", [14, 14, 3, 2048]);
        let patch = GpuMat { q: loader.floats(patch), k: 588, m: D as u32, ty: T_F32, ..Default::default() };
        let pre = loader.norm("v.pre_ln.weight");
        let norm = loader.norm("mm.input_norm.weight");
        let merger = loader.matrix("mm.patch_merger.weight", 8192, 2048);
        let projector = [loader.matrix("mm.1.weight", 2048, 3072), loader.matrix("mm.2.weight", 3072, 3072)];
        let token = loader.tensor("v.token_embd.img_break", [TEXT as i64, 1, 1, 1]);
        let mut img_break = vec![0.0; TEXT];
        dequant_row(token.ty, file.tensor_data(token), &mut img_break, TEXT);
        Self { _weights: weights, patch, pre, blocks, norm, merger, projector, img_break }
    }

    pub(super) fn encode(&self, g: &mut Graph, img: &Image) -> Vec<f32> {
        let width = img.width / PATCH;
        let height = img.height / PATCH;
        let n = width * height;
        assert!(n > 0 && n <= 12100 && img.width % 28 == 0 && img.height % 28 == 0);
        assert_eq!(img.pixels.len(), n * 588);
        let xmx = g.vk.has_coopmat;
        let tile = TILE.min(n);
        // Peak Vulkan scratch at 1540²: <320 MiB, including the host readback.
        let hidden = g.vk.alloc(n * D * 4, "Pixtral residual", false);
        let mut qkv = g.vk.alloc(n * D * 6, "Pixtral attention", false);
        let scratch = g.vk.alloc(tile * D * (9 * 4 + 4 * 2), "Pixtral tile", false);
        let a = scratch.addr;
        let b = a + (tile * 6 * D * 4) as u64;
        let packed = b + (tile * 3 * D * 4) as u64;
        let row = |t: usize| hidden.addr + (t * D * 4) as u64;
        // The image is dead by the time the first block writes Q/K/V.
        let pixels = std::mem::size_of_val(img.pixels.as_slice());
        // SAFETY: the initialized f32 slice is readable as `pixels` bytes.
        let src = unsafe { std::slice::from_raw_parts(img.pixels.as_ptr().cast(), pixels) };
        qkv.as_mut_slice()[..pixels].copy_from_slice(src);
        for t in (0..n).step_by(tile) {
            let rows = tile.min(n - t);
            g.op("nano_vision_ops", [qkv.addr, a, 0, 0], [0, width as u32, t as u32, 0], [3, rows as u32, 1]);
            project(g, &[self.patch], a, b, rows, packed);
            g.rms(b, self.pre, row(t), D as u32, rows);
        }
        for block in &self.blocks {
            // All keys and values must exist before processing the first query.
            for t in (0..n).step_by(tile) {
                let rows = tile.min(n - t);
                g.rms(row(t), block.ln1, b, D as u32, rows);
                project(g, &block.qkv, b, a, rows, packed);
                rotate(g, a, qkv.addr, n, width, t, rows);
            }
            for t in (0..n).step_by(tile) {
                let rows = tile.min(n - t);
                attend(g, qkv.addr, a, n, t, rows, xmx);
                project(g, &[block.out], a, b, rows, packed);
                residual(g, b, row(t), rows);
                g.rms(row(t), block.ln2, b, D as u32, rows);
                project(g, &block.gate_up, b, a, rows, packed);
                g.op("q4x_swiglu", [a, 0, b, 0], [6144, 0, 0, 0], [24, rows as u32, 1]);
                project(g, &[block.down], b, a, rows, packed);
                residual(g, a, row(t), rows);
            }
            // Bound the command buffer and timestamp query count for large images.
            g.sync();
        }
        let merged = n / 4;
        let output = g.vk.alloc(merged * TEXT * 4, "Pixtral features", true);
        g.rms(hidden.addr, self.norm, hidden.addr, D as u32, n);
        for t in (0..merged).step_by(tile) {
            let rows = tile.min(merged - t);
            g.op("nano_vision_ops", [hidden.addr, a, 0, 0], [2, width as u32, t as u32, 0], [8, rows as u32, 1]);
            project(g, &[self.merger], a, b, rows, packed);
            project(g, &self.projector[..1], b, a, rows, packed);
            g.op("nano_vision_ops", [a, a, 0, 0], [3, 0, 0, 0], [12, rows as u32, 1]);
            project(g, &self.projector[1..], a, output.addr + (t * TEXT * 4) as u64, rows, packed);
        }
        g.sync();
        let mut features = Vec::with_capacity((merged + height / 2 - 1) * TEXT);
        for stripe in output.as_f32_slice(merged * TEXT).chunks_exact(width / 2 * TEXT) {
            if !features.is_empty() {
                features.extend_from_slice(&self.img_break);
            }
            features.extend_from_slice(stripe);
        }
        features
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::{f32_to_fp16, fp16_to_f32};
    use crate::vk::VkBuffer;

    fn put(buf: &mut VkBuffer, i: usize, x: f32) {
        buf.as_mut_slice()[4 * i..4 * i + 4].copy_from_slice(&x.to_ne_bytes());
    }

    #[test]
    #[ignore = "requires a Vulkan device with subgroup16"]
    fn nano_vision_attention() {
        let vk = VkContext::init(false);
        let mut g = Graph::new(&vk, 1);
        // Rectangular grid, two KV tiles, partial final query tile. Leave the
        // first five queries out of the result, but not out of the key set.
        let (width, n, start) = (12, 72, 5);
        let mut x = vk.alloc(n * D * 3 * 4, "QKV", false);
        let packed = vk.alloc(n * D * 6, "rotated QKV", false);
        let out = vk.alloc((n - start) * D * 4, "attention", true);
        let k = |p: usize| if p >= 64 { 8.0 } else { (p % 5) as f32 - 2.0 };
        let v = |p: usize, h: usize| ((p * 17 + h) % 31) as f32 / 16.0 - 1.0;
        x.as_mut_slice().fill(0);
        for p in 0..n {
            for h in 0..16 {
                let base = p * 3 * D + h * 128;
                put(&mut x, base + 2, 4.0);
                put(&mut x, base + 66, 3.0);
                put(&mut x, base + D + 2, k(p));
                put(&mut x, base + D + 66, 2.0);
                put(&mut x, base + 2 * D + 101, v(p, h));
            }
        }
        rotate(&mut g, x.addr, packed.addr, n, width, 0, n);
        let round = |x| fp16_to_f32(f32_to_fp16(x));
        let pair = |x: f32, pos: usize, f: i32| {
            let angle = pos as f32 * 10000.0_f32.powf(-(f as f32) / 64.0);
            [round(x * angle.cos()), round(x * angle.sin())]
        };
        let dot = |a: [f32; 2], b: [f32; 2]| a[0] * b[0] + a[1] * b[1];
        for xmx in [false, true] {
            if xmx && !vk.has_coopmat {
                continue;
            }
            attend(&mut g, packed.addr, out.addr, n, start, n - start, xmx);
            g.sync();
            let got = out.as_f32_slice((n - start) * D);
            for t in start..n {
                let mut sums = [0.0; 16];
                let mut total = 0.0;
                for p in 0..n {
                    let row = dot(pair(4.0, t / width, 2), pair(k(p), p / width, 2));
                    let col = dot(pair(3.0, t % width, 3), pair(2.0, p % width, 3));
                    let weight = ((row + col) / 128.0_f32.sqrt()).exp();
                    total += weight;
                    for (h, sum) in sums.iter_mut().enumerate() {
                        *sum += weight * v(p, h);
                    }
                }
                for (h, sum) in sums.iter().enumerate() {
                    let actual = got[(t - start) * D + 128 * h + 101];
                    let expected = sum / total;
                    assert!((actual - expected).abs() < 0.001, "xmx={xmx} t={t} h={h}: {actual} vs {expected}");
                }
            }
        }
    }

    #[test]
    #[ignore = "requires a Vulkan device with subgroup16"]
    fn nano_vision_patch_order() {
        let vk = VkContext::init(false);
        let mut g = Graph::new(&vk, 1);
        let mut rgb = vk.alloc(56 * 28 * 3 * 4, "pixels", false);
        for i in 0..56 * 28 * 3 {
            put(&mut rgb, i, i as f32);
        }
        let mut w = vk.alloc(588 * D * 4, "conv weights", false);
        w.as_mut_slice().fill(0);
        // Select the bottom right pixel of each channel, including the tail
        // of the final partial K tile in the convolution.
        for c in 0..3 {
            put(&mut w, c * 588 + c * 196 + 195, 1.0);
        }
        let conv = GpuMat { q: w.addr, ty: T_F32, k: 588, m: D as u32, ..Default::default() };
        let cols = vk.alloc(8 * 588 * 4, "columns", false);
        let patches = vk.alloc(8 * D * 4, "patches", false);
        let merged = vk.alloc(8 * D * 4, "unfold", true);
        g.op("nano_vision_ops", [rgb.addr, cols.addr, 0, 0], [0, 4, 0, 0], [3, 8, 1]);
        project(&mut g, &[conv], cols.addr, patches.addr, 8, 0);
        g.op("nano_vision_ops", [patches.addr, merged.addr, 0, 0], [2, 4, 0, 0], [8, 2, 1]);
        g.sync();
        let got = merged.as_f32_slice(8 * D);
        for t in 0..2 {
            for c in 0..3 {
                for j in 0..4 {
                    let x = t * 28 + j % 2 * 14 + 13;
                    let y = j / 2 * 14 + 13;
                    assert_eq!(got[t * 4 * D + c * 4 + j], ((y * 56 + x) * 3 + c) as f32);
                }
            }
        }
    }
}
