//! Muse Glimmer 1.5 still-image processor, ViT-G/14 and projection into the text residual stream.
use std::io::{BufRead, Cursor, Seek};

use base64::{Engine as _, engine::general_purpose::STANDARD};
use image::{DynamicImage, ImageDecoder, ImageFormat, ImageReader, RgbImage, imageops};
use serde_json::Value;

use crate::die;
use crate::engine::{ToF16Push, XmxPush};
use crate::gguf::{GgufFile, GgufTensor, T_BF16, T_F32, T_Q4_1, T_Q8_0};
use crate::model::{Allocator, Chunk, GpuMat, dense_alloc, upload_mat};
use crate::nano::graph::Graph;

const PATCH: usize = 14;
const MERGED: usize = 2 * PATCH;
const MAX_TOKENS: usize = 4096;
const MARKER: &str = "<|patch|>";
const START: &str = "<|image_start|>";
const END: &str = "<|image_end|>";

pub(crate) struct Image(RgbImage);

impl Image {
    pub(crate) fn tokens(&self) -> usize {
        self.0.width() as usize / MERGED * (self.0.height() as usize / MERGED)
    }
}

/// The two boundary tokens use the text model's embedding table, not the projector.
pub(crate) fn expand(prompt: &str, images: &[Image]) -> Result<String, String> {
    let mut parts = prompt.split(MARKER);
    let extra: usize = images
        .iter()
        .map(|img| START.len() + (img.tokens() - 1) * MARKER.len() + END.len())
        .sum();
    let mut out = String::with_capacity(prompt.len() + extra);
    out.push_str(parts.next().unwrap());
    for img in images {
        let tail = parts.next().ok_or("more images than <|patch|> markers in prompt")?;
        out.push_str(START);
        for _ in 0..img.tokens() {
            out.push_str(MARKER);
        }
        out.push_str(END);
        out.push_str(tail);
    }
    if parts.next().is_some() {
        return Err("unmatched <|patch|> marker in prompt".into());
    }
    Ok(out)
}

/// Only CLI inputs may open files.
pub(crate) fn load(path: &str) -> Result<Image, String> {
    let reader = ImageReader::open(path)
        .and_then(|r| r.with_guessed_format())
        .map_err(|e| format!("cannot read image {path}: {e}"))?;
    decode(reader).map_err(|e| format!("invalid image {path}: {e}"))
}

pub(crate) fn parse(messages: &Value) -> Result<Vec<Image>, String> {
    let mut images = Vec::new();
    let mut remaining = 32 * 1024 * 1024 / (MERGED * MERGED);
    for message in messages.as_array().ok_or("expected an array of messages")? {
        let Some(parts) = message["content"].as_array() else {
            continue;
        };
        for part in parts {
            if !matches!(part["type"].as_str(), Some("image" | "input_image" | "image_url")) {
                continue;
            }
            let field = part.get("image_url").unwrap_or(&part["image"]);
            let url = field["url"]
                .as_str()
                .or_else(|| field.as_str())
                .ok_or("expected image_url.url")?;
            let img = data_url(url)?;
            remaining = remaining
                .checked_sub(img.tokens())
                .ok_or("combined resized images exceed 32 megapixels")?;
            images.push(img);
        }
    }
    Ok(images)
}

fn data_url(url: &str) -> Result<Image, String> {
    const EXPECTED: &str = "image_url must be a base64 PNG or JPEG data URL";
    let (header, data) = url.split_once(',').ok_or(EXPECTED)?;
    let format = if header.eq_ignore_ascii_case("data:image/png;base64") {
        ImageFormat::Png
    } else if header.eq_ignore_ascii_case("data:image/jpeg;base64")
        || header.eq_ignore_ascii_case("data:image/jpg;base64")
    {
        ImageFormat::Jpeg
    } else {
        return Err(EXPECTED.into());
    };
    if data.len() > 128 * 1024 * 1024 {
        return Err("base64 image exceeds 128 MiB".into());
    }
    let bytes = STANDARD
        .decode(data)
        .map_err(|e| format!("invalid image base64: {e}"))?;
    decode(ImageReader::with_format(Cursor::new(bytes), format))
}

fn decode(reader: ImageReader<impl BufRead + Seek>) -> Result<Image, String> {
    if !matches!(reader.format(), Some(ImageFormat::Png | ImageFormat::Jpeg)) {
        return Err("expected a PNG or JPEG image".into());
    }
    let decoder = reader.into_decoder().map_err(|e| format!("cannot open image: {e}"))?;
    let (w, h) = decoder.dimensions();
    if w == 0 || h == 0 || u64::from(w) * u64::from(h) > 64 * 1024 * 1024 {
        return Err("expected a nonempty image up to 64 megapixels".into());
    }
    let (width, height) = target_size(w, h);
    // Lanczos first allocates a source-width by target-height intermediate.
    if u64::from(w) * u64::from(height) > 64 * 1024 * 1024 {
        return Err("image resize intermediate exceeds 64 megapixels".into());
    }
    let rgb = DynamicImage::from_decoder(decoder)
        .map_err(|e| format!("cannot decode image: {e}"))?
        .into_rgb8();
    Ok(Image(if (w, h) == (width, height) {
        rgb
    } else {
        imageops::resize(&rgb, width, height, imageops::FilterType::Lanczos3)
    }))
}

// Match mtmd's muse_glimmer_grid_size: choose the floor/ceil pair with least
// aspect error and prefer the larger grid when both have the same aspect.
fn target_size(w: u32, h: u32) -> (u32, u32) {
    let mut cols = f64::from(w) / MERGED as f64;
    let mut rows = f64::from(h) / MERGED as f64;
    let ratio = cols / rows;
    if rows * cols > MAX_TOKENS as f64 {
        rows = (MAX_TOKENS as f64 / ratio).sqrt();
        cols = rows * ratio;
    }
    let target = f64::from(h) / f64::from(w);
    let mut best = (0, 0);
    let mut error = f64::INFINITY;
    for y in [rows.floor() as usize, rows.ceil() as usize] {
        for x in [cols.floor() as usize, cols.ceil() as usize] {
            if x == 0 || y == 0 || x * y > MAX_TOKENS {
                continue;
            }
            let delta = (y as f64 / x as f64 - target).abs();
            if delta < error || (delta == error && x * y > best.0 * best.1) {
                best = (x, y);
                error = delta;
            }
        }
    }
    // For extreme panoramas, even a single row or column can exceed the cap.
    if best == (0, 0) {
        best = if w > h { (MAX_TOKENS, 1) } else { (1, MAX_TOKENS) };
    }
    ((best.0 * MERGED) as u32, (best.1 * MERGED) as u32)
}

const D: usize = 1536;
const FF: usize = 8960;
const ADAPTER: usize = 4096;
const TEXT: usize = 6656;
const LAYERS: usize = 50;
const TILE: usize = 1024;

struct Norm {
    weight: u64,
    bias: u64,
}

impl Norm {
    fn apply(&self, g: &mut Graph, x: u64, y: u64, n: usize) {
        g.op(
            "glimmer_vision_norm",
            [x, self.weight, self.bias, y],
            [0; 4],
            [1, n as u32, 1],
        );
    }
}

struct Block {
    ln1: Norm,
    qkv: [GpuMat; 3],
    qkv_bias: u64,
    out: GpuMat,
    out_bias: u64,
    ln2: Norm,
    up: GpuMat,
    up_bias: u64,
    down: GpuMat,
    down_bias: u64,
}

pub(super) struct Vision {
    _weights: Vec<Chunk>,
    patch: GpuMat,
    position: u64,
    pre: Norm,
    blocks: Vec<Block>,
    post: Norm,
    projector: [GpuMat; 3],
}

struct Loader<'a> {
    file: &'a GgufFile,
    al: Allocator<'a>,
}

impl<'a> Loader<'a> {
    fn tensor(&self, name: &str, dims: [usize; 4], ty: u32) -> &'a GgufTensor {
        let t = self.file.tensor(name);
        if t.ne != dims.map(|d| d as i64) || t.ty != ty {
            die!("{name}: expected {dims:?} GGML type {ty}, got {:?} type {}", t.ne, t.ty);
        }
        t
    }

    fn vector(&mut self, name: &str, len: usize) -> u64 {
        let t = self.tensor(name, [len, 1, 1, 1], T_F32);
        self.al.upload_f32(self.file, t)
    }

    fn norm(&mut self, prefix: &str) -> Norm {
        Norm {
            weight: self.vector(&format!("{prefix}.weight"), D),
            bias: self.vector(&format!("{prefix}.bias"), D),
        }
    }

    fn matrix(&mut self, name: &str, k: usize, m: usize, ty: u32) -> GpuMat {
        let t = self.tensor(name, [k, m, 1, 1], ty);
        if ty != T_Q4_1 {
            return upload_mat(self.file, &[t], false, None, &mut self.al);
        }
        let (q, host) = self.al.alloc(t.nbytes);
        // SAFETY: the freshly allocated, mapped buffer is large enough for this tensor.
        unsafe { std::ptr::copy_nonoverlapping(self.file.tensor_data(t).as_ptr(), host, t.nbytes) };
        GpuMat {
            q,
            ty,
            k: k as u32,
            m: m as u32,
            blk_row: (k / 32) as u32,
            ..Default::default()
        }
    }

    fn block(&mut self, i: usize) -> Block {
        let name = |suffix: &str| format!("v.blk.{i}.{suffix}");
        let (qkv_bias, host) = self.al.alloc(3 * D * 4);
        for (j, part) in ["attn_q.bias", "attn_k.bias", "attn_v.bias"].iter().enumerate() {
            let bias = self.tensor(&name(part), [D, 1, 1, 1], T_F32);
            // SAFETY: each bias occupies exactly one of three disjoint D-float ranges.
            unsafe { std::ptr::copy_nonoverlapping(self.file.tensor_data(bias).as_ptr(), host.add(j * D * 4), D * 4) };
        }
        Block {
            ln1: self.norm(&name("ln1")),
            qkv: [
                self.matrix(&name("attn_q.weight"), D, D, T_Q4_1),
                self.matrix(&name("attn_k.weight"), D, D, T_Q4_1),
                self.matrix(&name("attn_v.weight"), D, D, T_Q8_0),
            ],
            qkv_bias,
            out: self.matrix(&name("attn_out.weight"), D, D, T_Q4_1),
            out_bias: self.vector(&name("attn_out.bias"), D),
            ln2: self.norm(&name("ln2")),
            up: self.matrix(&name("ffn_up.weight"), D, FF, T_Q4_1),
            up_bias: self.vector(&name("ffn_up.bias"), FF),
            down: self.matrix(&name("ffn_down.weight"), FF, D, T_Q8_0),
            down_bias: self.vector(&name("ffn_down.bias"), D),
        }
    }

    fn patch(&mut self) -> GpuMat {
        // A still frame is repeated along the temporal axis. Fold the two
        // Conv3d slabs once so each image needs only one patch projection.
        let [a, b] = ["v.patch_embd.weight", "v.patch_embd.weight.1"].map(|name| {
            let t = self.tensor(name, [PATCH, PATCH, 3, D], T_F32);
            self.file.tensor_data(t).as_chunks::<4>().0
        });
        let (q, host) = self.al.alloc(a.len() * 4);
        // SAFETY: alloc returns 256-byte-aligned writable storage for a.len() floats.
        let dst = unsafe { std::slice::from_raw_parts_mut(host.cast::<f32>(), a.len()) };
        for ((out, &x), &y) in dst.iter_mut().zip(a).zip(b) {
            *out = f32::from_le_bytes(x) + f32::from_le_bytes(y);
        }
        GpuMat {
            q,
            k: (PATCH * PATCH * 3) as u32,
            m: D as u32,
            ty: T_F32,
            ..Default::default()
        }
    }
}

// Same push layout as nano_vision_mm: used for f32 patch weights and the
// BF16 adapter on devices without cooperative matrices.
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

// Vision does not quantize activations to int8. Staging is independent of
// the language prefill batch, including for the final partial image tile.
fn project(g: &mut Graph, weights: &[GpuMat], x: u64, y: u64, rows: usize, packed: u64) {
    let n = rows as u32;
    let k = weights[0].k;
    let stride = weights.iter().map(|w| w.m).sum();
    let xmx = g.vk.has_coopmat && weights[0].ty != T_F32;
    if xmx {
        let p = ToF16Push {
            x,
            y: packed,
            n8: n * k / 8,
            pad: 0,
        };
        g.dispatch("to_f16", &p, [p.n8.div_ceil(256), 1, 1]);
    }
    let mut offset = 0;
    for w in weights {
        let p = XmxPush {
            wq: w.q,
            ws: w.s,
            x: if xmx { packed } else { x },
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
        if xmx {
            let name = match w.ty {
                T_Q4_1 => "glimmer_vision_mm_xmx",
                T_Q8_0 => "mm_dense_Q8_0",
                T_BF16 => "mm_dense_BF16",
                _ => unreachable!(),
            };
            g.launch(name, 0, 8, &p, [n.div_ceil(128), w.m / 64, 1]);
        } else if matches!(w.ty, T_Q4_1 | T_Q8_0) {
            g.dispatch("glimmer_vision_mm", &p, [n.div_ceil(32), w.m / 32, 1]);
        } else {
            let p = MmPush {
                w: w.q,
                x,
                y,
                k,
                m: w.m,
                n,
                ty: w.ty,
                stride,
                offset,
            };
            g.dispatch("nano_vision_mm", &p, [n.div_ceil(32), w.m / 32, 1]);
        }
        offset += w.m;
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct AttnPush {
    qkv: u64,
    y: u64,
    n: u32,
    width: u32,
    start: u32,
    rows: u32,
}

fn attend(g: &mut Graph, qkv: u64, y: u64, n: usize, width: usize, start: usize, rows: usize) {
    let p = AttnPush {
        qkv,
        y,
        n: n as u32,
        width: width as u32,
        start: start as u32,
        rows: rows as u32,
    };
    if g.vk.has_coopmat {
        let groups = if width > 32 {
            let stripe = |p: usize| p / width * width.div_ceil(32) + p % width / 32;
            stripe(start + rows - 1) - stripe(start) + 1
        } else {
            rows.div_ceil(32)
        };
        g.launch("glimmer_vision_attn_xmx", 0, 8, &p, [16, groups as u32, 1]);
    } else {
        g.dispatch("glimmer_vision_attn", &p, [16, rows.div_ceil(8) as u32, 1]);
    }
}

fn residual(g: &mut Graph, x: u64, bias: u64, hidden: u64, rows: usize) {
    g.op(
        "glimmer_vision_ops",
        [x, hidden, bias, 0],
        [3, 0, 0, 0],
        [2, rows as u32, 1],
    );
}

fn gelu(g: &mut Graph, x: u64, bias: u64, width: usize, rows: usize) {
    g.op(
        "glimmer_vision_ops",
        [x, 0, bias, 0],
        [4, width as u32, 0, 0],
        [(width / 256) as u32, rows as u32, 1],
    );
}

impl Vision {
    pub(super) fn new(g: &mut Graph, path: &str) -> Self {
        let file = GgufFile::open(path);
        if file.get_str("clip.vision.projector_type") != "muse-glimmer-1.5"
            || !file.get_bool_or("clip.use_gelu", false)
            || file.get_float("clip.vision.attention.layer_norm_epsilon") as f32 != 1e-5
        {
            die!("{path}: incompatible Muse Glimmer 1.5 projector");
        }
        for (key, expected) in [
            ("projection_dim", TEXT),
            ("patch_size", PATCH),
            ("embedding_length", D),
            ("feed_forward_length", FF),
            ("block_count", LAYERS),
            ("attention.head_count", 16),
            ("spatial_merge_size", 2),
        ] {
            if file.get_int(&format!("clip.vision.{key}")) != expected as i64 {
                die!("{path}: Glimmer vision requires {key}={expected}");
            }
        }
        let mut weights = Vec::new();
        let mut bytes = 0;
        let mut loader = Loader {
            file: &file,
            al: dense_alloc(&g.vk, &mut weights, &mut bytes),
        };
        // Four Q4_1 matrices, two Q8_0 matrices and all affine vectors fit
        // one allocation per layer without the dense allocator's tail slack.
        loader.al.min_chunk = (3 * D + FF) * D / 32 * 20 + (D + FF) * D / 32 * 34 + (9 * D + FF) * 4;
        let blocks = (0..LAYERS).map(|i| loader.block(i)).collect();
        loader.al.min_chunk = (PATCH * PATCH * 3 + 32 * 32 + 4) * D * 4;
        let patch = loader.patch();
        let pos = loader.tensor("v.position_embd.weight", [D, 1024, 1, 1], T_F32);
        let position = loader.al.upload_f32(&file, pos);
        let pre = loader.norm("v.pre_ln");
        let post = loader.norm("v.post_ln");
        let projector = [
            loader.matrix("mm.0.weight", D * 4, ADAPTER, T_BF16),
            loader.matrix("mm.1.weight", ADAPTER, ADAPTER, T_BF16),
            loader.matrix("mm.2.weight", ADAPTER, TEXT, T_BF16),
        ];
        Self {
            _weights: weights,
            patch,
            position,
            pre,
            blocks,
            post,
            projector,
        }
    }

    /// One raw text-width row per merged patch. The target applies its own
    /// unweighted embedding RMSNorm after substituting these rows for 200092.
    pub(super) fn encode(&mut self, g: &mut Graph, images: &[Image]) -> Vec<f32> {
        let Some(max_tokens) = images.iter().map(Image::tokens).max() else {
            return Vec::new();
        };
        let mut features = Vec::with_capacity(images.iter().map(Image::tokens).sum::<usize>() * TEXT);
        let max_n = max_tokens * 4;
        let tile = TILE.min(max_n);
        let hidden = g.vk.alloc(max_n * D * 4, "Glimmer vision residual", false);
        let mut qkv = g.vk.alloc(max_n * D * 6, "Glimmer vision QKV", false);
        let output = g.vk.alloc(max_tokens * TEXT * 4, "Glimmer image embeddings", true);
        let packed_bytes = if g.vk.has_coopmat { tile * FF * 2 } else { 0 };
        let scratch =
            g.vk.alloc(tile * (FF + ADAPTER) * 4 + packed_bytes, "Glimmer vision tile", false);
        let a = scratch.addr;
        let b = a + (tile * FF * 4) as u64;
        let packed = b + (tile * ADAPTER * 4) as u64;
        let row = |t: usize| hidden.addr + (t * D * 4) as u64;
        for image in images {
            let width = image.0.width() as usize / PATCH;
            let merged = image.tokens();
            let n = merged * 4;
            // Pixels are dead before the first block reuses the buffer for QKV.
            let pixels = image.0.as_raw();
            qkv.as_mut_slice()[..pixels.len()].copy_from_slice(pixels);
            for t in (0..n).step_by(tile) {
                let rows = tile.min(n - t);
                let shape = [0, width as u32, n as u32, t as u32];
                g.op("glimmer_vision_ops", [qkv.addr, a, 0, 0], shape, [3, rows as u32, 1]);
                project(g, &[self.patch], a, row(t), rows, packed);
            }
            let shape = [1, width as u32, n as u32, 0];
            g.op(
                "glimmer_vision_ops",
                [hidden.addr, self.position, 0, 0],
                shape,
                [2, n as u32, 1],
            );
            self.pre.apply(g, hidden.addr, hidden.addr, n);
            for (i, block) in self.blocks.iter().enumerate() {
                let global = (i + 1) % 4 == 0 || i + 1 == LAYERS;
                for t in (0..n).step_by(tile) {
                    let rows = tile.min(n - t);
                    block.ln1.apply(g, row(t), b, rows);
                    project(g, &block.qkv, b, a, rows, packed);
                    let shape = [2, width as u32, n as u32, t as u32];
                    g.op(
                        "glimmer_vision_ops",
                        [a, qkv.addr, block.qkv_bias, 0],
                        shape,
                        [3, rows as u32, 1],
                    );
                }
                for t in (0..n).step_by(tile) {
                    let rows = tile.min(n - t);
                    attend(g, qkv.addr, a, n, if global { 0 } else { width }, t, rows);
                    project(g, &[block.out], a, b, rows, packed);
                    residual(g, b, block.out_bias, row(t), rows);
                    block.ln2.apply(g, row(t), b, rows);
                    project(g, &[block.up], b, a, rows, packed);
                    gelu(g, a, block.up_bias, FF, rows);
                    project(g, &[block.down], a, b, rows, packed);
                    residual(g, b, block.down_bias, row(t), rows);
                }
                g.sync();
            }
            self.post.apply(g, hidden.addr, hidden.addr, n);
            for t in (0..merged).step_by(tile) {
                let rows = tile.min(merged - t);
                let shape = [5, width as u32, n as u32, t as u32];
                g.op("glimmer_vision_ops", [hidden.addr, a, 0, 0], shape, [6, rows as u32, 1]);
                project(g, &self.projector[..1], a, b, rows, packed);
                gelu(g, b, 0, ADAPTER, rows);
                project(g, &self.projector[1..2], b, a, rows, packed);
                gelu(g, a, 0, ADAPTER, rows);
                project(
                    g,
                    &self.projector[2..],
                    a,
                    output.addr + (t * TEXT * 4) as u64,
                    rows,
                    packed,
                );
            }
            g.sync();
            features.extend_from_slice(output.as_f32_slice(merged * TEXT));
        }
        features
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{ImageEncoder, codecs::png::PngEncoder};
    use serde_json::json;

    #[test]
    fn fits_merged_grid_without_padding() {
        assert_eq!(target_size(1, 1), (28, 28));
        assert_eq!(target_size(57, 57), (84, 84));
        assert_eq!(target_size(4000, 4000), (1792, 1792));
        assert_eq!(target_size(4096, 1024), (3584, 896));
        assert_eq!(target_size(1, 500_000), (28, 4096 * 28));
    }

    #[test]
    fn interleaves_image_rows_and_text_tokens() {
        let png = |width| {
            let mut bytes = Vec::new();
            let rgb = RgbImage::new(width, 28);
            PngEncoder::new(&mut bytes)
                .write_image(rgb.as_raw(), width, 28, image::ColorType::Rgb8.into())
                .unwrap();
            format!("data:image/png;base64,{}", STANDARD.encode(bytes))
        };
        let images = parse(&json!([{"role":"user", "content":[
            {"type":"input_image", "image_url":png(28)},
            {"type":"text", "text":"vs"},
            {"type":"image_url", "image_url":{"url":png(56)}}
        ]}]))
        .unwrap();
        assert_eq!(
            expand("<|patch|>vs<|patch|>", &images).unwrap(),
            "<|image_start|><|patch|><|image_end|>vs<|image_start|><|patch|><|patch|><|image_end|>"
        );
        assert!(expand("<|patch|>", &images).is_err());
        assert!(expand("<|patch|>", &[]).is_err());
    }

    #[test]
    fn rejects_remote_and_local_server_urls() {
        for url in [
            "file:///tmp/x.png",
            "https://example.org/a.jpg",
            "data:image/png;base64,?",
            "data:image/jpeg;base64,YQ==",
        ] {
            let messages = json!([{"role":"user", "content":[{"type":"image_url", "image_url":{"url":url}}]}]);
            assert!(parse(&messages).is_err());
        }
    }

    #[test]
    #[ignore = "requires a Vulkan device with subgroup16"]
    fn attention_clips_partial_windows_across_tile_boundary() {
        use crate::util::f32_to_fp16;
        use crate::vk::VkContext;

        let vk = VkContext::init(false);
        let mut g = Graph::new(&vk, 1);
        let width = 34;
        let n = width * width;
        let mut qkv = vk.alloc(n * D * 6, "vision window input", false);
        let out = vk.alloc((n - TILE) * D * 4, "vision window result", true);
        // Zero Q and K give a uniform distribution. Each window has its own
        // constant V, so leaking into a neighboring window changes the mean.
        let value = |p: usize| (1 + p % width / 32 + 2 * (p / width / 32)) as f32;
        let bytes = qkv.as_mut_slice();
        bytes.fill(0);
        for p in 0..n {
            let offset = (2 * n * D + p * 96) * 2;
            bytes[offset..offset + 2].copy_from_slice(&f32_to_fp16(value(p)).to_ne_bytes());
        }
        attend(&mut g, qkv.addr, out.addr, n, width, TILE, n - TILE);
        g.sync();
        for (i, row) in out.as_f32_slice((n - TILE) * D).chunks_exact(D).enumerate() {
            assert_eq!(row[0], value(TILE + i));
        }
        attend(&mut g, qkv.addr, out.addr, n, 0, TILE, n - TILE);
        g.sync();
        let global = (0..n).map(value).sum::<f32>() / n as f32;
        for row in out.as_f32_slice((n - TILE) * D).chunks_exact(D) {
            assert!((row[0] - global).abs() < 1e-5);
        }
    }
}
