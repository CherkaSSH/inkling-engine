//! Meta's INT4 GGUF: local RoPE on three layers, then one global NoPE layer.
use super::{
    Branch, Options,
    draft::Draft,
    int8,
    vision::{Image, Vision},
};
use crate::die;
use crate::gguf::{GgufFile, GgufTensor, T_F32, T_Q4_K, row_bytes};
use crate::model::{Chunk, GpuMat, dense_alloc, dequant_row, upload_mat};
use crate::nano::graph::Graph;
use crate::vk::{VkBuffer, VkContext};
use std::sync::Arc;

pub(super) const H: usize = 6656;
pub(super) const VOCAB: usize = 202048;
const FF: usize = 19968;
const WINDOW: usize = 2048;
const QKV: usize = 4096 + 2 * 256 + 4096;
const TAPS: [usize; 5] = [2, 14, 26, 38, 50];
const PART_ROWS: usize = 1024;

struct Layer {
    qkvg: GpuMat,
    out: GpuMat,
    gu: GpuMat,
    down: GpuMat,
    attn: u64,
    post_attn: u64,
    ffn: u64,
    post_ffn: u64,
    qn: u64,
    kn: u64,
    kv: VkBuffer,
    cells: usize,
    local: bool,
    packed: bool,
}

pub(super) struct Engine {
    pub opt: Options,
    pub g: Graph,
    _weights: Vec<Chunk>,
    file: GgufFile,
    embedding: GgufTensor,
    head: GpuMat,
    norm: u64,
    layers: Vec<Layer>,
    residual: VkBuffer,
    input: VkBuffer,
    scratch: VkBuffer,
    proj: VkBuffer,
    partials: VkBuffer,
    logits: VkBuffer,
    taps: Option<VkBuffer>,
    draft: Option<Draft>,
    mask: Vec<f32>,
    anchor: Vec<f32>,
    vision: Option<Vision>,
}

fn tensor<'a>(f: &'a GgufFile, name: &str, k: usize, m: usize, ty: u32) -> &'a GgufTensor {
    let t = f.tensor(name);
    if t.ne != [k as i64, m as i64, 1, 1] || t.ty != ty {
        die!(
            "Glimmer: unexpected tensor {name}: {:?} type {} (expected {k}x{m} type {ty})",
            t.ne,
            t.ty
        );
    }
    t
}

pub(super) fn validate(f: &GgufFile) {
    for (key, value) in [
        ("block_count", 52),
        ("embedding_length", H),
        ("feed_forward_length", FF),
        ("attention.head_count", 32),
        ("attention.head_count_kv", 2),
        ("attention.key_length", 128),
        ("attention.value_length", 128),
        ("attention.sliding_window", WINDOW),
        ("vocab_size", VOCAB),
    ] {
        if f.get_int(&format!("muse-glimmer.{key}")) != value as i64 {
            die!("Glimmer 1.5 30B requires {key}={value}");
        }
    }
    let pattern = f.get_bool_arr("muse-glimmer.attention.sliding_window_pattern");
    if pattern.len() != 52
        || pattern.iter().enumerate().any(|(i, &local)| local != (i % 4 != 3))
        || f.get_float("muse-glimmer.rope.freq_base_swa") != 500000.0
        || f.get_float("muse-glimmer.attention.layer_norm_rms_epsilon") as f32 != 1e-5
        || f.get_float("muse-glimmer.final_logit_softcapping") != 20.0
        || (f.get_float("muse-glimmer.logit_scale") - 1.0 / 26.0f64.sqrt()).abs() > 1e-7
    {
        die!("unsupported Glimmer attention or output configuration");
    }
    tensor(f, "token_embd.weight", H, VOCAB, T_Q4_K);
}

fn embed(file: &GgufFile, emb: &GgufTensor, id: i32, out: &mut [f32]) {
    let rb = row_bytes(emb.ty, H as i64);
    let off = id as usize * rb;
    dequant_row(emb.ty, &file.tensor_data(emb)[off..off + rb], out, H);
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Prep([u64; 5], [u32; 6]);

#[repr(C)]
#[derive(Clone, Copy)]
struct Logits(u64, u64, f32, f32);

#[derive(Clone, Copy)]
#[repr(C)]
struct Attention {
    x: u64,
    k: u64,
    v: u64,
    partials: u64,
    y: u64,
    pos: u32,
    cells: u32,
    window: u32,
    n: u32,
    splits: u32,
    fork: u32,
    split: u32,
    pad: u32,
}

impl Engine {
    pub fn load(file: GgufFile, vk: Arc<VkContext>, opt: Options) -> Self {
        let n = opt.batch;
        let bytes =
            13 * opt.ctx * if opt.mixed { 320 } else { 1024 } + 39 * opt.ctx.min(WINDOW + n + opt.rewind) * 1024;
        let wbytes = file.map_size - file.tensor("token_embd.weight").nbytes;
        let wbytes = if opt.int8 { wbytes * 136 / 144 } else { wbytes };
        let need = wbytes
            + bytes
            + (128 << 20)
            + n * (H + FF + 2 * FF + H) * 4
            + if opt.dflash.is_some() {
                (2 << 30) + n * 5 * H * 6
            } else {
                n * FF * 2
            }
            + if opt.mmproj.is_some() { 2304 << 20 } else { 0 };
        let available = crate::qwen4::engine::mem_available().unwrap_or(vk.heap_bytes);
        let cap = opt
            .mem
            .unwrap_or(24 << 30)
            .min(vk.heap_bytes)
            .min(available.saturating_sub(1 << 30));
        if need > cap {
            die!(
                "Glimmer needs about {:.2} GiB, {:.2} GiB available. Reduce -c or use --kv mixed or --draft 0",
                need as f64 / 1073741824.,
                cap as f64 / 1073741824.
            );
        }
        if opt.int8 && (!vk.has_coopmat || !vk.device_name.contains("Intel")) {
            die!("Glimmer --int8 requires Intel XMX with Mesa ANV");
        }
        let mut g = Graph::with_width(&vk, n.max(16), if opt.dflash.is_some() { 5 * H } else { FF });
        let mut pool = Vec::new();
        let mut bytes = 0;
        let mut al = dense_alloc(&vk, &mut pool, &mut bytes);
        let embedding = file.tensor("token_embd.weight").clone();
        al.min_chunk = H * 4;
        let norm = al.upload_f32(&file, tensor(&file, "output_norm.weight", H, 1, T_F32));
        let mut layers = Vec::with_capacity(52);
        for i in 0..52 {
            let local = i % 4 != 3;
            let packed = !local && opt.mixed;
            let cells = if local {
                opt.ctx.min(WINDOW + n + opt.rewind)
            } else {
                opt.ctx
            };
            let kv = vk.alloc(cells * 4 * if packed { 80 } else { 256 }, "Glimmer KV", false);
            let weight = |key: &str, k, m, ty| tensor(&file, &format!("blk.{i}.{key}.weight"), k, m, ty);
            // Exactly one allocation per layer. Concatenation lets Q/K/V/gate
            // and the SwiGLU pair share both a conversion and a dispatch.
            let parts = |key: &str, m| weight(key, H, m, T_Q4_K);
            let attn_out = weight("attn_output", 4096, H, T_Q4_K);
            let down = weight("ffn_down", FF, H, T_Q4_K);
            let qkvg = [
                parts("attn_q", 4096),
                parts("attn_k", 256),
                parts("attn_v", 256),
                parts("attn_gate", 4096),
            ];
            let gu = [parts("ffn_gate", FF), parts("ffn_up", FF)];
            let mat_bytes = qkvg.iter().chain(&gu).map(|t| t.nbytes).sum::<usize>()
                + attn_out.nbytes
                + down.nbytes;
            al.min_chunk = if opt.int8 {
                mat_bytes * 136 / 144 + 4096
            } else {
                mat_bytes
            } + (4 * H + 256) * 4;
            let mut mat = |p: &[&GgufTensor]| {
                if opt.int8 {
                    int8::upload(&file, p, &mut al)
                } else {
                    upload_mat(&file, p, false, None, &mut al)
                }
            };
            let qkvg = mat(&qkvg);
            let out = mat(&[attn_out]);
            let gu = mat(&gu);
            let down = mat(&[down]);
            let mut norm = |key, k| al.upload_f32(&file, weight(key, k, 1, T_F32));
            layers.push(Layer {
                qkvg,
                out,
                gu,
                down,
                attn: norm("attn_norm", H),
                post_attn: norm("post_attention_norm", H),
                ffn: norm("ffn_norm", H),
                post_ffn: norm("post_ffw_norm", H),
                qn: norm("attn_q_norm", 128),
                kn: norm("attn_k_norm", 128),
                kv,
                cells,
                local,
                packed,
            });
        }
        let head_t = tensor(&file, "output.weight", H, VOCAB, T_Q4_K);
        let head = if opt.int8 {
            int8::upload(&file, &[head_t], &mut al)
        } else {
            upload_mat(&file, &[head_t], false, None, &mut al)
        };
        file.drop_page_cache(Some((embedding.file_offset, embedding.nbytes)));
        let draft = opt.dflash.as_ref().map(|p| Draft::new(&mut g, p, n, &opt));
        let taps = draft
            .as_ref()
            .map(|_| vk.alloc(n * 5 * H * 4, "Glimmer draft features", false));
        let mut mask = vec![];
        let mut anchor = vec![];
        if draft.is_some() {
            mask.resize(H, 0.0);
            anchor.resize(H, 0.0);
            embed(&file, &embedding, 201818, &mut mask);
        }
        let vision = opt.mmproj.as_ref().map(|p| Vision::new(&mut g, p));
        let rows = opt.draft + 1;
        let e = Self {
            g,
            opt,
            _weights: pool,
            file,
            embedding,
            head,
            norm,
            layers,
            residual: vk.alloc(n * H * 4, "Glimmer residual", false),
            input: vk.alloc(n * FF * 4, "Glimmer activations", false),
            scratch: vk.alloc((n * 2 * FF).max(rows * VOCAB) * 4, "Glimmer projections", false),
            proj: vk.alloc(n * H * 4, "Glimmer sublayer", false),
            partials: vk.alloc(PART_ROWS * 32 * 132 * 4, "Glimmer attention splits", false),
            logits: vk.alloc(rows * VOCAB * 4, "Glimmer logits", true),
            taps,
            draft,
            mask,
            anchor,
            vision,
        };
        eprintln!(
            "Glimmer 1.5: {:.2} GiB GPU, context {}, batch {}, DFlash-2 {}",
            vk.allocated() as f64 / 1073741824.,
            e.opt.ctx,
            n,
            e.draft.is_some()
        );
        e
    }

    pub fn images(&mut self, images: &[Image]) -> Vec<f32> {
        if images.is_empty() {
            return vec![];
        }
        self.vision
            .as_mut()
            .expect("validated --mmproj")
            .encode(&mut self.g, images)
    }

    pub fn propose(&mut self, id: i32, pos: usize, limit: usize, out: &mut Vec<i32>) -> Branch {
        let d = self.draft.as_mut().expect("neural draft enabled");
        embed(&self.file, &self.embedding, id, &mut self.anchor);
        d.propose(&mut self.g, self.head, id, &self.anchor, &self.mask, pos, limit, out)
    }

    /// The second branch is never longer than the first, so the source and
    /// destination are disjoint, including across a local ring boundary.
    pub fn move_branch(&mut self, pos: usize, branch: Branch, count: usize) {
        assert!(branch.fork + count <= branch.split);
        let mut regions = Vec::with_capacity(count * 2);
        self.g.copy_batch(|copy| {
            for l in &self.layers {
                let row = if l.packed { 160 } else { 512 };
                regions.clear();
                for i in 0..count {
                    let src = (pos + branch.split + i) % l.cells;
                    let dst = (pos + branch.fork + i) % l.cells;
                    for base in [0, l.cells] {
                        regions.push(ash::vk::BufferCopy {
                            src_offset: ((base + src) * row) as u64,
                            dst_offset: ((base + dst) * row) as u64,
                            size: row as u64,
                        });
                    }
                }
                copy(&l.kv, &l.kv, &regions);
            }
            let taps = self.taps.as_ref().expect("DFlash features");
            let row = H * 5 * 4;
            copy(
                taps,
                taps,
                &[ash::vk::BufferCopy {
                    src_offset: (branch.split * row) as u64,
                    dst_offset: (branch.fork * row) as u64,
                    size: (count * row) as u64,
                }],
            );
        });
    }

    // Only committed target rows enter the drafter. Queue the work with its
    // next consumer, before any subsequent forward overwrites the tap buffer.
    pub fn inject(&mut self, pos: usize, n: usize) {
        if let (Some(d), Some(t)) = (&mut self.draft, &self.taps) {
            d.inject(&mut self.g, t.addr, pos, n);
        }
    }

    pub fn logits(&self, n: usize) -> &[f32] {
        self.logits.as_f32_slice(n * VOCAB)
    }

    /// `rows` is zero for intermediate prefill, one for the prompt boundary,
    /// or the entire verify batch. Only those rows need the final FFN and head.
    pub fn forward(&mut self, ids: &[i32], pos: usize, rows: usize, images: &mut &[f32], inject: bool, branch: Branch) {
        let n = ids.len();
        assert!(n > 0 && n <= self.opt.batch && pos + n <= self.opt.ctx && rows <= n && rows <= self.opt.draft + 1);
        let bytes = &mut self.residual.as_mut_slice()[..n * H * 4];
        // SAFETY: mapped Vulkan storage is aligned for f32; each row is fully overwritten before dispatch.
        let dst = unsafe { std::slice::from_raw_parts_mut(bytes.as_mut_ptr().cast::<f32>(), n * H) };
        for (&id, row) in ids.iter().zip(dst.chunks_exact_mut(H)) {
            if id == 200092 && !images.is_empty() {
                row.copy_from_slice(&images[..H]);
                *images = &images[H..];
            } else {
                embed(&self.file, &self.embedding, id, row);
            }
        }
        let g = &mut self.g;
        let (r, x, buf, y) = (self.residual.addr, self.input.addr, self.scratch.addr, self.proj.addr);
        let project = |g: &mut Graph, w, src, dst, count| {
            if self.opt.int8 {
                int8::project(g, w, src, dst, count, false);
            } else {
                g.project(w, src, dst, count);
            }
        };
        let mut cur_q = if self.opt.int8 {
            int8::norm_quant(g, r, r, 0, self.layers[0].attn, 0, n)
        } else {
            g.dispatch("glimmer_norm", &[r, r, 0, self.layers[0].attn, x, 0], [n as u32, 1, 1]);
            (0, 0)
        };
        for (i, l) in self.layers.iter().enumerate() {
            let last = i + 1 == self.layers.len();
            let window = if l.local { WINDOW as u32 } else { 0 };
            let k = l.kv.addr;
            let v = k + (l.cells * 2 * if l.packed { 80 } else { 256 }) as u64;
            if self.opt.int8 {
                int8::project_packed(g, l.qkvg, cur_q.0, cur_q.1, buf, n);
            } else {
                project(g, l.qkvg, x, buf, n);
            }
            let prep = Prep(
                [buf, k, v, l.qn, l.kn],
                [
                    pos as u32,
                    l.cells as u32,
                    window,
                    branch.fork as u32,
                    branch.split as u32,
                    0,
                ],
            );
            g.dispatch(
                if l.packed {
                    "glimmer_prep_q4"
                } else {
                    "glimmer_prep_f16"
                },
                &prep,
                [34, n as u32, 1],
            );
            if last && rows == 0 {
                break;
            }
            let count = if last { rows } else { n };
            let skip = n - count;
            let res = r + (skip * H * 4) as u64;
            let xmx = g.vk.has_coopmat;
            let keys = (pos + n).min(l.cells);
            let splits = keys
                .div_ceil(if xmx { 128 } else { 64 })
                .clamp(1, (PART_ROWS / count).min(256));
            let pc = Attention {
                x: buf + (skip * QKV * 4) as u64,
                k,
                v,
                partials: self.partials.addr,
                y: x,
                pos: (pos + skip) as u32,
                cells: l.cells as u32,
                window,
                n: count as u32,
                splits: splits as u32,
                fork: branch.fork as u32,
                split: branch.split as u32,
                pad: 0,
            };
            let name = match (l.packed, xmx) {
                (true, true) => "glimmer_attn_q4_xmx",
                (false, true) => "glimmer_attn_f16_xmx",
                (true, false) => "glimmer_attn_q4",
                (false, false) => "glimmer_attn_f16",
            };
            g.launch(
                name,
                0,
                if xmx { 8 } else { 16 },
                &pc,
                [if xmx { 2 } else { 32 }, pc.n, pc.splits],
            );
            g.dispatch("glimmer_merge", &pc, [32, pc.n, 1]);
            project(g, l.out, x, y, count);
            if self.opt.int8 {
                let (q, qrows) = int8::norm_quant(g, y, res, l.post_attn, l.ffn, 0, count);
                int8::project_packed(g, l.gu, q, qrows, buf, count);
                int8::project(g, l.down, buf, y, count, true);
            } else {
                g.dispatch("glimmer_norm", &[y, res, l.post_attn, l.ffn, x, 0], [pc.n, 1, 1]);
                project(g, l.gu, x, buf, count);
                g.swiglu_down(l.down, buf, x, y, count);
            }
            let tap = self
                .taps
                .as_ref()
                .filter(|_| inject)
                .and_then(|b| {
                    TAPS.iter()
                        .position(|&layer| layer == i + 1)
                        .map(|j| b.addr + (j * H * 4) as u64)
                })
                .unwrap_or(0);
            let next = if last { self.norm } else { self.layers[i + 1].attn };
            if self.opt.int8 {
                cur_q = int8::norm_quant(g, y, res, l.post_ffn, next, tap, count);
            } else {
                g.dispatch("glimmer_norm", &[y, res, l.post_ffn, next, x, tap], [pc.n, 1, 1]);
            }
        }
        if rows > 0 {
            if self.opt.int8 {
                int8::project_packed(g, self.head, cur_q.0, cur_q.1, buf, rows);
            } else {
                project(g, self.head, x, buf, rows);
            }
            g.dispatch(
                "glimmer_logits",
                &Logits(buf, self.logits.addr, 0.19611613, 20.),
                [VOCAB.div_ceil(256) as u32, rows as u32, 1],
            );
        }
        g.sync();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires a Vulkan device with subgroup16"]
    fn sibling_rows_reuse_depth_without_reading_each_other() {
        let vk = VkContext::init(false);
        let mut g = Graph::new(&vk, 1);
        // Physical: anchor, A, B, A', B'. The paths have identical data;
        // failing to rewind RoPE or mask the other path changes the result.
        let mut x = vk.alloc(5 * QKV * 4, "branches", false);
        let kv = vk.alloc(5 * 1024, "ring", false);
        let temp = vk.alloc(5 * 32 * 132 * 4, "splits", false);
        let y = vk.alloc(5 * 4096 * 4, "attention", true);
        let mut norm = vk.alloc(128 * 4, "norm", false);
        for b in norm.as_mut_slice().chunks_exact_mut(4) {
            b.copy_from_slice(&0.25f32.to_ne_bytes());
        }
        for (r, depth) in [0, 1, 2, 1, 2].into_iter().enumerate() {
            for (i, b) in x.as_mut_slice()[r * QKV * 4..(r + 1) * QKV * 4]
                .chunks_exact_mut(4)
                .enumerate()
            {
                let v = match i {
                    0..4352 if i % 128 == 0 => 1.0,
                    4352..4608 => (1 + depth * depth) as f32,
                    _ => 0.0,
                };
                b.copy_from_slice(&v.to_ne_bytes());
            }
        }
        let prep = Prep(
            [x.addr, kv.addr, kv.addr + 2560, norm.addr, norm.addr],
            [0, 5, 5, 1, 3, 0],
        );
        g.dispatch("glimmer_prep_f16", &prep, [34, 5, 1]);
        let pc = Attention {
            x: x.addr,
            k: kv.addr,
            v: kv.addr + 2560,
            partials: temp.addr,
            y: y.addr,
            pos: 0,
            cells: 5,
            window: 5,
            n: 5,
            splits: 1,
            fork: 1,
            split: 3,
            pad: 0,
        };
        g.dispatch("glimmer_attn_f16", &pc, [32, 5, 1]);
        g.dispatch("glimmer_merge", &pc, [32, 5, 1]);
        g.sync();
        let out = y.as_f32_slice(5 * 4096);
        assert!(out[4096] > out[0] && out[8192] > out[4096]);
        assert_eq!(&out[4096..12288], &out[12288..]);
    }

    #[test]
    #[ignore = "requires a Vulkan device with subgroup16"]
    fn grouped_attention_respects_causality_and_wraparound() {
        let vk = VkContext::init(false);
        let mut g = Graph::new(&vk, 1);
        // Include a partial XMX tile, two KV heads, ring wrap and split
        // reduction. Alternating signed keys give nonuniform probabilities.
        const N: usize = 147;
        let mut input = vk.alloc(N * QKV * 4, "qkvg", false);
        let mut norm = vk.alloc(128 * 4, "head weights", false);
        let kv = vk.alloc(N * 1024, "kv", false);
        let partials = vk.alloc(32 * 132 * 3 * 4, "splits", false);
        let out = vk.alloc(4096 * 4, "result", true);
        let fill =
            |b: &mut VkBuffer, i: usize, x: f32| b.as_mut_slice()[4 * i..4 * i + 4].copy_from_slice(&x.to_ne_bytes());
        for i in 0..128 {
            fill(&mut norm, i, 0.25);
        }
        let mut data = vec![0.0f32; N * QKV];
        for (t, row) in data.chunks_exact_mut(QKV).enumerate() {
            for h in 0..32 {
                row[h * 128] = if h % 2 == 0 { 1. } else { -1. };
            }
            for h in 0..2 {
                row[4096 + h * 128] = if t % 3 == 0 { 1. } else { -1. };
                for j in 0..128 {
                    row[4352 + h * 128 + j] = (t + h * 100 + j % 2) as f32;
                }
            }
        }
        let k = kv.addr;
        let v = k + (N * 512) as u64;
        for (packed, window) in [(false, 0u32), (true, 0), (false, 69)] {
            let tag = if packed { "q4" } else { "f16" };
            let pos = if window > 0 { N } else { 0 };
            for (i, &x) in data.iter().enumerate() {
                fill(&mut input, i, x);
            }
            let prep = Prep(
                [input.addr, k, v, norm.addr, norm.addr],
                [pos as u32, N as u32, window, 0, 0, 0],
            );
            g.dispatch(&format!("glimmer_prep_{tag}"), &prep, [34, N as u32, 1]);
            for xmx in [false, true] {
                if xmx && !vk.has_coopmat {
                    continue;
                }
                let t = N - 4;
                // For local attention, use the very last row: earlier positions
                // would require pre-ring keys for the first window only.
                let pc = Attention {
                    x: input.addr + (t * QKV * 4) as u64,
                    k,
                    v,
                    partials: partials.addr,
                    y: out.addr,
                    pos: (pos + t) as u32,
                    cells: N as u32,
                    window,
                    n: 1,
                    splits: if window == 0 { 2 } else { 3 },
                    fork: 0,
                    split: 0,
                    pad: 0,
                };
                let suffix = if xmx { "_xmx" } else { "" };
                g.launch(
                    &format!("glimmer_attn_{tag}{suffix}"),
                    0,
                    if xmx { 8 } else { 16 },
                    &pc,
                    [if xmx { 2 } else { 32 }, 1, pc.splits],
                );
                g.dispatch("glimmer_merge", &pc, [32, 1, 1]);
                g.sync();
                let result = out.as_f32_slice(4096);
                for h in 0..32 {
                    let mut sum = 0.;
                    let mut den = 0.;
                    for j in (t + 1).saturating_sub(if window == 0 { N } else { window as usize })..=t {
                        let sign = if (h % 2 == 0) == (j % 3 == 0) { 1. } else { -1. };
                        let rot = if window == 0 { 1. } else { ((t - j) as f32).cos() };
                        let w = (sign * rot * 8.0 / 1.00128 / 128f32.sqrt()).exp();
                        sum += w * (j + 100 * (h / 16)) as f32;
                        den += w;
                    }
                    for d in 0..128 {
                        let expected = 0.5 * (sum / den + (d % 2) as f32);
                        let actual = result[h * 128 + d];
                        assert!(
                            (actual - expected).abs() < 0.05,
                            "{tag}{suffix}, window={window}, h={h}, d={d}: {actual} vs {expected}"
                        );
                    }
                }
            }
        }
    }
}
