//! Glimmer DFlash2. Only committed target taps populate the context ring.
//! Each proposal keeps its non-causal noise block in a separate KV tail.
use crate::die;
use crate::engine::blob;
use crate::gguf::{GgufFile, GgufTensor, T_BF16, T_F32, T_Q4_K, row_bytes};
use crate::model::{Allocator, Chunk, GpuMat, dense_alloc, upload_mat};
use crate::nano::graph::Graph;
use crate::vk::VkBuffer;

const H: usize = 6656;
const VOCAB: usize = 202048;
const LAYERS: usize = 5;
const BLOCK: usize = 16;
const WINDOW: usize = 2048;
const Q: usize = 32 * 128;
const KV: usize = 8 * 128;
const FF: usize = 19968;
const DELTA: usize = 4 * (H / 16);
const RANK: usize = 256;
const TOP: usize = 16;
const TILES: usize = VOCAB.div_ceil(4096);

struct Conv {
    norm: u64,
    proj: GpuMat,
    base: u64,
}

struct Layer {
    attn: Conv,
    qkv: GpuMat,
    kv: GpuMat,
    q_norm: u64,
    k_norm: u64,
    output: GpuMat,
    ffn: Conv,
    gate_up: GpuMat,
    down: GpuMat,
}

fn tensor<'a>(f: &'a GgufFile, name: &str, ty: u32, shape: &[usize]) -> &'a GgufTensor {
    let t = f.tensor(name);
    if t.ty != ty || t.n_dims != shape.len() || !t.ne.iter().zip(shape).all(|(&d, &n)| d == n as i64) {
        die!("Glimmer DFlash2: {name} must have type {ty} and shape {shape:?}");
    }
    t
}

impl Layer {
    fn load(f: &GgufFile, a: &mut Allocator<'_>, i: usize, int8: bool) -> Self {
        let get = |key: &str, ty, dims: &[usize]| tensor(f, &format!("blk.{i}.{key}"), ty, dims);
        let mat = |key: &str, k, m| get(key, T_Q4_K, &[k, m]);
        let conv = |a: &mut Allocator<'_>, name: &str| {
            let proj = get(&format!("{name}_conv_proj.weight"), T_BF16, &[H, DELTA]);
            Conv {
                norm: a.upload_f32(f, get(&format!("{name}_norm.weight"), T_F32, &[H])),
                proj: upload_mat(f, &[proj], false, None, a),
                base: a.upload_f32(f, get(&format!("{name}_conv_base"), T_F32, &[H, 2, 2])),
            }
        };
        let qkv = upload_mat(
            f,
            &[
                mat("attn_q.weight", H, Q),
                mat("attn_k.weight", H, KV),
                mat("attn_v.weight", H, KV),
            ],
            false,
            None,
            a,
        );
        // Q4_K is stored as native contiguous GGUF rows. The injection path
        // needs just the last 2 * KV rows of the fused projection.
        let kv = GpuMat {
            q: qkv.q + (Q * row_bytes(T_Q4_K, H as i64)) as u64,
            m: (2 * KV) as u32,
            ..qkv
        };
        Self {
            attn: conv(a, "attn"),
            qkv,
            kv,
            q_norm: a.upload_f32(f, get("attn_q_norm.weight", T_F32, &[128])),
            k_norm: a.upload_f32(f, get("attn_k_norm.weight", T_F32, &[128])),
            output: upload_mat(f, &[mat("attn_output.weight", Q, H)], false, None, a),
            ffn: conv(a, "ffn"),
            gate_up: upload_mat(
                f,
                &[mat("ffn_gate.weight", H, FF), mat("ffn_up.weight", H, FF)],
                false,
                None,
                a,
            ),
            down: if int8 {
                super::int8::upload(f, &[mat("ffn_down.weight", FF, H)], a)
            } else {
                upload_mat(f, &[mat("ffn_down.weight", FF, H)], false, None, a)
            },
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Push<const N: usize> {
    addr: [u64; N],
    dims: [u32; 2],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Rope {
    src: u64,
    q_norm: u64,
    k_norm: u64,
    q: u64,
    kc: u64,
    vc: u64,
    pos: u32,
    cells: u32,
    last_row: u32,
    theta: f32,
}

pub(super) struct Draft {
    _weights: Vec<Chunk>,
    fc: GpuMat,
    enc_norm: u64,
    layers: [Layer; LAYERS],
    output_norm: u64,
    selector: GpuMat,
    pred: u64,
    succ: u64,
    theta: f32,
    confidence: f32,
    tree: bool,
    int8: bool,
    cells: usize,
    cache: VkBuffer,
    embeddings: VkBuffer,
    x: VkBuffer,
    norm: VkBuffer,
    delta: VkBuffer,
    packed: VkBuffer,
    work: VkBuffer,
    tokens: VkBuffer,
}

impl Draft {
    pub(super) fn new(g: &mut Graph, path: &str, batch: usize, opt: &super::Options) -> Self {
        let f = GgufFile::open(path);
        if f.get_str("general.architecture") != "dflash"
            || f.get_int("dflash.block_count") != LAYERS as i64
            || f.get_int("dflash.block_size") != BLOCK as i64
            || f.get_int_arr("dflash.target_layers") != [2, 14, 26, 38, 50]
            || f.get_int("dflash.attention.sliding_window") != WINDOW as i64
            || f.get_bool_arr("dflash.attention.sliding_window_pattern") != [true; LAYERS]
            || f.get_bool_or("dflash.attention.causal", true)
            || f.get_int("dflash.conv_group_size") != 16
            || f.get_int("dflash.conv_kernel_size") != 2
            || f.get_int("dflash.selector_top_k") != TOP as i64
            || f.get_int("dflash.selector_rank") != RANK as i64
            || f.get_float("dflash.attention.layer_norm_rms_epsilon") as f32 != 1e-5
            || f.get_int("tokenizer.ggml.mask_token_id") != 201818
        {
            die!("{path}: expected the Glimmer 1.5 30B DFlash2 GGUF");
        }
        let mut weights = Vec::new();
        let mut bytes = 0;
        let mut a = dense_alloc(&g.vk, &mut weights, &mut bytes);
        // All 81 tensors are natively supported and fit together in one chunk.
        a.min_chunk = f.tensors.iter().map(|t| t.nbytes.next_multiple_of(256)).sum();
        let mut matrix = |name, ty, k, m| upload_mat(&f, &[tensor(&f, name, ty, &[k, m])], false, None, &mut a);
        let selector = matrix("selector_hidden.weight", T_BF16, H, RANK);
        let pred = matrix("selector_predecessor.weight", T_BF16, RANK, VOCAB).q;
        let succ = matrix("selector_successor.weight", T_BF16, RANK, VOCAB).q;
        let fc = if opt.int8 {
            super::int8::upload(&f, &[tensor(&f, "fc.weight", T_Q4_K, &[5 * H, H])], &mut a)
        } else {
            matrix("fc.weight", T_Q4_K, 5 * H, H)
        };
        let enc_norm = a.upload_f32(&f, tensor(&f, "enc.output_norm.weight", T_F32, &[H]));
        let layers = std::array::from_fn(|i| Layer::load(&f, &mut a, i, opt.int8));
        let output_norm = a.upload_f32(&f, tensor(&f, "output_norm.weight", T_F32, &[H]));
        let theta = f.get_float("dflash.rope.freq_base") as f32;
        f.drop_page_cache(None);

        let cells = 2 * WINDOW + batch;
        let cache =
            g.vk.alloc(LAYERS * 2 * (cells + BLOCK) * KV * 2, "Glimmer draft KV", false);
        let scratch = |count| g.vk.alloc(count * 4, "Glimmer draft scratch", false);
        // Injection KV projections, QKV, split attention, gate/up and the LM
        // head don't overlap in time. Logits are the largest denoising output.
        let work = scratch((batch * LAYERS * 2 * KV).max((BLOCK - 1) * VOCAB));
        let packed = g.vk.alloc(BLOCK * blob(H as u32) as usize, "Glimmer draft DP4A", false);
        Self {
            _weights: weights,
            fc,
            enc_norm,
            layers,
            output_norm,
            selector,
            pred,
            succ,
            theta,
            confidence: opt.confidence,
            tree: opt.tree,
            int8: opt.int8,
            cells,
            cache,
            embeddings: scratch(2 * H),
            x: scratch(BLOCK * H),
            norm: scratch(batch.max(BLOCK) * H),
            delta: scratch(BLOCK * DELTA),
            packed,
            work,
            tokens: g.vk.alloc((BLOCK + 2) * 4, "Glimmer draft tokens", true),
        }
    }

    fn rope(&self, i: usize, pos: usize, rows: usize, q: u64) -> Rope {
        let plane = ((self.cells + BLOCK) * KV * 2) as u64;
        let kc = self.cache.addr + 2 * i as u64 * plane;
        Rope {
            src: self.work.addr,
            q_norm: self.layers[i].q_norm,
            k_norm: self.layers[i].k_norm,
            q,
            kc,
            vc: kc + plane,
            pos: pos as u32,
            cells: self.cells as u32,
            last_row: (rows - 1) as u32,
            theta: self.theta,
        }
    }

    /// Encode five concatenated pre-layer residuals per committed token.
    pub(super) fn inject(&mut self, g: &mut Graph, taps: u64, pos: usize, n: usize) {
        if n == 0 {
            return;
        }
        assert!(n <= self.cells - 2 * WINDOW);
        if self.int8 {
            super::int8::project(g, self.fc, taps, self.work.addr, n, false);
        } else {
            g.project(self.fc, taps, self.work.addr, n);
        }
        g.rms(self.work.addr, self.enc_norm, self.norm.addr, H as u32, n);
        let groups: [(&[GpuMat], u64); LAYERS] = std::array::from_fn(|i| {
            let dst = self.work.addr + (i * n * 2 * KV * 4) as u64;
            (std::slice::from_ref(&self.layers[i].kv), dst)
        });
        g.projections(&groups, self.norm.addr, n);
        for (i, (_, src)) in groups.into_iter().enumerate() {
            let p = Rope {
                src,
                ..self.rope(i, pos, n, 0)
            };
            g.dispatch("glimmer_draft_rope", &p, [n as u32, 2, 1]);
        }
    }

    fn conv_input(&self, g: &mut Graph, c: &Conv, x: u64, rows: usize, n: usize) {
        g.rms(x, c.norm, self.norm.addr, H as u32, rows);
        g.project(c.proj, self.norm.addr, self.delta.addr, rows);
        let p = Push {
            addr: [self.norm.addr, self.delta.addr, c.base, 0, self.packed.addr],
            dims: [(rows - 1) as u32, 0],
        };
        g.dispatch("glimmer_draft_conv", &p, [(H / 512) as u32, n as u32, 1]);
    }

    fn conv_output(&self, g: &mut Graph, c: &Conv, residual: u64, rows: usize, n: usize) {
        let p = Push {
            addr: [self.norm.addr, self.delta.addr, c.base, residual, self.x.addr],
            dims: [(rows - 1) as u32, 0],
        };
        g.dispatch("glimmer_draft_conv", &p, [(H / 512) as u32, n as u32, 1]);
    }

    fn denoise(&self, g: &mut Graph, pos: usize, n: usize) {
        let splits = (pos.min(WINDOW - 1) + n).div_ceil(64) as u32;
        let b = n as u32;
        let norm = self.norm.addr;
        let work = self.work.addr;
        let packed = self.packed.addr;
        for (i, layer) in self.layers.iter().enumerate() {
            // Before the first attention only [anchor, mask] are distinct.
            // A two-tap convolution adds one more distinct row, [mask, mask].
            let (x, rows, qkv_rows) = if i == 0 {
                (self.embeddings.addr, 2, n.min(3))
            } else {
                (self.x.addr, n, n)
            };
            self.conv_input(g, &layer.attn, x, rows, qkv_rows);
            g.project_packed(&[(&[layer.qkv], work)], packed, qkv_rows, false);
            let rope = self.rope(i, pos, qkv_rows, norm);
            g.dispatch("glimmer_draft_rope", &rope, [b, 10, 1]);
            g.op(
                "glimmer_draft_attn",
                [norm, rope.kc, rope.vc, work],
                [rope.pos, rope.cells, WINDOW as u32, b],
                [8, splits, b.div_ceil(4)],
            );
            let combine = Push {
                addr: [work, packed],
                dims: [splits, 0],
            };
            g.launch("dflash_attn_combine", 0, 32, &combine, [32, b, 1]);
            g.project_packed(&[(&[layer.output], norm)], packed, n, false);
            self.conv_output(g, &layer.attn, x, rows, n);

            self.conv_input(g, &layer.ffn, self.x.addr, n, n);
            g.project_packed(&[(&[layer.gate_up], work)], packed, n, false);
            if self.int8 {
                super::int8::project(g, layer.down, work, norm, n, true);
            } else {
                g.swiglu_down(layer.down, work, 0, norm, n);
            }
            self.conv_output(g, &layer.ffn, self.x.addr, n, n);
        }
    }

    fn select(&self, g: &mut Graph, head: GpuMat, anchor: i32, n: usize) {
        assert_eq!((head.k, head.m), (H as u32, VOCAB as u32));
        // Skip the anchor. The head and selector share the same quantized rows.
        let gate = self.delta.addr;
        let logits = self.work.addr;
        g.rms(
            self.x.addr + (H * 4) as u64,
            self.output_norm,
            self.norm.addr,
            H as u32,
            n,
        );
        if self.int8 {
            super::int8::project(g, head, self.norm.addr, logits, n, false);
            g.project(self.selector, self.norm.addr, gate, n);
        } else {
            g.projections(&[(&[head], logits), (&[self.selector], gate)], self.norm.addr, n);
        }

        // The convolution's packed scratch is idle until the next block.
        let stride = (n * TOP * 4) as u64;
        let vals = self.packed.addr;
        let ids = vals + stride * TILES as u64;
        let best = ids + stride * TILES as u64;
        let tokens = best + stride;
        let p0 = Push {
            addr: [logits, 0, vals, ids],
            dims: [VOCAB as u32, TILES as u32],
        };
        let p1 = Push {
            addr: [vals, ids, best, tokens],
            dims: [(TILES * TOP) as u32, TILES as u32],
        };
        g.dispatch("dflash_topk16_p0", &p0, [TILES as u32, n as u32, 1]);
        g.dispatch("dflash_topk16_p1", &p1, [1, n as u32, 1]);
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct Select {
            addr: [u64; 6],
            anchor: u32,
            count: u32,
            confidence: f32,
            tree: u32,
        }
        let p = Select {
            addr: [self.pred, self.succ, gate, best, tokens, self.tokens.addr],
            anchor: anchor as u32,
            count: n as u32,
            confidence: self.confidence,
            tree: self.tree as u32,
        };
        g.dispatch("glimmer_draft_select", &p, [1, 1, 1]);
    }

    /// Draft at most 15 tokens after the uncommitted anchor at `pos`.
    /// Append a sibling path within that budget when the selector finds a close second.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn propose(
        &mut self,
        g: &mut Graph,
        head: GpuMat,
        anchor: i32,
        anchor_embedding: &[f32],
        mask_embedding: &[f32],
        pos: usize,
        limit: usize,
        out: &mut Vec<i32>,
    ) -> super::Branch {
        let n = limit.min(BLOCK - 1);
        out.clear();
        debug_assert!(n > 0);
        // SAFETY: this mapped 2*H float buffer is read only by proposals,
        // which finish synchronously. Pending injection never accesses it.
        let input = unsafe { std::slice::from_raw_parts_mut(self.embeddings.host.cast::<f32>(), 2 * H) };
        input[..H].copy_from_slice(anchor_embedding);
        input[H..].copy_from_slice(mask_embedding);
        self.denoise(g, pos, n + 1);
        self.select(g, head, anchor, n);
        g.sync();
        let ids = self.tokens.as_u32_slice(BLOCK + 2);
        let keep = n.min(ids[BLOCK - 1] as usize);
        out.extend(ids[..keep].iter().map(|&id| id as i32));
        super::Branch {
            fork: ids[BLOCK] as usize,
            split: ids[BLOCK + 1] as usize,
        }
    }
}
