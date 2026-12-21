//! `qwen4exp` (Qwen3.8-Flash-Next) weights: GGUF metadata, tensor map and GPU upload.
//!
//! Layout follows llama.cpp `src/models/qwen4exp.cpp`: a 4-stream hyper-connection residual, Gated DeltaNet
//! layers (`L % interval != interval - 1`) and QSA full-attention layers, a routed MoE plus one shared expert
//! per layer, and a layer-1 PLE n-gram embedding. Token embeddings and the PLE table stay in the mmap (CPU).
use std::collections::BTreeSet;
use std::sync::Arc;

use crate::die;
use crate::gguf::{GgufFile, GgufTensor, T_BF16, T_F32, T_Q4_K, T_Q8_0, qtype, row_bytes};
use crate::model::{
    Allocator, CHUNK_BYTES, Chunk, GpuMat, align256, dense_alloc, dequant_row, has_gpu_kernel, mat_plane_sizes,
    requant_rows_q4k, upload_mat, upload_mat_q8,
};
use crate::util::now_s;
use crate::vk::VkContext;

/// Model families the binary can run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Arch {
    Glimmer,
    Inkling2Loop,
    Qwen4Exp,
    NemoChonk,
}

impl Arch {
    pub fn of(file: &GgufFile) -> Self {
        match file.get_str("general.architecture") {
            "muse-glimmer" => Self::Glimmer,
            "inkling2_loop" | "inkling2" => Self::Inkling2Loop,
            "qwen4exp" => Self::Qwen4Exp,
            "nemochonk" => Self::NemoChonk,
            a => die!("unsupported architecture {a}"),
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct PleParams {
    pub layer: usize,
    pub ngram: usize,
    pub heads_per_ngram: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub conv_kernel: usize,
    pub eos: i32,
    pub multipliers: Vec<u64>,
    pub head_offsets: Vec<u64>,
    pub head_vocab: Vec<u64>,
}

#[derive(Clone, Debug, Default)]
pub struct Q4Params {
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_vocab: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub eps: f32,
    pub rope_base: f32,
    pub n_rot: usize,
    pub rope_sections: [u32; 4],
    pub n_expert: usize,
    pub n_used: usize,
    pub n_ff_exp: usize,
    pub n_ff_shexp: usize,
    pub expert_weights_scale: f32,
    pub ssm_conv: usize,
    pub ssm_state: usize,
    /// GDN key heads (ssm.group_count) and value heads (ssm.time_step_rank)
    pub ssm_k_heads: usize,
    pub ssm_v_heads: usize,
    pub hc: usize,
    pub hc_rank: usize,
    pub idx_heads: usize,
    pub idx_dim: usize,
    pub idx_top_k: usize,
    /// QSA pooling block (compress ratio); 0 = dense attention
    pub kpool: usize,
    pub is_recurrent: Vec<bool>,
    pub ple: Option<PleParams>,
}

impl Q4Params {
    fn load(files: &[GgufFile]) -> Self {
        let f = &files[0];
        let key = |k: &str| format!("qwen4exp.{k}");
        let gi = |k: &str| f.get_int(&key(k)) as usize;
        let n_layer = gi("block_count") - f.get_int_or(&key("nextn_predict_layers"), 0) as usize;
        let n_embd = gi("embedding_length");
        let sections = f.get_int_arr(&key("rope.dimension_sections"));
        let mut rope_sections = [0u32; 4];
        for (d, &s) in rope_sections.iter_mut().zip(sections) {
            *d = s as u32;
        }
        let interval = f.get_int_or(&key("full_attention_interval"), 4) as usize;
        let is_recurrent = (0..n_layer).map(|i| (i + 1) % interval != 0).collect();
        let ratios = f.get_int_arr(&key("attention.compress_ratios"));
        let mut kpool = 0usize;
        for &r in ratios.iter().take(n_layer) {
            if r != 0 {
                if kpool != 0 && r as usize != kpool {
                    die!("qwen4exp: QSA layers must share one compress ratio");
                }
                kpool = r as usize;
            }
        }
        let ple = f.has(&key("ple.layers")).then(|| {
            let layers = f.get_int_arr(&key("ple.layers"));
            if layers.len() != 1 {
                die!("qwen4exp: only one PLE layer is supported, got {}", layers.len());
            }
            let ngram = gi("ple.ngram_size");
            let heads_per_ngram = gi("ple.heads_per_ngram");
            let n_heads = (ngram - 1) * heads_per_ngram;
            let u = |k: &str| f.get_int_arr(&key(k)).iter().map(|&v| v as u64).collect::<Vec<u64>>();
            let p = PleParams {
                layer: layers[0] as usize,
                ngram,
                heads_per_ngram,
                n_heads,
                head_dim: gi("embedding_length_per_layer_input"),
                conv_kernel: gi("ple.conv_kernel"),
                eos: gi("ple.eos_token_id") as i32,
                multipliers: u("ple.layer_multipliers"),
                head_offsets: u("ple.head_offsets"),
                head_vocab: u("ple.head_vocab_sizes"),
            };
            if p.multipliers.len() < ngram || p.head_offsets.len() < n_heads || p.head_vocab.len() < n_heads {
                die!("qwen4exp: PLE hash arrays are too short");
            }
            p
        });
        Self {
            n_layer,
            n_embd,
            n_vocab: find(files, "token_embd.weight")
                .unwrap_or_else(|| die!("qwen4exp: missing token_embd.weight"))
                .2
                .ne[1] as usize,
            n_head: gi("attention.head_count"),
            n_head_kv: gi("attention.head_count_kv"),
            head_dim: gi("attention.key_length"),
            eps: f.get_float(&key("attention.layer_norm_rms_epsilon")) as f32,
            rope_base: f.get_float(&key("rope.freq_base")) as f32,
            n_rot: gi("rope.dimension_count"),
            rope_sections,
            n_expert: gi("expert_count"),
            n_used: gi("expert_used_count"),
            n_ff_exp: gi("expert_feed_forward_length"),
            n_ff_shexp: f.get_int_or(&key("expert_shared_feed_forward_length"), 0) as usize,
            expert_weights_scale: f.get_float_or(&key("expert_weights_scale"), 0.0) as f32,
            ssm_conv: gi("ssm.conv_kernel"),
            ssm_state: gi("ssm.state_size"),
            ssm_k_heads: gi("ssm.group_count"),
            ssm_v_heads: gi("ssm.time_step_rank"),
            hc: gi("hyper_connection.count"),
            hc_rank: gi("hyper_connection.low_rank"),
            idx_heads: gi("attention.indexer.head_count"),
            idx_dim: gi("attention.indexer.key_length"),
            idx_top_k: gi("attention.indexer.top_k"),
            kpool,
            is_recurrent,
            ple,
        }
    }

    /// GDN conv channels: q and k (key heads) then v (value heads)
    pub fn conv_dim(&self) -> usize {
        2 * self.ssm_k_heads * self.ssm_state + self.ssm_v_heads * self.ssm_state
    }

    pub fn v_dim(&self) -> usize {
        self.ssm_v_heads * self.ssm_state
    }
}

/// One hyper-connection mixer: grouped RMSNorm gamma [hc * n_embd], low-rank down (with the per-stream inject rows
/// stacked after it when `inject`: one matvec of hc_rank + hc rows), up.
#[derive(Clone, Copy, Debug, Default)]
pub struct HcMix {
    pub norm: u64,
    pub down: Stacked,
    pub up: GpuMat,
    pub inject: bool,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Gdn {
    /// [qkv | z] rows
    pub qkvz: Stacked,
    pub ba: Stacked,
    /// f32 [conv_dim][conv_kernel]
    pub conv: u64,
    pub dt_bias: u64,
    pub a: u64,
    pub norm: u64,
    pub out: GpuMat,
}

/// Row-stacked weights [a rows | b rows] that read the same input: one matrix when the parts share a type,
/// else two (`b.m == 0` when merged). Mixed-precision files quantize e.g. attn_k and attn_v differently.
#[derive(Clone, Copy, Debug, Default)]
pub struct Stacked {
    pub a: GpuMat,
    pub b: GpuMat,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Qsa {
    /// [q | gate] interleaved per head
    pub wq: GpuMat,
    /// [k | v] rows
    pub wkv: Stacked,
    pub q_norm: u64,
    pub k_norm: u64,
    pub wo: GpuMat,
    /// [indexer q | indexer k] rows
    pub idx_qk: Stacked,
    pub idx_q_norm: u64,
    pub idx_k_norm: u64,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Ple {
    pub key: GpuMat,
    pub value: GpuMat,
    pub norm_key: u64,
    pub norm_query: u64,
    pub norm_conv: u64,
    /// f32 [hc * n_embd][conv_kernel]
    pub conv: u64,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Q4Layer {
    pub attn_mix: HcMix,
    pub ffn_mix: HcMix,
    pub gdn: Option<Gdn>,
    pub qsa: Option<Qsa>,
    pub ple: Option<Ple>,
    /// F32, native BF16 or requantized Q8_0 [n_expert][n_embd].
    pub router: GpuMat,
    /// per expert [gate rows | up rows]; when streamed only the plane geometry is set (`q == 0`)
    pub exp_gu: GpuMat,
    pub exp_down: GpuMat,
    /// [gate | up] rows
    pub sh_gu: Stacked,
    pub sh_down: GpuMat,
    /// f32 [n_embd]
    pub sh_gate: u64,
}

/// File tensors of one layer's routed experts (streamed from the SSD when they do not stay resident).
#[derive(Clone, Debug)]
pub struct ExpertSrc {
    /// (index into `Q4Model::files`, tensor) for each projection
    pub gate: (usize, GgufTensor),
    pub up: (usize, GgufTensor),
    pub down: (usize, GgufTensor),
}

/// Native MTP draft block (`blk.{n_layer}.nextn.*`): the layer itself is `layers[n_layer]`.
///   x = eh_proj . [rms(e) * enorm ; rms(h_s) * hnorm_s] per hc stream s (e: next token's embedding, h: trunk residual)
///   -> QSA + MoE layer -> head mixer (`head_mix`) -> LM head
#[derive(Clone, Copy, Debug, Default)]
pub struct MtpHead {
    pub eh_proj: GpuMat,
    pub enorm: u64,
    /// [hc][n_embd]
    pub hnorm: u64,
    pub head_mix: HcMix,
}

pub struct Q4Model {
    pub hp: Q4Params,
    /// the GGUF and its split shards (`-0000N-of-0000M`), shard 0 first; then the MTP sidecar if any
    pub files: Vec<GgufFile>,
    /// trunk layers 0..n_layer, then the MTP layer when `mtp` is set
    pub layers: Vec<Q4Layer>,
    pub head_mix: HcMix,
    pub output: GpuMat,
    pub mtp: Option<MtpHead>,
    /// Q4_K copy of the LM head for MTP drafts (None: drafts use `output`)
    pub draft_head: Option<GpuMat>,
    pub tok_embd: (usize, GgufTensor),
    pub ple_table: Option<(usize, GgufTensor)>,
    /// routed experts left on the SSD (empty when resident)
    pub expert_src: Vec<ExpertSrc>,
    /// weight bytes placed on the GPU, and the pre-upload estimate of the same
    pub gpu_bytes: usize,
    pub est_bytes: usize,
    _pool: Vec<Chunk>,
}

/// Bytes the upload places for these parts (same plane rules, before any allocation); `q8`: requantized to Q8_0.
fn mat_bytes(parts: &[&GgufTensor], q8: bool) -> usize {
    let p0 = parts[0];
    let (k, e) = (p0.ne[0] as u32, p0.ne[2].max(1) as usize);
    let m: i64 = parts.iter().map(|p| p.ne[1]).sum();
    let ty = if q8 { T_Q8_0 } else { p0.ty };
    if ty == T_F32 || !has_gpu_kernel(ty) {
        return align256(m as usize * k as usize * 2 * e);
    }
    let (_, q, s, h) = mat_plane_sizes(ty, k, m as u32, &p0.name);
    [q, s, h].iter().filter(|&&b| b != 0).map(|&b| align256(b as usize * e)).sum()
}

/// Walks the tensor map; without an allocator it only sums the bytes (the sizing pass).
struct Loader<'f, 'a> {
    files: &'f [GgufFile],
    al: Option<Allocator<'a>>,
    used: BTreeSet<String>,
    est: usize,
    /// leave routed experts on the SSD (geometry only)
    stream_experts: bool,
    /// also requantize BF16 matrices to Q8_0 (half the bytes); types without a GPU kernel always are
    q8_bf16: bool,
    expert_src: Vec<ExpertSrc>,
    /// bytes the full pass places (from the sizing pass): a new chunk is sized to what is still to come
    total: usize,
}

/// The shard holding `name`.
fn find<'f>(files: &'f [GgufFile], name: &str) -> Option<(usize, &'f GgufFile, &'f GgufTensor)> {
    files.iter().enumerate().find_map(|(i, f)| f.find(name).map(|t| (i, f, t)))
}

impl<'f> Loader<'f, '_> {
    fn t(&mut self, name: &str) -> (usize, &'f GgufFile, &'f GgufTensor) {
        let Some(r) = find(self.files, name) else { die!("qwen4exp: missing tensor {name}") };
        self.used.insert(name.to_string());
        r
    }

    fn has(&self, name: &str) -> bool {
        find(self.files, name).is_some()
    }

    fn size_next_chunk(&mut self) {
        let rest = self.total.saturating_sub(self.est).clamp(256, CHUNK_BYTES);
        if let Some(al) = self.al.as_mut() {
            al.min_chunk = rest;
        }
    }

    /// stored as Q8_0 instead of the file type
    fn q8(&self, ty: u32) -> bool {
        ty != T_F32 && (!has_gpu_kernel(ty) || (self.q8_bf16 && ty == T_BF16))
    }

    fn mat(&mut self, names: &[&str]) -> GpuMat {
        let found: Vec<_> = names.iter().map(|n| self.t(n)).collect();
        let f = found[0].1;
        if found.iter().any(|x| x.0 != found[0].0) {
            die!("qwen4exp: {names:?} span several shards");
        }
        let parts: Vec<&GgufTensor> = found.iter().map(|x| x.2).collect();
        let q8 = parts.iter().all(|p| self.q8(p.ty));
        if !q8 && parts.iter().any(|p| p.ty != parts[0].ty) {
            die!("qwen4exp: {names:?}: mixed types");
        }
        self.size_next_chunk();
        self.est += mat_bytes(&parts, q8);
        match self.al.as_mut() {
            Some(al) if q8 => upload_mat_q8(f, &parts, al),
            Some(al) => upload_mat(f, &parts, false, None, al),
            None => GpuMat::default(),
        }
    }

    /// [a | b] rows: one matrix when both parts are stored alike, else two
    fn stacked(&mut self, a: &str, b: &str) -> Stacked {
        let info = |n: &str| find(self.files, n).map(|x| (x.0, x.2.ty));
        if let (Some((fa, ta)), Some((fb, tb))) = (info(a), info(b))
            && fa == fb
            && (ta == tb || (self.q8(ta) && self.q8(tb)))
        {
            Stacked { a: self.mat(&[a, b]), b: GpuMat::default() }
        } else {
            Stacked { a: self.mat(&[a]), b: self.mat(&[b]) }
        }
    }

    /// f32 vector or small f32-converted matrix (norm gammas, conv kernels, router), row-major as in the file
    fn f32(&mut self, name: &str) -> u64 {
        let (_, f, t) = self.t(name);
        let n = (t.ne[0] * t.ne[1].max(1) * t.ne[2].max(1)) as usize;
        self.size_next_chunk();
        self.est += align256(n * 4);
        let Some(al) = self.al.as_mut() else { return 0 };
        if t.ty == T_F32 {
            return al.upload_f32(f, t);
        }
        let mut v = vec![0f32; n];
        let rows = n / t.ne[0] as usize;
        let rb = row_bytes(t.ty, t.ne[0]);
        let data = f.tensor_data(t);
        for r in 0..rows {
            let k = t.ne[0] as usize;
            dequant_row(t.ty, &data[r * rb..(r + 1) * rb], &mut v[r * k..(r + 1) * k], k);
        }
        let (addr, host) = al.alloc(n * 4);
        // SAFETY: fresh host-mapped allocation of n f32
        unsafe { std::ptr::copy_nonoverlapping(v.as_ptr() as *const u8, host, n * 4) };
        addr
    }

    fn router_mat(&mut self, name: &str) -> GpuMat {
        let (_, f, t) = self.t(name);
        if t.ty == T_BF16 && self.q8_bf16 {
            return self.mat(&[name]);
        }
        if t.ty == T_BF16 && t.ne[0] % 4 == 0 {
            let nbytes = t.nbytes;
            self.size_next_chunk();
            self.est += align256(nbytes);
            let Some(al) = self.al.as_mut() else { return GpuMat::default() };
            let (addr, host) = al.alloc(nbytes);
            // SAFETY: fresh host-mapped allocation of nbytes matching raw BF16 tensor bytes
            unsafe { std::ptr::copy_nonoverlapping(f.tensor_data(t).as_ptr(), host, nbytes) };
            return GpuMat { q: addr, ty: T_BF16, ..Default::default() };
        }
        GpuMat { q: self.f32(name), ty: T_F32, ..Default::default() }
    }

    fn hc_mix(&mut self, p: &str, inject: bool) -> HcMix {
        let norm = self.f32(&format!("{p}_norm.weight"));
        let (dn, inj, merged) =
            (format!("{p}_down.weight"), format!("{p}_inject.weight"), format!("{p}_down_inject.weight"));
        let down = if inject {
            if self.has(&merged) {
                Stacked { a: self.mat(&[&merged]), b: GpuMat::default() }
            } else {
                self.stacked(&dn, &inj)
            }
        } else {
            Stacked { a: self.mat(&[&dn]), b: GpuMat::default() }
        };
        HcMix { norm, down, up: self.mat(&[&format!("{p}_up.weight")]), inject }
    }

    /// routed experts of one layer: uploaded, or (streaming) plane geometry only plus their file tensors
    fn experts(&mut self, il: usize) -> (GpuMat, GpuMat) {
        let b = |s: &str| format!("blk.{il}.{s}");
        if !self.stream_experts {
            return (self.mat(&[&b("ffn_gate_exps.weight"), &b("ffn_up_exps.weight")]), self.mat(&[&b("ffn_down_exps.weight")]));
        }
        let (fi, _, g) = self.t(&b("ffn_gate_exps.weight"));
        let (fu, _, u) = self.t(&b("ffn_up_exps.weight"));
        let (fd, _, d) = self.t(&b("ffn_down_exps.weight"));
        if g.ty != u.ty || g.ne != u.ne {
            die!("qwen4exp: layer {il}: streamed gate/up experts must share a type and shape");
        }
        for t in [g, d] {
            if !has_gpu_kernel(t.ty) {
                die!("qwen4exp: {}: streamed experts need a GPU kernel type, got {}", t.name, qtype(t.ty).name);
            }
        }
        let geom = |t: &GgufTensor, m: u32| {
            let mut x = GpuMat { ty: t.ty, k: t.ne[0] as u32, m, ..Default::default() };
            (x.blk_row, x.es_q, x.es_s, x.es_h) = mat_plane_sizes(t.ty, x.k, m, &t.name);
            x
        };
        let (gu, dn) = (geom(g, 2 * g.ne[1] as u32), geom(d, d.ne[1] as u32));
        for x in [&gu, &dn] {
            if (x.es_q | x.es_s | x.es_h) & 255 != 0 {
                die!("qwen4exp: layer {il}: expert planes must be 256-byte aligned");
            }
        }
        self.expert_src.push(ExpertSrc { gate: (fi, g.clone()), up: (fu, u.clone()), down: (fd, d.clone()) });
        (gu, dn)
    }

    fn layers(&mut self, hp: &Q4Params) -> Vec<Q4Layer> {
        (0..hp.n_layer).map(|il| self.layer(hp, il, hp.is_recurrent[il])).collect()
    }

    fn layer(&mut self, hp: &Q4Params, il: usize, recurrent: bool) -> Q4Layer {
        let b = |s: &str| format!("blk.{il}.{s}");
        let mut l = Q4Layer { attn_mix: self.hc_mix(&b("hc_attn"), true), ffn_mix: self.hc_mix(&b("hc_ffn"), true), ..Default::default() };
        if recurrent {
            l.gdn = Some(Gdn {
                qkvz: if self.has(&b("attn_qkv_gate.weight")) {
                    Stacked { a: self.mat(&[&b("attn_qkv_gate.weight")]), b: GpuMat::default() }
                } else {
                    self.stacked(&b("attn_qkv.weight"), &b("attn_gate.weight"))
                },
                ba: if self.has(&b("ssm_beta_alpha.weight")) {
                    Stacked { a: self.mat(&[&b("ssm_beta_alpha.weight")]), b: GpuMat::default() }
                } else {
                    self.stacked(&b("ssm_beta.weight"), &b("ssm_alpha.weight"))
                },
                conv: self.f32(&b("ssm_conv1d.weight")),
                dt_bias: self.f32(&b("ssm_dt.bias")),
                a: self.f32(&b("ssm_a")),
                norm: self.f32(&b("ssm_norm.weight")),
                out: self.mat(&[&b("ssm_out.weight")]),
            });
        } else {
            l.qsa = Some(Qsa {
                wq: self.mat(&[&b("attn_q.weight")]),
                wkv: self.stacked(&b("attn_k.weight"), &b("attn_v.weight")),
                q_norm: self.f32(&b("attn_q_norm.weight")),
                k_norm: self.f32(&b("attn_k_norm.weight")),
                wo: self.mat(&[&b("attn_output.weight")]),
                idx_qk: self.stacked(&b("indexer.q_proj.weight"), &b("indexer.k_proj.weight")),
                idx_q_norm: self.f32(&b("indexer.q_norm.weight")),
                idx_k_norm: self.f32(&b("indexer.k_norm.weight")),
            });
        }
        if hp.ple.as_ref().is_some_and(|p| p.layer == il) {
            l.ple = Some(Ple {
                key: self.mat(&[&b("ple_key.weight")]),
                value: self.mat(&[&b("ple_value.weight")]),
                norm_key: self.f32(&b("ple_norm_key.weight")),
                norm_query: self.f32(&b("ple_norm_query.weight")),
                norm_conv: self.f32(&b("ple_norm_conv.weight")),
                conv: self.f32(&b("ple_conv1d.weight")),
            });
        }
        l.router = self.router_mat(&b("ffn_gate_inp.weight"));
        (l.exp_gu, l.exp_down) = self.experts(il);
        if self.has(&b("ffn_up_shexp.weight")) {
            l.sh_gu = self.stacked(&b("ffn_gate_shexp.weight"), &b("ffn_up_shexp.weight"));
            l.sh_down = self.mat(&[&b("ffn_down_shexp.weight")]);
            l.sh_gate = self.f32(&b("ffn_gate_inp_shexp.weight"));
        }
        l
    }

    /// The MTP block `blk.{il}`: one QSA + MoE layer (experts resident) and the nextn input/output projections
    fn mtp(&mut self, hp: &Q4Params, il: usize) -> (Q4Layer, MtpHead) {
        let l = self.layer(hp, il, false);
        let b = |s: &str| format!("blk.{il}.nextn.{s}");
        let head = MtpHead {
            eh_proj: self.mat(&[&b("eh_proj.weight")]),
            enorm: self.f32(&b("enorm.weight")),
            hnorm: self.f32(&b("hnorm.weight")),
            head_mix: HcMix {
                norm: self.f32(&b("hc_head_norm.weight")),
                down: Stacked { a: self.mat(&[&b("hc_head_down.weight")]), b: GpuMat::default() },
                up: self.mat(&[&b("hc_head_up.weight")]),
                inject: false,
            },
        };
        (l, head)
    }

    fn head(&mut self) -> (HcMix, GpuMat) {
        let mix = self.hc_mix("output_hc", false);
        let output = if self.has("output.weight") { self.mat(&["output.weight"]) } else { self.mat(&["token_embd.weight"]) };
        self.t("token_embd.weight");
        if self.has("per_layer_token_embd.weight") {
            self.t("per_layer_token_embd.weight");
        }
        (mix, output)
    }
}

/// Open a GGUF and, for a `*-00001-of-0000N.gguf` split, its other shards.
fn open_shards(path: &str, ple: Option<&str>) -> Vec<GgufFile> {
    let first = GgufFile::open(path);
    let n = first.get_int_or("split.count", 1) as usize;
    if let Some(table) = ple {
        // GSQ puts *only* PLE in shard two. Never substitute a mixed weight shard.
        if n != 2 || first.get_int_or("split.tensors.count", -1) != first.tensors.len() as i64 + 1
            || first.tensors.iter().any(|t| t.name == "per_layer_token_embd.weight")
        {
            die!("--ple requires a two-shard checkpoint with a dedicated n-gram shard");
        }
        let shard = GgufFile::open(table);
        let [t] = shard.tensors.as_slice() else { die!("--ple expects a single n-gram tensor") };
        if t.name != "per_layer_token_embd.weight" || t.n_dims != 2 {
            die!("{table}: expected a two-dimensional per_layer_token_embd.weight");
        }
        return vec![first, shard];
    }
    model_shards(first)
}

pub(crate) fn model_shards(first: GgufFile) -> Vec<GgufFile> {
    let n = first.get_int_or("split.count", 1) as usize;
    if n <= 1 {
        return vec![first];
    }
    let path = first.path.clone();
    let tag = format!("-00001-of-{n:05}.gguf");
    let Some(stem) = path.strip_suffix(&tag) else { die!("{path}: split GGUF, but the name does not end in {tag}") };
    let mut files = vec![first];
    for i in 2..=n {
        let p = format!("{stem}-{i:05}-of-{n:05}.gguf");
        if !std::path::Path::new(&p).exists() {
            die!("{path}: missing shard {p}");
        }
        files.push(GgufFile::open(&p));
    }
    let total: usize = files.iter().map(|f| f.tensors.len()).sum();
    let want = files[0].get_int_or("split.tensors.count", total as i64) as usize;
    if total != want {
        die!("{path}: shards hold {total} tensors, split.tensors.count says {want}");
    }
    files
}

/// Expert placement: resident on the GPU, or streamed from the SSD through a slot cache of this many MiB.
#[derive(Clone, Debug, Default)]
pub struct Q4Options {
    /// `Some(0)`: force resident; `Some(mib)`: stream routed experts through a cache of `mib` MiB;
    /// `None`: keep experts resident whenever dense + experts + headroom fit Vulkan heap and available RAM
    pub moe_cache_mib: Option<usize>,
    /// optional total memory cap (`--mem`), also bounds automatic resident placement
    pub mem_cap_bytes: Option<usize>,
    /// store BF16 matrices as Q8_0 (types without a GPU kernel are always Q8_0)
    pub q8_bf16: bool,
    /// MTP sidecar GGUF (`blk.{n_layer}.*`), loaded resident
    pub mtp: Option<String>,
    /// Substitute the dedicated second shard without touching the model directory.
    pub ple: Option<String>,
    /// drafts read the target's LM head instead of a Q4_K copy
    pub draft_full_head: bool,
    /// skip embedded MTP block (`blk.{n_layer}.*`) when another drafter (e.g. DFlash2) is active
    pub no_mtp: bool,
}

/// Fallback resident cap when `/proc/meminfo` is unavailable.
const RESIDENT_EXPERT_MAX: usize = 8 << 30;
impl Q4Model {
    pub fn load(path: &str, vk: Arc<VkContext>, verbose: bool, opts: Q4Options) -> Self {
        let t0 = now_s();
        let mut files = open_shards(path, opts.ple.as_deref());
        if Arch::of(&files[0]) != Arch::Qwen4Exp {
            die!("{path}: not a qwen4exp model");
        }
        let hp = Q4Params::load(&files);
        if let Some(table) = &opts.ple {
            let p = hp.ple.as_ref().unwrap_or_else(|| die!("--ple: checkpoint has no PLE hash metadata"));
            let t = &files[1].tensors[0];
            if t.ne[0] != p.head_dim as i64
                || (0..p.n_heads).any(|h| p.head_offsets[h].saturating_add(p.head_vocab[h]) > t.ne[1] as u64)
            {
                die!("{table}: n-gram table shape incompatible with checkpoint");
            }
            if verbose {
                eprintln!("qwen4exp: using {} n-gram table {table}", qtype(t.ty).name);
            }
        }
        // sizing pass (resident layout), then decide where the experts go
        let new_loader = |al, stream_experts| Loader {
            files: &files,
            al,
            used: BTreeSet::new(),
            est: 0,
            stream_experts,
            q8_bf16: opts.q8_bf16,
            expert_src: Vec::new(),
            total: 0,
        };
        let mut dry = new_loader(None, true);
        dry.layers(&hp);
        dry.head();
        let dense_est = dry.est;
        let expert_bytes: usize = dry
            .expert_src
            .iter()
            .map(|s| [&s.gate.1, &s.up.1, &s.down.1].iter().map(|t| mat_bytes(&[t], false)).sum::<usize>())
            .sum();
        let stream = match opts.moe_cache_mib {
            Some(0) => false,
            Some(_) => true,
            None => {
                let reserve = 1536usize << 20; // headroom for KV cache, activations, and optional drafter
                let heap_cap = vk.heap_bytes.saturating_sub(1usize << 30);
                let avail_cap = crate::qwen4::engine::mem_available().map(|a| a.saturating_sub(3usize << 30));
                let resident_cap = [Some(heap_cap), avail_cap, opts.mem_cap_bytes]
                    .into_iter()
                    .flatten()
                    .min()
                    .unwrap_or(RESIDENT_EXPERT_MAX);
                dense_est.saturating_add(expert_bytes).saturating_add(reserve) > resident_cap
            }
        };
        let est = if stream { dense_est } else { dense_est + expert_bytes };
        let mut pool = Vec::new();
        let mut gpu_bytes = 0usize;
        let (layers, head_mix, output, used, expert_src) = {
            let al = dense_alloc(&vk, &mut pool, &mut gpu_bytes);
            let mut ld = new_loader(Some(al), stream);
            ld.total = est;
            let layers = ld.layers(&hp);
            let (head_mix, output) = ld.head();
            (layers, head_mix, output, ld.used, ld.expert_src)
        };
        let tensor_of = |name: &str| find(&files, name).map(|(i, _, t)| (i, t.clone()));
        let tok_embd = tensor_of("token_embd.weight").unwrap();
        let ple_table = tensor_of("per_layer_token_embd.weight");
        let mtp_prefix = format!("blk.{}.", hp.n_layer);
        let embedded_mtp = files[0].get_int_or("qwen4exp.nextn_predict_layers", 0) == 1
            && find(&files, &format!("{mtp_prefix}nextn.eh_proj.weight")).is_some();
        let unmapped: Vec<&str> = files
            .iter()
            .flat_map(|f| f.tensors.iter())
            .map(|t| t.name.as_str())
            .filter(|n| !used.contains(*n) && !(embedded_mtp && n.starts_with(&mtp_prefix)))
            .collect();
        if !unmapped.is_empty() {
            die!("qwen4exp: {} unmapped tensors: {}", unmapped.len(), unmapped.join(", "));
        }
        let (mut layers, mut gpu_bytes, mut est) = (layers, gpu_bytes, est);
        let mtp: Option<(Option<GgufFile>, MtpHead)> = if let Some(p) = opts.mtp.as_ref() {
            let f = GgufFile::open(p);
            let key = |k: &str| format!("qwen4exp.{k}");
            if Arch::of(&f) != Arch::Qwen4Exp
                || f.get_int_or(&key("nextn_predict_layers"), 0) != 1
                || f.get_int(&key("block_count")) as usize != hp.n_layer + 1
            {
                die!("{p}: not a one-block qwen4exp MTP sidecar for this {}-layer model", hp.n_layer);
            }
            let mfiles = std::slice::from_ref(&f);
            let mut ld = Loader { files: mfiles, al: None, used: BTreeSet::new(), est: 0, stream_experts: false, q8_bf16: opts.q8_bf16, expert_src: Vec::new(), total: 0 };
            ld.mtp(&hp, hp.n_layer);
            let total = ld.est;
            let al = dense_alloc(&vk, &mut pool, &mut gpu_bytes);
            let mut ld = Loader { files: mfiles, al: Some(al), used: BTreeSet::new(), est: 0, stream_experts: false, q8_bf16: opts.q8_bf16, expert_src: Vec::new(), total };
            let (layer, head) = ld.mtp(&hp, hp.n_layer);
            let unmapped: Vec<&str> = f
                .tensors
                .iter()
                .map(|t| t.name.as_str())
                .filter(|n| !ld.used.contains(*n) && !matches!(*n, "token_embd.weight" | "output.weight"))
                .collect();
            if !unmapped.is_empty() {
                die!("qwen4exp: {p}: {} unmapped tensors: {}", unmapped.len(), unmapped.join(", "));
            }
            est += total;
            layers.push(layer);
            Some((Some(f), head))
        } else if embedded_mtp && !opts.no_mtp {
            let mut ld = Loader { files: &files, al: None, used: BTreeSet::new(), est: 0, stream_experts: false, q8_bf16: opts.q8_bf16, expert_src: Vec::new(), total: 0 };
            ld.mtp(&hp, hp.n_layer);
            let total = ld.est;
            let al = dense_alloc(&vk, &mut pool, &mut gpu_bytes);
            let mut ld = Loader { files: &files, al: Some(al), used: BTreeSet::new(), est: 0, stream_experts: false, q8_bf16: opts.q8_bf16, expert_src: Vec::new(), total };
            let (layer, head) = ld.mtp(&hp, hp.n_layer);
            let unmapped: Vec<&str> = files
                .iter()
                .flat_map(|f| f.tensors.iter())
                .map(|t| t.name.as_str())
                .filter(|n| n.starts_with(&mtp_prefix) && !ld.used.contains(*n))
                .collect();
            if !unmapped.is_empty() {
                die!("qwen4exp: embedded MTP has {} unmapped tensors: {}", unmapped.len(), unmapped.join(", "));
            }
            est += total;
            layers.push(layer);
            Some((None, head))
        } else {
            None
        };
        // drafts read a Q4_K copy of the LM head (about half the bytes of the target's head); targets keep `output`
        let draft_head = (mtp.is_some() && !opts.draft_full_head).then(|| {
            let name = if find(&files, "output.weight").is_some() { "output.weight" } else { "token_embd.weight" };
            let (_, f, t) = find(&files, name).unwrap();
            let (k, rows) = (t.ne[0] as u32, t.ne[1] as usize);
            if !k.is_multiple_of(256) {
                die!("qwen4exp: {name}: K={k} cannot hold a Q4_K draft head");
            }
            let bytes = rows * (k as usize / 256) * 144;
            let mut al = dense_alloc(&vk, &mut pool, &mut gpu_bytes);
            al.min_chunk = bytes;
            let (q, host) = al.alloc(bytes);
            requant_rows_q4k(f, t, rows, host);
            est += align256(bytes);
            GpuMat { ty: T_Q4_K, k, m: rows as u32, q, blk_row: k / 256, es_q: bytes as u64, ..Default::default() }
        });
        let mtp = mtp.map(|(f, head)| {
            if let Some(f) = f {
                files.push(f);
            }
            head
        });
        // the upload read the dense weights through the page cache; release it, and keep kernel readahead
        // out of the random PLE row gathers
        for f in &files {
            // SAFETY: advisory calls on this file's own descriptor and mapping
            unsafe {
                libc::posix_fadvise(f.fd, 0, 0, libc::POSIX_FADV_DONTNEED);
                libc::madvise(f.as_slice().as_ptr() as *mut libc::c_void, f.map_size, libc::MADV_DONTNEED);
            }
        }
        if let Some((fi, t)) = &ple_table {
            let f = &files[*fi];
            let pg = 4096usize;
            let lo = t.file_offset & !(pg - 1);
            let hi = (t.file_offset + t.nbytes).min(f.map_size);
            // SAFETY: page-aligned sub-range of the live mapping
            unsafe { libc::madvise(f.as_slice().as_ptr().add(lo) as *mut libc::c_void, hi - lo, libc::MADV_RANDOM) };
        }
        if verbose {
            let mut types = std::collections::BTreeMap::new();
            for t in files.iter().flat_map(|f| f.tensors.iter()) {
                *types.entry(qtype(t.ty).name).or_insert(0usize) += 1;
            }
            eprintln!(
                "qwen4exp: {} layers ({} GDN, {} QSA), embd {}, {} experts ({} used), hc {}x rank {}, {} tensors in {} file(s) {:?}",
                hp.n_layer,
                hp.is_recurrent.iter().filter(|&&r| r).count(),
                hp.is_recurrent.iter().filter(|&&r| !r).count(),
                hp.n_embd,
                hp.n_expert,
                hp.n_used,
                hp.hc,
                hp.hc_rank,
                used.len(),
                files.len(),
                types
            );
            eprintln!(
                "qwen4exp: weights {:.1} MiB on GPU (estimate {:.1} MiB), routed experts {:.1} MiB {}, loaded in {:.2} s",
                gpu_bytes as f64 / 1048576.0,
                est as f64 / 1048576.0,
                expert_bytes as f64 / 1048576.0,
                if stream { "streamed" } else { "resident" },
                now_s() - t0
            );
        }
        Self { hp, files, layers, head_mix, output, mtp, draft_head, tok_embd, ple_table, expert_src, gpu_bytes, est_bytes: est, _pool: pool }
    }

    /// f32 token embedding row (dequantized on the CPU from the mmap)
    pub fn embed(&self, id: i32, out: &mut [f32]) {
        let (fi, t) = &self.tok_embd;
        let rb = row_bytes(t.ty, t.ne[0]);
        let data = self.files[*fi].tensor_data(t);
        if id < 0 || id as usize >= self.hp.n_vocab {
            die!("token id {id} out of range");
        }
        dequant_row(t.ty, &data[id as usize * rb..(id as usize + 1) * rb], out, self.hp.n_embd);
    }

    /// PLE n-gram embeddings of `toks` (preceded by `prev`, oldest first):
    /// `out[t]` = the `n_heads` table rows of token t, head-major. When `gather` is Some, reads unique rows
    /// in ascending file order via O_DIRECT + io_uring (zero OS page-cache bloat, parallel NVMe QD);
    /// otherwise falls back to mmap.
    pub(crate) fn ple_embed(
        &self, prev: &[i32], toks: &[i32], out: &mut [f32], gather: Option<&mut crate::model::DirectGather>, rows: &mut PleRows,
    ) {
        let (Some(p), Some((fi, t))) = (self.hp.ple.as_ref(), self.ple_table.as_ref()) else { die!("qwen4exp: no PLE table") };
        let hd = p.head_dim;
        let rb = row_bytes(t.ty, hd as i64);
        rows.prepare(p, prev, toks, t.ne[1] as u64);
        let mut decode = |group: &[(usize, usize)], bytes: &[u8]| {
            let first = group[0].1 * hd;
            dequant_row(t.ty, bytes, &mut out[first..first + hd], hd);
            for &(_, idx) in &group[1..] {
                out.copy_within(first..first + hd, idx * hd);
            }
        };
        let groups = || rows.order.chunk_by(|a, b| a.0 == b.0);
        if let Some(g) = gather {
            rows.offsets.clear();
            rows.offsets.extend(groups().map(|group| (t.file_offset + group[0].0 * rb) as u64));
            // read_rows delivers callbacks in offset order even when completions arrive out of order.
            let mut pending = groups();
            g.read_rows(&rows.offsets, rb, |_, bytes| decode(pending.next().unwrap(), bytes));
        } else {
            let data = self.files[*fi].tensor_data(t);
            for group in groups() {
                let start = group[0].0 * rb;
                decode(group, &data[start..start + rb]);
            }
        }
    }
}

#[derive(Default)]
pub(crate) struct PleRows {
    // (table row, destination slot), grouped in file order
    order: Vec<(usize, usize)>,
    offsets: Vec<u64>,
}

impl PleRows {
    fn prepare(&mut self, p: &PleParams, prev: &[i32], toks: &[i32], n_rows: u64) {
        self.order.clear();
        self.order.reserve(toks.len() * p.n_heads);
        for (i, &tok) in toks.iter().enumerate() {
            let mut mixed = (tok as u64).wrapping_mul(p.multipliers[0]);
            let mut cut = false;
            for s in 1..p.ngram {
                let earlier = if s <= i {
                    toks[i - s]
                } else {
                    prev.len().checked_sub(s - i).map_or(p.eos, |j| prev[j])
                };
                cut |= earlier < 0 || earlier == p.eos;
                let id = if cut { p.eos } else { earlier };
                mixed ^= (id as u64).wrapping_mul(p.multipliers[s]);
                for h in (s - 1) * p.heads_per_ngram..s * p.heads_per_ngram {
                    let row = mixed % p.head_vocab[h] + p.head_offsets[h];
                    if row >= n_rows {
                        die!("qwen4exp: PLE row {row} out of range");
                    }
                    self.order.push((row as usize, self.order.len()));
                }
            }
        }
        if toks.len() > 1 {
            self.order.sort_unstable_by_key(|&(r, _)| r);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{PleParams, PleRows};

    fn test_ple() -> PleParams {
        PleParams {
            layer: 1,
            ngram: 3,
            heads_per_ngram: 2,
            n_heads: 4,
            head_dim: 4,
            conv_kernel: 2,
            eos: 99,
            multipliers: vec![131, 257, 521],
            head_offsets: vec![0, 100, 200, 300],
            head_vocab: vec![97, 89, 83, 79],
        }
    }

    fn expand(p: &PleParams, prev: &[i32], toks: &[i32]) -> Vec<usize> {
        let mut rows = PleRows::default();
        rows.prepare(p, prev, toks, 400);
        assert!(rows.order.windows(2).all(|w| w[0].0 <= w[1].0));
        let mut out = vec![usize::MAX; toks.len() * p.n_heads];
        for (row, idx) in rows.order {
            out[idx] = row;
        }
        out
    }

    #[test]
    fn ple_dedup_matches_chunked_history_and_eos_cuts() {
        let p = test_ple();
        let toks = [10, 20, 30, 10, 20, 30, 99, 10, 20, 30, 99, 99, 10, 20];
        let full = expand(&p, &[], &toks);
        assert_eq!(&full[8..12], &full[20..24]);
        // Verify EOS cuts predecessor leakage across chunk boundaries (chunk sizes 1..=5).
        for cs in 1..=5 {
            let mut hist = Vec::new();
            let mut got = Vec::new();
            for chunk in toks.chunks(cs) {
                got.extend_from_slice(&expand(&p, &hist, chunk));
                hist.extend_from_slice(chunk);
                let drop = hist.len().saturating_sub(p.ngram - 1);
                hist.drain(..drop);
            }
            assert_eq!(got, full, "chunk size {cs} diverged from full lookup");
        }
        assert_eq!(expand(&p, &[], &[20]), expand(&p, &[30, 99], &[20]));
        assert_ne!(expand(&p, &[], &[20]), expand(&p, &[30, 10], &[20]));
    }
}
