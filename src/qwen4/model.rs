//! `qwen4exp` (Qwen3.8-Flash-Next) weights: GGUF metadata, tensor map and GPU upload.
//!
//! Layout follows llama.cpp `src/models/qwen4exp.cpp`: a 4-stream hyper-connection residual, Gated DeltaNet
//! layers (`L % interval != interval - 1`) and QSA full-attention layers, a routed MoE plus one shared expert
//! per layer, and a layer-1 PLE n-gram embedding. Token embeddings and the PLE table stay in the mmap (CPU).
use std::collections::BTreeSet;
use std::sync::Arc;

use crate::die;
use crate::gguf::{GgufFile, GgufTensor, T_F32, qtype, row_bytes};
use crate::model::{
    Allocator, CHUNK_BYTES, Chunk, GpuMat, align256, dense_alloc, dequant_row, has_gpu_kernel, mat_plane_sizes,
    upload_mat,
};
use crate::util::now_s;
use crate::vk::VkContext;

/// Model families the binary can run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Arch {
    Inkling2Loop,
    Qwen4Exp,
}

impl Arch {
    pub fn of(file: &GgufFile) -> Self {
        match file.get_str("general.architecture") {
            "inkling2_loop" | "inkling2" => Self::Inkling2Loop,
            "qwen4exp" => Self::Qwen4Exp,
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
    fn load(f: &GgufFile) -> Self {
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
            n_vocab: f.tensor("token_embd.weight").ne[1] as usize,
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

/// One hyper-connection mixer: grouped RMSNorm gamma [hc * n_embd], low-rank down / up, optional per-stream inject.
#[derive(Clone, Copy, Debug, Default)]
pub struct HcMix {
    pub norm: u64,
    pub down: GpuMat,
    pub up: GpuMat,
    pub inject: Option<GpuMat>,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Gdn {
    pub qkv: GpuMat,
    pub z: GpuMat,
    /// [beta | alpha] rows
    pub ba: GpuMat,
    /// f32 [conv_dim][conv_kernel]
    pub conv: u64,
    pub dt_bias: u64,
    pub a: u64,
    pub norm: u64,
    pub out: GpuMat,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Qsa {
    /// [q | gate] interleaved per head
    pub wq: GpuMat,
    /// [k | v] rows
    pub wkv: GpuMat,
    pub q_norm: u64,
    pub k_norm: u64,
    pub wo: GpuMat,
    /// [indexer q | indexer k] rows
    pub idx_qk: GpuMat,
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
    /// f32 [n_expert][n_embd]
    pub router: u64,
    /// per expert [gate rows | up rows]
    pub exp_gu: GpuMat,
    pub exp_down: GpuMat,
    /// [gate | up] rows
    pub sh_gu: GpuMat,
    pub sh_down: GpuMat,
    /// f32 [n_embd]
    pub sh_gate: u64,
}

pub struct Q4Model {
    pub hp: Q4Params,
    pub file: GgufFile,
    pub layers: Vec<Q4Layer>,
    pub head_mix: HcMix,
    pub output: GpuMat,
    pub tok_embd: GgufTensor,
    pub ple_table: Option<GgufTensor>,
    /// weight bytes placed on the GPU, and the pre-upload estimate of the same
    pub gpu_bytes: usize,
    pub est_bytes: usize,
    _pool: Vec<Chunk>,
}

/// Bytes `upload_mat` places for these parts (same plane rules, before any allocation).
fn mat_bytes(parts: &[&GgufTensor]) -> usize {
    let p0 = parts[0];
    let (k, e) = (p0.ne[0] as u32, p0.ne[2].max(1) as usize);
    let m: i64 = parts.iter().map(|p| p.ne[1]).sum();
    if p0.ty == T_F32 || !has_gpu_kernel(p0.ty) {
        return align256(m as usize * k as usize * 2 * e);
    }
    let (_, q, s, h) = mat_plane_sizes(p0.ty, k, m as u32, &p0.name);
    [q, s, h].iter().filter(|&&b| b != 0).map(|&b| align256(b as usize * e)).sum()
}

/// Walks the tensor map; without an allocator it only sums the bytes (the sizing pass).
struct Loader<'f, 'a> {
    f: &'f GgufFile,
    al: Option<Allocator<'a>>,
    used: BTreeSet<String>,
    est: usize,
}

impl<'f> Loader<'f, '_> {
    fn t(&mut self, name: &str) -> &'f GgufTensor {
        let Some(t) = self.f.find(name) else { die!("qwen4exp: missing tensor {name}") };
        self.used.insert(name.to_string());
        t
    }

    fn opt(&mut self, name: &str) -> Option<&'f GgufTensor> {
        self.f.find(name).is_some().then(|| self.t(name))
    }

    fn mat(&mut self, names: &[&str]) -> GpuMat {
        let parts: Vec<&GgufTensor> = names.iter().map(|n| self.t(n)).collect();
        self.est += mat_bytes(&parts);
        match self.al.as_mut() {
            Some(al) => upload_mat(self.f, &parts, false, None, al),
            None => GpuMat::default(),
        }
    }

    /// f32 vector or small f32-converted matrix (norm gammas, conv kernels, router), row-major as in the file
    fn f32(&mut self, name: &str) -> u64 {
        let t = self.t(name);
        let n = (t.ne[0] * t.ne[1].max(1) * t.ne[2].max(1)) as usize;
        self.est += align256(n * 4);
        let Some(al) = self.al.as_mut() else { return 0 };
        if t.ty == T_F32 {
            return al.upload_f32(self.f, t);
        }
        let mut v = vec![0f32; n];
        let rows = n / t.ne[0] as usize;
        let rb = row_bytes(t.ty, t.ne[0]);
        let data = self.f.tensor_data(t);
        for r in 0..rows {
            let k = t.ne[0] as usize;
            dequant_row(t.ty, &data[r * rb..(r + 1) * rb], &mut v[r * k..(r + 1) * k], k);
        }
        let (addr, host) = al.alloc(n * 4);
        // SAFETY: fresh host-mapped allocation of n f32
        unsafe { std::ptr::copy_nonoverlapping(v.as_ptr() as *const u8, host, n * 4) };
        addr
    }

    fn hc_mix(&mut self, p: &str, inject: bool) -> HcMix {
        HcMix {
            norm: self.f32(&format!("{p}_norm.weight")),
            down: self.mat(&[&format!("{p}_down.weight")]),
            up: self.mat(&[&format!("{p}_up.weight")]),
            inject: inject.then(|| self.mat(&[&format!("{p}_inject.weight")])),
        }
    }

    fn layers(&mut self, hp: &Q4Params) -> Vec<Q4Layer> {
        let mut layers = Vec::with_capacity(hp.n_layer);
        for il in 0..hp.n_layer {
            let b = |s: &str| format!("blk.{il}.{s}");
            let mut l = Q4Layer { attn_mix: self.hc_mix(&b("hc_attn"), true), ffn_mix: self.hc_mix(&b("hc_ffn"), true), ..Default::default() };
            if hp.is_recurrent[il] {
                l.gdn = Some(Gdn {
                    qkv: self.mat(&[&b("attn_qkv.weight")]),
                    z: self.mat(&[&b("attn_gate.weight")]),
                    ba: self.mat(&[&b("ssm_beta.weight"), &b("ssm_alpha.weight")]),
                    conv: self.f32(&b("ssm_conv1d.weight")),
                    dt_bias: self.f32(&b("ssm_dt.bias")),
                    a: self.f32(&b("ssm_a")),
                    norm: self.f32(&b("ssm_norm.weight")),
                    out: self.mat(&[&b("ssm_out.weight")]),
                });
            } else {
                l.qsa = Some(Qsa {
                    wq: self.mat(&[&b("attn_q.weight")]),
                    wkv: self.mat(&[&b("attn_k.weight"), &b("attn_v.weight")]),
                    q_norm: self.f32(&b("attn_q_norm.weight")),
                    k_norm: self.f32(&b("attn_k_norm.weight")),
                    wo: self.mat(&[&b("attn_output.weight")]),
                    idx_qk: self.mat(&[&b("indexer.q_proj.weight"), &b("indexer.k_proj.weight")]),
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
            l.router = self.f32(&b("ffn_gate_inp.weight"));
            l.exp_gu = self.mat(&[&b("ffn_gate_exps.weight"), &b("ffn_up_exps.weight")]);
            l.exp_down = self.mat(&[&b("ffn_down_exps.weight")]);
            if self.opt(&b("ffn_up_shexp.weight")).is_some() {
                l.sh_gu = self.mat(&[&b("ffn_gate_shexp.weight"), &b("ffn_up_shexp.weight")]);
                l.sh_down = self.mat(&[&b("ffn_down_shexp.weight")]);
                l.sh_gate = self.f32(&b("ffn_gate_inp_shexp.weight"));
            }
            layers.push(l);
        }
        layers
    }

    fn head(&mut self) -> (HcMix, GpuMat) {
        let mix = self.hc_mix("output_hc", false);
        let output = if self.opt("output.weight").is_some() { self.mat(&["output.weight"]) } else { self.mat(&["token_embd.weight"]) };
        self.t("token_embd.weight");
        self.opt("per_layer_token_embd.weight");
        (mix, output)
    }
}

impl Q4Model {
    pub fn load(path: &str, vk: Arc<VkContext>, verbose: bool) -> Self {
        let t0 = now_s();
        let file = GgufFile::open(path);
        if Arch::of(&file) != Arch::Qwen4Exp {
            die!("{path}: not a qwen4exp model");
        }
        let hp = Q4Params::load(&file);
        // sizing pass, then one buffer of exactly that size (2 GiB chunks beyond it)
        let mut dry = Loader { f: &file, al: None, used: BTreeSet::new(), est: 0 };
        dry.layers(&hp);
        dry.head();
        let est = dry.est;
        let mut pool = Vec::new();
        let mut gpu_bytes = 0usize;
        let (layers, head_mix, output, used) = {
            let mut al = dense_alloc(&vk, &mut pool, &mut gpu_bytes);
            al.min_chunk = est.min(CHUNK_BYTES);
            let mut ld = Loader { f: &file, al: Some(al), used: BTreeSet::new(), est: 0 };
            let layers = ld.layers(&hp);
            let (head_mix, output) = ld.head();
            (layers, head_mix, output, ld.used)
        };
        let tok_embd = file.tensor("token_embd.weight").clone();
        let ple_table = file.find("per_layer_token_embd.weight").cloned();
        let unmapped: Vec<&str> =
            file.tensors.iter().map(|t| t.name.as_str()).filter(|n| !used.contains(*n)).collect();
        if !unmapped.is_empty() {
            die!("qwen4exp: {} unmapped tensors: {}", unmapped.len(), unmapped.join(", "));
        }
        if verbose {
            let mut types = std::collections::BTreeMap::new();
            for t in &file.tensors {
                *types.entry(qtype(t.ty).name).or_insert(0usize) += 1;
            }
            eprintln!(
                "qwen4exp: {} layers ({} GDN, {} QSA), embd {}, {} experts ({} used), hc {}x rank {}, {} tensors {:?}",
                hp.n_layer,
                hp.is_recurrent.iter().filter(|&&r| r).count(),
                hp.is_recurrent.iter().filter(|&&r| !r).count(),
                hp.n_embd,
                hp.n_expert,
                hp.n_used,
                hp.hc,
                hp.hc_rank,
                file.tensors.len(),
                types
            );
            eprintln!(
                "qwen4exp: weights {:.1} MiB on GPU (estimate {:.1} MiB), loaded in {:.2} s",
                gpu_bytes as f64 / 1048576.0,
                est as f64 / 1048576.0,
                now_s() - t0
            );
        }
        Self { hp, file, layers, head_mix, output, tok_embd, ple_table, gpu_bytes, est_bytes: est, _pool: pool }
    }

    /// f32 token embedding row (dequantized on the CPU from the mmap)
    pub fn embed(&self, id: i32, out: &mut [f32]) {
        let t = &self.tok_embd;
        let rb = row_bytes(t.ty, t.ne[0]);
        let data = self.file.tensor_data(t);
        if id < 0 || id as usize >= self.hp.n_vocab {
            die!("token id {id} out of range");
        }
        dequant_row(t.ty, &data[id as usize * rb..(id as usize + 1) * rb], out, self.hp.n_embd);
    }

    /// PLE n-gram embeddings of `toks` (preceded by `prev`, oldest first), read from the mmap:
    /// `out[t]` = the `n_heads` table rows of token t, head-major. No part of the table lives on the GPU.
    pub fn ple_embed(&self, prev: &[i32], toks: &[i32], out: &mut [f32]) {
        let (Some(p), Some(t)) = (self.hp.ple.as_ref(), self.ple_table.as_ref()) else { die!("qwen4exp: no PLE table") };
        let (hd, nh) = (p.head_dim, p.n_heads);
        let rb = row_bytes(t.ty, hd as i64);
        let data = self.file.tensor_data(t);
        let n_rows = t.ne[1] as u64;
        let at = |i: usize, s: usize| -> Option<i32> {
            // token s positions before toks[i]
            if s <= i { Some(toks[i - s]) } else { prev.len().checked_sub(s - i).map(|j| prev[j]) }
        };
        let mut ctx = vec![0u64; p.ngram];
        for (i, &tok) in toks.iter().enumerate() {
            ctx[0] = tok as u64;
            let mut cut = false;
            for (s, c) in ctx.iter_mut().enumerate().skip(1) {
                let tk = if cut { None } else { at(i, s) };
                cut = cut || tk.is_none_or(|v| v < 0 || v == p.eos);
                *c = if cut { p.eos as u64 } else { tk.unwrap() as u64 };
            }
            for n in 2..=p.ngram {
                let mut mixed = ctx[0].wrapping_mul(p.multipliers[0]);
                for j in 1..n {
                    mixed ^= ctx[j].wrapping_mul(p.multipliers[j]);
                }
                for g in 0..p.heads_per_ngram {
                    let h = (n - 2) * p.heads_per_ngram + g;
                    let row = mixed % p.head_vocab[h] + p.head_offsets[h];
                    if row >= n_rows {
                        die!("qwen4exp: PLE row {row} out of range");
                    }
                    let r = row as usize;
                    let o = (i * nh + h) * hd;
                    dequant_row(t.ty, &data[r * rb..(r + 1) * rb], &mut out[o..o + hd], hd);
                }
            }
        }
    }
}
