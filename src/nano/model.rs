use super::{attention, gdp, storage::Source};
use crate::die;
use crate::gguf::{GgufFile, GgufTensor, T_F32, T_Q4_K, T_Q6_K, T_Q8_0, row_bytes};
use crate::model::{Allocator, Chunk, GpuMat, RequantQ4k, dense_alloc, dequant_row, requant_rows_q4k, upload_mat};
use crate::qwen4::model::model_shards;
use crate::vk::VkContext;
use std::sync::Arc;

#[derive(Default)]
pub(super) struct Options {
    pub ctx: usize,
    pub batch: usize,
    pub tq4: bool,
    pub requant: bool,
    pub prefetch: bool,
    pub draft_q4: bool,
    pub ngram: bool,
    pub cache: Option<usize>,
    pub mem: Option<usize>,
    pub mtp: Option<String>,
    pub mmproj: Option<String>,
    pub vocab: usize,
    pub auto: bool,
    pub draft: usize,
    pub suffix: bool,
    pub confidence: f32,
    pub slots: usize,
    pub profile: bool,
}

pub(super) struct Mix {
    pub read: u64,
    pub norm: u64,
    pub write: u64,
    pub mix: u64,
}

pub(super) enum Mixer {
    Gdp { w: gdp::Weights, qkv: Vec<GpuMat>, gate: GpuMat, ab: Vec<GpuMat> },
    Mqa(attention::Weights),
}

pub(super) struct Moe {
    pub shortcut: u64,
    pub pre_norm: u64,
    pub router: u64,
    pub bias: u64,
    pub down: GpuMat,
    pub norm: u64,
    pub up: GpuMat,
    pub experts: usize,
}

pub(super) struct Ffn {
    pub up: GpuMat,
    pub down: GpuMat,
    pub moe: Option<Moe>,
}

pub(super) struct Layer {
    pub attn: Mix,
    pub mixer: Mixer,
    pub out: GpuMat,
    pub ffn: Option<(Mix, Ffn)>,
}

pub(super) struct Draft {
    pub enorm: u64,
    pub hnorm: u64,
    pub proj: GpuMat,
    pub attn_norm: u64,
    pub attn: attention::Weights,
    pub out: GpuMat,
    pub ffn_norm: u64,
    pub ffn: Ffn,
    pub norm: u64,
}

pub(super) struct Model {
    pub files: Vec<GgufFile>,
    pub weights: Vec<Chunk>,
    pub sources: Vec<[Source; 2]>,
    pub projections: Vec<([GpuMat; 2], u64)>,
    pub layers: Vec<Layer>,
    pub draft: Option<Draft>,
    pub read: u64,
    pub norm: u64,
    pub output: GpuMat,
    pub draft_output: GpuMat,
    pub prefetch: bool,
    embedding: (usize, usize),
}

fn architecture(f: &GgufFile) -> usize {
    if f.get_str("general.architecture") != "nemochonk" {
        die!("{}: not a NemoChonk model", f.path);
    }
    for (name, want) in [
        ("embedding_length", 3072),
        ("attention.head_count", 16),
        ("attention.key_length", 256),
        ("attention.value_length", 256),
        ("attention.indexer.head_count", 4),
        ("attention.indexer.key_length", 128),
        ("attention.indexer.top_k", 2048),
        ("ssm.conv_kernel", 4),
        ("ssm.group_count", 24),
        ("ssm.state_size", 128),
        ("ssm.time_step_rank", 24),
        ("ssm.inner_size", 1536),
        ("hyper_connection.count", 3),
        ("expert_count", 512),
        ("expert_used_count", 10),
        ("expert_shared_count", 1),
        ("expert_gating_func", 2),
        ("moe_latent_size", 768),
    ] {
        let got = f.get_int(&format!("nemochonk.{name}"));
        if got != want {
            die!("Mistral 5 Nano requires {name}={want}, got {got}");
        }
    }
    if f.get_str("nemochonk.router_bias_space") != "score"
        || !f.get_bool_or("nemochonk.expert_weights_norm", false)
        || (f.get_float("nemochonk.expert_weights_scale") as f32) != 3.16
        || (f.get_float("nemochonk.attention.layer_norm_rms_epsilon") as f32) != 1e-5
        || (f.get_float("nemochonk.attention.layer_norm_epsilon") as f32) != 1e-6
        || f.get_float_or("nemochonk.ssm.decay_min", 0.) < 0.
    {
        die!("incompatible NemoChonk router, normalization or decay settings");
    }
    let total = f.get_int("nemochonk.block_count");
    let extra = f.get_int_or("nemochonk.nextn_predict_layers", 0);
    if !(0..=1).contains(&extra) || !(1..=40).contains(&(total - extra)) {
        die!("invalid Nano layer count");
    }
    for key in ["attention.head_count_kv", "feed_forward_length", "expert_feed_forward_length"] {
        if f.get_int_arr(&format!("nemochonk.{key}")).len() != total as usize {
            die!("invalid Nano {key} length");
        }
    }
    (total - extra) as usize
}

struct Loader<'a, 'b> {
    files: &'a [GgufFile],
    al: Allocator<'b>,
    rq: Option<RequantQ4k>,
    sources: Vec<[Source; 2]>,
    prefix: String,
}

impl<'a> Loader<'a, '_> {
    fn find(&self, name: &str, dims: [i64; 3]) -> (usize, &'a GgufTensor) {
        let key = format!("{}{name}", self.prefix);
        let (i, t) = self
            .files
            .iter()
            .enumerate()
            .find_map(|(i, f)| f.find(&key).map(|t| (i, t)))
            .unwrap_or_else(|| die!("missing tensor {key}"));
        if t.ne != [dims[0], dims[1], dims[2], 1] {
            die!("{key}: expected {dims:?}, got {:?}", t.ne);
        }
        (i, t)
    }

    fn small(&mut self, name: &str, k: i64, m: i64) -> u64 {
        let (i, t) = self.find(name, [k, m, 1]);
        if t.ty == T_F32 {
            return self.al.upload_f32(&self.files[i], t);
        }
        let n = (k * m) as usize;
        let (addr, p) = self.al.alloc(n * 4);
        // SAFETY: fresh aligned allocation of n floats. HC mix is commonly stored as nine halves.
        let dst = unsafe { std::slice::from_raw_parts_mut(p.cast(), n) };
        dequant_row(t.ty, self.files[i].tensor_data(t), dst, n);
        addr
    }

    fn vec(&mut self, name: &str, k: i64) -> u64 {
        self.small(name, k, 1)
    }

    fn mat(&mut self, name: &str, k: i64, m: i64) -> GpuMat {
        let (i, t) = self.find(name, [k, m, 1]);
        let rq = if name.starts_with("attn_") { self.rq.as_ref() } else { None };
        upload_mat(&self.files[i], &[t], false, rq, &mut self.al)
    }

    fn draft_head(&mut self, output: GpuMat) -> GpuMat {
        if output.ty == T_Q4_K {
            return output;
        }
        let (i, t) = self.find("output.weight", [output.k as i64, output.m as i64, 1]);
        let f = &self.files[i];
        if matches!(t.ty, T_Q8_0 | T_Q6_K) {
            return upload_mat(f, &[t], false, Some(&RequantQ4k::new(f)), &mut self.al);
        }
        let (k, m) = (output.k, output.m);
        let bytes = row_bytes(T_Q4_K, k as i64) * m as usize;
        let (q, host) = self.al.alloc(bytes);
        requant_rows_q4k(f, t, m as usize, host);
        GpuMat { ty: T_Q4_K, k, m, q, blk_row: k / 256, es_q: bytes as u64, ..Default::default() }
    }

    // Merge consecutive projections when their quant and shard agree. Otherwise
    // retain distinct matrices and use the same interleaved destination stride.
    fn stack(&mut self, parts: &[(&str, i64)]) -> Vec<GpuMat> {
        let refs: Vec<_> = parts.iter().map(|&(name, m)| self.find(name, [3072, m, 1])).collect();
        if refs.iter().all(|(i, t)| *i == refs[0].0 && t.ty == refs[0].1.ty) {
            let tensors: Vec<_> = refs.iter().map(|r| r.1).collect();
            let rq = if parts[0].0.starts_with("attn_") { self.rq.as_ref() } else { None };
            vec![upload_mat(&self.files[refs[0].0], &tensors, false, rq, &mut self.al)]
        } else {
            parts.iter().map(|&(name, m)| self.mat(name, 3072, m)).collect()
        }
    }

    fn mix(&mut self, which: &str) -> Mix {
        Mix {
            read: self.vec(&format!("hc_{which}_read.weight"), 3),
            norm: self.vec(&format!("{which}_norm.weight"), 3072),
            write: self.vec(&format!("hc_{which}_write.weight"), 3),
            mix: self.small(&format!("hc_{which}_mix.weight"), 3, 3),
        }
    }

    fn mqa(&mut self) -> attention::Weights {
        attention::Weights {
            q: self.mat("attn_q.weight", 3072, 4096),
            k: self.mat("attn_k.weight", 3072, 256),
            v: self.mat("attn_v.weight", 3072, 256),
            index_q: self.mat("indexer.attn_q_b.weight", 3072, 512),
            index_k: self.mat("indexer.attn_k.weight", 3072, 128),
            index_proj: self.mat("indexer.proj.weight", 3072, 4),
            q_norm: self.vec("indexer.q_norm.weight", 3072),
            q_bias: self.vec("indexer.q_norm.bias", 3072),
            k_norm: self.vec("indexer.k_norm.weight", 128),
            k_bias: self.vec("indexer.k_norm.bias", 128),
        }
    }

    fn ffn(&mut self, routed: bool, draft: bool) -> Ffn {
        if !routed {
            return Ffn {
                up: self.mat("ffn_up.weight", 3072, 12288),
                down: self.mat("ffn_down.weight", 12288, 3072),
                moe: None,
            };
        }
        let pair = [("ffn_up_exps.weight", 768, 4096), ("ffn_down_exps.weight", 4096, 768)].map(|(name, k, m)| {
            let (i, t) = self.find(name, [k, m, 512]);
            Source::new(i, self.files[i].tensors.iter().position(|v| std::ptr::eq(v, t)).unwrap(), t)
        });
        let experts = self.sources.len();
        self.sources.push(pair);
        let pre_norm = if draft
            && !self.files.iter().any(|f| f.find(&format!("{}ffn_pre_exp_norm.weight", self.prefix)).is_some())
        {
            0
        } else {
            self.vec("ffn_pre_exp_norm.weight", 3072)
        };
        let moe = Moe {
            shortcut: if draft { 0 } else { self.vec("hc_moe_read.weight", 3) },
            pre_norm,
            router: self.small("ffn_gate_inp.weight", 3072, 512),
            bias: self.vec("exp_probs_b.bias", 512),
            down: self.mat("ffn_latent_down.weight", 3072, 768),
            norm: self.vec("ffn_routed_norm.weight", 768),
            up: self.mat("ffn_latent_up.weight", 768, 3072),
            experts,
        };
        Ffn {
            up: self.mat("ffn_up_shexp.weight", 3072, 4096),
            down: self.mat("ffn_down_shexp.weight", 4096, 3072),
            moe: Some(moe),
        }
    }
}

impl Model {
    pub fn load(first: GgufFile, vk: &Arc<VkContext>, opt: &Options, vocab: usize) -> Self {
        let count = architecture(&first);
        if opt.ctx > first.get_int("nemochonk.context_length") as usize {
            die!("requested context exceeds Nano context length");
        }
        let embedded = first.get_int_or("nemochonk.nextn_predict_layers", 0) == 1;
        let mut files = model_shards(first);
        if opt.draft > 0
            && let Some(path) = &opt.mtp
        {
            let f = GgufFile::open(path);
            if embedded || architecture(&f) != count || f.get_int_or("nemochonk.nextn_predict_layers", 0) != 1 {
                die!("--mtp: expected a matching sidecar and a target without embedded MTP");
            }
            files.extend(model_shards(f));
        }
        let mut weights = Vec::new();
        let mut bytes = 0;
        let mut al = dense_alloc(vk, &mut weights, &mut bytes);
        al.min_chunk = 64 << 20;
        let mut l = Loader {
            files: &files,
            al,
            rq: opt.requant.then(|| RequantQ4k::new(&files[0])),
            sources: vec![],
            prefix: String::new(),
        };
        let (fi, t) = l.find("token_embd.weight", [3072, vocab as i64, 1]);
        let embedding = (fi, files[fi].tensors.iter().position(|v| std::ptr::eq(v, t)).unwrap());
        let output = l.mat("output.weight", 3072, vocab as i64);
        let use_mtp = opt.draft > 0 && (embedded || opt.mtp.is_some());
        if opt.draft_q4 && opt.draft > 0 && !use_mtp {
            die!("--draft-q4 requires an embedded MTP layer or --mtp FILE");
        }
        let draft_output = if use_mtp && opt.draft_q4 { l.draft_head(output) } else { output };
        let read = l.vec("hc_head_read.weight", 3);
        let norm = l.vec("output_norm.weight", 3072);
        let arr = |s: &str| files[0].get_int_arr(&format!("nemochonk.{s}"));
        let (kv, ff, exp) =
            (arr("attention.head_count_kv"), arr("feed_forward_length"), arr("expert_feed_forward_length"));
        let mut layers = Vec::with_capacity(count);
        for i in 0..count {
            l.prefix = format!("blk.{i}.");
            let attn = l.mix("attn");
            let mixer = match kv[i] {
                0 => Mixer::Gdp {
                    w: gdp::Weights {
                        conv: l.small("ssm_conv1d.weight", 4, 16896),
                        a: l.vec("ssm_a.weight", 24),
                        dt: l.vec("ssm_dt.bias", 24),
                        norm: l.vec("ssm_norm.weight", 1536),
                    },
                    qkv: l.stack(&[("attn_q.weight", 3072), ("attn_k.weight", 9216), ("attn_v.weight", 4608)]),
                    gate: l.mat("attn_gate.weight", 3072, 1536),
                    ab: l.stack(&[("ssm_alpha.weight", 24), ("ssm_beta.weight", 72)]),
                },
                1 => Mixer::Mqa(l.mqa()),
                n => die!("blk.{i}: unsupported KV head count {n}"),
            };
            let out = l.mat("attn_output.weight", if kv[i] == 0 { 1536 } else { 4096 }, 3072);
            let ffn = match (ff[i], exp[i]) {
                (0, 0) => None,
                (12288, 0) | (0, 4096) => Some((l.mix("ffn"), l.ffn(exp[i] != 0, false))),
                _ => die!("blk.{i}: invalid Nano FFN sizes"),
            };
            layers.push(Layer { attn, mixer, out, ffn });
        }
        let draft = use_mtp.then(|| {
            l.prefix = format!("blk.{count}.");
            Draft {
                enorm: l.vec("nextn.enorm.weight", 3072),
                hnorm: l.vec("nextn.hnorm.weight", 3072),
                proj: l.mat("nextn.eh_proj.weight", 6144, 3072),
                attn_norm: l.vec("attn_norm.weight", 3072),
                attn: l.mqa(),
                out: l.mat("attn_output.weight", 4096, 3072),
                ffn_norm: l.vec("ffn_norm.weight", 3072),
                ffn: l.ffn(true, true),
                norm: l.vec("nextn.shared_head_norm.weight", 3072),
            }
        });
        let sources = l.sources;
        Self {
            files,
            weights,
            sources,
            projections: vec![],
            layers,
            draft,
            read,
            norm,
            output,
            draft_output,
            prefetch: opt.prefetch,
            embedding,
        }
    }

    pub fn embed(&self, ids: &[i32], dst: &mut [u8]) {
        let (fi, ti) = self.embedding;
        let f = &self.files[fi];
        let t = &f.tensors[ti];
        let data = f.tensor_data(t);
        let rb = row_bytes(t.ty, 3072);
        let mut row = [0f32; 3072];
        for (&id, out) in ids.iter().zip(dst.chunks_exact_mut(3072 * 4)) {
            let off = id as usize * rb;
            dequant_row(t.ty, &data[off..off + rb], &mut row, 3072);
            out.copy_from_slice(crate::util::as_bytes(&row));
        }
    }
}
