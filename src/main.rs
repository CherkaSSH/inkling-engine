// inkling: inference on the Intel Arc iGPU (Vulkan).
mod download;
use std::collections::{BTreeMap, HashSet};
use std::io::{BufRead, Write};
use std::path::Path;
use std::sync::Arc;

use inkling::chat::effort_text;
use inkling::die;
use inkling::dflash::DFlash;
use inkling::qwen4::model::Arch;
use inkling::dspark::Dspark;
use inkling::engine::{Engine, KvType};
use inkling::generate::{DraftOptions, Drafter, decode_tokens, warmup_engine};
use inkling::gguf::GgufFile;
use inkling::model::{Model, ModelOptions, MoeCacheStats};
use inkling::sampler::{Sampler, SamplerParams};
use inkling::server::{ServerOptions, run_server};
use inkling::suffix::SuffixProposer;
use inkling::tokenizer::Tokenizer;
use inkling::twodsd::{TwodsdExecutor, TwodsdOptions, twodsd_readout_depths};
use inkling::twodsd_drafter::TwodsdDrafter;
use inkling::twodsd_runner::TwodsdRunner;
use inkling::util::now_s;
use inkling::vk::VkContext;

const K_DEFAULT_MODEL: &str = "~/models/Inkling-2-Mini-GGUF/Inkling-2-Mini-NVFP4.gguf";
const K_DEFAULT_DSPARK: &str = "~/models/Inkling-2-Mini-GGUF/dspark-Inkling-2-Mini-Q8_0.gguf";
const K_DEFAULT_2DSD_DIR: &str = "~/models/Inkling-2-Mini-2DSD-Drafter";
const K_DEFAULT_DFLASH_DIR: &str = "~/models/Inkling-2-Mini-DFlash2";
fn usage() {
    eprint!(
        "usage: inkling [options]\n\
  -P, --preset N       apply named preset from presets.toml (--presets to list)\n\
  --preset-file FILE   load presets from FILE instead of presets.toml\n\
  --download NAME      fetch missing preset files and exit (automatic with -P)\n\
  -m PATH              GGUF (Glimmer, Inkling, Qwen or Mistral 5 Nano; default {K_DEFAULT_MODEL})\n\
  -P glimmer           Muse Glimmer 1.5 30B, --effort low|medium|high|xhigh, --draft 0..15\n\
                       --dflash FILE for its GGUF drafter; --kv mixed for 4-bit global KV\n\
  -P glimmer-arc       --int8 group-256 activations (lossy, Intel Arc) and --draft-tree\n\
                       --draft-conf P (0..1) truncates linear Glimmer drafts instead of branching\n\
  -p TEXT              prompt (chat-formatted unless --raw)\n\
  -f FILE              read prompt from file\n\
  -i              interactive chat\n\
  -n N            max new tokens (default: rest of the context)\n\
  -c N            context size (default 16384)\n\
  --temp T        temperature (default 1.0, 0 = greedy)\n\
  --top-k K / --top-p P / --min-p P / --seed S\n\
  --effort E      thinking effort 0..0.99 (default 0.9); Nano: low, high (default) or max\n\
  --mmproj FILE   Glimmer or Nano vision projector; --image FILE adds a PNG or JPEG\n\
  --mtp FILE      Nano or Qwen MTP sidecar; --draft 0 skips the draft head\n\
  --draft-q4      Nano: use Q4_K for the MTP vocabulary head only\n\
  --prefetch      Nano: overlap streamed expert reads with the mixer and shared FFN\n\
  --ngram         Nano: try rolling 4-token lookup before MTP\n\
  --raw           feed the prompt as-is (special tokens parsed)\n\
  --bench         benchmark: --pp N prompt tokens, --tg N generated tokens\n\
  --logits FILE   write last-token logits of the prompt (f32) and exit\n\
  --tokens        print prompt token ids and exit\n\
  --profile       per-kernel GPU time for one decode step\n\
  --kbench        isolated kernel launch-shape sweep (development)\n\
  --ubatch N      prompt tokens per forward pass (1..1024, default 1024); buffers are sized for max(N, 128)\n\
  --kv TYPE       KV cache: f16 (default), tq4 / tq3 = TurboQuant 4 / 3 bit (3.8x / 4.9x smaller),\n\
                  mixed = f16 sliding-window layers + tq4 full-attention layers\n\
  --requant-attn  requantize Q8_0 attention weights to Q4_K at load time (faster decode on IQ1_S)\n\
  --mem SIZE      total memory limit (e.g. 20G, 18000M, 16.5G): reserves exact KV cache & runtime first,\n\
                  pins highest-priority MoE layers, and streams the rest from SSD via O_DIRECT LRU cache\n\
  --stream [MiB]  stream MoE experts through a GPU LRU cache (default: auto when model exceeds GPU heap;\n\
                  without MiB streams all MoE layers via a 4096 MiB cache; with MiB sets total MoE GPU budget)\n\
  --no-stream     disable automatic MoE streaming (require all weights resident on GPU)\n\
  --stream-tail-skip K     opt-in approximate decode: skip missed experts at router ranks 8-K..7 (0..7, default 0)\n\
  --stream-standin BUDGET  opt-in approximate decode: substitute resident expert if weight*logit_gap <= BUDGET (default 0)\n\
  --dspark [PATH] enable DSpark speculative decoding (default {K_DEFAULT_DSPARK})\n\
  --dflash [DIR]  enable DFlash2 speculative decoding (default {K_DEFAULT_DFLASH_DIR})\n\
  --dflash-q4     pack the DFlash2 backbone as Q4_K instead of Q8_0 (half the weights, lower acceptance)\n\
  --dflash-full-head  draft with the target LM head instead of the drafter-only Q4_K copy (slower drafting)\n\
  --draft-n N     draft tokens per step (1..7, default 3; DFlash2 default 7; with --suffix/--dflash the adaptive upper bound)\n\
  --suffix        CPU prompt lookup alone or before DFlash2 / Qwen MTP\n\
  --draft-vocab N limit neural draft projection to a dynamic vocabulary (0 = full, default)\n\
  --draft-auto    tune DFlash2 / Qwen MTP length by measured time per emitted token\n\
  --ple PATH      Qwen GSQ: use this GGUF n-gram table instead of the dedicated second shard\n\
  --2dsd [DIR|none] enable 2DSD two-dimensional speculative decoding (default: auto HF cache snapshot;\n\
                  'none' runs depth-only 2DSD without a drafter)\n\
  --2dsd-stage S  2DSD schedule: stage1, stage2a, or stage2b (default stage1 with drafter, stage2b without)\n\
  --2dsd-k N      2DSD block width including anchor (default 4 with drafter, 1 without)\n\
  --2dsd-d1 D     2DSD Stage 1 review depth in 1..R (default 1)\n\
  --2dsd-d2 D     2DSD Stage 2 review depth in d1+1..R-1 (default 2)\n\
  --2dsd-conf P   2DSD DSpark confidence cutoff in [0, 1] (default 0.5 with drafter, 0 = off)\n\
  --2dsd-vocab N  2DSD drafter hot-vocab size (default 32768, 0 = full vocab; 100% lossless)\n\
  --2dsd-q4 / --2dsd-q8  2DSD drafter backbone quantization (default q4; q8 = full Q8_0)\n\
  --2dsd-no-frozen  drop d1-rejected suffix instead of freezing (greedy stage1 only)\n\
  --2dsd-gate G   2DSD Stage 2 sampling gate: argmax (default) or threshold in [0, 1)\n\
  --serve [HOST:]PORT  OpenAI-compatible server (/v1/chat/completions, /v1/completions, /v1/models)\n\
                  with prompt caching; -n sets the default max_tokens (default: rest of the context)\n\
  --cache-slots N prompt-cache checkpoints kept by the server (default 1; each holds the conv rings and\n\
                  the sliding-window KV, ~210 MiB with f16 or mixed KV, ~65 MiB with tq4)\n\
  --idle-unload S unload MoE experts after S seconds of server inactivity (default: 300s when streaming, 0 = off)\n\
  --no-warmup     skip startup warmup in --serve and -i (compile Vulkan pipelines lazily on first turn)\n\
  -v              verbose\n"
    );
}

fn expand(p: &str) -> String {
    match p.strip_prefix('~') {
        Some(rest) => format!("{}{}", std::env::var("HOME").unwrap_or_default(), rest),
        None => p.to_string(),
    }
}

fn find_default_2dsd_dir() -> String {
    find_drafter_dir(K_DEFAULT_2DSD_DIR, "--2dsd", " or --2dsd none")
}

/// Directory (or first HF hub snapshot subdirectory) holding config.json + model.safetensors.
fn find_drafter_dir(dir: &str, flag: &str, hint: &str) -> String {
    let base = expand(dir);
    let bp = Path::new(&base);
    if bp.join("config.json").exists() && bp.join("model.safetensors").exists() {
        return base;
    }
    if bp.is_dir()
        && let Ok(rd) = std::fs::read_dir(bp)
    {
        for ent in rd.flatten() {
            let p = ent.path();
            if !p.is_dir() {
                continue;
            }
            if p.join("config.json").exists() && p.join("model.safetensors").exists() {
                return p.to_string_lossy().into_owned();
            }
        }
    }
    die!("{flag}: no drafter found under {} (pass {flag} PATH{hint})", base);
}

fn is_uint(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|c| c.is_ascii_digit())
}

/// Length of the longest leading prefix of `s` (after whitespace) that parses with `f`, like strtod/stoi.
fn parse_prefix<T>(s: &str, f: impl Fn(&str) -> Option<T>) -> Option<(T, usize)> {
    let lead = s.len() - s.trim_start().len();
    let mut end = s.len();
    while end > lead {
        if s.is_char_boundary(end)
            && let Some(v) = f(&s[lead..end])
        {
            return Some((v, end));
        }
        end -= 1;
    }
    None
}

fn stoi(s: &str) -> i64 {
    // integer prefix only (no '+'-only / float forms)
    match parse_prefix(s, |t| {
        if t.ends_with(['+', '-']) { None } else { t.parse::<i64>().ok() }
    }) {
        Some((v, _)) => v,
        None => die!("invalid integer argument '{}'", s),
    }
}

fn stoull(s: &str) -> u64 {
    match parse_prefix(s, |t| t.parse::<u64>().ok()) {
        Some((v, _)) => v,
        None => die!("invalid integer argument '{}'", s),
    }
}

fn strtod_prefix(s: &str) -> Option<(f64, usize)> {
    parse_prefix(s, |t| {
        let lc = t.to_ascii_lowercase();
        // reject forms Rust accepts but strtod would treat differently is fine; reject trailing '.'-only
        if lc.is_empty() || lc == "+" || lc == "-" { None } else { t.parse::<f64>().ok() }
    })
}

fn stod(s: &str) -> f64 {
    match strtod_prefix(s) {
        Some((v, _)) => v,
        None => die!("invalid numeric argument '{}'", s),
    }
}

fn parse_mem_bytes(s: &str) -> i64 {
    let (val, end) = strtod_prefix(s).unwrap_or((0.0, 0));
    if end == 0 || val <= 0.0 {
        die!("--mem: invalid size '{}' (expected e.g. 20G or 18000M)", s);
    }
    let suf = s[end..].to_ascii_lowercase();
    let mult = match suf.as_str() {
        "" | "g" | "gb" | "gib" => 1073741824.0, // bare number defaults to GiB
        "m" | "mb" | "mib" => 1048576.0,
        "k" | "kb" | "kib" => 1024.0,
        "b" => 1.0,
        _ => die!("--mem: unknown unit '{}' in '{}'", suf, s),
    };
    (val * mult) as i64
}

/// Engine::prefill with DSpark/DFlash2 tap injection after each ubatch chunk.
fn prefill_inject(
    m: &mut Model,
    e: &mut Engine,
    mut d: Option<&mut Dspark>,
    mut df: Option<&mut DFlash>,
    toks: &[i32],
) -> Vec<f32> {
    let end = e.pos + toks.len();
    e.prefill(m, toks, |e, p0, n| {
        if let Some(dd) = d.as_deref_mut() {
            let (taps, stride) = (e.taps_addr(), e.tap_stride());
            dd.inject(e, taps, stride, p0 as i32, n as i32);
        } else if let Some(df) = df.as_deref_mut() {
            df.inject_prefill(e, p0, n, end);
        }
    }).to_vec()
}

fn argmax(v: &[f32]) -> usize {
    let mut best = 0;
    for (i, &x) in v.iter().enumerate() {
        if x > v[best] {
            best = i;
        }
    }
    best
}

fn print_moe_stats(m: &Model, label: &str, st: &MoeCacheStats, n_tok: i64) {
    if !m.has_streamed() {
        return;
    }
    let nt = n_tok.max(1) as f64;
    let hits = st.hits;
    let tot = hits + st.misses;
    let mb = st.bytes_io as f64 / 1048576.0;
    let mb_tok = if n_tok > 0 { mb / n_tok as f64 } else { 0.0 };
    let eff_mbs = if st.stream_s > 1e-9 { mb / st.stream_s } else { 0.0 };
    let io_mbs = if st.io_s > 1e-9 { mb / st.io_s } else { 0.0 };
    let ovh_ms = (st.stream_s - st.io_s - st.repack_s).max(0.0) * 1e3 / nt;
    print!(
        "  {} moe: {:.1}% hit ({}/{}) | {:.1} MiB ({:.2} MiB/tok) | io {:.2} ms ({:.0} MiB/s), repack {:.2} ms, ovh {:.2} ms (eff {:.0} MiB/s)",
        label,
        if tot > 0 { 100.0 * hits as f64 / tot as f64 } else { 0.0 },
        hits,
        tot,
        mb,
        mb_tok,
        st.io_s * 1e3 / nt,
        io_mbs,
        st.repack_s * 1e3 / nt,
        ovh_ms,
        eff_mbs
    );
    if st.prefetch_issued > 0 {
        print!(
            " | pref {}/{} ({:.0}%)",
            st.prefetch_hits,
            st.prefetch_issued,
            100.0 * st.prefetch_hits as f64 / st.prefetch_issued as f64
        );
    }
    if st.skipped > 0 {
        print!(" | skip {}", st.skipped);
    }
    if st.standins > 0 {
        print!(" | sub {}", st.standins);
    }
    println!();
}

fn main() {
    std::process::exit(real_main());
}

fn real_main() -> i32 {
    let mut raw_argv: Vec<String> = std::env::args().collect();
    if raw_argv.len() == 1 || matches!(raw_argv[1].as_str(), "-h" | "--help") {
        usage();
        return 0;
    }
    let download_only = raw_argv[1] == "--download";
    if download_only {
        raw_argv[1] = "-P".into();
    }
    let preset = raw_argv.iter().any(|a| matches!(a.as_str(), "-P" | "--preset"));
    let Some(argv) = inkling::presets::expand_argv(&raw_argv) else {
        return 0;
    };
    if preset {
        download::ensure(&argv).unwrap_or_else(|e| die!("{e}"));
        if download_only {
            return 0;
        }
    }
    if let Some(i) = argv.iter().rposition(|a| a == "-m")
        && let Some(p) = argv.get(i + 1)
    {
        let path = expand(p);
        if std::path::Path::new(&path).exists() {
            let file = GgufFile::open(&path);
            match Arch::of(&file) {
                Arch::Glimmer => return inkling::glimmer::run(&argv, file),
                Arch::NemoChonk => return inkling::nano::run(&argv, file),
                Arch::Qwen4Exp => {
                    drop(file);
                    return inkling::qwen4::cli::run(&argv, &path);
                }
                Arch::Inkling2Loop => {}
            }
        }
    }
    let argc = argv.len();
    let mut model_path = K_DEFAULT_MODEL.to_string();
    let mut dspark_path = String::new();
    let mut twodsd_dir = String::new();
    let mut prompt: Vec<u8> = Vec::new();
    let mut logits_path = String::new();
    let mut serve = String::new();
    let mut use_2dsd = false;
    let mut use_suffix = false;
    let mut draft_opts = DraftOptions::default();
    let mut dflash_dir = String::new();
    let mut dflash_q4 = false;
    let mut dflash_full_head = false;
    let mut twodsd_k_set = false;
    let (mut twodsd_stage_set, mut twodsd_conf_set) = (false, false);
    let mut twodsd_q4 = true;
    let mut twodsd_vocab: i64 = 32768;
    let mut topts = TwodsdOptions {
        stage: "stage2b".to_string(),
        k: 8,
        d1: 1,
        d2: 2,
        draft_confidence: 0.0,
        frozen_suffix: true,
        stage2_gate_tau: -1.0,
    };
    let mut n_new: i64 = 0;
    let mut n_ctx: i64 = 16384;
    let mut pp: i64 = 512;
    let mut tg: i64 = 128;
    let mut ubatch: i64 = Engine::MAX_T as i64;
    let mut draft_n: i64 = 3;
    let mut draft_n_set = false;
    let mut n_new_set = false;
    let mut cache_slots: i64 = 1;
    let mut idle_unload_s: i64 = -1;
    let mut stream_tail_skip: i64 = 0;
    let mut stream_standin: f32 = 0.0;
    let mut kv = KvType::F16;
    let (mut interactive, mut raw, mut bench, mut verbose, mut print_tokens, mut profile, mut kbench) =
        (false, false, false, false, false, false, false);
    let mut warmup = true;
    let mut mopts = ModelOptions::default();
    let mut effort: f64 = 0.9;
    let mut sp = SamplerParams::default();

    let mut i = 1;
    while i < argc {
        let a = argv[i].as_str();
        let mut next = || -> String {
            if i + 1 >= argc {
                usage();
                std::process::exit(1);
            }
            i += 1;
            argv[i].clone()
        };
        match a {
            "-m" => model_path = next(),
            "--dspark" => {
                if i + 1 < argc && !argv[i + 1].starts_with('-') {
                    i += 1;
                    let p = &argv[i];
                    dspark_path = if p == "auto" { K_DEFAULT_DSPARK.to_string() } else { p.clone() };
                } else {
                    dspark_path = K_DEFAULT_DSPARK.to_string();
                }
            }
            "--dflash" => {
                if i + 1 < argc && !argv[i + 1].starts_with('-') {
                    i += 1;
                    dflash_dir = argv[i].clone();
                } else {
                    dflash_dir = find_drafter_dir(K_DEFAULT_DFLASH_DIR, "--dflash", "");
                }
            }
            "--dflash-q4" => dflash_q4 = true,
            "--dflash-full-head" => dflash_full_head = true,
            "--draft-n" => {
                draft_n = stoi(&next());
                draft_n_set = true;
            }
            "--suffix" => use_suffix = true,
            "--draft-auto" => draft_opts.auto = true,
            "--draft-vocab" => draft_opts.vocab = next().parse().unwrap_or_else(|_| die!("--draft-vocab needs a nonnegative integer")),
            "--2dsd" => {
                use_2dsd = true;
                if i + 1 < argc && !argv[i + 1].starts_with('-') {
                    i += 1;
                    twodsd_dir = argv[i].clone();
                } else {
                    twodsd_dir = "auto".to_string();
                }
            }
            "--2dsd-stage" => {
                topts.stage = next();
                twodsd_stage_set = true;
            }
            "--2dsd-k" => {
                let k = stoi(&next());
                topts.k = if k < 0 { usize::MAX } else { k as usize };
                twodsd_k_set = true;
            }
            "--2dsd-d1" => topts.d1 = stoi(&next()) as i32,
            "--2dsd-d2" => topts.d2 = stoi(&next()) as i32,
            "--2dsd-conf" => {
                topts.draft_confidence = stod(&next()) as f32;
                twodsd_conf_set = true;
            }
            "--2dsd-vocab" => twodsd_vocab = stoi(&next()),
            "--2dsd-q4" => twodsd_q4 = true,
            "--2dsd-q8" => twodsd_q4 = false,
            "--2dsd-no-frozen" => topts.frozen_suffix = false,
            "--2dsd-gate" => {
                let g = next();
                topts.stage2_gate_tau = if g == "argmax" { -1.0 } else { stod(&g) as f32 };
            }
            "-p" => prompt = next().into_bytes(),
            "-f" => {
                let path = next();
                match std::fs::read(&path) {
                    Ok(b) => prompt.extend_from_slice(&b),
                    Err(_) => die!("cannot open prompt file"),
                }
            }
            "-i" => interactive = true,
            "-n" => {
                n_new = stoi(&next());
                n_new_set = true;
            }
            "-c" => n_ctx = stoi(&next()),
            "--temp" => sp.temp = stod(&next()) as f32,
            "--top-k" => sp.top_k = stoi(&next()) as i32,
            "--top-p" => sp.top_p = stod(&next()) as f32,
            "--min-p" => sp.min_p = stod(&next()) as f32,
            "--seed" => sp.seed = stoull(&next()),
            "--effort" => effort = stod(&next()),
            "--raw" => raw = true,
            "--bench" => bench = true,
            "--pp" => pp = stoi(&next()),
            "--tg" => tg = stoi(&next()),
            "--logits" => logits_path = next(),
            "--tokens" => print_tokens = true,
            "--profile" => profile = true,
            "--kbench" => kbench = true,
            "--ubatch" => ubatch = stoi(&next()),
            "--kv" => {
                kv = match next().as_str() {
                    "f16" => KvType::F16,
                    "tq4" => KvType::Tq4,
                    "tq3" => KvType::Tq3,
                    "mixed" => KvType::Mixed,
                    _ => die!("--kv must be f16, tq4, tq3 or mixed"),
                }
            }
            "--requant-attn" => mopts.requant_attn = true,
            "--mem" => mopts.mem_limit_bytes = parse_mem_bytes(&next()) as _,
            "--stream" => {
                if i + 1 < argc && is_uint(&argv[i + 1]) {
                    i += 1;
                    mopts.moe_cache_mib = stoi(&argv[i]) as _;
                    mopts.stream_all = false;
                } else {
                    mopts.moe_cache_mib = 4096 as _;
                    mopts.stream_all = true;
                }
            }
            "--no-stream" => {
                mopts.moe_cache_mib = 0 as _;
                mopts.stream_all = false;
            }
            "--stream-tail-skip" => stream_tail_skip = stoi(&next()),
            "--stream-standin" => stream_standin = stod(&next()) as f32,
            "--serve" => serve = next(),
            "--cache-slots" => cache_slots = stoi(&next()),
            "--idle-unload" => idle_unload_s = stoi(&next()),
            "--no-warmup" => warmup = false,
            "-v" => verbose = true,
            _ => {
                usage();
                return 1;
            }
        }
        i += 1;
    }
    let prompt = String::from_utf8_lossy(&prompt).into_owned();

    model_path = expand(&model_path);
    if !dspark_path.is_empty() {
        dspark_path = expand(&dspark_path);
    }
    if !dflash_dir.is_empty() {
        dflash_dir = expand(&dflash_dir);
    }
    let n_spec = usize::from(!dspark_path.is_empty())
        + usize::from(!dflash_dir.is_empty())
        + usize::from(use_suffix && dflash_dir.is_empty())
        + usize::from(use_2dsd);
    if n_spec > 1 {
        die!("--dspark and --2dsd cannot be combined with another draft source");
    }
    if dflash_dir.is_empty() && (draft_opts.auto || draft_opts.vocab != 0) {
        die!("--draft-auto and --draft-vocab require --dflash on Inkling");
    }
    if use_2dsd {
        if !serve.is_empty() {
            die!("--2dsd is not supported with --serve yet");
        }
        if twodsd_dir == "none" {
            twodsd_dir.clear();
            if !twodsd_k_set {
                topts.k = 1;
            }
            if topts.k != 1 {
                die!("--2dsd none requires --2dsd-k 1 (no drafter loaded)");
            }
        } else {
            twodsd_dir = if twodsd_dir == "auto" || twodsd_dir.is_empty() {
                find_default_2dsd_dir()
            } else {
                expand(&twodsd_dir)
            };
            // With a drafter, wide stage2b blocks pull most of the 128 experts into every verify call (measured
            // 6.4 tok/s on prose vs ~21 plain); a narrow confidence-cut stage1 block stays near the B=4-5 optimum.
            if !twodsd_stage_set {
                topts.stage = "stage1".to_string();
            }
            if !twodsd_k_set {
                topts.k = 4;
            }
            if !twodsd_conf_set {
                topts.draft_confidence = 0.5;
            }
        }
        let max_block = TwodsdDrafter::MAX_BLOCK;
        if topts.k < 1 || topts.k > max_block {
            die!("--2dsd-k must be 1..{}", max_block);
        }
        if topts.draft_confidence < 0.0 || topts.draft_confidence > 1.0 {
            die!("--2dsd-conf must be in [0, 1]");
        }
        if topts.stage2_gate_tau >= 1.0 {
            die!("--2dsd-gate must be 'argmax' or in [0, 1)");
        }
    }
    let max_draft = Dspark::MAX_DRAFT as i64;
    if draft_n < 1 || draft_n > max_draft {
        die!("--draft-n must be 1..{}", max_draft);
    }
    if !(0..=7).contains(&stream_tail_skip) {
        die!("--stream-tail-skip must be 0..7");
    }
    if stream_standin < 0.0 {
        die!("--stream-standin must be >= 0");
    }
    // DFlash2 drafts adaptively up to the full 7-token block unless --draft-n caps it
    let draft_n = if !dflash_dir.is_empty() && !draft_n_set { DFlash::MAX_DRAFT } else { draft_n as usize };

    let format_user = |msg: &str, first: bool| -> String {
        let mut s = String::new();
        if first {
            s += "<|message_system|><|content_text|>Thinking effort level: ";
            s += &effort_text(effort);
            s += "<|end_message|>";
        }
        s += "<|message_user|><|content_text|>";
        s += msg;
        s += "<|end_message|>";
        s
    };

    if print_tokens {
        let f = GgufFile::open(&model_path);
        let t = Tokenizer::load(&f);
        let text = if raw { prompt.clone() } else { format_user(&prompt, true) };
        let mut out = String::new();
        for id in t.encode(&text, true) {
            out += &format!("{id} ");
        }
        println!("{out}");
        return 0;
    }

    let eff_ctx = if bench { n_ctx.max(pp + tg + 32) } else { n_ctx };
    let eff_ctx_u = eff_ctx.max(0) as usize;
    mopts.n_ctx = eff_ctx as _;
    mopts.kv = kv;
    mopts.cache_slots = (if serve.is_empty() { 0 } else { cache_slots.max(0) }) as _;
    mopts.with_dspark = !dspark_path.is_empty() || !dflash_dir.is_empty() || (use_2dsd && !twodsd_dir.is_empty());
    if ubatch < 1 || ubatch > Engine::MAX_T as i64 {
        die!("--ubatch must be 1..{}", Engine::MAX_T);
    }
    mopts.max_t = Engine::alloc_t(ubatch as usize);

    let vk: Arc<VkContext> = VkContext::init(verbose);
    let mut m = Model::load(&model_path, vk.clone(), true, mopts);
    let tok = Tokenizer::load(&m.file);

    let mut e = Engine::new(&m, vk.clone(), eff_ctx_u, kv, ubatch as usize, true);
    e.stream_tail_skip = stream_tail_skip as i32;
    e.stream_standin = stream_standin;

    let mut d: Option<Dspark> = if dspark_path.is_empty() {
        None
    } else {
        Some(Dspark::new(&dspark_path, &m, &mut e, vk.clone(), eff_ctx_u, true))
    };
    let mut df: Option<DFlash> = if dflash_dir.is_empty() {
        None
    } else {
        let mut dfl = DFlash::new(&dflash_dir, &m, &mut e, vk.clone(), dflash_q4, dflash_full_head, true);
        dfl.set_max_draft(draft_n);
        Some(dfl)
    };
    let mut suffix = use_suffix.then(|| SuffixProposer::new(draft_n));

    let mut d2: Option<TwodsdDrafter> = None;
    let mut r2: Option<TwodsdRunner> = None;
    if use_2dsd {
        if !twodsd_dir.is_empty() && topts.k > 1 {
            d2 = Some(TwodsdDrafter::new(
                &twodsd_dir,
                &m,
                vk.clone(),
                eff_ctx_u,
                true,
                twodsd_vocab.max(0) as usize,
                twodsd_q4,
            ));
        }
        let ro_depths = twodsd_readout_depths(&topts, m.hp.n_passes as i32);
        let empty_layers: Vec<i32> = Vec::new();
        let (layers, final_feature) = match &d2 {
            Some(dd) => (&dd.feature_layers, dd.final_feature),
            None => (&empty_layers, false),
        };
        r2 = Some(TwodsdRunner::new(&m, &e, vk.clone(), &ro_depths, layers, final_feature, true));
    }
    let n_vocab = m.hp.n_vocab;

    if !serve.is_empty() {
        let colon = serve.rfind(':');
        let host = match colon {
            Some(c) => serve[..c].to_string(),
            None => "127.0.0.1".to_string(),
        };
        let port = stoi(&serve[colon.map_or(0, |c| c + 1)..]) as u16;
        let mut model_id = match model_path.rfind('/') {
            Some(s) => model_path[s + 1..].to_string(),
            None => model_path.clone(),
        };
        if model_id.len() > 5 && model_id.ends_with(".gguf") {
            model_id.truncate(model_id.len() - 5);
        }
        let so = ServerOptions {
            host,
            port,
            model_id,
            effort,
            sp,
            max_tokens: if n_new_set { n_new.max(0) as usize } else { 0 },
            cache_slots: cache_slots.max(0) as usize,
            draft_n,
            draft_opts,
            suffix: use_suffix,
            idle_unload_s: idle_unload_s as i32,
            warmup,
        };
        return run_server(m, e, tok, so, d, df);
    }

    if bench {
        let base = tok.encode(
            "def quicksort(arr):\n\
             \x20   if len(arr) <= 1:\n\
             \x20       return arr\n\
             \x20   pivot = arr[len(arr) // 2]\n\
             \x20   left = [x for x in arr if x < pivot]\n\
             \x20   middle = [x for x in arr if x == pivot]\n\
             \x20   right = [x for x in arr if x > pivot]\n\
             \x20   return quicksort(left) + middle + quicksort(right)\n\n",
            false,
        );
        let pp_u = pp.max(0) as usize;
        let tg_u = tg.max(0) as usize;
        let mut ids: Vec<i32> = Vec::new();
        while ids.len() < pp_u {
            ids.extend_from_slice(&base);
        }
        ids.truncate(pp_u);

        if let Some(r2) = r2.as_mut() {
            let bench_sp = SamplerParams { temp: 0.0, ..SamplerParams::default() };
            let mut exec = TwodsdExecutor::new(topts.clone(), bench_sp, n_vocab, d2.is_some());
            // Warm up pipelines
            let warm_ids = &ids[..ids.len().min(64)];
            exec.generate(&mut m, &mut e, r2, d2.as_mut(), warm_ids, 16, &HashSet::new(), |_| true);

            r2.timing = Default::default();
            if let Some(dd) = d2.as_mut() {
                dd.timing = Default::default();
            }
            e.timing = Default::default();
            m.moe_stats = Default::default();

            let res = exec.generate(&mut m, &mut e, r2, d2.as_mut(), &ids, tg_u + 1, &HashSet::new(), |_| true);
            let st = &res.stats;
            let calls = (st.calls as i64).max(1);
            let dec_tok = (st.generated as i64 - 1).max(1);
            let pp_tps = pp as f64 / st.prefill_s.max(1e-9);
            let tg_tps = dec_tok as f64 / st.decode_s.max(1e-9);
            print!("pp{}: {:.1} tok/s   tg{} (2dsd {} k={} d1={}", pp, pp_tps, dec_tok, topts.stage, topts.k, topts.d1);
            if topts.stage != "stage1" {
                print!(" d2={}", topts.d2);
            }
            if topts.draft_confidence > 0.0 {
                print!(" conf={:.2}", topts.draft_confidence);
            }
            println!(
                "): {:.2} tok/s ({:.1} ms/token, S={:.2}x, {:.1} cells/call, {} calls)",
                tg_tps,
                st.decode_s * 1e3 / dec_tok as f64,
                st.S_count,
                st.cells as f64 / calls as f64,
                st.calls
            );
            println!(
                "  commit: main={} frozen={} fork={} bonus={} | s1_prog={:.2} | promo={} (reused={}) | forks={} | peak_nodes={}",
                st.commit_main,
                st.commit_frozen,
                st.commit_fork,
                st.commit_bonus,
                st.stage1_mean_progress,
                st.promotions,
                st.promotion_reused_tokens,
                st.forks,
                r2.timing.peak_live_nodes
            );
            print!(
                "  timing: target {:.1} ms ({:.2} ms/call), commit {:.1} ms, span {:.1} ms",
                r2.timing.advance_s * 1e3,
                r2.timing.advance_s * 1e3 / calls as f64,
                r2.timing.commit_s * 1e3,
                r2.timing.span_s * 1e3
            );
            if let Some(dd) = d2.as_ref() {
                print!(
                    ", draft {:.1} ms ({} batches, {} leaves, {}/{} cut), ctx {:.1} ms",
                    dd.timing.draft_s * 1e3,
                    st.drafter_batches,
                    st.drafter_calls,
                    st.draft_slots_cut,
                    st.draft_slots as i64 + st.draft_slots_cut as i64,
                    dd.timing.extend_s * 1e3
                );
            }
            println!();
            return 0;
        }

        // warm-up: pipelines of the batched, single-token, and DSpark paths
        let n0 = ids.len().min(e.max_t);
        prefill_inject(&mut m, &mut e, d.as_mut(), df.as_mut(), &ids[..n0]);
        if let Some(dd) = d.as_mut() {
            let mut dt: Vec<i32> = Vec::new();
            let pos = e.pos as i32;
            dd.draft(&m, &mut e, ids[0], pos, draft_n as i32, 0.0, None, &mut dt, None);
            let mut vt = vec![ids[0]];
            vt.extend_from_slice(&dt);
            e.forward(&mut m, &vt, true);
            let taps = e.taps_addr();
            let stride = e.tap_stride();
            let p = e.pos as i32 - vt.len() as i32;
            dd.inject(&mut e, taps, stride, p, 1);
        } else if let Some(dfl) = df.as_mut() {
            let mut dt: Vec<i32> = Vec::new();
            let pos = e.pos as i32;
            dfl.draft(&m, &mut e, ids[0], pos, draft_n as i32, 0.0, None, &mut dt, None);
            let mut vt = vec![ids[0]];
            vt.extend_from_slice(&dt);
            e.forward(&mut m, &vt, true);
        } else {
            e.forward(&mut m, &ids[..1], false);
        }
        e.reset();
        if let Some(dd) = d.as_mut() {
            dd.reset();
            dd.timing = Default::default();
        }

        e.timing = Default::default();
        m.moe_stats = Default::default();
        let t0 = now_s();
        let lg = prefill_inject(&mut m, &mut e, d.as_mut(), df.as_mut(), &ids);
        let t1 = now_s();
        let pp_timing = e.timing;
        let pp_moe = m.moe_stats;
        let mut sm = Sampler::new(SamplerParams { temp: 0.0, ..SamplerParams::default() });
        let mut next = sm.sample(&lg);
        let t2 = now_s();
        e.timing = Default::default();
        m.moe_stats = Default::default();
        if let Some(dd) = d.as_mut() {
            dd.timing = Default::default();
        }
        let mut t_sample = 0.0;

        if use_suffix || draft_opts.auto || draft_opts.vocab != 0 {
            let drafter = Drafter::prepare(None, df.as_mut(), suffix.as_mut(), draft_opts, &ids, false);
            let r = decode_tokens(
                &mut m, &mut e, drafter, draft_n, &mut sm, n_vocab, -1, -1, tg_u + 1, &lg,
                |_, _| true, |_, _, _, _| {},
            );
            let generated = r.generated.saturating_sub(1);
            println!(
                "pp{}: {:.1} tok/s   tg{} (adaptive n={}): {:.2} tok/s ({} steps, {:.1}% acc)",
                pp, pp as f64 / (t1 - t0), generated, draft_n, generated as f64 / (now_s() - t2),
                r.spec_steps, 100.0 * r.draft_accepted as f64 / r.draft_proposed.max(1) as f64,
            );
            return 0;
        }

        if let Some(dfl) = df.as_mut() {
            dfl.t_draft_s = 0.0;
            dfl.t_draft_gpu_s = 0.0;
            dfl.t_inject_s = 0.0;
            let mut dt: Vec<i32> = Vec::new();
            let mut vt: Vec<i32> = Vec::new();
            let (mut generated, mut total_draft, mut total_acc, mut steps) = (0usize, 0usize, 0usize, 0usize);
            let mut pend_inj: Option<(u64, u32, i32, i32)> = None;
            while generated < tg_u {
                let k = draft_n.min(tg_u - generated);
                let p0 = e.pos;
                dfl.inject_and_draft(&m, &mut e, pend_inj.take(), next, p0 as i32, k as i32, 0.0, None, &mut dt, None);
                vt.clear();
                vt.push(next);
                vt.extend_from_slice(&dt[..k]);
                let all_lg = e.forward(&mut m, &vt, true);
                let ts = now_s();
                let (n_acc, bonus) = sm.verify_draft(all_lg, n_vocab, &dt[..k], None);
                t_sample += now_s() - ts;
                let n_commit = n_acc + 1;
                e.pos = p0 + n_commit;
                let taps = e.taps_addr();
                let stride = e.tap_stride();
                pend_inj = Some((taps, stride, p0 as i32, n_commit as i32));
                total_draft += k;
                total_acc += n_acc;
                generated += n_commit;
                steps += 1;
                next = bonus;
            }
            if let Some((taps, stride, ip, n_commit)) = pend_inj.take() {
                dfl.inject(&mut e, taps, stride, ip, n_commit);
            }
            let t3 = now_s();
            let gf = generated as f64;
            let sf = steps.max(1) as f64;
            println!(
                "pp{}: {:.1} tok/s   tg{} (dflash n={}): {:.2} tok/s ({:.1} ms/token, {:.2} tok/step, {:.1}% acc)",
                pp,
                pp as f64 / (t1 - t0),
                generated,
                draft_n,
                gf / (t3 - t2),
                (t3 - t2) * 1e3 / gf,
                gf / sf,
                100.0 * total_acc as f64 / total_draft.max(1) as f64
            );
            println!(
                "  per step ({} steps): draft {:.2} ms (gpu {:.2}, selector {:.2}), target {:.2} ms, inject {:.2} ms, verify {:.2} ms",
                steps,
                dfl.t_draft_s * 1e3 / sf,
                dfl.t_draft_gpu_s * 1e3 / sf,
                (dfl.t_draft_s - dfl.t_draft_gpu_s) * 1e3 / sf,
                (e.timing.embed + e.timing.record + e.timing.gpu + e.timing.stream) * 1e3 / sf,
                dfl.t_inject_s * 1e3 / sf,
                t_sample * 1e3 / sf
            );
            return 0;
        }

        match d.as_mut() {
            None => {
                for _ in 0..tg {
                    let row = e.forward(&mut m, &[next], false);
                    let ts = now_s();
                    next = sm.sample(&row[..n_vocab]);
                    t_sample += now_s() - ts;
                }
                let t3 = now_s();
                let tgf = tg as f64;
                println!(
                    "pp{}: {:.1} tok/s   tg{}: {:.2} tok/s ({:.1} ms/token)",
                    pp,
                    pp as f64 / (t1 - t0),
                    tg,
                    tgf / (t3 - t2),
                    (t3 - t2) * 1e3 / tgf
                );
                if m.has_streamed() {
                    println!(
                        "  pp{}: gpu_exec {:.1} ms, gpu_sync {:.1} ms ({} syncs), stream {:.1} ms",
                        pp,
                        pp_timing.gpu_exec * 1e3,
                        pp_timing.gpu_sync * 1e3,
                        pp_timing.syncs,
                        pp_timing.stream * 1e3
                    );
                    print_moe_stats(&m, "pp", &pp_moe, pp);
                    println!(
                        "  tg per token: embed {:.2} ms, record {:.2} ms, gpu_exec {:.2} ms, gpu_sync {:.2} ms ({:.1} syncs), stream {:.2} ms, sample {:.2} ms",
                        e.timing.embed * 1e3 / tgf,
                        e.timing.record * 1e3 / tgf,
                        e.timing.gpu_exec * 1e3 / tgf,
                        e.timing.gpu_sync * 1e3 / tgf,
                        e.timing.syncs as f64 / tgf,
                        e.timing.stream * 1e3 / tgf,
                        t_sample * 1e3 / tgf
                    );
                    print_moe_stats(&m, "tg", &m.moe_stats, tg);
                } else {
                    println!(
                        "  per token: embed {:.2} ms, record {:.2} ms, gpu {:.2} ms, sample {:.2} ms",
                        e.timing.embed * 1e3 / tgf,
                        e.timing.record * 1e3 / tgf,
                        e.timing.gpu * 1e3 / tgf,
                        t_sample * 1e3 / tgf
                    );
                }
            }
            Some(dd) => {
                let mut dt: Vec<i32> = Vec::new();
                let mut vt: Vec<i32> = Vec::new();
                let (mut generated, mut total_draft, mut total_acc, mut steps) = (0usize, 0usize, 0usize, 0usize);
                while generated < tg_u {
                    let k = draft_n.min(tg_u - generated);
                    let p0 = e.pos;
                    dd.draft(&m, &mut e, next, p0 as i32, k as i32, 0.0, None, &mut dt, None);
                    vt.clear();
                    vt.push(next);
                    vt.extend_from_slice(&dt[..k]);
                    let all_lg = e.forward(&mut m, &vt, true);
                    let ts = now_s();
                    let (n_acc, bonus) = sm.verify_draft(all_lg, n_vocab, &dt[..k], None);
                    t_sample += now_s() - ts;
                    let n_commit = n_acc + 1;
                    e.pos = p0 + n_commit;
                    let taps = e.taps_addr();
                    let stride = e.tap_stride();
                    dd.inject(&mut e, taps, stride, p0 as i32, n_commit as i32);
                    total_draft += k;
                    total_acc += n_acc;
                    generated += n_commit;
                    steps += 1;
                    next = bonus;
                }
                let t3 = now_s();
                let gf = generated as f64;
                let sf = steps as f64;
                println!(
                    "pp{}: {:.1} tok/s   tg{} (dspark n={}): {:.2} tok/s ({:.1} ms/token, {:.2} tok/step, {:.1}% acc)",
                    pp,
                    pp as f64 / (t1 - t0),
                    generated,
                    draft_n,
                    gf / (t3 - t2),
                    (t3 - t2) * 1e3 / gf,
                    gf / steps.max(1) as f64,
                    100.0 * total_acc as f64 / total_draft.max(1) as f64
                );
                if m.has_streamed() {
                    println!(
                        "  per step ({} steps): draft {:.2} ms, target {:.2} ms (gpu_exec {:.2}, gpu_sync {:.2}, stream {:.2} ms), inject {:.2} ms, verify {:.2} ms",
                        steps,
                        dd.timing.draft_s * 1e3 / sf,
                        (e.timing.embed + e.timing.record + e.timing.gpu + e.timing.stream) * 1e3 / sf,
                        e.timing.gpu_exec * 1e3 / sf,
                        e.timing.gpu_sync * 1e3 / sf,
                        e.timing.stream * 1e3 / sf,
                        dd.timing.inject_s * 1e3 / sf,
                        t_sample * 1e3 / sf
                    );
                    print_moe_stats(&m, "tg", &m.moe_stats, generated as i64);
                } else {
                    println!(
                        "  per step ({} steps): draft {:.2} ms, target {:.2} ms, inject {:.2} ms, verify {:.2} ms",
                        steps,
                        dd.timing.draft_s * 1e3 / sf,
                        (e.timing.embed + e.timing.record + e.timing.gpu) * 1e3 / sf,
                        dd.timing.inject_s * 1e3 / sf,
                        t_sample * 1e3 / sf
                    );
                }
            }
        }
        return 0;
    }

    if kbench {
        e.kbench(&mut m);
        return 0;
    }
    if profile {
        let report = |e: &mut Engine, title: &str| {
            let mut agg: BTreeMap<String, (f64, i32)> = BTreeMap::new();
            let mut total = 0.0;
            for (n, ms) in &e.prof {
                let x = agg.entry(n.clone()).or_insert((0.0, 0));
                x.0 += ms;
                x.1 += 1;
                total += ms;
            }
            let mut v: Vec<(String, (f64, i32))> = agg.into_iter().collect();
            v.sort_by(|a, b| b.1.0.partial_cmp(&a.1.0).unwrap_or(std::cmp::Ordering::Equal));
            println!("== {title}");
            for (n, x) in &v {
                println!("{:<28} {:8.3} ms  {:4} calls  {:6.1} us/call", n, x.0, x.1, x.0 * 1e3 / x.1 as f64);
            }
            println!(
                "total {:.2} ms ({} dispatches; timestamps serialize, so this exceeds the real step time)",
                total,
                e.prof.len()
            );
            e.prof.clear();
        };
        let base = tok.encode("The quick brown fox jumps over the lazy dog. ", false);
        let mut chunk: Vec<i32> = Vec::new();
        while chunk.len() < e.ubatch {
            chunk.extend_from_slice(&base);
        }
        chunk.truncate(e.ubatch);
        e.forward(&mut m, &chunk, false); // warm both paths
        e.forward(&mut m, &chunk[..1], false);
        e.profile = true;
        e.forward(&mut m, &chunk[..1], false);
        report(&mut e, "decode step (1 token)");
        e.forward(&mut m, &chunk, false);
        let title = format!("prefill chunk ({} tokens)", e.ubatch);
        report(&mut e, &title);
        return 0;
    }

    if !logits_path.is_empty() {
        let text = if raw { prompt.clone() } else { format_user(&prompt, true) };
        let ids = tok.encode(&text, true);
        let lg = prefill_inject(&mut m, &mut e, None, None, &ids);
        let mut bytes = Vec::with_capacity(n_vocab * 4);
        for x in &lg[..n_vocab] {
            bytes.extend_from_slice(&x.to_le_bytes());
        }
        if let Ok(mut f) = std::fs::File::create(&logits_path) {
            let _ = f.write_all(&bytes);
        }
        let best = argmax(&lg[..n_vocab]);
        eprintln!(
            "{} prompt tokens, argmax {} '{}' ({:.4})",
            ids.len(),
            best,
            tok.decode(best as i32),
            lg[best]
        );
        return 0;
    }

    let mut sm = Sampler::new(sp);
    let end_sampling = tok.find("<|content_model_end_sampling|>");
    let mut exec2d: Option<TwodsdExecutor> =
        r2.as_ref().map(|_| TwodsdExecutor::new(topts.clone(), sp, n_vocab, d2.is_some()));
    let mut chat_history: Vec<i32> = Vec::new();

    if !interactive {
        if prompt.is_empty() {
            usage();
            return 1;
        }
    } else if warmup {
        // interactive chat: the model's reply stays in the KV cache, only the new user turn is appended
        eprint!("warming up...");
        let _ = std::io::stderr().flush();
        let t0 = now_s();
        if let Some(r2) = r2.as_mut() {
            let n_warm = e.ubatch.min(r2.max_len.saturating_sub(2)).clamp(1, 17);
            let n_gen = 8.min(r2.max_len.saturating_sub(n_warm)).max(1);
            let warm = vec![0i32; n_warm];
            let mut warm_exec = TwodsdExecutor::new(topts.clone(), sp, n_vocab, d2.is_some());
            warm_exec.generate(&mut m, &mut e, r2, d2.as_mut(), &warm, n_gen, &HashSet::new(), |_| true);
            r2.reset();
            r2.timing = Default::default();
            if let Some(dd) = d2.as_mut() {
                dd.reset();
                dd.timing = Default::default();
            }
            e.reset();
            e.timing = Default::default();
            m.moe_stats = Default::default();
        } else {
            warmup_engine(&mut m, &mut e, d.as_mut(), df.as_mut(), draft_n, suffix.is_some());
        }
        eprintln!(" done ({:.2} s)", now_s() - t0);
    }

    let n_new_u = n_new.max(0) as usize;
    let mut generate = |ids: Vec<i32>| {
        if let (Some(exec), Some(r2)) = (exec2d.as_mut(), r2.as_mut()) {
            let mut eos_set: HashSet<i32> = HashSet::new();
            if tok.eos >= 0 {
                eos_set.insert(tok.eos);
            }
            if end_sampling >= 0 {
                eos_set.insert(end_sampling);
            }
            let run_ids: Vec<i32> = if interactive {
                chat_history.extend_from_slice(&ids);
                chat_history.clone()
            } else {
                ids
            };
            r2.timing = Default::default();
            if let Some(dd) = d2.as_mut() {
                dd.timing = Default::default();
            }
            m.moe_stats = Default::default();
            let max_new = if n_new_set { n_new_u } else { r2.max_len.saturating_sub(run_ids.len()) };
            let r = exec.generate(&mut m, &mut e, r2, d2.as_mut(), &run_ids, max_new, &eos_set, |t| {
                if !eos_set.contains(&t) {
                    let mut out = std::io::stdout();
                    let _ = out.write_all(&tok.decode_bytes(t));
                    let _ = out.flush();
                }
                true
            });
            if interactive {
                chat_history.extend(r.output_ids.iter().copied().filter(|t| !eos_set.contains(t)));
            }
            let st = &r.stats;
            let ends_eos = r.output_ids.last().is_some_and(|t| eos_set.contains(t));
            let n_out = r.output_ids.len() - usize::from(ends_eos);
            eprintln!(
                "\n[prompt {} tok, {:.1} tok/s | gen {} tok, {:.2} tok/s (2dsd {} k={} S={:.2}x, {:.1} cells/call, {} calls, m={} f={} k={} b={})]",
                run_ids.len(),
                run_ids.len() as f64 / st.prefill_s.max(1e-9),
                n_out,
                (st.generated as i64 - 1).max(1) as f64 / st.decode_s.max(1e-9),
                topts.stage,
                topts.k,
                st.S_count,
                st.cells as f64 / (st.calls as i64).max(1) as f64,
                st.calls,
                st.commit_main,
                st.commit_frozen,
                st.commit_fork,
                st.commit_bonus
            );
            return;
        }
        let t0 = now_s();
        let lg = prefill_inject(&mut m, &mut e, d.as_mut(), df.as_mut(), &ids);
        let t1 = now_s();
        e.timing = Default::default();
        m.moe_stats = Default::default();
        let drafter = Drafter::prepare(d.as_mut(), df.as_mut(), suffix.as_mut(), draft_opts, &ids, interactive);
        let max_new = if n_new_set { n_new_u } else { e.n_ctx.saturating_sub(e.pos) };
        let r = decode_tokens(
            &mut m,
            &mut e,
            drafter,
            draft_n,
            &mut sm,
            n_vocab,
            tok.eos,
            end_sampling,
            max_new,
            &lg,
            |t, _| {
                let mut out = std::io::stdout();
                let _ = out.write_all(&tok.decode_bytes(t));
                let _ = out.flush();
                true
            },
            |_, _, _, _| {},
        );
        let t2 = now_s();
        let mut msg = String::new();
        if r.spec_steps > 0 {
            msg += &format!(
                "\n[prompt {} tok, {:.1} tok/s | gen {} tok, {:.2} tok/s (spec {:.2} tok/step, {:.1}% acc)",
                ids.len(),
                ids.len() as f64 / (t1 - t0).max(1e-9),
                r.generated,
                r.generated as f64 / (t2 - t1).max(1e-9),
                (r.draft_accepted + r.spec_steps) as f64 / r.spec_steps as f64,
                100.0 * r.draft_accepted as f64 / r.draft_proposed.max(1) as f64
            );
        } else {
            msg += &format!(
                "\n[prompt {} tok, {:.1} tok/s | gen {} tok, {:.2} tok/s",
                ids.len(),
                ids.len() as f64 / (t1 - t0).max(1e-9),
                r.generated,
                r.generated as f64 / (t2 - t1).max(1e-9)
            );
        }
        if draft_opts.vocab != 0 && let Some(df) = df.as_ref() {
            msg += &format!(" | draft vocab: {}", df.draft_vocab_status());
        }
        let ms = &m.moe_stats;
        if m.has_streamed() && (ms.hits + ms.misses) > 0 {
            let tot = (ms.hits + ms.misses) as f64;
            let mb = ms.bytes_io as f64 / 1048576.0;
            let eff_mbs = if ms.stream_s > 1e-9 { mb / ms.stream_s } else { 0.0 };
            let nt = r.generated.max(1) as f64;
            msg += &format!(
                " | moe {:.1}% hit, {:.1} MiB/tok, {:.0} MiB/s (gpu {:.1}+{:.1}ms, io {:.1}ms, rep {:.1}ms)",
                100.0 * ms.hits as f64 / tot,
                mb / nt,
                eff_mbs,
                e.timing.gpu_exec * 1e3 / nt,
                e.timing.gpu_sync * 1e3 / nt,
                ms.io_s * 1e3 / nt,
                ms.repack_s * 1e3 / nt
            );
            if ms.skipped > 0 {
                msg += &format!(", skip {}", ms.skipped);
            }
            if ms.standins > 0 {
                msg += &format!(", sub {}", ms.standins);
            }
        }
        msg += "]";
        eprintln!("{msg}");
    };

    if !interactive {
        let text = if raw { prompt.clone() } else { format_user(&prompt, true) };
        generate(tok.encode(&text, true));
        return 0;
    }
    let mut first = true;
    let stdin = std::io::stdin();
    let mut line = String::new();
    loop {
        eprint!("\n> ");
        let _ = std::io::stderr().flush();
        line.clear();
        match stdin.lock().read_line(&mut line) {
            Ok(0) | Err(_) => break,
            Ok(_) => {}
        }
        if line.ends_with('\n') {
            line.pop();
        }
        if line.is_empty() {
            continue;
        }
        let mut s = format_user(&line, first);
        if !first {
            s = format!("<|content_model_end_sampling|>{s}");
        }
        first = false;
        generate(tok.encode(&s, true));
    }
    0
}
