//! Command line for `qwen4exp` models (selected by `main` from the GGUF architecture).
//!   -m PATH          model
//!   --ids FILE       prompt as whitespace-separated token ids
//!   -p TEXT          prompt text (GGUF BPE vocabulary, no chat template)
//!   --ids-out FILE   write the prompt token ids (whitespace-separated) to FILE
//!   --logits FILE    write the last prompt token's logits (f32) and exit
//!   --dump DIR       write intermediate activations under llama.cpp's names (compare: tools/cmp_dump.py)
//!   --dump-only L    comma-separated name substrings to dump (default: all)
//!   -c N             context cells (default 8192, at least the prompt plus -n)
//!   -n N             greedy-generate N tokens after the prompt (with --chat: max tokens per reply, default 1024)
//!   --kv TYPE        QSA KV cache: f16 (default) or tq4 (TurboQuant 4-bit, 3.76x smaller KV)
//!   --chat FILE      multi-turn ChatML chat: one user message per line (`\n` escapes), `-` reads stdin
//!   --think          let the model think (default: empty <think></think> block)
//!   --mtp PATH       native MTP sidecar GGUF (blk.{n_layer}.*): speculative decoding with MTP drafts
//!   --draft-conf P   MTP confidence-gated early exit: stop chaining drafts when top-1 prob < P (default 0 = off)
//!   --suffix         CPU prompt lookup alone or before DFlash2 / MTP
//!   --draft-vocab N  restrict only neural draft projections to a dynamic vocabulary
//!   --draft-auto     adapt the draft cap using measured seconds per output token
//!   --ple PATH       replace the dedicated n-gram shard (e.g. BF16 instead of Q8_0)
//!   --draft N        most MTP drafts per step (default 6; adapts per step to the accepted length; 0 = plain decoding)
//!   --draft-full-head  MTP drafts read the target LM head (default: a Q4_K copy, half the bytes)
//!   --ubatch N       prompt tokens per forward pass (default 512)
//!   --cache-slots N  server prompt checkpoints (default 1; 0 disables checkpoints)
//!   --moe-cache MiB  stream routed experts from the SSD through a GPU slot cache of MiB (default: resident when the
//!                    experts fit 8 GiB, else streamed through a cache that fills 22 GiB of GPU memory in total)
//!   --mem SIZE       cap GPU + RSS memory (e.g. 22.5G, 23000M); sizes expert cache and trims segments to stay under SIZE
//!   --stream-standin BUDGET  opt-in LOSSY speed tier: substitute cached expert when weight * logit_gap <= BUDGET (default 0)
//!   --moe-spec-budget N   opt-in LOSSY verify pass: cap unique routed experts per layer to top-N by router weight (default 0 = off)
//!   --route-tail-skip T   opt-in LOSSY routing: drop per-token routed experts with normalized weight < T (default 0 = off)
//!   --trace-experts FILE  log routed expert IDs per layer per step (`il: e0 e1 ...`) for prefetcher analysis
//!   --no-direct      stream experts through the page cache instead of O_DIRECT
//!   --profile        print per-kernel GPU time of the generation phase (-n)
//!   --kbench         decode matvec bandwidth per weight class and mvq launch shape (development)
//!   --spec-selftest K  check K-token speculative verification against plain greedy decode (-n tokens)
//!   --q8-bf16        store BF16 matrices as Q8_0 (half the bytes; types without a GPU kernel always are Q8_0)
//!   --dflash DIR     load a DFlash 2 safetensors directory (e.g. incoai/Qwen3.8-Flash-Next-DFlash2) for speculative decoding
//!   --dflash-q4      pack the DFlash 2 backbone as Q4_K instead of Q8_0 (smaller VRAM, slightly lower acceptance)
//!   --load-only      load the weights, report memory, exit
use crate::die;
use crate::qwen4::dflash::Q4DFlash;
use crate::qwen4::engine::{MAX_VERIFY, Q4Engine};
use crate::qwen4::model::{Q4Model, Q4Options};
use crate::sampler::SamplerParams;
use crate::generate::DraftOptions;
use super::{DraftConfig, DraftPlan};
use crate::server::{ServerOptions, run_server_qwen4};
use crate::tokenizer::Tokenizer;
use crate::util::now_s;
use crate::vk::VkContext;
pub fn run(argv: &[String], model_path: &str) -> i32 {
    let mut load_only = false;
    let (mut ids_path, mut prompt, mut logits_path, mut dump) = (String::new(), String::new(), String::new(), String::new());
    let mut dump_only = String::new();
    let mut ids_out = String::new();
    let mut n_gen = 0usize;
    let mut ubatch = 512usize;
    let mut n_ctx = 8192usize;
    let mut opts = Q4Options::default();
    let mut mem_cap_bytes: Option<usize> = None;
    let mut stream_standin: f32 = 0.0;
    let mut moe_spec_budget: usize = 0;
    let mut route_tail_skip: f32 = 0.0;
    let mut trace_path = String::new();
    let mut kv_tq4 = false;
    let mut direct_io = true;
    let mut profile = false;
    let mut kbench = false;
    let mut chat = String::new();
    let mut serve = String::new();
    let mut cache_slots = 1usize;
    let mut think = false;
    let mut effort: f64 = 0.0;
    let mut sp = SamplerParams { temp: 0.0, ..Default::default() };
    let mut spec_k = 0usize;
    let mut draft_conf: f32 = 0.0;
    let mut dflash_dir = String::new();
    let mut dflash_q4 = false;
    let mut use_suffix = false;
    let mut draft_opts = DraftOptions::default();
    let mut draft_k = 6usize;
    let mut i = 1;
    while i < argv.len() {
        let a = argv[i].as_str();
        let mut next = || {
            i += 1;
            argv.get(i).cloned().unwrap_or_else(|| die!("{a}: missing value"))
        };
        let num = |s: String| -> usize { s.parse().unwrap_or_else(|_| die!("{a}: not a number")) };
        match a {
            "-m" => {
                next();
            }
            "--ids" => ids_path = next(),
            "--ple" => opts.ple = Some(expand_tilde(&next())),
            "-p" => prompt = next(),
            "-f" => {
                let f = expand_tilde(&next());
                prompt = std::fs::read_to_string(&f).unwrap_or_else(|e| die!("-f {f}: {e}"));
            }
            "--raw" => {}
            "--logits" => logits_path = next(),
            "--kv" => {
                let v = next();
                match v.as_str() {
                    "f16" => kv_tq4 = false,
                    "tq4" => kv_tq4 = true,
                    _ => die!("--kv: expected f16 or tq4, got {v}"),
                }
            }
            "--dump" => dump = next(),
            "--dump-only" => dump_only = next(),
            "--ids-out" => ids_out = next(),
            "-c" => n_ctx = num(next()),
            "-n" => n_gen = num(next()),
            "--ubatch" => ubatch = num(next()),
            "--moe-cache" => opts.moe_cache_mib = Some(num(next())),
            "--mem" => mem_cap_bytes = Some(parse_mem_size(&next())),
            "--stream-standin" => {
                let s = next();
                stream_standin = s.parse().unwrap_or_else(|_| die!("--stream-standin: bad float {s}"));
                if stream_standin < 0.0 {
                    die!("--stream-standin must be >= 0");
                }
            }
            "--moe-spec-budget" => moe_spec_budget = num(next()),
            "--route-tail-skip" => {
                let s = next();
                route_tail_skip = s.parse().unwrap_or_else(|_| die!("--route-tail-skip: bad float {s}"));
                if !(0.0..1.0).contains(&route_tail_skip) {
                    die!("--route-tail-skip must be in [0, 1)");
                }
            }
            "--trace-experts" => trace_path = next(),
            "--no-direct" => direct_io = false,
            "--profile" => profile = true,
            "--kbench" => kbench = true,
            "--q8-bf16" => opts.q8_bf16 = true,
            "--load-only" => load_only = true,
            "--chat" => chat = next(),
            "-i" => chat = "-".into(),
            "--serve" => serve = next(),
            "--cache-slots" => cache_slots = num(next()),
            "--think" => {
                think = true;
                effort = 0.9;
            }
            "--effort" => {
                let s = next();
                effort = s.parse().unwrap_or_else(|_| die!("--effort: bad float {s}"));
                think = effort > 0.0;
            }
            "--temp" => {
                let s = next();
                sp.temp = s.parse().unwrap_or_else(|_| die!("--temp: bad float {s}"));
            }
            "--top-k" => {
                let s = next();
                sp.top_k = s.parse().unwrap_or_else(|_| die!("--top-k: bad int {s}"));
            }
            "--top-p" => {
                let s = next();
                sp.top_p = s.parse().unwrap_or_else(|_| die!("--top-p: bad float {s}"));
            }
            "--min-p" => {
                let s = next();
                sp.min_p = s.parse().unwrap_or_else(|_| die!("--min-p: bad float {s}"));
            }
            "--seed" => {
                let s = next();
                sp.seed = s.parse().unwrap_or_else(|_| die!("--seed: bad uint {s}"));
            }
            "--spec-selftest" => spec_k = num(next()),
            "--mtp" => opts.mtp = Some(expand_tilde(&next())),
            "--dflash" => dflash_dir = expand_tilde(&next()),
            "--dflash-q4" => dflash_q4 = true,
            "--draft" | "--draft-n" => draft_k = num(next()),
            "--draft-conf" => {
                let s = next();
                draft_conf = s.parse().unwrap_or_else(|_| die!("--draft-conf: bad float {s}"));
            }
            "--suffix" => use_suffix = true,
            "--draft-auto" => draft_opts.auto = true,
            "--draft-vocab" => draft_opts.vocab = num(next()),
            "--draft-full-head" => opts.draft_full_head = true,
            "-v" | "--no-warmup" => {}
            _ => die!("qwen4exp: unknown option {a}"),
        }
        i += 1;
    }
    let ub = ubatch.clamp(1, 4096);
    if spec_k > 0 && spec_k >= ub.min(MAX_VERIFY) {
        die!("--spec-selftest: K + 1 must fit --ubatch and be at most {MAX_VERIFY}");
    }
    // A single-row batch cannot verify drafts. DFlash takes precedence over
    // either form of MTP, and --draft 0 must not even open a sidecar.
    if draft_k == 0 || ub == 1 {
        dflash_dir.clear();
        opts.no_mtp = true;
    } else {
        opts.no_mtp = !dflash_dir.is_empty();
    }
    if opts.no_mtp {
        opts.mtp = None;
    }
    let vk = VkContext::init(true);
    let cache_mib = opts.moe_cache_mib;
    opts.mem_cap_bytes = mem_cap_bytes;
    let m = Q4Model::load(model_path, vk.clone(), true, opts);
    if (draft_opts.auto || draft_opts.vocab > 0) && (draft_k == 0 || (dflash_dir.is_empty() && m.mtp.is_none())) {
        die!("--draft-auto and --draft-vocab require DFlash2 or MTP and nonzero --draft");
    }
    let diff = (m.gpu_bytes as f64 - m.est_bytes as f64).abs() / m.gpu_bytes.max(1) as f64;
    eprintln!(
        "qwen4exp: GPU weights {} B, estimate {} B ({:.3}% apart), Vulkan heap allocated {} B",
        m.gpu_bytes,
        m.est_bytes,
        100.0 * diff,
        vk.allocated()
    );
    if load_only {
        return 0;
    }
    if kbench {
        let mut e = Q4Engine::new(&m, vk.clone(), 64, 4096, Some(1024), None, direct_io, false);
        e.kbench(&m);
        return 0;
    }
    if stream_standin > 0.0 {
        eprintln!("qwen4exp: --stream-standin {stream_standin} enabled (LOSSY: substituting uncached experts within budget)");
    }
    if moe_spec_budget > 0 {
        eprintln!("qwen4exp: --moe-spec-budget {moe_spec_budget} enabled (LOSSY: capping verify unique experts/layer)");
    }
    if route_tail_skip > 0.0 {
        eprintln!("qwen4exp: --route-tail-skip {route_tail_skip} enabled (LOSSY: dropping routed experts with weight < {route_tail_skip})");
    }
    let cfg = DraftConfig { k: draft_k, confidence: draft_conf, suffix: use_suffix, opts: draft_opts };
    if !serve.is_empty() {
        let (host, port_s) = match serve.rsplit_once(':') {
            Some((h, p)) => (if h.is_empty() { "127.0.0.1" } else { h }, p),
            None => ("127.0.0.1", serve.as_str()),
        };
        let port: u16 = port_s.parse().unwrap_or_else(|_| die!("--serve: bad port '{port_s}'"));
        let dflash = (!dflash_dir.is_empty()).then(|| Q4DFlash::new(&dflash_dir, &m, vk.clone(), ub, n_ctx, dflash_q4));
        let mut e = Q4Engine::with_checkpoints(&m, vk.clone(), ub, n_ctx, cache_mib, mem_cap_bytes, direct_io, kv_tq4, cache_slots);
        if let Some(df) = dflash.as_ref() {
            e.enable_taps(m.hp.n_embd, df.tap_layers());
        }
        e.stream_standin = stream_standin;
        e.moe_spec_budget = moe_spec_budget;
        e.route_tail_skip = route_tail_skip;
        if !trace_path.is_empty() {
            e.set_trace(&trace_path);
        }
        eprintln!("qwen4exp: Vulkan heap allocated {:.2} GiB", vk.allocated() as f64 / (1u64 << 30) as f64);
        let tok = Tokenizer::load(&m.files[0]);
        let model_id = std::path::Path::new(model_path)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("qwen4exp")
            .to_string();
        let sopt = ServerOptions {
            host: host.to_string(),
            port,
            model_id,
            effort,
            sp,
            max_tokens: n_gen,
            draft_n: draft_k,
            draft_opts,
            suffix: use_suffix,
            cache_slots,
            idle_unload_s: 0,
            warmup: false,
        };
        return run_server_qwen4(m, e, dflash, tok, sopt, draft_conf);
    }
    if !chat.is_empty() {
        let mut dflash = (!dflash_dir.is_empty()).then(|| Q4DFlash::new(&dflash_dir, &m, vk.clone(), ub, n_ctx, dflash_q4));
        let mut e = Q4Engine::new(&m, vk.clone(), ub, n_ctx, cache_mib, mem_cap_bytes, direct_io, kv_tq4);
        if let Some(df) = dflash.as_ref() {
            e.enable_taps(m.hp.n_embd, df.tap_layers());
        }
        e.stream_standin = stream_standin;
        e.moe_spec_budget = moe_spec_budget;
        e.route_tail_skip = route_tail_skip;
        if !trace_path.is_empty() {
            e.set_trace(&trace_path);
        }
        eprintln!("qwen4exp: Vulkan heap allocated {:.2} GiB", vk.allocated() as f64 / (1u64 << 30) as f64);
        return run_chat(&m, &mut e, dflash.as_mut(), &chat, if n_gen > 0 { n_gen } else { 1024 }, think, cfg);
    }
    let tok = (!prompt.is_empty() || n_gen > 0).then(|| Tokenizer::load(&m.files[0]));
    let ids: Vec<i32> = if !ids_path.is_empty() {
        let s = std::fs::read_to_string(&ids_path).unwrap_or_else(|e| die!("--ids {ids_path}: {e}"));
        s.split_whitespace().map(|w| w.parse().unwrap_or_else(|_| die!("--ids: bad id {w}"))).collect()
    } else if !prompt.is_empty() {
        tok.as_ref().unwrap().encode(&prompt, true)
    } else {
        die!("qwen4exp: give a prompt with --ids FILE, -p TEXT or --chat FILE")
    };
    if ids.is_empty() {
        die!("qwen4exp: empty prompt");
    }
    if !ids_out.is_empty() {
        let s: Vec<String> = ids.iter().map(|t| t.to_string()).collect();
        std::fs::write(&ids_out, s.join(" ")).unwrap_or_else(|err| die!("--ids-out {ids_out}: {err}"));
    }
    // The self-test's reference run includes K lookahead positions after
    // the requested output, including when -n defaults to zero.
    if spec_k > 0 {
        n_gen = n_gen.max(16);
    }
    let ctx = n_ctx.max(ids.len() + n_gen + spec_k);
    let mut dflash = (spec_k == 0 && !dflash_dir.is_empty()).then(|| Q4DFlash::new(&dflash_dir, &m, vk.clone(), ub, ctx, dflash_q4));
    let mut e = Q4Engine::new(&m, vk.clone(), ub, ctx, cache_mib, mem_cap_bytes, direct_io, kv_tq4);
    if let Some(df) = dflash.as_ref() {
        e.enable_taps(m.hp.n_embd, df.tap_layers());
    }
    e.stream_standin = stream_standin;
    e.moe_spec_budget = moe_spec_budget;
    e.route_tail_skip = route_tail_skip;
    if !trace_path.is_empty() {
        e.set_trace(&trace_path);
    }
    eprintln!("qwen4exp: Vulkan heap allocated {:.2} GiB", vk.allocated() as f64 / (1u64 << 30) as f64);
    if !dump.is_empty() {
        e.set_dump(&dump, &dump_only);
    }
    if spec_k > 0 {
        return spec_selftest(&m, &mut e, &ids, n_gen, spec_k);
    }
    let t0 = now_s();
    let logits = e.forward_with_dflash(&m, dflash.as_mut(), &ids, 0);
    let dt = now_s() - t0;
    eprintln!("qwen4exp: prompt {} tok in {:.3} s ({:.1} tok/s){}", ids.len(), dt, ids.len() as f64 / dt, e.expert_report());
    if profile && m.hp.ple.is_some() {
        eprintln!("qwen4exp: PLE lookup {:.2} ms (includes overlapped work)", e.ple_s * 1e3);
    }
    if !logits_path.is_empty() {
        let bytes: Vec<u8> = logits.iter().flat_map(|x| x.to_le_bytes()).collect();
        std::fs::write(&logits_path, bytes).unwrap_or_else(|err| die!("--logits {logits_path}: {err}"));
        return 0;
    }
    let mut out = Vec::with_capacity(n_gen);
    let t0 = now_s();
    e.reset_expert_stats();
    if profile {
        e.enable_profile();
    }
    let mut pos = ids.len();
    let st = decode(&m, &mut e, dflash.as_mut(), logits, &ids, &mut pos, n_gen, cfg, &|_| false, &mut |t| {
        out.push(t);
        if let Some(tk) = tok.as_ref() {
            use std::io::Write;
            std::io::stderr().write_all(&tk.decode_bytes(t)).unwrap_or_else(|err| die!("stderr: {err}"));
        }
    });
    if n_gen > 0 {
        let dt = now_s() - t0;
        eprintln!(
            "\nqwen4exp: generated {} tok in {dt:.2} s ({:.2} tok/s){}{}",
            st.tokens,
            st.tokens as f64 / dt,
            st.spec_report(),
            e.expert_report()
        );
        println!("{}", out.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(" "));
        if draft_opts.vocab != 0 {
            let status = dflash.as_ref().map_or_else(|| e.draft_vocab_status(), Q4DFlash::draft_vocab_status);
            eprintln!("draft vocab: {status}");
        }
        if profile {
            eprint!("{}", e.profile_report());
        }
    }
    0
}

pub(crate) fn expand_tilde(p: &str) -> String {
    match p.strip_prefix('~') {
        Some(rest) => format!("{}{}", std::env::var("HOME").unwrap_or_default(), rest),
        None => p.to_string(),
    }
}

fn argmax(v: &[f32]) -> i32 {
    if v.first().is_some_and(|x| x.is_nan()) { 0 } else { crate::sampler::argmax(v) }
}

/// Parse memory budget size like "22.5G", "23000M", "22GiB", or plain MiB integer into bytes.
pub(crate) fn parse_mem_size(s: &str) -> usize {
    let s = s.trim();
    let (num, mult) = if let Some(v) = s.strip_suffix("GiB").or_else(|| s.strip_suffix('G')).or_else(|| s.strip_suffix('g')) {
        (v, (1u64 << 30) as f64)
    } else if let Some(v) = s.strip_suffix("MiB").or_else(|| s.strip_suffix('M')).or_else(|| s.strip_suffix('m')) {
        (v, (1u64 << 20) as f64)
    } else {
        (s, (1u64 << 20) as f64)
    };
    let val: f64 = num.trim().parse().unwrap_or_else(|_| die!("--mem: invalid size '{s}'"));
    if !(val > 0.0 && val.is_finite()) {
        die!("--mem: size must be positive: '{s}'");
    }
    (val * mult) as usize
}

/// "RSS MiB (peak MiB), MemAvailable MiB" from /proc
fn mem_report() -> String {
    let kib = |file: &str, key: &str| -> u64 {
        std::fs::read_to_string(file)
            .ok()
            .and_then(|s| s.lines().find(|l| l.starts_with(key)).and_then(|l| l.split_whitespace().nth(1)?.parse().ok()))
            .unwrap_or(0)
    };
    format!(
        "RSS {} MiB (peak {} MiB), MemAvailable {} MiB",
        kib("/proc/self/status", "VmRSS:") / 1024,
        kib("/proc/self/status", "VmHWM:") / 1024,
        kib("/proc/meminfo", "MemAvailable:") / 1024
    )
}

/// Multi-turn greedy chat (ChatML). `path`: one user message per line (`\n` escapes a newline), `-` = stdin.
/// Each reply runs until `<|im_end|>` or `max_new` tokens; the KV cache and recurrent state carry across turns.
#[allow(clippy::too_many_arguments)]
fn run_chat(
    m: &Q4Model,
    e: &mut Q4Engine,
    mut dflash: Option<&mut Q4DFlash>,
    path: &str,
    max_new: usize,
    think: bool,
    cfg: DraftConfig,
) -> i32 {
    use std::io::{BufRead, Write};
    let tok = Tokenizer::load(&m.files[0]);
    let im_end = tok.find("<|im_end|>");
    let eos = m.files[0].get_int_or("tokenizer.ggml.eos_token_id", im_end as i64) as i32;
    let reader: Box<dyn BufRead> = if path == "-" {
        Box::new(std::io::BufReader::new(std::io::stdin()))
    } else {
        Box::new(std::io::BufReader::new(std::fs::File::open(path).unwrap_or_else(|err| die!("--chat {path}: {err}"))))
    };
    let mut pos = 0usize;
    let mut hist: Vec<i32> = Vec::new();
    for (turn, line) in reader.lines().enumerate() {
        let line = line.unwrap_or_else(|err| die!("--chat: {err}"));
        if line.trim().is_empty() {
            continue;
        }
        let msg = line.replace("\\n", "\n");
        let head = if pos == 0 { "" } else { "\n" };
        let compact_think = m.files[0].get_str("tokenizer.ggml.pre") == "qwen4";
        let gen_prefix = match (think, compact_think) {
            (true, true) => "<think>",
            (false, true) => "<think></think>",
            (true, false) => "<think>\n",
            (false, false) => "<think>\n\n</think>\n\n",
        };
        let text = format!("{head}<|im_start|>user\n{msg}<|im_end|>\n<|im_start|>assistant\n{gen_prefix}");
        let ids = tok.encode(&text, true);
        if pos + ids.len() + max_new >= e.n_ctx {
            die!("qwen4exp: turn {turn}: no room for reply and closing token ({} + {} + {max_new} + 1 > {})", pos, ids.len(), e.n_ctx);
        }
        e.reset_expert_stats();
        let t0 = now_s();
        let logits = e.forward_with_dflash(m, dflash.as_deref_mut(), &ids, pos);
        pos += ids.len();
        let pp = now_s() - t0;
        eprintln!("[turn {turn}: prompt {} tok in {pp:.2} s ({:.1} tok/s){}]", ids.len(), ids.len() as f64 / pp, e.expert_report());
        e.reset_expert_stats();
        let t0 = now_s();
        println!("### user\n{}\n### assistant", if msg.len() > 400 { format!("{}... [{} chars]", &msg[..msg.floor_char_boundary(300)], msg.len()) } else { msg.clone() });
        let track = cfg.suffix || cfg.opts.vocab > 0;
        if track {
            hist.extend_from_slice(&ids);
        }
        let mut reply = Vec::new();
        let mut stdout = std::io::stdout().lock();
        let st = decode(m, e, dflash.as_deref_mut(), logits, &hist, &mut pos, max_new, cfg, &|t| t == im_end || t == eos, &mut |t| {
            if track {
                reply.push(t);
            }
            stdout.write_all(&tok.decode_bytes(t)).and_then(|()| stdout.flush()).unwrap_or_else(|err| die!("stdout: {err}"));
        });
        let n = st.tokens;
        // close the turn as the template does: the reply ends with <|im_end|>
        let close = tok.encode("<|im_end|>", true);
        if track {
            hist.extend_from_slice(&reply);
            hist.extend_from_slice(&close);
        }
        e.forward_with_dflash(m, dflash.as_deref_mut(), &close, pos);
        pos += close.len();
        let dt = now_s() - t0;
        println!();
        eprintln!(
            "[turn {turn}: {n} tok in {dt:.2} s ({:.2} tok/s){}{}; ctx {pos}; {}]",
            n as f64 / dt.max(1e-9),
            st.spec_report(),
            e.expert_report(),
            mem_report()
        );
    }
    0
}

/// Decode statistics: tokens emitted, verification steps and accepted drafts (speculative decoding)
#[derive(Default)]
struct DecodeStats {
    tokens: usize,
    steps: usize,
    drafted: usize,
    accepted: usize,
    suffix_steps: usize,
    draft_s: f64,
    verify_s: f64,
}

impl DecodeStats {
    fn spec_report(&self) -> String {
        if self.steps == 0 {
            return String::new();
        }
        let suf = if self.suffix_steps > 0 { format!(", suffix {}/{} steps", self.suffix_steps, self.steps) } else { String::new() };
        format!(
            ", spec {:.2} tok/step, {}/{} drafts accepted ({:.0}%){suf}, draft {:.2} s, verify {:.2} s",
            self.tokens as f64 / self.steps as f64,
            self.accepted,
            self.drafted,
            100.0 * self.accepted as f64 / self.drafted.max(1) as f64,
            self.draft_s,
            self.verify_s
        )
    }
}


/// Greedy decoding from `logits` (the prediction for position `*pos`) until `stop` or `max_new` tokens. Every emitted
/// token is run through the trunk (so `*pos` ends past them); a stop token is neither emitted nor run.
/// With an MTP block and `draft_k` > 0, each step verifies the pending token plus `draft_k` MTP drafts in one trunk
/// pass and keeps the greedy-matching prefix: the emitted text is identical to plain decoding.
#[allow(clippy::too_many_arguments)]
fn decode(
    m: &Q4Model,
    e: &mut Q4Engine,
    mut dflash: Option<&mut Q4DFlash>,
    mut logits: Vec<f32>,
    prompt_hist: &[i32],
    pos: &mut usize,
    max_new: usize,
    cfg: DraftConfig,
    stop: &dyn Fn(i32) -> bool,
    emit: &mut dyn FnMut(i32),
) -> DecodeStats {
    let mut st = DecodeStats::default();
    if !cfg.enabled(m, e, dflash.is_some()) {
        while st.tokens < max_new {
            let next = argmax(&logits);
            if stop(next) {
                break;
            }
            emit(next);
            st.tokens += 1;
            logits = e.forward_with_dflash(m, dflash.as_deref_mut(), &[next], *pos);
            *pos += 1;
        }
        return st;
    }
    let nv = m.hp.n_vocab;
    let mut x = argmax(&logits);
    if stop(x) || max_new == 0 {
        return st;
    }
    emit(x);
    st.tokens = 1;
    if st.tokens == max_new {
        e.forward_with_dflash(m, dflash.as_deref_mut(), &[x], *pos);
        *pos += 1;
        return st;
    }
    let mut plan = DraftPlan::new(m, e, dflash.as_deref_mut(), cfg, prompt_hist);
    let mut emitted = vec![x];
    let mut verified = false;
    loop {
        let td = now_s();
        let drafts = plan.propose(m, e, dflash.as_deref_mut(), &emitted, *pos, verified);
        st.draft_s += now_s() - td;
        st.suffix_steps += usize::from(plan.copied);
        let kd = drafts.len();
        if kd == 0 {
            // suffix-only miss: single-token forward
            let tv = now_s();
            let lg = e.forward_with_dflash(m, dflash.as_deref_mut(), &[x], *pos);
            st.verify_s += now_s() - tv;
            *pos += 1;
            st.steps += 1;
            let next = argmax(&lg);
            if stop(next) || st.tokens == max_new {
                return st;
            }
            emit(next);
            st.tokens += 1;
            if st.tokens == max_new {
                e.forward_with_dflash(m, dflash.as_deref_mut(), &[next], *pos);
                *pos += 1;
                return st;
            }
            x = next;
            emitted.clear();
            emitted.push(x);
            verified = false;
            continue;
        }
        let mut batch = vec![x];
        batch.extend_from_slice(&drafts);
        let tv = now_s();
        let lg = e.verify_view(m, &batch, *pos);
        st.verify_s += now_s() - tv;
        let mut a = 0;
        let bonus = loop {
            let t = argmax(&lg[a * nv..(a + 1) * nv]);
            if a == kd || t != drafts[a] {
                break t;
            }
            a += 1;
        };
        let mut cand = drafts;
        cand.truncate(a);
        cand.push(bonus);
        // emit up to the first stop token and within the budget
        let s = cand.iter().position(|&t| stop(t)).unwrap_or(cand.len()).min(max_new - st.tokens);
        st.steps += 1;
        st.drafted += kd;
        st.accepted += a.min(s);
        // keep x and the emitted drafts; an emitted bonus stays pending (not yet run)
        let keep = 1 + s.min(a);
        e.commit(m, keep);
        plan.record(kd, a);
        let p0 = *pos;
        for &t in &cand[..s] {
            emit(t);
        }
        st.tokens += s;
        *pos += keep;
        if s < cand.len() || st.tokens == max_new {
            let td = now_s();
            if let Some(df) = dflash.as_deref_mut() {
                df.inject(e, p0, keep);
            } else if m.mtp.is_some() {
                e.finish_mtp(m, &batch[..keep], p0);
            }
            st.draft_s += now_s() - td;
            if s == cand.len() {
                e.forward_with_dflash(m, dflash.as_deref_mut(), &[bonus], *pos);
                *pos += 1;
            }
            return st;
        }
        x = bonus;
        emitted = cand;
        verified = true;
    }
}

/// Check speculative verification against plain greedy decode: drafts are the plain run's own tokens with every third
/// step's last draft corrupted, so both full accepts and rejections (state rollback) occur. Logits of every emitted
/// position must match the plain run bit for bit.
fn spec_selftest(m: &Q4Model, e: &mut Q4Engine, ids: &[i32], n_gen: usize, k: usize) -> i32 {
    let nv = m.hp.n_vocab;
    let mut logits = e.forward(m, ids, 0);
    let mut plain = Vec::with_capacity(n_gen + k);
    let mut plain_lg = Vec::with_capacity(n_gen + k);
    let t0 = now_s();
    for pos in (ids.len()..).take(n_gen + k) {
        let t = argmax(&logits);
        plain.push(t);
        plain_lg.push(logits);
        logits = e.forward(m, &[t], pos);
    }
    let t_plain = (now_s() - t0) / (n_gen + k) as f64;
    let logits = e.forward(m, ids, 0);
    let t0 = now_s();
    let mut out = vec![argmax(&logits)];
    let (mut pos, mut step, mut steps, mut accepted) = (ids.len(), 0usize, 0usize, 0usize);
    let mut worst = 0f32;
    while out.len() < n_gen {
        let x = *out.last().unwrap();
        let mut drafts: Vec<i32> = plain[out.len()..out.len() + k].to_vec();
        if step % 3 == 1 {
            drafts[k - 1] = (drafts[k - 1] + 1) % nv as i32;
        }
        step += 1;
        let mut batch = vec![x];
        batch.extend_from_slice(&drafts);
        let lg = e.verify(m, &batch, pos);
        let mut a = 0;
        while a < k && argmax(&lg[a * nv..(a + 1) * nv]) == drafts[a] {
            a += 1;
        }
        e.commit(m, a + 1);
        for j in 0..=a {
            // row j holds the logits of position pos + j, which plain decode produced as plain_lg[out.len() + j]
            let d = lg[j * nv..(j + 1) * nv].iter().zip(&plain_lg[out.len() + j]).fold(0f32, |w, (p, q)| w.max((p - q).abs()));
            worst = worst.max(d);
        }
        out.extend_from_slice(&drafts[..a]);
        out.push(argmax(&lg[a * nv..(a + 1) * nv]));
        pos += a + 1;
        steps += 1;
        accepted += a;
    }
    e.drain_commits();
    out.truncate(n_gen);
    let same = out == plain[..n_gen];
    let t_spec = (now_s() - t0) / steps as f64;
    println!(
        "spec selftest k={k}: {n_gen} tokens in {steps} steps ({accepted} drafts accepted), tokens {}, max |logit diff| {worst}; \
         plain {:.1} ms/token, verify+commit {:.1} ms/step",
        if same { "IDENTICAL" } else { "DIFFER" },
        t_plain * 1e3,
        t_spec * 1e3
    );
    if same && worst == 0.0 { 0 } else { 1 }
}
