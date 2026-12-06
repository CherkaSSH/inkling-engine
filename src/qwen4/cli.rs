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
//!   --suffix         CPU prompt-lookup (n-gram suffix) drafting before MTP fallback (lossless; works with or without --mtp)
//!   --draft N        most MTP drafts per step (default 6; adapts per step to the accepted length; 0 = plain decoding)
//!   --draft-full-head  MTP drafts read the target LM head (default: a Q4_K copy, half the bytes)
//!   --ubatch N       prompt tokens per forward pass (default 512)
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
use crate::qwen4::engine::Q4Engine;
use crate::qwen4::model::{Q4Model, Q4Options};
use crate::sampler::SamplerParams;
use crate::server::{Q4ServerConfig, ServerOptions, run_server_qwen4};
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
    let mut think = false;
    let mut effort: f64 = 0.0;
    let mut sp = SamplerParams { temp: 0.0, ..Default::default() };
    let mut spec_k = 0usize;
    let mut draft_conf: f32 = 0.0;
    let mut dflash_dir = String::new();
    let mut dflash_q4 = false;
    let mut use_suffix = false;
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
            "--draft-full-head" => opts.draft_full_head = true,
            "-v" | "--no-warmup" => {}
            _ => die!("qwen4exp: unknown option {a}"),
        }
        i += 1;
    }
    let vk = VkContext::init(true);
    let cache_mib = opts.moe_cache_mib;
    opts.mem_cap_bytes = mem_cap_bytes;
    opts.no_mtp = !dflash_dir.is_empty() && opts.mtp.is_none();
    let m = Q4Model::load(model_path, vk.clone(), true, opts);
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
    if !serve.is_empty() {
        let (host, port_s) = match serve.rsplit_once(':') {
            Some((h, p)) => (if h.is_empty() { "127.0.0.1" } else { h }, p),
            None => ("127.0.0.1", serve.as_str()),
        };
        let port: u16 = port_s.parse().unwrap_or_else(|_| die!("--serve: bad port '{port_s}'"));
        let ub = ubatch.clamp(1, 4096);
        let dflash = (!dflash_dir.is_empty()).then(|| Q4DFlash::new(&dflash_dir, &m, vk.clone(), ub, n_ctx, dflash_q4));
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
            suffix: use_suffix,
            cache_slots: 0,
            idle_unload_s: 0,
            warmup: false,
        };
        let qcfg = Q4ServerConfig { draft_k, draft_conf, use_suffix };
        return run_server_qwen4(m, e, dflash, tok, sopt, qcfg);
    }
    if !chat.is_empty() {
        let ub = ubatch.clamp(1, 4096);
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
        return run_chat(&m, &mut e, dflash.as_mut(), &chat, if n_gen > 0 { n_gen } else { 1024 }, think, draft_k, draft_conf, use_suffix);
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
    let ub = ubatch.clamp(1, 4096);
    let ctx = n_ctx.max(ids.len() + n_gen);
    let mut dflash = (!dflash_dir.is_empty()).then(|| Q4DFlash::new(&dflash_dir, &m, vk.clone(), ub, ctx, dflash_q4));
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
        return spec_selftest(&m, &mut e, &ids, n_gen.max(16), spec_k);
    }
    let t0 = now_s();
    let logits = forward_with_dflash(&m, &mut e, dflash.as_mut(), &ids, 0);
    let dt = now_s() - t0;
    eprintln!("qwen4exp: prompt {} tok in {:.3} s ({:.1} tok/s){}", ids.len(), dt, ids.len() as f64 / dt, e.expert_report());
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
    let st = decode(&m, &mut e, dflash.as_mut(), logits, &ids, &mut pos, n_gen, draft_k, draft_conf, use_suffix, &|_| false, &mut |t| {
        out.push(t);
        if let Some(tk) = tok.as_ref() {
            use std::io::Write;
            eprint!("{}", tk.decode(t));
            let _ = std::io::stderr().flush();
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
        if profile {
            eprint!("{}", e.profile_report());
        }
    }
    0
}

fn expand_tilde(p: &str) -> String {
    match p.strip_prefix('~') {
        Some(rest) => format!("{}{}", std::env::var("HOME").unwrap_or_default(), rest),
        None => p.to_string(),
    }
}

fn argmax(v: &[f32]) -> i32 {
    v.iter().enumerate().fold(0usize, |b, (i, &x)| if x > v[b] { i } else { b }) as i32
}

/// Parse memory budget size like "22.5G", "23000M", "22GiB", or plain MiB integer into bytes.
fn parse_mem_size(s: &str) -> usize {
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

/// Run `forward` in `e.max_t`-sized chunks, injecting DFlash2 target taps after each chunk when enabled.
fn forward_with_dflash(m: &Q4Model, e: &mut Q4Engine, dflash: Option<&mut Q4DFlash>, ids: &[i32], pos0: usize) -> Vec<f32> {
    let Some(df) = dflash else {
        return e.forward(m, ids, pos0);
    };
    let mut logits = Vec::new();
    let mut p = pos0;
    for chunk in ids.chunks(e.max_t) {
        logits = e.forward(m, chunk, p);
        df.inject(e, p, chunk.len());
        p += chunk.len();
    }
    logits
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
    draft_k: usize,
    draft_conf: f32,
    use_suffix: bool,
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
        if pos + ids.len() + max_new > e.n_ctx {
            die!("qwen4exp: turn {turn}: context full ({} + {} + {max_new} > {})", pos, ids.len(), e.n_ctx);
        }
        e.reset_expert_stats();
        let t0 = now_s();
        let logits = forward_with_dflash(m, e, dflash.as_deref_mut(), &ids, pos);
        pos += ids.len();
        let pp = now_s() - t0;
        eprintln!("[turn {turn}: prompt {} tok in {pp:.2} s ({:.1} tok/s){}]", ids.len(), ids.len() as f64 / pp, e.expert_report());
        e.reset_expert_stats();
        let t0 = now_s();
        println!("### user\n{}\n### assistant", if msg.len() > 400 { format!("{}... [{} chars]", &msg[..msg.floor_char_boundary(300)], msg.len()) } else { msg.clone() });
        hist.extend_from_slice(&ids);
        let turn_hist = hist.clone();
        let st = decode(m, e, dflash.as_deref_mut(), logits, &turn_hist, &mut pos, max_new, draft_k, draft_conf, use_suffix, &|t| t == im_end || t == eos, &mut |t| {
            hist.push(t);
            print!("{}", tok.decode(t));
            let _ = std::io::stdout().flush();
        });
        let n = st.tokens;
        // close the turn as the template does: the reply ends with <|im_end|>
        let close = tok.encode("<|im_end|>", true);
        hist.extend_from_slice(&close);
        forward_with_dflash(m, e, dflash.as_deref_mut(), &close, pos);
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

/// CPU prompt-lookup (n-gram suffix) drafter: find the latest earlier occurrence of the last 3..=5 tokens
/// in `hist` and return up to `max_k` following tokens.
fn suffix_draft(hist: &[i32], max_k: usize, min_pat: usize) -> Option<Vec<i32>> {
    let n = hist.len();
    if n <= min_pat || max_k == 0 {
        return None;
    }
    for pat_len in (min_pat..=5.min(n - 1)).rev() {
        let pat = &hist[n - pat_len..n];
        let max_start = n - pat_len - 1;
        for s in (0..=max_start).rev() {
            if &hist[s..s + pat_len] == pat {
                let start = s + pat_len;
                let end = (start + max_k).min(n);
                if end > start {
                    return Some(hist[start..end].to_vec());
                }
            }
        }
    }
    None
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
    draft_k: usize,
    draft_conf: f32,
    use_suffix: bool,
    stop: &dyn Fn(i32) -> bool,
    emit: &mut dyn FnMut(i32),
) -> DecodeStats {
    let mut st = DecodeStats::default();
    let k = draft_k.min(crate::qwen4::engine::MAX_VERIFY - 1);
    let has_spec = (dflash.is_some() || m.mtp.is_some() || use_suffix) && k > 0;
    if !has_spec {
        while st.tokens < max_new {
            let next = argmax(&logits);
            if stop(next) {
                break;
            }
            emit(next);
            st.tokens += 1;
            logits = forward_with_dflash(m, e, dflash.as_deref_mut(), &[next], *pos);
            *pos += 1;
        }
        return st;
    }
    let nv = m.hp.n_vocab;
    let mut x = argmax(&logits);
    if stop(x) || max_new == 0 {
        return st;
    }
    let mut hist = prompt_hist.to_vec();
    hist.push(x);
    emit(x);
    st.tokens = 1;
    if st.tokens == max_new {
        forward_with_dflash(m, e, dflash.as_deref_mut(), &[x], *pos);
        *pos += 1;
        return st;
    }
    // draft length adapts per step: one more after a fully accepted step, else one past the accepted prefix
    let mut kc = k;
    let get_drafts = |e: &mut Q4Engine,
                      dflash: &mut Option<&mut Q4DFlash>,
                      hist: &[i32],
                      anchor: i32,
                      pos0: usize,
                      mtp_toks: &[i32],
                      mtp_pos: usize,
                      from_res: bool,
                      kc: usize,
                      st: &mut DecodeStats|
     -> Vec<i32> {
        if use_suffix
            && let Some(d) = suffix_draft(hist, kc, if dflash.is_some() || m.mtp.is_some() { 5 } else { 3 })
        {
            st.suffix_steps += 1;
            if dflash.is_none() && m.mtp.is_some() {
                let td = now_s();
                e.mtp_advance(m, mtp_toks, mtp_pos, from_res);
                st.draft_s += now_s() - td;
            }
            return d;
        }
        if let Some(df) = dflash.as_deref_mut() {
            let td = now_s();
            let d = df.draft(m, e, anchor, pos0, kc);
            st.draft_s += now_s() - td;
            return d;
        }
        if m.mtp.is_some() {
            let td = now_s();
            let d = e.draft(m, mtp_toks, mtp_pos, kc, from_res, draft_conf);
            st.draft_s += now_s() - td;
            d
        } else {
            Vec::new()
        }
    };
    let mut drafts = get_drafts(e, &mut dflash, &hist, x, *pos, &[x], *pos, false, kc, &mut st);
    loop {
        let kd = drafts.len();
        if kd == 0 {
            // suffix-only miss: single-token forward
            let tv = now_s();
            let lg = forward_with_dflash(m, e, dflash.as_deref_mut(), &[x], *pos);
            st.verify_s += now_s() - tv;
            *pos += 1;
            st.steps += 1;
            let next = argmax(&lg);
            if stop(next) || st.tokens == max_new {
                return st;
            }
            hist.push(next);
            emit(next);
            st.tokens += 1;
            if st.tokens == max_new {
                forward_with_dflash(m, e, dflash.as_deref_mut(), &[next], *pos);
                *pos += 1;
                return st;
            }
            x = next;
            drafts = get_drafts(e, &mut dflash, &hist, x, *pos, &[x], *pos, false, k, &mut st);
            continue;
        }
        let mut batch = vec![x];
        batch.extend_from_slice(&drafts);
        let tv = now_s();
        let lg = e.verify(m, &batch, *pos);
        st.verify_s += now_s() - tv;
        let mut a = 0;
        while a < kd && argmax(&lg[a * nv..(a + 1) * nv]) == drafts[a] {
            a += 1;
        }
        let bonus = argmax(&lg[a * nv..(a + 1) * nv]);
        let mut cand = drafts[..a].to_vec();
        cand.push(bonus);
        // emit up to the first stop token and within the budget
        let s = cand.iter().position(|&t| stop(t)).unwrap_or(cand.len()).min(max_new - st.tokens);
        st.steps += 1;
        st.drafted += kd;
        st.accepted += a.min(s);
        // keep x and the emitted drafts; an emitted bonus stays pending (not yet run)
        let keep = 1 + s.min(a);
        e.commit(m, keep);
        let p0 = *pos;
        for &t in &cand[..s] {
            hist.push(t);
            emit(t);
        }
        st.tokens += s;
        *pos += keep;
        if s < cand.len() {
            if let Some(df) = dflash.as_deref_mut() {
                let td = now_s();
                df.inject(e, p0, keep);
                st.draft_s += now_s() - td;
            }
            return st;
        }
        if st.tokens == max_new {
            if let Some(df) = dflash.as_deref_mut() {
                let td = now_s();
                df.inject(e, p0, keep);
                st.draft_s += now_s() - td;
            }
            forward_with_dflash(m, e, dflash.as_deref_mut(), &[bonus], *pos);
            *pos += 1;
            return st;
        }
        x = bonus;
        kc = if dflash.is_some() && !e.is_streaming() {
            if a == kd { (kd + 1).min(k) } else { (a + 1).clamp(3.min(k), k) }
        } else if a == kd {
            (kd + 1).min(k)
        } else {
            (a + 1).min(k)
        };
        if !use_suffix && let Some(df) = dflash.as_deref_mut() {
            let td = now_s();
            drafts = df.inject_and_draft(m, e, p0, keep, x, *pos, kc);
            st.draft_s += now_s() - td;
        } else {
            if let Some(df) = dflash.as_deref_mut() {
                let td = now_s();
                df.inject(e, p0, keep);
                st.draft_s += now_s() - td;
            }
            drafts = get_drafts(e, &mut dflash, &hist, x, *pos, &cand, p0 + 1, true, kc, &mut st);
        }
    }
}

/// Check speculative verification against plain greedy decode: drafts are the plain run's own tokens with every third
/// step's last draft corrupted, so both full accepts and rejections (state rollback) occur. Logits of every emitted
/// position must match the plain run bit for bit.
fn spec_selftest(m: &Q4Model, e: &mut Q4Engine, ids: &[i32], n_gen: usize, k: usize) -> i32 {
    let nv = m.hp.n_vocab;
    let mut logits = e.forward(m, ids, 0);
    let mut plain = Vec::with_capacity(n_gen);
    let mut plain_lg = Vec::with_capacity(n_gen);
    let t0 = now_s();
    for pos in (ids.len()..).take(n_gen + k) {
        let t = argmax(&logits);
        plain.push(t);
        plain_lg.push(logits.clone());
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
