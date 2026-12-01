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
//!   --chat FILE      multi-turn ChatML chat: one user message per line (`\n` escapes), `-` reads stdin
//!   --think          let the model think (default: empty <think></think> block)
//!   --ubatch N       prompt tokens per forward pass (default 512)
//!   --moe-cache MiB  stream routed experts from the SSD through a GPU slot cache of MiB (default: resident when the
//!                    experts fit 8 GiB, else streamed through a cache that fills 22 GiB of GPU memory in total)
//!   --no-direct      stream experts through the page cache instead of O_DIRECT
//!   --profile        print per-kernel GPU time of the generation phase (-n)
//!   --q8-bf16        store BF16 matrices as Q8_0 (half the bytes; types without a GPU kernel always are Q8_0)
//!   --load-only      load the weights, report memory, exit
use crate::die;
use crate::qwen4::engine::Q4Engine;
use crate::qwen4::model::{Q4Model, Q4Options};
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
    let mut direct_io = true;
    let mut profile = false;
    let mut chat = String::new();
    let mut think = false;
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
            "--logits" => logits_path = next(),
            "--dump" => dump = next(),
            "--dump-only" => dump_only = next(),
            "--ids-out" => ids_out = next(),
            "-c" => n_ctx = num(next()),
            "-n" => n_gen = num(next()),
            "--ubatch" => ubatch = num(next()),
            "--moe-cache" => opts.moe_cache_mib = Some(num(next())),
            "--no-direct" => direct_io = false,
            "--profile" => profile = true,
            "--q8-bf16" => opts.q8_bf16 = true,
            "--load-only" => load_only = true,
            "--chat" => chat = next(),
            "--think" => think = true,
            _ => die!("qwen4exp: unknown option {a}"),
        }
        i += 1;
    }
    let vk = VkContext::init(true);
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
    let cache_mib = opts.moe_cache_mib;
    if !chat.is_empty() {
        let mut e = Q4Engine::new(&m, vk.clone(), ubatch.clamp(1, 4096), n_ctx, cache_mib, direct_io);
        eprintln!("qwen4exp: Vulkan heap allocated {:.2} GiB", vk.allocated() as f64 / (1u64 << 30) as f64);
        return run_chat(&m, &mut e, &chat, if n_gen > 0 { n_gen } else { 1024 }, think);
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
    let mut e = Q4Engine::new(&m, vk.clone(), ubatch.clamp(1, 4096), n_ctx.max(ids.len() + n_gen), cache_mib, direct_io);
    eprintln!("qwen4exp: Vulkan heap allocated {:.2} GiB", vk.allocated() as f64 / (1u64 << 30) as f64);
    if !dump.is_empty() {
        e.set_dump(&dump, &dump_only);
    }
    let t0 = now_s();
    let mut logits = e.forward(&m, &ids, 0);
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
    for pos in (ids.len()..).take(n_gen) {
        let next = argmax(&logits);
        out.push(next);
        if let Some(t) = tok.as_ref() {
            use std::io::Write;
            eprint!("{}", t.decode(next));
            let _ = std::io::stderr().flush();
        }
        logits = e.forward(&m, &[next], pos);
    }
    if n_gen > 0 {
        let dt = now_s() - t0;
        eprintln!("\nqwen4exp: generated {n_gen} tok in {dt:.2} s ({:.2} tok/s){}", n_gen as f64 / dt, e.expert_report());
        println!("{}", out.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(" "));
        if profile {
            eprint!("{}", e.profile_report());
        }
    }
    0
}

fn argmax(v: &[f32]) -> i32 {
    v.iter().enumerate().fold(0usize, |b, (i, &x)| if x > v[b] { i } else { b }) as i32
}

/// "VmHWM (peak RSS) MiB, MemAvailable MiB" from /proc
fn mem_report() -> String {
    let kib = |file: &str, key: &str| -> u64 {
        std::fs::read_to_string(file)
            .ok()
            .and_then(|s| s.lines().find(|l| l.starts_with(key)).and_then(|l| l.split_whitespace().nth(1)?.parse().ok()))
            .unwrap_or(0)
    };
    format!(
        "peak RSS {} MiB, MemAvailable {} MiB",
        kib("/proc/self/status", "VmHWM:") / 1024,
        kib("/proc/meminfo", "MemAvailable:") / 1024
    )
}

/// Multi-turn greedy chat (ChatML). `path`: one user message per line (`\n` escapes a newline), `-` = stdin.
/// Each reply runs until `<|im_end|>` or `max_new` tokens; the KV cache and recurrent state carry across turns.
fn run_chat(m: &Q4Model, e: &mut Q4Engine, path: &str, max_new: usize, think: bool) -> i32 {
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
    for (turn, line) in reader.lines().enumerate() {
        let line = line.unwrap_or_else(|err| die!("--chat: {err}"));
        if line.trim().is_empty() {
            continue;
        }
        let msg = line.replace("\\n", "\n");
        let head = if pos == 0 { "" } else { "\n" };
        let gen_prefix = if think { "<think>\n" } else { "<think>\n\n</think>\n\n" };
        let text = format!("{head}<|im_start|>user\n{msg}<|im_end|>\n<|im_start|>assistant\n{gen_prefix}");
        let ids = tok.encode(&text, true);
        if pos + ids.len() + max_new > e.n_ctx {
            die!("qwen4exp: turn {turn}: context full ({} + {} + {max_new} > {})", pos, ids.len(), e.n_ctx);
        }
        e.reset_expert_stats();
        let t0 = now_s();
        let mut logits = e.forward(m, &ids, pos);
        pos += ids.len();
        let pp = now_s() - t0;
        eprintln!("[turn {turn}: prompt {} tok in {pp:.2} s ({:.1} tok/s){}]", ids.len(), ids.len() as f64 / pp, e.expert_report());
        e.reset_expert_stats();
        let t0 = now_s();
        let mut n = 0usize;
        println!("### user\n{}\n### assistant", if msg.len() > 400 { format!("{}... [{} chars]", &msg[..msg.floor_char_boundary(300)], msg.len()) } else { msg.clone() });
        while n < max_new {
            let next = argmax(&logits);
            if next == im_end || next == eos {
                break;
            }
            print!("{}", tok.decode(next));
            let _ = std::io::stdout().flush();
            logits = e.forward(m, &[next], pos);
            pos += 1;
            n += 1;
        }
        // close the turn as the template does: the reply ends with <|im_end|>
        let close = tok.encode("<|im_end|>", true);
        e.forward(m, &close, pos);
        pos += close.len();
        let dt = now_s() - t0;
        println!();
        eprintln!("[turn {turn}: {n} tok in {dt:.2} s ({:.2} tok/s){}; ctx {pos}; {}]", n as f64 / dt.max(1e-9), e.expert_report(), mem_report());
    }
    0
}
