//! Command line for `qwen4exp` models (selected by `main` from the GGUF architecture).
//!   -m PATH          model
//!   --ids FILE       prompt as whitespace-separated token ids
//!   -p TEXT          prompt text (GGUF BPE vocabulary, no chat template)
//!   --logits FILE    write the last prompt token's logits (f32) and exit
//!   --dump DIR       write intermediate activations under llama.cpp's names (compare: tools/cmp_dump.py)
//!   --dump-only L    comma-separated name substrings to dump (default: all)
//!   -c N             context cells (default 8192, at least the prompt plus -n)
//!   -n N             greedy-generate N tokens after the prompt
//!   --ubatch N       prompt tokens per forward pass (default 512)
//!   --load-only      load the weights, report memory, exit
use crate::die;
use crate::qwen4::engine::Q4Engine;
use crate::qwen4::model::Q4Model;
use crate::tokenizer::Tokenizer;
use crate::vk::VkContext;

pub fn run(argv: &[String], model_path: &str) -> i32 {
    let mut load_only = false;
    let (mut ids_path, mut prompt, mut logits_path, mut dump) = (String::new(), String::new(), String::new(), String::new());
    let mut dump_only = String::new();
    let mut n_gen = 0usize;
    let mut ubatch = 512usize;
    let mut n_ctx = 8192usize;
    let mut i = 1;
    while i < argv.len() {
        let a = argv[i].as_str();
        let mut next = || {
            i += 1;
            argv.get(i).cloned().unwrap_or_else(|| die!("{a}: missing value"))
        };
        match a {
            "-m" => {
                next();
            }
            "--ids" => ids_path = next(),
            "-p" => prompt = next(),
            "--logits" => logits_path = next(),
            "--dump" => dump = next(),
            "--dump-only" => dump_only = next(),
            "-c" => n_ctx = next().parse().unwrap_or_else(|_| die!("-c: not a number")),
            "-n" => n_gen = next().parse().unwrap_or_else(|_| die!("-n: not a number")),
            "--ubatch" => ubatch = next().parse().unwrap_or_else(|_| die!("--ubatch: not a number")),
            "--load-only" => load_only = true,
            _ => die!("qwen4exp: unknown option {a}"),
        }
        i += 1;
    }
    let vk = VkContext::init(true);
    let m = Q4Model::load(model_path, vk.clone(), true);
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
    let ids: Vec<i32> = if !ids_path.is_empty() {
        let s = std::fs::read_to_string(&ids_path).unwrap_or_else(|e| die!("--ids {ids_path}: {e}"));
        s.split_whitespace().map(|w| w.parse().unwrap_or_else(|_| die!("--ids: bad id {w}"))).collect()
    } else if !prompt.is_empty() {
        Tokenizer::load(&m.file).encode(&prompt, true)
    } else {
        die!("qwen4exp: give a prompt with --ids FILE or -p TEXT")
    };
    if ids.is_empty() {
        die!("qwen4exp: empty prompt");
    }
    let mut e = Q4Engine::new(&m, vk.clone(), ubatch.clamp(1, 4096), n_ctx.max(ids.len() + n_gen));
    if !dump.is_empty() {
        e.set_dump(&dump, &dump_only);
    }
    let t0 = crate::util::now_s();
    let mut logits = e.forward(&m, &ids, 0);
    eprintln!("qwen4exp: prompt {} tok in {:.3} s", ids.len(), crate::util::now_s() - t0);
    if !logits_path.is_empty() {
        let bytes: Vec<u8> = logits.iter().flat_map(|x| x.to_le_bytes()).collect();
        std::fs::write(&logits_path, bytes).unwrap_or_else(|err| die!("--logits {logits_path}: {err}"));
        return 0;
    }
    let mut out = Vec::with_capacity(n_gen);
    for pos in (ids.len()..).take(n_gen) {
        let next = logits.iter().enumerate().fold(0usize, |b, (i, &v)| if v > logits[b] { i } else { b }) as i32;
        out.push(next);
        logits = e.forward(&m, &[next], pos);
    }
    if n_gen > 0 {
        println!("{}", out.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(" "));
    }
    0
}
