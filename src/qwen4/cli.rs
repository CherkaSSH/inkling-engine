//! Command line for `qwen4exp` models (selected by `main` from the GGUF architecture).
//!   -m PATH          model
//!   --ids FILE       prompt as whitespace-separated token ids
//!   -p TEXT          prompt text (tokenized with the GGUF BPE vocabulary, no chat template)
//!   --logits FILE    write the last prompt token's logits (f32) and exit
//!   --dump DIR       write intermediate activations (llama.cpp names, see tools/ref_dump.cpp)
//!   -n N             greedy-generate N tokens after the prompt
//!   --ubatch N       prompt tokens per forward pass (default 512)
//!   --load-only      load the weights, report memory, exit
use crate::die;
use crate::qwen4::model::Q4Model;
use crate::vk::VkContext;

pub fn run(argv: &[String], model_path: &str) -> i32 {
    let mut load_only = false;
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
    0
}
