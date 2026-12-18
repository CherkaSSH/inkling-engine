use super::{Engine, Session, chat, effort_name, image, model::Options};
use crate::die;
use crate::gguf::GgufFile;
use crate::qwen4::cli::{expand_tilde, parse_mem_size};
use crate::server::{ServerOptions, run_server_nano};
use crate::tokenizer::Tokenizer;
use crate::util::now_s;
use crate::vk::VkContext;
use serde_json::{Value, json};
use std::io::{BufRead, Write};

fn text_ids(tok: &Tokenizer, messages: &Value, effort: f64, images: &[image::Image]) -> Vec<i32> {
    let mut prompt = chat::render(messages, None, effort_name(effort)).unwrap_or_else(|e| die!("{e}"));
    if !images.is_empty() {
        prompt = image::expand(&prompt, images).unwrap_or_else(|e| die!("{e}"));
    }
    let ids = tok.encode(&prompt, true);
    if !images.is_empty()
        && ids.iter().filter(|&&id| matches!(id, 10 | 12)).count()
            != images.iter().map(|img| img.tokens()).sum::<usize>()
    {
        die!("image token count does not match the supplied images");
    }
    ids
}

fn number<T: std::str::FromStr>(flag: &str, s: &str) -> T {
    s.parse().unwrap_or_else(|_| die!("{flag}: invalid number '{s}'"))
}

pub fn run(argv: &[String], file: GgufFile) -> i32 {
    let mut opt = Options { ctx: 16384, batch: 512, draft: 3, ..Default::default() };
    let mut server = ServerOptions::default();
    server.sp.top_k = 0;
    server.sp.top_p = 1.0;
    server.sp.min_p = 0.005;
    let mut prompt = String::new();
    let (mut ids_file, mut ids_out, mut logits, mut serve, mut chat_file) = (None, None, None, None, None);
    let mut paths = Vec::new();
    let (mut raw, mut tokens, mut bench, mut load_only, mut verbose) = (false, false, false, false, false);
    let (mut pp, mut tg) = (512usize, 128usize);
    let mut args = argv.iter().skip(1).peekable();
    while let Some(a) = args.next() {
        let mut next = || args.next().map(String::as_str).unwrap_or_else(|| die!("{a}: missing value"));
        match a.as_str() {
            "-m" => {
                next();
            }
            "-p" => prompt = next().into(),
            "-f" => prompt = std::fs::read_to_string(expand_tilde(next())).unwrap_or_else(|e| die!("-f: {e}")),
            "--raw" => raw = true,
            "--tokens" => tokens = true,
            "--ids" => ids_file = Some(expand_tilde(next())),
            "--ids-out" => ids_out = Some(expand_tilde(next())),
            "--logits" => logits = Some(expand_tilde(next())),
            "--load-only" => load_only = true,
            "--profile" => opt.profile = true,
            "--bench" => bench = true,
            "--pp" => pp = number(a, next()),
            "--tg" => tg = number(a, next()),
            "--serve" => serve = Some(next()),
            "--chat" => chat_file = Some(expand_tilde(next())),
            "-i" => chat_file = Some("-".to_owned()),
            "--no-warmup" => server.warmup = false,
            "--cache-slots" => server.cache_slots = number(a, next()),
            "-c" => opt.ctx = number(a, next()),
            "--ubatch" => opt.batch = number(a, next()),
            "-n" => server.max_tokens = number(a, next()),
            "--temp" => server.sp.temp = number(a, next()),
            "--top-k" => server.sp.top_k = number(a, next()),
            "--top-p" => server.sp.top_p = number(a, next()),
            "--min-p" => server.sp.min_p = number(a, next()),
            "--seed" => server.sp.seed = number(a, next()),
            "--effort" => {
                server.effort = match next() {
                    "low" => 0.2,
                    "high" => 0.9,
                    "max" => 0.99,
                    s => number(a, s),
                }
            }
            "--kv" => {
                opt.tq4 = match next() {
                    "f16" => false,
                    "tq4" => true,
                    _ => die!("Nano --kv requires f16 or tq4"),
                }
            }
            "--mem" => opt.mem = Some(parse_mem_size(next())),
            "--moe-cache" => opt.cache = Some(number(a, next())),
            "--no-stream" => opt.cache = Some(0),
            "--stream" => {
                opt.cache = Some(if args.peek().is_some_and(|s| s.parse::<usize>().is_ok()) {
                    number(a, args.next().unwrap())
                } else {
                    4096
                })
            }
            "--requant-attn" => opt.requant = true,
            "--prefetch" => opt.prefetch = true,
            "--draft-q4" => opt.draft_q4 = true,
            "--ngram" => opt.ngram = true,
            "--suffix" => opt.suffix = true,
            "--mtp" => opt.mtp = Some(expand_tilde(next())),
            "--mmproj" => opt.mmproj = Some(expand_tilde(next())),
            "--image" => paths.push(expand_tilde(next())),
            "--draft" | "--draft-n" => opt.draft = number(a, next()),
            "--draft-conf" => opt.confidence = number(a, next()),
            "--draft-vocab" => opt.vocab = number(a, next()),
            "--draft-auto" => opt.auto = true,
            "-v" => verbose = true,
            _ => die!("unsupported Nano argument {a}"),
        }
    }
    if bench {
        opt.ctx = opt.ctx.max(pp.saturating_add(tg));
        server.max_tokens = tg;
        server.sp.temp = 0.;
    }
    if !(2..=1048576).contains(&opt.ctx) || !(1..=1024).contains(&opt.batch) {
        die!("Nano requires -c 2..1048576 and --ubatch 1..1024");
    }
    if opt.draft > 7 || !(0.0..=1.0).contains(&opt.confidence) {
        die!("Nano requires --draft 0..7 and --draft-conf 0..1");
    }
    if !(0.0..=0.99).contains(&server.effort) {
        die!("--effort must be low, high, max or 0..0.99");
    }
    if !paths.is_empty() && (raw || ids_file.is_some() || bench || serve.is_some() || (opt.mmproj.is_none() && !tokens))
    {
        die!("--image requires a chat prompt and --mmproj for inference");
    }
    if opt.batch == 1 {
        opt.draft = 0;
    }
    if chat_file.is_some() || serve.is_some() {
        opt.slots = server.cache_slots;
    }
    let tok = Tokenizer::load(&file);
    let images: Vec<_> = paths.iter().map(|p| image::load(p).unwrap_or_else(|e| die!("{e}"))).collect();
    let mut messages = json!([]);
    let mut ids = if let Some(path) = ids_file {
        std::fs::read_to_string(path)
            .unwrap_or_else(|e| die!("--ids: {e}"))
            .split_whitespace()
            .map(|s| number("--ids", s))
            .collect()
    } else if bench {
        (0..pp).map(|i| 1024 + ((i * 73) % 8192) as i32).collect()
    } else if raw {
        tok.encode(&prompt, true)
    } else if serve.is_some() || (chat_file.is_some() && prompt.is_empty()) || load_only {
        vec![]
    } else {
        messages = json!([{"role":"user","content":"[IMG]".repeat(images.len())+&prompt}]);
        text_ids(&tok, &messages, server.effort, &images)
    };
    if ids.iter().any(|&i| i < 0 || i as usize >= tok.size()) {
        die!("prompt id outside vocabulary");
    }
    if tokens || ids_out.is_some() {
        let text = ids.iter().map(i32::to_string).collect::<Vec<_>>().join(" ") + "\n";
        if let Some(path) = ids_out {
            std::fs::write(path, &text).unwrap_or_else(|e| die!("--ids-out: {e}"));
        }
        if tokens {
            print!("{text}");
            return 0;
        }
    }
    if !load_only && serve.is_none() && chat_file.is_none() && (ids.is_empty() || ids.len() >= opt.ctx) {
        die!("expected a nonempty prompt shorter than {} tokens", opt.ctx);
    }
    server.model_id = std::path::Path::new(&file.path).file_stem().unwrap().to_string_lossy().into_owned();
    let t0 = now_s();
    let e = Engine::load(file, VkContext::init(verbose), opt, tok.size());
    eprintln!("loaded in {:.2} s", now_s() - t0);
    if load_only {
        return 0;
    }
    let mut session = Session::new(e, tok.eos);
    if server.warmup && (serve.is_some() || chat_file.is_some() || bench) {
        session.e.reset();
        session.e.forward(&[1], 0, false, true, &mut &[][..]);
    }
    if let Some(addr) = serve {
        let (host, port) = addr.rsplit_once(':').unwrap_or(("127.0.0.1", addr));
        server.host = host.to_owned();
        server.port = number("--serve", port);
        return run_server_nano(session, tok, server);
    }
    if let Some(path) = logits {
        if ids.is_empty() || ids.len() > session.context() {
            die!("--logits requires a prompt within the context");
        }
        session.prefill(&ids, &images);
        let mut f = std::io::BufWriter::new(std::fs::File::create(path).unwrap_or_else(|e| die!("--logits: {e}")));
        for v in session.last {
            f.write_all(&v.to_le_bytes()).unwrap_or_else(|e| die!("--logits: {e}"));
        }
        f.flush().unwrap_or_else(|e| die!("--logits: {e}"));
        return 0;
    }
    let mut input: Option<Box<dyn BufRead>> = chat_file.as_deref().map(|p| -> Box<dyn BufRead> {
        if p == "-" {
            Box::new(std::io::stdin().lock())
        } else {
            Box::new(std::io::BufReader::new(std::fs::File::open(p).unwrap_or_else(|e| die!("--chat: {e}"))))
        }
    });
    loop {
        if ids.is_empty() {
            let Some(reader) = input.as_mut() else { break };
            if chat_file.as_deref() == Some("-") {
                eprint!("> ");
            }
            let mut line = String::new();
            if reader.read_line(&mut line).unwrap_or_else(|e| die!("--chat: {e}")) == 0 {
                break;
            }
            let prefix =
                if messages.as_array().unwrap().is_empty() { "[IMG]".repeat(images.len()) } else { String::new() };
            messages
                .as_array_mut()
                .unwrap()
                .push(json!({"role":"user","content":prefix+line.trim_end_matches(['\n','\r'])}));
            ids = text_ids(&tok, &messages, server.effort, &images);
        }
        if ids.len() >= session.context() {
            die!("Nano prompt exceeds context; increase -c");
        }
        let max = if server.max_tokens == 0 && !bench { session.context() - ids.len() } else { server.max_tokens };
        let mut reply = Vec::new();
        let mut stdout = std::io::stdout().lock();
        let st = session.generate(&ids, &images, server.sp, max, |t, _| {
            if bench {
                return true;
            }
            let start = reply.len();
            tok.decode_into(t, &mut reply);
            let ok = stdout.write_all(&reply[start..]).and_then(|_| stdout.flush()).is_ok();
            if input.is_none() {
                reply.clear();
            }
            ok
        });
        if bench {
            println!(
                "pp{} {:.2} tok/s | tg{} {:.2} tok/s",
                ids.len(),
                ids.len() as f64 / st.t_prompt,
                st.completion_tokens,
                st.completion_tokens.saturating_sub(1) as f64 / st.t_gen.max(1e-9)
            );
        } else {
            let _ = writeln!(stdout);
        }
        if session.e.opt.profile {
            session.e.report();
        }
        if input.is_none() {
            break;
        }
        messages.as_array_mut().unwrap().push(json!({"role":"assistant","content":String::from_utf8_lossy(&reply)}));
        ids.clear();
    }
    0
}
