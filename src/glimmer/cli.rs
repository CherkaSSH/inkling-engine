use super::{Engine, Options, Session, chat, engine, vision};
use crate::die;
use crate::gguf::GgufFile;
use crate::presets::expand_tilde;
use crate::qwen4::cli::parse_mem_size;
use crate::server::{ServerOptions, run_server_glimmer};
use crate::tokenizer::Tokenizer;
use crate::util::now_s;
use crate::vk::VkContext;
use serde_json::{Value, json};
use std::io::{BufRead, Write};

fn number<T: std::str::FromStr>(arg: &str, s: &str) -> T {
    s.parse().unwrap_or_else(|_| die!("{arg}: invalid number '{s}'"))
}

fn user_turn(tok: &Tokenizer, messages: &mut Value, images: &[vision::Image], prompt: &str, effort: f64) -> Vec<i32> {
    let history = messages.as_array_mut().unwrap();
    let mut parts = vec![];
    if history.is_empty() {
        parts.extend(images.iter().map(|_| json!({"type":"image"})));
    }
    parts.push(json!({"type":"text","text":prompt}));
    history.push(json!({"role":"user","content":parts}));
    let text = chat::render(messages, &Value::Null, effort).unwrap_or_else(|e| die!("{e}"));
    let text = if images.is_empty() {
        text
    } else {
        vision::expand(&text, images).unwrap_or_else(|e| die!("{e}"))
    };
    let ids = tok.encode(&text, true);
    if ids.iter().filter(|&&id| id == 200092).count() != images.iter().map(|img| img.tokens()).sum::<usize>() {
        die!("Glimmer: image token count mismatch");
    }
    ids
}

/// Keep interactive reasoning separate from stdout and from the next turn's history.
#[derive(Default)]
struct Thinking {
    open: bool,
}

impl Thinking {
    fn write(&mut self, out: &mut impl Write, text: &str, end: bool) -> std::io::Result<()> {
        if !text.is_empty() {
            if !self.open {
                writeln!(out, "<think>")?;
                self.open = true;
            }
            out.write_all(text.as_bytes())?;
        }
        if end && self.open {
            writeln!(out, "\n</think>")?;
            self.open = false;
        }
        Ok(())
    }
}

pub fn run(argv: &[String], file: GgufFile) -> i32 {
    let mut opt = Options {
        ctx: 16384,
        batch: 512,
        draft: 7,
        ..Default::default()
    };
    let mut server = ServerOptions {
        effort: 512.0,
        ..Default::default()
    };
    server.sp.top_k = 64;
    server.sp.min_p = 0.;
    let mut prompt = String::new();
    let (mut raw, mut tokens, mut bench, mut load_only, mut verbose, mut profile) =
        (false, false, false, false, false, false);
    let (mut pp, mut tg) = (512usize, 128usize);
    let (mut serve, mut chat_file, mut ids_in, mut ids_out, mut logits) = (None, None, None, None, None);
    let mut paths = Vec::new();
    let mut args = argv.iter().skip(1);
    while let Some(a) = args.next() {
        let mut next = || {
            args.next()
                .map(String::as_str)
                .unwrap_or_else(|| die!("{a}: missing value"))
        };
        match a.as_str() {
            "-m" => {
                next();
            }
            "-p" => prompt = next().into(),
            "-f" => prompt = std::fs::read_to_string(expand_tilde(next())).unwrap_or_else(|e| die!("-f: {e}")),
            "-c" => opt.ctx = number(a, next()),
            "-n" => server.max_tokens = number(a, next()),
            "-v" => verbose = true,
            "--raw" => raw = true,
            "--tokens" => tokens = true,
            "--bench" => bench = true,
            "--pp" => pp = number(a, next()),
            "--tg" => tg = number(a, next()),
            "--profile" => profile = true,
            "--ids" => ids_in = Some(expand_tilde(next())),
            "--ids-out" => ids_out = Some(expand_tilde(next())),
            "--logits" => logits = Some(expand_tilde(next())),
            "--load-only" => load_only = true,
            "--no-warmup" => server.warmup = false,
            "--ubatch" => opt.batch = number(a, next()),
            "--mem" => opt.mem = Some(parse_mem_size(next())),
            "--temp" => server.sp.temp = number(a, next()),
            "--top-k" => server.sp.top_k = number(a, next()),
            "--top-p" => server.sp.top_p = number(a, next()),
            "--min-p" => server.sp.min_p = number(a, next()),
            "--seed" => server.sp.seed = number(a, next()),
            "--effort" => server.effort = chat::effort(next()).unwrap_or_else(|e| die!("{e}")),
            "--kv" => {
                opt.mixed = match next() {
                    "mixed" => true,
                    "f16" => false,
                    _ => die!("Glimmer --kv requires f16 or mixed"),
                }
            }
            "--draft" | "--draft-n" => opt.draft = number(a, next()),
            "--suffix" => opt.suffix = true,
            "--ngram" => opt.ngram = true,
            "--draft-auto" => opt.auto = true,
            "--int8" => opt.int8 = true,
            "--draft-conf" => opt.confidence = number(a, next()),
            "--draft-tree" => opt.tree = true,
            "--dflash" => opt.dflash = Some(expand_tilde(next())),
            "--mmproj" => opt.mmproj = Some(expand_tilde(next())),
            "--image" => paths.push(expand_tilde(next())),
            "--cache-slots" => server.cache_slots = number(a, next()),
            "--serve" => serve = Some(next()),
            "--chat" => chat_file = Some(expand_tilde(next())),
            "-i" => chat_file = Some("-".to_owned()),
            _ => die!("unsupported Glimmer argument {a}"),
        }
    }
    if bench {
        if pp == 0 || tg == 0 {
            die!("--pp and --tg must be positive");
        }
        opt.ctx = opt.ctx.max(pp.saturating_add(tg));
        server.max_tokens = tg;
        server.sp.temp = 0.;
    }
    if !(2..=1048576).contains(&opt.ctx) || !(1..=1024).contains(&opt.batch) || opt.draft > 15 {
        die!("Glimmer requires -c 2..1048576, --ubatch 1..1024 and --draft 0..15");
    }
    if opt.tree && opt.confidence != 0.0 {
        die!("choose either --draft-tree or --draft-conf");
    }
    if !(0.0..=1.0).contains(&opt.confidence) {
        die!("Glimmer --draft-conf requires 0..1");
    }
    if !paths.is_empty() && (raw || ids_in.is_some() || bench || serve.is_some() || (opt.mmproj.is_none() && !tokens)) {
        die!("--image requires a chat prompt and --mmproj for inference");
    }
    if chat_file.is_some() && (raw || ids_in.is_some() || bench || serve.is_some()) {
        die!("--chat requires chat-formatted prompts");
    }
    opt.batch = opt.batch.min(opt.ctx);
    opt.draft = opt.draft.min(opt.batch - 1);
    if opt.draft == 0 || logits.is_some() {
        opt.dflash = None;
    }
    if opt.dflash.is_none() && !opt.suffix && !opt.ngram {
        opt.draft = 0;
    }
    if (chat_file.is_some() || serve.is_some()) && server.cache_slots > 0 {
        opt.rewind = 2048;
    }
    engine::validate(&file);
    let tok = Tokenizer::load(&file);
    if tok.size() != engine::VOCAB || tok.eos != 200001 || tok.find("<|eot|>") != 200008 {
        die!("incompatible Glimmer tokenizer");
    }
    let images: Vec<_> = paths
        .iter()
        .map(|p| vision::load(p).unwrap_or_else(|e| die!("{e}")))
        .collect();
    let mut messages = json!([]);
    let mut ids = if let Some(path) = ids_in {
        std::fs::read_to_string(path)
            .unwrap_or_else(|e| die!("--ids: {e}"))
            .split_whitespace()
            .map(|s| number("--ids", s))
            .collect()
    } else if bench {
        (0..pp).map(|i| 1024 + ((i * 73) % 8192) as i32).collect()
    } else if raw {
        tok.encode(&prompt, true)
    } else if serve.is_some() || load_only || (chat_file.is_some() && prompt.is_empty()) {
        vec![]
    } else {
        user_turn(&tok, &mut messages, &images, &prompt, server.effort)
    };
    if ids.iter().any(|&i| i < 0 || i as usize >= tok.size()) {
        die!("prompt id outside vocabulary");
    }
    if tokens || ids_out.is_some() {
        let text = ids.iter().map(i32::to_string).collect::<Vec<_>>().join(" ") + "\n";
        if let Some(p) = ids_out {
            std::fs::write(p, &text).unwrap_or_else(|e| die!("--ids-out: {e}"));
        }
        if tokens {
            print!("{text}");
            return 0;
        }
    }
    if (ids.is_empty() && ((!load_only && serve.is_none() && chat_file.is_none()) || logits.is_some()))
        || ids.len() > opt.ctx
    {
        die!("expected a nonempty prompt within the context");
    }
    if let Some(addr) = serve {
        let (host, port) = addr.rsplit_once(':').unwrap_or(("127.0.0.1", addr));
        server.host = host.to_owned();
        server.port = number("--serve", port);
        server.model_id = std::path::Path::new(&file.path)
            .file_stem()
            .unwrap()
            .to_string_lossy()
            .into_owned();
    }
    let t0 = now_s();
    let mut session = Session::new(Engine::load(file, VkContext::init(verbose), opt));
    eprintln!("loaded in {:.2} s", now_s() - t0);
    if load_only {
        return 0;
    }
    if server.warmup && (serve.is_some() || chat_file.is_some() || bench) {
        session
            .e
            .forward(&[1], 0, 1, &mut &[][..], false, super::Branch::default());
    }
    session.e.g.profile = profile;
    if serve.is_some() {
        return run_server_glimmer(session, tok, server);
    }
    if let Some(path) = logits {
        session.prefill(&ids, &images);
        let mut out = std::io::BufWriter::new(std::fs::File::create(path).unwrap_or_else(|e| die!("--logits: {e}")));
        for v in session.last {
            out.write_all(&v.to_le_bytes())
                .unwrap_or_else(|e| die!("--logits: {e}"));
        }
        out.flush().unwrap_or_else(|e| die!("--logits: {e}"));
        return 0;
    }
    let mut input = chat_file.as_deref().map(|path| -> Box<dyn BufRead> {
        if path == "-" {
            Box::new(std::io::stdin().lock())
        } else {
            Box::new(std::io::BufReader::new(
                std::fs::File::open(path).unwrap_or_else(|e| die!("--chat: {e}")),
            ))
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
            ids = user_turn(
                &tok,
                &mut messages,
                &images,
                line.trim_end_matches(['\n', '\r']),
                server.effort,
            );
        }
        if ids.len() >= session.context() {
            die!("Glimmer prompt exceeds context; increase -c");
        }
        let max = if server.max_tokens == 0 {
            session.context() - ids.len()
        } else {
            server.max_tokens
        };
        let mut parser = chat::OutputParser::new(&tok, &Value::Null);
        let mut thinking = Thinking::default();
        let interactive = chat_file.as_deref() == Some("-");
        let mut reply = String::new();
        let mut stdout = std::io::stdout().lock();
        let st = session.generate(&ids, &images, server.sp, max, |id, _| {
            if bench {
                return true;
            }
            let result = if raw {
                stdout.write_all(&tok.decode_bytes(id))
            } else {
                let delta = parser.push(id);
                if interactive
                    && thinking
                        .write(&mut std::io::stderr(), &delta.reasoning, tok.is_special(id))
                        .is_err()
                {
                    return false;
                }
                if input.is_some() {
                    reply.push_str(&delta.content);
                }
                stdout.write_all(delta.content.as_bytes())
            };
            result.and_then(|_| stdout.flush()).is_ok()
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
            let tail = parser.flush();
            if interactive {
                let _ = thinking.write(&mut std::io::stderr(), &tail.reasoning, true);
            }
            let _ = writeln!(stdout, "{}", tail.content);
            reply.push_str(&tail.content);
        }
        if profile {
            session.e.g.report();
        }
        if input.is_none() {
            break;
        }
        messages
            .as_array_mut()
            .unwrap()
            .push(json!({"role":"assistant","content":reply}));
        ids.clear();
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interactive_thinking_streams_until_message_end_or_token_limit() {
        let tok = Tokenizer::glimmer_vocab();
        for (suffix, answer) in [("<|eom|><|start|>assistant to=user<|message|>42", "42"), ("", "")] {
            let mut parser = chat::OutputParser::new(&tok, &Value::Null);
            let mut thinking = Thinking::default();
            let mut trace = Vec::new();
            let mut reply = String::new();
            for id in tok.encode(&format!(" to=self<|message|>café{suffix}"), true) {
                let delta = parser.push(id);
                thinking
                    .write(&mut trace, &delta.reasoning, tok.is_special(id))
                    .unwrap();
                if !delta.content.is_empty() {
                    assert!(trace.ends_with(b"</think>\n"));
                }
                reply.push_str(&delta.content);
            }
            thinking.write(&mut trace, &parser.flush().reasoning, true).unwrap();
            assert_eq!(String::from_utf8(trace).unwrap(), "<think>\ncafé\n</think>\n");
            assert_eq!(reply, answer);
        }
    }
}
