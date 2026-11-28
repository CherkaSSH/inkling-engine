// Inkling 2 chat format: prompt rendering (Rust port of the GGUF chat template) and parsing of generated tokens
// into reasoning / text / tool-call channels.
use std::collections::BTreeMap;

use serde_json::{Map, Value};

use crate::tokenizer::Tokenizer;

#[derive(Debug, thiserror::Error)]
#[error("{0}")]
pub struct ChatError(pub String);

fn reject<T>(msg: impl Into<String>) -> Result<T, ChatError> {
    Err(ChatError(msg.into()))
}

/// Jinja truthiness for JSON values ("is defined and x" in the template).
fn truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().unwrap_or(0.0) != 0.0,
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

fn field<'a>(obj: &'a Value, key: &str) -> &'a Value {
    static NULL: Value = Value::Null;
    obj.as_object().and_then(|m| m.get(key)).unwrap_or(&NULL)
}

fn str_or<'a>(v: &'a Value, def: &'a str) -> &'a str {
    v.as_str().unwrap_or(def)
}

/// Recursively serialize JSON with sorted object keys (matches Python `json.dumps(..., sort_keys=True, separators=(',', ':'), ensure_ascii=False)`).
fn write_sorted_json(v: &Value, out: &mut String) {
    match v {
        Value::Object(map) => {
            out.push('{');
            let sorted: BTreeMap<&str, &Value> =
                map.iter().map(|(k, v)| (k.as_str(), v)).collect();
            for (i, (k, val)) in sorted.into_iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push_str(&serde_json::to_string(k).unwrap());
                out.push(':');
                write_sorted_json(val, out);
            }
            out.push('}');
        }
        Value::Array(arr) => {
            out.push('[');
            for (i, item) in arr.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_sorted_json(item, out);
            }
            out.push(']');
        }
        _ => {
            out.push_str(&serde_json::to_string(v).unwrap());
        }
    }
}

/// Thinking effort as the template accepts it: null (0.9), a number in [0, 0.99], or one of
/// none/minimal/low/medium/high/xhigh/max.
pub fn parse_effort(e: &Value) -> Result<f64, ChatError> {
    let v = match e {
        Value::Null => 0.9,
        Value::String(s) => match s.trim_matches([' ', '\t', '\n']) {
            "none" => 0.0,
            "minimal" => 0.1,
            "low" => 0.2,
            "medium" => 0.7,
            "high" => 0.9,
            "xhigh" | "max" => 0.99,
            _ => return reject(format!("Unknown reasoning_effort: {s}")),
        },
        Value::Number(n) => n
            .as_f64()
            .ok_or_else(|| ChatError("reasoning_effort must be a valid number".into()))?,
        _ => return reject("reasoning_effort must be a string or a number"),
    };
    if !(0.0..=0.99).contains(&v) {
        return reject("reasoning_effort must be in [0.0, 0.99]");
    }
    Ok(v)
}

pub fn effort_text(e: f64) -> String {
    if e == 0.0 {
        return "0".to_string();
    }
    e.to_string()
}

pub fn render_chat(messages: &Value, tools: &Value, effort: f64) -> Result<String, ChatError> {
    let msgs = messages
        .as_array()
        .ok_or_else(|| ChatError("messages must be an array".into()))?;
    let effort_msg = format!(
        "<|message_system|><|content_text|>Thinking effort level: {}<|end_message|>",
        effort_text(effort)
    );
    let mut out = String::new();

    if truthy(tools) {
        let tools_arr = tools
            .as_array()
            .ok_or_else(|| ChatError("tools must be an array".into()))?;
        let mut specs = Vec::with_capacity(tools_arr.len());
        for tool in tools_arr {
            let fn_obj = if field(tool, "function").is_null() {
                tool
            } else {
                field(tool, "function")
            };
            let desc = field(fn_obj, "description");
            let params = field(fn_obj, "parameters");
            let ty = field(tool, "type");
            let mut spec = Map::new();
            spec.insert(
                "description".into(),
                if truthy(desc) {
                    desc.clone()
                } else {
                    Value::String(String::new())
                },
            );
            spec.insert("name".into(), field(fn_obj, "name").clone());
            spec.insert(
                "parameters".into(),
                if truthy(params) {
                    params.clone()
                } else {
                    Value::Object(Map::new())
                },
            );
            spec.insert(
                "type".into(),
                if truthy(ty) {
                    ty.clone()
                } else {
                    Value::String("function".into())
                },
            );
            specs.push(Value::Object(spec));
        }
        out.push_str("<|message_system|>tool_declare<|content_xml|>");
        write_sorted_json(&Value::Array(specs), &mut out);
        out.push_str("<|end_message|>");
    }

    let mut effort_emitted = false;
    for m in msgs {
        let role = str_or(field(m, "role"), "");
        let base_rtok = match role {
            "user" => "<|message_user|>",
            "assistant" => "<|message_model|>",
            "system" => "<|message_system|>",
            "tool" => "<|message_tool|>",
            _ => return reject(format!("Unknown message role: {role}")),
        };
        if !effort_emitted && role != "system" {
            out.push_str(&effort_msg);
            effort_emitted = true;
        }
        let mut rtok = base_rtok.to_string();
        if role == "tool" {
            if truthy(field(m, "name")) {
                rtok.push_str(str_or(field(m, "name"), ""));
            } else if truthy(field(m, "tool_call_id")) {
                let target_id = field(m, "tool_call_id");
                for prev in msgs {
                    if str_or(field(prev, "role"), "") != "assistant"
                        || !truthy(field(prev, "tool_calls"))
                    {
                        continue;
                    }
                    if let Some(tcs) = field(prev, "tool_calls").as_array() {
                        for tc in tcs {
                            if field(tc, "id") == target_id
                                && let Some(name) = field(field(tc, "function"), "name").as_str()
                            {
                                rtok.push_str(name);
                            }
                        }
                    }
                }
            }
        } else if role == "assistant" && truthy(field(m, "name")) {
            rtok.push_str(str_or(field(m, "name"), ""));
        }

        let content = field(m, "content");
        let reasoning = field(m, "reasoning_content");
        let calls = field(m, "tool_calls");
        let assistant = role == "assistant";

        if assistant && truthy(reasoning) {
            out.push_str(&rtok);
            out.push_str("<|content_thinking|>");
            out.push_str(str_or(reasoning, ""));
            out.push_str("<|end_message|>");
        }
        if let Some(s) = content.as_str() {
            if truthy(content) || !(assistant && (truthy(calls) || truthy(reasoning))) {
                out.push_str(&rtok);
                out.push_str("<|content_text|>");
                out.push_str(s);
                out.push_str("<|end_message|>");
            }
        } else if truthy(content) {
            let parts = content
                .as_array()
                .ok_or_else(|| ChatError("message content must be a string or an array of parts".into()))?;
            for part in parts {
                if let Some(s) = part.as_str() {
                    out.push_str(&rtok);
                    out.push_str("<|content_text|>");
                    out.push_str(s);
                    out.push_str("<|end_message|>");
                    continue;
                }
                let ty = field(part, "type");
                let t = str_or(ty, "");
                if ty.is_null() || t == "text" || t == "input_text" {
                    out.push_str(&rtok);
                    out.push_str("<|content_text|>");
                    out.push_str(str_or(field(part, "text"), ""));
                    out.push_str("<|end_message|>");
                } else if t == "image" || t == "input_image" || t == "image_url" {
                    if role != "user" && role != "tool" {
                        return reject("Image content is only supported for user and tool messages");
                    }
                    return reject("image input is not supported by this engine (no vision encoder)");
                } else if t == "audio" || t == "input_audio" || t == "audio_url" {
                    return reject("Inkling 2 does not accept audio input");
                } else {
                    return reject(format!("Unsupported content part type: {t}"));
                }
            }
        }

        if assistant && truthy(calls)
            && let Some(tcs) = calls.as_array() {
                for tc in tcs {
                    let fn_obj = field(tc, "function");
                    let name = field(fn_obj, "name")
                        .as_str()
                        .ok_or_else(|| ChatError("tool call function name must be a string".into()))?;
                    if truthy(field(m, "name")) && str_or(field(m, "name"), "") != name {
                        return reject(format!(
                            "assistant name {} does not match its tool call {name}",
                            str_or(field(m, "name"), "")
                        ));
                    }
                    let mut args = if truthy(field(fn_obj, "arguments")) {
                        field(fn_obj, "arguments").clone()
                    } else {
                        Value::Object(Map::new())
                    };
                    if let Some(s) = args.as_str() {
                        args = serde_json::from_str(s)
                            .map_err(|_| ChatError("tool call arguments are not valid JSON".into()))?;
                        if !truthy(&args) {
                            args = Value::Object(Map::new());
                        }
                    }
                    let obj = args
                        .as_object()
                        .ok_or_else(|| ChatError("tool call arguments must be an object".into()))?;
                    let sorted: BTreeMap<&str, &Value> =
                        obj.iter().map(|(k, v)| (k.as_str(), v)).collect();
                    out.push_str("<|message_model|>");
                    out.push_str(name);
                    out.push_str("<|content_invoke_tool_json|>{\"name\":");
                    out.push_str(&serde_json::to_string(name).unwrap());
                    out.push_str(",\"args\":{");
                    for (i, (k, v)) in sorted.into_iter().enumerate() {
                        if i > 0 {
                            out.push(',');
                        }
                        out.push_str(&serde_json::to_string(k).unwrap());
                        out.push(':');
                        out.push_str(&serde_json::to_string(v).unwrap());
                    }
                    out.push_str("}}<|end_message|>");
                }
            }
        if assistant {
            out.push_str("<|content_model_end_sampling|>");
        }
    }
    if !effort_emitted {
        out.push_str(&effort_msg);
    }
    Ok(out)
}

#[derive(Clone, Debug)]
pub struct ToolCall {
    pub name: String,
    pub arguments: String,
}

/// Removes and returns the longest prefix of `pending` that ends on a whole UTF-8 character.
pub fn take_utf8(pending: &mut Vec<u8>) -> String {
    let mut cut = pending.len();
    for back in 1..=4usize.min(pending.len()) {
        let c = pending[pending.len() - back];
        if (c & 0xC0) == 0x80 {
            continue;
        }
        let need = if c >= 0xF0 {
            4
        } else if c >= 0xE0 {
            3
        } else if c >= 0xC0 {
            2
        } else {
            1
        };
        if need > back {
            cut = pending.len() - back;
        }
        break;
    }
    let taken: Vec<u8> = pending.drain(..cut).collect();
    String::from_utf8_lossy(&taken).into_owned()
}

#[derive(Default, Debug)]
pub struct OutputDelta {
    pub reasoning: String,
    pub content: String,
    pub calls: Vec<ToolCall>,
    pub content_token: bool,
}

impl OutputDelta {
    pub fn is_empty(&self) -> bool {
        self.reasoning.is_empty() && self.content.is_empty() && self.calls.is_empty()
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum State {
    Outside,
    Header,
    Body,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Reasoning,
    Content,
    Tool,
}

pub struct OutputParser<'a> {
    tok: &'a Tokenizer,
    t_message: i32,
    t_end: i32,
    t_thinking: i32,
    t_tool: i32,
    st: State,
    k: Kind,
    header: String,
    body: Vec<u8>,
    pending: Vec<u8>,
}

impl<'a> OutputParser<'a> {
    pub fn new(tok: &'a Tokenizer) -> Self {
        Self {
            tok,
            t_message: tok.find("<|message_model|>"),
            t_end: tok.find("<|end_message|>"),
            t_thinking: tok.find("<|content_thinking|>"),
            t_tool: tok.find("<|content_invoke_tool_json|>"),
            st: State::Outside,
            k: Kind::Content,
            header: String::new(),
            body: Vec::new(),
            pending: Vec::new(),
        }
    }

    fn emit(&mut self, d: &mut OutputDelta, bytes: &[u8]) {
        self.pending.extend_from_slice(bytes);
        let text = take_utf8(&mut self.pending);
        if self.k == Kind::Reasoning {
            d.reasoning.push_str(&text);
        } else {
            d.content.push_str(&text);
        }
    }

    fn finish_message(&mut self, d: &mut OutputDelta) {
        if self.st == State::Body && self.k == Kind::Tool {
            let body_str = String::from_utf8_lossy(&self.body);
            if let Ok(j) = serde_json::from_str::<Value>(&body_str) {
                let name = j
                    .get("name")
                    .and_then(|v| v.as_str())
                    .map(String::from)
                    .unwrap_or_else(|| self.header.clone());
                let arguments = j
                    .get("args")
                    .map(|v| serde_json::to_string(v).unwrap())
                    .unwrap_or_else(|| "{}".to_string());
                d.calls.push(ToolCall { name, arguments });
            } else {
                self.k = Kind::Content;
                let bytes = std::mem::take(&mut self.body);
                self.emit(d, &bytes);
            }
        }
        if !self.pending.is_empty() {
            let text = String::from_utf8_lossy(&self.pending);
            if self.k == Kind::Reasoning {
                d.reasoning.push_str(&text);
            } else {
                d.content.push_str(&text);
            }
            self.pending.clear();
        }
        self.body.clear();
        self.st = State::Outside;
    }

    pub fn push(&mut self, id: i32) -> OutputDelta {
        let mut d = OutputDelta::default();
        if id == self.t_message {
            self.finish_message(&mut d);
            self.st = State::Header;
            self.header.clear();
        } else if id == self.t_end {
            self.finish_message(&mut d);
        } else if self.st == State::Header
            && self.tok.is_special(id)
            && self.tok.decode(id).starts_with("<|content_")
        {
            self.k = if id == self.t_thinking {
                Kind::Reasoning
            } else if id == self.t_tool {
                Kind::Tool
            } else {
                Kind::Content
            };
            self.st = State::Body;
        } else if self.st == State::Header {
            self.header.push_str(&self.tok.decode(id));
        } else if self.st == State::Body && self.k == Kind::Tool {
            self.body.extend_from_slice(&self.tok.decode_bytes(id));
        } else {
            if self.st == State::Outside {
                self.k = Kind::Content;
            }
            d.content_token = self.k == Kind::Content;
            let bytes = self.tok.decode_bytes(id);
            self.emit(&mut d, &bytes);
        }
        d
    }

    pub fn flush(&mut self) -> OutputDelta {
        let mut d = OutputDelta::default();
        if !self.pending.is_empty() {
            let text = String::from_utf8_lossy(&self.pending);
            if self.k == Kind::Reasoning {
                d.reasoning.push_str(&text);
            } else {
                d.content.push_str(&text);
            }
            self.pending.clear();
        }
        d
    }
}
