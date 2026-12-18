//! NemoChonk's GGUF text template, extended with Mistral Common v15 tool and thinking chunks.
use std::collections::HashMap;
use std::fmt::Write;

use serde_json::Value;

use crate::chat::{OutputDelta, ToolCall, take_utf8};
use crate::tokenizer::Tokenizer;

const THINK: &str = "[THINK]";
const END_THINK: &str = "[/THINK]";
const CALL: &str = "[TOOL_CALLS]";
const ARGS: &str = "[ARGS]";
const IMAGE: &str = "[IMG]";

// v15 uses json.dumps(ensure_ascii=False), including the spaces after separators.
// Keep schema property order, which can determine the order of generated arguments.
fn json(out: &mut String, value: &Value) {
    match value {
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i != 0 {
                    out.push_str(", ");
                }
                json(out, item);
            }
            out.push(']');
        }
        Value::Object(obj) => {
            out.push('{');
            for (i, (key, item)) in obj.iter().enumerate() {
                if i != 0 {
                    out.push_str(", ");
                }
                out.push_str(&serde_json::to_string(key).unwrap());
                out.push_str(": ");
                json(out, item);
            }
            out.push('}');
        }
        _ => write!(out, "{value}").unwrap(),
    }
}

fn list<'a>(value: Option<&'a Value>, field: &str) -> Result<&'a [Value], String> {
    match value {
        Some(Value::Array(items)) => Ok(items),
        None | Some(Value::Null) => Ok(&[]),
        _ => Err(format!("{field} must be an array")),
    }
}

fn function_name(tool: &Value) -> Result<&str, String> {
    if tool.get("type").is_some_and(|t| t != "function") {
        return Err("Nano only supports function tools".into());
    }
    tool["function"]["name"]
        .as_str()
        .filter(|s| !s.is_empty())
        .ok_or_else(|| "tool function name must be a non-empty string".into())
}

fn available_tools(out: &mut String, tools: &[Value]) -> Result<(), String> {
    if tools.is_empty() {
        return Ok(());
    }
    out.push_str("[AVAILABLE_TOOLS][");
    for (i, tool) in tools.iter().enumerate() {
        function_name(tool)?;
        let f = &tool["function"];
        if i != 0 {
            out.push_str(", ");
        }
        // Function.strict isn't included in the v15 prompt.
        write!(out, r#"{{"type": "function", "function": {{"name": {}, "description": "#, f["name"]).unwrap();
        match &f["description"] {
            Value::Null => out.push_str("\"\""),
            desc @ Value::String(_) => json(out, desc),
            _ => return Err("tool description must be a string".into()),
        }
        out.push_str(", \"parameters\": ");
        match &f["parameters"] {
            Value::Null => out.push_str("{}"),
            params @ Value::Object(_) => json(out, params),
            _ => return Err("tool parameters must be an object".into()),
        }
        out.push_str("}}");
    }
    out.push_str("][/AVAILABLE_TOOLS]");
    Ok(())
}

fn tool_call(out: &mut String, call: &Value) -> Result<(), String> {
    out.push_str(CALL);
    out.push_str(function_name(call)?);
    out.push_str(ARGS);
    match &call["function"]["arguments"] {
        Value::Null => out.push_str("{}"),
        Value::String(s) if s.is_empty() => out.push_str("{}"),
        Value::String(s) => {
            let obj = serde_json::from_str::<serde_json::Map<String, Value>>(s)
                .map_err(|_| "tool arguments must be a JSON object")?;
            json(out, &Value::Object(obj));
        }
        obj @ Value::Object(_) => json(out, obj),
        _ => return Err("tool arguments must be an object".into()),
    }
    Ok(())
}

fn is_image(part: &Value) -> bool {
    matches!(part["type"].as_str(), Some("image" | "image_url" | "input_image"))
}

fn content(out: &mut String, message: &Value, after_text: &mut bool, images: &mut usize) -> Result<(), String> {
    let assistant = message["role"] == "assistant";
    let mut has_reasoning = false;
    if assistant {
        let a = &message["reasoning_content"];
        let b = &message["reasoning"];
        if !a.is_null() && !b.is_null() && a != b {
            return Err("reasoning_content and reasoning must agree".into());
        }
        let reasoning = if a.is_null() { b } else { a };
        if !reasoning.is_null() {
            let text = reasoning.as_str().ok_or("reasoning must be a string")?;
            if !text.is_empty() {
                has_reasoning = true;
                *after_text = false;
                write!(out, "{THINK}{text}{END_THINK}").unwrap();
            }
        }
    }
    // v15 joins adjacent text messages with two newlines, but chunks in
    // the same message have no separator.
    let mut sep = if *after_text { "\n\n" } else { "" };
    match &message["content"] {
        Value::String(text) => {
            if !text.is_empty() {
                out.push_str(sep);
                out.push_str(text);
                *after_text = true;
            }
        }
        Value::Null if assistant => (),
        Value::Array(parts) => {
            for part in parts {
                match part["type"].as_str() {
                    Some("text" | "input_text") => {
                        let text = part["text"].as_str().ok_or("text chunk requires text")?;
                        if !text.is_empty() {
                            out.push_str(sep);
                            out.push_str(text);
                            *after_text = true;
                            sep = "";
                        }
                    }
                    _ if is_image(part) && matches!(message["role"].as_str(), Some("user" | "tool")) => {
                        *images += 1;
                        *after_text = false;
                        sep = "";
                        out.push_str(IMAGE);
                    }
                    Some("thinking") if assistant => {
                        if has_reasoning {
                            return Err("cannot combine thinking chunks with reasoning fields".into());
                        }
                        *after_text = false;
                        sep = "";
                        out.push_str(THINK);
                        out.push_str(part["thinking"].as_str().ok_or("thinking chunk requires thinking")?);
                        if part["closed"] != false {
                            out.push_str(END_THINK);
                        }
                    }
                    _ => return Err(format!("unsupported Nano content type: {}", part["type"])),
                }
            }
        }
        _ => return Err("message content must be text or a list of chunks".into()),
    }
    Ok(())
}

fn turn_content(out: &mut String, turn: &[Value]) -> Result<(), String> {
    let start = out.len();
    let mut after_text = false;
    let mut images = 0;
    for message in turn {
        content(out, message, &mut after_text, &mut images)?;
    }
    // Mistral Common's _maybe_put_image_first moves a single final image
    // ahead of text. Other interleavings keep their original positions.
    if images == 1 && !after_text && out.len() > start + IMAGE.len() {
        out.truncate(out.len() - IMAGE.len());
        out.insert_str(start, IMAGE);
    }
    Ok(())
}

// Neither calls nor results carry IDs on the wire. Both rendering and image
// loading must consume parallel results in call order, not arrival order.
fn for_each_turn<'a>(
    messages: &'a Value,
    mut emit: impl FnMut(&'a [Value]) -> Result<(), String>,
) -> Result<(), String> {
    let messages = messages.as_array().filter(|m| !m.is_empty()).ok_or("messages must be a non-empty array")?;
    let mut turns = messages.chunk_by(|a, b| a["role"] == b["role"]).peekable();
    while let Some(turn) = turns.next() {
        if turn[0]["role"] == "tool" {
            return Err("tool result without a preceding assistant call".into());
        }
        emit(turn)?;
        if turn[0]["role"] != "assistant" {
            continue;
        }
        if turn[turn.len() - 1]["prefix"] == true && turns.peek().is_some() {
            return Err("assistant prefix must be the last message".into());
        }
        let Some(replies) = turns.next_if(|next| next[0]["role"] == "tool") else {
            continue;
        };
        let mut by_id = HashMap::with_capacity(replies.len());
        for reply in replies {
            let id = reply["tool_call_id"]
                .as_str()
                .or_else(|| reply["call_id"].as_str())
                .filter(|s| !s.is_empty())
                .ok_or("tool result requires a tool_call_id")?;
            if by_id.insert(id, reply).is_some() {
                return Err(format!("duplicate tool result: {id}"));
            }
        }
        for m in turn {
            for call in list(m.get("tool_calls"), "tool_calls")? {
                let id = call["id"].as_str().ok_or("tool call requires an id")?;
                let reply = by_id.remove(id).ok_or_else(|| format!("missing result for tool call {id}"))?;
                emit(std::slice::from_ref(reply))?;
            }
        }
        if !by_id.is_empty() {
            return Err("tool result without a matching call".into());
        }
    }
    Ok(())
}

pub(super) fn image_parts(messages: &Value) -> Result<Vec<&Value>, String> {
    let mut images = Vec::new();
    for_each_turn(messages, |turn| {
        if matches!(turn[0]["role"].as_str(), Some("user" | "tool")) {
            for m in turn {
                if let Some(parts) = m["content"].as_array() {
                    images.extend(parts.iter().filter(|part| is_image(part)));
                }
            }
        }
        Ok(())
    })?;
    Ok(images)
}

fn settings(out: &mut String, effort: &str, format: &Value) -> Result<(), String> {
    out.push_str("[MODEL_SETTINGS]{");
    match format["type"].as_str() {
        None if format.is_null() => (),
        Some("text") => (),
        Some("json_object") => {
            out.push_str(r#""json_schema": {"anyOf": [{"type": "object"}, {"type": "array"}]}, "#);
        }
        Some("json_schema") => {
            let schema = &format["json_schema"]["schema"];
            if !schema.is_object() {
                return Err("response_format.json_schema.schema must be an object".into());
            }
            out.push_str("\"json_schema\": ");
            json(out, schema);
            out.push_str(", ");
        }
        _ => return Err("Nano response_format.type must be text, json_object or json_schema".into()),
    }
    let effort = match effort {
        "high" | "max" => effort,
        _ => "low",
    };
    write!(out, r#""reasoning_effort": "{effort}"}}[/MODEL_SETTINGS]"#).unwrap();
    Ok(())
}

/// Render a complete prompt, including BOS. Tokenize with special-token parsing enabled.
pub(crate) fn render(messages: &Value, tools: Option<&Value>, effort: &str) -> Result<String, String> {
    render_with_format(messages, tools, effort, &Value::Null)
}

pub(crate) fn render_with_format(
    messages: &Value,
    tools: Option<&Value>,
    effort: &str,
    response_format: &Value,
) -> Result<String, String> {
    let mut out = String::from("<s>");
    let tools = list(tools, "tools")?;
    let mut first_user = true;
    for_each_turn(messages, |turn| {
        match turn[0]["role"].as_str() {
            Some("system" | "developer") => {
                for m in turn {
                    out.push_str("[SYSTEM_PROMPT]");
                    turn_content(&mut out, std::slice::from_ref(m))?;
                    out.push_str("[/SYSTEM_PROMPT]");
                }
            }
            Some("user") => {
                if first_user {
                    first_user = false;
                    available_tools(&mut out, tools)?;
                    settings(&mut out, effort, response_format)?;
                }
                out.push_str("[INST]");
                turn_content(&mut out, turn)?;
                out.push_str("[/INST]");
            }
            Some("tool") => {
                out.push_str("[TOOL_RESULTS]");
                turn_content(&mut out, turn)?;
                out.push_str("[/TOOL_RESULTS]");
            }
            Some("assistant") => {
                let start = out.len();
                turn_content(&mut out, turn)?;
                for m in turn {
                    for call in list(m.get("tool_calls"), "tool_calls")? {
                        tool_call(&mut out, call)?;
                    }
                }
                if out.len() == start {
                    return Err("assistant message requires content or tool calls".into());
                }
                if turn[turn.len() - 1]["prefix"] == true {
                    out.truncate(out.trim_end_matches(' ').len());
                } else {
                    out.push_str("</s>");
                }
            }
            _ => return Err(format!("unexpected Nano message role: {}", turn[0]["role"])),
        }
        Ok(())
    })?;
    Ok(out)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Channel {
    Content,
    Reasoning,
    Call { args_at: Option<usize> },
}

/// v15 calls have no closing token. The next call or end of generation commits
/// the buffered name and arguments; ordinary text streams as UTF-8 arrives.
pub(crate) struct OutputParser<'a> {
    tok: &'a Tokenizer,
    think: i32,
    end_think: i32,
    call: i32,
    args: i32,
    channel: Channel,
    pending: Vec<u8>,
    whitespace: String,
    has_content: bool,
}

impl<'a> OutputParser<'a> {
    pub(crate) fn new(tok: &'a Tokenizer) -> Self {
        Self {
            tok,
            think: tok.find(THINK),
            end_think: tok.find(END_THINK),
            call: tok.find(CALL),
            args: tok.find(ARGS),
            channel: Channel::Content,
            pending: Vec::new(),
            whitespace: String::new(),
            has_content: false,
        }
    }

    pub(crate) fn push(&mut self, id: i32) -> OutputDelta {
        if id == self.tok.eos {
            return self.flush();
        }
        if id == self.call {
            if !self.has_content {
                self.whitespace.clear();
            }
            let delta = self.flush();
            self.channel = Channel::Call { args_at: None };
            return delta;
        }
        let mut delta = OutputDelta::default();
        if let Channel::Call { args_at } = &mut self.channel {
            if id == self.args && args_at.is_none() {
                *args_at = Some(self.pending.len());
            } else {
                self.tok.decode_into(id, &mut self.pending);
            }
            return delta;
        }
        if id == self.think || id == self.end_think {
            let next = if id == self.think { Channel::Reasoning } else { Channel::Content };
            if self.channel != next {
                delta = self.flush();
                self.channel = next;
            }
            return delta;
        }
        self.tok.decode_into(id, &mut self.pending);
        let mut text = match String::from_utf8(std::mem::take(&mut self.pending)) {
            Ok(text) => text,
            Err(e) => {
                self.pending = e.into_bytes();
                take_utf8(&mut self.pending)
            }
        };
        if self.channel == Channel::Reasoning {
            // Drop only trailing whitespace, not separators between streamed words.
            let end = text.trim_end().len();
            if end == 0 {
                self.whitespace.push_str(&text);
            } else {
                let prefix = self.whitespace.len();
                text.insert_str(0, &self.whitespace);
                self.whitespace.clear();
                self.whitespace.push_str(&text[prefix + end..]);
                text.truncate(prefix + end);
                delta.reasoning = text;
            }
        } else {
            delta.content_token = true;
            if !self.has_content && text.trim().is_empty() {
                self.whitespace.push_str(&text);
            } else {
                self.has_content = true;
                text.insert_str(0, &self.whitespace);
                self.whitespace.clear();
                delta.content = text;
            }
        }
        delta
    }

    pub(crate) fn flush(&mut self) -> OutputDelta {
        let mut delta = OutputDelta::default();
        match self.channel {
            Channel::Content => {
                delta.content = std::mem::take(&mut self.whitespace);
                delta.content.push_str(&String::from_utf8_lossy(&self.pending));
            }
            Channel::Reasoning => {
                delta.reasoning = String::from_utf8_lossy(&self.pending).into_owned();
                self.whitespace.clear();
            }
            Channel::Call { args_at } => {
                // Some generations omit [ARGS] and start the object immediately.
                let split = args_at.or_else(|| self.pending.iter().position(|&b| b == b'{'));
                let (name, args) = self.pending.split_at(split.unwrap_or(self.pending.len()));
                let name = String::from_utf8_lossy(name);
                let args = String::from_utf8_lossy(args);
                let args = args.trim();
                let mut values = serde_json::Deserializer::from_str(args).into_iter::<Value>();
                if !name.trim().is_empty() && matches!(values.next(), Some(Ok(Value::Object(_)))) {
                    delta
                        .calls
                        .push(ToolCall { name: name.trim().into(), arguments: args[..values.byte_offset()].into() });
                } else {
                    // A truncated generation must not turn into an executable call.
                    delta.content.push_str(CALL);
                    delta.content.push_str(&name);
                    if args_at.is_some() {
                        delta.content.push_str(ARGS);
                    }
                    delta.content.push_str(args);
                }
            }
        }
        self.pending.clear();
        self.channel = Channel::Content;
        delta
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn gguf_template_preserves_text_and_has_one_bos() {
        let messages = json!([
            {"role":"system", "content":"sys"}, {"role":"user", "content":" hello"},
            {"role":"assistant", "content":"ok"}, {"role":"user", "content":"next\n"}
        ]);
        assert_eq!(
            render(&messages, None, "medium").unwrap(),
            concat!(
                "<s>[SYSTEM_PROMPT]sys[/SYSTEM_PROMPT]",
                r#"[MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS]"#,
                "[INST] hello[/INST]ok</s>[INST]next\n[/INST]"
            )
        );
    }

    #[test]
    fn v15_tools_precede_settings_and_parallel_results_follow_call_order() {
        let tools = json!([{"type":"function","function":{"name":"f","strict":true,
            "parameters":{"type":"object","required":["é","b"]}}}]);
        let mut messages = json!([
            {"role":"user","content":[{"type":"text","text":"go"}]},
            {"role":"assistant","reasoning_content":"plan","content":null,"tool_calls":[
                {"id":"a","function":{"name":"f","arguments":"{\"é\":1,\"b\":2}"}},
                {"id":"b","function":{"name":"f","arguments":{}}}
            ]},
            {"role":"tool","tool_call_id":"b","content":"second"},
            {"role":"tool","tool_call_id":"a","content":"first"}
        ]);
        assert_eq!(
            render(&messages, Some(&tools), "max").unwrap(),
            concat!(
                r#"<s>[AVAILABLE_TOOLS][{"type": "function", "function": {"name": "f", "description": "", "parameters": {"type": "object", "required": ["é", "b"]}}}][/AVAILABLE_TOOLS]"#,
                r#"[MODEL_SETTINGS]{"reasoning_effort": "max"}[/MODEL_SETTINGS][INST]go[/INST]"#,
                r#"[THINK]plan[/THINK][TOOL_CALLS]f[ARGS]{"é": 1, "b": 2}[TOOL_CALLS]f[ARGS]{}</s>"#,
                "[TOOL_RESULTS]first[/TOOL_RESULTS][TOOL_RESULTS]second[/TOOL_RESULTS]"
            )
        );
        messages[3]["tool_call_id"] = json!("b");
        assert!(render(&messages, Some(&tools), "max").is_err());
    }

    #[test]
    fn v15_places_a_single_final_image_first_and_preserves_schema_order() {
        let messages = json!([
            {"role":"user","content":"read"},
            {"role":"user","content":[{"type":"text","text":"this"},{"type":"image_url","image_url":{"url":"a"}}]},
            {"role":"assistant","content":"x", "prefix":true}
        ]);
        let format = json!({"type":"json_schema","json_schema":{"name":"n","schema":{
            "properties":{"z":{"type":"number"},"a":{"type":"string"}}}}});
        assert_eq!(
            render_with_format(&messages, None, "high", &format).unwrap(),
            concat!(
                r#"<s>[MODEL_SETTINGS]{"json_schema": {"properties": {"z": {"type": "number"}, "a": {"type": "string"}}}, "#,
                r#""reasoning_effort": "high"}[/MODEL_SETTINGS][INST][IMG]read"#,
                "\n\nthis[/INST]x"
            )
        );
    }

    #[test]
    fn parallel_tool_images_follow_rendered_markers() {
        let messages = json!([
            {"role":"assistant","tool_calls":[
                {"id":"a","function":{"name":"f"}}, {"id":"b","function":{"name":"g"}}
            ]},
            {"role":"tool","tool_call_id":"b","content":[{"type":"image_url","image_url":"b"}]},
            {"role":"tool","tool_call_id":"a","content":[
                {"type":"image_url","image_url":"a"},{"type":"text","text":"X"},{"type":"image_url","image_url":"aa"}
            ]}
        ]);
        let parts = image_parts(&messages).unwrap();
        assert!(parts.iter().map(|p| p["image_url"].as_str().unwrap()).eq(["a", "aa", "b"]));
        assert!(
            render(&messages, None, "high")
                .unwrap()
                .ends_with("[TOOL_RESULTS][IMG]X[IMG][/TOOL_RESULTS][TOOL_RESULTS][IMG][/TOOL_RESULTS]")
        );
    }

    #[test]
    fn streaming_separates_split_utf8_thoughts_and_parallel_calls() {
        let tok = Tokenizer::tekken_vocab();
        let mut parser = OutputParser::new(&tok);
        let mut reasoning = String::new();
        let mut content = String::new();
        let mut calls = Vec::new();
        let text = r#"[THINK]à voir  [/THINK]答[TOOL_CALLS]f[ARGS]{"name":"}"}[TOOL_CALLS]g{}"#;
        for id in tok.encode(text, true) {
            let d = parser.push(id);
            reasoning.push_str(&d.reasoning);
            content.push_str(&d.content);
            calls.extend(d.calls);
        }
        assert_eq!(reasoning, "à voir");
        assert_eq!(content, "答");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "f");
        assert_eq!(calls[0].arguments, r#"{"name":"}"}"#);
        let last = parser.flush();
        assert_eq!(last.calls[0].name, "g");
        assert_eq!(last.calls[0].arguments, "{}");
        assert!(parser.flush().is_empty());
    }

    #[test]
    fn truncated_call_does_not_invoke_a_tool() {
        let tok = Tokenizer::tekken_vocab();
        let mut parser = OutputParser::new(&tok);
        let text = "[TOOL_CALLS]f[ARGS]{";
        for id in tok.encode(text, true) {
            assert!(parser.push(id).is_empty());
        }
        let end = parser.flush();
        assert!(end.calls.is_empty());
        assert_eq!(end.content, text);
    }
}
