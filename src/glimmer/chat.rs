//! Muse Glimmer 1.5 GGUF chat template and streaming recipient protocol.
use std::collections::BTreeSet;
use std::fmt::Write;
use std::mem::MaybeUninit;

use serde_json::{Map, Value};

use crate::chat::{OutputDelta, ToolCall, take_utf8};
use crate::tokenizer::Tokenizer;

pub(crate) fn effort(name: &str) -> Result<f64, String> {
    match name {
        "low" => Ok(8.0),
        "medium" => Ok(32.0),
        "high" => Ok(256.0),
        "xhigh" => Ok(512.0),
        _ => Err("Glimmer reasoning_effort must be low, medium, high or xhigh".into()),
    }
}

fn today() -> Result<String, String> {
    let now = crate::util::unix_now_s() as libc::time_t;
    let mut tm = MaybeUninit::uninit();
    // SAFETY: localtime_r writes the caller-owned tm on success and retains no pointers.
    let tm = unsafe {
        if libc::localtime_r(&now, tm.as_mut_ptr()).is_null() {
            return Err("could not determine the current date".into());
        }
        tm.assume_init()
    };
    Ok(format!(
        "{:04}-{:02}-{:02}",
        tm.tm_year + 1900,
        tm.tm_mon + 1,
        tm.tm_mday
    ))
}

// A literal control or media placeholder must not change the message structure.
fn escape(out: &mut String, mut text: &str) {
    while let Some((before, after)) = text.split_once('<') {
        out.push_str(before);
        out.push('<');
        if after.starts_with('|') || after.starts_with("image>") || after.starts_with("video>") {
            out.push(' ');
        }
        text = after;
    }
    out.push_str(text);
}

fn header(text: &str) -> String {
    let mut out = String::new();
    escape(&mut out, text);
    out.replace(['\n', '\r'], " ")
}

fn attr(text: &str) -> String {
    header(text)
        .replace('&', "&amp;")
        .replace('"', "&quot;")
        .replace('\'', "&#39;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

fn content(out: &mut String, value: &Value) -> Result<(), String> {
    match value {
        Value::Null => (),
        Value::String(s) => escape(out, s),
        Value::Array(parts) => {
            for part in parts {
                match part["type"].as_str() {
                    Some("image" | "input_image" | "image_url") => out.push_str("<|patch|>"),
                    Some("text" | "input_text" | "output_text") => {
                        escape(out, part["text"].as_str().ok_or("text part must contain a string")?);
                    }
                    _ => return Err("Glimmer supports text and image message parts".into()),
                }
            }
        }
        _ => return Err("message content must be a string or an array of parts".into()),
    }
    Ok(())
}

fn quoted(out: &mut String, s: &str) {
    escape(out, &serde_json::to_string(s).expect("serializing a JSON string"));
}

// Transformers' tojson filter preserves insertion order and uses Python's
// default separators, including spaces after commas and colons.
fn json(out: &mut String, v: &Value) {
    match v {
        Value::String(s) => quoted(out, s),
        Value::Object(obj) => {
            out.push('{');
            for (i, (k, value)) in obj.iter().enumerate() {
                if i != 0 {
                    out.push_str(", ");
                }
                quoted(out, k);
                out.push_str(": ");
                json(out, value);
            }
            out.push('}');
        }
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
        _ => write!(out, "{v}").unwrap(),
    }
}

const TOOL_INTRO: &str = r#"In this environment you have access to a set of tools you can use to answer the user's question.

You can invoke a function by writing a "<atem:function_calls>" block like the following:
<atem:function_calls>
<atem:invoke name="$FUNCTION_NAME">
<atem:parameter name="$PARAMETER_NAME">$PARAMETER_VALUE</atem:parameter>
...
</atem:invoke>
</atem:function_calls>

String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.
Here are the functions available in JSONSchema format:
// Tool metadata"#;

const TOOL_EXAMPLES: &str = r#"Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:
(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)

to=example_tool_name_1.example_function_name_1

<atem:function_calls>
<atem:invoke name="example_tool_name_1.example_function_name_1">
<atem:parameter name="example_parameter_1">value_1</atem:parameter>
</atem:invoke>
</atem:function_calls>

to=example_tool_name_2.example_function_name_2

<atem:function_calls>
<atem:invoke name="example_tool_name_2.example_function_name_2">
<atem:parameter name="example_parameter_2">This is the value for the second parameter
that can span
"multiple" lines
</atem:parameter>
<atem:parameter name="example_parameter_3">value_3</atem:parameter>
</atem:invoke>
</atem:function_calls>

Tool Use Constraints:
You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message."#;

fn function(tool: &Value) -> &Value {
    tool.get("function").unwrap_or(tool)
}

fn name(tool: &Value) -> Result<&str, String> {
    tool["name"]
        .as_str()
        .filter(|s| !s.is_empty())
        .ok_or_else(|| "tool requires a nonempty name".into())
}

fn schema_line(out: &mut String, name: &str, f: &Value, deferred: bool, names_only: bool) {
    let desc = f["description"].as_str().unwrap_or_default();
    out.push_str("\n{\"name\": ");
    quoted(out, name);
    out.push_str(", \"description\": ");
    if deferred {
        let note = "[deferred: use tool_search to load full schema]";
        if names_only {
            quoted(out, note);
        } else {
            quoted(out, &format!("{desc} {note}"));
        }
        out.push_str(", \"defer_loading\": true}");
    } else {
        quoted(out, desc);
        out.push_str(", \"parameters\": ");
        let params = &f["parameters"];
        if params.is_null() || params.as_object().is_some_and(Map::is_empty) {
            out.push_str(r#"{"type": "object", "properties": {}, "additionalProperties": false}"#);
        } else {
            json(out, params);
            if params.is_object() && params.get("additionalProperties").is_none() {
                out.pop();
                out.push_str(", \"additionalProperties\": false}");
            }
        }
        out.push('}');
    }
}

fn tool_defs(out: &mut String, tools: &[Value], names_only: bool) -> Result<BTreeSet<String>, String> {
    let mut recipients = BTreeSet::new();
    if tools.is_empty() {
        return Ok(recipients);
    }
    let mut schemas = String::new();
    let mut loose = false;
    out.push_str("\n\n");
    out.push_str(TOOL_INTRO);
    for tool in tools {
        if tool["type"] != "namespace" {
            let f = function(tool);
            let n = name(f)?;
            if !loose {
                loose = true;
                recipients.insert(format!("[func_name] (e.g., {n})"));
                out.push_str("\n{\"name\": \"\", \"description\": \"\"}");
            }
            schema_line(&mut schemas, n, f, f["defer_loading"] == true, names_only);
            continue;
        }
        let ns = name(tool)?;
        recipients.insert(format!("{ns}.*"));
        let deferred = tool["defer_loading"] == true;
        let desc = tool["description"].as_str().unwrap_or_default();
        out.push_str("\n{\"name\": ");
        quoted(out, ns);
        out.push_str(", \"description\": ");
        if deferred {
            let note = "[deferred: use tool_search to discover functions]";
            if names_only {
                quoted(out, "[deferred: use tool_search to load descriptions and schemas]");
            } else if desc.is_empty() {
                quoted(out, note);
            } else {
                quoted(out, &format!("{desc} {note}"));
            }
            out.push_str(", \"has_deferred_functions\": true}");
        } else {
            quoted(out, desc);
            out.push('}');
        }
        let members = tool["tools"].as_array().map(Vec::as_slice).unwrap_or_default();
        let inherits = members.iter().any(|m| function(m)["defer_loading"] != false);
        for f in members.iter().map(function) {
            let eager = inherits && f["defer_loading"] == false;
            if !deferred || eager || names_only {
                let qualified = format!("{ns}.{}", name(f)?);
                let defer = if deferred { !eager } else { f["defer_loading"] == true };
                schema_line(&mut schemas, &qualified, f, defer, names_only);
            }
        }
    }
    out.push_str("\n// Function schemas");
    out.push_str(&schemas);
    out.push_str("\n\n");
    out.push_str(TOOL_EXAMPLES);
    Ok(recipients)
}

fn valid_recipients(out: &mut String, recipients: &BTreeSet<String>) {
    out.push_str("\n\nUse the appropriate recipient for each message:\n\n\
        - \"self\": private reasoning and tool planning.\n\
        - \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n");
    if !recipients.is_empty() {
        out.push_str("- \"tool\" or \"[tool name]\": the name of the tool to call.\n");
    }
    out.push_str("- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n\
        # Valid recipients: \"self\", \"commentary\"");
    for recipient in recipients {
        write!(out, ", \"{}\"", header(recipient)).unwrap();
    }
    out.push_str(", \"user\".<|eot|>");
}

fn invoke(out: &mut String, call: &Value, end: &str) -> Result<(), String> {
    let f = &call["function"];
    let n = name(f)?;
    let parsed;
    let args = match &f["arguments"] {
        Value::String(s) => {
            parsed = serde_json::from_str::<Value>(s).map_err(|e| format!("invalid arguments for {n}: {e}"))?;
            &parsed
        }
        value => value,
    };
    let args = args.as_object().ok_or("tool arguments must be a JSON object")?;
    writeln!(
        out,
        "<|start|>assistant to={}<|message|><atem:function_calls>\n<atem:invoke name=\"{}\">",
        header(n),
        attr(n)
    )
    .unwrap();
    for (k, v) in args {
        write!(out, "<atem:parameter name=\"{}\">", attr(k)).unwrap();
        if let Some(s) = v.as_str() {
            escape(out, s);
        } else {
            json(out, v);
        }
        out.push_str("</atem:parameter>\n");
    }
    out.push_str("</atem:invoke>\n</atem:function_calls>");
    out.push_str(end);
    Ok(())
}

fn tool_name<'a>(message: &'a Value, messages: &'a [Value]) -> Result<&'a str, String> {
    if let Some(n) = message["name"].as_str().filter(|s| !s.is_empty()) {
        return Ok(n);
    }
    let id = message["tool_call_id"]
        .as_str()
        .filter(|s| !s.is_empty())
        .ok_or("tool message has no name or tool_call_id")?;
    for m in messages.iter().rev() {
        if let Some(calls) = m["tool_calls"].as_array()
            && let Some(call) = calls.iter().rev().find(|c| c["id"] == id)
        {
            return name(&call["function"]);
        }
    }
    Ok(id)
}

fn assistant(out: &mut String, message: &Value, next_assistant: bool) -> Result<(), String> {
    let reasoning = ["reasoning_content", "reasoning"]
        .into_iter()
        .filter_map(|k| message[k].as_str())
        .find(|s| !s.is_empty());
    if let Some(s) = reasoning {
        out.push_str("<|start|>assistant to=self<|message|>");
        escape(out, s);
        out.push_str("<|eom|>");
    }
    let calls = match &message["tool_calls"] {
        Value::Null => &[][..],
        Value::Array(calls) => calls.as_slice(),
        _ => return Err("tool_calls must be an array".into()),
    };
    let recipient = if calls.is_empty() {
        message["recipient"]
            .as_str()
            .filter(|s| !s.is_empty())
            .unwrap_or("user")
    } else {
        "commentary"
    };
    let begin = out.len();
    write!(out, "<|start|>assistant to={}<|message|>", header(recipient)).unwrap();
    let body = out.len();
    content(out, &message["content"])?;
    if out.len() == body && (reasoning.is_some() || !calls.is_empty()) {
        out.truncate(begin);
    } else {
        let end_turn = match recipient {
            "user" => true,
            "self" | "commentary" => false,
            _ => message["end_turn"] == true,
        };
        out.push_str(if end_turn { "<|eot|>" } else { "<|eom|>" });
    }
    for (i, call) in calls.iter().enumerate() {
        let end = if next_assistant || i + 1 < calls.len() {
            "<|eom|>"
        } else {
            "<|eot|>"
        };
        invoke(out, call, end)?;
    }
    Ok(())
}

pub(super) fn render(messages: &Value, tools: &Value, effort: f64) -> Result<String, String> {
    render_with_options(messages, tools, effort, &Value::Null, &Value::Null)
}

pub(crate) fn render_with_options(
    messages: &Value,
    tools: &Value,
    effort: f64,
    format: &Value,
    kwargs: &Value,
) -> Result<String, String> {
    let messages = messages.as_array().ok_or("messages must be an array")?;
    let tools = match tools {
        Value::Null => &[][..],
        Value::Array(items) => items.as_slice(),
        _ => return Err("tools must be an array".into()),
    };
    let mut out = String::from(
        "<|begin_of_text|><|start|>system<|message|>You are an open source large language model trained by Meta Superintelligence Labs\n\nKnowledge cutoff: ",
    );
    escape(&mut out, kwargs["cutoff_date"].as_str().unwrap_or("2026-02-28"));
    out.push('.');
    match kwargs.get("current_date") {
        None => write!(out, "\n\nCurrent date: {}.", today()?).unwrap(),
        Some(Value::String(date)) if !date.is_empty() => {
            out.push_str("\n\nCurrent date: ");
            escape(&mut out, date);
            out.push('.');
        }
        _ => (),
    }
    let mut rest = messages.as_slice();
    let mut explicit_strength = false;
    if let Some((first, tail)) = rest.split_first()
        && matches!(first["role"].as_str(), Some("system" | "developer"))
    {
        rest = tail;
        let mut instructions = String::new();
        content(&mut instructions, &first["content"])?;
        if !instructions.is_empty() {
            let instructions = instructions
                .replace("Reasoning effort", "Reasoning strength")
                .replace("Reasoning Effort", "Reasoning Strength")
                .replace("reasoning effort", "reasoning strength")
                .replace("REASONING EFFORT", "REASONING STRENGTH");
            explicit_strength = instructions.to_ascii_lowercase().contains("reasoning strength:");
            out.push_str("\n\n");
            out.push_str(&instructions);
        }
    }
    let recipients = tool_defs(&mut out, tools, kwargs["deferred_render_mode"] == "tool_name_only")?;
    if format["type"] == "json_schema" && format["json_schema"]["schema"].is_object() {
        out.push_str("\n\nIn your final response to the user's latest message the output must adhere to the following json schema: ");
        json(&mut out, &format["json_schema"]["schema"]);
    }
    if !explicit_strength {
        write!(out, "\n\nReasoning strength: {effort}.").unwrap();
    }
    valid_recipients(&mut out, &recipients);
    for (i, message) in rest.iter().enumerate() {
        let role = message["role"].as_str().ok_or("message missing role")?;
        match role {
            "user" | "system" | "developer" => {
                write!(out, "<|start|>{role}<|message|>").unwrap();
                if role == "user"
                    && message["render_timestamp"] == true
                    && let Some(ts) = message["timestamp"].as_str().filter(|s| !s.is_empty())
                {
                    write!(out, "[{}] ", header(ts)).unwrap();
                }
                content(&mut out, &message["content"])?;
                out.push_str("<|eot|>");
            }
            "tool" => {
                let n = tool_name(message, messages)?;
                writeln!(
                    out,
                    "<|start|>tool {}<|message|><tool_output name=\"{}\">",
                    header(n),
                    attr(n)
                )
                .unwrap();
                content(&mut out, &message["content"])?;
                out.push_str("\n</tool_output><|eot|>");
            }
            "assistant" => assistant(&mut out, message, rest.get(i + 1).is_some_and(|m| m["role"] == role))?,
            _ => return Err(format!("unsupported message role: {role}")),
        }
    }
    out.push_str("<|start|>assistant");
    Ok(out)
}

fn unescape(s: &str) -> String {
    s.replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&amp;", "&")
}

fn parameters<'a>(tools: &'a Value, name: &str) -> &'a Value {
    if let Some(tools) = tools.as_array() {
        for tool in tools {
            if tool["type"] == "namespace" {
                if let Some(ns) = tool["name"].as_str()
                    && let Some(member) = name.strip_prefix(ns).and_then(|n| n.strip_prefix('.'))
                {
                    return parameters(&tool["tools"], member);
                }
            } else if function(tool)["name"] == name {
                return &function(tool)["parameters"]["properties"];
            }
        }
    }
    &Value::Null
}

// ATEM is not XML: parameter bodies are literal unescaped text, including
// whitespace and angle brackets. Only completed invocations are executable.
fn tool_calls(mut text: &str, tools: &Value, calls: &mut Vec<ToolCall>) {
    while let Some((_, rest)) = text.split_once("<atem:invoke name=\"") {
        let Some((n, rest)) = rest.split_once("\">") else { break };
        let Some((mut body, tail)) = rest.split_once("</atem:invoke>") else {
            break;
        };
        text = tail;
        if n.is_empty() || n.contains('"') {
            continue;
        }
        let name = unescape(n);
        let schema = parameters(tools, &name);
        let mut args = Map::new();
        while let Some(rest) = body.trim_start().strip_prefix("<atem:parameter name=\"") {
            let Some((key, rest)) = rest.split_once("\">") else {
                break;
            };
            let Some((s, tail)) = rest.split_once("</atem:parameter>") else {
                break;
            };
            let key = unescape(key);
            let value = if schema[&key]["type"] == "string" {
                Value::String(s.to_owned())
            } else {
                serde_json::from_str(s).unwrap_or_else(|_| Value::String(s.to_owned()))
            };
            args.insert(key, value);
            body = tail;
        }
        if body.trim().is_empty() {
            calls.push(ToolCall {
                name,
                arguments: Value::Object(args).to_string(),
            });
        }
    }
}

#[derive(Clone, Copy)]
enum Channel {
    Header,
    Reasoning,
    Content,
    Tool,
}

pub(crate) struct OutputParser<'a> {
    tok: &'a Tokenizer,
    tools: &'a Value,
    message: i32,
    channel: Channel,
    pending: Vec<u8>,
}

impl<'a> OutputParser<'a> {
    pub(crate) fn new(tok: &'a Tokenizer, tools: &'a Value) -> Self {
        Self {
            tok,
            tools,
            message: tok.find("<|message|>"),
            channel: Channel::Header,
            pending: Vec::new(),
        }
    }

    pub(crate) fn push(&mut self, id: i32) -> OutputDelta {
        if id == self.message && matches!(self.channel, Channel::Header) {
            let header = String::from_utf8_lossy(&self.pending);
            self.channel = match header.split_once("to=").map(|(_, dest)| dest.trim()) {
                Some("self") => Channel::Reasoning,
                Some("user" | "commentary") | None => Channel::Content,
                _ => Channel::Tool,
            };
            self.pending.clear();
            return OutputDelta::default();
        }
        if self.tok.is_special(id) {
            return self.flush();
        }
        self.tok.decode_into(id, &mut self.pending);
        match self.channel {
            Channel::Content => OutputDelta {
                content: take_utf8(&mut self.pending),
                content_token: true,
                ..Default::default()
            },
            Channel::Reasoning => OutputDelta {
                reasoning: take_utf8(&mut self.pending),
                ..Default::default()
            },
            _ => OutputDelta::default(),
        }
    }

    pub(crate) fn flush(&mut self) -> OutputDelta {
        let mut delta = OutputDelta::default();
        let text = String::from_utf8_lossy(&self.pending);
        match self.channel {
            Channel::Tool => tool_calls(&text, self.tools, &mut delta.calls),
            Channel::Content => delta.content = text.into_owned(),
            Channel::Reasoning => delta.reasoning = text.into_owned(),
            Channel::Header => (),
        }
        self.pending.clear();
        self.channel = Channel::Header;
        delta
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn history_escapes_control_text_and_matches_tool_results() {
        let messages = json!([
            {"role":"developer", "content":"Reasoning effort: 8."},
            {"role":"user", "content":[{"type":"image_url"}, {"type":"text", "text":"<|patch|><image>"}]},
            {"role":"assistant", "reasoning_content":"plan", "content":"checking", "tool_calls":[
                {"id":"a", "function":{"name":"f&g", "arguments":"{\"q\":[true,null]}"}}
            ]},
            {"role":"tool", "tool_call_id":"a", "content":"<|eot|>"}
        ]);
        let prompt = render(&messages, &Value::Null, 512.0).unwrap();
        assert!(prompt.contains("Reasoning strength: 8."));
        assert!(!prompt.contains("Reasoning strength: 512."));
        assert!(prompt.contains("<|patch|>< |patch|>< image><|eot|><|start|>assistant to=self<|message|>plan<|eom|><|start|>assistant to=commentary<|message|>checking<|eom|>"));
        assert!(
            prompt.contains("<atem:invoke name=\"f&amp;g\">\n<atem:parameter name=\"q\">[true, null]</atem:parameter>")
        );
        assert!(prompt.ends_with("<|start|>tool f&g<|message|><tool_output name=\"f&amp;g\">\n< |eot|>\n</tool_output><|eot|><|start|>assistant"));
    }

    #[test]
    fn deferred_namespace_exposes_only_eager_schemas_and_sorted_recipients() {
        let tools = json!([
            {"type":"namespace", "name":"ops", "defer_loading":true, "tools":[
                {"name":"later"},
                {"name":"now", "defer_loading":false, "parameters":{"type":"object"}}
            ]},
            {"type":"function", "function":{"name":"find"}}
        ]);
        let prompt =
            render_with_options(&json!([]), &tools, 32.0, &Value::Null, &json!({"current_date":null})).unwrap();
        assert!(!prompt.contains("ops.later"));
        assert!(prompt.contains(
            r#"{"name": "ops.now", "description": "", "parameters": {"type": "object", "additionalProperties": false}}"#
        ));
        assert!(prompt.ends_with(r#""[func_name] (e.g., find)", "ops.*", "user".<|eot|><|start|>assistant"#));
    }

    #[test]
    fn parser_separates_recipients_preserves_strings_and_drops_truncated_calls() {
        let tok = Tokenizer::glimmer_vocab();
        let tools = json!([{"function":{"name":"lookup", "parameters":{"properties":{"id":{"type":"string"}}}}}]);
        let mut p = OutputParser::new(&tok, &tools);
        let text = concat!(
            " to=self<|message|>é<|eom|><|start|>assistant to=commentary<|message|>日<|eom|>",
            "<|start|>assistant to=lookup<|message|><atem:function_calls>\n<atem:invoke name=\"lookup\">\n",
            "<atem:parameter name=\"id\">123</atem:parameter>\n<atem:parameter name=\"q\"> a<b\n</atem:parameter>\n",
            "</atem:invoke>\n</atem:function_calls><|eom|><|start|>assistant to=user<|message|>done<|eom|>",
            "<|start|>assistant to=lookup<|message|><atem:invoke name=\"lookup\">"
        );
        let mut result = OutputDelta::default();
        for id in tok.encode(text, true) {
            let d = p.push(id);
            result.content.push_str(&d.content);
            result.reasoning.push_str(&d.reasoning);
            result.calls.extend(d.calls);
        }
        assert!(p.flush().is_empty());
        assert_eq!(result.reasoning, "é");
        assert_eq!(result.content, "日done");
        assert_eq!(result.calls.len(), 1);
        assert_eq!(result.calls[0].name, "lookup");
        assert_eq!(result.calls[0].arguments, r#"{"id":"123","q":" a<b\n"}"#);
    }
}
