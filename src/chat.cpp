#include "chat.h"

#include "tokenizer.h"

#include <charconv>
#include <cmath>
#include <map>
#include <stdexcept>

using ojson = nlohmann::ordered_json;

namespace {

[[noreturn]] void reject(const std::string & msg) { throw std::invalid_argument(msg); }

// Jinja truthiness for JSON values ("is defined and x" in the template)
bool truthy(const ojson & j) {
    if (j.is_null()) return false;
    if (j.is_boolean()) return j.get<bool>();
    if (j.is_number()) return j.get<double>() != 0.0;
    if (j.is_string()) return !j.get_ref<const std::string &>().empty();   // json::empty() is false for any string
    if (j.is_array() || j.is_object()) return !j.empty();
    return true;
}

const ojson & field(const ojson & obj, const char * key) {
    static const ojson null_value;
    if (!obj.is_object()) return null_value;
    const auto it = obj.find(key);
    return it == obj.end() ? null_value : *it;
}

std::string str_or(const ojson & j, const std::string & def = "") { return j.is_string() ? j.get<std::string>() : def; }

}  // namespace

double parse_effort(const ojson & e) {
    static const std::map<std::string, double> names = {{"none", 0.0}, {"minimal", 0.1}, {"low", 0.2}, {"medium", 0.7},
                                                        {"high", 0.9}, {"xhigh", 0.99}, {"max", 0.99}};
    double v = 0.9;
    if (e.is_string()) {
        std::string k = e.get<std::string>();
        const auto b = k.find_first_not_of(" \t\n"), en = k.find_last_not_of(" \t\n");
        k = b == std::string::npos ? "" : k.substr(b, en - b + 1);
        const auto it = names.find(k);
        if (it == names.end()) reject("Unknown reasoning_effort: " + e.get<std::string>());
        v = it->second;
    } else if (e.is_number()) {
        v = e.get<double>();
    } else if (!e.is_null()) {
        reject("reasoning_effort must be a string or a number");
    }
    if (!(v >= 0.0 && v <= 0.99)) reject("reasoning_effort must be in [0.0, 0.99]");
    return v;
}

std::string effort_text(double e) {
    if (e == 0.0) return "0";
    char b[32];
    const auto r = std::to_chars(b, b + sizeof b, e);   // shortest round-trip, like Python's float repr
    return std::string(b, r.ptr);
}

std::string render_chat(const ojson & messages, const ojson & tools, double effort) {
    static const std::map<std::string, std::string> role_token = {
        {"user", "<|message_user|>"}, {"assistant", "<|message_model|>"}, {"system", "<|message_system|>"}, {"tool", "<|message_tool|>"}};
    if (!messages.is_array()) reject("messages must be an array");
    const std::string effort_msg = "<|message_system|><|content_text|>Thinking effort level: " + effort_text(effort) + "<|end_message|>";
    std::string out;

    if (truthy(tools)) {
        if (!tools.is_array()) reject("tools must be an array");
        nlohmann::json specs = nlohmann::json::array();   // sorted keys, as tojson(sort_keys=true)
        for (const auto & tool : tools) {
            const ojson & fn = field(tool, "function").is_null() ? tool : field(tool, "function");
            const ojson & desc = field(fn, "description"), & params = field(fn, "parameters"), & type = field(tool, "type");
            specs.push_back({{"description", truthy(desc) ? nlohmann::json::parse(desc.dump()) : nlohmann::json("")},
                             {"name", nlohmann::json::parse(field(fn, "name").dump())},
                             {"parameters", truthy(params) ? nlohmann::json::parse(params.dump()) : nlohmann::json::object()},
                             {"type", truthy(type) ? nlohmann::json::parse(type.dump()) : nlohmann::json("function")}});
        }
        out += "<|message_system|>tool_declare<|content_xml|>" + specs.dump() + "<|end_message|>";
    }

    bool effort_emitted = false;
    for (const auto & m : messages) {
        const std::string role = str_or(field(m, "role"));
        const auto rt = role_token.find(role);
        if (rt == role_token.end()) reject("Unknown message role: " + role);
        if (!effort_emitted && role != "system") {
            out += effort_msg;
            effort_emitted = true;
        }
        std::string rtok = rt->second;
        if (role == "tool") {
            if (truthy(field(m, "name"))) {
                rtok += str_or(field(m, "name"));
            } else if (truthy(field(m, "tool_call_id"))) {
                for (const auto & prev : messages) {
                    if (str_or(field(prev, "role")) != "assistant" || !truthy(field(prev, "tool_calls"))) continue;
                    for (const auto & tc : field(prev, "tool_calls"))
                        if (field(tc, "id") == field(m, "tool_call_id") && field(field(tc, "function"), "name").is_string())
                            rtok += field(field(tc, "function"), "name").get<std::string>();
                }
            }
        } else if (role == "assistant" && truthy(field(m, "name"))) {
            rtok += str_or(field(m, "name"));
        }

        const ojson & content = field(m, "content"), & reasoning = field(m, "reasoning_content"), & calls = field(m, "tool_calls");
        const bool assistant = role == "assistant";
        if (assistant && truthy(reasoning)) out += rtok + "<|content_thinking|>" + str_or(reasoning) + "<|end_message|>";
        if (content.is_string() && (truthy(content) || !(assistant && (truthy(calls) || truthy(reasoning))))) {
            out += rtok + "<|content_text|>" + content.get<std::string>() + "<|end_message|>";
        } else if (truthy(content)) {
            if (!content.is_array()) reject("message content must be a string or an array of parts");
            for (const auto & part : content) {
                const ojson & type = field(part, "type");
                const std::string t = str_or(type);
                if (part.is_string()) {
                    out += rtok + "<|content_text|>" + part.get<std::string>() + "<|end_message|>";
                } else if (type.is_null() || t == "text" || t == "input_text") {
                    out += rtok + "<|content_text|>" + str_or(field(part, "text")) + "<|end_message|>";
                } else if (t == "image" || t == "input_image" || t == "image_url") {
                    if (role != "user" && role != "tool") reject("Image content is only supported for user and tool messages");
                    reject("image input is not supported by this engine (no vision encoder)");
                } else if (t == "audio" || t == "input_audio" || t == "audio_url") {
                    reject("Inkling 2 does not accept audio input");
                } else {
                    reject("Unsupported content part type: " + t);
                }
            }
        }
        if (assistant && truthy(calls)) {
            for (const auto & tc : calls) {
                const ojson & fn = field(tc, "function");
                if (!field(fn, "name").is_string()) reject("tool call function name must be a string");
                const std::string name = field(fn, "name").get<std::string>();
                if (truthy(field(m, "name")) && str_or(field(m, "name")) != name)
                    reject("assistant name " + str_or(field(m, "name")) + " does not match its tool call " + name);
                ojson args = truthy(field(fn, "arguments")) ? field(fn, "arguments") : ojson::object();
                if (args.is_string()) {   // OpenAI clients send arguments as JSON text: canonicalize to an object here
                    try {
                        args = ojson::parse(args.get<std::string>());
                    } catch (const std::exception &) {
                        reject("tool call arguments are not valid JSON");
                    }
                    if (!truthy(args)) args = ojson::object();
                }
                if (!args.is_object()) reject("tool call arguments must be an object");
                std::map<std::string, const ojson *> sorted;   // dictsort(case_sensitive=true): codepoint order
                for (auto it = args.begin(); it != args.end(); ++it) sorted[it.key()] = &it.value();
                out += "<|message_model|>" + name + "<|content_invoke_tool_json|>{\"name\":" + ojson(name).dump() + ",\"args\":{";
                bool first = true;
                for (const auto & [k, v] : sorted) {
                    if (!first) out += ",";
                    first = false;
                    out += ojson(k).dump() + ":" + v->dump();
                }
                out += "}}<|end_message|>";
            }
        }
        if (assistant) out += "<|content_model_end_sampling|>";
    }
    if (!effort_emitted) out += effort_msg;
    return out;
}

std::string take_utf8(std::string & pending) {
    size_t cut = pending.size();
    for (size_t back = 1; back <= 4 && back <= pending.size(); ++back) {
        const unsigned char c = (unsigned char) pending[pending.size() - back];
        if ((c & 0xC0) == 0x80) continue;   // continuation byte
        const size_t need = c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : c >= 0xC0 ? 2 : 1;
        if (need > back) cut = pending.size() - back;
        break;
    }
    std::string out = pending.substr(0, cut);
    pending.erase(0, cut);
    return out;
}

output_parser::output_parser(const tokenizer & t) : tok(t) {
    t_message = tok.find("<|message_model|>");
    t_end = tok.find("<|end_message|>");
    t_thinking = tok.find("<|content_thinking|>");
    t_text = tok.find("<|content_text|>");
    t_tool = tok.find("<|content_invoke_tool_json|>");
}

// appends bytes to the current text channel, holding back an incomplete trailing UTF-8 character
void output_parser::emit(delta & d, const std::string & bytes) {
    pending += bytes;
    (k == kind::reasoning ? d.reasoning : d.content) += take_utf8(pending);
}

output_parser::delta output_parser::push(int32_t id) {
    delta d;
    auto finish_message = [&] {
        if (st == state::body && k == kind::tool) {
            tool_call c{header, ""};
            try {
                const ojson j = ojson::parse(body);
                if (j.contains("name") && j["name"].is_string()) c.name = j["name"].get<std::string>();
                c.arguments = j.contains("args") ? j["args"].dump() : "{}";
                d.calls.push_back(std::move(c));
            } catch (const std::exception &) {   // malformed call: surface it as text rather than dropping it
                k = kind::content;
                emit(d, body);
            }
        }
        (k == kind::reasoning ? d.reasoning : d.content) += pending;
        pending.clear();
        body.clear();
        st = state::outside;
    };
    if (id == t_message) {
        finish_message();
        st = state::header;
        header.clear();
    } else if (id == t_end) {
        finish_message();
    } else if (st == state::header && tok.is_special(id) && tok.decode(id).rfind("<|content_", 0) == 0) {
        k = id == t_thinking ? kind::reasoning : id == t_tool ? kind::tool : kind::content;
        st = state::body;
    } else if (st == state::header) {
        header += tok.decode(id);
    } else if (st == state::body && k == kind::tool) {
        body += tok.decode(id);
    } else {   // body text (or stray text outside a message: treat as content)
        if (st == state::outside) k = kind::content;
        d.content_token = (k == kind::content);
        emit(d, tok.decode(id));
    }
    return d;
}

output_parser::delta output_parser::flush() {
    delta d;
    (k == kind::reasoning ? d.reasoning : d.content) += pending;
    pending.clear();
    return d;
}
