// Inkling 2 chat format: prompt rendering (C++ port of the GGUF chat template) and parsing of generated tokens
// into reasoning / text / tool-call channels.
#pragma once
#include <nlohmann/json.hpp>

#include <cstdint>
#include <string>
#include <vector>

class tokenizer;

// Thinking effort as the template accepts it: null (0.9), a number in [0, 0.99] or one of
// none/minimal/low/medium/high/xhigh/max. Throws std::invalid_argument.
double parse_effort(const nlohmann::ordered_json & e);
std::string effort_text(double e);   // "0", "0.2", ... (shortest round-trip form, as the template prints it)

// Renders an OpenAI-style message list (+ optional tools) exactly like tokenizer.chat_template; the model emits
// its own <|message_model|> header, so there is no generation prompt. Throws std::invalid_argument on input the
// template rejects (or that this engine cannot run: images).
std::string render_chat(const nlohmann::ordered_json & messages, const nlohmann::ordered_json & tools, double effort);

struct tool_call {
    std::string name;
    std::string arguments;   // JSON object text (OpenAI clients expect a string)
};

// Removes and returns the longest prefix of pending that ends on a whole UTF-8 character (streaming text).
std::string take_utf8(std::string & pending);

// Incremental parser over generated token ids. Model output is a sequence of messages
//   <|message_model|>[header]<|content_KIND|>body<|end_message|>
// KIND thinking -> reasoning, text -> content, invoke_tool_json -> tool call (header = tool name).
// Text is released in whole UTF-8 characters.
class output_parser {
public:
    explicit output_parser(const tokenizer & t);
    struct delta {
        std::string reasoning, content;
        std::vector<tool_call> calls;
        bool content_token = false;
        bool empty() const { return reasoning.empty() && content.empty() && calls.empty(); }
    };
    delta push(int32_t id);   // one generated token (the end-of-sampling token is not pushed)
    delta flush();            // end of generation: release held bytes

private:
    const tokenizer & tok;
    int32_t t_message, t_end, t_thinking, t_text, t_tool;
    enum class state { outside, header, body } st = state::outside;
    enum class kind { reasoning, content, tool } k = kind::content;
    std::string header, body, pending;   // pending: bytes of an incomplete UTF-8 character
    void emit(delta & d, const std::string & bytes);
};
