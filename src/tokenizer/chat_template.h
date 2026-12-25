#pragma once

#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace hymt {

struct ChatMessage {
  std::string role;
  std::string content;
};

// Lightweight, zero-dependency renderer for GGUF `tokenizer.chat_template` (Jinja2 subset).
// Supports: {{ expr }}, {% if / elif / else / endif %}, {% for ... in ... / endfor %},
// {% set var = expr %}, {% set ns.attr = expr %}, namespace(...), indexing, slicing,
// string concatenation, comparisons, and boolean logic.
class ChatTemplate {
 public:
  ChatTemplate() = default;
  explicit ChatTemplate(std::string source);

  bool Empty() const { return source_.empty(); }
  const std::string& Source() const { return source_; }

  // Renders the chat template for `messages`. Returns false on parse/eval error.
  bool Render(const std::vector<ChatMessage>& messages, bool add_generation_prompt,
              std::string* out, std::string* out_error = nullptr) const;

  // Extracts `<...>`-delimited marker literals appearing in the template source
  // (used to ensure template markers are registered as special tokens even if a
  // GGUF omits token_type metadata).
  std::vector<std::string> ExtractMarkerLiterals() const;

 private:
  struct Program;
  std::string source_;
  std::shared_ptr<const Program> program_;
};

}  // namespace hymt
