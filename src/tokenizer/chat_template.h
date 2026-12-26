#pragma once

#include <string>
#include <string_view>
#include <vector>

namespace hymt {
namespace chat {
struct Node;
}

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
  explicit ChatTemplate(std::string_view source);
  ~ChatTemplate();
  ChatTemplate(const ChatTemplate&) = delete;
  ChatTemplate& operator=(const ChatTemplate&) = delete;

  // Renders the chat template for `messages`. Returns false on parse/eval error.
  bool Render(const std::vector<ChatMessage>& messages, bool add_generation_prompt,
              std::string* out, std::string* out_error = nullptr) const;

 private:
  std::vector<chat::Node> nodes_;
  std::string error_;
};

}  // namespace hymt
