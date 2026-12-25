#include "tokenizer/chat_template.h"

#include <algorithm>
#include <cctype>

#include "tokenizer/template_expr.h"

namespace hymt {
namespace {

using namespace chat;

// ---- Template Block Lexer & AST ----

struct Chunk {
  enum class Kind { Text, Expr, Tag };
  Kind kind = Kind::Text;
  std::string content;
};

std::string Trim(std::string_view sv) {
  size_t b = 0;
  while (b < sv.size() && std::isspace(static_cast<unsigned char>(sv[b]))) ++b;
  size_t e = sv.size();
  while (e > b && std::isspace(static_cast<unsigned char>(sv[e - 1]))) --e;
  return std::string(sv.substr(b, e - b));
}

bool SplitTemplateChunks(std::string_view src, std::vector<Chunk>& out, std::string* err) {
  out.clear();
  size_t pos = 0;
  const size_t n = src.size();
  bool trim_next_leading = false;

  while (pos < n) {
    size_t next_expr = src.find("{{", pos);
    size_t next_tag = src.find("{%", pos);
    size_t next = std::min(next_expr, next_tag);

    auto text = src.substr(pos, next - pos);
    if (trim_next_leading) {
      while (!text.empty() && std::isspace(static_cast<unsigned char>(text.front())))
        text.remove_prefix(1);
    }
    if (!text.empty()) out.push_back({Chunk::Kind::Text, std::string(text)});
    if (next == std::string_view::npos) break;
    trim_next_leading = false;

    const bool is_expr = (next == next_expr);
    const char* close_delim = is_expr ? "}}" : "%}";
    size_t close = src.find(close_delim, next + 2);
    if (close == std::string_view::npos) {
      if (err) *err = "Unclosed template delimiter in chat_template";
      return false;
    }

    std::string_view inner = src.substr(next + 2, close - (next + 2));
    if (!inner.empty() && inner.front() == '-') {
      inner.remove_prefix(1);
      if (!out.empty() && out.back().kind == Chunk::Kind::Text) {
        auto& prev = out.back().content;
        while (!prev.empty() && std::isspace(static_cast<unsigned char>(prev.back()))) {
          prev.pop_back();
        }
      }
    }
    if (!inner.empty() && inner.back() == '-') {
      inner.remove_suffix(1);
      trim_next_leading = true;
    }

    out.push_back({is_expr ? Chunk::Kind::Expr : Chunk::Kind::Tag, Trim(inner)});
    pos = close + 2;
  }
  return true;
}

struct Node {
  enum class Kind { Text, Expr, Set, If, For };
  Kind kind = Kind::Text;
  std::string text;  // Literal, assignment target or loop variable
  Expression expr;

  struct Branch {
    Expression cond;  // empty for else
    std::vector<Node> body;
  };
  std::vector<Branch> branches;  // If
  std::vector<Node> body;        // For
};

bool ParseBlock(const std::vector<Chunk>& chunks, size_t& pos, std::vector<Node>& out,
                std::string* stop_tag, std::string* err) {
  while (pos < chunks.size()) {
    const Chunk& ch = chunks[pos];
    if (ch.kind != Chunk::Kind::Tag) {
      auto& node = out.emplace_back();
      if (ch.kind == Chunk::Kind::Text) {
        node.text = ch.content;
      } else {
        node.kind = Node::Kind::Expr;
        node.expr = Expression(ch.content);
      }
      ++pos;
      continue;
    }

    // Tag
    const std::string& tag = ch.content;
    if (tag == "endif" || tag == "endfor" || tag == "else" || tag.rfind("elif ", 0) == 0) {
      if (stop_tag) *stop_tag = tag;
      return true;
    }

    if (tag.rfind("set ", 0) == 0) {
      size_t eq = tag.find('=', 4);
      if (eq == std::string::npos) {
        if (err) *err = "Invalid {% set %} tag in chat_template: " + tag;
        return false;
      }
      Node n;
      n.kind = Node::Kind::Set;
      n.text = Trim(std::string_view(tag).substr(4, eq - 4));
      n.expr = Expression(std::string_view(tag).substr(eq + 1));
      out.push_back(std::move(n));
      ++pos;
      continue;
    }

    if (tag.rfind("if ", 0) == 0) {
      Node n;
      n.kind = Node::Kind::If;
      std::string cond = Trim(std::string_view(tag).substr(3));
      ++pos;
      while (true) {
        Node::Branch br;
        if (!cond.empty()) br.cond = Expression(cond);
        std::string end_tag;
        if (!ParseBlock(chunks, pos, br.body, &end_tag, err)) return false;
        n.branches.push_back(std::move(br));
        if (end_tag == "endif") {
          ++pos;
          break;
        }
        if (end_tag == "else") {
          cond.clear();
          ++pos;
          continue;
        }
        if (end_tag.rfind("elif ", 0) == 0) {
          cond = Trim(std::string_view(end_tag).substr(5));
          ++pos;
          continue;
        }
        if (err) *err = "Unclosed {% if %} block in chat_template";
        return false;
      }
      out.push_back(std::move(n));
      continue;
    }

    if (tag.rfind("for ", 0) == 0) {
      size_t in_pos = tag.find(" in ", 4);
      if (in_pos == std::string::npos) {
        if (err) *err = "Invalid {% for %} tag in chat_template: " + tag;
        return false;
      }
      Node n;
      n.kind = Node::Kind::For;
      n.text = Trim(std::string_view(tag).substr(4, in_pos - 4));
      n.expr = Expression(std::string_view(tag).substr(in_pos + 4));
      ++pos;
      std::string end_tag;
      if (!ParseBlock(chunks, pos, n.body, &end_tag, err)) return false;
      if (end_tag != "endfor") {
        if (err) *err = "Unclosed {% for %} block in chat_template";
        return false;
      }
      ++pos;
      out.push_back(std::move(n));
      continue;
    }

    if (err) *err = "Unsupported tag in chat_template: " + tag;
    return false;
  }
  return true;
}

bool ExecNodes(const std::vector<Node>& nodes, ValueMap& env, std::string& out, std::string* err) {
  for (const Node& n : nodes) {
    switch (n.kind) {
      case Node::Kind::Text:
        out.append(n.text);
        break;

      case Node::Kind::Expr: {
        Value v;
        if (!n.expr.Eval(env, v, err)) return false;
        out.append(v.ToString());
        break;
      }

      case Node::Kind::Set: {
        Value v;
        if (!n.expr.Eval(env, v, err)) return false;
        size_t dot = n.text.find('.');
        if (dot != std::string::npos) {
          std::string obj = n.text.substr(0, dot);
          std::string attr = n.text.substr(dot + 1);
          auto it = env.find(obj);
          if (it != env.end()) {
            if (auto* m = std::get_if<std::shared_ptr<ValueMap>>(&it->second.data)) {
              if (*m) (**m)[attr] = std::move(v);
            }
          }
        } else {
          env[n.text] = std::move(v);
        }
        break;
      }

      case Node::Kind::If: {
        for (const auto& br : n.branches) {
          bool take = br.cond.Empty();
          if (!take) {
            Value v;
            if (!br.cond.Eval(env, v, err)) return false;
            take = v.IsTruthy();
          }
          if (take) {
            if (!ExecNodes(br.body, env, out, err)) return false;
            break;
          }
        }
        break;
      }

      case Node::Kind::For: {
        Value iterable;
        if (!n.expr.Eval(env, iterable, err)) return false;
        auto* list = std::get_if<ValueList>(&iterable.data);
        if (!list) break;
        const size_t len = list->size();
        for (size_t idx = 0; idx < len; ++idx) {
          env[n.text] = (*list)[idx];
          auto loop_obj = std::make_shared<ValueMap>();
          (*loop_obj)["index0"] = Value(static_cast<int64_t>(idx));
          (*loop_obj)["index"] = Value(static_cast<int64_t>(idx + 1));
          (*loop_obj)["first"] = Value(idx == 0);
          (*loop_obj)["last"] = Value(idx + 1 == len);
          env["loop"] = Value(std::move(loop_obj));
          if (!ExecNodes(n.body, env, out, err)) return false;
        }
        break;
      }
    }
  }
  return true;
}

}  // namespace

struct ChatTemplate::Program {
  std::vector<Node> nodes;
  std::string error;

  explicit Program(std::string_view source) {
    std::vector<Chunk> chunks;
    if (!SplitTemplateChunks(source, chunks, &error)) return;
    size_t pos = 0;
    std::string stray;
    if (!ParseBlock(chunks, pos, nodes, &stray, &error)) return;
    if (!stray.empty()) error = "Unexpected closing tag in chat_template: " + stray;
  }
};

ChatTemplate::ChatTemplate(std::string source) : source_(std::move(source)) {
  if (!source_.empty()) program_ = std::make_shared<Program>(source_);
}

bool ChatTemplate::Render(const std::vector<ChatMessage>& messages, bool add_generation_prompt,
                          std::string* out, std::string* out_error) const {
  if (!out) return false;
  out->clear();
  if (!program_ || !program_->error.empty()) {
    if (out_error) *out_error = program_ ? program_->error : "Empty chat_template";
    return false;
  }

  ValueList msg_list;
  msg_list.reserve(messages.size());
  for (const auto& m : messages) {
    auto obj = std::make_shared<ValueMap>();
    (*obj)["role"] = Value(m.role);
    (*obj)["content"] = Value(m.content);
    msg_list.emplace_back(std::move(obj));
  }

  ValueMap env;
  env["messages"] = Value(std::move(msg_list));
  env["add_generation_prompt"] = Value(add_generation_prompt);

  if (ExecNodes(program_->nodes, env, *out, out_error)) return true;
  out->clear();
  return false;
}

std::vector<std::string> ChatTemplate::ExtractMarkerLiterals() const {
  std::vector<std::string> result;
  size_t pos = 0;
  while (pos < source_.size()) {
    size_t open = source_.find('<', pos);
    if (open == std::string::npos) break;
    size_t close = source_.find('>', open + 1);
    if (close == std::string::npos) break;
    const size_t len = close - open + 1;
    // Reasonable bound for a single special token marker (excludes Jinja blocks / long spans)
    if (len >= 3 && len <= 64) {
      std::string_view cand(source_.data() + open, len);
      if (cand.find('{') == std::string_view::npos && cand.find('}') == std::string_view::npos &&
          cand.find('\n') == std::string_view::npos) {
        result.emplace_back(cand);
      }
    }
    pos = open + 1;
  }
  return result;
}

}  // namespace hymt
