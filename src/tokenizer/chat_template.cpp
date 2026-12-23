#include "tokenizer/chat_template.h"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <memory>
#include <unordered_map>
#include <utility>
#include <variant>

namespace hymt {
namespace {

// ---- Runtime Value ----

struct Value;
using ValuePtr = std::shared_ptr<Value>;
using ValueList = std::vector<Value>;
using ValueMap = std::unordered_map<std::string, Value>;

struct Value {
  struct None {};
  using Storage = std::variant<None, bool, int64_t, std::string, ValueList,
                               std::shared_ptr<ValueMap>>;

  Storage data = None{};

  Value() = default;
  Value(bool b) : data(b) {}
  Value(int64_t n) : data(n) {}
  Value(int n) : data(static_cast<int64_t>(n)) {}
  Value(std::string s) : data(std::move(s)) {}
  Value(const char* s) : data(std::string(s)) {}
  Value(ValueList list) : data(std::move(list)) {}
  Value(std::shared_ptr<ValueMap> map) : data(std::move(map)) {}

  bool IsTruthy() const {
    if (std::holds_alternative<None>(data)) return false;
    if (auto* b = std::get_if<bool>(&data)) return *b;
    if (auto* n = std::get_if<int64_t>(&data)) return *n != 0;
    if (auto* s = std::get_if<std::string>(&data)) return !s->empty();
    if (auto* l = std::get_if<ValueList>(&data)) return !l->empty();
    if (auto* m = std::get_if<std::shared_ptr<ValueMap>>(&data)) return *m && !(*m)->empty();
    return false;
  }

  std::string ToString() const {
    if (auto* s = std::get_if<std::string>(&data)) return *s;
    if (auto* n = std::get_if<int64_t>(&data)) return std::to_string(*n);
    if (auto* b = std::get_if<bool>(&data)) return *b ? "True" : "False";
    return "";
  }

  bool Equals(const Value& o) const {
    if (data.index() != o.data.index()) {
      if (auto* b1 = std::get_if<bool>(&data)) {
        if (auto* n2 = std::get_if<int64_t>(&o.data)) return static_cast<int64_t>(*b1) == *n2;
      }
      if (auto* n1 = std::get_if<int64_t>(&data)) {
        if (auto* b2 = std::get_if<bool>(&o.data)) return *n1 == static_cast<int64_t>(*b2);
      }
      return false;
    }
    if (std::holds_alternative<None>(data)) return true;
    if (auto* b = std::get_if<bool>(&data)) return *b == std::get<bool>(o.data);
    if (auto* n = std::get_if<int64_t>(&data)) return *n == std::get<int64_t>(o.data);
    if (auto* s = std::get_if<std::string>(&data)) return *s == std::get<std::string>(o.data);
    return false;
  }
};

// ---- Expression Lexer & Recursive-Descent Evaluator ----

enum class TokKind {
  End,
  Ident,
  String,
  Int,
  LParen,
  RParen,
  LBracket,
  RBracket,
  Dot,
  Comma,
  Colon,
  Plus,
  Eq,
  EqEq,
  NotEq,
  Lt,
  Gt,
  Le,
  Ge,
};

struct ExprTok {
  TokKind kind = TokKind::End;
  std::string text;
  int64_t int_val = 0;
};

bool TokenizeExpr(std::string_view src, std::vector<ExprTok>& out, std::string* err) {
  out.clear();
  size_t i = 0;
  const size_t n = src.size();
  while (i < n) {
    unsigned char c = static_cast<unsigned char>(src[i]);
    if (std::isspace(c)) {
      ++i;
      continue;
    }
    if (c == '\'' || c == '"') {
      const char quote = static_cast<char>(c);
      ++i;
      std::string s;
      while (i < n && src[i] != quote) {
        if (src[i] == '\\' && i + 1 < n) {
          ++i;
          switch (src[i]) {
            case 'n': s.push_back('\n'); break;
            case 'r': s.push_back('\r'); break;
            case 't': s.push_back('\t'); break;
            case '\\': s.push_back('\\'); break;
            case '\'': s.push_back('\''); break;
            case '"': s.push_back('"'); break;
            default: s.push_back(src[i]); break;
          }
          ++i;
        } else {
          s.push_back(src[i++]);
        }
      }
      if (i >= n) {
        if (err) *err = "Unterminated string literal in chat_template";
        return false;
      }
      ++i;  // consume closing quote
      out.push_back({TokKind::String, std::move(s), 0});
      continue;
    }
    if (std::isdigit(c) || (c == '-' && i + 1 < n && std::isdigit(static_cast<unsigned char>(src[i + 1])))) {
      size_t start = i++;
      while (i < n && std::isdigit(static_cast<unsigned char>(src[i]))) ++i;
      std::string num(src.substr(start, i - start));
      out.push_back({TokKind::Int, num, std::stoll(num)});
      continue;
    }
    if (std::isalpha(c) || c == '_') {
      size_t start = i++;
      while (i < n && (std::isalnum(static_cast<unsigned char>(src[i])) || src[i] == '_')) ++i;
      out.push_back({TokKind::Ident, std::string(src.substr(start, i - start)), 0});
      continue;
    }
    auto match2 = [&](char a, char b, TokKind k) {
      if (i + 1 < n && src[i] == a && src[i + 1] == b) {
        out.push_back({k, std::string(src.substr(i, 2)), 0});
        i += 2;
        return true;
      }
      return false;
    };
    if (match2('=', '=', TokKind::EqEq) || match2('!', '=', TokKind::NotEq) ||
        match2('<', '=', TokKind::Le) || match2('>', '=', TokKind::Ge)) {
      continue;
    }
    TokKind single = TokKind::End;
    switch (src[i]) {
      case '(': single = TokKind::LParen; break;
      case ')': single = TokKind::RParen; break;
      case '[': single = TokKind::LBracket; break;
      case ']': single = TokKind::RBracket; break;
      case '.': single = TokKind::Dot; break;
      case ',': single = TokKind::Comma; break;
      case ':': single = TokKind::Colon; break;
      case '+': single = TokKind::Plus; break;
      case '=': single = TokKind::Eq; break;
      case '<': single = TokKind::Lt; break;
      case '>': single = TokKind::Gt; break;
      default:
        if (err) *err = std::string("Unexpected character in chat_template expr: ") + src[i];
        return false;
    }
    out.push_back({single, std::string(1, src[i]), 0});
    ++i;
  }
  out.push_back({TokKind::End, "", 0});
  return true;
}

class ExprEval {
 public:
  ExprEval(const std::vector<ExprTok>& toks, const ValueMap& env, std::string* err)
      : toks_(toks), env_(env), err_(err) {}

  bool Eval(Value& out) {
    out = ParseOr();
    return ok_;
  }

 private:
  const ExprTok& Peek(size_t offset = 0) const {
    return (pos_ + offset < toks_.size()) ? toks_[pos_ + offset] : toks_.back();
  }
  const ExprTok& Next() {
    const ExprTok& t = Peek();
    if (pos_ + 1 < toks_.size()) ++pos_;
    return t;
  }
  bool MatchIdent(const char* word) {
    if (Peek().kind == TokKind::Ident && Peek().text == word) {
      Next();
      return true;
    }
    return false;
  }
  bool Match(TokKind k) {
    if (Peek().kind == k) {
      Next();
      return true;
    }
    return false;
  }
  Value Fail(const std::string& msg) {
    if (ok_ && err_) *err_ = msg;
    ok_ = false;
    return Value{};
  }

  Value ParseOr() {
    Value lhs = ParseAnd();
    while (ok_ && MatchIdent("or")) {
      Value rhs = ParseAnd();
      lhs = Value(lhs.IsTruthy() || rhs.IsTruthy());
    }
    return lhs;
  }

  Value ParseAnd() {
    Value lhs = ParseNot();
    while (ok_ && MatchIdent("and")) {
      Value rhs = ParseNot();
      lhs = Value(lhs.IsTruthy() && rhs.IsTruthy());
    }
    return lhs;
  }

  Value ParseNot() {
    if (MatchIdent("not")) {
      Value v = ParseNot();
      return Value(!v.IsTruthy());
    }
    return ParseCompare();
  }

  Value ParseCompare() {
    Value lhs = ParseAdd();
    while (ok_) {
      if (Match(TokKind::EqEq)) {
        lhs = Value(lhs.Equals(ParseAdd()));
      } else if (Match(TokKind::NotEq)) {
        lhs = Value(!lhs.Equals(ParseAdd()));
      } else if (Match(TokKind::Lt)) {
        Value rhs = ParseAdd();
        auto* a = std::get_if<int64_t>(&lhs.data);
        auto* b = std::get_if<int64_t>(&rhs.data);
        lhs = Value(a && b && *a < *b);
      } else if (Match(TokKind::Gt)) {
        Value rhs = ParseAdd();
        auto* a = std::get_if<int64_t>(&lhs.data);
        auto* b = std::get_if<int64_t>(&rhs.data);
        lhs = Value(a && b && *a > *b);
      } else if (Match(TokKind::Le)) {
        Value rhs = ParseAdd();
        auto* a = std::get_if<int64_t>(&lhs.data);
        auto* b = std::get_if<int64_t>(&rhs.data);
        lhs = Value(a && b && *a <= *b);
      } else if (Match(TokKind::Ge)) {
        Value rhs = ParseAdd();
        auto* a = std::get_if<int64_t>(&lhs.data);
        auto* b = std::get_if<int64_t>(&rhs.data);
        lhs = Value(a && b && *a >= *b);
      } else if (MatchIdent("in")) {
        lhs = Contains(ParseAdd(), lhs);
      } else if (Peek().kind == TokKind::Ident && Peek().text == "not" &&
                 Peek(1).kind == TokKind::Ident && Peek(1).text == "in") {
        Next();
        Next();
        lhs = Value(!Contains(ParseAdd(), lhs).IsTruthy());
      } else {
        break;
      }
    }
    return lhs;
  }

  static Value Contains(const Value& container, const Value& item) {
    if (auto* s = std::get_if<std::string>(&container.data)) {
      return Value(s->find(item.ToString()) != std::string::npos);
    }
    if (auto* m = std::get_if<std::shared_ptr<ValueMap>>(&container.data)) {
      return Value(*m && (*m)->count(item.ToString()) > 0);
    }
    if (auto* l = std::get_if<ValueList>(&container.data)) {
      for (const Value& el : *l) {
        if (el.Equals(item)) return Value(true);
      }
      return Value(false);
    }
    return Value(false);
  }

  Value ParseAdd() {
    Value lhs = ParsePostfix();
    while (ok_ && Match(TokKind::Plus)) {
      Value rhs = ParsePostfix();
      if (std::holds_alternative<int64_t>(lhs.data) && std::holds_alternative<int64_t>(rhs.data)) {
        lhs = Value(std::get<int64_t>(lhs.data) + std::get<int64_t>(rhs.data));
      } else {
        lhs = Value(lhs.ToString() + rhs.ToString());
      }
    }
    return lhs;
  }

  Value ParsePostfix() {
    Value cur = ParsePrimary();
    while (ok_) {
      if (Match(TokKind::Dot)) {
        if (Peek().kind != TokKind::Ident) return Fail("Expected attribute name after '.'");
        std::string attr = Next().text;
        if (auto* m = std::get_if<std::shared_ptr<ValueMap>>(&cur.data)) {
          if (*m) {
            auto it = (*m)->find(attr);
            cur = (it != (*m)->end()) ? it->second : Value{};
          } else {
            cur = Value{};
          }
        } else {
          cur = Value{};
        }
      } else if (Match(TokKind::LBracket)) {
        // Index `a[idx]` or slice `a[start:end]`
        bool is_slice = false;
        bool has_start = false;
        bool has_end = false;
        Value start_val;
        Value end_val;

        if (Peek().kind == TokKind::Colon) {
          is_slice = true;
          Next();
          if (Peek().kind != TokKind::RBracket) {
            has_end = true;
            end_val = ParseOr();
          }
        } else {
          has_start = true;
          start_val = ParseOr();
          if (Match(TokKind::Colon)) {
            is_slice = true;
            if (Peek().kind != TokKind::RBracket) {
              has_end = true;
              end_val = ParseOr();
            }
          }
        }
        if (!Match(TokKind::RBracket)) return Fail("Expected ']' in chat_template");

        if (is_slice) {
          if (auto* list = std::get_if<ValueList>(&cur.data)) {
            const int64_t len = static_cast<int64_t>(list->size());
            int64_t s = has_start ? std::get<int64_t>(start_val.data) : 0;
            int64_t e = has_end ? std::get<int64_t>(end_val.data) : len;
            if (s < 0) s = std::max<int64_t>(0, len + s);
            if (e < 0) e = std::max<int64_t>(0, len + e);
            s = std::min(s, len);
            e = std::min(e, len);
            ValueList sliced;
            for (int64_t idx = s; idx < e; ++idx) sliced.push_back((*list)[static_cast<size_t>(idx)]);
            cur = Value(std::move(sliced));
          } else {
            cur = Value(ValueList{});
          }
        } else if (auto* list = std::get_if<ValueList>(&cur.data)) {
          if (auto* idx_p = std::get_if<int64_t>(&start_val.data)) {
            int64_t idx = *idx_p;
            if (idx < 0) idx += static_cast<int64_t>(list->size());
            cur = (idx >= 0 && idx < static_cast<int64_t>(list->size()))
                      ? (*list)[static_cast<size_t>(idx)]
                      : Value{};
          } else {
            cur = Value{};
          }
        } else if (auto* m = std::get_if<std::shared_ptr<ValueMap>>(&cur.data)) {
          if (*m) {
            auto it = (*m)->find(start_val.ToString());
            cur = (it != (*m)->end()) ? it->second : Value{};
          } else {
            cur = Value{};
          }
        } else {
          cur = Value{};
        }
      } else {
        break;
      }
    }
    return cur;
  }

  Value ParsePrimary() {
    const ExprTok& t = Peek();
    if (t.kind == TokKind::String) {
      Next();
      return Value(t.text);
    }
    if (t.kind == TokKind::Int) {
      Next();
      return Value(t.int_val);
    }
    if (t.kind == TokKind::LParen) {
      Next();
      Value v = ParseOr();
      if (!Match(TokKind::RParen)) return Fail("Expected ')' in chat_template");
      return v;
    }
    if (t.kind == TokKind::Ident) {
      std::string name = Next().text;
      if (name == "true" || name == "True") return Value(true);
      if (name == "false" || name == "False") return Value(false);
      if (name == "none" || name == "None") return Value{};
      if (name == "namespace" && Match(TokKind::LParen)) {
        auto ns = std::make_shared<ValueMap>();
        while (ok_ && Peek().kind != TokKind::RParen && Peek().kind != TokKind::End) {
          if (Peek().kind != TokKind::Ident) return Fail("Expected keyword arg in namespace()");
          std::string key = Next().text;
          if (!Match(TokKind::Eq)) return Fail("Expected '=' in namespace()");
          (*ns)[std::move(key)] = ParseOr();
          Match(TokKind::Comma);
        }
        if (!Match(TokKind::RParen)) return Fail("Expected ')' after namespace()");
        return Value(std::move(ns));
      }
      auto it = env_.find(name);
      return (it != env_.end()) ? it->second : Value{};
    }
    return Fail("Unexpected token in chat_template expression: " + t.text);
  }

  const std::vector<ExprTok>& toks_;
  const ValueMap& env_;
  std::string* err_;
  size_t pos_ = 0;
  bool ok_ = true;
};

bool EvalExprString(std::string_view expr, const ValueMap& env, Value& out, std::string* err) {
  std::vector<ExprTok> toks;
  if (!TokenizeExpr(expr, toks, err)) return false;
  ExprEval ev(toks, env, err);
  return ev.Eval(out);
}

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

    if (next == std::string_view::npos) {
      std::string text(src.substr(pos));
      if (trim_next_leading) {
        size_t b = 0;
        while (b < text.size() && std::isspace(static_cast<unsigned char>(text[b]))) ++b;
        text.erase(0, b);
      }
      if (!text.empty()) out.push_back({Chunk::Kind::Text, std::move(text)});
      break;
    }

    if (next > pos) {
      std::string text(src.substr(pos, next - pos));
      if (trim_next_leading) {
        size_t b = 0;
        while (b < text.size() && std::isspace(static_cast<unsigned char>(text[b]))) ++b;
        text.erase(0, b);
      }
      out.push_back({Chunk::Kind::Text, std::move(text)});
    }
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
  std::string text;  // Text literal, Expr source, or For loop var
  std::string lhs;   // Set target ("var" or "ns.attr")
  std::string rhs;   // Set expr or For iterable expr

  struct Branch {
    std::string cond;  // empty for else
    std::vector<Node> body;
  };
  std::vector<Branch> branches;  // If
  std::vector<Node> body;        // For
};

bool ParseBlock(const std::vector<Chunk>& chunks, size_t& pos, std::vector<Node>& out,
                std::string* stop_tag, std::string* err) {
  while (pos < chunks.size()) {
    const Chunk& ch = chunks[pos];
    if (ch.kind == Chunk::Kind::Text) {
      Node n;
      n.kind = Node::Kind::Text;
      n.text = ch.content;
      out.push_back(std::move(n));
      ++pos;
      continue;
    }
    if (ch.kind == Chunk::Kind::Expr) {
      Node n;
      n.kind = Node::Kind::Expr;
      n.text = ch.content;
      out.push_back(std::move(n));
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
      n.lhs = Trim(std::string_view(tag).substr(4, eq - 4));
      n.rhs = Trim(std::string_view(tag).substr(eq + 1));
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
        br.cond = std::move(cond);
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
      n.rhs = Trim(std::string_view(tag).substr(in_pos + 4));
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
        if (!EvalExprString(n.text, env, v, err)) return false;
        out.append(v.ToString());
        break;
      }

      case Node::Kind::Set: {
        Value v;
        if (!EvalExprString(n.rhs, env, v, err)) return false;
        size_t dot = n.lhs.find('.');
        if (dot != std::string::npos) {
          std::string obj = n.lhs.substr(0, dot);
          std::string attr = n.lhs.substr(dot + 1);
          auto it = env.find(obj);
          if (it != env.end()) {
            if (auto* m = std::get_if<std::shared_ptr<ValueMap>>(&it->second.data)) {
              if (*m) (**m)[attr] = std::move(v);
            }
          }
        } else {
          env[n.lhs] = std::move(v);
        }
        break;
      }

      case Node::Kind::If: {
        for (const auto& br : n.branches) {
          bool take = br.cond.empty();
          if (!take) {
            Value v;
            if (!EvalExprString(br.cond, env, v, err)) return false;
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
        if (!EvalExprString(n.rhs, env, iterable, err)) return false;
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

ChatTemplate::ChatTemplate(std::string source) : source_(std::move(source)) {}

bool ChatTemplate::Render(const std::vector<ChatMessage>& messages, bool add_generation_prompt,
                          std::string* out, std::string* out_error) const {
  if (!out) return false;
  out->clear();
  if (source_.empty()) {
    if (out_error) *out_error = "Empty chat_template";
    return false;
  }

  std::vector<Chunk> chunks;
  if (!SplitTemplateChunks(source_, chunks, out_error)) return false;

  std::vector<Node> ast;
  size_t pos = 0;
  std::string stray_tag;
  if (!ParseBlock(chunks, pos, ast, &stray_tag, out_error)) return false;
  if (!stray_tag.empty()) {
    if (out_error) *out_error = "Unexpected closing tag in chat_template: " + stray_tag;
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

  return ExecNodes(ast, env, *out, out_error);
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
