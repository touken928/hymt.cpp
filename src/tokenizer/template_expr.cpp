#include "tokenizer/template_expr.h"

#include <algorithm>
#include <cctype>
#include <charconv>

namespace hymt::chat {
namespace {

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
      int64_t value;
      if (std::from_chars(src.data() + start, src.data() + i, value).ec != std::errc{}) {
        if (err) *err = "Integer outside int64 range in chat_template";
        return false;
      }
      out.push_back({TokKind::Int, {}, value});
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
      } else if (Peek().kind == TokKind::Lt || Peek().kind == TokKind::Gt ||
                 Peek().kind == TokKind::Le || Peek().kind == TokKind::Ge) {
        const auto op = Next().kind;
        const Value rhs = ParseAdd();
        const auto* a = std::get_if<int64_t>(&lhs.data);
        const auto* b = std::get_if<int64_t>(&rhs.data);
        lhs = Value(a && b && ((op == TokKind::Lt && *a < *b) ||
                               (op == TokKind::Gt && *a > *b) ||
                               (op == TokKind::Le && *a <= *b) ||
                               (op == TokKind::Ge && *a >= *b)));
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
      const auto* a = std::get_if<int64_t>(&lhs.data);
      const auto* b = std::get_if<int64_t>(&rhs.data);
      if (a && b) {
        if ((*b > 0 && *a > INT64_MAX - *b) || (*b < 0 && *a < INT64_MIN - *b))
          return Fail("Integer addition overflow in chat_template");
        lhs = Value(*a + *b);
      } else {
        lhs = Value(lhs.ToString() + rhs.ToString());
      }
    }
    return lhs;
  }

  Value ParsePostfix() {
    Value cur = ParsePrimary();
    while (ok_) {
      Value key;
      if (Match(TokKind::Dot)) {
        if (Peek().kind != TokKind::Ident) return Fail("Expected attribute name after '.'");
        key = Value(Next().text);
      } else if (Match(TokKind::LBracket)) {
        const bool has_start = Peek().kind != TokKind::Colon;
        if (has_start) key = ParseOr();
        const bool slice = Match(TokKind::Colon);
        const bool has_end = slice && Peek().kind != TokKind::RBracket;
        Value end;
        if (has_end) end = ParseOr();
        if (!Match(TokKind::RBracket)) return Fail("Expected ']' in chat_template");

        if (slice) {
          const auto* start_idx = std::get_if<int64_t>(&key.data);
          const auto* end_idx = std::get_if<int64_t>(&end.data);
          if ((has_start && !start_idx) || (has_end && !end_idx))
            return Fail("Slice bounds must be integers in chat_template");
          const auto* list = std::get_if<ValueList>(&cur.data);
          if (!list) {
            cur = ValueList{};
            continue;
          }
          const int64_t len = static_cast<int64_t>(list->size());
          int64_t first = start_idx ? *start_idx : 0;
          int64_t last = end_idx ? *end_idx : len;
          if (first < 0) first += len;
          if (last < 0) last += len;
          first = std::clamp<int64_t>(first, 0, len);
          last = std::clamp(last, first, len);
          cur = ValueList(list->begin() + first, list->begin() + last);
          continue;
        }
        if (auto* list = std::get_if<ValueList>(&cur.data)) {
          const auto* index = std::get_if<int64_t>(&key.data);
          const auto len = static_cast<int64_t>(list->size());
          int64_t i = index ? *index : len;
          if (i < 0) i += len;
          cur = i >= 0 && i < len ? (*list)[static_cast<size_t>(i)] : Value{};
          continue;
        }
      } else {
        break;
      }

      // Attribute and subscript lookup share the same map semantics.
      auto* map = std::get_if<std::shared_ptr<ValueMap>>(&cur.data);
      if (map && *map) {
        const auto it = (*map)->find(key.ToString());
        cur = it != (*map)->end() ? it->second : Value{};
      } else {
        cur = Value{};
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
      const auto& name = Next().text;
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

}  // namespace

Expression::Expression(std::string_view source) {
  TokenizeExpr(source, tokens_, &error_);
}

bool Expression::Eval(const ValueMap& env, Value& out, std::string* err) const {
  if (!error_.empty()) {
    if (err) *err = error_;
    return false;
  }
  return ExprEval(tokens_, env, err).Eval(out);
}

}  // namespace hymt::chat
