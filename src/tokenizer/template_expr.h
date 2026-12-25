#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

namespace hymt::chat {

// ---- Runtime Value ----

struct Value;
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

// Tokens are immutable after construction. Lexical errors only affect branches taken.
class Expression {
 public:
  Expression() = default;
  explicit Expression(std::string_view source);
  bool Eval(const ValueMap& env, Value& out, std::string* err) const;
  bool Empty() const { return tokens_.empty() && error_.empty(); }

 private:
  std::vector<ExprTok> tokens_;
  std::string error_;
};

}  // namespace hymt::chat
