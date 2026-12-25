#include "tokenizer/bpe_tokenizer.h"
#include "tokenizer/chat_template.h"

#include <chrono>
#include <cstdio>
#include <fstream>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

void CheckEq(const char* name, const std::string& got, const std::string& expected) {
  if (got != expected) {
    std::fprintf(stderr, "FAIL [%s]\n  got:      %s\n  expected: %s\n", name, got.c_str(),
                 expected.c_str());
    std::exit(1);
  }
}

void CheckRender(const char* name, const hymt::ChatTemplate& tpl,
                 const std::vector<hymt::ChatMessage>& msgs, bool add_gen,
                 const std::string& expected) {
  std::string out;
  std::string err;
  if (!tpl.Render(msgs, add_gen, &out, &err)) {
    std::fprintf(stderr, "FAIL [%s] render error: %s\n", name, err.c_str());
    std::exit(1);
  }
  CheckEq(name, out, expected);
}

// A metadata-only GGUF exercises the real loader without requiring model weights.
bool CheckBpe() {
  const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
  const std::string path = "bpe-" + std::to_string(stamp) + ".gguf";
  {
    std::ofstream file(path, std::ios::binary);
    auto write = [&](auto x) { file.write(reinterpret_cast<const char*>(&x), sizeof(x)); };
    auto string = [&](std::string_view s) {
      write(uint64_t(s.size()));
      file.write(s.data(), s.size());
    };
    auto array = [&](const char* key, std::initializer_list<std::string_view> values) {
      string(key);
      write(hymt::GgufValueType::ARRAY);
      write(hymt::GgufValueType::STRING);
      write(uint64_t(values.size()));
      for (auto v : values) string(v);
    };
    file.write("GGUF", 4);
    write(uint32_t{3});
    write(uint64_t{0});
    write(uint64_t{3});
    array("tokenizer.ggml.tokens", {"a", "b", "c", "ab", "aa", "abc", "Ġ", "d", "bcd", "<x>", "<x><y>"});
    array("tokenizer.ggml.merges", {"b c", "a b", "a a", "a bc", "bc d"});
    string("tokenizer.ggml.token_type");
    write(hymt::GgufValueType::ARRAY);
    write(hymt::GgufValueType::INT32);
    write(uint64_t{11});
    for (int id = 0; id < 11; ++id) write(int32_t{id < 9 ? 1 : 3});
    file << std::string(32, '\0');
    if (!file) return false;
  }
  hymt::BpeTokenizer tok;
  bool loaded;
  {
    hymt::GgufFile gguf;
    loaded = gguf.Load(path) && tok.LoadFromGguf(gguf);
  }
  std::remove(path.c_str());
  if (!loaded) return false;
  using Ids = std::vector<int32_t>;
  // "bc" is an intermediate, absent from the vocabulary. Merging it makes the
  // previously queued "a b" stale. Equal ranks must resolve left to right.
  return tok.Encode("a<x><y>b<x>") == Ids{0, 10, 1, 9} &&
         tok.Decode({0, 10, 1, 9}) == "ab" && tok.Decode({10}, false) == "<x><y>" &&
         tok.Encode("abca") == Ids{5, 0} && tok.Encode("bcda") == Ids{8, 0} &&
         tok.Encode("aaa") == Ids{4, 0} && tok.Encode("bc") == Ids{1, 2} &&
         tok.Encode("ab abc") == Ids{3, 6, 5} && tok.Decode({3, 6, 5}) == "ab abc";
}

}  // namespace

int main() {
  // Exact template from Hy-MT2-1.8B / Hy-MT3-1.8B GGUFs
  const hymt::ChatTemplate mt_1_8b(
      "{% if messages[0]['role'] == 'system' %}{% set loop_messages = messages[1:] %}"
      "{% set system_message = messages[0]['content'] %}<｜hy_begin▁of▁sentence｜>"
      "{{ system_message }}<｜hy_place▁holder▁no▁3｜>{% else %}{% set loop_messages = messages %}"
      "<｜hy_begin▁of▁sentence｜>{% endif %}{% for message in loop_messages %}"
      "{% if message['role'] == 'user' %}<｜hy_User｜>{{ message['content'] }}"
      "{% elif message['role'] == 'assistant' %}<｜hy_Assistant｜>{{ message['content'] }}"
      "<｜hy_place▁holder▁no▁2｜>{% endif %}{% endfor %}{% if add_generation_prompt %}"
      "<｜hy_Assistant｜>{% else %}<｜hy_place▁holder▁no▁8｜>{% endif %}");

  CheckRender("1.8B user only", mt_1_8b, {{"user", "Hello"}}, true,
              "<｜hy_begin▁of▁sentence｜><｜hy_User｜>Hello<｜hy_Assistant｜>");
  CheckRender("1.8B system+user", mt_1_8b, {{"system", "Sys"}, {"user", "Hello"}}, true,
              "<｜hy_begin▁of▁sentence｜>Sys<｜hy_place▁holder▁no▁3｜><｜hy_User｜>Hello<｜hy_Assistant｜>");
  CheckRender("1.8B no gen prompt", mt_1_8b, {{"user", "Hello"}}, false,
              "<｜hy_begin▁of▁sentence｜><｜hy_User｜>Hello<｜hy_place▁holder▁no▁8｜>");

  // Exact template from Hy-MT3-7B GGUF
  const hymt::ChatTemplate mt_7b(
      "{% set ns = namespace(has_head=true) %}{% set loop_messages = messages %}"
      "{% for message in loop_messages %}{% set content = message['content'] %}"
      "{% if loop.index0 == 0 %}{% if content == '' %}{% set ns.has_head = false %}"
      "{% elif message['role'] == 'system' %}{% set content = '<|startoftext|>' + content + '<|extra_4|>' %}"
      "{% endif %}{% endif %}{% if message['role'] == 'user' %}"
      "{% if loop.index0 == 1 and ns.has_head %}{% set content = content + '<|extra_0|>' %}"
      "{% else %}{% set content = '<|startoftext|>' + content + '<|extra_0|>' %}{% endif %}"
      "{% elif message['role'] == 'assistant' %}{% set content = content + '<|eos|>' %}{% endif %}"
      "{{ content }}{% endfor %}");

  CheckRender("7B user only", mt_7b, {{"user", "Hello"}}, true, "<|startoftext|>Hello<|extra_0|>");
  CheckRender("7B system+user", mt_7b, {{"system", "Sys"}, {"user", "Hello"}}, true,
              "<|startoftext|>Sys<|extra_4|>Hello<|extra_0|>");
  CheckRender("7B empty system+user", mt_7b, {{"system", ""}, {"user", "Hello"}}, true,
              "<|startoftext|>Hello<|extra_0|>");

  // Generic ChatML template (verifies zero model-specific assumptions)
  const hymt::ChatTemplate chatml(
      "{% for message in messages %}<|im_start|>{{ message['role'] }}\n"
      "{{ message['content'] }}<|im_end|>\n{% endfor %}"
      "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}");

  CheckRender("ChatML", chatml, {{"system", "Be brief"}, {"user", "Hi"}}, true,
              "<|im_start|>system\nBe brief<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n");

  // Whitespace control ({%- ... -%})
  const hymt::ChatTemplate trim_tpl(
      "{%- for m in messages -%}\n  [{{ m['role'] }}:{{ m['content'] }}]  \n{%- endfor -%}");
  CheckRender("WhitespaceTrim", trim_tpl, {{"user", "Hi"}}, false, "[user:Hi]");

  // A cached program must preserve lazy branch errors and fresh render state.
  const hymt::ChatTemplate lazy("{% if add_generation_prompt %}{{ @ }}{% else %}ok{% endif %}");
  std::string out, err;
  CheckRender("inactive invalid branch", lazy, {}, false, "ok");
  if (lazy.Render({}, true, &out, &err) || err.empty()) return 1;
  CheckRender("reuse after error", lazy, {}, false, "ok");
  const hymt::ChatTemplate invalid("{% if true %}missing endif");
  if (invalid.Render({}, false, &out, &err) || err.find("Unclosed") == std::string::npos) return 1;
  for (const char* source : {"prefix{{ messages['bad':] }}", "{{ 999999999999999999999 }}",
                             "{{ 9223372036854775807 + 1 }}", "{{ -9223372036854775808 + -1 }}"}) {
    err.clear();
    if (hymt::ChatTemplate(source).Render({}, true, &out, &err) || err.empty() || !out.empty())
      return 1;
  }
  CheckRender("negative slice", hymt::ChatTemplate("{{ messages[-2:-1][0].content }}"),
              {{"user", "one"}, {"user", "two"}}, false, "one");
  if (!CheckBpe()) {
    std::fprintf(stderr, "BPE regression failed\n");
    return 1;
  }

  std::printf("tokenizer tests passed\n");
  return 0;
}
