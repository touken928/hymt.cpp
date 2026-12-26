#include "doctest.h"

#include "gguf/gguf_parser.h"
#include "tokenizer/bpe_tokenizer.h"
#include "tokenizer/chat_template.h"

#include <chrono>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

namespace {

void CheckRender(const hymt::ChatTemplate& tpl, const std::vector<hymt::ChatMessage>& msgs,
                 bool add_gen, const std::string& expected) {
  std::string out;
  std::string err;
  REQUIRE_MESSAGE(tpl.Render(msgs, add_gen, &out, &err), err);
  CHECK(out == expected);
}

}  // namespace

TEST_CASE("ChatTemplate renders Hy-MT 1.8B, 7B, ChatML, and whitespace control") {
  SUBCASE("Hy-MT 1.8B template") {
    const hymt::ChatTemplate mt_1_8b(
        "{% if messages[0]['role'] == 'system' %}{% set loop_messages = messages[1:] %}"
        "{% set system_message = messages[0]['content'] %}<｜hy_begin▁of▁sentence｜>"
        "{{ system_message }}<｜hy_place▁holder▁no▁3｜>{% else %}{% set loop_messages = messages %}"
        "<｜hy_begin▁of▁sentence｜>{% endif %}{% for message in loop_messages %}"
        "{% if message['role'] == 'user' %}<｜hy_User｜>{{ message['content'] }}"
        "{% elif message['role'] == 'assistant' %}<｜hy_Assistant｜>{{ message['content'] }}"
        "<｜hy_place▁holder▁no▁2｜>{% endif %}{% endfor %}{% if add_generation_prompt %}"
        "<｜hy_Assistant｜>{% else %}<｜hy_place▁holder▁no▁8｜>{% endif %}");

    CheckRender(mt_1_8b, {{"user", "Hello"}}, true,
                "<｜hy_begin▁of▁sentence｜><｜hy_User｜>Hello<｜hy_Assistant｜>");
    CheckRender(mt_1_8b, {{"system", "Sys"}, {"user", "Hello"}}, true,
                "<｜hy_begin▁of▁sentence｜>Sys<｜hy_place▁holder▁no▁3｜><｜hy_User｜>Hello<｜hy_Assistant｜>");
    CheckRender(mt_1_8b, {{"user", "Hello"}}, false,
                "<｜hy_begin▁of▁sentence｜><｜hy_User｜>Hello<｜hy_place▁holder▁no▁8｜>");
  }

  SUBCASE("Hy-MT3 7B template") {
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

    CheckRender(mt_7b, {{"user", "Hello"}}, true, "<|startoftext|>Hello<|extra_0|>");
    CheckRender(mt_7b, {{"system", "Sys"}, {"user", "Hello"}}, true,
                "<|startoftext|>Sys<|extra_4|>Hello<|extra_0|>");
    CheckRender(mt_7b, {{"system", ""}, {"user", "Hello"}}, true, "<|startoftext|>Hello<|extra_0|>");
  }

  SUBCASE("Generic ChatML and whitespace trimming") {
    const hymt::ChatTemplate chatml(
        "{% for message in messages %}<|im_start|>{{ message['role'] }}\n"
        "{{ message['content'] }}<|im_end|>\n{% endfor %}"
        "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}");
    CheckRender(chatml, {{"system", "Be brief"}, {"user", "Hi"}}, true,
                "<|im_start|>system\nBe brief<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n");

    const hymt::ChatTemplate trim_tpl(
        "{%- for m in messages -%}\n  [{{ m['role'] }}:{{ m['content'] }}]  \n{%- endfor -%}");
    CheckRender(trim_tpl, {{"user", "Hi"}}, false, "[user:Hi]");

    CheckRender(hymt::ChatTemplate("{{ messages[-2:-1][0].content }}"),
                {{"user", "one"}, {"user", "two"}}, false, "one");
  }
}

TEST_CASE("ChatTemplate error handling and lazy branch evaluation") {
  const hymt::ChatTemplate lazy("{% if add_generation_prompt %}{{ @ }}{% else %}ok{% endif %}");
  std::string out, err;
  CheckRender(lazy, {}, false, "ok");
  CHECK_FALSE(lazy.Render({}, true, &out, &err));
  CHECK_FALSE(err.empty());
  CheckRender(lazy, {}, false, "ok");

  const hymt::ChatTemplate invalid("{% if true %}missing endif");
  CHECK_FALSE(invalid.Render({}, false, &out, &err));
  CHECK(err.find("Unclosed") != std::string::npos);

  for (const char* source : {"prefix{{ messages['bad':] }}", "{{ 999999999999999999999 }}",
                             "{{ 9223372036854775807 + 1 }}", "{{ -9223372036854775808 + -1 }}"}) {
    CAPTURE(source);
    err.clear();
    CHECK_FALSE(hymt::ChatTemplate(source).Render({}, true, &out, &err));
    CHECK_FALSE(err.empty());
    CHECK(out.empty());
  }
}

TEST_CASE("BpeTokenizer GGUF metadata loading, merges, and special tokens") {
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
    write(uint64_t{4});
    array("tokenizer.ggml.tokens",
          {"a", "b", "c", "ab", "aa", "abc", "Ġ", "d", "bcd", "<x>", "<x><y>", "<m>"});
    array("tokenizer.ggml.merges", {"b c", "a b", "a a", "a bc", "bc d"});
    string("tokenizer.ggml.token_type");
    write(hymt::GgufValueType::ARRAY);
    write(hymt::GgufValueType::INT32);
    write(uint64_t{12});
    for (int id = 0; id < 12; ++id) write(int32_t{id == 9 || id == 10 ? 3 : 1});
    string("tokenizer.chat_template");
    write(hymt::GgufValueType::STRING);
    string("<m>{{ messages[0].content }}");
    file << std::string(32, '\0');
    REQUIRE(static_cast<bool>(file));
  }

  hymt::BpeTokenizer tok;
  bool loaded = false;
  {
    hymt::GgufFile gguf;
    std::string error;
    loaded = gguf.Load(path, error) == hymt::LoadError::None &&
             tok.LoadFromGguf(gguf, error) == hymt::LoadError::None;
  }
  std::remove(path.c_str());
  REQUIRE(loaded);

  using Ids = std::vector<int32_t>;
  CHECK(tok.FormatUserPrompt("abc") == "<m>abc");
  CHECK(tok.Encode("<m>abc") == Ids{11, 5});
  CHECK(tok.Encode("a<x><y>b<x>") == Ids{0, 10, 1, 9});
  CHECK(tok.DecodeToken(10).empty());
  CHECK(tok.DecodeToken(10, false) == "<x><y>");
  CHECK(tok.Encode("abca") == Ids{5, 0});
  CHECK(tok.Encode("bcda") == Ids{8, 0});
  CHECK(tok.Encode("aaa") == Ids{4, 0});
  CHECK(tok.Encode("bc") == Ids{1, 2});
  CHECK(tok.Encode("ab abc") == Ids{3, 6, 5});
  CHECK(tok.DecodeToken(5) == "abc");
}
