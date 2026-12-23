#include "tokenizer/chat_template.h"

#include <cstdio>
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

  std::printf("tokenizer tests passed\n");
  return 0;
}
