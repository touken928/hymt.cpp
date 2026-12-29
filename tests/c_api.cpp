#include "doctest.h"

#include "hymt.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <thread>
#include <vector>

namespace {

void CheckError(hymt_status_t* status, hymt_error_code_t code) {
  REQUIRE(status != nullptr);
  CHECK(hymt_status_code(status) == code);
  CHECK(hymt_status_message(status)[0] != '\0');
  hymt_status_release(status);
}

struct Stream {
  std::thread::id caller = std::this_thread::get_id();
  int calls = 0;
};

int32_t HYMT_CALL Stop(const char* data, size_t len, void* user_data) {
  auto& stream = *static_cast<Stream*>(user_data);
  CHECK(stream.caller == std::this_thread::get_id());
  CHECK(data != nullptr);
  CHECK(len > 0);
  ++stream.calls;
  return 0;
}

int32_t HYMT_CALL Collect(const char* data, size_t len, void* user_data) {
  static_cast<std::string*>(user_data)->append(data, len);
  return 1;
}

}  // namespace

TEST_CASE("C ABI scalar types, status and NULL handling") {
  static_assert(sizeof(hymt_error_code_t) == 4);
  static_assert(sizeof(hymt_finish_reason_t) == 4);
  REQUIRE(hymt_version() != nullptr);
  CHECK(*hymt_version() != '\0');
  CHECK(hymt_engine_max_context(nullptr) == 0);
  CHECK(hymt_result_prefill_tokens(nullptr) == 0);
  CHECK(hymt_result_decode_steps(nullptr) == 0);
  REQUIRE(hymt_simd_target() != nullptr);
  CHECK(*hymt_simd_target() != '\0');
  CHECK(hymt_status_code(nullptr) == HYMT_OK);
  CHECK(std::strcmp(hymt_status_message(nullptr), "") == 0);
  hymt_status_release(nullptr);
  hymt_result_release(nullptr);
  hymt_engine_release(nullptr);
  hymt_cancel_release(nullptr);
  hymt_engine_options_release(nullptr);
  hymt_generate_options_release(nullptr);
  hymt_run_options_release(nullptr);

  hymt_engine_options_set_num_threads(nullptr, 4);
  hymt_engine_options_set_max_context(nullptr, 512);
  hymt_generate_options_set_max_new_tokens(nullptr, 16);
  hymt_generate_options_set_temperature(nullptr, 0.5f);
  hymt_run_options_set_cancel(nullptr, nullptr);
  hymt_run_options_set_stream(nullptr, Collect, nullptr);
  hymt_cancel_request(nullptr);

  size_t len = 99;
  CHECK(std::strcmp(hymt_result_text(nullptr, &len), "") == 0);
  CHECK(len == 0);
  CHECK(std::strcmp(hymt_result_text(nullptr, nullptr), "") == 0);
  CHECK(hymt_result_prompt_tokens(nullptr) == 0);
  CHECK(hymt_result_generated_tokens(nullptr) == 0);
  CHECK(hymt_result_prefill_ms(nullptr) == 0.0);
  CHECK(hymt_result_decode_ms(nullptr) == 0.0);
  CHECK(hymt_result_finish_reason(nullptr) == HYMT_FINISH_UNKNOWN);
}

TEST_CASE("C ABI validates options at use and clears outputs on failure") {
  CheckError(hymt_cancel_create(nullptr), HYMT_ERR_INVALID_ARG);
  CheckError(hymt_engine_options_create(nullptr), HYMT_ERR_INVALID_ARG);
  CheckError(hymt_generate_options_create(nullptr), HYMT_ERR_INVALID_ARG);
  CheckError(hymt_run_options_create(nullptr), HYMT_ERR_INVALID_ARG);
  CheckError(hymt_engine_load("missing", nullptr, nullptr), HYMT_ERR_INVALID_ARG);
  hymt_engine_options_t* opts = nullptr;
  REQUIRE(hymt_engine_options_create(&opts) == nullptr);
  hymt_engine_options_set_num_threads(opts, -1);
  auto* engine = reinterpret_cast<hymt_engine_t*>(1);
  CheckError(hymt_engine_load("missing", opts, &engine), HYMT_ERR_INVALID_ARG);
  CHECK(engine == nullptr);
  hymt_engine_options_set_num_threads(opts, 129);
  CheckError(hymt_engine_load("missing", opts, &engine), HYMT_ERR_INVALID_ARG);
  CHECK(engine == nullptr);
  hymt_engine_options_set_num_threads(opts, 0);
  hymt_engine_options_set_max_context(opts, -1);
  CheckError(hymt_engine_load("missing", opts, &engine), HYMT_ERR_INVALID_ARG);
  CHECK(engine == nullptr);
  hymt_engine_options_release(opts);
  CheckError(hymt_engine_load("/definitely/missing/model.gguf", nullptr, &engine), HYMT_ERR_IO);

  auto* out = reinterpret_cast<hymt_result_t*>(1);
  CheckError(hymt_translate(nullptr, "x", 1, "y", 1, nullptr, nullptr, &out),
             HYMT_ERR_INVALID_ARG);
  CHECK(out == nullptr);
  CheckError(hymt_generate(nullptr, nullptr, 0, nullptr, nullptr, &out), HYMT_ERR_INVALID_ARG);
  CHECK(out == nullptr);
}

TEST_CASE("C ABI one-shot cancellation") {
  hymt_cancel_t* cancel = nullptr;
  REQUIRE(hymt_cancel_create(&cancel) == nullptr);
  hymt_cancel_request(cancel);
  hymt_cancel_request(cancel);
  hymt_cancel_release(cancel);
}

TEST_CASE("C ABI result ownership, byte spans and cancellation with live model") {
  const char* path = std::getenv("HYMT_TEST_MODEL");
  if (!path || !*path) return;
  hymt_engine_options_t* opts = nullptr;
  REQUIRE(hymt_engine_options_create(&opts) == nullptr);
  hymt_engine_options_set_num_threads(opts, 4);
  hymt_engine_options_set_max_context(opts, 512);
  hymt_engine_t* engine = nullptr;
  REQUIRE(hymt_engine_load(path, opts, &engine) == nullptr);
  hymt_engine_options_release(opts);

  hymt_generate_options_t* gen = nullptr;
  REQUIRE(hymt_generate_options_create(&gen) == nullptr);
  hymt_generate_options_set_max_new_tokens(gen, 0);
  CHECK(hymt_engine_max_context(engine) == 512);
  const char text[] = "Hello\0world";
  hymt_result_t* prefix = nullptr;
  REQUIRE(hymt_generate(engine, text, 5, gen, nullptr, &prefix) == nullptr);
  hymt_result_t* full = nullptr;
  REQUIRE(hymt_generate(engine, text, sizeof(text) - 1, gen, nullptr, &full) == nullptr);
  CHECK(hymt_result_prompt_tokens(full) > hymt_result_prompt_tokens(prefix));
  CHECK(hymt_result_generated_tokens(full) == 0);
  CHECK(hymt_result_prefill_ms(full) == 0.0);
  CHECK(hymt_result_decode_ms(full) == 0.0);
  CHECK(hymt_result_finish_reason(full) == HYMT_FINISH_LENGTH);
  hymt_result_release(prefix);
  hymt_result_release(full);

  hymt_generate_options_set_temperature(gen, std::numeric_limits<float>::infinity());
  hymt_result_t* out = nullptr;
  CheckError(hymt_generate(engine, "x", 1, gen, nullptr, &out), HYMT_ERR_INVALID_ARG);
  CHECK(out == nullptr);
  hymt_generate_options_set_temperature(gen, std::numeric_limits<float>::denorm_min());
  CheckError(hymt_generate(engine, "x", 1, gen, nullptr, &out), HYMT_ERR_INVALID_ARG);
  CHECK(out == nullptr);
  hymt_generate_options_set_temperature(gen, 0);
  hymt_generate_options_set_max_new_tokens(gen, 16);
  std::string oversized;
  for (int i = 0; i < 600; ++i) oversized += " Hello";
  CheckError(hymt_generate(engine, oversized.data(), oversized.size(), gen, nullptr, &out),
             HYMT_ERR_CONTEXT_FULL);
  CHECK(out == nullptr);
  CheckError(hymt_generate(engine, nullptr, 1, gen, nullptr, &out), HYMT_ERR_INVALID_ARG);
  CheckError(hymt_generate(engine, "", 0, gen, nullptr, &out), HYMT_ERR_INVALID_ARG);
  CheckError(hymt_translate(engine, "", 0, "Chinese", 7, gen, nullptr, &out), HYMT_ERR_INVALID_ARG);
  CheckError(hymt_translate(engine, nullptr, 0, "Chinese", 7, gen, nullptr, &out),
             HYMT_ERR_INVALID_ARG);
  CheckError(hymt_translate(engine, nullptr, 1, "Chinese", 7, gen, nullptr, &out),
             HYMT_ERR_INVALID_ARG);
  CheckError(hymt_translate(engine, "x", 1, "", 0, gen, nullptr, &out), HYMT_ERR_INVALID_ARG);
  CheckError(hymt_translate(engine, "x", 1, nullptr, 0, gen, nullptr, &out), HYMT_ERR_INVALID_ARG);
  CHECK(out == nullptr);

  hymt_run_options_t* run = nullptr;
  REQUIRE(hymt_run_options_create(&run) == nullptr);

  size_t len = 0;
  int32_t raw_tokens = 0;
  for (bool translate : {false, true}) {
    std::string chunks;
    hymt_run_options_set_stream(run, Collect, &chunks);
    auto* status = translate
        ? hymt_translate(engine, "Hello", 5, "Chinese", 7, gen, run, &out)
        : hymt_generate(engine, "Hello", 5, gen, run, &out);
    REQUIRE(status == nullptr);
    const char* data = hymt_result_text(out, &len);
    REQUIRE(data != nullptr);
    CHECK(data[len] == '\0');
    CHECK(chunks == std::string(data, len));
    // A raw prompt can produce a stop token immediately.
    if (translate) {
      CHECK_FALSE(chunks.empty());
      CHECK(hymt_result_prefill_ms(out) > 0.0);
      CHECK(hymt_result_decode_ms(out) >= 0.0);
    }
    if (hymt_result_generated_tokens(out) == 0) {
      CHECK(hymt_result_finish_reason(out) == HYMT_FINISH_STOP);
      CHECK(std::strcmp(data, "") == 0);
      CHECK(len == 0);
    }
    const int32_t count = hymt_result_prompt_tokens(out);
    CHECK(count > raw_tokens);
    raw_tokens = count;
    hymt_result_release(out);
    out = nullptr;
  }

  hymt_run_options_set_stream(run, nullptr, nullptr);
  for (int limit : {1, 2}) {
    hymt_generate_options_set_max_new_tokens(gen, limit);
    REQUIRE(hymt_translate(engine, "Hello world!", 12, "Chinese", 7, gen, run, &out) == nullptr);
    CHECK(hymt_result_prefill_tokens(out) > 0);
    CHECK(hymt_result_prefill_tokens(out) <= hymt_result_prompt_tokens(out));
    // An identical prompt reuses all but the four-token suffix for logits.
    if (limit == 2) CHECK(hymt_result_prefill_tokens(out) == 4);
    CHECK(hymt_result_decode_steps(out) == limit - 1);
    if (limit == 1) CHECK(hymt_result_decode_ms(out) == 0.0);
    else CHECK(hymt_result_decode_ms(out) > 0.0);
    hymt_result_release(out);
    out = nullptr;
  }
  hymt_generate_options_set_max_new_tokens(gen, 16);
  Stream stream;
  hymt_run_options_set_stream(run, Stop, &stream);
  REQUIRE(hymt_translate(engine, "Hello", 5, "Chinese", 7, gen, run, &out) == nullptr);
  REQUIRE(out != nullptr);
  CHECK(stream.calls == 1);
  CHECK(hymt_result_finish_reason(out) == HYMT_FINISH_CANCELLED);
  CHECK(hymt_result_generated_tokens(out) > 0);
  CHECK(hymt_result_text(out, &len)[0] != '\0');
  hymt_result_t* partial = out;

  hymt_cancel_t* cancel = nullptr;
  REQUIRE(hymt_cancel_create(&cancel) == nullptr);
  hymt_run_options_set_cancel(run, cancel);
  hymt_cancel_request(cancel);
  REQUIRE(hymt_translate(engine, "Hello", 5, "Chinese", 7, gen, run, &out) == nullptr);
  CHECK(stream.calls == 1);
  CHECK(hymt_result_finish_reason(out) == HYMT_FINISH_CANCELLED);
  CHECK(std::strcmp(hymt_result_text(out, &len), "") == 0);
  CHECK(len == 0);
  CHECK(hymt_result_prefill_ms(out) == 0.0);
  CHECK(hymt_result_decode_ms(out) == 0.0);
  hymt_result_release(out);
  REQUIRE(hymt_generate(engine, "Hello", 5, gen, run, &out) == nullptr);
  REQUIRE(out != nullptr);
  CHECK(stream.calls == 1);
  CHECK(hymt_result_finish_reason(out) == HYMT_FINISH_CANCELLED);
  CHECK(hymt_result_generated_tokens(out) == 0);
  hymt_result_release(out);

  hymt_run_options_set_cancel(run, nullptr);
  hymt_cancel_release(cancel);
  hymt_run_options_set_stream(run, nullptr, &stream);
  REQUIRE(hymt_translate(engine, "Hello", 5, "Chinese", 7, gen, run, &out) == nullptr);
  CHECK(hymt_result_finish_reason(out) != HYMT_FINISH_CANCELLED);
  CHECK(stream.calls == 1);
  hymt_result_release(out);
  hymt_run_options_release(run);

  // Share the same read-only generate options across more callers than available decode slots,
  // each with its own per-call run options and streaming sink.
  hymt_generate_options_set_max_new_tokens(gen, 2);
  std::vector<int> completed(12);
  std::vector<std::thread> callers;
  for (auto& done : completed) {
    callers.emplace_back([engine, gen, &done] {
      hymt_run_options_t* call_run = nullptr;
      auto* status = hymt_run_options_create(&call_run);
      std::string chunks;
      hymt_result_t* result = nullptr;
      if (!status) {
        hymt_run_options_set_stream(call_run, Collect, &chunks);
        status = hymt_translate(engine, "Hello world!", 12, "Chinese", 7, gen, call_run, &result);
      }
      size_t out_len = 0;
      const char* data = hymt_result_text(result, &out_len);
      done = !status && result && hymt_result_generated_tokens(result) > 0 &&
             hymt_result_generated_tokens(result) <= 2 &&
             hymt_result_prefill_tokens(result) > 0 &&
             hymt_result_prefill_tokens(result) <= hymt_result_prompt_tokens(result) &&
             hymt_result_prefill_ms(result) > 0.0 && hymt_result_decode_steps(result) == 1 &&
             hymt_result_decode_ms(result) > 0.0 && chunks == std::string(data, out_len);
      hymt_run_options_release(call_run);
      hymt_result_release(result);
      hymt_status_release(status);
    });
  }
  for (auto& caller : callers) caller.join();
  for (int done : completed) CHECK(done == 1);
  hymt_generate_options_release(gen);
  hymt_engine_release(engine);

  CHECK(hymt_result_text(partial, &len)[0] != '\0');
  CHECK(len > 0);
  hymt_result_release(partial);
}

TEST_CASE("C ABI minimum context, exact fit and capped generation") {
  const char* path = std::getenv("HYMT_TEST_MODEL");
  if (!path || !*path) return;
  hymt_engine_options_t* opts = nullptr;
  REQUIRE(hymt_engine_options_create(&opts) == nullptr);
  hymt_engine_options_set_max_context(opts, 1);
  hymt_engine_t* engine = nullptr;
  REQUIRE(hymt_engine_load(path, opts, &engine) == nullptr);
  hymt_engine_options_release(opts);
  CHECK(hymt_engine_max_context(engine) == 2);

  hymt_generate_options_t* gen = nullptr;
  REQUIRE(hymt_generate_options_create(&gen) == nullptr);
  hymt_generate_options_set_max_new_tokens(gen, 0);
  hymt_result_t* out = nullptr;
  REQUIRE(hymt_generate(engine, "a b", 3, gen, nullptr, &out) == nullptr);
  CHECK(hymt_result_prompt_tokens(out) == 2);
  CHECK(hymt_result_prefill_tokens(out) == 0);
  CHECK(hymt_result_prefill_ms(out) == 0.0);
  CHECK(hymt_result_finish_reason(out) == HYMT_FINISH_LENGTH);
  hymt_result_release(out);
  out = nullptr;
  for (int limit : {-1, 10}) {
    hymt_generate_options_set_max_new_tokens(gen, limit);
    CheckError(hymt_generate(engine, "a b", 3, gen, nullptr, &out), HYMT_ERR_CONTEXT_FULL);
    CHECK(out == nullptr);
    REQUIRE(hymt_generate(engine, "a", 1, gen, nullptr, &out) == nullptr);
    CHECK(hymt_result_prompt_tokens(out) == 1);
    CHECK(hymt_result_generated_tokens(out) <= 1);
    CHECK(hymt_result_decode_steps(out) == 0);
    hymt_result_release(out);
    out = nullptr;
  }
  hymt_generate_options_release(gen);
  hymt_engine_release(engine);
}

TEST_CASE("C ABI distinguishes unsupported GGUF versions from malformed headers") {
  const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
  const std::string path = "load-" + std::to_string(stamp) + ".gguf";
  auto check = [&](const char* data, size_t size, hymt_error_code_t code) {
    {
      std::ofstream file(path, std::ios::binary);
      file.write(data, size);
      REQUIRE(file.good());
    }
    hymt_engine_t* engine = nullptr;
    auto* status = hymt_engine_load(path.c_str(), nullptr, &engine);
    std::remove(path.c_str());
    CHECK(engine == nullptr);
    CheckError(status, code);
  };
  const char unsupported[24] = "GGUF\x04";
  check(unsupported, sizeof(unsupported), HYMT_ERR_UNSUPPORTED);
  check("GGUF", 4, HYMT_ERR_CORRUPT_MODEL);
  check("BAD!", 4, HYMT_ERR_CORRUPT_MODEL);

  // Minimal GGUF v3 with one tensor of an unsupported type (Q8_K=15, BF16=30).
  for (uint32_t bad_type : {15u, 30u}) {
    std::string buf("GGUF", 4);
    auto append = [&](auto v) {
      buf.append(reinterpret_cast<const char*>(&v), sizeof(v));
    };
    append(uint32_t{3});
    append(uint64_t{1});
    append(uint64_t{0});
    append(uint64_t{1});
    buf.push_back('w');
    append(uint32_t{1});
    append(uint64_t{256});
    append(bad_type);
    append(uint64_t{0});
    buf.resize(64, '\0');
    check(buf.data(), buf.size(), HYMT_ERR_UNSUPPORTED);
  }
}
