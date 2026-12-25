#include "doctest.h"

#include "hymt/hymt.h"

#include <cstdlib>
#include <cstring>

namespace {

struct FutureEngineOptions {
  hymt_engine_options_t base;
  uint64_t future_field;
};

struct SmallModelInfo {
  uint32_t struct_size;
  const char* architecture;
  const char* name;
};

struct StreamState {
  size_t chunks = 0;
  size_t bytes = 0;
  size_t cancel_after = 0;
};

int OnChunk(const char* chunk, size_t len, void* user_data) {
  auto* st = static_cast<StreamState*>(user_data);
  (void)chunk;
  st->chunks += 1;
  st->bytes += len;
  if (st->cancel_after > 0 && st->chunks >= st->cancel_after) return 0;
  return 1;
}

}  // namespace

TEST_CASE("C ABI version, status helpers, and null-safe release") {
  CHECK(hymt_abi_version() == HYMT_ABI_VERSION);
  CHECK(hymt_status_code(nullptr) == HYMT_OK);
  CHECK(std::strcmp(hymt_status_message(nullptr), "") == 0);
  hymt_status_release(nullptr);
  CHECK(std::strcmp(hymt_error_code_name(HYMT_OK), "HYMT_OK") == 0);
  CHECK(std::strcmp(hymt_error_code_name(HYMT_ERR_CANCELLED), "HYMT_ERR_CANCELLED") == 0);

  const char* simd = hymt_simd_target_name(nullptr);
  REQUIRE(simd != nullptr);
  CHECK(simd[0] != '\0');

  hymt_buffer_t empty_buf{nullptr, 0};
  hymt_tokens_t empty_toks{nullptr, 0};
  hymt_buffer_free(nullptr);
  hymt_buffer_free(&empty_buf);
  hymt_tokens_free(nullptr);
  hymt_tokens_free(&empty_toks);
  hymt_engine_destroy(nullptr);
}

TEST_CASE("C ABI cancellation token lifecycle") {
  hymt_status_t* st = hymt_cancel_token_create(nullptr);
  REQUIRE(st != nullptr);
  CHECK(hymt_status_code(st) == HYMT_ERR_INVALID_ARG);
  CHECK(hymt_status_message(st)[0] != '\0');
  hymt_status_release(st);

  hymt_cancel_token_t* tok = nullptr;
  st = hymt_cancel_token_create(&tok);
  REQUIRE(st == nullptr);
  REQUIRE(tok != nullptr);
  CHECK(hymt_cancel_token_is_cancelled(tok) == 0);

  hymt_cancel_token_cancel(tok);
  CHECK(hymt_cancel_token_is_cancelled(tok) == 1);

  hymt_cancel_token_reset(tok);
  CHECK(hymt_cancel_token_is_cancelled(tok) == 0);

  hymt_cancel_token_destroy(tok);
  hymt_cancel_token_destroy(nullptr);
}

TEST_CASE("C ABI load validation and bidirectional struct_size compatibility") {
  hymt_engine_t* eng = nullptr;
  hymt_status_t* st = nullptr;

  st = hymt_engine_load("nonexistent.gguf", nullptr, nullptr);
  CHECK(hymt_status_code(st) == HYMT_ERR_INVALID_ARG);
  hymt_status_release(st);

  st = hymt_engine_load("", nullptr, &eng);
  CHECK(hymt_status_code(st) == HYMT_ERR_INVALID_ARG);
  CHECK(eng == nullptr);
  hymt_status_release(st);

  hymt_engine_options_t bad_opts{};
  st = hymt_engine_load("nonexistent.gguf", &bad_opts, &eng);
  CHECK(hymt_status_code(st) == HYMT_ERR_INVALID_ARG);
  hymt_status_release(st);

  hymt_engine_options_t neg_opts = hymt_engine_options_default();
  neg_opts.num_threads = -1;
  st = hymt_engine_load("nonexistent.gguf", &neg_opts, &eng);
  CHECK(hymt_status_code(st) == HYMT_ERR_INVALID_ARG);
  hymt_status_release(st);

  // Larger struct with zero trailing bytes accepted (proceeds to IO error).
  FutureEngineOptions fut{};
  fut.base = hymt_engine_options_default();
  fut.base.struct_size = static_cast<uint32_t>(sizeof(FutureEngineOptions));
  fut.future_field = 0;
  st = hymt_engine_load("/definitely/missing/model.gguf", &fut.base, &eng);
  CHECK(hymt_status_code(st) == HYMT_ERR_IO);
  CHECK(eng == nullptr);
  hymt_status_release(st);

  // Larger struct with non-zero trailing bytes rejected as UNSUPPORTED.
  fut.future_field = 42;
  st = hymt_engine_load("/definitely/missing/model.gguf", &fut.base, &eng);
  CHECK(hymt_status_code(st) == HYMT_ERR_UNSUPPORTED);
  CHECK(eng == nullptr);
  hymt_status_release(st);

  // NULL engine rejected across all inference and tokenizer entry points.
  hymt_buffer_t buf{nullptr, 0};
  hymt_tokens_t toks{nullptr, 0};
  hymt_model_info_t info = HYMT_MODEL_INFO_INIT;
  const char* piece = nullptr;
  size_t piece_len = 0;

  st = hymt_translate(nullptr, "hi", HYMT_NTS, "Chinese", HYMT_NTS, nullptr, nullptr, nullptr, &buf,
                      nullptr);
  CHECK(hymt_status_code(st) == HYMT_ERR_INVALID_ARG);
  hymt_status_release(st);

  st = hymt_chat(nullptr, "hi", HYMT_NTS, nullptr, 0, nullptr, nullptr, nullptr, &buf, nullptr);
  CHECK(hymt_status_code(st) == HYMT_ERR_INVALID_ARG);
  hymt_status_release(st);

  st = hymt_generate_tokens(nullptr, nullptr, 0, nullptr, nullptr, nullptr, &toks, nullptr);
  CHECK(hymt_status_code(st) == HYMT_ERR_INVALID_ARG);
  hymt_status_release(st);

  st = hymt_engine_info(nullptr, &info);
  CHECK(hymt_status_code(st) == HYMT_ERR_INVALID_ARG);
  hymt_status_release(st);

  st = hymt_encode(nullptr, "hi", HYMT_NTS, 1, &toks);
  CHECK(hymt_status_code(st) == HYMT_ERR_INVALID_ARG);
  hymt_status_release(st);

  st = hymt_decode(nullptr, nullptr, 0, &buf);
  CHECK(hymt_status_code(st) == HYMT_ERR_INVALID_ARG);
  hymt_status_release(st);

  st = hymt_decode_token(nullptr, 0, &piece, &piece_len);
  CHECK(hymt_status_code(st) == HYMT_ERR_INVALID_ARG);
  hymt_status_release(st);
}

TEST_CASE("C ABI live model inference, streaming cancel, and truncated output struct") {
  const char* model_path = std::getenv("HYMT_TEST_MODEL");
  if (!model_path || model_path[0] == '\0') return;

  hymt_engine_options_t eopts = hymt_engine_options_default();
  eopts.num_threads = 4;
  eopts.max_context = 512;
  eopts.max_batch = 2;

  hymt_engine_t* eng = nullptr;
  hymt_status_t* st = hymt_engine_load(model_path, &eopts, &eng);
  REQUIRE_MESSAGE(st == nullptr, hymt_status_message(st));
  REQUIRE(eng != nullptr);

  // Full info + backward-compatible truncated info struct.
  hymt_model_info_t info = HYMT_MODEL_INFO_INIT;
  st = hymt_engine_info(eng, &info);
  REQUIRE(st == nullptr);
  REQUIRE(info.architecture != nullptr);
  CHECK(info.architecture[0] != '\0');
  REQUIRE(info.simd_target != nullptr);
  CHECK(info.simd_target[0] != '\0');
  CHECK(info.num_layers > 0);
  CHECK(info.vocab_size > 0);

  SmallModelInfo small_info{};
  small_info.struct_size = static_cast<uint32_t>(sizeof(SmallModelInfo));
  st = hymt_engine_info(eng, reinterpret_cast<hymt_model_info_t*>(&small_info));
  REQUIRE(st == nullptr);
  CHECK(small_info.struct_size == static_cast<uint32_t>(sizeof(SmallModelInfo)));
  REQUIRE(small_info.architecture != nullptr);
  CHECK(std::strcmp(small_info.architecture, info.architecture) == 0);

  // Tokenizer round-trip + borrowed decode_token.
  hymt_tokens_t toks{nullptr, 0};
  st = hymt_encode(eng, "Hello world!", HYMT_NTS, 1, &toks);
  REQUIRE(st == nullptr);
  REQUIRE(toks.len > 0);
  REQUIRE(toks.data != nullptr);

  const char* tok_ptr = nullptr;
  size_t tok_len = 0;
  st = hymt_decode_token(eng, toks.data[0], &tok_ptr, &tok_len);
  REQUIRE(st == nullptr);
  CHECK(tok_ptr != nullptr);
  CHECK(tok_len > 0);

  hymt_buffer_t decoded{nullptr, 0};
  st = hymt_decode(eng, toks.data, toks.len, &decoded);
  REQUIRE(st == nullptr);
  REQUIRE(decoded.data != nullptr);
  CHECK(std::strcmp(decoded.data, "Hello world!") == 0);
  hymt_buffer_free(&decoded);
  hymt_tokens_free(&toks);

  // Non-streaming translate.
  hymt_generate_options_t gopts = hymt_generate_options_default();
  gopts.max_new_tokens = 16;
  hymt_buffer_t out{nullptr, 0};
  hymt_generate_stats_t stats = HYMT_GENERATE_STATS_INIT;
  st = hymt_translate(eng, "Hello world!", HYMT_NTS, "Chinese", HYMT_NTS, &gopts, nullptr, nullptr,
                      &out, &stats);
  REQUIRE(st == nullptr);
  REQUIRE(out.data != nullptr);
  CHECK(out.len > 0);
  CHECK(out.data[out.len] == '\0');
  CHECK(stats.prompt_tokens > 0);
  CHECK(stats.generated_tokens > 0);
  CHECK((stats.finish_reason == HYMT_FINISH_STOP || stats.finish_reason == HYMT_FINISH_LENGTH));
  hymt_buffer_free(&out);

  // Stream-only (out_text == nullptr) with callback cancel.
  StreamState sstate{0, 0, 1};
  stats = HYMT_GENERATE_STATS_INIT;
  st = hymt_translate(eng, "Hello world! This is a streaming cancel test.", HYMT_NTS, "Chinese",
                      HYMT_NTS, &gopts, OnChunk, &sstate, nullptr, &stats);
  REQUIRE(st != nullptr);
  CHECK(hymt_status_code(st) == HYMT_ERR_CANCELLED);
  CHECK(sstate.chunks == 1);
  CHECK(stats.finish_reason == HYMT_FINISH_CANCELLED);
  hymt_status_release(st);

  // Pre-cancelled external cancel token.
  hymt_cancel_token_t* cancel_tok = nullptr;
  st = hymt_cancel_token_create(&cancel_tok);
  REQUIRE(st == nullptr);
  hymt_cancel_token_cancel(cancel_tok);
  gopts.cancel_token = cancel_tok;
  stats = HYMT_GENERATE_STATS_INIT;
  st = hymt_translate(eng, "Hello", HYMT_NTS, "Chinese", HYMT_NTS, &gopts, nullptr, nullptr, &out,
                      &stats);
  REQUIRE(st != nullptr);
  CHECK(hymt_status_code(st) == HYMT_ERR_CANCELLED);
  CHECK(stats.finish_reason == HYMT_FINISH_CANCELLED);
  CHECK(stats.generated_tokens == 0);
  hymt_status_release(st);
  hymt_buffer_free(&out);
  hymt_cancel_token_destroy(cancel_tok);

  hymt_engine_destroy(eng);
}
