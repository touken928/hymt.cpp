#include "hymt/hymt.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(cond)                                                          \
  do {                                                                       \
    if (!(cond)) {                                                           \
      fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__,     \
              #cond);                                                        \
      return 0;                                                              \
    }                                                                        \
  } while (0)

typedef struct future_engine_options {
  hymt_engine_options_t base;
  uint64_t future_field;
} future_engine_options_t;

typedef struct small_model_info {
  uint32_t struct_size;
  const char* architecture;
  const char* name;
} small_model_info_t;

typedef struct stream_state {
  size_t chunks;
  size_t bytes;
  size_t cancel_after;
} stream_state_t;

static int on_chunk(const char* chunk, size_t len, void* user_data) {
  stream_state_t* st = (stream_state_t*)user_data;
  (void)chunk;
  st->chunks += 1;
  st->bytes += len;
  if (st->cancel_after > 0 && st->chunks >= st->cancel_after) {
    return 0;
  }
  return 1;
}

static int test_status_and_abi(void) {
  CHECK(hymt_abi_version() == HYMT_ABI_VERSION);
  CHECK(hymt_status_code(NULL) == HYMT_OK);
  CHECK(strcmp(hymt_status_message(NULL), "") == 0);
  hymt_status_release(NULL);
  CHECK(strcmp(hymt_error_code_name(HYMT_OK), "HYMT_OK") == 0);
  CHECK(strcmp(hymt_error_code_name(HYMT_ERR_CANCELLED), "HYMT_ERR_CANCELLED") == 0);

  const char* simd = hymt_simd_target_name(NULL);
  CHECK(simd != NULL && simd[0] != '\0');

  /* Release helpers must be safe on NULL and zero-initialized structs. */
  hymt_buffer_t empty_buf = {NULL, 0};
  hymt_tokens_t empty_toks = {NULL, 0};
  hymt_buffer_free(NULL);
  hymt_buffer_free(&empty_buf);
  hymt_tokens_free(NULL);
  hymt_tokens_free(&empty_toks);
  hymt_engine_destroy(NULL);
  return 1;
}

static int test_cancel_token(void) {
  hymt_status_t* st = hymt_cancel_token_create(NULL);
  CHECK(st != NULL);
  CHECK(hymt_status_code(st) == HYMT_ERR_INVALID_ARG);
  CHECK(hymt_status_message(st)[0] != '\0');
  hymt_status_release(st);

  hymt_cancel_token_t* tok = NULL;
  st = hymt_cancel_token_create(&tok);
  CHECK(st == NULL && tok != NULL);
  CHECK(hymt_cancel_token_is_cancelled(tok) == 0);

  hymt_cancel_token_cancel(tok);
  CHECK(hymt_cancel_token_is_cancelled(tok) == 1);

  hymt_cancel_token_reset(tok);
  CHECK(hymt_cancel_token_is_cancelled(tok) == 0);

  hymt_cancel_token_destroy(tok);
  hymt_cancel_token_destroy(NULL);
  return 1;
}

static int test_load_and_struct_versioning(void) {
  hymt_engine_t* eng = NULL;
  hymt_status_t* st = NULL;

  /* Missing out_engine / path */
  st = hymt_engine_load("nonexistent.gguf", NULL, NULL);
  CHECK(hymt_status_code(st) == HYMT_ERR_INVALID_ARG);
  hymt_status_release(st);

  st = hymt_engine_load("", NULL, &eng);
  CHECK(hymt_status_code(st) == HYMT_ERR_INVALID_ARG && eng == NULL);
  hymt_status_release(st);

  /* Uninitialized struct_size == 0 rejected */
  hymt_engine_options_t bad_opts;
  memset(&bad_opts, 0, sizeof(bad_opts));
  st = hymt_engine_load("nonexistent.gguf", &bad_opts, &eng);
  CHECK(hymt_status_code(st) == HYMT_ERR_INVALID_ARG);
  hymt_status_release(st);

  /* Negative thread count rejected */
  hymt_engine_options_t neg_opts = hymt_engine_options_default();
  neg_opts.num_threads = -1;
  st = hymt_engine_load("nonexistent.gguf", &neg_opts, &eng);
  CHECK(hymt_status_code(st) == HYMT_ERR_INVALID_ARG);
  hymt_status_release(st);

  /* Forward-compat: larger struct with zero trailing bytes accepted (hits IO error) */
  future_engine_options_t fut;
  memset(&fut, 0, sizeof(fut));
  fut.base = hymt_engine_options_default();
  fut.base.struct_size = (uint32_t)sizeof(future_engine_options_t);
  fut.future_field = 0;
  st = hymt_engine_load("/definitely/missing/model.gguf", &fut.base, &eng);
  CHECK(hymt_status_code(st) == HYMT_ERR_IO && eng == NULL);
  hymt_status_release(st);

  /* Forward-compat: larger struct with non-zero trailing bytes rejected as UNSUPPORTED */
  fut.future_field = 42;
  st = hymt_engine_load("/definitely/missing/model.gguf", &fut.base, &eng);
  CHECK(hymt_status_code(st) == HYMT_ERR_UNSUPPORTED && eng == NULL);
  hymt_status_release(st);

  /* NULL engine validation across inference/tokenizer entry points */
  hymt_buffer_t buf = {NULL, 0};
  hymt_tokens_t toks = {NULL, 0};
  hymt_model_info_t info = HYMT_MODEL_INFO_INIT;
  const char* piece = NULL;
  size_t piece_len = 0;

  st = hymt_translate(NULL, "hi", HYMT_NTS, "Chinese", HYMT_NTS, NULL, NULL, NULL, &buf, NULL);
  CHECK(hymt_status_code(st) == HYMT_ERR_INVALID_ARG);
  hymt_status_release(st);

  st = hymt_chat(NULL, "hi", HYMT_NTS, NULL, 0, NULL, NULL, NULL, &buf, NULL);
  CHECK(hymt_status_code(st) == HYMT_ERR_INVALID_ARG);
  hymt_status_release(st);

  st = hymt_generate_tokens(NULL, NULL, 0, NULL, NULL, NULL, &toks, NULL);
  CHECK(hymt_status_code(st) == HYMT_ERR_INVALID_ARG);
  hymt_status_release(st);

  st = hymt_engine_info(NULL, &info);
  CHECK(hymt_status_code(st) == HYMT_ERR_INVALID_ARG);
  hymt_status_release(st);

  st = hymt_encode(NULL, "hi", HYMT_NTS, 1, &toks);
  CHECK(hymt_status_code(st) == HYMT_ERR_INVALID_ARG);
  hymt_status_release(st);

  st = hymt_decode(NULL, NULL, 0, &buf);
  CHECK(hymt_status_code(st) == HYMT_ERR_INVALID_ARG);
  hymt_status_release(st);

  st = hymt_decode_token(NULL, 0, &piece, &piece_len);
  CHECK(hymt_status_code(st) == HYMT_ERR_INVALID_ARG);
  hymt_status_release(st);

  return 1;
}

static int test_live_model(const char* model_path) {
  hymt_engine_options_t eopts = hymt_engine_options_default();
  eopts.num_threads = 4;
  eopts.max_context = 512;
  eopts.max_batch = 2;

  hymt_engine_t* eng = NULL;
  hymt_status_t* st = hymt_engine_load(model_path, &eopts, &eng);
  CHECK(st == NULL && eng != NULL);

  /* Full info + backward-compatible truncated info struct */
  hymt_model_info_t info = HYMT_MODEL_INFO_INIT;
  st = hymt_engine_info(eng, &info);
  CHECK(st == NULL);
  CHECK(info.architecture != NULL && info.architecture[0] != '\0');
  CHECK(info.simd_target != NULL && info.simd_target[0] != '\0');
  CHECK(info.num_layers > 0 && info.vocab_size > 0);

  small_model_info_t small_info;
  memset(&small_info, 0, sizeof(small_info));
  small_info.struct_size = (uint32_t)sizeof(small_model_info_t);
  st = hymt_engine_info(eng, (hymt_model_info_t*)&small_info);
  CHECK(st == NULL);
  CHECK(small_info.struct_size == (uint32_t)sizeof(small_model_info_t));
  CHECK(small_info.architecture != NULL && strcmp(small_info.architecture, info.architecture) == 0);

  /* Tokenizer round-trip + borrowed decode_token */
  hymt_tokens_t toks = {NULL, 0};
  st = hymt_encode(eng, "Hello world!", HYMT_NTS, 1, &toks);
  CHECK(st == NULL && toks.len > 0 && toks.data != NULL);

  const char* tok_ptr = NULL;
  size_t tok_len = 0;
  st = hymt_decode_token(eng, toks.data[0], &tok_ptr, &tok_len);
  CHECK(st == NULL && tok_ptr != NULL && tok_len > 0);

  hymt_buffer_t decoded = {NULL, 0};
  st = hymt_decode(eng, toks.data, toks.len, &decoded);
  CHECK(st == NULL && decoded.data != NULL && strcmp(decoded.data, "Hello world!") == 0);
  hymt_buffer_free(&decoded);
  hymt_tokens_free(&toks);

  /* Non-streaming translate */
  hymt_generate_options_t gopts = hymt_generate_options_default();
  gopts.max_new_tokens = 16;
  hymt_buffer_t out = {NULL, 0};
  hymt_generate_stats_t stats = HYMT_GENERATE_STATS_INIT;
  st = hymt_translate(eng, "Hello world!", HYMT_NTS, "Chinese", HYMT_NTS, &gopts, NULL, NULL, &out,
                      &stats);
  CHECK(st == NULL && out.data != NULL && out.len > 0 && out.data[out.len] == '\0');
  CHECK(stats.prompt_tokens > 0 && stats.generated_tokens > 0);
  CHECK(stats.finish_reason == HYMT_FINISH_STOP || stats.finish_reason == HYMT_FINISH_LENGTH);
  hymt_buffer_free(&out);

  /* Stream-only (out_text == NULL) with callback cancel */
  stream_state_t sstate = {0, 0, 1};
  stats = (hymt_generate_stats_t)HYMT_GENERATE_STATS_INIT;
  st = hymt_translate(eng, "Hello world! This is a streaming cancel test.", HYMT_NTS, "Chinese",
                      HYMT_NTS, &gopts, on_chunk, &sstate, NULL, &stats);
  CHECK(st != NULL && hymt_status_code(st) == HYMT_ERR_CANCELLED);
  CHECK(sstate.chunks == 1 && stats.finish_reason == HYMT_FINISH_CANCELLED);
  hymt_status_release(st);

  /* Pre-cancelled external cancel token */
  hymt_cancel_token_t* cancel_tok = NULL;
  st = hymt_cancel_token_create(&cancel_tok);
  CHECK(st == NULL);
  hymt_cancel_token_cancel(cancel_tok);
  gopts.cancel_token = cancel_tok;
  stats = (hymt_generate_stats_t)HYMT_GENERATE_STATS_INIT;
  st = hymt_translate(eng, "Hello", HYMT_NTS, "Chinese", HYMT_NTS, &gopts, NULL, NULL, &out,
                      &stats);
  CHECK(st != NULL && hymt_status_code(st) == HYMT_ERR_CANCELLED);
  CHECK(stats.finish_reason == HYMT_FINISH_CANCELLED && stats.generated_tokens == 0);
  hymt_status_release(st);
  hymt_buffer_free(&out);
  hymt_cancel_token_destroy(cancel_tok);

  hymt_engine_destroy(eng);
  return 1;
}

int main(void) {
  if (!test_status_and_abi()) return 1;
  if (!test_cancel_token()) return 2;
  if (!test_load_and_struct_versioning()) return 3;

  const char* model = getenv("HYMT_TEST_MODEL");
  if (model && model[0] != '\0') {
    if (!test_live_model(model)) return 4;
  }
  return 0;
}
