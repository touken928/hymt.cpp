#ifndef HYMT_H
#define HYMT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
  #if defined(HYMT_C_EXPORTS)
    #define HYMT_API __declspec(dllexport)
  #elif defined(HYMT_C_SHARED)
    #define HYMT_API __declspec(dllimport)
  #else
    #define HYMT_API
  #endif
#else
  #if defined(__GNUC__) || defined(__clang__)
    #define HYMT_API __attribute__((visibility("default")))
  #else
    #define HYMT_API
  #endif
#endif

/* Binary ABI version for struct layout / symbol compatibility. */
#define HYMT_ABI_VERSION 1u

/* Sentinel length indicating a NUL-terminated UTF-8 C string. */
#define HYMT_NTS ((size_t)-1)

/* ------------------------------------------------------------------------- */
/* Opaque Handles & ONNX Runtime-Style Status                                */
/* ------------------------------------------------------------------------- */

/* Opaque status object. NULL always indicates success (HYMT_OK).
 * Non-NULL pointers carry an error code and diagnostic message and MUST be
 * released with hymt_status_release(). */
typedef struct hymt_status hymt_status_t;

/* Opaque thread-safe inference engine instance. */
typedef struct hymt_engine hymt_engine_t;

/* Opaque thread-safe cancellation token (lock-free, reusable). */
typedef struct hymt_cancel_token hymt_cancel_token_t;

typedef enum hymt_error_code {
  HYMT_OK = 0,
  HYMT_ERR_INVALID_ARG = 1,
  HYMT_ERR_UNSUPPORTED = 2,
  HYMT_ERR_IO = 3,
  HYMT_ERR_CORRUPT_MODEL = 4,
  HYMT_ERR_OUT_OF_MEMORY = 5,
  HYMT_ERR_CONTEXT_FULL = 6,
  HYMT_ERR_CANCELLED = 7,
  HYMT_ERR_INTERNAL = 8
} hymt_error_code_t;

typedef enum hymt_finish_reason {
  HYMT_FINISH_NONE = 0,
  HYMT_FINISH_STOP = 1,
  HYMT_FINISH_LENGTH = 2,
  HYMT_FINISH_CANCELLED = 3,
  HYMT_FINISH_OUT_OF_MEMORY = 4
} hymt_finish_reason_t;

/* ------------------------------------------------------------------------- */
/* Library-Owned Output Buffers                                              */
/* ------------------------------------------------------------------------- */

/* Owned UTF-8 byte buffer allocated by the library.
 * When data != NULL, data[len] is guaranteed to be '\0'.
 * Release with hymt_buffer_free(). */
typedef struct hymt_buffer {
  char* data;
  size_t len;
} hymt_buffer_t;

/* Owned token ID array allocated by the library.
 * Release with hymt_tokens_free(). */
typedef struct hymt_tokens {
  int32_t* data;
  size_t len;
} hymt_tokens_t;

/* ------------------------------------------------------------------------- */
/* Versioned Option & Result Structs (Bidirectional ABI Compatibility)       */
/*                                                                           */
/* Every struct begins with `uint32_t struct_size`.                          */
/* - Inputs: initialize with hymt_*_options_default() (or set struct_size    */
/*   to sizeof(T)). Passing struct_size == 0 returns HYMT_ERR_INVALID_ARG.   */
/*   Unknown non-zero trailing fields from newer headers return              */
/*   HYMT_ERR_UNSUPPORTED.                                                   */
/* - Outputs: initialize with HYMT_*_INIT (setting struct_size = sizeof(T)). */
/*   The library writes at most min(caller_size, lib_size) bytes.            */
/* ------------------------------------------------------------------------- */

typedef struct hymt_engine_options {
  uint32_t struct_size;
  int32_t num_threads;  /* 0 = auto-detect physical/logical cores */
  int32_t max_context;  /* Max Q8_0 KV cache sequence length per request */
  int32_t max_batch;    /* Max concurrent batched requests */
} hymt_engine_options_t;

typedef struct hymt_generate_options {
  uint32_t struct_size;
  int32_t max_new_tokens;                  /* -1 = remaining context budget */
  float temperature;                       /* 0.0 = greedy decoding */
  int32_t top_k;
  float top_p;
  float repetition_penalty;
  uint64_t seed;
  const hymt_cancel_token_t* cancel_token; /* Optional external cancel token */
} hymt_generate_options_t;

typedef struct hymt_generate_stats {
  uint32_t struct_size;
  int32_t prompt_tokens;
  int32_t generated_tokens;
  hymt_finish_reason_t finish_reason;
  double prefill_ms;
  double decode_ms;
} hymt_generate_stats_t;

typedef struct hymt_model_info {
  uint32_t struct_size;
  const char* architecture;  /* Borrowed, valid until hymt_engine_destroy() */
  const char* name;          /* Borrowed, valid until hymt_engine_destroy() */
  const char* simd_target;   /* Borrowed static string */
  int32_t num_layers;
  int32_t hidden_size;
  int32_t intermediate_size;
  int32_t num_heads;
  int32_t num_kv_heads;
  int32_t head_dim;
  int32_t vocab_size;
  int32_t max_position_embeddings;
  float rope_freq_base;
} hymt_model_info_t;

#define HYMT_GENERATE_STATS_INIT { (uint32_t)sizeof(hymt_generate_stats_t), 0, 0, HYMT_FINISH_NONE, 0.0, 0.0 }
#define HYMT_MODEL_INFO_INIT { (uint32_t)sizeof(hymt_model_info_t), NULL, NULL, NULL, 0, 0, 0, 0, 0, 0, 0, 0, 0.0f }

/* Streaming callback invoked synchronously on the caller thread with complete
 * UTF-8 chunks. Must not longjmp or throw across the C boundary.
 * Return non-zero to continue generation, or 0 to cancel. */
typedef int (*hymt_stream_cb)(const char* chunk, size_t len, void* user_data);

/* ------------------------------------------------------------------------- */
/* Version & Status Inspection                                               */
/* ------------------------------------------------------------------------- */

HYMT_API uint32_t hymt_abi_version(void);

HYMT_API hymt_error_code_t hymt_status_code(const hymt_status_t* status);
HYMT_API const char* hymt_status_message(const hymt_status_t* status);
HYMT_API void hymt_status_release(hymt_status_t* status);
HYMT_API const char* hymt_error_code_name(hymt_error_code_t code);

/* ------------------------------------------------------------------------- */
/* Default Option Builders                                                   */
/* ------------------------------------------------------------------------- */

HYMT_API hymt_engine_options_t hymt_engine_options_default(void);
HYMT_API hymt_generate_options_t hymt_generate_options_default(void);

/* ------------------------------------------------------------------------- */
/* Cancellation Token Lifecycle                                              */
/* ------------------------------------------------------------------------- */

HYMT_API hymt_status_t* hymt_cancel_token_create(hymt_cancel_token_t** out_token);
HYMT_API void hymt_cancel_token_cancel(hymt_cancel_token_t* token);
HYMT_API int hymt_cancel_token_is_cancelled(const hymt_cancel_token_t* token);
HYMT_API void hymt_cancel_token_reset(hymt_cancel_token_t* token);
HYMT_API void hymt_cancel_token_destroy(hymt_cancel_token_t* token);

/* ------------------------------------------------------------------------- */
/* Engine Lifecycle                                                          */
/* ------------------------------------------------------------------------- */

/* Load a GGUF model (zero-copy mmap) and start the continuous-batching
 * scheduler. `opts` may be NULL to use defaults. */
HYMT_API hymt_status_t* hymt_engine_load(
    const char* gguf_path,
    const hymt_engine_options_t* opts,
    hymt_engine_t** out_engine);

/* Destroy an engine after all concurrent calls on it have returned.
 * NULL-safe. */
HYMT_API void hymt_engine_destroy(hymt_engine_t* engine);

/* ------------------------------------------------------------------------- */
/* Concurrent Thread-Safe Inference                                          */
/* ------------------------------------------------------------------------- */

/* Translate UTF-8 `text` into `target_lang` (e.g. "English", "Chinese").
 * `gen_opts`, `stream_cb`, `out_text`, and `out_stats` are all optional (NULL).
 * When `out_text == NULL`, full output decoding/allocation is skipped. */
HYMT_API hymt_status_t* hymt_translate(
    const hymt_engine_t* engine,
    const char* text, size_t text_len,
    const char* target_lang, size_t target_lang_len,
    const hymt_generate_options_t* gen_opts,
    hymt_stream_cb stream_cb, void* user_data,
    hymt_buffer_t* out_text,
    hymt_generate_stats_t* out_stats);

/* Raw chat generation wrapped with the model's GGUF chat template.
 * `system_prompt` may be NULL (treated as empty). */
HYMT_API hymt_status_t* hymt_chat(
    const hymt_engine_t* engine,
    const char* user_prompt, size_t user_prompt_len,
    const char* system_prompt, size_t system_prompt_len,
    const hymt_generate_options_t* gen_opts,
    hymt_stream_cb stream_cb, void* user_data,
    hymt_buffer_t* out_text,
    hymt_generate_stats_t* out_stats);

/* Low-level generation from pre-tokenized prompt IDs.
 * `out_tokens` receives only the newly generated token IDs (optional). */
HYMT_API hymt_status_t* hymt_generate_tokens(
    const hymt_engine_t* engine,
    const int32_t* prompt_tokens, size_t prompt_len,
    const hymt_generate_options_t* gen_opts,
    hymt_stream_cb stream_cb, void* user_data,
    hymt_tokens_t* out_tokens,
    hymt_generate_stats_t* out_stats);

/* ------------------------------------------------------------------------- */
/* Metadata & Tokenizer Utilities                                            */
/* ------------------------------------------------------------------------- */

/* Populate `out_info` (caller must initialize `out_info->struct_size`). */
HYMT_API hymt_status_t* hymt_engine_info(
    const hymt_engine_t* engine,
    hymt_model_info_t* out_info);

/* Return the active Highway SIMD target name (static string; engine may be NULL). */
HYMT_API const char* hymt_simd_target_name(const hymt_engine_t* engine);

HYMT_API hymt_status_t* hymt_encode(
    const hymt_engine_t* engine,
    const char* text, size_t text_len,
    int parse_special,
    hymt_tokens_t* out_tokens);

HYMT_API hymt_status_t* hymt_decode(
    const hymt_engine_t* engine,
    const int32_t* tokens, size_t len,
    hymt_buffer_t* out_text);

/* Borrowed zero-copy lookup of a single token piece.
 * Returned pointer is valid until hymt_engine_destroy(engine). */
HYMT_API hymt_status_t* hymt_decode_token(
    const hymt_engine_t* engine,
    int32_t token_id,
    const char** out_data,
    size_t* out_len);

/* ------------------------------------------------------------------------- */
/* Buffer Release Helpers (Safe on NULL or Zero-Initialized Structs)         */
/* ------------------------------------------------------------------------- */

HYMT_API void hymt_buffer_free(hymt_buffer_t* buf);
HYMT_API void hymt_tokens_free(hymt_tokens_t* tokens);

#ifdef __cplusplus
}
#endif

#endif /* HYMT_H */
