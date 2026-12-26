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
#elif defined(HYMT_C_EXPORTS) || defined(HYMT_C_SHARED)
#if defined(__GNUC__) || defined(__clang__)
#define HYMT_API __attribute__((visibility("default")))
#else
#define HYMT_API
#endif
#else
#define HYMT_API
#endif

#if defined(_WIN32)
#define HYMT_CALL __cdecl
#else
#define HYMT_CALL
#endif

/* Object layouts are private. Add symbols and codes without changing
 * existing signatures or values. Bind codes as open signed 32-bit integers.
 *
 * NULL status means success. Release each non-NULL status and each returned
 * object exactly once. All release functions, setters and cancel_request
 * accept NULL as a no-op; getters return safe defaults on NULL. Object outputs
 * are required, receive NULL on failure and must not overwrite live handles.
 * Other pointers are borrowed. Keep inputs alive throughout the synchronous
 * call. Never release an object during use, including from its callback.
 * Engines, results and read-only options may be shared across threads.
 * Do not modify options concurrently with any access.
 *
 * Text inputs are nonempty UTF-8 byte spans; raw bytes (including embedded
 * NULs) are encoded without UTF-8 rejection.
 * Paths and diagnostics are NUL-terminated strings. */
typedef struct hymt_engine hymt_engine_t;
typedef struct hymt_engine_options hymt_engine_options_t;
typedef struct hymt_generate_options hymt_generate_options_t;
typedef struct hymt_run_options hymt_run_options_t;
typedef struct hymt_cancel hymt_cancel_t;
typedef struct hymt_result hymt_result_t;
typedef struct hymt_status hymt_status_t;

typedef int32_t hymt_error_code_t;
enum {
  HYMT_OK = 0,
  HYMT_ERR_INVALID_ARG = 1,
  HYMT_ERR_UNSUPPORTED = 2,
  HYMT_ERR_IO = 3,
  HYMT_ERR_CORRUPT_MODEL = 4,
  HYMT_ERR_OUT_OF_MEMORY = 5,
  HYMT_ERR_CONTEXT_FULL = 6,
  HYMT_ERR_INTERNAL = 7
};
typedef int32_t hymt_finish_reason_t;
enum {
  HYMT_FINISH_UNKNOWN = 0,
  HYMT_FINISH_STOP = 1,
  HYMT_FINISH_LENGTH = 2,
  HYMT_FINISH_CANCELLED = 3
};

/* Ordered, synchronous calls on the invoking thread. Each complete UTF-8
 * chunk has non-NULL data and len > 0, is borrowed only during the callback
 * and is not guaranteed to be NUL-terminated. Return zero to stop further
 * callbacks and request cancellation. Never unwind through the C boundary. */
typedef int32_t(HYMT_CALL* hymt_stream_cb)(const char* data, size_t len, void* user_data);

/* Build version ("dev" for unversioned builds), valid until library unload. */
HYMT_API const char* HYMT_CALL hymt_version(void);

/* CPU SIMD target selected at runtime, for diagnostics.
 * No engine required.
 * Nonempty string valid until library unload. Names may change across builds. */
HYMT_API const char* HYMT_CALL hymt_simd_target(void);

/* Message borrowed until release. NULL status yields HYMT_OK and "". */
HYMT_API hymt_error_code_t HYMT_CALL hymt_status_code(const hymt_status_t* status);
HYMT_API const char* HYMT_CALL hymt_status_message(const hymt_status_t* status);
HYMT_API void HYMT_CALL hymt_status_release(hymt_status_t* status);

/* Engine defaults: threads 0 (auto), context 32768. Zero selects defaults.
 * Threads must be in [0, 128]. Context must be nonnegative and is clamped to
 * at least 2 tokens and at most the model limit. Validated at load. */
HYMT_API hymt_status_t* HYMT_CALL hymt_engine_options_create(hymt_engine_options_t** out);
HYMT_API void HYMT_CALL hymt_engine_options_release(hymt_engine_options_t* object);
HYMT_API void HYMT_CALL hymt_engine_options_set_num_threads(hymt_engine_options_t* options,
                                                            int32_t value);
HYMT_API void HYMT_CALL hymt_engine_options_set_max_context(hymt_engine_options_t* options,
                                                            int32_t value);

/* max_new_tokens defaults to -1 (remaining context). Positive limits are
 * capped at the remaining context. Zero only tokenizes and checks the prompt
 * without prefill or KV cache updates. A prompt exactly filling the context
 * is accepted with zero, otherwise generation returns HYMT_ERR_CONTEXT_FULL.
 * Temperature must be 0 (default, greedy decoding) or a finite positive
 * value whose reciprocal is finite (sampling). Values are validated at use. */
HYMT_API hymt_status_t* HYMT_CALL hymt_generate_options_create(hymt_generate_options_t** out);
HYMT_API void HYMT_CALL hymt_generate_options_release(hymt_generate_options_t* object);
HYMT_API void HYMT_CALL hymt_generate_options_set_max_new_tokens(hymt_generate_options_t* options,
                                                                 int32_t value);
HYMT_API void HYMT_CALL hymt_generate_options_set_temperature(hymt_generate_options_t* options,
                                                              float value);

/* Per-call execution controls. Options borrow cancel, callback and user_data
 * until replaced or cleared. Pass NULL as cancel or callback to clear that
 * setting; user_data is ignored when callback is NULL. Prefer separate run
 * options per call when using per-call callbacks or cancellation handles. */
HYMT_API hymt_status_t* HYMT_CALL hymt_run_options_create(hymt_run_options_t** out);
HYMT_API void HYMT_CALL hymt_run_options_release(hymt_run_options_t* object);
HYMT_API void HYMT_CALL hymt_run_options_set_cancel(hymt_run_options_t* options,
                                                    const hymt_cancel_t* cancel);
HYMT_API void HYMT_CALL hymt_run_options_set_stream(hymt_run_options_t* options,
                                                    hymt_stream_cb callback, void* user_data);

/* One-shot cooperative cancellation. Requests are thread-safe and idempotent.
 * A signal affects all calls sharing it, including subsequent calls. */
HYMT_API hymt_status_t* HYMT_CALL hymt_cancel_create(hymt_cancel_t** out);
HYMT_API void HYMT_CALL hymt_cancel_release(hymt_cancel_t* object);
HYMT_API void HYMT_CALL hymt_cancel_request(hymt_cancel_t* cancel);

/* Load a UTF-8 path with optional options. */
HYMT_API hymt_status_t* HYMT_CALL hymt_engine_load(const char* path,
                                                   const hymt_engine_options_t* options,
                                                   hymt_engine_t** out);
/* Effective prompt + output token limit after model clamping. NULL returns 0. */
HYMT_API int32_t HYMT_CALL hymt_engine_max_context(const hymt_engine_t* engine);
HYMT_API void HYMT_CALL hymt_engine_release(hymt_engine_t* engine);

/* NULL options select defaults with no cancellation signal or streaming.
 * text, target_lang (language name or code, e.g. "English", "Chinese", "zh")
 * and prompt must be nonempty byte spans. Cancellation succeeds with a
 * partial result, which can include tokens generated ahead of callback
 * delivery. All results contain only newly generated UTF-8 text. Generate
 * recognizes special token markers and applies no chat or translation
 * template. */
HYMT_API hymt_status_t* HYMT_CALL hymt_translate(
    const hymt_engine_t* engine, const char* text, size_t text_len, const char* target_lang,
    size_t target_lang_len, const hymt_generate_options_t* gen_options,
    const hymt_run_options_t* run_options, hymt_result_t** out);
HYMT_API hymt_status_t* HYMT_CALL hymt_generate(
    const hymt_engine_t* engine, const char* prompt, size_t prompt_len,
    const hymt_generate_options_t* gen_options, const hymt_run_options_t* run_options,
    hymt_result_t** out);

/* Results outlive the engine. Text is borrowed until release, always
 * non-NULL and NUL-terminated (empty text returns "" and zero length);
 * pass out_len to preserve any embedded NUL bytes. NULL results return "",
 * 0 tokens, 0.0 ms and HYMT_FINISH_UNKNOWN. Prompt tokens include template
 * markers. Generated tokens exclude the stop token. */
HYMT_API void HYMT_CALL hymt_result_release(hymt_result_t* result);
HYMT_API const char* HYMT_CALL hymt_result_text(const hymt_result_t* result, size_t* out_len);
HYMT_API int32_t HYMT_CALL hymt_result_prompt_tokens(const hymt_result_t* result);
HYMT_API int32_t HYMT_CALL hymt_result_generated_tokens(const hymt_result_t* result);
/* Prefill counts uncached prompt tokens through first logits. Decode counts
 * subsequent forward steps, including a step that predicts a stop token.
 * Times are per-request wall times after admission, including shared batch
 * work. Concurrent intervals can overlap; do not sum per-request rates to
 * measure throughput. With no decode steps, decode_ms is zero. */
HYMT_API int32_t HYMT_CALL hymt_result_prefill_tokens(const hymt_result_t* result);
HYMT_API int32_t HYMT_CALL hymt_result_decode_steps(const hymt_result_t* result);
HYMT_API double HYMT_CALL hymt_result_prefill_ms(const hymt_result_t* result);
HYMT_API double HYMT_CALL hymt_result_decode_ms(const hymt_result_t* result);
HYMT_API hymt_finish_reason_t HYMT_CALL hymt_result_finish_reason(const hymt_result_t* result);

#ifdef __cplusplus
}
#endif
#endif /* HYMT_H */
