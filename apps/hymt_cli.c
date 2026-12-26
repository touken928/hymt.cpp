#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include "hymt/hymt.h"

#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <shellapi.h>
#else
#include <time.h>
#endif

static double monotonic_ms(void) {
#ifdef _WIN32
  return (double)GetTickCount64();
#else
  struct timespec now;
  clock_gettime(CLOCK_MONOTONIC, &now);
  return now.tv_sec * 1000.0 + now.tv_nsec / 1e6;
#endif
}

static const char usage[] =
    "Usage: hymt_cli -m MODEL -t TEXT [-l LANGUAGE] [options]\n"
    "  -m, --model PATH     GGUF model file\n"
    "  -t, --text TEXT      UTF-8 text to translate\n"
    "  -l, --lang LANGUAGE  Target language (default: English)\n"
    "  -j, --threads N      CPU threads (0: auto)\n"
    "      --ctx N          Context limit in tokens\n"
    "  -n, --max-tokens N   Output limit (-1: remaining context)\n"
    "      --temp F         Temperature (0: greedy)\n"
    "  -h, --help           Show this help\n";

static int32_t HYMT_CALL write_chunk(const char* data, size_t len, void* user) {
  (void)user;
  return fwrite(data, 1, len, stdout) == len && fflush(stdout) == 0;
}

static int set_number(const char* arg, const char* value, hymt_engine_options_t* engine,
                      hymt_generate_options_t* gen) {
  char* end;
  errno = 0;
  if (!strcmp(arg, "--temp")) {
    const float f = strtof(value, &end);
    if (errno || *end || !isfinite(f) || f < 0) return 0;
    hymt_generate_options_set_temperature(gen, f);
    return 1;
  }

  const long value_int = strtol(value, &end, 10);
  if (errno || end == value || *end || value_int < -1 || value_int > INT32_MAX) return 0;
  const int32_t n = (int32_t)value_int;
  if (!strcmp(arg, "-n") || !strcmp(arg, "--max-tokens"))
    hymt_generate_options_set_max_new_tokens(gen, n);
  else if (n < 0)
    return 0;
  else if (!strcmp(arg, "-j") || !strcmp(arg, "--threads"))
    hymt_engine_options_set_num_threads(engine, n);
  else if (!strcmp(arg, "--ctx"))
    hymt_engine_options_set_max_context(engine, n);
  else
    return 0;
  return 1;
}

static int run(int argc, char** argv) {
  const char* model = NULL;
  const char* text = NULL;
  const char* lang = "English";
  hymt_engine_options_t* engine_opts = NULL;
  hymt_generate_options_t* gen_opts = NULL;
  hymt_run_options_t* run_opts = NULL;
  hymt_engine_t* engine = NULL;
  hymt_result_t* result = NULL;
  int rc = EXIT_FAILURE;
  hymt_status_t* status = hymt_engine_options_create(&engine_opts);
  if (!status) status = hymt_generate_options_create(&gen_opts);
  if (!status) status = hymt_run_options_create(&run_opts);
  if (status) goto done;

  for (int i = 1; i < argc; i += 2) {
    const char* arg = argv[i];
    if (!strcmp(arg, "-h") || !strcmp(arg, "--help")) {
      fputs(usage, stdout);
      rc = EXIT_SUCCESS;
      goto done;
    }
    if (i + 1 == argc || !*argv[i + 1]) {
      fprintf(stderr, "Expected a value for %s\n", arg);
      goto done;
    }
    const char* value = argv[i + 1];
    if (!strcmp(arg, "-m") || !strcmp(arg, "--model")) {
      model = value;
    } else if (!strcmp(arg, "-t") || !strcmp(arg, "--text")) {
      text = value;
    } else if (!strcmp(arg, "-l") || !strcmp(arg, "--lang")) {
      lang = value;
    } else if (!set_number(arg, value, engine_opts, gen_opts)) {
      fprintf(stderr, "Unknown option or invalid value for %s\n", arg);
      goto done;
    }
  }

  if (!model || !text) {
    fputs(usage, stderr);
    goto done;
  }

  status = hymt_engine_load(model, engine_opts, &engine);
  if (status) goto done;
  hymt_run_options_set_stream(run_opts, write_chunk, NULL);
  const double start = monotonic_ms();
  status = hymt_translate(engine, text, strlen(text), lang, strlen(lang), gen_opts, run_opts,
                          &result);
  if (status) goto done;
  if (ferror(stdout) || putchar('\n') == EOF || fflush(stdout) != 0) {
    fputs("Failed to write translation\n", stderr);
    goto done;
  }
  fprintf(stderr, "[hymt] simd=%s | input=%d tokens | output=%d tokens | total=%.1f ms\n",
          hymt_runtime_backend(), hymt_result_prompt_tokens(result), hymt_result_generated_tokens(result),
          monotonic_ms() - start);
  rc = EXIT_SUCCESS;

done:
  if (status) fprintf(stderr, "[hymt] %s\n", hymt_status_message(status));
  hymt_status_release(status);
  hymt_result_release(result);
  hymt_engine_release(engine);
  hymt_run_options_release(run_opts);
  hymt_generate_options_release(gen_opts);
  hymt_engine_options_release(engine_opts);
  return rc;
}

#ifdef _WIN32
int main(void) {
  int argc;
  wchar_t** wide = CommandLineToArgvW(GetCommandLineW(), &argc);
  if (!wide) return EXIT_FAILURE;
  char** argv = calloc((size_t)argc + 1, sizeof(*argv));
  int rc = EXIT_FAILURE;
  if (argv) {
    int i = 0;
    for (; i < argc; ++i) {
      int n = WideCharToMultiByte(CP_UTF8, 0, wide[i], -1, NULL, 0, NULL, NULL);
      if (!n || !(argv[i] = malloc((size_t)n))) break;
      if (!WideCharToMultiByte(CP_UTF8, 0, wide[i], -1, argv[i], n, NULL, NULL)) break;
    }
    if (i == argc) {
      SetConsoleOutputCP(CP_UTF8);
      rc = run(argc, argv);
    }
    for (i = 0; i < argc; ++i) free(argv[i]);
    free(argv);
  }
  LocalFree(wide);
  return rc;
}
#else
int main(int argc, char** argv) { return run(argc, argv); }
#endif
