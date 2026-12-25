#include "hymt/hymt.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <shellapi.h>
#endif

static void print_usage(const char* prog) {
  const hymt_engine_options_t def = hymt_engine_options_default();
  fprintf(stderr,
          "Usage: %s -m <model.gguf> [options]\n"
          "Options:\n"
          "  -m, --model <path>     Path to Hy-MT GGUF model (required)\n"
          "  -t, --text <text>      Source text to translate\n"
          "  -l, --lang <lang>      Target language (default: English; e.g. Chinese, Japanese)\n"
          "  -p, --prompt <text>    Raw chat prompt (bypasses translate template)\n"
          "  -n, --max-tokens <N>   Max generated tokens (default: remaining context)\n"
          "  -j, --threads <N>      Number of CPU threads (default: auto)\n"
          "  --temp <F>             Sampling temperature (0.0 = greedy, default: 0.0)\n"
          "  --top-k <N>            Top-K sampling (default: 20)\n"
          "  --top-p <F>            Top-P nucleus sampling (default: 0.8)\n"
          "  --rep-penalty <F>      Repetition penalty (default: 1.05)\n"
          "  --ctx <N>              Max context length (default: %d)\n",
          prog, def.max_context);
}

static int stream_to_stdout(const char* chunk, size_t len, void* user_data) {
  (void)user_data;
  if (chunk && len > 0) {
    fwrite(chunk, 1, len, stdout);
    fflush(stdout);
  }
  return 1;
}

static const char* need_val(int argc, char** argv, int* idx, const char* name) {
  if (*idx + 1 >= argc) {
    fprintf(stderr, "Missing value for %s\n", name);
    exit(1);
  }
  *idx += 1;
  return argv[*idx];
}

int main(int argc, char** argv) {
  int utf8_argc = argc;
  char** utf8_argv = argv;
#ifdef _WIN32
  SetConsoleOutputCP(CP_UTF8);
  SetConsoleCP(CP_UTF8);
  int wargc = 0;
  LPWSTR* wargv = CommandLineToArgvW(GetCommandLineW(), &wargc);
  if (wargv && wargc > 0) {
    utf8_argv = (char**)calloc((size_t)wargc, sizeof(char*));
    if (utf8_argv) {
      utf8_argc = wargc;
      for (int i = 0; i < wargc; ++i) {
        int len = WideCharToMultiByte(CP_UTF8, 0, wargv[i], -1, NULL, 0, NULL, NULL);
        utf8_argv[i] = (char*)malloc(len > 0 ? (size_t)len : 1u);
        if (utf8_argv[i]) {
          if (len > 0) {
            WideCharToMultiByte(CP_UTF8, 0, wargv[i], -1, utf8_argv[i], len, NULL, NULL);
          } else {
            utf8_argv[i][0] = '\0';
          }
        }
      }
    } else {
      utf8_argv = argv;
    }
    LocalFree(wargv);
  }
#endif

  const char* model_path = NULL;
  const char* text = NULL;
  const char* lang = "English";
  const char* raw_prompt = NULL;
  hymt_engine_options_t eng_opts = hymt_engine_options_default();
  hymt_generate_options_t gen_opts = hymt_generate_options_default();
  int exit_code = 0;

  for (int i = 1; i < utf8_argc; ++i) {
    const char* arg = utf8_argv[i];
    if (strcmp(arg, "-m") == 0 || strcmp(arg, "--model") == 0) {
      model_path = need_val(utf8_argc, utf8_argv, &i, "-m");
    } else if (strcmp(arg, "-t") == 0 || strcmp(arg, "--text") == 0) {
      text = need_val(utf8_argc, utf8_argv, &i, "-t");
    } else if (strcmp(arg, "-l") == 0 || strcmp(arg, "--lang") == 0) {
      lang = need_val(utf8_argc, utf8_argv, &i, "-l");
    } else if (strcmp(arg, "-p") == 0 || strcmp(arg, "--prompt") == 0) {
      raw_prompt = need_val(utf8_argc, utf8_argv, &i, "-p");
    } else if (strcmp(arg, "-n") == 0 || strcmp(arg, "--max-tokens") == 0) {
      gen_opts.max_new_tokens = atoi(need_val(utf8_argc, utf8_argv, &i, "-n"));
    } else if (strcmp(arg, "-j") == 0 || strcmp(arg, "--threads") == 0) {
      eng_opts.num_threads = atoi(need_val(utf8_argc, utf8_argv, &i, "-j"));
    } else if (strcmp(arg, "--temp") == 0) {
      gen_opts.temperature = strtof(need_val(utf8_argc, utf8_argv, &i, "--temp"), NULL);
    } else if (strcmp(arg, "--top-k") == 0) {
      gen_opts.top_k = atoi(need_val(utf8_argc, utf8_argv, &i, "--top-k"));
    } else if (strcmp(arg, "--top-p") == 0) {
      gen_opts.top_p = strtof(need_val(utf8_argc, utf8_argv, &i, "--top-p"), NULL);
    } else if (strcmp(arg, "--rep-penalty") == 0) {
      gen_opts.repetition_penalty =
          strtof(need_val(utf8_argc, utf8_argv, &i, "--rep-penalty"), NULL);
    } else if (strcmp(arg, "--ctx") == 0) {
      eng_opts.max_context = atoi(need_val(utf8_argc, utf8_argv, &i, "--ctx"));
    } else if (strcmp(arg, "-h") == 0 || strcmp(arg, "--help") == 0) {
      print_usage(utf8_argv[0]);
      goto cleanup_args;
    } else {
      fprintf(stderr, "Unknown argument: %s\n", arg);
      print_usage(utf8_argv[0]);
      exit_code = 1;
      goto cleanup_args;
    }
  }

  if (!model_path || model_path[0] == '\0') {
    print_usage(utf8_argv[0]);
    exit_code = 1;
    goto cleanup_args;
  }

  hymt_engine_t* engine = NULL;
  hymt_status_t* st = hymt_engine_load(model_path, &eng_opts, &engine);
  if (st) {
    fprintf(stderr, "Failed to load model: %s\n", hymt_status_message(st));
    hymt_status_release(st);
    exit_code = 1;
    goto cleanup_args;
  }

  hymt_model_info_t info = HYMT_MODEL_INFO_INIT;
  st = hymt_engine_info(engine, &info);
  if (st) {
    fprintf(stderr, "Failed to query model info: %s\n", hymt_status_message(st));
    hymt_status_release(st);
    hymt_engine_destroy(engine);
    exit_code = 1;
    goto cleanup_args;
  }

  fprintf(stderr,
          "[hymt] Loaded %s (%s) | layers=%d dim=%d heads=%d/%d vocab=%d | SIMD=%s\n",
          info.name ? info.name : "", info.architecture ? info.architecture : "",
          info.num_layers, info.hidden_size, info.num_heads, info.num_kv_heads,
          info.vocab_size, info.simd_target ? info.simd_target : "");

  hymt_generate_stats_t stats = HYMT_GENERATE_STATS_INIT;
  if (raw_prompt && raw_prompt[0] != '\0') {
    st = hymt_chat(engine, raw_prompt, HYMT_NTS, NULL, 0, &gen_opts,
                   stream_to_stdout, NULL, NULL, &stats);
  } else {
    if (!text || text[0] == '\0') {
      text = "\xe4\xba\xba\xe5\xb7\xa5\xe6\x99\xba\xe8\x83\xbd\xe6\xad\xa3\xe5\x9c\xa8"
             "\xe6\xb7\xb1\xe5\x88\xbb\xe6\x94\xb9\xe5\x8f\x98\xe8\xbd\xaf\xe4\xbb\xb6"
             "\xe5\xbc\x80\xe5\x8f\x91\xe4\xb8\x8e\xe8\xb7\xa8\xe8\xaf\xad\xe8\xa8\x80"
             "\xe4\xba\xa4\xe6\xb5\x81\xe7\x9a\x84\xe6\x96\xb9\xe5\xbc\x8f\xe3\x80\x82";
    }
    st = hymt_translate(engine, text, HYMT_NTS, lang, HYMT_NTS, &gen_opts,
                        stream_to_stdout, NULL, NULL, &stats);
  }
  fputc('\n', stdout);
  fflush(stdout);

  if (st) {
    if (hymt_status_code(st) != HYMT_ERR_CANCELLED) {
      fprintf(stderr, "Generation failed: %s\n", hymt_status_message(st));
      exit_code = 1;
    }
    hymt_status_release(st);
  }

  const double prefill_tps =
      stats.prefill_ms > 0.0 ? (stats.prompt_tokens * 1000.0 / stats.prefill_ms) : 0.0;
  const double decode_tps =
      stats.decode_ms > 0.0 ? (stats.generated_tokens * 1000.0 / stats.decode_ms) : 0.0;
  fprintf(stderr,
          "[hymt] prefill: %d tok in %.1f ms (%.1f tok/s) | decode: %d tok in %.1f ms (%.1f tok/s)\n",
          stats.prompt_tokens, stats.prefill_ms, prefill_tps,
          stats.generated_tokens, stats.decode_ms, decode_tps);

  hymt_engine_destroy(engine);

cleanup_args:
#ifdef _WIN32
  if (utf8_argv != argv) {
    for (int i = 0; i < utf8_argc; ++i) free(utf8_argv[i]);
    free(utf8_argv);
  }
#endif
  return exit_code;
}
