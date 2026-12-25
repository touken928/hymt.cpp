#include "hymt/hymt.hpp"

#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <shellapi.h>
#endif

namespace {

void PrintUsage(const char* prog) {
  std::cerr << "Usage: " << prog << " -m <model.gguf> [options]\n"
            << "Options:\n"
            << "  -m, --model <path>     Path to Hy-MT GGUF model (required)\n"
            << "  -t, --text <text>      Source text to translate\n"
            << "  -l, --lang <lang>      Target language (default: English; e.g. Chinese, Japanese)\n"
            << "  -p, --prompt <text>    Raw chat prompt (bypasses translate template)\n"
            << "  -n, --max-tokens <N>   Max generated tokens (default: remaining context)\n"
            << "  -j, --threads <N>      Number of CPU threads (default: auto)\n"
            << "  --temp <F>             Sampling temperature (0.0 = greedy, default: 0.0)\n"
            << "  --top-k <N>            Top-K sampling (default: 20)\n"
            << "  --top-p <F>            Top-P nucleus sampling (default: 0.8)\n"
            << "  --rep-penalty <F>      Repetition penalty (default: 1.05)\n"
            << "  --ctx <N>              Max context length (default: "
            << hymt::EngineOptions{}.max_context << ")\n";
}

}  // namespace

int main(int argc, char** argv) {
  std::vector<std::string> args;
#ifdef _WIN32
  SetConsoleOutputCP(CP_UTF8);
  SetConsoleCP(CP_UTF8);
  int wargc = 0;
  LPWSTR* wargv = CommandLineToArgvW(GetCommandLineW(), &wargc);
  if (wargv) {
    args.reserve(static_cast<size_t>(wargc));
    for (int i = 0; i < wargc; ++i) {
      int len = WideCharToMultiByte(CP_UTF8, 0, wargv[i], -1, nullptr, 0, nullptr, nullptr);
      std::string s(len > 0 ? static_cast<size_t>(len - 1) : 0, '\0');
      if (len > 1) WideCharToMultiByte(CP_UTF8, 0, wargv[i], -1, &s[0], len, nullptr, nullptr);
      args.push_back(std::move(s));
    }
    LocalFree(wargv);
  } else {
    for (int i = 0; i < argc; ++i) args.emplace_back(argv[i]);
  }
#else
  for (int i = 0; i < argc; ++i) args.emplace_back(argv[i]);
#endif

  std::string model_path;
  std::string text;
  std::string lang = "English";
  std::string raw_prompt;
  hymt::EngineOptions eng_opts;
  hymt::GenerateOptions gen_opts;

  for (size_t i = 1; i < args.size(); ++i) {
    const std::string& arg = args[i];
    auto need_val = [&](const char* name) -> const std::string& {
      if (i + 1 >= args.size()) {
        std::cerr << "Missing value for " << name << "\n";
        std::exit(1);
      }
      return args[++i];
    };
    if (arg == "-m" || arg == "--model") model_path = need_val("-m");
    else if (arg == "-t" || arg == "--text") text = need_val("-t");
    else if (arg == "-l" || arg == "--lang") lang = need_val("-l");
    else if (arg == "-p" || arg == "--prompt") raw_prompt = need_val("-p");
    else if (arg == "-n" || arg == "--max-tokens") gen_opts.max_new_tokens = std::atoi(need_val("-n").c_str());
    else if (arg == "-j" || arg == "--threads") eng_opts.num_threads = std::atoi(need_val("-j").c_str());
    else if (arg == "--temp") gen_opts.temperature = std::strtof(need_val("--temp").c_str(), nullptr);
    else if (arg == "--top-k") gen_opts.top_k = std::atoi(need_val("--top-k").c_str());
    else if (arg == "--top-p") gen_opts.top_p = std::strtof(need_val("--top-p").c_str(), nullptr);
    else if (arg == "--rep-penalty") gen_opts.repetition_penalty = std::strtof(need_val("--rep-penalty").c_str(), nullptr);
    else if (arg == "--ctx") eng_opts.max_context = std::atoi(need_val("--ctx").c_str());
    else if (arg == "-h" || arg == "--help") { PrintUsage(args[0].c_str()); return 0; }
    else {
      std::cerr << "Unknown argument: " << arg << "\n";
      PrintUsage(args[0].c_str());
      return 1;
    }
  }

  if (model_path.empty()) {
    PrintUsage(args[0].c_str());
    return 1;
  }

  hymt::Engine engine;
  if (auto st = hymt::Engine::Load(model_path, eng_opts, engine); !st.ok()) {
    std::cerr << "Failed to load model: " << st.message() << "\n";
    return 1;
  }

  hymt::ModelInfo info;
  engine.Info(info);
  std::fprintf(stderr,
               "[hymt] Loaded %.*s (%.*s) | layers=%d dim=%d heads=%d/%d vocab=%d | SIMD=%s\n",
               static_cast<int>(info.name.size()), info.name.data(),
               static_cast<int>(info.architecture.size()), info.architecture.data(),
               info.num_layers, info.hidden_size, info.num_heads, info.num_kv_heads,
               info.vocab_size, engine.SimdTargetName());

  auto stream_cb = [](std::string_view piece) -> bool {
    std::cout << piece << std::flush;
    return true;
  };

  hymt::GenerateStats stats;
  hymt::Status st = hymt::Status::Ok();
  if (!raw_prompt.empty()) {
    st = engine.ChatStream(raw_prompt, stream_cb, "", gen_opts, nullptr, &stats);
  } else {
    if (text.empty()) {
      text = "人工智能正在深刻改变软件开发与跨语言交流的方式。";
    }
    st = engine.TranslateStream(text, lang, stream_cb, gen_opts, nullptr, &stats);
  }
  std::cout << "\n";
  if (!st.ok() && st.code() != hymt::ErrorCode::Cancelled) {
    std::cerr << "Generation failed: " << st.message() << "\n";
    return 1;
  }

  std::fprintf(stderr,
               "[hymt] prefill: %d tok in %.1f ms (%.1f tok/s) | decode: %d tok in %.1f ms (%.1f tok/s)\n",
               stats.prompt_tokens, stats.prefill_ms, stats.prefill_tok_per_sec(),
               stats.generated_tokens, stats.decode_ms, stats.decode_tok_per_sec());
  return 0;
}
