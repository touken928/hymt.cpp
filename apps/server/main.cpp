#include "hymt.h"
#include "web_ui.h"

#define CPPHTTPLIB_NO_EXCEPTIONS
#include "httplib.h"
#define JSON_NOEXCEPTION
#include "json.hpp"

#include <atomic>
#include <charconv>
#include <chrono>
#include <cmath>
#include <csignal>
#include <ctime>
#include <iostream>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <thread>
#include <utility>

#ifdef _WIN32
#include <shellapi.h>
#include <vector>
#endif

namespace {
using json = nlohmann::json;
using httplib::Request;
using httplib::Response;
using Clock = std::chrono::steady_clock;
std::atomic<bool> stopping{false};

template <auto Release>
struct Deleter {
  template <typename T>
  void operator()(T* ptr) const noexcept {
    Release(ptr);
  }
};

template <typename T, auto Release>
using Handle = std::unique_ptr<T, Deleter<Release>>;

using Status = Handle<hymt_status_t, hymt_status_release>;
using Result = Handle<hymt_result_t, hymt_result_release>;

template <typename T, typename Factory>
Status Create(T& handle, Factory create) {
  typename T::element_type* ptr = nullptr;
  Status status(create(&ptr));
  handle.reset(ptr);
  return status;
}

struct ServerContext {
  Handle<hymt_engine_t, hymt_engine_release> engine;
  Handle<hymt_cancel_t, hymt_cancel_release> shutdown;
  std::string model_id;
  std::atomic<uint64_t> next_chat_id{0};
};

enum class Mode { Translate, Chat };

struct Inference {
  Mode mode = Mode::Translate;
  std::string input, target;
  Handle<hymt_generate_options_t, hymt_generate_options_release> options;
  Handle<hymt_run_options_t, hymt_run_options_release> run;

  Status Execute(const hymt_engine_t* engine, Result& result) const {
    hymt_result_t* out = nullptr;
    Status status(
        mode == Mode::Chat
            ? hymt_generate(engine, input.data(), input.size(), options.get(), run.get(), &out)
            : hymt_translate(engine, input.data(), input.size(), target.data(), target.size(),
                             options.get(), run.get(), &out));
    result.reset(out);
    return status;
  }
};

std::string Dump(const json& value) {
  return value.dump(-1, ' ', false, json::error_handler_t::replace);
}

void Reply(Response& res, const json& body, int status = 200) {
  res.status = status;
  res.set_content(Dump(body), "application/json; charset=utf-8");
}

void Error(Response& res, const std::string& message, int status = 400) {
  Reply(res, {{"error", {{"message", message}, {"type", "invalid_request_error"}}}}, status);
}

std::string Field(const json& obj, const char* key, const char* fallback = "") {
  auto it = obj.find(key);
  return it != obj.end() && it->is_string() ? it->get<std::string>() : fallback;
}

std::string ChatPrompt(const json& messages) {
  std::string prompt = "<｜hy_begin▁of▁sentence｜>";
  for (const auto& msg : messages) {
    const auto role = Field(msg, "role");
    const auto content = Field(msg, "content");
    if (&msg == &messages.front() && role == "system")
      prompt += content + "<｜hy_place▁holder▁no▁3｜>";
    else if (role == "user")
      prompt += "<｜hy_User｜>" + content;
    else if (role == "assistant")
      prompt += "<｜hy_Assistant｜>" + content + "<｜hy_place▁holder▁no▁2｜>";
  }
  return prompt + "<｜hy_Assistant｜>";
}

void AddMetrics(json& body, const hymt_result_t* out, Clock::time_point start) {
  const int prompt = hymt_result_prompt_tokens(out), generated = hymt_result_generated_tokens(out);
  const int tokens = hymt_result_prefill_tokens(out), steps = hymt_result_decode_steps(out);
  const double prefill = hymt_result_prefill_ms(out), decode = hymt_result_decode_ms(out);
  const std::chrono::duration<double, std::milli> elapsed = Clock::now() - start;
  body["usage"] = {{"prompt_tokens", prompt},
                   {"completion_tokens", generated},
                   {"total_tokens", prompt + generated}};
  body["timings"] = {{"prefill_tokens", tokens},
                     {"decode_steps", steps},
                     {"prefill_ms", prefill},
                     {"decode_ms", decode},
                     {"prefill_tok_per_sec", prefill > 0 ? tokens * 1000.0 / prefill : 0},
                     {"decode_tok_per_sec", decode > 0 ? steps * 1000.0 / decode : 0},
                     {"total_ms", elapsed.count()}};
}

struct Completion {
  Inference inference;
  bool stream = false;
  json chat;

  json Choice(json delta, json reason = nullptr) const {
    auto body = chat;
    body["choices"] = json::array({{{"index", 0},
                                    {stream ? "delta" : "message", std::move(delta)},
                                    {"finish_reason", std::move(reason)}}});
    return body;
  }

  json ResponseBody(const hymt_result_t* out, Clock::time_point start) const {
    const char* finish = hymt_result_finish_reason(out) == HYMT_FINISH_LENGTH ? "length" : "stop";
    std::string text;
    if (!stream) {
      size_t len;
      const char* data = hymt_result_text(out, &len);
      text.assign(data, len);
    }
    json body;
    if (inference.mode == Mode::Chat) {
      body = Choice(
          stream ? json::object() : json{{"role", "assistant"}, {"content", std::move(text)}},
          finish);
    } else {
      body = stream ? json{{"done", true}} : json{{"translation", std::move(text)}};
      body["finish_reason"] = finish;
    }
    AddMetrics(body, out, start);
    return body;
  }
};

struct EventStream {
  const Completion& call;
  httplib::DataSink& sink;

  bool Send(const json& value) const {
    const auto data = "data: " + Dump(value) + "\n\n";
    return sink.is_writable() && sink.write(data.data(), data.size());
  }

  static int32_t HYMT_CALL Chunk(const char* data, size_t len, void* user) {
    auto& self = *static_cast<EventStream*>(user);
    std::string piece(data, len);
    return self.Send(self.call.inference.mode == Mode::Translate
                         ? json{{"delta", piece}}
                         : self.call.Choice({{"content", piece}}));
  }

  bool Write(const hymt_engine_t* engine) {
    if (call.inference.mode == Mode::Chat && !Send(call.Choice({{"role", "assistant"}})))
      return false;
    hymt_run_options_set_stream(call.inference.run.get(), Chunk, this);
    const auto start = Clock::now();
    Result result;
    if (auto status = call.inference.Execute(engine, result)) {
      if (!Send({{"error", {{"message", hymt_status_message(status.get())}}}})) return false;
    } else if (hymt_result_finish_reason(result.get()) != HYMT_FINISH_CANCELLED) {
      if (!Send(call.ResponseBody(result.get(), start))) return false;
    }
    if (!sink.write("data: [DONE]\n\n", 14)) return false;
    sink.done();
    return true;
  }
};

const char* ParseRequest(const std::string& payload, ServerContext& ctx, Completion& call) {
  auto& inference = call.inference;
  bool deep = false;
  auto body = json::parse(
      payload,
      [&](int depth, json::parse_event_t, json&) {
        if (depth > 64) deep = true;
        return !deep;
      },
      false);
  if (deep || !body.is_object()) return "Invalid JSON request body";
  call.stream = body["stream"] == true;
  if (inference.mode == Mode::Chat) {
    const auto& messages = body["messages"];
    if (!messages.is_array() || messages.empty())
      return "Missing required field: messages (non-empty array)";
    inference.input = ChatPrompt(messages);
    call.chat = {{"id", "chatcmpl-hymt-" + std::to_string(++ctx.next_chat_id)},
                 {"object", call.stream ? "chat.completion.chunk" : "chat.completion"},
                 {"created", std::time(nullptr)},
                 {"model", ctx.model_id}};
  } else {
    inference.input = Field(body, "text");
    inference.target = Field(body, "target_lang", "English");
    if (inference.input.empty()) return "Missing required field: text";
    if (inference.target.empty()) return "Invalid target_lang";
  }

  if (const auto& value = body["max_tokens"]; !value.is_null()) {
    if (!value.is_number()) return "Invalid max_tokens";
    const double n = value.get<double>();
    if (n < -1 || n > INT32_MAX || n != std::trunc(n)) return "Invalid max_tokens";
    hymt_generate_options_set_max_new_tokens(inference.options.get(), static_cast<int32_t>(n));
  }
  if (const auto& value = body["temperature"]; !value.is_null()) {
    if (!value.is_number()) return "Invalid temperature";
    const double t = value.get<double>();
    if (t < 0 || t > std::numeric_limits<float>::max() ||
        (t > 0 && !std::isfinite(1.0f / static_cast<float>(t))))
      return "Invalid temperature";
    hymt_generate_options_set_temperature(inference.options.get(), static_cast<float>(t));
  }

  return nullptr;
}

void HandleInference(ServerContext& ctx, Mode mode, const Request& req, Response& res) {
  Completion call;
  auto& inference = call.inference;
  inference.mode = mode;
  if (auto status = Create(inference.options, hymt_generate_options_create))
    return Error(res, hymt_status_message(status.get()), 500);
  if (const auto* error = ParseRequest(req.body, ctx, call)) return Error(res, error);
  if (auto status = Create(inference.run, hymt_run_options_create))
    return Error(res, hymt_status_message(status.get()), 500);
  hymt_run_options_set_cancel(inference.run.get(), ctx.shutdown.get());
  if (call.stream) {
    res.set_header("Cache-Control", "no-cache");
    res.set_chunked_content_provider(
        "text/event-stream; charset=utf-8",
        [engine = ctx.engine.get(), call = std::make_shared<Completion>(std::move(call))](
            size_t, httplib::DataSink& sink) { return EventStream{*call, sink}.Write(engine); });
    return;
  }

  const auto start = Clock::now();
  Result result;
  if (auto status = inference.Execute(ctx.engine.get(), result))
    return Error(res, hymt_status_message(status.get()),
                 hymt_status_code(status.get()) == HYMT_ERR_INVALID_ARG ? 400 : 500);
  if (hymt_result_finish_reason(result.get()) == HYMT_FINISH_CANCELLED) return;
  Reply(res, call.ResponseBody(result.get(), start));
}

void Routes(httplib::Server& server, ServerContext& ctx) {
  server.set_default_headers({{"Access-Control-Allow-Origin", "*"},
                              {"Access-Control-Allow-Methods", "GET, POST, OPTIONS"},
                              {"Access-Control-Allow-Headers", "Content-Type, Authorization"}});
  server.Options(".*", [](const Request&, Response& res) { res.status = 204; });
  server.Get(R"(/(index\.html)?)", [](const Request&, Response& res) {
    res.set_header("Cache-Control", "no-cache");
    res.set_content(kWebUiHtml, "text/html; charset=utf-8");
  });
  server.Get("/health", [&](const Request&, Response& res) {
    Reply(res, {{"status", "ok"},
                {"model", ctx.model_id},
                {"version", hymt_version()},
                {"max_context", hymt_engine_max_context(ctx.engine.get())},
                {"simd", hymt_simd_target()}});
  });
  server.Get("/v1/models", [&](const Request&, Response& res) {
    json model = {{"id", ctx.model_id}, {"object", "model"}, {"owned_by", "tencent-hunyuan"}};
    Reply(res, {{"object", "list"}, {"data", json::array({model})}});
  });

  server.Post("/v1/translate", [&](const Request& req, Response& res) {
    HandleInference(ctx, Mode::Translate, req, res);
  });
  server.Post("/v1/chat/completions", [&](const Request& req, Response& res) {
    HandleInference(ctx, Mode::Chat, req, res);
  });
  server.set_error_handler([](const Request& req, Response& res) {
    if (res.status == 404) Error(res, "Unknown endpoint: " + req.path, 404);
  });
}

void PrintUsage(std::string_view prog) {
  std::cerr << "Usage: " << prog << " -m <model.gguf> [options]\n"
            << "Options:\n"
            << "  -m, --model <path>     Path to Hy-MT GGUF model (required)\n"
            << "  --host <ip>            Bind host address (default: 127.0.0.1)\n"
            << "  --port <N>             Listen port (default: 8080)\n"
            << "  -j, --threads <N>      CPU inference threads (default: auto)\n"
            << "  --ctx <N>              Max context length per request\n";
}

std::string ExtractModelId(const std::string& path) {
  size_t sep = path.find_last_of("/\\");
  std::string name = (sep == std::string::npos) ? path : path.substr(sep + 1);
  if (name.size() > 5 && name.substr(name.size() - 5) == ".gguf") {
    name.resize(name.size() - 5);
  }
  return name.empty() ? "hy-mt" : name;
}

struct Config {
  std::string model_path;
  std::string host = "127.0.0.1";
  int port = 8080;
  int threads = 0;
  int context = 0;
};

enum class ParseResult { Ok, Help, Error };

template <typename Args>
ParseResult ParseArgs(int argc, const Args& argv, Config& config) {
  for (int i = 1; i < argc; i += 2) {
    const std::string_view arg = argv[i];
    if (arg == "-h" || arg == "--help") {
      PrintUsage(argv[0]);
      return ParseResult::Help;
    }
    if (i + 1 == argc || std::string_view(argv[i + 1]).empty()) {
      std::cerr << "Expected a value for " << arg << "\n";
      return ParseResult::Error;
    }
    const std::string_view value = argv[i + 1];
    if (arg == "-m" || arg == "--model") {
      config.model_path = value;
    } else if (arg == "--host") {
      config.host = value;
    } else {
      int n = 0;
      const auto end = value.data() + value.size();
      const auto [ptr, ec] = std::from_chars(value.data(), end, n);
      const bool valid = ec == std::errc{} && ptr == end && n >= 0;
      if (valid && arg == "--port" && n > 0 && n <= 65535) {
        config.port = n;
      } else if (valid && (arg == "-j" || arg == "--threads")) {
        config.threads = n;
      } else if (valid && arg == "--ctx") {
        config.context = n;
      } else {
        std::cerr << "Unknown option or invalid value for " << arg << "\n";
        return ParseResult::Error;
      }
    }
  }

  if (config.model_path.empty()) {
    PrintUsage(argv[0]);
    return ParseResult::Error;
  }

  return ParseResult::Ok;
}

Status Initialize(const Config& config, ServerContext& ctx) {
  Handle<hymt_engine_options_t, hymt_engine_options_release> options;
  if (auto status = Create(options, hymt_engine_options_create)) return status;
  hymt_engine_options_set_num_threads(options.get(), config.threads);
  hymt_engine_options_set_max_context(options.get(), config.context);
  hymt_engine_t* engine = nullptr;
  Status status(hymt_engine_load(config.model_path.c_str(), options.get(), &engine));
  ctx.engine.reset(engine);
  if (status) return status;
  ctx.model_id = ExtractModelId(config.model_path);
  return Create(ctx.shutdown, hymt_cancel_create);
}

int Serve(ServerContext& ctx, const std::string& host, int port) {
  httplib::Server server;
  // 8 permanent workers, up to 32 active and 32 queued connections.
  server.new_task_queue = [] { return new httplib::ThreadPool(8, 32, 32); };
  server.set_keep_alive_max_count(1);
  server.set_read_timeout(15).set_write_timeout(30).set_payload_max_length(4 * 1024 * 1024);
  Routes(server, ctx);
  if (!server.bind_to_port(host, port)) {
    std::cerr << "Failed to bind " << host << ":" << port << "\n";
    return 1;
  }
#ifndef _WIN32
  std::signal(SIGPIPE, SIG_IGN);
#endif
  std::signal(SIGINT, [](int) { stopping = true; });
  std::signal(SIGTERM, [](int) { stopping = true; });
  std::cerr << "[hymt_server] Loaded " << ctx.model_id << " | simd=" << hymt_simd_target()
            << "\n[hymt_server] Web UI: http://" << host << ":" << port << "/\n";
  std::thread shutdown([&] {
    while (!stopping) std::this_thread::sleep_for(std::chrono::milliseconds(50));
    hymt_cancel_request(ctx.shutdown.get());
    server.stop();
  });
  const bool ok = server.listen_after_bind();
  stopping = true;
  shutdown.join();
  return ok ? 0 : 1;
}

template <typename Args>
int Run(int argc, const Args& argv) {
  Config config;
  const auto parsed = ParseArgs(argc, argv, config);
  if (parsed != ParseResult::Ok) return parsed == ParseResult::Help ? 0 : 1;
  ServerContext ctx;
  if (auto status = Initialize(config, ctx)) {
    std::cerr << hymt_status_message(status.get()) << "\n";
    return 1;
  }
  return Serve(ctx, config.host, config.port);
}

}  // namespace

#ifdef _WIN32
int main() {
  SetConsoleOutputCP(CP_UTF8);
  int argc;
  auto wide = CommandLineToArgvW(GetCommandLineW(), &argc);
  if (!wide) return 1;
  std::vector<std::string> argv(argc);
  for (int i = 0; i < argc; ++i) {
    const int size = WideCharToMultiByte(CP_UTF8, 0, wide[i], -1, nullptr, 0, nullptr, nullptr);
    argv[i].resize(size);
    if (!size ||
        !WideCharToMultiByte(CP_UTF8, 0, wide[i], -1, argv[i].data(), size, nullptr, nullptr)) {
      LocalFree(wide);
      return 1;
    }
    argv[i].pop_back();
  }
  LocalFree(wide);
  return Run(argc, argv);
}
#else
int main(int argc, char** argv) { return Run(argc, argv); }
#endif
