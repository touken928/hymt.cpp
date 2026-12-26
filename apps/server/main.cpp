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
#include <vector>

#ifdef _WIN32
#include <shellapi.h>
#endif

namespace {
using json = nlohmann::json;
using httplib::Request;
using httplib::Response;
using Clock = std::chrono::steady_clock;
std::atomic<bool> stopping{false};

struct ServerContext {
  hymt_engine_t* engine = nullptr;
  hymt_cancel_t* shutdown = nullptr;
  std::string model_id;
  std::atomic<uint64_t> next_chat_id{0};


  ~ServerContext() {
    hymt_cancel_release(shutdown);
    hymt_engine_release(engine);
  }
};

int StartupError(hymt_status_t* status) {
  std::cerr << hymt_status_message(status) << "\n";
  hymt_status_release(status);
  return 1;
}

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

struct Inference {
  ServerContext& ctx;
  std::string input, target;
  json chat;
  hymt_generate_options_t* options = nullptr;
  hymt_run_options_t* run = nullptr;
  httplib::DataSink* sink = nullptr;

  explicit Inference(ServerContext& ctx) : ctx(ctx) {}
  ~Inference() {
    hymt_run_options_release(run);
    hymt_generate_options_release(options);
  }

  json Choice(json delta, json reason = nullptr) const {
    auto body = chat;
    body["choices"] = json::array({{{"index", 0},
                                    {sink ? "delta" : "message", std::move(delta)},
                                    {"finish_reason", std::move(reason)}}});
    return body;
  }

  bool Send(const json& value) const {
    const auto data = "data: " + Dump(value) + "\n\n";
    return sink->is_writable() && sink->write(data.data(), data.size());
  }

  static int32_t HYMT_CALL Chunk(const char* data, size_t len, void* user) {
    auto& self = *static_cast<Inference*>(user);
    std::string piece(data, len);
    return self.Send(self.chat.is_null() ? json{{"delta", piece}}
                                         : self.Choice({{"content", piece}}));
  }

  void Execute(Response* res) {
    if (sink) {
      if (!chat.is_null() && !Send(Choice({{"role", "assistant"}}))) return;
      hymt_run_options_set_stream(run, Chunk, this);
    }
    const auto start = Clock::now();
    hymt_result_t* out = nullptr;
    auto* status = chat.is_null()
                       ? hymt_translate(ctx.engine, input.data(), input.size(), target.data(),
                                        target.size(), options, run, &out)
                       : hymt_generate(ctx.engine, input.data(), input.size(), options, run, &out);
    if (status) {
      if (sink)
        Send({{"error", {{"message", hymt_status_message(status)}}}});
      else
        Error(*res, hymt_status_message(status),
              hymt_status_code(status) == HYMT_ERR_INVALID_ARG ? 400 : 500);
      hymt_status_release(status);
      return;
    }
    std::unique_ptr<hymt_result_t, decltype(&hymt_result_release)> result(out, hymt_result_release);
    const auto reason = hymt_result_finish_reason(out);
    if (reason == HYMT_FINISH_CANCELLED) return;
    const char* finish = reason == HYMT_FINISH_LENGTH ? "length" : "stop";
    size_t len;
    const char* data = hymt_result_text(out, &len);
    json body;
    if (chat.is_null()) {
      body = sink ? json{{"done", true}} : json{{"translation", std::string(data, len)}};
      body["finish_reason"] = finish;
    } else {
      body = Choice(
          sink ? json::object() : json{{"role", "assistant"}, {"content", std::string(data, len)}},
          finish);
    }
    const int prompt = hymt_result_prompt_tokens(out),
              generated = hymt_result_generated_tokens(out);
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
    if (sink)
      Send(body);
    else
      Reply(*res, body);
  }
};

void HandleInference(ServerContext& ctx, const Request& req, Response& res) {
  bool deep = false;
  auto body = json::parse(
      req.body,
      [&](int depth, json::parse_event_t, json&) {
        if (depth > 64) deep = true;
        return !deep;
      },
      false);
  if (deep || !body.is_object()) return Error(res, "Invalid JSON request body");
  auto call = std::make_shared<Inference>(ctx);
  const bool stream = body["stream"] == true;
  if (req.path == "/v1/chat/completions") {
    const auto& messages = body["messages"];
    if (!messages.is_array() || messages.empty())
      return Error(res, "Missing required field: messages (non-empty array)");
    call->input = ChatPrompt(messages);
    call->chat = {{"id", "chatcmpl-hymt-" + std::to_string(++ctx.next_chat_id)},
                  {"object", stream ? "chat.completion.chunk" : "chat.completion"},
                  {"created", std::time(nullptr)},
                  {"model", ctx.model_id}};
  } else {
    call->input = Field(body, "text");
    call->target = Field(body, "target_lang", "English");
    if (call->input.empty()) return Error(res, "Missing required field: text");
    if (call->target.empty()) return Error(res, "Invalid target_lang");
  }

  auto* status = hymt_generate_options_create(&call->options);
  if (!status) status = hymt_run_options_create(&call->run);
  if (status) {
    Error(res, hymt_status_message(status), 500);
    hymt_status_release(status);
    return;
  }
  hymt_run_options_set_cancel(call->run, ctx.shutdown);
  if (const auto& value = body["max_tokens"]; !value.is_null()) {
    if (!value.is_number()) return Error(res, "Invalid max_tokens");
    const double n = value.get<double>();
    if (n < -1 || n > INT32_MAX || n != std::trunc(n)) return Error(res, "Invalid max_tokens");
    hymt_generate_options_set_max_new_tokens(call->options, static_cast<int32_t>(n));
  }
  if (const auto& value = body["temperature"]; !value.is_null()) {
    if (!value.is_number()) return Error(res, "Invalid temperature");
    const double t = value.get<double>();
    if (t < 0 || t > std::numeric_limits<float>::max() ||
        (t > 0 && !std::isfinite(1.0f / static_cast<float>(t))))
      return Error(res, "Invalid temperature");
    hymt_generate_options_set_temperature(call->options, static_cast<float>(t));
  }
  if (!stream) return call->Execute(&res);
  res.set_header("Cache-Control", "no-cache");
  res.set_chunked_content_provider("text/event-stream; charset=utf-8",
                                   [call](size_t, httplib::DataSink& sink) {
                                     call->sink = &sink;
                                     call->Execute(nullptr);
                                     if (!sink.write("data: [DONE]\n\n", 14)) return false;
                                     sink.done();
                                     return true;
                                   });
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
                {"max_context", hymt_engine_max_context(ctx.engine)},
                {"simd", hymt_runtime_backend()}});
  });
  server.Get("/v1/models", [&](const Request&, Response& res) {
    json model = {{"id", ctx.model_id}, {"object", "model"}, {"owned_by", "tencent-hunyuan"}};
    Reply(res, {{"object", "list"}, {"data", json::array({model})}});
  });
  server.Post("/v1/(translate|chat/completions)",
              [&](const Request& req, Response& res) { HandleInference(ctx, req, res); });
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
#else
int main(int argc, char** argv) {
#endif
  std::string model_path;
  std::string host = "127.0.0.1";
  int port = 8080;
  hymt_engine_options_t* options = nullptr;
  if (auto* error = hymt_engine_options_create(&options)) return StartupError(error);
  std::unique_ptr<hymt_engine_options_t, decltype(&hymt_engine_options_release)> owned_options(
      options, hymt_engine_options_release);

  for (int i = 1; i < argc; i += 2) {
    const std::string_view arg = argv[i];
    if (arg == "-h" || arg == "--help") {
      PrintUsage(argv[0]);
      return 0;
    }
    if (i + 1 == argc || std::string_view(argv[i + 1]).empty()) {
      std::cerr << "Expected a value for " << arg << "\n";
      return 1;
    }
    const std::string_view value = argv[i + 1];
    if (arg == "-m" || arg == "--model") {
      model_path = value;
    } else if (arg == "--host") {
      host = value;
    } else {
      int n = 0;
      const auto end = value.data() + value.size();
      const auto [ptr, ec] = std::from_chars(value.data(), end, n);
      const bool valid = ec == std::errc{} && ptr == end && n >= 0;
      if (valid && arg == "--port" && n > 0 && n <= 65535) {
        port = n;
      } else if (valid && (arg == "-j" || arg == "--threads")) {
        hymt_engine_options_set_num_threads(options, n);
      } else if (valid && arg == "--ctx") {
        hymt_engine_options_set_max_context(options, n);
      } else {
        std::cerr << "Unknown option or invalid value for " << arg << "\n";
        return 1;
      }
    }
  }

  if (model_path.empty()) {
    PrintUsage(argv[0]);
    return 1;
  }

  ServerContext ctx;
  if (auto* error = hymt_engine_load(model_path.c_str(), options, &ctx.engine))
    return StartupError(error);
  owned_options.reset();
  if (auto* error = hymt_cancel_create(&ctx.shutdown)) return StartupError(error);
  ctx.model_id = ExtractModelId(model_path);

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
  std::cerr << "[hymt_server] Loaded " << ctx.model_id << " | simd=" << hymt_runtime_backend()
            << "\n[hymt_server] Web UI: http://" << host << ":" << port << "/\n";
  std::thread shutdown([&] {
    while (!stopping) std::this_thread::sleep_for(std::chrono::milliseconds(50));
    hymt_cancel_request(ctx.shutdown);
    server.stop();
  });
  const bool ok = server.listen_after_bind();
  stopping = true;
  shutdown.join();
  return ok ? 0 : 1;
}
