#include "hymt.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace hymt_json {

enum class Type { Null, Bool, Number, String, Array, Object };

struct Value {
  Type type = Type::Null;
  bool b = false;
  double num = 0.0;
  std::string str;
  std::vector<Value> arr;
  std::map<std::string, Value> obj;

  bool is_bool() const { return type == Type::Bool; }
  bool is_number() const { return type == Type::Number; }
  bool is_string() const { return type == Type::String; }
  bool is_array() const { return type == Type::Array; }
  bool is_object() const { return type == Type::Object; }

  const Value* Find(const std::string& key) const {
    if (type != Type::Object) return nullptr;
    auto it = obj.find(key);
    return it == obj.end() ? nullptr : &it->second;
  }

  std::string_view GetString(const std::string& key, std::string_view def = {}) const {
    const Value* v = Find(key);
    return (v && v->is_string()) ? v->str : def;
  }

  bool GetBool(const std::string& key) const {
    const Value* v = Find(key);
    return v && v->is_bool() && v->b;
  }
};

class Parser {
 public:
  explicit Parser(std::string_view text) : s_(text.data()), len_(text.size()) {}

  bool Parse(Value& out) {
    // Strip optional UTF-8 BOM (common on Windows PowerShell pipes)
    if (len_ >= 3 && static_cast<unsigned char>(s_[0]) == 0xEF &&
        static_cast<unsigned char>(s_[1]) == 0xBB &&
        static_cast<unsigned char>(s_[2]) == 0xBF) {
      pos_ = 3;
    }
    SkipWs();
    if (!ParseValue(out, 0)) return false;
    SkipWs();
    return pos_ == len_;
  }

 private:
  static constexpr int kMaxDepth = 64;

  void SkipWs() {
    while (pos_ < len_ && (s_[pos_] == ' ' || s_[pos_] == '\t' || s_[pos_] == '\r' || s_[pos_] == '\n')) {
      ++pos_;
    }
  }

  bool Match(const char* lit) {
    size_t i = 0;
    while (lit[i] != '\0') {
      if (pos_ + i >= len_ || s_[pos_ + i] != lit[i]) return false;
      ++i;
    }
    pos_ += i;
    return true;
  }

  static void AppendUtf8(std::string& out, uint32_t cp) {
    if (cp < 0x80) {
      out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
      out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
      out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
      out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
      out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
      out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
  }

  bool ParseHex4(uint32_t& out) {
    if (pos_ + 4 > len_) return false;
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) {
      char c = s_[pos_++];
      v <<= 4;
      if (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
      else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(c - 'a' + 10);
      else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(c - 'A' + 10);
      else return false;
    }
    out = v;
    return true;
  }

  bool ParseString(std::string& out) {
    if (pos_ >= len_ || s_[pos_] != '"') return false;
    ++pos_;
    out.clear();
    while (pos_ < len_) {
      char c = s_[pos_++];
      if (c == '"') return true;
      if (static_cast<unsigned char>(c) < 0x20) return false;
      if (c == '\\') {
        if (pos_ >= len_) return false;
        char e = s_[pos_++];
        switch (e) {
          case '"': out.push_back('"'); break;
          case '\\': out.push_back('\\'); break;
          case '/': out.push_back('/'); break;
          case 'b': out.push_back('\b'); break;
          case 'f': out.push_back('\f'); break;
          case 'n': out.push_back('\n'); break;
          case 'r': out.push_back('\r'); break;
          case 't': out.push_back('\t'); break;
          case 'u': {
            uint32_t cp = 0;
            if (!ParseHex4(cp)) return false;
            if (cp >= 0xD800 && cp <= 0xDBFF && pos_ + 6 <= len_ &&
                s_[pos_] == '\\' && s_[pos_ + 1] == 'u') {
              pos_ += 2;
              uint32_t lo = 0;
              if (!ParseHex4(lo) || lo < 0xDC00 || lo > 0xDFFF) return false;
              cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
            }
            if (cp >= 0xD800 && cp <= 0xDFFF) return false;
            AppendUtf8(out, cp);
            break;
          }
          default:
            return false;
        }
      } else {
        out.push_back(c);
      }
    }
    return false;
  }

  bool ParseNumber(double& out) {
    size_t start = pos_;
    if (pos_ < len_ && s_[pos_] == '-') ++pos_;
    if (pos_ >= len_ || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) return false;
    if (s_[pos_] == '0') {
      ++pos_;
    } else {
      while (pos_ < len_ && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
    }
    if (pos_ < len_ && s_[pos_] == '.') {
      ++pos_;
      if (pos_ >= len_ || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) return false;
      while (pos_ < len_ && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
    }
    if (pos_ < len_ && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
      ++pos_;
      if (pos_ < len_ && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
      if (pos_ >= len_ || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) return false;
      while (pos_ < len_ && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
    }
    std::string tmp(s_ + start, pos_ - start);
    char* endp = nullptr;
    out = std::strtod(tmp.c_str(), &endp);
    return endp == tmp.c_str() + tmp.size() && std::isfinite(out);
  }

  bool ParseValue(Value& out, int depth) {
    if (depth > kMaxDepth) return false;
    SkipWs();
    if (pos_ >= len_) return false;
    char c = s_[pos_];
    if (c == 'n') {
      if (!Match("null")) return false;
      out = Value{};
      return true;
    }
    if (c == 't') {
      if (!Match("true")) return false;
      out = Value{};
      out.type = Type::Bool;
      out.b = true;
      return true;
    }
    if (c == 'f') {
      if (!Match("false")) return false;
      out = Value{};
      out.type = Type::Bool;
      out.b = false;
      return true;
    }
    if (c == '"') {
      out = Value{};
      out.type = Type::String;
      return ParseString(out.str);
    }
    if (c == '[') {
      ++pos_;
      out = Value{};
      out.type = Type::Array;
      SkipWs();
      if (pos_ < len_ && s_[pos_] == ']') { ++pos_; return true; }
      while (true) {
        Value elem;
        if (!ParseValue(elem, depth + 1)) return false;
        out.arr.push_back(std::move(elem));
        SkipWs();
        if (pos_ >= len_) return false;
        if (s_[pos_] == ']') { ++pos_; return true; }
        if (s_[pos_] != ',') return false;
        ++pos_;
      }
    }
    if (c == '{') {
      ++pos_;
      out = Value{};
      out.type = Type::Object;
      SkipWs();
      if (pos_ < len_ && s_[pos_] == '}') { ++pos_; return true; }
      while (true) {
        SkipWs();
        std::string key;
        if (!ParseString(key)) return false;
        SkipWs();
        if (pos_ >= len_ || s_[pos_] != ':') return false;
        ++pos_;
        Value val;
        if (!ParseValue(val, depth + 1)) return false;
        out.obj[std::move(key)] = std::move(val);
        SkipWs();
        if (pos_ >= len_) return false;
        if (s_[pos_] == '}') { ++pos_; return true; }
        if (s_[pos_] != ',') return false;
        ++pos_;
      }
    }
    if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
      out = Value{};
      out.type = Type::Number;
      return ParseNumber(out.num);
    }
    return false;
  }

  const char* s_;
  size_t len_;
  size_t pos_ = 0;
};

inline std::string Quote(std::string_view s) {
  std::string out;
  out.reserve(s.size() + 8);
  out.push_back('"');
  for (unsigned char c : s) {
    switch (c) {
      case '"': out.append("\\\""); break;
      case '\\': out.append("\\\\"); break;
      case '\b': out.append("\\b"); break;
      case '\f': out.append("\\f"); break;
      case '\n': out.append("\\n"); break;
      case '\r': out.append("\\r"); break;
      case '\t': out.append("\\t"); break;
      default:
        if (c < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
          out.append(buf);
        } else {
          out.push_back(static_cast<char>(c));
        }
        break;
    }
  }
  out.push_back('"');
  return out;
}

}  // namespace hymt_json

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <shellapi.h>
using SocketFd = SOCKET;
static constexpr SocketFd kInvalidSocket = INVALID_SOCKET;
static void CloseSocket(SocketFd fd) {
  if (fd != kInvalidSocket) closesocket(fd);
}
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
using SocketFd = int;
static constexpr SocketFd kInvalidSocket = -1;
static void CloseSocket(SocketFd fd) {
  if (fd >= 0) ::close(fd);
}
#endif

#include "web_ui.h"

namespace {

constexpr size_t kMaxClients = 64;
constexpr int kMaxInferences = 32;

bool SetTimeout(SocketFd fd, int option, int seconds) {
#ifdef _WIN32
  const DWORD timeout = seconds * 1000;
#else
  const timeval timeout{seconds, 0};
#endif
  return ::setsockopt(fd, SOL_SOCKET, option, reinterpret_cast<const char*>(&timeout),
                      sizeof(timeout)) == 0;
}

std::atomic<SocketFd> g_listen_fd{kInvalidSocket};

void HandleSignal(int) {
  const SocketFd fd = g_listen_fd.exchange(kInvalidSocket);
  if (fd == kInvalidSocket) return;
#ifndef _WIN32
  // Wake accept even if another thread received the signal.
  ::shutdown(fd, SHUT_RDWR);
#endif
  CloseSocket(fd);
}

bool SendAll(SocketFd fd, std::string_view bytes) {
  while (!bytes.empty()) {
    auto n = ::send(fd, bytes.data(), static_cast<int>(bytes.size()), 0);
    if (n <= 0) return false;
    bytes.remove_prefix(static_cast<size_t>(n));
  }
  return true;
}

constexpr char kCors[] =
    "Access-Control-Allow-Origin: *\r\n"
    "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
    "Access-Control-Allow-Headers: Content-Type, Authorization\r\n";

void SendBusy(SocketFd fd) {
  SendAll(fd, std::string("HTTP/1.1 503 Service Unavailable\r\nRetry-After: 1\r\n") +
                  kCors + "Content-Length: 0\r\nConnection: close\r\n\r\n");
}

void SendJsonResponse(SocketFd fd, int status, const char* status_text, std::string_view body) {
  std::ostringstream header;
  header << "HTTP/1.1 " << status << " " << status_text << "\r\n"
         << "Content-Type: application/json; charset=utf-8\r\n"
         << "Content-Length: " << body.size() << "\r\n"
         << kCors << "Connection: close\r\n\r\n";
  if (SendAll(fd, header.str())) SendAll(fd, body);
}

void SendError(SocketFd fd, int status, const char* status_text, std::string_view msg) {
  std::string body = "{\"error\":{\"message\":" + hymt_json::Quote(msg) +
                     ",\"type\":\"invalid_request_error\"}}";
  SendJsonResponse(fd, status, status_text, body);
}

bool SendSseHeaders(SocketFd fd) {
  return SendAll(fd, std::string("HTTP/1.1 200 OK\r\n"
                                 "Content-Type: text/event-stream; charset=utf-8\r\n"
                                 "Cache-Control: no-cache\r\n") +
                         kCors + "Connection: close\r\n\r\n");
}

bool SendSseData(SocketFd fd, const std::string& payload) {
  return SendAll(fd, "data: " + payload + "\n\n");
}

struct HttpRequest {
  std::string method;
  std::string path;
  std::string body;
};

bool ReadHttpRequest(SocketFd fd, HttpRequest& req) {
  constexpr size_t kMaxHeaderBytes = 64 * 1024;
  constexpr size_t kMaxBodyBytes = 4 * 1024 * 1024;
  std::string buf;
  auto receive = [&] {
    char tmp[4096];
    auto n = ::recv(fd, tmp, sizeof(tmp), 0);
    if (n <= 0) return false;
    buf.append(tmp, static_cast<size_t>(n));
    return buf.size() <= kMaxBodyBytes + kMaxHeaderBytes;
  };

  size_t end;
  while ((end = buf.find("\r\n\r\n")) == std::string::npos) {
    if (buf.size() > kMaxHeaderBytes || !receive()) return false;
  }
  if (end > kMaxHeaderBytes) return false;

  std::istringstream headers(buf.substr(0, end));
  std::string line;
  if (!std::getline(headers, line)) return false;
  std::istringstream request_line(line);
  if (!(request_line >> req.method >> req.path)) return false;
  if (auto q = req.path.find('?'); q != std::string::npos) req.path.resize(q);

  auto parse_size = [](std::string_view text, int base, size_t& size) {
    const char* last = text.data() + text.size();
    const auto [ptr, ec] = std::from_chars(text.data(), last, size, base);
    return ec == std::errc{} && ptr == last;
  };

  size_t length = 0;
  bool has_length = false, chunked = false, expect_continue = false;
  while (std::getline(headers, line)) {
    const size_t colon = line.find(':');
    if (colon == std::string::npos) return false;
    for (char& c : line) {
      if (c >= 'A' && c <= 'Z') c += 'a' - 'A';
    }
    std::string_view key(line.data(), colon);
    std::string_view value(line);
    value.remove_prefix(colon + 1);
    while (!value.empty() && (value.front() == ' ' || value.front() == '\t'))
      value.remove_prefix(1);
    while (!value.empty() && (value.back() == ' ' || value.back() == '\t' || value.back() == '\r'))
      value.remove_suffix(1);
    if (key == "content-length") {
      if (has_length || !parse_size(value, 10, length) || length > kMaxBodyBytes) return false;
      has_length = true;
    } else if (key == "transfer-encoding") {
      if (chunked || value != "chunked") return false;
      chunked = true;
    } else if (key == "expect") {
      expect_continue = value == "100-continue";
    }
  }
  if (chunked && has_length) return false;
  if (expect_continue && !SendAll(fd, "HTTP/1.1 100 Continue\r\n\r\n")) return false;

  buf.erase(0, end + 4);
  if (!chunked) {
    while (buf.size() < length) {
      if (!receive()) return false;
    }
    buf.resize(length);
    req.body = std::move(buf);
    return true;
  }

  for (size_t cursor = 0;;) {
    while ((end = buf.find("\r\n", cursor)) == std::string::npos) {
      if (buf.size() - cursor > kMaxHeaderBytes || !receive()) return false;
    }
    const std::string_view size_line(buf.data() + cursor, end - cursor);
    size_t chunk;
    if (!parse_size(size_line.substr(0, size_line.find(';')), 16, chunk)) return false;
    if (!chunk) return true;
    if (chunk > kMaxBodyBytes - req.body.size()) return false;
    cursor = end + 2;
    while (buf.size() - cursor < chunk + 2) {
      if (!receive()) return false;
    }
    if (buf.compare(cursor + chunk, 2, "\r\n") != 0) return false;
    req.body.append(buf, cursor, chunk);
    cursor += chunk + 2;
  }
}

struct ServerContext {
  hymt_engine_t* engine = nullptr;
  hymt_cancel_t* shutdown = nullptr;
  std::string model_id;
  std::atomic<uint64_t> req_counter{0};
  std::atomic<int> inferences{0};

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

struct Stream {
  SocketFd fd;
  std::string_view chat_prefix;
};

int32_t HYMT_CALL SendChunk(const char* data, size_t len, void* user) {
  const auto& stream = *static_cast<Stream*>(user);
  const auto piece = hymt_json::Quote({data, len});
  if (stream.chat_prefix.empty()) return SendSseData(stream.fd, "{\"delta\":" + piece + "}");
  return SendSseData(stream.fd, std::string(stream.chat_prefix) + "\"delta\":{\"content\":" +
                                piece + "},\"finish_reason\":null}]}");
}

void SendInferenceError(SocketFd fd, bool stream, hymt_status_t* status) {
  const char* message = hymt_status_message(status);
  if (stream) {
    SendSseData(fd, "{\"error\":{\"message\":" + hymt_json::Quote(message) + "}}");
    SendSseData(fd, "[DONE]");
  } else {
    const bool invalid = hymt_status_code(status) == HYMT_ERR_INVALID_ARG;
    SendError(fd, invalid ? 400 : 500, invalid ? "Bad Request" : "Internal Server Error", message);
  }
  hymt_status_release(status);
}

std::string FormatUsageJson(const hymt_result_t* output) {
  const int prompt = hymt_result_prompt_tokens(output);
  const int generated = hymt_result_generated_tokens(output);
  std::ostringstream oss;
  oss << "{\"prompt_tokens\":" << prompt << ",\"completion_tokens\":" << generated
      << ",\"total_tokens\":" << (prompt + generated) << "}";
  return oss.str();
}

using Clock = std::chrono::steady_clock;

std::string FormatTimingsJson(const hymt_result_t* output, Clock::time_point start) {
  const double prefill_ms = hymt_result_prefill_ms(output);
  const double decode_ms = hymt_result_decode_ms(output);
  const double prefill_tps =
      prefill_ms > 0.0 ? hymt_result_prefill_tokens(output) * 1000.0 / prefill_ms : 0.0;
  const double decode_tps =
      decode_ms > 0.0 ? hymt_result_decode_steps(output) * 1000.0 / decode_ms : 0.0;
  const std::chrono::duration<double, std::milli> elapsed = Clock::now() - start;
  char buf[352];
  std::snprintf(buf, sizeof(buf),
                "{\"prefill_tokens\":%d,\"decode_steps\":%d,\"prefill_ms\":%.2f,\"decode_ms\":%.2f,"
                "\"prefill_tok_per_sec\":%.2f,\"decode_tok_per_sec\":%.2f,\"total_ms\":%.2f}",
                hymt_result_prefill_tokens(output), hymt_result_decode_steps(output),
                prefill_ms, decode_ms, prefill_tps, decode_tps, elapsed.count());
  return std::string(buf);
}

// Format OpenAI messages[] array using exact Hy-MT chat_template
std::string FormatOpenAiMessages(const std::vector<hymt_json::Value>& messages) {
  std::string prompt;
  prompt.append("<｜hy_begin▁of▁sentence｜>");
  size_t idx = 0;
  if (!messages.empty() && messages[0].GetString("role") == "system") {
    prompt.append(messages[0].GetString("content"));
    prompt.append("<｜hy_place▁holder▁no▁3｜>");
    idx = 1;
  }
  for (; idx < messages.size(); ++idx) {
    const auto role = messages[idx].GetString("role");
    const auto content = messages[idx].GetString("content");
    if (role == "user") {
      prompt.append("<｜hy_User｜>");
      prompt.append(content);
    } else if (role == "assistant") {
      prompt.append("<｜hy_Assistant｜>");
      prompt.append(content);
      prompt.append("<｜hy_place▁holder▁no▁2｜>");
    }
  }
  prompt.append("<｜hy_Assistant｜>");
  return prompt;
}

void HandleInference(SocketFd fd, ServerContext& ctx, const hymt_json::Value& req, bool chat) {
  using hymt_json::Quote;
  const bool stream = req.GetBool("stream");
  std::unique_ptr<hymt_generate_options_t, decltype(&hymt_generate_options_release)>
      owned_options(nullptr, hymt_generate_options_release);
  auto get_options = [&]() -> hymt_generate_options_t* {
    if (!owned_options) {
      hymt_generate_options_t* raw = nullptr;
      if (auto* error = hymt_generate_options_create(&raw)) {
        SendInferenceError(fd, false, error);
        return nullptr;
      }
      owned_options.reset(raw);
    }
    return owned_options.get();
  };
  if (const auto* v = req.Find("max_tokens"); v && v->type != hymt_json::Type::Null) {
    if (!v->is_number() || v->num < -1 || v->num > INT32_MAX || v->num != std::trunc(v->num))
      return SendError(fd, 400, "Bad Request", "Invalid max_tokens");
    auto* options = get_options();
    if (!options) return;
    hymt_generate_options_set_max_new_tokens(options, static_cast<int32_t>(v->num));
  }
  if (const auto* v = req.Find("temperature"); v && v->type != hymt_json::Type::Null) {
    const float t = v->is_number() ? static_cast<float>(v->num) : -1.0f;
    if (!v->is_number() || v->num < 0 || v->num > std::numeric_limits<float>::max() ||
        (t > 0 && !std::isfinite(1.0f / t)))
      return SendError(fd, 400, "Bad Request", "Invalid temperature");
    auto* options = get_options();
    if (!options) return;
    hymt_generate_options_set_temperature(options, t);
  }

  std::string prompt, chat_prefix;
  std::string_view input, target;
  if (chat) {
    const auto* messages = req.Find("messages");
    if (!messages || !messages->is_array() || messages->arr.empty())
      return SendError(fd, 400, "Bad Request",
                       "Missing required field: messages (non-empty array)");
    prompt = FormatOpenAiMessages(messages->arr);
    input = prompt;
    chat_prefix = "{\"id\":\"chatcmpl-hymt-" + std::to_string(++ctx.req_counter) +
                  "\",\"object\":\"chat.completion" + (stream ? ".chunk" : "") +
                  "\",\"created\":" + std::to_string(std::time(nullptr)) +
                  ",\"model\":" + Quote(ctx.model_id) + ",\"choices\":[{\"index\":0,";
  } else {
    input = req.GetString("text");
    if (input.empty()) return SendError(fd, 400, "Bad Request", "Missing required field: text");
    target = req.GetString("target_lang", "English");
    if (target.empty()) return SendError(fd, 400, "Bad Request", "Invalid target_lang");
  }

  hymt_run_options_t* run_options = nullptr;
  if (auto* error = hymt_run_options_create(&run_options))
    return SendInferenceError(fd, false, error);
  std::unique_ptr<hymt_run_options_t, decltype(&hymt_run_options_release)>
      owned_run_options(run_options, hymt_run_options_release);

  if (stream) {
    if (!SendSseHeaders(fd)) return;
    if (chat &&
        !SendSseData(fd,
                     chat_prefix + "\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}"))
      return;
  }

  Stream sink{fd, chat_prefix};
  hymt_run_options_set_cancel(run_options, ctx.shutdown);
  if (stream) hymt_run_options_set_stream(run_options, SendChunk, &sink);
  hymt_result_t* result = nullptr;
  const auto start = Clock::now();
  auto* status = chat
      ? hymt_generate(ctx.engine, input.data(), input.size(), owned_options.get(), run_options,
                      &result)
      : hymt_translate(ctx.engine, input.data(), input.size(), target.data(), target.size(),
                       owned_options.get(), run_options, &result);
  if (status) return SendInferenceError(fd, stream, status);
  std::unique_ptr<hymt_result_t, decltype(&hymt_result_release)> owned_result(result, hymt_result_release);
  const auto reason = hymt_result_finish_reason(result);
  if (reason == HYMT_FINISH_CANCELLED) return;
  size_t len = 0;
  const char* data = hymt_result_text(result, &len);
  const std::string_view text(data, len);

  std::string body;
  if (chat) {
    body = chat_prefix +
           (stream ? "\"delta\":{}"
                   : "\"message\":{\"role\":\"assistant\",\"content\":" + Quote(text) + "}");
  } else {
    body = stream ? "{\"done\":true" : "{\"translation\":" + Quote(text);
  }
  body += ",\"finish_reason\":" + Quote(reason == HYMT_FINISH_LENGTH ? "length" : "stop");
  if (chat) body += "}]";
  body += ",\"usage\":" + FormatUsageJson(result) +
          ",\"timings\":" + FormatTimingsJson(result, start) + "}";
  if (!stream) return SendJsonResponse(fd, 200, "OK", body);
  if (SendSseData(fd, body)) SendSseData(fd, "[DONE]");
}

void HandleClient(SocketFd fd, ServerContext& ctx) {
  HttpRequest req;
  if (!ReadHttpRequest(fd, req)) return;

  if (req.method == "OPTIONS") {
    SendAll(fd, std::string("HTTP/1.1 204 No Content\r\n") + kCors + "Connection: close\r\n\r\n");
    return;
  }

  if (req.method == "GET" && (req.path == "/" || req.path == "/index.html")) {
    static const std::string header =
        "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: " +
        std::to_string(sizeof(kWebUiHtml) - 1) +
        "\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
    if (SendAll(fd, header)) SendAll(fd, kWebUiHtml);
    return;
  }

  if (req.method == "GET" && req.path == "/health") {
    std::string body = "{\"status\":\"ok\",\"model\":" + hymt_json::Quote(ctx.model_id) +
                       ",\"version\":" + hymt_json::Quote(hymt_version()) +
                       ",\"max_context\":" + std::to_string(hymt_engine_max_context(ctx.engine)) +
                       ",\"simd\":" + hymt_json::Quote(hymt_runtime_backend()) + "}";
    SendJsonResponse(fd, 200, "OK", body);
    return;
  }

  if (req.method == "GET" && req.path == "/v1/models") {
    std::string body = "{\"object\":\"list\",\"data\":[{\"id\":" + hymt_json::Quote(ctx.model_id) +
                       ",\"object\":\"model\",\"owned_by\":\"tencent-hunyuan\"}]}";
    SendJsonResponse(fd, 200, "OK", body);
    return;
  }

  if (req.method == "POST" && (req.path == "/v1/translate" || req.path == "/v1/chat/completions")) {
    if (ctx.inferences.fetch_add(1) >= kMaxInferences) {
      --ctx.inferences;
      return SendBusy(fd);
    }
    struct ReleaseSlot {
      ServerContext& ctx;
      ~ReleaseSlot() { --ctx.inferences; }
    } slot{ctx};
    hymt_json::Value jreq;
    if (!hymt_json::Parser(req.body).Parse(jreq) || !jreq.is_object()) {
      SendError(fd, 400, "Bad Request", "Invalid JSON request body");
      return;
    }
    return HandleInference(fd, ctx, jreq, req.path == "/v1/chat/completions");
  }

  SendError(fd, 404, "Not Found", "Unknown endpoint: " + req.path);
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
    if (!size || !WideCharToMultiByte(CP_UTF8, 0, wide[i], -1, argv[i].data(), size, nullptr, nullptr)) {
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
  std::unique_ptr<hymt_engine_options_t, decltype(&hymt_engine_options_release)>
      owned_options(options, hymt_engine_options_release);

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
      char* end;
      errno = 0;
      const long n = std::strtol(value.data(), &end, 10);
      const bool valid = !errno && end == value.data() + value.size() && n >= 0 && n <= INT32_MAX;
      if (valid && arg == "--port" && n > 0 && n <= 65535) {
        port = static_cast<int>(n);
      } else if (valid && (arg == "-j" || arg == "--threads")) {
        hymt_engine_options_set_num_threads(options, static_cast<int32_t>(n));
      } else if (valid && arg == "--ctx") {
        hymt_engine_options_set_max_context(options, static_cast<int32_t>(n));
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

#ifdef _WIN32
  WSADATA wsa{};
  if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
    std::cerr << "WSAStartup failed\n";
    return 1;
  }
#endif

  SocketFd lfd = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
  if (lfd == kInvalidSocket) {
    std::cerr << "Failed to create socket\n";
    return 1;
  }

  int reuse = 1;
  ::setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&reuse), sizeof(reuse));

  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(static_cast<uint16_t>(port));
  if (::inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) {
    std::cerr << "Invalid bind host IP: " << host << "\n";
    CloseSocket(lfd);
    return 1;
  }

  if (::bind(lfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
    std::cerr << "Failed to bind " << host << ":" << port << "\n";
    CloseSocket(lfd);
    return 1;
  }

  if (::listen(lfd, 64) != 0) {
    std::cerr << "Failed to listen on socket\n";
    CloseSocket(lfd);
    return 1;
  }

  g_listen_fd.store(lfd);
#ifndef _WIN32
  std::signal(SIGPIPE, SIG_IGN);
#endif
  std::signal(SIGINT, HandleSignal);
  std::signal(SIGTERM, HandleSignal);

  std::fprintf(stderr,
               "[hymt_server] Loaded %s | simd=%s\n"
               "[hymt_server] Web UI:    http://%s:%d/\n"
               "[hymt_server] Endpoints: GET /, GET /health, GET /v1/models, POST /v1/translate, POST /v1/chat/completions\n",
               ctx.model_id.c_str(), hymt_runtime_backend(), host.c_str(), port);
  std::fflush(stderr);

  // Register before launching so shutdown cannot miss a client borrowing ctx.
  std::mutex mu;
  std::condition_variable drained;
  std::set<SocketFd> clients;
  while (g_listen_fd.load() != kInvalidSocket) {
    SocketFd fd = ::accept(lfd, nullptr, nullptr);
    if (fd == kInvalidSocket) continue;
    if (!SetTimeout(fd, SO_RCVTIMEO, 15) || !SetTimeout(fd, SO_SNDTIMEO, 30)) {
      CloseSocket(fd);
      continue;
    }
    std::unique_lock guard(mu);
    if (clients.size() >= kMaxClients) {
      guard.unlock();
      SendBusy(fd);
      CloseSocket(fd);
      continue;
    }
    clients.insert(fd);
    guard.unlock();
    std::thread([&, fd] {
      HandleClient(fd, ctx);
      std::lock_guard lock(mu);
      CloseSocket(fd);
      clients.erase(fd);
      if (clients.empty()) drained.notify_one();
    }).detach();
  }

  hymt_cancel_request(ctx.shutdown);
  std::unique_lock lock(mu);
  for (SocketFd fd : clients) {
#ifdef _WIN32
    ::shutdown(fd, SD_BOTH);
#else
    ::shutdown(fd, SHUT_RDWR);
#endif
  }
  drained.wait(lock, [&] { return clients.empty(); });

#ifdef _WIN32
  WSACleanup();
#endif
  return 0;
}
