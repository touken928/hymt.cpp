#include "hymt/engine.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <queue>
#include <sstream>
#include <string>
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

  std::string GetString(const std::string& key, const std::string& def = "") const {
    const Value* v = Find(key);
    return (v && v->is_string()) ? v->str : def;
  }

  bool GetBool(const std::string& key, bool def = false) const {
    const Value* v = Find(key);
    return (v && v->is_bool()) ? v->b : def;
  }

  double GetDouble(const std::string& key, double def = 0.0) const {
    const Value* v = Find(key);
    return (v && v->is_number()) ? v->num : def;
  }

  int GetInt(const std::string& key, int def = 0) const {
    const Value* v = Find(key);
    return (v && v->is_number()) ? static_cast<int>(v->num) : def;
  }
};

class Parser {
 public:
  Parser(const char* s, size_t len) : s_(s), len_(len) {}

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
    return endp != tmp.c_str();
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

inline bool Parse(const std::string& text, Value& out) {
  Parser p(text.data(), text.size());
  return p.Parse(out);
}

inline std::string Escape(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 8);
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
  return out;
}

inline std::string Quote(const std::string& s) {
  return "\"" + Escape(s) + "\"";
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
#include <unistd.h>
using SocketFd = int;
static constexpr SocketFd kInvalidSocket = -1;
static void CloseSocket(SocketFd fd) {
  if (fd >= 0) ::close(fd);
}
#endif

namespace {

std::atomic<bool> g_running{true};
std::atomic<SocketFd> g_listen_fd{kInvalidSocket};

void HandleSignal(int) {
  g_running.store(false);
  SocketFd fd = g_listen_fd.exchange(kInvalidSocket);
  if (fd != kInvalidSocket) CloseSocket(fd);
}

bool SendAll(SocketFd fd, const char* data, size_t len) {
  size_t sent = 0;
  while (sent < len) {
    int flags = 0;
#ifdef MSG_NOSIGNAL
    flags = MSG_NOSIGNAL;
#endif
    auto n = ::send(fd, data + sent, static_cast<int>(len - sent), flags);
    if (n <= 0) return false;
    sent += static_cast<size_t>(n);
  }
  return true;
}

bool SendStr(SocketFd fd, const std::string& s) {
  return SendAll(fd, s.data(), s.size());
}

void SendJsonResponse(SocketFd fd, int status, const char* status_text, const std::string& body) {
  std::ostringstream oss;
  oss << "HTTP/1.1 " << status << " " << status_text << "\r\n"
      << "Content-Type: application/json; charset=utf-8\r\n"
      << "Content-Length: " << body.size() << "\r\n"
      << "Access-Control-Allow-Origin: *\r\n"
      << "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
      << "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
      << "Connection: close\r\n\r\n"
      << body;
  SendStr(fd, oss.str());
}

// Embedded single-file minimal modern streaming translation UI (zero external dependencies).
// Split into adjacent raw string literals to stay well below MSVC's 16,380-byte literal limit.
constexpr const char kWebUiHtml[] =
R"HYMT_HTML(<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>hymt.cpp — Local Translation</title>
<style>
:root{
  --bg:#f8f9fb;--surface:#ffffff;--surface-2:#f1f3f6;--border:#e2e6ec;
  --text:#111827;--muted:#6b7280;--accent:#2563eb;--accent-hover:#1d4ed8;
  --danger:#dc2626;--ok:#16a34a;--shadow:0 1px 2px rgba(0,0,0,.04),0 8px 24px rgba(15,23,42,.05);
  --radius:14px;
}
:root[data-theme="dark"]{
  --bg:#0b0e14;--surface:#121722;--surface-2:#192030;--border:#242d3f;
  --text:#f3f4f6;--muted:#94a3b8;--accent:#3b82f6;--accent-hover:#60a5fa;
  --danger:#ef4444;--ok:#22c55e;--shadow:0 1px 2px rgba(0,0,0,.25),0 10px 30px rgba(0,0,0,.35);
}
*{box-sizing:border-box;margin:0;padding:0}
html,body{height:100%;overflow:hidden}
body{
  font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,"PingFang SC","Microsoft YaHei",sans-serif;
  background:var(--bg);color:var(--text);line-height:1.6;
  height:100dvh;overflow:hidden;
  display:flex;flex-direction:column;align-items:center;padding:20px 16px;
  transition:background .2s,color .2s;
}
.shell{width:100%;max-width:1080px;height:100%;min-height:0;display:flex;flex-direction:column;gap:14px;overflow:hidden}
header{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap;flex-shrink:0}
.brand{display:flex;align-items:center;gap:10px}
.logo{
  width:32px;height:32px;border-radius:9px;background:var(--accent);color:#fff;
  display:grid;place-items:center;font-weight:700;font-size:14px;letter-spacing:-.02em;
}
.title{font-size:17px;font-weight:650;letter-spacing:-.02em}
.subtitle{font-size:12px;color:var(--muted)}
.header-right{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
.pill{
  display:inline-flex;align-items:center;gap:6px;padding:5px 10px;border-radius:999px;
  background:var(--surface);border:1px solid var(--border);font-size:12px;color:var(--muted);
  font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;
}
.dot{width:7px;height:7px;border-radius:50%;background:var(--muted)}
.dot.ok{background:var(--ok)}
.dot.err{background:var(--danger)}
.icon-btn{
  border:1px solid var(--border);background:var(--surface);color:var(--text);
  border-radius:9px;padding:6px 10px;font-size:12px;cursor:pointer;
  display:inline-flex;align-items:center;gap:5px;transition:background .15s,border-color .15s;
}
.icon-btn:hover{background:var(--surface-2)}
.toolbar{
  display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap;flex-shrink:0;
  background:var(--surface);border:1px solid var(--border);border-radius:var(--radius);
  padding:10px 14px;box-shadow:var(--shadow);
}
.lang-group{display:flex;align-items:center;gap:6px;flex-wrap:wrap}
.lang-label{font-size:12px;color:var(--muted);margin-right:2px}
.lang-chip{
  border:1px solid var(--border);background:transparent;color:var(--text);
  border-radius:8px;padding:5px 10px;font-size:13px;cursor:pointer;transition:all .15s;
}
.lang-chip:hover{background:var(--surface-2)}
.lang-chip.active{background:var(--accent);border-color:var(--accent);color:#fff}
select.lang-select{
  border:1px solid var(--border);background:var(--surface-2);color:var(--text);
  border-radius:8px;padding:5px 10px;font-size:13px;outline:none;cursor:pointer;
}
.actions{display:flex;align-items:center;gap:8px}
.btn-primary{
  border:none;background:var(--accent);color:#fff;border-radius:9px;
  padding:7px 16px;font-size:13px;font-weight:600;cursor:pointer;
  display:inline-flex;align-items:center;gap:6px;transition:background .15s,opacity .15s;
}
.btn-primary:hover{background:var(--accent-hover)}
.btn-primary:disabled{opacity:.55;cursor:not-allowed}
.btn-stop{
  border:1px solid var(--danger);background:transparent;color:var(--danger);
  border-radius:9px;padding:6px 14px;font-size:13px;font-weight:600;cursor:pointer;display:none;
}
.btn-stop.show{display:inline-flex;align-items:center;gap:5px}
.grid{
  display:grid;grid-template-columns:1fr 1fr;grid-template-rows:minmax(0,1fr);
  gap:14px;flex:1;min-height:0;overflow:hidden;
}
@media(max-width:760px){.grid{grid-template-columns:1fr;grid-template-rows:minmax(0,1fr) minmax(0,1fr)}}
.card{
  background:var(--surface);border:1px solid var(--border);border-radius:var(--radius);
  box-shadow:var(--shadow);display:flex;flex-direction:column;min-height:0;overflow:hidden;
}
.card-head{
  display:flex;align-items:center;justify-content:space-between;flex-shrink:0;
  padding:10px 14px;border-bottom:1px solid var(--border);font-size:12px;color:var(--muted);
}
.card-tools{display:flex;align-items:center;gap:6px}
.mini-btn{
  border:none;background:transparent;color:var(--muted);font-size:12px;
  padding:3px 7px;border-radius:6px;cursor:pointer;transition:background .15s,color .15s;
}
.mini-btn:hover{background:var(--surface-2);color:var(--text)}
textarea{
  flex:1;width:100%;height:100%;min-height:0;border:none;outline:none;resize:none;
  background:transparent;color:var(--text);padding:16px;font:inherit;font-size:15px;line-height:1.7;
  overflow-y:auto;scrollbar-width:thin;scrollbar-color:var(--border) transparent;
}
textarea::placeholder{color:var(--muted);opacity:.7}
.output{
  flex:1;min-height:0;padding:16px;font-size:15px;line-height:1.7;
  white-space:pre-wrap;word-break:break-word;overflow-y:auto;
  scrollbar-width:thin;scrollbar-color:var(--border) transparent;
}
textarea::-webkit-scrollbar,.output::-webkit-scrollbar{width:6px}
textarea::-webkit-scrollbar-track,.output::-webkit-scrollbar-track{background:transparent}
textarea::-webkit-scrollbar-thumb,.output::-webkit-scrollbar-thumb{background:var(--border);border-radius:999px}
.output.empty{color:var(--muted);opacity:.65}
.cursor{
  display:inline-block;width:2px;height:1.05em;background:var(--accent);
  vertical-align:-.15em;margin-left:2px;animation:blink .9s steps(1) infinite;
}
@keyframes blink{50%{opacity:0}}
footer{
  display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap;flex-shrink:0;
  font-size:12px;color:var(--muted);padding:0 4px;
}
.stats{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}
.error{color:var(--danger)}
.kbd{
  font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:11px;
  padding:1px 5px;border-radius:5px;border:1px solid var(--border);background:var(--surface);
}
</style>
</head>
<body>
<div class="shell">
  <header>
    <div class="brand">
      <div class="logo">MT</div>
      <div>
        <div class="title">hymt.cpp</div>
        <div class="subtitle">Local Streaming Translation</div>
      </div>
    </div>
    <div class="header-right">
      <span class="pill"><span id="statusDot" class="dot"></span><span id="modelInfo">Connecting…</span></span>
      <button id="themeBtn" class="icon-btn" type="button" title="Toggle theme">Theme</button>
    </div>
  </header>

  <div class="toolbar">
    <div class="lang-group">
      <span class="lang-label">Target</span>
      <button class="lang-chip active" data-lang="English" type="button">English</button>
      <button class="lang-chip" data-lang="Chinese" type="button">中文</button>
      <button class="lang-chip" data-lang="Japanese" type="button">日本語</button>
      <button class="lang-chip" data-lang="Korean" type="button">한국어</button>
      <select id="langSelect" class="lang-select" aria-label="More languages">
        <option value="English" selected>English</option>
        <option value="Chinese">Chinese (中文)</option>
        <option value="Traditional Chinese">Traditional Chinese (繁體)</option>
        <option value="Japanese">Japanese (日本語)</option>
        <option value="Korean">Korean (한국어)</option>
        <option value="French">French (Français)</option>
        <option value="German">German (Deutsch)</option>
        <option value="Spanish">Spanish (Español)</option>
        <option value="Portuguese">Portuguese (Português)</option>
        <option value="Russian">Russian (Русский)</option>
        <option value="Italian">Italian (Italiano)</option>
        <option value="Arabic">Arabic (العربية)</option>
        <option value="Thai">Thai (ไทย)</option>
        <option value="Vietnamese">Vietnamese (Tiếng Việt)</option>
        <option value="Indonesian">Indonesian</option>
      </select>
    </div>
    <div class="actions">
      <button id="stopBtn" class="btn-stop" type="button">Stop</button>
      <button id="goBtn" class="btn-primary" type="button">Translate</button>
    </div>
  </div>

  <main class="grid">
    <section class="card">
      <div class="card-head">
        <span>Source</span>
        <div class="card-tools">
          <span id="charCount">0 chars</span>
          <button id="clearBtn" class="mini-btn" type="button">Clear</button>
        </div>
      </div>
      <textarea id="src" placeholder="Enter text to translate… (Ctrl+Enter)" autofocus></textarea>
    </section>

    <section class="card">
      <div class="card-head">
        <span id="outLabel">Translation · English</span>
        <div class="card-tools">
          <button id="swapBtn" class="mini-btn" type="button" title="Use translation as source">Use as Source</button>
          <button id="copyBtn" class="mini-btn" type="button">Copy</button>
        </div>
      </div>
      <div id="out" class="output empty">Translation will stream here…</div>
    </section>
  </main>

  <footer>
    <div id="stats" class="stats">Ready · Press <span class="kbd">Ctrl</span>+<span class="kbd">Enter</span> to translate</div>
    <div class="stats">POST /v1/translate · SSE</div>
  </footer>
</div>
)HYMT_HTML"
R"HYMT_JS(<script>
(() => {
  const $ = id => document.getElementById(id);
  const src = $('src'), out = $('out'), goBtn = $('goBtn'), stopBtn = $('stopBtn');
  const langSelect = $('langSelect'), outLabel = $('outLabel'), stats = $('stats');
  const charCount = $('charCount'), copyBtn = $('copyBtn'), clearBtn = $('clearBtn');
  const swapBtn = $('swapBtn'), statusDot = $('statusDot'), modelInfo = $('modelInfo');
  const themeBtn = $('themeBtn');
  const chips = [...document.querySelectorAll('.lang-chip')];

  let targetLang = localStorage.getItem('hymt_lang') || 'English';
  let controller = null;
  let lastResult = '';

  function applyTheme(t) {
    document.documentElement.dataset.theme = t;
    themeBtn.textContent = t === 'dark' ? 'Light' : 'Dark';
    localStorage.setItem('hymt_theme', t);
  }
  const initTheme = localStorage.getItem('hymt_theme') ||
    (matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light');
  applyTheme(initTheme);
  themeBtn.onclick = () => applyTheme(document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark');

  function setLang(lang) {
    targetLang = lang;
    localStorage.setItem('hymt_lang', lang);
    langSelect.value = lang;
    outLabel.textContent = 'Translation · ' + lang;
    chips.forEach(c => c.classList.toggle('active', c.dataset.lang === lang));
  }
  setLang(targetLang);
  chips.forEach(c => c.onclick = () => setLang(c.dataset.lang));
  langSelect.onchange = () => setLang(langSelect.value);

  src.oninput = () => { charCount.textContent = src.value.length + ' chars'; };
  clearBtn.onclick = () => {
    src.value = ''; charCount.textContent = '0 chars';
    lastResult = ''; out.className = 'output empty'; out.textContent = 'Translation will stream here…';
    src.focus();
  };
  swapBtn.onclick = () => {
    if (!lastResult) return;
    src.value = lastResult; charCount.textContent = src.value.length + ' chars';
    src.focus();
  };
  copyBtn.onclick = async () => {
    if (!lastResult) return;
    try {
      await navigator.clipboard.writeText(lastResult);
      copyBtn.textContent = 'Copied';
      setTimeout(() => copyBtn.textContent = 'Copy', 1200);
    } catch {}
  };

  async function loadHealth() {
    try {
      const r = await fetch('/health');
      const d = await r.json();
      statusDot.className = 'dot ok';
      modelInfo.textContent = (d.model || 'hy-mt') + (d.simd ? ' · ' + d.simd : '');
    } catch {
      statusDot.className = 'dot err';
      modelInfo.textContent = 'Offline';
    }
  }
  loadHealth();

  function setBusy(busy) {
    goBtn.disabled = busy;
    stopBtn.classList.toggle('show', busy);
  }

  function renderOutput(text, streaming) {
    const stick = (out.scrollHeight - out.scrollTop - out.clientHeight) < 60;
    out.className = text ? 'output' : 'output empty';
    out.textContent = text || (streaming ? '' : 'Translation will stream here…');
    if (streaming) {
      const cur = document.createElement('span');
      cur.className = 'cursor';
      out.appendChild(cur);
      if (stick) out.scrollTop = out.scrollHeight;
    }
  }

  async function translate() {
    const text = src.value.trim();
    if (!text) { src.focus(); return; }
    if (controller) controller.abort();
    controller = new AbortController();
    lastResult = '';
    setBusy(true);
    renderOutput('', true);
    stats.className = 'stats';
    stats.textContent = 'Translating…';
    const t0 = performance.now();

    try {
      const resp = await fetch('/v1/translate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text, target_lang: targetLang, stream: true }),
        signal: controller.signal
      });
      if (!resp.ok) {
        const errText = await resp.text();
        throw new Error(errText || ('HTTP ' + resp.status));
      }
      const reader = resp.body.getReader();
      const decoder = new TextDecoder('utf-8');
      let buf = '';
      let finalInfo = null;

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buf += decoder.decode(value, { stream: true });
        let idx;
        while ((idx = buf.indexOf('\n\n')) !== -1) {
          const block = buf.slice(0, idx);
          buf = buf.slice(idx + 2);
          for (const line of block.split('\n')) {
            if (!line.startsWith('data: ')) continue;
            const payload = line.slice(6).trim();
            if (!payload || payload === '[DONE]') continue;
            try {
              const obj = JSON.parse(payload);
              if (obj.delta) {
                lastResult += obj.delta;
                renderOutput(lastResult, true);
              }
              if (obj.done) finalInfo = obj;
            } catch {}
          }
        }
      }
      renderOutput(lastResult, false);
      const elapsed = ((performance.now() - t0) / 1000).toFixed(2);
      if (finalInfo && finalInfo.timings && finalInfo.usage) {
        const u = finalInfo.usage, tm = finalInfo.timings;
        stats.textContent =
          `In ${u.prompt_tokens} tok · Out ${u.completion_tokens} tok · ` +
          `Prefill ${tm.prefill_tok_per_sec.toFixed(1)} tok/s · ` +
          `Decode ${tm.decode_tok_per_sec.toFixed(1)} tok/s · ${elapsed}s`;
      } else {
        stats.textContent = `Done in ${elapsed}s`;
      }
    } catch (e) {
      renderOutput(lastResult, false);
      if (e.name === 'AbortError') {
        stats.textContent = 'Stopped';
      } else {
        stats.className = 'stats error';
        stats.textContent = 'Error: ' + (e.message || e);
      }
    } finally {
      controller = null;
      setBusy(false);
    }
  }

  goBtn.onclick = translate;
  stopBtn.onclick = () => { if (controller) controller.abort(); };
  src.addEventListener('keydown', e => {
    if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') { e.preventDefault(); translate(); }
  });
})();
</script>
</body>
</html>
)HYMT_JS";

void SendHtmlResponse(SocketFd fd, const char* html, size_t len) {
  std::ostringstream oss;
  oss << "HTTP/1.1 200 OK\r\n"
      << "Content-Type: text/html; charset=utf-8\r\n"
      << "Content-Length: " << len << "\r\n"
      << "Cache-Control: no-cache\r\n"
      << "Connection: close\r\n\r\n";
  std::string hdr = oss.str();
  if (SendStr(fd, hdr)) {
    SendAll(fd, html, len);
  }
}

void SendError(SocketFd fd, int status, const char* status_text, const std::string& msg) {
  std::string body = "{\"error\":{\"message\":" + hymt_json::Quote(msg) +
                     ",\"type\":\"invalid_request_error\"}}";
  SendJsonResponse(fd, status, status_text, body);
}

bool SendSseHeaders(SocketFd fd) {
  static const char kHeaders[] =
      "HTTP/1.1 200 OK\r\n"
      "Content-Type: text/event-stream; charset=utf-8\r\n"
      "Cache-Control: no-cache\r\n"
      "Access-Control-Allow-Origin: *\r\n"
      "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
      "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
      "Connection: close\r\n\r\n";
  return SendAll(fd, kHeaders, sizeof(kHeaders) - 1);
}

bool SendSseData(SocketFd fd, const std::string& payload) {
  std::string frame = "data: " + payload + "\n\n";
  return SendStr(fd, frame);
}

struct HttpRequest {
  std::string method;
  std::string path;
  std::string body;
};

static std::string ToLowerAscii(std::string s) {
  for (char& c : s) {
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c + 32);
  }
  return s;
}

bool ReadHttpRequest(SocketFd fd, HttpRequest& req) {
  constexpr size_t kMaxHeaderBytes = 64 * 1024;
  constexpr size_t kMaxBodyBytes = 4 * 1024 * 1024;
  std::string buf;
  buf.reserve(4096);
  char tmp[4096];

  size_t header_end = std::string::npos;
  while (header_end == std::string::npos) {
    auto n = ::recv(fd, tmp, sizeof(tmp), 0);
    if (n <= 0) return false;
    buf.append(tmp, static_cast<size_t>(n));
    header_end = buf.find("\r\n\r\n");
    if (buf.size() > kMaxHeaderBytes && header_end == std::string::npos) return false;
  }

  std::string header_part = buf.substr(0, header_end);
  size_t line_end = header_part.find("\r\n");
  std::string req_line = (line_end == std::string::npos) ? header_part : header_part.substr(0, line_end);

  std::istringstream rl(req_line);
  if (!(rl >> req.method >> req.path)) return false;
  // Strip query string if present
  size_t qpos = req.path.find('?');
  if (qpos != std::string::npos) req.path.resize(qpos);

  size_t content_length = 0;
  bool has_content_length = false;
  bool is_chunked = false;
  bool expect_continue = false;
  size_t pos = (line_end == std::string::npos) ? header_part.size() : line_end + 2;
  while (pos < header_part.size()) {
    size_t next = header_part.find("\r\n", pos);
    std::string line = (next == std::string::npos)
                           ? header_part.substr(pos)
                           : header_part.substr(pos, next - pos);
    pos = (next == std::string::npos) ? header_part.size() : next + 2;
    size_t colon = line.find(':');
    if (colon != std::string::npos) {
      std::string k = ToLowerAscii(line.substr(0, colon));
      std::string v = ToLowerAscii(line.substr(colon + 1));
      if (k == "content-length") {
        content_length = static_cast<size_t>(std::strtoull(v.c_str(), nullptr, 10));
        has_content_length = true;
      } else if (k == "transfer-encoding" && v.find("chunked") != std::string::npos) {
        is_chunked = true;
      } else if (k == "expect" && v.find("100-continue") != std::string::npos) {
        expect_continue = true;
      }
    }
  }

  if (expect_continue) {
    static const char kContinue[] = "HTTP/1.1 100 Continue\r\n\r\n";
    SendAll(fd, kContinue, sizeof(kContinue) - 1);
  }

  std::string raw = buf.substr(header_end + 4);
  if (is_chunked) {
    req.body.clear();
    size_t cursor = 0;
    auto ensure = [&](size_t need) -> bool {
      while (raw.size() - cursor < need) {
        auto n = ::recv(fd, tmp, sizeof(tmp), 0);
        if (n <= 0) return false;
        raw.append(tmp, static_cast<size_t>(n));
        if (raw.size() > kMaxBodyBytes + 65536) return false;
      }
      return true;
    };
    while (true) {
      size_t crlf = raw.find("\r\n", cursor);
      while (crlf == std::string::npos) {
        auto n = ::recv(fd, tmp, sizeof(tmp), 0);
        if (n <= 0) return false;
        raw.append(tmp, static_cast<size_t>(n));
        if (raw.size() > kMaxBodyBytes + 65536) return false;
        crlf = raw.find("\r\n", cursor);
      }
      std::string hex_len = raw.substr(cursor, crlf - cursor);
      size_t chunk_len = static_cast<size_t>(std::strtoull(hex_len.c_str(), nullptr, 16));
      cursor = crlf + 2;
      if (chunk_len == 0) break;
      if (req.body.size() + chunk_len > kMaxBodyBytes) return false;
      if (!ensure(chunk_len + 2)) return false;
      req.body.append(raw, cursor, chunk_len);
      cursor += chunk_len + 2;
    }
    return true;
  }

  if (content_length > kMaxBodyBytes) return false;
  if (!has_content_length) {
    req.body.clear();
    return true;
  }

  req.body = std::move(raw);
  while (req.body.size() < content_length) {
    size_t need = std::min<size_t>(sizeof(tmp), content_length - req.body.size());
    auto n = ::recv(fd, tmp, static_cast<int>(need), 0);
    if (n <= 0) return false;
    req.body.append(tmp, static_cast<size_t>(n));
  }
  if (req.body.size() > content_length) req.body.resize(content_length);
  return true;
}

// Buffers incomplete trailing UTF-8 multi-byte sequences across token boundaries
// so every streamed SSE chunk is guaranteed valid UTF-8 JSON.
class Utf8StreamBuffer {
 public:
  std::string Push(const std::string& bytes) {
    pending_.append(bytes);
    size_t valid_len = CompletePrefixLen(pending_);
    if (valid_len == 0) return "";
    std::string out = pending_.substr(0, valid_len);
    pending_.erase(0, valid_len);
    return out;
  }

  std::string Flush() {
    std::string out;
    out.swap(pending_);
    return out;
  }

 private:
  static size_t CompletePrefixLen(const std::string& s) {
    const size_t n = s.size();
    size_t i = 0;
    while (i < n) {
      unsigned char c = static_cast<unsigned char>(s[i]);
      size_t seq = 1;
      if (c < 0x80) seq = 1;
      else if ((c & 0xE0) == 0xC0) seq = 2;
      else if ((c & 0xF0) == 0xE0) seq = 3;
      else if ((c & 0xF8) == 0xF0) seq = 4;
      else { ++i; continue; }
      if (i + seq > n) break;
      i += seq;
    }
    return i;
  }

  std::string pending_;
};

// Reusable pool of pre-allocated Session objects (zero heap allocations during decode)
class SessionPool {
 public:
  SessionPool(const hymt::Engine& engine, int slots, int max_ctx) {
    slots = std::max(1, slots);
    for (int i = 0; i < slots; ++i) {
      pool_.push(engine.CreateSession(max_ctx));
    }
  }

  struct Guard {
    SessionPool* owner;
    std::unique_ptr<hymt::Session> session;
    ~Guard() {
      if (owner && session) owner->Release(std::move(session));
    }
    hymt::Session* operator->() const { return session.get(); }
  };

  Guard Acquire() {
    std::unique_lock<std::mutex> lock(mu_);
    cv_.wait(lock, [&]() { return !pool_.empty(); });
    auto s = std::move(pool_.front());
    pool_.pop();
    return Guard{this, std::move(s)};
  }

 private:
  void Release(std::unique_ptr<hymt::Session> s) {
    {
      std::lock_guard<std::mutex> lock(mu_);
      pool_.push(std::move(s));
    }
    cv_.notify_one();
  }

  std::mutex mu_;
  std::condition_variable cv_;
  std::queue<std::unique_ptr<hymt::Session>> pool_;
};

struct ServerContext {
  std::unique_ptr<hymt::Engine> engine;
  std::unique_ptr<SessionPool> sessions;
  std::string model_id;
  std::atomic<uint64_t> req_counter{0};
};

hymt::GenerateOptions ParseGenOptions(const hymt_json::Value& j) {
  hymt::GenerateOptions opts;
  opts.max_new_tokens = std::clamp(j.GetInt("max_tokens", 512), 1, 8192);
  opts.temperature = static_cast<float>(j.GetDouble("temperature", 0.0));
  opts.top_k = j.GetInt("top_k", 20);
  opts.top_p = static_cast<float>(j.GetDouble("top_p", 0.8));
  opts.repetition_penalty = static_cast<float>(j.GetDouble("repetition_penalty", 1.05));
  opts.seed = static_cast<uint64_t>(j.GetInt("seed", 42));
  return opts;
}

std::string FormatUsageJson(const hymt::GenerateStats& st) {
  std::ostringstream oss;
  oss << "{\"prompt_tokens\":" << st.prompt_tokens
      << ",\"completion_tokens\":" << st.generated_tokens
      << ",\"total_tokens\":" << (st.prompt_tokens + st.generated_tokens) << "}";
  return oss.str();
}

std::string FormatTimingsJson(const hymt::GenerateStats& st) {
  char buf[256];
  std::snprintf(buf, sizeof(buf),
                "{\"prefill_ms\":%.2f,\"decode_ms\":%.2f,"
                "\"prefill_tok_per_sec\":%.2f,\"decode_tok_per_sec\":%.2f}",
                st.prefill_ms, st.decode_ms,
                st.prefill_tok_per_sec(), st.decode_tok_per_sec());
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
    const std::string role = messages[idx].GetString("role");
    const std::string content = messages[idx].GetString("content");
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

void HandleTranslate(SocketFd fd, ServerContext& ctx, const hymt_json::Value& req) {
  const std::string text = req.GetString("text");
  if (text.empty()) {
    SendError(fd, 400, "Bad Request", "Missing required field: text");
    return;
  }
  const std::string target_lang = req.GetString("target_lang", "English");
  const bool stream = req.GetBool("stream", false);
  const hymt::GenerateOptions opts = ParseGenOptions(req);

  auto guard = ctx.sessions->Acquire();
  hymt::GenerateStats stats;

  if (!stream) {
    std::string translation = guard->Translate(text, target_lang, opts, nullptr, &stats);
    std::string body = "{\"translation\":" + hymt_json::Quote(translation) +
                       ",\"usage\":" + FormatUsageJson(stats) +
                       ",\"timings\":" + FormatTimingsJson(stats) + "}";
    SendJsonResponse(fd, 200, "OK", body);
  } else {
    if (!SendSseHeaders(fd)) return;
    Utf8StreamBuffer u8;
    bool client_ok = true;
    guard->Translate(
        text, target_lang, opts,
        [&](const std::string& piece) -> bool {
          std::string ready = u8.Push(piece);
          if (!ready.empty()) {
            if (!SendSseData(fd, "{\"delta\":" + hymt_json::Quote(ready) + "}")) {
              client_ok = false;
              return false;
            }
          }
          return true;
        },
        &stats);
    if (client_ok) {
      std::string tail = u8.Flush();
      if (!tail.empty()) SendSseData(fd, "{\"delta\":" + hymt_json::Quote(tail) + "}");
      SendSseData(fd, "{\"done\":true,\"usage\":" + FormatUsageJson(stats) +
                          ",\"timings\":" + FormatTimingsJson(stats) + "}");
      SendSseData(fd, "[DONE]");
    }
  }
}

void HandleChatCompletions(SocketFd fd, ServerContext& ctx, const hymt_json::Value& req) {
  const hymt_json::Value* msgs = req.Find("messages");
  if (!msgs || !msgs->is_array() || msgs->arr.empty()) {
    SendError(fd, 400, "Bad Request", "Missing required field: messages (non-empty array)");
    return;
  }

  const bool stream = req.GetBool("stream", false);
  const hymt::GenerateOptions opts = ParseGenOptions(req);
  const std::string prompt_str = FormatOpenAiMessages(msgs->arr);
  const auto prompt_ids = ctx.engine->Encode(prompt_str, true);

  const uint64_t id_num = ++ctx.req_counter;
  const int64_t created = static_cast<int64_t>(std::time(nullptr));
  const std::string cmpl_id = "chatcmpl-hymt-" + std::to_string(id_num);

  auto guard = ctx.sessions->Acquire();
  hymt::GenerateStats stats;

  if (!stream) {
    auto out_ids = guard->GenerateTokens(prompt_ids, opts, nullptr, &stats);
    std::string content = ctx.engine->Decode(out_ids);
    const char* finish_reason = (stats.generated_tokens >= opts.max_new_tokens) ? "length" : "stop";

    std::ostringstream oss;
    oss << "{\"id\":" << hymt_json::Quote(cmpl_id)
        << ",\"object\":\"chat.completion\""
        << ",\"created\":" << created
        << ",\"model\":" << hymt_json::Quote(ctx.model_id)
        << ",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":"
        << hymt_json::Quote(content) << "},\"finish_reason\":\"" << finish_reason << "\"}]"
        << ",\"usage\":" << FormatUsageJson(stats)
        << ",\"timings\":" << FormatTimingsJson(stats) << "}";
    SendJsonResponse(fd, 200, "OK", oss.str());
  } else {
    if (!SendSseHeaders(fd)) return;

    // Initial role chunk
    {
      std::ostringstream oss;
      oss << "{\"id\":" << hymt_json::Quote(cmpl_id)
          << ",\"object\":\"chat.completion.chunk\""
          << ",\"created\":" << created
          << ",\"model\":" << hymt_json::Quote(ctx.model_id)
          << ",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}";
      if (!SendSseData(fd, oss.str())) return;
    }

    Utf8StreamBuffer u8;
    bool client_ok = true;
    auto send_delta = [&](const std::string& delta) -> bool {
      std::ostringstream oss;
      oss << "{\"id\":" << hymt_json::Quote(cmpl_id)
          << ",\"object\":\"chat.completion.chunk\""
          << ",\"created\":" << created
          << ",\"model\":" << hymt_json::Quote(ctx.model_id)
          << ",\"choices\":[{\"index\":0,\"delta\":{\"content\":"
          << hymt_json::Quote(delta) << "},\"finish_reason\":null}]}";
      return SendSseData(fd, oss.str());
    };

    guard->GenerateTokens(
        prompt_ids, opts,
        [&](const std::string& piece) -> bool {
          std::string ready = u8.Push(piece);
          if (!ready.empty() && !send_delta(ready)) {
            client_ok = false;
            return false;
          }
          return true;
        },
        &stats);

    if (client_ok) {
      std::string tail = u8.Flush();
      if (!tail.empty()) send_delta(tail);
      const char* finish_reason = (stats.generated_tokens >= opts.max_new_tokens) ? "length" : "stop";
      std::ostringstream oss;
      oss << "{\"id\":" << hymt_json::Quote(cmpl_id)
          << ",\"object\":\"chat.completion.chunk\""
          << ",\"created\":" << created
          << ",\"model\":" << hymt_json::Quote(ctx.model_id)
          << ",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"" << finish_reason << "\"}]"
          << ",\"usage\":" << FormatUsageJson(stats) << "}";
      SendSseData(fd, oss.str());
      SendSseData(fd, "[DONE]");
    }
  }
}

void HandleClient(SocketFd fd, ServerContext* ctx) {
  HttpRequest req;
  if (!ReadHttpRequest(fd, req)) {
    CloseSocket(fd);
    return;
  }

  if (req.method == "OPTIONS") {
    static const char kCors[] =
        "HTTP/1.1 204 No Content\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
        "Connection: close\r\n\r\n";
    SendAll(fd, kCors, sizeof(kCors) - 1);
    CloseSocket(fd);
    return;
  }

  if (req.method == "GET" && (req.path == "/" || req.path == "/index.html")) {
    SendHtmlResponse(fd, kWebUiHtml, sizeof(kWebUiHtml) - 1);
    CloseSocket(fd);
    return;
  }

  if (req.method == "GET" && req.path == "/health") {
    const auto& info = ctx->engine->Info();
    std::string body = "{\"status\":\"ok\",\"model\":" + hymt_json::Quote(ctx->model_id) +
                       ",\"architecture\":" + hymt_json::Quote(info.architecture) +
                       ",\"simd\":" + hymt_json::Quote(ctx->engine->SimdTargetName()) + "}";
    SendJsonResponse(fd, 200, "OK", body);
    CloseSocket(fd);
    return;
  }

  if (req.method == "GET" && req.path == "/v1/models") {
    std::string body = "{\"object\":\"list\",\"data\":[{\"id\":" +
                       hymt_json::Quote(ctx->model_id) +
                       ",\"object\":\"model\",\"owned_by\":\"tencent-hunyuan\"}]}";
    SendJsonResponse(fd, 200, "OK", body);
    CloseSocket(fd);
    return;
  }

  if (req.method == "POST" && (req.path == "/v1/translate" || req.path == "/v1/chat/completions")) {
    hymt_json::Value jreq;
    if (!hymt_json::Parse(req.body, jreq) || !jreq.is_object()) {
      SendError(fd, 400, "Bad Request", "Invalid JSON request body");
      CloseSocket(fd);
      return;
    }
    if (req.path == "/v1/translate") {
      HandleTranslate(fd, *ctx, jreq);
    } else {
      HandleChatCompletions(fd, *ctx, jreq);
    }
    CloseSocket(fd);
    return;
  }

  SendError(fd, 404, "Not Found", "Unknown endpoint: " + req.path);
  CloseSocket(fd);
}

void PrintUsage(const char* prog) {
  std::cerr << "Usage: " << prog << " -m <model.gguf> [options]\n"
            << "Options:\n"
            << "  -m, --model <path>     Path to Hy-MT GGUF model (required)\n"
            << "  --host <ip>            Bind host address (default: 127.0.0.1)\n"
            << "  --port <N>             Listen port (default: 8080)\n"
            << "  -j, --threads <N>      CPU inference threads (default: auto)\n"
            << "  --ctx <N>              Max context length per session (default: "
            << hymt::EngineOptions{}.max_context << ")\n"
            << "  --slots <N>            Pre-allocated inference sessions (default: 1)\n"
            << "  --fp32-kv              Use FP32 KV cache instead of FP16\n";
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
  std::string host = "127.0.0.1";
  int port = 8080;
  int slots = 1;
  hymt::EngineOptions eng_opts;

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
    else if (arg == "--host") host = need_val("--host");
    else if (arg == "--port") port = std::atoi(need_val("--port").c_str());
    else if (arg == "-j" || arg == "--threads") eng_opts.num_threads = std::atoi(need_val("-j").c_str());
    else if (arg == "--ctx") eng_opts.max_context = std::atoi(need_val("--ctx").c_str());
    else if (arg == "--slots") slots = std::atoi(need_val("--slots").c_str());
    else if (arg == "--fp32-kv") eng_opts.use_fp16_kv = false;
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

  ServerContext ctx;
  std::string err;
  ctx.engine = hymt::Engine::Load(model_path, eng_opts, &err);
  if (!ctx.engine) {
    std::cerr << "Failed to load model: " << err << "\n";
    return 1;
  }
  ctx.model_id = ExtractModelId(model_path);
  ctx.sessions = std::make_unique<SessionPool>(*ctx.engine, slots, eng_opts.max_context);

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
  std::signal(SIGINT, HandleSignal);
  std::signal(SIGTERM, HandleSignal);

  const auto& info = ctx.engine->Info();
  std::fprintf(stderr,
               "[hymt_server] Loaded %s (%s) | SIMD=%s | slots=%d\n"
               "[hymt_server] Web UI:    http://%s:%d/\n"
               "[hymt_server] Endpoints: GET /, GET /health, GET /v1/models, POST /v1/translate, POST /v1/chat/completions\n",
               ctx.model_id.c_str(), info.architecture.c_str(),
               ctx.engine->SimdTargetName().c_str(), std::max(1, slots),
               host.c_str(), port);
  std::fflush(stderr);

  while (g_running.load()) {
    sockaddr_in caddr{};
#ifdef _WIN32
    int clen = sizeof(caddr);
#else
    socklen_t clen = sizeof(caddr);
#endif
    SocketFd cfd = ::accept(lfd, reinterpret_cast<sockaddr*>(&caddr), &clen);
    if (cfd == kInvalidSocket) {
      if (!g_running.load()) break;
      continue;
    }
    std::thread(HandleClient, cfd, &ctx).detach();
  }

  SocketFd rem = g_listen_fd.exchange(kInvalidSocket);
  if (rem != kInvalidSocket) CloseSocket(rem);
#ifdef _WIN32
  WSACleanup();
#endif
  return 0;
}
