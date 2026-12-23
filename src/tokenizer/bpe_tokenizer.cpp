#include "tokenizer/bpe_tokenizer.h"

#include "tokenizer/unicode_table.h"

#include <algorithm>
#include <limits>
#include <queue>

namespace hymt {

void BpeTokenizer::InitByteTables() {
  bool is_direct[256] = {};
  for (int b = 33; b <= 126; ++b) is_direct[b] = true;
  for (int b = 161; b <= 172; ++b) is_direct[b] = true;
  for (int b = 174; b <= 255; ++b) is_direct[b] = true;

  uint32_t next_cp = 256;
  unicode_to_byte_.clear();
  unicode_to_byte_.reserve(256);

  for (int b = 0; b < 256; ++b) {
    uint32_t cp = is_direct[b] ? static_cast<uint32_t>(b) : next_cp++;
    char buf[4];
    size_t len = 0;
    EncodeUtf8(cp, buf, len);
    byte_to_unicode_[b].assign(buf, len);
    unicode_to_byte_[cp] = static_cast<uint8_t>(b);
  }
}

bool BpeTokenizer::LoadFromGguf(const GgufFile& gguf, std::string* out_error) {
  InitByteTables();

  std::vector<std::string_view> raw_tokens;
  if (!gguf.GetStringArray("tokenizer.ggml.tokens", raw_tokens) || raw_tokens.empty()) {
    if (out_error) *out_error = "Missing tokenizer.ggml.tokens in GGUF";
    return false;
  }

  id_to_token_.clear();
  id_to_token_.reserve(raw_tokens.size());
  token_to_id_.clear();
  token_to_id_.reserve(raw_tokens.size());

  for (size_t i = 0; i < raw_tokens.size(); ++i) {
    id_to_token_.emplace_back(raw_tokens[i]);
    token_to_id_.emplace(id_to_token_.back(), static_cast<int32_t>(i));
  }

  gguf.GetInt32Array("tokenizer.ggml.token_type", token_types_);
  if (token_types_.size() != id_to_token_.size()) {
    token_types_.assign(id_to_token_.size(), 1);
  }

  auto read_token_id = [&](const char* key) -> int32_t {
    constexpr uint64_t kMissing = std::numeric_limits<uint64_t>::max();
    uint64_t raw = gguf.GetUInt(key, kMissing);
    if (raw == kMissing || raw >= id_to_token_.size()) return -1;
    return static_cast<int32_t>(raw);
  };
  bos_id_ = read_token_id("tokenizer.ggml.bos_token_id");
  eos_id_ = read_token_id("tokenizer.ggml.eos_token_id");
  eot_id_ = read_token_id("tokenizer.ggml.eot_token_id");
  pad_id_ = read_token_id("tokenizer.ggml.padding_token_id");
  chat_template_ = ChatTemplate(gguf.GetString("tokenizer.chat_template"));

  // Collect special/control tokens (token_type == 3 CONTROL or 4 USER_DEFINED)
  special_tokens_.clear();
  auto register_special = [&](int32_t id) {
    if (id < 0 || static_cast<size_t>(id) >= id_to_token_.size() || id_to_token_[id].empty()) {
      return;
    }
    for (const auto& e : special_tokens_) {
      if (e.id == id) return;
    }
    special_tokens_.push_back({id_to_token_[id], id});
  };
  for (size_t i = 0; i < id_to_token_.size(); ++i) {
    if (token_types_[i] == 3 || token_types_[i] == 4) {
      register_special(static_cast<int32_t>(i));
    }
  }
  register_special(bos_id_);
  register_special(eos_id_);
  register_special(eot_id_);
  register_special(pad_id_);
  // Also register any `<...>` marker literals referenced by tokenizer.chat_template
  // that exist in the vocabulary, even if a GGUF omits token_type metadata.
  for (const std::string& marker : chat_template_.ExtractMarkerLiterals()) {
    auto it = token_to_id_.find(marker);
    if (it != token_to_id_.end()) register_special(it->second);
  }
  std::sort(special_tokens_.begin(), special_tokens_.end(),
            [](const SpecialEntry& a, const SpecialEntry& b) {
              return a.text.size() > b.text.size();
            });

  // Load BPE merges
  std::vector<std::string_view> raw_merges;
  if (gguf.GetStringArray("tokenizer.ggml.merges", raw_merges)) {
    merge_ranks_.clear();
    merge_ranks_.reserve(raw_merges.size());
    std::string key;
    for (uint32_t rank = 0; rank < static_cast<uint32_t>(raw_merges.size()); ++rank) {
      std::string_view m = raw_merges[rank];
      size_t sp = m.find(' ');
      if (sp == std::string_view::npos) continue;
      key.clear();
      key.reserve(m.size());
      key.append(m.substr(0, sp));
      key.push_back('\0');
      key.append(m.substr(sp + 1));
      merge_ranks_.emplace(key, rank);
    }
  }

  return true;
}

bool BpeTokenizer::IsSpecialToken(int32_t id) const {
  if (id < 0 || static_cast<size_t>(id) >= token_types_.size()) return false;
  return token_types_[id] == 3 || token_types_[id] == 4 ||
         id == bos_id_ || id == eos_id_ || id == eot_id_ || id == pad_id_;
}

bool BpeTokenizer::IsStopToken(int32_t id) const {
  if (id < 0) return false;
  return id == eos_id_ || id == eot_id_ || id == bos_id_;
}

namespace {

inline char AsciiLower(char c) {
  return (c >= 'A' && c <= 'Z') ? static_cast<char>(c + 32) : c;
}

// Match English contractions: 's, 't, 're, 've, 'm, 'll, 'd (case-insensitive)
size_t MatchContraction(std::string_view s, size_t pos) {
  if (pos >= s.size() || s[pos] != '\'') return 0;
  if (pos + 2 <= s.size()) {
    char c1 = AsciiLower(s[pos + 1]);
    if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2;
  }
  if (pos + 3 <= s.size()) {
    char c1 = AsciiLower(s[pos + 1]);
    char c2 = AsciiLower(s[pos + 2]);
    if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
      return 3;
    }
  }
  return 0;
}

}  // namespace

// Zero-regex UTF-8 pre-tokenizer state machine matching GPT-4 / Qwen2 / Hunyuan-Dense rules:
// (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
void BpeTokenizer::PreTokenize(std::string_view text,
                               std::vector<std::string_view>& out_pieces) const {
  const char* s = text.data();
  const size_t n = text.size();
  size_t pos = 0;

  while (pos < n) {
    // 1. Contractions
    if (size_t clen = MatchContraction(text, pos)) {
      out_pieces.push_back(text.substr(pos, clen));
      pos += clen;
      continue;
    }

    size_t p0 = pos;
    size_t p1 = pos;
    uint32_t cp0 = DecodeUtf8(s, n, p1);
    CpClass c0 = ClassifyCodepoint(cp0);

    // 2. [^\r\n\p{L}\p{N}]?\p{L}+
    if (c0 == CpClass::Letter) {
      size_t cur = p1;
      while (cur < n) {
        size_t next = cur;
        uint32_t cp = DecodeUtf8(s, n, next);
        if (ClassifyCodepoint(cp) != CpClass::Letter) break;
        cur = next;
      }
      out_pieces.push_back(text.substr(p0, cur - p0));
      pos = cur;
      continue;
    }
    if (c0 != CpClass::Newline && c0 != CpClass::Number && p1 < n) {
      size_t p2 = p1;
      uint32_t cp1 = DecodeUtf8(s, n, p2);
      if (ClassifyCodepoint(cp1) == CpClass::Letter) {
        size_t cur = p2;
        while (cur < n) {
          size_t next = cur;
          uint32_t cp = DecodeUtf8(s, n, next);
          if (ClassifyCodepoint(cp) != CpClass::Letter) break;
          cur = next;
        }
        out_pieces.push_back(text.substr(p0, cur - p0));
        pos = cur;
        continue;
      }
    }

    // 3. \p{N} (single digit for Qwen2 / Hunyuan-Dense)
    if (c0 == CpClass::Number) {
      out_pieces.push_back(text.substr(p0, p1 - p0));
      pos = p1;
      continue;
    }

    // 4.  ?[^\s\p{L}\p{N}]+[\r\n]*
    if (c0 == CpClass::Other || (cp0 == ' ' && p1 < n)) {
      size_t start_other = (c0 == CpClass::Other) ? p0 : p1;
      bool starts_other = (c0 == CpClass::Other);
      if (!starts_other) {
        size_t tmp = p1;
        uint32_t cp1 = DecodeUtf8(s, n, tmp);
        if (ClassifyCodepoint(cp1) == CpClass::Other) {
          starts_other = true;
          start_other = tmp;
        }
      } else {
        start_other = p1;
      }
      if (starts_other) {
        size_t cur = start_other;
        while (cur < n) {
          size_t next = cur;
          uint32_t cp = DecodeUtf8(s, n, next);
          if (ClassifyCodepoint(cp) != CpClass::Other) break;
          cur = next;
        }
        while (cur < n && (s[cur] == '\r' || s[cur] == '\n')) {
          ++cur;
        }
        out_pieces.push_back(text.substr(p0, cur - p0));
        pos = cur;
        continue;
      }
    }

    // 5. Whitespace / Newlines: \s*[\r\n]+ | \s+(?!\S) | \s+
    if (c0 == CpClass::Space || c0 == CpClass::Newline) {
      size_t cur = p1;
      size_t last_nl = (c0 == CpClass::Newline) ? p1 : 0;
      size_t last_ws_start = p0;
      while (cur < n) {
        size_t next = cur;
        uint32_t cp = DecodeUtf8(s, n, next);
        CpClass cc = ClassifyCodepoint(cp);
        if (cc == CpClass::Newline) {
          last_nl = next;
          cur = next;
        } else if (cc == CpClass::Space) {
          last_ws_start = cur;
          cur = next;
        } else {
          break;
        }
      }
      if (last_nl > p0) {
        out_pieces.push_back(text.substr(p0, last_nl - p0));
        pos = last_nl;
      } else if (cur < n && last_ws_start > p0) {
        // \s+(?!\S): keep the final space attached to the following word
        out_pieces.push_back(text.substr(p0, last_ws_start - p0));
        pos = last_ws_start;
      } else {
        out_pieces.push_back(text.substr(p0, cur - p0));
        pos = cur;
      }
      continue;
    }

    // Fallback single codepoint
    out_pieces.push_back(text.substr(p0, p1 - p0));
    pos = p1;
  }
}

void BpeTokenizer::EncodePiece(std::string_view piece, std::vector<int32_t>& out_ids) const {
  if (piece.empty()) return;

  // Fast path: check if entire byte-encoded piece is a single vocab token
  std::string full_encoded;
  full_encoded.reserve(piece.size() * 2);
  for (unsigned char b : piece) {
    full_encoded.append(byte_to_unicode_[b]);
  }
  auto exact_it = token_to_id_.find(full_encoded);
  if (exact_it != token_to_id_.end()) {
    out_ids.push_back(exact_it->second);
    return;
  }

  // Linked-list BPE merge over initial byte-level symbols
  struct Symbol {
    std::string text;
    int prev;
    int next;
    bool alive;
  };
  std::vector<Symbol> syms;
  syms.reserve(piece.size());
  for (size_t i = 0; i < piece.size(); ++i) {
    syms.push_back({byte_to_unicode_[static_cast<unsigned char>(piece[i])],
                    static_cast<int>(i) - 1,
                    (i + 1 < piece.size()) ? static_cast<int>(i) + 1 : -1,
                    true});
  }

  struct Candidate {
    uint32_t rank;
    int left;
    int right;
    size_t left_len;
    size_t right_len;
    bool operator>(const Candidate& o) const {
      return rank != o.rank ? rank > o.rank : left > o.left;
    }
  };
  std::priority_queue<Candidate, std::vector<Candidate>, std::greater<Candidate>> pq;
  std::string pair_key;

  auto try_push = [&](int l, int r) {
    if (l < 0 || r < 0 || !syms[l].alive || !syms[r].alive) return;
    pair_key.clear();
    pair_key.append(syms[l].text);
    pair_key.push_back('\0');
    pair_key.append(syms[r].text);
    auto it = merge_ranks_.find(pair_key);
    if (it != merge_ranks_.end()) {
      pq.push({it->second, l, r, syms[l].text.size(), syms[r].text.size()});
    }
  };

  for (int i = 0; i + 1 < static_cast<int>(syms.size()); ++i) {
    try_push(i, i + 1);
  }

  while (!pq.empty()) {
    Candidate c = pq.top();
    pq.pop();
    if (!syms[c.left].alive || !syms[c.right].alive) continue;
    if (syms[c.left].next != c.right) continue;
    if (syms[c.left].text.size() != c.left_len || syms[c.right].text.size() != c.right_len) {
      continue;
    }
    // Merge right into left
    syms[c.left].text.append(syms[c.right].text);
    syms[c.right].alive = false;
    int next_r = syms[c.right].next;
    syms[c.left].next = next_r;
    if (next_r >= 0) syms[next_r].prev = c.left;

    try_push(syms[c.left].prev, c.left);
    try_push(c.left, syms[c.left].next);
  }

  for (int idx = 0; idx >= 0; idx = syms[idx].next) {
    auto it = token_to_id_.find(syms[idx].text);
    if (it != token_to_id_.end()) {
      out_ids.push_back(it->second);
    } else {
      // Fallback byte-by-byte if an unknown piece occurred
      for (char ch : syms[idx].text) {
        auto bit = token_to_id_.find(std::string(1, ch));
        if (bit != token_to_id_.end()) out_ids.push_back(bit->second);
      }
    }
  }
}

std::vector<int32_t> BpeTokenizer::Encode(const std::string& text, bool parse_special) const {
  std::vector<int32_t> ids;
  if (text.empty()) return ids;

  std::vector<std::string_view> pieces;
  auto encode_normal = [&](std::string_view segment) {
    if (segment.empty()) return;
    pieces.clear();
    PreTokenize(segment, pieces);
    for (std::string_view p : pieces) {
      EncodePiece(p, ids);
    }
  };

  if (!parse_special || special_tokens_.empty()) {
    encode_normal(text);
    return ids;
  }

  // Split around special tokens (greedy leftmost, longest match)
  size_t pos = 0;
  const size_t n = text.size();
  while (pos < n) {
    size_t best_pos = std::string::npos;
    int32_t best_id = -1;
    size_t best_len = 0;

    for (const auto& sp : special_tokens_) {
      size_t found = text.find(sp.text, pos);
      if (found != std::string::npos) {
        if (found < best_pos || (found == best_pos && sp.text.size() > best_len)) {
          best_pos = found;
          best_id = sp.id;
          best_len = sp.text.size();
        }
      }
    }

    if (best_pos == std::string::npos) {
      encode_normal(std::string_view(text).substr(pos));
      break;
    }

    if (best_pos > pos) {
      encode_normal(std::string_view(text).substr(pos, best_pos - pos));
    }
    ids.push_back(best_id);
    pos = best_pos + best_len;
  }

  return ids;
}

std::string BpeTokenizer::DecodeToken(int32_t id, bool skip_special) const {
  if (id < 0 || static_cast<size_t>(id) >= id_to_token_.size()) return "";
  if (skip_special && IsSpecialToken(id)) return "";

  const std::string& tok = id_to_token_[id];
  if (IsSpecialToken(id)) return tok;

  std::string out;
  out.reserve(tok.size());
  size_t pos = 0;
  while (pos < tok.size()) {
    uint32_t cp = DecodeUtf8(tok.data(), tok.size(), pos);
    auto it = unicode_to_byte_.find(cp);
    if (it != unicode_to_byte_.end()) {
      out.push_back(static_cast<char>(it->second));
    } else {
      char buf[4];
      size_t len = 0;
      EncodeUtf8(cp, buf, len);
      out.append(buf, len);
    }
  }
  return out;
}

std::string BpeTokenizer::Decode(const std::vector<int32_t>& ids, bool skip_special) const {
  std::string out;
  for (int32_t id : ids) {
    out.append(DecodeToken(id, skip_special));
  }
  return out;
}

std::string BpeTokenizer::FormatChatPrompt(const std::string& user_prompt,
                                           const std::string& system_prompt) const {
  std::vector<ChatMessage> messages;
  messages.reserve(system_prompt.empty() ? 1 : 2);
  if (!system_prompt.empty()) {
    messages.push_back({"system", system_prompt});
  }
  messages.push_back({"user", user_prompt});

  std::string prompt;
  if (!chat_template_.Empty() && chat_template_.Render(messages, /*add_generation_prompt=*/true, &prompt)) {
    return prompt;
  }

  // Fallback when GGUF has no tokenizer.chat_template metadata.
  prompt.reserve(user_prompt.size() + system_prompt.size() + 32);
  if (bos_id_ >= 0 && static_cast<size_t>(bos_id_) < id_to_token_.size()) {
    prompt.append(id_to_token_[bos_id_]);
  }
  if (!system_prompt.empty()) {
    prompt.append(system_prompt);
    prompt.push_back('\n');
  }
  prompt.append(user_prompt);
  return prompt;
}

std::string BpeTokenizer::FormatTranslatePrompt(const std::string& text,
                                                const std::string& target_lang) const {
  std::string lang_lower = target_lang;
  for (char& c : lang_lower) c = AsciiLower(c);

  std::string user_msg;
  if (lang_lower == "zh" || lang_lower == "chinese" || target_lang == "中文" ||
      lang_lower == "zh-cn" || lang_lower == "zh-hans") {
    user_msg = "将以下文本翻译为中文，注意只需要输出翻译后的结果，不要额外解释：\n\n" + text;
  } else {
    static constexpr struct {
      const char* alias;
      const char* display;
    } kLangAliases[] = {
        {"en", "English"}, {"ja", "Japanese"}, {"jp", "Japanese"},
        {"ko", "Korean"},  {"kr", "Korean"},   {"fr", "French"},
        {"de", "German"},  {"es", "Spanish"},  {"ru", "Russian"},
    };
    std::string lang_display = target_lang;
    for (const auto& entry : kLangAliases) {
      if (lang_lower == entry.alias) {
        lang_display = entry.display;
        break;
      }
    }
    user_msg = "Translate the following segment into " + lang_display +
               ", without additional explanation.\n\n" + text;
  }
  return FormatChatPrompt(user_msg);
}

}  // namespace hymt
