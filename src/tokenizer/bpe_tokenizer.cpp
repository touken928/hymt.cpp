#include "tokenizer/bpe_tokenizer.h"

#include "tokenizer/unicode_table.h"

#include <algorithm>
#include <limits>
#include <queue>

namespace hymt {

namespace {

uint64_t PairKey(int32_t left, int32_t right) {
  return (static_cast<uint64_t>(left) << 32) | static_cast<uint32_t>(right);
}

}  // namespace

void BpeTokenizer::InitByteTables() {
  bool is_direct[256] = {};
  for (int b = 33; b <= 126; ++b) is_direct[b] = true;
  for (int b = 161; b <= 172; ++b) is_direct[b] = true;
  for (int b = 174; b <= 255; ++b) is_direct[b] = true;

  uint32_t next_cp = 256;
  unicode_to_byte_.fill(-1);

  for (int b = 0; b < 256; ++b) {
    uint32_t cp = is_direct[b] ? static_cast<uint32_t>(b) : next_cp++;
    char buf[4];
    size_t len = 0;
    EncodeUtf8(cp, buf, len);
    byte_to_unicode_[b].assign(buf, len);
    unicode_to_byte_[cp] = static_cast<uint8_t>(b);
  }
}

// Linear probing at <= 50% load. Compare the full spelling on collisions.
size_t BpeTokenizer::Slot(std::string_view spelling) const {
  const size_t mask = slots_.size() - 1;
  size_t pos = std::hash<std::string_view>{}(spelling) & mask;
  while (slots_[pos] >= 0 && spellings_[slots_[pos]] != spelling) pos = (pos + 1) & mask;
  return pos;
}

void BpeTokenizer::Reindex(size_t capacity) {
  slots_.assign(capacity, -1);
  for (size_t i = 0; i < spellings_.size(); ++i) {
    auto& id = slots_[Slot(spellings_[i])];
    if (id < 0) id = static_cast<int32_t>(i);
  }
}

int32_t BpeTokenizer::FindToken(std::string_view spelling) const {
  if (slots_.empty()) return -1;
  const auto id = slots_[Slot(spelling)];
  return static_cast<size_t>(id) < id_to_token_.size() ? id : -1;
}

int32_t BpeTokenizer::Intern(std::string_view spelling) {
  if (spellings_.size() * 2 >= slots_.size()) Reindex(slots_.size() * 2);
  auto& id = slots_[Slot(spelling)];
  if (id < 0) {
    id = static_cast<int32_t>(spellings_.size());
    spellings_.emplace_back(spelling);
  }
  return id;
}

bool BpeTokenizer::LoadFromGguf(const GgufFile& gguf, std::string* out_error) {
  InitByteTables();

  std::vector<std::string_view> raw_tokens;
  if (!gguf.GetStringArray("tokenizer.ggml.tokens", raw_tokens) || raw_tokens.empty()) {
    if (out_error) *out_error = "Missing tokenizer.ggml.tokens in GGUF";
    return false;
  }

  spellings_.assign(raw_tokens.begin(), raw_tokens.end());
  size_t capacity = 512;
  while (capacity <= 2 * raw_tokens.size()) capacity *= 2;
  Reindex(capacity);
  id_to_token_.resize(raw_tokens.size());

  token_types_.clear();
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
  for (auto& group : special_tokens_) group.clear();
  std::vector<bool> registered(raw_tokens.size());
  auto register_special = [&](int32_t id) {
    if (id < 0 || registered[id] || spellings_[id].empty()) return;
    registered[id] = true;
    special_tokens_[static_cast<unsigned char>(spellings_[id][0])].push_back(id);
  };
  max_spelling_ = 0;
  for (size_t id = 0; id < raw_tokens.size(); ++id) {
    max_spelling_ = std::max(max_spelling_, raw_tokens[id].size());
    const bool special = IsSpecialToken(static_cast<int32_t>(id));
    if (special) register_special(static_cast<int32_t>(id));
    id_to_token_[id] = special ? spellings_[id] : DecodeSpelling(spellings_[id]);
  }
  // Some GGUFs omit the token type for markers in the chat template.
  for (const auto& marker : chat_template_.ExtractMarkerLiterals())
    register_special(FindToken(marker));
  for (auto& group : special_tokens_) {
    std::stable_sort(group.begin(), group.end(), [&](int32_t a, int32_t b) {
      return spellings_[a].size() > spellings_[b].size();
    });
  }

  std::vector<std::string_view> rules;
  gguf.GetStringArray("tokenizer.ggml.merges", rules);
  BuildMerges(rules);

  return true;
}

void BpeTokenizer::BuildMerges(const std::vector<std::string_view>& rules) {
  merges_.clear();
  merges_.reserve(rules.size());
  for (int b = 0; b < 256; ++b) byte_ids_[b] = Intern(byte_to_unicode_[b]);

  for (size_t rank = 0; rank < rules.size(); ++rank) {
    const auto rule = rules[rank];
    const auto split = rule.find(' ');
    if (split == std::string_view::npos) continue;
    const auto left = rule.substr(0, split);
    const auto right = rule.substr(split + 1);
    const auto key = PairKey(Intern(left), Intern(right));
    std::string joined(left);
    joined.append(right);
    merges_.emplace(key, Merge{static_cast<uint32_t>(rank), Intern(joined)});
  }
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

// Return the byte length of the next GPT-4 / Qwen2 piece. Rules are ordered:
// contractions, words with an optional prefix, digits, punctuation, whitespace.
size_t NextPieceLength(std::string_view text) {
  if (size_t len = MatchContraction(text, 0)) return len;
  const auto read = [&](size_t& pos) { return DecodeUtf8(text.data(), text.size(), pos); };
  size_t pos = 0;
  const auto cp = read(pos);
  const auto first = ClassifyCodepoint(cp);
  if (first == CpClass::Number) return pos;

  auto consume = [&](CpClass kind) {
    while (pos < text.size()) {
      size_t next = pos;
      if (ClassifyCodepoint(read(next)) != kind) break;
      pos = next;
    }
  };
  const size_t prefix = pos;
  if (first != CpClass::Newline) {
    consume(CpClass::Letter);
    if (first == CpClass::Letter || pos > prefix) return pos;
  }
  if (first == CpClass::Other || cp == ' ') {
    consume(CpClass::Other);
    if (first == CpClass::Other || pos > prefix) {
      while (pos < text.size() && (text[pos] == '\r' || text[pos] == '\n')) ++pos;
      return pos;
    }
  }

  // Prefer the last newline. Otherwise leave one space for the following word.
  size_t last_newline = first == CpClass::Newline ? pos : 0;
  size_t last_space = 0;
  while (pos < text.size()) {
    size_t next = pos;
    const auto kind = ClassifyCodepoint(read(next));
    if (kind == CpClass::Newline) last_newline = next;
    else if (kind == CpClass::Space) last_space = pos;
    else break;
    pos = next;
  }
  if (last_newline) return last_newline;
  return pos < text.size() && last_space ? last_space : pos;
}

}  // namespace

void BpeTokenizer::EncodePiece(std::string_view piece, std::vector<int32_t>& out_ids) const {
  if (piece.empty() || slots_.empty()) return;
  if (piece.size() == 1) {
    const int32_t id = byte_ids_[static_cast<unsigned char>(piece.front())];
    if (static_cast<size_t>(id) < id_to_token_.size()) {
      out_ids.push_back(id);
      return;
    }
  } else if (piece.size() <= max_spelling_) {
    std::string encoded;
    for (unsigned char b : piece) encoded.append(byte_to_unicode_[b]);
    if (const auto id = FindToken(encoded); id >= 0) {
      out_ids.push_back(id);
      return;
    }
  }

  struct Symbol {
    int32_t id;
    int prev, next;
  };
  struct Candidate {
    Merge merge;
    int left, right;
    int32_t right_id;
    bool operator>(const Candidate& other) const {
      return merge.rank != other.merge.rank ? merge.rank > other.merge.rank : left > other.left;
    }
  };
  std::vector<Symbol> symbols;
  symbols.reserve(piece.size());
  for (unsigned char b : piece) {
    const int pos = static_cast<int>(symbols.size());
    symbols.push_back({byte_ids_[b], pos - 1, pos + 1});
  }
  symbols.back().next = -1;

  std::priority_queue<Candidate, std::vector<Candidate>, std::greater<Candidate>> queue;
  auto enqueue = [&](int left, int right) {
    if (left < 0 || right < 0) return;
    const auto it = merges_.find(PairKey(symbols[left].id, symbols[right].id));
    if (it != merges_.end()) queue.push({it->second, left, right, symbols[right].id});
  };
  for (int i = 0; symbols[i].next >= 0; ++i) enqueue(i, i + 1);

  while (!queue.empty()) {
    const auto c = queue.top();
    queue.pop();
    auto& left = symbols[c.left];
    auto& right = symbols[c.right];
    // A merge changes the left symbol's successor or the right symbol's ID.
    if (left.next != c.right || right.id != c.right_id) continue;
    left.id = c.merge.result;
    left.next = right.next;
    right.next = -1;
    if (left.next >= 0) symbols[left.next].prev = c.left;
    enqueue(left.prev, c.left);
    enqueue(c.left, left.next);
  }

  for (int i = 0; i >= 0; i = symbols[i].next) {
    const int32_t id = symbols[i].id;
    if (static_cast<size_t>(id) < id_to_token_.size()) {
      out_ids.push_back(id);
      continue;
    }
    // Preserve byte fallback for incomplete vocabularies.
    for (char ch : spellings_[id]) {
      const auto byte = FindToken(std::string_view(&ch, 1));
      if (byte >= 0) out_ids.push_back(byte);
    }
  }
}

std::vector<int32_t> BpeTokenizer::Encode(const std::string& text, bool parse_special) const {
  std::vector<int32_t> ids;
  if (text.empty()) return ids;

  auto encode_normal = [&](std::string_view segment) {
    while (!segment.empty()) {
      const size_t len = NextPieceLength(segment);
      EncodePiece(segment.substr(0, len), ids);
      segment.remove_prefix(len);
    }
  };

  size_t start = 0;
  if (parse_special) {
    for (size_t pos = 0; pos < text.size();) {
      const auto& group = special_tokens_[static_cast<unsigned char>(text[pos])];
      auto match = std::find_if(group.begin(), group.end(), [&](int32_t id) {
        return text.compare(pos, spellings_[id].size(), spellings_[id]) == 0;
      });
      if (match == group.end()) {
        ++pos;
        continue;
      }
      encode_normal(std::string_view(text).substr(start, pos - start));
      ids.push_back(*match);
      pos += spellings_[*match].size();
      start = pos;
    }
  }
  encode_normal(std::string_view(text).substr(start));
  return ids;
}

std::string_view BpeTokenizer::DecodeToken(int32_t id, bool skip_special) const {
  if (id < 0 || static_cast<size_t>(id) >= id_to_token_.size()) return {};
  if (skip_special && IsSpecialToken(id)) return {};
  return id_to_token_[id];
}

std::string BpeTokenizer::DecodeSpelling(const std::string& tok) const {
  std::string out;
  out.reserve(tok.size());
  size_t pos = 0;
  while (pos < tok.size()) {
    uint32_t cp = DecodeUtf8(tok.data(), tok.size(), pos);
    if (cp < unicode_to_byte_.size() && unicode_to_byte_[cp] >= 0) {
      out.push_back(static_cast<char>(unicode_to_byte_[cp]));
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
