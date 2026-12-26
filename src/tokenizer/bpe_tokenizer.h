#pragma once

#include "gguf/gguf_fwd.h"
#include "tokenizer/chat_template.h"

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace hymt {

class BpeTokenizer {
 public:
  LoadError LoadFromGguf(const GgufFile& gguf, std::string& error);

  bool IsSpecialToken(int32_t id) const;
  bool IsStopToken(int32_t id) const;

  // Encode text into token IDs (zero-regex UTF-8 pre-tokenization + BPE)
  std::vector<int32_t> Encode(std::string_view text, bool parse_special = true) const;

  // Borrowed until the tokenizer is reloaded or destroyed.
  std::string_view DecodeToken(int32_t id, bool skip_special = true) const;

  std::string FormatUserPrompt(std::string user_msg) const;

 private:
  void InitByteTables();
  void BuildMerges(const std::vector<std::string_view>& rules);
  std::string DecodeSpelling(const std::string& token) const;
  void EncodePiece(std::string_view piece, std::vector<int32_t>& out_ids) const;

  std::vector<std::string> id_to_token_;
  std::vector<int32_t> token_types_;
  // Slots store symbol IDs only. Spellings also include intermediate BPE symbols.
  std::vector<std::string> spellings_;
  std::vector<int32_t> slots_;
  size_t max_spelling_ = 0;
  size_t Slot(std::string_view spelling) const;
  int32_t FindToken(std::string_view spelling) const;
  int32_t Intern(std::string_view spelling);
  void Reindex(size_t capacity);

  struct Merge {
    uint32_t rank;
    int32_t result;
  };
  std::unordered_map<uint64_t, Merge> merges_;
  int32_t byte_ids_[256] = {};
  // Longest match first within each initial byte.
  std::array<std::vector<int32_t>, 256> special_tokens_;

  int32_t bos_id_ = -1;
  int32_t eos_id_ = -1;
  int32_t eot_id_ = -1;
  int32_t pad_id_ = -1;
  std::optional<ChatTemplate> chat_template_;

  // GPT-2 byte-level BPE lookup tables
  std::string byte_to_unicode_[256];
  // GPT-2 maps 68 non-printable bytes to code points 256..323.
  std::array<int16_t, 256 + 68> unicode_to_byte_{};
};

}  // namespace hymt
