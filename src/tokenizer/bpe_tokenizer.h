#pragma once

#include "gguf/gguf_parser.h"

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace hymt {

class BpeTokenizer {
 public:
  bool LoadFromGguf(const GgufFile& gguf, std::string* out_error = nullptr);

  int32_t vocab_size() const { return static_cast<int32_t>(id_to_token_.size()); }
  int32_t bos_id() const { return bos_id_; }
  int32_t eos_id() const { return eos_id_; }
  int32_t pad_id() const { return pad_id_; }

  bool IsSpecialToken(int32_t id) const;
  bool IsStopToken(int32_t id) const;

  // Encode text into token IDs (zero-regex UTF-8 pre-tokenization + BPE)
  std::vector<int32_t> Encode(const std::string& text, bool parse_special = true) const;

  // Decode token IDs back to UTF-8 string
  std::string Decode(const std::vector<int32_t>& ids, bool skip_special = true) const;
  std::string DecodeToken(int32_t id, bool skip_special = true) const;

  // Format Hy-MT chat / translation prompts matching tokenizer.chat_template
  std::string FormatChatPrompt(const std::string& user_prompt,
                               const std::string& system_prompt = "") const;
  std::string FormatTranslatePrompt(const std::string& text,
                                    const std::string& target_lang) const;

 private:
  void InitByteTables();
  void PreTokenize(std::string_view text, std::vector<std::string_view>& out_pieces) const;
  void EncodePiece(std::string_view piece, std::vector<int32_t>& out_ids) const;

  std::vector<std::string> id_to_token_;
  std::vector<int32_t> token_types_;
  std::unordered_map<std::string, int32_t> token_to_id_;
  // Key = (left_token_str + '\0' + right_token_str) -> merge rank (lower = higher priority)
  std::unordered_map<std::string, uint32_t> merge_ranks_;

  // Special tokens sorted by descending length for greedy longest-match splitting
  struct SpecialEntry {
    std::string text;
    int32_t id;
  };
  std::vector<SpecialEntry> special_tokens_;

  int32_t bos_id_ = 120000;
  int32_t eos_id_ = 120020;
  int32_t pad_id_ = 120002;
  int32_t sep_id_ = 120007;

  // GPT-2 byte-level BPE lookup tables
  std::string byte_to_unicode_[256];
  std::unordered_map<uint32_t, uint8_t> unicode_to_byte_;
};

}  // namespace hymt
