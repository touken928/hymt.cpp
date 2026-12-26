#pragma once

#include "model/sampler.h"

#include <string>
#include <string_view>
#include <vector>

namespace hymt {

class BpeTokenizer;

std::string TranslationPrompt(const BpeTokenizer& tokenizer, std::string_view text,
                              std::string_view target_lang);

std::vector<uint8_t> ClassifyVocabBuckets(const BpeTokenizer& tokenizer, int vocab_size);
VocabFilter TranslationFilter(const BpeTokenizer& tokenizer, const std::vector<uint8_t>& buckets,
                              const std::vector<int32_t>& prompt, std::string_view source,
                              std::string_view target_lang);

}  // namespace hymt
