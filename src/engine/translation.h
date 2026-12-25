#pragma once

#include "model/vocab_filter.h"

#include <string>
#include <vector>

namespace hymt {

class BpeTokenizer;

std::vector<uint8_t> ClassifyVocabBuckets(const BpeTokenizer& tokenizer, int vocab_size);
VocabFilter TranslationFilter(const BpeTokenizer& tokenizer, const std::vector<uint8_t>& buckets,
                              const std::vector<int32_t>& prompt, const std::string& source,
                              const std::string& target_lang);

}  // namespace hymt
