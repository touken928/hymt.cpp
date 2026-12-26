#include "engine/translation.h"

#include "tokenizer/bpe_tokenizer.h"

#include <algorithm>
#include <cctype>
#include <string_view>
#include <unordered_set>
#include <utility>

namespace hymt {
namespace {

// Universal 4-bucket vocabulary layout where every target language forms ONE contiguous span:
//   0 CJK          : Hanzi/Kanji and CJK punctuation/fullwidth
//   1 Common       : special/stop, partial UTF-8 bytes, short/non-alpha ASCII, common punctuation
//   2 OtherScripts : all other non-ASCII scripts (Kana, Hangul, LatinExt, Cyrillic, Arabic, etc.)
//   3 AsciiWord    : multi-letter pure-ASCII words (len >= 3, >= 2 letters)
// Spans: ZH=[0..1], JA=[0..2], RU/KO/AR/TH=[1..2], EN/FR/DE/ES=[1..3], raw=[0..3].
enum ScriptBucket : uint8_t {
  kBucketCjk = 0,
  kBucketCommon = 1,
  kBucketOtherScripts = 2,
  kBucketAsciiWord = 3,
};

bool NextUtf8Codepoint(std::string_view s, size_t& i, uint32_t& cp) {
  const uint8_t c = static_cast<uint8_t>(s[i]);
  if (c < 0x80) {
    cp = c;
    i += 1;
    return true;
  }
  const size_t len = (c & 0xE0) == 0xC0 ? 2 : (c & 0xF0) == 0xE0 ? 3 : (c & 0xF8) == 0xF0 ? 4 : 0;
  if (len == 0 || i + len > s.size()) return false;
  cp = c & (0xFFu >> (len + 1));
  for (size_t k = 1; k < len; ++k) {
    const uint8_t ck = static_cast<uint8_t>(s[i + k]);
    if ((ck & 0xC0) != 0x80) return false;
    cp = (cp << 6) | (ck & 0x3F);
  }
  static constexpr uint32_t kMinCp[5] = {0, 0, 0x80, 0x800, 0x10000};
  i += len;
  return cp >= kMinCp[len] && cp <= 0x10FFFF;
}

uint32_t TargetLangBucketMask(std::string_view target_lang) {
  std::string key;
  key.reserve(target_lang.size());
  for (unsigned char c : target_lang) {
    if (!std::isspace(c)) key.push_back(static_cast<char>(std::tolower(c)));
  }
  auto is_any = [&](std::initializer_list<std::string_view> list) {
    return std::find(list.begin(), list.end(), key) != list.end();
  };
  constexpr uint32_t kCommon = 1u << kBucketCommon;
  constexpr uint32_t kCjk = 1u << kBucketCjk;
  constexpr uint32_t kOther = 1u << kBucketOtherScripts;
  constexpr uint32_t kAscii = 1u << kBucketAsciiWord;

  if (is_any({"chinese", "zh", "zh-cn", "zh-tw", "zh-hk", "zh-hans", "zh-hant",
              "simplifiedchinese", "traditionalchinese", "cantonese", "中文", "简体中文",
              "繁体中文", "粤语"})) {
    return kCommon | kCjk;
  }
  if (is_any({"japanese", "ja", "jp", "日语", "日文"})) {
    return kCommon | kCjk | kOther;
  }
  if (is_any({"english", "en", "french", "fr", "german", "de", "spanish", "es", "portuguese",
              "pt", "italian", "it", "dutch", "nl", "polish", "pl", "czech", "cs", "turkish",
              "tr", "vietnamese", "vi", "indonesian", "id", "malay", "ms", "swedish", "sv",
              "norwegian", "no", "danish", "da", "finnish", "fi", "romanian", "ro", "hungarian",
              "hu", "filipino", "tagalog", "tl", "英语", "英文", "法语", "德语", "西班牙语",
              "葡萄牙语", "意大利语", "荷兰语", "波兰语", "捷克语", "土耳其语", "越南语",
              "印尼语", "印度尼西亚语", "马来语", "瑞典语", "菲律宾语"})) {
    return kCommon | kOther | kAscii;
  }
  if (is_any({"russian", "ru", "korean", "ko", "kr", "arabic", "ar", "thai", "th", "hindi", "hi",
              "ukrainian", "uk", "persian", "fa", "urdu", "ur", "greek", "el", "hebrew", "he",
              "bengali", "bn", "burmese", "my", "khmer", "km", "tibetan", "bo", "俄语", "俄文",
              "韩语", "韩文", "阿拉伯语", "泰语", "印地语", "乌克兰语", "波斯语", "希腊语",
              "希伯来语", "藏语"})) {
    return kCommon | kOther;
  }
  return ~0u;
}

}  // namespace

std::string TranslationPrompt(const BpeTokenizer& tokenizer, std::string_view text,
                              std::string_view target_lang) {
  std::string lang_lower(target_lang);
  for (char& c : lang_lower) {
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c + ('a' - 'A'));
  }

  std::string user_msg;
  if (lang_lower == "zh" || lang_lower == "chinese" || target_lang == "中文" ||
      lang_lower == "zh-cn" || lang_lower == "zh-hans") {
    user_msg = "将以下文本翻译为中文，注意只需要输出翻译后的结果，不要额外解释：\n\n";
  } else {
    static constexpr struct {
      const char* alias;
      const char* display;
    } kLangAliases[] = {
        {"en", "English"}, {"ja", "Japanese"}, {"jp", "Japanese"},
        {"ko", "Korean"},  {"kr", "Korean"},   {"fr", "French"},
        {"de", "German"},  {"es", "Spanish"},  {"ru", "Russian"},
    };
    std::string lang_display(target_lang);
    for (const auto& entry : kLangAliases) {
      if (lang_lower == entry.alias) {
        lang_display = entry.display;
        break;
      }
    }
    user_msg = "Translate the following segment into " + lang_display +
               ", without additional explanation.\n\n";
  }

  user_msg.append(text);
  return tokenizer.FormatUserPrompt(std::move(user_msg));
}

std::vector<uint8_t> ClassifyVocabBuckets(const BpeTokenizer& tokenizer, int vocab_size) {
  std::vector<uint8_t> buckets(static_cast<size_t>(vocab_size), kBucketCommon);
  for (int32_t id = 0; id < vocab_size; ++id) {
    if (tokenizer.IsSpecialToken(id) || tokenizer.IsStopToken(id)) continue;
    const auto s = tokenizer.DecodeToken(id, false);
    if (s.empty()) continue;

    bool all_ascii = true, has_cjk = false, has_other = false, valid_utf8 = true;
    int ascii_letters = 0;
    for (size_t i = 0; i < s.size();) {
      uint32_t cp = 0;
      if (!NextUtf8Codepoint(s, i, cp)) {
        valid_utf8 = false;
        break;
      }
      if (cp < 0x80) {
        if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) ++ascii_letters;
        continue;
      }
      all_ascii = false;
      if ((cp >= 0x00A0 && cp <= 0x00BF) || (cp >= 0x2000 && cp <= 0x20CF) ||
          (cp >= 0x2190 && cp <= 0x21FF)) {
        continue;
      }
      if ((cp >= 0x4E00 && cp <= 0x9FFF) || (cp >= 0x3400 && cp <= 0x4DBF) ||
          (cp >= 0x3000 && cp <= 0x303F) || (cp >= 0xFF00 && cp <= 0xFFEF) ||
          (cp >= 0x20000 && cp <= 0x2A6DF)) {
        has_cjk = true;
      } else {
        has_other = true;
      }
    }
    if (!valid_utf8) {
      buckets[id] = kBucketCommon;
    } else if (all_ascii) {
      buckets[id] = (ascii_letters >= 2 && s.size() >= 3) ? kBucketAsciiWord : kBucketCommon;
    } else if (has_other) {
      buckets[id] = kBucketOtherScripts;
    } else if (has_cjk) {
      buckets[id] = kBucketCjk;
    }
  }
  return buckets;
}

VocabFilter TranslationFilter(const BpeTokenizer& tokenizer, const std::vector<uint8_t>& vocab_buckets,
                              const std::vector<int32_t>& prompt_ids, std::string_view source_text,
                              std::string_view target_lang) {
  const uint32_t bucket_mask = TargetLangBucketMask(target_lang);
  if (bucket_mask == ~0u || vocab_buckets.empty()) return {};

  std::vector<int32_t> extras;
  auto add_id = [&](int32_t id) {
    if (id >= 0 && static_cast<size_t>(id) < vocab_buckets.size() &&
        !(bucket_mask & (1u << vocab_buckets[id]))) {
      extras.push_back(id);
    }
  };
  for (int32_t id : prompt_ids) add_id(id);

  // When English word tokens are pruned, preserve both no-space and leading-space forms of
  // source ASCII identifiers so code/paths/names remain exact.
  if (!(bucket_mask & (1u << kBucketAsciiWord))) {
    std::unordered_set<std::string> seen;
    for (size_t i = 0; i < source_text.size() && seen.size() < 256;) {
      if (!std::isalnum(static_cast<unsigned char>(source_text[i]))) {
        ++i;
        continue;
      }
      const size_t start = i;
      int letters = 0;
      while (i < source_text.size() && std::isalnum(static_cast<unsigned char>(source_text[i]))) {
        if (std::isalpha(static_cast<unsigned char>(source_text[i]))) ++letters;
        ++i;
      }
      if (letters >= 2 && i - start >= 3) {
        std::string word(source_text.substr(start, i - start));
        if (seen.insert(word).second) {
          for (int32_t id : tokenizer.Encode(word, false)) add_id(id);
          for (int32_t id : tokenizer.Encode(" " + word, false)) add_id(id);
        }
      }
    }
  }
  std::sort(extras.begin(), extras.end());
  extras.erase(std::unique(extras.begin(), extras.end()), extras.end());
  return {bucket_mask, std::move(extras)};
}

}  // namespace hymt
