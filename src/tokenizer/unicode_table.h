#pragma once

#include <cstddef>
#include <cstdint>

namespace hymt {

// Lightweight Unicode codepoint classification for zero-regex BPE pre-tokenization.
// Covers ASCII, Latin, Greek, Cyrillic, Arabic, Hebrew, Devanagari, Thai,
// CJK Unified Ideographs, Hiragana, Katakana, Hangul, and common punctuation/whitespace.

enum class CpClass : uint8_t {
  Other = 0,
  Letter = 1,
  Number = 2,
  Space = 3,    // Horizontal whitespace (not \r or \n)
  Newline = 4,  // \r or \n
};

struct CpRange {
  uint32_t lo;
  uint32_t hi;
};

// Sorted non-overlapping ranges for Unicode Letter (\p{L}) beyond ASCII
static constexpr CpRange kUnicodeLetterRanges[] = {
    {0x00AA, 0x00AA}, {0x00B5, 0x00B5}, {0x00BA, 0x00BA}, {0x00C0, 0x00D6},
    {0x00D8, 0x00F6}, {0x00F8, 0x02C1}, {0x02C6, 0x02D1}, {0x02E0, 0x02E4},
    {0x0370, 0x0374}, {0x0376, 0x0377}, {0x037A, 0x037D}, {0x0386, 0x0386},
    {0x0388, 0x038A}, {0x038C, 0x038C}, {0x038E, 0x03A1}, {0x03A3, 0x03F5},
    {0x03F7, 0x0481}, {0x048A, 0x052F}, {0x0531, 0x0556}, {0x0560, 0x0588},
    {0x05D0, 0x05EA}, {0x0620, 0x064A}, {0x066E, 0x066F}, {0x0671, 0x06D3},
    {0x06D5, 0x06D5}, {0x06E5, 0x06E6}, {0x06EE, 0x06EF}, {0x06FA, 0x06FC},
    {0x0710, 0x0710}, {0x0712, 0x072F}, {0x074D, 0x07A5}, {0x0904, 0x0939},
    {0x0958, 0x0961}, {0x0971, 0x0980}, {0x0985, 0x09B9}, {0x0A05, 0x0A39},
    {0x0A85, 0x0AB9}, {0x0B05, 0x0B39}, {0x0B83, 0x0BB9}, {0x0C05, 0x0C39},
    {0x0C85, 0x0CB9}, {0x0D05, 0x0D3A}, {0x0E01, 0x0E30}, {0x0E32, 0x0E33},
    {0x0E40, 0x0E46}, {0x0E81, 0x0EB0}, {0x0F40, 0x0F6C}, {0x1000, 0x102A},
    {0x10A0, 0x10FA}, {0x1100, 0x1248}, {0x1E00, 0x1FBC}, {0x1FC2, 0x1FCC},
    {0x1FD0, 0x1FDB}, {0x1FE0, 0x1FEC}, {0x1FF2, 0x1FFC}, {0x2102, 0x2102},
    {0x2107, 0x2107}, {0x210A, 0x2113}, {0x2115, 0x2115}, {0x2119, 0x211D},
    {0x2124, 0x2124}, {0x2126, 0x2126}, {0x2128, 0x2128}, {0x212A, 0x212D},
    {0x212F, 0x2139}, {0x213C, 0x213F}, {0x2145, 0x2149}, {0x2C00, 0x2CE4},
    {0x3005, 0x3007}, {0x3021, 0x3029}, {0x3031, 0x3035}, {0x3038, 0x303C},
    {0x3041, 0x3096}, {0x309D, 0x309F}, {0x30A1, 0x30FA}, {0x30FC, 0x30FF},
    {0x3105, 0x312F}, {0x3131, 0x318E}, {0x31A0, 0x31BF}, {0x31F0, 0x31FF},
    {0x3400, 0x4DBF}, {0x4E00, 0x9FFF}, {0xA000, 0xA48C}, {0xAC00, 0xD7A3},
    {0xF900, 0xFAFF}, {0xFB00, 0xFB4F}, {0xFB50, 0xFBB1}, {0xFBD3, 0xFD3D},
    {0xFD50, 0xFDFB}, {0xFE70, 0xFEFC}, {0xFF21, 0xFF3A}, {0xFF41, 0xFF5A},
    {0xFF66, 0xFFBE}, {0xFFC2, 0xFFDC}, {0x20000, 0x2EE5F}, {0x30000, 0x323AF},
};

static constexpr CpRange kUnicodeNumberRanges[] = {
    {0x00B2, 0x00B3}, {0x00B9, 0x00B9}, {0x00BC, 0x00BE}, {0x0660, 0x0669},
    {0x06F0, 0x06F9}, {0x0966, 0x096F}, {0x09E6, 0x09EF}, {0x0E50, 0x0E59},
    {0x2070, 0x2070}, {0x2074, 0x2079}, {0x2080, 0x2089}, {0x2150, 0x2189},
    {0xFF10, 0xFF19},
};

inline bool InRanges(uint32_t cp, const CpRange* ranges, size_t count) {
  size_t lo = 0;
  size_t hi = count;
  while (lo < hi) {
    size_t mid = lo + (hi - lo) / 2;
    if (cp < ranges[mid].lo) {
      hi = mid;
    } else if (cp > ranges[mid].hi) {
      lo = mid + 1;
    } else {
      return true;
    }
  }
  return false;
}

inline CpClass ClassifyCodepoint(uint32_t cp) {
  if (cp < 0x80) {
    if (cp == '\n' || cp == '\r') return CpClass::Newline;
    if (cp == ' ' || cp == '\t' || cp == '\v' || cp == '\f') return CpClass::Space;
    if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return CpClass::Letter;
    if (cp >= '0' && cp <= '9') return CpClass::Number;
    return CpClass::Other;
  }
  if (cp == 0x0085 || cp == 0x2028 || cp == 0x2029) return CpClass::Newline;
  if (cp == 0x00A0 || cp == 0x1680 || (cp >= 0x2000 && cp <= 0x200A) ||
      cp == 0x202F || cp == 0x205F || cp == 0x3000) {
    return CpClass::Space;
  }
  if (InRanges(cp, kUnicodeLetterRanges, sizeof(kUnicodeLetterRanges) / sizeof(CpRange))) {
    return CpClass::Letter;
  }
  if (InRanges(cp, kUnicodeNumberRanges, sizeof(kUnicodeNumberRanges) / sizeof(CpRange))) {
    return CpClass::Number;
  }
  return CpClass::Other;
}

// Decode one UTF-8 codepoint starting at s[pos]; advances pos by 1..4 bytes.
inline uint32_t DecodeUtf8(const char* s, size_t len, size_t& pos) {
  const uint8_t c0 = static_cast<uint8_t>(s[pos]);
  if (c0 < 0x80) {
    pos += 1;
    return c0;
  }
  if ((c0 & 0xE0) == 0xC0 && pos + 1 < len) {
    uint32_t cp = ((c0 & 0x1Fu) << 6) | (static_cast<uint8_t>(s[pos + 1]) & 0x3Fu);
    pos += 2;
    return cp;
  }
  if ((c0 & 0xF0) == 0xE0 && pos + 2 < len) {
    uint32_t cp = ((c0 & 0x0Fu) << 12) |
                  ((static_cast<uint8_t>(s[pos + 1]) & 0x3Fu) << 6) |
                  (static_cast<uint8_t>(s[pos + 2]) & 0x3Fu);
    pos += 3;
    return cp;
  }
  if ((c0 & 0xF8) == 0xF0 && pos + 3 < len) {
    uint32_t cp = ((c0 & 0x07u) << 18) |
                  ((static_cast<uint8_t>(s[pos + 1]) & 0x3Fu) << 12) |
                  ((static_cast<uint8_t>(s[pos + 2]) & 0x3Fu) << 6) |
                  (static_cast<uint8_t>(s[pos + 3]) & 0x3Fu);
    pos += 4;
    return cp;
  }
  pos += 1;
  return 0xFFFD;
}

inline void EncodeUtf8(uint32_t cp, char* out, size_t& out_len) {
  if (cp < 0x80) {
    out[0] = static_cast<char>(cp);
    out_len = 1;
  } else if (cp < 0x800) {
    out[0] = static_cast<char>(0xC0 | (cp >> 6));
    out[1] = static_cast<char>(0x80 | (cp & 0x3F));
    out_len = 2;
  } else if (cp < 0x10000) {
    out[0] = static_cast<char>(0xE0 | (cp >> 12));
    out[1] = static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
    out[2] = static_cast<char>(0x80 | (cp & 0x3F));
    out_len = 3;
  } else {
    out[0] = static_cast<char>(0xF0 | (cp >> 18));
    out[1] = static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
    out[2] = static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
    out[3] = static_cast<char>(0x80 | (cp & 0x3F));
    out_len = 4;
  }
}

}  // namespace hymt
