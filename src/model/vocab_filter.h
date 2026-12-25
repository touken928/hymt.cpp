#pragma once

#include <cstdint>
#include <vector>

namespace hymt {

// 0 and ~0u enable all buckets. Extra IDs are scored even outside the active span.
struct VocabFilter {
  uint32_t bucket_mask = ~0u;
  std::vector<int32_t> extra_tokens;
};

}  // namespace hymt
