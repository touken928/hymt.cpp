#include "model/lm_head.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "model/forward.h"

namespace hymt {
namespace {
constexpr int kTile = 8;
constexpr int kCandidates = Sampler::Candidates{}.size();

// Fit the four levels {-3,-1,1,3} per block by alternating assignment
// and least-squares scale updates. Never change the tied embedding.
void Pack(const float* x, int valid, kernels::CoarseQ2::Row::Block dst) {
  float d = 0;
  for (int i = 0; i < valid; ++i) d += std::abs(x[i]);
  d *= 0.625f / valid;
  for (int pass = 0; pass < 5; ++pass) {
    float xy = 0, yy = 0;
    for (int i = 0; i < valid; ++i) {
      const float a = std::abs(x[i]);
      const float q = a > 2 * d ? 3.f : 1.f;
      xy += a * q;
      yy += q * q;
    }
    const float next = xy / yy;
    if (next == d) break;  // A fixed scale produces identical assignments on every later pass.
    d = next;
  }
  dst.d = Fp32ToFp16(d);
  for (int i = 0; i < kQk2_0C / 4; ++i) {
    int byte = 0;
    for (int j = 0; j < 4; ++j) {
      const float v = x[4 * i + j];
      const int mag = std::abs(v) > 2 * d;
      byte |= (v < 0 ? 1 - mag : 2 + mag) << (2 * j);
    }
    dst.qs[i] = static_cast<uint8_t>(byte);
  }
}

void CollectExtraRows(const VocabFilter* filter, const int32_t* v2r, size_t total_rows,
                      size_t row_begin, size_t row_end, std::vector<int32_t>& out) {
  out.clear();
  if (filter) {
    for (int32_t vid : filter->extra_tokens) {
      if (vid < 0 || static_cast<size_t>(vid) >= total_rows) continue;
      const size_t row = static_cast<size_t>(v2r[vid]);
      if (row < row_begin || row >= row_end) out.push_back(static_cast<int32_t>(row));
    }
  }
  std::sort(out.begin(), out.end());
  out.erase(std::unique(out.begin(), out.end()), out.end());
}

// Compute the minimal contiguous row span covering all enabled buckets in `mask`.
void ResolveSpan(uint32_t mask, int num_buckets, const size_t* begin, size_t total,
                 size_t& out_begin, size_t& out_end) {
  out_begin = 0;
  out_end = total;
  const uint32_t all = num_buckets >= 32 ? ~0u : ((1u << num_buckets) - 1u);
  if (mask == 0 || (mask & all) == all) return;
  size_t lo = total, hi = 0;
  for (int b = 0; b < num_buckets; ++b) {
    if ((mask & (1u << b)) && begin[b] < begin[b + 1]) {
      lo = std::min(lo, begin[b]);
      hi = std::max(hi, begin[b + 1]);
    }
  }
  if (lo < hi && hi - lo >= static_cast<size_t>(kCandidates)) {
    out_begin = lo;
    out_end = hi;
  }
}
}  // namespace

// Keep the worst candidate at the root. Smaller vocabulary IDs win ties.
void LmHead::TopK::Push(Candidate cand) {
  if (count < kCandidates) {
    heap[count++] = cand;
    if (count == kCandidates) std::make_heap(heap, heap + count);
    return;
  }
  if (!(cand < heap[0])) return;
  int pos = 0;
  for (;;) {
    const int left = 2 * pos + 1;
    if (left >= kCandidates) break;
    const int right = left + 1;
    const int worst = (right < kCandidates && heap[left] < heap[right]) ? right : left;
    if (!(cand < heap[worst])) break;
    heap[pos] = heap[worst];
    pos = worst;
  }
  heap[pos] = cand;
}

void LmHead::TopK::Add(const float* scores, size_t begin, size_t end, const int32_t* r2v) {
  size_t r = begin;
  for (; r < end && count < kCandidates; ++r)
    Push({scores[r - begin], r2v ? r2v[r] : static_cast<int32_t>(r)});
  if (r >= end) return;
  float thresh = heap[0].score;
  for (; r < end; ++r) {
    const float score = scores[r - begin];
    if (score >= thresh) {
      Push({score, r2v ? r2v[r] : static_cast<int32_t>(r)});
      thresh = heap[0].score;
    }
  }
}

void LmHead::Init(const TensorView& output, hwy::ThreadPool& pool,
                  const std::vector<uint8_t>* row_buckets) {
  full_ = output;
  coarse_ = {};
  packed_.reset();
  row_to_vocab_.clear();
  vocab_to_row_.clear();
  num_buckets_ = 1;
  bucket_begin_[0] = 0;
  bucket_begin_[1] = output.rows;
  if (output.type == GgmlType::Q2_0C || output.rows <= kCandidates) return;

  if (row_buckets && row_buckets->size() == output.rows) {
    int max_b = 0;
    size_t counts[kMaxBuckets] = {};
    for (uint8_t raw : *row_buckets) {
      const int b = std::min<int>(raw, kMaxBuckets - 1);
      ++counts[b];
      max_b = std::max(max_b, b);
    }
    num_buckets_ = max_b + 1;
    for (int b = 0; b < num_buckets_; ++b) bucket_begin_[b + 1] = bucket_begin_[b] + counts[b];
    size_t cur[kMaxBuckets];
    std::copy_n(bucket_begin_, num_buckets_, cur);
    row_to_vocab_.resize(output.rows);
    vocab_to_row_.resize(output.rows);
    for (size_t id = 0; id < output.rows; ++id) {
      const int b = std::min<int>((*row_buckets)[id], kMaxBuckets - 1);
      const size_t r = cur[b]++;
      row_to_vocab_[r] = static_cast<int32_t>(id);
      vocab_to_row_[id] = static_cast<int32_t>(r);
    }
  }

  heaps_.resize(std::max(Scratchpad::kDecodeSlots, pool.NumWorkers()));
  const size_t blocks = (output.cols + kQk2_0C - 1) / kQk2_0C;
  const size_t cols = blocks * kQk2_0C;
  auto scratch = hwy::AllocateAligned<float>(pool.NumWorkers() * cols);
  gathered_ = hwy::AllocateAligned<uint8_t>(pool.NumWorkers() * kTile * output.row_bytes);
  const size_t groups = (output.rows + 3) / 4;
  packed_ = hwy::AllocateAligned<kernels::Q2Quad>(groups * blocks);
  if (!scratch || !gathered_ || !packed_) return;
  coarse_ = {packed_.get(), static_cast<int>(blocks)};
  pool.Run(0, output.rows, [&](uint64_t r, size_t worker) {
    float* x = scratch.get() + worker * cols;
    std::fill(x + output.cols, x + cols, 0.f);
    const size_t vid = row_to_vocab_.empty() ? r : static_cast<size_t>(row_to_vocab_[r]);
    kernels::DequantizeRow(output.type, output.RowPtr(vid), x, static_cast<int>(output.cols));
    const auto row = coarse_[r];
    for (int b = 0; b < coarse_.blocks; ++b) {
      const size_t offset = static_cast<size_t>(b) * kQk2_0C;
      Pack(x + offset, std::min<size_t>(kQk2_0C, output.cols - offset), row[b]);
    }
  });
}

const Sampler::Candidates* LmHead::Run(hwy::ThreadPool& pool, Scratchpad& sp,
                                       const std::vector<LmHeadInput>& inputs) {
  const int count = static_cast<int>(inputs.size());
  if (!count) return nullptr;
  // Share one full weight pass if any request needs the sampling distribution.
  const auto needs_full = [](const LmHeadInput& in) { return !in.sampler.IsGreedy(); };
  if (!coarse_.groups || std::any_of(inputs.begin(), inputs.end(), needs_full)) {
    ProjectLogits(full_, sp.xb.get(), sp, pool, count);
    return nullptr;
  }

  const size_t cols = static_cast<size_t>(coarse_.blocks) * kQk2_0C;
  const float* input = sp.xb.get();
  if (cols != full_.cols) {
    for (int t = 0; t < count; ++t) {
      float* dst = sp.x.get() + t * cols;
      std::copy_n(input + t * full_.cols, full_.cols, dst);
      std::fill(dst + full_.cols, dst + cols, 0.f);
    }
    input = sp.x.get();
  }

  const int32_t* r2v = row_to_vocab_.empty() ? nullptr : row_to_vocab_.data();
  const int32_t* v2r = vocab_to_row_.empty() ? nullptr : vocab_to_row_.data();
  size_t row_begin = 0, row_end = full_.rows;
  if (r2v) {
    uint32_t mask = 0;
    for (const auto& in : inputs)
      mask |= in.filter && in.filter->bucket_mask ? in.filter->bucket_mask : ~0u;
    ResolveSpan(mask, num_buckets_, bucket_begin_, full_.rows, row_begin, row_end);
  }
  const size_t active_rows = row_end - row_begin;

  // Reserve distinct activation slots so exact scoring never overwrites a coarse input.
  uint8_t* q = sp.q_buf.get();
  uint8_t* q_verify_base = q + count * sp.q_stride;
  static_assert(2 * Scratchpad::kDecodeSlots <= Scratchpad::kPrefillBatch);
  const bool tiled = count > kSmallBatchMax;
  int32_t penalties[Scratchpad::kDecodeSlots][128];
  size_t penalty_count[Scratchpad::kDecodeSlots];
  for (int t = 0; t < count; ++t) {
    QuantizeTokenForBatch(GgmlType::Q2_0C, input + t * cols, static_cast<int>(cols),
                          q, sp.q_stride, t, count);
    kernels::QuantizeInputFor(full_.type, sp.xb.get() + t * full_.cols, static_cast<int>(full_.cols),
                              q_verify_base + t * sp.q_stride);
    penalty_count[t] =
        inputs[t].sampler.CollectPenalizedRows(static_cast<int>(full_.rows), v2r, penalties[t]);
  }

  const size_t workers = pool.NumWorkers();
  const size_t g0 = row_begin / 16;
  const size_t groups = (row_end + 15) / 16 - g0;
  const size_t tasks = std::min(groups, (workers + 1) * (count == 1 ? 48 : 8));
  // Single-token projection uses one heap per worker. A batch uses one per token.
  const size_t heaps = count == 1 ? workers : static_cast<size_t>(count);
  if (heaps_.size() < heaps) heaps_.resize(heaps);
  for (size_t i = 0; i < heaps; ++i) heaps_[i].count = 0;
  auto collect = [&](TopK& top, int t, float* scores, size_t begin, size_t end) {
    auto* last = penalties[t] + penalty_count[t];
    auto* pen = std::lower_bound(penalties[t], last, static_cast<int32_t>(begin));
    for (; pen != last && *pen < static_cast<int32_t>(end); ++pen) {
      float& score = scores[*pen - begin];
      score = inputs[t].sampler.ApplyPenalty(score);
    }
    top.Add(scores, begin, end, r2v);
  };
  pool.Run(0, tasks, [&](size_t i, size_t worker) {
    const size_t lo = std::max(row_begin, (g0 + groups * i / tasks) * 16);
    const size_t hi = std::min(row_end, (g0 + groups * (i + 1) / tasks) * 16);
    if (count == 1) {
      // Score in L1-resident chunks to avoid dirtying sp.logits across workers.
      alignas(64) float buf[256];
      for (size_t r = lo; r < hi;) {
        const size_t end = std::min((r + 256) & ~size_t{3}, hi);
        kernels::ProjectCoarseQ2(coarse_, r, end, q, 1, buf, 0);
        collect(heaps_[worker], 0, buf, r, end);
        r = end;
      }
      return;
    }
    float* dst = sp.logits.get() + lo;
    if (tiled) {
      kernels::ProjectCoarseQ2(coarse_, lo, hi, q, count, dst, full_.rows);
    } else {
      for (int t = 0; t < count; ++t)
        kernels::ProjectCoarseQ2(coarse_, lo, hi, q + t * sp.q_stride, 1,
                                 dst + t * full_.rows, 0);
    }
  });

  if (count == 1) {
    for (size_t w = 1; w < workers; ++w)
      for (int i = 0; i < heaps_[w].count; ++i) heaps_[0].Push(heaps_[w].heap[i]);
  } else {
    pool.Run(0, static_cast<uint64_t>(count), [&](uint64_t t, size_t) {
      collect(heaps_[t], static_cast<int>(t), sp.logits.get() + t * full_.rows + row_begin,
              row_begin, row_end);
    });
  }

  for (int t = 0; t < count; ++t) {
    if (v2r && active_rows < full_.rows) {
      CollectExtraRows(inputs[t].filter, v2r, full_.rows, row_begin, row_end, extra_rows_);
      uint8_t* token = q + t * sp.q_stride;
      if (tiled && !extra_rows_.empty())
        kernels::QuantizeInputFor(GgmlType::Q2_0C, input + t * cols, static_cast<int>(cols), token);
      for (int32_t row : extra_rows_) {
        float score;
        kernels::ProjectCoarseQ2(coarse_, row, row + 1, token, 1, &score, 0);
        collect(heaps_[t], t, &score, row, row + 1);
      }
    }
    for (int i = 0; i < kCandidates; ++i) candidates_[t][i] = heaps_[t].heap[i].vocab;
  }

  // Keep the same multi-row kernels as the full projection (notably Q4_K).
  constexpr int tiles = kCandidates / kTile;
  static_assert(kCandidates % kTile == 0);
  pool.Run(0, static_cast<uint64_t>(count * tiles), [&](uint64_t i, size_t worker) {
    const size_t t = i / tiles;
    const auto* rows = candidates_[t].data() + (i % tiles) * kTile;
    uint8_t* tile = gathered_.get() + worker * kTile * full_.row_bytes;
    for (int j = 0; j < kTile; ++j)
      std::memcpy(tile + j * full_.row_bytes, full_.RowPtr(rows[j]), full_.row_bytes);
    float exact[kTile];
    kernels::DispatchMatVecRows(full_.type, tile, full_.row_bytes, kTile,
                                q_verify_base + t * sp.q_stride,
                                static_cast<int>(full_.cols), exact);
    // Overwrite the penalized estimates so Sample applies the penalty once to exact scores.
    float* scores = sp.logits.get() + t * full_.rows;
    for (int j = 0; j < kTile; ++j) scores[rows[j]] = exact[j];
  });
  return candidates_;
}

}  // namespace hymt
