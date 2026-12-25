#include "model/lm_head.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>

#include "kernels/kernels.h"
#include "model/forward.h"

namespace hymt {
namespace {
constexpr int kTile = 8;
constexpr int kCandidates = Sampler::Candidates{}.size();

// Fit the four levels {-3,-1,1,3} per block by alternating assignment
// and least-squares scale updates. Never change the tied embedding.
void Pack(const float* x, int valid, BlockQ2_0C& dst) {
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

struct RowBetter {
  const float* scores;
  const int32_t* r2v;
  bool operator()(int32_t a, int32_t b) const {
    if (scores[a] != scores[b]) return scores[a] > scores[b];
    return (r2v ? r2v[a] : a) < (r2v ? r2v[b] : b);
  }
};

template <class Cand>
struct ScoredBetter {
  bool operator()(const Cand& a, const Cand& b) const {
    if (a.score != b.score) return a.score > b.score;
    return a.vocab < b.vocab;
  }
};

template <class Cand>
inline void HeapReplaceRoot(Cand* heap, int k, Cand val) {
  const ScoredBetter<Cand> better{};
  int pos = 0;
  for (;;) {
    const int left = 2 * pos + 1;
    if (left >= k) break;
    const int right = left + 1;
    const int worst = (right < k && better(heap[left], heap[right])) ? right : left;
    if (!better(val, heap[worst])) break;
    heap[pos] = heap[worst];
    pos = worst;
  }
  heap[pos] = val;
}

template <class Cand>
inline void PushTopK(Cand* heap, int& count, Cand cand) {
  const ScoredBetter<Cand> better{};
  if (count < kCandidates) {
    heap[count++] = cand;
    if (count == kCandidates) std::make_heap(heap, heap + kCandidates, better);
  } else if (better(cand, heap[0])) {
    HeapReplaceRoot(heap, kCandidates, cand);
  }
}

void Select(const float* scores, const int32_t* r2v, int begin, int end, int32_t* ids) {
  const RowBetter better{scores, r2v};
  auto* last = ids + kCandidates;
  std::iota(ids, last, begin);
  std::make_heap(ids, last, better);
  for (int i = begin + kCandidates; i < end; ++i) {
    if (!better(i, ids[0])) continue;
    std::pop_heap(ids, last, better);
    ids[kCandidates - 1] = i;
    std::push_heap(ids, last, better);
  }
}

void AppendUniqueExtraRows(const VocabFilter* filter, const int32_t* v2r, size_t total_rows,
                           size_t row_begin, size_t row_end, std::vector<int32_t>& out) {
  const size_t start = out.size();
  if (filter) {
    for (int32_t vid : filter->extra_tokens) {
      if (vid < 0 || static_cast<size_t>(vid) >= total_rows) continue;
      const size_t row = static_cast<size_t>(v2r[vid]);
      if (row < row_begin || row >= row_end) out.push_back(static_cast<int32_t>(row));
    }
  }
  if (out.size() > start) {
    auto beg = out.begin() + static_cast<ptrdiff_t>(start);
    std::sort(beg, out.end());
    out.erase(std::unique(beg, out.end()), out.end());
  }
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

void LmHead::Init(const TensorView& output, hwy::ThreadPool& pool,
                  const std::vector<uint8_t>* row_buckets) {
  full_ = output;
  coarse_ = {};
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

  partial_.resize(pool.NumWorkers() * kCandidates);
  worker_heaps_.resize(std::max<size_t>(1, pool.NumWorkers()));
  const size_t blocks = (output.cols + kQk2_0C - 1) / kQk2_0C;
  const size_t cols = blocks * kQk2_0C;
  auto scratch = hwy::AllocateAligned<float>(pool.NumWorkers() * cols);
  gathered_ = hwy::AllocateAligned<uint8_t>(pool.NumWorkers() * kTile * output.row_bytes);
  packed_ = hwy::AllocateAligned<BlockQ2_0C>(output.rows * blocks);
  if (!scratch || !gathered_ || !packed_) return;
  pool.Run(0, output.rows, [&](uint64_t r, size_t worker) {
    float* x = scratch.get() + worker * cols;
    std::fill(x + output.cols, x + cols, 0.f);
    const size_t vid = row_to_vocab_.empty() ? r : static_cast<size_t>(row_to_vocab_[r]);
    kernels::DequantizeRow(output.type, output.RowPtr(vid), x, output.cols);
    for (size_t b = 0; b < blocks; ++b) {
      const size_t offset = b * kQk2_0C;
      Pack(x + offset, std::min<size_t>(kQk2_0C, output.cols - offset), packed_[r * blocks + b]);
    }
  });
  coarse_ = {reinterpret_cast<const uint8_t*>(packed_.get()), cols, output.rows, GgmlType::Q2_0C,
             blocks * sizeof(BlockQ2_0C)};
}

const Sampler::Candidates* LmHead::Run(hwy::ThreadPool& pool, Scratchpad& sp,
                                       const std::vector<LmHeadInput>& inputs) {
  const int count = static_cast<int>(inputs.size());
  if (!count) return nullptr;
  // Share one full weight pass if any request needs the sampling distribution.
  const auto needs_full = [](const LmHeadInput& in) { return !in.sampler.IsGreedy(); };
  if (!coarse_.Valid() || std::any_of(inputs.begin(), inputs.end(), needs_full)) {
    ProjectLogits(full_, sp.xb.get(), sp, pool, count);
    return nullptr;
  }

  const float* input = sp.xb.get();
  if (coarse_.cols != full_.cols) {
    for (int t = 0; t < count; ++t) {
      float* dst = sp.x.get() + t * coarse_.cols;
      std::copy_n(input + t * full_.cols, full_.cols, dst);
      std::fill(dst + full_.cols, dst + coarse_.cols, 0.f);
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

  const uint8_t* q_verify_base = sp.q_buf.get();
  if (count == 1) {
    // Single-token decode fast path: fuse coarse Q2_0C projection, on-the-fly repetition
    // penalty, and per-worker L1 Top-128 selection into one ThreadPool barrier.
    const size_t n_workers = std::max<size_t>(1, pool.NumWorkers());
    if (worker_heaps_.size() < n_workers) worker_heaps_.resize(n_workers);
    for (size_t w = 0; w < n_workers; ++w) worker_heaps_[w].count = 0;

    uint8_t* q_coarse = sp.q_buf.get();
    uint8_t* q_full = q_coarse + sp.q_stride;
    q_verify_base = q_full;
    kernels::QuantizeInputFor(GgmlType::Q2_0C, input, static_cast<int>(coarse_.cols), q_coarse);
    kernels::QuantizeInputFor(full_.type, sp.xb.get(), static_cast<int>(full_.cols), q_full);

    int32_t pen_rows[128];
    const size_t pen_count =
        inputs[0].sampler.CollectPenalizedRows(static_cast<int>(full_.rows), v2r, pen_rows);
    const float pen = inputs[0].sampler.RepetitionPenalty();

    constexpr size_t kChunk = 256;
    const uint64_t total_b = (active_rows + 15) / 16;
    const uint64_t tasks = std::min((static_cast<uint64_t>(n_workers) + 1) * 48, total_b);
    const ScoredBetter<ScoredCand> better{};

    pool.Run(0, tasks, [&](uint64_t tid, size_t worker) {
      const size_t task_r0 = row_begin + static_cast<size_t>((total_b * tid) / tasks) * 16;
      const size_t task_r1 = std::min(row_begin + static_cast<size_t>((total_b * (tid + 1)) / tasks) * 16, row_end);
      if (task_r0 >= task_r1) return;

      WorkerHeap& wh = worker_heaps_[worker];
      size_t pi = pen_count;
      if (pen_count > 0 && pen_rows[pen_count - 1] >= static_cast<int32_t>(task_r0)) {
        pi = static_cast<size_t>(
            std::lower_bound(pen_rows, pen_rows + pen_count, static_cast<int32_t>(task_r0)) - pen_rows);
      }

      alignas(64) float chunk_scores[kChunk];
      for (size_t r = task_r0; r < task_r1; r += kChunk) {
        const size_t len = std::min(kChunk, task_r1 - r);
        kernels::MatVecRowsQ2_0C(coarse_.RowPtr(r), coarse_.row_bytes, len, q_coarse,
                                 static_cast<int>(coarse_.cols), chunk_scores);

        const int32_t r_end_i32 = static_cast<int32_t>(r + len);
        while (pi < pen_count && pen_rows[pi] < r_end_i32) {
          float& val = chunk_scores[static_cast<size_t>(pen_rows[pi]) - r];
          val = val > 0.0f ? val / pen : val * pen;
          ++pi;
        }

        size_t j = 0;
        while (j < len && wh.count < kCandidates) {
          const int32_t row = static_cast<int32_t>(r + j);
          PushTopK(wh.heap, wh.count, {chunk_scores[j], r2v ? r2v[row] : row});
          ++j;
        }
        if (j < len) {
          float thresh = wh.heap[0].score;
          for (; j < len; ++j) {
            const float s = chunk_scores[j];
            if (!(s < thresh)) {
              const int32_t row = static_cast<int32_t>(r + j);
              const ScoredCand cand{s, r2v ? r2v[row] : row};
              if (better(cand, wh.heap[0])) {
                HeapReplaceRoot(wh.heap, kCandidates, cand);
                thresh = wh.heap[0].score;
              }
            }
          }
        }
      }
    });

    ScoredCand top[kCandidates];
    int top_count = 0;
    for (size_t w = 0; w < n_workers; ++w) {
      for (int k = 0; k < worker_heaps_[w].count; ++k) PushTopK(top, top_count, worker_heaps_[w].heap[k]);
    }

    if (v2r && active_rows < full_.rows) {
      extra_rows_.clear();
      AppendUniqueExtraRows(inputs[0].filter, v2r, full_.rows, row_begin, row_end, extra_rows_);
      for (int32_t row : extra_rows_) {
        float score = 0.0f;
        kernels::MatVecRowsQ2_0C(coarse_.RowPtr(row), coarse_.row_bytes, 1, q_coarse,
                                 static_cast<int>(coarse_.cols), &score);
        if (pen_count > 0 && std::binary_search(pen_rows, pen_rows + pen_count, row)) {
          score = score > 0.0f ? score / pen : score * pen;
        }
        PushTopK(top, top_count, {score, r2v ? r2v[row] : row});
      }
    }

    for (int i = 0; i < kCandidates; ++i) candidates_[0][i] = top[i].vocab;
  } else {
    ProjectLogits(coarse_, input, sp, pool, count, row_begin, row_end);

    extra_rows_.clear();
    size_t extra_off[Scratchpad::kPrefillBatch + 1] = {};
    if (v2r && active_rows < full_.rows) {
      const size_t q_blocks = coarse_.cols / kActQ2_0CBlock;
      if (q_extra_.size() < q_blocks) q_extra_.resize(q_blocks);
      for (int t = 0; t < count; ++t) {
        const size_t start = extra_rows_.size();
        AppendUniqueExtraRows(inputs[t].filter, v2r, full_.rows, row_begin, row_end, extra_rows_);
        if (extra_rows_.size() > start) {
          kernels::QuantizeInputFor(GgmlType::Q2_0C, input + t * coarse_.cols,
                                    static_cast<int>(coarse_.cols), q_extra_.data());
          float* scores = sp.logits.get() + t * full_.rows;
          for (size_t i = start; i < extra_rows_.size(); ++i) {
            const int32_t row = extra_rows_[i];
            kernels::MatVecRowsQ2_0C(coarse_.RowPtr(row), coarse_.row_bytes, 1, q_extra_.data(),
                                     static_cast<int>(coarse_.cols), scores + row);
          }
        }
        extra_off[t + 1] = extra_rows_.size();
      }
    }

    constexpr int kMinRows = 4096;
    static_assert(kMinRows >= kCandidates);
    const int shards = std::max(
        1, std::min<int>(pool.NumWorkers() / count, static_cast<int>(active_rows) / kMinRows));

    auto fold_extras = [&](int t, const float* scores, bool build_heap) {
      if (extra_off[t] == extra_off[t + 1]) return;
      const RowBetter better{scores, r2v};
      auto* ids = candidates_[t].data();
      if (build_heap) std::make_heap(ids, ids + kCandidates, better);
      for (size_t i = extra_off[t]; i < extra_off[t + 1]; ++i) {
        const int32_t row = extra_rows_[i];
        if (!better(row, ids[0])) continue;
        std::pop_heap(ids, ids + kCandidates, better);
        ids[kCandidates - 1] = row;
        std::push_heap(ids, ids + kCandidates, better);
      }
    };

    pool.Run(0, count, [&](uint64_t t, size_t) {
      float* scores = sp.logits.get() + t * full_.rows;
      inputs[t].sampler.Penalize(scores, static_cast<int>(full_.rows), v2r);
      if (shards == 1) {
        Select(scores, r2v, static_cast<int>(row_begin), static_cast<int>(row_end),
               candidates_[t].data());
        fold_extras(static_cast<int>(t), scores, false);
      }
      kernels::QuantizeInputFor(full_.type, sp.xb.get() + t * full_.cols,
                                static_cast<int>(full_.cols), sp.q_buf.get() + t * sp.q_stride);
    });

    if (shards > 1) {
      pool.Run(0, static_cast<uint64_t>(count * shards), [&](uint64_t i, size_t) {
        const int t = static_cast<int>(i) / shards;
        const int j = static_cast<int>(i) % shards;
        Select(sp.logits.get() + t * full_.rows, r2v,
               static_cast<int>(row_begin + active_rows * j / shards),
               static_cast<int>(row_begin + active_rows * (j + 1) / shards),
               partial_.data() + i * kCandidates);
      });
      for (int t = 0; t < count; ++t) {
        const float* scores = sp.logits.get() + t * full_.rows;
        auto* first = partial_.data() + t * shards * kCandidates;
        std::nth_element(first, first + kCandidates, first + shards * kCandidates,
                         RowBetter{scores, r2v});
        std::copy_n(first, kCandidates, candidates_[t].data());
        fold_extras(t, scores, true);
      }
    }

    if (r2v) {
      for (int t = 0; t < count; ++t)
        for (int32_t& id : candidates_[t]) id = r2v[id];
    }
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
