#include "hymt/hymt.hpp"

#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

namespace {

bool TestBasicContracts() {
  if (hymt_abi_version() != HYMT_ABI_VERSION) return false;

  hymt::Status ok = hymt::Status::Ok();
  if (!ok.ok() || ok.code() != hymt::ErrorCode::Ok || !ok.message().empty()) return false;

  hymt::CancelToken tok;
  auto st = hymt::CancelToken::Create(tok);
  if (!st.ok() || !tok || tok.IsCancelled()) return false;
  tok.Cancel();
  if (!tok.IsCancelled()) return false;
  tok.Reset();
  if (tok.IsCancelled()) return false;

  hymt::Engine eng;
  st = hymt::Engine::Load("/definitely/missing/model.gguf", eng);
  if (st.ok() || st.code() != hymt::ErrorCode::Io || st.message().empty() || eng) return false;

  const char* simd = hymt::Engine::ActiveSimdTargetName();
  return simd != nullptr && simd[0] != '\0';
}

bool TestLiveModel(const char* path) {
  hymt::EngineOptions eopts;
  eopts.num_threads = 4;
  eopts.max_context = 512;
  eopts.max_batch = 2;

  hymt::Engine eng;
  auto st = hymt::Engine::Load(path, eopts, eng);
  if (!st.ok() || !eng) return false;

  hymt::ModelInfo info;
  st = eng.Info(info);
  if (!st.ok() || info.architecture.empty() || info.num_layers <= 0) return false;

  std::vector<int32_t> ids;
  st = eng.Encode("Hello world!", ids);
  if (!st.ok() || ids.empty()) return false;

  std::string_view first_piece;
  st = eng.DecodeToken(ids[0], first_piece);
  if (!st.ok() || first_piece.empty()) return false;

  std::string decoded;
  st = eng.Decode(ids, decoded);
  if (!st.ok() || decoded != "Hello world!") return false;

  hymt::GenerateOptions gopts;
  gopts.max_new_tokens = 16;
  std::string translated;
  hymt::GenerateStats stats;
  st = eng.Translate("Hello world!", "Chinese", translated, gopts, &stats);
  if (!st.ok() || translated.empty() || stats.generated_tokens <= 0) return false;

  size_t stream_chunks = 0;
  st = eng.TranslateStream(
      "Hello world!", "Chinese",
      [&](std::string_view piece) {
        if (!piece.empty()) ++stream_chunks;
        return false;
      },
      gopts, nullptr, &stats);
  if (st.code() != hymt::ErrorCode::Cancelled || stream_chunks != 1 ||
      stats.finish_reason != hymt::FinishReason::Cancelled) {
    return false;
  }

  return true;
}

}  // namespace

int main() {
  if (!TestBasicContracts()) return 1;
  if (const char* model = std::getenv("HYMT_TEST_MODEL"); model && model[0] != '\0') {
    if (!TestLiveModel(model)) return 2;
  }
  return 0;
}
