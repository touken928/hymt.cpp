#include "doctest.h"

#include "hymt/hymt.hpp"

#include <cstdlib>
#include <string>
#include <vector>

TEST_CASE("C++17 header-only wrapper Result<T> and RAII contracts") {
  CHECK(hymt_abi_version() == HYMT_ABI_VERSION);

  hymt::Status ok = hymt::Status::Ok();
  CHECK(ok.ok());
  CHECK(ok.code() == hymt::ErrorCode::Ok);
  CHECK(ok.message().empty());

  auto tok = hymt::CancelToken::Create();
  REQUIRE(static_cast<bool>(tok));
  CHECK_FALSE(tok->IsCancelled());
  tok->Cancel();
  CHECK(tok->IsCancelled());
  tok->Reset();
  CHECK_FALSE(tok->IsCancelled());

  auto missing = hymt::Engine::Load("/definitely/missing/model.gguf");
  CHECK_FALSE(static_cast<bool>(missing));
  CHECK(missing.code() == hymt::ErrorCode::Io);
  CHECK_FALSE(missing.message().empty());

  CHECK_FALSE(hymt::Engine::ActiveSimdTargetName().empty());
}

TEST_CASE("C++17 header-only wrapper live model integration") {
  const char* path = std::getenv("HYMT_TEST_MODEL");
  if (!path || path[0] == '\0') return;

  hymt::EngineOptions eopts;
  eopts.num_threads = 4;
  eopts.max_context = 512;
  eopts.max_batch = 2;

  auto eng = hymt::Engine::Load(path, eopts);
  REQUIRE_MESSAGE(static_cast<bool>(eng), eng.message());

  const hymt::ModelInfo info = eng->Info();
  CHECK_FALSE(info.architecture.empty());
  CHECK_FALSE(info.simd_target.empty());
  CHECK(info.num_layers > 0);

  auto ids = eng->Encode("Hello world!");
  REQUIRE(static_cast<bool>(ids));
  REQUIRE_FALSE(ids->empty());

  CHECK_FALSE(eng->DecodeToken((*ids)[0]).empty());

  auto decoded = eng->Decode(*ids);
  REQUIRE(static_cast<bool>(decoded));
  CHECK(*decoded == "Hello world!");

  hymt::GenerateOptions gopts;
  gopts.max_new_tokens = 16;

  // Value-returning Translate -> Result<TextResult>
  auto res = eng->Translate("Hello world!", "Chinese", gopts);
  REQUIRE(static_cast<bool>(res));
  CHECK_FALSE(res->text.empty());
  CHECK(res->stats.generated_tokens > 0);

  // Void-returning streaming callback (always continues)
  std::string streamed;
  auto st_void = eng->Translate(
      "Hello world!", "Chinese",
      [&](std::string_view piece) { streamed.append(piece); },
      gopts);
  REQUIRE(static_cast<bool>(st_void));
  CHECK(streamed == res->text);
  CHECK(st_void->generated_tokens > 0);

  // Bool-returning streaming callback with early cancellation
  size_t stream_chunks = 0;
  auto st_cancel = eng->Translate(
      "Hello world!", "Chinese",
      [&](std::string_view piece) -> bool {
        if (!piece.empty()) ++stream_chunks;
        return false;
      },
      gopts);
  CHECK(st_cancel.code() == hymt::ErrorCode::Cancelled);
  CHECK(stream_chunks == 1);
  CHECK(st_cancel->finish_reason == hymt::FinishReason::Cancelled);

  // max_new_tokens == 0 returns Ok + FinishReason::Length with 0 generated tokens
  hymt::GenerateOptions zero_opts;
  zero_opts.max_new_tokens = 0;
  auto zero_res = eng->Translate("Hello world!", "Chinese", zero_opts);
  REQUIRE(static_cast<bool>(zero_res));
  CHECK(zero_res->text.empty());
  CHECK(zero_res->stats.generated_tokens == 0);
  CHECK(zero_res->stats.finish_reason == hymt::FinishReason::Length);

  // Chat overloads (with/without system prompt and streaming)
  auto chat_res = eng->Chat("Translate to Chinese: Hi", gopts);
  REQUIRE(static_cast<bool>(chat_res));
  auto chat_sys = eng->Chat("Translate to Chinese: Hi", "Be concise.", gopts);
  REQUIRE(static_cast<bool>(chat_sys));
  std::string chat_streamed;
  auto chat_st = eng->Chat(
      "Translate to Chinese: Hi",
      [&](std::string_view piece) { chat_streamed.append(piece); },
      gopts);
  REQUIRE(static_cast<bool>(chat_st));
  CHECK(chat_streamed == chat_res->text);
}
