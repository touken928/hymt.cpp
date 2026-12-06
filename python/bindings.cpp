#include "hymt/engine.h"

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/unique_ptr.h>
#include <nanobind/stl/vector.h>

#include <exception>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace nb = nanobind;

namespace {

hymt::GenerateOptions MakeGenOptions(int max_new_tokens,
                                     float temperature,
                                     int top_k,
                                     float top_p,
                                     float repetition_penalty,
                                     uint64_t seed) {
  hymt::GenerateOptions opts;
  opts.max_new_tokens = max_new_tokens;
  opts.temperature = temperature;
  opts.top_k = top_k;
  opts.top_p = top_p;
  opts.repetition_penalty = repetition_penalty;
  opts.seed = seed;
  return opts;
}

// Decode raw UTF-8 bytes into Python str using errors='replace' so truncated or
// single-byte BPE tokens never raise UnicodeDecodeError across the C++/Python boundary.
nb::str DecodeUtf8Replace(const std::string& s) {
  PyObject* obj = PyUnicode_DecodeUTF8(s.data(), static_cast<Py_ssize_t>(s.size()), "replace");
  if (!obj) {
    throw nb::python_error();
  }
  return nb::steal<nb::str>(obj);
}

// Wraps an optional Python stream callback so it safely acquires the GIL per chunk
// while C++ inference executes with the GIL released.
std::function<bool(const std::string&)> WrapStreamCallback(
    const std::optional<nb::callable>& py_cb,
    std::exception_ptr& cb_err) {
  if (!py_cb.has_value()) {
    return nullptr;
  }
  const nb::callable* cb_ptr = &(*py_cb);
  return [cb_ptr, &cb_err](const std::string& piece) -> bool {
    nb::gil_scoped_acquire gil;
    try {
      nb::object ret = (*cb_ptr)(DecodeUtf8Replace(piece));
      if (ret.is_none()) {
        return true;
      }
      return nb::cast<bool>(ret);
    } catch (...) {
      cb_err = std::current_exception();
      return false;
    }
  };
}

template <typename Fn>
nb::object RunWithStream(const std::optional<nb::callable>& stream_cb,
                         bool return_stats,
                         Fn&& fn) {
  hymt::GenerateStats stats;
  std::exception_ptr cb_err;
  auto cb = WrapStreamCallback(stream_cb, cb_err);
  using Result = decltype(fn(std::move(cb), &stats));
  Result out;
  {
    nb::gil_scoped_release release;
    out = fn(std::move(cb), &stats);
  }
  if (cb_err) std::rethrow_exception(cb_err);

  nb::object py_out;
  if constexpr (std::is_same_v<Result, std::string>) {
    py_out = DecodeUtf8Replace(out);
  } else {
    py_out = nb::cast(std::move(out));
  }
  return return_stats ? nb::make_tuple(std::move(py_out), stats) : py_out;
}

}  // namespace

NB_MODULE(_hymt, m) {
  m.doc() = "Pure C++17 CPU-only GGUF inference engine for Tencent Hunyuan HY-MT models";

  nb::class_<hymt::EngineOptions>(m, "EngineOptions")
      .def(nb::init<>())
      .def_rw("num_threads", &hymt::EngineOptions::num_threads)
      .def_rw("max_context", &hymt::EngineOptions::max_context)
      .def_rw("max_batch", &hymt::EngineOptions::max_batch);

  nb::class_<hymt::GenerateOptions>(m, "GenerateOptions")
      .def(nb::init<>())
      .def_rw("max_new_tokens", &hymt::GenerateOptions::max_new_tokens)
      .def_rw("temperature", &hymt::GenerateOptions::temperature)
      .def_rw("top_k", &hymt::GenerateOptions::top_k)
      .def_rw("top_p", &hymt::GenerateOptions::top_p)
      .def_rw("repetition_penalty", &hymt::GenerateOptions::repetition_penalty)
      .def_rw("seed", &hymt::GenerateOptions::seed);

  nb::class_<hymt::GenerateStats>(m, "GenerateStats")
      .def(nb::init<>())
      .def_ro("prompt_tokens", &hymt::GenerateStats::prompt_tokens)
      .def_ro("generated_tokens", &hymt::GenerateStats::generated_tokens)
      .def_ro("prefill_ms", &hymt::GenerateStats::prefill_ms)
      .def_ro("decode_ms", &hymt::GenerateStats::decode_ms)
      .def_prop_ro("prefill_tok_per_sec", &hymt::GenerateStats::prefill_tok_per_sec)
      .def_prop_ro("decode_tok_per_sec", &hymt::GenerateStats::decode_tok_per_sec)
      .def("__repr__", [](const hymt::GenerateStats& s) {
        return "GenerateStats(prompt_tokens=" + std::to_string(s.prompt_tokens) +
               ", generated_tokens=" + std::to_string(s.generated_tokens) +
               ", prefill_ms=" + std::to_string(s.prefill_ms) +
               ", decode_ms=" + std::to_string(s.decode_ms) + ")";
      });

  nb::class_<hymt::ModelInfo>(m, "ModelInfo")
      .def_ro("architecture", &hymt::ModelInfo::architecture)
      .def_ro("name", &hymt::ModelInfo::name)
      .def_ro("num_layers", &hymt::ModelInfo::num_layers)
      .def_ro("hidden_size", &hymt::ModelInfo::hidden_size)
      .def_ro("intermediate_size", &hymt::ModelInfo::intermediate_size)
      .def_ro("num_heads", &hymt::ModelInfo::num_heads)
      .def_ro("num_kv_heads", &hymt::ModelInfo::num_kv_heads)
      .def_ro("head_dim", &hymt::ModelInfo::head_dim)
      .def_ro("vocab_size", &hymt::ModelInfo::vocab_size)
      .def_ro("max_position_embeddings", &hymt::ModelInfo::max_position_embeddings)
      .def_ro("rope_freq_base", &hymt::ModelInfo::rope_freq_base)
      .def("__repr__", [](const hymt::ModelInfo& info) {
        return "ModelInfo(name='" + info.name + "', architecture='" + info.architecture +
               "', layers=" + std::to_string(info.num_layers) +
               ", dim=" + std::to_string(info.hidden_size) + ")";
      });

  const hymt::EngineOptions kDefEng{};
  const hymt::GenerateOptions kDefGen{};

  nb::class_<hymt::Engine>(m, "Engine")
      .def_static(
          "load",
          [](const std::string& gguf_path,
             int num_threads,
             int max_context,
             int max_batch) -> std::unique_ptr<hymt::Engine> {
            hymt::EngineOptions opts;
            opts.num_threads = num_threads;
            opts.max_context = max_context;
            opts.max_batch = max_batch;
            std::string err;
            std::unique_ptr<hymt::Engine> engine;
            {
              nb::gil_scoped_release release;
              engine = hymt::Engine::Load(gguf_path, opts, &err);
            }
            if (!engine) {
              throw std::runtime_error(err.empty() ? "Failed to load GGUF model" : err);
            }
            return engine;
          },
          nb::arg("gguf_path"),
          nb::kw_only(),
          nb::arg("num_threads") = kDefEng.num_threads,
          nb::arg("max_context") = kDefEng.max_context,
          nb::arg("max_batch") = kDefEng.max_batch)
      .def(
          "translate",
          [](const hymt::Engine& self,
             const std::string& text,
             const std::string& target_lang,
             int max_new_tokens,
             float temperature,
             int top_k,
             float top_p,
             float repetition_penalty,
             uint64_t seed,
             std::optional<nb::callable> stream_cb,
             bool return_stats) -> nb::object {
            const auto opts =
                MakeGenOptions(max_new_tokens, temperature, top_k, top_p, repetition_penalty, seed);
            return RunWithStream(stream_cb, return_stats, [&](auto cb, auto* stats) {
              return self.Translate(text, target_lang, opts, std::move(cb), stats);
            });
          },
          nb::arg("text"),
          nb::arg("target_lang") = "English",
          nb::kw_only(),
          nb::arg("max_new_tokens") = kDefGen.max_new_tokens,
          nb::arg("temperature") = kDefGen.temperature,
          nb::arg("top_k") = kDefGen.top_k,
          nb::arg("top_p") = kDefGen.top_p,
          nb::arg("repetition_penalty") = kDefGen.repetition_penalty,
          nb::arg("seed") = kDefGen.seed,
          nb::arg("stream_cb") = nb::none(),
          nb::arg("return_stats") = false)
      .def(
          "chat",
          [](const hymt::Engine& self,
             const std::string& user_prompt,
             const std::string& system_prompt,
             int max_new_tokens,
             float temperature,
             int top_k,
             float top_p,
             float repetition_penalty,
             uint64_t seed,
             std::optional<nb::callable> stream_cb,
             bool return_stats) -> nb::object {
            const auto opts =
                MakeGenOptions(max_new_tokens, temperature, top_k, top_p, repetition_penalty, seed);
            return RunWithStream(stream_cb, return_stats, [&](auto cb, auto* stats) {
              return self.Chat(user_prompt, system_prompt, opts, std::move(cb), stats);
            });
          },
          nb::arg("user_prompt"),
          nb::arg("system_prompt") = "",
          nb::kw_only(),
          nb::arg("max_new_tokens") = kDefGen.max_new_tokens,
          nb::arg("temperature") = kDefGen.temperature,
          nb::arg("top_k") = kDefGen.top_k,
          nb::arg("top_p") = kDefGen.top_p,
          nb::arg("repetition_penalty") = kDefGen.repetition_penalty,
          nb::arg("seed") = kDefGen.seed,
          nb::arg("stream_cb") = nb::none(),
          nb::arg("return_stats") = false)
      .def(
          "generate_tokens",
          [](const hymt::Engine& self,
             const std::vector<int32_t>& prompt_tokens,
             int max_new_tokens,
             float temperature,
             int top_k,
             float top_p,
             float repetition_penalty,
             uint64_t seed,
             std::optional<nb::callable> stream_cb,
             bool return_stats) -> nb::object {
            const auto opts =
                MakeGenOptions(max_new_tokens, temperature, top_k, top_p, repetition_penalty, seed);
            return RunWithStream(stream_cb, return_stats, [&](auto cb, auto* stats) {
              return self.GenerateTokens(prompt_tokens, opts, std::move(cb), stats);
            });
          },
          nb::arg("prompt_tokens"),
          nb::kw_only(),
          nb::arg("max_new_tokens") = kDefGen.max_new_tokens,
          nb::arg("temperature") = kDefGen.temperature,
          nb::arg("top_k") = kDefGen.top_k,
          nb::arg("top_p") = kDefGen.top_p,
          nb::arg("repetition_penalty") = kDefGen.repetition_penalty,
          nb::arg("seed") = kDefGen.seed,
          nb::arg("stream_cb") = nb::none(),
          nb::arg("return_stats") = false)
      .def_prop_ro("info", &hymt::Engine::Info, nb::rv_policy::reference_internal)
      .def_prop_ro("simd_target_name", &hymt::Engine::SimdTargetName)
      .def("encode", &hymt::Engine::Encode, nb::arg("text"), nb::arg("parse_special") = true)
      .def(
          "decode",
          [](const hymt::Engine& self, const std::vector<int32_t>& tokens) {
            return DecodeUtf8Replace(self.Decode(tokens));
          },
          nb::arg("tokens"))
      .def(
          "decode_token",
          [](const hymt::Engine& self, int32_t token_id) {
            return DecodeUtf8Replace(self.DecodeToken(token_id));
          },
          nb::arg("token_id"));
}
