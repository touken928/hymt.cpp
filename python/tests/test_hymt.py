"""End-to-end verification tests for the pure-Python ctypes hymt package."""

from __future__ import annotations

import concurrent.futures
import os
import sys

import hymt


def test_contracts() -> None:
    try:
        hymt.Engine.load("/definitely/missing/model.gguf")
    except hymt.HymtError as err:
        assert err.code == hymt.ErrorCode.IO, f"unexpected code: {err.code}"
        assert err.message
    else:
        raise AssertionError("expected HymtError on missing model")

    with hymt.CancelToken() as tok:
        assert not tok.is_cancelled
        tok.cancel()
        assert tok.is_cancelled
        tok.reset()
        assert not tok.is_cancelled


def test_live_model(model_path: str) -> None:
    with hymt.Engine.load(model_path, num_threads=4, max_context=512, max_batch=4) as engine:
        info = engine.info
        assert info.architecture == "hunyuan-dense"
        assert info.num_layers > 0 and info.vocab_size > 0
        assert engine.simd_target_name

        # Tokenizer round-trip
        ids = engine.encode("Hello world!")
        assert len(ids) > 0
        assert engine.decode(ids) == "Hello world!"
        assert len(engine.decode_token(ids[0])) > 0

        # Non-streaming translation + stats
        out, stats = engine.translate("Hello world!", target_lang="Chinese", max_new_tokens=16, return_stats=True)
        assert out.strip()
        assert stats.prompt_tokens > 0 and stats.generated_tokens > 0
        assert stats.prefill_tok_per_sec > 0 and stats.decode_tok_per_sec > 0
        assert stats.finish_reason in (hymt.FinishReason.STOP, hymt.FinishReason.LENGTH)

        # Streaming + cancel from callback
        chunks: list[str] = []
        partial, st = engine.translate(
            "Hello world! This is a streaming cancellation test.",
            target_lang="Chinese",
            max_new_tokens=24,
            stream_cb=lambda piece: (chunks.append(piece), False)[1],
            return_stats=True,
        )
        assert len(chunks) == 1
        assert st.finish_reason == hymt.FinishReason.CANCELLED

        # Exception raised inside stream_cb must propagate cleanly
        class CustomBoom(ValueError):
            pass

        def exploding_cb(_piece: str) -> bool:
            raise CustomBoom("boom from python callback")

        try:
            engine.translate("Hello world!", target_lang="Chinese", max_new_tokens=16, stream_cb=exploding_cb)
        except CustomBoom as exc:
            assert "boom" in str(exc)
        else:
            raise AssertionError("expected CustomBoom to propagate from stream_cb")

        # External pre-cancelled CancelToken
        with hymt.CancelToken() as tok:
            tok.cancel()
            cancelled_out, cstats = engine.translate(
                "Hello", target_lang="Chinese", max_new_tokens=16, cancel_token=tok, return_stats=True
            )
            assert cancelled_out == ""
            assert cstats.finish_reason == hymt.FinishReason.CANCELLED

        # Concurrent continuous batching across Python threads (GIL released)
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
            futs = [
                ex.submit(engine.translate, f"Number {i} is great.", "Chinese", max_new_tokens=16)
                for i in range(3)
            ]
            results = [f.result() for f in futs]
            assert all(r.strip() for r in results)

        # generate_tokens (raw prompt with Hy-MT chat markers)
        chat_ids = engine.encode(
            "<｜hy_begin▁of▁sentence｜><｜hy_User｜>Translate the following segment into Chinese, "
            "without additional explanation.\n\nHello world!<｜hy_Assistant｜>"
        )
        gen_ids, gen_stats = engine.generate_tokens(chat_ids, max_new_tokens=8, return_stats=True)
        assert isinstance(gen_ids, list) and len(gen_ids) > 0
        assert gen_stats.generated_tokens == len(gen_ids)
        assert engine.decode(gen_ids).strip()


def main() -> int:
    test_contracts()
    model = os.environ.get("HYMT_TEST_MODEL", "")
    if model:
        test_live_model(model)
    print("Python ctypes tests passed!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
