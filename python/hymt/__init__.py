"""Pure-Python ctypes interface to the hymt.cpp C99 inference engine."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from enum import IntEnum
from os import PathLike
from typing import Callable, Literal, Optional, Sequence, Union, overload

from . import _ffi

StreamCallback = Callable[[str], Optional[bool]]


class ErrorCode(IntEnum):
    OK = 0
    INVALID_ARG = 1
    UNSUPPORTED = 2
    IO = 3
    CORRUPT_MODEL = 4
    OUT_OF_MEMORY = 5
    CONTEXT_FULL = 6
    CANCELLED = 7
    INTERNAL = 8


class FinishReason(IntEnum):
    NONE = 0
    STOP = 1
    LENGTH = 2
    CANCELLED = 3
    OUT_OF_MEMORY = 4


class HymtError(RuntimeError):
    """Exception raised when a libhymt C ABI call returns a non-OK status."""

    def __init__(self, code: ErrorCode, message: str) -> None:
        self.code = code
        self.message = message
        super().__init__(message or code.name)


@dataclass
class EngineOptions:
    num_threads: int = 0
    max_context: int = 32768
    max_batch: int = 8

    def _to_c(self) -> _ffi.HymtEngineOptions:
        return _ffi.HymtEngineOptions(
            struct_size=ctypes.sizeof(_ffi.HymtEngineOptions),
            num_threads=int(self.num_threads),
            max_context=int(self.max_context),
            max_batch=int(self.max_batch),
        )


@dataclass
class GenerateOptions:
    max_new_tokens: int = -1
    temperature: float = 0.0
    top_k: int = 20
    top_p: float = 0.8
    repetition_penalty: float = 1.05
    seed: int = 42
    cancel_token: Optional[CancelToken] = None

    def _to_c(self) -> _ffi.HymtGenerateOptions:
        tok_ptr = self.cancel_token._handle if self.cancel_token is not None else None
        return _ffi.HymtGenerateOptions(
            struct_size=ctypes.sizeof(_ffi.HymtGenerateOptions),
            max_new_tokens=int(self.max_new_tokens),
            temperature=float(self.temperature),
            top_k=int(self.top_k),
            top_p=float(self.top_p),
            repetition_penalty=float(self.repetition_penalty),
            seed=int(self.seed),
            cancel_token=tok_ptr,
        )


@dataclass(frozen=True)
class GenerateStats:
    prompt_tokens: int = 0
    generated_tokens: int = 0
    prefill_ms: float = 0.0
    decode_ms: float = 0.0
    finish_reason: FinishReason = FinishReason.NONE

    @property
    def prefill_tok_per_sec(self) -> float:
        return (self.prompt_tokens * 1000.0 / self.prefill_ms) if self.prefill_ms > 0.0 else 0.0

    @property
    def decode_tok_per_sec(self) -> float:
        return (self.generated_tokens * 1000.0 / self.decode_ms) if self.decode_ms > 0.0 else 0.0

    @classmethod
    def _from_c(cls, c_stats: _ffi.HymtGenerateStats) -> GenerateStats:
        return cls(
            prompt_tokens=int(c_stats.prompt_tokens),
            generated_tokens=int(c_stats.generated_tokens),
            prefill_ms=float(c_stats.prefill_ms),
            decode_ms=float(c_stats.decode_ms),
            finish_reason=FinishReason(int(c_stats.finish_reason)),
        )


@dataclass(frozen=True)
class ModelInfo:
    architecture: str
    name: str
    num_layers: int
    hidden_size: int
    intermediate_size: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    vocab_size: int
    max_position_embeddings: int
    rope_freq_base: float
    simd_target: str = ""


def _check_status(
    lib: ctypes.CDLL,
    status_ptr: Optional[int],
    *,
    allow_cancelled: bool = False,
) -> None:
    if not status_ptr:
        return
    try:
        code = ErrorCode(int(lib.hymt_status_code(status_ptr)))
        raw_msg = lib.hymt_status_message(status_ptr)
        msg = raw_msg.decode("utf-8", errors="replace") if raw_msg else ""
    finally:
        lib.hymt_status_release(status_ptr)

    if allow_cancelled and code == ErrorCode.CANCELLED:
        return
    raise HymtError(code, msg)


def _decode_buffer(lib: ctypes.CDLL, buf: _ffi.HymtBuffer) -> str:
    try:
        if not buf.data or buf.len == 0:
            return ""
        return ctypes.string_at(buf.data, buf.len).decode("utf-8", errors="replace")
    finally:
        lib.hymt_buffer_free(ctypes.byref(buf))


def _decode_tokens(lib: ctypes.CDLL, toks: _ffi.HymtTokens) -> list[int]:
    try:
        if not toks.data or toks.len == 0:
            return []
        return [int(toks.data[i]) for i in range(toks.len)]
    finally:
        lib.hymt_tokens_free(ctypes.byref(toks))


def _wrap_stream_cb(
    stream_cb: Optional[StreamCallback],
) -> tuple[Optional[ctypes._CFuncPtr], list[Optional[BaseException]]]:
    cb_err: list[Optional[BaseException]] = [None]
    if stream_cb is None:
        return None, cb_err

    def _trampoline(chunk_ptr: Optional[int], length: int, _user_data: Optional[int]) -> int:
        try:
            piece = (
                ctypes.string_at(chunk_ptr, length).decode("utf-8", errors="replace")
                if chunk_ptr and length > 0
                else ""
            )
            ret = stream_cb(piece)
            return 1 if ret is None or bool(ret) else 0
        except BaseException as exc:
            cb_err[0] = exc
            return 0

    return _ffi.STREAM_CB_TYPE(_trampoline), cb_err


class CancelToken:
    """Thread-safe lock-free cancellation token for Engine inference calls."""

    def __init__(self) -> None:
        self._handle: Optional[int] = None
        self._lib = _ffi.load_library()
        handle = ctypes.c_void_p()
        st = self._lib.hymt_cancel_token_create(ctypes.byref(handle))
        _check_status(self._lib, st)
        self._handle = handle.value

    def cancel(self) -> None:
        if self._handle is not None:
            self._lib.hymt_cancel_token_cancel(self._handle)

    def reset(self) -> None:
        if self._handle is not None:
            self._lib.hymt_cancel_token_reset(self._handle)

    @property
    def is_cancelled(self) -> bool:
        if self._handle is None:
            return False
        return bool(self._lib.hymt_cancel_token_is_cancelled(self._handle))

    def close(self) -> None:
        handle = getattr(self, "_handle", None)
        if handle is not None:
            self._handle = None
            self._lib.hymt_cancel_token_destroy(handle)

    def __enter__(self) -> CancelToken:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()


class Engine:
    """Thread-safe continuous-batching GGUF inference engine."""

    def __init__(self, _handle: int, _lib: ctypes.CDLL) -> None:
        self._handle: Optional[int] = _handle
        self._lib = _lib

    @classmethod
    def load(
        cls,
        gguf_path: Union[str, PathLike[str]],
        *,
        num_threads: int = 0,
        max_context: int = 32768,
        max_batch: int = 8,
    ) -> Engine:
        lib = _ffi.load_library()
        opts = EngineOptions(
            num_threads=num_threads,
            max_context=max_context,
            max_batch=max_batch,
        )._to_c()
        path_bytes = str(gguf_path).encode("utf-8")
        handle = ctypes.c_void_p()
        st = lib.hymt_engine_load(path_bytes, ctypes.byref(opts), ctypes.byref(handle))
        _check_status(lib, st)
        return cls(handle.value, lib)  # type: ignore[arg-type]

    def _require_handle(self) -> int:
        if self._handle is None:
            raise HymtError(ErrorCode.INVALID_ARG, "Engine has been closed")
        return self._handle

    def close(self) -> None:
        handle = self._handle
        if handle is not None:
            self._handle = None
            self._lib.hymt_engine_destroy(handle)

    def __enter__(self) -> Engine:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()

    @property
    def info(self) -> ModelInfo:
        handle = self._require_handle()
        c_info = _ffi.HymtModelInfo(struct_size=ctypes.sizeof(_ffi.HymtModelInfo))
        st = self._lib.hymt_engine_info(handle, ctypes.byref(c_info))
        _check_status(self._lib, st)
        return ModelInfo(
            architecture=c_info.architecture.decode("utf-8", errors="replace")
            if c_info.architecture
            else "",
            name=c_info.name.decode("utf-8", errors="replace") if c_info.name else "",
            simd_target=c_info.simd_target.decode("utf-8", errors="replace")
            if c_info.simd_target
            else "",
            num_layers=int(c_info.num_layers),
            hidden_size=int(c_info.hidden_size),
            intermediate_size=int(c_info.intermediate_size),
            num_heads=int(c_info.num_heads),
            num_kv_heads=int(c_info.num_kv_heads),
            head_dim=int(c_info.head_dim),
            vocab_size=int(c_info.vocab_size),
            max_position_embeddings=int(c_info.max_position_embeddings),
            rope_freq_base=float(c_info.rope_freq_base),
        )

    @property
    def simd_target_name(self) -> str:
        handle = self._require_handle()
        raw = self._lib.hymt_simd_target_name(handle)
        return raw.decode("utf-8", errors="replace") if raw else ""

    @overload
    def translate(
        self,
        text: str,
        target_lang: str = "English",
        *,
        max_new_tokens: int = -1,
        temperature: float = 0.0,
        top_k: int = 20,
        top_p: float = 0.8,
        repetition_penalty: float = 1.05,
        seed: int = 42,
        stream_cb: Optional[StreamCallback] = None,
        return_stats: Literal[False] = False,
        cancel_token: Optional[CancelToken] = None,
    ) -> str: ...

    @overload
    def translate(
        self,
        text: str,
        target_lang: str = "English",
        *,
        max_new_tokens: int = -1,
        temperature: float = 0.0,
        top_k: int = 20,
        top_p: float = 0.8,
        repetition_penalty: float = 1.05,
        seed: int = 42,
        stream_cb: Optional[StreamCallback] = None,
        return_stats: Literal[True],
        cancel_token: Optional[CancelToken] = None,
    ) -> tuple[str, GenerateStats]: ...

    def translate(
        self,
        text: str,
        target_lang: str = "English",
        *,
        max_new_tokens: int = -1,
        temperature: float = 0.0,
        top_k: int = 20,
        top_p: float = 0.8,
        repetition_penalty: float = 1.05,
        seed: int = 42,
        stream_cb: Optional[StreamCallback] = None,
        return_stats: bool = False,
        cancel_token: Optional[CancelToken] = None,
    ) -> Union[str, tuple[str, GenerateStats]]:
        handle = self._require_handle()
        text_bytes = text.encode("utf-8")
        lang_bytes = target_lang.encode("utf-8")
        opts = GenerateOptions(
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            seed=seed,
            cancel_token=cancel_token,
        )._to_c()
        c_cb, cb_err = _wrap_stream_cb(stream_cb)
        buf = _ffi.HymtBuffer()
        c_stats = _ffi.HymtGenerateStats(struct_size=ctypes.sizeof(_ffi.HymtGenerateStats))

        st = self._lib.hymt_translate(
            handle,
            text_bytes,
            len(text_bytes),
            lang_bytes,
            len(lang_bytes),
            ctypes.byref(opts),
            ctypes.cast(c_cb, ctypes.c_void_p) if c_cb is not None else None,
            None,
            ctypes.byref(buf),
            ctypes.byref(c_stats) if return_stats else None,
        )
        out = _decode_buffer(self._lib, buf)
        if cb_err[0] is not None:
            self._lib.hymt_status_release(st)
            raise cb_err[0]
        _check_status(self._lib, st, allow_cancelled=True)
        if return_stats:
            return out, GenerateStats._from_c(c_stats)
        return out

    @overload
    def chat(
        self,
        user_prompt: str,
        system_prompt: str = "",
        *,
        max_new_tokens: int = -1,
        temperature: float = 0.0,
        top_k: int = 20,
        top_p: float = 0.8,
        repetition_penalty: float = 1.05,
        seed: int = 42,
        stream_cb: Optional[StreamCallback] = None,
        return_stats: Literal[False] = False,
        cancel_token: Optional[CancelToken] = None,
    ) -> str: ...

    @overload
    def chat(
        self,
        user_prompt: str,
        system_prompt: str = "",
        *,
        max_new_tokens: int = -1,
        temperature: float = 0.0,
        top_k: int = 20,
        top_p: float = 0.8,
        repetition_penalty: float = 1.05,
        seed: int = 42,
        stream_cb: Optional[StreamCallback] = None,
        return_stats: Literal[True],
        cancel_token: Optional[CancelToken] = None,
    ) -> tuple[str, GenerateStats]: ...

    def chat(
        self,
        user_prompt: str,
        system_prompt: str = "",
        *,
        max_new_tokens: int = -1,
        temperature: float = 0.0,
        top_k: int = 20,
        top_p: float = 0.8,
        repetition_penalty: float = 1.05,
        seed: int = 42,
        stream_cb: Optional[StreamCallback] = None,
        return_stats: bool = False,
        cancel_token: Optional[CancelToken] = None,
    ) -> Union[str, tuple[str, GenerateStats]]:
        handle = self._require_handle()
        user_bytes = user_prompt.encode("utf-8")
        sys_bytes = system_prompt.encode("utf-8") if system_prompt else b""
        opts = GenerateOptions(
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            seed=seed,
            cancel_token=cancel_token,
        )._to_c()
        c_cb, cb_err = _wrap_stream_cb(stream_cb)
        buf = _ffi.HymtBuffer()
        c_stats = _ffi.HymtGenerateStats(struct_size=ctypes.sizeof(_ffi.HymtGenerateStats))

        st = self._lib.hymt_chat(
            handle,
            user_bytes,
            len(user_bytes),
            sys_bytes if sys_bytes else None,
            len(sys_bytes),
            ctypes.byref(opts),
            ctypes.cast(c_cb, ctypes.c_void_p) if c_cb is not None else None,
            None,
            ctypes.byref(buf),
            ctypes.byref(c_stats) if return_stats else None,
        )
        out = _decode_buffer(self._lib, buf)
        if cb_err[0] is not None:
            self._lib.hymt_status_release(st)
            raise cb_err[0]
        _check_status(self._lib, st, allow_cancelled=True)
        if return_stats:
            return out, GenerateStats._from_c(c_stats)
        return out

    @overload
    def generate_tokens(
        self,
        prompt_tokens: Sequence[int],
        *,
        max_new_tokens: int = -1,
        temperature: float = 0.0,
        top_k: int = 20,
        top_p: float = 0.8,
        repetition_penalty: float = 1.05,
        seed: int = 42,
        stream_cb: Optional[StreamCallback] = None,
        return_stats: Literal[False] = False,
        cancel_token: Optional[CancelToken] = None,
    ) -> list[int]: ...

    @overload
    def generate_tokens(
        self,
        prompt_tokens: Sequence[int],
        *,
        max_new_tokens: int = -1,
        temperature: float = 0.0,
        top_k: int = 20,
        top_p: float = 0.8,
        repetition_penalty: float = 1.05,
        seed: int = 42,
        stream_cb: Optional[StreamCallback] = None,
        return_stats: Literal[True],
        cancel_token: Optional[CancelToken] = None,
    ) -> tuple[list[int], GenerateStats]: ...

    def generate_tokens(
        self,
        prompt_tokens: Sequence[int],
        *,
        max_new_tokens: int = -1,
        temperature: float = 0.0,
        top_k: int = 20,
        top_p: float = 0.8,
        repetition_penalty: float = 1.05,
        seed: int = 42,
        stream_cb: Optional[StreamCallback] = None,
        return_stats: bool = False,
        cancel_token: Optional[CancelToken] = None,
    ) -> Union[list[int], tuple[list[int], GenerateStats]]:
        handle = self._require_handle()
        n = len(prompt_tokens)
        arr = (ctypes.c_int32 * n)(*prompt_tokens) if n > 0 else None
        opts = GenerateOptions(
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            seed=seed,
            cancel_token=cancel_token,
        )._to_c()
        c_cb, cb_err = _wrap_stream_cb(stream_cb)
        toks = _ffi.HymtTokens()
        c_stats = _ffi.HymtGenerateStats(struct_size=ctypes.sizeof(_ffi.HymtGenerateStats))

        st = self._lib.hymt_generate_tokens(
            handle,
            arr,
            n,
            ctypes.byref(opts),
            ctypes.cast(c_cb, ctypes.c_void_p) if c_cb is not None else None,
            None,
            ctypes.byref(toks),
            ctypes.byref(c_stats) if return_stats else None,
        )
        out = _decode_tokens(self._lib, toks)
        if cb_err[0] is not None:
            self._lib.hymt_status_release(st)
            raise cb_err[0]
        _check_status(self._lib, st, allow_cancelled=True)
        if return_stats:
            return out, GenerateStats._from_c(c_stats)
        return out

    def encode(self, text: str, parse_special: bool = True) -> list[int]:
        handle = self._require_handle()
        text_bytes = text.encode("utf-8")
        toks = _ffi.HymtTokens()
        st = self._lib.hymt_encode(
            handle,
            text_bytes,
            len(text_bytes),
            1 if parse_special else 0,
            ctypes.byref(toks),
        )
        out = _decode_tokens(self._lib, toks)
        _check_status(self._lib, st)
        return out

    def decode(self, tokens: Sequence[int]) -> str:
        handle = self._require_handle()
        n = len(tokens)
        arr = (ctypes.c_int32 * n)(*tokens) if n > 0 else None
        buf = _ffi.HymtBuffer()
        st = self._lib.hymt_decode(handle, arr, n, ctypes.byref(buf))
        out = _decode_buffer(self._lib, buf)
        _check_status(self._lib, st)
        return out

    def decode_token(self, token_id: int) -> str:
        handle = self._require_handle()
        ptr = ctypes.c_void_p()
        length = ctypes.c_size_t()
        st = self._lib.hymt_decode_token(
            handle,
            int(token_id),
            ctypes.byref(ptr),
            ctypes.byref(length),
        )
        _check_status(self._lib, st)
        if not ptr.value or length.value == 0:
            return ""
        return ctypes.string_at(ptr.value, length.value).decode("utf-8", errors="replace")


__all__ = [
    "CancelToken",
    "Engine",
    "EngineOptions",
    "ErrorCode",
    "FinishReason",
    "GenerateOptions",
    "GenerateStats",
    "HymtError",
    "ModelInfo",
]
