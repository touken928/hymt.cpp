"""Low-level ctypes bindings for the hymt C99 binary ABI (libhymt)."""

from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path
from typing import Optional

HYMT_ABI_VERSION = 1
HYMT_NTS = ctypes.c_size_t(-1).value


class HymtBuffer(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_void_p),
        ("len", ctypes.c_size_t),
    ]


class HymtTokens(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.POINTER(ctypes.c_int32)),
        ("len", ctypes.c_size_t),
    ]


class HymtEngineOptions(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("num_threads", ctypes.c_int32),
        ("max_context", ctypes.c_int32),
        ("max_batch", ctypes.c_int32),
    ]


class HymtGenerateOptions(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("max_new_tokens", ctypes.c_int32),
        ("temperature", ctypes.c_float),
        ("top_k", ctypes.c_int32),
        ("top_p", ctypes.c_float),
        ("repetition_penalty", ctypes.c_float),
        ("seed", ctypes.c_uint64),
        ("cancel_token", ctypes.c_void_p),
    ]


class HymtGenerateStats(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("prompt_tokens", ctypes.c_int32),
        ("generated_tokens", ctypes.c_int32),
        ("finish_reason", ctypes.c_int32),
        ("prefill_ms", ctypes.c_double),
        ("decode_ms", ctypes.c_double),
    ]


class HymtModelInfo(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("architecture", ctypes.c_char_p),
        ("name", ctypes.c_char_p),
        ("simd_target", ctypes.c_char_p),
        ("num_layers", ctypes.c_int32),
        ("hidden_size", ctypes.c_int32),
        ("intermediate_size", ctypes.c_int32),
        ("num_heads", ctypes.c_int32),
        ("num_kv_heads", ctypes.c_int32),
        ("head_dim", ctypes.c_int32),
        ("vocab_size", ctypes.c_int32),
        ("max_position_embeddings", ctypes.c_int32),
        ("rope_freq_base", ctypes.c_float),
    ]


STREAM_CB_TYPE = ctypes.CFUNCTYPE(
    ctypes.c_int,
    ctypes.c_void_p,
    ctypes.c_size_t,
    ctypes.c_void_p,
)


def _lib_filenames() -> tuple[str, ...]:
    if sys.platform in {"win32", "cygwin"}:
        return ("hymt.dll", "libhymt.dll")
    if sys.platform == "darwin":
        return ("libhymt.dylib",)
    return ("libhymt.so",)


def _candidate_paths() -> list[Path]:
    pkg_dir = Path(__file__).resolve().parent
    names = _lib_filenames()
    candidates: list[Path] = []

    env_path = os.environ.get("HYMT_LIB_PATH")
    if env_path:
        candidates.append(Path(env_path))
        return candidates

    # 1. Bundled inside wheel: hymt/_lib/<lib>
    for name in names:
        candidates.append(pkg_dir / "_lib" / name)
        candidates.append(pkg_dir / name)

    # 2. Local source-tree build directory fallback (for editable/dev workflows)
    repo_root = pkg_dir.parent.parent
    for sub in ("build", "build/Release", "build/Debug"):
        for name in names:
            candidates.append(repo_root / sub / name)

    return candidates


def _configure_prototypes(lib: ctypes.CDLL) -> None:
    c_void_p = ctypes.c_void_p
    c_char_p = ctypes.c_char_p
    c_int = ctypes.c_int
    c_int32 = ctypes.c_int32
    c_uint32 = ctypes.c_uint32
    c_size_t = ctypes.c_size_t

    lib.hymt_abi_version.argtypes = []
    lib.hymt_abi_version.restype = c_uint32

    lib.hymt_status_code.argtypes = [c_void_p]
    lib.hymt_status_code.restype = c_int32

    lib.hymt_status_message.argtypes = [c_void_p]
    lib.hymt_status_message.restype = c_char_p

    lib.hymt_status_release.argtypes = [c_void_p]
    lib.hymt_status_release.restype = None

    lib.hymt_error_code_name.argtypes = [c_int32]
    lib.hymt_error_code_name.restype = c_char_p

    lib.hymt_engine_options_default.argtypes = []
    lib.hymt_engine_options_default.restype = HymtEngineOptions

    lib.hymt_generate_options_default.argtypes = []
    lib.hymt_generate_options_default.restype = HymtGenerateOptions

    lib.hymt_cancel_token_create.argtypes = [ctypes.POINTER(c_void_p)]
    lib.hymt_cancel_token_create.restype = c_void_p

    lib.hymt_cancel_token_cancel.argtypes = [c_void_p]
    lib.hymt_cancel_token_cancel.restype = None

    lib.hymt_cancel_token_is_cancelled.argtypes = [c_void_p]
    lib.hymt_cancel_token_is_cancelled.restype = c_int

    lib.hymt_cancel_token_reset.argtypes = [c_void_p]
    lib.hymt_cancel_token_reset.restype = None

    lib.hymt_cancel_token_destroy.argtypes = [c_void_p]
    lib.hymt_cancel_token_destroy.restype = None

    lib.hymt_engine_load.argtypes = [
        c_char_p,
        ctypes.POINTER(HymtEngineOptions),
        ctypes.POINTER(c_void_p),
    ]
    lib.hymt_engine_load.restype = c_void_p

    lib.hymt_engine_destroy.argtypes = [c_void_p]
    lib.hymt_engine_destroy.restype = None

    lib.hymt_translate.argtypes = [
        c_void_p,
        c_char_p,
        c_size_t,
        c_char_p,
        c_size_t,
        ctypes.POINTER(HymtGenerateOptions),
        c_void_p,
        c_void_p,
        ctypes.POINTER(HymtBuffer),
        ctypes.POINTER(HymtGenerateStats),
    ]
    lib.hymt_translate.restype = c_void_p

    lib.hymt_chat.argtypes = [
        c_void_p,
        c_char_p,
        c_size_t,
        c_char_p,
        c_size_t,
        ctypes.POINTER(HymtGenerateOptions),
        c_void_p,
        c_void_p,
        ctypes.POINTER(HymtBuffer),
        ctypes.POINTER(HymtGenerateStats),
    ]
    lib.hymt_chat.restype = c_void_p

    lib.hymt_generate_tokens.argtypes = [
        c_void_p,
        ctypes.POINTER(c_int32),
        c_size_t,
        ctypes.POINTER(HymtGenerateOptions),
        c_void_p,
        c_void_p,
        ctypes.POINTER(HymtTokens),
        ctypes.POINTER(HymtGenerateStats),
    ]
    lib.hymt_generate_tokens.restype = c_void_p

    lib.hymt_engine_info.argtypes = [c_void_p, ctypes.POINTER(HymtModelInfo)]
    lib.hymt_engine_info.restype = c_void_p

    lib.hymt_simd_target_name.argtypes = [c_void_p]
    lib.hymt_simd_target_name.restype = c_char_p

    lib.hymt_encode.argtypes = [
        c_void_p,
        c_char_p,
        c_size_t,
        c_int,
        ctypes.POINTER(HymtTokens),
    ]
    lib.hymt_encode.restype = c_void_p

    lib.hymt_decode.argtypes = [
        c_void_p,
        ctypes.POINTER(c_int32),
        c_size_t,
        ctypes.POINTER(HymtBuffer),
    ]
    lib.hymt_decode.restype = c_void_p

    lib.hymt_decode_token.argtypes = [
        c_void_p,
        c_int32,
        ctypes.POINTER(c_void_p),
        ctypes.POINTER(c_size_t),
    ]
    lib.hymt_decode_token.restype = c_void_p

    lib.hymt_buffer_free.argtypes = [ctypes.POINTER(HymtBuffer)]
    lib.hymt_buffer_free.restype = None

    lib.hymt_tokens_free.argtypes = [ctypes.POINTER(HymtTokens)]
    lib.hymt_tokens_free.restype = None


_LIB: Optional[ctypes.CDLL] = None


def load_library() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB

    errors: list[str] = []
    for path in _candidate_paths():
        if not path.is_file():
            continue
        try:
            lib = ctypes.CDLL(str(path))
            _configure_prototypes(lib)
            abi = lib.hymt_abi_version()
            if abi != HYMT_ABI_VERSION:
                raise RuntimeError(
                    f"Incompatible libhymt ABI version at {path}: got {abi}, expected {HYMT_ABI_VERSION}"
                )
            _LIB = lib
            return lib
        except OSError as exc:
            errors.append(f"{path}: {exc}")

    # Last resort: standard OS loader search path (only when HYMT_LIB_PATH not set)
    if not os.environ.get("HYMT_LIB_PATH"):
        for name in _lib_filenames():
            try:
                lib = ctypes.CDLL(name)
                _configure_prototypes(lib)
                abi = lib.hymt_abi_version()
                if abi != HYMT_ABI_VERSION:
                    raise RuntimeError(
                        f"Incompatible libhymt ABI version for {name}: got {abi}, expected {HYMT_ABI_VERSION}"
                    )
                _LIB = lib
                return lib
            except OSError as exc:
                errors.append(f"{name}: {exc}")

    detail = "; ".join(errors) if errors else "library file not found"
    raise OSError(
        f"Failed to load libhymt shared library ({detail}). "
        "Set HYMT_LIB_PATH or build with -DHYMT_BUILD_SHARED=ON."
    )
