"""Cetris v2: 16-thread Arrow->bytearray scatter + gigatoken BytesSource + 2-phase C BFD."""

from __future__ import annotations

import ctypes
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa

_GT_TOK_CACHE: dict[str, Any] = {}








def _resolve_model_dir(tokenizer: Any) -> str | None:
    name_or_path = getattr(tokenizer, "name_or_path", None)
    if name_or_path:
        p = Path(name_or_path)
        if (p / "tokenizer.json").exists():
            return str(p)
        hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
        repo_dir = hf_home / "hub" / f"models--{str(name_or_path).replace('/', '--')}" / "snapshots"
        if repo_dir.exists():
            for snap in sorted(repo_dir.iterdir(), reverse=True):
                if (snap / "tokenizer.json").exists():
                    return str(snap)
    return None












_BPE_LIBS: dict[tuple[str, str], ctypes.CDLL] = {}
_QWEN3_PRETOK_REGEX = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
_O200K_PRETOK_REGEX = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
_TEKKEN_PRETOK_REGEX = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
_PRETOK_MODE_BY_REGEX = {
    _QWEN3_PRETOK_REGEX: 0,
    _O200K_PRETOK_REGEX: 1,
    _TEKKEN_PRETOK_REGEX: 2,
}


class _CetrisPqPackedResult(ctypes.Structure):
    _fields_ = [
        ("out_values", ctypes.c_void_p),
        ("out_offsets", ctypes.c_void_p),
        ("out_seq_lengths", ctypes.c_void_p),
        ("out_seq_offsets", ctypes.c_void_p),
        ("out_num_bins", ctypes.c_int64),
        ("out_num_tokens", ctypes.c_int64),
        ("out_num_docs", ctypes.c_int64),
    ]


class _CetrisPackedBufOwner:
    def __init__(self, lib: ctypes.CDLL, vals: int, offs: int, slens: int, soffs: int):
        self._lib = lib
        self._vals = vals
        self._offs = offs
        self._slens = slens
        self._soffs = soffs

    def __del__(self):
        if self._vals or self._offs or self._slens or self._soffs:
            self._lib.cetris_pq_free_packed_result(
                ctypes.c_void_p(self._vals),
                ctypes.c_void_p(self._offs),
                ctypes.c_void_p(self._slens),
                ctypes.c_void_p(self._soffs),
            )
            self._vals = self._offs = self._slens = self._soffs = 0


class _CetrisTokSlab(ctypes.Structure):
    _fields_ = [
        ("values", ctypes.c_void_p),
        ("offsets", ctypes.c_void_p),
    ]


class _CetrisTokChunk(ctypes.Structure):
    _fields_ = [
        ("values", ctypes.c_void_p),
        ("offsets", ctypes.c_void_p),
        ("n_rows", ctypes.c_int64),
        ("n_tokens", ctypes.c_int64),
        ("slab_idx", ctypes.c_int32),
    ]


class _CetrisTokResult(ctypes.Structure):
    _fields_ = [
        ("slabs", ctypes.POINTER(_CetrisTokSlab)),
        ("num_slabs", ctypes.c_int32),
        ("chunks", ctypes.POINTER(_CetrisTokChunk)),
        ("num_chunks", ctypes.c_int32),
        ("total_rows", ctypes.c_int64),
        ("total_tokens", ctypes.c_int64),
    ]


class _CetrisTokChunkOwner:
    """Frees native C unpacked token + offset buffers when PyArrow drops zero-copy views."""
    __slots__ = ("_lib", "_vals", "_offs")

    def __init__(self, lib: ctypes.CDLL, vals: int, offs: int):
        self._lib = lib
        self._vals = vals
        self._offs = offs

    def __del__(self):
        if self._vals:
            self._lib.cetris_v14_free_ptr(ctypes.c_void_p(self._vals))
            self._vals = 0
        if self._offs:
            self._lib.cetris_v14_free_ptr(ctypes.c_void_p(self._offs))
            self._offs = 0


_BUILD_LIB: ctypes.CDLL | None = None


def _load_build_lib() -> ctypes.CDLL:
    global _BUILD_LIB
    if _BUILD_LIB is not None:
        return _BUILD_LIB
    bpe_src = Path(__file__).with_name("cetris_bpe.c")
    so_path = Path("/tmp") / f"libcetris_build_v15_0_{os.getuid()}.so"
    if not so_path.exists() or so_path.stat().st_mtime < bpe_src.stat().st_mtime:
        tmp_so = so_path.with_suffix(f".{os.getpid()}.tmp.so")
        subprocess.run(
            [
                "gcc", "-O1", "-msse4.2", "-DCETRIS_TU_BUILD",
                "-fno-asynchronous-unwind-tables", "-fno-semantic-interposition",
                "-pthread", "-fPIC", "-pipe", "-shared", "-Wl,-O0",
                str(bpe_src), "-o", str(tmp_so),
            ],
            check=True,
        )
        os.replace(tmp_so, so_path)
    lib = ctypes.CDLL(str(so_path))
    lib.cetris_bpe_build_bin_raw.restype = ctypes.c_int64
    lib.cetris_bpe_build_bin_raw.argtypes = [
        ctypes.c_char_p,
        ctypes.c_char_p, ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32,
        ctypes.c_char_p, ctypes.c_size_t,
        ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_char_p, ctypes.c_uint32,
        ctypes.c_char_p, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
    ]
    lib.cetris_bpe_extract_json_meta.restype = ctypes.c_int
    lib.cetris_bpe_extract_json_meta.argtypes = [
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.cetris_bpe_free_build_buf.argtypes = [ctypes.c_void_p]
    lib.cetris_bpe_build_bin_from_json.restype = ctypes.c_int64
    lib.cetris_bpe_build_bin_from_json.argtypes = [
        ctypes.c_char_p,
        ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_char_p, ctypes.c_uint32,
        ctypes.c_char_p, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_int64),
    ]
    _BUILD_LIB = lib
    return lib


def _dialect_group_from_mode(pretok_mode: int) -> str:
    if pretok_mode == 0:
        return "qwen"
    if pretok_mode in (1, 2):
        return "o200k"
    return "gemma"


def _peek_dialect_group(tok_json: str) -> str:
    try:
        import mmap as _mmap
        with open(tok_json, "rb") as f:
            sz = os.fstat(f.fileno()).st_size
            if sz <= 0:
                return "all"
            mm = _mmap.mmap(f.fileno(), 0, access=_mmap.ACCESS_READ)
            try:
                p_idx = mm.find(b'"pre_tokenizer"')
                if p_idx != -1:
                    chunk = mm[p_idx : min(sz, p_idx + 4096)]
                    if b"MergedWithPrevious" in chunk:
                        n_idx = mm.find(b'"normalizer"')
                        if n_idx != -1 and b'"Replace"' in mm[n_idx : min(sz, n_idx + 1024)]:
                            return "gemma"
                    if b"\\\\p{Lu}\\\\p{Lt}\\\\p{Lm}\\\\p{Lo}\\\\p{M}" in chunk:
                        return "o200k"
                    if b"\\\\p{L}+|\\\\p{N}" in chunk:
                        return "qwen"
            finally:
                mm.close()
    except Exception:
        pass
    return "all"


def _load_bpe_lib(dialect_group: str = "all", mode: str = "all") -> ctypes.CDLL:
    key = (dialect_group, mode)
    cached = _BPE_LIBS.get(key)
    if cached is not None:
        return cached
    bpe_src = Path(__file__).with_name("cetris_bpe.c")
    pq_src = Path(__file__).with_name("cetris_parquet.c")
    so_path = Path("/tmp") / f"libcetris_v15_0_{dialect_group}_{mode}_{os.getuid()}.so"
    latest_mtime = max(bpe_src.stat().st_mtime, pq_src.stat().st_mtime)
    if not so_path.exists() or so_path.stat().st_mtime < latest_mtime:
        pid = os.getpid()
        tmp_so = so_path.with_suffix(f".{pid}.tmp.so")
        hot = [
            "gcc", "-O2", "-mavx2", "-msse4.2", "-mbmi", "-mbmi2",
            "-mpopcnt", "-mlzcnt", "-mtune=native",
            "-fno-asynchronous-unwind-tables", "-fno-semantic-interposition",
            "-pthread", "-fPIC", "-pipe", "-c",
        ]
        objs: list[Path] = []
        cmds: list[list[str]] = []
        if dialect_group == "qwen":
            o = so_path.with_suffix(f".{pid}.bpe_qwen.o")
            objs.append(o)
            cmds.append(hot + ["-DCETRIS_TU_QWEN", "-DCETRIS_TU_CORE", str(bpe_src), "-o", str(o)])
        elif dialect_group == "o200k":
            o = so_path.with_suffix(f".{pid}.bpe_o200k.o")
            objs.append(o)
            cmds.append(hot + ["-DCETRIS_TU_O200K", "-DCETRIS_TU_CORE", str(bpe_src), "-o", str(o)])
        elif dialect_group == "gemma":
            o = so_path.with_suffix(f".{pid}.bpe_gemma.o")
            objs.append(o)
            cmds.append(hot + ["-DCETRIS_TU_GEMMA", "-DCETRIS_TU_CORE", str(bpe_src), "-o", str(o)])
        else:
            for tag, flags in (
                ("bpe_qwen", ["-DCETRIS_TU_QWEN", "-DCETRIS_TU_CORE", "-DCETRIS_TU_ALL_DIALECTS"]),
                ("bpe_o200k", ["-DCETRIS_TU_O200K"]),
                ("bpe_gemma", ["-DCETRIS_TU_GEMMA"]),
            ):
                o = so_path.with_suffix(f".{pid}.{tag}.o")
                objs.append(o)
                cmds.append(hot + flags + [str(bpe_src), "-o", str(o)])

        if mode == "dp":
            o = so_path.with_suffix(f".{pid}.pq_v13.o")
            objs.append(o)
            cmds.append(hot + ["-DCETRIS_FUSED_BPE", "-DCETRIS_TU_PQ_V13", str(pq_src), "-o", str(o)])
        elif mode == "tok":
            o = so_path.with_suffix(f".{pid}.pq_v14.o")
            objs.append(o)
            cmds.append(hot + ["-DCETRIS_FUSED_BPE", "-DCETRIS_TU_PQ_V14", str(pq_src), "-o", str(o)])
        else:
            o = so_path.with_suffix(f".{pid}.pq_all.o")
            objs.append(o)
            cmds.append(hot + ["-DCETRIS_FUSED_BPE", "-DCETRIS_TU_PQ_V13", "-DCETRIS_TU_PQ_V14", str(pq_src), "-o", str(o)])

        procs = [subprocess.Popen(c) for c in cmds]
        if any(p.wait() != 0 for p in procs):
            for _o in objs:
                try:
                    os.unlink(_o)
                except OSError:
                    pass
            raise RuntimeError(f"CETRIS v15.0 gcc -c failed for {dialect_group}/{mode}")
        subprocess.run(
            ["gcc", "-pthread", "-shared", "-Wl,-O0", *[str(o) for o in objs], "-o", str(tmp_so)],
            check=True,
        )
        for _o in objs:
            try:
                os.unlink(_o)
            except OSError:
                pass
        os.replace(tmp_so, so_path)
    lib = ctypes.CDLL(str(so_path))
    lib.cetris_bpe_open.restype = ctypes.c_void_p
    lib.cetris_bpe_open.argtypes = [ctypes.c_char_p]
    lib.cetris_bpe_vocab_size.restype = ctypes.c_uint32
    lib.cetris_bpe_vocab_size.argtypes = [ctypes.c_void_p]
    lib.cetris_bpe_close.argtypes = [ctypes.c_void_p]
    lib.cetris_bpe_free.argtypes = [ctypes.c_void_p]
    lib.cetris_pq_open.restype = ctypes.c_void_p
    lib.cetris_pq_open.argtypes = [ctypes.c_char_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64]
    lib.cetris_pq_open_auto.restype = ctypes.c_void_p
    lib.cetris_pq_open_auto.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_int64)]
    lib.cetris_pq_num_pages.restype = ctypes.c_int32
    lib.cetris_pq_num_pages.argtypes = [ctypes.c_void_p]
    lib.cetris_pq_close.argtypes = [ctypes.c_void_p]
    if hasattr(lib, "cetris_pq_carry_new"):
        lib.cetris_pq_carry_new.restype = ctypes.c_void_p
        lib.cetris_pq_carry_new.argtypes = []
        lib.cetris_pq_carry_free.argtypes = [ctypes.c_void_p]
        lib.cetris_pq_free_packed_result.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
    if hasattr(lib, "cetris_v13_session_create"):
        lib.cetris_v13_session_create.restype = ctypes.c_void_p
        lib.cetris_v13_session_create.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ]
        lib.cetris_v13_session_run_group.restype = ctypes.c_int
        lib.cetris_v13_session_run_group.argtypes = [
            ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            ctypes.POINTER(_CetrisPqPackedResult),
        ]
        lib.cetris_v13_session_destroy.argtypes = [ctypes.c_void_p]
    if hasattr(lib, "cetris_v14_tokenize_unpacked_mt"):
        lib.cetris_v14_free_ptr.argtypes = [ctypes.c_void_p]
        lib.cetris_v14_tokenize_unpacked_mt.restype = ctypes.c_int
        lib.cetris_v14_tokenize_unpacked_mt.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            ctypes.POINTER(_CetrisTokResult),
        ]
    _BPE_LIBS[key] = lib
    return lib


class _CetrisBpeBufOwner:
    """Frees native C token + offset buffers once PyArrow drops the zero-copy views."""
    __slots__ = ("_lib", "_toks_ptr", "_offs_ptr")

    def __init__(self, lib: ctypes.CDLL, toks_ptr: int, offs_ptr: int):
        self._lib = lib
        self._toks_ptr = toks_ptr
        self._offs_ptr = offs_ptr

    def __del__(self):
        if self._toks_ptr:
            self._lib.cetris_bpe_free(ctypes.c_void_p(self._toks_ptr))
            self._toks_ptr = 0
        if self._offs_ptr:
            self._lib.cetris_bpe_free(ctypes.c_void_p(self._offs_ptr))
            self._offs_ptr = 0


def _build_or_load_ucat_bytes(pretok_mode: int) -> bytes:
    if pretok_mode == 3:
        return bytes(557056)
    import unicodedata
    ucat_path = f"/tmp/cetris_ucat_v2_{os.getuid()}.bin"
    if os.path.isfile(ucat_path) and os.path.getsize(ucat_path) == 557056:
        return Path(ucat_path).read_bytes()
    ucat = bytearray(557056)
    _cat_map = {
        "Ll": 1, "Lu": 2, "Lt": 2, "Lm": 3, "Lo": 3,
        "Mn": 4, "Mc": 4, "Me": 4, "Nd": 5, "Nl": 5, "No": 5,
        "Zs": 6, "Zl": 6, "Zp": 6,
    }
    _uc_cat = unicodedata.category
    _cget = _cat_map.get
    ucat[0xAC00 >> 1 : 0xD7A4 >> 1] = b"\x33" * ((0xD7A4 - 0xAC00) >> 1)
    for _lo, _hi in ((0x0000, 0xAC00), (0xD7A4, 0xD800), (0xF900, 0x34000), (0xE0000, 0xE0200)):
        for cp in range(_lo, _hi):
            v = _cget(_uc_cat(chr(cp)), 0)
            if v:
                ucat[cp >> 1] |= (v << 4) if (cp & 1) else v
    for cp in (0x09, 0x0A, 0x0B, 0x0C, 0x0D, 0x85):
        ucat[cp >> 1] |= (6 << 4) if (cp & 1) else 6
    ucat_bytes = bytes(ucat)
    tmp_u = f"{ucat_path}.{os.getpid()}.tmp"
    Path(tmp_u).write_bytes(ucat_bytes)
    os.replace(tmp_u, ucat_path)
    return ucat_bytes


def _try_open_cetris_bpe(model_dir: str, mode: str = "dp") -> tuple[ctypes.CDLL, int, int, int | None] | None:
    """Open or compile /tmp-mmapped C BPE table for Qwen3, o200k, Tekken, and Gemma 4."""
    import hashlib
    import json
    import struct

    tok_json = os.path.join(model_dir, "tokenizer.json")
    if not os.path.isfile(tok_json):
        return None
    try:
        st = os.stat(tok_json)
        key = hashlib.sha256(
            f"{os.path.realpath(tok_json)}:{st.st_size}:{st.st_mtime_ns}".encode()
        ).hexdigest()[:16]
        bin_path = f"/tmp/cetris_bpe_v8_{os.getuid()}_{key}.bin"
        meta_path = f"/tmp/cetris_bpe_v8_{os.getuid()}_{key}.meta.json"
        unsup_path = f"/tmp/cetris_bpe_v8_{os.getuid()}_{key}.unsupported"
        if os.path.isfile(unsup_path):
            return None

        lib: ctypes.CDLL | None = None
        eos_id_meta: int | None = None
        if not os.path.isfile(bin_path) or not os.path.isfile(meta_path):
            import threading
            peek_dg = _peek_dialect_group(tok_json)
            _bg_lib_box: list = []
            _bg_lib_err: list = []
            def _bg_compile_lib():
                try:
                    _bg_lib_box.append(_load_bpe_lib(peek_dg, mode))
                except BaseException as _exc:
                    _bg_lib_err.append(_exc)
            _bg_build_box: list[ctypes.CDLL] = []
            _bg_build_err: list[BaseException] = []
            def _bg_load_build() -> None:
                try:
                    _bg_build_box.append(_load_build_lib())
                except BaseException as exc:
                    _bg_build_err.append(exc)

            _bg_lib_thread = threading.Thread(target=_bg_compile_lib)
            _bg_lib_thread.start()
            _bg_build_thread = threading.Thread(target=_bg_load_build, daemon=True)
            _bg_build_thread.start()
            try:
                _bg_build_thread.join()
                if _bg_build_err:
                    raise _bg_build_err[0]
                build_lib = _bg_build_box[0]

                # Fast streaming C JSON metadata extraction (skips 30 MB vocab/merges in Python)
                c_meta_ptr = ctypes.c_void_p(0)
                c_meta_len = ctypes.c_size_t(0)
                c_ranges = (ctypes.c_uint64 * 4)()
                c_json_ok = (
                    build_lib.cetris_bpe_extract_json_meta(
                        tok_json.encode("utf-8"),
                        ctypes.byref(c_meta_ptr),
                        ctypes.byref(c_meta_len),
                        c_ranges,
                    ) == 0
                )
                if c_json_ok:
                    try:
                        meta_raw = ctypes.string_at(c_meta_ptr.value, c_meta_len.value)
                    finally:
                        build_lib.cetris_bpe_free_build_buf(c_meta_ptr)
                    cfg = json.loads(meta_raw)
                else:
                    try:
                        import orjson as _orjson
                        cfg = _orjson.loads(Path(tok_json).read_bytes())
                    except Exception:
                        cfg = json.loads(Path(tok_json).read_bytes())

                norm = cfg.get("normalizer")
                model = cfg.get("model", {})
                pre = cfg.get("pre_tokenizer") or {}
                if model.get("type") != "BPE":
                    Path(unsup_path).touch()
                    return None

                is_gemma4 = (
                    isinstance(norm, dict)
                    and norm.get("type") == "Replace"
                    and (norm.get("pattern") or {}).get("String") == " "
                    and norm.get("content") == "\u2581"
                    and pre.get("type") == "Split"
                    and (pre.get("pattern") or {}).get("String") == " "
                    and pre.get("behavior") == "MergedWithPrevious"
                    and not pre.get("invert", False)
                    and bool(model.get("byte_fallback", False))
                )

                pretok_mode: int | None = None
                if is_gemma4:
                    pretok_mode = 3
                else:
                    if (norm is not None and norm.get("type") != "NFC") or model.get("byte_fallback", False):
                        Path(unsup_path).touch()
                        return None
                    pts = pre.get("pretokenizers") if pre.get("type") == "Sequence" else None
                    if (
                        not pts
                        or len(pts) != 2
                        or pts[0].get("type") != "Split"
                        or pts[0].get("behavior") != "Isolated"
                        or pts[0].get("invert", False)
                        or pts[1].get("type") != "ByteLevel"
                        or pts[1].get("add_prefix_space", False)
                        or pts[1].get("use_regex", False)
                    ):
                        Path(unsup_path).touch()
                        return None
                    pretok_mode = _PRETOK_MODE_BY_REGEX.get((pts[0].get("pattern") or {}).get("Regex"))
                    if pretok_mode is None:
                        Path(unsup_path).touch()
                        return None

                added = cfg.get("added_tokens", [])
                if any(
                    t.get("lstrip") or t.get("rstrip") or t.get("single_word") or t.get("normalized")
                    or len(t["content"].encode("utf-8")) > 56
                    for t in added
                ):
                    Path(unsup_path).touch()
                    return None

                ignore_merges = 1 if model.get("ignore_merges", False) else 0
                ucat_bytes = _build_or_load_ucat_bytes(pretok_mode)
                specials = sorted(added, key=lambda t: -len(t["content"]))
                specials_raw = b"".join(
                    struct.pack("<II56s", sp["id"], len(sp["content"].encode("utf-8")), sp["content"].encode("utf-8"))
                    for sp in specials
                )

                eos_tok_for_c: bytes | None = None
                tc_path = os.path.join(model_dir, "tokenizer_config.json")
                if os.path.isfile(tc_path):
                    tc = json.loads(Path(tc_path).read_bytes())
                    eos_tok = tc.get("eos_token")
                    if isinstance(eos_tok, dict):
                        eos_tok = eos_tok.get("content")
                    if isinstance(eos_tok, str):
                        for sp in added:
                            if sp.get("content") == eos_tok:
                                eos_id_meta = int(sp["id"])
                                break
                        if eos_id_meta is None:
                            eos_tok_for_c = eos_tok.encode("utf-8")

                tmp_bin = f"{bin_path}.{os.getpid()}.tmp"
                nd = -1
                vocab_size = 0
                if c_json_ok:
                    c_vsz = ctypes.c_uint32(0)
                    c_eos = ctypes.c_int64(-1)
                    nd = build_lib.cetris_bpe_build_bin_from_json(
                        tok_json.encode("utf-8"),
                        c_ranges[0], c_ranges[1], c_ranges[2], c_ranges[3],
                        tmp_bin.encode("utf-8"),
                        ucat_bytes,
                        specials_raw, len(specials),
                        eos_tok_for_c, len(eos_tok_for_c) if eos_tok_for_c else 0,
                        pretok_mode, ignore_merges,
                        ctypes.byref(c_vsz), ctypes.byref(c_eos),
                    )
                    if nd >= 0:
                        vocab_size = int(c_vsz.value)
                        if eos_id_meta is None and c_eos.value >= 0:
                            eos_id_meta = int(c_eos.value)

                if nd < 0:
                    # Automatic fallback to Python orjson + cetris_bpe_build_bin_raw
                    import itertools
                    if c_json_ok:
                        try:
                            import orjson as _orjson
                            cfg = _orjson.loads(Path(tok_json).read_bytes())
                        except Exception:
                            cfg = json.loads(Path(tok_json).read_bytes())
                        model = cfg.get("model", {})
                    vocab = model["vocab"]
                    merges = model["merges"]
                    n_vocab = len(vocab)
                    vocab_raw = ("\x00".join(vocab.keys()) + "\x00").encode("utf-8") if n_vocab else b""
                    vocab_ids_in = np.fromiter(vocab.values(), dtype=np.uint32, count=n_vocab)
                    n_merges = len(merges)
                    if n_merges:
                        if isinstance(merges[0], list):
                            merge_raw = ("\x00".join(itertools.chain.from_iterable(merges)) + "\x00").encode("utf-8")
                        else:
                            merge_raw = ("\x00".join(p for m in merges for p in m.split(" ")) + "\x00").encode("utf-8")
                    else:
                        merge_raw = b""
                    ht_bits = (21 if n_merges > 450000 else 20) if pretok_mode == 3 else 20
                    direct_bits = 19 if pretok_mode == 3 else (18 if n_vocab <= 160000 else 19)
                    vocab_size = n_vocab + sum(1 for sp in added if sp["content"] not in vocab)
                    if eos_id_meta is None and eos_tok_for_c is not None:
                        et_str = eos_tok_for_c.decode("utf-8")
                        if et_str in vocab:
                            eos_id_meta = int(vocab[et_str])
                    nd = build_lib.cetris_bpe_build_bin_raw(
                        tmp_bin.encode("utf-8"),
                        vocab_raw, len(vocab_raw),
                        vocab_ids_in.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)), n_vocab,
                        merge_raw, len(merge_raw), n_merges, ht_bits,
                        ucat_bytes, direct_bits,
                        specials_raw, len(specials), vocab_size,
                        pretok_mode, ignore_merges,
                    )
                    if nd < 0:
                        if os.path.exists(tmp_bin):
                            os.unlink(tmp_bin)
                        return None

                if eos_id_meta is None:
                    cfg_path = os.path.join(model_dir, "config.json")
                    if os.path.isfile(cfg_path):
                        raw_eos = json.loads(Path(cfg_path).read_bytes()).get("eos_token_id")
                        raw_eos = raw_eos[0] if isinstance(raw_eos, list) and raw_eos else raw_eos
                        if raw_eos is not None:
                            eos_id_meta = int(raw_eos)

                os.replace(tmp_bin, bin_path)
                actual_dg = _dialect_group_from_mode(pretok_mode)
                tmp_meta = f"{meta_path}.{os.getpid()}.tmp"
                Path(tmp_meta).write_text(json.dumps({
                    "eos_id": eos_id_meta,
                    "vocab_size": vocab_size,
                    "dialect_group": actual_dg,
                }))
                os.replace(tmp_meta, meta_path)
                _bg_lib_thread.join()
                if _bg_lib_err:
                    raise _bg_lib_err[0]
                if peek_dg in (actual_dg, "all"):
                    lib = _bg_lib_box[0]
                else:
                    lib = _load_bpe_lib(actual_dg, mode)
            finally:
                if _bg_build_thread.is_alive():
                    _bg_build_thread.join()
                if _bg_lib_thread.is_alive():
                    _bg_lib_thread.join()
        else:
            meta_obj = json.loads(Path(meta_path).read_bytes())
            eos_id_meta = meta_obj.get("eos_id")
            dg = meta_obj.get("dialect_group") or _peek_dialect_group(tok_json)
            lib = _load_bpe_lib(dg, mode)

        handle = lib.cetris_bpe_open(bin_path.encode("utf-8"))
        if not handle:
            return None
        return lib, int(handle), int(lib.cetris_bpe_vocab_size(ctypes.c_void_p(handle))), eos_id_meta
    except Exception:
        return None










_GT_SUPPORTS_MEMVIEW: bool | None = None









def run_cetris_direct_text_bake(
    parquet_path: str,
    dest: str,
    model_name_or_path: str,
    model_dir: str,
    *,
    text_field: str = "text",
    max_length: int = 4096,
    pack_sequences: bool = True,
    packing_strategy: str = "bfd",
    append_eos: bool = True,
    num_proc: int = 16,
    overwrite: bool = False,
) -> bool:
    """Direct in-process Cetris text bake for run_dataset_preparation (skips Dataset/bake overhead)."""
    import datetime
    import json
    import shutil
    from concurrent.futures import ThreadPoolExecutor
    import re as _re
    _meta_py = Path(__file__).resolve().parents[2] / "preprocessed" / "metadata.py"
    _m_pv = _re.search(r'^PREPROCESSING_VERSION\s*=\s*["\']([^"\']+)["\']', _meta_py.read_text(), _re.M) if _meta_py.is_file() else None
    PREPROCESSING_VERSION = _m_pv.group(1) if _m_pv else "1.0"

    if os.path.exists(dest) and not overwrite:
        raise FileExistsError(f"Output path already exists: {dest}. Use --overwrite to replace.")
    if pack_sequences and (packing_strategy != "bfd" or max_length > 4096):
        return False

    import pyarrow as pa
    n_chunks = max(16, num_proc * 2)

    bpe_info = _try_open_cetris_bpe(model_dir, mode="dp")
    pq_handle = 0
    pq_lib = None
    c_chunks = None
    c_chunks_owned = False
    if bpe_info is None:
        return False
    bpe_lib = bpe_info[0]
    c_num_rows = ctypes.c_int64(0)
    pq_handle = int(
        bpe_lib.cetris_pq_open_auto(
            parquet_path.encode("utf-8"),
            text_field.encode("utf-8"),
            ctypes.byref(c_num_rows),
        )
    )
    if not pq_handle:
        bpe_lib.cetris_bpe_close(ctypes.c_void_p(bpe_info[1]))
        return False
    num_rows = int(c_num_rows.value)

    gt_tok = None
    chunks = None
    if bpe_info is None:
        os.environ.setdefault("RAYON_NUM_THREADS", str(num_proc))
        import awkward as ak
        import gigatoken as gt
        _pybytes_alloc = ctypes.pythonapi.PyBytes_FromStringAndSize
        _pybytes_alloc.argtypes = [ctypes.c_void_p, ctypes.c_ssize_t]
        _pybytes_alloc.restype = ctypes.py_object
        _pybytes_ptr = ctypes.pythonapi.PyBytes_AsString
        _pybytes_ptr.argtypes = [ctypes.py_object]
        _pybytes_ptr.restype = ctypes.c_void_p

        def _copy_chunks():
            ch = []
            dst_ptrs = (ctypes.c_void_p * n_chunks)()
            for i in range(n_chunks):
                ln = int(c_chunks[i].len)
                if ln > 0:
                    buf = _pybytes_alloc(None, ln)
                    ch.append(buf)
                    dst_ptrs[i] = _pybytes_ptr(buf)
                else:
                    dst_ptrs[i] = 0
            pq_lib.cetris_copy_and_free_chunks_mt(c_chunks, dst_ptrs, n_chunks, num_proc)
            return ch

        with ThreadPoolExecutor(max_workers=1) as ex:
            cp_fut = ex.submit(_copy_chunks)
            gt_tok = _get_gt_tokenizer(model_dir)
            chunks = cp_fut.result()
        c_chunks_owned = False
        vocab_size_meta = int(gt_tok.vocab_size)
    else:
        vocab_size_meta = bpe_info[2]

    eos_id = None
    if append_eos:
        if bpe_info is not None and bpe_info[3] is not None:
            eos_id = int(bpe_info[3])
        cfg_path = os.path.join(model_dir, "config.json")
        if eos_id is None and os.path.exists(cfg_path):
            raw_eos = json.loads(open(cfg_path).read()).get("eos_token_id")
            eos_id = raw_eos[0] if isinstance(raw_eos, list) and raw_eos else raw_eos
        if eos_id is None and gt_tok is not None:
            tc_path = os.path.join(model_dir, "tokenizer_config.json")
            if os.path.exists(tc_path):
                tc = json.loads(open(tc_path).read())
                eos_tok = tc.get("eos_token")
                if isinstance(eos_tok, dict):
                    eos_tok = eos_tok.get("content")
                if isinstance(eos_tok, str):
                    eos_id = gt_tok.vocab.get(eos_tok) if isinstance(gt_tok.vocab, dict) else gt_tok.vocab().get(eos_tok)
        if eos_id is not None:
            eos_id = int(eos_id)

    parent = os.path.dirname(dest) or "."
    os.makedirs(parent, exist_ok=True)
    staged = f"{dest}.cetris_staging_{os.getpid()}"
    if os.path.exists(staged):
        shutil.rmtree(staged, ignore_errors=True)
    try:
        train_dir = os.path.join(staged, "train")
        os.makedirs(train_dir, exist_ok=True)
        arrow_path = os.path.join(train_dir, "data-00000-of-00001.arrow")

        if pack_sequences:
            schema = pa.schema([
                pa.field("input_ids", pa.large_list(pa.int32())),
                pa.field("seq_lengths", pa.list_(pa.int32())),
            ])
        else:
            schema = pa.schema([pa.field("input_ids", pa.large_list(pa.int32()))])

        num_out_rows = 0
        batch_rows = 1000
        if bpe_info is not None:
            bpe_lib, bpe_handle = bpe_info[0], bpe_info[1]
            num_pages = int(bpe_lib.cetris_pq_num_pages(ctypes.c_void_p(pq_handle)))
            if num_pages >= 24 and pack_sequences and max_length <= 4096:
                _cuts = [0]
                _acc = 0.0
                for _f in (0.16, 0.18, 0.18, 0.16, 0.14, 0.10):
                    _acc += _f
                    _cuts.append(max(_cuts[-1] + 1, min(num_pages - 1, int(round(_acc * num_pages)))))
                _cuts.append(num_pages)
                groups = [(_cuts[i], _cuts[i + 1]) for i in range(len(_cuts) - 1) if _cuts[i] < _cuts[i + 1]]
                n_groups = len(groups)
            elif num_pages >= 12:
                _cuts = [0]
                _acc = 0.0
                for _f in (0.32, 0.30, 0.24):
                    _acc += _f
                    _cuts.append(max(_cuts[-1] + 1, min(num_pages - 1, int(round(_acc * num_pages)))))
                _cuts.append(num_pages)
                groups = [(_cuts[i], _cuts[i + 1]) for i in range(len(_cuts) - 1) if _cuts[i] < _cuts[i + 1]]
                n_groups = len(groups)
            else:
                n_groups = 1
                groups = [(0, num_pages)]
        else:
            n_groups = 4 if len(chunks) >= 8 else 1
            step = max(1, (len(chunks) + n_groups - 1) // n_groups)
            groups = [chunks[i : i + step] for i in range(0, len(chunks), step)]

        with pa.OSFile(arrow_path, "wb") as _raw_sink, pa.BufferedOutputStream(_raw_sink, 16 * 1024 * 1024) as sink:
            with pa.ipc.new_stream(sink, schema) as writer:
                if bpe_info is not None and pack_sequences and max_length <= 4096:
                    import queue
                    import threading

                    write_q: queue.Queue = queue.Queue(maxsize=2)
                    free_slots: queue.Queue = queue.Queue(maxsize=2)
                    free_slots.put(0)
                    free_slots.put(1)
                    writer_err: list[BaseException] = []

                    sync_fd = os.open(arrow_path, os.O_WRONLY)

                    def _io_writer():
                        try:
                            while True:
                                item = write_q.get()
                                if item is None:
                                    break
                                s_idx, tbl, do_sync = item
                                try:
                                    writer.write_table(tbl)
                                finally:
                                    del tbl
                                    free_slots.put(s_idx)
                                if do_sync:
                                    sink.flush()
                                    os.fdatasync(sync_fd)
                        except BaseException as exc:
                            writer_err.append(exc)
                            try:
                                free_slots.put_nowait(-1)
                            except Exception:
                                pass

                    wt = threading.Thread(target=_io_writer, daemon=True)
                    wt.start()
                    append_eos_flag = 1 if (append_eos and eos_id is not None) else 0
                    eos_val = int(eos_id) if eos_id is not None else 0
                    sess_ptr = bpe_lib.cetris_v13_session_create(
                        ctypes.c_void_p(pq_handle),
                        ctypes.c_void_p(bpe_handle),
                        batch_rows,
                        max_length,
                        eos_val,
                        append_eos_flag,
                        num_proc,
                    )
                    if not sess_ptr:
                        write_q.put(None)
                        wt.join()
                        os.close(sync_fd)
                        raise RuntimeError("cetris_v13_session_create failed")
                    try:
                        for gi, (p0, p1) in enumerate(groups):
                            slot_idx = free_slots.get()
                            if writer_err or slot_idx < 0:
                                raise writer_err[0] if writer_err else RuntimeError("writer failed")
                            out_res = _CetrisPqPackedResult()
                            is_last_grp = 1 if gi == len(groups) - 1 else 0
                            rc = bpe_lib.cetris_v13_session_run_group(
                                ctypes.c_void_p(sess_ptr),
                                slot_idx,
                                p0,
                                p1,
                                is_last_grp,
                                ctypes.byref(out_res),
                            )
                            if rc != 0:
                                free_slots.put(slot_idx)
                                raise RuntimeError(f"cetris_v13_session_run_group failed rc={rc}")
                            nb = int(out_res.out_num_bins)
                            if nb > 0:
                                nt_out = int(out_res.out_num_tokens)
                                nd_out = int(out_res.out_num_docs)
                                val_buf = pa.foreign_buffer(int(out_res.out_values), nt_out * 4)
                                off_buf = pa.foreign_buffer(int(out_res.out_offsets), (nb + 1) * 8)
                                slen_buf = pa.foreign_buffer(int(out_res.out_seq_lengths), nd_out * 4)
                                soff_buf = pa.foreign_buffer(int(out_res.out_seq_offsets), (nb + 1) * 4)
                                input_ids_arr = pa.LargeListArray.from_buffers(
                                    pa.large_list(pa.int32()),
                                    nb,
                                    [None, off_buf],
                                    children=[pa.Array.from_buffers(pa.int32(), nt_out, [None, val_buf])],
                                )
                                seq_lens_arr = pa.ListArray.from_buffers(
                                    pa.list_(pa.int32()),
                                    nb,
                                    [None, soff_buf],
                                    children=[pa.Array.from_buffers(pa.int32(), nd_out, [None, slen_buf])],
                                )
                                tbl = pa.Table.from_arrays([input_ids_arr, seq_lens_arr], schema=schema)
                                write_q.put((slot_idx, tbl, is_last_grp == 0))
                                num_out_rows += nb
                            else:
                                free_slots.put(slot_idx)
                    finally:
                        write_q.put(None)
                        wt.join()
                        os.close(sync_fd)
                        bpe_lib.cetris_v13_session_destroy(ctypes.c_void_p(sess_ptr))
                    if writer_err:
                        raise writer_err[0]
                else:
                    def _pack_and_write(arr_list: list[pa.LargeListArray], is_last: bool = False) -> int:
                        written = 0
                        for arr in arr_list:
                            if len(arr) == 0:
                                continue
                            if pack_sequences:
                                pack_nt = (num_proc if (is_last or n_groups == 1 or num_proc < 8) else 2)
                                tbl = pack_bfd_arrow_u32_to_i32(
                                    arr, seq_length=max_length, eos_id=eos_id,
                                    batch_rows=batch_rows, num_threads=pack_nt,
                                )
                            else:
                                pack_nt = (num_proc if (is_last or n_groups == 1 or num_proc < 8) else 2)
                                tbl = append_eos_arrow_u32_to_i32(arr, eos_id=eos_id, num_threads=pack_nt)
                            writer.write_table(tbl)
                            written += tbl.num_rows
                        return written

                    carry: pa.LargeListArray | None = None
                    pending_fut = None
                    with ThreadPoolExecutor(max_workers=1) as w_ex:
                        for gi, grp in enumerate(groups):
                            if bpe_info is not None:
                                out_toks = ctypes.c_void_p(0)
                                out_offs = ctypes.c_void_p(0)
                                out_ndocs = ctypes.c_size_t(0)
                                out_ntoks = ctypes.c_size_t(0)
                                p0, p1 = grp
                                bpe_rc = bpe_lib.cetris_pq_encode_pages_bpe_mt(
                                    ctypes.c_void_p(pq_handle),
                                    ctypes.c_void_p(bpe_handle),
                                    p0,
                                    p1,
                                    num_proc,
                                    ctypes.byref(out_toks),
                                    ctypes.byref(out_offs),
                                    ctypes.byref(out_ndocs),
                                    ctypes.byref(out_ntoks),
                                )
                                if bpe_rc != 0:
                                    raise RuntimeError(f"cetris_pq_encode_pages_bpe_mt failed rc={bpe_rc}")
                                owner = _CetrisBpeBufOwner(bpe_lib, int(out_toks.value), int(out_offs.value))
                                nd_val = int(out_ndocs.value)
                                nt_val = int(out_ntoks.value)
                                off_buf = pa.foreign_buffer(int(out_offs.value), (nd_val + 1) * 8, base=owner)
                                val_buf = pa.foreign_buffer(int(out_toks.value), nt_val * 4, base=owner)
                                pa_arr = pa.LargeListArray.from_buffers(
                                    pa.large_list(pa.uint32()),
                                    nd_val,
                                    [None, off_buf],
                                    children=[pa.Array.from_buffers(pa.uint32(), nt_val, [None, val_buf])],
                                )
                            else:
                                ak_out = gt_tok.encode_batch(gt.BytesSource(grp, separator=b"\xff"))
                                pa_arr = ak.to_arrow(ak_out, extensionarray=False)
                            to_write: list[pa.LargeListArray] = []

                            if pack_sequences:
                                if carry is not None and len(carry) > 0:
                                    need = batch_rows - len(carry)
                                    if len(pa_arr) >= need:
                                        to_write.append(pa.concat_arrays([carry, pa_arr.slice(0, need)]))
                                        pa_arr = pa_arr.slice(need)
                                        carry = None
                                    else:
                                        carry = pa.concat_arrays([carry, pa_arr])
                                        pa_arr = pa_arr.slice(0, 0)
                                if gi < len(groups) - 1:
                                    full = (len(pa_arr) // batch_rows) * batch_rows
                                    if full > 0:
                                        to_write.append(pa_arr.slice(0, full))
                                    rem = len(pa_arr) - full
                                    if rem > 0:
                                        carry = pa_arr.slice(full)
                                else:
                                    if carry is not None and len(carry) > 0:
                                        to_write.append(carry)
                                        carry = None
                                    if len(pa_arr) > 0:
                                        to_write.append(pa_arr)
                            else:
                                to_write.append(pa_arr)

                            if pending_fut is not None:
                                num_out_rows += pending_fut.result()
                            pending_fut = w_ex.submit(_pack_and_write, to_write, gi == len(groups) - 1)

                        if pending_fut is not None:
                            num_out_rows += pending_fut.result()

        with open(os.path.join(staged, "dataset_dict.json"), "w") as f:
            json.dump({"splits": ["train"]}, f)

        features = {"input_ids": {"feature": {"dtype": "int32", "_type": "Value"}, "_type": "LargeList"}}
        if pack_sequences:
            features["seq_lengths"] = {"feature": {"dtype": "int32", "_type": "Value"}, "_type": "Sequence"}

        arrow_bytes = os.path.getsize(arrow_path)
        ds_info = {
            "builder_name": None,
            "citation": "",
            "config_name": None,
            "dataset_name": None,
            "dataset_size": arrow_bytes,
            "description": "",
            "download_checksums": None,
            "download_size": None,
            "features": features,
            "homepage": "",
            "license": "",
            "size_in_bytes": None,
            "splits": {"train": {"name": "train", "num_bytes": arrow_bytes, "num_examples": num_out_rows}},
            "version": None,
        }
        with open(os.path.join(train_dir, "dataset_info.json"), "w") as f:
            json.dump(ds_info, f)

        state = {
            "_data_files": [{"filename": "data-00000-of-00001.arrow"}],
            "_fingerprint": "cetris_fast_v3",
            "_format_columns": None,
            "_format_kwargs": {},
            "_format_type": None,
            "_output_all_columns": False,
            "_split": "train",
        }
        with open(os.path.join(train_dir, "state.json"), "w") as f:
            json.dump(state, f)

        meta = {
            "version": PREPROCESSING_VERSION,
            "preprocessed": True,
            "model_name": model_name_or_path,
            "tokenizer_vocab_size": vocab_size_meta,
            "rendered_chat_template": None,
            "eos_token_ids": None,
            "final_turn_closer_ids": None,
            "max_length": max_length,
            "packed": pack_sequences,
            "packing_strategy": packing_strategy if pack_sequences else None,
            "train_on_completions_only": False,
            "is_vlm": False,
            "has_pixel_values": False,
            "num_shards": 1,
            "total_train_examples": num_out_rows,
            "total_test_examples": 0,
            "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "config": {
                "model_name_or_path": model_name_or_path,
                "max_length": max_length,
                "mode": "text",
                "text_field": text_field,
                "append_eos": append_eos,
                "pack_sequences": pack_sequences,
                "packing_strategy": packing_strategy,
                "train_on_completions_only": False,
                "num_shards": 1,
                "num_proc": num_proc,
                "tokenizer_backend": "cetris_bpe" if bpe_info is not None else "gigatoken",
                "is_vlm": False,
            },
        }
        with open(os.path.join(staged, "metadata.json"), "w") as f:
            json.dump(meta, f, indent=2)

        if os.path.exists(dest):
            prev = f"{dest}.cetris_prev_{os.getpid()}"
            os.rename(dest, prev)
            try:
                os.rename(staged, dest)
            except OSError:
                os.rename(prev, dest)
                raise
            shutil.rmtree(prev, ignore_errors=True)
        else:
            os.rename(staged, dest)
    except BaseException:
        shutil.rmtree(staged, ignore_errors=True)
        raise
    finally:
        if pq_handle and bpe_info is not None:
            bpe_info[0].cetris_pq_close(ctypes.c_void_p(pq_handle))
        if c_chunks_owned and pq_lib is not None and c_chunks is not None:
            pq_lib.cetris_free_chunks(c_chunks, n_chunks)
        if bpe_info is not None:
            bpe_info[0].cetris_bpe_close(ctypes.c_void_p(bpe_info[1]))

    return True


# v15.0: lazy per-(dialect, mode) compilation triggered on first _try_open_cetris_bpe call


def run_cetris_direct_tokenization(
    dataset,
    tokenizer,
    config,
    split_name: str,
    num_proc: int = 16,
):
    """Direct zero-copy C Snappy->BPE->int32 Arrow tokenization for unpacked text-mode datasets."""
    import json
    import numpy as np
    import pyarrow as pa
    from datasets import Dataset

    parquet_path = getattr(dataset, "_cetris_parquet_path", None)
    if not parquet_path or not os.path.isfile(parquet_path):
        return None

    text_field = config.text_field
    bpe_info = getattr(tokenizer, "_cetris_bpe_info", None)
    owns_bpe = False
    if bpe_info is None or not hasattr(bpe_info[0], "cetris_v14_tokenize_unpacked_mt"):
        model_dir = getattr(tokenizer, "name_or_path", None)
        if not model_dir or not os.path.isdir(model_dir):
            return None
        bpe_info = _try_open_cetris_bpe(model_dir, mode="tok")
        if bpe_info is None:
            return None
        owns_bpe = True

    bpe_lib, bpe_ptr, _vocab_sz, bpe_eos = bpe_info

    eos_id = getattr(tokenizer, "eos_token_id", None)
    if eos_id is None and bpe_eos is not None:
        eos_id = int(bpe_eos)
    if eos_id is None and config.append_eos:
        model_dir = getattr(tokenizer, "name_or_path", None)
        if model_dir:
            cfg_path = os.path.join(model_dir, "config.json")
            if os.path.exists(cfg_path):
                raw_eos = json.loads(open(cfg_path).read()).get("eos_token_id")
                raw_eos = raw_eos[0] if isinstance(raw_eos, list) and raw_eos else raw_eos
                if raw_eos is not None:
                    eos_id = int(raw_eos)
    if config.append_eos and eos_id is None:
        if owns_bpe:
            bpe_lib.cetris_bpe_close(ctypes.c_void_p(bpe_ptr))
        return None

    add_eos = bool(config.append_eos and eos_id is not None)
    truncate = not config.pack_sequences
    need_mask = not config.pack_sequences
    cap = (config.max_length - 1 if add_eos else config.max_length) if truncate else 0
    if truncate and cap < 0:
        if owns_bpe:
            bpe_lib.cetris_bpe_close(ctypes.c_void_p(bpe_ptr))
        return None

    c_num_rows = ctypes.c_int64(0)
    pq_handle = int(
        bpe_lib.cetris_pq_open_auto(
            parquet_path.encode("utf-8"),
            text_field.encode("utf-8"),
            ctypes.byref(c_num_rows),
        )
    )
    if not pq_handle:
        if owns_bpe:
            bpe_lib.cetris_bpe_close(ctypes.c_void_p(bpe_ptr))
        return None
    num_rows = int(c_num_rows.value)

    tok_res = _CetrisTokResult()
    try:
        rc = bpe_lib.cetris_v14_tokenize_unpacked_mt(
            ctypes.c_void_p(pq_handle),
            ctypes.c_void_p(bpe_ptr),
            int(eos_id) if eos_id is not None else 0,
            1 if add_eos else 0,
            1 if truncate else 0,
            int(cap),
            int(num_proc),
            0,
            ctypes.byref(tok_res),
        )
    finally:
        bpe_lib.cetris_pq_close(ctypes.c_void_p(pq_handle))
        if owns_bpe:
            bpe_lib.cetris_bpe_close(ctypes.c_void_p(bpe_ptr))

    if rc != 0:
        return None

    n_slabs = int(tok_res.num_slabs)
    n_chunks = int(tok_res.num_chunks)
    total_rows = int(tok_res.total_rows)
    total_tokens = int(tok_res.total_tokens)
    list_i32 = pa.list_(pa.int32())
    list_i8 = pa.list_(pa.int8()) if need_mask else None
    id_chunks = []
    mask_chunks = []
    try:
        slab_owners = [
            _CetrisTokChunkOwner(bpe_lib, int(tok_res.slabs[t].values or 0), int(tok_res.slabs[t].offsets or 0))
            for t in range(n_slabs)
        ]
        for i in range(n_chunks):
            ch = tok_res.chunks[i]
            v_ptr = int(ch.values)
            o_ptr = int(ch.offsets)
            nr = int(ch.n_rows)
            nt = int(ch.n_tokens)
            owner = slab_owners[int(ch.slab_idx)]
            offs_buf = pa.foreign_buffer(o_ptr, (nr + 1) * 4, base=owner)
            vals_buf = pa.foreign_buffer(v_ptr, max(nt, 1) * 4, base=owner)
            vals_arr = pa.Array.from_buffers(pa.int32(), nt, [None, vals_buf])
            id_chunks.append(pa.Array.from_buffers(list_i32, nr, [None, offs_buf], children=[vals_arr]))
            if need_mask:
                m_vals = pa.array(np.ones(nt, dtype=np.int8))
                mask_chunks.append(pa.Array.from_buffers(list_i8, nr, [None, offs_buf], children=[m_vals]))
    finally:
        if tok_res.slabs:
            bpe_lib.cetris_v14_free_ptr(ctypes.cast(tok_res.slabs, ctypes.c_void_p))
        if tok_res.chunks:
            bpe_lib.cetris_v14_free_ptr(ctypes.cast(tok_res.chunks, ctypes.c_void_p))

    if id_chunks:
        cols = {"input_ids": pa.chunked_array(id_chunks, type=list_i32)}
        if need_mask:
            cols["attention_mask"] = pa.chunked_array(mask_chunks, type=list_i8)
        table = pa.table(cols)
    else:
        cols = {"input_ids": pa.array([], type=list_i32)}
        if need_mask:
            cols["attention_mask"] = pa.array([], type=list_i8)
        table = pa.table(cols)

    import hashlib
    from datasets import DatasetInfo, Features, Sequence, Value
    from datasets.table import InMemoryTable

    feat_dict = {"input_ids": Sequence(Value("int32"))}
    if need_mask:
        feat_dict["attention_mask"] = Sequence(Value("int8"))
    st_pq = os.stat(parquet_path)
    fp = hashlib.md5(
        f"cetris_v14_1:{parquet_path}:{st_pq.st_size}:{st_pq.st_mtime_ns}:"
        f"{getattr(tokenizer, 'name_or_path', '')}:{total_rows}:{total_tokens}:"
        f"{add_eos}:{truncate}:{cap}:{need_mask}".encode()
    ).hexdigest()
    ds = Dataset(
        InMemoryTable(table),
        info=DatasetInfo(features=Features(feat_dict)),
        fingerprint=fp,
    )
    return ds, num_rows
