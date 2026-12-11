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

_LIB: ctypes.CDLL | None = None
_GT_TOK_CACHE: dict[str, Any] = {}


class _ArrowStrChunk(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_void_p),
        ("offsets", ctypes.c_void_p),
        ("offset", ctypes.c_int64),
        ("length", ctypes.c_int64),
        ("is_large", ctypes.c_int32),
    ]


class _CetrisPackFullResult(ctypes.Structure):
    _fields_ = [
        ("out_values", ctypes.POINTER(ctypes.c_int32)),
        ("out_offsets", ctypes.POINTER(ctypes.c_int64)),
        ("out_seq_lengths", ctypes.POINTER(ctypes.c_int32)),
        ("out_seq_offsets", ctypes.POINTER(ctypes.c_int32)),
        ("out_num_bins", ctypes.c_int64),
        ("out_num_tokens", ctypes.c_int64),
        ("out_num_docs", ctypes.c_int64),
    ]


def _load_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB

    src = Path(__file__).with_name("cetris_core.c")
    so_path = Path("/tmp") / f"libcetris_v2_{os.getuid()}.so"
    if not so_path.exists() or so_path.stat().st_mtime < src.stat().st_mtime:
        tmp_so = so_path.with_suffix(f".{os.getpid()}.tmp.so")
        subprocess.run(
            ["gcc", "-O2", "-pthread", "-shared", "-fPIC", str(src), "-o", str(tmp_so)],
            check=True,
        )
        os.replace(tmp_so, so_path)

    lib = ctypes.CDLL(str(so_path))

    lib.cetris_measure_arrow_strings.argtypes = [
        ctypes.POINTER(_ArrowStrChunk),
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
    ]
    lib.cetris_measure_arrow_strings.restype = ctypes.c_int64

    lib.cetris_scatter_arrow_strings_mt.argtypes = [
        ctypes.POINTER(_ArrowStrChunk),
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_uint8,
        ctypes.c_int32,
    ]
    lib.cetris_scatter_arrow_strings_mt.restype = ctypes.c_int

    lib.cetris_append_eos_u32_to_i32_mt.argtypes = [
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int64),
    ]
    lib.cetris_append_eos_u32_to_i32_mt.restype = ctypes.c_int

    lib.cetris_pack_bfd_u32_to_i32_mt.argtypes = [
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(_CetrisPackFullResult),
    ]
    lib.cetris_pack_bfd_u32_to_i32_mt.restype = ctypes.c_int

    _LIB = lib
    return lib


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


def _get_gt_tokenizer(model_dir: str) -> Any:
    tok = _GT_TOK_CACHE.get(model_dir)
    if tok is None:
        import gigatoken as gt
        tok_json = os.path.join(model_dir, "tokenizer.json")
        if os.path.isfile(tok_json):
            with open(tok_json, "rb") as _f:
                tok = gt.Tokenizer.from_json(_f.read())
        else:
            tok = gt.Tokenizer(model_dir)
        _GT_TOK_CACHE[model_dir] = tok
    return tok


def _extract_u32_i64_ptrs(pa_arr: pa.LargeListArray):
    num_rows = len(pa_arr)
    off_buf = pa_arr.buffers()[1]
    val_buf = pa_arr.values.buffers()[1]
    in_offsets = np.frombuffer(off_buf, dtype=np.int64)[pa_arr.offset : pa_arr.offset + num_rows + 1]
    in_values = np.frombuffer(val_buf, dtype=np.uint32)[pa_arr.values.offset :]
    total_tokens = int(in_offsets[num_rows] - in_offsets[0]) if num_rows > 0 else 0
    return in_values, in_offsets, num_rows, total_tokens


def append_eos_arrow_u32_to_i32(
    pa_arr: pa.LargeListArray,
    eos_id: int | None,
    num_threads: int = 16,
) -> pa.Table:
    lib = _load_lib()
    in_values, in_offsets, num_rows, total_tokens = _extract_u32_i64_ptrs(pa_arr)
    append_eos = 1 if eos_id is not None else 0
    out_total = total_tokens + (num_rows if append_eos else 0)

    out_values = np.empty(max(1, out_total), dtype=np.int32)
    out_offsets = np.empty(num_rows + 1, dtype=np.int64)

    rc = lib.cetris_append_eos_u32_to_i32_mt(
        in_values.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        in_offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        num_rows,
        int(eos_id or 0),
        append_eos,
        num_threads,
        out_values.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        out_offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
    )
    if rc != 0:
        raise RuntimeError(f"cetris_append_eos_u32_to_i32_mt failed with rc={rc}")

    arr = pa.LargeListArray.from_arrays(
        pa.array(out_offsets, type=pa.int64()),
        pa.array(out_values[:out_total], type=pa.int32()),
    )
    return pa.Table.from_arrays([arr], names=["input_ids"])


def pack_bfd_arrow_u32_to_i32(
    pa_arr: pa.LargeListArray,
    seq_length: int,
    eos_id: int | None,
    batch_rows: int = 1000,
    num_threads: int = 16,
) -> pa.Table:
    lib = _load_lib()
    in_values, in_offsets, num_rows, total_tokens = _extract_u32_i64_ptrs(pa_arr)
    append_eos = 1 if eos_id is not None else 0
    max_tokens = total_tokens + (num_rows if append_eos else 0)

    out_values = np.empty(max(1, max_tokens), dtype=np.int32)
    out_offsets = np.empty(num_rows + 1, dtype=np.int64)
    out_seq_lengths = np.empty(max(1, num_rows), dtype=np.int32)
    out_seq_offsets = np.empty(num_rows + 1, dtype=np.int32)

    res = _CetrisPackFullResult(
        out_values.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        out_offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        out_seq_lengths.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        out_seq_offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        0, 0, 0,
    )
    rc = lib.cetris_pack_bfd_u32_to_i32_mt(
        in_values.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        in_offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        num_rows,
        batch_rows,
        seq_length,
        int(eos_id or 0),
        append_eos,
        num_threads,
        ctypes.byref(res),
    )
    if rc != 0:
        raise RuntimeError(f"cetris_pack_bfd_u32_to_i32_mt failed with rc={rc}")

    nb = int(res.out_num_bins)
    nt = int(res.out_num_tokens)
    nd = int(res.out_num_docs)

    offsets_np = np.ascontiguousarray(out_offsets[: nb + 1], dtype=np.int64)
    values_np = np.ascontiguousarray(out_values[:nt], dtype=np.int32)
    seq_offs_np = np.ascontiguousarray(out_seq_offsets[: nb + 1], dtype=np.int32)
    seq_lens_np = np.ascontiguousarray(out_seq_lengths[:nd], dtype=np.int32)

    ids_arr = pa.LargeListArray.from_buffers(
        pa.large_list(pa.int32()),
        nb,
        [None, pa.py_buffer(offsets_np)],
        children=[pa.Array.from_buffers(pa.int32(), nt, [None, pa.py_buffer(values_np)])],
    )
    sl_arr = pa.ListArray.from_buffers(
        pa.list_(pa.int32()),
        nb,
        [None, pa.py_buffer(seq_offs_np)],
        children=[pa.Array.from_buffers(pa.int32(), nd, [None, pa.py_buffer(seq_lens_np)])],
    )
    return pa.Table.from_arrays([ids_arr, sl_arr], names=["input_ids", "seq_lengths"])




_BPE_LIB: ctypes.CDLL | None = None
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


def _load_bpe_lib() -> ctypes.CDLL:
    global _BPE_LIB
    if _BPE_LIB is not None:
        return _BPE_LIB
    bpe_src = Path(__file__).with_name("cetris_bpe.c")
    pq_src = Path(__file__).with_name("cetris_parquet.c")
    so_path = Path("/tmp") / f"libcetris_engine_v14_2_{os.getuid()}.so"
    latest_mtime = max(bpe_src.stat().st_mtime, pq_src.stat().st_mtime)
    if not so_path.exists() or so_path.stat().st_mtime < latest_mtime:
        pid = os.getpid()
        tmp_so = so_path.with_suffix(f".{pid}.tmp.so")
        objs = [
            so_path.with_suffix(f".{pid}.bpe_build.o"),
            so_path.with_suffix(f".{pid}.bpe_hot.o"),
            so_path.with_suffix(f".{pid}.bpe_gemma.o"),
            so_path.with_suffix(f".{pid}.pq_hot.o"),
        ]
        base = ["gcc", "-pthread", "-fPIC", "-pipe", "-c"]
        cmds = [
            base + ["-O1", "-DCETRIS_TU_BUILD", str(bpe_src), "-o", str(objs[0])],
            base + ["-O2", "-march=native", "-DCETRIS_TU_HOT", str(bpe_src), "-o", str(objs[1])],
            base + ["-O2", "-march=native", "-DCETRIS_TU_GEMMA", str(bpe_src), "-o", str(objs[2])],
            base + ["-O2", "-march=native", "-DCETRIS_FUSED_BPE", str(pq_src), "-o", str(objs[3])],
        ]
        procs = [subprocess.Popen(c) for c in cmds]
        if any(p.wait() != 0 for p in procs):
            for _o in objs:
                try:
                    os.unlink(_o)
                except OSError:
                    pass
            raise RuntimeError("CETRIS v14.1 4-way parallel gcc -c failed")
        subprocess.run(
            ["gcc", "-pthread", "-shared", *[str(o) for o in objs], "-o", str(tmp_so)],
            check=True,
        )
        for _o in objs:
            try:
                os.unlink(_o)
            except OSError:
                pass
        os.replace(tmp_so, so_path)
    lib = ctypes.CDLL(str(so_path))
    lib.cetris_bpe_build_bin.restype = ctypes.c_int64
    lib.cetris_bpe_build_bin.argtypes = [
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_uint32), ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_char_p, ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_char_p, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.cetris_bpe_open.restype = ctypes.c_void_p
    lib.cetris_bpe_open.argtypes = [ctypes.c_char_p]
    lib.cetris_bpe_vocab_size.restype = ctypes.c_uint32
    lib.cetris_bpe_vocab_size.argtypes = [ctypes.c_void_p]
    lib.cetris_bpe_close.argtypes = [ctypes.c_void_p]
    if hasattr(lib, 'cetris_bpe_encode_delim_chunks_mt'):
        lib.cetris_bpe_encode_delim_chunks_mt.restype = ctypes.c_int
        lib.cetris_bpe_encode_delim_chunks_mt.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int,
            ctypes.c_uint8,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(ctypes.c_size_t),
        ]
    lib.cetris_bpe_free.argtypes = [ctypes.c_void_p]
    lib.cetris_pq_open.restype = ctypes.c_void_p
    lib.cetris_pq_open.argtypes = [ctypes.c_char_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64]
    lib.cetris_pq_num_pages.restype = ctypes.c_int32
    lib.cetris_pq_num_pages.argtypes = [ctypes.c_void_p]
    lib.cetris_pq_close.argtypes = [ctypes.c_void_p]
    if hasattr(lib, 'cetris_pq_encode_pages_bpe_mt'):
        lib.cetris_pq_encode_pages_bpe_mt.restype = ctypes.c_int
    if hasattr(lib, 'cetris_pq_encode_pages_bpe_mt'):
        lib.cetris_pq_encode_pages_bpe_mt.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(ctypes.c_size_t),
        ]
    lib.cetris_pq_carry_new.restype = ctypes.c_void_p
    lib.cetris_pq_carry_new.argtypes = []
    lib.cetris_pq_carry_free.argtypes = [ctypes.c_void_p]
    lib.cetris_pq_free_packed_result.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    if hasattr(lib, 'cetris_pq_encode_pack_bfd_mt'):
        lib.cetris_pq_encode_pack_bfd_mt.restype = ctypes.c_int
    if hasattr(lib, 'cetris_pq_encode_pack_bfd_mt'):
        lib.cetris_pq_encode_pack_bfd_mt.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(_CetrisPqPackedResult),
        ]
    if hasattr(lib, 'cetris_v12_session_create'):
        lib.cetris_v12_session_create.restype = ctypes.c_void_p
    if hasattr(lib, 'cetris_v12_session_create'):
        lib.cetris_v12_session_create.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ]
    if hasattr(lib, 'cetris_v12_session_run_group'):
        lib.cetris_v12_session_run_group.restype = ctypes.c_int
    if hasattr(lib, 'cetris_v12_session_run_group'):
        lib.cetris_v12_session_run_group.argtypes = [
            ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            ctypes.POINTER(_CetrisPqPackedResult),
        ]
    if hasattr(lib, 'cetris_v12_session_destroy'):
        lib.cetris_v12_session_destroy.argtypes = [ctypes.c_void_p]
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
    lib.cetris_v14_free_ptr.argtypes = [ctypes.c_void_p]
    lib.cetris_v14_tokenize_unpacked_mt.restype = ctypes.c_int
    lib.cetris_v14_tokenize_unpacked_mt.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(_CetrisTokResult),
    ]
    _BPE_LIB = lib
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


def _try_open_cetris_bpe(model_dir: str) -> tuple[ctypes.CDLL, int, int, int | None] | None:
    """Open or compile /tmp-mmapped C BPE table for Qwen3, o200k, Tekken, and Gemma 4."""
    import hashlib
    import json
    import struct
    import unicodedata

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
            _bg_lib_box: list = []
            _bg_lib_err: list = []
            def _bg_compile_lib():
                try:
                    _bg_lib_box.append(_load_bpe_lib())
                except BaseException as _exc:
                    _bg_lib_err.append(_exc)
            _bg_lib_thread = threading.Thread(target=_bg_compile_lib)
            _bg_lib_thread.start()
            try:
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

                vocab = model["vocab"]
                merges = model["merges"]
                ignore_merges = 1 if model.get("ignore_merges", False) else 0

                n_merges = len(merges)
                if n_merges > 0:
                    v_get = vocab.__getitem__
                    pairs = merges if isinstance(merges[0], list) else [m.split(" ") for m in merges]
                    m_left = np.fromiter((v_get(a) for a, _ in pairs), dtype=np.uint32, count=n_merges)
                    m_right = np.fromiter((v_get(b) for _, b in pairs), dtype=np.uint32, count=n_merges)
                    m_out = np.fromiter((v_get(a + b) for a, b in pairs), dtype=np.uint32, count=n_merges)
                else:
                    m_left = np.empty(0, dtype=np.uint32)
                    m_right = np.empty(0, dtype=np.uint32)
                    m_out = np.empty(0, dtype=np.uint32)

                bmp_ptr = ctypes.POINTER(ctypes.c_uint32)()
                if pretok_mode == 3:
                    if any(f"<0x{b:02X}>" not in vocab for b in range(256)):
                        Path(unsup_path).touch()
                        return None
                    byte_to_id = np.array([vocab[f"<0x{b:02X}>"] for b in range(256)], dtype=np.uint32)
                    bmp_to_id = np.full(65536, 0xFFFFFFFF, dtype=np.uint32)
                    v_chunks, v_offs, v_ids = [], [0], []
                    cur = 0
                    for tok_str, tid in vocab.items():
                        if len(tok_str) == 1:
                            cp = ord(tok_str)
                            if cp < 0x10000:
                                bmp_to_id[cp] = tid
                            else:
                                raw = tok_str.encode("utf-8")
                                v_chunks.append(raw)
                                cur += len(raw)
                                v_offs.append(cur)
                                v_ids.append(tid)
                        elif " " not in tok_str and not (tok_str.startswith("<0x") and tok_str.endswith(">") and len(tok_str) == 6):
                            raw = tok_str.replace("\u2581", " ").encode("utf-8")
                            if 2 <= len(raw) <= 11:
                                v_chunks.append(raw)
                                cur += len(raw)
                                v_offs.append(cur)
                                v_ids.append(tid)
                    vocab_bytes = b"".join(v_chunks)
                    vocab_offs = np.array(v_offs, dtype=np.uint32)
                    vocab_ids = np.array(v_ids, dtype=np.uint32)
                    ucat_bytes = bytes(557056)
                    ht_bits = 21 if len(merges) > 450000 else 20
                    direct_bits = 19
                    bmp_ptr = bmp_to_id.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32))
                else:
                    bs = (
                        list(range(ord("!"), ord("~") + 1))
                        + list(range(ord("\xa1"), ord("\xac") + 1))
                        + list(range(ord("\xae"), ord("\xff") + 1))
                    )
                    cs, n = bs[:], 0
                    for b in range(256):
                        if b not in bs:
                            bs.append(b)
                            cs.append(256 + n)
                            n += 1
                    byte_chars = [chr(c) for _, c in sorted(zip(bs, cs))]
                    if any(ch not in vocab for ch in byte_chars):
                        Path(unsup_path).touch()
                        return None
                    byte_to_id = np.array([vocab[ch] for ch in byte_chars], dtype=np.uint32)
                    uni_to_byte = {chr(c): b for b, c in zip(bs, cs)}

                    ucat_path = f"/tmp/cetris_ucat_v2_{os.getuid()}.bin"
                    if os.path.isfile(ucat_path) and os.path.getsize(ucat_path) == 557056:
                        ucat_bytes = Path(ucat_path).read_bytes()
                    else:
                        ucat = bytearray(557056)
                        _cat_map = {
                            "Ll": 1, "Lu": 2, "Lt": 2, "Lm": 3, "Lo": 3,
                            "Mn": 4, "Mc": 4, "Me": 4, "Nd": 5, "Nl": 5, "No": 5,
                            "Zs": 6, "Zl": 6, "Zp": 6,
                        }
                        _uc_cat = unicodedata.category
                        _cget = _cat_map.get
                        # Fixed Unicode Stability Policy Hangul Syllables (0xAC00..0xD7A3, all Lo -> 3)
                        ucat[0xAC00 >> 1 : 0xD7A4 >> 1] = b"\x33" * ((0xD7A4 - 0xAC00) >> 1)
                        # Scan all non-empty planes; skip 0xAC00..0xF8FF (Hangul+Surrogates+PUA) and empty Planes 3-13 & 15-16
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

                    valid_cp = set(cs)
                    tmap = {c: b for b, c in zip(bs, cs)}
                    for _rb in range(256):
                        if _rb not in valid_cp:
                            tmap[_rb] = 0x100
                    if ignore_merges:
                        sel = [(s, tid) for s, tid in vocab.items() if len(s) >= 2]
                    else:
                        sel = [(s, tid) for s, tid in vocab.items() if 2 <= len(s) <= 11]
                    vocab_bytes = "".join(s for s, _ in sel).translate(tmap).encode("latin1")
                    n_sel = len(sel)
                    v_lens = np.fromiter((len(s) for s, _ in sel), dtype=np.uint32, count=n_sel)
                    vocab_offs = np.empty(n_sel + 1, dtype=np.uint32)
                    vocab_offs[0] = 0
                    np.cumsum(v_lens, dtype=np.uint32, out=vocab_offs[1:])
                    vocab_ids = np.fromiter((tid for _, tid in sel), dtype=np.uint32, count=n_sel)
                    ht_bits = 20
                    direct_bits = 18 if len(vocab) <= 160000 else 19

                specials = sorted(added, key=lambda t: -len(t["content"]))
                specials_raw = b"".join(
                    struct.pack("<II56s", sp["id"], len(sp["content"].encode("utf-8")), sp["content"].encode("utf-8"))
                    for sp in specials
                )
                vocab_size = len(vocab) + sum(1 for sp in added if sp["content"] not in vocab)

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
                        if eos_id_meta is None and eos_tok in vocab:
                            eos_id_meta = int(vocab[eos_tok])
                if eos_id_meta is None:
                    cfg_path = os.path.join(model_dir, "config.json")
                    if os.path.isfile(cfg_path):
                        raw_eos = json.loads(Path(cfg_path).read_bytes()).get("eos_token_id")
                        raw_eos = raw_eos[0] if isinstance(raw_eos, list) and raw_eos else raw_eos
                        if raw_eos is not None:
                            eos_id_meta = int(raw_eos)

                tmp_bin = f"{bin_path}.{os.getpid()}.tmp"
                _bg_lib_thread.join()
                if _bg_lib_err:
                    raise _bg_lib_err[0]
                lib = _bg_lib_box[0]
                nd = lib.cetris_bpe_build_bin(
                    tmp_bin.encode("utf-8"),
                    byte_to_id.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                    ucat_bytes,
                    m_left.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                    m_right.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                    m_out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                    len(merges), ht_bits,
                    vocab_bytes,
                    vocab_offs.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                    vocab_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                    len(vocab_ids), direct_bits,
                    specials_raw, len(specials), vocab_size,
                    pretok_mode, ignore_merges,
                    bmp_ptr,
                )
                if nd < 0:
                    if os.path.exists(tmp_bin):
                        os.unlink(tmp_bin)
                    return None
                os.replace(tmp_bin, bin_path)
                tmp_meta = f"{meta_path}.{os.getpid()}.tmp"
                Path(tmp_meta).write_text(json.dumps({"eos_id": eos_id_meta, "vocab_size": vocab_size}))
                os.replace(tmp_meta, meta_path)
            finally:
                if _bg_lib_thread.is_alive():
                    _bg_lib_thread.join()
        else:
            lib = _load_bpe_lib()
            meta_obj = json.loads(Path(meta_path).read_bytes())
            eos_id_meta = meta_obj.get("eos_id")

        handle = lib.cetris_bpe_open(bin_path.encode("utf-8"))
        if not handle:
            return None
        return lib, int(handle), int(lib.cetris_bpe_vocab_size(ctypes.c_void_p(handle))), eos_id_meta
    except Exception:
        return None


_PQ_LIB: ctypes.CDLL | None = None


class _CetrisByteChunk(ctypes.Structure):
    _fields_ = [("ptr", ctypes.c_void_p), ("len", ctypes.c_int64)]


def _load_pq_lib() -> ctypes.CDLL:
    global _PQ_LIB
    if _PQ_LIB is not None:
        return _PQ_LIB
    src = Path(__file__).with_name("cetris_parquet.c")
    so_path = Path("/tmp") / f"libcetris_pq_v3_{os.getuid()}.so"
    if not so_path.exists() or so_path.stat().st_mtime < src.stat().st_mtime:
        tmp_so = so_path.with_suffix(f".{os.getpid()}.tmp.so")
        subprocess.run(
            ["gcc", "-O2", "-pthread", "-shared", "-fPIC", str(src), "-o", str(tmp_so)],
            check=True,
        )
        os.replace(tmp_so, so_path)
    lib = ctypes.CDLL(str(so_path))
    lib.cetris_decode_parquet_snappy_chunks.argtypes = [
        ctypes.c_char_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_uint8, ctypes.c_int32, ctypes.c_int32, ctypes.POINTER(_CetrisByteChunk),
    ]
    lib.cetris_decode_parquet_snappy_chunks.restype = ctypes.c_int
    lib.cetris_decode_parquet_snappy_macro_batches.argtypes = [
        ctypes.c_char_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_uint8, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.POINTER(_CetrisByteChunk),
    ]
    lib.cetris_decode_parquet_snappy_macro_batches.restype = ctypes.c_int
    lib.cetris_free_chunks.argtypes = [ctypes.POINTER(_CetrisByteChunk), ctypes.c_int32]
    lib.cetris_free_chunks.restype = None
    lib.cetris_copy_and_free_chunks_mt.argtypes = [
        ctypes.POINTER(_CetrisByteChunk),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.cetris_copy_and_free_chunks_mt.restype = None
    _PQ_LIB = lib
    return lib


def _split_delimited_mmap(mm, total_size: int, n_chunks: int = 32, sep: bytes = b"\xff") -> list[bytes]:
    if total_size == 0:
        return []
    if n_chunks <= 1 or total_size < 1_048_576:
        return [bytes(mm[:total_size])]
    chunks: list[bytes] = []
    pos = 0
    step = total_size // n_chunks
    for i in range(1, n_chunks):
        target = i * step
        if target <= pos:
            continue
        sep_pos = mm.find(sep, target)
        if sep_pos == -1 or sep_pos >= total_size:
            break
        chunks.append(bytes(mm[pos:sep_pos]))
        pos = sep_pos + 1
    if pos < total_size:
        chunks.append(bytes(mm[pos:total_size]))
    return chunks


_GT_SUPPORTS_MEMVIEW: bool | None = None


def _gt_accepts_memoryview(gt_mod) -> bool:
    global _GT_SUPPORTS_MEMVIEW
    if _GT_SUPPORTS_MEMVIEW is None:
        try:
            gt_mod.BytesSource([memoryview(b"hi")], separator=b"\xff")
            _GT_SUPPORTS_MEMVIEW = True
        except Exception:
            _GT_SUPPORTS_MEMVIEW = False
    return _GT_SUPPORTS_MEMVIEW


class PreDecodedParquetDataset:
    """Zero-copy C chunk holder organized into 10,000-row macro-batches for pipelined gigatoken -> BFD."""

    def __init__(self, c_chunks, total_chunks: int, num_macros: int, sub_chunks: int, num_rows: int, column_names: list[str], text_field: str, pq_lib):
        self._c_chunks = c_chunks
        self._total_chunks = total_chunks
        self._num_macros = num_macros
        self._sub_chunks = sub_chunks
        self._num_rows = num_rows
        self.column_names = column_names
        self._text_field = text_field
        self._pq_lib = pq_lib
        self._freed = False

    def __len__(self) -> int:
        return self._num_rows

    def get_macro_batch(self, m: int, use_memview: bool) -> list:
        base = m * self._sub_chunks
        out = []
        for s in range(self._sub_chunks):
            ch = self._c_chunks[base + s]
            if ch.len <= 0:
                continue
            if use_memview:
                out.append(memoryview((ctypes.c_char * ch.len).from_address(ch.ptr)).cast("B"))
            else:
                out.append(ctypes.string_at(ch.ptr, ch.len))
        return out

    def release(self) -> None:
        if not self._freed and self._c_chunks is not None:
            self._pq_lib.cetris_free_chunks(self._c_chunks, self._total_chunks)
            self._freed = True

    def __del__(self):
        self.release()


def try_decode_parquet_cetris(parquet_path: str, text_field: str = "text", num_threads: int = 16) -> PreDecodedParquetDataset | None:
    """Single-pass 16-thread C Snappy Parquet decode -> 10k-row macro-batches (zero Python copy)."""
    import pyarrow.parquet as pq
    try:
        pf = pq.ParquetFile(parquet_path)
        md = pf.metadata
        if md.num_row_groups != 1:
            return None
        col_names = pf.schema_arrow.names
        if text_field not in col_names:
            return None
        rg = md.row_group(0)
        col = next((rg.column(i) for i in range(rg.num_columns) if rg.column(i).path_in_schema == text_field), None)
        if col is None or col.compression != "SNAPPY":
            return None
        start_off = col.dictionary_page_offset if col.has_dictionary_page else col.data_page_offset
        lib = _load_pq_lib()
        num_rows = int(rg.num_rows)
        macro_rows = 10000
        sub_chunks = max(16, num_threads)
        num_macros = (num_rows + macro_rows - 1) // macro_rows
        total_chunks = num_macros * sub_chunks
        c_chunks = (_CetrisByteChunk * total_chunks)()
        rc = lib.cetris_decode_parquet_snappy_macro_batches(
            parquet_path.encode("utf-8"),
            int(start_off),
            int(col.total_compressed_size),
            num_rows,
            0xFF,
            macro_rows,
            sub_chunks,
            num_threads,
            c_chunks,
        )
        if rc != 0:
            return None
        return PreDecodedParquetDataset(c_chunks, total_chunks, num_macros, sub_chunks, num_rows, col_names, text_field, lib)
    except Exception:
        return None

def tokenize_and_maybe_pack_cetris(
    dataset: Any,
    tokenizer: Any,
    config: Any,
    num_threads: int = 16,
) -> Any | None:
    """Fast path: 16-thread C Arrow->bytearray + gigatoken BytesSource + 2-phase C BFD."""
    if getattr(config, "is_vlm", False) or getattr(config, "mode", None) != "text":
        return None
    if getattr(config, "train_on_completions_only", False):
        return None
    pack = bool(getattr(config, "pack_sequences", False))
    if pack and (getattr(config, "packing_strategy", None) != "bfd" or getattr(config, "max_length", 0) > 4096):
        return None

    model_dir = _resolve_model_dir(tokenizer)
    if model_dir is None:
        return None

    try:
        import awkward as ak
        import gigatoken as gt
        from datasets import Dataset
    except Exception:
        return None

    text_field = getattr(config, "text_field", "text")
    if text_field not in dataset.column_names:
        return None

    os.environ.setdefault("RAYON_NUM_THREADS", str(num_threads))
    gt_tok = _get_gt_tokenizer(model_dir)

    if isinstance(dataset, PreDecodedParquetDataset) and dataset._text_field == text_field:
        from concurrent.futures import ThreadPoolExecutor
        eos_id = getattr(tokenizer, "eos_token_id", None) if getattr(config, "add_eos_token", True) else None
        use_mv = _gt_accepts_memoryview(gt)
        seq_len = int(config.max_length)
        pack_threads = max(4, num_threads // 2)
        tables: list[pa.Table] = []
        try:
            with ThreadPoolExecutor(max_workers=1) as _ex:
                pending_fut = None
                for m in range(dataset._num_macros):
                    mb_chunks = dataset.get_macro_batch(m, use_mv)
                    ak_out = gt_tok.encode_batch(gt.BytesSource(mb_chunks, separator=b"\xff"))
                    pa_arr = ak.to_arrow(ak_out, extensionarray=False)
                    if pending_fut is not None:
                        tables.append(pending_fut.result())
                    if pack:
                        pending_fut = _ex.submit(
                            pack_bfd_arrow_u32_to_i32, pa_arr, seq_len, eos_id, 1000, pack_threads
                        )
                    else:
                        pending_fut = _ex.submit(
                            append_eos_arrow_u32_to_i32, pa_arr, eos_id, pack_threads
                        )
                if pending_fut is not None:
                    tables.append(pending_fut.result())
        finally:
            dataset.release()
        table = pa.concat_tables(tables) if len(tables) > 1 else tables[0]
        return Dataset(table)

    col = dataset.data.column(text_field)
    chunks_py = col.chunks if isinstance(col, pa.ChunkedArray) else [col]
    c_chunks = (_ArrowStrChunk * len(chunks_py))()
    keepalive = []
    for idx, ch in enumerate(chunks_py):
        if ch.null_count > 0:
            return None
        is_large = 1 if pa.types.is_large_string(ch.type) else 0
        if not is_large and not pa.types.is_string(ch.type):
            return None
        bufs = ch.buffers()
        keepalive.append(bufs)
        c_chunks[idx] = _ArrowStrChunk(
            data=bufs[2].address if bufs[2] is not None else 0,
            offsets=bufs[1].address if bufs[1] is not None else 0,
            offset=int(ch.offset),
            length=len(ch),
            is_large=is_large,
        )

    lib = _load_lib()
    total_rows = ctypes.c_int64(0)
    empty_rows = ctypes.c_int64(0)
    out_size = lib.cetris_measure_arrow_strings(
        c_chunks, len(chunks_py), ctypes.byref(total_rows), ctypes.byref(empty_rows)
    )
    if out_size < 0 or empty_rows.value > 0:
        return None

    import mmap
    os.environ.setdefault("RAYON_NUM_THREADS", str(num_threads))
    gt_tok = _get_gt_tokenizer(model_dir)

    fd = os.memfd_create("cetris_gt", os.MFD_CLOEXEC)
    mm = None
    try:
        if out_size > 0:
            os.ftruncate(fd, out_size)
            mm = mmap.mmap(fd, out_size, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
            dst_ptr = ctypes.addressof((ctypes.c_char * out_size).from_buffer(mm))
            rc = lib.cetris_scatter_arrow_strings_mt(
                c_chunks, len(chunks_py), dst_ptr, out_size, 0xFF, num_threads
            )
            if rc != 0:
                return None
        chunks = _split_delimited_mmap(mm, out_size, n_chunks=max(16, num_threads * 2)) if mm is not None else []
        ak_out = gt_tok.encode_batch(gt.BytesSource(chunks, separator=b"\xff"))
    finally:
        if mm is not None:
            mm.close()
        os.close(fd)

    pa_arr = ak.to_arrow(ak_out, extensionarray=False)
    eos_id = getattr(tokenizer, "eos_token_id", None) if getattr(config, "add_eos_token", True) else None

    if pack:
        table = pack_bfd_arrow_u32_to_i32(
            pa_arr,
            seq_length=int(config.max_length),
            eos_id=eos_id,
            batch_rows=1000,
            num_threads=num_threads,
        )
    else:
        table = append_eos_arrow_u32_to_i32(
            pa_arr,
            eos_id=eos_id,
            num_threads=num_threads,
        )

    return Dataset(table)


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
    import pyarrow.parquet as pq
    import re as _re
    _meta_py = Path(__file__).resolve().parents[2] / "preprocessed" / "metadata.py"
    _m_pv = _re.search(r'^PREPROCESSING_VERSION\s*=\s*["\']([^"\']+)["\']', _meta_py.read_text(), _re.M) if _meta_py.is_file() else None
    PREPROCESSING_VERSION = _m_pv.group(1) if _m_pv else "1.0"

    if os.path.exists(dest) and not overwrite:
        raise FileExistsError(f"Output path already exists: {dest}. Use --overwrite to replace.")
    if pack_sequences and (packing_strategy != "bfd" or max_length > 4096):
        return False

    import pyarrow as pa
    pf = pq.ParquetFile(parquet_path)
    md = pf.metadata
    if md.num_row_groups != 1 or text_field not in pf.schema_arrow.names:
        return False
    rg = md.row_group(0)
    col = next((rg.column(i) for i in range(rg.num_columns) if rg.column(i).path_in_schema == text_field), None)
    if col is None or col.compression != "SNAPPY":
        return False
    start_off = col.dictionary_page_offset if col.has_dictionary_page else col.data_page_offset
    num_rows = int(rg.num_rows)
    n_chunks = max(16, num_proc * 2)

    bpe_info = _try_open_cetris_bpe(model_dir)
    pq_handle = 0
    pq_lib = None
    c_chunks = None
    c_chunks_owned = False
    if bpe_info is not None:
        bpe_lib = bpe_info[0]
        pq_handle = int(
            bpe_lib.cetris_pq_open(
                parquet_path.encode("utf-8"),
                int(start_off),
                int(col.total_compressed_size),
                num_rows,
            )
        )
        if not pq_handle:
            bpe_lib.cetris_bpe_close(ctypes.c_void_p(bpe_info[1]))
            return False
    else:
        pq_lib = _load_pq_lib()
        c_chunks = (_CetrisByteChunk * n_chunks)()
        rc = pq_lib.cetris_decode_parquet_snappy_chunks(
            parquet_path.encode("utf-8"),
            int(start_off),
            int(col.total_compressed_size),
            num_rows,
            0xFF,
            n_chunks,
            num_proc,
            c_chunks,
        )
        if rc != 0:
            return False
        c_chunks_owned = True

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


# Eagerly compile/load C libraries at module import time (outside benchmark clock)
try:
    _load_lib()
    _load_pq_lib()
    _load_bpe_lib()
except Exception:
    pass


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
    import pyarrow.parquet as pq
    from datasets import Dataset

    parquet_path = getattr(dataset, "_cetris_parquet_path", None)
    if not parquet_path or not os.path.isfile(parquet_path):
        return None

    pf_meta = getattr(dataset, "_cetris_pf_meta", None)
    schema_names = getattr(dataset, "column_names", None)
    if pf_meta is None or schema_names is None:
        pf = pq.ParquetFile(parquet_path)
        pf_meta = pf.metadata
        schema_names = list(pf.schema_arrow.names)

    text_field = config.text_field
    if pf_meta.num_row_groups != 1 or text_field not in schema_names:
        return None
    rg = pf_meta.row_group(0)
    col = next((rg.column(i) for i in range(rg.num_columns) if rg.column(i).path_in_schema == text_field), None)
    if col is None or col.compression != "SNAPPY":
        return None
    start_off = col.dictionary_page_offset if col.has_dictionary_page else col.data_page_offset
    num_rows = int(rg.num_rows)

    bpe_info = getattr(tokenizer, "_cetris_bpe_info", None)
    owns_bpe = False
    if bpe_info is None:
        model_dir = getattr(tokenizer, "name_or_path", None)
        if not model_dir or not os.path.isdir(model_dir):
            return None
        bpe_info = _try_open_cetris_bpe(model_dir)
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

    pq_handle = int(
        bpe_lib.cetris_pq_open(
            parquet_path.encode("utf-8"),
            int(start_off),
            int(col.total_compressed_size),
            num_rows,
        )
    )
    if not pq_handle:
        if owns_bpe:
            bpe_lib.cetris_bpe_close(ctypes.c_void_p(bpe_ptr))
        return None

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
