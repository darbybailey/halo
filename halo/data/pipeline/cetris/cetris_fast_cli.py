"""Zero-bloat CLI fast path for prepare_dataset.py (skips torch/transformers/datasets/fla imports)."""

from __future__ import annotations

import ctypes
import datetime
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

_KNOWN_PACKABLE_MODEL_TYPES = frozenset({
    "qwen3", "qwen2", "llama", "llama4", "gpt_oss", "mistral", "mistral3", "gemma3", "gemma4", "gemma4_text", "inkling2", "nemotron_h", "muse_glimmer", "muse_spark",
})


def _parse_bool(val: str) -> bool:
    low = val.lower()
    if low in ("1", "true", "yes", "y", "on"):
        return True
    if low in ("0", "false", "no", "n", "off"):
        return False
    raise ValueError(f"Invalid bool: {val}")


def _parse_argv_fast(argv: list[str]) -> dict[str, Any] | None:
    vals: dict[str, Any] = {}
    i = 0
    if argv and not argv[0].startswith("-") and argv[0].endswith((".yaml", ".yml")):
        try:
            import yaml
            with open(argv[0]) as f:
                loaded = yaml.safe_load(f) or {}
            if isinstance(loaded, dict):
                vals.update(loaded)
        except Exception:
            return None
        i = 1

    while i < len(argv):
        tok = argv[i]
        if not tok.startswith("--"):
            return None
        key = tok[2:]
        if "=" in key:
            k, v = key.split("=", 1)
            k = k.replace("-", "_")
            vals[k] = v
            i += 1
        else:
            k = key.replace("-", "_")
            if k.startswith("no_"):
                vals[k[3:]] = False
                i += 1
            elif i + 1 < len(argv) and not argv[i + 1].startswith("--"):
                vals[k] = argv[i + 1]
                i += 2
            else:
                vals[k] = True
                i += 1
    return vals


def _as_bool(v: Any, default: bool) -> bool:
    if v is None:
        return default
    if isinstance(v, bool):
        return v
    return _parse_bool(str(v))


def _as_int(v: Any, default: int) -> int:
    return default if v is None else int(v)


def _resolve_local_model_dir(model_name_or_path: str) -> str | None:
    p = Path(model_name_or_path)
    if (p / "config.json").exists() and (p / "tokenizer.json").exists():
        return str(p)
    hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    repo_dir = hf_home / "hub" / f"models--{model_name_or_path.replace('/', '--')}" / "snapshots"
    if repo_dir.exists():
        for snap in sorted(repo_dir.iterdir(), reverse=True):
            if (snap / "config.json").exists() and (snap / "tokenizer.json").exists():
                return str(snap)
    return None


def _read_preprocessing_version() -> str:
    meta_py = Path(__file__).resolve().parents[2] / "preprocessed" / "metadata.py"
    try:
        m = re.search(r'^PREPROCESSING_VERSION\s*=\s*["\']([^"\']+)["\']', meta_py.read_text(), re.M)
        if m:
            return m.group(1)
    except Exception:
        pass
    return "1.0"


def _resolve_num_proc(val: Any) -> int:
    if val is not None:
        return max(1, int(val))
    env = os.environ.get("HALO_DATASET_NUM_PROC")
    if env:
        return max(1, int(env))
    try:
        cpus = len(os.sched_getaffinity(0))
    except AttributeError:
        cpus = os.cpu_count() or 1
    return max(1, cpus - 2)


def try_run_fast_cli(argv: list[str]) -> bool:
    """Return True if handled via zero-import Cetris fast path, else False to fall back."""
    vals = _parse_argv_fast(argv)
    if not vals:
        return False

    mode = str(vals.get("mode", "chat"))
    if mode != "text":
        return False
    if _as_bool(vals.get("is_vlm"), False) or _as_bool(vals.get("dry_run"), False):
        return False
    if _as_bool(vals.get("train_on_completions_only"), False):
        return False
    if _as_bool(vals.get("trust_remote_code"), False):
        return False
    if vals.get("test_size") not in (None, "", "None", "null"):
        return False
    if _as_int(vals.get("num_shards"), 1) != 1:
        return False
    for override_key in ("eos_token", "pad_token", "bos_token", "chat_template"):
        if vals.get(override_key) not in (None, "", "None", "null"):
            return False

    inp = vals.get("input")
    out = vals.get("output")
    model = vals.get("model_name_or_path")
    if not inp or not out or not model:
        return False
    inp_s, out_s, model_s = str(inp), str(out), str(model)
    if inp_s.startswith(("s3://", "hf://")) or out_s.startswith(("s3://", "hf://")):
        return False
    if inp_s.startswith("file://"):
        inp_s = inp_s[7:]
    if out_s.startswith("file://"):
        out_s = out_s[7:]
    if not (inp_s.endswith(".parquet") and os.path.isfile(inp_s)):
        return False

    dest = os.path.abspath(out_s)
    overwrite = _as_bool(vals.get("overwrite"), False)
    if os.path.exists(dest) and not overwrite:
        return False

    pack = _as_bool(vals.get("pack_sequences"), False)
    packing_strategy = str(vals.get("packing_strategy", "bfd"))
    max_length = _as_int(vals.get("max_length"), 2048)
    text_field = str(vals.get("text_field", "text"))
    append_eos = _as_bool(vals.get("append_eos"), True)
    num_proc = _resolve_num_proc(vals.get("num_proc"))

    if pack and (packing_strategy != "bfd" or max_length > 4096):
        return False

    model_dir = _resolve_local_model_dir(model_s)
    if not model_dir:
        return False

    try:
        cfg_json = json.loads(Path(model_dir, "config.json").read_text())
    except Exception:
        return False
    if pack and cfg_json.get("model_type") not in _KNOWN_PACKABLE_MODEL_TYPES:
        return False

    # Import cetris_py directly BEFORE awkward/gigatoken so the fused C engine skips dead startup imports
    cetris_dir = Path(__file__).resolve().parent
    if str(cetris_dir) not in sys.path:
        sys.path.insert(0, str(cetris_dir))
    import cetris_py  # type: ignore

    if cetris_py.run_cetris_direct_text_bake(
        inp_s,
        dest,
        model_s,
        model_dir,
        text_field=text_field,
        max_length=max_length,
        pack_sequences=pack,
        packing_strategy=packing_strategy,
        append_eos=append_eos,
        num_proc=num_proc,
        overwrite=overwrite,
    ):
        return True

    # Fallback path only: set Rayon threads BEFORE importing gigatoken
    os.environ.setdefault("RAYON_NUM_THREADS", str(num_proc))

    try:
        import awkward as ak
        import gigatoken as gt
        import numpy as np
        import pyarrow as pa
    except Exception:
        return False

    # Overlapped startup: 16-thread Snappy Parquet decode || gt.Tokenizer init
    with ThreadPoolExecutor(max_workers=1) as ex:
        pq_fut = ex.submit(cetris_py.try_decode_parquet_cetris, inp_s, text_field, num_proc)
        gt_tok = gt.Tokenizer(model_dir)
        pre = pq_fut.result()

    if pre is None:
        return False

    eos_id = None
    if append_eos:
        raw_eos = cfg_json.get("eos_token_id")
        eos_id = raw_eos[0] if isinstance(raw_eos, list) and raw_eos else raw_eos
        if eos_id is None:
            tc_path = Path(model_dir, "tokenizer_config.json")
            if tc_path.exists():
                tc = json.loads(tc_path.read_text())
                eos_tok = tc.get("eos_token")
                if isinstance(eos_tok, dict):
                    eos_tok = eos_tok.get("content")
                if isinstance(eos_tok, str):
                    eos_id = gt_tok.vocab().get(eos_tok)
        if eos_id is not None:
            eos_id = int(eos_id)

    # Macro-batch wavefront: gigatoken (main) || pack_bfd / append_eos (background)
    use_mv = cetris_py._gt_accepts_memoryview(gt)
    pack_threads = max(4, num_proc // 2)
    tables: list[pa.Table] = []
    try:
        with ThreadPoolExecutor(max_workers=1) as ex:
            pending_fut = None
            for m in range(pre._num_macros):
                mb_chunks = pre.get_macro_batch(m, use_mv)
                ak_out = gt_tok.encode_batch(gt.BytesSource(mb_chunks, separator=b"\xff"))
                pa_arr = ak.to_arrow(ak_out, extensionarray=False)
                if pending_fut is not None:
                    tables.append(pending_fut.result())
                if pack:
                    pending_fut = ex.submit(
                        cetris_py.pack_bfd_arrow_u32_to_i32, pa_arr, max_length, eos_id, 1000, pack_threads
                    )
                else:
                    pending_fut = ex.submit(
                        cetris_py.append_eos_arrow_u32_to_i32, pa_arr, eos_id, pack_threads
                    )
            if pending_fut is not None:
                tables.append(pending_fut.result())
    finally:
        pre.release()

    table = pa.concat_tables(tables) if len(tables) > 1 else tables[0]
    num_out_rows = table.num_rows

    # Stage & write directly via Arrow IPC stream + datasets metadata + Halo metadata.json
    parent = os.path.dirname(dest) or "."
    os.makedirs(parent, exist_ok=True)
    staged = f"{dest}.cetris_staging_{os.getpid()}"
    if os.path.exists(staged):
        shutil.rmtree(staged, ignore_errors=True)
    try:
        train_dir = os.path.join(staged, "train")
        os.makedirs(train_dir, exist_ok=True)
        arrow_path = os.path.join(train_dir, "data-00000-of-00001.arrow")
        with pa.OSFile(arrow_path, "wb") as sink:
            with pa.ipc.new_stream(sink, table.schema) as writer:
                writer.write_table(table)

        with open(os.path.join(staged, "dataset_dict.json"), "w") as f:
            json.dump({"splits": ["train"]}, f)

        features: dict[str, Any] = {
            "input_ids": {"feature": {"dtype": "int32", "_type": "Value"}, "_type": "LargeList"},
        }
        if pack:
            features["seq_lengths"] = {"feature": {"dtype": "int32", "_type": "Value"}, "_type": "Sequence"}

        ds_info = {
            "builder_name": None,
            "citation": "",
            "config_name": None,
            "dataset_name": None,
            "dataset_size": os.path.getsize(arrow_path),
            "description": "",
            "download_checksums": None,
            "download_size": None,
            "features": features,
            "homepage": "",
            "license": "",
            "size_in_bytes": None,
            "splits": {"train": {"name": "train", "num_bytes": os.path.getsize(arrow_path), "num_examples": num_out_rows}},
            "version": None,
        }
        with open(os.path.join(train_dir, "dataset_info.json"), "w") as f:
            json.dump(ds_info, f)

        state = {
            "_data_files": [{"filename": "data-00000-of-00001.arrow"}],
            "_fingerprint": "cetris_fast_v2",
            "_format_columns": None,
            "_format_kwargs": {},
            "_format_type": None,
            "_output_all_columns": False,
            "_split": "train",
        }
        with open(os.path.join(train_dir, "state.json"), "w") as f:
            json.dump(state, f)

        meta = {
            "version": _read_preprocessing_version(),
            "preprocessed": True,
            "model_name": model_s,
            "tokenizer_vocab_size": int(gt_tok.vocab_size),
            "rendered_chat_template": None,
            "eos_token_ids": None,
            "final_turn_closer_ids": None,
            "max_length": max_length,
            "packed": pack,
            "packing_strategy": packing_strategy if pack else None,
            "train_on_completions_only": False,
            "is_vlm": False,
            "has_pixel_values": False,
            "num_shards": 1,
            "total_train_examples": num_out_rows,
            "total_test_examples": 0,
            "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "config": {
                "model_name_or_path": model_s,
                "max_length": max_length,
                "mode": "text",
                "text_field": text_field,
                "append_eos": append_eos,
                "pack_sequences": pack,
                "packing_strategy": packing_strategy,
                "train_on_completions_only": False,
                "num_shards": 1,
                "num_proc": num_proc,
                "tokenizer_backend": "gigatoken",
                "is_vlm": False,
            },
        }
        with open(os.path.join(staged, "metadata.json"), "w") as f:
            json.dump(meta, f, indent=2)

        # Atomic publish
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

    return True
