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

    return False
