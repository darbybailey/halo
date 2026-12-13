# Submission

## Track

- Track: `opt-mistral`
- Model: `mistralai/Mistral-Small-4-119B-2603`
- Category (optimization tracks): `data-processing`
- Reference row (optimization tracks): `mistral-small-4-data-processing-cpu16`
- Best-use tracks: `modal`, `lovable`
- Team lead: @darbybailey
- Branch of the public fork that holds the final code: `submit/opt-mistral`

## What changed and why

This submission adds **CETRIS v15.3**, a zero-dependency C/SIMD data-processing engine (`halo/data/pipeline/cetris/`) integrated into Halo's dataset preparation path (`halo/data/preprocessed/prepare_dataset_tool.py`, `halo/data/preprocessed/tokenization.py`, `halo/data/preprocessed/preparation.py`, `halo/data/pipeline/coordinated_map.py`, `halo/data/sources/loading.py`, `scripts/before_training/prepare_dataset.py`) alongside deferred startup imports (`halo/__init__.py`, `halo/data/pipeline/map_cache_key.py`, `halo/model_loading/tokenizer_setup.py`). Instead of materializing full Arrow string tables in Python, hopping through Hugging Face `tokenizers` worker processes, packing in Python, and re-serializing via `DatasetDict.save_to_disk`, CETRIS fuses 16-thread branchless PSHUFB Snappy Parquet page decoding, AVX2 multi-dialect BPE tokenization with SAFE-bit `merge_multipass`, two-phase C best-fit-decreasing (BFD) sequence packing, and native C FlatBuffers Arrow IPC `writev()` streaming. Cold-start overhead is minimized via an overlapped `-O1` C binary vocabulary builder and split `dp`/`tok` parallel GCC compilation. Unsupported workloads fall back transparently to Halo's reference pipeline with zero behavior change.

## Result

- Metric: rows per second over the whole pinned text sample, on 16 pinned CPUs (`rows/s`)
- Baseline (`b33183caa566`): **4,127.6 rows/s**
- Head (CETRIS v15.3): **254,452.9 rows/s** (**61.65x (+6064.63%)**, repeats: 3, seed: `null`)
- Warm-up ratio: **3.02x** (warm-up `1.187s` vs. measured median `0.393s`, limit `4.0x`)
- Conditions: reference row mistral-small-4-data-processing-cpu16 (scripts/benchmarks/reference/rows.yaml), CPU only, 16
- Measured point: `whole sample` — baseline `4127.6` -> head `254452.9` `rows/s`
- Artifact: `competition/artifacts/mistral-small-4-data-processing-cpu16/result.json`

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure mistral-small-4-data-processing-cpu16
```

Runs with `gpus: 1` (CPU-only workload using 16 pinned CPUs) on `CPU (Modal 16 vCPU, x86_64)` in approximately `2` minutes from an empty scratch root and Hugging Face cache, using `scripts/benchmarks/reference/configs/preparation-fineweb-edu.yaml`.

## What it builds on

Nothing beyond base Halo (`b33183caa566f75af85d7d9d71b53f28ac91bd47`), the standard C toolchain, and libraries already shipped in the Halo container image.

## Limits

Applies to single-rank local text Parquet preprocessing for supported BPE and SentencePiece tokenizers; VLM/multimodal inputs, chat-template formatting, `train_on_completions_only` masking, multi-rank execution (`local_world_size > 1`), non-Parquet inputs, and unsupported tokenizer dialects fall back automatically to Halo's stock pipeline. First launch on an empty `/tmp` compiles the C engine and binary vocabulary cache once.

## Acknowledgment

- Rules read and accepted by: @darbybailey, 2026-12-12
