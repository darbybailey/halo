import os
import subprocess
from pathlib import Path
import modal

app = modal.App("halo-cpu-bench")

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env({
        "HF_HOME": "/mnt/halo/hf",
        "HALO_DATA_ROOT": "/mnt/halo",
        "HALO_SCRATCH": "/mnt/halo/ref_scratch",
    })
    .add_local_dir(".", remote_path="/workspace", ignore=[".venv", "__pycache__", "*.pyc", "*.log", "*.bak-*"])
)

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)

@app.function(
    image=image,
    cpu=16.0,
    memory=32768,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=3600,
)
def run_bench(
    row: str = "qwen3-4b-tokenization-cpu16",
    base: str = "b33183caa566f75af85d7d9d71b53f28ac91bd47",
    official: bool = False,
):
    for d in ("hf", "ref_scratch"):
        (Path("/mnt/halo") / d).mkdir(parents=True, exist_ok=True)
    os.chdir("/workspace")
    if official:
        cmd = [
            "python", "scripts/benchmarks/reference/compare.py", "run", row,
            "--base", base,
            "--root", "/mnt/halo/ref_scratch",
        ]
    else:
        cmd = [
            "python", "competition/relaxed_repeats.py", "preview", "run", row,
            "--base", base,
            "--root", "/mnt/halo/ref_scratch",
        ]
    res = subprocess.run(cmd)
    if official and res.returncode == 0:
        subprocess.run([
            "python", "scripts/benchmarks/reference/compare.py", "report", f"/mnt/halo/ref_scratch/results/{row}",
        ])
    volume.commit()
    return res.returncode

@app.local_entrypoint()
def main(row: str = "qwen3-4b-tokenization-cpu16", official: bool = False):
    rc = run_bench.remote(row=row, official=official)
    print(f"Exit code: {rc}")

@app.function(
    image=image,
    cpu=16.0,
    memory=32768,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=900,
)
def profile_stages():
    import time, tempfile, shutil
    os.chdir("/workspace")
    os.environ["HALO_NUM_PROC"] = "16"

    from transformers import AutoTokenizer
    from halo.data.sources.loading import load_dataset_from_source
    from halo.data.preprocessed.tokenization import tokenize_dataset
    from halo.data.pipeline.coordinated_map import coordinated_pack
    from halo.data.preprocessed.metadata import PreprocessingConfig
    from datasets import DatasetDict

    pq_files = list(Path("/mnt/halo").rglob("*.parquet"))
    assert pq_files, "No parquet sample found under /mnt/halo"
    sample_path = str(pq_files[0])
    print(f"Profiling on: {sample_path}")

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B")
    cfg = PreprocessingConfig(
        "Qwen/Qwen3-4B",
        mode="text",
        text_field="text",
        max_length=4096,
        pack_sequences=True,
        append_eos=True,
        num_proc=16,
    )

    tmp_scratch = tempfile.mkdtemp(prefix="halo_prof_scratch_")
    tmp_out = tempfile.mkdtemp(prefix="halo_prof_out_")
    try:
        t0 = time.perf_counter()
        raw = load_dataset_from_source(sample_path); raw = raw["train"] if isinstance(raw, DatasetDict) else raw
        t1 = time.perf_counter()
        tokenized = tokenize_dataset(raw, tok, cfg, "train")
        t2 = time.perf_counter()
        packed = coordinated_pack(tokenized, seq_length=4096, strategy="bfd", split="train", num_proc=16)
        t3 = time.perf_counter()
        DatasetDict({"train": packed}).save_to_disk(tmp_out)
        t4 = time.perf_counter()

        total = t4 - t0
        print(f"1. load_raw_dataset : {t1 - t0:6.2f}s ({(t1 - t0)/total*100:4.1f}%)  rows={len(raw)}")
        print(f"2. tokenize_dataset : {t2 - t1:6.2f}s ({(t2 - t1)/total*100:4.1f}%)  rows={len(tokenized)}")
        print(f"3. coordinated_pack : {t3 - t2:6.2f}s ({(t3 - t2)/total*100:4.1f}%)  rows={len(packed)}")
        print(f"4. save_to_disk     : {t4 - t3:6.2f}s ({(t4 - t3)/total*100:4.1f}%)")
        print(f"TOTAL               : {total:6.2f}s")
    finally:
        shutil.rmtree(tmp_scratch, ignore_errors=True)
        shutil.rmtree(tmp_out, ignore_errors=True)
