"""Modular Thermodynamic Autotuner for cetris_bpe.c (SA -> Coordinate Polish -> 2-Pass PGO)."""
import ctypes, hashlib, json, math, os, random, shutil, statistics, struct, subprocess, time, unicodedata
from pathlib import Path
import modal

app = modal.App("halo-cetris-autotune")
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env({"HF_HOME": "/mnt/halo/hf"})
    .add_local_file("halo/data/pipeline/cetris/cetris_bpe.c", "/root/cetris_bpe.c")
)
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)

SPACE = {
    "hash_mode": [0, 1, 2],           # 0=mulmix4, 1=hw_crc32c, 2=branchless_2load
    "pcache_bits": [0, 10, 11, 12, 13, 14],  # 0=off, 32KB..512KB/thread
    "direct_bits": [18, 19, 20],      # 4MB, 8MB, 16MB L3-shared Direct11 table
    "ht_bits": [18, 19, 20],          # merge hash table size
    "fast_eq": [0, 1],                # memcmp vs branchless word compare
    "pcache_store_direct": [0, 1],    # cache Direct11 hits in private L1/L2?
    "prefetch_direct": [0, 1],        # software prefetch on Direct11 bucket
    "unroll": [0, 1],                 # -O3 vs -O3 -funroll-loops
}

def _bind(lib):
    lib.cetris_bpe_build_bin.restype = ctypes.c_int64
    lib.cetris_bpe_build_bin.argtypes = [
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_uint32), ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_char_p, ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_char_p, ctypes.c_uint32, ctypes.c_uint32,
    ]
    lib.cetris_bpe_open.restype = ctypes.c_void_p
    lib.cetris_bpe_open.argtypes = [ctypes.c_char_p]
    lib.cetris_bpe_close.argtypes = [ctypes.c_void_p]
    lib.cetris_bpe_encode_batch_mt.argtypes = [
        ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_int64),
        ctypes.c_size_t, ctypes.c_int,
        ctypes.POINTER(ctypes.POINTER(ctypes.c_uint32)),
        ctypes.POINTER(ctypes.POINTER(ctypes.c_int64)),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.cetris_bpe_checksum.argtypes = [
        ctypes.POINTER(ctypes.c_uint32), ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_int64), ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.cetris_bpe_free.argtypes = [ctypes.c_void_p]

def _cfg_key(cfg: dict) -> str:
    return "_".join(f"{k[0]}{cfg[k]}" for k in sorted(SPACE.keys()))

def _compile_so(cfg: dict, pgo_stage: str = "", pgo_dir: str = "") -> str:
    tag = _cfg_key(cfg) + (f"_{pgo_stage}" if pgo_stage else "")
    so_path = f"/tmp/cetris_tune_{tag}.so"
    if not pgo_stage and os.path.exists(so_path):
        return so_path
    cmd = [
        "gcc", "-O3", "-march=native", "-shared", "-fPIC", "-pthread",
        f"-DHASH_MODE={cfg['hash_mode']}",
        f"-DPCACHE_BITS={cfg['pcache_bits']}",
        f"-DFAST_EQ={cfg['fast_eq']}",
        f"-DPCACHE_STORE_DIRECT={cfg['pcache_store_direct']}",
        f"-DPREFETCH_DIRECT={cfg['prefetch_direct']}",
        "-DENABLE_STATS=0",
    ]
    if cfg["unroll"]:
        cmd.append("-funroll-loops")
    if pgo_stage == "gen":
        cmd.extend([f"-fprofile-generate={pgo_dir}", "-fprofile-update=atomic"])
    elif pgo_stage == "use":
        cmd.extend([f"-fprofile-use={pgo_dir}", "-fprofile-correction", "-Wno-missing-profile", "-flto"])
    cmd.extend(["/root/cetris_bpe.c", "-o", so_path])
    subprocess.check_call(cmd)
    return so_path

@app.function(image=image, cpu=16.0, memory=32768, volumes={"/mnt/halo": volume}, timeout=300)
def autotune(sa_steps: int = 20, repeats: int = 3):
    import numpy as np, pyarrow.parquet as pq

    t_all0 = time.perf_counter()
    # 1. Extract tokenizer arrays once (model-agnostic)
    model_dir = next(Path("/mnt/halo/hf/hub/models--Qwen--Qwen3-4B/snapshots").iterdir())
    tok_cfg = json.loads((model_dir / "tokenizer.json").read_text())
    vocab, merges = tok_cfg["model"]["vocab"], tok_cfg["model"]["merges"]

    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    byte_to_id = np.array([vocab[chr(c)] for _, c in sorted(zip(bs, cs))], dtype=np.uint32)
    uni_to_byte = {chr(c): b for b, c in zip(bs, cs)}

    ucat = bytearray(278528)
    ws_extra = {0x09, 0x0A, 0x0B, 0x0C, 0x0D, 0x85}
    for cp in range(0x110000):
        cat = unicodedata.category(chr(cp))
        v = 1 if cat[0] == "L" else (2 if cat[0] == "N" else (3 if cat in ("Zs", "Zl", "Zp") or cp in ws_extra else 0))
        if v: ucat[cp >> 2] |= v << ((cp & 3) * 2)
    ucat_bytes = bytes(ucat)

    m_left = np.empty(len(merges), dtype=np.uint32)
    m_right = np.empty(len(merges), dtype=np.uint32)
    m_out = np.empty(len(merges), dtype=np.uint32)
    for r, m in enumerate(merges):
        a, b = m if isinstance(m, list) else m.split(" ")
        m_left[r], m_right[r], m_out[r] = vocab[a], vocab[b], vocab[a + b]

    v_chunks, v_offs, v_ids = [], [0], []
    cur = 0
    for tok_str, tid in vocab.items():
        if 2 <= len(tok_str) <= 11:
            raw = bytes(uni_to_byte[ch] for ch in tok_str)
            v_chunks.append(raw)
            cur += len(raw)
            v_offs.append(cur)
            v_ids.append(tid)
    vocab_bytes = b"".join(v_chunks)
    vocab_offs = np.array(v_offs, dtype=np.uint32)
    vocab_ids = np.array(v_ids, dtype=np.uint32)

    specials = sorted(tok_cfg.get("added_tokens", []), key=lambda t: -len(t["content"]))
    specials_raw = b"".join(
        struct.pack("<II56s", sp["id"], len(sp["content"].encode("utf-8")), sp["content"].encode("utf-8"))
        for sp in specials
    )

    # 2. Load 100k dataset once
    pq_path = str(next(Path("/mnt/halo/ref_scratch").rglob("*.parquet")))
    pa_str = pq.read_table(pq_path, columns=["text"])["text"].combine_chunks()
    n_docs = len(pa_str)
    offsets = np.frombuffer(pa_str.buffers()[1], dtype=np.int32).astype(np.int64)
    raw_bytes = bytes(pa_str.buffers()[2])

    bin_cache = {}
    eval_cache = {}
    ref_sig = [None]

    def evaluate(cfg: dict, pgo_so: str = "") -> tuple[float, float, float]:
        key = _cfg_key(cfg) + ("_PGO" if pgo_so else "")
        if key in eval_cache:
            return eval_cache[key]

        so_path = pgo_so if pgo_so else _compile_so(cfg)
        lib = ctypes.CDLL(so_path)
        _bind(lib)

        bkey = (cfg["hash_mode"], cfg["direct_bits"], cfg["ht_bits"])
        bin_path = f"/tmp/cetris_bpe_h{bkey[0]}_d{bkey[1]}_m{bkey[2]}.bin"
        if bkey not in bin_cache:
            tb0 = time.perf_counter()
            nd = lib.cetris_bpe_build_bin(
                bin_path.encode(),
                byte_to_id.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                ucat_bytes,
                m_left.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                m_right.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                m_out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                len(merges), cfg["ht_bits"],
                vocab_bytes,
                vocab_offs.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                vocab_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                len(vocab_ids), cfg["direct_bits"],
                specials_raw, len(specials), len(vocab),
            )
            assert nd > 0, f"build_bin failed for {bkey}"
            bin_cache[bkey] = (bin_path, (time.perf_counter() - tb0) * 1000.0)

        bpe = lib.cetris_bpe_open(bin_path.encode())
        assert bpe, f"mmap open failed for {bin_path}"

        totals, encodes, gathers = [], [], []
        for r in range(repeats):
            metrics = (ctypes.c_double * 6)()
            out_toks = ctypes.POINTER(ctypes.c_uint32)()
            out_offs = ctypes.POINTER(ctypes.c_int64)()
            total_toks = ctypes.c_size_t(0)
            ta = time.perf_counter()
            lib.cetris_bpe_encode_batch_mt(
                bpe, raw_bytes, offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                n_docs, 16, ctypes.byref(out_toks), ctypes.byref(out_offs),
                ctypes.byref(total_toks), metrics,
            )
            tb = time.perf_counter()
            if r == 0:
                h = (ctypes.c_uint64 * 2)()
                lib.cetris_bpe_checksum(out_toks, total_toks.value, out_offs, n_docs, h)
                sig = (total_toks.value, h[0], h[1])
                if ref_sig[0] is None:
                    assert sig[0] == 103897880, f"Unexpected token count {sig[0]}"
                    ref_sig[0] = sig
                elif sig != ref_sig[0]:
                    lib.cetris_bpe_free(out_toks); lib.cetris_bpe_free(out_offs); lib.cetris_bpe_close(bpe)
                    raise RuntimeError(f"PARITY VIOLATION on {cfg}: got {sig} != {ref_sig[0]}")
            totals.append((tb - ta) * 1000.0)
            encodes.append(metrics[0])
            gathers.append(metrics[1])
            lib.cetris_bpe_free(out_toks)
            lib.cetris_bpe_free(out_offs)
        lib.cetris_bpe_close(bpe)

        res = (statistics.median(totals), statistics.median(encodes), statistics.median(gathers))
        eval_cache[key] = res
        return res

    # Baseline (v3 equivalent)
    rng = random.Random(42)
    cur_cfg = {
        "hash_mode": 0, "pcache_bits": 10, "direct_bits": 18, "ht_bits": 19,
        "fast_eq": 0, "pcache_store_direct": 1, "prefetch_direct": 0, "unroll": 0,
    }
    cur_ms, cur_enc, cur_gat = evaluate(cur_cfg)
    best_cfg, best_ms = dict(cur_cfg), cur_ms
    print(f"[INIT]  total={cur_ms:5.1f} ms (enc={cur_enc:5.1f}, gat={cur_gat:4.1f}) | {cur_cfg} | C-build={bin_cache[(0,18,19)][1]:.1f} ms")

    # LOOP 1: Simulated Annealing (Metropolis cooling)
    T0, T_end = 18.0, 0.5
    keys = list(SPACE.keys())
    for step in range(1, sa_steps + 1):
        T = T0 * ((T_end / T0) ** (step / sa_steps))
        cand = dict(cur_cfg)
        n_mut = 2 if (step < sa_steps // 2 and rng.random() < 0.45) else 1
        for k in rng.sample(keys, n_mut):
            choices = [v for v in SPACE[k] if v != cand[k]]
            cand[k] = rng.choice(choices)
        ms, enc, gat = evaluate(cand)
        dE = ms - cur_ms
        accept = (dE < 0) or (rng.random() < math.exp(-dE / max(T, 1e-6)))
        mark = ""
        if ms < best_ms:
            best_ms, best_cfg = ms, dict(cand)
            mark = " *** NEW BEST"
        if accept:
            cur_cfg, cur_ms = cand, ms
        print(f"[SA {step:02d} T={T:4.1f}] total={ms:5.1f} ms (enc={enc:5.1f}, gat={gat:4.1f}) dE={dE:+6.1f} {'ACC' if accept else 'REJ'} | {_cfg_key(cand)}{mark}")

    # LOOP 2: Zero-Temperature Coordinate Equilibrium Polish
    print("\n--- LOOP 2: Coordinate Equilibrium Polish (T=0) ---")
    improved = True
    round_idx = 0
    while improved:
        improved = False
        round_idx += 1
        for k in keys:
            for v in SPACE[k]:
                if v == best_cfg[k]:
                    continue
                cand = dict(best_cfg)
                cand[k] = v
                ms, enc, gat = evaluate(cand)
                if ms < best_ms - 1.5:
                    print(f"[EQ r{round_idx}] {k}: {best_cfg[k]} -> {v} | {best_ms:5.1f} -> {ms:5.1f} ms (enc={enc:5.1f}, gat={gat:4.1f})")
                    best_ms, best_cfg = ms, dict(cand)
                    improved = True

    # LOOP 3: 2-Pass PGO + LTO Crystallization on Equilibrium Config
    print("\n--- LOOP 3: 2-Pass PGO + LTO Crystallization ---")
    pgo_dir = "/tmp/cetris_pgo_prof"
    shutil.rmtree(pgo_dir, ignore_errors=True)
    os.makedirs(pgo_dir, exist_ok=True)
    so_gen = _compile_so(best_cfg, pgo_stage="gen", pgo_dir=pgo_dir)
    bkey = (best_cfg["hash_mode"], best_cfg["direct_bits"], best_cfg["ht_bits"])
    bin_path = f"/tmp/cetris_bpe_h{bkey[0]}_d{bkey[1]}_m{bkey[2]}.bin"

    # Write a 15k-doc training slice so subprocess flushes .gcda cleanly on exit
    n_tr = 15000
    tr_off = offsets[: n_tr + 1]
    tr_raw = raw_bytes[: int(tr_off[-1])]
    Path("/tmp/pgo_raw.bin").write_bytes(tr_raw)
    tr_off.tofile("/tmp/pgo_off.bin")
    train_script = f"""
import ctypes, numpy as np
from pathlib import Path
lib = ctypes.CDLL({so_gen!r})
lib.cetris_bpe_open.restype = ctypes.c_void_p
lib.cetris_bpe_open.argtypes = [ctypes.c_char_p]
lib.cetris_bpe_encode_batch_mt.argtypes = [
    ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_int64),
    ctypes.c_size_t, ctypes.c_int,
    ctypes.POINTER(ctypes.POINTER(ctypes.c_uint32)),
    ctypes.POINTER(ctypes.POINTER(ctypes.c_int64)),
    ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_double),
]
lib.cetris_bpe_free.argtypes = [ctypes.c_void_p]
lib.cetris_bpe_close.argtypes = [ctypes.c_void_p]
raw = Path('/tmp/pgo_raw.bin').read_bytes()
offs = np.fromfile('/tmp/pgo_off.bin', dtype=np.int64)
bpe = lib.cetris_bpe_open({bin_path.encode()!r})
ot, oo, tt = ctypes.POINTER(ctypes.c_uint32)(), ctypes.POINTER(ctypes.c_int64)(), ctypes.c_size_t(0)
lib.cetris_bpe_encode_batch_mt(bpe, raw, offs.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), {n_tr}, 16, ctypes.byref(ot), ctypes.byref(oo), ctypes.byref(tt), None)
lib.cetris_bpe_free(ot); lib.cetris_bpe_free(oo); lib.cetris_bpe_close(bpe)
"""
    subprocess.check_call(["python3", "-c", train_script])
    so_pgo = _compile_so(best_cfg, pgo_stage="use", pgo_dir=pgo_dir)
    pgo_ms, pgo_enc, pgo_gat = evaluate(best_cfg, pgo_so=so_pgo)

    print(f"[PGO+LTO] total={pgo_ms:5.1f} ms (enc={pgo_enc:5.1f}, gat={pgo_gat:4.1f}) vs non-PGO={best_ms:5.1f} ms")
    print(f"\n=== EQUILIBRIUM CONVERGED in {time.perf_counter() - t_all0:.1f}s ({len(eval_cache)} configs, 100% BIT-EXACT) ===")
    print("BEST CONFIG :", json.dumps(best_cfg))
    print(f"BEST MEDIAN : {min(best_ms, pgo_ms):.1f} ms  (PGO={'ON' if pgo_ms < best_ms else 'OFF'})")
    print(f"PARITY SIG  : tokens={ref_sig[0][0]} h0={ref_sig[0][1]:#018x} h1={ref_sig[0][2]:#018x}")
