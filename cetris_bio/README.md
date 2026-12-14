# CETRIS-Bio · Nemotron orientation

The primary task fixes one leaf order and asks the model to orient the children of a second tree. Each pair of leaves belongs to exactly one decision, its lowest common ancestor. Consequently minimizing inverted pairs independently at each node is an exact CPU baseline. For scoring, we enumerate every legal order. The task is synthetic.

## CPU replay

From the checkout root use Python 3.12. All outputs go to temporary storage or outside the checkout.

```sh
python -B cetris_bio/replay_results.py
python -B cetris_bio/experiments/verify15/test_audit.py
```

The first command regenerates and checks the data, verifies the saved prediction digests, scores them, and compares the results with a second implementation. This is an offline audit. It uses no GPU or network.

## GPU evaluation

Use the Halo 1.3.0 Blackwell image and one B200 with the public BF16 base and tokenizer already in the Hugging Face cache. The adapter directory contains adapter_model.safetensors and adapter_config.json. CHECKPOINT points to that directory. The primary command uses a fresh output path under RUN. Do not set RUN inside the checkout. The reported decoder uses PyTorch 2.11.0+cu130, Transformers 5.24.1, and PEFT 0.22.0.

```sh
python -B cetris_bio/paired_eval.py --adapter "$CHECKPOINT" --out "$RUN/paired"
```

For single-model evaluation use the following command with SEED set to 42, 43 or 44. Leave CHECKPOINT empty for the base, or set it to the PEFT adapter. OUT is optional and must be an unused filename. A new TREE_SEED generates a new draw on the same held-out shapes. Use identical seeds in both arms. Use the primary field in the returned JSON.

```sh
python -B cetris_bio/score_model.py
```

The paired command enforces the archived weight digest. The single-model command permits an independently trained adapter. Sampling and floating-point behavior may differ across environments. Both models receive exactly one token per node, with K or F permitted and no target supplied.

## Retraining from the base

The path-resolved recipe differs from the recorded recipe only in the reference to the generated file. Start with fresh external directories and a cached original model. The effective batch is eight and the seed is 42. Shuffle and labels are deterministic. The original rank-16 adapter used 288 updates. Generated data include two prompt formats for each training tree and 256 rehearsal conversations.

```sh
python -B cetris_bio/prepare.py "$RUN/data"
torchrun --standalone --nproc_per_node=1 --max_restarts=0 scripts/training/sft.py "$RUN/data/sft.yaml" --output_dir="$RUN/adapter"
```

The primary metric accepts either orientation at a tie. The separate canonical metric requires K at ties. Check reports/recheck.json for subgroup counts and paired intervals. The earlier exploratory attempt at full proofs used different training data and a different adapter. It contributes no observations to the primary endpoint.

## Two-sided mathematical check

The [twelve-leaf example](boundary12/README.md) separates a bidirectional mean-and-median rule from exact crossing minimization. It is a separate computational result. Run `python -B cetris_bio/boundary12/verify.py` with a C++ compiler to repeat the enumeration.

## Additional checks

The [timed replay](reproduction/README.md) reproduced every primary prediction. The [ten-leaf study](atlas98/README.md) covers all 98 shapes with 14 models, including 12 additional fits. It is separate from the original six-to-nine-leaf endpoint.

## Worst-case bounds

The [weighted examples and substitution proof](weighted/README.md) give a 51-leaf instance with 154 versus 174 crossings, a ratio above 1.15 on a larger example, and a family with asymptotic excess greater than $n^2/70$. The limiting worst-case excess divided by $n^2$ is at most $3/2-2\log 2$. These results concern the specified two-sided heuristic. Use `python -B cetris_bio/weighted/verify.py` to verify the numerical claims with standard Python.

## Further experiments

The [follow-up report](extension/README.md) includes a three-fit vote on 384 fresh labelings, every 11- and 12-leaf shape, two ways of changing the display of evidence and the complete presentation study on the twelve-leaf counterexample. The model and metric for the primary submission remain fixed.
