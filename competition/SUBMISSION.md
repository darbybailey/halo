# CETRIS-Bio · Learning to orient ranked trees

White Circle Halo Competition · ft-nemotron · Modal<br>
Team lead: @darbybailey<br>
Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16<br>
Public branch: submit/ft-nemotron

## Method

A completion-only Halo LoRA learned to keep or exchange child blocks against a fixed leaf order. Every comparison belongs to the lowest common ancestor of its two leaves. Both arms saw the unaggregated pair signs and the same K/F output constraint. We verified the resulting layout by exhaustive enumeration and accepted either choice at ties.

## Results

Mean optimal-layout rate rose from 8.51% to 92.62% on 384 synthetic trees from 20 held-out shapes. One B200, BF16, batch 16, temperature 0.2, top-p 1, no top-k, thinking off, one training seed (42). Seeds below are repeated decodes on the same trees.

| Measure | Base 42 / 43 / 44 | Adapter 42 / 43 / 44 |
|---|---|---|
| Comparison signs, out of 384 | 39 / 34 / 25 | 356 / 357 / 354 |
| Child ranks, out of 384 | 17 / 12 / 12 | 316 / 320 / 322 |
| Selected signs, out of 96 | 3 / 1 / 3 | 85 / 84 / 82 |
| Selected ranks, out of 96 | 3 / 3 / 2 | 73 / 71 / 72 |
| General checks, out of 128 | 83 / 82 / 83 | 90 / 88 / 87 |
| Hybrid certificates, out of 64 | 5 / 9 / 6 | 64 / 64 / 64 |
| Free signs and ranks, seed 42 only, out of 384 | 27 and 11 | 354 and 317 |

## Reproduction

A fresh B200 run reproduced all six prediction files byte for byte in 172 seconds. On the Halo 1.3.0 image, cache the base, set CHECKPOINT to the adapter directory and set RUN to a new external working directory.

```sh
python -B cetris_bio/paired_eval.py --adapter "$CHECKPOINT" --out "$RUN/paired"
```

The [follow-up tests](../cetris_bio/extension/README.md) include a separate three-model vote, which reached 1,142 of 1,152 sign trials on 384 new labelings. The [two-sided study](../cetris_bio/boundary12/README.md) identifies a first failure at twelve leaves for one specific heuristic and [bounds its worst-case error](../cetris_bio/weighted/README.md).

## Scope and attribution

Median ordering reached 372 of 384 and exact signed counting reached 384. The selected cases are median failures. Hybrid certification includes deterministic search and formatting. These synthetic tests do not evaluate biological inference. Built with [Halo](https://github.com/whitecircle/halo), [Nemotron](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16), [Transformers](https://github.com/huggingface/transformers) and [PEFT](https://github.com/huggingface/peft).

## Acknowledgment

- Rules read and accepted by: @darbybailey, 2026-12-12
