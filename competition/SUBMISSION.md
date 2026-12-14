# CETRIS-Bio · Learning to orient ranked trees

White Circle Halo Competition · ft-nemotron · Modal<br>
Team lead: @darbybailey<br>
Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16<br>
Public branch: submit/ft-nemotron

[Interactive writeup](https://huggingface.co/spaces/darbybailey/cetris-bio-report) · [Adapter](https://huggingface.co/darbybailey/cetris-bio-nemotron) · [Training and evaluation data](https://huggingface.co/datasets/darbybailey/cetris-bio-trees)

## Method and result

We used completion-only Halo LoRA to train Nemotron to choose whether to keep or flip the two child blocks at each branch of a synthetic tree. The opposing tree has a fixed leaf order. Each pair of leaves belongs to one decision at its lowest common ancestor. Both models received the same individual comparison signs and the same K/F output constraint. We enumerated legal orders and credited every global optimum, including ties.

On 384 trees from 20 held-out shapes, optimal layouts rose from **8.51% to 92.62%**. We trained once with seed 42. Decoding seeds 42, 43 and 44 used the same trees on one B200 in BF16, batch size 16, temperature 0.2, top-p 1, top-k and thinking disabled. The [audit](../cetris_bio/reports/recheck.json) separates sign inputs, rank inputs, stress cases, free responses and general controls.

## Reproduction

Use the Halo 1.3.0 Blackwell image with the specified BF16 base revision cached. Set CHECKPOINT to the downloaded adapter directory and RUN to a fresh directory outside the checkout. The paired command reproduced all six prediction files byte for byte in 172 seconds with weights cached.

```sh
python -B cetris_bio/paired_eval.py --adapter "$CHECKPOINT" --out "$RUN/paired"
```

## Limits and attribution

Median ordering solved 372 of 384 cases and exact counting solved all 384. The model improved over its base. For exact fixed-order optimization, direct counting is cheaper and more reliable. These synthetic tests do not establish biological validity. The [two-sided analysis](../cetris_bio/boundary12/README.md) concerns a separate heuristic.

Built with [Halo](https://github.com/whitecircle/halo), [Nemotron](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16), [Transformers](https://github.com/huggingface/transformers) and [PEFT](https://github.com/huggingface/peft).

## Acknowledgment

- Rules read and accepted by: @darbybailey, 2026-12-12
