# Auditing one-sided orientation decisions

Run python cetris_bio/experiments/verify15/test_audit.py for CPU checks from the checkout root. The three independent prediction suites and regression check run with a single command per model and seed. On the matching Halo image with cached BF16 weights use

```sh
python cetris_bio/experiments/verify15/evaluate_one.py --seed 42 --out "$RUN/base-42.jsonl"
python cetris_bio/experiments/verify15/evaluate_one.py --adapter "$CHECKPOINT" --seed 42 --out "$RUN/tuned-42.jsonl"
```

Use new filenames for seeds 43 and 44. The main comparison averages the reported primary field across the three seeds. It gives credit for any legal optimum, including a flipped zero-cost tie. The separate canonical score enforces keeping ties. A secondary rank-input task removes the per-pair comparison signs. For a fresh draw use the same new --tree-seed on both models. Use --suite control for exact-match checks on 128 arithmetic and instruction prompts.

The primary, unfiltered test has 384 trees. The task is easy for deterministic code. A hand-written median-of-child-ranks policy already achieves 372 optimal masks out of 384, while exact signed counting achieves 384. The separately selected --suite stress retains 96 new trees with eight or nine leaves where that median policy strictly loses. Report it independently and never pool it with the unfiltered score. The two sets share shapes.

## Two-sided diagnostic

Use --suite joint. For each of 32 new tree pairs, consider every left assignment with left root unswapped. For each order, convert the right leaves to ranks and ask the model for a complete mask. Evaluate only the proposed layout and its simultaneous reversal. This gives 1,920 model queries for the 32 pairs. The two members of a pair share proposals. Each input candidate is itself eligible, as is its reverse. The composer obtains four provisional costs, singles, a path and a proposed verdict without seeing an optimum or reference. Only the separate verifier knows the true minima and awards full certificate credit.

This is a model-assisted pipeline with deterministic search and formatting. It is a distinct measurement from the original direct-generation task. The CPU controls call no model. A median heuristic produces all 64 certificates on this sample, so the sample alone cannot demonstrate an advantage over deterministic methods. This approach scales exponentially in the number of leaves on the enumerated side.
