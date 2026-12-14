# Atlas98 · Extrapolation to every ten-leaf shape

The original step-288 adapter solved 1,005 of 1,176 sign-input trials (85.46%) on ten-leaf trees. The base solved 27 (2.30%). This panel tests one more leaf than the largest training tree. Exact signed counting still solves every tree. The study tests what the adapter learns about orientation.

There are 98 unordered rooted full binary shapes with ten leaves. For each shape the ordinary panel contains four shuffled rank assignments with randomized child presentations. A separate challenge contains 196 trees selected for at least one node where both mean and median strictly favor an incorrect choice. The challenge covers 35 shapes. Neither set entered training or checkpoint selection. See [design](design.md) for the planned comparisons.

## Exact optimum rates

Percentages average three decoding seeds per input and, for each numbered cell, three separate fits. There are 392 ordinary trees and 196 selected trees. The two input formats represent the same underlying trees.

| Model or rule | Ordinary signs | Ordinary ranks | Selected signs | Selected ranks |
|---|---:|---:|---:|---:|
| Base | 2.30 | 0.60 | 1.19 | 0.34 |
| Original adapter | 85.46 | 75.43 | 75.00 | 43.37 |
| 00 · comparison group | 86.20 | 68.00 | 74.55 | 47.51 |
| 01 · paired | 87.19 | 75.48 | 76.13 | 50.28 |
| 10 · targeted | 84.78 | 72.87 | 77.32 | 53.74 |
| 11 · targeted and paired | 83.48 | 71.34 | 78.91 | 61.00 |
| Median | 91.33 | 91.33 | 0 | 0 |
| Mean | 95.41 | 95.41 | 0 | 0 |
| Strict agreement with exact fallback | 99.74 | 99.74 | 0 | 0 |
| Exact | 100 | 100 | 100 | 100 |

Deterministic rules use the ranked tree directly. Their repeated columns show the same score. The last four rows are unaffected by prompt format. Conditioning on a failure makes all three heuristic zeros inevitable.

## Planned contrasts

Differences are in percentage points. The 95% percentile intervals use 10,000 paired draws of shape clusters with replacement. The fits are fixed. The intervals describe sensitivity to reweighting these shapes and do not include retraining uncertainty or a multiple-comparison correction.

| Population | 10 minus 00, signs | 11 minus 00, ranks |
|---|---:|---:|
| Ordinary | −1.42 [−3.40, 0.54] | +3.34 [0.60, 6.15] |
| Selected | +2.78 [−0.87, 5.90] | +13.49 [8.80, 17.53] |

The ordinary rank contrast varies by training seed. At seeds 42, 73 and 109 the paired differences are −5.19, +5.02 and +10.20 points. A general improvement across fits remains unproven. The higher ordinary rank score in cell 01 is an exploratory finding. It motivated a new, separate test on 11 and 12 leaves.

## Training and audit

Each numbered cell used the [original recipe](../experiments/orient14/sft.yaml) with the indicated training seed (42, 73 or 109), training file and a distinct output path. The original adapter came from an earlier, separately generated draw. Cell 00 uses ordinary draws subject to an eligible adjacent pair crossing at least three cross-child pairs at its lowest common ancestor. Cell 01 replaces half of those examples with their adjacent-rank swaps. In cells 10 and 11, the first half of each size stratum targets small decision margins on six or seven leaves or a median mistake on eight or nine. The paired member need not satisfy the targeting condition. There are 256 trees of each size, each shown in both formats, plus 256 rehearsal conversations. Every fit has 288 optimizer updates.

From the repository root run these commands with assertions enabled. The second takes a fresh external directory.

```sh
python -B cetris_bio/atlas98/verify.py
python -B cetris_bio/atlas98/training.py "$RUN/atlas-training"
```

The first command checks the prompt hash, every prediction file, legal tree layouts and the statistics in [results.json](results.json). It enumerates 512 legal orders per tree and counts inversions directly. Both orientations count at equal cost. The canonical column in the machine-readable results requires K at ties. Excess is the sum of crossings above the optimum. The second command reconstructs all four training sets and verifies the byte hashes for all 12 fits. This is a saved-output replay. Only the original step-288 model is the proposed Halo checkpoint.

[evidence.json](evidence.json) records worker times and hashes. The 13 additional B200 workers used 2,399 combined worker-seconds, excluding provisioning. Application IDs and call IDs are represented by digests. The provider and GitHub clocks have different meanings. Only the competition service can attest to when it observed a commit.
