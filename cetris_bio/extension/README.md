# Follow-up studies on synthetic tree orientation

**Darby Bailey · CETRIS-Bio · December 13, 2026**

The original [Halo endpoint](../README.md) is unchanged. The fixed step-288 adapter scored 1,067 of 1,152 comparison trials. These follow-ups test other models, larger inputs, sensitivity to how equivalent data are displayed and a rule for combining predictions. All evaluations use synthetic ranked trees. They do not test biological data.

## Can a majority vote generalize?

Three separately trained adapters voted on each node, with one vote per training seed and no access to the answer. The paired-training cell 01 first reached 98.78% on the original six-to-nine-leaf sign trials in an exploratory analysis. We then fixed the comparison and generated 384 fresh trees from the same 20 held-out shape families. The design excludes duplicates under arbitrary child exchanges from the original test, stress and two-sided inputs and within this new panel. Each size contributes 96 cases. We verified all 46,080 legal layouts.

On this fresh panel the 01 majority recovered an optimal drawing on **1,142 of 1,152 sign trials (99.13%)**. Median ordering solved 378 of 384 (98.44%). The paired difference was **+0.69 [-0.59, +2.37] percentage points**. The vote alone succeeded on 16 repeated trials, median alone on eight, both on 1,126 and neither on two. The paired 95% interval includes zero. No advantage over median is established. Mean ordering solved 382 of 384 and exact counting solved every case.

The two right columns report average crossings above optimum. All rates accept either choice at tied nodes. Decoding seeds 42, 43 and 44 repeat each tree. The single-fit averages use the same three models as the votes, with no fit selection.

| Fresh panel | Signs % | Ranks % | Signs excess | Ranks excess |
| --- | ---: | ---: | ---: | ---: |
| Base | 8.59 | 3.04 | 5.6380 | 7.0842 |
| Original adapter | 94.18 | 86.37 | 0.0755 | 0.2622 |
| 00 · single-fit average | 96.56 | 82.18 | 0.0420 | 0.3409 |
| 00 · vote | 96.61 | 84.38 | 0.0399 | 0.2674 |
| 01 · single-fit average | 97.80 | 86.52 | 0.0281 | 0.2425 |
| 01 · vote | 99.13 | 88.80 | 0.0113 | 0.1901 |
| Median | 98.44 | 98.44 | 0.0286 | 0.0286 |
| Mean | 99.48 | 99.48 | 0.0078 | 0.0078 |
| Agreement + fallback | 100.00 | 100.00 | 0.0000 | 0.0000 |
| Exact | 100.00 | 100.00 | 0.0000 | 0.0000 |

[Design](fresh/design.md) · [Counts by size and seed](fresh/results.json) · [Verification](fresh.py)

### Earlier exploratory results

The table shows per-node votes on the earlier ordinary panels, excluding every selected stress set. The six-to-nine-leaf group uses the unshifted control. The higher small-tree rates did not persist on larger trees. On twelve leaves the 01 vote reached 76.53% with signs, compared with 88.03% for median ordering. Inference costs three separate model outputs per vote.

| Cell and input | 6–9 leaves | 10 leaves | 11 leaves | 12 leaves |
| --- | ---: | ---: | ---: | ---: |
| 00 · signs | 97.14 | 87.33 | 88.89 | 80.19 |
| 00 · ranks | 81.68 | 70.24 | 65.54 | 52.55 |
| 01 · signs | 98.78 | 90.65 | 86.88 | 76.53 |
| 01 · ranks | 87.67 | 76.53 | 68.04 | 57.43 |
| 10 · signs | 98.00 | 86.82 | 86.88 | 73.47 |
| 10 · ranks | 82.90 | 74.83 | 65.70 | 55.80 |
| 11 · signs | 97.83 | 85.88 | 85.91 | 73.91 |
| 11 · ranks | 82.38 | 74.66 | 67.15 | 56.47 |

[Vote counts](votes.json) · [Verification](votes.py)

## How to read the comparisons

The [four training cells](../atlas98/README.md) cross targeted sampling (first digit) with pairing an example with its adjacent-rank swap (second digit). Cell 00 is the control, cell 01 uses pairs, cell 10 uses targeted sampling and cell 11 combines both. The original adapter was trained separately. Training seeds are 42, 73 and 109. Decoding seeds are 42, 43 and 44 unless otherwise specified. A shape bootstrap describes variation under reweighting the same shape families, with models fixed. It does not measure uncertainty over new training runs.

The larger-shape rank gain for paired training varied from −2.67 to +13.34 points across the three training seeds. The adjacent-rank switch diagnostic improved for all three seeds, but only 16.20% of paired-training quartets had a correct focal decision in every rank view. Renumbering leaves or sorting evidence changed answers even though the optimum was unchanged. Use exact counting for a fixed opposite order whenever correctness is the goal.

## Generalization across 658 larger shapes

The planned ordinary rank contrast was **+3.60 [+2.16, +5.00] percentage points** for 01 minus 00. The separate replication of 11 minus 00 gave **+2.78 [+1.26, +4.31]**. Each size receives half the weight. In brackets are paired 95% percentile intervals from 10,000 resamples of shapes within size. These describe reweighting the tested shapes with models fixed. They omit refitting uncertainty and have no multiple-comparison adjustment.

We used two labeled trees for each of 207 unordered shapes with 11 leaves and 451 with 12 leaves. We checked all legal orders for them and the separate interventions, 4,040,704 layouts in total. Both training and the primary study used six to nine leaves. Signs give every pair comparison in a row. Ranks give the two blocks of numbers. Percentages measure any minimum-cost layout.

| Model or rule | 11 signs | 11 ranks | 12 signs | 12 ranks | Balanced ranks |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base | 1.93 | 0.24 | 0.52 | 0.26 | 0.25 |
| Original adapter | 81.48 | 65.62 | 70.99 | 48.71 | 57.16 |
| 00 · control | 85.67 | 62.24 | 75.12 | 49.72 | 55.98 |
| 01 · paired | 81.62 | 65.38 | 70.76 | 53.77 | 59.57 |
| 10 · targeted | 83.25 | 63.15 | 69.32 | 51.37 | 57.26 |
| 11 · both | 81.88 | 64.44 | 70.49 | 53.07 | 58.75 |
| Mean | 95.65 | 95.65 | 92.35 | 92.35 | 94.00 |
| Median | 90.10 | 90.10 | 88.03 | 88.03 | 89.06 |
| Agreement + fallback | 99.03 | 99.03 | 99.33 | 99.33 | 99.18 |
| Exact | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |

### Rank differences by training seed

All differences are in percentage points. The last column uses only the adjacent-rank switches, with canonical correctness at the affected node on all four variants. The training runs in a contrast share a seed.

| Training contrast | Seed | 11 leaves | 12 leaves | Balanced | Switch |
| --- | ---: | ---: | ---: | ---: | ---: |
| 01 − 00 | 42 | -2.50 | -2.85 | -2.67 | +6.60 |
| 01 − 00 | 73 | +0.72 | -0.48 | +0.12 | +5.21 |
| 01 − 00 | 109 | +11.19 | +15.48 | +13.34 | +7.29 |
| 11 − 00 | 42 | -4.99 | -2.96 | -3.97 | +2.43 |
| 11 − 00 | 73 | +2.50 | +2.81 | +2.65 | +2.43 |
| 11 − 00 | 109 | +9.10 | +10.20 | +9.65 | +4.17 |

### Adjacent-rank interventions

We crossed a swap of two adjacent ranks with exchange of their two child blocks at their lowest common ancestor. The rank swap changes exactly one comparison. A switch reverses the required decision. A stable case keeps the same strict decision. A tie touches zero. There are 96 quartets of each kind. The first percentage for each kind requires the canonical decision at the affected node in all four versions. The second requires a globally optimal layout on all four versions and accepts ties either way. These criteria can diverge at ties.

| Model and input | Switch node | Switch whole | Stable node | Stable whole | Tie node | Tie whole |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base · signs | 3.47 | 0.00 | 3.12 | 0.00 | 7.99 | 0.00 |
| Base · ranks | 1.74 | 0.00 | 3.47 | 0.00 | 9.03 | 0.00 |
| Original adapter · signs | 32.64 | 22.57 | 82.64 | 58.33 | 54.17 | 43.75 |
| Original adapter · ranks | 11.46 | 6.94 | 73.61 | 36.11 | 35.07 | 27.78 |
| 00 · control · signs | 46.41 | 33.10 | 83.68 | 61.69 | 49.77 | 56.48 |
| 00 · control · ranks | 9.84 | 6.37 | 70.72 | 33.33 | 32.41 | 26.39 |
| 01 · paired · signs | 51.97 | 36.23 | 83.10 | 56.02 | 44.91 | 50.46 |
| 01 · paired · ranks | 16.20 | 8.56 | 74.07 | 38.54 | 29.86 | 33.22 |
| 10 · targeted · signs | 50.58 | 33.45 | 85.30 | 56.71 | 45.14 | 50.00 |
| 10 · targeted · ranks | 13.19 | 6.02 | 73.38 | 38.08 | 31.02 | 28.82 |
| 11 · both · signs | 44.91 | 30.67 | 85.19 | 61.69 | 48.15 | 50.93 |
| 11 · both · ranks | 12.85 | 6.25 | 73.38 | 38.31 | 34.49 | 34.26 |

[Design](transfer658/design.md) · [All per-seed counts including excess crossings](transfer658/results.json)

## Every presentation of the twelve-leaf counterexample

The optimum is 15. The bidirectional mean-and-median rule returns 16. We used this single [counterexample](../boundary12/README.md) in both directions. Its printed orders already attain 15. Always keeping both children solves the printed example and just one of the 2,048 presentations of the tree to be oriented. Each test below holds the opposite tree at its displayed order. No decisions tie at the optimum.

The table averages both directions. The third column is the fraction reaching 15. The fourth covers just the misleading three-by-three decision. The fifth requires all ten other decisions to be correct. Excess is the mean number of extra crossings. Each observation is a transformation or repeated decoding of one matched pair.

| Model and input | Optimal / trials | Optimal % | Focal % | Other ten % | Excess |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base · signs | 30 / 12,288 | 0.24 | 52.80 | 0.51 | 17.099 |
| Base · ranks | 39 / 12,288 | 0.32 | 52.41 | 0.50 | 17.297 |
| Original adapter · signs | 7,903 / 12,288 | 64.31 | 87.08 | 73.78 | 1.105 |
| Original adapter · ranks | 4,634 / 12,288 | 37.71 | 53.09 | 70.74 | 1.640 |
| 10 · targeted · signs | 24,303 / 36,864 | 65.93 | 91.79 | 71.81 | 1.413 |
| 10 · targeted · ranks | 15,314 / 36,864 | 41.54 | 56.84 | 73.34 | 1.361 |
| 11 · both · signs | 25,168 / 36,864 | 68.27 | 92.73 | 73.06 | 1.521 |
| 11 · both · ranks | 16,973 / 36,864 | 46.04 | 65.38 | 70.74 | 1.545 |

### Sweep over the opposite order

Here the input tree stays in its printed presentation and the opposite order varies. The first order is shared with the previous test. A best response minimizes cost for that fixed order. Only two opposite orders permit the global minimum. The last column gives the minimum over each full sweep, separately for every run. lr fixes the left tree, rl fixes the right.

| Model and input | Fixed side code | Best response % | Reached 15 / possible | Sweep minima |
| --- | ---: | ---: | ---: | ---: |
| Base · signs | lr | 0.55 | 1 / 6 | 15, 16, 16 |
| Base · signs | rl | 0.99 | 1 / 6 | 15, 16, 16 |
| Base · ranks | lr | 2.41 | 0 / 6 | 16, 16, 16 |
| Base · ranks | rl | 1.58 | 0 / 6 | 17, 17, 17 |
| Original adapter · signs | lr | 67.76 | 3 / 6 | 15, 15, 15 |
| Original adapter · signs | rl | 64.16 | 3 / 6 | 15, 15, 15 |
| Original adapter · ranks | lr | 38.04 | 3 / 6 | 15, 15, 15 |
| Original adapter · ranks | rl | 35.01 | 3 / 6 | 15, 15, 15 |
| 10 · targeted · signs | lr | 70.75 | 15 / 18 | 15, 15, 15, 15, 15, 15, 15, 15, 15 |
| 10 · targeted · signs | rl | 70.96 | 12 / 18 | 15, 15, 15, 15, 15, 15, 15, 15, 15 |
| 10 · targeted · ranks | lr | 44.89 | 18 / 18 | 15, 15, 15, 15, 15, 15, 15, 15, 15 |
| 10 · targeted · ranks | rl | 41.32 | 18 / 18 | 15, 15, 15, 15, 15, 15, 15, 15, 15 |
| 11 · both · signs | lr | 67.77 | 9 / 18 | 15, 15, 15, 15, 15, 15, 16, 16, 16 |
| 11 · both · signs | rl | 67.13 | 9 / 18 | 15, 15, 15, 15, 15, 15, 15, 15, 15 |
| 11 · both · ranks | lr | 45.84 | 18 / 18 | 15, 15, 15, 15, 15, 15, 15, 15, 15 |
| 11 · both · ranks | rl | 45.42 | 16 / 18 | 15, 15, 15, 15, 15, 15, 15, 15, 15 |

### Optimal percentage by number of required flips

| Model and input | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base · signs | 33.33 | 7.58 | 1.82 | 0.91 | 0.05 | 0.18 | 0.00 | 0.05 | 0.10 | 0.00 | 0.00 | 0.00 |
| Base · ranks | 0.00 | 4.55 | 4.55 | 1.21 | 0.35 | 0.07 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Original adapter · signs | 100.00 | 95.45 | 86.06 | 74.65 | 64.60 | 62.95 | 60.64 | 60.15 | 64.75 | 68.79 | 63.64 | 83.33 |
| Original adapter · ranks | 100.00 | 80.30 | 68.18 | 55.25 | 44.60 | 38.02 | 32.65 | 28.43 | 28.38 | 28.79 | 24.24 | 100.00 |
| 10 · targeted · signs | 83.33 | 86.87 | 77.37 | 73.27 | 66.28 | 63.18 | 62.57 | 63.38 | 70.00 | 77.27 | 77.27 | 100.00 |
| 10 · targeted · ranks | 100.00 | 83.84 | 68.89 | 60.10 | 51.26 | 43.28 | 36.71 | 30.74 | 27.21 | 26.97 | 29.80 | 33.33 |
| 11 · both · signs | 83.33 | 77.78 | 79.09 | 74.28 | 68.79 | 66.23 | 64.57 | 66.45 | 72.86 | 77.88 | 73.74 | 100.00 |
| 11 · both · ranks | 100.00 | 85.35 | 75.96 | 65.93 | 55.24 | 47.04 | 41.05 | 35.66 | 32.29 | 30.51 | 40.91 | 50.00 |

Four original calls timed out. Five complete decoding files were recovered from their volume snapshots and validated against the corresponding worker evidence. Seven single-seed continuation calls completed only the missing files. The [supplement](witness/supplement.json) identifies the source of each file. The four original calls are recorded as incomplete even when a partial output was usable.

[Design](witness/design.md) · [Per direction, seed and presentation group](witness/results.json)

## Renumbering the same leaves

Adding ten to the original labels changed the original adapter's optimum rate by **-1.56 [-3.53, +0.57] percentage points** with signs and **-9.46 [-15.04, -4.90]** with ranks. Brackets show paired 95% shape-cluster percentile intervals with the fitted model fixed. The number of leaves, output length and correct decisions are unchanged. The shifted input lies outside the zero-based training convention. The unshifted control matched 6 of 6 original files.

### Optimal layouts, percent

The last three columns reverse relative rank before adding the offset.

| Model and input | Original | +10 | +100 | Reverse | Rev +10 | Rev +100 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base · signs | 8.51 | 9.38 | 9.98 | 6.60 | 5.64 | 4.77 |
| Base · ranks | 3.56 | 2.00 | 2.78 | 2.78 | 3.21 | 3.04 |
| Original adapter · signs | 92.62 | 91.06 | 90.54 | 92.88 | 93.23 | 92.71 |
| Original adapter · ranks | 83.16 | 73.70 | 62.76 | 85.33 | 71.27 | 62.67 |
| 00 · control · signs | 96.59 | 96.18 | 95.83 | 96.99 | 96.88 | 96.09 |
| 00 · control · ranks | 79.92 | 69.50 | 61.72 | 82.52 | 69.27 | 61.02 |
| 01 · paired · signs | 97.80 | 97.42 | 97.42 | 98.18 | 97.89 | 97.60 |
| 01 · paired · ranks | 84.90 | 75.98 | 67.16 | 86.23 | 76.71 | 67.97 |
| 10 · targeted · signs | 96.47 | 95.83 | 95.83 | 97.51 | 97.05 | 96.64 |
| 10 · targeted · ranks | 79.92 | 70.31 | 62.01 | 80.56 | 69.82 | 63.19 |
| 11 · both · signs | 95.66 | 94.65 | 94.39 | 96.38 | 96.21 | 95.25 |
| 11 · both · ranks | 79.89 | 72.89 | 63.05 | 81.63 | 72.77 | 62.82 |

### Consistency, percent

The first two columns require every non-tied decision to stay the same under translation. The last three require every non-tied decision to flip under rank reversal at the given offset. Consistency alone does not establish correctness.

| Model and input | Same +10 | Same +100 | Flip all | Flip +10 | Flip +100 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base · signs | 63.19 | 62.85 | 0.00 | 0.00 | 0.00 |
| Base · ranks | 37.93 | 33.16 | 0.00 | 0.00 | 0.00 |
| Original adapter · signs | 96.18 | 96.18 | 86.46 | 85.33 | 84.55 |
| Original adapter · ranks | 79.69 | 67.80 | 77.43 | 55.30 | 39.15 |
| 00 · control · signs | 98.09 | 97.74 | 94.44 | 94.10 | 92.97 |
| 00 · control · ranks | 78.59 | 70.11 | 69.50 | 51.36 | 39.15 |
| 01 · paired · signs | 98.50 | 98.87 | 97.02 | 96.35 | 96.06 |
| 01 · paired · ranks | 79.46 | 70.78 | 77.23 | 62.96 | 49.39 |
| 10 · targeted · signs | 98.09 | 97.71 | 94.62 | 93.40 | 93.06 |
| 10 · targeted · ranks | 79.05 | 71.01 | 67.88 | 51.50 | 38.80 |
| 11 · both · signs | 97.57 | 97.08 | 93.08 | 91.90 | 90.57 |
| 11 · both · ranks | 80.01 | 72.28 | 67.71 | 56.25 | 39.64 |

[Design](shift/design.md) · [All counts, controls and excess crossings](shift/results.json)

## Changing the order of evidence

With exactly the same sign counts in each row, putting plus signs first versus minus signs first changed the original adapter's optimum rate by **+5.82 [+2.01, +9.79] percentage points**. The rank comparison, sorting within each child separately, gave **-1.65 [-9.95, +5.40]**. Intervals use 10,000 paired bootstrap resamples of the 20 original shapes. The unaltered controls matched 6 of 6 original files. This experiment used decoding seed 42 for all models and also seeds 43 and 44 for the base and original adapter.

### Optimal layouts, percent

The rows retain their postorder positions. Reverse changes order inside lists, shuffle uses per-tree pseudorandom permutations, and the final column removes the redundant line displaying the tree. Ascending puts plus first for signs. Descending puts minus first.

| Model and input | Original | Reverse | Shuffle | Ascending | Descending | No tree |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base · signs | 8.51 | 9.03 | 9.46 | 9.03 | 9.03 | 6.60 |
| Base · ranks | 3.56 | 3.82 | 3.73 | 3.39 | 3.12 | 3.30 |
| Original adapter · signs | 92.62 | 93.84 | 94.97 | 94.53 | 88.72 | 85.68 |
| Original adapter · ranks | 83.16 | 74.05 | 76.04 | 60.94 | 62.59 | 73.18 |
| 00 · control · signs | 96.70 | 96.88 | 97.48 | 96.70 | 92.19 | 92.80 |
| 00 · control · ranks | 79.51 | 73.18 | 73.44 | 47.83 | 65.19 | 68.58 |
| 01 · paired · signs | 97.92 | 97.66 | 98.52 | 95.75 | 95.92 | 94.70 |
| 01 · paired · ranks | 84.72 | 75.43 | 76.74 | 55.30 | 69.01 | 75.95 |
| 10 · targeted · signs | 96.53 | 95.83 | 96.61 | 93.66 | 95.49 | 93.06 |
| 10 · targeted · ranks | 79.69 | 72.74 | 72.57 | 52.26 | 63.54 | 70.31 |
| 11 · both · signs | 95.83 | 95.31 | 95.92 | 95.14 | 94.88 | 91.58 |
| 11 · both · ranks | 79.43 | 72.40 | 72.40 | 49.74 | 65.80 | 66.06 |

### Decisions across presentations

The first two columns require correctness on all views or identical non-tied decisions on all views. The next two give percentages of individual decisions changing between the two sorted versions. The last two give raw paired counts of trials where just one sorted version reached the optimum.

| Model and input | All optimal % | All same % | Ties changed % | Non-ties changed % | Asc only | Desc only |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base · signs | 2.26 | 15.10 | 26.18 | 17.47 | 38 | 38 |
| Base · ranks | 0.43 | 6.08 | 24.11 | 19.54 | 24 | 21 |
| Original adapter · signs | 76.48 | 76.74 | 4.15 | 1.99 | 92 | 25 |
| Original adapter · ranks | 30.38 | 30.82 | 44.75 | 14.51 | 288 | 307 |
| 00 · control · signs | 84.29 | 84.55 | 7.04 | 1.63 | 79 | 27 |
| 00 · control · ranks | 24.22 | 24.57 | 47.17 | 18.06 | 216 | 416 |
| 01 · paired · signs | 87.15 | 87.33 | 11.42 | 1.28 | 39 | 41 |
| 01 · paired · ranks | 31.60 | 32.20 | 53.75 | 15.19 | 217 | 375 |
| 10 · targeted · signs | 85.16 | 85.24 | 7.50 | 1.54 | 37 | 58 |
| 10 · targeted · ranks | 25.78 | 26.48 | 50.29 | 16.92 | 244 | 374 |
| 11 · both · signs | 83.33 | 83.51 | 9.34 | 1.18 | 39 | 36 |
| 11 · both · ranks | 26.65 | 27.43 | 53.75 | 16.98 | 211 | 396 |

[Design](roworder/design.md) · [All counts and controls](roworder/results.json)

## Reproduction and provenance

Run with Python 3.12 and assertions enabled from this directory. The scripts require only the standard library and the rest of the cetris_bio checkout. They reconstruct the evaluation prompts, restore the saved output rows, verify their SHA-256 digests and recompute all reported scores. To check the training data and original results, follow the [main instructions](../README.md).

    python -B audit.py

To inspect individual studies, run their scripts separately.

    python -B transfer.py
    python -B witness.py
    python -B shift.py
    python -B roworder.py
    python -B votes.py
    python -B fresh.py
    python -B summarize.py

Each six-character record is two three-digit hexadecimal integers in sign and rank order. Bit zero is the first postorder decision. A set bit means flip. Reconstruction of both JSONL rows is checked against the worker's response digest. The verifier also rebuilds the evaluation inputs. The training and inference seeds are distinct roles. The design files describe the intended comparisons. A local design digest alone does not establish a public preregistration time.

The five follow-up panels comprise 895,344 model responses. They used 69 completed Modal B200 calls with 30,645 combined worker-seconds and four interrupted calls. We count only fully recorded worker intervals in that duration. In combination with Atlas98 and the timed reproduction, the separate audit series used 87 distinct application and call pairs, 83 complete and four interrupted, with 33,217 completed worker-seconds. It verified 949,344 response rows in all, including repeated inputs, both formats and the exact replay. These totals are measures of work and do not count independent examples. The calls under each index are represented by digests. The competition service determines its own observation time.
