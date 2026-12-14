# Exact calibration of the median baseline

A natural shortcut orders two children by the medians of their leaf ranks and keeps the original order on a tie. This is a strong deterministic baseline. Under the frozen test generator, its exact expected optimal-layout rate is 6,486,679 / 6,652,800, approximately 97.503%. The observed 372/384 (96.875%) is compatible with a very easy distribution. The deterministic method that counts all cross-child comparisons attains 100% by construction.

| Leaves | Held-out shapes | Exact median-policy success | Probability of success without a flip |
|---:|---:|---:|---:|
| 6 | 2 | 1 | 1/20 |
| 7 | 2 | 1 | 1/35 |
| 8 | 5 | 1,333/1,400 | 19/1,260 |
| 9 | 11 | 63,067/66,528 | 61/7,128 |

These rates concern the particular held-out shapes. They need not hold for a different shape family. Sizes receive equal weight and shapes within a size receive equal weight. The generator samples ranks uniformly and independently exchanges each input child pair with probability one half. Deduplication can alter the marginal mixture because tree shapes have different symmetries. The exact value above refers to the proposal distribution before deduplication.

## Why the computation works

Every pair of leaves has one lowest common ancestor. It contributes one crossing or zero depending on the order at that node alone. Consequently the cost of a complete layout is the sum of the costs of its independent node decisions. Choosing the cheaper side at every node is exact. A tie permits either order.

At a split with child subsets A and B, the number of cross-child inversions is the number of pairs a in A, b in B satisfying a > b. Its complementary count applies if the children are swapped. The two initial child orders yield zero, one or two correct median decisions. For each possible split of the available leaf ranks, multiply that number by the two child success counts. Sum the products. The denominator for n leaves is n! times 2 raised to n−1. This counts sampling outcomes, including repeated representations of a printed tree.

The subset calculation also gives the mean excess crossing count of the median comparator, exactly 6,071 / 138,600. Leaving the tree unchanged succeeds with probability 25,499 / 997,920. A second implementation walked 4,204,800 concrete rank assignments and counted both starting orders independently at each node. The two programs agreed on all 20 shapes, accounting for 1,048,366,080 weighted draws. No model was called in this calibration.

## Reproduce

From the code root use the standard Python library only.

```sh
python -B cetris_bio/experiments/verify15/shape_audit.py > "$RUN/shape_domain.json"
python -B cetris_bio/experiments/verify15/check_domain.py "$RUN/shape_domain.json"
```
