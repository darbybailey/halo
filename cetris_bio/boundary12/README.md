# A twelve-leaf boundary for a bidirectional tanglegram heuristic

Darby Bailey · CETRIS-Bio · Computational note · December 13, 2026

## The claim

A rooted binary tanglegram consists here of two rooted full binary trees with the same distinct leaf labels. A layout may exchange the children of any internal vertex. Each pair of labels in opposite orders costs one crossing. For the following rule, **12 is the smallest number of leaves for which the reported minimum can exceed the true minimum**.

1. Enumerate every legal order on the first tree. Assign ranks in that order.
2. At each vertex on the other tree, compare its two child blocks by mean rank and by median rank. The median for an even block averages its two central ranks.
3. If both comparisons strictly prefer the same block first, follow them. Otherwise choose the order with fewer inverted cross-block pairs. A remaining tie may go either way.
4. Repeat with the two trees exchanged. Return the smallest crossing count from either direction.

The result is specific to this rule, including how ties and disagreements are handled. Counting all cross-block inversions at every vertex is exact for a fixed opposite order and gives an exact alternative for any size when one side is enumerated. This is a finite computer-assisted result. No priority, external replication or peer review is claimed.

## A counterexample

The leaves are numbered from zero. The displayed order on each side is optimal.

```text
L = (((0,(((1,4),7),((2,(8,10)),(3,(5,11))))),6),9)
R = ((((((0,1),2),3),((4,(5,6)),(7,(8,9)))),10),11)
```

There are 2,048 layouts on each side. Exactly two of the 4,194,304 pairs cost 15 crossings. They differ by simultaneous reversal. The best value the rule returns in each direction is 16. At the printed optimum both directions encounter the same pair of rank sets, {2, 8, 10} and {3, 5, 11}. Their means are 20/3 and 19/3, and their medians are 8 and 5. Both statistics prefer the second block first. That choice costs five inverted pairs. Keeping the printed order costs four. The verifier enumerates every layout in both directions as well as every pair of layouts.

## Why the search covers all smaller cases

Label the right leaves in their order in a hypothetical missed optimal drawing. The left order is then a permutation p, and the right leaves carry left ranks given by its inverse. Every plane full binary tree respecting either printed order is a recursive choice of a split of a contiguous interval into two nonempty intervals.

Each leaf pair has a unique lowest common ancestor on its side. Only the flip at that vertex changes the relative order of the two leaves. With the other side fixed, the cost is therefore additive across vertices. At a global optimum, every vertex must have at most half its cross-block pairs inverted. Otherwise a single flip improves it. For an enumerated opposite order the rule can lose only if both statistics strictly prefer an incorrect orientation at some split with strictly unequal costs. A failure in both directions requires such a split on each side of the same optimal drawing.

The first verifier enumerates permutations and uses interval recursion to keep all trees meeting both necessary conditions. A base-three code records whether a rank belongs to the first child, the second child or neither. For each retained pair it tries other legal first-side orders. A lower exact cost excludes the candidate as an optimum. A heuristic cost equal to the printed cost excludes it as a missed optimum. Simultaneous reversal leaves costs and the rule invariant, so one root orientation suffices. A single leaf is immediate.

| Leaves | Permutations | Admit a left error under local optimality | Admit errors on both sides | Candidate pairs |
|---:|---:|---:|---:|---:|
| 2–7 | 5,912 | 0 | 0 | 0 |
| 8 | 40,320 | 27 | 0 | 0 |
| 9 | 362,880 | 394 | 2 | 50 |
| 10 | 3,628,800 | 8,164 | 222 | 103,320 |
| 11 | 39,916,800 | 162,296 | 4,310 | 6,250,802 |

The second verifier starts with the 185 possible ordered disjoint rank-set pairs where strict agreement is wrong on eleven leaves. It permutes each block, inserts the contiguous pair in every position among all orders of the other labels, and intersects the resulting set with its inverses. Of 3,126,372 distinct permutations, 402,496 remain before the local optimality check. Recursive generation then independently gives 4,310 permutations and 6,250,802 candidate pairs. It encodes each vertex by its set of leaf pairs and uses bit counts to compute costs. Of the candidates, 6,250,342 allow a strictly better drawing. All remaining 460 have an equal-cost drawing reached by the rule. Counts are for ordered representations, not isomorphism classes.

For an additional check on smaller sizes, any counterexample extends by adding a new root and an identical singleton sibling on both sides. The old leaves remain contiguous and their ranks shift by a constant or stay unchanged. Every internal comparison is preserved. The two singleton leaves can be placed at the same end without extra crossings. Thus a smaller failure would persist at eleven, and the twelve-leaf example extends to every larger size.

## Reproduce

Use Python 3.10 or later. The full verification also requires a GCC or Clang C++17 compiler. It compiles both programs in a temporary folder and runs up to six processes. No models, third-party packages, external data or network are involved.

```sh
python3 -B verify12.py
python3 -B verify.py
```

The first command checks the counterexample alone. The second checks all file digests, reruns the witness and both lower-bound computations, and compares counts. The twelve-leaf search is unnecessary for the proof. To rediscover the witness, compile bidirectional.cpp with C++17 and run the resulting program with arguments 12 0 6. It returns the first missed optimum with the first rank congruent to zero modulo six.

## A quadratic additive gap

**Corollary.** For every integer r ≥ 1 there is an instance on 12r leaves with optimum 15r² and rule value 16r². For every n ≥ 12 there is an n-leaf instance with gap at least ⌊n/12⌋².

Replace label i in both trees by identical rooted binary subtrees containing r new labels unique to that block. In any layout, contracting each contiguous block gives a legal layout of the original tree. A discordant pair of distinct blocks contributes r² crossings. Within-block costs are nonnegative and can all be zero by using identical internal orders on the two sides. Hence the exact minimum scales by r².

In a fixed order with zero-based ranks, a block at position j occupies ranks rj through rj+r−1. On each original child set, both the rank mean and the median undergo the same strictly increasing affine transformation x ↦ rx+(r−1)/2. For the median, an odd number of blocks places the center at the midpoint of the middle block. An even number places it halfway between the last rank of the lower central block and the first rank of the upper central block. Strict agreements and ties are therefore unchanged. Inversion costs for original splits scale by r², preserving the fallback decisions. Inside a block the fixed layout is itself legal on the matching side. The two children at every internal node there occupy disjoint rank intervals, so both statistics choose the zero-crossing order. Thus the best heuristic value in each direction scales by r² too. Use the common singleton extension to cover any remaining leaves.

There are at most n(n−1)/2 crossings in total. Together these bounds give worst-case additive error of order n² for this rule. The constructed ratio is 16/15 on multiples of 12. No upper bound on the worst-case ratio is asserted. Run `python3 -B scaling.py` to check the predicted multiplication on every original layout in each direction at r = 2, 3 and 4 with alternating within-block reversals. The argument above handles all internal orders.
