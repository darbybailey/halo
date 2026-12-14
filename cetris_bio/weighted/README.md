# When mean and median agree and both are wrong

**Darby Bailey · CETRIS-Bio · Computational note · December 13, 2026**

## Result

Consider two rooted full binary trees whose leaves correspond bijectively. A layout exchanges the two children at any subset of the internal vertices. A crossing is a pair of labels ordered differently on the two sides. Write $C$ for the smallest crossing count over all pairs of layouts.

Define the following bidirectional rule. Enumerate all layouts on one side and assign ranks starting at zero. On the other side compare the two child blocks of each internal vertex by mean rank and by median rank. For an even block use the average of the two central ranks. If both statistics strictly prefer the same block first, follow that choice. Otherwise choose the cheaper orientation by exact inversion counting. Either choice is allowed when the costs tie. Repeat with the sides exchanged. Write $H$ for the smallest cost seen in either direction.

A 51-leaf instance has $C=154$ and $H=174$. Its ratio $87/77$ exceeds $9/8$. A different example exceeds $1.13$. Let $E_n$ be the largest $H-C$ over all such pairs with $n$ leaves. The limit $L=\lim_{n\to\infty} E_n/n^2$ exists. The certificates and the substitution argument below give

$$
\frac{955473}{75423590}\le L\le\frac14.
$$

In particular, for every sufficiently large $n$ there is an example with **more than $n^2/79$ extra crossings**. These are lower bounds on worst cases. The exact limiting value and the supremal ratio are not determined here. We make no claim of priority or of external peer review.

## Finite certificates

Each row in [bounds.json](bounds.json) gives two small trees on labels 0 through 11, twelve positive integer weights, the optimum and both directional minima. Interpret label $i$ as a block of $w_i$ matched leaves. Use the same rooted binary subtree inside its two copies. Shapes inside the blocks do not affect the values.

| Example | Leaves | Exact | First direction | Second direction | Extra |
|---|---:|---:|---:|---:|---:|
| Short ratio | 51 | 154 | 174 | 174 | 20 |
| Short additive | 56 | 319 | 351 | 351 | 32 |
| Larger ratio | 5,452 | 1,385,574 | 1,569,422 | 1,569,422 | 183,848 |
| Nested construction | 9,212 | 8,510,965 | 9,466,438 | 9,466,438 | 955,473 |

The short ratio example is given explicitly below. The weights follow numerical label order.

```text
A = ((((0,((1,4),7)),(((2,8),10),(3,(5,11)))),6),9)
B = ((((0,((1,2),3)),(((4,5),6),(7,(8,9)))),10),11)
w = (2,16,5,4,2,3,4,3,2,5,3,2)
```

Every matched block is contiguous in every legal layout. An inversion between distinct blocks $i,j$ contributes $w_iw_j$. Inside a block, the exact optimum is zero. For a fixed layout on the opposite side, corresponding children in the matching subtree occupy disjoint ordered intervals. Both statistics therefore select the unique order giving zero internal inversions. This proves that the weighted calculation represents the expanded trees exactly.

The rank statistics must include every unit leaf. If block $i$ starts at rank $r_i$, it contributes $w_i(2r_i+w_i-1)/2$ to the rank sum. Medians are the central order statistics of the union of the occupied rank intervals, preserving the numerical distances across gaps without counting unoccupied ranks as members. A median of block midpoints with unit weight would in general give a different rule.

Each pair of leaves is separated at exactly one vertex, its lowest common ancestor. With the opposite order fixed, each vertex alone controls the corresponding pair decisions. The two child orders cost $d$ and $ab-d$, where $a,b$ are the child sizes and $d$ counts cross-child pairs inverted in the printed order. The sum of the local minima gives the exact response. The sum of the rule's chosen costs gives its response. The verifier tries all 2,048 block orders on each fixed side.

## Substitution and the limiting gap

Fix any weighted template with at least two blocks, $N=\sum_i w_i$, $S=\sum_i w_i^2$, gap $g=H-C$. Let depth zero be a single matched leaf. To form depth $d$, put the depth-$(d-1)$ pair inside each template position $i$ and uniformly expand every leaf of that inner pair into $w_i$ identically matched leaves. This makes $N^d$ leaves. The inner pair may itself have crossings.

Uniform expansion by $r$ takes rank $j$ to the interval from $rj$ through $rj+r-1$. Both the rank mean and median on any union of these intervals transform by $x\mapsto rx+(r-1)/2$. For the median, an odd number of old ranks uses the center of the middle interval. An even number uses the midpoint between the two central intervals. The transformation preserves strict preferences and ties. Each original pair costs $r^2$ times as much if inverted. A common translation of ranks inside a contiguous block also changes no decisions.

Contract the top-level blocks. Their ranks and the costs between them depend only on their sizes and relative order. The choice of the layout within any fixed block is independent of every other block. Thus the top-level optimization and the internal optimizations separate, both for the exact solution and for each of the two directed searches. In particular the fixed-side choices needed to attain all internal minima can be made simultaneously.

For any of the three costs, with template value $V$ and depth value $V_d$,

$$
V_0=0,\qquad V_d=N^{2d-2}V+S V_{d-1}.
$$

All three values acquire the same positive factor, so the minimum of the two directional values does too. Subtract the exact value and sum the geometric series to obtain

$$
\frac{H_d-C_d}{N^{2d}}
=\frac{g}{N^2-S}\left(1-\left(\frac{S}{N^2}\right)^d\right).
$$

For the 56-leaf example, $S=352$, so its limiting coefficient is $32/(56^2-352)=1/87$. For the 9,212-leaf example, $S=9,437,354$ and $g=955,473$. This gives $955,473/75,423,590>1/79$.

To prove convergence for every size, fix $k$ and uniformly expand an extremal $k$-leaf example by $\lfloor n/k\rfloor$. Add any remaining matched leaves one by one as new singleton siblings of the entire previous pair at the root. Their ranks are at an extreme. They can contribute zero crossings, and the rule always places each on the matching side. All old ranks change by at most a common translation at each addition. Thus

$$
E_n\ge\lfloor n/k\rfloor^2 E_k.
$$

Taking the lower limit after division by $n^2$ and then the supremum over $k$ proves $L=\sup_k E_k/k^2$. Applying the nested construction to every weighted template and also allowing all unit weights gives the equivalent characterization

$$
L=\sup_{\text{weighted templates}}\frac{H-C}{N^2-S}
 =\sup_{k\ge2}\frac{E_k}{k(k-1)}.
$$

For the equality, the nested construction bounds every displayed quotient above by $L$. Unit weights include every unweighted example, and $E_k/[k(k-1)]\ge E_k/k^2$.

## Universal upper bounds

Fix the opposite order in a globally optimal pair. If the rule follows a strict median comparison, at least half the ranks in the earlier child are at most its median and at least half in the later child are at least its median. Thus at least $ab/4$ pairs are concordant. If the chosen orientation is worse, its cost is at most $3ab/4$ while the better orientation costs at least $ab/4$. The local excess is at most $ab/2$, and the local cost is at most three times optimal. All exact fallback decisions satisfy both inequalities as well.

Sum over vertices using $\sum ab=\binom n2$. The rule considers this fixed order, so $H-C\le n(n-1)/4$ and $H\le3C$. In particular a zero optimum remains zero. This also supplies boundedness in the convergence argument. Since $H/C$ is preserved by uniform expansion and singleton extension for $C>0$, the maximum positive-optimum ratio likewise converges to its supremum.

## Reproduce

Use standard Python 3.10 or later with assertions enabled. No network, GPU, optimizer or model is required.

```sh
python3 -B verify.py
```

[proof.py](proof.py) computes the two directional values with exact integer arithmetic, then independently checks the optimum by evaluating weighted disagreement on all 4,194,304 pairs of block orders per certificate. [expanded.py](expanded.py) checks the two smaller examples using individual matched leaves, reversing selected blocks internally and recomputing medians directly. [verify.py](verify.py) also checks the recurrence against its closed form for depths one through eight. The proof above covers all depths. The search that proposed these examples was heuristic. All numerical claims depend only on the displayed definitions and the finite certificates.
