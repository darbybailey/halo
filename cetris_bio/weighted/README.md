# When mean and median agree and both are wrong

**Darby Bailey · CETRIS-Bio · Computational note · December 13, 2026**

## Result

Consider two rooted full binary trees whose leaves correspond bijectively. A layout exchanges the two children at any subset of the internal vertices. A crossing is a pair of labels ordered differently on the two sides. Write $C$ for the smallest crossing count over all pairs of layouts.

Define the following bidirectional rule. Enumerate all layouts on one side and assign ranks starting at zero. On the other side compare the two child blocks of each internal vertex by mean rank and by median rank. For an even block use the average of the two central ranks. If both statistics strictly prefer the same block first, follow that choice. Otherwise choose the cheaper orientation by exact inversion counting. Either choice is allowed when the costs tie. Repeat with the sides exchanged. Write $H$ for the smallest cost seen in either direction.

A 51-leaf instance has $C=154$ and $H=174$. Its ratio $87/77$ exceeds $9/8$. A 16,250-leaf example has ratio $21979/19069$, or 1.152604 to six decimal places. Let $E_n$ be the largest $H-C$ over all such pairs with $n$ leaves. The limit $L=\lim_{n\to\infty} E_n/n^2$ exists. The certificates and the substitution argument below give

$$
\frac{1912568}{132363339}\le L\le\tfrac32-2\log 2.
$$

In particular, for every sufficiently large $n$ there is an example with **more than $n^2/70$ extra crossings**. The lower bounds describe worst cases. The exact limiting value and the supremal ratio are not determined here. We make no claim of priority or of external peer review.

## Finite certificates

Each row in [bounds.json](bounds.json) gives two small trees on $m$ labels starting at zero, one positive integer weight per label, the optimum and both directional minima. Interpret label $i$ as a block of $w_i$ matched leaves. Use the same rooted binary subtree inside its two copies. Shapes inside the blocks do not affect the values.

| Example | Leaves | Exact | First direction | Second direction | Extra |
|---|---:|---:|---:|---:|---:|
| Short ratio | 51 | 154 | 174 | 174 | 20 |
| Short additive | 56 | 319 | 351 | 351 | 32 |
| Nine blocks | 80 | 532 | 607 | 607 | 75 |
| Ten blocks | 93 | 282 | 324 | 324 | 42 |
| Larger ratio | 16,250 | 6,254,632 | 7,209,112 | 7,209,112 | 954,480 |
| Nested construction | 17,797 | 25,871,265 | 29,696,401 | 29,696,401 | 3,825,136 |

The short ratio example is given explicitly below. The weights follow numerical label order.

```text
A = ((((0,((1,4),7)),(((2,8),10),(3,(5,11)))),6),9)
B = ((((0,((1,2),3)),(((4,5),6),(7,(8,9)))),10),11)
w = (2,16,5,4,2,3,4,3,2,5,3,2)
```

Every matched block is contiguous in every legal layout. An inversion between distinct blocks $i,j$ contributes $w_iw_j$. Inside a block, the exact optimum is zero. For a fixed layout on the opposite side, corresponding children in the matching subtree occupy disjoint ordered intervals. Both statistics therefore select the unique order giving zero internal inversions. This proves that the weighted calculation represents the expanded trees exactly.

The rank statistics must include every unit leaf. If block $i$ starts at rank $r_i$, it contributes $w_i(2r_i+w_i-1)/2$ to the rank sum. Medians are the central order statistics of the union of the occupied rank intervals, preserving the numerical distances across gaps without counting unoccupied ranks as members. A median of block midpoints with unit weight would in general give a different rule.

Each pair of leaves is separated at exactly one vertex, its lowest common ancestor. With the opposite order fixed, each vertex alone controls the corresponding pair decisions. The two child orders cost $d$ and $ab-d$, where $a,b$ are the child sizes and $d$ counts cross-child pairs inverted in the printed order. The sum of the local minima gives the exact response. The sum of the rule's chosen costs gives its response. The verifier tries all $2^{m-1}$ block orders on each fixed side.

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

For the 56-leaf example, $S=352$, so its limiting coefficient is $32/(56^2-352)=1/87$. For the 17,797-leaf example, $S=52006531$ and $g=3825136$. This gives $1912568/132363339>1/70$.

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

Take an optimal pair and fix one of its orders. At any vertex an exact decision incurs no excess. Suppose instead that the rule puts child $A$ before child $B$ by strict agreement, and this is wrong. Let $a,b$ be their sizes, $s=a+b$, and $c$ the fraction of cross-child pairs having the $A$ rank smaller. The chosen orientation costs $ab(1-c)$ and the optimal orientation costs $abc$. The excess is $ab\delta$, where $\delta=1-2c>0$.

### A prefix bound from the median

In any initial segment of the opposite order let $p$ and $q$ be the proportions of $A$ and $B$ already seen. Because the median of $A$ is strictly smaller than the median of $B$, a cut between them has at least half of $A$ on its left and at least half of $B$ on its right. In particular $c\ge 1/4$. More strongly, every initial segment satisfies

$$
c\ge \tfrac14+\tfrac12(p-q).
$$

Indeed the segment itself accounts for a fraction $p(1-q)$ of concordant pairs among all cross-child pairs. When $p\ge1/2\ge q$, this exceeds or equals the claimed bound by $(p-1/2)(1/2-q)$. When $p<1/2$, count also the $A$ leaves after the segment but before the cut paired with $B$ leaves after that cut. This adds at least $(1/2-p)/2$, leaving a surplus $q(1/2-p)$. When $q>1/2$, use the $A$ leaves before the cut paired with the additional $B$ leaves through the end of the segment. This adds at least $(q-1/2)/2$, leaving a surplus $(1-p)(q-1/2)$. These cases exhaust the possibilities.

### The mean constraint

Delete the $n-s$ outside ranks, preserving order and compressing ranks. The compressed mean of $B$ minus that of $A$ is $s(c-1/2)$, since the sum of compressed $B$ ranks is $\binom b2+abc$ and that of $A$ is $\binom a2+ab(1-c)$. Restoring any outside rank changes that difference by $p-q$ for the segment just before it. The prefix bound gives $p-q\le2c-1/2=1/2-\delta$. Strict agreement requires a positive final difference. Hence

$$
0<-\frac{s\delta}2+(n-s)\left(\frac12-\delta\right),
\qquad
\delta< f(s/n),\qquad f(x)=\frac{1-x}{2-x}.
$$

The root cannot be wrong. The weaker bound $c\ge1/4$ gives a local cost ratio of at most three. Summing costs over all vertices yields $H\le 3C$, including $C=0$.

### Sum over the tree

For every integer $k\ge0$, summing over internal vertices gives

$$
\sum ab\,s^k\ge\frac{n^{k+2}-n}{k+2}.
$$

Compare coefficients of $a^{j+1}b^{k-j+1}$ for $0\le j\le k$ in $(k+2)ab(a+b)^k\ge (a+b)^{k+2}-a^{k+2}-b^{k+2}$. The comparison reduces to $(j+1)(k+1-j)\ge k+1$. The right side telescopes over the tree. Equality holds for $k=0$.

Expand $f(x)=1-\sum_{k\ge0}x^k/2^{k+1}$, uniformly for $0\le x\le1$. The moment inequalities give $\sum ab(s/n)^k\ge n^2\int_{1/n}^1 t^{k+1}\,dt$. Use equality for the initial constant and the lower bounds for the subtracted terms. Apply this to a tree attaining $E_n$. The rule tests the chosen optimal opposite order, giving for $n\ge2$

$$
E_n\le\sum ab\, f(s/n)
\le n^2\int_{1/n}^1 t f(t)\,dt
< n^2\left(\tfrac32-2\log 2\right).
$$

The logarithm is natural. The factor is approximately 0.113705639. This supplies boundedness in the convergence argument. Since uniform expansion and singleton extension preserve $H/C$ for positive optimum, the maximum ratio at size $n$ likewise converges to its supremum.

### How close can one decision get?

At one vertex the function $f$ is sharp in the limit. Fix $0<x<1$ and choose $0<q<f(x)$ rational. Use child sizes $a,b$ of equal size, with $s/n$ approaching $x$. In increasing order list the first fraction $q$ of $B$, the first fraction $p$ of $A$, all outsiders, the remaining $B$, and then the remaining $A$. Choose rational $p$ just above $1/2$ and take common multiples for the sizes.

Both medians prefer $A$ first, while $c=p(1-q)$ and $\delta=1-2p(1-q)$. As $p$ decreases to $1/2$, $\delta$ tends to $q$. The mean of $B$ minus the mean of $A$, divided by $n$, approaches

$$
-xq/2+(1-x)(1/2-q)=\big[1-x-(2-x)q\big]/2>0.
$$

Thus for sufficiently close parameters the strict mean decision is also wrong. Letting $q$ increase to $f(x)$ proves sharpness for the local excess divided by $ab$. Any such arrangement is realizable at a vertex for a fixed opposite order, by using two child subtrees and placing the other leaves outside that vertex.

The tree sum envelope is separately sharp if only the child sizes are used. On the comb with splits $1$ versus $s-1$ for all $2\le s\le n$, dividing the envelope by $n^2$ gives a Riemann sum converging to $\int_0^1 t f(t)\,dt$. These two observations do not show simultaneous attainability. One opposite order would have to realize many bad decisions, and every competing order in both directions would still need to do badly.

### Directed searches and the ratio

Write $D_1,D_2$ for the two directed minima. The supremum of $H/C$ for $C>0$ equals the supremum of $(D_1+D_2)/(2C)$. One inequality follows from minimum versus average. For the other, join a pair and its left-right exchange as siblings at new roots on the two sides, using separate leaf labels. Aligning the two copies costs zero at the root and the rule does so for any fixed order. Within each copy the outside ranks cause at most a translation. The joined pair has exact cost $2C$ and both directed costs $D_1+D_2$.

### What the second direction can repair

The [two directional examples](directional.json) illustrate why the minimum over directions matters. Here $D_1$ enumerates every order on the left and applies the rule on the right, while $D_2$ reverses those roles.

| Leaves | Exact | $D_1$ | $D_2$ | $D_1-C$ |
|---|---:|---:|---:|---:|
| 9,591 | 5,444,172 | 6,732,882 | 5,444,172 | 1,288,710 |
| 9,567 | 6,600,247 | 8,103,679 | 6,600,247 | 1,503,432 |

The first example has $D_1/C=41561/33606$, a loss above 23.67%. In the second example, the substitution formula for $D_1-C$ gives a limiting coefficient of $375858/18496175>1/50$. Uniform expansion and padding again extend this to all sufficiently large sizes. In both examples $D_2=C$ at every depth, so neither gives any positive lower bound for $H-C$. This separates a failure from searching just one direction from a failure that survives both searches.

## Related work and scope

Venkatachalam, Apple, St. John and Gusfield study fixed-side optimization and other tanglegram algorithms in [Untangling tanglegrams](https://doi.org/10.1109/TCBB.2010.57). Theorem 7 in their [earlier manuscript](https://stjohn.github.io/research/isbra-tanglegrams-revised.pdf) uses repeated leaf replacement to exhibit quadratic error for a seesaw method. The result here concerns exhaustive fixed-side enumeration combined with the stated strict agreement and fallback rule. The median convention and the two directions matter. The [extremal crossing number problem](https://doi.org/10.37236/12194) maximizes the optimum itself. Our quantity measures excess over that optimum.

## Reproduce

Use standard Python 3.10 or later with assertions enabled. No network, GPU, optimizer or model is required.

```sh
python3 -B verify.py
```

[proof.py](proof.py) computes the two directional values with exact integer arithmetic, then independently checks the optimum by evaluating weighted disagreement on all $4^{m-1}$ pairs of block orders per certificate. [expanded.py](expanded.py) checks all four smaller examples using individual matched leaves, reversing selected blocks internally and recomputing medians directly. [verify.py](verify.py) also checks the recurrence against its closed form for depths one through eight. The proof above covers all depths. The search that proposed these examples was heuristic. All numerical claims depend only on the displayed definitions and the finite certificates.

[upper.py](upper.py) checks the prefix and mean identities on every ordered pair of nonempty disjoint rank subsets with strictly increasing medians through 12 ranks. It also checks the moment coefficients through degree 99, the shape envelope through 46 leaves and the stated numerical value of the analytic upper bound. These finite checks complement the proof.
