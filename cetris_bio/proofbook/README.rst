What the trees remember
=======================

CETRIS-Bio • Darby Bailey and AI collaborators • 14 December 2026

A pair of trees on 25 matched leaves can force 126 crossings. Can any pair
force 127? This notebook gives one way to check both halves of that
question, for every size from 3 through 32.

We computed the minimum for one pair at each size, counted every optimal
layout and reproduced matching upper bounds using the
`frontier algorithm by sturdy4days <https://github.com/sturdy4days/left-to-solve-biology/blob/c96c384de50a84c4491c3eed62c7f916df74f441/evidence/tanglegram-maximum-crossing-number/sturdy4days-16/README.md>`_.
The upper bounds depend on the correctness of that argument and program.
The computations are open for review. We claim no priority for these values
or official acceptance by `Left to Solve Biology <https://lefttosolve.com/biology/p/tanglegram-maximum-crossing-number>`_.
The general problem remains open.

Open ``index.html`` locally or use the
`interactive edition <https://huggingface.co/spaces/darbybailey/cetris-bio-report>`_.
Try changing 126 to 127 in a copy. Its SHA-256 digest changes.
A drawing with 126 crossings refutes the revised claim even if someone
recomputes the digest.

Check the files
~~~~~~~~~~~~~~~

From ``cetris_bio/proofbook`` with Python 3.10 or newer, run these commands.
Keep assertions enabled. The standard library suffices for the first check.

.. code-block:: sh

   python3 -IB verify.py 5dd54ad4c0b377fe0c7da8e1ab091535419adb4be44f0eb70b7dec15652d120c
   shasum -a 256 -c SHA256SUMS

The Python check recomputes the minima and optimal layout counts. It
compares them with ``enumeration.json`` and checks each log against the
digest, final bound, cutoff and state count in ``evidence.json``.
Compare the manifest with a trusted revision to check provenance.
The upper-bound search itself must be rerun separately.

What the table measures
~~~~~~~~~~~~~~~~~~~~~~~

A tanglegram has two rooted binary trees with the same leaf labels.
Each internal node lets us swap the two children. We draw the matching
across the gap between the trees. Every pair of labels in opposite order
contributes one crossing. The crossing number is the minimum for a fixed
pair of trees. Write γ(n) for the largest such minimum on n matched leaves.

The third column counts optimal pairs of orders, including simultaneous
reversal. Each row gives an unconditional lower bound by the exhibited
pair and a computational upper bound subject to the frontier argument.
The source column links the input or prior work. For sizes up to 20 we
used our archive, restrictions of larger trees or the reconstruction below.
A background link gives context where we have no specific earlier example.

.. list-table::
   :header-rows: 1

   * - Leaves
     - Minimum
     - Optimal layouts
     - Input or context
   * - 3
     - 0
     - 2
     - `restriction from 8 · background <https://doi.org/10.37236/12194>`__
   * - 4
     - 1
     - 4
     - `restriction from 8 · background <https://doi.org/10.37236/12194>`__
   * - 5
     - 2
     - 8
     - `restriction from 8 · background <https://doi.org/10.37236/12194>`__
   * - 6
     - 4
     - 16
     - `restriction from 8 · background <https://doi.org/10.37236/12194>`__
   * - 7
     - 5
     - 12
     - `restriction from 9 · prior #110 <https://github.com/lefttosolve-bio/left-to-solve-biology/pull/110>`__
   * - 8
     - 9
     - 32
     - `archive · background <https://doi.org/10.37236/12194>`__
   * - 9
     - 11
     - 16
     - `archive · prior #43 <https://github.com/lefttosolve-bio/left-to-solve-biology/pull/43>`__
   * - 10
     - 15
     - 128
     - `archive · prior #48 <https://github.com/lefttosolve-bio/left-to-solve-biology/pull/48>`__
   * - 11
     - 18
     - 96
     - `archive · background <https://doi.org/10.37236/12194>`__
   * - 12
     - 24
     - 160
     - `archive · prior #11 <https://github.com/lefttosolve-bio/left-to-solve-biology/pull/11>`__
   * - 13
     - 27
     - 136
     - `archive · prior #310 <https://github.com/lefttosolve-bio/left-to-solve-biology/pull/310>`__
   * - 14
     - 34
     - 384
     - `archive · prior #15 <https://github.com/lefttosolve-bio/left-to-solve-biology/pull/15>`__
   * - 15
     - 39
     - 64
     - `restriction from 19 · prior #310 <https://github.com/lefttosolve-bio/left-to-solve-biology/pull/310>`__
   * - 16
     - 48
     - 1,024
     - `archive · prior #16 <https://github.com/lefttosolve-bio/left-to-solve-biology/pull/16>`__
   * - 17
     - 52
     - 1,952
     - `split profile reconstruction · prior #310 <https://github.com/lefttosolve-bio/left-to-solve-biology/pull/310>`__
   * - 18
     - 62
     - 6,144
     - `restriction from 19 · prior #95 <https://github.com/lefttosolve-bio/left-to-solve-biology/pull/95>`__
   * - 19
     - 67
     - 4,608
     - `archive · prior #130 <https://github.com/lefttosolve-bio/left-to-solve-biology/pull/130>`__
   * - 20
     - 78
     - 3,072
     - `archive · prior #52 <https://github.com/lefttosolve-bio/left-to-solve-biology/pull/52>`__
   * - 21
     - 85
     - 2,816
     - `Darby Bailey #256 <https://github.com/lefttosolve-bio/left-to-solve-biology/pull/256>`__
   * - 22
     - 95
     - 15,872
     - `pankajarm #320 <https://github.com/lefttosolve-bio/left-to-solve-biology/pull/320>`__
   * - 23
     - 102
     - 12,352
     - `TheBeems #335 <https://github.com/lefttosolve-bio/left-to-solve-biology/pull/335>`__
   * - 24
     - 118
     - 32,768
     - `Darby Bailey #256 <https://github.com/lefttosolve-bio/left-to-solve-biology/pull/256>`__
   * - 25
     - 126
     - 9,216
     - `Darby Bailey #256 <https://github.com/lefttosolve-bio/left-to-solve-biology/pull/256>`__
   * - 26
     - 137
     - 23,040
     - `TheBeems #394 <https://github.com/lefttosolve-bio/left-to-solve-biology/pull/394>`__
   * - 27
     - 150
     - 57,344
     - `pankajarm #321 <https://github.com/lefttosolve-bio/left-to-solve-biology/pull/321>`__
   * - 28
     - 163
     - 63,488
     - `sturdy4days #546 <https://github.com/lefttosolve-bio/left-to-solve-biology/pull/546>`__
   * - 29
     - 172
     - 97,792
     - `keiichisince1986-bot #439 <https://github.com/lefttosolve-bio/left-to-solve-biology/pull/439>`__
   * - 30
     - 189
     - 86,016
     - `TheBeems #394 <https://github.com/lefttosolve-bio/left-to-solve-biology/pull/394>`__
   * - 31
     - 199
     - 104,704
     - `pankajarm #319 <https://github.com/lefttosolve-bio/left-to-solve-biology/pull/319>`__
   * - 32
     - 220
     - 262,144
     - `jeremyfo #16 <https://github.com/lefttosolve-bio/left-to-solve-biology/pull/16>`__

How to check one pair
~~~~~~~~~~~~~~~~~~~~~

For every pair of labels, only their lowest common ancestor in each
tree can change their relative order. Give a comparison sign +1 when
the printed orders agree and −1 otherwise. Add the signs sharing
ancestors i and j into a weight W(i,j). Let x(i) and y(j) be the signs
of the corresponding branch orientations. The signed agreement is
S = ∑ W(i,j)x(i)y(j). With N = n(n−1)/2, the drawing has (N−S)/2
crossings.

For each weight the minimum constant contribution is half the difference
between its number of comparisons and its absolute value. Violating its
preferred orientation costs an additional |W(i,j)|. The Python verifier
eliminates one orientation at a time. For each assignment to its remaining
neighbors it records the cheaper of its two choices, adding counts on ties.
Combining factors multiplies counts because their eliminated variables are
disjoint. This preserves the minimum and number of completions at each step.

The C++17 check computes weights from subtree intersections. It visits
left orders in Gray code order, fixing one orientation by simultaneous
reversal. For a fixed left order each right orientation independently
maximizes its signed contribution. A zero coefficient gives two optimal
choices. Restore the reversal factor of two after counting.
Across 30 pairs this visits 2,147,483,646 left orders modulo reversal.
Both methods count 785,410 optimal layout pairs in total.

.. code-block:: sh

   c++ -std=c++17 -O3 gray.cpp -o gray
   python3 -B all_orders.py > replay.json
   cmp enumeration.json replay.json

Why the upper search is different
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A single example cannot exclude a better pair. If a pair has minimum at
least b+1, its maximum signed agreement is at most N−2b−2. Conversely,
a maximum at or below that cutoff forces at least b+1 crossings.
Ruling out every such pair proves γ(n) ≤ b. For 25 leaves N = 300,
b = 126 and the cutoff is 46. At 29 and 31 leaves the corresponding
cutoffs are 60 and 65.

Follow the extraction instructions in Section 8 of the frontier algorithm
linked above. Save the unmodified code as ``front.cpp`` beside the checker.
Its SHA-256 is ``37cb3357b0225bfa6d75a4000cc2877315c331aa8b021186cf463fe3d3b5aac3``.
Use GNU C++20. Both builds use the unrestricted search with assertions.
The second disables the cache and explores both root orders.
They share the same mathematical argument.

.. code-block:: sh

   g++ -std=c++20 -O3 -DCHECK_TABLES front.cpp -o front
   g++ -std=c++20 -O3 -DCHECK_TABLES -DNO_CACHE -DBOTH_ORDERS front.cpp -o plain
   python3 -B rerun_upper.py 25
   python3 -B rerun_upper.py

The last command checks every size. The two runs visited 12,375,171 and
21,793,596 tables respectively, with zero skips and zero exceptions at
the listed cutoffs. Elapsed times differ between machines. The replay
compares state counts and results, leaving the original logs intact.

At 17 leaves we also ran ``./front 17 32``. That more permissive search
leaves candidates, as expected. We kept its output in ``possible17.log``.
Run ``python3 -B recover17.py`` with NumPy to reconstruct the example
pair of trees in this notebook from a surviving table. It has minimum 52.
The exclusion run for the upper bound uses cutoff 30.

Who supplied the other half
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

`contribution 256 by Darby Bailey <https://github.com/lefttosolve-bio/left-to-solve-biology/pull/256>`_
gave the 21-, 24- and 25-leaf pairs. Separate matching upper arguments
appear in `note on 21 by sturdy4days <https://github.com/sturdy4days/left-to-solve-biology/blob/304869e8f3ee3048172d6a5af386eaea6a454a00/notes/tanglegram-maximum-crossing-number/sturdy4days-5.md>`_,
`contribution 323 by t-choudhury <https://github.com/lefttosolve-bio/left-to-solve-biology/pull/323>`_
and `contribution 546 by sturdy4days <https://github.com/lefttosolve-bio/left-to-solve-biology/pull/546>`_.
For the common replay above we used the later program in contribution 545.

This is an open research supplement to
`the Halo experiment <https://github.com/darbybailey/halo/tree/9624717d93243e60a530867d73caa391124be0b1>`_.
The learned model addressed a fixed-side decision problem. Exact integer
algorithms produced the results in this notebook. IMR suggested directions
to explore. A shuffled control also surfaced the tanglegram connection,
so the experiment cannot attribute the results to IMR.

New verifier code is offered under `0BSD <https://spdx.org/licenses/0BSD.html>`_.
The external frontier program is by sturdy4days with Codex under
`CC BY-SA 4.0 <https://creativecommons.org/licenses/by-sa/4.0/>`_.
Its source remains with the authors. The linked examples and projects
retain their own terms.
