# A fixed twelve-leaf counterexample, tested from both directions

The two rule minima are 16 while the exact minimum is 15. This tests one instance. No biological claim, architecture selection, or new training on this example. Frozen base, original step 288, and all three prior fits of each of the two cells prespecified for Atlas98. Report every model, direction, input representation and seed. F18-10 was selected for sign inputs and F18-11 for rank inputs before seeing Atlas98 results.

First, sweep all 2,048 orders of the fixed tree, retaining the printed orientation on the other tree as the input. Score the cheapest candidate, hits among the two opposite orders permitting cost 15, and the proportion of one-sided best responses. Report best candidate costs separately from raw predictions.

Second, at the printed globally optimal opposite order, vary every one of the 2,048 possible input presentations of the tree being oriented. Presentation zero reuses the first prediction in the sweep. Count how often each arm recovers cost 15, the excess inversions and the decision on the misleading 3 by 3 split. Group by the number of flips required. A keep-only shortcut solves the printed presentation. There are no ties at the optimum. These are dependent perturbations of a single example, never independent graphs or additional evidence on the primary endpoint. Do not pool trials across populations.

Two prompt representations per order and decoding seeds 42, 43 and 44. A separate CPU scorer verifies the candidate orders. Published claims describe only this example and these presentations. No choice among answers by looking at the reference target at inference time.
