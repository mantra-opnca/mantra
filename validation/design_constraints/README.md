# Design space constraints (issue #49)

A design's samples are declared roles: **fixed** (stays), **movable** (moves), **optional** (moves and
may be left out: a discrete decision, never inferred from a missing value). Each movable sample has
open feasibility windows (one, or a disjoint union searched as branches) inside the open horizon,
consecutive samples of an endpoint keep a strict minimum spacing, and a group's sample count, the
samples' costs and a budget are hard constraints. A sample landing on another record's time needs a
declared order. A clinical grid makes the exact design's times a discrete search around the
continuous optimum. Nothing is a penalty: an infeasible trial is refused.

The search runs per branch (which optional samples are taken, which window each multi-window sample
is in) on a product chart: an ordered simplex on the slack times of each run of movable samples
between fixed ones (spacing to a fixed neighbour as a gap floor), a windowed sequential-logit chart
(`mantra_manifolds::WindowedSequencePoint`, exact Jacobian and curvature, its kink set reported) where a
window is tighter than the run, and `rtr_core` with the charts' exact curvature. Because the windows
and horizon are open, a design the criterion presses against a constraint is a **supremum**: approached,
reported active and pressed, never attained.

## Independent oracle

`validation/scripts/design_constraints_oracle.py` optimizes the same D-criterion on the same
first-order Fisher-Rao information (the sympy oracle of `design_information`) with scipy SLSQP over the
plain times, the windows as closed bounds and the spacing as linear inequalities, every discrete choice
(optional samples under the budget, the window of a disjoint pair) enumerated, and the grid by
exhaustive enumeration. The scenarios are `validation/scripts/design_constraints_scenarios.json`: the
oral combined-error model, one template subject at group size 24, four samples (five with an optional
one) in `(0, 24)` h; its unconstrained optimum is `(0.224, 2.756, 7.391, 17.094)`.

<!-- scenarios:start -->
| scenario | constraints | branches searched | selected branch | selected times (h) | oracle value | oracle - mantra | times: max abs. difference | pressed constraints |
|---|---|---|---|---|---:|---:|---:|---|
| `windows` | one window per sample, three of them pressed | `all` | `all` | s1 0.4000, s2 2.8371, s3 7.0000, s4 14.0000 | 44.136920 | 2.4e-9 | 9.8e-9 | `window_start:s1`, `window_end:s3`, `window_end:s4` |
| `spacing` | minimum spacing 4 h | `all` | `all` | s1 0.2037, s2 4.2037, s3 8.6529, s4 17.0371 | 44.245007 | 4.2e-9 | 1.6e-8 | `spacing:s1..s2` |
| `fixed` | s2 fixed at 2 h | `all` | `all` | s1 0.2143, s2 2.0000, s3 6.7619, s4 17.1011 | 44.489116 | -7.1e-15 | 6.1e-9 | none |
| `optional_over_budget` | optional s5, budget 100 (24 x 4 samples = 96 fits; 5 = 120 does not) | `all` (infeasible), `-s5` | `-s5` | s1 0.2240, s2 2.7563, s3 7.3907, s4 17.0936 | 44.745942 | -1.4e-14 | 8.0e-8 | none |
| `optional_within_budget` | optional s5, budget 130 (all five fit) | `all`, `-s5` | `all` | s1 0.2221, s2 2.3744, s3 4.2632, s4 14.3834, s5 17.5730 | 47.992411 | 0 | 1.5e-7 | none |
| `disjoint_windows` | s4 in (10, 13) or (20, 23) | `s4@w1`, `s4@w2` | `s4@w2` | s1 0.2222, s2 2.8183, s3 7.8117, s4 20.0000 | 44.403501 | 3.8e-9 | 1.8e-8 | `window_start:s4` |
| `grid` | clinical grid of 14 times | `all` | `all` | s1 0.2500, s2 3.0000, s3 8.0000, s4 16.0000 | 44.648666 | 7.1e-15 | 0 | none |
<!-- scenarios:end -->

![constrained optima](assets/constrained_optima.png)

Where the oracle's optimum is on a closed window edge mantra's design approaches it from inside, and
its value falls short by the approach's remainder; the pressed constraints are exactly the ones the
oracle's optimum lies on. The grid stage starts from the nearest grid design and searches each time's
neighbouring grid points while the criterion improves:

<!-- grid:start -->
|  | value |
|---|---:|
| continuous optimum | 44.745942 |
| nearest grid design | 44.648666 |
| grid stage (15 evaluations) | 44.648666 |
| exhaustive grid optimum (1001 combinations, oracle) | 44.648666 |
<!-- grid:end -->

## Adversarial feasibility

`crates/mantra-design/tests/sampling_constraints.rs` (every commit) holds the boundaries open: a design on a
window edge, at exactly the minimum spacing, out of order, or on a dose's time without a declared order is
infeasible by name; a fixed sample cannot move; a budget the optional sample does not fit selects the branch
without it and lists every removed record; a count limit prunes branches; disjoint windows are branches; a
resized group is materialized with cloned subjects and every record's lineage; every emitted exact design
compiles. Every refusal of the request's design space is the edit alone.

## Reproduce

```sh
just design-constraints     # oracle, release CLI runs, figure; README via render_design_constraints.py
cargo test -p mantra-design --test sampling_constraints
cargo test -p mantra-manifolds --lib windowed_sequence
```
