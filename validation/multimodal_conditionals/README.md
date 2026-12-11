# Two-mode conditionals: the candidate objectives at the stalled fits (issue #404)

**Stage A, a measurement for a decision.** Where a subject's conditional distribution of its random
effects has two modes, every objective anchored at a mode (`LaplaceContinuous`, and
`AdaptiveGaussHermiteContinuous` under either grid anchor) changes where the kept mode switches
from one branch to the other. Issue #392's rule keeps the lower joint objective. The surface also
meets a wall where a branch ends at a fold. The default `rtr` then stalls beside the switch. Three
fits of the hidden-chain studies stall this way: #385's seed 2 and #386's seeds 2 and 4
(`validation/hidden_markov_likelihoods/README.md`).

This study reruns those three fits with their studies' settings and slices each population
objective through its stall point. The slice runs along the negative gradient of the declared
objective, in the chart of the free fixed coordinates, the free residual log coordinates and
Omega's log-Cholesky entries. A subject's term is computed five ways:

- **declared**: the study's own objective. Its mode searches are warm-started outward from the
  stall point, as an optimizer walks, and also run cold at every point.
- **reference**: a brute-force trapezoid rule over `±8` prior standard deviations in the
  prior-whitened coordinates `w`. It reads no mode.
- **prior grid** (`n x n`): the Gauss-Hermite rule of the prior, with nodes fixed in `w`. This is
  the first candidate. It reads no mode, so it cannot jump, and its cost is its node count.
- **two-mode AGQ**: a five-node prior-floored grid at each local minimum of the joint objective,
  combined by the balance heuristic. This is the second candidate. It can still change where a
  mode appears or vanishes.
- **one-mode AGQ**: the same grid at the lowest mode alone, which is what #392's lower mode gives.

The candidates here are value-only prototypes, not production code. The owner chooses from these
results which, if either, is built (Stage B).

`just on-demand multimodal-conditional-slices` regenerates it. The example
`crates/mantra-fit/examples/multimodal_conditional_slices.rs` writes
`reports/multimodal_conditional_slices.json`, and
`validation/scripts/render_multimodal_conditional_slices.py` renders every table below from it
(`--check` fails when the page and the report disagree).

<!-- slices_settings:start -->
<!-- slices_settings:end -->

## The stalled fits

<!-- slices_fits:start -->
<!-- slices_fits:end -->

## Accuracy at the stall points

Each subject's term under each integral, minus the reference, for every subject of the data set.

<!-- slices_accuracy:start -->
<!-- slices_accuracy:end -->

The reference's own step, checked on the subjects the fits name:

<!-- slices_reference:start -->
<!-- slices_reference:end -->

## Smoothness along the slices

<!-- slices_smoothness:start -->
<!-- slices_smoothness:end -->

## Cost

The wall time of one population evaluation at the stall point, on the threads stated above.

<!-- slices_cost:start -->
<!-- slices_cost:end -->

## Figures

<!-- slices_figures:start -->
<!-- slices_figures:end -->

## Finding

Pending the run.
