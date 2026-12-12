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
Each slice has 41 points over `t` in `[-0.05, 0.05]` chart units. The reference grid covers `±8` prior standard deviations with a step of `0.2`. The run made 18,281,588 observation-NLL evaluations, of which 0 failed, on 14 threads in 21 minutes.
<!-- slices_settings:end -->

## The stalled fits

<!-- slices_fits:start -->
| case | declared objective | converged | iterations | final gradient norm | subjects named | gradient norm at the stall |
|:---|---:|---:|---:|---:|---:|---:|
| expression_logits_seed_2 | AdaptiveGaussHermiteContinuous | no | 61 | 2.6e-02 | s137 | 6.87e-01 |
| shared_chain_seed_2 | LaplaceContinuous | no | 120 | 5.8e+01 | s009, s013, s030, s047, s056, s071, s096, s104 | 4.31e+02 |
| shared_chain_seed_4 | LaplaceContinuous | no | 120 | 1.4e+06 | s030 | 8.28e+01 |
<!-- slices_fits:end -->

## Accuracy at the stall points

Each subject's term under each integral, minus the reference, for every subject of the data set.

<!-- slices_accuracy:start -->
| case | integral | median error (nats) | largest error | over 0.01 nats | largest, named subjects | population sum of errors |
|:---|---:|---:|---:|---:|---:|---:|
| expression_logits_seed_2 | declared objective | 8.2e-04 | 6.1e-02 | 18 of 200 | 2.1e-02 | +0.357 |
| expression_logits_seed_2 | one-mode AGQ (5, floored) | 5.0e-04 | 8.9e-02 | 12 of 200 | 4.8e-03 | +0.377 |
| expression_logits_seed_2 | two-mode AGQ (5, floored) | 5.0e-04 | 5.4e-02 | 12 of 200 | 1.2e-03 | +0.276 |
| expression_logits_seed_2 | prior grid (10 x 10) | 4.5e-04 | 1.7e-02 | 1 of 200 | 1.4e-03 | -0.020 |
| expression_logits_seed_2 | prior grid (20 x 20) | 2.2e-06 | 9.7e-04 | 0 of 200 | 1.0e-05 | -0.002 |
| expression_logits_seed_2 | prior grid (30 x 30) | 2.4e-08 | 3.9e-05 | 0 of 200 | 1.8e-06 | -0.000 |
| expression_logits_seed_2 | prior grid (50 x 50) | 1.0e-11 | 1.5e-07 | 0 of 200 | 1.7e-09 | +0.000 |
| shared_chain_seed_2 | declared objective | 7.7e-02 | 1.1e+01 | 108 of 120 | 1.1e+01 | +24.326 |
| shared_chain_seed_2 | one-mode AGQ (5, floored) | 5.6e-02 | 6.8e-01 | 106 of 120 | 6.8e-01 | +0.728 |
| shared_chain_seed_2 | two-mode AGQ (5, floored) | 5.0e-02 | 6.4e-01 | 103 of 120 | 6.4e-01 | -1.690 |
| shared_chain_seed_2 | prior grid (10 x 10) | 3.0e+00 | 1.4e+01 | 119 of 120 | 7.6e+00 | +524.381 |
| shared_chain_seed_2 | prior grid (20 x 20) | 1.7e+00 | 1.3e+01 | 120 of 120 | 7.4e+00 | +264.535 |
| shared_chain_seed_2 | prior grid (30 x 30) | 8.7e-01 | 1.1e+01 | 120 of 120 | 4.6e+00 | +139.343 |
| shared_chain_seed_2 | prior grid (50 x 50) | 6.7e-01 | 7.7e+00 | 120 of 120 | 3.2e+00 | +60.031 |
| shared_chain_seed_4 | declared objective | 6.4e-02 | 6.4e+00 | 111 of 120 | 3.4e+00 | +19.045 |
| shared_chain_seed_4 | one-mode AGQ (5, floored) | 5.6e-02 | 2.2e+00 | 104 of 120 | 3.2e-02 | +4.862 |
| shared_chain_seed_4 | two-mode AGQ (5, floored) | 3.9e-02 | 2.2e+00 | 94 of 120 | 2.0e-02 | +1.668 |
| shared_chain_seed_4 | prior grid (10 x 10) | 2.5e+00 | 2.0e+01 | 120 of 120 | 3.0e-02 | +393.298 |
| shared_chain_seed_4 | prior grid (20 x 20) | 1.4e+00 | 2.1e+01 | 120 of 120 | 2.6e-01 | +227.168 |
| shared_chain_seed_4 | prior grid (30 x 30) | 9.0e-01 | 1.1e+01 | 120 of 120 | 3.6e-01 | +119.030 |
| shared_chain_seed_4 | prior grid (50 x 50) | 6.5e-01 | 5.8e+00 | 119 of 120 | 9.3e-02 | +43.080 |
<!-- slices_accuracy:end -->

The reference's own step, checked on the subjects the fits name:

<!-- slices_reference:start -->
| case | subject | reference, step 0.2 | half the step | difference |
|:---|---:|---:|---:|---:|
| expression_logits_seed_2 | s137 | 62.345261 | 62.345261 | 1.4e-14 |
| shared_chain_seed_2 | s009 | -22.083117 | -22.000427 | 8.3e-02 |
| shared_chain_seed_2 | s013 | -3.969020 | -3.968625 | 3.9e-04 |
| shared_chain_seed_2 | s030 | -16.425855 | -16.396860 | 2.9e-02 |
| shared_chain_seed_2 | s047 | -13.766394 | -13.855598 | -8.9e-02 |
| shared_chain_seed_2 | s056 | -9.781648 | -9.795611 | -1.4e-02 |
| shared_chain_seed_2 | s071 | -7.426875 | -7.336048 | 9.1e-02 |
| shared_chain_seed_2 | s096 | -6.530492 | -6.532841 | -2.3e-03 |
| shared_chain_seed_2 | s104 | -2.064378 | -2.058943 | 5.4e-03 |
| shared_chain_seed_4 | s030 | -4.123734 | -4.124339 | -6.0e-04 |

The largest share of any subject's reference mass on the grid's edge is `4.9e-13`.
<!-- slices_reference:end -->

## The modes the fits kept

Each named subject at the stall point: its declared term and the five-node grid at the lowest
mode the reference grid finds, each minus the reference, with the joint objective at every mode
found and the lower mode's distance from the prior mean.

<!-- slices_modes:start -->
| case | subject | declared minus reference | one-mode AGQ minus reference | joint objective at each mode | lower mode from the prior mean (SD) |
|:---|---:|---:|---:|---:|---:|
| expression_logits_seed_2 | s137 | +0.02 | -0.00 | 62.46, 62.54 | 0.21 |
| shared_chain_seed_2 | s009 | +0.31 | +0.31 | -26.30, -25.01 | 2.24 |
| shared_chain_seed_2 | s013 | +0.69 | +0.68 | -7.20, -6.87 | 2.98 |
| shared_chain_seed_2 | s030 | +0.04 | +0.03 | -20.91, -11.52 | 1.80 |
| shared_chain_seed_2 | s047 | +0.20 | +0.19 | -18.07, -16.96 | 1.46 |
| shared_chain_seed_2 | s056 | +7.88 | -0.01 | -13.98, -6.26 | 2.07 |
| shared_chain_seed_2 | s071 | +0.10 | +0.09 | -11.86, -3.86 | 1.78 |
| shared_chain_seed_2 | s096 | +11.11 | -0.00 | -10.55, 0.61 | 2.79 |
| shared_chain_seed_2 | s104 | -2.81 | -0.64 | -6.15, 0.39 | 1.46 |
| shared_chain_seed_4 | s030 | +3.36 | +0.03 | -7.39, -4.92 | 2.39 |
<!-- slices_modes:end -->

## Smoothness along the slices

<!-- slices_smoothness:start -->
| case | curve of | integral | read on | largest departure from smoothness (nats) | at t |
|:---|---:|---:|---:|---:|---:|
| expression_logits_seed_2 | population | prior grid (20 x 20) | itself | 2.1e-03 | -0.0428 |
| expression_logits_seed_2 | population | declared, warm | minus the prior grid (20 x 20) | 7.8e-05 | -0.0428 |
| expression_logits_seed_2 | population | declared, cold | minus the prior grid (20 x 20) | 7.8e-05 | -0.0428 |
| expression_logits_seed_2 | s137 | reference | itself | 7.8e-06 | -0.0428 |
| expression_logits_seed_2 | s137 | declared, warm | minus the reference | 1.5e-06 | -0.0428 |
| expression_logits_seed_2 | s137 | declared, cold | minus the reference | 1.5e-06 | -0.0428 |
| expression_logits_seed_2 | s137 | one-mode AGQ (5, floored) | minus the reference | 2.5e-06 | -0.0263 |
| expression_logits_seed_2 | s137 | two-mode AGQ (5, floored) | minus the reference | 2.0e-02 | +0.0341 |
| expression_logits_seed_2 | s137 | prior grid (10 x 10) | minus the reference | 3.9e-08 | -0.0428 |
| expression_logits_seed_2 | s137 | prior grid (20 x 20) | minus the reference | 1.7e-09 | +0.0428 |
| expression_logits_seed_2 | s137 | prior grid (30 x 30) | minus the reference | 1.5e-10 | -0.0428 |
| expression_logits_seed_2 | s137 | prior grid (50 x 50) | minus the reference | 3.0e-13 | -0.0428 |
| expression_logits_seed_2 | s137 | modes found |  | 1 to 2 |  |
| shared_chain_seed_2 | population | prior grid (20 x 20) | itself | 2.3e-02 | -0.0428 |
| shared_chain_seed_2 | population | declared, warm | minus the prior grid (20 x 20) | 1.2e+00 | -0.0001 |
| shared_chain_seed_2 | population | declared, cold | minus the prior grid (20 x 20) | 1.0e+01 | +0.0301 |
| shared_chain_seed_2 | s009 | reference | itself | 3.6e-04 | +0.0428 |
| shared_chain_seed_2 | s009 | declared, warm | minus the reference | 3.6e-04 | +0.0428 |
| shared_chain_seed_2 | s009 | declared, cold | minus the reference | 3.6e-04 | +0.0428 |
| shared_chain_seed_2 | s009 | one-mode AGQ (5, floored) | minus the reference | 3.6e-04 | +0.0428 |
| shared_chain_seed_2 | s009 | two-mode AGQ (5, floored) | minus the reference | 3.7e-04 | +0.0428 |
| shared_chain_seed_2 | s009 | prior grid (10 x 10) | minus the reference | 4.8e-04 | +0.0428 |
| shared_chain_seed_2 | s009 | prior grid (20 x 20) | minus the reference | 1.6e-03 | -0.0428 |
| shared_chain_seed_2 | s009 | prior grid (30 x 30) | minus the reference | 3.3e-03 | -0.0428 |
| shared_chain_seed_2 | s009 | prior grid (50 x 50) | minus the reference | 6.5e-04 | -0.0428 |
| shared_chain_seed_2 | s009 | modes found |  | 2 to 2 |  |
| shared_chain_seed_2 | s013 | reference | itself | 1.4e-04 | +0.0428 |
| shared_chain_seed_2 | s013 | declared, warm | minus the reference | 1.7e-04 | -0.0428 |
| shared_chain_seed_2 | s013 | declared, cold | minus the reference | 7.2e-01 | -0.0428 |
| shared_chain_seed_2 | s013 | one-mode AGQ (5, floored) | minus the reference | 2.6e-01 | -0.0091 |
| shared_chain_seed_2 | s013 | two-mode AGQ (5, floored) | minus the reference | 8.8e-05 | +0.0428 |
| shared_chain_seed_2 | s013 | prior grid (10 x 10) | minus the reference | 3.3e-03 | -0.0428 |
| shared_chain_seed_2 | s013 | prior grid (20 x 20) | minus the reference | 3.4e-03 | +0.0428 |
| shared_chain_seed_2 | s013 | prior grid (30 x 30) | minus the reference | 8.8e-04 | -0.0301 |
| shared_chain_seed_2 | s013 | prior grid (50 x 50) | minus the reference | 3.5e-04 | +0.0428 |
| shared_chain_seed_2 | s013 | modes found |  | 2 to 2 |  |
| shared_chain_seed_2 | s030 | reference | itself | 1.6e-04 | -0.0428 |
| shared_chain_seed_2 | s030 | declared, warm | minus the reference | 1.5e-04 | +0.0428 |
| shared_chain_seed_2 | s030 | declared, cold | minus the reference | 1.5e-04 | +0.0428 |
| shared_chain_seed_2 | s030 | one-mode AGQ (5, floored) | minus the reference | 1.4e-04 | +0.0428 |
| shared_chain_seed_2 | s030 | two-mode AGQ (5, floored) | minus the reference | 1.4e-04 | +0.0428 |
| shared_chain_seed_2 | s030 | prior grid (10 x 10) | minus the reference | 1.5e-04 | +0.0428 |
| shared_chain_seed_2 | s030 | prior grid (20 x 20) | minus the reference | 2.2e-04 | +0.0428 |
| shared_chain_seed_2 | s030 | prior grid (30 x 30) | minus the reference | 2.3e-04 | +0.0428 |
| shared_chain_seed_2 | s030 | prior grid (50 x 50) | minus the reference | 2.1e-04 | +0.0428 |
| shared_chain_seed_2 | s030 | modes found |  | 2 to 2 |  |
| shared_chain_seed_2 | s047 | reference | itself | 2.0e-04 | +0.0428 |
| shared_chain_seed_2 | s047 | declared, warm | minus the reference | 1.9e-04 | +0.0428 |
| shared_chain_seed_2 | s047 | declared, cold | minus the reference | 1.9e-04 | +0.0428 |
| shared_chain_seed_2 | s047 | one-mode AGQ (5, floored) | minus the reference | 1.9e-04 | +0.0428 |
| shared_chain_seed_2 | s047 | two-mode AGQ (5, floored) | minus the reference | 1.8e-04 | +0.0428 |
| shared_chain_seed_2 | s047 | prior grid (10 x 10) | minus the reference | 6.4e-03 | +0.0428 |
| shared_chain_seed_2 | s047 | prior grid (20 x 20) | minus the reference | 3.7e-04 | +0.0428 |
| shared_chain_seed_2 | s047 | prior grid (30 x 30) | minus the reference | 2.0e-04 | -0.0263 |
| shared_chain_seed_2 | s047 | prior grid (50 x 50) | minus the reference | 2.8e-04 | -0.0428 |
| shared_chain_seed_2 | s047 | modes found |  | 2 to 2 |  |
| shared_chain_seed_2 | s056 | reference | itself | 7.4e-05 | -0.0428 |
| shared_chain_seed_2 | s056 | declared, warm | minus the reference | 7.8e-05 | -0.0428 |
| shared_chain_seed_2 | s056 | declared, cold | minus the reference | 8.6e+00 | -0.0263 |
| shared_chain_seed_2 | s056 | one-mode AGQ (5, floored) | minus the reference | 4.4e-06 | -0.0428 |
| shared_chain_seed_2 | s056 | two-mode AGQ (5, floored) | minus the reference | 4.3e-06 | -0.0428 |
| shared_chain_seed_2 | s056 | prior grid (10 x 10) | minus the reference | 2.1e-03 | +0.0428 |
| shared_chain_seed_2 | s056 | prior grid (20 x 20) | minus the reference | 8.2e-05 | +0.0428 |
| shared_chain_seed_2 | s056 | prior grid (30 x 30) | minus the reference | 5.4e-05 | +0.0428 |
| shared_chain_seed_2 | s056 | prior grid (50 x 50) | minus the reference | 5.6e-05 | +0.0428 |
| shared_chain_seed_2 | s056 | modes found |  | 2 to 2 |  |
| shared_chain_seed_2 | s071 | reference | itself | 2.0e-04 | -0.0428 |
| shared_chain_seed_2 | s071 | declared, warm | minus the reference | 2.4e-04 | -0.0428 |
| shared_chain_seed_2 | s071 | declared, cold | minus the reference | 2.4e-04 | -0.0428 |
| shared_chain_seed_2 | s071 | one-mode AGQ (5, floored) | minus the reference | 2.4e-04 | -0.0428 |
| shared_chain_seed_2 | s071 | two-mode AGQ (5, floored) | minus the reference | 4.8e-04 | +0.0228 |
| shared_chain_seed_2 | s071 | prior grid (10 x 10) | minus the reference | 3.3e-04 | -0.0428 |
| shared_chain_seed_2 | s071 | prior grid (20 x 20) | minus the reference | 3.0e-04 | -0.0428 |
| shared_chain_seed_2 | s071 | prior grid (30 x 30) | minus the reference | 2.6e-04 | -0.0428 |
| shared_chain_seed_2 | s071 | prior grid (50 x 50) | minus the reference | 1.4e-03 | -0.0428 |
| shared_chain_seed_2 | s071 | modes found |  | 1 to 2 |  |
| shared_chain_seed_2 | s096 | reference | itself | 7.6e-05 | +0.0428 |
| shared_chain_seed_2 | s096 | declared, warm | minus the reference | 4.4e-05 | +0.0428 |
| shared_chain_seed_2 | s096 | declared, cold | minus the reference | 5.4e+00 | -0.0428 |
| shared_chain_seed_2 | s096 | one-mode AGQ (5, floored) | minus the reference | 2.0e-07 | +0.0301 |
| shared_chain_seed_2 | s096 | two-mode AGQ (5, floored) | minus the reference | 3.7e-05 | -0.0038 |
| shared_chain_seed_2 | s096 | prior grid (10 x 10) | minus the reference | 4.7e-05 | +0.0263 |
| shared_chain_seed_2 | s096 | prior grid (20 x 20) | minus the reference | 7.2e-05 | +0.0428 |
| shared_chain_seed_2 | s096 | prior grid (30 x 30) | minus the reference | 1.4e-05 | -0.0428 |
| shared_chain_seed_2 | s096 | prior grid (50 x 50) | minus the reference | 1.9e-05 | +0.0428 |
| shared_chain_seed_2 | s096 | modes found |  | 1 to 2 |  |
| shared_chain_seed_2 | s104 | reference | itself | 3.2e-04 | +0.0428 |
| shared_chain_seed_2 | s104 | declared, warm | minus the reference | 1.2e+00 | -0.0001 |
| shared_chain_seed_2 | s104 | declared, cold | minus the reference | 1.2e+00 | -0.0001 |
| shared_chain_seed_2 | s104 | one-mode AGQ (5, floored) | minus the reference | 1.6e-01 | -0.0008 |
| shared_chain_seed_2 | s104 | two-mode AGQ (5, floored) | minus the reference | 1.6e-01 | -0.0008 |
| shared_chain_seed_2 | s104 | prior grid (10 x 10) | minus the reference | 2.5e-04 | -0.0428 |
| shared_chain_seed_2 | s104 | prior grid (20 x 20) | minus the reference | 2.4e-04 | -0.0428 |
| shared_chain_seed_2 | s104 | prior grid (30 x 30) | minus the reference | 1.3e-04 | +0.0263 |
| shared_chain_seed_2 | s104 | prior grid (50 x 50) | minus the reference | 6.7e-04 | -0.0428 |
| shared_chain_seed_2 | s104 | modes found |  | 1 to 2 |  |
| shared_chain_seed_4 | population | prior grid (20 x 20) | itself | 2.0e-02 | -0.0341 |
| shared_chain_seed_4 | population | declared, warm | minus the prior grid (20 x 20) | 1.5e-02 | -0.0341 |
| shared_chain_seed_4 | population | declared, cold | minus the prior grid (20 x 20) | 7.5e+00 | +0.0383 |
| shared_chain_seed_4 | s030 | reference | itself | 6.2e-05 | +0.0428 |
| shared_chain_seed_4 | s030 | declared, warm | minus the reference | 4.0e-05 | +0.0428 |
| shared_chain_seed_4 | s030 | declared, cold | minus the reference | 4.0e-05 | +0.0428 |
| shared_chain_seed_4 | s030 | one-mode AGQ (5, floored) | minus the reference | 5.6e+00 | -0.0016 |
| shared_chain_seed_4 | s030 | two-mode AGQ (5, floored) | minus the reference | 5.6e+00 | -0.0016 |
| shared_chain_seed_4 | s030 | prior grid (10 x 10) | minus the reference | 2.6e-04 | +0.0383 |
| shared_chain_seed_4 | s030 | prior grid (20 x 20) | minus the reference | 7.6e-05 | +0.0301 |
| shared_chain_seed_4 | s030 | prior grid (30 x 30) | minus the reference | 2.6e-04 | -0.0301 |
| shared_chain_seed_4 | s030 | prior grid (50 x 50) | minus the reference | 3.2e-04 | +0.0428 |
| shared_chain_seed_4 | s030 | modes found |  | 1 to 2 |  |
<!-- slices_smoothness:end -->

## Cost

The wall time of one population evaluation at the stall point, on the threads stated above.

<!-- slices_cost:start -->
| case | declared objective (s) | prior grid 10 x 10 (s) | prior grid 20 x 20 (s) | prior grid 30 x 30 (s) | prior grid 50 x 50 (s) |
|:---|---:|---:|---:|---:|---:|
| expression_logits_seed_2 | 0.48 | 0.53 | 2.10 | 4.69 | 12.85 |
| shared_chain_seed_2 | 0.23 | 0.30 | 1.15 | 2.58 | 7.12 |
| shared_chain_seed_4 | 0.21 | 0.31 | 1.17 | 2.54 | 7.08 |
<!-- slices_cost:end -->

## Figures

<!-- slices_figures:start -->
![The slices](assets/multimodal-conditional-slices.png)

![Accuracy at the stall points](assets/multimodal-conditional-accuracy.png)
<!-- slices_figures:end -->

## Finding

Neither candidate is a remedy as it stands. Where the #386 fits stall, what fails first is the
mode search, not the quadrature anchored at its result.

- **The prior grid** reads no mode, and every curve it draws is smooth. On #385's logit study the
  conditionals are broad against the prior: a `20 x 20` grid is within `1e-3` nats of the
  reference for all 200 subjects, at about four times the declared objective's cost. On #386's
  shared chain they are far narrower than the prior. Even `50 x 50`, thirty times the cost, misses
  by more than half a nat at the median subject and by tens of nats over the population.
- **The two-mode grid** is as accurate as the one-mode grid wherever it holds both modes. It still
  jumps wherever a mode appears or vanishes: by `0.02` nats on #385's s137, more than `0.1` on
  #386 seed 2's s104 and more than `1` on seed 4's s030. It also needs a global inventory of
  modes, which production does not have.
- **The mode the fits keep.** At #386's stall points, s056 and s096 (seed 2) and s030 (seed 4)
  keep a mode whose joint objective is 2.5 to 11 nats above the lower mode the reference grid
  finds. Their Laplace terms are 3 to 11 nats above the reference, while the five-node grid at
  the lower mode is within a tenth of a nat. The lower modes lie 1.5 or more prior SDs from the
  prior mean, beyond the one-SD starts that #386 added to a hidden chain's cold search. s104 sits
  at a fold, where a mode is born, and its Laplace term there is 2.8 nats too low.
- **#385's s137.** Along the gradient at its stall, the declared objective is as smooth as the
  reference, so this slice does not show what stops that fit.

The reference's own step is resolved to `1e-14` on #385 and to about `0.1` nats on #386, whose
conditionals are narrow. Every #386 claim above is larger than that.

**Decision (2026-12-11).** The owner chose to widen a hidden chain's cold search to start at two
and three prior SDs as well as one (Stage B), and then to rerun the stalled seeds (Stage C).
Neither candidate objective is built. The report was recorded before that change and stays as it was
recorded: a rerun would measure the widened search, not the one the stalled fits met.

## Other methods at the stalls

These are probes of the three stalled data sets on 2026-12-11, after Stage B, written to scratch
and not regenerated by this study's recipe.

- **The shared-chain study's rerun** (`validation/hidden_markov_likelihoods`) with the wider cold
  search: every data set's objective fell, by 3.4 to 19.6 nats, and data sets 2 and 4 still stall.
- **Other optimizers**, each on the study's own objective, start and settings with a budget of 400
  iterations. Every one stopped because its line search accepted no step, none converged, and
  each stopped next to where `rtr` did:

  | data set | `rtr` | `lbfgs` | `rbfgs` | gradient norm where `lbfgs` stopped |
  |:---|---:|---:|---:|---:|
  | #385 data set 2 | 12832.90 | 12832.90 (32 s) | 12832.90 (490 s) | 1.2e-01 |
  | #386 data set 2 | -1503.60 | -1504.46 (26 s) | -1501.92 (544 s) | 1.4e+07 |
  | #386 data set 4 | -1443.66 | -1442.51 (17 s) | -1445.78 (777 s) | 3.5e+04 |

  The shared chain's gradient norms are those of a kink, where a subject's kept mode switches or
  a branch ends; the logit chain's is small, nearer a flat direction than a kink. The `rbfgs`
  times were measured while another probe ran. `lbfgs` is fast because it stops early: the whole
  logit study run with it (budget 400) converged on none of its five data sets, each stopping
  with the gradient norm just above the noise-floor bound (`0.04` to `0.7`), where `rtr`
  converges on four. The study keeps `rtr`.
- **`StochasticApproximationEm`**, whose integral is anchored at no mode: on #385 data set 2 (820
  seconds) and #386 data set 2 (1696 seconds) it completed its 300-iteration schedule without
  passing its stationarity test. #404 lifted the EM stages' refusal of a hidden chain on a test
  of the importance-sampling evaluation against an independent quadrature
  (`crates/mantra-fit/tests/hidden_markov_em.rs`); their recovery evidence on a chain is part of
  issue #308.
- **No lower-order objective** avoids the switch on a chain: `FirstOrderGaussianContinuous` reads
  no mode but is a Gaussian law of the records and refuses a custom likelihood by name; the
  conditional first-order law and the expected-curvature Laplace term both anchor at the mode.

The owner's reading, which this page records as the outcome: on some simulated trials the
convergence of this model cannot be certified by these methods, while the stalled estimates are
near the truth and each fit names the subjects it stalled beside. #404 closes on that and on Stage
B's wider cold search.

<!-- evidence-tier: full -->
