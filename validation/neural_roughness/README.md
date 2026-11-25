# A roughness penalty on a learned covariate curve (issue #103, Stage B)

**Question.** [`neural_scenarios`](../neural_scenarios/README.md) Stage A found that no weight
penalty and no hidden width gives a learned typical clearance curve that is both unbiased and
steady: a tight `normal(0, s)` on every weight shrinks the network toward a constant and holds the
curve 30 to 55% off where the truth bends, and a loose one removes the bias at two to six times the
mechanistic model's spread. Does a penalty on the learned function's curvature, the
`network_roughness` population-prior factor (`docs/population-priors.md` section 15), remove the
bias without that spread?

**Protocol.** [`predeclared.json`](predeclared.json) fixes every arm, seed, budget and gate; it was
committed before the study ran. Stage A's scenario is unchanged: the same truth, the same 20
training data sets of 200 subjects, the same network (one `tanh` hidden layer, a positive output)
and the same mechanistic comparator. The roughness factor integrates the squared second derivative
of the network's output along one line per input over its training range (21 Simpson nodes each),
with `tau` 0.03, 0.1, 0.3 and 1 and a `normal(0, 3)` ridge on every weight inside the factor, at
widths 3, 5 and 10; the weight penalty `normal(0, 3)` alone (Stage A's least biased) is rerun at the
same revision as the `tau = infinity` end. An arm answers when, at every point of the calibration
grid, its mean relative error over the data sets is within two standard errors or 5% (Stage A's
rule) and its SD over the data sets is at most 1.5 times the mechanistic model's at that point. The
steadiness bound is relative because Stage A showed its absolute 10% unmet by the truth's own form
(11.0% at the corner subject); Stage A's verdict stands as recorded.

Run with `just on-demand neural-roughness` (about an hour, on a clean tree; a run that dies resumes
from its checkpoint at the same revision). The tables below are rendered from
[`reports/neural_roughness.json`](reports/neural_roughness.json) by
`validation/scripts/render_neural_roughness.py`.

## Gates

<!-- gates:start -->
<!-- gates:end -->

## Bias and spread by arm

![The learned typical clearance against CRCL by tau and width](assets/neural_roughness_curves.svg)

![The worst bias and worst spread against tau](assets/neural_roughness_tradeoff.svg)

<!-- arms:start -->
<!-- arms:end -->

## The factor's value against an independent computation

At each roughness arm's first data set's fitted weights, `mantra prior check` of the factor without
its ridge, against NumPy's forward map of the declared network, central second differences in `u`
and its own Simpson rule:

<!-- check:start -->
<!-- check:end -->

## What this does not show

Mixed partial derivatives are not penalized (each line varies one input), and the lines run through
the inputs' centers; a curvature the lines do not cross is free. Nothing here calibrates an interval
for the learned function, which stays unclaimed (`docs/neural-networks.md`).
