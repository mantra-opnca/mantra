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
| gate | declared | verdict |
|:---|:---|:---|
| R0 | the factor's value at fitted weights equals an independent NumPy computation within 1e-5 relative | pass |
| R1 | every fit ends with a finite objective | pass |
| B | a roughness arm unbiased (\|mean bias\| <= 2 SE or <= 5%) and steady (SD at most 1.5 times the mechanistic model's) at every grid point | none |
<!-- gates:end -->

## Bias and spread by arm

![The learned typical clearance against CRCL by tau and width](assets/neural_roughness_curves.svg)

![The worst bias and worst spread against tau](assets/neural_roughness_tradeoff.svg)

<!-- arms:start -->
| width | penalty | fits ok | own stops | largest \|mean bias\| | largest SD | largest SD / mechanistic's | unbiased | steady |
|:---|:---|---:|---:|---:|---:|---:|:---|:---|
| mechanistic | - | 20 of 20 | 20 | 1.6% | 11.0% | 1.00 | yes | yes |
| 3 | weight penalty only | 20 of 20 | 19 | 5.2% | 21.0% | 2.83 | yes | no |
| 3 | tau 1 | 20 of 20 | 19 | 4.9% | 22.0% | 2.86 | yes | no |
| 3 | tau 0.3 | 20 of 20 | 19 | 4.5% | 23.6% | 2.93 | yes | no |
| 3 | tau 0.1 | 20 of 20 | 20 | 6.8% | 28.6% | 2.78 | no | no |
| 3 | tau 0.03 | 20 of 20 | 20 | 13.3% | 22.3% | 3.72 | no | no |
| 5 | weight penalty only | 20 of 20 | 19 | 11.9% | 51.7% | 5.38 | yes | no |
| 5 | tau 1 | 20 of 20 | 18 | 9.2% | 37.2% | 5.40 | yes | no |
| 5 | tau 0.3 | 20 of 20 | 20 | 14.5% | 59.3% | 6.52 | no | no |
| 5 | tau 0.1 | 20 of 20 | 19 | 28.2% | 51.0% | 6.66 | no | no |
| 5 | tau 0.03 | 20 of 20 | 17 | 12.3% | 35.6% | 4.60 | yes | no |
| 10 | weight penalty only | 20 of 20 | 19 | 25.8% | 67.9% | 11.30 | yes | no |
| 10 | tau 1 | 20 of 20 | 20 | 23.1% | 81.9% | 13.43 | yes | no |
| 10 | tau 0.3 | 20 of 20 | 16 | 13.0% | 64.6% | 11.20 | yes | no |
| 10 | tau 0.1 | 20 of 20 | 19 | 134.5% | 482.4% | 43.72 | no | no |
| 10 | tau 0.03 | 20 of 20 | 16 | 101.3% | 181.6% | 16.46 | no | no |
<!-- arms:end -->

## Reading

Run at `603a28e4`, 78 minutes. Every fit in every arm ended with a finite objective (R1), and the
factor's value at fitted weights agrees with the independent NumPy computation to between 4e-11 and
4e-9 relative (R0).

- **No arm answers.** No roughness arm is steady at even one grid point. At width 3 the SD is about
  twice the mechanistic model's at the median grid point and up to 2.8 to 3.7 times it, at every
  `tau`; the weight penalty alone (2.83) is no worse. At widths 5 and 10 the spread is 3 to 7 times the
  mechanistic model's at the median point, again with no `tau` better than the weight penalty alone.
  Several arms are unbiased by the rule (width 3 at `tau` 1 and 0.3, within 4.9% and 4.5%), as the
  loose weight penalty already was in Stage A.
- **Smoothing the curve does not steady it.** The worst spread at width 3 is at the inputs' own
  centers with CRCL 130 (and at WT 100), where the lines run and the penalty bites, and the band of
  the width-3 curves in the first figure is as wide under `tau` 0.03 as under the weight penalty
  alone. A curvature penalty leaves a curve's level and slope free, and those are what move between
  data sets.
- **A stronger penalty made the wide network worse.** At width 10 `tau` 0.1 and 0.03 the bias at the
  corner subject (WT 114, AGE 20, CRCL 17, ALB 29) reached 100 to 135% and its SD 180 to 480%, against
  26% and 68% under the weight penalty alone; one width-10 `tau` 0.1 fit is 22 times the truth there.
  The corner lies off every line, so the curvature there, and every mixed partial, is unpenalized; a
  penalty that pins the curve along the lines lets the wide network bend elsewhere instead.
- **Cost.** Own-test stops were 16 to 20 of 20 per arm, as under the weight penalty (19 of 20 at each
  width). A smaller `tau` takes more iterations: at width 3 the median fit took 530 iterations (13 s)
  at `tau` 1 and 1180 (30 s) at `tau` 0.03, against 537 (15 s) under the weight penalty alone.

The question Stage A left open is answered in the negative: the curvature penalty on the learned
function, at any `tau` from 1 down to 0.03, does not give a network curve that is both unbiased and
as steady as the mechanistic model's on 200 subjects. As predeclared, no further factor is built in
#103. The factor stays in the grammar as a tested option (`docs/population-priors.md` section 15),
with no recommended `tau`.

## The factor's value against an independent computation

At each roughness arm's first data set's fitted weights, `mantra prior check` of the factor without
its ridge, against NumPy's forward map of the declared network, central second differences in `u`
and its own Simpson rule:

<!-- check:start -->
| width | tau | mantra prior check | NumPy | relative difference |
|:---|:---|---:|---:|---:|
| 3 | 0.03 | 0.206441 | 0.206441 | 3.9e-09 |
| 3 | 0.1 | 0.181312 | 0.181312 | 1.8e-10 |
| 3 | 0.3 | 0.0935187 | 0.0935187 | 1.6e-09 |
| 3 | 1 | 0.100451 | 0.100451 | 5.9e-10 |
| 5 | 0.03 | 0.275708 | 0.275708 | 3.9e-09 |
| 5 | 0.1 | 0.22725 | 0.22725 | 1.9e-10 |
| 5 | 0.3 | 0.18973 | 0.18973 | 1.4e-09 |
| 5 | 1 | 0.0634915 | 0.0634915 | 6.1e-10 |
| 10 | 0.03 | 0.171238 | 0.171238 | 3.5e-11 |
| 10 | 0.1 | 0.217108 | 0.217108 | 1.6e-10 |
| 10 | 0.3 | 0.198659 | 0.198659 | 7.4e-10 |
| 10 | 1 | 0.136658 | 0.136658 | 7.5e-10 |
<!-- check:end -->

## What this does not show

Mixed partial derivatives are not penalized (each line varies one input), and the lines run through
the inputs' centers; a curvature the lines do not cross is free. Nothing here calibrates an interval
for the learned function, which stays unclaimed (`docs/neural-networks.md`).
