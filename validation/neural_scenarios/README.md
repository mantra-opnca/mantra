# Networks in the scenarios the other studies left out (issue #103)

**Question.** Does a fitted covariate network behave as its documented envelope
(`docs/neural-networks.md`, "The supported envelope") says when the same network is written by hand,
when its fit starts far away, when a variance of the random effects is nearly zero, when held-out
subjects lie outside the training covariates, and when the network feeds a nonlinear ODE? And is
the learned curve's bias that [`neural_calibration`](../neural_calibration/README.md) found (C2) the
weight penalty's or the network's size (Stage A of the roughness-penalty question)?

**Protocol.** [`predeclared.json`](predeclared.json) fixes every arm, seed, budget and gate; it was
committed before the study ran. The scenario is `neural_calibration`'s: an oral one-compartment
model whose clearance follows a sigmoid in CRCL and a power of WT, 200 training and 100 held-out
subjects, a 31-weight covariate network (one `tanh` hidden layer of 5) under a `normal(0, 0.3)` weight
penalty, fitted by `lbfgs`, against the truth's own form (the mechanistic model). Stage A refits the
calibration study's first 20 data sets with widths 3, 5 and 10 (16, 31 and 61 weights) under
penalties of sd 0.1, 0.3, 1 and 3 and none, point fits only, and calls an arm unbiased when at every
point of the calibration grid its mean relative error over the data sets is within two standard
errors or within 5%.

Run with `just on-demand neural-scenarios` (about 1.5 to 2 hours, on a clean tree; a run that dies
resumes from its checkpoint at the same revision). The tables below are rendered from
[`reports/neural_scenarios.json`](reports/neural_scenarios.json) by
`validation/scripts/render_neural_scenarios.py`.

## Gates

<!-- gates:start -->
| gate | arm | declared | verdict |
|:---|:---|:---|:---|
| H1 | hand written | objective of the hand-written network equals the network's, at the start and at the network fit's estimates, within 1e-12 relative | pass |
| H2 | hand written | held-out NLL of the hand-written fit within 1% of the network fit's | pass |
| P1 | poor start | at least 4 of 5 poor-start fits stop on their own test | FAIL |
| P2 | poor start | at least 4 of 5 poor-start fits end no more than 1e-6 above the highest good-start optimum | pass |
| N1 | near singular omega | every fit ends with a finite objective | pass |
| N2 | near singular omega | Omega(ETA_V) below 0.01 in at least 4 of 5 fits | pass |
| N3 | near singular omega | every fit's uncertainty step reports or names why it is unavailable | pass |
| X1 | crcl extrapolation | expectation: the network's held-out NLL excess exceeds the mechanistic model's on at least 4 of 5 | met |
| X2 | crcl extrapolation | expectation: the network's typical CL at CRCL 130 is further from the truth than the mechanistic model's on at least 4 of 5 | met |
| O1 | ode bottleneck fit | the fit records gradient_realization network_reverse | pass |
| O2 | ode bottleneck fit | the fit stops on its own test within 3600 s | pass |
| A | penalty and size | a network arm unbiased (\|mean bias\| <= 2 SE or <= 5%) and steady (SD over data sets <= 10%) at every grid point | none |
<!-- gates:end -->

## The same network written by hand

<!-- hand:start -->
| data set | objective gap at start | objective gap at the network's estimates | network fit (MAP) | hand-written fit (MAP) | network held-out NLL | hand-written held-out NLL |
|:---|---:|---:|---:|---:|---:|---:|
| 1 | 0.0e+00 | 0.0e+00 | 463.5108 (converged, 323 its, 10 s) | 463.5108 (no_step, 254 its, 63 s) | 290.82 | 290.82 |
| 2 | 0.0e+00 | 0.0e+00 | 516.8823 (no_step, 255 its, 9 s) | 516.8823 (no_step, 923 its, 270 s) | 230.20 | 230.20 |
| 3 | 0.0e+00 | 0.0e+00 | 476.8047 (no_step, 162 its, 6 s) | 476.8047 (no_step, 1195 its, 388 s) | 266.44 | 266.44 |
<!-- hand:end -->

## Poor starts

<!-- poor:start -->
| network seed | good start | poor start (weights x3, CL 12) |
|:---|---:|---:|
| 1 | 463.5108 (converged, 323 its, 11 s) | 463.5108 (no_step, 708 its, 62 s) |
| 2 | 463.5112 (budget, 3000 its, 337 s) | 463.5108 (no_step, 2299 its, 232 s) |
| 3 | 463.5112 (no_step, 315 its, 11 s) | 463.5108 (budget, 3000 its, 261 s) |
| 4 | 463.5108 (converged, 953 its, 66 s) | 463.5108 (budget, 3000 its, 319 s) |
| 5 | 463.5108 (no_step, 2126 its, 201 s) | 463.5108 (no_step, 281 its, 8 s) |
<!-- poor:end -->

## A nearly zero variance

<!-- singular:start -->
| data set | fit (MAP) | estimated Omega(ETA_V) (truth 4e-4) | uncertainty |
|:---|---:|---:|:---|
| 1 | 204.0294 (budget, 3000 its, 139 s) | 2.07e-04 | ok, unqualified |
| 2 | 204.0550 (budget, 3000 its, 240 s) | 1.69e-04 | ok, unqualified |
| 3 | 266.0888 (budget, 3000 its, 270 s) | 2.56e-05 | ok, unqualified |
| 4 | 253.7766 (budget, 3000 its, 173 s) | 9.48e-05 | ok, unqualified |
| 5 | 256.6722 (budget, 3000 its, 153 s) | 7.00e-05 | ok, unqualified |
<!-- singular:end -->

## Held-out subjects outside the training covariates

![The learned and mechanistic curves against CRCL, trained below 100 mL/min](assets/neural_scenarios_extrapolation.svg)

<!-- extrapolation:start -->
| data set | network held-out NLL above the truth's | mechanistic held-out NLL above the truth's |
|:---|---:|---:|
| 1 | +46.2 | +24.8 |
| 2 | +22.6 | +0.7 |
| 3 | +38.1 | +16.8 |
| 4 | +38.8 | +50.3 |
| 5 | +17.8 | +2.8 |
<!-- extrapolation:end -->

## A network feeding a nonlinear ODE

<!-- ode:start -->
The ODE-bottleneck fit took 620 s and 95 iterations, stopped `converged` at objective 4928.4031, with gradient realization `network_reverse`.
<!-- ode:end -->

## Stage A: penalty or size

![The learned typical clearance against CRCL by width and penalty](assets/neural_scenarios_stage_a.svg)

![The largest mean bias by penalty and width](assets/neural_scenarios_bias.svg)

<!-- stage:start -->
| arm (width) | penalty sd | fits ok | own stops | largest \|mean bias\| | largest SD over data sets | unbiased | steady |
|:---|:---|---:|---:|---:|---:|:---|:---|
| mechanistic | none | 20 of 20 | 20 | 1.6% | 11.0% | yes | no |
| 3 | 0.1 | 20 of 20 | 20 | 55.4% | 10.1% | no | no |
| 3 | 0.3 | 20 of 20 | 20 | 29.1% | 14.2% | no | no |
| 3 | 1 | 20 of 20 | 20 | 12.7% | 21.1% | no | no |
| 3 | 3 | 20 of 20 | 19 | 5.2% | 21.0% | yes | no |
| 3 | none | 20 of 20 | 14 | 203.0% | 853.1% | yes | no |
| 5 | 0.1 | 20 of 20 | 20 | 51.1% | 10.4% | no | no |
| 5 | 0.3 | 20 of 20 | 19 | 29.7% | 13.9% | no | no |
| 5 | 1 | 20 of 20 | 19 | 27.3% | 36.0% | no | no |
| 5 | 3 | 20 of 20 | 19 | 11.9% | 51.7% | yes | no |
| 5 | none | 20 of 20 | 6 | 76463110.4% | 341953429.7% | yes | no |
| 10 | 0.1 | 20 of 20 | 20 | 47.4% | 10.6% | no | no |
| 10 | 0.3 | 20 of 20 | 19 | 32.2% | 11.9% | no | no |
| 10 | 1 | 20 of 20 | 19 | 43.7% | 68.6% | no | no |
| 10 | 3 | 20 of 20 | 19 | 25.8% | 67.9% | yes | no |
| 10 | none | 20 of 20 | 0 | 28.5% | 87.6% | no | no |
<!-- stage:end -->

## Reading

Run at `79685be9`, 78 minutes. Every fit in every arm ended with a finite objective; none failed.

- **Written by hand.** The network and the same network written out as ordinary expressions are the
  same objective to the bit (H1: a gap of exactly zero at the start and at the estimates), and their
  fits reach the same optimum and held-out NLL to every printed digit (H2). The hand-written fits
  took 6 to 65 times longer, 63 to 388 s against 6 to 10 s: with no network node they get no
  `network_reverse` gradient and take the implicit-adjoint forward jet over all 31 weights.
- **Poor starts (P1 failed, P2 passed).** From weights tripled and CL at 12, all five fits reached the
  best optimum found, 463.5108, but only three stopped on their own test; two ran out the
  3000-iteration budget there. The good starts did no better: two of them ended 4e-4 higher, one at
  the budget. L-BFGS on this 31-weight objective finds the basin from a poor start, and it is slow
  to certify it from either.
- **A nearly zero variance (N1 to N3 passed).** With Omega(ETA_V) at 4e-4, every fit kept a finite
  objective, put the variance below 0.01 (2.6e-5 to 2.1e-4) and gave an uncertainty report, which was
  unqualified each time. All five ran out the 3000-iteration budget while the variance crept toward
  zero: the gate asked for none of them to converge, and none did. A collapsing variance is a slow
  direction for L-BFGS, as `validation/joint_simultaneous_step` found for the centred state.
- **Outside the training covariates (both expectations met).** Trained on CRCL 30 to 100 mL/min, the
  network carries its last slope past 100 where the truth flattens, and its held-out NLL on CRCL 100
  to 150 exceeded the mechanistic model's on four of five data sets (data set 4 is the exception,
  where the mechanistic fit overshot as far). The network is not an extrapolation device, and this is
  measured, not claimed.
- **A network feeding a nonlinear ODE (O1, O2 passed).** The ODE-bottleneck fit converged on its own
  test in 95 iterations and about 10 minutes, with its gradient recorded as `network_reverse`.
- **Stage A: no penalty or width answers.** Every arm fits all 20 data sets. A tight penalty (sd 0.1
  or 0.3) is as steady as the mechanistic model (a worst SD of 10 to 14% against its 11%) but holds
  the curve up at CRCL 20 and at the corner subject, 30 to 55% too high: shrinking the weights toward
  zero flattens the sigmoid, and the bias is the same at widths 3, 5 and 10, so it is the penalty's
  and not the network's size. Loosening the penalty removes that bias (width 3 at sd 3 is within
  5.2%) at the cost of spread: 21% at width 3 and 52 to 68% at widths 5 and 10. With no penalty at
  all, only 14, 6 and 0 of 20 fits stop on their own test and one width-5 fit (data set 18, out of budget)
  peaked at 10,600 L/h near CRCL 70 and 7e7 L/h at a grid point. No L2 setting gives both, so C2's bias is the weight penalty's, and a penalty that
  shrinks toward a smooth curve rather than toward zero weights is the open question.

  The declared steadiness bound (SD at most 10% at every point) is tighter than the truth's own form
  meets on 200 subjects: the mechanistic model's SD is 11.0% at the corner subject. The bound is left
  as declared. Judged against the mechanistic model's own spread instead, no network arm passes
  either: the arms within it are biased, and the unbiased ones spread twice as far or more.

## What this does not show

Nothing here is a calibration of a network's output (that is `neural_calibration`), and Stage A
does not try a roughness penalty: it asks only whether some weight penalty or width already removes
the bias, which decides whether one is needed.
