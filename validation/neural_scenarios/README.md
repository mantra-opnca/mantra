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
<!-- gates:end -->

## The same network written by hand

<!-- hand:start -->
<!-- hand:end -->

## Poor starts

<!-- poor:start -->
<!-- poor:end -->

## A nearly zero variance

<!-- singular:start -->
<!-- singular:end -->

## Held-out subjects outside the training covariates

![The learned and mechanistic curves against CRCL, trained below 100 mL/min](assets/neural_scenarios_extrapolation.svg)

<!-- extrapolation:start -->
<!-- extrapolation:end -->

## A network feeding a nonlinear ODE

<!-- ode:start -->
<!-- ode:end -->

## Stage A: penalty or size

![The learned typical clearance against CRCL by width and penalty](assets/neural_scenarios_stage_a.svg)

![The largest mean bias by penalty and width](assets/neural_scenarios_bias.svg)

<!-- stage:start -->
<!-- stage:end -->

## What this does not show

Nothing here is a calibration of a network's output (that is `neural_calibration`), and Stage A
does not try a roughness penalty: it asks only whether some weight penalty or width already removes
the bias, which decides whether one is needed.
