# Are a fitted network's intervals calibrated? (issue #103)

**Question.** Over data sets simulated again and again from one truth, do a fitted covariate
network's reported intervals cover the true values as often as they say? Three kinds of interval
are measured:

- the default uncertainty step's 90% intervals for the parameters beside the network. These hold
  the 31 weights at their estimates (`conditional_on_network_weights`, the default) and are never
  qualified;
- subject-bootstrap 90% intervals for the learned typical clearance;
- the fitted model's 90% prediction intervals for held-out subjects.

The correctly specified mechanistic model, fitted to the same data, is measured the same way
beside it.

**Protocol.** [`predeclared.json`](predeclared.json) fixes the truth, designs, seeds, measures,
budgets and gates. It was committed before the study ran.

- **Scenario.** The covariate scenario of [`validation/neural_prediction`](../neural_prediction/),
  built by the same functions. The true clearance is
  `CL (WT/70)^0.75 (0.3 + 0.7 CRCL^2 / (55^2 + CRCL^2))`, with 30% clearance IIV.
- **Data.** Each of 100 data sets has 200 training subjects and 100 held-out subjects.
- **Models.** Each data set is fitted twice by `lbfgs`. One fit is the network
  `CL * network(EFF, [WT, AGE, CRCL, ALB], EFFECT)` (one tanh hidden layer of 5, output gain 0.01,
  weight penalty `normal(0, 0.3)`, the penalty `validation/neural_prediction` chose on held-out
  subjects). The other is the truth's form with its four parameters estimated.
- **Parameter intervals.** 90% Wald intervals. They are taken in each parameter's chart and mapped
  back, except for the Omega cells, which use the natural-scale delta method.
- **Learned curve.** For the first 40 data sets, each fit is refitted on 40 subject bootstraps,
  each started from that data set's estimates. The 5% and 95% quantiles of the refits' typical
  clearance at ten grid points are the interval.
- **Prediction intervals.** Each fitted model and the truth simulate the held-out design 200
  times. A held-out observation is covered when its PIT lies in [0.05, 0.95].
- **What counts as calibrated.** A coverage count is consistent with 0.9 where it lies in the
  central 95% region of the binomial: 84 to 95 of 100, and 32 to 39 of 40.

Run with `just on-demand neural-calibration` (about six and a half hours on the 14-core development
machine, on a clean tree; the predeclared two to three hours assumed the bootstrap refits would be
quicker than the data-set fits, and they were not). The tables are rendered from
[`reports/neural_calibration.json`](reports/neural_calibration.json) by
`validation/scripts/render_neural_calibration.py`.

## Reading

The parameter intervals and the prediction intervals are calibrated; the learned curve's bootstrap
intervals are not, and the reason is bias, not spread.

- **Beside the network, the default intervals hold (C1).** Holding the 31 weights at their
  estimates, the default uncertainty step's intervals for V, Ka, the residual scales and every Omega
  cell cover as often as the mechanistic fit's do, all inside the binomial region. Conditioning on
  the weights did not make them visibly too narrow in this scenario.
- **Held-out prediction intervals hold (C3).** The network's 90% prediction intervals cover the
  held-out observations within 0.02 of the truth's own, and the PIT histograms are flat.
- **The learned curve's bootstrap intervals miss (C2 failed).** At every grid point the bootstrap's
  spread is no smaller than how far the network's fit actually moves from data set to data set (the
  bootstrap SD is 0.9 to 1.4 times the SD over data sets). But the penalized network is biased: it flattens the
  CRCL sigmoid, overestimating clearance at low CRCL and underestimating it near CRCL 60, and wherever
  coverage is below 25 of 40 its mean error is larger than its bootstrap SD. A percentile bootstrap
  reproduces a fit's spread around itself and cannot see this, so the misses are almost all on one
  side at each point. The mechanistic fit, which can represent the truth, has a mean error under 2% at
  every point, within the noise of a 40-data-set mean. Its bootstrap covers in the region at eight of the
  ten points and just under it at the other two (29 and 31 of 40); its bootstrap SD is 0.8 to 1.0
  times its SD over data sets, a little narrow, as a percentile bootstrap at 200 subjects can be.
- **What it means for the route.** A subject bootstrap of a penalized network is an interval for the
  penalized fit, not for the true curve. It should not be presented as the curve's uncertainty.
  The bias belongs to the penalty and the network's size (`normal(0, 0.3)` was chosen on held-out
  prediction, not on calibration), and this study does not separate them.

<!-- carried:start -->
The run's checkpoint was carried from revision `6f3e6c94`, where all but 12 of its fits ran; between the two revisions only `validation/scripts/neural_calibration_evidence.py` changed. The 12 fits computed at the report's revision (`1dbf602f`) are `boot/mechanistic/11/0`, `boot/mechanistic/11/39`, `boot/mechanistic/12/37`, `boot/mechanistic/21/0`, `boot/mechanistic/21/15`, `boot/mechanistic/21/38`, `boot/mechanistic/23/10`, `boot/mechanistic/23/2`, `boot/mechanistic/23/35`, `boot/mechanistic/24/37`, `boot/mechanistic/24/8`, `boot/mechanistic/26/0`.
<!-- carried:end -->

## Findings

<!-- findings:start -->
- **network (weights held), parameter intervals:** every assessed parameter covers in the region (84 to 95 of 100).
- **mechanistic, parameter intervals:** every assessed parameter covers in the region (84 to 95 of 100).
- **network (weights held), learned curve:** bootstrap intervals cover the true typical CL at 8 to 36 of 40 data sets over the grid, least at WT 100, CRCL 20; 0 failed refits.
- **mechanistic, learned curve:** bootstrap intervals cover the true typical CL at 29 to 36 of 40 data sets over the grid, least at WT 50, CRCL 60; 0 failed refits.
- **Held-out 90% prediction intervals** cover truth 0.899, network 0.890, mechanistic 0.895 of the observations, averaged over the data sets.
- **Held-out marginal NLL, network minus mechanistic:** median 3.7, range -3.9 to 13.1.
<!-- findings:end -->

## Gates

<!-- gates:start -->
| gate | declared | measured | verdict |
|:---|:---|:---|:---|
| K0 harness | the truth's held-out 90% prediction-interval coverage, averaged over the 100 data sets, lies in [0.885, 0.915], and every parameter interval of the mechanistic fit (shared and mechanistic-only) covers in the band over 100 data sets | truth's held-out coverage 0.899; every mechanistic interval in 84-95 of 100 | pass |
| C1 conditional parameters | every shared parameter's interval from the network fit covers in the band over 100 data sets | every shared parameter in 84-95 of 100 | pass |
| C2 learned curve | the network's bootstrap interval for the typical clearance covers the truth's in the band over 40 data sets at every grid point; the mechanistic model's bootstrap intervals are reported beside it | network bootstrap coverage 8 to 36 of 40 over the grid (region 32-39) | FAIL |
| C3 prediction | the network's held-out 90% prediction-interval coverage, averaged over the 100 data sets, is within 0.02 of the truth's | network 0.890 against the truth's 0.899 | pass |
<!-- gates:end -->

![Coverage of the parameter intervals and of the bootstrap intervals of the learned typical clearance](assets/neural_calibration_coverage.svg)

## The parameters beside the network

<!-- parameters:start -->
| parameter | truth | network covers | network mean estimate | mechanistic covers | mechanistic mean estimate | network misses: interval below / above the truth |
|:---|---:|---:|---:|---:|---:|---:|
| V | 20 | 90/100 | 20.04 | 90/100 | 20.05 | 3 / 7 |
| Ka | 1.2 | 95/100 | 1.2 | 95/100 | 1.2 | 3 / 2 |
| SIGMA_ADD | 0.05 | 87/100 | 0.04977 | 87/100 | 0.04978 | 7 / 6 |
| SIGMA_PROP | 0.1 | 86/100 | 0.09983 | 86/100 | 0.09982 | 6 / 8 |
| omega_variance[ETA_CL] | 0.09 | 87/100 | 0.08779 | 90/100 | 0.08837 | 11 / 2 |
| omega_covariance[ETA_V,ETA_CL] | 0.01 | 88/100 | 0.01149 | 92/100 | 0.01134 | 6 / 6 |
| omega_variance[ETA_V] | 0.09 | 90/100 | 0.08892 | 90/100 | 0.08893 | 7 / 3 |
| omega_covariance[ETA_KA,ETA_CL] | 0 | 91/100 | 0.00125 | 92/100 | 0.001354 | 4 / 5 |
| omega_covariance[ETA_KA,ETA_V] | 0 | 88/100 | -0.001932 | 88/100 | -0.001916 | 11 / 1 |
| omega_variance[ETA_KA] | 0.16 | 88/100 | 0.156 | 89/100 | 0.156 | 11 / 1 |
| CL | 4 | - | - | 92/100 | 4.046 | - |
| THETA_WT | 0.75 | - | - | 90/100 | 0.7468 | - |
| F0 | 0.3 | - | - | 94/100 | 0.2923 | - |
| C50 | 55 | - | - | 91/100 | 55.98 | - |
<!-- parameters:end -->

## The learned clearance

![Typical clearance on two slices with each data set's bootstrap band](assets/neural_calibration_curves.svg)

<!-- curve:start -->
| grid point | true typical CL (L/h) | network covers | mechanistic covers |
|:---|---:|---:|---:|
| WT 50, CRCL 20 | 1.186 | 18/40 | 33/40 |
| WT 50, CRCL 60 | 2.115 | 31/40 | 29/40 |
| WT 50, CRCL 130 | 2.778 | 30/40 | 36/40 |
| WT 70, CRCL 20 | 1.527 | 24/40 | 31/40 |
| WT 70, CRCL 60 | 2.722 | 11/40 | 34/40 |
| WT 70, CRCL 130 | 3.575 | 36/40 | 35/40 |
| WT 100, CRCL 20 | 1.995 | 8/40 | 35/40 |
| WT 100, CRCL 60 | 3.556 | 33/40 | 36/40 |
| WT 100, CRCL 130 | 4.671 | 31/40 | 35/40 |
| WT 114, CRCL 17, AGE 20, ALB 29 | 2.082 | 13/40 | 35/40 |
<!-- curve:end -->

Bias against spread, as shares of the true typical CL (the data-set fits of the 40 bootstrap data
sets):

<!-- bias:start -->
| grid point | network (weights held): mean fit vs truth | network (weights held): SD over data sets | network (weights held): bootstrap SD | network (weights held): band below / above truth | mechanistic: mean fit vs truth | mechanistic: SD over data sets | mechanistic: bootstrap SD | mechanistic: band below / above truth |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| WT 50, CRCL 20 | +19.7% | 10.7% | 10.7% | 0 / 22 | +1.9% | 8.1% | 7.9% | 4 / 3 |
| WT 50, CRCL 60 | -5.1% | 5.8% | 6.5% | 9 / 0 | +1.5% | 5.7% | 4.8% | 5 / 6 |
| WT 50, CRCL 130 | +8.4% | 5.9% | 7.6% | 0 / 10 | +0.9% | 4.5% | 4.5% | 2 / 2 |
| WT 70, CRCL 20 | +13.4% | 7.8% | 8.1% | 0 / 16 | +1.3% | 7.6% | 7.2% | 3 / 6 |
| WT 70, CRCL 60 | -9.1% | 3.6% | 4.3% | 29 / 0 | +0.9% | 4.1% | 3.4% | 3 / 3 |
| WT 70, CRCL 130 | +2.5% | 4.3% | 5.6% | 0 / 4 | +0.3% | 3.3% | 3.1% | 1 / 4 |
| WT 100, CRCL 20 | +20.6% | 8.0% | 8.9% | 0 / 32 | +0.8% | 8.1% | 7.5% | 2 / 3 |
| WT 100, CRCL 60 | -4.3% | 3.6% | 4.7% | 7 / 0 | +0.3% | 4.0% | 3.7% | 3 / 1 |
| WT 100, CRCL 130 | +2.8% | 4.5% | 5.5% | 1 / 8 | -0.2% | 4.0% | 3.6% | 3 / 2 |
| WT 114, CRCL 17, AGE 20, ALB 29 | +29.8% | 13.4% | 17.6% | 0 / 27 | +0.3% | 10.4% | 9.7% | 2 / 3 |
<!-- bias:end -->

## Held-out prediction

![Held-out observations' PIT under each model](assets/neural_calibration_pit.svg)

## Every fit

<!-- fits:start -->
| arm | data-set fits | stops | uncertainty qualified | median s | bootstrap refits | refit stops | refit median s |
|:---|---:|:---|---:|---:|---:|:---|---:|
| network (weights held) | 100/100 | budget 2, converged 29, no_step 69 | 0/100 | 9.8 | 1600/1600 | budget 73, converged 382, no_step 1145 | 10.9 |
| mechanistic | 100/100 | converged 65, no_step 35 | 62/100 | 3.5 | 1600/1600 | budget 1, converged 1104, no_step 495 | 3.4 |
<!-- fits:end -->

## What this does not show

- **No dynamics network.** The study does not measure a network inside a `generic_ode` right-hand
  side. Those fits take 33 to 50 minutes each, so a bootstrap of them is out of this budget.
- **One scenario, one network size, one penalty.** The results are not a general claim about
  network uncertainty.
- **No conditional interval for the learned function.** The weight-conditional uncertainty gives
  none, which is why the bootstrap is measured. Nothing here makes the bootstrap the production
  route.
