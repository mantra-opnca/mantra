# Longitudinal FREM: the weight/paracetamol example (issue #212, Stage 2)

Stage 2 of issue #212 models a covariate that changes over time and is measured with error, jointly
with the response it drives (`docs/frem.md`, "Longitudinal FREM"). This page is the worked example
and its recovery study. The exactness checks of the same contract run on every commit:
[`exactness/README.md`](exactness/README.md) covers the linear oracle, prediction, the coupled
solve and its derivatives, overlapping pathways, sparse-design identification and the refusals.

## The example and what it takes from the paper

Krzyzanski et al. (2019, AAPS J 21:68) model paracetamol in neonates with body weight both a
measured covariate and a dynamic process. This example follows its joint construction:

- **Weight:** `dBW/dt = KIN_i - KOUT BW`, `BW(0) = BW0_i`, with log-normal random effects on the
  birth weight and on the input rate, measured with additive error.
- **PK:** one compartment, `dA/dt = I(t) - CL(t)/V(t) A`, with
  `CL(t) = CL0 (BW(t)/3.226)^BWCL exp(eta_CL)` and `V(t) = V0 (BW(t)/3.226)^BWV exp(eta_V)`,
  proportional error.
- **Dosing:** nine 30-minute infusions of 40 mg every 8 h, the first between 24 h and 96 h after
  birth.
- **Sampling:** concentrations at 0.5 to 8 h after the first dose and at 0.5 to 24 h after the
  last.
- **Values:** CL0, V0, BWCL, BWV, the PK variances and both errors are the paper's estimates; W0
  and the birth-weight variance are its weight model's; Omega is diagonal, as in the paper.

The model is a composition (`fixtures/weight_pk/weight_pk.composition.json`, issue #34). A weight
child's output drives the PK child's weight input, and `mantra compose` flattens the two into one
`generic_ode`. Its `frem` trajectory declares the weight state, its measurement endpoint, its
random effects, its window and the structural pathway (`pk.BWCL`, `pk.BWV`). The PK child alone,
reading weight as data, is the control.

**Simplified:**

- **Constant rates.** The paper's input and loss rates vary with time (a delayed, exponentially
  growing `k_in(t)` and a saturating `k_out(t)`, giving the postnatal weight dip and regain).
  Here they are constant: the grammar has no time leaf (issue #303 adds one), and a clock state
  would be another state the trajectory reads, which a trajectory may not. `KIN` and `KOUT` are chosen for a gain of
  about 30 g a day.
- **No covariates on the weight model.** The paper's gestational age, sex and delivery mode are
  left out.
- **Time from birth.** The paper's time-since-dose with postnatal age is replaced by time from
  birth.
- **Held parameters.** `KOUT` is held, as the paper fixed most of its weight model: over a week the
  weight is nearly linear, and `KIN` and `KOUT` are hardly told apart. The reference weight is
  held.

The data are synthetic, from `validation/scripts/frem_weight_pk.py`. Weight comes from its closed
form; the concentrations come from scipy's DOP853 method at a relative tolerance of `1e-12`. No
code is shared with the engine. The full run on this page (at `e2b496ae`) integrated them with
scipy's Radau method at `1e-10`, which moved its results in the last digits from one process to
the next; the two agree to about `1e-10` relative.

## The arms

Every replicate is fitted four ways with the default `Rtr` and its default uncertainty:

| arm | model | weight is |
|---|---|---|
| joint (FREM) | the composition with its `frem` trajectory | a trajectory measured with error, fitted with the PK |
| baseline only | the PK child | the last weight at or before the first dose, constant |
| interpolation | the PK child, `smooth` linear imputation | the measured weights, interpolated and read as known |
| plug-in (ipp) | `mantra compose-stage ipp` | each subject's weight trajectory at its empirical Bayes modes from a weight-only fit, frozen |

Scenarios:
- **rich:** a weight every day from birth.
- **sparse:** birth and the first dose, the paper's design. With two weights per subject, the
  weight variances and the measurement error are not identified apart (the exactness page's
  identification section). The sparse scenario therefore holds the input rate's variance at its
  value, as the paper did. Its interpolation arm is its baseline arm: with no weight after the
  first dose, the interpolated weight is the first-dose weight over every concentration. The two
  arms fit the same model by different paths (a constant against a series), and their mean
  estimates agree to within `1e-5`, relative.

Tolerances were declared before the first run and apply to the joint arm: relative bias of a fixed
effect or residual within 10% (rich) or 15% (sparse), of a variance within 25% or 30%, and coverage
of the 95% interval within `[0.88, 0.99]` or `[0.85, 0.99]`. The controls are reported without a
verdict. Failed and unconverged fits stay in every denominator; a failed fit counts as a miss in
coverage.

## Verdicts

<!-- verdicts:start -->
22 of 23 joint-arm verdicts hold.

| scenario | estimand | relative bias | tolerance | coverage | tolerance | verdict |
|---|---|---:|---:|---:|---:|---:|
| rich | CL0 | +0.3% | ±10% | 0.97 | [0.88, 0.99] | holds |
| rich | V0 | +0.3% | ±10% | 0.99 | [0.88, 0.99] | holds |
| rich | BWCL | +1.0% | ±10% | 0.98 | [0.88, 0.99] | holds |
| rich | BWV | +1.0% | ±10% | 0.93 | [0.88, 0.99] | holds |
| rich | SIGMA_PROP | -0.2% | ±10% | 0.96 | [0.88, 0.99] | holds |
| rich | omega_variance[ETA_CL] | -4.2% | ±25% | 0.92 | [0.88, 0.99] | holds |
| rich | omega_variance[ETA_V] | -7.8% | ±25% | 0.90 | [0.88, 0.99] | holds |
| rich | W0 | -0.1% | ±10% | 0.93 | [0.88, 0.99] | holds |
| rich | KIN | -0.3% | ±10% | 0.97 | [0.88, 0.99] | holds |
| rich | SIGMA_BW | +0.6% | ±10% | 0.93 | [0.88, 0.99] | holds |
| rich | omega_variance[ETA_BW0] | -3.7% | ±25% | 0.93 | [0.88, 0.99] | holds |
| rich | omega_variance[ETA_KIN] | -2.8% | ±25% | 0.84 | [0.88, 0.99] | **misses** |
| sparse | CL0 | +0.3% | ±15% | 0.95 | [0.85, 0.99] | holds |
| sparse | V0 | -0.3% | ±15% | 0.97 | [0.85, 0.99] | holds |
| sparse | BWCL | -1.4% | ±15% | 0.93 | [0.85, 0.99] | holds |
| sparse | BWV | +1.9% | ±15% | 0.97 | [0.85, 0.99] | holds |
| sparse | SIGMA_PROP | -0.4% | ±15% | 0.94 | [0.85, 0.99] | holds |
| sparse | omega_variance[ETA_CL] | -1.9% | ±30% | 0.92 | [0.85, 0.99] | holds |
| sparse | omega_variance[ETA_V] | -3.7% | ±30% | 0.94 | [0.85, 0.99] | holds |
| sparse | W0 | +0.1% | ±15% | 0.94 | [0.85, 0.99] | holds |
| sparse | KIN | -0.6% | ±15% | 0.93 | [0.85, 0.99] | holds |
| sparse | SIGMA_BW | -2.5% | ±15% | 0.98 | [0.85, 0.99] | holds |
| sparse | omega_variance[ETA_BW0] | -2.9% | ±30% | 0.91 | [0.85, 0.99] | holds |
<!-- verdicts:end -->

## What the run shows

<!-- findings:start -->
- **Joint (FREM).** 22 of 23 verdicts hold, and every PK fixed effect is within 1.9% of its truth in both designs. The one miss is the coverage of the rich design's input-rate variance by the declared natural-scale interval (0.84); its interval on the chart covers 0.90.
- **Baseline weight** understates both weight exponents in both designs (relative bias -14% to -10%): the baseline is one weight measured with error, and the weight keeps changing after it.
- **Interpolated weight** reads measurement error as weight. In the rich design it attenuates the clearance exponent by 35%, and its interval covers the truth in 0.18 of replicates.
- **The frozen plug-in matches the joint model on this design.** Its PK fixed effects are within 0.9%, its standard errors are 0.90 to 1.11 of the estimates' spread, and its coverage is at least 0.91. Weight is measured precisely here (an error SD of 0.135 kg on a birth weight of 3.61 kg), so each subject's weight curve is well determined from the weights alone and freezing it costs little. On this design the joint model's gain over a two-stage plug-in is one fit and history-conditioned prediction, not better PK estimates.
<!-- findings:end -->

## Recovery

<!-- recovery:start -->
**rich** (100 replicates of 60 subjects)

| arm | estimand | truth | mean | relative bias | RMSE | 95% coverage | failed / unconverged |
|---|---|---:|---:|---:|---:|---:|---:|
| joint (FREM) | CL0 | 0.556 | 0.5574 | +0.3% | 0.0295 | 0.97 | 0 / 0 |
| joint (FREM) | V0 | 3.51 | 3.52 | +0.3% | 0.13 | 0.99 | 0 / 0 |
| joint (FREM) | BWCL | 1.67 | 1.686 | +1.0% | 0.23 | 0.98 | 0 / 0 |
| joint (FREM) | BWV | 1.11 | 1.121 | +1.0% | 0.223 | 0.93 | 0 / 0 |
| joint (FREM) | SIGMA_PROP | 0.166 | 0.1657 | -0.2% | 0.00429 | 0.96 | 0 / 0 |
| joint (FREM) | omega_variance[ETA_CL] | 0.0925 | 0.0886 | -4.2% | 0.0162 | 0.92 | 0 / 0 |
| joint (FREM) | omega_variance[ETA_V] | 0.0315 | 0.02904 | -7.8% | 0.0068 | 0.90 | 0 / 0 |
| joint (FREM) | W0 | 3.61 | 3.608 | -0.1% | 0.0428 | 0.93 | 0 / 0 |
| joint (FREM) | KIN | 0.0085 | 0.008478 | -0.3% | 0.000349 | 0.97 | 0 / 0 |
| joint (FREM) | SIGMA_BW | 0.135 | 0.1358 | +0.6% | 0.00623 | 0.93 | 0 / 0 |
| joint (FREM) | omega_variance[ETA_BW0] | 0.00962 | 0.00926 | -3.7% | 0.00166 | 0.93 | 0 / 0 |
| joint (FREM) | omega_variance[ETA_KIN] | 0.0841 | 0.08176 | -2.8% | 0.0199 | 0.84 | 0 / 0 |
| baseline only | CL0 | 0.556 | 0.5946 | +6.9% | 0.056 | 0.80 | 0 / 4 |
| baseline only | V0 | 3.51 | 3.622 | +3.2% | 0.166 | 0.89 | 0 / 4 |
| baseline only | BWCL | 1.67 | 1.437 | -14.0% | 0.468 | 0.91 | 0 / 4 |
| baseline only | BWV | 1.11 | 0.9625 | -13.3% | 0.29 | 0.90 | 0 / 4 |
| baseline only | SIGMA_PROP | 0.166 | 0.1687 | +1.6% | 0.00516 | 0.90 | 0 / 4 |
| baseline only | omega_variance[ETA_CL] | 0.0925 | 0.09174 | -0.8% | 0.0165 | 0.91 | 0 / 4 |
| baseline only | omega_variance[ETA_V] | 0.0315 | 0.03016 | -4.3% | 0.00636 | 0.94 | 0 / 4 |
| interpolation | CL0 | 0.556 | 0.6099 | +9.7% | 0.0637 | 0.48 | 0 / 0 |
| interpolation | V0 | 3.51 | 3.65 | +4.0% | 0.184 | 0.81 | 0 / 0 |
| interpolation | BWCL | 1.67 | 1.093 | -34.6% | 0.623 | 0.18 | 0 / 0 |
| interpolation | BWV | 1.11 | 0.8486 | -23.5% | 0.318 | 0.67 | 0 / 0 |
| interpolation | SIGMA_PROP | 0.166 | 0.1673 | +0.8% | 0.00447 | 0.95 | 0 / 0 |
| interpolation | omega_variance[ETA_CL] | 0.0925 | 0.09193 | -0.6% | 0.0162 | 0.92 | 0 / 0 |
| interpolation | omega_variance[ETA_V] | 0.0315 | 0.03 | -4.8% | 0.00649 | 0.93 | 0 / 0 |
| plug-in (ipp) | CL0 | 0.556 | 0.5566 | +0.1% | 0.0299 | 0.95 | 0 / 0 |
| plug-in (ipp) | V0 | 3.51 | 3.523 | +0.4% | 0.13 | 0.99 | 0 / 0 |
| plug-in (ipp) | BWCL | 1.67 | 1.684 | +0.8% | 0.232 | 0.97 | 0 / 0 |
| plug-in (ipp) | BWV | 1.11 | 1.112 | +0.2% | 0.221 | 0.94 | 0 / 0 |
| plug-in (ipp) | SIGMA_PROP | 0.166 | 0.1661 | +0.1% | 0.00427 | 0.97 | 0 / 0 |
| plug-in (ipp) | omega_variance[ETA_CL] | 0.0925 | 0.08945 | -3.3% | 0.0161 | 0.92 | 0 / 0 |
| plug-in (ipp) | omega_variance[ETA_V] | 0.0315 | 0.02931 | -6.9% | 0.0067 | 0.90 | 0 / 0 |

**sparse** (100 replicates of 60 subjects)

| arm | estimand | truth | mean | relative bias | RMSE | 95% coverage | failed / unconverged |
|---|---|---:|---:|---:|---:|---:|---:|
| joint (FREM) | CL0 | 0.556 | 0.5579 | +0.3% | 0.0328 | 0.95 | 0 / 1 |
| joint (FREM) | V0 | 3.51 | 3.501 | -0.3% | 0.141 | 0.97 | 0 / 1 |
| joint (FREM) | BWCL | 1.67 | 1.647 | -1.4% | 0.308 | 0.93 | 0 / 1 |
| joint (FREM) | BWV | 1.11 | 1.131 | +1.9% | 0.23 | 0.97 | 0 / 1 |
| joint (FREM) | SIGMA_PROP | 0.166 | 0.1654 | -0.4% | 0.00436 | 0.94 | 0 / 1 |
| joint (FREM) | omega_variance[ETA_CL] | 0.0925 | 0.09075 | -1.9% | 0.0195 | 0.92 | 0 / 1 |
| joint (FREM) | omega_variance[ETA_V] | 0.0315 | 0.03033 | -3.7% | 0.00668 | 0.94 | 0 / 1 |
| joint (FREM) | W0 | 3.61 | 3.612 | +0.1% | 0.0464 | 0.94 | 0 / 1 |
| joint (FREM) | KIN | 0.0085 | 0.008446 | -0.6% | 0.000496 | 0.93 | 0 / 1 |
| joint (FREM) | SIGMA_BW | 0.135 | 0.1316 | -2.5% | 0.016 | 0.98 | 0 / 1 |
| joint (FREM) | omega_variance[ETA_BW0] | 0.00962 | 0.00934 | -2.9% | 0.00194 | 0.91 | 0 / 1 |
| baseline only | CL0 | 0.556 | 0.5877 | +5.7% | 0.0516 | 0.83 | 0 / 2 |
| baseline only | V0 | 3.51 | 3.58 | +2.0% | 0.15 | 0.94 | 0 / 2 |
| baseline only | BWCL | 1.67 | 1.43 | -14.3% | 0.516 | 0.85 | 0 / 2 |
| baseline only | BWV | 1.11 | 0.9961 | -10.3% | 0.244 | 0.95 | 0 / 2 |
| baseline only | SIGMA_PROP | 0.166 | 0.1683 | +1.4% | 0.00508 | 0.93 | 0 / 2 |
| baseline only | omega_variance[ETA_CL] | 0.0925 | 0.09292 | +0.4% | 0.0188 | 0.93 | 0 / 2 |
| baseline only | omega_variance[ETA_V] | 0.0315 | 0.03154 | +0.1% | 0.00654 | 0.95 | 0 / 2 |
| interpolation | CL0 | 0.556 | 0.5877 | +5.7% | 0.0516 | 0.83 | 0 / 0 |
| interpolation | V0 | 3.51 | 3.58 | +2.0% | 0.15 | 0.94 | 0 / 0 |
| interpolation | BWCL | 1.67 | 1.43 | -14.3% | 0.516 | 0.85 | 0 / 0 |
| interpolation | BWV | 1.11 | 0.9961 | -10.3% | 0.244 | 0.95 | 0 / 0 |
| interpolation | SIGMA_PROP | 0.166 | 0.1683 | +1.4% | 0.00508 | 0.93 | 0 / 0 |
| interpolation | omega_variance[ETA_CL] | 0.0925 | 0.09292 | +0.4% | 0.0188 | 0.93 | 0 / 0 |
| interpolation | omega_variance[ETA_V] | 0.0315 | 0.03154 | +0.1% | 0.00654 | 0.95 | 0 / 0 |
| plug-in (ipp) | CL0 | 0.556 | 0.5564 | +0.1% | 0.0341 | 0.95 | 0 / 0 |
| plug-in (ipp) | V0 | 3.51 | 3.506 | -0.1% | 0.144 | 0.96 | 0 / 0 |
| plug-in (ipp) | BWCL | 1.67 | 1.654 | -0.9% | 0.334 | 0.91 | 0 / 0 |
| plug-in (ipp) | BWV | 1.11 | 1.117 | +0.6% | 0.232 | 0.98 | 0 / 0 |
| plug-in (ipp) | SIGMA_PROP | 0.166 | 0.1667 | +0.4% | 0.00452 | 0.94 | 0 / 0 |
| plug-in (ipp) | omega_variance[ETA_CL] | 0.0925 | 0.09567 | +3.4% | 0.0195 | 0.96 | 0 / 0 |
| plug-in (ipp) | omega_variance[ETA_V] | 0.0315 | 0.03151 | +0.0% | 0.00656 | 0.94 | 0 / 0 |
<!-- recovery:end -->

## Is the uncertainty carried?

An arm that freezes or interpolates the trajectory reports the PK's standard errors as if the
weights were known. The ratio of the mean reported standard error to the empirical standard
deviation of the estimates shows whether the interval carries the trajectory's uncertainty.

<!-- uncertainty:start -->
**rich**

| arm | estimand | mean reported SE | empirical SD | ratio |
|---|---|---:|---:|---:|
| joint (FREM) | CL0 | 0.0309 | 0.0296 | 1.04 |
| joint (FREM) | V0 | 0.138 | 0.13 | 1.06 |
| joint (FREM) | BWCL | 0.261 | 0.231 | 1.13 |
| joint (FREM) | BWV | 0.211 | 0.224 | 0.94 |
| baseline only | CL0 | 0.0391 | 0.0407 | 0.96 |
| baseline only | V0 | 0.144 | 0.122 | 1.18 |
| baseline only | BWCL | 0.398 | 0.408 | 0.98 |
| baseline only | BWV | 0.241 | 0.251 | 0.96 |
| interpolation | CL0 | 0.0299 | 0.0341 | 0.88 |
| interpolation | V0 | 0.13 | 0.12 | 1.08 |
| interpolation | BWCL | 0.193 | 0.236 | 0.81 |
| interpolation | BWV | 0.179 | 0.183 | 0.98 |
| plug-in (ipp) | CL0 | 0.0308 | 0.03 | 1.03 |
| plug-in (ipp) | V0 | 0.138 | 0.13 | 1.07 |
| plug-in (ipp) | BWCL | 0.258 | 0.233 | 1.11 |
| plug-in (ipp) | BWV | 0.21 | 0.223 | 0.94 |

**sparse**

| arm | estimand | mean reported SE | empirical SD | ratio |
|---|---|---:|---:|---:|
| joint (FREM) | CL0 | 0.0329 | 0.0329 | 1.00 |
| joint (FREM) | V0 | 0.149 | 0.142 | 1.05 |
| joint (FREM) | BWCL | 0.299 | 0.309 | 0.97 |
| joint (FREM) | BWV | 0.236 | 0.23 | 1.03 |
| baseline only | CL0 | 0.0396 | 0.0409 | 0.97 |
| baseline only | V0 | 0.148 | 0.133 | 1.11 |
| baseline only | BWCL | 0.399 | 0.459 | 0.87 |
| baseline only | BWV | 0.245 | 0.217 | 1.13 |
| interpolation | CL0 | 0.0396 | 0.0409 | 0.97 |
| interpolation | V0 | 0.148 | 0.133 | 1.11 |
| interpolation | BWCL | 0.399 | 0.459 | 0.87 |
| interpolation | BWV | 0.245 | 0.217 | 1.13 |
| plug-in (ipp) | CL0 | 0.034 | 0.0342 | 0.99 |
| plug-in (ipp) | V0 | 0.151 | 0.145 | 1.04 |
| plug-in (ipp) | BWCL | 0.302 | 0.335 | 0.90 |
| plug-in (ipp) | BWV | 0.238 | 0.233 | 1.02 |
<!-- uncertainty:end -->

## Variance intervals

The declared interval for a variance is symmetric on the natural scale. A variance estimate from 60
subjects is skewed, so the same fits' intervals on the variance's chart (the log of its Cholesky
diagonal) are reported beside it. They do not enter a verdict.

<!-- variance_coverage:start -->
| scenario | arm | estimand | natural scale (declared) | chart |
|---|---|---|---:|---:|
| rich | joint (FREM) | omega_variance[ETA_CL] | 0.92 | 0.92 |
| rich | joint (FREM) | omega_variance[ETA_V] | 0.90 | 0.96 |
| rich | joint (FREM) | omega_variance[ETA_BW0] | 0.93 | 0.98 |
| rich | joint (FREM) | omega_variance[ETA_KIN] | 0.84 | 0.90 |
| rich | baseline only | omega_variance[ETA_CL] | 0.91 | 0.92 |
| rich | baseline only | omega_variance[ETA_V] | 0.94 | 0.97 |
| rich | interpolation | omega_variance[ETA_CL] | 0.92 | 0.92 |
| rich | interpolation | omega_variance[ETA_V] | 0.93 | 0.96 |
| rich | plug-in (ipp) | omega_variance[ETA_CL] | 0.92 | 0.91 |
| rich | plug-in (ipp) | omega_variance[ETA_V] | 0.90 | 0.96 |
| sparse | joint (FREM) | omega_variance[ETA_CL] | 0.92 | 0.92 |
| sparse | joint (FREM) | omega_variance[ETA_V] | 0.94 | 0.94 |
| sparse | joint (FREM) | omega_variance[ETA_BW0] | 0.91 | 0.95 |
| sparse | baseline only | omega_variance[ETA_CL] | 0.93 | 0.93 |
| sparse | baseline only | omega_variance[ETA_V] | 0.95 | 0.95 |
| sparse | interpolation | omega_variance[ETA_CL] | 0.93 | 0.93 |
| sparse | interpolation | omega_variance[ETA_V] | 0.95 | 0.95 |
| sparse | plug-in (ipp) | omega_variance[ETA_CL] | 0.96 | 0.95 |
| sparse | plug-in (ipp) | omega_variance[ETA_V] | 0.94 | 0.96 |
<!-- variance_coverage:end -->

<!-- figures:start -->
![Relative bias of the PK estimates by arm.](assets/recovery-bias.svg)

*Relative bias of the PK estimates by arm.*

![Mean reported standard error over the empirical standard deviation: below one, the interval does not carry the trajectory's uncertainty.](assets/recovery-uncertainty.svg)

*Mean reported standard error over the empirical standard deviation: below one, the interval does not carry the trajectory's uncertainty.*

![History-conditioned prediction of one subject: prospective from the records up to the first dose, and retrospective.](assets/prediction.svg)

*History-conditioned prediction of one subject: prospective from the records up to the first dose, and retrospective.*
<!-- figures:end -->

## Runtime and memory

<!-- runtime:start -->
| scenario | arm | median wall seconds | median peak RSS (MiB) |
|---|---|---:|---:|
| rich | joint (FREM) | 72.1 | 71 |
| rich | baseline only | 1.44 | 37 |
| rich | interpolation | 26.2 | 40 |
| rich | plug-in (ipp) | 41.3 | 50 |
| sparse | joint (FREM) | 68.6 | 68 |
| sparse | baseline only | 1.39 | 37 |
| sparse | interpolation | 22 | 40 |
| sparse | plug-in (ipp) | 36.9 | 49 |
<!-- runtime:end -->

## Failures

<!-- failures:start -->
No fit failed.
<!-- failures:end -->

## What is not here

- No time-varying rates (above), and no treatment-driven weight change or feedback from the
  response: compilation refuses both by name.
- Not a comparison with the paper's estimates: its data are not public.
- No claim that the joint model estimates better than a two-stage plug-in in general: here it
  does not. The baseline and interpolation controls show where measured-with-error weights bias
  the PK estimates, or overstate their certainty, on this design.

<!-- evidence-tier: full -->
