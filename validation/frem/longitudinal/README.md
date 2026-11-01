# Longitudinal FREM: the weight/paracetamol example (issue #212, Stage 2)

Stage 2 of issue #212 models a covariate that changes over time and is measured with error, jointly
with the response it drives (`docs/frem.md`, "Longitudinal FREM"). This page is the worked example
and its recovery study. The exactness checks of the same contract run on every commit:
[`exactness/README.md`](exactness/README.md) covers the linear oracle, prediction, the coupled
solve and its derivatives, overlapping pathways, sparse-design identification and the refusals.

## The example and what it takes from the paper

Krzyzanski et al. (2019, AAPS J 21:68) model paracetamol in neonates with body weight both a
measured covariate and a dynamic process. This example follows its joint construction:

- **Weight:** the paper's turnover model with rates that vary with postnatal age `t`:
  `dBW/dt = kin(t) - kout(t) BW` from `BW(0) = BW0_i` at birth, with
  `kin(t) = H(t - TLAG_i) KINBASE_i exp(KINPNA t)` and
  `kout(t) = KOUTMAX t^-HILL / (T50^-HILL + t^-HILL) + KOUTBASE exp(KOUTPNA t)` (Eq. 9). The loss
  rate is near `KOUTMAX` at birth and fades after about two days, and the input starts at the lag,
  so the weight falls by about 8% and then regains, as in the paper. Log-normal random
  effects act on the birth weight, the input rate and the lag `TLAG_i = TLAGV exp(ETA_TLAG)`;
  weight is measured with additive error.
- **Time:** each subject's own axis starts at the first dose. Birth is a `BIRTH` marker 24 to 96 h
  earlier, where the subject's state starts (issue #303's signed timeline), and the weight child
  reads its age as `time_since` that marker.
- **PK:** one compartment, `dA/dt = I(t) - CL(t)/V(t) A`, with
  `CL(t) = CL0 (BW(t)/3.226)^BWCL exp(eta_CL)` and `V(t) = V0 (BW(t)/3.226)^BWV exp(eta_V)`,
  proportional error.
- **Dosing:** nine 30-minute infusions of 40 mg every 8 h, the first between 24 h and 96 h after
  birth.
- **Sampling:** concentrations at 0.5 to 8 h after the first dose and at 0.5 to 24 h after the
  last.
- **Values:** CL0, V0, BWCL, BWV, the PK variances and both errors are the paper's estimates; the
  weight model's values and its birth-weight, input-rate and lag variances are its Table III; Omega
  is diagonal, as in the paper.

The model is a composition (`fixtures/weight_pk/weight_pk.composition.json`, issue #34). A weight
child's output drives the PK child's weight input, and `mantra compose` flattens the two into one
`generic_ode`. Its `frem` trajectory declares the weight state, its measurement endpoint, its
random effects, its time origin (each subject's state start, `{"anchor": "state_start"}`), its
window and the structural pathway (`pk.BWCL`, `pk.BWV`). The PK child alone, reading weight as
data, is the control.

The input's switch at `TLAG_i` is a jump in the dynamics whose instant moves with `ETA_TLAG`. A
weight's prediction then has a kink in that instant where it crosses the weight's time, and the
daily weights sit at 24 and 48 h, next to the paper's 48 h lag: a subject's conditional mode can
sit at that kink with a one-sided curvature. The FREM package therefore declares the switch's
smoothing (`"smoothing": {"width": 6, "unit": "h"}`, issue #303), the step averaged over a 6-hour
window, an approximation of the paper's model. The simulator uses the paper's exact switch, and the
same package without the smoothing is fitted beside it as a control. Smoothing moves a weight by
under 0.1%, against a measurement error SD of `0.1345` kg ([exactness](exactness/README.md)).

**Simplified:**

- **No covariates on the weight model.** The paper's gestational age, sex and delivery mode are
  left out; every subject has the vaginal-delivery lag.
- **Fewer weight random effects.** The paper's random effects on `KOUTMAX`, `KOUTBASE` and `T50`
  are left out.
- **Held parameters.** As in the paper, which took its weight model from an earlier study, the
  rates' shape parameters (`KINPNA`, `KOUTMAX`, `KOUTBASE`, `KOUTPNA`, `T50`, `HILL`, `TLAGV`), the
  lag's variance and the input rate's variance are held. The reference weight is held. Held parameters are left out of every
  derivative (issue #320).
- **`KOUTBASE`.** The paper's Table III prints `koutbase` as `4.82e-7 1/h`, with a footnote that
  its code carried it as `0.0001 theta`. This example uses the printed value. The two readings put a
  weight within 2% of each other over this design ([exactness](exactness/README.md); they part
  after about a week, where `exp(KOUTPNA t)` takes over); under both the weight dips and regains.
- **Corrected transcription.** The first version of this example (c1e8b055) had the loss rate's
  Hill term upside down (`t^HILL / (T50^HILL + t^HILL)`, rising with age): its weights fell
  throughout the window and never regained. Its smoke report was replaced and its full study was
  stopped before it finished, so no result on this page comes from it.

The data are synthetic, from `validation/scripts/frem_weight_pk.py`: weight and concentration
integrated together by scipy's DOP853 method at a relative tolerance of `1e-12`, piece by piece
between birth, the switch, each infusion's start and end, and each record. No code is shared with
the engine. The same script writes the fixtures the exactness checks read (`--check` fails when a
committed one differs).

## The arms

Every replicate is fitted five ways with the default `Rtr` and its default uncertainty:

| arm | model | weight is |
|---|---|---|
| joint (FREM) | the composition with its `frem` trajectory, switch smoothed | a trajectory measured with error, fitted with the PK |
| joint, exact switch | the same package without the smoothing, on the first 20 replicates of each scenario | the same, with the data's own switch (a control) |
| baseline only | the PK child | the last weight at or before the first dose, constant |
| interpolation | the PK child, `smooth` linear imputation | the measured weights, interpolated and read as known |
| plug-in (ipp) | `mantra compose-stage ipp` | each subject's weight trajectory at its empirical Bayes modes from a weight-only fit, frozen |

Scenarios:
- **rich:** a weight every day from birth.
- **sparse:** birth and the first dose, the paper's design. With two weights per subject, the
  weight variances and the measurement error are not identified apart (the exactness page's
  identification section); the input rate's variance is held in both scenarios. Its interpolation arm is its baseline arm: with no weight after the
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
22 of 22 joint-arm verdicts hold.

| scenario | estimand | relative bias | tolerance | coverage | tolerance | verdict |
|---|---|---:|---:|---:|---:|---:|
| rich | CL0 | +0.4% | ±10% | 0.96 | [0.88, 0.99] | holds |
| rich | V0 | -0.6% | ±10% | 0.94 | [0.88, 0.99] | holds |
| rich | BWCL | -0.4% | ±10% | 0.94 | [0.88, 0.99] | holds |
| rich | BWV | +2.9% | ±10% | 0.96 | [0.88, 0.99] | holds |
| rich | SIGMA_PROP | -0.2% | ±10% | 0.98 | [0.88, 0.99] | holds |
| rich | omega_variance[ETA_CL] | -1.5% | ±25% | 0.95 | [0.88, 0.99] | holds |
| rich | omega_variance[ETA_V] | +1.8% | ±25% | 0.95 | [0.88, 0.99] | holds |
| rich | W0 | +0.0% | ±10% | 0.93 | [0.88, 0.99] | holds |
| rich | KINBASE | -0.0% | ±10% | 0.96 | [0.88, 0.99] | holds |
| rich | SIGMA_BW | -0.2% | ±10% | 0.92 | [0.88, 0.99] | holds |
| rich | omega_variance[ETA_BW0] | -2.3% | ±25% | 0.92 | [0.88, 0.99] | holds |
| sparse | CL0 | +0.1% | ±15% | 0.96 | [0.85, 0.99] | holds |
| sparse | V0 | +0.7% | ±15% | 0.91 | [0.85, 0.99] | holds |
| sparse | BWCL | +3.6% | ±15% | 0.90 | [0.85, 0.99] | holds |
| sparse | BWV | +0.9% | ±15% | 0.92 | [0.85, 0.99] | holds |
| sparse | SIGMA_PROP | -0.3% | ±15% | 0.99 | [0.85, 0.99] | holds |
| sparse | omega_variance[ETA_CL] | -3.9% | ±30% | 0.87 | [0.85, 0.99] | holds |
| sparse | omega_variance[ETA_V] | -5.5% | ±30% | 0.90 | [0.85, 0.99] | holds |
| sparse | W0 | +0.0% | ±15% | 0.92 | [0.85, 0.99] | holds |
| sparse | KINBASE | +0.9% | ±15% | 0.95 | [0.85, 0.99] | holds |
| sparse | SIGMA_BW | -0.4% | ±15% | 0.92 | [0.85, 0.99] | holds |
| sparse | omega_variance[ETA_BW0] | -2.1% | ±30% | 0.90 | [0.85, 0.99] | holds |
<!-- verdicts:end -->

## What the run shows

<!-- findings:start -->
- **Joint (FREM).** All 22 verdicts hold, and every PK fixed effect is within 3.6% of its truth in both designs.
- **Baseline weight** understates both weight exponents in both designs (relative bias -18% to -14%): the baseline is one weight measured with error, and the weight keeps changing after it.
- **Interpolated weight** reads measurement error as weight. In the rich design it attenuates the clearance exponent by 40%, and its interval covers the truth in 0.11 of replicates.
- **The frozen plug-in matches the joint model in the rich design.** Its PK fixed effects are within 2.9%, its standard errors are 0.93 to 1.02 of the estimates' spread, and its coverage is at least 0.92: with a weight every day, each subject's weight curve is well determined from the weights alone and freezing it costs little.
- **In the sparse design, the paper's, the plug-in's intervals are too narrow.** Its clearance exponent is unbiased (-1.9%), but its standard error is 0.61 of the estimates' spread and its interval covers the truth in 0.79 of replicates, against the joint model's 1.00 and 0.90. With two weights per subject, the weight curve after the first dose is uncertain, and freezing it drops that uncertainty from the PK estimates.
- **The exact switch does not converge where a weight sits on it.** None of the 20 rich-design fits of the package without the smoothing converged, and 2 of 20 sparse ones did not. The rich design weighs every subject at 48 h, the population lag: a subject whose lag the data barely inform has its switch there, on the kink in the weight's prediction, and the trust region shrinks to nothing before the gradient test is met. Its PK fixed effects stay within 3.2% in the rich design. This is why the package declares the smoothing.
<!-- findings:end -->

## Recovery

<!-- recovery:start -->
**rich** (100 replicates of 60 subjects)

| arm | estimand | truth | mean | relative bias | RMSE | 95% coverage | failed / unconverged |
|---|---|---:|---:|---:|---:|---:|---:|
| joint (FREM) | CL0 | 0.556 | 0.558 | +0.4% | 0.0242 | 0.96 | 0 / 0 |
| joint (FREM) | V0 | 3.51 | 3.49 | -0.6% | 0.0987 | 0.94 | 0 / 0 |
| joint (FREM) | BWCL | 1.67 | 1.663 | -0.4% | 0.264 | 0.94 | 0 / 0 |
| joint (FREM) | BWV | 1.11 | 1.142 | +2.9% | 0.214 | 0.96 | 0 / 0 |
| joint (FREM) | SIGMA_PROP | 0.166 | 0.1657 | -0.2% | 0.00417 | 0.98 | 0 / 0 |
| joint (FREM) | omega_variance[ETA_CL] | 0.0925 | 0.09111 | -1.5% | 0.0164 | 0.95 | 0 / 0 |
| joint (FREM) | omega_variance[ETA_V] | 0.0315 | 0.03207 | +1.8% | 0.00653 | 0.95 | 0 / 0 |
| joint (FREM) | W0 | 3.61 | 3.61 | +0.0% | 0.047 | 0.93 | 0 / 0 |
| joint (FREM) | KINBASE | 0.00173 | 0.00173 | -0.0% | 0.000127 | 0.96 | 0 / 0 |
| joint (FREM) | SIGMA_BW | 0.1345 | 0.1342 | -0.2% | 0.00515 | 0.92 | 0 / 0 |
| joint (FREM) | omega_variance[ETA_BW0] | 0.00962 | 0.009403 | -2.3% | 0.0019 | 0.92 | 0 / 0 |
| joint, exact switch | CL0 | 0.556 | 0.5594 | +0.6% | 0.0269 | 0.90 | 0 / 20 |
| joint, exact switch | V0 | 3.51 | 3.518 | +0.2% | 0.103 | 0.95 | 0 / 20 |
| joint, exact switch | BWCL | 1.67 | 1.648 | -1.3% | 0.261 | 0.90 | 0 / 20 |
| joint, exact switch | BWV | 1.11 | 1.146 | +3.2% | 0.226 | 0.95 | 0 / 20 |
| joint, exact switch | SIGMA_PROP | 0.166 | 0.1658 | -0.1% | 0.00393 | 0.95 | 0 / 20 |
| joint, exact switch | omega_variance[ETA_CL] | 0.0925 | 0.0865 | -6.5% | 0.0165 | 0.95 | 0 / 20 |
| joint, exact switch | omega_variance[ETA_V] | 0.0315 | 0.0318 | +1.0% | 0.00741 | 0.90 | 0 / 20 |
| joint, exact switch | W0 | 3.61 | 3.605 | -0.1% | 0.0431 | 1.00 | 0 / 20 |
| joint, exact switch | KINBASE | 0.00173 | 0.001755 | +1.4% | 0.000104 | 1.00 | 0 / 20 |
| joint, exact switch | SIGMA_BW | 0.1345 | 0.1355 | +0.8% | 0.00588 | 0.90 | 0 / 20 |
| joint, exact switch | omega_variance[ETA_BW0] | 0.00962 | 0.01019 | +6.0% | 0.00203 | 0.95 | 0 / 20 |
| baseline only | CL0 | 0.556 | 0.5834 | +4.9% | 0.037 | 0.80 | 0 / 5 |
| baseline only | V0 | 3.51 | 3.517 | +0.2% | 0.0963 | 0.95 | 0 / 5 |
| baseline only | BWCL | 1.67 | 1.363 | -18.4% | 0.478 | 0.91 | 0 / 5 |
| baseline only | BWV | 1.11 | 0.9084 | -18.2% | 0.308 | 0.88 | 0 / 5 |
| baseline only | SIGMA_PROP | 0.166 | 0.1687 | +1.6% | 0.00521 | 0.92 | 0 / 5 |
| baseline only | omega_variance[ETA_CL] | 0.0925 | 0.0925 | -0.0% | 0.0157 | 0.97 | 0 / 5 |
| baseline only | omega_variance[ETA_V] | 0.0315 | 0.03384 | +7.4% | 0.0071 | 0.97 | 0 / 5 |
| interpolation | CL0 | 0.556 | 0.5816 | +4.6% | 0.035 | 0.85 | 0 / 0 |
| interpolation | V0 | 3.51 | 3.513 | +0.1% | 0.0966 | 0.96 | 0 / 0 |
| interpolation | BWCL | 1.67 | 0.9995 | -40.2% | 0.705 | 0.11 | 0 / 0 |
| interpolation | BWV | 1.11 | 0.8374 | -24.6% | 0.331 | 0.66 | 0 / 0 |
| interpolation | SIGMA_PROP | 0.166 | 0.1676 | +1.0% | 0.00451 | 0.96 | 0 / 0 |
| interpolation | omega_variance[ETA_CL] | 0.0925 | 0.09488 | +2.6% | 0.0177 | 0.96 | 0 / 0 |
| interpolation | omega_variance[ETA_V] | 0.0315 | 0.03344 | +6.2% | 0.00698 | 0.96 | 0 / 0 |
| plug-in (ipp) | CL0 | 0.556 | 0.5571 | +0.2% | 0.0242 | 0.96 | 0 / 0 |
| plug-in (ipp) | V0 | 3.51 | 3.488 | -0.6% | 0.0993 | 0.94 | 0 / 0 |
| plug-in (ipp) | BWCL | 1.67 | 1.676 | +0.4% | 0.276 | 0.92 | 0 / 0 |
| plug-in (ipp) | BWV | 1.11 | 1.142 | +2.9% | 0.214 | 0.97 | 0 / 0 |
| plug-in (ipp) | SIGMA_PROP | 0.166 | 0.166 | -0.0% | 0.00418 | 0.98 | 0 / 0 |
| plug-in (ipp) | omega_variance[ETA_CL] | 0.0925 | 0.09179 | -0.8% | 0.0164 | 0.95 | 0 / 0 |
| plug-in (ipp) | omega_variance[ETA_V] | 0.0315 | 0.0324 | +2.9% | 0.00656 | 0.96 | 0 / 0 |

**sparse** (100 replicates of 60 subjects)

| arm | estimand | truth | mean | relative bias | RMSE | 95% coverage | failed / unconverged |
|---|---|---:|---:|---:|---:|---:|---:|
| joint (FREM) | CL0 | 0.556 | 0.5568 | +0.1% | 0.0236 | 0.96 | 0 / 0 |
| joint (FREM) | V0 | 3.51 | 3.535 | +0.7% | 0.107 | 0.91 | 0 / 0 |
| joint (FREM) | BWCL | 1.67 | 1.73 | +3.6% | 0.341 | 0.90 | 0 / 0 |
| joint (FREM) | BWV | 1.11 | 1.121 | +0.9% | 0.232 | 0.92 | 0 / 0 |
| joint (FREM) | SIGMA_PROP | 0.166 | 0.1654 | -0.3% | 0.00377 | 0.99 | 0 / 0 |
| joint (FREM) | omega_variance[ETA_CL] | 0.0925 | 0.08892 | -3.9% | 0.0201 | 0.87 | 0 / 0 |
| joint (FREM) | omega_variance[ETA_V] | 0.0315 | 0.02977 | -5.5% | 0.0066 | 0.90 | 0 / 0 |
| joint (FREM) | W0 | 3.61 | 3.612 | +0.0% | 0.0508 | 0.92 | 0 / 0 |
| joint (FREM) | KINBASE | 0.00173 | 0.001746 | +0.9% | 0.000391 | 0.95 | 0 / 0 |
| joint (FREM) | SIGMA_BW | 0.1345 | 0.1339 | -0.4% | 0.0128 | 0.92 | 0 / 0 |
| joint (FREM) | omega_variance[ETA_BW0] | 0.00962 | 0.009423 | -2.1% | 0.00195 | 0.90 | 0 / 0 |
| joint, exact switch | CL0 | 0.556 | 0.5572 | +0.2% | 0.0202 | 1.00 | 0 / 2 |
| joint, exact switch | V0 | 3.51 | 3.537 | +0.8% | 0.084 | 0.95 | 0 / 2 |
| joint, exact switch | BWCL | 1.67 | 1.852 | +10.9% | 0.359 | 0.95 | 0 / 2 |
| joint, exact switch | BWV | 1.11 | 1.11 | +0.0% | 0.201 | 0.90 | 0 / 2 |
| joint, exact switch | SIGMA_PROP | 0.166 | 0.1649 | -0.6% | 0.00418 | 1.00 | 0 / 2 |
| joint, exact switch | omega_variance[ETA_CL] | 0.0925 | 0.08874 | -4.1% | 0.0228 | 0.80 | 0 / 2 |
| joint, exact switch | omega_variance[ETA_V] | 0.0315 | 0.03171 | +0.7% | 0.00626 | 1.00 | 0 / 2 |
| joint, exact switch | W0 | 3.61 | 3.599 | -0.3% | 0.038 | 1.00 | 0 / 2 |
| joint, exact switch | KINBASE | 0.00173 | 0.001592 | -8.0% | 0.000426 | 0.90 | 0 / 2 |
| joint, exact switch | SIGMA_BW | 0.1345 | 0.1346 | +0.0% | 0.0112 | 0.95 | 0 / 2 |
| joint, exact switch | omega_variance[ETA_BW0] | 0.00962 | 0.009886 | +2.8% | 0.0027 | 0.80 | 0 / 2 |
| baseline only | CL0 | 0.556 | 0.5862 | +5.4% | 0.0388 | 0.73 | 0 / 2 |
| baseline only | V0 | 3.51 | 3.565 | +1.6% | 0.116 | 0.89 | 0 / 2 |
| baseline only | BWCL | 1.67 | 1.434 | -14.1% | 0.476 | 0.86 | 0 / 2 |
| baseline only | BWV | 1.11 | 0.9419 | -15.1% | 0.31 | 0.85 | 0 / 2 |
| baseline only | SIGMA_PROP | 0.166 | 0.1686 | +1.5% | 0.00461 | 0.97 | 0 / 2 |
| baseline only | omega_variance[ETA_CL] | 0.0925 | 0.09 | -2.7% | 0.0198 | 0.89 | 0 / 2 |
| baseline only | omega_variance[ETA_V] | 0.0315 | 0.03104 | -1.5% | 0.00672 | 0.92 | 0 / 2 |
| interpolation | CL0 | 0.556 | 0.5862 | +5.4% | 0.0388 | 0.73 | 0 / 0 |
| interpolation | V0 | 3.51 | 3.565 | +1.6% | 0.116 | 0.89 | 0 / 0 |
| interpolation | BWCL | 1.67 | 1.434 | -14.1% | 0.476 | 0.86 | 0 / 0 |
| interpolation | BWV | 1.11 | 0.9419 | -15.1% | 0.31 | 0.85 | 0 / 0 |
| interpolation | SIGMA_PROP | 0.166 | 0.1686 | +1.5% | 0.00461 | 0.97 | 0 / 0 |
| interpolation | omega_variance[ETA_CL] | 0.0925 | 0.09 | -2.7% | 0.0198 | 0.89 | 0 / 0 |
| interpolation | omega_variance[ETA_V] | 0.0315 | 0.03104 | -1.5% | 0.00672 | 0.92 | 0 / 0 |
| plug-in (ipp) | CL0 | 0.556 | 0.5604 | +0.8% | 0.027 | 0.93 | 0 / 0 |
| plug-in (ipp) | V0 | 3.51 | 3.537 | +0.8% | 0.108 | 0.92 | 0 / 0 |
| plug-in (ipp) | BWCL | 1.67 | 1.638 | -1.9% | 0.45 | 0.79 | 0 / 0 |
| plug-in (ipp) | BWV | 1.11 | 1.082 | -2.5% | 0.251 | 0.90 | 0 / 0 |
| plug-in (ipp) | SIGMA_PROP | 0.166 | 0.1662 | +0.1% | 0.00373 | 0.98 | 0 / 0 |
| plug-in (ipp) | omega_variance[ETA_CL] | 0.0925 | 0.09215 | -0.4% | 0.0197 | 0.92 | 0 / 0 |
| plug-in (ipp) | omega_variance[ETA_V] | 0.0315 | 0.03072 | -2.5% | 0.00655 | 0.90 | 0 / 0 |
<!-- recovery:end -->

## Is the uncertainty carried?

An arm that freezes or interpolates the trajectory reports the PK's standard errors as if the
weights were known. The ratio of the mean reported standard error to the empirical standard
deviation of the estimates shows whether the interval carries the trajectory's uncertainty.

<!-- uncertainty:start -->
**rich**

| arm | estimand | mean reported SE | empirical SD | ratio |
|---|---|---:|---:|---:|
| joint (FREM) | CL0 | 0.024 | 0.0243 | 0.99 |
| joint (FREM) | V0 | 0.0981 | 0.097 | 1.01 |
| joint (FREM) | BWCL | 0.264 | 0.265 | 1.00 |
| joint (FREM) | BWV | 0.218 | 0.213 | 1.03 |
| joint, exact switch | CL0 | 0.0234 | 0.0274 | 0.85 |
| joint, exact switch | V0 | 0.0976 | 0.105 | 0.93 |
| joint, exact switch | BWCL | 0.254 | 0.266 | 0.95 |
| joint, exact switch | BWV | 0.211 | 0.229 | 0.92 |
| baseline only | CL0 | 0.0251 | 0.025 | 1.00 |
| baseline only | V0 | 0.0961 | 0.0965 | 1.00 |
| baseline only | BWCL | 0.381 | 0.368 | 1.04 |
| baseline only | BWV | 0.242 | 0.234 | 1.03 |
| interpolation | CL0 | 0.0245 | 0.024 | 1.02 |
| interpolation | V0 | 0.0964 | 0.0971 | 0.99 |
| interpolation | BWCL | 0.194 | 0.22 | 0.88 |
| interpolation | BWV | 0.184 | 0.189 | 0.97 |
| plug-in (ipp) | CL0 | 0.0239 | 0.0243 | 0.98 |
| plug-in (ipp) | V0 | 0.0982 | 0.0973 | 1.01 |
| plug-in (ipp) | BWCL | 0.259 | 0.278 | 0.93 |
| plug-in (ipp) | BWV | 0.218 | 0.213 | 1.02 |

**sparse**

| arm | estimand | mean reported SE | empirical SD | ratio |
|---|---|---:|---:|---:|
| joint (FREM) | CL0 | 0.024 | 0.0237 | 1.01 |
| joint (FREM) | V0 | 0.0985 | 0.105 | 0.94 |
| joint (FREM) | BWCL | 0.338 | 0.337 | 1.00 |
| joint (FREM) | BWV | 0.231 | 0.233 | 0.99 |
| joint, exact switch | CL0 | 0.0237 | 0.0207 | 1.14 |
| joint, exact switch | V0 | 0.099 | 0.0815 | 1.21 |
| joint, exact switch | BWCL | 0.354 | 0.317 | 1.12 |
| joint, exact switch | BWV | 0.238 | 0.207 | 1.15 |
| baseline only | CL0 | 0.0246 | 0.0245 | 1.00 |
| baseline only | V0 | 0.0928 | 0.102 | 0.91 |
| baseline only | BWCL | 0.378 | 0.415 | 0.91 |
| baseline only | BWV | 0.234 | 0.262 | 0.89 |
| interpolation | CL0 | 0.0246 | 0.0245 | 1.00 |
| interpolation | V0 | 0.0928 | 0.102 | 0.91 |
| interpolation | BWCL | 0.378 | 0.415 | 0.91 |
| interpolation | BWV | 0.234 | 0.262 | 0.89 |
| plug-in (ipp) | CL0 | 0.0241 | 0.0268 | 0.90 |
| plug-in (ipp) | V0 | 0.0977 | 0.106 | 0.93 |
| plug-in (ipp) | BWCL | 0.273 | 0.451 | 0.61 |
| plug-in (ipp) | BWV | 0.217 | 0.251 | 0.87 |
<!-- uncertainty:end -->

## Variance intervals

The declared interval for a variance is symmetric on the natural scale. A variance estimate from 60
subjects is skewed, so the same fits' intervals on the variance's chart (the log of its Cholesky
diagonal) are reported beside it. They do not enter a verdict.

<!-- variance_coverage:start -->
| scenario | arm | estimand | natural scale (declared) | chart |
|---|---|---|---:|---:|
| rich | joint (FREM) | omega_variance[ETA_CL] | 0.95 | 0.96 |
| rich | joint (FREM) | omega_variance[ETA_V] | 0.95 | 0.97 |
| rich | joint (FREM) | omega_variance[ETA_BW0] | 0.92 | 0.92 |
| rich | joint, exact switch | omega_variance[ETA_CL] | 0.95 | 0.95 |
| rich | joint, exact switch | omega_variance[ETA_V] | 0.90 | 0.95 |
| rich | joint, exact switch | omega_variance[ETA_BW0] | 0.95 | 0.95 |
| rich | baseline only | omega_variance[ETA_CL] | 0.97 | 0.98 |
| rich | baseline only | omega_variance[ETA_V] | 0.97 | 0.97 |
| rich | interpolation | omega_variance[ETA_CL] | 0.96 | 0.97 |
| rich | interpolation | omega_variance[ETA_V] | 0.96 | 0.96 |
| rich | plug-in (ipp) | omega_variance[ETA_CL] | 0.95 | 0.95 |
| rich | plug-in (ipp) | omega_variance[ETA_V] | 0.96 | 0.97 |
| sparse | joint (FREM) | omega_variance[ETA_CL] | 0.87 | 0.90 |
| sparse | joint (FREM) | omega_variance[ETA_V] | 0.90 | 0.92 |
| sparse | joint (FREM) | omega_variance[ETA_BW0] | 0.90 | 0.92 |
| sparse | joint, exact switch | omega_variance[ETA_CL] | 0.80 | 0.85 |
| sparse | joint, exact switch | omega_variance[ETA_V] | 1.00 | 1.00 |
| sparse | joint, exact switch | omega_variance[ETA_BW0] | 0.80 | 0.85 |
| sparse | baseline only | omega_variance[ETA_CL] | 0.89 | 0.92 |
| sparse | baseline only | omega_variance[ETA_V] | 0.92 | 0.93 |
| sparse | interpolation | omega_variance[ETA_CL] | 0.89 | 0.92 |
| sparse | interpolation | omega_variance[ETA_V] | 0.92 | 0.93 |
| sparse | plug-in (ipp) | omega_variance[ETA_CL] | 0.92 | 0.91 |
| sparse | plug-in (ipp) | omega_variance[ETA_V] | 0.90 | 0.95 |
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

Two fits run at a time (the study's `--workers 2`), each with every thread the machine has.

<!-- runtime:start -->
| scenario | arm | median wall seconds | median peak RSS (MiB) |
|---|---|---:|---:|
| rich | joint (FREM) | 244 | 158 |
| rich | joint, exact switch | 423 | 118 |
| rich | baseline only | 1.42 | 37 |
| rich | interpolation | 22.5 | 39 |
| rich | plug-in (ipp) | 81.1 | 77 |
| sparse | joint (FREM) | 221 | 149 |
| sparse | joint, exact switch | 176 | 109 |
| sparse | baseline only | 1.55 | 37 |
| sparse | interpolation | 18.9 | 38 |
| sparse | plug-in (ipp) | 72 | 68 |
<!-- runtime:end -->

## Failures

<!-- failures:start -->
No fit failed.
<!-- failures:end -->

## What is not here

- No treatment-driven weight change or feedback from the response: compilation refuses both by
  name.
- Not a comparison with the paper's estimates: its data are not public.
- No claim that the joint model estimates better than a two-stage plug-in in general. Here the
  two agree on the estimates in both designs, and the plug-in's intervals are too narrow only in the
  sparse one. The baseline and interpolation controls show where measured-with-error weights bias
  the PK estimates, or overstate their certainty, on this design.

<!-- evidence-tier: full -->
