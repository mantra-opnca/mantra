# Curve trajectories: a covariate measured with error along a fitted curve (issue #216)

Issue #216 asked what it takes to estimate a covariate's trajectory, rather than read it off the
data. The covariate follows a declared parametric curve, measured sparsely with error, whose own
parameters are fixed or random effects estimated jointly with the population model.
[`docs/covariate-trajectories.md`](../../docs/covariate-trajectories.md) is the contract and the
resolution of the issue's questions. This page is the recovery study. The contract's exactness
checks run on every commit: [`exactness/README.md`](exactness/README.md).

## The study

The study's PK model reads weight as known data. The macro `mantra model add-trajectory --form emax`
writes the weight curve into it:

`W_i(t) = W0 e^{b0_i} + WMAX e^{b1_i} x^H / (1 + x^H)`, with `x = t / T50`.

The curve is measured with additive error, and clearance reads it:
`CL_i(t) = CL0 (W_i(t) / WREF)^BWCL e^{eta_CL}`. The model has a one-compartment `generic_ode`,
IV boluses every 48 h from time zero, and concentrations 1, 4 and 12 h after each dose. The
fixtures are what the command wrote
([`fixtures/recovery/`](fixtures/recovery), `covariate_trajectories_data.py --check`).

- **Data.** The data come from `validation/scripts/covariate_trajectories_data.py`'s own simulator.
  It integrates the time-varying clearance with `scipy.integrate.quad` and shares no code with the
  engine.
- **Held parameters.** `WREF`, a convention, and the Hill coefficient `H` are held in every fit.

Each replicate is fitted with the default `Rtr` and its default uncertainty, in up to three arms:

| arm | model | weight is |
|---|---|---|
| joint | the curve trajectory and the PK together | a curve measured with error, fitted with the PK |
| frozen plug-in | the curve fitted to the weights alone, then the PK | each subject's curve at its empirical Bayes modes, a series every 2 h read as known |
| interpolation | the PK model alone | the measured weights, linearly interpolated and read as known |

Scenarios:

- **The design-density grid.** 1, 2, 3 or 5 weights per subject in `[0, 144]` h, with every arm.
- **`associated`.** Three weights. The trajectory's birth-weight effect is correlated with
  clearance's (correlation 0.6). The model declares both the structural and the covariance
  pathway, so the fit runs the overlap check first.
- **`population`.** Three weights and a curve with no random effects, its fixed effects
  estimated.

**Pre-fit verdicts.** Before any replicate, each scenario's design is assessed with
`mantra identifiability`'s `laplace_expected_score_information` over every coordinate, holding
what the fit holds. The verdict is taken at the truth on the first replicate's design, and its two
weakest directions are kept.

**Tolerances.** These were declared in the script before the first run and apply to the joint arm:

- relative bias within 10% for a fixed effect or residual, 30% for a variance and 50% for the
  covariance;
- 95% interval coverage in `[0.85, 0.99]`.

The controls are reported without a verdict. Failed and unconverged fits stay in every
denominator, and a failed fit is a miss in coverage. The plug-in is unconverged where either of its
two fits is.

**Where a fit went.** Every replicate's point estimates are kept in the report. A fit whose default
uncertainty ends in a named error is kept by `mantra fit` with its uncertainty unavailable (issue
#323): by the rule above it is a failed fit, named `uncertainty_unavailable`, and its own estimates
are where it went. A fit whose command fails is run again without its uncertainty
(`--no-uncertainty`), and where that rerun went is recorded beside the failure. Neither enters bias
or coverage. The full report on this page was made before issue #323, when `mantra fit` failed such
a fit, so it names no kind and every failure in it was rerun. The counts of a collapsed or inflated weight
measurement error, and of parameters left at their start values, use bounds set after the first
full run showed the collapse. They describe the fits and are not verdicts.

## Pre-fit verdicts

<!-- identification:start -->
| scenario | pre-fit verdict | nulls | weak | smallest efficiency | weakest direction (loadings of at least 0.2) |
|---|---:|---:|---:|---:|---:|
| 1 weight (birth) | locally identified at tested points | 0 | 0 | 7.09e-03 | +0.71 `log_WMAX` -0.64 `BWCL` |
| 2 weights | locally identified at tested points | 0 | 0 | 2.27e-02 | +0.71 `log_WMAX` +0.71 `log_T50` |
| 3 weights | locally identified at tested points | 0 | 0 | 4.23e-01 | +0.67 `log_T50` +0.63 `log_WMAX` -0.32 `log_SIGMA_W` |
| 5 weights | locally identified at tested points | 0 | 0 | 4.33e-01 | +0.69 `log_T50` +0.64 `log_WMAX` -0.26 `omega_log_cholesky_0_0` |
| 3 weights, associated | locally identified at tested points | 0 | 0 | 4.13e-01 | +0.65 `log_T50` +0.62 `log_WMAX` -0.33 `log_SIGMA_W` |
| 3 weights, population curve | locally identified at tested points | 0 | 0 | 2.67e-02 | +0.76 `log_T50` +0.64 `log_WMAX` |
<!-- identification:end -->

## Verdicts

<!-- verdicts:start -->
49 of 71 joint-arm verdicts hold.

| scenario | estimand | relative bias | tolerance | coverage | tolerance | verdict |
|---|---|---:|---:|---:|---:|---:|
| 1 weight (birth) | CL0 | -0.5% | ±10% | 0.92 | [0.85, 0.99] | holds |
| 1 weight (birth) | V0 | +0.1% | ±10% | 0.92 | [0.85, 0.99] | holds |
| 1 weight (birth) | BWCL | +90.2% | ±10% | 0.78 | [0.85, 0.99] | **misses** |
| 1 weight (birth) | SIGMA_PROP | -0.6% | ±10% | 0.86 | [0.85, 0.99] | holds |
| 1 weight (birth) | omega_variance[ETA_CL] | -12.7% | ±30% | 0.76 | [0.85, 0.99] | **misses** |
| 1 weight (birth) | omega_variance[ETA_V] | -4.8% | ±30% | 0.84 | [0.85, 0.99] | **misses** |
| 1 weight (birth) | W0 | +0.1% | ±10% | 0.92 | [0.85, 0.99] | holds |
| 1 weight (birth) | WMAX | +106.8% | ±10% | 0.72 | [0.85, 0.99] | **misses** |
| 1 weight (birth) | T50 | +8.4% | ±10% | 0.88 | [0.85, 0.99] | holds |
| 1 weight (birth) | SIGMA_W | +27.4% | ±10% | 0.72 | [0.85, 0.99] | **misses** |
| 1 weight (birth) | omega_variance[ETA_W0] | -15.6% | ±30% | 0.74 | [0.85, 0.99] | **misses** |
| 1 weight (birth) | omega_variance[ETA_WMAX] | +5.1% | ±30% | 0.78 | [0.85, 0.99] | **misses** |
| 2 weights | CL0 | +1.3% | ±10% | 0.54 | [0.85, 0.99] | **misses** |
| 2 weights | V0 | -0.4% | ±10% | 0.62 | [0.85, 0.99] | **misses** |
| 2 weights | BWCL | +0.5% | ±10% | 0.62 | [0.85, 0.99] | **misses** |
| 2 weights | SIGMA_PROP | +0.2% | ±10% | 0.62 | [0.85, 0.99] | **misses** |
| 2 weights | omega_variance[ETA_CL] | -5.8% | ±30% | 0.52 | [0.85, 0.99] | **misses** |
| 2 weights | omega_variance[ETA_V] | -3.0% | ±30% | 0.60 | [0.85, 0.99] | **misses** |
| 2 weights | W0 | -0.2% | ±10% | 0.62 | [0.85, 0.99] | **misses** |
| 2 weights | WMAX | +23.1% | ±10% | 0.54 | [0.85, 0.99] | **misses** |
| 2 weights | T50 | +13.6% | ±10% | 0.56 | [0.85, 0.99] | **misses** |
| 2 weights | SIGMA_W | +23.6% | ±10% | 0.50 | [0.85, 0.99] | **misses** |
| 2 weights | omega_variance[ETA_W0] | -8.8% | ±30% | 0.54 | [0.85, 0.99] | **misses** |
| 2 weights | omega_variance[ETA_WMAX] | -21.2% | ±30% | 0.50 | [0.85, 0.99] | **misses** |
| 3 weights | CL0 | +0.0% | ±10% | 0.90 | [0.85, 0.99] | holds |
| 3 weights | V0 | +0.2% | ±10% | 0.92 | [0.85, 0.99] | holds |
| 3 weights | BWCL | +3.6% | ±10% | 0.92 | [0.85, 0.99] | holds |
| 3 weights | SIGMA_PROP | -1.3% | ±10% | 0.86 | [0.85, 0.99] | holds |
| 3 weights | omega_variance[ETA_CL] | +0.2% | ±30% | 0.90 | [0.85, 0.99] | holds |
| 3 weights | omega_variance[ETA_V] | +3.1% | ±30% | 0.92 | [0.85, 0.99] | holds |
| 3 weights | W0 | -0.5% | ±10% | 0.92 | [0.85, 0.99] | holds |
| 3 weights | WMAX | -1.0% | ±10% | 0.96 | [0.85, 0.99] | holds |
| 3 weights | T50 | -0.7% | ±10% | 0.98 | [0.85, 0.99] | holds |
| 3 weights | SIGMA_W | -0.3% | ±10% | 0.98 | [0.85, 0.99] | holds |
| 3 weights | omega_variance[ETA_W0] | -4.8% | ±30% | 0.90 | [0.85, 0.99] | holds |
| 3 weights | omega_variance[ETA_WMAX] | -3.3% | ±30% | 0.92 | [0.85, 0.99] | holds |
| 5 weights | CL0 | +0.3% | ±10% | 0.94 | [0.85, 0.99] | holds |
| 5 weights | V0 | +1.5% | ±10% | 0.94 | [0.85, 0.99] | holds |
| 5 weights | BWCL | +0.1% | ±10% | 1.00 | [0.85, 0.99] | **misses** |
| 5 weights | SIGMA_PROP | +0.0% | ±10% | 0.94 | [0.85, 0.99] | holds |
| 5 weights | omega_variance[ETA_CL] | -4.9% | ±30% | 0.92 | [0.85, 0.99] | holds |
| 5 weights | omega_variance[ETA_V] | -8.1% | ±30% | 0.92 | [0.85, 0.99] | holds |
| 5 weights | W0 | -0.1% | ±10% | 0.96 | [0.85, 0.99] | holds |
| 5 weights | WMAX | +0.2% | ±10% | 0.92 | [0.85, 0.99] | holds |
| 5 weights | T50 | -0.1% | ±10% | 0.90 | [0.85, 0.99] | holds |
| 5 weights | SIGMA_W | -1.6% | ±10% | 0.94 | [0.85, 0.99] | holds |
| 5 weights | omega_variance[ETA_W0] | +0.8% | ±30% | 0.96 | [0.85, 0.99] | holds |
| 5 weights | omega_variance[ETA_WMAX] | +3.5% | ±30% | 0.90 | [0.85, 0.99] | holds |
| 3 weights, associated | CL0 | -0.5% | ±10% | 0.96 | [0.85, 0.99] | holds |
| 3 weights, associated | V0 | -0.5% | ±10% | 0.96 | [0.85, 0.99] | holds |
| 3 weights, associated | BWCL | +1.0% | ±10% | 0.94 | [0.85, 0.99] | holds |
| 3 weights, associated | SIGMA_PROP | -0.7% | ±10% | 1.00 | [0.85, 0.99] | **misses** |
| 3 weights, associated | omega_variance[ETA_CL] | -1.3% | ±30% | 0.92 | [0.85, 0.99] | holds |
| 3 weights, associated | omega_variance[ETA_V] | -8.4% | ±30% | 0.88 | [0.85, 0.99] | holds |
| 3 weights, associated | W0 | +0.1% | ±10% | 0.96 | [0.85, 0.99] | holds |
| 3 weights, associated | WMAX | -0.5% | ±10% | 0.96 | [0.85, 0.99] | holds |
| 3 weights, associated | T50 | +0.2% | ±10% | 0.94 | [0.85, 0.99] | holds |
| 3 weights, associated | SIGMA_W | -2.3% | ±10% | 0.98 | [0.85, 0.99] | holds |
| 3 weights, associated | omega_variance[ETA_W0] | -1.2% | ±30% | 0.94 | [0.85, 0.99] | holds |
| 3 weights, associated | omega_variance[ETA_WMAX] | -2.9% | ±30% | 0.92 | [0.85, 0.99] | holds |
| 3 weights, associated | omega_covariance[ETA_W0,ETA_CL] | -2.6% | ±50% | 0.92 | [0.85, 0.99] | holds |
| 3 weights, population curve | CL0 | -0.1% | ±10% | 0.98 | [0.85, 0.99] | holds |
| 3 weights, population curve | V0 | +0.2% | ±10% | 0.88 | [0.85, 0.99] | holds |
| 3 weights, population curve | BWCL | +0.7% | ±10% | 0.98 | [0.85, 0.99] | holds |
| 3 weights, population curve | SIGMA_PROP | +0.0% | ±10% | 0.94 | [0.85, 0.99] | holds |
| 3 weights, population curve | omega_variance[ETA_CL] | -5.5% | ±30% | 0.92 | [0.85, 0.99] | holds |
| 3 weights, population curve | omega_variance[ETA_V] | -8.0% | ±30% | 0.82 | [0.85, 0.99] | **misses** |
| 3 weights, population curve | W0 | -0.0% | ±10% | 0.88 | [0.85, 0.99] | holds |
| 3 weights, population curve | WMAX | +0.2% | ±10% | 0.92 | [0.85, 0.99] | holds |
| 3 weights, population curve | T50 | -0.2% | ±10% | 0.96 | [0.85, 0.99] | holds |
| 3 weights, population curve | SIGMA_W | -1.3% | ±10% | 0.94 | [0.85, 0.99] | holds |
<!-- verdicts:end -->

## What the run shows

<!-- findings:start -->
- **Three weights per subject recover the curve and the clearance exponent; one or two do not.** Every joint-arm bias is within its tolerance at three and five weights, with the associated covariance and with the population curve, and the verdicts that miss there miss on coverage just outside `[0.85, 0.99]`. The verdicts held: 3 weights: 12 of 12; 5 weights: 11 of 12 (BWCL coverage 1.00); 3 weights, associated: 12 of 13 (SIGMA_PROP coverage 1.00); 3 weights, population curve: 9 of 10 (omega_variance[ETA_V] coverage 0.82).
- **The sparse designs fail at a boundary: the weight measurement error collapses.** With one weight, 29 of 50 joint fits end with SIGMA_W below a tenth of its truth and 14 above twice it; with two, 25 of 50 below and 6 above. No fit at three or more weights does either. With no more weights per subject than curve effects acting at those times (at time zero only the birth-weight effect acts), a subject's curve can pass through its weights, and the likelihood stays finite as the measurement error goes to zero. Every one of the 29 failed fits in these designs is the default uncertainty step failing after it (a subject's Laplace log-determinant has no factor there; rerun without uncertainty, each ends with SIGMA_W at or below 9.2e-06; this report predates issue #323, since which `mantra fit` keeps such a fit with its uncertainty named unavailable). 40 of the one-weight joint fits stop at the 30-iteration budget, and the clearance exponent is biased +90.2% (WMAX +106.8%).
- **The pre-fit operator names the one-weight design's bias, not the collapse.** Every design is locally identified at the truth under the default weak cutoff (`1e-4` of the largest eigenvalue). With one weight the weakest direction, at efficiency 0.007, is WMAX against the clearance exponent: the growth is seen only through clearance, and those are the two estimates that go wrong (+106.8% and +90.2%). With two weights the weakest, at 0.023, is WMAX against T50 (the growth's size against its timing), which the population curve shares at 0.027 and recovers along. In both sparse designs SIGMA_W against a curve variance is only the next direction (0.10 and 0.27; the designs that recover have smallest efficiencies 0.42, 0.43, 0.41). The collapse is a property of the likelihood away from the truth, where the curve passes through the weights, not of the information at it. Counting weights against the curve effects that act at them is the check this study supports.
- **The controls.** With one weight, the plug-in's measurement-only fit leaves WMAX and T50 at their start values in 50 of 50 replicates (the birth weight does not inform them, and the study starts at the truth), so its clearance exponent (+4.8%, coverage 0.92) reads the true growth curve; it is no evidence for freezing. At three weights the plug-in matches the joint fit (clearance exponent +3.2% against +3.6%, coverage 0.92 against 0.92): where the curve is determined by its own measurements, freezing it costs little here. Interpolation estimates no curve, so nothing collapses, but it biases: +10.9% on the clearance exponent at three weights, and with one weight +10.3% on CL0 with the proportional error's coverage 0.14.
- **Both pathways at once.** With the birth-weight effect correlated with clearance's, the overlap check passes (separable, relative eigenvalue 0.79) and the covariance is recovered (-2.6%, coverage 0.92) beside the structural exponent.
- **Cost.** A joint fit takes a median 41 s at three weights against 21 s for the plug-in's two fits, and 75 s with one weight, where most fits run to the budget.
<!-- findings:end -->

<!-- figures:start -->
![The clearance exponent by design and arm](assets/density.svg)

*The clearance exponent's relative bias and 95% interval coverage by weights per subject and arm.*

![The weight measurement error by design](assets/sigma_w.svg)

*The weight measurement error each joint fit and each plug-in measurement-only fit ended at, on a log scale; a failed fit is drawn hollow where it went: at its own estimates where it was kept with its uncertainty unavailable (issue #323), else at its rerun without uncertainty.*
<!-- figures:end -->

## Where the sparse fits went

<!-- boundary:start -->
Fits per scenario and arm, a failed fit counted where it went: at its own estimates where it was kept with its uncertainty unavailable (issue #323), else at its rerun without uncertainty. SIGMA_W is collapsed below 0.1 of its truth and inflated above 2 times it; *at start* counts fits that left a parameter at its starting value, which is its truth, to the rounding of its chart.

| scenario | arm | fits recorded | SIGMA_W collapsed | SIGMA_W inflated | at start |
|---|---|---:|---:|---:|---:|
| 1 weight (birth) | joint | 50 | 29 | 14 | none |
| 1 weight (birth) | frozen plug-in, measurement-only fit | 50 | 37 | 13 | WMAX 50, T50 50 |
| 2 weights | joint | 50 | 25 | 6 | none |
| 2 weights | frozen plug-in, measurement-only fit | 50 | 28 | 15 | none |
| 3 weights | joint | 50 | 0 | 0 | none |
| 3 weights | frozen plug-in, measurement-only fit | 50 | 0 | 0 | none |
| 5 weights | joint | 50 | 0 | 0 | none |
| 5 weights | frozen plug-in, measurement-only fit | 50 | 0 | 0 | none |
| 3 weights, associated | joint | 50 | 0 | 0 | none |
| 3 weights, population curve | joint | 50 | 0 | 0 | none |
<!-- boundary:end -->

## Recovery

<!-- recovery:start -->
**1 weight (birth)** (50 replicates of 40 subjects; weights at 0 h)

| arm | estimand | truth | mean | relative bias | RMSE | SE / SD | 95% coverage | failed / unconverged |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| joint | CL0 | 0.3 | 0.2986 | -0.5% | 0.015 | 1.06 | 0.92 | 1 / 40 |
| joint | V0 | 3 | 3.003 | +0.1% | 0.0974 | 0.93 | 0.92 | 1 / 40 |
| joint | BWCL | 0.75 | 1.427 | +90.2% | 1.45 | 0.69 | 0.78 | 1 / 40 |
| joint | SIGMA_PROP | 0.15 | 0.1491 | -0.6% | 0.00586 | 0.88 | 0.86 | 1 / 40 |
| joint | omega_variance[ETA_CL] | 0.09 | 0.07859 | -12.7% | 0.0275 | 0.85 | 0.76 | 1 / 40 |
| joint | omega_variance[ETA_V] | 0.04 | 0.03807 | -4.8% | 0.0104 | 0.87 | 0.84 | 1 / 40 |
| joint | W0 | 3.2 | 3.202 | +0.1% | 0.0408 | 1.15 | 0.92 | 1 / 40 |
| joint | WMAX | 1.5 | 3.101 | +106.8% | 6.54 | 0.79 | 0.72 | 1 / 40 |
| joint | T50 | 120 | 130 | +8.4% | 42.5 | 1.20 | 0.88 | 1 / 40 |
| joint | SIGMA_W | 0.06 | 0.07646 | +27.4% | 0.109 | 1.03 | 0.72 | 1 / 40 |
| joint | omega_variance[ETA_W0] | 0.01 | 0.008443 | -15.6% | 0.0034 | 1.05 | 0.74 | 1 / 40 |
| joint | omega_variance[ETA_WMAX] | 0.09 | 0.09456 | +5.1% | 0.0855 | 1.02 | 0.78 | 1 / 40 |
| frozen plug-in | CL0 | 0.3 | 0.2992 | -0.3% | 0.0145 | 0.99 | 0.94 | 0 / 13 |
| frozen plug-in | V0 | 3 | 3.008 | +0.3% | 0.111 | 0.88 | 0.92 | 0 / 13 |
| frozen plug-in | BWCL | 0.75 | 0.7857 | +4.8% | 0.0852 | 1.02 | 0.92 | 0 / 13 |
| frozen plug-in | SIGMA_PROP | 0.15 | 0.1506 | +0.4% | 0.00605 | 0.89 | 0.94 | 0 / 13 |
| frozen plug-in | omega_variance[ETA_CL] | 0.09 | 0.08672 | -3.6% | 0.0253 | 0.80 | 0.90 | 0 / 13 |
| frozen plug-in | omega_variance[ETA_V] | 0.04 | 0.03766 | -5.9% | 0.0105 | 0.92 | 0.90 | 0 / 13 |
| interpolation | CL0 | 0.3 | 0.3308 | +10.3% | 0.0348 | 0.93 | 0.50 | 0 / 0 |
| interpolation | V0 | 3 | 3.018 | +0.6% | 0.111 | 0.88 | 0.92 | 0 / 0 |
| interpolation | BWCL | 0.75 | 0.7832 | +4.4% | 0.5 | 0.92 | 0.96 | 0 / 0 |
| interpolation | SIGMA_PROP | 0.15 | 0.1677 | +11.8% | 0.0189 | 0.90 | 0.14 | 0 / 0 |
| interpolation | omega_variance[ETA_CL] | 0.09 | 0.07994 | -11.2% | 0.0248 | 0.83 | 0.84 | 0 / 0 |
| interpolation | omega_variance[ETA_V] | 0.04 | 0.03582 | -10.5% | 0.0108 | 0.93 | 0.84 | 0 / 0 |

**2 weights** (50 replicates of 40 subjects; weights at 0, 144 h)

| arm | estimand | truth | mean | relative bias | RMSE | SE / SD | 95% coverage | failed / unconverged |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| joint | CL0 | 0.3 | 0.3039 | +1.3% | 0.019 | 0.73 | 0.54 | 16 / 4 |
| joint | V0 | 3 | 2.987 | -0.4% | 0.108 | 0.85 | 0.62 | 16 / 4 |
| joint | BWCL | 0.75 | 0.7539 | +0.5% | 0.0614 | 1.18 | 0.62 | 16 / 4 |
| joint | SIGMA_PROP | 0.15 | 0.1503 | +0.2% | 0.00499 | 1.01 | 0.62 | 16 / 4 |
| joint | omega_variance[ETA_CL] | 0.09 | 0.08479 | -5.8% | 0.0237 | 0.78 | 0.52 | 16 / 4 |
| joint | omega_variance[ETA_V] | 0.04 | 0.0388 | -3.0% | 0.00918 | 1.01 | 0.60 | 16 / 4 |
| joint | W0 | 3.2 | 3.194 | -0.2% | 0.0378 | 1.24 | 0.62 | 16 / 4 |
| joint | WMAX | 1.5 | 1.847 | +23.1% | 1.04 | 1.00 | 0.54 | 16 / 4 |
| joint | T50 | 120 | 136.4 | +13.6% | 62.4 | 0.91 | 0.56 | 16 / 4 |
| joint | SIGMA_W | 0.06 | 0.07416 | +23.6% | 0.0548 | 0.61 | 0.50 | 16 / 4 |
| joint | omega_variance[ETA_W0] | 0.01 | 0.009122 | -8.8% | 0.00223 | 1.04 | 0.54 | 16 / 4 |
| joint | omega_variance[ETA_WMAX] | 0.09 | 0.07095 | -21.2% | 0.0352 | 0.79 | 0.50 | 16 / 4 |
| frozen plug-in | CL0 | 0.3 | 0.3025 | +0.8% | 0.0164 | 0.89 | 0.68 | 12 / 22 |
| frozen plug-in | V0 | 3 | 2.984 | -0.5% | 0.102 | 0.96 | 0.72 | 12 / 22 |
| frozen plug-in | BWCL | 0.75 | 0.7439 | -0.8% | 0.0581 | 1.24 | 0.74 | 12 / 22 |
| frozen plug-in | SIGMA_PROP | 0.15 | 0.1503 | +0.2% | 0.00529 | 1.01 | 0.70 | 12 / 22 |
| frozen plug-in | omega_variance[ETA_CL] | 0.09 | 0.08866 | -1.5% | 0.0226 | 0.91 | 0.70 | 12 / 22 |
| frozen plug-in | omega_variance[ETA_V] | 0.04 | 0.03866 | -3.4% | 0.0084 | 1.16 | 0.70 | 12 / 22 |
| interpolation | CL0 | 0.3 | 0.2995 | -0.2% | 0.0166 | 0.87 | 0.90 | 0 / 0 |
| interpolation | V0 | 3 | 2.99 | -0.3% | 0.103 | 0.96 | 0.96 | 0 / 0 |
| interpolation | BWCL | 0.75 | 0.8038 | +7.2% | 0.0812 | 1.30 | 0.96 | 0 / 0 |
| interpolation | SIGMA_PROP | 0.15 | 0.1502 | +0.1% | 0.00499 | 1.07 | 0.94 | 0 / 0 |
| interpolation | omega_variance[ETA_CL] | 0.09 | 0.08754 | -2.7% | 0.0216 | 0.94 | 0.88 | 0 / 0 |
| interpolation | omega_variance[ETA_V] | 0.04 | 0.04027 | +0.7% | 0.0105 | 0.96 | 0.94 | 0 / 0 |

**3 weights** (50 replicates of 40 subjects; weights at 0, 72, 144 h)

| arm | estimand | truth | mean | relative bias | RMSE | SE / SD | 95% coverage | failed / unconverged |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| joint | CL0 | 0.3 | 0.3 | +0.0% | 0.0163 | 0.90 | 0.90 | 0 / 0 |
| joint | V0 | 3 | 3.006 | +0.2% | 0.117 | 0.86 | 0.92 | 0 / 0 |
| joint | BWCL | 0.75 | 0.7769 | +3.6% | 0.0716 | 1.08 | 0.92 | 0 / 0 |
| joint | SIGMA_PROP | 0.15 | 0.148 | -1.3% | 0.00586 | 0.95 | 0.86 | 0 / 0 |
| joint | omega_variance[ETA_CL] | 0.09 | 0.09014 | +0.2% | 0.0211 | 0.98 | 0.90 | 0 / 0 |
| joint | omega_variance[ETA_V] | 0.04 | 0.04124 | +3.1% | 0.0128 | 0.80 | 0.92 | 0 / 0 |
| joint | W0 | 3.2 | 3.185 | -0.5% | 0.0538 | 0.95 | 0.92 | 0 / 0 |
| joint | WMAX | 1.5 | 1.485 | -1.0% | 0.0931 | 0.95 | 0.96 | 0 / 0 |
| joint | T50 | 120 | 119.2 | -0.7% | 4.59 | 1.07 | 0.98 | 0 / 0 |
| joint | SIGMA_W | 0.06 | 0.0598 | -0.3% | 0.00672 | 0.97 | 0.98 | 0 / 0 |
| joint | omega_variance[ETA_W0] | 0.01 | 0.009515 | -4.8% | 0.00199 | 1.12 | 0.90 | 0 / 0 |
| joint | omega_variance[ETA_WMAX] | 0.09 | 0.087 | -3.3% | 0.0199 | 1.11 | 0.92 | 0 / 0 |
| frozen plug-in | CL0 | 0.3 | 0.3001 | +0.0% | 0.0163 | 0.89 | 0.90 | 0 / 0 |
| frozen plug-in | V0 | 3 | 3.006 | +0.2% | 0.117 | 0.86 | 0.92 | 0 / 0 |
| frozen plug-in | BWCL | 0.75 | 0.7741 | +3.2% | 0.0702 | 1.07 | 0.92 | 0 / 0 |
| frozen plug-in | SIGMA_PROP | 0.15 | 0.1482 | -1.2% | 0.0058 | 0.96 | 0.88 | 0 / 0 |
| frozen plug-in | omega_variance[ETA_CL] | 0.09 | 0.0902 | +0.2% | 0.0211 | 0.98 | 0.90 | 0 / 0 |
| frozen plug-in | omega_variance[ETA_V] | 0.04 | 0.04124 | +3.1% | 0.0128 | 0.80 | 0.92 | 0 / 0 |
| interpolation | CL0 | 0.3 | 0.2974 | -0.9% | 0.0165 | 0.89 | 0.92 | 0 / 0 |
| interpolation | V0 | 3 | 3.006 | +0.2% | 0.117 | 0.86 | 0.92 | 0 / 0 |
| interpolation | BWCL | 0.75 | 0.8318 | +10.9% | 0.109 | 1.05 | 0.90 | 0 / 0 |
| interpolation | SIGMA_PROP | 0.15 | 0.1484 | -1.1% | 0.00572 | 0.96 | 0.88 | 0 / 0 |
| interpolation | omega_variance[ETA_CL] | 0.09 | 0.09028 | +0.3% | 0.0211 | 0.99 | 0.90 | 0 / 0 |
| interpolation | omega_variance[ETA_V] | 0.04 | 0.04124 | +3.1% | 0.0128 | 0.80 | 0.92 | 0 / 0 |

**5 weights** (50 replicates of 40 subjects; weights at 0, 36, 72, 108, 144 h)

| arm | estimand | truth | mean | relative bias | RMSE | SE / SD | 95% coverage | failed / unconverged |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| joint | CL0 | 0.3 | 0.301 | +0.3% | 0.0146 | 0.98 | 0.94 | 0 / 0 |
| joint | V0 | 3 | 3.046 | +1.5% | 0.102 | 1.07 | 0.94 | 0 / 0 |
| joint | BWCL | 0.75 | 0.7507 | +0.1% | 0.0605 | 1.22 | 1.00 | 0 / 0 |
| joint | SIGMA_PROP | 0.15 | 0.15 | +0.0% | 0.00568 | 0.94 | 0.94 | 0 / 0 |
| joint | omega_variance[ETA_CL] | 0.09 | 0.08555 | -4.9% | 0.0206 | 0.98 | 0.92 | 0 / 0 |
| joint | omega_variance[ETA_V] | 0.04 | 0.03676 | -8.1% | 0.00933 | 1.06 | 0.92 | 0 / 0 |
| joint | W0 | 3.2 | 3.198 | -0.1% | 0.0496 | 1.02 | 0.96 | 0 / 0 |
| joint | WMAX | 1.5 | 1.504 | +0.2% | 0.0987 | 0.89 | 0.92 | 0 / 0 |
| joint | T50 | 120 | 119.9 | -0.1% | 5.21 | 0.84 | 0.90 | 0 / 0 |
| joint | SIGMA_W | 0.06 | 0.05903 | -1.6% | 0.00421 | 0.92 | 0.94 | 0 / 0 |
| joint | omega_variance[ETA_W0] | 0.01 | 0.01008 | +0.8% | 0.00224 | 1.02 | 0.96 | 0 / 0 |
| joint | omega_variance[ETA_WMAX] | 0.09 | 0.09318 | +3.5% | 0.0243 | 0.94 | 0.90 | 0 / 0 |
| frozen plug-in | CL0 | 0.3 | 0.3011 | +0.4% | 0.0146 | 0.98 | 0.94 | 0 / 0 |
| frozen plug-in | V0 | 3 | 3.046 | +1.5% | 0.102 | 1.07 | 0.94 | 0 / 0 |
| frozen plug-in | BWCL | 0.75 | 0.7484 | -0.2% | 0.0603 | 1.20 | 1.00 | 0 / 0 |
| frozen plug-in | SIGMA_PROP | 0.15 | 0.1501 | +0.1% | 0.00568 | 0.94 | 0.94 | 0 / 0 |
| frozen plug-in | omega_variance[ETA_CL] | 0.09 | 0.08558 | -4.9% | 0.0206 | 0.98 | 0.92 | 0 / 0 |
| frozen plug-in | omega_variance[ETA_V] | 0.04 | 0.03676 | -8.1% | 0.00933 | 1.06 | 0.92 | 0 / 0 |
| interpolation | CL0 | 0.3 | 0.3002 | +0.1% | 0.0147 | 0.98 | 0.94 | 0 / 0 |
| interpolation | V0 | 3 | 3.046 | +1.5% | 0.101 | 1.07 | 0.94 | 0 / 0 |
| interpolation | BWCL | 0.75 | 0.7725 | +3.0% | 0.0664 | 1.21 | 1.00 | 0 / 0 |
| interpolation | SIGMA_PROP | 0.15 | 0.1503 | +0.2% | 0.00574 | 0.93 | 0.90 | 0 / 0 |
| interpolation | omega_variance[ETA_CL] | 0.09 | 0.08546 | -5.0% | 0.0206 | 0.98 | 0.92 | 0 / 0 |
| interpolation | omega_variance[ETA_V] | 0.04 | 0.03674 | -8.1% | 0.00934 | 1.06 | 0.92 | 0 / 0 |

**3 weights, associated** (50 replicates of 40 subjects; weights at 0, 72, 144 h)

| arm | estimand | truth | mean | relative bias | RMSE | SE / SD | 95% coverage | failed / unconverged |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| joint | CL0 | 0.3 | 0.2985 | -0.5% | 0.0146 | 0.99 | 0.96 | 0 / 0 |
| joint | V0 | 3 | 2.985 | -0.5% | 0.0812 | 1.19 | 0.96 | 0 / 0 |
| joint | BWCL | 0.75 | 0.7576 | +1.0% | 0.0765 | 0.98 | 0.94 | 0 / 0 |
| joint | SIGMA_PROP | 0.15 | 0.1489 | -0.7% | 0.00475 | 1.15 | 1.00 | 0 / 0 |
| joint | omega_variance[ETA_CL] | 0.09 | 0.08883 | -1.3% | 0.022 | 0.94 | 0.92 | 0 / 0 |
| joint | omega_variance[ETA_V] | 0.04 | 0.03663 | -8.4% | 0.0104 | 0.94 | 0.88 | 0 / 0 |
| joint | W0 | 3.2 | 3.203 | +0.1% | 0.0507 | 1.00 | 0.96 | 0 / 0 |
| joint | WMAX | 1.5 | 1.493 | -0.5% | 0.0857 | 1.02 | 0.96 | 0 / 0 |
| joint | T50 | 120 | 120.2 | +0.2% | 5.02 | 0.96 | 0.94 | 0 / 0 |
| joint | SIGMA_W | 0.06 | 0.05863 | -2.3% | 0.00628 | 1.05 | 0.98 | 0 / 0 |
| joint | omega_variance[ETA_W0] | 0.01 | 0.009878 | -1.2% | 0.00205 | 1.10 | 0.94 | 0 / 0 |
| joint | omega_variance[ETA_WMAX] | 0.09 | 0.08735 | -2.9% | 0.0201 | 1.11 | 0.92 | 0 / 0 |
| joint | omega_covariance[ETA_W0,ETA_CL] | 0.018 | 0.01753 | -2.6% | 0.00484 | 1.15 | 0.92 | 0 / 0 |

**3 weights, population curve** (50 replicates of 40 subjects; weights at 0, 72, 144 h)

| arm | estimand | truth | mean | relative bias | RMSE | SE / SD | 95% coverage | failed / unconverged |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| joint | CL0 | 0.3 | 0.2996 | -0.1% | 0.0152 | 0.94 | 0.98 | 0 / 0 |
| joint | V0 | 3 | 3.005 | +0.2% | 0.107 | 0.89 | 0.88 | 0 / 0 |
| joint | BWCL | 0.75 | 0.7551 | +0.7% | 0.0773 | 1.03 | 0.98 | 0 / 0 |
| joint | SIGMA_PROP | 0.15 | 0.15 | +0.0% | 0.00504 | 1.06 | 0.94 | 0 / 0 |
| joint | omega_variance[ETA_CL] | 0.09 | 0.08507 | -5.5% | 0.0202 | 1.01 | 0.92 | 0 / 0 |
| joint | omega_variance[ETA_V] | 0.04 | 0.03678 | -8.0% | 0.0102 | 0.96 | 0.82 | 0 / 0 |
| joint | W0 | 3.2 | 3.2 | -0.0% | 0.0106 | 0.87 | 0.88 | 0 / 0 |
| joint | WMAX | 1.5 | 1.503 | +0.2% | 0.0553 | 1.03 | 0.92 | 0 / 0 |
| joint | T50 | 120 | 119.8 | -0.2% | 5.26 | 0.99 | 0.96 | 0 / 0 |
| joint | SIGMA_W | 0.06 | 0.05921 | -1.3% | 0.00363 | 1.07 | 0.94 | 0 / 0 |
<!-- recovery:end -->

## Runtime

Median wall time of one fit per arm, in seconds. The plug-in includes its measurement-only fit.

<!-- runtime:start -->
| scenario | joint (s) | frozen plug-in (s) | interpolation (s) |
|---|---:|---:|---:|
| 1 weight (birth) | 75.4 | 18.0 | 5.8 |
| 2 weights | 61.2 | 16.7 | 5.6 |
| 3 weights | 41.3 | 20.6 | 6.7 |
| 5 weights | 37.2 | 18.1 | 5.9 |
| 3 weights, associated | 44.2 | — | — |
| 3 weights, population curve | 14.8 | — | — |
<!-- runtime:end -->

## Failures

<!-- failures:start -->
- 1 weight (birth) replicate 29, joint: Error: numerical failure: subject S000 failed during LaplaceLogDeterminant: numerical failure: matrix is not numerically positive definite (hint: to accept this failure and continue evaluating remaining subjects that support a stable model, rerun with --capture-failures or RuntimePolicy.capture_subject_failures = true; note: opting in does not fix the error, it accepts and reports it) Without uncertainty: unconverged, SIGMA_W 4.74e-13.
- 2 weights replicate 1, frozen plug-in: measurement-only fit: Error: numerical failure: subject S005 failed during LaplaceLogDeterminant: numerical failure: matrix is not numerically positive definite (hint: to accept this failure and continue evaluating remaining subjects that support a stable model, rerun with --capture-failures or RuntimePolicy.capture_subject_failures = true; note: opting in does not fix the error, it accepts and reports it) Without uncertainty: unconverged, SIGMA_W 5.25e-11.
- 2 weights replicate 3, joint: Error: numerical failure: subject S018 failed during LaplaceLogDeterminant: numerical failure: matrix is not numerically positive definite (hint: to accept this failure and continue evaluating remaining subjects that support a stable model, rerun with --capture-failures or RuntimePolicy.capture_subject_failures = true; note: opting in does not fix the error, it accepts and reports it) Without uncertainty: converged, SIGMA_W 6.42e-07.
- 2 weights replicate 5, joint: Error: numerical failure: subject S000 failed during LaplaceLogDeterminant: numerical failure: matrix is not numerically positive definite (hint: to accept this failure and continue evaluating remaining subjects that support a stable model, rerun with --capture-failures or RuntimePolicy.capture_subject_failures = true; note: opting in does not fix the error, it accepts and reports it) Without uncertainty: unconverged, SIGMA_W 6.77e-12.
- 2 weights replicate 5, frozen plug-in: measurement-only fit: Error: numerical failure: the full observed Laplace Hessian at the fitted point is not positive definite unregularized nor at any of the 14 declared relative ridges from 1e-6 to 1e7: 5 negative, 0 numerically zero and 2 positive eigenvalue(s) at the rank tolerance 2.741e16 (chart units), the smallest -2.741191e26 along +0.677 omega_log_cholesky_1_0, +0.676 log_W0, +0.215 omega_log_cholesky_0_0, +0 Without uncertainty: unconverged, SIGMA_W 1.38e-13.
- 2 weights replicate 6, joint: Error: numerical failure: subject S019 failed during LaplaceLogDeterminant: numerical failure: matrix is not numerically positive definite (hint: to accept this failure and continue evaluating remaining subjects that support a stable model, rerun with --capture-failures or RuntimePolicy.capture_subject_failures = true; note: opting in does not fix the error, it accepts and reports it) Without uncertainty: unconverged, SIGMA_W 9.15e-08.
- 2 weights replicate 10, joint: Error: numerical failure: subject S022 failed during LaplaceLogDeterminant: numerical failure: matrix is not numerically positive definite (hint: to accept this failure and continue evaluating remaining subjects that support a stable model, rerun with --capture-failures or RuntimePolicy.capture_subject_failures = true; note: opting in does not fix the error, it accepts and reports it) Without uncertainty: converged, SIGMA_W 5.78e-07.
- 2 weights replicate 10, frozen plug-in: measurement-only fit: Error: numerical failure: the full observed Laplace Hessian at the fitted point is not positive definite unregularized nor at any of the 14 declared relative ridges from 1e-6 to 1e7: 4 negative, 0 numerically zero and 3 positive eigenvalue(s) at the rank tolerance 1.429e15 (chart units), the smallest -1.429231e25 along +0.711 omega_log_cholesky_1_0, +0.652 log_W0, +0.239 omega_log_cholesky_0_0, -0 Without uncertainty: unconverged, SIGMA_W 1.13e-12.
- 2 weights replicate 13, frozen plug-in: measurement-only fit: Error: numerical failure: the full observed Laplace Hessian at the fitted point is not positive definite unregularized nor at any of the 14 declared relative ridges from 1e-6 to 1e7: 4 negative, 0 numerically zero and 3 positive eigenvalue(s) at the rank tolerance 2.160e10 (chart units), the smallest -2.160091e20 along +0.665 omega_log_cholesky_0_0, +0.585 log_W0, +0.454 omega_log_cholesky_1_0 Without uncertainty: unconverged, SIGMA_W 2.42e-10.
- 2 weights replicate 14, joint: Error: numerical failure: subject S025 failed during LaplaceLogDeterminant: numerical failure: matrix is not numerically positive definite (hint: to accept this failure and continue evaluating remaining subjects that support a stable model, rerun with --capture-failures or RuntimePolicy.capture_subject_failures = true; note: opting in does not fix the error, it accepts and reports it) Without uncertainty: converged, SIGMA_W 9.19e-06.
- 2 weights replicate 14, frozen plug-in: measurement-only fit: Error: numerical failure: subject S033 failed during LaplaceLogDeterminant: numerical failure: matrix is not numerically positive definite (hint: to accept this failure and continue evaluating remaining subjects that support a stable model, rerun with --capture-failures or RuntimePolicy.capture_subject_failures = true; note: opting in does not fix the error, it accepts and reports it) Without uncertainty: unconverged, SIGMA_W 1.69e-09.
- 2 weights replicate 16, joint: Error: numerical failure: subject S000 failed during LaplaceLogDeterminant: numerical failure: matrix is not numerically positive definite (hint: to accept this failure and continue evaluating remaining subjects that support a stable model, rerun with --capture-failures or RuntimePolicy.capture_subject_failures = true; note: opting in does not fix the error, it accepts and reports it) Without uncertainty: unconverged, SIGMA_W 3.50e-12.
- 2 weights replicate 16, frozen plug-in: measurement-only fit: Error: numerical failure: the full observed Laplace Hessian at the fitted point is not positive definite unregularized nor at any of the 14 declared relative ridges from 1e-6 to 1e7: 5 negative, 0 numerically zero and 2 positive eigenvalue(s) at the rank tolerance 7.240e8 (chart units), the smallest -7.239862e18 along +0.728 omega_log_cholesky_1_0, +0.676 log_W0 Without uncertainty: unconverged, SIGMA_W 1.02e-09.
- 2 weights replicate 18, joint: Error: numerical failure: subject S002 failed during LaplaceLogDeterminant: numerical failure: matrix is not numerically positive definite (hint: to accept this failure and continue evaluating remaining subjects that support a stable model, rerun with --capture-failures or RuntimePolicy.capture_subject_failures = true; note: opting in does not fix the error, it accepts and reports it) Without uncertainty: unconverged, SIGMA_W 3.17e-10.
- 2 weights replicate 21, joint: Error: numerical failure: subject S009 failed during LaplaceLogDeterminant: numerical failure: matrix is not numerically positive definite (hint: to accept this failure and continue evaluating remaining subjects that support a stable model, rerun with --capture-failures or RuntimePolicy.capture_subject_failures = true; note: opting in does not fix the error, it accepts and reports it) Without uncertainty: converged, SIGMA_W 7.31e-06.
- 2 weights replicate 21, frozen plug-in: measurement-only fit: Error: numerical failure: subject S028 failed during LaplaceLogDeterminant: numerical failure: matrix is not numerically positive definite (hint: to accept this failure and continue evaluating remaining subjects that support a stable model, rerun with --capture-failures or RuntimePolicy.capture_subject_failures = true; note: opting in does not fix the error, it accepts and reports it) Without uncertainty: unconverged, SIGMA_W 9.46e-11.
- 2 weights replicate 24, joint: Error: numerical failure: subject S031 failed during LaplaceLogDeterminant: numerical failure: matrix is not numerically positive definite (hint: to accept this failure and continue evaluating remaining subjects that support a stable model, rerun with --capture-failures or RuntimePolicy.capture_subject_failures = true; note: opting in does not fix the error, it accepts and reports it) Without uncertainty: unconverged, SIGMA_W 4.62e-07.
- 2 weights replicate 28, frozen plug-in: measurement-only fit: Error: numerical failure: the full observed Laplace Hessian at the fitted point is not positive definite unregularized nor at any of the 14 declared relative ridges from 1e-6 to 1e7: 4 negative, 0 numerically zero and 3 positive eigenvalue(s) at the rank tolerance 1.097e13 (chart units), the smallest -1.097227e23 along +0.737 omega_log_cholesky_1_0, +0.653 log_W0, +0.167 omega_log_cholesky_0_0 Without uncertainty: unconverged, SIGMA_W 1.67e-11.
- 2 weights replicate 29, frozen plug-in: measurement-only fit: Error: numerical failure: the full observed Laplace Hessian at the fitted point is not positive definite unregularized nor at any of the 14 declared relative ridges from 1e-6 to 1e7: 5 negative, 0 numerically zero and 2 positive eigenvalue(s) at the rank tolerance 3.069e7 (chart units), the smallest -3.068726e17 along +0.670 log_W0, +0.660 omega_log_cholesky_1_0, +0.273 omega_log_cholesky_0_0, +0. Without uncertainty: unconverged, SIGMA_W 3.53e-09.
- 2 weights replicate 31, joint: Error: numerical failure: subject S016 failed during LaplaceLogDeterminant: numerical failure: matrix is not numerically positive definite (hint: to accept this failure and continue evaluating remaining subjects that support a stable model, rerun with --capture-failures or RuntimePolicy.capture_subject_failures = true; note: opting in does not fix the error, it accepts and reports it) Without uncertainty: unconverged, SIGMA_W 4.45e-07.
- 2 weights replicate 32, frozen plug-in: measurement-only fit: Error: numerical failure: the full observed Laplace Hessian at the fitted point is not positive definite unregularized nor at any of the 14 declared relative ridges from 1e-6 to 1e7: 5 negative, 0 numerically zero and 2 positive eigenvalue(s) at the rank tolerance 2.736e12 (chart units), the smallest -2.735983e22 along +0.705 omega_log_cholesky_1_0, +0.662 log_W0, +0.223 omega_log_cholesky_0_0, +0 Without uncertainty: unconverged, SIGMA_W 2.57e-11.
- 2 weights replicate 37, joint: Error: numerical failure: subject S030 failed during LaplaceLogDeterminant: numerical failure: matrix is not numerically positive definite (hint: to accept this failure and continue evaluating remaining subjects that support a stable model, rerun with --capture-failures or RuntimePolicy.capture_subject_failures = true; note: opting in does not fix the error, it accepts and reports it) Without uncertainty: unconverged, SIGMA_W 4.75e-07.
- 2 weights replicate 37, frozen plug-in: measurement-only fit: Error: numerical failure: the full observed Laplace Hessian at the fitted point is not positive definite unregularized nor at any of the 14 declared relative ridges from 1e-6 to 1e7: 5 negative, 0 numerically zero and 2 positive eigenvalue(s) at the rank tolerance 5.228e9 (chart units), the smallest -5.227992e19 along +0.896 log_SIGMA_W, -0.442 omega_log_cholesky_1_1 Without uncertainty: unconverged, SIGMA_W 8.08e-10.
- 2 weights replicate 38, joint: Error: numerical failure: subject S001 failed during LaplaceLogDeterminant: numerical failure: matrix is not numerically positive definite (hint: to accept this failure and continue evaluating remaining subjects that support a stable model, rerun with --capture-failures or RuntimePolicy.capture_subject_failures = true; note: opting in does not fix the error, it accepts and reports it) Without uncertainty: unconverged, SIGMA_W 4.60e-12.
- 2 weights replicate 40, joint: Error: numerical failure: subject S027 failed during LaplaceLogDeterminant: numerical failure: matrix is not numerically positive definite (hint: to accept this failure and continue evaluating remaining subjects that support a stable model, rerun with --capture-failures or RuntimePolicy.capture_subject_failures = true; note: opting in does not fix the error, it accepts and reports it) Without uncertainty: converged, SIGMA_W 3.89e-07.
- 2 weights replicate 40, frozen plug-in: measurement-only fit: Error: numerical failure: the full observed Laplace Hessian at the fitted point is not positive definite unregularized nor at any of the 14 declared relative ridges from 1e-6 to 1e7: 4 negative, 0 numerically zero and 3 positive eigenvalue(s) at the rank tolerance 1.935e9 (chart units), the smallest -1.935403e19 along +0.691 log_W0, -0.682 omega_log_cholesky_1_0, +0.231 omega_log_cholesky_0_0 Without uncertainty: unconverged, SIGMA_W 2.46e-10.
- 2 weights replicate 42, joint: Error: numerical failure: subject S031 failed during LaplaceLogDeterminant: numerical failure: matrix is not numerically positive definite (hint: to accept this failure and continue evaluating remaining subjects that support a stable model, rerun with --capture-failures or RuntimePolicy.capture_subject_failures = true; note: opting in does not fix the error, it accepts and reports it) Without uncertainty: unconverged, SIGMA_W 2.41e-07.
- 2 weights replicate 43, joint: Error: numerical failure: subject S004 failed during LaplaceLogDeterminant: numerical failure: matrix is not numerically positive definite (hint: to accept this failure and continue evaluating remaining subjects that support a stable model, rerun with --capture-failures or RuntimePolicy.capture_subject_failures = true; note: opting in does not fix the error, it accepts and reports it) Without uncertainty: unconverged, SIGMA_W 1.45e-09.
- 2 weights replicate 48, joint: Error: numerical failure: subject S002 failed during LaplaceLogDeterminant: numerical failure: matrix is not numerically positive definite (hint: to accept this failure and continue evaluating remaining subjects that support a stable model, rerun with --capture-failures or RuntimePolicy.capture_subject_failures = true; note: opting in does not fix the error, it accepts and reports it) Without uncertainty: unconverged, SIGMA_W 5.03e-13.
<!-- failures:end -->

## What this does not show

- No claim that a joint fit beats a two-stage plug-in in general. Where the curve is well
  determined by its measurements alone, freezing it costs little (`validation/frem/longitudinal`,
  rich design).
- One curve family, one PK, one weight-to-clearance relationship. The other forms are checked for
  exactness, not recovery.
- The Hill coefficient is held. These designs do not inform it apart from `T50`.

<!-- evidence-tier: full -->
