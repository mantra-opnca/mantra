# Causal exposure-response curves by the parametric g-formula (issue #281)

`mantra causal-er` ([`docs/causal-er.md`](../../docs/causal-er.md)) estimates the **average causal
exposure-response curve** (ACERC) of Braniff (2026, *CPT: Pharmacometrics & Systems Pharmacology*
15:e70346). The ACERC is the risk of the event by the last interval had every interval's exposure been
held at a constant level `e`. MANTRA estimates it by the discrete-time parametric g-formula from a
fitted popPK model. This page checks the estimate against **interventional truth**, against the
paper's naive comparators, and against an independent g-formula.

Four things are kept apart, as the report keeps them:

| | here |
|---|---|
| **Estimand** | `psi(e) = P(R_n = 1)` under the constant static history `(e, ..., e)`, in the empirical baseline population of each trial; contrasts `psi(2) - psi(1)` (the ATE) |
| **Identifying functional** | the g-formula with a first-order Markov biomarker transition and a pooled-logistic hazard. It is identified under exchangeability, positivity, consistency and no multiple versions of treatment, with no exposure measurement error and correct models, all true **by construction** of the simulated process and nowhere verified from data |
| **Estimator** | the popPK fit (`mantra fit`), each interval's average concentration at the subject's conditional mode, maximum-likelihood fits of the declared transition and hazard, and Monte Carlo over biomarker histories with analytic survival (`mediator_history_monte_carlo_analytic_survival`) |
| **Uncertainty** | the Monte Carlo standard error, conditional on the fits, is in every report. Statistical uncertainty comes from a subject bootstrap that refits the popPK model, the exposures and both nuisance models (the coverage section) |

## The data-generating process and the study

The process is a NumPy transcription of the paper's Supporting Information A and its `sim_step`
(`validation/scripts/causal_er_dgp.py`, which calls no MANTRA code). Each step updates the biomarker,
then the dose, then the PK, then the outcome:

* the biomarker follows an indirect-response recursion toward an Emax setpoint, with a proportional
  error and draws floored at 0.001;
* in the dose-mediated scenario a low biomarker interrupts dosing;
* in the PK-mediated scenario the biomarker drives clearance, `CL0 2^(-phi (B0med - B))`;
* the event hazard is logistic in the current exposure and biomarker.

Every parameter is the paper's (Tables S1-S4). Truth is each sampled trial's own mean counterfactual
risk, computed from a 25,000-subject reference simulated under the natural course and the five static
interventions `e = 0.5, 1, ..., 2.5`.

Two deliberate differences from the paper's code:

* concentrations are generated at the times the fit reads (`t + k / 2.001`);
* NumPy's generator is not R's, so the paper's tables are matched in distribution, not to the digit.

Each replicate samples 200 subjects (100 per dose) and fits the one-compartment popPK model with
MANTRA. The clearance of the PK-mediated model reads the observed biomarker as a step-forward series
covariate. MANTRA's `causal-er` then runs the paper's g-formula, declared in the request
(`causal_er_requests.py`): the nonlinear transition by maximum likelihood, and the hazard
`R ~ E + B`. On the same imputed exposures (the report's person-interval table), the following also
run (`causal_er_oracle.py`):

* an independent g-formula, with SciPy maximum likelihood, or the paper's `gnls` for the transition;
* the paper's eight naive comparators (SI D);
* two wrong implementations:
  * the biomarker frozen at its first value, which conditions on the mediator instead of
    marginalizing over its history;
  * the transition fitted on the current interval's exposure, where the dose is given after the
    biomarker is read.

## Accuracy against interventional truth

Bias and RMSE are taken against each replicate's truth, in percentage points. The paper's own rows
are in italics.

<!-- accuracy:start -->
**Dose-mediated confounding** (percentage points)

| method | ATE est. | ATE bias | ATE RMSE | R(e=1) est. | R(e=1) bias | R(e=1) RMSE | R(e=2) est. | R(e=2) bias | R(e=2) RMSE | failed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ground truth (sampled trials) | 16.43 | — | — | 48.00 | — | — | 64.43 | — | — | — |
| MANTRA g-formula | 16.15 | -0.27 | 5.80 | 47.76 | -0.24 | 3.67 | 63.91 | -0.52 | 5.93 | 0/250 |
| Independent g-formula | 16.15 | -0.27 | 5.81 | 47.75 | -0.25 | 3.62 | 63.91 | -0.52 | 5.93 | 0/250 |
| gnls g-formula | 16.14 | -0.29 | 5.83 | 47.62 | -0.38 | 3.58 | 63.75 | -0.67 | 5.98 | 0/250 |
| Logistic (Early) | 21.73 | 5.30 | 9.65 | 58.15 | 10.15 | 11.48 | 79.88 | 15.45 | 19.28 | 0/250 |
| Logistic (SS) | 11.45 | -4.98 | 8.67 | 41.32 | -6.68 | 8.18 | 52.77 | -11.66 | 13.56 | 0/250 |
| Logistic (TAE) | 3.79 | -12.64 | 15.22 | 50.32 | 2.32 | 4.79 | 54.11 | -10.32 | 13.39 | 0/250 |
| Survival (Early) | 24.32 | 7.89 | 12.61 | 57.31 | 9.30 | 10.72 | 81.63 | 17.20 | 21.64 | 0/250 |
| Survival (SS) | 10.97 | -5.46 | 8.96 | 41.11 | -6.89 | 8.32 | 52.08 | -12.35 | 14.12 | 0/250 |
| Survival (TAE) | 0.22 | -16.21 | 18.08 | 50.35 | 2.35 | 4.77 | 50.57 | -13.86 | 16.00 | 0/250 |
| TV Survival | 3.39 | -13.04 | 14.87 | 48.72 | 0.72 | 4.03 | 52.11 | -12.32 | 14.08 | 0/250 |
| Adj. TV Survival | 6.58 | -9.85 | 12.16 | 49.16 | 1.16 | 4.43 | 55.74 | -8.69 | 11.16 | 0/250 |
| Frozen-mediator mutant | 5.53 | -10.90 | 11.80 | 25.03 | -22.97 | 23.23 | 30.56 | -33.87 | 34.30 | 0/250 |
| Current-exposure mutant | 14.96 | -1.47 | 5.92 | 45.73 | -2.27 | 4.19 | 60.69 | -3.74 | 6.93 | 0/250 |
| *paper ground truth* | *16.58* | — | — | *48.06* | — | — | *64.64* | — | — | — |
| *paper G-formula* | *15.32* | *-1.27* | *5.67* | *47.76* | *-0.30* | *3.69* | *63.08* | *-1.56* | *6.02* | — |

**PK-mediated confounding** (percentage points)

| method | ATE est. | ATE bias | ATE RMSE | R(e=1) est. | R(e=1) bias | R(e=1) RMSE | R(e=2) est. | R(e=2) bias | R(e=2) RMSE | failed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ground truth (sampled trials) | -14.54 | — | — | 70.54 | — | — | 55.99 | — | — | — |
| MANTRA g-formula | -14.43 | 0.11 | 4.65 | 70.88 | 0.34 | 3.17 | 56.44 | 0.45 | 4.82 | 0/250 |
| Independent g-formula | -14.42 | 0.12 | 4.67 | 70.89 | 0.35 | 3.21 | 56.46 | 0.47 | 4.86 | 0/250 |
| gnls g-formula | -14.46 | 0.08 | 4.69 | 70.87 | 0.34 | 3.21 | 56.41 | 0.42 | 4.87 | 0/250 |
| Logistic (Early) | -29.67 | -15.13 | 19.79 | 62.07 | -8.47 | 10.14 | 32.40 | -23.60 | 28.61 | 0/250 |
| Logistic (SS) | -24.53 | -9.98 | 13.82 | 58.47 | -12.06 | 14.12 | 33.95 | -22.05 | 23.05 | 0/250 |
| Logistic (TAE) | -56.21 | -41.67 | 42.20 | 81.61 | 11.07 | 11.69 | 25.39 | -30.60 | 31.19 | 0/250 |
| Survival (Early) | -23.82 | -9.28 | 13.85 | 60.49 | -10.05 | 11.47 | 36.66 | -19.33 | 23.79 | 0/250 |
| Survival (SS) | -25.32 | -10.78 | 14.33 | 57.94 | -12.60 | 14.60 | 32.62 | -23.38 | 24.22 | 0/250 |
| Survival (TAE) | -61.29 | -46.75 | 46.96 | 82.45 | 11.91 | 12.48 | 21.16 | -34.83 | 35.12 | 0/250 |
| TV Survival | -36.94 | -22.40 | 23.28 | 78.54 | 8.01 | 8.94 | 41.60 | -14.39 | 15.42 | 0/250 |
| Adj. TV Survival | -31.72 | -17.18 | 18.71 | 78.69 | 8.15 | 9.46 | 46.97 | -9.03 | 10.98 | 0/250 |
| Frozen-mediator mutant | -11.40 | 3.14 | 5.97 | 75.48 | 4.95 | 5.91 | 64.08 | 8.09 | 9.55 | 0/250 |
| Current-exposure mutant | -14.87 | -0.32 | 4.71 | 70.62 | 0.09 | 3.20 | 55.76 | -0.23 | 4.84 | 0/250 |
| *paper ground truth* | *-15.36* | — | — | *70.79* | — | — | *55.43* | — | — | — |
| *paper G-formula* | *-15.04* | *0.32* | *5.12* | *70.78* | *-0.01* | *3.03* | *55.74* | *0.31* | *5.43* | — |
<!-- accuracy:end -->

MANTRA's g-formula recovers the interventional truth in both scenarios. Every bias is under 2.5
points, and its RMSE is about the paper's g-formula's. Every naive comparator's ATE RMSE is larger
than the g-formula's in both scenarios, and each comparator errs in a fixed direction:

* in the dose-mediated scenario, the early-exposure metrics overstate the risk at both levels, and
  every other metric shrinks the ATE;
* in the PK-mediated scenario, every comparator overstates the size of the negative ATE, as the
  paper's Table 2 shows.

The two wrong implementations are both detectable in the dose-mediated scenario:

* the biomarker frozen at its first value, which conditions on the mediator, is off by tens of
  points;
* the transition fitted on the current interval's exposure is off by several points, many standard
  errors of the mean bias from the truth.

In the PK-mediated scenario the current-exposure implementation is indistinguishable at this
precision. The reason is that exposure there accumulates smoothly, so `E_i` and `E_{i-1}` carry
nearly the same information.

## Agreement with the independent g-formula

The independent g-formula reads the same rows and has the same transition law and hazard, with its
own optimizer and Monte Carlo streams. The `RMS z` column scales each difference by MANTRA's Monte
Carlo standard error of the difference, so values near 1 mean the two agree to Monte Carlo error.

<!-- agreement:start -->
| scenario | level | replicates | mean MANTRA − oracle (pp) | max abs (pp) | RMS z |
|---|---:|---:|---:|---:|---:|
| Dose-mediated confounding | 1 | 250 | 0.005 | 1.35 | 0.94 |
| Dose-mediated confounding | 2 | 250 | 0.006 | 1.26 | 0.94 |
| PK-mediated confounding | 1 | 250 | -0.009 | 1.40 | 1.00 |
| PK-mediated confounding | 2 | 250 | -0.020 | 2.96 | 1.01 |
<!-- agreement:end -->

## Extra fixtures

* **No time-varying confounding:** the biomarker drives neither interruptions nor the hazard. A
  time-varying survival model is then correctly specified, and both it and the g-formula are within
  3 points of the truth on the ATE.
* **Positivity stress:** the biomarker's effect on interruption, `gamma_B`, is raised so that high
  exposures at low biomarker levels become rare. The fraction of intervals in which the diagnostic
  finds support at `e = 2` collapses along the ladder, yet MANTRA's bias stays under 3 points. The
  transition and hazard are the process's own laws, so their parametric extrapolation is right. A
  loss of support marks reliance on the models outside the data, not a bias the data reveal, which is
  why the diagnostic reports support and not a bias estimate.
* **Sparse PK:** one concentration per interval at 20% error. Imputed exposure is several times less
  accurate, and the g-formula's ATE bias stays under 3 points.
* **Missing and censored:** 10% of later biomarker values are removed and 20% of subjects are
  censored administratively. The affected rows are counted out by reason, the censored subjects are
  counted, and the ATE bias stays under 3 points.

<!-- extras:start -->
| fixture | method | R(e=1) bias | R(e=2) bias | ATE bias | ATE RMSE |
|---|---|---:|---:|---:|---:|
| no time-varying confounding | MANTRA g-formula | 0.56 | -1.36 | -1.93 | 3.52 |
| no time-varying confounding | TV Survival | 0.91 | -1.73 | -2.64 | 5.14 |
| no time-varying confounding | Adj. TV Survival | 0.81 | -1.77 | -2.58 | 5.17 |
| sparse PK | MANTRA g-formula | 0.30 | 1.88 | 1.58 | 4.40 |
| sparse PK | Adj. TV Survival | 1.71 | -6.65 | -8.36 | 10.72 |
| missing biomarker + censoring | MANTRA g-formula | 0.44 | -0.02 | -0.46 | 5.45 |
| missing biomarker + censoring | Adj. TV Survival | 1.92 | -6.99 | -8.91 | 11.27 |

Positivity stress (fraction of intervals with support; MANTRA bias in pp):

| gamma_B | supported e=0.5 | supported e=1 | supported e=1.5 | supported e=2 | supported e=2.5 | bias e=1 | bias e=2 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.90 | 1.00 | 0.90 | 0.84 | 0.59 | -0.98 | 0.09 |
| 4 | 0.98 | 1.00 | 0.89 | 0.76 | 0.18 | -2.00 | -2.24 |
| 8 | 0.99 | 0.99 | 0.66 | 0.26 | 0.00 | 0.33 | -0.37 |
| 12 | 1.00 | 0.93 | 0.31 | 0.04 | 0.00 | 0.31 | -0.32 |
<!-- extras:end -->

## Discretization (NMVT) sensitivity

The same analysis on a two-unit grid: two dosing intervals per interval, with the biomarker read at
the interval start. On this grid the hazard and transition are stated per two units, so neither model
is the process's law any more. The no-multiple-versions-of-treatment assumption of the coarse grid's
exposure summary fails, and the curve moves by the amounts below. The report carries the same table
as `grid_sensitivity`.

<!-- grid:start -->
| scenario | e=0.5 | e=1 | e=1.5 | e=2 | e=2.5 |
|---|---:|---:|---:|---:|---:|
| Dose-mediated confounding | +9.31 | +1.53 | -6.55 | -14.35 | -21.53 |
| PK-mediated confounding | +10.68 | +2.85 | -8.92 | -19.85 | -26.92 |
<!-- grid:end -->

## gfoRmula on the same rows

This is the paper's own implementation (`gfoRmula`, SI C, with the `gnls` biomarker model), run on the
person-interval table MANTRA reports.

<!-- gformula:start -->
gfoRmula 1.1.1, nlme 3.1.169, R version 4.6.1 (2026-06-24).

| scenario | level | trials | mean MANTRA − gfoRmula (pp) | SD (pp) | max abs (pp) | MANTRA bias (pp) | gfoRmula bias (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| dose | 1 | 20 | +0.32 | 1.23 | 2.94 | +1.04 | +0.72 |
| dose | 2 | 20 | +0.31 | 1.28 | 2.55 | +0.70 | +0.39 |
| pk | 1 | 20 | -0.31 | 1.22 | 2.26 | -1.29 | -0.98 |
| pk | 2 | 20 | -0.28 | 1.45 | 3.02 | -0.99 | -0.71 |

![gfoRmula](assets/gformula.png)
<!-- gformula:end -->

## Uncertainty: coverage of the two-step intervals (gate 4)

The issue requires the popPK stage's uncertainty to be propagated, which the paper's bootstrap does
not do. Per trial, the study compares three 95% intervals against the trial's truth:

* MANTRA's subject bootstrap refitting every stage (`pop_pk: refit`);
* the same bootstrap with the imputed exposures held as data (`fixed_imputation`, the paper's);
* a delta/sandwich interval over the nuisance models alone (`causal_er_coverage.py`).

The rule was declared before the runs: an alternative is validated only if its coverage lies within
the binomial band of 95% in every fixture and no more than 2 points below the refit bootstrap's. The
sparse-PK fixture is where the popPK stage's uncertainty would be expected to matter most. The arms
were run in order: a pilot of 30 trials (B = 50), a standard arm of 100 (B = 100) and an extended
arm of 250 (B = 200).

**Tolerance decision.** After the standard arm, and before the extended arm's results were read, the
owner widened the band by 2 points on each side (0.903 to 0.997 at 250 trials) for a second verdict.
A small finite-sample shortfall of a percentile bootstrap at N = 200 is accepted; a larger one is
not. The pre-declared verdict is rendered unchanged beside it.

<!-- coverage:start -->
Each coverage is against the trial's own truth / the population ACERC.

| arm | trials | B | fixture | method | psi(1) | psi(2) | RD | mean RD width (pp) | empirical SD of RD (pp) | succeeded | s per trial |
|---|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| pilot | 30 | 50 | dose | refit | 0.93 / 0.90 | 0.83 / 0.90 | 0.83 / 0.87 | 19.0 | 5.6 | 30/30 | 11.3 |
| pilot | 30 | 50 | dose | fixed imputation | 0.93 / 0.90 | 0.83 / 0.90 | 0.83 / 0.87 | 19.0 | 5.6 | 30/30 | 3.0 |
| pilot | 30 | 50 | dose | delta | 0.87 / 0.90 | 0.90 / 0.93 | 0.93 / 0.93 | 20.3 | 5.6 | 30/30 | — |
| pilot | 30 | 50 | pk | refit | 0.93 / 0.90 | 0.97 / 0.93 | 0.93 / 0.93 | 17.4 | 4.1 | 30/30 | 14.6 |
| pilot | 30 | 50 | pk | fixed imputation | 0.93 / 0.90 | 0.97 / 0.93 | 0.93 / 0.93 | 17.4 | 4.1 | 30/30 | 2.8 |
| pilot | 30 | 50 | pk | delta | 0.90 / 0.90 | 0.97 / 0.97 | 0.93 / 0.97 | 18.8 | 4.1 | 30/30 | — |
| pilot | 30 | 50 | sparse pk | refit | 0.87 / 0.90 | 0.87 / 0.90 | 0.93 / 0.93 | 19.4 | 4.7 | 30/30 | 6.2 |
| pilot | 30 | 50 | sparse pk | fixed imputation | 0.87 / 0.90 | 0.83 / 0.93 | 0.93 / 0.97 | 19.4 | 4.7 | 30/30 | 2.7 |
| pilot | 30 | 50 | sparse pk | delta | 0.87 / 0.90 | 0.90 / 0.90 | 0.93 / 1.00 | 21.0 | 4.7 | 30/30 | — |
| pilot verdict (trial truth, pre-declared band) | | | | refit: not nominal; fixed imputation: not validated; delta: not validated | | | | | | | |
| pilot verdict (population ACERC, pre-declared band) | | | | refit: not nominal; fixed imputation: not validated; delta: validated alternative | | | | | | | |
| pilot verdict (trial truth, band + 2 points) | | | | refit: not nominal; fixed imputation: not validated; delta: not validated | | | | | | | |
| pilot verdict (population ACERC, band + 2 points) | | | | refit: nominal; fixed imputation: validated alternative; delta: validated alternative | | | | | | | |
| standard | 100 | 100 | dose | refit | 0.92 / 0.90 | 0.88 / 0.90 | 0.87 / 0.88 | 19.6 | 5.9 | 100/100 | 20.7 |
| standard | 100 | 100 | dose | fixed imputation | 0.92 / 0.90 | 0.88 / 0.90 | 0.87 / 0.88 | 19.6 | 5.9 | 100/100 | 4.7 |
| standard | 100 | 100 | dose | delta | 0.93 / 0.91 | 0.90 / 0.93 | 0.89 / 0.89 | 20.2 | 5.9 | 100/100 | — |
| standard | 100 | 100 | pk | refit | 0.97 / 0.97 | 0.93 / 0.94 | 0.93 / 0.94 | 17.8 | 4.7 | 100/100 | 27.6 |
| standard | 100 | 100 | pk | fixed imputation | 0.97 / 0.97 | 0.93 / 0.94 | 0.93 / 0.94 | 17.8 | 4.7 | 100/100 | 4.5 |
| standard | 100 | 100 | pk | delta | 0.90 / 0.89 | 0.94 / 0.93 | 0.93 / 0.95 | 18.8 | 4.7 | 100/100 | — |
| standard | 100 | 100 | sparse pk | refit | 0.92 / 0.95 | 0.89 / 0.89 | 0.95 / 0.93 | 20.0 | 5.6 | 100/100 | 11.3 |
| standard | 100 | 100 | sparse pk | fixed imputation | 0.92 / 0.95 | 0.89 / 0.90 | 0.95 / 0.92 | 20.1 | 5.6 | 100/100 | 4.4 |
| standard | 100 | 100 | sparse pk | delta | 0.93 / 0.94 | 0.91 / 0.91 | 0.94 / 0.95 | 21.0 | 5.6 | 100/100 | — |
| standard verdict (trial truth, pre-declared band) | | | | refit: not nominal; fixed imputation: not validated; delta: not validated | | | | | | | |
| standard verdict (population ACERC, pre-declared band) | | | | refit: not nominal; fixed imputation: not validated; delta: not validated | | | | | | | |
| standard verdict (trial truth, band + 2 points) | | | | refit: not nominal; fixed imputation: not validated; delta: not validated | | | | | | | |
| standard verdict (population ACERC, band + 2 points) | | | | refit: not nominal; fixed imputation: not validated; delta: not validated | | | | | | | |
| extended | 250 | 200 | dose | refit | 0.94 / 0.91 | 0.92 / 0.94 | 0.91 / 0.94 | 20.1 | 5.4 | 250/250 | 39.7 |
| extended | 250 | 200 | dose | fixed imputation | 0.94 / 0.91 | 0.92 / 0.94 | 0.91 / 0.94 | 20.1 | 5.4 | 250/250 | 8.1 |
| extended | 250 | 200 | dose | delta | 0.93 / 0.92 | 0.92 / 0.94 | 0.92 / 0.93 | 20.2 | 5.4 | 250/250 | — |
| extended | 250 | 200 | pk | refit | 0.94 / 0.95 | 0.94 / 0.94 | 0.94 / 0.95 | 18.6 | 4.7 | 250/250 | 52.7 |
| extended | 250 | 200 | pk | fixed imputation | 0.94 / 0.95 | 0.94 / 0.94 | 0.94 / 0.95 | 18.6 | 4.7 | 250/250 | 7.8 |
| extended | 250 | 200 | pk | delta | 0.90 / 0.89 | 0.94 / 0.95 | 0.94 / 0.95 | 19.1 | 4.7 | 250/250 | — |
| extended | 250 | 200 | sparse pk | refit | 0.92 / 0.94 | 0.93 / 0.94 | 0.93 / 0.94 | 20.6 | 5.5 | 250/250 | 21.2 |
| extended | 250 | 200 | sparse pk | fixed imputation | 0.92 / 0.94 | 0.94 / 0.94 | 0.94 / 0.94 | 20.6 | 5.5 | 250/250 | 7.9 |
| extended | 250 | 200 | sparse pk | delta | 0.92 / 0.94 | 0.94 / 0.94 | 0.94 / 0.95 | 21.1 | 5.5 | 250/250 | — |
| extended verdict (trial truth, pre-declared band) | | | | refit: not nominal; fixed imputation: not validated; delta: not validated | | | | | | | |
| extended verdict (population ACERC, pre-declared band) | | | | refit: not nominal; fixed imputation: not validated; delta: not validated | | | | | | | |
| extended verdict (trial truth, band + 2 points) | | | | refit: nominal; fixed imputation: validated alternative; delta: not validated | | | | | | | |
| extended verdict (population ACERC, band + 2 points) | | | | refit: nominal; fixed imputation: validated alternative; delta: not validated | | | | | | | |

![Coverage](assets/coverage.png)
<!-- coverage:end -->

* **Refitting the popPK model changed nothing measurable.** Refit and fixed-imputation coverages
  differ by at most 0.01 in every fixture of the standard and extended arms, sparse PK included
  (by up to 0.04, about one trial, in the 30-trial pilot). The popPK stage's
  uncertainty is negligible against the nuisance models' in these designs. Refitting costs 21 to
  53 s a trial at B = 200, against about 8 s.
* **The dose scenario's undercoverage was mostly too few replicates.** At B = 100 the refit
  bootstrap covered the risk difference in 0.87 of trials (0.88 for the population ACERC), its
  implied standard error (mean width over 3.92) 15% below the estimates' spread. At B = 200 the
  same coverages are 0.91 and 0.94 and the implied standard error is 5% below. The lowest refit
  coverage in the extended arm is 0.908 (dose, psi(1), population ACERC).
* **Verdicts.** Under the pre-declared band no method passes in the standard or extended arm. Under the owner's
  tolerance the extended arm's refit bootstrap is nominal against both targets and the
  fixed-imputation bootstrap is a validated alternative; the delta interval is not, covering psi(1)
  of the PK scenario in 0.90 of trials (0.89 for the population ACERC). The standard arm fails the
  tolerance too (dose RD 0.87), and the pilot is too small to decide anything.

## Information-geometric gates 1-3

Information geometry may improve the computation and the diagnostics. It cannot repair
exchangeability, positivity, consistency, NMVT or misspecification. Each gate names its operator and
a promotion rule declared before any run (`causal_er_gates.py`). A gate that does not meet its rule
is recorded as a negative result.

<!-- gates:start -->
**Gate 1: nuisance-fit metric.** expected information stays the default only if no other metric fails fewer fits and none converges in fewer median iterations.

| fixture | metric | analyses failed | median iterations |
|---|---|---:|---:|
| dose | expected information | 0/30 | 5.5 |
| dose | observed hessian | 0/30 | 5.5 |
| dose | euclidean | 1/30 | 5 |
| pk | expected information | 0/30 | 6.5 |
| pk | observed hessian | 1/30 | 6.5 |
| pk | euclidean | 0/30 | 6 |
| weak transition | expected information | 0/30 | 9.5 |
| weak transition | observed hessian | 7/30 | 10 |
| weak transition | euclidean | 0/30 | 8 |
| near separation | expected information | 0/30 | 7 |
| near separation | observed hessian | 0/30 | 7 |
| near separation | euclidean | 1/30 | 6 |

Verdict: the expected information does **not** stay the default.

**Gate 2: intervention pullback metric.** Fisher-Rao metric of the interventional discrete failure-time law pulled back to the exposure level; expectation under the interventional law marginal over mediator histories and target baselines; chart e; plug-in nuisance; Monte Carlo curve with common random numbers, central differences. promote at an error reduction >= 25% in >= 2 fixtures and never more than 10% worse.

| fixture | points | Euclidean error | arc-length error | reduction |
|---|---:|---:|---:|---:|
| dose | 3 | 7.59e-03 | 7.74e-03 | -2.0% |
| dose | 5 | 1.88e-03 | 1.95e-03 | -3.9% |
| dose | 7 | 8.59e-04 | 8.78e-04 | -2.2% |
| pk | 3 | 1.55e-03 | 1.62e-03 | -3.9% |
| pk | 5 | 3.86e-04 | 4.04e-04 | -4.7% |
| pk | 7 | 1.76e-04 | 1.82e-04 | -3.2% |
| steep exposure effect | 3 | 7.11e-02 | 8.14e-02 | -14.4% |
| steep exposure effect | 5 | 1.64e-02 | 2.05e-02 | -25.5% |
| steep exposure effect | 7 | 7.41e-03 | 9.08e-03 | -22.6% |

Verdict: not promoted (a negative result): Euclidean spacing stays.

**Gate 3: overlap operator.** smallest generalized eigenvalue over intervals 2..n of the kernel-localized observed second moment of the hazard features (1, b) at the level against their interventional second moment; Gaussian kernel, bandwidth 0.25; never a Fisher information. promote only if it flags the levels whose mean absolute error against the truth exceeds 5 pp more often, or with fewer false flags, than the ordinary verdicts.

| diagnostic | level-rungs with mean absolute error > 5 pp flagged | other level-rungs flagged |
|---|---:|---:|
| ordinary support verdicts | 7/7 | 5/13 |
| support operator | 1/7 | 0/13 |

Verdict: not promoted (a negative result): the ordinary support count stays.

![Gates](assets/gates.png)
<!-- gates:end -->

**Gate 1 decision.** The rule declared before the run was not met. The expected information failed no
fit, against 2 of 120 for the Euclidean metric (the biomarker transition's trust region collapsed
after about 67 iterations) and 8 of 120 for the observed Hessian (indefinite away from the optimum).
But the Euclidean metric converged in about half an iteration fewer at the median. The issue's own
criterion promotes a geometric method where it repairs a measured failure, and the expected
information repairs the Euclidean metric's stalls. Where all three metrics converged they reached
the same optimum, to a relative objective difference of at most `5e-9`. The owner's decision is
therefore to keep the expected information as the default. The pre-declared verdict above is left
as it was rendered.

Gates 2 and 3 are negative results under their own rules. Arc-length spacing interpolated the curve
worse than even spacing in every fixture, so even spacing stays. The support operator flagged fewer
of the level-rungs whose estimates erred by more than 5 points than the ordinary support count, so
the ordinary count stays. Neither operator enters the report.

## Denominators

<!-- denominators:start -->
| set | requested | succeeded | failed (stage) | imputed exposure RMS error |
|---|---:|---:|---|---:|
| Dose-mediated confounding | 250 | 250 | none | 1.25% |
| PK-mediated confounding | 250 | 250 | none | 1.36% |
| sparse PK | 20 | 20 | none | 6.94% |
| missing biomarker + censoring | 20 | 20 | none | 1.31% |
| forced failure (no events) | 1 | 0 | causal_er | — |
<!-- denominators:end -->

## Figures

<!-- figures:start -->
![The dose-mediated natural course](assets/characteristics_dose.png)

![The PK-mediated natural course](assets/characteristics_pk.png)

![Curves by method, dose-mediated](assets/er_curves_dose.png)

![Curves by method, PK-mediated](assets/er_curves_pk.png)

![Cumulative risk by interval](assets/cumulative_risk.png)

![Bias and RMSE](assets/accuracy.png)

![Agreement with the independent g-formula and the frozen-mediator mutant](assets/agreement.png)

![Exposure support by biomarker tertile](assets/positivity.png)

![Positivity stress and exposure imputation](assets/extras.png)

![Discretization sensitivity](assets/grid_sensitivity.png)
<!-- figures:end -->

## What is and is not shown

The study shows recovery of interventional truth in the two confounding mechanisms the paper
constructs, under assumptions that hold by construction. It does not show that those assumptions
hold in any real data set, and nothing in a report claims so. It shows no continuous-time causal
validity and no NONMEM/FOCEI compatibility. The study is regenerated by `just causal-er` (full) and
`just causal-er-smoke` (every commit, `README.smoke.md`).

<!-- evidence-tier: full -->
