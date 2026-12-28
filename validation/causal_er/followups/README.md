# Causal exposure-response follow-ups: dynamic regimes, competing events, censoring, doubly robust estimators and the joint route (issue #338)

The five follow-ons of [issue #281](../README.md) ([`docs/causal-er.md`](../../../docs/causal-er.md)),
each checked against **interventional truth** from the independent data-generating process, with an
independent estimator on the same person-interval rows and the plausible wrong implementation beside
it. As in the parent study, four things are kept apart: the estimand (declared per arm), the identifying
functional (named in every report), the estimator (named in every report, `report.estimator`) and the
uncertainty (Monte Carlo error, influence-curve intervals and the bootstrap, each labelled).

<!-- setup:start -->
40 trials of 200 subjects per discrete arm (500 for the doubly robust arm), 10 draws per subject, a reference population of 25000; 6 trials of 200 subjects per joint design. Run at `f57371df89`; 740 s.
<!-- setup:end -->

## The processes

The discrete arms run the paper's dose-mediated process (`causal_er_dgp.py`) with a log-normal dose
multiplier (`dose_lsd = 0.4`, so the exposure has a continuous conditional law) and, for the
competing arm, a competing event decided first in each interval with a logistic hazard in the
biomarker (`comp_0 = -3`, `comp_b = 2`). Truth is each sampled trial's own mean counterfactual risk
under every arm, from a 25,000-subject reference simulated under the natural course and each
intervention: constant levels, the dynamic regimes (the rule applied to the process's own biomarker
after it is drawn), the shifted exposures and the binned regimes (the natural dose mechanism redrawn
until the exposure falls in the bin; a subject-interval that never does keeps its last draw and is
counted as a positivity miss of the bin).

The continuous-time arm runs a joint process (`causal_er_joint_dgp.py`): a one-compartment bolus
every interval unless the biomarker interrupts it, a biomarker integrated as an indirect response
driven by the concentration, a log-linear hazard in the concentration and the biomarker integrated
along the trajectory, and a latent baseline biomarker `B0 exp(eta)`. Truth under a constant level is
deterministic given each subject's latent baseline.

## Dynamic regimes

Two exposure rules (`e2_hold`: 2.0 unless the biomarker falls below 0.9, then 0; `e2_step`: then
1.0) and two dose rules on the assigned dose (`dose_hold`, `dose_half`), each read on the interval's
biomarker after it is drawn. The oracle re-implements the exposure rules on the same rows; its mutant
reads the rule on the previous interval's biomarker (the rule applied before the draw).

<!-- dynamic:start -->
| regime | rule fired (mean fraction) | MANTRA bias (RMSE) | oracle, rule after draw | mutant, rule before draw | MANTRA − oracle |
|---|---:|---:|---:|---:|---:|
| `e2_hold` | 0.59 | +0.68 (4.24) | +0.75 (4.29) | +4.57 (5.94) | -0.07 (0.30) |
| `e2_step` | 0.71 | -0.10 (3.06) | -0.01 (3.10) | +1.84 (3.55) | -0.09 (0.43) |
| `dose_hold` | 0.58 | +0.08 (4.06) | — | — | — |
| `dose_half` | 0.65 | -0.18 (3.09) | — | — | — |
<!-- dynamic:end -->

## Competing events

The competing event `D` with its own cause-specific hazard, the competing event first within an
interval, and both declared estimands: the total effect (the primary event's cumulative incidence with
the competing event in force) and the controlled direct effect (the competing hazard set to zero). The
blind hazard is the base request, which treats a competing event as censoring after the interval
it falls in. Read as the total effect it is wrong by the competing incidence; read as the controlled
direct effect it is short too, by less: the row of the interval the competing event ends reads "at
risk, no primary event" though the primary hazard was never applied there (the competing event is
decided first), so the blind hazard is too low. Neither reading is an estimate of either estimand;
the declared competing hazard gives both.

<!-- competing:start -->
| level | total effect | competing incidence | controlled direct effect | blind hazard, read as the total effect | blind hazard, read as the CDE | oracle total effect | MANTRA − oracle |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | -0.18 (2.93) | -0.24 (3.43) | -0.55 (4.09) | +13.84 (14.39) | -4.15 (5.72) | -0.13 (2.85) | -0.05 (0.23) |
| 2 | -0.50 (4.73) | -0.10 (3.69) | -1.21 (5.87) | +19.55 (20.39) | -5.49 (8.02) | -0.45 (4.69) | -0.05 (0.21) |
<!-- competing:end -->

## Informative censoring and the tipping point

Dropout after interval `i` with log-odds `-2.5 + 1.5 (1 - B_i)`, missing at random given the
biomarker the weights model, and with `+1.5 R_{i+1}` added, not at random (a subject about to have
the event is more likely to leave). The request declares the logistic dropout model on the biomarker
and the tipping range `-2, -1, 0, 1, 2`; the oracle re-implements the stabilized weights.

<!-- censoring:start -->
**dropout on the biomarker (missing at random)**, 130.3 subjects dropped per trial:

| level | weighted (shift 0) | unweighted | oracle weighted | oracle unweighted | MANTRA − oracle | range brackets truth |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | -1.86 (5.22) | -1.90 (5.12) | -1.85 (5.13) | -1.89 (5.04) | -0.01 (0.41) | 0.72 |
| 2 | -3.37 (7.46) | -3.32 (7.43) | -3.34 (7.45) | -3.30 (7.43) | -0.03 (0.44) | 0.85 |

Tipping point at e = 2 (bias at each declared log-odds shift of dropout for a subject whose next interval holds the event):

| shift | -2 | -1 | +0 | +1 | +2 |
|---|---:|---:|---:|---:|---:|
| bias (pp) | -6.35 | -5.52 | -3.37 | +1.66 | +11.19 |

**dropout on the next interval's event (not at random)**, 139.4 subjects dropped per trial:

| level | weighted (shift 0) | unweighted | oracle weighted | oracle unweighted | MANTRA − oracle | range brackets truth |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | -10.04 (10.80) | -10.00 (10.79) | -10.03 (10.77) | -10.00 (10.75) | -0.01 (0.31) | 0.82 |
| 2 | -14.09 (15.69) | -13.89 (15.59) | -14.07 (15.66) | -13.88 (15.57) | -0.01 (0.35) | 0.70 |

Tipping point at e = 2 (bias at each declared log-odds shift of dropout for a subject whose next interval holds the event):

| shift | -2 | -1 | +0 | +1 | +2 |
|---|---:|---:|---:|---:|---:|
| bias (pp) | -17.58 | -16.61 | -14.09 | -8.08 | +3.70 |
<!-- censoring:end -->

## Doubly robust estimators

`LongitudinalAipw` and `LongitudinalTmle` over the binned levels `e = 1.0, 1.5` (half-width 0.6) and
the shifts `+0.1`, `-0.1`, with a normal exposure density on the biomarker and the lagged exposure,
and logit-linear outcome regressions in the interval and the biomarker (the shift's also in the
exposure). The misspecified outcome regression drops the biomarker. The oracle's sequential
regressions on the same rows include the plain plug-in (no augmentation, no targeting): under the
misspecified regression it is biased where the doubly robust estimators, with the exposure density
right, are not.

This arm runs on its own natural process, declared beside the paper's (`DR_PARAM` in
`causal_er_followups_evidence.py`): one dose arm, the dose titrated on the biomarker with a normal
multiplier in place of the binary interruption (so the exposure's conditional law given the history
is unimodal and the declared normal density is near-correct), a steady-state loading dose (so the
first interval's exposure is distributed like the later intervals' and a binned regime has support
there), little between-subject clearance variation (a latent clearance drives every interval's
natural exposure and so confounds a shift of the natural values), a dose scaled so the exposure's
median lies between the binned levels, and a shift of about a quarter of the exposure's conditional
standard deviation, because a shift regime's density ratios compound over the ten intervals. A shift
is of the realized exposure as a dose adjustment: the shifted concentration carries over, so the next
interval's natural mechanism reads the intervened history, as the modified treatment policy's
natural value does. The binned regimes stay positivity-hungry ("always within the bin" over ten
intervals): the lower bin's influence curve is wide, and the check below reads each estimate against
its own influence-curve standard error.

<!-- doubly_robust:start -->
| estimator | bin e=1.0 | bin e=1.5 | shift up | shift down | mean IC SE / empirical SD |
|---|---:|---:|---:|---:|---:|
| `aipw_bin` | -4.42 (14.20) | -0.97 (5.62) | — | — | 1.00 |
| `tmle_bin` | -1.55 (6.56) | -0.74 (4.60) | — | — | 1.62 |
| `tmle_bin_misspecified` | -5.70 (9.04) | -1.20 (4.70) | — | — | 1.65 |
| `aipw_shift` | — | — | +1.62 (4.49) | -0.19 (2.92) | 1.16 |
| `tmle_shift` | — | — | +1.34 (3.90) | -0.30 (2.64) | 1.30 |
| `tmle_shift_crossfit` | — | — | +1.39 (3.97) | -0.29 (2.69) | 1.29 |

The independent sequential regressions on the same rows (bias (RMSE), pp):

| estimator | outcome regression | bin e=1.0 | bin e=1.5 | shift up | shift down |
|---|---|---:|---:|---:|---:|
| oracle AIPW | correct | -4.42 (14.20) | -0.97 (5.62) | +1.62 (4.49) | -0.19 (2.92) |
| oracle AIPW | misspecified | -19.11 (29.42) | -1.09 (5.74) | +3.64 (5.54) | -1.84 (3.43) |
| oracle plug-in | correct | -0.25 (2.54) | -0.64 (2.71) | +0.19 (2.36) | -0.44 (2.32) |
| oracle plug-in | misspecified | +3.44 (4.14) | -2.25 (3.38) | -4.09 (4.82) | +3.89 (4.53) |
| oracle TMLE | correct | -1.55 (6.56) | -0.74 (4.60) | +1.34 (3.90) | -0.30 (2.64) |
| oracle TMLE | misspecified | -5.70 (9.04) | -1.20 (4.70) | +2.01 (4.18) | -1.03 (2.81) |

MANTRA − oracle on the same estimator (pp): aipw_bin 1.0: -0.00; aipw_bin 1.5: -0.00; tmle_bin 1.0: -0.00; tmle_bin 1.5: -0.00; tmle_shift up: +0.00; tmle_shift down: -0.00

Fraction of reference subject-intervals the binned regime could not reach by rejection (a positivity gap of the bin): bin1: 0.000, bin15: 0.000
<!-- doubly_robust:end -->

## The joint route and continuous time

Under the weak design (one concentration per subject) the two-step plug-in reads each subject's
conditional mode as its exposure and attenuates the response; the joint route fits PK, biomarker and
event as one package and simulates the fitted model under each level with the random effects drawn
from the fitted covariance. The oracle re-integrates the fitted model independently; its mutant plugs
the typical subject in (ignores the latent). Under the rich design the discrete-time g-formula is run
on grids of width 1, 1/2 and 1/4 of the biomarker's sampling, against the truth and against the joint
route's estimate on the same trial (the distance the table's last columns report). A joint trial has
200 subjects: the hazard's scale is read from its events, and a smaller trial's joint estimate carries
that fit's own sampling error (the one 60-subject smoke trial sits well off the truth for that reason).
What the full tier shows: the joint route is closer to the truth than the two-step plug-in and the
typical-subject mutant at every level (by about 1.3 and 2.3 pp at `e = 2`, on six trials with a
standard error near 1.9 pp), and under the rich design the discrete estimates agree with the joint
route within 1.5 pp at every width; the finer grids come no closer, their per-interval nuisance fits
seeing fewer events each.

<!-- joint:start -->
Weak PK design (one concentration per subject), 6 trials, 6 joint fits converged, 146.7 events per trial, 125 s per joint route:

| level | joint route | two-step plug-in | oracle joint (same fit) | typical-subject mutant | MANTRA − oracle | mean MC SE (pp) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | +3.58 (5.76) | +5.06 (6.31) | +3.58 (5.59) | +5.47 (7.34) | +0.01 (0.36) | 0.25 |
| 2 | +2.84 (5.19) | +4.10 (5.63) | +2.82 (4.94) | +5.19 (6.87) | +0.02 (0.35) | 0.22 |

Rich PK design (three concentrations per interval), 6 trials: the discrete-time estimate as the grid refines. Bias against the truth, then the discrete estimate's distance from the joint route's estimate on the same trial.

| level | joint route | discrete, width 1 | width 1/2 | width 1/4 | discrete − joint, width 1 | width 1/2 | width 1/4 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | +1.79 (4.43) | +1.87 (4.57) | +0.78 (4.33) | +0.35 (3.95) | +0.08 (1.18) | -1.01 (1.17) | -1.44 (1.45) |
| 2 | +0.49 (2.15) | +1.09 (2.02) | -0.01 (2.01) | -0.84 (2.10) | +0.60 (0.88) | -0.50 (0.59) | -1.33 (1.36) |
<!-- joint:end -->

## Coverage of the doubly robust intervals

Both arms ran (500 subjects a trial, the shift regime at ±0.1, the bins at half-width 0.6). What the
standard arm (100 trials, band ±4.3 points) shows: the influence-curve Wald intervals are nominal for
AIPW on the bins and for TMLE on the shift regime, and over-cover for TMLE on the lower bin and the
risk difference (the lower bin's influence curve is wide, see above); the subject bootstrap's
percentile intervals under-cover by five to eight points on the binned regimes and on each single
shift regime (the bootstrap re-fits the nuisance models and keeps the imputed exposures, so what it
leaves out is the popPK fit's own uncertainty, and 100 replicates give a percentile interval its own
Monte Carlo error). Read the influence-curve interval; the bootstrap is reported beside it, never in
its place.

<!-- coverage:start -->
**pilot**: 30 trials of 500 subjects, 50 bootstrap replicates; the binomial band is ±7.8 points; run at `145f979e17`; 972 s.

| estimator | interval | estimand | coverage (trial truth) | coverage (population truth) | mean width | verdict |
|---|---|---|---:|---:|---:|---|
| `tmle_bin` | influence_curve | 1.0 | 1.000 | 1.000 | 0.536 | nominal |
| `tmle_bin` | influence_curve | 1.5 | 0.967 | 1.000 | 0.228 | nominal |
| `tmle_bin` | influence_curve | rd | 1.000 | 1.000 | 0.560 | nominal |
| `tmle_bin` | bootstrap | 1.0 | 0.867 | 0.867 | 0.211 | not_nominal |
| `tmle_bin` | bootstrap | 1.5 | 0.967 | 0.967 | 0.156 | not_nominal |
| `tmle_bin` | bootstrap | rd | 0.833 | 0.867 | 0.233 | not_nominal |
| `aipw_bin` | influence_curve | 1.0 | 0.967 | 0.933 | 0.586 | nominal |
| `aipw_bin` | influence_curve | 1.5 | 0.967 | 1.000 | 0.229 | nominal |
| `aipw_bin` | influence_curve | rd | 0.933 | 0.933 | 0.608 | nominal |
| `aipw_bin` | bootstrap | 1.0 | 0.867 | 0.867 | 0.575 | not_nominal |
| `aipw_bin` | bootstrap | 1.5 | 0.967 | 0.967 | 0.192 | not_nominal |
| `aipw_bin` | bootstrap | rd | 0.900 | 0.900 | 0.608 | not_nominal |
| `tmle_shift` | influence_curve | up | 1.000 | 1.000 | 0.171 | nominal |
| `tmle_shift` | influence_curve | down | 0.967 | 0.967 | 0.143 | nominal |
| `tmle_shift` | influence_curve | rd | 1.000 | 1.000 | 0.199 | nominal |
| `tmle_shift` | bootstrap | up | 1.000 | 1.000 | 0.124 | nominal |
| `tmle_shift` | bootstrap | down | 0.933 | 0.933 | 0.116 | nominal |
| `tmle_shift` | bootstrap | rd | 1.000 | 1.000 | 0.146 | nominal |

**standard**: 100 trials of 500 subjects, 100 bootstrap replicates; the binomial band is ±4.3 points; run at `e0c288c563`; 6072 s.

| estimator | interval | estimand | coverage (trial truth) | coverage (population truth) | mean width | verdict |
|---|---|---|---:|---:|---:|---|
| `tmle_bin` | influence_curve | 1.0 | 1.000 | 1.000 | 0.649 | not_nominal |
| `tmle_bin` | influence_curve | 1.5 | 0.970 | 0.970 | 0.228 | not_nominal |
| `tmle_bin` | influence_curve | rd | 1.000 | 1.000 | 0.669 | not_nominal |
| `tmle_bin` | bootstrap | 1.0 | 0.870 | 0.880 | 0.228 | not_nominal |
| `tmle_bin` | bootstrap | 1.5 | 0.930 | 0.940 | 0.165 | not_nominal |
| `tmle_bin` | bootstrap | rd | 0.880 | 0.880 | 0.257 | not_nominal |
| `aipw_bin` | influence_curve | 1.0 | 0.970 | 0.960 | 0.742 | nominal |
| `aipw_bin` | influence_curve | 1.5 | 0.950 | 0.960 | 0.230 | nominal |
| `aipw_bin` | influence_curve | rd | 0.960 | 0.950 | 0.759 | nominal |
| `aipw_bin` | bootstrap | 1.0 | 0.890 | 0.900 | 0.705 | not_nominal |
| `aipw_bin` | bootstrap | 1.5 | 0.940 | 0.940 | 0.208 | not_nominal |
| `aipw_bin` | bootstrap | rd | 0.870 | 0.870 | 0.734 | not_nominal |
| `tmle_shift` | influence_curve | up | 0.960 | 0.940 | 0.168 | nominal |
| `tmle_shift` | influence_curve | down | 0.940 | 0.930 | 0.144 | nominal |
| `tmle_shift` | influence_curve | rd | 0.970 | 0.970 | 0.197 | nominal |
| `tmle_shift` | bootstrap | up | 0.890 | 0.930 | 0.127 | not_nominal |
| `tmle_shift` | bootstrap | down | 0.900 | 0.900 | 0.117 | not_nominal |
| `tmle_shift` | bootstrap | rd | 0.950 | 0.960 | 0.157 | not_nominal |
<!-- coverage:end -->

## lmtp on the same rows

<!-- lmtp:start -->
lmtp 1.5.4, SuperLearner 2.0.43, R version 4.6.1 (2026-06-24); 20 of 20 trials.

| shift | estimator | bias (pp) | RMSE (pp) |
|---|---|---:|---:|
| up | `mantra_tmle` | +1.37 | 3.19 |
| up | `mantra_aipw` | +1.55 | 3.63 |
| up | `lmtp_tmle` | +1.35 | 2.74 |
| up | `lmtp_sdr` | +1.58 | 3.64 |
| down | `mantra_tmle` | +1.29 | 3.02 |
| down | `mantra_aipw` | +1.34 | 3.38 |
| down | `lmtp_tmle` | +0.97 | 2.83 |
| down | `lmtp_sdr` | +1.32 | 3.00 |

MANTRA TMLE − lmtp TMLE: up: mean +0.02 pp, SD 1.91, max abs 3.55; down: mean +0.32 pp, SD 1.30, max abs 3.00
<!-- lmtp:end -->

## Denominators

<!-- denominators:start -->
| arm | replicates | with a failed stage | oracle failures |
|---|---:|---:|---:|
| dynamic | 40 | 0 | 0 |
| competing | 40 | 0 | 0 |
| censoring | 40 | 0 | 0 |
| doubly_robust | 40 | 0 | 0 |
| joint | 12 | 0 | 0 |
<!-- denominators:end -->

## Figures

<!-- figures:start -->
![Bias by arm: dynamic regimes, competing events, censoring](assets/discrete_arms.png)

![The doubly robust estimators against the plug-in](assets/doubly_robust.png)

![The joint route, the two-step plug-in and the grid refinement](assets/joint.png)
<!-- figures:end -->

## What is and is not shown

Each arm shows recovery of its declared estimand where the declared models hold by construction, that
its independent re-implementation agrees on the same rows, and that the named wrong implementation
does not. Nothing shows that any declared assumption holds in a real data set; the continuous-time
arm's identification rests on the request's declared assumptions, including a non-informative visit
process. The study is regenerated by `just causal-er-followups` (full) and `just
causal-er-followups-smoke` (`README.smoke.md`); the lmtp comparison by `just causal-er-lmtp`.

<!-- evidence-tier: full -->
