# Weak-direction probes: perturbation, profile likelihood and geodesics (issue #47)

Issue #47 asks for weak-direction perturbation and profile-likelihood/geodesic probes in the geometry
report, and the Phase 5 gate (spec section 10) asks that such diagnostics "predict or explain
approximation, convergence, uncertainty, or model-discrimination failures better than simpler
baselines on predeclared scenarios".

## What exists

| Probe | Where | Evidence |
| --- | --- | --- |
| Weak-direction perturbation (straight, both signs, fixed chart radius and unit information distance) | `GeometryReport.weak_direction_probes`, `mantra geometry` | `crates/mantra-geometry/tests/weak_direction_quadratic.rs` |
| Quadratic prediction beside every perturbation (`1/2 eps^2 lambda`, symmetric mean, antisymmetric part) | `WeakDirectionProbe.quadratic_check` | same file: the error shrinks 4x per halving of the radius |
| Profile likelihood along each weak eigendirection | `GeometryReport.profile_probes` (opt-in `profile_probes` request field), composed in `mantra-api` from the directional profile in `mantra-explore` | `crates/mantra-explore/tests/directional_profile.rs` (closed-form Schur-complement oracle), `crates/mantra-cli/tests/geometry_cli.rs` |
| Geodesic probes of the declared metric field | `GeometryReport.geodesic_probes` (issue #48) | `validation/curvature_geometry/` |

A profile probe is *not* the straight probe with a better name. The straight probe moves along the
eigenvector with every other coordinate held; the profile moves every other chart coordinate of the
model to its optimum, in the Euclidean orthogonal complement of the direction. For an eigenvector of
the full-chart observed Hessian the two curvatures coincide, so a difference measures coupling to
coordinates the information block does not contain, or non-quadratic behaviour. Profile probes are
computed by `mantra_api::geometry_probes::analyze_geometry_with_profile_probes` (the `mantra
geometry` command calls it); plain `analyze_geometry` refuses a request that asks for them rather
than returning a report that silently lacks them (explore depends on geometry through fit, so
geometry cannot call it).

## Predeclared gate (written before the gate script was run)

**Question.** Does a weak-direction probe at a fitted model predict how badly the Wald (quadratic)
approximation of the objective fails along a *different*, scientifically named coordinate, better
than the simple spectral baselines?

**Scenarios (12, fixed before running).** The design of the issue #48 MLE-anchored gate: the
indirect-response model `validation/curvature_geometry/fixtures/pkpd_irm.model.json`, residual scale
multiplier `s in {1, 3, 10}` x data-generating `IC50 in {10, 30, 100, 300}` mg, 6 subjects, 7 times,
two endpoints, seed 7, IIV on, residual noise on; the anchor of each scenario is its `mantra fit`
model (default `Rtr`). **These are the same datasets as the #48 v2 gate**, so they are not held out;
what is new is the outcome and the predictors, and both are declared here. One dataset per scenario
is a limitation: the outcome carries sampling noise that a replicate design would average out.

**Outcome (computed without any of the code under test).** The Wald deficit and the profile deficit
of `LaplaceContinuous` along `log IC50` at `d = 0.7`:

* `W = d^2 / (2 v)` with `v` the fit report's coordinate variance of `log IC50` (inverse of the full
  observed Laplace Hessian, `uncertainty.parameter_summaries`);
* `D(x)` = nuisance-profiled NLL at `log IC50 = anchor + x` minus the profile at `x = 0`, from
  `mantra explore` (7-point grid on `[-d, d]`, gradient tolerance `2e-2` as in #48 because the
  default is below the ODE finite-difference noise);
* `O = | ln( (D(+d) + D(-d)) / (2 W) ) |`. `O = 0` means the quadratic approximation is exact over the
  window; `O` grows as the realized profile departs from it in either direction.

**Predictors** (all on the weakest eigendirection, the highest index, of the report at the fitted
anchor; none uses the `log IC50` coordinate):

* `P_straight` = `|r_s - 1|`, `r_s` = realized / predicted objective change of the straight
  unit-information-distance probe (`quadratic_check.ratio`), observed-Hessian run
  (`population_laplace_nll_observed_hessian`, the curvature the Wald interval inverts);
* `P_profile` = `|r_p - 1|`, `r_p` = `symmetric_mean_over_prediction` of the profile probe at the same
  unit information distance, same run;
* `P_geodesic` = the geodesic departure of issue #48 (maximum over completed branches of
  `|endpoint - (theta0 + v T)| / |v T|`, chart norm), from the expected-FIM run with the #48 curvature
  request (`individual_expected_fim_at_eta_zero`; curvature needs a tensorial metric and rejects the
  observed Hessian).

**Baselines** (every one, from both runs where defined): `log10` condition number, `1 / lambda_min`
(each from the expected-FIM and the observed-Hessian run), and the #48 straight-probe objective
asymmetry `|c(+) - c(-)| / (|c(+)| + |c(-)|)` (expected-FIM run).

**Gate, per probe predictor** (three verdicts, no multiplicity correction, said plainly): *met* iff
Spearman `rho(P, O) >= 0.7` over the evaluable scenarios **and** `rho` is strictly larger than
`max |rho|` over *all* baselines. Otherwise *not met*, and the table is the result. A scenario is
evaluable when its fit converged, neither geometry report is `failed`, the probe the predictor reads
has both signed endpoints evaluated, and the outcome is defined (`v > 0`, three profile points
evaluated). Excluded scenarios stay in the table with the reason. Twelve points is a small sample
(`p = 0.01` for `rho = 0.7` unadjusted); the verdicts are descriptive of this family, not general.

**Not covered by this first declaration, stated rather than implied.** Uncertainty (interval
coverage), convergence failure and model discrimination have no outcome in the gate above; the second
declaration below adds them. The first gate addresses *approximation failure of the quadratic (Wald)
description along `log IC50`* only: a met verdict would mean that and nothing more.

## Second declaration: uncertainty, convergence and model discrimination

**Declared after the approximation result above was seen** (it was not met for any probe), and before the
script that scores these outcomes (`validation/scripts/weak_direction_probes_outcomes.py`) was run on the
real design. These three outcomes were chosen because spec section 10 names them, not because of how any
probe scored on the first; but the choice of *which further outcomes to try* came after a negative result and
the multiplicity is said plainly: four outcomes, each with its own gate, no correction.

**Same scenarios, predictors, baselines and rule** as above (12 scenarios; `P_straight`, `P_profile`,
`P_geodesic` read from `reports/gate.json`, i.e. at the seed-7 anchor fit; the same baselines; *met* iff the
probe's signed Spearman `rho >= 0.7` over evaluable scenarios and `rho` is strictly above `max |rho|` over all
baselines), one verdict per outcome, plus these additions: a percentile-bootstrap 90% interval of each `rho`
(2000 resamples of the scenarios, descriptive, not part of the rule); for the uncertainty gate only, one more
baseline, the Wald variance of `log IC50` at the anchor fit (the obvious simplest predictor of an interval's
trouble); and a gate is **not evaluable**, with no verdict, when its outcome takes fewer than 4 distinct
values over the 12 scenarios, because a rank correlation of a near-constant is not a verdict.

**Uncertainty: Wald under-coverage of `log IC50`.** Per scenario, `K = 30` datasets are simulated from the
scenario's data-generating model (`mantra simulate --replicates 30 --with-variability --seed 1000`, same
design and subjects as above; the seed-7 anchor dataset is not among them) and each is fitted with `mantra
fit` from the data-generating values (as the anchor fits are). The Wald interval is `estimate +- z SE` from the
fit's `log IC50` coordinate summary; the Wilks interval is read from the nuisance-profiled
`LaplaceContinuous` NLL along `log IC50` (`mantra explore`, 25 grid points on `estimate +- 3.5 SE_Wald`,
gradient tolerance `2e-2`, the fitted model as anchor), `profile_confidence_set` at each level; levels
80/90/95%. Coverage is of the data-generating `log IC50`. A fit failure, or a fit without a positive finite
variance, is a miss for both intervals (denominator `K`). A Wilks side that ends before a crossing counts as
unbounded on that side (covers), and the number of such intervals is reported; a profile with failed or
non-converged points keeps the interval it produced and the counts are reported. Outcome `U` = mean over the
three levels of `(nominal - Wald coverage)`: positive means the Wald interval under-covers. The profile
coverage and Wilson intervals are reported beside it. Declared limitation: at `K = 30` a scenario's coverage
has a standard error of about 0.04-0.08, so `U` is noisy and the correlation is attenuated.

**Convergence: dependence on the start.** Per scenario the seed-7 anchor dataset is fitted from `S = 12`
declared perturbed starts (one draw with seed 20261006, identical for every scenario): each fixed parameter and
residual SD of the data-generating model is multiplied by a log-uniform factor in `[1/3, 3]`, the `Omega`
diagonal by one in `[1/5, 5]`; default `mantra fit` (`Rtr`, 30 iterations). A reference fit from the
data-generating values is also run and takes part only in finding the best objective. Every start is a row,
classified against the best terminal NLL in the scenario: `failed` (the process errored), `not_converged`,
`best` (gap <= 0.01), `near` (<= 0.1), `worse_mode` (> 0.1). Outcome `C` = fraction of the 12 starts that are not
`best` (failures in the denominator). Active boundary diagnostics are flagged, not classed. Secondary,
descriptive: the largest NLL gap among converged starts.

**Model discrimination: failing to prefer the true model.** The competitor is the nested "no drug effect"
model: the inhibition term `IMAX * Central / (IC50 + Central)` of the response derivative is replaced by
zero and `IMAX`, `IC50` and their individual parameters are removed (a JSON edit of the same model file, so
the same endpoints, IIV and residual parameters). On the same 30 datasets as the uncertainty outcome it is
fitted from the data-generating values of its remaining parameters. The true model is preferred on a dataset
when `NLL(competitor) - NLL(true) > 2` (AIC with two parameters fewer; a descriptive threshold, not a
likelihood-ratio test, because `IMAX = 0` is on the boundary). A failed or non-converged fit of either model
is a non-discrimination (denominator `K`). Outcome `M` = fraction of the 30 datasets that do not prefer the
true model. **Fallback, declared:** if the competitor cannot be compiled, or its fits fail systematically, the
outcome is reported as not covered with the reason and is not replaced by an easier one.

**Said before running.** One dataset per scenario feeds the predictors while the outcomes are properties of
the scenario's design (replicates for `U` and `M`; starts of the anchor dataset for `C`); the probes are read at
one fit and asked to rank designs. Of the three outcomes `C` is the least likely to vary across scenarios.

<!-- BEGIN GENERATED -->
## Gate result (generated from `reports/gate.json`)

12 scenarios, residual scale x data-generating IC50 as declared above; seed 7, 6 subjects; outcome window `d = 0.7`; profile probes with 7 points, gradient tolerance 0.02.

### Verdicts

| probe predictor | n | Spearman rho | strongest baseline | its \|rho\| | gate |
|---|---|---|---|---|---|
| straight probe \|ratio - 1\| | 12 | -0.455 | 1/lambda_min (expected FIM) | 0.944 | not met |
| profile probe \|ratio - 1\| | 12 | 0.867 | 1/lambda_min (expected FIM) | 0.944 | not met |
| geodesic departure | 12 | -0.888 | 1/lambda_min (expected FIM) | 0.944 | not met |

**Reading.** No probe predictor meets the declared gate. This is a statement about approximation failure of the quadratic (Wald) description along `log IC50` in this 12-scenario family, one dataset per scenario. Uncertainty, convergence and model discrimination have their own gates in the second declaration (results below when `reports/outcomes.json` exists).

**Signs.** A predictor is meant to rise with the outcome. The declared rule requires the probe's own signed `rho >= 0.7` and compares it with each baseline's `|rho|`; both are applied as declared. Negative correlations here: straight probe |ratio - 1| (-0.455), geodesic departure (-0.888), log10 condition (expected FIM) (-0.0699), 1/lambda_min (expected FIM) (-0.944), 1/lambda_min (observed Hessian) (-0.923), straight-probe asymmetry (#48 baseline) (-0.252). A negative `rho` means the quantity falls as the quadratic approximation worsens, so it ranks scenarios but not in the direction a failure predictor should; it counts against the probe's own verdict and still counts as a baseline's `|rho|`.

**What the weakest direction was.** In 9 of 12 scenarios it loads on `log_IC50` (absolute loading >= 0.5 of a unit vector); in 3 it does not (s1_ic10 -> omega_log_cholesky_0_0, s1_ic30 -> omega_log_cholesky_0_0, s1_ic100 -> omega_log_cholesky_0_0). A predictor read from a direction that is not the outcome's coordinate tells about that other direction, so the scenario split itself can drive a rank correlation.

**Post hoc, not part of the verdict.** The same correlations restricted to the scenarios whose weakest direction loads on `log_IC50` (n = 9), chosen after seeing the table above:

| quantity | n | Spearman rho (post hoc subset) |
|---|---|---|
| straight probe \|ratio - 1\| | 9 | 0.233 |
| profile probe \|ratio - 1\| | 9 | 0.683 |
| geodesic departure | 9 | -0.733 |
| log10 condition (expected FIM) | 9 | 0 |
| 1/lambda_min (expected FIM) | 9 | -0.867 |
| log10 condition (observed Hessian) | 9 | 0.117 |
| 1/lambda_min (observed Hessian) | 9 | -0.817 |
| straight-probe asymmetry (#48 baseline) | 9 | -0.267 |

![predictors against the outcome](assets/gate_scatter.png)

![|rho| of probes and baselines](assets/gate_rho.png)

### All correlations (probes and every baseline)

| quantity | n | Spearman rho |
|---|---|---|
| straight probe \|ratio - 1\| | 12 | -0.455 |
| profile probe \|ratio - 1\| | 12 | 0.867 |
| geodesic departure | 12 | -0.888 |
| log10 condition (expected FIM) | 12 | -0.0699 |
| 1/lambda_min (expected FIM) | 12 | -0.944 |
| log10 condition (observed Hessian) | 12 | 0.434 |
| 1/lambda_min (observed Hessian) | 12 | -0.923 |
| straight-probe asymmetry (#48 baseline) | 12 | -0.252 |

### Per-scenario table

| scenario | fit converged | observed status | expected status | P_straight | P_profile | P_geodesic | log10 cond (exp) | log10 cond (obs) | outcome O | weakest direction (dominant loading; log IC50 loading) | exclusions |
|---|---|---|---|---|---|---|---|---|---|---|---|
| s1_ic10 | True | ok | ok | 0.02789 | 0.02789 | 0.009861 | 3.46 | 3.81 | 0.3111 | omega_log_cholesky_0_0 (1); 0.0022 | evaluable |
| s1_ic30 | True | ok | warning | 0.02788 | 0.02788 | 0.01337 | 3.49 | 3.87 | 0.2282 | omega_log_cholesky_0_0 (1); 0.0023 | evaluable |
| s1_ic100 | True | ok | ok | 0.02786 | 0.02785 | 0.02712 | 3.81 | 3.98 | 0.118 | omega_log_cholesky_0_0 (1); 0.0092 | evaluable |
| s1_ic300 | True | warning | warning | 0.6161 | 0.009 | 0.09418 | 4.5 | 4.66 | 0.04133 | log_IC50 (0.797); 0.8 | evaluable |
| s3_ic10 | True | ok | warning | 0.09343 | 0.009006 | 0.02948 | 3.43 | 3.06 | 0.05416 | log_IC50 (0.818); 0.82 | evaluable |
| s3_ic30 | True | ok | warning | 0.1718 | 0.005953 | 0.03809 | 3.45 | 3.26 | 0.03444 | log_IC50 (0.81); 0.81 | evaluable |
| s3_ic100 | True | warning | warning | 0.3508 | 0.002772 | 0.07188 | 3.73 | 3.72 | 0.004338 | log_IC50 (0.812); 0.81 | evaluable |
| s3_ic300 | True | warning | warning | 0.425 | 0.01287 | 0.1627 | 4.25 | 4.33 | 0.02271 | log_IC50 (0.819); 0.82 | evaluable |
| s10_ic10 | True | warning | warning | 0.1109 | 0.003452 | 0.09536 | 3.33 | 2.75 | 0.01937 | log_IC50 (0.805); 0.81 | evaluable |
| s10_ic30 | True | warning | warning | 0.1264 | 8.382e-05 | 0.1106 | 3.35 | 2.91 | 0.01013 | log_IC50 (0.801); 0.8 | evaluable |
| s10_ic100 | True | warning | warning | 0.1358 | 0.003657 | 0.1876 | 3.56 | 3.25 | 9.646e-05 | log_IC50 (0.804); 0.8 | evaluable |
| s10_ic300 | True | warning | warning | 0.08777 | 0.002146 | 0.3511 | 3.95 | 3.57 | 0.003645 | log_IC50 (0.8); 0.8 | evaluable |

### Profile probe against the straight probe

| scenario | straight ratio (unit info.) | profile ratio (unit info.) | straight ratio (fixed 0.1) | profile ratio (fixed 0.1) | profile points evaluated | profile status |
|---|---|---|---|---|---|---|
| s1_ic10 | 1.028 | 1.028 | 1.003 | 1.003 | 7/7 | ok |
| s1_ic30 | 1.028 | 1.028 | 1.003 | 1.003 | 7/7 | ok |
| s1_ic100 | 1.028 | 1.028 | 1.003 | 1.003 | 7/7 | ok |
| s1_ic300 | 1.616 | 0.991 | 1.025 | 0.9995 | 7/7 | ok |
| s3_ic10 | 1.093 | 0.991 | 1.007 | 0.9993 | 7/7 | ok |
| s3_ic30 | 1.172 | 0.994 | 1.01 | 0.9997 | 7/7 | ok |
| s3_ic100 | 1.351 | 1.003 | 1.014 | 1 | 7/7 | ok |
| s3_ic300 | 1.425 | 1.013 | 1.017 | 1 | 7/7 | ok |
| s10_ic10 | 1.111 | 0.9965 | 1.005 | 0.9998 | 7/7 | ok |
| s10_ic30 | 1.126 | 1 | 1.005 | 1 | 7/7 | ok |
| s10_ic100 | 1.136 | 1.004 | 1.006 | 1.001 | 7/7 | ok |
| s10_ic300 | 1.088 | 1.002 | 1.004 | 1.001 | 7/7 | ok |

A ratio is realized / predicted objective change (`1/2 t^2 lambda`); the straight probe holds every other coordinate, the profile re-optimizes them.

![profile vs the metric's quadratic prediction](assets/profile_vs_prediction.png)

## Second gate result (generated from `reports/outcomes.json`)

12 scenarios; uncertainty and model discrimination: K = 30 datasets per scenario (seed 1000); convergence: 12 declared starts (seed 20261006) of the seed-7 dataset. Wall time of the run 1.92e+03 s (profile 19.4 s each, fits 0.22 s each).

### Verdicts

**Uncertainty: Wald under-coverage of `log IC50` (U).** The outcome takes 9 distinct values over the scenarios.

| probe predictor | n | Spearman rho | bootstrap 90% interval | strongest baseline | its \|rho\| | gate |
|---|---|---|---|---|---|---|
| straight probe \|ratio - 1\| | 12 | -0.0281 | [-0.56, 0.49] | 1/lambda_min (expected FIM) | 0.516 | not met |
| profile probe \|ratio - 1\| | 12 | -0.512 | [-0.87, 0.011] | 1/lambda_min (expected FIM) | 0.516 | not met |
| geodesic departure | 12 | 0.449 | [-0.18, 0.86] | 1/lambda_min (expected FIM) | 0.516 | not met |

Reading: no probe predictor meets the declared gate.

**Convergence: fraction of perturbed starts not at the best objective (C).** The outcome takes 9 distinct values over the scenarios.

| probe predictor | n | Spearman rho | bootstrap 90% interval | strongest baseline | its \|rho\| | gate |
|---|---|---|---|---|---|---|
| straight probe \|ratio - 1\| | 12 | 0.0668 | [-0.74, 0.64] | log10 condition (observed Hessian) | 0.977 | not met |
| profile probe \|ratio - 1\| | 12 | 0.612 | [0.22, 0.82] | log10 condition (observed Hessian) | 0.977 | not met |
| geodesic departure | 12 | -0.204 | [-0.66, 0.26] | log10 condition (observed Hessian) | 0.977 | not met |

Reading: no probe predictor meets the declared gate.

**Model discrimination: fraction of replicates not preferring the true model (M).** The outcome takes 4 distinct values over the scenarios.

| probe predictor | n | Spearman rho | bootstrap 90% interval | strongest baseline | its \|rho\| | gate |
|---|---|---|---|---|---|---|
| straight probe \|ratio - 1\| | 12 | 0.156 | [-0.32, 0.59] | 1/lambda_min (observed Hessian) | 0.753 | not met |
| profile probe \|ratio - 1\| | 12 | -0.22 | [-0.66, 0.29] | 1/lambda_min (observed Hessian) | 0.753 | not met |
| geodesic departure | 12 | 0.753 | [0.49, 0.89] | 1/lambda_min (observed Hessian) | 0.753 | not met |

Reading: no probe predictor meets the declared gate. geodesic departure reaches rho >= 0.7 but is exactly tied with the strongest baseline (the outcome has few distinct values, so their rank patterns coincide); the declared rule needs *strictly* above, so it is not met.

![probe predictors against each new outcome](assets/outcomes_scatter.png)

![|rho| of probes and baselines per outcome](assets/outcomes_rho.png)

### All correlations

| quantity | rho with U (uncertainty) | rho with C (convergence) | rho with M (model discrimination) |
|---|---|---|---|
| straight probe \|ratio - 1\| | -0.0281 | 0.0668 | 0.156 |
| profile probe \|ratio - 1\| | -0.512 | 0.612 | -0.22 |
| geodesic departure | 0.449 | -0.204 | 0.753 |
| log10 condition (expected FIM) | 0.179 | 0.851 | 0.496 |
| 1/lambda_min (expected FIM) | 0.516 | -0.376 | 0.643 |
| log10 condition (observed Hessian) | -0.165 | 0.977 | 0.101 |
| 1/lambda_min (observed Hessian) | 0.495 | -0.243 | 0.753 |
| straight-probe asymmetry (#48 baseline) | 0.228 | 0.622 | 0.386 |
| Wald variance of log IC50 (uncertainty gate only) | 0.495 | n/a (not a baseline of this gate) | n/a (not a baseline of this gate) |

### Uncertainty per scenario

| scenario | fit failed | fit not converged | Wald coverage 80/90/95% | profile coverage 80/90/95% | Wald 95% Wilson | profile 95% Wilson | profile 95% open-ended | invalid profiles | profile 95% covered by a valid profile | U |
|---|---|---|---|---|---|---|---|---|---|---|
| s1_ic10 | 0/30 | 0/30 | 0.87/0.93/0.93 | 0.90/0.93/0.93 | [0.79, 0.98] | [0.79, 0.98] | 0 | 0 | 28/30 | -0.0278 |
| s1_ic30 | 0/30 | 0/30 | 0.73/0.87/0.90 | 0.73/0.87/0.93 | [0.74, 0.97] | [0.79, 0.98] | 0 | 0 | 28/30 | 0.05 |
| s1_ic100 | 0/30 | 0/30 | 0.73/0.80/0.90 | 0.80/0.87/0.93 | [0.74, 0.97] | [0.79, 0.98] | 9 | 9 | 19/30 | 0.0722 |
| s1_ic300 | 0/30 | 0/30 | 0.83/0.87/0.87 | 0.87/0.87/0.93 | [0.70, 0.95] | [0.79, 0.98] | 18 | 18 | 10/30 | 0.0278 |
| s3_ic10 | 0/30 | 0/30 | 0.83/0.90/0.97 | 0.87/0.93/0.97 | [0.83, 0.99] | [0.83, 0.99] | 0 | 0 | 29/30 | -0.0167 |
| s3_ic30 | 0/30 | 0/30 | 0.73/0.80/0.87 | 0.77/0.90/0.97 | [0.70, 0.95] | [0.83, 0.99] | 1 | 1 | 28/30 | 0.0833 |
| s3_ic100 | 0/30 | 0/30 | 0.73/0.77/0.90 | 0.80/0.87/0.93 | [0.74, 0.97] | [0.79, 0.98] | 7 | 5 | 23/30 | 0.0833 |
| s3_ic300 | 0/30 | 5/30 | 0.83/0.83/0.87 | 0.80/0.83/0.90 | [0.70, 0.95] | [0.74, 0.97] | 24 | 16 | 11/30 | 0.0389 |
| s10_ic10 | 0/30 | 0/30 | 0.77/0.87/0.87 | 0.83/0.93/1.00 | [0.70, 0.95] | [0.89, 1.00] | 2 | 1 | 29/30 | 0.05 |
| s10_ic30 | 0/30 | 0/30 | 0.80/0.83/0.87 | 0.83/0.90/0.97 | [0.70, 0.95] | [0.83, 0.99] | 9 | 3 | 26/30 | 0.05 |
| s10_ic100 | 0/30 | 3/30 | 0.73/0.80/0.80 | 0.83/0.80/0.90 | [0.63, 0.90] | [0.74, 0.97] | 25 | 9 | 19/30 | 0.106 |
| s10_ic300 | 1/30 | 3/30 | 0.70/0.77/0.83 | 0.70/0.73/0.83 | [0.66, 0.93] | [0.66, 0.93] | 27 | 3 | 23/30 | 0.117 |

**Added after a smoke run, before the full run (descriptive; it does not enter `U`).** The profile's centre grid point is the fit itself, so a valid profile reproduces the fit's objective there. For some replicates it does not: the nuisance minimizer's chain settles in a worse basin and the Wilks interval is then not an interval of the fitted profile. In the one smoke-run case examined the profile was flat across the whole `IC50` window at the competitor (no-drug-effect) model's NLL, which suggests that plateau; it was not examined in the others. 65 of 360 replicate profiles are invalid by this check (centre value differs from the fit objective by more than 0.01 nats). The profile coverage columns keep their intervals as declared; the 'valid profile' column counts a covered replicate only when its profile was valid.

![coverage of true log IC50, Wald vs profile](assets/coverage_by_scenario.png)

### Convergence per scenario

| scenario | best | near | worse_mode | not_converged | failed | starts with boundary diagnostics | largest converged NLL gap | C |
|---|---|---|---|---|---|---|---|---|
| s1_ic10 | 5 | 0 | 0 | 7 | 0 | 1 | 4.9e-10 | 0.583 |
| s1_ic30 | 4 | 0 | 1 | 7 | 0 | 3 | 88.6 | 0.667 |
| s1_ic100 | 4 | 0 | 5 | 3 | 0 | 7 | 73.2 | 0.667 |
| s1_ic300 | 2 | 0 | 4 | 4 | 2 | 5 | 49.9 | 0.833 |
| s3_ic10 | 9 | 0 | 1 | 2 | 0 | 1 | 53.1 | 0.25 |
| s3_ic30 | 9 | 0 | 0 | 2 | 1 | 1 | 1.91e-09 | 0.25 |
| s3_ic100 | 6 | 0 | 4 | 2 | 0 | 4 | 33.3 | 0.5 |
| s3_ic300 | 3 | 0 | 3 | 4 | 2 | 5 | 17.2 | 0.75 |
| s10_ic10 | 10 | 0 | 1 | 1 | 0 | 1 | 17.1 | 0.167 |
| s10_ic30 | 11 | 0 | 0 | 1 | 0 | 0 | 1.54e-09 | 0.0833 |
| s10_ic100 | 7 | 0 | 2 | 3 | 0 | 2 | 8.26 | 0.417 |
| s10_ic300 | 6 | 0 | 2 | 4 | 0 | 6 | 3.73 | 0.5 |

### Post hoc decompositions (chosen after the verdict tables; not part of any gate)

* **`C` mixes two things.** Of the 144 perturbed starts, 40 ended `not_converged` (the 30-iteration budget), and 7 of those were already within 0.01 NLL of the best objective; the rest of `C` is starts that converged to a worse mode. Spearman rho of each predictor with the fraction of starts in the `worse_mode` class alone (n = 12):

| quantity | n | rho with the worse-mode fraction |
|---|---|---|
| straight probe \|ratio - 1\| | 12 | 0.199 |
| profile probe \|ratio - 1\| | 12 | 0.032 |
| geodesic departure | 12 | 0.199 |
| log10 condition (expected FIM) | 12 | 0.779 |
| 1/lambda_min (expected FIM) | 12 | 0.121 |
| log10 condition (observed Hessian) | 12 | 0.58 |
| 1/lambda_min (observed Hessian) | 12 | 0.199 |
| straight-probe asymmetry (#48 baseline) | 12 | 0.844 |

* **`M` is almost entirely fit non-convergence, not a small likelihood gap.** Of 360 replicates, 12 have no NLL gap because a fit failed or did not converge (12 with the true model, 0 with the competitor) and only 3 have a defined gap at or below the threshold. A `M` correlation therefore ranks scenarios by how often the 30-iteration fit of the true model fails to converge, which is the convergence outcome again, not a discrimination power curve.


### Model discrimination per scenario

| scenario | true model preferred | competitor fits failed | competitor not converged | undefined NLL gap (a fit failed or did not converge) | median NLL gap | M |
|---|---|---|---|---|---|---|
| s1_ic10 | 30/30 | 0 | 0 | 0 | 95 | 0 |
| s1_ic30 | 30/30 | 0 | 0 | 0 | 88 | 0 |
| s1_ic100 | 30/30 | 0 | 0 | 0 | 73.7 | 0 |
| s1_ic300 | 30/30 | 0 | 0 | 0 | 51.7 | 0 |
| s3_ic10 | 30/30 | 0 | 0 | 0 | 51 | 0 |
| s3_ic30 | 30/30 | 0 | 0 | 0 | 44.5 | 0 |
| s3_ic100 | 30/30 | 0 | 0 | 0 | 32.8 | 0 |
| s3_ic300 | 25/30 | 0 | 0 | 5 | 17.5 | 0.167 |
| s10_ic10 | 30/30 | 0 | 0 | 0 | 15.5 | 0 |
| s10_ic30 | 30/30 | 0 | 0 | 0 | 11.6 | 0 |
| s10_ic100 | 27/30 | 0 | 0 | 3 | 6.95 | 0.1 |
| s10_ic300 | 23/30 | 0 | 0 | 4 | 3.39 | 0.233 |
<!-- END GENERATED -->
