# Curvature and geodesic diagnostics (issue #48)

Contract and derivation: [`docs/curvature-geodesics.md`](../../docs/curvature-geodesics.md).
Request/report: `mantra.geometry-request/v1alpha2` / `mantra.geometry-report/v1alpha2`, opt-in via
`GeometryRequest.curvature`.

## Status of the evidence (read this first)

| Gate | State |
| --- | --- |
| Analytic fixtures (Euclidean, flat polar chart, sphere +1, hyperbolic -1, 1-D exponential, equivalent sphere chart, step convergence, Bianchi/antisymmetry, geodesic great circle with norm conservation, metric-failure termination) | **Done.** `crates/mantra-manifolds/src/curvature.rs` tests; tables and plots below from `cargo run --example curvature_evidence`. References are closed forms, not a second numerical implementation, and the frozen-anchor and sign-swap wrong implementations are shown to fail. |
| Contract, provenance, eligibility, ridge policy, failure accounting, MC seed/replicate provenance, CLI | **Done.** `crates/mantra-geometry/src/curvature.rs` and `crates/mantra-cli/tests/geometry_cli.rs` tests |
| NLME baselines (oral, Michaelis-Menten) | **Done**: stable, near-zero curvature, geodesics complete |
| PKPD strong-nonlinearity predictive gate vs. baselines | **Run, NOT MET** in both declared designs (v1 truth anchor, v2 MLE anchor). Tables and plots below. |
| Monte Carlo CRN qualification | **Run, kind demoted.** Step-stability is not sufficient: the replicate x seed sweep below does not converge and is not comparable to the deterministic value, so `monte_carlo_expected_fim` is rejected for curvature (`status: unsupported`, maintainer decision 2026-10-01) |
| `just check`, `just schemas-check`, full `just validation` | Run locally 2026-10-01, all exit 0 (no CI exists). The curvature steps in `just validation` take seconds. |
| R binding parity | Not done; tracked by #43 (R geometry/fitting commands). The `v1alpha2` geometry contract is a breaking change for any R caller of `v1alpha1`. |

## What the results say (no gate is claimed)

<!-- finding-1:start -->
1. **Curvature is real but tiny at the information scales these models have.** In `K` units of
   inverse squared information distance, every eta=0 expected-FIM scenario here whose geometry did not fail has
   `|K| <= 0.179` (oral and MM baselines: `|K| <= 0.00699`). Because `K` scales like `1 / G`, it grows as the data get noisier
   (in v1, where the data and anchor are held fixed, `K` is almost exactly proportional to the squared
   residual scale: the ratio to the residual-scale-1 scenario at the same anchor is 9.0 for a residual scale of 3, 100.0 for a residual scale of 10) and
   it is largely a restatement of "less information", which `1 / lambda_min` and the condition
   number already measure.
<!-- finding-1:end -->

<!-- finding-2:start -->
2. **PKPD gate, v1 (truth anchor): not met.** `rho(|K|, A) = 0.657` over the 6 scenarios whose
   geometry did not fail (9 in the design), below the predeclared 0.7, and below `1 / lambda_min` (0.943) and the geodesic
   departure (0.943). The 3 scenarios that fail explicitly (at IC50 = 1000 mg; the expected FIM is
   rank deficient there) stay in the table. v1 also showed a design flaw: the anchor is not the profile minimum (3 of 6 usable scenarios have a negative `D`), and the straight-probe baseline is a constant 1.
<!-- finding-2:end -->

<!-- finding-3:start -->
3. **PKPD gate, v2 (MLE anchor, declared after seeing v1): not met.** `rho(|K|, A) = 0.52` over 12
   scenarios against 0.74 for geodesic departure and 0.63 for the condition number. Curvature does
   not beat the simpler baselines on this outcome.
<!-- finding-3:end -->

<!-- finding-4:start -->
4. **Monte Carlo curvature is not trustworthy at these replicate counts even though it passes the
   step-stability check, so the kind is rejected for curvature.** All 15 runs (10-200 replicates x 3 seeds) report `scalar_stable = true`, yet
   the scalar curvature ranges from -0.51 to +0.30 across seeds and counts, does not settle as
   replicates grow, and none is within 10% of the deterministic -0.007. A fixed seed (common random numbers)
   makes the field smooth, not unbiased: the derivative of a sampled metric is dominated by its
   sampling structure. `reports/oral_curvature_report.monte_carlo.json`
   is the explicit rejection report (`status: unsupported`).
<!-- finding-4:end -->

5. The oral and MM reports are checked in for provenance; the PKPD gate is on demand because it is a long release-mode run (about 20 minutes, measured once, not regenerated; wall time is not recorded in its reports, producer change pending).

## Reproducing

<!-- reproducing:start -->
| Evidence | Command | Cost |
|---|---|---|
| Analytic fixtures, baselines, tables and plots below | `just validation` | seconds |
| PKPD gate (v1 and v2) | `just curvature-pkpd-gate` | about 20 min (release; measured once, not regenerated, wall time is not in its reports; producer change pending) |
| Monte Carlo replicate sweep | recorded, not a recipe: `reports/mc_sweep.json` was produced by `validation/scripts/curvature_mc_sweep.py` before the kind was demoted (see its docstring for what re-running needs) | 7.3 min (437 s, summed from the report) |
<!-- reproducing:end -->

## PKPD strong-nonlinearity gate (predeclared before it was run)

Replaces the Michaelis-Menten scenario (finding 1 above) per the maintainer's direction. Model:
`fixtures/pkpd_irm.model.json`, an indirect-response model (inhibited production,
`dR/dt = KIN (1 - IMAX A/(IC50 + A)) - KOUT R`, `A' = -KEL A`, drug *amount* and response observed,
IIV on KEL), five fixed effects `KEL, KIN, KOUT, IMAX, IC50`. The existing
`derived_metrics/indirect_response` package is **not** used: it observes amount with `V` and `CL`
free, so `(CL, V, IC50)` has an exact null direction, and the expected FIM there is correctly
rejected as rank deficient.

* **Scenarios (9, fixed before running):** residual scale multiplier `s in {1, 3, 10}` (both
  endpoints) x anchor `IC50 in {10, 100, 1000}` mg. Each has its own dataset simulated at the anchor
  (6 subjects, 7 times, two endpoints, seed 7, IIV on, residual noise on). Larger `s` and larger IC50
  (relative to the dose range) mean less information about the PD parameters.
* **Metric:** `individual_expected_fim_at_eta_zero`, five fixed effects, log chart.
* **Outcome (independent of the curvature code):** asymmetry of the nuisance-profiled
  `LaplaceContinuous` NLL along `log IC50` about the anchor, from `mantra explore`:
  `A = |D(+d) - D(-d)| / (D(+d) + D(-d))`, `D(x) = profile(x) - profile(0)`, `d = 0.7`.
  A scenario whose profile points did not converge stays in the table with its counts; the profile
  gradient tolerance is loosened (declared as `design.gradient_tolerance` in the gate reports) because the 1e-5 default
  is below the ODE-solver finite-difference noise (at the default, profile points did not converge).
* **Curvature predictors:** `|scalar curvature|` and `max |sectional|` over the reported planes.
* **Baselines:** `log10` condition number, `1 / lambda_min`, the straight weakest-direction probe's
  own objective asymmetry `|c(+) - c(-)| / (|c(+)| + |c(-)|)`, and the geodesic departure from the
  straight line `|geodesic endpoint - (theta0 + v T)| / |v T|` (chart norm).
* **Gate (predeclared):** the gate is **met** if Spearman `rho(|scalar curvature|, A) >= 0.7` over
  the scenarios whose geometry status is not failed **and** it is strictly larger than the
  `|rho|` of every baseline. Otherwise it is **not met**, and the table is the result. Nine points is
  a small sample; the p-value for `rho = 0.7` is about 0.04, and the README says so.


### Design v2: MLE-anchored (declared after v1 was seen, so it is a new design, not a rescue)

v1 anchored at the data-generating truth. The generated v1 table shows what that does: the profile
minimum is not at the anchor (negative `D` values), so the predeclared asymmetry `A` mixes the
profile's *shape* with its *linear term*, and the straight-probe baseline is a constant 1 (the
objective is first-order at a non-stationary anchor). v1's verdict stands as recorded; v2 changes the
design, not the verdict:

* each scenario's anchor is the **fitted model** (`mantra fit`, default `Rtr`), used both for the
  curvature report and as the profile anchor, so `D >= 0` up to profile tolerance and `A` is defined;
* grid: residual scale `s in {1, 3, 10}` x `IC50 in {10, 30, 100, 300}` (12 scenarios; the 1000 mg
  anchors of v1 are replaced because the expected FIM is correctly rejected there);
* outcome, predictors, baselines, tolerance, and **gate** exactly as above (`rho >= 0.7` and strictly
  above every baseline's `|rho|`).

<!-- BEGIN GENERATED -->
## Analytic fixtures (generated)

Closed-form references, `cargo run --release -p mantra-manifolds --example curvature_evidence`. Sectional curvature of the coordinate plane at step `h = 1e-3`; the full table is `reports/analytic_fixtures.json`.

| Fixture | exact K | K at h=1e-3 | exact scalar | scalar at h=1e-3 | antisymmetry resid. | Bianchi resid. |
| --- | --- | --- | --- | --- | --- | --- |
| euclidean | 0 | 0 | 0 | 0 | 0 | 0 |
| flat polar chart | 0 | 1.0308e-12 | 0 | 5.91719e-07 | 0 | 0 |
| unit sphere (theta, phi) | 1 | 0.999999 | 2 | 2 | 0 | 0 |
| unit sphere (cos theta, phi) | 1 | 0.999999 | 2 | 2 | 0 | 0 |
| hyperbolic half plane | -1 | -1 | -2 | -2.00001 | 0 | 0 |

One dimension: scalar curvature of `exp(2x) dx^2` is `0` (intrinsic curvature is zero for any 1-D metric even though the Christoffel symbol is not).

Wrong implementations the fixtures must reject (unit sphere, exact K = +1, scalar = +2):

| Implementation | K | scalar |
| --- | --- | --- |
| correct | 0.999999 | 2 |
| frozen anchor metric | 0 | 0 |
| sign swapped | -0.999999 | -2 |

Geodesic endpoint error against closed form (sphere oblique great circle, `T = 0.9`; hyperbolic `y = e^t`):

| RK4 steps | sphere endpoint error | sphere norm drift | hyperbolic endpoint error |
| --- | --- | --- | --- |
| 4 | 9.35e-06 | 7.97e-05 | 7.19e-05 |
| 8 | 7.14e-07 | 5.53e-06 | 4.96e-06 |
| 16 | 4.44e-08 | 3.65e-07 | 3.01e-07 |
| 32 | 1.35e-09 | 2.94e-08 | 6.13e-09 |
| 64 | 3.14e-09 | 8.03e-09 | 2.59e-08 |

The error falls as `n^-4` (RK4) until it reaches the metric finite-difference noise floor (`metric_derivative_step = 1e-4`) at `n >= 32`; the floor is a property of differentiating the metric numerically, not of the integrator.

![analytic fixtures](assets/analytic_convergence.png)

## NLME baselines (generated)

| Report | Status | Scalar K (h) | Scalar K (h/2) | Stable | Sectional K | Cond. number | Metric evals (failed) | Geodesics (done/attempted) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| oral (one-compartment) | warning | -0.006285 | -0.006285 | True | -0.00133, -2.98e-05 | 21.3 | 98 (0) | 4/4 |
| Michaelis-Menten multi-dose | warning | -0.006987 | -0.006985 | True | -0.00028, 9.35e-09 | 1.53e+03 | 98 (0) | 4/4 |

![NLME baselines](assets/nlme_baselines.png)

## PKPD strong-nonlinearity gate, v1: data-generating anchor (predeclared) (generated)

Design: residual scale x IC50 anchor, 6 subjects, seed 7, profile offset +/-0.7 in log IC50 (declared above). `reports/pkpd_gate.json` carries every number.

| Residual x | IC50 | Geometry | Scalar K (h) | Stable | max abs sectional | lambda_min | log10 cond | Straight asym. | Geodesic dep. | Geodesics | Profile D(-d) | Profile D(+d) | **A** | Profile pts not converged |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 10 | ok | -0.00179 | True | 4.23e-05 | 31.7 | 3.51 | 1 | 0.0129 | 4/4 | 17.9 | 8.01 | 0.38 | 0/7 |
| 1 | 100 | warning | 0.00143 | True | 9.5e-06 | 14 | 3.86 | 1 | 0.0342 | 4/4 | 1.71 | 6.37 | 0.577 | 0/7 |
| 1 | 1000 | failed | 0.0238 | True | 9.87e-07 | 0.0757 | 6.22 | 1 | 0.455 | 3/4 | -0.246 | 0.183 | n/a | 0/7 |
| 3 | 10 | warning | -0.0161 | True | 0.000381 | 3.52 | 3.51 | 1 | 0.0398 | 4/4 | 4.98 | 0.273 | 0.896 | 0/7 |
| 3 | 100 | warning | 0.0129 | True | 8.55e-05 | 1.56 | 3.86 | 1 | 0.115 | 4/4 | -0.591 | 1.59 | 2.18 | 0/7 |
| 3 | 1000 | failed | 0.214 | True | 8.88e-06 | 0.00841 | 6.22 | 1 | 0.445 | 3/4 | -0.125 | 0.0761 | n/a | 0/7 |
| 10 | 10 | warning | -0.179 | True | 0.00423 | 0.317 | 3.51 | 1 | 0.134 | 4/4 | 1.35 | -0.311 | 1.6 | 0/7 |
| 10 | 100 | warning | 0.143 | True | 0.00095 | 0.14 | 3.86 | 1 | 0.247 | 4/4 | -0.341 | 0.452 | 7.11 | 0/7 |
| 10 | 1000 | failed | 2.38 | True | 9.87e-05 | 0.000757 | 6.22 | 1 | 0.651 | 2/4 | -0.0676 | 0.0384 | n/a | 0/7 |

Spearman rank correlation with the profile asymmetry `A` over the scenarios whose geometry did not fail (a failed scenario stays in the table with its status and is not dropped from the denominator above):

| Predictor | Spearman rho | n |
| --- | --- | --- |
| |scalar curvature| | 0.657 | 6 |
| max |sectional| | 0.657 | 6 |
| log10 condition number | 0.2 | 6 |
| 1 / lambda_min | 0.943 | 6 |
| straight-probe asymmetry | nan | 6 |
| geodesic departure | 0.943 | 6 |

**Predeclared gate: NOT MET.** `rho(|scalar curvature|) = 0.657` (threshold 0.7); best baseline `|rho| = 0.943`.

![PKPD strong-nonlinearity gate, v1: data-generating anchor (predeclared)](assets/pkpd_gate.png)

![profiles](assets/pkpd_gate_profiles.png)

## PKPD strong-nonlinearity gate, v2: MLE anchor (declared after v1) (generated)

Design: residual scale x IC50 anchor, 6 subjects, seed 7, profile offset +/-0.7 in log IC50 (declared above). `reports/pkpd_gate_mle.json` carries every number.

| Residual x | IC50 | Geometry | Scalar K (h) | Stable | max abs sectional | lambda_min | log10 cond | Straight asym. | Geodesic dep. | Geodesics | Profile D(-d) | Profile D(+d) | **A** | Profile pts not converged |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 10 | ok | -0.00105 | True | 3.43e-05 | 38.6 | 3.46 | 0.00263 | 0.00986 | 4/4 | 14.4 | 11.6 | 0.106 | 0/7 |
| 1 | 30 | warning | 2.34e-05 | False | 1.95e-05 | 36.1 | 3.49 | 0.00778 | 0.0134 | 4/4 | 10.9 | 9.26 | 0.0815 | 0/7 |
| 1 | 100 | warning | 0.0015 | True | 5.5e-06 | 18.5 | 3.81 | 0.0342 | 0.0271 | 4/4 | 5.32 | 4.33 | 0.102 | 0/7 |
| 1 | 300 | warning | 0.00495 | True | 4.05e-07 | 4.3 | 4.5 | 0.0499 | 0.0942 | 4/4 | 1.32 | 0.875 | 0.203 | 0/7 |
| 3 | 10 | warning | -0.00613 | True | 0.000275 | 4.65 | 3.43 | 0.00239 | 0.0295 | 4/4 | 2.75 | 2.22 | 0.107 | 0/7 |
| 3 | 30 | warning | -0.00102 | True | 0.000176 | 4.4 | 3.45 | 6.34e-05 | 0.0381 | 4/4 | 2.16 | 1.71 | 0.116 | 0/7 |
| 3 | 100 | warning | 0.0086 | False | 6.6e-05 | 2.49 | 3.73 | 0.0132 | 0.0719 | 4/4 | 0.989 | 0.728 | 0.152 | 0/7 |
| 3 | 300 | warning | 0.0324 | True | 1.16e-05 | 0.849 | 4.25 | 0.0167 | 0.163 | 4/4 | 0.31 | 0.201 | 0.213 | 0/7 |
| 10 | 10 | warning | -0.0333 | True | 0.0024 | 0.539 | 3.33 | 0.00517 | 0.0954 | 4/4 | 0.519 | 0.431 | 0.0918 | 0/7 |
| 10 | 30 | warning | -0.028 | True | 0.00206 | 0.512 | 3.35 | 0.00864 | 0.111 | 4/4 | 0.44 | 0.336 | 0.133 | 0/7 |
| 10 | 100 | warning | -0.0189 | True | 0.001 | 0.33 | 3.56 | 0.0123 | 0.188 | 4/4 | 0.262 | 0.181 | 0.184 | 0/7 |
| 10 | 300 | warning | -0.0943 | True | 0.000234 | 0.147 | 3.95 | 0.02 | 0.351 | 4/4 | 0.15 | 0.0989 | 0.205 | 0/7 |

Spearman rank correlation with the profile asymmetry `A` over the scenarios whose geometry did not fail (a failed scenario stays in the table with its status and is not dropped from the denominator above):

| Predictor | Spearman rho | n |
| --- | --- | --- |
| |scalar curvature| | 0.524 | 12 |
| max |sectional| | -0.119 | 12 |
| log10 condition number | 0.629 | 12 |
| 1 / lambda_min | 0.622 | 12 |
| straight-probe asymmetry | 0.517 | 12 |
| geodesic departure | 0.741 | 12 |

**Predeclared gate: NOT MET.** `rho(|scalar curvature|) = 0.524` (threshold 0.7); best baseline `|rho| = 0.741`.

![PKPD strong-nonlinearity gate, v2: MLE anchor (declared after v1)](assets/pkpd_gate_mle.png)

![profiles](assets/pkpd_gate_mle_profiles.png)

## Monte Carlo replicate sweep (generated; recorded evidence for the demotion)

Deterministic eta=0 expected-FIM scalar curvature on the same model and point: `-0.006987`.

| Replicates | seed | status | scalar K (h) | scalar K (h/2) | stable | seconds |
| --- | --- | --- | --- | --- | --- | --- |
| 10 | 1 | warning | 0.3013 | 0.3014 | True | 3.9 |
| 10 | 2 | warning | 0.304 | 0.3041 | True | 3.9 |
| 10 | 3 | warning | -0.05904 | -0.05902 | True | 3.8 |
| 25 | 1 | warning | -0.1532 | -0.1532 | True | 9.6 |
| 25 | 2 | warning | -0.5074 | -0.5075 | True | 9.6 |
| 25 | 3 | warning | -0.1646 | -0.1646 | True | 9.6 |
| 50 | 1 | warning | -0.3033 | -0.3034 | True | 19.0 |
| 50 | 2 | warning | -0.2869 | -0.287 | True | 19.0 |
| 50 | 3 | warning | 0.1944 | 0.1944 | True | 18.9 |
| 100 | 1 | warning | -0.1216 | -0.1216 | True | 39.1 |
| 100 | 2 | warning | 0.0256 | 0.02558 | True | 38.4 |
| 100 | 3 | warning | 0.2862 | 0.2862 | True | 38.0 |
| 200 | 1 | warning | -0.06962 | -0.07057 | True | 74.9 |
| 200 | 2 | warning | 0.08659 | 0.08681 | True | 74.2 |
| 200 | 3 | warning | 0.2446 | 0.2447 | True | 75.2 |

![MC sweep](assets/mc_sweep.png)

<!-- END GENERATED -->

## History

* 2026-10-01 (`c16db53f`): an earlier Monte Carlo oral curvature report gave a scalar curvature of +2.07, the
  same sampling effect finding 4 describes; superseded by the explicit rejection report
  `reports/oral_curvature_report.monte_carlo.json`; see the repository history at `c16db53f`.
