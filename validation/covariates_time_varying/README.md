# Time-varying (series-backed) declared covariates, issue #60 Stage 2

A worked, end-to-end example of a declared **time-varying** per-subject covariate — the
"event series, or declared-imputation time×value mapping" half of the `AGENTS.md` per-subject-
value invariant, as distinct from `validation/covariates/README.md`'s Stage 1 (declared-once,
time-invariant) case. Every number and curve below comes from the real `mantra` CLI
(`compile` → `compile_checked` → `simulate`/`fit`), never a hand-rolled evaluator; the numerical
design itself was settled first in `validation/covariate_series_breakpoint_spike/README.md`
("a series-change record is a pure coefficient-recompute boundary — state is continuous, only the
covariate-dependent individual parameter is re-evaluated before the next segment").

## The mechanism

A `covariate` expression leaf (`{"op": "covariate", "id": "WT"}`) is unchanged from Stage 1. What
resolves it is now decided entirely by the **event document**, not the model: the same
`CL_i = CL_pop * (WT/70)^theta_allo * exp(eta_CL)` model file is used for both the correct and
the naive comparison below — only whether the event document declares `WT` as a
`CovariateDeclaration` (one frozen value) or a numeric `SeriesDeclaration` with `series_event`
records (one or more declared changes) decides whether MANTRA treats it as constant or
time-varying. `mantra_engine::covariates::classify_plan_covariates` makes that determination once
per population, and `compile_checked`/`bind_series_backed_covariates` binds the result onto the
plan; a series-backed read is only legal from a structural kernel parameter
(`one_compartment_linear`, `mammillary_linear`, `generic_ode`), enforced by
`ExecutableModelPlan::series_scoped_parameters_for`.

## A. Oracle check — production CLI vs. hand closed form

`generate_fixture.py` simulates one subject (IV bolus, dose 100) whose weight changes once, from
70 kg to 78.9 kg, at `t_break = 6.1h`, through **three** structural kernels expressing the
identical `CL_i(WT)` scaling: `one_compartment_linear`, `mammillary_linear` (with an
astronomically small second peripheral compartment — `mammillary_linear` rejects a model with
none — numerically indistinguishable from the pure one-compartment case), and `generic_ode`
(`dCentral/dt = -(CL_i/V_i) * Central`, solved by diffsol). All three are checked against the
same hand-derived piecewise closed form the spike used
(`y(t) = dose/V * exp(-(CL(WT)/V) * t)` before `t_break`, re-seeded with `CL(WT2)` after).

| Kernel | Max relative error vs. closed-form oracle |
|---|---:|
| `one_compartment_linear` | 3.5e-15 |
| `mammillary_linear` (negligible second peripheral) | 1.2e-09 |
| `generic_ode` (diffsol, adaptive step) | 5.7e-07 |

A fourth run repeats the exact same scenario but with the event document declaring `WT` as a
**time-invariant** covariate holding only the baseline value (70 kg) — the naive mistake of
capturing a covariate's baseline and never updating it. Panel A2 below shows that this naive
curve is *exact* before `t_break` (nothing has changed yet) and diverges afterward, reaching a
**39.6% relative error by t=24h** — a real, structural error, not noise, and a negative control in
the same spirit as the spike's own "monolithic-wrong" check, now exercised through the production
compile → bind → simulate path instead of a hand-rolled example binary.

## B/C/D. Recovery — series-aware fit vs. a naive baseline-only fit

A 60-subject population is simulated from `truth.model.json` (`CL = 4.0`, `V = 20.0`,
`THETA_ALLO = 0.75`, `omega(ETA_CL) = 0.09`, `SIGMA_ADD = 0.05`, `SIGMA_PROP = 0.1`): each
subject's weight is drawn once at baseline (lognormal around 70 kg) and again after a systematic
~12% shift (lognormal, not noise-only) at `t_break = 6.1h` — a real, not cosmetic, change. The
*same* fit model (`initial_covariate.model.json`, same shape as truth, perturbed start) is fit
twice against the *same* simulated observations, `mantra fit ... --optimizer rtr` (default
`DampedNewton` eta-optimizer), both converged:

| Quantity | truth | series-aware fit | naive baseline-only fit |
|---|---:|---:|---:|
| objective (final NLL) | — | **16.291393** | 22.138808 |
| `CL` | 4.0 | 3.881587 | 3.980685 |
| `V` | 20.0 | 19.922814 | 19.703780 |
| `THETA_ALLO` | 0.75 | **0.710787** (95% CI [0.445, 0.974]) | 0.637371 *(point only)* |
| `SIGMA_ADD` | 0.05 | 0.042112 | 0.043711 |
| `SIGMA_PROP` | 0.1 | 0.099610 | 0.100560 |
| ω(ETA_CL) | 0.09 | 0.088302 | 0.082530 |

The series-aware fit recovers `THETA_ALLO` within its own sampling uncertainty (95% CI comfortably
contains 0.75) and its objective is measurably better — **26% lower NLL** on the identical
data — than the naive fit, which only ever sees each subject's baseline weight. The naive fit's
`THETA_ALLO` is biased toward zero (0.637 vs. 0.75, since a stale covariate value carries less of
the true concentration-vs-weight signal than the correctly time-updated one) and its `omega(ETA_CL)`
is correspondingly deflated (-8.3% vs. truth) rather than inflated, the opposite direction from
Stage 1's dropped-term naive control — expected, since here the covariate term is *present* but
*wrong* for roughly the back half of every subject's profile, not *absent*: the model still
explains some of the weight effect (via the frozen baseline value, which is correlated with the
true weight), it just explains it worse, and what's left over doesn't systematically load onto one
random effect the way *removing* a term does. The controlled comparison — same model file, same
simulated data, only the event document's covariate-vs-series declaration differs — isolates that
effect to the data-declaration choice alone.

`THETA_ALLO` declares `domain: real` (`chart: identity_euclidean`), so its relative-standard-error
percentage is `null`/`omitted_for_non_ratio_coupled_or_undefined_quantity` by design (only
meaningful on a ratio scale); its coordinate standard deviation (`0.127`) is a real number computed
exactly like every other parameter's, giving the CI quoted above.

## Results

![Time-varying covariate dashboard](assets/covariates-time-varying.png)

- **A / A2**: the segmented (series-declared) trajectory matches the closed-form oracle to
  floating-point precision throughout; the naive (baseline-only) trajectory is exact before the
  breakpoint and grows to a 40% error by the end of the window.
- **B**: all three structural kernels that support series-backed covariates
  (`one_compartment_linear`, `mammillary_linear`, `generic_ode`) agree with the same oracle, each
  at its own kernel's expected numerical precision (exact closed form, negligible-peripheral
  coupling, diffsol adaptive-step tolerance respectively).
- **C**: `THETA_ALLO`'s series-aware 95% CI contains the generative truth; the naive fit's point
  estimate does not need to (and does not) match as closely.
- **D1/D2**: the series-aware fit's objective is materially lower, and its `omega(ETA_CL)` sits
  closer to the generative truth.

## What this does and does not cover

This is Stage 2 of issue #60. `generic_ode`'s occasion-aware/directional/adjoint drivers and
categorical covariates (needs #187) remain out of scope, matching Stage 1. Stage 3 (declared
`step_backward`/`smooth` imputation on `SeriesDeclaration`, vs. today's implicit step-forward/LOCF)
is still open.

**Bugs found and fixed while building this validation** (issue #60, Stage 2 follow-up, not present
in any previously-shipped test because no prior test exercised a `pow`/`log`/`sqrt`-shaped
covariate expression in `generic_ode`, or a series-backed covariate together with
`mantra fit --uncertainty-draws`/`--uncertainty-request`/`simulate --parameter-uncertainty-report`):

1. `generic_ode`'s compile-time tape-vs-tree-walk cross-check seeded every covariate id at `0.0`
   for its own structural self-check — safe for an additive/multiplicative covariate expression,
   but an outright domain error for the standard allometric `(WT/70)^theta` form (`pow` of a
   nonpositive base). Fixed by skipping that self-check entirely for a covariate-reading
   component, the same treatment `validate_expression_references` already gives the analogous
   individual-parameters self-check, for the same reason ("no synthetic covariate value is safe
   to seed here").
2. `mantra_fit::estimate_parameter_uncertainty`, `estimate_occasion_parameter_uncertainty`, and
   `simulate_population_with_uncertainty_report` each recompile a plan from a `ModelPackage`
   directly (to evaluate at the fitted point / a perturbed draw) without reclassifying/rebinding
   series-backed covariates against the population — so a model that fits fine broke the moment
   any of those three uncertainty/simulation paths touched it. Fixed by a new shared chokepoint,
   `mantra_engine::covariates::bind_series_backed_covariates`, used by all three call sites and by
   `mantra_cli`'s own `compile_checked` (which previously hand-rolled the same sequence).

## Reproducing

```sh
python3 validation/covariates_time_varying/generate_fixture.py .
python3 validation/scripts/plot_covariates_time_varying.py .
```

Not wired into `just validation` (on-demand only), matching `validation/covariates/`'s own
precedent for a recently-landed capability.
