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

`generate_fixture.py` simulates one subject <!-- oracle-design:start -->
(IV bolus, dose 100) whose weight changes once, from 70 kg to 78.9 kg, at `t_break = 6.1h`
<!-- oracle-design:end -->, through **three** structural kernels expressing the
identical `CL_i(WT)` scaling: `one_compartment_linear`, `mammillary_linear` (with an
astronomically small second peripheral compartment — `mammillary_linear` rejects a model with
none — numerically indistinguishable from the pure one-compartment case), and `generic_ode`
(`dCentral/dt = -(CL_i/V_i) * Central`, solved by diffsol). All three are checked against the
same hand-derived piecewise closed form the spike used
(`y(t) = dose/V * exp(-(CL(WT)/V) * t)` before `t_break`, re-seeded with `CL(WT2)` after).

<!-- oracle:start -->
| Kernel | Max relative error vs. closed-form oracle |
|---|---:|
| `one_compartment_linear` | 3.5e-15 |
| `mammillary_linear` (negligible second peripheral) | 1.2e-09 |
| `generic_ode` (diffsol, adaptive step) | 5.7e-07 |
<!-- oracle:end -->

A fourth run repeats the exact same scenario but with the event document declaring `WT` as a
**time-invariant** covariate holding only the baseline value (70 kg) — the naive mistake of
capturing a covariate's baseline and never updating it. Panel A2 below shows that this naive
curve is *exact* before `t_break` (nothing has changed yet) and diverges afterward, reaching a
<!-- naive-error:start -->
**40.1% relative error by t=24h**
<!-- naive-error:end --> — a real, structural error, not noise, and a negative control in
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

<!-- recovery:start -->
| Quantity | truth | series-aware fit | naive baseline-only fit |
|---|---:|---:|---:|
| objective (final NLL) | — | **16.291393** | 22.138808 |
| `CL` | 4.0 | 3.881587 | 3.980685 |
| `V` | 20.0 | 19.922814 | 19.703780 |
| `THETA_ALLO` | 0.75 | **0.710787** (95% CI [0.445, 0.974]) | 0.637371 *(point only)* |
| `SIGMA_ADD` | 0.05 | 0.042112 | 0.043711 |
| `SIGMA_PROP` | 0.1 | 0.099610 | 0.100560 |
| ω(ETA_CL) | 0.09 | 0.088302 | 0.082530 |
<!-- recovery:end -->

The series-aware fit recovers `THETA_ALLO` within its own sampling uncertainty (95% CI comfortably
contains 0.75) and its objective is measurably better — <!-- recovery-nll:start -->
**26% lower NLL**
<!-- recovery-nll:end --> on the identical
data — than the naive fit, which only ever sees each subject's baseline weight. The naive fit's
`THETA_ALLO` is biased toward zero <!-- recovery-naive-allo:start -->
(0.637 vs. 0.75
<!-- recovery-naive-allo:end -->, since a stale covariate value carries less of
the true concentration-vs-weight signal than the correctly time-updated one) and its `omega(ETA_CL)`
is correspondingly deflated <!-- recovery-naive-omega:start -->
(-8.3% vs. truth)
<!-- recovery-naive-omega:end --> rather than inflated, the opposite direction from
Stage 1's dropped-term naive control — expected, since here the covariate term is *present* but
*wrong* for roughly the back half of every subject's profile, not *absent*: the model still
explains some of the weight effect (via the frozen baseline value, which is correlated with the
true weight), it just explains it worse, and what's left over doesn't systematically load onto one
random effect the way *removing* a term does. The controlled comparison — same model file, same
simulated data, only the event document's covariate-vs-series declaration differs — isolates that
effect to the data-declaration choice alone.

`THETA_ALLO` declares `domain: real` (`chart: identity_euclidean`), so its relative-standard-error
percentage is `null`/`omitted_for_non_ratio_coupled_or_undefined_quantity` by design (only
meaningful on a ratio scale); its coordinate standard deviation <!-- recovery-sd:start -->
(`0.127`)
<!-- recovery-sd:end --> is a real number computed
exactly like every other parameter's, giving the CI quoted above.

## Results

![Time-varying covariate dashboard](assets/covariates-time-varying.png)

- **A / A2**: the segmented (series-declared) trajectory matches the closed-form oracle to
  floating-point precision throughout; the naive (baseline-only) trajectory is exact before the
  breakpoint and <!-- naive-error-results:start -->
grows to a 40% error by the end of the window
<!-- naive-error-results:end -->.
- **B**: all three structural kernels that support series-backed covariates
  (`one_compartment_linear`, `mammillary_linear`, `generic_ode`) agree with the same oracle, each
  at its own kernel's expected numerical precision (exact closed form, negligible-peripheral
  coupling, diffsol adaptive-step tolerance respectively).
- **C**: `THETA_ALLO`'s series-aware 95% CI contains the generative truth; the naive fit's point
  estimate does not need to (and does not) match as closely.
- **D1/D2**: the series-aware fit's objective is materially lower, and its `omega(ETA_CL)` sits
  closer to the generative truth.

## Stage 3: declared imputation (`step_backward` / `smooth`)

`ScientificModel.covariates: [{id, imputation}]` (default `step_forward`, unchanged from above, for
any id the model doesn't list) generalizes how a series-backed covariate resolves at a query time
between — or outside — its own declared occurrences. This is declared once per covariate id on the
**model**, deliberately not on the event document's own `SeriesDeclaration`: how to interpolate a
time-varying value between its declared occurrences is a modeling assumption, not a fact about what
was measured — unlike *whether* the covariate is time-varying at all, which genuinely is a data
fact (a `CovariateDeclaration` vs. a `SeriesDeclaration`) and stays correctly on the event-document
side, unchanged from Stage 1/2 above. `step_backward` (NOCB) is `step_forward`'s (LOCF's) structural mirror: a value governs
*from the previous declared record onward* instead of *from its own record onward*, so it fills the
leading gap before any occurrence — the one case `step_forward` cannot resolve at all — at the cost
of using the *next*, not the *previous*, value across an interior gap. `smooth` interpolates between
declared points along a declared `curve` (`{"smooth": {"curve": "linear" | "log"}}`, `curve`
optional, defaulting to `linear`), flat before the first / after the last: `generic_ode` evaluates it
as a genuine continuous function of integration time inside the ODE right-hand side;
`one_compartment_linear`/`mammillary_linear` have no continuously-varying-coefficient solution form,
so they instead resample the interpolated value at every one of the subject's own event times — a
named, deliberate approximation the CLI warns about (`mantra_cli::warn_smooth_covariate_approximation`),
never applied silently. `curve` is deliberately a plain toggle, not the full flexibility of an
arbitrary user-supplied smoothing function: `linear` interpolates the raw value arithmetically;
`log` interpolates the value's *logarithm* arithmetically and exponentiates back — geometric rather
than arithmetic interpolation, a constant proportional (not additive) rate of change, the shape many
positive-only covariates (weight, viral load, an exposure trajectory) actually follow more often than
a straight line does. `log` requires every declared point strictly positive (an explicit
binding-time error naming the covariate otherwise) and is computed via a stable log-ratio (`ln_1p`
on the relative difference) and a stable reconstruction (`exp_m1` on the scaled log-ratio) rather
than the naive `v0 * exp(frac * (v1.ln() - v0.ln()))`, which loses the entire declared difference to
cancellation once two declared points are close — mirroring `~/opnca`'s own `expm1`-based
`stable_phi1`/`stable_phi2` small-difference guards (`crates/mantra-engine/src/covariates.rs`'s
`SeriesInterpolator::value_at` doc comment has the concrete collapse case and the regression test
that reproduces it).

![Declared imputation dashboard](assets/covariates-imputation.png)

<!-- stage3-oracle:start -->
**Oracle (panels A–D).** A `step_backward` scenario — `WT` declared 55→70→78.9 kg at t=2.1h/6.1h —
matches its own hand closed form to floating-point precision (max relative error `3.7e-15`, panel
A/C); a **leading-gap** case (`WT` declared only at t=2.1h, queried at t=1.0h) makes `step_forward`
fail outright (`"unresolved fixed parameter or covariate WT"`) while `step_backward` resolves it
exactly (panel D). A `smooth` scenario, run against *the exact same, unmodified*
`oracle_series.events.json` Stage 2's own oracle uses — only the model's own declared `imputation`
differs — matches the exact power-linear closed form (derived in `generate_fixture.py`'s
`value_at_smooth`, not a numerically-integrated approximation) to `2.3e-3` relative error for
`one_compartment_linear`'s event-resampled approximation and `1.3e-9` for `generic_ode`'s true
continuous evaluation — 6 orders of magnitude tighter, quantifying exactly what the closed-form
kernels' approximation costs (panel C). Panel B/B2 overlay the identical event document read by the
`step_forward`-default model instead (Stage 2's own curve): the naive step misspecifies the
continuously-varying process by up to **5.9%**, while the `smooth` approximation tracks the true
curve to within `0.23%` throughout — a real, quantified difference, not a cosmetic one, isolated
entirely to the model's own declared imputation.
<!-- stage3-oracle:end -->

**Curve toggle (panels B2/C).** The same two declared points, `smooth`'s `log` curve instead of the
`linear` default, checked against its own independent closed-form oracle (`value_at_smooth_log`,
derived from the observation that a geometrically-interpolated covariate makes `k(t) = (CL/V)*(WT(t)/70)^theta`
a pure exponential of time, not the power-of-a-linear-function form `linear`'s own oracle needs):
<!-- stage3-log:start -->
`2.3e-3` relative error for `one_compartment_linear`'s event-resampled approximation and `1.3e-8` for
`generic_ode`'s true continuous evaluation — a similarly many-orders-of-magnitude gap to `linear`'s
own (`2.3e-3` vs. `1.3e-9`)
<!-- stage3-log:end -->, confirming the approximation cost is a property of the closed-form
kernel, not the curve shape.
Panel B2 overlays the `log`-curve oracle against the `linear`-curve oracle directly: the two curves
diverge by up to <!-- stage3-log-difference:start -->
`0.11%`
<!-- stage3-log-difference:end --> between the shared endpoints (t=0, t=T_BREAK) — nonzero and structurally
where expected (both curves agree exactly *at* the endpoints, by construction), confirming `curve` is
live grammar, not dead. A negative control run against a one-off event document whose only declared
`WT` occurrence is negative confirms `log` rejects it outright at simulate time
(`"not strictly positive"` in the CLI's stderr) rather than propagating a `NaN`.

**Recovery (panels E/F).** A 60-subject population is simulated from a **genuinely continuous**
truth (`truth_smooth.model.json`, weight interpolated `smooth`ly between two per-subject
measurements) and fit three times against the identical, unmodified event document
(`population_stage3.events.json`), varying only the fitted model's own declared `imputation`:

<!-- stage3-recovery:start -->
| Imputation | objective (final NLL) | `THETA_ALLO` (truth 0.75) |
|---|---:|---:|
| `step_forward` | 37.684 | 0.776 |
| `step_backward` | 38.951 | 0.813 |
| `smooth` | **36.758** | 0.813 |
<!-- stage3-recovery:end -->

`smooth` achieves the lowest objective, as expected: it is the only declared imputation that
matches the data-generating process's own continuous shape. `step_forward` and `step_backward` are
each a *different* piecewise misspecification of the same continuous truth — neither is
"more correct" than the other in general (see `SeriesImputation`'s own doc comment). The objective
column is the primary reading here: `THETA_ALLO`'s own point estimate can land closer to truth by
chance under a worse-fitting model <!-- stage3-same-allo:start -->
(the worse-fitting `step_forward` lands closest, at `0.776`, while `step_backward` and
`smooth` give it the *same* value to three decimals, `0.813`, and differ materially in objective)
<!-- stage3-same-allo:end -->, so it is secondary, corroborating
evidence at best, not the comparison's own criterion.

**Stage 4 (issue #215): `generic_ode`'s `DampedNewton`/joint-higher-order drivers.** The three
recoveries above all use `one_compartment_linear`'s closed-form kernel, which never exercises the
`DampedNewton`/joint-higher-order gap issue #215 closed — `one_compartment_linear` resamples the
interpolated value at each event time rather than integrating it, so it never needed
`SecondOrderDual`/`HigherOrderDual` support for `Smooth` at all. A dedicated 60-subject population
is instead simulated directly from a **`generic_ode`** `smooth`-imputed truth model
(`truth_generic_ode_smooth.model.json`, same weights/breakpoints, `generic_ode`'s own raw-amount
prediction convention rather than concentration) and evaluated end to end via
`mantra evaluate-population` under `RuntimePolicy::default()` — i.e. `DampedNewton`, exactly the
driver this issue fixes, computing each subject's conditional mode *and* the Laplace
log-determinant's Hessian. Before issue #215 this failed outright at the first subject
(`Unsupported`); afterward, <!-- stage4-evaluation:start -->
all 60 of 60 subjects evaluate, 54 clear the strict `1e-5` gradient-norm
convergence tolerance outright and the remaining 6 (the report's `failed_subjects`, status `unconverged`) plateau at a gradient norm of
`1.4e-5`–`1.8e-3` (iterations 24–37, well under the 200-iteration budget)
<!-- stage4-evaluation:end --> — the same "eta/objective have already
stopped moving at floating-point precision but the formal tolerance takes longer to clear" creep
`RuntimePolicy::default()`'s own doc comment already documents as a known, benign optimizer
characteristic, not a new defect. A perturbed-start `mantra fit` *recovery* check — the gap issue
#217 closed — follows it; see "What this does and does not cover" below.

**Stage 4 recovery (issue #217).** From a perturbed `INITIAL`/`OMEGA_INITIAL` start (never the
truth values), `mantra fit` against the identical simulated observations converges under both
`--eta-optimizer damped-newton` (`mantra fit`'s default) and `--eta-optimizer fisher-scoring`,
<!-- stage4-recovery:start -->
landing on the same objective (`1320.83`) from both, and recovers `THETA_ALLO` to within `0.4%` of
its truth value (`0.7470` vs. `0.75`). `CL`/`V` individually land off their truth values (`3.37`
vs. `4.0`, `17.64` vs. `20.0`)
<!-- stage4-recovery:end -->: `generic_ode_package` predicts a raw compartment *amount*, not a
concentration, so `CL` and `V` enter only through the ratio `CL_i/V_i` and are not separately
identifiable from this single-compartment IV-bolus oracle model — a property of the cross-kernel
oracle construction, not a `mantra fit` defect (the `one_compartment_linear` recoveries above,
built for concentration-scale recovery specifically, do recover `CL`/`V` individually; see their
own numbers earlier in this section).

## What this does and does not cover

Stages 1–3 of issue #60 are complete: time-invariant covariates, series-backed (time-varying)
covariates, and declared `step_forward`/`step_backward`/`smooth` imputation, across
`one_compartment_linear`, `mammillary_linear`, and `generic_ode`. Issue #215 closed the one
remaining gap that mattered for the default fit path: `generic_ode`'s `DampedNewton`
(`mantra fit`'s *default* eta-optimizer, needing `SecondOrderDual` sensitivities) and
joint-higher-order (`HigherOrderDual`, the Laplace log-determinant's exact `theta`-sensitivity)
drivers now evaluate a `smooth`-imputed covariate continuously too, the same
`solve_ode_segment_second_order`/`solve_ode_segment_higher_order` `rhs`/`jac` closures threading
the interpolator through at `segment_start + t` exactly like the first-order driver's own Stage 3
fix — verified against an independent RK4 oracle (value *and* a central finite-difference gradient
check) across a multi-segment subject
(`generic_ode_second_order_smooth_series_covariate_matches_independent_rk4_reference` and its
higher-order sibling, `crates/mantra-engine/src/ode.rs`). Remaining, explicitly out of scope:
`generic_ode`'s directional and adjoint drivers do not support a series-backed covariate (Stage 2's
own boundary). Its occasion-aware value and second-order drivers do, since issue #245
(`crates/mantra-engine/tests/occasion_series_covariates.rs`). Categorical covariates now have their own capability and
validation evidence (issue #187 Stage 3 follow-up and remaining item; `validation/
categorical_covariates/`) rather than being out of scope — a series-backed categorical covariate's
own fit-recovery evidence specifically is the one piece not yet built there (see that directory's
"what this does and does not cover").

**Issue #217 (closed): a full population-level `mantra fit` now works.** A full population-level
`mantra fit` (optimizing fixed effects, not just evaluating each subject's own conditional mode at
fixed, declared parameter values) on a `generic_ode` `smooth` model used to hit a
`ConditionalModeSearch` divergence (`ode solver failure (MinimumStepSizeReached)`) under both
`--eta-optimizer damped-newton` (`mantra fit`'s default) and `--eta-optimizer fisher-scoring`, even
at the exact `eta` a direct, fixed-eta call into the same second-order/higher-order drivers
evaluated correctly — so it was never a stiffness/robustness edge case in the spirit of issue #150,
despite sharing that issue's exact failure signature. The real cause was two bugs in the
first-order-only `simulate_subject_with_sensitivities` driver (`solve_ode_segment`'s diffsol-native
`rhs_sens_implicit` sensitivity closures) that issue #215's `SecondOrderDual`/`HigherOrderDual` fix
never touched, since it targeted a structurally different pair of drivers (those rebuild their
whole parameter map fresh on every RHS/Jacobian call; this one mutates a cached template in place):
1. The `sens` closure's cached parameter-value template never gained a `Smooth`-imputed covariate
   id as a key at all — a covariate is never a declared model parameter, so it starts absent from
   the template, and the closure's per-call update loop only ever *mutated existing* keys. Every
   sensitivity evaluation therefore failed to resolve `Fixed{WT}`, on every call, regardless of
   `eta` — exactly why every subject failed identically rather than only ones near some genuine
   instability.
2. Once that was fixed, the ODE solve itself succeeded but returned *zero* predictions: a
   `Smooth`-imputed covariate disables this driver's run-batching optimization entirely
   (`smooth.is_empty()` gates the batching loop), routing every record — including every
   observation — through a single-record fallback branch that never called
   `push_forward_value_prediction` at all. This was invisible for a `step`/`step_backward`
   covariate, which still batches observation runs normally and only routes non-observation
   records (which need no prediction) through that branch.

Both are exercised end to end by `mantra fit`'s own default Rtr optimizer (via
`mantra-information`'s expected-information closures, which call the same driver) and by
`--eta-optimizer fisher-scoring` directly, and covered by a dedicated regression test,
`generic_ode_first_order_smooth_series_covariate_matches_independent_rk4_reference`
(`crates/mantra-engine/src/ode.rs`) — confirmed to fail under each bug individually before the fix.
The recovery evidence below is the primary check that the fix actually restores `mantra fit`'s
default path, not just that the two bugs are gone.

**A separate, pre-existing gap issue #217 surfaced but does not fix: `mantra diagnostics`.**
`mantra diagnostics` on this same fixture still fails, but on an unrelated bug —
`ExecutableModelPlan::evaluate_all_individual_parameters` never resolves *any* series-backed
covariate (step, step-backward, or smooth; `generic_ode`, `one_compartment_linear`, or
`mammillary_linear`), so `diagnostics`'s unconditional per-subject individual-parameter report
fails on every series-backed-covariate model, not something specific to `generic_ode`/`smooth` or
to `ConditionalModeSearch`. Filed separately as issue #218.

**Bugs found and fixed while building this validation:**

Stage 2 follow-up (not present in any previously-shipped test because no prior test exercised a
`pow`/`log`/`sqrt`-shaped covariate expression in `generic_ode`, or a series-backed covariate
together with `mantra fit --uncertainty-draws`/`--uncertainty-request`/
`simulate --parameter-uncertainty-report`):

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

Stage 3 (caught by this folder's own smooth-imputation tests, not a previously-shipped one, since
no prior test exercised a `generic_ode` segment whose *start time* was nonzero together with a
covariate the RHS closure recomputes per call):

3. `generic_ode`'s `solve_ode_segment`/`solve_ode_segment_value_only` RHS/Jacobian/sensitivity
   closures receive diffsol's own **segment-local** integration time (`0..dt`), not the subject's
   absolute timeline — every existing consumer only ever used it as an opaque, unread `_t`
   parameter, so this had never been observed. A `Smooth` covariate's per-call interpolation
   lookup used that local `t` directly, silently evaluating the interpolated curve at the wrong
   point (too early) for every segment after the very first one in a subject's timeline. Fixed by
   capturing each segment's own absolute start time (`state.time`) and offsetting every
   interpolator lookup by it; caught by
   `generic_ode_smooth_series_covariate_matches_independent_rk4_reference`, which specifically
   checks a *second* segment (a subject with more than one observation) against an independently
   hand-written RK4 integrator — a first-segment-only test would not have caught this, since local
   and absolute time coincide there.

Stage 4 (issue #217; see above for the full account — not caught by any previously-shipped test,
since #215's own RK4-oracle tests exercise `SecondOrderDual`/`HigherOrderDual` directly, never the
first-order `simulate_subject_with_sensitivities` driver `mantra fit`'s Rtr default and
`--eta-optimizer fisher-scoring` actually call):

4. `solve_ode_segment`'s `sens` closure never seeded a `Smooth`-imputed covariate into its cached
   parameter-value template at all (only *existing* keys were ever updated). Fixed by inserting
   every declared smooth covariate into the template on every call, at the interpolated value for
   that call's time, with a zero optimization-coordinate tangent (matching the `jac` closure's own
   treatment of the same covariate).
5. `simulate_subject_ode_forward`'s single-record fallback branch (reached for *every* record once
   a `Smooth`-imputed covariate disables run-batching) never called `push_forward_value_prediction`
   — every observation silently vanished from the returned sensitivities rather than erroring.
   Fixed by adding the missing call, matching its run-batched and `value_only` siblings.

## Reproducing

```sh
python3 validation/covariates_time_varying/generate_fixture.py .
python3 validation/scripts/plot_covariates_time_varying.py .
python3 validation/scripts/plot_covariates_imputation.py .
```

Not wired into `just validation` (on-demand only), matching `validation/covariates/`'s own
precedent for a recently-landed capability.
