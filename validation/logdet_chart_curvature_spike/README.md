# Log-determinant chart curvature spike (issue #146)

## Question

MANTRA's Laplace population objective pays a cost cliff concentrated in one term:
`0.5*logdet(H_i(eta_hat(theta)))`, whose exact gradient needs a genuine 3rd-order `Q_i` tensor and
whose exact curvature needs a genuine 4th-order tensor. #137's benchmark quantified the cliff on
`wide_carrier` (joint dimension 7, linear dynamics): see
[`validation/generic_ode_solver_comparison/README.md`, `wide_carrier`](../generic_ode_solver_comparison/README.md#wide_carrier-linear-dynamics-joint-dimension-7)
for value-only against higher-order cost per solve. Issue #146 asks a research question rather than proposing an implementation: can
a parameter chart be chosen, informed by `mantra-geometry`'s curvature diagnostics, so that in the
new coordinates the tensor entries the IFT closure must compute exactly are provably smaller, and
does that make the solve itself cheaper?

## Decision and status

<!-- decision-studies:start -->
- **Study 1 (tensor magnitude): positive.** A curvature-informed diagonal affine reparametrization shrinks the raw 3rd-order tensor 2.9x and the raw 4th-order tensor 7.1-7.3x (Frobenius norm) on `wide_carrier`, at two different evaluation points, verified against an independent finite-difference oracle. This clears #146's "measurably smaller in some chart" bar.
- **Study 2 (solve cost): positive but modest and solver-dependent; no production chart-selection capability.** Seeding the chart into the augmented ODE cuts `bdf`/`esdirk34`/`tsit45` step counts by 3.0-13.9% where it changes them and leaves `rodas4`'s exactly unchanged. Per #123's precedent (a complexity-reduction idea needs a clear benchmark payoff before promotion), this does not clear the bar.
<!-- decision-studies:end -->
- **Shipped: `ExecutableModelPlan::chart_scale` seeding mechanism** (`with_chart_scale`,
  `GenericOde` higher-order seeding only), validated and a bitwise no-op when unset; kept for a
  future round to build on.
- **Open, with no issue tracking them** (#146 is closed): whether the per-solve step reduction
  compounds over a full fit's outer/inner iterations; why `rodas4`'s step count is insensitive to
  the augmented block's magnitude; a dense (non-diagonal) whitening chart; a multi-theta sweep;
  wiring the analytical component kinds and `seed_joint_second_order`.
- Side issues found along the way, all closed: #149 (the `mm_stiff` truth point's Laplace closure
  failure), #150 (the `DampedNewton` search defect behind it), #151 (a miscalibrated FD tolerance in
  this study's own correctness gate).

## Why this scope

Three facts about the codebase narrow and de-risk the study:

- **The expensive path is confined to `[fixed_log; residual_log]`, not Omega.** The closure's
  module doc (`crates/mantra-information/src/population_conditional_nll_closure.rs`) states
  `theta = [fixed_log; residual_log; omega_log_cholesky]`, but the expensive augmented-ODE-state
  3rd/4th-order `Q_i` tensor machinery (`conditional_nll_joint_higher_order_derivatives`, the path
  #137 benchmarked) is only ever read at fixed/residual theta positions. The Omega leg uses
  closed-form matrix calculus chained through `SpdPoint`'s chart Jacobian, and
  fixed/residual-x-Omega cross terms are exactly zero by construction. So the study reparametrizes
  only `[fixed_log; residual_log]` (`p + r = 7` dimensions on `wide_carrier`); Omega is untouched.
- **An affine change of variables needs zero new derivative machinery; a nonlinear one would.** A
  constant affine map `theta = theta_0 + L*theta_tilde` has zero second-and-higher derivatives, so
  pushing the raw tensor entries through it is a pure multilinear contraction of already-computed
  values. A **nonlinear** chart change would need chain-rule derivative terms the codebase does not
  compute (`Grading::hessian`'s theta-degree-2 cap on `Tensor3`/`Tensor4`,
  `crates/mantra-model/src/tensor.rs`, drops exactly the higher-theta-degree slots such a
  derivation would need). The study is therefore affine-only.
- **No `Chart` trait, no second named chart, no sweep machinery exists.** `mantra-manifolds` has
  bespoke structs per chart with no shared interface, and only one chart (log-positive) is wired
  for fixed/residual parameters, so there is no alternate named chart to compare against.
  `mantra-geometry::analyze_geometry` evaluates at one fixed point only; no multi-theta sweep
  machinery exists in the workspace. Both gaps are filled spike-locally rather than as new
  production API.

## Study 1: raw tensor magnitude under a diagonal affine chart

Purely diagnostic: the harness (`crates/mantra-fit/examples/logdet_chart_curvature_spike.rs`)
reads already-`pub` values through already-`pub` accessors and does its own linear algebra on the
result; no production crate is changed.

### Method

**Fixture:** `wide_carrier` (linear one-compartment elimination, `CL_i = CL0 *
exp(B1+..+B5+ETA_CL)`, joint dimension 7: `CL0`, `B1..B5`, `SIGMA_ADD` in `[fixed_log;
residual_log]`, one eta), duplicated from `generic_ode_solver_comparison.rs`'s
`wide_carrier_fixture` (self-contained-example convention, following that file's precedent).
Chosen over `mm_stiff` because it isolates augmented-width curvature from ODE stiffness and is
where #137 measured the worst cost cliff.

**Points:** the fixture's truth point (`CL0=0.3`, `B1..B5=0`, `SIGMA_ADD=1.0`), and a perturbed
point (every fixed_log coordinate +0.3, every residual_log coordinate +0.2) as a stand-in for a
mid-fit iterate; a genuine multi-iteration sweep needs machinery that does not exist.

**Measured quantity:** the **raw** tensor entries the augmented-ODE machinery must produce, not
the fully chain-ruled `d(logdet H_i)/d(theta)` scalars (those also mix in `d(eta_hat)/d(theta)`, a
cheap linear-algebra step on top of the already-computed tensor, not part of the expensive ODE
integration #137 benchmarked):

- theta-degree-1 block of the 3rd-order tensor, `A[k,l,c] = d3[[eta_k, eta_l, theta_c]]`
  (feeds `dH_i/d(theta_c)`'s direct term);
- theta-degree-2 block of the 4th-order tensor, `B[k,l,a,b] = d4[[eta_k, eta_l, theta_a,
  theta_b]]` (feeds the log-det Hessian's direct term).

Both stay within `Grading::hessian`'s theta-degree-2 cap, so every entry read is one the closure
already computes and retains in production.

**Chart:** `L = diag(1/sqrt(diag(H)))`, where `H` is the diagonal of the *full* Laplace closure's
Hessian (`conditional_nll` + 0.5*logdet correction) restricted to `[fixed_log; residual_log]` at
the evaluated point: a curvature-informed per-coordinate rescaling. A dense (non-diagonal)
Cholesky whitening is rejected: `wide_carrier`'s five extra fixed effects (`B1..B5`) are, by
#137's design, perfectly collinear (`d(log CL_i)/dB_j = 1` for every `j`), so the joint curvature
across `(B1..B5)` is exactly rank-1 and a dense Cholesky factorization fails without an arbitrary
regularization choice. Diagonal scaling sidesteps that (each parameter's own diagonal curvature is
strictly positive) while still testing the curvature-informed affine reparametrization hypothesis.
A model with identifiable extra fixed effects (multiple subjects/designs) would remove that
blocker; none is built.

<!-- negative-curvature:start -->
**Negative curvature (a finding, not a bug):** `SIGMA_ADD`'s diagonal curvature (index 6) is **negative** at both points (`-2.26` at truth, `-0.41` at the perturbed point): the 0.5*logdet correction locally overwhelms `conditional_nll`'s own convexity in that direction. Rather than silently taking `1/sqrt(|curvature|)` (an arbitrary sign convention; AGENTS.md invariant 5's "no silent ridge or pseudoinverse convention" is applied here even though this is a spike), that coordinate is left unscaled (`scale_c = 1.0`) and flagged in the report's `negative_curvature_coordinates`. A diagonal-only construction cannot resolve it, and #146's text anticipates exactly this kind of gap needing a real decision.
<!-- negative-curvature:end -->

**Correctness check:** at entry `(k=0, l=0, c'=0)`, the pushforward value is checked against an
independent central finite difference: perturb the model's fixed_log/residual_log coordinates
along `L`'s zeroth column and re-evaluate the eta-eta entry of
`conditional_nll_joint_gradient_hessian`'s Hessian (order-2 only) at both perturbed points,
holding `eta` fixed at the unperturbed `eta_hat`. This isolates `d(Q_i)/d(theta)` as a literal
multivariable derivative, independent of the `d(eta_hat)/d(theta)` implicit-function machinery,
which is what the raw-tensor magnitude claim needs.

### Results

Frobenius norm / max-abs, existing log-positive chart vs. the diagonal affine chart, raw packed
entries (`reports/logdet_chart_curvature_spike.json`):

<!-- study1-table:start -->
| point | tensor | baseline Frobenius | affine Frobenius | ratio | baseline max-abs | affine max-abs | ratio |
|---|---|---:|---:|---:|---:|---:|---:|
| truth | order-3 (theta-degree-1) | 2437.80 | 848.03 | 2.87x | 980.91 | 412.06 | 2.38x |
| truth | order-4 (theta-degree-2) | 20639.31 | 2916.69 | 7.08x | 3245.16 | 824.13 | 3.94x |
| perturbed | order-3 (theta-degree-1) | 1288.98 | 451.64 | 2.85x | 519.93 | 198.69 | 2.62x |
| perturbed | order-4 (theta-degree-2) | 12442.76 | 1712.11 | 7.27x | 1983.88 | 397.37 | 4.99x |
<!-- study1-table:end -->

<!-- study1-agreement:start -->
Both points agree qualitatively (order-3 shrinks 2.9x, order-4 shrinks 7.1-7.3x in Frobenius norm), although the perturbed point's `eta_hat` and curvature differ meaningfully from truth's (`eta_hat` 1.40 at the perturbed point vs. 3.14 at truth): not an artifact of one evaluation point.
<!-- study1-agreement:end -->

<!-- study1-check:start -->
**Correctness check:** central-FD value `-302.58963325`, pushforward value `-302.58963511`, absolute difference `1.85e-6` at `h=1e-4`, consistent with `O(h^2)` FD truncation error, not a transform bug.
<!-- study1-check:end -->

**Limits of Study 1 alone:** one fixture, one (diagonal-only) chart family, two evaluation points,
one subject; and a post-hoc linear-algebra summary of already-computed entries does not show that
a chart change lets the solver skip or truncate any of the augmented-ODE integration, which is
#146's hypothesized payoff (deferring the exact 4th-order path, or making a cheaper backend like
`ImplicitAdjoint` valid more often). Study 2 addresses the second point and adds `mm_stiff`.

## Study 2: does the chart make the solve cheaper?

### What is built

Dual-number seeding for the augmented ODE's fixed/residual sensitivity directions was hardcoded
diagonal (one-hot) in production code, with no way to seed a rescaled direction. Because Study 1's
chart is diagonal, the change is small and mechanical: an `ExecutableModelPlan::chart_scale:
Option<Vec<f64>>` field (`crates/mantra-model/src/lib.rs`, `None` by default, set via the
`with_chart_scale(&self, scale: &[f64]) -> Result<Self>` builder), read at exactly two seeding
sites, `mantra_engine::ode::seed_joint_higher_order_through` (fixed-effect seeding) and
`mantra_engine::seed_residual_log_positive_through` (residual seeding), each multiplying its
order-`n` coordinate derivative by `scale.powi(n)`. `chart_scale: None` is a provable bitwise
no-op (`1.0_f64.powi(n) == 1.0` exactly), confirmed empirically when it landed: `cargo test -p
mantra-model -p mantra-engine` passed unchanged, and Study 1's harness reproduced its committed
report byte for byte after the change.

**Deliberately partial wiring**, following Study 1's "affine chart needs zero new derivative
machinery" discipline: only `GenericOde`'s higher-order seeding is wired (the only kind
`wide_carrier`/`mm_stiff` exercise). The five analytical component kinds' higher-order seeding and
`seed_joint_second_order` are untouched; `with_chart_scale` rejects non-`GenericOde` kernels
explicitly rather than silently no-opping. There is no change to `ParameterDomain` or the
versioned grammar/schemas: `ExecutableModelPlan` derives only `Debug, Clone, PartialEq` (no
`Serialize`/`Deserialize`/`JsonSchema`) and has exactly one construction site, so `chart_scale` is
a compiled-plan-only field, never round-tripped through JSON.

### Correctness gate

Seeding scaled derivatives directly into the ODE is a different code path from Study 1's
post-hoc multiply (two separate ODE integrations, not one integration plus post-hoc linear
algebra), so it has its own two-layer check, which gates the benchmark (a failing check aborts
that fixture/point rather than reporting untrusted numbers):

1. **Seeded vs. Study 1's post-hoc-scaled value**, at raw entry `d3[[eta,eta,0]]`.
2. **Seeded vs. an independent central-FD oracle** (Study 1's recipe), gated on the relative
   difference `abs_diff / seeded_entry.abs().max(1.0) < 1e-3`. This follows the pattern of
   `crates/mantra-engine/src/lib.rs`'s `conditional_nll_gradient_hessian_matches_finite_difference_oracle`
   (`(a - b).abs() < 1e-3 * a.abs().max(1.0)`, since FD truncation error scales with the value's
   own magnitude). The report keeps both the absolute and the relative difference.

<!-- gate-table:start -->
All 4 `(fixture, point)` combinations pass both layers:

| fixture | point | seeded vs. post-hoc rel. diff | seeded vs. FD abs. diff | seeded vs. FD rel. diff | passed |
|---|---|---:|---:|---:|---|
| wide_carrier | truth | 2.22e-9 | 9.82e-4 | 3.25e-6 | yes |
| wide_carrier | perturbed | 5.39e-9 | 7.61e-4 | 4.60e-6 | yes |
| mm_stiff | truth | 1.08e-8 | 1.16e-2 | 3.43e-7 | yes |
| mm_stiff | perturbed | 3.48e-9 | 4.29e-4 | 2.62e-8 | yes |
<!-- gate-table:end -->

<!-- gate-notes:start -->
`mm_stiff` truth's raw entry is `-33901`, about 2 orders of magnitude larger than `wide_carrier`'s (`166-303` in absolute value), which is why its absolute FD difference is the largest. Two facts show this is not a derivative defect: seeded and post-hoc (independently implemented: direct dual-number ODE seeding vs. post-hoc linear-algebra rescaling) agree to `rel_diff=1.08e-8`, and the FD oracle's relative accuracy there (`3.43e-7`) is tighter than at every `wide_carrier` point (`3.25e-6`, `4.60e-6`).
<!-- gate-notes:end -->

### Method

Sweep `{bdf, tsit45, esdirk34, rodas4} x {native, charted} x {wide_carrier, mm_stiff} x {truth,
perturbed}`, `higher_order` only (the only seeding path wired; `second_order` would compare
identical runs). At each `(fixture, point)`, the curvature-informed diagonal chart is recomputed
(curvature is point-dependent), `eta_hat` is solved once via the Laplace closure and reused for
both the native and the charted run (`chart_scale` does not affect `eta_hat`, only higher-order
seeding), and `mantra_engine::telemetry` plus median-of-5 `Instant`-timed wall time are recorded
per run, following `generic_ode_solver_comparison.rs`'s instrumentation convention. Harness:
`crates/mantra-fit/examples/logdet_chart_seeded_solve_benchmark.rs` (a separate file, since that
harness has no dependency on `mantra-information`'s Laplace closure).

### Results

Higher-order solve cost, native vs. charted. `steps` = `telemetry::OrderTelemetry::steps`
(BDF/RK steps for that one solve, exact and deterministic: the primary evidence). Wall time =
median of 5 repeats, which varies by a few percentage points run to run from ordinary system
load: read the wall-time column as corroborating the step-count direction, not as a precise
percentage. Full data (Newton iterations, `mean_augmented_state_width`, raw curvature diagonals):
`reports/logdet_chart_seeded_solve_benchmark.json`.

<!-- study2-table:start -->
| fixture | point | method | native steps | charted steps | Δsteps | native ms | charted ms | Δwall |
|---|---|---|---:|---:|---:|---:|---:|---:|
| wide_carrier | truth | bdf | 689 | 646 | −6.2% | 221.8 | 201.9 | −8.9% |
| wide_carrier | truth | tsit45 | 264 | 232 | −12.1% | 422.0 | 385.4 | −8.7% |
| wide_carrier | truth | esdirk34 | 1753 | 1622 | −7.5% | 3422.6 | 3258.0 | −4.8% |
| wide_carrier | truth | rodas4 | 377 | 377 | 0.0% | 35371.3 | 35491.7 | +0.3% |
| wide_carrier | perturbed | bdf | 690 | 658 | −4.6% | 223.4 | 193.3 | −13.4% |
| wide_carrier | perturbed | tsit45 | 265 | 233 | −12.1% | 430.4 | 369.3 | −14.2% |
| wide_carrier | perturbed | esdirk34 | 1730 | 1490 | −13.9% | 3483.3 | 3118.5 | −10.5% |
| wide_carrier | perturbed | rodas4 | 377 | 377 | 0.0% | 33778.3 | 34167.1 | +1.2% |
| mm_stiff | truth | bdf | 1390 | 1343 | −3.4% | 35.6 | 34.5 | −3.1% |
| mm_stiff | truth | tsit45 | — | — | — | **fails on both charts** (`StepBudgetExceeded`) | — | — |
| mm_stiff | truth | esdirk34 | 2933 | 2846 | −3.0% | 413.4 | 401.3 | −2.9% |
| mm_stiff | truth | rodas4 | 375 | 375 | 0.0% | 353.3 | 354.9 | +0.4% |
| mm_stiff | perturbed | bdf | 1506 | 1345 | −10.7% | 37.3 | 34.1 | −8.4% |
| mm_stiff | perturbed | tsit45 | — | — | — | **fails on both charts** (`StepBudgetExceeded`) | — | — |
| mm_stiff | perturbed | esdirk34 | 2942 | 2577 | −12.4% | 410.2 | 366.9 | −10.6% |
| mm_stiff | perturbed | rodas4 | 379 | 379 | 0.0% | 358.1 | 354.0 | −1.1% |
<!-- study2-table:end -->

<!-- rerun-sensitivity:start -->
Every row above is the checked-in report's run (`27a0bafd`, after #150's search fix and #151's tolerance fix). `mm_stiff`'s exact step deltas depend on which valid `eta_hat` the `DampedNewton` search lands on: #150 changed that search's iteration trajectory (persistent Levenberg-Marquardt damping and a step-length trust radius, replacing per-call-fresh damping and a bare decrease-only line search), and the pre- and post-fix searches converge to scientifically equivalent `eta_hat` (matching `FisherScoring`/`TrustRegion` to search tolerance) but not to the same floating-point value. On a fixture with "genuine local timescale separation" (`generic_ode_solver_comparison.rs`'s description of `mm_stiff`), a tiny `eta_hat` difference shifts an adaptive integrator's step count noticeably: `mm_stiff` perturbed `bdf` native steps moved `1379→1506` from the first run (`8527d5c3`, before #150) to the checked-in one, while `rodas4` stayed `379→379`, ruling out a wholesale build difference, and the chart's `bdf` step change there went from −0.9% to −10.7%. `wide_carrier`'s random effect's conditional mode is far less sensitive: 14 of its 16 step counts are the same in both runs, and the 2 that moved (truth native `esdirk34` `1766→1753`, truth charted `bdf` `653→646`) moved by at most 1.1%. Read `mm_stiff`'s percentages as fixture-sensitive and `wide_carrier`'s as reproducible to about 2%.
<!-- rerun-sensitivity:end -->

### Findings

<!-- findings:start -->
1. **`bdf` (the production default) shows a real, consistent reduction**: 4.6-6.2% fewer steps on `wide_carrier` at both points, 3.4% on `mm_stiff` truth and 10.7% on `mm_stiff` perturbed, with wall time moving in the same direction. Across all methods, step-count reductions range 3.0-13.9% wherever the chart has any effect. Newton iteration counts drop by 2.4-10.8% wherever BDF/ESDIRK34's implicit solves apply. Step counts (integers, not timings) never rise under the chart at any `(fixture, point)`: a genuine mechanism, not noise.
2. **The effect is solver-dependent**: `rodas4`'s step count is *exactly* unchanged (377/377 at both `wide_carrier` points, 375/375 and 379/379 on `mm_stiff`): its step-size control appears insensitive to the augmented sensitivity block's magnitude, so a diagonal chart cannot help it. `tsit45` fails identically on `mm_stiff` regardless of chart (a pre-existing limitation, not a chart regression). The largest reduction is `esdirk34`'s on `wide_carrier` perturbed (−13.9%).
3. **The effect is far smaller than the raw-tensor finding suggests**: Study 1 finds 2.9x/7.1-7.3x raw tensor-norm shrinkage; the solve-cost payoff for `bdf` is 3.4-10.7% fewer steps, not a multiplicative win. Tensor-magnitude reduction is only loosely coupled to adaptive-step-size solver cost, plausibly because error control weighs the augmented state against absolute/relative tolerances, not raw magnitude alone.
4. **The mechanism generalizes to genuine ODE stiffness** at the same modest, solver-dependent magnitude: both `mm_stiff` points show the same qualitative pattern as `wide_carrier` (`SIGMA_ADD`'s diagonal curvature again negative and left unscaled, index 2, the sole residual coordinate).
5. **The `chart_scale` seeding mechanism is validated** by both correctness layers at all 4 combinations, independent of the benchmark's outcome.
6. **No production chart-selection capability.** `bdf` step reductions of 3.4-10.7%, with zero effect on `rodas4`, do not clear #123's bar on their own. Whether the per-solve reduction compounds over a full population fit's outer/inner iterations is the question that could change this; a single-subject, single-solve benchmark cannot show it.
<!-- findings:end -->

## Regenerating

```sh
just logdet-chart-curvature-spike           # Study 1
just logdet-chart-seeded-solve-benchmark    # Study 2
```

These run `cargo run --release -p mantra-fit --example logdet_chart_curvature_spike` and
`cargo run --release -p mantra-fit --example logdet_chart_seeded_solve_benchmark`, writing
`reports/logdet_chart_curvature_spike.json` and `reports/logdet_chart_seeded_solve_benchmark.json`.
Both are on demand and not part of `just validation`. Every table and every number in the Study 1
and Study 2 prose is rendered from those two reports (and, for the rerun comparison, from
`reports/logdet_chart_seeded_solve_benchmark_8527d5c3.json`) by
`python3 validation/scripts/render_logdet_chart_curvature_spike.py` (`--check` fails when the page
is out of date).

## History

- 2026-09-11 (`e30caa4c`): Study 1, raw tensor magnitude under a diagonal affine chart (positive);
  its report is the current one.
- 2026-09-11 (`8527d5c3`): Study 2's first run, without `mm_stiff` truth (the Laplace closure
  failed there with `NonPositiveDefiniteHessian`, filed as #149); superseded by the `27a0bafd`
  rerun; kept as `reports/logdet_chart_seeded_solve_benchmark_8527d5c3.json` for the rerun
  comparison above; see git history at `8527d5c3`.
- 2026-09-12 (`d121881e`, #150): `DampedNewton` search fix after #149's diagnosis
  ([`validation/conditional_mode_hessian/README.md`](../conditional_mode_hessian/README.md) found a
  genuine PD conditional mode at `mm_stiff` truth); its rerun exposed a correctness-gate failure at
  `mm_stiff` truth, filed as #151; superseded by the `27a0bafd` rerun; see git history at
  `d121881e`.
- 2026-09-12 (`27a0bafd`, #151): the gate's fixed absolute `1e-3` FD tolerance (the last bare
  absolute constant among the codebase's FD cross-checks) replaced by a relative one; `mm_stiff`
  truth passes and produces solve-cost numbers; this run is the current report.
