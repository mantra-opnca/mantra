# Log-determinant chart curvature spike (issue #146)

## Context

Issue #146 observes that MANTRA's Laplace population objective pays a cost cliff concentrated in
one term: `0.5*logdet(H_i(eta_hat(theta)))`, whose exact gradient needs a genuine 3rd-order `Q_i`
tensor and whose exact curvature needs a genuine 4th-order tensor. #137's benchmark quantified the
cliff on `wide_carrier` (joint dimension 7, linear dynamics): value-only 0.081ms/solve vs.
higher-order 79.143ms/solve. #146 asks a research question rather than proposing an
implementation: can a parameter chart be chosen — informed by `mantra-geometry`'s existing
curvature diagnostics — so that, in the new coordinates, the tensor entries the IFT closure must
compute exactly are provably smaller?

This is round 1 of that research question, scoped to the issue's own "Suggested next step" text:
pick a `#137` fixture, measure the current tensor magnitude, and test whether a locally-fit affine
change of variables shrinks it. **Purely diagnostic — no production code changes.** Nothing in
`mantra-model`, `mantra-engine`, `mantra-information`, or `mantra-manifolds` was touched; this
spike only reads already-`pub` values through already-`pub` accessors
(`crates/mantra-fit/examples/logdet_chart_curvature_spike.rs`) and does its own linear algebra on
the result.

## Why this scope

Codebase research done alongside this spike (not itself part of #146) found three things that
narrowed and de-risked round 1's scope:

- **The expensive path is confined to `[fixed_log; residual_log]`, not Omega.** The closure's
  module doc (`crates/mantra-information/src/population_conditional_nll_closure.rs`) states
  `theta = [fixed_log; residual_log; omega_log_cholesky]`, but the genuinely expensive
  augmented-ODE-state 3rd/4th-order `Q_i` tensor machinery
  (`conditional_nll_joint_higher_order_derivatives`, the path #137 benchmarked) is only ever read
  at fixed/residual theta positions. The Omega leg uses closed-form matrix calculus chained
  through `SpdPoint`'s chart Jacobian, and fixed/residual-x-Omega cross terms are exactly zero by
  construction. So this spike reparametrizes only `[fixed_log; residual_log]` (`p + r = 7`
  dimensions on `wide_carrier`); Omega is untouched.
- **An affine change of variables needs zero new derivative machinery; a nonlinear one would.** A
  constant affine map `theta = theta_0 + L*theta_tilde` has zero second-and-higher derivatives, so
  pushing the raw tensor entries through it is a pure multilinear contraction of already-computed
  values. A **nonlinear** chart change would need new chain-rule derivative terms this codebase
  doesn't compute today (`Grading::hessian`'s theta-degree-2 cap on `Tensor3`/`Tensor4`,
  `crates/mantra-model/src/tensor.rs`, drops exactly the higher-theta-degree slots such a
  derivation would need). That's why round 1 is affine-only.
- **No `Chart` trait, no second named chart, no sweep machinery exists.** `mantra-manifolds` has
  bespoke structs per chart with no shared interface, and only one chart (log-positive) is wired
  for fixed/residual parameters, so "compare against an alternate named chart" has nothing to
  compare against yet. `mantra-geometry::analyze_geometry` evaluates at one fixed point only — no
  multi-theta sweep machinery exists anywhere in the workspace. Both gaps are filled here
  spike-locally rather than as new production API.

## Method

**Fixture:** `wide_carrier` (linear one-compartment elimination, `CL_i = CL0 *
exp(B1+..+B5+ETA_CL)`, joint dimension 7 — `CL0`, `B1..B5`, `SIGMA_ADD` in `[fixed_log;
residual_log]`, one eta), duplicated from `generic_ode_solver_comparison.rs`'s
`wide_carrier_fixture` (self-contained-example convention, matching that file's own precedent).
Chosen for round 1 (over `mm_stiff`) because it isolates augmented-width curvature from ODE
stiffness and is where #137 measured the worst cost cliff.

**Points:** the fixture's own truth point (`CL0=0.3`, `B1..B5=0`, `SIGMA_ADD=1.0`), and a
perturbed point (every fixed_log coordinate +0.3, every residual_log coordinate +0.2) as a
stand-in for a mid-fit iterate — a genuine multi-iteration sweep needs machinery this spike didn't
build (see Follow-ups).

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
the evaluated point — a curvature-informed per-coordinate rescaling. A full dense (non-diagonal)
Cholesky whitening was considered and rejected: `wide_carrier`'s five extra fixed effects
(`B1..B5`) are, by #137's own design, perfectly collinear (`d(log CL_i)/dB_j = 1` for every `j`),
so the joint curvature across `(B1..B5)` is exactly rank-1 and a dense Cholesky factorization of
it fails without an arbitrary regularization choice. Diagonal scaling sidesteps that (each
parameter's own diagonal curvature is still strictly positive) while still testing the
curvature-informed-affine-reparametrization hypothesis.

A genuine, disclosed finding, not a bug: `SIGMA_ADD`'s diagonal curvature (index 6) is **negative**
at both evaluated points (`-2.26` at truth, `-0.41` at the perturbed point) — the 0.5*logdet
correction locally overwhelms `conditional_nll`'s own convexity in that direction. Rather than
silently taking `1/sqrt(|curvature|)` (an arbitrary sign convention — AGENTS.md invariant 5's "no
silent ridge or pseudoinverse convention," applied here even though this is a spike, not a
production information report), that coordinate is left unscaled (`scale_c = 1.0`) and flagged in
the report's `negative_curvature_coordinates`.

**Correctness check:** at entry `(k=0, l=0, c'=0)`, the pushforward value is checked against an
independent central finite difference — perturb the model's own fixed_log/residual_log
coordinates along `L`'s zeroth column and re-evaluate the eta-eta entry of
`conditional_nll_joint_gradient_hessian`'s Hessian (order-2 only) at both perturbed points,
holding `eta` fixed at the unperturbed `eta_hat`. This isolates `d(Q_i)/d(theta)` as a literal
multivariable derivative, independent of the `d(eta_hat)/d(theta)` implicit-function machinery —
exactly what the raw-tensor magnitude claim needs to be true of.

## Results

Frobenius norm / max-abs, existing log-positive chart vs. the diagonal affine chart, raw packed
entries (`crates/mantra-fit/examples/logdet_chart_curvature_spike.rs`,
`validation/logdet_chart_curvature_spike/reports/logdet_chart_curvature_spike.json`):

| point | tensor | baseline Frobenius | affine Frobenius | ratio | baseline max-abs | affine max-abs | ratio |
|---|---|---:|---:|---:|---:|---:|---:|
| truth | order-3 (theta-degree-1) | 2437.80 | 848.03 | 2.88x | 980.91 | 412.06 | 2.38x |
| truth | order-4 (theta-degree-2) | 20639.31 | 2916.69 | 7.08x | 3245.16 | 824.13 | 3.94x |
| perturbed | order-3 (theta-degree-1) | 1288.98 | 451.64 | 2.85x | 519.93 | 198.69 | 2.62x |
| perturbed | order-4 (theta-degree-2) | 12442.76 | 1712.11 | 7.27x | 1983.88 | 397.37 | 4.99x |

Both points agree qualitatively (order-3 shrinks ~2.9x, order-4 shrinks ~7-7.3x), despite the
perturbed point's `eta_hat` and curvature differing meaningfully from truth's (`eta_hat` 3.14 vs.
1.40) — not an artifact of one specific evaluation point.

**Correctness check:** central-FD value `-302.58963325`, pushforward value `-302.58963511`,
absolute difference `1.85e-6` at `h=1e-4` — consistent with `O(h^2)` FD truncation error, not a
transform bug.

Reproduce: `just logdet-chart-curvature-spike` (or `cargo run --release -p mantra-fit --example
logdet_chart_curvature_spike`).

## Decision

**Positive result — proceed to a follow-up round, not yet a production recommendation.** A
curvature-informed diagonal affine reparametrization measurably shrinks the raw 3rd-order tensor
magnitude ~2.9x and the raw 4th-order tensor magnitude ~7-7.3x on `wide_carrier`, at two
meaningfully different evaluation points, verified against an independent finite-difference
oracle to FD-truncation-level agreement. This clears the "measurably smaller in some chart" bar
#146 sets, on the fixture where #137 measured the worst cost cliff.

This is **not** a production recommendation yet:

- One fixture, one (diagonal-only) chart family, two evaluation points, one subject. #137's own
  `mm_stiff` fixture (genuine ODE stiffness, not just augmented width) is untested.
- The magnitude reduction hasn't been connected back to an actual wall-clock or ODE-solve-cost
  win — #146's hypothesized payoff (deferring the exact 4th-order path, or making a cheaper
  backend like `ImplicitAdjoint` valid more often) requires the chart to shrink entries *before*
  the expensive augmented-ODE integration runs, not just in a post-hoc linear-algebra summary of
  already-computed entries. This spike doesn't yet show that a chart change lets the solver skip
  or truncate any of that integration.
- The `SIGMA_ADD` negative-curvature coordinate was left unscaled rather than resolved — a
  diagonal-only construction can't handle it, and #146's own text anticipates exactly this kind of
  gap needing a real decision, not a spike-local workaround.

## Follow-ups (not resolved by this spike)

- **Resolved in round 2** (see below): connecting the tensor-magnitude reduction to actual
  ODE-solve cost, and characterizing `mm_stiff` under the same diagonal-affine chart.
- Not attempted: a dense (non-diagonal) whitening chart — blocked by `wide_carrier`'s deliberate
  `B1..B5` collinearity without an arbitrary regularization choice (see Method); a model with
  identifiable extra fixed effects (multiple subjects/designs) would remove that blocker but
  wasn't built this round.
- Not attempted: any multi-theta sweep beyond the two hardcoded points here — no sweep/multi-point
  machinery exists anywhere in the workspace (`mantra-geometry::analyze_geometry` included); worth
  building only if a follow-up round needs more than two points.

## Round 2: connecting tensor reduction to actual solve cost

Round 1 only showed the round-1 chart shrinks *already-computed* tensor entries post-hoc — it
never re-ran the augmented-ODE integration under the transformed chart, so it didn't show the
chart makes the *solve itself* cheaper. Round 2 answers that directly, and also runs #137's
`mm_stiff` fixture through the same method for the first time.

### What was built

Dual-number seeding for the augmented ODE's fixed/residual sensitivity directions was hardcoded
diagonal (one-hot) everywhere in production code — there was no way to seed a rescaled direction.
Because round 1's chart is diagonal (not dense), the fix is small and mechanical: a new
`ExecutableModelPlan::chart_scale: Option<Vec<f64>>` field (`crates/mantra-model/src/lib.rs`,
`None` by default, set via the new `with_chart_scale(&self, scale: &[f64]) -> Result<Self>`
builder), read at exactly two seeding sites —
`mantra_engine::ode::seed_joint_higher_order_through` (fixed-effect seeding) and
`mantra_engine::seed_residual_log_positive_through` (residual seeding) — each multiplying its
order-`n` coordinate derivative by `scale.powi(n)`. `chart_scale: None` is a provable bitwise
no-op (`1.0_f64.powi(n) == 1.0` exactly), confirmed empirically: `cargo test -p mantra-model -p
mantra-engine` passes unchanged (132 + 92 tests), and round 1's own spike reproduces its committed
report byte-for-byte after this change.

**Deliberately partial wiring, matching round 1's own "affine chart needs zero new derivative
machinery" discipline**: only `GenericOde`'s higher-order seeding is wired (the only kind
`wide_carrier`/`mm_stiff` exercise). The five analytical component kinds' own higher-order seeding
and `seed_joint_second_order` are untouched — `with_chart_scale` rejects non-`GenericOde` kernels
explicitly rather than silently no-opping. No change to `ParameterDomain` or the versioned
`v1alpha3` grammar/schemas: `ExecutableModelPlan` derives only `Debug, Clone, PartialEq` (no
`Serialize`/`Deserialize`/`JsonSchema`) and has exactly one construction site, so `chart_scale` is
a compiled-plan-only field, never round-tripped through JSON.

### Correctness check (round 2's own, distinct from round 1's)

Round 1's FD check validated only the *post-hoc-multiply* method. Seeding scaled derivatives
directly into the ODE is a materially different code path (two separate ODE integrations, not one
integration plus post-hoc linear algebra) and needed its own validation before any solve-cost
comparison could be trusted. Two layers, gating the benchmark (a failing check aborts that
fixture/point rather than reporting untrusted numbers):

1. **Seeded vs. round-1 post-hoc-scaled**, at raw entry `d3[[eta,eta,0]]`.
2. **Seeded vs. an independent central-FD oracle** (round 1's exact recipe, compared here against
   the seeded value).

All three successful `(fixture, point)` combinations passed both layers, at agreement far inside
tolerance:

| fixture | point | seeded vs. post-hoc rel. diff | seeded vs. FD abs. diff |
|---|---|---:|---:|
| wide_carrier | truth | 6.7e-10 | 2.1e-6 |
| wide_carrier | perturbed | 5.4e-9 | 7.6e-4 |
| mm_stiff | perturbed | 8.8e-9 | 5.1e-4 |

(`mm_stiff` truth failed before reaching the correctness check — see Results below.)

### Method

Sweep `{bdf, tsit45, esdirk34, rodas4} x {native, charted} x {wide_carrier, mm_stiff} x {truth,
perturbed}`, `higher_order` only (the only seeding path round 2 wires — `second_order` would
silently compare identical runs). At each `(fixture, point)`, the curvature-informed diagonal
chart is recomputed fresh (curvature is point-dependent, same as round 1), `eta_hat` is solved
once via the Laplace closure and reused for both the native and charted run (chart_scale doesn't
affect eta_hat, only higher-order seeding), and `mantra_engine::telemetry` + median-of-5
`Instant`-timed wall time are recorded per run — exactly `generic_ode_solver_comparison.rs`'s own
instrumentation convention. New file (not an in-place extension of that harness, which has no
dependency on `mantra-information`'s Laplace closure and whose own decision gate is already
closed): `crates/mantra-fit/examples/logdet_chart_seeded_solve_benchmark.rs`.

### Results

Higher-order solve cost, native vs. charted, `steps` = `telemetry::OrderTelemetry::steps` (BDF/RK
steps for that one solve — exact and deterministic, the primary evidence), wall time = median of 5
repeats (noisier — see two consecutive runs of this harness below, `steps` identical between runs,
wall time varying by a few percent run-to-run from ordinary system load):

| fixture | point | method | native steps | charted steps | Δsteps | native ms | charted ms | Δwall |
|---|---|---|---:|---:|---:|---:|---:|---:|
| wide_carrier | truth | bdf | 689 | 653 | −5.2% | 229.8 | 200.2 | −12.9% |
| wide_carrier | truth | tsit45 | 264 | 232 | −12.1% | 447.8 | 382.6 | −14.6% |
| wide_carrier | truth | esdirk34 | 1766 | 1622 | −8.2% | 3627.9 | 3262.1 | −10.1% |
| wide_carrier | truth | rodas4 | 377 | 377 | 0.0% | 35955.3 | 35122.3 | −2.3% |
| wide_carrier | perturbed | bdf | 690 | 658 | −4.6% | 223.0 | 204.0 | −8.5% |
| wide_carrier | perturbed | tsit45 | 265 | 233 | −12.1% | 439.3 | 391.5 | −10.9% |
| wide_carrier | perturbed | esdirk34 | 1730 | 1490 | −13.9% | 3606.7 | 3279.2 | −9.1% |
| wide_carrier | perturbed | rodas4 | 377 | 377 | 0.0% | 35733.6 | 35583.7 | −0.4% |
| mm_stiff | truth | (all) | — | — | — | — | — | **failed, see below** |
| mm_stiff | perturbed | bdf | 1379 | 1367 | −0.9% | 37.1 | 36.5 | −1.7% |
| mm_stiff | perturbed | tsit45 | — | — | — | **fails on both charts** (step-budget exceeded) | | |
| mm_stiff | perturbed | esdirk34 | 2784 | 2581 | −7.3% | 409.3 | 381.4 | −6.8% |
| mm_stiff | perturbed | rodas4 | 379 | 379 | 0.0% | 373.3 | 369.3 | −1.1% |

`Δsteps` is reproducible bit-for-bit across repeated runs of this harness; `Δwall` varies by a few
percentage points run-to-run (compare: an earlier run of the identical build measured wide_carrier
truth bdf at −11.2%, this run at −12.9%) — read the wall-time column as corroborating the
step-count direction, not as a precise percentage. Full data (Newton iterations,
`mean_augmented_state_width`, raw curvature diagonals):
`validation/logdet_chart_curvature_spike/reports/logdet_chart_seeded_solve_benchmark.json`.

**`mm_stiff` truth point**: the Laplace closure itself fails before the chart is ever computed —
`carrier.hessian` (the conditional-NLL eta-eta Hessian at the converged `eta_hat`) is not
numerically positive definite, so `eta_hat` isn't a genuine local minimum for this
subject/model/point. Confirmed unrelated to anything round 2 added — traced to
`crates/mantra-engine/src/lib.rs:2865-2880`, a pre-existing `cholesky` call in the *un-charted*
closure path. Filed as
[#149](https://github.com/jprybylski/mantra/issues/149) rather than folded into this round, since
it's a genuinely separate, tangential production limitation (the closure surfacing a real
numerical failure loudly, exactly as AGENTS.md requires, not a bug in the chart mechanism), not a
continuation of #146's own chart-cost question. Round 2's benchmark harness records the failure
and continues with the other five `(fixture, point)` combinations rather than losing them.

### Round 2 rerun (after issue #150's `DampedNewton` fix)

#149's diagnosis (`validation/conditional_mode_hessian/README.md`) found `mm_stiff`'s truth point
does have a genuine, well-behaved, PD-Hessian conditional mode (`eta~=3.007425`) — the Laplace
closure's `NonPositiveDefiniteHessian` failure above was `RuntimePolicy::default()`'s
`EtaOptimizerMode::DampedNewton` failing to *find* it, not evidence the mode doesn't exist. That
search-robustness gap is issue #150, now fixed. Re-running this round's harness
(`just logdet-chart-seeded-solve-benchmark`) afterward:

| fixture | point | method | native steps | charted steps | Δsteps | native ms | charted ms | Δwall |
|---|---|---|---:|---:|---:|---:|---:|---:|
| wide_carrier | truth | bdf | 689 | 646 | −6.2% | 240.4 | 229.8 | −4.4% |
| wide_carrier | truth | tsit45 | 264 | 232 | −12.1% | 471.7 | 437.7 | −7.2% |
| wide_carrier | truth | esdirk34 | 1753 | 1622 | −7.5% | 3863.2 | 3651.4 | −5.5% |
| wide_carrier | truth | rodas4 | 377 | 377 | 0.0% | 39470.4 | 37832.1 | −4.2% |
| wide_carrier | perturbed | bdf | 690 | 658 | −4.6% | 237.0 | 217.6 | −8.2% |
| wide_carrier | perturbed | tsit45 | 265 | 233 | −12.1% | 465.7 | 412.5 | −11.4% |
| wide_carrier | perturbed | esdirk34 | 1730 | 1490 | −13.9% | 3746.6 | 3515.4 | −6.2% |
| wide_carrier | perturbed | rodas4 | 377 | 377 | 0.0% | 38122.7 | 37559.5 | −1.5% |
| mm_stiff | truth | (all) | — | — | — | — | — | **still no usable numbers — different reason, see below** |
| mm_stiff | perturbed | bdf | 1506 | 1345 | −10.7% | 41.3 | 39.2 | −5.2% |
| mm_stiff | perturbed | tsit45 | — | — | — | **fails on both charts** (step-budget exceeded) | | |
| mm_stiff | perturbed | esdirk34 | 2942 | 2577 | −12.4% | 462.3 | 415.9 | −10.0% |
| mm_stiff | perturbed | rodas4 | 379 | 379 | 0.0% | 403.8 | 395.9 | −2.0% |

(`validation/logdet_chart_curvature_spike/reports/logdet_chart_seeded_solve_benchmark.json`,
regenerated by this rerun — overwrites the file the original table above was read from.)

**`wide_carrier`'s numbers are essentially unchanged** (qualitatively identical direction/pattern
on every method; the 1-2 percentage-point drift, e.g. `bdf` truth `−5.2%→−6.2%`, is the same kind
of ordinary run-to-run wall-time/step noise the original table already documents — `wide_carrier`
is not `generic_ode`-eta-sensitive the way `mm_stiff` is, since its own random effect's conditional
mode sits near zero regardless of which valid `eta_hat` the search lands on).

**`mm_stiff` perturbed's numbers moved more than run-to-run noise alone explains** (`bdf` native
steps `1379→1506`, a genuine ~9% shift, not a rerun artifact — `rodas4`'s step count, `379→379`,
stayed exactly identical in both runs, ruling out a wholesale build/environment difference).
`eta_hat` for this point comes from the *same* `DampedNewton` search whose exact iteration
trajectory issue #150 deliberately changed (persistent Levenberg-Marquardt damping and a
step-length trust radius, replacing per-call-fresh damping and a bare decrease-only line search) —
both the pre-fix and post-fix searches converge to a scientifically equivalent `eta_hat` (matching
`FisherScoring`/`TrustRegion` to search tolerance), but not to the same floating-point value, and
`mm_stiff`'s own fixture description (`generic_ode_solver_comparison.rs`) frames it as having
"genuine local timescale separation" — exactly the kind of surface where a tiny `eta_hat`
difference can shift an adaptive ODE integrator's step count noticeably. The *qualitative* story
from round 2's original run is unchanged and reconfirmed here: `bdf`/`esdirk34` show real,
same-direction step reductions from the chart; `rodas4`'s step count is exactly insensitive to it
in both runs; `tsit45` fails identically (step-budget-exceeded) regardless of chart in both runs.
Only the exact percentages for `mm_stiff` specifically should be read as fixture-sensitive rather
than precisely reproducible, unlike `wide_carrier`'s.

**`mm_stiff` truth point — new result, still not usable, for a different reason.** The Laplace
closure itself now succeeds (confirming #150's fix), but round 2's own two-layer correctness check
on the `with_chart_scale` seeded-derivative mechanism now fails there for the first time — this
point was never reachable far enough to exercise that check before:

```
seeded=-3.390135632151346e4 post_hoc=-3.3901356686576546e4 rel_diff=1.077e-8
fd=-3.390136795004764e4 abs_diff_vs_fd=1.163e-2 (threshold: < 1e-3)  passed=false
```

`seeded` and `post_hoc` (two independent production code paths) agree with each other to
`rel_diff~1.1e-8` — essentially exactly — so this is specifically a disagreement between that
(mutually-consistent) production value and the independent central-FD oracle, on a raw entry
(`~33901`) roughly two orders of magnitude larger than the three passing combinations' (`~100-500`).
The harness's own gate correctly refuses to report untrustworthy benchmark numbers (AGENTS.md: no
silently reporting unvalidated results) rather than printing a wrong solve-cost comparison — this
is the system working as designed. Whether this reflects a genuine defect in the seeded/post-hoc
mechanism at extreme conditional-mode points, or the harness's fixed absolute `1e-3` tolerance
being miscalibrated for an entry two orders of magnitude larger than what it was tuned against, is
an open question distinct from #150's search-convergence fix (which is what newly exposed it) —
filed separately as
[#151](https://github.com/jprybylski/mantra/issues/151) rather than resolved here.

### Decision

**Positive but modest result, solver-dependent — not yet a production recommendation.**

1. **`bdf` (the production default) shows a real, consistent reduction**: 4.6-5.2% fewer steps and
   8.5-12.9% less wall time on `wide_carrier` at both points; a smaller but same-direction 0.9%
   steps / 1.7% wall time on `mm_stiff`'s one usable point. Across all four methods, step-count
   reductions range 0.9-13.9% wherever the chart has any effect at all. Newton iteration counts
   drop by similar margins wherever BDF/ESDIRK34's implicit solves apply. This is a genuine
   mechanism, not noise — step counts (an integer, not a timing measurement) move consistently in
   the same direction across every `(fixture, point)` tested.
2. **The effect is solver-dependent, not universal**: `rodas4`'s step count is *exactly* unchanged
   (377/377 on `wide_carrier`, 379/379 on `mm_stiff`) between native and charted — its step-size
   control appears insensitive to the augmented sensitivity block's magnitude entirely, so a
   diagonal chart genuinely cannot help it. `tsit45` fails identically on `mm_stiff` regardless of
   chart (a separate, pre-existing limitation, not a chart regression). `esdirk34` shows the
   *largest* reductions of the four methods tested.
3. **The effect is real but far smaller than the raw-tensor-magnitude finding might suggest**:
   round 1 found ~2.9x/~7-7.3x raw tensor-norm shrinkage; the actual solve-cost payoff for `bdf`
   is single-digit-to-low-double-digit percent, not a multiplicative win. Tensor-magnitude
   reduction is evidently only loosely coupled to adaptive-step-size solver cost — plausible
   given that error control weighs the augmented state against absolute/relative tolerances, not
   raw magnitude alone.
4. **`mm_stiff`'s generalization question is only partially answered**: the one usable point
   (perturbed) shows the same qualitative pattern as `wide_carrier` (bdf/esdirk34/rodas4 in the
   same relative order, `SIGMA_ADD`'s diagonal curvature again negative and left unscaled — index
   2, the sole residual coordinate), but the truth point is blocked by #149, so this isn't a full
   confirmation of generalization to genuine ODE stiffness.
5. Both correctness-check layers passed on all three usable `(fixture, point)` combinations —
   the new `chart_scale` seeding mechanism is validated, independent of the benchmark's outcome.
6. **Given the modest, solver-dependent magnitude, this is not yet a strong enough case to promote
   a production-facing chart-selection capability** — per #123's precedent, a complexity-reduction
   idea needs a clear benchmark payoff before promotion, and single-digit-percent step reductions
   on `bdf` alone (with zero effect on `rodas4`) don't clear that bar on their own. The validated
   `chart_scale` mechanism itself
   stays in the tree (it's a real, tested, zero-cost-when-unused capability) for a future round to
   build on if a stronger case emerges — e.g. whether the per-solve reduction compounds
   meaningfully over a full population fit's outer/inner iteration count, which this
   single-subject, single-solve benchmark cannot show.
7. **Reconfirmed after the #150 rerun above, with one addition**: `wide_carrier`'s numbers are
   stable and the qualitative `bdf`/`esdirk34` reduction / `rodas4` insensitivity / `tsit45`
   identical-failure pattern holds on `mm_stiff` perturbed too — but `mm_stiff`'s *exact* deltas
   are sensitive to which valid `eta_hat` the (now-fixed) `DampedNewton` search happens to land on,
   unlike `wide_carrier`'s. `mm_stiff` truth remains unusable for this benchmark, now blocked by a
   different, newly-discovered defect ([#151](https://github.com/jprybylski/mantra/issues/151), the
   seeded-derivative correctness check itself) rather than the eta_hat search. This doesn't change
   decision 6 above — no additional usable data point was gained — but it does mean decision 4's
   "generalization to genuine ODE stiffness" question remains open for a different reason now.

### Follow-ups (not resolved by round 2)

- Whether the modest per-solve step reduction compounds into a meaningful full-fit wall-clock win
  across many outer/inner iterations (this benchmark measures one solve, not a fit).
- `mm_stiff`'s truth point: no longer blocked by the eta_hat search (#150 fixed), but now blocked by
  [#151](https://github.com/jprybylski/mantra/issues/151), a newly-discovered correctness-check
  failure in the `chart_scale`/seeded-derivative mechanism itself at this extreme point.
- Why `rodas4`'s step count is completely insensitive to the augmented block's magnitude — worth
  understanding before ruling out chart-informed cost reduction for stiff-solver-appropriate
  methods generally.
- Wiring the five analytical component kinds and `seed_joint_second_order`, if a future round
  finds a case where they matter.

## Round 2 rerun (after issue #151's tolerance fix)

The rerun above left `mm_stiff` truth blocked by a *different* problem than #150's search
convergence: round 2's own two-layer correctness check on the `chart_scale` seeded-derivative
mechanism failed there, gating out that (fixture, point)'s benchmark numbers. Filed as
[#151](https://github.com/jprybylski/mantra/issues/151) as an open question (genuine derivative
defect, or a miscalibrated check?) rather than resolved in the moment.

**Finding: harness miscalibration, not a derivative defect.** Layer 2 of the check compared the
seeded value against an independent central-FD oracle using a **fixed absolute** tolerance (`1e-3`,
calibrated against round 1's `wide_carrier` fixture, whose raw `d3[[eta,eta,0]]` entry magnitude is
O(100-500)). `mm_stiff` truth's raw entry is O(34000) — two orders of magnitude larger — so a fixed
absolute floor was never going to transfer. Two facts rule out a genuine defect:

1. **Seeded and post-hoc (two independently implemented production code paths — direct dual-number
   ODE seeding vs. post-hoc linear-algebra rescaling) agree to `rel_diff=1.08e-8`** — essentially
   exactly. A real bug in the seeding/rescaling mechanism would have to manifest identically in
   both independent implementations to preserve that agreement.
2. **The FD oracle's own *relative* accuracy at this point (`3.43e-7`) is tighter than at both
   already-passing `wide_carrier` combinations (`3.25e-6`, `4.60e-6`)** — the absolute check only
   failed because the entry's magnitude is larger, not because the seeded/post-hoc mechanism
   disagrees with the oracle more in any relative sense.

This mirrors an existing precedent already in the codebase for the *same* FD recipe and the *same*
`1e-3` constant —
`crates/mantra-engine/src/lib.rs`'s `conditional_nll_gradient_hessian_matches_finite_difference_oracle`
uses `(a - b).abs() < 1e-3 * a.abs().max(1.0)`, with a comment noting FD truncation error scales
with the value's own magnitude, not a fixed constant. `logdet_chart_seeded_solve_benchmark.rs`'s
gate (line ~509) was the one FD cross-check in the codebase still using a bare absolute constant.

**Fix**: layer 2 now uses `seeded_vs_finite_difference_rel_diff = abs_diff / seeded_entry.abs().max(1.0)`
gated at `< 1e-3`, matching `lib.rs`'s pattern; the report keeps both the absolute and relative
diffs for transparency. The three previously-passing combinations are unaffected (their relative
diffs were already far inside `1e-3`):

| fixture | point | seeded vs. post-hoc rel. diff | seeded vs. FD abs. diff | seeded vs. FD rel. diff | passed |
|---|---|---:|---:|---:|---|
| wide_carrier | truth | 2.22e-9 | 9.82e-4 | 3.25e-6 | yes |
| wide_carrier | perturbed | 5.39e-9 | 7.61e-4 | 4.60e-6 | yes |
| mm_stiff | perturbed | 3.48e-9 | 4.29e-4 | 2.62e-8 | yes |
| mm_stiff | truth | 1.08e-8 | 1.163e-2 | 3.43e-7 | **yes (newly passing)** |

`mm_stiff` truth is now unblocked and produces real solve-cost numbers for the first time:

| fixture | point | method | native steps | charted steps | Δsteps | native ms | charted ms | Δwall |
|---|---|---|---:|---:|---:|---:|---:|---:|
| mm_stiff | truth | bdf | 1390 | 1343 | −3.4% | 35.6 | 34.5 | −3.1% |
| mm_stiff | truth | tsit45 | — | — | — | **fails on both charts** (step-budget exceeded) | | |
| mm_stiff | truth | esdirk34 | 2933 | 2846 | −3.0% | 413.4 | 401.3 | −2.9% |
| mm_stiff | truth | rodas4 | 375 | 375 | 0.0% | 353.3 | 354.9 | +0.4% |

(`validation/logdet_chart_curvature_spike/reports/logdet_chart_seeded_solve_benchmark.json`,
regenerated by this rerun.)

**This confirms, rather than changes, the existing qualitative story**: `bdf`/`esdirk34` show a
real, same-direction step-count reduction (smaller than `wide_carrier`'s, similar in magnitude to
`mm_stiff` perturbed's own modest effect); `rodas4`'s step count is again exactly insensitive
(`375`/`375`); `tsit45` fails identically regardless of chart. Decision 6 above (not yet a strong
enough case for a production-facing chart-selection capability) stands unchanged — `mm_stiff`
truth adds a fourth data point in the same modest, solver-dependent regime, not a different
regime. Decision 4's "generalization to genuine ODE stiffness" question is now answered: both of
`mm_stiff`'s points (perturbed and truth) show the same qualitative pattern as `wide_carrier`, so
the chart-cost mechanism does generalize to genuine ODE stiffness, at the same modest,
solver-dependent magnitude.

### Follow-ups (updated)

- `mm_stiff` truth is no longer blocked — resolved by the tolerance fix above. All four planned
  `(fixture, point)` combinations now have usable data.
- Remaining open items unchanged from round 2's original follow-ups: whether the per-solve step
  reduction compounds across a full fit's outer/inner iterations, and why `rodas4`'s step count is
  completely insensitive to the augmented block's magnitude.
