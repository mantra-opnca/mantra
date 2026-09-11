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

- **File**: "Connect log-det chart curvature reduction to actual ODE-solve cost" — extend #137's
  benchmark harness to measure whether the augmented-ODE integration itself gets cheaper (fewer
  BDF steps, smaller carrier) when parameters are pre-transformed by a chart like this one, not
  just whether the resulting tensor's summary norm shrinks.
- **File**: "Characterize `mm_stiff` under the same diagonal-affine chart" — confirm the
  `wide_carrier` result isn't specific to augmented-width curvature by repeating this spike's
  method on #137's genuinely-stiff nonlinear fixture.
- Not attempted: a dense (non-diagonal) whitening chart — blocked by `wide_carrier`'s deliberate
  `B1..B5` collinearity without an arbitrary regularization choice (see Method); a model with
  identifiable extra fixed effects (multiple subjects/designs) would remove that blocker but
  wasn't built this round.
- Not attempted: any multi-theta sweep beyond the two hardcoded points here — no sweep/multi-point
  machinery exists anywhere in the workspace (`mantra-geometry::analyze_geometry` included); worth
  building only if a follow-up round needs more than two points.
