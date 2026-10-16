# Conditional-mode Hessian diagnostic (issues #149, #150)

## Context

Issue #149 was filed while scoping #146 round 2: exercising `mm_stiff` (#137's genuinely-stiff
generic_ode Michaelis-Menten fixture, `VMAX=50`, `KM=0.5`, single random effect `ETA_VMAX` with
covariance `0.04`) through the Laplace closure for the first time made
`cholesky(&carrier.hessian)` fail at `evaluate_subject_detailed_inner`'s final positive-definiteness
check, with `SubjectErrorKind::NonPositiveDefiniteHessian`. That check runs against the exact
analytic conditional-NLL Hessian at the eta_hat search's own converged/terminal point — no ad hoc
ridge/regularization is applied (AGENTS.md invariant 5), so the failure surfaced loudly rather than
silently producing a wrong log-determinant. This blocked `mm_stiff` from being evaluated under
`LaplaceContinuous` at all, in turn blocking #146 round 2's own follow-ups and any future
genuinely-stiff generic_ode fixture work under Laplace.

#149's own open questions:

1. Is the non-PD result a genuine property of this model/subject/schedule's conditional-NLL
   surface (no PD-Hessian minimum exists anywhere), or a numerical artifact of the eta_hat search
   converging to a saddle?
2. Does it reproduce at other points (`eta=0`, other schedules) or is it specific to this exact
   fixture as parameterized?
3. If real, does it generalize to other genuinely-stiff generic_ode fixtures under the Laplace
   objective (relevant to G1 Laplace/logdet completion claims)?

## Why this is bounded

`mm_stiff` has exactly one random effect (`ETA_VMAX`), so the conditional-mode Hessian at any point
is a single scalar. Question 1 is therefore answerable by direct, exhaustive computation rather
than by searching harder or reasoning about high-dimensional saddle geometry: sweep the scalar
conditional-NLL curve with the exact analytic gradient/Hessian the production code already uses
(`mantra_engine::conditional_nll_gradient_hessian` — no finite differencing, see that function's
own doc comment), find every point where the gradient is zero, and read off the Hessian's sign
there.

## Method

`crates/mantra-fit/examples/conditional_mode_hessian_spike.rs` (`just conditional-mode-hessian-spike`;
on demand, not part of `just validation`):

- **Step A/B — exhaustive sweep.** Evaluate `conditional_nll_gradient_hessian` on a dense grid
  (`eta` in `[-2.0, 6.0]`, step `0.02`), locate every gradient sign change, and bisection-refine
  each to a precise stationary point, reading off the analytic Hessian's sign there.
- **Step C — independent FD cross-check.** At `eta=0` and at each stationary point found, cross-check
  the analytic gradient/Hessian against `mantra_reference::finite_difference_gradient_hessian`
  (central differences, `step=1e-4` — the same tolerance regime `mantra-engine`'s own
  `..._matches_finite_difference_oracle` unit tests use for other fixtures, never yet applied to
  `mm_stiff`). Confirms the analytic Hessian implementation itself isn't the problem
  (AGENTS.md invariant 10: production and reference paths never share the scientific algorithm).
- **Step D — production search behavior.** Run the actual production eta_hat search
  (`evaluate_subject_detailed_seeded`) from five seeds (`-1.0, -0.5, 0.0, 0.5, 1.0`) under all three
  `EtaOptimizerMode`s (`DampedNewton` — the `RuntimePolicy` default — `FisherScoring`, `TrustRegion`),
  and compare where each search lands against the independently-found stationary point(s).
  `SubjectFailure.partial_state.eta` recovers the landing point even when the call returns `Err`.
- **Step E — bounded schedule/dose robustness (question 2).** Repeat the Step A/B sweep (cheap: pure
  function evaluations, no search) for a lighter bolus dose and two narrowed observation windows
  (early-only, late-only). Not a full design sweep.

## Results

Every sweep variant (`truth`, `light_dose`, `early_observations_only`, `late_observations_only`)
found **exactly one** stationary point in the sweep range, and in every case its Hessian was strictly
positive:

<!-- variants:start -->
| variant | dose | stationary eta | hessian |
|---|---:|---:|---:|
| truth | 100 | 3.007425 | 6261.05 |
| light_dose | 20 | 1.332258 | 273.06 |
| early_observations_only | 100 | 3.007425 | 6261.05 |
| late_observations_only | 100 | 0.035049 | 323.44 |
<!-- variants:end -->

FD cross-check (truth variant) at `eta=0` and at the stationary point:

<!-- fd-checks:start -->
| eta | analytic hessian | FD hessian | relative diff |
|---:|---:|---:|---:|
| 0.000000 | 8494.894058 | 8494.782196 | 1.317e-05 |
| 3.007425 | 6261.050997 | 6260.942732 | 1.729e-05 |

Both agree to a relative difference of at most 1.73e-5, far tighter than the `1e-3` tolerance the repo's existing
Hessian FD-oracle tests use elsewhere.
<!-- fd-checks:end -->

<!-- verdict:start -->
**The analytic Hessian is correct in this stiff regime; the true conditional-NLL surface genuinely has a single, well-behaved, PD-Hessian minimum at `eta ~= 3.0074`** (+15 SD from the prior mean, given `sqrt(0.04)=0.2`) — nowhere close to `eta=0` and outside a naive `+-10` SD sweep window (+-2 in eta).
<!-- verdict:end -->

<!-- searches:start -->
Production search outcomes (truth variant, seeds `-1`, `-0.5`, `0`, `0.5`, `1`, minimum at `eta ~= 3.0074`; full detail in `reports/conditional_mode_hessian_spike.json`):

| optimizer | seeds landing within 0.001 of the minimum | seeds reporting `converged` | landing distance | gradient norm at landing | errors |
|---|---:|---:|---:|---:|---|
| `FisherScoring` | 5/5 | 0/5 | 4.1e-8 to 7.7e-8 | 2.5e-4 to 4.8e-4 | none |
| `TrustRegion` | 5/5 | 0/5 | 2.4e-6 to 3.9e-5 | 1.5e-2 to 2.4e-1 | none |
| `DampedNewton` | 5/5 | 5/5 | 3.8e-13 to 4.2e-10 | 2.2e-9 to 2.6e-6 | none |
<!-- searches:end -->

<!-- search-reading:start -->
Every optimizer lands on the minimum from every seed. `DampedNewton` report `converged` from every seed. `FisherScoring` and `TrustRegion` report `converged: false` from every seed although they land at the minimum to the distance shown: the landing distance is the evidence that they found it, the flag is the search's own tolerance verdict (its gradient test).
<!-- search-reading:end -->

## Decision

**Question 1 — answered: numerical artifact of the search, not a genuine absence of a PD-Hessian
minimum.** `mm_stiff`'s truth-point conditional-NLL surface has a single, well-behaved, PD-Hessian
global minimum, independently confirmed by an exhaustive scalar sweep and an FD cross-check, and
located by all three production optimizer modes from every seed tested (table above). The original
issue's framing ("the per-subject conditional mode this solver found is not actually a local
minimum") did not hold: before the fix of #150 (below), `DampedNewton` — `RuntimePolicy`'s default
`eta_optimizer` — never found *any* stationary point from most seeds, and surfaced
`NonPositiveDefiniteHessian` at an arbitrary non-stationary landing point after exhausting
`eta_max_iterations` (a stalled, non-converged search, not a saddle).

**Question 2 — answered, within this bounded check: not specific to the exact truth
dose/schedule.** Every one of the four dose/schedule variants tested has its own single,
well-behaved PD-Hessian minimum (at different locations, plausibly reflecting how much the
schedule/dose identifies `VMAX_i` against the model's saturating elimination) — none showed a
"no PD minimum anywhere" pathology. This is not an exhaustive design sweep, so it doesn't rule out
some other schedule producing a genuinely pathological surface, but it rules out "the truth point
happens to be an unlucky edge case."

**Question 3 — answered by a permanent regression test** (below): `DampedNewton` converges across the
stiff schedule variants of this study.

**Net verdict:** #149 as filed — "is `mm_stiff`'s conditional-mode Hessian fundamentally non-PD" —
is resolved: no, it isn't. The actual, distinct defect was `DampedNewton`'s failure to converge on
this stiff surface from typical starting points, a search/optimizer robustness gap, not a
scientific-modeling dead end. It was filed as its own issue, #150, and fixed.

## The fix of issue #150

**Root cause.** `damped_newton_direction` (`crates/mantra-engine/src/lib.rs`) restarted its
Levenberg-Marquardt damping from a fresh Gershgorin lower bound on every outer iteration, with no
memory of what damping the previous iteration actually needed — so on a stiff surface where the
exact observed Hessian is strongly indefinite/badly scaled far from the mode, every iteration paid
the same heavy regularization, producing a persistently tiny, poorly-scaled Newton direction.
`backtracking_line_search` then accepted the *first* step-length that decreased the objective at
all (`cand_obj < current`, no Armijo margin), so it happily accepted a long run of
negligible-progress steps rather than signaling that the direction was bad — the observed stalls at
nearly-identical points from different seeds. From one other seed, the opposite failure mode: an
unbounded full Newton step from a low-curvature region satisfied the (Armijo-free) line search's
decrease-only criterion using the cheaper 0th-order objective evaluation, jumping far from the
minimum in one step — a region where the *next* iteration's more numerically demanding
second-order-sensitivity evaluation failed outright
(`OdeSolverFailure(MinimumStepSizeReached)`).

**Fix.** `damped_newton_eta_search` (replacing the two duplicated DampedNewton/FisherScoring
loops in `evaluate_subject_detailed_inner`) carries both a Levenberg-Marquardt damping value *and*
a step-length trust radius across outer iterations, adapted from one quality signal: the
actual/predicted-reduction ratio `rho` for the step actually taken against the raw (undamped)
curvature — exactly the bookkeeping `trust_region_eta_search` already uses and this issue's own
diagnostic showed to be robust (`rho<0.25` shrinks both, `rho>0.75` combined with the step having
used most/all of the radius grows both). The step direction itself is still a Cholesky-damped
Newton direction with Armijo-backtracking line search (not Steihaug-CG), so `DampedNewton` remains
algorithmically distinct from `TrustRegion` — it borrows that mode's proven *step-quality signal*,
not its step-computation method. A coarser "was the accepted step uncapped and full-length" proxy
instead of `rho` reproduced the stall failure in a new form (the radius perpetually shrinks to its
floor whenever most steps are capped, exiting early); the actual `rho` computation correctly
recognizes a *capped* step that matched the local quadratic model well as a reason to *grow* the
radius, not shrink it.

**Regression tests.** `crates/mantra-engine/src/ode.rs::tests::damped_newton_converges_across_stiff_schedule_variants`
sweeps the same five seeds against the `light_dose`/`early_observations_only`/
`late_observations_only` schedule variants and their independently-confirmed stationary points
above; `damped_newton_converges_on_genuinely_stiff_conditional_mode` covers the exact `truth`
schedule from all five seeds. Both are part of `cargo test --workspace`/`just check`, not on-demand
only.

**Default `eta_optimizer` unchanged.** `RuntimePolicy::default()` keeps `DampedNewton` as the
default — the fix addresses the root cause rather than papering over it by switching defaults, and
all three modes find the same mode to within search tolerance, with the Laplace log-determinant
always computed from the exact observed Hessian at convergence regardless of which mode found it.
Whether `DampedNewton` should also become the *recommended* choice for cost reasons (cheapest per
iteration of the three) is left as a separate, evidence-gated follow-up once it has a broader
post-fix validation history.

## History

- 2026-09-11 (`edb1fb8f`, #149): the first run of the study, before the fix of #150. `DampedNewton`
  reached the true minimum from one of five seeds; from three it exhausted its iterations at a
  non-stationary point (gradient norm in the thousands) and failed with
  `NonPositiveDefiniteHessian`, and from one it diverged to a far region and failed with
  `OdeSolverFailure(MinimumStepSizeReached)`. `FisherScoring` and `TrustRegion` reached the
  minimum from every seed. Superseded by the table above (report regenerated after the fix); see git
  history at `edb1fb8f`.
- 2026-09-12 (`d121881e`, #150): `DampedNewton` fixed; report regenerated.
- The report predates the later changes to the mode search (rounding floor of #273, the whitened
  basis of #280); it has not been regenerated since `d121881e` (`just evidence-age` lists it).
- 2026-10-16 (#174): numbers in this page are rendered from the report.
