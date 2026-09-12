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

`crates/mantra-fit/examples/conditional_mode_hessian_spike.rs` (`just conditional-mode-hessian-spike`):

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
  function evaluations, no search) for a lighter bolus dose (`20` vs. the truth point's `100`) and
  two narrowed observation windows (early-only, late-only). Not a full design sweep.

## Results

All four sweep variants (`truth`, `light_dose`, `early_observations_only`,
`late_observations_only`) found **exactly one** stationary point in `[-2, 6]`, and in every case its
Hessian was strictly positive:

| variant                  | dose | stationary eta | hessian   |
|---------------------------|------|-----------------|-----------|
| truth                      | 100  | 3.007425        | 6261.05   |
| light_dose                 | 20   | 1.332258        | 273.06    |
| early_observations_only    | 100  | 3.007425        | 6261.05   |
| late_observations_only     | 100  | 0.035049        | 323.44    |

FD cross-check (truth variant) at `eta=0` and at the stationary point:

| eta      | analytic hessian | FD hessian | relative diff |
|----------|-------------------|------------|-----------------|
| 0.000000 | 8494.894058       | 8494.782196| 1.317e-5        |
| 3.007425 | 6261.050997       | 6260.942732| 1.729e-5        |

Both agree to ~1.3-1.7e-5 relative — far tighter than the `1e-3` tolerance the repo's existing
Hessian FD-oracle tests use elsewhere. **The analytic Hessian is correct in this stiff regime; the
true conditional-NLL surface genuinely has a single, well-behaved, PD-Hessian minimum at `eta ~=
3.0074`** (+15 SD from the prior mean, given `sqrt(0.04)=0.2`) — nowhere close to `eta=0` and well
outside a naive `+-10` SD initial sweep window, which is why an initial `[-2, 2]` sweep attempt found
*zero* stationary points before this one was widened.

Production search outcomes (truth variant, 5 seeds x 3 optimizers, full detail in
`reports/conditional_mode_hessian_spike.json`):

| optimizer      | seeds converging to the true minimum (eta~=3.0074) | other outcomes |
|-----------------|------------------------------------------------------|----------------|
| `FisherScoring` | 5/5                                                    | none |
| `TrustRegion`   | 5/5 (to ~1e-4)                                         | none |
| `DampedNewton`  | 1/5 (seed `0.5`)                                       | 3/5 fail `NonPositiveDefiniteHessian` at a *non-stationary* point (gradient norm 5546-14169, nowhere near converged — the search simply ran out of `eta_max_iterations` without making progress toward the true minimum) from seeds `-1.0, -0.5, 0.0` (including the search's own default zero-seed start); 1/5 (seed `1.0`) diverges to `eta=18.5` and fails with an unrelated `OdeSolverFailure(MinimumStepSizeReached)` mid-search |

## Decision

**Question 1 — answered: numerical artifact of the search, not a genuine absence of a PD-Hessian
minimum.** `mm_stiff`'s truth-point conditional-NLL surface has a single, well-behaved, PD-Hessian
global minimum, independently confirmed by an exhaustive scalar sweep and an FD cross-check, and
robustly located by two of the three production optimizer modes (`FisherScoring`, `TrustRegion`)
from every seed tested. `DampedNewton` — `RuntimePolicy`'s default `eta_optimizer`, and thus what
#146 round 2's harness used — fails to converge toward that minimum from most starting points
including its own default zero-seed start, instead exhausting `eta_max_iterations` far from any
stationary point (not a saddle — a stalled, non-converged search) and only then surfacing
`NonPositiveDefiniteHessian` at that arbitrary non-stationary landing point. The original issue's
framing ("the per-subject conditional mode this solver found is not actually a local minimum") does
not hold: `DampedNewton` never actually finds *any* stationary point on the failing seeds; it just
runs out of iterations.

**Question 2 — answered, within this bounded check: not specific to the exact truth
dose/schedule.** Every one of the four dose/schedule variants tested has its own single,
well-behaved PD-Hessian minimum (at different locations, plausibly reflecting how much the
schedule/dose identifies `VMAX_i` against the model's saturating elimination) — none showed a
"no PD minimum anywhere" pathology. This is not an exhaustive design sweep, so it doesn't rule out
some other schedule producing a genuinely pathological surface, but it rules out "the truth point
happens to be an unlucky edge case."

**Question 3 — out of scope for this round, left as a follow-up.** Whether other genuinely-stiff
generic_ode fixtures show the same `DampedNewton`-specific convergence gap (as opposed to a
model-specific issue) was not tested here.

**Net verdict:** #149 as filed — "is `mm_stiff`'s conditional-mode Hessian fundamentally non-PD" —
is resolved: no, it isn't. The actual, distinct, actionable defect is `DampedNewton`'s failure to
converge on this stiff surface from typical starting points, which is a search/optimizer robustness
gap, not a scientific-modeling dead end. That gap is filed as its own issue (see Follow-ups) rather
than kept under #149, since it is a genuinely different problem from the one #149 asked about, not
a continuation of the same research question.

## Follow-ups

1. **Filed separately**: `DampedNewton`'s eta_hat search does not reliably converge on
   `mm_stiff`-like genuinely-stiff generic_ode surfaces where the true conditional mode sits many
   prior SDs from zero, even though `FisherScoring`/`TrustRegion` handle the same surface fine from
   every tested start. See the new issue linked from #149's closing comment.
2. Question 3 (does this generalize beyond `mm_stiff` to other stiff generic_ode fixtures) is
   naturally in scope for whatever investigates the `DampedNewton` gap above, since it's the same
   underlying mechanism question — not spun into a further separate issue here.
3. The `OdeSolverFailure(MinimumStepSizeReached)` hit by `DampedNewton` at seed `1.0` (diverging to
   `eta=18.5` before the ODE solver itself gives up) is a secondary symptom of the same
   non-convergent search taking excessively large steps into a numerically unreachable region; not
   itself pursued further here.

## Round 2 — issue #150 fixed

**Root cause.** `damped_newton_direction` (`crates/mantra-engine/src/lib.rs`) restarted its
Levenberg-Marquardt damping from a fresh Gershgorin lower bound on every outer iteration, with no
memory of what damping the previous iteration actually needed — so on a stiff surface where the
exact observed Hessian is strongly indefinite/badly scaled far from the mode, every iteration paid
the same heavy regularization, producing a persistently tiny, poorly-scaled Newton direction.
`backtracking_line_search` then accepted the *first* step-length that decreased the objective at
all (`cand_obj < current`, no Armijo margin), so it happily accepted a long run of
negligible-progress steps rather than signaling that the direction was bad — matching the observed
stalls at nearly-identical points (`eta≈0.91-0.94`, gradient norm `≈5550`) from different seeds. On
seed `1.0`, the opposite failure mode: an unbounded full Newton step from a low-curvature region
satisfied the (Armijo-free) line search's decrease-only criterion using the cheaper 0th-order
objective evaluation, jumping straight to `eta=18.5` in one step — a region where the *next*
iteration's more numerically demanding second-order-sensitivity evaluation failed outright
(`OdeSolverFailure(MinimumStepSizeReached)`), even though the search itself never revisited that
single bad step.

**Fix.** `damped_newton_eta_search` (new, replacing the two duplicated DampedNewton/FisherScoring
loops in `evaluate_subject_detailed_inner`) carries both a Levenberg-Marquardt damping value *and*
a step-length trust radius across outer iterations, adapted from one quality signal: the
actual/predicted-reduction ratio `rho` for the step actually taken against the raw (undamped)
curvature — exactly the bookkeeping `trust_region_eta_search` already uses and this issue's own
diagnostic showed to be robust (`rho<0.25` shrinks both, `rho>0.75` combined with the step having
used most/all of the radius grows both). The step direction itself is still a Cholesky-damped
Newton direction with Armijo-backtracking line search (not Steihaug-CG), so `DampedNewton` remains
algorithmically distinct from `TrustRegion` — it borrows that mode's proven *step-quality signal*,
not its step-computation method. A first attempt using a coarser "was the accepted step
uncapped and full-length" proxy instead of `rho` reproduced the stall failure in a new form (radius
perpetually shrinks to its floor whenever most steps are capped, exiting early); replacing it with
the actual `rho` computation — which correctly recognizes a *capped* step that matched the local
quadratic model well as a reason to *grow* the radius, not shrink it — fixed that.

**Result**: `DampedNewton` now converges from all 5 tested seeds, matching `FisherScoring` and
`TrustRegion` exactly:

| optimizer      | seeds converging to the true minimum (eta~=3.0074) | other outcomes |
|-----------------|------------------------------------------------------|----------------|
| `FisherScoring` | 5/5                                                    | none |
| `TrustRegion`   | 5/5 (to ~1e-4)                                         | none |
| `DampedNewton`  | 5/5 (gradient norm 2e-9 to 3e-6 at landing)            | none |

(`validation/conditional_mode_hessian/reports/conditional_mode_hessian_spike.json`, regenerated
via `just conditional-mode-hessian-spike` after the fix.)

**Question 3 answered.** A permanent regression test,
`crates/mantra-engine/src/ode.rs::tests::damped_newton_converges_across_stiff_schedule_variants`,
sweeps the same 5 seeds against this round's own `light_dose`/`early_observations_only`/
`late_observations_only` schedule variants and their independently-confirmed stationary points
above — `DampedNewton` converges to the correct minimum from every seed on every variant, at
essentially zero extra investigation cost since those variants and stationary points were already
established in Round 1. A second permanent test,
`damped_newton_converges_on_genuinely_stiff_conditional_mode`, covers the exact `truth` schedule
from all 5 seeds. Both are part of `cargo test --workspace`/`just check`, not on-demand only.

**Default `eta_optimizer` unchanged.** `RuntimePolicy::default()` keeps `DampedNewton` as the
default — the fix addresses the root cause rather than papering over it by switching defaults, and
all three modes are now scientifically equivalent (they always find the same mode to within search
tolerance, and the Laplace log-determinant is always computed from the exact observed Hessian at
convergence regardless of which mode found it). Whether `DampedNewton` should also become the
*recommended* choice for cost reasons (cheapest per iteration of the three) is left as a separate,
evidence-gated follow-up once it has a broader post-fix validation history, matching this
document's own Round 1 pattern of filing follow-on decisions separately from the diagnostic that
enables them.
