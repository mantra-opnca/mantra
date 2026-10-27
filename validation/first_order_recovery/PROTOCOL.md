# Preregistration: first-order recovery before `LaplaceContinuous` (issue #305)

**Status: frozen 2026-10-27** by the owner, from the development pilot (`reports/pilot.json`,
computed at `371543c3`), before any held-out run. `protocol.json` holds the same values and its
`frozen_digest`. The held-out runner refuses to run unless that digest is the protocol's own, so
any later edit has to be an amendment, with its date and reason.

## Question

Does a bounded first-order recovery stage before `LaplaceContinuous / rtr` raise the proportion of
poor starts whose final Laplace fit is valid, converged and in the reference basin? The comparison
is against the same final stage run directly, and the protocol also asks:

- whether ordinary starts are kept no worse;
- whether the common target's objective and estimates are kept within a margin;
- what it costs in total, against an equal-total-work control.

The claim is only about the final Laplace fit. The first-order objective's own decrease is not an
endpoint.

## Arms

These run on identical fixtures and starts, and the final stage is the same in each (`rtr`, its own
budget).

1. `direct_laplace`: the final stage alone.
2. `fo_chart_quasi_newton`: the FO objective under a BFGS step in raw chart coordinates, then the
   final stage. This isolates the FO evaluator.
3. `fo_fisher_line_search`: the FO objective under the full-Fisher natural gradient with the shared
   Armijo rules, then the final stage. This isolates the Fisher scaling.
4. `fo_fisher_trust_region`: the FO recovery step (`full-fisher-rao-trust-region`), then the final
   stage. This isolates the trust region.
5. `laplace_trust_region_control`: a budget-limited `rtr` stage on the final objective, then a fresh
   final stage. This is the same-target control.
6. `its_laplace` and `fo_its_laplace` (#307, amendment 1): the iterative two-stage stage, then the
   final stage from its modes; and the FO trust-region stage, then the iterative two-stage stage
   from it, then the final stage. (Until amendment 1 this was one not-run placeholder,
   `conditional_moment`.)
7. `multistart_laplace`: Sobol' multistart around the start, its local fits the final stage. This
   is the equal-work control; its starts count is set from the pilot's costs.

The FO stages run under `allow_finite_seed`, so a finite budget-limited initializer is a start.
That is declared in every request.

## Fixtures and starts

`first_order_recovery_fixtures.py` simulates each design at a development seed and at a held-out
seed. Both sets are written before the freeze, and only the held-out phase reads the held-out set.
The designs are:

- `oral_rich`: rich sampling, combined error.
- `oral_sparse`: sparse sampling, combined error.
- `oral_high_iiv_proportional`: high IIV and strongly mean-dependent residual variance, where FO
  may mislead.
- `oral_near_boundary_omega`: correlated, near-boundary Omega.
- `lmm`: the linear mixed model, where FO is exact.

Each fixture has these starts:

- the ordinary start (the truth);
- a crossed 2^4 design of adverse errors in chart units: fixed effects at `+-ln 2.5`, residual
  scales at `+-ln 3`, Omega variances times 0.2 or 5, and the CL/V correlation at 0 or reversed to
  0.6. The pilot runs the half fraction whose four signs multiply to one;
- perturbations of the truth along the weakest and strongest eigenvectors of its first-order Fisher
  information, at the declared information distances.

## Outcome

The primary outcome is per arm and start kind: the proportion of all planned starts whose final
stage meets all of these:

- it is a valid converged `LaplaceContinuous` fit;
- no conditional-Hessian block is flagged;
- its objective is within `reference_basin_nats` of the fixture's reference, an `rtr` fit from the
  truth with four times the final-stage budget.

The denominator is every planned start. A failed initializer, a failed or not-run final stage, and
a failed run all count as not recovered.

Secondary outcomes are the objective gap, the audit findings, failed subjects, final-stage
iterations, how the initializer stopped and what it cost, and the whole arm's wall seconds
(single-threaded), median and p90.

## Frozen thresholds

- `reference_basin_nats` = 0.01. In the pilot the gaps to the reference fell into two groups:
  within 1e-4 nats, or 0.17 nats and more. Every tolerance between those two classifies the runs
  identically.
- The minimum adverse-start recovery improvement is 10 percentage points over `direct_laplace`.
  Its interval rule: the 95% Newcombe hybrid score interval (method 10) for the paired difference
  must have its lower bound above 0.
- Ordinary-start non-inferiority, on ordinary and eigen starts pooled: the paired interval's lower
  bound must be above -5 percentage points.
- Total cost: the median of the per-start wall-time ratio `fo_fisher_trust_region /
  direct_laplace` at most 2, and its p90 at most 3.
- Common target: every start both arms recover is within 0.01 nats of each other.
- Unit rescaling: 1e-9 relative. Relaxed execution: the tolerance `docs/execution-contract.md`
  states; strict results are bitwise.
- The FO trust-region rules stay `provisional_v0`, uncalibrated. The pilot did not calibrate them.

## Decision

The verdict is `recommended`, `unresolved` or `not_recommended` (`decide` in
`first_order_recovery_run.py`). The FO recovery preset is recommended only if all of these hold on
the held-out phase:

- arm 4's adverse-start recovery clears the frozen improvement rule over arm 1;
- its ordinary starts clear non-inferiority;
- its common-target objective stays within the margin;
- its total cost clears the median and p90 ceilings against arm 1.

It is `unresolved` where the improvement's point estimate clears the minimum but its interval does
not exclude zero. Arms 5 and 7 are reported beside it and not gated. A negative result
leaves `FirstOrderGaussianContinuous` a valid, explicitly requested estimator and closes the
recovery claim honestly.

## Amendment 1 (2026-10-27, issue #307)

Written when #307 landed, before any run of its arms on either split. The placeholder arm
`conditional_moment` became two declared arms, `its_laplace` and `fo_its_laplace` (arm 6 above).
The stage runs under `allow_finite_seed` with an a-priori budget of 50 iterations
(`budgets.its_iterations`) and its default policy otherwise: three conditional-maximization steps per
M-step, fixed-point tolerance `1e-4`, a failed subject refusing the iteration; the final stage
starts its mode searches from the stage's latent seed. Each ITS arm is judged against
`direct_laplace` by the same frozen decision rule and thresholds as the FO arm, and its verdict is
reported beside the FO one (`iterative_two_stage_decisions` in the held-out report). A recovery
benefit of the stage is claimed only where its verdict is `recommended`. Nothing about the FO arms,
fixtures, starts, budgets or thresholds changed; `protocol.json` records the amendment and its new
digest.
