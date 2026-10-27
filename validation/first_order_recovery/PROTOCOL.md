# Preregistration: first-order recovery before `LaplaceContinuous` (issue #305)

**Status: draft, not frozen.** `protocol.json` is the machine-readable form, with `frozen: false`
and every acceptance threshold `null`. The pilot below runs on the development fixtures only, and
its sole purpose is to set those thresholds. The owner then freezes them: `frozen` becomes the
date, and `frozen_digest` the digest `first_order_recovery_run.py` computes. Only after that may
the held-out phase run, and the runner refuses it otherwise. Every later change is an amendment,
with its date and reason, as in `validation/global_start`.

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
6. `conditional_moment` (#307): ITS to Laplace, and FO to ITS to Laplace. Not run until #307 lands;
   its rows are kept as not run.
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

## Thresholds set by the pilot, then frozen

These are all `null` until the freeze:

- `reference_basin_nats`;
- the minimum adverse-start recovery improvement and its interval rule;
- the ordinary-start non-inferiority margin;
- the maximum median and p90 total-cost ratios;
- the common-target objective margin;
- the unit-rescaling and relaxed-execution tolerances.

The FO trust-region rules, `first_order_rules`, are `provisional_v0` until then; the pilot may
calibrate them. Oracle tolerances are already stated, from `validation/first_order_gaussian`.

## Decision

The FO recovery preset is recommended only if all of these hold on the held-out phase:

- arm 4's adverse-start recovery clears the frozen improvement rule over arm 1;
- its ordinary starts clear non-inferiority;
- its common-target objective stays within the margin;
- its total cost clears the ceiling against arms 1, 5 and 7.

If an interval leaves the comparison unresolved, it is reported unresolved. A negative result
leaves `FirstOrderGaussianContinuous` a valid, explicitly requested estimator and closes the
recovery claim honestly.
