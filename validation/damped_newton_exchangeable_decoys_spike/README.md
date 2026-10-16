# DampedNewton exchangeable-decoy-eta diagnostic (issue #154)

## Context

Issue #154 was filed while benchmarking #153
(`validation/laplace_joint_hessian_vector_spike/README.md`'s `q` axis): on
`support::synthetic_generic_ode`'s decoy-eta chain fixture, whose extra random effects are
deliberately exchangeable (all of them, the "carrier" `ETA_0` included, multiply together into one
carrier individual parameter), `DampedNewton`'s conditional-mode search stopped converging once the
fixture carried three or more etas, returning `converged=false` with a gradient norm just above the
`1e-5` default tolerance. The issue asked whether this is the same stall class commit d121881
(issue #150) fixed, a related-but-distinct pathology, or a benchmark-fixture artifact that only needed
documenting.

By hand: the data term depends only on the sum of all `q` etas (since they enter as
`exp(eta_0)*...*exp(eta_{q-1})`), so its eta-eta Hessian is exactly rank-one; the prior contributes
`Omega^-1`, diagonal with equal variance `0.04` per eta. At the true stationary point (all etas
equal, by symmetry), the eta-eta Hessian should have `q-1` eigenvalues at exactly `1/0.04 = 25`
(the prior alone, on the directions orthogonal to the all-ones "sum") and one larger eigenvalue
from the data term — a well-conditioned matrix, not a near-singular one. That made the growing
iteration count suspicious rather than an obvious match for #150's stiff-scalar pathology (a
single well-separated minimum many prior SDs from zero), so it needed an actual diagnostic rather
than a guess.

## Method

`crates/mantra-fit/examples/damped_newton_exchangeable_decoys_spike.rs`
(`cargo run --release -p mantra-fit --example damped_newton_exchangeable_decoys_spike`), two
independent checks per `q` in `[1, 2, 3, 4]` (`n_states=3`, `n_fixed=8`, matching #153's own `q`
axis):

1. **Black-box iteration trace.** `evaluate_subject_detailed_seeded`'s `SubjectEvaluation` already
   exposes `gradient_norm`/`iterations`/`converged`. Sweeping `eta_max_iterations` caps over the
   same deterministic cold-started search reconstructs the iterations-vs-gradient-norm trajectory
   without touching `damped_newton_eta_search`'s production source with temporary instrumentation.
2. **Independent curvature oracle at the true mode.** `FisherScoring`'s `eta_hat` is used as
   `eta_star` (whether it reported convergence is recorded per `q` in the table below), and `conditional_nll_gradient_hessian` (which already includes the
   `Omega^-1` prior, not just the data term — see its own doc comment) gives the exact eta-eta
   Hessian there. `mantra_manifolds::symmetric_eigenvalues` on that matrix is checked against the
   hand-analysis above.

## Results

Curvature oracle (`reports/spike.json`):

<!-- curvature:start -->
| `q` | eigenvalues (ascending) | `FisherScoring` converged | eigenvalues at prior-only `25.0` |
|---:|---|---|---:|
| 1 | `[131.2]` | **no** | 0/1 (no orthogonal subspace to test) |
| 2 | `[25.0, 164.0]` | yes | 1/2 |
| 3 | `[25.0, 25.0, 182.7]` | yes | 2/3 |
| 4 | `[25.0, 25.0, 25.0, 195.6]` | yes | 3/4 |
<!-- curvature:end -->

<!-- curvature-summary:start -->
For every `q` the oracle finds `q-1` eigenvalues at the prior-only `25.0` and one larger data-term eigenvalue, as the hand analysis predicts; the largest condition number is 7.8, so the surface is not remotely singular or ill-conditioned. `FisherScoring` did not report convergence at `q = 1` (there `eta_star` is its last iterate, so that row is the Hessian at an unconverged point; at `q = 1` it has one eigenvalue and tests nothing about the prior-only direction).
<!-- curvature-summary:end -->

`DampedNewton` iteration trace (`eta_max_iterations` cap swept from 1 to 200), run against the
search as it stands after the fix below:

<!-- trace:start -->
| `q` | converges by iteration | gradient norm at cap 200 |
|---:|---:|---:|
| 1 | 7 | 1.242e-08 |
| 2 | 8 | 6.135e-12 |
| 3 | 8 | 4.416e-09 |
| 4 | 8 | 1.960e-07 |
<!-- trace:end -->

<!-- trace-summary:start -->
With the fix, `DampedNewton` converges at every `q` in `[1, 2, 3, 4]` within 8 iterations, and a larger cap (up to 200) changes nothing, because the search stops on its own tolerance.
<!-- trace-summary:end -->

Before the fix the search did not run out of budget: its gradient norm stayed frozen at a fixed
iteration count regardless of how much higher the cap went, which is the signature of an **early exit**
inside `damped_newton_eta_search` (`damping > DAMPED_NEWTON_DAMPING_CEILING || radius <=
DAMPED_NEWTON_RADIUS_MIN`) well before the budget, on a surface the curvature oracle above says is
mildly conditioned (see [History](#history) for that run).

## Root cause and fix

`damped_newton_direction` (`crates/mantra-engine/src/lib.rs`) computed a Levenberg-Marquardt
damping floor from a Gershgorin lower bound on the *current* curvature matrix, and applied it
**unconditionally** every call — before ever checking whether the caller's existing (persistent,
possibly already-adequate) damping already gave a positive-definite matrix via Cholesky. Gershgorin
bounds are notoriously loose for a dense, non-diagonally-dominant matrix: this eta-eta Hessian's
off-diagonal entries all equal the (large) data-term curvature (from the rank-one `ones⊗ones`
contribution), so the Gershgorin lower bound goes deeply negative as `q` grows even though the true
minimum eigenvalue stays fixed at `25.0` (the prior alone). Forcing damping up to that
overly-pessimistic floor on every single outer iteration — even when the *undamped* (or
lightly-damped) matrix was already PD — turned what should have been fast Newton steps into
near-steepest-descent ones, matching the observed near-linear (not superlinear) convergence rate
and the eventual early-exit stall just short of tolerance.

Fixed by trying the caller's current persistent damping first, and only computing/applying the
Gershgorin floor as a fallback when that genuinely fails to produce a PD matrix. This is a
different mechanism from #150's fix (persistent damping/radius state carried across iterations,
driven by the actual/predicted-reduction ratio `rho`) — that fix is unaffected and still needed;
this one addresses a separate defect in how the *floor itself* was computed and applied,
specifically exposed by dense (not diagonally-dominant) curvature, which #150's stiff single-eta
`mm_stiff` fixture never exercised (a 1x1 matrix has no off-diagonal terms to make Gershgorin
pessimistic).

Post-fix, every `q` in the trace above converges within the same handful of iterations (and `q=6`
is tested in the permanent regression below). Verified against #150's own regression tests
(`damped_newton_converges_on_genuinely_stiff_conditional_mode`,
`damped_newton_converges_across_stiff_schedule_variants`) with no change in behavior — that fixture
has no off-diagonal structure for the floor-ordering change to affect.

## Decision

**Branch 1 of #154's three possible outcomes**: a genuine, distinct `damped_newton_eta_search`
defect, not #150's stall class recurring and not a fixture-only artifact. Fixed in
`damped_newton_direction`. Permanent regression: `damped_newton_converges_on_exchangeable_decoy_etas`
in `crates/mantra-engine/src/ode.rs`, using a minimal self-contained one-compartment
exchangeable-decoy fixture (built directly in that test module rather than depending on
`mantra-fit`'s example-support module across a crate boundary), asserting convergence within 20
iterations at `q` in `[1, 2, 3, 4, 6]` — tight enough to fail under the pre-fix implementation
(which never converged at `q >= 3`).

The `q` axis of [`validation/laplace_joint_hessian_vector_spike`](../laplace_joint_hessian_vector_spike/README.md)
records the resolution.

## Regenerating

```sh
just damped-newton-exchangeable-decoys-spike
python3 validation/scripts/render_damped_newton_exchangeable_decoys_spike.py
```

On demand, not part of `just validation`. Every table and number in Results is rendered from
`reports/spike.json` by the second command (`--check` fails when the page is out of date).

## History

- 2026-09-12 (`0e9ca46e`, #154): the pre-fix iteration trace. `DampedNewton` converged in 7 and 8
  iterations at `q = 1` and `q = 2`, and at `q = 3` and `q = 4` never converged within 200: it stopped
  at 108 and 164 iterations, with a gradient norm frozen at `1.145e-5` and `3.772e-5` for every cap at
  or above those counts. Superseded by the post-fix trace in Results; see git history at `0e9ca46e`.
