# Issue #52 Stage 4 Gate A, Research Question A: a directional log-determinant backend — negative

`validation/iov_fitting/README.md` §4 named Gate A's open problem as Research Question A: the
occasion-aware population Laplace closure's log-determinant gradient
(`population_occasion_laplace_nll_closure`, `crates/mantra-information/src/occasion_population_closure.rs`)
uses `LogdetGradientCandidate::CentralFiniteDifference` — `2 * theta_dim` warm mode re-solves per
subject per closure evaluation — flagged as infeasible at the K = 181 cohort scale (latent width
`q + K*r` = 184), with "a directional third-order jet on the occasion carrier" named as the target
replacement but never designed or measured. This spike designs, implements, and measures it.

**Header finding: measured negative. The directional-contraction approach, built on the existing
`GradingPolicy` machinery, is slower than the FD candidate at every scale tested, and the gap
widens with K — the opposite of what Research Question A needs.** It is *correct* (validated to
9.6e-8 relative against an independent finite-difference oracle) but not adopted anywhere. The FD
candidate stays the sole production path. The root cause is a genuine gap in the AD engine's
grading vocabulary, not a bug in this spike's implementation — closing Research Question A for
real needs a new `Grading` concept that does not exist today (see "Why it doesn't scale" below).

## What was built

**The idea.** Issue #153's `SubjectLaplaceHessianVectorOperator::apply_joint`
(`crates/mantra-information/src/laplace_hessian_vector.rs`,
`validation/laplace_joint_hessian_vector_spike/README.md`) already collapses a
`[fixed_log; residual_log]` direction into one trailing AD column under
`GradingPolicy::HessianVector`, and its RQ5 found the log-determinant directional trace "extends
to every joint direction for free." Investigation this session found that pattern's *eta*-typed
indices stay fully dense (`O(q^3)`/`O(q^4)`, confirmed by reading
`conditional_nll_joint_hessian_vector_jet`/`apply_action` directly, not assumed from the doc
comment) — at the occasion carrier's `q_full = q + K*r = 184`, reproducing that pattern verbatim
would reproduce the FD candidate's own infeasibility, just relocated into one enormous tensor.

The new idea tried here: collapse **both** pieces of the direction — the theta coordinate `e_c`
*and* its already-known latent sensitivity `u = d(x_hat)/d(theta_c)` (the occasion closure's
existing `latent_theta_sensitivity`, from its implicit-function-theorem step, no new Newton work)
— into **one** trailing AD column, while keeping the *two Hessian-matrix indices* `k, l` as
ordinary, individually-seeded latent coordinates. The hoped-for result was
`D_w[H_xx][k][l] = d3[[k, l, w]]`, an `O(n_latent^2)`-sized output computed from one seeded pass,
replacing both the FD candidate's re-solves and issue #153's own dense-in-eta tensor.

**What was implemented** (all new, additive, nothing existing changed):

- `mantra_model::ExecutableModelPlan::joint_higher_order_seeds_with_kappa` /
  `joint_higher_order_individual_values_with_kappa_seeded` (`crates/mantra-model/src/lib.rs`): the
  occasion-aware sibling of `joint_higher_order_seeds`/`..._seeded`, seeding one occasion group's
  local `[fixed_log; eta; kappa_local(; w)]` `HigherOrderDual`, with a `latent_direction` argument
  that seeds *each* eta/kappa coordinate with the same trailing column `w` — eta and kappa have
  trivial (identity) charts, so this needs only `d1[p+index] = 1.0; d1[w] += latent_direction[index]`,
  no `seeded_coordinate_through_order` machinery.
- `mantra_engine::occasion_execution::occasion_aware_directed_third_order_pass` (private) and
  `conditional_nll_occasion_aware_directional_third_order_contraction` (`pub`, analytical kernel
  only, `generic_ode` explicitly rejected): the occasion-aware sensitivity pass and its
  `record_nll_dual`/`widen_structural`-based accumulation into the full joint `HigherOrderDual`,
  mirroring `conditional_nll_occasion_aware_joint_gradient_hessian`'s Full-derivative-scope loop
  and `conditional_nll_joint_hessian_vector_jet`'s accumulation pattern respectively.
- `crates/mantra-fit/examples/occasion_logdet_backend_spike.rs`: the correctness and cost checks
  below. Throwaway, not wired into `just validation`.

## Correctness

Checked against an independent oracle: perturb `theta` along `w_theta` (through
`occasion_model_at_theta`) and `x` along `w_x` by the same `eps`, **holding `x` fixed** at
`mode + eps*w_x` rather than re-solving to a new mode (this isolates the raw third-order
contraction from the separate, already-correct IFT relation that ties `w_x` to `w_theta` at a true
mode), and central-differencing the whole joint Hessian's latent block from
`conditional_nll_occasion_aware_joint_gradient_hessian`. For a `w_theta` restricted to
`[fixed_log]` coordinates the closed-form prior contribution to `H_xx` is exactly constant along
the perturbation, so the whole Hessian's FD oracle equals the data term's FD oracle with nothing
to subtract.

On the fixed `one_compartment_oral_iov_formulation` fixture (K = 2, `n_x` = 5):

```
max|D_w - FD| = 1.501e-4, max|FD| = 1.566e3, relative = 9.585e-8
```

Well within the FD step's own truncation floor. The mechanism is mathematically sound.

## Cost — the negative result

One `conditional_nll_occasion_aware_directional_third_order_contraction` call (one theta
coordinate's worth of the eventual population closure's log-det gradient) against one pair of
warm mode re-solves (the FD candidate's own unit of work, `2 * theta_dim` of these per subject),
on synthetic every-dose-occasion subjects sharing the fixed fixture's model (`p=3`), graduated
`K`:

| K  | n_latent | directional / call | FD (2 re-solves) / call | ratio (directional ÷ FD) |
|----|----------|--------------------:|--------------------------:|---------------------------:|
| 2  | 5        | 1.61 ms             | 0.49 ms                   | 3.3×                       |
| 6  | 9        | 10.4 ms             | 0.81 ms                   | 12.8×                      |
| 24 | 27       | 389.0 ms            | 10.6 ms                   | 36.5×                      |
| 60 | 63       | 9.62 s              | 174.4 ms                  | 55.1×                      |

The directional contraction is slower at every K tested, **and the gap widens with K** — the
opposite of what Research Question A needs (the FD candidate is already known-infeasible at
K = 181; this candidate is worse). No K = 181 run was attempted: the trend already answers the
question, and a single call at K = 60 already took 9.6 seconds.

## Why it doesn't scale

`GradingPolicy::HessianVector`'s "at most 1 theta-typed index" grading (`Grading::gradient`,
`crates/mantra-model/src/higher_order_dual.rs`) treats the trailing direction column `w` as
**eta-typed** — the same classification every other latent coordinate gets, exactly matching how
issue #153's own `t` column is documented ("one trailing *eta-typed* direction column"). That
grading's actual semantics is "retain every slot with at most `K` indices drawn from the
*theta-typed* set, dense in everything else" — it has no way to express "must include this one
*specific* eta-typed column, dense in the rest of the eta-typed set." Since `w` is eta-typed and
the seeding introduces no new theta-typed coordinate at all, **every degree-0-in-theta slot
`(i,j,k)` — all three indices ranging over the full eta-typed block, `n_latent + 1` columns
including `w`, densely — is retained**, not just the slots that actually touch `w`. This is the
same dense-in-eta cost issue #153's `apply_joint` already has, just relocated: collapsing the
combined direction into one column bought nothing, because the grading that would need to
recognize `w` as distinguished doesn't exist.

The per-operation constant factor of full `HigherOrderDual` third-order arithmetic (Leibniz-rule
products over every retained slot, at every arithmetic op in the propagation) is also large enough
that even the (smaller, `p=3`) theta-typed dimension's grading advantage doesn't recover a win
against the FD candidate's much cheaper per-Newton-iteration linear algebra (a `O(n_latent^2)`–
`O(n_latent^3)` dense Cholesky, ~1–2 iterations per warm re-solve).

**What a real fix would need**: a genuinely new `Grading` variant (or a new retention predicate
entirely) expressing "at least one index equals a distinguished column `w`; the others are dense
over the eta-typed set; at most `K` theta-typed indices among the non-`w` slots" — new AD
infrastructure, not a reuse of `HessianVector`, `Hessian`, or `Gradient`. This is a nontrivial
change to core third/fourth-order tensor machinery shared by every existing consumer
(`laplace_hessian_vector.rs`, `population_conditional_nll_closure.rs`'s own jet functions, issue
#129's checkpointed-adjoint work), not scoped or attempted here.

## Disposition

The new functions are kept in `mantra-model`/`mantra-engine` (validated, additive, zero change to
any existing path) as a documented negative result and a worked template for whatever primitive a
future Research Question A attempt builds — their doc comments say so explicitly and point back
here. **Nothing is wired into `LogdetGradientCandidate`, `population_occasion_laplace_nll_closure`,
or any fitter.** `LogdetGradientCandidate::CentralFiniteDifference` remains the sole production
path; Research Question A stays open.

`generic_ode` support was not attempted (the analytical-kernel result already answers the
question); it would need adjoint-style directional differentiation machinery in the same family as
issue #129's still-open research questions, which does not exist for the occasion carrier today.

## Reproducing

```sh
cargo run -p mantra-fit --release --example occasion_logdet_backend_spike
```

Not part of `just validation` (exploratory spike, not a scientific-invariant gate).
