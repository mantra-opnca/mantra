# Issue #52 Stage 4 Gate A, Research Question A: a directional log-determinant backend — negative

**Update (round 2, issue #182):** a second attempt, built on a genuinely new `Grading` concept
this round's own "what a real fix would need" section called for, substantially closes the gap
round 1 measured below but still does not beat the FD candidate at the K = 181 cohort scale that
motivates this whole research question. See "Round 2" below; round 1's own negative result stands
unchanged as the record of what was tried first and why it failed.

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

## Round 2 (issue #182): occasion-block-aware grading — closes most of the gap, not all of it

Filed as its own issue (#182, "Design a new AD Grading variant for a scalable occasion-aware
log-determinant gradient") because closing this for real needed exactly the new AD-infrastructure
concept round 1's "what a real fix would need" section named: a `Grading` variant, not a
consumer-side fix.

### The idea, and the correction it required

Round 1's own retrospective suggested "a distinguished column `w`, dense in the rest of the
eta-typed set" as the missing concept. Investigating that literally first (re-reading
`occasion_execution.rs`'s own `evaluate_subject_occasion_aware_laplace_detailed` and a checked-in
test comment on `carrier.hessian[3][4]`) surfaced a more useful structural fact instead: occasion
blocks are genuinely *conditionally independent given the subject's own eta*, except for real (if
often small) carry-over sensitivity across a switch when the earlier occasion hasn't fully washed
out. `H_xx` is **block-arrowhead** — dense `q×q` (eta-eta), dense `q×r` per occasion (eta-kappa),
and (up to that carry-over) zero cross-occasion (`kappa_k`-`kappa_j`, `j != k`). This is exactly the
same approximation `block_elimination`'s `DerivativeScope::Truncated{lookahead}` already makes and
diagnoses one derivative order lower, extended here to a third-order AD grading.

**This makes the new candidate an approximation, not a re-derivation of an exact sparsity** — the
opposite of round 1's own primitive, which was exact but too slow. `GradingPolicy::
OccasionBlockGradient` (`crates/mantra-model/src/tensor.rs`, `higher_order_dual.rs`) caps theta-typed
degree exactly as `HessianVector` does, and additionally requires every eta-typed entry of a
retained slot that falls inside an occasion's own kappa block to stay within *one* block (shared eta
and a trailing direction column are wildcards, compatible with any block). Building this uncovered a
real bug in `Grading::offset` along the way: the theta-degree cap was asserted, but the new
block-uniformity rule was not, so a genuinely cross-block read (which should panic, matching the
existing "read of a dropped slot panics" contract) instead silently *aliased* onto another slot's
storage — caught by comparing the new candidate against round 1's own exact primitive on a fixture
at increasing occasion-gap (washout) and noticing the discrepancy stayed *constant* regardless of
gap, which a genuine (washout-dependent) approximation error cannot do. Fixed by asserting block
uniformity in `offset` too; the final per-theta-coordinate readout now explicitly substitutes `0.0`
for a cross-block `(k, l)` pair (the approximation's own semantics) rather than reading it
unconditionally.

New engine primitive:
`conditional_nll_occasion_aware_directional_third_order_contraction_block_sparse`
(`crates/mantra-engine/src/occasion_execution.rs`), a sibling of round 1's function (which is
untouched) sharing the same accumulation loop, parameterized to use the new grading and
`HigherOrderDual::embed_graded` (new: an `embed` that takes the destination grading explicitly,
needed because a local occasion group's singleton `block_count = 1` layout must widen into the
subject's shared `block_count = K` layout, which `Grading::with_theta_count` alone can't express).

### Correctness

Same independent oracle as round 1, on the same fixed fixture (K = 2, `n_x` = 5):

```
max|block_sparse - FD| = 1.501e-4 (relative 9.585e-8)
max|block_sparse - exact (round 1)| = 1.248e-8 (relative 7.969e-12)
```

Indistinguishable from round 1's own exact primitive at this small, short-washout scale, as
expected. A dedicated regression test in `mantra-engine::occasion_execution`'s test module
(`block_sparse_contraction_stays_close_to_the_exact_contraction_across_a_switch`) checks the same
property on a real cross-occasion switch and measures the gap growing from exactly `0.0` (K = 1,
nothing to drop) to a small but genuine relative gap (`block_sparse_contraction_matches_the_exact_
contraction_when_there_is_only_one_occasion` covers the K = 1 case bit-for-bit).

### Cost

Same methodology as round 1 (synthetic every-dose-occasion subjects, fixed fixture's model,
graduated K), now including K = 181 — round 1's own exact primitive is skipped there as infeasible
to even measure once (its own trend already implies a multi-minute single call):

| K   | n_latent | round 1 (exact) / call | round 2 (block-sparse) / call | FD (2 re-solves) / call | round 1 ÷ FD | round 2 ÷ FD |
|-----|----------|------------------------:|--------------------------------:|---------------------------:|---------------:|---------------:|
| 2   | 5        | 1.13 ms                 | 2.55 ms                         | 0.27 ms                    | 4.3×            | 9.6×            |
| 6   | 9        | 9.75 ms                 | 15.25 ms                        | 0.87 ms                    | 11.3×           | 17.6×           |
| 24  | 27       | 473.7 ms                | 204.0 ms                        | 12.3 ms                    | 38.5×           | 16.6×           |
| 60  | 63       | 11.36 s                 | 1.28 s                          | 186.9 ms                   | 60.8×           | 6.9×            |
| 181 | 184      | *(not measured)*        | 18.53 s                         | 4.43 s                     | *(infeasible)*  | 4.2×            |

**Header finding for round 2: measured positive-but-insufficient.** Unlike round 1's ratio (which
diverges — 4.3×, 11.3×, 38.5×, 60.8×, worsening every step), round 2's ratio to FD *shrinks* as K
grows past 6 (17.6× → 16.6× → 6.9× → 4.2×) — the new grading is doing exactly what it was built to
do, trading the old `O((q+Kr)^3)` blowup for something close to linear in `K`. But at K = 181, the
cohort scale that motivates this whole research question, **it is still 4.2× slower than FD, not
faster** — the decision gate this issue was scoped around (`validation/occasion_logdet_backend_spike/
README.md`'s own criterion: beat FD by a meaningful margin at K = 181, and stay within FD's own
error tolerance on a real carry-over fixture) is not cleared. Two further honest notes for whoever
picks this up next:

- These numbers measure only the raw contraction call, one theta coordinate's worth. The candidate
  as wired into `LogdetGradientCandidate::OccasionBlockDirectionalContraction`
  (`crates/mantra-information/src/occasion_population_closure.rs`) additionally needs
  `trace(H_xx^-1 · D_w[H_xx])` per coordinate — an `O(n_latent^2)` `solve_cholesky` pass this
  benchmark does not include, and which FD's own unit of work (a scalar central difference) never
  needs. The true gap at K = 181 is therefore somewhat worse than 4.2×, not better.
- The ratio's own downward trend (17.6× → 16.6× → 6.9× → 4.2× across K = 6/24/60/181) suggests a
  further-refined approach *could* cross below 1× at large enough K, but extrapolating a trend is
  not a substitute for measuring it — this is a lead for a future round, not a claim.

### Disposition

`GradingPolicy::OccasionBlockGradient` and
`conditional_nll_occasion_aware_directional_third_order_contraction_block_sparse` are kept
(validated to the correctness bar above, additive, zero change to any existing grading's byte
layout or cost) as real, reusable AD infrastructure and a documented partial result.
`LogdetGradientCandidate::OccasionBlockDirectionalContraction` is wired in as an **opt-in, non-default**
candidate — `OccasionClosureSettings::default()` is unchanged (`CentralFiniteDifference`) — so a
caller who wants to experiment with it (e.g., on a cohort where the omega/pi columns dominate
`theta_dim` and the fixed/residual columns this candidate accelerates are the minority, or who
wants to measure it end-to-end including the trace step above) can, without it being recommended
for production fitting. `validation/iov_fitting`'s inner-treatment sweep was **not** re-run to add
an arm for this candidate, per its own decision gate: that step is for when a candidate has cleared
the cost bar, and this one hasn't. Research Question A stays open; the next attempt's two honest
leads are the trace-step cost above and `DerivativeScope::Truncated`-style truncation at the
seed/pass level (round 1's "Path A", set aside in favor of the grading-level approach here) as an
alternative that might avoid paying for the still-dense `d1`/`d2` tensors at the full latent width.

`generic_ode` support remains out of scope, for the same reason round 1 left it out (issue #129's
still-open adjoint-style directional differentiation research).

## Reproducing

```sh
cargo run -p mantra-fit --release --example occasion_logdet_backend_spike
```

Prints both rounds' correctness checks and the extended K-sweep (round 1 up to K = 60, round 2 and
FD through K = 181). Not part of `just validation` (exploratory spike, not a scientific-invariant
gate).
