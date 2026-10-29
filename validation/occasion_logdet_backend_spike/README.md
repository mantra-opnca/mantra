# Directional log-determinant backend for occasion closures (issue #52 Gate A, Research Question A; issue #182)

## Question

The occasion-aware population Laplace closure's log-determinant gradient
(`population_occasion_laplace_nll_closure`,
`crates/mantra-information/src/occasion_population_closure.rs`) uses
`LogdetGradientCandidate::CentralFiniteDifference`: `2 * theta_dim` warm mode re-solves per
subject per closure evaluation. `validation/iov_fitting/README.md` §4 names this Gate A's open
problem, Research Question A: the FD candidate is flagged as infeasible at the K = 181 cohort
scale (latent width `q + K*r` = 184), and "a directional third-order jet on the occasion carrier"
is the named replacement. This spike designs, implements and measures two such candidates. The
decision criterion: beat FD by a meaningful margin at K = 181, and stay within FD's own error
tolerance on a real carry-over fixture.

## Decision and status

Every figure on this page is rendered from `reports/occasion_logdet_backend_spike.json`, which the
example binary writes, stamped with the revision it ran at (see [Regenerating](#regenerating)).

- **Production path.** Since issue #257 the default (`OccasionClosureSettings::default()`) is
  `LogdetGradientCandidate::LinearizedModeCentralFiniteDifference`, which differences the
  log-determinant along the mode's linearized path and re-solves no mode. The "FD" every
  measurement below compares against is the re-solving `CentralFiniteDifference`, kept as a
  comparison arm; the default costs less than it, so neither contraction is closer to clearing the
  cost bar than the ratios show.
<!-- status:start -->
- **Candidate 1, exact directional contraction (issue #52): rejected, measured negative.** Correct
  (9.6e-08 relative against an independent FD oracle) but slower than FD from K = 6 on (1.2× to 27.8×), with the
  gap widening in K. Its functions are kept as a documented negative result and template; nothing
  is wired into `LogdetGradientCandidate`, the closure or any fitter.
- **Candidate 2, occasion-block-sparse contraction (issue #182, closed): opt-in, not
  recommended.** Its ratio to FD shrinks with K once past its peak but it is still 1.8× slower than FD at K = 181, so
  the criterion is not cleared. Wired in as the opt-in, non-default
  `LogdetGradientCandidate::OccasionBlockDirectionalContraction`. `validation/iov_fitting`'s
  inner-treatment sweep was not re-run to add an arm for it, per that study's decision gate (an arm
  is added once a candidate clears the cost bar).
<!-- status:end -->
- **Research Question A stays open.** Issues #52 and #182 are closed; the two leads for a next
  attempt are listed under [Open leads](#open-leads).
- **`generic_ode` support** for the occasion-aware directional third-order contraction is not
  built: issue #193 is closed by the measurement in [Issue #193](#issue-193-is-there-a-use-for-a-generic_ode-contraction),
  where the inner mode searches an occasion joint step would save are 12% of a K = 181 iteration.

## Candidate 1: exact directional contraction

**The idea.** Issue #153's `SubjectLaplaceHessianVectorOperator::apply_joint`
(`crates/mantra-information/src/laplace_hessian_vector.rs`,
`validation/laplace_joint_hessian_vector_spike/README.md`) collapses a
`[fixed_log; residual_log]` direction into one trailing AD column under
`GradingPolicy::HessianVector`, and its RQ5 found the log-determinant directional trace "extends
to every joint direction for free." That pattern's *eta*-typed indices stay fully dense
(`O(q^3)`/`O(q^4)`, confirmed by reading
`conditional_nll_joint_hessian_vector_jet`/`apply_action`, not assumed from the doc comment). At
the occasion carrier's `q_full = q + K*r = 184`, reproducing that pattern verbatim would
reproduce the FD candidate's infeasibility, relocated into one enormous tensor.

Candidate 1 collapses **both** pieces of the direction, the theta coordinate `e_c` *and* its known
latent sensitivity `u = d(x_hat)/d(theta_c)` (the occasion closure's existing
`latent_theta_sensitivity`, from its implicit-function-theorem step, no new Newton work), into
**one** trailing AD column, while keeping the *two Hessian-matrix indices* `k, l` as ordinary,
individually-seeded latent coordinates. The intended result is `D_w[H_xx][k][l] = d3[[k, l, w]]`,
an `O(n_latent^2)`-sized output from one seeded pass, replacing both the FD candidate's re-solves
and issue #153's dense-in-eta tensor.

**What is implemented** (additive; no existing path changed):

- `mantra_model::ExecutableModelPlan::joint_higher_order_seeds_with_kappa` /
  `joint_higher_order_individual_values_with_kappa_seeded` (`crates/mantra-model/src/lib.rs`): the
  occasion-aware sibling of `joint_higher_order_seeds`/`..._seeded`, seeding one occasion group's
  local `[fixed_log; eta; kappa_local(; w)]` `HigherOrderDual`, with a `latent_direction` argument
  that seeds *each* eta/kappa coordinate with the same trailing column `w`. Eta and kappa have
  trivial (identity) charts, so this needs only `d1[p+index] = 1.0; d1[w] += latent_direction[index]`,
  no `seeded_coordinate_through_order` machinery.
- `mantra_engine::occasion_execution::occasion_aware_directed_third_order_pass` (private) and
  `conditional_nll_occasion_aware_directional_third_order_contraction` (`pub`, analytical kernel
  only, `generic_ode` explicitly rejected): the occasion-aware sensitivity pass and its
  `record_nll_dual`/`widen_structural`-based accumulation into the full joint `HigherOrderDual`,
  mirroring `conditional_nll_occasion_aware_joint_gradient_hessian`'s Full-derivative-scope loop
  and `conditional_nll_joint_hessian_vector_jet`'s accumulation pattern respectively. Their doc
  comments state that they are a negative result and point here.
- `crates/mantra-fit/examples/occasion_logdet_backend_spike.rs`: the correctness and cost checks
  below.

### Correctness

Independent oracle: perturb `theta` along `w_theta` (through `occasion_model_at_theta`) and `x`
along `w_x` by the same `eps`, **holding `x` fixed** at `mode + eps*w_x` rather than re-solving to
a new mode (this isolates the raw third-order contraction from the separate IFT relation that ties
`w_x` to `w_theta` at a true mode), and central-difference the joint Hessian's latent block from
`conditional_nll_occasion_aware_joint_gradient_hessian`. For a `w_theta` restricted to
`[fixed_log]` coordinates the closed-form prior contribution to `H_xx` is exactly constant along
the perturbation, so the whole Hessian's FD oracle equals the data term's FD oracle with nothing
to subtract.

<!-- correctness-exact:start -->
On the `one_compartment_oral_iov_formulation` fixture (K = 2, `n_x` = 5):

```
max|D_w - FD| = 1.501e-04, max|FD| = 1.566e+03, relative = 9.585e-08
```
<!-- correctness-exact:end -->

Well within the FD step's own truncation floor: the mechanism is mathematically sound.

### Cost

One
`conditional_nll_occasion_aware_directional_third_order_contraction` call (one theta
coordinate's worth of the population closure's log-det gradient) against one pair of warm mode
re-solves (the FD candidate's unit of work, `2 * theta_dim` of these per subject), on synthetic
every-dose-occasion subjects sharing the fixture's model (`p=3`), graduated `K`:

<!-- cost-exact:start -->
| K | n_latent | directional / call | FD (2 re-solves) / call | ratio (directional ÷ FD) |
|---|---|---:|---:|---:|
| 2 | 5 | 0.18 ms | 1.20 ms | 0.2× |
| 6 | 9 | 1.25 ms | 1.04 ms | 1.2× |
| 24 | 27 | 36.0 ms | 2.93 ms | 12.3× |
| 60 | 63 | 881.7 ms | 31.8 ms | 27.8× |

The directional contraction is slower from K = 6 on, **and the gap widens with K**, the
opposite of what Research Question A needs (FD is already known-infeasible at K = 181; this
candidate is worse). No K = 181 run of this candidate is attempted: the trend answers the
question, and a single call at K = 60 takes 881.7 ms.
<!-- cost-exact:end -->

### Why it does not scale

`GradingPolicy::HessianVector`'s "at most 1 theta-typed index" grading (`Grading::gradient`,
`crates/mantra-model/src/higher_order_dual.rs`) treats the trailing direction column `w` as
**eta-typed**, the classification every other latent coordinate gets (issue #153's `t` column is
documented the same way: "one trailing *eta-typed* direction column"). That grading's semantics is
"retain every slot with at most `K` indices drawn from the *theta-typed* set, dense in everything
else"; it cannot express "must include this one *specific* eta-typed column, dense in the rest of
the eta-typed set." Since `w` is eta-typed and the seeding introduces no new theta-typed
coordinate, **every degree-0-in-theta slot `(i,j,k)`, all three indices ranging densely over the
full eta-typed block of `n_latent + 1` columns including `w`, is retained**, not just the slots
that touch `w`. This is the dense-in-eta cost issue #153's `apply_joint` already has, relocated:
collapsing the combined direction into one column buys nothing without a grading that recognizes
`w` as distinguished.

The per-operation constant factor of full `HigherOrderDual` third-order arithmetic (Leibniz-rule
products over every retained slot, at every arithmetic op in the propagation) is also large
enough that the smaller (`p=3`) theta-typed dimension's grading advantage does not recover a win
against FD's much cheaper per-Newton-iteration linear algebra (an `O(n_latent^2)`–`O(n_latent^3)`
dense Cholesky, a small number of iterations per warm re-solve).

A real fix therefore needs a new `Grading` variant (or retention predicate): new AD
infrastructure shared by every consumer of the third/fourth-order tensor machinery
(`laplace_hessian_vector.rs`, `population_conditional_nll_closure.rs`'s jet functions, issue
#129's checkpointed-adjoint work), not a reuse of `HessianVector`, `Hessian` or `Gradient`.
Candidate 2 is that variant.

## Candidate 2: occasion-block-aware grading (issue #182)

### The structure it exploits

Occasion blocks are *conditionally independent given the subject's own eta*, except for real (if
often small) carry-over sensitivity across a switch when the earlier occasion has not fully washed
out (see `occasion_execution.rs`'s `evaluate_subject_occasion_aware_laplace_detailed` and the test
comment on `carrier.hessian[3][4]`). `H_xx` is **block-arrowhead**: dense `q×q` (eta-eta), dense
`q×r` per occasion (eta-kappa), and, up to that carry-over, zero cross-occasion
(`kappa_k`-`kappa_j`, `j != k`). This is the approximation `block_elimination`'s
`DerivativeScope::Truncated{lookahead}` makes and diagnoses one derivative order lower, extended to
a third-order AD grading. A literal "distinguished column `w`, dense in the rest of the eta-typed
set" grading was considered first; the block structure is the more useful concept.

**Candidate 2 is therefore an approximation, not an exact sparsity**, where Candidate 1 is exact
but too slow. `GradingPolicy::OccasionBlockGradient` (`crates/mantra-model/src/tensor.rs`,
`higher_order_dual.rs`) caps theta-typed degree exactly as `HessianVector` does, and additionally
requires every eta-typed entry of a retained slot that falls inside an occasion's own kappa block
to stay within *one* block (shared eta and a trailing direction column are wildcards, compatible
with any block).

`Grading::offset` asserts block uniformity as well as the theta-degree cap, so a cross-block read
panics, matching the "read of a dropped slot panics" contract. Without that assertion a
cross-block read silently aliased onto another slot's storage; the symptom was a discrepancy
against Candidate 1 that stayed *constant* as the occasion gap (washout) grew, which a genuine,
washout-dependent approximation error cannot do. The per-theta-coordinate readout substitutes
`0.0` for a cross-block `(k, l)` pair (the approximation's own semantics) rather than reading it.

Engine primitive:
`conditional_nll_occasion_aware_directional_third_order_contraction_block_sparse`
(`crates/mantra-engine/src/occasion_execution.rs`), a sibling of Candidate 1's function (which is
untouched) sharing the same accumulation loop, parameterized to use the new grading and
`HigherOrderDual::embed_graded` (an `embed` that takes the destination grading explicitly, needed
because a local occasion group's singleton `block_count = 1` layout must widen into the subject's
shared `block_count = K` layout, which `Grading::with_theta_count` alone cannot express).

### Correctness

Same independent oracle as Candidate 1, on the same fixture:

<!-- correctness-block-sparse:start -->
```
max|block_sparse - FD| = 1.501e-04 (relative 9.585e-08)
max|block_sparse - exact (round 1)| = 1.248e-08 (relative 7.969e-12)
```
<!-- correctness-block-sparse:end -->

("exact (round 1)" in the harness output is Candidate 1.) Indistinguishable from the exact
primitive at this small, short-washout scale, as expected. Regression tests in
`mantra-engine::occasion_execution`'s test module:
`block_sparse_contraction_stays_close_to_the_exact_contraction_across_a_switch` checks the same
property on a real cross-occasion switch and measures the gap growing from exactly `0.0` (K = 1,
nothing to drop) to a small but genuine relative gap, and
`block_sparse_contraction_matches_the_exact_contraction_when_there_is_only_one_occasion` covers the
K = 1 case bit for bit.

### Cost

Same methodology as Candidate 1 (synthetic every-dose-occasion subjects, the fixture's model,
graduated K), extended to K = 181; Candidate 1 is measured in the same sweep up to K = 60 and
skipped at K = 181 as infeasible (its trend implies a multi-minute single call). The sweep is one
run, so the Candidate 1 columns here are the ones in the table above.

<!-- cost-sweep:start -->
| K | n_latent | Candidate 1 (exact) / call | Candidate 2 (block-sparse) / call | FD (2 re-solves) / call | Candidate 1 ÷ FD | Candidate 2 ÷ FD |
|---|---|---:|---:|---:|---:|---:|
| 2 | 5 | 0.18 ms | 0.29 ms | 1.20 ms | 0.2× | 0.2× |
| 6 | 9 | 1.25 ms | 1.18 ms | 1.04 ms | 1.2× | 1.1× |
| 24 | 27 | 36.0 ms | 10.2 ms | 2.93 ms | 12.3× | 3.5× |
| 60 | 63 | 881.7 ms | 65.6 ms | 31.8 ms | 27.8× | 2.1× |
| 181 | 184 | *(not measured)* | 1.37 s | 746.5 ms | *(infeasible)* | 1.8× |
<!-- cost-sweep:end -->

The harness prints Candidate 1 as `round1(exact)` and Candidate 2 as `round2(block_sparse)`.

<!-- cost-verdict:start -->
**Measured positive but insufficient.** Candidate 1's ratio diverges (0.2×, 1.2×, 12.3×, 27.8×);
Candidate 2's ratio to FD peaks at K = 24 and *shrinks* as K grows past it (3.5× → 2.1× → 1.8×), trading the
`O((q+Kr)^3)` blowup for something close to linear in `K`. But at K = 181, the cohort scale that
motivates the question, **it is still 1.8× slower than FD**, and the criterion is not cleared.
Two caveats:

- These numbers measure only the raw contraction call, one theta coordinate's worth. The candidate
  as wired into `LogdetGradientCandidate::OccasionBlockDirectionalContraction` additionally needs
  `trace(H_xx^-1 · D_w[H_xx])` per coordinate, an `O(n_latent^2)` `solve_cholesky` pass this
  benchmark does not include and which FD's unit of work (a scalar central difference) never
  needs. The true gap at K = 181 is therefore somewhat worse than 1.8×, not better.
- The ratio's downward trend (3.5× → 2.1× → 1.8× across K = 24/60/181) suggests a
  refined approach *could* cross below 1× at large enough K, but that is an extrapolation, a lead
  and not a claim.
<!-- cost-verdict:end -->

### Disposition

`GradingPolicy::OccasionBlockGradient` and
`conditional_nll_occasion_aware_directional_third_order_contraction_block_sparse` are kept
(validated to the correctness bar above, additive, zero change to any existing grading's byte
layout or cost) as reusable AD infrastructure and a documented partial result.
`LogdetGradientCandidate::OccasionBlockDirectionalContraction` is opt-in, for a caller who wants
to experiment (for example on a cohort where the omega/pi columns dominate `theta_dim` and the
fixed/residual columns this candidate accelerates are the minority, or to measure it end to end
including the trace step), and is not recommended for production fitting.

## Issue #193: is there a use for a `generic_ode` contraction?

Issue #193 asks for the occasion-aware directional third-order contraction on `generic_ode`. The
default fit has no consumer for it: since issue #257 the log-determinant gradient differences
along the mode's linearized path and re-solves nothing, and neither contraction above beats even
the re-solving finite difference on the analytical kernel. Its only possible consumer is an
occasion version of the joint-simultaneous step, which would carry the latent coordinates as
outer variables and so need the log-determinant's gradient with respect to them too, at points
that are not modes. That step saves the inner mode searches and nothing else.

**The rule, written before the measurement.** Build the `generic_ode` contraction and the occasion
joint step only if both hold:

1. the inner mode searches are at least half of an iteration of the K = 181 occasion fit
   (`validation/iov_fitting/README.md` section 5); and
2. on `generic_ode`, the finite-difference latent gradient of the log-determinant costs at least
   three times the exact one, or its relative error at its best step exceeds `1e-4`.

Otherwise #193 is closed with this section as the evidence. Condition 2's cost arm cannot hold by
construction: along one latent direction the finite difference costs two second-order passes and
the exact contraction one third-order pass, which does a second-order pass's work and more, so
the finite difference is never three times dearer. Condition 2 is measured only if condition 1
holds.

<!-- issue-193:start -->
Measured at `41e41baae3` (clean tree) on the K = 181 fixture's starting point, 300 subjects, 14 threads (`cargo run --release -p mantra-fit --example occasion_iteration_cost`).

| step | seconds | inner Newton iterations |
|---|---:|---:|
| cold population evaluation (every mode search from no seed) | 11.2 | 2343 |
| evaluation seeded at its own modes | 1.4 | 300 |
| trial: 1% move, seeded at the modes | 5.3 | 1180 |
| closure (gradient, conditional-term Hessian, log-determinant gradient) | 35.4 |  |
| metric (expected-information blocks) | 28.2 |  |
| **one iteration** (trial + closure + metric) | **69.0** |  |

**Condition 1 does not hold**: the mode searches are 12% of an iteration (`(trial + 2 at_mode) / iteration`). Issue #193 is closed: an occasion joint step would save at most that share of an iteration, and condition 2 is not measured.
<!-- issue-193:end -->

## Open leads

- The trace-step cost above, which the benchmark does not yet include.
- `DerivativeScope::Truncated`-style truncation at the seed/pass level (set aside in favor of the
  grading-level approach), which might avoid paying for the still-dense `d1`/`d2` tensors at the
  full latent width.

## Regenerating

```sh
just occasion-logdet-backend-spike
just on-demand occasion-iteration-cost-k181   # the issue #193 section
```

(`cargo run -q --release -p mantra-fit --example occasion_logdet_backend_spike`.) The example prints
both candidates' correctness checks and the K-sweep to stdout and writes
`reports/occasion_logdet_backend_spike.json`; then

```sh
python3 validation/scripts/render_occasion_logdet_backend_spike.py .
```

renders the figures above from it, and its `--check` fails when the page is not what the report
renders to. The renderer also fails if a rerun contradicts a claim the page makes about the numbers.
Not part of `just validation` (exploratory spike, not a scientific-invariant gate).

## History

- 2026-09-17 (`2cf523c1`, issue #52 Stage 4): Candidate 1 (exact directional contraction)
  designed, validated and measured negative; FD stays the production path.
- 2026-09-17 (`13130357`, issue #182): Candidate 2 (`GradingPolicy::OccasionBlockGradient`) added
  as an opt-in `LogdetGradientCandidate`; still slower than FD at K = 181; the `Grading::offset`
  aliasing bug fixed with it.
- 2026-09-19 (`c6d19a15`): the occasion `generic_ode` third-order rejection points at issue #193.
- 2026-10-04 (`a8c4e51d`, issue #257): the default candidate became
  `LinearizedModeCentralFiniteDifference` (no mode re-solve); the measurements here are unchanged
  and still compare against the re-solving candidate.
