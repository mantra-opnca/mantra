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

Every figure on this page was printed once by the example binary and copied here: Candidate 1's at
`2cf523c1`, Candidate 2's and the K = 181 row at `13130357`. No report holds them and they have not
been regenerated (producer change pending: the example would write
`reports/occasion_logdet_backend_spike.json`); the claims below are the ones those runs support.

- **Production path unchanged.** `LogdetGradientCandidate::CentralFiniteDifference` is the default
  (`OccasionClosureSettings::default()`).
- **Candidate 1, exact directional contraction (issue #52): rejected, measured negative.** Correct
  (9.6e-8 relative against an independent FD oracle) but slower than FD at every K tested, with the
  gap widening in K. Its functions are kept as a documented negative result and template; nothing
  is wired into `LogdetGradientCandidate`, the closure or any fitter.
- **Candidate 2, occasion-block-sparse contraction (issue #182, closed): opt-in, not
  recommended.** Its ratio to FD shrinks with K but it is still 4.2x slower than FD at K = 181, so
  the criterion is not cleared. Wired in as the opt-in, non-default
  `LogdetGradientCandidate::OccasionBlockDirectionalContraction`. `validation/iov_fitting`'s
  inner-treatment sweep was not re-run to add an arm for it, per that study's decision gate (an arm
  is added once a candidate clears the cost bar).
- **Research Question A stays open.** Issues #52 and #182 are closed; the two leads for a next
  attempt are listed under [Open leads](#open-leads).
- **`generic_ode` support** for the occasion-aware directional third-order contraction is not
  attempted (the analytical-kernel result already answers the cost question) and is tracked in
  issue #193 (open).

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

On the `one_compartment_oral_iov_formulation` fixture (K = 2, `n_x` = 5):

```
max|D_w - FD| = 1.501e-4, max|FD| = 1.566e3, relative = 9.585e-8
```

(Measured once at `2cf523c1`, not regenerated; producer change pending.)

Well within the FD step's own truncation floor: the mechanism is mathematically sound.

### Cost

(Measured once at `2cf523c1`, not regenerated; producer change pending.) One
`conditional_nll_occasion_aware_directional_third_order_contraction` call (one theta
coordinate's worth of the population closure's log-det gradient) against one pair of warm mode
re-solves (the FD candidate's unit of work, `2 * theta_dim` of these per subject), on synthetic
every-dose-occasion subjects sharing the fixture's model (`p=3`), graduated `K`:

| K  | n_latent | directional / call | FD (2 re-solves) / call | ratio (directional ÷ FD) |
|----|----------|--------------------:|--------------------------:|---------------------------:|
| 2  | 5        | 1.61 ms             | 0.49 ms                   | 3.3×                       |
| 6  | 9        | 10.4 ms             | 0.81 ms                   | 12.8×                      |
| 24 | 27       | 389.0 ms            | 10.6 ms                   | 36.5×                      |
| 60 | 63       | 9.62 s              | 174.4 ms                  | 55.1×                      |

The directional contraction is slower at every K tested, **and the gap widens with K**, the
opposite of what Research Question A needs (FD is already known-infeasible at K = 181; this
candidate is worse). No K = 181 run of this candidate is attempted: the trend answers the
question, and a single call at K = 60 takes 9.6 seconds.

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
dense Cholesky, ~1–2 iterations per warm re-solve).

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

Same independent oracle as Candidate 1, on the same fixture (K = 2, `n_x` = 5):

```
max|block_sparse - FD| = 1.501e-4 (relative 9.585e-8)
max|block_sparse - exact (round 1)| = 1.248e-8 (relative 7.969e-12)
```

(Measured once at `13130357`, not regenerated; producer change pending.)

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
graduated K), extended to K = 181; Candidate 1 is re-measured in the same sweep up to K = 60 and
skipped at K = 181 as infeasible (its trend implies a multi-minute single call). Timings are a
separate run from Candidate 1's table above, so its column differs from that table at the same K
(measured once at `13130357`, not regenerated; producer change pending).

| K   | n_latent | Candidate 1 (exact) / call | Candidate 2 (block-sparse) / call | FD (2 re-solves) / call | Candidate 1 ÷ FD | Candidate 2 ÷ FD |
|-----|----------|------------------------:|--------------------------------:|---------------------------:|---------------:|---------------:|
| 2   | 5        | 1.13 ms                 | 2.55 ms                         | 0.27 ms                    | 4.3×            | 9.6×            |
| 6   | 9        | 9.75 ms                 | 15.25 ms                        | 0.87 ms                    | 11.3×           | 17.6×           |
| 24  | 27       | 473.7 ms                | 204.0 ms                        | 12.3 ms                    | 38.5×           | 16.6×           |
| 60  | 63       | 11.36 s                 | 1.28 s                          | 186.9 ms                   | 60.8×           | 6.9×            |
| 181 | 184      | *(not measured)*        | 18.53 s                         | 4.43 s                     | *(infeasible)*  | 4.2×            |

The harness prints Candidate 1 as `round1(exact)` and Candidate 2 as `round2(block_sparse)`.

**Measured positive but insufficient.** Candidate 1's ratio diverges (4.3×, 11.3×, 38.5×, 60.8×);
Candidate 2's ratio to FD *shrinks* as K grows past 6 (17.6× → 16.6× → 6.9× → 4.2×), trading the
`O((q+Kr)^3)` blowup for something close to linear in `K`. But at K = 181, the cohort scale that
motivates the question, **it is still 4.2× slower than FD**, and the criterion is not cleared.
Two caveats:

- These numbers measure only the raw contraction call, one theta coordinate's worth. The candidate
  as wired into `LogdetGradientCandidate::OccasionBlockDirectionalContraction` additionally needs
  `trace(H_xx^-1 · D_w[H_xx])` per coordinate, an `O(n_latent^2)` `solve_cholesky` pass this
  benchmark does not include and which FD's unit of work (a scalar central difference) never
  needs. The true gap at K = 181 is therefore somewhat worse than 4.2×, not better.
- The ratio's downward trend (17.6× → 16.6× → 6.9× → 4.2× across K = 6/24/60/181) suggests a
  refined approach *could* cross below 1× at large enough K, but that is an extrapolation, a lead
  and not a claim.

### Disposition

`GradingPolicy::OccasionBlockGradient` and
`conditional_nll_occasion_aware_directional_third_order_contraction_block_sparse` are kept
(validated to the correctness bar above, additive, zero change to any existing grading's byte
layout or cost) as reusable AD infrastructure and a documented partial result.
`LogdetGradientCandidate::OccasionBlockDirectionalContraction` is opt-in, for a caller who wants
to experiment (for example on a cohort where the omega/pi columns dominate `theta_dim` and the
fixed/residual columns this candidate accelerates are the minority, or to measure it end to end
including the trace step), and is not recommended for production fitting.

## Open leads

- The trace-step cost above, which the benchmark does not yet include.
- `DerivativeScope::Truncated`-style truncation at the seed/pass level (set aside in favor of the
  grading-level approach), which might avoid paying for the still-dense `d1`/`d2` tensors at the
  full latent width.

## Regenerating

There is no `just` recipe. Run:

```sh
cargo run -p mantra-fit --release --example occasion_logdet_backend_spike
```

It prints both candidates' correctness checks and the extended K-sweep (Candidate 1 up to K = 60,
Candidate 2 and FD through K = 181); it writes no JSON report yet, which is why the figures above
carry a "measured once" marker. Not part of `just validation`
(exploratory spike, not a scientific-invariant gate).

## History

- 2026-09-17 (`2cf523c1`, issue #52 Stage 4): Candidate 1 (exact directional contraction)
  designed, validated and measured negative; FD stays the production path.
- 2026-09-17 (`13130357`, issue #182): Candidate 2 (`GradingPolicy::OccasionBlockGradient`) added
  as an opt-in `LogdetGradientCandidate`; 4.2× slower than FD at K = 181; the `Grading::offset`
  aliasing bug fixed with it.
- 2026-09-19 (`c6d19a15`): the occasion `generic_ode` third-order rejection points at issue #193.
