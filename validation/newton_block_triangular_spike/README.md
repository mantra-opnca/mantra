# Newton block-lower-triangular structure spike (issue #130)

## Question

`generic_ode`'s 2nd/3rd/4th-order sensitivities integrate an augmented state (a
`SecondOrderDual`/`HigherOrderDual` tensor packed per compartment) through diffsol's plain
implicit `bdf`/`esdirk34` stepper. The Newton corrector's Jacobian is supplied as
**block-diagonal**: one independent `n_compartments x n_compartments` block per sensitivity
"slot" (value, each gradient component, each Hessian/3rd/4th-order entry), and, as
`crates/mantra-engine/src/ode.rs`'s doc comments document, *every one of those blocks is the
identical matrix* `f_y`, evaluated at the same primal point regardless of slot. By Faà di Bruno,
the *true* augmented Jacobian is block **lower-triangular**: slot α's RHS depends on every slot β
whose multi-index is a sub-multiset of α's. The approximation is legitimate for Newton
*convergence rate*, never *root correctness* (the residual driving convergence is always the
exact nonlinear RHS).

Issue #130 (`type:research`, `gen:G1`) asked: does exploiting the true structure buy a measurable
win, is it feasible given diffsol's direct-solve-only hooks, and does it substitute for sibling
issue #165's matrix-free/Krylov candidates (`gen:X`)? No solver-behavior change ships without
matched fixtures and a demonstrated win; a negative result is a valid outcome.

## Decision and status

- **Shipped (Phase 1): shared-factorization Newton solve.** `SharedBlockLU` is the solver at all
  12 `bdf`/`esdirk34` × {second-order, directional, higher-order} × {segment, run} call sites. It
  is a several-fold win on the dense (second-order/directional) paths once `n_compartments > 1`
  and a root-unchanged no-op everywhere else ([Phase 1's isolated effect](#phase-1s-isolated-effect-mammillary_carrier-linear-kinetics-version-n3-dim7)).
  Issue #130 closed with it (`ddc00aa0`).
- **Not a net win (Phase 2): finite-difference block-lower-triangular coupling (second-order
  only).** The mechanism is real (Newton iterations drop), but computing the coupling terms by
  restricted finite differencing costs more than it saves at the scales tested, even after
  caching ([Phase 2's isolated effect](#phase-2s-isolated-effect-mammillary_carrier-nonlinear-mm-elimination-version-n3-dim11)).
  It is nonetheless wired into the second-order `bdf`/`esdirk34` call sites: `ode.rs` hands
  `second_order_coupling_dependencies` to `SharedBlockLayoutGuard` in
  `solve_ode_segment_second_order`/`solve_ode_run_second_order`, so the shipped-state snapshot
  below runs with it. Not extended without a specific new idea for cutting its per-slot FD cost
  (analytic coupling derivation, or resolving the coloring interaction below).
- **Higher-order path: exact Newton matrix shipped by another route (issue #270).** See
  [The higher-order path (issue #270)](#the-higher-order-path-issue-270).
- **#165** (matrix-free/Krylov, `gen:X`) is not substituted: its large-`n` regime is beyond these
  fixtures (`n` up to 3).

## Method

**Phase 1: shared-factorization solver.** `crates/mantra-engine/src/shared_block_solver.rs`'s
`SharedBlockLU` is a custom `diffsol_la::LinearSolver` that extracts the one shared `n x n` `f_y`
block from the assembled block-diagonal matrix, factors it once, and services every slot via
cached back-substitution, instead of diffsol factoring the whole
`n_compartments*chunk_len`-square matrix per Newton iterate. It solves the *identical* linear
system the stock `NalgebraLU`/`FaerSparseLU` would (same assembled matrix, same equations); only
the factorization path changes. It is wired into every `bdf`/`esdirk34` call site via a
thread-local `SharedBlockLayoutGuard` (`diffsol_la::LinearSolver: Default` gives diffsol no other
way to pass per-problem configuration when it constructs the solver).

**Phase 2: block-lower-triangular coupling (second-order only).** The `jac` closure in
`solve_ode_segment_second_order`/`solve_ode_run_second_order` also probes the off-diagonal
`(alpha, beta)` blocks via restricted finite differencing of the *exact* nonlinear augmented `rhs`
(the same function the residual uses), for exactly the sub-multiset pairs
`second_order_coupling_affected`/`second_order_coupling_dependencies` name (value → every
higher-order slot; each gradient component → the Hessian slots touching it). `SharedBlockLU`
solves the resulting block-lower-triangular system via block forward substitution: slots solved in
increasing packed-slot order (increasing derivative order, by the packing convention), each slot's
right-hand side corrected by `-C_{alpha,beta} * delta_beta` for every already-solved dependency
before back-substituting against the same once-factored diagonal block. This is exact linear
algebra; no Krylov solver is needed or used.

**Fixtures.** `linear_twin`/`mm_stiff`/`wide_carrier` are issue #137's fixtures, reused verbatim.
All three have exactly **one compartment**, the wrong regime to test Phase 1: with
`n_compartments = 1` the "shared block" is a 1x1 scalar, trivial to factor either way.
`mammillary_carrier` is a three-compartment mammillary system (Central + 2 peripherals) that gives
`n_compartments > 1` a fixture. The checked-in version uses nonlinear Michaelis-Menten elimination
from Central (linear distribution to/from the peripherals) so that `f_yy != 0`: Phase 2's
off-diagonal terms are proportional to `f_yy`, which is identically zero for a linear ODE, and a
linear-kinetics version measured them as numerically zero.

No new independent oracle was built for any fixture, following `generic_ode_solver_comparison`'s
precedent for this fixture family: `bdf` is the repository's validated default, and every other
method/order pair is compared to `bdf`'s own second-order prediction at the same fixture (see
[Scope limits](#scope-limits)).

Harness: `crates/mantra-fit/examples/newton_block_triangular_spike.rs`. Raw report:
`reports/newton_block_triangular_spike.json`. Verification:
`validation/scripts/verify_newton_block_triangular_spike.py`.

The Phase 1 and Phase 2 before/after tables below were measured once, at `ddc00aa0`, by comparing
the tree against the pre-Phase-1 and pre-Phase-2 code, which no longer exists in the tree by
design; no report holds them and the checked-in harness does not reproduce them. The harness
reproduces the shipped-state snapshot as an ongoing regression check.

## Evidence

### Phase 1's isolated effect (`mammillary_carrier`, linear-kinetics version, n=3, dim=7)

Measured once at `ddc00aa0`, not regenerated; producer change pending:

| method | order | pre-Phase-1 | Phase 1 only | speedup | steps/Newton-iters |
|---|---|---:|---:|---:|---|
| bdf | second_order | 96.60ms | 11.68ms | **8.3x** | identical (290/332) |
| esdirk34 | second_order | 399.73ms | 97.18ms | **4.1x** | identical (626/4425) |
| bdf | higher_order | 773.76ms | 771.48ms | 1.00x | identical (357/404) |
| esdirk34 | higher_order | 11362.69ms | 11494.68ms | 0.99x | identical (851/6400) |

Newton-iteration and step counts are bit-identical before/after in every case: Phase 1 changes
*cost*, never the equations solved. The dense (second-order) path shows a large win once
`n_compartments > 1`; the sparse (higher-order, `FaerSparseLU`) path shows none, at any `n`,
because a sparse solver already skips the block-diagonal's structural zeros. The remaining
"redundant re-factorization of `chunk_len` identical blocks" is only a constant-factor saving
there, and at higher order the dominant wall-time cost is RHS/Jacobian tape evaluation, not the
linear solve.

The three n=1 fixtures (`linear_twin`/`mm_stiff`/`wide_carrier`) show no measurable Phase 1 win
at any order (ratios within run-to-run noise; measured once at `ddc00aa0`, not regenerated; producer change
pending), as expected for a 1x1 shared block.

### Phase 2's isolated effect (`mammillary_carrier`, nonlinear MM-elimination version, n=3, dim=11)

Measured once at `ddc00aa0`, not regenerated; producer change pending:

| method | Phase 1 only | Phase 1+2 (no cache) | Phase 1+2 (cached) | Newton iters |
|---|---:|---:|---:|---|
| bdf | 13.27ms | 37.93ms (2.9x) | **27.43ms (2.1x)** | 263 → **252** (−4%) |
| esdirk34 | 94.80ms | 218.75ms (2.3x) | **198.15ms (2.1x)** | 3424 → **2495** (−27%) |

Exploiting the true coupling cuts Newton iterations, most for `esdirk34`, but computing the
coupling terms by restricted finite differencing of the real nonlinear `rhs` (one extra full RHS
evaluation per coupling-bearing slot per `jac()` call) costs more than the iterations it saves.
Caching the baseline `rhs(x)` evaluation across the many `jac()` calls diffsol makes per
linearisation point improves on the uncached probe, not enough to flip the sign (both in the
table above). The checked-in report is a later run of the cached Phase 1+2 configuration, the one
the tree ships:

<!-- phase2-shipped:start -->
`mammillary_carrier` at second order: `bdf` 26.09ms and 252 Newton iterations; `esdirk34` 190.80ms and 2495 Newton iterations (median wall time; the snapshot below has every fixture).
<!-- phase2-shipped:end -->

The existing closed-form/finite-difference oracle suite
(`ode::tests::generic_ode_joint_second_order_hessian_matches_analytical_kernel_at_fixed_point`,
`ode::tests::generic_ode_eta_hessian_matches_closed_form_and_finite_difference`, and the rest of
that module's second-order oracles) passes unchanged.

### Shipped-state snapshot (all four fixtures, `bdf`/`esdirk34` × second/higher order)

See `reports/newton_block_triangular_spike.json` for the full machine-readable report; summary:

<!-- snapshot:start -->
| fixture | order | bdf steps/iters | esdirk34 steps/iters | esdirk34 pred diff vs bdf |
|---|---|---|---|---:|
| linear_twin (n=1) | second_order | 201/206 | 352/1338 | 1.3e-6 |
| linear_twin (n=1) | higher_order | 235/264 | 544/4894 | 3.9e-7 |
| mm_stiff (n=1) | second_order | 809/996 | 1394/8276 | 1.5e-8 |
| mm_stiff (n=1) | higher_order | 1366/1677 | 3297/21300 | 6.7e-8 |
| wide_carrier (n=1) | second_order | 185/199 | 332/1299 | 1.2e-6 |
| wide_carrier (n=1) | higher_order | 240/278 | 589/5123 | 3.3e-7 |
| mammillary_carrier (n=3) | second_order | 234/252 | 418/2495 | 2.3e-6 |
| mammillary_carrier (n=3) | higher_order | 271/314 | 546/4323 | 9.9e-7 |

Every run's largest prediction difference from `bdf`'s own second-order prediction at the same fixture lies between 1.5e-8 and 2.3e-6 (`bdf` higher-order included; `prediction_max_abs_diff_vs_bdf_second_order`).
<!-- snapshot:end -->

## Decision gate

1. **Does reusing the block-lower-triangular structure measurably improve Newton convergence
   (fewer iterations) or step acceptance rate, without changing the converged root?** Partial
   yes. The root is unchanged everywhere (bit-identical telemetry for Phase 1; predictions
   consistent with `bdf` for Phase 2, within the band the snapshot reports). Newton iterations
   drop with the true coupling (on the one fixture where it was tested), confirming the
   mechanism, but the finite-difference implementation of that coupling costs more than it saves,
   so there is **no net wall-time win from Phase 2 as implemented**. Phase 1 (the
   shared-factorization half of the structure argument) *is* an unconditional several-fold win for
   the dense (second-order/directional) paths once `n_compartments > 1`, and a safe no-op
   everywhere else (both from the one-off before/after tables above).

2. **Is a shared factorization/preconditioner across sensitivity blocks feasible given diffsol's
   direct-solve-only integration points, or does it require bypassing diffsol's linear-solve
   hook?** Yes, cleanly. `diffsol_la::LinearSolver<M>` is a plain trait
   (`set_sparsity`/`set_linearisation`/`solve_in_place`) that diffsol's own
   `problem.bdf::<LS>()`/`esdirk34::<LS>()` accept via blanket impl with zero diffsol
   modification (confirmed against the diffsol/diffsol-la source, and by `rodas4.rs`'s
   `FixedLinearOp` precedent for the same pattern). Forward substitution (Phase 2) needs no Krylov
   solver: the block-lower-triangular structure is exact, solvable directly once the diagonal
   block is factored.

3. **Does this fully substitute for #165's matrix-free candidates at current MANTRA model scales,
   or only delay the need for them?** No, for the higher-order (sparse) path: that path's
   bottleneck is RHS/Jacobian tape-evaluation cost, not the linear solve (Phase 1 shows zero win
   there at any tested `n`), so neither phase touches it. For the dense second-order/directional
   paths, Phase 1 is a large win at multi-compartment scale and reduces (does not eliminate) the
   pressure for a matrix-free approach there. #165's premise (large-`n`/hyperdimensional state,
   `gen:X`) remains a distinct regime these fixtures (`n` up to 3) do not reach.

## The higher-order path (issue #270)

The third- and fourth-order solves have the exact Newton matrix, by a route other than Phase 2's.
The higher-order path this spike left unexplored stopped fits of stiff models: on
target-mediated disposition with fast binding, the block-diagonal iteration fails at every step
size the error test would allow, and the fourth-order pass exceeded its step budget.

- **When.** A solve keeps the block-diagonal matrix until its Newton iteration first fails, and
  is solved on the exact matrix for the rest of that solve. No flag.
- **How.** Not finite-difference coupling blocks in the matrix diffsol assembles (Phase 2). The
  packed system's linearisation is `(I - c J)` in jet arithmetic, with `J` an `n x n` matrix of
  jets differenced once per compartment from the packed right-hand side; it is factored by the
  Rosenbrock stepper's jet LU (`ode.rs` `JetNewton`, `shared_block_solver.rs` `ExactNewton`).
- **What it costs where it is not needed.** Nothing measurable on the fourth-order pass of
  fixtures that are not stiff; always solving on the exact matrix costs more, which is why it is
  not the rule.
- **The directional solves stay block-diagonal**, measured and not assumed: on the same stiff
  subjects their Newton retries do not grow with stiffness. What their matrix leaves out is one
  level deep.

The measurements, the tests and their controls are in
[`validation/execution/README.md`, "The stiff fixtures, and the designs they replaced"](../execution/README.md#the-stiff-fixtures-and-the-designs-they-replaced).

## Scope limits

- **Phase 2 is implemented for `solve_ode_segment_second_order`/`solve_ode_run_second_order`
  only.** `solve_ode_segment_directional`/`_run_directional` have no sub-order coupling to add
  (order ≤ 1, whose only proper sub-multiset is the value slot with a trivial, already-exact
  primal dependency). `solve_ode_segment_higher_order`/`_run_higher_order` (the sparse,
  canonical-tuple `SymmetricIndex`-packed 3rd/4th-order path) were not attempted for Phase 2:
  Phase 1 shows that path's bottleneck is tape evaluation, not the linear solve, so Phase 2's
  added FD-probe cost would very likely repeat the second-order finding (mechanism works, cost
  does not) with materially higher implementation complexity (canonical multi-index sub-multiset
  combinatorics vs. second-order's dense-Hessian layout). Issue #270 later gave that path its
  exact matrix by the jet-LU route above.
- **No independent oracle for any fixture.** All four are validated by `bdf`-baseline agreement
  only, following `generic_ode_solver_comparison`'s precedent for this fixture family.
  `mantra_reference::ode`'s matrix-exponential oracle could validate `linear_twin`/`wide_carrier`
  exactly (both are linear); it is not wired up, since the decision-gate questions are about
  cost/iteration count, not root correctness, and the `ode::tests` suite independently validates
  second-order correctness via closed-form/finite-difference oracles.
- **The analytic (non-FD) coupling derivation was not attempted.** Deriving Faà-di-Bruno
  coefficients directly from `compose_scalar_owned`/`leibniz_sum` (`mantra-model`'s
  `higher_order_dual.rs`) instead of finite-differencing the real RHS is open-ended nested-AD work,
  disproportionate to a G1 spike. Whether it would change Phase 2's cost/benefit balance is
  unknown: FD's per-slot cost (one extra full RHS evaluation) is not obviously worse than an
  analytic coupling tensor's assembly cost, and there is no evidence either way.
- **Coloring/sparsity-detection interaction is not directly measured.** Adding off-diagonal
  entries to the matrix diffsol assembles plausibly forces a less favorable column coloring
  during assembly (more columns share output rows), which would compound the per-probe FD cost.
  That effect is not isolated from the FD-probe cost itself; either or both may be responsible for
  Phase 2's wall-time regression.
- **No separate production-dispatch issue was filed for Phase 1.** Phase 1 is already the
  default at every `bdf`/`esdirk34` call site; a narrower issue to track its before/after
  benchmark was left to the owner's discretion.

## Regenerating

```sh
just newton-block-triangular-spike
```

runs

```sh
cargo run --release -p mantra-fit --example newton_block_triangular_spike
python3 validation/scripts/verify_newton_block_triangular_spike.py
```

and the snapshot table and the shipped-state paragraph are rendered from the report by
`python3 validation/scripts/render_newton_block_triangular_spike.py` (`--check` fails when the page
is out of date).

On demand: an exploratory investigation, not a correctness/scientific-invariant gate, and not
part of `just validation`.

## History

- 2026-09-14 (`ddc00aa0`, closes #130): Phase 1 shared-factorization solve shipped at every
  `bdf`/`esdirk34` call site; Phase 2 FD coupling measured and rejected; higher-order Phase 2 not
  attempted.
- 2026-10-08 (`2d50376d`, `cecf54f2`, issue #270): the third- and fourth-order solves switch to
  the exact jet-LU Newton matrix after a first Newton failure; directional solves stay
  block-diagonal. Evidence in `validation/execution/README.md` section 12.
