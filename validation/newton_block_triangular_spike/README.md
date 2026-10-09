# Newton block-lower-triangular structure spike (issue #130)

## Context

`generic_ode`'s 2nd/3rd/4th-order sensitivities integrate an augmented state (a
`SecondOrderDual`/`HigherOrderDual` tensor packed per compartment) through diffsol's plain
implicit `bdf`/`esdirk34` stepper. The Newton corrector's Jacobian is supplied as
**block-diagonal**: one independent `n_compartments x n_compartments` block per sensitivity
"slot" (value, each gradient component, each Hessian/3rd/4th-order entry) — and, as
`crates/mantra-engine/src/ode.rs`'s own doc comments already documented before this session,
*every one of those blocks is the identical matrix* `f_y`, evaluated at the same primal point
regardless of slot. By Faà di Bruno, the *true* augmented Jacobian is block **lower-triangular**:
slot α's RHS genuinely depends on every slot β whose multi-index is a sub-multiset of α's. The
code already argued this approximation is legitimate for Newton *convergence rate*, never *root
correctness* (the residual driving convergence is always the exact nonlinear RHS).

Issue #130 asked, as a `type:research`/`gen:G1` decision-gate spike: does exploiting the true
structure buy a measurable win, is it feasible given diffsol's direct-solve-only hooks, and does
it substitute for sibling issue #165's matrix-free/Krylov candidates (`gen:X`)? Per the issue and
CLAUDE.md's roadmap hygiene, no solver-behavior change ships without matched fixtures + a
demonstrated win — a negative result is a valid, completed outcome.

**This session shipped Phase 1 as a production change** (all 12 `bdf`/`esdirk34` ×
{second-order, directional, higher-order} × {segment, run} call sites) and **implemented Phase 2
as a documented negative-leaning research result** (second-order only): the mechanism is real —
Newton iterations measurably drop — but the finite-difference-based way of computing the coupling
terms costs more than it saves at the problem scales tested, even after one optimization pass.

## Method

**Phase 1 — shared-factorization solver.** `crates/mantra-engine/src/shared_block_solver.rs`'s
`SharedBlockLU` is a custom `diffsol_la::LinearSolver` that extracts the one shared `n x n` `f_y`
block from the assembled block-diagonal matrix, factors it once, and services every slot via
cached back-substitution — instead of diffsol factoring the whole
`n_compartments*chunk_len`-square matrix per Newton iterate. It solves the *identical* linear
system the stock `NalgebraLU`/`FaerSparseLU` would (same assembled matrix, same equations) — only
the factorization path changes. Wired into every `bdf`/`esdirk34` call site via a thread-local
`SharedBlockLayoutGuard` (`diffsol_la::LinearSolver: Default` gives diffsol no other way to pass
per-problem configuration when it constructs the solver).

**Phase 2 — block-lower-triangular coupling (second-order only).** `ode.rs`'s `jac` closure in
`solve_ode_segment_second_order`/`solve_ode_run_second_order` now also probes the off-diagonal
`(alpha, beta)` blocks via restricted finite differencing of the *exact* nonlinear augmented `rhs`
(never an approximation — the same function the residual uses), for exactly the sub-multiset pairs
`second_order_coupling_affected`/`second_order_coupling_dependencies` name (value → every
higher-order slot; each gradient component → the Hessian slots touching it). `SharedBlockLU`
solves the resulting genuinely block-lower-triangular system via block forward substitution: slots
solved in increasing packed-slot order (already increasing derivative order, by the packing
convention), each slot's right-hand side corrected by `-C_{alpha,beta} * delta_beta` for every
already-solved dependency before back-substituting against the same shared, once-factored
diagonal block. This is exact linear algebra, not iterative — no Krylov solver is needed or used.

**Fixtures.** `linear_twin`/`mm_stiff`/`wide_carrier` are issue #137's own fixtures, reused
verbatim — but all three use exactly **one compartment**, discovered mid-session to be the wrong
regime to test Phase 1's premise: with `n_compartments = 1` the "shared block" is a 1x1 scalar,
trivial to factor either way, so nothing distinguishes the two factorization paths. `mammillary_carrier`
(new, this spike) is a three-compartment mammillary system (Central + 2 peripherals) added
specifically to give `n_compartments > 1` a fixture to be measured on. Its first version used
purely linear kinetics; **that version measured Phase 2's coupling terms as numerically zero**,
confirmed directly (`f_yy` is identically zero for a linear ODE, and Phase 2's off-diagonal terms
are proportional to it) — expected, not a bug, but the wrong fixture to test Phase 2 with. The
checked-in fixture uses nonlinear Michaelis-Menten elimination from Central (linear distribution
to/from the peripherals) specifically so `f_yy != 0`.

No new independent oracle was built for any fixture, matching `generic_ode_solver_comparison`'s
own precedent for this exact fixture family: `bdf` is this repository's existing validated
default, and every other method/order pair is compared to `bdf`'s own second-order prediction at
the same fixture (see "Scope limits").

Harness: `crates/mantra-fit/examples/newton_block_triangular_spike.rs`. Raw report:
`reports/newton_block_triangular_spike.json`. Verification:
`validation/scripts/verify_newton_block_triangular_spike.py`. The before/after tables below
(Phase 1's and Phase 2's incremental effect) were produced interactively during this session by
comparing the current tree against `git stash`-ed pre-Phase-1/pre-Phase-2 states — that specific
comparison is not reproducible from the checked-in harness alone (the "before" code no longer
exists in the tree by design); the harness instead reproduces the *current* shipped numbers as an
ongoing regression snapshot.

## Results

### Phase 1's isolated effect (`mammillary_carrier`, linear-kinetics version, n=3, dim=7)

| method | order | pre-Phase-1 | Phase 1 only | speedup | steps/Newton-iters |
|---|---|---:|---:|---:|---|
| bdf | second_order | 96.60ms | 11.68ms | **8.3x** | identical (290/332) |
| esdirk34 | second_order | 399.73ms | 97.18ms | **4.1x** | identical (626/4425) |
| bdf | higher_order | 773.76ms | 771.48ms | 1.00x | identical (357/404) |
| esdirk34 | higher_order | 11362.69ms | 11494.68ms | 0.99x | identical (851/6400) |

Newton-iteration and step counts are bit-identical before/after in every case — Phase 1 changes
*cost*, never the equations solved. The dense (second-order) path shows a real, large win once
`n_compartments > 1`; the sparse (higher-order, `FaerSparseLU`) path shows none, at any `n`, because
a sparse solver already skips the block-diagonal's structural zeros — the remaining
"redundant re-factorization of `chunk_len` identical blocks" is only a constant-factor saving
there, and at higher order the dominant wall-time cost is RHS/Jacobian tape evaluation, not the
linear solve.

The three n=1 fixtures (`linear_twin`/`mm_stiff`/`wide_carrier`) show no measurable Phase 1
win at any order (ratios cluster at 0.9x-1.4x, noise) — expected, since at `n_compartments = 1`
the shared block is a 1x1 scalar.

### Phase 2's isolated effect (`mammillary_carrier`, nonlinear MM-elimination version, n=3, dim=11)

| method | Phase 1 only | Phase 1+2 (no cache) | Phase 1+2 (cached) | Newton iters |
|---|---:|---:|---:|---|
| bdf | 13.27ms | 37.93ms (2.9x) | **27.43ms (2.1x)** | 263 → **252** (−4%) |
| esdirk34 | 94.80ms | 218.75ms (2.3x) | **198.15ms (2.1x)** | 3424 → **2495** (−27%) |

This is the spike's central finding: **the mechanism works** — exploiting the true coupling
measurably cuts Newton iterations, by up to 27% for `esdirk34` — but the way this session computed
those coupling terms (restricted finite differencing of the real nonlinear `rhs`, one extra full
RHS evaluation per coupling-bearing slot per `jac()` call) costs more than the iterations it saves,
even after caching the baseline `rhs(x)` evaluation across the many `jac()` calls diffsol makes per
linearisation point (a real, measured 10-28% improvement, not enough to flip the sign). Predictions
stayed consistent with the `bdf` baseline throughout (~1e-6 to 1e-9, see the full report), and the
existing closed-form/finite-difference oracle test suite (`ode::tests::generic_ode_joint_second_order_hessian_matches_analytical_kernel_at_fixed_point`,
`ode::tests::generic_ode_eta_hessian_matches_closed_form_and_finite_difference`, and 21 others)
passed unchanged throughout every step of this investigation.

### Current shipped-state snapshot (all four fixtures, `bdf`/`esdirk34` × second/higher order)

See `reports/newton_block_triangular_spike.json` for the full machine-readable report; summary:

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

## Decision gate

1. **Does reusing the block-lower-triangular structure measurably improve Newton convergence
   (fewer iterations) or step acceptance rate, without changing the converged root?** Partial
   yes. The root is unchanged everywhere (bit-identical telemetry for Phase 1; predictions
   consistent with `bdf` to 1e-6-1e-9 for Phase 2). Newton iterations do measurably drop with the
   true coupling (up to 27% on the one fixture where it was tested), confirming the theoretical
   mechanism — but this session's finite-difference implementation of that coupling costs more
   than it saves, so there is **no net wall-time win from Phase 2 as implemented**. Phase 1 (the
   shared-factorization half of the structure argument) *is* a clear, unconditional win — 4-8x —
   for the dense (second-order/directional) paths once `n_compartments > 1`, and a safe no-op
   everywhere else.

2. **Is a shared factorization/preconditioner across sensitivity blocks feasible given diffsol's
   direct-solve-only integration points, or does it require bypassing diffsol's linear-solve
   hook?** Yes, cleanly. `diffsol_la::LinearSolver<M>` is a plain trait
   (`set_sparsity`/`set_linearisation`/`solve_in_place`) that diffsol's own
   `problem.bdf::<LS>()`/`esdirk34::<LS>()` accept via blanket impl with zero diffsol
   modification — confirmed by reading the diffsol/diffsol-la source directly this session, and
   by `rodas4.rs`'s pre-existing `FixedLinearOp` precedent for the same pattern. Forward
   substitution (Phase 2) needed no Krylov solver — the block-lower-triangular structure is exact,
   solvable directly once the diagonal block is factored.

3. **Does this fully substitute for #165's matrix-free candidates at current MANTRA model scales,
   or only delay the need for them?** No, for the higher-order (sparse) path specifically — that
   path's bottleneck is RHS/Jacobian tape-evaluation cost, not the linear solve (Phase 1 showed
   zero win there at any tested `n`), so neither phase of this issue touches the actual
   bottleneck for higher order. For the dense second-order/directional paths, Phase 1 alone is
   a genuine, large win at multi-compartment scale and reduces (does not eliminate) the pressure
   for a matrix-free approach there. #165's premise (large-`n`/hyperdimensional-state, `gen:X`)
   remains a distinct regime this spike's fixtures (`n` up to 3) don't reach.

## Scope limits

- **Phase 2 implemented for `solve_ode_segment_second_order`/`solve_ode_run_second_order` only.**
  `solve_ode_segment_directional`/`_run_directional` have no sub-order coupling to add (order ≤ 1,
  whose only proper sub-multiset is the value slot with a trivial, already-exact primal
  dependency). `solve_ode_segment_higher_order`/`_run_higher_order` (the sparse, canonical-tuple
  `SymmetricIndex`-packed 3rd/4th-order path) were not attempted: Phase 1 already showed that
  path's bottleneck is tape evaluation, not the linear solve, so Phase 2's added FD-probe cost
  there would very likely repeat this session's second-order finding (mechanism works, cost
  doesn't) with materially higher implementation complexity (canonical multi-index sub-multiset
  combinatorics vs. second-order's simple dense-Hessian layout) for a lower-confidence payoff.
- **No independent oracle for any fixture.** All four are validated by `bdf`-baseline agreement
  only, matching `generic_ode_solver_comparison`'s own precedent for this fixture family.
  `mantra_reference::ode`'s matrix-exponential oracle could validate `linear_twin`/`wide_carrier`
  exactly (both are linear); this was not wired up, since the decision-gate questions this spike
  answers are about cost/iteration-count, not root correctness, and the existing
  `ode::tests` suite already independently validates second-order correctness in general via
  closed-form/finite-difference oracles.
- **The analytic (non-FD) coupling derivation was not attempted.** Deriving Faà-di-Bruno
  coefficients directly from `compose_scalar_owned`/`leibniz_sum` (`mantra-model`'s
  `higher_order_dual.rs`) instead of finite-differencing the real RHS is real, open-ended
  nested-AD work, disproportionate to a G1 spike — flagged as a follow-up, not attempted.
  Whether it would change Phase 2's cost/benefit balance is genuinely unknown; FD's per-slot
  cost (one extra full RHS evaluation) is not obviously worse than an analytic coupling tensor's
  own assembly cost would be, and this session did not have evidence either way.
- **Coloring/sparsity-detection interaction not directly measured.** Adding off-diagonal entries
  to the matrix diffsol assembles plausibly forces a less favorable column-coloring during matrix
  assembly (more columns now share output rows), which would compound the per-probe FD cost this
  README already documents as the dominant cost — this session did not isolate that effect from
  the FD-probe cost itself; either or both may be responsible for Phase 2's measured wall-time
  regression.

## Follow-ups

- **File, or decline to file, a production-dispatch issue for Phase 1's dense-path win.** Phase 1
  is a safe, unconditional win (4-8x, root-unchanged) once `n_compartments > 1`, already shipped
  as the default for `bdf`/`esdirk34` at every second-order/directional/higher-order call site —
  no further action needed unless a narrower production capability issue is wanted to track the
  before/after benchmark for posterity. Left for the user to decide, per this repo's
  side-discovery protocol.
- **Do not pursue Phase 2 further without a specific new idea for cutting its per-slot FD cost**
  (analytic coupling derivation, or resolving the coloring-interaction question above) — the
  mechanism is proven real, but this session's implementation path is a documented dead end at
  current problem scales, not a partially-finished feature.
- **higher-order (sparse) Phase 2 remains unexplored** per the Scope limits above — worth
  revisiting only if a future investigation of that path's tape-evaluation cost (the actual
  bottleneck there, per Phase 1's finding) turns up a cheaper RHS-evaluation strategy first, since
  Phase 2's added cost would otherwise stack on top of an already-dominant cost.

## Update (issue #270, 2026-10-08): the higher-order path, by another route

The third- and fourth-order solves now have the exact Newton matrix, and not by Phase 2's route.
What this spike left unexplored turned out to stop fits of stiff models: on target-mediated
disposition with fast binding, the block-diagonal iteration fails at every step size the error
test would allow, and the fourth-order pass exceeded its step budget.

- **When.** A solve keeps the block-diagonal matrix until its Newton iteration first fails, and
  is solved on the exact matrix for the rest of that solve. No flag.
- **How.** Not finite-difference coupling blocks in the matrix diffsol assembles (Phase 2). The
  packed system's linearisation is `(I - c J)` in jet arithmetic, with `J` an `n x n` matrix of
  jets differenced once per compartment from the packed right-hand side; it is factored by the
  Rosenbrock stepper's jet LU (`ode.rs` `JetNewton`, `shared_block_solver.rs` `ExactNewton`).
- **What it costs where it is not needed.** Nothing measurable. The fourth-order pass of seven
  fixtures that are not stiff takes 0.98 to 1.01 times as long as before. Six return the same
  bits; the seventh met ten Newton failures before and differs at 6e-8. Always exact took 0.85
  to 1.30 times as long, which is why it is not the rule.
- **The directional solves stay block-diagonal**, as this spike left them, and that was measured
  and not assumed: on the same stiff subjects at 1, 8 and 64 times the binding speed they finish
  with 0 to 40 Newton retries in 480 to 1,170 steps and no growth with stiffness. What their
  matrix leaves out is one level deep.

The measurements, the tests and their controls are in `validation/execution/README.md`,
section 12 ("The stiff fixtures, and the designs they replaced").

## Reproducing

```sh
cargo run --release -p mantra-fit --example newton_block_triangular_spike
python3 validation/scripts/verify_newton_block_triangular_spike.py
```

`just newton-block-triangular-spike` runs both. This is an on-demand, exploratory investigation,
not a correctness/scientific-invariant gate — deliberately not part of `just validation`.
