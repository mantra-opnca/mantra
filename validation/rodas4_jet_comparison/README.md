# Jet-valued Rodas4 vs widened-system Rodas4/BDF (issue #145)

## Context

Issue #137 (closed) added an internal, opt-in Rodas4 (linearly-implicit Rosenbrock) solver for
`generic_ode`, with a Jacobian cost of tens of times `bdf`'s at higher order on a
wide-augmented-carrier fixture
([generic_ode_solver_comparison](../generic_ode_solver_comparison/README.md#decision-gate)), because the existing implementation must
forward-difference the *entire widened* `augmented_len x augmented_len` sensitivity system (the
hand-supplied analytic JVP is only block-diagonal-approximate, and Rodas4 has no Newton corrector
to compensate for that approximation the way `bdf`/`esdirk34` do).

Issue #145 hypothesized that keeping the ODE **state vector at physical-compartment width** — each
entry a jet (`SecondOrderDual`/`HigherOrderDual`) carrying its own value/derivative-tensor
structure, rather than one extra scalar state slot per differentiated coordinate — would avoid
that blowup: the Jacobian needed is then only `n_phys x n_phys`, and the parameter/eta derivative
structure rides along automatically via `DualNumber`'s own chain rule. This directory covers all
three delivered phases: phase 1 (the prototype, `second_order`/`higher_order` wiring, the initial
three-fixture benchmark), phase 2 (`first_order` wiring, a wider benchmark matrix, an
independent-oracle stiff-linear fixture, a tolerance-convergence study, linear-algebra formulation
2, and a population-fit-level demonstration), and phase 3 (production dispatch — see below).

**`bdf` stays the default at every order except `second_order`** (issue #251: `second_order` now defaults to `auto`, `tsit45` with a `bdf` fallback, see `validation/generic_ode_stepper_default/README.md`; `rodas4_jet` is unaffected and remains an explicit opt-in). `GenericOdeSolverMethod::Rodas4Jet` is a
production-**supported opt-in**, not an experimental research-only policy: it's wired in at
`first_order`/`second_order`/`higher_order`, and since issue #425 at `value_only`, where it is the
same stepper on a jet of no derivative (`crates/mantra-engine/src/rodas4_jet.rs`'s module doc).
This directory's measurements predate that order and do not cover it.

## Correctness (run under `just check`, not this directory)

Before any benchmark number below was trusted:

- `crates/mantra-engine/src/rodas4_jet.rs`'s `JetLu` unit tests: factor/solve against a known
  closed-form parameter-dependent linear system (checks both the primal solution and its exact
  derivative), a primal-magnitude-only pivoting property test, and a deliberately singular matrix
  rejected as `OdeSolverFailureKind::SingularStageMatrix`.
- `crates/mantra-engine/src/rodas4_jet_primal.rs`'s `PrimalJetLu2` unit tests: the same closed-form
  cross-check against `JetLu`'s own result (both formulations solving the *identical* system),
  and its own singular-matrix rejection.
- `crates/mantra-engine/src/ode.rs`'s `generic_ode_rodas4_jet_{first,second,higher}_order_matches_
  bdf[_and_rodas4]`: a real compiled `generic_ode` plan run through the full
  `simulate_subject_with_*_sensitivities` path, checking every retained derivative order (value
  through gradient at first order; value through Hessian at second order; value through gradient
  at higher order) against `bdf` and, where applicable, the existing widened-`f64` `rodas4`.
- `crates/mantra-engine/src/ode.rs`'s
  `generic_ode_rodas4_jet_higher_order_converges_to_analytical_kernel_as_tolerance_tightens`: see
  "Tolerance convergence" below.
- `crates/mantra-engine/src/ode.rs`'s
  `generic_ode_rodas4_jet_matches_matrix_exponential_oracle_on_stiff_linear_system`: see
  "Independent oracle" below.

## Method

Ten fixtures across two harnesses. `crates/mantra-fit/examples/rodas4_jet_comparison.rs` sweeps
each of `{bdf, rodas4, rodas4_jet}` at `{second_order, higher_order}` (`value_only`/`first_order`
are not swept here — `rodas4.rs`'s existing widened-`f64` path is already adequate there, issue
#137's own finding: no augmentation blowup to avoid) via a direct
`simulate_subject_with_joint_*_sensitivities` call for one representative subject — a raw-solve
comparison, not a full population fit (population-fit-level evidence is a separate harness, see
"Population-fit cost" below). Every non-`bdf` run is compared to `bdf` at the *same* fixture/order.
Wall time is the median of 5 repeated calls; step/Jacobian/factorization counts come from
`mantra_engine::telemetry`.

| Fixture | Physical dynamics | `n_phys` | Joint dimension | Purpose |
|---|---|---:|---:|---|
| `linear_twin` | Linear one-compartment elimination | 1 | 2 | Control: nothing stiff, nothing wide. |
| `mm_stiff` | Nonlinear Michaelis-Menten, `VMAX/KM = 100`/h effective rate once `C < KM` | 1 | 3 | Genuine local timescale separation. |
| `wide_carrier` | Same linear elimination as `linear_twin` (5 inert extra fixed effects) | 1 | 7 | The fixture #137 measured `rodas4`'s higher-order blowup on. |
| `wide_carrier_15` | Same, 15 inert extra fixed effects | 1 | 17 | Extends the dimension-vs-cost curve past 7. |
| `dense_observations` | `mm_stiff`'s model, 50 observation times instead of 12 | 1 | 3 | Stresses run-batched dense-output interpolation. |
| `infusion_boundary` | `linear_twin`'s model, an `InfusionStart`/`InfusionStop` segment instead of `BolusDose` | 1 | 2 | Exercises the `dose_index`/`infusion_rate` seam through an actual infusion. |
| `stiff_linear` | Two-compartment linear transfer, rates separated 100x | 2 | 3 | This spike's first `n_phys > 1` fixture; independent-oracle-validated (see below). |

Harness: `crates/mantra-fit/examples/rodas4_jet_comparison.rs`. Raw report:
`reports/rodas4_jet_comparison.json`. Verification:
`validation/scripts/verify_rodas4_jet_comparison.py`, writing
`reports/rodas4_jet_comparison_verification_summary.json`. `wide_carrier_15`'s `rodas4` at
`higher_order` is a deliberate, documented skip (`SKIPPED_CELLS` in the harness): it did not
complete within 5 minutes — the widened system's forward-differenced Jacobian cost scales with
the packed 4th-order symmetric tensor size at this dimension, an ~18x jump from `wide_carrier`'s
own dimension 7 — itself real evidence (the blowup gets categorically worse, not better), just
not worth 5+ minutes of wall time to capture one number for.

## Results

Median wall time per solve (ms), release build. `rodas4`/`rodas4_jet` columns are `x bdf` at the
same fixture/order (`>1x` = slower than `bdf`); the final column is `rodas4 / rodas4_jet` (how
much faster the jet-valued prototype is than the existing widened-system Rodas4).

<!-- results:start -->
| fixture | order | bdf (ms) | rodas4 (x bdf) | rodas4_jet (x bdf) | speedup vs rodas4 |
|---|---|---:|---:|---:|---:|
| linear_twin | second_order | 0.959 | 1.16x | 1.08x | 1.07x |
| linear_twin | higher_order | 1.139 | 5.91x | 2.99x | 1.98x |
| mm_stiff | second_order | 2.724 | 4.44x | 2.90x | 1.53x |
| mm_stiff | higher_order | 19.876 | 9.75x | 2.42x | 4.03x |
| dense_observations | second_order | 2.556 | 4.69x | 2.97x | 1.58x |
| dense_observations | higher_order | 18.986 | 10.0x | 2.44x | 4.10x |
| infusion_boundary | second_order | 0.498 | 2.94x | 2.84x | 1.03x |
| infusion_boundary | higher_order | 1.540 | 5.48x | 2.96x | 1.85x |
| stiff_linear (`n_phys=2`) | second_order | 1.972 | 13.6x | 7.23x | 1.88x |
| stiff_linear (`n_phys=2`) | higher_order | 13.330 | 38.9x | 7.19x | 5.41x |
| wide_carrier | second_order | 2.694 | 7.83x | 1.36x | 5.75x |
| wide_carrier | higher_order | 39.240 | 88.7x | 2.76x | 32.1x |
| wide_carrier_15 | second_order | 33.188 | 18.6x | 0.46x (faster than bdf) | 40.6x |
| wide_carrier_15 | higher_order | 1146.484 | skipped (did not complete within 5 minutes) | 2.55x | not measured |
<!-- results:end -->

<!-- results-prose:start -->
`wide_carrier_15`/`second_order` is the standout result: `rodas4_jet` is not just cheaper than the existing `rodas4` there, it is **faster than `bdf` itself** (0.46x), the only cell where it is: at high enough joint dimension, `bdf`'s own per-iteration cost grows faster than `rodas4_jet`'s jet-arithmetic overhead. At lower dimension `rodas4_jet` costs 1.08x `bdf`'s time at dimension 2 and 1.36x at dimension 7 at `second_order`. At `higher_order`, `rodas4_jet` stays within 2.42x to 2.99x `bdf` on every `n_phys = 1` fixture regardless of joint dimension (2 through 17; 7.19x on the `n_phys = 2` `stiff_linear`), unlike `rodas4`, whose cost vs `bdf` grows from 5.91x (dimension 2) to 88.7x (dimension 7) to uncompleted-in-5-minutes (dimension 17). `rodas4_jet` is never slower than `rodas4`.
<!-- results-prose:end -->

Maximum absolute prediction/gradient disagreement vs. `bdf` at the same fixture/order (Hessian
only reported at `second_order`; `rodas4`'s own forward-differenced Jacobian at second/higher
order is a documented, much looser characteristic than `rodas4_jet`'s exact jet-valued one):

<!-- accuracy:start -->
| fixture | order | rodas4 pred diff | rodas4 grad diff | rodas4_jet pred diff | rodas4_jet grad diff |
|---|---|---:|---:|---:|---:|
| linear_twin | second/higher | 1.7e-7 | 3.0e-3 | 1.7e-7 | 6.6e-7 |
| mm_stiff | second/higher | 1.6e-7 | 1.1e-4 | 1.6e-7 | 1.5e-6 to 2.8e-6 |
| dense_observations | second/higher | 3.0e-7 | 5.7e-5 | 2.9e-7 to 3.0e-7 | 1.9e-6 to 2.8e-6 |
| infusion_boundary | second/higher | 1.1e-7 to 1.7e-7 | 4.1e-7 to 6.5e-7 | 1.1e-7 to 1.7e-7 | 4.1e-7 to 6.5e-7 |
| stiff_linear | second/higher | 1.2e-7 to 3.7e-7 | 3.2e-7 to 1.2e-6 | 1.2e-7 to 3.7e-7 | 3.1e-7 to 1.2e-6 |
| wide_carrier | second/higher | 1.7e-7 to 1.9e-7 | 3.0e-3 | 1.7e-7 to 1.9e-7 | 6.6e-7 to 6.8e-7 |
| wide_carrier_15 | second/higher | 1.9e-7 | 3.0e-3 | 1.7e-7 to 1.9e-7 | 6.6e-7 to 6.8e-7 |
<!-- accuracy:end -->

<!-- accuracy-prose:start -->
Predicted-value accuracy is comparable between `rodas4` and `rodas4_jet` (both track `bdf` to 1.1e-7 to 3.7e-7). Gradient accuracy is where they diverge: `rodas4_jet`'s exact jet-valued Jacobian tracks `bdf` 3.6 to 3.7 orders of magnitude tighter than `rodas4`'s forward-differenced, block-diagonal-approximate one on the linear fixtures (`linear_twin`, `wide_carrier`, `wide_carrier_15`) and 1.3 to 1.6 orders tighter on the Michaelis-Menten ones (`mm_stiff`, `dense_observations`). On `infusion_boundary` and `stiff_linear` the two methods already agree closely (both 3.1e-7 to 1.2e-6), because those fixtures' physical dynamics are gentle enough that the approximate-Jacobian penalty barely registers.
<!-- accuracy-prose:end -->

## Independent oracle: stiff linear system

`generic_ode_rodas4_jet_matches_matrix_exponential_oracle_on_stiff_linear_system`
(`crates/mantra-engine/src/ode.rs`) validates `rodas4_jet` against a **closed-form** oracle —
`matrix_exponential::TransferMatrix`/`matrix_exp` (an algorithmically independent production
module per AGENTS.md), not another numerically-integrated comparison — on the same
two-compartment stiff system (rates separated 100x) the benchmark's `stiff_linear` fixture uses.
The test asserts that `x(t) = exp(K*t) * x(0)` computed directly from the transfer matrix agrees
with `rodas4_jet`'s own predicted compartment amounts within 1e-6 relative error at each of 6
observation times spanning both the fast (`t=0.01`) and slow (`t=2.0`) timescales.

## Tolerance convergence

`generic_ode_rodas4_jet_higher_order_converges_to_analytical_kernel_as_tolerance_tightens`
(`crates/mantra-engine/src/ode.rs`) calls `drive_rodas4_jet_run` directly across four tightening
`(rtol, atol)` points, comparing every retained derivative order (value through Hessian, directed
at `CL`/`eta`) against the independent closed-form analytical one-compartment kernel. With
`MANTRA_RODAS4_JET_REPORT_DIR` set the test writes `reports/rodas4_jet_tolerance_convergence.json`,
which this table renders (`just rodas4-jet-engine-tables`):

<!-- tolerance-convergence:start -->
| rtol / atol | max abs relative error vs analytical kernel |
|---|---:|
| 1e-6 / 1e-8 | 1.34e-5 |
| 1e-8 / 1e-10 | 3.86e-8 |
| 1e-10 / 1e-12 | 9.46e-10 |
| 1e-12 / 1e-14 | 1.43e-11 |
<!-- tolerance-convergence:end -->

Clean monotone convergence, roughly two orders of magnitude of error reduction per two orders of
tolerance tightening — the expected signature of an adaptive-step discrete trajectory converging
to its continuous-flow limit, not a fixed discretization bias. This is what makes "converges as
tolerance tightens, does not claim continuous-flow bitwise equivalence" (decision-gate Q3) a
tested claim.

## Linear-algebra formulation 2: primal-factorization reuse

`crates/mantra-engine/src/rodas4_jet_primal.rs` implements formulation 2 — factor the stage
matrix's primal (`f64`) part once via `nalgebra::linalg::LU`, then propagate every derivative
order's right-hand side through cached back-solves (see that module's own doc comment for the
full recursion) — for `SecondOrderDual` (order <= 2) only. Order 3/4 (`HigherOrderDual`) is not
implemented: the identical recursion applies, but reading `W`'s order-3/4 derivative slices
through `Tensor3`/`Tensor4`'s packed symmetric storage roughly triples the bookkeeping for the
same mathematical content, and `SecondOrderDual`'s result already answers the decision-gate
question at MANTRA's standard eta-Hessian order — the issue's own escape hatch, invoked here at
order 3/4 specifically.

Validated against `JetLu` (formulation 1) on the identical closed-form system to near-machine
precision (`primal_jet_lu2_matches_generic_jet_lu_on_the_same_system`). Wall time of both
formulations solving the same block-diagonal system, swept over physical dimension, printed by
`primal_jet_lu2_vs_generic_jet_lu_wall_time_at_increasing_physical_dimension`. Each time is the median
of five timings of 20 solves at jet width 4. With `MANTRA_RODAS4_JET_REPORT_DIR` set (a release build) the
test writes `reports/rodas4_jet_primal_crossover.json`, which this table renders
(`just rodas4-jet-engine-tables`):

<!-- primal-crossover:start -->
| `n_phys` | `JetLu` (formulation 1), us | `PrimalJetLu2` (formulation 2), us | speedup |
|---:|---:|---:|---:|
| 1 | 0.80 | 1.95 | 0.41x |
| 2 | 0.76 | 1.96 | 0.39x |
| 3 | 1.54 | 2.55 | 0.60x |
| 4 | 2.47 | 2.88 | 0.86x |
| 5 | 4.02 | 4.10 | 0.98x |
| 6 | 5.06 | 4.07 | 1.25x |
| 7 | 6.25 | 4.82 | 1.30x |
| 8 | 7.43 | 5.45 | 1.36x |
| 12 | 15.93 | 8.69 | 1.83x |
| 16 | 22.62 | 9.78 | 2.31x |

A crossover that grows with the physical dimension: formulation 2 (primal factorization reused) is slower than formulation 1 through `n_phys` = 5 (down to 0.39x), ahead from `n_phys` = 6 on, and 2.31x ahead at `n_phys` = 16. The table times the solve of a factored system, not the factorization.
<!-- primal-crossover:end -->

This confirms decision-gate Q6's hypothesis in direction: primal-factorization reuse becomes more
valuable as *physical* dimension grows, which is the regime formulation 1's
`O(n_phys^3)`-times-jet-arithmetic factorization cost is weakest in. The stepper's dispatch threshold
(`PRIMAL_FACTORIZATION_THRESHOLD = 4`) was set from an earlier reading of this sweep (break-even at
`n_phys` 1-2, ahead from 4). The table puts the break-even higher, so for the solve the threshold sits
below the measured crossover and formulation 2 is the slower one at `n_phys` 4 and 5. This table times the
solve only, not the factorization formulation 2 avoids, so it does not move the threshold by itself:
whether and where to move it needs the factorization and the full stepper measured (open).

## Population-fit cost

`crates/mantra-fit/examples/rodas4_jet_fit_cost_comparison.rs`: `bdf`/`rodas4`/`rodas4_jet` on
`wide_carrier`'s model (joint dimension 7) with an 8-subject synthetic population,
`fit_natural_gradient`, `max_iterations = 20`:

<!-- fit-cost:start -->
| method | wall time | iterations | converged | final NLL | max fitted-parameter diff vs `bdf` |
|---|---:|---:|---|---:|---:|
| bdf | 554.2 ms | 20 | false | 25.0505 | — |
| rodas4 | 5046.6 ms (9.1x) | 20 | false | 25.0510 | 1.3e-8 |
| rodas4_jet | 951.3 ms (1.7x) | 20 | false | 25.0505 | 2.1e-8 |
<!-- fit-cost:end -->

<!-- fit-cost-prose:start -->
A reproducible **end-to-end** win: `rodas4_jet` is 5.3x faster than the existing `rodas4` at full population-fit scale. Both fitted parameter sets are within 2.1e-8 of `bdf`'s, and `rodas4_jet`'s final NLL matches `bdf`'s to the printed precision while `rodas4`'s does not. No method converges within 20 iterations on this fixture (a `FitConfig` choice for a bounded-cost comparison, not a claim about either solver's fitting quality): comparing iteration-matched cost, not convergence outcome, is exactly the point of a bounded-iteration-count cost harness.
<!-- fit-cost-prose:end -->

## Decision gate

1. **Does physical-state-sized jet propagation reduce memory and wall time relative to the
   widened scalar sensitivity system?** Wall time: yes, confirmed across every fixture/order
   measured (7 fixtures, `n_phys` 1-2, joint dimension 2-17) and at population-fit scale —
   `rodas4_jet` is never slower than the existing `rodas4`, and the gap widens without bound as
   joint dimension grows (`rodas4` itself becomes impractical to even measure at dimension 17).
   Memory: still not directly instrumented (no byte-size/allocation counter was trivially
   reusable); qualitatively expected and indirectly supported by the wall-time evidence, since the
   integrated state stays at `n_phys` rather than `augmented_len`.
2. **At what physical-state dimension, differentiated-coordinate dimension, and derivative order
   does either representation win?** `rodas4_jet` beats the existing `rodas4` uniformly across
   every fixture/order measured (`n_phys` 1-2, joint dimension 2-17). Against `bdf` specifically,
   the answer is richer: at `higher_order`, `rodas4_jet` stays within a narrow band of `bdf`'s
   cost regardless of joint dimension (2 through 17, see "Results") — its Jacobian cost is
   dimension-independent, so its overhead vs `bdf` neither grows nor shrinks much with dimension.
   At `second_order`, `rodas4_jet` is faster than `bdf` at dimension 17, the widest carrier
   measured, and slower at dimensions 2 and 7, because `bdf`'s own per-iteration cost grows with
   dimension while `rodas4_jet`'s does not. A `n_phys > 1` fixture (`stiff_linear`)
   shows the same qualitative pattern as `n_phys = 1` fixtures at comparable joint dimension. A
   systematic `n_phys` sweep at the full-stepper level (not just the LU-solve microbenchmark in
   "Linear-algebra formulation 2") remains open.
3. **Do derivatives of the discrete adaptive trajectory converge to the independent continuous-
   flow derivative oracles at acceptable rates through fourth order?** Yes — see "Tolerance
   convergence" above: clean, monotone convergence against the independent analytical
   one-compartment kernel across four tolerance points.
4. **Are objective, gradient, curvature, conditional modes, and fitted results stable when the
   primal adaptive step sequence changes?** Indirectly supported: "Population-fit cost" shows
   `rodas4_jet`'s fitted objective/parameters agree with `bdf`'s own even though the two
   methods' adaptive step sequences differ throughout a 20-iteration fit touching many parameter
   coordinates. A direct nearby-parameter-coordinate step-sequence-sensitivity sweep (perturbing
   one coordinate by a small amount and checking the accepted step sequence's derivative output
   doesn't jump discontinuously) was not run — still open.
5. **Can dense output and every supported event boundary preserve the current `GenericOde`
   contract?** Yes for every boundary type this spike's fixtures exercise: bolus-dose segmentation
   (all fixtures), multi-observation dense-output interpolation (`dense_observations`'s 50-point
   run), and infusion boundaries (`infusion_boundary`'s `InfusionStart`/`InfusionStop` pair) all
   produce results matching `bdf`/`rodas4` to the accuracy reported above. Simultaneous-event
   rejection and non-finite trial-point handling specifically were not exercised by a dedicated
   fixture — still open (the underlying code reuses `rodas4.rs`'s already-validated
   `MantraError::OdeSolverFailure`/NaN-fallback conventions, but that reuse was not independently
   re-tested through a jet-valued call site beyond the `JetLu`/`PrimalJetLu2` singular-matrix
   tests).
6. **Is generic jet LU sufficient, or is structured primal-factorization reuse necessary for a
   useful crossover?** Both: formulation 1 (generic jet LU) alone already produces every wall-time
   win reported above — no evidence it's *insufficient* for the crossovers this spike measured.
   But formulation 2 (primal-factorization reuse) is a real, growing improvement *on top of* that
   as physical dimension grows (see "Linear-algebra formulation 2") — implemented and validated for `SecondOrderDual` (order <= 2); order 3/4
   (`HigherOrderDual`) is the one deliberately unimplemented piece of this entire spike, per the
   issue's own escape hatch, since `SecondOrderDual` already answers the question at MANTRA's
   standard order and the packed-tensor bookkeeping for order 3/4 would roughly triple the
   implementation for the same mathematical content.
7. **If the prototype wins, should it become a MANTRA-owned specialized higher-order solver path,
   inform an upstream diffsol abstraction, or remain research-only?** Resolved this spike:
   "Population-fit cost" was the reproducible *end-to-end* advantage the issue's own text required
   before graduating it, and phase 3 did exactly that — `Rodas4Jet` is now a
   production-**supported** opt-in (still not the default; `bdf` remains that), with its
   linear-algebra formulation automatically dispatched per stage-matrix solve. See "Phase 3:
   production dispatch" below.

## Scope limits

- **Linear-algebra formulation 2 is implemented for `SecondOrderDual` (order <= 2) only.** Order
  3/4 (`HigherOrderDual`) is the one deliberately unimplemented piece of this spike — see decision
  gate Q6. (Now automatically dispatched to above a measured `n_phys` threshold — see "Phase 3".)
- **No systematic `n_phys` sweep at the full-stepper level.** `stiff_linear` (`n_phys = 2`) is
  this spike's only `n_phys > 1` end-to-end fixture; the `n_phys` 1-16 sweep in "Linear-algebra
  formulation 2" measures only the LU-solve step in isolation, not a complete Rodas4 integration.
- **No nearby-parameter-coordinate step-sequence-sensitivity sweep** (decision-gate Q4's full,
  direct form — "Population-fit cost" is indirect supporting evidence, not a targeted test).
- **No dedicated simultaneous-event-rejection or non-finite-trial-point *fixture*.** Both are now
  covered by targeted unit tests instead (phase 3 — see below): out-of-order events are rejected
  identically to every other method (no fixture needed, since `compile_events` always sorts by
  time and the rejection check is shared code ahead of any method dispatch), and a persistently
  non-finite trial state terminates through the bounded rejected-step budget, not a hang or panic.
- **No memory/allocation-count instrumentation.** Wall time and telemetry step/Jacobian counts
  only, throughout.
- **Does not claim continuous-flow-derivative equivalence.** `rodas4_jet`'s reported derivatives
  are derivatives of the accepted *discrete* adaptive trajectory (primal-only accept/reject and
  pivoting, per the issue's own requirement) — "Tolerance convergence" is the falsifiable evidence
  for convergence as tolerance tightens, not a bitwise-equivalence claim.
- **`wide_carrier_15`'s `rodas4` at `higher_order` is a deliberate, documented skip**, not a
  missing data point — see "Method" above.

## Phase 3: production dispatch

Graduates `Rodas4Jet` from "research policy" to a production-supported opt-in (`bdf` stays the
default everywhere — no automatic selection):

- **Linear-algebra formulation 2 is now wired in automatically.** A new `StageLinearSolve` trait
  (`crates/mantra-engine/src/rodas4_jet.rs`) dispatches each stage-matrix solve to whichever
  formulation is faster for the physical dimension at hand: for `SecondOrderDual`, formulation 1
  (`JetLu`) below `n_phys = 4`, formulation 2 (`PrimalJetLu2`) at/above it — the threshold set from
  an earlier reading of "Linear-algebra formulation 2"'s crossover (see the note under that table: the
  current reading puts the solve's break-even higher). `ForwardValue`/`HigherOrderDual`
  always use formulation 1 (no formulation-2 implementation exists for them). A new test
  (`stage_linear_solve_dispatch_picks_the_right_backend_and_agrees_with_jet_lu`) confirms the
  dispatch picks the correct backend at `n_phys = 3` vs `4` and both backends agree with `JetLu`
  called directly — invisible to callers, no wall-time regression at any fixture in "Results"
  above (all `n_phys <= 2`, below the threshold, so they exercise formulation 1 exactly as
  before).
- **Non-finite trial coordinates**: traced by hand and confirmed by a new test
  (`attempt_jet_step_terminates_through_the_reject_budget_on_persistent_non_finite_trials`) — a
  persistently NaN trial state terminates through the bounded rejected-step budget
  (`OdeSolverFailureKind::NonlinearSolverDiverged`), not a hang or panic. This characteristic is
  inherited from `rodas4.rs`'s own original design (identical NaN-propagation structure), not a
  defect introduced by the jet-valued path.
- **Simultaneous/out-of-order event rejection**: a new test
  (`generic_ode_rodas4_jet_rejects_out_of_order_events_like_every_other_method`) confirms
  `Rodas4Jet` inherits `ode.rs`'s shared `dt < 0.0` validation (checked before any method
  dispatch) identically to `bdf`/`rodas4` — zero new production code, since this was already
  shared.
- **Deterministic across thread count**: a new test in
  `crates/mantra-information/src/laplace_hessian_vector.rs`
  (`population_operator_is_bitwise_identical_across_thread_counts_with_rodas4_jet`), sibling to
  the crate's existing thread-determinism convention, confirms
  `PopulationLaplaceHessianVectorOperator` output is bitwise-identical at 1 vs 4 threads with
  `Rodas4Jet` selected.
- **Documentation**: `GenericOdeSolverMethod`'s doc comments (`crates/mantra-model/src/lib.rs`)
  and `rodas4_jet.rs`/`rodas4_jet_primal.rs`'s module docs updated to describe `Rodas4Jet` as
  production-supported, not an "issue #145 phase 1 research policy."

## Reproducing

```sh
cargo run --release -p mantra-fit --example rodas4_jet_comparison
python3 validation/scripts/verify_rodas4_jet_comparison.py
cargo run --release -p mantra-fit --example rodas4_jet_fit_cost_comparison
python3 validation/scripts/render_rodas4_jet_comparison.py .
```

`just rodas4-jet-comparison-spike` runs the first three; the last renders this page's tables from
the reports. This is an on-demand, exploratory
investigation, not a correctness/scientific-invariant gate — deliberately not part of
`just validation`. The two engine tests behind "Tolerance convergence" and "Linear-algebra formulation 2"
(`generic_ode_rodas4_jet_higher_order_converges_to_analytical_kernel_as_tolerance_tightens` and
`primal_jet_lu2_vs_generic_jet_lu_wall_time_at_increasing_physical_dimension`) run under `just check`
as assertions; `just rodas4-jet-engine-tables` runs them in a release build with the report directory set,
and `python3 validation/scripts/render_rodas4_jet_engine_tables.py .` renders their tables.

## History

- 2026-09-14 (`924f79b2`, #145 phase 1): the prototype and an initial three-fixture benchmark;
  superseded by the phase 2 matrix; see git history at `924f79b2`.
- 2026-09-14 (`35f353cc`, #145 phase 2): the seven-fixture cost table and population-fit table
  (`rodas4_jet` at 2.8x `bdf` on `linear_twin`'s second-order solve, falling to 0.45x at dimension
  17); superseded by the reports regenerated at `cbaad25b` (phase 3), which this page states; see
  git history at `35f353cc`.
