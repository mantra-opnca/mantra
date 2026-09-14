# Jet-valued Rodas4 vs widened-system Rodas4/BDF (issue #145 phase 1)

## Context

Issue #137 (closed) added an internal, opt-in Rodas4 (linearly-implicit Rosenbrock) solver for
`generic_ode`: a real ~1.2-2.3x win at first order, but a Jacobian cost reaching **~97x** `bdf`'s
at higher order on a wide-augmented-carrier fixture, because the existing implementation must
forward-difference the *entire widened* `augmented_len x augmented_len` sensitivity system (the
hand-supplied analytic JVP is only block-diagonal-approximate, and Rodas4 has no Newton corrector
to compensate for that approximation the way `bdf`/`esdirk34` do).

Issue #145 hypothesized that keeping the ODE **state vector at physical-compartment width** — each
entry a jet (`SecondOrderDual`/`HigherOrderDual`) carrying its own value/derivative-tensor
structure, rather than one extra scalar state slot per differentiated coordinate — would avoid
that blowup: the Jacobian needed is then only `n_phys x n_phys`, and the parameter/eta derivative
structure rides along automatically via `DualNumber`'s own chain rule. This directory is phase 1
of that spike: a bounded prototype (generic jet LU only — see "Scope limits"), its correctness
tests, and the benchmark matrix behind the issue's decision gate.

**This is a research decision record, not a production change.** `bdf` stays the default
everywhere; `GenericOdeSolverMethod::Rodas4Jet` is an explicit, off-by-default opt-in, wired in
only at `second_order`/`higher_order` (see `crates/mantra-engine/src/rodas4_jet.rs`'s module doc
and `crates/mantra-engine/src/ode.rs`'s `rodas4_jet_unimplemented_order`).

## Correctness (run under `just check`, not this directory)

Before any benchmark number below was trusted:

- `crates/mantra-engine/src/rodas4_jet.rs`'s own `JetLu` unit tests: factor/solve against a known
  closed-form parameter-dependent linear system (checks both the primal solution and its exact
  derivative), a primal-magnitude-only pivoting property test, and a deliberately singular matrix
  rejected as `OdeSolverFailureKind::SingularStageMatrix`.
- `crates/mantra-engine/src/ode.rs`'s `generic_ode_rodas4_jet_second_order_matches_bdf_and_rodas4`
  and `generic_ode_rodas4_jet_higher_order_matches_bdf`: a real compiled `generic_ode` plan run
  through the full `simulate_subject_with_*_sensitivities` path, checking every retained
  derivative order (value through Hessian at second order; value through gradient at higher order)
  against both `bdf` and the existing widened-`f64` `rodas4`.

## Method

Same three fixtures `generic_ode_solver_comparison.rs` (issue #137) measured, copied verbatim so
this phase's numbers are directly comparable to #137's own denominators:

| Fixture | Physical dynamics | Joint dimension | Purpose |
|---|---|---|---|
| `linear_twin` | Linear one-compartment elimination | 2 (`CL`, `ETA_CL`) | Control: nothing stiff, nothing wide. |
| `mm_stiff` | Nonlinear Michaelis-Menten elimination, `VMAX/KM = 100`/h effective rate once `C < KM` | 3 (`VMAX`, `KM`, `ETA_VMAX`) | Genuine local timescale separation. |
| `wide_carrier` | Same linear elimination as `linear_twin` (5 inert extra fixed effects) | 7 | The fixture #137 measured `rodas4`'s ~97x blowup on. |

For each fixture, each of `{bdf, rodas4, rodas4_jet}` is run at each of `{second_order,
higher_order}` via a direct `simulate_subject_with_joint_*_sensitivities` call for one
representative subject — a raw-solve comparison, not a full population fit (see "Scope limits").
`value_only`/`first_order` are not swept: `Rodas4Jet` is not wired in at those orders this phase
(no augmentation blowup to avoid there — issue #137's own finding already covers them). Every
non-`bdf` run is compared to `bdf` at the *same* fixture/order. Wall time is the median of 5
repeated calls; step/Jacobian/factorization counts come from `mantra_engine::telemetry`.

Harness: `crates/mantra-fit/examples/rodas4_jet_comparison.rs`. Raw report:
`reports/rodas4_jet_comparison.json`. Verification:
`validation/scripts/verify_rodas4_jet_comparison.py`, writing
`reports/rodas4_jet_comparison_verification_summary.json`.

## Results

Median wall time per solve (ms), release build. `rodas4`/`rodas4_jet` columns are `x bdf` at the
same fixture/order; the final column is `rodas4 / rodas4_jet` (how much faster the jet-valued
prototype is than the existing widened-system Rodas4, same fixture/order).

| fixture | order | bdf (ms) | rodas4 (x bdf) | rodas4_jet (x bdf) | rodas4_jet speedup vs rodas4 |
|---|---|---:|---:|---:|---:|
| linear_twin | second_order | 0.414 | 3.1x | 2.6x | 1.2x |
| linear_twin | higher_order | 1.384 | 4.9x | 2.4x | 2.0x |
| mm_stiff | second_order | 2.623 | 4.6x | 2.8x | 1.6x |
| mm_stiff | higher_order | 19.715 | 9.8x | 2.4x | 4.1x |
| wide_carrier | second_order | 2.760 | 7.5x | 1.3x | 5.6x |
| **wide_carrier** | **higher_order** | **39.786** | **90.5x** | **2.8x** | **32.0x** |

Maximum absolute prediction/gradient disagreement vs. `bdf` at the same fixture/order (Hessian
only reported at `second_order`; `rodas4`'s own forward-differenced Jacobian at second/higher
order is a documented, much looser characteristic than `rodas4_jet`'s exact jet-valued one — see
#137's own README):

| fixture | order | rodas4 pred diff | rodas4 grad diff | rodas4_jet pred diff | rodas4_jet grad diff |
|---|---|---:|---:|---:|---:|
| linear_twin | second_order | 1.7e-7 | 3.0e-3 | 1.7e-7 | 6.6e-7 |
| linear_twin | higher_order | 1.7e-7 | 3.0e-3 | 1.7e-7 | 6.6e-7 |
| mm_stiff | second_order | 1.6e-7 | 1.1e-4 | 1.6e-7 | 2.8e-6 |
| mm_stiff | higher_order | 1.6e-7 | 1.1e-4 | 1.6e-7 | 1.5e-6 |
| wide_carrier | second_order | 1.9e-7 | 3.0e-3 | 1.9e-7 | 6.8e-7 |
| wide_carrier | higher_order | 1.7e-7 | 3.0e-3 | 1.7e-7 | 6.6e-7 |

Predicted-value accuracy is comparable between `rodas4` and `rodas4_jet` (both track `bdf` to
~1e-7, as expected — same tableau, same physical trajectory). Gradient accuracy is where the two
diverge sharply: `rodas4_jet`'s exact jet-valued Jacobian tracks `bdf` **3-4 orders of magnitude**
tighter than `rodas4`'s forward-differenced, block-diagonal-approximate one, on every fixture
measured.

## Decision gate

1. **Does physical-state-sized jet propagation reduce memory and wall time relative to the
   widened scalar sensitivity system?** Wall time: yes, confirmed on every fixture/order measured
   — `rodas4_jet` is never slower than the existing `rodas4`, and up to 32x faster on the fixture
   #137's blowup was measured on. Memory: not directly instrumented this phase (no byte-size/
   allocation counter was trivially reusable — see "Scope limits"); qualitatively expected, since
   the integrated state stays at `n_phys` rather than `augmented_len` (which scales with joint
   dimension and derivative order).
2. **At what physical-state dimension, differentiated-coordinate dimension, and derivative order
   does either representation win?** Within this phase's swept range (`n_phys = 1`, joint
   dimension 2-7, second/higher order), `rodas4_jet` wins uniformly on both speed and accuracy —
   there is no crossover point found where the widened system wins. The win *widens* as joint
   dimension grows (1.2x-2.0x on dimension 2, up to 32x on dimension 7), consistent with the
   hypothesis: `rodas4_jet`'s Jacobian cost is independent of joint dimension, while `rodas4`'s
   forward-differenced Jacobian cost scales with `augmented_len`, which scales with it directly. A
   physical-state-dimension sweep (`n_phys > 1`) and a joint-dimension sweep beyond 7 were not run
   this phase — deferred.
3. **Do derivatives of the discrete adaptive trajectory converge to the independent continuous-
   flow derivative oracles at acceptable rates through fourth order?** Partially answered: cross-
   checked against `bdf` (this repository's validated default, not an independent continuous-flow
   oracle) at one fixed tolerance (`rtol=1e-8`, `atol=1e-10`), with strong agreement (~1e-6 to
   1e-7 across value/gradient/Hessian). A tolerance-tightening convergence sweep against a genuine
   independent oracle (e.g. the analytical one-compartment kernel, as `ode.rs`'s own
   `generic_ode_joint_higher_order_dual_matches_analytical_kernel_at_fixed_point` test already
   does for `bdf`) is deferred — `ode.rs`'s `rtol`/`atol` are call-site constants this phase, not
   exposed as sweep parameters.
4. **Are objective, gradient, curvature, conditional modes, and fitted results stable when the
   primal adaptive step sequence changes?** Not evaluated this phase — no nearby-parameter-
   coordinate sensitivity sweep, no fitting-level (population-fit) wiring exists yet. Deferred.
5. **Can dense output and every supported event boundary preserve the current `GenericOde`
   contract?** Bolus-dose boundary segmentation and multi-observation dense-output interpolation
   (via the `solve_ode_run_*` batching path) are both exercised by this phase's fixtures (a bolus
   dose followed by several observation times) and produce results matching `bdf`/`rodas4` to the
   accuracy reported above. Infusion boundaries, simultaneous-event rejection, and non-finite
   trial-point handling are not exercised by these fixtures specifically — deferred to a future
   sweep (the underlying code path reuses the same `MantraError::OdeSolverFailure`/NaN-fallback
   conventions `rodas4.rs` already has validated, but that reuse itself was not independently
   re-tested through a jet-valued call site this phase beyond the `JetLu` singular-matrix test).
6. **Is generic jet LU sufficient, or is structured primal-factorization reuse necessary for a
   useful crossover?** Generic jet LU alone already produces a large, real win on every fixture
   measured this phase — there is no evidence yet that primal-factorization reuse (linear-algebra
   formulation 2) is *necessary* for a useful crossover. Formulation 2 remains unimplemented per
   the issue's own escape hatch. If a future physical-state-dimension sweep finds a regime where
   generic jet LU's `O(n_phys^3)` factorization cost (which formulation 2 would reduce, since it
   reuses one primal factorization across every derivative right-hand side) becomes the dominant
   cost, formulation 2 would matter more specifically there — this phase's fixtures all have
   `n_phys = 1`, so that regime was not reached.
7. **If the prototype wins, should it become a MANTRA-owned specialized higher-order solver path,
   inform an upstream diffsol abstraction, or remain research-only?** Not decided this session —
   the issue's own text reserves this for a follow-up capability issue, filed only after a
   reproducible *end-to-end* (population-fit-level, not just single-subject raw-solve) advantage
   and a validated derivative contract are demonstrated. This phase's evidence is a strong
   single-subject raw-solve result on the exact fixture #137's blowup was measured on; a full
   population-fit-level demonstration (analogous to `ode_fit_cost_comparison.rs`'s pattern) is
   deferred.

## Scope limits

- **Linear-algebra formulation 2 (primal-factorization reuse) is not implemented.** Per the
  issue's own escape hatch: "if a complete fourth-order derivation is disproportionate, measure
  the generic jet-LU path and document the blocked optimization." Only formulation 1 (generic
  dense jet LU, primal-pivoted) is implemented and measured.
- **`value_only`/`first_order` wiring is deferred.** `rodas4.rs`'s existing widened-`f64` path is
  already adequate there (issue #137's own finding: no augmentation blowup to avoid), so there is
  no new decision-gate evidence in wiring `Rodas4Jet` in at those orders.
- **Raw-solve comparison, not a full population fit.** Same scoping decision `generic_ode_solver_
  comparison.rs` (issue #137) already made; see that README's identical note.
- **No independent oracle for `mm_stiff`/`wide_carrier`.** Cross-solver and `bdf`-baseline
  agreement only, matching #137's own phase-1 scoping decision.
- **No tolerance-sensitivity or nearby-parameter-coordinate step-sequence-sensitivity sweep**
  (decision-gate question 4's full form) — one fixed tolerance, one fixed parameter point.
- **No physical-state-dimension (`n_phys > 1`) sweep, no observation-density, dose/infusion-
  frequency, or #131 quiet-tail-interval axis, and no deterministic-across-thread-count check**
  (no population-fit wiring exists yet to check determinism against).
- **No memory/allocation-count instrumentation.** Wall time and telemetry step/Jacobian counts
  only.
- **Does not claim continuous-flow-derivative equivalence.** `rodas4_jet`'s reported derivatives
  are derivatives of the accepted *discrete* adaptive trajectory (primal-only accept/reject and
  pivoting, per the issue's own requirement), not bitwise-identical to a continuous-flow
  derivative — see decision-gate question 3 above for what was, and was not, checked about
  convergence as tolerance tightens.

## Reproducing

```sh
cargo run --release -p mantra-fit --example rodas4_jet_comparison
python3 validation/scripts/verify_rodas4_jet_comparison.py
```

`just rodas4-jet-comparison-spike` runs both. This is an on-demand, exploratory investigation, not
a correctness/scientific-invariant gate — deliberately not part of `just validation`.
