# Initial architecture

The v0.1 implementation is a bounded vertical slice, not the complete roadmap.
The stable boundary is a versioned model package that separates the scientific
model, detachable data binding, analysis request, and runtime policy.

The population target is named `LaplaceContinuous`. For subject \(i\), MANTRA
minimizes the normalized conditional negative log density \(Q_i(\eta)\) and uses

\[
Q_i(\hat\eta_i) + \tfrac12\log|H_i| - \tfrac{q}{2}\log(2\pi).
\]

This name is deliberate: it is not a claim of behavioral equivalence to any
external FOCE/FOCEI implementation.

The portable model boundary is the typed
[`mantra.model-package/v1alpha2` grammar](model-ir.md). Scientific graphs compile to
resolved executable plans before reaching production simulation, likelihood,
information, fitting, or geometry algorithms.

The executable one-compartment component exposes prediction values and exact forward
sensitivities through one event-propagation path. Fixed-effect derivatives follow the compiled
plan's log-positive coordinate order and random-effect derivatives follow its declared eta order;
information operators consume those derivatives without rebuilding or finite-differencing the
source graph. This is a component contract: a second component kind must produce the same
coordinate-declared sensitivity result, however it computes it internally.

A second component executor now exists: `generic_ode` (issue #29,
[`validation/ode/README.md`](../validation/ode/README.md)) wires diffsol's plain-Rust
closure API (`rhs_sens_implicit`/`init_sens`/`bdf_sens`/`solve_dense_sensitivities` — no
DiffSL/LLVM) into `mantra-engine::ode`, alongside (not replacing) the closed-form
one-compartment kernel — confirming the "an ODE executor would more plausibly integrate
forward-sensitivity equations than propagate dual numbers through a solver" prediction this
document made before that integration existed. Its capability boundary is precise, not the
full contract above: a `generic_ode`-backed model supports value simulation (any policy),
first-order forward sensitivities in `[fixed_log; eta]` coordinates (any policy), and
`FisherScoring`-based conditional-mode `eta_hat` estimation with its first-order gradient at
convergence (`mantra_engine::ode::evaluate_subject_conditional_mode`, `FisherScoring` only). It
does **not** support `DampedNewton` eta-optimization, the existing
`evaluate_subject`/`evaluate_population`/`LaplaceContinuous` objective under **either**
eta-optimizer mode (see below — the post-convergence Laplace log-determinant term needs a real
Hessian unconditionally, not only under `DampedNewton`), or any population fixed-effect/Omega/
residual gradient/Hessian/information report depending on the joint second-/higher-order
closure described next. diffsol's public API gives first-order forward sensitivities natively
and cheaply, not a second-order (Hessian) forward-sensitivity solve; closing that gap for
`generic_ode` components is tracked as issue #30.

The conditional-mode objective \(Q_i(\eta)\)'s gradient and Hessian in \(\eta\) extend this same
contract to second order: a shared `DualNumber` abstraction (`mantra-model`) produces a value,
gradient, and — where second order is needed — Hessian per prediction in the same declared
coordinate order, and a closed-form per-record likelihood-derivative table
(`mantra-engine::likelihood_derivatives`) composes with it via the chain rule to assemble
`conditional_nll`'s exact gradient and Hessian, including the Laplace \(\tfrac12\log|H_i|\) term,
with no finite differencing anywhere in the chain. Like the first-order contract, this is a
coordinate-declared component contract, not one-compartment-specific machinery — but `generic_ode`
does not participate in it today (see above): its post-convergence Laplace log-determinant term
and the population-level joint `[fixed_log; residual_log; eta]` closure both need a real
eta-Hessian, which diffsol's first-order-only public API does not provide (issue #30).
An algorithmically independent finite-difference oracle and published step-size error grids
(`validation/derivatives/`) validate the exact path. The population-level fixed-effect/Omega/
residual gradient/Hessian closure, including the Laplace \(\tfrac12\log|H_i|\) term's exact
`theta`-sensitivity, is exact end to end via the implicit function theorem
(`mantra_information::population_laplace_nll_implicit_function_theorem_closure`), extending the
same `DualNumber` contract to a fourth-order type (`mantra_model::HigherOrderDual`) for the
log-determinant's third/fourth-order sensitivity — wired into `mantra-fit`'s
`block_gradient`/`block_diagonal_curvature` and `mantra-information`'s
`PopulationObservedHessian`/`SubjectScoreOuterProduct`, replacing their former finite-difference
implementations. No finite differencing remains anywhere in this chain.
