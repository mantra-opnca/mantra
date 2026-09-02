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
source graph. This is a component contract, not a claim of arbitrary-ODE support: future
component executors must produce the same coordinate-declared sensitivity result.

The conditional-mode objective \(Q_i(\eta)\)'s gradient and Hessian in \(\eta\) extend this same
contract to second order: a shared `DualNumber` abstraction (`mantra-model`) produces a value,
gradient, and — where second order is needed — Hessian per prediction in the same declared
coordinate order, and a closed-form per-record likelihood-derivative table
(`mantra-engine::likelihood_derivatives`) composes with it via the chain rule to assemble
`conditional_nll`'s exact gradient and Hessian, including the Laplace \(\tfrac12\log|H_i|\) term,
with no finite differencing anywhere in the chain. Like the first-order contract, this is a
coordinate-declared component contract, not one-compartment-specific machinery: future
multi-compartment and ODE-based component executors must eventually produce the same
value/gradient/Hessian result, however they compute it internally (an ODE executor would more
plausibly integrate forward-sensitivity equations than propagate dual numbers through a solver).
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
