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
