# Model grammar and executable boundary

`mantra.model-package/v1alpha2` is the stable JSON representation of the current
scientific model. It is a typed graph rather than source code embedded in an
estimator. Dataset bindings, analysis requests, and runtime policy remain separate
artifacts and are excluded from the scientific-model hash.

The grammar names fixed parameters, random effects and their covariance order,
individual-parameter expressions, structural components, endpoints, and likelihoods.
The initial expression set contains constants; fixed, random-effect, and individual
references; arithmetic; `exp`; and `log`. Duplicate identifiers, unresolved
references, expression cycles, invalid domains, and covariance mismatches are errors.

Compilation resolves the graph into an `ExecutableModelPlan`. The current executable
subset is exactly one analytical linear one-compartment component and one continuous
endpoint using additive-normal, proportional-normal, combined-normal, or lognormal
error. The wire grammar uses arrays so future joint models do not require another
container redesign, but the compiler currently rejects multiple components or
endpoints as unsupported. It never drops them or executes only the first one.

The existing `mantra.model-package/v1alpha1` one-compartment representation is a
supported read-only migration input. Loading it constructs the equivalent v1alpha2
graph, reports zero dropped records and zero semantic changes, and produces the same
scientific hash and executable results as the checked-in v1alpha2 fixture. New output
is always v1alpha2.

The retained `data_bindings` array is a deprecated, non-executable wire-compatibility
placeholder. Current packages must leave it empty. A nonempty array is rejected with an
actionable unsupported-feature error; executable CSV bindings use the standalone
[`mantra.data-binding/v1alpha1`](data-binding.md) artifact and are intentionally excluded
from the scientific-model semantic hash.

This is not a textual DSL and it does not execute Lua, callbacks, arbitrary ODEs, or
user-defined likelihood code. Those features require separate capability and
derivative contracts; unsupported or lossy translation remains an explicit error.
