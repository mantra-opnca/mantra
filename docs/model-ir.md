# Model grammar and executable boundary

`mantra.model-package/v1alpha2` is the stable JSON representation of the current
scientific model. It is a typed graph rather than source code embedded in an
estimator. Dataset bindings, analysis requests, and runtime policy remain separate
artifacts and are excluded from the scientific-model hash.

The grammar names fixed parameters, random effects and their covariance order,
individual-parameter expressions, structural components, endpoints, and likelihoods.
The expression set contains constants; fixed, random-effect, and individual
references; arithmetic (`add`, `subtract`, `multiply`, `divide`); `exp` and `log`;
trigonometric (`sin`, `cos`, `tan`) and inverse trigonometric (`asin`, `acos`,
`atan`) functions; hyperbolic (`sinh`, `cosh`, `tanh`) and inverse hyperbolic
(`asinh`, `acosh`, `atanh`) functions; `logit` and `expit` (inverse logit);
the log-gamma family (`lgamma`, `digamma`); `sqrt`, `abs`, `negate`, `pow`,
`softplus`, `relu`, and the binary `min`/`max`. Duplicate identifiers, unresolved
references, expression cycles, invalid domains, and covariance mismatches are errors.

Every operator has an exact closed-form derivative, validated through fourth order
against an independent finite-difference oracle (see
[`validation/derivatives/README.md`](../validation/derivatives/README.md)). A
domain violation is an error only where the underlying *value* is undefined, never
merely because a derivative is singular at an otherwise-defined boundary — for
example `asin(1)` is accepted (its value is defined; its derivative, which is not
requested by every caller, is infinite) while `asin(1.5)` is rejected. The specific
domain requirements are: `asin`/`acos` need `[-1, 1]`; `acosh` needs `x >= 1`;
`atanh`/`logit` need the open interval `(-1, 1)`/`(0, 1)`; `sqrt` needs `x >= 0`;
`lgamma`/`digamma` need `x > 0`; `pow(base, exponent)` needs `base > 0` (a variable,
possibly negative, integer exponent is not specially handled). Plain `gamma` is
intentionally absent from the grammar — it overflows `f64` past `x ≈ 171.6`, and the
issue this grammar was extended for explicitly allows `lgamma` as the log-gamma
substitute.

`abs`, `min`, `max`, and `relu` (built on `max`) are not smooth everywhere, and use a
documented subgradient convention rather than an approximation: at `abs`'s kink
(`x = 0`) the derivative — and, unlike away from the kink, every higher-order
derivative too — is `0`; at an exact tie in `min`/`max` (equal values, not merely
close), the result's derivative at every order is the elementwise average of both
operands'. `softplus` is the literal `ln(1 + exp(x))`, not a numerically-stabilized
form, so it overflows for large `x` sooner than the true function value would — a
narrower-but-exact implementation, not an approximation.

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
