# Model grammar and executable boundary

`mantra.model-package/v1alpha5` is the stable JSON representation of the current
scientific model. It is a typed graph rather than source code embedded in an
estimator. Dataset bindings, analysis requests, and runtime policy remain separate
artifacts and are excluded from the scientific-model hash. A person can read and write the same
model as a `.mantra` document ([`model-text.md`](model-text.md)), which is translated to and from
this JSON and is not a second representation of it.

The grammar names fixed parameters, random effects and their covariance order,
individual-parameter expressions, structural components, endpoints, and likelihoods.
The expression set contains constants; fixed, random-effect, and individual
references; arithmetic (`add`, `subtract`, `multiply`, `divide`); `exp` and `log`;
trigonometric (`sin`, `cos`, `tan`) and inverse trigonometric (`asin`, `acos`,
`atan`) functions; hyperbolic (`sinh`, `cosh`, `tanh`) and inverse hyperbolic
(`asinh`, `acosh`, `atanh`) functions; `logit` and `expit` (inverse logit);
the log-gamma family (`lgamma`, `digamma`, `trigamma`); the accuracy-critical special functions
`log1p`, `expm1`, `erf`, and `log_ndtr` (`ln Phi(x)` for the standard normal CDF, stable in
both tails); `sqrt`, `abs`, `negate`, `pow`,
`softplus`, `relu`, and the binary `min`/`max`; the likelihood-only operators `lbeta`
(`ln B(a, b)`), `lgamma_p`/`lgamma_q` (the regularized lower/upper incomplete gamma functions
`P(a, x)`/`Q(a, x) = 1 - P(a, x)`), `lgamma_ix` (the regularized incomplete beta function
`I_x(a, b)`) and their log-space-native siblings `ln_lgamma_p`/`ln_lgamma_q`/`ln_lgamma_ix`
and `ln_skew_normal_cdf` (`ln F(z; alpha)`, the skew-normal log CDF, issue #67)
(never authored directly, produced only by the compiler's own `Cdf` construction) — issue #82,
stages 8a/8e; see below for why they propagate derivatives differently from every other operator
here — the n-ary `logsumexp` (`ln sum exp(x_i)`, evaluated with the
maximum subtracted so it cannot overflow, with softmax derivatives), `select` (see below) and
`linear_algebra` (scalar functions of a matrix of expressions: `solve`, `det`, `inverse_entry`,
`quad_form`; see "Linear algebra" below); `network` (one output of a declared feed-forward network,
issue #56; see "Networks" below);
`box_cox` (issue #110's
random-effect-transform primitive — see below; never authored directly, produced only
by desugaring a `random_effect_transforms` declaration); and a `state` reference to a
compartment's amount, inside a `generic_ode` component's own `derivatives` (its current state vector),
an output port, an event-scoped individual parameter (the pre-dose amounts, issue #99) and a custom
likelihood (the amount at the record, issue #197: its derivatives are chained like the prediction's, its
expected information is the Monte Carlo score metric, and a `fisher_weight` may not read it; a
closed-form component whose likelihood reads one is compiled as the `generic_ode` it solves). Duplicate identifiers, unresolved
references, expression cycles, invalid domains, and covariance mismatches are
errors.

A random-effect block's `covariance` must be symmetric and positive definite, and both are judged
as properties of the matrix, not of the units its effects are written in (issue #278,
`validation/positive_definiteness/README.md`). Two cells are the same number when they differ by
at most `1e-12 * sqrt(v_i v_j)`, a tolerance on the correlation; that is the test of symmetry, of a
`same` replica repeating its source, and of a held or replicated group being uncorrelated with the
rest. The matrix is positive definite when every Cholesky pivot exceeds `1e-14` of its own diagonal
entry, the share of an effect's variance that the effects before it do not explain. A variance may
be as small or as large as a float holds; a subject-level variance of exactly zero is the declared
deterministic case below, and its row and column must be exactly zero.

A block may instead, or as well, declare `covariance_cholesky`: the lower-triangular Cholesky factor
`L` of its covariance (issue #278; an additive v1alpha5 field, absent from every package that
declares the matrix alone, whose canonical form and semantic hash are unchanged). Where it is
declared it is the declaration:

- the covariance is `L L^T`. `covariance` may be omitted; if it is given it must be that product
  to within the cell tolerance above, or the package is refused. Neither is preferred silently.
- `L` is checked as a factor and its product is never factored again: square, finite, zero above
  the diagonal, with each pivot and the variance it gives positive and finite (for a subject-level
  block, a row and column that are exactly zero declare a deterministic effect, as in the matrix
  form). A pivot may be as small as a float holds until its square underflows.
- the plan carries `L` (`ExecutableModelPlan::omega_lower` and its siblings for Pi, Rho and each
  group tier), and everything that whitens a random effect uses it.

The matrix form cannot say the same thing once a pivot is small: `L L^T` holds a pivot only to
`eps` over that pivot's share of its diagonal entry (`validation/positive_definiteness/README.md`),
so the factor recovered from it is a different one, and below a share of `1e-14` there is none. A
fit moves a covariance on its log-Cholesky chart and writes the factor of the point it reached, so a
fitted model read back is the model that was fitted. A mixture class overrides a block's covariance
by factor the same way, in `random_effect_covariance_cholesky_overrides`. The semantic hash is taken
with every declared factor's product written out, so a package that gives the factor alone and the
same model with both fields are one model.

A subject-level block may declare a **block-diagonal structure** (issue #34; an additive v1alpha5
field, absent from every package that declares none, whose canonical form and semantic hash are
unchanged):

```json
"structure": {"kind": "block_diagonal", "blocks": [["ETA_CL", "ETA_V"], ["ETA_KA"]]}
```

- `blocks` partitions the block's `effects`. A group need not be contiguous in `effects`, and a
  singleton group is an effect uncorrelated with every other.
- The covariance between effects in different groups is a **structural zero**. It must be declared
  exactly `0` in `covariance` and in `covariance_cholesky`, or the package is refused naming the
  cell. Estimation keeps it at zero, and an uncertainty report lists it as `fixed_zero` with no
  coordinate and no standard error.
- Within a group every covariance is estimated.
- The single-level and occasion-level fitters, information and uncertainty take one. The group-level
  and segmented ones refuse it by name.
- **Without `structure` every covariance of the block is estimated, including one declared `0`.** A
  zero off-diagonal in `covariance` is an initial value, not a constraint. That has always been the
  meaning; `structure` is how a model says otherwise.

A structured covariance's factor is exactly zero between groups too (by induction on the Cholesky
recursion, under any ordering of the effects). So its log-Cholesky chart is the dense chart with the
cross-group strict-lower coordinates removed, and the chart's derivatives are the dense ones
restricted to the coordinates that remain. The plan exposes the free coordinate cells as
`ExecutableModelPlan::omega_free_coordinate_entries`, and the chart point carries the pattern
(`mantra_manifolds::CholeskyPattern`, `CovarianceChart::free_omega_chart_point`).

A held group (below) composes with a structure: holding removes effects from the chart, and the
structure of what remains free is kept. `structure` is accepted on the subject-level block only. The
single-level fitters, information operators, uncertainty and simulation support it. The occasion-,
group-, group-occasion- and group-chain-aware fitters and their information operators refuse a
structured Omega by name (`reject_structured_omega`). The PharmPy adapter translates a structure
exactly, as one PharmPy distribution per group, and exports a block with no structure as one joint
distribution whatever its numbers.

Each parameter declares a domain, which also fixes the unconstrained chart its estimation
coordinate lives in: `real` (identity), `positive` (`ln p`), `bounded` `{"bounded": {"lower": L,
"upper": U}}` (scaled logit `ln((p-L)/(U-p))`), `greater_than` `{"greater_than": {"lower": L}}`
(the open half-line `(L, inf)`, shifted log `ln(p-L)`; issue #190), `less_than`
`{"less_than": {"upper": U}}` (the open half-line `(-inf, U)`, reflected log `ln(U-p)`; issue
#109), and `nonnegative` (`[0, inf)`). A structural `nonnegative` parameter is charted by the square `p = theta^2`, so
`p = 0` is the finite coordinate `0` rather than a boundary at infinity (issue #190); the chart is
two-to-one and optimizers reflect onto the canonical `theta >= 0`. Residual parameters
(`role: residual`) live on the chart their domain names — identity for `real`, scaled logit for
`bounded`, shifted log for `greater_than`, log for `positive` — so a probability (a mixture or
inflation weight), a bias or a shape parameter is a residual parameter, not only a scale. A
residual `nonnegative` parameter stays log-charted (effectively positive), unlike a structural
one. The engine differentiates residual coordinates through
`ExecutableModelPlan::residual_chart_derivatives`, the same chart derivatives a fixed effect uses, never
through an assumed `d sigma / d theta = sigma`. The built-in normal, log-normal and
negative-binomial kinds need a scale in `[0, inf)`, so their residual parameters must declare a
domain inside it (a `real` or negative-reaching `bounded` scale is a compile error); a `custom`
likelihood owns its own admissibility, and a value outside its support is a record error, never a
filtered record.

Every operator has an exact closed-form derivative, validated through fourth order
against an independent finite-difference oracle (see
[`validation/derivatives/README.md`](../validation/derivatives/README.md)). A
domain violation is an error only where the underlying *value* is undefined, never
merely because a derivative is singular at an otherwise-defined boundary — for
example `asin(1)` is accepted (its value is defined; its derivative, which is not
requested by every caller, is infinite) while `asin(1.5)` is rejected. The specific
domain requirements are: `asin`/`acos` need `[-1, 1]`; `acosh` needs `x >= 1`;
`atanh`/`logit` need the open interval `(-1, 1)`/`(0, 1)`; `sqrt` needs `x >= 0`;
`lgamma`/`digamma`/`trigamma` need `x > 0`; `log1p` needs `x > -1`; `lbeta` needs both
arguments positive; `lgamma_p`/`lgamma_q` need `a > 0, x >= 0`; `lgamma_ix` needs
`a > 0, b > 0, 0 <= x <= 1`; `logsumexp` needs at least one argument; `pow(base, exponent)`
needs `base > 0`, or `base = 0` with `exponent > 0` (a negative base is refused even under an
integer exponent). At a zero base its value is 0, and its derivatives are their one-sided limits
there, which are all zero but the `n!` of `d^n/db^n b^n` (issue #14): a base whose every
derivative is zero (an empty compartment where an infusion starts, with its sensitivities) gives
exactly zero whatever the exponent's derivatives, since `0^e` is zero for every positive `e`;
otherwise a derivative order at which a limit is infinite is refused — `d^k/db^k b^e` for a
non-integer `e < k`, and, when the exponent itself carries derivatives, the `ln b` of
`d^(n+1)/db^n de b^e` at an integer `e = n` — and an integer power is `b^n` multiplied out.
Plain `gamma` is intentionally absent from the grammar — it overflows `f64` past `x ≈ 171.6`, and
the issue this grammar was extended for explicitly allows `lgamma` as the log-gamma
substitute.

`lgamma_p`/`lgamma_q`/`lgamma_ix` propagate derivatives by a different mechanism than every other
operator in this grammar. `partial P(a, x) / partial a` (and the analogous partial derivatives of
`I_x(a, b)` with respect to `a`/`b`) has no elementary closed form (DLMF 8.11), so there is no
`phi(x0), phi'(x0), ...` sequence to state the way `lgamma`'s or `erf`'s can be. Instead, the
compiler differentiates directly through these functions' own defining series/continued-fraction
algorithm, using the same generic dual-number arithmetic (`add`/`subtract`/`multiply`/`divide`/
`exp`/`log`) every other operator's derivative is ultimately built from — the standard technique
for auto-differentiating an iterative special-function kernel (used, for the same functions, by
e.g. Stan's autodiff math library). The series/continued-fraction branch itself is decided on
plain values, the same convention `select` uses below, so this remains exact rather than a
subgradient choice. One narrow, documented consequence: at `x = 0` exactly, `lgamma_p`/`lgamma_q`
return the exact constant `0`/`1` (true for every `a > 0`) rather than running the series, whose
true `x`-derivative would diverge there when `a < 1` — a degenerate boundary (a censoring
threshold of exactly zero together with a shape parameter fitted below one) not expected in
practice, and the value itself is exact either way.

`ln_lgamma_p`/`ln_lgamma_q`/`ln_lgamma_ix` (issue #82, stage 8e) compute `ln P`/`ln Q`/`ln I_x`
directly in log space (`ln(sum) + log_prefactor`, mirroring the same series/continued-fraction
algorithm as `lgamma_p`/`lgamma_q`/`lgamma_ix` but never forming the linear-scale value), so they
stay finite deep in a tail where `lgamma_p(a, x).log()` would underflow to an exact `0.0` and fail
`log`'s own domain check — not a rare pathology: a family's observed value looking "surprising"
under a trial parameter is routine during a conditional-mode search or a genuinely mismatched fit.
Same domain requirements and derivative-propagation technique as `lgamma_p`/`lgamma_q`/`lgamma_ix`.

`ln_skew_normal_cdf(z, alpha)` (issue #67) is `ln F(z; alpha)` for the standard skew-normal
`F = Phi(z) - 2 T(z, alpha)` (Owen's T); the survival function is the same operator at
`(-z, -alpha)`. It is a leaf because the accurate evaluation changes formula across `(z, alpha)` —
`Phi - 2 T` cancels exactly where `F` is small, so that tail is integrated directly as positive terms —
and a graph of elementary operators cannot switch formula on a parameter (a `select` may read only data).
The algorithm is written once over the dual-number types, branching on plain values across regions where
the function it computes is smooth, so every derivative order is the derivative of the algorithm itself
and the scalar value is the same code. It agrees with 80-digit quadrature to `~1e-13` relative down to
`F ~ 1e-25`; a value below `~1e-300` is a domain error like any other `ln` of an underflowed probability.
They are never authored directly by a model; the compiler produces them only when building a
family's `Cdf` for censoring.

`abs`, `min`, `max`, and `relu` (built on `max`) are not smooth everywhere, and use a
documented subgradient convention rather than an approximation: at `abs`'s kink
(`x = 0`) the derivative — and, unlike away from the kink, every higher-order
derivative too — is `0`; at an exact tie in `min`/`max` (equal values, not merely
close), the result's derivative at every order is the elementwise average of both
operands'. `softplus` is `ln(1 + exp(x))`, and
`max(x, 0) + log1p(exp(-|x|))`, the same function, where `exp(x)` overflows; `log1p(exp(x))` takes
the same second form there, and keeps the digits of a value below `1e-16` that `softplus` rounds to
zero.

`select` — `{"op": "select", "cmp": "eq"|"gt"|"ge", "lhs", "rhs", "then", "otherwise"}` — picks
`then` when `lhs <cmp> rhs` holds and `otherwise` otherwise, and evaluates **only** the chosen
branch, so a domain error in the branch that does not apply (for instance the `log` of a
quantity that is only meaningful when the condition fails) never surfaces. The comparison is
decided on plain values and is not differentiated. That is exact rather than a subgradient
convention only because `lhs` and `rhs` may read nothing but constants, a declared covariate, the
event time (`time`, issue #303; inside dynamics the switch instant is stopped at, see "The event
time"), and the record's data (`observation`, `lloq`, `uloq`, `lag`, `has_lag`, `dt`, `summary`,
`has_summary`), which the compiler enforces: a condition that read a parameter, random
effect, prediction, or state would make the branch a discontinuous function of the
parameters, which the derivative contract does not cover, so such a model is rejected. The one
exception is a comparison of a clock with a parameter inside `generic_ode` dynamics, a switch at an
instant that moves with the parameters, whose derivatives the engine carries across it ("Switch
instants that move with the parameters"); the same comparison anywhere else is refused by name. `eq` is
exact floating-point equality, intended for integer-valued data (zero inflation). `select` is
legal inside likelihood expressions, individual-parameter definitions, and a `generic_ode`
component's `derivatives` alike (issue #187, Stages 1–2), where its tape lowering
(`TapeOp::Select`, `execute_tape_ops_in_range`) executes only the taken branch's own ops, exactly
preserving the domain-error-suppression contract. A `generic_ode` condition keyed on a `Smooth`-
imputed covariate is rejected explicitly at compile time (`reject_smooth_covariate_conditions`):
a smooth covariate can cross its threshold at an undeclared instant mid-segment, which nothing in
the tape/solver detects (no root-finding is wired into the ordinary segment drivers) — declare
the covariate `step_forward`/`step_backward` instead. `lbeta`, `lgamma_p`, `lgamma_q`,
`lgamma_ix`, `ln_lgamma_p`, `ln_lgamma_q`, `ln_lgamma_ix`, `ln_skew_normal_cdf`, and `logsumexp` remain legal only
inside likelihood expressions. `trigamma` has no such restriction: like `lgamma`/`digamma`, it is
legal anywhere an expression is.

`condition` — `{"op": "condition", "test_value", "<one of: less_than | less_than_or_equal_to |
greater_than | greater_than_or_equal_to | equal_to | not_equal_to>": <number>, "then",
"otherwise"}` — friendlier, structural sugar over `select` (issue #187): `test_value` is compared
against exactly one of the six threshold fields, and *which field is present* encodes the
comparison — never a DSL string embedded in a value (there is no `"condition": "lt(1)"`).
Compiling desugars it into the equivalent `select` before any other compiler pass runs
(`desugar_condition_sugar`), so it carries no evaluation, derivative, or tape-lowering code of its
own, is legal wherever `select` is legal, and never survives to appear in a compiled
`ExecutableModelPlan` (a reported/round-tripped model still shows the original `condition`, since
`compile()` restores the undesugared input on the plan). Exactly one threshold field must be set;
zero or several is a compile-time error. Example — an allometric exponent that switches at a
weight threshold:
```json
{
  "op": "condition",
  "test_value": {"op": "covariate", "id": "WT"},
  "greater_than_or_equal_to": 40.0,
  "then": {"op": "constant", "value": 0.75},
  "otherwise": {"op": "constant", "value": 1.0}
}
```

`categorical_select` — `{"op": "categorical_select", "covariate", "cmp": "eq"|"ne", "value":
<string>, "then", "otherwise"}` and its sugar `categorical_condition` — `{"op":
"categorical_condition", "covariate", "<one of: equal_to | not_equal_to>": <string>, "then",
"otherwise"}` — the categorical analogue of `select`/`condition` (issue #187, Stage 3): compares a
declared categorical covariate's resolved label against a string literal, never a nested
expression, since a label can never occupy an `Expression` slot reachable by arithmetic (unlike a
hypothetical freestanding categorical leaf, which would need defensive rejection from every
arithmetic operator instead). Unlike numeric `select`, a categorical comparison has no evaluator
support of its own inside an individual-parameter expression — `ExecutableModelPlan::
with_categorical_covariates` resolves it there, *before* any evaluator runs, by substituting
whichever branch its comparison picks (`resolve_categorical_selects`) — the bind-time analogue of
`desugar_condition_sugar`'s compile-time `select` rewrite. `categorical_condition` desugars into
`categorical_select` at compile time, same as `condition` into `select`.

Inside a `generic_ode` component's `derivatives` or an endpoint's likelihood, by contrast — where
substitution can never apply, since neither is resolved once per subject the way an individual
parameter is — `compile()` instead rewrites `categorical_select`/`categorical_condition` into
`select` comparing the new `categorical_covariate_equals` leaf (below) against `1.0` (issue #187,
Stage 3's remaining item; `desugar_categorical_selects_outside_individual_parameters`), reusing
`select`'s own tape lowering (Stage 2) and tree-walk support completely unchanged — a compiled
plan's `generic_ode` derivatives or likelihoods therefore never contain a surviving
`categorical_select` node, only `individual_parameter_definitions` can. A `generic_ode`'s tape
inlines every individual parameter its derivatives read, and is built once at compile time, so the
tape's own copy of those definitions takes the same rewrite (issue #391); the plan's
`individual_parameter_definitions` keep the select, resolved per subject as above for every other
evaluator. Either way a subject's level reaches the dynamics through the
`categorical_covariate_equals` leaf its binding sets. Wired into the
data-binding/CLI pipeline (issue #219): `mantra_data::CovariateDeclaration` accepts a `categorical`
value type (a declared `levels` list), a `v1alpha2` binding profile's `covariate_columns` may bind
a source column to one via `level_codes`, and `mantra_engine::covariates::bind_subject_covariates`
is the single
chokepoint every top-level per-subject entry point across `simulate`/`evaluate-population`/
diagnostics/information/fit calls to resolve both a numeric and a categorical covariate for one
subject; the three occasion-aware drive loops (`occasion_execution.rs`) bind their own subject
too, so occasion-only and group + occasion plans score every subject/group member at its own
covariate value (issue #262). Binding-time validation
(`mantra_engine::covariates::validate_plan_categorical_covariates`) additionally checks that every
literal the model compares a categorical covariate against is one of its declaration's own
`levels`.

`categorical_covariate_equals` — `{"op": "categorical_covariate_equals", "id": "...", "value":
"..."}` (issue #187, Stage 3's remaining item): 1.0 when declared categorical covariate `id`'s
currently-resolved label equals `value`, 0.0 otherwise — a genuine numeric *leaf*, not a
comparison, unlike `categorical_select`. It resolves through the exact same runtime `fixed` map as
`covariate`/`has_covariate_occurred`, keyed by a synthetic id deterministic in `(id, value)`
(`mantra_model::categorical_covariate_equality_synthetic_id`), so it carries zero new tape-lowering
or evaluator machinery of its own — this is the leaf that makes a categorical condition tape-
lowerable at all, and `categorical_select`/`categorical_condition` desugar into `select` comparing
this leaf against `1.0` outside individual-parameter expressions (above). May also be authored
directly, exactly like `has_covariate_occurred`, and is legal everywhere `covariate` is legal. A
series-backed (time-varying) categorical covariate resolves through this leaf via the ordinary
numeric series-covariate breakpoint queue (`mantra_engine::covariates::merged_series_breakpoints`),
legal for `generic_ode`/`one_compartment_linear`/`mammillary_linear` alike — matching a
series-backed numeric covariate's own three-kernel scope — except inside a likelihood expression,
where it is rejected by name (`mantra_engine::covariates::validate_plan_categorical_covariates`): a
likelihood is resolved once per record, not once per solver segment, and this landing does not
re-derive a categorical breakpoint's in-force value against arbitrary record times.

**Series-backed (time-varying) categorical covariates**, issue #187 Stage 3's own follow-up: a
`categorical_select`'s `covariate` id (inside an individual-parameter expression) or a
`categorical_covariate_equals`'s `id` (inside a `generic_ode` derivative) may resolve against a
declared **categorical event series** instead of a time-invariant declaration, exactly like a
plain numeric `covariate` leaf's own Stage 2 (below). Inside an individual-parameter expression,
`resolve_categorical_selects` is called again at each solver segment boundary with that segment's
currently-in-force level, substituting whichever branch the comparison newly picks; a call that
lacks a series-backed id's value defers that one node rather than rejecting it
(`ExecutableModelPlan::series_backed_categorical_covariates`), so a per-subject bind can resolve
every time-invariant node immediately while leaving series-backed ones for the per-segment
evaluator to finish — legal only for a `one_compartment_linear`/`mammillary_linear` kernel this
way, *not* `generic_ode`: `categorical_select` is eliminated by substitution and never
tape-lowered, and `generic_ode`'s tape is built once per subject, never re-substituted per solver
segment (`ExecutableModelPlan::series_scoped_categorical_parameters_for`). Inside a `generic_ode`
derivative directly, by contrast, `categorical_covariate_equals` resolves through the ordinary
numeric breakpoint queue (issue #187, Stage 3's remaining item) — legal for `generic_ode` too,
matching a series-backed numeric covariate's own three-kernel scope. Either way, only
`step_forward`/`step_backward` imputation is legal (`smooth` is rejected at binding time by name —
a label has no interpolation between two declared occurrences, unlike a continuous numeric value;
`mantra_engine::covariates::classify_plan_categorical_covariates`/
`merged_categorical_series_breakpoints`).

Example — a formulation-coded bioavailability difference:
```json
{
  "op": "categorical_condition",
  "covariate": "FORM",
  "equal_to": "iv",
  "then": {"op": "constant", "value": 1.0},
  "otherwise": {"op": "individual", "id": "F_oral"}
}
```

`has_covariate_occurred` — `{"op": "has_covariate_occurred", "id": "..."}` (issue #187 Stage 3's
marker item): 1.0 from the first declared occurrence of a declared **marker** event series onward,
0.0 before it and for the whole subject if the series never occurs. Unlike `categorical_select`,
this is a genuine numeric *leaf*, not a comparison — it resolves through the exact same runtime
`fixed` map as `covariate`/`fixed` (see `covariate`'s own entry above for why that distinction is
grammar-level only), with zero new evaluator or tape-lowering machinery of its own, and is legal
everywhere `covariate` is legal (individual-parameter definitions, a `generic_ode` component's
`derivatives`, and likelihood expressions alike) — including a `generic_ode` kernel, unlike
`categorical_select`, since it is a plain tape leaf rather than a substitution-eliminated node. `id`
is resolved against the bound event document's declared **marker** series, never checked by
`compile()` alone, exactly like `covariate`'s own id
(`mantra_engine::covariates::classify_plan_has_covariate_occurred` requires a declared `marker`
series with `Forbidden` missingness). A `Marker` *covariate* declaration itself stays rejected — a
time-invariant marker is a contradiction (`mantra_data::CovariateDeclaration`'s own doc comment) —
only a marker *series* has occurrence semantics meaningful enough to read. Because a marker's
occurrence time is inherently subject-data, not a compile-time fact, `has_covariate_occurred` is
always treated as series-scoped: `ExecutableModelPlan::series_scoped_parameters_for` traces it
through the identical reachability check a series-backed numeric covariate gets (rejecting an
`initial_state`/likelihood read of an individual parameter that transitively depends on one; a
`dose_values` read takes the marker in force at the dose's time, issue #237), and `mantra_engine::covariates::merged_series_breakpoints` folds a subject's (at most one)
occurrence breakpoint into the same numeric breakpoint queue a series-backed covariate uses, so
`one_compartment_linear`/`mammillary_linear`'s existing per-segment recompute and `generic_ode`'s
existing `apply_due_series_breakpoints` both pick it up with no kernel-specific code of their own.
Example — a marker-conditioned clearance step, e.g. anti-drug antibody (ADA) seroconversion
increasing clearance via immune-complex formation. The magnitude is a **fitted** structural
parameter (`ADA_CL_FACTOR`), never a literal: the whole point of reading `has_covariate_occurred`
through a declared parameter rather than baking a constant into the expression is that a model
should estimate how large a marker's effect is, not assert it (see `validation/
categorical_covariates/README.md`'s own worked recovery example, which learned this the hard way —
an earlier draft hardcoded a fixed, un-estimated effect):
```json
{
  "op": "multiply",
  "args": [
    {"op": "fixed", "id": "CL"},
    {"op": "add", "args": [
      {"op": "constant", "value": 1.0},
      {"op": "multiply", "args": [
        {"op": "fixed", "id": "ADA_CL_FACTOR"},
        {"op": "has_covariate_occurred", "id": "ADA"}
      ]}
    ]}
  ]
}
```

Compilation resolves the graph into an `ExecutableModelPlan`. The current executable
subset is exactly one structural component — the analytical linear one-compartment
kind (`one_compartment_linear`), the analytical linear mammillary kind
(`mammillary_linear`, issue #32), or a general, possibly nonlinear ODE component
(`generic_ode`, issue #29) — and one or more continuous endpoints on it (issue #46,
below), each using additive-normal, proportional-normal, combined-normal, power-normal,
combined-sd-normal, lognormal, transform-both-sides, sample-size-scaled (issue #188 adds
power-normal, combined-sd-normal, transform-both-sides — dTBS — and sample-size-scaled —
MBMA — to the built-in normal family; see [`likelihood-library.md`](likelihood-library.md))
or a discrete/TTE/custom or library `distribution` likelihood. The wire grammar uses arrays
so future joint
models do not require another container redesign, but the compiler rejects multiple
components as unsupported. It never drops them or executes only the first one.

**Censoring direction (issue #82).** A censored record is left (`y < lloq`), right (`y > uloq`) or
interval (`lloq < y < uloq`), and a `custom` likelihood scores it with the matching slot:
`censored_nll` (left, reads `lloq`), `right_censored_nll` (reads `uloq`) and
`interval_censored_nll` (reads both). A likelihood that defines no slot for a record's direction
returns an error naming the direction; the record is never treated as observed, skipped or scored
with another direction. The built-in Gaussian errors implement only left (BLQ) censoring and reject
right and interval records the same way, pointing at the `distribution` family `normal`, which has
all three. `exponential_tte` right-censors on `uloq` (`-ln S(t) = h * uloq`); it no longer reads
`lloq`.

**A hazard driven by the trajectory (issue #387).** `{"kind": "time_to_event", "end_of_follow_up":
<covariate id, optional>}` reads the endpoint's prediction (an output port or a compartment of the one
`generic_ode` component; a closed-form component is lowered to it) as the hazard at every time. The
compiler appends the cumulative hazard state `__time_to_event::<endpoint>` (`dH/dt` the hazard) and
compiles the likelihood to a state-reading `custom` (`H(T) - ln h(T)` for an event, `H(F)` for a
right censoring), with `LikelihoodFamily::TimeToEvent` and `CompiledEndpoint::time_to_event` naming the
state. An event record is an observation at its time with that time as its value; a censoring is
right-censored at its time with `uloq` that time; one scored record per subject, unless the fields of
"Event processes" below declare otherwise; aggregate records and resets are refused by name. The simulator draws the
event time along the solve and right-censors at the end of follow-up: a censored template's own time,
or the subject's `end_of_follow_up` covariate. `docs/likelihood-library.md` has the contract.

**Omega and sigma leaves (issue #97).** Two numeric leaves read the model's own variability
parameters, legal wherever an expression is legal, each with a mandatory `form` (no default, so the
variance and SD scales are never conflated):

- `{"op": "omega", "block": "IIV", "row": "ETA_CL", "col": "ETA_V", "form": "variance" | "sd"}` reads
  one cell of the **subject-level** block's covariance, named by effect (not index). `variance` is
  `Omega_ij` (variance on the diagonal, covariance off it, symmetric in `row`/`col`); `sd` is
  `sqrt(Omega_ii)` on the diagonal and the correlation `Omega_ij / sqrt(Omega_ii Omega_jj)` off it,
  and is an explicit error where a diagonal it needs is not positive. An occasion/period/group block,
  a block with per-class `random_effect_covariance_overrides`, and an unknown block or effect are
  explicit errors. The value follows `with_omega` (which recompiles). A `select` may not compare it.
- `{"op": "sigma", "id": "SIGMA_ADD", "form": "scale" | "variance"}` reads a **residual** parameter as
  declared (`scale`) or squared (`variance`); a structural parameter is an error (use `fixed`). It is
  sugar for `fixed` (and `multiply` of it by itself) and never reaches an evaluator. There is no
  off-diagonal sigma: residual parameters have no covariance structure.
  A plain `fixed` read of a residual parameter in an individual-parameter or component expression
  is a compile error (issue #241): the structural kernels do not seed residual coordinates, so it
  would be silently constant in every derivative. `fixed` inside the endpoint's own likelihood is
  unaffected.

*Derivative contract.* Both leaves are differentiated exactly through the default `Rtr` (dense and
implicit-adjoint Laplace gradient backends, every optimizer built on them, the exact Laplace
Hessian, and the third/fourth-order tensors behind the log-determinant), on the plain
single-level Laplace chain: one subject-level random-effect block, no occasion/period/group tier,
no `iov_lumped`, no `population_mixture`, no `hidden_markov_likelihood` endpoint.

- A `sigma` read is a function of the residual coordinate. The structural kernels seed
  `[fixed; eta]`, so the engine's joint derivative functions run them on a copy of the plan with one
  shadow `fixed` coordinate per read (`ExecutableModelPlan::with_structural_sigma_coordinates`),
  seeded through the residual coordinate's own chart, and fold each shadow axis onto the residual
  coordinate it shadows at every order (`HigherOrderDual::fold`, a plain sum).
- An `omega` read is a function of the covariance's log-Cholesky chart. Each free cell is promoted to
  an ordinary fixed coordinate on the identity chart (`with_omega_cell_coordinates`); the unchanged
  Laplace closures then return the exact partial gradient `g` and Hessian `H` in
  `[fixed; cells; residual; omega]`, and `mantra-information`'s `omega_cell_fold` composes them with
  the cell functions of the covariance, `grad F = T' g`, `Hess F = T' H T + sum_k g[cell k] Hess c_k`.
  Only first and second chart derivatives of a cell are needed. `same` replicas alias their source
  through the chart's expansion, and a cell inside a held group is a constant.

Every optimizer built on the Laplace closures reaches the same optimum through a read: dense
exact-Hessian `Rtr`, `Rtr` with the matrix-free Hessian-vector operator
(`--laplace-gradient-backend implicit-adjoint`, whose product is taken along the cell tangent and
pulled back with the cell functions' own curvature), the simultaneous optimizer (its joint blocks
and log-determinant jet fold the same way), and the quasi-Newton and first-order optimizers.

What is *not* differentiated is rejected by name rather than treated as a constant
(`mantra_engine::reject_free_omega_sigma_reads`): every information report (the expected-information
kinds assume the mean is free of `omega` and `sigma`; the `omega`/`residual` blocks of the fit's
trust-region metric accept a read but omit the `d(prediction)/d(omega, sigma)` term, exactly as the
metric already omits every cross-block term, and only shape the trust region, not where a fit
stops), the directional/adjoint sensitivity primitives, and every non-plain structure listed above.
A plain `fixed` read of a residual id outside its own likelihood remains a constant (the pre-#97
behaviour); use `sigma` to differentiate it.

*Worked examples.* `validation/omega_sigma_leaves/fixtures/` has runnable packages and cohorts using each leaf in each form (a mean-scale rate constant reading a covariance in variance and SD/correlation spellings, a mean-scale volume reading `sigma`), each beside its leaf-free control.

*Interop.* The PharmPy adapter maps an `omega` leaf to the covariance parameter of its cell
(`variance`), or to its exact algebraic function (`sd`: `sqrt(omega_ii)`; off the diagonal
`omega_ij / sqrt(omega_ii omega_jj)`, and a structural zero for an off-diagonal cell of a diagonal
block), and a `sigma` leaf to the residual parameter (squared for `variance`). Importing a PharmPy
statement that reads a covariance parameter or a residual parameter gives back an `omega`/`sigma`
leaf, never an unresolved `fixed` read. `mantra-reference` evaluates both leaves independently
(`reference_omega_leaf_value`, and the `sigma` forms in `reference_evaluate_expression`).

**Observed lag (issue #82, stage 6).** A likelihood expression may condition a record on the previous
observed value of the same subject and endpoint through three data leaves: `lag` (that value), `dt`
(the time elapsed since it) and `has_lag` (1 when the record has a lag, else 0). The lag rule is strict:
a record's lag is its **immediately preceding record** of that subject and endpoint, and only if that
record is an observation (included, uncensored). A first record, or one whose predecessor is missing,
excluded or censored, has no lag, so the chain restarts rather than skipping a record whose value is
unknown; nothing is merged or dropped. Reading `lag` or `dt` on a record without one is an explicit
error, never zero, so a likelihood must guard it with `select` on `has_lag` (`select` evaluates only the
taken branch). The chain runs over the whole subject, across occasions and resets, and is derived from
the subject's records before any kernel or adjoint chunk splits them. The lag is *data*: it never
depends on a parameter, prediction or random effect, so every eta derivative of a record's contribution
stays per-record. Only a plan whose likelihoods read a lag leaf derives lags; every other model, and
its reports, are unchanged. Conditioning on a latent state is the `hidden_markov_likelihood` kind (`docs/likelihood-library.md`, #82): there
the conditioning variable is not data, the likelihood is a subject-level forward-algorithm marginal, and the
lag leaves play no part. Its initial and transition logits may be expressions over structural-role parameters,
individual parameters, subject-level random effects and time-invariant covariates (issue #385,
`HiddenLogit::Expression`): each is lowered to a constant `generic_ode` state `__hidden_markov::<endpoint>::<n>`
started at a synthetic individual parameter of the same name, which the endpoint's `state_reads` carry on its
records (`CompiledHiddenMarkov::logit_states`, `CompiledHmmLogit::State`). Conditioning on a previous *prediction*
is not provided.

**Shared hidden chains (issue #386).** `scientific_model.hidden_markov_chains` (optional; absent, a
package keeps its bytes and hash) declares chains of the model's own: `{id, states, initial,
transitions | transition_rates, correlations}`, the tables written as a `hidden_markov_likelihood`'s
and the logits taking the same three forms (an expression logit is lowered to the state
`__hidden_markov::<chain>::<n>`, which every member endpoint's `state_reads` carry). An endpoint joins
one with `{"kind": "hidden_markov_member", "chain": ..., "emissions": [{"state": ..., "emission":
...}]}`, naming every state of the chain once. A correlation `{"members": [a, b], "states": [{"state":
..., "rho": ...}]}` names two distinct members whose emissions in each named state are `normal`
`distribution`s; `rho` is a `residual` parameter whose `bounded` domain lies within `[-1, 1]` (each
used once) or a constant strictly inside. The compiled plan holds `hidden_markov_chains:
Vec<CompiledHiddenMarkovChain>`: the chain's tables as a `CompiledCustomLikelihood` (family
`HiddenMarkovLikelihood`, its states' emissions sentinels), its members' endpoints and states, the
correlations with each member's location and scale expressions, and its `residual_range`. A chain is
a second owner of residual parameters (#46): its own follow every endpoint's in
`residual_parameter_ids`, before the residual relations' auxiliaries, and a parameter has one owner.
A member endpoint's likelihood compiles to a `custom` of family `HiddenMarkovMember` with
`MonteCarloScore` support and no per-record law. Refused by name: an undeclared chain, a duplicate, a
chain no endpoint joins, a member's state named twice or missing, a correlation of one member with
itself, of a non-member, of a non-`normal` emission or with a correlation outside `(-1, 1)`, model
composition of a package with a chain, and an inferred-occasion plan with one. In the engine a visit is
the members' scored records at one time; two records of one member at one time are an error, never a
merge.

**Aggregate records and summary statistics (issue #206).** A record may *summarize* an underlying
sample rather than be one observation of it, as in meta-analysis of summary data (MBMA). Such a
record is the distinct event kind `aggregate_observation` and the distinct record state
`aggregate`: it carries its own reported summary (the DV — a mean or a median) plus the further
numbers it reports about that sample, each typed against a `summary_statistics` declaration in the
event document (see [`data-binding.md`](data-binding.md)). Two data leaves read them: `summary`
(`{"op": "summary", "id": "n"}`) and `has_summary`, with exactly the `lag`/`has_lag` contract —
reading `summary` for a statistic the record does not report is an explicit error, never zero, so
a likelihood must guard it with `select` on `has_summary`. A statistic is *data*: it never depends
on a parameter, prediction or random effect, so every eta derivative of a record's contribution
stays per-record, and only a plan whose likelihoods read a summary leaf attaches them at all.

Aggregate-ness and censoring are orthogonal, so `aggregate_observation` carries its own
`direction`/`lloq`/`uloq`: a record with a reported `value` is an observed summary and may not also
carry limits; one without is a summary known only to lie beyond a reporting limit. Censoring of the
*underlying sample* — `m` of `n` observations below a threshold — is not this; it is reported as
declared statistics, because such a record still has an observed summary.

The pairing is checked in both directions and rejected by name: only a likelihood that scores
summaries may score an aggregate record (otherwise a summary of `n` observations would be read as
though it were one of them, wrong by a factor of `n` with nothing in the output to say so), and
such a likelihood may not score an ordinary record. Simulation draws an aggregate record from the
summary's own sampling distribution, and its declared statistics are design data carried over from
the template record, exactly as a censored record's limits are.

**Declared record values (issue #329).** An individual observation may carry declared numbers
beside its measurement (`record_values` in the event document, see
[`data-binding.md`](data-binding.md)): a known measurement SD, a per-record assay scale. Two data
leaves read them, `record_value` (`{"op": "record_value", "id": "sd"}`) and `has_record_value`,
with exactly the `summary`/`has_summary` contract: reading a value the record declared missing, or
one not declared for its endpoint, is an error naming the leaf, never zero, so a likelihood that
may meet one guards it with `select` on `has_record_value`. They are legal only inside likelihood
expressions (and a condition's data-only branches there); an individual parameter, a dynamic or an
event that reads one is refused. A record value is data: every derivative of a record's term stays
per-record, and only a plan whose likelihoods read one attaches them (`Prediction::record_values`,
keyed by source row and endpoint). The unit checker does not verify a record value's unit, which
the event document declares, and says so in its notes. A `custom` likelihood is the way to use
one, for instance a normal density at a known SD, in the authoring text form:

```text
custom(parameters = [], support = continuous,
  observed_nll = 0.5 * ((observation - prediction) / record_value(sd))
                     * ((observation - prediction) / record_value(sd))
                 + log(record_value(sd)) + 0.9189385332046727,
  fisher_weight = 1 / (record_value(sd) * record_value(sd)))
```

The residual is squared by a product: `^` is `pow`, which refuses a negative base. Simulation,
bands and diagnostics draw such a record from the law at its own values.

**Likelihood families, samplers and expected information (issue #82).** A compiled
non-Gaussian likelihood carries a typed `LikelihoodFamily` tag (`poisson`, `negative_binomial`,
`bernoulli_logit`, `exponential_tte`, or `custom` for a user-authored one). Simulation, closed-form
moments and reports dispatch on that tag, never on a display string. Stochastic simulation draws
each built-in family from its **exact** distribution (Poisson by Knuth multiplication below a mean
of 10 and Ahrens–Dieter gamma splitting above; negative binomial as the gamma–Poisson mixture;
gamma, beta and binomial samplers back them), not a rounded Gaussian. A plain `custom` likelihood
declares no sampler, so it is drawn by inverse CDF from the density it declares
(`observation_law`); an unnormalised or unlocatable density is an error. Its optional `support`
(`continuous` or `discrete`, issue #415) says whether that density is of a real-valued or an
integer-valued observation, and decides for every sampler and discrete-aware diagnostic. Omitted,
the density is classified as discrete when it sums to one over the integers and not over the
half-integers, and as continuous when it does not sum to one over the integers. A smooth density
whose scale exceeds about one sums to one over both, and so does a mass function continued
through `lgamma`, so that case is refused by name, asking for the declaration: it was once taken
for a mass function and drawn as integers. `transform_both_sides` and `sample_size_scaled` desugar
to a `custom` that declares `continuous`; a `mixed_likelihood` whose distribution components agree
takes their support. Every compiled likelihood also declares an
`ExpectedInformationSupport`: `ClosedForm` (built-ins, and a `custom` that supplies
`fisher_weight`), `UnitWeightDefault` (a `custom` without `fisher_weight`, the legacy weight of
`1.0`, explicitly labelled and not an information estimate), or `Unsupported(reason)`. Every
expected-information consumer (eta=0 and conditional-mode expected FIM, residual/Omega expected
information, matrix-free and occasion variants, data Fisher information) rejects an `Unsupported`
endpoint with an error naming the endpoint and the reason; observed-curvature and Monte Carlo paths
are unaffected.

**Multiple endpoints (issue #46).** Every endpoint names the component it reads, its
own `prediction` readout, and its own likelihood, so a parent/metabolite system can
be observed on both compartments (or two assays of one analyte can carry different
error models). Endpoint ids are unique, and endpoints must own **disjoint residual
parameters**: two endpoints referencing one residual parameter is rejected, because
the residual coordinate block is laid out endpoint by endpoint (`residual_parameter_ids()`
concatenates them in declared order) and a shared parameter would make each endpoint's
derivative attribution ambiguous. The endpoints are treated as **conditionally
independent given the random effects**: the conditional objective is exactly
`sum over records of nll_{endpoint(record)}(record) + prior(eta)`. Cross-endpoint
residual correlation ("declared correlation blocks") is not supported — it would be a
different, jointly-specified likelihood — and a per-record combined likelihood is a
property of one endpoint, not a multi-endpoint feature: mixtures, value inflation and
hurdles are the `mixed_likelihood` likelihood kind and a chain on the previous observed value is the
`observed_lag_likelihood` kind (`docs/likelihood-library.md`, #82); a latent state chain is the `hidden_markov_likelihood` kind (#82, stage 7). Each observation-class record (observed, censored, missing,
excluded) names its endpoint through the optional `endpoint` field of the events
document (`docs/data-binding.md`); omitting it is legal only when the model declares
exactly one endpoint, and an unknown id is an error in every case.

Multi-endpoint plans execute through every production path: simulation (including
stochastic simulation with per-endpoint noise), the conditional objective and its exact
eta, fixed-effect and residual derivatives through third order, the implicit Laplace
objective's conditional modes, per-endpoint diagnostics, every information operator
(expected, conditional Gauss-Newton, observed, Monte Carlo, matrix-free, residual-log and
the Laplace closures), every `mantra-fit` optimizer and the uncertainty report,
occasion-level and `iov_lumped` execution, the checkpointed adjoint (one output row per
endpoint), and the PharmPy adapter (one dependent variable and DVID per endpoint). Each
information and geometry record contribution names its endpoint, and an uncertainty
report names the endpoint that owns each residual coordinate. Information is a sum over
records, each weighted by its own endpoint's error model; no per-endpoint weighting of the
optimizer metric is applied (`validation/multi_endpoint/README.md` records the measured
scale of each endpoint's contribution as an open decision).

### Dose routes: one fixed route, or a route set (issue #259)

The route of a dose is a property of the *event*: the unified `dose` event carries
`administration: iv | extravascular`, and systemic PK is expected to be invariant to how
the drug was dosed. A `one_compartment_linear` component therefore declares its dose
routes in exactly one of two forms:

- the single-route form, `administration` (`iv_bolus`, `infusion` or
  `extravascular_first_order`, the last with the top-level `absorption_rate`), which
  fixes one route and keeps its historical, stricter acceptance (a legacy `iv_bolus`
  component rejects a finite-duration IV dose; a legacy `infusion` component also accepts
  a bolus); or
- the route set, `routes`, whose entries are the routes the component accepts, each chosen
  per dose event:

```json
{"kind": "one_compartment_linear", "id": "PK", "clearance": "CL_i", "volume": "V_i",
 "routes": {"iv": {}, "extravascular": {"absorption_rate": "Ka_i"}}}
```

`routes.iv` accepts an intravenous bolus and a finite-duration IV dose into `central`.
`routes.extravascular` accepts an instantaneous extravascular dose into the first-order
`depot` at `absorption_rate`; a finite-duration extravascular dose has no zero-order
absorption kernel here and stays an explicit error. The two forms are mutually exclusive
(declaring both, or neither, or an empty `routes`, is a compile error), and with `routes`
the absorption rate lives on `routes.extravascular`, so a top-level `absorption_rate` is
rejected. A dose of a route the component does not declare is an explicit validation error
naming the shape and what the declaration accepts; it is never coerced into another
route. The `depot` compartment exists exactly when an extravascular route is declared.

Each route may carry its own `dose_values` block (the sources of `amount`, `rate`,
`duration`, `lag` and `bioavailability`, see below), applied only to doses of that route.
This is what lets one model estimate an absolute bioavailability: with
`routes.extravascular.dose_values.bioavailability` an `Individual` source, `F` scales oral
doses and leaves intravenous doses alone, so a crossover separates clearance (intravenous
leg) from `F` (the oral leg's exposure ratio). A model-level `dose_values` block cannot be
combined with `routes` (there is no precedence between a model-level and a route-scoped
block), the per-kernel restrictions below apply to each route's block, and an event that
records a quantity its route sources from the model is the same explicit conflict as
before. `validation/multi_route/README.md` carries the crossover recovery evidence.

A `matrix_exponential` component declares its route set the same way, with a compartment
per route in place of the single `dose_compartment`:

```json
"routes": {"iv": {"compartment": "CentralParent"}, "extravascular": {"compartment": "Gut"}}
```

Each declared route accepts a bolus (a jump of the compartment's amount) and a finite-duration
dose (a constant inflow into the compartment's balance) of its own tag; the single-route
`dose_compartment` form keeps its historical acceptance (every bolus and finite dose of either
tag lands in that one compartment, and an instantaneous extravascular dose is an error). The
two forms are mutually exclusive.

A `generic_ode` component declares a route set as a `routes` dosing mode, each route naming
the compartment its doses land in:

```json
"dosing": {"mode": "routes", "iv": {"compartment": "Central"},
           "extravascular": {"kind": "direct", "compartment": "Depot"}}
```

A declared compartment route (`generic_ode` and `matrix_exponential` `iv`, and a `generic_ode`
`direct` extravascular route) may narrow the shapes it accepts with
`"shapes": {"instantaneous": bool, "finite": bool}` (issue #34). `instantaneous` is a bolus and
`finite` a finite-duration dose. It only removes shapes, it may not remove both, and it is omitted
by every package that does not use it. It is how an analytical kernel written as a `generic_ode`
(`mantra lower-model`, [`model-composition.md`](model-composition.md)) keeps the route table it
had, shape for shape.

An `iv` route and a `direct` extravascular route accept a bolus (a jump of the compartment's
amount) and a finite-duration dose (a constant inflow into the compartment's balance) of their
own tag, so an intravenous infusion into `Central` and an extravascular infusion into `Depot`
can be active at once; every derivative order, every integrator and the checkpointed adjoint
carry one inflow per compartment. The extravascular route may instead be
`{"kind": "transit", "target_compartment": ..., "rate": ..., "n": ..., "bioavailability": ...}`,
the transit input of the `transit` mode: extravascular doses enter through it, intravenous
doses land directly in the `iv` compartment (the legacy `transit` mode absorbs an intravenous
bolus through its transit history instead, a conflation kept for existing declarations and
documented as such), and a finite-duration extravascular dose is an explicit error because a
transit input has no continuous-infusion form. A directly-dosed route's `dose_values` may source
`amount` and `bioavailability` only, resolved for instantaneous doses at their nominal time
(issue #99): a finite-duration dose under any route-scoped source is an explicit error.

A `transit_absorption_linear` component declares `routes` with an optional `iv` entry (the
extravascular route is intrinsic: the transit input *is* the extravascular absorption):

```json
"routes": {"iv": {}}
```

Declaring `routes` makes the component strict. An extravascular dose enters the transit input as
before; an intravenous dose lands in `central` with no transit convolution — a bolus is the
disposition's impulse response `sum_j c_j e^{lambda_j t}`, and a finite-duration dose is that
response integrated over the infusion window (`sum_j c_j * running * (1 - e^{-mu_j running}) /
(mu_j running) * e^{lambda_j (t - end)}`, accurate as `mu_j running -> 0`); without an `iv`
entry an intravenous dose is an explicit error (`routes: {}` is the extravascular-only
declaration). A finite-duration extravascular dose has no transit-input form and stays an error.
The legacy declaration (no `routes`) keeps absorbing an intravenous bolus through its transit
history, a conflation documented here rather than tightened: existing datasets that dose a
transit model with `bolus_dose` keep their predictions. The intravenous route may source
`amount` and `bioavailability` (the extravascular route `amount` and `lag`) in its route-scoped
`dose_values`; an intravenous input starts at a data time, so a lag or duration that depends on a
model parameter, or a decision that moves it, is an explicit error. Occasion-aware execution of an
integer-`N` chain carries the same rules: the intravenous bolus is added to `central` rather than
the first stage, and an infusion is a constant-inflow column of the stage system's matrix
exponential.

The absorption-rate parameter is evaluated even when a dataset is intravenous-only: the
depot then stays exactly empty, so the derivative with respect to it is exactly zero. An
information operator over such a design carries an exact null direction on `log Ka`, which
`mantra identifiability` reports as a null direction rather than rejecting the design
(`validation/identifiability_design/README.md`). `routes` is an additive v1alpha5 field:
documents that omit it keep their canonical JSON and semantic hash, and v1alpha3/v1alpha4
packages cannot declare it. A route is selected per event by the dose record, never by a
decision variable in `mantra-design`; comparing routes is two event scenarios on one
model.

A `mammillary_linear` component generalizes `one_compartment_linear` to a central
compartment plus `peripherals` (an ordered list of `{clearance, volume}` pairs, one
per peripheral compartment connected only to the central compartment — no
peripheral-peripheral coupling). The central+peripheral rate matrix's characteristic
polynomial has degree `1 + peripherals.len()`, and by the Abel-Ruffini theorem only
degree ≤ 4 admits a general closed-form (radical) root solution, so the analytical
spectral kernel executes `0..=3` peripherals — a mathematical bound, not a convenience
cutoff. The authored component and its *execution backend* are separate (issue #92):
with four or more peripherals the same `mammillary_linear` component compiles, and the
compiled plan resolves it to a matrix-exponential backend that propagates the same rate
matrix (with the same dosing, route table, compartment names, `initial_state`/`reset`
semantics and `central / V` read-out) by the Padé exponential of its augmented
generator. The choice is made from the peripheral count alone, at compile time, never
by catching a numerical failure; depots never enter it. The package, its canonical
JSON and its semantic hash are unchanged — a formerly rejected model is now accepted,
and every already-valid package keeps its canonical form and results. The plan reports
the choice as a structured notice (`ExecutableModelPlan::compilation_notices`, code
`inferred_matrix_exponential_backend`, with the component id, authored kind, resolved
backend, peripheral count and reason), which `inspect-model` prints under `execution`,
the CLI writes once to stderr per command and a run bundle records as
`model.compilation_notices`. No capability requirement names the backend: the model
still declares the mammillary capability it uses. `transit_absorption_linear` keeps its
three-peripheral limit.

A `mammillary_linear` component's `dosing` field is a tagged union naming exactly
one of three mutually exclusive ways a dose is routed and kinetically processed
(issue #101). Earlier revisions of this grammar instead carried `administration`,
`depots`, and `absorption` as three simultaneously-present fields, which forced
`administration` to a meaningless `iv_bolus` placeholder whenever `depots`/
`absorption` actually owned routing — confusing to read, and inconsistent with
`generic_ode`'s already-correct pattern below. `dosing`'s three modes:

- `{"mode": "direct", "route": ...}` — no depot or absorption submodel: central
  receives the dose directly, exactly as `one_compartment_linear`'s own
  `administration` field does. `route` is `iv_bolus` or `infusion`;
  `extravascular_first_order` is not legal here — express first-order absorption
  as a single depot instead (`{"mode": "depot", "depots": [{"dosing": "bolus",
  ...}]}`). Requires at least one peripheral (a plain central-only IV model
  should use `one_compartment_linear` instead).
- `{"mode": "depot", "depots": [...]}` — one or more depot compartments
  (`{rate_constant, dosing, dose_fraction}`, each decaying first-order into
  `Central`) fully own dose routing and kinetics; `dosing` is `bolus`,
  `zero_order`, or `both`, naming which administered-dose event kind(s) the
  depot accepts, and `dose_fraction` is required whenever more than one depot is
  eligible for the same event kind. This is the generalization of the single
  first-order "gut" absorption compartment (one depot with `dosing: bolus`) to
  multiple parallel depots (dual/multi-depot absorption, dose split by
  `dose_fraction`); depots never target each other (no transit chains).
- `{"mode": "absorption", "model": ...}` — a closed-form absorption submodel (see
  below) fully owns dose routing and kinetics.
- `{"mode": "routes", "iv": {...}, "extravascular": {...}}` — a route set chosen per dose
  event (issue #259), the combination the single-route modes above cannot express.
  `iv` sends intravenous doses (a bolus or a finite-duration dose) to `Central`;
  `extravascular` names the handler that owns extravascular doses, either
  `{"kind": "depot", "depots": [...]}` (the `depot` mode's depots, with an optional
  route-scoped `dose_values`) or `{"kind": "absorption", "model": {...}}` (the `absorption`
  mode's submodel, which owns its own dose-value slots). At least one route must be declared;
  a dose of an undeclared route, or of a shape the handler does not take (a finite
  extravascular dose into bolus-only depots), is an explicit error. A route set executes as
  the single-route form it names plus the central intravenous input, so an intravenous-only
  design equals central-direct dosing and an extravascular-only design equals the legacy
  mode exactly; the route set is rejected by v1alpha3/v1alpha4 packages.
- `{"mode": "complex", "depots": [...], "absorption": {"dose_fraction": ..., "model": ...}}` —
  depots *and* an absorption submodel sharing each dose (issue #171, "complex" administration).
  Each instantaneous extravascular dose `A·F` (its amount and bioavailability, from the record or
  `dose_values`) arrives after its dose-level lag and is split: `absorption.dose_fraction` of it
  goes to the submodel, which absorbs it by its own closed form, and each depot's `dose_fraction`
  to that depot, which receives it at once or over its `release` and empties first-order into
  `Central`. The shares superpose on the disposition. The route-set form is
  `{"kind": "complex", "depots": [...], "absorption": {...}, "dose_values": {...}}` under
  `extravascular`, beside an optional `iv` route; its `dose_values` are route-scoped.

  | Share | Receives | Starts |
  |---|---|---|
  | submodel | `f_abs · A · F` (its event `amount` and `bioavailability` slots receive the share; an event `lag` adds nothing) | at arrival, plus the submodel's own lags |
  | depot without `release` | `f_j · A · F`, at once | at arrival |
  | depot with `release` | the constant rate `f_j · A · F / duration` | over `[arrival + lag, arrival + lag + duration]` |

  The fractions are checked at every dose: each must lie in `(0, 1)` and they must sum to one
  within `1e-9`, refused by name otherwise. The check is of values, so two fractions declared
  independently pass at a point where they happen to sum to one and fail at the first trial that
  moves them; declare one as the complement of the others (`F_TRANSIT = 1 - F_LATE`). This is
  stricter than `depot` mode, whose fractions are not checked to sum to one. A complex
  administration needs at least one depot, every depot is `dosing: bolus` with a `dose_fraction`,
  the submodel's `amount` and `bioavailability` are `event`, none of its other slots is
  event-supplied or event-scoped, a transit submodel declares no `bioavailability`, and `dose_values`
  may source `amount`, `bioavailability` and `lag` but not `rate` or `duration`: a complex dose is
  instantaneous, and a finite-duration extravascular dose is an explicit error. Compartments are
  `central`, `peripheral_1..P` and `depot_1..M`; an event-scoped parameter may also read the
  submodel's stages and `unabsorbed` (the submodel's share only).

A depot of the `depot` or `complex` mode, or of a depot route, may declare a **`release`** (issue
#171): `{"duration": SOURCE, "lag": SOURCE}`, literal or individual sources (`lag` omitted is zero).
The depot's share of an instantaneous dose then enters it at a constant rate over `duration`,
starting `lag` after the dose arrives, instead of all at once; a delayed-release share. Only a
`dosing: bolus` depot may declare one; an `event` or event-scoped source is refused (a dose record
carries no per-depot duration). A release window's edges carry the derivatives of their lag and
duration, so both are fitted like any other quantity. A reset during a release window is refused
(it has no declared meaning). Under occasion- or period-level effects the window's edges move as a
model lag does (issue #197; before it a release's sources had to be literals there).

Within one dose, central-direct dosing together with a depot remains an explicit capability boundary
that the tagged union makes inexpressible; what a route set adds is *per-event* selection among an
intravenous route and one extravascular handler, and what `complex` adds is a *per-dose* split
between depots and a submodel.

**Transit absorption in `mammillary_linear` (issue #171).** The `absorption` and `complex` modes
accept the `transit` submodel (`{"model": "transit", "rate": ..., "n": ..., "bioavailability":
...}`): the input density `Gamma(n, rate)` into `Central`, `transit_absorption_linear`'s own, with
`n` fixed or a fitted (continuous, Savic) shape, convolved with each disposition mode. In
`absorption` mode a dose's amount and lag come from its record (the submodel declares neither), a
finite-duration dose is refused, and `bioavailability`, when declared, is the submodel's own (a
record that also carries one is refused). It executes on the analytical spectral backend only: a
component with four or more peripherals, whose backend is the matrix exponential, is refused by name,
as is forcing that backend. A Gamma-density input has no state to carry across a change of
disposition, so a transit submodel under occasion- or period-level effects is refused at compile
time, and one in flight at a series-covariate breakpoint at run time.

Production execution (`mantra_engine::mammillary`, `validation/mammillary/README.md`)
is a closed-form evaluation generic over the same `DualNumber` contract as the
one-compartment kernel — Faddeev-LeVerrier characteristic-polynomial coefficients
(dimension-generic), closed-form quadratic/Cardano-cubic/Ferrari-quartic root
solvers (the only degree-specific step), and Sylvester's spectral-projector formula
for propagation (dimension-generic again) — giving the full first-through-fourth-order
sensitivity closure `DampedNewton`/`LaplaceContinuous` need, matching both other
kernels' capability.

The absorption contract uses the same fit-capable vocabulary as dose data:
`amount`, `rate`, `duration`, `lag`, and `bioavailability`. Each value has an explicit
source: `{ "source": "event" }`, `{ "source": "individual", "id": ... }`, or
`{ "source": "literal", "value": ... }`. There is no override precedence and no
model parameter named `infusion_*` or `bolus_*`. Supported forms are first-order,
zero-order, parallel pathways, `k0ka`, `k0ka_star`, and `transit` (above). K0KA applies zero-order absorption to fraction
`f0` for `duration`, then starts first-order absorption of `1-f0`; K0KA* derives
`rate = f0 / ((1-f0) duration)`. Fractions and bioavailability are applied once,
and every dose creates its own lagged history, so repeated and overlapping doses
remain distinct.

An `individual` dose-value source participates in the existing individual-parameter expression
graph and therefore supports fixed effects and IIV at this landing. Occasion-level effects are
never silently approximated as IIV (see below).

**Initial compartment amounts and reset events (issue #105).** Every structural component may
declare `"initial_state"`, a map from compartment name to an `InitialValueSource`:
`{"source": "literal", "value": 80.0}` or `{"source": "individual", "id": "A0_i"}`. The individual
form names an ordinary individual-parameter expression, so a typical value, covariate effects and
IIV (with exact first-, second- and third-order sensitivities in the joint `[fixed_log; eta]`
coordinate) enter through the same expression graph as every other individual quantity; a literal is
a constant with no sensitivity. Values are compartment **amounts** (never concentrations), finite
and non-negative. A declared initial state is not a steady-state condition — the compartment simply
starts at that amount at time zero — and a compartment that is not named starts at exactly zero. The
field is omitted from the canonical form when empty, so every existing package keeps its semantic
hash; v1alpha1-v1alpha4 documents cannot declare it.

Compartment names are fixed per kernel and resolved by `CompiledComponent::compartment_names`:
`generic_ode` and `matrix_exponential` use their declared `compartments`; the analytical kernels use
`central`, `peripheral_1..P` (declared order), and `depot` (`one_compartment_linear`, extravascular)
or `depot_1..M` (`mammillary_linear` with `depot` or `complex` dosing). Absorption-model stages
(`mammillary_linear` `absorption` dosing, `transit_absorption_linear`) are dose *history*, not
compartments, and are not addressable here; naming one, an unknown name, a negative or non-finite literal,
or an unresolved individual parameter is an explicit compile error, never a silent zero start. (They are
*readable* by an event-scoped parameter — see the model-sourced dose values below — which is a different
authority: `CompiledComponent::state_read_names` extends `compartment_names`.)

A `reset` event (`mantra.events/v1alpha5`, `{"kind": "reset", "compartments": [...]}`) sets the named
compartments (empty list: every compartment) back to their declared initial amounts, **evaluated at
the reset time**, or to zero where none is declared. It changes compartment amounts only: an infusion
in force continues (an infusion is an input process, not state). For the absorption kernels, whose
state is the dose history, a reset with an empty list discards the history of every earlier dose,
while a reset naming specific compartments leaves it in place; `transit_absorption_linear` is a pure
superposition with no persistent state, so it supports only the empty-list (full) reset and rejects a
named partial reset explicitly. A reset sharing a timestamp with any other state action requires an
explicit `order` on every such record — reset-then-dose and dose-then-reset are different states —
and CSV binding still rejects a `RESET` column, while a declared `EVID` code binds a reset row
(issue #495, `docs/data-binding.md` "Resets"): the bound document's `resets.to` says what the
source's reset meant, and one bound as `zero` is refused against a model that declares an initial
state.

**Steady-state resets (issue #495).** A reset of every compartment may carry a regimen:

```json
{"kind": "reset", "compartments": [], "steady_state": {
  "administration": "extravascular", "amount": 100.0, "interval": 12.0, "mode": "replace"}}
```

The state it sets is the one just before the reset had one dose of the regimen been given at every
`interval` for ever, the last one interval before it. The dose of that instant is a record of its own.
A dose reaches the state after its lag, so with a lag the state is a later point of the cycle, and an
infusion longer than what is left of the cycle continues after the reset. The regimen's lag, rate,
duration and bioavailability may be the model's own `dose_values`. A `rate` with no interval is a constant
infusion that ends at the reset.

- `mode: "replace"` sets the state and cancels what earlier doses left running or on its way.
  `mode: "add"` adds to the state in force, and earlier doses continue. It is superposition, so it is
  refused on a system that is not proved linear.
- On a linear system (`one_compartment_linear`, `mammillary_linear` dosed into central or into depots,
  `matrix_exponential`, a `generic_ode` proved affine) the state is `(I - Phi)^-1 b`, computed in the
  derivative carrier. On any other `generic_ode` it is found by Newton's method on one interval's map and
  certified by its residual and by the map's spectral radius; its derivatives are implicit at every order.
- What the implied doses read is evaluated once, at the reset. A covariate, a clock or an occasion effect
  that varies in the subject is refused unless the event says `history: "held_at_record"`.

Refused by name: a regimen with no periodic state, a lag not shorter than the interval, closed-form
Michaelis-Menten and zero-order elimination, transit and other absorption submodels (write the model as
a `generic_ode`), dynamics that read the event time, delayed states, model-triggered events, processed
values, a dose value that reads the state, a model-supplied infusion still running at the reset, and
the checkpointed and contracted adjoints. The factored joint pass refuses it too, and `--joint-pass auto`
then takes the direct one. A numerically integrated `generic_ode` refuses a `replace` that would cancel a
dose whose lag, rate or duration the model supplies. A command that changes a subject's doses (a dose
decision, an optimized regimen) refuses a subject with a steady-state reset, whose state would still be the
old dose's.

**State assignments (issue #329, slice 3).** A `generic_ode` component may declare named
`assignments`, each a map from states to values in the `initial_state` shape (a `literal` or an
`individual` parameter):

```json
"assignments": [{"id": "wash", "values": {"L": {"source": "literal", "value": 0.0}}}]
```

A reset event that names one, `{"kind": "reset", "assignment": "wash"}`, sets the states the
assignment names to its values, evaluated at the reset's time with the same seeding as an initial
value, so a value that reads parameters, random effects, covariates or the event time carries its
derivatives at every order; every state it does not name keeps its amount. The covariates are those
constant within the subject: a value that reads one that changes within it, directly or through
another individual parameter, is refused by name when the plan is bound to its events, as an
initial value is. It is otherwise a reset:
an infusion in force continues, and a reset sharing a time with another state action needs an
explicit `order`. This is how a protocol writes a period-start state assignment (PEtab v2's
condition table, a medium change, a washout to a set level): the values are part of the model, and
the event document says only when they apply. Compilation resolves each against the component's
states as it resolves the initial state, and refuses by name a duplicate id, an assignment with no
value, a state the component does not have, a negative or non-finite literal and an unresolved
individual parameter. An event naming both `compartments` and an `assignment` is refused when the
events load, and a reset to an assignment the model does not declare is refused naming the ones it
does. The directly dosed `generic_ode` forward passes apply it (value, first order, the joint second
and higher orders, on the integrator and the matrix-exponential backend alike), and so does the
checkpointed adjoint (issue #329, slice 5: the reset opens a chunk whose start carries the
assignment's forward-mode derivatives); the closed-form dose-history kernels and a transit-dosed
`generic_ode` refuse it by name. A reset anchor of a clock (#303) counts an assignment as resetting the states it names. A
composition refuses a child that declares assignments. The field is omitted when empty, so a package
without one keeps its bytes and semantic hash; a reader that predates it refuses the field and the
event's `assignment`. `mantra model add-assignment` and `remove-assignment` edit them, and a rename of
a state or an individual parameter reaches them. `crates/mantra-engine/tests/state_assignment.rs`
holds values and derivatives to the closed form on both backends; `crates/mantra-qsp/tests/
assignment.rs` holds a wash of a binding network to its conservation laws.

Execution status: every kernel above seeds and resets its baseline at every derivative order,
validated against independent algorithms (closed forms, the matrix-exponential kernel against
`mammillary_linear`, the diffsol `generic_ode` against the Lambert-W Michaelis-Menten form; see
`validation/initial_state/`). The checkpointed ODE adjoint (issue #129) carries `dy0/dtheta` and
handles a reset by splitting the subject into independent adjoint problems at the reset, never by
handing the reset to diffsol (its reset step does not give the exact gradient for a reset-to-baseline,
a singular state Jacobian, measured at ~1e-3 relative error). A full reset severs the chunks and their
gradients are summed; a *partial* reset chains them through the surviving compartments, seeding the
earlier chunk's end state with the downstream cotangent.
With occasion-level random effects a baseline may reference kappa: it is evaluated with the
occasion active at time zero and re-evaluated with the occasion active at each `reset`, so a reset
in a later occasion restores that occasion's baseline, not the first one's. Occasion switches alone
never redraw amounts. Under `iov_lumped`, inactive groups' etas (including any declared transform's
nonzero-at-origin output) are masked out of the baseline exactly as they are out of individual
parameters. Both are covered at value, first, second and directed third order for the analytical
one-compartment kernel and (value and second order) `generic_ode`; the occasion-aware `generic_ode`
path has no directed third-order route, which stays an explicit rejection.

**Model-sourced dose values and event-scoped parameters (issue #99).** A model may declare a
top-level `"dose_values"` block whose optional slots — `amount`, `rate`, `duration`, `lag`,
`bioavailability` — each take the same `DoseValueSource` the absorption models use:
`{"source": "event"}` (the default: the event record supplies the value, or its documented default),
`{"source": "individual", "id": ...}`, or `{"source": "literal", "value": ...}`. A slot sourced from
`individual` or `literal` is the model's value for **every** dose, so an event record that also
carries that slot is an error (`there is no override precedence`), never a silent merge. The block
applies to `one_compartment_linear`, `mammillary_linear` with `direct` or `depot` dosing,
`one_compartment_michaelis_menten`, `one_compartment_zero_order_elimination`, `matrix_exponential`,
and `generic_ode`, where a model lag moves the dose's jump, a model rate or duration or a `lag_spread`
enters as a dose input (issues #303, #326), and a recorded infusion of a model-sourced amount or
bioavailability enters as an input level of the right-hand side, or as the linear loop's own infusion on the
matrix exponential (issue #197); the value, first-, second- and higher-order forward paths, the directional
(JVP) primitive and the checkpointed adjoint all resolve them (issue #197; each refuses a `lag_spread` by
name). Beside a `mammillary_linear` `absorption` model it may source only the slots the
submodel does not declare (issue #197): none for `first_order`, `zero_order`, `parallel`, `k0ka` and
`k0ka_star`, which declare every slot themselves (a quantity has one declaration, never a precedence between
two; this refusal is the decided answer, not a gap), and `amount` and `lag` for the `transit` submodel,
exactly as a `transit_absorption_linear` component takes only `amount` and `lag` there (its bioavailability
is the transit model's own field). A route set's extravascular `absorption` route carries the same block as
its route-scoped `dose_values`. A submodel slot sourced from `individual` or `literal` beside a record that
carries the same quantity is refused as the block's are (`no override precedence`); it used to take the
model's value and ignore the record's. The absorption models' *own* dose values
(`first_order`, `zero_order`, `parallel`, `k0ka`, `k0ka_star`: amount, rate, duration, lag, bioavailability,
pathway fractions; and the transit model's `bioavailability`) may name an event-scoped parameter, resolved
once per dose (below).

Under **occasion- and period-level random effects** and `iov_lumped`, a dose belongs to the
(occasion, period) pair of its *nominal* record (issue #197; before it, to the occasion alone, and a
period-level block refused dose values outright) and is resolved from the pre-dose amounts under that
pair's own parameters (its kappas and period effects, or its group's masked eta and transform-masked
definitions — never a stale earlier occasion's), at every derivative order those loops support. A
model-sourced `lag`, `rate` or `duration` is carried there too, on every kernel: the lagged start or
the infusion's end is queued at an instant that moves with the parameters, and when the loop reaches
it, it switches back to the dose's own pair until the next record, exactly as for a recorded lag (on
the closed-form kernels a literal model lag is bitwise the recorded one; on `generic_ode` the instant
is a jump of the solve whose flows before and after it are those of the outgoing and the dose's pair).
A `generic_ode` `lag_spread` runs there as an inflow, switching no parameters. `iov_lumped` takes dose
values on every kernel its loops cover; a `generic_ode` has no `iov_lumped` path (issue #183) and
refuses them by name. Three cases are refused by name: a truncated occasion derivative scope (block
elimination, washout, lookahead) at an instant that moves, or at a deferred dose that lands in another
pair (the composed treatment falls back to the full-width pass); a moving instant on an occasion or
period boundary of a `mammillary_linear` component that carries an absorption history (the history is
folded at that boundary); and `lag_spread` under lumped effects.

An individual-parameter expression may read `{"op": "state", "id": ...}`, naming an addressable
compartment of the component (`CompiledComponent::compartment_names`, the same authority
`initial_state` uses — amounts, never concentrations; write `state / V` for a concentration) or, for the
absorption-history kernels, a readable absorption stage (below). Such a
parameter, and any parameter reaching it through `individual` links, is **event-scoped**: it has no
value until an event supplies the compartment amounts, so it is evaluated at the *nominal* time of the
event that consumes it, from the state *after every earlier event and before this one*, with a fresh
evaluation at every event (a value is never cached across events). It may only feed `dose_values`, an absorption model's own per-dose values, or a `mammillary_linear` depot's `dose_fraction` (the split of a dose
between parallel depots, fixed at the dose's nominal time and shared by an infusion's start and stop, so a
dose can be routed by how much of earlier doses is still in another depot); reaching it from a rate, volume, fraction, absorption parameter, `initial_state`, ODE right-hand side or
likelihood expression is a compile error, as is an event-scoped parameter that no dose source
consumes. A `lag` is evaluated at the nominal dose time and the dose is applied at `nominal + lag`
with every quantity fixed at that moment; an infusion's stop is scheduled at `start + duration`.

**Absorption-history kernels (issue #99).** `mammillary_linear` `absorption` dosing and
`transit_absorption_linear` keep a dose *history*. Each dose is resolved **once at its nominal time** into
its own history entry — F, amount, lag, rate or duration, and pathway fractions, each a derivative-carrying
value — so one subject's doses can carry different values; pathway fractions must sum to 1 *for each dose*
(an error, never a renormalization). The amounts a dose (or an observation-time evaluation) may read are
`central`, `peripheral_1..P` — each the propagated baseline plus every earlier dose's contribution, the same
sum a prediction is built from — and the absorption stages still unabsorbed at that time, summed over the
doses that have started absorbing (`e = t − nominal − lag ≥ 0`; a dose still in its lag is not yet in any
stage, like a lagged dose entering a depot at nominal + lag): `first_order` and `zero_order`: `absorption`
(`Δe^{-ka·e}`; `Δ(1 − e/dur)⁺`); `parallel`: `absorption_1..K` per pathway in declared order; `k0ka` and
`k0ka_star`: `absorption_zero` (`Δf0(1 − e/dur)⁺`) and `absorption_first` (`Δ(1−f0)`, committed from the
dose start but not decaying until `e = dur`, then `Δ(1−f0)e^{-ka(e−dur)}`); transit with an integer
literal `N`: `transit_1..transit_N` (`Δe^{-x}x^{j−1}/(j−1)!`, `x = ktr·e`). Every model also has the aggregate
`unabsorbed`, the sum of its stages; for a continuous transit shape (`Parameter`, or a non-integer literal) it
is the only name, `Δ·Q(N, x)` with `Q` the regularized upper incomplete gamma, differentiable in `N`.
**Readable is not resettable**: `initial_state` and `reset` still address only `central` and
`peripheral_k` (a stage name there is an unknown-compartment error). A full reset discards every earlier
dose, including one still in its lag; a partial reset of a mammillary absorption model keeps its documented
behavior (it resets the baseline-carried vector only), and transit rejects a partial reset. A model that
resolves doses at execution time reads the whole transit history (no pruning), so a read and a prediction agree
exactly; the statically lowered path prunes only doses whose remaining contribution is below 1e-15 of their
amount, by a bound that accounts for a slow transit rate as well as slow elimination (issue #196).

Dose event **times** are differentiable: when a lag or duration is a model quantity, the event time
carries its own derivative, so first-, second- and third-order sensitivities of every later
prediction flow through the timing (and through the state-dependent magnitude) exactly. Events that
end up simultaneous are ordered by the ordinary rule (time, explicit `order`, source row, an
infusion stop before a simultaneous start). An event-scoped parameter is also evaluable at
observation-like records and resets: `mantra_engine::simulate_subject_with_event_scoped_values` returns
its value at each such record, from the state after all earlier events (analytical kernels; value-level).
Validation lives in `validation/state_dependent_dosing/`.

**Occasion-level random effects (issue #52).** A random-effect block may declare `"level": {"occasion": {...}}`; subject-level blocks omit
`level`, so IIV-only packages keep their canonical form and semantic hash. Occasions are defined
by an **event-triggered rule**, never by a running dataset occasion column:

- `trigger` — `{"kind": "series_occurrence", "series": S}` (every record of declared event series
  S), `{"kind": "series_change", "series": S}` (every value change of S), or
  `{"kind": "dose"}` with at most one of `every_nth` (≥ 2), `administration_change`, or
  `tag_change` (a declared dose tag). The trigger record and every record ordered after it belong
  to the new occasion. So does a steady-state reset right before a dose that opens one, at the dose's
  time: it is that dose's history (issue #495). A kernel switches effects at the first record of the
  new occasion that it executes (a dose, an observation or a reset). A series record executes
  nothing, so where one declares an occasion before that record, the interval up to it runs under the
  previous occasion's effects. Put a dose, or a missing observation, at the boundary where the switch
  must be there.
- `sharing` — `{"mode": "independent"}` (a fresh draw per occasion) or
  `{"mode": "pooled_by_key", "key": ...}` (occasions with an equal key share one draw within a
  subject). The key must be read from the trigger's own source (`series_value` of the trigger
  series, `dose_tag` of the `tag_change` tag, or `administration` with `administration_change`);
  ordinal dose triggers cannot pool.
- `before_first_boundary` — required: `reject`, `own_occasion`, or `join_first`. It governs the
  doses and observations ordered before the first boundary; a series event or a time-invariant
  covariate value there carries no state action or likelihood term and joins the first occasion.
- `missing_value` — `reject` or `as_level`, only for rules reading a series value or dose tag;
  required whenever the bound declaration admits missing states.

At most one occasion-level block and exactly one subject-level block are supported. Occasion
effects are referenced by the ordinary `random_effect` expression leaf. A likelihood expression
that reaches an occasion effect, directly or through individual parameters, is rejected.
Series and dose-tag declarations live in `mantra.events/v1alpha5` event documents
([`data-binding.md`](data-binding.md)); `{"op": "covariate", "id": "..."}` reads a per-subject
value that may resolve against either kind of declaration — see below.

**Inferred occasion processes (issue #293, [`segmented-iov.md`](segmented-iov.md)).** A
random-effect block may declare `"level": {"inferred_occasion": {...}}`. Its effects are drawn once
per segment of a subject, and the segments' boundaries are latent. The block is the plan's one
occasion-level block, observed or inferred, and its effects are read by ordinary `random_effect`
leaves under the same likelihood-non-reachability rule.

It declares, with nothing defaulted:

- `max_breakpoints`: the bound on a subject's number of boundaries (at least 1);
- `count_law`:
  - `{"kind": "fixed", "probabilities": [...]}`: `max_breakpoints + 1` non-negative probabilities
    of `K = 0..max_breakpoints` summing to one;
  - `{"kind": "truncated_categorical", "initial": [...]}`: non-negative probabilities, fitted on
    the additive-log-ratio chart of the counts of positive probability, the last of them the
    reference (the population mixture's chart), a fit writing its estimate back; a zero holds a
    count on a face of the simplex, where a fit's estimate puts it when the minimum does
    (`docs/segmented-iov.md`);
- `location_law: {"kind": "uniform_over_admissible_cut_sets"}`;
- `inadmissible_count: renormalize | error`: what a count of positive mass that has no admissible
  cut set for a subject does.

Candidate cuts and the admissibility controls are an analysis request
(`mantra.segmentation-request/v1alpha1`), never part of the package. Compiled, the block is
`ExecutableModelPlan::occasion_block` with `boundaries: OccasionBoundaries::Inferred`.

The plan's latent structure is `segmented_occasion`. Every path that builds schedules from an
observed rule refuses it by name (`CompiledOccasionBlock::observed_rule`), as do `mantra fit`
without a segmentation request and `inspect-occasions`.

Compilation refuses it beside:

- a period-level or group-level block;
- `iov_lumped`;
- a `population_mixture`;
- a `frem` section;
- model-triggered events;
- a `hidden_markov_likelihood` endpoint.

**Period-level random effects (issue #81 Stage 2a).** A random-effect block may declare
`"level": {"period": {...}}`, using the exact same `OccasionRule` shape (`trigger`/`sharing`/
`before_first_boundary`/`missing_value`) as an occasion-level block, one tier deeper: a period
group is a boundary-rule-detected group nested *within* an occasion group, not within the whole
subject. A period-level block requires the model to also declare exactly one occasion-level
block — an orphaned period block (no occasion block present) is rejected — and at most one
period-level block is supported, bounding nesting at exactly three tiers (subject, occasion,
period) rather than NONMEM's unbounded `$LEVEL` chain (no cited use case needs a fourth tier).
Period effects are referenced by the ordinary `random_effect` expression leaf exactly like
occasion effects, and are subject to the same likelihood-non-reachability rule.

As of Stage 2a phase 4, a model declaring a period-level block on a Stage 2-supported kernel
(one-compartment analytical, `generic_ode`) compiles successfully; its
`ExecutableModelPlan::period_block`/`period_dimension()` are populated; kernel execution
(`mantra_engine::occasion_execution`, all three derivative orders, over a subject's real nested
`SubjectPeriodSchedule`) is genuinely period-aware; the declared prior
`Sigma_latent = Ω ⊕ (I_K ⊗ Π) ⊕ (I_M ⊗ Ρ)` (`mantra_engine::latent_prior::LatentPrior`) covers the
period-level `Ρ` tier; `occasion_information.rs`'s expected-information entry points sandwich a Rho
block the same way they already sandwich Pi; and the `OccasionPopulationTreatment::JointLaplace`
population objective/closure/experimental fitter (`mantra-fit`'s `occasion_fit.rs`, not part of the
production optimizer surface) all support a period block. That phase was `DerivativeScope::Full`
only.

Stage 2a phase 5 extended `DerivativeScope::Truncated` (`block_elimination.rs`, both
`BlockSearchDirection`s) and the `OccasionPopulationTreatment::Composed` treatment (screening,
structural marginalization, and both carriers) to a period block too, so `mantra diagnostics`'s
default occasion-aware path now supports one end to end — `ArrowSchur::nested_with_period`
combines an occasion group's own kappa with its nested periods' rho as one dense leaf, since the
data Hessian's kappa-rho coupling survives even though the prior itself has none.
`EstimatingEquationJacobian`'s `LookaheadJacobian` direction falls back to a dense solve for a
period-block model rather than its own block-forward-substitution fast path (the same system, an
interim cost rather than correctness limitation). Held-Rho (the analogue of issue #199's held-Pi)
is real too, mirroring held-Pi's own substrate and chart exactly. **This still does not reach
`mantra fit`**: `fit_with_optimizer` rejects every occasion-level model outright, period or not —
a separate, pre-existing limitation, not one this phase addresses.

Stage 2a phase 7 closed a gap phase 5 left open: a period's own washout truncation under
`Truncated` scope previously had no `dropped_carry_over_sensitivity`-style diagnostic, and
`CarryOverCheck` could not see it either, because a deeper `lookahead` widened only the kappa
window, never the period tail — a subject with real, uncaptured period-to-period carry-over
reported a clean check regardless. `DerivativeScope::Truncated` now carries its own
`period_lookahead`, a genuine sliding window over the *current occasion's* period groups (never
straddling an occasion boundary, since a period group belongs to exactly one occasion by
construction — `ArrowSchur::nested_with_period`'s per-occasion leaf structure is unaffected).
`CarryOverTracker` gained the period-tier counterpart of its existing kappa drop/shift mechanism,
and `CarryOverCheck`'s two variants widen the period window to the same depth as their own kappa
`lookahead` (1 for `LookaheadOneStep`, every period group of the subject's largest single occasion
for `FullWidthOneStep`). Production `block_elimination` itself stays at `period_lookahead = 0` —
bit-for-bit unchanged cost — only the recheck passes widen it.

**Group-level random effects (issue #81 axis 1).** A random-effect block may declare
`"level": {"group": {"covariate": "...", "parent": "..."?}}` — a random effect shared *above*
subject rather than nested below it, e.g. one draw per site or study in a meta-analysis.
`covariate` must name a declared, time-invariant categorical covariate with forbidden
missingness ([`data-binding.md`](data-binding.md)): the same declared-categorical-covariate
mechanism issues #219/#220 built for "which group is this subject in," reused here rather than a
new declaration kind — group membership is resolved once per subject, never inferred. `parent`,
when present, names another declared `Group`-level block's own `covariate`, chaining tiers
(subject → ... → this tier → parent tier → ...) to arbitrary depth — unlike `Occasion`/`Period`'s
deliberate two-tier cap, a meta-analysis's own nesting (arm → site → study → ...) is not bounded
in advance. Structural validation (`ScientificModel::group_blocks()`) requires every declared
`Group` block to name a distinct covariate, every `parent` reference to resolve to another
declared `Group` block (never itself, never undeclared), and the resulting parent graph to be
acyclic.

`compile()` resolves a structurally valid declaration into `ExecutableModelPlan::group_chain`
(`CompiledGroupTier` per tier, of whatever depth the declaration chains to), and
`mantra_engine::group_membership::resolve_group_membership` resolves which subjects share which
group draw against the real population. Production execution is narrower than the grammar: a
single, unparented group tier (`mantra_engine::group_membership::require_single_group_tier`) has
real support in stochastic simulation (`simulate_population_stochastic`, value-only — no
sensitivities), the population objective and fit (`mantra_information::group_population_closure`,
`mantra fit` on a group-level plan, via
`mantra_fit::group_fit::fit_trust_region_group`), and expected-information/uncertainty
reporting (`mantra_information::group_information`,
`estimate_group_parameter_uncertainty`). A chain deeper than one unparented tier (a single tree)
is fitted by the group-chain fitter (`mantra fit`, via
`mantra_fit::group_chain_fit::fit_trust_region_group_chain`, with
`estimate_group_chain_parameter_uncertainty`); a forest of unrelated root tiers is refused by name.
Group tiers of any depth in one tree also run beside an occasion block, with or without a period block
(issue #512): simulation, diagnostics (shrinkage by tier), information, fit
(`mantra_fit::group_occasion_fit`), uncertainty, and the modes `mantra evaluate-population` writes
for `outputs` and `metrics`.
An entry point written for subject-level effects alone, such as an eta-only optimizer, refuses a
group-bearing plan by name at any depth (`mantra_engine::reject_group_level_random_effects`). See
`validation/nested_random_effects/README.md`'s stage table for phase history and the motivating
meta-analysis scenario (issue #206's MBMA biomarker worked example, extended with a genuine
trial-level draw).

**Residual-error random-effect bindings (issue #81 axis 3).** `ScientificModel` may declare
`"residual_effects": [{"id", "scale", "effect"}, ...]`: `scale` names one of a closed-form
scalar endpoint's own residual-scale parameters (`additive_normal`/`proportional_normal`/
`combined_normal`/`power_normal`/`combined_sd_normal`/`log_normal` only — `custom` already has
full expression generality of its own, [`likelihood-library.md`](likelihood-library.md)), and
`effect` names any declared `RandomEffectBlock`'s own effect at any `RandomEffectLevel` —
composing directly with axis 1's `Group` level for the motivating between-study
residual-heterogeneity case, e.g. `sigma_prop_i = sigma_prop * exp(kappa_study)`.
`ResidualEffectBinding` reuses the random-effect substrate axis 1/2 already built rather than a
parallel "fixed value per covariate label" mechanism
(`validation/nested_random_effects/README.md` RQ4). Each `scale` and each `effect` may be claimed
by at most one binding.

A structurally valid `residual_effects` binding compiles (axis 3 phase 2): `compile()` resolves
each binding into a `CompiledResidualEffectBinding` (`ExecutableModelPlan::
residual_effect_bindings`), locating the bound residual scale (`endpoint`/`scale_index`, in
`likelihood_residual_parameter_ids` order) and the bound effect (`level`/`effect_index`, searching
`eta_ids`, then the occasion/period blocks' `kappa_ids`, then each `group_chain` tier's
`group_effect_ids` in turn — a `ResidualEffectLevel` tags which).

As of axis 3 phase 3, `ExecutableModelPlan::resolved_endpoint_residual` reads a resolved binding
during **stochastic simulation only**, for a `Subject`- or `Group`-level effect:
`scale_new = scale_base * exp(effect_value)`, the same multiplicative-log-scale composition an
individual parameter already uses for `eta`/`kappa`/a group draw.

As of axis 3 phases 4a/4b, a **`Subject`-level** binding is understood by the full conditional-NLL
value/gradient/Hessian/higher-order-derivative chain and by the default `Rtr` fit path:
`conditional_nll`, `conditional_nll_gradient_hessian`, `conditional_nll_joint_gradient_hessian`,
`conditional_nll_gradient`, `conditional_nll_joint_higher_order_derivatives`/
`conditional_nll_joint_third_order_derivatives`, `conditional_nll_joint_hessian_vector_jet`,
`subject_data_fisher_information`, and (transitively) `evaluate_subject_detailed`/
`evaluate_subject_seeded`/`evaluate_population_with_predicted_seed` all read a resolved binding via
`resolved_endpoint_residual`/`ResidualError::scale_value` and chain-rule through
`scaled_by_effect`'s `exp()` composition — second order by hand (reusing
`likelihood_derivatives`'s existing `[pred, sigma_1..sigma_r]` joint block, `reduce_joint_
derivatives_to_effects`), third/fourth order for free through `HigherOrderDual`'s own generic dual-
number arithmetic (`conditional_nll_joint_derivatives_through_order`'s `sigma_duals[a] =
sigma_duals[a].multiply_owned(&effect_dual.exp_owned())`). `mantra_fit::fit_with_optimizer`/
`fit_rtr` relax their guard for exactly this case, so `mantra fit` (default optimizer) fits a
Subject-level-binding model end to end; every other optimizer keeps its own independent guard.
As of axis 3 phases 5-10, a residual-effect binding at **any** `ResidualEffectLevel` —
`Subject`, `Occasion`, `Period`, or `Group(tier)` — alone or in the `Group`+`Occasion`
combination, is understood end to end: every `mantra-fit` `OptimizerKind` (`Rtr`/`Lbfgs`/
`Bfgs`/`Euclidean`/`NaturalGradient`/`Fisher`/`Rbfgs`/`JointSimultaneous`, including combined
with a fitted `population_mixture`), `mantra-information::information_decomposition` and
`mantra-geometry::analyze_geometry`'s two fixed-effect `InformationKind` variants, the
occasion-aware and group-aware (single-tier and multi-tier `group_chain`) experimental
fitters/uncertainty modules, and the group+occasion combination's own fitter/expected-
information/uncertainty modules (`fit_trust_region_group_occasion`/
`GroupOccasionMetricField`) all resolve the binding via `resolved_endpoint_residual`/
`resolved_endpoint_residual_occasion_aware` at each record's own active latent draw, rather
than rejecting it. No entry point silently drops a binding: a residual-effect binding combined
with a `hidden_markov_likelihood` endpoint is still an explicit rejection (that chain's own
contribution is not binding-aware), and the conditional-mode fixed-effect fallback
(`*_fixed_information_at_conditional_modes`) rejects a binding by name in every module, since
the shared per-record decomposition it uses has no per-record latent context to resolve one
against. Phase 11 adds a second, independent-effect recovery variant (the bound effect drives
only the residual scale, never the mean) alongside the original dual-purpose case, each with a
naive-control comparison. See `validation/nested_random_effects/README.md`'s stage table for
full phase history and evidence.

**Population mixtures (issue #175).** `population_mixture` is a second population-level
declaration, structurally independent of the occasion block above (a `population_mixture` and an
occasion-level random-effect block are mutually exclusive at compile time): `{"id", "classes":
[{"id", "random_effect_covariance_overrides"?}, ...], "weights"}`, at least two classes
(`check_structure`). A subject's marginal Laplace NLL is `-logsumexp_k(ln w_k -
laplace_nll_ik)` — each class's own conditional-mode evaluation, weighted by that class's mixing
probability and combined in log-space, not a continuous random effect and not treated as one.
`weights` is `{"kind": "fixed", "values": [...]}` (deterministic, e.g. quadrature weights, never
touched by the fitter) or `{"kind": "fit", "initial": [...]}` (K probabilities on the open
simplex, fit jointly on the additive-log-ratio chart, `initial` read as the starting iterate the
way `PopulationParameter.value` is for an ordinary fixed effect); both must sum to 1 within
tolerance and have one entry per class. A `MixtureClass` carries only what genuinely cannot ride
an ordinary expression leaf: an optional per-class override of a `RandomEffectBlock`'s covariance
matrix. What actually differs between classes — a typical value, a structural branch, anything
expression-valued — is authored directly in `individual_parameters`/`generic_ode`/likelihood
expressions via `mixture_select`/`mixture_condition`, reusing issue #187's `categorical_select`
shape rather than a parallel per-class override table:

- `mixture_select` — `{"op": "mixture_select", "mixture": M, "class": C, "then", "otherwise"}`,
  `CategoricalSelect`'s direct structural sibling, except the "label" being compared is decided by
  the engine's own per-class evaluation sweep rather than resolved from a bound data covariate.
- `mixture_condition` — `{"op": "mixture_condition", "mixture": M, "equal_to"|"not_equal_to": C,
  "then", "otherwise"}`, exactly one of `equal_to`/`not_equal_to` present, the mixture analogue of
  `categorical_condition`, desugared by the same sugar pass.

Unlike `categorical_select` (which needs two separate desugar passes for its two legal contexts),
`compile()` desugars every `mixture_select`/`mixture_condition` into `select` compared against a
new numeric leaf, `MixtureClassEquals { mixture, class }`, **unconditionally, everywhere** —
`individual_parameters`, `generic_ode` derivatives, and likelihood expressions alike, one desugar
path rather than two — since "which class is this evaluation pass" is always an engine-driven
sweep variable (exactly one class's synthetic id seeded at `1.0`, every sibling's at `0.0`, each
pass), never a per-subject data binding the way a categorical covariate is. Neither `mixture_select`
nor `mixture_condition` (nor `MixtureClassEquals`'s own construction) survives to appear in a
compiled `ExecutableModelPlan`.

`gauss_hermite_cohort` is compact sugar for the paper's (Krzyzanski 2026, cited in issue #175) "N-cohort"
convenience: `{"id", "parameters": [{"typical_value", "spread", "order"}, ...]}`, at least one
entry, desugars at compile time into a `population_mixture` whose classes sit at the exact
Gauss-Hermite quadrature nodes (`theta + sqrt(2)*omega*xi_i`) and whose `weights` are the exact
quadrature weights (`Fixed`, closed-form via the Golub-Welsch algorithm for arbitrary order — never
fit). `typical_value` names an existing structural parameter (theta) already referenced by
`Expression::Fixed` somewhere in `individual_parameters`; `spread` is a new or existing
`ParameterDomain::Positive` structural parameter (omega) — an ordinary fit parameter, not part of
any `RandomEffectBlock`. Multiple `parameters` entries produce the tensor-product `N1×N2×...`-cohort
(paper Eq. 19) as one mixture with product weights, not interacting mixtures — v1 requires the
underlying random effects to stay independent (no off-diagonal covariance among the cohorted
parameters' own blocks); `compile()` rejects a correlated pair explicitly rather than silently
ignoring the correlation.

**Declared covariates (issue #60, all three stages shipped).** `{"op": "covariate", "id": "..."}`
reads a declared per-subject value — data, never a function of the parameters, exactly like `lag`/
`summary` in that sense, but unlike them it is legal *everywhere* an expression is legal
(individual-parameter definitions, a `generic_ode` component's `derivatives`, and likelihood
expressions alike), not only inside a likelihood: a covariate carries no derivative to get wrong
regardless of where it's read, so none of the likelihood-only restrictions apply to it. `compile()`
cannot check `id` against anything — the model and the bound event document are separate artifacts,
exactly like an `Endpoint` id — so a `covariate` reference is unconditionally legal at compile
time; existence, which kind of declaration it names, and that its declared missingness is
`forbidden` are all checked once a population is bound
(`mantra_engine::covariates::validate_plan_against_declarations`/`classify_plan_covariates`),
mirroring `occasions::validate_rule_against_declarations`'s role for occasion rules. A covariate
whose declaration admits a missing state cannot yet be read directly: `select`/`condition` (issue
#187, Stage 1) let a model branch on a covariate's *value*, but there is still no leaf for whether
one was even supplied — that gap is unresolved (a future stage, not this one) — so the declaration
itself must be `forbidden`-missingness to be read this way.

An `id` resolves one of two ways:

- **Time-invariant (Stage 1)** — a `CovariateDeclaration` with a `numeric` value: one frozen value
  per subject. Resolves through the exact same runtime lookup as `fixed` (both are
  per-subject-constant values, differing only in where their value comes from), needing no new
  evaluator plumbing: `ExecutableModelPlan::with_covariates` binds a subject's resolved values onto
  a plan (mirroring `with_chart_scale`/`with_pi`'s "clone, set one field" shape), called once per
  subject exactly like `eta` is supplied once per subject. A covariate id that collides with a
  declared `PopulationParameter` id is rejected explicitly by `with_covariates`, since both would
  otherwise resolve through the same map. A `CovariateDeclaration` with a `categorical` value
  instead feeds `categorical_select`/`categorical_condition` above, not this `covariate` leaf —
  the two value types are mutually exclusive per declared id, and `categorical_select` reads the
  declaration's `covariate` reference directly rather than through a runtime leaf.
- **Time-varying (Stages 2/3)** — a numeric `SeriesDeclaration` (`Marker`/`Categorical` series
  rejected for *this* leaf — a `categorical` series instead backs a `categorical_select` node,
  covered above, its own follow-up to issue #187 Stage 3; a `Marker` series instead backs
  `has_covariate_occurred`, below, issue #187 Stage 3's own marker item). Legal only from a
  *structural kernel parameter* (`one_compartment_linear`, `mammillary_linear`, or `generic_ode`'s
  `derivatives`) or from a `dose_values` source (issue #237: the dose scheduler evaluates the dose
  with the covariate values in force at the dose's time, every series record at or before it, the
  rule the kernels apply to a structural parameter at the same instant; the absorption phase-time
  cut list, the mammillary complex-dosing split and the transit history refuse it by name) —
  `ExecutableModelPlan::series_scoped_parameters_for` rejects a series-backed read from an
  `initial_state` source, a state assignment or a likelihood expression, each resolved once (at
  t=0, at its reset, or per record) rather than once per solver segment. A series-backed
  *categorical* covariate reaching a `dose_values` source is still refused (`series_scoped_categorical_parameters_for`); code it as a numeric series
  (`0`/`1`) to feed a dose. Its value at an arbitrary
  query time is determined by the *model's own* declared `imputation`
  (`ScientificModel.covariates: [{id, imputation}]`, default `step_forward` for any id the model
  doesn't list) — deliberately **not** a property of the event document's `SeriesDeclaration`: the
  event document only ever declares *whether* a covariate is time-varying and what its raw declared
  occurrences are (a fact about what was measured), never how to read between them (a modeling
  assumption), matching AGENTS.md's model/data-binding separation invariant. `compile()` rejects an
  id declared more than once in `covariates`; an id declared but never read, or one that ends up
  resolving as time-invariant rather than series-backed at binding time, is legal but inert.
  `ExecutableModelPlan::covariate_imputations: BTreeMap<SemanticId, SeriesImputation>` carries this
  straight from `compile()` — no data binding needed, unlike `series_backed_covariates` itself.
  - `step_forward` (LOCF) — in force from its own declared record onward; querying before the
    first record is an explicit error (nothing to carry forward from yet).
  - `step_backward` (NOCB) — the structural mirror: in force from the *previous* declared record
    onward, so the leading gap `step_forward` cannot resolve is well-defined instead; both extend
    flat past the last record.
  - `smooth` — interpolation between consecutive declared points along a declared `curve`
    (`{"smooth": {"curve": "linear" | "log"}}`; `curve` optional, defaulting to `linear`), flat
    before the first and after the last (an explicit nonsmooth-at-the-declared-points convention,
    like `abs`/`min`/`max`'s own kink convention, not an approximation of a hidden curve) —
    deliberately not the full flexibility of an arbitrary user-supplied smoothing function, just a
    plain toggle between the two shapes real covariate data actually takes:
    - `linear` — arithmetic interpolation, `v0 + (v1 - v0) * frac`.
    - `log` — geometric interpolation: interpolates `ln(value)` arithmetically, then exponentiates
      back — a constant *proportional*, not additive, rate of change between declared points.
      Requires every declared point strictly positive; a non-positive one is an explicit
      binding-time error naming the covariate. Computed via a stable log-ratio (`ln_1p` on the
      relative difference) and a stable reconstruction (`exp_m1` on the scaled log-ratio), not the
      naive `v0 * exp(frac * (v1.ln() - v0.ln()))`, which loses the entire declared difference to
      cancellation once two declared points are close enough (`crates/mantra-engine/src/covariates.rs`'s
      `SeriesInterpolator::value_at` doc comment has the concrete collapse case).

    `generic_ode` evaluates `smooth` as a genuine continuous function of integration time inside
    the right-hand side, across every driver — first-order (`ForwardValue`; `simulate`/
    `evaluate-population`/diagnostics/information, and `mantra fit --eta-optimizer
    fisher-scoring`) and, since issues #215/#217, the `DampedNewton` (fit's default eta-optimizer)
    and joint higher-order drivers too. `one_compartment_linear`/`mammillary_linear` have no
    continuously-varying-coefficient solution form, so they instead resample the interpolation
    (whichever `curve`) at every one of the subject's own event times — a genuine, named
    approximation the CLI warns about, never applies silently.

  `step_forward`/`step_backward` both resolve through one time-ordered per-subject breakpoint
  queue (`mantra_engine::covariates::merged_series_breakpoints`) that a per-segment kernel
  evaluator drains as it advances — `generic_ode` gains solver-segment breakpoints at each change
  (`mantra_engine::ode`'s `apply_due_series_breakpoints`, chaining state continuously across the
  boundary exactly like a `reset` chunk boundary already does); the two analytical kernels chain
  per-segment closed-form coefficients the same way.

  Example — declaring `WT` as NOCB (`step_backward`) rather than the `step_forward` (LOCF) default,
  on `ScientificModel` itself (never the event document, which only ever declares the raw
  occurrences — see the model/data-binding separation above):
  ```json
  {
    "covariates": [
      {"id": "WT", "imputation": "step_backward"}
    ]
  }
  ```
  An id the model doesn't list here still resolves — as `step_forward`, the struct's `#[default]`
  variant — so this array only ever needs an entry for an id that deliberately overrides that
  default (`step_backward`) or that needs `smooth`'s own `{"smooth": {"curve": ...}}` shape (the
  bare-string wire form above is exactly `step_forward`/`step_backward`'s own; `smooth` is the one
  variant that isn't a bare string, since its `curve` toggle needs somewhere to live).

See `validation/covariates/README.md` (Stage 1) and `validation/covariates_time_varying/README.md`
(Stage 2) for worked recovery examples and naive-control comparisons.

**Execution status.** Occasion-level packages load, validate (every reference, uniqueness,
covariance, and zero-point evaluation check), and hash. `compile()` populates `occasion_block` for
the analytical one-compartment kernel, `generic_ode`, and (issue #100) the Michaelis-Menten,
zero-order-elimination, `mammillary_linear` (direct and depot dosing) and `matrix_exponential`
kernels. Those four run their own forward loop under an occasion drive that integrates each
interval under the outgoing (occasion, period) pair's parameters and reseeds at the boundary, so a
value run, the second-order pass (gradient and Hessian over `[fixed_log; eta; kappa per group;
period per group; group]`, which is what Laplace, the joint Jacobian, information, fit and fitted
`conditional_modes` are built from) and the output trace share one loop and differ in seeding only.
The second-order pass runs at the subject's global width (the `Full` derivative scope, exact
carry-over); the truncated scopes (block elimination, washout, lookahead) drop carried derivative
blocks by per-kernel state bookkeeping and stay explicit rejections for these four kernels.
Of these four only `mammillary_linear` reads a series-backed covariate, and it executes it under
occasion draws, reseeding the pair in force at each covariate breakpoint (issue #245); binding
rejects one for the other three (`series_scoped_parameters_for`) rather than ignoring it.

*Transit absorption under occasion draws (issue #100).* The ordinary transit kernel keeps no
absorption state (a closed-form sum of Erlang convolutions over the dose history under one
parameter set), so it has nothing to hand to the next occasion. An integer, fixed stage count `N`
(1 to `MAX_TRANSIT_STAGES_UNDER_OCCASIONS`, currently 16) is a chain of first-order compartments,
so under an occasion or period drive the component runs as one linear system over `[central,
peripherals, stage_1..stage_N]` (`mantra_engine::staged_absorption`): a dose adds `F * amount` to
the first stage, each boundary swaps the system matrix and carries every amount across it, and one
loop serves every derivative order. **Semantics:** amounts already in the chain follow the
incoming occasion's `ktr` (a rate constant of the chain's compartments, exactly as a depot's rate
constant is), which is the model a `generic_ode` stage chain with occasion effects on `ktr` states;
freezing each dose's `ktr` at its dose time would be a different model. The `generic_ode` chain is
the independent oracle, and with equal draws in every occasion the chain reproduces the ordinary
closed-form kernel. A fitted continuous shape (a Gamma density, no finite stage state), a fractional
`n` and a chain above the cap are compile-time rejections by kernel name. Finite-duration doses into a
transit input (an intravenous infusion of a declared route set excepted), a partial `reset` and a
model-sourced lag are rejected as in the ordinary kernel and the occasion dose rules.

*Absorption-model dosing on `mammillary_linear` under occasion draws (issue #100).* Here each dose
carries its own rate, lag and duration, resolved once at its nominal time (often event-supplied), so
the semantics are **frozen at dose**: a dose keeps the kinetics of the occasion it was given in, and
only the disposition it feeds changes at a boundary. The carry-over is exact and needs no new state
dimension. At a boundary the contribution of every dose so far is folded into the disposition state
vector, and each live dose is re-expressed as the inputs that remain: a first-order depot's
remaining content is a fresh first-order input at the boundary with the same rate, a zero-order
reservoir a shorter input at the same rate, a `parallel` dose one such input per pathway, a
`k0ka`/`k0ka_star` dose its zero-order remainder plus its first-order share (held until the phase
ends, or already decaying), and a dose still inside its lag keeps its start. The carried inputs
reproduce the original's input after the boundary exactly and carry its derivatives through the
elapsed time, and stage reads (`absorption`, `absorption_zero`, ...) are preserved. The independent
oracle is a fine-step RK4 of the disposition driven by every dose's own frozen input. A transit
stage chain is the one place this document uses compartmental semantics instead, because the
transit rate is a single per-subject parameter rather than a per-dose value. `mantra inspect-occasions` resolves the occasion schedule; `mantra diagnostics` and
`mantra fit` on an occasion-level plan (issue #185; `mantra fit-occasion` until then) surface
occasion-aware population evaluation, kappa shrinkage diagnostics, and fitting (issue #52 Stage 4)
— see `validation/iov/README.md` for the full staged history.

**Covariance replication ("same"; issues #98, #186).** A random-effect block may declare `"same"`:
a list of groups, each naming a free `source` sub-block (an ordered list of this block's own
`effects` ids) and one or more same-length `replicas` sub-blocks. A replica's within-block
covariance is required to already equal `source`'s, position-for-position, and its covariance with
every other effect in the block — `source`, sibling replicas, and unrelated effects alike — is
required to be exactly `0`; either violated declaration is rejected, and so is reusing an id across
more than one group's `source`/`replicas` (which would make a replica-of-a-replica chain
representable). Fitting treats a replica's sub-block as derived, not independently estimated: the
Omega log-Cholesky chart's free coordinate count drops to the non-replica dimension, and every
expected-information/uncertainty computation reduces and re-expands through it accordingly. A
replica's reported natural value and standard error are an exact, honest copy of its source's —
never omitted, never fabricated as independent; a forced-zero cross term is reported as such, not
folded into either the independent or tied case. Every replica id remains its own declared,
individually addressable random effect (own row/column, own empirical Bayes estimate) — `same`
changes fitting treatment only, never merges identifiers. `same` on an occasion-level block is
rejected as unsupported; this landing covers only the subject-level Omega chart. The exact Laplace
closure's Omega chart derivatives (`FullImplicitClosure`/`ImplicitAdjoint` gradient backends,
`OmegaPrecomputedDerivatives::for_omega`) build the log-Cholesky chart on the free (non-replica)
submatrix and expand each Jacobian column/Hessian slice back to the full shape through the same
reduced/expanded linear map the fitting coordinate round-trip and expected-information/uncertainty
reporting paths use, so every `mantra fit` optimizer can fit a model declaring `same` — it can be
declared, validated, simulated, diagnosed, fit, and reported on around either a fitted or an
externally-supplied parameter point (see `validation/covariance_replication/README.md`). This is
issue #98's "same" convenience for whole diagonal sub-blocks; its other relations, and those
between population parameters, are declared under "Parameter relations (issue #98)" below.

**Lumped-eta IOV (issue #183).** A model may declare `ScientificModel.iov_lumped`, a list of
`IovLumpedDeclaration`s: each names the driven individual parameter, reuses `OccasionRule` for
occasion-boundary detection only, a declared **maximum** occasion-group count `max_groups`, and
exactly `max_groups` `group_etas` — ordinary subject-level etas, one per occasion group,
ordinal-ordered. This is a lighter-weight alternative to an occasion-level block for small, known
occasion counts: with no occasion-level block beside it, it is an ordinary Omega/eta plan
everywhere except execution, which masks every occasion
group's eta except the one active for a given record to zero (seeded as a dual *constant*, so it
contributes zero derivative, not merely a zero value) and re-evaluates the individual-parameter
expression per occasion segment, carrying ODE state continuously across segment boundaries. A
subject whose realized occasion count exceeds a declaration's `max_groups` is a hard error, never
truncated or pooled. Pair with `same` to tie `group_etas[1..]` back to `group_etas[0]` so every
group shares one fitted variance (`compile()` cross-checks that the tie, when declared, covers
every group).

Lumped effects may stand beside an occasion-level block, and a period-level one (issue #512). The
model is then an occasion model: it is evaluated, simulated, diagnosed and fitted by the occasion
paths, and each occasion reads its own lumped effect and the block's. Its lumped variance is a tied
Omega coordinate and the block's variance a Pi coordinate. Compilation refuses by name:

- a lumped rule that is not the block's own, because each subject is run over one occasion schedule;
- inferred occasion boundaries, because a lumped effect belongs to an occasion that is known;
- a model that runs as a `generic_ode`, whose integrators seed a subject effect once for all
  occasions (this includes a closed form that compiles to one, as model-triggered events beside an
  occasion block make it);
- a group-level block, because no group-level evaluation reads a lumped effect.

A subject with more occasions than `max_groups` fails by name, as it does without the block.

An occasion eta may covary only with the etas of its own occasion on other parameters (issue #506).
A block with no `structure` estimates every covariance, and `same` fixes only the later occasions'
at zero, so the first occasion's eta would covary with the subject effects and the others could not:
with IIV and IOV on one parameter, its variance would differ between the first occasion and the
rest. `compile()` refuses such a model, naming the pair and a block-diagonal `structure` that
compiles. Two parameters' etas of one occasion may share a group where one `same` group ties them
together, `source: [CL_1, V_1]`, `replicas: [[CL_2, V_2]]`, or where nothing is tied; under separate
ties the later occasions could not have the covariance, and it is refused too. `mantra model
add-iov-lumped` writes the effects, the tie, the structure and the declaration.

**Execution status.** Masked-eta execution and its sensitivities reach every derivative order for
the one-compartment analytical kernel and (issue #100) the Michaelis-Menten, zero-order-elimination,
`mammillary_linear` (every dosing mode), `matrix_exponential` and integer-stage transit kernels,
whose own forward loops run under the lumped schedule and reseed with the masked seeds of the
incoming group at each boundary (`generic_ode` stays an explicit rejection under `iov_lumped`;
model-sourced `dose_values` with `iov_lumped` remain one-compartment
only, above), except the raw first-order
`simulate_subject_with_sensitivities`, which stays guarded (occasion-block models reject it too).
`conditional_nll_gradient` and `subject_data_fisher_information` dispatch to the masked first-order
path, so `EtaOptimizerMode::FisherScoring` runs on an `iov_lumped` model (issue #192). Every `mantra fit`
optimizer (including the default `rtr`) and both `mantra uncertainty` metric operators
(`full_observed_laplace_hessian`, `expected_block_product_information`) reach an `iov_lumped`
model, as does `mantra diagnostics`, which reports a presentational
`PopulationDiagnostics.iov_lumped_groups` cross-reference (declared group etas grouped by their
`iov_lumped` declaration) alongside the ordinary per-eta shrinkage entries it references — see
`validation/iov_lumped_eta/README.md` for the full staged history, including the still-open
apples-to-apples uncertainty-metric comparison against the occasion path's own occasion-aware
metric.

**Held parameters (issue #199).** Holding selected population parameters at their declared values
during estimation — "fix KA while fitting CL/V/IIV covariance/residual error" — is deliberately
**not** part of `mantra.model-package/v1alpha5` at all. It is a sidecar
`mantra.held-parameter-request/v1alpha1` document (`mantra_model::held::HeldParameterRequest`),
resolved against a specific `ScientificModel` at compile time
(`mantra_model::held::resolve_held_parameters`) and applied to an already-compiled
`ExecutableModelPlan` (`with_held_parameters`) — never a field on `PopulationParameter` or
`RandomEffectBlock`. The issue is explicit that "fixed effect" (a population parameter,
`ParameterRole::Structural`) must stay a distinct concept from "held fixed during estimation": the
former is a scientific claim the model makes; the latter is an analysis-time choice about *this
run*, so it never touches `semantic_hash()` — the same model can be fit under different held sets
without ambiguity about which value governs, since the held value is always exactly whatever the
model already declares (`PopulationParameter.value` / `RandomEffectBlock.covariance`), never a
second copy of the number.

A held structural parameter is not a coordinate of the held plan (issue #320):
`with_held_parameters` removes it from `fixed_parameter_ids`, and every recompiling mutator keeps it
out. Seeding makes any parameter outside that list a constant at its declared value, so no
derivative jet carries a held parameter, and an augmented `generic_ode` solve is as wide as the
free coordinates. The worked weight/paracetamol example holds seven of the paper's constants; held
as coordinates they widened its fourth-order solve from 1,806 slots to 6,230 and made a fit about
four times slower. A report that lists every population parameter, each held one at its declared
value, reads `declared_fixed_parameter_ids()` and `free_declared_fixed_indices()`.

A request names either a scalar structural or residual `Parameter`, or a `RandomEffectGroup`: a
whole random-effect block, or a *diagonal sub-block* of one (a named subset of its own `effects`,
held at their own covariance among each other) — covering subject-level (Omega), occasion-level
(Pi), and period-level (Rho, issue #81 Stage 2a phase 5e) blocks alike, since `RandomEffectGroup`
names a block generically by id and needed no grammar change to reach the period tier. Cross-covariance from a held group to anything outside it (a still-free
effect, another held group, a `same` replica) must already be exactly `0` in the model, or the
request is rejected, mirroring `same`'s own cross-block validation; a group whose named effects
conflict with a `same` source/replica declaration is rejected too (holding and tying are mutually
exclusive for one effect). A single interior covariance cell is a third target, `CovarianceCell { block, effects: [a, b] }`
(issue #209): `Cov(a, b)` held at the block's declared covariance entry while the variances of `a` and
`b` and every other cell of their rows and columns are fit. It is a slice of the covariance cone,
`{Omega SPD : Omega_ij = c}`, not an index exclusion, so its chart (`mantra_manifolds::CholeskyPattern::
with_held_cells`) drops the one log-Cholesky coordinate of `L_ij` and solves it, `L_ij = (c - sum_{k<j}
L_ik L_jk) / L_jj`: a bijection of the remaining coordinates onto the whole slice, always positive
definite, several cells solved in row-major order. Its value and first and second derivatives are the
chart's `FactorJets`, read by the natural Jacobian and Hessian of the covariance and by the moving basis
(`mantra-information`'s `moving_basis.rs`, a dependent entry of `B`), so every closure that takes the
single-level chart takes it, a mixture and a FREM plan's response block included. The covariance is always the model's
own number, to the bit. A **correlation** is its own target, `CorrelationCell { block, effects: [a, b] }` (issue
#325): `Corr(a, b)` held at the number the declared covariance has, both variances and the covariance they
make fit. Where the pair's second effect is the first of its group the cosine of two factor rows is `L_ij` over the
length of row `i`, so the dependent entry is `t sqrt(sum_{l != j} L_il^2)` with `t = rho / sqrt(1 - rho^2)`
(the same chart family, one `sqrt` more in the jets); at a later column fixing it makes `L_ij` a root of a
quadratic with a negative discriminant for some free coordinates, no global chart in the declared order, so the
plan is compiled with the pair's shared effect first in its group (`HeldParameters::reorders`, applied by
`with_held_parameters`: the block's effects, covariance and declared factor permuted, every held index in the new
order, the fitted model listing the effects as the fit ran them and `validate_fit_structure` comparing in the
source's order). Held correlations of one block must share an effect; a FREM block and a mixture class that
overrides the block's covariance by position refuse a reorder by name, and so is a correlation beside a covariance
cell in its own row of the factor refused (in different rows the two are one slice, the entries solved in row order).
The cell must be an interior one of a subject-, occasion-, period- or group-level block (a variance is a group
hold; issue #325 gave Pi, Rho and each group tier's `Sigma` the Omega cell's chart, `free_pi_pattern`/
`free_rho_pattern`/`free_group_pattern`, dense blocks only, a declared structure on them refused), between two effects of one group of a declared structure, in no `same` source or replica, in
no #98 relation and in no held group, with a declared value `c^2 < Omega_ii Omega_jj`. An inverse-Wishart over
a covariance unit that contains the held cell is the same density read on the slice through the held chart
(a chart measure, no Jacobian; a prior-predictive draw over it is refused). The occasion fitter reads a held
request (issue #325: held parameters, Omega, Pi and Rho groups, a cell and a correlation, through free-coordinate
closures and information, a block with every effect held having no coordinate), and the parameter-uncertainty
report of a held occasion fit lays its natural-parameter rows over every declared parameter and cell, a held one
tagged and with no standard error, and its Jacobian over the free coordinates alone (rectangular, as the
single-level report's). The group, group-chain and group-with-occasion fitters read it too (a held structural
parameter, residual scale, subject-level Omega group, cell or correlation, and on a group-with-occasion plan
Pi and Rho groups; their closures, information and reports are over the free coordinates, a held residual
scale's row dropped from the engine's observation tensor), and a group-level block holds a group or a cell,
or a correlation by a reorder, on each tier's own `Sigma_group` as Pi does (`HeldParameters::group`, the plan's
`group_held`, `group_free_coordinate_entries(tier)`; a tier is the block's position among the model's group-level
blocks, and each tier's coordinates follow the earlier tiers' free count). A reported `held_fixed` derivation is the cell's
alone, and a held correlation's cell is `held_correlation`, with its standard error. The PharmPy adapter maps a
held cell or group to `Parameter(fix=True)` on the covariance parameters and back.
`validation/parameter_holding/README.md` (Comparisons 4 and 5) is the evidence.

A held group's own declared diagonal is tagged, at resolution time, as **held-nonzero** or
**held-zero** (every named effect's variance exactly `0.0`; a group mixing zero and nonzero entries
is rejected as an ambiguous boundary case) — the two need materially different downstream
treatment. A held-nonzero entry only excludes a coordinate from the fitting chart, exactly like a
`same` replica's own exclusion (`omega_free_indices`/`expand_omega_like`, generalized to a
three-way free/replica/held selection; the analogous `pi_free_indices`/`expand_pi_like` pair is new
for Pi, and `rho_free_indices`/`expand_rho_like` (issue #81 Stage 2a phase 5e) mirrors it again
for Rho, neither of which `same` reaches at all): the natural `Omega`/`Pi`/`Rho` matrix stays genuinely
positive definite and is inverted whole, so every consumer of that matrix needs no change beyond
the chart reduction — including the exact population Laplace closure
(`OmegaPrecomputedDerivatives::for_omega`, `subject_whitened_joint_blocks_at` and the theta-space assembly
around them in `crates/mantra-information/src/population_conditional_nll_closure.rs`), so `mantra
fit` reaches a genuine fitted point for a held-nonzero declaration on every `OptimizerKind`,
including `joint-simultaneous` (issue #210 extended its own log-determinant derivative assembly —
`logdet_first_order`, `subject_half_logdet_and_gradient_at`, `subject_half_logdet_jet_at` — to the
same free-coordinate space `subject_whitened_joint_blocks_at` already used). A held-zero
entry is the harder, genuinely deterministic boundary case: the corresponding eta is provably
always exactly `0` (value *and* every derivative order), which needs excluding that row/column from
`Omega⁻¹`/its log-determinant entirely — not merely from the fitting chart — and masking the eta's
value the same way `iov_lumped`'s inactive-group masking already does (a dual **constant** rather
than a genuine coordinate). This reaches every per-subject entry point (`conditional_nll`,
`conditional_nll_gradient(_hessian)`, `subject_data_fisher_information`, and therefore
`evaluate-population`/`diagnostics`/`simulate`) for the one-compartment analytical kernel, matching
`iov_lumped`'s own current kernel scope. The population closures do not take the mask (they factor
the whole of `Omega`, and refuse one by name, `reject_held_zero_omega`), so a fit runs the model
**without** the effect (issue #494, `mantra-model`'s `held_zero_form.rs`): every read of a
subject-level effect held at zero becomes the literal zero (through its transform's value at zero,
which a skewed SHASH does not have at zero), the effect leaves its block's list, covariance, factor
and structure, an emptied block leaves the model, and the rest of the hold is carried to the new
positions. The two models are one law, on any kernel, and have the same estimated coordinates in
the same order. Every marginal optimizer, EM stage, importance evaluation, the variational stage,
both posterior samplers and NPAG run on that model unchanged through one step (`mantra-fit`'s
`held_zero_form.rs`), which writes the result back in the package's terms: a zero row and column of
the covariance, a zero for the effect in every subject's vector and draw, the `held` request, and
`held_zero_form`, a line that says the method ran without the effect. The population searches and
`full-fisher-rao-trust-region` keep the engine's mask. With every subject effect held at zero what
is left is a model with no random effect, and each stage does with it what it does with one declared
so ("Models with no random effect"). Refused by name, because the model without the effect
would be another model: an effect an `iov_lumped` declaration, the `frem` section or a parameter
relation names, one a mixture class gives a variance of its own, one whose correlation an expression
reads, and every subject effect at zero beside a block at another level. A group held at zero at the
occasion, period or group level has no such form and stays refused in a fit.
`crates/mantra-fit/tests/held_zero_form.rs` compares each method with the hand-written model.
`mantra fit`'s `--held-request` flag applies to every population optimizer;
`simulate`/`evaluate-population`/`diagnostics` also accept it. `mantra uncertainty` reports a held parameter's derivation as
`HeldFixed { declared_value }` — distinct from `same`'s `FixedZero` (a model-declared structural
constant) — with no coordinate of its own and, deliberately, no standard error at all (not a
computed `0.0`, which the delta method would otherwise produce from an all-zero natural-Jacobian
row): a held parameter's true uncertainty is unknown, not zero, since it was never estimated this
run. See `validation/parameter_holding/README.md` for the full worked example, including why a
grammar-reduction oracle is valid for a held structural parameter or a held-zero group but not for
a held-*nonzero* covariance entry (its eta still genuinely varies per subject; dropping it from the
grammar would silently change the estimation problem, not merely simplify it).

A `mantra fit ... --held-request REQUEST --bundle DIR` invocation persists the resolved request
itself as an optional run bundle artifact, `DIR/held-request.json` (manifest artifact name
`held-request`, kind `held_parameter_request`), tracked in `manifest.json` with the same
SHA-256/byte-length verification as every other artifact — written only when `--held-request` was
supplied, exactly like `uncertainty-request.json`. Its content is the identical
`HeldParameterRequest` document also embedded in `estimates.json`'s own `held` field (`FitResult`'s
`held: Option<HeldParameterRequest>`, reconstructed from the fitted plan's own held annotations via
`held_parameter_request()`) — the two must always agree, which is how a caller confirms a bundled
fit's `HeldFixed { declared_value }` uncertainty reporting (above) reflects the same declaration
that actually ran. Because `--held-request` reads any JSON file at the given path with no
bundle-specific logic, pointing it at `DIR/held-request.json` on a fresh `mantra fit` (or `mantra
uncertainty`) invocation reproduces the identical held analysis from a bundle's own inputs — this is
an ordinary fit replay, not a claim that `mantra verify-bundle`'s hash/size check itself re-runs
anything. See `validation/parameter_holding/README.md`'s "Run bundle artifacts" section for the
worked transcript.

**Bounded variability (issue #109).** A model may declare `ScientificModel.bounded_variability`, a
list of `BoundedVariabilityDeclaration`s saying that random effects act *additively on the chart*
of a population parameter, so the individual value stays inside the parameter's declared domain
while the effects remain real-valued and Gaussian (which is what keeps the SHASH assessment of the
EBEs valid). This is the model-level counterpart of the reporting in issues #69/#70, whose
`P = L + (U-L)·expit(logit((θ-L)/(U-L)) + η + κ)` convention no model could previously request.
A declaration is `{id, parameter, effects, form, chart_terms?}`: `parameter` is an individual
parameter whose authored expression is exactly `fixed(population)` (the declaration owns how the
effects enter, so structure written around the typical value is an explicit `Unsupported` error
rather than a silent composition), `effects` are subject-level etas and/or occasion-level kappas
(each claimed by at most one declaration, summed onto one chart coordinate `S`), and `form` is
required and never defaulted, since several placements are defensible per domain and it must match
the population parameter's domain. `chart_terms` (issue #299, optional) are expressions added to the
same chart coordinate beside the effects, `S = sum chart_terms + sum effects`: a covariate effect on
a bounded parameter is `chart^-1(chart(θ) + θ_k f_k(c) + η)`, so it keeps the parameter inside its
domain as the effects do. A chart term reads no random effect, individual parameter or state
(refused by name); `add_covariate_term` with `entry: chart` writes one:

| `form` | domain | individual value |
|---|---|---|
| `additive` | `real` | `θ + S` |
| `exponential` | `positive`, `greater_than{L}` | `L + (θ-L)·exp(S)` (`θ·exp(S)` for `positive`) |
| `inverse_logit` | `bounded{L,U}` | `L + (U-L)·expit(logit((θ-L)/(U-L)) + S)` |
| `reflected_exponential` | `less_than{U}` | `U - (U-θ)·exp(S)` |

`nonnegative` is rejected for `exponential`: `0` is a legitimate value there and `exp(S)` would pin
every subject at it. `compile()` rewrites the parameter's expression (before `random_effect_
transforms`, so a declared SHASH transform on the same effect composes) and restores the original
model on the plan, so `mantra_engine::diagnostics::extract_parameter_variabilities` reads the
declaration for the eta-to-parameter link instead of scanning expressions. The `inverse_logit`
form is written internally as `ln((θ-L)/(U-θ))` with range `(θ-L)+(U-θ)`, the same number, so the
unit check (issue #71) sees a dimensionless log-odds and a range in the parameter's own unit.
Evidence: `validation/bounded_variability/README.md` (parameter recovery through the default `Rtr`
with the log-scale model as the control) and `fixtures/one_compartment_oral_bounded_{iiv,iov}.
model.json`.

**Random-effect transforms (issue #110).** A model may declare `ScientificModel.
random_effect_transforms`, a list of `RandomEffectTransformDeclaration`s: each names one raw
random effect (`effect`, currently restricted to a subject-level `RandomEffectBlock`'s own
effects — see below) and a `RandomEffectTransform` reparametrizing it before it reaches any
individual-parameter or `generic_ode` expression. `compile()` expands each declaration entirely
into ordinary expression composition wrapping the effect's own `random_effect` leaf — `Omega` and
every Laplace/Fisher-information consumer therefore keep meaning exactly what they mean without
this feature: the covariance of, and information about, the raw pre-transform latent. Only the
downstream individual-parameter value changes. **Terminology note:** the engine's own internal
"eta"/`eta_ids` name this raw pre-transform latent; the value a transform produces — the one that
actually multiplies/adds into a structural parameter — is a distinct, *transformed* quantity, not
what `eta_ids`/`Omega` describe.

Four transform kinds are supported (a fifth, `heavy_tail`, is rejected; see below), all
cross-checked against their primary sources (Petersson
et al. 2009, `refs/petersson2009.pdf`; Wang et al. 2021, `refs/Wang_2021_TukeyGH.pdf`; Abramowitz
& Stegun 1964/1975 identity 26.7.5, confirmed via Shaw, Luu & Brickman 2009 Eq. 36,
`refs/Shaw_Luu_Brickman_2009_QuantileMechanicsII.pdf`) and each covered by a closed-form unit test
that computes the expected value independently of the production desugaring code:

- **`shash`** (Jones & Pewsey 2009 sinh-arcsinh): `eta = mu + sigma * sinh((asinh(z) + epsilon) /
  delta)`, where `z` is the raw random effect. `epsilon`/`delta` are required; `mu`/`sigma` are
  optional and default to `0`/`1` (omitted from the desugared expression entirely, rather than
  literally added/multiplied, when not declared — the surrounding individual-parameter expression
  already plays the location/scale role in the ordinary case). `delta` and `sigma` (if given)
  must be positive; `epsilon`/`mu` are unrestricted. Composes entirely from the pre-existing
  `asinh`/`add`/`divide`/`sinh`/`multiply` operators — no new grammar operator, no new derivative
  code; every existing sensitivity/information/Laplace consumer differentiates through it exactly
  as it would any other nonlinear individual-parameter expression.
- **`box_cox`** (Petersson et al. 2009 Eq. 2): `eta = (exp(lambda*z) - 1) / lambda`, with the
  exact, numerically stable removable-singularity limit `eta = z` as `lambda -> 0`. `lambda` is
  unrestricted. Unlike `shash`, this needs a genuinely
  new `Expression::BoxCox` primitive: the naive `(exp(lambda*z)-1)/lambda` composition suffers
  catastrophic 0/0 cancellation as `lambda -> 0`, so the primitive internally switches between the
  direct formula and a Taylor series in `lambda*z` (switch threshold `BOX_COX_SWITCH = 1e-2`,
  validated to agree with the direct formula to well under 1 ULP through 4th derivative order at
  the switch point).
- **`heavy_tail`** (Petersson et al. 2009 Eq. 3, the paper's own "HTT", `eta = z * |z|^nu`):
  **not supported; `compile()` rejects it with an explanation** (issue #190 RQ3). It was
  implemented for issue #110 with a primitive that floored `|z|` near `0`, then removed on this
  evidence (`validation/random_effect_transforms/heavy_tail_inner/README.md`):
  - Its slope at `z = 0` is `0` for every `nu > 0`, so the prior mode (the cold-start seed) is a
    stationary point of every subject's conditional-mode search, whatever the data.
  - For `0 < nu < 1` the search is unstable there (unbounded `T''`).
  - For `nu >= 1` it is accepted silently. At its own generating truth, every subject's mode sits
    at `z = 0` and the Laplace NLL is off by hundreds of nats.
  - Fits did not converge on data generated from `heavy_tail` itself.

  The kind stays in the wire format only so a package declaring it gets that explanation instead
  of a parse error. Use `heavy_tail_t_dist` or `shash` for heavy tails.
- **`heavy_tail_t_dist`**: an alternative heavy-tail construction — **not** from Petersson et al.
  (2009), which describes exactly three transformations (logit, box-cox, heavy-tailed/`heavy_tail`
  above) and mentions no t-distribution or Cornish-Fisher construction anywhere
  (`refs/petersson2009.pdf`). This is the classical Cornish-Fisher expansion of the Student's-t
  quantile in terms of a standard normal quantile: **Abramowitz & Stegun (1964/1975), _Handbook of
  Mathematical Functions_, identity 26.7.5**, truncated to the `1/df^3` term. Independently
  confirmed spelled out in full, citing the same A&S identity by number, in Shaw, Luu & Brickman
  (2009), "Quantile Mechanics II" (arXiv:0901.0638), Eq. (36) —
  `refs/Shaw_Luu_Brickman_2009_QuantileMechanicsII.pdf`. Also matches Pharmpy's
  `transform_etas_tdist` bit-for-bit, which implements the identical truncated expansion but
  carries no citation of its own:
  `eta = z * (1 + (z^2+1)/(4*df) + (5*z^4+16*z^2+3)/(96*df^2) + (3*z^6+19*z^4+17*z^2-15)/(384*df^3))`.
  `df` (degrees of freedom; larger is closer to Gaussian, smaller is heavier-tailed) must have a domain
  inside `(1/4, inf)` — e.g. `{"greater_than": {"lower": 0.25}}`, or `bounded` over Pharmpy's
  practical fitting range of roughly `[3, 100]` (a recommendation, not a structural restriction).
  The bound is exact: the polynomial's slope at `z = 0`, `1 + 1/(4 df) + 1/(32 df^2) -
  5/(128 df^3)`, is zero at `df = 1/4` and negative below, and every other term of the slope grows
  with `z^2`, so `df > 1/4` is exactly the range where the transform is monotone. `df -> inf` is
  the Gaussian limit and stays reachable on the `greater_than` chart; a fit that drifts there is
  saying the data do not support heavier tails. A plain polynomial with no
  singularity or unbounded derivative anywhere for `df > 0`, so — unlike `heavy_tail` — this
  composes entirely from existing arithmetic primitives, no new grammar operator. This polynomial
  is itself a truncated asymptotic approximation to the true normal-to-t transform, accurate for
  large-ish `df` and degrading for small `df`; MANTRA's composition of it is exact (every
  derivative of the stated polynomial is exact), but the polynomial being composed is, by
  construction, an approximation.
- **`tukey_gh`** (Tukey's g-and-h family; Wang et al. 2021 describe fevipiprant clearance
  between-subject variability with it, citing Yan & Genton 2019 and Xu & Genton 2017 for the
  general family): `eta = s * ((exp(g*z) - 1) / g) * exp(h*z^2 / 2)`. `g` (skewness) and `h`
  (tail-heaviness) are required — they are this transform's two defining shape parameters,
  matching `shash`'s `epsilon`/`delta`; `s` (overall scale) is optional and defaults to `1`,
  matching `shash`'s `mu`/`sigma` convention. `g` is unrestricted; `h` must lie in
  `[0, inf)` and `s` (if given) must be positive — for any `h < 0` the `exp(h*z^2/2)` factor
  eventually outweighs the skew factor and the transform turns back toward zero, so it is not
  monotone (Tukey's family requires `h >= 0`; `h = 0` exactly is `box_cox` with `lambda = g`).
  Declare `h` `nonnegative`: `positive` is accepted too, but its log chart puts the legitimate
  `h = 0` at coordinate `-inf`, and a fit whose data favour light tails can run `log h` off to
  `-inf` and report a spurious convergence there (observed in the #110 truth-recovery study). An alternative to `shash` covering the same two shape axes through
  a different functional family; no new grammar operator — the `(exp(g*z)-1)/g` factor reuses
  `Expression::BoxCox` directly (`g` plays `lambda`'s role exactly, same removable-singularity
  handling), and `exp(h*z^2/2)` has no singularity for any real `h`.

**Restrictions, checked by `compile()`.** Every shape parameter must be `Structural` and its
declared domain must lie inside the shape's admissible set — the values for which the transform
is strictly increasing in `z` (issue #190); the bounds are listed per kind above and exposed by
`RandomEffectTransform::shape_parameters`, and `verify_random_effect_transforms_oracle.py`
independently checks each bound is tight (increasing just above, not just below). A domain that
only overlaps the set (e.g. `real` for `h`) is rejected rather than clamped. At most one
declaration per effect. `effect` may name a subject-level eta or an occasion-level kappa (issue
#191); an id that is neither is a validation error.

**Transforms on an occasion-level kappa (issue #191).** A declaration on a kappa is desugared
exactly like one on an eta: every `RandomEffect { id }` leaf of the kappa in an
individual-parameter or `generic_ode` expression is replaced by the transformed composition, so
every occasion-aware evaluator (value, second- and higher-order derivatives, the `generic_ode`
tape, Laplace, information, fit) differentiates through it with no per-transform code. The raw
kappa stays `N(0, Pi)`: `Pi` is the covariance of the pre-transform latent, and the
occasion-level treatments (`joint_laplace`, shrinkage, marginalization) operate on that raw
latent, not on the transformed value. Each occasion evaluates its own kappa, so unlike an
`iov_lumped` group there is no inactive-group masking; a kappa fixed at raw `0` (a pinned
coordinate) maps to `T(0)`, which is `sinh(epsilon/delta)` for `shash`. Consequences to know:
- `T(0) != 0` for `shash` makes `CL`, `epsilon`, `delta` (and `Pi`) trade off along a ridge, as
  for an eta; compare the population *median* `CL * exp(T(0))`, not `CL` alone. A `shash` on both
  an eta and a kappa of the same parameter is collinear in the median.
- The occasion fitter's fixed-effect metric block is evaluated at `latent = 0`, where a `T(0) = 0`
  shape parameter has an exactly-zero row. `FitConfig::fixed_effect_metric = auto` (the default)
  therefore applies to the occasion fitter too: when that block is numerically rank-deficient it is
  replaced by conditional Gauss-Newton at each subject's joint `[eta; kappa]` mode, and the switch
  is reported in `boundary_diagnostics`. The occasion parameter-uncertainty metric does not read
  that block: its fixed block is the linearized marginal law's information at each subject's joint
  mode (issue #330), where the shape parameter is informed. Without it a declared kappa
  transform stalled
  (`validation/random_effect_transforms/kappa/README.md`); requested explicitly, the `latent = 0`
  block is now refused by name where it carries exactly no information on a `real`-domain
  parameter, for an eta or a kappa (issue #278: such a coordinate has no unit a metric ridge
  could lift it in).
- `mantra diagnostics` and `mantra fit` on an occasion-level plan report `kappa_shape` (the SHASH Gaussianity diagnostic on
  the `Estimated` raw kappa EBEs, pooled over subjects and occasions, gated like the eta path at
  10 values and switched by `--enable-shash`/`--disable-shash`) and, per occasion group,
  `transformed_kappa` (raw and transformed value).

**Interaction with `iov_lumped` (issue #183): transform-masked-to-zero.** A declared transform is
legal on an `iov_lumped` group eta. `iov_lumped` masks every occasion group's eta except the
active one to zero, so downstream composition sees no contribution from the inactive groups — but
a transform's zero-point need not itself be zero (e.g. SHASH's `sinh((asinh(0)+epsilon)/delta)` is
`sinh(epsilon/delta)`, nonzero whenever the fitted `epsilon != 0`), so merely zeroing the raw
pre-transform latent and letting it flow through the transform would leak a spurious constant into
every occasion segment. `compile()` desugars every declared transform inside a
`TransformedRandomEffect { effect, transformed }` marker node specifically so
`ExecutableModelPlan::with_transform_masked_definitions` can hard-zero the *whole transformed
node* — not merely `effect`'s own raw leaf — for a masked occasion group, exactly the
"transform-masked-to-zero" semantics `iov_lumped`'s own masking convention already establishes for
plain (untransformed) etas. Every `iov_lumped` execution entry point in
`mantra_engine::iov_lumped` applies this automatically; no additional declaration or flag is
needed.

A `generic_ode` component names its state vector (`compartments`, an ordered list of
ids), one right-hand-side `derivatives[i]` expression per compartment (aligned 1:1,
evaluated with `state` references bound to the current state vector), and a `dosing`
tagged union selecting exactly one of two mutually exclusive dose-routing modes,
mirroring `mammillary_linear`'s own `dosing` union (issue #101):

- `{"mode": "direct", "dose_compartment": ...}` — the historical behavior: no
  `administration` field and no builtin "extravascular" case. A bolus adds
  instantaneously to `dose_compartment`'s state, an infusion adds a constant inflow
  term to `dose_compartment`'s derivative for the infusion window, and a modeler who
  wants first-order absorption declares a depot compartment with its own
  transfer-rate expression — strictly more general than the analytical kernels'
  builtin route, for every absorption shape except fitted/fractional-N transit (see
  below), which has no finite ODE-state realization.
- `{"mode": "transit", "target_compartment": ..., "rate": ..., "n": ..., "bioavailability": ...}`
  (issue #93) — the Gamma/Erlang transit absorption kernel `transit_absorption_linear`
  already gives a linear mammillary disposition, now feeding an arbitrary `generic_ode`
  disposition instead. `rate`/`n`/`bioavailability` are ordinary individual parameters
  (ktr, N, F), evaluated once per subject exactly like `AbsorptionModel::Transit`'s own
  fields — not per-dose — and `n` is the same `TransitShape` (`Fixed(f64)` fixed-integer
  Erlang, never entering theta; or `Parameter(id)` continuous Savic, fully differentiable).
  `ExtravascularDose` and `BolusDose` events both resolve into a dose history exactly
  like `transit_absorption_linear`'s own absorption-history kernel (docs above); `Dose`
  (model-sourced `dose_values`) and `InfusionStart`/`InfusionStop` are compile/runtime
  errors here — a transit-dosed `generic_ode` does not resolve doses against
  `dose_values` in this landing (an explicit, narrower rejection than
  `transit_absorption_linear`'s own amount/lag allowance, tracked as a future,
  additive extension), and transit dosing has no continuous-infusion input. The input
  rate $R_{\mathrm{in}}(t)$ — the bare Gamma density, not the convolution integral
  `transit_absorption_linear`'s closed form needs against a *linear* disposition — is
  added as a state-independent forcing term to `target_compartment`'s derivative; see
  `validation/transit_absorption/README.md`'s "generic_ode" section for the exact
  formula, the pruning-cutoff simplification, and the checkpointed-adjoint tolerance
  note. `reset` supports only the empty-list (full) form, discarding the whole dose
  history, exactly like `transit_absorption_linear`'s own reset rule — a reset naming
  `target_compartment` (or any other compartment) is an explicit error. Every one of
  `generic_ode`'s four solve orders (value, first-order forward, second-/third-/
  fourth-order forward-over-forward, and the checkpointed adjoint, issue #129) supports
  `Transit` dosing; the matrix-free directional/JVP path (issue #128) and occasion-aware
  execution stay `Direct`-only for this landing, an explicit capability boundary.

An endpoint's `prediction` is `central_concentration` (legal for the analytical kernels:
`one_compartment_linear`, `mammillary_linear`, the Michaelis-Menten and zero-order
elimination kernels, and `transit_absorption_linear`) or `{"compartment": {"id": ...}}`
(legal only for `generic_ode` and `matrix_exponential`, naming one of that component's
own compartments; several endpoints on one such component may each name a different
compartment) — the latter reads
that compartment's raw state value at the observation time with no implicit unit
conversion (no automatic division by a volume; a modeler who wants
concentration = amount/volume expresses that directly in the model). Production
execution of `generic_ode` components is diffsol-backed
(`mantra_engine::ode`, `validation/ode/README.md`) and gives value simulation,
first-order forward `[fixed_log; eta]` sensitivities, and — via the
forward-over-forward augmented-diffsol design issue #30 adds — the full
second-/third-/fourth-order closure `DampedNewton`/`LaplaceContinuous` and
population-level fitting/information need, matching the analytical kernel's
capability (see `docs/architecture.md`'s capability-boundary note).

**Interface: input and output ports (issue #34).** A model may declare an `interface`: the ports a
composition ([`model-composition.md`](model-composition.md)) may connect, and nothing else. It is an
additive v1alpha5 field, absent from every package that declares none, whose canonical form and
semantic hash are unchanged.

```json
"interface": {
  "inputs":  [{"id": "CE_IN", "covariate": "CE", "unit": {"symbol": "mg/L"}}],
  "outputs": [{"id": "CONC", "unit": {"symbol": "mg/L"},
               "expression": {"op": "divide", "numerator": {"op": "state", "id": "Central"},
                              "denominator": {"op": "individual", "id": "V_i"}}}]
}
```

- **Input port.** Names a covariate the model reads; the model must read it, or the port is
  refused. Standalone, the model reads the covariate from the subject's data exactly as without the
  port, so a PD model fitted to observed concentrations means the same thing on its own. Composed,
  a link replaces every read of the covariate with the linked signal. The unit is the port's
  contract, and the model's own unit check takes the covariate in that unit. Where the model meets
  an event document, the port's unit is compared, by the unit engine, with the unit the events
  declare for that covariate or series; a value recorded in another unit is refused, and the data
  binding converts it.
- **Output port.** An expression over the component's own states (a `generic_ode`'s compartments;
  an analytical kernel's fixed state names `central`, `depot`, `peripheral_k`), the individual and
  fixed parameters, the random effects and covariates. A covariate an output reads is one the
  model reads (`ExecutableModelPlan::covariate_ids`), so a subject's value is bound and checked
  even where nothing else reads it (issue #329 found it missing). It may not use a node that needs a
  desugaring pass (`omega`, `sigma`, the condition and categorical sugar, the mixture leaves); an
  output that needs one reads an individual parameter that uses it. Its expression is unit-checked
  against its declared unit.
- **Uniqueness.** Port ids are unique across inputs and outputs, and a covariate is named by at
  most one input.

An endpoint may observe an output: `"prediction": {"output": {"id": "CONC"}}`. A `generic_ode`
evaluates it at the record; a closed-form component observed through one (issue #197) is compiled as
the `generic_ode` it solves, by composition's lowering (the rewrite model-triggered events use, its
state names, routes and read-out unchanged), and the plan says so in the compilation notice
`lowered_for_outputs`, naming the backend it resolved to: the matrix exponential for a linear kernel,
which propagates it exactly, the integrator for Michaelis-Menten. What the lowering cannot write (an
absorption submodel, a dose split across depots, a zero-order elimination clamped at zero) is refused
by name. The lowering is how the plan executes, never a change of model (issue #388): the plan
carries the authored package (`ExecutableModelPlan::model`), so a fit writes its estimates into the
closed-form component and its output port, a reader comparing the fitted model with the package it
was given finds them equal, and every recompile lowers again; the same holds for
`lowered_for_model_events`. `crates/mantra-engine/tests/output_endpoints_closed_form.rs` holds a depot amount, a state
ratio and a peripheral amount to the closed forms and an independent `generic_ode`, at every
derivative order and under occasion-level effects. The output is evaluated
on the state's jets at the observation time, at every derivative order the state carries, so its
derivatives are the chain rule through the state's own sensitivities. An endpoint that declares a
unit must declare the output's. The `generic_ode` output integral reads a compartment linearly and
refuses an output endpoint by name. The checkpointed adjoint reads an output endpoint (issue #329,
slice 5): the output's derivative in the states seeds the backward solve, and its direct derivative
in the parameters is added to the gradient.
`crates/mantra-engine/tests/output_readout.rs` holds a `generic_ode` observed through
`Central / V_i` to `one_compartment_linear`'s closed-form `central_concentration` in the
conditional negative log-likelihood and its joint gradient and Hessian, and through the
higher-order path.

**Affine dynamics and the matrix-exponential backend (issue #139).** Compilation proves, from
the derivative expressions alone, whether a `generic_ode` component is affine in its state:
`y' = A y + b`, with `A` and `b` functions of the parameters, random effects and covariates but
not of the state, and constant between events. The proof is a structural rewrite of each
derivative into `b_i + sum_j A_ij y_j` (`crates/mantra-model/src/affine_state.rs`): a state leaf
is linear; a sum, difference or negation of affine terms is affine; a product is affine where at
most one factor reads the state; a quotient where its denominator reads none; a data-conditioned
`select` where both branches are. Every other operation applied to the state is nonlinear, and
the degree is structural — `pow(x, 1)` and `x * x / x` are refused although their values are
linear; nothing is decided by evaluating an expression. Two more things are refused because `A`
or `b` would vary between events: a coefficient reading a covariate declared with `smooth`
imputation (directly or through an individual parameter), and a transit input. Step-imputed and
categorical covariate series are accepted; their values change only at breakpoints. Every reason
is reported by name (`inspect-model`, `execution.components[].affine_in_state`).

A component proved affine executes on the **matrix-exponential backend**: between events its
state is advanced by the Padé exponential of the augmented generator `[[A, b + u], [0, 0]]`
(`u` the running finite-duration doses), on the authored `matrix_exponential` component's own
event loop and step, with `A` and `b` evaluated by a tape over the derivatives' own leaves at
every derivative order. Dosing, routes, initial state and resets, model-sourced and
event-scoped dose values, step-series covariate breakpoints and the endpoint read-out (a
compartment or a declared output) are the component's own. Like issue #92's, this is an
execution backend, not a change of model: the package, its canonical JSON and its semantic hash
are unchanged, and the plan reports the choice as a compilation notice
(`proved_affine_matrix_exponential_backend`, with the component id, authored kind, resolved
backend and reason), printed under `execution` by `inspect-model`, written once to stderr per
command and recorded in a run bundle's `model.compilation_notices`. On an affine component the
exponential is exact to rounding where the integrator is exact to its tolerance
(`validation/generic_ode_affine/README.md`), so its objective has no solver noise floor and the
`--generic-ode-solver-*`/tolerance flags do not apply to it.

A proved-affine component whose plan has occasion-level, period-level or lumped random effects
stays on the integrator, with a `proved_affine_kept_on_integrator` notice: the occasion
treatments' truncated derivative scopes (block elimination, washout, lookahead) exist only on the
integrator's loop. The runtime policy chooses the integrator for any component with
`GenericOdeSolverPolicy::backend = integrator` (`--generic-ode-backend integrator`); `auto`, the
default, takes the backend compilation resolved. The checkpointed adjoint and the directional
research primitives (issues #128/#129) integrate the right-hand side and refuse, by name, a
component the exponential executes, as every other exact kernel does; the `ode_output_integral`
of a compartment is exact on the exponential, and a declared output's, a nonlinear function of the
state, is diffsol's output integration of the output itself on either backend (issue #420).

**The declared affine split (issue #437).** A component that is not affine as a whole often holds
a block that is: an oral model's depot feeds a nonlinear central compartment and reads nothing
else. Compilation finds the largest **feed-forward affine block** U: the compartments whose
derivatives are affine in U's states alone, by the same proof run on a subset (a compartment
whose derivative is not affine, or reads a state outside the set, leaves it, until the set is
stable). The rest R may read U freely. `inspect-model` reports the block under
`execution.components[].affine_split` (its compartments and the counts of its rates and constant
terms) where there is one. Under `GenericOdeSolverPolicy::backend = affine_split`
(`--generic-ode-backend affine_split`, declared, never the default) U is solved in closed form
between events by the same Padé exponential on the state's own jets (each compartment's
`u(0) exp(a s)` where the block is diagonal with no inflow), at every point a step forms: each
stage, the step's end and every output inside a step. R is integrated by an explicit jet pair with U
as a known input, and the error test and starting step read R alone. So U is exact to rounding at
every derivative order (`the_block_is_its_closed_form_at_every_order`: the depot of
`mm_oral_ode` at `rtol 1e-4` within `1.4e-12` of its closed form, the integrated depot `8.2e-6`),
and R is the whole-state solution to the tolerance (`at_tight_tolerances_the_split_is_bdf`, after
a bolus and through an infusion into the block). It is another solve of the same model, so a fit
under it moves by the integrator's tolerance and is compared by objective, not bits. It does not
pay on `mm_oral_ode` (the factored `vern7_jet` fit, one thread: `lbfgs` 1.17 s integrated, 1.44 s
split, at the default tolerances; `rtr` 1.75 s and 2.15 s at `1e-11`/`1e-13`; the objectives within
`1e-11`): the error test then takes about a fifth fewer steps, but each stage's closed form costs a
jet exponential and a product on the third- and fourth-order carriers, which the measured profile
put at 30% of the drive, against the compiled right-hand side's few linear operations for the
depot. Where it may pay is a stiff linear upstream block, which bounds an explicit stepper's step
when integrated. It runs on
`tsit45_jet` or `vern7_jet` at every order, whose value-only error test keeps every order on one
value to the bit (`every_order_under_the_split_computes_one_value`). Refused by name: another
method at any order, a component affine as a whole (the matrix-exponential backend solves it), a
component with no affine block, dose inputs or a transit input (`AffineSplitUnavailable`), model
events, occasion-, period-level or lumped random effects, a derivative whose layout differs from
the state's, and the checkpointed adjoint and directional primitives, which integrate the whole
state.

The existing `mantra.model-package/v1alpha1` one-compartment representation and
v1alpha2/v1alpha3/v1alpha4 graphs are supported read-only migration inputs. Loading them
constructs the equivalent v1alpha5 graph, reports zero dropped records and zero
semantic changes, and produces the same scientific hash and executable results as
the checked-in current fixture. New output is always v1alpha5; v1alpha4 differs only by
lacking occasion-level random-effect blocks, so it upgrades by version rewrite and a
v1alpha4 document declaring one is rejected. One narrow,
explicitly-called-out exception: a v1alpha2/v1alpha3 `mammillary_linear` component
using the old `administration`/`depots`/`absorption` field trio is not migrated to
the new `dosing` tagged union — issue #101's schema restructuring is a genuine
shape change for that one component kind, not an additive one, so such a document
must be re-authored rather than loaded as-is. A `generic_ode` component's own bare
`dose_compartment` field (pre-issue-#93) *does* migrate: it is a mechanical 1:1
rewrap into `dosing: {"mode": "direct", "dose_compartment": ...}`, with no ambiguity
and no shape change, so it stays a supported read-only migration input rather than
joining the `mammillary_linear` exception above.

The retained `data_bindings` array is a deprecated, non-executable wire-compatibility
placeholder. Current packages must leave it empty. A nonempty array is rejected with an
actionable unsupported-feature error; executable CSV bindings use the standalone
[`mantra.data-binding/v1alpha2`](data-binding.md) artifact and are intentionally excluded
from the scientific-model semantic hash.

This is not a textual DSL. `generic_ode` gives a typed, non-textual way to declare an
arbitrary-ODE structural component, but a package never holds or executes Lua,
arbitrary user-supplied callbacks, or user-defined likelihood code. Lua modules (issue #19,
[`model-macros.md`](model-macros.md)) run before a package exists and write an ordinary one. Those features
require separate capability and derivative contracts; unsupported or lossy
translation remains an explicit error.

## Schema versions and leaving alpha (issue #12)

Every versioned contract names its version in the document itself, `mantra.<contract>/v1alphaN`.
The rules that hold while a contract is in alpha are these.

- The schemas under `schemas/` are generated from the Rust types, and `just schemas-check` fails
  when the two differ.
- Hashes are SHA-256 over canonical JSON (RFC 8785). `fixtures/canonical-json.golden.json` is the
  vector the Rust and PharmPy tests share.
- The scientific hash covers the scientific model alone. Rebinding data, changing the runtime
  policy and editing `extensions` leave it unchanged.
- A change that alters the meaning or the accepted form of a document raises `N`. An older
  version is then read by a named migration that preserves every declaration and record, and
  only the newest version is written. A field that is absent from documents which do not use it,
  and so leaves their bytes and hashes alone, needs no new version.

A contract becomes `v1` by a decision, never by age. That decision requires that every feature
planned for its first stable version is present or recorded as out of scope, that each older
version has a migration with fixtures, and that the schema, R, PharmPy and agent readers accept
the new name. `v1` then accepts only additions that keep the bytes and hashes of existing
documents. MANTRA's releases before that decision make no compatibility promise across minor
versions beyond the migrations listed in this document.

## Models with no random effect (issue #389)

A package may declare no random-effect block at all (`"random_effects": []`): a fixed-effects
model, such as a parametric time-to-event model with no frailty or a naive-pooled fit. It compiles
against an empty subject block, so the plan has no effect and a 0x0 Omega, and its one objective
is **`FixedEffectsLikelihood`** (`mantra_model::FIXED_EFFECTS_LIKELIHOOD_NAME`), the likelihood of
the records themselves, with no integral. Every `MarginalApproximation` resolves to it on such a
plan (`mantra_model::population_objective_name`), as an adaptive grid of one node resolves to
`LaplaceContinuous`; its value is never called `LaplaceContinuous` or a marginal likelihood.

- Only on a single-level plan. A package with no subject block that declares an occasion, period
  or group block, a population mixture, lumped IOV, a FREM section or a random-effect transform is
  refused by name: each needs subject effects.
- Every marginal optimizer fits it, and its uncertainty is the ordinary report (the observed
  Hessian of the likelihood, or the expected information, which then carries no random-effect
  variance); a normal linear model recovers least squares and its standard errors
  (`crates/mantra-fit/tests/fixed_effects_model.rs`). Simulation draws residuals only.
- The stages that keep a meaning run (issue #494). `nuts` and `metropolis-gibbs` sample the
  posterior of the population coordinates. The importance evaluation is the likelihood itself, one
  evaluation per subject with no Monte Carlo error.
- The stages whose method is about the random effects refuse it by name before any work, and say why
  (`mantra-fit`'s `stage.rs`, `no_meaning_without_random_effects`): the first-order and prior-moment
  Gaussian laws, the iterative two-stage, SAEM and importance-EM stages, the variational bound and
  NPAG. So does `mantra laplace-adequacy`. A fixed-effects model with every parameter held is one
  evaluation (issue #382).
- `mantra_model::cholesky` factors the 0x0 matrix to the empty factor, which is positive definite.

## Parameter relations (issue #98)

`ScientificModel.parameter_relations` declares relations between parameters that a fit honours by
construction: a related parameter is never an independent coordinate. Each relation names a list of
`dependent` parameters, a same-length list of `source` parameters (paired position for position)
and a `kind`:

| kind | meaning |
|---|---|
| `same` | each dependent equals its source |
| `factor` | the dependents are collinear with the sources: `B_i = F A_i`, one fitted `F` |
| `gt`, `ge` | each dependent lies above its source, strictly (`gt`) or with equality (`ge`) |
| `lt`, `le` | each dependent lies below its source, strictly (`lt`) or with equality (`le`) |

```json
"parameter_relations": [
  {"id": "NO_FLIP_FLOP", "kind": "gt", "dependent": ["Ka"], "source": ["KEL"],
   "auxiliary": "D_KA", "form": "ratio"},
  {"id": "FORMULATION", "kind": "factor", "dependent": ["CL_B", "V_B"],
   "source": ["CL_A", "V_A"], "auxiliary": "F"}
]
```

Every kind but `same` names an **auxiliary**, an ordinary declared parameter that is the one
coordinate the relation adds: the factor `F`, or the gap `D` an ordering is written in. A vector
of dependents shares its one auxiliary, so `factor` over `n` pairs fits one scalar where the
untied model fits `n` parameters. The gap is `positive` for a strict ordering and `nonnegative`
for `le`/`ge`, whose square chart reaches `D = 0`, equality, at a finite coordinate: a fit can land
exactly on `B = A`, where a strict ordering's coordinate runs off to minus infinity. On the
square chart `D = u^2` the expected information along `u` vanishes at `u = 0` together with the
gradient, so a fit whose optimum is the boundary was never certified by the metric-norm gradient
test (every `nonnegative` parameter shared this, issue #190); the trust region's metric now takes
the chart's own curvature, `(d^2 D/du^2) dNLL/dD = g_u/u`, at every square-chart coordinate the
objective falls toward (`chart::add_boundary_curvature`), the term the pullback of the observed
Hessian keeps and the metric drops, and such a fit converges at the boundary. The map from
`(A, D)` to `B` depends on the members' shared domain and, where more than one is defensible, on a
declared `form` that is never defaulted:

| domain | `factor` | `gt`/`ge` | `lt`/`le` |
|---|---|---|---|
| `positive`, `nonnegative`, `greater_than{L}`, `form: ratio` | `B = A F` (not `greater_than`) | `B = L + (A - L)(1 + D)` | `B = L + (A - L)/(1 + D)` |
| the same, `form: difference` | | `B = A + D` | refused (cannot stay in the domain) |
| `less_than{U}`, `form: ratio` | refused | `B = U - (U - A)/(1 + D)` | `B = U - (U - A)(1 + D)` |
| `less_than{U}`, `form: difference` | | refused | `B = A - D` |
| `real` (`difference`) | `B = A F`, `F` real | `B = A + D` | `B = A - D` |
| `bounded{L, U}` (`ratio` of the odds) | refused | `odds(B) = odds(A)(1 + D)` | `odds(B) = odds(A)/(1 + D)` |

`odds(v) = (v - L)/(U - v)`. A ratio gap is dimensionless (unit `1`); a difference is in the
source's unit. A strict ratio ordering on a `nonnegative` domain is refused, since it gives `B = A`
at `A = 0`.

**What compile refuses, by name.** Members of different roles, domains or units (by UCUM dimension
and scale); an auxiliary on `same`, or none on another kind; an auxiliary whose domain is not the
one its kind requires, whose unit is wrong, that is a member of a relation, or that is the
auxiliary of two relations (to share a factor, list both pairs in one relation); a dependent of two
relations; a cycle (relations form a forest, and a chain `A < B < C` is two relations); a form the
domain does not admit, or a missing one where two are; and **stored values that do not satisfy the
relation**: the package stores every dependent, source and auxiliary, and a dependent its source
and auxiliary do not give (within `1e-12` relative) is refused, which is how initial estimates that
contradict a declared ordering are an error. `mantra model relate` derives the auxiliary from the
values already in the package. A dependent may be read only through `fixed`: one named by a random-
effect transform's shape parameter or a FREM trajectory's `structural_parameters` is refused. A
relation between the effects of a random-effect block declares `block` (below); `same` on effects
is the block's own `same` list. Every member and the auxiliary of a parameter relation share one
role: structural (thetas) or residual (sigmas).

**Thetas.** A relation between structural parameters is lowered at compile time: every `fixed` read
of a dependent, including the one a `bounded_variability` declaration writes, becomes the
expression of its root sources and auxiliaries, and the dependents leave `fixed_parameter_ids`. No
derivative code sees a relation; every path differentiates the lowered expression exactly
(`crates/mantra-information/tests/parameter_relations.rs` holds the objective, gradient and Hessian
equal bit for bit to the model written by hand). The plan keeps the compiled relations
(`ExecutableModelPlan::parameter_relations`, listed by `inspect-model`), and every mutator that
moves coordinates writes the dependents from them before it recompiles. A mu-referenced
`bounded_variability` parameter whose population is a dependent is not mu-referenced
(`relation_dependent`).

**Sigmas.** A relation between residual parameters is not lowered: each endpoint keeps reading its
own residual parameter, so two endpoints still own disjoint residual parameters (`same` across
endpoints is the case it serves). A residual scale is on the log chart, so a factor or an ordering
between scales is a ratio (`form: ratio` is the only form, and may be omitted): `log B = log A +
log F`, or `log A +- log(1 + D)`; residual parameters on any other chart (a bias, a probability, a
shape) are related only by `same`. The auxiliary is a residual parameter on its own domain's chart
(a `nonnegative` gap on the square chart, unlike a `nonnegative` scale), listed after every
endpoint's own in `residual_parameter_ids()`. The dependent keeps its place there but owns no
coordinate: the free residual coordinates leave it out as they leave out a held parameter, and
every engine site that differentiates the residual scales folds what it computed with respect to
the dependent's own coordinate onto its source and auxiliary (`ResidualFold`: `J^T g`, `J^T H J`
with each term's curvature, `J^T I J`; the higher-order passes compose the dependent's dual from
theirs). The occasion, group, group-occasion and group-chain fitters, whose residual block is every
residual parameter's, refuse a residual relation by name (they read a held parameter, issue #325);
every information kind of a single-level model reads one (issue #512); a
`sigma` leaf naming a residual dependent is refused.

**Omega.** A relation with `block` relates two same-length sub-blocks of one subject-level block:
`Omega_BB = s Omega_AA`, with zero covariance between the dependent sub-block and every other
effect, `s` the factor `F` or, for an ordering, `1 + D` (`gt`/`ge`) or `1/(1 + D)` (`lt`/`le`),
on the declared `form`: `variance` (`s` multiplies the covariance) or `sd` (`s` is its square, the
standard deviations' multiplier squared). An ordering between sub-blocks is therefore the
proportional Loewner order `Omega_BB - Omega_AA` positive (or negative) semidefinite *along the
source's own shape*; a general Loewner order between two unrelated covariances is not this
relation. The auxiliary is a structural parameter (unit `1`). Compilation lowers the relation to a
scaled replica: the latent dependent effects are a `same` replica of the source (their covariance
is the source's, one Omega coordinate for both), and every read of a dependent effect, inside any
transform, becomes `sqrt(s) * eta'`, so the effect the model reads has the declared covariance and
the Laplace and quadrature objectives are those of the declared model (an affine change of the
latent variable; `crates/mantra-information/tests/parameter_relations.rs` holds the objective equal
to the model written with `s Omega_AA` and the exact gradient, the auxiliary's included, equal to
differences of it). The package stores the declared covariance (and, where the block is declared by
its factor, the dependent rows `sqrt(s)` times the source's principal factor), refused where it does
not satisfy the relation. Each subject's `eta` in an evaluation, its diagnostics and every artifact
read back holds the latent dependent effect; the evaluation and diagnostics reports list
`latent_effects`, each dependent with its `read_scale` (`eta_declared = read_scale * eta_latent`)
and `variance_scale`. Shrinkage is invariant under the scale. A sub-block whose variance collapses
is the auxiliary's coordinate leaving the data uninformed, which the uncertainty report's metric
outcome names. Refused by name: a relation on an occasion, period or group block, a member already
in a `same` group, a source that is another relation's dependent, an `omega` leaf on a dependent's
cells, a dependent among `iov_lumped`'s `group_etas`, a FREM model, and a held group naming a
member (hold the auxiliary to fix the scale).

**Reporting.** A dependent is a reported parameter with no coordinate. The uncertainty report tags
it `derived` (its relation, kind, source and auxiliary; a `same` dependent is `tied_to` its source),
its natural value is its relation's, and its row of the natural Jacobian is the chain rule through
the relation's exact partials, so the delta method gives it a standard error over its source's and
auxiliary's covariance. The single-level report lists it in declaration order; the occasion, group,
group-occasion and group-chain reports list it after every coordinate's entry, with no coordinate
summary.

**Everything else that names a parameter.** A held-parameter request refuses a dependent (hold its
source or auxiliary: holding the auxiliary fixes the ratio or gap); a population prior refuses one
(place it on the source or auxiliary); a global search box has no coordinate for one. An estimate
transfer into a package with relations, and a design world, complete the relations from what they
wrote: an auxiliary they did not supply is derived from the supplied dependents and sources, a
dependent they did not supply is written, and values that violate a relation are refused, never
projected (the transfer record lists the values it derived). A composition refuses a child that
declares relations, and the PharmPy adapter refuses to export a package with any scientific-model
field it does not translate, relations among them.

## FREM covariates (issue #212)

A `frem` section declares the covariates a model's subject block models jointly with its response
effects: each covariate's Gaussian coordinate is a trailing row of the block (`effect`), read
from the time-invariant declared covariate `covariate` through a fixed `transform`
(`{"kind": "identity" | "log", "reference": r}`) in `unit`, with a `covariate_mean`-role parameter
`mean` as its mean. Compilation splits the block: the plan's Omega is the response block, and the
covariate rows of the joint factor are the plan's FREM block, which the engine scores as a
Gaussian term given the response effects. A model reading a FREM covariate or its coordinate
directly is refused. `docs/frem.md` is the contract and the workflow.

The same section's `trajectories` (Stage 2) declare covariate processes measured with error. Each
entry gives:
- `covariate`: a measured covariate of the event document;
- exactly one of
  - `state`: the `generic_ode` state that is its latent trajectory, or
  - `curve` (issue #216): an individual parameter that is the trajectory as an explicit function
    of a clock and the trajectory's parameters (`docs/covariate-trajectories.md`);
- `endpoint`: the endpoint that observes the trajectory with the declared measurement `scale`
  (`identity`: `additive_normal`, `log`: `log_normal`). For a state it predicts the state
  (`compartment`); for a curve it predicts an output port whose expression is exactly
  `{"op": "individual", "id": <curve>}`;
- `domain`;
- `effects`: the trajectory's own random effects, exactly those it reads. It may be empty when the
  trajectory reads a population parameter: a population curve whose fixed effects are estimated.
  A held-parameter request that holds every population parameter of such a trajectory is refused;
- the response effects it is associated with (`associated_effects`, which must be exactly the free
  Omega cells between them);
- whether the response reads the trajectory (`structural`), and through which population parameters (`structural_parameters`);
- the time origin and the observation window.

A response that reads a curve reads the curve, not the curve's own parameters: the double-counting
rule applies to a direct read of a trajectory effect, or of another individual parameter that reads
one. A covariate measurement names its covariate, and `ExecutableModelPlan::endpoint_index`
resolves that id to the trajectory's endpoint. Compilation refuses an undeclared pathway, feedback
into the trajectory (a state's dynamics reading another state, a curve reading any state or
processed value), a dose into a state, a trajectory with nothing to estimate, and a model reading
the measured covariate as data. A curve's domain is not proved at compile time: a non-positive
value of a `positive` curve fails by name where it is scored.

## The event time (issue #303)

A model gets a clock only by naming it. `{"op": "time", "unit": {"symbol": "h"}}` reads the
subject's **actual event time**: the same signed number a record's `time` field carries, on the
event document's time axis. It has one meaning wherever it is read:

- inside `generic_ode` `derivatives` (and the individual parameters they reach, which the
  derivative tape inlines) it is the absolute independent variable;
- in an output port or a likelihood expression it is the record's time;
- in a dose value (an individual parameter a `dose_values` source names) it is the dose record's
  nominal time;
- in an initial value it is the time the declared baseline is applied.

It is never time after dose, time since an occasion, period or reset, subject age, nominal time,
or time since a solver segment, adjoint chunk or integration episode began: no evaluator re-origins
it. An individual parameter that reads it varies within the subject (`time_scoped_parameters`) and
has no subject-level value, so every up-front evaluation skips it.

**The signed timeline.** Event time may be negative: an event document that declares a
`timeline` (`{"origin": {"name": "first_dose"}}`, what time zero is) may hold records before the
origin, and a subject's `state_start` record says where its state begins (`mantra.events/v1alpha5`,
both optional, so a document without them reads as before). Without a `timeline` no record may be
negative; without a `state_start` the subject's state begins at zero. No action or observation of
a subject is before its state start, it declares at most one, and it sorts ahead of every record at
its time. Every kernel starts there: the declared `initial_state` is applied at the state start and
again at each reset, and an initial value that reads `time` is evaluated at each of those times
(closed-form kernels included, since a baseline is a value where it is applied, not a coefficient
that varies within a solve). A model that reads no `time` cannot tell where zero is: moving every
record and the state start together moves its predictions and leaves their values and derivatives
(`validation/clocks`, "The signed timeline"). The checkpointed adjoint, which chains its chunks
from zero, moves a subject whose state starts elsewhere to start at zero (issue #329, slice 5), and
reads the event time and every clock on the subject's own timeline (issue #451). A state start may declare `equilibrate`
(issue #329, slice 3; `mantra_types::equilibration::StartEquilibration`: `method` `newton` or
`auto`, `residual_tolerance`, `absolute_floor`, `max_iterations`, optional pre-condition
`covariates` and an optional declared state `assignment` applied to the declared initial state
first): the subject's state then begins at the root of the `generic_ode` dynamics reached
from the declared initial state, each declared conserved total held, with implicit derivatives at
every order, and a reset restores the declared state (`docs/qsp.md`, "Equilibrated initial
states"). Dynamics that only switch at an instant start at the root after their last switch
(#479). It travels on the `ClockInstant` of the state start (`ClockInstant::equilibrate`), and
every path that does not evaluate one refuses it by name. A FREM trajectory's `time_origin` is either
`{"anchor": "state_start"}` or an event time that every subject's state start must equal.

**Anchored clocks.** `{"op": "time_since", "anchor": A, "select": S, "side": D, "unit": U}`
is the event time elapsed since a selected anchor and `time_until` the event time remaining to one
(`crates/mantra-model/src/clocks.rs`); neither is ever negative. Every field is mandatory, so a clock
is named in full where it is read:

- `anchor` (`kind`-tagged) says which records start or end the clock: `dose` (optionally of one
  `administration`, with `basis: record` for the record's own time or `administration` for its time
  plus the dose's own data lag), `infusion_start` and `infusion_end` (a dose given over a duration,
  from its own data), `reset` (`compartments: "all"` matches only a reset of every compartment, so a
  partial reset never restarts it; a list matches a reset that includes every compartment named),
  `marker` (an occurrence of a declared event series), `state_start`, `occasion_start` and
  `period_start` (the boundaries the model's occasion-level and period-level blocks' own rules
  resolve; refused by name without such a block, and never one for the other), and the records-only
  `previous_record` (an action or observation) and `previous_observation` (optionally on one
  `endpoint`). The dose anchors may filter on one declared dose tag at one level (`tag` and
  `level`, both or neither). A subject or domain origin (birth, a gestational origin, enrollment,
  diagnosis, randomization, a procedure) is an occurrence of a declared marker series, so an age is
  `time_since` a `marker` anchor: the data supplies it, nothing infers it from a column name;
- `select` is `last` (since: the most recent anchor at or before the evaluation), `next` (until:
  the soonest at or after it), `first`, or `{"index": n}` (from 1, in canonical order); since with
  `next` and until with `last` are refused by name;
- `side` says which side of an anchor at the evaluation's own instant the evaluation sits on:
  `after` counts it as passed (a dose's own clock reads 0 at it), `before` as still to come. Between
  anchor instants, which is every dynamics evaluation, it changes nothing.

Each clock resolves through two synthetic slots (its selected anchor's time and whether one is
selected), filled per subject from the canonical source records, never from a kernel's lowered
stream, a solver segment or an adjoint chunk (`crates/mantra-engine/src/clocks.rs`). In the
dynamics a clock is `time - anchor` between consecutive anchor instants, where every solve stops,
so it is as smooth as `time` there and every derivative order reads it; a `select` on a clock
(`time_since(dose) >= 2`) stops the solve at each anchor plus 2. At a record (an output, a
likelihood), and for an initial value at the state start or a reset, the record's own side applies.
`{"op": "has_time_anchor", "clock": C}` is 1 where `C` has a selected anchor and 0 where it has
none. A clock read outside the branch of a `select` on its own `has_time_anchor` (on the side where
it is 1) is checked per subject before anything executes, in each context it is read in (dynamics,
a record, an initial value), and a subject that would read it without an anchor is refused naming
the subject, the clock and the first such time; a guarded clock is never read where it has no
value. A records-only anchor in the dynamics is refused by name, as is any anchored clock in a dose
value (the literal `time` is accepted there) and a dose anchor whose instant the model's own dose
`lag`, `rate` or `duration` would move with the parameters. Closed-form kernels refuse a clock in
their kinetics as they refuse `time`. In authoring text an anchor is a call on its kind:
`time_since(dose(basis=record), select=last, side=after, unit=h)`.

**Nominal time, regimen cycles and phases** (Stage 4). `{"op": "nominal_time", "unit": U}` is the
record's declared scheduled time: an observation or dose record's optional `nominal_time` field in
the events, never synthesized from its actual time, a visit or a window. It has a value only at a
record that declares one, so a dynamics read is refused and an unguarded read at a record without
one is refused per subject. `{"op": "regimen_cycle_time", "series": R, "unit": U}` is the time
within the current cycle of a declared regimen: `R` names a numeric event series whose value at
each occurrence is the cycle period in the events' time unit (an occurrence without a positive
period is refused by name), and the clock is `time - (start + k period)` from that occurrence until
the next, with no value before the first; it is never `time mod tau` inferred from doses.
`{"op": "phase", "clock": C, "period": P, "origin": O, "range": "unit" | "radians"}` is
`turn * frac((C - O) / P)` with `turn` 1 or `2 pi`, `P` and `O` in `C`'s unit; `C` is the literal
`time` or one of the clocks above (never another phase), and the phase has a value exactly where
`C` does (its `has_time_anchor` is `C`'s, so either guards it). A circadian rhythm on the trial
clock is `phase(time(h), period=24.0, origin=6.0, range=radians)`; a constant period and origin
are numbers, and a smooth function of a parameter-dependent phase (an acrophase) is written with
`cos` on `time` instead, which needs no wrap. Every clock leaf is `scale * (a * time + b * offset)`
between the instants where its offset slot changes: an anchor, a regimen cycle's start, a phase's
wrap. Every solve stops at each of those instants inside the subject's window (a clock whose period
would stop one subject more than a million times is refused by name), so a switch on any clock is
found as it is on `time`.

**Calendar clocks** (Stage 4). `{"op": "calendar", "projection": P, "unit": U}` reads the subject's
declared calendar: its `calendar_origin` record (`mantra.events/v1alpha5`, at most one per subject,
`{"kind": "calendar_origin", "instant": "2024-11-03T00:00:00Z", "time_zone": "America/New_York"}`)
says which UTC instant that record's event time is and the IANA zone civil time is read in. `P` is
`time_of_day` (civil time since local midnight, in `U`, which restarts at each midnight and steps at
each daylight-saving transition), `day_of_week` (ISO, Monday 1 to Sunday 7), `day_of_year` (1 to 366)
or `date_ordinal` (the civil date as days since 1970-01-01); the day counts are dimensionless and `U`
is the event time's unit they are read on. Zone rules come from the tz database bundled with the
build (`jiff`), never the machine's, and instants are compared as integer nanoseconds, so a
projection is the same wherever it runs. A bare `time` is never taken to be a time of day; a subject
without a calendar origin has no calendar, and an unguarded read is refused per subject. Every local
midnight (and for the time of day every transition) inside the subject's window is a solve stop. A
calendar origin in a zone the bundled database does not have is refused when the events load; the
data binding writes one per subject from local timestamps (`docs/data-binding.md`, "Calendar
timestamps"). A circadian phase on the civil clock is `phase(calendar(time_of_day, unit=h),
period=24.0, origin=0.0, range=radians)`.

**Units.** `unit` is mandatory and must be a UCUM time. Where the model meets an event document,
every `time`, `time_since`, `time_until`, `nominal_time`, `regimen_cycle_time` and `calendar`
unit (and a phase's clock's) must equal the events' `units.time` in scale, or the binding is refused naming
the data binding's `units.time` conversion; a clock is never converted at run time. A model that
reads `time` against events that declare no units is refused, not left unverified.

**Kernels.** The closed-form kernels (`one_compartment_linear`, `mammillary_linear`,
`transit_absorption_linear`, Michaelis-Menten, zero-order, `matrix_exponential`) have no form for
a coefficient that varies with time: a structural parameter of one that reads `time` is refused by
name, never resampled the way a smooth covariate is. A pointwise read (an output, a likelihood, a
dose value) is legal on every kernel. A `generic_ode` whose derivatives read `time` is never proved
affine (`NotAffineReason::TimeCoefficient`) and stays on the integrator; one that reads `time` only
pointwise may still run on the matrix exponential. Every stepper evaluates the derivatives at the
absolute time: the Rosenbrock steppers (`rodas4`, `rodas4_jet`) take each stage at its own time
with the `h d_i f_t` term whenever the right-hand side reads time (the event time, a smooth
covariate or a transit input), and `tsit45_jet` (issue #434) and `vern7_jet` (issue #437) take each stage at
`t + c_i h`.

**Switches.** A nonsmooth function of `time` inside the dynamics (`select` comparing it, `max`,
`min`, `abs` or `relu` of something that reads it) switches the right-hand side at an instant every
solve stops at. Compilation derives each instant as the root of `slope * time + offset`
(`clock_switches`), and the engine stops there (a covariate that changes within the subject is
refused there by name). A switch whose instant is not affine in `time`, depends on the state, a
covariance cell or a marker, or tests `time` for equality is refused by name.

**Switch instants that move with the parameters (Stage 5).** A switch whose coefficients read a
fixed parameter or a random effect (directly or through an individual parameter), such as
`select(time_since(birth) >= TLAG exp(ETA_T), kin, 0)`, sits at an instant `T(theta, eta)`. Each
solve stops at `T`'s current value `tau0`; the state just after it, as a function of the parameters
at that fixed time, is `Phi+(-delta)(Phi-(delta)(x-))` with `delta = T - tau0` (value zero,
carrying `T`'s derivatives) and `Phi-`, `Phi+` the flows of the dynamics with the switching node held
on its side before and after the instant. Compilation builds those two right-hand sides (the node
replaced by the branch a `select` takes, the argument a `max`/`min` keeps, `relu`'s argument or zero,
`abs`'s argument or its negation), so they are never chosen by comparing values at the instant. In a
derivative carrier of order `K`, `delta^(K+1) = 0` and each flow is a polynomial of degree `K` in
its time, which the engine computes exactly by `K` Picard iterations on `K + 1` nodes
(`mantra-engine`'s `switch_jumps.rs`); to first order it is `x+ = x- + (f- - f+) dT`. A dose whose
model-sourced `lag` is a parameter is the same construction with the dose's jump `J` between the two
flows, `Phi(-delta)(J(Phi(delta)(x-)))` (issue #197 item 2): a directly dosed `generic_ode` may
source an instantaneous dose's `lag` from the model, on either backend. The value, first-, second-
and higher-order passes carry it; the occasion-aware loops refuse a moving switch by name, as does
a transit input or a smooth-imputed covariate beside one. A moving instant that falls exactly at a
dose, a reset or another moving instant is refused for that subject, its derivative there being
one-sided. In an output, a likelihood, a dose value or an initial state a parameter-dependent
`select` on time is refused by name: the value itself would jump in the parameters where the
instant crosses a record. The derivatives are exact between record times, but what a switch does to
the likelihood depends on its kind: where the right-hand side *jumps* at `T` (a `select` whose
branches differ there), a sample's prediction has a kink in `T` where `T` crosses its time, so a
subject's conditional likelihood can have a local minimum at a sample time and a mode there has a
one-sided Laplace curvature (the fit then fails by name on that subject); where it has a *kink*
(`max`, `min`, `relu`, `abs`, or a `select` whose branches agree at `T`) every prediction stays
continuously differentiable in `T`; and a dose whose lag moves makes the prediction jump where the
lag crosses the sample, as for any estimated absorption lag. `validation/clocks/README.md`
("Switch instants that move with the parameters") is the evidence, with a recovery of the kink and
the jump's mode measured at a sample time.

**Declared smoothing (owner decision, issue #303).** Where such data should still be usable, the
model may declare the approximation: a `select` takes an optional
`"smoothing": {"width": W, "unit": U}` (`gt` or `ge` only; `U` the unit of `lhs - rhs` exactly),
which replaces the switch by the blend `otherwise + (then - otherwise) clamp((lhs - rhs) / W + 1/2,
0, 1)`, evaluating both branches. For a clock against an instant this is the step averaged over
instants spread uniformly across the window, the right-hand side becomes continuous and every
prediction continuously differentiable in the instant; it is the switch as `W -> 0`. Every
evaluator and the tape evaluate it as that blend (`smoothed_select`), written `relu(x) - relu(x -
1)` so that inside dynamics its two corners are moving kinks the engine stops at and carries
across; a smoothed `select` is continuous, so it is legal in an output, a likelihood, a dose value or
an initial state too. A `dose_values` block of a directly dosed `generic_ode` takes an optional
`"lag_spread": {"width": W, "unit": U}`: each instantaneous dose then arrives as a triangular input
of width `W` (height `4 D / W^2`) centred on its time plus its lag, the dose averaged over arrival
times with that density, entering the compiled dynamics as `level + slope * time` per compartment
from data slots the engine sets at each corner (the slots carry the dose's and the lag's
derivatives, which the first-order passes keep), with the integrator always. `U` must be the
events' time unit; a window that would start before the dose's own record (a lag below half the
width) is refused by name for that subject, and occasion-level or lumped random effects refuse a
spread. Both declarations are part of the model package and its hash, so simulation, estimation and
prediction use the same model. A `dose_values` block of a directly dosed `generic_ode` may also
source an infusion's `duration` or `rate` (issue #326): each such infusion enters through the same
input slots, a constant `level` (its rate, carrying the amount's, bioavailability's and duration's
derivatives) between its start (the record plus its lag) and its end, both stops the solve carries
across exactly as it carries a spread's corners, so an end that moves with the parameters is exact
at every derivative order. Occasion-level and lumped random effects refuse it, as they refuse a lag.

**Solving.** A `generic_ode` whose right-hand side reads time (the event time, a clock, a smooth
covariate) is solved one segment at a time between records, never as a batched run of records,
since a run's closures see no time-varying input. Each segment's first step is estimated inside the
segment: diffsol's estimate probes the right-hand side a hundredth of the state's time constant past
the start, which, where the state barely moves (a newborn's weight before its input begins), lies far
past the segment, under clocks and inputs that are not the segment's; there the estimate is made
again with its probe at the segment's end (`ode.rs`'s `keep_first_probe_inside`), as the Rosenbrock
steppers' own estimate always takes it. A right-hand side that reads no time keeps diffsol's first
step bit for bit (`crates/mantra-engine/tests/clocks_first_step.rs`).

**What a model reads of time.** `mantra inspect-model` reports it under `reads`: `time` says whether
the model reads the literal event time and in which units, and `clocks` lists every distinct clock as
authored (its unit included), the contexts a read of it is evaluated in (`dynamics`, `record`,
`dose`, `initial_state`) and those where a read is not guarded by its own `has_time_anchor`, which are
where a subject without an anchor is refused (`crates/mantra-cli/tests/clocks_inspect_cli.rs`).

**Paths that refuse it.** The directional and checkpointed-adjoint research primitives and the
decision probes solve every segment with the subject's first input values, so they refuse a model
that reads `time`, a series-backed covariate or a marker by name. A likelihood expression reads the
record's time wherever the engine scores a whole record (the objective, its derivatives, the Fisher
weight of a record, simulation of a user-defined density); a library likelihood family's bindings
and the diagnostics' laws do not yet carry it and fail with the named "no value here" error.

## Event processes (issue #401)

A `time_to_event` likelihood may declare more than one exactly observed event from the state start. Every
field is optional; a package that declares none keeps its bytes, hash and simulation streams. The model
names marker series, and the event document carries each subject's times.

| Field | Meaning |
| --- | --- |
| `entry` | the series whose one occurrence per subject starts risk (delayed entry) |
| `risk_gaps {suspend, resume}` | series that take the subject out of the risk set and put it back |
| `process` | `{"kind": "single"}` (default), or `{"kind": "recurrent", "clock": "total"}` or `"gap"`, with an `origin` series |
| `assessments` | the series of visits at which an event is found; the event itself is never observed exactly |
| `causes {record_value, causes: [{id, code, hazard}]}` | competing terminal causes, each with its own hazard output |

With `G` the hazard accumulated while the subject was at risk, up to the record, and `h` the hazard there:

| Record | Negative log-likelihood |
| --- | --- |
| an event | `G - ln h` |
| a right-censored record, also the one that closes a recurrent history | `G` |
| an event of a recurrent process | `-ln h`; the closing record carries all of `G` |
| an event found between two assessments, `I` the hazard between them | `G - ln(1 - exp(-I))`, `G` to the earlier one |
| an event of cause `k` | `G - ln h_k`, `G` accumulating the total |

`G` is integrated only inside the risk windows, so a window's hazard is never the difference of two totals.

- **Gap clock.** The hazard reads `time_since` the anchor `{"kind": "event", "endpoint": <its own>}` with
  `select: last` and `side: before`: at an event the clock still reads the gap that ends there. The first gap
  runs from the state start, or from `origin` under a delayed `entry`, which must then be declared. Under
  `total` the hazard may not read that anchor. No other endpoint, state or dose may read it at all.
- **Causes.** The endpoint's prediction must be an `add` of exactly the causes' outputs. An event record's
  declared record value holds its cause's `code`; a censored record names none.
- **Entry law.** A delayed entry leaves a choice the data cannot make: whether the random effects are those of
  the subjects who entered (`entrant_population`) or of the population they survived from
  (`origin_population`, whose likelihood is divided by the marginal probability of surviving to entry). It
  belongs to the analysis, not the model, and a subject scored without one is refused.
  - `--entry-law` on `simulate`, `evaluate-population`, `diagnostics` and `fit`, or a pipeline stage's
    `entry_law`, declares it. `simulate --fit` takes the fit's law and refuses another.
  - Under `origin_population` the objective is `survival_selected(<objective>)`: the scored negative
    log-likelihood less that of every subject being event-free at its entry, each by the same approximation.
    The result's `entry_law.selection` holds both parts, their difference and each subject's share.
  - `rtr`, `rbfgs`, `bfgs`, `lbfgs`, `natural-gradient`, `fisher` and `euclidean` fit it. Every other
    optimizer, a population prior and a saddle audit refuse it by name. Its uncertainty is read from the
    observed Hessian alone.
- **Simulation.** A recurrent event is drawn where `G` reaches a running sum of keyed exponential draws; an
  assessed event is drawn exactly, then reported as the interval between the visits around it; a cause is
  drawn by the hazards at the event's own time.
  - Under `origin_population` a subject's random effects are drawn again until it survives to its entry, at
    most 10,000 times, and a subject that never does is a named failure.
  - `simulate --follow-up-ends-at ENDPOINT` keeps every other endpoint's record after that endpoint's
    terminal event as excluded, with the reason.

Refused by name: causes or assessments of a recurrent process; causes with assessments; an event before
entry or inside a gap; an event found at an assessment after the declared `end_of_follow_up`; two events at one time; a recurrent history with no closing record; a missing or
undeclared cause; a reset; and simulation of a plan that is not single-level.

`mantra vpc` checks each process by its own curve (`docs/vpc.md`, "Event processes"), and
[`validation/tte_processes`](../validation/tte_processes/README.md) is the evidence.

## Model events (issue #194)

`scientific_model.model_events` declares rules that emit events at times the model computes; see
[`docs/model-events.md`](model-events.md) for the grammar, the total order, the refusals and the
trace. A rule names a trigger (`state_start`, a record anchor with `select` `first`, `{index: n}` or
`each`, or an event of an earlier rule) and an ordered list of events, each a `delay` (a literal or an
individual parameter, in a declared `unit` that equals the events' time unit in scale) and an action
(`dose`, `reset` or `breakpoint`). The expression leaf `{"op": "model_event_reached", "rule": R,
"ordinal": N}` is 1 once that event has been reached and 0 before it; it is lowered at compile time to
the anchored moving switch (a `select` on a `time_since` clock, guarded by `has_time_anchor`) of the
event's trigger and cumulative delay, so its instant is exact at every derivative order and no
evaluator sees it. Rules execute on the `generic_ode` event loops, with group-, occasion- and
period-level random effects at the full and the truncated derivative scopes, and natively on the
one-compartment, Michaelis-Menten, zero-order elimination, matrix-exponential, mammillary (central
or depots, split fractions, release windows and absorption submodels included) and integer-stage transit closed forms of a
single-level model, `iov_lumped` ones included, whose rules need no trajectory (issue #332). Any other closed-form
component in a model with rules compiles as the `generic_ode` it solves (compilation notice
`lowered_for_model_events`, whose reason names the feature, issue #326). Every other combination is
refused by name.

Issue #326 adds `scientific_model.model_event_registers` (`[{id, initial}]`, omitted when empty, so a
package without registers keeps its bytes and semantic hash), a rule's optional `guard`, the `set`
action, `{"source": "expression"}` event values and an event's `state_read`. Two leaves are read by
rules alone: `{"op": "register", "id": R}`, a register's value in force where it is read (a guard, an
event or `set` value, or a dose value through an individual parameter), and `{"op": "assessed",
"endpoint": E}`, the endpoint's prediction where a guard is read. Both resolve through synthetic
`fixed` slots (`model_events::register_slot`, `assessed_slot`) the engine fills there; a read
anywhere else is refused when the model compiles.

Issue #479 adds the trigger `{"kind": "condition", "when", "initial_value", "persistent",
"precedence"?}` and the action `{"kind": "assign", "targets": [{"compartment", "value"}]}`: each time
`when` turns true, one event gives the named compartments new amounts, at once or after a delay. The
two go together, and a model's rules are all of this kind or none is; `docs/model-events.md`,
"Condition triggers", has the order, the ties and the refusals.

## Processed values (issue #317)

`processed_values` declares summary metrics of a model signal over finite windows, held as scalars
the model reads. A composition's `processed` node flattens to one (`docs/model-composition.md`), and
a package may declare one directly:

```json
"processed_values": [{
  "id": "CMAX1",
  "source": {"expression": {"op": "divide", "numerator": {"op": "state", "id": "central"},
                            "denominator": {"op": "individual", "id": "V_i"}},
             "unit": {"symbol": "mg/L"}, "estimand": "continuous_prediction", "label": "pk.CP"},
  "metric": {"kind": "maximum"},
  "window": {"kind": "anchor_interval", "anchor": {"kind": "dose", "basis": "record"},
             "select": "first", "start_side": "after", "end_side": "before"},
  "availability": {"kind": "after_window", "before": {"kind": "refused"}},
  "unit": {"symbol": "mg/L"}
}]
```

- `{"op": "processed", "id": ID}` reads the value and `{"op": "has_processed", "id": ID}` is 1
  where it is available and 0 where it is not. Both resolve through synthetic slots the engine
  fills per subject (`processed_values::value_slot`, `available_slot`), with the value's
  derivatives, so every path that reads a data slot reads a processed value. A `select` on
  `has_processed` against a constant guards the branch where it is 1; a read outside such a guard
  is refused at compilation in dynamics, a dose value or an initial value (for a value available
  only after its window) and per subject at a record before the window closes. An individual
  parameter that reads one varies within a subject, as one that reads the event time does
  (#303), and is inlined into the dynamics.
- The metric, window, availability, unit and estimand are the composition node's
  (`docs/model-composition.md`); `processed_values::validate_declaration`, `check_unit` and
  `compile` hold them. The source reads states, parameters and covariates, never another processed
  value. Processed values compile only on a `generic_ode`, which then stays on the integrator
  (`kept_on_integrator` says why): an integral-family metric adds a hidden quadrature compartment
  after the model's own, `__processed_quadrature::ID` with `d q/dt = window * source`, which no
  reset, route, endpoint, compartment listing or steady-state certificate addresses. A reference
  value compiles a reference model of the source's states alone (`ReferencePlan`).
- The field is omitted when empty, so every package without one keeps its canonical form and
  semantic hash; a reader that predates it refuses the field.

## Linear algebra (issue #68)

`{"op": "linear_algebra", "function": ..., "n": N, "matrix": [...], ...}` computes one **scalar**
from a dense `N x N` matrix whose `N*N` entries are ordinary expressions, given row-major.
`Expression` stays scalar-only: there is no vector-valued node and no extract node, so a model that
needs several components of a solution states one `solve` per component.

| `function` | extra fields | value |
|---|---|---|
| `solve` | `vector` (`b`, N entries), `index` | component `index` of `x` in `A x = b` |
| `det` | none | `det(A)` |
| `inverse_entry` | `row`, `col` | `(A^-1)[row, col]` |
| `quad_form` | `vector` (`x`, N entries) | `x' A x` |

A field a function does not use must be absent, `N` is `1..=16`, and indices are zero-based and
`< N`; anything else is a compile error. The motivating use is a conditional slope vector from a
covariance matrix, `beta = Sigma_xx^-1 Sigma_xy`, built from `omega` cells (diagonal and
off-diagonal, issue #97) so the effects are inferred from the baseline (co)variance rather than
written out by hand. Because an `omega` cell is promoted to an ordinary fixed coordinate before the
Laplace chain is differentiated, a `linear_algebra` node over omega cells needs no function-specific
derivative code on the plain single-level chain; the other chains keep the omega-leaf rejection.

**Derivatives.** `solve`, `det` and `inverse_entry` run Gauss-Jordan elimination written only with
`add`/`subtract`/`multiply`/`divide` over the derivative carrier, so every order the carrier supports
is exact. Partial pivoting picks the row of largest `|value|`: a plain-value branch, not a subgradient
choice. No step skips an entry whose *value* is zero, since a zero-valued carrier can hold a nonzero
derivative. A pivot below `1e-12 * max|A_ij|` is an explicit `Numerical` error for all functions
except `quad_form`, which involves no elimination: a near-singular matrix is never solved
silently, and `det` of a singular matrix is an error because elimination cannot carry its
derivative through a vanishing pivot.

**Where it is legal.** Individual-parameter and likelihood expressions, and (issue #433)
`generic_ode` derivatives, directly or through an individual parameter, with the state among the
entries. The lowered tape holds the node as one operation over its entries' slots and evaluates it
with the same elimination as the tree walk, so the two agree to the bit on every carrier (value,
first, second and the third- and fourth-order closures, tangents). The two decisions elimination
makes on values, the pivot row and the singular test, are the carrier's: a recorded tape program
(issue #425) writes them as guards, so a program holds wherever the pivots fall as recorded and
stops elsewhere, and compiled code gives the walk's bits. A state at which the matrix is singular
is the same named `Numerical` error on the tape and the walk, which an integrator treats as any
right-hand side with no value there. The lane carriers have no form of it and refuse a tape that
holds one by name. The affine-state proof (issue #139) reads a node over no state as a coefficient
and refuses one over the state as `nonlinear_operation` `linear_algebra`, so such a component runs
on the integrator. `fixtures/generic_ode_michaelis_menten_linear_algebra.model.json` writes
Michaelis-Menten elimination as a 2x2 `solve` whose pivot row swaps, checked against the
Lambert-W oracle with its derivatives. The unit check infers
each entry and leaves the result's unit unconstrained with a note, since a covariance-like matrix
mixes units `u_i u_j` and no single rule is sound. The PharmPy adapter rejects the operator
explicitly rather than translating it lossily. The independent reference evaluator computes the
same functions by cofactor expansion and Cramer's rule, not by elimination.

## Networks (issue #56)

`scientific_model.networks` declares feed-forward networks, and
`{"op": "network", "network": ID, "inputs": [...], "output": OUT}` reads one named output of one,
its inputs bound in declaration order. Read in an individual parameter it is a neural covariate
effect; read in a `generic_ode` component's `derivatives` it makes a neural ODE, hybrid or fully
neural. `docs/neural-networks.md` is the contract; in short:

| field | meaning |
|---|---|
| `inputs[]` | `id`, `unit`, `center`, `scale`: the network reads `(value - center) / scale`, dimensionless; `center` and `scale` are in `unit`, which the bound expression must have |
| `layers[]` | `kind` (`dense`; `dropout` and `batch_norm` refused by name), `width`, `activation` (`identity`, `tanh`, `expit`, `softplus`; `relu` refused by name), `weights` (`width * fan_in` slots, row-major), `bias` (`width` slots or absent), `skip_from` (an identity skip after the activation from the inputs, 0, or an earlier layer of equal width) |
| `outputs[]` | one per unit of the last layer: `id`, `unit`, `transform` (`identity` or `positive`, `log1p(exp(h))` with `offset >= 0` and `scale > 0`), `offset`, `scale`, giving `offset + scale * transform(h)` in `unit` |
| `initialization` | optional `{method: glorot_uniform or glorot_normal, seed, digest}`: the recipe the parameter weights were drawn from and the SHA-256 of the draw, re-drawn and checked at compile |

A weight or bias slot is `{"parameter": id}`, a structural, real-domain, dimensionless population
parameter (one id in two slots is one shared coordinate), or `{"constant": value}`, a frozen weight.
Compilation lowers each distinct call, before every other pass, into synthetic definitions
(`__network::...`) built from the grammar's scalar operations, so every evaluator, derivative order
and kernel reads a network with no network-specific code, and the unit check sees the declared-unit
constants. The field is omitted by every package without networks, whose canonical form and semantic
hash are unchanged; a `v1alpha3`/`v1alpha4` package and a composed child refuse it by name.

## Spatial fields (issue #22)

`scientific_model.spatial_fields` declares at most one 1D reaction-diffusion field
(`docs/differential-pde.md`). It is omitted when empty, so a package without one keeps its bytes
and semantic hash. A field has:

- an `id`: the component its endpoints name and the state its reaction reads;
- a `unit`;
- a `domain`: `dimension: 1`, `geometry: planar`, `extent: fixed {length}`, a domain `unit` and an
  optional `coordinate` the reaction reads as an individual parameter;
- a `mesh`: `uniform_cell_centred {cells}`, 2 to 512 cells;
- a `diffusivity` expression of parameters, effects and covariates;
- an optional `reaction` of the field, time, the coordinate and parameters;
- an `initial` profile, `uniform` or `polynomial` in `x / L`, cell-averaged exactly;
- a `zero_flux`, `dirichlet {value}` or `robin {transfer, exterior}` condition at each end, each an
  expression of parameters only;
- a `sensors` table: an `output`, an optional `selector` record value, and sensors with a code and
  a `point {x}` or `region {from, to}` inside the domain.

The mesh and the sensor positions are part of the law and of the hash; the domain length is never
estimable. Compilation lowers the field first, to the model's one `generic_ode` on cell-centred
finite volumes (states `__field::<id>::NNNN`, typed constants `__field::<id>::dx` and
`__field::<id>::x::NNNN`, one output port per sensor), so every downstream path runs the lowered
ODE; a linear field is proved affine and runs on the matrix exponential. The plan keeps the
authored package and lowers it again on every recompile.

Every endpoint that observes the table's output is one endpoint with one residual law: the plan's
`spatial_fields` table maps a record's selector code to its sensor port, and a record with no code
or an undeclared code is refused by name. The spatial error the mesh leaves is reported, never
controlled, by `mantra spatial-refinement` (`mantra.spatial-refinement/v1alpha1`).

Refused by name: a dimension other than 1; cylindrical and spherical geometry; a moving domain; a
`faces` mesh; advection; a diffusivity reading the field, time or position; a reaction reading
another state; a boundary value reading the state or time; a `record_coordinate` sensor; a sensor
outside the domain; a dose into the field; model events; a time-to-event endpoint on the field; a
second field or a field beside a component; a field in a composition child; a field in a
v1alpha3/v1alpha4 package; and, at a read with no record (a window integral, the checkpointed
adjoint, structural identifiability, the factored dynamics), a sensor-table endpoint.

## Reactions (issue #329)

A `generic_ode` component may declare `reactions` (`crates/mantra-model/src/reactions.rs`), omitted
when empty, so every package without one keeps its bytes and semantic hash:

```json
"reactions": [
  {"id": "binding", "stoichiometry": {"L": -1, "R": -1, "C": 1},
   "rate": {"kind": "mass_action", "forward": {"op": "fixed", "id": "KON"},
            "reverse": {"op": "fixed", "id": "KOFF"}},
   "basis": {"kind": "concentration", "volume": {"op": "fixed", "id": "V"}}},
  {"id": "synthesis", "stoichiometry": {"R": 1},
   "rate": {"kind": "expression", "expression": {"op": "multiply", "args": [
     {"op": "fixed", "id": "KSYN"}, {"op": "fixed", "id": "V"}]}}}
]
```

- `stoichiometry` maps each state the reaction changes to a signed, finite, nonzero number
  (negative for a consumed species). A modifier is read by the rate and never listed.
- `rate` is `mass_action` (`forward * prod x_r^|n_r|` over consumed species, minus `reverse * prod
  x_p^n_p` over produced species where a `reverse` is declared; reversibility is declared, never
  inferred) or `expression`, any ordinary expression.
- `basis` is `amount` (the default, omitted) or `concentration` with a `volume`: the rate is in
  concentration per time, a mass-action term reads `x / volume`, and the flux is `volume * rate`.
  A volume that reads a state or the event time is a time-varying volume and is refused.

The `derivatives` stay mandatory and are what every evaluator reads. The compiler **proves** each
state's derivative equal to `sum_j N_sj v_j` by a structural normal form: sums, differences,
negations and products flattened and distributed, a division by a monomial carried as negative
exponents, an integer power of a single factor carried as its exponent, every other node one factor
keyed by its canonical JSON, and coefficients compared to `1e-12` relative. Nothing is decided by
evaluating at sample points. A mismatch is refused, naming the state and the terms of `derivative -
N v` that do not cancel. The proof is a sufficient check: two equal expressions the normal form does
not identify (`exp(a + b)` against `exp(a) * exp(b)`) are refused, never accepted on a sample. Also
refused by name: a duplicate reaction id, a stoichiometry naming an unknown state, a zero or
non-finite coefficient, a `reverse` constant on a reaction that does not both consume and produce,
states of one reaction whose declared `state_units` differ (a coefficient is a number), and a
normal form past 4096 terms. The derivatives are written from the reactions by `mantra model
derive-derivatives` (and kept in step by `add-reaction` and `remove-reaction`), never by the
compiler, so the package always carries the dynamics it executes; this departs from the slice-1
design note, which let the compiler fill omitted derivatives, so that no reader of the source graph
meets a component without them.

A verified declaration gives the plan (`CompiledOdeComponent::reactions`):

- the stoichiometry matrix `N` and each reaction's flux expression in amount per time;
- the **conserved moieties**: a basis of the left null space of `N`, found by exact rational
  Gauss-Jordan elimination, scaled to integers; `null`, never an empty list, where that is not
  exact (a coefficient with more than six decimal places, or an elimination past 128-bit integers).
  `inspect-model` lists them under the component's `reactions`;
- the model map's flows (`declared_reaction` provenance): each consumed species transfers to each
  produced one, a reaction that produces nothing is a removal, and one that consumes nothing is a
  detail of what it produces;
- output-trace fluxes: `{"flow": "reaction", "reaction": ID}` evaluates the flux at the row's state.

A composition refuses a child that declares reactions (a link's input terms would break the proof),
and a processed value's reference subsystem keeps each reaction restricted to its states.

## Algebraic variables (issue #22)

A `generic_ode` component's optional `algebraic` list declares a semi-explicit DAE of index one,
`x' = f(x, z, p)`, `0 = g(x, z, p)` with `g_z` nonsingular (`docs/differential-dae.md`). Each
entry has:

- an `id`, unclaimed by any compartment or other declaration and read by `state` leaves;
- an optional `unit`;
- a `constraint` expression whose root is the variable;
- an optional `guess` (default 0), where the consistent start's Newton begins. It is not an initial
  value: the start is the constraints' root.

The constraints may read the states, every algebraic variable, individual parameters and
definitions, never `time`. Derivatives, definitions and interface outputs may read the variables.
An endpoint reads one through an output; `prediction.compartment` names compartments only.

The compiler matches each constraint to a variable it reads, structurally (reads through
definitions count), and `inspect-model` reports the matching. A system with no complete matching
(structurally singular, or of index higher than one) is refused by name. The right-hand-side tape
gains one output per constraint, after the derivatives.

The engine solves `z` by nested elimination wherever the right-hand side is evaluated, so every
integrator steps the reduced ODE `x' = f(x, z(x, p), p)`:

- Newton on values, and `CHORD_STEPS` chord iterations with the root's own `g_z^-1` on the
  derivative carrier, exact through the fourth order;
- a consistent start by damped Newton from the guesses, the states held; a start with no root
  refuses the whole solve by name;
- each later root tracked from the root at the last accepted solution, along the straight path of
  the inputs. Newton must contract and the root may not jump. A failure rejects the step, and the
  solve is refused by name only at the step floor. A root on another branch is never reported.

A relative pivot of `g_z` below the declared floor (`GenericOdeTolerances::algebraic_pivot_floor`,
`--algebraic-pivot-floor`, default `1e-6`, measured against the largest entry of its row of
`[g_x g_z]`) refuses the solve by name at the start and rejects the step elsewhere.

Refused by name:

- transit dosing, processed values, model events and their registers, hidden Markov chains, random
  effects at a level other than the subject (occasions, groups, `iov_lumped`), dose inputs and an
  `equilibrate` start;
- a delayed state read (a delay differential-algebraic system) and `process_noise` in the same
  component, both at compile;
- a composed child with algebraic variables;
- the checkpointed adjoint and the affine split. A plan with algebraic variables is never proved
  affine, so it never runs on the matrix exponential.

An SBML `algebraicRule` imports as a constraint (`docs/exchange.md`). A package without
algebraic variables keeps its bytes and semantic hash.

## Delayed states (issue #22)

A `generic_ode` component's derivative may read a state's value one constant lag ago
(`docs/differential-dde.md`):

```json
{"op": "delayed", "state": "A", "lag": {"source": "fixed", "id": "TAU"}, "unit": {"symbol": "h"}}
```

- `state` is a compartment of the same component.
- `lag` is `{"source": "literal", "value": tau}` (finite, positive) or `{"source": "fixed", "id":
  P}`, a population parameter whose domain excludes zero (`positive`, `greater_than` a non-negative
  bound, `bounded` above a non-negative lower bound), its unit, if declared, equal to `unit`.
- `unit` is a time unit, held to the events' time unit at binding as a `time` leaf's is.

The leaf is legal only directly inside the component's `derivatives` and is refused first in
compilation anywhere else. Each state a delayed leaf reads declares its past in the component's
`history`, keyed by state:

- `{"kind": "value", "value": <InitialValueSource>}`: a literal, or an individual parameter
  evaluated at the past instant, whose `time` leaf reads that instant. It may not read a state, a
  delayed state, another clock, a processed value or a register.
- `{"kind": "series", "unit": U, "offsets": [...], "values": [...], "interpolation": "step" |
  "linear"}`: offsets from the state start, strictly increasing, the last exactly 0. A `step`
  series is right-continuous; a read before the first offset is refused.

Refused by name: a missing history; a history for a state no delayed leaf reads; a vanishing or
negative lag; a delayed read in a model with transit dosing, processed values, model events,
model-sourced dose values, a `gauss_hermite_cohort` or clock switches; a component that also
declares algebraic variables or `process_noise` (at compile); a composition child with delays.

The compiled plan holds `CompiledOdeComponent::delays` (distinct lags, distinct reads, histories),
which `inspect-model` reports under `components[0].delays`. A delayed read lowers to a synthetic
`fixed` tape slot `__delayed::<state>::<lag>` that only the method-of-steps driver fills
(`crates/mantra-engine/src/ode/delay_driver.rs`), at every derivative order on `bdf` and `tsit45`
(and `auto` from second order up; second order and above in `delay_driver/carried.rs`, slice 2).
Every other evaluator that walks the tape fails with `delays::not_carried`, and the occasion-aware,
directional, decision-probe and adjoint entry points refuse the plan by name first
(`ExecutableModelPlan::refuse_delays`). The affine-state proof takes `delayed` as a
nonlinear operation, so a DDE never runs on the matrix exponential, and `affine_split` reports
`DelayedStates`. A package without delays keeps its bytes and semantic hash (`history` is not
written when empty).

## Process noise (issue #22)

A `generic_ode` component may declare `process_noise` (`docs/differential-sde.md`): named
independent standard Wiener `drivers`, a `diffusion` map from state to driver to expression (the
matrix `G`; an absent entry is zero), and an `interpretation`, `ito` (the default) or
`stratonovich`. The drift is the component's own `derivatives`.

```json
"process_noise": {"drivers": ["w"], "diffusion": {"Central": {"w": {"op": "individual", "id": "SW_i"}}}}
```

Stratonovich is accepted only where the compiler proves `G` free of the state, directly or through
a definition that reads it; there the two processes are the same, and a state-dependent
Stratonovich declaration is refused by name. A diffusion entry may not read an `omega` or `sigma`
leaf. Process noise is refused beside processed values, beside algebraic variables or a delayed
state read in the same component (at compile), and on a composition child.

Every endpoint of such a plan compiles to the `kalman_innovation` family, a subject-level law like
`hidden_markov_likelihood`: no path scores its records one by one. The plan is scored by the exact
continuous-discrete Kalman innovation law where:

- the drift is proved affine in the state;
- `G` reads neither the state nor the time;
- each endpoint is a read-out proved linear in the state with `additive_normal`;
- none of model events, hidden chains, population mixtures, clock switches, transit inputs,
  residual effects or a state kept on the integrator is declared.

Otherwise the plan compiles and simulates by Euler-Maruyama, and every scoring path refuses it
with one of the codes `drift_not_affine`, `state_dependent_diffusion`, `time_dependent_diffusion`,
`kept_on_integrator`, `transit_input`, `clock_switch`, `model_events`, `hidden_chain`,
`population_mixture`, `endpoint_readout`, `residual_effect`, `endpoint_likelihood`. There is no
extended Kalman filter and no particle filter.

Derivative contract: the law is generic over `DualNumber`, so `LaplaceContinuous` reads its value,
gradient, Hessian and third and fourth orders in `[fixed; residual; eta]`. The process covariance
over a gap is Van Loan's block exponential on a sub-step `dt / 2^s` with `|A|_inf dt / 2^s <= 1/2`,
doubled `s` times; a single block over the gap is not used. Each record's objective-decomposition
term is its one-step-ahead innovation density. Simulation needs a declared grid
(`RuntimePolicy::sde_grid`, `mantra simulate --sde-step`); a package without process noise keeps
its bytes and semantic hash.

## Units (issue #71)

Every `unit.symbol` in a model package and every canonical unit in an event document is an
executable [UCUM](https://ucum.org) code (case-sensitive form). A code that does not parse is a
structural error, not a display string: `L*h`, `week`, `half-hour` and the empty string are all
rejected (write `L.h`, `wk`, `30.min`). The authored spelling is preserved on the wire; the
dimension and scale are derived from it by the unit engine behind `mantra_types::units::UnitEngine`
(currently `ucum-units`). Dependency types never appear in the model package or the
`ExecutableModelPlan`, so the engine can be replaced without a schema migration.

MANTRA is stricter than UCUM in three places:

- **Amount of substance is a dimension.** UCUM treats the mole as a dimensionless number, so `mmol`,
  `1` and `10*6` would be interchangeable; here `mmol/L` is not commensurable with `mg/L` or with a
  count. Mass to moles needs a declared molar mass, which a unit code cannot supply.
- **Offset and logarithmic units** (`Cel`, `[degF]`, `dB`, `[pH]`, `[arb'U]`) are rejected: an affine
  map is not a scale factor and cannot be applied to a rate, a covariance or a derivative.
  Arbitrary units are written with the annotation `{au}` on `1`.
- **Scale is part of agreement.** `mL` where `L` is declared is an error even though the dimension
  matches, because the kernels run on raw scalars and nothing inserts a conversion.

### What `compile()` checks

Units are inferred through every individual-parameter expression and compared with the declared
unit: `add`, `subtract`, `min`, `max` and `select` branches need equal units, `multiply`/`divide`
compose, `sqrt` and integer or rational `pow` take exact roots, and `exp`, `log`, trigonometric and
special functions need a dimensionless argument. Numeric literals and random effects adapt to
additive context. The check is *gradual*: a covariate, `generic_ode` state or likelihood leaf
carries no declared unit, is treated as unknown, and is listed in
`ExecutableModelPlan::unit_report.unverified` rather than counted as verified. Built-in components
have their roles checked (clearance is volume/time, volume is a volume, rates are `1/time`,
Michaelis–Menten `Vmax/Km` is `1/time`).

`endpoints[].unit` optionally declares the unit of an endpoint's observations and predictions.

### Model/data boundary

`mantra_engine::unit_boundary::validate_plan_against_units` compares the unit contract a compiled
plan implies (time from its rates, amount from `Km` and `endpoint.unit * volume`, concentration from
`endpoint.unit`) with an event document's `units`. The CLI runs it in `load`, so every command that
combines a model with events goes through it. A mismatch is an error; conversion is the data binding
profile's job, whose `factor` is itself checked against the units it names.

Evidence: `crates/mantra-engine/tests/unit_reparameterization.rs` authors one model in
`h`/`mg`/`L` and in `min`/`ng`/`mL`, shows identical physical predictions after exact conversion,
and rejects each model against the other's events.

### `generic_ode`, dose sources and likelihoods

A `generic_ode` component may declare `state_units`, a map from compartment id to unit. A declared
state types the `state` leaf, and each `derivatives[i]` must then infer to `state_units[i] / time`;
`initial_state` from an individual parameter must be in the state's unit, and `transit` dosing needs a
`1/time` rate and a dimensionless bioavailability. The time unit the derivatives imply is recorded in
`unit_report.implied_time_units`, and the model/data boundary compares it with the event document's
time unit and the dosed compartment's state unit with its amount unit. One solve has one time axis:
derivatives that imply different time units are an error. A compartment with no declared
unit is unverified, never assumed. A zero-order elimination rate must be an amount per time.

`dose_values` slots sourced from an individual parameter must have the dimension of what they supply
(amount = mass or amount of substance, rate = amount/time, duration and lag = time, bioavailability =
dimensionless), and an amount must agree with the dosed compartment's state unit.

With `endpoints[].unit` declared, `prediction`, `observation`, `lloq`, `uloq` and `lag` in a
likelihood expression carry it. A built-in `additive_normal` or the additive part of a combined shape
needs an SD in that unit, a proportional SD must be a plain number, and a `custom` likelihood's
negative log density must be dimensionless. `ln` of a dimensioned argument is accepted inside a
likelihood only (the density's normalization constant `ln σ`); `(y - pred)/σ` with σ in another scale is
rejected as a scaled dimensionless number. A predicted compartment must agree with that compartment's
declared state unit.

### Decisions and derived metrics

A derived-metric `scale.output_unit` must be UCUM, and when the endpoint declares a unit the factor must
equal the conversion between the two (`mg/L` → `ug/L` is 1000). A decision variable's `unit` must be the
event document's unit for the field it writes (`event_amount` in the amount unit, times and intervals in
the time unit, `infusion_rate` in amount/time), and a criterion's `target`/`condition` unit must be the
unit its metric is computed in (Cmax in the endpoint unit, an integral in endpoint unit × time, a time
metric in the time unit). What cannot be derived (an endpoint with no unit, an event document with no
units) is not checked.

### Declared unit definitions (issue #240)

A package may embed a `mantra.unit-definitions/v1alpha1` document as `scientific_model.unit_definitions`
([`docs/unit-definitions.md`](unit-definitions.md)). It is part of the semantic hash; a package
without it hashes as before. Every unit of the package is read under it.

- An annotation naming a declared substance is part of the unit, as two base dimensions per
  substance (its mass and its amount). `mg{morphine}` and `mg{hydromorphone}` never add, and a
  tagged quantity never adds to an untagged one.
- An estimated relative potency is an ordinary parameter with a substance-ratio unit
  (`mg{morphine}/mg{hydromorphone}`). The definitions themselves are fixed constants.
- Every other annotation keeps UCUM's meaning (none). It is listed in
  `unit_report.ignored_annotations` with where it was written, and by `inspect-model`.

The leaf `{"op": "conversion_factor", "from": U1, "to": U2}` is the declared factor from `U1` to
`U2`, with unit `U2/U1`:
- the factor may come from a molar mass, a potency equivalence (substance ↔ its reference), both,
  or a plain UCUM ratio;
- a conversion the definitions do not declare is refused by name.

The leaf is typed on the desugared model and then lowered to its literal value before anything else
compiles (`unit_conversions.rs`), so no evaluator, derivative or kernel sees it. The plan keeps the
authored model, leaf included. Its authoring text form is
`conversion_factor("mg{morphine}", "nmol{morphine}")`.

At the model/data boundary both sides' units are read under the model's and the events' definitions
merged. A substance or equivalence declared differently by the two is refused by name.

### PharmPy transport

The adapter certificate classifies every unit it carries as `unit_preserved`, `unit_equivalent`,
`unit_rescaled` (never accepted without an explicit conversion) or `unsupported`; a missing unit is never
defaulted to `1`. Equivalence is decided by `mantra units FROM --to TO`, the same engine the compiler uses.

Evidence, tables and figures: `validation/units/README.md`.