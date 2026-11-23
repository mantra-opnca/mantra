# Declarative neural networks (issue #56)

A feed-forward network is a model component: a package declares it once in
`scientific_model.networks` and reads its outputs anywhere an expression may appear, in an
individual parameter, a structural expression, an endpoint or likelihood expression, and (stage 3)
a `generic_ode` right-hand side. Its weights are ordinary structural fixed effects, so simulation,
`LaplaceContinuous` evaluation, fitting, holding, priors, transfer and reports treat them as
they treat any fixed effect. Nothing about a network is runtime policy: solver tolerances, the
derivative route and the optimizer stay outside the package.

This page is the contract. `docs/model-ir.md` ("Networks") lists the fields; the derivative
route for fitting networks of moderate size is #103, documented below as it lands.

## Declaration

```json
{
  "id": "EFF",
  "inputs": [
    {"id": "WT", "unit": {"symbol": "kg"}, "center": 70.0, "scale": 15.0},
    {"id": "AGE", "unit": {"symbol": "a"}, "center": 40.0, "scale": 12.0}
  ],
  "layers": [
    {"kind": "dense", "width": 8, "activation": "tanh",
     "weights": [{"parameter": "EFF_L1_W_0_0"}, "..."], "bias": [{"parameter": "EFF_L1_B_0"}, "..."]},
    {"kind": "dense", "width": 1, "activation": "identity",
     "weights": [{"parameter": "EFF_L2_W_0_0"}, "..."]}
  ],
  "outputs": [{"id": "EFFECT", "unit": {"symbol": "1"}, "transform": "positive",
               "offset": 0.0, "scale": 1.0}],
  "initialization": {"method": "glorot_uniform", "seed": 17, "digest": "sha256:..."}
}
```

and a read of one output:

```json
{"op": "multiply", "args": [
  {"op": "fixed", "id": "CL"},
  {"op": "network", "network": "EFF",
   "inputs": [{"op": "covariate", "id": "WT"}, {"op": "covariate", "id": "AGE"}],
   "output": "EFFECT"},
  {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_CL"}}]}
```

written in the authoring text form as `CL * network(EFF, [WT, AGE], EFFECT) * exp(ETA_CL)`.

- **Inputs** are bound positionally by each call to any legal expression (covariates, parameters,
  random effects, clocks, and, in a `generic_ode` right-hand side, states). The network reads the
  dimensionless coordinate `(value - center) / scale`; `center` and `scale` are in the input's
  `unit`, which the bound expression must have. Scaling is declared, never estimated from data.
- **Layers** are `dense` only. Layer `l` computes
  `z_j = sum_k weights[j * fan_in + k] * x_k + bias[j]` (row-major: one row of `fan_in`
  weights per unit) and `h_j = activation(z_j)`. `bias` is either `width` slots or absent. An
  identity skip, `skip_from: s`, adds the value `s` (0 the input coordinates, `l` the output of
  layer `l`, of equal width) after the activation. One layer is a linear map; any finite number of
  layers of any widths is accepted.
- **Activations**: `identity`, `tanh`, `expit`, `softplus` (written as `log1p(exp(z))`, so it
  keeps its digits and its sign where `ln(1 + e^z)` rounds to zero). `relu` is refused
  everywhere, simulation included, because no derivative path declares a convention for its kink.
  `dropout` and `batch_norm` are refused by name: they are stochastic or stateful and have no
  meaning in a deterministic likelihood or ODE right-hand side.
- **Outputs**: one per unit of the last layer, each `offset + scale * transform(h)` in its
  declared unit. `positive` is `log1p(exp(h))` and requires `offset >= 0` and `scale > 0`, so a
  rate or scale term is positive by construction. A scalar slot reads one named output; a vector
  output is read output by output.
- **Weight slots** are `{"parameter": id}` or `{"constant": value}`. A parameter weight must be
  structural, on the `real` domain and dimensionless. The same id in two slots is one shared
  coordinate (no hidden duplicate). A constant is a frozen weight, a scientific claim recorded in
  the package. Holding a weight during a fit is the ordinary held-parameter request, never a
  property of the package. Random effects never sit in a weight: they enter through the inputs or
  the surrounding expression.
- **Initialization** is a recorded recipe. `glorot_uniform` draws `a * (2u - 1)` with
  `a = sqrt(6 / (fan_in + fan_out))`; `glorot_normal` draws
  `sqrt(2 / (fan_in + fan_out)) * (sqrt(-2 ln u1) * cos(2 pi u2))`; biases are zero. A uniform is
  `((w >> 11) + 0.5) / 2^53` for each little-endian 64-bit word of
  `SHA-256(key || counter)`, `key = "MANTRA_NETWORK_INIT_V1\0" || seed || len(id) || id || layer`.
  The package records the method, the seed and the SHA-256 of the drawn values; compilation
  re-draws and refuses a digest that does not match. The current parameter values are whatever the
  package holds (a fit replaces them), never assumed to be the initial draw. `mantra-reference`
  re-implements the draw, and the two agree to the bit.

## Authoring and the examples

`mantra model add-network` (and `mantra_model_add_network()` in R, `inputs`, `hidden`, `outputs`,
`seed`) writes a network and its
weight parameters, drawn by the recorded recipe:

```sh
mantra model add-network model.json EFF --input WT:kg:70:15 --input AGE:a:45:15 \
    --hidden 4:tanh --network-output EFFECT:1:positive --seed 17
mantra model set-expression model.json CL_i \
    --expression "CL * network(EFF, [covariate(WT), covariate(AGE)], EFFECT) * exp(ETA_CL)"
```

The weights are `EFF_L<l>_W<j>_<k>` and `EFF_L<l>_B<j>` (layers from 1); `mantra model show`
counts them under their network instead of listing them, and `inspect-model` reports each
network's shape, free parameters, constant slots and distinct calls.

Two runnable packages are built this way by `validation/scripts/neural_network_examples.py`,
each with data simulated from itself under a recorded seed (rebuilt byte for byte):

- `fixtures/neural_covariate.model.json` with `.events.json`: an oral one-compartment model
  whose clearance is multiplied by a 2 -> 4 tanh -> 1 positive network of weight and age, 24
  subjects;
- `fixtures/neural_hybrid_ode.model.json` with `.events.json`: the routed two-compartment
  `generic_ode` whose central balance gains a 2 -> 3 tanh -> 1 term of the central amount and a
  renal-function series that steps down at 12 h, with an intravenous and an extravascular dose,
  16 subjects.

Both simulate, evaluate under `LaplaceContinuous` and fit through `mantra fit` with the default
optimizer on the exact closure.

## Compilation

Before any other pass, compilation lowers every distinct call (one network, one list of input
expressions) into synthetic definitions, `__network::<network>::<call>::...`: one per input
coordinate, one per unit of every layer, one per output, and declared-unit constants for
`center`, `scale`, `offset` and the output scale. A call becomes a read of its output definition.
The definitions are the grammar's ordinary scalar operations, memoized per definition by every
evaluator, so:

- the network's value and its derivatives at every order any carrier supports are exact, with no
  network-specific derivative code;
- two reads of the same call evaluate it once per evaluation;
- the units are checked by the ordinary unit check, through the constants' declared units;
- the authored package stays compact (the lowering lives only in the compiled plan, with
  `ExecutableModelPlan::networks` recording each network's slots, parameters and calls), and
  reports list only the declared individual parameters.

**In a `generic_ode` right-hand side.** A call whose inputs read the state is accepted only inside
a `generic_ode` component's `derivatives` (anywhere else it is refused by name). Its definitions
are then scoped to the dynamics: they are never event-scoped (#99), no subject-level evaluation
sweeps them, and the derivative tape inlines them like any individual parameter, so a call is
lowered once however many outputs the right-hand side reads (the tape's op count is held by a
test). The affine-in-state proof (#139) reads through them, so a network is affine exactly where
its operations are: a `tanh`, `expit` or `softplus` layer on the state is `nonlinear_operation`
by its wire name and runs on the integrator, while an identity-only network is a linear
combination of the states and runs on the matrix exponential (both held by
`crates/mantra-engine/tests/network_generic_ode.rs`, against an independent fixed-step RK4 of the
reference network).

A package of an earlier schema version, and a composed child, refuse a `networks` section by name.

## Fitting and its envelope

A network's weights are fixed effects, so `LaplaceContinuous` and its exact gradient are the
model's ordinary objective and gradient. What changes with the weight count is the cost of the
derivative: the full Laplace closure and the forward-jet implicit adjoint carry every weight as a
coordinate of each subject's joint jet, whose second-order block is dense in all of them.

**`network_reverse` (issue #103).** The implicit-adjoint gradient is the gradient of the frozen
functional

> F = Q(w, theta) + 1/2 <Hbar^-1, H(w, theta)> - lambdabar' grad_w Q(w, theta),

at the subject's mode `w` in the basis `eta = B(c) w`, with `Hbar^-1` and `lambdabar` (`H lambda =
phi`, `phi_a = 1/2 tr(H^-1 dH/dw_a)`) held at their values. In the weights `W`, which enter only
through the observation term `f`,

> dF/dW = d_W f + 1/2 <Abar, d_W d2_eta f> - mu' d_W d_eta f, with mu = B lambdabar and
> Abar = B Hbar^-1 B' (formed from factors; Omega^-1 never appears, issue #280).

A call evaluated once per subject (its inputs read no state, no time and no series) is the
bottleneck the gradient is taken through:

1. the **reduction** (`ExecutableModelPlan::network_reduction`) is the plan with the weights folded
   to constants at their current values and a zero-valued real parameter `delta` added to every
   call output; its gradient-graded jet over `[fixed (without W); delta; residual; eta]` gives the
   conventional, residual and Omega gradient exactly as before, and the eta-jet (order 2) of
   `g_k = df/dy_k` at each `delta_k`;
2. the network's **forward-over-reverse sweep** (`networks::output_slot_derivatives`) on the
   eta-jets of the call's input coordinates gives the eta-jet of `dy_k/dw` for every slot;
3. the Leibniz rule gives the eta-jet of `d_W f = sum_k g_k dy_k/dW`, contracted with
   `(1, -mu, 1/2 Abar)`; a shared parameter sums its slots.

The result is the same gradient, in the same coordinates, at a cost linear in the weights instead
of quadratic. `crates/mantra-information/tests/network_reverse_gradient.rs` holds it equal to the
forward-jet adjoint (1e-9) and to the full closure (1e-8), with a random effect among the network's
inputs and without; each of the three terms, dropped, fails it. A fit records how it computed the
gradient of a plan with networks (`gradient_realization`: `full_closure`, `forward_jet` or
`network_reverse`); `bfgs`, `lbfgs` and `rbfgs` take the implicit adjoint on every kernel for such
a plan under `--laplace-gradient-backend auto`, and `network_reverse` wherever the reduction
exists (`network_reduction` names why it does not: a call reading the state, the time or a
series, a weight read outside its network or by a relation, an `omega`/`sigma` leaf, a mixture,
or an occasion-, period- or group-level effect).

A call inside the dynamics (reading the state) has no bottleneck: its weights' block needs an
adjoint of the eta-jet-augmented ODE, the `ode_jet_adjoint` realization still to come under
#103; until then it is the forward-jet adjoint. The tested envelope (network sizes, subjects,
resources) is the evidence #103 records; no arbitrary-size fitting is claimed.
