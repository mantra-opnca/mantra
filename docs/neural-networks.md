# Neural networks: covariate effects and neural ODEs (issues #56, #103)

A feed-forward network is a model component: a package declares it once in
`scientific_model.networks` and reads its outputs anywhere an expression may appear. That gives
three kinds of model:

| kind | where the network sits | start from |
| --- | --- | --- |
| Neural covariate effect | an individual parameter, such as clearance as a function of weight and age | `fixtures/neural_covariate.model.json` |
| Hybrid neural ODE | one or more terms of a `generic_ode` right-hand side, beside known mechanisms | `fixtures/neural_hybrid_ode.model.json` |
| Fully neural ODE | every derivative of the `generic_ode`, hidden states included | the example in "Neural ODEs" below |

A network may also be read in a structural, endpoint or likelihood expression. Its weights are
ordinary structural fixed effects, so simulation, `LaplaceContinuous` evaluation, fitting, holding,
priors, transfer and reports treat them as they treat any fixed effect. Nothing about a network is
runtime policy: solver tolerances, the derivative route and the optimizer stay outside the package.

This page is the contract. `docs/model-ir.md` ("Networks") lists the fields, and
["The supported envelope"](#the-supported-envelope) says what sizes and designs were tested.

## Neural ODEs

A neural ODE is a `generic_ode` component whose `derivatives` read a network of the state. There is
no separate component kind, so doses, routes, initial states and endpoints work as
[`model-ir.md`](model-ir.md) describes them for any `generic_ode`.

A **hybrid** model keeps the known mechanism and learns what is missing. In the fixture, the
central amount's derivative gains a term of that amount and renal function:

```text
dCentral/dt = Ka_i * Depot + k21_i * Peripheral - (k10_i + k12_i) * Central
              + network(FLUX, [Central, covariate(RENAL)], RATE)
```

A **fully neural** model has no mechanistic term. One network with two outputs can drive an observed
state and a hidden one:

```json
"compartments": ["Central", "Latent"],
"derivatives": [
  {"op": "network", "network": "NODE", "output": "DX", "inputs": [
    {"op": "state", "id": "Central"}, {"op": "state", "id": "Latent"},
    {"op": "random_effect", "id": "ETA_Z"}, {"op": "time", "unit": {"symbol": "h"}}]},
  {"op": "network", "network": "NODE", "output": "DL", "inputs": ["the same four"]}
]
```

- **Between-subject variability** enters through the inputs, as `ETA_Z` does here, or through the
  expression around the call. A random effect never sits in a weight slot. An additive random
  weight can be written as an explicit expression instead of a network.
- **Time** is an input only where the model names it. Without it the dynamics are autonomous.
- **Doses** act on the states through the declared routes, outside the network.
- **Outputs are rates**, in the state's unit per time. Their `scale` sets their size, and a small
  `output_gain` starts the network as a small correction ("Initialization", below).
- **Constraints are the model's.** Nothing keeps a neural state positive or conserves mass unless
  the expression does.

Gradients of the marginal objective take the `network_forward` route when a network reads the state;
the result names it as `gradient_realization`. Variational EM and importance-sampling EM need only
first derivatives of the solve ([`variational.md`](variational.md),
[`importance-em.md`](importance-em.md)). They are research and opt-in.

**What is tested.** Hybrid models were tested in fits and held-out prediction at 33 weights, and for gradient
agreement and cost up to 981 ("The supported envelope", below). A fully neural right-hand side is held to an independent solver
(`crates/mantra-engine/tests/network_generic_ode.rs`), with no recovery or calibration study yet.
Comparisons with published neural ODE models are issue #448.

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
- **Activations**: `identity`, `tanh`, `expit`, `softplus` (`log1p(exp(z))`, so it
  keeps its digits and its sign where `ln(1 + e^z)` rounds to zero, and `max(z, 0) + log1p(exp(-|z|))`
  where `e^z` overflows). `relu` is refused
  everywhere, simulation included, because no derivative path declares a convention for its kink.
  `dropout` and `batch_norm` are refused by name: they are stochastic or stateful and have no
  meaning in a deterministic likelihood or ODE right-hand side.
- **Outputs**: one per unit of the last layer, each `offset + scale * transform(h)` in its
  declared unit. `positive` is the softplus of `h` and requires `offset >= 0` and `scale > 0`, so a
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
  re-implements the draw, and the two agree to the bit. An optional `output_gain` (issue #103;
  `--init-output-gain`) multiplies the output layer's draws and is recorded with the recipe and
  its digest (absent, it is 1 and the package keeps its bytes): drawn at the method's scale, the
  output layer starts a network as a random function of order one, which in a `generic_ode`
  right-hand side is a large spurious flux the first iterations of a fit spend undoing; a small
  gain starts the network as a small correction to the model around it while its hidden units
  keep the method's scale.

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

Two runnable packages, one covariate effect and one hybrid neural ODE, are built this way by `validation/scripts/neural_network_examples.py`,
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

## Programmed networks

A network whose slots are all stated is part of the structural model (issue #447): it is written
down, not fitted. It adds no free coordinate, declares no `initialization`, and a fit takes the
routes it takes without a network (`ExecutableModelPlan::has_network_weights`). A
`network_roughness` prior on one is refused.

`mantra model apply-network MODEL --request EDIT [--output CANDIDATE] [--preview]` applies a
`mantra.network-edit/v1alpha1`: one network and every expression that calls it, together or not at
all. It is the operation `apply_network`, so a project transform and a batch take it too.

- `base_digest` is the package the edit was made against (`package_hash` of `mantra model check`),
  read as the operation meets it: in a batch, the package its earlier operations left.
- `action` is `insert` or `replace`. A replaced network's weights go with it where nothing else
  reads them.
- `network` is the ordinary declaration, each slot `{"constant": v}` or `{"parameter": id}`.
- `calls` gives each site's whole new expression: an `individual_parameter`, the `derivative` of a
  `generic_ode` state or an `output` port. A call inside a likelihood is not a site.
- `reads` names what the new expressions read that the old ones did not, a clock by its operator;
  `shared_parameters` names each slot parameter read in more than one place.
- `checks` states outputs at declared inputs. Weights are row-major, one row of inputs per unit;
  where the column-major reading of a layer is another network, a check must tell the two apart.

Refused by name, with nothing written: a stale base, a declared recipe, a weight count or order the
checks contradict or do not settle, a zero or non-finite scale, an unsupported activation, an
unstated read or sharing, a call at a site the edit does not name, and a result that does not
compile (wrong units among the reasons).

### Replaying a script of proposals

`mantra propose-effect replay MODEL EVENTS REQUEST PROPOSALS --journal FILE` (research) scores a
scripted list of such edits. Nothing here proposes a network.

- The request (`mantra.network-replay-request/v1alpha1`) fixes the parent's digest, the one network
  id and the call sites allowed, limits on layers, units and nonzero slots, the number of trials,
  the split of the subjects, the parameters and random-effect blocks a fit may move, the held-out
  density and the selection rule. The split must place every subject in exactly one of `train`,
  `visible` and `hidden`.
- Each proposal (`mantra.network-proposals/v1alpha1`) carries an edit, a hypothesis and one purpose
  per unit.
- The parent is fitted and scored first, as the baseline. Each proposal in order is applied, fitted
  on the training subjects (`LaplaceContinuous`, `rtr`, every parameter the request does not free
  held) and scored on the visible subjects by `PlugInHeldOutDensity`.
- Every attempt spends one trial: `rejected`, `duplicate` (the edited package was already
  attempted), `fit_failed`, `not_converged`, `scoring_failed`, `insufficient_gain` or `accepted`.
  A failed subject or an unqualified density leaves a candidate with no score, never a partial sum.
- The best visible gain over the baseline is chosen among the accepted. Within `tie_margin` of it
  the fewest nonzero slots win, then the lowest digest. With none accepted the baseline is kept and
  the report says so.
- The hidden subjects are read once, after the choice, at the training estimates. The attempts are
  computed from events that do not hold them, so no change to them moves `visible_trace_digest`.
- The journal is appended to after each attempt. A run given it again goes on from it; one made for
  another request, parent, visible data or runtime policy is refused. The thread count is no part of
  that, and the report is the same bytes at any.
- `--visible-only` stops at the choice: the report has no `hidden` part, and the script may grow. A
  later run tries what was added after the attempts the journal holds, and refuses a script that
  changed, dropped or reordered one of those. This is how a proposer sees a score before its next
  proposal.
- The journal is sealed before the hidden subjects are read. A sealed journal takes no further
  attempt, so no proposal can be made with a hidden result in view.
- With `fit.parameters` and `fit.random_effect_blocks` empty, nothing is estimated: the **fully
  specified control**, every model scored at the values it declares. It reports the same
  `PlugInHeldOutDensity` as `mantra held-out-density` does at that package's values.

There is no time limit on an attempt, only `max_iterations`: a clock would make the trace depend on
the machine. [`validation/iwsp/`](../validation/iwsp/README.md) holds the evidence: ten
agents' networks on three tracks, better than the parent where it was wrong and no better than a fixed
list of eight networks.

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
reference network, which also holds both endpoints of a two-endpoint hybrid model to it). A call
reading the state is refused by name outside the derivatives, in an output port observed at a
record included.

A package of an earlier schema version, and a composed child, refuse a `networks` section by name.

## Fitting and its envelope

A network's weights are fixed effects, so `LaplaceContinuous` and its exact gradient are the
model's ordinary objective and gradient. What changes with the weight count is the cost of the
derivative: the full Laplace closure and the forward-jet implicit adjoint carry every weight as a
coordinate of each subject's joint jet, whose second-order block is dense in all of them.

The full closure (a fit's `--laplace-gradient-backend full-implicit-closure`, and the observed
information a fit's default uncertainty step reads) is fourth order: each subject's pass holds a
Hessian-graded carrier, `O(p^2 q^2)` entries, for every fixed effect it seeds and every individual
definition it evaluates, the ones a network is lowered into among them, so `O(p^3 q^2)` per
subject. It is refused by name where that estimate passes `FULL_CLOSURE_SUBJECT_BYTES_LIMIT`
(512 MiB per subject, a fixed number so the refusal is the same on every machine and thread
count; measured peaks were 0.7 to 1.4 times the estimate for covariate networks of 49 to 229
weights), which for a covariate network is from about 200 weights. A `generic_ode`'s estimate also
counts its tape operations and its solver's matrices (#476). A fit keeps its estimates and
names the refusal as `uncertainty_unavailable` (issue #323).

**A fit's uncertainty is conditional on the weights by default.** A network's weights are a
deliberately over-parameterized swarm with null and weak directions, so the parameter uncertainty
report (`mantra fit`'s default step, `mantra uncertainty`) holds every network weight at its
estimate (`ParameterUncertaintyRequest::network_weights`, `conditional`): its metric, covariance
and draws are of the other parameters conditional on the weights, read off the closure on the plan
with the weights held, so its cost is that of the model without the network. The report records
what it held (`conditional_on_network_weights`), the weights take no standard error, and it is
never qualified, with the diagnostic `conditional_on_network_weights`: conditioning is not
marginalizing, and a parameter the network can trade off against (an output's scale against `CL`
in `CL * network(...)`, a network flux against a linear clearance) has a conditional standard
error below its marginal one. The metric is the full observed information's block over the other
parameters, not its Schur complement (`crates/mantra-fit/tests/network_uncertainty.rs`). A reader
that applies a report's draws or covariance to every coordinate of the model (derived metrics and
simulation with parameter uncertainty, an uncertainty ensemble, `prior from-fit`, FREM prediction
and report) refuses a conditional report by name. `network_weights: included` asks for the full
information, under the closure's size limit. Before the refusal a 369-weight fit's
uncertainty step took more memory than the machine had. Every literal of the closure's pass is
built in its carriers' graded shape (`mantra_model::with_graded_literals`), bit for bit the same
numbers: a dense literal is `O(n^4)` at any width.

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
inputs and without, and through a nonlinear ODE observed on two endpoints with their own residual
parameters, the network read in clearance and in the second endpoint's output port (1e-6, the ODE
tolerance); each of the three terms, dropped, fails it. A fit records how it computed the
gradient of a plan with networks (`gradient_realization`: `full_closure`, `network_reverse` or
`network_forward`); `bfgs`, `lbfgs` and `rbfgs` take the implicit adjoint on every kernel for such
a plan under `--laplace-gradient-backend auto`, and `network_reverse` wherever the reduction
exists (`network_reduction` names why it does not: a call reading the state, the time or a
series, a weight read outside its network or by a relation, an `omega`/`sigma` leaf, a mixture,
or an occasion-, period- or group-level effect).

**`network_forward` (issue #103).** A call inside the dynamics (reading the state) has no
bottleneck: the state it reads depends on every weight through the solve. It takes the same
implicit adjoint on the joint jet, made linear in the weights in two steps:

1. **The jet keeps one theta-typed index per slot** (`GradingPolicy::ThetaLinear`). The adjoint
   reads `d_theta f`, `d_theta d_eta f`, `d_theta d2_eta f` and the eta-jet, never a slot with two
   theta-typed indices, so `d2` drops its theta-by-theta block as `d3` already did (`Tensor2`'s
   theta-linear layout; the augmented ODE carries no component for it). A carrier over `p`
   theta-typed coordinates and `q` random effects then stores `O(p q^2)` entries, not `O(p^2)`.
   A literal is built in the same shape inside the pass (`with_theta_linear_literals`), where it
   is otherwise dense to fourth order: `O(n^4)` entries, gigabytes at a few hundred coordinates.
   The retained slots are `Gradient`'s, bit for bit (`theta_linear_d2_gives_the_gradient_grading_
   bit_for_bit`).
2. **Each call is evaluated in one step** (`network_fusion`). A theta-linear carrier is its
   eta-jet `b` (order 3) plus, per theta-typed coordinate `t`, the eta-jet `tau_t` (order 2) of
   its derivative along `t`. A call's outputs have the network evaluated on the inputs' eta-jets
   as their `b`, and
   > tau_t(y_k) = sum_i (dy_k/dx_i) tau_t(x_i) + sum_s (dy_k/dW_s) tau_t(W_s),

   the two Jacobians read as order-2 eta-jets from one forward-over-reverse sweep per output
   (`networks::output_and_input_derivatives`) and a weight's `tau_t` the constant its seed puts on
   its own coordinate. The walk of the call's own ops (`O(p)` operations of `O(p)` entries each)
   is skipped; which ops those are is fixed at compile time (`TapeNetworkCall`), and which calls
   fuse is decided once per solve from the weights' carriers (a weight that is not a plain seeded
   coordinate leaves its call to its ops).

Its higher-order pass runs on the jet stepper (`GenericOdeSolverMethod::Rodas4Jet`, #145)
whatever the policy names at that order (owner decision, 2026-11-23). The widened `bdf` system
integrates one scalar per retained slot, and its Jacobian, found column by column and applied one
slot at a time through the tape, grows with the square of the weights: on the hybrid example, one
thread and 16 subjects, `bdf` took 2.4 s at 67 weights and 197 s at 981 (log-log slope 1.64), the
jet stepper 7.6 s and 125 s (slope 1.05). The jet stepper's Newton matrix is the physical state's
width in jet arithmetic, and its step decisions read primal values only, so every derivative rides
one step sequence: the realization is the forward-jet adjoint's gradient on that stepper to
rounding (`1e-12`), and the full closure's to the solver's tolerance, by exactly the forward jet's
own gap to it (#333; `crates/mantra-information/tests/network_forward_gradient.rs`). Below about a
hundred weights the jet stepper costs about three times `bdf`. The fused walk is held to the
scalar walk on theta-linear jets to `1e-12` (`a_fused_call_is_the_scalar_walk_on_theta_linear_
jets`, with two hidden layers, a skip, a frozen weight and a `positive` second output). In the
`mantra` binary the right-hand side, fused step included, runs as compiled code once a background
thread has compiled it, with the walk's bits (issue #425, `docs/execution-contract.md`);
`MANTRA_KERNEL_JIT=stats` says what ran. The tested
envelope (network sizes, subjects, resources) is the evidence #103 records; no arbitrary-size
fitting is claimed.

**`contracted_adjoint` (issue #455, declared).** `--ode-gradient contracted_adjoint` gives `bfgs`,
`lbfgs` and `rtr` the same gradient from one forward solve and one backward sweep per subject, whose integrated
system does not grow with the weights. It runs under `--generic-ode-solver-higher-order tsit45_jet` or
`vern7_jet`, needs smooth activations (`relu` is refused by name) and equals `network_forward` on the
same stepper to rounding. It is never chosen by `auto`. `docs/execution-contract.md` "The contracted
adjoint gradient" states what it covers, and `validation/contracted_adjoint/` measures it. The same
sweep on tangents gives the observed Hessian (`validation/contracted_curvature/`), so `rtr` steps on
it, and an uncertainty request with `network_weights: included` can be answered at network sizes where the forward closure is
refused: declare `--ode-gradient contracted_adjoint` on the fit. The default report stays conditional
on the weights.

**Choosing a stepper for a neural ODE.** The default policy (`bdf`, with the jet stepper at the
higher order) is implicit: it is the one to keep for a stiff system, and it is what every
equilibrated start needs. A network inside a non-stiff ODE is usually cheaper on an explicit pair,
declared at every order (`--generic-ode-solver-value-only`, `-first-order`, `-second-order` and
`-higher-order`, each `vern7_jet` or `tsit45_jet`): there is no Newton matrix, the recorded program
runs as flat arrays (#437), and the two adjoints become available (`checkpointed_adjoint` for a
first-order stage such as variational EM, `contracted_adjoint` for a `bfgs`, `lbfgs` or `rtr` Laplace fit).
It is a declared choice, never made by `auto`, and a result names the stepper it ran on. An explicit
pair on a stiff system takes very small steps and is the wrong choice there; nothing detects
stiffness for it. `validation/neural_inference/` ran every arm on `vern7_jet`: at 337 weights the
joint Laplace fit took 257 CPU seconds on the forward route and 97 with the contracted adjoint.

All realizations sum the subjects' gradients in subject order through the one reducer, so a
network fit and its uncertainty report are byte-identical at every thread count
(`crates/mantra-fit/tests/network_parallel_invariance.rs`, 1, 2 and 8 threads, in `just check`).
`validation/neural_fit_scaling/README.md` ("Thread and build invariance") records it, with the
old-build versus new-build gate run across the network work.

**The EM stages.** A network's output reaches its individual parameter only through the synthetic
`__network::` definitions it is lowered to, so the mu-reference analysis (`mantra-model`'s
`mu_reference.rs`) proves `CL * network(...) * exp(ETA_CL)` mu-referenced in `CL` with no covariate
term: the network factor is a summand of another shape on the log chart, and no weight is ever a
regressed coefficient, whatever the network's shape. The shared M-step's closed form then moves `CL`
by the shear, which leaves the network factor as it is, and the conditional-Gaussian moment surrogate
moves the weights with every other parameter outside a mu (`a_network_parameter_is_mu_referenced_
without_terms_and_its_weights_are_the_surrogates`, `crates/mantra-fit/tests/iterative_two_stage.rs`).
On `fixtures/neural_covariate` the iterative two-stage stage lowers the Laplace value at every
iteration, from 45.86 to 36.60 in 28 iterations, and stops on `laplace_increase`; `lbfgs` reaches
36.38 in the same default budget of 30.

**What every other path costs at network sizes (issue #103's audit).** Measured at 261 and 977
weights, three random effects and 200 subjects, each path in its own process under a 6 GiB cap:
`lbfgs` and `bfgs` fits with their default (conditional) uncertainty peak at 76 and 345 MiB;
`rtr`, `natural-gradient`, `fisher` and `euclidean` take the full closure and are refused by name
before they build it (1.0 and 41 GiB per subject); `diagnostics` stays under 50 MiB. Three paths
held a `p x p` matrix per subject or per record, so their memory grew as `N p^2`:

- a fit's expected-information metric (`rbfgs`'s, and every metric built on
  `IndividualExpectedFimAtEtaZero` or `ConditionalGaussNewton`) collected every subject's matrix
  before summing them, 1.9 GiB at 977 weights; it now sums subjects in chunks of at most 256 MiB of
  matrices, the same left fold in subject order bit for bit (`a_chunked_weighted_jacobian_is_the_
  one_maps_sum_bit_for_bit`), and peaks at 529 MiB;
- `mantra information` built the per-record decomposition and wrote only its matrix, past the cap at
  977 weights; it now takes `information_totals`, the same dispatch without the per-record matrices
  (byte-identical output), at 183 and 544 MiB, as do the design and curvature callers that read only
  the matrix;
- a per-record report (`mantra geometry`'s attribution, the identifiability assessment) keeps those
  matrices by definition, and is refused by name where they would pass
  `RECORD_INFORMATION_BYTES_LIMIT` (256 MiB, a fixed number; geometry's peak was about six times
  it), which a 264-coordinate network plan at 200 subjects does (1.4 GiB).

The 12 GiB peak of the first scaling study's 261-weight fit was the fourth-order closure of the
default uncertainty step, before the closure was refused past its limit: the same fit now peaks at
76 MiB.

### Alternating updates (issue #177)

`--block-schedule NETWORK,POPULATION` (`FitConfig::block_schedule`, `bfgs` and `lbfgs` only) makes
the network weights and every other population coordinate take turns: that many steps over the
weights, then that many over the rest, each block with its own quasi-Newton state. It is a schedule,
not another objective. Every trial is scored by the fit's own marginal objective with every
conditional mode solved again, and the fit converges on the gradient over all coordinates, so a
converged alternating fit meets the joint fit's own test. The result's optimizer names it
(`[schedule=alternating(network 5, population 5)]`). A plan without both blocks, any other optimizer
and a structured plan refuse it by name. The default moves every coordinate at once.

Two stages update the weights over each subject's posterior instead of at its mode, from first
derivatives alone: importance-sampling EM with `conditional_maximization: first_order`
([`importance-em.md`](importance-em.md)) and variational EM ([`variational.md`](variational.md)).

### The supported envelope

What #103's evidence covers, and so what is claimed:

| | tested | evidence |
|:---|:---|:---|
| covariate networks (`network_reverse`) | 31 to 977 weights, one or two `tanh` hidden layers, one or three random effects, 50 to 1000 subjects | gradient equal to the forward-jet adjoint and the full closure to `4e-15`; cost slope 0.67 to 0.72 from 63 to 977 weights; 37 MiB at 977 weights and 200 subjects (`validation/neural_fit_scaling`) |
| networks in the dynamics (`network_forward`) | 33 to 981 weights in a `generic_ode` right-hand side, one or two random effects, 50 or 200 subjects | gradient equal to the forward jet on the same stepper to `1.4e-12`, to the full closure within the ODE tolerance (`1.3e-6`); slope 1.03; about 470 MiB per thread at 981 weights (`validation/neural_fit_scaling`, "Networks inside the right-hand side") |
| fits | `lbfgs`, `bfgs` and `rbfgs` at 31 and 33 weights, and `lbfgs` at 261 (which ran out its 3000-iteration budget); `rtr`, on the full closure, at 31 and 33 weights; RTR and RBFGS stop on the gradient test in every covariate fit, L-BFGS's `no_step` stops are at optima; a 33-weight dynamics network converges in 143 (RTR) to 1974 (L-BFGS) iterations | `validation/neural_prediction`, "Which optimizer fits these networks" |
| parameters beside the network | their intervals, conditional on the weights, cover as the mechanistic model's do (31 weights, 200 subjects) | `validation/neural_calibration`, C1 |
| prediction | held-out 90% prediction intervals within 0.02 of the truth's | `validation/neural_calibration`, C3 |
| scenarios | the same network written by hand is the same objective to the bit and reaches the same optimum; from weights tripled and CL at 12 every fit reaches the best optimum, but two of five run out the 3000-iteration budget there; with a variance at 4e-4 every fit stays finite and reports uncertainty (unqualified), all at the budget; a network feeding a nonlinear `generic_ode` fits by `network_reverse` and converges | `validation/neural_scenarios` |
| every network fit | byte-identical at 1, 2 and 8 threads, uncertainty report included, under a weight or a roughness penalty | `crates/mantra-fit/tests/network_parallel_invariance.rs` |

What is not claimed:

- **The learned function's uncertainty.** A subject bootstrap of a penalized network is an interval
  for the penalized fit, not for the true curve: its spread was right and its coverage of the true
  typical clearance 8 to 36 of 40, because the penalty biases the curve
  (`validation/neural_calibration`, C2). No interval for a network's output is offered as calibrated.
  The bias is the weight penalty's: no width or penalty SD removes it without doubling to sextupling
  the spread over data sets (`validation/neural_scenarios`, Stage A). A penalty on the learned
  function's curvature in place of its weights, the `network_roughness` population-prior factor
  (`docs/population-priors.md` section 15), does not remove it either: at no `tau` from 1 to 0.03 and
  no width is a curve both unbiased and within 1.5 times the mechanistic model's spread, and at width
  10 a strong roughness penalty is worse than the weight penalty alone (`validation/neural_roughness`,
  Stage B). No penalty is recommended; the factor stays as a tested option.
- **Extrapolation.** Trained on CRCL 30 to 100 mL/min, a network carries its last slope past the
  training range where the truth flattens; its held-out error there exceeded the mechanistic model's
  on four of five data sets (`validation/neural_scenarios`).
- **The weights' uncertainty.** The default report is conditional on them and never qualified; the
  full information is refused above `FULL_CLOSURE_SUBJECT_BYTES_LIMIT`.
- **One answer per data set.** The objective of an over-parameterized network has several optima
  that are not relabellings of each other; which one a fit reaches depends on its seed and its
  optimizer and sets its held-out error (`validation/neural_prediction`, E2, O2, O3).
- **`joint-simultaneous`** is not a route for networks: its merit's stationary point is not the
  marginal optimum and its covariate fits stop short.
- **Beyond the envelope** (issues #55, #58, #177, generation X): general variational inference,
  networks of `10^4` weights and more, accelerators, amortized inference, and uncertainty of a
  network's output called calibrated.

**No EM/ECM route was built for networks (route C, issue #103).** The plan built one only on a
measured initialization or resource problem in the implicit-adjoint route, and none was measured:
the gradient is linear in the weights at tens of MiB, the quasi-Newton and trust-region fits stop on
their own tests or at optima, and what the fits disagree on is which of several optima they reach, a
property of the objective that an EM path does not remove. The posterior-averaged ECM it would have
been exists already as the declared EM stages over the shared M-step (`iterative-two-stage`, `saem`,
`importance-em`), and the iterative two-stage stage runs on a network model as shown above, so a
pipeline can use it as an initializer.
