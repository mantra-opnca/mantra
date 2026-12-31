# `mantra qsp`: deterministic mechanistic calibration across experiments (issue #329)

```sh
mantra qsp compile  MODEL PROTOCOL [--measurements M] [--request R] --out-dir DIR
mantra qsp simulate MODEL PROTOCOL [--fit QSP_FIT] [--states] [--fluxes] --output TRAJECTORIES
mantra qsp fit      MODEL PROTOCOL MEASUREMENTS REQUEST --output QSP_FIT
mantra qsp profile  MODEL PROTOCOL MEASUREMENTS REQUEST --fit QSP_FIT --output PROFILES
mantra qsp posterior MODEL PROTOCOL MEASUREMENTS POSTERIOR_REQUEST [--draws DRAWS] --output POSTERIOR
mantra qsp pareto   MODEL PROTOCOL MEASUREMENTS PARETO_REQUEST --output ARCHIVE
mantra qsp cohort   MODEL PROTOCOL COHORT_REQUEST --ledger LEDGER --output COHORT_REPORT
mantra qsp vpop     LEDGER VPOP_REQUEST --output VPOP
mantra qsp simulate MODEL PROTOCOL --vpop VPOP --ledger LEDGER [--contrast E:R] [--metrics M] --output SIMULATION
mantra qsp sensitivity MODEL PROTOCOL EXPLORATION --experiment E (--endpoint Y --time T | --metric M --metrics R) --output RESULT
```

A quantitative systems pharmacology (QSP) project calibrates one mechanistic model against
several **experiments**. Each experiment is one experimental system under a named condition,
perturbed by declared interventions and observed on declared endpoints. This is not an NLME fit:
no random effect is integrated and no population of subjects is assumed. The parameter estimate is
conditional on the named protocol and the declared observation law.

This document is the contract for slices 1 and 2 of issue #329 (the audit, the artifacts, the
compile path, the two named objectives, the result, and the refusals) and for the parts of slice 3
built so far: reaction declarations, state assignments and equilibrated initial states, with
SBML import and export, PEtab v2 import and COMBINE/OMEX export in `docs/exchange.md`. Virtual
patients, virtual populations and the global sensitivity of a protocol output (slice 4) have their
own contract, [`qsp-vpop.md`](qsp-vpop.md).

## What is separate

| Artifact | Carries |
|---|---|
| `MODEL` | a `mantra.model-package/v1alpha5` with **no random effect** (`"random_effects": []`): states, parameters, endpoints, residual laws. Conditions are read as covariates. |
| `PROTOCOL` | `mantra.qsp-protocol/v1alpha1`: context of use, condition covariates and their values, experiments (condition, split, interventions, initial-state policy, requested outputs), endpoint units |
| `MEASUREMENTS` | `mantra.qsp-measurements/v1alpha1`: one row per measured record, by experiment, replicate, endpoint and time, in one of the four record states |
| `REQUEST` | `mantra.qsp-calibration-request/v1alpha1`: digests of the three above, the objective and its declarations, held parameters, dependence, failure policy, optimizer, stopping rule (`max_iterations`, and for the cost `predicted_decrease_tolerance`), `rtr`'s optional `trust_region_step` and optional population search |
| runtime flags | `--threads`, `--numerical-mode`, solver tolerances: runtime policy, never part of the model or the request, never changing a `strict` result |

A protocol is independent of the model package, so one model can be tested against several
experimental systems. A protocol declares a context of use and intended outputs. It is not a
universal assertion of model credibility, and no regulatory qualification follows from any QSP
artifact.

## The audit (slice 1)

What MANTRA had when #329 started, and what each finding decides:

- **No per-experiment parameter override.** A subject differs from another only through its own
  records: doses, resets, a `state_start`, time-invariant `covariate_value` records and series.
  Held parameters (`HeldParameterRequest`) and parameter relations (#98) act population-wide.
  **Decision (owner, 2026-12-12):** a condition is a set of values of declared time-invariant
  covariates. The model reads them through ordinary expressions (`covariate` leaves,
  `categorical_select`/`categorical_condition`), so a condition that changes a rate constant is
  written in the model, for example `KON_i = KON * (1 - INHIB * FI)`. There is no override table and
  no grammar change. A virtual patient (slice 4) is a point over the population parameters, applied
  as the plan's fixed coordinates, again with no grammar change (`qsp-vpop.md`).
- **No random effects, one law.** A package with `"random_effects": []` compiles against an empty
  subject block (#389). Its objective is the sum over subjects of each record's negative
  log-likelihood under the declared residual law, with no integral, and it is reported as
  `FixedEffectsLikelihood`. With one subject per experiment and replicate, that is exactly the
  deterministic mechanistic likelihood of the issue. Every marginal optimizer fits it, and its
  uncertainty is the ordinary observed-Hessian or expected-information report.
- **Initial state.** A `generic_ode` `initial_state` entry is a `literal` amount or an `individual`
  parameter expression, which may read parameters and covariates, so a closed-form baseline such
  as `R0 = KSYN / KDEG * V` is declared and differentiated exactly. It is applied at the subject's
  `state_start` (time zero by default) and at each `reset`. It is **not** a steady-state condition;
  equilibration is slice 3.
- **Interventions.** Doses (route on the event, #259), resets of named compartments and a
  `state_start` cover bolus, infusion, repeated dosing, washout by reset, and a challenge at a
  later time. A `reset` with an `assignment` (`{"kind": "reset", "assignment": "wash"}`) sets the
  states the model's declared state assignment names to its values and leaves the others
  (`docs/model-ir.md`, "State assignments"): a medium change, or a period-start assignment of a
  PEtab v2 condition. Compilation refuses an assignment the model does not declare. Two state actions at one time need an explicit `order`, and ambiguous simultaneous
  events are refused by the event compiler (`mantra-data`), unchanged.
- **Failures.** With `capture_subject_failures` off (the default), one failed subject fails a
  population evaluation by name, choosing the first failure in subject order so the message does not
  depend on threads. With it on, the evaluation's status is `PartialSuccess` and its `objective` is
  the sum over the subjects that succeeded. A QSP calibration therefore always fits with it off. It
  reads the per-experiment ledger with it on, at the reported point only, and never reports that
  partial sum as a total.
- **Covariates in sensitivities.** Every simulation path binds a subject's covariates before it
  evaluates parameters. A test of the compile path holds that two conditions give different
  trajectories and gradients.
- **Reaction networks.** `generic_ode` derivatives are expressions. The model map draws state
  dependencies from them and deliberately infers no flows (`generic_ode_flows_not_inferred`,
  `docs/model-map.md`).

## The reaction-declaration decision (slice 1; built in slice 3)

**Decision (owner, 2026-12-12): reactions are package grammar, verified by the compiler.** An
optional `reactions` declaration on a `generic_ode` component names each reaction, its signed
stoichiometry over the component's states (its source and sink roles), its rate expression (mass
action or an ordinary expression over states, parameters and covariates), and amount or
concentration semantics with its compartment volume. When `reactions` is present, the compiler
proves that the authored `derivatives` equal `N v` after its own normalization, or writes the
derivatives from `N v` when they are omitted. It refuses by name:

- a mismatch between `derivatives` and `N v`;
- inconsistent stoichiometric units;
- an ambiguous volume conversion;
- an algebraic loop;
- time-varying volume semantics it does not support.

The package then carries its fluxes, so:

- the model map can draw declared flows instead of inferred arrows (#223);
- traces can report reaction-resolved fluxes;
- conservation audits read the stoichiometry.

Physical fluxes are never inferred from opposite signs in arbitrary derivative expressions, and
`generic_ode` without `reactions` stays available for mechanisms with no meaningful flux
decomposition.

Versioning: the field is optional and omitted from the canonical form when absent, so every
existing package keeps its bytes and semantic hash. It is added inside `v1alpha5`, as model events
(#194) were. A reaction declaration is an authoring and compiler layer, never a second production
solver. Related work keeps its own acceptance criteria:

- #236: the example library;
- #34: portability and composition, whose typed ports compose reaction networks;
- #223: the model map;
- #317: processed metrics as model inputs.

**What was built (slice 3).** The grammar, the proof, the refusals, the conserved moieties, the
model map's flows, the trace's reaction fluxes and the authoring operations are specified in
[`docs/model-ir.md`](model-ir.md), "Reactions". One departure from the design above: the
compiler never writes omitted derivatives. `derivatives` stay mandatory, and `mantra model
derive-derivatives` (and `add-reaction`/`remove-reaction`) writes them from the reactions, so the
package always carries the dynamics it executes and no reader of the source graph meets a
component without them. `fixtures/reactions/ligand_receptor_signal.model.json` is this
directory's demonstrator with its six reactions declared and proved.

## Equilibrated initial states (slice 3)

An experiment may start from the state its system settles to under its condition, with no
intervention:

```json
"initial_state": {"policy": "equilibrated", "method": "integrate", "duration": 500,
                  "residual_tolerance": 1e-8, "absolute_floor": 1e-9}
```

Every number is declared; none is defaulted. `integrate` is the one method: the compile path
moves the experiment's state start back by `duration` (the condition's values are set there, and
the event document gains a signed timeline where the run starts before time zero), so the model's
declared initial state runs for `duration` before the experiment's own state start. Every engine
path then reads the run's end as the experiment's initial state, and the objective's derivatives
at every order are the exact derivatives of that declared run, with no equilibrium-specific code.
The objective is the run's, never "the steady state's": where the run has not settled, its
derivatives are those of a state still moving.

Whether it settled is checked, never assumed. At the experiment's state start, before any
intervention there, the output trace reads each state `x_i` and its net rate `dx_i/dt` from the
dynamics alone, and the **certificate** (`equilibria` in `mantra qsp simulate`'s trajectories and in
the fit result, at the values simulated or reported) states the scaled residual `max_i |dx_i/dt| /
(|x_i| + absolute_floor)`, each state's terms, and whether it is within `residual_tolerance`. A run
that fails is reported in the result and on stderr, never dropped; the fit is kept.

A **root** equilibration (`"method": "newton"` or `"auto"`, with `max_iterations` and no
`duration`) starts the experiment at a root `x*` of the dynamics, `f(x*, p) = 0`, reached from the
declared initial state `x0`, never at `x0` itself:

```json
"initial_state": {"policy": "equilibrated", "method": "newton", "max_iterations": 50,
                  "residual_tolerance": 1e-10, "absolute_floor": 1e-12,
                  "pre_condition": "untreated"}
```

The compile path writes it onto the experiment's state start record (`{"kind": "state_start",
"equilibrate": {...}}`, `mantra.events`), with no run and no negative timeline, and the engine
solves it where every evaluator reads the subject's initial state (`mantra-model`'s
`equilibrium.rs`):

- **The system.** Each conserved total holds where it started. A state whose derivative is the
  constant zero keeps its value, and each conserved moiety of the declared reactions (exact
  rational elimination, `reactions.rs`) keeps `c' x = c' x0`. Each total replaces the row of `f`
  its elimination pivots on, so the system `R(x) = 0` is square. A total the model does not declare
  leaves `R_x` singular, and the start is refused by name rather than pick a root.
- **The value.** Damped Newton from `x0`, each step halved until the scaled residual norm falls;
  past the residual test, up to two more full steps that lower it, so the root is at rounding.
  `auto` adds, where Newton fails, pseudo-transient continuation: backward-Euler steps of the
  dynamics from `x0` (each keeping every conserved total, since `c' f_x = 0`), the step growing as
  the residual falls, polished by Newton. Both attempts are reported.
- **The derivatives** are the implicit ones, `dx*/dp = -R_x^-1 R_p` and their higher orders,
  whatever found the value: five chord steps `x <- x - J^-1 R(x, p)` on the caller's carrier from
  the root, `J` the value of `R_x` there, each gaining at least one exact order. Every evaluator
  that reads a baseline reads them, at every derivative order.
- **A pre-condition** (PEtab's pre-equilibration) names a declared condition whose covariate values
  the root is found under, `x0` included; the experiment's own condition applies from its state
  start on. A pre-condition with a categorical level is refused; a pre-condition covariate the
  model does not read at subject level is refused by name.
- **An assignment** names a state assignment the model declares (`docs/model-ir.md`, "State
  assignments"), applied to the declared initial state before the root is found and under the same
  conditions (PEtab's pre-equilibration setting a species): `x0` is then the declared state with
  the assignment's states replaced, so the conserved totals are the ones it leaves, and their
  derivatives come through the assignment's values. An undeclared assignment is refused before
  anything runs; `integrate` takes none (a run that starts from an assigned state is a reset at its
  start).
- **A reset** after the start restores the model's declared state, never the equilibrium: the
  equilibrium belongs to the state start.

The certificate repeats the engine's solve on values and reports, beside the residual and each
state's rate at the root, every attempt, the conserved totals held, and the eigenvalues of `f_x`
on the directions the totals leave free (`Q' f_x Q`, `Q` an orthonormal basis of their null space).
The root is `stable` where every one has a negative real part, `marginal` where the largest real part
is within `1e-8` of the spectrum's largest modulus, `unstable` past it, and `nonphysical` with a
state below `-absolute_floor`, which the engine also refuses as a start. An unstable, marginal or
nonphysical root is said on stderr. Whether the root is the only one is not checked
(`multiplicity: not_checked`).

Refused by name: a non-positive or non-finite `duration`, `residual_tolerance` or `absolute_floor`;
a `duration` on a root method, `max_iterations`, `pre_condition` or `assignment` on `integrate` (a subject's
condition is one set of covariate values, so a pre-condition is solved by a root method), and a
`pre_condition` the protocol does not declare; an equilibrated experiment on a model whose dynamics
read the event time (a non-autonomous system has no equilibrium), unless they only switch at an
instant (a step input) and a root method is declared: the root is then of the dynamics after every
switch, where a run from the start settles, and the experiment itself begins at its own time with
the switches still to come (#479); a measurement inside an
`integrate` run. A root equilibration is also refused by name by every path that does not evaluate
one: closed-form kernels, a transit-dosed `generic_ode`, a hidden quadrature, occasion and
lumped-occasion plans, model-triggered events and the factored joint pass. The checkpointed adjoint
gradient carries a root start (slice 5): it seeds the root's forward-mode derivatives into its
first chunk.
`crates/mantra-qsp/tests/equilibrium.rs` holds an integrated run to the closed-form equilibrium of
the binding fixture (`fixtures/reactions/binding.model.json`, `L + R <-> C`), its conserved totals,
a dose acting on the settled state, a run too short to settle reported failing, both root methods
to the same closed form with a stable one-eigenvalue free spectrum, a pre-condition doubling the
ligand total, and each refusal; `crates/mantra-engine/tests/start_equilibrium.rs` holds the root's
derivatives to the closed form's at first order and to its differences at second and third, on
both backends, an assignment before the root moving the ligand total (value and derivative to the
closed form, the certificate's solve from the same start), the singular system without the reaction declaration, and a reset restoring the
declared state.

## The compile path

`mantra qsp compile` turns model, protocol, measurements and request into exactly what the existing
machinery consumes:

1. **Subjects.** One subject per experiment and replicate, with id `<experiment>#<replicate>`. A
   replicate label comes from the measurement rows; an experiment with no measurements is one
   subject with replicate `1`.
2. **Records.** For each subject:
   - its condition's covariate values, as `covariate_value` records;
   - its interventions, as `dose`, `reset` and `state_start` records with their declared `order`;
   - its measurements, as `observation`, `censored_observation`, `missing_observation` and
     `excluded_observation` records with their endpoints.

   They are written in that order and numbered by `source_row` in it. A condition's values are
   set at the experiment's state start. A measurement at an intervention's time, like two state
   actions at one time, needs an explicit `order` on each: the event loader refuses an unordered
   pair by name ("ambiguous action/observation ordering"), and the compile path never invents one.

   The result is a `mantra.events/v1alpha5` document. It is loaded through the ordinary event
   loader, so every event refusal (simultaneous actions, endpoints, record states, units, timeline)
   applies unchanged.
3. **Plan.** The model compiled with no random effect, the request's held parameters applied
   (`HeldParameterRequest`), and a `FitConfig` from the request.
4. **Populations.** The calibration and validation populations are kept apart. Only the calibration
   split's records enter an objective; the validation split is simulated and reported as held-out
   protocol prediction.
5. **Inventory.** Model hash, protocol, measurement and request digests, every condition with its
   covariate values and units, the subject-to-experiment map, record counts by state, and the
   compiled events' fingerprint.
6. **What the objective does not read** (`not_read`, absent when nothing is unread). This is named,
   not refused:
   - under `DeterministicMechanisticLikelihood`, the count of rows carrying their own `weight`, and
     the declared record values no likelihood of the model reads;
   - under `WeightedResidualCost`, every declared record value.

   The fit result carries the compilation report, so its reader sees the same entry.

The compile is byte-deterministic, and decompiling the events recovers every protocol action and
measurement (no loss).

Refused by name, before any evaluation:

- a model with any random effect;
- an experiment naming an unknown condition;
- a measurement naming an unknown experiment or endpoint;
- a covariate the model reads that the protocol does not set;
- a condition value the model never reads;
- a condition value outside its declared domain;
- an endpoint unit or covariate unit that disagrees with the model's by dimension or scale (UCUM);
- an `equilibrated` experiment on a model whose dynamics read the event time (but for a switch at
  an instant under a root method), or with a
  measurement inside its run (see "Equilibrated initial states");
- a failure policy other than `refuse_trial`;
- a dependence other than `independent_records`;
- a censored record under `WeightedResidualCost`.

## Trajectories

`mantra qsp simulate` writes `mantra.qsp-trajectories/v1alpha1`: each experiment's requested
endpoints at its declared output times, plus `--grid N` evenly spaced times from the experiment's
state start to its last declared output time. The times are compiled through the same path as
measurements, as `missing_observation` records of one replicate per experiment (`output`), and
simulated by the engine's residual-free prediction. Nothing is drawn and no record is scored.

An output at an intervention's time reads the state **before** the intervention. It takes an
`order` below the intervention's, so the intervention must declare one; otherwise the output is
refused by name. An experiment that cannot be simulated keeps its place in the report with its
`failure` and no values. Both splits are simulated, each labelled with its split. With `--fit`
the values are the fitted ones (see "Residual and trajectory views"). Without it they are the
package's own values.

**States and fluxes.** `--states` adds every dynamic state's amount, and `--fluxes` every declared
reaction's flux (amount per time, its basis applied: the `v_j` of the proved `N v`), at each
experiment's output times, each distinct time once (`states` and `fluxes`, one series per state
or reaction). They are read through the output trace's `state` and `reaction` sources at the
output records' own places in the event order, so a value at an intervention's time is read before
it, as the endpoints' are. A model with no `reactions` declaration refuses `--fluxes` by name:
a flux is never inferred from the derivatives. Where a value cannot be read, the experiment
names it (`trace_failure`) and carries no series. A state's series carries its declared
`state_units` entry; a flux's, its states' one declared unit per the event document's time unit.
A state with no declared unit, and a reaction whose states declare none or several, carry none:
no unit is assumed. `crates/mantra-qsp/tests/traces.rs` holds each flux to its reaction's rate law
at the traced states, and the binding fixture's conserved totals flat, moved by a dose by exactly
its amount. `validation/qsp_dynamics/` (`just on-demand qsp-dynamics`) holds predictions, states,
fluxes, first-order sensitivities, roots and their implicit derivatives to an independent scipy
reference over the acceptance list: conservation, an open network's fluxes, a positive and a
conserved equilibrium, a wash and repeated doses.

**Solver tolerances.** Every QSP command solves under the runtime policy's `generic_ode` tolerances
(`--generic-ode-rtol`, default `1e-8`; `--generic-ode-atol`, default `1e-10`), as every other
command does. The absolute tolerance is in the species' own units. A QSP model's species often span
many orders of magnitude, and an observable may be a small species scaled up, so its error can be
far above the relative tolerance. In the Fujita benchmark (`validation/qsp_calibration`), `pS6` is
about `1e-5` and is observed times about `8e4`. The default `atol` then leaves a relative error of
`1e-5` in that observable, and `--generic-ode-atol 1e-14` brings it under `1e-7`. Declare the
tolerances a model's smallest observed species needs. Nothing scales them for you.

## Residual and trajectory views

`mantra qsp simulate --fit FIT --measurements M --request R` (`view.rs`) writes the same
`mantra.qsp-trajectories/v1alpha1` at the fit's estimates. It adds a `fitted` section: the
objective's name, the digests the fit was compiled from, and every measured record in the
measurements' row order. The fit's digests must match the inputs given, or the view is refused by
name.

Each record keeps its state (observed, censored, missing or excluded) and carries its
prediction. An observed record also carries its residual, on a scale the section names:
- `y - h` under `DeterministicMechanisticLikelihood`;
- `T(y) - T(h)` under `WeightedResidualCost`, with `sqrt(w)` times it as the weighted residual.

A record of a validation experiment has the role `held_out_protocol_prediction`: the fit never
read it.

`--band-level L` adds each record's interval under the declared measurement law:
- under `DeterministicMechanisticLikelihood`, from `--band-draws` keyed draws (`--seed`) of the
  endpoint's own residual law at the prediction, as Type 7 quantiles. Any family the engine draws
  is covered, and each record has its own stream, so threads change nothing.
- under `WeightedResidualCost` with `known_inverse_variance` weights, in closed form,
  `T^-1(T(h) -/+ z / sqrt(w))`. Under `relative` or `uninterpreted` weights the cost states no
  measurement law, and a band is refused by name.

The tests (`tests/view.rs`) tie the residuals back to the fit: the likelihood's residuals with the
fitted SDs give the fit's total, and the weighted residuals give the cost, each to the solver's
tolerance.

`mantra plot qsp-fit VIEW` draws it, one panel per experiment and endpoint:
- the fitted trajectory (with `--grid` for a dense line);
- the calibration records, and the held-out records in a layer of their own;
- the bands as whiskers;
- every missing, excluded or censored record at its prediction, in its own layer, so nothing is
  dropped.

## The two objectives

The request names one. Each is reported with its formula, its reduction unit (experiment ×
replicate, then record) and the exact set of contributing records.

### `DeterministicMechanisticLikelihood`

The likelihood of the calibration records under each endpoint's declared residual law, with the
model deterministic given its parameters. For the built-in normal laws and independent records it is

$$
L(p)=\sum_{e\in E}\sum_{i\in O_e}\left[\tfrac12\log\{2\pi\sigma_{ei}^2(p)\}+\frac{(y_{ei}-h_{ei}(p))^2}{2\sigma_{ei}^2(p)}\right],
$$

and in general each record's own term: a censored record's tail probability, and any likelihood
of the library.

Each term:
- includes its normalization;
- includes its parameter-dependent variance;
- is estimated with the residual parameters unless they are held.

**One law, one code path.** On the compiled pair this is the value the engine computes and reports
as `FixedEffectsLikelihood`: the same evaluation, the same fitter, the same uncertainty pipeline. The
QSP result names it `DeterministicMechanisticLikelihood`, because its unit is the experiment and its
records come from a protocol. The fit it wraps keeps the `FixedEffectsLikelihood` label, which is
true of the compiled pair. A test holds the two values bitwise equal.

#### Known measurement SDs

A measurement set may give each record its own known SD, `sigma_ei` in the formula above with no
parameter in it. The measurements declare it as a record value and every row carries it:

```json
"record_values": [{"id": "sd_complex", "value": {"type": "numeric", "unit": "nmol/L", "lower": 0.0},
                   "missingness": {"policy": "explicit_states", "states": ["NOT_REPORTED"]},
                   "endpoints": ["COMPLEX"]}],
"rows": [{"experiment": "low", "endpoint": "COMPLEX", "time": 0.25,
          "record_values": {"sd_complex": 0.025},
          "record": {"kind": "observation", "value": 0.313}}]
```

The compile writes both into the event document unchanged (`record_values`,
[`data-binding.md`](data-binding.md)), where the ordinary loader checks every row against the
declarations: every row of an endpoint a value applies to carries it or a declared missing state,
whatever its record state. The package's likelihood reads it by name with `record_value`
([`model-ir.md`](model-ir.md), "Declared record values"), typically a `custom` normal density
declaring `support: continuous`. The SD is then data, never a model parameter. A scored record whose
SD was declared missing fails the evaluation by name rather than reading zero, and its band is drawn
from the law at its own SD. A test holds the objective to the Gaussian law written record by record
from the rows (`crates/mantra-qsp/tests/record_values.rs`).

This is the likelihood's route to per-record precision. A measurement row's `weight` belongs to
`WeightedResidualCost` alone, and the likelihood never reads it.

#### The gradient by the checkpointed adjoint (slice 5)

Under `qsp fit --ode-gradient checkpointed_adjoint` and a request that names `bfgs` or `lbfgs`
(or a search polished by one), each experiment's gradient is taken by one backward solve over the checkpoints of its
forward solve. The forward default instead carries a derivative of every state per estimated
parameter. The objective, the fitter and the result are the same; the derivative agrees to the
solver's tolerance, and the result's fit records `"ode_gradient": "checkpointed_adjoint"` in its
`execution`. It requires `bdf`, and it is refused by name under `rtr` (the request's default,
which reads curvature) and under `WeightedResidualCost`
([`execution-contract.md`](execution-contract.md), "The checkpointed adjoint gradient").
A command that takes no gradient (`qsp simulate`, a profile scored by value, a search's
candidates) is unchanged under either value. `crates/mantra-qsp/tests/fit.rs` fits the
demonstrator under both realizations to the same optimum.

The likelihood's parameter uncertainty is a second derivative in every pair of estimated
parameters, and on a network with many of them it costs far more than the fit. `qsp fit
--no-uncertainty` leaves it out, as `mantra fit` does: the fit's `uncertainty` is null and nothing
else moves. `WeightedResidualCost` refuses the option, its covariance being read from the metric its
steps form.

A large network's implicit solves, the adjoint's included, may factor their Jacobian by sparse
LU (`--generic-ode-linear-solver sparse`, or `auto`, which chooses it from the network's structure
at 40 states or more). The default stays dense, which keeps every bit
([`execution-contract.md`](execution-contract.md), "The sparse linear solver").

### `WeightedResidualCost`

$$
C(p)=\tfrac12\sum_{e\in E}\sum_{i\in O_e} w_{ei}\,\{T(y_{ei})-T(h_{ei}(p))\}^2,
$$

where:
- $T$ is `identity` or `log`;
- the weights $w_{ei}$ are declared per experiment × endpoint in the request, or per record in the
  measurements.

It is **never** called a log likelihood: it has no normalization and no variance parameter. The
package's residual parameters are not read and are reported as such.

What the request declares the weights to mean (`variance_meaning`) decides what is reported beyond
the estimate:

| `variance_meaning` | covariance | profile intervals |
|---|---|---|
| `known_inverse_variance` | $(J^\top W J)^{-1}$ | chi-square (Wilks) |
| `relative` | $s^2 (J^\top W J)^{-1}$, $s^2 = 2C/(n-p)$ | profiles shown, no interval |
| `uninterpreted` | none (`uncertainty_not_applicable`) | profiles shown, no interval |

$J$ is the Jacobian of the transformed predictions in the chart coordinates. Every matrix is
factored with no ridge first and reported with its spectrum, and only a full-rank one is qualified
(#106).

Censored records have no residual. A WRC request over censored data is refused by name, and the
refusal names `DeterministicMechanisticLikelihood`, which scores them. Missing records are carried
and never scored. Excluded records stay excluded with their reasons. A log transform of an
observation at or below zero is refused by name, and a trial point whose prediction is at or
below zero has no cost and is refused.

**How it is computed** (`mantra-qsp`'s `wrc.rs`). Each replicate is simulated with its forward
sensitivities in the plan's chart coordinates (`simulate_subject_with_sensitivities`, after its
covariates are bound), on the subject axis. That one pass gives the residuals, the gradient
$-J^\top W r$ and the Gauss-Newton matrix $J^\top W J$, summed in subject order through the
execution layer's reducer. By default the fit is a trust region in the chart coordinates
(`rtr_core`, optimizer `rtr`) whose Hessian model is $J^\top W J$. Its norm is $J^\top W J$ under the fitters' own ridge in chart units
(`mantra_fit::chart_units::regularize_fixed_effect_metric`: `metric_ridge * max(|a_ii|, 1)` on a
log coordinate, `FitConfig`'s default `1e-6`), so a step of radius one is at most `1e3` chart
units. Along a direction the data do not see, $J^\top W J$ vanishes and a step of one unit of it
alone is unbounded: from a Fujita multistart's best start, every trial lay up to `1e14` log
units out and none was accepted in 60 iterations. A trial is decided on a value-only solve
(`rtr_core`'s `trial_value`), its decrease measured against the current point's value from the
same solve, never against the sensitivity solve's; only an accepted trial is solved again with
sensitivities, for the gradient and $J^\top W J$ the next step reads, and one whose sensitivity
solve fails is refused by name in the trace. The sensitivity-augmented solve takes its own adaptive steps, so its
predictions agree with the plain solve's to the solver's tolerance, not bit for bit: a test holds
the identity with the Gaussian likelihood at tight tolerances. The covariance is read from
$J^\top W J$ at the estimate with no ridge: a matrix short of full numerical rank gives no
covariance (`unavailable`, naming its outcome), never a ridged one. Natural standard deviations are
the chart's by the delta method.

**The line-search optimizers.** The request's `optimizer` (or a search's polish) may instead name a
catalog line-search optimizer: `fisher`, `natural-gradient`, `rbfgs`, `bfgs`, `lbfgs` or
`euclidean`. Each runs on the cost through the same line-search core the structured fitters step with
(`mantra-fit`'s `objective_line_search.rs` over `structured_line_search.rs`): the same directions,
Armijo search, quasi-Newton states and stops, written once. `fisher` steps along
$-(J^\top W J)^{-1} g$ under the same chart-unit ridge, a Gauss-Newton direction with a line search
in place of a trust region; with every coordinate estimated, `natural-gradient` takes the same
direction. `bfgs`, `lbfgs` and `euclidean` read no metric and step in the chart's raw coordinates.
Trials are decided on the same value-only solve, and only an accepted point is solved with
sensitivities. The result names the optimizer, its stop (`gradient_tolerance`, `objective_plateau`,
`no_step`, `noise_floor`, `stopped_at_accepted_point`, `max_iterations`) and its own trace
(`wrc.line_search_iterations`, each iteration's cost, gradient norm, accepted step length and any
rejection). `rtr` is unchanged and stays the default; any other optimizer is refused by name. On the
demonstrator, `fisher`, `natural-gradient` and `rbfgs` reach the trust region's optimum in 8
iterations and `bfgs` in 40 (`tests/wrc.rs`).

**The conventional trust region** (#413, [`conventional-trust-region.md`](conventional-trust-region.md)).
The request's `trust_region_step` may turn `rtr` from its Riemannian step to Coleman and Li's
interior trust region over a declared box of the estimated chart coordinates, with fides's
acceptance and radius rules. It applies to both objectives: to the cost's own trust region, its
local fit and a search's polishes, and to the likelihood's fit, which is `mantra fit`'s
(`FitConfig::trust_region_step`). The header's optimizer names it
(`rtr[trust_region=conventional]`). It is refused by name under any other optimizer, a
line-search polish included, and for a start outside the box. A coordinate the box holds within
`1e-3` of its unit from a side is named `estimate_at_declared_bound`: under the cost in
`wrc.declared_bounds`, with the covariance `unavailable`; under the likelihood as a boundary
diagnostic of the fit, whose uncertainty is then not qualified. The default is `rtr`'s own step,
unchanged, and serializes to nothing.
On the Fujita benchmark the step reaches the published optimum from a start every other optimizer
stalled at only with the gradient computed on the state's own steps:
`--generic-ode-sensitivity-error-control excluded` (issue #414, a runtime policy, not part of the
request). With the default, a gradient solve runs out of the step budget at points whose cost
solves, and the radius collapses at 436.

**When it stops.** The trust region is converged on its own test, a metric gradient norm
$\lambda=\sqrt{g^\top G^{-1}g}$ below `1e-8` ($G$ its metric), unless the request declares
`predicted_decrease_tolerance` $t$ in units of the cost. Then it is converged where
$\lambda^2/2 < t$: the decrease a full step predicts under the quadratic model in its metric is
below $t$. It stops otherwise on its iteration budget (`max_iterations`) or where its radius
collapses, and is then reported not converged with its reason and its last $\lambda$. The default
test is far below what a noisy solve can resolve. In the Fujita benchmark, solved at rtol `1e-8` and
atol `1e-12`, the cost's own evaluation noise was about `3e-6`; the default test asks for a predicted
decrease near `5e-17`, so every fit ended on its budget or a collapsed radius, with a remaining
predicted decrease near `3e-3`. Declare $t$ above that noise and small against what the
estimates are read for: under `known_inverse_variance` weights the cost is a negative log
likelihood less a constant, and a 95% profile interval spans `1.92` of it. A line-search optimizer
reads the same declared test under the same metric $G$, whatever norm it steps in, and otherwise its
own gradient test (`1e-8`, on the Euclidean chart gradient; under $G$ for `rbfgs`). A likelihood
request refuses the field by name; its fitter has its own tests. Each polish of a search records its
reason, its last $\lambda$ and its iteration count.

## The result

`mantra.qsp-fit-result/v1alpha1` carries:

- **Header:** the objective name, its formula and reduction unit, the name the engine evaluates the
  compiled pair under (`evaluated_as`), the optimizer and the protocol.
- **Compilation:** the compile report: digests, conditions, subjects and every record's origin.
- **Outcome:** `fitted`, or `start_not_evaluable` where a calibration experiment fails at the start
  and no fit runs.
- **Estimates:** every population parameter in natural units at the point reported, the held ones
  named, and under WRC the residual parameters marked `not_read`; the chart and its uncertainty are
  the wrapped fit's or the cost's.
- **Ledger:** one row per experiment × endpoint, with its replicate count, record counts by state
  and status `evaluated`, `failed` (with its reason) or `validation_not_in_objective`, read at one
  point (`start` or `reported`). An evaluated row is the endpoint's records' terms summed over the
  experiment's replicates: the evaluation's own terms (#225), or the cost's own under WRC,
  regrouped, never scored again. The
  rows reconcile with the total within the declared rounding bound of the two summation orders.
- **Total:** `total`, on the scale the header names (`negative_log_likelihood` or
  `weighted_residual_cost`), absent when any calibration experiment failed at the point read, each
  failure named by experiment and replicate subject. A partial sum is never reported as the
  objective.
- **Wrapped fit:** the `FixedEffectsLikelihood` fit of the compiled pair for the likelihood
  objective, with its convergence, its decomposition path and its uncertainty report (#106, #323);
  or, under WRC, `wrc`: the transform and meaning, the records scored, the coordinates estimated,
  the residual parameters not read, the optimizer's trace and convergence, the spectrum of
  $J^\top W J$ and the uncertainty (`covariance` with its scale, `not_applicable` or
  `unavailable`).

The fit runs with subject failures uncaptured, so a trial at which an experiment fails is refused
(`refuse_trial`); a runtime policy that captures them (`--capture-failures`) is refused by name,
because it would fit the sum over the experiments that succeeded. The ledger alone is read with
them captured, so it names every failed experiment rather than the first. Where one fails,
`mantra qsp fit` writes the result and exits with a failure.

No result reader treats a QSP result as a marginal population fit. `mantra uncertainty`,
`simulate --fit`, the fit pipeline, project transfers, population priors and every reader of a
marginal fit refuse it by its objective name.

## Searching, profiles and local rank

- **Global starts.**
  - The likelihood objective takes the existing population searches (`gage`, `cma-es`,
    `multistart`; `docs/global-start.md`) unchanged on the compiled pair.
  - WRC ranks the same search's candidates by its own cost, evaluated cold at the candidate from
    a value-only solve (`subject_values`): a score reads no derivative. It agrees with the
    derivative-carrying solve's value to the solver's tolerance. Scoring first carried every
    coordinate's forward sensitivities; on the 19-parameter Fujita benchmark that made a 50-start
    search take most of an hour. A
    candidate where any replicate fails is a failed candidate, never given a value; it stays in
    its generation's denominator with its reason (`subject_failure`, `evaluation_error`,
    `nonfinite_value`).
  - The search runs over the cost's own chart: the estimated chart coordinates only, so a box on
    a residual parameter the cost does not read is refused as an unknown coordinate.
  - Its polish is WRC's own trust region (`rtr`) or one of the line-search optimizers above; a
    polish naming another optimizer is refused. Multistart polishes only scored starts, best-scored first, and the result's `wrc.search`
    keeps the search's report and every polish fit: its start, cost, point and convergence, or
    its failure. The fit reported is the lowest cost among the polishes that returned, converged
    or not, with its own convergence; a polish that met its stop test is never preferred to a lower
    one that did not. If every polish fails, the search's best candidate is reported, unconverged. The polishes are
    independent fits and run side by side on the policy's threads (`Axis::Candidate`), each
    fit's experiments on its worker's share; the result is the same bytes at any thread count.
  - The request's `optimizer` names the search (`multistart`, `gage`, `cma-es`, or the
    experimental `ess`); a request whose optimizer and search disagree is refused.
  - `ess` (issue #418, experimental, `docs/global-start.md`) runs its local fits inside the search
    as the cost's own fits: `minimize` from the search's point under the local spec's optimizer (one
    the cost is fitted by, else refused by name) and iteration budget, the request's
    `predicted_decrease_tolerance` and trust-region step, each end scored cold as a candidate and
    recorded in the search report's `local_searches`. `crates/mantra-qsp/tests/search.rs` holds its
    result to the local fit's optimum and its bytes across threads.
- **Profiles** (#65, `mantra qsp profile`) run the explorer's own grid engine on the declared
  objective. The request is an ordinary `mantra.surface-exploration-request/v1alpha2` whose one
  evaluand is `supplied_objective`, an evaluand kind the explorer scores only through a caller's
  surface; `mantra explore` refuses it. QSP fills in its `supplied` field with the objective's
  name and scale, and refuses a request that states another.
  - The surface is scored under the objective's own name. The likelihood objective is the
    population negative log likelihood of the compiled pair, as a fit evaluates it. WRC is its
    cost.
  - The surface's coordinates are the ones the objective's fit estimates. Under the likelihood
    objective, these are the chart coordinates of the estimated parameters followed by the residual
    parameters (`residual_log_coordinates`). A profile therefore re-optimizes the residual SDs at
    every point, and an axis may be one of them. Held at the anchor instead, every rise would be
    overstated and every Wilks interval narrowed. The first version did this, and the scipy oracle of
    `validation/qsp_calibration/` caught it: the demonstrator's profile of `KON` (log scale) stood 0.82 above
    the oracle's at 0.4 chart units from the fit. WRC never reads the residual parameters, so its
    surface is over the estimated chart coordinates only.
  - A point where any calibration experiment fails is a failed point, with its reason. It is
    never a sum over the experiments that succeeded.
  - A Wilks set (`profile_confidence_set`) is read only on a likelihood scale: under the
    likelihood objective, or WRC under `known_inverse_variance`. Elsewhere it is refused by name.
    An open or unbounded profile is reported as such: no crossing, and the range ended first.
  - The summaries and designs that need a gradient or metric (`gradient_activity`,
    `grid_differential`, `fisher_radial_audit`, the `fisher_radial` design) are refused, because
    the supplied objective has neither here.
  - The anchor is the package's values (`anchor: model`), or a QSP fit's estimates (`anchor:
    fit_report`, `--fit`). A fit is accepted only from the same inputs (all five digests) and
    the same objective, with a defined total.
  - The result is `mantra.qsp-profile-result/v1alpha1`: the objective's name and scale, the
    anchor, the input digests, the explorer's report and the local rank. The points are written
    to `--points` as the explorer's point table.
- **Local rank** (#61) is the rank of a named operator at the profile's anchor, classified by
  the identifiability report's own thresholds and with no ridge.
  - For the likelihood objective the operator is the observed Hessian of the compiled pair's
    negative log likelihood.
  - For WRC it is $J^\top W J$, positive semidefinite by construction.
  - Its null directions are reported as loadings on the chart coordinates. It is never a
    structural-identifiability proof or a global-uniqueness claim. In the test where the data
    see only the product of `KACT` and a second scale, the null direction is
    $\log K_{ACT} - \log \mathrm{SCALE}$ and the profile of the scale is flat to both ends of
    its range.

## The posterior of a calibration (issue #450)

`mantra qsp posterior` samples `DeterministicMechanisticPosterior`, the calibrated parameters'
posterior under `DeterministicMechanisticLikelihood` and a declared prior:

$$
p(\theta\mid y)\propto \pi(\theta)\,e^{-L(\theta)} .
$$

`mantra.qsp-posterior-request/v1alpha1` carries the digests, held parameters, dependence and failure
policy of a calibration request, and:
- `prior`: a population-prior document ([`population-priors.md`](population-priors.md)) with a factor
  for every coordinate sampled, the residual parameters included unless they are held. A held
  parameter takes none.
- `sampling`: the sampling rules of [`posterior-sampling.md`](posterior-sampling.md), whose defaults
  apply. Only `nuts` samples this posterior.

The sampler, its chart Jacobians, diagnostics, qualification rule and draws artifact are the ones
`mantra fit --optimizer nuts` uses, at a latent dimension of zero. The name differs because the law
does: its unit is the experiment, no population of subjects is behind it, and it is never called a
population posterior. Like every sample it is qualified or not, and never `converged`.

**An experiment that fails.** A point where any calibration experiment has no value has no density. The
transition that met it is ended and counted (`failed_transitions`), and one after warm-up unqualifies
the sample. A density over the experiments that did not fail is never formed. Where a model has
no value over part of its prior's range, narrow the prior or repair the model; a sample whose chains
keep meeting that region says so rather than looking complete.

**The gradient** is the forward sensitivities', or under `--ode-gradient checkpointed_adjoint` one
backward solve per experiment replicate, for a model on the integrator
([`execution-contract.md`](execution-contract.md)). The contracted adjoint, which differentiates the
Laplace objective, is refused.

`mantra.qsp-posterior-result/v1alpha1` carries the law's header, the compilation report, the sample,
and each equilibrated experiment's certificate at the coordinates' posterior medians: one point, not
every draw. `--draws` writes the draws as NDJSON under the digest the result records, and `mantra plot
posterior-trace` reads the result. `simulate --posterior-sample` refuses it by name.

**Not covered:** posterior bands on the protocol's trajectories, and a posterior under
`WeightedResidualCost`, which is no likelihood.

## Several costs held apart (issue #450)

One summed cost hides a conflict: the experiments may want different parameters. `mantra qsp pareto`
keeps the costs apart and reports how far one must worsen for another to improve under this model.

`mantra.qsp-pareto-request/v1alpha1` declares:
- `cost`: the transform and weights of `WeightedResidualCost`, the same in every objective;
- `objectives`: two or more, each the cost of the records of the `experiments` and `endpoints` it
  names. They partition the scored calibration records. A record in no objective, or in two, is
  refused by its experiment and endpoint, so the objectives always sum to the ordinary cost;
- `box`: a finite range for every estimated chart coordinate, in the population searches' form;
- `search`: the objective minimized in every subproblem, the caps per other objective, the budgets, and
  optional keyed scrambled Sobol' starts beside the package's values;
- `archive`: the dominance tolerance, in units of each objective's range over the single-objective
  optima, and the distance under which two solutions are one.

The traversal is the one a dosing decision's `pareto_optimize` uses
([`decision-analysis.md`](decision-analysis.md), `mantra-fit`'s `pareto.rs`): each objective minimized
alone, then the primary one under a schedule of caps on the others. One solve per replicate gives
every objective's residuals and Jacobian. Only a solution that meets the first-order test at its own
point enters the archive, and each member carries that certificate.

`mantra.qsp-pareto-result/v1alpha1` reports the members with their natural values, the coordinates the
box holds, the solutions they dominate, every subproblem with its starts, and the counts by how each
solve ended. `summed_cost` is the optimum of the objectives' sum, fitted as `qsp fit` fits it and held
to the same rule: `not_dominated`, `dominated`, or `outside_box`.

**What it is not.** The archive approximates the front and certifies nothing about it. It is not a
posterior and not a confidence region, and no member has a probability. Where a single-objective
optimum is not found there is no scale for the dominance rule, so no archive is formed and
`traversal.incomplete` says why.

**The likelihood is not offered as an objective.** With an estimated residual SD, each objective's
SD would absorb its own misfit and the trade-off with it. With known SDs the likelihood is this cost
under `known_inverse_variance` weights plus a constant, so the front is the same.

**Evidence** for both: `crates/mantra-qsp/tests/{posterior,pareto}.rs` hold the sample to a grid
quadrature under both gradients and the archive to a closed-form front, at 1, 2 and 8 threads.
`validation/qsp_posterior/` holds simulation-based calibration, with a control that must fail, and an
independent front.

## Determinism

Experiments are evaluated on the subject axis and summed through the execution layer's one
reducer, in canonical subject order. A `strict` result is bitwise identical at every thread count.
Population searches key every draw per operator, as their own contract states.
