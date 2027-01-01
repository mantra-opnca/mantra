# Model composition (issue #34)

Evidence that portable model packages can be combined, in sequence or simultaneously, without
rewriting either one. Each section below is one claim, with the report it is rendered from, the
figure drawn from that report and the program that wrote it. Tables between
`<!-- generated:... -->` markers are rendered by `validation/scripts/model_composition_evidence.py`,
and `just validation` fails if they no longer match the reports. The claims the prose makes are
asserted by `validation/scripts/verify_model_composition.py`.

The design is in [`docs/model-composition.md`](../../docs/model-composition.md). This page is
written stage by stage, and a section exists only once its evidence does.

| Section | Claim | Report | Tier |
| --- | --- | --- | --- |
| 1 | A block-diagonal Omega keeps two disconnected subsystems' random effects independent: one fit is the two separate fits | `reports/omega_structure.json` | on demand (`just model-composition-omega-structure-full`); smoke every commit |
| 2 | Every analytical kernel the fixtures declare, written as the `generic_ode` it solves, reproduces its closed form through the joint Hessian, or is refused by name | `reports/lowering_oracle.json` | every commit (`just validation`) |
| 3 | A composition flattened by `mantra compose` is exactly the monolith written by hand, through a fit, for disconnected, linked, feedback, chained and processed compositions; every invalid composition is refused by name | `reports/flatten_oracle.json`, `reports/error_matrix.json` | on demand (`just model-composition-flatten-full`); smoke and error matrix every commit |
| 4 | One adaptive solve sets its step for the whole coupled state; the PD state adds few steps to the PK's, and the error norm's per-component tolerance holds states of very different size | `reports/step_traces.json` | every commit (`just validation`) |
| 5 | The sequential methods (PPP&D, PPP, IPP, IPPSE, trajectory replay) against the simultaneous fit, as estimators over replicated data | `reports/sequential_recovery.json` | on demand (`just model-composition-sequential-full`); smoke every commit |
| 6 | A processed endpoint (issue #317), any supported summary metric of a child's output over a declared finite window, drives a downstream child with the value and derivatives an independent scipy computation gives, is bounded where the old cumulative integral is not, agrees with a `mantra metrics` report, and is thread-count invariant | `reports/processed_oracle.json`, `reports/processed_reference.json` | every commit (`just validation`) |

## 1. Block-diagonal Omega: one fit of two independent subsystems is two fits

A composite model's random effects come from its children. Before issue #34 a subject-level block
was always estimated in full, so composing a PK model (`ETA_KA`, `ETA_KE`) with a biomarker model
(`ETA_KIN`, `ETA_KOUT`) and fitting the result would also estimate four PK-biomarker covariances
that neither child declared. A block can now declare `structure: block_diagonal`
([`docs/model-ir.md`](../../docs/model-ir.md)). The cross-group covariances are then structural
zeros on the chart, in the metric, in the trust region and in what the fit writes back.

**Model.** `fixtures/disconnected_pk_biomarker.model.json` is one `generic_ode` with three states.
An oral PK system is observed as its central amount, and a biomarker builds up from zero toward
`KIN / KOUT` without ever reading the drug. Omega is declared block-diagonal by subsystem. The two
subsystems' own packages (`fixtures/pk_oral_amount.model.json`, `fixtures/biomarker_buildup.model.json`)
are fitted on their own records. All three are hand-written, and the data are drawn from the closed
forms by `validation/scripts/model_composition_generate.py` (numpy, sharing nothing with the engine).
The **unstructured control** is the same package with `structure` removed: the same numbers, every
covariance estimated.

<!-- generated:omega-provenance:begin -->
Computed at a working tree based at `3241c0ab8d` with uncommitted changes to the code by `just model-composition-omega-structure-full` (40 subjects).
<!-- generated:omega-provenance:end -->

At the declared point the joint objective is the sum of the two separate objectives. The two
subsystems share no state, so they add up to the ODE solver's tolerance:

<!-- generated:omega-initial:begin -->
| objective at the declared point | value |
|---|---:|
| PK package on its own records | 950.205143698 |
| biomarker package on its own records | 118.317977885 |
| sum | 1068.523121583 |
| one package, both subsystems, block-diagonal Omega | 1068.523121528 |
| difference | -5.51e-08 |
<!-- generated:omega-initial:end -->

The structure removes the four cross-subsystem coordinates from Omega's log-Cholesky chart:

<!-- generated:omega-chart:begin -->
| Omega | covariance cells | chart coordinates |
|---|---:|---:|
| block-diagonal (declared `structure`) | 10 | 6 |
| unstructured control (same numbers) | 10 | 10 |
<!-- generated:omega-chart:end -->

**Every production optimizer reaches the separate fits' optimum from one fit.** Each cross-subsystem
covariance stays exactly `0.0`. The objective gap is of the order the joint ODE solve leaves against
two separate ones. Parameters agree to the optimizers' own stopping tolerances, and each optimizer
converges in the joint fit exactly where it converges in the separate ones. `Fisher` and
`NaturalGradient` stop at their iteration cap in both, because the joint path is the two separate
paths side by side. The unstructured control reaches a lower objective by estimating PK-biomarker
correlations that do not exist in the model the data were drawn from:

<!-- generated:omega-headline:begin -->
Over 8 optimizer configurations the largest objective gap is 1.26e-06 (1.18e-09 of the objective), every cross-subsystem covariance is exactly zero, and the largest Omega disagreement is 1.10e-04 correlation units. The unstructured control lands 2.23 below the separate fits' objective with a cross-subsystem correlation of up to 0.279.
<!-- generated:omega-headline:end -->

<!-- generated:omega-optimizers:begin -->
| optimizer | joint objective | separate objectives, summed | objective gap | largest parameter gap (relative) | largest Omega gap (correlation units) | largest cross-subsystem covariance | converged (joint / separate) | iterations (joint / separate) |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| Rtr | 1065.051576 | 1065.051576 | 9.32e-09 | 7.38e-08 | 2.59e-07 | 0 | yes / yes | 7 / 11 |
| Rbfgs | 1065.051577 | 1065.051576 | 1.26e-06 | 3.87e-05 | 1.10e-04 | 0 | yes / yes | 26 / 30 |
| Fisher | 1065.189327 | 1065.189327 | 2.24e-08 | 1.00e-08 | 4.28e-07 | 0 | no / no | 30 / 60 |
| NaturalGradient | 1065.189321 | 1065.189321 | 2.27e-08 | 9.98e-09 | 4.27e-07 | 0 | no / no | 30 / 60 |
| Bfgs | 1065.051576 | 1065.051576 | -1.60e-10 | 6.17e-08 | 5.13e-07 | 0 | yes / yes | 18 / 24 |
| Lbfgs | 1065.051576 | 1065.051576 | 2.05e-11 | 5.48e-07 | 4.83e-06 | 0 | yes / yes | 20 / 29 |
| JointSimultaneous | 1065.054197 | 1065.054197 | 3.72e-07 | 7.10e-07 | 2.15e-06 | 0 | yes / yes | 12 / 13 |
| JointSimultaneous (non-centered) | 1065.054197 | 1065.054196 | 8.56e-07 | 1.58e-07 | 1.13e-05 | 0 | yes / yes | 22 / 28 |
| Rtr, unstructured control | 1062.819170 | 1065.051576 | -2.23 | 3.62e-04 | 0.279 | 0.00978 | yes / yes |  |
<!-- generated:omega-optimizers:end -->

![Fitted Omega correlations under the separate fits, one block-diagonal fit, and the unstructured control](assets/omega_structure_heatmaps.png)

![Disagreement of each optimizer's one fit with the separate fits, against the unstructured control](assets/omega_structure_optimizers.png)

**An uncertainty report does not fabricate a standard error for a structural zero.** It lists the
cell as `fixed_zero` with no chart coordinate, where the unstructured control estimates it with an
error:

<!-- generated:omega-uncertainty:begin -->
| covariance | structured: derivation | estimate | standard error | unstructured: derivation | estimate | standard error |
|---|---|---:|---:|---|---:|---:|
| `omega_covariance[ETA_KE,ETA_KA]` | `independent` | 0.00940 | 0.00761 | `independent` | 0.00935 | 0.00761 |
| `omega_covariance[ETA_KIN,ETA_KA]` | `fixed_zero` | 0 | none (no coordinate) | `independent` | -0.00733 | 0.00931 |
| `omega_covariance[ETA_KIN,ETA_KE]` | `fixed_zero` | 0 | none (no coordinate) | `independent` | 0.00978 | 0.00606 |
| `omega_covariance[ETA_KOUT,ETA_KA]` | `fixed_zero` | 0 | none (no coordinate) | `independent` | -0.00165 | 0.0106 |
| `omega_covariance[ETA_KOUT,ETA_KE]` | `fixed_zero` | 0 | none (no coordinate) | `independent` | 3.16e-04 | 0.00672 |
| `omega_covariance[ETA_KOUT,ETA_KIN]` | `independent` | -0.0127 | 0.00839 | `independent` | -0.0126 | 0.00839 |
<!-- generated:omega-uncertainty:end -->

**Every commit.** `crates/mantra-fit/tests/omega_structure_fit.rs` fits a three-effect model with
a two-group structure under all eight optimizer configurations, and an unstructured control. It
fails if any of them writes back a nonzero structural cell, and if the control does not estimate
one. `crates/mantra-manifolds/tests/covariance_structure.rs` covers the grammar's refusals and the
chart round trip. The smoke tier of this section (`--mode smoke`: `Rtr` and both states of
`JointSimultaneous`) runs in `just validation`, and its claims are checked by the same verify
script.

**Scope.** `structure` is accepted on the subject-level block. The occasion-, group-,
group-occasion- and group-chain-aware fitters and information operators refuse it by name.

## 2. An analytical kernel written as the `generic_ode` it solves

A composition flattens its children into one `generic_ode`, so a child built on a closed-form kernel
is first rewritten as the ODE system that kernel solves (`mantra lower-model`,
`mantra_model::composition::lower`). The rewrite keeps three things a reader of the package can see:
- **The kernel's state names** (`central`, `depot`, `peripheral_k`, `depot_k`), so an
  `initial_state`, a reset or an output port still names the same state.
- **The route table, shape for shape.** A route declaration can now narrow the shapes it accepts
  (`shapes`), so a bolus-only kernel's rewrite still refuses an infusion. The rewrite is refused
  if any shape's acceptance changes.
- **The concentration endpoint.** A `central_concentration` endpoint becomes an endpoint observing
  the output port `central_concentration = central / V`.

What the rewrite cannot reproduce exactly is refused by name: zero-order elimination clamped at
zero, absorption submodels, a dose split across depots, transit dose values, a model-level lag or
infusion source, and a smooth-imputed covariate (the closed forms resample it at events, while a
`generic_ode` evaluates it continuously).

**The oracle is the closed form itself**, computed by an algorithm that shares nothing with the
ODE solve. Since issue #139 a lowered package whose right-hand side compilation proves affine in
its state (every lowered one-compartment, mammillary and matrix-exponential component) executes on
the matrix-exponential backend instead of the integrator, so the oracle holds that backend to the
closed forms to rounding. A lowered `matrix_exponential` component then shares its propagation
with its authored form, and its rows check the rewrite alone (rates placed from the lowered
derivatives against the declared edges), which they meet exactly. `crates/mantra-fit/examples/model_composition_lowering_oracle.rs` lowers every
`v1alpha5` fixture in the repository whose component is analytical; none is skipped. Each lowered
package is evaluated on a design generated from its route table: one subject per dose shape the
kernel accepts, dosed at 0 and 12 h, plus a subject whose first dose carries an event lag and
bioavailability. Every endpoint is observed at ten times. The observations are the closed form's
own predictions, perturbed, so each likelihood is evaluated where it is informative. At a fixed
nonzero `eta` it compares per subject the predictions, the conditional negative log-likelihood and
its joint gradient and Hessian over `[fixed_log; eta]`, and the population `LaplaceContinuous`
objective.

<!-- generated:lowering-headline:begin -->
267 analytical fixtures: 180 lowered and compared against their closed forms (162 of them through the joint Hessian), 68 lowered without a comparison the generated design could make, 19 refused by name. The largest prediction gap is 2.99e-09 and the largest conditional NLL, gradient or Hessian gap 1.23e-10, at ODE tolerances rtol 1.00e-10, atol 1.00e-12.
<!-- generated:lowering-headline:end -->

<!-- generated:lowering-summary:begin -->
| kind | fixtures | lowered and compared | lowered, not compared | refused | largest prediction gap | largest conditional NLL gap | largest joint gradient gap | largest joint Hessian gap | largest Laplace objective gap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `one_compartment_linear` | 220 | 152 | 63 | 5 | 2.21e-14 | 1.13e-13 | 3.54e-13 | 1.62e-13 | 9.56e-14 |
| `mammillary_linear` | 25 | 11 | 2 | 12 | 1.18e-14 | 1.58e-13 | 3.55e-13 | 6.56e-13 | 6.93e-14 |
| `one_compartment_michaelis_menten` | 2 | 1 | 1 | 0 | 9.88e-10 | 9.13e-12 | 4.50e-12 | 5.81e-12 | 1.08e-12 |
| `transit_absorption_linear` | 5 | 4 | 1 | 0 | 2.99e-09 | 2.61e-11 | 4.14e-11 | 1.23e-10 | 7.12e-11 |
| `matrix_exponential` | 13 | 12 | 1 | 0 | 0 | 0 | 0 | 0 | 0 |
| `one_compartment_zero_order_elimination` | 2 | 0 | 0 | 2 | n/a | n/a | n/a | n/a | n/a |
<!-- generated:lowering-summary:end -->

![Largest relative gap of each lowered fixture against its closed form, by kind and quantity](assets/lowering_oracle.png)

**Refused, by name:**

<!-- generated:lowering-refused:begin -->
| kind | reason | fixtures |
|---|---|---|
| `mammillary_linear` | unsupported feature: a mammillary_linear component cannot be written as a generic_ode exactly: a closed-form absorption submodel has no ODE form here (issue #34) | `mammillary_k0ka.model.json`, `mammillary_k0ka_event_lag.model.json`, `mammillary_k0ka_linked.model.json`, `mammillary_multi_route_absorption.model.json`, `one_compartment_lag_proportional.model.json`, `hand_written.model.json` |
| `mammillary_linear` | unsupported feature: a mammillary_linear component cannot be written as a generic_ode exactly: a complex administration (depots plus a closed-form absorption submodel sharing each dose) has no ODE form here (issue #34) | `mammillary_complex_routes_iv.model.json`, `mammillary_complex_transit_late_depot.model.json`, `complex_control_no_release.model.json`, `complex_control_no_transit.model.json`, `complex_recovery_start.model.json` |
| `mammillary_linear` | unsupported feature: a mammillary_linear component cannot be written as a generic_ode exactly: a dose split across several depots has no route form (issue #34) | `mammillary_multi_depot_absorption.model.json` |
| `one_compartment_linear` | unsupported feature: a one_compartment_linear component cannot be written as a generic_ode exactly: covariate WT is smooth-imputed, which the closed form resamples at events and a generic_ode evaluates continuously (issue #34) | `initial_covariate_smooth.model.json`, `oracle_smooth_log_one_compartment_linear.model.json`, `oracle_smooth_one_compartment_linear.model.json`, `truth_smooth.model.json` |
| `one_compartment_linear` | validation error: the one_compartment_linear component written as a generic_ode: unsupported feature: iov_lumped declaration CL_IOV beside an occasion-level random-effect block: the model runs as a generic_ode, whose integrators seed a subject effect once for all occasions; declare a closed-form component, and nothing beside it that is compiled as a generic_ode (some model-triggered events and output ports are) (issue #512) | `one_compartment_oral_iov_lumped_and_occasion_block.model.json` |
| `one_compartment_zero_order_elimination` | unsupported feature: a one_compartment_zero_order_elimination component cannot be written as a generic_ode exactly: its elimination stops at zero amount, a clamp no smooth right-hand side carries (issue #34) | `one_compartment_zero_order_elimination_multi_dose.model.json`, `zero_order_occasion.model.json` |
<!-- generated:lowering-refused:end -->

**Lowered, but not compared** where the generated design cannot evaluate the model, or where the
joint-derivative entry point refuses both models alike. Examples are a model that needs a covariate
or occasion the generator does not write, a discrete likelihood that needs integer observations, and
a free `omega` read (issue #97). The lowered package still compiles:

<!-- generated:lowering-not-compared:begin -->
| what was not compared | why | fixtures |
|---|---|---:|
| the joint derivatives | numerical failure: log expression received a non-positive value | 6 |
| the joint derivatives | numerical failure: matrix is not numerically positive definite | 1 |
| the joint derivatives | unsupported feature: conditional_nll_joint_gradient_hessian was given a plan that reads a free omega cell (issue #97): promote the cell to a fixed coordinate wi | 7 |
| the joint derivatives | unsupported feature: subject ExtravascularInstantaneous source row 1 is an ordinary observed record on an endpoint whose likelihood scores aggregate (summary-st | 3 |
| the joint derivatives | validation error: endpoint DV: geometric_distance reads the predicted curve, and the events carry 0 of its 97 knots; add them with `geometric::with_curve_knots` | 1 |
| everything | unsupported feature: iov_lumped models are only implemented for the one_compartment_linear kernel (issue #183 research spike) | 3 |
| everything | validation error: dose at source row 12 carries a recorded bioavailability, but the model declares dose_values.bioavailability; a quantity has exactly one sourc | 2 |
| everything | validation error: dose at source row 12 carries a recorded lag, but the model declares dose_values.lag; a quantity has exactly one source and there is no overri | 1 |
| everything | validation error: unresolved categorical covariate FORM | 3 |
| everything | validation error: unresolved categorical covariate SEX | 2 |
| everything | validation error: unresolved fixed parameter or covariate ADA | 2 |
| everything | validation error: unresolved fixed parameter or covariate B | 1 |
| everything | validation error: unresolved fixed parameter or covariate CRCL | 1 |
| everything | validation error: unresolved fixed parameter or covariate ENZ | 1 |
| everything | validation error: unresolved fixed parameter or covariate TRT | 7 |
| everything | validation error: unresolved fixed parameter or covariate WT | 20 |
| everything | validation error: unresolved fixed parameter or covariate __mixture_eq::COHORT::COHORT::0_0 | 1 |
| everything | validation error: unresolved fixed parameter or covariate __mixture_eq::COHORT::SLOW | 2 |
| everything | validation error: unresolved random effect KAPPA_CL | 12 |
| everything | validation error: unresolved random effect KAPPA_KA | 2 |
| everything | validation error: unresolved random effect KAPPA_KTR | 1 |
| everything | validation error: unresolved random effect KAPPA_SITE | 4 |
| everything | validation error: unresolved random effect KAPPA_STUDY | 1 |
| everything | validation error: unresolved random effect KAPPA_V | 1 |
| everything | validation error: unresolved random effect KAPPA_VMAX | 1 |
<!-- generated:lowering-not-compared:end -->

**A finding for the solver's tolerances.** On the integrator, at a fixed `eta` every compared
fixture agreed through the Hessian, but at the conditional modes one fixture's Laplace objective
did not. A `weibull_ph_right_censored` subject's mode pushes clearance up so far that its
predicted amounts fall below the ODE's absolute tolerance, and the closed form keeps digits there
that the integrator does not. The time-to-event likelihood reads those vanishing predictions in
relative terms, so the two mode searches stopped at different points and the Laplace objectives differed (see History). This is the hazard per-state tolerances address (stage S6), not a property of the
rewrite. That lowered model is affine in its state, so it now executes on the matrix exponential,
which keeps those digits, and the gap is gone (issue #139). The verify script still holds the
objective to `1e-8` only where the smallest prediction at the modes is above a thousand times
`atol`, and this table lists the rows it exempts:

<!-- generated:lowering-atol:begin -->
| fixture | smallest prediction at the closed form's modes | Laplace objective gap | largest gap at the fixed comparison point |
|---|---:|---:|---:|
| `validation/tte/fixtures/weibull_ph_right_censored.model.json` | 2.23e-15 | 0 | 1.06e-15 |
<!-- generated:lowering-atol:end -->

**Every commit.** `crates/mantra-model/tests/lowering.rs` holds state names and route tables equal
for every kind. It fails if a bolus-only kernel's rewrite accepts an infusion, and it holds the
refusals to their reasons. `crates/mantra-engine/tests/output_readout.rs` holds a `generic_ode`
observed through `Central / V` to the closed form through the Hessian and the higher-order path.
A side fix found here: a `generic_ode` whose right-hand side reads an `omega` leaf (issue #97)
failed to compile, because the compile-time tape check did not seed the leaf. It now compiles and
evaluates as the closed form does.

## 3. A composition flattened into one model, against the same model written by hand

A composition (`mantra.model-composition/v1alpha1`) names its children by semantic hash, gives each
a namespace (`pk.CL`, `pd.EC50`; equal names never mean one parameter, only a declared
`shared_parameters` entry does), and connects them with links. A link runs from an output port of
one child to an input port of another. `mantra compose` flattens the composition into one ordinary
`generic_ode` package and writes a record of what it did. The flattening:

- lowers each analytical child (section 2);
- replaces every read of a linked input's covariate with the source output, resolved through any
  links that output itself reads;
- writes any individual parameter that thereby reads a state into the right-hand sides that use it;
- concatenates the children's states, endpoints and parameters;
- gives the random effects one block-diagonal Omega with a group per child (section 1);
- keeps the declared dose owner's route.

A cycle of links with no state between its ends is an algebraic loop and is refused. A cycle
through a state is feedback, allowed and recorded. A `v1alpha1` processing node turns a child's
output into a cumulative state, `dAUC/dt = CP`; a `v1alpha2` `processed` node is a summary metric
over a finite window (section 6). A link reads either like any output.

**The oracle is a monolith written by hand.** For each composition,
`validation/scripts/model_composition_generate.py` also writes the same system as one
`generic_ode` directly, with the flattened ids, never by the flattener. The data are integrated from
the truth by scipy. `crates/mantra-fit/examples/model_composition_flatten_oracle.rs` compares, on
those data:
- the population `LaplaceContinuous` objective;
- per subject at a fixed nonzero `eta`, the conditional NLL with its joint gradient and Hessian,
  matched by id;
- an `Rtr` fit of each from the declared point, its objective and every parameter matched by id.

<!-- generated:flatten-headline:begin -->
Computed at `e25fafb589` by `just model-composition-flatten-full`. 12 of 12 compositions agree with their monoliths exactly (a gap of zero) in the objective and the joint derivatives, and 12 of 12 fits reach exactly the monolith's optimum, every parameter included. 30 of 30 invalid compositions are refused with the reason they are invalid for.
<!-- generated:flatten-headline:end -->

![Each composition as the record describes it: children, links, processing nodes, dose owner, feedback](assets/composition_graphs.png)

<!-- generated:flatten-oracle:begin -->
| composition | children | links | feedback | states | parameters | random effects in groups | endpoints | objective gap | largest NLL, gradient or Hessian gap | fitted objective gap | largest fitted parameter gap | fit iterations (flattened / monolith) |
|---|---:|---:|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| disconnected pair | 2 | 0 |  | 3 | 6 | 4 in 2 | 2 | 0 | 0 | 0 | 0 | 7 / 7 |
| PK to effect-compartment Emax | 2 | 1 |  | 3 | 9 | 3 in 2 | 2 | 0 | 0 | 0 | 0 | 6 / 6 |
| PK to indirect response | 2 | 1 |  | 3 | 9 | 3 in 2 | 2 | 0 | 0 | 0 | 0 | 6 / 6 |
| feedback: autoinduction | 2 | 2 | yes | 3 | 8 | 3 in 2 | 2 | 0 | 0 | 0 | 0 | 9 / 9 |
| chain of three | 3 | 2 |  | 4 | 14 | 4 in 3 | 3 | 0 | 0 | 0 | 0 | 8 / 8 |
| chain of four | 4 | 3 |  | 5 | 17 | 5 in 4 | 4 | 0 | 0 | 0 | 0 | 11 / 11 |
| processing: AUC drives a response | 2 | 1 |  | 4 | 8 | 3 in 2 | 2 | 0 | 0 | 0 | 0 | 8 / 8 |
| processed: AUC over the first 24 h drives a response | 2 | 1 |  | 3 | 8 | 3 in 2 | 2 | 0 | 0 | 0 | 0 | 9 / 9 |
| processed: the first interval's Cmax drives a response | 2 | 1 |  | 3 | 9 | 3 in 2 | 2 | 0 | 0 | 0 | 0 | 8 / 8 |
| processed: a reference steady-state Cavg drives a response | 2 | 1 |  | 3 | 9 | 3 in 2 | 2 | 0 | 0 | 0 | 0 | 30 / 30 |
| nested: a flattened PKPD's time below a threshold drives a score | 2 | 1 |  | 4 | 13 | 4 in 3 | 3 | 0 | 0 | 0 | 0 | 12 / 12 |
| processed: AUC after a lagged administration drives a response | 2 | 1 |  | 3 | 9 | 4 in 3 | 2 | 0 | 0 | 0 | 0 | 30 / 30 |
<!-- generated:flatten-oracle:end -->

**A gap of exactly zero** is the claim. A flattened composition is not an approximation of the
monolith; it is the same model, so the engine evaluates the same expressions in the same order. The
largest gap any comparison could leave would be a reordering of floating-point sums, and none does.
The feedback composition (autoinduction: clearance proportional to an enzyme that the
concentration induces) does not converge within the default iteration budget in either form; it
fails identically, which is the point here. The chains' fits run in the full tier only, since they
take most of the run.

![Every fitted parameter of every composition against its monolith, and the cost of each fit](assets/flatten_vs_monolith.png)

What each flattening did, from its record (`validation/model_composition/flattened/*.record.json`):

<!-- generated:flatten-records:begin -->
| composition | children (kind) | links | processing states | dose owner | feedback | inlined individual parameters |
|---|---|---|---|---|---|---|
| disconnected pair | `pk` (generic ode), `bio` (generic ode) | none |  | `pk` |  |  |
| PK to effect-compartment Emax | `pk` (one compartment linear), `pd` (generic ode) | `pk.CP` to `pd.CP_IN` |  | `pk` |  |  |
| PK to indirect response | `pk` (one compartment linear), `pd` (generic ode) | `pk.CP` to `pd.CP_IN` |  | `pk` |  |  |
| feedback: autoinduction | `pk` (one compartment linear), `enz` (generic ode) | `pk.CP` to `enz.CP_IN`; `enz.ENZYME` to `pk.ENZ_IN` |  | `pk` | pk, enz | `pk.CL_i` |
| chain of three | `pk` (one compartment linear), `pd` (generic ode), `irm` (generic ode) | `pk.CP` to `pd.CP_IN`; `pd.CE` to `irm.CP_IN` |  | `pk` |  |  |
| chain of four | `pk` (one compartment linear), `pd` (generic ode), `irm` (generic ode), `marker` (generic ode) | `pk.CP` to `pd.CP_IN`; `pd.CE` to `irm.CP_IN`; `irm.RESPONSE` to `marker.R_IN` |  | `pk` |  |  |
| processing: AUC drives a response | `pk` (one compartment linear), `tox` (generic ode) | `processing.AUC` to `tox.AUC_IN` | `processing.AUC` | `pk` |  |  |
| processed: AUC over the first 24 h drives a response | `pk` (one compartment linear), `tox` (generic ode) | `processing.AUC24` to `tox.AUC_IN` | `processing.AUC24` | `pk` |  |  |
| processed: the first interval's Cmax drives a response | `pk` (one compartment linear), `er` (generic ode) | `processing.CMAX1` to `er.EXPO_IN` | `processing.CMAX1` | `pk` |  |  |
| processed: a reference steady-state Cavg drives a response | `pk` (one compartment linear), `er` (generic ode) | `processing.CAVGSS` to `er.EXPO_IN` | `processing.CAVGSS` | `pk` |  |  |
| nested: a flattened PKPD's time below a threshold drives a score | `inner` (generic ode), `clinical` (generic ode) | `processing.TBELOW` to `clinical.TB_IN` | `processing.TBELOW` | `inner` |  |  |
| processed: AUC after a lagged administration drives a response | `pk` (generic ode), `tox` (generic ode) | `processing.AUC24L` to `tox.AUC_IN` | `processing.AUC24L` | `pk` |  |  |
<!-- generated:flatten-records:end -->

**Every way a composition can be wrong is refused by name.** Each row mutates a valid composition
into an invalid one. The first eight are units. Every unit a composition names is a UCUM code
read by the unit engine (issue #71) and compared by dimension and scale, never by spelling:
- `mg/L` against `ug/mL` agrees;
- a link's scale must be the conversion its unit states;
- an integral is its source's unit times a time, on the one time axis of the solve;
- an output a link reads must declare its unit.

Where the flattened model meets events, each input port still read from the data is also compared
with the unit the events declare for its covariate
(`mantra_engine::unit_boundary::validate_input_ports_against_declarations`).

<!-- generated:error-matrix:begin -->
| invalid composition | refused | message |
|---|---|---|
| a link whose units disagree | yes | validation error: the link pk.CP -> pd.CP_IN: the signal arrives in a unit that is not the input's (mg/L against ug/L); give the link a scale or a conversion; from mg/L to ug/L the factor is 1000 |
| a link whose scale is not the conversion its unit states | yes | validation error: the link pk.CP -> pd.CP_IN: the scale 1 ug/mg is not a unit conversion, which is exactly one (`1000 ug/mg`); from mg/L to ug/L the factor is 1000 |
| a link from an output that declares no unit | yes | validation error: the link pk.CP -> pd.CP_IN: the output declares no unit, so the link cannot be unit-checked; declare the output port's unit |
| a unit that is not UCUM | yes | validation error: the link pk.CP -> pd.CP_IN: validation error: unit `mcg/mg` is not valid UCUM: unknown unit atom: mcg |
| an integral whose unit is not its source's times a time | yes | validation error: processing node AUC_CP (the integral of pk.CP): declared in mg/L, which is not its source's unit (mg/L) times a time |
| an integral on another time axis than its source's model | yes | validation error: the flattened composition auc-driven does not compile: validation error: unit check, generic_ode auc-driven: d(processing.AUC_MIN)/dt: implies a time unit of scale 6e1 s, but generic_ode auc-driven: d(pk.central)/dt implies 3.6000000000000005e3 s; one solve has one time unit |
| two children reading one data covariate in different units | yes | validation error: covariate WT is read from the data by input ports pk.WT_IN in kg and pd.WT_IN in g, which must agree on its unit |
| a shared parameter whose members declare different units | yes | validation error: shared parameter K joins members that differ in unit (1/h against 1/min) |
| a link to a port that does not exist | yes | validation error: a link feeds input pd.CP_TYPO, which child pd does not declare |
| two dosed children and no dose owner | yes | validation error: a composition of more than one child must name the child that receives the doses (`dosing.child`) |
| a namespace used twice | yes | validation error: the composition names child namespace `pk` more than once |
| the reserved processing namespace | yes | validation error: child namespace `processing` is reserved for processing nodes |
| an algebraic loop with no state between | yes | validation error: the links form an algebraic loop with no state between them: pd.CP -> pd2.PASS -> pd.PASS -> pd2.PASS (a cycle must pass through a state, as feedback through a right-hand side does) |
| an input fed by two links | yes | validation error: input pd.CP_IN is fed by more than one link |
| a child that is not the package the composition pins | yes | validation error: child pd is pinned to semantic hash 613c5adba055bcf530b2170f3d75ca83e0d9c72c8c86877e48ea7951c5f2a577 but the package supplied has 5562e7a0aa8838b622336fd25c9c906c176d873632dc42126fc8e50ea2bb8a52 |
| a child with a population mixture | yes | unsupported feature: child pk declares a population mixture, which a composition does not yet carry (issue #34) |
| a linked input read in a likelihood | yes | validation error: child pd endpoint pd.EFFECT reads linked input covariate CP in its likelihood, where no state is in scope |
| a shared parameter that is not a parameter | yes | validation error: the composition shares parameter NOPE of child pk, which declares no such parameter |
| a link from an undeclared processing node | yes | validation error: a link reads processing node AUC2, which the composition does not declare |
| a cumulative integral in a v1alpha2 composition | yes | validation error: processing node AUC24 is a cumulative `integral`, which mantra.model-composition/v1alpha2 does not have: it grows from the state start with every dose; declare a `processed` node with the `integral` metric over a finite window instead (issue #317) |
| a processed node in a v1alpha1 composition | yes | validation error: processing node AUC24 is `processed`, which mantra.model-composition/v1alpha1 does not have; declare the document mantra.model-composition/v1alpha2 |
| a processed value whose unit is not its metric's | yes | validation error: processing node CMAX1 (of pk.CP): declared in `mg.h/L`, but metric `maximum` of a source in `mg/L` is in the source's unit |
| a reversed window | yes | validation error: processing node AUC24: the window's offsets [0, -24] from its anchor are empty or reversed |
| a window anchored on a moving selection | yes | validation error: processing node CMAX1: a window's anchor is selected as `first`, `{index: n}` (a fixed record of the subject) or `last` (the most recent window); `next` reads a later anchor |
| a window anchored on a record-only anchor | yes | validation error: processing node CMAX1: a window cannot be anchored on `previous_record`, which has a value only at a record |
| a metric whose output no model input reads | yes | unsupported feature: processing node CMAX1: metric `condition_at_time` cannot be a processed value: its output is an indicator, which no model input reads without a declared typed mapping (none is defined) |
| a noisy or sampled estimand | yes | unsupported feature: processing node CMAX1: a processed value reduces the residual-free continuous prediction; a sampled prediction or a drawn observation is a different estimand, not supported as a model input (issue #317) |
| a value read in the dynamics before its window closes | yes | validation error: the flattened composition cmax-driven does not compile: validation error: processed value processing.CMAX1 is read inside generic_ode dynamics without a guard, where it has no value before its window closes: read it inside the branch of a `select` on its own `has_processed`, or declare the value read before (`availability.before`) (issue #317) |
| a processing node declared twice | yes | validation error: the composition declares processing node CMAX1 more than once |
| a reference value whose source depends on its reader | yes | validation error: the flattened composition autoinduction does not compile: validation error: processed value processing.CMAX: a reference value is solved before the subject's own trajectory, but its source depends on processed value processing.CMAX through the dynamics of the states it reads, a dependency cycle (issue #317) |
<!-- generated:error-matrix:end -->

**Every commit.** `validation/scripts/model_composition_compose.py --check` re-flattens every
composition and fails unless each committed flattened package is what it flattens to now. The
smoke tier of this section runs every composition through the objective and derivative comparison
and fits all but the chains. The error matrix runs in both tiers. `crates/mantra-model`'s
`composition::rename` test holds the namespacing table equal to the grammar's list of expression
nodes, so an expression node added without a namespacing rule fails there.

## 4. The step size of a coupled solve

The issue asks how the step size accounts for changes in an analytical PK model attached to an
ODE PD model, and whether the solver "reaches out" to the PK part. Nothing reaches out. The
analytical PK is lowered to the ODE it solves (section 2), and its states are solved with the PD
state in **one** adaptive solve. That solve has one error norm, taken component by component as
`rtol * |y_i| + atol`, and the step it accepts is the one the whole state allows. A fast PK phase
(absorption after a dose) shortens the step for everything; a slow PD state alone does not.
`crates/mantra-engine/examples/model_composition_step_traces.rs` records every accepted step of a
typical subject of the PK-to-indirect-response composition (section 3), dosed at 0 and 24 h. It
compares the coupled solve with the PK child solved alone, at the fixture's absorption rate and at
a fast one. The collector (`mantra_engine::step_trace::traced_ode_steps`) records and never steers.

<!-- generated:step-traces:begin -->
| case | absorption rate (1/h) | accepted steps, PK alone | accepted steps, PK and PD coupled | steps the PD state adds |
|---|---:|---:|---:|---:|
| fixture absorption | 1.10 | 697 | 712 | 2.2% |
| fast absorption | 20.0 | 827 | 877 | 6.0% |
<!-- generated:step-traces:end -->

![Accepted step sizes of the coupled and PK-alone solves, and the error of states of very different size under one norm](assets/step_size_traces.png)

The step follows the PK: it collapses at each dose, where BDF restarts, grows through absorption
and elimination, and the PD state adds only a few percent more steps.

**One norm, states of very different size.** The plan for this issue proposed per-state absolute
tolerances, so that a large PK amount could not hide a small PD state. The evidence says what the
norm already does. The PK amounts were scaled by `f`, with dose, clearance and volume all times
`f`, so the concentration and the response are unchanged. The PK states then shrink toward the
absolute tolerance while the PD state does not. Each solve is compared with a reference at
`rtol 1e-12, atol 1e-24`:

<!-- generated:step-tolerance:begin -->
| amount scale f | peak amount (dose times f) | atol | accepted steps | largest relative error, concentration | largest relative error, response |
|---:|---:|---:|---:|---:|---:|
| 1.00e-09 | 2.00e-07 | 1.00e-10 | 376 | 2.33e-06 | 3.29e-07 |
| 1.00e-09 | 2.00e-07 | 1.00e-14 | 409 | 4.19e-07 | 3.25e-07 |
| 1.00e-07 | 2.00e-05 | 1.00e-10 | 378 | 1.64e-06 | 3.28e-07 |
| 1.00e-07 | 2.00e-05 | 1.00e-14 | 500 | 2.13e-07 | 2.99e-07 |
| 1.00e-05 | 0.00200 | 1.00e-10 | 409 | 4.19e-07 | 3.25e-07 |
| 1.00e-05 | 0.00200 | 1.00e-14 | 640 | 1.17e-07 | 3.06e-07 |
| 0.00100 | 0.200 | 1.00e-10 | 500 | 2.13e-07 | 3.00e-07 |
| 0.00100 | 0.200 | 1.00e-14 | 783 | 2.93e-08 | 3.01e-07 |
| 1.00 | 200 | 1.00e-10 | 712 | 6.44e-08 | 2.97e-07 |
| 1.00 | 200 | 1.00e-14 | 978 | 2.45e-08 | 2.98e-07 |
| 1000 | 2.00e+05 | 1.00e-10 | 919 | 2.69e-08 | 2.99e-07 |
| 1000 | 2.00e+05 | 1.00e-14 | 1096 | 2.49e-08 | 2.97e-07 |
<!-- generated:step-tolerance:end -->

<!-- step-norm-reading:start -->
Because the tolerance is per component, a state's relative accuracy is governed by `rtol` until
that state approaches `atol`. Then it stops limiting the step, and fewer steps are taken. It does
not corrupt the other states. With the default `atol` of `1e-10`, amounts scaled down by a factor of `1e-09` (a peak amount of `2.00e-7`) keep the concentration within `2.33e-6` and the response within `3.29e-7`, against an `rtol` of `1e-08`. The one failure in this page's evidence, section 2's time-to-event subject (`validation/tte/fixtures/weibull_ph_right_censored.model.json`), read predictions of `2.23e-15`, 4.7 orders of magnitude below that `atol`. That is a state whose natural size is below the tolerance, and
the remedy that exists is to choose the state's units (amounts in ng rather than mg) or to tighten
`--generic-ode-atol`. A per-state tolerance knob was therefore not added.
<!-- step-norm-reading:end -->

## 5. Sequential methods against the simultaneous fit

The issue asks whether one model of a group can be treated as simulation-only, using a solution
it already defined in a previous fit. A sequential stage is that: `mantra compose-stage` builds
it from the composition and the upstream child's own fit
([`docs/model-composition.md`](../../docs/model-composition.md)), and `mantra fit` fits it like any
other model. These are the methods of Zhang, Beal and Sheiner (2003). This section measures them as
estimators of the PD parameters.

`crates/mantra-fit/examples/model_composition_sequential_recovery.rs` runs each replicate as
follows:
- simulate a population from the hand-written monolith (never from the flattener);
- fit the PK child alone on its own data;
- build and fit every mode with `Rtr`;
- estimate each fit's parameter uncertainty.

Two PK/PD systems are fitted in every mode: an effect-compartment Emax and an indirect response
with inhibited production. A third, autoinduction (PK clearance driven by an enzyme the
concentration induces), is fitted simultaneously only, because a sequential stage on a child that
reads feedback is refused. Bias and RMSE are relative to the truth. Coverage is the share of 95%
intervals (estimate ± 1.96 standard errors) that contain the truth, with a Wilson 95% band. A
failed fit is a row with its error, never dropped.

<!-- generated:sequential-provenance:begin -->
Computed at `ce1b947d88` by `just model-composition-sequential-full`: 100 replicates of 40 subjects per system, a 200 mg oral dose, PK sampled at 0.5, 1, 2, 4, 8, 12, 24 h and PD at 1, 3, 6, 10, 16, 24, 36 h, in 49 minutes.
<!-- generated:sequential-provenance:end -->

![Relative error of each PD parameter under each mode: mean and 5th-95th percentile](assets/sequential_estimates.png)

<!-- generated:sequential-estimates:begin -->
| system | mode | parameter | bias | RMSE | 95% interval coverage (Wilson 95%) |
|---|---|---|---:|---:|---:|
| autoinduction (feedback) | simultaneous | `enz.EC50_E` | +1.7% | 19.9% | 93% (86-97) |
| autoinduction (feedback) | simultaneous | `enz.EMAX_E` | +0.5% | 11.9% | 93% (86-97) |
| autoinduction (feedback) | simultaneous | `enz.KENZ` | +0.7% | 6.2% | 95% (89-98) |
| autoinduction (feedback) | simultaneous | `omega[enz.ETA_EC50_E]` | +2.6% | 35.4% | 89% (81-94) |
| autoinduction (feedback) | simultaneous | `pk.CL` | +0.2% | 5.2% | 93% (86-97) |
| autoinduction (feedback) | simultaneous | `pk.V` | +0.6% | 4.6% | 91% (84-95) |
| effect-compartment Emax | simultaneous | `omega[pd.ETA_EC50]` | +0.6% | 26.9% | 89% (81-94) |
| effect-compartment Emax | simultaneous | `pd.E0` | -0.5% | 6.3% | 98% (93-99) |
| effect-compartment Emax | simultaneous | `pd.EC50` | +0.3% | 6.5% | 96% (90-98) |
| effect-compartment Emax | simultaneous | `pd.EMAX` | +0.1% | 1.1% | 98% (93-99) |
| effect-compartment Emax | simultaneous | `pd.KE0` | +0.2% | 2.2% | 98% (93-99) |
| effect-compartment Emax | simultaneous | `pd.SIGMA_EFFECT` | -1.2% | 4.9% | 92% (85-96) |
| effect-compartment Emax | PPP&D | `omega[pd.ETA_EC50]` | +0.6% | 26.9% | 89% (81-94) |
| effect-compartment Emax | PPP&D | `pd.E0` | -0.5% | 6.3% | 98% (93-99) |
| effect-compartment Emax | PPP&D | `pd.EC50` | +0.3% | 6.5% | 96% (90-98) |
| effect-compartment Emax | PPP&D | `pd.EMAX` | +0.1% | 1.1% | 95% (89-98) |
| effect-compartment Emax | PPP&D | `pd.KE0` | +0.2% | 2.2% | 96% (90-98) |
| effect-compartment Emax | PPP&D | `pd.SIGMA_EFFECT` | -1.2% | 4.9% | 92% (85-96) |
| effect-compartment Emax | PPP | `omega[pd.ETA_EC50]` | +2.9% | 37.7% | 91% (84-95) |
| effect-compartment Emax | PPP | `pd.E0` | -0.3% | 7.0% | 98% (93-99) |
| effect-compartment Emax | PPP | `pd.EC50` | +0.1% | 6.5% | 98% (93-99) |
| effect-compartment Emax | PPP | `pd.EMAX` | +0.0% | 1.4% | 98% (93-99) |
| effect-compartment Emax | PPP | `pd.KE0` | -0.0% | 3.7% | 100% (96-100) |
| effect-compartment Emax | PPP | `pd.SIGMA_EFFECT` | -1.1% | 5.3% | 92% (85-96) |
| effect-compartment Emax | IPP | `omega[pd.ETA_EC50]` | +2.8% | 27.1% | 91% (84-95) |
| effect-compartment Emax | IPP | `pd.E0` | +0.1% | 6.2% | 97% (92-99) |
| effect-compartment Emax | IPP | `pd.EC50` | -0.4% | 6.5% | 94% (88-97) |
| effect-compartment Emax | IPP | `pd.EMAX` | -0.1% | 1.2% | 97% (92-99) |
| effect-compartment Emax | IPP | `pd.KE0` | -0.3% | 2.2% | 92% (85-96) |
| effect-compartment Emax | IPP | `pd.SIGMA_EFFECT` | +1.0% | 4.8% | 95% (89-98) |
| effect-compartment Emax | IPPSE | `omega[pd.ETA_EC50]` | +1.1% | 27.0% | 89% (81-94) |
| effect-compartment Emax | IPPSE | `pd.E0` | -0.1% | 6.3% | 97% (92-99) |
| effect-compartment Emax | IPPSE | `pd.EC50` | -0.4% | 6.5% | 94% (88-97) |
| effect-compartment Emax | IPPSE | `pd.EMAX` | -0.1% | 1.1% | 97% (92-99) |
| effect-compartment Emax | IPPSE | `pd.KE0` | -0.4% | 2.2% | 93% (86-97) |
| effect-compartment Emax | IPPSE | `pd.SIGMA_EFFECT` | -1.1% | 4.9% | 92% (85-96) |
| effect-compartment Emax | replay | `omega[pd.ETA_EC50]` | +3.5% | 27.3% | 93% (86-97) |
| effect-compartment Emax | replay | `pd.E0` | +0.1% | 6.2% | 97% (92-99) |
| effect-compartment Emax | replay | `pd.EC50` | -1.1% | 6.5% | 94% (88-97) |
| effect-compartment Emax | replay | `pd.EMAX` | -0.3% | 1.2% | 95% (89-98) |
| effect-compartment Emax | replay | `pd.KE0` | +0.3% | 2.2% | 95% (89-98) |
| effect-compartment Emax | replay | `pd.SIGMA_EFFECT` | +1.0% | 4.8% | 95% (89-98) |
| indirect response | simultaneous | `omega[pd.ETA_IC50]` | -0.5% | 27.6% | 90% (83-94) |
| indirect response | simultaneous | `pd.IC50` | +1.2% | 9.3% | 96% (90-98) |
| indirect response | simultaneous | `pd.IMAX` | +0.2% | 2.1% | 97% (92-99) |
| indirect response | simultaneous | `pd.KIN` | -0.1% | 4.0% | 92% (85-96) |
| indirect response | simultaneous | `pd.KOUT` | -0.1% | 3.5% | 93% (86-97) |
| indirect response | simultaneous | `pd.SIGMA_RESP` | -1.0% | 5.2% | 89% (81-94) |
| indirect response | PPP&D | `omega[pd.ETA_IC50]` | -0.4% | 27.6% | 90% (83-94) |
| indirect response | PPP&D | `pd.IC50` | +1.1% | 9.3% | 96% (90-98) |
| indirect response | PPP&D | `pd.IMAX` | +0.2% | 2.1% | 97% (92-99) |
| indirect response | PPP&D | `pd.KIN` | -0.1% | 4.0% | 92% (85-96) |
| indirect response | PPP&D | `pd.KOUT` | -0.1% | 3.5% | 93% (86-97) |
| indirect response | PPP&D | `pd.SIGMA_RESP` | -1.0% | 5.1% | 89% (81-94) |
| indirect response | PPP | `omega[pd.ETA_IC50]` | +0.8% | 43.6% | 94% (88-97) |
| indirect response | PPP | `pd.IC50` | +1.6% | 11.0% | 99% (95-100) |
| indirect response | PPP | `pd.IMAX` | +0.3% | 2.4% | 98% (93-99) |
| indirect response | PPP | `pd.KIN` | +0.1% | 4.3% | 95% (89-98) |
| indirect response | PPP | `pd.KOUT` | +0.1% | 3.8% | 96% (90-98) |
| indirect response | PPP | `pd.SIGMA_RESP` | -1.2% | 5.4% | 90% (83-94) |
| indirect response | IPP | `omega[pd.ETA_IC50]` | +3.8% | 28.4% | 94% (88-97) |
| indirect response | IPP | `pd.IC50` | -0.8% | 9.2% | 94% (88-97) |
| indirect response | IPP | `pd.IMAX` | -0.2% | 2.1% | 93% (86-97) |
| indirect response | IPP | `pd.KIN` | -0.1% | 4.0% | 92% (85-96) |
| indirect response | IPP | `pd.KOUT` | -0.0% | 3.5% | 94% (88-97) |
| indirect response | IPP | `pd.SIGMA_RESP` | +0.3% | 5.0% | 93% (86-97) |
| indirect response | IPPSE | `omega[pd.ETA_IC50]` | +0.9% | 27.9% | 91% (84-95) |
| indirect response | IPPSE | `pd.IC50` | -0.3% | 9.1% | 96% (90-98) |
| indirect response | IPPSE | `pd.IMAX` | -0.0% | 2.1% | 95% (89-98) |
| indirect response | IPPSE | `pd.KIN` | -0.3% | 4.0% | 92% (85-96) |
| indirect response | IPPSE | `pd.KOUT` | -0.2% | 3.5% | 93% (86-97) |
| indirect response | IPPSE | `pd.SIGMA_RESP` | -0.9% | 5.1% | 90% (83-94) |
| indirect response | replay | `omega[pd.ETA_IC50]` | +4.0% | 28.5% | 94% (88-97) |
| indirect response | replay | `pd.IC50` | -0.9% | 9.2% | 93% (86-97) |
| indirect response | replay | `pd.IMAX` | -0.2% | 2.1% | 92% (85-96) |
| indirect response | replay | `pd.KIN` | +0.3% | 4.0% | 91% (84-95) |
| indirect response | replay | `pd.KOUT` | +0.3% | 3.6% | 91% (84-95) |
| indirect response | replay | `pd.SIGMA_RESP` | +0.3% | 5.0% | 93% (86-97) |
<!-- generated:sequential-estimates:end -->

![Coverage of the 95% intervals of each parameter under each mode](assets/sequential_coverage.png)

![Cost of each mode, the PK fit included for the sequential ones](assets/sequential_cost.png)

<!-- generated:sequential-cost:begin -->
| system | mode | replicates | failed | converged / fitted | median seconds (sequential modes include the PK fit) |
|---|---|---:|---:|---:|---:|
| autoinduction (feedback) | simultaneous | 100 | 0 | 100 / 100 | 1.99 |
| effect-compartment Emax | simultaneous | 100 | 0 | 100 / 100 | 1.45 |
| effect-compartment Emax | PPP&D | 100 | 0 | 100 / 100 | 1.16 |
| effect-compartment Emax | PPP | 100 | 0 | 100 / 100 | 1.11 |
| effect-compartment Emax | IPP | 100 | 0 | 100 / 100 | 0.47 |
| effect-compartment Emax | IPPSE | 100 | 0 | 100 / 100 | 1.38 |
| effect-compartment Emax | replay | 100 | 0 | 100 / 100 | 3.65 |
| indirect response | simultaneous | 100 | 0 | 100 / 100 | 2.50 |
| indirect response | PPP&D | 100 | 0 | 100 / 100 | 2.00 |
| indirect response | PPP | 100 | 0 | 100 / 100 | 1.94 |
| indirect response | IPP | 100 | 0 | 100 / 100 | 1.11 |
| indirect response | IPPSE | 100 | 0 | 100 / 100 | 2.29 |
| indirect response | replay | 100 | 0 | 100 / 100 | 5.22 |
<!-- generated:sequential-cost:end -->

**Convergence before and after the fixes this study turned up.** The first run (`623aeeb3`, kept
as `reports/sequential_recovery_623aeeb3.json`) reached the same estimates, but 11% of the PPP&D
fits and 41-48% of the replay fits ended at the iteration cap without converging. There were two
causes, each fixed in the code this run used:

- **PPP&D: the trust region against a warm-started base.** The gradient and Hessian were exact
  (checked against finite differences) and the exact Newton step delivered its predicted decrease.
  But the base had been evaluated from warm-started conditional modes, which put it below a
  fresh evaluation of the same point, so every trial was refused (see History). The shared trust-region loop now
  evaluates a refused base afresh inside the plateau gradient bound and stops at the objective's
  resolution where nothing smaller can be told apart (`docs/architecture.md`, "Trust region at the
  objective's resolution").
- **Replay: integrating across the series' kinks.** A linearly interpolated series changes slope at
  every point. A solve that stepped across those points left an error that moved with the
  parameters, in the objective at the default `rtol`. At a tighter `rtol` the stalled fits
  converged (see History). Every `generic_ode` solve now stops at a `Smooth` series' points, as
  it does at a dose.

<!-- generated:sequential-first-run:begin -->
| system | mode | converged, first run (`623aeeb3`) | converged, this run |
|---|---|---:|---:|
| autoinduction (feedback) | simultaneous | 99 / 100 | 100 / 100 |
| effect-compartment Emax | simultaneous | 100 / 100 | 100 / 100 |
| effect-compartment Emax | PPP&D | 89 / 100 | 100 / 100 |
| effect-compartment Emax | PPP | 99 / 100 | 100 / 100 |
| effect-compartment Emax | IPP | 98 / 100 | 100 / 100 |
| effect-compartment Emax | IPPSE | 100 / 100 | 100 / 100 |
| effect-compartment Emax | replay | 52 / 100 | 100 / 100 |
| indirect response | simultaneous | 100 / 100 | 100 / 100 |
| indirect response | PPP&D | 89 / 100 | 100 / 100 |
| indirect response | PPP | 98 / 100 | 100 / 100 |
| indirect response | IPP | 100 / 100 | 100 / 100 |
| indirect response | IPPSE | 99 / 100 | 100 / 100 |
| indirect response | replay | 59 / 100 | 100 / 100 |
<!-- generated:sequential-first-run:end -->

**What the modes did.**
- **Every mode estimates the PD parameters without material bias.** The largest mean error is 4%,
  on a random-effect variance whose RMSE is near 30% in every mode.
- **PPP&D is the simultaneous fit to the precision shown.** Its bias and RMSE match the simultaneous
  fit's in every row, because the PK data inform the held PK parameters as they did in the PK fit.
- **PPP drops the PK data, and it costs precision, not bias.** The PK random effects are then
  informed only by the response. That is the largest RMSE of each system's variance (38% and 44%,
  against 27% and 28% simultaneous). Its intervals widen with it, most on the effect-compartment
  system, where four of six parameters are covered at 98-100%; on the indirect response coverage
  runs from 90% to 99%.
- **IPP's intervals cover here.** It fixes each subject's PK at its conditional mode, ignoring the
  modes' uncertainty, yet it covers at 91-97%, as IPPSE does (89-97%). Seven PK samples per subject leave the
  modes precise. A sparser PK design is where the two would part, and this study does not run one.
- **Replay tracks IPP.** It drives the PD with the same per-subject PK trajectories, interpolated
  linearly, and its estimates and coverage agree with IPP's to within a percentage point or two.
  Its objective is conditional on the replayed path and is not comparable in value with the other
  modes'.
- **Cost.** IPP is the cheapest mode. Its stage carries only the PD random effects, so its
  sensitivity system is the smallest. Replay is the most expensive. The stops at every quarter-hour
  point of its series made it more so: on the effect-compartment system its median rose from 2.4 s
  in the first run to 3.7 s here.

## 6. Processed endpoints: a summary metric over a window drives another child

A `mantra.model-composition/v1alpha2` composition may declare a `processed` node: one summary
metric of a child's output, from the shared `mantra metrics` vocabulary (issues #64 and #255),
over a declared finite window, and when a reader has it. Flattened, it is a processed value of
the composite model (`docs/model-composition.md`), evaluated inside each subject's own solve at
every derivative order the Laplace objective reads. Five compositions cover the window classes
and the availabilities:

- **`auc_window_driven`**: the concentration's integral over the first 24 h after the first dose
  (an anchored window) drives the cumulative-exposure child, which reads 0 until the window closes.
- **`cmax_driven`**: the peak of the first dose interval (the interval from the first dose to the
  next) drives an exposure-response child.
- **`cavg_ss_driven`**: the steady-state average of a reference regimen built from the subject's own
  first dose, every 24 h, certified by the complete-state test, drives the same child from the
  state start. It is a model-based reference predictor, not a summary of the subject's future.
- **`biomarker_duration_er`**: a previously flattened PKPD composition is a child; the time its
  indirect response spends below 16 over the first 72 h drives a clinical-score child.
- **`lagged_auc_driven`**: a `generic_ode` oral PK child supplies each dose's lag,
  `ALAG exp(ETA_ALAG)`; the integral over the 24 h after the first dose's administration drives the
  cumulative-exposure child. Both window edges move with the lag, and the window closes exactly
  where the third dose arrives, which moves with it: the value's derivatives carry the edges'
  motion (`docs/model-composition.md`), and the scipy oracle differences the value in `ETA_ALAG`
  with every dose shifted.

Each is in section 3's table with a monolith written by hand: the objective, every subject's
conditional NLL, joint gradient and Hessian, and (in the full tier) a fit agree with a gap of
exactly zero.

**The oracle is scipy.** `validation/scripts/model_composition_processed_generate.py` writes the
fixtures and simulates their data with dense `solve_ivp` output, the processed value from that
output alone (`quad`, `brentq`, `minimize_scalar`), the downstream child switched at the instant the
value becomes available. `crates/mantra-fit/examples/model_composition_processed_oracle.rs` reads
every subject's processed value through a probe endpoint, at the typical effects and at one fixed
nonzero vector, with its exact first-order derivatives, and every prediction of the first subject;
`validation/scripts/model_composition_processed_oracle.py` recomputes each with scipy (the
derivatives by a fourth-order central difference of the scipy value) and fails above its tolerance.

<!-- generated:processed-headline:begin -->
5 of 5 processed compositions agree with the scipy oracle within its tolerances (values and predictions 1e-06, derivatives 1e-05), and 5 of 5 population objectives are bitwise equal at one thread and at eight. On the same six doses the `v1alpha1` cumulative AUC reaches 299 mg.h/L by 96 h while the windowed AUC holds at 86.2 mg.h/L from 24 h on.
<!-- generated:processed-headline:end -->

<!-- generated:processed-oracle:begin -->
| processed value | id | unit | subjects | value at the typical effects | value gap (typical) | value gap (moved effects) | derivative gap | prediction gap | objective bitwise equal at 1 and 8 threads |
|---|---|---|---:|---|---:|---:|---:|---:|---|
| AUC over the first 24 h after the first dose | `processing.AUC24` | `mg.h/L` | 30 | 86.2 | 6.91e-12 | 3.16e-12 | 7.18e-10 | 3.02e-08 | yes |
| peak of the first dose interval | `processing.CMAX1` | `mg/L` | 30 | 4.98 | 4.32e-08 | 4.14e-08 | 1.58e-08 | 4.91e-08 | yes |
| reference steady-state average (certified) | `processing.CAVGSS` | `mg/L` | 30 | 2.08 | 7.60e-10 | 7.67e-10 | 4.23e-10 | 4.91e-08 | yes |
| time a nested PKPD's response is below 16 in 72 h | `processing.TBELOW` | `h` | 30 | 41.0 | 2.57e-07 | 1.42e-07 | 7.11e-08 | 3.16e-07 | yes |
| AUC over the 24 h after the first lagged administration | `processing.AUC24L` | `mg.h/L` | 30 | 86.2 | 8.13e-12 | 7.02e-12 | 5.45e-10 | 3.42e-08 | yes |
<!-- generated:processed-oracle:end -->

The derivatives at higher orders are held by `crates/mantra-engine/tests/processed_derivatives.rs`
(`just check-heavy`): every differentiable metric (peak and its time, integral, average, value and
slope at a time, crossing times, time above a threshold, excess integral, change from a trajectory
reference) on an oral model whose peak and crossings move with both random effects, the gradient
against a difference of the values, the Hessian against a difference of the gradients, and the
third and fourth orders against differences of the order below.

**Independence, agreement and threads.** The windowed AUC is also written with no processed value
at all: a monolith that integrates the concentration as an ordinary state while `time_since` the
first dose is under 24 h (#303 clocks) and reads it from 24 h on. The processed Cmax is compared
with a `mantra metrics` report of the same window on the flattened model's concentration
endpoint: one algorithm computes both.

<!-- generated:processed-checks:begin -->
| check | result |
|---|---:|
| windowed AUC against the clock-written monolith: population objective, relative gap | 1.19e-10 |
| the same: largest per-subject conditional NLL relative gap | 5.39e-09 |
| processed Cmax against a `mantra metrics` report of the same window, largest relative gap over 30 subjects | 3.56e-16 |
<!-- generated:processed-checks:end -->

![The control: the v1alpha1 cumulative AUC and the v1alpha2 windowed AUC on the same doses](assets/processed_control.png)

**The control.** The `v1alpha1` `integral` is cumulative from the state start, so on repeated doses
the exposure the response reads keeps growing; the windowed value is bounded. `v1alpha1` documents
are still read with that meaning, flattening to the package they always did.

![Every subject's processed value and its derivative](assets/processed_values.png)

What is refused is section 3's error matrix (`v1alpha2` cumulative integrals, units, windows,
anchors, estimands, nonnumeric metrics, unguarded reads, duplicates and reference dependency
cycles), and `crates/mantra-engine/tests/processed_values.rs` per subject: a missing or ambiguous
anchor, a value read at a record before its window closes, a metric with no value (no crossing), a
steady state not reached, rolling windows that overlap, and a window edge that moves with a
model-supplied dose lag onto a record. A window whose edges move with the lag is itself evaluated:
the same file checks its values and lag derivatives against closed forms, and
`processed_derivatives.rs` checks its derivatives at every order against finite differences.

## History

- Issue #34 investigation (first sequential run, `623aeeb3`; hand measurements, no report): the exact Newton step of a PPP&D fit delivered its predicted `1e-8` while a warm-started base sat `3e-7` below a fresh evaluation of the same point; a replay solve stepping across the interpolated series' kinks moved the objective by about `5e-5` at `rtol = 1e-8`, and at `rtol = 1e-10` the stalled fits converged in four iterations; superseded by the trust-region resolution stop and the smooth-series stops, whose effect is the convergence table above.
- Before e833e16e (2026-10-15, issue #139): on the integrator, a `weibull_ph_right_censored` subject's mode pushed clearance up about fifty-fold and the Laplace objective of its lowered form differed from the closed form's by `0.00127`; superseded by the matrix-exponential execution of every lowered package (the current gap is in the table of section 2); see git history at e833e16e.
