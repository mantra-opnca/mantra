# Execution contract

How MANTRA computes a result, as opposed to what it computes: which threads run the work, how
many subjects share a kernel pass, the order sums are taken in, and the boundary a device backend
would implement. This is the close-out of issue #17 and the hand-off to issues #88 and #58.

Nothing here runs on a device and nothing depends on one. Every statement below is about code
that runs on a CPU today, and each says where it is tested. The measurements are in
[`validation/execution/README.md`](../validation/execution/README.md); section numbers refer to
that file.

Execution is runtime policy. None of it is in a model package, a model hash, a data binding or
an analysis request, and changing any of it never changes which model is being fitted.

## 1. The layers

| Layer | What it decides | Where | Changes a result? |
|---|---|---|---|
| Regions and axes | which threads run a map over subjects, groups, replicates, draws, points, candidates or a sampler's chains | `mantra-exec`: `scope`, `map`, `try_map`, `map_outer` | never |
| Prepared population | what is computed once per run instead of once per pass | `mantra-engine::prepared` | never |
| Lanes | how many subjects, quadrature nodes or mixture classes one kernel pass carries | `RuntimePolicy.lanes`, `mantra fit --lanes`; `mantra-engine::lane_passes` | never |
| Numerical mode | the order a population's contributions are summed in | `RuntimePolicy.execution`, `mantra fit --numerical-mode`; `mantra-exec::reduce` | the last bits, in the relaxed mode only |
| Joint pass | the coordinate a subject's third- or fourth-order joint derivative is carried in | `RuntimePolicy.execution.joint_pass`, `mantra fit --joint-pass`; `mantra-engine::factored_joint` | to rounding, in the factored pass only, which `mantra fit` takes by default where it covers the plan (section "The factored joint pass") |
| ODE gradient | how a fixed-effects fit's gradient of an integrated `generic_ode` is taken: forward sensitivities, or one backward solve per subject | `RuntimePolicy.execution.ode_gradient`, `--ode-gradient`; `mantra-information::checkpointed_adjoint` | to the solver's tolerance, under `checkpointed_adjoint` only (section "The checkpointed adjoint gradient") |
| ODE gradient, random effects | whether the `LaplaceContinuous` gradient through an integrated `generic_ode` carries every parameter forward, or takes one backward sweep per subject | `--ode-gradient contracted_adjoint`; `mantra-engine::contracted_adjoint` | to rounding on the same stepper (section "The contracted adjoint gradient") |
| ODE linear solver | how an implicit `generic_ode` solve factors its Newton iterations' Jacobian: dense LU, or sparse LU over the detected pattern | `RuntimePolicy.generic_ode_solver.linear_solver`, `--generic-ode-linear-solver`; `mantra-engine::ode` (`OdeAlgebra`) | to the solver's tolerance, under `sparse` or an `auto` that chose it (section "The sparse linear solver") |
| Batch boundary | what a backend other than this process is handed, and what it must hand back | `mantra-exec::backend` | by a declared tolerance, for a backend that declares one |

`mantra-exec` is the only crate that depends on rayon (`just check` enforces it), so a parallel
loop that is not one of its functions does not compile.

## 2. Numerical modes

`RuntimePolicy.execution.numerical_mode` is `strict` (the default) or `relaxed`.

A population prior (issue #202) belongs to no subject: it is folded once, after the subject
reduction, its factors summed left to right in the document's order, in either mode; it is
computed in closed form and carries no evaluation noise, so a stop at the objective's resolution
reads the likelihood's part.

**Strict.** Every sum is a left fold in canonical index order, with no fused multiply-add and no
reassociation. Two strict results of the same request are the same bits at every thread count
and every lane count. The invariance gate (`just execution-invariance`, section 1) holds 349
command-line cases to the bits of an earlier build.

**Relaxed.** The sums over subjects that make up the population objective and its exact
derivatives are taken as a fixed pairwise tree: adjacent pairs, level by level, an unpaired last
term carried up unchanged. The terms and their order are the strict fold's. Everything inside
one subject is computed exactly as in the strict mode, so the per-subject terms of the two modes
are the same bits and only their sum differs.

- A relaxed result is the same bits at every thread count and lane count. The tree's shape
  depends on the number of terms and on nothing else.
- A relaxed result is not the strict result's bits. It agrees with it to the tolerance in
  section 2.2.
- Relaxed is opt-in and named. A fit under it records
  `"execution": {"numerical_mode": "relaxed", "reduction": "pairwise_tree"}` in its result; a
  strict fit records nothing, so its result is the bytes it was before the mode existed.

The tree is the association a sum has when the reduction is itself run in parallel, on threads or
on a device. That is why the mode exists: it is the declared tolerance contract a backend that
reduces on its own side is held to. On this CPU it costs and gains no time that was measurable,
since the sum is a small part of the work, and it is closer to the exactly rounded sum
(section 13).

### 2.1 Which sums take the declared order

One function sums them all: `mantra_exec::reduce::Accumulator`, handed
`policy.execution.reduction()`. On a single-level population (`LaplaceContinuous` or
`AdaptiveGaussHermiteContinuous`, with or without a `population_mixture`):

| Quantity | Function | Sum over |
|---|---|---|
| objective value | `evaluate_population*` (both the fail-fast and the failure-capturing path), `evaluate_population_with_approximation*` | subjects |
| gradient and Hessian, dense closure | `population_laplace_nll_implicit_function_theorem_closure*`, `population_conditional_nll_implicit_function_theorem_closure` | subjects |
| gradient, adjoint | `population_laplace_nll_implicit_adjoint_gradient*` (gradient, stop-gradient and mode correction) | subjects |
| observed Hessian report | `population_observed_hessian_decomposition` | subjects |
| Hessian-vector product and its log-determinant trace | `PopulationLaplaceHessianVectorOperator::apply*` | subjects |
| quadrature closure: objective, gradient, Hessian | `population_agq_nll_*` | subjects |
| mixture closure: gradient, Hessian, weight gradient, weight Hessian, weight-parameter cross block, each class's share and expected count | `population_mixture_*_closure*`, the gradient-only forms | subjects |
| mixture Hessian-vector product and weight block | `PopulationMixtureLaplaceHessianVectorOperator` | subjects |
| the objective over the subjects two evaluations share, on which a step is judged when either has failed subjects | `FitRunContext::accepts`, `common_subject_objectives`, `reduction_on_surviving_subjects` | subjects |
| the objective's decomposition: each endpoint's data term and each shared term (issue #225) | `objective_decomposition::attach_population_decomposition`, after every single-level population evaluation | subjects |

A subject that failed and was captured is not a term: the tree is over the subjects that
evaluated, in canonical order.

### 2.2 The tolerance

Measured in section 13 on cohorts of 300, 1,000 and 10,000 subjects and on twenty fits, each
beside a control: the strict fit again from a start moved by four units in the last place of one
coordinate.

<!-- tolerance:begin -->
- **At fixed parameters** the relaxed objective, gradient and Hessian are within `1e-12` of the strict ones, relative to the largest entry of each. Measured: at most `6.2e-15` over cohorts of 300, 1,000 and 10,000 subjects.
- **Two fits that converge end at the same objective** to `1e-6` (absolute, in units of the objective). Measured: at most `1.0e-8` over the 15 of 20 audited fits that converge. None converges in one mode and not in the other.
- **A relaxed fit's estimates are as far from the strict fit's as rounding puts them, and no farther.** The reference is the strict fit again from a start whose first coordinate is moved by four units in its last place: a relaxed fit is held to 10 times that fit's distance from the strict one, or `1e-10`. Measured: on 16 of 20 fits the relaxed estimates are within `4.1e-12` of the strict ones, relative to each estimate; on the other 4, which are fits the moved start also sends elsewhere, between `2.2e-4` and `1.2e0`.
- **A relaxed result is the same bits at every thread count and lane count**: the sweep and the fits fail otherwise.

`validation/scripts/execution_evidence.py` fails if a measurement is outside any of these.
<!-- tolerance:end -->

What the third line means for a user: a fit whose path is sensitive to rounding ends somewhere
else under the relaxed mode, exactly as it does from a start moved in its last bits. In the
audit those are four mixture fits on ten subjects. A relaxed fit there is another run of the same
optimizer on the same objective, and nothing in the mode makes it a better or a worse one. A fit
whose path is stable is the same fit in both modes to rounding.

### 2.3 What is a left fold in both modes

These are not changed by the relaxed mode. Each is identical bits in strict and relaxed, and a
report computed under the relaxed mode says `pairwise_tree` only of the sums in 2.1.

| Sums | Examples | Why they are as they were |
|---|---|---|
| inside one subject | records of a likelihood, occasions, quadrature nodes (`OnlineLogSumExp`), mixture classes, members of a group's joint system | they are the unit's kernel, which the two modes share bit for bit |
| occasion- and group-structured populations | the occasion, group, group-chain and group-occasion objectives, closures and information blocks, and their objective decompositions (issue #225) | their evaluators take settings of their own, without the numerical mode; not extended |
| information matrices and fit metrics | the Fisher-weighted Jacobian (`expected_fim_eta_zero`, `conditional_gauss_newton*`), the Omega and residual expected-information blocks, score outer products, Monte Carlo score information | a metric steers a fit's path and not its optimum; several are public functions that take no runtime policy |
| the matrix-free information operators' products (issue #58) | `MatrixFreeWeightedJacobian::apply` over records, `MatrixFreeObservedHessian::apply` over subjects, both in `mantra-information::matrix_free` | one serial loop in canonical record or subject order, so no thread count enters; `--matrix-free-check` alone reads them and no fitter steps on one |
| the joint simultaneous optimizer's own merit, gradient and arrow system | `mantra-fit::joint_simultaneous` | not extended; its objective evaluations do take the declared order |
| statistics over replicates and draws | importance-sampling weights and resampling scans, Monte Carlo means and standard errors, simulation-estimation summaries, diagnostics | a prefix scan and a decision threshold are sequential by definition; the rest are not population objectives |
| decision and design losses | `mantra-design` | not population objectives |
| the weighted laws of a population reduction (issue #446) | the design-weighted information and divergence over templates, and the divergence's gradient, in `mantra-qsp`'s `reduction/population/` | a handful of declared design templates in the declaration's order, not a population's objective; each template's law is evaluated through the ordinary path |

`validation/execution/README.md`, section 13, lists these by file and function, so that
extending the mode is a matter of handing one more site the accumulator.

### 2.4 Tests

| Property | Test |
|---|---|
| The left fold is the loop it replaced and the tree is the tree as defined, for 0 to 131 terms | `mantra-exec`: `reduce::tests::a_left_fold_is_the_loop_it_replaces_and_a_tree_is_the_tree_as_defined` |
| Each sum in 2.1 is the tree (or fold) of the per-subject terms the function reports, bit for bit, on 7 and 8 subjects | `mantra-fit`: `tests/relaxed_reductions.rs` |
| A run in one mode opens no sum in the other order | the same file, through the execution counters |
| A relaxed result is the same at 1, 2 and 5 threads | the same file |
| A relaxed fit names its mode, ends where the strict fit ends, and a strict fit's result is unchanged | the same file, `a_relaxed_fit_names_its_mode_and_ends_where_the_strict_fit_does` |
| The tolerance of 2.2 holds on the audited cohorts and fits | `just execution-scaling`; the evidence script fails outside it |
| The sums a step is judged on take the declared order | `mantra-fit`: `tests::common_subject_sums` |
| No strict result moved | `just execution-invariance` |

## 3. The batch boundary

`mantra_exec::backend` is the boundary a backend other than this process implements. It follows
the "Required execution contract" of issue #88, clause by clause:

| Clause of #88 | How it is met | Held by |
|---|---|---|
| Typed operation, not a callback | a `BatchRequest` is an operation enum over borrowed slices of `f64`, with no closure, plan or pointer into host state | a test backend that is handed the request as bytes and nothing else (`a_backend_that_sees_only_bytes_...`) |
| Separate device plan | a request carries no model package and no hash; what a backend packs or caches is its own | by construction: `mantra-exec` cannot name a model type |
| Capability negotiation | `Capabilities` names backend, device and runtime and lists operations, reductions, precisions and maximum sizes; `refusal` returns the exact reason | `a_request_a_backend_does_not_cover_is_refused_or_handed_to_the_host_by_name` |
| Declared precision | a request names `Precision::F64` or `F32`; the host is `F64` only and refuses the other | the same test |
| Stable stochastic semantics | there is no random number generator on the boundary: draws are generated by the host under its seed map and arrive as data | by construction |
| Failure is data | every logical item gets an `ItemStatus`: accepted, not offered by the host, or rejected (not finite, or the backend's own failure). A rejected item is out of the reduction and in the count | `the_host_sums_the_accepted_items_...`, `importance_weights_keep_a_rejected_draw_in_the_count_...`, and an outcome that drops its rejected items is an error (`an_outcome_that_is_not_the_request_asked_for_is_an_error`) |
| Declared reductions | a request names its `ReductionOrder`; the outcome's provenance says which was taken and whether the backend repeats bits (`Bitwise`) or holds a tolerance (`Tolerance { relative }`) | the same tests |
| No silent fallback | a request outside a backend's capabilities is an error naming backend and reason, unless the caller passed `Fallback::Host`, and then the host's outcome carries the reason. A backend's own error is never answered by another backend | `a_request_a_backend_does_not_cover_...` |
| Independent oracle | the host is checked against sums written out in its tests; a backend is checked against the host | the tests above |

### 3.1 Operations

| Operation | Returns | What computes it today |
|---|---|---|
| `ColumnSum { width, values }` | the sum of the items, entry by entry | every sum of 2.1. `the_host_backend_reproduces_a_closure_from_its_subject_terms` hands a closure's per-subject terms to the host backend and gets the closure's gradient and Hessian back bit for bit, in both orders |
| `WeightedGram { width, values, weights }` | `sum_r w_r x_r x_r'`, each entry formed as `(w_r x_r[a]) x_r[b]` | the form of the Fisher-weighted Jacobian and of the score outer products. Those sites keep their own loops (2.3); the operation is tested against its definition only |
| `ImportanceWeights { log_weights }` | normalized weights and the effective sample size | `mantra_fit::normalize_log_weights`, which importance sampling (`mantra sir`) calls, makes this request of the host backend, as a left fold. It is the one request the workspace makes through the boundary |

The model-dependent operations of issue #88 (a complete-data log likelihood or score for many
draws of one subject) are **not** on the boundary. They need a model plan lowered to a typed
program, which is #88's first phase. Section 4 says what exists to lower.

### 3.2 What a backend must do to be accepted

1. Report `Capabilities` that are true. `dispatch` refuses what they do not cover.
2. Return one `ItemStatus` per logical item, in the request's order, and leave a rejected item
   out of the reduction.
3. Compute in the reduction and precision the request names, and say so in the provenance.
4. Declare `Bitwise` only if it returns the host's bits for every request it accepts. Otherwise
   declare a tolerance, relative to the largest entry of the host's outcome, and meet it.
5. Return an error, not numbers, when it fails as a whole.

## 4. What a device backend is handed, by kernel

| Kernel | Lane form on the CPU | State for a device | What a backend would have to provide |
|---|---|---|---|
| `one_compartment_linear` | yes: first-order pass up to twelve coordinates (issue #362), second-order pass up to nine, third and fourth order at any width | lowerable. One source for one lane and for several, bit for bit (section 10) | the lane loop over the prepared columns, with per-lane masks for dose records |
| `mammillary_linear`, central dosing and depots | yes, the first-order pass included | lowerable (section 10) | the same loop, and one spectral decomposition per parameter set |
| `one_compartment_michaelis_menten`, `one_compartment_zero_order_elimination` | yes, bolus doses, the first-order pass included | lowerable (section 10) | the same loop |
| `matrix_exponential` | yes: first-order and fourth-order passes; the second-order pass was measured slower in lanes | lowerable with masking: scaling depth and pivoting are decided per lane (section 11) | a matrix exponential whose squaring count and pivots are selected per lane |
| `mammillary_linear` past three peripherals (the matrix-exponential backend compilation infers, issue #92) | no: the scalar loop | lowerable with masking, as `matrix_exponential`'s step it reuses; not built | the `matrix_exponential` lane step with the mammillary read-out (`central / V`) and depot targets |
| `mammillary_linear` with an absorption model, `transit_absorption_linear` | no | needs a dose history per lane and series each lane ends for itself; not built | a per-lane history and per-lane series termination |
| `generic_ode` | the second-order pass at points of one subject (quadrature nodes), integrated, under `vern7_jet` or `tsit45_jet` with its recorded program (issue #437): each lane its own step size and acceptance, each lane the scalar loop's bits. No other pass | a lane loop over the points' states, rounds of one step attempt per lane (`explicit_flat::drive_lanes`); 88% to 98% of lane slots do work | a compiled lane program for the right-hand side and the stage combinations, with a per-lane accept mask. Section 12's gate (G5a) was closed for Rosenbrock, the only stepper that could then be lowered; the explicit pairs need no linear solve, and on the CPU the loop takes the points' time one by one (0.94x to 1.02x) |

A pass falls back to the per-subject function for the reasons listed in section 10's capability
table (series-backed covariates, doses resolved at execution, resets, occasion- and group-level
effects, a structurally read residual parameter). Each fall back is counted and returned to the
caller, so none is silent, and none can change a result.

The axes a backend can batch over, in the order the measurements favour them:

1. **Quadrature nodes or mixture classes of one subject.** One event schedule, so one stream's
   semantics; only the random effects differ by lane.
2. **Subjects of a length bucket**, at fixed random effects. The same number of lowered records
   covers 99% of the 300-subject study, where the same sequence of record kinds covers half
   (section 2).
3. **Draws of one subject**, for the stochastic and reference workloads of #88. Not built here:
   no production path has a draw axis inside a subject.

## 5. What this issue did not build

- **No device code**, by decision.
  Issue #88's Phase 1 spike has since run one hand-lowered kernel on a CUDA device, outside the
  workspace (`validation/accelerator_spike/`, tier X). It implements this section's batch
  boundary on the device: `ColumnSum` and `WeightedGram` are the host's `PairwiseTree` bit for
  bit, importance weights are within `1e-12`, a left fold and `f32` are refused by name. Still no
  production path dispatches to a device, and the boundary still carries no model-dependent
  operation; generating kernels from a plan is issue #425.
- **No model-dependent operation on the batch boundary.** The boundary carries reductions and
  importance weights. Lowering a kernel pass to a typed program is #88's.
- **Relaxed mode reaches the objective and its exact derivatives on single-level populations.**
  Everything in 2.3 is a left fold in both modes.
- **Relaxed mode is one reassociation.** Fused multiply-add in the lane carriers and vector
  transcendentals, which the plan for #17 listed, were not built: a full relaxed mode was judged
  a lot of surface for a small CPU gain, and folded into this contract with one measured
  sub-gate.
- **ODE lanes only at a subject's points, second order** (issue #437; gate G5a closed the
  Rosenbrock lowering): the first-order node passes, subjects as lanes and the dose-history
  kernels have no lane form.
- **Lanes are opt-in** (gate G3). They reach the Laplace, quadrature and mixture closures and,
  through the first-order lane pass of issue #362, the posterior sampler's gradient and the
  quadrature gradient's nodes (`validation/first_order_cost/`).

## 6. Reproducing

```sh
just check                           # the tests of sections 2.4 and 3
just execution-invariance 9a46f194   # no strict result moved (the baseline is BASELINE in validation/scripts/execution_invariance.py)
just execution-scaling               # the scaling sweep and both relaxed audits (idle machine)
```

## The general first-order path's cost (issue #341)

One subject's observation term and its first-order gradient (`mantra_engine::
observation_nll_joint_gradient`) is what a posterior sampler evaluates at every leapfrog step, and
every Laplace fitter's first-order work runs through it. It was allocation-bound. What #341 changed
does not change what it computes: every stage gives the same bits (`validation/first_order_cost/`).

- **A plan body keeps what its structure gives.** The data its expressions read, its residual
  parameter ids and the one-compartment kernel's individual-parameter tape are worked out once per
  body. A value-only update (`ExecutableModelPlan::with_free_population_values`) works them out on
  the body it starts from and carries them to the new one, since values never change them. Callers
  that need only the number of residual parameters read `residual_parameter_count()`, which
  copies nothing.
- **The first-order pass builds only first-order quantities.** A built-in family's record takes its
  gradient-only closed form (`record_nll_joint_gradient`), bit for bit the joint form's gradient; a
  custom likelihood still takes the joint pass. Each endpoint's residual is resolved once per
  subject, and each record keeps the kernel's own joint gradient vector
  (`KernelDispatch::simulate_subject_with_joint_gradients_probing`).
- **The one-compartment kernel's individual parameters run on slots** (`mantra-model`'s
  `individual_tape.rs`). They are lowered by the `generic_ode` tape's lowering and run on its
  executor, with only the tape's leaves seeded, by index. Where the lowering refuses a node or a
  leaf cannot be seeded, the tree-walk runs; the slot path is held to the tree-walk's bits on every
  one-compartment package.
- **Inline derivative storage was measured and parked.** It cut allocations but was slower than
  `Vec` on macOS's allocator at every inline capacity tried. The patches are in
  `validation/first_order_cost/experiments/`.

`crates/mantra-fit/tests/first_order_allocations.rs` (in `just check`) counts the heap allocations
of one sampler gradient on the calibration posterior and fails above the recorded count.

## Kernel programs (issue #425)

A method that evaluates one subject under one plan at many latent vectors (an importance sample, a
quadrature grid) paid, at every vector, for work that does not depend on the vector: lowering the
subject's events, building a row per record with its identity and data, and carrying the kernel's
state on the heap. A kernel program (`mantra_engine::kernel_program`) does that work once per
subject. Like #341 and #362 it changes cost and never bits, and it is runtime machinery: nothing
of it is in a model package, a hash or a result.

- **One source.** A program runs `kernel_steps`' lane step at one lane over the subject's
  `StreamColumns`, on `FirstOrderFixed<N>` (width zero for the value pass) or `SecondOrderFixed<N>`,
  from the seeds the per-subject pass takes. A read-out is scored where it is made by
  `FirstOrderFrame::begin` or `SecondOrderJoint::begin`, the row-at-a-time form of the scoring the
  per-subject functions use (`FirstOrderFrame::score` and
  `SecondOrderJoint::compose_observation_term` are now loops over it). The value pass writes each
  prediction into the subject's rows and scores them with `observation_nll_for_plan_with_eta`.
- **Refused by name, counted.** `ProgramRefusal` names a plan or subject with no program: a kernel
  with no lane step (`generic_ode`, the dose-history kernels; the four stepped closed-form
  kernels and `matrix_exponential` have a program), a plan the per-subject function refuses or runs
  another way (occasion or group effects, lumped occasion effects, a free Omega cell read
  structurally), a structural `sigma`, a hidden chain, a stream the lane loop does not execute. A pass
  wider than the widest fixed-width carrier runs in its program over the heap carrier, as the
  per-subject function does at that width. The choice is made from the plan's and the stream's shape, never
  from a numerical failure. A point a program does not complete (a dose context, a faulted lane, a
  record it cannot score) is computed, or its error reported, by the per-subject function, and
  `Pass::in_program` says which ran.
- **What dispatches.** `kernel_program::SubjectValue` in importance-sampling draws, adaptive
  Gauss-Hermite nodes and the conditional sampler's sweeps (`ConditionalChain::sweep`, so SAEM's
  E-step and the Louis information); `FirstOrderProgram` in the posterior sampler's gradient
  (`mantra_information::subject_moving_joint_gradient_in_program`, each subject's program kept
  across a target's states, since it reads the plan's structure and the subject's records and no
  parameter value), where no lanes are asked for; `SubjectModeSensitivities` in every pass of a
  conditional-mode search (`evaluate_subject_from_one_start`, the observation term's gradient and
  Hessian), and `simulate_subject_with_sensitivities` for every first-order sensitivity read
  (diagnostics, the information operators, the prior-moment law, QSP's weighted residual cost).
  Each is the per-subject function bit for bit and error for error.
- **A gradient read alone takes the third-order closure.** A fitter that reads no closure
  curvature where it takes a gradient (`bfgs`, `lbfgs`, `euclidean`, `fisher`, `rbfgs`; natural
  gradient reads the diagonal curvature and declares it, `FitRunContext::reads_curvature_beside_gradient`)
  takes the `LaplaceContinuous` closure without the log-determinant curvature: the
  gradient-graded third-order jet in place of the fourth-order one (`mantra-fit`'s
  `derivatives::GradientUse`). The gradient reads only slots both jets compute by the same
  arithmetic, so it is the exact closure's bit for bit (`gradient_alone_is_the_closure_gradient_to_the_bit`,
  every fixture). A numerically integrated plan keeps the fourth-order pass under the default
  higher-order stepper, `bdf`, whose error norm is taken over the widened state, derivative slots
  included, so a narrower jet takes other steps and its gradient moves at the solver's tolerance
  (`4.6e-9` relative on the Michaelis-Menten `generic_ode` fixture; issue #435). Under a declared
  `rodas4_jet`, `tsit45_jet` (issue #434) or `vern7_jet` (issue #437) higher-order stepper, each of which steps on the value
  alone, the two jets take the same steps and the integrated plan takes the third-order closure
  too, bit for bit (the same test, both backends); on `mm_oral_ode` `rodas4_jet` costs 8x to 10x
  `bdf` at higher order, so it is no speedup there. A gradient-only optimizer on an integrated plan reaches the closure only when
  it is declared (`--laplace-gradient-backend full-implicit-closure`): `Auto` gives it the implicit
  adjoint, which on `mm_oral_ode` (`lbfgs`, one thread) took 3.3 s against 7.9 s for the
  fourth-order closure and 3.9 s for a third-order one under `bdf` with a value-only error norm
  (bits moved), so no norm was changed (#435). The
  narrower closure's Hessian is not the exact one and never enters the closure cache. On the six
  FeRx cases an `lbfgs` fit is the same fit, from 1.1x (the bolus) to 3.2x (`two_cpt_iv`) faster;
  `mm_oral_ode`, integrated, is unchanged.
- **The value path's individual parameters run on slots** for the one-compartment kernel
  (`IndividualTape::evaluate_values`), as the differentiated ones have since #341, under the same
  bit test.

`validation/kernel_program/` is the evidence; `crates/mantra-engine/tests/kernel_program.rs` holds
every package of the repository to the per-subject functions' bits.

### Generated code for a step (issue #425)

The same issue asks whether native code generated at run time should replace the fused pass. It
was built and holds the engine's bits. For the first- and second-order closed-form passes it is
slower than the fused pass, so nothing dispatches to it there; the fourth- and third-order steps
and the `generic_ode` tapes, which the fused pass does not reach, run compiled in the `mantra`
binary (below, "In the binary"). What exists:

- **A recording** (`mantra_model::lanes::recorded`): a `LaneScalar` that carries a value and
  writes the operations performed on it as a flat `ScalarProgram`, a host branch becoming a
  guard. The engine's one-compartment step recorded on a fixed carrier is its scalar program at
  that derivative order (`kernel_program::step_program`): one arm of the step, guarded, never
  another arm's numbers.
- **Staging** (`kernel_program::staging`): a program split into the operations that read only
  the inputs named early (the rates and the interval, so every exponential) and the rest. Every
  operation runs once on the operands it had, so the pair gives the program's bits and stops
  where it stops. The early half is run once per interval: the reuse `GapMemo` does by hand.
- **A back end** behind `kernel_program::compiled::ProgramBackend`: the interpreter in this
  crate, or `mantra-kernel-jit`'s `Cranelift`, which emits one instruction per operation in the
  program's order and calls `mantra_types::math` for `exp` and `ln`. Cranelift neither fuses nor
  reassociates.
- **A driver** (`CompiledSteps`, `with_compiled_steps` on each program): a one-compartment step
  is run by the compiled arm that holds it, and by the engine's step where none does yet, which
  then compiles that arm. Which steps ran compiled depends on what other threads met first; no
  result does, because both routes give the same bits. The statistics a `CompiledSteps` keeps are
  counts of work and never part of a result.
- **Every arm at once** (`recorded::record_all_arms`, `OneCompartmentStep::record_all_arms`,
  `CompiledSteps::every_arm`): a recording that answers a decision on the inputs as lanes that
  disagree do, so the lane source computes both sides and selects. One program per step shape
  with no guard, which no step leaves: the form for a back end that cannot hand a step back
  part way through a batch. It holds the same bits on every package and, on the CPU, costs the
  series arm on every step (1.5 to 6 times a one-arm compiled step in development timings), so
  it is not what a CPU pass should run.

`mantra-kernel-jit` is the one crate with a code generator among its dependencies. No crate the
supported library surface reaches depends on it, nor does `mantra-cli`'s library or the R
package; only the `mantra` binary links it, through `mantra-cli`'s default `kernel-jit` feature.
`just check` holds that (`validation/scripts/check_optional_backends.py`). It is the
back end for a program that is not known when MANTRA is compiled, a `generic_ode` right-hand side
first; for the closed-form kernels the fused pass is the answer.

A `generic_ode` tape is that case, and it is recorded the same way:

- **The tape's program** (`ExecutableModelPlan::ode_tape_record`): the tape's own walk run over
  recorded numbers at a carrier width, so every operation and derivative rule is the walk's. A
  function with no instruction of its own is a call of the engine's function (`ScalarOp::Host`),
  and every decision the walk takes on a value (a `select`, a power's case, a binary scale, a
  domain) is a guard, a host test where the walk's test is one (`ScalarOp::HostTest`). A `min`, `max`
  or `relu` is not a guard, and neither is a `select` whose arms are arithmetic with a finite value
  where it is recorded: both arms are computed and one selected (issue #448: a network of
  rectifiers has a pattern of active units per region of its inputs, and a guard on each made each
  pattern a program). A program is one path through the tape, never another path's numbers.
- **Inside a solve** (`kernel_program::tape_program::TapePrograms`): work run in one takes each
  tape evaluation of its solves from a program recorded at the first point met, up to eight
  paths per tape and width, and from the walk wherever no program's guards hold. One thread
  records at a time for a tape, width and order; another that meets a new path meanwhile walks and
  looks again at its next evaluation, so a path is recorded once and copies of one never take the
  places of the others. It is task
  context, as a recording of the execution layer is, so it reaches the workers its work fans out
  to and nothing else. A tape with a `sin`, `cos` or `tan` is left to the walk by name: the heap
  carrier may round that pair differently from the carrier recorded.
- **The leaves as slices.** The value-only and run solves hold the tape's leaves by index
  (`IndexedLeaves`, as the sensitivity solve has since #411) with or without a program.

- **Second order.** A mode search's second-order solve takes its tape from a program recorded on
  `RecordedSecondOrderTapeJet<N>` (`ode_tape_record_second_order`, up to width eight), inside the
  same `TapePrograms`.
- **Third and fourth order** (`kernel_program::higher_order_tapes`): the Laplace closure's joint
  pass records the walk on `RecordedHigherOrderTapeJet` (`ode_tape_record_higher_order`), keyed by
  the tape, its leaves' shapes and the thread's literal shapes, and compiles it on one background
  thread that a solve never waits for, as the higher-order steps do. The widened solvers, the
  explicit jet steppers and `rodas4_jet` (the stepper of every `network_forward` gradient that
  names no jet stepper) all ask for it. A tape with a trigonometric function is walked, and so is
  a solve under a smooth covariate; both are counted by name (`higher_order_tapes::declined`).
- **Network calls at third and fourth order.** A network's weights are theta-typed coordinates,
  and one formula per entry would grow with their square. Every carrier operation computes the
  entries of all such coordinates by one formula, so the walk is recorded over one
  representative coordinate, or two where the carrier keeps slots of a pair
  (`ode_tape_record_looped`, `mantra-model`'s `tape_loops.rs`), and folded into straight blocks,
  a loop over the coordinates and a loop over their pairs (`lanes::looped`). Each entry is still
  computed by its own operations on its own operands, so the bits are the walk's; the code no
  longer grows with the weights except in the network's own sweeps. On theta-linear third-order
  carriers the walk evaluates a call in one fused step (`network_fusion`) and on every other it
  walks the call's operations: the recording takes the one the solve takes, from the same source,
  and the program's key holds which (`TapeWalk`). A shared weight's coordinate, which the fused
  step moves twice, has a loop of its own. What does not fold is refused by name: a decision over
  every coordinate that is no conjunction, and a dense constant beside graded leaves (a caller
  that installs no literal shapes).
- **Sizes.** A program past `MAX_OPERATIONS` (2^18; `MAX_LOOPED_OPERATIONS`, 2^22, for one with
  loops) closes its key and is walked; `MANTRA_KERNEL_JIT_MAX_OPERATIONS` sets another cap. With
  two random effects that is about 40,000 weights for a fused gradient and about 4,000 for the
  fourth-order pass of a fit's default uncertainty, which walks the call with the weights held.
  A body longer than `BLOCK_OPERATIONS` is compiled in parts, because register allocation takes
  more than linear time; the parts of one iteration run before the next iteration starts, so what
  they hand over takes one place for all iterations. A program without loops is cut at the same
  length, into functions run in turn; its values pass through a workspace whose places are reused.

Compiled tapes hold the walk's bits on every `generic_ode` package of the repository and are
faster in every solve that evaluates one (about 1.7x at the value and 1.25x at the first-order
gradient over those packages); the interpreted program is slower at first order.
`validation/kernel_program/README.md` ("`generic_ode` tapes") is the evidence, and
`mantra-kernel-jit`'s `tape_solves`, `higher_order_steps` and `higher_order_tapes` tests hold every
order to the walk's bits.

### In the binary (issue #425)

The `mantra` binary (feature `kernel-jit`, on by default in `mantra-cli`) installs Cranelift for
the higher-order closed-form steps and the higher-order tapes, and runs every command inside a
`TapePrograms` for the first- and second-order tapes, so a user runs compiled code wherever it
holds the engine's bits without asking for it. Which calls ran compiled depends on timing; no
result does. `MANTRA_KERNEL_JIT=off` runs the engine's own code alone and `MANTRA_KERNEL_JIT=stats`
prints on stderr at exit what ran compiled, and each higher-order tape that was walked with why.
`mantra-api` and the R package never link the code
generator (`check_optional_backends.py`).

### On a CUDA device (issues #425, #88)

`mantra --device cuda` computes a run's batches of `generic_ode` solves, value-only and
second-order, of a closed form's whole items (every closed-form kernel but transit absorption),
and of a `LaplaceContinuous` fit's mode searches and contracted gradients, on the machine's first CUDA device. It is runtime policy, like `--threads`: the output is the same bytes.
`off` is the default.

- **What takes it.** `simulate`, `sir`, `fit` with `importance-sampling`, `importance-em`, `npag`,
  `saem`, `variational`, `metropolis-gibbs`, `nuts` (its gradients, by the declared checkpointed
  adjoint; below), `lbfgs`, `bfgs`, `rbfgs`, `rtr`, `natural-gradient`, `fisher` or `euclidean` (a
  `LaplaceContinuous` fit; below), `gage`, `cma-es`, `multistart` or `ess`, `information --kind complete_data_louis`, and `qsp cohort`, `qsp surrogate-cohort`, `qsp simulate --vpop`, `qsp abc` (its proposals, drawn
  ahead in rounds, each on its own stream, and read in the particle's order), `qsp sensitivity` of
  a protocol output (not of a derived metric, and not a profile), and `qsp fit` with a population
  search of `WeightedResidualCost` (its candidates' scores; its local fits read derivatives and
  stay on the threads), `held-out-density` (each subject under each parameter draw), and `postre
  bank` (a surface bank's points, a draw bank's draws) and the `postre` methods on a draw bank (its
  redraws; not `--exact`, and not a method on a surface bank, which solves no model). `simulate --posterior-sample` is a simulation like any other.
  Any other command refuses the flag by name. So does a program without the back end (the R
  package, a build without `mantra-cli`'s `device-cuda` feature), a machine without a CUDA driver,
  device or NVRTC, and a plan with no batched form (below).
- **The seam** (`mantra_engine::ode_batch`). `batched` is the one entry a workload calls, with its
  items and the engine's own evaluation of one item. With no back end installed it is a parallel
  map. With one, each item's evaluation runs up to its first solve, which gives the lane's
  parameters and start. The back end solves every lane, and the evaluation runs again with its
  solves answered from the batch. An answer is taken only where the solve asked for is the one
  computed: the same tape, method, tolerances, times, inputs, start and leaves, bit for bit.
  Anything else is solved by the engine there and then. So everything but the solve (parameters,
  covariates, likelihood, failures) is the engine's, and no result depends on the back end.
- **Scored where it is solved** (issue #480). An item that is one `observation_nll_at_eta` needs no
  states back: its records are scored as the lane reaches them, in the engine's row order, and one
  number returns. This holds for additive, proportional, combined and lognormal residual error, a
  record censored from the left included (`GaussianLaw`, one source for the engine and the device), on a
  compartment or an output whose reads are recorded (`ode_batch::records`). The first item of each
  distinct set of records is evaluated by the engine too, and a set whose number differs in a bit is
  never scored there again; the report counts the sets, not the checking evaluations, whose number
  depends on what ran at once. Another likelihood, a residual scale with a random effect, and an
  aggregate record keep the route by states, counted with the reason. An item whose
  term is not a finite number is the engine's.
- **The solver** (`mantra-kernel-cuda`). The right-hand side is generated from the tape's recorded
  program, one path through its decisions at a time. A lane that meets a state no recorded path
  holds hands it back, the path is recorded, and the lane is solved again. The stepper is the engine's
  explicit pair written once by hand (`ode_drive.h`), with fused operations off and the elementary
  functions of `mantra_types::math` ported operation for operation (`math.h`).
- **Second-order solves (issue #480).** The Louis information's blocks and the EM M-step's
  passes are batched too, the first over the fixed and random effects and the second over the fixed
  effects the M-step's surrogate moves (`docs/saem.md`), at most 12 coordinates, with the step control on the values alone as
  the engine's has it. The second-order method must be named, `tsit45_jet` or `vern7_jet`: `saem`
  and `complete_data_louis` refuse any other, `auto` included, before any draw, and `importance-em`
  keeps its M-step on the threads. The chains of a sampler advance together, one proposal of each
  at a time: every chain reads its own streams in its own order, so no draw depends on the batch.
  `metropolis-gibbs` takes its chains a block at a time in step: the subjects' sweeps, then the
  subjects read again after a move of Omega or of the mu-referenced coefficients and at each
  proposal of the walk on the population coordinates, are batches over all the chains. The
  proposals of a residual parameter score predictions held on the host, with or without a device,
  where the observation term reads nothing else. With no device each chain is a task of its own.
- **Mode searches of many points (issues #480, #485).** `evaluate_populations_together` evaluates a
  population at many parameter points with every (point, subject) search advanced a pass at a time:
  a round's trials are one value batch and its curvatures one second-order batch. The search is the
  engine's own (`DampedNewtonSearch`), handed its passes instead of asking for them, so a point's
  values, failures, starts and stops are what it has alone
  (`crates/mantra-engine/tests/populations_together.rs`, over the example library). SIR's
  candidates, a surface bank's points and a generation of a population search go through it where a
  back end is installed; the searches' local fits stay on the threads. Both orders' methods must
  have a batched form. A search other than damped Newton, a population mixture, a hidden chain, an
  occasion or group structure, and an approximation other than `LaplaceContinuous` are refused by
  name. It has not been timed on a device yet.
- **Gradients by one backward pass (issue #484).** The checkpointed adjoint's items are batched too
  (`contracted_adjoint::batch`), for any number of parameters. The back end solves forward and keeps
  each accepted step's start, scores the records and sweeps back over the steps, all of it generated
  from the same walk as the engine's sweep. A subject whose scored records are observed or
  left-censored ones under the additive, proportional, combined or lognormal law is scored on the
  device, by the engine's own term and its slopes recorded; any other subject's predictions go to the host between the two passes, and it is
  counted with its reason. An endpoint under any other law sends every record of its model there. The kept
  steps stay on the device. Lanes that outgrow the room for them are run again by themselves with
  twice as much, and only where more than 5% of a batch outgrew it does the next one start with
  more. `variational` takes it,
  the plain bound under the `joint` schedule and the encoder's, with its closing draws as value
  solves. It needs `--ode-gradient checkpointed_adjoint` and a first-order method `tsit45_jet` or
  `vern7_jet`; another route or schedule is refused by name. `nuts` takes it under the same two
  declarations (issue #480): every leapfrog step's gradient is each subject's backward pass, and
  the chains, which run side by side, hand their subjects to the device together
  (`subject_gradient::SharedGradients`: whoever finds the device free takes everything asked so
  far). Which chains share a batch depends on arrival, and no number does: a lane's gradient is
  its own whatever shares its batch, so the draws are the same bytes as the same route on the
  threads at any thread count (`tests/host_gradient.rs`), and the counts of the report are the
  same. The route is declared and named in the result, with or without a device, because it
  agrees with the forward sensitivities to the solver's tolerance and not to the bit; a `nuts`
  run that asks for a device without it is refused before any draw. On an RTX 4070 SUPER the
  card passed the same route on 20 threads at about 400 subjects (4 chains) and was 1.6 times as
  fast at 1,536, the same bytes at every size; on that ten-coordinate model the forward route on
  the threads was still ahead, and on a 125-weight network the card was behind the same route on
  the threads at every size tried, 100 s against 33 s at 1,024 subjects
  (`docs/accelerator-followup/README.md`). Its times on three cards are below,
  and `tests/host_gradient.rs` holds its source, compiled as C, and whole runs to the engine's bytes.
  The engine's own gradient sweep carries one number since this issue, where it carried two and
  read the first (with or without a device). They are the same bits wherever every second derivative
  is finite. Where one overflows and the first derivative does not (`1 / x` at `1e-110`), the
  gradient was NaN and is now the finite one (`one_carrier_is_the_gradient_of_the_wider_sweep`).
- **Limits.** The value-only method must be `tsit45_jet` or `vern7_jet`: the default `bdf` is
  refused by name. So are delays, algebraic states, transit dosing, model events, processed values
  and the affine split. A covariate that steps within a subject is part of its schedule. A subject
  with a covariate interpolated smoothly, or whose doses depend on its parameters, is evaluated by
  the engine, as is an item that runs out of steps. Every such item is counted
  with its reason on stderr at the end of the run.
  A simulation with occasion-level random effects makes no batch and is refused by name too
  (issue #480: it used to run on the threads and end with "0 of 0 items solved on the device").
- **Why the refusals stay** (issue #480). Each is a case the device has no form of with the
  engine's bits, and none was built:
  - *Functions.* None is refused. A device function is the engine's own algorithm generated as
    source, at value and first order: `sin`, `cos`, `sqrt`, `abs`, `log1p`, `erf`, `ln_ndtr`,
    `expm1`, `tanh`, `softplus`, `expit`, and since this issue `asin`, `atan` (the pinned `libm`'s),
    `lgamma`, `digamma` and `trigamma` (the Lanczos form and the shifted asymptotic series of
    `mantra-model`'s `special_functions.rs`), beside the arithmetic. `tests/host_bits.rs` holds
    each to the engine's bits at 60,000 points and fails where one has no form;
    `a_right_hand_side_of_the_inverse_and_gamma_functions_is_the_same_bytes` holds a simulation
    whose right-hand side reads the five.
  - *Solves whose schedule is not fixed before the launch.* A lane is one subject's solve over stops
    known when the batch is built. Model-triggered events move their stops with the state, a delay
    reads the state's history, an algebraic state needs a nonlinear solve inside every stage, and
    transit dosing and the affine split are other steppers. Each would be a second integrator loop
    on the device, held to the engine's bytes separately.
  - *Items the engine keeps one at a time.* A covariate interpolated smoothly within a subject and
    a dose that depends on the item's parameters change the lane's inputs along the solve; such
    items run on the threads and are counted with their reason.
  - *Plans with no stepper solve.* A closed-form component, and a linear `generic_ode` executed by
    the matrix exponential, make no solve to batch. Each has a device form of its whole item
    (below) except transit absorption, whose kernel is a sum of series over a subject's past doses
    and not a step from one event to the next; it is refused by name and is issue #504.
  - *Model-integrated-evidence bioequivalence.* `mie-be` and `design-mie-be` take no device: their
    plans have occasion effects and their items are derived metrics of paired scenarios, neither
    of which has a device form (issue #505).

  Over the example library's 49 models (`simulate --device cuda`, four replicates, an RTX 4070
  SUPER; `docs/accelerator-followup/data/library-4070.jsonl`, taken before closed forms had a
  device form, so its 16 closed forms are counted as they stood then): 12 run wholly on the device; 16 are
  closed forms and were refused by name; 11 make no stepper solve; 3 have doses that depend on the
  item and 2 a smoothly varying covariate (all on the threads, counted); 1 has model events and 1
  is a FREM model, which `simulate` refused then, with or without a device; 1 has occasion effects (refused by
  name since this issue); 1 is solved on the device for 5 of its 120 items, the rest stopping at a
  time that is not the schedule's; and 1 is stiff and runs out of steps on the processor too
  (issue #483).
- **More than one card.** One run uses the first device it is shown. Several runs on several
  cards, one each by `CUDA_VISIBLE_DEVICES`, were run on a machine with two A100s
  (`docs/accelerator-followup/data/two-cards-a100.jsonl`): two Laplace fits at once, one on each
  card, each the bytes of its run on the threads, and at 1,000 subjects no slower than one alone.
  One run does not split its batches over several cards.
- **Whole items of a closed form** (`mantra_engine::value_batch`, `ode_batch/terms.rs`, issue
  #480). For a closed form the device computes an item whole: random effects go in and one number
  comes out, or a simulation's predictions. A population's records are uploaded once, and
  parameter values, covariates and residual scales are inputs, so another parameter set needs no
  new program. The kernels are the one-compartment form, the mammillary forms of any number of
  peripheral compartments, Michaelis-Menten and zero-order elimination, each the engine's own step recorded once and run along the item's
  schedule (`kernel_program/stepped.rs`), and the matrix exponential of a linear `generic_ode`,
  an arm of the device's program for each path the engine's kernel takes. It covers additive,
  proportional, combined or lognormal residual error, left censoring included. The commands whose
  items are observation terms take it through `ode_batch::batched_terms`: `importance-sampling`,
  `importance-em`, `npag`, `saem`'s and `metropolis-gibbs`' sweeps and Gibbs' population blocks,
  `complete_data_louis`' draws, `held-out-density` and a draw bank. Each item's evaluation runs up
  to its observation term, which gives the effects it is asked at, the device answers every term,
  and the evaluation runs again with its term answered, so everything around the term is the
  engine's. The first number of each distinct set of records is held against the engine's, and a
  set that differs in a bit is the engine's from then on. `simulate` takes a closed form's
  predictions through `ode_batch::batched_predictions`: the residual draws and everything after
  the predictions are the engine's. A simulation's records on a declared time grid
  (`--sample-grid`) are the engine's, counted with that reason: the grid's times are not in the
  uploaded records. A closed form's derivative passes (SAEM's M-step, the Louis scores) have no
  batched form and run on the threads, counted by that name where a batch asks for them.
  Transit absorption is refused by name (`<kind> has no batched closed form`, issue #504), as is
  a closed form under `sir`, `variational`, a population search or `qsp`, whose items are
  neither. A subject with an aggregate record, or a covariate that varies in time, is the
  engine's with its reason, as is an item whose term is not a finite number.
  It is there so that a closed-form model can be run where an ODE model is, not because it is
  faster: on an RTX 4070 SUPER against 20 threads, importance sampling of a million items took
  0.96 s against 0.17 s at eight records a subject and 1.8 s against 2.1 s at 200, and a SAEM fit
  of 1,000 subjects 85 s against 49 s, each with the same bytes
  (`docs/accelerator-followup/README.md`).
- **A Laplace fit** (issue #480; `mantra-fit`'s `dispatch.rs`, `mantra-information`'s
  `population_conditional_nll_closure.rs`). `fit --optimizer lbfgs|bfgs|rbfgs|rtr --device cuda`
  under `--ode-gradient contracted_adjoint` runs a `LaplaceContinuous` fit's two costs at the back end:
  every evaluation's mode searches, a pass at a time (`evaluate_populations_together`, above), and
  every gradient's contracted pass, each subject a lane
  (`contracted_adjoint::batch::effects`; the device's `effects.rs` and `effects_drive.h`): the
  forward solve over the random effects, the score between the two passes on the host, and one
  backward sweep, for any number of random effects. A reset is swept too: forward, the lane
  restores the amounts the host supplies as jets; backward, where the plan declares state values
  the lane stops at the reset, the host adds the amounts' transpose to the leaves' cotangents in
  the engine's order and the lane goes on. The result is the bytes of the same fit on the threads
  (`a_laplace_fit_by_the_contracted_adjoint_is_the_same_bytes`,
  `a_restored_state_gives_the_contracted_pass_to_the_bit`). By `lbfgs` or `bfgs` a fit by the forward gradient is
  refused by name before anything runs, as is a plan whose searches or passes have no batched
  form; `rbfgs` and `rtr` by the forward gradient, which a population search's polish also
  reads, run with their mode searches at the back end alone. What has no device pass stays on the threads, the same bytes: `rbfgs`' metric, and `rtr`'s
  metric and its Hessian by tangents. `natural-gradient`, `fisher` and `euclidean` read the
  forward gradient alone, which has no batched form: at a back end their mode searches are its
  passes and their derivatives the threads'
  (`a_laplace_fit_by_the_forward_gradient_searches_its_modes_at_the_back_end`).
  `joint-simultaneous` searches no mode in its steps and refuses the device. A device pass for
  the metric, the Hessian and the forward gradient is not built (issue #480, open). It is a choice and not a saving below a few thousand subjects:
  on an RTX 4070 SUPER against 20 threads, five iterations took 38.5 s against 11.1 s at 300
  subjects, 54.6 against 37.1 at 1,000, 100.1 against 121.3 at 3,000 and 254.6 against 364.4 at
  9,000 (`docs/accelerator-followup/laplace-fits.md`).
- **Evidence.** `examples/gate.rs` compares the device with the engine bit for bit: elementary
  functions, closed-form steps, tapes, whole solves and whole items. On a machine without a device,
  `tests/host_ode.rs`, `tests/host_value.rs`, `tests/installed.rs` and `tests/installed_values.rs`
  (the closed form's commands) compile the same source as C and hold it, and each workload through
  it, to the engine's bytes.
- **Where a batch's time goes.** With the environment variable `MANTRA_BATCH_SPLIT` set, the binary
  prints on stderr the wall time of each part of its batches, the launches, and the bytes copied
  each way (`mantra_exec::split`). The device is waited for at the end of each part, so such a run
  is slower. Its results are the same bytes.
- **What a start costs.** Kernels are generated from the model and compiled at run time by the
  toolkit's NVRTC. The oldest one tried is 11.7; use NVRTC 12.9 or later. From that version on it
  keeps what it compiled in the driver's store, where an older one compiles its part again on every
  run. For a SAEM fit of a myelosuppression model (RTX 4070 SUPER, one run each) a start took about 30 s
  with an empty store under either version; with a filled one it took 17.7 s under 12.4 and 0.5 s
  under 12.9. The store must be writable and outlive the run: `~/.nv/ComputeCache` on Linux, or the
  folder `CUDA_CACHE_PATH` names. A container needs that folder mounted, and `CUDA_CACHE_DISABLE`
  unset. The driver must be one that supports the toolkit's version. The outcome record's
  `device.compiler` names the version used (`docs/cli-output.md`).
- **When it pays** (`validation/accelerator_g3/`, second recorded run, commit `62aa3ac2d`: one card, an
  RTX 4070 SUPER, against 20 threads of an i9-10850K, on Linux in WSL 2; the start and compilation left
  out; 82 cells, the same bytes in every one). Ratios are the host's time over the device's.
  - It ended at least twice as soon for importance sampling from 32,768 items (262,144 for the smallest
    model), 10.4 times at best; a held-out density from 8,192, 10.4 at best; a draw bank from 32,768 or
    262,144 by model, 9.0 at best; NPAG from 16,384; SAEM at 1,000 subjects (2.2) and 3,000 (3.2);
    Gibbs at 1,000 (3.4); a variational fit at 300 (2.2) and 3,000 (5.2), and with an encoder at 300
    (2.1); importance EM at 32 subjects where its M-step's method is named (2.25).
  - It ended later than the host for SAEM and Gibbs at 24 subjects (0.13 and 0.19); `gage`,
    `multistart` and `ess` under `LaplaceContinuous` at 100 subjects (0.63, 0.72, 0.60) and `cma-es` at
    300 (0.80); a surface bank at 32 (0.52); importance EM without its M-step's method (0.97); a small
    model's simulation at every size; a QSP cost search at every size; and the other QSP commands
    below their largest size. SAEM at 300 subjects was level.
  - It ended sooner but under twice for `cma-es` at 1,000 subjects (1.27), a surface bank at 256 (1.34),
    SIR (1.40 and 1.64), a posterior predictive simulation (1.98 at best), and the QSP cohorts, ABC and
    sensitivity designs at their largest (1.2 to 1.7).
  - Simulation lost ground against the first run, which was on Windows itself: the larger model at
    262,144 items went from 2.7 to 2.0. The loss is in the host's memory work around the solves. In one run
    with glibc kept from returning freed memory to the system (`MALLOC_TRIM_THRESHOLD_`,
    `MALLOC_MMAP_THRESHOLD_` and `MALLOC_TOP_PAD_` set high) the device's arm took 8.8 s instead of
    13.5 to 13.8. The page has the values, every cell, and what a faster card could change at most.
- **SAEM, Gibbs and `variational`, not a recorded study** (issue #480): short runs of one
  myelosuppression model, on two machines. The first is an RTX 4070 SUPER beside an i9 with 20
  threads. The second is a rented server: an A100 (SXM4, 80 GB) beside an EPYC 7763 limited to 27
  threads. A batch is only as large as the subjects times the chains (or draws), so the number of
  subjects decides. Seconds of the whole command, start included, under NVRTC 12.9 with the store of
  kernels filled; every case gave the same bytes with its card as without:

  | Run | Subjects | i9, 20 threads | RTX 4070 SUPER | EPYC 7763, 27 threads | A100 |
  |---|---:|---:|---:|---:|---:|
  | `saem`, 2 chains | 24 | 1.6 | 12.8 | 1.1 | 11.0 |
  | `saem`, 2 chains | 100 | 4.7 | 15.2 | not run | not run |
  | `saem`, 2 chains | 300 | 13.9 | 18.0 | 6.8 | 16.1 |
  | `saem`, 2 chains | 1,000 | 49.2 | 27.1 | 21.8 | 22.8 |
  | `saem`, 2 chains | 3,000 | 170.3 | 53.0 | 69.4 | 35.5 |
  | `metropolis-gibbs`, 4 chains, before the batching below | 300 | 31.8 | 24.3 | 17.3 | 14.8 |
  | `metropolis-gibbs`, 4 chains, before the batching below | 1,000 | 108.2 | 76.7 | 56.5 | 35.8 |
  | `metropolis-gibbs`, 4 chains, before the batching below | 3,000 | not run | not run | 167.3 | 91.2 |
  | `metropolis-gibbs`, 4 chains, now | 300 | 25.6 | 17.4 | not run | not run |
  | `metropolis-gibbs`, 4 chains, now | 1,000 | 94.5 | 30.9 | not run | not run |
  | `metropolis-gibbs`, 4 chains, now | 3,000 | 285.3 | 63.7 | not run | not run |
  | `variational`, encoder, 4 draws | 300 | 63.0 | 30.9 | 24.4 | 14.8 |
  | `variational`, 4 draws | 3,000 | 199.5 | 35.4 | 74.9 | 21.7 |

  One to three runs a cell, the fastest or the median: a difference of a few percent says nothing.
  A third machine, a rented and shared server, had an H100 (80 GB) beside a Xeon Platinum 8470
  limited to 22 threads. At 3,000 subjects, processor against card: `variational` 65 and 15.2 s
  (4.3 times as fast), `saem` 69 and 30.2 s (2.3 times), three runs a side; `metropolis-gibbs` 132 and
  73.9 s (1.8 times), one run a side and before the batching below. Its processor's times of the
  smaller jobs moved by up to 24% between runs and are left out.
  - SAEM at 1,000 subjects was 1.8 times as fast on the RTX 4070 SUPER as on the i9's 20 threads.
    On the A100 there was no gain at 1,000 against the EPYC's 27 threads, and 1.95 times at 3,000.
  - Gibbs now batches its blocks on the population coordinates over the chains, and scores its
    residual walks from held predictions, on the threads too. The RTX 4070 SUPER is 1.5, 3.1 and
    4.5 times as fast as the i9's 20 threads at 300, 1,000 and 3,000 subjects (commit `62aa3ac2d`;
    two runs a side, one at 3,000). Before, it was 1.4 times at 1,000.
  - Neither rented server has run the batched form. Before it, the A100 was 1.6 times as fast as the
    EPYC's 27 threads at 1,000 subjects, where it was solving for under 5 of the 36 s, and 1.8
    times at 3,000.
  - `variational` at 3,000 subjects was 5.6 times as fast on the RTX 4070 SUPER as on the i9's 20
    threads, and 3.4 times on the A100 as on the EPYC's 27 threads.
  - An older toolkit costs more at each start: under NVRTC 12.4 the RTX 4070 SUPER took 30.4, 32.9
    and 35.6 s for SAEM at 24, 100 and 300 subjects. An empty store cost the A100 26 s once.
- **Not in the recorded study: Louis, and long dosing records.** `complete_data_louis` takes a device for the same
  bytes. On the two example models of 24 subjects each, with two
  chains, every such run ended later with the device than without (a bit check, not a timing study).
  With 100 doses a subject, in exploratory runs (one an arm, an RTX 4070 SUPER against 20 threads of an
  i9-10850K), the whole command was faster on the card at 300 and 1,000 subjects: 1.2 and 2.5 times for
  SAEM, 2.2 and 2.8 for Louis, 2.9 and 5.3 for Gibbs, 4.7 and 6.6 for a variational fit. At 100
  subjects SAEM was slower there (0.41). The larger sets are 100 subjects copied. The rows are in
  [`docs/accelerator-followup/long-records.md`](accelerator-followup/long-records.md).

What is not built (Laplace fits, stiff models) and how to pick it up is in
[`docs/accelerator-followup/`](accelerator-followup/README.md).

`mantra-kernel-cuda` is the one crate that depends on a device runtime, under the same fence as
the code generator. NVIDIA devices only: nothing here is a portable device path.

## A `generic_ode` sensitivity solve's leaves (issue #411)

A forward-sensitivity segment solve (`ode.rs`'s `solve_ode_segment`) calls its right-hand-side,
Jacobian and sensitivity closures many times per step. Each call used to hand the tape its leaves
as id-keyed maps. A plan whose right-hand side reads the event time or a smooth-imputed covariate
also cloned the fixed map on every call, and such a plan takes its sensitivity products one
parameter at a time, because #256's batched columns do not apply to it. The leaves are now resolved
once per solve as slices in the tape's order (`IndexedLeaves`). A call writes the state, any
time-dependent leaf and the seeded tangents in place and walks the tape through
`ode_tape_forward_indexed`, which reads the same value from a slice as from a map, so no result
moves. A tape leaf the maps lack keeps the map path, which names it on each call, and so does the
sensitivity closure under transit dosing, whose forcing reads the maps.
`indexed_leaves_walk_the_maps_bits` holds the slices to the maps' bits, and
`validation/generic_ode_leaf_cost/` records the cost before and after.

## The factored joint pass (issue #434)

The Laplace closure reads each subject's conditional objective with its derivatives in the joint
coordinate `[fixed_log; residual_log; eta]`: third order under the gradient grading for a
gradient, fourth under the Hessian grading for `rtr`'s metric and the observed-information
uncertainty. The **direct** pass seeds the kernel's individual values in that
coordinate and carries every amount and every record's likelihood at its width. A record reads
the joint coordinate only through `u = [v; s]`, the kernel's `m` individual values and the `r`
residual parameters, so the **factored** pass (`RuntimePolicy.execution.joint_pass = factored`,
`--joint-pass factored`) runs the kernel over `v` as `m` coordinates of their own, scores and sums
the records over `u`, and takes the sum into the joint coordinate once per subject by Faà di
Bruno's formula (`HigherOrderDual::compose_through`, its sums over `u` staged so the cost is a few
carriers of the joint shape) with the joint jets of `v`, seeded as the direct pass seeds them, and
of `s`, seeded as `ConditionalJoint` seeds them. The kernels and likelihoods are their own code
over another coordinate; nothing is implemented twice. The kernel and the records' sums run on a
fixed-width jet (`mantra_model::HigherOrderFixed<M, P3, P4>`: `Copy`, on the stack, every slot's
operands fixed at compile time) up to eight values and records over eight coordinates, past that
on `HigherOrderDual`. The Laplace closure then reads the observation term's value, gradient and
Hessian at the mode from that pass, where the direct pass takes a second-order joint pass of its
own for them (`conditional_closure_in`, `AtJointPass::take_joint_derivative`).

- **Which one a fit takes.** `mantra fit` leaves the choice to the plan (`--joint-pass auto`, the
  default, issue #476): the factored pass where it covers the plan and the fit reads a joint pass,
  the direct pass elsewhere. The choice is made once, from the plan, the data and the request,
  before any evaluation (`mantra-fit`'s `joint_pass.rs`), and never from a numerical failure, a
  timing, a thread count or a lane count. A fit that took the factored pass names it in its
  result's `execution`; an uncertainty report made from it under `auto` takes the pass its fit
  named. `direct` and `factored` are taken as given: `direct` holds the bytes a fit had before
  `auto` was the default, and `factored` refuses an uncovered plan. The library's
  `ExecutionPolicy::default()` stays `direct`.
- **What it changes.** The value is the direct pass's bits. The derivatives are the same
  derivatives summed in another order: every entry of each order within `1e-11` of that order's
  largest entry plus `1e-10` of its own size, on every fixture of each admitted kernel at both
  orders (`factored_joint`'s
  `the_factored_pass_is_the_direct_pass_derivative_on_every_admitted_kernel`; measured at most
  `1.3e-14` of the largest entry on the FeRx cases). A fit under it is not the direct fit's bits,
  records `"execution": {"joint_pass": "factored", ...}` in its result, and is the same bits at
  every thread count. A direct fit records nothing, so its result is the bytes it was.
- **What it covers.** The one-compartment, mammillary, Michaelis-Menten and zero-order kernels
  over individual values, and a `generic_ode` on the matrix exponential through its **factored
  dynamics** (`mantra_model::factored_dynamics`, `ExecutableModelPlan::factored_dynamics`): the
  same model with each individual parameter its derivatives and observed outputs read defined as
  a leaf of its own, compiled once per plan body and kept across value writes, run under the
  subject's binding (`bound_as`). Its tape, affine proof, backend, event loop and read-out are the
  component's own, seeded at the individual values
  (`the_factored_pass_is_the_direct_pass_derivative_on_an_affine_generic_ode`, on
  `two_compartment_iv_bolus` and `warfarin_ode_laplace`). A `generic_ode` the integrator solves
  is covered under a higher-order method whose error test reads the state alone, so that both
  passes take the same steps and the value is the same bits: `tsit45_jet` (issue #434) and `vern7_jet` (issue #437), every
  entry within `1e-11` of its own size plus a tenth of its order's largest (measured `3.1e-13`)
  (`the_factored_pass_is_the_direct_pass_derivative_on_an_integrated_generic_ode_under_tsit45_jet`),
  and `rodas4_jet`, within `1e-9` (measured `1.7e-10`; the stage solves carry a sum's other order
  through every step)
  (`the_factored_pass_is_the_direct_pass_derivative_on_an_integrated_generic_ode_under_rodas4_jet`),
  both on the Michaelis-Menten fixture and `mm_oral_ode`.
  A plan whose records read the joint coordinate any other way is refused by name before any
  evaluation (`factored_joint::refusal`, `mantra-fit`'s dispatch and the population closures): a
  kernel that reads the plan's leaves (transit absorption, matrix-exponential), a `generic_ode`
  whose dynamics read a parameter, a random effect or a covariance cell directly, or that the
  rewrite does not reach (model events, clock switches, a transit input, a lowered component, a
  network's lowered definitions), a `generic_ode` the integrator solves under any higher-order
  method but `tsit45_jet`, `vern7_jet` and `rodas4_jet` (`bdf`, the default, and the other diffsol steppers solve the third-
  and fourth-order system augmented by every derivative it carries, under one error norm over
  every slot and one Newton test, so a pass over the individual values takes other steps: the
  value moved by `1.3e-7` on the Michaelis-Menten fixture and `1.6e-4` on `mm_oral_ode`), lumped
  occasion effects, a series-backed covariate, initial amounts or a
  dose read from the parameters, a structural read of a covariance cell or a residual parameter,
  a hidden chain, process noise, and a likelihood that reads the state. An explicit pass is never a
  fallback for the other.
- **Where it runs.** Every closure that takes the joint pass through `subject_axis` (the
  single-level Laplace closures and the adaptive Gauss-Hermite node passes), the implicit-adjoint
  gradient (`--laplace-gradient-backend implicit-adjoint`) and the Laplace Hessian-vector operator;
  a lane pass is the direct pass's, so under `--lanes` the factored pass runs each subject in turn.
  The adjoint gradient's population entries and the Hessian-vector operator refuse an uncovered
  plan by name as the closures do. A path that takes no joint pass (first-order laws, the
  expected-curvature closure's record jets) is unchanged under either value.
- **The adjoint gradient in the individual values.** Under the factored pass the implicit-adjoint
  gradient of a plain single-level plan (no network, no FREM) never composes the third-order
  joint jet. It needs that jet only contracted: with `A = B H^-1 B'` in the moving basis, the
  Laplace term's derivative is `S_z = J_z'(L_uuu[P] + L_uu k) + 2 sum u_i,az Y_ia + sum L_i <A,
  u_i,eez>` in `u`'s own derivatives (`P = J_e A J_e'`, `k_i = <A, u_i,ee>`, `Y = L_uu J_e A`),
  and the chart coordinates of Omega are one contraction of `N` with `dB` (`mantra-information`'s
  `factored_adjoint.rs`, `MovingBasis::contract_chart_derivative`). It is the direct adjoint
  gradient to rounding on every kernel and covariance structure
  (`tests/factored_adjoint_gradient.rs`), and the same bits at every thread count. Under the
  factored pass the `auto` gradient backend gives `bfgs`, `lbfgs` and `rbfgs` this gradient on
  every kernel the pass covers (`mantra_fit::resolve_gradient_backend`; about 10% faster than the
  factored closure under `lbfgs` on the FeRx cases); `rtr` keeps the closure, and a direct-pass
  fit resolves as it did.
- **Why.** On two_cpt_iv a fourth-order subject pass is `5.9x` faster and a third-order one `4.9x`
  (`warfarin_laplace` `4.7x` and `4.2x`): the kernel carries `m` dense coordinates where it carried
  the joint width, on the stack. The pass is straight-line work over fixed shapes, with no decision
  that depends on a value, which is the form a compiled or device program takes.
  `validation/laplace_fit_cost/` measures fits under both.

## One ODE solver per fit (issue #476)

A `generic_ode` fit that an integrator solves runs on the solver its request declares (`bdf`, with
`auto` for the second-order solves, unless a `--generic-ode-solver-*` flag names a method), or on
one solver it chooses for itself: `RuntimePolicy.execution.ode_solver = per_fit`, `--ode-solver
per_fit` on `mantra fit` and `mantra fit-pipeline` (`mantra-fit`'s `ode_solver.rs`). This is not
the `auto` *method* (#251), which starts every single solve on an explicit pair and falls back
inside it. A per-fit choice holds for every solve of the fit.

The declared solver is the default. `validation/ode_solver_cost/per_fit_go_rule.json` stated, before
any measurement, what a per-fit choice must show to replace it, and the recorded study did not: fits
took about a third of the time on ordinary models, and one `rtr` fit from a poor start that converged
within the iteration limit on the declared solver did not on the chosen one
(`validation/ode_solver_cost/README.md`).

- **The choice.** Before its first evaluation the fit solves every subject once for values, at the
  starting parameters and the prior mean, on an explicit pair and on the declared solver.
  `vern7_jet` is tried first and `tsit45_jet` where the first is refused. A pair needs one exact
  joint pass on its own steps: the factored one wherever it covers the plan, else the contracted
  adjoint (#455) where that covers it and the optimizer reads its gradient. A network's free weights
  in the dynamics and initial amounts that read the parameters (a turnover model's baseline) take the
  second route. The refusals are the passes' and the pair's own, never restated. The pair is
  taken where every one of its solves arrives inside the step budget at the pace test's rate
  (`StepCount`'s, #251, #270) and all of them together take at most `STEP_RATIO_LIMIT`
  (1.0) times the declared solver's steps. The choice reads step counts and named failures,
  never a time, a thread count or a lane count, so it is the same at every one.
- **The restart.** While a fit runs on a chosen pair every solve is watched
  (`mantra-engine`'s `explicit_watch.rs`), with the pace test on, and the step comparison is made
  again at every point the fit accepts. A solve that fails in the stepper, an accepted point where
  the pair is no longer the cheaper, or any other error of the fit ends the attempt: its result is
  thrown away whole and the fit runs again from its start on the declared solver, giving that
  fit's own numbers. No fit is finished on two solvers. A failure on the declared solver is the
  fit's failure.
- **What is recorded.** `execution.ode_solver` names a chosen pair (absent on the declared solver,
  so such a fit's entry is the bytes it was), and `ode_solver` holds the solver, the `reason`, the
  probe's step counts and failures, and any restart: the iterations it had completed and their
  objective evaluations, gradients and metric assemblies. The iteration in which an attempt ended
  is not counted in them. No time is recorded: a time is not the same twice.
- **What is always kept.** A named method, the affine split, a declared implicit linear solver, an
  adjoint gradient and the direct joint pass keep the declared solver, with `held_by_the_request`
  and the name in `detail`. `--ode-solver per_fit` beside a `--generic-ode-solver-*` flag is an
  error. The tolerances and the step budget are the request's under either solver.
- **Which fits choose.** Single-level `LaplaceContinuous` and adaptive Gauss-Hermite fits by an
  optimizer that reads a joint pass (`rtr`, `lbfgs`, `bfgs` and the rest of the list
  `joint_pass.rs` keeps), the polishes of a population search included. SAEM, importance sampling
  and importance EM, the posterior samplers, the variational stage, NPAG, the first-order laws, the
  fixed-effects and QSP fits, and every occasion or group fit integrate on the declared solver and
  record nothing: each needs its own measurement first. `group-lasso` chooses, but reports no point
  while it runs, so only a failed solve restarts it.
- **One solver for what is compared.** A pipeline chooses once, at its start, for every stage, and
  a restart starts the pipeline again; a stage whose solver is not left to it holds the whole
  pipeline on the declared solver. Work that reads a fit (its uncertainty, SIR, `simulate --fit`,
  `outputs`, `vpc`, `explore`, `identifiability`, `laplace-adequacy`, `decode`, the covariate
  searches and screens, `postre`, `propose-effect`, `mie-be`, `causal-er`, `held-out-density`, the
  FREM commands) takes the solver the fit names (`with_the_fits_solver`), unless a
  `--generic-ode-solver-*` flag names one. A refit such a command makes chooses nothing and does
  not restart: one the pair cannot solve is a failed refit, counted by name. Commands that fit
  several models themselves (`screen-models`, `average-models`, `discriminate`) stay on the
  declared solver throughout. Separate fits choose separately, the trials of a tuning sweep
  included. A project comparison shows the solver each chose and withholds nothing, since they
  agree to the solver error `validation/ode_solver_cost` measures; name a method in every
  request to compare objectives closer than that.

## The checkpointed adjoint gradient (issue #329, slice 5)

A fit of a plan with no random effect differentiates its records' likelihood. By default the
records' gradient comes from forward sensitivities: the ODE is integrated together with one
derivative of every state per coordinate, so the cost grows with the number of coordinates. The
**checkpointed adjoint** (`RuntimePolicy.execution.ode_gradient = checkpointed_adjoint`,
`--ode-gradient checkpointed_adjoint`) integrates the states alone, keeping checkpoints, and then
solves one backward (adjoint) system per subject, whose cost does not grow with the coordinates.
From 64 coordinates on (`REVERSE_SWEEP_MIN_COORDINATES`) the parameters' product along that solve
is one reverse sweep of the right-hand side's tape; below it is one forward tangent per coordinate,
the same product to rounding. The choice is structural and never changes within a fit.
The engine primitive is `mantra_engine::conditional_nll_adjoint_gradient` (diffsol's BDF adjoint
per chunk, chained across chunks); the population sum is
`mantra_information::checkpointed_adjoint::population_checkpointed_adjoint_gradient`, which sums
subjects through the policy's reducer.

- **What it changes.** It is the same derivative to the solver's tolerance, never the forward
  gradient's bits, so a fit under it stops at the forward fit's optimum only to that tolerance.
  Such a fit records `"execution": {"ode_gradient": "checkpointed_adjoint", ...}` in its result
  and is the same bits at every thread count. A forward fit records nothing, so its result keeps
  the bytes it had. It is never chosen automatically and is never a fallback.
- **Who reads it.** `bfgs` and `lbfgs`, which step on a gradient alone, and a population search
  (`gage`, `cma-es`, `multistart`, which take no gradient) whose polish is one of them, on a plan
  with no random effect whose single component is a `generic_ode` integrated by `bdf`, `tsit45_jet`
  or `vern7_jet` at first order; and the `variational` stage, which reads it per draw at given random
  effects. A QSP
  calibration under `DeterministicMechanisticLikelihood` reaches it through the same fit.
  `mantra-fit` refuses it by name before anything runs (`refuse_ode_gradient_unless_read`, called
  by `fit_with_optimizer`, `fit_any` and `fit_stage`) under any other optimizer, since those read
  curvature the adjoint does not give; on a plan with random effects, whose marginal objective
  also reads the conditional modes' derivatives; and under any other solver. `WeightedResidualCost`
  refuses it too, since its steps read the residuals' Jacobian. A path that takes no gradient
  (evaluation, simulation, a search's candidates, a profile scored by value) is unchanged under
  either value.
- **What a subject may hold.** A chunk opens at every reset, every bolus after time zero, every
  infusion boundary and every breakpoint the forward solve stops at: a step-imputed series
  covariate's change, under the binding in force from it on, a clock's piece, a smooth input's
  declared point, and every instant a model-triggered event or a moving switch acts (issue
  #451). The subject's time-invariant covariates are bound as the forward solve binds them.
  Across chunks it carries:
  - an equilibrated state start, where the root's derivatives come from the forward-mode root
    solve (`initial_state_forward`) and are seeded into the first chunk;
  - a period-start state assignment (`assign`), seeded into its chunk the same way;
  - a state start away from zero, by moving the subject to start at zero; whatever reads the
    event time reads it on the subject's own timeline (issue #451): the dynamics' `time`, a
    smoothly interpolated covariate (overlaid at each instant of the solve, forward and backward),
    a record's clocks and an initial value's clock instant;
  - an endpoint read through a declared output, by the output's derivative in the states plus its
    direct derivative in the parameters;
  - a model-triggered event or a moving switch (issue #451). The jump at each instant is the
    forward passes' own (`switch_jumps::Jumps::cross_due`), applied once in the forward-only
    pass to a carrier whose tangents are the parameters and the state just before it, so its
    Jacobian is exact, a moving instant's `(f- - f+) dtau` term included; the backward pass takes
    its transpose. An instant whose state a later jump reads (a crossing that a delayed event
    follows, the trigger of an `at_trigger` value) keeps a block of tangents of its own, and what
    a later jump owes it is added when the backward pass reaches it.

  A record's likelihood is asked at the record's own time. It refuses by name a generated dose
  whose `at_trigger` value reads the state a supplied record leaves, a dose the model defers
  together with model events, a model that resolves its doses from the state (`dose_values`,
  issue #197) together with model events, a clock, a smoothly interpolated covariate or any read
  of the event time other than a dose input's slope from a state start at zero, a processed value
  (issue #317), an assignment under transit absorption, and every kernel but `generic_ode`.
  `tests/adjoint_qsp_paths.rs` and `tests/adjoint_events_clocks.rs` compare each case with the
  dense forward gradient, a moving event also with central differences of the objective, and
  `mantra-information`'s `tests/checkpointed_adjoint_events.rs` holds the population sum with
  events to the same bits at 1, 2 and 8 threads.
- **On the explicit steppers** (issue #55). Where the first-order method is `tsit45_jet` or
  `vern7_jet` (`--generic-ode-solver-first-order`), the backward pass is not a second `bdf` solve
  but the exact transpose of the steps the stepper accepted: the contracted adjoint's sweep below
  with no direction, so it carries the gradient alone
  (`mantra_engine::contracted_adjoint::ExplicitAdjoint`). It agrees with the forward sensitivities
  on the same stepper to rounding. It covers what the contracted adjoint covers, for any number of
  random effects, none included, and declared initial amounts, resets and state assignments, whose
  own first derivatives close the sweep. It refuses the rest by name: the model events, clocks and
  equilibrated starts listed above need `bdf`. A stiff model needs `bdf` too.
- **Why.** QSP networks have many parameters and states, and a multistart polish takes many
  gradients. That is where a gradient whose cost does not grow with the coordinates is expected to
  pay. Its cost against the forward gradient is measured with the optimizer benchmarks. Until
  then, no speedup is claimed.

## The contracted adjoint gradient (issue #455)

The gradient of `LaplaceContinuous` needs third derivatives of the solution of a subject's ODE, one
set per parameter. It needs them only contracted with weights that are fixed at the conditional mode.
The **contracted adjoint** (`RuntimePolicy.execution.ode_gradient = contracted_adjoint`,
`--ode-gradient contracted_adjoint`) never forms the uncontracted ones. With `q` random effects and
`eta = B w` in the moving basis, write `g` for the subject's observation term, `H = B' g_ee B + I =
L L'` at the mode, and `D = B L^-T`.

1. **Forward.** The steps of the declared stepper are found on the state's values alone and
   replayed on the random effects' second-order jets (`1 + q + q(q+1)/2` numbers per compartment).
   This gives `g`, its gradient and `g_ee`, so `H`, its factor and `D`.
2. **Backward.** Every scalar now carries its value, its derivative along each column `D_j`, and the
   one sum `l = sum_j d^2 u [D_j, D_j]` (`q + 2` numbers). One reverse sweep of
   `g + 1/2 sum_j d^2 g [D_j, D_j]` through those steps gives every parameter's direct term, its
   log-determinant term with `H^-1` held, and `D_j (dg/dx)`.
3. **The mode's response.** The solve `H lambda = d_w (1/2 log det H)` has its right-hand side in that
   sweep's `eta` entries, and its contraction with the mixed derivatives is a sum over
   `D_j (dg/dx)`. No second backward pass is needed.

The Omega coordinates are contracted by `MovingBasis::contract_chart_derivative`, and the population
sum is the implicit adjoint's own assembly. The derivative is discrete: it is the transpose of the
accepted steps, not the solution of a continuous adjoint equation. It is therefore the forward
gradient on the same stepper to rounding, at any solver tolerance.

- **What it changes.** A fit under it records `"execution": {"ode_gradient": "contracted_adjoint",
  ...}`, and `gradient_realization: contracted_adjoint` for a plan with networks. It is the same bits
  at every thread count. It is never chosen automatically, never a fallback, and a forward fit keeps
  its bytes.
- **Who reads it.** `bfgs`, `lbfgs`, `rbfgs` and `rtr`, and a population search polished by one, under
  `LaplaceContinuous`. `rtr`, its conventional step included, also steps on its Hessian (below);
  `rbfgs` keeps its expected-information metric, which reads no gradient of the objective. The default uncertainty report, which
  is conditional on a network's weights, still reads the forward closure's Hessian;
  `network_weights: included` reads this one where a weight is free.
- **The Hessian.** `mantra-information`'s `PopulationContractedCurvature` runs the gradient's own
  program on dual numbers, one pass per coordinate: the random effects' Hessian, its factor, the
  mode and the implicit vector carry their tangents, so the log-determinant's weight is
  differentiated here and never held. It is the dense closure's matrix on the same stepper to
  rounding, symmetric without being made so, and its cost a coordinate does not grow with a wider
  jet. A subject whose pass fails is named, and the fit or report fails by that name.
  `rtr` forms this matrix by default. Under `--laplace-gradient-backend implicit-adjoint` as well, its
  inner solves read the Hessian through products alone (issue #58): one pass a subject for each
  product, and no matrix. The steps agree to the asymmetry that forming the matrix takes off, not to
  the bit. It is declared, never chosen by size.
  `validation/contracted_curvature/` holds the predeclared comparison and its decision.
- **What it covers.** One Gaussian subject-level random-effect block of any number of effects, one
  `generic_ode` on the integrator under `tsit45_jet` or `vern7_jet`, smooth dynamics and outputs, and
  continuous endpoints scored record by record; boluses, fixed-rate infusions and resets at recorded
  times; step-valued series covariates; declared initial states and state assignments.
- **Widths** (issue #502, `validation/contracted_adjoint_width/`). The forward solve carries the
  random effects' second-order jets. The width is no limit: the pass is written over a width
  (`mantra-model`'s `SweepWidth`) and no number of effects is refused. A copy with its jets as
  fixed-size arrays on the stack is compiled for 1 to 8, 12 and 16 effects
  (`contracted_adjoint::compiled_for`; 1 to 6 with the bytes they had before the issue), and every
  other width runs one copy whose jets are sized as the pass starts and live on the heap
  (`AnyWidth`). Both run the same operations in the same order, so a compiled width has the same
  bits on either (`the_run_time_width_gives_a_compiled_width_its_bits`, at value and along
  tangents). The copy sized as it starts took 1.6 times a compiled copy's time at 16 effects and
  3.4 times at 2, which is why the compiled ones are kept; one subject's pass on the study's
  network took 9 ms at 16 effects, 28 ms at 32 and 129 ms at 64. The earlier cap was the end of
  a hand-written list, not a measured limit. The curvature and the device batch do not dispatch
  on the width. A whole fit at such a width on a few subjects also meets `mantra-fit`'s rule that a
  population have as many subjects as Omega has free coordinates; the declared way on is
  `--allow-fewer-subjects-than-omega-coordinates` (`FitConfig::allow_fewer_subjects_than_omega_coordinates`),
  which the result names in its boundary diagnostics.
- **Declared state values** (issue #480). A start, or a reset, that reads the parameters or the random
  effects is a function of them like any other: its expression is walked forward on the random
  effects' second-order jets at the state start and at each reset, and its transpose takes what the
  sweep brings back there, in the gradient and, on tangents, in the Hessian. The instants, the values
  the covariates have there and the check of a value are the forward passes' own
  (`mantra-engine::initial_state`).
- **What it refuses, by name, before anything runs** (`mantra_engine::contracted_adjoint::refusal`):
  every other latent structure, approximation, optimizer and stepper; model-triggered events, clocks
  and reads of `time`; doses, lags and durations read from the model; transit input; the matrix
  exponential and the affine split; processed values; algebraic, delayed, stochastic and spatial
  models; hidden chains and likelihoods that read the state; `abs`, `min`, `max`, `select` and
  `relu` on a differentiated path, a declared amount's included; the factored joint pass and the
  full closure asked for beside it. An equilibrated start is a subject's own, so it is refused by
  name when that subject is solved.
- **Why.** `network_forward` carries every weight through the solve. Here the integrated system does
  not grow with the weights. `validation/contracted_adjoint/` holds the predeclared comparison and
  its decision.
- **When to declare it on an ordinary ODE model.** It needs two declarations together:
  `--generic-ode-solver-higher-order tsit45_jet` (or `vern7_jet`) and
  `--ode-gradient contracted_adjoint`. Both steppers are explicit, so the pair is for models that are
  not stiff: on a stiff model stability holds an explicit stepper to very short steps, and the
  default methods are the ones to use (`bdf`, and at the second order `auto`, which turns to `bdf`
  where the explicit solve fails as a stiff one does). Nothing chooses the pair for you, and no
  default changes.
- **What it saved on one such model** (issue #480). Whole fits of the friberg neutrophil model, 2 random
  effects, 300 simulated subjects, declared initial states, no uncertainty report: seconds of wall
  time, 5 threads, `tsit45_jet` at every order in the last two columns. This is one model on one Mac in
  use for other work, one run of each fit, so read the ratios as rough and as no promise for another
  model.

  | Optimizer | Default | Forward gradient, `tsit45_jet` | Contracted adjoint, `tsit45_jet` |
  | --- | ---: | ---: | ---: |
  | `rtr --trust-region-step conventional` | 111 | 63 | 27 |
  | `rtr` | 180 | 104 | 41 |
  | `rbfgs` | 106 | 33 | 21 |
  | `lbfgs` | 207 | 91 | 49 |
  | `bfgs` | 236 | 85 | 44 |

  All fifteen fits converged. The two `tsit45_jet` columns took the same iterations and ended within
  `4e-6` of one objective. The default ended within `2e-5` of them, but `lbfgs` stopped `7e-4` above,
  after 66 iterations where the others took 80. So part of the difference from the default is the
  stepper's and part the gradient's.

## The sparse linear solver (issue #329, slice 5)

An implicit solve (`bdf`, `esdirk34`, `rodas4`) takes a Newton iteration on every step, and each
iteration solves a linear system in `I - h gamma J`, where `J` is the states' Jacobian. By default
that system is a dense matrix factored by dense LU, whose cost grows as the cube of the states. A
reaction network's state reads few other states, so its Jacobian is mostly zeros. The declared
policy `GenericOdeSolverPolicy::linear_solver` (`--generic-ode-linear-solver`) chooses:

- `dense`, the default: every result keeps its bits.
- `sparse`: the Jacobian as a sparse matrix (faer's), its pattern detected by diffsol from the
  Jacobian-vector product with a NaN in one state at a time, factored by sparse LU. It is the same
  solve to the solver's tolerance, never the dense solve's bits. The tape refuses a non-finite
  tangent, so a walk handed that probe fails as a whole: the product closures (and the adjoint's
  transposed one) answer a direction with a non-finite entry from the component's structural
  pattern (`CompiledOdeComponent::jacobian_pattern`) joined with what the walk reaches along the
  probed states (`ode.rs`'s `structural_probe`); a finite direction is the walk's bits. Before
  this, every probe came back NaN in every row, the detected pattern was the full square, each
  Jacobian took one product per state and the factor was dense: on #22's 1D reaction-diffusion
  spike sparse was slower than dense at every size, with a transient growing as the cube of the
  states (`a_lowered_pde_is_factored_over_its_tridiagonal_pattern`).
- `auto`: sparse where the component has at least `SPARSE_LINEAR_SOLVER_MIN_STATES` (40) states
  and the structural pattern of its derivatives fills at most `SPARSE_LINEAR_SOLVER_MAX_DENSITY`
  (15%) of the square, dense otherwise. The pattern is counted at compilation from the states each
  derivative reads, through the dynamics' definitions, with the diagonal always in it
  (`CompiledOdeComponent::jacobian_nonzeros`). The thresholds were fixed before any timing, and
  the choice never depends on a solve. A small model is dense under `auto`, so its bits do not move.

It applies to the value-only and first-order solves and to the checkpointed adjoint's forward and
backward solves. The explicit steppers solve no linear system and are unchanged. The second- and
higher-order solves keep their own block solvers whatever it says. `rodas4_jet`, the declared
implicit stepper on the jets, reads the same structural pattern whatever it says, because there it
changes no number (issue #165): from 8 states, where the pattern fills at most half the square, it
perturbs together the columns no derivative reads two of and eliminates over the nonzero columns,
in the dense route's order (`mantra-engine`'s `rodas4_jet_sparse.rs`;
`a_step_over_the_pattern_is_the_dense_step_bit_for_bit`). Its value-only solve (issue #425) is
the same stepper on a jet of no derivative: the first-order solve's steps and values, to the bit
(`tests/rodas4_jet_value_only.rs`). The engine holds one generic
body per solve over an `OdeAlgebra` (`DenseAlgebra`, `SparseAlgebra`) and picks it once per solve.
`crates/mantra-engine/tests/sparse_linear_solver.rs` holds a 60-state saturable chain to the
dense solve under each implicit method, the adjoint included, and holds `auto`'s choice to the
structure. Its cost against dense is measured with the optimizer benchmarks. Until then, no
speedup is claimed.

## A Laplace fit's cost at the same bits (issue #434)

Every change below is on by default and leaves every result's bits as they were;
`validation/laplace_fit_cost/` measures each against the commit before it.

- **One write per trial point.** A trial's plan is the current one written in its values
  (`ExecutableModelPlan::with_free_population_values`), with what its structure gives carried, not
  three compilations.
- **A value pass with no tangent** on the matrix exponential, at the bits a first-order seed gives,
  and on the stack carrier `FirstOrderFixed<0>` for a `generic_ode` the matrix exponential runs
  (`generic_ode_exponential::simulate_subject_values`), where the heap carrier allocated every
  intermediate of every matrix product
  (`the_value_pass_on_the_stack_carrier_is_the_heap_pass_to_the_bit`, every affine package of the
  repository).
- **The mammillary step's infusion convolution** is left unformed where no input runs and a bound
  on its operands shows it finite.
- **Planned offsets.** An embedded jet is copied by a cached offset plan, a graded tensor's retained
  indices come from a cache of the last few gradings (`tensor::cached_indices`), and
  `MovingBasis::compose` writes its third- and fourth-order entries through the composition plan's
  packed offsets.
- **A search that would stop at once is not run.** A converged mode search keeps the observation
  term's eta gradient it read at its mode (`SubjectEvaluation::mode_observation_gradient`, with the
  plan's `PlanValueIdentity`: a structure token carried across value-only writes and the bits of
  every parameter value). A later search from that mode under a plan of the same identity
  (`mantra_engine::warm_start_converged`) builds the search's basis and start and applies its first
  test to that gradient: where the test passes, the search would return its start, and that start
  is returned without a pass. It is used where a closure searches from the modes of the evaluation
  it was handed, as a quasi-Newton gradient does at the point its line search accepted. The
  identifiability screen, the other mode optimizers, a mixture and FREM are not answered so.
  `warm_start_converged.rs` holds it to the search on both sides of the test.
- **Individual values from slots.** A mode search's eta pass and a trial's value pass take the
  value-reading kernels' individual values from the plan's individual tape (#341's, now built for
  the mammillary, Michaelis-Menten and zero-order kernels too) on their own fixed-width carriers,
  where they walked each expression on heap jets keyed by name
  (`the_eta_second_order_slot_path_is_the_tree_walk_to_the_bit`, which holds both).
- **Omega's second inverse derivatives on first read.** A closure's chart derivatives of Omega
  form the fourth-order tensor of its inverse's second derivatives only when a reader asks for it
  (`OmegaPrecomputedDerivatives::d2_omega_inv`): a gradient never reads it.
- **An exponential crossed again is remembered.** Within one subject's matrix-exponential pass an
  interval crossed again under the same generator and inflow (a regimen's repeated dose interval)
  takes the exponential it already formed (`kernel_steps::matrix_exponential::ExponentialMemo`,
  keyed by the interval's bits and cleared wherever the generator or an infusion changes; an
  exponential with a refused lane is never kept). `expm` is a pure function of its operands, so
  the remembered matrix is the fresh one's bits
  (`a_remembered_exponential_is_the_fresh_one_to_the_bit`, with a stale-memo control). An interval
  `2^k` times a remembered one whose scaling power is `k` more takes the remembered exponential
  squared `k` times: both scale the generator to the same matrix (a power of two times an interval
  is exact), so the approximant is the same and the squarings are the remembered one's and `k`
  more, so a sampling grid that doubles its intervals (0.5, 1, 2, 4 h) takes one product per
  interval (`a_doubled_interval_squares_the_kept_exponential_to_the_bit`, scalar and in lanes,
  with a control where the power does not rise). The stack carriers answer the kernel's
  exact-zero test in place, where the default formed the gradient as a vector for every factor of
  every product.
- **Flat matrices.** The exponential's products, Padé solve and squarings hold each matrix as one
  flat row-major array, inline up to sixteen entries (`kernel_steps::matrix_exponential::Dense`),
  where each row was a heap vector; every product and elimination runs in the order it ran
  (the frozen `before::expm` comparisons hold the bits).

## Model-triggered events (issue #194)

A generated schedule is a function of the plan, the subject's canonical events and the parameters
only; it never reads a thread count, a lane, a batch or a solver step, so a result with model events is
bitwise the same under any thread request. Entry points that solve segments without carrying a
generated stop (the directional primitive, the decision probes) refuse a plan with rules by name
(`docs/model-events.md`); the checkpointed adjoint carries them (issue #451).
