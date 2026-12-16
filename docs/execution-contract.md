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
| the joint simultaneous optimizer's own merit, gradient and arrow system | `mantra-fit::joint_simultaneous` | not extended; its objective evaluations do take the declared order |
| statistics over replicates and draws | importance-sampling weights and resampling scans, Monte Carlo means and standard errors, simulation-estimation summaries, diagnostics | a prefix scan and a decision threshold are sequential by definition; the rest are not population objectives |
| decision and design losses | `mantra-design` | not population objectives |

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
| `generic_ode` | no (gate G5a: not built) | subject-local: a backend is handed one subject's solve, not a lane of one | a stepper with a step size per lane. The right-hand side already lowers to lanes with the scalar walk's bits, and 85% or more of lane slots do work under per-lane steps; the only stepper that can be lowered (Rosenbrock) does 2.1x to 30x the work of the CPU default at the same accuracy (section 12) |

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
- **No ODE lanes** (gate G5a), and no lane form for the dose-history kernels.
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

## Model-triggered events (issue #194)

A generated schedule is a function of the plan, the subject's canonical events and the parameters
only; it never reads a thread count, a lane, a batch or a solver step, so a result with model events is
bitwise the same under any thread request. Entry points that solve segments without carrying a
generated stop (the checkpointed adjoint, the directional primitive, the decision probes) refuse a
plan with rules by name (`docs/model-events.md`).
