# Initial architecture

The v0.1 implementation is a bounded vertical slice, not the complete roadmap.
The stable boundary is a versioned model package that separates the scientific
model, detachable data binding, analysis request, and runtime policy.

The population target is named `LaplaceContinuous`. For subject \(i\), MANTRA
minimizes the normalized conditional negative log density \(Q_i(\eta)\) and uses

$$
Q_i(\hat\eta_i) + \tfrac12\log|H_i| - \tfrac{q}{2}\log(2\pi).
$$

This name is deliberate: it is not a claim of behavioral equivalence to any
external FOCE/FOCEI implementation.

The one-node approximation is the default of a declared analysis choice. A caller may instead
request `AdaptiveGaussHermiteContinuous { nodes_per_dimension: n }` through
`FitConfig::marginal_approximation` (`mantra fit --agq-nodes N`): an adaptive tensor Gauss-Hermite
grid at each subject's conditional mode, scaled by the exact conditional Hessian, whose exact
gradient and observed Hessian differentiate the same finite-\(n\) objective. It is an analysis
request, not model grammar and not runtime policy, it is named and declared in every report that
uses it, and `n = 1` resolves to `LaplaceContinuous`. See [`agq.md`](agq.md).

The portable model boundary is the typed
[`mantra.model-package/v1alpha5` grammar](model-ir.md). Scientific graphs compile to
resolved executable plans before reaching production simulation, likelihood,
information, fitting, or geometry algorithms.

The executable one-compartment component exposes prediction values and exact forward
sensitivities through one event-propagation path. Fixed-effect derivatives follow the compiled
plan's log-positive coordinate order and random-effect derivatives follow its declared eta order;
information operators consume those derivatives without rebuilding or finite-differencing the
source graph. This is a component contract: a second component kind must produce the same
coordinate-declared sensitivity result, however it computes it internally.

A second component executor now exists: `generic_ode` (issue #29,
[`validation/ode/README.md`](../validation/ode/README.md)) wires diffsol's plain-Rust
closure API (`rhs_sens_implicit`/`init_sens`/`bdf_sens`/`solve_dense_sensitivities` — no
DiffSL/LLVM) into `mantra-engine::ode`, alongside (not replacing) the closed-form
one-compartment kernel — confirming the "an ODE executor would more plausibly integrate
forward-sensitivity equations than propagate dual numbers through a solver" prediction this
document made before that integration existed. diffsol's public sensitivity API is first-order
only, with no native second-order (Hessian) forward-sensitivity solve; issue #30 closes that gap
without diffsol's help via **forward-over-forward sensitivity ODEs**: `mantra_model::
ExecutableModelPlan::ode_derivative_forward` is generic over `DualNumber`, so seeding the ODE
*state itself* as a `SecondOrderDual` whose gradient/Hessian already carry the state's own
accumulated sensitivities makes evaluating that same expression evaluator at the dual-valued state
yield the augmented sensitivity-ODE's own RHS (value, gradient-ODE-RHS, Hessian-ODE-RHS)
simultaneously — no hand-derived product-rule terms. The augmented state is integrated by
diffsol's *plain* (non-`_sens`) implicit solver, using a block-diagonal, order-broadcast Newton
preconditioner (`mantra_engine::ode::solve_ode_segment_second_order`'s doc comment has the
justification).

**Conditional-mode search at the solver's noise floor (issue #253).** A `generic_ode` objective is
evaluated through an error-controlled integrator, so it is only resolved to about
`10 x rtol x max(1, |objective|)` (`mantra_engine::ode::objective_noise_floor`; `rtol` is the
`RuntimePolicy::generic_ode_solver.tolerances` value every solve at every derivative order runs at,
default `rtol = 1e-8`, `atol = 1e-10`, issue #251; the CLI flags are `--generic-ode-rtol` and
`--generic-ode-atol`, validated to `0 < rtol <= 1e-2` and `atol > 0`, and loosening them is an explicit
accuracy trade measured in `validation/generic_ode_speed/README.md`). The derivative slots of the second- and
higher-order solves use `deriv_atol_factor x atol` as their absolute tolerance (`--generic-ode-deriv-atol-factor`,
default `1e2`, so `1e-8`; at least 1, and 1 is the uniform `atol` of every earlier build): a relative factor, so
the user's `atol` moves the derivative slots with it and there is no absolute floor, while value slots and `rtol`
are untouched (issue #256, gate C, `validation/generic_ode_speed/README.md` section 5.12)). A state may be given an
absolute tolerance of its own (`tolerances.state_atol`, `--generic-ode-state-atol STATE=ATOL`, issue #34), in place of
`atol` on its value slot and, times the factor, on its derivative slots, for a state whose natural size is far from the
others' (a composite's PK amounts beside a PD response, `docs/model-composition.md`); a name that is not a state of the
solve is an error, and the checkpointed adjoint, which runs at its own fixed tolerances, does not read it. How many
steps one drive of an integrator may take is declared too (`tolerances.step_budget`, `--generic-ode-step-budget`, default
`5000`, issue #414): a step count, never a wall-clock limit, past which the solve fails by name as `StepBudgetExceeded`;
it also bounds a solve's Newton failures and an implicit step's error-test failures, and the Rosenbrock steppers and the
adjoint's forward pass read it as well. Whether a first-order solve's forward sensitivities take part in its step-size
control is declared as well (`tolerances.sensitivity_error_control`, `--generic-ode-sensitivity-error-control`, issue
#414; CVODES's `errconS`): `included`, the default, tests each step on the state and its sensitivities alike;
`excluded` tests the state alone and carries the sensitivities along those steps, as forward-mode differentiation through
a solver does, so a gradient solve takes the value solve's steps rather than the many more a fast-varying sensitivity
asks for, and its derivatives' own accuracy is no longer controlled (`crates/mantra-engine/tests/step_budget.rs` holds
both to a closed form). It applies to the first-order solves of `bdf`, `esdirk34` and `tsit45`; `rodas4`,
`rodas4_jet` and `tsit45_jet` already test the state alone, and the second- and higher-order solves of the diffsol
steppers keep their error test over every derivative slot. How an implicit solve factors its Newton iterations' Jacobian is
declared too (`linear_solver`, `--generic-ode-linear-solver dense|sparse|auto`, issue #329 slice 5;
`docs/execution-contract.md`, "The sparse linear solver"): `dense`, the default, keeps every bit; `sparse` factors the
detected pattern by sparse LU, the same solve to the tolerance; `auto` chooses sparse from the component's structure
alone (at least 40 states, at most 15% of the square filled). `tsit45_jet` (issue #434, declared, never a default) is
`tsit45`'s Tsitouras 5(4) method written natively over a physical-width jet-valued state
(`mantra-engine`'s `tsit45_jet.rs`): every decision (the error test, the starting step, the budget) reads the
state's value alone, so its value, first-, second-, third- and fourth-order solves take the same steps and compute
one value to the bit (`crates/mantra-engine/tests/tsit45_jet.rs`, against `bdf`'s orders, which differ), a
derivative is that of the computed solution, and the factored joint pass covers an integrated `generic_ode` under
it. An explicit step is right-hand-side evaluations and linear combinations, with no Jacobian or linear solve, the
straight-line form a fixed-width carrier, a recorded program or a device takes; a stiff model exhausts its budget and
fails by name. Its value, first- and second-order drives run on the stack carriers (`FirstOrderFixed<N>`,
`SecondOrderFixed<N>`, up to eight coordinates) and every order's right-hand side takes the tape's recorded program
where one is in force (issue #425: the `mantra` binary), each the heap walk's bits
(`the_stack_drive_is_the_heap_drive_to_the_bit`, `tests/higher_order_tapes.rs`). The directional (matrix-free) solves, an output integral and transit dosing refuse it by name.
Where a recorded program is in force (one that takes the leaves that vary in time, where there are any: the first- and second-order programs do), the drive holds the state's jets as one flat array of
their entries (`mantra-engine`'s `explicit_flat.rs`, issue #437): the carriers' sums and scalings act entry by entry,
so a stage combination is a loop over contiguous numbers doing each carrier's operations in the same order, and the
program reads its state and writes its derivatives as those entries, with no jet built or copied per stage. It is the
carrier drive's bits (the same test, at every width and order, and every `generic_ode` fixture's fit against
`MANTRA_KERNEL_JIT=off`), it runs wherever it qualifies, and a derivative of another layout than the state's (a
higher-order carrier whose gradings differ) sends the solve back to the carrier drive from its start. On
`mm_oral_ode`'s factored `tsit45_jet` fit (one thread) it took `lbfgs` from 2.9 s to 1.7 s and `rtr` from 1.8 s to
1.1 s, byte-identical. `vern7_jet` (issue #437, declared) is Verner's most efficient 7(6) pair (ten stages, not
first-same-as-last; the digits are `OrdinaryDiffEq.jl`'s, compared entry by entry, and its 85 order-7 and 37 embedded
order-6 conditions are tested) on the same flat drive under the same value-only decisions, so it too computes one
value at every order. It keeps no interpolant: a step lands on every output time, and a solve that reads inside a step
(a model event's threshold or guard), the directional solves, an output integral and transit dosing refuse it by
name, as does a derivative whose layout differs from the state's. Its measured order against the matrix exponential
separates it from `tsit45_jet`'s (`each_pair_converges_at_its_order_against_the_closed_form`); on `mm_oral_ode`'s
factored fit it took `lbfgs` 1.2 s at the default tolerances (`tsit45_jet` 1.7 s, and nearer the tight-tolerance
objective) and 3.0 s at FeRx's `1e-11`/`1e-13` (`tsit45_jet` 5.8 s). The declared affine split (issue #437,
`--generic-ode-backend affine_split`, `docs/model-ir.md`) runs on the same flat drive: a component's feed-forward
affine block (an oral depot) is written at every stage point, step end and output from its matrix exponential on the
state's jets (`explicit_flat::SplitForcing`), and the error test reads the other compartments alone. A drive with no tape reading any parameter (a
hidden chain's states) takes its constants' width from the state (`rodas4_jet::jet_dimension`): it took it from the
leaves and, with none, panicked under `tsit45_jet` and `rodas4_jet` at third order. A
`Smooth`-imputed series is continuous with a slope that changes at each declared point, so every `generic_ode` solve
stops at those points as it does at a dose (`covariates::generic_ode_breakpoints`, issue #34): stepped across, the
error the integrator left there moved with the parameters at the scale of `rtol`, which a fit read as noise in its
objective. The stepper is a per-order
policy field (`RuntimePolicy::generic_ode_solver`): `bdf` at value-only, first and higher order and
`auto` at second order, where `auto` runs `tsit45` and falls back to `bdf` on a typed stiffness failure
(`StepBudgetExceeded`, `MinimumStepSizeReached`). The conditional mode's solver error enters through the
second-order solve and `bdf`'s error per `rtol` is about 100x `tsit45`'s on non-stiff models, so this closes
issue #251's accuracy gap at no wall-time cost; `validation/generic_ode_stepper_default/README.md` has the
evidence, the stiffness limits and the one known remainder (the population gradient needs `higher_order = auto`
too, a 60% fit-time cost left to the caller). `eta_tolerance` is an absolute gradient norm, so near the mode the
Armijo test of `DampedNewton`/`FisherScoring`'s line search cannot be decided: the predicted decrease is
below what the objective can show, and each retry costs a whole-subject solve. When the predicted decrease
is below the floor the line search therefore takes the full Newton step without evaluating the objective, and
the search stops, reporting `converged` **with** `SubjectEvaluation::stopped_at_noise_floor = true`, once a
step no longer at least halves the gradient norm (gradients come from the sensitivity equations and stay
informative below the objective's resolution, so the mode remains precise). `TrustRegion` is unaffected at the
solver floor (a failed step there costs one solve). A noise-floor stop is never merged with a gradient-tolerance
convergence: `fit`'s boundary diagnostics count the subjects separately. Evidence:
`validation/generic_ode_speed/README.md`.

**Conditional-mode search at the rounding floor (issue #273).** Every kernel's conditional objective also has
a rounding floor, `8 x eps x max(1, |objective|)` (`mantra_engine::conditional_objective_rounding_floor`): an
analytical objective is deterministic to rounding, not exact. `DampedNewton`/`FisherScoring` search at the
larger of the two floors and `TrustRegion` at the rounding floor alone, each taking a step whose predicted
decrease is below its floor without evaluating the objective and stopping, flagged the same way, once such a
step no longer halves the gradient norm. Without it the searches could not be asked for a tight `eta_tolerance`
(they returned unconverged modes with the gradient near `4e-7` on `fixtures/one_compartment_oral`), and at a
numerically singular Omega, where the default `1e-5` is below what the mode gradient itself resolves, they
ended converged or unconverged by rounding luck. A fit reports a rounding-floor stop in its boundary
diagnostics with the degenerate-region warning an unconverged mode carries. Evidence:
`validation/conditional_mode_resolution/README.md`.

The floor is the rounding of the objective's final sum. Its real error can be orders larger and is not known
in advance (a residual standardized by a small sigma carries its prediction's rounding error multiplied by
`prediction / sigma`), so above the floor the objective is asked, and believed when it confirms a step. A
Newton step it does not confirm is taken as a noise step all the same when the step's predicted decrease and
the change the objective showed are both within `1e-12 x max(1, |objective|)`
(`mantra_engine::step_is_undecidable`, issue #280): the refusal is then not evidence, and a search that
backtracks such a step shortens it to nothing and ends unconverged one step from its mode. A step shortened
by its radius or its damping is never treated so. The occasion-aware searches apply the same band as their
merit (`LineSearchMerit::ObjectiveValueWithRoundoffSlack`), where a candidate carries its gradient and is
checked on the spot. Evidence: `validation/omega_conditioning/README.md`.

**Outer line search at the objective's resolution (issues #254, #268).** The outer fitters that backtrack with
Armijo (`bfgs`, `lbfgs`, `rbfgs` and the descent family) end a fit with `converged = true` and
`FitResult::stopped_at_noise_floor = true` in two cases: the `generic_ode` floor above, and a search that
accepted nothing while every trial was a resolved evaluation and the gradient norm is under
`gradient_tolerance x plateau_gradient_multiplier`, the bound an *accepted* step's plateau test is held to
(`LineSearchOutcome::stopped_without_step`). The second case exists because the conditional-mode tolerance
(`eta_tolerance`) biases the objective along a step by more than the decrease a small gradient predicts, on every kernel,
so whether Armijo accepts such a step decided `converged`. A search with an errored or non-finite trial, or a gradient above
the bound, stays `converged = false`. Evidence: `validation/line_search_noise/README.md`.

**Trust region at the objective's resolution (issue #34).** The trust-region loop every trust-region fitter
shares (`run_trust_region`, the default `Rtr` among them) has the counterpart. Its base is evaluated at modes
warm-started from the point before, so it can sit below a fresh evaluation of the same point by more than
the decrease the model predicts near an optimum. One PPP&D stage of the sequential study sat `3e-7` low with
`1e-8` to gain, gradient and Hessian exact, and every trial was refused until the iteration cap. Inside the plateau
gradient bound, a refused trial that evaluated is met by evaluating the current point again from fresh
conditional-mode searches (`TrustRegionProblem::reevaluate_cold`; `Rtr` implements it, and the occasion, group,
group-chain, group-occasion and segmented fitters over their own blocks, issue #408), recorded in that iteration's
`rejection_detail`. The difference between the two evaluations
measures what the objective resolves there. The point then takes each subject's fresh search, except where its
warm mode is resolvably lower (issue #392, below): a fresh search can stop on a higher mode of a multimodal conditional. A later refused trial whose predicted decrease is below it, or a
radius that collapses with every trial since the last step evaluated, ends the fit as
`converged = true` with `stopped_at_noise_floor = true` and the diagnostic that says so. Outside the bound a
collapse stays `converged = false` (issue #178). Evidence: `validation/model_composition/README.md` section 5.

**A reported point keeps each subject's lower mode (issue #392).** A fit's mode searches are warm-started from the
point before, so where a subject's conditional has more than one mode (a hidden-Markov likelihood's, issue #203) they
stay on the one the path reached, and a fresh evaluation of the reported estimates can find another. Every
single-level fit's closing evaluation (`finalize_result`, `mantra-fit`'s `two_start.rs`) therefore searches each
subject's mode from its warm start and from the prior mean, keeps the one with the lower joint objective
`-ln p(y | eta) - ln p(eta)`, and names every subject whose two searches end more than `1e-6 * max(1, |value|)` apart in
the conditional-Hessian audit's `start_dependent_modes` and its boundary line, whichever start won, so its uncertainty
is not qualified. Where the kept modes lower the population objective, the optimizer stopped on another surface. An
episode fitter (`rtr`, `bfgs`, `lbfgs`, `rbfgs`, the descents) then adopts those modes at the same parameters and
resumes in a new episode with the budget left (issue #385, `mantra-fit`'s `episode::resume_from_lower_modes`), at
most three times, and names each resumption in a `lower_mode_resume` boundary line; its closing evaluation is run
once and handed to `finalize_result`. A fit with no budget or resumption left, and every other fitter, is
`converged = false` with a line naming the subjects. Both starts can miss a mode: a subject of a hidden chain whose
records look like the other state from the population's level has a second mode that reads every visit in that
state, and a local search from the prior mean can stop there. So a cold search of a subject in a plan with a hidden
chain also starts one, two and three prior standard deviations either way along each whitened axis
(`HIDDEN_CHAIN_START_RADII`) and keeps the converged search with the resolvably lowest joint objective (issues #386,
#404, `mantra-engine`'s `evaluate_subject_detailed_inner`; `crates/mantra-engine/tests/hidden_markov_cold_starts.rs`,
`crates/mantra-fit/tests/hidden_markov_wide_cold_starts.rs`). On the bivariate FEV1 and PRO model the prior-mean start
alone stopped at that mode for 14 of 40 subjects and biased a fit's exacerbation-to-remission logit by one unit. Where
the shared-chain study's fits stalled, three subjects' lower modes lay two to three SDs out, beyond the one-SD starts,
and their Laplace terms were 3 to 11 nats too high (`validation/multimodal_conditionals`). A converged search is never replaced by one that did
not converge. The rule holds for every block a fitter searches (issue #400): a population mixture compares each class
of each subject apart and names it with its `class`, re-seeding each class's own warm start (issue #175) at the kept
mode; the occasion fitter compares each subject, the group, group-chain and group-occasion fitters each group or
chain unit, and the segmented fitter each subject under each segmentation (its fingerprint the `class`). A structured
fitter's closing comparison is part of its drive (`mantra-fit`'s `structured_two_start::run_with_two_starts`): where
the kept modes lower the objective it adopts them and resumes on the budget left, at most three times, as the episode
fitters do, and with none left reports the point at the kept modes as `converged = false`. The choice is a function of each subject's two searches, so it is
thread-invariant, and a fit whose starts agree is byte-identical.

**A fit that follows a Laplace block toward a singular Hessian says so (issue #271).** A Laplace block (a subject's
random effects; a subject's `[eta; kappa; period]`; a group's or a group-chain unit's joint latent vector) contributes
half the log-determinant of its conditional Hessian `H`. That term falls without bound as `H` goes singular while the
marginal likelihood it approximates is bounded, so a fit can descend a ravine the marginal does not have and end
`converged = false`. Every fitter therefore audits its blocks at the point it reports
(`mantra-fit/src/conditional_hessian_audit.rs`, one function for all five result types): it recomputes each block's
undamped Hessian at the reported mode and reads the smallest eigenvalue of the prior-whitened Hessian `L^T H L`, with
`L L^T` the block-diagonal covariance of the block's Gaussian prior (`mantra-engine/src/prior_whitened_curvature.rs`).
That number is 1 along a direction the data say nothing about, below 1 where the data term is not concave at the mode
and 0 where `H` is singular; its reciprocal is the approximating Gaussian's variance in units of the prior's; and the
block's Laplace term is off by about half its logarithm. A block under `FitConfig::conditional_hessian_flag_below`
(default 0.3) is `nearly_singular`; a block whose Hessian is not positive definite is `not_positive_definite` at any
threshold (no evaluation returns a Laplace term for one, issue #276, so it is not a point a fit reports); a block whose recomputed Hessian is not the one behind its reported log-determinant,
or cannot be recomputed, is `not_audited` and named. The result's `conditional_hessian_audit` is present only when
there is a finding, the finding is a line of `boundary_diagnostics` (so every uncertainty report is unqualified for
it), and the CLI prints it to stderr. The threshold is an analysis request: it changes what is reported, never the
fit. `StoppingPolicy::conditional_hessian_stop_below` (off by default) additionally ends a fit, not converged, at the
first point that has such a block; it saves iterations and changes no estimate. Evidence:
`validation/laplace_curvature/README.md`.

**No evaluation reads a Laplace term from a shifted factor (issue #276).** A Laplace term is half the
log-determinant of a block's conditional Hessian. Where the Hessian has no Cholesky factor at the point a mode search
ended there is no such term, and a shifted matrix's is the shift's: under the Gershgorin floor it can be nats below
anything the block's data support or far above, by how tight the bound happens to be. The single-level evaluation
has always failed such a subject by name (`NonPositiveDefiniteHessian`). The occasion and group carriers shifted
and returned a number; they now follow the same rule. The one function that computes a Laplace term
(`ModeLinearAlgebra::curvature_terms`, one factorization for the log-determinant and the posterior variances)
returns the matrix's own or `None`, and every carrier turns `None` into a named failure
(`mantra_engine::occasion_execution::no_laplace_term`): the joint, block-elimination, shrink, linearized-kappa and
structural occasion treatments and the three group mode searches. A mode search's *steps* may still be taken from a
damped factor; that is the search's device and reaches no result. Consequences: a population evaluation keeps the
block in its denominator as a failure, and one that stops at its first failing block names it; the composed
treatment falls back from a block search that has no term, for the reason the search gives; a structured fit
started on such a block fails and names it, and a trial that lands on one is refused with the block in the trace's
`rejection_detail`. What a fit can still use short of an exact evaluation it reports: the occasion, group,
group-occasion and group-chain fitters collect what every evaluation they use says of its blocks, refused trials
included (`mantra-fit/src/block_evaluations.rs`, one collector and one reporting function), and a fit in which a
block's mode search stopped short, or a closure eliminated its latent vector through a shifted factor (each block's
`BlockRegularization`; rounding at a Hessian the engine did factor, as in the single-level closures), carries
`block_evaluations` and one line of `boundary_diagnostics` for each, in the wording the single-level fitters use. A
fit with neither is unchanged, byte for byte. A search capped by the fit's own declared treatment (the occasion
fitter's inexact-inner closure) is not counted as stopped short. Evidence: `validation/laplace_curvature/README.md`,
section 11.

**A covariance is carried by its Cholesky factor, and a fit stops following a variance down at a declared floor
(issue #278).** A model package may declare a random-effect block by its lower Cholesky factor (`covariance_cholesky`,
`docs/model-ir.md`); the plan holds one factor per prior block (`mantra-model/src/prior_factors.rs`: the declared one,
or the factor of the declared matrix), and every consumer that whitens a random effect reads that factor instead of
factoring a matrix again. A fitter moves a covariance on its log-Cholesky chart and hands the chart's own factor to the
plan (`mantra_manifolds::CovarianceChart`), and the fitted model is written with it, so a fitted model read back is the
model that was fitted. The matrix cannot say the same thing: a factor recovered from `L L^T` has lost a pivot to `eps`
over that pivot's share of its diagonal entry, and `mantra_model::cholesky` refuses the matrix once that share is at
most `1e-14` (a relative test: a verdict on a matrix does not depend on its units). That refusal used to stop any fit
that followed a variance toward zero, by accident of the representation. The stop is now a declared analysis request:
a fitter refuses a trial point with a covariance pivot at or below `FitConfig::covariance_pivot_floor` of its variance
(default `1e-14`; `--covariance-pivot-floor`; `0` for none), names it in the trace, and counts the refusals in the
result's boundary diagnostics. It changes where a fit may go and nothing about the objective. A second declared request stands beside it (issue #502): a single-level fit with
fewer subjects than Omega has free coordinates is refused before its first evaluation, and
`FitConfig::allow_fewer_subjects_than_omega_coordinates` (`--allow-fewer-subjects-than-omega-coordinates`) lets it run,
named in the result's boundary diagnostics, with its uncertainty never qualified. With the factor carried,
the single-level Laplace closures eliminate each subject's random effects in the basis that moves with Omega's chart,
`eta = B(c) w` (`mantra-information/src/moving_basis.rs`), in which Omega enters through the point the observation
term is evaluated at and no term is of the order of an inverse pivot; a conditional mode is handed from its search to a
closure in the search's own whitened coordinates (`SubjectEvaluation::eta_whitened`). Evidence:
`validation/positive_definiteness/README.md` and `validation/omega_conditioning/README.md`.

A `generic_ode`-backed model now supports value simulation (any policy), first-order forward
sensitivities in `[fixed_log; eta]` coordinates (any policy), `DampedNewton` *and* `FisherScoring`
conditional-mode `eta_hat` estimation, the top-level
`evaluate_subject`/`evaluate_population`/`LaplaceContinuous` objective under either eta-optimizer
mode — both through the same crate-root entry points every kernel uses, with no separate `ode`-
module conditional-mode path — and the joint `[fixed_log; eta]` second-order gradient/Hessian
(`conditional_nll_joint_gradient_hessian`, and through it
`mantra_information::subject_implicit_function_theorem_closure`) — the same seeded-state technique
extended from eta-only to the wider `p + q` dimension is exactly what all of these need, with no
new solver machinery beyond a wider seeding function
(`mantra_engine::ode::seed_joint_second_order`). The joint third-/fourth-order closure
(`conditional_nll_joint_higher_order_derivatives`, described next) — needed for the Laplace
log-determinant's own `theta`-sensitivity
(`mantra_information::subject_laplace_implicit_function_theorem_closure`/
`population_laplace_nll_implicit_function_theorem_closure`) and, through it, `mantra-fit`'s
gradient/curvature and `mantra-information`'s observed-information reports — is likewise supported
for `generic_ode`, via `mantra_engine::ode::solve_ode_segment_higher_order`'s same seeded-state
technique at fourth order. `HigherOrderDual` and the augmented diffsol state both store third- and
fourth-order derivatives by canonical non-decreasing multi-index. This is exact because mixed
partials are permutation-invariant (Clairaut's theorem), while reducing storage from $n^3+n^4$
to ${n+2 \choose 3}+{n+3 \choose 4}$. Ownership-aware arithmetic and scalar composition reuse
these packed buffers; the public tuple-indexed derivative API remains unchanged. The representation
dimension is $n_{\mathrm{per\ subject}}=p_\theta+r_\sigma+q_\eta$ for each subject's
`[fixed_log; residual_log; eta_i]` carrier—not $p_\theta+r_\sigma+Nq_\eta$. Subject closures are
evaluated separately and summed, so $N$ patients increase work and concurrency-dependent peak
memory but not one carrier's dimension. It is also not the total outer manifold dimension
$D=p_\theta+\dim(\Omega)+r_\sigma$, because the population random-effect covariance $\Omega$ chart
derivatives are applied separately by the IFT matrix calculus. Here $q_\eta$ is both the length of
each subject's $\eta_i$ vector and the row/column dimension of $\Omega$; a diagonal $\Omega$ has
$q_\eta$ fitted variances, while a dense one has $q_\eta(q_\eta+1)/2$ fitted covariance
coordinates. $\sigma$ denotes residual variance/error-model parameters; realized
observation errors $\epsilon$ are not derivative coordinates. Neural weights used as structural
population fixed effects $\theta$ therefore increase $n$ directly.

The representation is practical for the current exact Laplace closure, but its quartic asymptote remains a declared
boundary: neural-scale models require matrix-free directional derivatives, implicit-adjoint/reverse
products, or an explicitly named approximation rather than materialized full third-/fourth-order
tensors (see `validation/profiling/README.md`). For declared networks (issue #56) the first of
these is the `network_reverse` realization of the implicit-adjoint gradient (issue #103,
`docs/neural-networks.md`): the weights leave the jet, and their block is a forward-over-reverse
sweep of the network contracted with the adjoint's own weights.

A third component executor, `mammillary_linear` (issue #32,
[`validation/mammillary/README.md`](../validation/mammillary/README.md)), is a second concrete
instance of the same component contract, but on the *other* side of the design space from
`generic_ode`: rather than integrating a numerical solver, it is a closed-form kernel generic over
the same `DualNumber` trait the one-compartment kernel already uses, so it gets exact
first-through-fourth-order sensitivities "for free" from the same propagation-kernel-instantiated-
at-different-orders pattern `propagate`/`simulate_subject_forward` established, with zero new
derivative code. The central+peripheral rate matrix's characteristic polynomial is solved via
closed-form quadratic/cubic/quartic root formulas (the Abel-Ruffini theorem bounds this at 3
peripheral compartments — a mathematical limit, not an engineering one) and propagated via
Sylvester's spectral-projector formula; both steps are dimension-generic, so the *only*
peripheral-count-specific code is root-finding itself. The authored component and its execution
backend are separate artifacts of compilation (issue #92): `CompiledMammillaryLinear::backend`
is `AnalyticalSpectral` up to three peripherals and `MatrixExponential` past them, decided from
the compiled structure and reported as a plan notice. The kernel reads it in one place,
`mammillary::Disposition::propagator`: a segment step and an absorption-history response ask the
propagator, which is either the spectral modes or the rate matrix whose exponential
`mantra_engine::mammillary_exponential` takes (reusing the Padé primitive the authored
`matrix_exponential` kernel steps with). Everything else — events, routes, reset, re-evaluation
points, histories, read-out — is above it, so no consumer inspects the source graph to learn the
backend. `mammillary_linear` and `generic_ode`
together demonstrate the contract's two intended shapes: a closed-form kernel that reuses the
one-compartment kernel's own AD machinery unchanged, and a numerical-solver kernel that needed its
own (diffsol-specific) sensitivity story — both producing the identical coordinate-declared output
shape every downstream algorithm (`mantra-information`, `mantra-fit`, `mantra-geometry`, the CLI)
consumes without a third code path.

The conditional-mode objective \(Q_i(\eta)\)'s gradient and Hessian in \(\eta\) extend this same
contract to second order: a shared `DualNumber` abstraction (`mantra-model`) produces a value,
gradient, and — where second order is needed — Hessian per prediction in the same declared
coordinate order, and a closed-form per-record likelihood-derivative table
(`mantra-engine::likelihood_derivatives`) composes with it via the chain rule to assemble
`conditional_nll`'s exact gradient and Hessian, including the Laplace \(\tfrac12\log|H_i|\) term,
with no finite differencing anywhere in the chain. Like the first-order contract, this is a
coordinate-declared component contract, not one-compartment-specific machinery — and `generic_ode`
now participates in it fully (see above): its post-convergence Laplace log-determinant term and the
population-level joint `[fixed_log; residual_log; eta]` closure both get their eta-Hessian from the
forward-over-forward augmented-diffsol design issue #30 adds, since diffsol's own first-order-only
public API does not provide one natively.
An algorithmically independent finite-difference oracle and published step-size error grids
(`validation/derivatives/`) validate the exact path. The population-level fixed-effect/Omega/
residual gradient/Hessian closure, including the Laplace \(\tfrac12\log|H_i|\) term's exact
`theta`-sensitivity, is exact end to end via the implicit function theorem
(`mantra_information::population_laplace_nll_implicit_function_theorem_closure`), extending the
same `DualNumber` contract to a fourth-order type (`mantra_model::HigherOrderDual`) for the
log-determinant's third/fourth-order sensitivity — wired into `mantra-fit`'s
`block_gradient`/`block_diagonal_curvature` and `mantra-information`'s
`PopulationObservedHessian`/`SubjectScoreOuterProduct`, replacing their former finite-difference
implementations. No finite differencing remains anywhere in this chain.

An expression that reads the model's own variability (the `omega` and `sigma` leaves, issue #97) puts
`Omega` and the residual scale into the structural prediction, which the closure above otherwise takes
to be free of both. The chain stays exact by promoting each read to a coordinate the unchanged
machinery already differentiates and folding it back: a `sigma` read gets a shadow `fixed` coordinate
seeded through the residual coordinate's own chart, folded onto that coordinate at orders 2-4 inside
`mantra-engine`'s joint derivative functions; an `omega` cell becomes an identity-chart fixed
coordinate, and `mantra-information::omega_cell_fold` composes the closure's partial gradient and
Hessian with the cell functions' first and second log-Cholesky chart derivatives (the crate that owns
the covariance chart, so `mantra-model` needs no third/fourth-order chart derivatives). The same fold
serves the dense closure, the implicit-adjoint gradient, the matrix-free Hessian-vector operator and the
simultaneous optimizer's joint blocks. Paths it does not carry reject a read by name
(`docs/model-ir.md`, `validation/omega_sigma_leaves/`).

For consumers that request only the full `LaplaceContinuous` gradient, runtime policy may opt into
`laplace_gradient_backend: implicit_adjoint` (issue #36). This computes the identical exact
differential with one conditional-mode adjoint solve per subject, carries structural derivatives
only through third order, and does not materialize `d(eta_hat)/d(theta)` or the population
Hessian. The policy default is `auto` (issue #253): `fit_with_optimizer` resolves it to
`implicit_adjoint` for a `generic_ode` plan under `bfgs`/`lbfgs`/`rbfgs` (2.5-6x faster there, measured in
`validation/generic_ode_speed/`) and to `full_implicit_closure` for everything else, so `rtr` (whose
matrix-free Hessian action makes the adjoint 3.5-4x slower), the remaining optimizers,
`eta_predictor != off`, `population_mixture` plans and every analytical or matrix-exponential kernel run
exactly as before; an explicit choice is never overridden, and the concrete backend is reported in
`FitResult::laplace_gradient_backend`. Observed-Hessian consumers (information, uncertainty, geometry) treat
`auto` as `full_implicit_closure` and always retain the fourth-order full closure. The adjoint result is a covector in the declared parameter charts and
is kept separate from any expected/observed information metric used by an optimizer or geometry
analysis. An opt-in geometry diagnostic reports the dual-metric magnitude and angle of the
published STOP approximation's omitted EBE-sensitivity correction, but never selects that
approximation automatically. See `validation/adjoint_laplace/`.

Two further `rtr` speed policies are opt-in and off by default (issue #256, measured in
`validation/generic_ode_speed/README.md` 5.13 and 5.18). `rtr_curvature: adaptive` builds the
trust-region model without the log-determinant curvature (the costliest term, a fourth-order jet per
subject) until three consecutive accepted steps mispredict the gradient change by more than 10%, then
switches to the exact Hessian; reported uncertainty always uses the exact Hessian. `eta_predictor:
accepted_step` starts each trial's conditional-mode search from the implicit-function prediction
`eta_hat + (d eta_hat / d theta) * step`. They compose, run under the verified-mode scope, and are
rejected (not ignored) where nothing would read them: `rtr_curvature` outside `rtr`, with
`implicit_adjoint` and with `population_mixture` plans, and `eta_predictor` under `joint_simultaneous`. On the `generic_ode` FeRx cases they cut fit wall time by about 12-13%
(adaptive) and 6-7% (predictor) against `exact`; together they bring `rtr` to about 1.03x and 1.08x of
FeRx's median there. Neither is a default because neither is bit-identical to `exact`/`off`: adaptive
errored on one analytic start (`warfarin_ss_prehistory`), and the predictor changed the convergence flag
on 2 of 41 analytic case/start pairs.

**Initial state and reset events (issue #105).** A component's `initial_state` compiles into
`ExecutableModelPlan::initial_state`, indexed against `CompiledComponent::compartment_names` — the
single authority on compartment naming and order for every kernel. It is evaluated by
`ExecutableModelPlan::initial_state_forward`, generic over `DualNumber`, on the *same* seeded
`fixed`/`random` maps each derivative style already builds for its individual parameters
(`mantra_engine::initial_state` only chooses the seeding per style), so a parameter-valued baseline
carries exact sensitivities at every order through the existing chain rule rather than through a
second code path. Kernels receive the result as `&[Option<T>]` (`None` = exact zero) and reuse it at a
`reset` event, which is why a baseline is evaluated once per seeding and never re-derived. Kernels
with no persistent state (`transit_absorption_linear`, `mammillary_linear` absorption dosing) carry
the baseline as an initial vector at a reference time and treat a full reset as restarting that
reference and dropping the dose history. Under occasion-level effects a baseline is re-evaluated
with the *active* occasion's kappa at time zero (the first record's occasion) and at every `reset`
(the occasion that record belongs to); a plain occasion switch carries amounts over and does not
redraw them. `iov_lumped` masks the inactive groups' etas (and their transforms) out of the baseline
exactly as it does out of the individual parameters. Each occasion-aware kernel evaluates the
baseline through the same local seeding and slot map as that occasion's individual parameters.

**Model-sourced dose values (issue #99).** Static lowering (`mantra_data::lower_doses_for_execution`)
turns a dose into bolus/infusion boundary actions before any state exists, so a model that declares
`dose_values` takes a different route: `mantra_data::nominal_events_for_execution` keeps each unified
`Dose` record at its nominal time and `mantra_engine::dose_events::EventScheduler` orders the stream
with the same total order as static lowering (`execution_order`). A kernel's event loop propagates to
the nominal time, hands the current compartment amounts to `EventScheduler::settle`, and receives the
dose's action (bolus, extravascular, infusion start/stop) with derivative-carrying quantities; a dose
with a positive lag, and the stop of an infusion, are queued and re-enter the order at their shifted
time. Event times are `EventTime` values that carry a derivative only when they depend on a model
parameter, so a model without `dose_values` never enters the dual-time arithmetic and keeps its
existing bitwise behaviour. `DoseContext` is seeded per derivative style exactly like
`initial_state`, and event-scoped individual parameters are evaluated per event by
`ExecutableModelPlan::evaluate_individual_with_state` with the kernel's compartment amounts as the
`State` map. The plan records which parameters are event-scoped (`event_scoped_parameters`) so every
up-front evaluation sweep skips them.

**Model-triggered events (issue #194).** A model's `model_events` rules generate events at model-computed
times. The `generic_ode` loops are not driven by `EventScheduler` (they iterate the statically lowered
events plus a breakpoint queue, and every moving instant already reaches them through
`switch_jumps::Jumps`), so the generated schedule (`mantra_engine::model_events::resolve_schedule`, a pure
function of plan, canonical events and parameters, in the total order `(time, priority, rule position,
ordinal, firing)`) feeds that queue: each applied event is a stop and a `GeneratedJump` crossed by the same
flow composition as a moving switch, exact at every derivative order. A closed-form kernel taught rules
later pushes the same entries into the scheduler heap under the same key. A tie with any supplied record is
refused by name; a generated entry never carries a source row of its own.

The occasion-aware and `iov_lumped` loops run through the same scheduler
(`occasions::OccasionFeed`, over `dose_events::events_for_execution`: the lowered stream for a model
without `dose_values`, the nominal one otherwise). A popped step's occasion group is looked up by its
source row in the *nominal* schedule, so a dose, its lagged start and its infusion stop all belong to the
dose record's own occasion; the loop still owns the group switch (integrate the outgoing interval under the
outgoing group, then reseed). Each group has its own `DoseContext`, built by the seed builder that also
serves that group's baseline (`ExecutableModelPlan::seeds_with_kappa_*` / `seeds_masked_*`) in the loop's
local coordinate and then embedded through the loop's own slot map and grading (`DoseContext::embedded`);
an `iov_lumped` group's context also evaluates against the transform-masked plan
(`DoseContext::with_plan`). The scheduler's cache of non-event-scoped individual values is keyed by
`(group, id)`. Only the magnitude slots (`amount`, `bioavailability`) are resolved this way; lag, rate and
duration are compile errors under occasion effects.

The absorption-history kernels take a different route because their state is a dose *history*, not
compartments. `mammillary_linear` `absorption` dosing resolves each `Dose` record into a `ResolvedDose`
(`mammillary::resolve_history_entry`: the absorption model's own sources, an event-scoped one evaluated from
`pre_dose_amounts`) that is pushed onto the history and never re-resolved; `transit_absorption_linear` has a
separate resolving path (`transit_absorption::simulate_subject_resolving`, taken when
`resolves_doses_at_execution`) over the unpruned history (the lowered path prunes only by a proven 1e-15 bound, issue #196), so a model without an event-scoped or model-sourced
dose quantity keeps the statically lowered path bit for bit (pinned by
`tests/absorption_history_golden.rs`). The scheduler only orders records here (`Slot::Deferred`); the lag is
part of the response, not a delayed event. `CompiledComponent::state_read_names` extends `compartment_names`
with the readable absorption stages and `unabsorbed`; the readable-not-resettable split keeps `reset` and
`initial_state` on `compartment_names`. The stage amounts are the closed forms of
`mammillary::absorption_stage_amounts` and, for transit, explicit `transit_1..N` or the regularized upper
incomplete gamma (`transit_absorption::upper_incomplete_gamma_regularized`, generic over the derivative type).

**Full generic unification of the per-kernel accessor layer (issue #214).** The `KernelDispatch`
trait (`mantra-engine`) already virtualized *kernel-kind* dispatch into one call per derivative
order; issue #214 closed the remaining axis, *derivative order*, on the `mantra-model` side it
called into. `matrix_exponential` and `generic_ode` already showed the target shape — one method
generic over `T: DualNumber` per kernel, fed by a small set of order-specific (not kernel-specific)
seeding functions. The other five kernels (`one_compartment_linear`, `mammillary_linear`,
`one_compartment_michaelis_menten`, `one_compartment_zero_order_elimination`,
`transit_absorption_linear`) each had 5-6 hand-written, near-duplicate methods, one per order. Both
axes now use that same shape everywhere: `ExecutableModelPlan::seed_value`/`seed_fixed_and_random`/
`seed_eta_second_order`/`seed_joint_second_order`/`seed_joint_higher_order_through_directed`
(`mantra-model/src/seeding.rs`) are the canonical, kernel-agnostic seeders — moved down from
`mantra-engine::ode`, which held the only non-duplicated copies, and extended with optional
`kappa`/`masked_indices` parameters covering the occasion-level (issue #52) and `iov_lumped`
(issue #183) cases that already existed per kernel. Each kernel now has exactly one generic
evaluator (`individual_values_forward`, `mammillary_values_forward`,
`michaelis_menten_values_forward`, `zero_order_elimination_values_forward`,
`transit_absorption_values_forward`), and `IndividualValues<T>` replaced five bespoke non-generic
structs the same way `TransitAbsorptionValues<T>`/`MatrixExponentialValues<T>` already were. Value
order is `T = ForwardValue` at dimension 0 for every kernel, matching `matrix_exponential`'s and
`generic_ode`'s existing convention, retiring the separate plain-`f64` fast path the other five used
to have; this is a refactor-only, bit-for-bit-verified change (CLI output diffed byte-for-byte
before/after across all five kernels at every order, including at large scale). The joint-higher-order
occasion-kappa/masked seeding already lived in kernel-agnostic, covariate-aware helpers
(`joint_higher_order_seeds`/`joint_higher_order_seeds_masked`/`joint_higher_order_seeds_with_kappa`)
and was left as is rather than folded into `seeding.rs`'s bare (covariate-unaware) seeders, which
exist only to match `generic_ode`'s own covariate-handling convention.

## Model composition (issue #34)

A composition is compile-time graph construction, never one executor calling another:
`mantra_model::composition::flatten` turns a `mantra.model-composition/v1alpha2` document (`v1alpha1` still read) and its
child packages into one ordinary `ModelPackage` with a single `generic_ode` component, which then
compiles to an `ExecutableModelPlan` like any other. Every consumer below runs on it unchanged.
The pipeline is: verify each child's pinned semantic hash; lower an analytical component to the
ODE it solves (`composition::lower`, held to the closed forms); namespace every id through one
table of expression nodes (`composition::rename`, held equal to the grammar by a test); resolve
links through output ports (refusing algebraic loops and recording feedback); concatenate states,
endpoints and parameters; merge the random effects into one block-diagonal block; compile the
result as a guard. The record (`mantra.composition-record/v1alpha2`) maps every id back to its
child. See [`model-composition.md`](model-composition.md).

## Execution (issue #17)

How a result is computed is separate from what is computed, and is runtime policy: it is never in
a model package or a hash. [`execution-contract.md`](execution-contract.md) is the contract.

- `mantra-exec` is the only crate that depends on rayon. `scope` opens a parallel region under a
  thread request, `map`/`try_map` run a leaf axis (subjects, groups) in index order, and
  `map_outer` runs an axis of tasks that fan out in turn (replicates, draws, points, candidates).
- A run prepares its population once (`mantra-engine::prepared`), and a kernel pass can carry
  several subjects, quadrature nodes or mixture classes in lanes (`RuntimePolicy.lanes`, opt-in).
  Neither changes a bit of a result.
- `RuntimePolicy.execution.numerical_mode` is `strict` by default: every sum is a left fold in
  canonical order. The opt-in `relaxed` mode sums the population objective and its exact
  derivatives over subjects as a fixed pairwise tree, through the one
  `mantra_exec::reduce::Accumulator`; it is the same at every thread count, differs from `strict`
  in the last bits, and a fit under it says so in its result.
- `mantra_exec::backend` is the boundary a backend other than this process would implement: typed
  operations over flat buffers, capability negotiation, one status per logical item, a declared
  reduction and precision, and no silent fallback. Only a host backend exists; importance
  sampling's weight normalisation is the one request made through it.

## Decision analysis (issue #66)

## Output traces

`mantra-engine::output_trace` (issue #100) is a detachable request/report pair
(`mantra.output-trace-request/v1alpha1`, `mantra.output-trace-report/v1alpha1`, CLI
`mantra outputs MODEL EVENTS REQUEST`). It reads state amounts, endpoint predictions, parameters,
latent values, record log-likelihoods and closed post-processing expressions at selected source
records (`events` schedule, `record_side`) and arbitrary times (`times` schedule, `event_side`),
through the same kernels as ordinary predictions: each requested row becomes a runtime-only
`analysis_probe` in the subject's own event stream, so a subject executes once however many
quantities are asked for. Contexts are explicit: `typical_for_subject` (zero latents, the subject's
declared covariates still apply), `explicit_latents`, and `conditional_modes` from an
`evaluate-population` JSON passed with `--evaluation`; subject and run objective quantities are
copied from that artifact, whose model/event stamp is verified, and are an error without it.
Executable scope: subject-level effects on every kernel, group-only models on every kernel, and
occasion/period levels (with or without a group vector) and `iov_lumped` etas on the kernels their
execution paths implement (occasion execution, values and the full-scope second-order pass, covers every kernel except a transit with no finite stage state, an explicit rejection). See
[`output-traces.md`](output-traces.md).

`mantra-design` sits downstream of the derived-metrics layer in `mantra-engine`: a decision request
resolves against typed dose tags, subject ids and declared covariates, materialises an ordinary
candidate event document per choice, and scores it with `compute_derived_metrics`. Decisions never
enter the model package or its hash; see [`decision-analysis.md`](decision-analysis.md).

## Evaluation at a point (issue #248)

`mantra evaluate-point MODEL EVENTS --point P.json --chart natural|fit [--output FILE]`
(`mantra-cli`'s `evaluate_point_cli.rs`) evaluates a single-level model's `LaplaceContinuous`
objective at a declared point, for a comparison with another engine one point at a time. The point
(`mantra.evaluation-point/v1alpha1`) carries optional natural `parameters` by id and the
subject-level block's `covariance`, which replace the package's as the FeRx cases' `mantra` entry
does (`validation/ferx/cases/*/points.json`); an id the model does not declare, or one that is not a
free coordinate, is refused by name, and a covariance replaces a declared factor too. Its `eta` is
`zero`, `mode` or a vector per subject id; a subject the map does not name is an error. The report
(`mantra.point-evaluation/v1alpha1`) names its objective from `mantra_model::LAPLACE_CONTINUOUS_NAME`
and its chart, and gives:

- per subject, `Q_i` (the records' negative log-likelihood plus the normalized Gaussian prior of
  eta), the eta used, and the exact eta score and Hessian (`conditional_nll_gradient_hessian`), in
  the model's declared eta coordinates (`eta_chart: declared_eta`, `eta_ids`);
- for the population, the objective, its exact gradient by the implicit adjoint and its observed
  Hessian by the implicit function theorem, each at every subject's conditional mode whatever the
  point's `eta` says, with every coordinate named. `fit` is the fitting chart (`log_CL`, ...,
  `omega_log_cholesky_a_b`); `natural` is the declared values and the covariance's free cells
  (`omega[ETA_V,ETA_CL]`), by the full chain rule `g_x = J^-T g_c`, `H_x = J^-T (H_c - sum_k g_x,k
  d2 x_k/dc2) J^-1`. A point where `J` is singular (a `nonnegative` parameter at zero) is refused
  by name. The chart is never defaulted.

A fixed-effects model, occasion-, period- and group-level effects, non-subject residual-effect
bindings, a population mixture, FREM and model-triggered events are refused by name before any
work. Unconverged and damped subjects are listed. Evidence: `crates/mantra-cli/tests/
evaluate_point_cli.rs` holds both charts' gradient and Hessian, and each subject's eta score and
Hessian, to central differences of the command's own values.

## Identifiability assessment (issue #61)

`mantra-identifiability` holds `mantra.identifiability-request/v1alpha2` and `-report/v1alpha1`
(`mantra identifiability`). It classifies the eigen-directions of a *named* information operator from
`mantra-information` as null, weak or informed, using the shared `mantra-geometry` eigensolver, and adds a
seeded point audit (principal angles between subspaces), a bounded alternative-solution probe (reusing
`mantra-explore`'s Sobol' and minimizer) and a post-fit mode that consumes a `FitResult` through
`mantra_fit::compile_fitted_plan`. It is a separate artifact: it never enters the model package or its hash and
never states an unqualified "identifiable"; see [`identifiability.md`](identifiability.md).

`mantra-screening` (issue #50) holds `mantra.screening-request/v1alpha1`, the shipped mechanism
catalog, the candidate graph and `mantra.screening-report/v1alpha1` (`mantra screen-models`). It is
an orchestrator over ordinary compiled packages: candidates are built through `mantra-authoring`'s
operations and `mantra-model`'s composition, every evidence stage reuses a named artifact of the
crates below it (information, identifiability, geometry with its probes, fit, uncertainty, the
project comparison's body), and a versioned pure policy decides from the frozen ledger. Maturity is
`research_fixture`; see [`model-screening.md`](model-screening.md).

## Sampling design (issue #45)

The same crate holds a separate artifact for experimental design: `mantra.experimental-design-request/v1alpha3`
and `-report/v1alpha1` (`mantra_design::sampling`, `mantra design-sampling`). It chooses observation times by
D-optimality over the declared `IndividualExpectedFimAtEtaZero` object, searching on the shared `rtr_core`
trust-region core over an ordered-simplex chart. It is not a decision request and never enters the model
package or its hash; see [`experimental-design.md`](experimental-design.md).

## Extending the fitters

`mantra-fit` keeps optimizer names and capabilities, run bookkeeping, the line search, the
trust-region loop, the coordinate layout, metric assembly and the uncertainty pipeline in one
module each. One fit serves every latent structure (issue #185, `mantra_fit::any_fit`): the plan's
structure (`mantra_engine::latent_structure`: single-level, occasion, group, group chain, group and
occasion) picks the fitter, a single-level plan the catalogued optimizer asked for and any other
plan its structure's trust-region fitter, which `rtr` names; the result carries the structure as its
`latent_structure` tag. [`extending-optimizers.md`](extending-optimizers.md) and
[`extending-parameter-blocks.md`](extending-parameter-blocks.md) say what a new optimizer,
capability, parameter block or latent structure has to touch.

## Owners of shared contracts (issue #339)

[`code-harmonization-g3.md`](code-harmonization-g3.md) records the owner of each cross-cutting
contract, the duplicates found against them and what was done with each. The census
(`validation/scripts/code_harmonization_census.py --check`, in `just check`) keeps the routing and
mirror rules. The main owners are:

- **Objective identity:** `ApproximationKind::declared_objective_name` and
  `PopulationObjective::declared_name`, with the flag lists from `PopulationObjectiveChoice`.
- **Fit documents:** `mantra_fit::stage::FitDocument`, with bundles read by artifact kind.
- **Structured result tails:** `mantra_fit::finalize`.
- **Conditional-Hessian verdict:** `mantra_engine::prior_whitened_curvature::BlockAuditVerdict`.
- **Numerical primitives:**
  - `mantra_model::cholesky` and `mantra_model::eigen`;
  - `mantra_engine::prior_whitening::inverse_from_cholesky`;
  - `mantra_engine::dense`, for nalgebra callers;
  - `mantra_model::gauss_hermite`;
  - `mantra_types::quantile` and `mantra_types::math::log_sum_exp`;
  - `mantra_model::special::erf`;
  - `mantra_engine::diagnostics::refined_standard_normal_quantile`;
  - `mantra_data::replication`.
