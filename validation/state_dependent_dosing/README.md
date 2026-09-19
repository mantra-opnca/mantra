# Model-sourced dose values and event-scoped parameters (issue #99)

A model may source any dose quantity (`amount`, `rate`, `duration`, `lag`, `bioavailability`) from an
individual parameter through the top-level `dose_values` block, and an individual parameter may read
`State` (an *event-scoped* parameter), evaluated at the nominal time of the consuming dose from the
pre-dose compartment amounts. See [`docs/model-ir.md`](../../docs/model-ir.md) for the grammar and
[`docs/architecture.md`](../../docs/architecture.md) for the execution route. The alternative the issue
names — a `generic_ode` model reading the state continuously — is a different scientific model; this
capability is the discrete, dose-instant one.

## Evidence

| Invariant | Oracle (shares no algorithm with the code under test) | Test |
|---|---|---|
| F is read from the state *before* the dose is added, at every dose (not cached from the first) | Hand-derived piecewise closed form of the linear one-compartment system | `state_dependent_dosing::bioavailability_reads_the_pre_dose_amount_at_every_dose` |
| A lag is evaluated at the *nominal* time and shifts the whole dose | Same closed form with hand-scheduled dose times | `lag_is_evaluated_at_the_nominal_time_and_shifts_the_dose` |
| F and lag compose from one pre-dose state | Hand-walked event list | `bioavailability_and_lag_compose_from_the_same_pre_dose_state` |
| Infusion: state-dependent F, lag **and duration** | Fixed-step RK4 of the ODE with hand-applied rate changes | `state_dependent_dosing_kernels::iv_infusion_with_state_dependent_f_lag_and_duration_matches_rk4` |
| `mammillary_linear` depot dosing reads central *and* depot amounts | RK4 of the 3-state linear system | `mammillary_depot_reads_central_and_depot_amounts_like_rk4` |
| Michaelis-Menten and zero-order elimination (nonlinear) | RK4 / exact clamped depletion | `michaelis_menten_…_match_rk4`, `zero_order_elimination_…_match_rk4` |
| Depot `dose_fraction` reading the amounts still in other depots (transitively event-scoped `FR2 = 1 - FR1`), first-order sensitivities to eta and to log D50 | RK4 of the 3-state linear system; a fixed 50/50 control that must differ | `depot_dose_fractions_can_read_the_amounts_still_in_other_compartments` |
| `generic_ode` bolus magnitude at value, first, second and third order | Closed-form piecewise oracle; finite differences | `generic_ode_bolus_magnitude_reads_the_pre_dose_state_at_every_order` |
| Event-scoped values at observation-like records | Closed-form F trajectory | `event_scoped_values_are_available_at_observation_records` |
| `matrix_exponential` bolus and infusion doses | RK4 of the 2-compartment system | `matrix_exponential_bolus_and_infusion_doses_match_rk4` |
| Sensitivities flow through the state-dependent magnitude **and the dose timing** (dual event times) | Central finite differences of the value path, per eta and per fixed effect (log coordinate) | `first_order_sensitivities_match_finite_differences_through_state_and_timing` and the per-kernel tests |
| Second-order Hessian, and the joint second/third-order paths, agree with the lower orders | Finite differences of the first-order gradient; eta block of the joint path | `second_order_sensitivities_match_finite_differences_of_the_gradient`, `third_order_path_agrees_with_first_order_through_dual_timing` |
| A literal model lag equals the same lag recorded on events | The unchanged static-lowering path | `a_literal_model_lag_equals_the_same_lag_recorded_on_events` |
| A recorded value for a model-sourced slot is an error, not a merge | — | `a_recorded_value_for_a_model_sourced_slot_is_an_error_not_a_merge` |
| Event-scoped parameters are rejected in continuous contexts, when no dose consumes them, and for unknown compartments; unsupported kernels reject explicitly | — | the `…_rejected…` tests |
| The declared compartment-name authority never drifts from the compiled kernel's | `CompiledComponent::compartment_names` | `declared_compartment_names_agree_with_the_compiled_kernel` |

Every commit: `cargo test -p mantra-engine --test state_dependent_dosing --test state_dependent_dosing_kernels`.
`just validation` also simulates [`fixtures/iv_state_dependent_dose.model.json`](fixtures/) through the CLI
into `reports/predictions.json`.

## Scope and explicit rejections

Supported kernels: `one_compartment_linear`, `mammillary_linear` (`direct`, `depot`),
`one_compartment_michaelis_menten`, `one_compartment_zero_order_elimination`, `matrix_exponential`, at
value, first, second (eta-only and joint) and third order, with differentiable dose timing (lag,
infusion duration). `generic_ode` supports state-dependent bolus **magnitude** (`amount`,
`bioavailability`) on the value/first/second/higher-order forward paths; lag, rate, duration and
infusion sources are rejected there because event-time sensitivity and infusion terms do not reduce to a
boundary jump. A `mammillary_linear` depot's `dose_fraction` may also be event-scoped (per-dose routing between depots). Rejected with a path- or kernel-named error, never silently ignored: the `generic_ode`
checkpointed adjoint and directional paths, `mammillary_linear` `absorption` dosing and
`transit_absorption_linear` (their state is a superposed dose history that already owns these slots; the
absorption-stage amounts are not yet addressable compartments), and occasion-level random effects /
`iov_lumped`.

Observation-time and reset-time evaluation of an event-scoped parameter is available through
`mantra_engine::simulate_subject_with_event_scoped_values` (analytical kernels, value-level; a
`generic_ode` model integrates its observation records in one continuous run and is rejected
explicitly). No scientific consumer exists for it until `State` references are allowed in
likelihood/output expressions, which is deliberately out of scope here.
