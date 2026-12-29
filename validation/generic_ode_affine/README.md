# `generic_ode` dynamics affine in their state (issue #139)

Many `generic_ode` models are linear systems written as ODEs: a two-compartment disposition, a
depot feeding a central compartment, an effect compartment, a turnover returning to baseline. Their
right-hand side is `y' = A y + b`, with `A` and `b` functions of the parameters, random effects and
covariates but not of the state. The matrix exponential propagates such a system exactly between
events, and MANTRA already has one (`matrix_exponential`, issue #37; the `mammillary_linear`
backend, issue #92). This layer is the evidence for whether compilation can **prove** that structure
from the derivative expressions and execute the component that way, with the model package and its
semantic hash unchanged.

## 1. The proof

`crates/mantra-model/src/affine_state.rs` rewrites each derivative symbolically into
`b_i + sum_j A_ij y_j`, or says by name why it cannot. The rules are structural:

| expression | affine when |
|:--|:--|
| `state` | always: coefficient one on its compartment |
| a leaf or subexpression that reads no state | always: a constant term |
| `add`, `subtract`, `negate` | every operand is affine |
| `multiply` | at most one factor reads the state |
| `divide` | the numerator is affine and the denominator reads no state |
| `select` (condition on data only, as the grammar requires) | both branches are affine; each coefficient becomes a `select` on the same condition |
| anything else (`exp`, `pow`, `abs`, `max`, ...) | it reads no state |

The degree is decided by structure, never by evaluating an expression: `pow(x, 1)` and `x * x / x`
are refused although their values are linear, and nothing is decided by sampling states. The
component must also keep `A` and `b` constant between the breakpoints the engine already segments
on, so two more cases are refused:

- a coefficient that reads a covariate declared with `smooth` imputation, directly or through an
  individual parameter: it changes continuously between events;
- a transit input, whose forcing is a continuous function of the time since each dose.

Step-imputed and categorical covariate series are accepted, because their values only change at
breakpoints.

The coefficients are kept as expressions over the leaves the derivatives read, and they are lowered
by the derivative tape's own builder (`build_generic_ode_tape`). `ExecutableModelPlan::
generic_ode_affine_forward` evaluates them with the tape executor at any derivative order, so no
operation is implemented twice. `inspect-model` reports the verdict under
`execution.components[].affine_in_state`.

The unit tests in the same module check each rule and each refusal. Every accepted case also
evaluates `A y + b` against the original derivative tape (value and gradient) at several states, so
a dropped, misplaced or mis-signed coefficient fails the test. Negating a coefficient wrongly was
confirmed to fail it.

## 2. Which checked-in models are affine

Every checked-in package with a `generic_ode` component, compiled by `mantra inspect-model`
(`validation/scripts/generic_ode_affine_evidence.py`, rerun by `just validation`):

<!-- generated:affine-survey-summary:begin -->
| verdict | packages |
|:--|--:|
| affine | 36 |
| affine, with constant input | 45 |
| not affine | 100 |
| does not compile | 3 |
| **total** | 184 |
<!-- generated:affine-survey-summary:end -->

<!-- generated:affine-survey-reasons:begin -->
| reason (a package may have several) | packages |
|:--|--:|
| product of state-reading factors | 12 |
| state in a denominator | 36 |
| nonlinear operation on the state | 8 |
| coefficient reads a smooth covariate | 10 |
| transit input | 9 |
| term reads the event time | 29 |
<!-- generated:affine-survey-reasons:end -->

![Survey of checked-in generic_ode packages](assets/affine_survey.svg)

<details>
<summary>Every package</summary>

<!-- generated:affine-survey-packages:begin -->
| package | compartments | verdict | detail |
|:--|--:|:--|:--|
| `fixtures/frem/linear_ordinal.model.json` | 2 | affine, with constant input | 0 rates, 2 constant terms |
| `fixtures/generic_ode_michaelis_menten_linear_algebra.model.json` | 1 | not affine | `linear_algebra` of the state in dCentral/dt |
| `fixtures/generic_ode_multi_route.model.json` | 3 | affine | 6 rates, 0 constant terms |
| `fixtures/generic_ode_multi_route_transit.model.json` | 1 | not affine | transit input |
| `fixtures/generic_ode_transit_fixed_n.model.json` | 1 | not affine | transit input |
| `fixtures/generic_ode_transit_savic_nonlinear.model.json` | 1 | not affine | state in a denominator in dCentral/dt; transit input |
| `fixtures/generic_ode_transit_shape_1_5.model.json` | 1 | not affine | transit input |
| `fixtures/hidden_markov_fev1_emission_treatment.model.json` | 1 | affine, with constant input | 0 rates, 1 constant terms |
| `fixtures/hidden_markov_shared_chain_bivariate.model.json` | 1 | affine, with constant input | 0 rates, 2 constant terms |
| `fixtures/neural_hybrid_ode.model.json` | 3 | not affine | `tanh` of the state in dCentral/dt |
| `fixtures/one_compartment_iv_bolus_michaelis_menten.model.json` | 1 | not affine | state in a denominator in dCentral/dt |
| `fixtures/reactions/binding.model.json` | 3 | not affine | product of state-reading factors in dL/dt; product of state-reading factors in dR/dt; product of state-reading factors in dC/dt |
| `fixtures/reactions/ligand_receptor_signal.model.json` | 4 | not affine | product of state-reading factors in dL/dt; product of state-reading factors in dR/dt; product of state-reading factors in dC/dt |
| `fixtures/reactions/reversible.model.json` | 2 | affine | 4 rates, 0 constant terms |
| `fixtures/two_compartment_iv_bolus.model.json` | 2 | affine | 4 rates, 0 constant terms |
| `fixtures/two_compartment_iv_bolus_correlated_etas.model.json` | 2 | affine | 4 rates, 0 constant terms |
| `validation/adppk_binding/fixtures/pooled.model.json` | 3 | affine | 5 rates, 0 constant terms |
| `validation/calibration_ladder/fixtures/tier0_normal_intercept_initial.model.json` | 1 | affine, with constant input | 1 rates, 1 constant terms |
| `validation/calibration_ladder/fixtures/tier0_normal_intercept_truth.model.json` | 1 | affine, with constant input | 1 rates, 1 constant terms |
| `validation/calibration_ladder/fixtures/tier6_mm_oral_sparse_initial.model.json` | 2 | not affine | state in a denominator in dCentral/dt |
| `validation/calibration_ladder/fixtures/tier6_mm_oral_sparse_truth.model.json` | 2 | not affine | state in a denominator in dCentral/dt |
| `validation/categorical_covariates/fixtures/initial_sex_categorical_generic_ode.model.json` | 1 | affine | 1 rates, 0 constant terms |
| `validation/categorical_covariates/fixtures/initial_sex_naive_generic_ode.model.json` | 1 | affine | 1 rates, 0 constant terms |
| `validation/categorical_covariates/fixtures/truth_sex_generic_ode.model.json` | 1 | affine | 1 rates, 0 constant terms |
| `validation/causal_er/fixtures/joint.intervention.model.json` | 2 | not affine | `exp` of the state in d__time_to_event::EVT/dt |
| `validation/causal_er/fixtures/joint.model.json` | 2 | not affine | state in a denominator in dB/dt; `exp` of the state in d__time_to_event::EVT/dt |
| `validation/clocks/fixtures/delayed_input.model.json` | 1 | not affine | term reads the event time in dA/dt |
| `validation/clocks/fixtures/moving_switch.model.json` | 1 | not affine | term reads the event time in dA/dt |
| `validation/clocks/fixtures/one_value.model.json` | 2 | affine, with constant input | 1 rates, 1 constant terms |
| `validation/clocks/fixtures/prehistory.model.json` | 1 | not affine | term reads the event time in dA/dt |
| `validation/clocks/fixtures/sine_elimination.model.json` | 1 | not affine | term reads the event time in dA/dt |
| `validation/clocks/fixtures/switch_recovery_jump_smoothed_start.model.json` | 1 | not affine | term reads the event time in dA/dt |
| `validation/clocks/fixtures/switch_recovery_jump_start.model.json` | 1 | not affine | term reads the event time in dA/dt |
| `validation/clocks/fixtures/switch_recovery_jump_truth.model.json` | 1 | not affine | term reads the event time in dA/dt |
| `validation/clocks/fixtures/switch_recovery_no_eta_t.model.json` | 1 | not affine | term reads the event time in dA/dt |
| `validation/clocks/fixtures/switch_recovery_start.model.json` | 1 | not affine | term reads the event time in dA/dt |
| `validation/covariate_trajectories/fixtures/exponential_curve_pk.model.json` | 1 | not affine | term reads the event time (`CL_i`) in dA/dt |
| `validation/covariate_trajectories/fixtures/linear_curve.model.json` | 1 | affine, with constant input | 0 rates, 1 constant terms |
| `validation/covariate_trajectories/fixtures/recovery/joint.model.json` | 1 | not affine | term reads the event time (`CL_i`) in dA/dt |
| `validation/covariate_trajectories/fixtures/recovery/joint_associated.model.json` | 1 | not affine | term reads the event time (`CL_i`) in dA/dt |
| `validation/covariate_trajectories/fixtures/recovery/joint_population.model.json` | 1 | not affine | term reads the event time (`CL_i`) in dA/dt |
| `validation/covariate_trajectories/fixtures/recovery/pk.model.json` | 1 | not affine | coefficient reads a smooth covariate (`CL_i`) in dA/dt |
| `validation/covariate_trajectories/fixtures/recovery/weight.model.json` | 1 | affine, with constant input | 0 rates, 1 constant terms |
| `validation/covariates_time_varying/fixtures/initial_covariate_generic_ode_smooth.model.json` | 1 | not affine | coefficient reads a smooth covariate (`CL_i`) in dCentral/dt |
| `validation/covariates_time_varying/fixtures/oracle_generic_ode.model.json` | 1 | affine | 1 rates, 0 constant terms |
| `validation/covariates_time_varying/fixtures/oracle_smooth_generic_ode.model.json` | 1 | not affine | coefficient reads a smooth covariate (`CL_i`) in dCentral/dt |
| `validation/covariates_time_varying/fixtures/oracle_smooth_log_generic_ode.model.json` | 1 | not affine | coefficient reads a smooth covariate (`CL_i`) in dCentral/dt |
| `validation/covariates_time_varying/fixtures/truth_generic_ode_smooth.model.json` | 1 | not affine | coefficient reads a smooth covariate (`CL_i`) in dCentral/dt |
| `validation/curvature_geometry/fixtures/pkpd_irm.model.json` | 2 | not affine | state in a denominator in dResponse/dt |
| `validation/derived_events/fixtures/oscillator.model.json` | 2 | affine | 2 rates, 0 constant terms |
| `validation/derived_metrics/fixtures/indirect_response.model.json` | 2 | not affine | state in a denominator in dResponse/dt |
| `validation/design_information/fixtures/lmm.model.json` | 1 | affine, with constant input | 0 rates, 1 constant terms |
| `validation/design_simest/fixtures/pkpd.model.json` | 2 | not affine | state in a denominator in dResponse/dt |
| `validation/differential_classes/fixtures/dde/delayed_inhibition.model.json` | 2 | not affine | `delayed` of the state in dR/dt |
| `validation/differential_classes/fixtures/pde/dirichlet_linear_16.model.json` | 16 | affine, with constant input | 46 rates, 2 constant terms |
| `validation/differential_classes/fixtures/pde/robin_zero_flux_michaelis_menten_16.model.json` | 16 | not affine | state in a denominator in du0000/dt; state in a denominator in du0001/dt; state in a denominator in du0002/dt; state in a denominator in du0003/dt; state in a denominator in du0004/dt; state in a denominator in du0005/dt; state in a denominator in du0006/dt; state in a denominator in du0007/dt; state in a denominator in du0008/dt; state in a denominator in du0009/dt; state in a denominator in du0010/dt; state in a denominator in du0011/dt; state in a denominator in du0012/dt; state in a denominator in du0013/dt; state in a denominator in du0014/dt; state in a denominator in du0015/dt |
| `validation/differential_classes/fixtures/pde/zero_flux_linear_16.model.json` | 16 | affine | 46 rates, 0 constant terms |
| `validation/differential_classes/fixtures/pde/zero_flux_michaelis_menten_manufactured_16.model.json` | 16 | not affine | term reads the event time in du0000/dt; term reads the event time in du0001/dt; term reads the event time in du0002/dt; term reads the event time in du0003/dt; term reads the event time in du0004/dt; term reads the event time in du0005/dt; term reads the event time in du0006/dt; term reads the event time in du0007/dt; term reads the event time in du0008/dt; term reads the event time in du0009/dt; term reads the event time in du0010/dt; term reads the event time in du0011/dt; term reads the event time in du0012/dt; term reads the event time in du0013/dt; term reads the event time in du0014/dt; term reads the event time in du0015/dt |
| `validation/differential_classes/slices/sde/oral_process_noise.model.json` | 2 | affine | 3 rates, 0 constant terms |
| `validation/execution/fixtures/stiff_binding.model.json` | 3 | not affine | product of state-reading factors in dLigand/dt; product of state-reading factors in dReceptor/dt; product of state-reading factors in dComplex/dt |
| `validation/execution/fixtures/stiff_binding_64x.model.json` | 3 | not affine | product of state-reading factors in dLigand/dt; product of state-reading factors in dReceptor/dt; product of state-reading factors in dComplex/dt |
| `validation/execution/fixtures/stiff_binding_64x_start.model.json` | 3 | not affine | product of state-reading factors in dLigand/dt; product of state-reading factors in dReceptor/dt; product of state-reading factors in dComplex/dt |
| `validation/execution/fixtures/stiff_binding_8x.model.json` | 3 | not affine | product of state-reading factors in dLigand/dt; product of state-reading factors in dReceptor/dt; product of state-reading factors in dComplex/dt |
| `validation/execution/fixtures/stiff_binding_8x_start.model.json` | 3 | not affine | product of state-reading factors in dLigand/dt; product of state-reading factors in dReceptor/dt; product of state-reading factors in dComplex/dt |
| `validation/execution/fixtures/stiff_binding_start.model.json` | 3 | not affine | product of state-reading factors in dLigand/dt; product of state-reading factors in dReceptor/dt; product of state-reading factors in dComplex/dt |
| `validation/ferx/cases/mm_oral_ode/mantra/model.template.json` | 2 | not affine | state in a denominator in dCentral/dt |
| `validation/ferx/cases/mm_oral_ode_default_solver/mantra/model.template.json` | 2 | not affine | state in a denominator in dCentral/dt |
| `validation/ferx/cases/pkpd_two_endpoint/mantra/model.template.json` | 2 | affine | 3 rates, 0 constant terms |
| `validation/ferx/cases/tier0_random_slope/mantra/model.template.json` | 1 | affine, with constant input | 0 rates, 1 constant terms |
| `validation/ferx/cases/warfarin_ode_laplace/mantra/model.template.json` | 2 | affine | 3 rates, 0 constant terms |
| `validation/ferx/cases/warfarin_ode_laplace_as_shipped/mantra/model.template.json` | 2 | affine | 3 rates, 0 constant terms |
| `validation/first_order_gaussian/fixtures/lmm.model.json` | 1 | affine, with constant input | 0 rates, 1 constant terms |
| `validation/first_order_gaussian/fixtures/lmm_optimum.model.json` | 1 | affine, with constant input | 0 rates, 1 constant terms |
| `validation/first_order_recovery/fixtures/development/lmm.model.json` | 1 | affine, with constant input | 0 rates, 1 constant terms |
| `validation/first_order_recovery/fixtures/held_out/lmm.model.json` | 1 | affine, with constant input | 0 rates, 1 constant terms |
| `validation/frem/longitudinal/fixtures/flat_trajectory.model.json` | 2 | affine, with constant input | 0 rates, 2 constant terms |
| `validation/frem/longitudinal/fixtures/linear_trajectory.model.json` | 2 | affine, with constant input | 0 rates, 2 constant terms |
| `validation/frem/longitudinal/fixtures/weight_pk/pk.model.json` | 1 | affine | 1 rates, 0 constant terms |
| `validation/frem/longitudinal/fixtures/weight_pk/pk_interpolated.model.json` | 1 | not affine | coefficient reads a smooth covariate (`CL_i`) in dA/dt; coefficient reads a smooth covariate (`V_i`) in dA/dt |
| `validation/frem/longitudinal/fixtures/weight_pk/weight.model.json` | 1 | not affine | term reads the event time in dBW/dt |
| `validation/frem/longitudinal/fixtures/weight_pk/weight_pk.composed.model.json` | 2 | not affine | term reads the event time in dwt.BW/dt |
| `validation/frem/longitudinal/fixtures/weight_pk/weight_pk_frem.model.json` | 2 | not affine | term reads the event time in dwt.BW/dt |
| `validation/frem/longitudinal/fixtures/weight_pk/weight_pk_frem_exact_switch.model.json` | 2 | not affine | term reads the event time in dwt.BW/dt |
| `validation/global_start/fixtures/emax_turnover.model.json` | 3 | not affine | state in a denominator in dRESPONSE/dt |
| `validation/global_start/fixtures/full_tmdd.model.json` | 3 | not affine | product of state-reading factors in dC/dt; product of state-reading factors in dR/dt; product of state-reading factors in dRC/dt |
| `validation/global_start/fixtures/tcl_viral.model.json` | 3 | not affine | `exp` of the state in dTAU/dt; `exp` of the state in dIOTA/dt; `exp` of the state in dW/dt |
| `validation/global_start/fixtures/tcl_viral_censored.model.json` | 3 | not affine | `exp` of the state in dTAU/dt; `exp` of the state in dIOTA/dt; `exp` of the state in dW/dt |
| `validation/hidden_markov_likelihoods/fixtures/seizure_chain.model.json` | 1 | affine, with constant input | 1 rates, 1 constant terms |
| `validation/mbma/fixtures/biomarker_meta_analysis.model.json` | 2 | not affine | state in a denominator in dBiomarker/dt |
| `validation/mbma/fixtures/biomarker_meta_analysis.naive.model.json` | 2 | not affine | state in a denominator in dBiomarker/dt |
| `validation/mbma/fixtures/biomarker_meta_analysis.trial_nested.model.json` | 2 | not affine | state in a denominator in dBiomarker/dt |
| `validation/model_composition/fixtures/auc_driven_monolith.model.json` | 4 | not affine | state in a denominator in dtox.Y/dt |
| `validation/model_composition/fixtures/auc_window_driven_clock_monolith.model.json` | 4 | not affine | term reads the event time in dtox.Y/dt; term reads the event time in dprocessing.AUC24/dt |
| `validation/model_composition/fixtures/auc_window_driven_monolith.model.json` | 3 | affine, with constant input | 4 rates, 1 constant terms |
| `validation/model_composition/fixtures/autoinduction_monolith.model.json` | 3 | not affine | product of state-reading factors in dpk.central/dt; state in a denominator in denz.E/dt |
| `validation/model_composition/fixtures/biomarker_buildup.model.json` | 1 | affine, with constant input | 1 rates, 1 constant terms |
| `validation/model_composition/fixtures/biomarker_duration_er_monolith.model.json` | 4 | not affine | state in a denominator in dinner.pd.R/dt |
| `validation/model_composition/fixtures/cavg_ss_driven_monolith.model.json` | 3 | affine, with constant input | 4 rates, 1 constant terms |
| `validation/model_composition/fixtures/chain_four_monolith.model.json` | 5 | not affine | state in a denominator in dirm.R/dt |
| `validation/model_composition/fixtures/chain_three_monolith.model.json` | 4 | not affine | state in a denominator in dirm.R/dt |
| `validation/model_composition/fixtures/clinical_score.model.json` | 1 | affine, with constant input | 1 rates, 1 constant terms |
| `validation/model_composition/fixtures/cmax_driven_monolith.model.json` | 3 | affine, with constant input | 4 rates, 1 constant terms |
| `validation/model_composition/fixtures/cumulative_exposure.model.json` | 1 | affine, with constant input | 1 rates, 1 constant terms |
| `validation/model_composition/fixtures/disconnected_pk_biomarker.model.json` | 3 | affine, with constant input | 4 rates, 1 constant terms |
| `validation/model_composition/fixtures/enzyme_turnover.model.json` | 1 | affine, with constant input | 1 rates, 1 constant terms |
| `validation/model_composition/fixtures/exposure_response.model.json` | 1 | affine, with constant input | 1 rates, 1 constant terms |
| `validation/model_composition/fixtures/lagged_auc_driven_monolith.model.json` | 3 | affine, with constant input | 4 rates, 1 constant terms |
| `validation/model_composition/fixtures/marker.model.json` | 1 | affine, with constant input | 1 rates, 1 constant terms |
| `validation/model_composition/fixtures/pd_effect_biophase.model.json` | 1 | affine, with constant input | 1 rates, 1 constant terms |
| `validation/model_composition/fixtures/pd_effect_emax.model.json` | 1 | affine, with constant input | 1 rates, 1 constant terms |
| `validation/model_composition/fixtures/pd_irm.model.json` | 1 | affine, with constant input | 1 rates, 1 constant terms |
| `validation/model_composition/fixtures/pk_oral_amount.model.json` | 2 | affine | 3 rates, 0 constant terms |
| `validation/model_composition/fixtures/pk_oral_lagged.model.json` | 2 | affine | 3 rates, 0 constant terms |
| `validation/model_composition/fixtures/pkpd_effect_emax_monolith.model.json` | 3 | affine | 5 rates, 0 constant terms |
| `validation/model_composition/fixtures/pkpd_irm_monolith.model.json` | 3 | not affine | state in a denominator in dpd.R/dt |
| `validation/model_composition/flattened/auc_driven.model.json` | 4 | not affine | state in a denominator in dtox.Y/dt |
| `validation/model_composition/flattened/auc_window_driven.model.json` | 3 | affine, with constant input | 4 rates, 1 constant terms |
| `validation/model_composition/flattened/autoinduction.model.json` | 3 | not affine | product of state-reading factors in dpk.central/dt; state in a denominator in denz.E/dt |
| `validation/model_composition/flattened/biomarker_duration_er.model.json` | 4 | not affine | state in a denominator in dinner.pd.R/dt |
| `validation/model_composition/flattened/cavg_ss_driven.model.json` | 3 | affine, with constant input | 4 rates, 1 constant terms |
| `validation/model_composition/flattened/chain_four.model.json` | 5 | not affine | state in a denominator in dirm.R/dt |
| `validation/model_composition/flattened/chain_three.model.json` | 4 | not affine | state in a denominator in dirm.R/dt |
| `validation/model_composition/flattened/cmax_driven.model.json` | 3 | affine, with constant input | 4 rates, 1 constant terms |
| `validation/model_composition/flattened/disconnected_pk_biomarker.model.json` | 3 | affine, with constant input | 4 rates, 1 constant terms |
| `validation/model_composition/flattened/lagged_auc_driven.model.json` | 3 | affine, with constant input | 4 rates, 1 constant terms |
| `validation/model_composition/flattened/pkpd_biomarker.model.json` | 3 | not affine | state in a denominator in dpd.R/dt |
| `validation/model_composition/flattened/pkpd_effect_emax.model.json` | 3 | affine | 5 rates, 0 constant terms |
| `validation/model_composition/flattened/pkpd_irm.model.json` | 3 | not affine | state in a denominator in dpd.R/dt |
| `validation/model_discrimination/fixtures/linear_a.model.json` | 1 | affine, with constant input | 0 rates, 1 constant terms |
| `validation/model_discrimination/fixtures/linear_b.model.json` | 1 | affine, with constant input | 0 rates, 1 constant terms |
| `validation/model_events/fixtures/grazing.model.json` | 2 | affine | 3 rates, 0 constant terms |
| `validation/model_events/fixtures/guard_recovery_start.model.json` | 1 | affine | 1 rates, 0 constant terms |
| `validation/model_events/fixtures/platelet.model.json` | 11 | not affine | `sqrt` of the state in dCENT/dt; `sqrt` of the state in dPERIPH/dt; `sqrt` of the state in dPERIPH2/dt; `pow` of the state in dPP1/dt; `pow` of the state in dPP2/dt; `sqrt` of the state in dCE/dt |
| `validation/model_events/fixtures/reached.model.json` | 1 | not affine | term reads the event time in dA/dt |
| `validation/model_events/fixtures/recovery_control.model.json` | 1 | affine | 1 rates, 0 constant terms |
| `validation/model_events/fixtures/recovery_start.model.json` | 1 | affine | 1 rates, 0 constant terms |
| `validation/model_events/fixtures/rescue.model.json` | 1 | affine | 1 rates, 0 constant terms |
| `validation/model_events/fixtures/threshold.model.json` | 1 | affine | 1 rates, 0 constant terms |
| `validation/model_events/fixtures/threshold_recovery_start.model.json` | 1 | affine | 1 rates, 0 constant terms |
| `validation/model_events/fixtures/threshold_rising.model.json` | 2 | affine | 3 rates, 0 constant terms |
| `validation/model_reduction/fixtures/fast_equilibrium.model.json` | 3 | affine | 5 rates, 0 constant terms |
| `validation/model_reduction/fixtures/fast_equilibrium_lumped.model.json` | 2 | affine | 2 rates, 0 constant terms |
| `validation/model_reduction/fixtures/pkpd_emax.model.json` | 1 | affine | 1 rates, 0 constant terms |
| `validation/model_reduction/fixtures/pkpd_linear.model.json` | 1 | affine | 1 rates, 0 constant terms |
| `validation/model_reduction/fixtures/sum_of_exponentials.model.json` | 2 | affine | 2 rates, 0 constant terms |
| `validation/nlme_model_reduction/fixtures/eta_squared.model.json` | 1 | affine, with constant input | 0 rates, 1 constant terms |
| `validation/nlme_model_reduction/fixtures/linear_mixed.model.json` | 1 | affine, with constant input | 0 rates, 1 constant terms |
| `validation/nlme_model_reduction/fixtures/two_compartment.model.json` | 2 | affine | 4 rates, 0 constant terms |
| `validation/observed_lag_likelihoods/fixtures/seizure_clustering.model.json` | 1 | affine, with constant input | 1 rates, 1 constant terms |
| `validation/observed_lag_likelihoods/fixtures/seizure_clustering_no_clustering.model.json` | 1 | affine, with constant input | 1 rates, 1 constant terms |
| `validation/pmx_coveval/transforms/strm_3_statm_2_covm_3_clint_pooled_covs_unchanged.model.json` | 3 | not affine | state in a denominator in dCentral/dt |
| `validation/pmx_coveval/transforms/strm_4_statm_2_covm_3_clint_pooled_covs_unchanged.model.json` | 3 | not affine | state in a denominator in dCentral/dt |
| `validation/qsp_calibration/fujita/model.json` | 9 | not affine | term reads the event time (`EGF_i`) in dEGFR/dt; term reads the event time (`EGF_i`) in dEGF_EGFR/dt |
| `validation/r_cli_parity/fixtures/qsp/binding_wash.model.json` | 3 | not affine | product of state-reading factors in dL/dt; product of state-reading factors in dR/dt; product of state-reading factors in dC/dt |
| `validation/saddle_reset/fixtures/ode_symmetric.model.json` | 3 | not affine | state in a denominator in dCentral/dt |
| `validation/saddle_reset/fixtures/ode_tied.model.json` | 3 | not affine | state in a denominator in dCentral/dt |
| `validation/saddle_reset/fixtures/ode_truth.model.json` | 3 | not affine | state in a denominator in dCentral/dt |
| `validation/saem_time/splits/split_00.model.json` | 2 | not affine | term reads the event time in dDepot/dt; term reads the event time in dCentral/dt |
| `validation/saem_time/splits/split_17.model.json` | 2 | not affine | term reads the event time in dDepot/dt; term reads the event time in dCentral/dt |
| `validation/segmented_iov/fixtures/linear_level.model.json` | 1 | affine, with constant input | 0 rates, 1 constant terms |
| `validation/segmented_iov/fixtures/linear_slope.model.json` | 1 | affine, with constant input | 0 rates, 1 constant terms |
| `validation/segmented_iov/fixtures/michaelis_menten.model.json` | 1 | not affine | state in a denominator in dCentral/dt |
| `validation/transit_absorption/fixtures/transit_population_control.model.json` | 1 | not affine | transit input |
| `validation/transit_absorption/fixtures/transit_population_initial.model.json` | 1 | not affine | transit input |
| `validation/transit_absorption/fixtures/transit_population_truth.model.json` | 1 | not affine | transit input |
| `validation/tte_processes/fixtures/assessed.model.json` | 1 | not affine | term reads the event time in d__time_to_event::EVENT/dt; term reads the event time in d__time_to_event::EVENT::assessed/dt |
| `validation/tte_processes/fixtures/causes.model.json` | 1 | not affine | term reads the event time in d__time_to_event::EVENT/dt |
| `validation/tte_processes/fixtures/entrant.model.json` | 1 | not affine | term reads the event time in d__time_to_event::EVENT/dt |
| `validation/tte_processes/fixtures/origin.model.json` | 1 | not affine | term reads the event time in d__time_to_event::EVENT/dt |
| `validation/tte_processes/fixtures/recurrent_gap.model.json` | 1 | not affine | term reads the event time in d__time_to_event::EVENT/dt |
| `validation/tte_processes/fixtures/recurrent_total.model.json` | 1 | not affine | term reads the event time in d__time_to_event::EVENT/dt |
| `validation/units/fixtures/cases/ode_derivative_not_state_per_time.model.json` | 1 | does not compile | Error: validation error: unit check, generic_ode PK: d(Central)/dt: the state has M (scale 1e-3) so its derivative must have that per time, found L^3·T^-1 (scale 2.7777777777777787e-7) |
| `validation/units/fixtures/cases/ode_derivative_time_against_events.model.json` | 1 | not affine | transit input |
| `validation/units/fixtures/cases/ode_rate_slot_holds_a_volume.model.json` | 1 | does not compile | Error: validation error: unit check, component generic_ode PK: transit rate `V_i` has L^3 (scale 1.0000000000000002e-3) but must have T^-1 |
| `validation/units/fixtures/cases/ode_state_unit_against_events.model.json` | 1 | not affine | transit input |
| `validation/units/fixtures/definitions/parent_metabolite/control_no_conversion.model.json` | 3 | does not compile | Error: validation error: unit check, generic_ode PKM: d(Met)/dt: difference/extremum mixes T^-1·M·{M6G:amount}·{morphine:amount}^-1·{morphine:mass} (scale 2.7777777777777776e-7) and T^-1·N·{M6G:amount} (scale 1.6728168777777777e11) |
| `validation/units/fixtures/definitions/parent_metabolite/mass.model.json` | 3 | affine | 5 rates, 0 constant terms |
| `validation/units/fixtures/definitions/parent_metabolite/molar.model.json` | 3 | affine | 5 rates, 0 constant terms |
| `validation/units/fixtures/definitions/potency/declared.model.json` | 1 | not affine | coefficient reads a smooth covariate (`CHYD`) in dCe/dt; coefficient reads a smooth covariate (`CMOR`) in dCe/dt |
| `validation/units/fixtures/definitions/potency/estimated.model.json` | 1 | not affine | coefficient reads a smooth covariate (`CHYD`) in dCe/dt; coefficient reads a smooth covariate (`CMOR`) in dCe/dt |
| `validation/units/fixtures/definitions/potency/naive.model.json` | 1 | not affine | coefficient reads a smooth covariate (`CHYD`) in dCe/dt; coefficient reads a smooth covariate (`CMOR`) in dCe/dt |
| `validation/units/fixtures/definitions/potency/truth.model.json` | 1 | not affine | coefficient reads a smooth covariate (`CHYD`) in dCe/dt; coefficient reads a smooth covariate (`CMOR`) in dCe/dt |
| `validation/vpc/fixtures/derived_endpoints.model.json` | 3 | not affine | state in a denominator in dBio/dt |
| `validation/vpc/fixtures/derived_endpoints_misspecified.model.json` | 3 | not affine | state in a denominator in dBio/dt |
<!-- generated:affine-survey-packages:end -->

</details>

## 3. Matrix-exponential execution of a proved-affine component

`crates/mantra-engine/src/generic_ode_exponential.rs` executes a component the proof accepted on
the authored `matrix_exponential` component's own event loop and step
(`matrix_exponential::simulate_linear_system`, `kernel_steps::matrix_exponential::advance`): the
state is advanced across each inter-event interval by the Padé exponential of the augmented
generator `[[A, b + u], [0, 0]]`, where `u` is the running finite-duration doses. `A` and `b` are
the coefficient tape evaluated at the seeding's carrier, so every derivative order comes from the
carrier, as in every other loop. What is `generic_ode`'s own is kept: where each dose shape lands,
the rule for a recorded infusion stop, and the read-out, either a compartment or a declared output
of the state. A step-series covariate breakpoint advances the state to the breakpoint, enters the
new value and evaluates the generator again. The loop is shared through a `LinearSystem` trait; the
authored component's implementation does exactly what its loop did before, and its tests are
unchanged.

The evidence below was gathered with the backend forced by
`ExecutableModelPlan::with_generic_ode_backend`, a validation override, before the decision in
section 4 made it what compilation resolves.

### Agreement with the integrator

`crates/mantra-engine/tests/generic_ode_exponential_backend.rs` runs the same model, events and
parameters through both backends at the value, first order, joint second order and joint third and
fourth order. The integrator runs at `rtol 1e-11`, `atol 1e-13`. The model is a depot, a
two-compartment disposition, an effect compartment and a turnover the effect stimulates linearly.
Its `A` is not a compartmental matrix, and its `b` is nonzero. It has two endpoints, one of them a
declared output (`Central / V1`). The table gives the worst normwise relative disagreement per
order:

<!-- generated:backend-integrator-agreement:begin -->
| scenario | value | first | second | third | fourth |
|:--|--:|--:|--:|--:|--:|
| IV bolus | 1.5e-10 | 9.6e-11 | 4.8e-12 | 2.3e-09 | 3.6e-09 |
| two oral doses | 8.4e-11 | 2.3e-10 | 5.9e-12 | 1.4e-09 | 2.9e-09 |
| overlapping infusions and a zero-order oral dose | 7.7e-11 | 7.7e-11 | 9.1e-12 | 2.1e-09 | 3.9e-09 |
| partial and full resets to the baseline | 9.0e-11 | 9.5e-11 | 8.1e-12 | 1.9e-09 | 1.8e-09 |
| bioavailability resolved from the pre-dose response | 7.7e-11 | 5.1e-11 | 1.7e-12 | 1.6e-09 | 2.8e-09 |
| step-series covariate (oracle_generic_ode) | 6.9e-10 | 1.9e-10 | 8.7e-12 | 6.7e-09 | 1.7e-08 |
| categorical covariate (initial_sex_categorical_generic_ode) | 1.1e-09 | 3.1e-10 | 3.5e-12 | 1.4e-09 | 7.0e-10 |
<!-- generated:backend-integrator-agreement:end -->

A one-percent change in one rate moves the value by more than a thousand times the value gate
(`the_comparison_detects_a_one_percent_change_in_a_rate`). Three mutations were each confirmed to
fail these tests:

- dropping the constant term;
- dropping the covariate breakpoints;
- negating a coefficient wrongly in the proof (caught by the proof's own exactness test).

### Against an independent reference

`mantra_reference::ode::linear_ode_state_and_higher_order_sensitivity` is a Taylor exponential of
the block-augmented sensitivity system. Its rate matrix and every derivative of it are written by
hand from the model's closed form, so it shares nothing with either backend. The constant term is
carried by a sixth state held at one. The comparison is in `log CL`, `log KE0` and `log SLOPE`,
through fourth order, after an IV bolus from the baseline. The authored `matrix_exponential` twin
of the two-compartment fixture is listed too: it builds its generator from declared edges rather
than from the proof's tape.

<!-- generated:backend-reference:begin -->
| against | value | first | second | third | fourth |
|:--|--:|--:|--:|--:|--:|
| matrix exponential | 5.8e-14 | 5.9e-14 | 3.5e-13 | 9.2e-14 | 6.3e-14 |
| integrator (default tolerance) | 3.2e-08 | 5.0e-08 | 6.5e-07 | 3.7e-07 | 1.3e-06 |
| integrator (rtol 1e-11) | 1.2e-10 | 2.1e-10 | 3.1e-09 | 2.4e-09 | 9.5e-09 |
| two-compartment fixture against its matrix_exponential twin | 8.5e-16 | 1.2e-15 | 1.7e-15 | 2.7e-15 | 3.1e-15 |
<!-- generated:backend-reference:end -->

### Cost and fit

<!-- generated:backend-benchmark:begin -->
Revision `13b10a03cfe9c681e7bbccebd0ed00a9242bd7b7`; optimizer `Rtr`; times in ms, integrator / matrix exponential, median of 5.

| case | subjects | simulate | objective | gradient | fit | fit speedup | fit objective gap | largest parameter difference |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| warfarin, depot and central (FeRx) | 10 | 2.08 / 1.13 | 9.09 / 2.71 | 22.8 / 7.09 | 0.679 s, 28 it / 0.273 s, 28 it | 2.5x | 3.1e-08 | 1.2e-07 |
| PK and PD, two endpoints (FeRx) | 12 | 0.624 / 0.47 | 1.22 / 0.861 | 3.13 / 1.64 | 0.0312 s, 4 it / 0.0181 s, 4 it | 1.7x | 2.4e-08 | 5.1e-10 |
| random slope, constant input only (FeRx) | 8 | 0.151 / 0.121 | 0.212 / 0.203 | 0.386 / 0.505 | 0.00806 s, 5 it / 0.00724 s, 5 it | 1.1x | 1.7e-13 | 3.4e-14 |
| categorical covariate | 60 | 2.98 / 1.54 | 5.57 / 1.97 | 15.9 / 3.81 | 0.204 s, 8 it / 0.0698 s, 8 it | 2.9x | 5.2e-08 | 6.7e-05 |
| composed PK and effect compartment | 30 | 6.99 / 5.73 | 17.1 / 8.84 | 138 / 76.3 | 1.07 s, 6 it / 0.55 s, 6 it | 2.0x | 1.7e-07 | 2.8e-08 |
<!-- generated:backend-benchmark:end -->

![Integrator time over matrix-exponential time](assets/benchmark.svg)

What this shows:

<!-- generated:backend-findings:begin -->
- **Accuracy.** Against the independent reference the exponential backend's error, over every order through the fourth, is 5.8e-14 to 3.5e-13. The integrator at its default tolerance is 3.2e-08 to 1.3e-06 from the same reference, and 1.2e-10 to 9.5e-09 at `rtol 1e-11`. On an affine component the exponential is the more accurate of the two, not merely the faster.
- **Cost.** Measured against today's integrator, after the `generic_ode` speed work of issues #253/#254, the gain on the 4 cases other than `random slope, constant input only (FeRx)` is 1.41 to 3.35 times on the objective, 1.80 to 4.17 times on the gradient and 1.73 to 2.92 times on a fit (integrator time over matrix-exponential time, one run). It is largest on `categorical covariate`. Where the right-hand side is trivial (`random slope, constant input only (FeRx)`) the two cost about the same: 1.04 on the objective, 0.76 on the gradient and 1.11 on the fit. The cost of the same study against the integrator of [`validation/matrix_exponential/README.md`](../matrix_exponential/README.md) is that page's.
- **Fits.** Each fit takes as many iterations on either backend and reaches the same optimum, up to the integrator's tolerance (objective gaps 1.7e-13 to 1.7e-07).
<!-- generated:backend-findings:end -->

### How each entry point runs it

Every `generic_ode` path below the kernel dispatch (`GenericOdeDispatch`) is routed at every order:
simulation, the Laplace objective and its closures, every fit. The other `generic_ode`-specific
entry points:

| entry point | what it is | on the matrix-exponential backend |
|:--|:--|:--|
| `conditional_nll_adjoint_gradient` | checkpointed adjoint (issue #129) | refused by name, as on every other exact kernel; `Auto` resolves to the closure |
| `simulate_subject_with_directional_sensitivities`, the conditional-mode directional cross term | matrix-free research primitives (issues #128/#129) | refused by name |
| occasion-aware execution (value and second order) | IOV kernels (issue #244) | the closed-form kernels' occasion loop, carrying series-covariate values across each reseed (held to the piecewise closed form in `crates/mantra-engine/tests/occasion_series_covariates.rs`); compilation keeps such a plan on the integrator (section 4) |
| `evaluate_probes`, with or without decision seeds | derived metrics (issues #64/#66) | the same loop and read-out as an observation |
| `evaluate_ode_window_integral` | derived metrics (issue #64) | a compartment's integral is exact (the system augmented by `z' = x_c`; held to a hand-derived closed form to `1e-12`); an output's is refused on either backend |
| lane passes (`lane_passes.rs`) | batched lanes (issue #17) | the scalar loop, as for issue #92's inferred backend |

A backend a plan was set to survives the recompile a value update makes
(`ExecutableModelPlan::carry_held_into`). The objective's noise floor, the `Auto`
gradient backend, a fit's noise-floor wording and the event-scoped value trace now ask whether the
kernel is numerically integrated (`ExecutableModelPlan::is_numerically_integrated`, under the run's
backend choice), not whether it is a `generic_ode`.

## 4. The decision and what it changed

The evidence went to the issue's decision gate, which chose:

- **Automatic, with an override.** Compilation resolves the matrix-exponential backend for a
  component it proves affine, from the proof alone, and says so in a compilation notice
  (`proved_affine_matrix_exponential_backend`: `inspect-model`, once on stderr, a run bundle's
  `model.compilation_notices`). The package and its semantic hash are unchanged. The runtime
  policy can still ask for the integrator (`GenericOdeSolverPolicy::backend = integrator`,
  `--generic-ode-backend integrator`).
- **Occasion models stay on the integrator.** A proved-affine component whose plan has
  occasion-level, period-level or lumped random effects is resolved to the integrator, with a
  `proved_affine_kept_on_integrator` notice. The occasion treatments' truncated derivative scopes
  (block elimination, washout, lookahead) exist only on the integrator's loop, and moving such a
  plan would refuse what runs today or mix backends within one evaluation.
- **Port every entry point, refuse what has no form.** See the table above.
- **Studies that measure the integrator keep it.** The FeRx harness and its CLI benchmarks, the
  `generic_ode` speed, stepper and admissibility studies, the fit-cost twin, the ODE oracle
  validations, the adjoint and directional studies, the composition step traces, the
  authored-versus-ODE benchmark and the `generic_ode` rows of the initial-state and
  state-dependent-dosing kernel tables all pass the integrator explicitly. The tests that exercise
  the integrator's own primitives do the same.

Two parity rules keep the backend from accepting what the component's integrator refuses:

- A model that sources dose values (issue #99) resolves only instantaneous, unlagged doses on
  either backend. The integrator refuses a recorded lag or infusion by name, and so does this
  backend.
- A covariate bound with smooth imputation after compilation (`with_series_backed_covariates`)
  sends the plan back to the integrator.

**Where the move shows.** These are the `generic_ode` models that now execute exactly, each move being
the integrator's error disappearing; the current numbers are those directories' own:

- [`validation/model_composition`](../model_composition/README.md): lowered one-compartment and
  mammillary children against their closed forms, and the Weibull objective gap that the
  integrator's absolute tolerance caused.
- [`validation/commutability`](../commutability/README.md): a `generic_ode` fixture's prediction check.
- [`validation/nested_random_effects`](../nested_random_effects/README.md): the group-hub kernel mismatch.
- [`validation/derived_metrics`](../derived_metrics/README.md),
  [`validation/diagnostics`](../diagnostics/README.md) and
  [`validation/decision_uncertainty`](../decision_uncertainty/README.md): values on `generic_ode` fixtures.

## History

- 2026-10-15 (`e833e16e`, #139): the proof, the backend and the decision. A fit of a plan forced onto
  the other backend had run the default one from its first step, because a backend choice did not
  survive the recompile a value update makes (`with_mammillary_backend` too; none of issue #92's
  evidence fitted through it); fixed by `carry_held_into`. The every-commit reports of the
  directories above were regenerated at it; their earlier values are in git history at the commit
  before `3df0b077`.
