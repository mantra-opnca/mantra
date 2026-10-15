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
| affine | 13 |
| affine, with constant input | 15 |
| not affine | 39 |
| does not compile | 2 |
| **total** | 69 |
<!-- generated:affine-survey-summary:end -->

<!-- generated:affine-survey-reasons:begin -->
| reason (a package may have several) | packages |
|:--|--:|
| product of state-reading factors | 8 |
| state in a denominator | 21 |
| coefficient reads a smooth covariate | 4 |
| transit input | 9 |
<!-- generated:affine-survey-reasons:end -->

![Survey of checked-in generic_ode packages](assets/affine_survey.svg)

<details>
<summary>Every package</summary>

<!-- generated:affine-survey-packages:begin -->
| package | compartments | verdict | detail |
|:--|--:|:--|:--|
| `fixtures/generic_ode_multi_route.model.json` | 3 | affine | 6 rates, 0 constant terms |
| `fixtures/generic_ode_multi_route_transit.model.json` | 1 | not affine | transit input |
| `fixtures/generic_ode_transit_fixed_n.model.json` | 1 | not affine | transit input |
| `fixtures/generic_ode_transit_savic_nonlinear.model.json` | 1 | not affine | state in a denominator in dCentral/dt; transit input |
| `fixtures/generic_ode_transit_shape_1_5.model.json` | 1 | not affine | transit input |
| `fixtures/one_compartment_iv_bolus_michaelis_menten.model.json` | 1 | not affine | state in a denominator in dCentral/dt |
| `fixtures/two_compartment_iv_bolus.model.json` | 2 | affine | 4 rates, 0 constant terms |
| `fixtures/two_compartment_iv_bolus_correlated_etas.model.json` | 2 | affine | 4 rates, 0 constant terms |
| `validation/calibration_ladder/fixtures/tier0_normal_intercept_initial.model.json` | 1 | affine, with constant input | 1 rates, 1 constant terms |
| `validation/calibration_ladder/fixtures/tier0_normal_intercept_truth.model.json` | 1 | affine, with constant input | 1 rates, 1 constant terms |
| `validation/calibration_ladder/fixtures/tier6_mm_oral_sparse_initial.model.json` | 2 | not affine | state in a denominator in dCentral/dt |
| `validation/calibration_ladder/fixtures/tier6_mm_oral_sparse_truth.model.json` | 2 | not affine | state in a denominator in dCentral/dt |
| `validation/categorical_covariates/fixtures/initial_sex_categorical_generic_ode.model.json` | 1 | affine | 1 rates, 0 constant terms |
| `validation/categorical_covariates/fixtures/initial_sex_naive_generic_ode.model.json` | 1 | affine | 1 rates, 0 constant terms |
| `validation/categorical_covariates/fixtures/truth_sex_generic_ode.model.json` | 1 | affine | 1 rates, 0 constant terms |
| `validation/covariates_time_varying/fixtures/initial_covariate_generic_ode_smooth.model.json` | 1 | not affine | coefficient reads a smooth covariate (`CL_i`) in dCentral/dt |
| `validation/covariates_time_varying/fixtures/oracle_generic_ode.model.json` | 1 | affine | 1 rates, 0 constant terms |
| `validation/covariates_time_varying/fixtures/oracle_smooth_generic_ode.model.json` | 1 | not affine | coefficient reads a smooth covariate (`CL_i`) in dCentral/dt |
| `validation/covariates_time_varying/fixtures/oracle_smooth_log_generic_ode.model.json` | 1 | not affine | coefficient reads a smooth covariate (`CL_i`) in dCentral/dt |
| `validation/covariates_time_varying/fixtures/truth_generic_ode_smooth.model.json` | 1 | not affine | coefficient reads a smooth covariate (`CL_i`) in dCentral/dt |
| `validation/curvature_geometry/fixtures/pkpd_irm.model.json` | 2 | not affine | state in a denominator in dResponse/dt |
| `validation/derived_metrics/fixtures/indirect_response.model.json` | 2 | not affine | state in a denominator in dResponse/dt |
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
| `validation/hidden_markov_likelihoods/fixtures/seizure_chain.model.json` | 1 | affine, with constant input | 1 rates, 1 constant terms |
| `validation/mbma/fixtures/biomarker_meta_analysis.model.json` | 2 | not affine | state in a denominator in dBiomarker/dt |
| `validation/mbma/fixtures/biomarker_meta_analysis.naive.model.json` | 2 | not affine | state in a denominator in dBiomarker/dt |
| `validation/mbma/fixtures/biomarker_meta_analysis.trial_nested.model.json` | 2 | not affine | state in a denominator in dBiomarker/dt |
| `validation/model_composition/fixtures/auc_driven_monolith.model.json` | 4 | not affine | state in a denominator in dtox.Y/dt |
| `validation/model_composition/fixtures/autoinduction_monolith.model.json` | 3 | not affine | product of state-reading factors in dpk.central/dt; state in a denominator in denz.E/dt |
| `validation/model_composition/fixtures/biomarker_buildup.model.json` | 1 | affine, with constant input | 1 rates, 1 constant terms |
| `validation/model_composition/fixtures/chain_four_monolith.model.json` | 5 | not affine | state in a denominator in dirm.R/dt |
| `validation/model_composition/fixtures/chain_three_monolith.model.json` | 4 | not affine | state in a denominator in dirm.R/dt |
| `validation/model_composition/fixtures/cumulative_exposure.model.json` | 1 | affine, with constant input | 1 rates, 1 constant terms |
| `validation/model_composition/fixtures/disconnected_pk_biomarker.model.json` | 3 | affine, with constant input | 4 rates, 1 constant terms |
| `validation/model_composition/fixtures/enzyme_turnover.model.json` | 1 | affine, with constant input | 1 rates, 1 constant terms |
| `validation/model_composition/fixtures/marker.model.json` | 1 | affine, with constant input | 1 rates, 1 constant terms |
| `validation/model_composition/fixtures/pd_effect_biophase.model.json` | 1 | affine, with constant input | 1 rates, 1 constant terms |
| `validation/model_composition/fixtures/pd_effect_emax.model.json` | 1 | affine, with constant input | 1 rates, 1 constant terms |
| `validation/model_composition/fixtures/pd_irm.model.json` | 1 | affine, with constant input | 1 rates, 1 constant terms |
| `validation/model_composition/fixtures/pk_oral_amount.model.json` | 2 | affine | 3 rates, 0 constant terms |
| `validation/model_composition/fixtures/pkpd_effect_emax_monolith.model.json` | 3 | affine | 5 rates, 0 constant terms |
| `validation/model_composition/fixtures/pkpd_irm_monolith.model.json` | 3 | not affine | state in a denominator in dpd.R/dt |
| `validation/model_composition/flattened/auc_driven.model.json` | 4 | not affine | state in a denominator in dtox.Y/dt |
| `validation/model_composition/flattened/autoinduction.model.json` | 3 | not affine | product of state-reading factors in dpk.central/dt; state in a denominator in denz.E/dt |
| `validation/model_composition/flattened/chain_four.model.json` | 5 | not affine | state in a denominator in dirm.R/dt |
| `validation/model_composition/flattened/chain_three.model.json` | 4 | not affine | state in a denominator in dirm.R/dt |
| `validation/model_composition/flattened/disconnected_pk_biomarker.model.json` | 3 | affine, with constant input | 4 rates, 1 constant terms |
| `validation/model_composition/flattened/pkpd_effect_emax.model.json` | 3 | affine | 5 rates, 0 constant terms |
| `validation/model_composition/flattened/pkpd_irm.model.json` | 3 | not affine | state in a denominator in dpd.R/dt |
| `validation/observed_lag_likelihoods/fixtures/seizure_clustering.model.json` | 1 | affine, with constant input | 1 rates, 1 constant terms |
| `validation/observed_lag_likelihoods/fixtures/seizure_clustering_no_clustering.model.json` | 1 | affine, with constant input | 1 rates, 1 constant terms |
| `validation/transit_absorption/fixtures/transit_population_control.model.json` | 1 | not affine | transit input |
| `validation/transit_absorption/fixtures/transit_population_initial.model.json` | 1 | not affine | transit input |
| `validation/transit_absorption/fixtures/transit_population_truth.model.json` | 1 | not affine | transit input |
| `validation/units/fixtures/cases/ode_derivative_not_state_per_time.model.json` | 1 | does not compile | Error: validation error: unit check, generic_ode PK: d(Central)/dt: the state has M (scale 1e-3) so its derivative must have that per time, found L^3·T^-1 (scale 2.7777777777777787e-7) |
| `validation/units/fixtures/cases/ode_derivative_time_against_events.model.json` | 1 | not affine | transit input |
| `validation/units/fixtures/cases/ode_rate_slot_holds_a_volume.model.json` | 1 | does not compile | Error: validation error: unit check, component generic_ode PK: transit rate `V_i` has L^3 (scale 1.0000000000000002e-3) but must have T^-1 |
| `validation/units/fixtures/cases/ode_state_unit_against_events.model.json` | 1 | not affine | transit input |
<!-- generated:affine-survey-packages:end -->

</details>
