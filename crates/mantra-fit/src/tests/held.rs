//! Held parameters stay at their declared values while the rest of the fit proceeds.
use mantra_types::math;

use super::support::*;
use crate::*;
use mantra_model::load_model_package;
use mantra_model::RuntimePolicy;

/// Issues #199/#210: every `OptimizerKind`, including `JointSimultaneous`, must reach a
/// held-nonzero Omega declaration end to end through the exact population closure: the held
/// cell stays byte-identical to its declared value at the fitted result, and the free
/// parameters (CL, V, which start perturbed) still converge materially closer to the
/// generative truth. A plausible wrong implementation that silently misaligned the closure's
/// reduced theta-space output (rather than genuinely restricting to it) would either panic on
/// a dimension mismatch or move the held cell away from its declared value; neither happens
/// here. Note `JointSimultaneous`'s production config fixes `LogDetCurvature::Secant`, so this
/// loop only exercises `subject_half_logdet_and_gradient_at`'s free-coordinate path — the
/// `LogDetCurvature::Exact` (Hessian/jet) path is covered separately in
/// `joint_simultaneous::tests`.
#[test]
fn holding_a_nonzero_omega_group_converges_free_parameters_on_every_supported_optimizer() {
    let initial = perturbed_initial_model_with_held_eta_cl();
    let held_variance = initial.model.random_effects[0].covariance[0][0];
    let population = truth_population();
    let policy = RuntimePolicy::default();
    let config = FitConfig {
        max_iterations: 40,
        ..FitConfig::default()
    };
    let perturbed_cl = initial
        .model
        .parameters
        .iter()
        .find(|p| p.id.0 == "CL")
        .unwrap()
        .value;
    let perturbed_v = initial
        .model
        .parameters
        .iter()
        .find(|p| p.id.0 == "V")
        .unwrap()
        .value;

    for optimizer in OptimizerKind::ALL {
        // The first-order recovery step optimizes another objective and returns a stage
        // result, not a marginal fit (issue #305; `tests/first_order_recovery.rs`).
        if !optimizer.fits_marginal_objective() {
            continue;
        }
        // A penalized fit needs coefficients to penalize (issue #368): `tests/group_lasso_catalog.rs`.
        if optimizer.is_penalized() {
            continue;
        }
        let config = crate::global_search::polished_probe_config(optimizer, &initial, &config);
        let result = fit_with_optimizer(optimizer, &initial, &population, &policy, &config)
            .unwrap_or_else(|error| {
                panic!("optimizer {optimizer:?} must accept a held-nonzero declaration: {error}")
            });

        let omega = &result.model.random_effects[0].covariance;
        assert_eq!(
            omega[0][0], held_variance,
            "optimizer {optimizer:?} must leave the held ETA_CL variance byte-identical"
        );
        assert_eq!(
            omega[0][1], 0.0,
            "optimizer {optimizer:?} must leave the held cross-covariance byte-identical"
        );
        assert_eq!(
            omega[1][0], 0.0,
            "optimizer {optimizer:?} must leave the held cross-covariance byte-identical"
        );

        let fitted_cl = result
            .model
            .parameters
            .iter()
            .find(|p| p.id.0 == "CL")
            .unwrap()
            .value;
        let fitted_v = result
            .model
            .parameters
            .iter()
            .find(|p| p.id.0 == "V")
            .unwrap()
            .value;
        assert!(
            (fitted_cl - TRUTH_CL).abs() < (perturbed_cl - TRUTH_CL).abs(),
            "optimizer {optimizer:?}: fitted CL {fitted_cl} must move closer to truth {TRUTH_CL} than the perturbed start {perturbed_cl}"
        );
        assert!(
            (fitted_v - TRUTH_V).abs() < (perturbed_v - TRUTH_V).abs(),
            "optimizer {optimizer:?}: fitted V {fitted_v} must move closer to truth {TRUTH_V} than the perturbed start {perturbed_v}"
        );
    }
}

/// Issue #494: `JointSimultaneous` fits a plan with an effect held at zero without the effect,
/// and gives it back as a zero row and a zero mode (`tests/held_zero_form.rs` compares every
/// method with the model written without it).
#[test]
fn joint_simultaneous_fits_a_held_zero_omega_group_without_it() {
    let mut initial = perturbed_initial_model();
    initial.model.random_effects[0].covariance[0][0] = 0.0;
    let block_id = initial.model.random_effects[0].id.clone();
    let eta_cl_id = initial.model.random_effects[0].effects[0].clone();
    let request = mantra_model::held::HeldParameterRequest::new(vec![
        mantra_model::held::HeldTarget::RandomEffectGroup {
            block: block_id,
            effects: vec![eta_cl_id],
        },
    ]);
    let held = mantra_model::held::resolve_held_parameters(&initial.model, &request).unwrap();
    let initial = initial.with_held_parameters(&held).unwrap();

    let population = truth_population();
    let policy = RuntimePolicy::default();
    let config = FitConfig {
        max_iterations: 2,
        ..FitConfig::default()
    };
    let fit = fit_with_optimizer(
        OptimizerKind::JointSimultaneous,
        &initial,
        &population,
        &policy,
        &config,
    )
    .unwrap();
    let block = &fit.model.random_effects[0];
    assert_eq!(block.effects, initial.model.random_effects[0].effects);
    assert!(block.covariance[0].iter().all(|cell| *cell == 0.0));
    assert!(block.covariance[1][1] > 0.0);
    let subjects = &fit.population_evaluation.subjects;
    assert!(subjects.iter().all(|s| s.eta[0] == 0.0));
    assert!(subjects.iter().any(|s| s.eta[1] != 0.0));
    assert_eq!(fit.held, Some(request));
    assert!(fit.held_zero_form.unwrap().contains("ETA_CL"));
}

/// Issue #199's own headline example: hold a *structural* parameter (CL) at its declared
/// value while V and the residual/Omega blocks fit around it — the primary motivating use
/// case ("fix KA while fitting CL/V/IIV covariance/residual error"), as opposed to the
/// previous test's Omega-group case. Uses the default `Rtr` optimizer.
#[test]
#[ignore = "heavy: run with just check-heavy"]
fn holding_a_structural_parameter_converges_the_remaining_free_parameters() {
    let initial = perturbed_initial_model();
    let cl_id = initial
        .model
        .parameters
        .iter()
        .find(|p| p.id.0 == "CL")
        .unwrap()
        .id
        .clone();
    let held_cl_value = initial
        .model
        .parameters
        .iter()
        .find(|p| p.id.0 == "CL")
        .unwrap()
        .value;
    let request = mantra_model::held::HeldParameterRequest::new(vec![
        mantra_model::held::HeldTarget::Parameter { id: cl_id },
    ]);
    let held = mantra_model::held::resolve_held_parameters(&initial.model, &request).unwrap();
    let initial = initial.with_held_parameters(&held).unwrap();

    let population = truth_population();
    let policy = RuntimePolicy::default();
    let config = FitConfig {
        max_iterations: 40,
        ..FitConfig::default()
    };
    let perturbed_v = initial
        .model
        .parameters
        .iter()
        .find(|p| p.id.0 == "V")
        .unwrap()
        .value;

    let result =
        fit_with_optimizer(OptimizerKind::Rtr, &initial, &population, &policy, &config).unwrap();

    let fitted_cl = result
        .model
        .parameters
        .iter()
        .find(|p| p.id.0 == "CL")
        .unwrap()
        .value;
    assert_eq!(
        fitted_cl, held_cl_value,
        "held CL must stay byte-identical to its declared value throughout the fit"
    );
    let fitted_v = result
        .model
        .parameters
        .iter()
        .find(|p| p.id.0 == "V")
        .unwrap()
        .value;
    assert!(
        (fitted_v - TRUTH_V).abs() < (perturbed_v - TRUTH_V).abs(),
        "fitted V {fitted_v} must move closer to truth {TRUTH_V} than the perturbed start {perturbed_v} while CL stays held"
    );
}

/// Issue #81 Stage 2a phase 5f: a held Rho coordinate is excluded from the chart exactly
/// like a held Pi coordinate is — `read_coordinates`/`apply_coordinates` round-trip only the
/// free period effect, and the held one stays exactly at its declared value, never moved by
/// `apply_coordinates`.
#[test]
fn a_held_rho_coordinate_is_excluded_from_the_chart_and_stays_at_its_declared_value() {
    let iov = load_model_package(include_bytes!(
        "../../../../fixtures/one_compartment_oral_iov_formulation.model.json"
    ))
    .unwrap()
    .package
    .compile()
    .unwrap();
    let mut value = serde_json::to_value(&iov.model).unwrap();
    value["random_effects"]
        .as_array_mut()
        .unwrap()
        .push(serde_json::json!({
            "id": "IOP",
            "effects": ["KAPPA_PERIOD1", "KAPPA_PERIOD2"],
            "covariance": [[0.05, 0.0], [0.0, 0.07]],
            "level": {"period": {
                "trigger": {"kind": "dose"},
                "sharing": {"mode": "independent"},
                "before_first_boundary": "own_occasion"
            }}
        }));
    let period_model: mantra_model::ScientificModel = serde_json::from_value(value).unwrap();
    let period_plan = period_model.compile().unwrap();
    let request = mantra_model::held::HeldParameterRequest::new(vec![
        mantra_model::held::HeldTarget::RandomEffectGroup {
            block: mantra_types::SemanticId("IOP".into()),
            effects: vec![mantra_types::SemanticId("KAPPA_PERIOD1".into())],
        },
    ]);
    let held = mantra_model::held::resolve_held_parameters(&period_model, &request).unwrap();
    let held_plan = period_plan.with_held_parameters(&held).unwrap();
    assert_eq!(held_plan.rho_free_dimension(), 1);

    let coordinates = read_coordinates(&held_plan).unwrap();
    assert_eq!(coordinates.rho().len(), 1);
    let mut moved = coordinates.clone();
    moved.block_mut(ParameterBlockKind::Rho)[0] += 0.3;
    let applied = apply_coordinates(&held_plan, &moved).unwrap();
    let applied_rho = &applied.period_block.as_ref().unwrap().rho;
    let declared_rho = &held_plan.period_block.as_ref().unwrap().rho;
    // KAPPA_PERIOD1 (index 0) is held: exactly its declared value, untouched by the move.
    assert_eq!(applied_rho[0][0], declared_rho[0][0]);
    // KAPPA_PERIOD2 (index 1) is free: moved by the chart.
    assert!((applied_rho[1][1] - declared_rho[1][1] * math::exp(0.6_f64)).abs() < 1e-9);
}

/// Issue #209: one interior covariance cell held while both variances are fit. Held at the value
/// the all-free fit finds, every marginal optimizer must reach that fit's optimum on the slice
/// (the constraint is satisfied by it, so the constrained and unconstrained optima coincide) and
/// leave the held number byte-identical; a hold that moved the cell, or a chart whose derivative
/// was off by the dependent entry's chain term, fails one of the two.
#[test]
fn holding_an_interior_cell_at_the_free_optimum_reaches_it_on_every_marginal_optimizer() {
    let free_start = iv_model(3.2, 24.0, [[0.02, 0.004], [0.004, 0.02]], 0.4);
    let population = truth_population();
    let policy = RuntimePolicy::default();
    let config = FitConfig {
        max_iterations: 200,
        ..FitConfig::default()
    };
    let free = fit_with_optimizer(
        OptimizerKind::Rtr,
        &free_start,
        &population,
        &policy,
        &config,
    )
    .expect("the all-free control fits");
    assert!(free.converged, "the control must converge");
    let optimum = free.model.random_effects[0].covariance[1][0];

    let start = iv_model(3.2, 24.0, [[0.02, optimum], [optimum, 0.02]], 0.4);
    let block = start.model.random_effects[0].id.clone();
    let effects = &start.model.random_effects[0].effects;
    let request = mantra_model::held::HeldParameterRequest::new(vec![
        mantra_model::held::HeldTarget::CovarianceCell {
            block,
            effects: [effects[0].clone(), effects[1].clone()],
        },
    ]);
    let held = mantra_model::held::resolve_held_parameters(&start.model, &request).unwrap();
    let initial = start.with_held_parameters(&held).unwrap();
    assert_eq!(initial.omega_coordinate_dimension(), 2);

    for optimizer in OptimizerKind::ALL {
        if !optimizer.fits_marginal_objective() {
            continue;
        }
        // A penalized fit needs coefficients to penalize (issue #368): `tests/group_lasso_catalog.rs`.
        if optimizer.is_penalized() {
            continue;
        }
        let config = crate::global_search::polished_probe_config(optimizer, &initial, &config);
        let result = fit_with_optimizer(optimizer, &initial, &population, &policy, &config)
            .unwrap_or_else(|error| {
                panic!("optimizer {optimizer:?} must accept a held covariance cell: {error}")
            });
        let omega = &result.model.random_effects[0].covariance;
        assert_eq!(omega[1][0], optimum, "{optimizer:?} moved the held cell");
        assert_eq!(omega[0][1], optimum, "{optimizer:?} moved the held cell");
        // The slice contains the free optimum, so no point of it beats that optimum.
        assert!(
            result.objective >= free.objective - 1e-6 * free.objective.abs().max(1.0),
            "{optimizer:?}: objective {} below the free optimum {}",
            result.objective,
            free.objective
        );
        // The same optimizer from the same start with the cell free: a slower optimizer need not
        // reach the optimum in this budget, so the two are compared where both converged.
        let control_config =
            crate::global_search::polished_probe_config(optimizer, &start, &config);
        let control = fit_with_optimizer(optimizer, &start, &population, &policy, &control_config)
            .unwrap_or_else(|error| panic!("optimizer {optimizer:?} fits the control: {error}"));
        if result.converged && control.converged {
            // Converged on both sides: the optimum, to the stopping tolerance.
            assert!(
                (result.objective - free.objective).abs() <= 1e-4 * free.objective.abs().max(1.0),
                "{optimizer:?}: converged to {} against the free optimum {}",
                result.objective,
                free.objective
            );
            #[allow(clippy::needless_range_loop)]
            for i in 0..2 {
                let expected = free.model.random_effects[0].covariance[i][i];
                assert!(
                    (omega[i][i] - expected).abs() <= 0.02 * expected,
                    "{optimizer:?}: variance {i} is {} against {expected}",
                    omega[i][i]
                );
            }
        }
        assert_eq!(
            result.held.as_ref().map(|request| request.held.len()),
            Some(1),
            "the result carries the request"
        );
    }
}

/// Issue #325: an inverse-Wishart over the unit that holds the cell is the density on the slice. The
/// MAP fit with the cell free has an optimum the slice contains once the cell is held at it, so
/// every marginal optimizer that converges on both sides must reach the same penalized objective
/// and variances with the cell untouched; a prior whose gradient missed the dependent entry's chain
/// term would put the held fit's optimum elsewhere.
#[test]
fn an_inverse_wishart_over_the_unit_holding_a_cell_reaches_the_free_map_optimum() {
    let free_start = iv_model(3.2, 24.0, [[0.02, 0.004], [0.004, 0.02]], 0.4);
    let population = truth_population();
    let policy = RuntimePolicy::default();
    let effects: Vec<String> = free_start.model.random_effects[0]
        .effects
        .iter()
        .map(|id| id.0.clone())
        .collect();
    let block = free_start.model.random_effects[0].id.0.clone();
    let document: crate::population_prior::PopulationPriorDocument =
        serde_json::from_value(serde_json::json!({
            "schema_version": crate::population_prior::POPULATION_PRIOR_SCHEMA,
            "factors": [{"kind": "inverse_wishart", "block": block, "effects": effects,
                         "input": {"convention": "nwpri",
                                   "omega_p": [[0.02, 0.0], [0.0, 0.02]], "df": 8.0}}],
        }))
        .unwrap();
    let config = FitConfig {
        max_iterations: 200,
        population_prior: Some(Box::new(document)),
        ..FitConfig::default()
    };
    let free = fit_with_optimizer(
        OptimizerKind::Rtr,
        &free_start,
        &population,
        &policy,
        &config,
    )
    .expect("the free MAP control fits");
    assert!(free.converged, "the control must converge");
    let optimum = free.model.random_effects[0].covariance[1][0];

    let start = iv_model(3.2, 24.0, [[0.02, optimum], [optimum, 0.02]], 0.4);
    let request = mantra_model::held::HeldParameterRequest::new(vec![
        mantra_model::held::HeldTarget::CovarianceCell {
            block: start.model.random_effects[0].id.clone(),
            effects: [
                start.model.random_effects[0].effects[0].clone(),
                start.model.random_effects[0].effects[1].clone(),
            ],
        },
    ]);
    let held = mantra_model::held::resolve_held_parameters(&start.model, &request).unwrap();
    let initial = start.with_held_parameters(&held).unwrap();

    let mut compared = 0;
    for optimizer in [
        OptimizerKind::Rtr,
        OptimizerKind::Bfgs,
        OptimizerKind::Lbfgs,
        OptimizerKind::Rbfgs,
    ] {
        let config = crate::global_search::polished_probe_config(optimizer, &initial, &config);
        let result = fit_with_optimizer(optimizer, &initial, &population, &policy, &config)
            .unwrap_or_else(|error| panic!("{optimizer:?} fits under the prior: {error}"));
        let omega = &result.model.random_effects[0].covariance;
        assert_eq!(omega[1][0], optimum, "{optimizer:?} moved the held cell");
        assert!(result.population_prior.is_some(), "the prior is recorded");
        if result.converged {
            compared += 1;
            assert!(
                (result.objective - free.objective).abs() <= 1e-4 * free.objective.abs().max(1.0),
                "{optimizer:?}: {} against the free MAP optimum {}",
                result.objective,
                free.objective
            );
            #[allow(clippy::needless_range_loop)]
            for i in 0..2 {
                let expected = free.model.random_effects[0].covariance[i][i];
                assert!(
                    (omega[i][i] - expected).abs() <= 0.02 * expected,
                    "{optimizer:?}: variance {i} is {} against {expected}",
                    omega[i][i]
                );
            }
        }
    }
    assert!(compared >= 2, "only {compared} optimizers converged");
}

/// Issue #325: one correlation held while both variances are fit. Held at the correlation the
/// all-free fit estimates, every marginal optimizer that converges on both sides reaches that fit
/// (the slice contains its optimum), with the correlation untouched and the covariance following the
/// variances; and a held correlation of zero is the slice a held covariance of zero is, reached
/// through a different chart, so the two fits agree.
#[test]
fn holding_a_correlation_reaches_the_free_optimum_and_a_zero_one_is_the_zero_cell() {
    let free_start = iv_model(3.2, 24.0, [[0.02, 0.004], [0.004, 0.02]], 0.4);
    let population = truth_population();
    let policy = RuntimePolicy::default();
    let config = FitConfig {
        max_iterations: 200,
        ..FitConfig::default()
    };
    let free = fit_with_optimizer(
        OptimizerKind::Rtr,
        &free_start,
        &population,
        &policy,
        &config,
    )
    .expect("the all-free control fits");
    assert!(free.converged, "the control must converge");
    let omega = &free.model.random_effects[0].covariance;
    let rho = omega[1][0] / (omega[0][0] * omega[1][1]).sqrt();

    let block = free_start.model.random_effects[0].id.clone();
    let effects = [
        free_start.model.random_effects[0].effects[0].clone(),
        free_start.model.random_effects[0].effects[1].clone(),
    ];
    let hold = |plan: &mantra_model::ExecutableModelPlan, correlation: bool| {
        let target = if correlation {
            mantra_model::held::HeldTarget::CorrelationCell {
                block: block.clone(),
                effects: effects.clone(),
            }
        } else {
            mantra_model::held::HeldTarget::CovarianceCell {
                block: block.clone(),
                effects: effects.clone(),
            }
        };
        let request = mantra_model::held::HeldParameterRequest::new(vec![target]);
        plan.with_held_parameters(
            &mantra_model::held::resolve_held_parameters(&plan.model, &request).unwrap(),
        )
        .unwrap()
    };

    // A start whose declared correlation is the optimum's, at the start's own variances.
    let declared = rho * (0.02f64 * 0.02).sqrt();
    let start = iv_model(3.2, 24.0, [[0.02, declared], [declared, 0.02]], 0.4);
    let initial = hold(&start, true);
    assert_eq!(initial.omega_coordinate_dimension(), 2);
    let mut compared = 0;
    for optimizer in [
        OptimizerKind::Rtr,
        OptimizerKind::Bfgs,
        OptimizerKind::Lbfgs,
        OptimizerKind::Rbfgs,
    ] {
        let config = crate::global_search::polished_probe_config(optimizer, &initial, &config);
        let result = fit_with_optimizer(optimizer, &initial, &population, &policy, &config)
            .unwrap_or_else(|error| {
                panic!("{optimizer:?} must accept a held correlation: {error}")
            });
        let fitted = &result.model.random_effects[0].covariance;
        let held_rho = fitted[1][0] / (fitted[0][0] * fitted[1][1]).sqrt();
        assert!(
            (held_rho - rho).abs() < 1e-12,
            "{optimizer:?} moved the held correlation: {held_rho} against {rho}"
        );
        assert_eq!(
            result.held.as_ref().map(|request| request.held.clone()),
            Some(vec![mantra_model::held::HeldTarget::CorrelationCell {
                block: block.clone(),
                effects: effects.clone(),
            }]),
            "the result carries the request"
        );
        if result.converged {
            compared += 1;
            assert!(
                (result.objective - free.objective).abs() <= 1e-4 * free.objective.abs().max(1.0),
                "{optimizer:?}: {} against the free optimum {}",
                result.objective,
                free.objective
            );
        }
    }
    assert!(compared >= 2, "only {compared} optimizers converged");

    // A zero correlation is a zero covariance: the same slice through the other chart.
    let zero = iv_model(3.2, 24.0, [[0.02, 0.0], [0.0, 0.02]], 0.4);
    let by_correlation = fit_with_optimizer(
        OptimizerKind::Rtr,
        &hold(&zero, true),
        &population,
        &policy,
        &config,
    )
    .unwrap();
    let by_covariance = fit_with_optimizer(
        OptimizerKind::Rtr,
        &hold(&zero, false),
        &population,
        &policy,
        &config,
    )
    .unwrap();
    assert!(by_correlation.converged && by_covariance.converged);
    assert!(
        (by_correlation.objective - by_covariance.objective).abs()
            <= 1e-8 * by_covariance.objective.abs().max(1.0),
        "{} through the correlation chart against {} through the covariance chart",
        by_correlation.objective,
        by_covariance.objective
    );
}
