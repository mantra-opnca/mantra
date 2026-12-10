//! A model with no random effect (issue #389): a normal linear model, `y = THETA t + e`, whose
//! maximum-likelihood estimate and observed information are closed-form (ordinary least squares).
//! Every marginal optimizer fits it under `FixedEffectsLikelihood`, every approximation evaluates
//! to it, and every stage with a latent vector refuses it by name.

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_engine::SimulationConfig;
use mantra_fit::{
    estimate_parameter_uncertainty, fit_any, fit_with_optimizer, stage::fit_stage_with, FitConfig,
    LatentStructureSettings, OptimizerKind, ParameterUncertaintyRequest,
};
use mantra_model::{
    load_model_package, ExecutableModelPlan, MarginalApproximation, ModelPackage, RuntimePolicy,
    FIXED_EFFECTS_LIKELIHOOD_NAME,
};

const LINEAR: &[u8] =
    include_bytes!("../../../validation/model_discrimination/fixtures/linear_a.model.json");
const EVENTS: &[u8] =
    include_bytes!("../../../validation/model_discrimination/fixtures/linear.events.json");

/// The discrimination fixture's linear model with its one random effect removed.
fn fixed_effects_package() -> ModelPackage {
    let mut document: serde_json::Value = serde_json::from_slice(LINEAR).unwrap();
    let model = &mut document["scientific_model"];
    model["random_effects"] = serde_json::json!([]);
    model["individual_parameters"][0]["expression"] =
        serde_json::json!({"op": "fixed", "id": "THETA"});
    load_model_package(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .package
}

fn fixture() -> (ModelPackage, ExecutableModelPlan, SegmentedPopulation) {
    let package = fixed_effects_package();
    let plan = package.compile().unwrap();
    let population =
        compile_event_document(&load_event_document(EVENTS).unwrap().document).unwrap();
    (package, plan, population)
}

/// `(theta, sigma, negative log-likelihood, se(theta), se(sigma))` by least squares, from the
/// event document's observation records.
fn least_squares() -> (f64, f64, f64, f64, f64) {
    let document: serde_json::Value = serde_json::from_slice(EVENTS).unwrap();
    let points: Vec<(f64, f64)> = document["records"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|record| record["kind"] == "observation")
        .map(|record| {
            (
                record["time"].as_f64().unwrap(),
                record["value"].as_f64().unwrap(),
            )
        })
        .collect();
    let n = points.len() as f64;
    let stt: f64 = points.iter().map(|(t, _)| t * t).sum();
    let theta = points.iter().map(|(t, y)| t * y).sum::<f64>() / stt;
    let rss: f64 = points.iter().map(|(t, y)| (y - theta * t).powi(2)).sum();
    let sigma = (rss / n).sqrt();
    let nll =
        0.5 * n * mantra_types::math::ln(2.0 * std::f64::consts::PI * sigma * sigma) + 0.5 * n;
    (
        theta,
        sigma,
        nll,
        sigma / stt.sqrt(),
        sigma / (2.0 * n).sqrt(),
    )
}

fn value(fit: &mantra_fit::FitResult, id: &str) -> f64 {
    fit.model
        .parameters
        .iter()
        .find(|parameter| parameter.id.0 == id)
        .unwrap()
        .value
}

/// Fails under the compiler's refusal of a package with no subject block, and under any
/// objective that is not the likelihood of the records: an integral over a dimension that is not
/// there would change neither the estimate nor the value, but a wrong normalization or a Laplace
/// term read from an empty factor would.
#[test]
fn every_marginal_optimizer_recovers_least_squares_under_its_own_objective_name() {
    let (package, plan, population) = fixture();
    assert_eq!(plan.eta_dimension(), 0);
    let (theta, sigma, nll, se_theta, se_sigma) = least_squares();
    let policy = RuntimePolicy::default();
    for optimizer in [
        OptimizerKind::Rtr,
        OptimizerKind::Bfgs,
        OptimizerKind::Lbfgs,
        OptimizerKind::Fisher,
        OptimizerKind::JointSimultaneous,
    ] {
        let name = optimizer.name();
        let fit = fit_with_optimizer(
            optimizer,
            &plan,
            &population,
            &policy,
            &FitConfig::default(),
        )
        .unwrap_or_else(|error| panic!("{name}: {error}"));
        assert!(fit.converged, "{name}");
        assert_eq!(
            fit.population_evaluation.objective_name, FIXED_EFFECTS_LIKELIHOOD_NAME,
            "{name}"
        );
        assert!((value(&fit, "THETA") - theta).abs() < 1e-6, "{name}");
        assert!((value(&fit, "SIGMA_ADD") - sigma).abs() < 1e-5, "{name}");
        assert!(
            (fit.objective - nll).abs() < 1e-8,
            "{name}: {} vs {nll}",
            fit.objective
        );
        assert!(
            fit.boundary_diagnostics.is_empty(),
            "{name}: {:?}",
            fit.boundary_diagnostics
        );
        if optimizer == OptimizerKind::Rtr {
            let report = estimate_parameter_uncertainty(
                &package,
                &fit,
                &population,
                &policy,
                &ParameterUncertaintyRequest::default(),
            )
            .unwrap();
            let covariance = report
                .natural_matrix_summary
                .covariance
                .expect("a natural covariance");
            assert!((covariance[0][0].sqrt() / se_theta - 1.0).abs() < 1e-4);
            assert!((covariance[1][1].sqrt() / se_sigma - 1.0).abs() < 1e-4);
        }
    }
}

#[test]
fn every_approximation_evaluates_to_the_likelihood_and_simulation_draws_no_effect() {
    let (_, plan, population) = fixture();
    let policy = RuntimePolicy::default();
    let laplace = mantra_engine::evaluate_population(&plan, &population, &policy).unwrap();
    assert_eq!(laplace.objective_name, FIXED_EFFECTS_LIKELIHOOD_NAME);
    for approximation in [
        MarginalApproximation::AdaptiveGaussHermiteContinuous {
            nodes_per_dimension: std::num::NonZeroUsize::new(5).unwrap(),
            grid_factor: Default::default(),
            anchor: Default::default(),
        },
        MarginalApproximation::LaplaceExpectedCurvatureContinuous,
    ] {
        let evaluation = mantra_engine::evaluate_population_with_approximation_and_mixture_cache(
            &plan,
            &population,
            &policy,
            approximation,
            None,
            None,
            None,
        )
        .unwrap();
        assert_eq!(evaluation.objective_name, FIXED_EFFECTS_LIKELIHOOD_NAME);
        assert_eq!(evaluation.objective, laplace.objective);
    }

    let report = mantra_engine::simulate_population_stochastic(
        &plan,
        &population,
        &SimulationConfig {
            seed: 7,
            ..SimulationConfig::default()
        },
        &policy,
        "model-hash",
    )
    .unwrap();
    for record in &report.records {
        assert!(record.eta.is_empty());
        assert!((record.prediction - record.time).abs() < 1e-12, "THETA = 1");
        assert_ne!(record.simulated_observation, Some(record.prediction));
    }
}

#[test]
fn a_stage_with_a_latent_vector_refuses_a_model_with_none_by_name() {
    let (_, plan, population) = fixture();
    for optimizer in OptimizerKind::ALL
        .into_iter()
        .filter(|optimizer| !optimizer.fits_marginal_objective())
    {
        let error = fit_stage_with(
            "s",
            optimizer,
            &plan,
            &population,
            &RuntimePolicy::default(),
            &FitConfig::default(),
            &LatentStructureSettings::default(),
        )
        .unwrap_err()
        .to_string();
        assert!(
            error.contains("declares none") && error.contains("#389"),
            "{}: {error}",
            optimizer.name()
        );
    }
}

/// A fixed-effects model with every parameter held has nothing to fit either: the #382
/// evaluation, under `FixedEffectsLikelihood`.
#[test]
fn a_fixed_effects_model_with_everything_held_is_one_evaluation() {
    let (package, _, population) = fixture();
    let held: mantra_model::held::HeldParameterRequest =
        serde_json::from_value(serde_json::json!({
            "schema_version": "mantra.held-parameter-request/v1alpha1",
            "held": [{"kind": "parameter", "id": "THETA"}, {"kind": "parameter", "id": "SIGMA_ADD"}]
        }))
        .unwrap();
    let plan = mantra_fit::compile_with_held(&package, Some(&held), &population).unwrap();
    let fit = fit_any(
        OptimizerKind::Rtr,
        &plan,
        &population,
        &RuntimePolicy::default(),
        &FitConfig::default(),
        &LatentStructureSettings::default(),
    )
    .unwrap();
    assert!(fit.converged());
    assert!(fit.uncertainty_not_applicable().is_some());
}
