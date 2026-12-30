//! A model with no random effect (issue #389): a normal linear model, `y = THETA t + e`, whose
//! maximum-likelihood estimate and observed information are closed-form (ordinary least squares).
//! Every marginal optimizer fits it under `FixedEffectsLikelihood`, every approximation evaluates
//! to it, the posterior samplers sample its population coordinates, the importance evaluation is its
//! likelihood, and every stage with no meaning without random effects refuses it by name (#494).

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_engine::SimulationConfig;
use mantra_fit::{
    estimate_parameter_uncertainty, evaluate_importance_sampling, fit_any, fit_posterior_sampling,
    fit_with_optimizer, stage::fit_stage_with, FitConfig, ImportanceDiagnosticsRequest,
    ImportanceSamplingPolicy, LatentStructureSettings, OptimizerKind, ParameterUncertaintyRequest,
    PopulationObjective, PosteriorSamplingPolicy,
};
use mantra_model::{
    load_model_package, ExecutableModelPlan, MarginalApproximation, ModelPackage, RuntimePolicy,
    FIXED_EFFECTS_LIKELIHOOD_NAME,
};
use mantra_types::math::{exp, ln};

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

/// The event document's observation records, `(t, y)`.
fn points() -> Vec<(f64, f64)> {
    let document: serde_json::Value = serde_json::from_slice(EVENTS).unwrap();
    document["records"]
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
        .collect()
}

/// The package's own `(theta, sigma)`.
fn package_point(plan: &ExecutableModelPlan) -> (f64, f64) {
    let value = |id: &str| {
        plan.model
            .parameters
            .iter()
            .find(|p| p.id.0 == id)
            .unwrap()
            .value
    };
    (value("THETA"), value("SIGMA_ADD"))
}

/// `(theta, sigma, negative log-likelihood, se(theta), se(sigma))` by least squares, from the
/// event document's observation records.
fn least_squares() -> (f64, f64, f64, f64, f64) {
    let points = points();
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
fn a_stage_over_random_effects_refuses_a_model_with_none_and_says_why() {
    let (_, plan, population) = fixture();
    let runs = [
        OptimizerKind::Nuts,
        OptimizerKind::MetropolisGibbs,
        OptimizerKind::ImportanceSampling,
    ];
    for optimizer in OptimizerKind::ALL
        .into_iter()
        .filter(|optimizer| !optimizer.fits_marginal_objective() && !runs.contains(optimizer))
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
            error.contains("declares none")
                && error.contains("random effects")
                && error.contains("`rtr`")
                && error.contains(FIXED_EFFECTS_LIKELIHOOD_NAME),
            "{}: {error}",
            optimizer.name()
        );
    }
}

/// The importance evaluation of a model with no integral is its likelihood: exact, qualified and
/// without Monte Carlo error, whatever number of draws is asked for.
#[test]
fn the_importance_evaluation_is_the_likelihood_itself() {
    let (_, plan, population) = fixture();
    let request = |diagnostics| FitConfig {
        population_objective: PopulationObjective::ImportanceSamplingContinuous,
        importance_sampling: Some(ImportanceSamplingPolicy {
            diagnostics,
            ..ImportanceSamplingPolicy::default()
        }),
        ..FitConfig::default()
    };
    let policy = RuntimePolicy::default();
    let found =
        evaluate_importance_sampling(&plan, &population, &policy, &request(Default::default()))
            .unwrap();
    // At the package's own point, the normal density of every record.
    let (theta, sigma) = package_point(&plan);
    let direct: f64 = points()
        .iter()
        .map(|(t, y)| {
            let r = (y - theta * t) / sigma;
            0.5 * r * r + ln(sigma) + 0.5 * ln(2.0 * std::f64::consts::PI)
        })
        .sum();
    assert!((found.objective - direct).abs() < 1e-9 * direct.abs());
    assert_eq!((found.standard_error, found.expected_bias), (0.0, 0.0));
    assert!(
        found.qualified && found.failures.is_empty(),
        "{:?}",
        found.unqualified
    );
    let error = evaluate_importance_sampling(
        &plan,
        &population,
        &policy,
        &request(ImportanceDiagnosticsRequest {
            pareto_k: true,
            ..Default::default()
        }),
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("likelihood is exact"), "{error}");
}

/// Both samplers give the posterior a quadrature of the least-squares likelihood under the declared
/// prior gives. A latent block that adds a term, or a prior read twice, moves it.
#[test]
fn the_samplers_give_the_exact_posterior_of_the_population_coordinates() {
    let (_, plan, population) = fixture();
    let (theta_hat, sigma_hat, ..) = least_squares();
    // Off the maximum, so that the prior moves the posterior by about its own width.
    let (centre, spread) = (
        [theta_hat * 1.05, ln(sigma_hat) + 0.2],
        [0.05 * theta_hat, 0.15],
    );
    let prior = serde_json::json!({
        "schema_version": "mantra.population-prior/v1alpha1", "factors": [
        {"kind": "scalar", "parameter": "THETA", "measure": "natural",
         "family": {"kind": "normal", "mean": centre[0], "dispersion": {"sd": spread[0]}}},
        {"kind": "scalar", "parameter": "SIGMA_ADD", "measure": "chart", "chart": "log_positive",
         "family": {"kind": "normal", "mean": centre[1], "dispersion": {"sd": spread[1]}}}]});

    let records = points();
    let n = records.len() as f64;
    let mut grid = Vec::new();
    for i in 0..201 {
        for j in 0..201 {
            let theta = theta_hat * (1.0 + 0.3 * (f64::from(i) / 100.0 - 1.0));
            let s = ln(sigma_hat) + 1.2 * (f64::from(j) / 100.0 - 1.0);
            let squares: f64 = records.iter().map(|(t, y)| (y - theta * t).powi(2)).sum();
            let minus_log = n * s
                + 0.5 * squares * exp(-2.0 * s)
                + 0.5 * ((theta - centre[0]) / spread[0]).powi(2)
                + 0.5 * ((s - centre[1]) / spread[1]).powi(2);
            grid.push((theta, s, minus_log));
        }
    }
    let least = grid.iter().map(|g| g.2).fold(f64::INFINITY, f64::min);
    let weight: Vec<f64> = grid.iter().map(|g| exp(least - g.2)).collect();
    let total: f64 = weight.iter().sum();
    let mean = |of: &dyn Fn(&(f64, f64, f64)) -> f64| -> f64 {
        grid.iter()
            .zip(&weight)
            .map(|(g, w)| of(g) * w)
            .sum::<f64>()
            / total
    };
    let (theta, sigma) = (mean(&|g| g.0), mean(&|g| exp(g.1)));
    let sds = [
        mean(&|g| (g.0 - theta).powi(2)).sqrt(),
        mean(&|g| (exp(g.1) - sigma).powi(2)).sqrt(),
    ];

    for kernel in [OptimizerKind::Nuts, OptimizerKind::MetropolisGibbs] {
        let request = |retain_latent| FitConfig {
            population_objective: PopulationObjective::BayesianJointContinuous,
            population_prior: Some(serde_json::from_value(prior.clone()).unwrap()),
            posterior_sampling: Some(PosteriorSamplingPolicy {
                chains: 2,
                warmup: 1000,
                draws: 4000,
                retain_latent,
                ..PosteriorSamplingPolicy::default()
            }),
            ..FitConfig::default()
        };
        let run = |threads, request: &FitConfig| {
            let policy = RuntimePolicy {
                num_threads: Some(threads),
                ..RuntimePolicy::default()
            };
            fit_posterior_sampling(kernel, &plan, &population, &policy, request)
        };
        let found = run(4, &request(false)).unwrap();
        let name = kernel.name();
        assert_eq!(found.natural.len(), 2);
        for (k, exact) in [theta, sigma].into_iter().enumerate() {
            let summary = &found.natural[k].summary;
            let error = summary.mcse_mean.unwrap();
            assert!(error < 0.1 * sds[k], "{name}: too few effective draws");
            assert!(
                (summary.mean - exact).abs() < 4.0 * error,
                "{name} {}: {} +- {error} against {exact}",
                summary.name,
                summary.mean
            );
            assert!(
                (summary.sd - sds[k]).abs() < 4.0 * summary.mcse_sd.unwrap(),
                "{name} {}: sd {} against {}",
                summary.name,
                summary.sd,
                sds[k]
            );
        }
        let latent = found.potential.iter().find(|p| p.name == "latent").unwrap();
        assert_eq!((latent.mean, latent.sd), (0.0, 0.0));
        let single = run(1, &request(false)).unwrap();
        assert_eq!(found.draws_artifact.sha256, single.draws_artifact.sha256);
        let error = run(1, &request(true)).unwrap_err().to_string();
        assert!(error.contains("the model has none"), "{error}");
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
