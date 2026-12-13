//! Issue #252 follow-up: every adaptive-capable optimizer fits the class-marginalized adaptive
//! Gauss-Hermite objective of a `population_mixture` plan, fitted class weights included.
//!
//! The discriminating property is stationarity of the *declared* objective. At the end of an
//! adaptive mixture fit the exact gradient of the class-marginalized adaptive objective (theta and
//! the additive-log-ratio weight coordinate) is nearly zero, while the gradient of the Laplace
//! mixture objective at the same point is not: a fit that silently optimized the Laplace mixture,
//! or drove its line search with a Laplace gradient, fails one side. The data are sparse and noisy
//! with a skewed within-class posterior, so the two optima genuinely differ.

use mantra_data::{
    compile_events, DoseAdministration, EventKind, EventRecord, SegmentedPopulation,
};
use mantra_engine::{bind_mixture_class, evaluate_population_with_approximation, simulate_subject};
use mantra_fit::{fit_with_optimizer, FitConfig, OptimizerKind};
use mantra_information::{
    population_mixture_agq_nll_closure_cached,
    population_mixture_laplace_nll_implicit_function_theorem_closure_cached,
};
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy, MarginalApproximation,
    RuntimePolicy, ADAPTIVE_GAUSS_HERMITE_NAME,
};
use mantra_types::math;
use mantra_types::{SemanticId, SubjectId};
use serde_json::json;

fn plan(ke_slow: f64, ke_fast: f64, sigma: f64, omega: f64) -> ExecutableModelPlan {
    load_model_package(
        &serde_json::to_vec(&json!({
            "schema_version": "mantra.model-package/v1alpha5",
            "scientific_model": {
                "id": "agq-mixture-fit",
                "parameters": [
                    {"id": "KE_SLOW", "value": ke_slow, "unit": {"symbol": "1/h"}, "domain": "positive", "role": "structural"},
                    {"id": "KE_FAST", "value": ke_fast, "unit": {"symbol": "1/h"}, "domain": "positive", "role": "structural"},
                    {"id": "SIGMA", "value": sigma, "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"}
                ],
                "random_effects": [{"id": "IIV", "effects": ["ETA_KE"], "covariance": [[omega]]}],
                "individual_parameters": [
                    {"id": "ke", "unit": {"symbol": "1/h"}, "expression": {"op": "multiply", "args": [
                        {"op": "mixture_condition", "mixture": "COHORT", "equal_to": "SLOW",
                         "then": {"op": "fixed", "id": "KE_SLOW"},
                         "otherwise": {"op": "fixed", "id": "KE_FAST"}},
                        {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_KE"}}]}}
                ],
                "components": [{
                    "kind": "matrix_exponential", "id": "PK", "compartments": ["Central"], "transfers": [],
                    "eliminations": [{"compartment": "Central", "rate": "ke"}],
                    "dose_compartment": "Central"
                }],
                "endpoints": [{"id": "DV", "component": "PK",
                               "prediction": {"compartment": {"id": "Central"}},
                               "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA"}}],
                "population_mixture": {
                    "id": "COHORT",
                    "classes": [{"id": "SLOW"}, {"id": "FAST"}],
                    "weights": {"kind": "fit", "initial": [0.5, 0.5]}
                }
            },
            "data_bindings": [], "capability_requirements": [], "extensions": {}
        }))
        .unwrap(),
    )
    .unwrap()
    .package
    .compile()
    .unwrap()
}

struct Lcg(u64);
impl Lcg {
    fn uniform(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }
    fn normal(&mut self) -> f64 {
        let (u1, u2) = (self.uniform(), self.uniform());
        (-2.0 * math::ln(u1)).sqrt() * math::cos(2.0 * std::f64::consts::PI * u2)
    }
}

fn record(subject: &str, row: usize, time: f64, event: EventKind, endpoint: bool) -> EventRecord {
    EventRecord {
        record_values: Default::default(),
        nominal_time: None,
        endpoint: endpoint.then(|| SemanticId("DV".into())),
        subject: SubjectId(subject.into()),
        time,
        order: None,
        source_row: row,
        event,
    }
}

/// Sparse, noisy data simulated from a two-class mixture (30% slow), two samples per subject.
fn simulated_population(subjects: usize) -> SegmentedPopulation {
    let truth = plan(0.06, 0.4, 9.0, 0.3);
    let mixture = truth.population_mixture.clone().unwrap();
    let mut rng = Lcg(0x252_0175);
    let mut records = Vec::new();
    for index in 0..subjects {
        let name = format!("s{index:02}");
        let class = if rng.uniform() < 0.3 { 0 } else { 1 };
        let class_plan = bind_mixture_class(&truth, &mixture.classes[class]).unwrap();
        let eta = 0.3_f64.sqrt() * rng.normal();
        let times = [1.0 + 4.0 * rng.uniform(), 6.0 + 10.0 * rng.uniform()];
        let dose = record(
            &name,
            0,
            0.0,
            EventKind::Dose {
                administration: DoseAdministration::Iv,
                amount: Some(100.0),
                rate: None,
                duration: None,
                lag: None,
                bioavailability: None,
                tags: Default::default(),
            },
            false,
        );
        let skeleton: Vec<EventRecord> = std::iter::once(dose.clone())
            .chain(times.iter().enumerate().map(|(i, t)| {
                record(
                    &name,
                    i + 1,
                    *t,
                    EventKind::Observation { value: 0.0 },
                    true,
                )
            }))
            .collect();
        let subject = compile_events(&skeleton).unwrap().subjects.remove(0);
        let predictions = simulate_subject(
            &class_plan,
            &subject,
            &[eta],
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        records.push(dose);
        for (i, prediction) in predictions.iter().enumerate() {
            records.push(record(
                &name,
                i + 1,
                prediction.time,
                EventKind::Observation {
                    value: prediction.prediction + 9.0 * rng.normal(),
                },
                true,
            ));
        }
    }
    compile_events(&records).unwrap()
}

fn policy() -> RuntimePolicy {
    RuntimePolicy {
        eta_tolerance: 1e-9,
        eta_max_iterations: 400,
        ..RuntimePolicy::default()
    }
}

fn config(nodes: usize) -> FitConfig {
    FitConfig {
        max_iterations: 400,
        gradient_tolerance: 1e-5,
        marginal_approximation: MarginalApproximation::from_nodes(nodes).unwrap(),
        ..FitConfig::default()
    }
}

fn norm(values: &[f64]) -> f64 {
    values.iter().map(|v| v * v).sum::<f64>().sqrt()
}

const ROUTED: [OptimizerKind; 7] = [
    OptimizerKind::Rtr,
    OptimizerKind::Bfgs,
    OptimizerKind::Lbfgs,
    OptimizerKind::Rbfgs,
    OptimizerKind::NaturalGradient,
    OptimizerKind::Fisher,
    OptimizerKind::Euclidean,
];

#[test]
fn every_routed_optimizer_stationarizes_the_adaptive_mixture_gradient_and_not_the_laplace_one() {
    let population = simulated_population(24);
    let initial = plan(0.1, 0.3, 10.0, 0.4);
    let nodes = 5;
    let mut report = Vec::new();
    for optimizer in ROUTED {
        let fit = fit_with_optimizer(optimizer, &initial, &population, &policy(), &config(nodes))
            .unwrap_or_else(|error| panic!("{optimizer:?}: {error}"));
        let fitted = fit.model.compile().unwrap();

        // The result declares exactly what it optimized.
        let declaration = fit
            .marginal_approximation
            .as_ref()
            .expect("adaptive declaration");
        assert_eq!(declaration.objective_name, ADAPTIVE_GAUSS_HERMITE_NAME);
        assert_eq!(declaration.nodes_per_dimension, nodes);
        assert_eq!(
            fit.population_evaluation.objective_name,
            ADAPTIVE_GAUSS_HERMITE_NAME
        );

        // The reported objective is the class-marginalized adaptive objective at the fitted point
        // (fitted weights included), to rounding.
        let independent = evaluate_population_with_approximation(
            &fitted,
            &population,
            &policy(),
            MarginalApproximation::from_nodes(nodes).unwrap(),
            None,
            None,
        )
        .unwrap()
        .objective
        .unwrap();
        assert!(
            (fit.objective - independent).abs() < 1e-6 * independent.abs().max(1.0),
            "{optimizer:?}: reported {} vs independent adaptive mixture objective {independent}",
            fit.objective
        );

        // Stationarity of the declared objective over theta and the weight coordinate.
        let agq =
            population_mixture_agq_nll_closure_cached(&fitted, &population, &policy(), nodes, None)
                .unwrap();
        let laplace = population_mixture_laplace_nll_implicit_function_theorem_closure_cached(
            &fitted,
            &population,
            &policy(),
            None,
        )
        .unwrap();
        let joint = |closure: &mantra_information::PopulationMixtureClosure| -> Vec<f64> {
            let mut values = closure.gradient.gradient.values.clone();
            values.extend(
                closure
                    .weight
                    .as_ref()
                    .expect("fitted weights")
                    .gradient
                    .clone(),
            );
            values
        };
        let (agq_norm, laplace_norm) = (norm(&joint(&agq)), norm(&joint(&laplace)));
        report.push((optimizer, fit.converged, agq_norm, laplace_norm));
        assert!(
            fit.converged,
            "{optimizer:?} did not converge (|g_agq| = {agq_norm})"
        );
        assert!(
            agq_norm < 5e-2,
            "{optimizer:?}: adaptive mixture gradient norm {agq_norm}"
        );
        assert!(
            laplace_norm > 10.0 * agq_norm.max(1e-6),
            "{optimizer:?}: the Laplace mixture gradient at the adaptive optimum must be visibly \
             nonzero (|g_laplace| = {laplace_norm}, |g_agq| = {agq_norm}); the fit may have \
             optimized the Laplace mixture"
        );
    }
    eprintln!("{report:#?}");
}

#[test]
fn a_one_node_mixture_request_is_exactly_the_default_fit() {
    let population = simulated_population(16);
    let initial = plan(0.1, 0.3, 10.0, 0.4);
    let default = fit_with_optimizer(
        OptimizerKind::Rtr,
        &initial,
        &population,
        &policy(),
        &FitConfig::default(),
    )
    .unwrap();
    let one = fit_with_optimizer(
        OptimizerKind::Rtr,
        &initial,
        &population,
        &policy(),
        &FitConfig {
            marginal_approximation: MarginalApproximation::from_nodes(1).unwrap(),
            ..FitConfig::default()
        },
    )
    .unwrap();
    assert_eq!(
        serde_json::to_string(&default).unwrap(),
        serde_json::to_string(&one).unwrap()
    );
    assert!(default.marginal_approximation.is_none());
}

// ---- uncertainty and the eta predictor read the fit's own objective -----------------------------

use mantra_fit::{
    estimate_parameter_uncertainty, ParameterUncertaintyRequest, UncertaintyDrawRequest,
};
use mantra_information::mixture_hessian_with_weight_coordinates;
use mantra_model::ModelPackage;

fn package(plan: &ExecutableModelPlan) -> ModelPackage {
    load_model_package(
        &serde_json::to_vec(&json!({
            "schema_version": "mantra.model-package/v1alpha5",
            "scientific_model": serde_json::to_value(&plan.model).unwrap(),
            "data_bindings": [], "capability_requirements": [], "extensions": {}
        }))
        .unwrap(),
    )
    .unwrap()
    .package
}

#[test]
fn uncertainty_of_an_adaptive_mixture_fit_uses_the_class_marginalized_adaptive_curvature() {
    let nodes = 5;
    let population = simulated_population(24);
    let initial = plan(0.1, 0.3, 10.0, 0.4);
    let start = package(&initial);
    let fit = fit_with_optimizer(
        OptimizerKind::Rtr,
        &initial,
        &population,
        &policy(),
        &config(nodes),
    )
    .unwrap();
    let request = ParameterUncertaintyRequest {
        draws: Some(UncertaintyDrawRequest {
            count: 12,
            ..UncertaintyDrawRequest::default()
        }),
        d_ofv: Some(Default::default()),
        ..ParameterUncertaintyRequest::default()
    };
    let report =
        estimate_parameter_uncertainty(&start, &fit, &population, &policy(), &request).unwrap();
    let metric = &report.provenance.metric;
    assert_eq!(
        metric.kind,
        mantra_fit::geometric_uncertainty::ExperimentalMetricKind::ObservedAgqHessian
    );
    assert!(
        metric
            .objective
            .contains("AdaptiveGaussHermiteContinuous (5 nodes per dimension"),
        "{}",
        metric.objective
    );
    assert!(report
        .provenance
        .d_ofv_assessment
        .contains("AdaptiveGaussHermiteContinuous"));

    // The metric is the dense class-marginalized adaptive Hessian over theta and the weights.
    let fitted = fit.model.compile().unwrap();
    let dense = |closure: &mantra_information::PopulationMixtureClosure| {
        mixture_hessian_with_weight_coordinates(&fitted, &population, closure)
            .unwrap()
            .information
            .values
    };
    let agq = dense(
        &population_mixture_agq_nll_closure_cached(&fitted, &population, &policy(), nodes, None)
            .unwrap(),
    );
    let laplace = dense(
        &population_mixture_laplace_nll_implicit_function_theorem_closure_cached(
            &fitted,
            &population,
            &policy(),
            None,
        )
        .unwrap(),
    );
    let (mut to_agq, mut to_laplace) = (0.0_f64, 0.0_f64);
    for i in 0..agq.len() {
        for j in 0..agq.len() {
            let reported = report.metric.values[i][j];
            to_agq = to_agq.max((reported - agq[i][j]).abs());
            to_laplace = to_laplace.max((reported - laplace[i][j]).abs());
        }
    }
    let scale = agq.iter().flatten().fold(0.0_f64, |m, v| m.max(v.abs()));
    assert!(
        to_agq < 1e-5 * scale,
        "reported metric is not the adaptive mixture Hessian (max gap {to_agq}, scale {scale})"
    );
    assert!(
        to_laplace > 10.0 * to_agq.max(1e-9),
        "the adaptive and Laplace mixture curvatures must be distinguishable (gap {to_laplace})"
    );
}

#[test]
fn the_eta_predictor_reaches_the_same_adaptive_mixture_optimum() {
    let population = simulated_population(24);
    let initial = plan(0.1, 0.3, 10.0, 0.4);
    for optimizer in [OptimizerKind::Rtr, OptimizerKind::Lbfgs] {
        let plain =
            fit_with_optimizer(optimizer, &initial, &population, &policy(), &config(5)).unwrap();
        let predicted = fit_with_optimizer(
            optimizer,
            &initial,
            &population,
            &RuntimePolicy {
                eta_predictor: mantra_model::EtaPredictorMode::AcceptedStepAndLineSearch,
                ..policy()
            },
            &config(5),
        )
        .unwrap();
        assert!(plain.converged && predicted.converged, "{optimizer:?}");
        assert!(
            (plain.objective - predicted.objective).abs() < 1e-6 * plain.objective.abs().max(1.0),
            "{optimizer:?}: plain {} vs predicted {}",
            plain.objective,
            predicted.objective
        );
    }
}
