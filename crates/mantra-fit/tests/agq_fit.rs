//! Issue #252, stage 4: every optimizer that accepts `FitConfig::marginal_approximation` fits the
//! *adaptive Gauss-Hermite* objective, not `LaplaceContinuous` under another name.
//!
//! The discriminating property is stationarity. At the end of an AGQ fit the exact gradient of the
//! AGQ objective is (nearly) zero, while the exact gradient of the Laplace objective at the same
//! point is not: a fit that silently optimized Laplace (or drove an AGQ line search with a Laplace
//! gradient) fails one side or the other. The data are sparse and noisy with a skewed random-effect
//! posterior, so the two optima genuinely differ.

use mantra_data::{
    compile_events, DoseAdministration, EventKind, EventRecord, SegmentedPopulation,
};
use mantra_engine::{evaluate_population_with_approximation, simulate_subject};
use mantra_fit::{fit_with_optimizer, FitConfig, OptimizerKind};
use mantra_information::{
    population_agq_nll_gradient_cached, population_agq_nll_observed_hessian_cached,
    population_laplace_nll_implicit_function_theorem_closure_cached,
};
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy, MarginalApproximation,
    RuntimePolicy, ADAPTIVE_GAUSS_HERMITE_NAME,
};
use mantra_types::math;
use mantra_types::{SemanticId, SubjectId};
use serde_json::{json, Value};

fn plan(ke: f64, sigma: f64, omega: f64) -> ExecutableModelPlan {
    let document: Value = json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "agq-fit",
            "parameters": [
                {"id": "KE", "value": ke, "unit": {"symbol": "1/h"}, "domain": "positive", "role": "structural"},
                {"id": "SIGMA", "value": sigma, "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"}
            ],
            "random_effects": [{"id": "IIV", "effects": ["ETA_KE"], "covariance": [[omega]]}],
            "individual_parameters": [
                {"id": "ke", "unit": {"symbol": "1/h"}, "expression": {"op": "multiply", "args": [
                    {"op": "fixed", "id": "KE"},
                    {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_KE"}}]}}
            ],
            "components": [{
                "kind": "matrix_exponential", "id": "PK", "compartments": ["Central"], "transfers": [],
                "eliminations": [{"compartment": "Central", "rate": "ke"}],
                "dose_compartment": "Central"
            }],
            "endpoints": [{"id": "DV", "component": "PK",
                           "prediction": {"compartment": {"id": "Central"}},
                           "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA"}}]
        },
        "data_bindings": [], "capability_requirements": [], "extensions": {}
    });
    load_model_package(&serde_json::to_vec(&document).unwrap())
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

/// Sparse, noisy data simulated from the true model: two late-ish samples per subject.
fn simulated_population(subjects: usize) -> SegmentedPopulation {
    let truth = plan(0.25, 14.0, 0.7);
    let mut rng = Lcg(0x05EE_D252);
    let mut records = Vec::new();
    for index in 0..subjects {
        let name = format!("s{index:02}");
        let eta = 0.7_f64.sqrt() * rng.normal();
        let times = [1.0 + 5.0 * rng.uniform(), 6.0 + 8.0 * rng.uniform()];
        let skeleton: Vec<EventRecord> = std::iter::once(record(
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
        ))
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
        let predictions =
            simulate_subject(&truth, &subject, &[eta], GenericOdeSolverPolicy::default()).unwrap();
        records.push(skeleton[0].clone());
        for (i, prediction) in predictions.iter().enumerate() {
            records.push(record(
                &name,
                i + 1,
                prediction.time,
                EventKind::Observation {
                    value: prediction.prediction + 14.0 * rng.normal(),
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
        max_iterations: 300,
        gradient_tolerance: 1e-6,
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
fn every_routed_optimizer_stationarizes_the_agq_gradient_and_not_the_laplace_one() {
    let population = simulated_population(14);
    let initial = plan(0.18, 11.0, 0.45);
    let nodes = 9;
    let mut report = Vec::new();
    for optimizer in ROUTED {
        let fit = fit_with_optimizer(optimizer, &initial, &population, &policy(), &config(nodes))
            .unwrap_or_else(|error| panic!("{optimizer:?}: {error}"));
        let fitted = fit.model.compile().unwrap();

        // The result declares exactly what it optimized.
        let declaration = fit
            .marginal_approximation
            .as_ref()
            .expect("AGQ declaration");
        assert_eq!(declaration.objective_name, ADAPTIVE_GAUSS_HERMITE_NAME);
        assert_eq!(declaration.nodes_per_dimension, nodes);
        assert_eq!(
            fit.population_evaluation.objective_name,
            ADAPTIVE_GAUSS_HERMITE_NAME
        );

        // The reported objective is the AGQ objective at the fitted point, to rounding.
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
            "{optimizer:?}: reported {} vs independent AGQ objective {independent}",
            fit.objective
        );

        // Stationarity: the AGQ gradient vanishes, the Laplace gradient does not.
        let agq = population_agq_nll_gradient_cached(&fitted, &population, &policy(), nodes, None)
            .unwrap()
            .gradient
            .gradient
            .values;
        let (laplace, _) = population_laplace_nll_implicit_function_theorem_closure_cached(
            &fitted,
            &population,
            &policy(),
            None,
        )
        .unwrap();
        let (agq_norm, laplace_norm) = (norm(&agq), norm(&laplace.gradient.values));
        report.push((optimizer, fit.converged, agq_norm, laplace_norm));
        assert!(
            fit.converged,
            "{optimizer:?} did not converge (|g_agq| = {agq_norm})"
        );
        assert!(
            agq_norm < 5e-3,
            "{optimizer:?}: AGQ gradient norm {agq_norm}"
        );
        assert!(
            laplace_norm > 20.0 * agq_norm.max(1e-6),
            "{optimizer:?}: the Laplace gradient at the AGQ optimum must be visibly nonzero \
             (|g_laplace| = {laplace_norm}, |g_agq| = {agq_norm}); the fit may have optimized Laplace"
        );
    }
    eprintln!("{report:#?}");
}

#[test]
fn a_one_node_request_is_exactly_the_default_fit() {
    let population = simulated_population(10);
    let initial = plan(0.18, 11.0, 0.45);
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
    assert_eq!(
        default.population_evaluation.objective_name,
        "LaplaceContinuous"
    );
}

#[test]
fn unsupported_combinations_are_rejected_by_name() {
    let population = simulated_population(8);
    let initial = plan(0.18, 11.0, 0.45);
    let reject = |optimizer: OptimizerKind, policy: RuntimePolicy| -> String {
        fit_with_optimizer(optimizer, &initial, &population, &policy, &config(5))
            .err()
            .unwrap_or_else(|| panic!("{optimizer:?} must reject"))
            .to_string()
    };
    let joint = reject(OptimizerKind::JointSimultaneous, policy());
    assert!(joint.contains("AdaptiveGaussHermiteContinuous"), "{joint}");
    let adjoint = reject(
        OptimizerKind::Lbfgs,
        RuntimePolicy {
            laplace_gradient_backend: mantra_model::LaplaceGradientBackend::ImplicitAdjoint,
            ..policy()
        },
    );
    assert!(adjoint.contains("implicit_adjoint"), "{adjoint}");
    let adaptive = reject(
        OptimizerKind::Rtr,
        RuntimePolicy {
            rtr_curvature: mantra_model::RtrCurvature::Adaptive,
            ..policy()
        },
    );
    assert!(adaptive.contains("rtr_curvature"), "{adaptive}");
    let guard = reject(
        OptimizerKind::Rtr,
        RuntimePolicy {
            max_quadrature_points_per_subject: 4,
            ..policy()
        },
    );
    assert!(guard.contains("5^1 = 5"), "{guard}");
}

// ---- uncertainty consumers read the fit's own objective -----------------------------------------

use mantra_fit::{
    estimate_parameter_uncertainty, estimate_sir_uncertainty, ParameterUncertaintyRequest,
    SirRequest, SirStage, UncertaintyDrawRequest,
};
use mantra_manifolds::SpdPoint;
use mantra_model::ModelPackage;

fn package(ke: f64, sigma: f64, omega: f64) -> ModelPackage {
    let plan = plan(ke, sigma, omega);
    ModelPackage {
        scientific_model: plan.model.clone(),
        ..load_model_package(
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
}

fn agq_fit(nodes: usize) -> (mantra_fit::FitResult, SegmentedPopulation, ModelPackage) {
    let population = simulated_population(14);
    let start = package(0.18, 11.0, 0.45);
    let initial = start.compile().unwrap();
    let fit = fit_with_optimizer(
        OptimizerKind::Rtr,
        &initial,
        &population,
        &policy(),
        &config(nodes),
    )
    .unwrap();
    (fit, population, start)
}

fn plan_at_coordinates(base: &ExecutableModelPlan, coordinates: &[f64]) -> ExecutableModelPlan {
    let p = base.fixed_parameter_ids.len();
    let r = base.residual_parameter_count();
    let (fixed, rest) = coordinates.split_at(p);
    let (residual, omega) = rest.split_at(r);
    let matrix = SpdPoint::from_coordinates(base.eta_dimension(), omega)
        .unwrap()
        .into_matrix();
    base.with_fixed_log_coordinates(fixed)
        .unwrap()
        .with_residual_log_coordinates(residual)
        .unwrap()
        .with_omega(&matrix)
        .unwrap()
}

#[test]
fn uncertainty_of_an_agq_fit_uses_the_agq_curvature_and_scores_draws_under_the_agq_objective() {
    let nodes = 7;
    let (fit, population, start) = agq_fit(nodes);
    let request = ParameterUncertaintyRequest {
        draws: Some(UncertaintyDrawRequest {
            count: 20,
            ..UncertaintyDrawRequest::default()
        }),
        d_ofv: Some(Default::default()),
        ..ParameterUncertaintyRequest::default()
    };
    let report =
        estimate_parameter_uncertainty(&start, &fit, &population, &policy(), &request).unwrap();

    // The provenance names the AGQ operator and node count, not the Laplace Hessian.
    let metric = &report.provenance.metric;
    assert_eq!(
        metric.kind,
        mantra_fit::geometric_uncertainty::ExperimentalMetricKind::ObservedAgqHessian
    );
    assert!(
        metric
            .objective
            .contains("AdaptiveGaussHermiteContinuous (7 nodes per dimension"),
        "{}",
        metric.objective
    );
    assert!(report
        .provenance
        .d_ofv_assessment
        .contains("AdaptiveGaussHermiteContinuous"));
    assert!(!report
        .provenance
        .d_ofv_assessment
        .contains("LaplaceContinuous"));

    // The metric is the exact AGQ observed Hessian at the fitted point (ridge-free where PD).
    let fitted = fit.model.compile().unwrap();
    let agq_hessian =
        population_agq_nll_observed_hessian_cached(&fitted, &population, &policy(), nodes, None)
            .unwrap()
            .hessian
            .unwrap()
            .information
            .values;
    let laplace_hessian = population_laplace_nll_implicit_function_theorem_closure_cached(
        &fitted,
        &population,
        &policy(),
        None,
    )
    .unwrap()
    .1
    .information
    .values;
    let (mut to_agq, mut to_laplace) = (0.0_f64, 0.0_f64);
    for i in 0..agq_hessian.len() {
        for j in 0..agq_hessian.len() {
            let reported = report.metric.values[i][j];
            to_agq = to_agq.max((reported - agq_hessian[i][j]).abs());
            to_laplace = to_laplace.max((reported - laplace_hessian[i][j]).abs());
        }
    }
    let scale = agq_hessian
        .iter()
        .flatten()
        .fold(0.0_f64, |m, v| m.max(v.abs()));
    assert!(
        to_agq < 1e-5 * scale,
        "reported metric is not the AGQ Hessian (max gap {to_agq}, scale {scale})"
    );
    assert!(
        to_laplace > 10.0 * to_agq.max(1e-9),
        "the AGQ and Laplace curvatures must be distinguishable here (gap to Laplace {to_laplace})"
    );

    // Every successful draw's objective is the AGQ objective at that draw, evaluated independently.
    let base = start.compile().unwrap();
    let mut checked = 0;
    for draw in report.draws.iter().filter(|d| d.objective.is_some()) {
        let candidate = plan_at_coordinates(&base, draw.coordinates.as_ref().unwrap());
        let independent = evaluate_population_with_approximation(
            &candidate,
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
            (draw.objective.unwrap() - independent).abs() < 1e-6 * independent.abs().max(1.0),
            "draw {}: reported {} vs independent AGQ {independent}",
            draw.draw,
            draw.objective.unwrap()
        );
        checked += 1;
    }
    assert!(
        checked >= 10,
        "too few successful draws to check ({checked})"
    );
}

#[test]
fn sir_of_an_agq_fit_is_scored_under_the_agq_objective() {
    let (fit, population, start) = agq_fit(5);
    let request = SirRequest {
        schedule: vec![SirStage {
            candidates: 60,
            resamples: 30,
        }],
        ..SirRequest::default()
    };
    let report = estimate_sir_uncertainty(&start, &fit, &population, &policy(), &request).unwrap();
    let description = serde_json::to_string(&report.provenance).unwrap();
    assert!(
        description.contains("AdaptiveGaussHermiteContinuous"),
        "{description}"
    );
    assert!(
        !description.contains("declared LaplaceContinuous objective"),
        "{description}"
    );
}

#[test]
fn the_eta_predictor_reaches_the_same_agq_optimum() {
    let population = simulated_population(14);
    let initial = plan(0.18, 11.0, 0.45);
    for optimizer in [OptimizerKind::Rtr, OptimizerKind::Lbfgs] {
        let plain =
            fit_with_optimizer(optimizer, &initial, &population, &policy(), &config(7)).unwrap();
        let predicted = fit_with_optimizer(
            optimizer,
            &initial,
            &population,
            &RuntimePolicy {
                eta_predictor: mantra_model::EtaPredictorMode::AcceptedStepAndLineSearch,
                ..policy()
            },
            &config(7),
        )
        .unwrap();
        assert!(plain.converged && predicted.converged, "{optimizer:?}");
        assert!(
            (plain.objective - predicted.objective).abs() < 1e-6 * plain.objective.abs().max(1.0),
            "{optimizer:?}: {} vs {}",
            plain.objective,
            predicted.objective
        );
        assert_eq!(
            predicted.population_evaluation.objective_name,
            ADAPTIVE_GAUSS_HERMITE_NAME
        );
    }
}
