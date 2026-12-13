//! Issue #222: every optimizer that accepts `FitConfig::marginal_approximation` fits the
//! `LaplaceExpectedCurvatureContinuous` objective, not `LaplaceContinuous` under another name.
//!
//! The discriminating property is stationarity, as for the adaptive Gauss-Hermite objective
//! (`agq_fit.rs`, whose sparse, noisy fixture this reuses): at the end of a fit the exact gradient
//! of the expected-curvature objective is (nearly) zero, while the exact Laplace gradient at the
//! same point is not.

use mantra_data::{
    compile_events, DoseAdministration, EventKind, EventRecord, SegmentedPopulation,
};
use mantra_engine::{evaluate_population_with_approximation, simulate_subject};
use mantra_fit::{fit_with_optimizer, FitConfig, OptimizerKind};
use mantra_information::expected_curvature_closure::population_expected_curvature_nll_closure_cached;
use mantra_information::population_laplace_nll_implicit_function_theorem_closure_cached;
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy, MarginalApproximation,
    RuntimePolicy, LAPLACE_EXPECTED_CURVATURE_NAME,
};
use mantra_types::math;
use mantra_types::{SemanticId, SubjectId};
use serde_json::{json, Value};

fn plan(ke: f64, sigma: f64, omega: f64) -> ExecutableModelPlan {
    let document: Value = json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "expected-curvature-fit",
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

fn config() -> FitConfig {
    FitConfig {
        max_iterations: 300,
        gradient_tolerance: 1e-6,
        marginal_approximation: MarginalApproximation::LaplaceExpectedCurvatureContinuous,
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
fn every_routed_optimizer_stationarizes_the_expected_curvature_gradient_and_not_the_laplace_one() {
    let population = simulated_population(14);
    let initial = plan(0.18, 11.0, 0.45);
    let mut report = Vec::new();
    for optimizer in ROUTED {
        let fit = fit_with_optimizer(optimizer, &initial, &population, &policy(), &config())
            .unwrap_or_else(|error| panic!("{optimizer:?}: {error}"));
        let fitted = fit.model.compile().unwrap();
        let declaration = fit
            .marginal_approximation
            .as_ref()
            .expect("expected-curvature declaration");
        assert_eq!(declaration.objective_name, LAPLACE_EXPECTED_CURVATURE_NAME);
        assert_eq!(
            fit.population_evaluation.objective_name,
            LAPLACE_EXPECTED_CURVATURE_NAME
        );
        let independent = evaluate_population_with_approximation(
            &fitted,
            &population,
            &policy(),
            MarginalApproximation::LaplaceExpectedCurvatureContinuous,
            None,
            None,
        )
        .unwrap()
        .objective
        .unwrap();
        assert!(
            (fit.objective - independent).abs() < 1e-6 * independent.abs().max(1.0),
            "{optimizer:?}: reported {} vs independent objective {independent}",
            fit.objective
        );
        let expected = population_expected_curvature_nll_closure_cached(
            &fitted,
            &population,
            &policy(),
            None,
            false,
        )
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
        let (expected_norm, laplace_norm) = (norm(&expected), norm(&laplace.gradient.values));
        report.push((optimizer, fit.converged, expected_norm, laplace_norm));
        assert!(
            fit.converged,
            "{optimizer:?} did not converge (|g| = {expected_norm})"
        );
        assert!(
            expected_norm < 5e-3,
            "{optimizer:?}: expected-curvature gradient norm {expected_norm}"
        );
        assert!(
            laplace_norm > 20.0 * expected_norm.max(1e-6),
            "{optimizer:?}: the Laplace gradient at the expected-curvature optimum must be visibly \
             nonzero (|g_laplace| = {laplace_norm}, |g| = {expected_norm}); the fit may have \
             optimized Laplace"
        );
    }
    eprintln!("{report:#?}");
}
