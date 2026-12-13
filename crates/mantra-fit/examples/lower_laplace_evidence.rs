//! Issue #222's evidence for the lower-Laplace objectives (`docs/lower-laplace.md`), written to one
//! JSON report that `validation/scripts/render_lower_laplace.py` turns into
//! `validation/lower_laplace/` (figures and tables):
//!
//! 1. derivative accuracy: the conditional law's exact score, the expected-curvature closure's
//!    exact gradient and observed Hessian, against central differences of each objective's own
//!    value (every mode re-solved);
//! 2. the independent reference (`mantra_reference::lower_laplace`), subject by subject, with the
//!    distance of each plausible wrong variant;
//! 3. the four objectives at one point on every fixture, and along one coordinate;
//! 4. every routed optimizer on the expected-curvature objective: its gradient and the Laplace
//!    gradient at the fit;
//! 5. estimates and standard errors of one simulated population under each objective.
//!
//! Usage: `lower_laplace_evidence OUT.json`.

use mantra_data::{
    compile_events, load_event_document, DoseAdministration, EventKind, EventRecord,
    SegmentedPopulation,
};
use mantra_engine::{
    evaluate_population_with_approximation, simulate_subject, PredictionRecordState,
};
use mantra_fit::{
    estimate_parameter_uncertainty, fit_first_order_gaussian, fit_with_optimizer, FitConfig,
    OptimizerKind, ParameterUncertaintyRequest, PopulationObjective,
};
use mantra_information::expected_curvature_closure::population_expected_curvature_nll_closure_cached;
use mantra_information::linearization::LinearizationPoint;
use mantra_information::{
    first_order_gaussian_evaluation,
    population_laplace_nll_implicit_function_theorem_closure_cached, FirstOrderInformationVariant,
    FirstOrderWant,
};
use mantra_manifolds::covariance_chart::CovarianceChart;
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy, MarginalApproximation,
    ModelPackage, RuntimePolicy,
};
use mantra_reference::lower_laplace::{
    conditional_gaussian_nll, expected_curvature_nll, Subject, Variant,
};
use mantra_types::{math, SemanticId, SubjectId};
use serde_json::{json, Value};

const FIX: &str = "validation/design_information/fixtures";

fn load(model: &str, events: &str) -> (ExecutableModelPlan, SegmentedPopulation) {
    let plan = load_model_package(&std::fs::read(model).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap();
    let events = load_event_document(&std::fs::read(events).unwrap()).unwrap();
    (plan, compile_events(&events.document.records).unwrap())
}

fn fixture(name: &str) -> (ExecutableModelPlan, SegmentedPopulation) {
    match name {
        "lmm" => load(
            &format!("{FIX}/lmm.model.json"),
            &format!("{FIX}/lmm.events.json"),
        ),
        other => load(
            &format!("{FIX}/oral_{other}.model.json"),
            &format!("{FIX}/oral.events.json"),
        ),
    }
}

fn policy() -> RuntimePolicy {
    RuntimePolicy {
        eta_tolerance: 1e-12,
        ..RuntimePolicy::default()
    }
}

fn coordinates(plan: &ExecutableModelPlan) -> Vec<f64> {
    let mut x = plan.free_fixed_coordinates();
    x.extend(plan.free_residual_log_coordinates());
    x.extend(
        plan.free_omega_chart_point()
            .unwrap()
            .coordinates()
            .unwrap(),
    );
    x
}

fn at(plan: &ExecutableModelPlan, x: &[f64]) -> ExecutableModelPlan {
    let p = plan.free_fixed_coordinates().len();
    let r = plan.free_residual_log_coordinates().len();
    plan.with_free_fixed_coordinates(&x[..p])
        .unwrap()
        .with_free_residual_log_coordinates(&x[p..p + r])
        .unwrap()
        .with_free_omega_coordinates(&x[p + r..])
        .unwrap()
}

fn approximation_value(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    approximation: MarginalApproximation,
) -> f64 {
    evaluate_population_with_approximation(plan, population, &policy(), approximation, None, None)
        .unwrap()
        .objective
        .unwrap()
}

fn law_value(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    point: LinearizationPoint,
) -> f64 {
    first_order_gaussian_evaluation(
        plan,
        population,
        point,
        FirstOrderInformationVariant::Full,
        FirstOrderWant::Value,
        &policy(),
    )
    .unwrap()
    .value
    .unwrap()
}

fn relative(got: f64, want: f64) -> f64 {
    (got - want).abs() / want.abs().max(1.0)
}

const EC: MarginalApproximation = MarginalApproximation::LaplaceExpectedCurvatureContinuous;

/// 1. Exact derivatives against central differences of the objective's own value.
fn derivatives() -> Vec<Value> {
    let h = 1e-5;
    let mut out = Vec::new();
    for case in ["combined", "proportional", "lognormal"] {
        let (plan, population) = fixture(case);
        let x = coordinates(&plan);
        let closure = population_expected_curvature_nll_closure_cached(
            &plan,
            &population,
            &policy(),
            None,
            true,
        )
        .unwrap();
        let gradient = closure.gradient.gradient.values;
        let hessian = closure.hessian.unwrap().information.values;
        let score = first_order_gaussian_evaluation(
            &plan,
            &population,
            LinearizationPoint::ConditionalMode,
            FirstOrderInformationVariant::Full,
            FirstOrderWant::ValueScoreFisher,
            &policy(),
        )
        .unwrap()
        .score
        .unwrap();
        let (mut worst_gradient, mut worst_hessian, mut worst_score) = (0.0_f64, 0.0_f64, 0.0_f64);
        for a in 0..x.len() {
            let (mut up, mut down) = (x.clone(), x.clone());
            up[a] += h;
            down[a] -= h;
            let (pu, pd) = (at(&plan, &up), at(&plan, &down));
            let fd = (approximation_value(&pu, &population, EC)
                - approximation_value(&pd, &population, EC))
                / (2.0 * h);
            worst_gradient = worst_gradient.max(relative(gradient[a], fd));
            let fd_score = (law_value(&pu, &population, LinearizationPoint::ConditionalMode)
                - law_value(&pd, &population, LinearizationPoint::ConditionalMode))
                / (2.0 * h);
            worst_score = worst_score.max(relative(score[a], fd_score));
            let g = |plan: &ExecutableModelPlan| {
                population_expected_curvature_nll_closure_cached(
                    plan,
                    &population,
                    &policy(),
                    None,
                    false,
                )
                .unwrap()
                .gradient
                .gradient
                .values
            };
            let (gu, gd) = (g(&pu), g(&pd));
            for b in 0..x.len() {
                worst_hessian =
                    worst_hessian.max(relative(hessian[a][b], (gu[b] - gd[b]) / (2.0 * h)));
            }
        }
        out.push(json!({"case": case, "objective": "LaplaceExpectedCurvatureContinuous", "quantity": "gradient", "max_relative_error": worst_gradient, "coordinates": x.len()}));
        out.push(json!({"case": case, "objective": "LaplaceExpectedCurvatureContinuous", "quantity": "observed Hessian", "max_relative_error": worst_hessian, "coordinates": x.len()}));
        out.push(json!({"case": case, "objective": "FirstOrderConditionalGaussianContinuous", "quantity": "score", "max_relative_error": worst_score, "coordinates": x.len()}));
    }
    out
}

/// 2. The independent reference, subject by subject.
fn reference() -> Vec<Value> {
    let mut out = Vec::new();
    for case in ["combined", "proportional"] {
        let (plan, population) = fixture(case);
        let expected =
            evaluate_population_with_approximation(&plan, &population, &policy(), EC, None, None)
                .unwrap();
        let conditional = first_order_gaussian_evaluation(
            &plan,
            &population,
            LinearizationPoint::ConditionalMode,
            FirstOrderInformationVariant::Full,
            FirstOrderWant::Value,
            &policy(),
        )
        .unwrap();
        let residual = plan.endpoint_residual(0).clone();
        for subject in &population.subjects {
            let predict = |eta: &[f64]| -> Vec<f64> {
                simulate_subject(&plan, subject, eta, GenericOdeSolverPolicy::default())
                    .unwrap()
                    .into_iter()
                    .filter(|p| p.record_state == PredictionRecordState::Observed)
                    .map(|p| p.prediction)
                    .collect()
            };
            let observations: Vec<f64> = subject
                .events
                .iter()
                .filter_map(|e| match e.event {
                    EventKind::Observation { value } => Some(value),
                    _ => None,
                })
                .collect();
            let variance = |_: usize, f: f64| residual.variance(f, None);
            let reference = Subject {
                observations: &observations,
                predictions: &predict,
                variance: &variance,
                omega: &plan.omega,
            };
            let ec = expected
                .subjects
                .iter()
                .find(|s| s.subject == subject.subject)
                .unwrap()
                .laplace_nll;
            let cl = conditional
                .subjects
                .iter()
                .find(|s| s.subject == subject.subject)
                .unwrap()
                .value;
            out.push(json!({
                "case": case, "subject": subject.subject.0, "objective": "LaplaceExpectedCurvatureContinuous",
                "production": ec, "reference": expected_curvature_nll(&reference, Variant::Correct),
                "variants": {"weight without the variance's information": expected_curvature_nll(&reference, Variant::DropVarianceInformation)},
            }));
            out.push(json!({
                "case": case, "subject": subject.subject.0, "objective": "FirstOrderConditionalGaussianContinuous",
                "production": cl, "reference": conditional_gaussian_nll(&reference, Variant::Correct),
                "variants": {
                    "residual variance at the mode": conditional_gaussian_nll(&reference, Variant::VarianceAtMode),
                    "mean without - J eta_hat": conditional_gaussian_nll(&reference, Variant::UnshiftedMean),
                },
            }));
        }
    }
    out
}

/// 3. The four objectives at the fixture's own point, and along one coordinate.
fn objectives() -> (Vec<Value>, Value) {
    let values = |plan: &ExecutableModelPlan, population: &SegmentedPopulation| {
        json!({
            "LaplaceContinuous": approximation_value(plan, population, MarginalApproximation::LaplaceContinuous),
            "LaplaceExpectedCurvatureContinuous": approximation_value(plan, population, EC),
            "FirstOrderConditionalGaussianContinuous": law_value(plan, population, LinearizationPoint::ConditionalMode),
            "FirstOrderGaussianContinuous": law_value(plan, population, LinearizationPoint::Zero),
        })
    };
    let mut at_point = Vec::new();
    for case in ["lmm", "combined", "proportional", "lognormal"] {
        let (plan, population) = fixture(case);
        at_point.push(json!({"case": case, "values": values(&plan, &population)}));
    }
    // A profile along the first Omega coordinate of the proportional fixture.
    let (plan, population) = fixture("proportional");
    let x = coordinates(&plan);
    let index = plan.free_fixed_coordinates().len() + plan.free_residual_log_coordinates().len();
    let label = mantra_information::first_order_gaussian_layout(&plan)
        .unwrap()
        .parameters[index]
        .clone();
    let mut points = Vec::new();
    for k in 0..=24 {
        let shift = -1.2 + 0.1 * k as f64;
        let mut moved = x.clone();
        moved[index] += shift;
        points.push(json!({"shift": shift, "values": values(&at(&plan, &moved), &population)}));
    }
    (
        at_point,
        json!({"case": "proportional", "coordinate": label, "start": x[index], "points": points}),
    )
}

// ---- 4 and 5: a simulated population (the sparse, noisy one-compartment fixture of
// `tests/agq_fit.rs`), on which the objectives' optima differ. ----

fn package(ke: f64, sigma: f64, omega: f64) -> ModelPackage {
    let document: Value = json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "lower-laplace-evidence",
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

fn simulated_population(subjects: usize) -> SegmentedPopulation {
    let truth = package(0.25, 14.0, 0.7).compile().unwrap();
    let mut rng = Lcg(0x05EE_D252);
    let mut records = Vec::new();
    for index in 0..subjects {
        let name = format!("s{index:02}");
        let eta = 0.7_f64.sqrt() * rng.normal();
        let times = [1.0 + 5.0 * rng.uniform(), 6.0 + 8.0 * rng.uniform()];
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
        let predictions =
            simulate_subject(&truth, &subject, &[eta], GenericOdeSolverPolicy::default()).unwrap();
        records.push(dose);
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

fn fit_policy() -> RuntimePolicy {
    RuntimePolicy {
        eta_tolerance: 1e-9,
        eta_max_iterations: 400,
        ..RuntimePolicy::default()
    }
}

fn norm(values: &[f64]) -> f64 {
    values.iter().map(|v| v * v).sum::<f64>().sqrt()
}

/// 4. Every routed optimizer on the expected-curvature objective.
fn optimizers(population: &SegmentedPopulation) -> Vec<Value> {
    let initial = package(0.18, 11.0, 0.45).compile().unwrap();
    let config = FitConfig {
        max_iterations: 300,
        gradient_tolerance: 1e-6,
        marginal_approximation: EC,
        ..FitConfig::default()
    };
    [
        OptimizerKind::Rtr,
        OptimizerKind::Bfgs,
        OptimizerKind::Lbfgs,
        OptimizerKind::Rbfgs,
        OptimizerKind::NaturalGradient,
        OptimizerKind::Fisher,
        OptimizerKind::Euclidean,
    ]
    .into_iter()
    .map(|optimizer| {
        let fit = fit_with_optimizer(optimizer, &initial, population, &fit_policy(), &config).unwrap();
        let fitted = fit.model.compile().unwrap();
        let expected = population_expected_curvature_nll_closure_cached(&fitted, population, &fit_policy(), None, false)
            .unwrap()
            .gradient
            .gradient
            .values;
        let (laplace, _) = population_laplace_nll_implicit_function_theorem_closure_cached(
            &fitted, population, &fit_policy(), None,
        )
        .unwrap();
        json!({
            "optimizer": optimizer.name(), "converged": fit.converged, "iterations": fit.iterations.len(),
            "objective": fit.objective, "expected_curvature_gradient_norm": norm(&expected),
            "laplace_gradient_norm": norm(&laplace.gradient.values),
        })
    })
    .collect()
}

/// 5. Estimates and standard errors of the same population under each objective.
fn estimates(population: &SegmentedPopulation) -> Vec<Value> {
    let start = package(0.18, 11.0, 0.45);
    let initial = start.compile().unwrap();
    let mut out = Vec::new();
    for (name, approximation) in [
        (
            "LaplaceContinuous",
            MarginalApproximation::LaplaceContinuous,
        ),
        ("LaplaceExpectedCurvatureContinuous", EC),
    ] {
        let config = FitConfig {
            max_iterations: 300,
            gradient_tolerance: 1e-6,
            marginal_approximation: approximation,
            ..FitConfig::default()
        };
        let fit = fit_with_optimizer(
            OptimizerKind::Rtr,
            &initial,
            population,
            &fit_policy(),
            &config,
        )
        .unwrap();
        let report = estimate_parameter_uncertainty(
            &start,
            &fit,
            population,
            &fit_policy(),
            &ParameterUncertaintyRequest::default(),
        )
        .unwrap();
        out.push(json!({
            "objective": name, "optimizer": "rtr", "converged": fit.converged, "objective_value": fit.objective,
            "covariance": report.provenance.metric.objective,
            "parameters": report.parameter_summaries.iter().map(|s| json!({
                "parameter": s.descriptor.parameter, "estimate": s.natural.estimate, "standard_error": s.natural.standard_deviation,
            })).collect::<Vec<_>>(),
        }));
    }
    for (name, objective) in [
        (
            "FirstOrderGaussianContinuous",
            PopulationObjective::FirstOrderGaussianContinuous {
                information: FirstOrderInformationVariant::Full,
            },
        ),
        (
            "FirstOrderConditionalGaussianContinuous",
            PopulationObjective::FirstOrderConditionalGaussianContinuous {
                information: FirstOrderInformationVariant::Full,
            },
        ),
    ] {
        let config = FitConfig {
            max_iterations: 300,
            population_objective: objective,
            ..FitConfig::default()
        };
        let fit = fit_first_order_gaussian(&initial, population, &fit_policy(), &config).unwrap();
        let uncertainty = fit.uncertainty.as_ref().unwrap();
        out.push(json!({
            "objective": name, "optimizer": "full-fisher-rao-trust-region", "converged": fit.converged,
            "objective_value": fit.objective, "covariance": uncertainty.metric,
            "qualified": uncertainty.qualified,
            "parameters": uncertainty.parameter_summaries.iter().map(|s| json!({
                "parameter": s.descriptor.parameter, "estimate": s.natural.estimate, "standard_error": s.natural.standard_deviation,
            })).collect::<Vec<_>>(),
        }));
    }
    out
}

fn main() {
    let out = std::env::args()
        .nth(1)
        .expect("usage: lower_laplace_evidence OUT.json");
    let population = simulated_population(14);
    let (at_point, profile) = objectives();
    let report = json!({
        "schema": "mantra.lower-laplace-evidence/v1",
        "derivatives": derivatives(),
        "reference": reference(),
        "objectives_at_point": at_point,
        "profile": profile,
        "optimizers": optimizers(&population),
        "estimates": estimates(&population),
    });
    if let Some(parent) = std::path::Path::new(&out).parent() {
        std::fs::create_dir_all(parent).unwrap();
    }
    std::fs::write(&out, serde_json::to_string_pretty(&report).unwrap() + "\n").unwrap();
    eprintln!("wrote {out}");
}
