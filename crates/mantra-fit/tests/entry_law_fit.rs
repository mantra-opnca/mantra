//! Issue #401: fits of subjects who entered observation late, under each declared entry law.
//!
//! The hazard is constant given the subject, `h_i = H0 exp(ETA_H)`, so every conditional quantity
//! is closed form and each subject's marginal is one integral over a scalar normal, computed here
//! by a fine trapezoid that shares nothing with the engine's modes, solves or closures. The
//! adaptive Gauss-Hermite objective is held to that integral; the Laplace gradient and Hessian to
//! differences of the survival-selected value itself.
use mantra_data::{compile_event_document, CanonicalEventDocument, SegmentedPopulation};
use mantra_engine::time_to_event::{declare_entry_law, EntryLaw};
use mantra_fit::entry_selection::{refuse_survival_selected, survival_selected_objective_name};
use mantra_fit::{fit_with_optimizer, FitConfig, FitResult, OptimizerKind};
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy, GenericOdeTolerances,
    MarginalApproximation, ModelPackage, RuntimePolicy,
};
use mantra_types::math;
use serde_json::{json, Value};

const H0: f64 = 0.08;
const OMEGA: f64 = 0.8;
const ENTRY: f64 = 6.0;
const END: f64 = 30.0;

fn package(entry: bool) -> ModelPackage {
    let mut likelihood = json!({"kind": "time_to_event", "end_of_follow_up": "FU"});
    if entry {
        likelihood["entry"] = json!("ENTRY");
    }
    let document = json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "late-entry",
            "parameters": [
                {"id": "H0", "value": H0, "unit": {"symbol": "1/h"}, "domain": "positive", "role": "structural"}
            ],
            "random_effects": [{"id": "IIV", "effects": ["ETA_H"], "covariance": [[OMEGA]]}],
            "individual_parameters": [{"id": "H_i", "unit": {"symbol": "1/h"},
                "expression": {"op": "multiply", "args": [{"op": "fixed", "id": "H0"},
                    {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_H"}}]}}],
            "components": [{"kind": "generic_ode", "id": "PK", "compartments": ["A"],
                "derivatives": [{"op": "negate", "arg": {"op": "state", "id": "A"}}],
                "dosing": {"mode": "direct", "dose_compartment": "A"}}],
            "interface": {"outputs": [
                {"id": "HAZ", "expression": {"op": "individual", "id": "H_i"}}]},
            "endpoints": [{"id": "EVENT", "component": "PK",
                "prediction": {"output": {"id": "HAZ"}}, "likelihood": likelihood}]
        }
    });
    load_model_package(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .package
}

fn plan(entry: bool) -> ExecutableModelPlan {
    package(entry).compile().unwrap()
}

/// Uniforms and normals of a small congruential generator: the data depend on no MANTRA stream.
struct Draws(u64);

impl Draws {
    fn uniform(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }

    fn normal(&mut self) -> f64 {
        (-2.0 * math::ln(self.uniform())).sqrt() * math::cos(std::f64::consts::TAU * self.uniform())
    }
}

/// `subjects` survivors to their entry, drawn from the origin population: `(entry, time, event)`.
fn survivors(subjects: usize, seed: u64) -> Vec<(f64, f64, bool)> {
    let mut draws = Draws(seed);
    let mut kept = Vec::new();
    while kept.len() < subjects {
        let rate = H0 * math::exp(OMEGA.sqrt() * draws.normal());
        let entry = ENTRY * (1.0 + draws.uniform());
        let time = -math::ln(draws.uniform()) / rate;
        if time > entry {
            kept.push((entry, time.min(END), time < END));
        }
    }
    kept
}

fn population(subjects: &[(f64, f64, bool)]) -> SegmentedPopulation {
    let mut records: Vec<Value> = Vec::new();
    for (index, &(entry, time, event)) in subjects.iter().enumerate() {
        let row = 10 * index;
        let id = format!("s{index}");
        records.push(
            json!({"subject": id, "source_row": row, "time": 0.0, "order": null,
            "kind": "covariate_value", "covariate": "FU", "value": END}),
        );
        records.push(
            json!({"subject": id, "source_row": row + 1, "time": entry, "order": null,
            "kind": "series_event", "series": "ENTRY"}),
        );
        records.push(if event {
            json!({"subject": id, "source_row": row + 2, "time": time, "order": null,
                "kind": "observation", "value": time, "endpoint": "EVENT"})
        } else {
            json!({"subject": id, "source_row": row + 2, "time": time, "order": null,
                "kind": "censored_observation", "direction": "right", "uloq": time,
                "endpoint": "EVENT"})
        });
    }
    let document: CanonicalEventDocument = serde_json::from_value(json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "covariates": [{"id": "FU", "value": {"type": "numeric", "unit": "h"},
            "missingness": {"policy": "forbidden"}}],
        "series": [{"id": "ENTRY", "value": {"type": "marker"},
            "missingness": {"policy": "forbidden"}}],
        "records": records
    }))
    .unwrap();
    compile_event_document(&document).unwrap()
}

/// `-ln` of the integral of `exp(-h t) h^event` over the random effect.
fn marginal(h0: f64, omega: f64, exposure: f64, event: bool) -> f64 {
    let sd = omega.sqrt();
    let step = 0.005;
    let sum: f64 = (-2000..=2000)
        .map(|i| {
            let z = f64::from(i) * step;
            let hazard = h0 * math::exp(sd * z);
            math::exp(-hazard * exposure - 0.5 * z * z) * if event { hazard } else { 1.0 }
        })
        .sum();
    -math::ln(sum * step / std::f64::consts::TAU.sqrt())
}

fn exact(subjects: &[(f64, f64, bool)], h0: f64, omega: f64, law: EntryLaw) -> f64 {
    subjects
        .iter()
        .map(|&(entry, time, event)| match law {
            EntryLaw::EntrantPopulation => marginal(h0, omega, time - entry, event),
            EntryLaw::OriginPopulation => {
                marginal(h0, omega, time, event) - marginal(h0, omega, entry, false)
            }
        })
        .sum()
}

fn config(law: EntryLaw) -> FitConfig {
    FitConfig {
        entry_law: Some(law),
        max_iterations: 100,
        ..FitConfig::default()
    }
}

fn quadrature() -> MarginalApproximation {
    MarginalApproximation::from_nodes(25).unwrap()
}

fn policy() -> RuntimePolicy {
    RuntimePolicy {
        eta_tolerance: 1e-10,
        // At the default tolerance a line search stops where the predicted decrease is below the
        // solver's error (2e-5 here), which leaves a slope of 0.03.
        generic_ode_solver: GenericOdeSolverPolicy {
            tolerances: GenericOdeTolerances {
                rtol: 1e-10,
                atol: 1e-12,
                ..Default::default()
            },
            ..Default::default()
        },
        ..RuntimePolicy::default()
    }
}

fn estimates(fit: &FitResult) -> (f64, f64) {
    (
        fit.model.parameters[0].value,
        fit.model.random_effects[0].covariance[0][0],
    )
}

fn fit(optimizer: OptimizerKind, data: &SegmentedPopulation, config: &FitConfig) -> FitResult {
    fit_with_optimizer(optimizer, &plan(true), data, &policy(), config).unwrap()
}

/// The reported objective is the integral's at the reported estimates, and the integral is lowest
/// there; the entrant law, fitted to the same subjects, is another objective with another answer.
#[test]
fn each_law_is_fitted_to_its_own_integral() {
    let subjects = survivors(40, 11);
    let data = population(&subjects);
    let mut found = Vec::new();
    for law in [EntryLaw::EntrantPopulation, EntryLaw::OriginPopulation] {
        let config = FitConfig {
            marginal_approximation: quadrature(),
            ..config(law)
        };
        let fit = fit(OptimizerKind::Rtr, &data, &config);
        assert!(fit.converged, "{law:?}");
        let (h0, omega) = estimates(&fit);
        let value = exact(&subjects, h0, omega, law);
        assert!(
            (fit.objective - value).abs() < 1e-5 * value.abs(),
            "{law:?}: {} vs {value}",
            fit.objective
        );
        for (a, b) in [(1.02, 1.0), (0.98, 1.0), (1.0, 1.05), (1.0, 0.95)] {
            assert!(
                exact(&subjects, h0 * a, omega * b, law) > value - 1e-6,
                "{law:?}: the integral is lower beside the estimates"
            );
        }
        let record = fit.entry_law.as_deref().expect("the law is recorded");
        assert_eq!(record.law, law);
        match (&record.selection, law) {
            (None, EntryLaw::EntrantPopulation) => {
                refuse_survival_selected(&fit, "a reader").unwrap();
            }
            (Some(parts), EntryLaw::OriginPopulation) => {
                assert_eq!(fit.objective, parts.scored - parts.survival_to_entry);
                assert_eq!(
                    parts.subjects.len(),
                    fit.population_evaluation.subjects.len()
                );
                let by_subject: f64 = fit
                    .population_evaluation
                    .subjects
                    .iter()
                    .zip(&parts.subjects)
                    .map(|(scored, entry)| {
                        assert_eq!(scored.subject, entry.subject);
                        scored.laplace_nll - entry.survival_to_entry
                    })
                    .sum();
                assert!((by_subject - fit.objective).abs() < 1e-9 * fit.objective.abs());
                assert_eq!(
                    record.objective,
                    survival_selected_objective_name(&fit.population_evaluation.objective_name)
                );
                let error = refuse_survival_selected(&fit, "a reader").unwrap_err();
                assert!(error.to_string().contains("survival-to-entry"), "{error}");
            }
            other => panic!("{other:?}"),
        }
        found.push((h0, omega));
    }
    assert!(
        (found[0].0 / found[1].0 - 1.0).abs() > 0.1,
        "the two laws gave one hazard: {found:?}"
    );
}

/// The Laplace survival-selected value at a point, from the two populations' own evaluations.
fn laplace(plan: &ExecutableModelPlan, data: &SegmentedPopulation) -> f64 {
    let laws = declare_entry_law(plan, data, Some(EntryLaw::OriginPopulation))
        .unwrap()
        .unwrap();
    let value = |population: &SegmentedPopulation| {
        mantra_engine::evaluate_population(plan, population, &policy())
            .unwrap()
            .objective_value()
            .unwrap()
    };
    value(&laws.scored) - value(&laws.normalizer.unwrap())
}

/// Every optimizer that carries the term reaches one point, where the differenced value is flat.
#[test]
#[ignore = "heavy: run with just check-heavy"]
fn every_optimizer_that_carries_the_term_reaches_one_stationary_point() {
    let every = [
        OptimizerKind::Rtr,
        OptimizerKind::Rbfgs,
        OptimizerKind::Bfgs,
        OptimizerKind::Lbfgs,
        OptimizerKind::NaturalGradient,
        OptimizerKind::Fisher,
        OptimizerKind::Euclidean,
    ];
    reaches_one_stationary_point(&every, 80);
}

#[test]
fn a_trust_region_and_a_line_search_reach_one_stationary_point() {
    reaches_one_stationary_point(&[OptimizerKind::Rtr, OptimizerKind::Lbfgs], 40);
}

fn reaches_one_stationary_point(optimizers: &[OptimizerKind], subjects: usize) {
    let data = population(&survivors(subjects, 11));
    let mut reference: Option<(f64, f64, f64)> = None;
    for &optimizer in optimizers {
        let config = FitConfig {
            max_iterations: 400,
            ..config(EntryLaw::OriginPopulation)
        };
        let fit = fit(optimizer, &data, &config);
        let name = optimizer.name();
        assert!(fit.converged, "{name} did not converge");
        let (h0, omega) = estimates(&fit);
        let at = |h0: f64, omega: f64| {
            let mut package = package(true);
            package.scientific_model.parameters[0].value = h0;
            package.scientific_model.random_effects[0].covariance[0][0] = omega;
            laplace(&package.compile().unwrap(), &data)
        };
        let value = at(h0, omega);
        assert!(
            (fit.objective - value).abs() < 1e-7 * value.abs(),
            "{name}: {} vs {value}",
            fit.objective
        );
        let h = 1e-3f64;
        let (up, down) = (math::exp(h), math::exp(-h));
        let slope_h = (at(h0 * up, omega) - at(h0 * down, omega)) / (2.0 * h);
        let slope_o = (at(h0, omega * up) - at(h0, omega * down)) / (2.0 * h);
        assert!(
            slope_h.abs() < 0.02 && slope_o.abs() < 0.02,
            "{name}: slopes {slope_h}, {slope_o}"
        );
        match reference {
            None => reference = Some((h0, omega, fit.objective)),
            Some((h, o, objective)) => {
                assert!(
                    (h0 / h - 1.0).abs() < 0.01 && (omega / o - 1.0).abs() < 0.03,
                    "{name}: ({h0}, {omega}) vs ({h}, {o})"
                );
                assert!((fit.objective - objective).abs() < 1e-3, "{name}");
            }
        }
    }
}

/// The report's covariance is the inverse of the survival-selected value's own differenced
/// Hessian, and an information of the scored records alone is refused.
#[test]
fn the_uncertainty_is_the_selected_objectives_own() {
    let subjects = survivors(150, 7);
    let data = population(&subjects);
    let fit = fit(
        OptimizerKind::Rtr,
        &data,
        &config(EntryLaw::OriginPopulation),
    );
    let (h0, omega) = estimates(&fit);
    // Coordinates: `ln H0` and the log of Omega's Cholesky entry.
    let at = |a: f64, b: f64| {
        let mut package = package(true);
        package.scientific_model.parameters[0].value = h0 * math::exp(a);
        package.scientific_model.random_effects[0].covariance[0][0] = omega * math::exp(2.0 * b);
        laplace(&package.compile().unwrap(), &data)
    };
    let h = 0.02;
    let centre = at(0.0, 0.0);
    let aa = (at(h, 0.0) - 2.0 * centre + at(-h, 0.0)) / (h * h);
    let bb = (at(0.0, h) - 2.0 * centre + at(0.0, -h)) / (h * h);
    let ab = (at(h, h) - at(h, -h) - at(-h, h) + at(-h, -h)) / (4.0 * h * h);
    let expected = bb / (aa * bb - ab * ab);
    let request = mantra_fit::ParameterUncertaintyRequest::default();
    let report = mantra_fit::estimate_parameter_uncertainty(
        &package(true),
        &fit,
        &data,
        &policy(),
        &request,
    )
    .unwrap();
    let variance = report.coordinate_matrix_summary.covariance.unwrap()[0][0];
    assert!(
        (variance / expected - 1.0).abs() < 0.01,
        "{variance} vs {expected}"
    );
    let expected_information = mantra_fit::ParameterUncertaintyRequest {
        metric_operator: mantra_fit::MetricOperator::ExpectedBlockProductInformation,
        ..request
    };
    let error = mantra_fit::estimate_parameter_uncertainty(
        &package(true),
        &fit,
        &data,
        &policy(),
        &expected_information,
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("survival-to-entry"), "{error}");
}

#[test]
fn what_does_not_carry_the_term_is_refused_by_name() {
    let data = population(&survivors(10, 3));
    let refusal = |optimizer: OptimizerKind, entry: bool, config: &FitConfig| {
        fit_with_optimizer(optimizer, &plan(entry), &data, &policy(), config)
            .unwrap_err()
            .to_string()
    };
    let origin = config(EntryLaw::OriginPopulation);
    let error = refusal(OptimizerKind::JointSimultaneous, true, &origin);
    assert!(
        error.contains("joint-simultaneous does not carry"),
        "{error}"
    );
    let error = refusal(OptimizerKind::Rtr, true, &FitConfig::default());
    assert!(error.contains("declare whose random"), "{error}");
    let error = refusal(OptimizerKind::Rtr, false, &origin);
    assert!(error.contains("no time_to_event endpoint"), "{error}");
}

#[test]
fn a_survival_selected_fit_is_bitwise_thread_invariant() {
    let data = population(&survivors(40, 11));
    let run = |threads: usize| {
        let policy = RuntimePolicy {
            num_threads: Some(threads),
            ..policy()
        };
        let fit = fit_with_optimizer(
            OptimizerKind::Rtr,
            &plan(true),
            &data,
            &policy,
            &config(EntryLaw::OriginPopulation),
        )
        .unwrap();
        (
            fit.objective.to_bits(),
            estimates(&fit).0.to_bits(),
            estimates(&fit).1.to_bits(),
            serde_json::to_string(&fit.entry_law).unwrap(),
        )
    };
    let one = run(1);
    for threads in [2, 8] {
        assert_eq!(one, run(threads), "{threads} threads");
    }
}
