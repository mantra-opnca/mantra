//! Issue #22, SDE slice 1: a population fit through the Kalman innovation law, its process- and
//! measurement-noise confounding report, and the record-level objectives that refuse the law by
//! name.

use mantra_data::SegmentedPopulation;
use mantra_engine::sde_simulation::{self, SdeGrid};
use mantra_engine::simulate::SimulationConfig;
use mantra_fit::{
    fit_first_order_gaussian, fit_with_optimizer, FitConfig, OptimizerKind, PopulationObjective,
};
use mantra_information::FirstOrderInformationVariant;
use mantra_model::{ExecutableModelPlan, RuntimePolicy};
use serde_json::{json, Value};

const TIMES: [f64; 8] = [0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 24.0];
const SUBJECTS: usize = 40;

fn parameter(id: &str, value: f64, domain: &str, role: &str) -> Value {
    json!({"id": id, "value": value, "unit": {"symbol": "1"}, "domain": domain, "role": role})
}

fn derived(id: &str, expression: Value) -> Value {
    json!({"id": id, "unit": {"symbol": "1"}, "expression": expression})
}

fn times(a: Value, b: Value) -> Value {
    json!({"op": "multiply", "args": [a, b]})
}

fn individual(id: &str) -> Value {
    json!({"op": "individual", "id": id})
}

fn state(id: &str) -> Value {
    json!({"op": "state", "id": id})
}

/// Oral one-compartment, process noise on the central amount, observed as the amount.
fn package(ka: f64, k: f64, sw: f64, se: f64, omega: f64) -> Value {
    json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "oral-process-noise",
            "parameters": [
                parameter("KA", ka, "positive", "structural"),
                parameter("K", k, "positive", "structural"),
                parameter("SW", sw, "positive", "structural"),
                parameter("SE", se, "positive", "residual"),
            ],
            "random_effects": [{"id": "IIV", "effects": ["ETA_K"], "covariance": [[omega]]}],
            "individual_parameters": [
                derived("KA_i", json!({"op": "fixed", "id": "KA"})),
                derived("K_i", times(
                    json!({"op": "fixed", "id": "K"}),
                    json!({"op": "exp", "arg": {"op": "random_effect", "id": "ETA_K"}}))),
                derived("SW_i", json!({"op": "fixed", "id": "SW"})),
            ],
            "components": [{
                "kind": "generic_ode",
                "id": "PK",
                "compartments": ["Depot", "Central"],
                "derivatives": [
                    {"op": "negate", "arg": times(individual("KA_i"), state("Depot"))},
                    {"op": "subtract",
                     "left": times(individual("KA_i"), state("Depot")),
                     "right": times(individual("K_i"), state("Central"))},
                ],
                "dosing": {"mode": "routes", "extravascular": {"kind": "direct", "compartment": "Depot"}},
                "process_noise": {"drivers": ["w"], "diffusion": {"Central": {"w": individual("SW_i")}}},
            }],
            "endpoints": [{
                "id": "DV",
                "component": "PK",
                "prediction": {"compartment": {"id": "Central"}},
                "likelihood": {"kind": "additive_normal", "sigma_add": "SE"},
            }],
        },
        "data_bindings": [],
        "capability_requirements": [],
        "extensions": {},
    })
}

fn compile(package: &Value) -> ExecutableModelPlan {
    mantra_model::load_model_package(&serde_json::to_vec(package).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn events(values: Option<&[f64]>) -> SegmentedPopulation {
    let mut records = Vec::new();
    let mut row = 0;
    for subject in 0..SUBJECTS {
        let id = format!("s{subject}");
        records.push(
            json!({"subject": id, "time": 0.0, "source_row": row, "kind": "dose",
            "administration": "extravascular", "amount": 100.0}),
        );
        row += 1;
        for (index, time) in TIMES.iter().enumerate() {
            let value = values.map_or(0.0, |values| values[subject * TIMES.len() + index]);
            records.push(json!({"subject": id, "time": time, "source_row": row,
                "kind": "observation", "value": value}));
            row += 1;
        }
    }
    let document = json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "records": records,
    });
    let document = mantra_data::load_event_document(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .document;
    mantra_data::compile_event_document(&document).unwrap()
}

/// A population simulated by Euler-Maruyama under the truth, on a fine grid.
fn simulated() -> SegmentedPopulation {
    let truth = compile(&package(1.2, 0.15, 3.0, 2.0, 0.09));
    let template = events(None);
    let config = SimulationConfig {
        seed: 20_261_222,
        replicates: 1,
        with_random_effects: true,
        with_residual_noise: true,
        ..SimulationConfig::default()
    };
    let policy = RuntimePolicy {
        sde_grid: Some(SdeGrid::new(0.5, 6).unwrap()),
        ..RuntimePolicy::default()
    };
    let report =
        sde_simulation::simulate_population(&truth, &template, &config, &policy, "truth").unwrap();
    assert!(report.failures.is_empty(), "{:?}", report.failures);
    let mut records = report.records;
    records.sort_by_key(|record| record.source_row);
    let values: Vec<f64> = records
        .iter()
        .map(|record| record.simulated_observation.unwrap())
        .collect();
    assert_eq!(values.len(), SUBJECTS * TIMES.len());
    events(Some(&values))
}

fn value(plan: &ExecutableModelPlan, id: &str) -> f64 {
    plan.fixed_parameter_values()
        .into_iter()
        .chain(plan.residual_parameter_values())
        .find(|(name, _)| name == id)
        .map(|(_, value)| value)
        .unwrap()
}

/// The Laplace fit through the Kalman law moves every parameter toward the truth from a start
/// away from it, and reports the process/measurement noise confounding by name.
#[test]
fn a_laplace_fit_through_the_kalman_law_reports_the_noise_confounding() {
    let population = simulated();
    let start = compile(&package(0.9, 0.2, 1.5, 3.0, 0.2));
    let config = FitConfig {
        max_iterations: 200,
        ..FitConfig::default()
    };
    let fit = fit_with_optimizer(
        OptimizerKind::Lbfgs,
        &start,
        &population,
        &RuntimePolicy::default(),
        &config,
    )
    .unwrap();
    let fitted = fit.model.compile().unwrap();
    let estimates: Vec<(&str, f64, f64)> = [("KA", 1.2), ("K", 0.15), ("SW", 3.0), ("SE", 2.0)]
        .into_iter()
        .map(|(id, truth)| (id, value(&fitted, id), truth))
        .collect();
    eprintln!("converged {}; estimates {estimates:?}", fit.converged);
    assert!(fit.converged, "{:?}", fit.iterations.last());
    for (id, estimate, truth) in &estimates {
        let tolerance = if *id == "SW" { 0.5 } else { 0.25 };
        assert!(
            ((estimate - truth) / truth).abs() < tolerance,
            "{id}: {estimate} against {truth}"
        );
    }
    assert!(fit.process_noise_confounding_unavailable.is_none());
    let report = fit.process_noise_confounding.as_deref().unwrap();
    eprintln!(
        "confounding: {:?}; condition number {:?}",
        report.correlations, report.condition_number
    );
    assert_eq!(report.process_noise_parameters.len(), 1);
    assert_eq!(report.process_noise_parameters[0].0, "SW");
    assert_eq!(report.measurement_noise_parameters[0].0, "SE");
    assert_eq!(report.subjects, SUBJECTS);
    let correlation = report.correlations[0].correlation.unwrap();
    // Process and measurement noise compete for the same spread: negatively correlated.
    assert!(correlation < 0.0 && correlation > -1.0, "{correlation}");
    assert!(report.condition_number.unwrap() > 1.0);
    assert!(report.information.contains("sensitivity-filter"));
}

fn fit_from_start(
    optimizer: OptimizerKind,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
) -> mantra_fit::FitResult {
    let start = compile(&package(0.9, 0.2, 1.5, 3.0, 0.2));
    let config = FitConfig {
        max_iterations: 200,
        ..FitConfig::default()
    };
    fit_with_optimizer(optimizer, &start, population, policy, &config).unwrap()
}

/// Every estimate of a fit: the fixed effects, the residual parameter and the variance.
fn estimates(fit: &mantra_fit::FitResult) -> Vec<(String, f64)> {
    let plan = fit.model.compile().unwrap();
    let mut values: Vec<(String, f64)> = plan
        .fixed_parameter_values()
        .into_iter()
        .chain(plan.residual_parameter_values())
        .collect();
    values.push(("OMEGA_K".into(), plan.omega[0][0]));
    values
}

/// Issue #22, the owner's ruling "exact Kalman metric": `rtr` builds its metric from the Kalman
/// law's exact information, with no simulation, and reaches the optimum `lbfgs` reaches. Before
/// the ruling `rtr` failed here: its metric was a Monte Carlo score outer product over simulated
/// populations, and the simulator refuses a plan with process noise.
#[test]
fn rtr_reaches_the_lbfgs_optimum_on_the_exact_kalman_metric() {
    let population = simulated();
    let policy = RuntimePolicy::default();
    let lbfgs = fit_from_start(OptimizerKind::Lbfgs, &population, &policy);
    let rtr = fit_from_start(OptimizerKind::Rtr, &population, &policy);
    let (lbfgs_estimates, rtr_estimates) = (estimates(&lbfgs), estimates(&rtr));
    eprintln!(
        "lbfgs: converged {} after {} iterations, objective {:.10}, {lbfgs_estimates:?}",
        lbfgs.converged,
        lbfgs.iterations.len(),
        lbfgs.objective
    );
    eprintln!(
        "rtr: converged {} after {} iterations, objective {:.10}, {rtr_estimates:?}",
        rtr.converged,
        rtr.iterations.len(),
        rtr.objective
    );
    assert!(rtr.converged, "{:?}", rtr.iterations.last());
    assert!(lbfgs.converged);
    assert!(
        (rtr.objective - lbfgs.objective).abs() < 1e-8 * lbfgs.objective.abs(),
        "rtr {} against lbfgs {}",
        rtr.objective,
        lbfgs.objective
    );
    for ((id, a), (_, b)) in rtr_estimates.iter().zip(&lbfgs_estimates) {
        assert!(
            ((a - b) / b).abs() < 1e-4,
            "{id}: rtr {a} against lbfgs {b}"
        );
    }
    // The fit's metric was the law's own: no Monte Carlo assembly is named.
    assert!(
        rtr.fit_metric_provenance
            .iter()
            .all(|line| !line.contains("Monte Carlo")),
        "{:?}",
        rtr.fit_metric_provenance
    );
}

/// `rtr` on the exact Kalman metric is the same fit, bit for bit, on one thread and on four.
#[test]
fn rtr_on_the_kalman_metric_is_bitwise_thread_invariant() {
    // Twelve of the subjects keep the one-thread fit short.
    let population = simulated()
        .filter_subjects(|subject| subject.subject.0[1..].parse::<usize>().unwrap() < 12);
    assert_eq!(population.subjects.len(), 12);
    let start = compile(&package(0.9, 0.2, 1.5, 3.0, 0.2));
    let config = FitConfig {
        max_iterations: 4,
        ..FitConfig::default()
    };
    let run = |threads| {
        let policy = RuntimePolicy {
            num_threads: Some(threads),
            ..RuntimePolicy::default()
        };
        fit_with_optimizer(OptimizerKind::Rtr, &start, &population, &policy, &config).unwrap()
    };
    let (one, four) = (run(1), run(4));
    assert_eq!(one.objective.to_bits(), four.objective.to_bits());
    assert_eq!(one.model, four.model);
    assert_eq!(one.iterations, four.iterations);
}

/// The expected-information uncertainty after an SDE fit reads the Kalman law's linearized
/// marginal information, with no simulation, and reports that metric's spectrum before any
/// ridge: full rank, positive definite, and named.
#[test]
fn uncertainty_after_an_sde_fit_reads_the_exact_metric_and_reports_its_spectrum() {
    let population = simulated();
    let policy = RuntimePolicy::default();
    let fit = fit_from_start(OptimizerKind::Rtr, &population, &policy);
    let package = mantra_model::load_model_package(
        &serde_json::to_vec(&package(0.9, 0.2, 1.5, 3.0, 0.2)).unwrap(),
    )
    .unwrap()
    .package;
    let report = mantra_fit::estimate_parameter_uncertainty(
        &package,
        &fit,
        &population,
        &policy,
        &mantra_fit::ParameterUncertaintyRequest {
            metric_operator:
                mantra_fit::uncertainty::MetricOperator::ExpectedBlockProductInformation,
            ..mantra_fit::ParameterUncertaintyRequest::default()
        },
    )
    .unwrap();
    let report = serde_json::to_value(&report).unwrap();
    let spectrum = &report["metric_spectrum"];
    eprintln!(
        "spectrum: {} {}; condition number {}; qualified {}",
        spectrum["parameters"],
        spectrum["directions"]
            .as_array()
            .unwrap()
            .iter()
            .map(|direction| direction["eigenvalue"].to_string())
            .collect::<Vec<_>>()
            .join(", "),
        spectrum["condition_number"],
        report["qualification"]["qualified"]
    );
    for summary in report["parameter_summaries"].as_array().unwrap() {
        eprintln!(
            "{}: estimate {} sd {}",
            summary["descriptor"]["parameter"],
            summary["natural"]["estimate"],
            summary["natural"]["standard_deviation"]
        );
    }
    // The report's metric is the Kalman law's linearized marginal blocks at the fitted point,
    // `[fixed; residual; omega]`.
    let fitted = fit.model.compile().unwrap();
    let blocks = mantra_information::kalman_information::linearized_marginal_blocks(
        &fitted,
        &population,
        &policy,
        None,
    )
    .unwrap();
    let metric: Vec<Vec<f64>> = serde_json::from_value(report["metric"]["values"].clone()).unwrap();
    let expected = [
        (0, 0, blocks.fixed[0][0]),
        (1, 2, blocks.fixed[1][2]),
        (2, 2, blocks.fixed[2][2]),
        (3, 3, blocks.residual[0][0]),
        (4, 4, blocks.omega[0][0]),
        (2, 3, 0.0),
    ];
    for (i, j, value) in expected {
        assert!(
            (metric[i][j] - value).abs() <= 1e-9 * value.abs().max(1.0),
            "metric[{i}][{j}] {} against {value}",
            metric[i][j]
        );
    }
    assert_eq!(spectrum["factors_unregularized"], true);
    assert_eq!(spectrum["positive"], 5);
    assert_eq!(spectrum["numerical_rank"], 5);
    assert!(spectrum["condition_number"].as_f64().unwrap().is_finite());
    assert_eq!(report["qualification"]["qualified"], true, "{report:#}");
    let provenance = report["provenance"].to_string();
    assert!(provenance.contains("Kalman innovation law"), "{provenance}");
    assert!(provenance.contains("no simulation"), "{provenance}");
}

/// A plan outside the exact class (a diffusion that reads the state) is refused by name, under
/// `rtr` as under `lbfgs`; and a reader that needs a per-record weight refuses the exact law by
/// name rather than weighting its records one by one.
#[test]
fn plans_outside_the_exact_class_and_per_record_readers_are_refused_by_name() {
    let mut state_dependent = package(1.2, 0.15, 3.0, 2.0, 0.09);
    state_dependent["scientific_model"]["components"][0]["process_noise"]["diffusion"]["Central"]
        ["w"] = times(individual("SW_i"), state("Central"));
    let plan = compile(&state_dependent);
    let population = events(Some(&[10.0; SUBJECTS * TIMES.len()]));
    let config = FitConfig {
        max_iterations: 2,
        ..FitConfig::default()
    };
    for optimizer in [OptimizerKind::Rtr, OptimizerKind::Lbfgs] {
        let error = fit_with_optimizer(
            optimizer,
            &plan,
            &population,
            &RuntimePolicy::default(),
            &config,
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("state_dependent_diffusion"), "{error}");
    }
    let exact = compile(&package(1.2, 0.15, 3.0, 2.0, 0.09));
    let error =
        mantra_information::expected_fim_eta_zero(&exact, &population, 1e-4, Default::default())
            .unwrap_err()
            .to_string();
    assert!(
        error.contains("per-record expected-information weight")
            && error.contains("Kalman innovation law"),
        "{error}"
    );
}

/// A fit of a plan without process noise has no confounding report.
#[test]
fn a_fit_without_process_noise_has_no_confounding_report() {
    let mut plain = package(1.2, 0.15, 3.0, 2.0, 0.09);
    plain["scientific_model"]["components"][0]
        .as_object_mut()
        .unwrap()
        .remove("process_noise");
    let plan = compile(&plain);
    let config = FitConfig {
        max_iterations: 2,
        ..FitConfig::default()
    };
    let fit = fit_with_optimizer(
        OptimizerKind::Lbfgs,
        &plan,
        &events(Some(&[10.0; SUBJECTS * TIMES.len()])),
        &RuntimePolicy::default(),
        &config,
    )
    .unwrap();
    assert!(fit.process_noise_confounding.is_none());
    assert!(fit.process_noise_confounding_unavailable.is_none());
}

/// The first-order laws linearize records independent given eta, so they refuse the law by name.
#[test]
fn first_order_objectives_refuse_the_kalman_law_by_name() {
    let plan = compile(&package(1.2, 0.15, 3.0, 2.0, 0.09));
    let population = events(Some(&[10.0; SUBJECTS * TIMES.len()]));
    for objective in [
        PopulationObjective::FirstOrderGaussianContinuous {
            information: FirstOrderInformationVariant::Full,
        },
        PopulationObjective::FirstOrderConditionalGaussianContinuous {
            information: FirstOrderInformationVariant::Full,
        },
    ] {
        let config = FitConfig {
            population_objective: objective,
            ..FitConfig::default()
        };
        let error =
            fit_first_order_gaussian(&plan, &population, &RuntimePolicy::default(), &config)
                .unwrap_err()
                .to_string();
        assert!(error.contains("Kalman innovation law"), "{error}");
    }
}
