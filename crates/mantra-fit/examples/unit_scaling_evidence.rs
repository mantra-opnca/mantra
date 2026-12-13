//! Issue #278, third stage: does a fit depend on the units its parameters are written in?
//!
//! Two exact symmetries of a model, each by a power of two so that the rescaled model is the same
//! model to the bit wherever its numbers enter the likelihood:
//!
//! - **the units of the random effects.** Every eta is written in units `2^k` times larger: Omega's
//!   factor is `2^k L` and each individual parameter reads `eta * 2^-k`. The log-Cholesky chart's
//!   strict-lower coordinates are then `2^k` times larger and its logged diagonal is shifted.
//! - **the units of a fixed effect on an identity chart.** A `real`-domain covariate coefficient
//!   `b` is written as `2^k b` and read as `b * 2^-k`. Its chart coordinate is the number itself.
//!
//! Each rescaled model is fitted from the same (rescaled) start by every population optimizer,
//! and the fit is mapped back to the original units. A fitter whose constants are relative to
//! the quantities they are compared with gives the same fit at every `k`.
//!
//! A third section is about a diagnostic rather than a fit: **when is an occasion-level variance
//! reported as collapsed?** The same occasion model is fitted with its occasion effect written in
//! units of `2^k`, to a cohort that has occasion-to-occasion variability and to one that has none.
//! Each row records what the fit's metric reports (a Pi coordinate the expected information does
//! not inform) beside an in-example control, the threshold `1e-6` on the fitted variance's own
//! number that the diagnostic used to be.
//!
//! Writes `validation/positive_definiteness/reports/unit_scaling.json`, or the path given as the
//! first argument.

use std::fs;
use std::path::{Path, PathBuf};

use mantra_data::{compile_events, EventKind, EventRecord, SegmentedPopulation, SubjectEvents};
use mantra_engine::occasion_execution::simulate_subject_occasion_aware;
use mantra_engine::occasions::build_subject_schedule;
use mantra_fit::occasion_fit::{
    fit_trust_region_occasion, OccasionFitConfig, OccasionInnerTreatment,
};
use mantra_fit::{fit_with_optimizer, FitConfig, OptimizerKind};
use mantra_information::LogdetGradientCandidate;
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy, RuntimePolicy,
};
use mantra_types::SubjectId;
use serde_json::{json, Value};

const EXPONENTS: [i32; 7] = [-30, -20, -10, 0, 10, 20, 30];
const OPTIMIZERS: [(&str, OptimizerKind); 6] = [
    ("rtr", OptimizerKind::Rtr),
    ("rbfgs", OptimizerKind::Rbfgs),
    ("natural-gradient", OptimizerKind::NaturalGradient),
    ("fisher", OptimizerKind::Fisher),
    ("bfgs", OptimizerKind::Bfgs),
    ("lbfgs", OptimizerKind::Lbfgs),
];

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn read(path: &str) -> Vec<u8> {
    fs::read(root().join(path)).unwrap_or_else(|_| panic!("read {path}"))
}

fn people(path: &str) -> SegmentedPopulation {
    mantra_data::compile_event_document(
        &mantra_data::load_event_document(&read(path))
            .unwrap()
            .document,
    )
    .unwrap()
}

/// Every `{"op": leaf, "id": id}` under `value` replaced by that leaf times `factor`.
fn scale_leaf(value: &mut Value, leaf: &str, ids: &[&str], factor: f64) {
    match value {
        Value::Object(map) => {
            let hit = map.get("op").and_then(Value::as_str) == Some(leaf)
                && map
                    .get("id")
                    .and_then(Value::as_str)
                    .is_some_and(|id| ids.contains(&id));
            if hit {
                let original = Value::Object(map.clone());
                *value = json!({"op": "multiply", "args": [original, {"op": "constant", "value": factor}]});
            } else {
                for child in map.values_mut() {
                    scale_leaf(child, leaf, ids, factor);
                }
            }
        }
        Value::Array(items) => {
            for item in items {
                scale_leaf(item, leaf, ids, factor);
            }
        }
        _ => {}
    }
}

/// `validation/basic`'s model with its etas in units `2^k` times larger, Omega given by the
/// factor `2^k L` with `L` off the axes.
fn eta_units(k: i32) -> Value {
    let mut package: Value =
        serde_json::from_slice(&read("validation/basic/fixtures/simple_initial.model.json"))
            .unwrap();
    let scale = 2f64.powi(k);
    let model = &mut package["scientific_model"];
    scale_leaf(
        &mut model["individual_parameters"],
        "random_effect",
        &["ETA_CL", "ETA_V", "ETA_KA"],
        1.0 / scale,
    );
    let lower = [[0.23, 0.0, 0.0], [0.05, 0.17, 0.0], [0.03, 0.02, 0.27]];
    let block = model["random_effects"][0].as_object_mut().unwrap();
    block.remove("covariance");
    block.insert(
        "covariance_cholesky".into(),
        json!(lower
            .iter()
            .map(|row| row.iter().map(|v| v * scale).collect::<Vec<f64>>())
            .collect::<Vec<_>>()),
    );
    package
}

/// The covariate-effect model with its `real`-domain coefficient `b` in units `2^k` times larger.
fn real_units(k: i32) -> Value {
    let mut package: Value = serde_json::from_slice(&read(
        "validation/omega_sigma_leaves/fixtures/omega_covariate_effect_naive.model.json",
    ))
    .unwrap();
    let scale = 2f64.powi(k);
    let model = &mut package["scientific_model"];
    scale_leaf(
        &mut model["individual_parameters"],
        "fixed",
        &["b"],
        1.0 / scale,
    );
    for parameter in model["parameters"].as_array_mut().unwrap() {
        if parameter["id"] == "b" {
            parameter["value"] = json!(parameter["value"].as_f64().unwrap() * scale);
        }
    }
    package
}

/// One fit, in the original units: every fixed parameter (the rescaled one divided back) and
/// Omega (divided back by `omega_scale^2`).
fn fit_row(
    package: &Value,
    people: &SegmentedPopulation,
    optimizer: OptimizerKind,
    rescaled_parameter: Option<&str>,
    parameter_scale: f64,
    omega_scale: f64,
) -> Value {
    let plan = load_model_package(&serde_json::to_vec(package).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap();
    match fit_with_optimizer(
        optimizer,
        &plan,
        people,
        &RuntimePolicy::default(),
        &FitConfig::default(),
    ) {
        Ok(result) => {
            let parameters: Vec<Value> = result
                .model
                .parameters
                .iter()
                .map(|parameter| {
                    let scale = if Some(parameter.id.0.as_str()) == rescaled_parameter {
                        parameter_scale
                    } else {
                        1.0
                    };
                    json!({"id": parameter.id.0, "value": parameter.value / scale})
                })
                .collect();
            let fitted = result.model.compile().unwrap();
            let omega: Vec<Vec<f64>> = fitted
                .omega
                .iter()
                .map(|row| {
                    row.iter()
                        .map(|v| v / (omega_scale * omega_scale))
                        .collect()
                })
                .collect();
            json!({
                "failure": Value::Null,
                "converged": result.converged,
                "iterations": result.iterations.len(),
                "rejected_trials": result.iterations.iter().filter(|i| i.rejection_detail.is_some()).count(),
                "objective": result.objective,
                "final_gradient_norm": result.iterations.last().map(|i| i.gradient_norm),
                "metric": result.metric,
                "boundary_diagnostics": result.boundary_diagnostics,
                "parameters": parameters,
                "omega": omega,
            })
        }
        Err(error) => json!({"failure": error.to_string()}),
    }
}

/// One-compartment IV bolus, `CL_i = CL exp(ETA_CL + KAPPA_CL / unit)`, additive error, an
/// independent occasion at every dose, with `Pi = pi unit^2`: the occasion effect in units of
/// `unit`.
fn occasion_plan(
    (cl, v, omega, pi, sigma): (f64, f64, f64, f64, f64),
    unit: f64,
) -> ExecutableModelPlan {
    let package = json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "unit-scaling-occasion",
            "parameters": [
                {"id": "CL", "value": cl, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                {"id": "V", "value": v, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                {"id": "SIGMA_ADD", "value": sigma, "unit": {"symbol": "mg/L"}, "domain": "nonnegative", "role": "residual"}
            ],
            "random_effects": [
                {"id": "IIV", "effects": ["ETA_CL"], "covariance": [[omega]]},
                {"id": "IOV", "effects": ["KAPPA_CL"], "covariance": [[pi * unit * unit]],
                 "level": {"occasion": {"trigger": {"kind": "dose"}, "sharing": {"mode": "independent"},
                           "before_first_boundary": "own_occasion"}}}
            ],
            "individual_parameters": [
                {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "multiply", "args": [
                    {"op": "fixed", "id": "CL"},
                    {"op": "exp", "arg": {"op": "add", "args": [
                        {"op": "random_effect", "id": "ETA_CL"},
                        {"op": "multiply", "args": [
                            {"op": "random_effect", "id": "KAPPA_CL"},
                            {"op": "constant", "value": 1.0 / unit}
                        ]}
                    ]}}
                ]}},
                {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "fixed", "id": "V"}}
            ],
            "components": [
                {"kind": "one_compartment_linear", "id": "PK", "administration": "iv_bolus",
                 "clearance": "CL_i", "volume": "V_i"}
            ],
            "endpoints": [
                {"id": "DV", "component": "PK", "prediction": "central_concentration",
                 "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA_ADD"}}
            ]
        },
        "data_bindings": [],
        "capability_requirements": [],
        "extensions": {}
    });
    load_model_package(&serde_json::to_vec(&package).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

const OCCASION_TRUTH: (f64, f64, f64, f64, f64) = (4.0, 20.0, 0.09, 0.04, 0.2);
const OCCASION_START: (f64, f64, f64, f64, f64) = (3.0, 24.0, 0.04, 0.01, 0.4);
const OCCASION_SUBJECTS: usize = 8;
const OCCASION_EXPONENTS: [i32; 5] = [-20, -12, -6, 0, 6];
/// The diagnostic this stage removed: a fitted `Pi` whose number is below this was "collapsed".
const ABSOLUTE_COLLAPSE_THRESHOLD: f64 = 1e-6;

/// Two IV occasions a subject (doses at 0 and 24 h, three samples each), simulated at the truth
/// from fixed latent draws and a fixed noise pattern, the occasion draws times `occasion_scale`:
/// at zero the cohort has no occasion-to-occasion variability.
fn occasion_cohort(occasion_scale: f64) -> SegmentedPopulation {
    let truth = occasion_plan(OCCASION_TRUTH, 1.0);
    let etas = [
        -0.30, -0.15, -0.05, 0.05, 0.10, 0.20, 0.30, -0.20, 0.15, -0.10,
    ];
    let kappas = [
        (0.10, -0.20),
        (-0.15, 0.25),
        (0.05, 0.05),
        (-0.25, 0.10),
        (0.20, -0.05),
        (-0.10, -0.15),
        (0.30, 0.15),
        (0.00, -0.30),
        (-0.05, 0.20),
        (0.15, 0.00),
    ];
    let noise = [-0.6, 0.3, 0.5, -0.3, 0.2, 0.1, -0.4];
    let rule = &truth
        .occasion_block
        .as_ref()
        .unwrap()
        .observed_rule("this example")
        .unwrap();
    let mut records = Vec::new();
    let mut noise_index = 0;
    for i in 0..OCCASION_SUBJECTS {
        let subject = SubjectId(format!("subject-{i:02}"));
        let design: [(f64, Option<f64>); 8] = [
            (0.0, Some(100.0)),
            (1.0, None),
            (3.0, None),
            (8.0, None),
            (24.0, Some(100.0)),
            (25.0, None),
            (27.0, None),
            (32.0, None),
        ];
        let template: Vec<EventRecord> = design
            .iter()
            .enumerate()
            .map(|(row, &(time, amount))| EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: subject.clone(),
                time,
                order: None,
                source_row: records.len() + row,
                event: match amount {
                    Some(amount) => EventKind::Dose {
                        administration: mantra_data::DoseAdministration::Iv,
                        amount: Some(amount),
                        rate: None,
                        duration: None,
                        lag: None,
                        bioavailability: None,
                        tags: Default::default(),
                    },
                    None => EventKind::Observation { value: 0.0 },
                },
            })
            .collect();
        let subject_events = SubjectEvents {
            subject: subject.clone(),
            events: template.clone(),
        };
        let schedule = build_subject_schedule(rule, &subject_events).unwrap();
        let latent = vec![
            etas[i % etas.len()],
            occasion_scale * kappas[i % kappas.len()].0,
            occasion_scale * kappas[i % kappas.len()].1,
        ];
        let predictions = simulate_subject_occasion_aware(
            &truth,
            &subject_events,
            &schedule,
            &latent,
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        let mut predicted = predictions.iter();
        for record in template {
            let event = match record.event {
                EventKind::Observation { .. } => {
                    let prediction = predicted.next().unwrap().prediction;
                    let value = prediction + OCCASION_TRUTH.4 * noise[noise_index % noise.len()];
                    noise_index += 1;
                    EventKind::Observation { value }
                }
                other => other,
            };
            records.push(EventRecord {
                endpoint: None,
                event,
                ..record
            });
        }
    }
    compile_events(&records).unwrap()
}

/// The occasion fitter on both cohorts with the occasion effect in units `2^k`.
fn occasion_rows() -> Vec<Value> {
    let config = OccasionFitConfig {
        fit: FitConfig {
            max_iterations: 200,
            gradient_tolerance: 1e-4,
            ..FitConfig::default()
        },
        inner: OccasionInnerTreatment::WarmStart,
        logdet_gradient: LogdetGradientCandidate::LinearizedModeCentralFiniteDifference {
            step: 1e-4,
        },
        metric_density: Default::default(),
    };
    let policy = RuntimePolicy {
        eta_tolerance: 1e-7,
        eta_max_iterations: 200,
        ..RuntimePolicy::default()
    };
    let mut rows = Vec::new();
    for (cohort, occasion_scale) in [
        ("occasion-to-occasion variability in the data", 1.0),
        ("none in the data", 0.0),
    ] {
        let population = occasion_cohort(occasion_scale);
        for k in OCCASION_EXPONENTS {
            let unit = 2f64.powi(k);
            let mut row = match fit_trust_region_occasion(
                &occasion_plan(OCCASION_START, unit),
                &population,
                &policy,
                &config,
            ) {
                Ok(result) => {
                    let written = result
                        .model
                        .random_effects
                        .iter()
                        .find(|block| block.id.0 == "IOV")
                        .unwrap()
                        .covariance[0][0];
                    let reported = result.boundary_diagnostics.iter().any(|line| {
                        line.starts_with(
                            "the Pi expected-information metric block had a coordinate",
                        )
                    });
                    json!({
                        "failure": Value::Null,
                        "converged": result.converged,
                        "iterations": result.iterations.len(),
                        "objective": result.objective,
                        "pi_as_written": written,
                        "pi_in_original_units": written / (unit * unit),
                        "metric_reports_an_uninformed_pi_coordinate": reported,
                        "absolute_threshold_control_says_collapsed":
                            written < ABSOLUTE_COLLAPSE_THRESHOLD,
                        "boundary_diagnostics": result.boundary_diagnostics,
                    })
                }
                Err(error) => json!({"failure": error.to_string()}),
            };
            row["cohort"] = json!(cohort);
            row["exponent_of_two"] = json!(k);
            rows.push(row);
            eprintln!("occasion, {cohort}, 2^{k} done");
        }
    }
    rows
}

/// The objective of the eta-units model at its start, by exponent: where the evaluation itself
/// depends on the units of the random effects, before any fitter is involved.
fn eta_unit_evaluations(people: &SegmentedPopulation) -> Vec<Value> {
    (-30..=24)
        .step_by(2)
        .map(|k| {
            let plan = load_model_package(&serde_json::to_vec(&eta_units(k)).unwrap())
                .unwrap()
                .package
                .compile()
                .unwrap();
            match mantra_engine::evaluate_population(&plan, people, &RuntimePolicy::default()) {
                Ok(evaluation) => json!({
                    "exponent_of_two": k,
                    "failure": Value::Null,
                    "objective": evaluation.objective,
                    "modes_stopped_at_the_objective_s_resolution": evaluation.noise_floor_subjects(),
                    "modes_not_converged": evaluation.subjects.iter().filter(|s| !s.converged).count(),
                }),
                Err(error) => json!({"exponent_of_two": k, "failure": error.to_string()}),
            }
        })
        .collect()
}

fn main() {
    let out = std::env::args().nth(1).map_or_else(
        || root().join("validation/positive_definiteness/reports/unit_scaling.json"),
        PathBuf::from,
    );
    let basic = people("validation/basic/fixtures/simple_population.events.json");
    let covariate =
        people("validation/omega_sigma_leaves/fixtures/omega_covariate_effect.events.json");
    let mut eta_rows = Vec::new();
    let mut real_rows = Vec::new();
    for (name, optimizer) in OPTIMIZERS {
        for k in EXPONENTS {
            let scale = 2f64.powi(k);
            let mut row = fit_row(&eta_units(k), &basic, optimizer, None, 1.0, scale);
            row["optimizer"] = json!(name);
            row["exponent_of_two"] = json!(k);
            eta_rows.push(row);
            let mut row = fit_row(&real_units(k), &covariate, optimizer, Some("b"), scale, 1.0);
            row["optimizer"] = json!(name);
            row["exponent_of_two"] = json!(k);
            real_rows.push(row);
            eprintln!("{name} 2^{k} done");
        }
    }
    let report = json!({
        "issue": 278,
        "exponents_of_two": EXPONENTS,
        "eta_units": {
            "model": "validation/basic/fixtures/simple_initial.model.json, Omega's factor 2^k L with L = [[0.23], [0.05, 0.17], [0.03, 0.02, 0.27]], each eta read as eta * 2^-k",
            "subjects": basic.subjects.len(),
            "rows": eta_rows,
            "evaluation_at_the_start": eta_unit_evaluations(&basic),
        },
        "real_units": {
            "model": "validation/omega_sigma_leaves/fixtures/omega_covariate_effect_naive.model.json, the real-domain coefficient b written as 2^k b and read as b * 2^-k",
            "subjects": covariate.subjects.len(),
            "rows": real_rows,
        },
        "collapse_report": {
            "model": "one-compartment IV bolus, CL_i = CL exp(ETA_CL + KAPPA_CL * 2^-k), Pi = pi 2^2k, an independent occasion at every dose, fitted by fit_trust_region_occasion",
            "subjects": OCCASION_SUBJECTS,
            "exponents_of_two": OCCASION_EXPONENTS,
            "absolute_threshold_control": ABSOLUTE_COLLAPSE_THRESHOLD,
            "rows": occasion_rows(),
        },
    });
    fs::create_dir_all(out.parent().unwrap()).unwrap();
    fs::write(&out, serde_json::to_string_pretty(&report).unwrap() + "\n").unwrap();
    println!("wrote {}", out.display());
}
