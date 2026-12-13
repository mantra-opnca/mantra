//! Issue #52 Stage 4: the inner treatments of `fit_trust_region_occasion` — how each
//! subject's `[eta; kappa]` mode search is handled inside one otherwise-identical outer loop — on
//! deterministic synthetic every-dose-IOV cohorts (2 and 6 occasions per subject), with the
//! log-determinant gradient candidate switched between the central finite difference and
//! `Excluded`. Counters of objective evaluations, closure evaluations, and inner Newton
//! iterations, wall time, and fitted values per arm. (Issue #21's own eta-only measurements live
//! in `joint_simultaneous_step_spike.rs`.)
//!
//! On-demand only (`just iov-fitting-spike`), not part of `just validation`. The fixture builder
//! is duplicated from `occasion_fit.rs`'s tests (Cargo examples cannot share symbols; this repo
//! duplicates rather than factoring into a shared module).

#![allow(clippy::needless_range_loop, clippy::type_complexity)]

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use mantra_data::{compile_events, EventKind, EventRecord, SegmentedPopulation, SubjectEvents};
use mantra_engine::occasion_execution::simulate_subject_occasion_aware;
use mantra_engine::occasions::build_subject_schedule;
use mantra_fit::occasion_fit::{
    fit_trust_region_occasion, OccasionFitConfig, OccasionFitResult, OccasionInnerTreatment,
};
use mantra_fit::FitConfig;
use mantra_information::LogdetGradientCandidate;
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy, RuntimePolicy,
};
use mantra_types::SubjectId;
use serde_json::json;

// ---------------------------------------------------------------------------------------------
// IOV fixture (duplicated from `occasion_fit.rs`'s tests, with a configurable occasion count)
// ---------------------------------------------------------------------------------------------

fn iov_plan(
    cl: f64,
    v: f64,
    omega_variance: f64,
    pi_variance: f64,
    sigma_add: f64,
) -> ExecutableModelPlan {
    let package = json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "joint-fisher-step-spike-iov",
            "parameters": [
                {"id": "CL", "value": cl, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                {"id": "V", "value": v, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                {"id": "SIGMA_ADD", "value": sigma_add, "unit": {"symbol": "mg/L"}, "domain": "nonnegative", "role": "residual"}
            ],
            "random_effects": [
                {"id": "IIV", "effects": ["ETA_CL"], "covariance": [[omega_variance]]},
                {"id": "IOV", "effects": ["KAPPA_CL"], "covariance": [[pi_variance]],
                 "level": {"occasion": {"trigger": {"kind": "dose"}, "sharing": {"mode": "independent"},
                           "before_first_boundary": "own_occasion"}}}
            ],
            "individual_parameters": [
                {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "multiply", "args": [
                    {"op": "fixed", "id": "CL"},
                    {"op": "exp", "arg": {"op": "add", "args": [
                        {"op": "random_effect", "id": "ETA_CL"},
                        {"op": "random_effect", "id": "KAPPA_CL"}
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

const IOV_TRUTH: (f64, f64, f64, f64, f64) = (4.0, 20.0, 0.09, 0.04, 0.2);
const IOV_START: (f64, f64, f64, f64, f64) = (3.0, 24.0, 0.04, 0.01, 0.4);

/// `n` subjects with `occasions` IV doses 24 h apart and three samples per occasion, observations
/// simulated at the truth from deterministic latent draws and a fixed noise pattern.
fn iov_cohort(truth: &ExecutableModelPlan, n: usize, occasions: usize) -> SegmentedPopulation {
    let etas = [
        -0.30, -0.15, -0.05, 0.05, 0.10, 0.20, 0.30, -0.20, 0.15, -0.10, 0.25, -0.25,
    ];
    let kappas = [
        0.10, -0.20, -0.15, 0.25, 0.05, -0.25, 0.20, -0.05, -0.10, 0.30, 0.15, 0.00, -0.30,
    ];
    let noise = [-0.6, 0.3, 0.5, -0.3, 0.2, 0.1, -0.4];
    let sigma = IOV_TRUTH.4;
    let rule = &truth
        .occasion_block
        .as_ref()
        .unwrap()
        .observed_rule("this example")
        .unwrap();
    let mut records = Vec::new();
    let mut noise_index = 0;
    let mut kappa_index = 0;
    for i in 0..n {
        let subject = SubjectId(format!("subject-{i:02}"));
        let mut design: Vec<(f64, Option<f64>)> = Vec::new();
        for occasion in 0..occasions {
            let start = 24.0 * occasion as f64;
            design.push((start, Some(100.0)));
            design.push((start + 1.0, None));
            design.push((start + 3.0, None));
            design.push((start + 8.0, None));
        }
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
        assert_eq!(schedule.group_count(), occasions);
        let mut latent = vec![etas[i % etas.len()]];
        for _ in 0..occasions {
            latent.push(kappas[kappa_index % kappas.len()]);
            kappa_index += 1;
        }
        let predictions = simulate_subject_occasion_aware(
            truth,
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
                    let value = prediction + sigma * noise[noise_index % noise.len()];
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

// ---------------------------------------------------------------------------------------------
// Diagnostics
// ---------------------------------------------------------------------------------------------

fn trace_json(iterations: &[mantra_fit::FitIteration]) -> Vec<serde_json::Value> {
    iterations
        .iter()
        .map(|i| {
            json!({
                "iteration": i.iteration,
                "objective": i.objective,
                "gradient_norm": i.gradient_norm,
                "step": i.step,
                "trust_region_radius": i.trust_region_radius,
                "rejected": i.rejection_reason.is_some(),
            })
        })
        .collect()
}

fn parameters_json(model: &mantra_model::ScientificModel) -> BTreeMap<String, f64> {
    model
        .parameters
        .iter()
        .map(|p| (p.id.0.clone(), p.value))
        .collect()
}

fn occasion_result_json(
    label: &str,
    result: &OccasionFitResult,
    wall_ms: f64,
) -> serde_json::Value {
    let fitted = load_model_package(
        &serde_json::to_vec(&json!({
            "schema_version": "mantra.model-package/v1alpha5",
            "scientific_model": result.model,
            "data_bindings": [],
            "capability_requirements": [],
            "extensions": {}
        }))
        .unwrap(),
    )
    .unwrap()
    .package
    .compile()
    .unwrap();
    json!({
        "arm": label,
        "optimizer": result.optimizer,
        "metric": result.metric,
        "converged": result.converged,
        "outer_iterations": result.iterations.len(),
        "accepted_steps": result.iterations.iter().filter(|i| i.step > 0.0).count(),
        "wall_ms": wall_ms,
        "objective": result.objective,
        "parameters": parameters_json(&result.model),
        "omega_variance": fitted.omega[0][0],
        "pi_variance": fitted.occasion_block.as_ref().unwrap().pi[0][0],
        "counters": result.counters,
        "non_converged_subjects": result.non_converged_subjects,
        "boundary_diagnostics": result.boundary_diagnostics,
        "trace": trace_json(&result.iterations),
    })
}

// ---------------------------------------------------------------------------------------------

fn parse_args() -> (PathBuf, usize, usize) {
    let mut output = None;
    let mut iov_subjects = 24usize;
    let mut max_iterations = 60usize;
    let args: Vec<String> = std::env::args().collect();
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--output" => {
                output = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--iov-subjects" => {
                iov_subjects = args[i + 1]
                    .parse()
                    .expect("--iov-subjects takes an integer");
                i += 2;
            }
            "--max-iterations" => {
                max_iterations = args[i + 1]
                    .parse()
                    .expect("--max-iterations takes an integer");
                i += 2;
            }
            _ => i += 1,
        }
    }
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let output = output.unwrap_or_else(|| {
        root.join("validation/iov_fitting/reports/iov_fitting_inner_treatments.json")
    });
    (output, iov_subjects, max_iterations)
}

fn main() {
    let (output, iov_subjects, max_iterations) = parse_args();

    // ---- 3. IOV arms ----
    let truth = iov_plan(
        IOV_TRUTH.0,
        IOV_TRUTH.1,
        IOV_TRUTH.2,
        IOV_TRUTH.3,
        IOV_TRUTH.4,
    );
    let start_plan = iov_plan(
        IOV_START.0,
        IOV_START.1,
        IOV_START.2,
        IOV_START.3,
        IOV_START.4,
    );
    let iov_policy = RuntimePolicy {
        eta_tolerance: 1e-7,
        eta_max_iterations: 200,
        ..RuntimePolicy::default()
    };
    let inner_treatments = [
        ("cold_start", OccasionInnerTreatment::ColdStart),
        ("warm_start", OccasionInnerTreatment::WarmStart),
        (
            "warm_start_with_predictor",
            OccasionInnerTreatment::WarmStartWithPredictor,
        ),
        (
            "inexact_inner_1",
            OccasionInnerTreatment::InexactInner {
                max_inner_iterations: 1,
            },
        ),
        (
            "inexact_inner_3",
            OccasionInnerTreatment::InexactInner {
                max_inner_iterations: 3,
            },
        ),
    ];
    let mut iov_cases = Vec::new();
    for (subjects, occasions) in [(8usize, 2usize), (iov_subjects, 2), (8, 6)] {
        let cohort = iov_cohort(&truth, subjects, occasions);
        println!(
            "IOV cohort: {subjects} subjects x {occasions} occasions (latent width {})",
            1 + occasions
        );
        let mut arms = Vec::new();
        for (label, inner) in inner_treatments {
            for (candidate_label, candidate) in [
                (
                    "fd_logdet",
                    LogdetGradientCandidate::LinearizedModeCentralFiniteDifference { step: 1e-4 },
                ),
                ("logdet_excluded", LogdetGradientCandidate::Excluded),
            ] {
                if candidate_label == "logdet_excluded" && label != "warm_start" {
                    continue;
                }
                let arm = format!("{label}/{candidate_label}");
                let fit_config = OccasionFitConfig {
                    fit: FitConfig {
                        max_iterations,
                        gradient_tolerance: 1e-4,
                        ..FitConfig::default()
                    },
                    inner,
                    logdet_gradient: candidate,
                    metric_density: Default::default(),
                };
                let start = Instant::now();
                match fit_trust_region_occasion(&start_plan, &cohort, &iov_policy, &fit_config) {
                    Ok(result) => {
                        let wall_ms = start.elapsed().as_secs_f64() * 1000.0;
                        println!(
                            "  {arm:<40} converged={} outer={:>3} objective={:.6} inner_newton={:>6} closures={:>3} wall={:.0} ms",
                            result.converged,
                            result.iterations.len(),
                            result.objective,
                            result.counters.inner_newton_iterations,
                            result.counters.closure_evaluations,
                            wall_ms
                        );
                        arms.push(occasion_result_json(&arm, &result, wall_ms));
                    }
                    Err(error) => {
                        println!("  {arm:<40} FAILED: {error}");
                        arms.push(
                            json!({"arm": arm, "converged": false, "error": error.to_string()}),
                        );
                    }
                }
            }
        }
        iov_cases.push(json!({
            "subjects": subjects,
            "occasions_per_subject": occasions,
            "latent_width": 1 + occasions,
            "theta_dim": 5,
            "truth": {"CL": IOV_TRUTH.0, "V": IOV_TRUTH.1, "omega_variance": IOV_TRUTH.2, "pi_variance": IOV_TRUTH.3, "SIGMA_ADD": IOV_TRUTH.4},
            "start": {"CL": IOV_START.0, "V": IOV_START.1, "omega_variance": IOV_START.2, "pi_variance": IOV_START.3, "SIGMA_ADD": IOV_START.4},
            "arms": arms,
        }));
    }

    let payload = json!({
        "study": "iov_fitting_inner_treatments",
        "issue": 52,
        "stage": 4,
        "max_iterations": max_iterations,
        "iov": iov_cases,
    });
    if let Some(parent) = output.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    fs::write(&output, serde_json::to_vec_pretty(&payload).unwrap()).unwrap();
    println!("wrote {}", output.display());
}
