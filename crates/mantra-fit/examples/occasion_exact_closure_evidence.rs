//! Issue #293, milestone M1: the exact occasion Laplace closure against the finite-difference
//! log-determinant gradient and the secant curvature it replaces. Writes
//! `validation/occasion_exact_closure/reports/occasion_exact_closure.json`:
//!
//! 1. Accuracy at a point: each subject's Laplace gradient by the exact closure and by the
//!    default linearized-mode finite difference, against a Richardson-extrapolated central
//!    difference of the subject's Laplace value (the mode re-solved to `1e-12`).
//! 2. The same as Pi's, then Omega's, last Cholesky pivot goes from `1e-1` to `1e-6`.
//! 3. The Hessian at small pivots, each closure against a central difference of its own gradient.
//! 4. Cost by occasion count: one subject's closure, exact (fourth order, gradient and Hessian),
//!    exact gradient only (third order) and the default, with the exact pass's carrier size.
//! 5. Fits from a misspecified start, secant curvature against exact, at 2 and 4 occasions.
//!
//! Part of `just validation` (`just occasion-exact-closure`); about 20 s in a release build.
//! The fixture builder is duplicated from `iov_fitting_inner_treatments.rs` (Cargo examples
//! cannot share symbols).

#![allow(clippy::needless_range_loop)]

use std::fs;
use std::path::Path;
use std::time::Instant;

use mantra_data::{compile_events, EventKind, EventRecord, SegmentedPopulation, SubjectEvents};
use mantra_engine::occasion_execution::{
    evaluate_subject_occasion_aware_laplace_detailed_and_period, simulate_subject_occasion_aware,
};
use mantra_engine::occasions::{build_subject_schedule, SubjectOccasionSchedule};
use mantra_fit::occasion_fit::{
    fit_trust_region_occasion, OccasionFitConfig, OccasionFitResult, OccasionInnerTreatment,
};
use mantra_fit::FitConfig;
use mantra_information::{
    occasion_model_at_theta, occasion_theta_coordinates, subject_occasion_exact_laplace_closure,
    subject_occasion_laplace_closure, theta_parameter_names, LogdetGradientCandidate,
    OccasionClosureSettings, OmegaPrecomputedDerivatives,
};
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy, GradingPolicy, RuntimePolicy,
};
use mantra_types::SubjectId;
use serde_json::{json, Value};

const TRUTH: (f64, f64, f64, f64, f64) = (4.0, 20.0, 0.09, 0.04, 0.2);
const START: (f64, f64, f64, f64, f64) = (3.0, 24.0, 0.04, 0.01, 0.4);

/// One-compartment IV, `CL_i = CL exp(ETA_CL + KAPPA_CL)`, and with `two_kappa`
/// `V_i = V exp(KAPPA_V)` with a 2x2 Pi; every dose starts an occasion.
fn iov_plan(
    (cl, v, omega, pi, sigma): (f64, f64, f64, f64, f64),
    two_kappa: bool,
) -> ExecutableModelPlan {
    let (effects, covariance, volume) = if two_kappa {
        (
            json!(["KAPPA_CL", "KAPPA_V"]),
            json!([[pi, 0.3 * pi], [0.3 * pi, pi]]),
            json!({"op": "multiply", "args": [
                {"op": "fixed", "id": "V"},
                {"op": "exp", "arg": {"op": "random_effect", "id": "KAPPA_V"}}
            ]}),
        )
    } else {
        (
            json!(["KAPPA_CL"]),
            json!([[pi]]),
            json!({"op": "fixed", "id": "V"}),
        )
    };
    let package = json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "occasion-exact-closure-evidence",
            "parameters": [
                {"id": "CL", "value": cl, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                {"id": "V", "value": v, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                {"id": "SIGMA_ADD", "value": sigma, "unit": {"symbol": "mg/L"}, "domain": "nonnegative", "role": "residual"}
            ],
            "random_effects": [
                {"id": "IIV", "effects": ["ETA_CL"], "covariance": [[omega]]},
                {"id": "IOV", "effects": effects, "covariance": covariance,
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
                {"id": "V_i", "unit": {"symbol": "L"}, "expression": volume}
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

/// `n` subjects with `occasions` IV doses 24 h apart and three samples per occasion, simulated at
/// the truth from deterministic latent draws and a fixed noise pattern.
fn cohort(n: usize, occasions: usize) -> SegmentedPopulation {
    let truth = iov_plan(TRUTH, false);
    let etas = [
        -0.30, -0.15, -0.05, 0.05, 0.10, 0.20, 0.30, -0.20, 0.15, -0.10, 0.25, -0.25,
    ];
    let kappas = [
        0.10, -0.20, -0.15, 0.25, 0.05, -0.25, 0.20, -0.05, -0.10, 0.30, 0.15, 0.00, -0.30,
    ];
    let noise = [-0.6, 0.3, 0.5, -0.3, 0.2, 0.1, -0.4];
    let rule = &truth
        .occasion_block
        .as_ref()
        .unwrap()
        .observed_rule("this example")
        .unwrap();
    let (mut records, mut noise_index, mut kappa_index) = (Vec::new(), 0, 0);
    for i in 0..n {
        let subject = SubjectId(format!("subject-{i:02}"));
        let mut design: Vec<(f64, Option<f64>)> = Vec::new();
        for occasion in 0..occasions {
            let start = 24.0 * occasion as f64;
            design.extend([
                (start, Some(100.0)),
                (start + 1.0, None),
                (start + 3.0, None),
                (start + 8.0, None),
            ]);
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
        let events = SubjectEvents {
            subject: subject.clone(),
            events: template.clone(),
        };
        let schedule = build_subject_schedule(rule, &events).unwrap();
        let mut latent = vec![etas[i % etas.len()]];
        for _ in 0..occasions {
            latent.push(kappas[kappa_index % kappas.len()]);
            kappa_index += 1;
        }
        let predictions = simulate_subject_occasion_aware(
            &truth,
            &events,
            &schedule,
            &latent,
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        let mut predicted = predictions.iter();
        for record in template {
            let event = match record.event {
                EventKind::Observation { .. } => {
                    let value = predicted.next().unwrap().prediction
                        + TRUTH.4 * noise[noise_index % noise.len()];
                    noise_index += 1;
                    EventKind::Observation { value }
                }
                other => other,
            };
            records.push(EventRecord { event, ..record });
        }
    }
    compile_events(&records).unwrap()
}

fn policy(tolerance: f64) -> RuntimePolicy {
    RuntimePolicy {
        eta_tolerance: tolerance,
        eta_max_iterations: 400,
        ..RuntimePolicy::default()
    }
}

fn laplace_nll(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    schedule: &SubjectOccasionSchedule,
) -> f64 {
    evaluate_subject_occasion_aware_laplace_detailed_and_period(
        model,
        subject,
        schedule,
        None,
        1e-12,
        400,
        GenericOdeSolverPolicy::default(),
        None,
    )
    .unwrap()
    .result
    .laplace_nll
}

/// Richardson-extrapolated central difference of the subject's Laplace value along each theta
/// coordinate: `(4 D(h/2) - D(h)) / 3`, `h = 1e-3`.
fn reference_gradient(
    model: &ExecutableModelPlan,
    theta: &[f64],
    subject: &SubjectEvents,
    schedule: &SubjectOccasionSchedule,
) -> Vec<f64> {
    let central = |c: usize, h: f64| {
        let shifted = |sign: f64| {
            let mut point = theta.to_vec();
            point[c] += sign * h;
            laplace_nll(
                &occasion_model_at_theta(model, &point).unwrap(),
                subject,
                schedule,
            )
        };
        (shifted(1.0) - shifted(-1.0)) / (2.0 * h)
    };
    (0..theta.len())
        .map(|c| (4.0 * central(c, 5e-4) - central(c, 1e-3)) / 3.0)
        .collect()
}

fn relative_error(value: &[f64], reference: &[f64]) -> f64 {
    value
        .iter()
        .zip(reference)
        .map(|(v, r)| (v - r).abs() / r.abs().max(1.0))
        .fold(0.0, f64::max)
}

/// Each subject's largest relative gradient error, exact and by the default finite difference.
fn gradient_errors(model: &ExecutableModelPlan, population: &SegmentedPopulation) -> Value {
    let policy = policy(1e-12);
    let theta = occasion_theta_coordinates(model).unwrap();
    let rule = &model
        .occasion_block
        .as_ref()
        .unwrap()
        .observed_rule("this example")
        .unwrap();
    let omega = OmegaPrecomputedDerivatives::for_omega(model).unwrap();
    let pi = OmegaPrecomputedDerivatives::for_pi(model).unwrap();
    let (mut exact_worst, mut default_worst) = (0.0f64, 0.0f64);
    for subject in &population.subjects {
        let schedule = build_subject_schedule(rule, subject).unwrap();
        let reference = reference_gradient(model, &theta, subject, &schedule);
        let exact =
            subject_occasion_exact_laplace_closure(model, subject, &schedule, &policy, false, None)
                .unwrap()
                .laplace_gradient();
        let default = subject_occasion_laplace_closure(
            model,
            subject,
            &schedule,
            None,
            &policy,
            &OccasionClosureSettings::default(),
            &omega,
            &pi,
            None,
            None,
        )
        .unwrap()
        .laplace_gradient();
        exact_worst = exact_worst.max(relative_error(&exact, &reference));
        default_worst = default_worst.max(relative_error(&default, &reference));
    }
    json!({"exact": exact_worst, "linearized_mode_finite_difference": default_worst})
}

fn accuracy() -> Value {
    let mut rows = Vec::new();
    for (case, two_kappa, occasions) in [
        ("one kappa, 2 occasions", false, 2),
        ("one kappa, 4 occasions", false, 4),
        ("two kappas (2x2 Pi), 3 occasions", true, 3),
    ] {
        let model = iov_plan(TRUTH, two_kappa);
        let population = cohort(4, occasions);
        let errors = gradient_errors(&model, &population);
        rows.push(json!({"case": case, "subjects": 4, "occasions": occasions, "errors": errors}));
    }
    Value::Array(rows)
}

fn pivot_sweep() -> Value {
    let model = iov_plan(TRUTH, true);
    let population = cohort(3, 3);
    let theta = occasion_theta_coordinates(&model).unwrap();
    let names = theta_parameter_names(&model);
    let last = |prefix: &str| names.iter().rposition(|n| n.starts_with(prefix)).unwrap();
    let mut rows = Vec::new();
    for (block, coordinate) in [
        ("pi", last("pi_log_cholesky")),
        ("omega", last("omega_log_cholesky")),
    ] {
        for exponent in 1..=6 {
            let pivot = 10f64.powi(-exponent);
            let mut point = theta.clone();
            point[coordinate] = mantra_types::math::ln(pivot);
            let moved = occasion_model_at_theta(&model, &point).unwrap();
            rows.push(json!({
                "block": block,
                "pivot": pivot,
                "errors": gradient_errors(&moved, &population),
            }));
        }
    }
    Value::Array(rows)
}

/// The Hessian at small pivots: the exact closure's Hessian of the Laplace value against a central
/// difference of its own exact gradient, and the default closure's conditional-term Hessian (the
/// basis that holds the factor) against a central difference of its conditional gradient, as
/// Pi's, then Omega's, last Cholesky pivot goes from `1e-1` to `1e-9`.
fn hessian_sweep() -> Value {
    let model = iov_plan(TRUTH, true);
    let population = cohort(3, 3);
    let policy = policy(1e-12);
    let theta = occasion_theta_coordinates(&model).unwrap();
    let names = theta_parameter_names(&model);
    let last = |prefix: &str| names.iter().rposition(|n| n.starts_with(prefix)).unwrap();
    let rule = &model
        .occasion_block
        .as_ref()
        .unwrap()
        .observed_rule("this example")
        .unwrap();
    let excluded = OccasionClosureSettings {
        logdet_gradient: LogdetGradientCandidate::Excluded,
    };
    let step = 1e-5;
    let mut rows = Vec::new();
    for (block, coordinate) in [
        ("pi", last("pi_log_cholesky")),
        ("omega", last("omega_log_cholesky")),
    ] {
        for exponent in [1, 3, 5, 7, 9] {
            let pivot = 10f64.powi(-exponent);
            let mut point = theta.clone();
            point[coordinate] = mantra_types::math::ln(pivot);
            let (mut exact_worst, mut held_worst) = (0.0f64, 0.0f64);
            for subject in &population.subjects {
                let schedule = build_subject_schedule(rule, subject).unwrap();
                let at = |point: &[f64]| occasion_model_at_theta(&model, point).unwrap();
                let exact = |point: &[f64], hessian: bool| {
                    subject_occasion_exact_laplace_closure(
                        &at(point),
                        subject,
                        &schedule,
                        &policy,
                        hessian,
                        None,
                    )
                    .unwrap()
                };
                let held = |point: &[f64]| {
                    let model = at(point);
                    subject_occasion_laplace_closure(
                        &model,
                        subject,
                        &schedule,
                        None,
                        &policy,
                        &excluded,
                        &OmegaPrecomputedDerivatives::for_omega(&model).unwrap(),
                        &OmegaPrecomputedDerivatives::for_pi(&model).unwrap(),
                        None,
                        None,
                    )
                    .unwrap()
                };
                let base = exact(&point, true);
                let hessian = base.laplace_hessian().unwrap();
                let held_base = held(&point);
                for c in 0..point.len() {
                    let shifted = |sign: f64| {
                        let mut moved = point.clone();
                        moved[c] += sign * step;
                        moved
                    };
                    let (up, down) = (
                        exact(&shifted(1.0), false).laplace_gradient(),
                        exact(&shifted(-1.0), false).laplace_gradient(),
                    );
                    let (held_up, held_down) = (
                        held(&shifted(1.0)).conditional_gradient,
                        held(&shifted(-1.0)).conditional_gradient,
                    );
                    for a in 0..point.len() {
                        let scale = hessian[a][c].abs().max(1.0);
                        let fd = (up[a] - down[a]) / (2.0 * step);
                        exact_worst = exact_worst.max((hessian[a][c] - fd).abs() / scale);
                        let held_value = held_base.conditional_hessian[a][c];
                        let held_fd = (held_up[a] - held_down[a]) / (2.0 * step);
                        held_worst = held_worst
                            .max((held_value - held_fd).abs() / held_value.abs().max(1.0));
                    }
                }
            }
            rows.push(json!({
                "block": block,
                "pivot": pivot,
                "exact_laplace_hessian": exact_worst,
                "held_factor_conditional_hessian": held_worst,
            }));
        }
    }
    Value::Array(rows)
}

fn cost() -> Value {
    let model = iov_plan(TRUTH, false);
    let policy = policy(1e-10);
    let rule = &model
        .occasion_block
        .as_ref()
        .unwrap()
        .observed_rule("this example")
        .unwrap();
    let omega = OmegaPrecomputedDerivatives::for_omega(&model).unwrap();
    let pi = OmegaPrecomputedDerivatives::for_pi(&model).unwrap();
    let theta = model.fixed_parameter_ids.len() + model.residual_parameter_count();
    let mut rows = Vec::new();
    for occasions in 1..=8 {
        let population = cohort(1, occasions);
        let subject = &population.subjects[0];
        let schedule = build_subject_schedule(rule, subject).unwrap();
        let repeats = 5;
        let timed = |f: &dyn Fn()| {
            let start = Instant::now();
            for _ in 0..repeats {
                f();
            }
            start.elapsed().as_secs_f64() / repeats as f64
        };
        let exact_hessian_seconds = timed(&|| {
            subject_occasion_exact_laplace_closure(&model, subject, &schedule, &policy, true, None)
                .unwrap();
        });
        let exact_gradient_seconds = timed(&|| {
            subject_occasion_exact_laplace_closure(
                &model, subject, &schedule, &policy, false, None,
            )
            .unwrap();
        });
        let default_seconds = timed(&|| {
            subject_occasion_laplace_closure(
                &model,
                subject,
                &schedule,
                None,
                &policy,
                &OccasionClosureSettings::default(),
                &omega,
                &pi,
                None,
                None,
            )
            .unwrap();
        });
        let latent = model.eta_dimension() + model.kappa_dimension() * occasions;
        let entries = GradingPolicy::Hessian.carrier_entries(theta + latent, 4, theta);
        rows.push(json!({
            "occasions": occasions,
            "latent_width": latent,
            "fourth_order_carrier_entries": entries,
            "exact_hessian_seconds": exact_hessian_seconds,
            "exact_gradient_seconds": exact_gradient_seconds,
            "linearized_mode_finite_difference_seconds": default_seconds,
        }));
    }
    Value::Array(rows)
}

fn fit_summary(result: &OccasionFitResult, seconds: f64) -> Value {
    json!({
        "objective": result.objective,
        "converged": result.converged,
        "outer_iterations": result.iterations.len(),
        "objective_evaluations": result.counters.objective_evaluations,
        "closure_evaluations": result.counters.closure_evaluations,
        "inner_newton_iterations": result.counters.inner_newton_iterations,
        "wall_seconds": seconds,
    })
}

fn fits() -> Value {
    let start = iov_plan(START, false);
    let policy = policy(1e-8);
    let mut rows = Vec::new();
    for occasions in [2, 4] {
        let population = cohort(8, occasions);
        let mut arms = serde_json::Map::new();
        for (arm, logdet_gradient) in [
            (
                "secant",
                LogdetGradientCandidate::LinearizedModeCentralFiniteDifference { step: 1e-4 },
            ),
            ("exact", LogdetGradientCandidate::Exact),
        ] {
            let config = OccasionFitConfig {
                fit: FitConfig {
                    max_iterations: 100,
                    gradient_tolerance: 1e-5,
                    ..FitConfig::default()
                },
                inner: OccasionInnerTreatment::WarmStartWithPredictor,
                logdet_gradient,
                metric_density: Default::default(),
            };
            let clock = Instant::now();
            let result = fit_trust_region_occasion(&start, &population, &policy, &config).unwrap();
            arms.insert(
                arm.into(),
                fit_summary(&result, clock.elapsed().as_secs_f64()),
            );
        }
        let difference = (arms["exact"]["objective"].as_f64().unwrap()
            - arms["secant"]["objective"].as_f64().unwrap())
        .abs();
        rows.push(json!({
            "occasions": occasions,
            "subjects": 8,
            "arms": arms,
            "objective_difference": difference,
        }));
    }
    Value::Array(rows)
}

fn main() {
    let report = json!({
        "schema": "mantra.validation.occasion-exact-closure/v1",
        "issue": 293,
        "accuracy": accuracy(),
        "pivot_sweep": pivot_sweep(),
        "hessian_sweep": hessian_sweep(),
        "cost": cost(),
        "fits": fits(),
    });
    let path = Path::new("validation/occasion_exact_closure/reports/occasion_exact_closure.json");
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(path, serde_json::to_string_pretty(&report).unwrap() + "\n").unwrap();
    println!("wrote {}", path.display());
}
