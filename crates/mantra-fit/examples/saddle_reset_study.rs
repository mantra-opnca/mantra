//! Issue #286: the evidence of `validation/saddle_reset`. The production saddle-audit controller on
//! analytic objectives with known stationary points, on the exchange-symmetric saddle of
//! `validation/uncertainty_failure` (S3) under every supported optimizer against independently
//! started reference fits, and on the controls of that study (S0 positive, S1 structural null, S2
//! collapsing variance; S4 nearly singular conditional Hessian in the full tier).
//!
//! ```sh
//! cargo run --release -p mantra-fit --example saddle_reset_study -- --mode smoke
//! ```

#[path = "../../support/evidence_provenance.rs"]
mod evidence_provenance;

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_fit::saddle_audit::analytic::Analytic;
use mantra_fit::{
    fit_with_optimizer, EpisodeStop, FitConfig, FitResult, OptimizerKind, SaddleAuditReport,
    SaddleAuditRequest, SaddleMetric, SaddlePolicy,
};
use mantra_model::{load_model_package, ModelPackage, RuntimePolicy};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

const MAX_ITERATIONS: usize = 200;
const EVENTS: &str = "validation/geometric_uncertainty/fixtures/population.events.json";
const FULL: &str = "validation/uncertainty_failure/fixtures/symmetric_flip_flop.model.json";
const TIED: &str = "validation/uncertainty_failure/fixtures/symmetric_flip_flop_tied.model.json";
/// The S3 start the study writes for the CLI and R to reproduce it.
const S3_START: &str = "validation/saddle_reset/fixtures/s3_tied_start.model.json";
/// The second-difference steps of the objective-only curvature check along the witness.
const PROFILE_STEPS: [f64; 6] = [0.3, 0.1, 0.03, 0.01, 0.003, 0.001];
/// The points of the plotted profile along the witness, in the metric's units.
const PLOT_STEPS: usize = 41;

/// The recovery tolerances the S3 escapes are held to against the reference fits.
const OBJECTIVE_RELATIVE_TOLERANCE: f64 = 1e-6;
const RATE_RELATIVE_TOLERANCE: f64 = 1e-3;
const PREDICTION_RELATIVE_TOLERANCE: f64 = 1e-3;

struct Mode {
    name: &'static str,
    full: bool,
}

fn mode() -> Mode {
    let mut args = std::env::args().skip(1);
    let mut name = None;
    while let Some(arg) = args.next() {
        if arg == "--mode" {
            name = args.next();
        }
    }
    match name.as_deref() {
        Some("smoke") => Mode {
            name: "smoke",
            full: false,
        },
        Some("full") => Mode {
            name: "full",
            full: true,
        },
        other => panic!("--mode smoke|full is required, got {other:?}"),
    }
}

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn package(path: &str) -> ModelPackage {
    load_model_package(&std::fs::read(root().join(path)).unwrap())
        .unwrap()
        .package
}

fn population(path: &str) -> SegmentedPopulation {
    let document = load_event_document(&std::fs::read(root().join(path)).unwrap()).unwrap();
    compile_event_document(&document.document).unwrap()
}

fn config(saddle_audit: SaddleAuditRequest) -> FitConfig {
    FitConfig {
        max_iterations: MAX_ITERATIONS,
        saddle_audit,
        ..FitConfig::default()
    }
}

fn unit_reference() -> SaddleMetric {
    SaddleMetric::UnitReference {
        scales: Default::default(),
    }
}

fn request(policy: SaddlePolicy, metric: SaddleMetric) -> SaddleAuditRequest {
    SaddleAuditRequest {
        policy,
        metric: Some(metric),
        ..Default::default()
    }
}

fn fit(
    optimizer: OptimizerKind,
    package: &ModelPackage,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &FitConfig,
) -> FitResult {
    fit_with_optimizer(
        optimizer,
        &package.compile().unwrap(),
        population,
        policy,
        config,
    )
    .unwrap()
}

fn value(fit: &FitResult, id: &str) -> f64 {
    fit.model
        .parameters
        .iter()
        .find(|parameter| parameter.id.0 == id)
        .unwrap()
        .value
}

/// The full model started where the tied model is optimal.
fn saddle_start(full: &ModelPackage, tied: &FitResult) -> ModelPackage {
    let mut start = full.clone();
    for parameter in &mut start.scientific_model.parameters {
        parameter.value = match parameter.id.0.as_str() {
            "KA" | "KE" => value(tied, "K"),
            other => value(tied, other),
        };
    }
    start.scientific_model.random_effects = tied.model.random_effects.clone();
    start
}

/// `package` with the two rates set: a start inside one flip-flop basin.
fn separated_start(full: &ModelPackage, ka: f64, ke: f64) -> ModelPackage {
    let mut start = full.clone();
    for parameter in &mut start.scientific_model.parameters {
        match parameter.id.0.as_str() {
            "KA" => parameter.value = ka,
            "KE" => parameter.value = ke,
            _ => {}
        }
    }
    start
}

/// Individual predictions at the fit's own conditional modes, record by record.
fn individual_predictions(fit: &FitResult, population: &SegmentedPopulation) -> Vec<f64> {
    let mut package = package(FULL);
    package.scientific_model = fit.model.clone();
    let evaluation = mantra_engine::evaluate_population(
        &package.compile().unwrap(),
        population,
        &RuntimePolicy::default(),
    )
    .unwrap();
    evaluation
        .subjects
        .iter()
        .flat_map(|subject| subject.predictions.iter().map(|p| p.prediction))
        .collect()
}

fn max_relative_difference(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs() / y.abs().max(1e-12))
        .fold(0.0, f64::max)
}

fn audit_summary(report: &SaddleAuditReport) -> Value {
    json!({
        "outcome": report.outcome.name(),
        "first_stop": report.first_stop.name(),
        "final_stop": report.final_stop.name(),
        "resets_attempted": report.resets_attempted,
        "resets_accepted": report.resets_accepted,
        "audits": report.audits.iter().map(|audit| json!({
            "anchor_iteration": audit.anchor_iteration,
            "trigger": audit.trigger.name(),
            "objective": audit.objective,
            "gradient_metric_norm": audit.gradient_metric_norm,
            "stationary": audit.stationary,
            "classification": audit.classification.name(),
            "detail": audit.detail,
            "smallest_eigenvalue": audit.curvature.as_ref().and_then(|c| c.eigenvalues.last().copied()),
            "eigenvalues": audit.curvature.as_ref().map(|c| c.eigenvalues.clone()),
            "curvature_allowance": audit.curvature.as_ref().map(|c| c.allowance.total),
            "curvature_tolerance": audit.curvature.as_ref().map(|c| c.curvature_tolerance),
            "witness_curvature": audit.curvature.as_ref().map(|c| c.witness_curvature),
            "cluster_size": audit.curvature.as_ref().map(|c| c.cluster_size),
            "tied_sign": audit.curvature.as_ref().map(|c| c.tied_sign),
            "direction": audit.curvature.as_ref().map(|c| c.direction.iter()
                .map(|d| json!({"coordinate": d.coordinate, "value": d.value})).collect::<Vec<_>>()),
            "objective_allowance": audit.objective_allowance.as_ref().map(|a| a.total),
            "metric_usable": audit.metric.usable,
            "trials": audit.trials.iter().map(|t| json!({
                "radius": t.radius,
                "sign": t.sign,
                "predicted_decrease": t.predicted_decrease,
                "actual_decrease": t.actual_decrease,
                "agreement_ratio": t.agreement_ratio,
                "accepted": t.accepted,
                "rejection": t.rejection,
            })).collect::<Vec<_>>(),
            "reset_accepted": audit.reset_accepted,
            "resumed": audit.resumed.as_ref().map(|r| json!({
                "first_iteration": r.first_iteration,
                "iterations": r.iterations,
                "stop": r.stop.name(),
                "converged": r.converged,
            })),
        })).collect::<Vec<_>>(),
    })
}

fn fit_record(fit: &FitResult) -> Value {
    json!({
        "converged": fit.converged,
        "objective": fit.objective,
        "iterations": fit.iterations.len(),
        "trace": fit.iterations.iter().map(|entry| entry.objective).collect::<Vec<_>>(),
        "saddle_audit": fit.saddle_audit.as_ref().map(audit_summary),
    })
}

// ----------------------------------------------------------------------------------------------
// Analytic objectives with known stationary points.

fn saddle_f(x: &[f64]) -> f64 {
    x[0] * x[0] - x[1] * x[1] + x[1].powi(4)
}
fn saddle_g(x: &[f64]) -> Vec<f64> {
    vec![2.0 * x[0], -2.0 * x[1] + 4.0 * x[1].powi(3)]
}
fn saddle_h(x: &[f64]) -> Vec<Vec<f64>> {
    vec![vec![2.0, 0.0], vec![0.0, -2.0 + 12.0 * x[1] * x[1]]]
}
fn quadratic_f(x: &[f64]) -> f64 {
    x[0] * x[0] + 3.0 * x[1] * x[1]
}
fn quadratic_g(x: &[f64]) -> Vec<f64> {
    vec![2.0 * x[0], 6.0 * x[1]]
}
fn quadratic_h(_: &[f64]) -> Vec<Vec<f64>> {
    vec![vec![2.0, 0.0], vec![0.0, 6.0]]
}
fn null_f(x: &[f64]) -> f64 {
    x[0] * x[0]
}
fn null_g(x: &[f64]) -> Vec<f64> {
    vec![2.0 * x[0], 0.0]
}
fn null_h(_: &[f64]) -> Vec<Vec<f64>> {
    vec![vec![2.0, 0.0], vec![0.0, 0.0]]
}
fn higher_f(x: &[f64]) -> f64 {
    x[0] * x[0] - x[1].powi(4) + x[1].powi(6)
}
fn higher_g(x: &[f64]) -> Vec<f64> {
    vec![2.0 * x[0], -4.0 * x[1].powi(3) + 6.0 * x[1].powi(5)]
}
fn higher_h(x: &[f64]) -> Vec<Vec<f64>> {
    vec![
        vec![2.0, 0.0],
        vec![0.0, -12.0 * x[1] * x[1] + 30.0 * x[1].powi(4)],
    ]
}
fn chain_f(x: &[f64]) -> f64 {
    x.iter()
        .enumerate()
        .map(|(i, y)| -((i + 1) as f64) * y * y + y.powi(4))
        .sum()
}
fn chain_g(x: &[f64]) -> Vec<f64> {
    x.iter()
        .enumerate()
        .map(|(i, y)| -2.0 * ((i + 1) as f64) * y + 4.0 * y.powi(3))
        .collect()
}
fn chain_h(x: &[f64]) -> Vec<Vec<f64>> {
    let n = x.len();
    let mut h = vec![vec![0.0; n]; n];
    for i in 0..n {
        h[i][i] = -2.0 * ((i + 1) as f64) + 12.0 * x[i] * x[i];
    }
    h
}
fn ring_f(x: &[f64]) -> f64 {
    let r2 = x[0] * x[0] + x[1] * x[1];
    -r2 + r2 * r2
}
fn ring_g(x: &[f64]) -> Vec<f64> {
    let r2 = x[0] * x[0] + x[1] * x[1];
    vec![x[0] * (-2.0 + 4.0 * r2), x[1] * (-2.0 + 4.0 * r2)]
}
fn ring_h(x: &[f64]) -> Vec<Vec<f64>> {
    let r2 = x[0] * x[0] + x[1] * x[1];
    let d = -2.0 + 4.0 * r2;
    vec![
        vec![d + 8.0 * x[0] * x[0], 8.0 * x[0] * x[1]],
        vec![8.0 * x[0] * x[1], d + 8.0 * x[1] * x[1]],
    ]
}

type Case = (
    &'static str,
    &'static str,
    Vec<f64>,
    mantra_fit::saddle_audit::analytic::Function,
    mantra_fit::saddle_audit::analytic::Gradient,
    mantra_fit::saddle_audit::analytic::Hessian,
);

fn analytic_cases() -> Value {
    let cases: Vec<Case> = vec![
        (
            "strict_saddle",
            "x^2 - y^2 + y^4",
            vec![0.0, 0.0],
            saddle_f,
            saddle_g,
            saddle_h,
        ),
        (
            "positive_quadratic",
            "x^2 + 3 y^2",
            vec![0.0, 0.0],
            quadratic_f,
            quadratic_g,
            quadratic_h,
        ),
        (
            "null_direction",
            "x^2",
            vec![0.0, 0.0],
            null_f,
            null_g,
            null_h,
        ),
        (
            "higher_order_saddle",
            "x^2 - y^4 + y^6",
            vec![0.0, 0.0],
            higher_f,
            higher_g,
            higher_h,
        ),
        (
            "repeated_eigenvalue",
            "-(x^2 + y^2) + (x^2 + y^2)^2",
            vec![0.0, 0.0],
            ring_f,
            ring_g,
            ring_h,
        ),
        (
            "chain",
            "sum_i (-i y_i^2 + y_i^4), i = 1, 2, 3",
            vec![0.0; 3],
            chain_f,
            chain_g,
            chain_h,
        ),
    ];
    let mut records = Vec::new();
    for (name, function, start, f, g, h) in cases {
        let runs: Vec<(String, SaddleAuditRequest, bool)> = match name {
            "chain" => [0, 1, 3]
                .into_iter()
                .map(|n| {
                    (
                        format!("escape, max_resets {n}"),
                        SaddleAuditRequest {
                            max_resets: Some(n),
                            ..request(SaddlePolicy::Escape, unit_reference())
                        },
                        false,
                    )
                })
                .collect(),
            "strict_saddle" => vec![
                (
                    "escape".into(),
                    request(SaddlePolicy::Escape, unit_reference()),
                    false,
                ),
                (
                    "audit".into(),
                    request(SaddlePolicy::Audit, unit_reference()),
                    false,
                ),
                (
                    "escape, observed Hessian replaced by the identity (wrong implementation)"
                        .into(),
                    request(SaddlePolicy::Escape, unit_reference()),
                    true,
                ),
            ],
            _ => vec![(
                "escape".into(),
                request(SaddlePolicy::Escape, unit_reference()),
                false,
            )],
        };
        for (label, request, replaced) in runs {
            let mut problem = Analytic::new(&start, f, g, h);
            if replaced {
                problem.hessian_replacement = Some(vec![vec![1.0, 0.0], vec![0.0, 1.0]]);
            }
            let audit = problem.audit(&request, 50).unwrap();
            records.push(json!({
                "case": name,
                "function": function,
                "run": label,
                "start": start,
                "max_resets": request.max_resets,
                "policy": request.policy.label(),
                "hessian_replaced": replaced,
                "converged": audit.converged,
                "final_point": problem.point,
                "final_value": problem.value(),
                "iterations": problem.iterations,
                "trials": problem.trials,
                "saddle_audit": audit_summary(&audit.report),
            }));
        }
    }
    // A gradient orthogonal to the negative direction, stationary to a loose gate: both signs.
    let mut problem = Analytic::new(&[0.01, 0.0], saddle_f, saddle_g, saddle_h);
    let loose = SaddleAuditRequest {
        gradient_tolerance: Some(1.0),
        ..request(SaddlePolicy::Escape, unit_reference())
    };
    let audit = problem
        .audit_exit(&loose, 50, EpisodeStop::Plateau)
        .unwrap();
    records.push(json!({
        "case": "orthogonal_gradient",
        "function": "x^2 - y^2 + y^4",
        "run": "escape from (0.01, 0), stationarity gate 1",
        "start": [0.01, 0.0],
        "policy": "escape",
        "hessian_replaced": false,
        "converged": audit.converged,
        "final_point": problem.point,
        "final_value": problem.value(),
        "iterations": problem.iterations,
        "trials": problem.trials,
        "saddle_audit": audit_summary(&audit.report),
    }));
    Value::Array(records)
}

// ----------------------------------------------------------------------------------------------
// S3.

/// The objective at the S3 start moved by `step` along the witness's `(log KA, log KE)`
/// components, from parameter values and a plain population evaluation: no saddle-audit code.
fn objective_along(
    start: &ModelPackage,
    population: &SegmentedPopulation,
    direction: (f64, f64),
    step: f64,
) -> f64 {
    let mut moved = start.clone();
    for parameter in &mut moved.scientific_model.parameters {
        match parameter.id.0.as_str() {
            "KA" => parameter.value *= mantra_types::math::exp(step * direction.0),
            "KE" => parameter.value *= mantra_types::math::exp(step * direction.1),
            _ => {}
        }
    }
    mantra_engine::evaluate_population(
        &moved.compile().unwrap(),
        population,
        &RuntimePolicy::default(),
    )
    .unwrap()
    .objective_value()
    .unwrap()
}

fn s3(population: &SegmentedPopulation) -> Value {
    let full = package(FULL);
    let tied_fit = fit(
        OptimizerKind::Rtr,
        &package(TIED),
        population,
        &RuntimePolicy::default(),
        &config(SaddleAuditRequest::default()),
    );
    let start = saddle_start(&full, &tied_fit);
    let fixture = root().join(S3_START);
    std::fs::create_dir_all(fixture.parent().unwrap()).unwrap();
    std::fs::write(
        &fixture,
        serde_json::to_string_pretty(&start).unwrap() + "\n",
    )
    .unwrap();

    // Independent reference fits: the package's own start, and one start inside each twin.
    let references: Vec<(&str, FitResult)> = vec![
        (
            "package start (rtr)",
            fit(
                OptimizerKind::Rtr,
                &full,
                population,
                &RuntimePolicy::default(),
                &config(SaddleAuditRequest::default()),
            ),
        ),
        (
            "KA = 1, KE = 0.1 (rtr)",
            fit(
                OptimizerKind::Rtr,
                &separated_start(&full, 1.0, 0.1),
                population,
                &RuntimePolicy::default(),
                &config(SaddleAuditRequest::default()),
            ),
        ),
        (
            "KA = 0.1, KE = 1 (rtr)",
            fit(
                OptimizerKind::Rtr,
                &separated_start(&full, 0.1, 1.0),
                population,
                &RuntimePolicy::default(),
                &config(SaddleAuditRequest::default()),
            ),
        ),
    ];
    let reference_predictions: Vec<Vec<f64>> = references
        .iter()
        .map(|(_, reference)| individual_predictions(reference, population))
        .collect();
    let best_reference = references
        .iter()
        .map(|(_, r)| r.objective)
        .fold(f64::INFINITY, f64::min);

    let off = fit(
        OptimizerKind::Rtr,
        &start,
        population,
        &RuntimePolicy::default(),
        &config(SaddleAuditRequest::default()),
    );
    let explicit_default = fit(
        OptimizerKind::Rtr,
        &start,
        population,
        &RuntimePolicy::default(),
        &FitConfig {
            saddle_audit: SaddleAuditRequest::default(),
            ..config(SaddleAuditRequest::default())
        },
    );
    let strip = |fit: &FitResult| {
        let mut fit = fit.clone();
        fit.execution = None;
        serde_json::to_value(&fit).unwrap()
    };
    let off_path_identical = strip(&off) == strip(&explicit_default)
        && !serde_json::to_string(&off).unwrap().contains("saddle");

    let mut escapes = Vec::new();
    for optimizer in [
        OptimizerKind::Rtr,
        OptimizerKind::Rbfgs,
        OptimizerKind::Bfgs,
        OptimizerKind::Lbfgs,
        OptimizerKind::NaturalGradient,
        OptimizerKind::Fisher,
        OptimizerKind::Euclidean,
    ] {
        let without = fit(
            optimizer,
            &start,
            population,
            &RuntimePolicy::default(),
            &config(SaddleAuditRequest::default()),
        );
        let result = fit(
            optimizer,
            &start,
            population,
            &RuntimePolicy::default(),
            &config(request(SaddlePolicy::Escape, unit_reference())),
        );
        let predictions = individual_predictions(&result, population);
        // The reference whose rates are nearest (the twin the escape reached).
        let mut rates = [value(&result, "KA"), value(&result, "KE")];
        let nearest = references
            .iter()
            .enumerate()
            .map(|(index, (_, reference))| {
                let reference_rates = [value(reference, "KA"), value(reference, "KE")];
                let distance = rates
                    .iter()
                    .zip(reference_rates)
                    .map(|(a, b)| ((a - b) / b).abs())
                    .fold(0.0, f64::max);
                (index, distance)
            })
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap();
        let reference = &references[nearest.0].1;
        rates.sort_by(f64::total_cmp);
        escapes.push(json!({
            "optimizer": optimizer.spec().name,
            "without_audit": fit_record(&without),
            "with_escape": fit_record(&result),
            "KA": value(&result, "KA"),
            "KE": value(&result, "KE"),
            "nearest_reference": references[nearest.0].0,
            "objective_relative_difference": (result.objective - reference.objective).abs() / reference.objective.abs(),
            "rate_relative_difference": nearest.1,
            "prediction_relative_difference": max_relative_difference(&predictions, &reference_predictions[nearest.0]),
        }));
    }

    let information = fit(
        OptimizerKind::Rtr,
        &start,
        population,
        &RuntimePolicy::default(),
        &config(request(SaddlePolicy::Escape, SaddleMetric::Information)),
    );
    let audited = fit(
        OptimizerKind::Rtr,
        &start,
        population,
        &RuntimePolicy::default(),
        &config(request(SaddlePolicy::Audit, unit_reference())),
    );
    let thread_runs: Vec<Value> = [1, 4]
        .into_iter()
        .map(|threads| {
            strip(&fit(
                OptimizerKind::Rtr,
                &start,
                population,
                &RuntimePolicy {
                    num_threads: Some(threads),
                    ..RuntimePolicy::default()
                },
                &config(request(SaddlePolicy::Escape, unit_reference())),
            ))
        })
        .collect();

    // The objective-only curvature check along the audit's witness.
    let report = audited.saddle_audit.as_ref().unwrap();
    let witness = report.audits[0].curvature.as_ref().unwrap();
    let component = |label: &str| {
        witness
            .direction
            .iter()
            .find(|c| c.coordinate == label)
            .unwrap()
            .value
    };
    let direction = (component("log_KA"), component("log_KE"));
    let other_components = witness
        .direction
        .iter()
        .filter(|c| c.coordinate != "log_KA" && c.coordinate != "log_KE")
        .map(|c| c.value.abs())
        .fold(0.0, f64::max);
    let centre = objective_along(&start, population, direction, 0.0);
    let second_differences: Vec<Value> = PROFILE_STEPS
        .iter()
        .map(|&h| {
            let plus = objective_along(&start, population, direction, h);
            let minus = objective_along(&start, population, direction, -h);
            json!({
                "step": h,
                "plus": plus,
                "minus": minus,
                "second_difference": (plus + minus - 2.0 * centre) / (h * h),
            })
        })
        .collect();
    let profile: Vec<Value> = (0..PLOT_STEPS)
        .map(|k| {
            let step = -2.0 + 4.0 * k as f64 / (PLOT_STEPS - 1) as f64;
            json!({"step": step, "objective": objective_along(&start, population, direction, step)})
        })
        .collect();

    json!({
        "tied_fit": {
            "objective": tied_fit.objective,
            "converged": tied_fit.converged,
            "K": value(&tied_fit, "K"),
        },
        "start_fixture": S3_START,
        "references": references.iter().map(|(name, reference)| json!({
            "name": name,
            "converged": reference.converged,
            "objective": reference.objective,
            "KA": value(reference, "KA"),
            "KE": value(reference, "KE"),
        })).collect::<Vec<_>>(),
        "best_reference_objective": best_reference,
        "without_audit": fit_record(&off),
        "off_path_identical": off_path_identical,
        "escapes": escapes,
        "information_metric": fit_record(&information),
        "audit_only": fit_record(&audited),
        "audit_only_point_unchanged": audited.model == off.model && audited.objective == off.objective,
        "threads_identical": thread_runs[0] == thread_runs[1],
        "curvature_check": {
            "witness_curvature": witness.witness_curvature,
            "smallest_eigenvalue": witness.eigenvalues.last(),
            "direction": [direction.0, direction.1],
            "other_components": other_components,
            "centre": centre,
            "second_differences": second_differences,
            "profile": profile,
        },
        "tolerances": {
            "objective_relative": OBJECTIVE_RELATIVE_TOLERANCE,
            "rate_relative": RATE_RELATIVE_TOLERANCE,
            "prediction_relative": PREDICTION_RELATIVE_TOLERANCE,
        },
    })
}

// ----------------------------------------------------------------------------------------------
// Controls.

fn controls(mode: &Mode) -> Value {
    let mut scenarios: Vec<(&str, &str, &str, &str)> = vec![
        (
            "S0",
            "positive control: a well-identified model",
            "validation/geometric_uncertainty/fixtures/positive_initial.model.json",
            EVENTS,
        ),
        (
            "S1",
            "an exact structural null (F from oral data only)",
            "validation/uncertainty_failure/fixtures/oral_bioavailability.model.json",
            EVENTS,
        ),
        (
            "S2",
            "a collapsing variance (IIV on Ka the data cannot inform)",
            "validation/uncertainty_failure/fixtures/absent_ka_iiv.model.json",
            EVENTS,
        ),
    ];
    if mode.full {
        scenarios.push((
            "S4",
            "a nearly singular conditional Hessian (stiff target binding, subject s20)",
            "validation/execution/fixtures/stiff_binding_64x.model.json",
            "validation/laplace_curvature/fixtures/stiff_binding_64x_seed11.events.json",
        ));
    }
    let mut records = Vec::new();
    for (id, description, model, events) in scenarios {
        let package = package(model);
        let population = population(events);
        let without = fit(
            OptimizerKind::Rtr,
            &package,
            &population,
            &RuntimePolicy::default(),
            &config(SaddleAuditRequest::default()),
        );
        let with = fit(
            OptimizerKind::Rtr,
            &package,
            &population,
            &RuntimePolicy::default(),
            &config(request(SaddlePolicy::Escape, unit_reference())),
        );
        records.push(json!({
            "id": id,
            "description": description,
            "model": model,
            "without_audit": fit_record(&without),
            "with_escape": fit_record(&with),
            "point_unchanged": with.model == without.model,
            "conditional_hessian_flagged": with.conditional_hessian_audit.is_some(),
        }));
    }
    Value::Array(records)
}

fn main() {
    let mode = mode();
    let mut report = json!({
        "schema": "mantra.validation.saddle-reset/v1",
        "mode": mode.name,
        "max_iterations": MAX_ITERATIONS,
    });
    evidence_provenance::stamp(&mut report, &root());
    let population = population(EVENTS);
    report["analytic"] = analytic_cases();
    report["s3"] = s3(&population);
    report["controls"] = controls(&mode);
    let stem = match mode.name {
        "smoke" => "study_smoke.json",
        _ => "study.json",
    };
    let path = root().join("validation/saddle_reset/reports").join(stem);
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(&path, serde_json::to_string_pretty(&report).unwrap() + "\n").unwrap();
    println!("wrote {}", path.display());
}
