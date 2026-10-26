//! Issue #286: the saddle audit on the exchange-symmetric oral model of
//! `validation/uncertainty_failure` (S3), started at the tied model's optimum, where every
//! optimizer's convergence test is met at a saddle. The reference is an independent fit of the
//! same model from its own package start, which leaves the diagonal and reaches the separated
//! minimum (one of two flip-flop twins with the same objective).

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_fit::{
    fit_with_optimizer, CurvatureClassification, EpisodeStop, FitConfig, FitResult, OptimizerKind,
    SaddleAuditRequest, SaddleMetric, SaddleOutcome, SaddlePolicy,
};
use mantra_model::{load_model_package, ModelPackage, RuntimePolicy};
use std::path::{Path, PathBuf};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn package(path: &str) -> ModelPackage {
    load_model_package(&std::fs::read(root().join(path)).unwrap())
        .unwrap()
        .package
}

fn population() -> SegmentedPopulation {
    let path = root().join("validation/geometric_uncertainty/fixtures/population.events.json");
    let document = load_event_document(&std::fs::read(path).unwrap()).unwrap();
    compile_event_document(&document.document).unwrap()
}

const FULL: &str = "validation/uncertainty_failure/fixtures/symmetric_flip_flop.model.json";
const TIED: &str = "validation/uncertainty_failure/fixtures/symmetric_flip_flop_tied.model.json";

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

fn config(saddle_audit: SaddleAuditRequest) -> FitConfig {
    FitConfig {
        max_iterations: 200,
        saddle_audit,
        ..FitConfig::default()
    }
}

fn escape(metric: SaddleMetric) -> SaddleAuditRequest {
    SaddleAuditRequest {
        policy: SaddlePolicy::Escape,
        metric: Some(metric),
        ..Default::default()
    }
}

fn unit_reference() -> SaddleMetric {
    SaddleMetric::UnitReference {
        scales: Default::default(),
    }
}

/// The full model started where the tied model is optimal: a stationary point by symmetry.
fn saddle_start(population: &SegmentedPopulation) -> ModelPackage {
    let tied = fit(
        OptimizerKind::Rtr,
        &package(TIED),
        population,
        &RuntimePolicy::default(),
        &config(SaddleAuditRequest::default()),
    );
    let mut start = package(FULL);
    let value = |id: &str| {
        tied.model
            .parameters
            .iter()
            .find(|parameter| parameter.id.0 == id)
            .unwrap()
            .value
    };
    for parameter in &mut start.scientific_model.parameters {
        parameter.value = match parameter.id.0.as_str() {
            "KA" | "KE" => value("K"),
            other => value(other),
        };
    }
    start.scientific_model.random_effects = tied.model.random_effects.clone();
    start
}

fn rates(result: &FitResult) -> [f64; 2] {
    let value = |id: &str| {
        result
            .model
            .parameters
            .iter()
            .find(|parameter| parameter.id.0 == id)
            .unwrap()
            .value
    };
    let mut rates = [value("KA"), value("KE")];
    rates.sort_by(f64::total_cmp);
    rates
}

#[test]
fn every_supported_optimizer_escapes_the_saddle_to_the_separated_minimum() {
    let population = population();
    let start = saddle_start(&population);
    let reference = fit(
        OptimizerKind::Rtr,
        &package(FULL),
        &population,
        &RuntimePolicy::default(),
        &config(SaddleAuditRequest::default()),
    );
    assert!(reference.converged);
    let off = fit(
        OptimizerKind::Rtr,
        &start,
        &population,
        &RuntimePolicy::default(),
        &config(SaddleAuditRequest::default()),
    );
    assert!(off.converged);
    assert!(
        off.objective > reference.objective + 200.0,
        "the start is the saddle"
    );

    for optimizer in [
        OptimizerKind::Rtr,
        OptimizerKind::Rbfgs,
        OptimizerKind::Bfgs,
        OptimizerKind::Lbfgs,
        OptimizerKind::NaturalGradient,
        OptimizerKind::Fisher,
    ] {
        let name = optimizer.spec().name;
        let result = fit(
            optimizer,
            &start,
            &population,
            &RuntimePolicy::default(),
            &config(escape(unit_reference())),
        );
        let report = result.saddle_audit.as_ref().unwrap();
        let first = &report.audits[0];
        assert_eq!(
            first.classification,
            CurvatureClassification::NegativeCurvatureDetected,
            "{name}"
        );
        // The antisymmetric direction on (log KA, log KE).
        let direction = &first.curvature.as_ref().unwrap().direction;
        assert!(
            (direction[0].value + direction[1].value).abs() < 1e-6
                && (direction[0].value.abs() - 0.5_f64.sqrt()).abs() < 1e-6,
            "{name}: {direction:?}"
        );
        assert_eq!(report.resets_accepted, 1, "{name}");
        assert!(
            (result.objective - reference.objective).abs() < 1e-6 * reference.objective,
            "{name}: {} vs {}",
            result.objective,
            reference.objective
        );
        for (fitted, expected) in rates(&result).iter().zip(rates(&reference)) {
            assert!(
                (fitted - expected).abs() < 1e-3 * expected,
                "{name}: {fitted} vs {expected}"
            );
        }
    }
}

#[test]
fn the_off_path_is_the_fit_it_always_was() {
    let population = population();
    let start = saddle_start(&population);
    let plain = fit(
        OptimizerKind::Rtr,
        &start,
        &population,
        &RuntimePolicy::default(),
        &config(SaddleAuditRequest::default()),
    );
    let text = serde_json::to_string(&plain).unwrap();
    assert!(!text.contains("saddle"));
    assert!(plain.saddle_audit.is_none());
    assert_eq!(plain.iterations.len(), 1);
}

#[test]
fn an_information_metric_reports_it_is_singular_instead_of_hiding_the_saddle() {
    let population = population();
    let start = saddle_start(&population);
    let result = fit(
        OptimizerKind::Rtr,
        &start,
        &population,
        &RuntimePolicy::default(),
        &config(escape(SaddleMetric::Information)),
    );
    let report = result.saddle_audit.as_ref().unwrap();
    assert_eq!(report.outcome, SaddleOutcome::Inconclusive);
    assert_eq!(report.resets_attempted, 0);
    let audit = &report.audits[0];
    assert!(audit.detail.as_ref().unwrap().contains("metric_singular"));
    assert!(!audit.metric.usable);
    assert!(audit.metric.spectrum.is_some());
    assert!(result
        .boundary_diagnostics
        .iter()
        .any(|line| line.starts_with("saddle_audit_inconclusive")));
}

#[test]
fn an_audit_names_the_saddle_and_leaves_the_fit_where_it_stopped() {
    let population = population();
    let start = saddle_start(&population);
    let plain = fit(
        OptimizerKind::Rtr,
        &start,
        &population,
        &RuntimePolicy::default(),
        &config(SaddleAuditRequest::default()),
    );
    let audited = fit(
        OptimizerKind::Rtr,
        &start,
        &population,
        &RuntimePolicy::default(),
        &config(SaddleAuditRequest {
            policy: SaddlePolicy::Audit,
            metric: Some(unit_reference()),
            ..Default::default()
        }),
    );
    assert!(audited.converged);
    assert_eq!(audited.objective, plain.objective);
    assert_eq!(audited.model, plain.model);
    let report = audited.saddle_audit.as_ref().unwrap();
    assert_eq!(report.outcome, SaddleOutcome::NegativeCurvatureRemains);
    let smallest = *report.audits[0]
        .curvature
        .as_ref()
        .unwrap()
        .eigenvalues
        .last()
        .unwrap();
    // validation/uncertainty_failure reports -270.2 for the same Hessian.
    assert!((smallest + 270.2).abs() < 0.1, "{smallest}");
    assert!(audited
        .boundary_diagnostics
        .iter()
        .any(|line| line.starts_with("saddle_audit_negative_curvature")));
}

#[test]
fn a_saddle_left_when_the_resets_run_out_is_not_converged() {
    let population = population();
    let start = saddle_start(&population);
    let result = fit(
        OptimizerKind::Rtr,
        &start,
        &population,
        &RuntimePolicy::default(),
        &config(SaddleAuditRequest {
            max_resets: Some(0),
            ..escape(unit_reference())
        }),
    );
    assert!(!result.converged);
    let report = result.saddle_audit.as_ref().unwrap();
    assert_eq!(report.outcome, SaddleOutcome::NegativeCurvatureRemains);
    assert_eq!(report.first_stop, EpisodeStop::Gradient);
    assert!(result
        .boundary_diagnostics
        .iter()
        .any(|line| line.contains("it is not converged")));
}

#[test]
fn an_unreliable_conditional_curvature_makes_the_audit_inconclusive() {
    // Every block reads as nearly singular against a flag above any eigenvalue: the audit must not
    // act on the observed Hessian there (uncertainty_failure S4).
    let population = population();
    let start = saddle_start(&population);
    let result = fit(
        OptimizerKind::Rtr,
        &start,
        &population,
        &RuntimePolicy::default(),
        &FitConfig {
            conditional_hessian_flag_below: Some(1e12),
            ..config(escape(unit_reference()))
        },
    );
    let report = result.saddle_audit.as_ref().unwrap();
    assert_eq!(report.outcome, SaddleOutcome::Inconclusive);
    assert_eq!(report.resets_attempted, 0);
    assert!(report.audits[0]
        .detail
        .as_ref()
        .unwrap()
        .contains("nearly singular"));
}

#[test]
fn an_escape_is_the_same_on_one_thread_and_on_four() {
    let population = population();
    let start = saddle_start(&population);
    let run = |threads: usize| {
        let mut result = fit(
            OptimizerKind::Rtr,
            &start,
            &population,
            &RuntimePolicy {
                num_threads: Some(threads),
                ..RuntimePolicy::default()
            },
            &config(escape(unit_reference())),
        );
        result.execution = None;
        serde_json::to_value(&result).unwrap()
    };
    assert_eq!(run(1), run(4));
}
