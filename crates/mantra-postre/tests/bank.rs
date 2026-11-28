//! The subject-surface bank (issue #318, `docs/postre.md` section 5): built from a qualified fit
//! of the simple population, the same to the bit at 1, 2 and 8 threads; every subject at every
//! point a value or a named failure; the anchor reproducing the fit; augmentation append-only;
//! and every check re-derived from the file, so a tampered bank fails it.

use std::sync::OnceLock;

use mantra_data::{compile_events, load_event_document, SegmentedPopulation};
use mantra_fit::uncertainty::{record_parameter_uncertainty, ParameterUncertaintyRequest};
use mantra_fit::{fit_with_optimizer, FitConfig, FitResult, OptimizerKind};
use mantra_model::{load_model_package, ModelPackage, RuntimePolicy};
use mantra_postre::{
    bank_digest, build_bank, check_bank, BankCost, BankInputs, PointRole, PostreRequest,
    SurfaceBank,
};
use serde_json::json;

const MODEL: &[u8] = include_bytes!("../../../validation/basic/fixtures/simple_initial.model.json");
const EVENTS: &[u8] =
    include_bytes!("../../../validation/basic/fixtures/simple_population.events.json");

struct Base {
    package: ModelPackage,
    population: SegmentedPopulation,
    fit: FitResult,
}

fn base() -> &'static Base {
    static BASE: OnceLock<Base> = OnceLock::new();
    BASE.get_or_init(|| {
        let package = load_model_package(MODEL).unwrap().package;
        let document = load_event_document(EVENTS).unwrap().document;
        let population = compile_events(&document.records).unwrap();
        let plan = package.compile().unwrap();
        let policy = RuntimePolicy::default();
        let mut fit = fit_with_optimizer(
            OptimizerKind::Rtr,
            &plan,
            &population,
            &policy,
            &FitConfig::default(),
        )
        .unwrap();
        assert!(fit.converged);
        assert!(record_parameter_uncertainty(
            &package,
            &mut fit,
            &population,
            &policy,
            &ParameterUncertaintyRequest::default(),
        )
        .is_none());
        Base {
            package,
            population,
            fit,
        }
    })
}

fn request(bank: serde_json::Value) -> PostreRequest {
    serde_json::from_value(json!({
        "schema_version": "mantra.postre-request/v1alpha1",
        "bank": bank,
    }))
    .unwrap()
}

fn covariance_request() -> PostreRequest {
    request(json!({
        "axes": ["CL", "V"],
        "design": {"kind": "sobol_covariance", "points_per_scramble": 8, "scrambles": 2,
                   "diagnostic_scrambles": 1, "inflation": 3.0},
        "seed": 318,
        "cold_start_control_points": 3
    }))
}

fn build(
    request: &PostreRequest,
    threads: Option<usize>,
    parent: Option<&SurfaceBank>,
) -> SurfaceBank {
    let base = base();
    let policy = RuntimePolicy {
        num_threads: threads,
        ..RuntimePolicy::default()
    };
    build_bank(
        &BankInputs {
            package: &base.package,
            fit: &base.fit,
            population: &base.population,
            policy: &policy,
            parent,
        },
        request,
    )
    .unwrap()
}

fn without_cost(bank: &SurfaceBank) -> String {
    let mut bank = bank.clone();
    bank.cost = BankCost::default();
    serde_json::to_string(&bank).unwrap()
}

#[test]
fn a_bank_is_the_same_bit_for_bit_at_every_thread_count() {
    let request = covariance_request();
    let one = without_cost(&build(&request, Some(1), None));
    for threads in [2, 8] {
        assert_eq!(
            one,
            without_cost(&build(&request, Some(threads), None)),
            "{threads} threads"
        );
    }
}

#[test]
fn the_anchor_reproduces_the_fit_and_every_point_reconciles() {
    let bank = build(&covariance_request(), None, None);
    let base = base();
    assert_eq!(bank.points.len(), 1 + 3 * 8);
    assert_eq!(bank.points[0].role, PointRole::Anchor);
    assert_eq!(
        bank.points
            .iter()
            .filter(|p| p.role == PointRole::Diagnostic)
            .count(),
        8
    );
    assert_eq!(bank.subjects.len(), base.population.subjects.len());
    let checks = &bank.checks;
    assert!(checks.passed, "{:?}", checks.problems);
    assert!(checks.anchor_difference.unwrap().abs() <= 1e-6);
    assert_eq!(checks.reconciliation_max_relative, Some(0.0));
    let cold = checks.cold_start.as_ref().unwrap();
    assert_eq!(cold.points, 3);
    assert_eq!(cold.status_disagreements, 0);
    // A warm start only starts the search: the cold searches end within the mode tolerance.
    assert!(
        cold.max_nll_difference < 1e-6,
        "{}",
        cold.max_nll_difference
    );
    // The axes are the proved population locations, on the log chart.
    assert_eq!(bank.axes[0].individual_parameter, "CL_i");
    assert_eq!(bank.axes[0].coordinate, "log_CL");
    assert!(
        (bank.axes[0].base - mantra_types::math::ln(base.fit.model.parameters[0].value)).abs()
            < 1e-12
    );
    // Design points spread on both sides of the anchor.
    let spread: Vec<f64> = bank.points[1..]
        .iter()
        .map(|p| p.coordinates[0] - bank.axes[0].base)
        .collect();
    assert!(spread.iter().any(|d| *d > 0.0) && spread.iter().any(|d| *d < 0.0));
    let report = check_bank(&bank, None, &RuntimePolicy::default()).unwrap();
    assert!(report.passed, "{:?}", report.structure_problems);
}

#[test]
fn a_subject_that_fails_at_a_point_is_a_named_failure_and_the_point_stays() {
    let request = request(json!({
        "axes": ["CL"],
        "design": {"kind": "sobol_box", "points_per_scramble": 8, "scrambles": 1,
                   "diagnostic_scrambles": 0, "lower": [-800.0], "upper": [800.0]},
        "seed": 1
    }));
    let bank = build(&request, None, None);
    assert_eq!(bank.points.len(), 9);
    assert!(bank.totals.failed_rows > 0);
    for point in &bank.points {
        assert_eq!(point.nll.len(), bank.subjects.len());
        for failure in &point.failures {
            assert!(point.nll[failure.subject].is_none());
            assert!(!failure.reason.is_empty());
        }
        if !point.failures.is_empty() {
            assert!(point.population_objective.is_none());
        }
    }
    assert!(
        check_bank(&bank, None, &RuntimePolicy::default())
            .unwrap()
            .passed
    );
}

#[test]
fn augmentation_appends_and_leaves_the_parent_unchanged() {
    let parent = build(&covariance_request(), None, None);
    let mut augmented_request = covariance_request();
    augmented_request.bank.augmentation = Some(mantra_postre::Augmentation {
        scrambles: 1,
        points: vec![vec![parent.axes[0].base + 0.5, parent.axes[1].base - 0.25]],
    });
    let child = build(&augmented_request, None, Some(&parent));
    assert_eq!(child.points.len(), parent.points.len() + 8 + 1);
    assert_eq!(child.points[..parent.points.len()], parent.points[..]);
    assert_eq!(child.parent, parent.digest);
    let added = &child.points[parent.points.len()..];
    assert!(added.iter().all(|p| p.role == PointRole::Augmentation));
    // The new scramble is keyed after the parent's three.
    assert_eq!(added[0].scramble, Some(3));
    assert_eq!(added.last().unwrap().design_id, child.points.len() - 1);
    let report = check_bank(&child, Some(&parent), &RuntimePolicy::default()).unwrap();
    assert!(report.passed, "{:?}", report.structure_problems);
    // Without the parent named in the request's design, an augmentation is refused.
    let base = base();
    let error = build_bank(
        &BankInputs {
            package: &base.package,
            fit: &base.fit,
            population: &base.population,
            policy: &RuntimePolicy::default(),
            parent: None,
        },
        &augmented_request,
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("needs a parent"), "{error}");
}

#[test]
fn a_tampered_bank_fails_its_check() {
    let bank = build(&covariance_request(), None, None);
    let policy = RuntimePolicy::default();
    // A changed value moves the digest and the reconciliation.
    let mut changed = bank.clone();
    changed.points[2].nll[0] = Some(changed.points[2].nll[0].unwrap() + 1.0);
    let report = check_bank(&changed, None, &policy).unwrap();
    assert!(!report.passed && !report.digest_matches);
    // A value removed without a named failure is not one entry per subject.
    let mut dropped = bank.clone();
    dropped.points[3].nll[1] = None;
    dropped.digest = Some(bank_digest(&dropped).unwrap());
    let report = check_bank(&dropped, None, &policy).unwrap();
    assert!(
        report
            .structure_problems
            .iter()
            .any(|p| p.contains("not exactly one of")),
        "{:?}",
        report.structure_problems
    );
    // A point removed breaks the contiguous design ids.
    let mut removed = bank.clone();
    removed.points.remove(4);
    removed.digest = Some(bank_digest(&removed).unwrap());
    let report = check_bank(&removed, None, &policy).unwrap();
    assert!(report
        .structure_problems
        .iter()
        .any(|p| p.contains("contiguous")));
    // A parent that is not this bank's prefix.
    let mut other = bank.clone();
    other.points[1].coordinates[0] += 1e-3;
    other.digest = Some(bank_digest(&other).unwrap());
    let report = check_bank(&bank, Some(&other), &policy).unwrap();
    assert!(!report.passed);
}

#[test]
fn what_a_bank_cannot_be_built_from_is_refused_by_name() {
    let base = base();
    let policy = RuntimePolicy::default();
    let try_build = |request: &PostreRequest, fit: &FitResult| {
        build_bank(
            &BankInputs {
                package: &base.package,
                fit,
                population: &base.population,
                policy: &policy,
                parent: None,
            },
            request,
        )
        .unwrap_err()
        .to_string()
    };
    // A residual parameter is not a population location.
    let mut residual = covariance_request();
    residual.bank.axes = vec!["SIGMA_ADD".into()];
    assert!(try_build(&residual, &base.fit).contains("axis_not_population_location"));
    // An unconverged fit, and one without its uncertainty report, are not qualified.
    let mut unconverged = base.fit.clone();
    unconverged.converged = false;
    assert!(try_build(&covariance_request(), &unconverged).contains("did not converge"));
    let mut unreported = base.fit.clone();
    unreported.uncertainty = None;
    assert!(try_build(&covariance_request(), &unreported).contains("no uncertainty report"));
    // Request-level refusals.
    let mut twice = covariance_request();
    twice.bank.axes = vec!["CL".into(), "CL".into()];
    assert!(twice
        .validate()
        .unwrap_err()
        .to_string()
        .contains("named twice"));
    let mut seven = covariance_request();
    seven.bank.axes = (0..7).map(|i| format!("P{i}")).collect();
    assert!(seven.validate().is_err());
}
