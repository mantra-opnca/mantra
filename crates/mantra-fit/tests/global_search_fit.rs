//! Population searches as fits (issue #306): `gage` and `cma-es` through `fit_with_optimizer`,
//! unpolished and polished, and the refusals a search request meets before any evaluation.

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_fit::global_search::*;
use mantra_fit::{fit_with_optimizer, FitConfig, OptimizerKind};
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};

fn plan() -> ExecutableModelPlan {
    load_model_package(include_bytes!(
        "../../../validation/basic/fixtures/simple_initial.model.json"
    ))
    .unwrap()
    .package
    .compile()
    .unwrap()
}

fn population() -> SegmentedPopulation {
    compile_event_document(
        &load_event_document(include_bytes!(
            "../../../validation/basic/fixtures/simple_population.events.json"
        ))
        .unwrap()
        .document,
    )
    .unwrap()
}

fn offset(label: &str, low: f64, high: f64) -> CoordinateBox {
    CoordinateBox {
        target: CoordinateTarget::parameter(label),
        range: CoordinateRange::chart_offset(low, high),
        scale: None,
    }
}

fn request(algorithm: SearchAlgorithm, evaluations: usize) -> GlobalSearchRequest {
    GlobalSearchRequest {
        schema_version: GLOBAL_SEARCH_REQUEST_SCHEMA.into(),
        algorithm,
        coordinates: vec![
            offset("CL", -1.0, 1.0),
            offset("V", -1.0, 1.0),
            offset("Ka", -1.0, 1.0),
        ],
        held: HeldCoordinates::PackageValues,
        box_policy: BoxPolicy::Reflect,
        budget: SearchBudget { evaluations },
        seed: 7,
        stops: Some(SearchStops {
            sigma_tolerance: 1e-3,
            flat_window: 4,
            flat_resolution: 1e-3,
            max_consecutive_refusals: 2,
        }),
        inventory: Some(InventorySpec {
            cluster_radius: 0.3,
            value_quantile: 0.2,
        }),
        polish: None,
    }
}

fn cma() -> SearchAlgorithm {
    SearchAlgorithm::CmaEs(CmaEsSpec {
        population: Some(8),
        initial_step: 0.3,
        initial_mean: InitialMean::PackageStart,
        constants: None,
        restarts: Restarts::None,
        injection: CmaInjection::default(),
    })
}

fn config(request: GlobalSearchRequest) -> FitConfig {
    FitConfig {
        global_search: Some(Box::new(request)),
        ..FitConfig::default()
    }
}

fn policy() -> RuntimePolicy {
    RuntimePolicy {
        num_threads: Some(2),
        ..RuntimePolicy::default()
    }
}

/// An unpolished search is a fit at its best candidate: named, with no trace of local steps,
/// its stop stated first in its diagnostics, its candidates' work counted.
#[test]
fn an_unpolished_search_is_a_fit_at_its_best_candidate() {
    let (plan, population) = (plan(), population());
    let fit = fit_with_optimizer(
        OptimizerKind::CmaEs,
        &plan,
        &population,
        &policy(),
        &config(request(cma(), 48)),
    )
    .unwrap();
    let report = fit.global_search.as_deref().unwrap();
    assert_eq!(fit.optimizer, "cma-es");
    assert_eq!(fit.metric, "none (population search)");
    assert!(fit.iterations.is_empty());
    assert_eq!(fit.objective, report.best.value);
    assert!(fit.boundary_diagnostics[0].starts_with("population_search: cma-es"));
    assert!(fit.boundary_diagnostics[0].contains(report.stop.label()));
    assert_eq!(fit.converged, report.convergence.starts_with("converged"));
    assert!(report.totals.subject_evaluations >= population.subjects.len() as u64);
    assert_eq!(report.totals.evaluated, report.archive_rows.len());
    // The closing evaluation is cold too: the reported objective is the best candidate's value.
    assert!(report
        .held
        .iter()
        .any(|label| label.starts_with("omega_log_cholesky")));
}

/// A polished search reports the polish fit it selected, which is the very fit a direct local
/// fit from the same representative gives: nothing of the search is carried as optimizer state.
#[test]
fn a_polished_search_reports_a_fresh_local_fit_from_its_representative() {
    let (plan, population) = (plan(), population());
    let mut req = request(cma(), 40);
    req.polish = Some(PolishSpec {
        optimizer: OptimizerKind::Rtr,
        representatives: 2,
        alternative_optimum_tolerance: 1e-3,
    });
    let fit = fit_with_optimizer(
        OptimizerKind::CmaEs,
        &plan,
        &population,
        &policy(),
        &config(req),
    )
    .unwrap();
    let report = fit.global_search.as_deref().unwrap();
    let polish = report.polish.as_ref().unwrap();
    assert_eq!(fit.optimizer, "cma-es");
    assert!(fit.converged);
    assert!(!fit.iterations.is_empty());
    let selected = polish.selected.unwrap();
    assert!(
        polish.fits[selected].result.is_none(),
        "the selected fit is the result"
    );
    // The same fit, directly.
    let runtime = policy();
    let field = mantra_fit::geometric_uncertainty::PopulationMetricField::new(
        &plan,
        &population,
        &runtime,
        mantra_fit::geometric_uncertainty::ExperimentalMetricKind::ObservedLaplaceHessian,
        1e-4,
        0.0,
    )
    .unwrap();
    let mut full = field.coordinates().unwrap();
    let chart = field.chart_coordinates();
    for (j, coordinate) in report.coordinates.iter().enumerate() {
        let index = chart
            .iter()
            .position(|c| c.label == coordinate.label)
            .unwrap();
        full[index] = polish.fits[selected].representative.point[j];
    }
    let start = field.apply_coordinates(&full).unwrap();
    let direct = fit_with_optimizer(
        OptimizerKind::Rtr,
        &start,
        &population,
        &policy(),
        &FitConfig::default(),
    )
    .unwrap();
    let mut reported = fit.clone();
    reported.optimizer = direct.optimizer.clone();
    reported.global_search = None;
    reported.boundary_diagnostics.remove(0);
    assert_eq!(reported, direct);
}

/// Any local optimizer polishes, the joint simultaneous step included (the owner's decision at
/// the contract freeze).
#[test]
fn the_joint_simultaneous_step_polishes_a_search() {
    let (plan, population) = (plan(), population());
    let mut req = request(cma(), 24);
    req.polish = Some(PolishSpec {
        optimizer: OptimizerKind::JointSimultaneous,
        representatives: 1,
        alternative_optimum_tolerance: 0.0,
    });
    let fit = fit_with_optimizer(
        OptimizerKind::CmaEs,
        &plan,
        &population,
        &policy(),
        &config(req),
    )
    .unwrap();
    let polish = fit
        .global_search
        .as_deref()
        .unwrap()
        .polish
        .as_ref()
        .unwrap();
    assert_eq!(polish.optimizer, "joint-simultaneous");
    assert_eq!(fit.optimizer, "cma-es");
    assert!(
        polish.fits[0].failure.is_none(),
        "{:?}",
        polish.fits[0].failure
    );
    assert!(!fit.iterations.is_empty());
}

fn refusal(optimizer: OptimizerKind, config: FitConfig) -> String {
    fit_with_optimizer(optimizer, &plan(), &population(), &policy(), &config)
        .unwrap_err()
        .to_string()
}

#[test]
fn a_search_request_is_refused_by_name_where_it_cannot_be_read() {
    assert!(refusal(OptimizerKind::Gage, FitConfig::default()).contains("needs a search request"));
    assert!(refusal(OptimizerKind::Rtr, config(request(cma(), 10)))
        .contains("read only by a population search"));
    assert!(refusal(OptimizerKind::Gage, config(request(cma(), 10)))
        .contains("declares the cma_es algorithm"));
    let mut req = request(cma(), 10);
    req.coordinates[0].target = CoordinateTarget::parameter("Q");
    assert!(refusal(OptimizerKind::CmaEs, config(req)).contains("no coordinate for Q"));
    let mut req = request(cma(), 10);
    req.coordinates[0].scale = Some(2.0);
    assert!(refusal(OptimizerKind::CmaEs, config(req)).contains("has a chart unit of its own"));
    let mut req = request(cma(), 10);
    req.polish = Some(PolishSpec {
        optimizer: OptimizerKind::Gage,
        representatives: 1,
        alternative_optimum_tolerance: 0.0,
    });
    assert!(refusal(OptimizerKind::CmaEs, config(req)).contains("polish_optimizer_is_a_search"));
    // A declared local knob an unpolished search would drop.
    let mut with_audit = config(request(cma(), 10));
    with_audit.saddle_audit = mantra_fit::SaddleAuditRequest {
        policy: mantra_fit::SaddlePolicy::Audit,
        ..Default::default()
    };
    assert!(refusal(OptimizerKind::CmaEs, with_audit).contains("saddle_audit"));
}

/// A box in which no prior covariance clears the pivot floor is refused before any evaluation:
/// a strict-lower entry kept away from zero beside a vanishing logged diagonal.
#[test]
fn a_box_with_no_admissible_covariance_is_refused_before_any_evaluation() {
    let mut req = request(cma(), 10);
    // The factor entry of the first two effects, and the second's diagonal entry.
    let omega = plan().chart_coordinates(&[mantra_model::chart_coordinate::ChartBlock::Omega]);
    req.coordinates = vec![
        CoordinateBox {
            target: omega[1].target.clone(),
            range: CoordinateRange::chart(1.0, 2.0),
            scale: None,
        },
        CoordinateBox {
            target: omega[2].target.clone(),
            range: CoordinateRange::chart(-40.0, -30.0),
            scale: None,
        },
    ];
    let error = refusal(OptimizerKind::CmaEs, config(req));
    assert!(error.contains("covariance_box_inadmissible"), "{error}");
}
