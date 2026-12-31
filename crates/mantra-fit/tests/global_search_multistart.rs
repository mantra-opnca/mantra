//! Sobol' multistart as a population search (issue #306): its local fits are fresh fits from its
//! starts, a start that cannot be scored is counted and never fitted, it fits only its best starts
//! by their score, two fits at one objective are one optimum or two by the declared radius, and
//! its result does not depend on the thread count.

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_fit::geometric_uncertainty::{ExperimentalMetricKind, PopulationMetricField};
use mantra_fit::global_search::*;
use mantra_fit::{fit_with_optimizer, FitConfig, FitResult, OptimizerKind};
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

fn spec(starts: usize, radius: f64) -> MultistartSpec {
    MultistartSpec {
        starts,
        include_package_start: true,
        same_optimum_radius: radius,
    }
}

/// `starts` Sobol' points and the package start, `representatives` of them fitted by `rtr`.
fn request(starts: usize, representatives: usize, radius: f64) -> GlobalSearchRequest {
    GlobalSearchRequest {
        schema_version: GLOBAL_SEARCH_REQUEST_SCHEMA.into(),
        algorithm: SearchAlgorithm::Multistart(spec(starts, radius)),
        coordinates: vec![
            offset("CL", -1.0, 1.0),
            offset("V", -1.0, 1.0),
            offset("Ka", -1.0, 1.0),
        ],
        held: HeldCoordinates::PackageValues,
        box_policy: BoxPolicy::Reflect,
        budget: SearchBudget {
            evaluations: starts + 1,
        },
        seed: 11,
        stops: None,
        inventory: None,
        polish: Some(PolishSpec {
            optimizer: OptimizerKind::Rtr,
            representatives,
            alternative_optimum_tolerance: 1e-3,
        }),
    }
}

fn config(request: GlobalSearchRequest) -> FitConfig {
    FitConfig {
        global_search: Some(Box::new(request)),
        ..FitConfig::default()
    }
}

fn policy(threads: usize) -> RuntimePolicy {
    RuntimePolicy {
        num_threads: Some(threads),
        ..RuntimePolicy::default()
    }
}

fn multistart(request: GlobalSearchRequest) -> FitResult {
    fit_with_optimizer(
        OptimizerKind::Multistart,
        &plan(),
        &population(),
        &policy(2),
        &config(request),
    )
    .unwrap()
}

/// A direct `rtr` fit from a point of the searched coordinates, every other coordinate at the
/// package's value.
fn direct_from(point: &[f64], coordinates: &[CoordinateBox]) -> FitResult {
    let (plan, population, runtime) = (plan(), population(), policy(2));
    let field = PopulationMetricField::new(
        &plan,
        &population,
        &runtime,
        ExperimentalMetricKind::ObservedLaplaceHessian,
        1e-4,
        0.0,
    )
    .unwrap();
    let mut full = field.coordinates().unwrap();
    let chart = field.chart_coordinates();
    for (coordinate, value) in coordinates.iter().zip(point) {
        let index = chart
            .iter()
            .position(|c| c.is_named_by(&coordinate.target))
            .unwrap();
        full[index] = *value;
    }
    let start = field.apply_coordinates(&full).unwrap();
    fit_with_optimizer(
        OptimizerKind::Rtr,
        &start,
        &population,
        &runtime,
        &FitConfig::default(),
    )
    .unwrap()
}

/// Every start is scored once, the package start among them; each local fit is the very fit a
/// direct `rtr` fit from its start gives, the selected one the result itself.
#[test]
fn each_local_fit_is_a_direct_fit_from_its_start() {
    let req = request(4, 5, 0.05);
    let fit = multistart(req.clone());
    let report = fit.global_search.as_deref().unwrap();
    assert_eq!(fit.optimizer, "multistart");
    assert_eq!(report.totals.evaluated, 5);
    assert_eq!(report.totals.by_origin.get("package_start"), Some(&1));
    assert_eq!(report.totals.by_origin.get("sobol_start"), Some(&4));
    assert!(report
        .convergence
        .starts_with("multistart scored each of its 5 starts once"));
    let polish = report.polish.as_ref().unwrap();
    assert_eq!(polish.fits.len(), 5);
    let selected = polish.selected.unwrap();
    for (i, polished) in polish.fits.iter().enumerate() {
        let direct = direct_from(&polished.representative.point, &req.coordinates);
        let mut reported = if i == selected {
            assert!(polished.result.is_none(), "the selected fit is the result");
            let mut reported = fit.clone();
            reported.global_search = None;
            reported.boundary_diagnostics.remove(0);
            reported
        } else {
            *polished.result.clone().unwrap()
        };
        reported.optimizer = direct.optimizer.clone();
        assert_eq!(reported, direct, "start {i}");
    }
}

/// With fewer local fits than starts, the fits are from the best starts by their cold score, in
/// that order.
#[test]
fn only_the_best_scored_starts_are_fitted() {
    let fit = multistart(request(6, 2, 0.05));
    let report = fit.global_search.as_deref().unwrap();
    let mut values: Vec<f64> = report
        .archive_rows
        .iter()
        .filter_map(|row| row.value())
        .collect();
    values.sort_by(f64::total_cmp);
    let polish = report.polish.as_ref().unwrap();
    assert_eq!(polish.fits.len(), 2);
    for (polished, value) in polish.fits.iter().zip(&values) {
        assert_eq!(polished.representative.value, *value);
    }
}

/// A start whose prior covariance fails the pivot floor cannot be scored: it is a failed
/// candidate, counted by reason, and no local fit starts from it.
#[test]
fn a_start_that_cannot_be_scored_is_counted_and_never_fitted() {
    let mut req = request(15, 16, 0.05);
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
            range: CoordinateRange::chart(-40.0, 0.0),
            scale: None,
        },
    ];
    let fit = multistart(req);
    let report = fit.global_search.as_deref().unwrap();
    let failed: usize = report.totals.failed.values().sum();
    assert!(failed > 0, "no start failed the pivot floor");
    assert_eq!(report.totals.finite + failed, report.totals.evaluated);
    let polish = report.polish.as_ref().unwrap();
    assert_eq!(polish.fits.len(), report.totals.finite);
    assert!(polish
        .fits
        .iter()
        .all(|polished| polished.representative.value.is_finite()));
}

/// Converged fits at one objective are one optimum within the declared radius and alternative
/// optima beyond it, never merged.
#[test]
fn the_declared_radius_decides_one_optimum_or_two() {
    let near = multistart(request(4, 5, 0.05));
    let polish = near
        .global_search
        .as_deref()
        .unwrap()
        .polish
        .clone()
        .unwrap();
    assert!(polish.alternative_optima.is_empty());
    assert!(
        !polish.same_optimum.is_empty(),
        "no two starts reached one optimum"
    );
    let tight = multistart(request(4, 5, 1e-300));
    let tight_polish = tight
        .global_search
        .as_deref()
        .unwrap()
        .polish
        .clone()
        .unwrap();
    assert!(tight_polish.same_optimum.is_empty());
    assert_eq!(tight_polish.alternative_optima, polish.same_optimum);
    assert!(near
        .boundary_diagnostics
        .iter()
        .all(|d| !d.contains("alternative_optimum")));
}

#[test]
fn the_result_does_not_depend_on_the_thread_count() {
    let run = |threads| {
        fit_with_optimizer(
            OptimizerKind::Multistart,
            &plan(),
            &population(),
            &policy(threads),
            &config(request(4, 3, 0.05)),
        )
        .unwrap()
    };
    let one = serde_json::to_string(&run(1)).unwrap();
    assert_eq!(one, serde_json::to_string(&run(4)).unwrap());
}

fn refusal(request: GlobalSearchRequest) -> String {
    fit_with_optimizer(
        OptimizerKind::Multistart,
        &plan(),
        &population(),
        &policy(1),
        &config(request),
    )
    .unwrap_err()
    .to_string()
}

#[test]
fn a_malformed_multistart_request_is_refused_by_name() {
    let mut req = request(4, 2, 0.05);
    req.budget.evaluations = 4;
    assert!(refusal(req).contains("its budget is 5 evaluations, got 4"));
    let mut req = request(4, 2, 0.05);
    req.inventory = Some(InventorySpec {
        cluster_radius: 0.1,
        value_quantile: 0.5,
    });
    assert!(refusal(req).contains("remove `inventory`"));
    let mut req = request(4, 2, 0.05);
    req.polish = None;
    assert!(refusal(req).contains("declare `polish`"));
    assert!(refusal(request(4, 6, 0.05)).contains("polish.representatives can be at most 5"));
    let mut req = request(0, 1, 0.05);
    if let SearchAlgorithm::Multistart(spec) = &mut req.algorithm {
        spec.include_package_start = false;
    }
    req.budget.evaluations = 0;
    let error = refusal(req);
    assert!(
        error.contains("budget must be positive") || error.contains("at least one start"),
        "{error}"
    );
    assert!(refusal(request(4, 2, 0.0)).contains("same_optimum_radius"));
    let mut req = request(4, 2, 0.05);
    req.stops = Some(SearchStops {
        sigma_tolerance: 1e-3,
        flat_window: 4,
        flat_resolution: 1e-3,
        max_consecutive_refusals: 2,
    });
    assert!(refusal(req).contains("remove `stops`"));
    // A multistart request is read by multistart alone.
    let error = fit_with_optimizer(
        OptimizerKind::CmaEs,
        &plan(),
        &population(),
        &policy(1),
        &config(request(4, 2, 0.05)),
    )
    .unwrap_err()
    .to_string();
    assert!(
        error.contains("declares the multistart algorithm"),
        "{error}"
    );
}

/// The reported polish is the lowest objective among those that returned, converged or not (#329):
/// a polish that met its stop test on a plateau is never preferred to a lower one that ran out of
/// iterations, and `selected` is the reported fit only where it met its own rule.
#[test]
fn the_lowest_polish_is_reported_whether_or_not_it_converged() {
    let request = request(8, 3, 1e-3);
    let polish = request.polish.clone().unwrap();
    let space = SearchSpace::analytic(vec!["log_CL".into()], vec![-1.0], vec![1.0], vec![0.0]);
    let (plateau, lower, other) = ([0.5], [-0.5], [0.9]);
    fn summary(fit: Option<(bool, f64)>, point: &[f64]) -> PolishSummary<'_> {
        PolishSummary {
            fit,
            point: Some(point),
        }
    }
    let fits = [
        summary(Some((true, 10262.0)), &plateau),
        summary(Some((false, 650.0)), &lower),
        PolishSummary {
            fit: None,
            point: None,
        },
    ];
    let selection = select_polished(&fits, &request, &polish, &space);
    assert_eq!(
        selection.reported,
        Some(1),
        "the lower unconverged polish is reported"
    );
    assert_eq!(selection.selected, None, "and it is reported unconverged");
    assert!(selection.alternative_optima.is_empty() && selection.same_optimum.is_empty());

    // Where the lowest fit converged it is both reported and selected, and a converged fit at
    // its objective elsewhere is an alternative optimum.
    let fits = [
        summary(Some((false, 900.0)), &plateau),
        summary(Some((true, 650.0)), &lower),
        summary(Some((true, 650.0 + 1e-4)), &other),
    ];
    let selection = select_polished(&fits, &request, &polish, &space);
    assert_eq!((selection.reported, selection.selected), (Some(1), Some(1)));
    assert_eq!(selection.alternative_optima, vec![2]);
}
