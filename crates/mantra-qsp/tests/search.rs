//! Population searches of a QSP calibration (issue #329, `docs/qsp.md` "Searching, profiles and
//! local rank"): the likelihood objective through the existing searches unchanged, the residual
//! cost ranked by its own value and polished by its own trust region. Failed candidates stay in
//! the denominators with their reasons and are never polished; the result is thread-invariant.

use mantra_fit::global_search::{
    BoxPolicy, CoordinateBox, CoordinateRange, CoordinateTarget, GlobalSearchRequest,
    HeldCoordinates, MultistartSpec, PolishSpec, SearchAlgorithm, SearchBudget,
    GLOBAL_SEARCH_REQUEST_SCHEMA,
};
use mantra_fit::OptimizerKind;
use mantra_model::{load_model_package, ModelPackage, RuntimePolicy};
use mantra_qsp::fit::{fit, Outcome};
use mantra_qsp::{QspCalibrationRequest, QspFitResult, QspMeasurements, QspProtocol};

const EXAMPLE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../examples/models/qsp-ligand-receptor-signal"
);

fn read(name: &str) -> Vec<u8> {
    std::fs::read(format!("{EXAMPLE}/{name}")).unwrap()
}

fn package() -> ModelPackage {
    load_model_package(&read("model.json")).unwrap().package
}

fn protocol() -> QspProtocol {
    serde_json::from_slice(&read("protocol.json")).unwrap()
}

fn measurements() -> QspMeasurements {
    serde_json::from_slice(&read("measurements.json")).unwrap()
}

fn threads(n: usize) -> RuntimePolicy {
    RuntimePolicy {
        num_threads: Some(n),
        ..RuntimePolicy::default()
    }
}

const STARTS: usize = 12;

/// A multistart over the estimated rate constants, one chart unit either way of the package's
/// value, with `KSYN`'s box running far past any plausible synthesis rate: the starts with
/// the largest values cannot be solved and are failed candidates.
fn multistart(representatives: usize) -> GlobalSearchRequest {
    let offset = |label: &str| CoordinateBox {
        target: CoordinateTarget::parameter(label),
        range: CoordinateRange::chart_offset(-1.0, 1.0),
        scale: None,
    };
    let mut coordinates: Vec<CoordinateBox> = ["KON", "KOFF", "KINT", "KDEG", "KACT", "KS"]
        .into_iter()
        .map(offset)
        .collect();
    coordinates.push(CoordinateBox {
        target: CoordinateTarget::parameter("KSYN"),
        range: CoordinateRange::chart(-2.5, 60.0),
        scale: None,
    });
    GlobalSearchRequest {
        schema_version: GLOBAL_SEARCH_REQUEST_SCHEMA.into(),
        algorithm: SearchAlgorithm::Multistart(MultistartSpec {
            starts: STARTS,
            include_package_start: true,
            same_optimum_radius: 1e-3,
        }),
        coordinates,
        held: HeldCoordinates::PackageValues,
        box_policy: BoxPolicy::Reflect,
        budget: SearchBudget {
            evaluations: STARTS + 1,
        },
        seed: 329,
        stops: None,
        inventory: None,
        polish: Some(PolishSpec {
            optimizer: OptimizerKind::Rtr,
            representatives,
            alternative_optimum_tolerance: 1e-3,
        }),
    }
}

fn request(file: &str, representatives: usize) -> QspCalibrationRequest {
    let mut request: QspCalibrationRequest = serde_json::from_slice(&read(file)).unwrap();
    request.optimizer = "multistart".into();
    request.global_search = Some(multistart(representatives));
    request
}

fn estimate(result: &QspFitResult, id: &str) -> f64 {
    result
        .estimates
        .iter()
        .find(|e| e.parameter == id)
        .unwrap()
        .value
}

/// The residual cost's multistart: the starts that overflow are failed candidates counted by
/// reason, none is polished, and the reported polish fit reaches the local fit's optimum.
#[test]
fn a_residual_cost_search_keeps_its_failed_starts_and_polishes_only_scored_ones() {
    let result = fit(
        &package(),
        &protocol(),
        &measurements(),
        &request("request-wrc.json", 3),
        &threads(2),
    )
    .unwrap();
    assert_eq!(result.outcome, Outcome::Fitted);
    assert_eq!(result.header.optimizer, "multistart");
    let wrc = result.wrc.as_deref().unwrap();
    let search = wrc.search.as_deref().unwrap();
    let totals = &search.report.totals;
    assert_eq!(totals.requested, STARTS + 1);
    let failed: usize = totals.failed.values().sum();
    assert!(failed > 0, "{totals:?}");
    assert_eq!(totals.finite + failed, totals.evaluated);
    // Every polished start is a scored candidate, best-scored first.
    assert_eq!(search.polish.len(), 3, "{totals:?}");
    for pair in search.polish.windows(2) {
        assert!(pair[0].start_cost <= pair[1].start_cost);
    }
    for fit in &search.polish {
        assert!(fit.start_cost.is_finite());
    }
    assert!(wrc.converged, "{:?}", wrc.detail);
    let reported = search.reported.unwrap();
    assert_eq!(search.polish[reported].cost, result.total);
    // Each polish fit says why it stopped and what gradient it stopped at: the reported one's are
    // the result's own.
    for fit in search.polish.iter().filter(|fit| fit.failure.is_none()) {
        assert!(fit.reason.is_some() && fit.iterations.is_some(), "{fit:?}");
    }
    assert_eq!(search.polish[reported].reason, wrc.reason);
    assert_eq!(search.polish[reported].gradient_norm, wrc.gradient_norm);
    assert_eq!(
        search.polish[reported].iterations,
        Some(wrc.iterations.len())
    );

    let local = fit(
        &package(),
        &protocol(),
        &measurements(),
        &serde_json::from_slice(&read("request-wrc.json")).unwrap(),
        &threads(1),
    )
    .unwrap();
    let (a, b) = (result.total.unwrap(), local.total.unwrap());
    assert!((a - b).abs() <= 1e-6 * b.abs(), "{a} vs {b}");
    for id in ["KON", "KOFF", "KSYN", "KACT"] {
        let (x, y) = (estimate(&result, id), estimate(&local, id));
        assert!((x / y - 1.0).abs() < 1e-4, "{id}: {x} vs {y}");
    }
}

/// The likelihood objective takes the existing multistart unchanged: the wrapped fit carries the
/// search's report, failed starts included, and its one polish fit, from the best-scored start,
/// reaches the local fit's optimum.
/// Two polish fits: the best-scored start alone converges to another, higher optimum in this box.
#[test]
#[ignore = "heavy: run with just check-heavy"]
fn the_likelihood_objective_takes_the_existing_search() {
    let result = fit(
        &package(),
        &protocol(),
        &measurements(),
        &request("request.json", 2),
        &threads(2),
    )
    .unwrap();
    let wrapped = result.fit.as_deref().unwrap();
    assert_eq!(wrapped.optimizer, "multistart");
    let report = wrapped.global_search.as_deref().unwrap();
    let failed: usize = report.totals.failed.values().sum();
    assert!(failed > 0, "{:?}", report.totals);
    assert!(wrapped.converged, "{:?}", wrapped.boundary_diagnostics);
    let local = fit(
        &package(),
        &protocol(),
        &measurements(),
        &serde_json::from_slice(&read("request.json")).unwrap(),
        &threads(1),
    )
    .unwrap();
    let (a, b) = (result.total.unwrap(), local.total.unwrap());
    assert!((a - b).abs() <= 1e-6 * b.abs().max(1.0), "{a} vs {b}");
}

/// The residual cost's search is the same bytes at one, two and eight threads: its three polishes
/// run side by side, two workers sharing them at two threads and three at eight.
#[test]
fn a_residual_cost_search_is_thread_invariant() {
    let bytes = |n: usize| {
        serde_json::to_vec(
            &fit(
                &package(),
                &protocol(),
                &measurements(),
                &request("request-wrc.json", 3),
                &threads(n),
            )
            .unwrap(),
        )
        .unwrap()
    };
    let one = bytes(1);
    assert_eq!(one, bytes(2));
    assert_eq!(one, bytes(8));
}

/// A request whose optimizer disagrees with its search, or whose polish is an optimizer the cost
/// is not fitted by, is refused by name; a line-search polish runs (issue #329).
#[test]
fn a_disagreeing_optimizer_is_refused() {
    let mut disagreeing = request("request-wrc.json", 3);
    disagreeing.optimizer = "rtr".into();
    let error = fit(
        &package(),
        &protocol(),
        &measurements(),
        &disagreeing,
        &threads(1),
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("`multistart`"), "{error}");
    let polished_by = |optimizer: OptimizerKind| {
        let mut request = request("request-wrc.json", 3);
        request
            .global_search
            .as_mut()
            .unwrap()
            .polish
            .as_mut()
            .unwrap()
            .optimizer = optimizer;
        fit(
            &package(),
            &protocol(),
            &measurements(),
            &request,
            &threads(1),
        )
    };
    let error = polished_by(OptimizerKind::JointSimultaneous)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("line-search") && error.contains("`joint-simultaneous`"),
        "{error}"
    );
    let result = polished_by(OptimizerKind::Lbfgs).unwrap();
    let wrc = result.wrc.as_deref().unwrap();
    let search = wrc.search.as_deref().unwrap();
    let reported = search.reported.unwrap();
    assert!(search.polish.iter().all(|p| p.iterations.is_some()));
    assert!(!wrc.line_search_iterations.is_empty());
    assert!(wrc.iterations.is_empty());
    assert_eq!(search.polish[reported].reason, wrc.reason);
}

/// Issue #413: a search hands the conventional step to its `rtr` polish over one box, read at the
/// package's values. Only each polish's own start must lie inside it, never the package's point:
/// here `log_KON`'s package value lies below the box and every start inside it (the local
/// multistart of the Fujita study stopped on this before every polish).
#[test]
fn a_search_polishes_under_a_box_that_holds_its_starts_but_not_the_package_point() {
    let mut request = request("request-wrc.json", 2);
    let search = request.global_search.as_mut().unwrap();
    if let mantra_fit::global_search::SearchAlgorithm::Multistart(spec) = &mut search.algorithm {
        spec.include_package_start = false;
    }
    search.budget.evaluations = STARTS;
    let kon = search
        .coordinates
        .iter_mut()
        .find(|coordinate| coordinate.target == CoordinateTarget::parameter("KON"))
        .unwrap();
    kon.range = CoordinateRange::chart_offset(0.5, 1.0);
    request.trust_region_step =
        mantra_fit::TrustRegionStep::Conventional(mantra_fit::ConventionalTrustRegion {
            bounds: vec![CoordinateBox {
                target: CoordinateTarget::parameter("KON"),
                range: CoordinateRange::chart_offset(0.25, 2.0),
                scale: None,
            }],
            scales: Vec::new(),
        });
    let result = fit(
        &package(),
        &protocol(),
        &measurements(),
        &request,
        &threads(2),
    )
    .unwrap();
    assert_eq!(result.outcome, Outcome::Fitted);
    assert_eq!(
        result.header.optimizer,
        "multistart[trust_region=conventional]"
    );
    let search = result.wrc.as_deref().unwrap().search.as_deref().unwrap();
    assert_eq!(search.polish.len(), 2);
    for polish in &search.polish {
        assert!(polish.failure.is_none(), "{:?}", polish.failure);
    }
}

/// eSS (issue #418, experimental) over the same box: its local fit is the cost's own trust region
/// from the search's best point, its end scored cold as a candidate, and the polish from the best
/// candidate reaches the local fit's optimum, the same bytes at one and two threads. A local
/// optimizer the cost is not fitted by is refused by name.
#[test]
fn an_ess_search_runs_the_costs_own_local_fit_inside_it() {
    let ess = |optimizer: OptimizerKind| {
        let mut request = request("request-wrc.json", 1);
        request.optimizer = "ess".into();
        let search = request.global_search.as_mut().unwrap();
        search.algorithm = SearchAlgorithm::Ess(mantra_fit::global_search::EssSpec {
            refset_size: 3,
            diverse_points: 6,
            include_package_start: true,
            go_beyond: true,
            stagnation: 20,
            proximity: 1e-3,
            local: Some(mantra_fit::global_search::EssLocalSpec {
                optimizer,
                first_after: 0,
                every: 1,
                balance: 0.5,
                max_fits: 1,
                max_iterations: 60,
            }),
            cooperation: None,
        });
        search.budget.evaluations = 24;
        search.inventory = Some(mantra_fit::global_search::InventorySpec {
            cluster_radius: 0.5,
            value_quantile: 0.1,
        });
        request
    };
    let run = |n: usize| {
        fit(
            &package(),
            &protocol(),
            &measurements(),
            &ess(OptimizerKind::Rtr),
            &threads(n),
        )
        .unwrap()
    };
    let result = run(2);
    assert_eq!(result.outcome, Outcome::Fitted);
    assert_eq!(result.header.optimizer, "ess");
    let search = result.wrc.as_deref().unwrap().search.as_deref().unwrap();
    let locals = &search.report.local_searches;
    assert_eq!(locals.len(), 1, "{locals:?}");
    assert_eq!(locals[0].start_kind, "best_ever");
    assert_eq!(locals[0].optimizer, "rtr");
    let id = locals[0]
        .candidate
        .expect("the local fit's end is a candidate");
    let scored = search
        .report
        .archive_rows
        .iter()
        .find(|row| row.id == id)
        .unwrap();
    assert_eq!(
        Some(scored.point.as_slice()),
        locals[0].end.as_deref(),
        "the candidate is the fit's end point"
    );
    let local = fit(
        &package(),
        &protocol(),
        &measurements(),
        &serde_json::from_slice(&read("request-wrc.json")).unwrap(),
        &threads(1),
    )
    .unwrap();
    let (a, b) = (result.total.unwrap(), local.total.unwrap());
    assert!((a - b).abs() <= 1e-6 * b.abs(), "{a} vs {b}");
    assert_eq!(
        serde_json::to_vec(&result).unwrap(),
        serde_json::to_vec(&run(1)).unwrap()
    );
    let error = fit(
        &package(),
        &protocol(),
        &measurements(),
        &ess(OptimizerKind::JointSimultaneous),
        &threads(1),
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("`joint-simultaneous`"), "{error}");
}
