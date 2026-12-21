//! Enhanced scatter search (issue #418, experimental) on analytic surfaces and as a fit: each test
//! fails under a plausible wrong implementation of the piece it names.

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_fit::global_search::*;
use mantra_fit::{fit_with_optimizer, FitConfig, OptimizerKind};
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};

fn himmelblau(x: &[f64]) -> f64 {
    (x[0] * x[0] + x[1] - 11.0).powi(2) + (x[0] + x[1] * x[1] - 7.0).powi(2)
}

/// Himmelblau's function, failing (no value) in the half-plane `x > 4.5` when asked to.
struct Surface {
    fail_right: bool,
}

impl SearchObjective for Surface {
    fn evaluate(&self, point: &[f64]) -> Evaluation {
        let work = Work {
            evaluated: true,
            subject_evaluations: 1,
            mode_iterations: 0,
        };
        if self.fail_right && point[0] > 4.5 {
            return Evaluation {
                outcome: Outcome::Failed {
                    reason: FailureReason::EvaluationError,
                    detail: "the surface fails here".into(),
                    unconverged_blocks: Vec::new(),
                },
                work,
            };
        }
        Evaluation {
            outcome: Outcome::Finite {
                value: himmelblau(point),
            },
            work,
        }
    }

    fn name(&self) -> String {
        "himmelblau".into()
    }
}

/// A local solver that returns Himmelblau's minimum nearest its start, standing in for a fit.
struct NearestMinimum;

const MINIMA: [[f64; 2]; 4] = [
    [3.0, 2.0],
    [-2.805_118_086_952_745, 3.131_312_518_250_573],
    [-3.779_310_253_377_747, -3.283_185_991_286_17],
    [3.584_428_340_330_492, -1.848_126_526_964_404],
];

impl LocalSolver for NearestMinimum {
    fn solve(&self, start: &[f64]) -> LocalSolve {
        let nearest = MINIMA
            .iter()
            .min_by(|a, b| {
                let da = (a[0] - start[0]).powi(2) + (a[1] - start[1]).powi(2);
                let db = (b[0] - start[0]).powi(2) + (b[1] - start[1]).powi(2);
                da.total_cmp(&db)
            })
            .unwrap();
        LocalSolve {
            point: Some(nearest.to_vec()),
            objective: Some(himmelblau(nearest)),
            converged: true,
            iterations: 7,
            failure: None,
        }
    }

    fn name(&self) -> String {
        "nearest-minimum".into()
    }
}

fn spec(local: Option<EssLocalSpec>) -> EssSpec {
    EssSpec {
        refset_size: 4,
        diverse_points: 20,
        include_package_start: true,
        go_beyond: true,
        stagnation: 20,
        proximity: 1e-3,
        local,
    }
}

fn local_spec() -> EssLocalSpec {
    EssLocalSpec {
        optimizer: OptimizerKind::Rtr,
        first_after: 1,
        every: 2,
        balance: 0.5,
        max_fits: 3,
        max_iterations: 50,
    }
}

fn request(spec: EssSpec, evaluations: usize) -> GlobalSearchRequest {
    GlobalSearchRequest {
        schema_version: GLOBAL_SEARCH_REQUEST_SCHEMA.into(),
        algorithm: SearchAlgorithm::Ess(spec),
        coordinates: ["x", "y"]
            .into_iter()
            .map(|label| CoordinateBox {
                label: label.into(),
                range: CoordinateRange::Absolute([-5.0, 5.0]),
                scale: None,
            })
            .collect(),
        held: HeldCoordinates::PackageValues,
        box_policy: BoxPolicy::Reflect,
        budget: SearchBudget { evaluations },
        seed: 418,
        stops: None,
        inventory: Some(InventorySpec {
            cluster_radius: 0.5,
            value_quantile: 0.1,
        }),
        polish: Some(PolishSpec {
            optimizer: OptimizerKind::Rtr,
            representatives: 1,
            alternative_optimum_tolerance: 1e-6,
        }),
    }
}

fn space() -> SearchSpace {
    SearchSpace::analytic(
        vec!["x".into(), "y".into()],
        vec![-5.0, -5.0],
        vec![5.0, 5.0],
        vec![0.0, 0.0],
    )
}

fn run(
    surface: &Surface,
    request: &GlobalSearchRequest,
    threads: usize,
    local: Option<&dyn LocalSolver>,
) -> SearchOutcome {
    search_with_local(
        surface,
        &space(),
        request,
        SearchOptions {
            threads: Some(threads),
            record_steps: true,
        },
        local,
    )
    .unwrap()
}

fn f64s(value: &serde_json::Value) -> Vec<f64> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect()
}

/// The diverse points and the package start are scored first, then every iteration's first
/// generation is `b (b - 1)` children. Each child is recomputed here from its recorded refset,
/// parents and uniforms by the hyper-rectangle of Egea et al. (2009) as pyscat writes it; a sign
/// or rank-distance error moves it.
#[test]
fn every_child_lies_where_the_biased_hyper_rectangle_puts_it() {
    let surface = Surface { fail_right: false };
    let outcome = run(&surface, &request(spec(None), 200), 2, None);
    let report = &outcome.report;
    assert_eq!(report.algorithm, "ess");
    assert_eq!(report.generations[0].requested, 21);
    assert_eq!(report.totals.by_origin.get("diverse"), Some(&20));
    assert_eq!(report.totals.by_origin.get("package_start"), Some(&1));
    let combines: Vec<&serde_json::Value> = report
        .steps
        .iter()
        .filter(|step| step["phase"] == "combine")
        .collect();
    assert!(combines.len() >= 3, "{} iterations", combines.len());
    let mut checked = 0;
    for step in combines {
        let refset: Vec<(Vec<f64>, f64)> = step["refset"]
            .as_array()
            .unwrap()
            .iter()
            .map(|m| (f64s(&m["point"]), m["value"].as_f64().unwrap()))
            .collect();
        let b = refset.len();
        assert_eq!(b, 4);
        assert!(
            refset.windows(2).all(|pair| pair[0].1 <= pair[1].1),
            "sorted refset"
        );
        let children = step["children"].as_array().unwrap();
        assert_eq!(children.len(), b * (b - 1));
        for child in children {
            let (i, j) = (
                child["i"].as_u64().unwrap() as usize,
                child["j"].as_u64().unwrap() as usize,
            );
            let u = f64s(&child["u"]);
            let point = f64s(&child["point"]);
            for k in 0..2 {
                let (xi, xj) = (refset[i].0[k], refset[j].0[k]);
                let half = (xj - xi) / 2.0;
                let alpha = if i < j { 1.0 } else { -1.0 };
                let beta = ((i as f64 - j as f64).abs() - 1.0) / (b as f64 - 2.0);
                let lower = (xi - half * (1.0 + alpha * beta)).clamp(-5.0, 5.0);
                let upper = (xi + half * (1.0 - alpha * beta)).clamp(-5.0, 5.0);
                let expected = lower + (upper - lower) * u[k];
                assert!(
                    (point[k] - expected).abs() <= 1e-12 * (1.0 + expected.abs()),
                    "child of ({i}, {j}) coordinate {k}: {} against {expected}",
                    point[k]
                );
                checked += 1;
            }
        }
    }
    assert!(checked > 0);
}

/// A go-beyond point is drawn from the box between the improving child and the point `factor`
/// steps past it away from its parent, clipped to the search box; the factor doubles after every
/// second draw of a walk.
#[test]
fn a_go_beyond_point_continues_past_the_child_away_from_its_parent() {
    let surface = Surface { fail_right: false };
    let outcome = run(&surface, &request(spec(None), 400), 1, None);
    let walks: Vec<&serde_json::Value> = outcome
        .report
        .steps
        .iter()
        .filter(|step| step["phase"] == "go_beyond")
        .collect();
    assert!(!walks.is_empty(), "no child improved on its member");
    assert!(
        walks
            .iter()
            .any(|walk| walk["factor"].as_f64().unwrap() > 1.0),
        "no walk reached its second improvement"
    );
    for walk in walks {
        let (parent, child, u, point) = (
            f64s(&walk["parent"]),
            f64s(&walk["child"]),
            f64s(&walk["u"]),
            f64s(&walk["point"]),
        );
        let factor = walk["factor"].as_f64().unwrap();
        for k in 0..2 {
            let low = (child[k] - (parent[k] - child[k]) * factor).clamp(-5.0, 5.0);
            let high = child[k].clamp(-5.0, 5.0);
            let expected = low + (high - low) * u[k];
            assert!((point[k] - expected).abs() <= 1e-12 * (1.0 + expected.abs()));
        }
    }
    assert!(
        outcome
            .report
            .totals
            .by_origin
            .get("go_beyond")
            .copied()
            .unwrap_or(0)
            > 0
    );
}

/// The first local fit starts at the best point so far in iteration `first_after`; its end point
/// is scored cold, recorded with the archive id of that score, and becomes the best candidate.
#[test]
fn a_local_fit_starts_from_the_best_point_and_its_end_is_scored_cold() {
    let surface = Surface { fail_right: false };
    let outcome = run(
        &surface,
        &request(spec(Some(local_spec())), 300),
        2,
        Some(&NearestMinimum),
    );
    let report = &outcome.report;
    let first = &report.local_searches[0];
    assert_eq!(first.start_kind, "best_ever");
    assert_eq!(first.iteration, 1);
    assert_eq!(first.optimizer, "nearest-minimum");
    let id = first.candidate.expect("the end point was scored") as usize;
    let scored = &report.archive_rows[id];
    assert_eq!(scored.origin.kind(), "local_solution");
    assert_eq!(scored.point, first.end.clone().unwrap());
    assert!(report.local_searches.len() <= 3, "max_fits");
    assert!(report
        .local_searches
        .iter()
        .skip(1)
        .all(|search| search.start_kind == "best_child"));
    // Later local fits wait `every` iterations after the last one.
    for pair in report.local_searches.windows(2) {
        assert!(pair[1].iteration >= pair[0].iteration + 2);
    }
    assert!(report.best.value <= 1e-20, "{}", report.best.value);
}

/// A failed candidate never becomes a member, a child or a local start; it stays in the
/// generation's denominator. The search's budget is exactly its scored candidates.
#[test]
fn failed_candidates_stay_counted_and_never_join_the_reference_set() {
    let surface = Surface { fail_right: true };
    let outcome = run(&surface, &request(spec(None), 150), 2, None);
    let report = &outcome.report;
    assert_eq!(report.totals.evaluated, 150);
    assert!(report.totals.failed.values().sum::<usize>() > 0);
    for step in report
        .steps
        .iter()
        .filter(|step| step["phase"] == "combine")
    {
        for member in step["refset"].as_array().unwrap() {
            assert!(f64s(&member["point"])[0] <= 4.5);
            assert!(member["value"].as_f64().unwrap().is_finite());
        }
    }
    assert!(!outcome.converged, "an unpolished eSS ends on its budget");
}

/// The archive does not depend on the thread count.
#[test]
fn the_archive_is_thread_invariant() {
    let surface = Surface { fail_right: true };
    let req = request(spec(Some(local_spec())), 120);
    let one = run(&surface, &req, 1, Some(&NearestMinimum));
    let four = run(&surface, &req, 4, Some(&NearestMinimum));
    assert_eq!(
        one.report.archive_ndjson().unwrap(),
        four.report.archive_ndjson().unwrap()
    );
    assert_eq!(one.report.local_searches, four.report.local_searches);
}

/// A request that declares local fits where none can run, stop tests, too small a reference set
/// or no polish is refused by name.
#[test]
fn ess_requests_are_refused_by_name() {
    let surface = Surface { fail_right: false };
    let error = search_with_local(
        &surface,
        &space(),
        &request(spec(Some(local_spec())), 50),
        SearchOptions::default(),
        None,
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("no local fit can run here"), "{error}");
    let refuse = |request: GlobalSearchRequest, needle: &str| {
        let error = request.validate().unwrap_err().to_string();
        assert!(error.contains(needle), "{needle}: {error}");
    };
    let mut stops = request(spec(None), 50);
    stops.stops = Some(SearchStops {
        sigma_tolerance: 1e-8,
        flat_window: 3,
        flat_resolution: 0.0,
        max_consecutive_refusals: 1,
    });
    refuse(stops, "ess has no stop tests");
    let mut small = spec(None);
    small.refset_size = 2;
    refuse(request(small, 50), "refset_size must be at least 3");
    let mut few = spec(None);
    few.diverse_points = 2;
    refuse(request(few, 50), "fewer than its reference set");
    let mut stuck = spec(None);
    stuck.stagnation = 0;
    refuse(request(stuck, 50), "stagnation must be at least 1");
    let mut close = spec(None);
    close.proximity = 1.0;
    refuse(request(close, 50), "proximity must be in (0, 1)");
    let mut searching = local_spec();
    searching.optimizer = OptimizerKind::CmaEs;
    refuse(request(spec(Some(searching)), 50), "is a population search");
    let mut none = local_spec();
    none.max_fits = 0;
    refuse(request(spec(Some(none)), 50), "must be at least 1");
    let mut balance = local_spec();
    balance.balance = 1.5;
    refuse(
        request(spec(Some(balance)), 50),
        "balance must be in [0, 1]",
    );
    let mut unpolished = request(spec(None), 50);
    unpolished.polish = None;
    refuse(unpolished, "declare `inventory` and `polish`");
}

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

/// As a fit: `rtr` local fits inside the search, a polish of the best basin, the result named
/// `ess`, the same objective as a direct `rtr` fit from the package, and the same bits at one and
/// two threads.
#[test]
fn ess_as_a_fit_reaches_the_direct_fit_with_local_fits_inside() {
    let offset = |label: &str| CoordinateBox {
        label: label.into(),
        range: CoordinateRange::Offset([-0.5, 0.5]),
        scale: None,
    };
    let mut req = request(
        EssSpec {
            refset_size: 3,
            diverse_points: 4,
            include_package_start: true,
            go_beyond: true,
            stagnation: 20,
            proximity: 1e-3,
            local: Some(EssLocalSpec {
                optimizer: OptimizerKind::Rtr,
                first_after: 0,
                every: 1,
                balance: 0.5,
                max_fits: 1,
                max_iterations: 30,
            }),
        },
        40,
    );
    req.coordinates = vec![offset("log_CL"), offset("log_V")];
    let config = FitConfig {
        global_search: Some(Box::new(req)),
        ..FitConfig::default()
    };
    let fit = |threads: usize| {
        fit_with_optimizer(
            OptimizerKind::Ess,
            &plan(),
            &population(),
            &RuntimePolicy {
                num_threads: Some(threads),
                ..RuntimePolicy::default()
            },
            &config,
        )
        .unwrap()
    };
    let one = fit(1);
    let report = one.global_search.as_deref().unwrap();
    assert_eq!(one.optimizer, "ess");
    assert_eq!(report.local_searches.len(), 1);
    assert!(report.local_searches[0].converged);
    assert!(report.polish.as_ref().unwrap().selected.is_some());
    assert!(one.converged);
    let direct = fit_with_optimizer(
        OptimizerKind::Rtr,
        &plan(),
        &population(),
        &RuntimePolicy::default(),
        &FitConfig::default(),
    )
    .unwrap();
    assert!(
        (one.objective - direct.objective).abs() <= 1e-6 * (1.0 + direct.objective.abs()),
        "{} against {}",
        one.objective,
        direct.objective
    );
    let two = fit(2);
    assert_eq!(one.objective.to_bits(), two.objective.to_bits());
}
