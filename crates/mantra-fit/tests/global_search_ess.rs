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
        cooperation: None,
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
                target: CoordinateTarget::parameter(label),
                range: CoordinateRange::chart(-5.0, 5.0),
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
        target: CoordinateTarget::parameter(label),
        range: CoordinateRange::chart_offset(-0.5, 0.5),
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
            cooperation: None,
        },
        40,
    );
    req.coordinates = vec![offset("CL"), offset("V")];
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

fn worker(refset_size: usize, local: bool) -> EssWorkerSpec {
    EssWorkerSpec {
        refset_size,
        diverse_points: 12,
        local_every: local.then_some(3),
        balance: local.then_some(0.25),
    }
}

/// A cooperative search (issue #453): worker 0 is `spec(local)`, a set of four.
fn cooperative(local: bool, other_workers: Vec<EssWorkerSpec>, exchange_every: usize) -> EssSpec {
    EssSpec {
        cooperation: Some(EssCooperation {
            other_workers,
            exchange_every,
            threshold: 0.5,
            cooperative_stagnation: 40,
            adapt_after_evaluations: None,
        }),
        ..spec(local.then(local_spec))
    }
}

fn of_worker(report: &GlobalSearchReport, worker: usize) -> Vec<&Candidate> {
    report
        .archive_rows
        .iter()
        .filter(|row| row.worker == Some(worker))
        .collect()
}

/// Until an exchange, a worker's candidates are the same whatever searches beside it, and no two
/// workers draw the same points. Streams keyed by the search and not the worker, or by the shared
/// generation, fail this.
#[test]
fn a_worker_s_draws_do_not_depend_on_the_other_workers() {
    let surface = Surface { fail_right: false };
    let beside = |others: Vec<EssWorkerSpec>| {
        run(
            &surface,
            &request(cooperative(false, others, 1000), 400),
            2,
            None,
        )
        .report
    };
    let one = beside(vec![worker(3, false)]);
    let two = beside(vec![worker(7, false), worker(5, false)]);
    let (a, b) = (of_worker(&one, 0), of_worker(&two, 0));
    let shared = a.len().min(b.len());
    assert!(shared > 60, "{shared} candidates to compare");
    for (x, y) in a.iter().zip(&b) {
        assert_eq!((&x.point, &x.origin), (&y.point, &y.origin));
    }
    let first = of_worker(&two, 1);
    let second = of_worker(&two, 2);
    assert!(first
        .iter()
        .all(|x| second.iter().all(|y| x.point != y.point)));
    // The uniforms themselves: from different reference sets, shared streams would still give
    // different children.
    let uniforms = |worker: usize| -> Vec<Vec<f64>> {
        two.steps
            .iter()
            .filter(|step| step["phase"] == "combine" && step["worker"] == worker)
            .flat_map(|step| step["children"].as_array().unwrap())
            .map(|child| f64s(&child["u"]))
            .collect()
    };
    let drawn = [uniforms(0), uniforms(1), uniforms(2)];
    for (i, mine) in drawn.iter().enumerate() {
        assert!(!mine.is_empty());
        for other in &drawn[..i] {
            assert!(
                mine.iter().all(|u| !other.contains(u)),
                "worker {i} draws from another worker's streams"
            );
        }
    }
    assert_eq!(of_worker(&two, 0).len() + first.len() + second.len(), 400);
    assert!(two.exchanges.is_empty());
}

/// [`NearestMinimum`], slower the farther left it starts, so workers finish out of index order.
struct UnevenMinimum;

impl LocalSolver for UnevenMinimum {
    fn solve(&self, start: &[f64]) -> LocalSolve {
        std::thread::sleep(std::time::Duration::from_millis(
            (5.0 - start[0]) as u64 * 3,
        ));
        NearestMinimum.solve(start)
    }

    fn name(&self) -> String {
        NearestMinimum.name()
    }
}

/// The archive, the local fits and the exchanges are the same bytes at 1, 2 and 8 threads, with
/// workers whose local fits end out of order and with failing candidates.
#[test]
fn a_cooperative_search_is_thread_invariant() {
    let surface = Surface { fail_right: true };
    let mut search = cooperative(true, vec![worker(3, true), worker(6, true)], 2);
    search.cooperation.as_mut().unwrap().adapt_after_evaluations = Some(40);
    let req = request(search, 700);
    let bytes = |threads| {
        let report = run(&surface, &req, threads, Some(&UnevenMinimum)).report;
        assert!(report.exchanges.len() >= 3, "{}", report.exchanges.len());
        assert!(report.totals.failed.values().sum::<usize>() > 0);
        for worker in 0..3 {
            let fits = report
                .local_searches
                .iter()
                .filter(|fit| fit.worker == Some(worker));
            assert!((1..=3).contains(&fits.count()), "max_fits holds per worker");
        }
        (
            report.archive_ndjson().unwrap(),
            serde_json::to_vec(&report).unwrap(),
        )
    };
    let one = bytes(1);
    assert!(one == bytes(2), "two threads moved the search");
    assert!(one == bytes(8), "eight threads moved the search");
}

/// Offers are held to the best known solution in worker order, a solution is given to the workers
/// without a lower one, and it is then the best member of each one's next reference set. The
/// threshold halves only where lower offers all fell short.
#[test]
fn an_exchange_spreads_the_best_known_solution_in_worker_order() {
    let surface = Surface { fail_right: false };
    let req = request(
        cooperative(false, vec![worker(3, false), worker(6, false)], 2),
        900,
    );
    let report = run(&surface, &req, 2, None).report;
    // No worker goes on past an exchange before every other has reached it.
    let mut period = 0;
    for step in &report.steps {
        let reached = step["iteration"].as_u64().unwrap() / 2;
        assert!(reached >= period, "a worker did not wait at an exchange");
        period = reached;
    }
    let mut known: Option<f64> = None;
    let mut threshold = 0.5;
    let (mut received, mut halved) = (0, 0);
    for exchange in &report.exchanges {
        assert_eq!(exchange.iteration, 2 * exchange.exchange);
        assert_eq!(exchange.threshold, threshold);
        let workers: Vec<usize> = exchange.offers.iter().map(|offer| offer.worker).collect();
        assert_eq!(workers, [0, 1, 2]);
        let mut spread = None;
        let mut short = false;
        for offer in &exchange.offers {
            let expected = match known {
                Some(best) if offer.value >= best => OfferOutcome::NoImprovement,
                Some(best) if best - offer.value <= threshold => {
                    short = true;
                    OfferOutcome::BelowThreshold
                }
                _ => {
                    known = Some(offer.value);
                    spread = Some(offer);
                    OfferOutcome::Accepted
                }
            };
            assert_eq!(offer.outcome, expected);
        }
        if short && spread.is_none() {
            threshold /= 2.0;
            halved += 1;
        }
        let Some(spread) = spread else {
            assert!(exchange.received_by.is_empty());
            continue;
        };
        let without_a_lower_one: Vec<usize> = exchange
            .offers
            .iter()
            .filter(|offer| offer.worker != spread.worker && offer.value > spread.value)
            .map(|offer| offer.worker)
            .collect();
        assert_eq!(exchange.received_by, without_a_lower_one);
        for &worker in &exchange.received_by {
            let next = report.steps.iter().find(|step| {
                step["phase"] == "combine"
                    && step["worker"] == worker
                    && step["iteration"] == exchange.iteration
            });
            // The budget may end the search before the receiver's next iteration.
            let Some(next) = next else { continue };
            assert_eq!(f64s(&next["refset"][0]["point"]), spread.point);
            received += 1;
        }
    }
    assert!(received >= 2, "{received} received solutions checked");
    assert!(halved >= 1, "the threshold never halved");
}

/// A worker that received solutions and has gone long without an accepted offer takes the
/// highest-scoring worker's settings: its next reference set has that worker's size. Without
/// `adapt_after_evaluations` no worker's settings change.
#[test]
fn a_worker_that_only_receives_takes_the_leading_worker_s_settings() {
    let surface = Surface { fail_right: false };
    let mut search = cooperative(false, vec![worker(3, false), worker(6, false)], 1);
    let fixed = run(&surface, &request(search.clone(), 700), 2, None).report;
    assert!(fixed.exchanges.iter().all(|e| e.reconfigured.is_empty()));
    search.cooperation.as_mut().unwrap().adapt_after_evaluations = Some(20);
    let report = run(&surface, &request(search, 700), 2, None).report;
    let mut score = [(0usize, 0usize); 3];
    let mut checked = 0;
    for exchange in &report.exchanges {
        for offer in &exchange.offers {
            if offer.outcome == OfferOutcome::Accepted {
                score[offer.worker].0 += 1;
                score[offer.worker].1 = exchange.exchange;
            }
        }
        let top = (0..3)
            .min_by_key(|&w| (std::cmp::Reverse(score[w].0 * score[w].1), w))
            .unwrap();
        for change in &exchange.reconfigured {
            assert_eq!(change.from, top);
            assert_ne!(change.worker, top);
            let next = report.steps.iter().find(|step| {
                step["phase"] == "combine"
                    && step["worker"] == change.worker
                    && step["iteration"] == exchange.iteration
            });
            let Some(next) = next else { continue };
            assert_eq!(next["refset"].as_array().unwrap().len(), change.refset_size);
            checked += 1;
        }
    }
    assert!(checked >= 1, "no worker was reconfigured");
}

/// Each malformed cooperation is refused by name.
#[test]
fn cooperative_requests_are_refused_by_name() {
    let refuse = |change: &dyn Fn(&mut EssCooperation), needle: &str| {
        let mut search = cooperative(true, vec![worker(3, true)], 2);
        change(search.cooperation.as_mut().unwrap());
        let error = request(search, 100).validate().unwrap_err().to_string();
        assert!(error.contains(needle), "{needle}: {error}");
    };
    refuse(&|c| c.other_workers.clear(), "declares no other worker");
    refuse(
        &|c| c.exchange_every = 0,
        "exchange_every must be at least 1",
    );
    refuse(&|c| c.threshold = f64::NAN, "threshold must be finite");
    refuse(&|c| c.cooperative_stagnation = 1, "is below stagnation");
    refuse(
        &|c| c.adapt_after_evaluations = Some(0),
        "adapt_after_evaluations must be at least 1",
    );
    refuse(
        &|c| c.other_workers[0].balance = None,
        "must declare local_every and balance",
    );
    refuse(
        &|c| c.other_workers[0].refset_size = 2,
        "refset_size must be at least 3",
    );
    refuse(
        &|c| c.other_workers.push(worker(3, true)),
        "workers 1 and 2 have the same settings",
    );
    refuse(
        &|c| c.other_workers[0].diverse_points = 90,
        "before their first iteration",
    );
}

/// As a fit, with real local fits side by side: the direct fit's optimum, the same bytes at one
/// and four threads.
#[test]
fn a_cooperative_search_as_a_fit_reaches_the_direct_fit() {
    let offset = |label: &str| CoordinateBox {
        target: CoordinateTarget::parameter(label),
        range: CoordinateRange::chart_offset(-0.5, 0.5),
        scale: None,
    };
    let mut search = cooperative(true, vec![worker(4, true)], 1);
    search.refset_size = 3;
    search.diverse_points = 4;
    let local = search.local.as_mut().unwrap();
    (local.first_after, local.max_fits, local.max_iterations) = (0, 1, 30);
    search.cooperation.as_mut().unwrap().other_workers[0].diverse_points = 4;
    let mut req = request(search, 60);
    req.coordinates = vec![offset("CL"), offset("V")];
    let (plan, population) = (plan(), population());
    let fit = |threads| {
        let config = FitConfig {
            global_search: Some(Box::new(req.clone())),
            ..FitConfig::default()
        };
        let policy = RuntimePolicy {
            num_threads: Some(threads),
            ..RuntimePolicy::default()
        };
        fit_with_optimizer(OptimizerKind::Ess, &plan, &population, &policy, &config).unwrap()
    };
    let result = fit(4);
    let report = result.global_search.as_deref().unwrap();
    assert_eq!(report.local_searches.len(), 2, "one local fit a worker");
    assert!(!report.exchanges.is_empty());
    assert!(result.converged);
    let direct = fit_with_optimizer(
        OptimizerKind::Rtr,
        &plan,
        &population,
        &RuntimePolicy::default(),
        &FitConfig::default(),
    )
    .unwrap();
    assert!(
        (result.objective - direct.objective).abs() < 1e-4,
        "{} against {}",
        result.objective,
        direct.objective
    );
    let one = fit(1);
    assert_eq!(result.objective.to_bits(), one.objective.to_bits());
    assert_eq!(
        serde_json::to_vec(report).unwrap(),
        serde_json::to_vec(one.global_search.as_deref().unwrap()).unwrap()
    );
}
