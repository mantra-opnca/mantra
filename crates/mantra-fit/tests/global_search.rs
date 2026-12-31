//! The population search core (issue #306) on analytic surfaces: each test fails under a
//! plausible wrong implementation the issue names.

use mantra_fit::global_search::*;
use mantra_types::math;

/// Himmelblau's function, failing (no value) where `fail` says so.
struct Surface {
    kind: &'static str,
    fail: fn(&[f64]) -> bool,
}

fn himmelblau(x: &[f64]) -> f64 {
    (x[0] * x[0] + x[1] - 11.0).powi(2) + (x[0] + x[1] * x[1] - 7.0).powi(2)
}

/// Rastrigin rotated by 30 degrees and shifted, so a coordinate-wise search pays for it.
fn rotated_rastrigin(x: &[f64]) -> f64 {
    let (c, s) = (math::cos(30f64.to_radians()), math::sin(30f64.to_radians()));
    let shifted = [x[0] - 0.7, x[1] + 0.3];
    let y = [
        c * shifted[0] - s * shifted[1],
        s * shifted[0] + c * shifted[1],
    ];
    20.0 + y
        .iter()
        .map(|v| v * v - 10.0 * math::cos(2.0 * std::f64::consts::PI * v))
        .sum::<f64>()
}

impl SearchObjective for Surface {
    fn evaluate(&self, point: &[f64]) -> Evaluation {
        let work = Work {
            evaluated: true,
            subject_evaluations: 1,
            mode_iterations: 0,
        };
        if (self.fail)(point) {
            return Evaluation {
                outcome: Outcome::Failed {
                    reason: FailureReason::EvaluationError,
                    detail: "the surface fails here".into(),
                    unconverged_blocks: Vec::new(),
                },
                work,
            };
        }
        let value = match self.kind {
            "himmelblau" => himmelblau(point),
            _ => rotated_rastrigin(point),
        };
        Evaluation {
            outcome: Outcome::Finite { value },
            work,
        }
    }

    fn name(&self) -> String {
        self.kind.into()
    }
}

fn never(_: &[f64]) -> bool {
    false
}

fn space() -> SearchSpace {
    SearchSpace::analytic(
        vec!["x".into(), "y".into()],
        vec![-5.0, -5.0],
        vec![5.0, 5.0],
        vec![0.0, 0.0],
    )
}

fn boxes() -> Vec<CoordinateBox> {
    ["x", "y"]
        .into_iter()
        .map(|label| CoordinateBox {
            target: CoordinateTarget::parameter(label),
            range: CoordinateRange::chart(-5.0, 5.0),
            scale: None,
        })
        .collect()
}

fn stops() -> SearchStops {
    SearchStops {
        sigma_tolerance: 1e-8,
        flat_window: 10,
        flat_resolution: 1e-10,
        max_consecutive_refusals: 3,
    }
}

fn request(algorithm: SearchAlgorithm, evaluations: usize) -> GlobalSearchRequest {
    GlobalSearchRequest {
        schema_version: GLOBAL_SEARCH_REQUEST_SCHEMA.into(),
        algorithm,
        coordinates: boxes(),
        held: HeldCoordinates::PackageValues,
        box_policy: BoxPolicy::Reflect,
        budget: SearchBudget { evaluations },
        seed: 20_261_026,
        stops: Some(stops()),
        inventory: Some(InventorySpec {
            cluster_radius: 0.5,
            value_quantile: 0.05,
        }),
        polish: None,
    }
}

fn cma(restarts: Restarts, injection: CmaInjection) -> SearchAlgorithm {
    SearchAlgorithm::CmaEs(CmaEsSpec {
        population: None,
        initial_step: 2.0,
        initial_mean: InitialMean::BoxDraw,
        constants: None,
        restarts,
        injection,
    })
}

fn seed(label: &str, x: f64, y: f64) -> SeedPoint {
    SeedPoint {
        provenance: SeedProvenance::Literal {
            label: label.into(),
        },
        values: vec![
            SeedValue {
                target: CoordinateTarget::parameter("x"),
                value: ScaledValue::Chart(x),
            },
            SeedValue {
                target: CoordinateTarget::parameter("y"),
                value: ScaledValue::Chart(y),
            },
        ],
    }
}

fn full_engineering() -> Engineering {
    Engineering {
        diversity_selection: Some(DiversitySelection {
            rule: DiversityRule::PrototypeProduct { temperature: 1.0 },
            sample: 8,
        }),
        random_immigrants: Some(RandomImmigrants {
            per_generation: 4,
            source: ImmigrantSource::Uniform,
        }),
        archive_reinsertion: Some(ArchiveReinsertion {
            copies: 2,
            every_generations: 5,
            on_regression: true,
            source: ArchiveSource::BestEver,
        }),
        seeded_injection: vec![SeedInjection {
            seed: seed("near (3, 2)", 2.9, 2.1),
            generations: vec![0, 3],
            copies: 2,
        }],
        centroid_injection: Some(CentroidInjection {
            per_generation: 2,
            temperature_range: [0.5, 2.0],
        }),
        hypermutation_on_duplicates: true,
        spread_adaptive_mutation: Some(SpreadAdaptiveMutation {
            after_budget_fraction: 0.5,
            multiplier: 1.0,
        }),
        pilot_runs: None,
        scale_profile: None,
    }
}

fn gage(engineering: Engineering) -> SearchAlgorithm {
    SearchAlgorithm::Gage(GageSpec {
        population: 40,
        elite_fraction: 0.1,
        max_parents: 12,
        archive_size: 5,
        initial_population: InitialPopulation::Uniform,
        include_package_start: true,
        crossover: Crossover::Uniform { split: 0.5 },
        mutation: Mutation::RandomReset {
            per_gene_probability: 0.1,
        },
        engineering,
    })
}

fn run(request: &GlobalSearchRequest, surface: &Surface, threads: usize) -> SearchOutcome {
    search(
        surface,
        &space(),
        request,
        SearchOptions {
            threads: Some(threads),
            record_steps: true,
        },
    )
    .unwrap()
}

const HIMMELBLAU: Surface = Surface {
    kind: "himmelblau",
    fail: never,
};

/// CMA-ES reaches one of Himmelblau's four minima and stops on a declared test.
#[test]
fn cma_es_reaches_a_himmelblau_minimum_and_stops_on_a_declared_test() {
    let outcome = run(
        &request(cma(Restarts::None, CmaInjection::default()), 4000),
        &HIMMELBLAU,
        1,
    );
    let report = &outcome.report;
    assert!(report.best.value < 1e-8, "{}", report.best.value);
    assert!(outcome.converged, "{:?}", report.stop);
    assert!(report.stop.is_declared_stop_test());
    assert!(report
        .convergence
        .contains("no gradient or stationarity test"));
}

/// gage with every population-management operator enters a minimum's basin (its crossover and
/// random-reset mutation find basins; refining one is a polish's job); every generation is the
/// declared size with every injection inside it, and every operator was counted.
#[test]
fn gage_charges_every_injection_inside_its_generation_and_counts_each_operator() {
    let mut req = request(gage(full_engineering()), 4000);
    req.stops.as_mut().unwrap().flat_window = 40;
    let outcome = run(&req, &HIMMELBLAU, 1);
    let report = &outcome.report;
    assert!(report.best.value < 0.5, "{}", report.best.value);
    for generation in &report.generations {
        // The last generation may be cut by the budget.
        if generation.generation + 1 < report.generations.len() {
            assert_eq!(generation.requested, 40, "{generation:?}");
        }
    }
    let operators: std::collections::BTreeSet<&str> = report
        .generations
        .iter()
        .flat_map(|g| g.operators.keys().map(String::as_str))
        .collect();
    for operator in [
        "diversity_sample",
        "immigrants",
        "reinsertion_periodic",
        "seeds",
        "centroids",
    ] {
        assert!(operators.contains(operator), "{operator}: {operators:?}");
    }
    for kind in [
        "package_start",
        "initial",
        "offspring",
        "immigrant",
        "archive_reinsertion",
        "seed",
        "centroid",
    ] {
        assert!(report.totals.by_origin.contains_key(kind), "{kind}");
    }
    assert!(report.totals.evaluated <= 4000);
}

/// The budget is the total over every restart: never renewed.
#[test]
fn ipop_restarts_share_one_budget() {
    let mut req = request(
        cma(Restarts::Ipop { max_restarts: 50 }, CmaInjection::default()),
        3000,
    );
    req.stops.as_mut().unwrap().flat_window = 5;
    req.stops.as_mut().unwrap().flat_resolution = 1e-3;
    let outcome = run(
        &req,
        &Surface {
            kind: "rastrigin",
            fail: never,
        },
        1,
    );
    let report = &outcome.report;
    assert!(report.run_stops.len() > 1, "{:?}", report.run_stops);
    assert!(report.totals.evaluated <= 3000);
    assert_eq!(report.stop, SearchStop::BudgetExhausted);
    assert!(!outcome.converged, "a budget stop is never converged");
    assert_eq!(report.totals.evaluated, 3000);
}

/// Results, archive and generations are bitwise the same on one and on four threads.
#[test]
fn a_search_is_bitwise_invariant_to_the_thread_count() {
    for algorithm in [
        gage(full_engineering()),
        cma(
            Restarts::Ipop { max_restarts: 2 },
            CmaInjection {
                archive_reinsertion: Some(CmaArchiveReinsertion {
                    every_generations: 3,
                    on_regression: true,
                }),
                seeded: Vec::new(),
                mean: true,
            },
        ),
    ] {
        let req = request(algorithm, 1500);
        let one = run(&req, &HIMMELBLAU, 1);
        let again = run(&req, &HIMMELBLAU, 1);
        let four = run(&req, &HIMMELBLAU, 4);
        let text = |o: &SearchOutcome| {
            format!(
                "{}\n{}",
                serde_json::to_string(&o.report).unwrap(),
                o.report.archive_ndjson().unwrap()
            )
        };
        assert_eq!(text(&one), text(&again));
        assert_eq!(text(&one), text(&four));
    }
}

/// A failed candidate ranks below every finite one, never enters a parent pool, a diversity
/// sample or the archive, and is counted by reason.
#[test]
fn failed_candidates_rank_last_and_never_breed() {
    let surface = Surface {
        kind: "himmelblau",
        fail: |x| x[0] > 1.0,
    };
    let outcome = run(&request(gage(full_engineering()), 2000), &surface, 1);
    let report = &outcome.report;
    let failed = report
        .totals
        .failed
        .get("evaluation_error")
        .copied()
        .unwrap_or(0);
    assert!(failed > 0);
    assert!(report.best.point[0] <= 1.0);
    let finite: std::collections::BTreeSet<u64> = report
        .archive_rows
        .iter()
        .filter(|c| c.value().is_some())
        .map(|c| c.id)
        .collect();
    for step in &report.steps {
        for key in ["pool", "remainder"] {
            if let Some(ids) = step.get(key).and_then(|v| v.as_array()) {
                for id in ids {
                    assert!(finite.contains(&id.as_u64().unwrap()), "{key}: {id}");
                }
            }
        }
        for entry in step["archive_in"].as_array().unwrap() {
            assert!(finite.contains(&entry["id"].as_u64().unwrap()));
        }
        // Without replacement.
        if let Some(picks) = step.get("diversity_picks").and_then(|v| v.as_array()) {
            let unique: std::collections::BTreeSet<u64> =
                picks.iter().map(|p| p.as_u64().unwrap()).collect();
            assert_eq!(unique.len(), picks.len());
        }
    }
    // Ranking: every finite before every failure.
    let order: Vec<&Candidate> = {
        let mut rows: Vec<&Candidate> = report.archive_rows.iter().collect();
        rows.sort_by(|a, b| rank_order(a, b));
        rows
    };
    let first_failure = order.iter().position(|c| c.value().is_none()).unwrap();
    assert!(order[first_failure..].iter().all(|c| c.value().is_none()));
}

/// Switching an operator off leaves every other operator's draws as they were: generation 1's
/// offspring (bred from the same generation 0) are the same, index for index.
#[test]
fn switching_off_an_operator_leaves_the_other_draws_alone() {
    let with = run(&request(gage(full_engineering()), 200), &HIMMELBLAU, 1);
    let mut without_centroids = full_engineering();
    without_centroids.centroid_injection = None;
    let without = run(&request(gage(without_centroids), 200), &HIMMELBLAU, 1);
    let offspring = |o: &SearchOutcome| -> Vec<Vec<f64>> {
        o.report
            .archive_rows
            .iter()
            .filter(|c| c.generation == 1 && c.origin == Origin::Offspring)
            .map(|c| c.point.clone())
            .collect()
    };
    let (a, b) = (offspring(&with), offspring(&without));
    assert_eq!(a.len() + 2, b.len(), "two centroids became two offspring");
    assert_eq!(a[..], b[..a.len()]);
}

/// The regression trigger fires (a generation's best worse than the best-ever) and is counted
/// apart from the periodic one.
#[test]
fn the_regression_trigger_fires_and_is_counted_apart() {
    let mut engineering = full_engineering();
    engineering.archive_reinsertion = Some(ArchiveReinsertion {
        copies: 1,
        every_generations: 0,
        on_regression: true,
        source: ArchiveSource::BestEver,
    });
    let outcome = run(
        &request(gage(engineering), 2000),
        &Surface {
            kind: "rastrigin",
            fail: never,
        },
        1,
    );
    let fired: f64 = outcome
        .report
        .generations
        .iter()
        .filter_map(|g| g.operators.get("reinsertion_regression"))
        .sum();
    assert!(fired > 0.0);
    assert!(outcome
        .report
        .generations
        .iter()
        .all(|g| !g.operators.contains_key("reinsertion_periodic")));
}

/// Hypermutation: `d` duplicate parents raise the rate to `1 - (1 - p)^(1 + d)`.
#[test]
fn duplicate_parents_raise_the_mutation_rate_by_the_declared_rule() {
    let outcome = run(&request(gage(full_engineering()), 2000), &HIMMELBLAU, 1);
    let mut seen = false;
    for step in &outcome.report.steps {
        let d = step["duplicates"].as_u64().unwrap_or(0) as i32;
        if d > 0 && step.get("rates").is_some() {
            let expected = 1.0 - (1.0 - 0.1f64).powi(1 + d);
            let rate = step["rates"][0].as_f64().unwrap();
            // The spread-adaptive boost is a second pass of its own, not this rate.
            assert_eq!(rate, expected);
            seen = true;
        }
    }
    assert!(seen, "reinsertion copies make duplicates");
}

/// A seed outside the box is refused, never clipped; one that misses a coordinate is refused.
#[test]
fn a_seed_outside_the_box_or_missing_a_coordinate_is_refused() {
    let mut engineering = full_engineering();
    engineering.seeded_injection[0].seed = seed("far", 9.0, 0.0);
    let error = search(
        &HIMMELBLAU,
        &space(),
        &request(gage(engineering), 200),
        SearchOptions::default(),
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("seed_outside_box"), "{error}");
    let mut engineering = full_engineering();
    engineering.seeded_injection[0].seed.values.pop();
    let error = search(
        &HIMMELBLAU,
        &space(),
        &request(gage(engineering), 200),
        SearchOptions::default(),
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("gives no value of y"), "{error}");
}

/// A far injected point enters the CMA-ES update renormalized, and the distribution stays sound.
#[test]
fn a_far_injected_point_is_renormalized_before_it_enters_the_update() {
    let injection = CmaInjection {
        archive_reinsertion: None,
        seeded: vec![SeedInjection {
            // A minimum of Himmelblau's, far from the mean in units of sigma.
            seed: seed("minimum", 3.584428, -1.848126),
            generations: vec![0, 1, 2],
            copies: 1,
        }],
        mean: false,
    };
    let mut req = request(cma(Restarts::None, injection), 600);
    if let SearchAlgorithm::CmaEs(spec) = &mut req.algorithm {
        spec.initial_step = 0.05;
        spec.initial_mean = InitialMean::PackageStart;
    }
    let outcome = run(&req, &HIMMELBLAU, 1);
    let renormalized: f64 = outcome
        .report
        .generations
        .iter()
        .filter_map(|g| g.operators.get("renormalized"))
        .sum();
    assert!(renormalized > 0.0);
    for step in &outcome.report.steps {
        let sigma = step["state_out"]["sigma"].as_f64().unwrap();
        assert!(sigma.is_finite() && sigma > 0.0);
    }
}

/// Too few finite candidates refuse the update and leave the state unchanged; enough refusals in
/// a row end the run by name.
#[test]
fn a_generation_with_too_few_finite_candidates_is_refused_by_name() {
    let surface = Surface {
        kind: "himmelblau",
        fail: |_| true,
    };
    let error = search(
        &surface,
        &space(),
        &request(cma(Restarts::None, CmaInjection::default()), 500),
        SearchOptions::default(),
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("evaluation_failure"), "{error}");
    let surface = Surface {
        kind: "himmelblau",
        fail: |x| x[0] > -4.0,
    };
    let outcome = run(
        &request(cma(Restarts::None, CmaInjection::default()), 500),
        &surface,
        1,
    );
    assert_eq!(
        outcome.report.stop,
        SearchStop::InsufficientFiniteCandidates
    );
    assert!(!outcome.converged);
    for step in outcome.report.steps.iter().filter(|s| s["refused"] == true) {
        assert_eq!(step["state_in"], step["state_out"]);
    }
}

/// The inventory finds more than one of Himmelblau's four basins (IPOP's restarts land in
/// different ones), best first.
#[test]
fn the_inventory_keeps_separate_basins_apart() {
    let mut req = request(
        cma(Restarts::Ipop { max_restarts: 6 }, CmaInjection::default()),
        6000,
    );
    req.stops.as_mut().unwrap().flat_window = 5;
    req.stops.as_mut().unwrap().flat_resolution = 1e-9;
    req.inventory = Some(InventorySpec {
        cluster_radius: 0.5,
        value_quantile: 0.05,
    });
    let outcome = run(&req, &HIMMELBLAU, 1);
    let basins = &outcome.report.inventory;
    assert!(basins.len() >= 2, "{basins:?}");
    for pair in basins.windows(2) {
        assert!(pair[0].representative.value <= pair[1].representative.value);
    }
}
