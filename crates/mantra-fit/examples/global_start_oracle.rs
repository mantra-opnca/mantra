//! The production side of the population search oracle (issue #306): runs `gage`, `cma_es` and
//! the experimental `ess` (issue #418) on analytic surfaces with every update recorded (its state in, the draws it consumed, the
//! candidates and their values, its state out) and writes them, with each search's archive, for
//! `validation/scripts/verify_global_start_oracle.py` to replay independently.
//!
//! cargo run --release -p mantra-fit --example global_start_oracle -- --mode smoke --output PATH

#[path = "support/global_start_surfaces.rs"]
mod surfaces;

use mantra_fit::global_search::*;
use serde_json::json;
use surfaces::Surface;

fn seed(label: &str, x: f64, y: f64) -> SeedPoint {
    SeedPoint {
        provenance: SeedProvenance::Literal {
            label: label.into(),
        },
        values: vec![
            SeedValue {
                target: CoordinateTarget::parameter("x0"),
                value: ScaledValue::Chart(x),
            },
            SeedValue {
                target: CoordinateTarget::parameter("x1"),
                value: ScaledValue::Chart(y),
            },
        ],
    }
}

fn request(
    algorithm: SearchAlgorithm,
    evaluations: usize,
    box_policy: BoxPolicy,
) -> GlobalSearchRequest {
    GlobalSearchRequest {
        schema_version: GLOBAL_SEARCH_REQUEST_SCHEMA.into(),
        algorithm,
        coordinates: ["x0", "x1"]
            .into_iter()
            .map(|label| CoordinateBox {
                target: CoordinateTarget::parameter(label),
                range: CoordinateRange::chart(-5.0, 5.0),
                scale: None,
            })
            .collect(),
        held: HeldCoordinates::PackageValues,
        box_policy,
        budget: SearchBudget { evaluations },
        seed: 20_261_026,
        stops: Some(SearchStops {
            sigma_tolerance: 1e-9,
            flat_window: 8,
            flat_resolution: 1e-12,
            max_consecutive_refusals: 3,
        }),
        inventory: Some(InventorySpec {
            cluster_radius: 0.5,
            value_quantile: 0.05,
        }),
        polish: None,
    }
}

/// An eSS request (issue #418): no stop tests, which eSS refuses, and a polish, which it requires
/// (`search` itself polishes nothing).
fn ess(
    refset_size: usize,
    go_beyond: bool,
    stagnation: usize,
    proximity: f64,
    evaluations: usize,
) -> GlobalSearchRequest {
    let mut request = request(
        SearchAlgorithm::Ess(EssSpec {
            refset_size,
            diverse_points: 5 * refset_size,
            include_package_start: true,
            go_beyond,
            stagnation,
            proximity,
            local: None,
            cooperation: None,
        }),
        evaluations,
        BoxPolicy::Reflect,
    );
    request.stops = None;
    request.polish = Some(PolishSpec {
        optimizer: mantra_fit::OptimizerKind::Rtr,
        representatives: 1,
        alternative_optimum_tolerance: 1e-6,
    });
    request
}

/// A cooperative search (issue #453): `base`, worker 0, beside workers of the reference set sizes
/// given.
fn cooperative(
    mut base: GlobalSearchRequest,
    others: &[usize],
    exchange_every: usize,
    threshold: f64,
    adapt_after_evaluations: Option<usize>,
) -> GlobalSearchRequest {
    if let SearchAlgorithm::Ess(spec) = &mut base.algorithm {
        spec.cooperation = Some(EssCooperation {
            other_workers: others
                .iter()
                .map(|&refset_size| EssWorkerSpec {
                    refset_size,
                    diverse_points: 5 * refset_size,
                    local_every: None,
                    balance: None,
                })
                .collect(),
            exchange_every,
            threshold,
            cooperative_stagnation: 2 * spec.stagnation,
            adapt_after_evaluations,
        });
    }
    base
}

fn gage(engineering: Engineering, initial_population: InitialPopulation) -> SearchAlgorithm {
    gage_with(
        engineering,
        initial_population,
        Crossover::FixedFraction { split: 0.4 },
    )
}

fn gage_with(
    engineering: Engineering,
    initial_population: InitialPopulation,
    crossover: Crossover,
) -> SearchAlgorithm {
    SearchAlgorithm::Gage(GageSpec {
        population: 30,
        elite_fraction: 0.1,
        max_parents: 10,
        archive_size: 4,
        initial_population,
        include_package_start: true,
        crossover,
        mutation: Mutation::RandomReset {
            per_gene_probability: 0.15,
        },
        engineering,
    })
}

fn full_engineering(rule: DiversityRule, immigrants: ImmigrantSource) -> Engineering {
    Engineering {
        diversity_selection: Some(DiversitySelection { rule, sample: 6 }),
        random_immigrants: Some(RandomImmigrants {
            per_generation: 3,
            source: immigrants,
        }),
        archive_reinsertion: Some(ArchiveReinsertion {
            copies: 2,
            every_generations: 4,
            on_regression: true,
            source: ArchiveSource::BestEver,
        }),
        seeded_injection: vec![SeedInjection {
            seed: seed("near (3, 2)", 2.9, 2.1),
            generations: vec![0, 2],
            copies: 2,
        }],
        centroid_injection: Some(CentroidInjection {
            per_generation: 2,
            temperature_range: [0.5, 4.0],
        }),
        hypermutation_on_duplicates: true,
        spread_adaptive_mutation: Some(SpreadAdaptiveMutation {
            after_budget_fraction: 0.3,
            multiplier: 1.0,
        }),
        pilot_runs: None,
        scale_profile: None,
    }
}

fn cma(population: Option<usize>, restarts: Restarts, injection: CmaInjection) -> SearchAlgorithm {
    SearchAlgorithm::CmaEs(CmaEsSpec {
        population,
        initial_step: 1.5,
        initial_mean: InitialMean::BoxDraw,
        constants: None,
        restarts,
        injection,
    })
}

fn main() {
    let mut mode = None;
    let mut output = None;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--mode" => mode = args.next(),
            "--output" => output = args.next(),
            _ => {}
        }
    }
    let full = match mode.as_deref() {
        Some("smoke") => false,
        Some("full") => true,
        other => panic!("--mode smoke|full is required, got {other:?}"),
    };
    let output = output.expect("--output PATH is required");
    let scale = if full { 4 } else { 1 };
    let sharing = DiversityRule::Sharing {
        temperature: 1.5,
        niche_radius: 1.0,
        alpha: 2.0,
    };
    let prototype = DiversityRule::PrototypeProduct { temperature: 1.0 };
    let mut pilot = full_engineering(sharing, ImmigrantSource::Sobol);
    pilot.pilot_runs = Some(PilotRuns {
        runs: 3,
        population: 20,
        generations: 3,
    });
    pilot.archive_reinsertion = Some(ArchiveReinsertion {
        copies: 3,
        every_generations: 3,
        on_regression: true,
        source: ArchiveSource::ArchiveTop,
    });
    let every_injection = CmaInjection {
        archive_reinsertion: Some(CmaArchiveReinsertion {
            every_generations: 3,
            on_regression: true,
        }),
        seeded: vec![SeedInjection {
            seed: seed("minimum", 3.584428, -1.848126),
            generations: vec![0, 1, 4],
            copies: 1,
        }],
        mean: true,
    };
    let cases: Vec<(&str, Surface, GlobalSearchRequest)> = vec![
        (
            "cma_es",
            Surface::Himmelblau,
            request(
                cma(None, Restarts::None, CmaInjection::default()),
                300 * scale,
                BoxPolicy::Reflect,
            ),
        ),
        (
            "cma_es_ipop_injection_resample",
            Surface::RotatedRastrigin(2),
            request(
                cma(Some(6), Restarts::Ipop { max_restarts: 4 }, every_injection),
                600 * scale,
                BoxPolicy::Resample { max_redraws: 2 },
            ),
        ),
        (
            "cma_es_half_failing",
            Surface::HimmelblauHalfFailing,
            request(
                cma(None, Restarts::None, CmaInjection::default()),
                200 * scale,
                BoxPolicy::Reflect,
            ),
        ),
        ("cma_es_refused", Surface::RightFailing, {
            let mut request = request(
                cma(None, Restarts::None, CmaInjection::default()),
                200 * scale,
                BoxPolicy::Reflect,
            );
            if let SearchAlgorithm::CmaEs(spec) = &mut request.algorithm {
                spec.initial_mean = InitialMean::PackageStart;
            }
            request.stops.as_mut().unwrap().max_consecutive_refusals = 50;
            request
        }),
        (
            "gage_prototype_uniform",
            Surface::Himmelblau,
            request(
                gage(
                    full_engineering(prototype, ImmigrantSource::Uniform),
                    InitialPopulation::Uniform,
                ),
                600 * scale,
                BoxPolicy::Reflect,
            ),
        ),
        (
            "gage_sharing_pilot_sobol",
            Surface::RotatedRastrigin(2),
            request(
                gage(pilot, InitialPopulation::Sobol),
                900 * scale,
                BoxPolicy::Reflect,
            ),
        ),
        (
            "gage_uniform_crossover",
            Surface::Himmelblau,
            request(
                gage_with(
                    full_engineering(prototype, ImmigrantSource::Uniform),
                    InitialPopulation::Uniform,
                    Crossover::Uniform { split: 0.4 },
                ),
                400 * scale,
                BoxPolicy::Reflect,
            ),
        ),
        (
            "gage_failures",
            Surface::HimmelblauHalfFailing,
            request(
                gage(
                    full_engineering(prototype, ImmigrantSource::Uniform),
                    InitialPopulation::Uniform,
                ),
                400 * scale,
                BoxPolicy::Reflect,
            ),
        ),
        (
            "gage_refused",
            Surface::MostlyFailing,
            request(
                gage(Engineering::default(), InitialPopulation::Uniform),
                300,
                BoxPolicy::Reflect,
            ),
        ),
        (
            "ess",
            Surface::Himmelblau,
            ess(6, true, 3, 1e-3, 300 * scale),
        ),
        (
            "ess_rastrigin_prune",
            Surface::RotatedRastrigin(2),
            ess(5, true, 2, 0.05, 400 * scale),
        ),
        (
            "ess_half_failing",
            Surface::HimmelblauHalfFailing,
            ess(4, true, 2, 1e-3, 300 * scale),
        ),
        (
            "ess_no_go_beyond",
            Surface::RotatedRastrigin(2),
            ess(3, false, 4, 1e-3, 200 * scale),
        ),
        (
            "ess_cooperative",
            Surface::RotatedRastrigin(2),
            cooperative(ess(5, true, 3, 1e-3, 1200 * scale), &[3, 7], 2, 0.5, None),
        ),
        (
            "ess_cooperative_adapting",
            Surface::RotatedRastrigin(2),
            cooperative(
                ess(3, true, 2, 0.02, 1200 * scale),
                &[7, 5, 9],
                1,
                0.1,
                Some(30),
            ),
        ),
        (
            "ess_cooperative_half_failing",
            Surface::HimmelblauHalfFailing,
            cooperative(ess(4, true, 2, 1e-3, 900 * scale), &[6], 2, 0.0, Some(80)),
        ),
    ];
    let mut records = Vec::new();
    for (name, surface, request) in cases {
        let outcome = search(
            &surface,
            &surface.space(),
            &request,
            SearchOptions {
                threads: Some(1),
                record_steps: true,
            },
        );
        let exchanges = outcome
            .as_ref()
            .map(|outcome| json!(outcome.report.exchanges))
            .unwrap_or_default();
        let mut record = match outcome {
            Ok(outcome) => json!({
                "name": name,
                "surface": surface.name(),
                "request": request,
                "stop": outcome.report.stop,
                "run_stops": outcome.report.run_stops,
                "converged": outcome.converged,
                "best": outcome.report.best,
                "totals": outcome.report.totals,
                "generations": outcome.report.generations,
                "inventory": outcome.report.inventory,
                "steps": outcome.report.steps,
                "archive": outcome.report.archive_rows,
            }),
            Err(error) => json!({"name": name, "error": error.to_string()}),
        };
        if name.starts_with("ess_cooperative") {
            record["exchanges"] = exchanges;
        }
        eprintln!(
            "{name}: {}",
            record.get("stop").unwrap_or(&json!(record["error"]))
        );
        records.push(record);
    }
    let report = json!({
        "mode": if full { "full" } else { "smoke" },
        "cases": records,
    });
    std::fs::write(&output, serde_json::to_vec(&report).unwrap()).unwrap();
}
