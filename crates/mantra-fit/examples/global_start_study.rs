//! The population searches' study (issue #306), smoke and full tiers.
//!
//! - Analytic surfaces with known minima: Himmelblau (four minima of value zero) and a rotated,
//!   shifted Rastrigin (one global minimum among many local ones), each searched by `cma_es` with
//!   IPOP restarts and by `gage` with every population-management operator, over seeded runs:
//!   how many of the known minima each run's basin inventory holds, and its best value.
//! - S3 of `validation/uncertainty_failure` (the exchange-symmetric flip-flop model), searched by
//!   both algorithms through `mantra-fit`'s catalog with an `rtr` polish of the two best basins:
//!   the fit reaches the reference minimum (391.4926), and both exchange twins are found and
//!   reported as alternative optima, never merged.
//! - Thread invariance: S3 searched on one and on four threads, bitwise.
//!
//! cargo run --release -p mantra-fit --example global_start_study -- --mode smoke

#[path = "../../support/evidence_provenance.rs"]
mod evidence_provenance;
#[path = "support/global_start_surfaces.rs"]
mod surfaces;

use std::path::{Path, PathBuf};
use std::time::Instant;

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_fit::global_search::*;
use mantra_fit::{fit_with_optimizer, FitConfig, FitResult, OptimizerKind};
use mantra_model::{load_model_package, RuntimePolicy};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use surfaces::{Surface, HIMMELBLAU_MINIMA};

const S3_MODEL: &str = "validation/uncertainty_failure/fixtures/symmetric_flip_flop.model.json";
const S3_EVENTS: &str = "validation/geometric_uncertainty/fixtures/population.events.json";
/// The S3 minimum `validation/uncertainty_failure` records (both exchange twins).
const S3_MINIMUM: f64 = 391.4926;

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn full_mode() -> bool {
    let args: Vec<String> = std::env::args().collect();
    match args
        .iter()
        .position(|arg| arg == "--mode")
        .and_then(|i| args.get(i + 1))
        .map(String::as_str)
    {
        Some("smoke") => false,
        Some("full") => true,
        other => panic!("--mode smoke|full is required, got {other:?}"),
    }
}

fn boxes(labels: &[String], range: CoordinateRange) -> Vec<CoordinateBox> {
    labels
        .iter()
        .map(|label| CoordinateBox {
            target: CoordinateTarget::parameter(label),
            range,
            scale: None,
        })
        .collect()
}

fn cma(population: Option<usize>, initial_step: f64, restarts: Restarts) -> SearchAlgorithm {
    SearchAlgorithm::CmaEs(CmaEsSpec {
        population,
        initial_step,
        initial_mean: InitialMean::BoxDraw,
        constants: None,
        restarts,
        injection: CmaInjection::default(),
    })
}

/// gage configured as the owner's prototype maps onto the request: `reprate` the elite share, a
/// diversity sample of ten times the elite (`stratm = 0.1`) culled back to the elite's size, the
/// prototype's fixed-fraction crossover, `unstag`, `fpg`, `recy` with `recyovr`, and `trythis`
/// at `r = 10^U(-0.3, 0.3)`.
fn gage(population: usize) -> SearchAlgorithm {
    let elite = (0.1 * population as f64).ceil() as usize;
    SearchAlgorithm::Gage(GageSpec {
        population,
        elite_fraction: 0.1,
        max_parents: elite,
        archive_size: 5,
        initial_population: InitialPopulation::Uniform,
        include_package_start: false,
        crossover: Crossover::FixedFraction { split: 0.5 },
        mutation: Mutation::RandomReset {
            per_gene_probability: 0.1,
        },
        engineering: Engineering {
            diversity_selection: Some(DiversitySelection {
                rule: DiversityRule::PrototypeProduct { temperature: 1.0 },
                sample: 10 * elite,
            }),
            random_immigrants: Some(RandomImmigrants {
                per_generation: population / 10,
                source: ImmigrantSource::Uniform,
            }),
            archive_reinsertion: Some(ArchiveReinsertion {
                copies: 2,
                every_generations: 5,
                on_regression: true,
                source: ArchiveSource::BestEver,
            }),
            seeded_injection: Vec::new(),
            centroid_injection: Some(CentroidInjection {
                per_generation: 2,
                temperature_range: [0.5, 2.0],
            }),
            hypermutation_on_duplicates: true,
            spread_adaptive_mutation: None,
            pilot_runs: None,
            scale_profile: None,
        },
    })
}

fn request(
    algorithm: SearchAlgorithm,
    coordinates: Vec<CoordinateBox>,
    evaluations: usize,
    seed: u64,
    inventory: InventorySpec,
) -> GlobalSearchRequest {
    GlobalSearchRequest {
        schema_version: GLOBAL_SEARCH_REQUEST_SCHEMA.into(),
        algorithm,
        coordinates,
        held: HeldCoordinates::PackageValues,
        box_policy: BoxPolicy::Reflect,
        budget: SearchBudget { evaluations },
        seed,
        stops: Some(SearchStops {
            sigma_tolerance: 1e-6,
            flat_window: 10,
            flat_resolution: 1e-8,
            max_consecutive_refusals: 3,
        }),
        inventory: Some(inventory),
        polish: None,
    }
}

/// The known minima a run's inventory holds: a basin representative within `radius` of one, at
/// a value within `tolerance` of zero.
fn minima_found(
    report: &GlobalSearchReport,
    minima: &[Vec<f64>],
    radius: f64,
    tolerance: f64,
) -> Vec<usize> {
    (0..minima.len())
        .filter(|&k| {
            report.inventory.iter().any(|basin| {
                let d = basin
                    .representative
                    .point
                    .iter()
                    .zip(&minima[k])
                    .map(|(a, b)| (a - b).powi(2))
                    .sum::<f64>()
                    .sqrt();
                d <= radius && basin.representative.value <= tolerance
            })
        })
        .collect()
}

fn analytic(full: bool) -> Value {
    let runs = if full { 20 } else { 4 };
    let mut surfaces = vec![
        (Surface::Himmelblau, 2_000),
        (Surface::RotatedRastrigin(2), 3_000),
    ];
    if full {
        surfaces.push((Surface::RotatedRastrigin(5), 20_000));
    }
    let mut rows = Vec::new();
    for (surface, budget) in surfaces {
        let space = surface.space();
        let minima: Vec<Vec<f64>> = match surface {
            Surface::Himmelblau => HIMMELBLAU_MINIMA.iter().map(|m| m.to_vec()).collect(),
            Surface::RotatedRastrigin(n) => vec![Surface::rastrigin_minimum(n)],
            _ => unreachable!(),
        };
        for (label, algorithm) in [
            (
                "cma_es_ipop",
                cma(None, 2.0, Restarts::Ipop { max_restarts: 8 }),
            ),
            ("gage_full_engineering", gage(40)),
        ] {
            let mut entries = Vec::new();
            for seed in 0..runs {
                let req = request(
                    algorithm.clone(),
                    boxes(&space.labels, CoordinateRange::chart(-5.0, 5.0)),
                    budget,
                    1_000 + seed as u64,
                    InventorySpec {
                        cluster_radius: 0.5,
                        value_quantile: 0.05,
                    },
                );
                let started = Instant::now();
                let outcome = search(
                    &surface,
                    &space,
                    &req,
                    SearchOptions {
                        threads: Some(1),
                        record_steps: false,
                    },
                )
                .unwrap();
                let report = &outcome.report;
                let found = minima_found(report, &minima, 0.25, 0.05);
                entries.push(json!({
                    "seed": req.seed,
                    "best": report.best.value,
                    "best_origin": report.best.origin,
                    "evaluated": report.totals.evaluated,
                    "stop": report.stop,
                    "runs": report.run_stops.len(),
                    "converged": outcome.converged,
                    "basins": report.inventory.len(),
                    "minima_found": found,
                    "wall_seconds": started.elapsed().as_secs_f64(),
                }));
            }
            let found: Vec<usize> = entries
                .iter()
                .map(|e| e["minima_found"].as_array().unwrap().len())
                .collect();
            rows.push(json!({
                "surface": surface.name(),
                "dimension": surface.dimension(),
                "algorithm": label,
                "budget": budget,
                "known_minima": minima.len(),
                "runs": entries,
                "mean_minima_found": found.iter().sum::<usize>() as f64 / found.len() as f64,
                "runs_finding_every_minimum": found.iter().filter(|&&k| k == minima.len()).count(),
                "runs_finding_the_global_minimum": entries
                    .iter()
                    .filter(|e| e["best"].as_f64().unwrap() <= 0.05)
                    .count(),
            }));
        }
    }
    Value::Array(rows)
}

fn s3() -> (mantra_model::ExecutableModelPlan, SegmentedPopulation) {
    let package = load_model_package(&std::fs::read(root().join(S3_MODEL)).unwrap())
        .unwrap()
        .package;
    let document = load_event_document(&std::fs::read(root().join(S3_EVENTS)).unwrap()).unwrap();
    (
        package.compile().unwrap(),
        compile_event_document(&document.document).unwrap(),
    )
}

/// The one random effect's variance.
fn s3_variance() -> CoordinateTarget {
    let (plan, _) = s3();
    plan.chart_coordinates(&[mantra_model::chart_coordinate::ChartBlock::Omega])[0]
        .target
        .clone()
}

fn s3_request(algorithm: SearchAlgorithm, evaluations: usize, polish: bool) -> GlobalSearchRequest {
    let mut req = request(
        algorithm,
        vec![
            CoordinateBox {
                target: CoordinateTarget::parameter("KA"),
                range: CoordinateRange::chart(-4.6, 1.6),
                scale: None,
            },
            CoordinateBox {
                target: CoordinateTarget::parameter("KE"),
                range: CoordinateRange::chart(-4.6, 1.6),
                scale: None,
            },
            CoordinateBox {
                target: CoordinateTarget::parameter("A"),
                range: CoordinateRange::chart_offset(-1.5, 1.5),
                scale: None,
            },
            // The residual scales and the variance too, so that candidates are ranked by the
            // objective the polish minimizes.
            CoordinateBox {
                target: CoordinateTarget::parameter("SIGMA_ADD"),
                range: CoordinateRange::chart_offset(-2.0, 2.0),
                scale: None,
            },
            CoordinateBox {
                target: CoordinateTarget::parameter("SIGMA_PROP"),
                range: CoordinateRange::chart_offset(-2.0, 2.0),
                scale: None,
            },
            CoordinateBox {
                target: s3_variance(),
                range: CoordinateRange::chart_offset(-2.0, 2.0),
                scale: None,
            },
        ],
        evaluations,
        20_261_026,
        InventorySpec {
            cluster_radius: 0.5,
            value_quantile: 0.1,
        },
    );
    req.stops = Some(SearchStops {
        sigma_tolerance: 1e-3,
        flat_window: 8,
        flat_resolution: 1e-3,
        max_consecutive_refusals: 3,
    });
    if polish {
        req.polish = Some(PolishSpec {
            optimizer: OptimizerKind::Rtr,
            representatives: 2,
            alternative_optimum_tolerance: 1e-3,
        });
    }
    req
}

/// Sobol' multistart in the S3 box: `starts` Sobol' points and the package start, each fitted by
/// `rtr`; two fits within the inventory's cluster radius are one optimum.
fn s3_multistart(starts: usize) -> GlobalSearchRequest {
    let mut request = s3_request(
        SearchAlgorithm::Multistart(MultistartSpec {
            starts,
            include_package_start: true,
            same_optimum_radius: 0.5,
        }),
        starts + 1,
        true,
    );
    request.stops = None;
    request.inventory = None;
    request.polish.as_mut().unwrap().representatives = starts + 1;
    request
}

fn fit(optimizer: OptimizerKind, request: GlobalSearchRequest, threads: usize) -> (FitResult, f64) {
    let (plan, population) = s3();
    let started = Instant::now();
    let fit = fit_with_optimizer(
        optimizer,
        &plan,
        &population,
        &RuntimePolicy {
            num_threads: Some(threads),
            ..RuntimePolicy::default()
        },
        &FitConfig {
            global_search: Some(Box::new(request)),
            ..FitConfig::default()
        },
    )
    .unwrap();
    (fit, started.elapsed().as_secs_f64())
}

fn parameter(fit: &FitResult, id: &str) -> f64 {
    fit.model
        .parameters
        .iter()
        .find(|p| p.id.0 == id)
        .unwrap()
        .value
}

fn s3_arms(full: bool) -> Value {
    let budget = if full { 1_200 } else { 400 };
    let mut arms = Vec::new();
    let multistart = s3_multistart(8);
    for (optimizer, request) in [
        (
            OptimizerKind::CmaEs,
            s3_request(
                cma(None, 1.0, Restarts::Ipop { max_restarts: 4 }),
                budget,
                true,
            ),
        ),
        (OptimizerKind::Gage, s3_request(gage(40), budget, true)),
        (OptimizerKind::Multistart, multistart),
    ] {
        let (fitted, wall) = fit(optimizer, request, 2);
        let report = fitted.global_search.as_deref().unwrap();
        let polish = report.polish.as_ref().unwrap();
        let polished: Vec<Value> = polish
            .fits
            .iter()
            .enumerate()
            .map(|(i, entry)| {
                let result = if Some(i) == polish.selected {
                    Some(&fitted)
                } else {
                    entry.result.as_deref()
                };
                json!({
                    "basin": entry.basin,
                    "representative_origin": entry.representative.origin,
                    "objective": result.map(|r| r.objective),
                    "converged": result.map(|r| r.converged),
                    "KA": result.map(|r| parameter(r, "KA")),
                    "KE": result.map(|r| parameter(r, "KE")),
                    "failure": entry.failure,
                })
            })
            .collect();
        let twins = {
            let orders: Vec<bool> = polished
                .iter()
                .filter(|p| p["converged"] == true)
                .filter_map(|p| Some(p["KA"].as_f64()? > p["KE"].as_f64()?))
                .collect();
            orders.contains(&true) && orders.contains(&false)
        };
        arms.push(json!({
            "optimizer": optimizer.name(),
            "evaluated": report.totals.evaluated,
            "subject_evaluations": report.totals.subject_evaluations,
            "search_best": report.best.value,
            "search_stop": report.stop,
            "basins": report.inventory.len(),
            "objective": fitted.objective,
            "converged": fitted.converged,
            "reaches_reference": (fitted.objective - S3_MINIMUM).abs() < 1e-3,
            "polished": polished,
            "alternative_optima": polish.alternative_optima.len(),
            "same_optimum": polish.same_optimum.len(),
            "both_twins": twins,
            "wall_seconds": wall,
        }));
    }
    Value::Array(arms)
}

/// The searches as estimators on their own (the owner's framing, issue #306): the same requests
/// with no polish. The result is the search's best candidate; nothing local runs on it.
fn s3_unpolished(full: bool) -> Value {
    let budget = if full { 1_200 } else { 400 };
    // The twin minima `validation/uncertainty_failure` records: (KA, KE) and its exchange.
    let twins = [[1.083_f64, 0.1025], [0.1025, 1.083]];
    let mut arms = Vec::new();
    for (optimizer, algorithm) in [
        (
            OptimizerKind::CmaEs,
            cma(None, 1.0, Restarts::Ipop { max_restarts: 4 }),
        ),
        (OptimizerKind::Gage, gage(40)),
    ] {
        let (fitted, wall) = fit(optimizer, s3_request(algorithm, budget, false), 2);
        let report = fitted.global_search.as_deref().unwrap();
        let (ka, ke) = (parameter(&fitted, "KA"), parameter(&fitted, "KE"));
        let nearest_twin_log_distance = twins
            .iter()
            .map(|t| {
                ((mantra_types::math::ln(ka / t[0])).powi(2)
                    + (mantra_types::math::ln(ke / t[1])).powi(2))
                .sqrt()
            })
            .fold(f64::INFINITY, f64::min);
        arms.push(json!({
            "optimizer": optimizer.name(),
            "evaluated": report.totals.evaluated,
            "objective": fitted.objective,
            "search_best": report.best.value,
            "gap_to_reference": fitted.objective - S3_MINIMUM,
            "stop": report.stop,
            "converged": fitted.converged,
            "local_iterations": fitted.iterations.len(),
            "KA": ka,
            "KE": ke,
            "nearest_twin_log_distance": nearest_twin_log_distance,
            "wall_seconds": wall,
        }));
    }
    Value::Array(arms)
}

fn digest(fit: &FitResult) -> String {
    let report = fit.global_search.as_deref().unwrap();
    let mut text = serde_json::to_string(fit).unwrap();
    text.push_str(&report.archive_ndjson().unwrap());
    format!("{:x}", Sha256::digest(text.as_bytes()))
}

fn thread_invariance() -> Value {
    let mut rows = Vec::new();
    for (optimizer, request) in [
        (
            OptimizerKind::CmaEs,
            s3_request(
                cma(None, 1.0, Restarts::Ipop { max_restarts: 2 }),
                120,
                false,
            ),
        ),
        (OptimizerKind::Gage, s3_request(gage(20), 120, false)),
        (OptimizerKind::Multistart, s3_multistart(4)),
    ] {
        let digests: Vec<String> = [1, 4]
            .into_iter()
            .map(|threads| digest(&fit(optimizer, request.clone(), threads).0))
            .collect();
        rows.push(json!({
            "optimizer": optimizer.name(),
            "threads": [1, 4],
            "identical": digests[0] == digests[1],
            "sha256": digests[0],
        }));
    }
    Value::Array(rows)
}

fn main() {
    let full = full_mode();
    let mode = if full { "full" } else { "smoke" };
    let mut report = json!({
        "mode": mode,
        "analytic": analytic(full),
        "s3": {
            "reference_objective": S3_MINIMUM,
            "arms": s3_arms(full),
            "unpolished": s3_unpolished(full),
        },
        "thread_invariance": thread_invariance(),
    });
    evidence_provenance::stamp(&mut report, &root());
    let directory = root().join("validation/global_start/reports");
    std::fs::create_dir_all(&directory).unwrap();
    let name = if full {
        "study.json"
    } else {
        "study_smoke.json"
    };
    std::fs::write(
        directory.join(name),
        serde_json::to_string_pretty(&report).unwrap() + "\n",
    )
    .unwrap();
    eprintln!("wrote validation/global_start/reports/{name}");
}
