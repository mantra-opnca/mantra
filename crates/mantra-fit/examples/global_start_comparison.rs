//! The preregistered comparison of the population searches (issue #306,
//! `validation/global_start/PROTOCOL.md`): every arm of `protocol.json` on every comparison
//! fixture's starts, each run's work counted by the engine's telemetry (conditional-objective
//! calls) and its outcome against the fixture's reference minimum; the GE ablation, the
//! seed-quality test and stage 6's scale-profiling ablation.
//!
//! cargo run --release -p mantra-fit --example global_start_comparison -- --phase calibrate
//! cargo run --release -p mantra-fit --example global_start_comparison -- --phase held_out
//! cargo run --release -p mantra-fit --example global_start_comparison -- --phase ablation
//! cargo run --release -p mantra-fit --example global_start_comparison -- --phase seed_quality
//! cargo run --release -p mantra-fit --example global_start_comparison -- --phase stage_6
//!
//! `--fixture NAME` restricts a phase to one fixture; `--threads N` (default 14) is runtime policy;
//! `--limit N` caps every start set at N starts and writes under a `_limited` name, for trying the
//! harness only (the recipe never passes it).
//! A phase appends its runs, one JSON object per line, to `validation/global_start/reports/
//! comparison_<phase>.jsonl` (rewritten per phase); the calibration phase also writes the budgets,
//! `reports/comparison_calibration.json`, which every later phase reads.

#[path = "../../support/evidence_provenance.rs"]
mod evidence_provenance;

use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_engine::rng::KeyedRng;
use mantra_engine::sobol::ScrambledSobol;
use mantra_engine::telemetry;
use mantra_fit::geometric_uncertainty::{ExperimentalMetricKind, PopulationMetricField};
use mantra_fit::global_search::*;
use mantra_fit::{fit_with_optimizer, FitConfig, FitResult, OptimizerKind, SaddleAuditRequest};
use mantra_model::chart_coordinate::{labels_of, ChartBlock, ChartCoordinate, ChartLaw};
use mantra_model::{load_model_package, ExecutableModelPlan, ModelPackage, RuntimePolicy};
use mantra_types::math;
use serde_json::{json, Value};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

struct Args {
    phase: String,
    fixture: Option<String>,
    threads: usize,
    limit: Option<usize>,
}

fn args() -> Args {
    let mut phase = None;
    let mut fixture = None;
    let mut threads = 14;
    let mut limit = None;
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--phase" => phase = it.next(),
            "--fixture" => fixture = it.next(),
            "--threads" => threads = it.next().and_then(|t| t.parse().ok()).unwrap_or(14),
            "--limit" => limit = it.next().and_then(|t| t.parse().ok()),
            _ => {}
        }
    }
    Args {
        phase: phase.expect(
            "--phase prover|pilot|calibrate|held_out|wide_calibrate|wide_held_out|ablation|seed_quality|stage_6 is required",
        ),
        fixture,
        threads,
        limit,
    }
}

/// A comparison fixture: its plan at the truth, population, chart coordinates and the box centre.
struct Fixture {
    name: String,
    package: ModelPackage,
    population: SegmentedPopulation,
    chart: Vec<ChartCoordinate>,
    /// The truth's full chart coordinates: the box centre.
    centre: Vec<f64>,
    /// The reference minimum over the reference set's fits, and each fit's record.
    reference: f64,
    references: Vec<Value>,
}

fn sha256(path: &Path) -> String {
    use sha2::{Digest, Sha256};
    format!("{:x}", Sha256::digest(std::fs::read(path).unwrap()))
}

fn load_package(path: &str) -> ModelPackage {
    load_model_package(&std::fs::read(root().join(path)).unwrap())
        .unwrap()
        .package
}

fn load_population(path: &str) -> SegmentedPopulation {
    let document = load_event_document(&std::fs::read(root().join(path)).unwrap()).unwrap();
    compile_event_document(&document.document).unwrap()
}

fn with_values(package: &ModelPackage, values: &BTreeMap<String, f64>) -> ModelPackage {
    let mut package = package.clone();
    for parameter in &mut package.scientific_model.parameters {
        if let Some(value) = values.get(&parameter.id.0) {
            parameter.value = *value;
        }
    }
    package
}

fn natural(value: &Value) -> BTreeMap<String, f64> {
    value
        .as_object()
        .map(|map| {
            map.iter()
                .filter_map(|(k, v)| Some((k.clone(), v.as_f64()?)))
                .collect()
        })
        .unwrap_or_default()
}

fn policy(threads: usize) -> RuntimePolicy {
    RuntimePolicy {
        num_threads: Some(threads),
        ..RuntimePolicy::default()
    }
}

fn field<'a>(
    plan: &'a ExecutableModelPlan,
    population: &'a SegmentedPopulation,
    policy: &'a RuntimePolicy,
) -> PopulationMetricField<'a> {
    PopulationMetricField::new(
        plan,
        population,
        policy,
        ExperimentalMetricKind::ObservedLaplaceHessian,
        1e-4,
        0.0,
    )
    .unwrap()
}

/// The plan at full chart coordinates `coordinates`.
fn plan_at(fixture: &Fixture, coordinates: &[f64], runtime: &RuntimePolicy) -> ExecutableModelPlan {
    let base = fixture.package.compile().unwrap();
    field(&base, &fixture.population, runtime)
        .apply_coordinates(coordinates)
        .unwrap()
}

fn coordinates_of(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    runtime: &RuntimePolicy,
) -> (Vec<ChartCoordinate>, Vec<f64>) {
    let f = field(plan, population, runtime);
    (f.chart_coordinates(), f.coordinates().unwrap())
}

fn rtr(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    runtime: &RuntimePolicy,
    iterations: usize,
) -> mantra_types::Result<FitResult> {
    fit_with_optimizer(
        OptimizerKind::Rtr,
        plan,
        population,
        runtime,
        &FitConfig {
            max_iterations: iterations,
            ..FitConfig::default()
        },
    )
}

/// The `(k, V)` fixture of stage 6: built here, deterministically.
fn kv_fixture() -> (ModelPackage, SegmentedPopulation) {
    let package = json!({
      "schema_version": "mantra.model-package/v1alpha5",
      "scientific_model": {
        "id": "one_compartment_k_v",
        "parameters": [
          {"id": "K", "value": 0.2, "unit": {"symbol": "1/h"}, "domain": "positive", "role": "structural"},
          {"id": "V", "value": 20.0, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
          {"id": "PROP", "value": 0.1, "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"}
        ],
        "random_effects": [{"id": "IIV", "effects": ["ETA_K"], "covariance": [[0.09]]}],
        "individual_parameters": [
          {"id": "K_i", "unit": {"symbol": "1/h"}, "expression": {"op": "multiply", "args": [{"op": "fixed", "id": "K"}, {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_K"}}]}},
          {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "fixed", "id": "V"}}
        ],
        "components": [{"kind": "generic_ode", "id": "PK", "compartments": ["A"],
                        "derivatives": [{"op": "negate", "arg": {"op": "multiply", "args": [{"op": "individual", "id": "K_i"}, {"op": "state", "id": "A"}]}}],
                        "dosing": {"mode": "direct", "dose_compartment": "A"}}],
        "interface": {"inputs": [], "outputs": [{"id": "CONC", "expression": {"op": "divide", "numerator": {"op": "state", "id": "A"}, "denominator": {"op": "individual", "id": "V_i"}}}]},
        "endpoints": [{"id": "DV", "component": "PK", "prediction": {"output": {"id": "CONC"}}, "likelihood": {"kind": "proportional_normal", "sigma_prop": "PROP"}}]
      },
      "data_bindings": [], "capability_requirements": ["pk.generic_ode"], "extensions": {}
    });
    let mut records = Vec::new();
    let mut row = 0usize;
    for subject in 0..24 {
        let mut rng = KeyedRng::new(
            306,
            Some("global_start/kv"),
            0,
            &subject.to_string(),
            "subject",
        );
        let eta = 0.3 * rng.sample_standard_normal();
        records.push(
            json!({"subject": subject.to_string(), "time": 0.0, "order": 0, "source_row": row,
                            "kind": "dose", "administration": "iv", "amount": 100.0}),
        );
        row += 1;
        for t in [0.5, 1.0, 2.0, 4.0, 8.0, 12.0] {
            let concentration = 100.0 / 20.0 * math::exp(-0.2 * math::exp(eta) * t);
            let noise = 0.1 * rng.sample_standard_normal();
            records.push(
                json!({"subject": subject.to_string(), "time": t, "order": null, "source_row": row,
                                "kind": "observation", "value": concentration * (1.0 + noise)}),
            );
            row += 1;
        }
    }
    let document = json!({"schema_version": "mantra.events/v1alpha5", "records": records});
    (
        load_model_package(&serde_json::to_vec(&package).unwrap())
            .unwrap()
            .package,
        compile_event_document(
            &load_event_document(&serde_json::to_vec(&document).unwrap())
                .unwrap()
                .document,
        )
        .unwrap(),
    )
}

fn load_fixtures(
    protocol: &Value,
    gate: &Value,
    only: &[&str],
    runtime: &RuntimePolicy,
) -> Vec<Fixture> {
    let mut fixtures = Vec::new();
    for spec in protocol["fixtures"].as_array().unwrap() {
        let name = spec["name"].as_str().unwrap().to_string();
        if !only.contains(&name.as_str()) {
            continue;
        }
        let (package, population) = if name == "one_compartment_k_v" {
            kv_fixture()
        } else {
            // A mechanistic fixture runs only behind a passed, hash-matched identifiability gate.
            if let Some(gate_name) = spec["gate"].as_str() {
                let entry = &gate["fixtures"][gate_name];
                assert_eq!(
                    entry["pass"], true,
                    "{name}: its identifiability gate did not pass"
                );
                for (key, path) in [("model", &spec["model"]), ("events", &spec["events"])] {
                    assert_eq!(
                        entry["sha256"][key].as_str().unwrap(),
                        sha256(&root().join(path.as_str().unwrap())),
                        "{name}: the {key} file is not the one the gate passed"
                    );
                }
            }
            // A dataset the protocol froze by its hash is that dataset.
            if let Some(expected) = spec["events_sha256"].as_str() {
                assert_eq!(
                    expected,
                    sha256(&root().join(spec["events"].as_str().unwrap())),
                    "{name}: the events file is not the one the protocol froze"
                );
            }
            (
                load_package(spec["model"].as_str().unwrap()),
                load_population(spec["events"].as_str().unwrap()),
            )
        };
        let truth = with_values(&package, &natural(&spec["truth"]));
        // The reference set: a fit from the truth and from each listed alternative basin.
        let mut basins = vec![("truth".to_string(), truth.clone())];
        if let Some(gate_name) = spec["gate"].as_str() {
            for basin in gate["fixtures"][gate_name]["reference_basin_set"]
                .as_array()
                .unwrap()
            {
                if basin["basin"] != "truth" {
                    basins.push((
                        basin["basin"].as_str().unwrap().into(),
                        with_values(&package, &natural(&basin["natural_values"])),
                    ));
                }
            }
        }
        for alternative in spec["alternatives"].as_array().into_iter().flatten() {
            basins.push((
                alternative["basin"].as_str().unwrap().into(),
                with_values(&truth, &natural(&alternative["natural_values"])),
            ));
        }
        let mut references = Vec::new();
        let mut reference = f64::INFINITY;
        let mut centre_package = truth.clone();
        for (basin, start) in &basins {
            let fit = rtr(&start.compile().unwrap(), &population, runtime, 300);
            let (objective, converged) = fit
                .as_ref()
                .map_or((f64::NAN, false), |f| (f.objective, f.converged));
            if converged && objective < reference {
                reference = objective;
            }
            // S3's box is centred at its reference minimum's twin (the protocol's truth for it).
            if name == "s3" && basin == "truth" {
                if let Ok(fit) = &fit {
                    centre_package.scientific_model = fit.model.clone();
                }
            }
            references
                .push(json!({"basin": basin, "objective": objective, "converged": converged}));
        }
        let (chart, centre) =
            coordinates_of(&centre_package.compile().unwrap(), &population, runtime);
        eprintln!(
            "{name}: reference {reference} over {} basins, {} coordinates",
            basins.len(),
            chart.len()
        );
        fixtures.push(Fixture {
            name,
            package: centre_package,
            population,
            chart,
            centre,
            reference,
            references,
        });
    }
    fixtures
}

/// A start: the centre offset per coordinate, adverse `sign * U(1, 2)` or ordinary `U(-0.2, 0.2)`.
fn start_point(fixture: &Fixture, kind: &str, seed: u64, index: usize) -> Vec<f64> {
    fixture
        .centre
        .iter()
        .enumerate()
        .map(|(j, c)| {
            let mut rng = KeyedRng::new(
                seed,
                Some(&format!("global_start/{}", fixture.name)),
                index,
                &j.to_string(),
                kind,
            );
            let (u, v) = (rng.sample_uniform(), rng.sample_uniform());
            c + match kind {
                "adverse" => (if u < 0.5 { -1.0 } else { 1.0 }) * (1.0 + v),
                _ => -0.2 + 0.4 * u,
            }
        })
        .collect()
}

fn boxes(fixture: &Fixture, radius: f64) -> Vec<CoordinateBox> {
    fixture
        .chart
        .iter()
        .zip(&fixture.centre)
        .map(|(coordinate, c)| CoordinateBox {
            target: coordinate.target.clone(),
            range: CoordinateRange::chart(c - radius, c + radius),
            scale: None,
        })
        .collect()
}

fn gage_spec(core: bool) -> SearchAlgorithm {
    let population = 40;
    let elite = 4;
    SearchAlgorithm::Gage(GageSpec {
        population,
        elite_fraction: 0.1,
        max_parents: elite,
        archive_size: 5,
        initial_population: InitialPopulation::Uniform,
        include_package_start: true,
        crossover: Crossover::FixedFraction { split: 0.5 },
        mutation: Mutation::RandomReset {
            per_gene_probability: 0.1,
        },
        engineering: if core {
            Engineering::default()
        } else {
            Engineering {
                diversity_selection: Some(DiversitySelection {
                    rule: DiversityRule::PrototypeProduct { temperature: 1.0 },
                    sample: 10 * elite,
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
                seeded_injection: Vec::new(),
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
        },
    })
}

fn cma_spec(injection: bool) -> SearchAlgorithm {
    SearchAlgorithm::CmaEs(CmaEsSpec {
        population: None,
        initial_step: 1.0,
        initial_mean: InitialMean::PackageStart,
        constants: None,
        restarts: Restarts::Ipop { max_restarts: 6 },
        injection: if injection {
            CmaInjection {
                archive_reinsertion: Some(CmaArchiveReinsertion {
                    every_generations: 5,
                    on_regression: true,
                }),
                seeded: Vec::new(),
                mean: true,
            }
        } else {
            CmaInjection::default()
        },
    })
}

/// The algorithm of a search arm.
fn algorithm_of(arm: &str) -> SearchAlgorithm {
    match arm {
        "gage_full" | "gage_full_unpolished" => gage_spec(false),
        "gage_core" => gage_spec(true),
        "cma_ipop" | "cma_ipop_unpolished" => cma_spec(false),
        "cma_ipop_injection" => cma_spec(true),
        other => panic!("{other} is not a search arm"),
    }
}

fn search_request(
    fixture: &Fixture,
    algorithm: SearchAlgorithm,
    budget: usize,
    seed: u64,
    polish: bool,
    radius: f64,
) -> GlobalSearchRequest {
    GlobalSearchRequest {
        schema_version: GLOBAL_SEARCH_REQUEST_SCHEMA.into(),
        algorithm,
        coordinates: boxes(fixture, radius),
        held: HeldCoordinates::PackageValues,
        box_policy: BoxPolicy::Reflect,
        budget: SearchBudget {
            evaluations: budget,
        },
        seed,
        stops: Some(SearchStops {
            sigma_tolerance: 1e-3,
            flat_window: 10,
            flat_resolution: 1e-3,
            max_consecutive_refusals: 5,
        }),
        inventory: Some(InventorySpec {
            cluster_radius: 0.5,
            value_quantile: 0.05,
        }),
        polish: polish.then_some(PolishSpec {
            optimizer: OptimizerKind::Rtr,
            representatives: 3,
            alternative_optimum_tolerance: 0.01,
        }),
    }
}

/// One run's record: outcome against the reference and the work it took.
/// The work unit (protocol `work_unit`): conditional-objective calls of every order.
fn work_of(recorder: &telemetry::Recorder) -> u64 {
    let execution = recorder.execution();
    execution.conditional_nll_value_calls
        + execution.conditional_nll_gradient_calls
        + execution.conditional_nll_hessian_calls
        + execution.conditional_nll_joint_calls
        + execution.conditional_nll_joint_higher_calls
}

fn outcome(
    fixture: &Fixture,
    fit: &mantra_types::Result<FitResult>,
    work: u64,
    wall: f64,
    runtime: &RuntimePolicy,
) -> Value {
    match fit {
        Err(error) => {
            json!({"failed": error.to_string(), "work": work, "wall_seconds": wall, "success": false})
        }
        Ok(fit) => {
            let flagged = fit
                .conditional_hessian_audit
                .as_ref()
                .map_or(0, |a| a.flagged.len());
            let gap = fit.objective - fixture.reference;
            let success = fit.converged && flagged == 0 && gap <= 0.01;
            let point = fit
                .model
                .compile()
                .ok()
                .map(|plan| coordinates_of(&plan, &fixture.population, runtime).1);
            let error = point.as_ref().map(|p| {
                p.iter()
                    .zip(&fixture.centre)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0, f64::max)
            });
            let search = fit.global_search.as_deref();
            json!({
                "success": success,
                "converged": fit.converged,
                "flagged_blocks": flagged,
                "objective": fit.objective,
                "gap": gap,
                "max_coordinate_error_from_centre": error,
                "work": work,
                "subject_evaluations": search.map(|s| s.totals.subject_evaluations),
                // Amendment 3's secondary outcome: whether a search's candidates could be scored.
                "failed_candidates": search.map(|s| s.totals.evaluated - s.totals.finite),
                "failed_candidate_fraction": search.map(|s| (s.totals.evaluated - s.totals.finite) as f64 / s.totals.evaluated.max(1) as f64),
                "failed_by_reason": search.map(|s| &s.totals.failed),
                "refused_generations": search.map(|s| s.totals.refused_generations),
                "inventory_basins": search.map(|s| s.inventory.len()),
                "candidates": search.map(|s| s.totals.evaluated),
                "search_stop": search.map(|s| s.stop),
                "search_best": search.map(|s| s.best.value),
                "best_origin": search.map(|s| s.best.origin.kind()),
                "polished_origin": search.and_then(|s| s.polish.as_ref()).and_then(|p| p.selected).and_then(|i| search.unwrap().polish.as_ref().unwrap().fits.get(i)).map(|f| f.representative.origin.kind()),
                "wall_seconds": wall,
            })
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_arm(
    fixture: &Fixture,
    start: &[f64],
    arm: &str,
    budget: Option<usize>,
    seed: u64,
    replicate: usize,
    runtime: &RuntimePolicy,
    radius: f64,
    configure: impl Fn(&mut GlobalSearchRequest),
) -> Value {
    let plan = plan_at(fixture, start, runtime);
    let started = Instant::now();
    let (fit, recorder) = telemetry::record(|| match arm {
        "direct" => rtr(&plan, &fixture.population, runtime, 200),
        "saddle_escape" => fit_with_optimizer(
            OptimizerKind::Rtr,
            &plan,
            &fixture.population,
            runtime,
            &FitConfig {
                max_iterations: 200,
                saddle_audit: SaddleAuditRequest {
                    policy: mantra_fit::SaddlePolicy::Escape,
                    ..Default::default()
                },
                ..FitConfig::default()
            },
        ),
        "sobol_multistart" => {
            let n = fixture.centre.len();
            let sequence = ScrambledSobol::new(n, 306, replicate as u64, true).unwrap();
            let mut best: Option<FitResult> = None;
            let mut first_error = None;
            for k in 0..8 {
                let point: Vec<f64> = if k == 0 {
                    start.to_vec()
                } else {
                    sequence
                        .point(k as u64 - 1)
                        .iter()
                        .zip(&fixture.centre)
                        .map(|(u, c)| c - radius + 2.0 * radius * u)
                        .collect()
                };
                match rtr(
                    &plan_at(fixture, &point, runtime),
                    &fixture.population,
                    runtime,
                    100,
                ) {
                    Ok(fit) => {
                        let better = match &best {
                            None => true,
                            Some(b) => {
                                (fit.converged, -fit.objective) > (b.converged, -b.objective)
                            }
                        };
                        if better {
                            best = Some(fit);
                        }
                    }
                    Err(error) => first_error = first_error.or(Some(error)),
                }
            }
            best.ok_or_else(|| first_error.unwrap())
        }
        search_arm => {
            let polish = !search_arm.ends_with("_unpolished");
            let mut request = search_request(
                fixture,
                algorithm_of(search_arm),
                budget.expect("a search arm has a budget"),
                seed,
                polish,
                radius,
            );
            configure(&mut request);
            let kind = request.algorithm.optimizer();
            fit_with_optimizer(
                kind,
                &plan,
                &fixture.population,
                runtime,
                &FitConfig {
                    global_search: Some(Box::new(request)),
                    ..FitConfig::default()
                },
            )
        }
    });
    let wall = started.elapsed().as_secs_f64();
    outcome(fixture, &fit, work_of(&recorder), wall, runtime)
}

/// A fit's iterations as `(work, objective)` points, its measured work spread evenly over them
/// (the work of one iteration is not recorded), starting at `offset`.
fn fit_trace(fit: &FitResult, work: f64, offset: f64) -> Vec<(f64, f64)> {
    let n = fit.iterations.len().max(1) as f64;
    let mut points: Vec<(f64, f64)> = fit
        .iterations
        .iter()
        .enumerate()
        .map(|(i, it)| (offset + work * (i + 1) as f64 / n, it.objective))
        .collect();
    if points.is_empty() {
        points.push((offset + work, fit.objective));
    }
    points
}

/// The best objective so far along a trace; non-finite values never lower it.
fn best_so_far(points: Vec<(f64, f64)>) -> Vec<[f64; 2]> {
    let mut best = f64::INFINITY;
    points
        .into_iter()
        .map(|(w, v)| {
            if v.is_finite() && v < best {
                best = v;
            }
            [w, best]
        })
        .collect()
}

/// A pilot scenario's search box in chart coordinates: its centre and half-width per coordinate,
/// and the initial CMA-ES step it gives.
struct SearchBox {
    centre: Vec<f64>,
    half: Vec<f64>,
    cma_step: f64,
    /// The searches' candidate budget: 200 in the preregistered box, 600 in the wide one, so the
    /// searches reach at least the work of Sobol' multistart's eight fits there.
    budget: usize,
}

impl SearchBox {
    /// The preregistered box: the truth +- the protocol radius.
    fn near(fixture: &Fixture, radius: f64) -> Self {
        Self {
            centre: fixture.centre.clone(),
            half: vec![radius; fixture.centre.len()],
            cma_step: 1.0,
            budget: 200,
        }
    }

    /// The truth-blind box: each fixed-effect coordinate +- 3 decades about a centre 1.5 decades
    /// from the truth, each residual and Omega diagonal coordinate +- 1 decade about a centre half a
    /// decade off, each Omega off-diagonal coordinate +- 1 chart unit about a centre 0.5 off; every
    /// direction a fair keyed draw. A decade is ln 10 chart units on a log coordinate. The box holds
    /// the truth; its centre is the start a user would type. CMA-ES starts at 0.3 of the widest
    /// half-width (Hansen's tutorial).
    fn wide(fixture: &Fixture) -> Self {
        Self::wide_keyed(fixture, &format!("global_start/wide/{}", fixture.name), 0)
    }

    /// A wide box drawn under `key` (the pilot's development box is box 0 of
    /// `global_start/wide/<fixture>`; amendment 4's held-out boxes are keyed
    /// `global_start/wide_held_out/<fixture>`), box `k`.
    fn wide_keyed(fixture: &Fixture, key: &str, k: usize) -> Self {
        let decade = math::ln(10.0);
        let plan = fixture.package.compile().unwrap();
        let residual = plan.chart_coordinates(&[ChartBlock::Residual]);
        let (mut centre, mut half) = (Vec::new(), Vec::new());
        for (j, (coordinate, truth)) in fixture.chart.iter().zip(&fixture.centre).enumerate() {
            let mut rng = KeyedRng::new(306, Some(key), k, &j.to_string(), "wide");
            let sign = if rng.sample_uniform() < 0.5 {
                -1.0
            } else {
                1.0
            };
            let (offset, width) = match coordinate.law {
                ChartLaw::FactorEntry => (0.5, 1.0),
                ChartLaw::LogStandardDeviation | ChartLaw::LogFactorDiagonal => {
                    (0.5 * decade, decade)
                }
                _ if residual.contains(coordinate) => (0.5 * decade, decade),
                _ => (1.5 * decade, 3.0 * decade),
            };
            centre.push(truth + sign * offset);
            half.push(width);
        }
        Self {
            centre,
            half,
            cma_step: 0.3 * 3.0 * decade,
            budget: 600,
        }
    }

    fn boxes(&self, fixture: &Fixture) -> Vec<CoordinateBox> {
        fixture
            .chart
            .iter()
            .zip(self.centre.iter().zip(&self.half))
            .map(|(coordinate, (c, h))| CoordinateBox {
                target: coordinate.target.clone(),
                range: CoordinateRange::chart(c - h, c + h),
                scale: None,
            })
            .collect()
    }
}

/// One arm of amendment 4's wide-box confirmation in `search_box`, every arm from its centre:
/// direct `rtr`, the catalog's `multistart` (the centre and 7 Sobol' points, each an `rtr` fit of
/// 100 iterations) or a search at `budget` candidates, polished by `rtr` unless `polish` is false.
fn wide_arm(
    fixture: &Fixture,
    search_box: &SearchBox,
    arm: &str,
    budget: usize,
    seed: u64,
    polish: bool,
    runtime: &RuntimePolicy,
) -> Value {
    let plan = plan_at(fixture, &search_box.centre, runtime);
    let started = Instant::now();
    let (fit, recorder) = telemetry::record(|| match arm {
        "direct" => rtr(&plan, &fixture.population, runtime, 200),
        "multistart" => {
            let mut request = search_request(
                fixture,
                SearchAlgorithm::Multistart(MultistartSpec {
                    starts: 7,
                    include_package_start: true,
                    same_optimum_radius: 0.5,
                }),
                8,
                seed,
                true,
                1.0,
            );
            request.coordinates = search_box.boxes(fixture);
            request.stops = None;
            request.inventory = None;
            request.polish.as_mut().unwrap().representatives = 8;
            fit_with_optimizer(
                OptimizerKind::Multistart,
                &plan,
                &fixture.population,
                runtime,
                &FitConfig {
                    max_iterations: 100,
                    global_search: Some(Box::new(request)),
                    ..FitConfig::default()
                },
            )
        }
        search_arm => {
            let mut request =
                search_request(fixture, algorithm_of(search_arm), budget, seed, polish, 1.0);
            request.coordinates = search_box.boxes(fixture);
            if let SearchAlgorithm::CmaEs(spec) = &mut request.algorithm {
                spec.initial_step = search_box.cma_step;
            }
            fit_with_optimizer(
                request.algorithm.optimizer(),
                &plan,
                &fixture.population,
                runtime,
                &FitConfig {
                    global_search: Some(Box::new(request)),
                    ..FitConfig::default()
                },
            )
        }
    });
    let wall = started.elapsed().as_secs_f64();
    outcome(fixture, &fit, work_of(&recorder), wall, runtime)
}

/// One arm of the visual pilot: its outcome, the best objective against work, and the fitted
/// package. A search runs once without its polish, so the search's own work is measured, and once
/// with it (the search stage is the same draws, so the same candidates); the polish fits share the
/// difference in proportion to their iterations.
fn pilot_arm(
    fixture: &Fixture,
    start: &[f64],
    arm: &str,
    runtime: &RuntimePolicy,
    search_box: &SearchBox,
) -> (Value, Vec<[f64; 2]>, Option<mantra_model::ScientificModel>) {
    let plan = plan_at(fixture, start, runtime);
    let started = Instant::now();
    let (fit, work, points) = match arm {
        "direct" => {
            let (fit, recorder) =
                telemetry::record(|| rtr(&plan, &fixture.population, runtime, 200));
            let work = work_of(&recorder);
            let points = fit
                .as_ref()
                .map(|f| fit_trace(f, work as f64, 0.0))
                .unwrap_or_default();
            (fit, work, points)
        }
        "sobol_multistart" => {
            let n = fixture.centre.len();
            let sequence = ScrambledSobol::new(n, 306, 0, true).unwrap();
            let (mut best, mut first_error): (Option<FitResult>, _) = (None, None);
            let (mut work, mut points) = (0u64, Vec::new());
            for k in 0..8 {
                let point: Vec<f64> = if k == 0 {
                    start.to_vec()
                } else {
                    sequence
                        .point(k as u64 - 1)
                        .iter()
                        .zip(search_box.centre.iter().zip(&search_box.half))
                        .map(|(u, (c, h))| c - h + 2.0 * h * u)
                        .collect()
                };
                let (fit, recorder) = telemetry::record(|| {
                    rtr(
                        &plan_at(fixture, &point, runtime),
                        &fixture.population,
                        runtime,
                        100,
                    )
                });
                let w = work_of(&recorder);
                match fit {
                    Ok(fit) => {
                        points.extend(fit_trace(&fit, w as f64, work as f64));
                        let better = best.as_ref().is_none_or(|b| {
                            (fit.converged, -fit.objective) > (b.converged, -b.objective)
                        });
                        if better {
                            best = Some(fit);
                        }
                    }
                    Err(error) => {
                        points.push(((work + w) as f64, f64::INFINITY));
                        first_error = first_error.or(Some(error));
                    }
                }
                work += w;
            }
            (best.ok_or_else(|| first_error.unwrap()), work, points)
        }
        search_arm => {
            let run = |polish: bool| {
                let mut request = search_request(
                    fixture,
                    algorithm_of(search_arm),
                    search_box.budget,
                    306,
                    polish,
                    1.0,
                );
                request.coordinates = search_box.boxes(fixture);
                if let SearchAlgorithm::CmaEs(spec) = &mut request.algorithm {
                    spec.initial_step = search_box.cma_step;
                }
                telemetry::record(|| {
                    fit_with_optimizer(
                        request.algorithm.optimizer(),
                        &plan,
                        &fixture.population,
                        runtime,
                        &FitConfig {
                            global_search: Some(Box::new(request.clone())),
                            ..FitConfig::default()
                        },
                    )
                })
            };
            let (unpolished, search_recorder) = run(false);
            let search_work = work_of(&search_recorder) as f64;
            let (fit, recorder) = run(true);
            let work = work_of(&recorder);
            let mut points = Vec::new();
            if let Ok(report) = unpolished
                .as_ref()
                .map(|f| f.global_search.as_deref().unwrap())
            {
                let total = report.totals.evaluated.max(1) as f64;
                let mut evaluated = 0usize;
                for generation in &report.generations {
                    evaluated += generation.evaluated;
                    points.push((
                        search_work * evaluated as f64 / total,
                        generation.best_ever.unwrap_or(f64::INFINITY),
                    ));
                }
            }
            if let Some((selected_fit, polish)) = fit.as_ref().ok().and_then(|f| {
                f.global_search
                    .as_deref()
                    .and_then(|g| g.polish.as_ref())
                    .map(|p| (f, p))
            }) {
                // The selected polish fit is the result itself (its record in the report is
                // moved into the result), so its iterations are the result's.
                let fits: Vec<&FitResult> = polish
                    .fits
                    .iter()
                    .enumerate()
                    .filter_map(|(i, f)| {
                        if polish.selected == Some(i) {
                            Some(selected_fit)
                        } else {
                            f.result.as_deref()
                        }
                    })
                    .collect();
                let iterations: usize = fits.iter().map(|f| f.iterations.len().max(1)).sum();
                let polish_work = (work as f64 - search_work).max(0.0);
                let mut offset = search_work;
                for polished in fits {
                    let share = polish_work * polished.iterations.len().max(1) as f64
                        / iterations.max(1) as f64;
                    points.extend(fit_trace(polished, share, offset));
                    offset += share;
                }
            }
            (fit, work, points)
        }
    };
    let wall = started.elapsed().as_secs_f64();
    let model = fit.as_ref().ok().map(|f| f.model.clone());
    (
        outcome(fixture, &fit, work, wall, runtime),
        best_so_far(points),
        model,
    )
}

/// The first dose amount of a subject: its dose stratum.
fn dose_of(subject: &mantra_data::SubjectEvents) -> Option<f64> {
    use mantra_data::EventKind;
    subject
        .events
        .iter()
        .find_map(|record| match &record.event {
            EventKind::Dose { amount, .. } => *amount,
            EventKind::ExtravascularDose { amount, .. } | EventKind::BolusDose { amount } => {
                Some(*amount)
            }
            _ => None,
        })
}

fn stratum_of(endpoint: Option<&str>, dose: Option<f64>) -> String {
    format!(
        "{}|{}",
        endpoint.unwrap_or("DV"),
        dose.map_or("none".into(), |d| format!("{d}"))
    )
}

/// The observed records by stratum (endpoint and dose), and each stratum's time bins: its
/// distinct observation times where there are at most twenty, else eight bins of equal count.
fn observed(fixture: &Fixture) -> (BTreeMap<String, Vec<Value>>, BTreeMap<String, Vec<f64>>) {
    use mantra_data::EventKind;
    let mut points: BTreeMap<String, Vec<Value>> = BTreeMap::new();
    for subject in &fixture.population.subjects {
        let dose = dose_of(subject);
        for record in &subject.events {
            let endpoint = record.endpoint.as_ref().map(|e| e.0.as_str());
            let point = match &record.event {
                EventKind::Observation { value } => {
                    json!({"time": record.time, "value": value, "censored": false})
                }
                EventKind::CensoredObservation { lloq, .. } => {
                    json!({"time": record.time, "value": lloq, "censored": true})
                }
                _ => continue,
            };
            points
                .entry(stratum_of(endpoint, dose))
                .or_default()
                .push(point);
        }
    }
    let edges = points
        .iter()
        .map(|(stratum, records)| {
            let mut times: Vec<f64> = records
                .iter()
                .map(|r| r["time"].as_f64().unwrap())
                .collect();
            times.sort_by(f64::total_cmp);
            times.dedup();
            let edges = if times.len() <= 20 {
                times
            } else {
                // Upper edges of eight equal-count bins.
                let all: Vec<f64> = records
                    .iter()
                    .map(|r| r["time"].as_f64().unwrap())
                    .collect();
                (1..=8)
                    .map(|b| {
                        mantra_types::quantile::quantile(
                            &all,
                            b as f64 / 8.0,
                            mantra_types::quantile::QuantileType::Type7,
                        )
                        .0
                        .unwrap_or(f64::NAN)
                    })
                    .collect()
            };
            (stratum.clone(), edges)
        })
        .collect();
    (points, edges)
}

/// A visual predictive check of a fitted package (`mantra_predictive_check::vpc`, the VPC every
/// `mantra vpc` computes): 100 replicates of the data's own design with random effects and
/// residual noise; per stratum (endpoint and dose) and time bin, the 5th, 50th and 95th percentile
/// of each replicate's simulated observations, summarized over replicates by their median and a
/// central 90% interval (type 7 throughout). A stratum's bins are its distinct observation times
/// where it has at most twenty, else eight bins of equal count, as `observed` reports them; a
/// stratum with records censored below a limit censors the simulated values at its lowest limit.
fn prediction_bands(
    fixture: &Fixture,
    package: &mantra_model::ScientificModel,
    runtime: &RuntimePolicy,
) -> Value {
    use mantra_predictive_check::records::{observed_records, simulated_values};
    use mantra_predictive_check::vpc::{
        summarize, Binning, Correction, FailurePolicy, VpcInputs, VpcRequest, XVariable,
        VPC_REQUEST_SCHEMA,
    };
    use mantra_types::quantile::QuantileType;
    let plan = match package.compile() {
        Ok(plan) => plan,
        Err(error) => return json!({"failed": error.to_string()}),
    };
    let config = mantra_engine::simulate::SimulationConfig {
        seed: 306,
        replicates: 100,
        capture_failures: true,
        ..Default::default()
    };
    let report = match mantra_engine::simulate::simulate_population_stochastic(
        &plan,
        &fixture.population,
        &config,
        runtime,
        "pilot",
    ) {
        Ok(report) => report,
        Err(error) => return json!({"failed": error.to_string()}),
    };
    let records = match observed_records(&plan, &fixture.population) {
        Ok(records) => records,
        Err(error) => return json!({"failed": error}),
    };
    let first_endpoint = plan.endpoints[0].id.0.clone();
    let simulated = match simulated_values(&report, &records, &first_endpoint) {
        Ok(read) => read,
        Err(error) => return json!({"failed": error}),
    };
    let doses: BTreeMap<&str, Option<f64>> = fixture
        .population
        .subjects
        .iter()
        .map(|s| (s.subject.0.as_str(), dose_of(s)))
        .collect();
    let mut strata: BTreeMap<_, String> = BTreeMap::new();
    let x: BTreeMap<_, f64> = records.iter().map(|r| (r.key(), r.time)).collect();
    for r in &records {
        let dose = doses.get(r.subject.as_str()).copied().flatten();
        strata.insert(r.key(), stratum_of(Some(r.endpoint.as_str()), dose));
    }
    let mut names: Vec<&String> = strata.values().collect();
    names.sort();
    names.dedup();
    let mut bands: BTreeMap<String, Vec<Value>> = BTreeMap::new();
    for name in names {
        let members: Vec<_> = records
            .iter()
            .filter(|r| strata.get(&r.key()) == Some(name))
            .cloned()
            .collect();
        let Some(endpoint) = members.first().map(|r| r.endpoint.clone()) else {
            continue;
        };
        let mut times: Vec<f64> = members.iter().map(|r| r.time).collect();
        times.sort_by(f64::total_cmp);
        times.dedup();
        let lloq = members
            .iter()
            .filter(|r| r.state == mantra_engine::PredictionRecordState::Censored)
            .filter_map(|r| r.lloq)
            .fold(None, |a: Option<f64>, l| Some(a.map_or(l, |a| a.min(l))));
        let request = VpcRequest {
            schema_version: VPC_REQUEST_SCHEMA.into(),
            endpoint: Some(endpoint.clone()),
            x: XVariable::Time,
            binning: if times.len() <= 20 {
                Binning::DistinctX { maximum: 20 }
            } else {
                Binning::EqualCount { bins: 8 }
            },
            quantiles: vec![0.05, 0.5, 0.95],
            quantile_type: QuantileType::Type7,
            interval: 0.9,
            stratify: None,
            select: None,
            correction: Correction::None,
            reference_prediction: None,
            simulated_lloq: lloq,
            minimum_records: 1,
            design_assumptions: "the data's own design replayed for every replicate: no adaptive dosing, sampling or dropout".into(),
            failure_policy: FailurePolicy::KeepInDenominator,
        };
        let inputs = VpcInputs {
            records: &members,
            x: &x,
            strata: &strata,
            simulated: &simulated.values,
            replicates: simulated.replicates,
            reference_pred: None,
            reference_simulated: None,
            atoms: &[],
        };
        let summary = match summarize(&request, &endpoint, &inputs) {
            Ok(summary) => summary,
            Err(error) => {
                bands.insert(name.clone(), vec![json!({"failed": error})]);
                continue;
            }
        };
        for stratum in &summary.strata {
            let cells = stratum
                .bins
                .iter()
                .enumerate()
                .map(|(bin, b)| {
                    let mut cell = serde_json::Map::new();
                    cell.insert("bin".into(), json!(bin));
                    cell.insert("upper_edge".into(), json!(b.upper));
                    for (key, q) in b
                        .simulated
                        .iter()
                        .zip(["p05", "p50", "p95"])
                        .map(|(q, key)| (key, q))
                    {
                        cell.insert(
                            key.into(),
                            json!({"low": q.lower, "median": q.median, "high": q.upper}),
                        );
                    }
                    Value::Object(cell)
                })
                .collect();
            bands.insert(name.clone(), cells);
        }
    }
    json!({"replicates": config.replicates, "seed": config.seed, "failed_subject_simulations": report.failures.len(), "check": "mantra_predictive_check::vpc", "strata": bands})
}

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    let n = values.len();
    if n % 2 == 1 {
        values[n / 2]
    } else {
        0.5 * (values[n / 2 - 1] + values[n / 2])
    }
}

/// A phase's runs, one JSON line each; the file is created at the first run, so a phase that
/// writes a report instead (`prover`) leaves none.
struct Output {
    path: PathBuf,
    file: Option<std::fs::File>,
}

impl Output {
    fn new(phase: &str, fixture: &Option<String>, limited: bool) -> Self {
        let directory = root().join("validation/global_start/reports");
        std::fs::create_dir_all(&directory).unwrap();
        let suffix = if limited { "_limited" } else { "" };
        let name = match fixture {
            Some(f) => format!("comparison_{phase}_{f}{suffix}.jsonl"),
            None => format!("comparison_{phase}{suffix}.jsonl"),
        };
        Self {
            path: directory.join(name),
            file: None,
        }
    }
    fn write(&mut self, mut record: Value) {
        evidence_provenance::stamp(&mut record, &root());
        let path = &self.path;
        let file = self
            .file
            .get_or_insert_with(|| std::fs::File::create(path).unwrap());
        writeln!(file, "{}", serde_json::to_string(&record).unwrap()).unwrap();
        file.flush().unwrap();
    }
}

const WORK_MATCHED: [&str; 6] = [
    "gage_full",
    "gage_core",
    "cma_ipop",
    "cma_ipop_injection",
    "gage_full_unpolished",
    "cma_ipop_unpolished",
];

/// Amendment 3: the gage-only phases (the population-management ablation and stage 6) run only
/// where a gage arm passed the preregistered decision rule on the held-out starts, as the
/// analysis of those starts (`reports/comparison.json`) recorded it.
fn gage_passed(args: &Args) -> bool {
    let name = if args.limit.is_some() {
        "comparison_limited.json"
    } else {
        "comparison.json"
    };
    let path = root().join("validation/global_start/reports").join(name);
    let analysis: Value = serde_json::from_slice(&std::fs::read(&path).unwrap_or_else(|_| {
        panic!(
            "{} is missing: analyze the held-out starts before a gage-only phase",
            path.display()
        )
    }))
    .unwrap();
    analysis["recommendation"]["passing"]["gage"]
        .as_array()
        .is_some_and(|arms| !arms.is_empty())
}

fn not_run_record(phase: &str) -> Value {
    json!({"phase": phase, "not_run": "no gage arm passed the preregistered decision rule on the held-out starts, so the gage-only phases do not run (protocol amendment 3)"})
}

fn comparison_names(protocol: &Value, only: &Option<String>) -> Vec<String> {
    protocol["fixtures"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|f| f["role"] == "comparison")
        .map(|f| f["name"].as_str().unwrap().to_string())
        .filter(|n| only.as_ref().is_none_or(|o| o == n))
        .collect()
}

fn main() {
    let args = args();
    let runtime = policy(args.threads);
    let protocol: Value = serde_json::from_slice(
        &std::fs::read(root().join("validation/global_start/protocol.json")).unwrap(),
    )
    .unwrap();
    let gate: Value = serde_json::from_slice(
        &std::fs::read(root().join("validation/global_start/reports/identifiability_gate.json"))
            .unwrap(),
    )
    .unwrap();
    let radius = protocol["box"]["radius"].as_f64().unwrap();
    let calibration_path = root().join(if args.limit.is_some() {
        "validation/global_start/reports/comparison_calibration_limited.json"
    } else {
        "validation/global_start/reports/comparison_calibration.json"
    });
    let limit = args.limit.unwrap_or(usize::MAX);
    let starts = &protocol["starts"];
    let set = |name: &str| {
        (
            (starts[name]["count"].as_u64().unwrap() as usize).min(limit),
            starts[name]["seed"].as_u64().unwrap(),
            starts[name]["kind"].as_str().unwrap().to_string(),
        )
    };
    let mut output = Output::new(&args.phase, &args.fixture, args.limit.is_some());
    match args.phase.as_str() {
        "calibrate" => {
            let names = comparison_names(&protocol, &args.fixture);
            let only: Vec<&str> = names.iter().map(String::as_str).collect();
            let fixtures = load_fixtures(&protocol, &gate, &only, &runtime);
            let (count, seed, kind) = set("development");
            let mut calibration: BTreeMap<String, Value> = match std::fs::read(&calibration_path) {
                Ok(bytes) => serde_json::from_slice(&bytes).unwrap(),
                Err(_) => BTreeMap::new(),
            };
            for fixture in &fixtures {
                let mut w2 = Vec::new();
                let mut per_candidate: BTreeMap<&str, Vec<f64>> = BTreeMap::new();
                let mut polish_work: BTreeMap<&str, Vec<f64>> = BTreeMap::new();
                for index in 0..count {
                    let start = start_point(fixture, &kind, seed, index);
                    let reference = run_arm(
                        fixture,
                        &start,
                        "sobol_multistart",
                        None,
                        0,
                        index,
                        &runtime,
                        radius,
                        |_| {},
                    );
                    w2.push(reference["work"].as_f64().unwrap());
                    output.write(json!({"fixture": fixture.name, "set": "development", "start": index, "arm": "sobol_multistart", "result": reference}));
                    for arm in ["gage_full", "gage_core", "cma_ipop", "cma_ipop_injection"] {
                        // The same search without its polish: its work is the search's alone.
                        let unpolished = run_arm(
                            fixture,
                            &start,
                            arm,
                            Some(200),
                            306 + index as u64,
                            index,
                            &runtime,
                            radius,
                            |r| r.polish = None,
                        );
                        let polished = run_arm(
                            fixture,
                            &start,
                            arm,
                            Some(200),
                            306 + index as u64,
                            index,
                            &runtime,
                            radius,
                            |_| {},
                        );
                        let search = unpolished["work"].as_f64().unwrap();
                        let candidates =
                            unpolished["candidates"].as_f64().unwrap_or(200.0).max(1.0);
                        per_candidate
                            .entry(arm)
                            .or_default()
                            .push(search / candidates);
                        polish_work
                            .entry(arm)
                            .or_default()
                            .push((polished["work"].as_f64().unwrap() - search).max(0.0));
                        output.write(json!({"fixture": fixture.name, "set": "development", "start": index, "arm": arm, "budget": 200, "unpolished": unpolished, "result": polished}));
                    }
                }
                let target = median(w2.clone());
                let mut budgets = BTreeMap::new();
                for arm in WORK_MATCHED {
                    let base = arm.trim_end_matches("_unpolished");
                    let c = median(per_candidate[base].clone());
                    let p = if arm.ends_with("_unpolished") {
                        0.0
                    } else {
                        median(polish_work[base].clone())
                    };
                    let budget = (((target - p) / c).round() as i64).clamp(40, 20_000) as usize;
                    budgets.insert(
                        arm.to_string(),
                        json!({"budget": budget, "per_candidate_work": c, "polish_work": p}),
                    );
                }
                // The ablation and stage-6 variants take gage_full's budget.
                calibration.insert(fixture.name.clone(), json!({"target_work": target, "development_reference_work": w2, "budgets": budgets, "reference": fixture.reference, "references": fixture.references}));
                eprintln!(
                    "{}: W2 {target}, budgets {:?}",
                    fixture.name, calibration[&fixture.name]["budgets"]
                );
            }
            let mut report = json!(calibration);
            evidence_provenance::stamp(&mut report, &root());
            std::fs::write(
                &calibration_path,
                serde_json::to_string_pretty(&report).unwrap() + "\n",
            )
            .unwrap();
        }
        "held_out" => {
            let calibration: Value =
                serde_json::from_slice(&std::fs::read(&calibration_path).unwrap()).unwrap();
            let names = comparison_names(&protocol, &args.fixture);
            let only: Vec<&str> = names.iter().map(String::as_str).collect();
            let fixtures = load_fixtures(&protocol, &gate, &only, &runtime);
            for (set_name, offset, arms) in [
                (
                    "held_out_adverse",
                    1000usize,
                    vec![
                        "direct",
                        "sobol_multistart",
                        "gage_full",
                        "gage_core",
                        "cma_ipop",
                        "cma_ipop_injection",
                        "gage_full_unpolished",
                        "cma_ipop_unpolished",
                        "saddle_escape",
                    ],
                ),
                (
                    "ordinary",
                    2000,
                    vec!["direct", "sobol_multistart", "gage_full", "cma_ipop"],
                ),
            ] {
                let (count, seed, kind) = set(set_name);
                for fixture in &fixtures {
                    for index in 0..count {
                        let start = start_point(fixture, &kind, seed, index);
                        for arm in &arms {
                            if *arm == "saddle_escape" && fixture.name != "s3" {
                                continue;
                            }
                            let budget = calibration[&fixture.name]["budgets"][*arm]["budget"]
                                .as_u64()
                                .map(|b| b as usize);
                            let result = run_arm(
                                fixture,
                                &start,
                                arm,
                                budget,
                                306 + (offset + index) as u64,
                                offset + index,
                                &runtime,
                                radius,
                                |_| {},
                            );
                            eprintln!(
                                "{} {set_name} {index} {arm}: success {} work {}",
                                fixture.name, result["success"], result["work"]
                            );
                            output.write(json!({"fixture": fixture.name, "set": set_name, "start": index, "arm": arm, "budget": budget, "reference": fixture.reference, "result": result}));
                        }
                    }
                }
            }
        }
        "ablation" if !gage_passed(&args) => output.write(not_run_record("ablation")),
        "ablation" => {
            let calibration: Value =
                serde_json::from_slice(&std::fs::read(&calibration_path).unwrap()).unwrap();
            let ablation = &protocol["ablation"];
            let names: Vec<String> = ablation["fixtures"]
                .as_array()
                .unwrap()
                .iter()
                .map(|f| f.as_str().unwrap().to_string())
                .filter(|n| args.fixture.as_ref().is_none_or(|o| o == n))
                .collect();
            let only: Vec<&str> = names.iter().map(String::as_str).collect();
            let fixtures = load_fixtures(&protocol, &gate, &only, &runtime);
            let (count, seed, kind) = set("held_out_adverse");
            for fixture in &fixtures {
                let budget = calibration[&fixture.name]["budgets"]["gage_full"]["budget"]
                    .as_u64()
                    .unwrap() as usize;
                for index in 0..count {
                    let start = start_point(fixture, &kind, seed, index);
                    for operator in ablation["operators"].as_array().unwrap() {
                        let operator = operator.as_str().unwrap().to_string();
                        let result = run_arm(
                            fixture,
                            &start,
                            "gage_full",
                            Some(budget),
                            306 + 1000 + index as u64,
                            1000 + index,
                            &runtime,
                            radius,
                            |request| {
                                if let SearchAlgorithm::Gage(spec) = &mut request.algorithm {
                                    let e = &mut spec.engineering;
                                    match operator.as_str() {
                                        "diversity_selection" => e.diversity_selection = None,
                                        "random_immigrants" => e.random_immigrants = None,
                                        "archive_reinsertion" => e.archive_reinsertion = None,
                                        "centroid_injection" => e.centroid_injection = None,
                                        "hypermutation_on_duplicates" => {
                                            e.hypermutation_on_duplicates = false
                                        }
                                        "spread_adaptive_mutation" => {
                                            e.spread_adaptive_mutation = None
                                        }
                                        other => panic!("unknown operator {other}"),
                                    }
                                }
                            },
                        );
                        eprintln!(
                            "{} ablation {index} -{operator}: success {}",
                            fixture.name, result["success"]
                        );
                        output.write(json!({"fixture": fixture.name, "set": "held_out_adverse", "start": index, "arm": format!("gage_full_without_{operator}"), "budget": budget, "reference": fixture.reference, "result": result}));
                    }
                }
            }
        }
        "seed_quality" => {
            let calibration: Value =
                serde_json::from_slice(&std::fs::read(&calibration_path).unwrap()).unwrap();
            let names: Vec<String> = protocol["seed_quality"]["fixtures"]
                .as_array()
                .unwrap()
                .iter()
                .map(|f| f.as_str().unwrap().to_string())
                .filter(|n| args.fixture.as_ref().is_none_or(|o| o == n))
                .collect();
            let only: Vec<&str> = names.iter().map(String::as_str).collect();
            let fixtures = load_fixtures(&protocol, &gate, &only, &runtime);
            let (_, seed, kind) = set("held_out_adverse");
            for fixture in &fixtures {
                for index in 0..10.min(limit) {
                    let start = start_point(fixture, &kind, seed, index);
                    let direct = run_arm(
                        fixture,
                        &start,
                        "direct",
                        None,
                        0,
                        index,
                        &runtime,
                        radius,
                        |_| {},
                    );
                    let mut seeds: Vec<(&str, Option<Vec<f64>>)> =
                        vec![("reference_basin", Some(fixture.centre.clone()))];
                    let wrong = (direct["success"] == false)
                        .then(|| {
                            // Arm 1's final point, read back from a rerun of the direct fit's model.
                            let plan = plan_at(fixture, &start, &runtime);
                            rtr(&plan, &fixture.population, &runtime, 200)
                                .ok()
                                .and_then(|fit| fit.model.compile().ok())
                                .map(|plan| coordinates_of(&plan, &fixture.population, &runtime).1)
                        })
                        .flatten()
                        .filter(|point| {
                            point
                                .iter()
                                .zip(&fixture.centre)
                                .all(|(x, c)| (x - c).abs() <= radius)
                        });
                    seeds.push(("wrong_basin", wrong));
                    seeds.push((
                        "far",
                        Some(
                            fixture
                                .centre
                                .iter()
                                .zip(&start)
                                .map(|(c, s)| if s > c { c - radius } else { c + radius })
                                .collect(),
                        ),
                    ));
                    for (quality, point) in seeds {
                        for arm in ["gage_full", "cma_ipop_injection"] {
                            let Some(point) = point.clone() else {
                                output.write(json!({"fixture": fixture.name, "set": "seed_quality", "start": index, "arm": arm, "seed": quality, "not_run": "arm 1 reached the reference basin on this start, so there is no wrong basin"}));
                                continue;
                            };
                            let budget = calibration[&fixture.name]["budgets"][arm]["budget"]
                                .as_u64()
                                .unwrap() as usize;
                            let injection = SeedInjection {
                                seed: SeedPoint {
                                    provenance: SeedProvenance::Literal {
                                        label: quality.into(),
                                    },
                                    values: fixture
                                        .chart
                                        .iter()
                                        .zip(&point)
                                        .map(|(c, v)| SeedValue {
                                            target: c.target.clone(),
                                            value: ScaledValue::Chart(*v),
                                        })
                                        .collect(),
                                },
                                generations: vec![0, 3],
                                copies: 2,
                            };
                            let result = run_arm(
                                fixture,
                                &start,
                                arm,
                                Some(budget),
                                306 + 1000 + index as u64,
                                1000 + index,
                                &runtime,
                                radius,
                                |request| match &mut request.algorithm {
                                    SearchAlgorithm::Gage(spec) => {
                                        spec.engineering.seeded_injection = vec![injection.clone()]
                                    }
                                    SearchAlgorithm::CmaEs(spec) => {
                                        spec.injection.seeded = vec![injection.clone()]
                                    }
                                    SearchAlgorithm::Multistart(_) | SearchAlgorithm::Ess(_) => {
                                        unreachable!("the seed-quality arms are gage and cma-es")
                                    }
                                },
                            );
                            eprintln!(
                                "{} seed {quality} {index} {arm}: success {}",
                                fixture.name, result["success"]
                            );
                            output.write(json!({"fixture": fixture.name, "set": "seed_quality", "start": index, "arm": arm, "seed": quality, "budget": budget, "reference": fixture.reference, "result": result}));
                        }
                    }
                }
            }
        }
        "stage_6" if !gage_passed(&args) => output.write(not_run_record("stage_6")),
        "pilot" => {
            // The visual pilot: development start 0 only, never a held-out start, each fixture
            // fitted by the four main arms with their best objective against work and a visual
            // predictive check of every fitted model.
            let names = comparison_names(&protocol, &args.fixture);
            let only: Vec<&str> = names.iter().map(String::as_str).collect();
            let fixtures = load_fixtures(&protocol, &gate, &only, &runtime);
            let (_, seed, kind) = set("development");
            let mut report = BTreeMap::new();
            for fixture in &fixtures {
                let (points, edges) = observed(fixture);
                let mut scenarios = BTreeMap::new();
                // `near`: the preregistered box about the truth, from the adverse development
                // start; `wide`: the truth-blind box, from its centre.
                for scenario in ["near", "wide"] {
                    let (search_box, start) = if scenario == "near" {
                        (
                            SearchBox::near(fixture, radius),
                            start_point(fixture, &kind, seed, 0),
                        )
                    } else {
                        let b = SearchBox::wide(fixture);
                        let start = b.centre.clone();
                        (b, start)
                    };
                    let mut arms = Vec::new();
                    for arm in ["direct", "sobol_multistart", "gage_full", "cma_ipop"] {
                        let (result, trace, model) =
                            pilot_arm(fixture, &start, arm, &runtime, &search_box);
                        eprintln!(
                            "{} {scenario} {arm}: objective {:?} gap {:?} work {} wall {:.1} s",
                            fixture.name,
                            result["objective"],
                            result["gap"],
                            result["work"],
                            result["wall_seconds"].as_f64().unwrap_or(0.0)
                        );
                        let bands = model.map(|m| prediction_bands(fixture, &m, &runtime));
                        arms.push(
                            json!({"arm": arm, "result": result, "trace": trace, "bands": bands}),
                        );
                    }
                    scenarios.insert(
                        scenario,
                        json!({"start": start, "box_centre": search_box.centre, "box_half_width": search_box.half, "cma_initial_step": search_box.cma_step, "search_budget": search_box.budget, "arms": arms}),
                    );
                }
                report.insert(
                    fixture.name.clone(),
                    json!({"reference": fixture.reference, "truth": fixture.centre, "labels": labels_of(&fixture.chart), "observed": points, "time_bins": edges, "scenarios": scenarios}),
                );
            }
            let mut report = json!({"development_start": 0, "fixtures": report});
            evidence_provenance::stamp(&mut report, &root());
            let name = match &args.fixture {
                Some(f) => format!("comparison_pilot_{f}.json"),
                None => "comparison_pilot.json".into(),
            };
            std::fs::write(
                root().join("validation/global_start/reports").join(name),
                serde_json::to_string_pretty(&report).unwrap() + "\n",
            )
            .unwrap();
        }
        "wide_calibrate" => {
            // Amendment 4: the equal-work rule on the development box (the pilot's wide box).
            let names = comparison_names(&protocol, &args.fixture);
            let only: Vec<&str> = names.iter().map(String::as_str).collect();
            let fixtures = load_fixtures(&protocol, &gate, &only, &runtime);
            let path = root().join(format!(
                "validation/global_start/reports/comparison_wide_calibration{}.json",
                if args.limit.is_some() { "_limited" } else { "" }
            ));
            let mut calibration: BTreeMap<String, Value> = match std::fs::read(&path) {
                Ok(bytes) => serde_json::from_slice(&bytes).unwrap(),
                Err(_) => BTreeMap::new(),
            };
            for key in ["head", "working_tree_dirty"] {
                calibration.remove(key);
            }
            for fixture in &fixtures {
                let search_box = SearchBox::wide(fixture);
                let reference =
                    wide_arm(fixture, &search_box, "multistart", 8, 306, true, &runtime);
                let target = reference["work"].as_f64().unwrap();
                output.write(json!({"fixture": fixture.name, "set": "wide_development", "start": 0, "arm": "multistart", "result": reference}));
                let mut budgets = BTreeMap::new();
                for arm in ["gage_full", "cma_ipop"] {
                    let unpolished = wide_arm(fixture, &search_box, arm, 200, 306, false, &runtime);
                    let polished = wide_arm(fixture, &search_box, arm, 200, 306, true, &runtime);
                    let search = unpolished["work"].as_f64().unwrap();
                    let c = search / unpolished["candidates"].as_f64().unwrap_or(200.0).max(1.0);
                    let p = (polished["work"].as_f64().unwrap() - search).max(0.0);
                    let first = (((target - p) / c).round() as i64).clamp(40, 20_000) as usize;
                    output.write(json!({"fixture": fixture.name, "set": "wide_development", "start": 0, "arm": arm, "budget": 200, "unpolished": unpolished, "result": polished}));
                    // A search's work per candidate is not constant in its budget, so the first
                    // budget is run once, polished, and scaled by the work it took.
                    let check = wide_arm(fixture, &search_box, arm, first, 306, true, &runtime);
                    let used = check["work"].as_f64().unwrap().max(1.0);
                    let budget =
                        ((first as f64 * target / used).round() as i64).clamp(40, 20_000) as usize;
                    output.write(json!({"fixture": fixture.name, "set": "wide_development", "start": 0, "arm": arm, "budget": first, "result": check}));
                    eprintln!(
                        "{} wide calibration {arm}: c {c:.0} p {p:.0} W2 {target} first {first} used {used} budget {budget}",
                        fixture.name
                    );
                    budgets.insert(
                        arm.to_string(),
                        json!({"budget": budget, "first_budget": first, "first_budget_work": used, "per_candidate_work": c, "polish_work": p}),
                    );
                }
                calibration.insert(
                    fixture.name.clone(),
                    json!({"target_work": target, "budgets": budgets, "reference": fixture.reference}),
                );
            }
            let mut report = json!(calibration);
            evidence_provenance::stamp(&mut report, &root());
            std::fs::write(&path, serde_json::to_string_pretty(&report).unwrap() + "\n").unwrap();
        }
        "wide_held_out" => {
            // Amendment 4: the held-out wide boxes, every arm from the box centre.
            let path = root().join(format!(
                "validation/global_start/reports/comparison_wide_calibration{}.json",
                if args.limit.is_some() { "_limited" } else { "" }
            ));
            let calibration: Value =
                serde_json::from_slice(&std::fs::read(&path).unwrap_or_else(|_| {
                    panic!(
                        "{} is missing: run --phase wide_calibrate first",
                        path.display()
                    )
                }))
                .unwrap();
            let names = comparison_names(&protocol, &args.fixture);
            let only: Vec<&str> = names.iter().map(String::as_str).collect();
            let fixtures = load_fixtures(&protocol, &gate, &only, &runtime);
            let count = (protocol["wide_confirmation"]["boxes_per_fixture"]
                .as_u64()
                .unwrap() as usize)
                .min(limit);
            for fixture in &fixtures {
                for k in 0..count {
                    let search_box = SearchBox::wide_keyed(
                        fixture,
                        &format!("global_start/wide_held_out/{}", fixture.name),
                        k,
                    );
                    let seed = 306 + 3000 + k as u64;
                    for arm in ["direct", "multistart", "gage_full", "cma_ipop"] {
                        let budget = calibration[&fixture.name]["budgets"][arm]["budget"]
                            .as_u64()
                            .map(|b| b as usize);
                        let result = wide_arm(
                            fixture,
                            &search_box,
                            arm,
                            budget.unwrap_or(0),
                            seed,
                            true,
                            &runtime,
                        );
                        eprintln!(
                            "{} wide box {k} {arm}: success {} gap {} work {} wall {:.1} s",
                            fixture.name,
                            result["success"],
                            result["gap"],
                            result["work"],
                            result["wall_seconds"].as_f64().unwrap_or(0.0)
                        );
                        output.write(json!({"fixture": fixture.name, "set": "wide_held_out", "start": k, "arm": arm, "budget": budget, "reference": fixture.reference, "box_centre": search_box.centre, "result": result}));
                    }
                }
            }
        }
        "stage_6" => {
            // The (k, V) fixture, gage_full with and without proven scale profiling.
            let fixtures = load_fixtures(&protocol, &gate, &["one_compartment_k_v"], &runtime);
            let fixture = &fixtures[0];
            let (count, seed, kind) = set("held_out_adverse");
            // The fixture is not in the calibration (no Sobol control is compared on it), so its
            // three arms share one fixed budget (protocol.json, amendment 1).
            let budget = 1_000;
            for index in 0..count {
                let start = start_point(fixture, &kind, seed, index);
                for (label, rule) in [
                    ("gage_full", None),
                    (
                        "gage_full_median_ratio",
                        Some(ScaleProfileRule::MedianRatio),
                    ),
                    (
                        "gage_full_likelihood_profile",
                        Some(ScaleProfileRule::LikelihoodProfile),
                    ),
                ] {
                    let result = run_arm(
                        fixture,
                        &start,
                        "gage_full",
                        Some(budget),
                        306 + 1000 + index as u64,
                        1000 + index,
                        &runtime,
                        radius,
                        |request| {
                            if let (SearchAlgorithm::Gage(spec), Some(rule)) =
                                (&mut request.algorithm, rule)
                            {
                                spec.engineering.scale_profile = Some(ScaleProfileSpec {
                                    target: CoordinateTarget::parameter("V"),
                                    rule,
                                });
                            }
                        },
                    );
                    eprintln!(
                        "kv {index} {label}: success {} gap {}",
                        result["success"], result["gap"]
                    );
                    output.write(json!({"fixture": fixture.name, "set": "stage_6", "start": index, "arm": label, "budget": budget, "reference": fixture.reference, "result": result}));
                }
            }
        }
        "prover" => {
            // Stage 6's prover on every fixture: which structural parameters it proves a pure
            // output scale, and why it refuses the rest.
            let mut fixtures = BTreeMap::new();
            for spec in protocol["fixtures"].as_array().unwrap() {
                let name = spec["name"].as_str().unwrap();
                let package = if name == "one_compartment_k_v" {
                    kv_fixture().0
                } else {
                    load_package(spec["model"].as_str().unwrap())
                };
                let model = &package.scientific_model;
                let verdicts: BTreeMap<String, Value> = model
                    .parameters
                    .iter()
                    .filter(|p| serde_json::to_value(p.role).unwrap() == json!("structural"))
                    .map(|p| {
                        let verdict = match mantra_model::scale_separation::prove_scale_separation(
                            model, &p.id.0,
                        ) {
                            Ok(proof) => json!({"proven": proof}),
                            Err(reason) => json!({"refused": reason}),
                        };
                        (p.id.0.clone(), verdict)
                    })
                    .collect();
                let proven = verdicts
                    .values()
                    .filter(|v| v.get("proven").is_some())
                    .count();
                eprintln!(
                    "{name}: {proven} of {} structural parameters proven",
                    verdicts.len()
                );
                fixtures.insert(
                    name.to_string(),
                    json!({"proven": proven, "parameters": verdicts}),
                );
            }
            let mut report = json!({"fixtures": fixtures});
            evidence_provenance::stamp(&mut report, &root());
            std::fs::write(
                root().join("validation/global_start/reports/scale_separation.json"),
                serde_json::to_string_pretty(&report).unwrap() + "\n",
            )
            .unwrap();
        }
        other => panic!("unknown phase {other}"),
    }
}
