//! Segmented IOV at scale (issue #293): the `SegmentedIovMixtureLaplace` closure and fit on a
//! 300-subject cohort of the calibration study's base design
//! (`validation/large_scale/fixtures/segmented_iov_cohort.*`, simulated by
//! `validation/scripts/generate_segmented_iov_cohort.py` with numpy, never MANTRA's simulator).
//!
//! - a strong-scaling sweep of one exact closure evaluation (value, gradient and Hessian, every
//!   subject's every segmentation) over thread counts, bitwise compared with one thread;
//! - the fit at one thread and at every thread, bitwise compared, and its recovery of the truth;
//! - the cost by the number of segmentations: `Kmax` from 1 to 3 on the doses and on every record
//!   as candidates, one closure each;
//! - under `--features memory-benchmark`, the peak live Rust heap of one closure and of the fit.
//!
//! Writes `validation/parallel/reports/segmented_iov_scaling[_memory].json`.
//!
//!     cargo run --release -p mantra-fit --example segmented_iov_scaling

use std::fs;
use std::path::Path;
use std::time::Instant;

use mantra_data::{compile_events, load_event_document, SegmentedPopulation};
use mantra_engine::segmentation::{CandidateRecordKind, CandidateRule, SegmentationRequest};
use mantra_fit::segmented_fit::{fit_segmented, SegmentedFitConfig};
use mantra_fit::FitConfig;
use mantra_information::segmented_mixture_closure::{
    population_segmented_closure, SegmentedDerivatives, SegmentedPopulationClosure,
};
use mantra_model::{load_model_package, ExecutableModelPlan, ModelPackage, RuntimePolicy};
use serde_json::{json, Value};

const REPETITIONS: usize = 3;

#[path = "../../support/evidence_provenance.rs"]
mod evidence_provenance;

#[cfg(feature = "memory-benchmark")]
#[path = "support/heap.rs"]
mod heap;

#[cfg(feature = "memory-benchmark")]
#[global_allocator]
static GLOBAL_ALLOCATOR: heap::TrackingAllocator = heap::TrackingAllocator;

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    values[values.len() / 2]
}

fn policy(threads: usize) -> RuntimePolicy {
    RuntimePolicy {
        num_threads: Some(threads),
        ..RuntimePolicy::default()
    }
}

fn closure(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    request: &SegmentationRequest,
    threads: usize,
) -> SegmentedPopulationClosure {
    let policy = policy(threads);
    mantra_engine::prepared::region(&population.subjects, policy.num_threads, || {
        population_segmented_closure(
            plan,
            population,
            &request.support,
            &policy,
            SegmentedDerivatives::Hessian,
            None,
        )
    })
    .expect("a region")
    .expect("the closure")
}

/// The largest absolute difference of every number a closure returns, against another's.
fn closure_difference(a: &SegmentedPopulationClosure, b: &SegmentedPopulationClosure) -> f64 {
    let mut worst = (a.objective - b.objective).abs();
    for (x, y) in a.gradient.iter().zip(&b.gradient) {
        worst = worst.max((x - y).abs());
    }
    for (row_a, row_b) in a.hessian.iter().zip(&b.hessian) {
        for (x, y) in row_a.iter().zip(row_b) {
            worst = worst.max((x - y).abs());
        }
    }
    worst
}

fn segmentations(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    request: &SegmentationRequest,
) -> u64 {
    let process = plan
        .occasion_block
        .as_ref()
        .and_then(|b| b.inferred())
        .expect("an inferred occasion block");
    population
        .subjects
        .iter()
        .map(|s| {
            mantra_engine::segmentation::enumerate_segmentations(s, process, &request.support)
                .expect("enumerated")
                .admissible_by_count
                .iter()
                .sum::<u64>()
        })
        .sum()
}

/// The plan with `max_breakpoints = k_max` and a uniform fixed count law.
fn with_k_max(package: &ModelPackage, k_max: usize) -> ExecutableModelPlan {
    let mut value = serde_json::to_value(package).unwrap();
    let level = &mut value["scientific_model"]["random_effects"][1]["level"]["inferred_occasion"];
    level["max_breakpoints"] = json!(k_max);
    level["count_law"] =
        json!({"kind": "fixed", "probabilities": vec![1.0 / (k_max + 1) as f64; k_max + 1]});
    load_model_package(&serde_json::to_vec(&value).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn estimates(model: &mantra_model::ScientificModel) -> Value {
    let mut out = serde_json::Map::new();
    for p in &model.parameters {
        out.insert(p.id.0.clone(), json!(p.value));
    }
    for block in &model.random_effects {
        let name = if block.id.0 == "IIV" { "omega2" } else { "pi2" };
        out.insert(name.into(), json!(block.covariance[0][0]));
    }
    Value::Object(out)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let fixtures = root.join("validation/large_scale/fixtures");
    let read = |name: &str| fs::read(fixtures.join(format!("segmented_iov_cohort.{name}.json")));
    let package = load_model_package(&read("model")?)?.package;
    let plan = package.compile()?;
    let population = compile_events(&load_event_document(&read("events")?)?.document.records)?;
    let request: SegmentationRequest = serde_json::from_slice(&read("segmentation-request")?)?;
    let truth: Value = serde_json::from_slice(&read("truth")?)?;
    let reports = root.join("validation/parallel/reports");

    #[cfg(feature = "memory-benchmark")]
    return memory(&plan, &population, &request, &reports);
    #[cfg(not(feature = "memory-benchmark"))]
    timing(&package, &plan, &population, &request, &truth, &reports)
}

/// The peak live Rust heap of one closure and of the fit, on one thread.
#[cfg(feature = "memory-benchmark")]
fn memory(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    request: &SegmentationRequest,
    reports: &Path,
) -> Result<(), Box<dyn std::error::Error>> {
    let (_, closure_memory) = heap::measure(|| closure(plan, population, request, 1));
    let config = SegmentedFitConfig {
        fit: FitConfig {
            max_iterations: 200,
            ..FitConfig::default()
        },
        request: request.clone(),
    };
    let (_, fit_memory) = heap::measure(|| fit_segmented(plan, population, &policy(1), &config));
    let mut report = json!({
        "schema": "mantra.validation.segmented-iov-scaling-memory/v1",
        "issue": 293,
        "threads": 1,
        "closure": closure_memory,
        "fit": fit_memory,
    });
    evidence_provenance::stamp(&mut report, &reports.join("../../.."));
    fs::write(
        reports.join("segmented_iov_scaling_memory.json"),
        serde_json::to_string_pretty(&report)? + "\n",
    )?;
    println!("{report}");
    Ok(())
}

/// The sweep, the two fits and the cost by the number of segmentations.
#[cfg(not(feature = "memory-benchmark"))]
fn timing(
    package: &ModelPackage,
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    request: &SegmentationRequest,
    truth: &Value,
    reports: &Path,
) -> Result<(), Box<dyn std::error::Error>> {
    let available = std::thread::available_parallelism().map_or(1, |n| n.get());
    let widest = available.min(14);
    let mut threads: Vec<usize> = [1, 2, 4, 8, 14]
        .into_iter()
        .filter(|&n| n < widest)
        .collect();
    threads.push(widest);
    // The sweep: one exact closure evaluation per repetition, bitwise against one thread.
    let reference = closure(plan, population, request, 1);
    let mut sweep = Vec::new();
    for &n in &threads {
        let mut samples = Vec::new();
        let mut difference = 0.0_f64;
        for _ in 0..REPETITIONS {
            let start = Instant::now();
            let evaluated = closure(plan, population, request, n);
            samples.push(start.elapsed().as_secs_f64());
            difference = difference.max(closure_difference(&evaluated, &reference));
        }
        println!(
            "closure on {n} threads: {:.3} s, difference {difference:e}",
            median(samples.clone())
        );
        sweep.push(
            json!({"threads": n, "median_s": median(samples.clone()), "samples_s": samples,
                          "max_abs_difference_from_one_thread": difference}),
        );
    }

    // The fit, on one thread and on every thread.
    let config = SegmentedFitConfig {
        fit: FitConfig {
            max_iterations: 200,
            ..FitConfig::default()
        },
        request: request.clone(),
    };
    let mut fits = Vec::new();
    for &n in &[1, widest] {
        let start = Instant::now();
        let fit = fit_segmented(plan, population, &policy(n), &config)?;
        let seconds = start.elapsed().as_secs_f64();
        println!(
            "fit on {n} threads: {seconds:.1} s, objective {}",
            fit.objective
        );
        fits.push((n, seconds, fit));
    }
    let (_, _, one) = &fits[0];
    let (_, _, all) = &fits[1];
    let identical = one.objective.to_bits() == all.objective.to_bits()
        && serde_json::to_string(&one.model)? == serde_json::to_string(&all.model)?
        && one.iterations.len() == all.iterations.len();
    // The objective at the truth, for objective recovery: the fit should not be above it.
    let values = &truth["values"];
    let mut truth_package = package.clone();
    for p in &mut truth_package.scientific_model.parameters {
        p.value = values[&p.id.0].as_f64().expect("a true value");
    }
    for block in &mut truth_package.scientific_model.random_effects {
        let key = if block.id.0 == "IIV" { "omega2" } else { "pi2" };
        block.covariance = vec![vec![values[key].as_f64().unwrap()]];
    }
    let at_truth = closure(&truth_package.compile()?, population, request, widest).objective;

    // The cost by the number of segmentations.
    let mut cost = Vec::new();
    for (support, kinds) in [
        ("doses", vec![CandidateRecordKind::Dose]),
        (
            "every_record",
            vec![CandidateRecordKind::Dose, CandidateRecordKind::Observation],
        ),
    ] {
        for k_max in 1..=3 {
            let mut wide = request.clone();
            wide.support.candidates = CandidateRule::BeforeRecords {
                kinds: kinds.clone(),
            };
            wide.support.max_configurations = 10_000;
            let plan_k = with_k_max(package, k_max);
            let count = segmentations(&plan_k, population, &wide);
            let start = Instant::now();
            closure(&plan_k, population, &wide, widest);
            let seconds = start.elapsed().as_secs_f64();
            println!("{support} Kmax {k_max}: {count} segmentations, {seconds:.2} s");
            cost.push(json!({"candidates": support, "max_breakpoints": k_max,
                             "segmentations": count, "closure_s": seconds,
                             "per_segmentation_ms": 1e3 * seconds / count as f64}));
        }
    }

    let mut report = json!({
        "schema": "mantra.validation.segmented-iov-scaling/v1",
        "issue": 293,
        "objective": "SegmentedIovMixtureLaplace",
        "cohort": {"subjects": population.subjects.len(),
                   "records": population.subjects.iter().map(|s| s.events.len()).sum::<usize>(),
                   "segmentations": segmentations(plan, population, request),
                   "true_counts": truth["segmentations"].as_array().map(|s| {
                       let mut counts = [0usize; 3];
                       for subject in s { counts[subject["count"].as_u64().unwrap() as usize] += 1; }
                       counts
                   })},
        "hardware": {"available_parallelism": available, "widest_threads": widest,
                     "arch": std::env::consts::ARCH, "os": std::env::consts::OS},
        "closure_sweep": sweep,
        "fits": fits.iter().map(|(n, seconds, fit)| json!({
            "threads": n, "seconds": seconds, "objective": fit.objective,
            "converged": fit.converged, "iterations": fit.iterations.len(),
            "estimates": estimates(&fit.model),
        })).collect::<Vec<_>>(),
        "fit_bitwise_identical": identical,
        "objective_at_truth": at_truth,
        "truth": values,
        "cost_by_segmentations": cost,
    });
    evidence_provenance::stamp(&mut report, &reports.join("../../.."));
    fs::write(
        reports.join("segmented_iov_scaling.json"),
        serde_json::to_string_pretty(&report)? + "\n",
    )?;
    Ok(())
}
