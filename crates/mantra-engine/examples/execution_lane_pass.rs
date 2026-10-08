//! What a lane pass costs against the per-subject pass (issue #17, stage 3).
//!
//! The joint second-order pass of every subject of a population, at fixed random effects, through
//! `mantra_engine::lane_passes::joint_second_order_sensitivities`: once through the per-subject
//! function and once at each instantiated lane count, on one thread. The passes are interleaved
//! and repeated; the report keeps every sample, the number of passes a lane pass computed, and
//! whether each lane count returned the per-subject function's bits.
//!
//! This times the pass alone, with its seeds and its read-out, not a fit: it is the measurement
//! that says whether lanes are worth wiring into a caller on this machine.
//!
//! Writes `validation/execution/reports/execution_lane_pass.json`. Run it on an idle machine.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_engine::covariates::{bind_series_backed_covariates, bind_subject_covariates};
use mantra_engine::lane_passes::{joint_second_order_sensitivities, SubjectPass, LANE_COUNTS};
use mantra_engine::{prepared, PredictionJointSecondOrderSensitivity};
use mantra_model::{load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy};
use serde_json::{json, Value};

const REPETITIONS: usize = 15;

/// (name, model, events).
const CASES: [(&str, &str, &str); 3] = [
    (
        "300 subjects, 56,401 records, no covariate",
        "validation/large_scale/fixtures/sparse_multidose_study_initial.model.json",
        "validation/large_scale/fixtures/sparse_multidose_study.events.json",
    ),
    (
        "60 subjects, a covariate per subject",
        "validation/covariates/fixtures/initial_covariate.model.json",
        "validation/covariates/fixtures/population.events.json",
    ),
    (
        "8 subjects of one shape",
        "validation/basic/fixtures/simple_initial.model.json",
        "validation/basic/fixtures/simple_population.events.json",
    ),
];

fn load(root: &Path, model: &str, events: &str) -> (ExecutableModelPlan, SegmentedPopulation) {
    let plan = load_model_package(&fs::read(root.join(model)).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap();
    let population = compile_event_document(
        &load_event_document(&fs::read(root.join(events)).unwrap())
            .unwrap()
            .document,
    )
    .unwrap();
    let plan = bind_series_backed_covariates(plan, &population.declarations).unwrap();
    (plan, population)
}

/// Every number of every row, with every NaN one value.
fn bits(results: &[mantra_types::Result<Vec<PredictionJointSecondOrderSensitivity>>]) -> Vec<u64> {
    let mut out = Vec::new();
    for rows in results {
        for row in rows.as_ref().expect("the pass of every subject succeeds") {
            for value in std::iter::once(row.prediction.prediction)
                .chain(row.gradient.iter().copied())
                .chain(row.hessian.iter().flatten().copied())
            {
                out.push(if value.is_nan() {
                    f64::NAN.to_bits()
                } else {
                    value.to_bits()
                });
            }
        }
    }
    out
}

fn median(samples: &[f64]) -> f64 {
    let mut sorted = samples.to_vec();
    sorted.sort_by(f64::total_cmp);
    sorted[sorted.len() / 2]
}

fn main() {
    let root: PathBuf = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let solver = GenericOdeSolverPolicy::default();
    let mut cases = Vec::new();
    for (name, model, events) in CASES {
        let (plan, population) = load(&root, model, events);
        let plans: Vec<ExecutableModelPlan> = population
            .subjects
            .iter()
            .map(|subject| {
                bind_subject_covariates(&plan, subject)
                    .unwrap()
                    .unwrap_or_else(|| plan.clone())
            })
            .collect();
        let etas: Vec<Vec<f64>> = (0..population.subjects.len())
            .map(|subject| {
                (0..plan.eta_dimension())
                    .map(|i| 0.02 * (subject % 7) as f64 - 0.05 * (i as f64 + 1.0))
                    .collect()
            })
            .collect();
        let passes: Vec<SubjectPass<'_>> = population
            .subjects
            .iter()
            .zip(&plans)
            .zip(&etas)
            .map(|((subject, model), eta)| SubjectPass {
                model,
                subject,
                eta,
            })
            .collect();
        // One lane count of 1 is the per-subject function; the others are lane passes.
        let lane_counts: Vec<usize> = std::iter::once(1).chain(LANE_COUNTS).collect();
        let mut samples: Vec<Vec<f64>> = lane_counts.iter().map(|_| Vec::new()).collect();
        let mut in_lanes = vec![0usize; lane_counts.len()];
        let mut identical = vec![true; lane_counts.len()];
        let mut width = 0;
        prepared::region(&population.subjects, Some(1), || {
            let reference = bits(
                &joint_second_order_sensitivities(&population.subjects, &passes, 1, solver).results,
            );
            for repetition in 0..REPETITIONS + 1 {
                for (slot, &lanes) in lane_counts.iter().enumerate() {
                    let started = Instant::now();
                    let batch = joint_second_order_sensitivities(
                        &population.subjects,
                        &passes,
                        lanes,
                        solver,
                    );
                    let elapsed = started.elapsed().as_secs_f64();
                    // The first round builds the streams and the columns; it is not kept.
                    if repetition > 0 {
                        samples[slot].push(elapsed);
                    }
                    in_lanes[slot] = batch.in_lanes;
                    identical[slot] &= bits(&batch.results) == reference;
                    width = batch.results[0].as_ref().unwrap()[0].gradient.len();
                }
            }
        })
        .unwrap();
        let scalar = median(&samples[0]);
        let rows: Vec<Value> = lane_counts
            .iter()
            .enumerate()
            .map(|(slot, &lanes)| {
                json!({
                    "lanes": lanes,
                    "passes_in_lanes": in_lanes[slot],
                    "median_s": median(&samples[slot]),
                    "speedup": scalar / median(&samples[slot]),
                    "identical_to_per_subject": identical[slot],
                    "samples_s": samples[slot],
                })
            })
            .collect();
        println!(
            "{name}: width {width}; {}",
            rows.iter()
                .map(|row| format!(
                    "{} lanes {:.2} ms ({:.2}x, {} in lanes, identical {})",
                    row["lanes"],
                    row["median_s"].as_f64().unwrap() * 1e3,
                    row["speedup"].as_f64().unwrap(),
                    row["passes_in_lanes"],
                    row["identical_to_per_subject"]
                ))
                .collect::<Vec<_>>()
                .join("; ")
        );
        cases.push(json!({
            "case": name,
            "model": model,
            "events": events,
            "subjects": population.subjects.len(),
            "width": width,
            "rows": rows,
        }));
    }
    let report = json!({
        "issue": 17,
        "description": "The joint second-order pass of every subject at fixed random effects, \
                        through the per-subject function (lanes 1) and through lane passes, one \
                        thread, medians with raw samples.",
        "repetitions": REPETITIONS,
        "cases": cases,
    });
    let out = root.join("validation/execution/reports/execution_lane_pass.json");
    fs::write(&out, serde_json::to_string_pretty(&report).unwrap() + "\n").unwrap();
    println!("wrote {}", out.display());
}
