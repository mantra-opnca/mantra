//! What a lane pass costs against the per-subject pass (issue #17, stage 3).
//!
//! The joint second-order pass and the joint fourth-order pass of every subject of a population,
//! at fixed random effects, through `mantra_engine::lane_passes`: once through the per-subject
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

use mantra_data::{compile_event_document, load_event_document, EventKind, SegmentedPopulation};
use mantra_engine::covariates::{bind_series_backed_covariates, bind_subject_covariates};
use mantra_engine::lane_passes::{
    joint_higher_order_sensitivities, joint_second_order_sensitivities, SubjectPass, LANE_COUNTS,
};
use mantra_engine::{
    prepared, PredictionJointHigherOrderSensitivity, PredictionJointSecondOrderSensitivity,
};
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy, GradingPolicy,
};
use mantra_types::SubjectId;
use serde_json::{json, Value};

const SECOND_ORDER_REPETITIONS: usize = 15;
const FOURTH_ORDER_REPETITIONS: usize = 7;

/// (name, model, events, copies): with more than one copy, the population is the events' subjects
/// that many times over, each copy under its own subject ids and at its own dose level.
const CASES: [(&str, &str, &str, usize); 9] = [
    (
        "300 subjects, 56,401 records, no covariate",
        "validation/large_scale/fixtures/sparse_multidose_study_initial.model.json",
        "validation/large_scale/fixtures/sparse_multidose_study.events.json",
        1,
    ),
    (
        "60 subjects, a covariate per subject",
        "validation/covariates/fixtures/initial_covariate.model.json",
        "validation/covariates/fixtures/population.events.json",
        1,
    ),
    (
        "8 subjects of one shape",
        "validation/basic/fixtures/simple_initial.model.json",
        "validation/basic/fixtures/simple_population.events.json",
        1,
    ),
    (
        "16 subjects, two compartments and a depot",
        "validation/optimizer_scaling/fixtures/tier4_2cmt_mammillary_initial.model.json",
        "validation/optimizer_scaling/fixtures/tier4_2cmt_mammillary.events.json",
        1,
    ),
    (
        "16 subjects, three compartments and a depot",
        "validation/optimizer_scaling/fixtures/tier5_3cmt_mammillary_initial.model.json",
        "validation/optimizer_scaling/fixtures/tier5_3cmt_mammillary.events.json",
        1,
    ),
    (
        "16 subjects, Michaelis-Menten elimination (one subject at 16 dose levels)",
        "fixtures/one_compartment_michaelis_menten_multi_dose.model.json",
        "fixtures/one_compartment_michaelis_menten_multi_dose.events.json",
        16,
    ),
    (
        "16 subjects, zero-order elimination (one subject at 16 dose levels)",
        "fixtures/one_compartment_zero_order_elimination_multi_dose.model.json",
        "fixtures/one_compartment_zero_order_elimination_multi_dose.events.json",
        16,
    ),
    (
        "16 subjects, a matrix exponential of two compartments (one subject at 16 dose levels)",
        "fixtures/two_compartment_matrix_exponential.model.json",
        "fixtures/two_compartment_matrix_exponential.events.json",
        16,
    ),
    (
        "12 subjects, a matrix exponential of seven compartments, two endpoints",
        "validation/multi_endpoint/fixtures/parent_metabolite_two_endpoint_initial.model.json",
        "validation/multi_endpoint/fixtures/parent_metabolite_two_endpoint.population.events.json",
        1,
    ),
];

fn load(
    root: &Path,
    model: &str,
    events: &str,
    copies: usize,
) -> (ExecutableModelPlan, SegmentedPopulation) {
    let plan = load_model_package(&fs::read(root.join(model)).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap();
    let mut document = load_event_document(&fs::read(root.join(events)).unwrap())
        .unwrap()
        .document;
    if copies > 1 {
        let once = std::mem::take(&mut document.records);
        for copy in 0..copies {
            for record in &once {
                let mut record = record.clone();
                record.subject = SubjectId(format!("{}-{copy:02}", record.subject.0));
                record.source_row = document.records.len();
                // A loaded document's doses are unified records, whatever it was written as.
                let EventKind::Dose {
                    amount: Some(amount),
                    ..
                } = &mut record.event
                else {
                    document.records.push(record);
                    continue;
                };
                *amount *= 1.0 + 0.1 * copy as f64;
                document.records.push(record);
            }
        }
    }
    let population = compile_event_document(&document).unwrap();
    let plan = bind_series_backed_covariates(plan, &population.declarations).unwrap();
    (plan, population)
}

/// A number's bits, with every NaN one value.
fn bits_of(value: f64) -> u64 {
    if value.is_nan() {
        f64::NAN.to_bits()
    } else {
        value.to_bits()
    }
}

/// Every number of every second-order row.
fn second_order_bits(
    results: &[mantra_types::Result<Vec<PredictionJointSecondOrderSensitivity>>],
) -> Vec<u64> {
    let mut out = Vec::new();
    for rows in results {
        for row in rows.as_ref().expect("the pass of every subject succeeds") {
            out.extend(
                std::iter::once(row.prediction.prediction)
                    .chain(row.gradient.iter().copied())
                    .chain(row.hessian.iter().flatten().copied())
                    .map(bits_of),
            );
        }
    }
    out
}

/// Every number of every fourth-order row.
fn fourth_order_bits(
    results: &[mantra_types::Result<Vec<PredictionJointHigherOrderSensitivity>>],
) -> Vec<u64> {
    let mut out = Vec::new();
    for rows in results {
        for row in rows.as_ref().expect("the pass of every subject succeeds") {
            let dual = &row.dual;
            out.extend(
                std::iter::once(dual.value)
                    .chain(dual.d1.iter().copied())
                    .chain(dual.d2.as_flat_slice().iter().copied())
                    .chain(dual.d3.as_packed_slice().iter().copied())
                    .chain(dual.d4.as_packed_slice().iter().copied())
                    .map(bits_of),
            );
        }
    }
    out
}

/// A batch at a lane count: how many passes ran in lanes, every number returned, and the width
/// of the pass.
type TimedPass<'a> = dyn Fn(usize) -> (usize, Vec<u64>, usize) + Sync + 'a;

fn median(samples: &[f64]) -> f64 {
    let mut sorted = samples.to_vec();
    sorted.sort_by(f64::total_cmp);
    sorted[sorted.len() / 2]
}

fn main() {
    let root: PathBuf = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let solver = GenericOdeSolverPolicy::default();
    let mut cases = Vec::new();
    for (name, model, events, copies) in CASES {
        let (plan, population) = load(&root, model, events, copies);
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
        let subjects = &population.subjects;
        let second_order = |lanes: usize| {
            let batch = joint_second_order_sensitivities(subjects, &passes, lanes, solver);
            let width = batch.results[0].as_ref().unwrap()[0].gradient.len();
            (batch.in_lanes, second_order_bits(&batch.results), width)
        };
        let fourth_order = |lanes: usize| {
            let batch = joint_higher_order_sensitivities(
                subjects,
                &passes,
                4,
                GradingPolicy::Hessian,
                None,
                lanes,
                solver,
            );
            let width = batch.results[0].as_ref().unwrap()[0].dual.d1.len();
            (batch.in_lanes, fourth_order_bits(&batch.results), width)
        };
        let orders: [(&str, usize, &TimedPass<'_>); 2] = [
            ("second order", SECOND_ORDER_REPETITIONS, &second_order),
            (
                "fourth order, Hessian grading",
                FOURTH_ORDER_REPETITIONS,
                &fourth_order,
            ),
        ];
        for (order, repetitions, pass) in orders {
            let mut samples: Vec<Vec<f64>> = lane_counts.iter().map(|_| Vec::new()).collect();
            let mut in_lanes = vec![0usize; lane_counts.len()];
            let mut identical = vec![true; lane_counts.len()];
            let mut width = 0;
            prepared::region(subjects, Some(1), || {
                let reference = pass(1).1;
                for repetition in 0..repetitions + 1 {
                    for (slot, &lanes) in lane_counts.iter().enumerate() {
                        let started = Instant::now();
                        let (laned, bits, pass_width) = pass(lanes);
                        let elapsed = started.elapsed().as_secs_f64();
                        // The first round builds the streams and the columns; it is not kept.
                        if repetition > 0 {
                            samples[slot].push(elapsed);
                        }
                        in_lanes[slot] = laned;
                        identical[slot] &= bits == reference;
                        width = pass_width;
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
                "{name}, {order}: width {width}; {}",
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
                "pass": order,
                "model": model,
                "events": events,
                "subjects": population.subjects.len(),
                "width": width,
                "repetitions": repetitions,
                "rows": rows,
            }));
        }
    }
    let report = json!({
        "issue": 17,
        "description": "The joint second-order and fourth-order passes of every subject at fixed \
                        random effects, through the per-subject function (lanes 1) and through \
                        lane passes, one thread, medians with raw samples.",
        "cases": cases,
    });
    let out = root.join("validation/execution/reports/execution_lane_pass.json");
    fs::write(&out, serde_json::to_string_pretty(&report).unwrap() + "\n").unwrap();
    println!("wrote {}", out.display());
}
