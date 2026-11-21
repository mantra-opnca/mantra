//! Candidate studies (issue #237): the design template materialized for a candidate, and one
//! simulated study of it under a truth.
//!
//! Subjects are named `seq<k>/<index>` from the template subject of sequence `k`, so a candidate
//! with fewer subjects has the first subjects of one with more: the same subject draws the same
//! random effects in every candidate and under every truth (the streams are keyed by subject,
//! replicate and purpose, never by candidate or truth). Residual errors are drawn per subject in
//! record order, so they are shared only as far as two schedules share their first samples.

use mantra_data::{
    compile_event_document, CanonicalEventDocument, EventKind, EventRecord, SegmentedPopulation,
    SeriesValue,
};
use mantra_engine::SimulationConfig;
use mantra_model::{ExecutableModelPlan, RuntimePolicy};
use mantra_types::{MantraError, Result, SubjectId};

use crate::mie_be::request::CandidateSpec;
use mantra_evidence::mie_be::MieBeRequest;

/// The run id of every simulated study's streams.
pub const STUDY_RUN: &str = "mie-be-design-v1";

/// The candidate's study: each sequence's template subject repeated, its observations replaced
/// by the schedule after each dose.
pub fn materialize(
    template: &CanonicalEventDocument,
    candidate: &CandidateSpec,
    mie: &MieBeRequest,
) -> Result<CanonicalEventDocument> {
    let sequence_of = |records: &[&EventRecord]| -> Option<f64> {
        records.iter().find_map(|record| match &record.event {
            EventKind::CovariateValue {
                covariate,
                value: Some(SeriesValue::Number(value)),
                ..
            } if covariate == &mie.design.sequence.covariate => Some(*value),
            _ => None,
        })
    };
    let mut subjects: Vec<String> = Vec::new();
    for record in &template.records {
        if !subjects.contains(&record.subject.0) {
            subjects.push(record.subject.0.clone());
        }
    }
    let mut by_sequence = Vec::new();
    for level in &mie.design.sequence.levels {
        let matching: Vec<&String> = subjects
            .iter()
            .filter(|subject| {
                let records: Vec<&EventRecord> = template
                    .records
                    .iter()
                    .filter(|record| &&record.subject.0 == subject)
                    .collect();
                sequence_of(&records) == Some(level.value)
            })
            .collect();
        if matching.len() != 1 {
            return Err(MantraError::Validation(format!(
                "the design template has {} subjects of sequence {}; it holds one per sequence",
                matching.len(),
                level.value
            )));
        }
        by_sequence.push(matching[0].clone());
    }
    let mut document = template.clone();
    document.records.clear();
    let mut row = 0usize;
    for (index, (template_subject, count)) in by_sequence
        .iter()
        .zip(candidate.subjects_per_sequence)
        .enumerate()
    {
        let records: Vec<&EventRecord> = template
            .records
            .iter()
            .filter(|record| &record.subject.0 == template_subject)
            .filter(|record| !is_observation(&record.event))
            .collect();
        let doses: Vec<f64> = records
            .iter()
            .filter(|record| matches!(record.event, EventKind::Dose { .. }))
            .map(|record| record.time)
            .collect();
        for (dose, next) in doses.iter().zip(doses.iter().skip(1)) {
            if candidate
                .schedule
                .last()
                .is_some_and(|last| dose + last >= *next)
            {
                return Err(MantraError::Validation(format!(
                    "candidate `{}` samples past the next period's dose",
                    candidate.id
                )));
            }
        }
        for subject in 0..count {
            let id = SubjectId(format!("seq{index}/{subject:03}"));
            let mut add = |record: EventRecord| {
                document.records.push(EventRecord {
                    subject: id.clone(),
                    source_row: row,
                    ..record
                });
                row += 1;
            };
            for record in &records {
                add((*record).clone());
            }
            for dose in &doses {
                for offset in &candidate.schedule {
                    add(EventRecord {
                        nominal_time: None,
                        endpoint: None,
                        subject: id.clone(),
                        time: dose + offset,
                        order: Some(0),
                        source_row: 0,
                        event: EventKind::Observation { value: 0.0 },
                    });
                }
            }
        }
    }
    compile_event_document(&document)?;
    Ok(document)
}

fn is_observation(event: &EventKind) -> bool {
    matches!(
        event,
        EventKind::Observation { .. }
            | EventKind::CensoredObservation { .. }
            | EventKind::MissingObservation
    )
}

/// One simulated study of `population` (a materialized candidate) under `truth`: replicate
/// `replicate` of `replicates`, its observations drawn through the truth's own observation law.
pub fn simulate_study(
    truth: &ExecutableModelPlan,
    truth_hash: &str,
    population: &SegmentedPopulation,
    seed: u64,
    replicate: usize,
    replicates: usize,
    policy: &RuntimePolicy,
) -> Result<SegmentedPopulation> {
    let config = SimulationConfig {
        seed,
        replicates,
        run_id: Some(STUDY_RUN.into()),
        capture_failures: false,
        generic_ode_solver: policy.generic_ode_solver,
        ..SimulationConfig::default()
    };
    let range = replicate..replicate + 1;
    let report = if truth.occasion_block.is_some() {
        mantra_engine::simulate::simulate_population_occasion_aware_stochastic_replicates(
            std::slice::from_ref(truth),
            population,
            &config,
            policy,
            truth_hash,
            range,
        )?
    } else {
        mantra_engine::simulate::simulate_population_stochastic_replicates(
            std::slice::from_ref(truth),
            population,
            &config,
            policy,
            truth_hash,
            range,
        )?
    };
    if let Some(failure) = &report.simulation_failure {
        return Err(MantraError::Numerical(format!(
            "the study could not be simulated: {failure}"
        )));
    }
    mantra_information::monte_carlo::construct_replicate_population(
        truth,
        population,
        &report.records,
    )
}
