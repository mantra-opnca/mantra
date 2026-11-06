//! Prepares a benchmark's data (issue #86): the synthetic cohort and its identifiability check,
//! timed apart from every arm.

use crate::preflight::{preflight, PreflightRecord, PreflightVerdict};
use crate::refusal::Refusal;
use crate::report::DataRecord;
use crate::request::{FitBenchmarkRequest, SyntheticSpec};
use crate::synthetic::{generate, GenerateInputs, SyntheticError};
use mantra_data::{CanonicalEventDocument, SegmentedPopulation};
use mantra_engine::LatentStructure;
use mantra_identifiability::Lineage;
use mantra_model::{ExecutableModelPlan, RuntimePolicy};
use std::time::Instant;

/// A synthetic benchmark's data, owned: what [`crate::Prepared`] borrows.
pub struct SyntheticPrepared {
    pub population: SegmentedPopulation,
    /// The plan the fits start from.
    pub start_plan: ExecutableModelPlan,
    pub data: DataRecord,
    pub preflight: Option<PreflightRecord>,
    /// Set when simulation tasks failed: the cohort is not fitted.
    pub unusable_reason: Option<String>,
    pub preparation_seconds: f64,
}

/// A synthetic benchmark refused before timing: the refusals, and the data and check that led to
/// them, where they exist.
#[derive(Debug)]
pub struct SyntheticRefusal {
    pub refusals: Vec<Refusal>,
    pub preflight: Option<PreflightRecord>,
    pub data: Option<DataRecord>,
}

/// What a synthetic benchmark is prepared from.
pub struct SyntheticSource<'a> {
    pub request: &'a FitBenchmarkRequest,
    pub spec: &'a SyntheticSpec,
    pub template: &'a CanonicalEventDocument,
    pub truth_plan: &'a ExecutableModelPlan,
    pub start_package_plan: Option<&'a ExecutableModelPlan>,
    pub policy: &'a RuntimePolicy,
    pub structure: LatentStructure,
    /// The objective the fit minimizes, by name, and whether the preflight's operator is the one
    /// for it.
    pub objective: &'a str,
    pub objective_supported: bool,
}

/// Generates the cohort, checks it, and refuses what must not be timed.
///
/// `Err` carries the refusals: a template that cannot be replicated, a perturbation without a
/// declared scale, a rank-deficient design, or a check that could not label the cohort where the
/// request did not allow an unlabelled one. The check's record rides with the refusal.
pub fn prepare_synthetic(
    source: SyntheticSource<'_>,
) -> Result<SyntheticPrepared, Box<SyntheticRefusal>> {
    let started = Instant::now();
    let generated = generate(GenerateInputs {
        spec: source.spec,
        seed: source.request.seed,
        template: source.template,
        truth_plan: source.truth_plan,
        start_package_plan: source.start_package_plan,
        policy: source.policy,
        structure: source.structure,
    });
    let synthetic = match generated {
        Ok(synthetic) => synthetic,
        Err(SyntheticError::Refused(refusal)) => {
            return Err(Box::new(SyntheticRefusal {
                refusals: vec![refusal],
                preflight: None,
                data: None,
            }))
        }
        Err(SyntheticError::SimulationFailed(record)) => {
            let reason = format!(
                "synthetic_simulation_failed: {} of {} simulation tasks failed ({}); the cohort is \
                 not shrunk and no fit ran",
                record.simulation.failed,
                record.simulation.tasks,
                record.simulation.failures.join("; ")
            );
            let data = DataRecord {
                mode: "synthetic".into(),
                subjects: record.subjects_generated,
                records: 0,
                events_fingerprint: String::new(),
                synthetic: Some(*record),
            };
            return Ok(SyntheticPrepared {
                population: SegmentedPopulation {
                    subjects: Vec::new(),
                    total_records: 0,
                    declarations: Default::default(),
                },
                start_plan: source.truth_plan.clone(),
                data,
                preflight: None,
                unusable_reason: Some(reason),
                preparation_seconds: started.elapsed().as_secs_f64(),
            });
        }
    };
    let data = DataRecord {
        mode: "synthetic".into(),
        subjects: synthetic.population.subjects.len(),
        records: synthetic.population.total_records,
        events_fingerprint: synthetic.record.cohort_fingerprint.clone(),
        synthetic: Some(synthetic.record.clone()),
    };
    let request_hash = mantra_data::canonical_hash(&crate::preflight::preflight_request(
        &source.spec.identifiability,
    ))
    .unwrap_or_default();
    let record = preflight(
        &synthetic.generative_plan,
        &synthetic.population,
        &source.spec.identifiability,
        source.objective,
        source.objective_supported,
        source.policy,
        Lineage {
            model_hash: synthetic.record.generative_model_hash.clone(),
            event_fingerprint: synthetic.record.cohort_fingerprint.clone(),
            request_hash,
            fitted_model_hash: None,
            engine_version: env!("CARGO_PKG_VERSION").to_string(),
        },
    );
    match record.verdict {
        PreflightVerdict::RankDeficient => {
            return Err(Box::new(SyntheticRefusal {
                refusals: vec![Refusal {
                    code: "synthetic_design_rank_deficient".into(),
                    message: format!(
                        "the synthetic design is rank deficient at the generating truth: the \
                         {} has {} null direction(s) among {} free coordinate(s)",
                        record.operator,
                        record
                            .spectrum
                            .as_ref()
                            .map_or(0, |spectrum| spectrum.null_dimension),
                        record.free_coordinates.len()
                    ),
                }],
                preflight: Some(record),
                data: Some(data),
            }));
        }
        PreflightVerdict::Indeterminate | PreflightVerdict::Unsupported
            if !source.spec.allow_unverified_identifiability =>
        {
            return Err(Box::new(SyntheticRefusal {
                refusals: vec![Refusal {
                    code: "synthetic_identifiability_unverified".into(),
                    message: format!(
                        "the local identifiability check could not label the cohort ({:?}: {}); \
                         set data.allow_unverified_identifiability to time it unlabelled",
                        record.verdict,
                        record
                            .unavailable_reason
                            .clone()
                            .unwrap_or_else(|| "indeterminate".into())
                    ),
                }],
                preflight: Some(record),
                data: Some(data),
            }));
        }
        _ => {}
    }
    Ok(SyntheticPrepared {
        population: synthetic.population,
        start_plan: synthetic.start_plan,
        data,
        preflight: Some(record),
        unusable_reason: None,
        preparation_seconds: started.elapsed().as_secs_f64(),
    })
}
