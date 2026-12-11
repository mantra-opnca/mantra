//! The segmentation report (issue #293, `mantra inspect-segmentation`): a segmented occasion
//! analysis at the plan's parameters, per subject.
//!
//! It echoes each candidate cut with its provenance and states `boundary_support =
//! compiled_record_cuts`: a cut lies before a compiled record, never inside an event-free
//! interval. Under `mixture` it reports the posterior over segmentations
//! (`SegmentedIovMixtureLaplace`); under `profile_map` the best segmentation per subject
//! (`SegmentedIovProfileMap`), its ties within the evaluation's resolution and its gap to the
//! mixture. Both analyses read the same evaluations, so both numbers are always reported; the
//! request names which is the analysis's objective. A profile is a comparator: its objective
//! carries no uncertainty of the selected segmentation.

use mantra_data::{EventKind, SegmentedPopulation};
use mantra_engine::conditional_objective_resolution;
use mantra_engine::occasions::SubjectOccasionSchedule;
use mantra_engine::segmentation::{CandidateCut, SegmentationAnalysis, SegmentationRequest};
use mantra_model::{ExecutableModelPlan, InadmissibleCount, RuntimePolicy};
use mantra_types::Result;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::segmented_mixture_closure::{
    inferred_process, population_segmented_closure, SegmentedDerivatives, SubjectSegmentedClosure,
    SEGMENTED_IOV_MIXTURE_LAPLACE_NAME,
};

/// The report's schema identifier.
pub const SEGMENTATION_REPORT_SCHEMA: &str = "mantra.segmentation-report/v1alpha1";

/// The profile analysis's name (issue #293): the best segmentation per subject, a comparator,
/// never `LaplaceContinuous` and never a marginal objective.
pub const SEGMENTED_IOV_PROFILE_MAP_NAME: &str = "SegmentedIovProfileMap";

/// What a cut can be placed at in this stage of issue #293.
pub const COMPILED_RECORD_CUTS: &str = "compiled_record_cuts";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SegmentationReport {
    pub schema_version: String,
    pub model_id: String,
    /// The analysis the request names, and its objective's name.
    pub analysis: SegmentationAnalysis,
    pub objective: String,
    /// `compiled_record_cuts`.
    pub boundary_support: String,
    pub max_breakpoints: u32,
    /// The count law's probabilities at the plan's parameters.
    pub count_probabilities: Vec<f64>,
    pub count_law_fitted: bool,
    pub inadmissible_count: InadmissibleCount,
    /// `sum_i -ln sum_S p(S) Laplace_S`.
    pub mixture_objective: f64,
    /// `sum_i -max_S [ln p(S) - nll_S]`.
    pub profile_objective: f64,
    pub subjects: Vec<SubjectSegmentationReport>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SubjectSegmentationReport {
    pub subject: String,
    pub candidates: Vec<CandidateCut>,
    /// `C(M, k)`, `k = 0..Kmax`.
    pub enumerated_by_count: Vec<u64>,
    /// `N_k`.
    pub admissible_by_count: Vec<u64>,
    /// The prior of `K` this subject's segmentations carry (renormalized over its admissible
    /// counts where the model says so).
    pub prior_by_count: Vec<f64>,
    pub posterior_by_count: Vec<f64>,
    /// Each candidate's posterior inclusion probability, in candidate order.
    pub inclusion: Vec<CutInclusion>,
    /// The segmentations of largest posterior, in decreasing order, with cumulative mass.
    pub top: Vec<RankedSegmentation>,
    /// `-sum_S P(S|y) ln P(S|y)`.
    pub entropy: f64,
    /// The segmentation of largest `ln p(S) - nll_S`, and those within the evaluation's
    /// resolution of it.
    pub map: MapSegmentation,
    pub mixture_nll: f64,
    pub profile_nll: f64,
    /// `profile_nll - mixture_nll`: what the profile leaves out of the sum (never negative).
    pub profile_gap: f64,
    /// The segments of the MAP segmentation.
    pub map_schedule: Vec<SegmentSummary>,
    /// Each declared series event, with the posterior probability of a cut at the first candidate
    /// at or after it. Descriptive: an inferred change is never read as caused by the series.
    pub series_events: Vec<SeriesEventMass>,
    /// Segmentations whose mode search did not converge, by fingerprint.
    pub unconverged: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CutInclusion {
    pub source_row: usize,
    pub time: f64,
    pub posterior: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RankedSegmentation {
    /// The cut records' source rows.
    pub cuts: Vec<usize>,
    pub count: usize,
    pub log_prior: f64,
    pub laplace_nll: f64,
    pub posterior: f64,
    pub cumulative: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct MapSegmentation {
    pub cuts: Vec<usize>,
    pub count: usize,
    pub posterior: f64,
    /// Other segmentations within the resolution of the MAP's `ln p(S) - nll_S`.
    pub ties: Vec<Vec<usize>>,
    /// The resolution ties were read at.
    pub tie_resolution: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SegmentSummary {
    pub segment: usize,
    pub start_time: f64,
    pub records: usize,
    pub doses: usize,
    pub included_observations: usize,
    pub informativeness: mantra_engine::occasions::OccasionInformativeness,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SeriesEventMass {
    pub source_row: usize,
    pub time: f64,
    pub series: String,
    /// `None` where no candidate lies at or after the event.
    pub cut_at_first_candidate_after: Option<f64>,
}

/// The report of `request` at the plan's parameters, the `top` segmentations of each subject listed.
pub fn segmentation_report(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    request: &SegmentationRequest,
    policy: &RuntimePolicy,
    top: usize,
) -> Result<SegmentationReport> {
    segmentation_report_seeded(model, population, request, policy, top, None)
}

/// [`segmentation_report`] with each segmentation's mode search started at `seeds` (issue #400:
/// a fit reports its segmentations at the modes its objective kept), or afresh with `None`.
pub fn segmentation_report_seeded(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    request: &SegmentationRequest,
    policy: &RuntimePolicy,
    top: usize,
    seeds: Option<&crate::segmented_mixture_closure::SegmentationModeCache>,
) -> Result<SegmentationReport> {
    let process = inferred_process(model, "inspect-segmentation")?;
    let closure = population_segmented_closure(
        model,
        population,
        &request.support,
        policy,
        SegmentedDerivatives::Value,
        seeds,
    )?;
    let subjects: Vec<SubjectSegmentationReport> = closure
        .subjects
        .iter()
        .zip(&population.subjects)
        .map(|(evaluated, events)| subject_report(model, policy, evaluated, events, top))
        .collect::<Result<_>>()?;
    let profile_objective = subjects.iter().fold(0.0, |total, s| total + s.profile_nll);
    Ok(SegmentationReport {
        schema_version: SEGMENTATION_REPORT_SCHEMA.into(),
        model_id: model.model.id.0.clone(),
        analysis: request.analysis,
        objective: match request.analysis {
            SegmentationAnalysis::Mixture => SEGMENTED_IOV_MIXTURE_LAPLACE_NAME,
            SegmentationAnalysis::ProfileMap { .. } => SEGMENTED_IOV_PROFILE_MAP_NAME,
        }
        .into(),
        boundary_support: COMPILED_RECORD_CUTS.into(),
        max_breakpoints: process.max_breakpoints,
        count_probabilities: process.count_law.probabilities().to_vec(),
        count_law_fitted: process.count_law.is_fitted(),
        inadmissible_count: process.inadmissible_count,
        mixture_objective: closure.objective,
        profile_objective,
        subjects,
    })
}

fn subject_report(
    model: &ExecutableModelPlan,
    policy: &RuntimePolicy,
    evaluated: &SubjectSegmentedClosure,
    events: &mantra_data::SubjectEvents,
    top: usize,
) -> Result<SubjectSegmentationReport> {
    let found = &evaluated.segmentations;
    let counts = found.admissible_by_count.len();
    let configurations = &evaluated.configurations;
    let mut prior_by_count = vec![0.0; counts];
    let mut posterior_by_count = vec![0.0; counts];
    for configuration in configurations {
        if configuration.log_prior > f64::NEG_INFINITY {
            prior_by_count[configuration.count] += mantra_types::math::exp(configuration.log_prior);
        }
        posterior_by_count[configuration.count] += configuration.posterior;
    }
    let inclusion: Vec<CutInclusion> = found
        .candidates
        .iter()
        .map(|candidate| CutInclusion {
            source_row: candidate.source_row,
            time: candidate.time,
            posterior: configurations
                .iter()
                .filter(|c| c.cuts.contains(&candidate.index))
                .fold(0.0, |total, c| total + c.posterior),
        })
        .collect();
    // Ranked by posterior, canonical order breaking exact ties.
    let mut order: Vec<usize> = (0..configurations.len())
        .filter(|&i| configurations[i].laplace_nll.is_some())
        .collect();
    order.sort_by(|&a, &b| {
        configurations[b]
            .posterior
            .total_cmp(&configurations[a].posterior)
            .then(a.cmp(&b))
    });
    let mut cumulative = 0.0;
    let ranked: Vec<RankedSegmentation> = order
        .iter()
        .take(top)
        .map(|&i| {
            let c = &configurations[i];
            cumulative += c.posterior;
            RankedSegmentation {
                cuts: c.source_rows.clone(),
                count: c.count,
                log_prior: c.log_prior,
                laplace_nll: c.laplace_nll.expect("filtered to evaluated"),
                posterior: c.posterior,
                cumulative,
            }
        })
        .collect();
    // Folded from `+0.0`: a float `sum` of nothing is `-0.0`.
    let entropy: f64 = configurations
        .iter()
        .filter(|c| c.posterior > 0.0)
        .fold(0.0, |total, c| {
            total - c.posterior * mantra_types::math::ln(c.posterior)
        });
    let term = |i: usize| {
        let c = &configurations[i];
        c.log_prior - c.laplace_nll.expect("evaluated")
    };
    let best = order
        .iter()
        .copied()
        .max_by(|&a, &b| term(a).total_cmp(&term(b)).then(b.cmp(&a)))
        .expect("a subject has a segmentation of positive mass");
    let best_nll = configurations[best].laplace_nll.expect("evaluated");
    let tie_resolution = 2.0 * conditional_objective_resolution(model, policy, best_nll);
    let ties: Vec<Vec<usize>> = order
        .iter()
        .copied()
        .filter(|&i| i != best && (term(best) - term(i)).abs() <= tie_resolution)
        .map(|i| configurations[i].source_rows.clone())
        .collect();
    let profile_nll = -term(best);
    let schedule = SubjectOccasionSchedule::from_cuts(events, &configurations[best].cuts)?;
    let map_schedule = schedule
        .groups
        .iter()
        .zip(&schedule.occasions)
        .map(|(group, occasion)| SegmentSummary {
            segment: group.index,
            start_time: occasion.start_time,
            records: group.record_count,
            doses: group.dose_count,
            included_observations: group.included_observation_count,
            informativeness: group.informativeness,
        })
        .collect();
    let series_events = events
        .events
        .iter()
        .enumerate()
        .filter_map(|(index, record)| match &record.event {
            EventKind::SeriesEvent { series, .. } => Some(SeriesEventMass {
                source_row: record.source_row,
                time: record.time,
                series: series.clone(),
                cut_at_first_candidate_after: found
                    .candidates
                    .iter()
                    .position(|candidate| candidate.index >= index)
                    .map(|position| inclusion[position].posterior),
            }),
            _ => None,
        })
        .collect();
    Ok(SubjectSegmentationReport {
        subject: evaluated.subject.0.clone(),
        candidates: found.candidates.clone(),
        enumerated_by_count: found.enumerated_by_count.clone(),
        admissible_by_count: found.admissible_by_count.clone(),
        prior_by_count,
        posterior_by_count,
        inclusion,
        top: ranked,
        entropy,
        map: MapSegmentation {
            cuts: configurations[best].source_rows.clone(),
            count: configurations[best].count,
            posterior: configurations[best].posterior,
            ties,
            tie_resolution,
        },
        mixture_nll: evaluated.nll,
        profile_nll,
        profile_gap: profile_nll - evaluated.nll,
        map_schedule,
        series_events,
        unconverged: configurations
            .iter()
            .filter(|c| c.laplace_nll.is_some() && !c.converged)
            .map(|c| c.fingerprint.clone())
            .collect(),
    })
}
