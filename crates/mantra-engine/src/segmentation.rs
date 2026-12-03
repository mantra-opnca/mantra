//! Segmentations of an inferred occasion process (issue #293, `docs/segmented-iov.md`).
//!
//! A subject's segmentation is a set of at most `Kmax` cuts. A cut is the index, in the subject's
//! compiled events, of the first record of a new segment. The analysis request
//! (`mantra.segmentation-request/v1alpha1`) declares where cuts may fall and which segmentations
//! are admissible. This module enumerates them canonically (`K` ascending, then cut sets in
//! lexicographic order), refusing past the declared cap, and gives each its prior weight under the
//! model's count and location laws. A segmentation's schedule is
//! [`crate::occasions::SubjectOccasionSchedule::from_cuts`].

use std::collections::BTreeMap;

use mantra_data::{EventKind, SubjectEvents};
use mantra_model::{InadmissibleCount, InferredOccasionProcess, SegmentLocationLaw};
use mantra_types::{MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// The schema identifier of a segmentation request.
pub const SEGMENTATION_REQUEST_SCHEMA: &str = "mantra.segmentation-request/v1alpha1";

/// The analysis request of a segmented occasion analysis (issue #293): where cuts may fall, which
/// segmentations are admissible, and which analysis runs. Nothing in it is defaulted.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SegmentationRequest {
    pub schema_version: String,
    pub support: SegmentationSupport,
    pub analysis: SegmentationAnalysis,
}

/// The candidate cuts and the admissibility controls.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SegmentationSupport {
    pub candidates: CandidateRule,
    /// The fewest records a segment may hold.
    pub min_records_per_segment: usize,
    /// The fewest included observations (observed, censored or aggregate records) a segment may
    /// hold; zero admits a segment that only carries state over.
    pub min_included_observations_per_segment: usize,
    /// The least time, in the events' unit, between two cuts of one segmentation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_cut_separation: Option<f64>,
    /// The times a cut's record may lie at, both ends included.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub window: Option<CutWindow>,
    /// The most configurations, `sum_{k=0..Kmax} C(M, k)` over a subject's `M` candidates, a
    /// subject may have before the analysis is refused for it.
    pub max_configurations: u64,
}

/// Where cuts may fall.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum CandidateRule {
    /// A candidate before every record of one of the declared kinds, other than a subject's
    /// first record.
    BeforeRecords { kinds: Vec<CandidateRecordKind> },
    /// Per subject, the source rows of the records a candidate lies before.
    Explicit {
        subjects: BTreeMap<String, Vec<usize>>,
    },
}

/// A record kind a candidate may lie before.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum CandidateRecordKind {
    /// A dose record.
    Dose,
    /// An observation-class record (observed, censored, aggregate, missing or excluded).
    Observation,
}

/// A closed interval of record times.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CutWindow {
    pub start: f64,
    pub end: f64,
}

/// Which analysis runs over the segmentations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum SegmentationAnalysis {
    /// `SegmentedIovMixtureLaplace`: the exact sum over the admissible segmentations.
    Mixture,
    /// `SegmentedIovProfileMap`: the best segmentation per subject, a comparator. A fit alternates
    /// selection and fit for at most `max_rounds` rounds.
    ProfileMap { max_rounds: u32 },
}

impl SegmentationRequest {
    /// Parses and checks a request document.
    pub fn from_slice(bytes: &[u8]) -> Result<Self> {
        let request: Self = serde_json::from_slice(bytes)
            .map_err(|error| MantraError::Validation(format!("segmentation request: {error}")))?;
        request.validate()?;
        Ok(request)
    }

    /// The request's own consistency.
    pub fn validate(&self) -> Result<()> {
        if self.schema_version != SEGMENTATION_REQUEST_SCHEMA {
            return Err(MantraError::Validation(format!(
                "a segmentation request is {SEGMENTATION_REQUEST_SCHEMA}, not {}",
                self.schema_version
            )));
        }
        let support = &self.support;
        if support.min_records_per_segment == 0 {
            return Err(MantraError::Validation(
                "min_records_per_segment must be at least 1: a segment holds a record".into(),
            ));
        }
        if support.max_configurations == 0 {
            return Err(MantraError::Validation(
                "max_configurations must be at least 1".into(),
            ));
        }
        if let Some(separation) = support.min_cut_separation {
            if !(separation.is_finite() && separation >= 0.0) {
                return Err(MantraError::Validation(format!(
                    "min_cut_separation must be finite and non-negative, got {separation}"
                )));
            }
        }
        if let Some(window) = support.window {
            if !(window.start.is_finite() && window.end.is_finite() && window.start <= window.end) {
                return Err(MantraError::Validation(format!(
                    "the cut window [{}, {}] is not an interval",
                    window.start, window.end
                )));
            }
        }
        if self.analysis == (SegmentationAnalysis::ProfileMap { max_rounds: 0 }) {
            return Err(MantraError::Validation(
                "a profile_map analysis needs max_rounds of at least 1".into(),
            ));
        }
        if let CandidateRule::BeforeRecords { kinds } = &support.candidates {
            if kinds.is_empty() {
                return Err(MantraError::Validation(
                    "a before_records candidate rule names at least one record kind".into(),
                ));
            }
        }
        Ok(())
    }
}

/// One candidate cut, echoed with its provenance.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CandidateCut {
    /// The index, in the subject's compiled events, of the record the cut lies before.
    pub index: usize,
    pub time: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub order: Option<i32>,
    pub source_row: usize,
}

/// One admissible segmentation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Segmentation {
    /// The cut record indices, strictly increasing.
    pub cuts: Vec<usize>,
    /// The cut records' source rows: the segmentation's identity across evaluations.
    pub source_rows: Vec<usize>,
}

impl Segmentation {
    pub fn count(&self) -> usize {
        self.cuts.len()
    }

    /// A key naming the segmentation by its cut records' source rows.
    pub fn fingerprint(&self) -> String {
        let rows: Vec<String> = self.source_rows.iter().map(usize::to_string).collect();
        format!("cuts[{}]", rows.join(","))
    }
}

/// A subject's candidates and admissible segmentations.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SubjectSegmentations {
    pub subject: String,
    pub candidates: Vec<CandidateCut>,
    /// The admissible segmentations in canonical order.
    pub segmentations: Vec<Segmentation>,
    /// `C(M, k)` for `k = 0..Kmax`: the configurations enumerated.
    pub enumerated_by_count: Vec<u64>,
    /// `N_k`: the admissible cut sets with `k` cuts.
    pub admissible_by_count: Vec<u64>,
}

fn is_dose(event: &EventKind) -> bool {
    matches!(
        event,
        EventKind::Dose { .. }
            | EventKind::BolusDose { .. }
            | EventKind::ExtravascularDose { .. }
            | EventKind::InfusionStart { .. }
    )
}

/// The record states that contribute a likelihood term (as the occasion schedule counts them).
fn is_included_observation(event: &EventKind) -> bool {
    matches!(
        event,
        EventKind::Observation { .. }
            | EventKind::CensoredObservation { .. }
            | EventKind::AggregateObservation { .. }
    )
}

fn choose(m: u64, k: u64) -> u128 {
    if k > m {
        return 0;
    }
    let k = k.min(m - k);
    let mut value: u128 = 1;
    for i in 0..k {
        value = value * u128::from(m - i) / u128::from(i + 1);
    }
    value
}

/// The candidate cuts of `subject` under `support`.
pub fn candidate_cuts(
    subject: &SubjectEvents,
    support: &SegmentationSupport,
) -> Result<Vec<CandidateCut>> {
    let in_window = |time: f64| {
        support
            .window
            .is_none_or(|window| time >= window.start && time <= window.end)
    };
    let cut = |index: usize| {
        let record = &subject.events[index];
        CandidateCut {
            index,
            time: record.time,
            order: record.order,
            source_row: record.source_row,
        }
    };
    let indices: Vec<usize> = match &support.candidates {
        CandidateRule::BeforeRecords { kinds } => (1..subject.events.len())
            .filter(|&index| {
                let event = &subject.events[index].event;
                kinds.iter().any(|kind| match kind {
                    CandidateRecordKind::Dose => is_dose(event),
                    CandidateRecordKind::Observation => event.is_observation(),
                })
            })
            .collect(),
        CandidateRule::Explicit { subjects } => {
            let rows = subjects
                .get(&subject.subject.0)
                .map_or(&[][..], Vec::as_slice);
            let mut indices = Vec::with_capacity(rows.len());
            for &row in rows {
                let index = subject
                    .events
                    .iter()
                    .position(|record| record.source_row == row)
                    .ok_or_else(|| {
                        MantraError::Validation(format!(
                            "subject {}: an explicit candidate names source row {row}, which is \
                             not one of its records",
                            subject.subject.0
                        ))
                    })?;
                if index == 0 {
                    return Err(MantraError::Validation(format!(
                        "subject {}: an explicit candidate before its first record (source row \
                         {row}) would leave an empty segment",
                        subject.subject.0
                    )));
                }
                indices.push(index);
            }
            indices.sort_unstable();
            indices.dedup();
            indices
        }
    };
    Ok(indices
        .into_iter()
        .filter(|&index| in_window(subject.events[index].time))
        .map(cut)
        .collect())
}

/// Enumerates `subject`'s admissible segmentations under `process` and `support`, canonically,
/// after refusing a subject whose configuration count exceeds the cap (naming the subject, its
/// candidate count, `Kmax` and the count).
pub fn enumerate_segmentations(
    subject: &SubjectEvents,
    process: &InferredOccasionProcess,
    support: &SegmentationSupport,
) -> Result<SubjectSegmentations> {
    let SegmentLocationLaw::UniformOverAdmissibleCutSets = process.location_law;
    let candidates = candidate_cuts(subject, support)?;
    let m = candidates.len() as u64;
    let k_max = u64::from(process.max_breakpoints);
    let enumerated_by_count: Vec<u128> = (0..=k_max).map(|k| choose(m, k)).collect();
    let required: u128 = enumerated_by_count.iter().sum();
    if required > u128::from(support.max_configurations) {
        return Err(MantraError::Validation(format!(
            "subject {}: {m} candidate cuts and max_breakpoints {k_max} give {required} \
             configurations, above the request's max_configurations of {}; the analysis is \
             refused rather than truncated (issue #293)",
            subject.subject.0, support.max_configurations
        )));
    }
    let n = subject.events.len();
    // Prefix counts of records and included observations, for each segment's support.
    let mut included = vec![0usize; n + 1];
    for (index, record) in subject.events.iter().enumerate() {
        included[index + 1] = included[index] + usize::from(is_included_observation(&record.event));
    }
    let admissible = |cuts: &[usize]| -> bool {
        let starts = std::iter::once(0).chain(cuts.iter().copied());
        let ends = cuts.iter().copied().chain(std::iter::once(n));
        for (start, end) in starts.zip(ends) {
            if end - start < support.min_records_per_segment
                || included[end] - included[start] < support.min_included_observations_per_segment
            {
                return false;
            }
        }
        if let Some(separation) = support.min_cut_separation {
            for pair in cuts.windows(2) {
                if subject.events[pair[1]].time - subject.events[pair[0]].time < separation {
                    return false;
                }
            }
        }
        true
    };
    let mut segmentations = Vec::new();
    let mut admissible_by_count = vec![0u64; k_max as usize + 1];
    #[allow(clippy::needless_range_loop)]
    for k in 0..=(k_max as usize).min(candidates.len()) {
        let mut chosen: Vec<usize> = (0..k).collect();
        loop {
            let cuts: Vec<usize> = chosen.iter().map(|&c| candidates[c].index).collect();
            if admissible(&cuts) {
                admissible_by_count[k] += 1;
                segmentations.push(Segmentation {
                    source_rows: chosen.iter().map(|&c| candidates[c].source_row).collect(),
                    cuts,
                });
            }
            // The next combination in lexicographic order.
            let Some(position) = (0..k).rev().find(|&i| chosen[i] < candidates.len() - k + i)
            else {
                break;
            };
            chosen[position] += 1;
            for i in position + 1..k {
                chosen[i] = chosen[i - 1] + 1;
            }
        }
    }
    Ok(SubjectSegmentations {
        subject: subject.subject.0.clone(),
        candidates,
        segmentations,
        enumerated_by_count: enumerated_by_count
            .into_iter()
            .map(|count| count as u64)
            .collect(),
        admissible_by_count,
    })
}

/// A subject's prior over its admissible segmentations (`docs/segmented-iov.md` section 3) at
/// count probabilities `p` (`K = 0..Kmax`): `log p(S) = ln p_K - ln N_K - ln sum_{k in A} p_k`,
/// `A` the counts with an admissible cut set, with the derivatives of `log p(S)` in `p`.
#[derive(Debug, Clone, PartialEq)]
pub struct SegmentationPrior {
    /// Per count `K`: `ln p_K - ln N_K - ln sum_A p`; negative infinity where the count has no
    /// admissible cut set or no mass.
    pub log_weight_by_count: Vec<f64>,
    /// Per count `K`: `d log p(S) / d p_j` for every `j`.
    pub gradient_by_count: Vec<Vec<f64>>,
    /// Per count `K`: `d^2 log p(S) / d p_j d p_l`.
    pub hessian_by_count: Vec<Vec<Vec<f64>>>,
    /// The counts with an admissible cut set.
    pub admissible_counts: Vec<usize>,
}

impl SegmentationPrior {
    /// The prior at `probabilities` for a subject with `admissible_by_count` cut sets per count.
    /// Under `InadmissibleCount::Error` a count of positive mass with no admissible cut set is
    /// refused by name; under either rule a subject with no admissible state of positive mass is.
    pub fn new(
        subject: &str,
        probabilities: &[f64],
        admissible_by_count: &[u64],
        rule: InadmissibleCount,
    ) -> Result<Self> {
        let counts = probabilities.len();
        if admissible_by_count.len() != counts {
            return Err(MantraError::Validation(format!(
                "subject {subject}: {} admissible counts for {counts} count probabilities",
                admissible_by_count.len()
            )));
        }
        let admissible_counts: Vec<usize> = (0..counts)
            .filter(|&k| admissible_by_count[k] > 0)
            .collect();
        if rule == InadmissibleCount::Error {
            if let Some(k) =
                (0..counts).find(|&k| probabilities[k] > 0.0 && admissible_by_count[k] == 0)
            {
                return Err(MantraError::Validation(format!(
                    "subject {subject}: K = {k} has prior mass {} but no admissible cut set, and \
                     the model declares inadmissible_count: error (issue #293)",
                    probabilities[k]
                )));
            }
        }
        let total: f64 = admissible_counts.iter().map(|&k| probabilities[k]).sum();
        if total.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
            return Err(MantraError::Validation(format!(
                "subject {subject} has no admissible segmentation of positive prior mass \
                 (issue #293)"
            )));
        }
        let ln_total = mantra_types::math::ln(total);
        let mut log_weight_by_count = vec![f64::NEG_INFINITY; counts];
        let mut gradient_by_count = vec![vec![0.0; counts]; counts];
        let mut hessian_by_count = vec![vec![vec![0.0; counts]; counts]; counts];
        for &k in &admissible_counts {
            if probabilities[k] <= 0.0 {
                continue;
            }
            log_weight_by_count[k] = mantra_types::math::ln(probabilities[k])
                - mantra_types::math::ln(admissible_by_count[k] as f64)
                - ln_total;
            for &j in &admissible_counts {
                gradient_by_count[k][j] -= 1.0 / total;
                for &l in &admissible_counts {
                    hessian_by_count[k][j][l] += 1.0 / (total * total);
                }
            }
            gradient_by_count[k][k] += 1.0 / probabilities[k];
            hessian_by_count[k][k][k] -= 1.0 / (probabilities[k] * probabilities[k]);
        }
        Ok(Self {
            log_weight_by_count,
            gradient_by_count,
            hessian_by_count,
            admissible_counts,
        })
    }
}

/// The segmentation a uniform `u` in `[0, 1)` draws from a subject's prior: each admissible
/// segmentation weighted by its prior probability, in canonical order, by inverse CDF
/// (`simulate::inverse_cdf_index`).
pub fn draw_segmentation<'a>(
    found: &'a SubjectSegmentations,
    prior: &SegmentationPrior,
    u: f64,
) -> &'a Segmentation {
    let weights: Vec<f64> = found
        .segmentations
        .iter()
        .map(|segmentation| {
            let log_weight = prior.log_weight_by_count[segmentation.count()];
            if log_weight == f64::NEG_INFINITY {
                0.0
            } else {
                mantra_types::math::exp(log_weight)
            }
        })
        .collect();
    &found.segmentations[crate::simulate::inverse_cdf_index(&weights, u)]
}

/// One simulated subject's drawn segmentation (issue #293): the truth a calibration study scores
/// the analysis against.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SimulatedSegmentation {
    pub replicate: usize,
    pub subject: String,
    pub count: usize,
    /// The cut records' source rows.
    pub cuts: Vec<usize>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::iov_test_support::subject_from;
    use mantra_model::SegmentCountLaw;

    fn process(k_max: u32, rule: InadmissibleCount) -> InferredOccasionProcess {
        let probabilities = (0..=k_max).map(|_| 1.0 / f64::from(k_max + 1)).collect();
        InferredOccasionProcess {
            max_breakpoints: k_max,
            count_law: SegmentCountLaw::Fixed { probabilities },
            location_law: SegmentLocationLaw::UniformOverAdmissibleCutSets,
            inadmissible_count: rule,
        }
    }

    fn support(min_observations: usize, cap: u64) -> SegmentationSupport {
        SegmentationSupport {
            candidates: CandidateRule::BeforeRecords {
                kinds: vec![CandidateRecordKind::Observation],
            },
            min_records_per_segment: 1,
            min_included_observations_per_segment: min_observations,
            min_cut_separation: None,
            window: None,
            max_configurations: cap,
        }
    }

    /// A dose and five observations.
    fn subject() -> SubjectEvents {
        subject_from(
            &[
                (0.0, Some(100.0)),
                (1.0, None),
                (2.0, None),
                (4.0, None),
                (8.0, None),
                (12.0, None),
            ],
            1.0,
        )
    }

    #[test]
    fn segmentations_are_enumerated_canonically_with_their_counts() {
        let subject = subject();
        let found = enumerate_segmentations(
            &subject,
            &process(2, InadmissibleCount::Error),
            &support(0, 100),
        )
        .unwrap();
        // Candidates before each observation but the first record: indices 1..=5.
        assert_eq!(
            found.candidates.iter().map(|c| c.index).collect::<Vec<_>>(),
            vec![1, 2, 3, 4, 5]
        );
        assert_eq!(found.enumerated_by_count, vec![1, 5, 10]);
        assert_eq!(found.admissible_by_count, vec![1, 5, 10]);
        let cuts: Vec<Vec<usize>> = found.segmentations.iter().map(|s| s.cuts.clone()).collect();
        assert_eq!(cuts[0], Vec::<usize>::new());
        assert_eq!(cuts[1], vec![1]);
        assert_eq!(cuts[6], vec![1, 2]);
        assert_eq!(cuts[7], vec![1, 3]);
        assert_eq!(cuts[15], vec![4, 5]);
        // At least two included observations per segment: the first segment (the dose and one
        // observation at cut 2) has one, so cuts must leave two before and after.
        let strict = enumerate_segmentations(
            &subject,
            &process(2, InadmissibleCount::Error),
            &support(2, 100),
        )
        .unwrap();
        assert_eq!(strict.admissible_by_count, vec![1, 2, 0]);
        assert_eq!(
            strict
                .segmentations
                .iter()
                .map(|s| s.cuts.clone())
                .collect::<Vec<_>>(),
            vec![vec![], vec![3], vec![4]]
        );
    }

    #[test]
    fn a_subject_past_the_configuration_cap_is_refused_by_name() {
        let error = enumerate_segmentations(
            &subject(),
            &process(2, InadmissibleCount::Error),
            &support(0, 15),
        )
        .unwrap_err()
        .to_string();
        assert!(
            error.contains("5 candidate cuts")
                && error.contains("max_breakpoints 2")
                && error.contains("16 configurations")
                && error.contains("max_configurations of 15"),
            "{error}"
        );
    }

    #[test]
    fn the_prior_renormalizes_or_refuses_an_inadmissible_count() {
        let p = [0.5, 0.3, 0.2];
        let prior =
            SegmentationPrior::new("s", &p, &[1, 2, 0], InadmissibleCount::Renormalize).unwrap();
        assert_eq!(prior.admissible_counts, vec![0, 1]);
        let total = 0.8f64;
        assert!((prior.log_weight_by_count[0] - mantra_types::math::ln(0.5 / total)).abs() < 1e-15);
        assert!(
            (prior.log_weight_by_count[1] - mantra_types::math::ln(0.3 / 2.0 / total)).abs()
                < 1e-15
        );
        assert_eq!(prior.log_weight_by_count[2], f64::NEG_INFINITY);
        // The weights over the admissible segmentations sum to one.
        let mass: f64 =
            math_exp(prior.log_weight_by_count[0]) + 2.0 * math_exp(prior.log_weight_by_count[1]);
        assert!((mass - 1.0).abs() < 1e-15);
        // Derivatives against central differences in p.
        let h = 1e-6;
        for k in 0..2 {
            for j in 0..3 {
                let at = |shift: f64| {
                    let mut q = p;
                    q[j] += shift;
                    SegmentationPrior::new("s", &q, &[1, 2, 0], InadmissibleCount::Renormalize)
                        .unwrap()
                        .log_weight_by_count[k]
                };
                let fd = (at(h) - at(-h)) / (2.0 * h);
                assert!((prior.gradient_by_count[k][j] - fd).abs() < 1e-7, "{k} {j}");
                for l in 0..3 {
                    let grad_at = |shift: f64| {
                        let mut q = p;
                        q[l] += shift;
                        SegmentationPrior::new("s", &q, &[1, 2, 0], InadmissibleCount::Renormalize)
                            .unwrap()
                            .gradient_by_count[k][j]
                    };
                    let fd = (grad_at(h) - grad_at(-h)) / (2.0 * h);
                    assert!(
                        (prior.hessian_by_count[k][j][l] - fd).abs() < 1e-5,
                        "{k} {j} {l}"
                    );
                }
            }
        }
        let error = SegmentationPrior::new("s", &p, &[1, 2, 0], InadmissibleCount::Error)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("K = 2 has prior mass") && error.contains("inadmissible_count: error")
        );
        assert!(SegmentationPrior::new(
            "s",
            &[0.0, 0.0, 1.0],
            &[1, 2, 0],
            InadmissibleCount::Renormalize
        )
        .is_err());
    }

    fn math_exp(value: f64) -> f64 {
        mantra_types::math::exp(value)
    }
}
