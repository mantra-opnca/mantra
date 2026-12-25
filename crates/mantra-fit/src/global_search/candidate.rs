//! Candidates, their origin and outcome, and the total order a search ranks them in (issue #306).

use std::cmp::Ordering;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// Where a candidate came from. Every candidate records it, so that what produced the best-ever
/// candidate, each basin's representative and each polished basin is measured, not assumed.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Origin {
    /// A draw of gage's initial population.
    Initial,
    /// The package's own point.
    PackageStart,
    /// A candidate of a pilot run.
    Pilot { run: usize },
    /// A draw of gage's initial population from the pilot runs' winners' distribution, or a
    /// winner itself.
    PilotInitial,
    /// A gage offspring (crossover and mutation).
    Offspring,
    /// A random immigrant.
    Immigrant,
    /// Elitist archive reinsertion, with the trigger that fired.
    ArchiveReinsertion { trigger: ReinsertionTrigger },
    /// A caller-declared seed.
    Seed { label: String },
    /// A fitness-weighted centroid, at temperature `temperature` (objective units).
    Centroid { temperature: f64 },
    /// A CMA-ES sample of the first run.
    Sampled,
    /// A CMA-ES sample of a restarted run.
    Restart,
    /// The CMA-ES mean, evaluated as a candidate.
    Mean,
    /// A multistart start: a scrambled Sobol' point in the box.
    SobolStart,
    /// An eSS diverse point: a scrambled Sobol' point in the box (issue #418).
    Diverse,
    /// An eSS child: a point of the hyper-rectangle of two reference-set members.
    Combination,
    /// An eSS go-beyond point: past an improving child, away from its parent.
    GoBeyond,
    /// The end point of an eSS local fit, scored cold.
    LocalSolution,
    /// An eSS random point replacing a reference-set member (filling, too close, stuck).
    Replacement,
}

impl Origin {
    /// The origin's kind, for counting.
    pub fn kind(&self) -> &'static str {
        match self {
            Self::Initial => "initial",
            Self::PackageStart => "package_start",
            Self::Pilot { .. } => "pilot",
            Self::PilotInitial => "pilot_initial",
            Self::Offspring => "offspring",
            Self::Immigrant => "immigrant",
            Self::ArchiveReinsertion { .. } => "archive_reinsertion",
            Self::Seed { .. } => "seed",
            Self::Centroid { .. } => "centroid",
            Self::Sampled => "sampled",
            Self::Restart => "restart",
            Self::Mean => "mean",
            Self::SobolStart => "sobol_start",
            Self::Diverse => "diverse",
            Self::Combination => "combination",
            Self::GoBeyond => "go_beyond",
            Self::LocalSolution => "local_solution",
            Self::Replacement => "replacement",
        }
    }

    /// Whether a CMA-ES update renormalizes this candidate's step (Hansen 2011): every candidate
    /// not sampled from the current distribution.
    pub fn is_injected(&self) -> bool {
        !matches!(self, Self::Sampled | Self::Restart)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ReinsertionTrigger {
    Periodic,
    Regression,
    PeriodicAndRegression,
}

/// Why a candidate has no value.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum FailureReason {
    /// A prior covariance at or below the fit's covariance pivot floor (never clamped).
    CovariancePivotFloor,
    /// A subject's conditional-mode search stopped short of its tolerance.
    ModeSearchStoppedShort,
    /// A subject failed its evaluation.
    SubjectFailure,
    /// The model could not be built or evaluated at the point.
    EvaluationError,
    /// The objective was not a finite number.
    NonfiniteValue,
    /// Still outside the box after the declared redraws; not evaluated.
    OutsideBoxAfterRedraws,
}

impl FailureReason {
    pub fn label(self) -> &'static str {
        match self {
            Self::CovariancePivotFloor => "covariance_pivot_floor",
            Self::ModeSearchStoppedShort => "mode_search_stopped_short",
            Self::SubjectFailure => "subject_failure",
            Self::EvaluationError => "evaluation_error",
            Self::NonfiniteValue => "nonfinite_value",
            Self::OutsideBoxAfterRedraws => "outside_box_after_redraws",
        }
    }
}

/// A candidate's value, or why it has none. A failed candidate is never given a value.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Outcome {
    Finite {
        value: f64,
    },
    Failed {
        reason: FailureReason,
        detail: String,
        /// The blocks (subjects) whose mode search stopped short, for that reason.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        unconverged_blocks: Vec<String>,
    },
}

impl Outcome {
    pub fn value(&self) -> Option<f64> {
        match self {
            Self::Finite { value } => Some(*value),
            Self::Failed { .. } => None,
        }
    }

    pub fn failure(&self) -> Option<FailureReason> {
        match self {
            Self::Finite { .. } => None,
            Self::Failed { reason, .. } => Some(*reason),
        }
    }
}

/// The work one candidate's evaluation took, counted by the search itself so that it does not
/// depend on which thread ran it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Work {
    /// Whether the objective was evaluated (a candidate outside the box after its redraws is not).
    pub evaluated: bool,
    /// Subjects evaluated, each a conditional-mode search.
    pub subject_evaluations: u64,
    /// The summed iterations of those mode searches.
    pub mode_iterations: u64,
}

impl Work {
    pub fn add(&mut self, other: &Work) {
        self.subject_evaluations += other.subject_evaluations;
        self.mode_iterations += other.mode_iterations;
    }
}

/// One evaluated (or refused) candidate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Candidate {
    /// Stable index in the order candidates were proposed, over the whole search.
    pub id: u64,
    /// `None` for the main run, the pilot run's index otherwise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pilot: Option<usize>,
    /// The worker that proposed it, in a cooperative `ess` search (issue #453).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worker: Option<usize>,
    pub restart: usize,
    pub generation: usize,
    pub origin: Origin,
    /// The searched coordinates, in chart coordinates.
    pub point: Vec<f64>,
    pub outcome: Outcome,
    pub work: Work,
}

impl Candidate {
    pub fn value(&self) -> Option<f64> {
        self.outcome.value()
    }
}

/// The search's total order: finite candidates by value, ties to the lower id; then every failed
/// candidate, by id. A failed candidate is never ranked above a finite one.
pub fn rank_order(a: &Candidate, b: &Candidate) -> Ordering {
    match (a.value(), b.value()) {
        (Some(x), Some(y)) => x.total_cmp(&y).then(a.id.cmp(&b.id)),
        (Some(_), None) => Ordering::Less,
        (None, Some(_)) => Ordering::Greater,
        (None, None) => a.id.cmp(&b.id),
    }
}

/// The indices of `candidates` in rank order.
pub fn ranked(candidates: &[Candidate]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..candidates.len()).collect();
    order.sort_by(|&i, &j| rank_order(&candidates[i], &candidates[j]));
    order
}

/// Whether two points are the same point, bit for bit.
pub fn same_point(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn candidate(id: u64, outcome: Outcome) -> Candidate {
        Candidate {
            id,
            pilot: None,
            worker: None,
            restart: 0,
            generation: 0,
            origin: Origin::Initial,
            point: vec![id as f64],
            outcome,
            work: Work::default(),
        }
    }

    fn failed(id: u64) -> Candidate {
        candidate(
            id,
            Outcome::Failed {
                reason: FailureReason::EvaluationError,
                detail: String::new(),
                unconverged_blocks: Vec::new(),
            },
        )
    }

    /// The plausible wrong orders: an unstable sort that moves ties, a failure given a rank among
    /// the finite candidates, failures in their arrival order rather than by id.
    #[test]
    fn finite_candidates_rank_by_value_then_id_and_every_failure_ranks_below_them() {
        let candidates = vec![
            failed(4),
            candidate(3, Outcome::Finite { value: 2.0 }),
            candidate(7, Outcome::Finite { value: 1.0 }),
            failed(1),
            candidate(2, Outcome::Finite { value: 2.0 }),
            candidate(9, Outcome::Finite { value: -f64::MAX }),
        ];
        let order: Vec<u64> = ranked(&candidates)
            .into_iter()
            .map(|i| candidates[i].id)
            .collect();
        assert_eq!(order, [9, 7, 2, 3, 1, 4]);
    }
}
