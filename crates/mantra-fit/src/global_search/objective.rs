//! What ranks a candidate (issue #306): the fit's own declared marginal approximation at the
//! candidate's point, every subject's conditional mode searched cold from the prior mean. No warm
//! start crosses candidates, so a candidate's value does not depend on which candidates were
//! evaluated before it or on which thread evaluated it.

use mantra_data::SegmentedPopulation;
use mantra_engine::PopulationStatus;
use mantra_model::RuntimePolicy;
use mantra_model::{ExecutableModelPlan, MarginalApproximation};

use crate::geometric_uncertainty::PopulationMetricField;

use super::candidate::{FailureReason, Outcome, Work};
use super::space::SearchSpace;

/// A candidate's outcome and the work it took.
#[derive(Debug, Clone, PartialEq)]
pub struct Evaluation {
    pub outcome: Outcome,
    pub work: Work,
}

/// An objective a search ranks candidates by, at a point of its search space.
pub trait SearchObjective: Sync {
    fn evaluate(&self, point: &[f64]) -> Evaluation;
    /// The objective's name, as the report and the archive's header carry it.
    fn name(&self) -> String;
}

/// The population objective of a single-level plan under the fit's approximation.
pub(crate) struct PopulationObjective<'a> {
    pub field: &'a PopulationMetricField<'a>,
    pub space: &'a SearchSpace,
    pub population: &'a SegmentedPopulation,
    pub policy: &'a RuntimePolicy,
    pub approximation: MarginalApproximation,
    pub covariance_pivot_floor: f64,
}

fn failed(reason: FailureReason, detail: impl Into<String>) -> Outcome {
    Outcome::Failed {
        reason,
        detail: truncate(detail.into()),
        unconverged_blocks: Vec::new(),
    }
}

/// An error kept in the archive, bounded so that one long message cannot dominate it.
fn truncate(mut detail: String) -> String {
    const LIMIT: usize = 400;
    if detail.len() > LIMIT {
        let mut end = LIMIT;
        while !detail.is_char_boundary(end) {
            end -= 1;
        }
        detail.truncate(end);
        detail.push_str("...");
    }
    detail
}

impl PopulationObjective<'_> {
    fn plan_at(&self, point: &[f64]) -> Result<ExecutableModelPlan, Outcome> {
        let plan = self
            .field
            .apply_coordinates(&self.space.full(point))
            .map_err(|error| failed(FailureReason::EvaluationError, error.to_string()))?;
        match crate::chart::covariance_pivot_refusal(&plan, self.covariance_pivot_floor) {
            Ok(None) => Ok(plan),
            Ok(Some(refusal)) => Err(failed(FailureReason::CovariancePivotFloor, refusal)),
            Err(error) => Err(failed(FailureReason::EvaluationError, error.to_string())),
        }
    }
}

impl SearchObjective for PopulationObjective<'_> {
    fn name(&self) -> String {
        self.field.objective_label()
    }

    fn evaluate(&self, point: &[f64]) -> Evaluation {
        let plan = match self.plan_at(point) {
            Ok(plan) => plan,
            Err(outcome) => {
                return Evaluation {
                    outcome,
                    work: Work {
                        evaluated: true,
                        ..Work::default()
                    },
                }
            }
        };
        let evaluation = mantra_engine::evaluate_population_with_approximation(
            &plan,
            self.population,
            self.policy,
            self.approximation,
            None,
            None,
        );
        let evaluation = match evaluation {
            Ok(evaluation) => evaluation,
            Err(error) => {
                return Evaluation {
                    outcome: failed(FailureReason::EvaluationError, error.to_string()),
                    work: Work {
                        evaluated: true,
                        subject_evaluations: self.population.subjects.len() as u64,
                        mode_iterations: 0,
                    },
                }
            }
        };
        let work = Work {
            evaluated: true,
            subject_evaluations: (evaluation.subjects.len() + evaluation.failures.len()) as u64,
            mode_iterations: evaluation
                .subjects
                .iter()
                .map(|subject| subject.iterations as u64)
                .sum(),
        };
        let outcome = match evaluation.status {
            PopulationStatus::Converged => match evaluation.objective {
                Some(value) if value.is_finite() => Outcome::Finite { value },
                other => failed(
                    FailureReason::NonfiniteValue,
                    format!("the objective is {other:?}"),
                ),
            },
            // A biased value is not ranked: the candidate fails, carrying the blocks whose search
            // stopped short.
            PopulationStatus::Unconverged => {
                let blocks: Vec<String> = evaluation
                    .subjects
                    .iter()
                    .filter(|subject| !subject.converged)
                    .map(|subject| subject.subject.0.clone())
                    .collect();
                Outcome::Failed {
                    reason: FailureReason::ModeSearchStoppedShort,
                    detail: format!(
                        "{} of {} subjects' conditional-mode searches stopped short",
                        blocks.len(),
                        evaluation.total_subjects
                    ),
                    unconverged_blocks: blocks,
                }
            }
            // Never scored on fewer subjects than the population has.
            PopulationStatus::PartialSuccess | PopulationStatus::Failed => failed(
                FailureReason::SubjectFailure,
                evaluation.population_failure.clone().unwrap_or_else(|| {
                    format!(
                        "{} of {} subjects failed: {}",
                        evaluation.failed_subjects,
                        evaluation.total_subjects,
                        evaluation
                            .failures
                            .iter()
                            .map(|failure| failure.subject.0.as_str())
                            .collect::<Vec<_>>()
                            .join(", ")
                    )
                }),
            ),
        };
        Evaluation { outcome, work }
    }
}
