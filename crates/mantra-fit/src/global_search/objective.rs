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

/// The candidates whose plans a batch holds at once.
const POINTS_AT_ONCE: usize = 1 << 8;

/// An objective a search ranks candidates by, at a point of its search space.
pub trait SearchObjective: Sync {
    fn evaluate(&self, point: &[f64]) -> Evaluation;
    /// Whether [`Self::evaluate_together`] takes a generation's points in one call.
    fn evaluates_together(&self) -> bool {
        false
    }
    /// [`Self::evaluate`] of each of `points`, in order, on the enclosing pool (issue #480). An
    /// error is a refusal of the whole batch; a point's failure is its evaluation.
    fn evaluate_together(&self, points: &[Vec<f64>]) -> mantra_types::Result<Vec<Evaluation>> {
        Ok(points.iter().map(|point| self.evaluate(point)).collect())
    }
    /// The objective's name, as the report and the archive's header carry it.
    fn name(&self) -> String;
    /// `point` with its proven scale coordinate replaced by the closed-form `eta = 0` profile,
    /// where the search declares scale profiling (issue #306, stage 6); `None` otherwise, or
    /// where the profile cannot be computed (the point is then scored as it is).
    fn profile(&self, _point: &[f64]) -> Option<Vec<f64>> {
        None
    }
}

/// What scale profiling needs: the searched coordinate, the proven separation and where its
/// endpoint's records and residual scale are.
pub(crate) struct ScaleProfiler {
    pub coordinate: usize,
    pub separation: mantra_model::scale_separation::ScaleSeparation,
    pub endpoint: usize,
    /// The proportional profile's residual parameter.
    pub sigma_parameter: Option<mantra_types::SemanticId>,
    pub rule: super::request::ScaleProfileRule,
}

/// The population objective of a single-level plan under the fit's approximation.
pub(crate) struct PopulationObjective<'a> {
    pub field: &'a PopulationMetricField<'a>,
    pub space: &'a SearchSpace,
    pub population: &'a SegmentedPopulation,
    pub policy: &'a RuntimePolicy,
    pub approximation: MarginalApproximation,
    pub covariance_pivot_floor: f64,
    pub scale: Option<ScaleProfiler>,
    /// The fit's population prior (issue #202): a candidate is ranked by the likelihood plus the
    /// prior, the objective the fit minimizes.
    pub population_prior: Option<std::sync::Arc<crate::population_prior::ResolvedPopulationPrior>>,
}

fn failed(reason: FailureReason, detail: impl Into<String>) -> Outcome {
    Outcome::Failed {
        reason,
        detail: truncate(detail.into()),
        unconverged_blocks: Vec::new(),
    }
}

/// An error kept in the archive, bounded so that one long message cannot dominate it.
pub(super) fn truncate(mut detail: String) -> String {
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

impl PopulationObjective<'_> {
    /// The candidate's outcome from its population's evaluation.
    fn scored(
        &self,
        plan: &ExecutableModelPlan,
        evaluation: mantra_types::Result<mantra_engine::PopulationEvaluation>,
    ) -> Evaluation {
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
            PopulationStatus::Converged => match (evaluation.objective, &self.population_prior) {
                (Some(value), None) if value.is_finite() => Outcome::Finite { value },
                (Some(value), Some(prior)) if value.is_finite() => {
                    match prior.value_at_plan(plan) {
                        Ok(prior) => Outcome::Finite {
                            value: value + prior,
                        },
                        Err(error) => failed(FailureReason::EvaluationError, error.to_string()),
                    }
                }
                (other, _) => failed(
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

impl SearchObjective for PopulationObjective<'_> {
    fn name(&self) -> String {
        match &self.population_prior {
            None => self.field.objective_label(),
            Some(prior) => format!(
                "{} + population prior sha256:{}",
                self.field.objective_label(),
                prior.digest
            ),
        }
    }

    fn profile(&self, point: &[f64]) -> Option<Vec<f64>> {
        use mantra_model::scale_separation::{profile_scale, ScaleForm};
        let scale = self.scale.as_ref()?;
        let plan = self.plan_at(point).ok()?;
        let zeros = vec![0.0; plan.eta_dimension()];
        let mut observations = Vec::new();
        let mut predictions = Vec::new();
        for subject in &self.population.subjects {
            let records = mantra_engine::simulate_subject(
                &plan,
                subject,
                &zeros,
                self.policy.generic_ode_solver,
            )
            .ok()?;
            for record in records {
                if record.endpoint == scale.endpoint
                    && record.record_state == mantra_engine::PredictionRecordState::Observed
                {
                    if let Some(y) = record.observation {
                        observations.push(y);
                        predictions.push(record.prediction);
                    }
                }
            }
        }
        let sigma = scale
            .sigma_parameter
            .as_ref()
            .and_then(|id| plan.model.parameters.iter().find(|p| p.id == *id))
            .map_or(f64::NAN, |p| p.value);
        let lambda = match scale.rule {
            super::request::ScaleProfileRule::LikelihoodProfile => {
                profile_scale(scale.separation.profile, &observations, &predictions, sigma)?
            }
            super::request::ScaleProfileRule::MedianRatio => {
                mantra_model::scale_separation::median_ratio(&observations, &predictions)?
            }
        };
        let mut profiled = point.to_vec();
        let shift = mantra_types::math::ln(lambda);
        profiled[scale.coordinate] += match scale.separation.form {
            ScaleForm::Divisor => -shift,
            ScaleForm::Factor => shift,
        };
        profiled[scale.coordinate].is_finite().then_some(profiled)
    }

    fn evaluates_together(&self) -> bool {
        mantra_engine::ode_batch::is_installed()
    }

    fn evaluate_together(&self, points: &[Vec<f64>]) -> mantra_types::Result<Vec<Evaluation>> {
        self.field.check_together()?;
        let mut found = Vec::with_capacity(points.len());
        for turn in points.chunks(POINTS_AT_ONCE) {
            let plans = mantra_exec::map(mantra_exec::Axis::Point, turn, |p| self.plan_at(p));
            let placed: Vec<_> = plans.iter().flatten().map(|plan| (plan, None)).collect();
            let evaluations = mantra_engine::evaluate_populations_together(
                &placed,
                self.population,
                self.policy,
            )?;
            let mut evaluations = evaluations.into_iter();
            found.extend(plans.into_iter().map(|plan| match plan {
                Ok(plan) => self.scored(&plan, evaluations.next().expect("one a plan")),
                Err(outcome) => refused(outcome),
            }));
        }
        Ok(found)
    }

    fn evaluate(&self, point: &[f64]) -> Evaluation {
        let plan = match self.plan_at(point) {
            Ok(plan) => plan,
            Err(outcome) => return refused(outcome),
        };
        let evaluation = mantra_engine::evaluate_population_with_approximation(
            &plan,
            self.population,
            self.policy,
            self.approximation,
            None,
            None,
        );
        self.scored(&plan, evaluation)
    }
}

/// A candidate whose plan is refused before any subject is evaluated.
fn refused(outcome: Outcome) -> Evaluation {
    Evaluation {
        outcome,
        work: Work {
            evaluated: true,
            ..Work::default()
        },
    }
}
