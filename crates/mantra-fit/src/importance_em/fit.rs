//! The importance-sampling EM loop (issue #304): per iterate, every subject's importance sample
//! at the iterate, the shared M-step from its weighted draws, and the ascent rule on the change
//! the step makes, the sample growing until that change is resolved.

#![allow(clippy::needless_range_loop)]

use mantra_data::SegmentedPopulation;
use mantra_engine::conditional_sampler::subject_whitening;
use mantra_engine::importance_sampling::{
    draw_subjects, ImportanceKey, ProposalSampler, SubjectImportanceDraws,
};
use mantra_engine::prior_whitening::PriorWhitening;
use mantra_engine::PopulationEvaluation;
use mantra_exec::reduce::Accumulator;
use mantra_exec::Axis;
use mantra_information::block_evaluations::{of_population_evaluation, BlockEvaluations};
use mantra_information::theta_parameter_names;
use mantra_model::{ExecutableModelPlan, RuntimePolicy};
use mantra_types::{MantraError, Result, SubjectId};
use serde::{Deserialize, Serialize};

use super::result::{
    ImportanceEmAscent, ImportanceEmFitResult, ImportanceEmIteration, ImportanceEmStop,
};
use super::{ConditionalMaximizationMethod, ImportanceEmPolicy, IMPORTANCE_EM_OBJECTIVE};
use crate::expectation_maximization::first_order_maximization::WeightedDraw;
use crate::expectation_maximization::{
    LatentPoint, MuDesign, SubjectLatentSet, SubjectUpdateFailure, SufficientStatistics,
    SurrogatePoint, CONDITIONAL_GAUSSIAN_MOMENT_SURROGATE,
};
use crate::iterative_two_stage::FailedSubjectPolicy;
use crate::run_context::FitRunContext;
use crate::{read_coordinates, FitConfig, OptimizerKind, PopulationObjective};

const ENTRY_POINT: &str = "fit_importance_em";
const WHAT: &str = "the importance-sampling EM stage (issue #304)";
/// The run id of every E-step stream of the stage.
const STREAM_RUN: &str = "importance-em/v1";

/// A subject's proposal, in the whitened basis of the current iterate's Omega.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct Proposal {
    centre: Vec<f64>,
    covariance: Vec<Vec<f64>>,
}

/// A subject's sample at an iterate, with its stream, so that the sample can grow.
#[derive(Debug, Clone)]
struct SubjectSample {
    sampler: ProposalSampler,
    draws: SubjectImportanceDraws,
}

/// A subject's points as the M-step reads them: whitened `z` in the iterate's basis, normalized
/// weight, and the observation term at the iterate where it is known (a draw's), none for a
/// carried point.
struct WeightedPoint {
    z: Vec<f64>,
    weight: f64,
    observation: Option<f64>,
}

/// A subject's last accepted points, as latent vectors at the iterate they moved to, for
/// `carry_previous`.
#[derive(Clone, Serialize, Deserialize)]
struct Carried {
    iteration: usize,
    points: Vec<(Vec<f64>, f64)>,
}

/// What one M-step produced from the iterate's points.
struct Candidate {
    plan: ExecutableModelPlan,
    shift: Vec<Vec<f64>>,
    points: Vec<Vec<WeightedPoint>>,
}

struct Driver<'a> {
    population: &'a SegmentedPopulation,
    policy: &'a RuntimePolicy,
    config: &'a FitConfig,
    rules: ImportanceEmPolicy,
    floor: f64,
    design: MuDesign,
    run: FitRunContext<'a>,
    blocks: BlockEvaluations,
    model: ExecutableModelPlan,
    proposals: Vec<std::result::Result<Proposal, SubjectUpdateFailure>>,
    carried: Vec<Option<Carried>>,
    draws_start: usize,
    /// The placement of the next iterate's proposals: subjects placed by their mode, and those
    /// refreshed from a moment-adapted proposal.
    mode_placed: usize,
    refreshed: Vec<SubjectId>,
    trace: Vec<ImportanceEmIteration>,
    laplace_evaluations: usize,
    surrogate_evaluations: usize,
    draws_evaluated: u64,
}

/// Where a checkpointed run keeps the driver's state (`crate::checkpointing`).
const CHECKPOINT: &str = "importance-em/state";

/// The driver between two iterates, as a checkpoint stores it: everything the next iterate and
/// the report read. The run context is not stored: the loop never adopts a point, so its start
/// is rebuilt as it was. A subject's carried points are read only under `carry_previous` and are
/// stored only then.
#[derive(Serialize, Deserialize)]
struct DriverState {
    next_iteration: usize,
    stop: Option<ImportanceEmStop>,
    model: mantra_model::ScientificModel,
    proposals: Vec<std::result::Result<Proposal, SubjectUpdateFailure>>,
    carried: Option<Vec<Option<Carried>>>,
    draws_start: usize,
    mode_placed: usize,
    refreshed: Vec<SubjectId>,
    trace: Vec<ImportanceEmIteration>,
    blocks: BlockEvaluations,
    laplace_evaluations: usize,
    surrogate_evaluations: usize,
    draws_evaluated: u64,
}

fn failure(subject: &SubjectId, stage: &str, message: String) -> SubjectUpdateFailure {
    SubjectUpdateFailure {
        subject: subject.clone(),
        stage: stage.into(),
        message,
    }
}

/// `ln |L|` of a whitening's factor: half the log-determinant of its covariance.
fn half_log_determinant(whitening: &PriorWhitening) -> f64 {
    0.5 * whitening.prior_log_determinant()
}

fn squared_norm(v: &[f64]) -> f64 {
    v.iter().map(|x| x * x).sum()
}

impl Driver<'_> {
    fn state(&self, next_iteration: usize, stop: Option<ImportanceEmStop>) -> DriverState {
        DriverState {
            next_iteration,
            stop,
            model: self.model.model.clone(),
            proposals: self.proposals.clone(),
            carried: (self.rules.failed_subject == FailedSubjectPolicy::CarryPrevious)
                .then(|| self.carried.clone()),
            draws_start: self.draws_start,
            mode_placed: self.mode_placed,
            refreshed: self.refreshed.clone(),
            trace: self.trace.clone(),
            blocks: self.blocks.clone(),
            laplace_evaluations: self.laplace_evaluations,
            surrogate_evaluations: self.surrogate_evaluations,
            draws_evaluated: self.draws_evaluated,
        }
    }

    /// Puts back the state a checkpoint stored, on the plan `initial` carries.
    fn restore(&mut self, initial: &ExecutableModelPlan, state: DriverState) -> Result<()> {
        if state.proposals.len() != self.proposals.len() {
            return Err(MantraError::Validation(format!(
                "an importance-EM checkpoint of {} subjects cannot resume a run of {}",
                state.proposals.len(),
                self.proposals.len()
            )));
        }
        self.model = initial.with_model_values(state.model)?;
        self.proposals = state.proposals;
        if let Some(carried) = state.carried {
            self.carried = carried;
        }
        self.draws_start = state.draws_start;
        self.mode_placed = state.mode_placed;
        self.refreshed = state.refreshed;
        self.trace = state.trace;
        self.blocks = state.blocks;
        self.laplace_evaluations = state.laplace_evaluations;
        self.surrogate_evaluations = state.surrogate_evaluations;
        self.draws_evaluated = state.draws_evaluated;
        Ok(())
    }

    /// The population prior's negative log density at `plan`, zero without one.
    fn prior_value(&self, plan: &ExecutableModelPlan) -> Result<f64> {
        match &self.run.prior {
            Some(prior) => Ok(prior
                .resolved
                .factor_values_at_plan(plan)?
                .iter()
                .fold(0.0, |sum, value| sum + value)),
            None => Ok(0.0),
        }
    }

    /// Places the proposals of the subjects `which` selects by their conditional mode and
    /// covariance in `evaluation`, which must be at the current model.
    fn place_by_mode(&mut self, evaluation: &PopulationEvaluation, which: &[bool]) {
        for (i, subject) in self.population.subjects.iter().enumerate() {
            if !which[i] {
                continue;
            }
            let found = evaluation
                .subjects
                .iter()
                .find(|s| s.subject == subject.subject)
                .and_then(|s| {
                    Some(Proposal {
                        centre: s.eta_whitened.clone()?,
                        covariance: s.conditional_covariance_whitened.clone()?,
                    })
                });
            self.proposals[i] = found.ok_or_else(|| {
                match evaluation
                    .failures
                    .iter()
                    .find(|f| f.subject == subject.subject)
                {
                    Some(f) => failure(
                        &subject.subject,
                        &format!("{:?}", f.stage).to_lowercase(),
                        f.message.clone(),
                    ),
                    None => failure(
                        &subject.subject,
                        "conditional_covariance",
                        "the evaluation kept no whitened mode or conditional covariance to place \
                         a proposal by"
                            .into(),
                    ),
                }
            });
        }
        self.mode_placed = which.iter().filter(|w| **w).count();
    }

    /// A production Laplace evaluation at the current model, for the proposals it places.
    fn laplace_at_current(&mut self) -> Result<std::result::Result<PopulationEvaluation, String>> {
        self.laplace_evaluations += 1;
        match self.run.try_plan(self.model.clone(), None) {
            Ok(trial) => {
                self.blocks
                    .record(of_population_evaluation(&trial.evaluation));
                Ok(Ok(trial.evaluation))
            }
            Err(error) => Ok(Err(crate::result::rejection_detail(&error))),
        }
    }

    /// Every subject's sample of `draws` at iterate `iteration`, from its proposal.
    fn sample(
        &self,
        iteration: usize,
        draws: usize,
    ) -> Result<Vec<std::result::Result<SubjectSample, SubjectUpdateFailure>>> {
        let model = &self.model;
        let whitening = subject_whitening(model)?;
        let settings = self.rules.settings(draws);
        let indices: Vec<usize> = (0..self.population.subjects.len()).collect();
        let placed = mantra_exec::map(Axis::Subject, &indices, |&i| {
            let subject = &self.population.subjects[i];
            let proposal = self.proposals[i].as_ref().map_err(Clone::clone)?;
            let bound = mantra_engine::covariates::bind_subject_covariates(model, subject)
                .map_err(|e| failure(&subject.subject, "covariate_binding", e.to_string()))?;
            let key = ImportanceKey {
                seed: self.rules.seed,
                run: STREAM_RUN,
                iteration,
            };
            let sampler = ProposalSampler::new(
                whitening.dimension(),
                &proposal.centre,
                &proposal.covariance,
                key,
                &settings,
                subject.subject.0.as_str(),
            )
            .map_err(|e| failure(&subject.subject, "proposal", e.to_string()))?;
            Ok((bound, sampler))
        });
        let (mut subjects, mut samples) = (Vec::new(), Vec::new());
        for (i, placed) in placed.iter().enumerate() {
            if let Ok((bound, sampler)) = placed {
                let plan = bound.as_ref().unwrap_or(model);
                subjects.push((plan, &self.population.subjects[i]));
                samples.push((sampler.clone(), SubjectImportanceDraws::default()));
            }
        }
        let solver = self.policy.generic_ode_solver;
        draw_subjects(&subjects, &whitening, solver, draws, &mut samples)?;
        let mut samples = samples.into_iter();
        Ok(placed
            .iter()
            .map(|placed| {
                placed.as_ref().map_err(Clone::clone).map(|_| {
                    let (sampler, draws) = samples.next().expect("a placed subject's sample");
                    SubjectSample { sampler, draws }
                })
            })
            .collect())
    }

    /// The same samples, each grown by `extra` draws from where its stream stopped.
    fn append(&self, samples: &[SubjectSample], extra: usize) -> Result<Vec<SubjectSample>> {
        let model = &self.model;
        let whitening = subject_whitening(model)?;
        let population = &self.population.subjects[..samples.len()];
        let bound = mantra_exec::try_map(Axis::Subject, population, |subject| {
            mantra_engine::covariates::bind_subject_covariates(model, subject)
        })?;
        let subjects: Vec<_> = bound
            .iter()
            .zip(population)
            .map(|(bound, subject)| (bound.as_ref().unwrap_or(model), subject))
            .collect();
        let mut grown: Vec<_> = samples
            .iter()
            .map(|sample| (sample.sampler.clone(), sample.draws.clone()))
            .collect();
        let solver = self.policy.generic_ode_solver;
        draw_subjects(&subjects, &whitening, solver, extra, &mut grown)?;
        Ok(grown
            .into_iter()
            .map(|(sampler, draws)| SubjectSample { sampler, draws })
            .collect())
    }

    /// Each subject's weighted points at the iterate: its draws with a positive weight, or, under
    /// `carry_previous`, its last accepted points. A subject with neither is a failure.
    fn points(
        &self,
        samples: &[SubjectSample],
        whitening: &PriorWhitening,
        record: &mut ImportanceEmIteration,
    ) -> Result<Vec<Vec<WeightedPoint>>> {
        let mut all = Vec::with_capacity(samples.len());
        for (i, sample) in samples.iter().enumerate() {
            let subject = &self.population.subjects[i].subject;
            if let Some(weights) = sample.draws.normalized_weights() {
                all.push(
                    sample
                        .draws
                        .draws
                        .iter()
                        .zip(weights)
                        .filter(|(_, w)| *w > 0.0)
                        .map(|(draw, weight)| WeightedPoint {
                            z: draw.z.clone(),
                            weight,
                            observation: Some(draw.observation),
                        })
                        .collect(),
                );
                continue;
            }
            let message = match sample.draws.estimate(subject.0.as_str()) {
                Err(error) => error.to_string(),
                Ok(_) => "no draw has a weight".into(),
            };
            match (self.rules.failed_subject, &self.carried[i]) {
                (FailedSubjectPolicy::CarryPrevious, Some(carried)) => {
                    record
                        .carried_subjects
                        .push((subject.clone(), carried.iteration));
                    let mut points = Vec::with_capacity(carried.points.len());
                    for (eta, weight) in &carried.points {
                        points.push(WeightedPoint {
                            z: whitening.coordinates(eta)?,
                            weight: *weight,
                            observation: None,
                        });
                    }
                    all.push(points);
                }
                _ => {
                    record
                        .failed_subjects
                        .push(failure(subject, "importance_weights", message));
                    all.push(Vec::new());
                }
            }
        }
        Ok(all)
    }

    /// The shared M-step from `points`. `Err(stop)` ends the stage at the current model with the
    /// refusal in `record`.
    fn m_step(
        &mut self,
        points: Vec<Vec<WeightedPoint>>,
        record: &mut ImportanceEmIteration,
    ) -> Result<std::result::Result<Candidate, ImportanceEmStop>> {
        let model = self.model.clone();
        let lower = model.omega_lower()?.to_vec();
        let whitening = subject_whitening(&model)?;
        let order = self.policy.execution.reduction();
        let sets: Vec<SubjectLatentSet> = self
            .population
            .subjects
            .iter()
            .zip(&points)
            .map(|(subject, points)| SubjectLatentSet::Points {
                subject: subject.subject.clone(),
                points: points
                    .iter()
                    .map(|point| LatentPoint {
                        z: point.z.clone(),
                        weight: point.weight,
                        covariance: None,
                    })
                    .collect(),
            })
            .collect();
        let refuse = |record: &mut ImportanceEmIteration, detail: String| {
            record.refusal = Some(detail);
            Ok(Err(ImportanceEmStop::MStepFailed))
        };
        let closed =
            match SufficientStatistics::accumulate(&sets, &lower, order).and_then(|stats| {
                crate::expectation_maximization::m_step::closed_form_m_step_with_prior(
                    &model,
                    &stats,
                    &self.design,
                    order,
                    self.run.prior.as_ref().map(|prior| &prior.bound),
                    None,
                )
            }) {
                Ok(closed) => closed,
                Err(error) => return refuse(record, crate::result::rejection_detail(&error)),
            };
        record.population_moves = closed.moves.clone();
        // The surrogate's points: every weighted point in latent units, moved with the closed
        // form's means so that each individual parameter stays where the E-step drew it.
        let surrogate_points = || -> Vec<Vec<SurrogatePoint>> {
            points
                .iter()
                .zip(&closed.shift)
                .map(|(points, shift)| {
                    points
                        .iter()
                        .map(|point| {
                            let shifted: Vec<f64> =
                                point.z.iter().zip(shift).map(|(z, d)| z - d).collect();
                            SurrogatePoint {
                                eta: whitening.latent(&shifted),
                                weight: point.weight,
                                covariance: None,
                                predictions: None,
                            }
                        })
                        .collect()
                })
                .collect()
        };
        let prior = self.run.prior.as_ref().map(|prior| &prior.bound);
        let steps = self.rules.conditional_maximization_steps;
        let tolerance = self.config.gradient_tolerance;
        let outcome = match self.rules.conditional_maximization {
            ConditionalMaximizationMethod::TrustRegion => {
                crate::expectation_maximization::surrogate::conditional_maximization(
                    closed.base.clone(),
                    self.population,
                    self.policy,
                    surrogate_points(),
                    &closed.values,
                    prior,
                    steps,
                    tolerance,
                )
            }
            ConditionalMaximizationMethod::FirstOrder => {
                let draws: Vec<Vec<WeightedDraw>> = points
                    .iter()
                    .zip(&closed.shift)
                    .map(|(points, shift)| {
                        points
                            .iter()
                            .map(|point| WeightedDraw {
                                w: point.z.iter().zip(shift).map(|(z, d)| z - d).collect(),
                                weight: point.weight,
                            })
                            .collect()
                    })
                    .collect();
                crate::expectation_maximization::first_order_maximization::conditional_maximization(
                    closed.base.clone(),
                    self.population,
                    self.policy,
                    &draws,
                    &closed.values,
                    prior,
                    steps,
                    tolerance,
                )
            }
        };
        let maximized = match outcome? {
            Ok(found) => {
                self.surrogate_evaluations += found.evaluations;
                record.surrogate_before = found.before;
                record.surrogate_after = found.after;
                record.surrogate_iterations = found.iterations;
                record.surrogate_stop = found.stop;
                found.plan
            }
            Err(detail) => return refuse(record, detail),
        };
        let candidate = match maximized.with_free_omega_factor(&closed.free_factor) {
            Ok(candidate) => candidate,
            Err(error) => return refuse(record, crate::result::rejection_detail(&error)),
        };
        if let Some(detail) = crate::chart::covariance_pivot_refusal(&candidate, self.floor)? {
            record.refusal = Some(detail);
            return Ok(Err(ImportanceEmStop::CovariancePivotFloor));
        }
        Ok(Ok(Candidate {
            plan: candidate,
            shift: closed.shift,
            points,
        }))
    }

    /// The change in `Q` the candidate makes at the iterate's points, and its asymptotic standard
    /// error (`docs/extended-inference.md` section 4). `Err` names a point the candidate cannot
    /// score.
    fn ascent(&self, candidate: &Candidate) -> Result<std::result::Result<(f64, f64), String>> {
        let old = subject_whitening(&self.model)?;
        let new = subject_whitening(&candidate.plan)?;
        let log_determinants = half_log_determinant(&old) - half_log_determinant(&new);
        let solver = self.policy.generic_ode_solver;
        let indices: Vec<usize> = (0..self.population.subjects.len()).collect();
        let terms = mantra_exec::map(Axis::Subject, &indices, |&i| {
            let subject = &self.population.subjects[i];
            let id = subject.subject.0.as_str();
            let bind = |plan: &ExecutableModelPlan| {
                mantra_engine::covariates::bind_subject_covariates(plan, subject)
                    .map_err(|e| format!("subject {id}: {e}"))
            };
            let bound_old = bind(&self.model)?;
            let at_old = bound_old.as_ref().unwrap_or(&self.model);
            let bound_new = bind(&candidate.plan)?;
            let at_new = bound_new.as_ref().unwrap_or(&candidate.plan);
            // Each plan and the subject are the same at every point (issue #425).
            let value = |plan| {
                mantra_engine::kernel_program::SubjectValue::of_bound_plan(plan, subject, solver)
            };
            let (mut at_old, mut at_new) = (value(at_old), value(at_new));
            let observation = |plan: &mut mantra_engine::kernel_program::SubjectValue<'_>,
                               eta: &[f64],
                               which: &str| {
                match plan.observation_nll(eta) {
                    Ok(value) if value.is_finite() => Ok(value),
                    Ok(value) => Err(format!(
                        "subject {id}'s point has the observation term {value} at the {which}"
                    )),
                    Err(error) => Err(format!("subject {id}'s point at the {which}: {error}")),
                }
            };
            let shift = &candidate.shift[i];
            let mut changes = Vec::with_capacity(candidate.points[i].len());
            for point in &candidate.points[i] {
                let observation_old = match point.observation {
                    Some(value) => value,
                    None => observation(&mut at_old, &old.latent(&point.z), "iterate")?,
                };
                let shifted: Vec<f64> = point.z.iter().zip(shift).map(|(z, d)| z - d).collect();
                let eta_new = old.latent(&shifted);
                let z_new = new.coordinates(&eta_new).map_err(|e| e.to_string())?;
                let observation_new = observation(&mut at_new, &eta_new, "candidate")?;
                changes.push(
                    (observation_old - observation_new)
                        + 0.5 * (squared_norm(&point.z) - squared_norm(&z_new))
                        + log_determinants,
                );
            }
            let mean: f64 = candidate.points[i]
                .iter()
                .zip(&changes)
                .map(|(point, d)| point.weight * d)
                .sum();
            let variance: f64 = candidate.points[i]
                .iter()
                .zip(&changes)
                .map(|(point, d)| point.weight * point.weight * (d - mean) * (d - mean))
                .sum();
            Ok::<_, String>((mean, variance))
        });
        let order = self.policy.execution.reduction();
        let mut change = Accumulator::scalar(order);
        let mut variance = Accumulator::scalar(order);
        for term in terms {
            match term {
                Ok((mean, var)) => {
                    change.add(&mean);
                    variance.add(&var);
                }
                Err(detail) => return Ok(Err(detail)),
            }
        }
        // A declared population prior moves deterministically with the step.
        let prior = self.prior_value(&self.model)? - self.prior_value(&candidate.plan)?;
        Ok(Ok((change.finish() + prior, variance.finish().sqrt())))
    }

    /// The moment-adapted proposals at the candidate: each subject's weighted mean and covariance
    /// of its draws, moved with the M-step's means and re-expressed in the candidate's basis.
    /// `None` for a subject below the refresh floor or whose covariance has no factor.
    fn moment_proposals(
        &self,
        samples: &[SubjectSample],
        candidate: &Candidate,
    ) -> Result<Vec<Option<Proposal>>> {
        let old = subject_whitening(&self.model)?;
        let new = subject_whitening(&candidate.plan)?;
        let q = old.dimension();
        // M = L_new^-1 L_old, column by column.
        let mut columns = Vec::with_capacity(q);
        for j in 0..q {
            let mut unit = vec![0.0; q];
            unit[j] = 1.0;
            columns.push(new.coordinates(&old.latent(&unit))?);
        }
        let map = |v: &[f64]| -> Vec<f64> {
            (0..q)
                .map(|a| (0..q).map(|b| columns[b][a] * v[b]).sum())
                .collect()
        };
        let floor = self.rules.proposal_policy.refresh_floor();
        let mut proposals = Vec::with_capacity(samples.len());
        for (i, sample) in samples.iter().enumerate() {
            let Some(weights) = sample.draws.normalized_weights() else {
                proposals.push(None);
                continue;
            };
            let effective = 1.0 / weights.iter().map(|w| w * w).sum::<f64>();
            if effective < floor {
                proposals.push(None);
                continue;
            }
            let shift = &candidate.shift[i];
            let moved: Vec<(Vec<f64>, f64)> = sample
                .draws
                .draws
                .iter()
                .zip(&weights)
                .filter(|(_, w)| **w > 0.0)
                .map(|(draw, w)| {
                    let shifted: Vec<f64> = draw.z.iter().zip(shift).map(|(z, d)| z - d).collect();
                    (map(&shifted), *w)
                })
                .collect();
            let centre: Vec<f64> = (0..q)
                .map(|a| moved.iter().map(|(z, w)| w * z[a]).sum())
                .collect();
            let covariance: Vec<Vec<f64>> = (0..q)
                .map(|a| {
                    (0..q)
                        .map(|b| {
                            moved
                                .iter()
                                .map(|(z, w)| w * (z[a] - centre[a]) * (z[b] - centre[b]))
                                .sum()
                        })
                        .collect()
                })
                .collect();
            proposals.push(
                mantra_model::cholesky(&covariance)
                    .ok()
                    .map(|_| Proposal { centre, covariance }),
            );
        }
        Ok(proposals)
    }

    /// One iterate from the current model. `Some(stop)` ends the stage.
    #[allow(clippy::too_many_lines)]
    fn iterate(&mut self, iteration: usize) -> Result<Option<ImportanceEmStop>> {
        let model = self.model.clone();
        let whitening = subject_whitening(&model)?;
        let mut record = ImportanceEmIteration {
            iteration,
            coordinates: read_coordinates(&model)?.to_theta_order_vec(),
            mode_placed_subjects: self.mode_placed,
            refreshed_subjects: std::mem::take(&mut self.refreshed),
            zero_weight_draws: 0,
            failed_draws: 0,
            smallest_effective_sample_size: 0.0,
            failed_subjects: Vec::new(),
            carried_subjects: Vec::new(),
            ascents: Vec::new(),
            population_moves: Vec::new(),
            surrogate_before: None,
            surrogate_after: None,
            surrogate_iterations: 0,
            surrogate_stop: None,
            chart_change: None,
            accepted: false,
            next_draws: None,
            refusal: None,
        };
        let mut draws = self.draws_start;
        let mut samples = Vec::with_capacity(self.population.subjects.len());
        for outcome in self.sample(iteration, draws)? {
            match outcome {
                Ok(sample) => samples.push(sample),
                Err(failure) => record.failed_subjects.push(failure),
            }
        }
        if !record.failed_subjects.is_empty() {
            record.refusal = Some(format!(
                "{} of {} subjects have no proposal at this iterate",
                record.failed_subjects.len(),
                self.population.subjects.len()
            ));
            self.trace.push(record);
            return Ok(Some(ImportanceEmStop::FailedSubjectUpdate));
        }
        self.draws_evaluated += (draws * samples.len()) as u64;
        let z_alpha =
            mantra_engine::diagnostics::standard_normal_quantile(1.0 - self.rules.ascent.alpha);
        let z_beta =
            mantra_engine::diagnostics::standard_normal_quantile(1.0 - self.rules.ascent.beta);
        let z_gamma =
            mantra_engine::diagnostics::standard_normal_quantile(1.0 - self.rules.ascent.gamma);
        let (candidate, change, error) = loop {
            record.zero_weight_draws = samples.iter().map(|s| s.draws.zero_weight_draws).sum();
            record.failed_draws = samples.iter().map(|s| s.draws.failed_draws).sum();
            record.smallest_effective_sample_size = samples
                .iter()
                .map(|s| {
                    s.draws
                        .normalized_weights()
                        .map_or(0.0, |w| 1.0 / w.iter().map(|w| w * w).sum::<f64>())
                })
                .fold(f64::INFINITY, f64::min);
            record.failed_subjects.clear();
            record.carried_subjects.clear();
            let points = self.points(&samples, &whitening, &mut record)?;
            if !record.failed_subjects.is_empty() {
                record.refusal = Some(format!(
                    "{} of {} subjects have no draw with a weight at this iterate ({})",
                    record.failed_subjects.len(),
                    self.population.subjects.len(),
                    self.rules.failed_subject.name()
                ));
                self.trace.push(record);
                return Ok(Some(ImportanceEmStop::FailedSubjectUpdate));
            }
            let candidate = match self.m_step(points, &mut record)? {
                Ok(candidate) => candidate,
                Err(stop) => {
                    self.trace.push(record);
                    return Ok(Some(stop));
                }
            };
            let (change, error) = match self.ascent(&candidate)? {
                Ok(found) => found,
                Err(detail) => {
                    record.refusal = Some(format!(
                        "the M-step's candidate cannot be scored at the iterate's draws: {detail}"
                    ));
                    self.trace.push(record);
                    return Ok(Some(ImportanceEmStop::MStepFailed));
                }
            };
            let lower = change - z_alpha * error;
            let accepted = lower > 0.0;
            record.ascents.push(ImportanceEmAscent {
                draws_per_subject: draws,
                delta_q: change,
                standard_error: error,
                lower_bound: lower,
                upper_bound: change + z_gamma * error,
                accepted,
            });
            if accepted {
                break (candidate, change, error);
            }
            // Caffo, Jank and Jones's stop is on their expression (13) whether or not the step's
            // ascent was shown: an upper bound below the tolerance says the change in Q is too
            // small to detect, which is when appending draws stops paying. The candidate is not
            // adopted; the stage stops at the last accepted iterate.
            if change + z_gamma * error < self.rules.ascent.tolerance
                && record.failed_draws == 0
                && record.carried_subjects.is_empty()
            {
                record.refusal = Some(format!(
                    "the step's change in Q was not shown positive, and its upper bound \
                     {:.4e} is below the tolerance {:.4e}: stationary at the last accepted \
                     iterate",
                    change + z_gamma * error,
                    self.rules.ascent.tolerance
                ));
                self.trace.push(record);
                return Ok(Some(ImportanceEmStop::Stationary));
            }
            // Not resolved: grow every subject's sample on its own stream and step again.
            let extra = draws.div_ceil(self.rules.ascent.growth_divisor).max(1);
            if draws + extra > self.rules.ascent.maximum_draws {
                record.refusal = Some(format!(
                    "the step's change in Q, {change:.4e} with standard error {error:.4e}, was not \
                     shown positive within {} draws per subject",
                    self.rules.ascent.maximum_draws
                ));
                self.trace.push(record);
                return Ok(Some(ImportanceEmStop::DrawBudget));
            }
            samples = self.append(&samples, extra)?;
            self.draws_evaluated += (extra * samples.len()) as u64;
            draws += extra;
        };

        // Adopt the candidate.
        record.chart_change = Some(crate::chart::chart_change(&model, &candidate.plan)?);
        record.accepted = true;
        // The next iterate's starting sample: large enough that a step of this size would be
        // resolved with type-2 error beta (their equation 15), never below this iterate's start.
        let sigma2 = draws as f64 * error * error;
        let needed = sigma2 * (z_alpha + z_beta).powi(2) / (change * change);
        let next = if needed.is_finite() {
            (needed.ceil() as usize).max(self.draws_start)
        } else {
            self.draws_start
        }
        .min(self.rules.ascent.maximum_draws);
        record.next_draws = Some(next);
        self.draws_start = next;
        // Each subject's points, at the individual parameters the M-step kept, for a later
        // `carry_previous`.
        for (i, points) in candidate.points.iter().enumerate() {
            if record
                .carried_subjects
                .iter()
                .any(|(id, _)| *id == self.population.subjects[i].subject)
            {
                continue;
            }
            let shift = &candidate.shift[i];
            self.carried[i] = Some(Carried {
                iteration,
                points: points
                    .iter()
                    .map(|point| {
                        let shifted: Vec<f64> =
                            point.z.iter().zip(shift).map(|(z, d)| z - d).collect();
                        (whitening.latent(&shifted), point.weight)
                    })
                    .collect(),
            });
        }
        let moments = if self
            .rules
            .proposal_policy
            .refreshes_every_subject(iteration + 1)
        {
            None
        } else {
            Some(self.moment_proposals(&samples, &candidate)?)
        };
        let upper = change + z_gamma * error;
        let stationary = upper < self.rules.ascent.tolerance
            && record.failed_draws == 0
            && record.carried_subjects.is_empty();
        self.model = candidate.plan;
        self.trace.push(record);

        // The next iterate's proposals.
        let n = self.population.subjects.len();
        let which: Vec<bool> = match &moments {
            None => vec![true; n],
            Some(moments) => moments.iter().map(Option::is_none).collect(),
        };
        if let Some(moments) = moments {
            for (i, proposal) in moments.into_iter().enumerate() {
                if let Some(proposal) = proposal {
                    self.proposals[i] = Ok(proposal);
                }
            }
        }
        self.mode_placed = 0;
        if which.iter().any(|w| *w) {
            match self.laplace_at_current()? {
                Ok(evaluation) => self.place_by_mode(&evaluation, &which),
                Err(detail) => {
                    if let Some(last) = self.trace.last_mut() {
                        last.refusal = Some(format!(
                            "the Laplace evaluation that places the next iterate's proposals \
                             failed: {detail}"
                        ));
                    }
                    return Ok(Some(ImportanceEmStop::FailedEvaluation));
                }
            }
            if !self
                .rules
                .proposal_policy
                .refreshes_every_subject(iteration + 1)
            {
                self.refreshed = self
                    .population
                    .subjects
                    .iter()
                    .zip(&which)
                    .filter(|(_, w)| **w)
                    .map(|(s, _)| s.subject.clone())
                    .collect();
            }
        }
        Ok(stationary.then_some(ImportanceEmStop::Stationary))
    }
}

/// Runs the importance-sampling EM stage from `initial` (see the module doc). `config` must
/// declare the `ImportanceSamplingEm` objective; the rules are `config.importance_em`'s. A plan
/// or population the shared M-step is not derived for is refused by name.
pub fn fit_importance_em(
    initial: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &FitConfig,
) -> Result<ImportanceEmFitResult> {
    crate::population_prior::require_read_by(config, ENTRY_POINT)?;
    crate::model_events_support::check_model_events_fit_on(
        OptimizerKind::ImportanceEm,
        initial,
        config,
        ENTRY_POINT,
    )?;
    mantra_engine::prepared::region(&population.subjects, policy.num_threads, || {
        fit_in_region(initial, population, policy, config)
    })?
}

#[allow(clippy::too_many_lines)]
fn fit_in_region(
    initial: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &FitConfig,
) -> Result<ImportanceEmFitResult> {
    crate::first_order::validate_population_objective(OptimizerKind::ImportanceEm, config)?;
    policy.generic_ode_solver.tolerances.validate()?;
    let bound = crate::dispatch::bind_for_fit(initial, population)?;
    let initial = bound.as_ref();
    crate::catalog::validate_plan_structure(initial, ENTRY_POINT)?;
    crate::expectation_maximization::refuse_unsupported_for(
        initial,
        population,
        WHAT,
        crate::expectation_maximization::Consumer::DrawMStep,
    )?;
    let rules = config.importance_em.clone().unwrap_or_default();
    rules.validate()?;
    let floor = config.covariance_pivot_floor()?;
    // The Laplace evaluations that place proposals keep each subject's conditional covariance and
    // name a failed subject rather than failing as a whole.
    let mut stage_policy = policy.clone();
    stage_policy.retain_conditional_covariance = true;
    stage_policy.capture_subject_failures = true;
    stage_policy.retry_captured_subjects = true;
    let design = MuDesign::new(
        initial,
        population
            .subjects
            .iter()
            .map(mantra_engine::covariates::resolve_subject_covariates)
            .collect(),
    );
    let run = FitRunContext::start(initial, population, &stage_policy, config)?;
    let mut blocks = BlockEvaluations::default();
    blocks.record(of_population_evaluation(&run.evaluation));
    let start = run.evaluation.clone();
    let n = population.subjects.len();
    let mut driver = Driver {
        population,
        policy: &stage_policy,
        config,
        rules: rules.clone(),
        floor,
        design,
        run,
        blocks,
        model: initial.clone(),
        proposals: (0..n)
            .map(|i| {
                Err(failure(
                    &population.subjects[i].subject,
                    "proposal",
                    "not placed".into(),
                ))
            })
            .collect(),
        carried: vec![None; n],
        draws_start: rules.draws,
        mode_placed: 0,
        refreshed: Vec::new(),
        trace: Vec::new(),
        laplace_evaluations: 1,
        surrogate_evaluations: 0,
        draws_evaluated: 0,
    };
    let checkpointing = crate::checkpointing::Checkpointing::current();
    let mut stop = None;
    let mut first_iteration = 0;
    match checkpointing
        .as_ref()
        .map(|checkpointing| checkpointing.load::<DriverState>(CHECKPOINT))
        .transpose()?
        .flatten()
    {
        Some(state) => {
            first_iteration = state.next_iteration;
            stop = state.stop;
            driver.restore(initial, state)?;
        }
        None => driver.place_by_mode(&start, &vec![true; n]),
    }
    if stop.is_none() {
        // A resumed run counts what is left of its budget.
        let left = rules.iterations.saturating_sub(first_iteration);
        let done = crate::run_context::stage_iterations(left);
        for iteration in first_iteration..rules.iterations {
            crate::run_context::attempt_started();
            let found = driver.iterate(iteration)?;
            done.tick();
            if let Some(checkpointing) = &checkpointing {
                checkpointing.write(CHECKPOINT, &driver.state(iteration + 1, found))?;
            }
            if let Some(found) = found {
                stop = Some(found);
                break;
            }
        }
    }
    let stop = stop.unwrap_or(ImportanceEmStop::Budget);

    // The reported point: the last accepted iterate, its Laplace evaluation for the audit and the
    // latent seed, and the evaluation-only estimate that is the stage's objective.
    let Driver {
        mut run,
        mut blocks,
        model: last,
        trace,
        design,
        mut laplace_evaluations,
        surrogate_evaluations,
        draws_evaluated,
        ..
    } = driver;
    if trace.iter().any(|iteration| iteration.accepted) {
        laplace_evaluations += 1;
        let trial = run.try_plan(last, None)?;
        run.adopt(trial);
        blocks.record(of_population_evaluation(&run.evaluation));
    }
    let model = run.model.clone();
    let evaluation = run.evaluation.clone();
    let mut failures = Vec::new();
    let mut seed_subjects = Vec::new();
    for subject in &population.subjects {
        match evaluation
            .subjects
            .iter()
            .find(|s| s.subject == subject.subject)
            .and_then(|s| s.eta_whitened.clone())
        {
            Some(z) => seed_subjects.push((subject.subject.clone(), z)),
            None => failures.push(
                match evaluation
                    .failures
                    .iter()
                    .find(|f| f.subject == subject.subject)
                {
                    Some(f) => failure(
                        &subject.subject,
                        &format!("{:?}", f.stage).to_lowercase(),
                        f.message.clone(),
                    ),
                    None => failure(
                        &subject.subject,
                        "conditional_mode",
                        "the evaluation kept no whitened mode".into(),
                    ),
                },
            ),
        }
    }
    let final_config = FitConfig {
        population_objective: PopulationObjective::ImportanceSamplingContinuous,
        importance_sampling: Some(rules.final_evaluation.clone()),
        importance_em: None,
        ..config.clone()
    };
    let final_evaluation =
        crate::importance::evaluate_importance_sampling(&model, population, policy, &final_config)?;
    let objective = final_evaluation.objective;
    let finite_accepted_point = final_evaluation.finite_accepted_point && failures.is_empty();
    let mut boundary_diagnostics = vec![format!(
        "{IMPORTANCE_EM_OBJECTIVE}'s objective is the evaluation-only importance estimate \
         ({}) at its last iterate, on its own streams; the surrogate and each iterate's change \
         in it are reported apart",
        final_evaluation.objective_name
    )];
    boundary_diagnostics.extend(final_evaluation.unqualified.iter().map(|why| {
        format!(
            "the final {} is not qualified: {why}",
            final_evaluation.objective_name
        )
    }));
    let conditional_hessian_audit = crate::conditional_hessian_audit::attach(
        crate::conditional_hessian_audit::audit_blocks(
            &mantra_engine::prior_whitened_curvature::single_level_block_curvatures(
                &model,
                population,
                &stage_policy,
                &evaluation,
            ),
            &crate::conditional_hessian_audit::AuditContext::single_level(
                &model,
                &stage_policy,
                config.marginal_approximation,
                &evaluation.objective_name,
                evaluation.failures.len(),
            ),
            config.conditional_hessian_flag_below()?,
        ),
        &mut boundary_diagnostics,
    );
    let block_evaluations = crate::block_evaluations::report(
        &blocks,
        crate::conditional_hessian_audit::BlockKind::Subject,
        population.subjects.len(),
        &of_population_evaluation(&evaluation),
        &mut boundary_diagnostics,
    );
    let latent_seed =
        finite_accepted_point.then(|| crate::iterative_two_stage::IterativeTwoStageLatentSeed {
            effects: model.eta_ids.iter().map(|id| id.0.clone()).collect(),
            covariance_factor: model
                .omega_lower()
                .map(<[Vec<f64>]>::to_vec)
                .unwrap_or_default(),
            subjects: seed_subjects,
        });
    Ok(ImportanceEmFitResult {
        objective_name: IMPORTANCE_EM_OBJECTIVE.into(),
        evaluator: final_evaluation.objective_name.clone(),
        surrogate: CONDITIONAL_GAUSSIAN_MOMENT_SURROGATE.into(),
        optimizer: OptimizerKind::ImportanceEm.name().into(),
        metric: "none: importance-weighted moments of each subject's draws, a moment update of \
                 Omega, a GLS of the mu-referenced population parameters, and the surrogate's \
                 exact Hessian in its trust region"
            .into(),
        rules,
        model: model.model.clone(),
        objective,
        objective_standard_error: final_evaluation.standard_error,
        converged: stop.converged(),
        stop,
        finite_accepted_point,
        total_subjects: population.subjects.len(),
        failures,
        parameters: theta_parameter_names(&model),
        iterations: trace,
        population_prior: final_evaluation.population_prior.clone(),
        final_evaluation: Box::new(final_evaluation),
        mu_reference: model.mu_reference.clone(),
        regressed_coefficients: design.regressed.iter().map(|c| c.0.clone()).collect(),
        unregressed_coefficients: design
            .not_regressed
            .iter()
            .map(|(c, why)| (c.0.clone(), why.clone()))
            .collect(),
        conditional_hessian_audit,
        block_evaluations,
        boundary_diagnostics,
        laplace_evaluations,
        surrogate_evaluations,
        draws_evaluated,
        latent_seed,
        held: model.held_parameter_request(),
        execution: (!policy.execution.is_default()).then(|| policy.execution.provenance()),
    })
}
