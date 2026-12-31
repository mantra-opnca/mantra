//! The SAEM loop (issue #54): per iteration, every subject's chains swept at the iterate, their
//! states' moments blended into the running statistics with the iteration's step size, and the
//! shared M-step from the average.

#![allow(clippy::needless_range_loop)]

use mantra_data::SegmentedPopulation;
use mantra_engine::conditional_sampler::{
    class_log_terms, class_plans, refresh_together, subject_whitening, sweep_together,
    ChainOfSubject, ConditionalChain, KernelCounts, SweepKey,
};
use mantra_engine::ode_batch::{self, OdeBatchOrder};
use mantra_engine::prior_whitening::PriorWhitening;
use mantra_engine::residual_term::ResidualTerm;
use mantra_exec::reduce::Accumulator;
use mantra_exec::Axis;
use mantra_information::block_evaluations::{of_population_evaluation, BlockEvaluations};
use mantra_information::{
    subject_whitened_joint_blocks_at, theta_parameter_names, OmegaPrecomputedDerivatives,
};
use mantra_model::{ExecutableModelPlan, RuntimePolicy};
use mantra_types::{math, MantraError, Result, SubjectId};
use std::sync::Arc;

use super::result::{
    SaemChainSummary, SaemFitResult, SaemIteration, SaemPhase, SaemStationarity, SaemStop,
};
use super::{SaemPolicy, SAEM_OBJECTIVE};
use crate::expectation_maximization::classes;
use crate::expectation_maximization::occasion_replicas::OccasionReplicas;
use crate::expectation_maximization::surrogate;
use crate::expectation_maximization::{
    ClosedFormUpdate, LatentPoint, MuDesign, SubjectLatentSet, SubjectUpdateFailure,
    SufficientStatistics, SurrogatePoint, CONDITIONAL_GAUSSIAN_MOMENT_SURROGATE,
};
use crate::held_zero_form::HeldAtZero;
use crate::run_context::FitRunContext;
use crate::{read_coordinates, FitConfig, OptimizerKind};

const ENTRY_POINT: &str = "fit_saem";
const WHAT: &str = "the SAEM reference stage (issue #54)";
/// The run id of every chain stream of the stage.
const STREAM_RUN: &str = "saem/v1";
const INITIAL_STREAM_RUN: &str = "saem_initial";

/// One subject's complete-data score and Hessian over its chains at an iterate: the means over
/// chains of the gradient, the Hessian and the gradient's outer product.
struct SubjectScore {
    gradient: Vec<f64>,
    hessian: Vec<Vec<f64>>,
    outer: Vec<Vec<f64>>,
}

/// One subject's sweep of an iteration.
struct SubjectSweep {
    chains: Vec<ConditionalChain>,
    proposals: [KernelCounts; 3],
    score: Option<SubjectScore>,
}

/// The running stochastic-approximation averages of the stationarity statistic.
struct ScoreAverage {
    /// Each subject's averaged score.
    subject: Vec<Vec<f64>>,
    /// The averaged sum of the subjects' expected complete-data Hessians.
    hessian: Vec<Vec<f64>>,
    /// The averaged sum of the subjects' expected score outer products.
    outer: Vec<Vec<f64>>,
}

/// One retained iteration's chain states, in latent units, with its averaging weight.
struct Retained {
    weight: f64,
    /// Per subject, per chain.
    eta: Vec<Vec<Vec<f64>>>,
    /// Per subject, per chain: every record's prediction at the state, held where the surrogate
    /// moved residual parameters alone in the state's own iteration (issue #448). The closed form
    /// keeps each individual parameter where its chain found it, so the predictions stay.
    predictions: Vec<Vec<Option<Arc<[f64]>>>>,
    /// Per subject, per chain: each mixture class's posterior probability given the records and
    /// the state, at the iterate it was drawn at; empty without a mixture (issue #308).
    classes: Vec<Vec<Vec<f64>>>,
    /// Per subject, per class: how far the closed forms since have moved the state as a point of
    /// that class, in latent units; empty without a mixture, whose `eta` moves itself.
    class_shift: Vec<Vec<Vec<f64>>>,
}

/// The points a chain state gives, each class it may be of with its probability; one of no class
/// without a mixture.
fn state_points(of_class: &[f64]) -> Vec<(Option<usize>, f64)> {
    if of_class.is_empty() {
        return vec![(None, 1.0)];
    }
    let weighted = of_class.iter().copied().enumerate();
    weighted
        .filter(|(_, p)| *p > 0.0)
        .map(|(k, p)| (Some(k), p))
        .collect()
}

/// The class with the largest probability, the first of equals.
fn most_probable(of_class: &[f64]) -> usize {
    let mut best = 0;
    for (k, p) in of_class.iter().enumerate() {
        if *p > of_class[best] {
            best = k;
        }
    }
    best
}

struct Driver<'a> {
    population: &'a SegmentedPopulation,
    policy: &'a RuntimePolicy,
    config: &'a FitConfig,
    rules: SaemPolicy,
    floor: f64,
    design: MuDesign,
    /// The latent variable the stationarity statistic's derivatives are taken under.
    centering: mantra_information::louis::LatentCentering,
    prior: Option<crate::population_prior::BoundPopulationPrior>,
    model: ExecutableModelPlan,
    /// Per subject, per chain, in the whitened basis of `model`'s Omega.
    chains: Vec<Vec<ConditionalChain>>,
    statistics: Option<SufficientStatistics>,
    /// The running stochastic-approximation average of each mixture class's mean posterior
    /// probability, which is the class weights' update.
    class_probabilities: Option<Vec<f64>>,
    retained: Vec<Retained>,
    score: Option<ScoreAverage>,
    trace: Vec<SaemIteration>,
    proposals: [KernelCounts; 3],
    surrogate_evaluations: usize,
}

fn failure(subject: &SubjectId, stage: &str, error: &MantraError) -> SubjectUpdateFailure {
    SubjectUpdateFailure {
        subject: subject.clone(),
        stage: stage.into(),
        message: error.to_string(),
    }
}

fn latent(lower: &[Vec<f64>], z: &[f64]) -> Vec<f64> {
    (0..lower.len())
        .map(|i| (0..=i).map(|k| lower[i][k] * z[k]).sum())
        .collect()
}

/// What `chains` proposed since `before`.
fn proposals_since(chains: &[ConditionalChain], before: &[ConditionalChain]) -> [KernelCounts; 3] {
    let mut proposals = [KernelCounts::default(); 3];
    for (chain, before) in chains.iter().zip(before) {
        for kernel in 0..3 {
            let (now, then) = (chain.counts[kernel], before.counts[kernel]);
            proposals[kernel].proposed += now.proposed - then.proposed;
            proposals[kernel].accepted += now.accepted - then.accepted;
            proposals[kernel].failed += now.failed - then.failed;
        }
    }
    proposals
}

impl SubjectScore {
    /// The means over one subject's chains; none where it has no chain.
    fn over(derivatives: &[(Vec<f64>, Vec<Vec<f64>>)]) -> Option<Self> {
        let share = 1.0 / derivatives.len() as f64;
        let k = derivatives.first()?.0.len();
        let mut entry = Self {
            gradient: vec![0.0; k],
            hessian: vec![vec![0.0; k]; k],
            outer: vec![vec![0.0; k]; k],
        };
        for (gradient, hessian) in derivatives {
            for a in 0..k {
                entry.gradient[a] += share * gradient[a];
                for b in 0..k {
                    entry.hessian[a][b] += share * hessian[a][b];
                    entry.outer[a][b] += share * gradient[a] * gradient[b];
                }
            }
        }
        Some(entry)
    }
}

/// What a score pass reads of the iterate's plan, once.
struct ScorePass {
    precomputed: OmegaPrecomputedDerivatives,
    /// A FREM plan's complete data hold the observed covariates too (issue #308).
    frem: Option<mantra_information::louis::FremCompleteData>,
}

impl ScorePass {
    fn new(model: &ExecutableModelPlan) -> Result<Self> {
        let precomputed = OmegaPrecomputedDerivatives::for_omega(model)?;
        let frem = mantra_information::louis::FremCompleteData::new(model, &precomputed)?;
        Ok(Self { precomputed, frem })
    }
}

/// A subject's plan at an iterate, where it has one of its own.
type BoundPlans = Vec<std::result::Result<Option<ExecutableModelPlan>, SubjectUpdateFailure>>;

impl Driver<'_> {
    /// `model` bound to every subject's covariates.
    fn bound(&self, model: &ExecutableModelPlan) -> BoundPlans {
        mantra_exec::map(Axis::Subject, &self.population.subjects, |subject| {
            mantra_engine::covariates::bind_subject_covariates(model, subject)
                .map_err(|e| failure(&subject.subject, "covariate_binding", &e))
        })
    }

    /// The complete-data gradient and Hessian of subject `i` at a chain's state.
    fn derivatives(
        &self,
        i: usize,
        plan: &ExecutableModelPlan,
        chain: &ConditionalChain,
        whitening: &PriorWhitening,
        lower: &[Vec<f64>],
        pass: &ScorePass,
    ) -> std::result::Result<(Vec<f64>, Vec<Vec<f64>>), SubjectUpdateFailure> {
        let subject = &self.population.subjects[i];
        let solver = self.policy.generic_ode_solver;
        let precomputed = &pass.precomputed;
        if let Some(frem) = &pass.frem {
            return frem
                .derivatives(
                    i,
                    plan,
                    subject,
                    &chain.z,
                    &self.centering,
                    precomputed,
                    solver,
                )
                .map_err(|e| failure(&subject.subject, "complete_data_score", &e));
        }
        let eta = chain.eta(whitening);
        subject_whitened_joint_blocks_at(plan, subject, &eta, precomputed, solver)
            .and_then(|blocks| self.centering.apply(i, lower, &blocks))
            .map_err(|e| failure(&subject.subject, "complete_data_score", &e))
    }

    /// The keys of an iteration's sweeps of chain `index`, in order.
    fn keys(&self, iteration: usize, index: usize) -> Vec<SweepKey<'static>> {
        let sweeps = self.rules.sweeps_per_iteration;
        let initial = match iteration {
            0 => self.rules.initial_sweeps,
            _ => 0,
        };
        let key = |run: &'static str, iteration: usize| SweepKey {
            seed: self.rules.seed,
            run,
            iteration,
            chain: index,
        };
        let first = (0..initial).map(|sweep| key(INITIAL_STREAM_RUN, sweep));
        let rest = (0..sweeps).map(|sweep| key(STREAM_RUN, iteration * sweeps + sweep));
        first.chain(rest).collect()
    }

    /// [`Self::sweep`] with every chain's proposals, and with `precomputed` every chain's blocks,
    /// evaluated together at the back end of the run (issue #480): the same states, counts, blocks
    /// and named failures.
    fn sweep_batched(
        &self,
        iteration: usize,
        adapt: bool,
        whitening: &PriorWhitening,
        lower: &[Vec<f64>],
        precomputed: Option<&ScorePass>,
    ) -> Result<Vec<std::result::Result<SubjectSweep, SubjectUpdateFailure>>> {
        let model = &self.model;
        let settings = self.rules.sweep(adapt);
        let solver = self.policy.generic_ode_solver;
        let subjects = &self.population.subjects;
        let bound = self.bound(model);
        let plan_of = |i: usize| match &bound[i] {
            Ok(Some(plan)) => plan,
            _ => model,
        };
        // Every chain of a subject that has a plan, as `(subject, chain)`.
        let owners: Vec<(usize, usize)> = (0..subjects.len())
            .filter(|&i| bound[i].is_ok())
            .flat_map(|i| (0..self.chains[i].len()).map(move |index| (i, index)))
            .collect();
        let mut chains: Vec<ConditionalChain> = owners
            .iter()
            .map(|&(i, index)| self.chains[i][index].clone())
            .collect();
        for sweep in 0..self.keys(iteration, 0).len() {
            let mut lanes: Vec<ChainOfSubject<'_>> = chains
                .iter_mut()
                .zip(&owners)
                .map(|(chain, &(i, index))| ChainOfSubject {
                    model: plan_of(i),
                    subject: &subjects[i],
                    whitening,
                    key: self.keys(iteration, index)[sweep],
                    chain,
                })
                .collect();
            sweep_together(&mut lanes, &settings, solver)?;
        }
        let mut scored = None;
        if let Some(precomputed) = precomputed {
            let plans: Vec<_> = (0..subjects.len())
                .map(|i| (plan_of(i), &subjects[i]))
                .collect();
            let items: Vec<usize> = owners.iter().map(|(i, _)| *i).collect();
            let order = OdeBatchOrder::joint(model);
            let work = |item: usize| {
                let (i, chain) = (items[item], &chains[item]);
                self.derivatives(i, plan_of(i), chain, whitening, lower, precomputed)
            };
            let axis = Axis::Point;
            let found =
                ode_batch::batched_passes_beside_terms(axis, &solver, order, &plans, &items, work)?;
            scored = Some(found.into_iter());
        }
        let mut chains = chains.into_iter();
        Ok(bound
            .iter()
            .zip(&self.chains)
            .map(|(bound, before)| {
                if let Err(failure) = bound {
                    return Err(failure.clone());
                }
                let chains: Vec<_> = chains.by_ref().take(before.len()).collect();
                let score = match &mut scored {
                    Some(scored) => {
                        // Every one is taken, so that the next subject's are next.
                        let own: Vec<_> = scored.by_ref().take(before.len()).collect();
                        let own: std::result::Result<Vec<_>, _> = own.into_iter().collect();
                        SubjectScore::over(&own?)
                    }
                    None => None,
                };
                Ok(SubjectSweep {
                    proposals: proposals_since(&chains, before),
                    chains,
                    score,
                })
            })
            .collect())
    }

    /// Every subject's chains at `candidate`: moved by `shift` and re-expressed in its factor, the
    /// individual parameters where they were.
    fn moved<'s>(
        &self,
        candidate: &ExecutableModelPlan,
        sweeps: &[SubjectSweep],
        shift: &(dyn Fn(usize, usize) -> &'s [f64] + Sync),
        (old, new): (&PriorWhitening, &PriorWhitening),
    ) -> Result<Vec<std::result::Result<Vec<ConditionalChain>, SubjectUpdateFailure>>> {
        let solver = self.policy.generic_ode_solver;
        let subjects = &self.population.subjects;
        let bound = self.bound(candidate);
        let plan_of = |i: usize| match &bound[i] {
            Ok(Some(plan)) => plan,
            _ => candidate,
        };
        let rebased = |i: usize, at: usize, chain: &ConditionalChain| -> Result<ConditionalChain> {
            let mut chain = chain.clone();
            for (z, d) in chain.z.iter_mut().zip(shift(i, at)) {
                *z -= d;
            }
            chain.rebase(old, new)?;
            Ok(chain)
        };
        let named = |i: usize, e: &MantraError| failure(&subjects[i].subject, "chain_state", e);
        let indices: Vec<usize> = (0..subjects.len()).collect();
        if !ode_batch::is_installed() {
            return Ok(mantra_exec::map(Axis::Subject, &indices, |&i| {
                if let Err(failure) = &bound[i] {
                    return Err(failure.clone());
                }
                let moved = sweeps[i].chains.iter().enumerate().map(|(at, chain)| {
                    let mut chain = rebased(i, at, chain)?;
                    chain.refresh(plan_of(i), &subjects[i], new, solver)?;
                    Ok(chain)
                });
                moved.collect::<Result<_>>().map_err(|e| named(i, &e))
            }));
        }
        let mut all: Vec<(usize, Result<ConditionalChain>)> = Vec::new();
        for &i in indices.iter().filter(|&&i| bound[i].is_ok()) {
            let chains = sweeps[i].chains.iter().enumerate();
            all.extend(chains.map(|(at, chain)| (i, rebased(i, at, chain))));
        }
        let mut lanes: Vec<ChainOfSubject<'_>> = all
            .iter_mut()
            .filter_map(|(i, chain)| {
                Some(ChainOfSubject {
                    model: plan_of(*i),
                    subject: &subjects[*i],
                    whitening: new,
                    key: self.keys(1, 0)[0],
                    chain: chain.as_mut().ok()?,
                })
            })
            .collect();
        let mut refreshed = refresh_together(&mut lanes, solver)?.into_iter();
        let mut all = all.into_iter().map(|(_, chain)| {
            let chain = chain?;
            let outcome = refreshed.next().expect("one outcome a rebased chain");
            outcome.map(|()| chain)
        });
        Ok(indices
            .iter()
            .map(|&i| {
                if let Err(failure) = &bound[i] {
                    return Err(failure.clone());
                }
                let own: Vec<_> = all.by_ref().take(sweeps[i].chains.len()).collect();
                let own: Result<Vec<_>> = own.into_iter().collect();
                own.map_err(|e| named(i, &e))
            })
            .collect())
    }

    /// Every subject's chains swept `sweeps_per_iteration` times at the current model (the first
    /// iteration's after `initial_sweeps` more, on streams of their own), in
    /// parallel over subjects; with `score`, the complete-data blocks at each chain's state.
    /// A subject whose blocks cannot be evaluated is a named failure.
    fn sweep(
        &self,
        iteration: usize,
        adapt: bool,
        score: bool,
    ) -> Result<Vec<std::result::Result<SubjectSweep, SubjectUpdateFailure>>> {
        let model = &self.model;
        let whitening = subject_whitening(model)?;
        let lower = model.omega_lower()?.to_vec();
        let settings = self.rules.sweep(adapt);
        let solver = self.policy.generic_ode_solver;
        let precomputed = if score {
            Some(ScorePass::new(model)?)
        } else {
            None
        };
        if ode_batch::is_installed() {
            return self.sweep_batched(iteration, adapt, &whitening, &lower, precomputed.as_ref());
        }
        let indices: Vec<usize> = (0..self.population.subjects.len()).collect();
        Ok(mantra_exec::map(Axis::Subject, &indices, |&i| {
            let subject = &self.population.subjects[i];
            let bound = mantra_engine::covariates::bind_subject_covariates(model, subject)
                .map_err(|e| failure(&subject.subject, "covariate_binding", &e))?;
            let plan = bound.as_ref().unwrap_or(model);
            let mut chains = self.chains[i].clone();
            for (index, chain) in chains.iter_mut().enumerate() {
                for key in self.keys(iteration, index) {
                    chain.sweep(plan, subject, &whitening, key, &settings, solver);
                }
            }
            let proposals = proposals_since(&chains, &self.chains[i]);
            let score = match &precomputed {
                Some(precomputed) => {
                    let of_chains = chains.iter().map(|chain| {
                        self.derivatives(i, plan, chain, &whitening, &lower, precomputed)
                    });
                    SubjectScore::over(&of_chains.collect::<std::result::Result<Vec<_>, _>>()?)
                }
                None => None,
            };
            Ok(SubjectSweep {
                chains,
                proposals,
                score,
            })
        }))
    }

    /// Blends an iteration's subject scores into the running averages with step `gamma`.
    fn blend_score(&mut self, scores: &[&SubjectScore], gamma: f64) {
        let order = self.policy.execution.reduction();
        let k = scores.first().map_or(0, |s| s.gradient.len());
        let mut hessian = Accumulator::matrix(order, k, k);
        let mut outer = Accumulator::matrix(order, k, k);
        for score in scores {
            hessian.add(&score.hessian);
            outer.add(&score.outer);
        }
        let (hessian, outer) = (hessian.finish(), outer.finish());
        match &mut self.score {
            Some(average) if gamma < 1.0 => {
                let blend = |old: &mut f64, new: f64| *old = (1.0 - gamma) * *old + gamma * new;
                for (subject, score) in average.subject.iter_mut().zip(scores) {
                    for a in 0..k {
                        blend(&mut subject[a], score.gradient[a]);
                    }
                }
                for a in 0..k {
                    for b in 0..k {
                        blend(&mut average.hessian[a][b], hessian[a][b]);
                        blend(&mut average.outer[a][b], outer[a][b]);
                    }
                }
            }
            _ => {
                self.score = Some(ScoreAverage {
                    subject: scores.iter().map(|s| s.gradient.clone()).collect(),
                    hessian,
                    outer,
                });
            }
        }
    }

    /// One iteration from the current model. `Some(stop)` ends the stage at the current model.
    #[allow(clippy::too_many_lines)]
    fn iterate(&mut self, iteration: usize) -> Result<Option<SaemStop>> {
        let burn_in = iteration < self.rules.burn_in_iterations;
        let gamma = if burn_in {
            1.0
        } else {
            mantra_types::math::powf(
                (iteration - self.rules.burn_in_iterations + 1) as f64,
                -self.rules.step_exponent,
            )
        };
        let adapting = iteration < self.rules.adaptation_iterations;
        let model = self.model.clone();
        let lower = model.omega_lower()?.to_vec();
        let order = self.policy.execution.reduction();
        let mut record = SaemIteration {
            iteration,
            phase: if burn_in {
                SaemPhase::BurnIn
            } else {
                SaemPhase::Accumulation
            },
            step_size: gamma,
            adapting,
            coordinates: read_coordinates(&model)?.to_theta_order_vec(),
            proposals: [KernelCounts::default(); 3],
            failed_subjects: Vec::new(),
            population_moves: Vec::new(),
            retained_iterations: 0,
            dropped_weight: 0.0,
            surrogate_before: None,
            surrogate_after: None,
            surrogate_iterations: 0,
            surrogate_stop: None,
            annealed_variances: None,
            chart_change: None,
            accepted: false,
            refusal: None,
        };

        // The E-step: the chains' states after this iteration's sweeps.
        let score_pass = !burn_in
            && self.rules.stationarity_test
            && self.prior.is_none()
            && model.population_mixture.is_none()
            && !has_ordinal_covariates(&model);
        let swept = self.sweep(iteration, adapting, score_pass)?;
        let mut sweeps = Vec::with_capacity(swept.len());
        for outcome in swept {
            match outcome {
                Ok(sweep) => sweeps.push(sweep),
                Err(failure) => record.failed_subjects.push(failure),
            }
        }
        if !record.failed_subjects.is_empty() {
            record.refusal = Some(format!(
                "{} of {} subjects have no chain states at this iterate",
                record.failed_subjects.len(),
                self.population.subjects.len()
            ));
            self.trace.push(record);
            return Ok(Some(SaemStop::FailedSubjectUpdate));
        }
        for sweep in &sweeps {
            for kernel in 0..3 {
                record.proposals[kernel].add(&sweep.proposals[kernel]);
            }
        }
        let share = 1.0 / self.rules.chains as f64;
        let states: Vec<Vec<Vec<f64>>> = sweeps
            .iter()
            .map(|sweep| {
                sweep
                    .chains
                    .iter()
                    .map(|chain| latent(&lower, &chain.z))
                    .collect()
            })
            .collect();
        let of_class = self.class_probabilities(&model, &sweeps, &states)?;
        // Each chain state is a point, or under a mixture a point of every class it may be of.
        let mut sets = Vec::with_capacity(sweeps.len());
        let mut classes_of_points = Vec::with_capacity(sweeps.len());
        for (i, sweep) in sweeps.iter().enumerate() {
            let mut points = Vec::new();
            let mut of_points = Vec::new();
            for (at, chain) in sweep.chains.iter().enumerate() {
                let of_state = of_class.get(i).map_or(&[][..], |chains| &chains[at]);
                for (class, probability) in state_points(of_state) {
                    points.push(LatentPoint {
                        z: chain.z.clone(),
                        weight: share * probability,
                        covariance: None,
                    });
                    of_points.push(class);
                }
            }
            sets.push(SubjectLatentSet::Points {
                subject: self.population.subjects[i].subject.clone(),
                points,
            });
            classes_of_points.push(of_points);
        }

        // The stochastic-approximation step on the statistics the closed form reads.
        let fresh = crate::expectation_maximization::frem::statistics(
            &model,
            self.population,
            &sets,
            classes::point_classes(&model, &classes_of_points).as_ref(),
            &lower,
            order,
        )?;
        let statistics = match self.statistics.take() {
            Some(mut running) if gamma < 1.0 => {
                running.blend(&fresh, gamma)?;
                running
            }
            _ => fresh,
        };
        let annealing = self
            .rules
            .annealing
            .filter(|annealing| iteration < annealing.iterations);
        let mut closed =
            match crate::expectation_maximization::m_step::closed_form_m_step_with_prior(
                &model,
                &statistics,
                &self.design,
                order,
                self.prior.as_ref(),
                annealing.map(|a| a.factor),
            ) {
                Ok(closed) => closed,
                Err(error) => {
                    record.refusal = Some(crate::result::rejection_detail(&error));
                    self.statistics = Some(statistics);
                    self.trace.push(record);
                    return Ok(Some(SaemStop::MStepFailed));
                }
            };
        record.population_moves = closed.moves.clone();
        // Where the records read Omega the surrogate moves it, and its variances are raised after.
        if let (Some(annealing), None) = (&annealing, &closed.omega_moments) {
            record.annealed_variances = Some(super::annealing::raise_variances(
                annealing,
                &model,
                &lower,
                &closed.unmoved,
                &mut closed.free_factor,
            ));
        }

        // The same step on the surrogate: every retained iteration's weight shrinks by
        // `1 - gamma`, this iteration's states enter with `gamma`, and an iteration past the cap
        // is dropped with its weight reported and the rest renormalized.
        let mut retained: Vec<Retained> = Vec::new();
        for kept in &self.retained {
            if (1.0 - gamma) * kept.weight > 0.0 {
                retained.push(Retained {
                    weight: (1.0 - gamma) * kept.weight,
                    eta: kept.eta.clone(),
                    predictions: kept.predictions.clone(),
                    classes: kept.classes.clone(),
                    class_shift: kept.class_shift.clone(),
                });
            }
        }
        let mut class_probabilities = self.class_probabilities.clone();
        if model.population_mixture.is_some() {
            let subjects: Vec<Vec<f64>> = of_class
                .iter()
                .map(|chains| classes::mean_probabilities(chains, order))
                .collect();
            let fresh = classes::mean_probabilities(&subjects, order);
            class_probabilities = Some(match class_probabilities {
                Some(running) if gamma < 1.0 => running
                    .iter()
                    .zip(&fresh)
                    .map(|(old, new)| (1.0 - gamma) * old + gamma * new)
                    .collect(),
                _ => fresh,
            });
        }
        retained.push(Retained {
            weight: gamma,
            predictions: self.predictions(&model, &closed, &states)?,
            eta: states,
            class_shift: of_class
                .iter()
                .map(|_| vec![vec![0.0; lower.len()]; closed.classes])
                .collect(),
            classes: of_class.clone(),
        });
        while retained.len() > self.rules.retained_iterations {
            record.dropped_weight += retained.remove(0).weight;
        }
        let total: f64 = retained.iter().map(|kept| kept.weight).sum();
        for kept in &mut retained {
            kept.weight /= total;
        }
        // Every retained state moves with the closed form's means, so that each individual
        // parameter stays where its chain found it: under a mixture, in each class by its own.
        let latent_shift: Vec<Vec<f64>> = closed.shift.iter().map(|d| latent(&lower, d)).collect();
        for kept in &mut retained {
            if kept.class_shift.is_empty() {
                for (subject, shift) in kept.eta.iter_mut().zip(&latent_shift) {
                    for eta in subject {
                        for (value, d) in eta.iter_mut().zip(shift) {
                            *value -= d;
                        }
                    }
                }
            }
            for (total, shift) in kept.class_shift.iter_mut().flatten().zip(&latent_shift) {
                for (value, d) in total.iter_mut().zip(shift) {
                    *value += d;
                }
            }
        }
        record.retained_iterations = retained.len();
        let points: Vec<Vec<SurrogatePoint>> = (0..self.population.subjects.len())
            .map(|i| {
                retained
                    .iter()
                    .flat_map(|kept| {
                        let states = kept.eta[i].iter().zip(&kept.predictions[i]);
                        states
                            .enumerate()
                            .flat_map(move |(at, (eta, predictions))| {
                                let of_state = kept.classes.get(i).map_or(&[][..], |c| &c[at]);
                                state_points(of_state).into_iter().map(move |(class, p)| {
                                    let mut eta = eta.clone();
                                    if let Some(class) = class {
                                        for (value, d) in
                                            eta.iter_mut().zip(&kept.class_shift[i][class])
                                        {
                                            *value -= d;
                                        }
                                    }
                                    SurrogatePoint {
                                        eta,
                                        weight: kept.weight * share * p,
                                        covariance: None,
                                        class,
                                        predictions: predictions.clone(),
                                    }
                                })
                            })
                    })
                    .collect()
            })
            .collect();

        let refused = |record: &mut SaemIteration, detail: String| {
            record.refusal = Some(detail);
        };
        if let Err(error) = crate::expectation_maximization::frem::move_thresholds(
            &mut closed,
            self.population,
            || points.clone(),
            order,
            self.rules.conditional_maximization_steps,
            self.config.gradient_tolerance,
        ) {
            refused(&mut record, crate::result::rejection_detail(&error));
            self.statistics = Some(statistics);
            self.trace.push(record);
            return Ok(Some(SaemStop::MStepFailed));
        }
        let maximized = match surrogate::conditional_maximization(
            closed.base.clone(),
            self.population,
            self.policy,
            points,
            &closed.values,
            closed.omega_moments.as_ref(),
            self.prior.as_ref(),
            self.rules.conditional_maximization_steps,
            self.config.gradient_tolerance,
        )? {
            Ok(found) => {
                self.surrogate_evaluations += found.evaluations;
                record.surrogate_before = found.before;
                record.surrogate_after = found.after;
                record.surrogate_iterations = found.iterations;
                record.surrogate_stop = found.stop;
                found.plan
            }
            Err(detail) => {
                refused(&mut record, detail);
                self.statistics = Some(statistics);
                self.trace.push(record);
                return Ok(Some(SaemStop::MStepFailed));
            }
        };
        let maximized = match (&annealing, &closed.omega_moments) {
            (Some(annealing), Some(_)) => {
                let mut factor = maximized.free_omega_lower()?.to_vec();
                let floor = &mut factor;
                record.annealed_variances = Some(super::annealing::raise_variances(
                    annealing,
                    &model,
                    &lower,
                    &[],
                    floor,
                ));
                maximized.with_free_omega_factor(&factor)?
            }
            _ => maximized,
        };
        let candidate = match closed.with_covariance(&maximized).and_then(|candidate| {
            classes::with_weights(
                candidate,
                class_probabilities.as_deref().unwrap_or(&[]),
                self.population.subjects.len(),
                self.prior.as_ref(),
            )
        }) {
            Ok(candidate) => candidate,
            Err(error) => {
                refused(&mut record, crate::result::rejection_detail(&error));
                self.statistics = Some(statistics);
                self.trace.push(record);
                return Ok(Some(SaemStop::MStepFailed));
            }
        };
        if let Some(detail) = crate::chart::covariance_pivot_refusal(&candidate, self.floor)? {
            refused(&mut record, detail);
            self.statistics = Some(statistics);
            self.trace.push(record);
            return Ok(Some(SaemStop::CovariancePivotFloor));
        }

        // The chains at the candidate: the same individual parameters, in its factor's basis.
        let old = PriorWhitening::single(lower.clone())?;
        let new = subject_whitening(&candidate)?;
        // A chain's state is of no one class: it keeps the individual parameters of its most
        // probable one. Where a chain starts its next sweep is no draw, so nothing is lost.
        let shift = |i: usize, at: usize| {
            let class = of_class.get(i).map(|chains| most_probable(&chains[at]));
            closed.shift_of(i, class)
        };
        let moved = self.moved(&candidate, &sweeps, &shift, (&old, &new))?;
        let mut chains = Vec::with_capacity(moved.len());
        for outcome in moved {
            match outcome {
                Ok(subject) => chains.push(subject),
                Err(failure) => record.failed_subjects.push(failure),
            }
        }
        if !record.failed_subjects.is_empty() {
            refused(
                &mut record,
                format!(
                    "{} of {} subjects' chain states have no density at the M-step's candidate",
                    chains.len().abs_diff(self.population.subjects.len()),
                    self.population.subjects.len()
                ),
            );
            self.statistics = Some(statistics);
            self.trace.push(record);
            return Ok(Some(SaemStop::FailedSubjectUpdate));
        }

        // Adopt the iterate.
        if score_pass {
            let scores: Vec<&SubjectScore> = sweeps
                .iter()
                .map(|sweep| {
                    sweep
                        .score
                        .as_ref()
                        .expect("a score pass scored every subject")
                })
                .collect();
            self.blend_score(&scores, gamma);
        }
        for kernel in 0..3 {
            self.proposals[kernel].add(&record.proposals[kernel]);
        }
        record.chart_change = Some(crate::chart::chart_change(&model, &candidate)?);
        record.accepted = true;
        let mut statistics = statistics.shifted(&closed.shift, order)?;
        if let Some(frem) = &closed.frem {
            frem.rescale(&model, &mut statistics);
        }
        self.statistics = Some(statistics);
        self.class_probabilities = class_probabilities;
        self.retained = retained;
        self.chains = chains;
        self.model = candidate;
        self.trace.push(record);
        Ok(None)
    }

    /// Each class's posterior probability given a subject's data and each of `states`, the latent
    /// vectors of `sweeps`' chains, per subject and chain, under `model`; zero for a cell the
    /// subject's observed categories exclude, and empty without a mixture.
    fn class_probabilities(
        &self,
        model: &ExecutableModelPlan,
        sweeps: &[SubjectSweep],
        states: &[Vec<Vec<f64>>],
    ) -> Result<Vec<Vec<Vec<f64>>>> {
        let Some(mixture) = &model.population_mixture else {
            return Ok(Vec::new());
        };
        let solver = self.policy.generic_ode_solver;
        let indices: Vec<usize> = (0..states.len()).collect();
        mantra_exec::try_map(Axis::Subject, &indices, |&i| {
            let subject = &self.population.subjects[i];
            let bound = mantra_engine::covariates::bind_subject_covariates(model, subject)?;
            let plans = class_plans(bound.as_ref().unwrap_or(model), subject)?;
            states[i]
                .iter()
                .zip(&sweeps[i].chains)
                .map(|(eta, chain)| {
                    let terms = class_log_terms(&plans, subject, &chain.z, eta, solver)?;
                    let total = math::log_sum_exp(&terms);
                    let mut of_class = vec![0.0; mixture.classes.len()];
                    for (plan, term) in plans.iter().zip(&terms) {
                        of_class[plan.class] = math::exp(term - total);
                    }
                    Ok(of_class)
                })
                .collect()
        })
    }

    /// Every record's prediction at `states`, per subject and chain, where the surrogate has
    /// residual parameters alone to move after `closed`; none elsewhere,
    /// and none at a state whose pass fails, which the surrogate's own pass names.
    #[allow(clippy::type_complexity)]
    fn predictions(
        &self,
        model: &ExecutableModelPlan,
        closed: &ClosedFormUpdate,
        states: &[Vec<Vec<f64>>],
    ) -> Result<Vec<Vec<Option<Arc<[f64]>>>>> {
        let coordinates = surrogate::coordinates_after(model, &closed.values);
        if model.population_mixture.is_some()
            || closed.omega_moments.is_some()
            || !surrogate::moves_residuals_alone(&coordinates)
        {
            return Ok(states.iter().map(|s| vec![None; s.len()]).collect());
        }
        let solver = self.policy.generic_ode_solver;
        let indices: Vec<usize> = (0..states.len()).collect();
        mantra_exec::try_map(Axis::Subject, &indices, |&i| {
            let subject = &self.population.subjects[i];
            let bound = mantra_engine::covariates::bind_subject_covariates(model, subject)?;
            let plan = bound.as_ref().unwrap_or(model);
            Ok(states[i]
                .iter()
                .map(|eta| {
                    ResidualTerm::predictions_at(plan, subject, eta, solver)
                        .ok()
                        .map(Arc::from)
                })
                .collect())
        })
    }

    fn stationarity(&self) -> Result<Option<SaemStationarity>> {
        if !self.rules.stationarity_test {
            return Ok(None);
        }
        let parameters = theta_parameter_names(&self.model);
        let tolerance = self.rules.stationarity_tolerance;
        let undecided = |why: &str| SaemStationarity {
            parameters: parameters.clone(),
            score: Vec::new(),
            information_positive_definite: false,
            newton_decrement: None,
            tolerance,
            passed: false,
            undecided: Some(why.into()),
        };
        if self.prior.is_some() {
            return Ok(Some(undecided(
                "the stage maximized a posterior under a population prior; the test is defined \
                 for the likelihood's score alone",
            )));
        }
        if self.model.population_mixture.is_some() {
            return Ok(Some(undecided(
                "a mixture's score is over the subject's class as well as its effects, and the \
                 test's complete data are the effects alone",
            )));
        }
        if has_ordinal_covariates(&self.model) {
            return Ok(Some(undecided(
                "an ordinal covariate's interval is no Gaussian term of the effects, and the \
                 test's score is derived for those alone",
            )));
        }
        let Some(average) = &self.score else {
            return Ok(Some(undecided(
                "no averaging iteration completed, so no score was averaged",
            )));
        };
        let order = self.policy.execution.reduction();
        let k = average.hessian.len();
        let mut score = Accumulator::vector(order, k);
        let mut centre = Accumulator::matrix(order, k, k);
        for subject in &average.subject {
            score.add(subject);
            let term: Vec<Vec<f64>> = (0..k)
                .map(|a| (0..k).map(|b| subject[a] * subject[b]).collect())
                .collect();
            centre.add(&term);
        }
        let (score, centre) = (score.finish(), centre.finish());
        let mut information = vec![vec![0.0; k]; k];
        for a in 0..k {
            for b in 0..k {
                information[a][b] = average.hessian[a][b] - average.outer[a][b] + centre[a][b];
            }
        }
        for a in 0..k {
            for b in 0..a {
                let mean = 0.5 * (information[a][b] + information[b][a]);
                information[a][b] = mean;
                information[b][a] = mean;
            }
        }
        let decrement = match mantra_model::cholesky(&information) {
            Ok(factor) => {
                let step = mantra_engine::solve_cholesky(&factor, &score)?;
                Some(0.5 * score.iter().zip(&step).map(|(g, s)| g * s).sum::<f64>())
            }
            Err(_) => None,
        };
        Ok(Some(SaemStationarity {
            parameters,
            score,
            information_positive_definite: decrement.is_some(),
            newton_decrement: decrement,
            tolerance,
            passed: decrement.is_some_and(|d| d <= tolerance),
            undecided: decrement.is_none().then(|| {
                "the averaged information has no Cholesky factor, so the score has no scale to be \
                 read in"
                    .into()
            }),
        }))
    }
}

/// What the stage reports of its last iterate.
struct Close {
    model: ExecutableModelPlan,
    evaluator: String,
    objective: Option<f64>,
    finite_accepted_point: bool,
    failures: Vec<SubjectUpdateFailure>,
    boundary_diagnostics: Vec<String>,
    conditional_hessian_audit: Option<crate::ConditionalHessianAudit>,
    block_evaluations: Option<crate::BlockEvaluationReport>,
    latent_seed: Option<crate::iterative_two_stage::IterativeTwoStageLatentSeed>,
    population_prior: Option<Box<crate::population_prior::PopulationPriorRecord>>,
    objective_decomposition: Option<Box<crate::objective_trace::FitObjectiveDecomposition>>,
    evaluations: usize,
}

/// The final likelihood evaluation: the declared evaluator at the last iterate.
fn close_with_evaluation(
    mut run: FitRunContext<'_>,
    driver: &Driver<'_>,
    mut blocks: BlockEvaluations,
) -> Result<Close> {
    let mut evaluations = 1;
    if driver.trace.iter().any(|iteration| iteration.accepted) {
        evaluations += 1;
        let trial = run.try_plan(driver.model.clone(), None)?;
        run.adopt(trial);
        run.decompositions.label_last(driver.trace.len());
        blocks.record(of_population_evaluation(&run.evaluation));
    }
    let model = run.model.clone();
    let evaluation = run.evaluation.clone();
    let mut failures = Vec::new();
    let mut seed_subjects = Vec::new();
    let modes = classes::whitened_modes(&evaluation, driver.population);
    for (subject, mode) in driver.population.subjects.iter().zip(modes) {
        match mode {
            Some(z) => seed_subjects.push((subject.subject.clone(), z)),
            None => failures.push(
                match evaluation
                    .failures
                    .iter()
                    .find(|f| f.subject == subject.subject)
                {
                    Some(failure) => SubjectUpdateFailure {
                        subject: subject.subject.clone(),
                        stage: format!("{:?}", failure.stage).to_lowercase(),
                        message: failure.message.clone(),
                    },
                    None => SubjectUpdateFailure {
                        subject: subject.subject.clone(),
                        stage: "conditional_mode".into(),
                        message: "the evaluation kept no whitened mode".into(),
                    },
                },
            ),
        }
    }
    let objective = run.objective;
    let finite_accepted_point = objective.is_finite() && failures.is_empty();
    let (population_prior, objective_decomposition) = run.expectation_maximization_close()?;
    let mut boundary_diagnostics = vec![format!(
        "the SAEM reference stage applied no stationarity test to {}: its value here is one \
         evaluation at the stage's last iterate, and the stage's own test reads a stochastic \
         estimate of the marginal score",
        evaluation.objective_name
    )];
    let conditional_hessian_audit = crate::conditional_hessian_audit::attach(
        crate::conditional_hessian_audit::audit_blocks(
            &mantra_engine::prior_whitened_curvature::single_level_block_curvatures(
                &model,
                driver.population,
                driver.policy,
                &evaluation,
            ),
            &crate::conditional_hessian_audit::AuditContext::single_level(
                &model,
                driver.policy,
                driver.config.marginal_approximation,
                &evaluation.objective_name,
                evaluation.failures.len(),
            ),
            driver.config.conditional_hessian_flag_below()?,
        ),
        &mut boundary_diagnostics,
    );
    let block_evaluations = crate::block_evaluations::report(
        &blocks,
        crate::conditional_hessian_audit::BlockKind::Subject,
        driver.population.subjects.len(),
        &of_population_evaluation(&evaluation),
        &mut boundary_diagnostics,
    );
    let latent_seed =
        // A mixture has one mode per class, and a seed holds one per subject.
        (finite_accepted_point && model.population_mixture.is_none()).then(|| crate::iterative_two_stage::IterativeTwoStageLatentSeed {
            effects: model.eta_ids.iter().map(|id| id.0.clone()).collect(),
            covariance_factor: model
                .omega_lower()
                .map(<[Vec<f64>]>::to_vec)
                .unwrap_or_default(),
            subjects: seed_subjects,
        });
    Ok(Close {
        model,
        evaluator: evaluation.objective_name.clone(),
        objective: Some(objective),
        finite_accepted_point,
        failures,
        boundary_diagnostics,
        conditional_hessian_audit,
        block_evaluations,
        latent_seed,
        population_prior,
        objective_decomposition,
        evaluations,
    })
}

/// Runs the SAEM reference stage from `initial` (see the module doc). `config` must declare the
/// `StochasticApproximationEm` objective; the schedule is `config.saem`'s. A plan or population
/// the shared M-step is not derived for is refused by name.
pub fn fit_saem(
    initial: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &FitConfig,
) -> Result<SaemFitResult> {
    crate::population_prior::require_read_by(config, ENTRY_POINT)?;
    crate::model_events_support::check_model_events_fit_on(
        OptimizerKind::Saem,
        initial,
        config,
        ENTRY_POINT,
    )?;
    let bound = crate::dispatch::bind_for_fit(initial, population)?;
    // Issue #494: a plan with effects held at zero runs without them.
    if let Some(held) = HeldAtZero::of_stage(&bound, config, WHAT)? {
        return held.saem(fit_saem(held.plan(), population, policy, &held.config)?);
    }
    // Issue #308: a plan with occasion effects runs in its single-level form.
    if let Some(form) = OccasionReplicas::of(&bound, population, policy, WHAT)? {
        let threads = policy.num_threads;
        let mut result =
            mantra_engine::prepared::region(&form.population.subjects, threads, || {
                fit_in_region(Some(&bound), &form.plan, &form.population, policy, config)
            })??;
        result.model = form.restored(&result.model)?;
        result.single_level_form = Some(form.note());
        return Ok(result);
    }
    mantra_engine::prepared::region(&population.subjects, policy.num_threads, || {
        fit_in_region(None, initial, population, policy, config)
    })?
}

#[allow(clippy::too_many_lines)]
fn fit_in_region(
    named: Option<&ExecutableModelPlan>,
    initial: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &FitConfig,
) -> Result<SaemFitResult> {
    crate::first_order::validate_population_objective(OptimizerKind::Saem, config)?;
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
    let rules = config.saem.clone().unwrap_or_default();
    rules.validate()?;
    if rules.annealing.is_some() && !initial.omega_held_cells.is_empty() {
        return Err(MantraError::Unsupported(format!(
            "{WHAT}: annealing scales the variances beside a held covariance cell, which would \
             move the cell"
        )));
    }
    if ode_batch::is_installed() && initial.population_mixture.is_some() {
        return Err(MantraError::Unsupported(format!(
            "{WHAT}: a population mixture has a plan for each class, and a device batch holds \
             one plan; run it on the CPU"
        )));
    }
    if ode_batch::is_installed() {
        // The sweeps' values and the M-step's second-order passes, refused before any work.
        let solver = &policy.generic_ode_solver;
        ode_batch::check_terms(initial, solver)?;
        ode_batch::check_passes_beside_terms(initial, solver, OdeBatchOrder::joint(initial))?;
    }
    let floor = config.covariance_pivot_floor()?;
    // The evaluations at the start and at the final iterate name every failed subject rather
    // than failing as a whole.
    let mut stage_policy = policy.clone();
    stage_policy.capture_subject_failures = true;
    stage_policy.retry_captured_subjects = true;
    let design = MuDesign::of_plan(
        initial,
        population
            .subjects
            .iter()
            .map(mantra_engine::covariates::resolve_subject_covariates)
            .collect(),
    )?;
    let mut blocks = BlockEvaluations::default();
    let run = if rules.marginal_evaluation {
        let run = FitRunContext::start_of(
            named.unwrap_or(initial),
            initial,
            population,
            &stage_policy,
            config,
        )?;
        blocks.record(of_population_evaluation(&run.evaluation));
        Some(run)
    } else {
        None
    };
    let prior = match &run {
        Some(run) => run.prior.as_ref().map(|prior| prior.bound.clone()),
        None => crate::population_prior::bound_for(
            config,
            named.unwrap_or(initial),
            &crate::geometric_uncertainty::layout_of(named.unwrap_or(initial))?,
            crate::population_prior::VectorOrder::Chart,
        )?,
    };
    crate::expectation_maximization::frem::refuse_unsupported_prior(
        initial,
        prior.as_ref(),
        "the SAEM reference stage (issue #54)",
    )?;

    // Every chain starts at its subject's conditional mode at the start, or at the prior mean
    // where there is none: the start's evaluation has none for the subject, or was not made.
    let whitening = subject_whitening(initial)?;
    let q = whitening.dimension();
    let solver = stage_policy.generic_ode_solver;
    let indices: Vec<usize> = (0..population.subjects.len()).collect();
    let started = mantra_exec::map(Axis::Subject, &indices, |&i| {
        let subject = &population.subjects[i];
        let mode = run
            .as_ref()
            .and_then(|run| {
                run.evaluation
                    .subjects
                    .iter()
                    .find(|s| s.subject == subject.subject)
            })
            .and_then(classes::whitened_mode)
            .unwrap_or_else(|| vec![0.0; q]);
        let bound = mantra_engine::covariates::bind_subject_covariates(initial, subject)
            .map_err(|e| failure(&subject.subject, "covariate_binding", &e))?;
        let plan = bound.as_ref().unwrap_or(initial);
        (0..rules.chains)
            .map(|_| ConditionalChain::start(plan, subject, &whitening, mode.clone(), solver))
            .collect::<Result<Vec<_>>>()
            .map_err(|e| failure(&subject.subject, "chain_start", &e))
    });
    let mut chains = Vec::with_capacity(started.len());
    let mut start_failures = Vec::new();
    for outcome in started {
        match outcome {
            Ok(subject) => chains.push(subject),
            Err(failure) => start_failures.push(failure),
        }
    }
    let centering = crate::expectation_maximization::latent_centering(initial, &design)?;
    let mut driver = Driver {
        population,
        centering,
        policy: &stage_policy,
        config,
        rules: rules.clone(),
        floor,
        design,
        prior,
        model: initial.clone(),
        chains,
        statistics: None,
        class_probabilities: None,
        retained: Vec::new(),
        score: None,
        trace: Vec::new(),
        proposals: [KernelCounts::default(); 3],
        surrogate_evaluations: 0,
    };
    let mut stop = None;
    let started = start_failures.is_empty();
    if !started {
        driver.trace.push(SaemIteration {
            iteration: 0,
            phase: if rules.burn_in_iterations > 0 {
                SaemPhase::BurnIn
            } else {
                SaemPhase::Accumulation
            },
            step_size: 1.0,
            adapting: rules.adaptation_iterations > 0,
            coordinates: read_coordinates(initial)?.to_theta_order_vec(),
            proposals: [KernelCounts::default(); 3],
            refusal: Some(format!(
                "{} of {} subjects' chains could not be started",
                start_failures.len(),
                population.subjects.len()
            )),
            failed_subjects: start_failures,
            population_moves: Vec::new(),
            retained_iterations: 0,
            dropped_weight: 0.0,
            surrogate_before: None,
            surrogate_after: None,
            surrogate_iterations: 0,
            surrogate_stop: None,
            annealed_variances: None,
            chart_change: None,
            accepted: false,
        });
        stop = Some(SaemStop::FailedSubjectUpdate);
    }
    if stop.is_none() {
        let done = crate::run_context::stage_iterations(rules.iterations());
        for iteration in 0..rules.iterations() {
            crate::run_context::attempt_started();
            if let Some(found) = driver.iterate(iteration)? {
                stop = Some(found);
                break;
            }
            done.tick();
        }
    }
    let stationarity = match stop {
        None => driver.stationarity()?,
        Some(_) => None,
    };
    let stop = stop.unwrap_or(if stationarity.as_ref().is_some_and(|test| test.passed) {
        SaemStop::Stationary
    } else {
        SaemStop::ScheduleComplete
    });

    let population_prior_alone = match (&run, &driver.prior) {
        (None, Some(prior)) => Some(Box::new(
            prior.record_alone(&read_coordinates(&driver.model)?.to_vec())?,
        )),
        _ => None,
    };
    let close = match run {
        Some(run) => close_with_evaluation(run, &driver, blocks)?,
        None => Close {
            model: driver.model.clone(),
            evaluator: "none".into(),
            objective: None,
            // The last iterate is one every chain was re-evaluated at.
            finite_accepted_point: started,
            failures: Vec::new(),
            boundary_diagnostics: vec![
                "the SAEM reference stage was asked for no marginal evaluation \
                 (`marginal_evaluation: false`): it reports no objective, and its last iterate \
                 has no conditional-Hessian audit; an `importance-sampling` stage scores it"
                    .into(),
            ],
            conditional_hessian_audit: None,
            block_evaluations: None,
            latent_seed: None,
            population_prior: None,
            objective_decomposition: None,
            evaluations: 0,
        },
    };
    let mut scales: Vec<f64> = driver
        .chains
        .iter()
        .flatten()
        .map(|chain| chain.walk_scale)
        .collect();
    scales.sort_by(f64::total_cmp);
    let random_walk_scale = if scales.is_empty() {
        [0.0; 3]
    } else {
        [
            scales[0],
            scales[scales.len() / 2],
            scales[scales.len() - 1],
        ]
    };
    let failed_proposals = population
        .subjects
        .iter()
        .zip(&driver.chains)
        .filter_map(|(subject, chains)| {
            chains
                .iter()
                .find_map(|chain| chain.first_failure.clone())
                .map(|message| (subject.subject.clone(), message))
        })
        .collect();
    let model = close.model;
    Ok(SaemFitResult {
        single_level_form: None,
        held_zero_form: None,
        objective_decomposition: close.objective_decomposition,
        objective_name: SAEM_OBJECTIVE.into(),
        evaluator: close.evaluator,
        surrogate: CONDITIONAL_GAUSSIAN_MOMENT_SURROGATE.into(),
        optimizer: OptimizerKind::Saem.name().into(),
        metric: "none: stochastic-approximation averages of the chains' moments, a moment update \
                 of Omega, a GLS of the mu-referenced population parameters, and the surrogate's \
                 exact Hessian in its trust region"
            .into(),
        rules,
        model: model.model.clone(),
        objective: close.objective,
        converged: stop.converged(),
        stop,
        finite_accepted_point: close.finite_accepted_point,
        total_subjects: population.subjects.len(),
        failures: close.failures,
        parameters: theta_parameter_names(&model),
        iterations: driver.trace,
        chains: SaemChainSummary {
            chains_per_subject: driver.rules.chains,
            proposals: driver.proposals,
            random_walk_scale,
            failed_proposals,
        },
        stationarity,
        mu_reference: model.mu_reference.clone(),
        regressed_coefficients: driver
            .design
            .regressed
            .iter()
            .map(|c| c.0.clone())
            .collect(),
        unregressed_coefficients: driver
            .design
            .not_regressed
            .iter()
            .map(|(c, why)| (c.0.clone(), why.clone()))
            .collect(),
        conditional_hessian_audit: close.conditional_hessian_audit,
        block_evaluations: close.block_evaluations,
        boundary_diagnostics: close.boundary_diagnostics,
        laplace_evaluations: close.evaluations,
        surrogate_evaluations: driver.surrogate_evaluations,
        latent_seed: close.latent_seed,
        held: model.held_parameter_request(),
        execution: (!policy.execution.is_default()).then(|| policy.execution.provenance()),
        population_prior: close.population_prior,
        population_prior_alone,
    })
}

/// Whether `model` has an ordinal FREM covariate.
fn has_ordinal_covariates(model: &ExecutableModelPlan) -> bool {
    let block = model.frem();
    block.is_some_and(|block| (0..block.dimension()).any(|k| block.is_ordinal(k)))
}
