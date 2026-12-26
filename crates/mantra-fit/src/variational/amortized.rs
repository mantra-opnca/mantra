//! The amortized schedule (issue #55): one encoder gives every subject's posterior from its
//! records, and its weights descend the bound together with the shared parameters.
//!
//! The bound is [`super::objective`]'s, subject by subject: the encoder only replaces each
//! subject's free posterior parameters by a function of its records. The gradient over a
//! posterior's parameters is pulled back through the encoder, so the shared parameters' gradient,
//! the divergence and the draws are the ones every other schedule uses.

use super::encoder::{AmortizedEncoder, EncoderInput};
use super::fit::{norm, plus, with_prior, Adam, FAILED_ADAM_STEPS, FRESH_DRAW_SETS};
use super::objective::{BoundValue, SubjectTerm, VariationalObjective};
use super::posterior_search::search;
use super::result::{AmortizationGap, VariationalIteration, VariationalStop};
use super::{Amortization, DrawRule, VariationalPolicy};
use crate::expectation_maximization::SubjectUpdateFailure;
use crate::population_prior::BoundPopulationPrior;
use mantra_engine::KeyedRng;
use mantra_exec::Axis;
use mantra_model::ExecutableModelPlan;
use mantra_types::{math, MantraError, Result};

/// The run id of the subjects each step reads.
const BATCH_RUN: &str = "variational/batch/v1";

/// The fewest draws the amortization gap is measured on, in antithetic pairs matched to the
/// identity's second moment.
const GAP_DRAWS: usize = 32;

/// Where a training ended.
pub(super) struct Trained {
    pub coordinates: Vec<f64>,
    pub plan: ExecutableModelPlan,
    pub posteriors: Vec<Vec<f64>>,
    /// Over every subject, on a set of the run's own draws.
    pub value: BoundValue,
    pub encoder: AmortizedEncoder,
    pub gap: Option<AmortizationGap>,
    pub trace: Vec<VariationalIteration>,
    pub stop: VariationalStop,
    pub subject_evaluations: usize,
    pub failed_draw_sets: usize,
}

struct Trainer<'a, 'b> {
    objective: &'b mut VariationalObjective<'a>,
    prior: Option<&'b BoundPopulationPrior>,
    rules: &'b VariationalPolicy,
    request: &'b Amortization,
    plan_at: &'b dyn Fn(&[f64]) -> Result<ExecutableModelPlan>,
    inputs: Vec<EncoderInput>,
    /// How many of the population coordinates, the first ones, are fixed effects; the residual
    /// parameters and Omega follow.
    fixed: usize,
    subject_evaluations: usize,
}

/// The bound over a batch, scaled to the population, and its gradient over the weights.
struct Evaluated {
    value: BoundValue,
    by_weights: Vec<f64>,
}

impl Trainer<'_, '_> {
    /// The subjects step `iteration` reads, in population order: each epoch is a new keyed
    /// permutation cut into batches, its last one short where the sizes do not divide.
    fn batch(&self, iteration: usize) -> Vec<usize> {
        let n = self.objective.population.subjects.len();
        let size = self.request.batch_subjects.unwrap_or(n).min(n);
        let per_epoch = n.div_ceil(size);
        let mut rng = KeyedRng::new(
            self.rules.seed,
            Some(BATCH_RUN),
            iteration / per_epoch,
            "",
            "batch",
        );
        let mut keys: Vec<(f64, usize)> = (0..n).map(|i| (rng.sample_uniform(), i)).collect();
        keys.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        let from = (iteration % per_epoch) * size;
        let mut batch: Vec<usize> = keys[from..(from + size).min(n)]
            .iter()
            .map(|(_, i)| *i)
            .collect();
        batch.sort_unstable();
        batch
    }

    /// The batch's terms at a device, where one is installed for the run: the encoder is read
    /// first, and its own sweep then takes the terms from here.
    fn terms_together(
        &self,
        plan: &ExecutableModelPlan,
        encoder: Option<&AmortizedEncoder>,
        batch: &[usize],
    ) -> Result<Option<Vec<SubjectTerm>>> {
        if !mantra_engine::ode_batch::is_installed() {
            return Ok(None);
        }
        let inputs = &self.inputs;
        let posteriors = encoder.map(|encoder| {
            mantra_exec::map(Axis::Subject, batch, |&i| encoder.posterior(&inputs[i]))
        });
        let asked: Vec<_> = batch
            .iter()
            .enumerate()
            .map(|(place, &i)| (i, posteriors.as_ref().map(|p| p[place].as_slice())))
            .collect();
        self.objective.terms_together(plan, &asked)
    }

    /// The bound estimated from `batch` at `coordinates`, with both gradients. Without an encoder
    /// it is the observation term at the prior mean, the pretraining's objective.
    fn evaluate(
        &mut self,
        coordinates: &[f64],
        encoder: Option<&AmortizedEncoder>,
        batch: &[usize],
    ) -> Result<Evaluated> {
        self.subject_evaluations += batch.len();
        let plan = (self.plan_at)(coordinates)?;
        let objective = &*self.objective;
        let point = objective.point(&plan)?;
        let inputs = &self.inputs;
        let together = self.terms_together(&plan, encoder, batch)?;
        let places: Vec<usize> = (0..batch.len()).collect();
        let found: Vec<(SubjectTerm, Vec<f64>)> =
            mantra_exec::try_map(Axis::Subject, &places, |&place| {
                let i = batch[place];
                let at = point.subject(&objective.population.subjects[i])?;
                let term = |p: Option<&[f64]>| match (&together, p) {
                    (Some(terms), _) => Ok(terms[place].clone()),
                    (None, Some(p)) => objective.subject_term(&at, i, p),
                    (None, None) => objective.typical_term(&at, i),
                };
                match encoder {
                    Some(encoder) => encoder.with_gradient(&inputs[i], |p| {
                        let term = term(Some(p))?;
                        let by_posterior = term.posterior_gradient.clone();
                        Ok((term, by_posterior))
                    }),
                    None => Ok((term(None)?, Vec::new())),
                }
            })?;
        let order = objective.policy.execution.reduction();
        let mut sum =
            mantra_exec::reduce::Accumulator::vector(order, encoder.map_or(0, |e| e.weights.len()));
        let mut terms = Vec::with_capacity(found.len());
        for (term, by_weights) in found {
            sum.add_slice(&by_weights);
            terms.push(term);
        }
        let share = objective.population.subjects.len() as f64 / batch.len() as f64;
        let mut value = objective.total(terms);
        value.observation *= share;
        value.divergence *= share;
        value
            .population_gradient
            .iter_mut()
            .for_each(|g| *g *= share);
        let mut by_weights = sum.finish();
        by_weights.iter_mut().for_each(|g| *g *= share);
        let mut value = with_prior(value, self.prior, coordinates)?;
        if encoder.is_none() {
            // Only the fixed effects move: a residual scale fitted at the prior mean would take
            // the random effects' variance.
            value.population_gradient[self.fixed..].fill(0.0);
        }
        Ok(Evaluated { value, by_weights })
    }

    /// Every subject's typical predictions and scaled records under `encoder`.
    fn read_inputs(&mut self, encoder: &AmortizedEncoder) -> Result<()> {
        let plan = (self.plan_at)(&encoder.reference_coordinates)?;
        let solver = self.objective.policy.generic_ode_solver;
        self.inputs = mantra_exec::try_map(
            Axis::Subject,
            &self.objective.population.subjects,
            |subject| encoder.input(&plan, subject, solver),
        )?;
        Ok(())
    }

    /// `steps` Adam steps. A step that lands where a draw cannot be evaluated is halved and tried
    /// again, on new draws where they are fresh; the trace counts each.
    fn descend(
        &mut self,
        coordinates: &mut Vec<f64>,
        mut encoder: Option<&mut AmortizedEncoder>,
        steps: usize,
        trace: &mut Vec<VariationalIteration>,
    ) -> Result<VariationalStop> {
        let pretraining = encoder.is_none();
        let fresh = !pretraining && self.rules.draw_rule == DrawRule::Fresh;
        let mut own = Adam::new(encoder.as_ref().map_or(0, |e| e.weights.len()));
        let mut shared = Adam::new(coordinates.len());
        let rate = |settings: &super::AdamSettings, iteration: usize| {
            let share = iteration as f64 / (steps.max(2) - 1) as f64;
            settings.learning_rate
                * math::exp(share * math::ln(settings.final_learning_rate / settings.learning_rate))
        };
        // The last accepted point and the step taken from it.
        let mut from: Option<[Vec<f64>; 4]> = None;
        // The pretraining and the encoder's steps are each a count of their own.
        let done = crate::run_context::stage_iterations(steps);
        for iteration in 0..=steps {
            let before = self.subject_evaluations;
            let batch = self.batch(iteration);
            let mut failed_trials = 0;
            let found = loop {
                if fresh {
                    self.objective.draw_noise(iteration, failed_trials)?;
                }
                match self.evaluate(coordinates, encoder.as_deref(), &batch) {
                    Ok(found) => break Some(found),
                    Err(error) => {
                        failed_trials += 1;
                        let Some([x, dx, w, dw]) = &from else {
                            // Nothing to step back to: only other draws can help.
                            if fresh && failed_trials < FRESH_DRAW_SETS {
                                continue;
                            }
                            return Err(error);
                        };
                        let size = 0.5_f64.powi(failed_trials as i32);
                        *coordinates = plus(x, dx, size);
                        if let Some(encoder) = encoder.as_deref_mut() {
                            encoder.weights = plus(w, dw, size);
                        }
                        if failed_trials >= FAILED_ADAM_STEPS {
                            // The last point that was evaluated.
                            coordinates.clone_from(x);
                            if let Some(encoder) = encoder.as_deref_mut() {
                                encoder.weights.clone_from(w);
                            }
                            break None;
                        }
                    }
                }
            };
            let Some(found) = found else {
                return Ok(VariationalStop::FailedEvaluation);
            };
            trace.push(VariationalIteration {
                iteration,
                observation: found.value.observation,
                divergence: found.value.divergence,
                population_prior: self.prior.map(|_| found.value.population_prior),
                population_gradient_norm: norm(&found.value.population_gradient),
                posterior_gradient_norm: norm(&found.by_weights),
                subject_evaluations: self.subject_evaluations - before,
                failed_trials,
                failed_draw_sets: 0,
                on_next_draws: false,
                pretraining,
            });
            if iteration == steps {
                break;
            }
            crate::run_context::attempt_started();
            let mut by_shared = found.value.population_gradient;
            if !pretraining && iteration < self.request.warmup_iterations {
                by_shared[self.fixed..].fill(0.0);
            }
            let step = shared.step(&by_shared, rate(&self.rules.adam, iteration));
            let moved = plus(coordinates, &step, 1.0);
            let x = std::mem::replace(coordinates, moved);
            let (mut w, mut dw) = (Vec::new(), Vec::new());
            if let Some(encoder) = encoder.as_deref_mut() {
                dw = own.step(&found.by_weights, rate(&self.request.adam, iteration));
                let moved = plus(&encoder.weights, &dw, 1.0);
                w = std::mem::replace(&mut encoder.weights, moved);
            }
            from = Some([x, step, w, dw]);
            done.tick();
        }
        Ok(VariationalStop::Budget)
    }
}

/// Trains the encoder and the shared parameters from `coordinates`; with a declared start and no
/// iterations, reads the subjects' posteriors from it and moves nothing.
#[allow(clippy::too_many_arguments)]
pub(super) fn train(
    objective: &mut VariationalObjective<'_>,
    prior: Option<&BoundPopulationPrior>,
    rules: &VariationalPolicy,
    request: &Amortization,
    plan_at: &dyn Fn(&[f64]) -> Result<ExecutableModelPlan>,
    mut coordinates: Vec<f64>,
) -> Result<Trained> {
    let mut trainer = Trainer {
        fixed: plan_at(&coordinates)?.fixed_parameter_ids.len(),
        objective,
        prior,
        rules,
        request,
        plan_at,
        inputs: Vec::new(),
        subject_evaluations: 0,
    };
    let mut trace = Vec::new();
    let mut stop = VariationalStop::Budget;
    if request.pretraining_iterations > 0 {
        stop = trainer.descend(
            &mut coordinates,
            None,
            request.pretraining_iterations,
            &mut trace,
        )?;
    }
    let reference = plan_at(&coordinates)?;
    let mut encoder = match &request.start {
        Some(start) => {
            start.check(
                request,
                rules.family,
                trainer.objective.k,
                reference.endpoints.len(),
                coordinates.len(),
            )?;
            start.clone()
        }
        None => AmortizedEncoder::new(
            request,
            rules.family,
            trainer.objective.k,
            rules.seed,
            &reference,
            coordinates.clone(),
            &trainer.objective.population.subjects,
            trainer.objective.policy.generic_ode_solver,
        )?,
    };
    trainer.read_inputs(&encoder)?;
    if rules.iterations > 0 && stop == VariationalStop::Budget {
        stop = trainer.descend(
            &mut coordinates,
            Some(&mut encoder),
            rules.iterations,
            &mut trace,
        )?;
    }
    let posteriors: Vec<Vec<f64>> =
        mantra_exec::map(Axis::Subject, &trainer.inputs, |i| encoder.posterior(i));
    let plan = plan_at(&coordinates)?;
    let mut subject_evaluations = trainer.subject_evaluations;
    let mut failed_draw_sets = 0;
    let value = loop {
        subject_evaluations += posteriors.len();
        match trainer.objective.evaluate(&plan, &posteriors) {
            Ok(value) => break with_prior(value, prior, &coordinates)?,
            Err(MantraError::Numerical(_))
                if rules.draw_rule == DrawRule::Fresh && failed_draw_sets + 1 < FRESH_DRAW_SETS =>
            {
                failed_draw_sets += 1;
                // Past every attempt a step may have made.
                trainer
                    .objective
                    .draw_noise(rules.iterations, FAILED_ADAM_STEPS + failed_draw_sets)?;
            }
            Err(error) => return Err(error),
        }
    };
    let gap = if request.gap_steps == 0 {
        None
    } else {
        // On a matched set of its own: a posterior searched on a step's few draws fits their noise.
        let own = &*trainer.objective;
        let draws = GAP_DRAWS.max(2 * own.family.noise(own.k));
        let objective = &VariationalObjective::new(
            own.population,
            own.policy,
            own.family,
            own.route,
            own.k,
            rules.seed,
            draws,
            true,
        )?;
        let found = objective.each_subject(&plan, |i, at| {
            Ok(objective
                .subject_term(at, i, &posteriors[i])
                .and_then(|start| {
                    let searched = search(
                        objective,
                        at,
                        i,
                        &posteriors[i],
                        rules.posterior_optimizer,
                        request.gap_steps,
                        rules.posterior_tolerance,
                    )?;
                    Ok((start.value() - searched.term.value(), searched.evaluations))
                }))
        })?;
        let mut gap = AmortizationGap {
            steps: request.gap_steps,
            total: 0.0,
            subjects: Vec::with_capacity(found.len()),
            failures: Vec::new(),
        };
        let subjects = objective.population.subjects.iter();
        for (subject, searched) in subjects.zip(found) {
            match searched {
                Ok((own, evaluations)) => {
                    subject_evaluations += 1 + evaluations;
                    gap.total += own;
                    gap.subjects.push((subject.subject.clone(), own));
                }
                Err(error) => gap.failures.push(SubjectUpdateFailure {
                    subject: subject.subject.clone(),
                    stage: "amortization_gap".into(),
                    message: error.to_string(),
                }),
            }
        }
        Some(gap)
    };
    Ok(Trained {
        coordinates,
        plan,
        posteriors,
        value,
        encoder,
        gap,
        trace,
        stop,
        subject_evaluations,
        failed_draw_sets,
    })
}
