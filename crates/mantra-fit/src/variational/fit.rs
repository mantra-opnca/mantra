//! The variational stage's loop (issue #55): the declared schedule over the shared parameters'
//! chart coordinates and every subject's posterior parameters, each step decided on the bound at
//! the iteration's draws.

use super::basis::{mapped, LatentBasis};
use super::objective::{BoundValue, VariationalObjective};
use super::posterior_search::{
    remember, search, slack, squared_norm, ARMIJO, HISTORY, MAXIMUM_NATURAL_STEP,
};
use super::result::{
    SubjectPosterior, VariationalFitResult, VariationalIteration, VariationalStop,
};
use super::{
    AmortizationGap, AmortizedEncoder, DrawRule, JointOptimizer, PopulationOptimizer,
    PosteriorFamily, PosteriorStart, StepCheck, VariationalPolicy, VariationalSchedule,
};
use crate::bfgs::QuasiNewton;
use crate::expectation_maximization::occasion_replicas::OccasionReplicas;
use crate::expectation_maximization::{
    closed_form_m_step, LatentPoint, MuDesign, SubjectLatentSet, SubjectUpdateFailure,
    SufficientStatistics,
};
use crate::geometric_uncertainty::{apply_coordinates_of, coordinate_labels_of, coordinates_of};
use crate::held_zero_form::HeldAtZero;
use crate::population_prior::{BoundPopulationPrior, VectorOrder};
use crate::{FitConfig, OptimizerKind};
use mantra_data::SegmentedPopulation;
use mantra_engine::conditional_sampler::subject_whitening;
use mantra_information::subject_gradient::SubjectGradientRoute;
use mantra_information::MovingBasis;
use mantra_model::{ExecutableModelPlan, RuntimePolicy};
use mantra_types::{math, MantraError, OdeGradientRealization, Result};

const ENTRY_POINT: &str = "fit_variational";
const WHAT: &str = "the variational stage (issue #55)";
/// Consecutive Adam steps that may land on a point no draw can be evaluated at, the rate halved
/// after each, before the run stops.
pub(super) const FAILED_ADAM_STEPS: usize = 12;
/// Sets of fresh draws tried at one accepted point before a fit stops on `failed_evaluation`.
pub(super) const FRESH_DRAW_SETS: usize = 10;

pub(super) use crate::adam::Adam;

pub(super) fn norm(v: &[f64]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

pub(super) fn plus(x: &[f64], step: &[f64], size: f64) -> Vec<f64> {
    x.iter().zip(step).map(|(x, d)| x + size * d).collect()
}

fn minus(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(a, b)| a - b).collect()
}

/// The shared parameters, their plan, every posterior and the bound there.
#[derive(Clone)]
struct Point {
    coordinates: Vec<f64>,
    plan: ExecutableModelPlan,
    posteriors: Vec<Vec<f64>>,
    value: BoundValue,
}

/// `value`, a population prior's term at `coordinates` added once.
pub(super) fn with_prior(
    mut value: BoundValue,
    prior: Option<&BoundPopulationPrior>,
    coordinates: &[f64],
) -> Result<BoundValue> {
    if let Some(prior) = prior {
        value.population_prior = prior.value(coordinates)?;
        prior.add_gradient(coordinates, &mut value.population_gradient)?;
    }
    Ok(value)
}

/// `base` at `coordinates`, or why the point is refused.
fn plan_at(
    base: &ExecutableModelPlan,
    coordinates: &[f64],
    floor: f64,
) -> Result<ExecutableModelPlan> {
    let plan = apply_coordinates_of(base, coordinates)?;
    match crate::chart::covariance_pivot_refusal(&plan, floor)? {
        Some(refusal) => Err(MantraError::Numerical(refusal)),
        None => Ok(plan),
    }
}

struct Driver<'a> {
    objective: VariationalObjective<'a>,
    prior: Option<BoundPopulationPrior>,
    rules: &'a VariationalPolicy,
    /// The bound plan every coordinate vector is applied to.
    base: ExecutableModelPlan,
    floor: f64,
    design: MuDesign,
    point: Point,
    subject_evaluations: usize,
    failed_trials: usize,
    failed_draw_sets: usize,
    /// The iteration and the attempt of the draws in force.
    draws: (usize, usize),
    /// Every set of the iteration's draws failed at the point.
    no_draws_left: bool,
    /// Under [`StepCheck::NextDraws`], the parameters and the step the next iteration's draws check.
    pending: Option<(Vec<f64>, Vec<f64>)>,
}

/// The joint quasi-Newton state's units: one for a shared parameter, and each posterior's own at
/// the point the run started from ([`PosteriorFamily::units`]).
struct Units {
    shared: usize,
    posteriors: Vec<(Vec<Vec<f64>>, Vec<f64>)>,
}

impl Units {
    fn at(family: PosteriorFamily, k: usize, point: &Point) -> Result<Self> {
        Ok(Self {
            shared: point.coordinates.len(),
            posteriors: point
                .posteriors
                .iter()
                .map(|p| family.units(k, p))
                .collect::<Result<_>>()?,
        })
    }

    /// `v` with each posterior's block mapped by `mean` (the factor and the mean's entries) and
    /// its other numbers scaled.
    fn map(&self, v: &[f64], mean: impl Fn(&[Vec<f64>], &[f64], usize) -> f64) -> Vec<f64> {
        let mut out = v[..self.shared].to_vec();
        let mut at = self.shared;
        for (factor, scales) in &self.posteriors {
            let k = factor.len();
            let block = &v[at..at + k + scales.len()];
            out.extend((0..k).map(|i| mean(factor, block, i)));
            out.extend(block[k..].iter().zip(scales).map(|(v, s)| v * s));
            at += block.len();
        }
        out
    }

    fn gradient(&self, g: &[f64]) -> Vec<f64> {
        self.map(g, |factor, block, j| {
            (j..factor.len()).map(|i| factor[i][j] * block[i]).sum()
        })
    }

    fn step(&self, d: &[f64]) -> Vec<f64> {
        self.map(d, |factor, block, i| {
            (0..=i).map(|j| factor[i][j] * block[j]).sum()
        })
    }
}

/// Where a run ended, before its closing estimate.
struct Finished<'a> {
    objective: VariationalObjective<'a>,
    prior: Option<BoundPopulationPrior>,
    point: Point,
    trace: Vec<VariationalIteration>,
    stop: VariationalStop,
    subject_evaluations: usize,
    failed_draw_sets: usize,
    prior_started_subjects: Vec<SubjectUpdateFailure>,
    encoder: Option<AmortizedEncoder>,
    gap: Option<AmortizationGap>,
    /// The finding of a run declared to go on with fewer subjects than Omega has coordinates
    /// (issue #502).
    few_subjects: Option<String>,
}

/// What one iteration did.
enum Moved {
    Yes,
    /// Every trial could be evaluated and none lowered the bound.
    NoDecrease,
    Failed,
}

impl Driver<'_> {
    fn subjects(&self) -> usize {
        self.objective.population.subjects.len()
    }

    /// The plan at `coordinates`, or why the point is refused.
    fn plan_at(&self, coordinates: &[f64]) -> Result<ExecutableModelPlan> {
        plan_at(&self.base, coordinates, self.floor)
    }

    fn evaluate(&mut self, coordinates: Vec<f64>, posteriors: Vec<Vec<f64>>) -> Result<Point> {
        self.subject_evaluations += self.subjects();
        let plan = self.plan_at(&coordinates)?;
        let value = with_prior(
            self.objective.evaluate(&plan, &posteriors)?,
            self.prior.as_ref(),
            &coordinates,
        )?;
        Ok(Point {
            coordinates,
            plan,
            posteriors,
            value,
        })
    }

    /// Every posterior searched from `start` at `plan`, in parallel, and the bound there.
    fn refresh(
        &mut self,
        coordinates: Vec<f64>,
        plan: ExecutableModelPlan,
        start: &[Vec<f64>],
        steps: usize,
    ) -> Result<Point> {
        let rules = self.rules;
        let objective = &self.objective;
        let found = objective.each_subject(&plan, |i, at| {
            search(
                objective,
                at,
                i,
                &start[i],
                rules.posterior_optimizer,
                steps,
                rules.posterior_tolerance,
            )
        })?;
        let mut posteriors = Vec::with_capacity(found.len());
        let mut terms = Vec::with_capacity(found.len());
        for subject in found {
            self.subject_evaluations += subject.evaluations;
            self.failed_trials += subject.failed_trials;
            posteriors.push(subject.parameters);
            terms.push(subject.term);
        }
        let value = with_prior(
            self.objective.total(terms),
            self.prior.as_ref(),
            &coordinates,
        )?;
        Ok(Point {
            coordinates,
            plan,
            posteriors,
            value,
        })
    }

    /// The posteriors' gradient norm at the point.
    fn posterior_norm(&self) -> f64 {
        let (family, k) = (self.objective.family, self.objective.k);
        self.point
            .value
            .subjects
            .iter()
            .zip(&self.point.posteriors)
            .map(|(term, p)| squared_norm(family, k, p, &term.posterior_gradient))
            .sum::<f64>()
            .sqrt()
    }

    /// Backtracks along `trial(size)` from size one until the bound falls by the
    /// sufficient-decrease rule, and adopts that point.
    fn line_search(
        &mut self,
        slope: f64,
        mut trial: impl FnMut(&mut Self, f64) -> Result<Point>,
    ) -> Moved {
        let value = self.point.value.value();
        let mut size = 1.0;
        let mut evaluated = false;
        for _ in 0..30 {
            match trial(self, size) {
                Ok(point) => {
                    evaluated = true;
                    let decrease = value - point.value.value();
                    if decrease >= -ARMIJO * size * slope - slack(value) {
                        self.point = point;
                        return Moved::Yes;
                    }
                }
                Err(_) => self.failed_trials += 1,
            }
            size *= 0.5;
        }
        if evaluated {
            Moved::NoDecrease
        } else {
            Moved::Failed
        }
    }

    /// The shared and variational parameters as one vector.
    fn joint_vector(point: &Point) -> (Vec<f64>, Vec<f64>) {
        let mut x = point.coordinates.clone();
        let mut g = point.value.population_gradient.clone();
        for (p, term) in point.posteriors.iter().zip(&point.value.subjects) {
            x.extend_from_slice(p);
            g.extend_from_slice(&term.posterior_gradient);
        }
        (x, g)
    }

    fn split(&self, x: &[f64]) -> (Vec<f64>, Vec<Vec<f64>>) {
        let shared = self.point.coordinates.len();
        let width = self.objective.family.parameters(self.objective.k);
        (
            x[..shared].to_vec(),
            x[shared..].chunks(width).map(<[f64]>::to_vec).collect(),
        )
    }

    /// One L-BFGS step of every parameter. Its state is kept in `units`, a fixed linear chart of
    /// each posterior's block: it changes the path, never the objective or its minimum.
    fn joint_lbfgs(&mut self, memory: &mut QuasiNewton, units: &Units) -> Moved {
        let (x, g) = Self::joint_vector(&self.point);
        let scaled = units.gradient(&g);
        let (step, slope) = memory.direction(&scaled);
        let direction = units.step(&step);
        let mut taken = 0.0;
        let moved = self.line_search(slope, |driver, size| {
            taken = size;
            let (coordinates, posteriors) = driver.split(&plus(&x, &direction, size));
            driver.evaluate(coordinates, posteriors)
        });
        if matches!(moved, Moved::Yes) {
            let (_, g_new) = Self::joint_vector(&self.point);
            remember(
                memory,
                step.iter().map(|d| taken * d).collect(),
                minus(&units.gradient(&g_new), &scaled),
            );
        }
        moved
    }

    /// One L-BFGS step of the shared parameters, `trial` giving the point at new coordinates.
    fn shared_lbfgs(
        &mut self,
        memory: &mut QuasiNewton,
        trial: impl Fn(&mut Self, Vec<f64>) -> Result<Point>,
    ) -> Moved {
        let x = self.point.coordinates.clone();
        let g = self.point.value.population_gradient.clone();
        let (direction, slope) = memory.direction(&g);
        let moved = self.line_search(slope, |driver, size| {
            trial(driver, plus(&x, &direction, size))
        });
        if matches!(moved, Moved::Yes) {
            remember(
                memory,
                minus(&self.point.coordinates, &x),
                minus(&self.point.value.population_gradient, &g),
            );
        }
        moved
    }

    /// Adopts the point a step without a decrease test leads to, the step halved while it cannot
    /// be evaluated.
    fn stochastic_step(&mut self, trial: impl Fn(&mut Self, f64) -> Result<Point>) -> Moved {
        let mut size = 1.0;
        for _ in 0..FAILED_ADAM_STEPS {
            match trial(self, size) {
                Ok(point) => {
                    self.point = point;
                    return Moved::Yes;
                }
                Err(_) => self.failed_trials += 1,
            }
            size *= 0.5;
        }
        Moved::Failed
    }

    /// The accepted point under iteration `iteration`'s draws, from its set `first` on. A set with a
    /// draw that cannot be evaluated has no gradient to step on: it is counted and replaced whole,
    /// never averaged without the draw. False where no set is left.
    fn redraw(&mut self, iteration: usize, first: usize) -> Result<bool> {
        for attempt in first..FRESH_DRAW_SETS {
            self.draw(iteration, attempt)?;
            let (coordinates, posteriors) = (
                self.point.coordinates.clone(),
                self.point.posteriors.clone(),
            );
            match self.evaluate(coordinates, posteriors) {
                Ok(point) => {
                    self.point = point;
                    return Ok(true);
                }
                Err(_) => self.failed_draw_sets += 1,
            }
        }
        Ok(false)
    }

    fn draw(&mut self, iteration: usize, attempt: usize) -> Result<()> {
        self.draws = (iteration, attempt);
        self.objective.draw_noise(iteration, attempt)
    }

    /// Adopts the point `x` moved by `step` leads to, the step halved while it cannot be evaluated.
    fn adam_step(&mut self, x: &[f64], step: &[f64]) -> Moved {
        self.stochastic_step(|driver, size| {
            let (coordinates, posteriors) = driver.split(&plus(x, step, size));
            driver.evaluate(coordinates, posteriors)
        })
    }

    /// Takes the pending step by one evaluation at its end on iteration `iteration`'s draws. Where
    /// that fails the step goes the way of [`StepCheck::SameDraws`], one iteration later: checked,
    /// and halved from the last good point, on the draws it was taken from.
    fn settle(&mut self, iteration: usize) -> Result<Moved> {
        let Some((x, step)) = self.pending.take() else {
            return Ok(Moved::Yes);
        };
        let taken_on = self.draws;
        self.draw(iteration, 0)?;
        let (coordinates, posteriors) = self.split(&plus(&x, &step, 1.0));
        if let Ok(point) = self.evaluate(coordinates, posteriors) {
            self.point = point;
            return Ok(Moved::Yes);
        }
        self.draw(taken_on.0, taken_on.1)?;
        let failed = self.failed_trials;
        if matches!(self.adam_step(&x, &step), Moved::Failed) {
            return Ok(Moved::Failed);
        }
        // The whole step was good, so what failed above was the new draws' first set.
        let whole = usize::from(self.failed_trials == failed);
        self.failed_draw_sets += whole;
        self.no_draws_left = !self.redraw(iteration, whole)?;
        Ok(Moved::Yes)
    }

    /// The shared M-step's exact conditional optimum of Omega and the mu-referenced parameters
    /// at the posteriors, which move with it so that every individual parameter's law stays what
    /// it was. It is taken only where it lowers the bound.
    fn closed_form(&mut self) -> Result<Moved> {
        let (family, k) = (self.objective.family, self.objective.k);
        let plan = self.point.plan.clone();
        // The shared M-step reads whitened vectors of the plan's factor.
        let basis = LatentBasis::of(&plan)?;
        let whitened: Vec<(Vec<f64>, Vec<Vec<f64>>)> = self
            .point
            .posteriors
            .iter()
            .map(|p| basis.whitened_of_moving(&p[..k], &family.covariance(k, p)))
            .collect();
        let factor = plan.omega_lower()?;
        let sets: Vec<SubjectLatentSet> = self
            .objective
            .population
            .subjects
            .iter()
            .zip(&whitened)
            .map(|(subject, (z, covariance))| SubjectLatentSet::Points {
                subject: subject.subject.clone(),
                points: vec![LatentPoint {
                    z: z.clone(),
                    weight: 1.0,
                    covariance: Some(covariance.clone()),
                }],
            })
            .collect();
        let order = self.objective.policy.execution.reduction();
        let update = SufficientStatistics::accumulate(&sets, factor, order)
            .and_then(|statistics| closed_form_m_step(&plan, &statistics, &self.design, order))?;
        let moved = update.plan;
        let whitening = subject_whitening(&moved)?;
        let moved_basis = LatentBasis::of(&moved)?;
        // `z_new = M (z - shift)` with `M = L_new^-1 L_old`, one row per random effect; a posterior
        // has more coordinates than that where a covariance is shared.
        let effects = factor.len();
        let mut map = vec![vec![0.0; effects]; effects];
        for j in 0..effects {
            let column: Vec<f64> = factor.iter().map(|row| row[j]).collect();
            for (i, value) in whitening.coordinates(&column)?.into_iter().enumerate() {
                map[i][j] = value;
            }
        }
        let posteriors = whitened
            .iter()
            .zip(&update.shift)
            .map(|((z, covariance), shift)| {
                let kept: Vec<f64> = z.iter().zip(shift).map(|(z, d)| z - d).collect();
                let (mean, covariance) = mapped(&map, &kept, covariance);
                let (mean, covariance) = moved_basis.moving_of_whitened(&mean, &covariance);
                family.from_gaussian(&mean, &covariance)
            })
            .collect::<Result<Vec<_>>>()?;
        let coordinates = coordinates_of(&moved)?;
        let before = self.point.value.value();
        match self.evaluate(coordinates, posteriors) {
            Ok(point) if point.value.value() <= before + slack(before) => {
                self.point = point;
                Ok(Moved::Yes)
            }
            Ok(_) => Ok(Moved::NoDecrease),
            Err(_) => {
                self.failed_trials += 1;
                Ok(Moved::Failed)
            }
        }
    }

    /// The rate of iteration `iteration`, geometric between the declared ends.
    fn rate(&self, iteration: usize) -> f64 {
        let adam = &self.rules.adam;
        let share = iteration as f64 / (self.rules.iterations.max(2) - 1) as f64;
        adam.learning_rate
            * math::exp(share * math::ln(adam.final_learning_rate / adam.learning_rate))
    }
}

/// The optimizer states a run keeps between iterations.
struct Memory {
    shared: QuasiNewton,
    joint: QuasiNewton,
    adam_shared: Adam,
    adam_joint: Adam,
    units: Units,
}

fn iterate(driver: &mut Driver<'_>, memory: &mut Memory, iteration: usize) -> Result<Moved> {
    let rate = driver.rate(iteration);
    if driver.no_draws_left {
        return Ok(Moved::Failed);
    }
    let settled = driver.rules.step_check == StepCheck::NextDraws;
    if driver.rules.draw_rule == DrawRule::Fresh
        && iteration > 0
        && !settled
        && !driver.redraw(iteration, 0)?
    {
        return Ok(Moved::Failed);
    }
    Ok(match driver.rules.schedule {
        VariationalSchedule::Joint { optimizer } => match optimizer {
            JointOptimizer::Lbfgs => driver.joint_lbfgs(&mut memory.joint, &memory.units),
            JointOptimizer::Adam => {
                let (x, g) = Driver::joint_vector(&driver.point);
                let step = memory.adam_joint.step(&g, rate);
                if settled {
                    driver.pending = Some((x, step));
                    return Ok(Moved::Yes);
                }
                driver.adam_step(&x, &step)
            }
            JointOptimizer::NaturalGradientAdam => {
                let (family, k) = (driver.objective.family, driver.objective.k);
                let step = memory
                    .adam_shared
                    .step(&driver.point.value.population_gradient, rate);
                // Half the natural step at first, decaying with Adam's rate: a full one fits the
                // iteration's own draws, whose second moment is noise.
                let own = 0.5 * rate / driver.rules.adam.learning_rate;
                let start = driver.point.clone();
                let directions: Vec<(Vec<f64>, f64)> = start
                    .posteriors
                    .iter()
                    .zip(&start.value.subjects)
                    .map(|(p, term)| {
                        let (direction, square) =
                            family.natural_direction(k, p, &term.posterior_gradient);
                        (
                            direction,
                            own * (MAXIMUM_NATURAL_STEP / square.sqrt()).min(1.0),
                        )
                    })
                    .collect();
                driver.stochastic_step(|driver, size| {
                    let posteriors = start
                        .posteriors
                        .iter()
                        .zip(&directions)
                        .map(|(p, (direction, own))| family.retract(k, p, direction, size * own))
                        .collect();
                    driver.evaluate(plus(&start.coordinates, &step, size), posteriors)
                })
            }
        },
        VariationalSchedule::Alternating {
            posterior_steps,
            population_steps,
            population_optimizer,
            closed_form,
        } => {
            let start = driver.point.clone();
            driver.point = driver.refresh(
                start.coordinates,
                start.plan,
                &start.posteriors,
                posterior_steps,
            )?;
            if closed_form && has_closed_form(&driver.base) {
                // Refused where it does not lower the bound: the steps below still move it.
                driver.closed_form()?;
            }
            let mut moved = Moved::Yes;
            for _ in 0..population_steps {
                let fixed = driver.point.posteriors.clone();
                moved = match population_optimizer {
                    PopulationOptimizer::Lbfgs => driver
                        .shared_lbfgs(&mut memory.shared, |driver, coordinates| {
                            driver.evaluate(coordinates, fixed.clone())
                        }),
                    PopulationOptimizer::Adam => {
                        let x = driver.point.coordinates.clone();
                        let step = memory
                            .adam_shared
                            .step(&driver.point.value.population_gradient, rate);
                        driver.stochastic_step(|driver, size| {
                            driver.evaluate(plus(&x, &step, size), fixed.clone())
                        })
                    }
                };
                if !matches!(moved, Moved::Yes) {
                    break;
                }
            }
            moved
        }
        VariationalSchedule::Profiled { posterior_steps } => {
            let from = driver.point.posteriors.clone();
            driver.shared_lbfgs(&mut memory.shared, |driver, coordinates| {
                let plan = driver.plan_at(&coordinates)?;
                driver.refresh(coordinates, plan, &from, posterior_steps)
            })
        }
    })
}

/// Every posterior's start, and the subjects that started at the prior because they had no
/// conditional Gaussian to start from.
fn starts(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &FitConfig,
    rules: &VariationalPolicy,
    k: usize,
) -> Result<(Vec<Vec<f64>>, Vec<SubjectUpdateFailure>)> {
    let family = rules.family;
    let identity: Vec<Vec<f64>> = (0..k)
        .map(|i| (0..k).map(|j| f64::from(i == j)).collect())
        .collect();
    let prior = family.from_gaussian(&vec![0.0; k], &identity)?;
    if rules.posterior_start == PosteriorStart::Prior {
        return Ok((vec![prior; population.subjects.len()], Vec::new()));
    }
    let mut policy = policy.clone();
    policy.retain_conditional_covariance = true;
    policy.capture_subject_failures = true;
    policy.retry_captured_subjects = true;
    // It moves nothing: the stage has asked the population's size already.
    // Each subject's own mode is read, which no population prior is part of.
    let likelihood = FitConfig {
        population_prior: None,
        ..config.clone()
    };
    let run = crate::run_context::FitRunContext::start_evaluation(
        plan,
        plan,
        population,
        &policy,
        &likelihood,
    )?;
    let evaluation = run.evaluation.clone();
    let basis = LatentBasis::of(plan)?;
    let mut failures = Vec::new();
    let mut found = Vec::with_capacity(population.subjects.len());
    for subject in &population.subjects {
        let at = evaluation
            .subjects
            .iter()
            .find(|s| s.subject == subject.subject);
        let gaussian = at.and_then(|s| {
            Some((
                s.eta_whitened.as_ref()?,
                s.conditional_covariance_whitened.as_ref()?,
            ))
        });
        let start = match gaussian {
            Some((mean, covariance)) => {
                let (mean, covariance) = basis.moving_of_whitened(mean, covariance);
                family
                    .from_gaussian(&mean, &covariance)
                    .map_err(|e| ("conditional_covariance".to_string(), e.to_string()))
            }
            None => Err(
                match evaluation
                    .failures
                    .iter()
                    .find(|f| f.subject == subject.subject)
                {
                    Some(f) => (format!("{:?}", f.stage).to_lowercase(), f.message.clone()),
                    None => (
                        "conditional_covariance".into(),
                        "the evaluation kept no whitened mode or covariance".into(),
                    ),
                },
            ),
        };
        found.push(start.unwrap_or_else(|(stage, message)| {
            failures.push(SubjectUpdateFailure {
                subject: subject.subject.clone(),
                stage,
                message,
            });
            prior.clone()
        }));
    }
    Ok((found, failures))
}

/// The subject gradient the policy declares, or `None` for the plan's structural choice.
pub(super) fn declared_route(policy: &RuntimePolicy) -> Result<Option<SubjectGradientRoute>> {
    match policy.execution.ode_gradient {
        OdeGradientRealization::Forward => Ok(None),
        OdeGradientRealization::CheckpointedAdjoint => {
            Ok(Some(SubjectGradientRoute::CheckpointedAdjoint))
        }
        OdeGradientRealization::ContractedAdjoint => {
            Err(mantra_engine::contracted_adjoint::refused(
                "a variational bound reads no conditional mode",
            ))
        }
    }
}

/// Whether the shared M-step gives Omega's exact optimum at given posteriors (issue #494). It does
/// where Omega enters through the effects' second moment alone; a FREM block's covariates, a
/// mixture's classes and records that read a cell of Omega each add a term of their own, and the
/// population steps move Omega there.
fn has_closed_form(plan: &ExecutableModelPlan) -> bool {
    plan.frem().is_none()
        && plan.population_mixture.is_none()
        && plan.free_omega_cell_reads().is_empty()
}

/// Whether Omega holds no covariance, so that a diagonal map keeps a mean field in its family.
fn omega_is_diagonal(plan: &ExecutableModelPlan) -> Result<bool> {
    let lower = plan.omega_lower()?;
    Ok(lower
        .iter()
        .enumerate()
        .all(|(i, row)| row.iter().take(i).all(|v| *v == 0.0)))
}

/// Runs the variational stage from `initial` (see the module doc of [`super`]). `config` must
/// declare the `GaussianVariationalBound` objective; its rules are `config.variational`'s.
pub fn fit_variational(
    initial: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &FitConfig,
) -> Result<VariationalFitResult> {
    crate::population_prior::require_read_by(config, ENTRY_POINT)?;
    crate::model_events_support::check_model_events_fit_on(
        OptimizerKind::Variational,
        initial,
        config,
        ENTRY_POINT,
    )?;
    // Issue #494: a plan with effects held at zero runs without them.
    let bound = crate::dispatch::bind_for_fit(initial, population)?;
    if let Some(held) = HeldAtZero::of_stage(&bound, config, WHAT)? {
        let result = fit_variational(held.plan(), population, policy, &held.config)?;
        return held.variational(result);
    }
    // Issue #494: a plan with occasion effects runs in its single-level form, whose population
    // coordinates are the plan's own.
    if let Some(form) = OccasionReplicas::of(&bound, population, policy, WHAT)? {
        let mut result = mantra_engine::prepared::region(
            &form.population.subjects,
            policy.num_threads,
            || fit_in_region(&bound, &form.plan, &form.population, policy, config),
        )??;
        result.model = form.restored(&result.model)?;
        result.parameters = coordinate_labels_of(&bound)?;
        result.held = bound.held_parameter_request();
        result.single_level_form = Some(form.note());
        return Ok(result);
    }
    mantra_engine::prepared::region(&population.subjects, policy.num_threads, || {
        fit_in_region(&bound, initial, population, policy, config)
    })?
}

/// Fits `initial`, `named` itself or the single-level form it runs in: the population prior is
/// `named`'s, on coordinates the two share one for one.
#[allow(clippy::too_many_lines)]
fn fit_in_region(
    named: &ExecutableModelPlan,
    initial: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &FitConfig,
) -> Result<VariationalFitResult> {
    crate::first_order::validate_population_objective(OptimizerKind::Variational, config)?;
    policy.generic_ode_solver.tolerances.validate()?;
    let bound = crate::dispatch::bind_for_fit(initial, population)?;
    let initial = bound.as_ref();
    crate::catalog::validate_plan_structure(initial, ENTRY_POINT)?;
    crate::expectation_maximization::refuse_unsupported_for(
        initial,
        population,
        WHAT,
        crate::expectation_maximization::Consumer::Variational,
    )?;
    let basis = MovingBasis::for_omega(initial)?;
    let k = basis.latent_dimension();
    if k == 0 {
        return Err(MantraError::Unsupported(format!(
            "{WHAT}: the plan has no random effect, so no subject has a posterior; its objective \
             is FixedEffectsLikelihood"
        )));
    }
    let rules = config.variational.clone().unwrap_or_default();
    rules.validate(k)?;
    // Not asked of a trained encoder read for new subjects, nor of a diagonal Omega.
    if crate::run_context::asks_population_size(OptimizerKind::Variational, config, initial) {
        crate::run_context::validate_population_size(initial, population, config)?;
    }
    let few_subjects =
        if crate::run_context::asks_population_size(OptimizerKind::Variational, config, initial) {
            crate::run_context::fewer_subjects_diagnostic(initial, population, config)?
        } else {
            None
        };
    let uses_closed_form = has_closed_form(initial)
        && matches!(
            rules.schedule,
            VariationalSchedule::Alternating {
                closed_form: true,
                ..
            }
        );
    if uses_closed_form
        && rules.family != PosteriorFamily::Structured
        && !(rules.family == PosteriorFamily::MeanField && omega_is_diagonal(initial)?)
    {
        return Err(MantraError::Unsupported(format!(
            "{WHAT}: the closed-form Omega update re-expresses each posterior in the new Omega's \
             basis, which leaves the {} family; declare `structured` (or `mean_field` with a \
             diagonal Omega), or `closed_form: false`",
            rules.family.name()
        )));
    }
    let floor = config.covariance_pivot_floor()?;
    let route = declared_route(policy)?;
    let mut objective = VariationalObjective::new(
        population,
        policy,
        rules.family,
        route,
        k,
        rules.seed,
        rules.draws,
        rules.draw_rule == DrawRule::Fixed,
    )?;
    let gradient_route = {
        let point = objective.point(initial)?;
        point.check_batches()?;
        // The closing draws are value solves.
        mantra_engine::ode_batch::check(initial, &policy.generic_ode_solver)?;
        if mantra_engine::ode_batch::is_installed()
            && rules.amortization.is_none()
            && !matches!(rules.schedule, VariationalSchedule::Joint { .. })
        {
            return Err(MantraError::Unsupported(
                "a device takes the variational stage's gradients under the `joint` schedule or \
                 with an encoder (`amortization`): the others search each subject's posterior by \
                 itself"
                    .into(),
            ));
        }
        point.route()
    };
    let coordinates = coordinates_of(initial)?;
    let prior = crate::population_prior::bound_for(
        config,
        named,
        &crate::geometric_uncertainty::layout_of(named)?,
        VectorOrder::Theta,
    )?;
    if let Some(request) = &rules.amortization {
        let plan_at = |coordinates: &[f64]| plan_at(initial, coordinates, floor);
        if request.read_only {
            return super::read::frozen_read(
                &objective,
                &rules,
                request,
                &plan_at,
                coordinates,
                gradient_route,
            );
        }
        let trained = super::amortized::train(
            &mut objective,
            prior.as_ref(),
            &rules,
            request,
            &plan_at,
            coordinates,
        )?;
        return close(
            Finished {
                objective,
                prior,
                point: Point {
                    coordinates: trained.coordinates,
                    plan: trained.plan,
                    posteriors: trained.posteriors,
                    value: trained.value,
                },
                trace: trained.trace,
                stop: trained.stop,
                subject_evaluations: trained.subject_evaluations,
                failed_draw_sets: trained.failed_draw_sets,
                prior_started_subjects: Vec::new(),
                encoder: Some(trained.encoder),
                gap: trained.gap,
                few_subjects,
            },
            &rules,
            gradient_route,
        );
    }
    let (posteriors, prior_started_subjects) =
        starts(initial, population, policy, config, &rules, k)?;
    let mut failed_draw_sets = 0;
    let first = loop {
        match objective.evaluate(initial, &posteriors) {
            Ok(value) => break value,
            Err(MantraError::Numerical(_))
                if rules.draw_rule == DrawRule::Fresh && failed_draw_sets + 1 < FRESH_DRAW_SETS =>
            {
                failed_draw_sets += 1;
                objective.draw_noise(0, failed_draw_sets)?;
            }
            Err(error) => return Err(error),
        }
    };
    let value = with_prior(first, prior.as_ref(), &coordinates)?;
    let shared = coordinates.len();
    let total = shared + population.subjects.len() * rules.family.parameters(k);
    let mut driver = Driver {
        objective,
        prior,
        rules: &rules,
        base: initial.clone(),
        floor,
        design: MuDesign::new(
            initial,
            population
                .subjects
                .iter()
                .map(mantra_engine::covariates::resolve_subject_covariates)
                .collect(),
        ),
        point: Point {
            coordinates,
            plan: initial.clone(),
            posteriors,
            value,
        },
        subject_evaluations: population.subjects.len() * (1 + failed_draw_sets),
        failed_trials: 0,
        failed_draw_sets,
        draws: (0, failed_draw_sets),
        no_draws_left: false,
        pending: None,
    };
    let mut memory = Memory {
        shared: QuasiNewton::new(shared, Some(HISTORY)),
        joint: QuasiNewton::new(total, Some(HISTORY)),
        adam_shared: Adam::new(shared),
        adam_joint: Adam::new(total),
        units: Units::at(rules.family, k, &driver.point)?,
    };
    if let VariationalSchedule::Profiled { posterior_steps } = rules.schedule {
        // The profile's own start: the outer search compares optimized posteriors only.
        let start = driver.point.clone();
        driver.point = driver.refresh(
            start.coordinates,
            start.plan,
            &start.posteriors,
            posterior_steps,
        )?;
    }
    let fixed = rules.draw_rule == DrawRule::Fixed;
    let prior_declared = driver.prior.is_some();
    let mut trace: Vec<VariationalIteration> = Vec::new();
    let mut stop = VariationalStop::Budget;
    let (mut evaluations, mut failed, mut failed_sets) = (0, 0, 0);
    let done = crate::run_context::stage_iterations(rules.iterations);
    for iteration in 0..=rules.iterations {
        let on_next_draws = driver.pending.is_some();
        if on_next_draws {
            if matches!(driver.settle(iteration)?, Moved::Failed) {
                stop = VariationalStop::FailedEvaluation;
                break;
            }
            done.tick();
        }
        let population_gradient_norm = norm(&driver.point.value.population_gradient);
        let posterior_gradient_norm = driver.posterior_norm();
        trace.push(VariationalIteration {
            iteration,
            observation: driver.point.value.observation,
            divergence: driver.point.value.divergence,
            population_prior: prior_declared.then_some(driver.point.value.population_prior),
            population_gradient_norm,
            posterior_gradient_norm,
            subject_evaluations: driver.subject_evaluations - evaluations,
            failed_trials: driver.failed_trials - failed,
            failed_draw_sets: driver.failed_draw_sets - failed_sets,
            on_next_draws: on_next_draws && !driver.no_draws_left,
            pretraining: false,
        });
        (evaluations, failed, failed_sets) = (
            driver.subject_evaluations,
            driver.failed_trials,
            driver.failed_draw_sets,
        );
        if fixed
            && population_gradient_norm <= rules.gradient_tolerance
            && posterior_gradient_norm <= rules.gradient_tolerance
        {
            stop = VariationalStop::Stationary;
            break;
        }
        if iteration == rules.iterations {
            break;
        }
        crate::run_context::attempt_started();
        match iterate(&mut driver, &mut memory, iteration)? {
            Moved::Yes if driver.pending.is_some() => {}
            Moved::Yes => done.tick(),
            Moved::NoDecrease => {
                stop = VariationalStop::NoDecrease;
                break;
            }
            Moved::Failed => {
                stop = VariationalStop::FailedEvaluation;
                break;
            }
        }
    }

    let Driver {
        objective,
        prior,
        point,
        subject_evaluations,
        failed_draw_sets,
        ..
    } = driver;
    close(
        Finished {
            objective,
            prior,
            point,
            trace,
            stop,
            subject_evaluations,
            failed_draw_sets,
            prior_started_subjects,
            encoder: None,
            gap: None,
            few_subjects,
        },
        &rules,
        gradient_route,
    )
}

/// The share of its prior variance a latent coordinate's posteriors may keep, on average over the
/// subjects, before an amortized run names it.
const UNREAD_SHARE: f64 = 0.9;

/// Latent coordinates whose posteriors are about the prior for every subject.
fn unread_coordinates(
    point: &Point,
    basis: &LatentBasis,
    family: PosteriorFamily,
    k: usize,
) -> Vec<String> {
    let n = point.posteriors.len() as f64;
    let mut kept = vec![0.0; point.plan.eta_ids.len()];
    for p in &point.posteriors {
        let (_, covariance) = basis.whitened_of_moving(&p[..k], &family.covariance(k, p));
        for (i, sum) in kept.iter_mut().enumerate() {
            *sum += covariance[i][i] / n;
        }
    }
    kept.iter()
        .zip(&point.plan.eta_ids)
        .filter(|(share, _)| **share >= UNREAD_SHARE)
        .map(|(share, effect)| {
            format!(
                "the encoder's posteriors keep {:.0}% of the prior variance along {}: either the \
                 records say little of it, or the run collapsed there before the encoder learned \
                 to read it, which its Omega entry then hides; a longer `warmup_iterations` or \
                 another seed tells the two apart",
                100.0 * share,
                effect.0
            )
        })
        .collect()
}

/// The closing estimate at the point a run ended on, and the result.
#[allow(clippy::too_many_lines)]
fn close(
    finished: Finished<'_>,
    rules: &VariationalPolicy,
    gradient_route: SubjectGradientRoute,
) -> Result<VariationalFitResult> {
    let Finished {
        objective,
        prior,
        point,
        trace,
        stop,
        subject_evaluations,
        failed_draw_sets,
        prior_started_subjects,
        encoder,
        gap,
        few_subjects,
    } = finished;
    let (population, policy, k) = (objective.population, objective.policy, objective.k);
    let name = rules.objective_name();
    let closing = objective.estimate(&point.plan, &point.posteriors, rules.evaluation_draws)?;
    let bound_value = closing
        .observation
        .map(|(observation, _)| observation + closing.divergence);
    let closing_failures: Vec<SubjectUpdateFailure> = population
        .subjects
        .iter()
        .zip(&closing.subjects)
        .filter_map(|(subject, estimate)| {
            estimate.as_ref().err().map(|message| SubjectUpdateFailure {
                subject: subject.subject.clone(),
                stage: "closing_estimate".into(),
                message: message.clone(),
            })
        })
        .collect();
    // A prior's record holds its share of an objective, so without one only the name says it.
    let objective_name = match (&prior, bound_value) {
        (Some(_), None) => format!("map({name})"),
        _ => name.into(),
    };
    let population_prior = prior
        .zip(bound_value)
        .map(|(prior, bound_value)| {
            prior
                .record(&point.coordinates, name, bound_value)
                .map(Box::new)
        })
        .transpose()?;
    let basis = LatentBasis::of(&point.plan)?;
    let mut boundary_diagnostics = vec![format!(
        "{name} is the negative evidence lower bound under a {} posterior \
         per subject, estimated on {} draws no step read: never a marginal likelihood, and \
         compared with another method's fit only after one evaluation scores both points",
        rules.family.name(),
        rules.evaluation_draws
    )];
    if rules.step_check == StepCheck::NextDraws {
        boundary_diagnostics.push(
            "each step is checked on the next iteration's draws alone (`step_check: next_draws`): \
             the trace's values and `training_objective` are read at the new point on draws its \
             step did not see, and are not compared with those of a `same_draws` run"
                .into(),
        );
    }
    if !closing_failures.is_empty() {
        boundary_diagnostics.push(format!(
            "{} of {} subjects had a closing draw that could not be evaluated, so the bound at \
             the reported point has no estimate; the fit is kept without one",
            closing_failures.len(),
            population.subjects.len()
        ));
    }
    if !prior_started_subjects.is_empty() {
        boundary_diagnostics.push(format!(
            "{} of {} subjects had no conditional Gaussian to start from and started at the prior",
            prior_started_subjects.len(),
            population.subjects.len()
        ));
    }
    if encoder.is_some() {
        boundary_diagnostics.extend(unread_coordinates(&point, &basis, rules.family, k));
    }
    boundary_diagnostics.extend(few_subjects);
    let failed_trials: usize = trace.iter().map(|t| t.failed_trials).sum();
    if failed_trials > 0 {
        boundary_diagnostics.push(format!(
            "{failed_trials} trial points could not be evaluated at every draw and were refused, \
             each step shortened"
        ));
    }
    if failed_draw_sets > 0 {
        boundary_diagnostics.push(format!(
            "{failed_draw_sets} sets of fresh draws held one that could not be evaluated at the \
             accepted point and were replaced whole: the steps follow the bound over the draws \
             that can be evaluated"
        ));
    }
    let family = rules.family;
    let posteriors = population
        .subjects
        .iter()
        .zip(&point.posteriors)
        .zip(&closing.subjects)
        .map(|((subject, p), estimate)| {
            let (mean, covariance) = basis.whitened_of_moving(&p[..k], &family.covariance(k, p));
            SubjectPosterior {
                subject: subject.subject.clone(),
                mean,
                covariance,
                objective: estimate.as_ref().ok().map(|e| e.0),
                objective_standard_error: estimate.as_ref().ok().map(|e| e.1),
            }
        })
        .collect::<Vec<_>>();
    let model = &point.plan;
    Ok(VariationalFitResult {
        held_zero_form: None,
        single_level_form: None,
        objective_name,
        optimizer: OptimizerKind::Variational.name().into(),
        metric: match rules.posterior_optimizer {
            _ if encoder.is_some() => "none".into(),
            super::PosteriorOptimizer::NaturalGradient if family.has_natural_gradient() => {
                "each posterior's own Gaussian Fisher metric; none on the shared parameters".into()
            }
            _ => "none".into(),
        },
        gradient_route,
        objective: population_prior
            .as_ref()
            .map_or(bound_value, |record| Some(record.components.total)),
        objective_standard_error: closing.observation.map(|o| o.1),
        expected_observation: closing.observation.map(|o| o.0),
        divergence: closing.divergence,
        closing_failures,
        training_objective: Some(point.value.value()),
        population_prior,
        converged: stop.converged(),
        stop,
        finite_accepted_point: true,
        total_subjects: population.subjects.len(),
        prior_started_subjects,
        parameters: coordinate_labels_of(model)?,
        coordinates: point.coordinates.clone(),
        iterations: trace,
        latent_seed: Some(crate::iterative_two_stage::IterativeTwoStageLatentSeed {
            effects: model.eta_ids.iter().map(|id| id.0.clone()).collect(),
            covariance_factor: model.omega_lower()?.to_vec(),
            subjects: posteriors
                .iter()
                .map(|p| (p.subject.clone(), p.mean.clone()))
                .collect(),
        }),
        posteriors,
        amortized_encoder: encoder,
        amortization_gap: gap,
        subject_evaluations,
        boundary_diagnostics,
        held: model.held_parameter_request(),
        execution: (!policy.execution.is_default()).then(|| policy.execution.provenance()),
        model: model.model.clone(),
        rules: rules.clone(),
        frozen_read: None,
    })
}
