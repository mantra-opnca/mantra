//! The Gaussian variational bound of a population and its gradient (issue #55, `docs/variational.md`).
//!
//! With `eta_i = B(c) w_i`, `w_i ~ N(0, I)` and `q_i = N(m_i, S_i)` from the declared family,
//!
//! ```text
//! F(theta, c, q) = sum_i { E_{q_i}[ obs_i(theta, B(c) w) ] + KL(q_i || N(0, I)) }
//! ```
//!
//! is the negative evidence lower bound: `F >= -ln p(y; theta, c)` for every `q`, with the
//! observation term's normalizing constants kept, so it is on the scale of a marginal negative
//! log-likelihood without being one. The divergence is exact. The expectation is an average over
//! `S` reparameterized draws `w = m + A e` at declared noise, so a realized value is an estimate
//! and need not itself bound anything.
//!
//! Every subject is evaluated on its own noise, keyed by subject and iteration, and the sums go
//! through the policy's reduction in subject order: a value and a gradient are the same bits at
//! any thread count.

use super::family::PosteriorFamily;
use mantra_data::SegmentedPopulation;
use mantra_engine::KeyedRng;
use mantra_exec::reduce::Accumulator;
use mantra_exec::Axis;
use mantra_information::subject_gradient::{PopulationPoint, SubjectGradientRoute, SubjectPoint};
use mantra_information::{SubjectGradientProgram, SubjectJointGradient};
use mantra_model::{ExecutableModelPlan, RuntimePolicy};
use mantra_types::{MantraError, Result};
use std::sync::Mutex;

/// The run id of every draw behind an optimization step.
const STREAM_RUN: &str = "variational/v1";
/// The run id of the closing estimate's draws, which no step has read.
const EVALUATION_RUN: &str = "variational/evaluation/v1";

/// A population's subjects, the declared family and the draws of the current iteration.
pub struct VariationalObjective<'a> {
    pub population: &'a SegmentedPopulation,
    pub policy: &'a RuntimePolicy,
    pub family: PosteriorFamily,
    pub route: Option<SubjectGradientRoute>,
    /// The latent dimension.
    pub k: usize,
    seed: u64,
    draws: usize,
    matched: bool,
    noise: Vec<Vec<Vec<f64>>>,
    programs: Vec<Mutex<SubjectGradientProgram>>,
}

/// One subject's term of the bound.
#[derive(Debug, Clone, PartialEq)]
pub struct SubjectTerm {
    /// `E_q[obs]` over the draws.
    pub observation: f64,
    /// `KL(q || N(0, I))`.
    pub divergence: f64,
    /// Over the subject's variational parameters.
    pub posterior_gradient: Vec<f64>,
    /// Over the population chart coordinates, in the closures' theta order.
    pub population_gradient: Vec<f64>,
}

impl SubjectTerm {
    pub fn value(&self) -> f64 {
        self.observation + self.divergence
    }
}

/// The bound at a point, by part, with its gradients.
#[derive(Debug, Clone, PartialEq)]
pub struct BoundValue {
    pub observation: f64,
    pub divergence: f64,
    /// `-ln pi` of the fit's population prior, once per population; zero without one.
    pub population_prior: f64,
    /// Of the three parts together.
    pub population_gradient: Vec<f64>,
    pub subjects: Vec<SubjectTerm>,
}

impl BoundValue {
    /// What the stage minimizes: the bound, and the population prior where one is declared.
    pub fn value(&self) -> f64 {
        self.observation + self.divergence + self.population_prior
    }
}

/// The closing estimate, on draws of its own.
#[derive(Debug, Clone, PartialEq)]
pub struct BoundEstimate {
    /// The expected observation term and the estimate's standard error, where every draw of every
    /// subject could be evaluated.
    pub observation: Option<(f64, f64)>,
    /// Exact, so always there.
    pub divergence: f64,
    /// Each subject's estimate and standard error, or how many of its draws failed and why, in
    /// population order.
    pub subjects: Vec<std::result::Result<(f64, f64), String>>,
}

/// `draws` standard normal vectors in antithetic pairs; with `matched`, the pairs are mapped so
/// that their second moment is the identity exactly.
fn standard_noise(
    rng: &mut KeyedRng,
    draws: usize,
    d: usize,
    matched: bool,
) -> Result<Vec<Vec<f64>>> {
    let half = draws / 2;
    let mut rows: Vec<Vec<f64>> = (0..half)
        .map(|_| rng.sample_standard_normal_vector(d))
        .collect();
    if matched {
        let second: Vec<Vec<f64>> = (0..d)
            .map(|a| {
                (0..d)
                    .map(|b| rows.iter().map(|e| e[a] * e[b]).sum::<f64>() / half as f64)
                    .collect()
            })
            .collect();
        let factor = mantra_model::cholesky(&second)?;
        for row in &mut rows {
            *row = mantra_engine::solve_cholesky_forward_substitution(&factor, row)?;
        }
    }
    Ok(rows
        .into_iter()
        .flat_map(|e| {
            let minus = e.iter().map(|v| -v).collect();
            [e, minus]
        })
        .collect())
}

impl<'a> VariationalObjective<'a> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        population: &'a SegmentedPopulation,
        policy: &'a RuntimePolicy,
        family: PosteriorFamily,
        route: Option<SubjectGradientRoute>,
        k: usize,
        seed: u64,
        draws: usize,
        matched: bool,
    ) -> Result<Self> {
        let mut objective = Self {
            population,
            policy,
            family,
            route,
            k,
            seed,
            draws,
            matched,
            noise: Vec::new(),
            programs: population
                .subjects
                .iter()
                .map(|_| Mutex::default())
                .collect(),
        };
        objective.draw_noise(0, 0)?;
        Ok(objective)
    }

    /// Replaces every subject's noise by iteration `iteration`'s, its `attempt`th set: every
    /// attempt has streams of its own.
    pub fn draw_noise(&mut self, iteration: usize, attempt: usize) -> Result<()> {
        let d = self.family.noise(self.k);
        let purpose = match attempt {
            0 => "reparameterization".to_string(),
            _ => format!("reparameterization:{attempt}"),
        };
        let (seed, draws, matched) = (self.seed, self.draws, self.matched);
        self.noise = mantra_exec::try_map(Axis::Subject, &self.population.subjects, |subject| {
            let mut rng = KeyedRng::new(
                seed,
                Some(STREAM_RUN),
                iteration,
                &subject.subject.0,
                &purpose,
            );
            standard_noise(&mut rng, draws, d, matched)
        })?;
        Ok(())
    }

    /// The population point every subject's gradient at `plan` reads.
    pub fn point<'p>(&self, plan: &'p ExecutableModelPlan) -> Result<PopulationPoint<'p>> {
        PopulationPoint::new(plan, self.route, self.policy.generic_ode_solver)
    }

    /// Subject `i`'s term at posterior parameters `p`. A draw that cannot be evaluated is an
    /// error naming the subject and the draw: it is never averaged over the rest.
    pub fn subject_term(&self, at: &SubjectPoint<'_>, i: usize, p: &[f64]) -> Result<SubjectTerm> {
        self.term(at, i, p, false)
    }

    /// [`Self::subject_term`] with no population gradient, by the pass over the random effects
    /// alone: what a posterior's search reads where [`SubjectPoint::has_latent_pass`].
    pub fn posterior_term(
        &self,
        at: &SubjectPoint<'_>,
        i: usize,
        p: &[f64],
    ) -> Result<SubjectTerm> {
        self.term(at, i, p, true)
    }

    /// Subject `i`'s observation term at the prior mean, with no divergence and no posterior: what
    /// the amortized schedule's pretraining descends.
    pub fn typical_term(&self, at: &SubjectPoint<'_>, i: usize) -> Result<SubjectTerm> {
        let mut program = self.programs[i].lock().expect("a subject's program");
        self.typical_from(i, at.joint_gradient(&vec![0.0; self.k], &mut program))
    }

    fn typical_from(&self, i: usize, joint: Result<SubjectJointGradient>) -> Result<SubjectTerm> {
        let subject = &self.population.subjects[i].subject.0;
        let joint = joint.map_err(|e| named(subject, "the prior mean", &e))?;
        if !joint.conditional_nll.is_finite() || joint.theta_gradient.iter().any(|g| !g.is_finite())
        {
            return Err(MantraError::Numerical(format!(
                "subject {subject}, at the prior mean: the observation term or its gradient is \
                 not finite (value {})",
                joint.conditional_nll
            )));
        }
        Ok(SubjectTerm {
            observation: joint.conditional_nll,
            divergence: 0.0,
            posterior_gradient: Vec::new(),
            population_gradient: joint.theta_gradient,
        })
    }

    fn term(
        &self,
        at: &SubjectPoint<'_>,
        i: usize,
        p: &[f64],
        latent_only: bool,
    ) -> Result<SubjectTerm> {
        let mut program = self.programs[i].lock().expect("a subject's program");
        self.term_from(i, p, |_, w| {
            if latent_only {
                at.latent_gradient(w)
                    .map(|(conditional_nll, latent_gradient)| SubjectJointGradient {
                        conditional_nll,
                        theta_gradient: Vec::new(),
                        latent_gradient,
                    })
            } else {
                at.joint_gradient(w, &mut program)
            }
        })
    }

    /// Subject `i`'s term from the joint gradient `joint` gives at each of its draws.
    fn term_from(
        &self,
        i: usize,
        p: &[f64],
        mut joint: impl FnMut(usize, &[f64]) -> Result<SubjectJointGradient>,
    ) -> Result<SubjectTerm> {
        let subject = &self.population.subjects[i].subject.0;
        let mut posterior_gradient = vec![0.0; p.len()];
        let divergence = self
            .family
            .divergence(self.k, p, &mut posterior_gradient)
            .map_err(|e| named(subject, "its posterior's divergence", &e))?;
        let noise = &self.noise[i];
        let weight = 1.0 / noise.len() as f64;
        let mut observation = 0.0;
        let mut population_gradient = Vec::new();
        for (s, e) in noise.iter().enumerate() {
            let w = self.family.draw(self.k, p, e);
            let mut joint = joint(s, &w).map_err(|e| named(subject, &format!("draw {s}"), &e))?;
            let value = joint.conditional_nll - 0.5 * w.iter().map(|v| v * v).sum::<f64>();
            for (g, w) in joint.latent_gradient.iter_mut().zip(&w) {
                *g -= w;
            }
            if !value.is_finite()
                || joint
                    .latent_gradient
                    .iter()
                    .chain(&joint.theta_gradient)
                    .any(|g| !g.is_finite())
            {
                return Err(MantraError::Numerical(format!(
                    "subject {subject}, draw {s}: the observation term or its gradient is not \
                     finite (value {value})"
                )));
            }
            observation += weight * value;
            self.family.pull_back(
                self.k,
                p,
                e,
                &joint.latent_gradient,
                weight,
                &mut posterior_gradient,
            );
            if population_gradient.is_empty() {
                population_gradient = vec![0.0; joint.theta_gradient.len()];
            }
            for (sum, g) in population_gradient.iter_mut().zip(&joint.theta_gradient) {
                *sum += weight * g;
            }
        }
        Ok(SubjectTerm {
            observation,
            divergence,
            posterior_gradient,
            population_gradient,
        })
    }

    /// [`Self::subject_term`] of each of `asked`, a subject and its posterior parameters, or
    /// [`Self::typical_term`] where it has none, every draw's gradient taken together at the back
    /// end installed for the run (issue #484); `None` where none is installed.
    pub fn terms_together(
        &self,
        plan: &ExecutableModelPlan,
        asked: &[(usize, Option<&[f64]>)],
    ) -> Result<Option<Vec<SubjectTerm>>> {
        if !mantra_engine::ode_batch::is_installed() {
            return Ok(None);
        }
        let point = self.point(plan)?;
        let subjects = mantra_exec::try_map(Axis::Subject, asked, |(i, _)| {
            let subject = &self.population.subjects[*i];
            let at = point.subject(subject);
            at.map_err(|e| named(&subject.subject.0, "its covariates", &e))
        })?;
        let mut items = Vec::new();
        for ((i, p), at) in asked.iter().zip(&subjects) {
            match p {
                Some(p) => items.extend(
                    self.noise[*i]
                        .iter()
                        .map(|e| (at, self.family.draw(self.k, p, e))),
                ),
                None => items.push((at, vec![0.0; self.k])),
            }
        }
        let Some(found) = point.gradients_together(&items)? else {
            return Ok(None);
        };
        let mut found = found.into_iter();
        let mut take = || found.next().expect("one gradient an item");
        let terms = asked.iter().map(|&(i, p)| match p {
            Some(p) => {
                // A subject's gradients are taken whole, whichever of them its term stops at.
                let mut own: Vec<_> = self.noise[i].iter().map(|_| Some(take())).collect();
                self.term_from(i, p, |s, _| own[s].take().expect("one a draw"))
            }
            None => self.typical_from(i, take()),
        });
        terms.collect::<Result<_>>().map(Some)
    }

    /// The subjects' terms summed in subject order.
    pub fn total(&self, subjects: Vec<SubjectTerm>) -> BoundValue {
        let order = self.policy.execution.reduction();
        let width = subjects.first().map_or(0, |s| s.population_gradient.len());
        let mut observation = Accumulator::scalar(order);
        let mut divergence = Accumulator::scalar(order);
        let mut gradient = Accumulator::vector(order, width);
        for term in &subjects {
            observation.add(&term.observation);
            divergence.add(&term.divergence);
            gradient.add_slice(&term.population_gradient);
        }
        BoundValue {
            observation: observation.finish(),
            divergence: divergence.finish(),
            population_prior: 0.0,
            population_gradient: gradient.finish(),
            subjects,
        }
    }

    /// Runs `work` for every subject at `plan`, in parallel, results in subject order; the first
    /// error in that order is returned.
    pub fn each_subject<R: Send>(
        &self,
        plan: &ExecutableModelPlan,
        work: impl Fn(usize, &SubjectPoint<'_>) -> Result<R> + Sync,
    ) -> Result<Vec<R>> {
        let point = self.point(plan)?;
        let indices: Vec<usize> = (0..self.population.subjects.len()).collect();
        mantra_exec::try_map(Axis::Subject, &indices, |&i| {
            let subject = &self.population.subjects[i];
            let at = point
                .subject(subject)
                .map_err(|e| named(&subject.subject.0, "its covariates", &e))?;
            work(i, &at)
        })
    }

    /// The bound and its gradients at `plan` and every subject's posterior parameters.
    pub fn evaluate(
        &self,
        plan: &ExecutableModelPlan,
        posteriors: &[Vec<f64>],
    ) -> Result<BoundValue> {
        let asked: Vec<_> = posteriors
            .iter()
            .enumerate()
            .map(|(i, p)| (i, Some(p.as_slice())))
            .collect();
        let terms = match self.terms_together(plan, &asked)? {
            Some(terms) => terms,
            None => self.each_subject(plan, |i, at| self.subject_term(at, i, &posteriors[i]))?,
        };
        Ok(self.total(terms))
    }

    fn closing_stream(&self, i: usize) -> KeyedRng {
        let subject = &self.population.subjects[i].subject.0;
        KeyedRng::new(self.seed, Some(EVALUATION_RUN), 0, subject, "evaluation")
    }

    /// The observation term at every subject's closing draws in turn, taken together at the back
    /// end installed for the run; `None` where none is.
    fn closing_values(
        &self,
        plan: &ExecutableModelPlan,
        posteriors: &[Vec<f64>],
        draws: usize,
    ) -> Result<Option<Vec<std::result::Result<f64, String>>>> {
        if !mantra_engine::ode_batch::is_installed() {
            return Ok(None);
        }
        let point = self.point(plan)?;
        let events = &self.population.subjects;
        let places: Vec<usize> = (0..events.len()).collect();
        let at = mantra_exec::try_map(Axis::Subject, &places, |&i| point.subject(&events[i]))?;
        let subjects: Vec<_> = at
            .iter()
            .zip(events)
            .map(|(at, of)| (at.plan(), of))
            .collect();
        let d = self.family.noise(self.k);
        let of_draw: Vec<(usize, Vec<f64>)> = posteriors
            .iter()
            .enumerate()
            .flat_map(|(i, p)| {
                let mut rng = self.closing_stream(i);
                let latent = move |_| {
                    let e = rng.sample_standard_normal_vector(d);
                    (i, self.family.draw(self.k, p, &e))
                };
                (0..draws).map(latent)
            })
            .collect();
        let mut values = Vec::with_capacity(of_draw.len());
        for turn in of_draw.chunks(mantra_engine::importance_sampling::ITEMS_AT_ONCE) {
            let items: Vec<usize> = turn.iter().map(|(i, _)| *i).collect();
            values.extend(mantra_engine::ode_batch::batched(
                Axis::Point,
                &self.policy.generic_ode_solver,
                &subjects,
                &items,
                |item| {
                    let (i, w) = &turn[item];
                    at[*i].observation_value(w).map_err(|e| e.to_string())
                },
            )?);
        }
        Ok(Some(values))
    }

    /// The bound estimated from `draws` independent draws per subject on streams no step has
    /// read, with its standard error. A subject with a draw that cannot be evaluated has no
    /// estimate, and then neither has the population: the draw is never left out of a mean.
    pub fn estimate(
        &self,
        plan: &ExecutableModelPlan,
        posteriors: &[Vec<f64>],
        draws: usize,
    ) -> Result<BoundEstimate> {
        let d = self.family.noise(self.k);
        let together = self.closing_values(plan, posteriors, draws)?;
        let terms = self.each_subject(plan, |i, at| {
            let p = &posteriors[i];
            let divergence = self.family.divergence(self.k, p, &mut vec![0.0; p.len()])?;
            let mut rng = self.closing_stream(i);
            let mut value_at = at.observation_values();
            let mut values = Vec::with_capacity(draws);
            let (mut failed, mut first) = (0, None);
            for s in 0..draws {
                let found = match &together {
                    Some(found) => found[i * draws + s].clone(),
                    None => {
                        let e = rng.sample_standard_normal_vector(d);
                        value_at(&self.family.draw(self.k, p, &e)).map_err(|e| e.to_string())
                    }
                };
                match found {
                    Ok(v) if v.is_finite() => values.push(v),
                    found => {
                        failed += 1;
                        first.get_or_insert_with(|| {
                            let why = found.map_or_else(|e| e, |v| format!("the value is {v}"));
                            format!("draw {s}: {why}")
                        });
                    }
                }
            }
            if let Some(first) = first {
                return Ok((
                    divergence,
                    Err(format!(
                        "{failed} of {draws} closing draws could not be evaluated; the first is \
                         {first}"
                    )),
                ));
            }
            let mean = values.iter().sum::<f64>() / draws as f64;
            let variance = values.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>()
                / ((draws - 1) as f64 * draws as f64);
            Ok((divergence, Ok((mean, variance))))
        })?;
        let order = self.policy.execution.reduction();
        let mut divergence = Accumulator::vector(order, 1);
        let mut sums = Accumulator::vector(order, 2);
        for (own, estimate) in &terms {
            divergence.add_slice(&[*own]);
            if let Ok((mean, variance)) = estimate {
                sums.add_slice(&[*mean, *variance]);
            }
        }
        let sums = sums.finish();
        Ok(BoundEstimate {
            observation: terms
                .iter()
                .all(|(_, estimate)| estimate.is_ok())
                .then(|| (sums[0], sums[1].sqrt())),
            divergence: divergence.finish()[0],
            subjects: terms
                .into_iter()
                .map(|(divergence, estimate)| {
                    estimate.map(|(mean, variance)| (mean + divergence, variance.sqrt()))
                })
                .collect(),
        })
    }
}

fn named(subject: &str, what: &str, error: &MantraError) -> MantraError {
    MantraError::Numerical(format!("subject {subject}, {what}: {error}"))
}
