//! Metropolis-Hastings chains on one subject's conditional distribution of its random effects,
//! `p(eta | y, psi)` (issue #54).
//!
//! The chain's state is the whitened vector `z`, `eta = L z` with `L L^T` the prior covariance, so
//! the target's negative log density is `obs(L z) + 0.5 z'z` up to a constant: the observation
//! term of [`crate::conditional_nll`] and an identity prior, never `Omega^-1` (issue #280).
//! On a FREM plan bound to its subject (issue #213) the observation term carries the subject's
//! observed covariates as well, `-ln p(c_O | z)`, so the target is `p(eta | y, c_O)`.
//!
//! One sweep runs three named kernels in a fixed order, each a declared number of times:
//!
//! - `prior_independence`: `z' ~ N(0, I)`, accepted on the observation term alone;
//! - `random_walk`: `z' = z + s xi`, every coordinate at once;
//! - `coordinate_walk`: `z'_j = z_j + s_j xi`, one coordinate at a time, in order.
//!
//! A step scale adapts only while the caller says so ([`SweepSettings::adapt`]): a chain whose
//! scales still move has no fixed stationary distribution, and a caller that reads draws as
//! draws of the target freezes them first. A scale is the chain's own (its history alone moves
//! it), and every draw of a sweep comes from streams keyed by `(seed, run, iteration, subject,
//! chain, kernel)`, so a chain is a pure function of its key and its starting state: no thread
//! count, lane count or order of evaluation reaches it.
//!
//! Many chains can be swept together ([`sweep_together`], issue #480), a proposal of each at a time,
//! so that a back end evaluates them as one batch. It is the same sweep of each chain: what a chain
//! proposes and decides is one code ([`Proposals`]), which a sweep of one chain runs too.
//!
//! A proposal whose evaluation fails numerically is not a draw of zero density: it is counted in
//! [`KernelCounts::failed`], its first message kept, and the chain stays where it is. A proposal
//! whose density is zero (an infinite negative log density) is an ordinary rejection, counted in
//! [`KernelCounts::zero_density`].

use crate::prior_whitening::PriorWhitening;
use crate::residual_term::HeldPredictions;
use crate::rng::KeyedRng;
use crate::SubjectEvents;
use mantra_model::frem::FremSubjectTerm;
use mantra_model::{ExecutableModelPlan, GenericOdeSolverPolicy};
use mantra_types::{math, MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// The kernels of one sweep, in the order they run.
pub const KERNELS: [&str; 3] = ["prior_independence", "random_walk", "coordinate_walk"];

/// What one kernel proposed over a chain's life.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct KernelCounts {
    pub proposed: usize,
    pub accepted: usize,
    /// Proposals whose evaluation failed numerically: counted in `proposed`, never accepted.
    pub failed: usize,
    /// Proposals whose density is zero (an infinite negative log density): counted in `proposed`,
    /// never accepted, and not failures. Omitted where none was.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub zero_density: usize,
}

fn is_zero(count: &usize) -> bool {
    *count == 0
}

impl KernelCounts {
    pub fn add(&mut self, other: &Self) {
        self.proposed += other.proposed;
        self.accepted += other.accepted;
        self.failed += other.failed;
        self.zero_density += other.zero_density;
    }

    /// Accepted over proposed, or none where nothing was proposed.
    pub fn acceptance(&self) -> Option<f64> {
        (self.proposed > 0).then(|| self.accepted as f64 / self.proposed as f64)
    }
}

/// How one sweep runs.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SweepSettings {
    /// Proposals of the prior-independence kernel per sweep.
    pub prior_independence: usize,
    /// Proposals of the full-vector random walk per sweep.
    pub random_walk: usize,
    /// Passes of the coordinate-wise random walk per sweep (one proposal per coordinate each).
    pub coordinate_walk: usize,
    /// The acceptance rate a random-walk scale is adapted toward.
    pub acceptance_target: f64,
    /// Whether this sweep adapts the random-walk scales.
    pub adapt: bool,
    /// Whether a proposal refused for zero residual variance where its density is zero
    /// ([`crate::zero_variance::is_zero_density`]) is a rejection of zero density rather than a
    /// failure. Set by the posterior samplers (issue #304, gate GB), never by a request.
    #[serde(skip)]
    #[schemars(skip)]
    pub zero_variance_is_zero_density: bool,
}

impl Default for SweepSettings {
    fn default() -> Self {
        Self {
            prior_independence: 2,
            random_walk: 2,
            coordinate_walk: 2,
            acceptance_target: 0.4,
            adapt: false,
            zero_variance_is_zero_density: false,
        }
    }
}

impl SweepSettings {
    pub fn validate(&self) -> Result<()> {
        if self.prior_independence + self.random_walk + self.coordinate_walk == 0 {
            return Err(MantraError::Validation(
                "conditional sampler: a sweep with no proposal of any kernel".into(),
            ));
        }
        if !(self.acceptance_target > 0.0 && self.acceptance_target < 1.0) {
            return Err(MantraError::Validation(format!(
                "conditional sampler: acceptance_target must lie strictly between 0 and 1, got {}",
                self.acceptance_target
            )));
        }
        Ok(())
    }
}

/// The streams of one sweep: `(seed, run, iteration)`; the subject and chain complete the key.
#[derive(Debug, Clone, Copy)]
pub struct SweepKey<'a> {
    pub seed: u64,
    pub run: &'a str,
    pub iteration: usize,
    pub chain: usize,
}

/// One chain on one subject.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConditionalChain {
    /// The state in whitened coordinates.
    pub z: Vec<f64>,
    /// The observation term at the state.
    pub observation_nll: f64,
    /// The full-vector random walk's scale, in prior standard deviations.
    pub walk_scale: f64,
    /// The coordinate-wise random walk's scales.
    pub coordinate_scale: Vec<f64>,
    /// Per kernel, in [`KERNELS`]' order.
    pub counts: [KernelCounts; 3],
    /// Proposals a scale was adapted on, for the full-vector walk and each coordinate.
    pub adapted: Vec<usize>,
    /// The first numerical failure of a proposal, if any.
    pub first_failure: Option<String>,
}

fn observation(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    whitening: &PriorWhitening,
    z: &[f64],
    solver: GenericOdeSolverPolicy,
) -> Result<f64> {
    observation_through(model, shared_covariate_term, whitening, z, |eta| {
        subject_observation_nll(model, subject, z, eta, solver)
    })
}

/// A plan bound to one class of its population mixture, as a subject's target reads it.
pub struct SubjectClass {
    /// The class's position in the mixture.
    pub class: usize,
    pub log_weight: f64,
    pub plan: ExecutableModelPlan,
    /// A FREM subject's observed covariates given the effects, under the class: a cell of a
    /// categorical covariate shifts their means (issue #494).
    covariates: Option<FremSubjectTerm>,
    /// The effects' law under a class with a covariance of its own (issue #494).
    own_prior: Option<OwnPrior>,
}

/// A class's `N(0, Omega_k)` beside the `N(0, Omega)` a chain's state is whitened by.
struct OwnPrior {
    whitening: PriorWhitening,
    /// `1/2 (ln|Omega_k| - ln|Omega|)`.
    half_log_ratio: f64,
}

impl OwnPrior {
    /// `ln N(eta; 0, Omega_k) - ln N(eta; 0, Omega)` at `eta = L z`.
    fn log_ratio(&self, z: &[f64], eta: &[f64]) -> Result<f64> {
        let square = |v: &[f64]| v.iter().map(|x| x * x).sum::<f64>();
        let own = self.whitening.coordinates(eta)?;
        Ok(0.5 * (square(z) - square(&own)) - self.half_log_ratio)
    }
}

/// `model`, the plan bound to `subject`'s covariates, bound to each class of its population mixture
/// the subject can be of ([`crate::frem::admissible_classes`]), in the classes' order (issue #308);
/// empty for a plan with no mixture or already of one class. A chain's state is whitened by the
/// plan's one Omega; a class with a covariance of its own carries the ratio of its law to that one's.
pub fn class_plans(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
) -> Result<Vec<SubjectClass>> {
    let Some(mixture) = &model.population_mixture else {
        return Ok(Vec::new());
    };
    if !model.binding.resolved_mixture_class.is_empty() {
        return Ok(Vec::new());
    }
    crate::frem::admissible_classes(model, subject)?
        .into_iter()
        .map(|index| {
            let (class, weight) = (&mixture.classes[index], mixture.weights.values()[index]);
            let plan = crate::bind_mixture_class(model, class)?;
            let own_prior = if class.random_effect_covariance_overrides.is_empty() {
                None
            } else {
                let whitening = subject_whitening(&plan)?;
                let shared = subject_whitening(model)?.prior_log_determinant();
                Some(OwnPrior {
                    half_log_ratio: 0.5 * (whitening.prior_log_determinant() - shared),
                    whitening,
                })
            };
            Ok(SubjectClass {
                class: index,
                log_weight: math::ln(weight),
                covariates: plan.frem_subject_term()?,
                own_prior,
                plan,
            })
        })
        .collect()
}

/// The covariate term every class shares: that of a FREM plan with no cell table, or of one bound
/// to a cell. With a cell table each class has its own ([`SubjectClass`]).
fn shared_covariate_term(model: &ExecutableModelPlan) -> Result<Option<FremSubjectTerm>> {
    let has_cells = model.frem().is_some_and(|block| block.categories.is_some());
    if has_cells && model.binding.resolved_mixture_class.is_empty() {
        return Ok(None);
    }
    model.frem_subject_term()
}

/// `ln w_k + ln p(y | eta, k)` of every class of [`class_plans`], each class's observation term
/// taken from `term` by its place in the list; on a FREM plan with a cell table the observed
/// covariates' density at the whitened state `z` is part of it, and so is the ratio of a class's
/// own law of the effects to the shared one. Their exponentials' shares are the
/// class's posterior probabilities given the subject's data and `eta`, and minus their log-sum is
/// the target's observation term.
fn class_log_terms_through(
    classes: &[SubjectClass],
    z: &[f64],
    eta: &[f64],
    mut term: impl FnMut(usize) -> Result<f64>,
) -> Result<Vec<f64>> {
    classes
        .iter()
        .enumerate()
        .map(|(k, class)| {
            let mut records = class.log_weight - term(k)?;
            if let Some(own) = &class.own_prior {
                records += own.log_ratio(z, eta)?;
            }
            Ok(match &class.covariates {
                Some(covariates) => records - covariates.value(z),
                None => records,
            })
        })
        .collect()
}

/// [`class_log_terms_through`] with each class's term by the per-subject function.
pub fn class_log_terms(
    classes: &[SubjectClass],
    subject: &SubjectEvents,
    z: &[f64],
    eta: &[f64],
    solver: GenericOdeSolverPolicy,
) -> Result<Vec<f64>> {
    class_log_terms_through(classes, z, eta, |k| {
        crate::observation_nll_at_eta(&classes[k].plan, subject, eta, solver)
    })
}

/// The records' negative log density given the effects: on a population mixture the classes' sum,
/// `-ln sum_k w_k p(y | eta, k)`, so that a chain samples `p(eta | y)` with no class drawn.
fn subject_observation_nll(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    z: &[f64],
    eta: &[f64],
    solver: GenericOdeSolverPolicy,
) -> Result<f64> {
    let classes = class_plans(model, subject)?;
    if classes.is_empty() {
        return crate::observation_nll_at_eta(model, subject, eta, solver);
    }
    let terms = class_log_terms(&classes, subject, z, eta, solver)?;
    Ok(-math::log_sum_exp(&terms))
}

/// The target's observation term at `z`, its `observation_nll_at_eta` taken from `term` and the
/// covariate term beside it from `covariates`.
fn observation_through(
    model: &ExecutableModelPlan,
    covariates: fn(&ExecutableModelPlan) -> Result<Option<FremSubjectTerm>>,
    whitening: &PriorWhitening,
    z: &[f64],
    term: impl FnOnce(&[f64]) -> Result<f64>,
) -> Result<f64> {
    let mut value = term(&whitening.latent(z))?;
    // A FREM subject's observed covariates (issue #212) are data of the same subject: their
    // density given the effects is part of the target, `p(eta | y, c_O)` (issue #213). The term
    // is a function of the whitened state itself, and a FREM plan that was not bound to its
    // subject fails here by name.
    if let Some(term) = covariates(model)? {
        value += term.value(z);
    }
    if value.is_nan() {
        return Err(MantraError::Numerical(
            "conditional sampler: the observation term is not a number".into(),
        ));
    }
    Ok(value)
}

impl ConditionalChain {
    /// A chain at `z`, with the default starting scales (`2.4 / sqrt(q)` for the full-vector
    /// walk, `2.4` for a single coordinate: the Gaussian-target optimum in prior standard
    /// deviations, shrunk by adaptation where the data are more informative than the prior).
    ///
    /// `model` is the plan bound to this subject's covariates. A state that cannot be evaluated,
    /// or has no density, is an error: there is no chain to start.
    pub fn start(
        model: &ExecutableModelPlan,
        subject: &SubjectEvents,
        whitening: &PriorWhitening,
        z: Vec<f64>,
        solver: GenericOdeSolverPolicy,
    ) -> Result<Self> {
        let q = whitening.dimension();
        if z.len() != q {
            return Err(MantraError::Validation(format!(
                "conditional sampler: a state of dimension {} for {q} random effects",
                z.len()
            )));
        }
        let mut chain = Self {
            z,
            observation_nll: 0.0,
            walk_scale: 2.4 / (q.max(1) as f64).sqrt(),
            coordinate_scale: vec![2.4; q],
            counts: [KernelCounts::default(); 3],
            adapted: vec![0; q + 1],
            first_failure: None,
        };
        chain.refresh(model, subject, whitening, solver)?;
        Ok(chain)
    }

    /// Re-evaluates the state after the population parameters moved. Where Omega moved, the
    /// caller first re-expresses the state ([`Self::rebase`]).
    pub fn refresh(
        &mut self,
        model: &ExecutableModelPlan,
        subject: &SubjectEvents,
        whitening: &PriorWhitening,
        solver: GenericOdeSolverPolicy,
    ) -> Result<()> {
        let value = observation(model, subject, whitening, &self.z, solver)?;
        self.refreshed(subject, value)
    }

    /// [`Self::refresh`], with the subject's predictions at the state where they can be held.
    pub fn refresh_holding(
        &mut self,
        model: &ExecutableModelPlan,
        subject: &SubjectEvents,
        whitening: &PriorWhitening,
        solver: GenericOdeSolverPolicy,
    ) -> Result<Option<HeldPredictions>> {
        let mut held = None;
        let of_plan = ExecutableModelPlan::frem_subject_term;
        let value = observation_through(model, of_plan, whitening, &self.z, |eta| {
            held = HeldPredictions::at(model, subject, eta, solver);
            match held.as_ref().and_then(|h| h.observation_nll(model, eta)) {
                Some(value) => Ok(value),
                None => {
                    held = None;
                    crate::observation_nll_at_eta(model, subject, eta, solver)
                }
            }
        })?;
        self.refreshed(subject, value)?;
        Ok(held)
    }

    fn refreshed(&mut self, subject: &SubjectEvents, value: f64) -> Result<()> {
        if !value.is_finite() {
            return Err(MantraError::Numerical(format!(
                "conditional sampler: subject {} has no density at its chain's state",
                subject.subject.0.as_str()
            )));
        }
        self.observation_nll = value;
        Ok(())
    }

    /// The same latent vector in another prior factor's whitened coordinates: `z = L_new^-1 L_old z`.
    pub fn rebase(&mut self, from: &PriorWhitening, to: &PriorWhitening) -> Result<()> {
        self.z = to.coordinates(&from.latent(&self.z))?;
        Ok(())
    }

    /// The latent vector of the state.
    pub fn eta(&self, whitening: &PriorWhitening) -> Vec<f64> {
        whitening.latent(&self.z)
    }

    /// Takes or refuses `proposal`, whose observation term is `value`, and adapts its scale where
    /// the sweep adapts.
    fn settle(&mut self, proposal: Proposal, value: Result<f64>, settings: &SweepSettings) {
        let Proposal {
            kernel,
            coordinate,
            candidate,
            prior_log_ratio,
            uniform,
        } = proposal;
        let accepted = self.decide(kernel, candidate, prior_log_ratio, uniform, value);
        let (scale, adapted) = match (kernel, settings.adapt) {
            (1, true) => (&mut self.walk_scale, &mut self.adapted[0]),
            (2, true) => (
                &mut self.coordinate_scale[coordinate],
                &mut self.adapted[coordinate + 1],
            ),
            _ => return,
        };
        adapt_scale(scale, adapted, accepted, settings.acceptance_target);
    }

    fn decide(
        &mut self,
        kernel: usize,
        candidate: Vec<f64>,
        prior_log_ratio: f64,
        uniform: f64,
        value: Result<f64>,
    ) -> bool {
        self.counts[kernel].proposed += 1;
        let value = match value {
            Ok(value) => value,
            Err(error) => {
                self.counts[kernel].failed += 1;
                if self.first_failure.is_none() {
                    self.first_failure = Some(error.to_string());
                }
                return false;
            }
        };
        if value == f64::INFINITY {
            self.counts[kernel].zero_density += 1;
            return false;
        }
        let log_ratio = self.observation_nll - value + prior_log_ratio;
        // `ln u < log_ratio`, with a zero-density candidate (`value = inf`) never accepted.
        if value.is_finite() && math::ln(uniform) < log_ratio {
            self.z = candidate;
            self.observation_nll = value;
            self.counts[kernel].accepted += 1;
            true
        } else {
            false
        }
    }

    /// One sweep. `model` is the plan bound to this subject's covariates.
    pub fn sweep(
        &mut self,
        model: &ExecutableModelPlan,
        subject: &SubjectEvents,
        whitening: &PriorWhitening,
        key: SweepKey<'_>,
        settings: &SweepSettings,
        solver: GenericOdeSolverPolicy,
    ) {
        self.sweep_evaluating(model, subject, whitening, key, settings, solver, true);
    }

    /// [`Self::sweep`], its observation terms through the subject's value program
    /// (`in_program`) or each through the per-subject function: the same sweep either way,
    /// which `a_sweep_through_the_value_program_is_the_sweep_through_the_function` holds.
    #[allow(clippy::too_many_arguments)]
    fn sweep_evaluating(
        &mut self,
        model: &ExecutableModelPlan,
        subject: &SubjectEvents,
        whitening: &PriorWhitening,
        key: SweepKey<'_>,
        settings: &SweepSettings,
        solver: GenericOdeSolverPolicy,
        in_program: bool,
    ) {
        // A sweep evaluates one subject at several latent vectors: through its value program
        // where it has one (issue #425), which is `observation_nll_at_eta` bit for bit and
        // error for error with the subject's rows and columns made once.
        // A population mixture has one per class (issue #308).
        let classes = class_plans(model, subject);
        let plans: Vec<&ExecutableModelPlan> = match &classes {
            Ok(classes) if !classes.is_empty() => classes.iter().map(|class| &class.plan).collect(),
            _ => vec![model],
        };
        let programs: Vec<_> = plans
            .iter()
            .map(|plan| {
                std::cell::RefCell::new(crate::kernel_program::SubjectValue::of_bound_plan(
                    plan, subject, solver,
                ))
            })
            .collect();
        let of_plan = |k: usize, eta: &[f64]| {
            if in_program {
                programs[k].borrow_mut().observation_nll(eta)
            } else {
                crate::observation_nll_at_eta(plans[k], subject, eta, solver)
            }
        };
        let evaluate = |z: &[f64]| -> Result<f64> {
            target_term(model, subject, whitening, z, settings, solver, |eta| {
                let classes = classes.as_ref().map_err(Clone::clone)?;
                if classes.is_empty() {
                    return of_plan(0, eta);
                }
                let terms = class_log_terms_through(classes, z, eta, |k| of_plan(k, eta))?;
                Ok(-math::log_sum_exp(&terms))
            })
        };
        let mut proposals = Proposals::new(subject, key, settings, self.z.len());
        loop {
            let ready = proposals.ready(self);
            if ready.is_empty() {
                return;
            }
            for proposal in ready {
                let value = evaluate(&proposal.candidate);
                self.settle(proposal, value, settings);
            }
        }
    }
}

/// [`observation_through`] as a sweep under `settings` reads it.
fn target_term(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    whitening: &PriorWhitening,
    z: &[f64],
    settings: &SweepSettings,
    solver: GenericOdeSolverPolicy,
    term: impl FnOnce(&[f64]) -> Result<f64>,
) -> Result<f64> {
    match observation_through(model, shared_covariate_term, whitening, z, term) {
        Err(error)
            if settings.zero_variance_is_zero_density
                && crate::zero_variance::is_zero_density(
                    model,
                    subject,
                    &whitening.latent(z),
                    solver,
                    &error,
                ) =>
        {
            Ok(f64::INFINITY)
        }
        other => other,
    }
}

/// A chain's whole data term at `z` under `model`, the plan bound to the subject: its records'
/// over the classes it can be of, and a FREM subject's observed covariates'. A state of zero
/// density is infinite, as in a posterior sampler's sweep.
pub fn data_term(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    whitening: &PriorWhitening,
    z: &[f64],
    solver: GenericOdeSolverPolicy,
) -> Result<f64> {
    let settings = SweepSettings {
        zero_variance_is_zero_density: true,
        ..SweepSettings::default()
    };
    target_term(model, subject, whitening, z, &settings, solver, |eta| {
        subject_observation_nll(model, subject, z, eta, solver)
    })
}

/// One proposal of a sweep.
struct Proposal {
    kernel: usize,
    /// The coordinate a `coordinate_walk` moves; 0 for the other kernels.
    coordinate: usize,
    candidate: Vec<f64>,
    /// The prior's part of the log acceptance ratio: `0.5 (|z|^2 - |z'|^2)` for a walk, zero for a
    /// proposal from the prior.
    prior_log_ratio: f64,
    uniform: f64,
}

/// What a sweep of one chain has still to propose, on the sweep's own streams.
struct Proposals<'a> {
    subject: &'a str,
    key: SweepKey<'a>,
    counts: [usize; KERNELS.len()],
    dimension: usize,
    kernel: usize,
    made: usize,
    rng: KeyedRng,
}

impl<'a> Proposals<'a> {
    fn new(
        subject: &'a SubjectEvents,
        key: SweepKey<'a>,
        settings: &SweepSettings,
        dimension: usize,
    ) -> Self {
        let subject = subject.subject.0.as_str();
        Self {
            subject,
            key,
            counts: [
                settings.prior_independence,
                settings.random_walk,
                settings.coordinate_walk * dimension,
            ],
            dimension,
            kernel: 0,
            made: 0,
            rng: Self::stream(subject, key, 0),
        }
    }

    fn stream(subject: &str, key: SweepKey<'_>, kernel: usize) -> KeyedRng {
        KeyedRng::new(
            key.seed,
            Some(key.run),
            key.iteration,
            subject,
            &format!(
                "conditional_sampler/chain/{}/{}",
                key.chain, KERNELS[kernel]
            ),
        )
    }

    /// The next proposals of `chain` that do not depend on one another's outcome, to be settled in
    /// this order before more are asked for: every proposal of `prior_independence`, which reads
    /// no state, and otherwise one. None where the sweep is over.
    fn ready(&mut self, chain: &ConditionalChain) -> Vec<Proposal> {
        while self.made == self.counts[self.kernel] {
            if self.kernel + 1 == KERNELS.len() {
                return Vec::new();
            }
            self.kernel += 1;
            self.made = 0;
            self.rng = Self::stream(self.subject, self.key, self.kernel);
        }
        let count = match self.kernel {
            0 => self.counts[0],
            _ => 1,
        };
        (0..count).map(|_| self.next(chain)).collect()
    }

    fn next(&mut self, chain: &ConditionalChain) -> Proposal {
        let q = self.dimension;
        let z = &chain.z;
        let norm2 = |z: &[f64]| z.iter().map(|v| v * v).sum::<f64>();
        let mut coordinate = 0;
        let (candidate, uniform, prior_log_ratio) = match self.kernel {
            0 => {
                let candidate = self.rng.sample_standard_normal_vector(q);
                (candidate, self.rng.sample_uniform(), 0.0)
            }
            1 => {
                let step = self.rng.sample_standard_normal_vector(q);
                let uniform = self.rng.sample_uniform();
                let moved = z.iter().zip(&step);
                let candidate: Vec<f64> = moved.map(|(z, xi)| z + chain.walk_scale * xi).collect();
                let prior = 0.5 * (norm2(z) - norm2(&candidate));
                (candidate, uniform, prior)
            }
            _ => {
                let j = self.made % q;
                coordinate = j;
                let xi = self.rng.sample_standard_normal();
                let uniform = self.rng.sample_uniform();
                let mut candidate = z.clone();
                candidate[j] += chain.coordinate_scale[j] * xi;
                let prior = 0.5 * (z[j] * z[j] - candidate[j] * candidate[j]);
                (candidate, uniform, prior)
            }
        };
        self.made += 1;
        Proposal {
            kernel: self.kernel,
            coordinate,
            candidate,
            prior_log_ratio,
            uniform,
        }
    }
}

/// One chain of [`sweep_together`], with its subject.
pub struct ChainOfSubject<'a> {
    /// The plan bound to the subject's covariates.
    pub model: &'a ExecutableModelPlan,
    pub subject: &'a SubjectEvents,
    /// The factor of the plan's Omega the chain's state is written in.
    pub whitening: &'a PriorWhitening,
    pub key: SweepKey<'a>,
    pub chain: &'a mut ConditionalChain,
}

/// [`ConditionalChain::refresh`] of every chain, evaluated together as [`sweep_together`] evaluates
/// proposals: each chain's own outcome, in order.
pub fn refresh_together(
    chains: &mut [ChainOfSubject<'_>],
    solver: GenericOdeSolverPolicy,
) -> Result<Vec<Result<()>>> {
    let subjects: Vec<_> = chains.iter().map(|one| (one.model, one.subject)).collect();
    let items: Vec<usize> = (0..chains.len()).collect();
    let axis = mantra_exec::Axis::Point;
    let refreshed = {
        let states: Vec<_> = chains
            .iter()
            .map(|one| (&*one.chain, one.whitening))
            .collect();
        crate::ode_batch::batched_terms(axis, &solver, &subjects, &items, |item| {
            let (model, subject) = subjects[item];
            let (chain, whitening) = states[item];
            let mut chain = chain.clone();
            chain
                .refresh(model, subject, whitening, solver)
                .map(|()| chain.observation_nll)
        })?
    };
    let taken = chains.iter_mut().zip(refreshed);
    Ok(taken
        .map(|(one, value)| value.map(|value| one.chain.observation_nll = value))
        .collect())
}

/// One sweep of every chain, bit for bit [`ConditionalChain::sweep`] of each under its own key: the
/// chains' proposals are evaluated together, as [`crate::ode_batch::batched`] evaluates them, by the
/// back end of the run where one is installed. `Err` where that back end has no form of the plan;
/// a proposal that fails is its chain's, as ever.
pub fn sweep_together(
    chains: &mut [ChainOfSubject<'_>],
    settings: &SweepSettings,
    solver: GenericOdeSolverPolicy,
) -> Result<()> {
    let subjects: Vec<_> = chains.iter().map(|one| (one.model, one.subject)).collect();
    let whitenings: Vec<_> = chains.iter().map(|one| one.whitening).collect();
    let mut sweeps: Vec<Proposals<'_>> = chains
        .iter()
        .map(|one| Proposals::new(one.subject, one.key, settings, one.chain.z.len()))
        .collect();
    loop {
        let mut ready = Vec::new();
        for (at, (one, sweep)) in chains.iter().zip(&mut sweeps).enumerate() {
            let proposals = sweep.ready(one.chain);
            ready.extend(proposals.into_iter().map(|proposal| (at, proposal)));
        }
        if ready.is_empty() {
            return Ok(());
        }
        let items: Vec<usize> = ready.iter().map(|(at, _)| *at).collect();
        let axis = mantra_exec::Axis::Point;
        let terms = crate::ode_batch::batched_terms(axis, &solver, &subjects, &items, |item| {
            let (model, subject) = subjects[items[item]];
            let (whitening, z) = (whitenings[items[item]], &ready[item].1.candidate);
            target_term(model, subject, whitening, z, settings, solver, |eta| {
                subject_observation_nll(model, subject, z, eta, solver)
            })
        })?;
        for ((at, proposal), term) in ready.into_iter().zip(terms) {
            chains[at].chain.settle(proposal, term, settings);
        }
    }
}

/// One Robbins-Monro move of a random walk's log scale toward the acceptance rate `target`, with
/// gain `1 / sqrt(n)` over the proposals this scale was adapted on (`adapted`, counted here). The
/// conditional chains' walks and the posterior samplers' population walks (issue #304) adapt by it.
pub fn adapt_scale(scale: &mut f64, adapted: &mut usize, accepted: bool, target: f64) {
    *adapted += 1;
    let gain = 1.0 / (*adapted as f64).sqrt();
    let move_by = if accepted { 1.0 - target } else { -target };
    *scale *= math::exp(gain * move_by);
}

/// The whitening of a single-level plan's subject prior.
pub fn subject_whitening(model: &ExecutableModelPlan) -> Result<PriorWhitening> {
    PriorWhitening::single(model.omega_lower()?.to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_scale_moves_up_on_acceptance_and_down_on_rejection() {
        let (mut scale, mut adapted) = (1.0, 0);
        adapt_scale(&mut scale, &mut adapted, true, 0.4);
        assert!(scale > 1.0);
        let (mut scale, mut adapted) = (1.0, 0);
        adapt_scale(&mut scale, &mut adapted, false, 0.4);
        assert!(scale < 1.0 && adapted == 1);
    }

    #[test]
    fn a_sweep_with_no_proposals_is_refused() {
        let settings = SweepSettings {
            prior_independence: 0,
            random_walk: 0,
            coordinate_walk: 0,
            ..SweepSettings::default()
        };
        assert!(settings.validate().is_err());
        assert!(SweepSettings {
            acceptance_target: 1.0,
            ..SweepSettings::default()
        }
        .validate()
        .is_err());
        assert!(SweepSettings::default().validate().is_ok());
    }

    /// Issue #425: a sweep whose observation terms come from the subject's value program is
    /// the sweep whose terms come from the per-subject function: every state, term, scale and
    /// count, on a subject that has a program, over adapting and kept sweeps. Fails for a
    /// program that differs from the function in a bit of any proposal's term, which moves an
    /// acceptance.
    #[test]
    fn a_sweep_through_the_value_program_is_the_sweep_through_the_function() {
        let plan = mantra_model::load_model_package(include_bytes!(
            "../../../fixtures/one_compartment_oral.model.json"
        ))
        .unwrap()
        .package
        .compile()
        .unwrap();
        let population = mantra_data::compile_event_document(
            &mantra_data::load_event_document(include_bytes!(
                "../../../fixtures/one_compartment_oral.events.json"
            ))
            .unwrap()
            .document,
        )
        .unwrap();
        let solver = GenericOdeSolverPolicy::default();
        let whitening = subject_whitening(&plan).unwrap();
        let q = whitening.dimension();
        let mut accepted = 0;
        for subject in &population.subjects {
            assert!(
                crate::kernel_program::SubjectValue::of_bound_plan(&plan, subject, solver)
                    .in_program()
            );
            let start =
                ConditionalChain::start(&plan, subject, &whitening, vec![0.0; q], solver).unwrap();
            let (mut through_program, mut through_function) = (start.clone(), start);
            for iteration in 0..60 {
                let settings = SweepSettings {
                    adapt: iteration < 20,
                    ..SweepSettings::default()
                };
                let key = SweepKey {
                    seed: 425,
                    run: "test",
                    iteration,
                    chain: 0,
                };
                through_program.sweep(&plan, subject, &whitening, key, &settings, solver);
                through_function
                    .sweep_evaluating(&plan, subject, &whitening, key, &settings, solver, false);
                assert_eq!(
                    through_program.observation_nll.to_bits(),
                    through_function.observation_nll.to_bits(),
                    "sweep {iteration}"
                );
                assert_eq!(through_program, through_function, "sweep {iteration}");
            }
            accepted += through_program
                .counts
                .iter()
                .map(|kernel| kernel.accepted)
                .sum::<usize>();
        }
        // Control: the chains moved, so the terms compared were of many states.
        assert!(accepted >= 50, "{accepted} proposals accepted");
    }

    /// Issue #480: chains swept together are the chains swept alone, over adapting and kept
    /// sweeps, with several chains a subject and subjects of different records.
    #[test]
    fn chains_swept_together_are_each_chain_swept_alone() {
        let plan = mantra_model::load_model_package(include_bytes!(
            "../../../fixtures/one_compartment_oral.model.json"
        ));
        let plan = plan.unwrap().package.compile().unwrap();
        let events = mantra_data::load_event_document(include_bytes!(
            "../../../fixtures/one_compartment_oral.events.json"
        ));
        let mut subjects = mantra_data::compile_event_document(&events.unwrap().document)
            .unwrap()
            .subjects;
        let mut shorter = subjects[0].clone();
        shorter.subject.0 = "shorter".into();
        shorter.events.pop();
        subjects.push(shorter);
        let solver = GenericOdeSolverPolicy::default();
        let whitening = subject_whitening(&plan).unwrap();
        let origin = vec![0.0; whitening.dimension()];
        let owners: Vec<(usize, usize)> = (0..subjects.len())
            .flat_map(|i| [(i, 0), (i, 1), (i, 2)])
            .collect();
        let mut alone: Vec<ConditionalChain> = owners
            .iter()
            .map(|&(i, _)| {
                ConditionalChain::start(&plan, &subjects[i], &whitening, origin.clone(), solver)
                    .unwrap()
            })
            .collect();
        let mut together = alone.clone();
        for iteration in 0..12 {
            let settings = SweepSettings {
                adapt: iteration < 6,
                ..SweepSettings::default()
            };
            let key = |chain| SweepKey {
                seed: 480,
                run: "together",
                iteration,
                chain,
            };
            for (chain, &(i, index)) in alone.iter_mut().zip(&owners) {
                chain.sweep(
                    &plan,
                    &subjects[i],
                    &whitening,
                    key(index),
                    &settings,
                    solver,
                );
            }
            let mut lanes: Vec<ChainOfSubject<'_>> = together
                .iter_mut()
                .zip(&owners)
                .map(|(chain, &(i, index))| ChainOfSubject {
                    model: &plan,
                    subject: &subjects[i],
                    whitening: &whitening,
                    key: key(index),
                    chain,
                })
                .collect();
            sweep_together(&mut lanes, &settings, solver).unwrap();
            assert_eq!(alone, together, "sweep {iteration}");
        }
        // Control: chains of one subject went different ways.
        assert_ne!(alone[0].z, alone[1].z);
    }
}
