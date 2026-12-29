//! An importance-sampling estimate of one subject's marginal likelihood
//! `L_i = int p(y_i | eta) p(eta) d eta` (issue #54; the evaluation-only mode issue #304 scopes).
//!
//! In the whitened coordinates `eta = L z`, `L L^T = Omega`, the integrand is
//! `f(z) = exp(-obs(L z)) phi(z)` with `phi` the standard normal density: the observation term of
//! the conditional objective, and a prior with no parameter (issue #280). With draws `z_s` of a
//! normalized proposal `q`,
//!
//! ```text
//! w_s = f(z_s) / q(z_s),      L_hat = (1 / S) sum_s w_s
//! ```
//!
//! is unbiased for `L_i`; its logarithm, which a population objective sums, is not: `ln L_hat`
//! is biased down by about half its squared relative standard error. Both are reported.
//!
//! The proposal is centred at a declared point with a declared covariance (a caller passes the
//! conditional mode and the inverse conditional Hessian at it), as a multivariate normal or a
//! multivariate Student's t, whose heavier tails bound the weights where the integrand's tails
//! are heavier than the Gaussian approximation at the mode. Its covariance is used as given:
//! a matrix with no Cholesky factor is an error that names it, never a repaired proposal.
//!
//! A draw whose integrand is exactly zero (an infinite observation term) contributes a zero weight
//! and stays in the denominator. A draw whose evaluation fails numerically is not a known zero: it
//! is counted in `failed_draws`, its first message kept, it also stays in the denominator with no
//! weight, and the caller unqualifies an estimate that has one. Nothing is renormalized over the
//! draws that happened to succeed.
//!
//! Every draw comes from one stream keyed by `(seed, run, iteration, subject)`, so an estimate is
//! a function of its key alone: no thread count or order of evaluation reaches it. The evaluation
//! uses iteration zero; an importance-sampling EM (issue #304) keys each iterate's draws by the
//! iterate.
//!
//! The work is in two parts, so that a caller who needs the draws themselves (an EM E-step, issue
//! #304) gets the same draws the estimate is made from: a [`ProposalSampler`] draws from one
//! subject's proposal into a [`SubjectImportanceDraws`], keeping each draw's point, log weight,
//! observation term and status, and continues the same stream when asked for more, so a larger
//! sample keeps the smaller one as its prefix; [`SubjectImportanceDraws::estimate`] is the
//! summary. [`subject_importance_estimate`] is the two in one call.

use crate::prior_whitening::PriorWhitening;
use crate::rng::KeyedRng;
use crate::SubjectEvents;
use mantra_model::special::ln_gamma;
use mantra_model::{ExecutableModelPlan, GenericOdeSolverPolicy};
use mantra_types::{math, MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// The proposal's family.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ImportanceProposal {
    /// A multivariate Student's t with this many degrees of freedom (more than two, so that it
    /// has a covariance to be scaled by).
    StudentT { degrees_of_freedom: f64 },
    /// A multivariate normal.
    Normal,
}

/// How one subject's integral is sampled.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ImportanceSettings {
    pub draws: usize,
    pub proposal: ImportanceProposal,
    /// A multiplier on the proposal's scale (the Cholesky factor of the covariance it is given).
    pub proposal_scale: f64,
}

impl ImportanceSettings {
    pub fn validate(&self) -> Result<()> {
        if self.draws < 2 {
            return Err(MantraError::Validation(
                "importance sampling needs at least two draws per subject".into(),
            ));
        }
        if !(self.proposal_scale.is_finite() && self.proposal_scale > 0.0) {
            return Err(MantraError::Validation(format!(
                "importance sampling: proposal_scale must be a positive finite number, got {}",
                self.proposal_scale
            )));
        }
        if let ImportanceProposal::StudentT { degrees_of_freedom } = self.proposal {
            if !(degrees_of_freedom.is_finite() && degrees_of_freedom > 2.0) {
                return Err(MantraError::Validation(format!(
                    "importance sampling: a Student's t proposal needs more than two degrees of \
                     freedom, got {degrees_of_freedom}"
                )));
            }
        }
        Ok(())
    }
}

/// The streams of one evaluation; the subject completes the key.
#[derive(Debug, Clone, Copy)]
pub struct ImportanceKey<'a> {
    pub seed: u64,
    pub run: &'a str,
    /// The iterate the draws belong to: zero for an evaluation, the iterate of an EM (issue #304).
    pub iteration: usize,
}

/// What one draw's evaluation gave.
#[derive(Debug, Clone, PartialEq)]
pub enum DrawStatus {
    /// A finite observation term: the draw has a weight.
    Weighted,
    /// An infinite observation term: the integrand is exactly zero there.
    ZeroIntegrand,
    /// The evaluation failed numerically (an error, or a term that is not a number): the draw's
    /// weight is unknown.
    Failed,
}

/// One draw of a subject's proposal.
#[derive(Debug, Clone)]
pub struct ImportanceDraw {
    /// The draw, in the whitened coordinates.
    pub z: Vec<f64>,
    /// `ln f(z) - ln q(z)`; minus infinity for a zero-integrand or failed draw.
    pub log_weight: f64,
    /// The observation term `obs(L z)` where it was finite; infinity for a zero integrand, not a
    /// number for a failed draw.
    pub observation: f64,
    pub status: DrawStatus,
}

/// A subject's draws, in the order the stream gave them.
#[derive(Debug, Clone, Default)]
pub struct SubjectImportanceDraws {
    pub draws: Vec<ImportanceDraw>,
    pub zero_weight_draws: usize,
    pub failed_draws: usize,
    /// The first failed draw's message.
    pub first_failure: Option<String>,
}

/// One subject's estimate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SubjectImportanceEstimate {
    /// `ln L_hat`.
    pub log_likelihood: f64,
    /// The standard error of `ln L_hat` by the delta method: the weights' standard deviation over
    /// their mean, over `sqrt(draws)`. It assumes the weights have a variance, which a proposal
    /// with lighter tails than the integrand does not give.
    pub standard_error: f64,
    /// `(sum w)^2 / sum w^2`: between one and the number of draws. A small value says the
    /// estimate rests on a few draws; a large one does not show that the proposal covers the
    /// integrand.
    pub effective_sample_size: f64,
    /// The largest weight over the sum of the weights.
    pub largest_normalized_weight: f64,
    pub draws: usize,
    /// Draws whose integrand is exactly zero.
    pub zero_weight_draws: usize,
    /// Draws whose evaluation failed numerically.
    pub failed_draws: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub first_failure: Option<String>,
}

fn lower_cholesky(matrix: &[Vec<f64>]) -> Result<Vec<Vec<f64>>> {
    mantra_model::cholesky(matrix).map_err(|error| {
        MantraError::Numerical(format!(
            "importance sampling: the proposal covariance has no Cholesky factor ({error})"
        ))
    })
}

/// One subject's proposal and its stream: draws are taken from it in order, and a later call
/// continues where the last one stopped, so a sample grown by appending keeps its prefix.
#[derive(Debug, Clone)]
pub struct ProposalSampler {
    q: usize,
    centre: Vec<f64>,
    factor: Vec<Vec<f64>>,
    scale: f64,
    proposal: ImportanceProposal,
    log_proposal_constant: f64,
    rng: KeyedRng,
}

fn half_log_two_pi() -> f64 {
    0.5 * math::ln(2.0 * std::f64::consts::PI)
}

impl ProposalSampler {
    /// The proposal centred at `centre` with covariance `covariance` (the whitened coordinates of
    /// a `q`-dimensional prior), on the stream `key` completes with `subject_id`. A covariance
    /// with no Cholesky factor is an error that names it, never a repaired proposal.
    pub fn new(
        q: usize,
        centre: &[f64],
        covariance: &[Vec<f64>],
        key: ImportanceKey<'_>,
        settings: &ImportanceSettings,
        subject_id: &str,
    ) -> Result<Self> {
        settings.validate()?;
        if centre.len() != q || covariance.len() != q {
            return Err(MantraError::Validation(format!(
                "importance sampling: a proposal of dimension {} for {q} random effects",
                centre.len()
            )));
        }
        let factor = lower_cholesky(covariance)?;
        let scale = settings.proposal_scale;
        // ln |s A|, the Jacobian of `z = centre + s A t`.
        let log_jacobian: f64 =
            q as f64 * math::ln(scale) + (0..q).map(|i| math::ln(factor[i][i])).sum::<f64>();
        let log_proposal_constant = match settings.proposal {
            ImportanceProposal::Normal => -(q as f64) * half_log_two_pi(),
            ImportanceProposal::StudentT { degrees_of_freedom } => {
                ln_gamma(0.5 * (degrees_of_freedom + q as f64))
                    - ln_gamma(0.5 * degrees_of_freedom)
                    - 0.5 * q as f64 * math::ln(degrees_of_freedom * std::f64::consts::PI)
            }
        } - log_jacobian;
        let rng = KeyedRng::new(
            key.seed,
            Some(key.run),
            key.iteration,
            subject_id,
            "importance_sampling/draws",
        );
        Ok(Self {
            q,
            centre: centre.to_vec(),
            factor,
            scale,
            proposal: settings.proposal,
            log_proposal_constant,
            rng,
        })
    }

    /// The next standard draw `t` of the proposal's base distribution.
    fn next_t(&mut self) -> Vec<f64> {
        let mut t = self.rng.sample_standard_normal_vector(self.q);
        if let ImportanceProposal::StudentT { degrees_of_freedom } = self.proposal {
            // A chi-square with `nu` degrees of freedom is twice a Gamma(nu / 2).
            let chi_square = 2.0 * self.rng.sample_gamma(0.5 * degrees_of_freedom);
            let shrink = (degrees_of_freedom / chi_square).sqrt();
            for value in &mut t {
                *value *= shrink;
            }
        }
        t
    }

    /// The next draw `centre + s A t` and the proposal's log density there, with nothing
    /// evaluated: for a caller that evaluates its own integrand at the draws (the PostRe draw
    /// bank, issue #318).
    pub fn next_point(&mut self) -> (Vec<f64>, f64) {
        let t = self.next_t();
        let q = self.q;
        let point = (0..q)
            .map(|i| {
                self.centre[i] + self.scale * (0..=i).map(|j| self.factor[i][j] * t[j]).sum::<f64>()
            })
            .collect();
        let radius2: f64 = t.iter().map(|v| v * v).sum();
        (point, self.log_density_at_radius(radius2))
    }

    /// Moves the stream past `count` draws without evaluating them: what a resumed run does to
    /// reach the draw it stopped at.
    pub fn skip(&mut self, count: usize) {
        for _ in 0..count {
            self.next_t();
        }
    }

    /// The proposal's log density at a draw `z`.
    pub fn log_density(&self, z: &[f64]) -> Result<f64> {
        let q = self.q;
        if z.len() != q {
            return Err(MantraError::Validation(format!(
                "importance sampling: a point of dimension {} for {q} random effects",
                z.len()
            )));
        }
        // t = (s A)^-1 (z - centre), by forward substitution.
        let mut t = vec![0.0; q];
        for i in 0..q {
            let partial: f64 = (0..i).map(|j| self.factor[i][j] * t[j]).sum();
            t[i] = ((z[i] - self.centre[i]) / self.scale - partial) / self.factor[i][i];
        }
        let radius2: f64 = t.iter().map(|v| v * v).sum();
        Ok(self.log_density_at_radius(radius2))
    }

    fn log_density_at_radius(&self, radius2: f64) -> f64 {
        self.log_proposal_constant
            + match self.proposal {
                ImportanceProposal::Normal => -0.5 * radius2,
                ImportanceProposal::StudentT { degrees_of_freedom } => {
                    -0.5 * (degrees_of_freedom + self.q as f64)
                        * math::ln(1.0 + radius2 / degrees_of_freedom)
                }
            }
    }

    /// Takes `count` more draws, evaluates each and appends it to `into`. `model` is the plan
    /// bound to this subject's covariates; `whitening` its prior's.
    pub fn draw(
        &mut self,
        model: &ExecutableModelPlan,
        subject: &SubjectEvents,
        whitening: &PriorWhitening,
        solver: GenericOdeSolverPolicy,
        count: usize,
        into: &mut SubjectImportanceDraws,
    ) {
        // The plan and the subject are the same at every draw (issue #425).
        let mut value = crate::kernel_program::SubjectValue::new(model, subject, solver);
        let covariates = CovariateTerm::of(model);
        into.draws.reserve(count);
        for _ in 0..count {
            let (z, log_proposal) = self.next_point();
            let observation = value
                .observation_nll(&whitening.latent(&z))
                .and_then(|value| covariates.added_to(value, &z));
            into.record(z, log_proposal, observation);
        }
    }
}

/// A bound subject's FREM covariate term (issue #212): its observed covariates are data beside its
/// records, so their density given the effects is part of the integrand. Nothing on a plan
/// without FREM; a FREM plan not bound to its subject fails every draw by name.
struct CovariateTerm(std::result::Result<Option<mantra_model::frem::FremSubjectTerm>, String>);

impl CovariateTerm {
    fn of(model: &ExecutableModelPlan) -> Self {
        Self(model.frem_subject_term().map_err(|e| e.to_string()))
    }

    fn added_to(&self, observation: f64, z: &[f64]) -> Result<f64> {
        match &self.0 {
            Ok(None) => Ok(observation),
            Ok(Some(term)) => Ok(observation + term.value(z)),
            Err(message) => Err(MantraError::Validation(message.clone())),
        }
    }
}

/// Takes `count` more draws of every sampler, each subject's under the plan beside it, and
/// appends them to its own of `into`: [`ProposalSampler::draw`] of each, whose bits these are at
/// every thread count and at a batch back end alike.
pub fn draw_subjects(
    subjects: &[(&ExecutableModelPlan, &SubjectEvents)],
    whitening: &PriorWhitening,
    solver: GenericOdeSolverPolicy,
    count: usize,
    samples: &mut [(ProposalSampler, SubjectImportanceDraws)],
) -> Result<()> {
    if !crate::ode_batch::is_installed() {
        let indices: Vec<usize> = (0..samples.len()).collect();
        let drawn = mantra_exec::map(mantra_exec::Axis::Subject, &indices, |&i| {
            let (mut sampler, mut draws) = samples[i].clone();
            let (model, subject) = subjects[i];
            sampler.draw(model, subject, whitening, solver, count, &mut draws);
            (sampler, draws)
        });
        samples.clone_from_slice(&drawn);
        return Ok(());
    }
    let (mut samplers, mut drawn): (Vec<_>, Vec<_>) = samples
        .iter_mut()
        .map(|(sampler, draws)| (sampler, draws))
        .unzip();
    let sampler_of: Vec<usize> = (0..subjects.len()).collect();
    let covariates: Vec<CovariateTerm> = subjects
        .iter()
        .map(|(model, _)| CovariateTerm::of(model))
        .collect();
    draws_together(
        subjects,
        &sampler_of,
        &mut samplers,
        solver,
        count,
        |lane, z| {
            let (model, subject) = subjects[lane];
            crate::observation_nll_at_eta(model, subject, &whitening.latent(z), solver)
                .and_then(|value| covariates[lane].added_to(value, z))
        },
        |lane, z, log_proposal, observation| drawn[lane].record(z, log_proposal, observation),
    )
}

/// The draws a batch of [`draws_together`] evaluates together, over all lanes.
pub const ITEMS_AT_ONCE: usize = 1 << 17;

/// `count` draws of every lane, in lane order, evaluated in batches at the installed back end
/// (`crate::ode_batch`). A lane is a subject under a plan with its covariates bound, and takes its
/// points from `samplers[sampler_of[lane]]`: lanes of one sampler take them one lane after
/// another, as one thread would. `evaluate` reads a point on any thread; `record` takes each point,
/// its proposal's log density and its reading on the calling thread, in order. A failed draw is its
/// reading. An error is the back end's refusal of the model.
pub fn draws_together<O: Send>(
    lanes: &[(&ExecutableModelPlan, &SubjectEvents)],
    sampler_of: &[usize],
    samplers: &mut [&mut ProposalSampler],
    solver: GenericOdeSolverPolicy,
    count: usize,
    evaluate: impl Fn(usize, &[f64]) -> O + Sync + Send,
    mut record: impl FnMut(usize, Vec<f64>, f64, O),
) -> Result<()> {
    let total = lanes.len() * count;
    let mut first = 0;
    while first < total {
        let end = total.min(first + ITEMS_AT_ONCE);
        let mut split = mantra_exec::split::Lap::start();
        let points: Vec<(Vec<f64>, f64)> = (first..end)
            .map(|item| samplers[sampler_of[item / count]].next_point())
            .collect();
        // Only the lanes of this batch, whose schedules it holds.
        let from = first / count;
        let of_batch = &lanes[from..=(end - 1) / count];
        let items: Vec<usize> = (first..end).map(|item| item / count - from).collect();
        split.end("draws: points");
        let found = crate::ode_batch::batched_terms(
            mantra_exec::Axis::Draw,
            &solver,
            of_batch,
            &items,
            |item| evaluate(from + items[item], &points[item].0),
        )?;
        split.end("draws: batch");
        for ((item, (point, log_proposal)), found) in (first..).zip(points).zip(found) {
            record(item / count, point, log_proposal, found);
        }
        split.end("draws: record");
        first = end;
    }
    Ok(())
}

impl SubjectImportanceDraws {
    /// Appends the draw `z`, of log density `log_proposal` under its proposal, by what its
    /// observation term came to.
    fn record(&mut self, z: Vec<f64>, log_proposal: f64, observation: Result<f64>) {
        let (log_weight, observation, status) = match observation {
            Ok(observation) if observation.is_nan() => {
                self.failed_draws += 1;
                self.first_failure
                    .get_or_insert_with(|| "the observation term is not a number".to_string());
                (f64::NEG_INFINITY, f64::NAN, DrawStatus::Failed)
            }
            Ok(observation) if observation == f64::INFINITY => {
                self.zero_weight_draws += 1;
                (f64::NEG_INFINITY, observation, DrawStatus::ZeroIntegrand)
            }
            Ok(observation) => {
                let log_integrand = -observation
                    - 0.5 * z.iter().map(|v| v * v).sum::<f64>()
                    - z.len() as f64 * half_log_two_pi();
                (
                    log_integrand - log_proposal,
                    observation,
                    DrawStatus::Weighted,
                )
            }
            Err(error) => {
                self.failed_draws += 1;
                self.first_failure.get_or_insert_with(|| error.to_string());
                (f64::NEG_INFINITY, f64::NAN, DrawStatus::Failed)
            }
        };
        self.draws.push(ImportanceDraw {
            z,
            log_weight,
            observation,
            status,
        });
    }

    /// The largest log weight; minus infinity where no draw has a weight.
    pub fn largest_log_weight(&self) -> f64 {
        self.draws
            .iter()
            .map(|draw| draw.log_weight)
            .fold(f64::NEG_INFINITY, f64::max)
    }

    /// The draws' weights over their sum, every draw in its place (a zero-integrand or failed draw
    /// takes zero), or `None` where no draw has a weight.
    pub fn normalized_weights(&self) -> Option<Vec<f64>> {
        let largest = self.largest_log_weight();
        if largest == f64::NEG_INFINITY {
            return None;
        }
        let relative: Vec<f64> = self
            .draws
            .iter()
            .map(|draw| math::exp(draw.log_weight - largest))
            .collect();
        let sum: f64 = relative.iter().sum();
        Some(relative.iter().map(|w| w / sum).collect())
    }

    /// The estimate these draws give (see the module doc). An estimate with every weight zero has
    /// no logarithm and is an error that names `subject_id` and says so.
    pub fn estimate(&self, subject_id: &str) -> Result<SubjectImportanceEstimate> {
        let (zero_weight_draws, failed_draws) = (self.zero_weight_draws, self.failed_draws);
        if self.draws.len() < 2 {
            return Err(MantraError::Validation(
                "importance sampling needs at least two draws per subject".into(),
            ));
        }
        let largest = self.largest_log_weight();
        if largest == f64::NEG_INFINITY {
            return Err(MantraError::Numerical(format!(
                "importance sampling: every one of subject {subject_id}'s {} draws has no weight \
                 ({zero_weight_draws} with a zero integrand, {failed_draws} failed{})",
                self.draws.len(),
                self.first_failure
                    .as_ref()
                    .map(|message| format!(": {message}"))
                    .unwrap_or_default()
            )));
        }
        // Weights relative to the largest: sums that neither overflow nor lose the small ones.
        let relative: Vec<f64> = self
            .draws
            .iter()
            .map(|draw| math::exp(draw.log_weight - largest))
            .collect();
        let draws = self.draws.len() as f64;
        let sum: f64 = relative.iter().sum();
        let sum_of_squares: f64 = relative.iter().map(|w| w * w).sum();
        let mean = sum / draws;
        let variance = relative.iter().map(|w| (w - mean).powi(2)).sum::<f64>() / (draws - 1.0);
        Ok(SubjectImportanceEstimate {
            log_likelihood: largest + math::ln(mean),
            standard_error: (variance / draws).sqrt() / mean,
            effective_sample_size: sum * sum / sum_of_squares,
            largest_normalized_weight: 1.0 / sum,
            draws: self.draws.len(),
            zero_weight_draws,
            failed_draws,
            first_failure: self.first_failure.clone(),
        })
    }
}

/// The importance-sampling estimate of one subject's marginal likelihood (see the module doc).
///
/// `model` is the plan bound to this subject's covariates; `centre` and `covariance` are the
/// proposal's, in the whitened coordinates of `whitening`. An estimate with every weight zero has
/// no logarithm and is an error that says so.
#[allow(clippy::too_many_arguments)]
pub fn subject_importance_estimate(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    whitening: &PriorWhitening,
    centre: &[f64],
    covariance: &[Vec<f64>],
    key: ImportanceKey<'_>,
    settings: &ImportanceSettings,
    solver: GenericOdeSolverPolicy,
) -> Result<SubjectImportanceEstimate> {
    let id = subject.subject.0.as_str();
    let mut sampler =
        ProposalSampler::new(whitening.dimension(), centre, covariance, key, settings, id)?;
    let mut draws = SubjectImportanceDraws::default();
    sampler.draw(
        model,
        subject,
        whitening,
        solver,
        settings.draws,
        &mut draws,
    );
    draws.estimate(id)
}

/// The generalized Pareto shape `k` of a set of importance weights' right tail (issue #304), the
/// diagnostic of Vehtari, Simpson, Gelman, Yao and Gabry (2024): how heavy the weights' tail is,
/// so how far the weights' variance, which the standard error assumes, can be trusted. Read
/// against [`pareto_k_threshold`]; never used to smooth the weights.
///
/// The tail is the `M` largest weights, `M = floor(3 sqrt(S))` above 225 draws and `floor(S / 5)`
/// at or below, as R `posterior` 1.7.0's `pareto_khat` takes it for independent draws
/// (`r_eff = 1`), and their exceedances over the next largest are fitted by Zhang and Stephens'
/// (2009) profile-posterior estimator with the weakly informative adjustment toward 0.5 that
/// `gpdfit` applies. A zero weight (`-inf`) is the smallest there is and never in the tail; R
/// `posterior` refuses any infinite log weight instead. `None` where the tail has fewer than five
/// draws, is no smaller than the sample, or is constant.
pub fn pareto_k_hat(log_weights: &[f64]) -> Option<f64> {
    let s = log_weights.len();
    let tail = if s > 225 {
        (3.0 * (s as f64).sqrt()).floor() as usize
    } else {
        s / 5
    };
    let tail = tail.max(5);
    if tail >= s || log_weights.iter().any(|w| w.is_nan()) {
        return None;
    }
    let mut sorted: Vec<f64> = log_weights.to_vec();
    sorted.sort_by(f64::total_cmp);
    let largest = sorted[s - 1];
    if !largest.is_finite() {
        return None;
    }
    let draws_tail = &sorted[s - tail..];
    if draws_tail.iter().all(|w| *w == draws_tail[0]) {
        return None;
    }
    let mut cutoff = sorted[s - tail - 1];
    if cutoff == draws_tail[0] {
        cutoff -= f64::EPSILON;
    }
    let exp = |lw: f64| mantra_types::math::exp(lw - largest);
    let cutoff = exp(cutoff);
    let x: Vec<f64> = draws_tail.iter().map(|&lw| exp(lw) - cutoff).collect();
    generalized_pareto_shape(&x)
}

/// Zhang and Stephens' estimate of a generalized Pareto shape from sorted exceedances, with the
/// weakly informative adjustment `(k N + 5) / (N + 10)`.
fn generalized_pareto_shape(x: &[f64]) -> Option<f64> {
    use mantra_types::math;
    let n = x.len();
    let prior = 3.0;
    let m = 30 + (n as f64).sqrt().floor() as usize;
    let xstar = x[(n as f64 / 4.0 + 0.5).floor() as usize - 1];
    if xstar <= x[0] {
        return None;
    }
    let theta: Vec<f64> = (1..=m)
        .map(|j| 1.0 / x[n - 1] + (1.0 - (m as f64 / (j as f64 - 0.5)).sqrt()) / prior / xstar)
        .collect();
    let log_likelihood: Vec<f64> = theta
        .iter()
        .map(|&t| {
            let k = x.iter().map(|&v| math::ln_1p(-t * v)).sum::<f64>() / n as f64;
            n as f64 * (math::ln(-t / k) - k - 1.0)
        })
        .collect();
    let largest = log_likelihood
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let weights: Vec<f64> = log_likelihood
        .iter()
        .map(|l| math::exp(l - largest))
        .collect();
    let total: f64 = weights.iter().sum();
    let theta_hat: f64 = theta.iter().zip(&weights).map(|(t, w)| t * w).sum::<f64>() / total;
    let k = x.iter().map(|&v| math::ln_1p(-theta_hat * v)).sum::<f64>() / n as f64;
    let k = (k * n as f64 + 0.5 * 10.0) / (n as f64 + 10.0);
    Some(if k.is_nan() { f64::INFINITY } else { k })
}

/// The sample-size-dependent threshold `min(1 - 1 / log10 S, 0.7)` above which a Pareto `k` says
/// the importance-sampling estimate is unreliable (Vehtari et al. 2024).
pub fn pareto_k_threshold(draws: usize) -> f64 {
    (1.0 - 1.0 / mantra_types::math::log10(draws as f64)).min(0.7)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Log weights at the quantiles `(i - 0.5) / S` of a Pareto distribution of shape `1 / k`.
    fn pareto_quantiles(s: usize, k: f64) -> Vec<f64> {
        (1..=s)
            .map(|i| -k * math::ln_1p(-(i as f64 - 0.5) / s as f64))
            .collect()
    }

    #[test]
    fn the_pareto_k_is_r_posteriors() {
        // Reference values from R posterior 1.7.0,
        // `pareto_khat(lw, are_log_weights = TRUE, r_eff = 1)` on the same vectors.
        for (s, k, reference) in [
            (100, 0.5, 0.4919600201988478),
            (100, 0.9, 0.7205967434897377),
            (1000, 0.5, 0.496630175163633),
            (1000, 0.9, 0.8432186317355668),
        ] {
            let got = pareto_k_hat(&pareto_quantiles(s, k)).unwrap();
            assert!(
                (got - reference).abs() < 1e-12,
                "S = {s}, k = {k}: {got} against {reference}"
            );
        }
        // A zero weight is below the tail and changes nothing; a reversed order changes nothing.
        let mut weights = pareto_quantiles(1000, 0.5);
        weights.reverse();
        // The smallest weight, now the last, becomes a zero.
        weights[999] = f64::NEG_INFINITY;
        let k = pareto_k_hat(&weights).unwrap();
        assert!((k - 0.496630175163633).abs() < 1e-12);
        // Too few draws, a constant tail or a weight that is not a number has no estimate.
        assert!(pareto_k_hat(&[0.0; 5]).is_none());
        assert!(pareto_k_hat(&[0.0; 100]).is_none());
        let mut nan = pareto_quantiles(100, 0.5);
        nan[3] = f64::NAN;
        assert!(pareto_k_hat(&nan).is_none());
        assert!((pareto_k_threshold(1000) - 2.0 / 3.0).abs() < 1e-15);
        assert_eq!(pareto_k_threshold(1_000_000), 0.7);
    }

    #[test]
    fn the_settings_are_validated() {
        let settings = ImportanceSettings {
            draws: 100,
            proposal: ImportanceProposal::StudentT {
                degrees_of_freedom: 4.0,
            },
            proposal_scale: 1.0,
        };
        assert!(settings.validate().is_ok());
        assert!(ImportanceSettings {
            draws: 1,
            ..settings
        }
        .validate()
        .is_err());
        assert!(ImportanceSettings {
            proposal_scale: 0.0,
            ..settings
        }
        .validate()
        .is_err());
        assert!(ImportanceSettings {
            proposal: ImportanceProposal::StudentT {
                degrees_of_freedom: 2.0
            },
            ..settings
        }
        .validate()
        .is_err());
        assert!(lower_cholesky(&[vec![1.0, 2.0], vec![2.0, 1.0]]).is_err());
    }
}
