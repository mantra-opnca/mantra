//! The predictive density of subjects a fit never saw (issue #379,
//! `docs/bayesian-covariate-search.md`, "Held-out predictive density"): for each held-out subject
//!
//! ```text
//! lpd_i = ln (1/S) sum_s p(y_i | theta_s),   p(y_i | theta) = int p(y_i | eta) N(eta; 0, Omega) d eta,
//! ```
//!
//! over the parameter draws `theta_s` of a posterior sample, or at the one point of a point
//! estimate (`S = 1`), so that Bayesian and point-estimate methods are scored on one scale. It is
//! Pourzanjani and Davis's (2026) equation 2 with each subject's random effects drawn from an
//! importance proposal instead of the prior: one Student's t (or normal) per subject, in the
//! effects' own coordinates, at the subject's conditional mode under the reference parameters (a
//! sample's mean chart coordinates, or the point itself) with the conditional covariance the
//! Laplace term's own factor gives there. With `eta_sm ~ q_i`,
//!
//! ```text
//! exp(lpd_i) ~= (1 / (S M)) sum_s sum_m p(y_i | eta_sm, theta_s) N(eta_sm; 0, Omega_s) / q_i(eta_sm),
//! ```
//!
//! which is unbiased for the average over the draws whatever the proposal is. The Laplace
//! evaluation places the proposals and enters nothing else. A subject with no conditional mode at
//! the reference takes the reference prior as its proposal, and says so.
//!
//! A draw whose integrand is zero stays in the denominator with zero weight; a draw whose
//! evaluation failed does too, is counted, and unqualifies the report. The standard error is the
//! delta method over the weights as if independent: a sample's parameter draws are
//! autocorrelated, so it is a lower bound there, stated in the report. Every stream is keyed by
//! `(seed, subject)`, the subjects run through `mantra_exec`, and the report is the same bits at
//! any thread count.
//!
//! It is never a marginal fit objective, and nothing fits it.

use crate::geometric_uncertainty::{apply_coordinates_of, coordinates_of};
use mantra_data::SegmentedPopulation;
use mantra_engine::conditional_sampler::subject_whitening;
use mantra_engine::importance_sampling::{
    draws_together, pareto_k_hat, pareto_k_threshold, ImportanceKey, ImportanceProposal,
    ImportanceSettings, ProposalSampler, ITEMS_AT_ONCE,
};
use mantra_engine::prior_whitening::PriorWhitening;
use mantra_exec::reduce::Accumulator;
use mantra_exec::Axis;
use mantra_model::{ExecutableModelPlan, RuntimePolicy};
use mantra_types::{math, MantraError, Result, SubjectId};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::sync::Mutex;

/// The schema id of a held-out density report.
pub const HELD_OUT_DENSITY_SCHEMA: &str = "mantra.held-out-density/v1alpha1";
/// The schema id of its request.
pub const HELD_OUT_DENSITY_REQUEST_SCHEMA: &str = "mantra.held-out-density-request/v1alpha1";
/// The estimand over a posterior sample's draws.
pub const POSTERIOR_PREDICTIVE_HELD_OUT_DENSITY: &str = "PosteriorPredictiveHeldOutDensity";
/// The estimand at one point.
pub const PLUG_IN_HELD_OUT_DENSITY: &str = "PlugInHeldOutDensity";

const WHAT: &str = "the held-out predictive density (issue #379)";
const STREAM_RUN: &str = "held-out-density/v1";

/// How the density is sampled.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct HeldOutDensityRequest {
    /// Always [`HELD_OUT_DENSITY_REQUEST_SCHEMA`].
    pub schema_version: String,
    pub seed: u64,
    /// Every `thin`-th retained draw of a posterior sample is read, from each chain's first.
    #[serde(default = "one")]
    pub thin: usize,
    /// Random-effect draws per parameter draw (per subject).
    pub effect_draws: usize,
    pub proposal: ImportanceProposal,
    /// A multiplier on the proposal's scale.
    #[serde(default = "unit")]
    pub proposal_scale: f64,
    /// The least effective sample size a subject's weights may have for the report to be
    /// qualified.
    pub minimum_effective_sample_size: f64,
}

fn one() -> usize {
    1
}

fn unit() -> f64 {
    1.0
}

impl HeldOutDensityRequest {
    pub fn validate(&self) -> Result<()> {
        let refuse = |message: String| Err(MantraError::Validation(format!("{WHAT}: {message}")));
        if self.schema_version != HELD_OUT_DENSITY_REQUEST_SCHEMA {
            return refuse(format!(
                "the request's schema_version is `{}`, not `{HELD_OUT_DENSITY_REQUEST_SCHEMA}`",
                self.schema_version
            ));
        }
        if self.thin == 0 || self.effect_draws == 0 {
            return refuse("`thin` and `effect_draws` are at least one".into());
        }
        if !(self.minimum_effective_sample_size.is_finite()
            && self.minimum_effective_sample_size >= 0.0)
        {
            return refuse(format!(
                "minimum_effective_sample_size is nonnegative, not {}",
                self.minimum_effective_sample_size
            ));
        }
        self.settings().validate()
    }

    fn settings(&self) -> ImportanceSettings {
        ImportanceSettings {
            // The sampler's own floor; this module counts its draws itself.
            draws: 2,
            proposal: self.proposal,
            proposal_scale: self.proposal_scale,
        }
    }
}

/// The parameters the density is averaged over.
#[derive(Debug, Clone, Copy)]
pub enum HeldOutParameters<'a> {
    /// The plan's own point: a point estimate's plug-in density.
    Point,
    /// A posterior sample's retained draws, each the population chart coordinates in the plan's
    /// theta order (`PosteriorDraw::population`), before thinning.
    Draws(&'a [Vec<f64>]),
}

/// Where a subject's proposal was placed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ProposalPlacement {
    /// The conditional mode and covariance at the reference parameters.
    ConditionalMode,
    /// The reference parameters' prior: the subject had no conditional mode there.
    Prior,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct HeldOutSubject {
    pub subject: SubjectId,
    /// The observations scored.
    pub observations: usize,
    /// `ln` of the estimated predictive density of the subject's records.
    pub log_predictive_density: f64,
    /// The delta-method standard error of `log_predictive_density` over the weights, as if
    /// independent.
    pub standard_error: f64,
    pub effective_sample_size: f64,
    /// Pareto `k` of the weights' tail, where it has one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pareto_k: Option<f64>,
    pub placement: ProposalPlacement,
    pub draws: usize,
    pub zero_weight_draws: usize,
    pub failed_draws: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub first_failure: Option<String>,
}

/// A subject the density could not be estimated for: kept, named, never dropped from the count.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct HeldOutFailure {
    pub subject: SubjectId,
    pub message: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct HeldOutDensityReport {
    /// Always [`HELD_OUT_DENSITY_SCHEMA`].
    pub schema_version: String,
    /// [`POSTERIOR_PREDICTIVE_HELD_OUT_DENSITY`] or [`PLUG_IN_HELD_OUT_DENSITY`].
    pub estimand: String,
    pub request: HeldOutDensityRequest,
    /// The parameter draws read (one for a point).
    pub parameter_draws: usize,
    pub total_subjects: usize,
    pub subjects: Vec<HeldOutSubject>,
    pub failures: Vec<HeldOutFailure>,
    /// The sum of the subjects' `log_predictive_density`; absent while any subject failed, since a
    /// sum over the rest is of another set of subjects.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub log_predictive_density: Option<f64>,
    /// Its Monte Carlo standard error: the root of the subjects' squared standard errors.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub monte_carlo_standard_error: Option<f64>,
    /// `sqrt(N var_i(lpd_i))`: the sum's standard error over subjects, as a sample of them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subject_standard_error: Option<f64>,
    pub qualified: bool,
    pub reasons: Vec<String>,
    pub notes: Vec<String>,
}

/// One parameter draw's plan and its prior's whitening.
struct Parameters {
    plan: ExecutableModelPlan,
    whitening: PriorWhitening,
}

/// The most subjects under parameter draws a batch holds, each with its bound plan.
const PLANS_AT_ONCE: usize = 1 << 15;

/// One subject's log weights in draw order, and what became of the draws.
#[derive(Default)]
struct Weighed {
    log_weights: Vec<f64>,
    zero: usize,
    failed: usize,
    first_failure: Option<String>,
}

impl Weighed {
    /// The next draw, by its observation term and log prior density, or its failure.
    fn take(&mut self, term: Result<(f64, f64)>, log_proposal: f64) {
        self.log_weights.push(match term {
            Ok((observation, _)) if observation.is_nan() => {
                self.failed += 1;
                self.first_failure
                    .get_or_insert_with(|| "the observation term is not a number".into());
                f64::NEG_INFINITY
            }
            Ok((observation, _)) if observation == f64::INFINITY => {
                self.zero += 1;
                f64::NEG_INFINITY
            }
            Ok((observation, prior)) => -observation + prior - log_proposal,
            Err(error) => {
                self.failed += 1;
                self.first_failure.get_or_insert_with(|| error.to_string());
                f64::NEG_INFINITY
            }
        });
    }
}

fn parameters_at(plan: ExecutableModelPlan) -> Result<Parameters> {
    let whitening = subject_whitening(&plan)?;
    Ok(Parameters { plan, whitening })
}

/// `ln N(eta; 0, Omega)` under `whitening`.
fn log_prior(whitening: &PriorWhitening, eta: &[f64]) -> Result<f64> {
    let z = whitening.coordinates(eta)?;
    Ok(-0.5 * z.iter().map(|v| v * v).sum::<f64>()
        - 0.5 * whitening.prior_log_determinant()
        - 0.5 * z.len() as f64 * math::ln(2.0 * std::f64::consts::PI))
}

/// The covariance `M M^T` in the effects' coordinates of a whitened covariance `C = A A^T`:
/// `M = L A`, column by column.
fn latent_covariance(whitening: &PriorWhitening, whitened: &[Vec<f64>]) -> Result<Vec<Vec<f64>>> {
    let q = whitened.len();
    let factor = mantra_model::cholesky(whitened)?;
    let columns: Vec<Vec<f64>> = (0..q)
        .map(|j| whitening.latent(&(0..q).map(|i| factor[i][j]).collect::<Vec<f64>>()))
        .collect();
    Ok((0..q)
        .map(|a| {
            (0..q)
                .map(|b| (0..q).map(|j| columns[j][a] * columns[j][b]).sum())
                .collect()
        })
        .collect())
}

/// The held-out predictive density of `population` under `plan`'s structure at `parameters`.
/// `plan` is the fitted model (a point), or any plan of the sampled model (draws).
pub fn held_out_density(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    parameters: HeldOutParameters<'_>,
    request: &HeldOutDensityRequest,
) -> Result<HeldOutDensityReport> {
    request.validate()?;
    mantra_engine::prepared::region(&population.subjects, policy.num_threads, || {
        in_region(plan, population, policy, parameters, request)
    })?
}

#[allow(clippy::too_many_lines)]
fn in_region(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    parameters: HeldOutParameters<'_>,
    request: &HeldOutDensityRequest,
) -> Result<HeldOutDensityReport> {
    policy.generic_ode_solver.tolerances.validate()?;
    let bound = crate::dispatch::bind_for_fit(plan, population)?;
    let plan = bound.as_ref();
    mantra_engine::reject_population_mixture_for_fitting(plan, WHAT)?;
    mantra_engine::reject_occasion_level_random_effects(plan, WHAT)?;
    mantra_engine::reject_group_level_random_effects(plan, WHAT)?;
    mantra_engine::reject_iov_lumped(plan, WHAT)?;
    mantra_engine::reject_frem_covariate_density(plan, WHAT)?;
    mantra_engine::reject_non_subject_residual_effect_bindings(plan, WHAT)?;
    if !plan.model_events.is_empty() {
        return Err(MantraError::Unsupported(format!(
            "{WHAT}: a plan with model-triggered events is not scored here: every draw would \
             decide the model's events again"
        )));
    }
    if plan.omega_held.iter().any(|group| group.zero) {
        return Err(MantraError::Unsupported(format!(
            "{WHAT}: a held-zero random effect has no density to weight a draw by"
        )));
    }

    mantra_engine::ode_batch::check(plan, &policy.generic_ode_solver)?;

    // The parameter draws, and the reference the proposals are placed at.
    let dimension = coordinates_of(plan)?.len();
    let (estimand, draws, reference) = match parameters {
        HeldOutParameters::Point => (
            PLUG_IN_HELD_OUT_DENSITY,
            vec![parameters_at(plan.clone())?],
            plan.clone(),
        ),
        HeldOutParameters::Draws(all) => {
            let selected: Vec<&Vec<f64>> = all.iter().step_by(request.thin).collect();
            if selected.is_empty() {
                return Err(MantraError::Validation(format!(
                    "{WHAT}: the posterior sample has no draw"
                )));
            }
            if let Some(draw) = selected.iter().find(|draw| draw.len() != dimension) {
                return Err(MantraError::Validation(format!(
                    "{WHAT}: a draw has {} population coordinates and the model {dimension}: \
                     these are not this model's draws",
                    draw.len()
                )));
            }
            let mean: Vec<f64> = (0..dimension)
                .map(|j| selected.iter().map(|d| d[j]).sum::<f64>() / selected.len() as f64)
                .collect();
            let draws = selected
                .iter()
                .map(|draw| parameters_at(apply_coordinates_of(plan, draw)?))
                .collect::<Result<Vec<_>>>()?;
            (
                POSTERIOR_PREDICTIVE_HELD_OUT_DENSITY,
                draws,
                apply_coordinates_of(plan, &mean)?,
            )
        }
    };

    let mut placement_policy = policy.clone();
    placement_policy.retain_conditional_covariance = true;
    placement_policy.capture_subject_failures = true;
    placement_policy.retry_captured_subjects = true;
    let evaluation = mantra_engine::evaluate_population(&reference, population, &placement_policy)?;
    let reference_whitening = subject_whitening(&reference)?;
    let q = reference_whitening.dimension();
    let solver = policy.generic_ode_solver;
    let settings = request.settings();
    let key = ImportanceKey {
        seed: request.seed,
        run: STREAM_RUN,
        iteration: 0,
    };

    let indices: Vec<usize> = (0..population.subjects.len()).collect();
    let place = |i: usize| -> Result<(ProposalSampler, ProposalPlacement)> {
        let subject = &population.subjects[i];
        let id = subject.subject.0.as_str();
        let placed = evaluation
            .subjects
            .iter()
            .find(|s| s.subject == subject.subject)
            .and_then(|s| {
                Some((
                    s.eta_whitened.as_ref()?,
                    s.conditional_covariance_whitened.as_ref()?,
                ))
            });
        let (centre, covariance, placement) = match placed {
            Some((z, whitened)) => (
                reference_whitening.latent(z),
                latent_covariance(&reference_whitening, whitened)?,
                ProposalPlacement::ConditionalMode,
            ),
            None => {
                let identity: Vec<Vec<f64>> = (0..q)
                    .map(|a| (0..q).map(|b| f64::from(u8::from(a == b))).collect())
                    .collect();
                (
                    vec![0.0; q],
                    latent_covariance(&reference_whitening, &identity)?,
                    ProposalPlacement::Prior,
                )
            }
        };
        let sampler = ProposalSampler::new(q, &centre, &covariance, key, &settings, id)?;
        Ok((sampler, placement))
    };
    // An effect draw's observation term and log prior density under a parameter draw.
    let term = |draw: &Parameters, model: &ExecutableModelPlan, i: usize, eta: &[f64]| {
        mantra_engine::observation_nll_at_eta(model, &population.subjects[i], eta, solver)
            .and_then(|observation| Ok((observation, log_prior(&draw.whitening, eta)?)))
    };
    let estimate = |i: usize, weighed: Weighed, placement: ProposalPlacement| {
        let subject = &population.subjects[i];
        let Weighed {
            log_weights,
            zero,
            failed,
            first_failure,
        } = weighed;
        let largest = log_weights
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        if largest == f64::NEG_INFINITY {
            return Err(MantraError::Numerical(format!(
                "every one of the {} draws has no weight ({zero} with a zero integrand, {failed} \
                 failed{})",
                log_weights.len(),
                first_failure
                    .as_ref()
                    .map(|message| format!(": {message}"))
                    .unwrap_or_default()
            )));
        }
        let relative: Vec<f64> = log_weights.iter().map(|w| math::exp(w - largest)).collect();
        let count = relative.len() as f64;
        let sum: f64 = relative.iter().sum();
        let sum_of_squares: f64 = relative.iter().map(|w| w * w).sum();
        let mean = sum / count;
        let standard_error = if relative.len() > 1 {
            let variance = relative.iter().map(|w| (w - mean).powi(2)).sum::<f64>() / (count - 1.0);
            (variance / count).sqrt() / mean
        } else {
            f64::NAN
        };
        Ok(HeldOutSubject {
            subject: subject.subject.clone(),
            observations: subject
                .events
                .iter()
                .filter(|record| record.event.is_observation())
                .count(),
            log_predictive_density: largest + math::ln(mean),
            standard_error,
            effective_sample_size: sum * sum / sum_of_squares,
            pareto_k: pareto_k_hat(&log_weights),
            placement,
            draws: log_weights.len(),
            zero_weight_draws: zero,
            failed_draws: failed,
            first_failure,
        })
    };
    let estimated: Vec<Result<HeldOutSubject>> = if mantra_engine::ode_batch::is_installed() {
        let mut weighed: Vec<Result<(ProposalSampler, ProposalPlacement, Weighed)>> =
            mantra_exec::map(Axis::Subject, &indices, |&i| {
                place(i).map(|(sampler, placement)| (sampler, placement, Weighed::default()))
            });
        let at_once = PLANS_AT_ONCE.min(ITEMS_AT_ONCE / request.effect_draws);
        for draws in draws.chunks((at_once / indices.len().max(1)).max(1)) {
            // A lane is a subject under a parameter draw, each subject's in the draws' order.
            let pairs: Vec<(usize, usize)> = (0..draws.len())
                .flat_map(|d| indices.iter().map(move |&i| (d, i)))
                .collect();
            let bound = mantra_exec::map(Axis::Subject, &pairs, |&(d, i)| {
                let subject = &population.subjects[i];
                mantra_engine::covariates::bind_subject_covariates(&draws[d].plan, subject)
            });
            // A subject with a draw whose covariates cannot be bound has no estimate, and no lane.
            for (&(_, i), bound) in pairs.iter().zip(&bound) {
                if let (Err(error), true) = (bound, weighed[i].is_ok()) {
                    weighed[i] = Err(error.clone());
                }
            }
            let (mut lanes, mut lane_of) = (Vec::new(), Vec::new());
            for (&(d, i), bound) in pairs.iter().zip(&bound) {
                if let (Ok(bound), true) = (bound, weighed[i].is_ok()) {
                    let model = bound.as_ref().unwrap_or(&draws[d].plan);
                    lanes.push((model, &population.subjects[i]));
                    lane_of.push((d, i));
                }
            }
            // The samplers and weights of the subjects still estimated, and each one's place.
            let (mut place_of, mut samplers, mut weights) =
                (vec![0; indices.len()], Vec::new(), Vec::new());
            for (i, subject) in weighed.iter_mut().enumerate() {
                place_of[i] = samplers.len();
                if let Ok((sampler, _, weighed)) = subject {
                    samplers.push(sampler);
                    weights.push(weighed);
                }
            }
            let sampler_of: Vec<usize> = lane_of.iter().map(|&(_, i)| place_of[i]).collect();
            draws_together(
                &lanes,
                &sampler_of,
                &mut samplers,
                solver,
                request.effect_draws,
                |lane, eta| {
                    let (d, i) = lane_of[lane];
                    term(&draws[d], lanes[lane].0, i, eta)
                },
                |lane, _, log_proposal, term| weights[sampler_of[lane]].take(term, log_proposal),
            )?;
        }
        let weighed: Vec<_> = weighed.into_iter().map(|w| Mutex::new(Some(w))).collect();
        mantra_exec::map(Axis::Subject, &indices, |&i| {
            let weighed = weighed[i].lock().expect("one reader").take();
            let (_, placement, weighed) = weighed.expect("one reader")?;
            estimate(i, weighed, placement)
        })
    } else {
        mantra_exec::map(Axis::Subject, &indices, |&i| {
            let (mut sampler, placement) = place(i)?;
            let mut weighed = Weighed::default();
            weighed
                .log_weights
                .reserve(draws.len() * request.effect_draws);
            for draw in &draws {
                let subject = &population.subjects[i];
                let bound =
                    mantra_engine::covariates::bind_subject_covariates(&draw.plan, subject)?;
                let model = bound.as_ref().unwrap_or(&draw.plan);
                for _ in 0..request.effect_draws {
                    let (eta, log_proposal) = sampler.next_point();
                    weighed.take(term(draw, model, i, &eta), log_proposal);
                }
            }
            estimate(i, weighed, placement)
        })
    };

    let mut subjects = Vec::new();
    let mut failures = Vec::new();
    for (i, result) in estimated.into_iter().enumerate() {
        match result {
            Ok(subject) => subjects.push(subject),
            Err(error) => failures.push(HeldOutFailure {
                subject: population.subjects[i].subject.clone(),
                message: error.to_string(),
            }),
        }
    }

    let mut reasons = Vec::new();
    let mut notes = Vec::new();
    if !failures.is_empty() {
        reasons.push(format!(
            "{} of {} subjects have no estimate (first: {}: {})",
            failures.len(),
            population.subjects.len(),
            failures[0].subject.0,
            failures[0].message
        ));
    }
    let failed_draws: usize = subjects.iter().map(|s| s.failed_draws).sum();
    if failed_draws > 0 {
        reasons.push(format!(
            "{failed_draws} draws failed numerically; they stay in their subjects' denominators \
             with zero weight, so the estimate is low by what they would have weighed"
        ));
    }
    let low: Vec<&HeldOutSubject> = subjects
        .iter()
        .filter(|s| s.effective_sample_size < request.minimum_effective_sample_size)
        .collect();
    if let Some(first) = low.first() {
        reasons.push(format!(
            "{} subjects have an effective sample size below {} (first: {} at {:.1})",
            low.len(),
            request.minimum_effective_sample_size,
            first.subject.0,
            first.effective_sample_size
        ));
    }
    let heavy = subjects
        .iter()
        .filter(|s| s.pareto_k.is_some_and(|k| k > pareto_k_threshold(s.draws)))
        .count();
    if heavy > 0 {
        notes.push(format!(
            "{heavy} subjects' weights have a Pareto k above the threshold for their draw count: \
             their standard errors are unreliable (reported, never smoothed)"
        ));
    }
    let at_prior = subjects
        .iter()
        .filter(|s| s.placement == ProposalPlacement::Prior)
        .count();
    if at_prior > 0 {
        notes.push(format!(
            "{at_prior} subjects had no conditional mode at the reference parameters and were \
             sampled from the reference prior"
        ));
    }
    if matches!(parameters, HeldOutParameters::Draws(_)) {
        notes.push(
            "the standard errors treat the weights as independent; a sample's parameter draws \
             are autocorrelated, so they are lower bounds"
                .into(),
        );
    }

    let complete = failures.is_empty() && !subjects.is_empty();
    let order = policy.execution.reduction();
    let total = complete.then(|| {
        let mut sum = Accumulator::scalar(order);
        for subject in &subjects {
            sum.add(&subject.log_predictive_density);
        }
        sum.finish()
    });
    let monte_carlo = complete.then(|| {
        subjects
            .iter()
            .map(|s| s.standard_error * s.standard_error)
            .sum::<f64>()
            .sqrt()
    });
    let over_subjects = (complete && subjects.len() > 1).then(|| {
        let n = subjects.len() as f64;
        let mean = total.unwrap_or(0.0) / n;
        let variance = subjects
            .iter()
            .map(|s| (s.log_predictive_density - mean).powi(2))
            .sum::<f64>()
            / (n - 1.0);
        (n * variance).sqrt()
    });
    Ok(HeldOutDensityReport {
        schema_version: HELD_OUT_DENSITY_SCHEMA.into(),
        estimand: estimand.into(),
        request: request.clone(),
        parameter_draws: draws.len(),
        total_subjects: population.subjects.len(),
        subjects,
        failures,
        log_predictive_density: total,
        monte_carlo_standard_error: monte_carlo,
        subject_standard_error: over_subjects,
        qualified: reasons.is_empty(),
        reasons,
        notes,
    })
}
