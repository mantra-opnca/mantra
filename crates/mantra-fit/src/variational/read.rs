//! The frozen read of a trained encoder (issue #488): one encoder pass over the subjects, no bound
//! evaluated, no posterior searched and no parameter moved, giving each subject's Gaussian
//! posterior on `w` (`eta = B w`, `B` the fitted Omega's lower factor). It is inference machinery
//! read beside a fitted package, never part of one, and its result holds no objective.
//!
//! Two optional blocks say what the read is worth. [`ReadVerification`] prices it against three
//! arms at the same population point, each named: a matched-draw refinement of every posterior from
//! the encoder's, the encoder's posterior as the proposal of a self-normalized importance
//! evaluation of each subject's marginal (its weights, effective sample size, largest weight share,
//! delta-method error and failed draws reported, qualified only under the declared thresholds), and
//! the posterior's spread against the importance posterior's (an overconfident encoder is named).
//! [`ForecastRequest`] conditions each subject's posterior on its records at or before a declared
//! time and pushes draws of it through the fitted factor and the shared simulator to its later
//! records: the latent trajectory's bands and, for the built-in Gaussian families, the
//! observation's bands with residual noise, reported apart, with coverage, width and every failed
//! draw and subject counted.

use super::encoder::AmortizedEncoder;
use super::objective::VariationalObjective;
use super::posterior_search::search;
use super::result::{SubjectPosterior, VariationalFitResult, VariationalStop};
use super::{Amortization, VariationalPolicy};
use crate::expectation_maximization::SubjectUpdateFailure;
use crate::OptimizerKind;
use mantra_data::SubjectEvents;
use mantra_engine::{simulate_subject_predictions, KeyedRng, PredictionRecordState};
use mantra_exec::Axis;
use mantra_information::subject_gradient::SubjectGradientRoute;
use mantra_information::theta_parameter_names;
use mantra_model::{ExecutableModelPlan, ResidualError};
use mantra_types::quantile::{quantile, QuantileType};
use mantra_types::{math, MantraError, Result, SubjectId};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// The run ids of the read's own streams.
const IMPORTANCE_RUN: &str = "variational/read/importance/v1";
const FORECAST_RUN: &str = "variational/read/forecast/v1";
/// Matched draws per subject of the refinement, at least twice the family's noise dimension.
const REFINEMENT_DRAWS: usize = 32;
/// How the frozen read names itself in a result.
pub const FROZEN_READ: &str = "frozen amortized read (issue #488)";
/// How the importance arm names its method.
pub const ENCODER_PROPOSAL_IMPORTANCE: &str =
    "encoder-proposal self-normalized importance evaluation";

/// What a frozen read is checked against (issue #488). Zero steps or draws leaves an arm out.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ReadVerification {
    /// Posterior steps per subject from the encoder's posterior on matched draws of its own; the
    /// bound's gain and the mean's move, in prior units, are the price of reading from one
    /// function.
    #[serde(default)]
    pub refinement_steps: usize,
    /// Draws per subject of the importance evaluation with the encoder's posterior as proposal.
    #[serde(default)]
    pub importance_draws: usize,
    /// A multiplier on the proposal's covariance; one is the encoder's own.
    #[serde(default = "one")]
    pub proposal_scale: f64,
    /// A subject's evaluation is qualified only at or above this effective sample size ...
    #[serde(default = "default_minimum_ess")]
    pub minimum_effective_sample_size: f64,
    /// ... with no normalized weight above this share ...
    #[serde(default = "default_maximum_share")]
    pub maximum_weight_share: f64,
    /// ... and the encoder is overconfident along a coordinate where the importance posterior's
    /// standard deviation exceeds the encoder's by more than this ratio.
    #[serde(default = "default_maximum_sd_ratio")]
    pub maximum_posterior_sd_ratio: f64,
}

fn one() -> f64 {
    1.0
}
fn default_minimum_ess() -> f64 {
    100.0
}
fn default_maximum_share() -> f64 {
    0.2
}
fn default_maximum_sd_ratio() -> f64 {
    1.5
}

impl ReadVerification {
    pub(super) fn validate(&self, rules: &VariationalPolicy) -> Result<()> {
        let refuse = |message: String| {
            Err(MantraError::Validation(format!(
                "variational.amortization.verification: {message}"
            )))
        };
        if self.refinement_steps > 0
            && rules.posterior_optimizer == super::PosteriorOptimizer::NaturalGradient
            && !rules.family.has_natural_gradient()
        {
            return refuse(format!(
                "refinement_steps searches each posterior by the natural gradient, which the {} \
                 family has not; declare the posterior optimizer `lbfgs`",
                rules.family.name()
            ));
        }
        if self.importance_draws == 1 {
            return refuse("importance_draws must be 0 (no arm) or at least 2".into());
        }
        for (name, value, floor) in [
            ("proposal_scale", self.proposal_scale, 0.0),
            (
                "minimum_effective_sample_size",
                self.minimum_effective_sample_size,
                0.0,
            ),
            (
                "maximum_posterior_sd_ratio",
                self.maximum_posterior_sd_ratio,
                0.0,
            ),
        ] {
            if !(value.is_finite() && value > floor) {
                return refuse(format!(
                    "{name} must be a positive finite number, got {value}"
                ));
            }
        }
        if !(self.maximum_weight_share > 0.0 && self.maximum_weight_share <= 1.0) {
            return refuse(format!(
                "maximum_weight_share must be in (0, 1], got {}",
                self.maximum_weight_share
            ));
        }
        Ok(())
    }
}

/// A frozen read's forecast (issue #488).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ForecastRequest {
    /// Each subject's posterior is read from its observation-class records at or before this
    /// time; its later ones are forecast and, where observed, scored.
    pub prediction_time: f64,
    /// Posterior draws per subject, each pushed through the fitted factor once.
    pub draws: usize,
    /// The bands' level, e.g. 0.9 for the 5th to 95th percentile.
    pub level: f64,
}

impl ForecastRequest {
    pub(super) fn validate(&self) -> Result<()> {
        let refuse = |message: String| {
            Err(MantraError::Validation(format!(
                "variational.amortization.forecast: {message}"
            )))
        };
        if !self.prediction_time.is_finite() {
            return refuse("prediction_time must be finite".into());
        }
        if self.draws < 2 {
            return refuse(format!("draws must be at least 2, got {}", self.draws));
        }
        if !(self.level > 0.0 && self.level < 1.0) {
            return refuse(format!("level must be in (0, 1), got {}", self.level));
        }
        Ok(())
    }
}

/// One subject's refinement from the encoder's posterior.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SubjectRefinement {
    pub subject: SubjectId,
    /// The bound's fall over the steps, on the matched draws.
    pub bound_gain: f64,
    /// The largest move of the mean along a latent coordinate, in prior standard deviations.
    pub mean_shift_prior_sd: f64,
    pub evaluations: usize,
}

/// The refinement arm.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RefinementReport {
    pub steps: usize,
    pub draws: usize,
    pub subjects: Vec<SubjectRefinement>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub failures: Vec<SubjectUpdateFailure>,
    pub subject_evaluations: usize,
}

/// One subject's importance evaluation with its encoder posterior as proposal.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SubjectImportance {
    pub subject: SubjectId,
    /// `ln` of the self-normalized estimate of the subject's marginal likelihood over the draws
    /// that could be evaluated; absent where none could.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub log_marginal: Option<f64>,
    /// The delta-method standard error of `log_marginal`, `sqrt(1/ESS - 1/S)`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub standard_error: Option<f64>,
    pub effective_sample_size: f64,
    pub largest_weight_share: f64,
    /// The largest move from the encoder's mean to the importance posterior's, in prior units.
    pub mean_shift_prior_sd: f64,
    /// The largest ratio of the importance posterior's standard deviation to the encoder's along
    /// a latent coordinate: above one the encoder is narrower than the weighted draws.
    pub posterior_sd_ratio: f64,
    pub failed_draws: usize,
    /// Under the declared thresholds, with no failed draw.
    pub qualified: bool,
}

/// The importance arm.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ImportanceReport {
    pub method: String,
    pub draws: usize,
    pub proposal_scale: f64,
    pub minimum_effective_sample_size: f64,
    pub maximum_weight_share: f64,
    pub maximum_posterior_sd_ratio: f64,
    pub subjects: Vec<SubjectImportance>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub failures: Vec<SubjectUpdateFailure>,
    pub qualified_subjects: usize,
    /// Subjects whose encoder posterior is narrower than the importance posterior by more than
    /// the declared ratio.
    pub overconfident_subjects: usize,
    /// The declared conditions the read trips, each a reason to refine or refit rather than read.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub escalation: Vec<String>,
}

/// Both arms, as declared.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ReadVerificationReport {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refinement: Option<RefinementReport>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub importance: Option<ImportanceReport>,
}

/// A band over draws.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Band {
    pub lower: f64,
    pub median: f64,
    pub upper: f64,
}

impl Band {
    fn of(values: &[f64], level: f64) -> Option<Self> {
        let at = |p: f64| quantile(values, p, QuantileType::Type7).0;
        Some(Self {
            lower: at(0.5 * (1.0 - level))?,
            median: at(0.5)?,
            upper: at(0.5 * (1.0 + level))?,
        })
    }

    fn covers(&self, y: f64) -> bool {
        self.lower <= y && y <= self.upper
    }

    fn width(&self) -> f64 {
        self.upper - self.lower
    }
}

/// One forecast record of a subject.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ForecastRecord {
    pub source_row: usize,
    pub time: f64,
    pub endpoint: String,
    /// The record's observed value, where it has one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observed: Option<f64>,
    /// The band of the latent trajectory: the prediction at each posterior draw, no residual noise.
    pub latent: Band,
    /// The band of the observation: the prediction with the law's residual noise. Absent where
    /// the endpoint's law is not a built-in Gaussian family.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observation: Option<Band>,
}

/// One subject's forecast.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SubjectForecast {
    pub subject: SubjectId,
    /// The observation-class source rows the posterior was read from.
    pub conditioning_rows: Vec<usize>,
    /// The observation-class source rows after the prediction time.
    pub held_out_rows: Vec<usize>,
    /// The posterior read from the conditioning rows alone.
    pub conditioned_mean: Vec<f64>,
    pub conditioned_covariance: Vec<Vec<f64>>,
    pub records: Vec<ForecastRecord>,
    /// Draws whose simulation failed or was not finite; the bands are over the others.
    pub failed_draws: usize,
}

/// The forecast block.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ForecastReport {
    pub prediction_time: f64,
    pub draws: usize,
    pub level: f64,
    /// Where the random effects of every draw come from.
    pub variational_source: String,
    pub subjects: Vec<SubjectForecast>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub failures: Vec<SubjectUpdateFailure>,
    /// Observed held-out records of every subject, failed ones included.
    pub held_out_observed_records: usize,
    /// Observed held-out records of the subjects with bands: the coverage's denominator.
    pub scored_records: usize,
    /// The share of `scored_records` inside the latent band.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub latent_coverage: Option<f64>,
    /// The share of `scored_records` with an observation band inside it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observation_coverage: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub latent_median_width: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observation_median_width: Option<f64>,
    /// Why some record has no observation band, once.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observation_bands_unavailable: Option<String>,
}

/// What a frozen read reports beside the posteriors.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FrozenRead {
    /// The encoder's binding, checked against the plan.
    pub binding: super::encoder::EncoderBinding,
    /// What each posterior was read from.
    pub conditioning: String,
    /// Subjects the encoder could not read, each named; their posteriors are absent.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub failures: Vec<SubjectUpdateFailure>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verification: Option<ReadVerificationReport>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub forecast: Option<ForecastReport>,
}

/// Lower Cholesky factor of a posterior covariance, or why the subject has none.
fn factor_of(covariance: &[Vec<f64>], subject: &SubjectId, what: &str) -> Result<Vec<Vec<f64>>> {
    mantra_model::cholesky(covariance).map_err(|e| {
        MantraError::Numerical(format!(
            "subject {}: the {what} posterior covariance has no Cholesky factor ({e})",
            subject.0
        ))
    })
}

/// `m + C e`.
fn affine(mean: &[f64], factor: &[Vec<f64>], e: &[f64]) -> Vec<f64> {
    (0..mean.len())
        .map(|i| mean[i] + (0..=i).map(|j| factor[i][j] * e[j]).sum::<f64>())
        .collect()
}

/// `ln N(w; m, C C^T)`.
fn log_gaussian(w: &[f64], mean: &[f64], factor: &[Vec<f64>]) -> f64 {
    let k = w.len();
    // Solve C z = w - m.
    let mut z = vec![0.0; k];
    for i in 0..k {
        let mut v = w[i] - mean[i];
        for j in 0..i {
            v -= factor[i][j] * z[j];
        }
        z[i] = v / factor[i][i];
    }
    let log_det = (0..k).map(|i| math::ln(factor[i][i])).sum::<f64>();
    -0.5 * z.iter().map(|z| z * z).sum::<f64>()
        - log_det
        - 0.5 * k as f64 * math::ln(2.0 * std::f64::consts::PI)
}

/// The frozen read (see the module doc), from `fit_variational` under `read_only`.
#[allow(clippy::too_many_lines)]
pub(super) fn frozen_read(
    objective: &VariationalObjective<'_>,
    rules: &VariationalPolicy,
    request: &Amortization,
    plan_at: &dyn Fn(&[f64]) -> Result<ExecutableModelPlan>,
    coordinates: Vec<f64>,
    gradient_route: SubjectGradientRoute,
) -> Result<VariationalFitResult> {
    let encoder = request
        .start
        .as_ref()
        .expect("read_only is validated to hold a start");
    let (population, policy, family, k) = (
        objective.population,
        objective.policy,
        objective.family,
        objective.k,
    );
    let solver = policy.generic_ode_solver;
    let plan = plan_at(&coordinates)?;
    let reference = plan_at(&encoder.reference_coordinates)?;
    encoder.check(request, family, k, &reference, coordinates.len())?;
    let read: Vec<Result<Vec<f64>>> =
        mantra_exec::map(Axis::Subject, &population.subjects, |subject| {
            encoder
                .input(&reference, subject, solver)
                .map(|input| encoder.posterior(&input))
        });
    let mut failures = Vec::new();
    let mut posteriors = Vec::with_capacity(read.len());
    let mut divergence = 0.0;
    for (subject, found) in population.subjects.iter().zip(read) {
        match found {
            Ok(p) => {
                divergence += family.divergence(k, &p, &mut vec![0.0; p.len()])?;
                posteriors.push(Some(p));
            }
            Err(error) => {
                failures.push(SubjectUpdateFailure {
                    subject: subject.subject.clone(),
                    stage: "encoder_read".into(),
                    message: error.to_string(),
                });
                posteriors.push(None);
            }
        }
    }
    let verification = match &request.verification {
        Some(asked) => Some(ReadVerificationReport {
            refinement: (asked.refinement_steps > 0)
                .then(|| refine(objective, rules, asked, &plan, &posteriors))
                .transpose()?,
            importance: (asked.importance_draws > 0)
                .then(|| importance(objective, rules, asked, &plan, &posteriors))
                .transpose()?,
        }),
        None => None,
    };
    let forecast = match &request.forecast {
        Some(asked) => Some(forecast(
            encoder, rules, asked, &plan, &reference, population, policy, family, k,
        )?),
        None => None,
    };
    let basis = super::basis::LatentBasis::of(&plan)?;
    let subject_posteriors: Vec<SubjectPosterior> = population
        .subjects
        .iter()
        .zip(&posteriors)
        .filter_map(|(subject, p)| {
            p.as_ref().map(|p| {
                let (mean, covariance) =
                    basis.whitened_of_moving(&p[..k], &family.covariance(k, p));
                SubjectPosterior {
                    subject: subject.subject.clone(),
                    mean,
                    covariance,
                    objective: None,
                    objective_standard_error: None,
                }
            })
        })
        .collect();
    let mut boundary_diagnostics = vec![format!(
        "{FROZEN_READ}: every posterior is the declared encoder's function of the subject's \
         records at the encoder's reference coordinates; no bound was evaluated, no posterior \
         searched and no parameter moved, so the result has no objective and is not a fit"
    )];
    if !failures.is_empty() {
        boundary_diagnostics.push(format!(
            "{} of {} subjects could not be read by the encoder and have no posterior",
            failures.len(),
            population.subjects.len()
        ));
    }
    if let Some(report) = verification.as_ref().and_then(|v| v.importance.as_ref()) {
        boundary_diagnostics.extend(report.escalation.iter().cloned());
    }
    let latent_seed = Some(crate::iterative_two_stage::IterativeTwoStageLatentSeed {
        effects: plan.eta_ids.iter().map(|id| id.0.clone()).collect(),
        covariance_factor: plan.omega_lower()?.to_vec(),
        subjects: subject_posteriors
            .iter()
            .map(|p| (p.subject.clone(), p.mean.clone()))
            .collect(),
    });
    Ok(VariationalFitResult {
        objective_name: rules.objective_name().into(),
        optimizer: OptimizerKind::Variational.name().into(),
        metric: "none".into(),
        gradient_route,
        objective: None,
        objective_standard_error: None,
        expected_observation: None,
        divergence,
        closing_failures: Vec::new(),
        training_objective: None,
        population_prior: None,
        converged: false,
        stop: VariationalStop::Budget,
        finite_accepted_point: true,
        total_subjects: population.subjects.len(),
        prior_started_subjects: Vec::new(),
        parameters: theta_parameter_names(&plan),
        coordinates,
        iterations: Vec::new(),
        posteriors: subject_posteriors,
        amortized_encoder: Some(encoder.clone()),
        amortization_gap: None,
        subject_evaluations: verification
            .as_ref()
            .and_then(|v| v.refinement.as_ref())
            .map_or(0, |r| r.subject_evaluations),
        boundary_diagnostics,
        latent_seed,
        held: plan.held_parameter_request(),
        execution: (!policy.execution.is_default()).then(|| policy.execution.provenance()),
        model: plan.model.clone(),
        rules: rules.clone(),
        held_zero_form: None,
        single_level_form: None,
        frozen_read: Some(FrozenRead {
            binding: encoder.binding.clone(),
            conditioning: "every observation-class record of each subject".into(),
            failures,
            verification,
            forecast,
        }),
    })
}

/// The largest absolute difference between two vectors.
fn largest_shift(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max)
}

/// The refinement arm: each posterior searched from the encoder's on matched draws of its own.
fn refine(
    objective: &VariationalObjective<'_>,
    rules: &VariationalPolicy,
    asked: &ReadVerification,
    plan: &ExecutableModelPlan,
    posteriors: &[Option<Vec<f64>>],
) -> Result<RefinementReport> {
    let (family, k) = (objective.family, objective.k);
    let draws = REFINEMENT_DRAWS.max(2 * family.noise(k));
    let matched = VariationalObjective::new(
        objective.population,
        objective.policy,
        family,
        objective.route,
        k,
        rules.seed,
        draws,
        true,
    )?;
    let found = matched.each_subject(plan, |i, at| {
        let Some(p) = &posteriors[i] else {
            return Ok(None);
        };
        Ok(Some(matched.subject_term(at, i, p).and_then(|start| {
            let searched = search(
                &matched,
                at,
                i,
                p,
                rules.posterior_optimizer,
                asked.refinement_steps,
                rules.posterior_tolerance,
            )?;
            Ok((
                start.value() - searched.term.value(),
                largest_shift(&p[..k], &searched.parameters[..k]),
                1 + searched.evaluations,
            ))
        })))
    })?;
    let mut report = RefinementReport {
        steps: asked.refinement_steps,
        draws,
        subjects: Vec::new(),
        failures: Vec::new(),
        subject_evaluations: 0,
    };
    for (subject, searched) in objective.population.subjects.iter().zip(found) {
        match searched {
            None => {}
            Some(Ok((bound_gain, mean_shift_prior_sd, evaluations))) => {
                report.subject_evaluations += evaluations;
                report.subjects.push(SubjectRefinement {
                    subject: subject.subject.clone(),
                    bound_gain,
                    mean_shift_prior_sd,
                    evaluations,
                });
            }
            Some(Err(error)) => report.failures.push(SubjectUpdateFailure {
                subject: subject.subject.clone(),
                stage: "refinement".into(),
                message: error.to_string(),
            }),
        }
    }
    Ok(report)
}

/// The importance arm: each subject's marginal by self-normalized importance sampling with its
/// encoder posterior (scaled by `proposal_scale`) as the proposal, on the read's own streams.
#[allow(clippy::too_many_lines)]
fn importance(
    objective: &VariationalObjective<'_>,
    rules: &VariationalPolicy,
    asked: &ReadVerification,
    plan: &ExecutableModelPlan,
    posteriors: &[Option<Vec<f64>>],
) -> Result<ImportanceReport> {
    let (family, k) = (objective.family, objective.k);
    let draws = asked.importance_draws;
    let scale = asked.proposal_scale.sqrt();
    let found = objective.each_subject(plan, |i, at| {
        let Some(p) = &posteriors[i] else {
            return Ok(None);
        };
        let subject = &objective.population.subjects[i].subject;
        let mean = &p[..k];
        let own = family.covariance(k, p);
        let own_factor = match factor_of(&own, subject, "encoder") {
            Ok(factor) => factor,
            Err(error) => return Ok(Some(Err(error.to_string()))),
        };
        let proposal: Vec<Vec<f64>> = own_factor
            .iter()
            .map(|row| row.iter().map(|v| v * scale).collect())
            .collect();
        let mut rng = KeyedRng::new(rules.seed, Some(IMPORTANCE_RUN), 0, &subject.0, "proposal");
        let mut value_at = at.observation_values();
        let mut log_weights = Vec::with_capacity(draws);
        let mut points = Vec::with_capacity(draws);
        let mut failed = 0;
        for _ in 0..draws {
            let e = rng.sample_standard_normal_vector(k);
            let w = affine(mean, &proposal, &e);
            match value_at(&w) {
                Ok(nll) if nll.is_finite() => {
                    let log_prior = -0.5 * w.iter().map(|v| v * v).sum::<f64>()
                        - 0.5 * k as f64 * math::ln(2.0 * std::f64::consts::PI);
                    log_weights.push(-nll + log_prior - log_gaussian(&w, mean, &proposal));
                    points.push(w);
                }
                _ => failed += 1,
            }
        }
        let evaluated = log_weights.len();
        let (log_marginal, standard_error, ess, share, shift, ratio) = if evaluated == 0 {
            (None, None, 0.0, 1.0, f64::NAN, f64::NAN)
        } else {
            let total = math::log_sum_exp(&log_weights);
            let normalized: Vec<f64> = log_weights.iter().map(|l| math::exp(l - total)).collect();
            let sum_squares = normalized.iter().map(|w| w * w).sum::<f64>();
            let ess = 1.0 / sum_squares;
            let share = normalized.iter().copied().fold(0.0, f64::max);
            let weighted_mean: Vec<f64> = (0..k)
                .map(|j| normalized.iter().zip(&points).map(|(w, x)| w * x[j]).sum())
                .collect();
            let ratio = (0..k)
                .map(|j| {
                    let variance: f64 = normalized
                        .iter()
                        .zip(&points)
                        .map(|(w, x)| w * (x[j] - weighted_mean[j]).powi(2))
                        .sum();
                    variance.sqrt() / own[j][j].sqrt()
                })
                .fold(0.0, f64::max);
            (
                Some(total - math::ln(evaluated as f64)),
                Some((1.0 / ess - 1.0 / evaluated as f64).max(0.0).sqrt()),
                ess,
                share,
                largest_shift(mean, &weighted_mean),
                ratio,
            )
        };
        Ok(Some(Ok(SubjectImportance {
            subject: subject.clone(),
            log_marginal,
            standard_error,
            effective_sample_size: ess,
            largest_weight_share: share,
            mean_shift_prior_sd: shift,
            posterior_sd_ratio: ratio,
            failed_draws: failed,
            qualified: failed == 0
                && ess >= asked.minimum_effective_sample_size
                && share <= asked.maximum_weight_share,
        })))
    })?;
    let mut report = ImportanceReport {
        method: ENCODER_PROPOSAL_IMPORTANCE.into(),
        draws,
        proposal_scale: asked.proposal_scale,
        minimum_effective_sample_size: asked.minimum_effective_sample_size,
        maximum_weight_share: asked.maximum_weight_share,
        maximum_posterior_sd_ratio: asked.maximum_posterior_sd_ratio,
        subjects: Vec::new(),
        failures: Vec::new(),
        qualified_subjects: 0,
        overconfident_subjects: 0,
        escalation: Vec::new(),
    };
    for (subject, found) in objective.population.subjects.iter().zip(found) {
        match found {
            None => {}
            Some(Ok(evaluated)) => {
                report.qualified_subjects += usize::from(evaluated.qualified);
                report.overconfident_subjects +=
                    usize::from(evaluated.posterior_sd_ratio > asked.maximum_posterior_sd_ratio);
                report.subjects.push(evaluated);
            }
            Some(Err(message)) => report.failures.push(SubjectUpdateFailure {
                subject: subject.subject.clone(),
                stage: "importance_proposal".into(),
                message,
            }),
        }
    }
    let read = report.subjects.len() + report.failures.len();
    if report.qualified_subjects < read {
        report.escalation.push(format!(
            "{} of {read} subjects' importance evaluations with the encoder's posterior as \
             proposal are not qualified (effective sample size under {}, a weight share over \
             {} or a failed draw): the read is not trusted there without a refinement",
            read - report.qualified_subjects,
            asked.minimum_effective_sample_size,
            asked.maximum_weight_share
        ));
    }
    if report.overconfident_subjects > 0 {
        report.escalation.push(format!(
            "{} of {read} subjects have an encoder posterior narrower than the importance \
             posterior by more than {} along a coordinate: the encoder is overconfident there",
            report.overconfident_subjects, asked.maximum_posterior_sd_ratio
        ));
    }
    if !report.failures.is_empty() {
        report.escalation.push(format!(
            "{} of {read} subjects' encoder posteriors have no Cholesky factor, so no proposal \
             was drawn for them",
            report.failures.len()
        ));
    }
    Ok(report)
}

/// The subject's events with every observation-class record after `time` left out, and the
/// source rows kept and left out.
fn conditioned(subject: &SubjectEvents, time: f64) -> (SubjectEvents, Vec<usize>, Vec<usize>) {
    let mut kept = Vec::new();
    let mut held = Vec::new();
    let events = subject
        .events
        .iter()
        .filter(|e| {
            if !e.event.is_observation() {
                return true;
            }
            if e.time <= time {
                kept.push(e.source_row);
                true
            } else {
                held.push(e.source_row);
                false
            }
        })
        .cloned()
        .collect();
    (
        SubjectEvents {
            subject: subject.subject.clone(),
            events,
        },
        kept,
        held,
    )
}

/// A draw of the observation at `prediction` under a built-in Gaussian family, `z` standard
/// normal; `None` for any other law.
fn observation_draw(residual: &ResidualError, prediction: f64, z: f64) -> Option<f64> {
    match residual {
        ResidualError::LogNormal { sigma_log } => Some(prediction * math::exp(sigma_log * z)),
        ResidualError::Additive { .. }
        | ResidualError::Proportional { .. }
        | ResidualError::Combined { .. }
        | ResidualError::Power { .. }
        | ResidualError::CombinedSd { .. } => {
            Some(prediction + residual.variance(prediction, None).sqrt() * z)
        }
        ResidualError::Custom(_) => None,
    }
}

/// The forecast block (see the module doc).
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn forecast(
    encoder: &AmortizedEncoder,
    rules: &VariationalPolicy,
    asked: &ForecastRequest,
    plan: &ExecutableModelPlan,
    reference: &ExecutableModelPlan,
    population: &mantra_data::SegmentedPopulation,
    policy: &mantra_model::RuntimePolicy,
    family: super::PosteriorFamily,
    k: usize,
) -> Result<ForecastReport> {
    let solver = policy.generic_ode_solver;
    let basis = super::basis::LatentBasis::of(plan)?;
    let custom_law = plan
        .endpoints
        .iter()
        .any(|e| matches!(e.residual, ResidualError::Custom(_)));
    let per_subject: Vec<Result<SubjectForecast>> =
        mantra_exec::map(Axis::Subject, &population.subjects, |subject| {
            let (truncated, conditioning_rows, held_out_rows) =
                conditioned(subject, asked.prediction_time);
            if conditioning_rows.is_empty() {
                return Err(MantraError::Validation(format!(
                    "subject {}: no observation-class record at or before the prediction time {}",
                    subject.subject.0, asked.prediction_time
                )));
            }
            let input = encoder.input(reference, &truncated, solver)?;
            let p = encoder.posterior(&input);
            let mean = p[..k].to_vec();
            let covariance = family.covariance(k, &p);
            let posterior_factor = factor_of(&covariance, &subject.subject, "conditioned")?;
            let reported = basis.whitened_of_moving(&mean, &covariance);
            let mut rng = KeyedRng::new(
                rules.seed,
                Some(FORECAST_RUN),
                0,
                &subject.subject.0,
                "forecast",
            );
            // Per held-out row: the latent values and the observation values over the draws.
            let mut latent: std::collections::BTreeMap<usize, (f64, usize, Option<f64>, Vec<f64>)> =
                std::collections::BTreeMap::new();
            let mut observation: std::collections::BTreeMap<usize, Vec<f64>> =
                std::collections::BTreeMap::new();
            let mut failed = 0;
            for _ in 0..asked.draws {
                let e = rng.sample_standard_normal_vector(k);
                let w = affine(&mean, &posterior_factor, &e);
                // Mapped through the fitted factor exactly once.
                let eta: Vec<f64> = basis
                    .factor
                    .iter()
                    .map(|row| row.iter().zip(&w).map(|(b, w)| b * w).sum())
                    .collect();
                let noise = rng.sample_standard_normal_vector(held_out_rows.len());
                let rows = match simulate_subject_predictions(plan, subject, &eta, solver) {
                    Ok(rows) if rows.iter().all(|r| r.prediction.is_finite()) => rows,
                    _ => {
                        failed += 1;
                        continue;
                    }
                };
                for row in rows
                    .iter()
                    .filter(|r| held_out_rows.contains(&r.source_row))
                {
                    let slot = held_out_rows
                        .iter()
                        .position(|&s| s == row.source_row)
                        .expect("filtered");
                    let observed = (row.record_state == PredictionRecordState::Observed)
                        .then_some(row.observation)
                        .flatten();
                    latent
                        .entry(row.source_row)
                        .or_insert_with(|| (row.time, row.endpoint, observed, Vec::new()))
                        .3
                        .push(row.prediction);
                    if let Some(y) = observation_draw(
                        plan.endpoint_residual(row.endpoint),
                        row.prediction,
                        noise[slot],
                    ) {
                        observation.entry(row.source_row).or_default().push(y);
                    }
                }
            }
            if asked.draws - failed < 2 {
                return Err(MantraError::Numerical(format!(
                    "subject {}: {failed} of {} forecast draws could not be simulated, so there is \
                     no band",
                    subject.subject.0, asked.draws
                )));
            }
            let records = latent
                .into_iter()
                .map(
                    |(source_row, (time, endpoint, observed, values))| ForecastRecord {
                        source_row,
                        time,
                        endpoint: plan.model.endpoints[endpoint].id.0.clone(),
                        observed,
                        latent: Band::of(&values, asked.level).expect("at least two draws"),
                        observation: observation
                            .get(&source_row)
                            .and_then(|values| Band::of(values, asked.level)),
                    },
                )
                .collect();
            Ok(SubjectForecast {
                subject: subject.subject.clone(),
                conditioning_rows,
                held_out_rows,
                conditioned_mean: reported.0,
                conditioned_covariance: reported.1,
                records,
                failed_draws: failed,
            })
        });
    let mut report = ForecastReport {
        prediction_time: asked.prediction_time,
        draws: asked.draws,
        level: asked.level,
        variational_source: "the encoder's posterior read from each subject's observation-class \
                             records at or before the prediction time, pushed through the fitted \
                             Omega factor once per draw"
            .into(),
        subjects: Vec::new(),
        failures: Vec::new(),
        held_out_observed_records: 0,
        scored_records: 0,
        latent_coverage: None,
        observation_coverage: None,
        latent_median_width: None,
        observation_median_width: None,
        observation_bands_unavailable: custom_law.then(|| {
            "an endpoint's law is a custom likelihood, for which no residual-noise draw is \
             defined; its records have latent bands alone"
                .to_string()
        }),
    };
    let (mut latent_in, mut observation_in, mut with_observation) = (0usize, 0usize, 0usize);
    let (mut latent_widths, mut observation_widths) = (Vec::new(), Vec::new());
    for (subject, found) in population.subjects.iter().zip(per_subject) {
        // Every observed held-out record counts, read or not.
        report.held_out_observed_records += subject
            .events
            .iter()
            .filter(|e| {
                e.time > asked.prediction_time
                    && matches!(e.event, mantra_data::EventKind::Observation { .. })
            })
            .count();
        match found {
            Ok(forecast) => {
                for record in &forecast.records {
                    latent_widths.push(record.latent.width());
                    if let Some(band) = &record.observation {
                        observation_widths.push(band.width());
                    }
                    if let Some(y) = record.observed {
                        report.scored_records += 1;
                        latent_in += usize::from(record.latent.covers(y));
                        if let Some(band) = &record.observation {
                            with_observation += 1;
                            observation_in += usize::from(band.covers(y));
                        }
                    }
                }
                report.subjects.push(forecast);
            }
            Err(error) => report.failures.push(SubjectUpdateFailure {
                subject: subject.subject.clone(),
                stage: "forecast".into(),
                message: error.to_string(),
            }),
        }
    }
    if report.scored_records > 0 {
        report.latent_coverage = Some(latent_in as f64 / report.scored_records as f64);
    }
    if with_observation > 0 {
        report.observation_coverage = Some(observation_in as f64 / with_observation as f64);
    }
    report.latent_median_width = quantile(&latent_widths, 0.5, QuantileType::Type7).0;
    report.observation_median_width = quantile(&observation_widths, 0.5, QuantileType::Type7).0;
    Ok(report)
}
