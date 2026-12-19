//! Posterior decisions on simulation-estimation replicates (issue #383).
//!
//! A replicate acts where the approximate posterior probability `P(|h - h0| > Delta | y)` exceeds
//! `q`. The posterior read is named: the local Gaussian at the replicate's MAP whose covariance
//! is `posterior_local`'s block of the fixed effects (a Gaussian's marginal is its block), drawn on
//! streams keyed by `(seed, run, replicate, decision id, draw)`. A draw whose target cannot be
//! evaluated is an unknown, never dropped: the probability is the interval it leaves, and a
//! replicate whose interval, widened by twice its Monte Carlo standard error, holds `q` is
//! `unresolved`. A replicate with no qualified local posterior is `no_posterior`. All four stay in
//! the unconditional denominator.

use std::collections::BTreeMap;

use mantra_data::{CanonicalEventDocument, SegmentedPopulation};
use mantra_engine::derived_metrics::{IntervalMethod, IntervalSpec, RateInterval};
use mantra_engine::KeyedRng;
use mantra_model::ExecutableModelPlan;
use mantra_types::{MantraError, Result, SemanticId};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::request::{DecisionTargetSpec, PosteriorDecisionSpec};

/// How many Monte Carlo standard errors separate a resolved probability from `q`.
pub const DECISION_RESOLUTION_MCSE: f64 = 2.0;

/// The least number of draws a decision may declare.
const MIN_DRAWS: usize = 100;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum DecisionAction {
    Act,
    NoAct,
    /// The probability's interval, widened by twice its Monte Carlo error, holds `q`.
    Unresolved,
    /// No qualified local posterior: the fit did not converge, or its covariance failed or is
    /// not qualified.
    NoPosterior,
}

/// One replicate's decision.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ReplicateDecision {
    pub action: DecisionAction,
    /// The share of draws with `|h - h0| > Delta`, counting failed draws as not exceeding.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub probability_lower: Option<f64>,
    /// The same, counting failed draws as exceeding.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub probability_upper: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub monte_carlo_se: Option<f64>,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub failed_draws: usize,
    /// The target at the replicate's own truth, and whether it departs by more than `Delta`.
    pub truth_value: f64,
    pub truth_condition: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
}

fn is_zero(n: &usize) -> bool {
    *n == 0
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct DecisionCounts {
    pub requested: usize,
    pub act: usize,
    pub no_act: usize,
    pub unresolved: usize,
    pub no_posterior: usize,
    /// Replicates whose truth departs from `h0` by more than `Delta`, and those whose does not.
    pub condition_true: usize,
    pub condition_false: usize,
    pub act_given_condition_true: usize,
    pub act_given_condition_false: usize,
}

/// A rate over the unconditional denominator, named by what the truth makes it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct DecisionRate {
    /// `power` or `false_action_rate` under a fixed truth (by its condition); under a generating
    /// prior `assurance` (P(act)), `false_action_probability` (P(act and not the condition)) and
    /// `correct_decision_probability`.
    pub name: String,
    pub successes: usize,
    pub trials: usize,
    pub rate: f64,
    pub interval: RateInterval,
}

/// A decision's summary over one design's replicates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct PosteriorDecisionSummary {
    pub id: String,
    /// The target, in words.
    pub target: String,
    /// The posterior the probability is read from, by name.
    pub approximation: String,
    /// `fixed` (every replicate's truth is the declared one) or `generating_prior`.
    pub truth: String,
    /// Covariate profile values outside the template subjects' range.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub extrapolated: Vec<String>,
    pub counts: DecisionCounts,
    pub rates: Vec<DecisionRate>,
}

/// The posterior read, by name.
pub const LOCAL_GAUSSIAN_APPROXIMATION: &str =
    "local Gaussian at the MAP of map(LaplaceContinuous) \
with posterior_local's fixed-effect covariance (keyed draws); never a sampled posterior";

/// A decision's target, resolved against the model and the template.
pub(crate) struct ResolvedDecision {
    pub spec: PosteriorDecisionSpec,
    /// The posterior the probability is read from: the local Gaussian, or a sampled posterior.
    pub approximation: &'static str,
    pub description: String,
    pub extrapolated: Vec<String>,
    target: Target,
}

enum Target {
    Coordinate(usize),
    Parameter {
        parameter: String,
        profile: BTreeMap<SemanticId, f64>,
        reference: BTreeMap<SemanticId, f64>,
        zeros: Vec<f64>,
    },
    Metric {
        request: Box<mantra_engine::derived_metrics::DerivedMetricRequest>,
        metric: String,
        /// The two typical subjects, each its own population.
        subjects: Box<[SegmentedPopulation; 2]>,
    },
}

fn one_subject(template: &CanonicalEventDocument, subject: &str) -> Result<SegmentedPopulation> {
    let mut document = template.clone();
    document.records.retain(|r| r.subject.0 == subject);
    if document.records.is_empty() {
        return Err(MantraError::Validation(format!(
            "the decision's subject {subject} is not a template subject"
        )));
    }
    mantra_data::compile_event_document(&document)
}

impl ResolvedDecision {
    /// Checks the declaration and resolves the target against `truth`, where it is evaluated
    /// once so that a target that cannot be read is refused before any replicate.
    pub fn resolve(
        spec: &PosteriorDecisionSpec,
        truth: &ExecutableModelPlan,
        template: &CanonicalEventDocument,
    ) -> Result<Self> {
        let refuse = |m: String| MantraError::Validation(format!("decision {}: {m}", spec.id));
        if spec.id.is_empty() {
            return Err(MantraError::Validation("a decision needs an id".into()));
        }
        if !(spec.null_value.is_finite() && spec.margin.is_finite() && spec.margin >= 0.0) {
            return Err(refuse(
                "null_value must be finite and margin finite and nonnegative".into(),
            ));
        }
        if !(spec.probability > 0.0 && spec.probability < 1.0) {
            return Err(refuse(format!(
                "probability must be in (0, 1), got {}",
                spec.probability
            )));
        }
        if spec.draws < MIN_DRAWS {
            return Err(refuse(format!(
                "draws must be at least {MIN_DRAWS}, got {}",
                spec.draws
            )));
        }
        let labels = truth.free_fixed_coordinate_labels();
        let mut extrapolated = Vec::new();
        let (target, description) = match &spec.target {
            DecisionTargetSpec::Coordinate { label } => {
                let i = labels.iter().position(|l| l == label).ok_or_else(|| {
                    refuse(format!(
                        "{label} is not one of the estimated fixed-effect coordinates {labels:?}"
                    ))
                })?;
                (
                    Target::Coordinate(i),
                    format!("the chart coordinate {label}"),
                )
            }
            DecisionTargetSpec::ParameterContrast {
                parameter,
                profile,
                reference,
            } => {
                if profile.keys().ne(reference.keys()) || profile.is_empty() {
                    return Err(refuse(
                        "profile and reference must declare the same covariates, at least one"
                            .into(),
                    ));
                }
                // The template subjects' range of each declared covariate.
                let population = mantra_data::compile_event_document(template)?;
                let mut ranges: BTreeMap<String, (f64, f64)> = BTreeMap::new();
                for subject in &population.subjects {
                    for (id, value) in
                        mantra_engine::covariates::resolve_subject_covariates(subject)
                    {
                        let entry = ranges.entry(id.0).or_insert((value, value));
                        entry.0 = entry.0.min(value);
                        entry.1 = entry.1.max(value);
                    }
                }
                for (side, values) in [("profile", profile), ("reference", reference)] {
                    for (id, value) in values {
                        match ranges.get(id) {
                            Some((lo, hi)) if value < lo || value > hi => extrapolated
                                .push(format!("{side} {id} = {value} (template {lo} to {hi})")),
                            Some(_) => {}
                            None => extrapolated.push(format!(
                                "{side} {id} = {value} (no template subject declares {id})"
                            )),
                        }
                    }
                }
                let to_ids = |m: &BTreeMap<String, f64>| {
                    m.iter()
                        .map(|(k, v)| (SemanticId(k.clone()), *v))
                        .collect::<BTreeMap<_, _>>()
                };
                (
                    Target::Parameter {
                        parameter: parameter.clone(),
                        profile: to_ids(profile),
                        reference: to_ids(reference),
                        zeros: vec![0.0; truth.eta_ids.len()],
                    },
                    format!(
                        "ln({parameter}({profile:?}) / {parameter}({reference:?})) at zero random \
                         effects"
                    ),
                )
            }
            DecisionTargetSpec::MetricContrast {
                request,
                metric,
                subject,
                reference_subject,
            } => {
                if !matches!(
                    request.population,
                    mantra_engine::derived_metrics::PopulationSpec::Typical
                ) {
                    return Err(refuse(
                        "a metric contrast is of typical subjects: its request's population must \
                         be `typical`"
                            .into(),
                    ));
                }
                (
                    Target::Metric {
                        request: request.clone(),
                        metric: metric.clone(),
                        subjects: Box::new([
                            one_subject(template, subject)?,
                            one_subject(template, reference_subject)?,
                        ]),
                    },
                    format!("ln({metric}({subject}) / {metric}({reference_subject})), typical"),
                )
            }
        };
        let resolved = Self {
            spec: spec.clone(),
            approximation: LOCAL_GAUSSIAN_APPROXIMATION,
            description,
            extrapolated,
            target,
        };
        resolved
            .value(truth, &truth.free_fixed_coordinates())
            .map_err(|e| refuse(format!("the target cannot be read at the truth: {e}")))?;
        Ok(resolved)
    }

    /// The target at `plan` with its free fixed coordinates set to `fixed`.
    pub fn value(&self, plan: &ExecutableModelPlan, fixed: &[f64]) -> Result<f64> {
        let value = match &self.target {
            Target::Coordinate(i) => fixed[*i],
            Target::Parameter {
                parameter,
                profile,
                reference,
                zeros,
            } => {
                let at = plan.with_free_fixed_coordinates(fixed)?;
                let read = |covariates: &BTreeMap<SemanticId, f64>| -> Result<f64> {
                    at.with_covariates(covariates)?
                        .evaluate_all_individual_parameters(zeros)?
                        .into_iter()
                        .find(|(id, _)| id == parameter)
                        .map(|(_, v)| v)
                        .ok_or_else(|| {
                            MantraError::Validation(format!(
                                "{parameter} is not an individual parameter of the model"
                            ))
                        })
                };
                log_ratio(read(profile)?, read(reference)?)?
            }
            Target::Metric {
                request,
                metric,
                subjects,
            } => {
                let at = plan.with_free_fixed_coordinates(fixed)?;
                let m = super::metric_value(&at, &subjects[0], request, metric)?;
                let r = super::metric_value(&at, &subjects[1], request, metric)?;
                log_ratio(m, r)?
            }
        };
        if value.is_finite() {
            Ok(value)
        } else {
            Err(MantraError::Numerical(format!(
                "the target is not finite ({value})"
            )))
        }
    }

    fn condition(&self, value: f64) -> bool {
        (value - self.spec.null_value).abs() > self.spec.margin
    }

    /// The decision on one replicate: `fitted` is its MAP and `covariance` `posterior_local`'s
    /// fixed-effect block, or the reason there is no qualified local posterior.
    pub fn decide(
        &self,
        fitted: &ExecutableModelPlan,
        covariance: std::result::Result<&[Vec<f64>], String>,
        truth: &ExecutableModelPlan,
        seed: u64,
        run_id: Option<&str>,
        replicate: usize,
    ) -> ReplicateDecision {
        let truth_value = self
            .value(truth, &truth.free_fixed_coordinates())
            .unwrap_or(f64::NAN);
        let truth_condition = self.condition(truth_value);
        let none = |message: String| ReplicateDecision {
            action: DecisionAction::NoPosterior,
            probability_lower: None,
            probability_upper: None,
            monte_carlo_se: None,
            failed_draws: 0,
            truth_value,
            truth_condition,
            message: Some(message),
        };
        let covariance = match covariance {
            Ok(c) => c,
            Err(reason) => return none(reason),
        };
        let factor = match mantra_model::cholesky(covariance) {
            Ok(l) => l,
            Err(e) => {
                return none(format!(
                    "the local posterior covariance does not factor: {e}"
                ))
            }
        };
        let centre = fitted.free_fixed_coordinates();
        let n = centre.len();
        let (mut exceed, mut failed) = (0usize, 0usize);
        for draw in 0..self.spec.draws {
            let mut rng = KeyedRng::new(
                seed,
                run_id,
                replicate,
                &self.spec.id,
                &format!("posterior_decision/draw/{draw}"),
            );
            let z: Vec<f64> = (0..n).map(|_| rng.sample_standard_normal()).collect();
            let point: Vec<f64> = (0..n)
                .map(|i| centre[i] + (0..=i).map(|j| factor[i][j] * z[j]).sum::<f64>())
                .collect();
            match self.value(fitted, &point) {
                Ok(h) if self.condition(h) => exceed += 1,
                Ok(_) => {}
                Err(_) => failed += 1,
            }
        }
        let draws = self.spec.draws as f64;
        let lower = exceed as f64 / draws;
        let upper = (exceed + failed) as f64 / draws;
        let middle = 0.5 * (lower + upper);
        let mcse = (middle * (1.0 - middle) / draws).sqrt();
        let band = DECISION_RESOLUTION_MCSE * mcse;
        let q = self.spec.probability;
        let action = if lower - band > q {
            DecisionAction::Act
        } else if upper + band < q {
            DecisionAction::NoAct
        } else {
            DecisionAction::Unresolved
        };
        ReplicateDecision {
            action,
            probability_lower: Some(lower),
            probability_upper: Some(upper),
            monte_carlo_se: Some(mcse),
            failed_draws: failed,
            truth_value,
            truth_condition,
            message: (failed > 0)
                .then(|| format!("{failed} draws' target could not be evaluated and are unknowns")),
        }
    }

    /// The decision on one replicate from its posterior sample: only a qualified sample is
    /// read, each retained draw's target from its fixed-effect coordinates (by label); a draw
    /// whose target cannot be evaluated is an unknown. The probability's Monte Carlo error is
    /// that of the exceedance indicator's mean over the chains.
    pub fn decide_from_sample(
        &self,
        fitted: &ExecutableModelPlan,
        sample: std::result::Result<&mantra_fit::posterior_sampling::PosteriorSampleResult, String>,
        truth: &ExecutableModelPlan,
    ) -> ReplicateDecision {
        let truth_value = self
            .value(truth, &truth.free_fixed_coordinates())
            .unwrap_or(f64::NAN);
        let truth_condition = self.condition(truth_value);
        let none = |message: String| ReplicateDecision {
            action: DecisionAction::NoPosterior,
            probability_lower: None,
            probability_upper: None,
            monte_carlo_se: None,
            failed_draws: 0,
            truth_value,
            truth_condition,
            message: Some(message),
        };
        let sample = match sample {
            Ok(s) => s,
            Err(reason) => return none(reason),
        };
        if !sample.qualification.qualified {
            return none(format!(
                "the posterior sample is not qualified: {}",
                sample.qualification.reasons.join("; ")
            ));
        }
        let Some(draws) = sample.draws.as_ref() else {
            return none("the posterior sample carries no draws".into());
        };
        let columns: Option<Vec<usize>> = fitted
            .free_fixed_coordinate_labels()
            .iter()
            .map(|label| sample.parameters.iter().position(|p| p == label))
            .collect();
        let Some(columns) = columns else {
            return none("the sample does not carry every fixed-effect coordinate".into());
        };
        let chains = sample.counts.chains;
        let (mut low, mut high) = (vec![Vec::new(); chains], vec![Vec::new(); chains]);
        let mut failed = 0usize;
        for draw in draws {
            let fixed: Vec<f64> = columns.iter().map(|&j| draw.population[j]).collect();
            let (l, h) = match self.value(fitted, &fixed) {
                Ok(h) if self.condition(h) => (1.0, 1.0),
                Ok(_) => (0.0, 0.0),
                Err(_) => {
                    failed += 1;
                    (0.0, 1.0)
                }
            };
            low[draw.chain].push(l);
            high[draw.chain].push(h);
        }
        let n = draws.len() as f64;
        let mean = |rows: &[Vec<f64>]| rows.iter().flatten().sum::<f64>() / n;
        let (lower, upper) = (mean(&low), mean(&high));
        let middle = 0.5 * (lower + upper);
        // The indicator's own MCSE where the chains give one (a constant indicator has none, and
        // its probability is exact up to the draws: the binomial bound then stands in).
        let mcse = mantra_fit::posterior_sampling::PosteriorSummary::of("exceedance", &low)
            .ok()
            .and_then(|s| s.mcse_mean)
            .filter(|v| v.is_finite())
            .unwrap_or_else(|| (middle * (1.0 - middle) / n).sqrt());
        let band = DECISION_RESOLUTION_MCSE * mcse;
        let q = self.spec.probability;
        let action = if lower - band > q {
            DecisionAction::Act
        } else if upper + band < q {
            DecisionAction::NoAct
        } else {
            DecisionAction::Unresolved
        };
        ReplicateDecision {
            action,
            probability_lower: Some(lower),
            probability_upper: Some(upper),
            monte_carlo_se: Some(mcse),
            failed_draws: failed,
            truth_value,
            truth_condition,
            message: (failed > 0)
                .then(|| format!("{failed} draws' target could not be evaluated and are unknowns")),
        }
    }

    pub fn summarize(
        &self,
        decisions: &[ReplicateDecision],
        generating_prior: bool,
    ) -> PosteriorDecisionSummary {
        let count = |a: DecisionAction| decisions.iter().filter(|d| d.action == a).count();
        let act_with = |condition: bool| {
            decisions
                .iter()
                .filter(|d| d.action == DecisionAction::Act && d.truth_condition == condition)
                .count()
        };
        let condition_true = decisions.iter().filter(|d| d.truth_condition).count();
        let counts = DecisionCounts {
            requested: decisions.len(),
            act: count(DecisionAction::Act),
            no_act: count(DecisionAction::NoAct),
            unresolved: count(DecisionAction::Unresolved),
            no_posterior: count(DecisionAction::NoPosterior),
            condition_true,
            condition_false: decisions.len() - condition_true,
            act_given_condition_true: act_with(true),
            act_given_condition_false: act_with(false),
        };
        let rate = |name: &str, successes: usize, trials: usize| -> Option<DecisionRate> {
            let interval = mantra_engine::derived_metrics::rate_interval(
                successes,
                trials,
                IntervalSpec {
                    method: IntervalMethod::ClopperPearson,
                    level: 0.95,
                },
            )?;
            Some(DecisionRate {
                name: name.into(),
                successes,
                trials,
                rate: successes as f64 / trials as f64,
                interval,
            })
        };
        let rates: Vec<DecisionRate> = if generating_prior {
            let correct = act_with(true)
                + decisions
                    .iter()
                    .filter(|d| d.action == DecisionAction::NoAct && !d.truth_condition)
                    .count();
            [
                rate("assurance", counts.act, counts.requested),
                rate(
                    "false_action_probability",
                    act_with(false),
                    counts.requested,
                ),
                rate("correct_decision_probability", correct, counts.requested),
            ]
            .into_iter()
            .flatten()
            .collect()
        } else if condition_true == decisions.len() {
            rate("power", counts.act, counts.requested)
                .into_iter()
                .collect()
        } else {
            rate("false_action_rate", counts.act, counts.requested)
                .into_iter()
                .collect()
        };
        PosteriorDecisionSummary {
            id: self.spec.id.clone(),
            target: self.description.clone(),
            approximation: self.approximation.into(),
            truth: if generating_prior {
                "generating_prior"
            } else {
                "fixed"
            }
            .into(),
            extrapolated: self.extrapolated.clone(),
            counts,
            rates,
        }
    }
}

fn log_ratio(a: f64, b: f64) -> Result<f64> {
    if a > 0.0 && b > 0.0 {
        Ok(mantra_types::math::ln(a) - mantra_types::math::ln(b))
    } else {
        Err(MantraError::Numerical(format!(
            "a log ratio needs two positive values, got {a} and {b}"
        )))
    }
}
