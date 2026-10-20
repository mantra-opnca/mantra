//! State decoding and forward pseudo-residuals of a hidden-Markov chain (issue #82, stage 7g).
//!
//! A `hidden_markov_likelihood` has no per-record residual: what a record's observation means depends
//! on which state emitted it. This module reports what the fitted chain implies about each week, at a
//! subject's conditional mode of the random effects and the model's current parameter values:
//!
//! - the one-step-ahead **predicted**, the **filtered** and the **smoothed** state probabilities of
//!   every scored record (forward-backward, in log space),
//! - the **Viterbi** most probable state path,
//! - **forward pseudo-residuals** `z_t = Phi^-1(u_t)`, `u_t = sum_k P(s_t = k | y_1..y_(t-1)) F_k(y_t)`
//!   (Zucchini and MacDonald): uniform, hence `N(0, 1)`, when the model is right. `F_k` is the state's
//!   own CDF, read from its censored branch; a discrete emission without a CDF branch is summed from
//!   its mass function and randomised within the jump (Dunn and Smyth), with a keyed deterministic draw.
//!
//! The scored records are exactly the records the likelihood scores: missing and excluded records take
//! no step. A censored record contributes its censored mass to the filter and has no pseudo-residual.

use mantra_types::math;
use std::collections::BTreeMap;

use mantra_data::{SegmentedPopulation, SubjectEvents};
use mantra_model::{
    evaluate_likelihood_expression_with_lag, CensoringLimits, CompiledCustomLikelihood,
    CompiledHiddenMarkov, CompiledHmmLogit, CompiledMixedSource, ExecutableModelPlan,
    LikelihoodFamily, RuntimePolicy,
};
use mantra_types::{MantraError, Result, SemanticId};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::rng::KeyedRng;
use crate::{Prediction, PredictionRecordState};

pub const STATE_DECODING_SCHEMA: &str = "mantra.state-decoding-report/v1alpha1";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RecordDecoding {
    pub source_row: usize,
    pub time: f64,
    /// `observed` or `censored`.
    pub record_state: String,
    pub observation: Option<f64>,
    /// The structural prediction at the subject's conditional mode.
    pub prediction: f64,
    /// `P(s_t | y_1..y_(t-1))`, in declared state order.
    pub predicted: Vec<f64>,
    /// `P(s_t | y_1..y_t)`.
    pub filtered: Vec<f64>,
    /// `P(s_t | y_1..y_T)`.
    pub smoothed: Vec<f64>,
    /// The state on the most probable whole path.
    pub viterbi: SemanticId,
    /// `Phi^-1` of the forward predictive CDF; `None` for a censored record.
    pub pseudo_residual: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SubjectDecoding {
    pub subject: mantra_types::SubjectId,
    pub eta: Vec<f64>,
    /// `-ln p(y_1..y_T)` of the chain at this eta (the data term).
    pub negative_log_likelihood: f64,
    /// `ln` of the probability of the Viterbi path together with the data.
    pub viterbi_log_probability: f64,
    /// The expected number of scored records in each state, `sum_t smoothed_t`.
    pub expected_occupancy: Vec<f64>,
    pub records: Vec<RecordDecoding>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DecodingSummary {
    pub scored_records: usize,
    pub pseudo_residuals: usize,
    pub pseudo_residual_mean: Option<f64>,
    pub pseudo_residual_sd: Option<f64>,
    /// Kolmogorov-Smirnov distance of the pseudo-residual uniforms from `U(0, 1)`.
    pub ks_statistic: Option<f64>,
    /// The mean over records of the largest smoothed state probability: 1 is a certain decoding.
    pub mean_decoding_certainty: f64,
    pub expected_occupancy: Vec<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EndpointDecoding {
    pub endpoint: SemanticId,
    pub states: Vec<SemanticId>,
    pub summary: DecodingSummary,
    pub subjects: Vec<SubjectDecoding>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct StateDecodingReport {
    pub schema_version: String,
    pub model_id: String,
    pub model_hash: String,
    pub treatment: String,
    pub endpoints: Vec<EndpointDecoding>,
}

fn log_sum_exp(values: &[f64]) -> f64 {
    let max = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if max == f64::NEG_INFINITY {
        return f64::NEG_INFINITY;
    }
    max + math::ln(values.iter().map(|v| math::exp(v - max)).sum::<f64>())
}

fn transition_log_probabilities(
    chain: &CompiledCustomLikelihood,
    dt: Option<f64>,
) -> Result<Vec<Vec<f64>>> {
    Ok(
        crate::hidden_markov::transition_probabilities_at(chain, dt)?
            .into_iter()
            .map(|row| row.into_iter().map(math::ln).collect())
            .collect(),
    )
}

fn log_softmax(logits: &[CompiledHmmLogit], chain: &CompiledCustomLikelihood) -> Vec<f64> {
    let values: Vec<f64> = logits
        .iter()
        .map(|logit| match logit {
            CompiledHmmLogit::Constant(v) => *v,
            CompiledHmmLogit::Residual(i) => chain.parameter_values[*i],
        })
        .collect();
    let norm = log_sum_exp(&values);
    values.iter().map(|v| v - norm).collect()
}

#[allow(clippy::excessive_precision)]
/// Acklam's rational approximation of the standard normal quantile (relative error below 1.2e-9).
fn probit(p: f64) -> f64 {
    const A: [f64; 6] = [
        -3.969683028665376e1,
        2.209460984245205e2,
        -2.759285104469687e2,
        1.383577518672690e2,
        -3.066479806614716e1,
        2.506628277459239,
    ];
    const B: [f64; 5] = [
        -5.447609879822406e1,
        1.615858368580409e2,
        -1.556989798598866e2,
        6.680131188771972e1,
        -1.328068155288572e1,
    ];
    const C: [f64; 6] = [
        -7.784894002430293e-3,
        -3.223964580411365e-1,
        -2.400758277161838,
        -2.549732539343734,
        4.374664141464968,
        2.938163982698783,
    ];
    const D: [f64; 4] = [
        7.784695709041462e-3,
        3.224671290700398e-1,
        2.445134137142996,
        3.754408661907416,
    ];
    let p = p.clamp(1e-14, 1.0 - 1e-14);
    if p < 0.02425 {
        let q = (-2.0 * math::ln(p)).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= 1.0 - 0.02425 {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        -probit(1.0 - p)
    }
}

struct Emissions<'a> {
    hmm: &'a CompiledHiddenMarkov,
    parameters: BTreeMap<SemanticId, f64>,
}

impl Emissions<'_> {
    fn nll(
        &self,
        state: usize,
        prediction: f64,
        value: Option<f64>,
        limits: CensoringLimits,
    ) -> Result<f64> {
        let emission = &self.hmm.states[state].emission;
        let expression = match value {
            Some(_) => &emission.observed_nll,
            None => emission.censored_slot(limits.direction().ok_or_else(|| {
                MantraError::Validation("a censored record carries no censoring limit".into())
            })?)?,
        };
        evaluate_likelihood_expression_with_lag(
            expression,
            &BTreeMap::new(),
            &self.parameters,
            prediction,
            value,
            limits,
            None,
        )
    }

    /// True when the state's emission has discrete support, so Dunn & Smyth's randomized
    /// pseudo-residual treatment applies to it -- independent of whether it happens to have a
    /// closed-form CDF (issue #82, stage 8e). Before stage 8, every discrete family lacked a CDF,
    /// so "no CDF branch" and "discrete support" happened to coincide; they no longer do (`poisson`,
    /// `bernoulli`, `binomial`, `neg_binomial_2`, `geometric`, `discrete_uniform` are discrete and
    /// now have one).
    fn is_discrete(&self, state: usize) -> bool {
        let emission = &self.hmm.states[state].emission;
        match &emission.family {
            LikelihoodFamily::Distribution(family) => family.is_discrete(),
            LikelihoodFamily::MixedLikelihood => emission.mixed.as_ref().is_some_and(|mixed| {
                mixed
                    .components
                    .iter()
                    .any(|component| match &component.source {
                        CompiledMixedSource::Distribution { family, .. } => family.is_discrete(),
                        CompiledMixedSource::PointMass(_) => false,
                    })
            }),
            // A hidden-Markov emission is always `Distribution` or `MixedLikelihood`
            // (`HiddenEmission` has no other variant); this arm is unreachable in practice.
            _ => false,
        }
    }

    /// `F_k(y) = P(Y <= y)`, the state's CDF (inclusive, matching the Dunn & Smyth literature both
    /// callers use it for): exact from a censored branch where there is one, else summed from the
    /// mass function (integer support from 0; a value outside the support has no mass).
    fn cdf(&self, state: usize, prediction: f64, y: f64) -> Result<f64> {
        let emission = &self.hmm.states[state].emission;
        if emission
            .censored_slot(mantra_types::CensoringDirection::Left)
            .is_ok()
        {
            // The closed-form branch scores `P(Y < lloq)` (this crate's left-censoring convention
            // throughout, `docs/likelihood-library.md`), so a discrete emission's threshold is
            // shifted by one to get the inclusive `P(Y <= y) = P(Y < y+1)` this function promises;
            // a continuous emission needs no shift (`P(Y < y) = P(Y <= y)` there already). This
            // also keeps `y = 0` for a discrete family (an ordinary observed count, not an
            // out-of-support censoring level) away from the CDF's own lower boundary, where its
            // shape parameter would otherwise be exactly zero.
            let lloq = if self.is_discrete(state) { y + 1.0 } else { y };
            let nll = self.nll(
                state,
                prediction,
                None,
                CensoringLimits::new(Some(lloq), None),
            )?;
            return Ok(math::exp(-nll));
        }
        if y.fract() != 0.0 || y < 0.0 {
            return Err(MantraError::Unsupported(
                "a discrete emission's CDF is summed over integer support from 0".into(),
            ));
        }
        let mut total = 0.0;
        for k in 0..=(y as i64) {
            if let Ok(nll) = self.nll(state, prediction, Some(k as f64), CensoringLimits::NONE) {
                total += math::exp(-nll);
            }
        }
        Ok(total.min(1.0))
    }
}

#[allow(clippy::needless_range_loop)]
/// Decodes `subject`'s chain for the endpoint `endpoint_index` at random effects `eta`.
fn decode_endpoint(
    model: &ExecutableModelPlan,
    endpoint_index: usize,
    chain: &CompiledCustomLikelihood,
    predictions: &[Prediction],
    subject: &mantra_types::SubjectId,
    eta: &[f64],
    seed: u64,
) -> Result<SubjectDecoding> {
    let _ = model;
    let hmm = chain.hidden_markov.as_ref().expect("a hidden-Markov chain");
    let k = hmm.states.len();
    let emissions = Emissions {
        hmm,
        parameters: chain
            .parameter_ids
            .iter()
            .cloned()
            .zip(chain.parameter_values.iter().copied())
            .collect(),
    };
    let members: Vec<&Prediction> = predictions
        .iter()
        .filter(|p| p.endpoint == endpoint_index)
        .collect();
    let rows: Vec<&Prediction> = members
        .into_iter()
        .filter(|p| {
            matches!(
                p.record_state,
                PredictionRecordState::Observed | PredictionRecordState::Censored
            )
        })
        .collect();
    let t = rows.len();
    let log_initial = log_softmax(&hmm.initial, chain);
    let has_gap = hmm.has_gap_terms();
    // The transition into record i (i >= 1) at its gap since record i - 1.
    let transitions_into: Vec<Vec<Vec<f64>>> = (0..t)
        .map(|i| {
            let dt = if i == 0 || !has_gap {
                None
            } else {
                Some(rows[i].time - rows[i - 1].time)
            };
            transition_log_probabilities(chain, dt)
        })
        .collect::<Result<_>>()?;
    // log emission per record and state.
    let mut log_emission = vec![vec![0.0; k]; t];
    for (i, row) in rows.iter().enumerate() {
        for s in 0..k {
            let value = if row.record_state == PredictionRecordState::Observed {
                row.observation
            } else {
                None
            };
            log_emission[i][s] = -emissions.nll(s, row.prediction, value, row.censoring())?;
        }
    }
    // Forward pass: predicted (prior) and filtered log probabilities, normalised per record.
    let mut predicted = vec![vec![0.0; k]; t];
    let mut filtered = vec![vec![0.0; k]; t];
    let mut log_alpha = vec![vec![0.0; k]; t];
    let mut log_likelihood = 0.0;
    let mut previous = vec![0.0; k];
    for i in 0..t {
        let prior: Vec<f64> = if i == 0 {
            log_initial.clone()
        } else {
            (0..k)
                .map(|s| {
                    log_sum_exp(
                        &(0..k)
                            .map(|j| previous[j] + transitions_into[i][j][s])
                            .collect::<Vec<_>>(),
                    )
                })
                .collect()
        };
        let norm_prior = log_sum_exp(&prior);
        predicted[i] = prior.iter().map(|v| math::exp(v - norm_prior)).collect();
        let joint: Vec<f64> = (0..k).map(|s| prior[s] + log_emission[i][s]).collect();
        let step = log_sum_exp(&joint);
        log_likelihood += step;
        filtered[i] = joint.iter().map(|v| math::exp(v - step)).collect();
        log_alpha[i] = joint.clone();
        previous = joint.iter().map(|v| v - step).collect();
    }
    // Backward pass and smoothing.
    let mut log_beta = vec![vec![0.0; k]; t];
    for i in (0..t.saturating_sub(1)).rev() {
        for j in 0..k {
            let terms: Vec<f64> = (0..k)
                .map(|s| {
                    transitions_into[i + 1][j][s] + log_emission[i + 1][s] + log_beta[i + 1][s]
                })
                .collect();
            log_beta[i][j] = log_sum_exp(&terms);
        }
    }
    let mut smoothed = vec![vec![0.0; k]; t];
    for i in 0..t {
        let joint: Vec<f64> = (0..k).map(|s| log_alpha[i][s] + log_beta[i][s]).collect();
        let norm = log_sum_exp(&joint);
        smoothed[i] = joint.iter().map(|v| math::exp(v - norm)).collect();
    }
    // Viterbi.
    let mut delta = vec![vec![f64::NEG_INFINITY; k]; t];
    let mut back = vec![vec![0usize; k]; t];
    for s in 0..k {
        if t > 0 {
            delta[0][s] = log_initial[s] + log_emission[0][s];
        }
    }
    for i in 1..t {
        for s in 0..k {
            let (best, arg) = (0..k)
                .map(|j| (delta[i - 1][j] + transitions_into[i][j][s], j))
                .fold((f64::NEG_INFINITY, 0), |a, b| if b.0 > a.0 { b } else { a });
            delta[i][s] = best + log_emission[i][s];
            back[i][s] = arg;
        }
    }
    let mut path = vec![0usize; t];
    let mut viterbi_log_probability = 0.0;
    if t > 0 {
        let (best, arg) = (0..k)
            .map(|s| (delta[t - 1][s], s))
            .fold((f64::NEG_INFINITY, 0), |a, b| if b.0 > a.0 { b } else { a });
        viterbi_log_probability = best;
        path[t - 1] = arg;
        for i in (1..t).rev() {
            path[i - 1] = back[i][path[i]];
        }
    }
    // Forward pseudo-residuals.
    let mut records = Vec::with_capacity(t);
    let mut occupancy = vec![0.0; k];
    for (i, row) in rows.iter().enumerate() {
        let pseudo_residual = if row.record_state == PredictionRecordState::Observed {
            let y = row.observation.expect("an observed record");
            let discrete = (0..k).any(|s| emissions.is_discrete(s));
            let mut upper = 0.0;
            let mut lower = 0.0;
            for s in 0..k {
                upper += predicted[i][s] * emissions.cdf(s, row.prediction, y)?;
                if discrete {
                    lower += predicted[i][s]
                        * if y >= 1.0 {
                            emissions.cdf(s, row.prediction, y - 1.0)?
                        } else {
                            0.0
                        };
                }
            }
            let u = if discrete {
                let mut rng = KeyedRng::new(
                    seed,
                    None,
                    0,
                    &subject.0,
                    &format!("pseudo_residual:{}", row.source_row),
                );
                lower + rng.sample_uniform() * (upper - lower)
            } else {
                upper
            };
            Some(probit(u))
        } else {
            None
        };
        for s in 0..k {
            occupancy[s] += smoothed[i][s];
        }
        records.push(RecordDecoding {
            source_row: row.source_row,
            time: row.time,
            record_state: match row.record_state {
                PredictionRecordState::Observed => "observed".into(),
                _ => "censored".into(),
            },
            observation: row.observation,
            prediction: row.prediction,
            predicted: predicted[i].clone(),
            filtered: filtered[i].clone(),
            smoothed: smoothed[i].clone(),
            viterbi: hmm.states[path[i]].id.clone(),
            pseudo_residual,
        });
    }
    Ok(SubjectDecoding {
        subject: subject.clone(),
        eta: eta.to_vec(),
        negative_log_likelihood: -log_likelihood,
        viterbi_log_probability,
        expected_occupancy: occupancy,
        records,
    })
}

/// Decodes every hidden-Markov endpoint of `subject` at random effects `eta`.
pub fn decode_subject(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    generic_ode_solver: mantra_model::GenericOdeSolverPolicy,
    seed: u64,
) -> Result<Vec<(usize, SubjectDecoding)>> {
    let predictions = crate::simulate_subject(model, subject, eta, generic_ode_solver)?;
    let mut out = Vec::new();
    for (index, endpoint) in model.endpoints.iter().enumerate() {
        let Some(chain) = crate::hidden_markov::chain(&endpoint.residual) else {
            continue;
        };
        out.push((
            index,
            decode_endpoint(
                model,
                index,
                chain,
                &predictions,
                &subject.subject,
                eta,
                seed,
            )?,
        ));
    }
    Ok(out)
}

fn summarise(states: usize, subjects: &[SubjectDecoding]) -> DecodingSummary {
    let mut residuals: Vec<f64> = Vec::new();
    let mut certainty = 0.0;
    let mut scored = 0usize;
    let mut occupancy = vec![0.0; states];
    for subject in subjects {
        for record in &subject.records {
            scored += 1;
            certainty += record.smoothed.iter().copied().fold(0.0, f64::max);
            if let Some(z) = record.pseudo_residual {
                residuals.push(z);
            }
        }
        for (a, b) in occupancy.iter_mut().zip(&subject.expected_occupancy) {
            *a += b;
        }
    }
    let n = residuals.len();
    let (mean, sd, ks) = if n > 1 {
        let mean = residuals.iter().sum::<f64>() / n as f64;
        let sd =
            (residuals.iter().map(|z| (z - mean).powi(2)).sum::<f64>() / (n as f64 - 1.0)).sqrt();
        let mut sorted = residuals.clone();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let cdf = |z: f64| 0.5 * (1.0 + erf(z / std::f64::consts::SQRT_2));
        let ks = sorted
            .iter()
            .enumerate()
            .map(|(i, z)| {
                let f = cdf(*z);
                (f - i as f64 / n as f64)
                    .abs()
                    .max((f - (i as f64 + 1.0) / n as f64).abs())
            })
            .fold(0.0, f64::max);
        (Some(mean), Some(sd), Some(ks))
    } else {
        (None, None, None)
    };
    DecodingSummary {
        scored_records: scored,
        pseudo_residuals: n,
        pseudo_residual_mean: mean,
        pseudo_residual_sd: sd,
        ks_statistic: ks,
        mean_decoding_certainty: if scored > 0 {
            certainty / scored as f64
        } else {
            f64::NAN
        },
        expected_occupancy: occupancy,
    }
}

/// The error function (Abramowitz and Stegun 7.1.26 is too coarse for a KS statistic; this is the
/// series/continued-fraction form accurate to about 1e-15).
fn erf(x: f64) -> f64 {
    let ax = x.abs();
    let value = if ax < 2.5 {
        let mut sum = ax;
        let mut term = ax;
        let mut n = 0.0;
        while term.abs() > 1e-17 * sum.abs() {
            n += 1.0;
            term *= -ax * ax / n;
            sum += term / (2.0 * n + 1.0);
            if n > 200.0 {
                break;
            }
        }
        2.0 / std::f64::consts::PI.sqrt() * sum
    } else {
        // Continued fraction for erfc.
        let mut f = 0.0;
        for k in (1..60).rev() {
            f = k as f64 / 2.0 / (ax + f);
        }
        1.0 - math::exp(-ax * ax) / (std::f64::consts::PI.sqrt() * (ax + f))
    };
    if x < 0.0 {
        -value
    } else {
        value
    }
}

/// Decodes a whole population at the conditional modes of a population evaluation at the model's
/// current parameters (a fitted model, for a fit result).
pub fn decode_population(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    model_hash: &str,
    seed: u64,
) -> Result<StateDecodingReport> {
    if !model
        .endpoints
        .iter()
        .any(|e| crate::hidden_markov::is_hidden_markov(&e.residual))
    {
        return Err(MantraError::Validation(
            "decode needs a model with a hidden_markov_likelihood endpoint".into(),
        ));
    }
    let evaluation = crate::evaluate_population(model, population, policy)?;
    let mut per_endpoint: BTreeMap<usize, Vec<SubjectDecoding>> = BTreeMap::new();
    for subject in &evaluation.subjects {
        let events = population
            .subjects
            .iter()
            .find(|s| s.subject == subject.subject)
            .ok_or_else(|| {
                MantraError::Validation("evaluated subject missing from the population".into())
            })?;
        for (index, decoding) in
            decode_subject(model, events, &subject.eta, policy.generic_ode_solver, seed)?
        {
            per_endpoint.entry(index).or_default().push(decoding);
        }
    }
    let endpoints = per_endpoint
        .into_iter()
        .map(|(index, subjects)| {
            let chain =
                crate::hidden_markov::chain(&model.endpoints[index].residual).expect("chain");
            let states: Vec<SemanticId> = chain
                .hidden_markov
                .as_ref()
                .expect("chain")
                .states
                .iter()
                .map(|s| s.id.clone())
                .collect();
            EndpointDecoding {
                endpoint: model.endpoints[index].id.clone(),
                summary: summarise(states.len(), &subjects),
                states,
                subjects,
            }
        })
        .collect();
    Ok(StateDecodingReport {
        schema_version: STATE_DECODING_SCHEMA.into(),
        model_id: model.model.id.0.clone(),
        model_hash: model_hash.into(),
        treatment: "conditional modes of the random effects at the model's parameter values; smoothed, \
                    filtered and predicted state probabilities by forward-backward, Viterbi path, forward \
                    pseudo-residuals (Zucchini and MacDonald; randomised within a jump for discrete \
                    emissions, Dunn and Smyth)"
            .into(),
        endpoints,
    })
}
