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
use mantra_model::DualNumber;
use mantra_model::{
    evaluate_likelihood_expression_with_lag, CensoringLimits, CompiledCustomLikelihood,
    CompiledHiddenState, CompiledHmmLogit, CompiledMixedSource, ExecutableModelPlan,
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
    /// The member endpoint the record belongs to, for a shared chain (issue #386); its state
    /// probabilities are the visit's.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub endpoint: Option<SemanticId>,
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
    /// The decodings of the chains several endpoints share (issue #386).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub chains: Vec<ChainDecoding>,
}

/// The decoding of a chain several endpoints share (issue #386): one step per visit, every record
/// of a visit carrying the visit's state probabilities and its own pseudo-residual.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ChainDecoding {
    pub chain: SemanticId,
    pub members: Vec<SemanticId>,
    pub states: Vec<SemanticId>,
    pub summary: DecodingSummary,
    pub subjects: Vec<SubjectDecoding>,
}

fn transition_log_probabilities(
    chain: &CompiledCustomLikelihood,
    logits: &BTreeMap<SemanticId, f64>,
    dt: Option<f64>,
) -> Result<Vec<Vec<f64>>> {
    Ok(
        crate::hidden_markov::transition_probabilities_at(chain, logits, dt)?
            .into_iter()
            .map(|row| row.into_iter().map(math::ln).collect())
            .collect(),
    )
}

fn log_softmax(
    logits: &[CompiledHmmLogit],
    chain: &CompiledCustomLikelihood,
    subject: &BTreeMap<SemanticId, f64>,
) -> Result<Vec<f64>> {
    let values = crate::hidden_markov::natural_logits(chain, logits, subject)?;
    let norm = mantra_types::math::log_sum_exp(&values);
    Ok(values.iter().map(|v| v - norm).collect())
}

/// The standard normal quantile, clamped to `[1e-14, 1 - 1e-14]`: the diagnostics' Acklam
/// approximation (`crate::diagnostics::standard_normal_quantile`), the one copy the engine keeps.
fn probit(p: f64) -> f64 {
    crate::diagnostics::standard_normal_quantile(p.clamp(1e-14, 1.0 - 1e-14))
}

/// The emissions of one member of a chain (the endpoint of a single-endpoint chain).
struct Emissions<'a> {
    states: &'a [CompiledHiddenState],
    parameters: &'a BTreeMap<SemanticId, f64>,
}

impl Emissions<'_> {
    fn nll(
        &self,
        state: usize,
        prediction: f64,
        value: Option<f64>,
        limits: CensoringLimits,
    ) -> Result<f64> {
        let emission = &self.states[state].emission;
        let expression = match value {
            Some(_) => &emission.observed_nll,
            None => emission.censored_slot(limits.direction().ok_or_else(|| {
                MantraError::Validation("a censored record carries no censoring limit".into())
            })?)?,
        };
        evaluate_likelihood_expression_with_lag(
            expression,
            &BTreeMap::new(),
            self.parameters,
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
        let emission = &self.states[state].emission;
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
        let emission = &self.states[state].emission;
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
/// Decodes `subject`'s chain `unit` at random effects `eta`: one step per visit (per scored record
/// of a single-endpoint chain).
fn decode_unit(
    model: &ExecutableModelPlan,
    unit: &crate::hidden_markov::Unit<'_>,
    predictions: &[Prediction],
    subject: &mantra_types::SubjectId,
    eta: &[f64],
    seed: u64,
) -> Result<SubjectDecoding> {
    let chain = unit.tables;
    let hmm = chain.hidden_markov.as_ref().expect("a hidden-Markov chain");
    let k = hmm.states.len();
    let parameters: BTreeMap<SemanticId, f64> = unit.parameters(|_, value, _| value);
    let emissions: Vec<Emissions<'_>> = unit
        .members
        .iter()
        .map(|(_, states)| Emissions {
            states,
            parameters: &parameters,
        })
        .collect();
    let members = unit.select(predictions, |p| p);
    let visits = crate::hidden_markov::Unit::visits(unit, &members)?;
    let t = visits.len();
    // The subject's expression logits (issue #385), from its scored records' state.
    let scored = crate::hidden_markov::Unit::scored_records(&visits, &members);
    let logits = if scored.is_empty() || crate::hidden_markov::logit_states(chain).is_empty() {
        BTreeMap::new()
    } else {
        crate::hidden_markov::subject_logits(chain, unit.label, scored.iter().copied())?
    };
    let log_initial = log_softmax(&hmm.initial, chain, &logits)?;
    let has_gap = hmm.has_gap_terms();
    // The transition into visit i (i >= 1) at its gap since visit i - 1.
    let transitions_into: Vec<Vec<Vec<f64>>> = (0..t)
        .map(|i| {
            let dt = if i == 0 || !has_gap {
                None
            } else {
                Some(visits[i].time - visits[i - 1].time)
            };
            transition_log_probabilities(chain, &logits, dt)
        })
        .collect::<Result<_>>()?;
    // log emission per visit and state: the members' emissions, and a correlated pair's term.
    let correlated = !unit.correlations.is_empty();
    let dual_parameters: BTreeMap<SemanticId, mantra_model::SecondOrderDual> = if correlated {
        let mut duals =
            unit.parameters(|_, value, _| mantra_model::SecondOrderDual::constant(value, 0));
        duals.extend(logits.iter().map(|(id, value)| {
            (
                id.clone(),
                mantra_model::SecondOrderDual::constant(*value, 0),
            )
        }));
        duals
    } else {
        BTreeMap::new()
    };
    let mut log_emission = vec![vec![0.0; k]; t];
    for (i, visit) in visits.iter().enumerate() {
        let duals = if correlated {
            Some(crate::hidden_markov::with_duals(
                std::slice::from_ref(visit),
                |position| {
                    Ok(mantra_model::SecondOrderDual::constant(
                        members[position].prediction,
                        0,
                    ))
                },
            )?)
        } else {
            None
        };
        for s in 0..k {
            let mut nll = 0.0;
            for entry in &visit.entries {
                let row = members[entry.position];
                nll += emissions[entry.member].nll(
                    s,
                    row.prediction,
                    entry.obs.value,
                    entry.obs.limits,
                )?;
            }
            if let Some(duals) = &duals {
                if let Some(term) =
                    crate::hidden_markov::correlations_nll(unit, &duals[0], s, &dual_parameters, 0)?
                {
                    nll += term.value;
                }
            }
            log_emission[i][s] = -nll;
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
                    mantra_types::math::log_sum_exp(
                        &(0..k)
                            .map(|j| previous[j] + transitions_into[i][j][s])
                            .collect::<Vec<_>>(),
                    )
                })
                .collect()
        };
        let norm_prior = mantra_types::math::log_sum_exp(&prior);
        predicted[i] = prior.iter().map(|v| math::exp(v - norm_prior)).collect();
        let joint: Vec<f64> = (0..k).map(|s| prior[s] + log_emission[i][s]).collect();
        let step = mantra_types::math::log_sum_exp(&joint);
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
            log_beta[i][j] = mantra_types::math::log_sum_exp(&terms);
        }
    }
    let mut smoothed = vec![vec![0.0; k]; t];
    for i in 0..t {
        let joint: Vec<f64> = (0..k).map(|s| log_alpha[i][s] + log_beta[i][s]).collect();
        let norm = mantra_types::math::log_sum_exp(&joint);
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
    // Forward pseudo-residuals, one per record: the record's own one-step-ahead predictive CDF
    // `sum_k P(s_t = k | y_1..y_(t-1)) F_k(y)`, its margin within the visit.
    let mut records = Vec::new();
    let mut occupancy = vec![0.0; k];
    for (i, visit) in visits.iter().enumerate() {
        for entry in &visit.entries {
            let row = members[entry.position];
            let emissions = &emissions[entry.member];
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
            records.push(RecordDecoding {
                source_row: row.source_row,
                time: row.time,
                record_state: match row.record_state {
                    PredictionRecordState::Observed => "observed".into(),
                    PredictionRecordState::Censored => "censored".into(),
                    PredictionRecordState::Aggregate
                    | PredictionRecordState::Missing
                    | PredictionRecordState::Excluded => {
                        unreachable!("a decoded record is observed or censored (`scored`)")
                    }
                },
                observation: row.observation,
                prediction: row.prediction,
                predicted: predicted[i].clone(),
                filtered: filtered[i].clone(),
                smoothed: smoothed[i].clone(),
                viterbi: hmm.states[path[i]].id.clone(),
                pseudo_residual,
                endpoint: unit
                    .shared
                    .map(|_| model.endpoints[unit.members[entry.member].0].id.clone()),
            });
        }
        for s in 0..k {
            occupancy[s] += smoothed[i][s];
        }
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

/// One record of a chain's visit with what a declared reference prediction of a hidden-Markov
/// plan reads (issue #405): the visit's prior state probabilities (the chain's initial
/// distribution carried forward by its transitions, no record read) and the record's mean
/// emission in each state at the record's prediction.
#[derive(Debug, Clone, PartialEq)]
pub struct ChainReferenceRecord {
    pub source_row: usize,
    /// The record's endpoint index.
    pub endpoint: usize,
    pub time: f64,
    pub prior: Vec<f64>,
    pub state_means: Vec<f64>,
}

/// [`ChainReferenceRecord`]s of every chain of `subject` at random effects `eta`, keyed as
/// [`decode_subject`] keys its decodings. A state whose emission declares no mean is refused by
/// name: its mean is not the prediction.
pub fn chain_reference(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    generic_ode_solver: mantra_model::GenericOdeSolverPolicy,
) -> Result<Vec<(usize, Vec<ChainReferenceRecord>)>> {
    let predictions = crate::simulate_subject(model, subject, eta, generic_ode_solver)?;
    let mut out = Vec::new();
    for unit in crate::hidden_markov::units(model)
        .into_iter()
        .filter(|unit| unit.geometric.is_none())
    {
        let key = match unit.shared {
            Some(index) => model.endpoints.len() + index,
            None => unit.members[0].0,
        };
        let chain = unit.tables;
        let hmm = chain.hidden_markov.as_ref().expect("a hidden-Markov chain");
        let k = hmm.states.len();
        let parameters: BTreeMap<SemanticId, f64> = unit.parameters(|_, value, _| value);
        let members = unit.select(&predictions, |p| p);
        let visits = crate::hidden_markov::Unit::visits(&unit, &members)?;
        let scored = crate::hidden_markov::Unit::scored_records(&visits, &members);
        let logits = if scored.is_empty() || crate::hidden_markov::logit_states(chain).is_empty() {
            BTreeMap::new()
        } else {
            crate::hidden_markov::subject_logits(chain, unit.label, scored.iter().copied())?
        };
        let log_initial = log_softmax(&hmm.initial, chain, &logits)?;
        let has_gap = hmm.has_gap_terms();
        let mut records = Vec::new();
        let mut previous: Vec<f64> = Vec::new();
        for (i, visit) in visits.iter().enumerate() {
            let log_prior: Vec<f64> = if i == 0 {
                log_initial.clone()
            } else {
                let dt = has_gap.then(|| visits[i].time - visits[i - 1].time);
                let into = transition_log_probabilities(chain, &logits, dt)?;
                (0..k)
                    .map(|s| {
                        mantra_types::math::log_sum_exp(
                            &(0..k).map(|j| previous[j] + into[j][s]).collect::<Vec<_>>(),
                        )
                    })
                    .collect()
            };
            let norm = mantra_types::math::log_sum_exp(&log_prior);
            previous = log_prior.iter().map(|v| v - norm).collect();
            let prior: Vec<f64> = previous.iter().map(|v| math::exp(*v)).collect();
            for entry in &visit.entries {
                let row = members[entry.position];
                let states = unit.members[entry.member].1;
                let mut record = row.likelihood_record();
                record.observation = None;
                record.censoring = CensoringLimits::NONE;
                let state_means = states
                    .iter()
                    .map(|state| {
                        let expression =
                            state
                                .emission
                                .expected_observation
                                .as_ref()
                                .ok_or_else(|| {
                                    MantraError::Unsupported(format!(
                                        "state `{}` of endpoint `{}` emits a law with no declared \
                                     mean, so it has no mean emission to be a reference \
                                     prediction",
                                        state.id.0, model.endpoints[row.endpoint].id.0
                                    ))
                                })?;
                        mantra_model::evaluate_likelihood_expression_for_record(
                            expression,
                            &BTreeMap::new(),
                            &parameters,
                            row.prediction,
                            &record,
                        )
                    })
                    .collect::<Result<Vec<f64>>>()?;
                records.push(ChainReferenceRecord {
                    source_row: row.source_row,
                    endpoint: row.endpoint,
                    time: row.time,
                    prior: prior.clone(),
                    state_means,
                });
            }
        }
        out.push((key, records));
    }
    Ok(out)
}

/// Decodes every chain of `subject` at random effects `eta`: each single-endpoint chain keyed by
/// its endpoint's index, then each shared chain keyed by `endpoints + chain index`.
pub fn decode_subject(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    generic_ode_solver: mantra_model::GenericOdeSolverPolicy,
    seed: u64,
) -> Result<Vec<(usize, SubjectDecoding)>> {
    let predictions = crate::simulate_subject(model, subject, eta, generic_ode_solver)?;
    decode_predictions(model, subject, &predictions, eta, seed)
}

/// [`decode_subject`] on predictions already made, which is how a plan whose predictions also
/// depend on occasion or group effects is decoded.
pub(crate) fn decode_predictions(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    predictions: &[Prediction],
    eta: &[f64],
    seed: u64,
) -> Result<Vec<(usize, SubjectDecoding)>> {
    let mut out = Vec::new();
    for unit in crate::hidden_markov::units(model)
        .into_iter()
        .filter(|unit| unit.geometric.is_none())
    {
        let key = match unit.shared {
            Some(index) => model.endpoints.len() + index,
            None => unit.members[0].0,
        };
        out.push((
            key,
            decode_unit(model, &unit, predictions, &subject.subject, eta, seed)?,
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
        let cdf = |z: f64| 0.5 * (1.0 + mantra_model::special::erf(z / std::f64::consts::SQRT_2));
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

/// Several subjects' decodings, as [`decode_subject`] keys them, grouped into each chain's and
/// summarised.
pub(crate) fn assemble_decodings(
    model: &ExecutableModelPlan,
    decodings: Vec<(usize, SubjectDecoding)>,
) -> (Vec<EndpointDecoding>, Vec<ChainDecoding>) {
    let mut per_endpoint: BTreeMap<usize, Vec<SubjectDecoding>> = BTreeMap::new();
    for (key, decoding) in decodings {
        per_endpoint.entry(key).or_default().push(decoding);
    }
    let state_ids = |chain: &CompiledCustomLikelihood| -> Vec<SemanticId> {
        chain
            .hidden_markov
            .as_ref()
            .expect("chain")
            .states
            .iter()
            .map(|s| s.id.clone())
            .collect()
    };
    let mut endpoints = Vec::new();
    let mut chains = Vec::new();
    for (key, subjects) in per_endpoint {
        if let Some(shared) = key
            .checked_sub(model.endpoints.len())
            .map(|index| &model.hidden_markov_chains[index])
        {
            let states = state_ids(&shared.chain);
            chains.push(ChainDecoding {
                chain: shared.id.clone(),
                members: shared
                    .members
                    .iter()
                    .map(|member| model.endpoints[member.endpoint].id.clone())
                    .collect(),
                summary: summarise(states.len(), &subjects),
                states,
                subjects,
            });
        } else {
            let chain = crate::hidden_markov::chain(&model.endpoints[key].residual).expect("chain");
            let states = state_ids(chain);
            endpoints.push(EndpointDecoding {
                endpoint: model.endpoints[key].id.clone(),
                summary: summarise(states.len(), &subjects),
                states,
                subjects,
            });
        }
    }
    (endpoints, chains)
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
    if model.population_mixture.is_some() {
        return Err(MantraError::Unsupported(
            "decode reads a subject's chain at one set of random effects, and a population_mixture \
             subject has one in each class it can belong to: `mantra diagnostics MODEL EVENTS` \
             gives the decoding in each class, beside the class probabilities"
                .into(),
        ));
    }
    let evaluation = crate::evaluate_population(model, population, policy)?;
    let mut decodings = Vec::new();
    for subject in &evaluation.subjects {
        let events = population
            .subjects
            .iter()
            .find(|s| s.subject == subject.subject)
            .ok_or_else(|| {
                MantraError::Validation("evaluated subject missing from the population".into())
            })?;
        decodings.extend(decode_subject(
            model,
            events,
            &subject.eta,
            policy.generic_ode_solver,
            seed,
        )?);
    }
    let (endpoints, chains) = assemble_decodings(model, decodings);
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
        chains,
    })
}
