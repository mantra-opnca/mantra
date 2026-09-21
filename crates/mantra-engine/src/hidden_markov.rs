//! The subject-level hidden-Markov forward algorithm (issue #82, stage 7).
//!
//! A `hidden_markov_likelihood` endpoint is not a sum of per-record terms: the subject's likelihood
//! for that endpoint is `p(y_1..y_T) = sum over state paths`, evaluated here in log space by the
//! forward recursion. The recursion is generic over `DualNumber`, so the value, the eta
//! gradient/Hessian (`SecondOrderDual`) and the third/fourth-order tensors (`HigherOrderDual`) all
//! come from this one function; every derivative site builds duals of its own carrier type and calls
//! [`forward_nll`].
//!
//! The chain advances one step per *scored* record. A missing or excluded record contributes neither
//! an emission nor a transition (the chain continues across the gap); a censored record is an
//! explicit error, as it is for every likelihood without a censored branch.

use std::collections::BTreeMap;

use mantra_model::{
    evaluate_likelihood_expression_forward_with_lag, CensoringLimits, CompiledCustomLikelihood,
    CompiledHmmLogit, DualNumber, LikelihoodFamily, ResidualError, SecondOrderDual,
};
use mantra_types::{MantraError, Result, SemanticId};

use crate::{Prediction, PredictionRecordState};

/// The compiled chain of `residual` when it is a hidden-Markov likelihood.
pub(crate) fn chain(residual: &ResidualError) -> Option<&CompiledCustomLikelihood> {
    match residual {
        ResidualError::Custom(custom)
            if custom.family == LikelihoodFamily::HiddenMarkovLikelihood =>
        {
            Some(custom)
        }
        _ => None,
    }
}

pub(crate) fn is_hidden_markov(residual: &ResidualError) -> bool {
    chain(residual).is_some()
}

/// The records a chain scores, in the order given: `(position in the input, observation)` for
/// observed records only. Missing and excluded records are skipped (no step); a censored record is
/// an error.
pub(crate) fn scored<'a>(
    predictions: impl IntoIterator<Item = &'a Prediction>,
) -> Result<Vec<(usize, f64)>> {
    let mut rows = Vec::new();
    for (position, prediction) in predictions.into_iter().enumerate() {
        match prediction.record_state {
            PredictionRecordState::Excluded | PredictionRecordState::Missing => continue,
            PredictionRecordState::Censored => {
                return Err(MantraError::Unsupported(
                    "a hidden_markov_likelihood does not define a censored branch; a censored record \
would need each state's CDF mass, so it is rejected rather than dropped or treated as observed"
                        .into(),
                ));
            }
            PredictionRecordState::Observed => {}
        }
        let observation = prediction.observation.ok_or_else(|| {
            MantraError::Validation("an observed record carries no observation value".into())
        })?;
        rows.push((position, observation));
    }
    Ok(rows)
}

/// `ln sum_i exp(t_i)`, shifted by the largest value so nothing overflows.
fn logsumexp<D: DualNumber>(terms: &[D], dimension: usize) -> Result<D> {
    let max = terms
        .iter()
        .map(DualNumber::value)
        .fold(f64::NEG_INFINITY, f64::max);
    let shift = D::constant(max, dimension);
    let mut sum = D::constant(0.0, dimension);
    for term in terms {
        sum = sum.add_owned(&term.subtract(&shift).exp());
    }
    Ok(sum.log()?.add(&shift))
}

/// `ln softmax` of a row of relative logits: `logit_k - logsumexp_j logit_j`.
fn log_softmax<D: DualNumber>(
    logits: &[CompiledHmmLogit],
    custom: &CompiledCustomLikelihood,
    parameters: &BTreeMap<SemanticId, D>,
    dimension: usize,
) -> Result<Vec<D>> {
    let values: Vec<D> = logits
        .iter()
        .map(|logit| match logit {
            CompiledHmmLogit::Constant(value) => Ok(D::constant(*value, dimension)),
            CompiledHmmLogit::Residual(index) => {
                let id = &custom.parameter_ids[*index];
                parameters.get(id).cloned().ok_or_else(|| {
                    MantraError::Validation(format!(
                        "hidden-Markov logit parameter {} has no value",
                        id.0
                    ))
                })
            }
        })
        .collect::<Result<_>>()?;
    let norm = logsumexp(&values, dimension)?;
    Ok(values.iter().map(|v| v.subtract(&norm)).collect())
}

/// `-ln p(y_1..y_T)` of `chain` over `records` (each an observation and the prediction dual it is
/// scored against), with `parameters` holding a dual for every residual parameter id. `dimension`
/// is the dual dimension; `records` empty scores zero.
#[allow(clippy::needless_range_loop)]
pub(crate) fn forward_nll<D: DualNumber>(
    chain: &CompiledCustomLikelihood,
    records: &[(f64, D)],
    parameters: &BTreeMap<SemanticId, D>,
    dimension: usize,
) -> Result<D> {
    let hmm = chain.hidden_markov.as_ref().ok_or_else(|| {
        MantraError::Validation("the likelihood is not a hidden-Markov chain".into())
    })?;
    if records.is_empty() {
        return Ok(D::constant(0.0, dimension));
    }
    let states = hmm.states.len();
    let log_initial = log_softmax(&hmm.initial, chain, parameters, dimension)?;
    let log_transition: Vec<Vec<D>> = hmm
        .transition
        .iter()
        .map(|row| log_softmax(row, chain, parameters, dimension))
        .collect::<Result<_>>()?;
    let definitions = BTreeMap::new();
    let emission_nll = |record: &(f64, D), state: usize| -> Result<D> {
        evaluate_likelihood_expression_forward_with_lag(
            &hmm.states[state].emission.observed_nll,
            &definitions,
            parameters,
            &record.1,
            Some(record.0),
            CensoringLimits::NONE,
            None,
        )
    };
    let mut alpha: Vec<D> = Vec::with_capacity(states);
    for (k, initial) in log_initial.iter().enumerate() {
        alpha.push(initial.subtract(&emission_nll(&records[0], k)?));
    }
    for record in &records[1..] {
        let mut next = Vec::with_capacity(states);
        for k in 0..states {
            let arrivals: Vec<D> = (0..states)
                .map(|j| alpha[j].add(&log_transition[j][k]))
                .collect();
            next.push(logsumexp(&arrivals, dimension)?.subtract(&emission_nll(record, k)?));
        }
        alpha = next;
    }
    Ok(logsumexp(&alpha, dimension)?.scale(-1.0))
}

/// Constant duals of dimension `dimension` for every residual parameter of `chain`.
pub(crate) fn constant_parameters(
    chain: &CompiledCustomLikelihood,
    dimension: usize,
) -> BTreeMap<SemanticId, SecondOrderDual> {
    chain
        .parameter_ids
        .iter()
        .zip(&chain.parameter_values)
        .map(|(id, value)| (id.clone(), SecondOrderDual::constant(*value, dimension)))
        .collect()
}

/// The value of every hidden-Markov endpoint's forward marginal over `predictions`, summed. Records
/// of other endpoints are ignored (their per-record scores are added by the caller).
pub(crate) fn value_for_plan(
    model: &mantra_model::ExecutableModelPlan,
    predictions: &[Prediction],
) -> Result<f64> {
    let mut total = 0.0;
    for (index, endpoint) in model.endpoints.iter().enumerate() {
        let Some(chain) = chain(&endpoint.residual) else {
            continue;
        };
        let members: Vec<&Prediction> =
            predictions.iter().filter(|p| p.endpoint == index).collect();
        let records: Vec<(f64, SecondOrderDual)> = scored(members.iter().copied())?
            .into_iter()
            .map(|(i, y)| (y, SecondOrderDual::constant(members[i].prediction, 0)))
            .collect();
        total += forward_nll(chain, &records, &constant_parameters(chain, 0), 0)?.value;
    }
    Ok(total)
}

/// Value, eta gradient and eta Hessian (dimension `q`) of every hidden-Markov endpoint's forward
/// marginal, from the second-order prediction sensitivities. Other endpoints' records are ignored.
#[allow(clippy::type_complexity, clippy::needless_range_loop)]
pub(crate) fn eta_second_order(
    model: &mantra_model::ExecutableModelPlan,
    sensitivities: &[crate::PredictionSecondOrderSensitivity],
    q: usize,
) -> Result<(f64, Vec<f64>, Vec<Vec<f64>>)> {
    let mut value = 0.0;
    let mut gradient = vec![0.0; q];
    let mut hessian = vec![vec![0.0; q]; q];
    for (index, endpoint) in model.endpoints.iter().enumerate() {
        let Some(chain) = chain(&endpoint.residual) else {
            continue;
        };
        let members: Vec<&crate::PredictionSecondOrderSensitivity> = sensitivities
            .iter()
            .filter(|s| s.prediction.endpoint == index)
            .collect();
        let records: Vec<(f64, SecondOrderDual)> = scored(members.iter().map(|s| &s.prediction))?
            .into_iter()
            .map(|(i, y)| {
                let s = members[i];
                (
                    y,
                    SecondOrderDual {
                        value: s.prediction.prediction,
                        gradient: s.eta_gradient.clone(),
                        hessian: s.eta_hessian.clone(),
                    },
                )
            })
            .collect();
        let total = forward_nll(chain, &records, &constant_parameters(chain, q), q)?;
        value += total.value;
        for i in 0..q {
            gradient[i] += total.gradient[i];
            for j in 0..q {
                hessian[i][j] += total.hessian[i][j];
            }
        }
    }
    Ok((value, gradient, hessian))
}

/// Value and eta gradient (dimension `q`) from first-order sensitivities: the forward marginal's
/// gradient by `SecondOrderDual` with the (unused) Hessian carried as zeros.
pub(crate) fn eta_first_order(
    model: &mantra_model::ExecutableModelPlan,
    sensitivities: &[crate::PredictionSensitivity],
    q: usize,
) -> Result<(f64, Vec<f64>)> {
    let mut value = 0.0;
    let mut gradient = vec![0.0; q];
    for (index, endpoint) in model.endpoints.iter().enumerate() {
        let Some(chain) = chain(&endpoint.residual) else {
            continue;
        };
        let members: Vec<&crate::PredictionSensitivity> = sensitivities
            .iter()
            .filter(|s| s.prediction.endpoint == index)
            .collect();
        let records: Vec<(f64, SecondOrderDual)> = scored(members.iter().map(|s| &s.prediction))?
            .into_iter()
            .map(|(i, y)| {
                let s = members[i];
                let mut dual = SecondOrderDual::constant(s.prediction.prediction, q);
                dual.gradient = s.eta_derivatives.clone();
                (y, dual)
            })
            .collect();
        let total = forward_nll(chain, &records, &constant_parameters(chain, q), q)?;
        value += total.value;
        for (g, d) in gradient.iter_mut().zip(&total.gradient) {
            *g += d;
        }
    }
    Ok((value, gradient))
}

/// One record's prediction with its `[fixed_log; latent]` gradient and Hessian, as the eta-only and
/// the occasion-aware second-order passes both produce them.
pub(crate) struct JointRow<'a> {
    pub prediction: &'a Prediction,
    pub gradient: &'a [f64],
    pub hessian: &'a [Vec<f64>],
}

/// Value, gradient and Hessian in the joint `[fixed_log; residual_log; eta]` coordinate (dimension
/// `p + r + q`) of every hidden-Markov endpoint's forward marginal. Predictions carry their
/// `[fixed; eta]` derivatives (mapped into the joint layout); each residual parameter is a dual on
/// its own chart, exactly as the per-record joint path chains it.
#[allow(clippy::type_complexity, clippy::needless_range_loop)]
pub(crate) fn joint_second_order(
    model: &mantra_model::ExecutableModelPlan,
    sensitivities: &[JointRow<'_>],
    p: usize,
    r: usize,
    q: usize,
) -> Result<(f64, Vec<f64>, Vec<Vec<f64>>)> {
    let n = p + r + q;
    let chart = model.residual_chart_derivatives();
    let struct_index = |k: usize| if k < p { k } else { p + r + (k - p) };
    let mut value = 0.0;
    let mut gradient = vec![0.0; n];
    let mut hessian = vec![vec![0.0; n]; n];
    for (index, endpoint) in model.endpoints.iter().enumerate() {
        let Some(chain) = chain(&endpoint.residual) else {
            continue;
        };
        let mut parameters = BTreeMap::new();
        for (local, (id, natural)) in chain
            .parameter_ids
            .iter()
            .zip(&chain.parameter_values)
            .enumerate()
        {
            let a = endpoint.residual_range.start + local;
            let mut dual = SecondOrderDual::constant(*natural, n);
            dual.gradient[p + a] = chart[a].0;
            dual.hessian[p + a][p + a] = chart[a].1;
            parameters.insert(id.clone(), dual);
        }
        let members: Vec<&JointRow<'_>> = sensitivities
            .iter()
            .filter(|s| s.prediction.endpoint == index)
            .collect();
        let records: Vec<(f64, SecondOrderDual)> = scored(members.iter().map(|s| s.prediction))?
            .into_iter()
            .map(|(i, y)| {
                let s = members[i];
                let mut dual = SecondOrderDual::constant(s.prediction.prediction, n);
                for a in 0..p + q {
                    dual.gradient[struct_index(a)] = s.gradient[a];
                    for b in 0..p + q {
                        dual.hessian[struct_index(a)][struct_index(b)] = s.hessian[a][b];
                    }
                }
                (y, dual)
            })
            .collect();
        let total = forward_nll(chain, &records, &parameters, n)?;
        value += total.value;
        for i in 0..n {
            gradient[i] += total.gradient[i];
            for j in 0..n {
                hessian[i][j] += total.hessian[i][j];
            }
        }
    }
    Ok((value, gradient, hessian))
}

/// Directional derivatives, one per entry of `directions` (each of length `p + r + q`, in the
/// `[fixed_log; residual; eta]` coordinate), of every hidden-Markov endpoint's forward marginal.
/// The dual dimension is the number of directions: a prediction's gradient is its directional
/// derivatives, a residual parameter's is `chart' * direction[p + a]`.
pub(crate) fn directional(
    model: &mantra_model::ExecutableModelPlan,
    sensitivities: &[crate::PredictionDirectionalSensitivity],
    directions: &[Vec<f64>],
    p: usize,
) -> Result<Vec<f64>> {
    let m = directions.len();
    let chart = model.residual_chart_derivatives();
    let mut result = vec![0.0; m];
    for (index, endpoint) in model.endpoints.iter().enumerate() {
        let Some(chain) = chain(&endpoint.residual) else {
            continue;
        };
        let mut parameters = BTreeMap::new();
        for (local, (id, natural)) in chain
            .parameter_ids
            .iter()
            .zip(&chain.parameter_values)
            .enumerate()
        {
            let a = endpoint.residual_range.start + local;
            let mut dual = SecondOrderDual::constant(*natural, m);
            for (d, direction) in directions.iter().enumerate() {
                dual.gradient[d] = chart[a].0 * direction[p + a];
            }
            parameters.insert(id.clone(), dual);
        }
        let members: Vec<&crate::PredictionDirectionalSensitivity> = sensitivities
            .iter()
            .filter(|s| s.prediction.endpoint == index)
            .collect();
        let records: Vec<(f64, SecondOrderDual)> = scored(members.iter().map(|s| &s.prediction))?
            .into_iter()
            .map(|(i, y)| {
                let mut dual = SecondOrderDual::constant(members[i].prediction.prediction, m);
                dual.gradient = members[i].directional_derivatives.clone();
                (y, dual)
            })
            .collect();
        let total = forward_nll(chain, &records, &parameters, m)?;
        for (r, g) in result.iter_mut().zip(&total.gradient) {
            *r += g;
        }
    }
    Ok(result)
}

/// The mixed second derivative `d/dv [d nll / d eta_k]` (`v` a fixed-effect direction) of every
/// hidden-Markov endpoint's forward marginal. The carrier is `q` eta columns plus the direction
/// column; only the `(eta_k, v)` Hessian entries are read, and those need just each prediction's
/// eta gradient, direction derivative and eta-direction cross term.
pub(crate) fn eta_theta_cross(
    model: &mantra_model::ExecutableModelPlan,
    sensitivities: &[crate::PredictionConditionalModeDirectionalSensitivity],
    q: usize,
) -> Result<Vec<f64>> {
    let mut cross = vec![0.0; q];
    for (index, endpoint) in model.endpoints.iter().enumerate() {
        let Some(chain) = chain(&endpoint.residual) else {
            continue;
        };
        let members: Vec<&crate::PredictionConditionalModeDirectionalSensitivity> = sensitivities
            .iter()
            .filter(|s| s.prediction.endpoint == index)
            .collect();
        let records: Vec<(f64, SecondOrderDual)> = scored(members.iter().map(|s| &s.prediction))?
            .into_iter()
            .map(|(i, y)| {
                let s = members[i];
                let mut dual = SecondOrderDual::constant(s.prediction.prediction, q + 1);
                for k in 0..q {
                    dual.gradient[k] = s.eta_gradient[k];
                    dual.hessian[k][q] = s.eta_theta_directional_cross[k];
                    dual.hessian[q][k] = s.eta_theta_directional_cross[k];
                }
                dual.gradient[q] = s.theta_directional_derivative;
                (y, dual)
            })
            .collect();
        let total = forward_nll(chain, &records, &constant_parameters(chain, q + 1), q + 1)?;
        for (k, c) in cross.iter_mut().enumerate() {
            *c += total.hessian[k][q];
        }
    }
    Ok(cross)
}

/// What the checkpointed adjoint needs from a hidden-Markov endpoint before its backward sweep: the
/// subject-level `d nll / d prediction` of every scored record (the cotangent seed, which for a chain
/// depends on every record and so cannot be produced record by record), and the residual-coordinate
/// gradient.
pub(crate) struct AdjointSeed {
    /// `(source_row, endpoint)` -> `d nll / d prediction` for a scored hidden-Markov record.
    pub prediction_gradient: std::collections::HashMap<(usize, usize), f64>,
    /// `(plan-wide residual coordinate, d nll / d coordinate)`.
    pub residual_gradient: Vec<(usize, f64)>,
}

pub(crate) fn adjoint_seed(
    model: &mantra_model::ExecutableModelPlan,
    predictions: &[Prediction],
) -> Result<AdjointSeed> {
    let chart = model.residual_chart_derivatives();
    let mut seed = AdjointSeed {
        prediction_gradient: std::collections::HashMap::new(),
        residual_gradient: Vec::new(),
    };
    for (index, endpoint) in model.endpoints.iter().enumerate() {
        let Some(chain) = chain(&endpoint.residual) else {
            continue;
        };
        let members: Vec<&Prediction> =
            predictions.iter().filter(|p| p.endpoint == index).collect();
        let rows = scored(members.iter().copied())?;
        let params = chain.parameter_ids.len();
        let dimension = rows.len() + params;
        let mut parameters = BTreeMap::new();
        for (local, (id, natural)) in chain
            .parameter_ids
            .iter()
            .zip(&chain.parameter_values)
            .enumerate()
        {
            let a = endpoint.residual_range.start + local;
            let mut dual = SecondOrderDual::constant(*natural, dimension);
            dual.gradient[rows.len() + local] = chart[a].0;
            parameters.insert(id.clone(), dual);
        }
        let records: Vec<(f64, SecondOrderDual)> = rows
            .iter()
            .enumerate()
            .map(|(t, (i, y))| {
                let mut dual = SecondOrderDual::constant(members[*i].prediction, dimension);
                dual.gradient[t] = 1.0;
                (*y, dual)
            })
            .collect();
        let total = forward_nll(chain, &records, &parameters, dimension)?;
        for (t, (i, _)) in rows.iter().enumerate() {
            seed.prediction_gradient
                .insert((members[*i].source_row, index), total.gradient[t]);
        }
        for local in 0..params {
            seed.residual_gradient.push((
                endpoint.residual_range.start + local,
                total.gradient[rows.len() + local],
            ));
        }
    }
    Ok(seed)
}

/// Rejects a hidden-Markov endpoint in the arrow-structured (block-eliminated, washout-truncated)
/// occasion paths. Those assume each occasion's random effects couple to the rest of the subject
/// only through the shared eta block; a hidden chain couples every pair of records, hence every pair
/// of occasion blocks, so the truncation would silently drop real curvature.
pub(crate) fn reject_arrow_structured(
    model: &mantra_model::ExecutableModelPlan,
    context: &str,
) -> Result<()> {
    if model
        .endpoints
        .iter()
        .any(|endpoint| is_hidden_markov(&endpoint.residual))
    {
        return Err(MantraError::Unsupported(format!(
            "{context} assumes occasion blocks couple only through the shared eta block, but a \
hidden_markov_likelihood couples every pair of records across occasions; use the dense \
occasion-aware carrier"
        )));
    }
    Ok(())
}

/// `softmax` of a row of compiled relative logits at the chain's current natural parameter values.
pub(crate) fn probabilities(
    chain: &CompiledCustomLikelihood,
    logits: &[CompiledHmmLogit],
) -> Vec<f64> {
    let values: Vec<f64> = logits
        .iter()
        .map(|logit| match logit {
            CompiledHmmLogit::Constant(value) => *value,
            CompiledHmmLogit::Residual(index) => chain.parameter_values[*index],
        })
        .collect();
    let max = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let total: f64 = values.iter().map(|v| (v - max).exp()).sum();
    values.iter().map(|v| (v - max).exp() / total).collect()
}

/// A sampler for one chain: draws the latent path record by record and each record's emission from
/// the current state's own stand-alone likelihood. One step per scored record, mirroring the
/// likelihood's skip rule exactly.
pub(crate) struct ChainSampler {
    chain: CompiledCustomLikelihood,
    emissions: Vec<ResidualError>,
    initial: Vec<f64>,
    transition: Vec<Vec<f64>>,
    state: Option<usize>,
}

impl ChainSampler {
    pub(crate) fn new(chain: &CompiledCustomLikelihood) -> Result<Self> {
        let hmm = chain.hidden_markov.as_ref().ok_or_else(|| {
            MantraError::Validation("the likelihood is not a hidden-Markov chain".into())
        })?;
        Ok(Self {
            emissions: hmm
                .states
                .iter()
                .map(|state| ResidualError::Custom(state.emission.clone()))
                .collect(),
            initial: probabilities(chain, &hmm.initial),
            transition: hmm
                .transition
                .iter()
                .map(|row| probabilities(chain, row))
                .collect(),
            chain: chain.clone(),
            state: None,
        })
    }

    fn pick(probabilities: &[f64], u: f64) -> usize {
        let mut cumulative = 0.0;
        for (k, p) in probabilities.iter().enumerate() {
            cumulative += p;
            if u < cumulative {
                return k;
            }
        }
        probabilities.len() - 1
    }

    /// Advances the chain one step and draws the record's observation; returns it with the id of
    /// the state that emitted it.
    pub(crate) fn draw(
        &mut self,
        prediction: f64,
        rng: &mut crate::rng::KeyedRng,
    ) -> Result<(f64, SemanticId)> {
        let next = match self.state {
            None => Self::pick(&self.initial, rng.sample_uniform()),
            Some(current) => Self::pick(&self.transition[current], rng.sample_uniform()),
        };
        self.state = Some(next);
        let value =
            crate::simulate::sample_observation_noise(&self.emissions[next], prediction, rng)?;
        let id = self.chain.hidden_markov.as_ref().expect("checked").states[next]
            .id
            .clone();
        Ok((value, id))
    }
}
