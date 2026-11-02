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

use mantra_types::math;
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

/// What a scored record tells the chain: an observed value, or a censoring limit (a value known only
/// to lie beyond it). A censored record still steps the chain; its emission is the state's own
/// censored-branch mass.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Obs {
    pub value: Option<f64>,
    pub limits: CensoringLimits,
    /// The record's time, from which the gap since the previous scored record is read.
    pub time: f64,
}

/// The records a chain scores, in the order given: `(position in the input, observation)` for observed
/// and censored records. Missing and excluded records are skipped (no step).
pub(crate) fn scored<'a>(
    predictions: impl IntoIterator<Item = &'a Prediction>,
) -> Result<Vec<(usize, Obs)>> {
    let mut rows = Vec::new();
    for (position, prediction) in predictions.into_iter().enumerate() {
        let obs = match prediction.record_state {
            PredictionRecordState::Excluded | PredictionRecordState::Missing => continue,
            PredictionRecordState::Censored => {
                let limits = prediction.censoring();
                if limits.direction().is_none() {
                    return Err(MantraError::Validation(
                        "a censored record carries no censoring limit".into(),
                    ));
                }
                Obs {
                    value: None,
                    limits,
                    time: prediction.time,
                }
            }
            PredictionRecordState::Aggregate => {
                return Err(MantraError::Unsupported(format!(
                    "a hidden_markov_likelihood cannot score an aggregate (summary-statistic) record (issue #206): source row {} summarizes an underlying sample, and the forward algorithm's emissions are per-observation",
                    prediction.source_row
                )))
            }
            PredictionRecordState::Observed => Obs {
                value: Some(prediction.observation.ok_or_else(|| {
                    MantraError::Validation(
                        "an observed record carries no observation value".into(),
                    )
                })?),
                limits: CensoringLimits::NONE,
                time: prediction.time,
            },
        };
        rows.push((position, obs));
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

/// `g(dt)` of a gap term. A non-positive gap under `log` (two records at one time) is an explicit
/// error, never a silent zero.
pub(crate) fn gap_value(transform: mantra_model::LagTransform, dt: f64) -> Result<f64> {
    use mantra_model::LagTransform;
    match transform {
        LagTransform::Identity => Ok(dt),
        LagTransform::Log if dt > 0.0 => Ok(math::ln(dt)),
        LagTransform::Log1p if dt > -1.0 => Ok(math::ln_1p(dt)),
        _ => Err(MantraError::Numerical(format!(
            "a hidden-Markov gap term received the gap {dt}, outside the domain of its transform"
        ))),
    }
}

/// The transition rows' relative logits at gap `dt`: each base logit plus its gap terms.
fn gap_logit_rows<D: DualNumber>(
    chain: &CompiledCustomLikelihood,
    parameters: &BTreeMap<SemanticId, D>,
    dt: f64,
    dimension: usize,
) -> Result<Vec<Vec<D>>> {
    let hmm = chain.hidden_markov.as_ref().expect("a hidden-Markov chain");
    let lookup = |logit: &CompiledHmmLogit| -> Result<D> {
        match logit {
            CompiledHmmLogit::Constant(v) => Ok(D::constant(*v, dimension)),
            CompiledHmmLogit::Residual(i) => parameters
                .get(&chain.parameter_ids[*i])
                .cloned()
                .ok_or_else(|| MantraError::Validation("hidden-Markov logit has no value".into())),
        }
    };
    let mut rows = Vec::with_capacity(hmm.transition.len());
    for (j, row) in hmm.transition.iter().enumerate() {
        let mut values = Vec::with_capacity(row.len());
        for (k, logit) in row.iter().enumerate() {
            let mut value = lookup(logit)?;
            for term in &hmm.transition_gap[j][k] {
                let g = D::constant(gap_value(term.transform, dt)?, dimension);
                let coefficient = match term.coefficient {
                    mantra_model::CompiledLagCoefficient::Constant(v) => D::constant(v, dimension),
                    mantra_model::CompiledLagCoefficient::Residual(i) => parameters
                        .get(&chain.parameter_ids[i])
                        .cloned()
                        .ok_or_else(|| {
                            MantraError::Validation(
                                "hidden-Markov gap coefficient has no value".into(),
                            )
                        })?,
                };
                value = value.add(&coefficient.multiply(&g));
            }
            values.push(value);
        }
        rows.push(values);
    }
    Ok(rows)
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
    log_softmax_values(&values, dimension)
}

fn log_softmax_values<D: DualNumber>(values: &[D], dimension: usize) -> Result<Vec<D>> {
    let norm = logsumexp(values, dimension)?;
    Ok(values.iter().map(|v| v.subtract(&norm)).collect())
}

/// The continuous-time generator matrix `Q` (issue #82, stage 8f): `Q[i][j]` (`i != j`) is the
/// declared rate `i -> j`; `Q[i][i]` is `-sum` of that row, so every row sums to exactly zero by
/// construction (never separately declared or validated -- it cannot drift from the rates it is
/// built from). Does not depend on `dt`, so the caller builds it once per subject, not once per
/// step.
fn generator_matrix<D: DualNumber>(
    chain: &CompiledCustomLikelihood,
    parameters: &BTreeMap<SemanticId, D>,
    dimension: usize,
) -> Result<crate::hidden_markov_generator::Mat<D>> {
    let hmm = chain.hidden_markov.as_ref().expect("a hidden-Markov chain");
    let n = hmm.states.len();
    let lookup = |logit: &CompiledHmmLogit| -> Result<D> {
        match logit {
            CompiledHmmLogit::Constant(value) => Ok(D::constant(*value, dimension)),
            CompiledHmmLogit::Residual(index) => {
                let id = &chain.parameter_ids[*index];
                parameters.get(id).cloned().ok_or_else(|| {
                    MantraError::Validation(format!(
                        "hidden-Markov generator rate parameter {} has no value",
                        id.0
                    ))
                })
            }
        }
    };
    let mut q: Vec<Vec<D>> = Vec::with_capacity(n);
    for i in 0..n {
        let mut row = Vec::with_capacity(n);
        let mut row_sum = D::constant(0.0, dimension);
        for j in 0..n {
            if i == j {
                row.push(D::constant(0.0, dimension)); // placeholder; overwritten below.
                continue;
            }
            let rate = lookup(&hmm.transition_rates[i][j])?;
            row_sum = row_sum.add(&rate);
            row.push(rate);
        }
        row[i] = row_sum.scale(-1.0);
        q.push(row);
    }
    Ok(q)
}

/// `ln [exp(Q dt)][from][to]` for every `(from, to)` pair, at the gap `dt` since the previous scored
/// record (issue #82, stage 8f). Recomputed at every step (unlike `Q` itself): `exp(Q dt)` is
/// `dt`-dependent by construction, the continuous-time analogue of a discrete chain's own
/// gap-dependent transition logits.
fn continuous_time_log_transition<D: DualNumber>(
    q: &crate::hidden_markov_generator::Mat<D>,
    dt: f64,
) -> Result<Vec<Vec<D>>> {
    // `!(dt > 0.0)` (not `dt <= 0.0`) deliberately: this must also catch `dt = NaN`, which is
    // neither `> 0.0` nor `<= 0.0` under IEEE-754 comparison.
    #[allow(clippy::neg_cmp_op_on_partial_ord)]
    if !(dt > 0.0) {
        return Err(MantraError::Numerical(format!(
            "a hidden-Markov continuous-time chain received a non-positive gap {dt} between scored \
records"
        )));
    }
    let qt: Vec<Vec<D>> = q
        .iter()
        .map(|row| row.iter().map(|entry| entry.scale(dt)).collect())
        .collect();
    let p = crate::hidden_markov_generator::matrix_exp_dual(&qt)?;
    let n = p.len();
    let mut rows = Vec::with_capacity(n);
    for row in p.iter().take(n) {
        let mut out_row = Vec::with_capacity(n);
        for entry in row.iter().take(n) {
            out_row.push(entry.log()?);
        }
        rows.push(out_row);
    }
    Ok(rows)
}

/// `-ln p(y_1..y_T)` of `chain` over `records` (each an observation and the prediction dual it is
/// scored against), with `parameters` holding a dual for every residual parameter id. `dimension`
/// is the dual dimension; `records` empty scores zero.
#[allow(clippy::needless_range_loop)]
pub(crate) fn forward_nll<D: DualNumber>(
    chain: &CompiledCustomLikelihood,
    records: &[(Obs, D)],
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
    // A continuous-time chain's `Q` does not depend on `dt`, so it is built once per subject; its
    // `exp(Q dt)` is rebuilt every step below (issue #82, stage 8f). A discrete chain's own
    // `log_transition` is likewise built once and reused unless a step has its own gap terms. A
    // continuous-time chain's `hmm.transition` rows are present but empty (one per state, not
    // genuinely absent -- `build()` initializes every discrete row unconditionally), so this must
    // be skipped rather than computed and discarded: `log_softmax` of an empty row is `log(0)`, a
    // domain error, not an empty (and therefore harmless-if-unused) result.
    let generator: Option<crate::hidden_markov_generator::Mat<D>> = if hmm.is_continuous_time() {
        Some(generator_matrix(chain, parameters, dimension)?)
    } else {
        None
    };
    let log_transition: Vec<Vec<D>> = if hmm.is_continuous_time() {
        Vec::new()
    } else {
        hmm.transition
            .iter()
            .map(|row| log_softmax(row, chain, parameters, dimension))
            .collect::<Result<_>>()?
    };
    let definitions = BTreeMap::new();
    let emission_nll = |record: &(Obs, D), state: usize| -> Result<D> {
        let emission = &hmm.states[state].emission;
        let (expression, observation) = match record.0.value {
            Some(y) => (&emission.observed_nll, Some(y)),
            None => {
                let direction = record.0.limits.direction().ok_or_else(|| {
                    MantraError::Validation("a censored record carries no censoring limit".into())
                })?;
                (emission.censored_slot(direction)?, None)
            }
        };
        evaluate_likelihood_expression_forward_with_lag(
            expression,
            &definitions,
            parameters,
            &record.1,
            observation,
            record.0.limits,
            None,
        )
    };
    let mut alpha: Vec<D> = Vec::with_capacity(states);
    for (k, initial) in log_initial.iter().enumerate() {
        alpha.push(initial.subtract(&emission_nll(&records[0], k)?));
    }
    for (step, record) in records[1..].iter().enumerate() {
        let step_rows: Option<Vec<Vec<D>>> = if let Some(q) = &generator {
            let dt = record.0.time - records[step].0.time;
            Some(continuous_time_log_transition(q, dt)?)
        } else if hmm.has_gap_terms() {
            let dt = record.0.time - records[step].0.time;
            let rows = gap_logit_rows(chain, parameters, dt, dimension)?;
            Some(
                rows.iter()
                    .map(|row| log_softmax_values(row, dimension))
                    .collect::<Result<_>>()?,
            )
        } else {
            None
        };
        let log_transition = step_rows.as_ref().unwrap_or(&log_transition);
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
        let records: Vec<(Obs, SecondOrderDual)> = scored(members.iter().copied())?
            .into_iter()
            .map(|(i, y)| (y, SecondOrderDual::constant(members[i].prediction, 0)))
            .collect();
        total += forward_nll(chain, &records, &constant_parameters(chain, 0), 0)?.value;
    }
    Ok(total)
}

/// Value, eta gradient and eta Hessian (dimension `q`) of every hidden-Markov endpoint's forward
/// marginal, from the second-order prediction sensitivities. Other endpoints' records are ignored.
/// Each endpoint's marginal is also recorded in `endpoints`.
#[allow(clippy::type_complexity, clippy::needless_range_loop)]
pub(crate) fn eta_second_order(
    model: &mantra_model::ExecutableModelPlan,
    sensitivities: &[crate::PredictionSecondOrderSensitivity],
    q: usize,
    endpoints: &mut crate::objective_decomposition::EndpointTerms,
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
        let records: Vec<(Obs, SecondOrderDual)> = scored(members.iter().map(|s| &s.prediction))?
            .into_iter()
            .map(|(i, y)| {
                let s = members[i];
                (
                    y,
                    SecondOrderDual {
                        value: s.prediction.prediction,
                        gradient: s.eta_gradient.clone(),
                        hessian: mantra_model::FlatSquare::from_rows(&s.eta_hessian),
                    },
                )
            })
            .collect();
        let total = forward_nll(chain, &records, &constant_parameters(chain, q), q)?;
        value += total.value;
        // The endpoint's term is its forward marginal over every scored record (issue #225).
        endpoints.block(index, total.value, records.len());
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
        let records: Vec<(Obs, SecondOrderDual)> = scored(members.iter().map(|s| &s.prediction))?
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
    pub hessian: std::borrow::Cow<'a, mantra_model::FlatSquare>,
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
        let records: Vec<(Obs, SecondOrderDual)> = scored(members.iter().map(|s| s.prediction))?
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

/// Value and gradient in the joint `[fixed_log; residual_log; eta]` coordinate of every
/// hidden-Markov endpoint's forward marginal, from first-order prediction sensitivities (each row
/// is a prediction with its `[fixed_log; eta]` gradient). Follows `eta_first_order`: the forward
/// recursion runs on `SecondOrderDual` with the unused Hessian carried as zeros, so the gradient is
/// exactly `joint_second_order`'s. A plan without a hidden-Markov endpoint returns zeros without
/// building anything.
#[allow(clippy::type_complexity)]
pub(crate) fn joint_first_order(
    model: &mantra_model::ExecutableModelPlan,
    rows: &[(&Prediction, &[f64])],
    p: usize,
    r: usize,
    q: usize,
) -> Result<(f64, Vec<f64>)> {
    let n = p + r + q;
    if !model
        .endpoints
        .iter()
        .any(|endpoint| chain(&endpoint.residual).is_some())
    {
        return Ok((0.0, vec![0.0; n]));
    }
    let joint: Vec<JointRow<'_>> = rows
        .iter()
        .map(|&(prediction, gradient)| JointRow {
            prediction,
            gradient,
            hessian: std::borrow::Cow::Owned(mantra_model::FlatSquare::zeros(gradient.len())),
        })
        .collect();
    let (value, gradient, _) = joint_second_order(model, &joint, p, r, q)?;
    Ok((value, gradient))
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
        let records: Vec<(Obs, SecondOrderDual)> = scored(members.iter().map(|s| &s.prediction))?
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
        let records: Vec<(Obs, SecondOrderDual)> = scored(members.iter().map(|s| &s.prediction))?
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
        let records: Vec<(Obs, SecondOrderDual)> = rows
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
    let total: f64 = values.iter().map(|v| math::exp(v - max)).sum();
    values.iter().map(|v| math::exp(v - max) / total).collect()
}

/// The natural-scale transition probabilities at gap `dt` (rows sum to one): each base logit plus its
/// gap terms, then softmax -- or, for a continuous-time chain (issue #82, stage 8f), `exp(Q dt)`
/// (`dt = None` reads as `dt = 0`, the identity: only `ChainSampler::new` ever calls this with
/// `None`, as an initial value a continuous-time chain's own `has_gap_terms` guarantees is always
/// discarded in favor of a real `dt` before it is read).
pub(crate) fn transition_probabilities_at(
    chain: &CompiledCustomLikelihood,
    dt: Option<f64>,
) -> Result<Vec<Vec<f64>>> {
    let hmm = chain.hidden_markov.as_ref().expect("a hidden-Markov chain");
    if hmm.is_continuous_time() {
        let dimension = 0;
        let constants: BTreeMap<SemanticId, mantra_model::ForwardValue> = chain
            .parameter_ids
            .iter()
            .zip(&chain.parameter_values)
            .map(|(id, value)| {
                (
                    id.clone(),
                    mantra_model::ForwardValue::constant(*value, dimension),
                )
            })
            .collect();
        let q = generator_matrix(chain, &constants, dimension)?;
        let qt: crate::hidden_markov_generator::Mat<mantra_model::ForwardValue> = q
            .iter()
            .map(|row| {
                row.iter()
                    .map(|entry| entry.scale(dt.unwrap_or(0.0)))
                    .collect()
            })
            .collect();
        let p = crate::hidden_markov_generator::matrix_exp_dual(&qt)?;
        return Ok(p
            .iter()
            .map(|row| row.iter().map(|entry| entry.value).collect())
            .collect());
    }
    let mut rows = Vec::with_capacity(hmm.transition.len());
    for (j, row) in hmm.transition.iter().enumerate() {
        let mut values = Vec::with_capacity(row.len());
        for (k, logit) in row.iter().enumerate() {
            let mut value = match logit {
                CompiledHmmLogit::Constant(v) => *v,
                CompiledHmmLogit::Residual(i) => chain.parameter_values[*i],
            };
            if let Some(dt) = dt {
                for term in &hmm.transition_gap[j][k] {
                    let coefficient = match term.coefficient {
                        mantra_model::CompiledLagCoefficient::Constant(v) => v,
                        mantra_model::CompiledLagCoefficient::Residual(i) => {
                            chain.parameter_values[i]
                        }
                    };
                    value += coefficient * gap_value(term.transform, dt)?;
                }
            }
            values.push(value);
        }
        let max = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let total: f64 = values.iter().map(|v| math::exp(v - max)).sum();
        rows.push(values.iter().map(|v| math::exp(v - max) / total).collect());
    }
    Ok(rows)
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
    previous_time: Option<f64>,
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
            transition: transition_probabilities_at(chain, None)?,
            chain: chain.clone(),
            state: None,
            previous_time: None,
        })
    }

    /// Errors unless every state can score a record censored in `direction`: a template censored
    /// record must be simulable *and* scorable, so a discrete emission (no CDF branch) rejects it.
    pub(crate) fn require_censoring(
        &self,
        direction: mantra_types::CensoringDirection,
    ) -> Result<()> {
        let hmm = self.chain.hidden_markov.as_ref().expect("checked");
        for state in &hmm.states {
            state.emission.censored_slot(direction)?;
        }
        Ok(())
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
        time: f64,
        rng: &mut crate::rng::KeyedRng,
    ) -> Result<(f64, SemanticId)> {
        let next = match self.state {
            None => Self::pick(&self.initial, rng.sample_uniform()),
            Some(current) => {
                let has_gap = self
                    .chain
                    .hidden_markov
                    .as_ref()
                    .is_some_and(|hmm| hmm.has_gap_terms());
                let u = rng.sample_uniform();
                if has_gap {
                    let dt = time - self.previous_time.expect("a previous scored record");
                    let rows = transition_probabilities_at(&self.chain, Some(dt))?;
                    Self::pick(&rows[current], u)
                } else {
                    Self::pick(&self.transition[current], u)
                }
            }
        };
        self.state = Some(next);
        self.previous_time = Some(time);
        let value =
            crate::simulate::sample_observation_noise(&self.emissions[next], prediction, rng)?;
        let id = self.chain.hidden_markov.as_ref().expect("checked").states[next]
            .id
            .clone();
        Ok((value, id))
    }
}
