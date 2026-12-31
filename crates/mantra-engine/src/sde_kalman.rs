//! The exact likelihood of a plan with process noise (issue #22, the SDE slice): the
//! continuous-discrete Kalman innovation law, `LikelihoodFamily::KalmanInnovation`.
//!
//! For a `generic_ode` proved affine in its state, `dX = (A X + b + u(t)) dt + G dW` with `A`, `b`
//! and `G` constant between events and doses `u` that are deterministic inputs, the state is a
//! Gaussian process whose mean is the deterministic solution `x̄(t)` and whose covariance does not
//! depend on the doses. Records `y_k = h_k' X(t_k) + c_k + e_k`, `e_k ~ N(0, r)`, are therefore
//! one multivariate normal, and its negative log-density is the sum of the one-step-ahead
//! innovation terms `1/2 (ln 2 pi + ln S_k + v_k^2 / S_k)`.
//!
//! The filter is written on the correction to the deterministic mean, `X = x̄ + delta`: between
//! records `delta <- Phi delta`, `P <- Phi P Phi' + Qd`; at a record `v = y - (ŷ + h' delta)`,
//! `S = h' P h + r`, `K = P h / S`, `delta += K v`, `P -= K (P h)'`. `ŷ` is the deterministic
//! kernel's own prediction (the matrix-exponential loop, every dose, route and covariate it
//! carries), so the filter adds only what the noise adds. `Qd` is Van Loan's block exponential
//! on a sub-step `tau = dt / 2^s` with `|A|_inf tau <= 1/2`, then `s` doublings: the single block
//! holds `exp(-A dt)`, which overflows for a stiff gap (the spike measured `2.7e-3` at
//! `ka dt = 36` and non-finite from 720; `validation/differential_classes/notes/sde.md`).
//!
//! Everything is generic over the carrier, so the law's value, gradient, Hessian and third and
//! fourth derivatives come from one implementation seeded at the order a caller needs. The state
//! starts deterministic (`P = 0`) at the subject's state start.
//!
//! What it refuses by name: a plan whose scoring the compiler refused
//! (`mantra_model::process_noise::KalmanScoring::Refused`), a reset, a series covariate (its
//! breakpoints change `A`), a censored or aggregate record, and every fast path that scores a
//! record by itself (`refuse`).

// Small dense matrices over a generic carrier, written as the formulas index them; the seeds and
// filter matrices are returned as tuples of the carrier's maps and rows.
#![allow(clippy::needless_range_loop, clippy::type_complexity)]

use std::collections::BTreeMap;

use mantra_data::{EventKind, SubjectEvents};
use mantra_model::{DualNumber, ExecutableModelPlan, GradingPolicy, HigherOrderDual, SemanticId};
use mantra_types::{math, MantraError, Result};

use crate::matrix_exponential::expm_generic;
use crate::{objective_decomposition, Prediction, PredictionRecordState};

/// Whether `model` declares process noise, so every scoring path is this module's. A unit of
/// several subjects (`crate::subject_unit`) is scored member by member, and each member asks.
pub fn applies(model: &ExecutableModelPlan) -> bool {
    model.process_noise().is_some() && model.binding.units.is_none()
}

/// Refuses, by name, a path that scores records one by one or has no form for the subject-level
/// law: `who` names it. A no-op for a plan without process noise.
pub fn refuse(model: &ExecutableModelPlan, who: &str) -> Result<()> {
    if applies(model) {
        return Err(MantraError::Unsupported(format!(
            "{who} does not take a plan with process noise (issue #22, slice 1): its Kalman innovation \
law is a subject-level one whose records are not independent given the effects; the plan is scored by \
the conditional objective's value, gradient and Hessian passes and `LaplaceContinuous` over them"
        )));
    }
    Ok(())
}

/// Refuses, by name and before any subject is scored, a plan whose process noise has no exact law
/// (`mantra_model::process_noise::KalmanScoring::Refused`): `who` names the reader. It fails for
/// every subject alike, so a caller that only counted failures would lose the reason.
pub fn refuse_without_exact_law(model: &ExecutableModelPlan, who: &str) -> Result<()> {
    if let Some(noise) = model.process_noise() {
        noise.require_exact(who)?;
    }
    Ok(())
}

/// How the exact expected information of a subject's records is computed (issue #22). Both are
/// the Fisher information of the same Gaussian law; tests hold them to each other.
pub use mantra_model::process_noise::KalmanInformationRoute;

/// One scored record of the law: its innovation, the innovation's variance, the standardized
/// innovation (the law's residual) and its term of the subject's negative log-likelihood.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize, schemars::JsonSchema)]
pub struct InnovationRecord {
    pub endpoint: usize,
    pub source_row: usize,
    pub time: f64,
    /// `v = y - E[y | earlier records]`.
    pub innovation: f64,
    /// `S = Var[y | earlier records]`.
    pub variance: f64,
    /// `v / sqrt(S)`: independent standard normal under the law.
    pub standardized: f64,
    /// `1/2 (ln 2 pi + ln S + v^2 / S)`.
    pub nll: f64,
}

/// One record's step of the filter on carrier `T`.
#[derive(Debug, Clone)]
pub(crate) struct Step<T> {
    /// The index of the record in the subject's predictions.
    pub row: usize,
    /// `exp(A dt)` from the previous record (the identity at the same time).
    pub phi: Vec<Vec<T>>,
    /// The deterministic prediction `ŷ`.
    pub mean: T,
    /// The observation coefficients `h`.
    pub h: Vec<T>,
    /// The gain `K = P h / S`.
    pub gain: Vec<T>,
    pub variance: T,
    pub innovation: T,
    pub nll: T,
}

/// A subject's filter pass.
#[derive(Debug, Clone)]
pub(crate) struct Pass<T> {
    pub predictions: Vec<Prediction>,
    pub total: T,
    pub steps: Vec<Step<T>>,
}

fn zeros<T: DualNumber>(rows: usize, columns: usize, dimension: usize) -> Vec<Vec<T>> {
    vec![vec![T::constant(0.0, dimension); columns]; rows]
}

fn mat_mul<T: DualNumber>(a: &[Vec<T>], b: &[Vec<T>], dimension: usize) -> Vec<Vec<T>> {
    let inner = b.len();
    let columns = b.first().map_or(0, Vec::len);
    let mut out = zeros(a.len(), columns, dimension);
    for (row, out_row) in a.iter().zip(out.iter_mut()) {
        for (j, cell) in out_row.iter_mut().enumerate() {
            let mut acc = T::constant(0.0, dimension);
            for k in 0..inner {
                acc = acc.add_owned(&row[k].multiply(&b[k][j]));
            }
            *cell = acc;
        }
    }
    out
}

fn transpose<T: DualNumber>(a: &[Vec<T>]) -> Vec<Vec<T>> {
    let columns = a.first().map_or(0, Vec::len);
    (0..columns)
        .map(|j| a.iter().map(|row| row[j].clone()).collect())
        .collect()
}

fn symmetrize<T: DualNumber>(a: &mut [Vec<T>]) {
    for i in 0..a.len() {
        for j in 0..i {
            let mean = a[i][j].add(&a[j][i]).scale(0.5);
            a[i][j] = mean.clone();
            a[j][i] = mean;
        }
    }
}

fn mat_vec<T: DualNumber>(a: &[Vec<T>], x: &[T], dimension: usize) -> Vec<T> {
    a.iter()
        .map(|row| {
            row.iter()
                .zip(x)
                .fold(T::constant(0.0, dimension), |acc, (a, x)| {
                    acc.add_owned(&a.multiply(x))
                })
        })
        .collect()
}

fn dot<T: DualNumber>(a: &[T], b: &[T], dimension: usize) -> T {
    a.iter()
        .zip(b)
        .fold(T::constant(0.0, dimension), |acc, (a, b)| {
            acc.add_owned(&a.multiply(b))
        })
}

/// Van Loan (1978): `exp([[-A, Q], [0, A']] tau) = [[., F^-1 Qd], [0, F']]`, so `Qd = G22' G12`.
fn van_loan_block<T: DualNumber>(
    a: &[Vec<T>],
    q: &[Vec<T>],
    tau: f64,
    dimension: usize,
) -> Result<Vec<Vec<T>>> {
    let n = a.len();
    let mut block = zeros(2 * n, 2 * n, dimension);
    for i in 0..n {
        for j in 0..n {
            block[i][j] = a[i][j].scale(-1.0);
            block[i][n + j] = q[i][j].clone();
            block[n + i][n + j] = a[j][i].clone();
        }
    }
    let e = expm_generic(&block, tau)?;
    let g12: Vec<Vec<T>> = (0..n).map(|i| e[i][n..].to_vec()).collect();
    let g22: Vec<Vec<T>> = (0..n).map(|i| e[n + i][n..].to_vec()).collect();
    let mut qd = mat_mul(&transpose(&g22), &g12, dimension);
    symmetrize(&mut qd);
    Ok(qd)
}

/// The number of doublings the transition over `dt` takes: the least `s` with
/// `|A|_inf dt / 2^s <= 1/2`, decided on the values alone.
pub(crate) fn doublings<T: DualNumber>(a: &[Vec<T>], dt: f64) -> usize {
    let norm = a
        .iter()
        .map(|row| row.iter().map(|entry| entry.value().abs()).sum::<f64>())
        .fold(0.0_f64, f64::max);
    let mut doublings = 0usize;
    while norm * dt / (1u64 << doublings) as f64 > 0.5 && doublings < 60 {
        doublings += 1;
    }
    doublings
}

/// `(Phi, Qd)` over `dt`: `exp(A dt)` and the process covariance `int_0^dt exp(A s) Q exp(A' s)
/// ds`, by Van Loan's block on the sub-step and `s` doublings `Qd <- Phi Qd Phi' + Qd`,
/// `Phi <- Phi^2`.
pub(crate) fn transition<T: DualNumber>(
    a: &[Vec<T>],
    q: &[Vec<T>],
    dt: f64,
    dimension: usize,
) -> Result<(Vec<Vec<T>>, Vec<Vec<T>>)> {
    let s = doublings(a, dt);
    let tau = dt / (1u64 << s) as f64;
    let mut qd = van_loan_block(a, q, tau, dimension)?;
    let mut phi = expm_generic(a, tau)?;
    for _ in 0..s {
        let spread = mat_mul(&mat_mul(&phi, &qd, dimension), &transpose(&phi), dimension);
        for (qd_row, spread_row) in qd.iter_mut().zip(spread) {
            for (cell, spread) in qd_row.iter_mut().zip(spread_row) {
                *cell = spread.add(cell);
            }
        }
        symmetrize(&mut qd);
        phi = mat_mul(&phi, &phi, dimension);
    }
    Ok((phi, qd))
}

/// Van Loan's single block over the whole gap, kept for the evidence that it fails where the
/// doubling does not (`validation/differential_classes/notes/sde.md`); never used to score.
#[cfg(test)]
pub(crate) fn single_block_process_covariance(
    a: &[Vec<f64>],
    q: &[Vec<f64>],
    dt: f64,
) -> Result<Vec<Vec<mantra_model::ForwardValue>>> {
    let lift = |m: &[Vec<f64>]| -> Vec<Vec<mantra_model::ForwardValue>> {
        m.iter()
            .map(|row| {
                row.iter()
                    .map(|&v| mantra_model::ForwardValue::constant(v, 0))
                    .collect()
            })
            .collect()
    };
    van_loan_block(&lift(a), &lift(q), dt, 0)
}

/// Refuses a subject the law has no form for: a reset (it sets the state, which the filter's
/// deterministic start does not cover), and a series covariate (its breakpoints change `A`).
fn refuse_subject(model: &ExecutableModelPlan, subject: &SubjectEvents) -> Result<()> {
    if let Some(record) = subject
        .events
        .iter()
        .find(|record| matches!(record.event, EventKind::Reset { .. }))
    {
        return Err(MantraError::Unsupported(format!(
            "subject {} has a reset at time {}: the Kalman innovation law of a plan with process \
noise has no form for a reset of the state (issue #22, slice 1)",
            subject.subject.0, record.time
        )));
    }
    if !crate::covariates::generic_ode_breakpoints(model, subject)?.is_empty() {
        return Err(MantraError::Unsupported(format!(
            "subject {} has a series covariate the dynamics read: its breakpoints change the \
drift between records, which the Kalman innovation law of slice 1 does not carry (issue #22)",
            subject.subject.0
        )));
    }
    Ok(())
}

/// The filter's pass over one subject at seeded `fixed`, `random` and residual parameters
/// `sigma` (natural scale, in the plan's residual layout), all of one carrier and dimension.
pub(crate) fn pass<T: DualNumber + 'static>(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    fixed: &BTreeMap<SemanticId, T>,
    random: &BTreeMap<SemanticId, T>,
    sigma: &[T],
) -> Result<Pass<T>> {
    let process_noise = model.process_noise().ok_or_else(|| {
        MantraError::Validation("the Kalman innovation law needs a plan with process noise".into())
    })?;
    let form = process_noise.require_exact("the conditional objective")?;
    refuse_subject(model, subject)?;
    let dimension = fixed
        .values()
        .chain(random.values())
        .chain(sigma.iter())
        .next()
        .map_or(0, DualNumber::dimension);
    let rows = crate::generic_ode_exponential::simulate_subject_forward(
        model, subject, fixed, random, None,
    )?;
    let mut scratch = Vec::new();
    let (a, _) = model.generic_ode_affine_forward(fixed, random, &mut scratch)?;
    let states = process_noise.states;
    let a: Vec<Vec<T>> = a
        .into_iter()
        .take(states)
        .map(|row| row[..states].to_vec())
        .collect();
    let g = process_noise.diffusion_forward(fixed, random, &BTreeMap::new(), &mut Vec::new())?;
    let q = mat_mul(&g, &transpose(&g), dimension);
    let h = process_noise.observation_forward(fixed, random, &mut Vec::new())?;
    let observation_of: BTreeMap<usize, usize> = form
        .observations
        .iter()
        .enumerate()
        .map(|(row, observation)| (observation.endpoint, row))
        .collect();

    let identity = |dimension: usize| -> Vec<Vec<T>> {
        (0..states)
            .map(|i| {
                (0..states)
                    .map(|j| T::constant(if i == j { 1.0 } else { 0.0 }, dimension))
                    .collect()
            })
            .collect()
    };
    let mut delta = vec![T::constant(0.0, dimension); states];
    let mut covariance = zeros::<T>(states, states, dimension);
    let mut at = subject.state_start();
    let mut total = T::constant(0.0, dimension);
    let mut steps = Vec::new();
    let mut predictions = Vec::with_capacity(rows.len());
    let half_ln_two_pi = 0.5 * math::ln(2.0 * std::f64::consts::PI);
    for (prediction, mean) in rows {
        let scored = match prediction.record_state {
            PredictionRecordState::Observed => true,
            PredictionRecordState::Missing | PredictionRecordState::Excluded => false,
            PredictionRecordState::Censored | PredictionRecordState::Aggregate => {
                return Err(MantraError::Unsupported(format!(
                    "subject {} has a {} record at time {} on endpoint {}: the Kalman innovation \
law of slice 1 scores observed values only (issue #22); a censored record of a Gaussian state \
has no Gaussian update",
                    subject.subject.0,
                    if prediction.record_state == PredictionRecordState::Censored {
                        "censored"
                    } else {
                        "aggregate"
                    },
                    prediction.time,
                    model.endpoints[prediction.endpoint].id.0
                )))
            }
        };
        predictions.push(prediction);
        if !scored {
            continue;
        }
        let prediction = predictions.last().expect("pushed");
        let observed = prediction.observation.ok_or_else(|| {
            MantraError::Validation(format!(
                "subject {}: an observed record at time {} carries no value",
                subject.subject.0, prediction.time
            ))
        })?;
        let dt = prediction.time - at;
        let phi = if dt > 0.0 {
            let (phi, qd) = transition(&a, &q, dt, dimension)?;
            delta = mat_vec(&phi, &delta, dimension);
            let mut spread = mat_mul(
                &mat_mul(&phi, &covariance, dimension),
                &transpose(&phi),
                dimension,
            );
            for (spread_row, qd_row) in spread.iter_mut().zip(&qd) {
                for (cell, qd) in spread_row.iter_mut().zip(qd_row) {
                    *cell = cell.add(qd);
                }
            }
            symmetrize(&mut spread);
            covariance = spread;
            at = prediction.time;
            phi
        } else {
            identity(dimension)
        };
        let endpoint = prediction.endpoint;
        let observation = *observation_of.get(&endpoint).ok_or_else(|| {
            MantraError::Validation(format!(
                "endpoint {} has no Kalman observation",
                model.endpoints[endpoint].id.0
            ))
        })?;
        let coefficients = &h[observation];
        let sd = &sigma[model.endpoints[endpoint].residual_range.start];
        let ph = mat_vec(&covariance, coefficients, dimension);
        let variance = dot(coefficients, &ph, dimension).add(&sd.multiply(sd));
        if !(variance.value() > 0.0 && variance.value().is_finite()) {
            return Err(MantraError::Numerical(format!(
                "subject {}: the innovation variance at time {} on endpoint {} is {} (a zero \
measurement SD with no process noise reaching the record has no density, issue #312)",
                subject.subject.0,
                prediction.time,
                model.endpoints[endpoint].id.0,
                variance.value()
            )));
        }
        let predicted = mean.add(&dot(coefficients, &delta, dimension));
        let innovation = T::constant(observed, dimension).subtract(&predicted);
        let nll = variance
            .log()?
            .add(&innovation.multiply(&innovation).divide(&variance))
            .scale(0.5)
            .add(&T::constant(half_ln_two_pi, dimension));
        total = total.add(&nll);
        let gain: Vec<T> = ph.iter().map(|entry| entry.divide(&variance)).collect();
        for (d, k) in delta.iter_mut().zip(&gain) {
            *d = d.add(&k.multiply(&innovation));
        }
        for (i, row) in covariance.iter_mut().enumerate() {
            for (j, cell) in row.iter_mut().enumerate() {
                *cell = cell.subtract(&gain[i].multiply(&ph[j]));
            }
        }
        symmetrize(&mut covariance);
        steps.push(Step {
            row: predictions.len() - 1,
            phi,
            mean,
            h: coefficients.clone(),
            gain,
            variance,
            innovation,
            nll,
        });
    }
    Ok(Pass {
        predictions,
        total,
        steps,
    })
}

/// The plan's value seeds at `eta`: no derivative.
fn value_seeds(
    model: &ExecutableModelPlan,
    eta: &[f64],
) -> (
    BTreeMap<SemanticId, mantra_model::FirstOrderFixed<0>>,
    BTreeMap<SemanticId, mantra_model::FirstOrderFixed<0>>,
    Vec<mantra_model::FirstOrderFixed<0>>,
) {
    type Value = mantra_model::FirstOrderFixed<0>;
    let (fixed, random) = model.seed_value(eta, None, None, None, &[]);
    let lower = |map: BTreeMap<SemanticId, mantra_model::ForwardValue>| {
        map.into_iter()
            .map(|(id, value)| (id, Value::constant(value.value, 0)))
            .collect::<BTreeMap<_, _>>()
    };
    let sigma = model
        .residual_parameter_values()
        .into_iter()
        .map(|(_, value)| Value::constant(value, 0))
        .collect();
    (lower(fixed), lower(random), sigma)
}

/// The plan's joint seeds at `eta` through `max_order`, in the joint `[fixed; residual; eta]`
/// coordinates every joint carrier uses.
fn joint_seeds(
    model: &ExecutableModelPlan,
    eta: &[f64],
    max_order: u8,
) -> Result<(
    BTreeMap<SemanticId, HigherOrderDual>,
    BTreeMap<SemanticId, HigherOrderDual>,
    Vec<HigherOrderDual>,
)> {
    if !crate::ConditionalJoint::runs_on_the_model(model) {
        return Err(MantraError::Unsupported(
            "a plan with process noise whose model reads a residual parameter or a covariance \
cell structurally has no Kalman innovation law in slice 1 (issue #22)"
                .into(),
        ));
    }
    let p = model.fixed_parameter_ids.len();
    let r = model.residual_parameter_count();
    let q = eta.len();
    let (fixed, random) =
        model.seed_joint_higher_order_through_directed(eta, max_order, GradingPolicy::Dense, None);
    let widen = |map: BTreeMap<SemanticId, HigherOrderDual>| {
        map.into_iter()
            .map(|(id, dual)| (id, crate::widen_structural(&dual, p, r, q)))
            .collect::<BTreeMap<_, _>>()
    };
    let joint = crate::ConditionalJoint::new(model)?;
    let total = crate::ConditionalJoint::zero_total(p + r + q, p + r, max_order, None);
    let sigma = joint.residual_duals(eta, max_order, &total);
    Ok((widen(fixed), widen(random), sigma))
}

/// `work` on the plan bound to the subject's covariates (a no-op for a plan that reads none), as
/// every other scoring entry point binds them.
fn on_bound<R>(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    work: impl FnOnce(&ExecutableModelPlan) -> Result<R>,
) -> Result<R> {
    // The law's seeds are dense (`joint_seeds`), so its literals are too, whatever grading a
    // caller (an information closure) set for its own on this thread.
    mantra_model::with_graded_literals(GradingPolicy::Dense, &[], || {
        match crate::covariates::bind_subject_covariates(model, subject)? {
            Some(bound) => work(&bound),
            None => work(model),
        }
    })
}

/// The subject's records' negative log-likelihood under the law at `eta` (no eta prior).
pub fn observation_nll(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
) -> Result<f64> {
    on_bound(model, subject, |model| {
        let (fixed, random, sigma) = value_seeds(model, eta);
        Ok(pass(model, subject, &fixed, &random, &sigma)?.total.value())
    })
}

/// Each scored record's innovation, its variance, the standardized innovation and its term
/// (issue #22's ruling: the record terms of the decomposition and the law's residuals).
pub fn innovations(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
) -> Result<Vec<InnovationRecord>> {
    let pass = on_bound(model, subject, |model| {
        let (fixed, random, sigma) = value_seeds(model, eta);
        pass(model, subject, &fixed, &random, &sigma)
    })?;
    Ok(pass
        .steps
        .iter()
        .map(|step| {
            let prediction = &pass.predictions[step.row];
            let variance = step.variance.value();
            InnovationRecord {
                endpoint: prediction.endpoint,
                source_row: prediction.source_row,
                time: prediction.time,
                innovation: step.innovation.value(),
                variance,
                standardized: step.innovation.value() / variance.sqrt(),
                nll: step.nll.value(),
            }
        })
        .collect())
}

/// The observation term's joint derivative through `max_order` in `[fixed; residual; eta]`, with
/// the subject's predictions and its records' terms by endpoint.
pub(crate) fn observation_joint(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    max_order: u8,
) -> Result<(
    HigherOrderDual,
    Vec<Prediction>,
    objective_decomposition::EndpointTerms,
)> {
    let pass = on_bound(model, subject, |model| {
        let (fixed, random, sigma) = joint_seeds(model, eta, max_order)?;
        pass(model, subject, &fixed, &random, &sigma)
    })?;
    let mut endpoints = objective_decomposition::EndpointTerms::new(model.endpoints.len());
    for step in &pass.steps {
        endpoints.record(pass.predictions[step.row].endpoint, step.nll.value());
    }
    Ok((pass.total, pass.predictions, endpoints))
}

/// The observation term's value, gradient and Hessian in `eta` alone, as the conditional-mode
/// search reads them.
pub(crate) fn mode_carrier(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
) -> Result<crate::SubjectModeCarrier> {
    let (total, predictions, endpoints) = observation_joint(model, subject, eta, 2)?;
    let offset = model.fixed_parameter_ids.len() + model.residual_parameter_count();
    let q = eta.len();
    let gradient = (0..q).map(|a| total.d1[offset + a]).collect();
    let hessian = (0..q)
        .map(|a| {
            (0..q)
                .map(|b| total.d2.get(offset + a, offset + b))
                .collect()
        })
        .collect();
    Ok(crate::SubjectModeCarrier {
        conditional_nll: total.value,
        gradient,
        hessian,
        predictions,
        endpoints,
    })
}

/// The observation term's value, joint gradient and joint Hessian in `[fixed; residual; eta]`.
pub(crate) fn joint_gradient_hessian(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
) -> Result<(f64, Vec<f64>, Vec<Vec<f64>>)> {
    let (total, _, _) = observation_joint(model, subject, eta, 2)?;
    let n = total.d1.len();
    let hessian = (0..n)
        .map(|a| (0..n).map(|b| total.d2.get(a, b)).collect())
        .collect();
    Ok((total.value, total.d1.clone(), hessian))
}

/// The observation term's value and joint gradient in `[fixed; residual; eta]`.
pub(crate) fn joint_gradient(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
) -> Result<(f64, Vec<f64>)> {
    let (total, _, _) = observation_joint(model, subject, eta, 1)?;
    Ok((total.value, total.d1))
}

/// The exact expected (Fisher) information of the subject's records given `eta`, in the joint
/// `[fixed; residual; eta]` coordinates (each on its chart), by `route`. It is the information
/// of the records' Gaussian law, conditional on the random effects, never a marginal one.
pub fn expected_information(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    route: KalmanInformationRoute,
) -> Result<Vec<Vec<f64>>> {
    on_bound(model, subject, |model| {
        let (fixed, random, sigma) = joint_seeds(model, eta, 1)?;
        match route {
            KalmanInformationRoute::SensitivityFilter => {
                let pass = pass(model, subject, &fixed, &random, &sigma)?;
                Ok(sensitivity_filter_information(&pass))
            }
            KalmanInformationRoute::JointCovariance => {
                joint_covariance_information(model, subject, &fixed, &random, &sigma)
            }
        }
    })
}

/// The eta block of [`expected_information`]: the records' Fisher information in the random
/// effects at `eta`, as `subject_data_fisher_information` reports it for independent records.
pub fn eta_information(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    route: KalmanInformationRoute,
) -> Result<Vec<Vec<f64>>> {
    let full = expected_information(model, subject, eta, route)?;
    let offset = model.fixed_parameter_ids.len() + model.residual_parameter_count();
    Ok(full[offset..]
        .iter()
        .map(|row| row[offset..].to_vec())
        .collect())
}

/// One process-noise parameter against one measurement-noise parameter.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize, schemars::JsonSchema)]
pub struct NoiseCorrelation {
    pub process: SemanticId,
    pub measurement: SemanticId,
    /// From the inverse of the information; absent where the information is not positive
    /// definite.
    pub correlation: Option<f64>,
}

/// Whether a fit of a plan with process noise can tell its process noise from its measurement
/// noise (issue #22): with sparse records the two become nearly indistinguishable, so every fit
/// of such a plan reports it. Computed from the exact expected information of the records (the
/// Kalman law's, by `route`), summed over the subjects at their conditional modes, over the fixed
/// and residual coordinates on their charts with each subject's random effects at its mode. It
/// is a statement about that operator, not the fit's own metric.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize, schemars::JsonSchema)]
pub struct ProcessNoiseConfounding {
    pub information: String,
    pub route: KalmanInformationRoute,
    /// The coordinates, fixed effects then residual parameters.
    pub coordinates: Vec<SemanticId>,
    /// The fixed effects the diffusion moves with.
    pub process_noise_parameters: Vec<SemanticId>,
    /// The endpoints' residual parameters.
    pub measurement_noise_parameters: Vec<SemanticId>,
    pub correlations: Vec<NoiseCorrelation>,
    /// The information's eigenvalues, ascending.
    pub spectrum: Vec<f64>,
    /// Largest over smallest eigenvalue; absent where the smallest is not positive.
    pub condition_number: Option<f64>,
    pub subjects: usize,
}

/// [`ProcessNoiseConfounding`] at `etas` (one per subject, its conditional mode).
pub fn confounding(
    model: &ExecutableModelPlan,
    subjects: &[SubjectEvents],
    etas: &[Vec<f64>],
    route: KalmanInformationRoute,
) -> Result<ProcessNoiseConfounding> {
    let process_noise = model.process_noise().ok_or_else(|| {
        MantraError::Validation("a confounding report needs a plan with process noise".into())
    })?;
    let p = model.fixed_parameter_ids.len();
    let r = model.residual_parameter_count();
    let mut information = vec![vec![0.0; p + r]; p + r];
    let mut moved = vec![false; p];
    for (subject, eta) in subjects.iter().zip(etas) {
        let full = expected_information(model, subject, eta, route)?;
        for (row, full_row) in information.iter_mut().zip(&full) {
            for (cell, value) in row.iter_mut().zip(full_row) {
                *cell += value;
            }
        }
        // Which fixed effects the diffusion moves with, read off its first derivative.
        on_bound(model, subject, |model| {
            let (fixed, random, _) = joint_seeds(model, eta, 1)?;
            let g = process_noise.diffusion_forward(
                &fixed,
                &random,
                &BTreeMap::new(),
                &mut Vec::new(),
            )?;
            for entry in g.iter().flatten() {
                for (index, flag) in moved.iter_mut().enumerate() {
                    *flag |= entry.d1[index] != 0.0;
                }
            }
            Ok(())
        })?;
    }
    let fixed_ids = &model.fixed_parameter_ids;
    let residual_ids = model.residual_parameter_ids();
    let covariance = mantra_model::cholesky(&information)
        .and_then(|lower| crate::prior_whitening::inverse_from_cholesky(&lower))
        .ok();
    let mut correlations = Vec::new();
    for (i, process) in fixed_ids.iter().enumerate().filter(|(i, _)| moved[*i]) {
        for (a, measurement) in residual_ids.iter().enumerate() {
            let j = p + a;
            correlations.push(NoiseCorrelation {
                process: process.clone(),
                measurement: measurement.clone(),
                correlation: covariance
                    .as_ref()
                    .map(|c| c[i][j] / (c[i][i] * c[j][j]).sqrt()),
            });
        }
    }
    let mut spectrum = mantra_model::eigen::symmetric_eigenvalues(&information)?;
    spectrum.sort_by(f64::total_cmp);
    let condition_number = match (spectrum.first(), spectrum.last()) {
        (Some(&low), Some(&high)) if low > 0.0 => Some(high / low),
        _ => None,
    };
    Ok(ProcessNoiseConfounding {
        information: format!(
            "the exact expected information of the records under the Kalman innovation law \
({}), summed over {} subjects at their conditional modes, over the fixed effects and residual \
parameters on their charts, each subject's random effects held at its mode",
            route.name(),
            subjects.len()
        ),
        route,
        coordinates: fixed_ids
            .iter()
            .cloned()
            .chain(residual_ids.iter().cloned())
            .collect(),
        process_noise_parameters: fixed_ids
            .iter()
            .zip(&moved)
            .filter(|(_, moved)| **moved)
            .map(|(id, _)| id.clone())
            .collect(),
        measurement_noise_parameters: residual_ids,
        correlations,
        spectrum,
        condition_number,
        subjects: subjects.len(),
    })
}

/// The sensitivity filter. Under the law the innovations `v_k ~ N(0, S_k)` are independent and
/// each is independent of the records before it, so `E[-d2 l] = sum_k E[dv_k dv_k'] / S_k +
/// 1/2 dS_k dS_k' / S_k^2`. `dv_k` is affine in the random states `u = (delta, d_1 delta, ...,
/// d_m delta)` before the update: `d_i v = -d_i ŷ - d_i h' delta - h' d_i delta`, and `u` moves
/// by `u+ = F u + g v + c` with deterministic `F`, `g`, `c` read off the filter's own carriers.
/// The mean and covariance of `u` are propagated exactly, from zero at the deterministic start.
fn sensitivity_filter_information(pass: &Pass<HigherOrderDual>) -> Vec<Vec<f64>> {
    let m = pass.total.d1.len();
    let mut information = vec![vec![0.0; m]; m];
    let Some(first) = pass.steps.first() else {
        return information;
    };
    let n = first.h.len();
    let width = n * (m + 1);
    // u = [delta; d_1 delta; ...; d_m delta] after the previous update.
    let mut mean = vec![0.0; width];
    let mut cov = vec![vec![0.0; width]; width];
    let value = |x: &HigherOrderDual| x.value;
    let d = |x: &HigherOrderDual, i: usize| x.d1[i];
    for step in &pass.steps {
        // Propagation: delta- = Phi delta+, d_i delta- = d_i Phi delta+ + Phi d_i delta+.
        let mut propagate = vec![vec![0.0; width]; width];
        for r in 0..n {
            for c in 0..n {
                let phi = value(&step.phi[r][c]);
                propagate[r][c] = phi;
                for i in 0..m {
                    propagate[(i + 1) * n + r][c] = d(&step.phi[r][c], i);
                    propagate[(i + 1) * n + r][(i + 1) * n + c] = phi;
                }
            }
        }
        mean = apply(&propagate, &mean);
        cov = sandwich(&propagate, &cov);
        // dv_i = a_i + w_i' u.
        let s = value(&step.variance);
        let mut a = vec![0.0; m];
        let mut w = vec![vec![0.0; width]; m];
        for i in 0..m {
            a[i] = -d(&step.mean, i);
            for j in 0..n {
                w[i][j] = -d(&step.h[j], i);
                w[i][(i + 1) * n + j] = -value(&step.h[j]);
            }
        }
        let projected_mean: Vec<f64> = (0..m)
            .map(|i| a[i] + w[i].iter().zip(&mean).map(|(x, y)| x * y).sum::<f64>())
            .collect();
        let cw: Vec<Vec<f64>> = w.iter().map(|wi| apply(&cov, wi)).collect();
        for i in 0..m {
            for j in 0..m {
                let second = projected_mean[i] * projected_mean[j]
                    + w[i].iter().zip(&cw[j]).map(|(x, y)| x * y).sum::<f64>();
                information[i][j] +=
                    second / s + 0.5 * d(&step.variance, i) * d(&step.variance, j) / (s * s);
            }
        }
        // Update: delta+ = delta- + K v, d_i delta+ = d_i delta- + d_i K v + K dv_i.
        let mut update = vec![vec![0.0; width]; width];
        let mut shift = vec![0.0; width];
        let mut noise = vec![0.0; width];
        for r in 0..width {
            update[r][r] = 1.0;
        }
        for r in 0..n {
            let k = value(&step.gain[r]);
            noise[r] = k;
            for i in 0..m {
                let row = (i + 1) * n + r;
                noise[row] = d(&step.gain[r], i);
                shift[row] = k * a[i];
                for (column, wi) in w[i].iter().enumerate() {
                    update[row][column] += k * wi;
                }
            }
        }
        mean = apply(&update, &mean);
        for (x, c) in mean.iter_mut().zip(&shift) {
            *x += c;
        }
        cov = sandwich(&update, &cov);
        for r in 0..width {
            for c in 0..width {
                cov[r][c] += noise[r] * noise[c] * s;
            }
        }
    }
    information
}

fn apply(matrix: &[Vec<f64>], vector: &[f64]) -> Vec<f64> {
    matrix
        .iter()
        .map(|row| row.iter().zip(vector).map(|(a, b)| a * b).sum())
        .collect()
}

/// `M C M'`.
fn sandwich(matrix: &[Vec<f64>], covariance: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let mc: Vec<Vec<f64>> = matrix
        .iter()
        .map(|row| {
            (0..covariance.len())
                .map(|c| (0..row.len()).map(|k| row[k] * covariance[k][c]).sum())
                .collect()
        })
        .collect();
    mc.iter()
        .map(|row| matrix.iter().map(|other| apply_row(row, other)).collect())
        .collect()
}

fn apply_row(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// The records' Gaussian law given the random effects at `eta`, with its first derivatives in the
/// joint `[fixed; residual; eta]` coordinates on their charts (issue #22): the scored records'
/// means and their joint covariance `S`, as the joint-covariance route builds them. The
/// linearized marginal law the fitters' Omega and residual blocks read is built from it.
#[derive(Debug, Clone, PartialEq)]
pub struct RecordsLaw {
    /// Each scored record's mean.
    pub mean: Vec<f64>,
    /// `d mean_k / d c`: one row per scored record, one column per joint coordinate.
    pub mean_jacobian: Vec<Vec<f64>>,
    /// The records' joint covariance `S`.
    pub covariance: Vec<Vec<f64>>,
    /// `d S / d c`, one matrix per joint coordinate.
    pub covariance_derivatives: Vec<Vec<Vec<f64>>>,
}

/// [`RecordsLaw`] of the subject's scored records at `eta`. A plan whose process noise has no
/// exact law, and a subject the law has no form for, are refused by name.
pub fn records_law(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
) -> Result<RecordsLaw> {
    on_bound(model, subject, |model| {
        let (fixed, random, sigma) = joint_seeds(model, eta, 1)?;
        let dimension = sigma.first().map_or(0, DualNumber::dimension);
        let (means, joint) = joint_moments(model, subject, &fixed, &random, &sigma)?;
        let values = |matrix: &[Vec<HigherOrderDual>]| -> Vec<Vec<f64>> {
            matrix
                .iter()
                .map(|row| row.iter().map(|x| x.value).collect())
                .collect()
        };
        Ok(RecordsLaw {
            mean: means.iter().map(|mean| mean.value).collect(),
            mean_jacobian: means.iter().map(|mean| mean.d1.clone()).collect(),
            covariance: values(&joint),
            covariance_derivatives: (0..dimension)
                .map(|i| {
                    joint
                        .iter()
                        .map(|row| row.iter().map(|x| x.d1[i]).collect())
                        .collect()
                })
                .collect(),
        })
    })
}

/// The joint covariance route: the records' mean `ŷ_k` and covariance `h_k' C(t_k, t_l) h_l +
/// r delta_kl` with `C(t_k, t_l) = Phi(t_l - t_k) C(t_k, t_k)` for `t_l >= t_k`, built on the
/// carrier ([`joint_moments`]), then `J' S^-1 J + 1/2 tr(S^-1 dS_i S^-1 dS_j)`.
fn joint_covariance_information(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    fixed: &BTreeMap<SemanticId, HigherOrderDual>,
    random: &BTreeMap<SemanticId, HigherOrderDual>,
    sigma: &[HigherOrderDual],
) -> Result<Vec<Vec<f64>>> {
    let dimension = sigma.first().map_or(0, DualNumber::dimension);
    let (means, joint) = joint_moments(model, subject, fixed, random, sigma)?;
    let k = means.len();
    let m = dimension;
    let value: Vec<Vec<f64>> = joint
        .iter()
        .map(|row| row.iter().map(|x| x.value).collect())
        .collect();
    let lower = mantra_model::cholesky(&value)?;
    let inverse = crate::prior_whitening::inverse_from_cholesky(&lower)?;
    let jacobian: Vec<Vec<f64>> = means.iter().map(|mean| mean.d1.clone()).collect();
    // S^-1 dS_i for every coordinate.
    let solved: Vec<Vec<Vec<f64>>> = (0..m)
        .map(|i| {
            let derivative: Vec<Vec<f64>> = joint
                .iter()
                .map(|row| row.iter().map(|x| x.d1[i]).collect())
                .collect();
            (0..k)
                .map(|r| {
                    (0..k)
                        .map(|c| (0..k).map(|t| inverse[r][t] * derivative[t][c]).sum())
                        .collect()
                })
                .collect()
        })
        .collect();
    let mut information = vec![vec![0.0; m]; m];
    for i in 0..m {
        for j in 0..m {
            let mut mean_term = 0.0;
            for r in 0..k {
                for c in 0..k {
                    mean_term += jacobian[r][i] * inverse[r][c] * jacobian[c][j];
                }
            }
            let mut trace = 0.0;
            for r in 0..k {
                for c in 0..k {
                    trace += solved[i][r][c] * solved[j][c][r];
                }
            }
            information[i][j] = mean_term + 0.5 * trace;
        }
    }
    Ok(information)
}

/// The scored records' means and joint covariance on the carrier (the joint-covariance route's
/// law).
fn joint_moments(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    fixed: &BTreeMap<SemanticId, HigherOrderDual>,
    random: &BTreeMap<SemanticId, HigherOrderDual>,
    sigma: &[HigherOrderDual],
) -> Result<(Vec<HigherOrderDual>, Vec<Vec<HigherOrderDual>>)> {
    let process_noise = model.process_noise().ok_or_else(|| {
        MantraError::Validation("the joint-covariance law needs a plan with process noise".into())
    })?;
    let form = process_noise.require_exact("the joint-covariance information")?;
    refuse_subject(model, subject)?;
    let dimension = sigma.first().map_or(0, DualNumber::dimension);
    let rows = crate::generic_ode_exponential::simulate_subject_forward(
        model, subject, fixed, random, None,
    )?;
    let states = process_noise.states;
    let (a, _) = model.generic_ode_affine_forward(fixed, random, &mut Vec::new())?;
    let a: Vec<Vec<HigherOrderDual>> = a
        .into_iter()
        .take(states)
        .map(|row| row[..states].to_vec())
        .collect();
    let g = process_noise.diffusion_forward(fixed, random, &BTreeMap::new(), &mut Vec::new())?;
    let q = mat_mul(&g, &transpose(&g), dimension);
    let h = process_noise.observation_forward(fixed, random, &mut Vec::new())?;
    let observation_of: BTreeMap<usize, usize> = form
        .observations
        .iter()
        .enumerate()
        .map(|(row, observation)| (observation.endpoint, row))
        .collect();
    // The scored records, their times, means, coefficients and measurement variances.
    let mut records = Vec::new();
    for (prediction, mean) in rows {
        match prediction.record_state {
            PredictionRecordState::Observed => {}
            PredictionRecordState::Missing | PredictionRecordState::Excluded => continue,
            PredictionRecordState::Censored | PredictionRecordState::Aggregate => {
                return Err(MantraError::Unsupported(
                    "the joint-covariance information scores observed records only (issue #22)"
                        .into(),
                ))
            }
        }
        let endpoint = prediction.endpoint;
        let sd = &sigma[model.endpoints[endpoint].residual_range.start];
        records.push((
            prediction.time,
            mean,
            h[observation_of[&endpoint]].clone(),
            sd.multiply(sd),
        ));
    }
    let k = records.len();
    // State covariance at each record time and the transition between consecutive ones.
    let mut at = subject.state_start();
    let mut covariance = zeros::<HigherOrderDual>(states, states, dimension);
    let mut covariances = Vec::with_capacity(k);
    let mut phis = Vec::with_capacity(k);
    for record in &records {
        let dt = record.0 - at;
        let phi = if dt > 0.0 {
            let (phi, qd) = transition(&a, &q, dt, dimension)?;
            let mut spread = mat_mul(
                &mat_mul(&phi, &covariance, dimension),
                &transpose(&phi),
                dimension,
            );
            for (spread_row, qd_row) in spread.iter_mut().zip(&qd) {
                for (cell, qd) in spread_row.iter_mut().zip(qd_row) {
                    *cell = cell.add(qd);
                }
            }
            symmetrize(&mut spread);
            covariance = spread;
            at = record.0;
            phi
        } else {
            (0..states)
                .map(|i| {
                    (0..states)
                        .map(|j| {
                            HigherOrderDual::constant(if i == j { 1.0 } else { 0.0 }, dimension)
                        })
                        .collect()
                })
                .collect()
        };
        phis.push(phi);
        covariances.push(covariance.clone());
    }
    // Sigma_kl for l >= k: h_l' Phi(t_l <- t_k) C_k h_k.
    let mut joint = vec![vec![HigherOrderDual::constant(0.0, dimension); k]; k];
    for row in 0..k {
        let mut carried = mat_vec(&covariances[row], &records[row].2, dimension);
        joint[row][row] = dot(&records[row].2, &carried, dimension).add(&records[row].3);
        for column in row + 1..k {
            carried = mat_vec(&phis[column], &carried, dimension);
            let entry = dot(&records[column].2, &carried, dimension);
            joint[row][column] = entry.clone();
            joint[column][row] = entry;
        }
    }
    Ok((records.into_iter().map(|record| record.1).collect(), joint))
}

#[cfg(test)]
mod tests {
    use super::*;
    use mantra_model::ForwardValue;

    /// The oral model's drift and the process covariance on the central amount: the closed form
    /// of `Qd` is `s^2 (1 - exp(-2 k dt)) / (2 k)` on the central amount and zero elsewhere,
    /// since the depot receives no noise and nothing flows back into it.
    fn oral(ka: f64, k: f64, s: f64) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
        (
            vec![vec![-ka, 0.0], vec![ka, -k]],
            vec![vec![0.0, 0.0], vec![0.0, s * s]],
        )
    }

    fn closed_form(k: f64, s: f64, dt: f64) -> f64 {
        s * s * (1.0 - math::exp(-2.0 * k * dt)) / (2.0 * k)
    }

    fn lift(m: &[Vec<f64>]) -> Vec<Vec<ForwardValue>> {
        m.iter()
            .map(|row| row.iter().map(|&v| ForwardValue::constant(v, 0)).collect())
            .collect()
    }

    /// Noise on the central amount only: the closed form, held by the production transition at
    /// every gap (the single block holds here too, since the fast mode is never driven).
    #[test]
    fn van_loan_doubling_holds_the_closed_form_on_the_central_amount() {
        let (ka, k, s) = (1.2, 0.15, 3.0);
        let (a, q) = oral(ka, k, s);
        for ka_dt in [0.1, 3.0, 36.0, 720.0] {
            let dt = ka_dt / ka;
            let exact = closed_form(k, s, dt);
            let (_, qd) = transition(&lift(&a), &lift(&q), dt, 0).unwrap();
            let production = (qd[1][1].value - exact).abs() / exact;
            assert!(production < 1e-12, "ka dt {ka_dt}: doubling {production:e}");
            assert!(qd[0][0].value.abs() < 1e-12 * exact && qd[0][1].value.abs() < 1e-12 * exact);
        }
    }

    /// Noise on both states drives the fast mode: at `ka dt = 36` the single block exponential
    /// loses digits to `exp(ka dt)` and at 720 it is not finite (the spike's table,
    /// `validation/differential_classes/notes/sde.md`); the sub-step and doubling holds the
    /// oracle's covariance function (the vectorized Lyapunov flow) at both.
    #[test]
    fn van_loan_doubling_holds_where_the_single_block_fails() {
        use mantra_reference::jet::Jet3;
        use mantra_reference::sde::{joint_gaussian, LinearSdeJets};
        let k = 0.15;
        for (ka, dt) in [(1.5, 24.0), (10.0, 72.0)] {
            let a = vec![vec![-ka, 0.0], vec![ka, -k]];
            let q = vec![vec![4.0, 0.0], vec![0.0, 4.0]];
            let constant = |v: f64| Jet3::constant(1, v);
            let jets = |m: &[Vec<f64>]| -> Vec<Vec<Jet3>> {
                m.iter()
                    .map(|row| row.iter().map(|&v| constant(v)).collect())
                    .collect()
            };
            let oracle = joint_gaussian(
                &LinearSdeJets {
                    a: jets(&a),
                    b: vec![constant(0.0), constant(0.0)],
                    q: jets(&q),
                    h: vec![0.0, 1.0],
                    measurement_variance: constant(0.0),
                    m0: vec![constant(0.0), constant(0.0)],
                    p0: jets(&[vec![0.0, 0.0], vec![0.0, 0.0]]),
                },
                &[dt],
            )
            .unwrap()
            .covariance[0][0]
                .v;
            let (_, qd) = transition(&lift(&a), &lift(&q), dt, 0).unwrap();
            let production = (qd[1][1].value - oracle).abs() / oracle;
            assert!(
                production < 1e-12,
                "ka dt {}: doubling {production:e}",
                ka * dt
            );
            let failed = match single_block_process_covariance(&a, &q, dt) {
                Err(_) => true,
                Ok(single) => {
                    let value = single[1][1].value;
                    !value.is_finite() || (value - oracle).abs() / oracle > 1e-4
                }
            };
            assert!(
                failed,
                "ka dt {}: the single block was expected to fail",
                ka * dt
            );
            assert!(doublings(&lift(&a), dt) > 0);
        }
    }
}
