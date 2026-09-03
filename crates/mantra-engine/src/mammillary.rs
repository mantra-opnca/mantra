//! Closed-form event-propagation kernel for `StructuralComponent::MammillaryLinear` (issue #32):
//! a central compartment plus 1-3 peripheral compartments connected only to the central
//! compartment, generic over `DualNumber` exactly like `propagate`/`simulate_subject_forward` in
//! `lib.rs` — one propagation kernel instantiated at every sensitivity order, never
//! hand-differentiated per order.
//!
//! # Math
//!
//! Between events, the central+peripheral amounts `x = [central, peripheral_1, ..., peripheral_n]`
//! evolve as `dx/dt = A x` (homogeneous decay) plus a constant "infusion" forcing term into
//! `x[0]` and/or an exponentially-decaying "gut" (first-order extravascular absorption) forcing term into
//! `x[0]`, where `A` is the sparse mammillary rate matrix built from the central clearance/volume
//! and each peripheral's inter-compartmental clearance/volume:
//!
//! ```text
//! A[0][0] = -(k10 + sum_i k1i),  A[0][i] = ki1,  A[i][0] = k1i,  A[i][i] = -ki1
//! ```
//!
//! `A` is a compartmental matrix with strictly negative real eigenvalues (a `MammillaryLinear`
//! component with N peripherals is similar, via `D = diag(1, sqrt(V0/V1), ...)`, to a symmetric
//! matrix, since `k1i * V0 = ki1 * Vi` — the shared inter-compartmental clearance — so its
//! eigenvalues are real; central clearance `k10 > 0` makes them strictly negative). This module:
//!
//! 1. Builds `A`'s characteristic polynomial coefficients via the dimension-generic
//!    Faddeev-LeVerrier recursion (`faddeev_leverrier_coefficients`) — no degree-specific code.
//! 2. Solves for the roots (the only genuinely degree-specific step, since by the Abel-Ruffini
//!    theorem degree > 4 has no general radical solution): closed-form quadratic
//!    (`quadratic_roots`), Cardano/trigonometric cubic (`real_cubic_roots`, handling both the
//!    three-real-root and one-real-root cases, since the Ferrari resolvent cubic below is not
//!    guaranteed three real roots even though the physical mammillary eigenproblem always is), and
//!    Ferrari quartic (`quartic_roots`, itself calling `real_cubic_roots` for its resolvent).
//! 3. Propagates state via Sylvester's (Lagrange-interpolation) matrix-function formula
//!    `exp(At) = sum_i exp(lambda_i t) * L_i`, `L_i = prod_{j!=i} (A - lambda_j I) / (lambda_i -
//!    lambda_j)` — dimension-generic again, so only step 2 branches on peripheral count.
//! 4. Superposes the infusion/gut forcing terms via variation-of-parameters against the same
//!    spectral decomposition, using the numerically stable `one_minus_exp_neg_over` helper from
//!    `lib.rs` (shared, not duplicated) for the removable `lambda_i -> 0` / `lambda_i + ka -> 0`
//!    singularities — the direct multi-eigenvalue generalization of `propagate`'s existing
//!    `Ka ~= k` stable branch.
//!
//! All four steps were verified numerically against `scipy.linalg.expm` and `numpy.roots` (random
//! mammillary matrices, 1-3 peripherals, both forcing terms) before this file was written; see the
//! independent `mantra-reference::ode::expm`-based oracle in `validation/mammillary/` for the
//! checked-in, ongoing version of that check.
//!
//! # Capability boundary
//!
//! Two *distinct* eigenvalues that happen to be very close (or, more severely, exactly repeated)
//! are not specially handled: the Sylvester projector formula divides by `lambda_i - lambda_j`,
//! and the root-max selection in `quartic_roots`'s resolvent step uses `DualNumber::max`, which is
//! only mildly non-smooth exactly at a crossover. This module accepts that gap rather than adding
//! confluent/generalized-eigenvector machinery; `validation/mammillary/README.md` documents it and
//! the checked-in fixtures use well-separated rate constants so it is never exercised there.

use crate::{one_minus_exp_neg_over, Prediction, PredictionRecordState};
use mantra_data::{EventKind, SubjectEvents};
use mantra_model::{
    AdministrationRoute, CompiledComponent, CompiledMammillaryLinear, DualNumber,
    ExecutableModelPlan,
};
use mantra_types::{MantraError, Result};
use std::f64::consts::{FRAC_PI_2, PI};

type Matrix<T> = Vec<Vec<T>>;

fn identity<T: DualNumber>(size: usize, dimension: usize) -> Matrix<T> {
    let mut m = vec![vec![T::constant(0.0, dimension); size]; size];
    for (i, row) in m.iter_mut().enumerate() {
        row[i] = T::constant(1.0, dimension);
    }
    m
}

fn mat_mul<T: DualNumber>(a: &Matrix<T>, b: &Matrix<T>) -> Matrix<T> {
    let n = a.len();
    let dimension = a[0][0].dimension();
    (0..n)
        .map(|i| {
            (0..n)
                .map(|j| {
                    let mut sum = T::constant(0.0, dimension);
                    for k in 0..n {
                        sum = sum.add(&a[i][k].multiply(&b[k][j]));
                    }
                    sum
                })
                .collect()
        })
        .collect()
}

/// `A - lambda * I`.
fn shifted<T: DualNumber>(a: &Matrix<T>, lambda: &T) -> Matrix<T> {
    let mut result = a.clone();
    for (i, row) in result.iter_mut().enumerate() {
        row[i] = row[i].subtract(lambda);
    }
    result
}

/// Faddeev-LeVerrier: the monic characteristic polynomial coefficients `[c_{n-1}, ..., c_0]` of
/// `det(lambda*I - a) = lambda^n + c_{n-1} lambda^{n-1} + ... + c_0`, for any square `a` — no
/// degree-specific code, only `add`/`subtract`/`multiply`/`scale`.
fn faddeev_leverrier_coefficients<T: DualNumber>(a: &Matrix<T>) -> Vec<T> {
    let n = a.len();
    let dimension = a[0][0].dimension();
    let mut m = identity::<T>(n, dimension);
    let mut coefficients = Vec::with_capacity(n);
    for k in 1..=n {
        let am = mat_mul(a, &m);
        let mut trace = T::constant(0.0, dimension);
        for (i, row) in am.iter().enumerate() {
            trace = trace.add(&row[i]);
        }
        let c = trace.scale(-1.0 / k as f64);
        coefficients.push(c.clone());
        let mut next = am;
        for (i, row) in next.iter_mut().enumerate() {
            row[i] = row[i].add(&c);
        }
        m = next;
    }
    coefficients
}

fn acos<T: DualNumber>(x: &T) -> Result<T> {
    Ok(T::constant(FRAC_PI_2, x.dimension()).subtract(&x.asin()?))
}

fn cosh<T: DualNumber>(x: &T) -> T {
    x.exp().add(&x.scale(-1.0).exp()).scale(0.5)
}

fn sinh<T: DualNumber>(x: &T) -> T {
    x.exp().subtract(&x.scale(-1.0).exp()).scale(0.5)
}

fn acosh<T: DualNumber>(x: &T) -> Result<T> {
    let inner = x
        .multiply(x)
        .subtract(&T::constant(1.0, x.dimension()))
        .sqrt()?;
    x.add(&inner).log()
}

fn asinh<T: DualNumber>(x: &T) -> Result<T> {
    let inner = x.multiply(x).add(&T::constant(1.0, x.dimension())).sqrt()?;
    x.add(&inner).log()
}

/// The two real roots of the monic quadratic `t^2 + b*t + c = 0`, clamping a tiny negative
/// discriminant (floating-point-error-scale only) to zero.
fn quadratic_roots<T: DualNumber>(b: &T, c: &T) -> Result<[T; 2]> {
    let dimension = b.dimension();
    let discriminant = b.multiply(b).subtract(&c.scale(4.0));
    let clamped = discriminant.max(&T::constant(0.0, dimension));
    let root = clamped.sqrt()?;
    let negative_b = b.scale(-1.0);
    Ok([
        negative_b.subtract(&root).scale(0.5),
        negative_b.add(&root).scale(0.5),
    ])
}

/// The real root(s) of the monic cubic `t^3 + b*t^2 + c*t + d = 0`: three real roots via the
/// trigonometric method when the (depressed) discriminant is nonnegative, otherwise the single
/// real root via the hyperbolic Cardano formula (both `p < 0` and `p >= 0` branches, since the
/// depressed coefficient's sign is not fixed for an arbitrary cubic — only the *physical*
/// mammillary eigenproblem is guaranteed `p < 0` with three real roots; this general solver is
/// also used for `quartic_roots`'s resolvent cubic, which is not guaranteed either).
fn real_cubic_roots<T: DualNumber>(b: &T, c: &T, d: &T) -> Result<Vec<T>> {
    let dimension = b.dimension();
    let one_third = 1.0 / 3.0;
    let p = c.subtract(&b.multiply(b).scale(one_third));
    let q = b
        .multiply(b)
        .multiply(b)
        .scale(2.0 / 27.0)
        .subtract(&b.multiply(c).scale(one_third))
        .add(d);
    let shift = b.scale(-one_third);
    let discriminant = p
        .multiply(&p)
        .multiply(&p)
        .scale(-4.0)
        .subtract(&q.multiply(&q).scale(27.0));

    if discriminant.value() >= -1e-9 && p.value() < 0.0 {
        let sqrt_neg_p_over_3 = p.scale(-one_third).sqrt()?;
        let m = sqrt_neg_p_over_3.scale(2.0);
        let arg = q.scale(3.0).divide(&p.multiply(&m));
        let clamped = arg
            .max(&T::constant(-1.0, dimension))
            .min(&T::constant(1.0, dimension));
        let theta = acos(&clamped)?;
        Ok((0..3)
            .map(|k| {
                let angle = theta
                    .scale(one_third)
                    .subtract(&T::constant(2.0 * PI * k as f64 / 3.0, dimension));
                m.multiply(&angle.cos()).add(&shift)
            })
            .collect())
    } else if p.value() < 0.0 {
        let sqrt_neg_p_over_3 = p.scale(-one_third).sqrt()?;
        let reciprocal = T::constant(1.0, dimension).divide(&sqrt_neg_p_over_3);
        let sign = if q.value() >= 0.0 { 1.0 } else { -1.0 };
        let inner = q
            .abs()
            .scale(-3.0)
            .divide(&p.scale(2.0))
            .multiply(&reciprocal)
            .max(&T::constant(1.0, dimension));
        let magnitude = sqrt_neg_p_over_3
            .scale(2.0)
            .multiply(&cosh(&acosh(&inner)?.scale(one_third)));
        Ok(vec![magnitude.scale(-sign).add(&shift)])
    } else {
        let sqrt_p_over_3 = p.scale(one_third).sqrt()?;
        let reciprocal = T::constant(1.0, dimension).divide(&sqrt_p_over_3);
        let inner = q.scale(3.0).divide(&p.scale(2.0)).multiply(&reciprocal);
        let magnitude = sqrt_p_over_3
            .scale(-2.0)
            .multiply(&sinh(&asinh(&inner)?.scale(one_third)));
        Ok(vec![magnitude.add(&shift)])
    }
}

/// The four roots of the monic quartic `t^4 + b*t^3 + c*t^2 + d*t + e = 0` via Ferrari's method:
/// depress, solve the resolvent cubic (via `real_cubic_roots`) for a root `y0`, then factor into
/// two quadratics. Handles the `q == 0` (biquadratic) special case directly, since Ferrari's
/// construction divides by `q`.
fn quartic_roots<T: DualNumber>(b: &T, c: &T, d: &T, e: &T) -> Result<Vec<T>> {
    let dimension = b.dimension();
    let p = c.subtract(&b.multiply(b).scale(3.0 / 8.0));
    let q = b
        .multiply(b)
        .multiply(b)
        .scale(1.0 / 8.0)
        .subtract(&b.multiply(c).scale(0.5))
        .add(d);
    let r = b
        .multiply(b)
        .multiply(b)
        .multiply(b)
        .scale(-3.0 / 256.0)
        .add(&b.multiply(b).multiply(c).scale(1.0 / 16.0))
        .subtract(&b.multiply(d).scale(0.25))
        .add(e);
    let shift = b.scale(-0.25);

    if q.value().abs() <= 1e-9 {
        let u_roots = quadratic_roots(&p, &r)?;
        let mut roots = Vec::with_capacity(4);
        for u in &u_roots {
            let clamped = u.max(&T::constant(0.0, dimension));
            let s = clamped.sqrt()?;
            roots.push(s.add(&shift));
            roots.push(s.scale(-1.0).add(&shift));
        }
        return Ok(roots);
    }

    let resolvent_c = p.multiply(&p).scale(0.25).subtract(&r);
    let resolvent_d = q.multiply(&q).scale(-0.125);
    let y_roots = real_cubic_roots(&p, &resolvent_c, &resolvent_d)?;
    let mut y0 = y_roots[0].clone();
    for y in &y_roots[1..] {
        y0 = y0.max(y);
    }
    let m = y0.scale(2.0).max(&T::constant(1e-12, dimension)).sqrt()?;
    let half_q_over_m = q.scale(0.5).divide(&m);
    let base = p.scale(0.5).add(&y0);
    let c_a = base.add(&half_q_over_m);
    let c_b = base.subtract(&half_q_over_m);
    let roots_a = quadratic_roots(&m.scale(-1.0), &c_a)?;
    let roots_b = quadratic_roots(&m, &c_b)?;
    Ok(vec![
        roots_a[0].add(&shift),
        roots_a[1].add(&shift),
        roots_b[0].add(&shift),
        roots_b[1].add(&shift),
    ])
}

/// The eigenvalues of a compartmental mammillary rate matrix of size 2-4 — the only place this
/// module branches on peripheral count, per the Abel-Ruffini bound (see module doc).
fn eigenvalues<T: DualNumber>(a: &Matrix<T>) -> Result<Vec<T>> {
    let coefficients = faddeev_leverrier_coefficients(a);
    match coefficients.as_slice() {
        [c0] => Ok(vec![c0.scale(-1.0)]),
        [b, c] => Ok(quadratic_roots(b, c)?.to_vec()),
        [b, c, d] => real_cubic_roots(b, c, d),
        [b, c, d, e] => quartic_roots(b, c, d, e),
        _ => Err(MantraError::Unsupported(
            "mammillary_linear supports at most 3 peripheral compartments".into(),
        )),
    }
}

/// Sylvester's (Lagrange-interpolation) spectral projectors `L_i = prod_{j!=i} (A - lambda_j I) /
/// (lambda_i - lambda_j)`, so that `f(A) = sum_i f(lambda_i) L_i` for any scalar function `f`.
fn projectors<T: DualNumber>(a: &Matrix<T>, eigenvalues: &[T]) -> Vec<Matrix<T>> {
    let n = a.len();
    let dimension = a[0][0].dimension();
    eigenvalues
        .iter()
        .enumerate()
        .map(|(i, lambda_i)| {
            let mut projector = identity::<T>(n, dimension);
            let mut denominator = T::constant(1.0, dimension);
            for (j, lambda_j) in eigenvalues.iter().enumerate() {
                if i == j {
                    continue;
                }
                projector = mat_mul(&projector, &shifted(a, lambda_j));
                denominator = denominator.multiply(&lambda_i.subtract(lambda_j));
            }
            projector
                .into_iter()
                .map(|row| row.into_iter().map(|v| v.divide(&denominator)).collect())
                .collect()
        })
        .collect()
}

/// `(exp(lambda*dt) - exp(-mu*dt)) / (lambda + mu)` (with `mu = 0` the constant-infusion
/// convolution `(exp(lambda*dt) - 1) / lambda`; with `mu = Ka` the exponentially-decaying
/// gut-absorption convolution), computed two different ways depending on scale — exactly
/// mirroring `propagate`'s existing `Ka ~= k` branch:
///
/// - Near the removable `lambda + mu -> 0` singularity, `exp(lambda*dt) * dt *
///   one_minus_exp_neg_over((lambda+mu)*dt)` (algebraically identical, stable there).
/// - Away from it, the direct subtract-and-divide form. This is not just an equivalent
///   simplification: `one_minus_exp_neg_over`'s non-series branch computes `exp(+|(lambda+mu)*dt|)`
///   internally, which *overflows* for a large negative `lambda*dt` (a fast-redistributing
///   compartment observed long after dosing) even though `exp_lambda_dt` has correctly
///   underflowed to `0.0` and the true product is small and finite — `0.0 * inf = NaN`. The direct
///   form only ever evaluates `exp` at a non-positive argument (`lambda <= 0`, `mu >= 0`), so it
///   can underflow but never overflow.
fn segment_convolution<T: DualNumber>(lambda: &T, mu: &T, dt: f64, exp_lambda_dt: &T) -> T {
    let denominator = lambda.add(mu);
    let scaled = denominator.scale(dt);
    if scaled.value().abs() <= 1e-4 {
        exp_lambda_dt
            .multiply(&one_minus_exp_neg_over(&scaled))
            .scale(dt)
    } else {
        let exp_neg_mu_dt = mu.scale(-dt).exp();
        exp_lambda_dt.subtract(&exp_neg_mu_dt).divide(&denominator)
    }
}

struct MammillaryState<T: DualNumber> {
    gut: T,
    /// `[central, peripheral_1, ..., peripheral_n]`.
    compartments: Vec<T>,
    infusion_rate: T,
    time: f64,
}

#[allow(clippy::too_many_arguments)]
fn propagate<T: DualNumber>(
    state: &mut MammillaryState<T>,
    target: f64,
    central_clearance: &T,
    central_volume: &T,
    peripherals: &[(T, T)],
    ka: Option<&T>,
) -> Result<()> {
    let dt = target - state.time;
    if dt < 0.0 {
        return Err(MantraError::Validation(
            "events are not time ordered".into(),
        ));
    }
    if dt == 0.0 {
        return Ok(());
    }
    let dimension = central_clearance.dimension();
    let size = peripherals.len() + 1;
    let k10 = central_clearance.divide(central_volume);
    let outflows: Vec<T> = peripherals
        .iter()
        .map(|(q, _)| q.divide(central_volume))
        .collect();
    let inflows: Vec<T> = peripherals.iter().map(|(q, v)| q.divide(v)).collect();

    let mut a = vec![vec![T::constant(0.0, dimension); size]; size];
    let mut central_outflow = k10;
    for outflow in &outflows {
        central_outflow = central_outflow.add(outflow);
    }
    a[0][0] = central_outflow.scale(-1.0);
    for i in 0..peripherals.len() {
        a[0][i + 1] = inflows[i].clone();
        a[i + 1][0] = outflows[i].clone();
        a[i + 1][i + 1] = inflows[i].scale(-1.0);
    }

    let eigenvalues = eigenvalues(&a)?;
    let projectors = projectors(&a, &eigenvalues);
    let zero = T::constant(0.0, dimension);
    let mut new_state = vec![zero.clone(); size];
    for (lambda, projector) in eigenvalues.iter().zip(projectors.iter()) {
        let exp_lambda_dt = lambda.scale(dt).exp();
        for (k, row) in projector.iter().enumerate() {
            let mut homogeneous = zero.clone();
            for (j, entry) in row.iter().enumerate() {
                homogeneous = homogeneous.add(&entry.multiply(&state.compartments[j]));
            }
            new_state[k] = new_state[k].add(&homogeneous.multiply(&exp_lambda_dt));

            let infusion_convolution = segment_convolution(lambda, &zero, dt, &exp_lambda_dt);
            let infusion_term = row[0]
                .multiply(&state.infusion_rate)
                .multiply(&infusion_convolution);
            new_state[k] = new_state[k].add(&infusion_term);

            if let Some(ka) = ka {
                let gut_convolution = segment_convolution(lambda, ka, dt, &exp_lambda_dt);
                let gut_term = row[0]
                    .multiply(ka)
                    .multiply(&state.gut)
                    .multiply(&gut_convolution);
                new_state[k] = new_state[k].add(&gut_term);
            }
        }
    }
    state.compartments = new_state;
    if let Some(ka) = ka {
        state.gut = state.gut.multiply(&ka.scale(-dt).exp());
    }
    state.time = target;
    Ok(())
}

/// The `mammillary_linear` analogue of `crate::simulate_subject_forward`: the same event-loop
/// shape (bolus/extravascular dosing into central/gut, infusion accumulation, four observation-like event
/// kinds all reading `central / central_volume`), generic over `T: DualNumber` so every
/// sensitivity order reuses this one function.
pub(crate) fn simulate_subject_forward<T: DualNumber>(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    central_clearance: T,
    central_volume: T,
    peripherals: Vec<(T, T)>,
    ka: Option<T>,
) -> Result<Vec<(Prediction, T)>> {
    let administration = match &model.kernel {
        CompiledComponent::MammillaryLinear(kernel) => kernel.administration,
        CompiledComponent::OneCompartmentLinear(_) | CompiledComponent::GenericOde(_) => {
            return Err(MantraError::Unsupported(
                "mammillary::simulate_subject_forward requires a mammillary_linear component"
                    .into(),
            ))
        }
    };
    let dimension = central_clearance.dimension();
    let size = peripherals.len() + 1;
    let mut state = MammillaryState {
        gut: T::constant(0.0, dimension),
        compartments: vec![T::constant(0.0, dimension); size],
        infusion_rate: T::constant(0.0, dimension),
        time: 0.0,
    };
    let mut predictions = Vec::new();
    for record in &subject.events {
        propagate(
            &mut state,
            record.time,
            &central_clearance,
            &central_volume,
            &peripherals,
            ka.as_ref(),
        )?;
        match record.event {
            EventKind::BolusDose { amount } => {
                if administration == AdministrationRoute::ExtravascularFirstOrder {
                    return Err(MantraError::Validation(
                        "bolus event used with extravascular model".into(),
                    ));
                }
                state.compartments[0] = state.compartments[0].add(&T::constant(amount, dimension));
            }
            EventKind::ExtravascularDose { amount } => {
                if administration != AdministrationRoute::ExtravascularFirstOrder {
                    return Err(MantraError::Validation(
                        "extravascular event used with non-extravascular model".into(),
                    ));
                }
                state.gut = state.gut.add(&T::constant(amount, dimension));
            }
            EventKind::InfusionStart { rate } => {
                if administration != AdministrationRoute::Infusion {
                    return Err(MantraError::Validation(
                        "infusion event used with non-infusion model".into(),
                    ));
                }
                state.infusion_rate = state.infusion_rate.add(&T::constant(rate, dimension));
            }
            EventKind::InfusionStop { rate } => {
                if state.infusion_rate.value() + 1e-12 < rate {
                    return Err(MantraError::Validation(
                        "infusion stop exceeds active rate".into(),
                    ));
                }
                state.infusion_rate =
                    T::constant((state.infusion_rate.value() - rate).max(0.0), dimension);
            }
            EventKind::Observation { value } => {
                let ratio = state.compartments[0].divide(&central_volume);
                predictions.push((
                    Prediction {
                        subject: subject.subject.clone(),
                        time: record.time,
                        source_row: record.source_row,
                        prediction: ratio.value(),
                        record_state: PredictionRecordState::Observed,
                        observation: Some(value),
                        lloq: None,
                        exclusion_reason: None,
                    },
                    ratio,
                ));
            }
            EventKind::CensoredObservation { lloq } => {
                let ratio = state.compartments[0].divide(&central_volume);
                predictions.push((
                    Prediction {
                        subject: subject.subject.clone(),
                        time: record.time,
                        source_row: record.source_row,
                        prediction: ratio.value(),
                        record_state: PredictionRecordState::Censored,
                        observation: None,
                        lloq: Some(lloq),
                        exclusion_reason: None,
                    },
                    ratio,
                ));
            }
            EventKind::MissingObservation => {
                let ratio = state.compartments[0].divide(&central_volume);
                predictions.push((
                    Prediction {
                        subject: subject.subject.clone(),
                        time: record.time,
                        source_row: record.source_row,
                        prediction: ratio.value(),
                        record_state: PredictionRecordState::Missing,
                        observation: None,
                        lloq: None,
                        exclusion_reason: None,
                    },
                    ratio,
                ));
            }
            EventKind::ExcludedObservation { value, ref reason } => {
                let ratio = state.compartments[0].divide(&central_volume);
                predictions.push((
                    Prediction {
                        subject: subject.subject.clone(),
                        time: record.time,
                        source_row: record.source_row,
                        prediction: ratio.value(),
                        record_state: PredictionRecordState::Excluded,
                        observation: value,
                        lloq: None,
                        exclusion_reason: Some(reason.clone()),
                    },
                    ratio,
                ));
            }
        }
    }
    Ok(predictions)
}

/// Splits a `*_mammillary_values`-family result (see `ExecutableModelPlan::mammillary_values`'s
/// doc comment for the fixed field order) into `(central_clearance, central_volume, peripherals,
/// absorption_rate)`.
pub(crate) fn unpack<T>(
    mut values: Vec<T>,
    kernel: &CompiledMammillaryLinear,
) -> (T, T, Vec<(T, T)>, Option<T>) {
    let ka = if kernel.absorption_rate.is_some() {
        values.pop()
    } else {
        None
    };
    let central_volume = values.remove(1);
    let central_clearance = values.remove(0);
    let mut peripherals = Vec::with_capacity(kernel.peripherals.len());
    let mut rest = values.into_iter();
    while let (Some(clearance), Some(volume)) = (rest.next(), rest.next()) {
        peripherals.push((clearance, volume));
    }
    (central_clearance, central_volume, peripherals, ka)
}

#[cfg(test)]
mod tests {
    use super::*;
    use mantra_model::ForwardValue;

    fn value(x: f64) -> ForwardValue {
        ForwardValue::constant(x, 0)
    }

    /// `mammillary_matrix(0.3, [(0.5, 0.2)])` from the Python verification harness used to derive
    /// this module's math: `A[0][0] = -(k10+k1i)`, `A[0][1] = ki1`, `A[1][0] = k1i`, `A[1][1] = -ki1`.
    #[test]
    fn faddeev_leverrier_matches_known_two_compartment_characteristic_polynomial() {
        let a = vec![vec![value(-0.8), value(0.2)], vec![value(0.5), value(-0.2)]];
        let coefficients = faddeev_leverrier_coefficients(&a);
        assert_eq!(coefficients.len(), 2);
        assert!((coefficients[0].value() - 1.0).abs() < 1e-10);
        assert!((coefficients[1].value() - 0.06).abs() < 1e-10);
    }

    /// Eigenvalues of the same three `mammillary_matrix`-shaped matrices (1, 2, and 3 peripherals)
    /// verified against `numpy.linalg.eigvals` before this module was written, exercising the
    /// quadratic, cubic (three-real-root branch), and Ferrari-quartic root solvers respectively.
    #[test]
    fn eigenvalues_match_known_spectra_at_each_supported_degree() {
        let a2 = vec![vec![value(-0.8), value(0.2)], vec![value(0.5), value(-0.2)]];
        let mut eigenvalues2: Vec<f64> = eigenvalues(&a2)
            .unwrap()
            .iter()
            .map(DualNumber::value)
            .collect();
        eigenvalues2.sort_by(f64::total_cmp);
        let expected2 = [-0.9358898943540674, -0.06411010564593267];
        for (got, want) in eigenvalues2.iter().zip(expected2.iter()) {
            assert!((got - want).abs() < 1e-8, "{got} vs {want}");
        }

        let a3 = vec![
            vec![value(-0.95), value(0.2), value(0.4)],
            vec![value(0.5), value(-0.2), value(0.0)],
            vec![value(0.15), value(0.0), value(-0.4)],
        ];
        let mut eigenvalues3: Vec<f64> = eigenvalues(&a3)
            .unwrap()
            .iter()
            .map(DualNumber::value)
            .collect();
        eigenvalues3.sort_by(f64::total_cmp);
        let expected3 = [
            -1.1379269684829023,
            -0.3521873329773839,
            -0.0598856985397139,
        ];
        for (got, want) in eigenvalues3.iter().zip(expected3.iter()) {
            assert!((got - want).abs() < 1e-7, "{got} vs {want}");
        }

        let a4 = vec![
            vec![value(-1.2), value(0.2), value(0.4), value(0.1)],
            vec![value(0.5), value(-0.2), value(0.0), value(0.0)],
            vec![value(0.15), value(0.0), value(-0.4), value(0.0)],
            vec![value(0.25), value(0.0), value(0.0), value(-0.1)],
        ];
        let mut eigenvalues4: Vec<f64> = eigenvalues(&a4)
            .unwrap()
            .iter()
            .map(DualNumber::value)
            .collect();
        eigenvalues4.sort_by(f64::total_cmp);
        let expected4 = [
            -1.3674067460469448,
            -0.36138709684695364,
            -0.1353141587179333,
            -0.03589199838816884,
        ];
        for (got, want) in eigenvalues4.iter().zip(expected4.iter()) {
            assert!((got - want).abs() < 1e-6, "{got} vs {want}");
        }
    }

    /// Each `propagate` case below was cross-checked against an independent
    /// `scipy.linalg.expm`-based oracle (the same technique `validation/mammillary/` uses for the
    /// checked-in evidence) before being hardcoded here as a fast regression test.
    #[test]
    fn propagate_two_compartment_bolus_matches_independent_expm_oracle() {
        let mut state = MammillaryState {
            gut: value(0.0),
            compartments: vec![value(100.0), value(0.0)],
            infusion_rate: value(0.0),
            time: 0.0,
        };
        let central_clearance = value(1.0);
        let central_volume = value(10.0);
        let peripherals = vec![(value(2.0), value(5.0))];
        propagate(
            &mut state,
            3.0,
            &central_clearance,
            &central_volume,
            &peripherals,
            None,
        )
        .unwrap();
        assert!((state.compartments[0].value() - 54.732_404_57).abs() < 1e-5);
        assert!((state.compartments[1].value() - 23.692_737_17).abs() < 1e-5);
    }

    #[test]
    fn propagate_two_compartment_infusion_matches_independent_expm_oracle() {
        let mut state = MammillaryState {
            gut: value(0.0),
            compartments: vec![value(0.0), value(0.0)],
            infusion_rate: value(5.0),
            time: 0.0,
        };
        let central_clearance = value(1.0);
        let central_volume = value(10.0);
        let peripherals = vec![(value(2.0), value(5.0))];
        propagate(
            &mut state,
            3.0,
            &central_clearance,
            &central_volume,
            &peripherals,
            None,
        )
        .unwrap();
        assert!((state.compartments[0].value() - 10.787_429_13).abs() < 1e-5);
        assert!((state.compartments[1].value() - 2.432_122_42).abs() < 1e-5);
    }

    #[test]
    fn propagate_two_compartment_extravascular_matches_independent_expm_oracle() {
        let mut state = MammillaryState {
            gut: value(100.0),
            compartments: vec![value(0.0), value(0.0)],
            infusion_rate: value(0.0),
            time: 0.0,
        };
        let central_clearance = value(1.0);
        let central_volume = value(10.0);
        let peripherals = vec![(value(2.0), value(5.0))];
        let ka = value(0.8);
        propagate(
            &mut state,
            3.0,
            &central_clearance,
            &central_volume,
            &peripherals,
            Some(&ka),
        )
        .unwrap();
        assert!((state.compartments[0].value() - 58.580_992_19).abs() < 1e-5);
        assert!((state.compartments[1].value() - 18.094_978_25).abs() < 1e-5);
    }

    #[test]
    fn propagate_three_compartment_bolus_matches_independent_expm_oracle() {
        let mut state = MammillaryState {
            gut: value(0.0),
            compartments: vec![value(50.0), value(0.0), value(0.0)],
            infusion_rate: value(0.0),
            time: 0.0,
        };
        let central_clearance = value(2.0);
        let central_volume = value(15.0);
        let peripherals = vec![(value(3.0), value(8.0)), (value(1.5), value(25.0))];
        propagate(
            &mut state,
            2.0,
            &central_clearance,
            &central_volume,
            &peripherals,
            None,
        )
        .unwrap();
        let expected = [24.724_565_09, 9.412_950_93, 6.541_351_8];
        for (got, want) in state.compartments.iter().zip(expected.iter()) {
            assert!(
                (got.value() - want).abs() < 1e-4,
                "{} vs {want}",
                got.value()
            );
        }
    }

    #[test]
    fn propagate_four_compartment_bolus_matches_independent_expm_oracle() {
        let mut state = MammillaryState {
            gut: value(0.0),
            compartments: vec![value(80.0), value(0.0), value(0.0), value(0.0)],
            infusion_rate: value(0.0),
            time: 0.0,
        };
        let central_clearance = value(1.5);
        let central_volume = value(12.0);
        let peripherals = vec![
            (value(4.0), value(6.0)),
            (value(2.0), value(20.0)),
            (value(0.8), value(30.0)),
        ];
        propagate(
            &mut state,
            1.5,
            &central_clearance,
            &central_volume,
            &peripherals,
            None,
        )
        .unwrap();
        let expected = [36.704_703_49, 15.808_669_34, 12.266_041_55, 5.216_571_75];
        for (got, want) in state.compartments.iter().zip(expected.iter()) {
            assert!(
                (got.value() - want).abs() < 1e-4,
                "{} vs {want}",
                got.value()
            );
        }
    }

    /// Diagnostic sweep (not a fixed-oracle check): scans a wide grid of central/peripheral
    /// clearance and volume values at each supported peripheral count and asserts the propagated
    /// state stays finite and nonnegative, to catch domain violations (e.g. an unguarded `sqrt`/
    /// `asin`) that only manifest away from this file's specific golden-value parameter sets —
    /// exactly the kind of excursion a fitting optimizer's line search can produce.
    #[test]
    fn propagate_stays_finite_across_a_wide_parameter_grid() {
        let scales = [0.01, 0.1, 0.5, 1.0, 2.0, 10.0, 100.0];
        for &central_clearance_scale in &scales {
            for &central_volume_scale in &scales {
                for peripheral_count in 1..=3 {
                    let peripherals: Vec<(ForwardValue, ForwardValue)> = (0..peripheral_count)
                        .map(|i| {
                            let scale = scales[(i * 2) % scales.len()];
                            let volume_scale = scales[(i * 2 + 1) % scales.len()];
                            (value(scale), value(volume_scale * 10.0))
                        })
                        .collect();
                    let mut state = MammillaryState {
                        gut: value(0.0),
                        compartments: {
                            let mut c = vec![value(100.0)];
                            c.extend(vec![value(0.0); peripheral_count]);
                            c
                        },
                        infusion_rate: value(0.0),
                        time: 0.0,
                    };
                    let central_clearance = value(central_clearance_scale);
                    let central_volume = value(central_volume_scale * 10.0);
                    for &dt in &[0.01, 0.1, 1.0, 10.0, 100.0] {
                        let target = state.time + dt;
                        let result = propagate(
                            &mut state,
                            target,
                            &central_clearance,
                            &central_volume,
                            &peripherals,
                            None,
                        );
                        assert!(
                            result.is_ok(),
                            "propagate failed for cl={central_clearance_scale} v={central_volume_scale} \
peripherals={peripherals:?} dt={dt}: {result:?}"
                        );
                        for (index, compartment) in state.compartments.iter().enumerate() {
                            assert!(
                                compartment.value().is_finite(),
                                "compartment {index} nonfinite for cl={central_clearance_scale} \
v={central_volume_scale} peripherals={peripherals:?} dt={dt}"
                            );
                            assert!(
                                compartment.value() >= -1e-6,
                                "compartment {index} negative ({}) for cl={central_clearance_scale} \
v={central_volume_scale} peripherals={peripherals:?} dt={dt}",
                                compartment.value()
                            );
                        }
                    }
                }
            }
        }
    }
}
