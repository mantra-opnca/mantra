//! Closed-form event-propagation kernel for `StructuralComponent::MammillaryLinear` (issue #32):
//! a central compartment, 0-3 distributional peripheral compartments connected only to central
//! (reversible exchange), and any number of depot (absorption) compartments each connected only
//! to central by a *one-directional* edge — no depot-to-depot chaining (that would be transit
//! absorption, which is a different closed form entirely, not a compartment-graph extension; see
//! "Capability boundary"). Generic over `DualNumber` exactly like `propagate`/
//! `simulate_subject_forward` in `lib.rs` — one propagation kernel instantiated at every
//! sensitivity order, never hand-differentiated per order.
//!
//! # Math
//!
//! Between events, the central+peripheral amounts `x = [central, peripheral_1..n]` evolve as
//! `dx/dt = A x` (homogeneous decay/transfer) plus central's own directly-dosed constant infusion
//! forcing, exactly as in the predecessor of this module (see git history for the derivation) —
//! `A` unaffected by depots:
//!
//! ```text
//! A[0][0] = -(k10 + sum_i k1i),  A[0][i] = ki1,  A[i][0] = k1i,  A[i][i] = -ki1
//! ```
//!
//! Each depot's own amount is tracked *outside* `x` and evolves independently, `d(depot)/dt =
//! -rate*depot + forcing`, receiving its own instantaneous (bolus) and/or constant-rate
//! (zero-order) dosing and decaying at its own first-order `rate` into central — this is
//! deliberately **not** folded into the same matrix `A` the way a peripheral is. A depot's edge
//! into central is one-directional (unlike a peripheral's reversible exchange), so the augmented
//! `[central+peripherals; depot_1; depot_2; ...]` system is block-triangular in that ordering:
//! its true spectrum is exactly the central+peripheral block's eigenvalues (solved below, bounded
//! by the Abel-Ruffini degree-4 ceiling) *union* each depot's own `-rate` (trivially an eigenvalue
//! already — no root-finding needed, and no contribution to that ceiling). Multiple depots are
//! therefore unbounded in count, not subject to the peripheral-count restriction; see
//! `StructuralComponent::MammillaryLinear`'s doc comment. This is the direct multi-depot
//! generalization of the single-first-order-absorption predecessor of this module, which
//! special-cased one decoupled `gut` scalar the same way.
//!
//! Each depot's contribution to central over a segment is two convolutions of its own decay
//! against each central eigenmode `exp(lambda*t)`, both expressed via the shared
//! `segment_convolution(lambda, mu, dt, exp_lambda_dt) = (exp(lambda*dt)-exp(-mu*dt))/(lambda+mu)`
//! helper (already used for central's own infusion forcing, `mu = 0`):
//!
//! - The depot's *initial amount* decaying at `mu = rate` contributes
//!   `rate * depot(0) * segment_convolution(lambda, rate, dt, exp_lambda_dt)` — algebraically
//!   identical to the predecessor's `gut_term`.
//! - The depot's *constant forcing* `F` (zero-order dosing) ramping the depot toward `F/rate`
//!   contributes `F * (segment_convolution(lambda, 0, dt, exp_lambda_dt) -
//!   segment_convolution(lambda, rate, dt, exp_lambda_dt))` — derived by direct integration of
//!   `depot(s) = depot(0)*exp(-rate*s) + (F/rate)*(1-exp(-rate*s))` against `exp(lambda*(dt-s))`;
//!   reuses the same two convolution evaluations already needed for the first term, no new
//!   special function.
//!
//! `A` is a compartmental matrix with strictly negative real eigenvalues (the central+peripheral
//! block is similar, via `D = diag(1, sqrt(V0/V1), ...)`, to a symmetric matrix, since `k1i * V0 =
//! ki1 * Vi` — the shared inter-compartmental clearance — so its eigenvalues are real; central
//! clearance `k10 > 0` makes them strictly negative). This module:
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
//! 4. Superposes central's own infusion forcing and every depot's two convolution terms via
//!    variation-of-parameters against the same central+peripheral spectral decomposition, using
//!    the numerically stable `one_minus_exp_neg_over` helper from `lib.rs` (shared, not
//!    duplicated) for the removable `lambda_i -> 0` / `lambda_i + rate -> 0` singularities.
//!
//! All four steps were verified numerically against `scipy.linalg.expm` and `numpy.roots` (random
//! mammillary matrices, 1-3 peripherals, both forcing terms) before this file was written; see the
//! independent `mantra-reference::ode::expm`-based oracle in `validation/mammillary/` for the
//! checked-in, ongoing version of that check, extended to depot topologies alongside it.
//!
//! # Capability boundary
//!
//! Two *distinct* eigenvalues that happen to be very close (or, more severely, exactly repeated)
//! are not specially handled: the Sylvester projector formula divides by `lambda_i - lambda_j`,
//! and the root-max selection in `quartic_roots`'s resolvent step uses `DualNumber::max`, which is
//! only mildly non-smooth exactly at a crossover. This module accepts that gap rather than adding
//! confluent/generalized-eigenvector machinery; `validation/mammillary/README.md` documents it and
//! the checked-in fixtures use well-separated rate constants so it is never exercised there. The
//! same removable-singularity gap applies to a depot `rate` that happens to exactly equal `-lambda`
//! for some central eigenvalue (handled by `segment_convolution`'s own near-zero branch) or to
//! equal another depot's `rate` (harmless — depots don't interact with each other at all, each is
//! an independent 1-D system). Simultaneous central-direct and depot dosing (e.g. an IV loading
//! dose alongside an oral maintenance regimen) is out of scope — `compile()` rejects it; see
//! `StructuralComponent::MammillaryLinear`'s doc comment. Transit absorption (Savic-style
//! continuous-shape or fixed-N Erlang) is out of scope entirely and deliberately unreachable from
//! this module: it is not a compartment-graph extension (a depot decaying into another depot would
//! only reproduce the fixed-integer-N case, and even that isn't exposed here — see issue #32
//! follow-ups) — it needs the regularized incomplete gamma function and its own multi-dose-history
//! handling, a materially different closed form.

use crate::{one_minus_exp_neg_over, Prediction, PredictionRecordState};
use mantra_data::{EventKind, SubjectEvents};
use mantra_model::{
    AdministrationRoute, CompiledComponent, CompiledMammillaryLinear, DepotDosing, DualNumber,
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

/// One depot's engine-side individual values: the first-order rate constant into central, plus
/// the metadata (`dosing`, `dose_fraction`) `simulate_subject_forward` needs to route dosing
/// events. `unpack` builds this from `CompiledDepotCompartment` plus the flat individual-value
/// order `ExecutableModelPlan::mammillary_component_ids` defines.
pub(crate) struct DepotSpec<T: DualNumber> {
    rate_constant: T,
    dosing: DepotDosing,
    dose_fraction: Option<T>,
}

struct MammillaryState<T: DualNumber> {
    /// `[central, peripheral_1..n]` only — depots are tracked separately below; see the module
    /// doc comment for why folding them into this matrix would needlessly cost peripheral-count
    /// budget for a one-directional edge that doesn't need root-finding at all.
    compartments: Vec<T>,
    /// Central's own directly-dosed constant forcing rate (IV infusion only).
    infusion_rate: T,
    /// Each depot's own amount and active constant forcing rate (zero-order dosing), in
    /// declaration order — parallel to the `depots: &[DepotSpec<T>]` argument `propagate` and
    /// `simulate_subject_forward` are called with.
    depot_amounts: Vec<T>,
    depot_forcing_rate: Vec<T>,
    time: f64,
}

pub(crate) fn mammillary_rate_matrix<T: DualNumber>(
    central_clearance: &T,
    central_volume: &T,
    peripherals: &[(T, T)],
) -> Matrix<T> {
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
    a
}

pub(crate) fn mammillary_spectral_decomposition<T: DualNumber>(
    central_clearance: &T,
    central_volume: &T,
    peripherals: &[(T, T)],
) -> Result<(Vec<T>, Vec<Matrix<T>>)> {
    let a = mammillary_rate_matrix(central_clearance, central_volume, peripherals);
    let e = eigenvalues(&a)?;
    let p = projectors(&a, &e);
    Ok((e, p))
}

fn propagate<T: DualNumber>(
    state: &mut MammillaryState<T>,
    target: f64,
    central_clearance: &T,
    central_volume: &T,
    peripherals: &[(T, T)],
    depots: &[DepotSpec<T>],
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
    let (eigenvalues, projectors) =
        mammillary_spectral_decomposition(central_clearance, central_volume, peripherals)?;
    let zero = T::constant(0.0, dimension);
    let mut new_state = vec![zero.clone(); size];
    for (lambda, projector) in eigenvalues.iter().zip(projectors.iter()) {
        let exp_lambda_dt = lambda.scale(dt).exp();
        let infusion_convolution = segment_convolution(lambda, &zero, dt, &exp_lambda_dt);
        for (k, row) in projector.iter().enumerate() {
            let mut homogeneous = zero.clone();
            for (j, entry) in row.iter().enumerate() {
                homogeneous = homogeneous.add(&entry.multiply(&state.compartments[j]));
            }
            new_state[k] = new_state[k].add(&homogeneous.multiply(&exp_lambda_dt));

            let infusion_term = row[0]
                .multiply(&state.infusion_rate)
                .multiply(&infusion_convolution);
            new_state[k] = new_state[k].add(&infusion_term);

            for (i, depot) in depots.iter().enumerate() {
                let depot_convolution =
                    segment_convolution(lambda, &depot.rate_constant, dt, &exp_lambda_dt);
                let bolus_term = row[0]
                    .multiply(&depot.rate_constant)
                    .multiply(&state.depot_amounts[i])
                    .multiply(&depot_convolution);
                new_state[k] = new_state[k].add(&bolus_term);

                let forcing_diff = infusion_convolution.subtract(&depot_convolution);
                let forcing_term = row[0]
                    .multiply(&state.depot_forcing_rate[i])
                    .multiply(&forcing_diff);
                new_state[k] = new_state[k].add(&forcing_term);
            }
        }
    }
    state.compartments = new_state;

    // Each depot's own amount evolves independently of everything above (a 1-D system: bolus
    // decays at `rate`, constant forcing `F` ramps it toward `F/rate`).
    for (i, depot) in depots.iter().enumerate() {
        let decay = depot.rate_constant.scale(-dt).exp();
        let steady_state = state.depot_forcing_rate[i]
            .multiply(&one_minus_exp_neg_over(&depot.rate_constant.scale(dt)))
            .scale(dt);
        state.depot_amounts[i] = state.depot_amounts[i].multiply(&decay).add(&steady_state);
    }
    state.time = target;
    Ok(())
}

/// The `mammillary_linear` analogue of `crate::simulate_subject_forward`: the same event-loop
/// shape (bolus/extravascular dosing into central or a depot, infusion accumulation, five
/// observation-like event kinds all reading `central / central_volume`), generic over
/// `T: DualNumber` so every sensitivity order reuses this one function.
pub(crate) fn simulate_subject_forward<T: DualNumber>(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    central_clearance: T,
    central_volume: T,
    peripherals: Vec<(T, T)>,
    depots: Vec<DepotSpec<T>>,
) -> Result<Vec<(Prediction, T)>> {
    let administration = match &model.kernel {
        CompiledComponent::MammillaryLinear(kernel) => kernel.administration,
        CompiledComponent::OneCompartmentLinear(_)
        | CompiledComponent::GenericOde(_)
        | CompiledComponent::OneCompartmentMichaelisMenten(_)
        | CompiledComponent::OneCompartmentZeroOrderElimination(_)
        | CompiledComponent::TransitAbsorptionLinear(_)
        | CompiledComponent::MatrixExponential(_) => {
            return Err(MantraError::Unsupported(
                "mammillary::simulate_subject_forward requires a mammillary_linear component"
                    .into(),
            ))
        }
    };
    let dimension = central_clearance.dimension();
    let size = peripherals.len() + 1;
    let mut state = MammillaryState {
        compartments: vec![T::constant(0.0, dimension); size],
        infusion_rate: T::constant(0.0, dimension),
        depot_amounts: vec![T::constant(0.0, dimension); depots.len()],
        depot_forcing_rate: vec![T::constant(0.0, dimension); depots.len()],
        time: 0.0,
    };
    // Depots eligible for an instantaneous (`ExtravascularDose`) dose, and depots eligible for a
    // constant-rate (`InfusionStart`/`InfusionStop`) dose, each as `(depot index, fraction of the
    // event's amount/rate)` — a lone eligible target with no declared `dose_fraction` implicitly
    // takes the whole event (`compile()` requires an explicit fraction whenever more than one
    // target is eligible for the same event kind). Central is its own zero-order target when
    // `administration == Infusion` and there are no depots (`compile()` forbids central-direct
    // and depot dosing together, so `central_is_zero_order_target` and a nonempty
    // `zero_order_depot_targets` never coexist).
    let one = T::constant(1.0, dimension);
    let bolus_depot_targets: Vec<(usize, T)> = depots
        .iter()
        .enumerate()
        .filter(|(_, d)| matches!(d.dosing, DepotDosing::Bolus | DepotDosing::Both))
        .map(|(i, d)| (i, d.dose_fraction.clone().unwrap_or_else(|| one.clone())))
        .collect();
    let zero_order_depot_targets: Vec<(usize, T)> = depots
        .iter()
        .enumerate()
        .filter(|(_, d)| matches!(d.dosing, DepotDosing::ZeroOrder | DepotDosing::Both))
        .map(|(i, d)| (i, d.dose_fraction.clone().unwrap_or_else(|| one.clone())))
        .collect();
    let central_is_zero_order_target =
        depots.is_empty() && administration == AdministrationRoute::Infusion;
    let mut predictions = Vec::new();
    for record in &subject.events {
        propagate(
            &mut state,
            record.time,
            &central_clearance,
            &central_volume,
            &peripherals,
            &depots,
        )?;
        match record.event {
            EventKind::BolusDose { amount } => {
                if !depots.is_empty() {
                    return Err(MantraError::Validation(
                        "bolus event used with a model that declares depot compartments; use \
extravascular_dose instead"
                            .into(),
                    ));
                }
                if administration != AdministrationRoute::IvBolus {
                    return Err(MantraError::Validation(
                        "bolus event used with non-bolus model".into(),
                    ));
                }
                state.compartments[0] = state.compartments[0].add(&T::constant(amount, dimension));
            }
            EventKind::ExtravascularDose { amount } => {
                if bolus_depot_targets.is_empty() {
                    return Err(MantraError::Validation(
                        "extravascular event used with a model that has no bolus-dosed depot"
                            .into(),
                    ));
                }
                for (index, fraction) in &bolus_depot_targets {
                    state.depot_amounts[*index] = state.depot_amounts[*index]
                        .add(&T::constant(amount, dimension).multiply(fraction));
                }
            }
            EventKind::InfusionStart { rate } => {
                if central_is_zero_order_target {
                    state.infusion_rate = state.infusion_rate.add(&T::constant(rate, dimension));
                } else if !zero_order_depot_targets.is_empty() {
                    for (index, fraction) in &zero_order_depot_targets {
                        state.depot_forcing_rate[*index] = state.depot_forcing_rate[*index]
                            .add(&T::constant(rate, dimension).multiply(fraction));
                    }
                } else {
                    return Err(MantraError::Validation(
                        "infusion event used with a model that has no zero-order-dosed target"
                            .into(),
                    ));
                }
            }
            EventKind::InfusionStop { rate } => {
                if central_is_zero_order_target {
                    if state.infusion_rate.value() + 1e-12 < rate {
                        return Err(MantraError::Validation(
                            "infusion stop exceeds active rate".into(),
                        ));
                    }
                    state.infusion_rate =
                        T::constant((state.infusion_rate.value() - rate).max(0.0), dimension);
                } else if !zero_order_depot_targets.is_empty() {
                    for (index, fraction) in &zero_order_depot_targets {
                        let stop_rate = rate * fraction.value();
                        if state.depot_forcing_rate[*index].value() + 1e-12 < stop_rate {
                            return Err(MantraError::Validation(
                                "infusion stop exceeds active rate".into(),
                            ));
                        }
                        state.depot_forcing_rate[*index] = T::constant(
                            (state.depot_forcing_rate[*index].value() - stop_rate).max(0.0),
                            dimension,
                        );
                    }
                } else {
                    return Err(MantraError::Validation(
                        "infusion event used with a model that has no zero-order-dosed target"
                            .into(),
                    ));
                }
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
/// depots)`. Depot values are last in that flat order (each depot contributing its rate constant
/// then, only if declared, its dose fraction), so they're popped off the back in reverse
/// declaration order and the resulting list reversed back into place.
#[allow(clippy::type_complexity)]
pub(crate) fn unpack<T: DualNumber>(
    mut values: Vec<T>,
    kernel: &CompiledMammillaryLinear,
) -> (T, T, Vec<(T, T)>, Vec<DepotSpec<T>>) {
    let mut depots = Vec::with_capacity(kernel.depots.len());
    for depot_kernel in kernel.depots.iter().rev() {
        let dose_fraction = if depot_kernel.dose_fraction.is_some() {
            values.pop()
        } else {
            None
        };
        let rate_constant = values
            .pop()
            .expect("mammillary_component_ids/unpack order mismatch");
        depots.push(DepotSpec {
            rate_constant,
            dosing: depot_kernel.dosing,
            dose_fraction,
        });
    }
    depots.reverse();
    let central_volume = values.remove(1);
    let central_clearance = values.remove(0);
    let mut peripherals = Vec::with_capacity(kernel.peripherals.len());
    let mut rest = values.into_iter();
    while let (Some(clearance), Some(volume)) = (rest.next(), rest.next()) {
        peripherals.push((clearance, volume));
    }
    (central_clearance, central_volume, peripherals, depots)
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
            compartments: vec![value(100.0), value(0.0)],
            infusion_rate: value(0.0),
            depot_amounts: vec![],
            depot_forcing_rate: vec![],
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
            &[],
        )
        .unwrap();
        assert!((state.compartments[0].value() - 54.732_404_57).abs() < 1e-5);
        assert!((state.compartments[1].value() - 23.692_737_17).abs() < 1e-5);
    }

    #[test]
    fn propagate_two_compartment_infusion_matches_independent_expm_oracle() {
        let mut state = MammillaryState {
            compartments: vec![value(0.0), value(0.0)],
            infusion_rate: value(5.0),
            depot_amounts: vec![],
            depot_forcing_rate: vec![],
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
            &[],
        )
        .unwrap();
        assert!((state.compartments[0].value() - 10.787_429_13).abs() < 1e-5);
        assert!((state.compartments[1].value() - 2.432_122_42).abs() < 1e-5);
    }

    /// A depot decaying first-order into central, tracked off the shared central+peripheral
    /// matrix (see module doc comment), should reproduce the same golden central/peripheral
    /// values the predecessor of this module computed via a hand-special-cased decoupled `gut`
    /// scalar with its own `exp(-Ka*dt)` decay — this is the *same* system, generalized to any
    /// number of depots without folding them into the root-solved matrix.
    #[test]
    fn propagate_two_compartment_extravascular_depot_matches_independent_expm_oracle() {
        let mut state = MammillaryState {
            compartments: vec![value(0.0), value(0.0)],
            infusion_rate: value(0.0),
            depot_amounts: vec![value(100.0)],
            depot_forcing_rate: vec![value(0.0)],
            time: 0.0,
        };
        let central_clearance = value(1.0);
        let central_volume = value(10.0);
        let peripherals = vec![(value(2.0), value(5.0))];
        let depots = vec![DepotSpec {
            rate_constant: value(0.8),
            dosing: DepotDosing::Bolus,
            dose_fraction: None,
        }];
        propagate(
            &mut state,
            3.0,
            &central_clearance,
            &central_volume,
            &peripherals,
            &depots,
        )
        .unwrap();
        assert!((state.compartments[0].value() - 58.580_992_19).abs() < 1e-5);
        assert!((state.compartments[1].value() - 18.094_978_25).abs() < 1e-5);
        let expected_depot = 100.0 * (-0.8_f64 * 3.0).exp();
        assert!((state.depot_amounts[0].value() - expected_depot).abs() < 1e-6);
    }

    /// The zero-order (constant-forcing) depot term is new math this module's predecessor never
    /// had (the old `gut` scalar was bolus-only) — cross-checked here against the closed form
    /// derived by direct integration in the module doc comment,
    /// `Central(t) = F*[(1-exp(-k10*t))/k10 - (exp(-k10*t)-exp(-rate*t))/(rate-k10)]` and
    /// `Depot(t) = (F/rate)*(1-exp(-rate*t))`, for a plain one-compartment central (no
    /// peripherals) with `k10=1.0`, `rate=0.8`, `F=5.0`, computed independently in Python.
    #[test]
    fn propagate_one_compartment_zero_order_depot_matches_hand_derived_closed_form() {
        let mut state = MammillaryState {
            compartments: vec![value(0.0)],
            infusion_rate: value(0.0),
            depot_amounts: vec![value(0.0)],
            depot_forcing_rate: vec![value(5.0)],
            time: 0.0,
        };
        let central_clearance = value(1.0);
        let central_volume = value(1.0);
        let depots = vec![DepotSpec {
            rate_constant: value(0.8),
            dosing: DepotDosing::ZeroOrder,
            dose_fraction: None,
        }];
        propagate(
            &mut state,
            3.0,
            &central_clearance,
            &central_volume,
            &[],
            &depots,
        )
        .unwrap();
        assert!((state.compartments[0].value() - 3.727_792_535_121_967).abs() < 1e-9);
        assert!((state.depot_amounts[0].value() - 5.683_012_791_941_172).abs() < 1e-9);
    }

    #[test]
    fn propagate_three_compartment_bolus_matches_independent_expm_oracle() {
        let mut state = MammillaryState {
            compartments: vec![value(50.0), value(0.0), value(0.0)],
            infusion_rate: value(0.0),
            depot_amounts: vec![],
            depot_forcing_rate: vec![],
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
            &[],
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
            compartments: vec![value(80.0), value(0.0), value(0.0), value(0.0)],
            infusion_rate: value(0.0),
            depot_amounts: vec![],
            depot_forcing_rate: vec![],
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
            &[],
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
                        compartments: {
                            let mut c = vec![value(100.0)];
                            c.extend(vec![value(0.0); peripheral_count]);
                            c
                        },
                        infusion_rate: value(0.0),
                        depot_amounts: vec![],
                        depot_forcing_rate: vec![],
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
                            &[],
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
