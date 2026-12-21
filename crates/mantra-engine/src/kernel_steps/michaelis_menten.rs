//! The Michaelis-Menten step: `A(t) = Km * W0(z)`, `z = (A0 / Km) * exp((A0 - Vmax * t) / Km)`
//! (see `crate::michaelis_menten` for the derivation).

use mantra_model::lanes::{branch, JetAlgebra, LaneMask, LaneScalar, MaskOf};

use super::Elapsed;

/// Number of Halley iterations [`lambert_w0`] always runs, deliberately with **no early exit**:
/// early-exiting on the *value*'s convergence risks leaving a carrier's derivative entries
/// under-converged, since deriving through a fixed-point iteration only recovers the true
/// implicit derivative once the iteration itself has converged at that order too. Halley's method
/// is cubically convergent, so this many iterations converges every order tested
/// (`lambert_w0_higher_order_derivatives_are_converged_not_just_the_value`) with wide margin. A
/// fixed count is also what lets several lanes share the loop.
pub(crate) const HALLEY_ITERATIONS: usize = 15;

/// Lambert W, principal branch (`W0`), via Halley's method on `w * e^w - z = 0`, and the lanes in
/// which a logarithm of the seed was refused (`z` below `-1`, which this kernel's `z >= 0` never
/// is). Built from `+ - * / exp log` alone, so every carrier differentiates through the
/// iteration.
pub(crate) fn lambert_w0<T: JetAlgebra>(z: &T) -> (T, MaskOf<T>) {
    let dimension = z.dimension();
    let one = T::constant(1.0, dimension);
    let two = T::constant(2.0, dimension);
    // Seed: Winitzki's global approximation (accurate to a few percent for every z >= 0),
    // independently re-derived in mantra_reference::nonlinear_ode::lambert_w0's doc comment.
    let (l1, refused_first) = one.add(z).log();
    let (l2, refused_second) = one.add(&l1).log();
    let mut w = l1.multiply(&one.subtract(&l2.divide(&two.add(&l1))));
    for _ in 0..HALLEY_ITERATIONS {
        let ew = w.exp();
        let wew = w.multiply(&ew);
        let f = wew.subtract(z);
        let denom = ew
            .multiply(&w.add(&one))
            .subtract(&w.add(&two).multiply(&f).divide(&w.scale(2.0).add(&two)));
        w = w.subtract(&f.divide(&denom));
    }
    (w, refused_first.or(refused_second))
}

/// A Michaelis-Menten-eliminating compartment's amount after `elapsed`, from `a0`, and the lanes
/// in which the scalar step reports an error (a logarithm of a value that is not positive).
///
/// A lane keeps `a0` where its interval is an exactly-known zero and where nothing has been
/// dosed yet (`a0 < 0`, or `a0 == 0` unless it `carries_sensitivity`), which avoids the
/// logarithm of zero. An exactly-zero `a0` that carries sensitivity (a parameter-valued
/// baseline, issue #105) is not kept: `A = Km * W0(z)` is analytic at `A0 = 0` (`W0(z) = z - z^2
/// + ...`, so `dA/dA0 = exp(-Vmax * t / Km)` there), and keeping `a0` would drop that
/// derivative. `z` is then formed without a logarithm.
pub(crate) fn advance<T: JetAlgebra>(
    a0: &T,
    vmax: &T,
    km: &T,
    elapsed: &Elapsed<T>,
    carries_sensitivity: bool,
) -> (T, MaskOf<T>) {
    let zero = T::Scalar::splat(0.0);
    let none = MaskOf::<T>::splat(false);
    // The amount's own sign: on the log-space carrier (issue #357) an amount below `f64`'s range
    // reads `0` as a value and is still an amount that decays.
    let sign = a0.value_for_sign();
    let empty = sign.equals(zero);
    let kept = elapsed
        .is_exactly_zero()
        .or(sign.less_than(zero))
        .or(if carries_sensitivity { none } else { empty });
    if kept.all() {
        return (a0.clone(), none);
    }
    let elapsed_over_km = a0.subtract(&elapsed.times(vmax)).divide(km);
    let mut refused = none;
    let z = branch(
        empty,
        || a0.divide(km).multiply(&elapsed_over_km.exp()),
        || {
            let (log_a0, refused_a0) = a0.log();
            let (log_km, refused_km) = km.log();
            // The lanes that take this arm: the others' logarithms are not theirs.
            refused = refused_a0.or(refused_km).and(empty.not());
            log_a0.subtract(&log_km).add(&elapsed_over_km).exp()
        },
    );
    let (w, refused_w) = lambert_w0(&z);
    let advanced = km.multiply(&w);
    (
        if kept.any() {
            T::select(kept, a0, &advanced)
        } else {
            advanced
        },
        refused.or(refused_w).and(kept.not()),
    )
}
