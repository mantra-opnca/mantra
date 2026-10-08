//! The zero-order elimination step: `A(t) = max(A0 - K0 * t, 0)` (see
//! `crate::zero_order_elimination` for why the clamp's derivative is exact).

use mantra_model::lanes::{max, JetAlgebra, LaneMask};

use super::Elapsed;

/// A zero-order-eliminating compartment's amount after `elapsed`, from `a0`, clamped at zero. A
/// lane whose interval is an exactly-known zero keeps `a0`.
pub(crate) fn advance<T: JetAlgebra>(a0: &T, k0: &T, elapsed: &Elapsed<T>) -> T {
    let still = elapsed.is_exactly_zero();
    if still.all() {
        return a0.clone();
    }
    let zero = T::constant(0.0, a0.dimension());
    let depleted = a0.subtract(&elapsed.times(k0));
    let advanced = max(&depleted, &zero);
    if still.any() {
        T::select(still, a0, &advanced)
    } else {
        advanced
    }
}
