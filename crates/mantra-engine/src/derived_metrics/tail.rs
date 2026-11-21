//! The certified tail of an `integral_to_infinity` (issue #237).
//!
//! After the last state action or covariate change, a linear kernel propagates a linear
//! time-invariant system `dx/dt = A x + u` and reads the endpoint as `y = c' x + offset`. With no
//! input (`u = 0`), a read-out linear in the state (`offset = 0`) and every eigenvalue of `A`
//! negative in its real part, `x(s) = exp(A s) x(T)` decays and
//!
//! ```text
//!   integral_T^inf y = c' integral_0^inf exp(A s) ds x(T) = c' (-A)^-1 x(T),
//! ```
//!
//! exactly. Anything else is not certified, and the metric says so by its status; nothing is
//! extrapolated from a terminal slope and no finite horizon stands in for infinity.
//!
//! The generator's eigenvalues come from nalgebra's real Schur decomposition, the workspace's only
//! eigensolver for a non-symmetric matrix (`mantra_model::eigen` is the symmetric one); the solve
//! is nalgebra's partially pivoted LU.

use nalgebra::{DMatrix, DVector};

use crate::derived_metrics::probe::LinearGenerator;
use crate::derived_metrics::report::TailCertificate;

/// The method named in every certificate.
pub(crate) const METHOD: &str = "analytic_linear_generator";

/// `c' (-A)^-1 x` with its certificate, or why it is not certified. `finite_part` is the window's
/// own integral, recorded beside the tail.
pub(crate) fn certify(
    generator: &LinearGenerator,
    state: &[f64],
    from: f64,
    finite_part: f64,
) -> std::result::Result<TailCertificate, String> {
    let n = state.len();
    if generator.rates.len() != n
        || generator.rates.iter().any(|row| row.len() != n)
        || generator.inflow.len() != n
        || generator.output.len() != n
    {
        return Err(format!(
            "the kernel's linear system does not match its {n}-entry state"
        ));
    }
    if let Some(index) = generator.inflow.iter().position(|value| *value != 0.0) {
        return Err(format!(
            "an input is active after the window end (state entry {index} receives {}): the \
             system does not decay to zero",
            generator.inflow[index]
        ));
    }
    if generator.offset != 0.0 {
        return Err(format!(
            "the endpoint read-out is not linear in the state (it reads {} at the zero state)",
            generator.offset
        ));
    }
    let values: Vec<f64> = generator.rates.iter().flatten().copied().collect();
    if values.iter().chain(state).any(|value| !value.is_finite()) {
        return Err("the generator or the state at the window end is not finite".into());
    }
    let a = DMatrix::from_row_slice(n, n, &values);
    let eigenvalues = a.complex_eigenvalues();
    let mut real_parts: Vec<f64> = eigenvalues.iter().map(|lambda| lambda.re).collect();
    real_parts.sort_by(f64::total_cmp);
    let largest = eigenvalues
        .iter()
        .map(|lambda| lambda.norm())
        .fold(0.0_f64, f64::max);
    let slowest_rate = real_parts.last().map_or(f64::INFINITY, |slowest| -slowest);
    // A decay rate below rounding of the generator's largest one is not a decay the arithmetic
    // can tell from zero.
    let threshold = 1e-12 * largest.max(f64::MIN_POSITIVE);
    if slowest_rate.partial_cmp(&threshold) != Some(std::cmp::Ordering::Greater) {
        return Err(format!(
            "the generator has an eigenvalue whose real part is not negative (slowest decay rate \
             {slowest_rate:e} against the largest magnitude {largest:e}): the trajectory does not \
             decay"
        ));
    }
    let lu = (-a).lu();
    let solved = lu
        .solve(&DVector::from_column_slice(state))
        .ok_or_else(|| "the generator is singular".to_string())?;
    let tail: f64 = generator
        .output
        .iter()
        .zip(solved.iter())
        .map(|(c, z)| c * z)
        .sum();
    if !tail.is_finite() {
        return Err("the tail is not finite".into());
    }
    let total = finite_part + tail;
    Ok(TailCertificate {
        method: METHOD.into(),
        from,
        finite_part,
        tail,
        tail_fraction: if total != 0.0 { tail / total } else { 0.0 },
        slowest_rate,
        eigenvalue_real_parts: real_parts,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn oral(k: f64, ka: f64, v: f64) -> LinearGenerator {
        // State `[central, depot]`.
        LinearGenerator {
            rates: vec![vec![-k, ka], vec![0.0, -ka]],
            inflow: vec![0.0, 0.0],
            output: vec![1.0 / v, 0.0],
            offset: 0.0,
        }
    }

    #[test]
    fn the_tail_of_a_one_compartment_oral_system_is_its_closed_form() {
        let (k, ka, v) = (0.1, 1.5, 30.0);
        let (central, depot) = (2.0, 0.5);
        let certificate = certify(&oral(k, ka, v), &[central, depot], 24.0, 3.0).unwrap();
        // integral of C after T: central/(k V) + depot/(k V) (everything in the depot is absorbed
        // and then eliminated at k).
        let exact = central / (k * v) + depot / (k * v);
        assert!((certificate.tail - exact).abs() < 1e-14 * exact);
        assert!((certificate.slowest_rate - k).abs() < 1e-14);
        assert_eq!(certificate.method, METHOD);
    }

    #[test]
    fn an_uncertifiable_tail_is_named() {
        let mut active = oral(0.1, 1.5, 30.0);
        active.inflow[0] = 1.0;
        assert!(certify(&active, &[1.0, 0.0], 0.0, 0.0)
            .unwrap_err()
            .contains("input is active"));
        let mut affine = oral(0.1, 1.5, 30.0);
        affine.offset = 0.2;
        assert!(certify(&affine, &[1.0, 0.0], 0.0, 0.0)
            .unwrap_err()
            .contains("not linear"));
        // No elimination: the central amount never leaves.
        assert!(certify(&oral(0.0, 1.5, 30.0), &[1.0, 0.0], 0.0, 0.0)
            .unwrap_err()
            .contains("does not decay"));
    }
}
