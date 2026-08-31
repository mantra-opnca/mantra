//! Independent closed-form reference functions used only by validation.

pub fn one_compartment_iv_bolus(dose: f64, cl: f64, v: f64, time: f64) -> f64 {
    dose / v * (-cl / v * time).exp()
}

pub fn one_compartment_oral(dose: f64, cl: f64, v: f64, ka: f64, time: f64) -> f64 {
    let k = cl / v;
    if (ka - k).abs() < 1e-10 {
        dose / v * ka * time * (-k * time).exp()
    } else {
        dose / v * ka / (ka - k) * ((-k * time).exp() - (-ka * time).exp())
    }
}

/// Independent closed-form eigenvalues for a real symmetric 2x2 matrix.
pub fn symmetric_2x2_eigenvalues(a: f64, b: f64, d: f64) -> [f64; 2] {
    let center = 0.5 * (a + d);
    let radius = (0.25 * (a - d).powi(2) + b.powi(2)).sqrt();
    [center + radius, center - radius]
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn oral_is_zero_at_zero() {
        assert_eq!(one_compartment_oral(100.0, 4.0, 20.0, 1.2, 0.0), 0.0);
    }

    #[test]
    fn symmetric_eigenvalues_match_diagonal_case() {
        assert_eq!(symmetric_2x2_eigenvalues(5.0, 0.0, 2.0), [5.0, 2.0]);
    }
}
