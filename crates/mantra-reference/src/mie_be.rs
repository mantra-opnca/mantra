//! An independent oracle of model-integrated-evidence bioequivalence (issue #237).
//!
//! Closed-form one-compartment first-order-absorption metrics of one dose, the paired geometric
//! mean ratio and the empirical interval, written from the formulas alone: no kernel, quadrature,
//! stream or quantile code of the production path is used. The plausible wrong reductions are here
//! too, so a test can show each is told apart from the right one.

use mantra_types::math;

/// One virtual subject's single oral dose.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OralDose {
    pub clearance: f64,
    pub volume: f64,
    pub absorption_rate: f64,
    pub bioavailability: f64,
    pub dose: f64,
}

impl OralDose {
    fn elimination(&self) -> f64 {
        self.clearance / self.volume
    }

    fn scale(&self) -> f64 {
        let (k, ka) = (self.elimination(), self.absorption_rate);
        self.bioavailability * self.dose * ka / (self.volume * (ka - k))
    }

    /// `C(t) = F D ka / (V (ka - k)) (exp(-k t) - exp(-ka t))`.
    pub fn concentration(&self, t: f64) -> f64 {
        let (k, ka) = (self.elimination(), self.absorption_rate);
        self.scale() * (math::exp(-k * t) - math::exp(-ka * t))
    }

    /// The maximum of `C` over `[0, end]`: at `ln(ka / k) / (ka - k)` when that is inside the
    /// window, at `end` otherwise (`C` rises until then).
    pub fn cmax(&self, end: f64) -> f64 {
        let (k, ka) = (self.elimination(), self.absorption_rate);
        let tmax = math::ln(ka / k) / (ka - k);
        self.concentration(tmax.min(end))
    }

    /// `integral_0^end C`.
    pub fn auc(&self, end: f64) -> f64 {
        let (k, ka) = (self.elimination(), self.absorption_rate);
        self.scale() * ((1.0 - math::exp(-k * end)) / k - (1.0 - math::exp(-ka * end)) / ka)
    }

    /// `integral_0^inf C = F D / CL`.
    pub fn auc_inf(&self) -> f64 {
        self.bioavailability * self.dose / self.clearance
    }
}

/// `exp(mean(ln t_j - ln r_j))`: the geometric mean of the paired ratios.
pub fn paired_gmr(test: &[f64], reference: &[f64]) -> f64 {
    assert_eq!(test.len(), reference.len());
    let n = test.len() as f64;
    math::exp(
        test.iter()
            .zip(reference)
            .map(|(t, r)| math::ln(*t) - math::ln(*r))
            .sum::<f64>()
            / n,
    )
}

/// A wrong reduction: the ratio of the arithmetic means.
pub fn ratio_of_means(test: &[f64], reference: &[f64]) -> f64 {
    let mean = |values: &[f64]| values.iter().sum::<f64>() / values.len() as f64;
    mean(test) / mean(reference)
}

/// The type-7 (linear interpolation) quantile, by sorting a copy.
pub fn quantile_type7(values: &[f64], p: f64) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let h = (sorted.len() - 1) as f64 * p;
    let below = h.floor() as usize;
    let above = (below + 1).min(sorted.len() - 1);
    sorted[below] + (h - below as f64) * (sorted[above] - sorted[below])
}

/// The empirical `[Q_alpha, Q_{1-alpha}]` interval of `values` at confidence `1 - 2 alpha`.
pub fn empirical_interval(values: &[f64], confidence: f64) -> (f64, f64) {
    let alpha = (1.0 - confidence) / 2.0;
    (
        quantile_type7(values, alpha),
        quantile_type7(values, 1.0 - alpha),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_closed_forms_agree_with_a_trapezoid_of_the_curve() {
        let subject = OralDose {
            clearance: 4.0,
            volume: 48.0,
            absorption_rate: 1.48,
            bioavailability: 0.9,
            dose: 4.0,
        };
        let n = 200_000;
        let end = 48.0;
        let h = end / n as f64;
        let trapezoid: f64 = (0..n)
            .map(|i| {
                0.5 * h
                    * (subject.concentration(i as f64 * h)
                        + subject.concentration((i + 1) as f64 * h))
            })
            .sum();
        assert!((trapezoid - subject.auc(end)).abs() < 1e-8 * subject.auc(end));
        let grid_max = (0..=n)
            .map(|i| subject.concentration(i as f64 * h))
            .fold(0.0, f64::max);
        assert!((grid_max - subject.cmax(end)).abs() < 1e-9 * grid_max);
        assert!(subject.auc(1e4) > 0.999_999 * subject.auc_inf());
    }

    #[test]
    fn the_ratio_of_means_is_not_the_paired_gmr() {
        let test = [1.0, 4.0];
        let reference = [2.0, 2.0];
        assert!((paired_gmr(&test, &reference) - 1.0).abs() < 1e-15);
        assert!((ratio_of_means(&test, &reference) - 1.25).abs() < 1e-15);
    }
}
