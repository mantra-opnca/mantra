//! Normals on an ordinal covariate's thresholds, restricted to their order (issue #494,
//! `docs/population-priors.md` section 19), on the chart the thresholds are fitted on: `c_1 =
//! tau_1`, `c_t = ln(tau_t - tau_{t-1})`.
//!
//! ```text
//! -log p = sum_t [ 1/2 ((tau_t - m_t) / s_t)^2 + ln s_t + 1/2 ln(2 pi) ] + const
//! ```
//!
//! The constant is the log of the probability the unrestricted normals give the order, which moves
//! no estimate and no derivative and is not computed: the factor is normalized for one threshold
//! alone. The density is on the thresholds, evaluated at the chart's point with no Jacobian, as
//! every natural-measure factor is; a sampler adds `-ln|d tau / d c| = -sum_{t > 1} c_t`.

use mantra_types::math;

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct OrderedNormalDensity {
    pub(crate) mean: Vec<f64>,
    pub(crate) sd: Vec<f64>,
}

/// The value, gradient, Hessian and positive semidefinite metric over the chart.
pub(crate) type OrderedNormalTerm = (f64, Vec<f64>, Vec<Vec<f64>>, Vec<Vec<f64>>);

impl OrderedNormalDensity {
    /// The thresholds at the chart point `c`.
    pub(crate) fn thresholds(c: &[f64]) -> Vec<f64> {
        let mut at = c[0];
        std::iter::once(at)
            .chain(c[1..].iter().map(|&gap| {
                at += math::exp(gap);
                at
            }))
            .collect()
    }

    /// The chart point of ordered thresholds; `None` where they are not in order.
    pub(crate) fn chart(thresholds: &[f64]) -> Option<Vec<f64>> {
        let gaps: Vec<f64> = thresholds.windows(2).map(|w| w[1] - w[0]).collect();
        gaps.iter().all(|gap| *gap > 0.0).then(|| {
            std::iter::once(thresholds[0])
                .chain(gaps.iter().map(|&gap| math::ln(gap)))
                .collect()
        })
    }

    pub(crate) fn term(&self, c: &[f64]) -> OrderedNormalTerm {
        let k = c.len();
        let tau = Self::thresholds(c);
        // d tau_t / d c_j is this for every t >= j.
        let rate: Vec<f64> = (0..k)
            .map(|j| if j == 0 { 1.0 } else { math::exp(c[j]) })
            .collect();
        let half_log_two_pi = 0.5 * math::ln(2.0 * std::f64::consts::PI);
        let mut value = 0.0;
        // Sums over t >= j of the residuals' first and second derivatives.
        let mut first = vec![0.0; k];
        let mut second = vec![0.0; k];
        let (mut slope, mut curvature) = (0.0, 0.0);
        for t in (0..k).rev() {
            let r = (tau[t] - self.mean[t]) / self.sd[t];
            value += 0.5 * r * r + math::ln(self.sd[t]) + half_log_two_pi;
            slope += r / self.sd[t];
            curvature += 1.0 / (self.sd[t] * self.sd[t]);
            first[t] = slope;
            second[t] = curvature;
        }
        let metric: Vec<Vec<f64>> = (0..k)
            .map(|i| {
                (0..k)
                    .map(|j| rate[i] * rate[j] * second[i.max(j)])
                    .collect()
            })
            .collect();
        let mut hessian = metric.clone();
        for j in 1..k {
            hessian[j][j] += rate[j] * first[j];
        }
        let gradient = rate.iter().zip(&first).map(|(r, f)| r * f).collect();
        (value, gradient, hessian, metric)
    }
}

#[cfg(test)]
mod tests {
    use super::super::dirichlet::DirichletDensity;
    use super::*;

    /// Central differences of `f` at `x`: the gradient, and the Hessian from `g`.
    fn differences(f: impl Fn(&[f64]) -> (f64, Vec<f64>), x: &[f64]) -> (Vec<f64>, Vec<Vec<f64>>) {
        let h = 1e-5;
        let at = |i: usize, by: f64| {
            let mut y = x.to_vec();
            y[i] += by;
            f(&y)
        };
        (0..x.len())
            .map(|i| {
                let (up, down) = (at(i, h), at(i, -h));
                let row = up.1.iter().zip(&down.1).map(|(a, b)| (a - b) / (2.0 * h));
                ((up.0 - down.0) / (2.0 * h), row.collect::<Vec<f64>>())
            })
            .unzip()
    }

    fn close(a: &[f64], b: &[f64]) {
        for (a, b) in a.iter().zip(b) {
            assert!((a - b).abs() < 1e-7 * b.abs().max(1.0), "{a} against {b}");
        }
    }

    #[test]
    fn an_ordered_normal_is_its_normals_at_the_thresholds() {
        let density = OrderedNormalDensity {
            mean: vec![-0.5, 0.2, 1.4],
            sd: vec![0.8, 1.1, 0.6],
        };
        let c = [-0.9, 0.3, -0.4];
        let tau = OrderedNormalDensity::thresholds(&c);
        assert!(tau[0] < tau[1] && tau[1] < tau[2]);
        close(&OrderedNormalDensity::chart(&tau).unwrap(), &c);
        assert_eq!(OrderedNormalDensity::chart(&[0.0, -1.0]), None);
        let written: f64 = (0..3)
            .map(|t| {
                let r = (tau[t] - density.mean[t]) / density.sd[t];
                0.5 * r * r + math::ln(density.sd[t] * (2.0 * std::f64::consts::PI).sqrt())
            })
            .sum();
        let (value, gradient, hessian, _) = density.term(&c);
        close(&[value], &[written]);
        let (by_value, by_gradient) = differences(
            |c| {
                let term = density.term(c);
                (term.0, term.1)
            },
            &c,
        );
        close(&gradient, &by_value);
        close(&hessian.concat(), &by_gradient.concat());
    }

    #[test]
    fn a_dirichlet_is_normalized_and_its_derivatives_are_its_values() {
        let density = DirichletDensity::new(vec![2.0, 3.5, 1.2]);
        let a = [0.4, -0.7];
        let (_, gradient, hessian) = density.term(&a);
        let (by_value, by_gradient) = differences(
            |a| {
                let term = density.term(a);
                (term.0, term.1)
            },
            &a,
        );
        close(&gradient, &by_value);
        close(&hessian.concat(), &by_gradient.concat());
        // The density on the chart, its Jacobian included, integrates to one.
        let two = DirichletDensity::new(vec![2.0, 3.5]);
        let step = 0.01;
        let mass: f64 = (-4000..=4000)
            .map(|i| {
                let a = [step * f64::from(i)];
                let (jacobian, _) = DirichletDensity::jacobian(2, &a);
                step * math::exp(-two.term(&a).0 - jacobian)
            })
            .sum();
        close(&[mass], &[1.0]);
        // The Jacobian is the determinant of the weights' derivative.
        let weights = |a: &[f64]| {
            let total = 1.0 + math::exp(a[0]) + math::exp(a[1]);
            vec![math::exp(a[0]) / total, math::exp(a[1]) / total]
        };
        let (_, columns) = differences(|a| (0.0, weights(a)), &a);
        let determinant = columns[0][0] * columns[1][1] - columns[0][1] * columns[1][0];
        close(
            &[DirichletDensity::jacobian(3, &a).0],
            &[-math::ln(determinant)],
        );
    }
}
