//! An exact reference for the discrete-time parametric g-formula with one Gaussian mediator
//! (issue #281): nested Gauss-Hermite quadrature over the mediator history, where the production
//! estimator draws it by Monte Carlo.
//!
//! For a subject with first-interval mediator `b_1`, a Markov transition
//! `B_i | B_{i-1} = b ~ N(mean(i, b), sd(i, b)^2)` and hazard `q(i, b)` (the exposure level and the
//! baseline captured by the closures), the interventional survival is `W_1(b_1)`, with
//! `W_n(b) = 1 - q(n, b)` and `W_i(b) = (1 - q(i, b)) E[W_{i+1}(B_{i+1}) | B_i = b]`, each conditional
//! expectation a Gauss-Hermite rule of `nodes` points. The cost is `nodes^(n-1)`: a check for a
//! few intervals, not a production algorithm.

use crate::agq::hermite_rule;
#[cfg(test)]
use mantra_types::math;

/// The interventional survival to the end of interval `n`; the cumulative risk is one minus it.
pub fn reference_gformula_survival(
    b1: f64,
    intervals: usize,
    nodes: usize,
    transition: &dyn Fn(usize, f64) -> (f64, f64),
    hazard: &dyn Fn(usize, f64) -> f64,
) -> f64 {
    assert!(intervals >= 1);
    let rule = hermite_rule(nodes);
    let root_two = std::f64::consts::SQRT_2;
    fn w(
        i: usize,
        b: f64,
        n: usize,
        rule: &[(f64, f64)],
        root_two: f64,
        transition: &dyn Fn(usize, f64) -> (f64, f64),
        hazard: &dyn Fn(usize, f64) -> f64,
    ) -> f64 {
        let stay = 1.0 - hazard(i, b);
        if i == n {
            return stay;
        }
        let (mean, sd) = transition(i + 1, b);
        // E[f(X)], X ~ N(mean, sd^2) = sum_k w_k f(mean + sqrt(2) sd x_k) with probability weights.
        let expectation: f64 = rule
            .iter()
            .map(|(x, weight)| {
                weight
                    * w(
                        i + 1,
                        mean + root_two * sd * x,
                        n,
                        rule,
                        root_two,
                        transition,
                        hazard,
                    )
            })
            .sum();
        stay * expectation
    }
    w(1, b1, intervals, &rule, root_two, transition, hazard)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_hazard_that_ignores_the_mediator_gives_the_product_of_survivals() {
        let s = reference_gformula_survival(1.0, 3, 12, &|_, b| (b, 0.3), &|i, _| 0.1 * i as f64);
        assert!((s - 0.9 * 0.8 * 0.7).abs() < 1e-14);
    }

    #[test]
    fn a_linear_mediator_and_exponential_hazard_match_the_lognormal_moment() {
        // Two intervals, q(2, b) = 1 - exp(-c b) and B_2 ~ N(m, s^2): the survival is
        // E[exp(-c B_2)] = exp(-c m + c^2 s^2 / 2).
        let (m, s, c) = (0.7, 0.4, 0.5);
        let survival = reference_gformula_survival(0.0, 2, 20, &|_, _| (m, s), &|i, b| {
            if i == 1 {
                0.0
            } else {
                1.0 - math::exp(-c * b)
            }
        });
        let exact = math::exp(-c * m + c * c * s * s / 2.0);
        assert!((survival - exact).abs() < 1e-12, "{survival} vs {exact}");
    }
}
