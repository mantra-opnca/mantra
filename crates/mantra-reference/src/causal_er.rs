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

/// The interventional primary cumulative incidence to the end of interval `n` under a competing
/// event (issue #338), by the same nested quadrature. `competing(i, b)` is the competing cause's
/// discrete-time hazard; `competing_first` says which cause is decided first within an interval.
/// Per interval, with `S` the event-free survival into it: competing first adds
/// `S r` to the competing incidence and `S (1 - r) q` to the primary; primary first adds `S q` and
/// `S (1 - q) r`; both leave `S (1 - r)(1 - q)`.
pub fn reference_cause_specific_incidence(
    b1: f64,
    intervals: usize,
    nodes: usize,
    competing_first: bool,
    transition: &dyn Fn(usize, f64) -> (f64, f64),
    hazard: &dyn Fn(usize, f64) -> f64,
    competing: &dyn Fn(usize, f64) -> f64,
) -> f64 {
    assert!(intervals >= 1);
    let rule = hermite_rule(nodes);
    let root_two = std::f64::consts::SQRT_2;
    // P_i(b): the primary incidence from interval i on, given B_i = b and event-free entry.
    #[allow(clippy::too_many_arguments)]
    fn p(
        i: usize,
        b: f64,
        n: usize,
        competing_first: bool,
        rule: &[(f64, f64)],
        root_two: f64,
        transition: &dyn Fn(usize, f64) -> (f64, f64),
        hazard: &dyn Fn(usize, f64) -> f64,
        competing: &dyn Fn(usize, f64) -> f64,
    ) -> f64 {
        let (q, r) = (hazard(i, b), competing(i, b));
        let now = if competing_first { (1.0 - r) * q } else { q };
        let stay = (1.0 - r) * (1.0 - q);
        if i == n {
            return now;
        }
        let (mean, sd) = transition(i + 1, b);
        let expectation: f64 = rule
            .iter()
            .map(|(x, weight)| {
                weight
                    * p(
                        i + 1,
                        mean + root_two * sd * x,
                        n,
                        competing_first,
                        rule,
                        root_two,
                        transition,
                        hazard,
                        competing,
                    )
            })
            .sum();
        now + stay * expectation
    }
    p(
        1,
        b1,
        intervals,
        competing_first,
        &rule,
        root_two,
        transition,
        hazard,
        competing,
    )
}

/// `E[f(X)]`, `X ~ N(mean, sd^2)`, for an `f` smooth between consecutive `breakpoints` (the
/// mediator values where a rule switches): each piece of `[mean - 10 sd, mean + 10 sd]` is
/// integrated against the normal density by composite Gauss-Legendre with `panels` panels, so a
/// discontinuity costs nothing, where a Gauss-Hermite rule would converge slowly across it.
pub fn piecewise_normal_expectation(
    mean: f64,
    sd: f64,
    breakpoints: &[f64],
    panels: usize,
    f: &dyn Fn(f64) -> f64,
) -> f64 {
    if sd <= 0.0 {
        return f(mean);
    }
    let (lo, hi) = (mean - 10.0 * sd, mean + 10.0 * sd);
    let mut cuts: Vec<f64> = breakpoints
        .iter()
        .copied()
        .filter(|c| *c > lo && *c < hi)
        .collect();
    cuts.sort_by(f64::total_cmp);
    let mut edges = vec![lo];
    edges.extend(cuts);
    edges.push(hi);
    let density = |x: f64| {
        let z = (x - mean) / sd;
        (-0.5 * z * z).exp() / (sd * (2.0 * std::f64::consts::PI).sqrt())
    };
    edges
        .windows(2)
        .map(|w| crate::derived_events::gauss_legendre(&|x| f(x) * density(x), w[0], w[1], panels))
        .sum()
}

/// The interventional survival under a dynamic exposure rule (issue #338): the exposure of
/// interval `i` is `rule(i, b_i)`, read on the interval's mediator after it is drawn, and the
/// next transition reads that exposure. `transition(i, b, e_prev)` and `hazard(i, b, e)` take the
/// exposure explicitly; `breakpoints` are the mediator values the rule switches at, so the nested
/// expectations are integrated piecewise (`piecewise_normal_expectation`, `panels` panels each).
pub fn reference_dynamic_rule_survival(
    b1: f64,
    intervals: usize,
    panels: usize,
    breakpoints: &[f64],
    rule: &dyn Fn(usize, f64) -> f64,
    transition: &dyn Fn(usize, f64, f64) -> (f64, f64),
    hazard: &dyn Fn(usize, f64, f64) -> f64,
) -> f64 {
    assert!(intervals >= 1);
    #[allow(clippy::too_many_arguments)]
    fn w(
        i: usize,
        b: f64,
        n: usize,
        panels: usize,
        breakpoints: &[f64],
        rule: &dyn Fn(usize, f64) -> f64,
        transition: &dyn Fn(usize, f64, f64) -> (f64, f64),
        hazard: &dyn Fn(usize, f64, f64) -> f64,
    ) -> f64 {
        let e = rule(i, b);
        let stay = 1.0 - hazard(i, b, e);
        if i == n {
            return stay;
        }
        let (mean, sd) = transition(i + 1, b, e);
        stay * piecewise_normal_expectation(mean, sd, breakpoints, panels, &|next| {
            w(
                i + 1,
                next,
                n,
                panels,
                breakpoints,
                rule,
                transition,
                hazard,
            )
        })
    }
    w(
        1,
        b1,
        intervals,
        panels,
        breakpoints,
        rule,
        transition,
        hazard,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn with_no_competing_hazard_the_incidence_is_one_minus_the_survival() {
        let t = |_: usize, b: f64| (b, 0.3);
        let h = |i: usize, b: f64| 0.1 * i as f64 + 0.05 * math::tanh(b);
        let s = reference_gformula_survival(1.0, 3, 12, &t, &h);
        let p = reference_cause_specific_incidence(1.0, 3, 12, true, &t, &h, &|_, _| 0.0);
        assert!((p - (1.0 - s)).abs() < 1e-13, "{p} vs {}", 1.0 - s);
    }

    #[test]
    fn a_competing_hazard_lowers_the_primary_incidence_and_the_order_matters() {
        let t = |_: usize, b: f64| (b, 0.3);
        let h = |_: usize, _: f64| 0.2;
        let r = |_: usize, _: f64| 0.3;
        let first = reference_cause_specific_incidence(1.0, 2, 8, true, &t, &h, &r);
        let second = reference_cause_specific_incidence(1.0, 2, 8, false, &t, &h, &r);
        // Constant hazards: competing first gives 0.7 * 0.2 (1 + 0.7 * 0.8); primary first 0.2 (1 + 0.56).
        assert!((first - 0.14 * 1.56).abs() < 1e-13, "{first}");
        assert!((second - 0.2 * 1.56).abs() < 1e-13, "{second}");
        assert!(first < 1.0 - 0.8 * 0.8);
    }

    #[test]
    fn a_rule_that_never_fires_is_the_constant_level() {
        let t = |_: usize, b: f64, e: f64| (0.5 * b + 0.1 * e, 0.3);
        let h = |i: usize, b: f64, e: f64| {
            1.0 / (1.0 + math::exp(-(-1.0 + 0.3 * e - 0.5 * b + 0.1 * i as f64)))
        };
        let constant =
            reference_gformula_survival(1.0, 3, 40, &|i, b| t(i, b, 2.0), &|i, b| h(i, b, 2.0));
        let dynamic = reference_dynamic_rule_survival(1.0, 3, 40, &[], &|_, _| 2.0, &t, &h);
        assert!((constant - dynamic).abs() < 1e-9, "{constant} vs {dynamic}");
        let firing = reference_dynamic_rule_survival(
            1.0,
            3,
            40,
            &[1.0],
            &|_, b| if b < 1.0 { 0.0 } else { 2.0 },
            &t,
            &h,
        );
        assert!(
            firing > constant,
            "holding exposure at zero lowers this hazard"
        );
    }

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
