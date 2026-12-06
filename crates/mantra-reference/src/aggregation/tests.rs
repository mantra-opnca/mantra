use super::*;
use crate::frem_geometry::jet_one_compartment_oral;
use std::f64::consts::PI;

fn close(actual: f64, expected: f64, tolerance: f64, what: &str) {
    assert!(
        (actual - expected).abs() <= tolerance * expected.abs().max(1.0),
        "{what}: {actual} against {expected}"
    );
}

fn number(v: f64) -> Jet2 {
    Jet2::constant(0, v)
}

/// `mean + lower u`.
fn located(mean: &[f64], lower: &[Vec<f64>], u: &[f64]) -> Vec<f64> {
    (0..mean.len())
        .map(|i| mean[i] + (0..=i).map(|j| lower[i][j] * u[j]).sum::<f64>())
        .collect()
}

const MEAN: [f64; 2] = [0.4, -0.3];

fn covariance() -> Vec<Vec<f64>> {
    vec![vec![0.5, 0.21], vec![0.21, 0.3]]
}

#[test]
fn the_tensor_rule_integrates_what_it_should() {
    let rule = tensor_rule(2, 5);
    assert_eq!(rule.len(), 25);
    close(rule.iter().map(|(_, w)| w).sum::<f64>(), 1.0, 1e-14, "mass");
    let fourth: f64 = rule.iter().map(|(u, w)| w * u[0].powi(4)).sum();
    close(fourth, 3.0, 1e-12, "fourth moment");
    let mixed: f64 = rule
        .iter()
        .map(|(u, w)| w * u[0] * u[0] * u[1] * u[1])
        .sum();
    close(mixed, 1.0, 1e-12, "mixed moment");
    assert_eq!(tensor_rule(0, 7), vec![(Vec::new(), 1.0)]);
}

#[test]
fn a_quadratic_is_integrated_exactly_and_second_order_taylor_is_exact_for_it() {
    let sigma = covariance();
    let lower = lower_factor(&sigma);
    let (a, c) = (1.5, [0.7, -1.1]);
    let q = vec![vec![0.8, 0.25], vec![0.25, -0.6]];
    let response = |x: &[f64]| {
        let mut value = a;
        for i in 0..2 {
            value += c[i] * x[i];
            for j in 0..2 {
                value += 0.5 * q[i][j] * x[i] * x[j];
            }
        }
        value
    };
    let individual = |u: &[f64]| IndividualMoments {
        mean: vec![number(response(&located(&MEAN, &lower, u)))],
        variance: vec![number(0.04)],
    };
    let exact = quadratic_mean(a, &c, &q, &MEAN, &sigma);
    let right = integrated_moments(0, 2, 3, Reduction::Right, &individual);
    close(right.mean[0].v, exact, 1e-13, "quadratic mean");

    // Var[q(x)] for normal x: c~' S c~ + tr((Q S)^2) / 2, c~ = c + Q mean.
    let shifted: Vec<f64> = (0..2)
        .map(|i| c[i] + (0..2).map(|j| q[i][j] * MEAN[j]).sum::<f64>())
        .collect();
    let mut variance = 0.04;
    let qs: Vec<Vec<f64>> = (0..2)
        .map(|i| {
            (0..2)
                .map(|j| (0..2).map(|k| q[i][k] * sigma[k][j]).sum())
                .collect()
        })
        .collect();
    for i in 0..2 {
        for j in 0..2 {
            variance += shifted[i] * sigma[i][j] * shifted[j] + 0.5 * qs[i][j] * qs[j][i];
        }
    }
    close(
        right.covariance[0][0].v,
        variance,
        1e-12,
        "quadratic variance",
    );

    // The same response as a jet in `u` at zero.
    let at_zero = {
        let u: Vec<Jet2> = (0..2).map(|i| Jet2::variable(2, i, 0.0)).collect();
        let x: Vec<Jet2> = (0..2)
            .map(|i| {
                let mut value = Jet2::constant(2, MEAN[i]);
                for j in 0..=i {
                    value = value.add(&u[j].scale(lower[i][j]));
                }
                value
            })
            .collect();
        let mut value = Jet2::constant(2, a);
        for i in 0..2 {
            value = value.add(&x[i].scale(c[i]));
            for j in 0..2 {
                value = value.add(&x[i].mul(&x[j]).scale(0.5 * q[i][j]));
            }
        }
        IndividualMoments {
            mean: vec![value],
            variance: vec![Jet2::constant(2, 0.04)],
        }
    };
    let (second, second_covariance) = taylor_moments(2, &at_zero);
    close(second[0], exact, 1e-13, "second-order Taylor mean");
    close(
        second_covariance[0][0],
        variance,
        1e-12,
        "second-order Taylor variance",
    );

    // First order and the plug-in miss tr(Q S) / 2, which is not small here.
    let (first, first_covariance) = taylor_moments(1, &at_zero);
    let missed = exact - response(&MEAN);
    assert!(missed.abs() > 0.05, "{missed}");
    close(first[0], response(&MEAN), 1e-13, "first-order Taylor mean");
    assert!(first_covariance[0][0] < variance - 0.01);
    let plug_in = integrated_moments(0, 2, 3, Reduction::PlugIn, &individual);
    close(plug_in.mean[0].v, response(&MEAN), 1e-13, "plug-in mean");
    close(plug_in.covariance[0][0].v, 0.04, 1e-13, "plug-in variance");
}

#[test]
fn the_exponential_of_an_affine_normal_matches_its_identity() {
    let sigma = covariance();
    let lower = lower_factor(&sigma);
    let (a, c) = (0.2, [0.9, -0.5]);
    let individual = |u: &[f64]| {
        let x = located(&MEAN, &lower, u);
        IndividualMoments {
            mean: vec![number(math::exp(a + c[0] * x[0] + c[1] * x[1]))],
            variance: vec![number(0.0)],
        }
    };
    let exact = exponential_affine_normal_mean(a, &c, &MEAN, &sigma);
    let right = integrated_moments(0, 2, 30, Reduction::Right, &individual);
    close(right.mean[0].v, exact, 1e-12, "exponential-normal mean");
    // The variance of a log-normal: mean^2 (exp(c' S c) - 1).
    let spread: f64 = (0..2)
        .map(|i| (0..2).map(|j| c[i] * sigma[i][j] * c[j]).sum::<f64>())
        .sum();
    close(
        right.covariance[0][0].v,
        exact * exact * math::exp_m1(spread),
        1e-10,
        "exponential-normal variance",
    );
    // The answer does not depend on which square root of the covariance carries `u`: a rotated
    // factor gives the same integral.
    let (cos, sin) = (0.6, 0.8);
    let rotated = |u: &[f64]| individual(&[cos * u[0] - sin * u[1], sin * u[0] + cos * u[1]]);
    let other = integrated_moments(0, 2, 30, Reduction::Right, &rotated);
    close(other.mean[0].v, exact, 1e-12, "rotated factor");
}

#[test]
fn log_normal_variability_and_a_log_normal_residual_are_on_the_reported_scale() {
    let (theta, omega, sigma) = (3.0, 0.4, 0.25);
    let individual = |u: &[f64]| {
        let median = number(theta * math::exp(omega * u[0]));
        let (mean, variance) = log_normal_reported_moments(&median, &number(sigma));
        IndividualMoments {
            mean: vec![mean],
            variance: vec![variance],
        }
    };
    let right = integrated_moments(0, 1, 40, Reduction::Right, &individual);
    let total = omega * omega + sigma * sigma;
    close(
        right.mean[0].v,
        theta * math::exp(0.5 * total),
        1e-12,
        "mean of the observation",
    );
    close(
        right.covariance[0][0].v,
        theta * theta * math::exp(total) * math::exp_m1(total),
        1e-10,
        "variance of the observation",
    );
    // The structural prediction is the median, not the mean: taking it for the mean is low by
    // exp(sigma^2 / 2).
    let median_only = |u: &[f64]| IndividualMoments {
        mean: vec![number(theta * math::exp(omega * u[0]))],
        variance: vec![number(0.0)],
    };
    let low = integrated_moments(0, 1, 40, Reduction::Right, &median_only);
    close(
        right.mean[0].v / low.mean[0].v,
        math::exp(0.5 * sigma * sigma),
        1e-12,
        "median for mean",
    );
}

#[test]
fn two_laws_with_equal_means_and_variances_have_different_expectations() {
    let at = |x: f64| IndividualMoments {
        mean: vec![number(math::exp(x))],
        variance: vec![number(0.0)],
    };
    let normal = integrated_moments(0, 1, 40, Reduction::Right, &|u: &[f64]| at(u[0]));
    let point = |x: f64| integrated_moments(0, 0, 1, Reduction::Right, &|_: &[f64]| at(x));
    let two_point = mixture_moments(&[(0.5, point(-1.0)), (0.5, point(1.0))]);
    close(normal.mean[0].v, math::exp(0.5), 1e-12, "normal law");
    close(two_point.mean[0].v, math::cosh(1.0), 1e-14, "two-point law");
    assert!(normal.mean[0].v - two_point.mean[0].v > 0.1);
    // Both laws have mean zero and variance one, so every method that reads only those two
    // moments gives one answer for both: second-order Taylor says 1.5 for either.
    let u = Jet2::variable(1, 0, 0.0);
    let (taylor, _) = taylor_moments(
        2,
        &IndividualMoments {
            mean: vec![u.exp()],
            variance: vec![Jet2::constant(1, 0.0)],
        },
    );
    close(taylor[0], 1.5, 1e-14, "second-order Taylor");
    // The mixture's variance is the spread of its components' means.
    close(
        two_point.covariance[0][0].v,
        0.5 * (math::exp(2.0) + math::exp(-2.0)) - math::cosh(1.0).powi(2),
        1e-13,
        "two-point variance",
    );
}

#[test]
fn a_law_with_no_spread_is_the_plug_in() {
    let individual = |scale: f64| {
        move |u: &[f64]| IndividualMoments {
            mean: vec![number(
                math::exp(0.3 + scale * u[0]) / (1.0 + scale * u[1]).abs(),
            )],
            variance: vec![number(0.1 + scale * u[0] * u[0])],
        }
    };
    let plug_in = integrated_moments(0, 2, 9, Reduction::PlugIn, &individual(0.3));
    let degenerate = integrated_moments(0, 2, 9, Reduction::Right, &individual(0.0));
    close(degenerate.mean[0].v, plug_in.mean[0].v, 1e-14, "mean");
    close(
        degenerate.covariance[0][0].v,
        plug_in.covariance[0][0].v,
        1e-14,
        "variance",
    );
    let spread = integrated_moments(0, 2, 9, Reduction::Right, &individual(0.3));
    assert!((spread.mean[0].v - plug_in.mean[0].v).abs() > 0.01);
}

#[test]
fn the_variance_from_a_shared_effect_does_not_vanish_with_n() {
    let (theta, tau, s2) = (2.0, 0.5, 1.7);
    let linear = |b: &[f64]| (theta + tau * b[0], s2);
    for n in [10.0, 1e3, 1e7] {
        let (mean, variance) = marginal_mean_and_variance(1, 12, n, false, &linear);
        close(mean, theta, 1e-13, "mean");
        close(variance, s2 / n + tau * tau, 1e-12, "variance");
        let (_, wrong) = marginal_mean_and_variance(1, 12, n, true, &linear);
        close(wrong, (s2 + tau * tau) / n, 1e-12, "shared effect over n");
    }
    let (_, floor) = marginal_mean_and_variance(1, 12, 1e12, false, &linear);
    close(floor, tau * tau, 1e-9, "floor");
    // A nonlinear arm mean keeps a floor too, the variance of exp(tau b).
    let curved = |b: &[f64]| (math::exp(tau * b[0]), s2);
    let (_, floor) = marginal_mean_and_variance(1, 40, 1e12, false, &curved);
    close(
        floor,
        math::exp(tau * tau) * math::exp_m1(tau * tau),
        1e-9,
        "curved floor",
    );
}

/// `ln N(y; mean, covariance)` in two dimensions, written out.
fn bivariate_log_density(y: [f64; 2], mean: [f64; 2], covariance: [[f64; 2]; 2]) -> f64 {
    let det = covariance[0][0] * covariance[1][1] - covariance[0][1] * covariance[1][0];
    let d = [y[0] - mean[0], y[1] - mean[1]];
    let quadratic = (covariance[1][1] * d[0] * d[0] - 2.0 * covariance[0][1] * d[0] * d[1]
        + covariance[0][0] * d[1] * d[1])
        / det;
    -math::ln(2.0 * PI) - 0.5 * math::ln(det) - 0.5 * quadratic
}

fn arm(ybar: f64, n: f64, mean: f64, variance: f64) -> Jet2 {
    arm_log_density(
        &[ybar],
        n,
        &IntegratedMoments {
            mean: vec![number(mean)],
            covariance: vec![vec![number(variance)]],
        },
    )
}

#[test]
fn a_shared_effect_is_integrated_outside_the_product_of_what_shares_it() {
    // Two arms of one study: Ybar_a | b ~ N(theta_a + tau b, s2 / n_a).
    let (theta, tau, s2) = ([1.0, 1.6], 0.7, 2.5);
    let (n, ybar) = ([40.0, 25.0], [1.9, 2.2]);
    let both = |b: &[f64]| {
        arm(ybar[0], n[0], theta[0] + tau * b[0], s2).add(&arm(
            ybar[1],
            n[1],
            theta[1] + tau * b[0],
            s2,
        ))
    };
    let joint = log_integral_over_shared(1, 721, &both);
    let exact = bivariate_log_density(
        ybar,
        theta,
        [
            [s2 / n[0] + tau * tau, tau * tau],
            [tau * tau, s2 / n[1] + tau * tau],
        ],
    );
    close(joint.v, exact, 1e-10, "study likelihood");
    // A Gauss-Hermite rule centred on the prior is the plausible shortcut, and with sixty nodes
    // it is wrong here in the fourth digit: the arms make the integrand much narrower than the
    // prior of the effect they share.
    let prior_centred: Vec<(f64, Jet2)> = tensor_rule(1, 60)
        .into_iter()
        .map(|(b, weight)| (weight, both(&b)))
        .collect();
    let shortcut = log_weighted_sum(&prior_centred).v;
    assert!(
        (shortcut - exact).abs() > 1e-5,
        "{shortcut} against {exact}"
    );
    // Integrating each arm on its own loses the covariance between them.
    let apart: f64 = (0..2)
        .map(|a| {
            log_integral_over_shared(1, 721, &|b: &[f64]| {
                arm(ybar[a], n[a], theta[a] + tau * b[0], s2)
            })
            .v
        })
        .sum();
    assert!((apart - exact).abs() > 0.1, "{apart} against {exact}");

    // Study over arm: an arm effect inside each arm's own integral, the study effect outside
    // both. The arms' means are then N(theta, diag(s2/n + ta^2) + ts^2 11').
    let (ts, ta) = (0.6, 0.35);
    let nested = log_integral_over_shared(1, 721, &|b: &[f64]| {
        let study = b[0];
        (0..2)
            .map(|a| {
                log_integral_over_shared(1, 721, &|own: &[f64]| {
                    arm(ybar[a], n[a], theta[a] + ts * study + ta * own[0], s2)
                })
            })
            .reduce(|left, right| left.add(&right))
            .unwrap()
    });
    let exact = bivariate_log_density(
        ybar,
        theta,
        [
            [s2 / n[0] + ta * ta + ts * ts, ts * ts],
            [ts * ts, s2 / n[1] + ta * ta + ts * ts],
        ],
    );
    close(nested.v, exact, 1e-10, "study over arm");
}

#[test]
fn repeated_summaries_of_one_cohort_share_its_individuals() {
    // m_t = (theta + omega u) t, v = sigma^2: Cov[Y_t, Y_s] = t s omega^2 + [t = s] sigma^2.
    let (theta, omega, sigma2) = (1.2, 0.5, 0.3);
    let times = [1.0, 2.0, 4.0];
    let individual = |u: &[f64]| IndividualMoments {
        mean: times
            .iter()
            .map(|t| number((theta + omega * u[0]) * t))
            .collect(),
        variance: vec![number(sigma2); 3],
    };
    let right = integrated_moments(0, 1, 5, Reduction::Right, &individual);
    for t in 0..3 {
        close(right.mean[t].v, theta * times[t], 1e-13, "mean");
        for s in 0..3 {
            let expected = times[t] * times[s] * omega * omega + if t == s { sigma2 } else { 0.0 };
            close(right.covariance[t][s].v, expected, 1e-12, "covariance");
        }
    }
    let independent = integrated_moments(0, 1, 5, Reduction::IndependentRecords, &individual);
    let without = integrated_moments(
        0,
        1,
        5,
        Reduction::WithoutBetweenIndividualVariance,
        &individual,
    );
    for t in 0..3 {
        close(
            independent.covariance[t][t].v,
            right.covariance[t][t].v,
            1e-13,
            "independent records keep the diagonal",
        );
        close(without.covariance[t][t].v, sigma2, 1e-13, "residual alone");
        for s in 0..3 {
            if t != s {
                assert_eq!(independent.covariance[t][s].v, 0.0);
                assert_eq!(without.covariance[t][s].v, 0.0);
            }
        }
    }
    // Means that all sit above their expectations are what a shared individual effect produces:
    // the right law finds them far likelier than the two that forget it.
    let ybar = [1.5, 3.0, 6.0];
    let n = 20.0;
    let value = |moments: &IntegratedMoments| arm_log_density(&ybar, n, moments).v;
    assert!(value(&right) > value(&independent) + 1.0);
    assert!(value(&right) > value(&without) + 1.0);
}

/// The arm objective of the gradient test, in the coordinates `x = (e0, emax, mean of ln EC50's
/// covariate, ln sd of that covariate, omega, sigma)`: the covariate law's own parameters are
/// coordinates, and `u` is fixed.
fn emax_arm(x: &[Jet2], order: usize) -> Jet2 {
    let m = x[0].m;
    let doses = [5.0, 20.0, 80.0];
    let individual = |u: &[f64]| {
        let covariate = x[2].add(&x[3].exp().scale(u[0]));
        let ec50 = covariate
            .scale(0.8)
            .add(&x[4].scale(u[1]))
            .exp()
            .scale(15.0);
        let hill = Jet2::constant(m, 1.3);
        IndividualMoments {
            mean: doses
                .iter()
                .map(|dose| jet_emax(&x[0], &x[1], &ec50, &hill, *dose))
                .collect(),
            variance: vec![x[5].mul(&x[5]); doses.len()],
        }
    };
    let moments = integrated_moments(m, 2, order, Reduction::Right, &individual);
    arm_log_density(&[2.4, 5.1, 8.3], 30.0, &moments).neg()
}

const EMAX_POINT: [f64; 6] = [1.0, 9.0, 0.2, -0.7, 0.4, 1.5];

fn emax_value(point: &[f64]) -> f64 {
    let x: Vec<Jet2> = point.iter().map(|v| number(*v)).collect();
    emax_arm(&x, 12).v
}

#[test]
fn the_gradient_through_the_rule_is_the_gradient_of_the_same_sum() {
    let x: Vec<Jet2> = EMAX_POINT
        .iter()
        .enumerate()
        .map(|(i, v)| Jet2::variable(6, i, *v))
        .collect();
    let jet = emax_arm(&x, 12);
    close(jet.v, emax_value(&EMAX_POINT), 1e-13, "value");
    let gradient_at = |point: &[f64]| -> Vec<f64> {
        let x: Vec<Jet2> = point
            .iter()
            .enumerate()
            .map(|(i, v)| Jet2::variable(6, i, *v))
            .collect();
        emax_arm(&x, 12).g
    };
    for i in 0..6 {
        let h = 1e-5;
        let (mut up, mut down) = (EMAX_POINT, EMAX_POINT);
        up[i] += h;
        down[i] -= h;
        let difference = (emax_value(&up) - emax_value(&down)) / (2.0 * h);
        assert!(difference.abs() > 1e-3, "coordinate {i} is not exercised");
        close(jet.g[i], difference, 1e-7, "gradient");
        let (g_up, g_down) = (gradient_at(&up), gradient_at(&down));
        for j in 0..6 {
            let second = (g_up[j] - g_down[j]) / (2.0 * h);
            assert!(
                (jet.h_at(i, j) - second).abs() <= 1e-6 * second.abs().max(1.0),
                "hessian {i} {j}: {} against {second}",
                jet.h_at(i, j)
            );
        }
    }
    // The rule has converged where it is read: doubling it moves the objective by rounding.
    let doubled = emax_arm(&x, 24);
    close(jet.v, doubled.v, 1e-9, "node doubling");
}

#[test]
fn a_pharmacokinetic_mean_over_correlated_covariates_converges_and_is_not_the_plug_in() {
    // CL = 4 (WT/70)^0.75 (CRCL/100)^0.5 exp(eta), V = 30 (WT/70), ln WT and ln CRCL correlated.
    let lower = lower_factor(&[vec![0.04, 0.018], vec![0.018, 0.09]]);
    let times = [1.0, 4.0, 12.0];
    let individual = |u: &[f64]| {
        let x = located(&[math::ln(78.0), math::ln(85.0)], &lower, u);
        let weight = math::exp(x[0]) / 70.0;
        let renal = math::exp(x[1]) / 100.0;
        let cl =
            number(4.0 * math::powf(weight, 0.75) * math::powf(renal, 0.5) * math::exp(0.3 * u[2]));
        let v = number(30.0 * weight);
        let ka = number(1.2);
        let mean: Vec<Jet2> = times
            .iter()
            .map(|t| jet_one_compartment_oral(100.0, &cl, &v, &ka, *t))
            .collect();
        let variance = mean.iter().map(|c| c.mul(c).scale(0.01)).collect();
        IndividualMoments { mean, variance }
    };
    let coarse = integrated_moments(0, 3, 10, Reduction::Right, &individual);
    let fine = integrated_moments(0, 3, 20, Reduction::Right, &individual);
    let plug_in = integrated_moments(0, 3, 1, Reduction::PlugIn, &individual);
    for t in 0..3 {
        close(
            coarse.mean[t].v,
            fine.mean[t].v,
            1e-9,
            "mean by node doubling",
        );
        for s in 0..3 {
            close(
                coarse.covariance[t][s].v,
                fine.covariance[t][s].v,
                1e-7,
                "covariance by node doubling",
            );
        }
    }
    // At the last time the concentration is convex in clearance: the population mean is above
    // the typical individual's, by more than the rule's error.
    let relative = fine.mean[2].v / plug_in.mean[2].v - 1.0;
    assert!(relative > 0.02, "{relative}");
    // And the spread of individual means is most of the variance there.
    assert!(fine.covariance[2][2].v > 5.0 * plug_in.covariance[2][2].v);
}

#[test]
fn the_weighted_log_sum_and_the_factor_are_what_they_say() {
    let terms = [(0.25, number(-700.0)), (0.75, number(-701.0))];
    close(
        log_weighted_sum(&terms).v,
        -700.0 + math::ln(0.25 + 0.75 * math::exp(-1.0)),
        1e-14,
        "log weighted sum",
    );
    let lower = lower_factor(&covariance());
    let sigma = covariance();
    for i in 0..2 {
        for j in 0..2 {
            let product: f64 = (0..2).map(|k| lower[i][k] * lower[j][k]).sum();
            close(product, sigma[i][j], 1e-14, "factor");
        }
    }
    assert_eq!(lower[0][1], 0.0);
}
