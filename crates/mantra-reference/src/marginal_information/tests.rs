use super::*;
use crate::finite_difference_gradient_hessian;
use crate::frem_geometry::{
    jet_cholesky, jet_gaussian_loglik, jet_normal_loglik, jet_normal_loglik_sd,
};
use crate::marginal_likelihood::reference_marginal_loglik_1d;

fn largest(matrix: &Matrix) -> f64 {
    matrix.iter().flatten().fold(0.0, |m, v| m.max(v.abs()))
}

/// The left tail from its asymptotic series, the centre from the distribution function, and the
/// derivatives from differences of the value, on both sides of the change of formula.
#[test]
fn the_log_normal_cdf_holds_its_value_and_derivatives_into_the_tail() {
    let at = |z: f64| jet_log_normal_cdf(&Jet2::variable(1, 0, z));
    for z in [-60.0_f64, -40.0, -25.0] {
        let x = z * z;
        let series = 1.0 - 1.0 / x + 3.0 / x.powi(2) - 15.0 / x.powi(3) + 105.0 / x.powi(4);
        let expected = -0.5 * x - 0.5 * math::ln(2.0 * PI) - math::ln(-z) + math::ln(series);
        assert!((at(z).v / expected - 1.0).abs() < 1e-13, "{z}");
    }
    assert!((at(0.0).v - math::ln(0.5)).abs() < 1e-15);
    for z in [-30.0, -5.0, -2.500_000_1, -2.499_999_9, -1.0, 0.4, 3.0] {
        let jet = at(z);
        let step = 1e-4;
        let first = (at(z + step).v - at(z - step).v) / (2.0 * step);
        let second = (at(z + step).g[0] - at(z - step).g[0]) / (2.0 * step);
        assert!((jet.g[0] - first).abs() < 1e-6 * first.abs(), "{z}");
        assert!((jet.h_at(0, 0) - second).abs() < 1e-6 * second.abs(), "{z}");
    }
    // Both formulas at the point where they meet.
    let (left, right) = (at(-2.5 - 1e-12), at(-2.5));
    assert!((left.v - right.v).abs() < 1e-10 && (left.h[0] - right.h[0]).abs() < 1e-9);
}

/// `y_kj = a + eta + kappa_k + eps_kj` over `occasions` occasions, coordinates `[a, ln sigma2, ln
/// omega2, ln pi2]`.
struct Occasions {
    y: Vec<Vec<f64>>,
}

const OCCASION_POINT: [f64; 4] = [1.1, -2.3, -1.2, -1.9];

impl Occasions {
    fn new(occasions: usize) -> Self {
        let y = (0..occasions)
            .map(|k| {
                (0..3)
                    .map(|j| 1.3 + 0.4 * (k as f64 - 0.7) + 0.2 * (j as f64 - 1.2))
                    .collect()
            })
            .collect();
        Self { y }
    }
    fn coordinates(at: &[f64]) -> Vec<Jet2> {
        let jet = |i: usize| Jet2::variable(4, i, at[i]);
        vec![jet(0), jet(1).exp(), jet(2).exp(), jet(3).exp()]
    }
    /// `ln p(y | x) + ln p(x)`, `x = [eta; kappa_1; ...]`.
    fn complete(&self, x: &[f64]) -> Jet2 {
        let c = Self::coordinates(&OCCASION_POINT);
        let zero = Jet2::constant(4, 0.0);
        let mut total = jet_normal_loglik(x[0], &zero, &c[2]);
        for (k, records) in self.y.iter().enumerate() {
            total = total.add(&jet_normal_loglik(x[k + 1], &zero, &c[3]));
            let mean = c[0].add_constant(x[0] + x[k + 1]);
            for &y in records {
                total = total.add(&jet_normal_loglik(y, &mean, &c[1]));
            }
        }
        total
    }
    /// The same integrand over the individual values `[a + eta; a + eta + kappa_1; ...]`: the
    /// coordinates enter each record's density through `sigma2` alone.
    fn centred(&self, x: &[f64]) -> Jet2 {
        let c = Self::coordinates(&OCCASION_POINT);
        let held = |v: f64| Jet2::constant(4, v);
        let mut total = jet_normal_loglik(x[0], &c[0], &c[2]);
        for (k, records) in self.y.iter().enumerate() {
            total = total.add(&jet_normal_loglik(x[k + 1], &held(x[0]), &c[3]));
            for &y in records {
                total = total.add(&jet_normal_loglik(y, &held(x[k + 1]), &c[1]));
            }
        }
        total
    }
    /// The marginal in closed form: one Gaussian law of all the records.
    fn exact(&self) -> Jet2 {
        let c = Self::coordinates(&OCCASION_POINT);
        let records: Vec<(usize, f64)> = self
            .y
            .iter()
            .enumerate()
            .flat_map(|(k, records)| records.iter().map(move |&y| (k, y)))
            .collect();
        let covariance: Vec<Vec<Jet2>> = records
            .iter()
            .enumerate()
            .map(|(i, (k, _))| {
                records
                    .iter()
                    .enumerate()
                    .map(|(j, (l, _))| {
                        let mut cell = c[2].clone();
                        if k == l {
                            cell = cell.add(&c[3]);
                        }
                        if i == j {
                            cell = cell.add(&c[1]);
                        }
                        cell
                    })
                    .collect()
            })
            .collect();
        let deviation: Vec<Jet2> = records
            .iter()
            .map(|(_, y)| c[0].neg().add_constant(*y))
            .collect();
        jet_gaussian_loglik(4, &deviation, &jet_cholesky(&covariance))
    }
}

/// With a Gaussian conditional density the integrand's derivatives are polynomials of degree four
/// in the latent vector, which five nodes integrate exactly: the stacked `[eta; kappa_1; ...]`
/// integral is the closed form, at two occasions and at three.
#[test]
fn a_linear_gaussian_unit_with_occasions_has_its_closed_form() {
    for occasions in [2, 3] {
        let unit = Occasions::new(occasions);
        let exact = unit.exact();
        let marginal =
            reference_quadrature_marginal(&|x: &[f64]| unit.complete(x), occasions + 1, 5).unwrap();
        assert!((marginal.loglik - exact.v).abs() < 1e-9 * exact.v.abs());
        let scale = largest(&exact.hessian());
        for a in 0..4 {
            assert!((marginal.score[a] - exact.g[a]).abs() < 1e-7 * scale);
            for b in 0..4 {
                let (found, wanted) = (marginal.observed_information[a][b], -exact.h_at(a, b));
                assert!(
                    (found - wanted).abs() < 1e-7 * scale,
                    "{occasions} occasions [{a}][{b}]: {found} against {wanted}"
                );
                let louis = marginal.expected_complete[a][b] - marginal.missing[a][b];
                assert!((louis - found).abs() < 1e-8 * scale);
            }
        }
        // Over the individual values the search starts far from the mode and the split between
        // Louis' terms is another one; the marginal is the same.
        let centred =
            reference_quadrature_marginal(&|x: &[f64]| unit.centred(x), occasions + 1, 5).unwrap();
        assert!((centred.loglik - exact.v).abs() < 1e-9 * exact.v.abs());
        assert!(centred.missing[0][0] < 0.5 * marginal.missing[0][0]);
        for a in 0..4 {
            for b in 0..4 {
                let gap = centred.observed_information[a][b] + exact.h_at(a, b);
                assert!(gap.abs() < 1e-7 * scale, "centred [{a}][{b}]: {gap}");
            }
        }
    }
}

/// Every entry of the importance-sampling estimate is within five of its own standard errors of
/// the closed form, and the errors are small against what they qualify: a wrong proposal density
/// or a wrong influence fails one or the other.
#[test]
fn importance_sampling_agrees_with_the_closed_form_within_its_errors() {
    let unit = Occasions::new(3);
    let exact = unit.exact();
    let complete = |x: &[f64]| unit.centred(x);
    let sampled = reference_importance_marginal(&complete, 4, 40_000, 53).unwrap();
    assert_eq!((sampled.draws, sampled.draws_without_density), (40_000, 0));
    assert!(sampled.effective_draws > 10_000.0);
    let within = |found: f64, error: f64, wanted: f64| {
        assert!(error > 0.0, "an error of zero for {found}");
        assert!(
            (found - wanted).abs() < 5.0 * error,
            "{found} +- {error} against {wanted}"
        );
    };
    within(sampled.loglik, sampled.loglik_error, exact.v);
    assert!(sampled.loglik_error < 0.02);
    let scale = largest(&exact.hessian());
    for a in 0..4 {
        within(sampled.score[a], sampled.score_error[a], exact.g[a]);
        for b in 0..4 {
            let error = sampled.observed_information_error[a][b];
            within(sampled.observed_information[a][b], error, -exact.h_at(a, b));
            assert!(error < 0.05 * scale, "[{a}][{b}]: {error} of {scale}");
        }
    }
    // With the effects held the same draws leave a many times larger error on `a`'s entry.
    let held = reference_importance_marginal(&|x: &[f64]| unit.complete(x), 4, 40_000, 53).unwrap();
    let errors = |r: &ReferenceImportanceMarginal| r.observed_information_error[0][0];
    within(
        held.observed_information[0][0],
        errors(&held),
        -exact.h_at(0, 0),
    );
    assert!(errors(&held) > 5.0 * errors(&sampled));
    // A draw is a function of its key and index alone.
    assert_eq!(
        sampled,
        reference_importance_marginal(&complete, 4, 40_000, 53).unwrap()
    );
    let other = reference_importance_marginal(&complete, 4, 40_000, 54).unwrap();
    assert_ne!(sampled.loglik, other.loglik);
}

/// The estimated errors are the spread of the estimates: over 60 keys the standard deviation of
/// each entry is within half of its mean estimated error.
#[test]
fn importance_sampling_errors_are_the_spread_over_keys() {
    let unit = Occasions::new(2);
    let complete = |x: &[f64]| unit.complete(x);
    let runs: Vec<_> = (0..60)
        .map(|key| reference_importance_marginal(&complete, 3, 2_000, 900 + key).unwrap())
        .collect();
    let check = |what: &str, value: &dyn Fn(&ReferenceImportanceMarginal) -> (f64, f64)| {
        let n = runs.len() as f64;
        let mean = runs.iter().map(|r| value(r).0).sum::<f64>() / n;
        let spread = (runs
            .iter()
            .map(|r| (value(r).0 - mean).powi(2))
            .sum::<f64>()
            / (n - 1.0))
            .sqrt();
        let error = runs.iter().map(|r| value(r).1).sum::<f64>() / n;
        assert!(
            (spread / error - 1.0).abs() < 0.5,
            "{what}: spread {spread}, estimated {error}"
        );
    };
    check("loglik", &|r| (r.loglik, r.loglik_error));
    for a in 0..4 {
        check("score", &|r| (r.score[a], r.score_error[a]));
        for b in 0..=a {
            check("information", &|r| {
                (
                    r.observed_information[a][b],
                    r.observed_information_error[a][b],
                )
            });
        }
    }
}

const TIMES: [f64; 5] = [0.5, 2.0, 5.0, 9.0, 14.0];
const LIMIT: f64 = 1.5;

/// A bolus with `ln CL ~ N(theta_0, exp(theta_3))`, `V = exp(theta_1)`, additive error of variance
/// `exp(theta_2)`, its last two records below the limit.
fn censored_unit(theta: &[f64], eta: f64) -> Jet2 {
    let m = theta.len();
    let jet = |i: usize| Jet2::variable(m, i, theta[i]);
    let clearance = jet(0).add_constant(eta).exp();
    let volume = jet(1).exp();
    let sd = jet(2).scale(0.5).exp();
    let observed = [Some(6.1), Some(4.4), Some(2.2), None, None];
    let mut total = jet_normal_loglik(eta, &Jet2::constant(m, 0.0), &jet(3).exp());
    for (time, y) in TIMES.iter().zip(observed) {
        let rate = clearance.div(&volume);
        let mean = rate.scale(-time).exp().div(&volume).scale(100.0);
        total = total.add(&match y {
            Some(y) => jet_normal_loglik(y, &mean, &sd.mul(&sd)),
            None => jet_left_censored_normal_loglik(LIMIT, &mean, &sd),
        });
    }
    total
}

/// A nonlinear unit with censored records: its value is the crate's Simpson marginal's, its
/// derivatives are differences of that value, and doubling the nodes moves nothing.
#[test]
fn a_censored_unit_agrees_with_the_simpson_marginal_and_its_differences() {
    let theta = [1.2, 2.7, -1.4, -1.6];
    let simpson = |theta: &[f64]| {
        let omega = math::exp(0.5 * theta[3]);
        let prior =
            |eta: f64| -0.5 * math::ln(2.0 * PI) - 0.5 * theta[3] - 0.5 * (eta / omega).powi(2);
        let nll = |eta: f64| -(censored_unit(theta, eta).v - prior(eta));
        reference_marginal_loglik_1d(nll, omega, 9.0, 4096)
    };
    let unit = |x: &[f64]| censored_unit(&theta, x[0]);
    let marginal = reference_quadrature_marginal(&unit, 1, 20).unwrap();
    let doubled = reference_quadrature_marginal(&unit, 1, 40).unwrap();
    assert!((marginal.loglik - simpson(&theta)).abs() < 1e-8);
    let value = |x: &[f64]| Ok(simpson(x));
    let (gradient, hessian) = finite_difference_gradient_hessian(&theta, 1e-3, &value).unwrap();
    let scale = largest(&hessian);
    for a in 0..4 {
        assert!((marginal.score[a] - gradient[a]).abs() < 1e-4 * scale);
        for b in 0..4 {
            let found = marginal.observed_information[a][b];
            assert!(
                (found + hessian[a][b]).abs() < 1e-3 * scale,
                "[{a}][{b}]: {found} against {}",
                -hessian[a][b]
            );
            assert!((found - doubled.observed_information[a][b]).abs() < 1e-7 * scale);
        }
    }
    let sampled = reference_importance_marginal(&unit, 1, 20_000, 7).unwrap();
    for a in 0..4 {
        for b in 0..4 {
            let gap = sampled.observed_information[a][b] - marginal.observed_information[a][b];
            assert!(gap.abs() < 5.0 * sampled.observed_information_error[a][b]);
        }
    }
}

#[test]
fn a_unit_with_no_density_has_no_marginal() {
    let nowhere = |_: &[f64]| Jet2::constant(2, f64::NAN);
    assert!(reference_quadrature_marginal(&nowhere, 1, 5).is_none());
    assert!(reference_importance_marginal(&nowhere, 1, 100, 1).is_none());
    // A density with a wall keeps its draws beyond it in the count, with no weight.
    let walled = |x: &[f64]| {
        Jet2::constant(
            1,
            if x[0].abs() < 1.5 {
                -0.5 * x[0] * x[0]
            } else {
                f64::NAN
            },
        )
    };
    let sampled = reference_importance_marginal(&walled, 1, 4_000, 1).unwrap();
    assert!(sampled.draws_without_density > 0);
    // `ln int_{-1.5}^{1.5} exp(-x^2 / 2) dx`.
    let exact = math::ln(0.866_385_597_462_283_9 * (2.0 * PI).sqrt());
    assert!((sampled.loglik - exact).abs() < 5.0 * sampled.loglik_error);
}

/// Two records of `exp(-k t)` under a proportional error, the second below its limit, with an
/// effect wide enough that the rule's outer nodes and the proposal's tail underflow the mean:
/// the first record's derivatives overflow there while its density is still a number, and the
/// second's standardized limit is not one. Neither carries any mass.
#[test]
fn a_prediction_that_underflows_in_a_tail_leaves_the_marginal_a_number() {
    let complete = |x: &[f64]| {
        let (mu, sd) = (Jet2::variable(2, 0, -0.5), Jet2::variable(2, 1, 0.2).exp());
        let prior = jet_normal_loglik_sd(-0.5 + x[0], &mu, &sd);
        let rate = math::exp(-0.5 + x[0]);
        let mean = |time: f64| Jet2::constant(2, math::exp(-rate * time));
        let scale = |time: f64| mean(time).mul(&Jet2::variable(2, 1, 0.2).scale(0.5).exp());
        prior
            .add(&jet_normal_loglik_sd(0.5, &mean(1.0), &scale(1.0)))
            .add(&jet_left_censored_normal_loglik(
                0.2,
                &mean(6.0),
                &scale(6.0),
            ))
    };
    let coarse = reference_quadrature_marginal(&complete, 1, 60).expect("a marginal");
    let fine = reference_quadrature_marginal(&complete, 1, 120).expect("a marginal");
    let sampled = reference_importance_marginal(&complete, 1, 60_000, 7).expect("a marginal");
    for a in 0..2 {
        for b in 0..2 {
            let exact = fine.observed_information[a][b];
            assert!(exact.is_finite());
            assert!((coarse.observed_information[a][b] - exact).abs() < 5e-3);
            let error = sampled.observed_information_error[a][b];
            assert!(
                (sampled.observed_information[a][b] - exact).abs() < 5.0 * error,
                "{a} {b}"
            );
        }
    }
}

/// Each way the placement can fail is a refusal, never a marginal from a point that is no mode:
/// a density with a value at the origin alone has no gradient there; one that grows without end
/// has no curvature to scale a rule by; and one whose only mass is narrower than every node and
/// every draw leaves nothing to sum.
#[test]
fn a_unit_with_no_mode_or_no_mass_at_its_nodes_has_no_marginal() {
    let a_point = |x: &[f64]| Jet2::constant(1, if x[0] == 0.0 { 0.0 } else { f64::NAN });
    assert!(reference_quadrature_marginal(&a_point, 1, 5).is_none());
    assert!(reference_importance_marginal(&a_point, 1, 100, 1).is_none());

    let growing = |x: &[f64]| Jet2::constant(1, 0.5 * x[0] * x[0]);
    assert!(reference_quadrature_marginal(&growing, 1, 5).is_none());
    assert!(reference_importance_marginal(&growing, 1, 100, 1).is_none());

    let a_needle = |x: &[f64]| {
        Jet2::constant(
            1,
            if x[0].abs() < 1e-4 {
                -0.5 * x[0] * x[0]
            } else {
                f64::NAN
            },
        )
    };
    assert!(reference_quadrature_marginal(&a_needle, 1, 4).is_none());
    assert!(reference_importance_marginal(&a_needle, 1, 10, 1).is_none());
}
