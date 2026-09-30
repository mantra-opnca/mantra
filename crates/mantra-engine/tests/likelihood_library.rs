//! Issue #82, stage 3: the built-in distribution library.
//!
//! Every family's production expression (`mantra_model::distributions::build`) is checked against
//! three independent references: scipy.stats (a committed third-party grid), the natural-scale
//! oracle in `mantra-reference`, and — for the derivative and Fisher-information claims — finite
//! differences and quadrature of that oracle. The checks live in `support/library_grid.rs`, shared
//! with the evidence example that renders the validation README tables; each test here names the
//! wrong implementation it fails under.

use mantra_model::distributions::build;
use mantra_model::{DistributionFamily as F, ExpectedInformationSupport, ParameterLink};

#[path = "support/library_grid.rs"]
mod support;
use support::*;

#[test]
fn every_family_is_in_the_scipy_grid() {
    // A family with no third-party row would be checked only against its own oracle.
    let covered: std::collections::BTreeSet<F> = cases().iter().map(|c| c.family).collect();
    for family in F::ALL {
        assert!(
            covered.contains(&family),
            "{} has no scipy grid case",
            family.name()
        );
    }
}

#[test]
fn production_expressions_match_scipy_and_the_independent_oracle() {
    // Fails under a wrong normaliser, a wrong parametrisation (rate vs scale, Stan vs scipy), a
    // sign slip, or a censoring CDF that is not the family's CDF.
    for case in cases() {
        let e = production_errors(&case);
        let name = case.family.name();
        assert!(
            e.censoring_agrees,
            "{name}: production and scipy disagree on a closed-form CDF"
        );
        assert!(
            e.nll_vs_scipy < 1e-10,
            "{name}: nll vs scipy {}",
            e.nll_vs_scipy
        );
        assert!(
            e.nll_vs_reference < 1e-9,
            "{name}: nll vs reference {}",
            e.nll_vs_reference
        );
        for (label, error, tolerance) in [
            ("censored vs scipy", e.censored_vs_scipy, 1e-9),
            ("censored vs reference", e.censored_vs_reference, 1e-8),
            ("right-censored vs scipy", e.right_vs_scipy, 1e-9),
            ("right-censored vs reference", e.right_vs_reference, 1e-8),
            ("interval-censored vs scipy", e.interval_vs_scipy, 1e-9),
            (
                "interval-censored vs reference",
                e.interval_vs_reference,
                1e-8,
            ),
            ("mean vs scipy", e.mean_vs_scipy, 1e-10),
            ("mean vs reference", e.mean_vs_reference, 1e-10),
        ] {
            if let Some(error) = error {
                assert!(error < tolerance, "{name}: {label} {error}");
            }
        }
    }
}

#[test]
fn ad_derivatives_to_fourth_order_match_finite_differences_of_the_oracle() {
    // The prediction drives one family parameter through a link; the exact AD derivative of the
    // production expression wrt the prediction must equal a stencil of the independent oracle.
    // A wrong closed-form derivative rule for any operator a family uses fails here.
    for case in cases() {
        let Some(errors) = ad_errors(&case) else {
            continue;
        };
        let name = case.family.name();
        for (order, (error, tolerance)) in errors
            .iter()
            .zip([1e-9, 1e-5, 1e-4, 2e-3, 1e-2])
            .enumerate()
        {
            assert!(*error < tolerance, "{name}: order {order} error {error}");
        }
    }
}

#[test]
fn every_family_normalises_to_one() {
    // Fails under any wrong normalising constant (the check no pointwise comparison to a shared
    // formula can make): probability mass sums, and densities integrate, to one.
    for case in cases() {
        let residual = normalisation_residual(&case);
        // The Cauchy integral stops just short of the pole and misses a 6e-4 tail.
        let tolerance = if case.family == F::Cauchy { 2e-3 } else { 2e-5 };
        assert!(
            residual < tolerance,
            "{}: |total - 1| = {residual}",
            case.family.name()
        );
    }
}

#[test]
fn data_outside_the_support_is_a_record_error() {
    // Under the naive expression an out-of-support `y` gives a finite, wrong likelihood (e.g.
    // Poisson at y = -1, binomial above n); each must be an error instead.
    let invalid = |family: F| -> Vec<f64> {
        match family {
            F::Lognormal
            | F::Gamma
            | F::GammaMean
            | F::InvGamma
            | F::ChiSquare
            | F::Weibull
            | F::WeibullPh
            | F::Gompertz
            | F::LogLogistic
            | F::Frechet
            | F::Rayleigh => vec![0.0, -1.0],
            F::Exponential => vec![-0.5],
            F::Pareto => vec![1.0],
            F::Beta | F::BetaProportion => vec![0.0, 1.0, 1.5, -0.2],
            F::Poisson | F::NegBinomial2 | F::Geometric => vec![-1.0, 2.5],
            F::Binomial | F::BetaBinomial => vec![-1.0, 13.0, 3.5],
            F::Bernoulli => vec![-1.0, 2.0, 0.5],
            F::ShiftedBinomial => vec![0.0, 8.0, 2.5],
            F::DiscreteUniform => vec![0.0, 6.0, 2.5],
            F::OrderedLogistic => vec![0.0, 5.0, 2.5],
            _ => vec![],
        }
    };
    for case in cases() {
        let built = build(case.family, &bindings(&case, None)).unwrap();
        for y in invalid(case.family) {
            assert!(
                eval(&built.observed_nll, &case, 0.0, Some(y), None).is_err(),
                "{} accepted y = {y}",
                case.family.name()
            );
        }
        // A boundary value that is inside the support still evaluates.
        if case.family == F::Exponential {
            assert!(eval(&built.observed_nll, &case, 0.0, Some(0.0), None).is_ok());
        }
    }
}

#[test]
fn closed_form_fisher_weights_equal_the_expected_score_squared() {
    // The Fisher weight is E[(d log f / d pred)^2]. Checked by quadrature against the oracle for
    // every family/parameter/link the library claims a closed form for; a wrong information
    // formula, or a link Jacobian wrongly squared, fails. Families without a closed form must
    // declare `Unsupported` rather than inherit a weight.
    let mut verified = 0;
    for case in cases() {
        for check in fisher_checks(&case) {
            assert!(
                close(check.weight, check.expected, 3e-4),
                "{} {} via {:?}: weight {} vs E[score^2] {}",
                check.family.name(),
                check.parameter,
                check.link,
                check.weight,
                check.expected
            );
            verified += 1;
        }
        // Consistency of the declaration: `Ok` weight <=> `ClosedForm`.
        let specs = specs(&case);
        for spec in specs.iter().filter(|s| !s.constant_only) {
            let built = build(
                case.family,
                &bindings(&case, Some((&spec.name, ParameterLink::Identity))),
            )
            .unwrap();
            assert_eq!(
                built.fisher_weight.is_ok(),
                built.expected_information() == ExpectedInformationSupport::ClosedForm
            );
        }
    }
    assert!(
        verified >= 30,
        "only {verified} family/parameter/link combinations verified"
    );
}

#[test]
fn samplers_follow_the_distribution_they_are_named_for() {
    // 200k draws per case. A sampler with the wrong parametrisation (rate vs scale, alpha vs
    // 1/alpha, Stan vs scipy) or a Gaussian stand-in is off by far more than any of these bounds.
    for case in cases() {
        let check = sampler_check(&case, 200_000);
        assert!(
            check.statistic < check.limit,
            "{}: {} = {} exceeds {}",
            case.family.name(),
            check.statistic_name,
            check.statistic,
            check.limit
        );
    }
}

#[test]
fn censored_derivatives_of_the_newly_closed_cdf_families_match_finite_differences() {
    // Issue #67 gave `skew_normal`, `beta_binomial`, `shifted_binomial` and `ordered_logistic` a CDF
    // built from the ordinary expression grammar (a log-sum-exp over the support; Gauss-Legendre
    // Owen's T with a separately integrated tail). Their censored contribution enters a fit through
    // its gradient and curvature wrt the prediction, so the AD first and second derivatives of the
    // left and right censored nll are held against Richardson stencils of the independent oracle: a
    // branch (the `alpha > 1` inversion, the direct left tail, a support mask) that returns the right
    // value with the wrong slope fails.
    use mantra_model::{
        evaluate_likelihood_expression_forward, DualNumber, GradingPolicy, HigherOrderDual,
    };
    use mantra_reference::distributions::{reference_log_cdf, reference_log_sf};
    use mantra_types::{CensoringLimits, SemanticId};
    use std::collections::BTreeMap;

    let mut checked = 0;
    for case in cases() {
        if !matches!(
            case.family,
            F::SkewNormal | F::BetaBinomial | F::ShiftedBinomial | F::OrderedLogistic
        ) {
            continue;
        }
        let specs = specs(&case);
        let primary = specs.iter().find(|s| !s.constant_only).unwrap();
        let link = natural_link(primary);
        let built = build(case.family, &bindings(&case, Some((&primary.name, link)))).unwrap();
        let canonical = canonical(&case);
        let index = specs.iter().position(|s| s.name == primary.name).unwrap();
        let x0 = link_inverse(link, canonical[index]);
        let parameters: BTreeMap<SemanticId, HigherOrderDual> = case
            .parameters
            .iter()
            .map(|(k, v)| (residual_id(k), HigherOrderDual::constant(*v, 1)))
            .collect();
        for (left, expression) in [
            (true, built.censored_nll.as_ref().unwrap()),
            (false, built.right_censored_nll.as_ref().unwrap()),
        ] {
            for &y in case.y.iter().step_by(2) {
                let oracle = |x: f64| -> Option<f64> {
                    let mut p = canonical.clone();
                    p[index] = link_value(link, x);
                    let value = if left {
                        reference_log_cdf(case.family, y, &p)
                    } else {
                        reference_log_sf(case.family, y, &p)
                    };
                    value?.ok().map(|v| -v)
                };
                // Skip a threshold at an exact `P = 0` boundary (production errors there too).
                let (Some(f0), Some(fp), Some(fm), Some(fp2), Some(fm2)) = (
                    oracle(x0),
                    oracle(x0 + 0.01),
                    oracle(x0 - 0.01),
                    oracle(x0 + 0.02),
                    oracle(x0 - 0.02),
                ) else {
                    continue;
                };
                let prediction = HigherOrderDual::seeded_coordinate_through_order(
                    x0,
                    1,
                    2,
                    1,
                    GradingPolicy::Dense,
                    0,
                    [1.0, 0.0, 0.0, 0.0],
                    None,
                );
                let limits = if left {
                    CensoringLimits::new(Some(y), None)
                } else {
                    CensoringLimits::new(None, Some(y))
                };
                let dual = evaluate_likelihood_expression_forward(
                    expression,
                    &BTreeMap::new(),
                    &parameters,
                    &prediction,
                    None,
                    limits,
                )
                .unwrap();
                let h = 0.01;
                let d1 = |h: f64, a: f64, b: f64| (a - b) / (2.0 * h);
                let d1_fine = d1(h, fp, fm);
                let d1_coarse = d1(2.0 * h, fp2, fm2);
                let d1_oracle = (4.0 * d1_fine - d1_coarse) / 3.0;
                let d2_fine = (fp - 2.0 * f0 + fm) / (h * h);
                let d2_coarse = (fp2 - 2.0 * f0 + fm2) / (4.0 * h * h);
                let d2_oracle = (4.0 * d2_fine - d2_coarse) / 3.0;
                let name = case.family.name();
                let direction = if left { "left" } else { "right" };
                assert!(
                    close(dual.value, f0, 1e-8),
                    "{name} {direction} y={y}: value {} vs {f0}",
                    dual.value
                );
                assert!(
                    close(dual.d1[0], d1_oracle, 1e-5),
                    "{name} {direction} y={y}: d1 {} vs {d1_oracle}",
                    dual.d1[0]
                );
                assert!(
                    close(dual.d2[0][0], d2_oracle, 1e-3),
                    "{name} {direction} y={y}: d2 {} vs {d2_oracle}",
                    dual.d2[0][0]
                );
                checked += 1;
            }
        }
    }
    assert!(checked > 40, "only {checked} censored derivatives compared");
}
