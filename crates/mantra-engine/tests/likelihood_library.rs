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
