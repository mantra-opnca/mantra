//! Issue #67: the numeric conditional law of one record (variance, CDF/PIT, deviance, KL).
//!
//! Every quantity is derived from the record's own `observed_nll`; the checks compare it with
//! third-party (scipy grid), closed-form and independent-oracle values, so a wrong normaliser, a
//! mis-specified support edge or a variance taken from the inverse Fisher weight fails here.

use mantra_engine::observation_law::{ObservationLaw, Support};
use mantra_model::distributions::build;
use mantra_model::{
    CompiledCustomLikelihood, DistributionFamily as F, LikelihoodFamily, ResidualError,
};
use mantra_reference::distributions::{reference_log_cdf, reference_log_sf};
use mantra_types::math;

#[path = "support/library_grid.rs"]
mod support;
use support::*;

/// The family of a scipy grid case as a compiled likelihood whose first free parameter is bound to
/// the prediction (through its natural link); returns it with that prediction.
fn compiled(case: &Case) -> Option<(ResidualError, f64)> {
    let specs = specs(case);
    let primary = specs.iter().find(|s| !s.constant_only)?;
    let link = natural_link(primary);
    let built = build(case.family, &bindings(case, Some((&primary.name, link)))).ok()?;
    let canonical = canonical(case);
    let index = specs.iter().position(|s| s.name == primary.name)?;
    let prediction = link_inverse(link, canonical[index]);
    let parameter_values = built
        .residual_ids
        .iter()
        .map(|id| case.parameters[id.0.strip_prefix("P_").unwrap()])
        .collect();
    let expected_information = built.expected_information();
    Some((
        ResidualError::Custom(Box::new(CompiledCustomLikelihood {
            declared_support: Default::default(),
            family: LikelihoodFamily::Distribution(case.family),
            expected_information,
            parameter_ids: built.residual_ids.clone(),
            parameter_values,
            observed_nll: built.observed_nll,
            censored_nll: built.censored_nll,
            right_censored_nll: built.right_censored_nll,
            interval_censored_nll: built.interval_censored_nll,
            fisher_weight: built.fisher_weight.ok(),
            expected_observation: built.expected_observation,
            bindings: None,
            mixed: None,
            observed_lag: None,
            hidden_markov: None,
            aggregate: None,
            geometric: None,
        })),
        prediction,
    ))
}

#[test]
fn variance_matches_scipy_for_every_family_with_a_finite_variance() {
    // Fails under a variance taken as 1/fisher_weight (wrong whenever the prediction is not a
    // location parameter, e.g. a gamma bound by its shape), a truncated pmf tail or a mis-scaled
    // quadrature.
    let mut checked = 0;
    for case in cases() {
        let Some(scipy) = case.variance.filter(|v| v.is_finite() && *v > 0.0) else {
            continue;
        };
        let Some((residual, prediction)) = compiled(&case) else {
            continue;
        };
        let law = ObservationLaw::new(&residual, prediction, None);
        let name = case.family.name();
        match law.variance() {
            // Barely-finite variance (tail index near 2): honestly reported as not convergent.
            Err(_) if case.family == F::Pareto => continue,
            Ok(v) => {
                // A Pareto with tail index near two has a barely finite variance: the second
                // moment's tail beyond the integrator's 1e-16 density cut is not negligible
                // (`~ Y^{2 - alpha}`), so its truncated value is looser by construction.
                let tolerance = match case.family {
                    F::Pareto => 2e-2,
                    f if f.is_discrete() => 1e-8,
                    _ => 2e-3,
                };
                assert!(
                    (v - scipy).abs() <= tolerance * scipy,
                    "{name}: variance {v} vs scipy {scipy}"
                );
                checked += 1;
            }
            Err(reason) => panic!("{name}: no variance ({reason})"),
        }
    }
    assert!(checked >= 20, "only {checked} families were checked");
}

#[test]
fn discrete_pit_intervals_match_the_independent_cdf_oracle() {
    // F(y-) and F(y) from direct pmf enumeration must equal the reference's strict CDF and its
    // survival complement; a `<=`/`<` slip moves every atom's interval by one pmf.
    let mut checked = 0;
    for case in cases().into_iter().filter(|c| c.family.is_discrete()) {
        let Some((residual, prediction)) = compiled(&case) else {
            continue;
        };
        let law = ObservationLaw::new(&residual, prediction, None);
        let name = case.family.name();
        assert_eq!(law.support().unwrap(), Support::Discrete, "{name}");
        let canonical = canonical(&case);
        for &y in &case.y {
            let Ok((lower, upper)) = law.pit_interval(y) else {
                panic!("{name}: no PIT interval at {y}");
            };
            if let Some(Ok(ln_left)) = reference_log_cdf(case.family, y, &canonical) {
                assert!(
                    (lower - math::exp(ln_left)).abs() < 1e-9,
                    "{name} F({y}-): {lower} vs {}",
                    math::exp(ln_left)
                );
                checked += 1;
            }
            if let Some(Ok(ln_sf)) = reference_log_sf(case.family, y, &canonical) {
                assert!(
                    (upper - (1.0 - math::exp(ln_sf))).abs() < 1e-9,
                    "{name} F({y}): {upper} vs {}",
                    1.0 - math::exp(ln_sf)
                );
                checked += 1;
            }
            assert!(lower <= upper + 1e-15, "{name}: interval inverted at {y}");
        }
    }
    assert!(checked >= 30, "only {checked} CDF values were compared");
}

#[test]
fn every_library_family_is_classified_by_its_support() {
    for case in cases() {
        let Some((residual, prediction)) = compiled(&case) else {
            continue;
        };
        let law = ObservationLaw::new(&residual, prediction, None);
        let expected = if case.family.is_discrete() {
            Support::Discrete
        } else {
            Support::Continuous
        };
        assert_eq!(law.support().unwrap(), expected, "{}", case.family.name());
    }
}

// ---- closed-form deviance, KL and randomized-PIT moment recovery -------------------------------

use mantra_engine::rng::KeyedRng;
use mantra_model::{ParameterBinding, ParameterLink};
use mantra_reference::diagnostics::{
    reference_bernoulli_unit_deviance, reference_binomial_unit_deviance,
    reference_cauchy_unit_deviance_and_twice_kl, reference_gamma_unit_deviance,
    reference_negative_binomial_unit_deviance, reference_poisson_unit_deviance,
    reference_randomized_pit_score,
};
use mantra_reference::distributions::reference_log_density;
use std::collections::BTreeMap;

/// `family` with `primary` bound to the prediction through `link`, `constants` fixed and every other
/// parameter a residual parameter taking its value from `residuals`.
fn law_for(
    family: F,
    primary: &str,
    link: ParameterLink,
    constants: &[(&str, f64)],
    residuals: &[(&str, f64)],
) -> ResidualError {
    let probe: BTreeMap<String, ParameterBinding> = constants
        .iter()
        .chain(residuals)
        .map(|(k, _)| (k.to_string(), ParameterBinding::Constant { value: 1.0 }))
        .chain([(
            primary.to_string(),
            ParameterBinding::Constant { value: 1.0 },
        )])
        .collect();
    let specs = family.param_specs(&probe).unwrap();
    let bindings: BTreeMap<String, ParameterBinding> = specs
        .iter()
        .map(|s| {
            let binding = if s.name == primary {
                ParameterBinding::Prediction { link }
            } else if let Some((_, v)) = constants.iter().find(|(k, _)| *k == s.name) {
                ParameterBinding::Constant { value: *v }
            } else {
                ParameterBinding::Residual {
                    id: residual_id(&s.name),
                }
            };
            (s.name.clone(), binding)
        })
        .collect();
    let built = build(family, &bindings).unwrap();
    let parameter_values = built
        .residual_ids
        .iter()
        .map(|id| {
            let name = id.0.strip_prefix("P_").unwrap();
            residuals.iter().find(|(k, _)| *k == name).unwrap().1
        })
        .collect();
    let expected_information = built.expected_information();
    ResidualError::Custom(Box::new(CompiledCustomLikelihood {
        declared_support: Default::default(),
        family: LikelihoodFamily::Distribution(family),
        expected_information,
        parameter_ids: built.residual_ids.clone(),
        parameter_values,
        observed_nll: built.observed_nll,
        censored_nll: built.censored_nll,
        right_censored_nll: built.right_censored_nll,
        interval_censored_nll: built.interval_censored_nll,
        fisher_weight: built.fisher_weight.ok(),
        expected_observation: built.expected_observation,
        bindings: None,
        mixed: None,
        observed_lag: None,
        hidden_markov: None,
        aggregate: None,
        geometric: None,
    }))
}

fn assert_close(actual: f64, expected: f64, tolerance: f64, what: &str) {
    assert!(
        (actual - expected).abs() <= tolerance * expected.abs().max(1.0),
        "{what}: {actual} vs {expected}"
    );
}

#[test]
fn poisson_deviance_and_kl_match_the_closed_form_including_the_zero_edge() {
    // Fails under an unnormalised saturated term (dropping `- ln y!`), a saturated law that is not
    // mean-matched, or a missing point-mass edge at y = 0.
    for lambda in [0.7_f64, 3.3, 9.0] {
        let residual = law_for(F::Poisson, "lambda", ParameterLink::Log, &[], &[]);
        let law = ObservationLaw::new(&residual, math::ln(lambda), None);
        for y in [0.0_f64, 1.0, 2.0, 5.0, 12.0] {
            let expected = reference_poisson_unit_deviance(y, lambda);
            assert_close(law.unit_deviance(y).unwrap(), expected, 1e-9, "deviance");
            // A one-parameter natural exponential family: the KL of the mean-matched member is the
            // half deviance.
            assert_close(law.twice_kl(y).unwrap(), expected, 1e-7, "2 KL");
        }
    }
}

#[test]
fn bernoulli_deviance_is_minus_two_log_likelihood() {
    // The saturated model has likelihood one at both edges, so the deviance is `-2 ln p(y | mu)`.
    for x in [-1.3_f64, 0.2, 2.0] {
        let residual = law_for(F::Bernoulli, "theta", ParameterLink::Logit, &[], &[]);
        let law = ObservationLaw::new(&residual, x, None);
        let p = 1.0 / (1.0 + math::exp(-x));
        for y in [0.0, 1.0] {
            assert_close(
                law.unit_deviance(y).unwrap(),
                reference_bernoulli_unit_deviance(y, p),
                1e-9,
                "bernoulli",
            );
        }
        assert_close(law.variance().unwrap(), p * (1.0 - p), 1e-12, "variance");
    }
}

#[test]
fn negative_binomial_and_binomial_deviance_match_the_closed_form() {
    let (mu, phi) = (4.2_f64, 3.5_f64);
    let residual = law_for(
        F::NegBinomial2,
        "mu",
        ParameterLink::Log,
        &[],
        &[("phi", phi)],
    );
    let law = ObservationLaw::new(&residual, math::ln(mu), None);
    assert_close(
        law.variance().unwrap(),
        mu + mu * mu / phi,
        1e-8,
        "NB variance",
    );
    for y in [0.0_f64, 1.0, 4.0, 11.0] {
        let expected = reference_negative_binomial_unit_deviance(y, mu, phi);
        assert_close(law.unit_deviance(y).unwrap(), expected, 1e-8, "NB deviance");
        assert_close(law.twice_kl(y).unwrap(), expected, 1e-6, "NB 2KL");
    }

    let (n, theta) = (8.0_f64, 0.35_f64);
    let residual = law_for(F::Binomial, "theta", ParameterLink::Logit, &[("n", n)], &[]);
    let law = ObservationLaw::new(&residual, math::ln(theta / (1.0 - theta)), None);
    for y in [0.0_f64, 1.0, 3.0, 7.0, 8.0] {
        let expected = reference_binomial_unit_deviance(y, n, theta);
        assert_close(
            law.unit_deviance(y).unwrap(),
            expected,
            1e-9,
            "binomial deviance",
        );
        assert_close(law.twice_kl(y).unwrap(), expected, 1e-7, "binomial 2KL");
    }
}

#[test]
fn gamma_deviance_and_variance_are_exact_where_inverse_fisher_weight_is_not() {
    // A gamma with its shape fixed and its rate bound to the prediction: Var = alpha / beta^2.
    let (alpha, beta) = (2.5_f64, 0.8_f64);
    let residual = law_for(
        F::Gamma,
        "beta",
        ParameterLink::Log,
        &[],
        &[("alpha", alpha)],
    );
    let law = ObservationLaw::new(&residual, math::ln(beta), None);
    assert_close(
        law.variance().unwrap(),
        alpha / (beta * beta),
        1e-3,
        "variance",
    );
    // (mean alpha / beta)
    let mu = alpha / beta;
    for y in [0.4_f64, 2.0, 5.5] {
        let expected = reference_gamma_unit_deviance(y, mu, alpha);
        assert_close(
            law.unit_deviance(y).unwrap(),
            expected,
            1e-4,
            "gamma deviance",
        );
        assert_close(law.twice_kl(y).unwrap(), expected, 1e-3, "gamma 2KL");
    }
}

#[test]
fn student_t_deviance_and_kl_differ_outside_an_exponential_family() {
    // For a t with fixed df the location family is not exponential: the deviance is
    // `(nu + 1) ln(1 + z^2 / nu)` while the KL of the mean-matched member is a different number.
    // Fails if the two definitions were ever conflated.
    let (nu, mu, sigma) = (5.0_f64, 1.0_f64, 0.7_f64);
    let residual = law_for(
        F::StudentT,
        "mu",
        ParameterLink::Identity,
        &[("nu", nu)],
        &[("sigma", sigma)],
    );
    let law = ObservationLaw::new(&residual, mu, None);
    for y in [2.4_f64, -0.5] {
        let z = (y - mu) / sigma;
        assert_close(
            law.unit_deviance(y).unwrap(),
            (nu + 1.0) * math::ln(1.0 + z * z / nu),
            1e-4,
            "t deviance",
        );
        // Independent KL by midpoint quadrature of the reference density.
        let (mu_y, mu_m) = (y, mu);
        let ld = |x: f64, m: f64| reference_log_density(F::StudentT, x, &[nu, m, sigma]).unwrap();
        let (h, lo, hi) = (0.002, mu_y - 400.0, mu_y + 400.0);
        let mut kl = 0.0;
        let mut x = lo + 0.5 * h;
        while x < hi {
            let lp = ld(x, mu_y);
            kl += math::exp(lp) * (lp - ld(x, mu_m)) * h;
            x += h;
        }
        assert_close(law.twice_kl(y).unwrap(), 2.0 * kl, 2e-3, "t 2KL");
        assert!(
            (law.twice_kl(y).unwrap() - law.unit_deviance(y).unwrap()).abs() > 1e-3,
            "the KL and deviance residuals must differ for a non-exponential family"
        );
    }
}

fn uniform_ks(mut u: Vec<f64>) -> f64 {
    u.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = u.len() as f64;
    u.iter()
        .enumerate()
        .map(|(i, x)| {
            ((i as f64 + 1.0) / n - x)
                .abs()
                .max((x - i as f64 / n).abs())
        })
        .fold(0.0, f64::max)
}

#[test]
fn randomized_pit_is_uniform_and_the_midrank_control_is_not() {
    // Data drawn from the production Poisson sampler, scored by the law's analytic CDF. The
    // randomized PIT is exactly U(0,1) so its normal score has mean 0 and variance 1; the tie-blind
    // mid-p PIT of the same data is visibly not uniform.
    let lambda = 3.3_f64;
    let residual = law_for(F::Poisson, "lambda", ParameterLink::Log, &[], &[]);
    let law = ObservationLaw::new(&residual, math::ln(lambda), None);
    let mut draw = KeyedRng::new(11, None, 0, "pit-data", "y");
    let mut jitter = KeyedRng::new(12, None, 0, "pit-jitter", "u");
    let n = 40_000;
    let (mut randomized, mut midp) = (Vec::new(), Vec::new());
    for _ in 0..n {
        let y = draw.sample_poisson(lambda) as f64;
        let (lo, hi) = law.pit_interval(y).unwrap();
        randomized.push(lo + jitter.sample_uniform() * (hi - lo));
        midp.push(0.5 * (lo + hi));
    }
    let z: Vec<f64> = randomized
        .iter()
        .map(|&u| mantra_engine::diagnostics::standard_normal_quantile(u))
        .collect();
    let mean = z.iter().sum::<f64>() / n as f64;
    let var = z.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / n as f64;
    assert!(mean.abs() < 0.02, "mean {mean}");
    assert!((var - 1.0).abs() < 0.04, "variance {var}");
    let ks = uniform_ks(randomized);
    assert!(ks < 0.01, "randomized PIT KS {ks}");
    let control = uniform_ks(midp);
    assert!(
        control > 0.05,
        "mid-p control KS {control} should reject uniformity"
    );
}

#[test]
fn a_supremum_at_infinity_is_an_error_for_a_continuous_law() {
    // A normal whose scale is the prediction, observed exactly at its mean: the density grows
    // without bound as the scale shrinks, so no saturated member exists. It must be reported,
    // never turned into a number from the search's edge.
    let residual = law_for(F::Normal, "sigma", ParameterLink::Log, &[("mu", 0.0)], &[]);
    let law = ObservationLaw::new(&residual, math::ln(0.5_f64), None);
    let error = law.unit_deviance(0.0).unwrap_err();
    assert!(
        error.contains("infinity") || error.contains("boundary"),
        "{error}"
    );
    // Away from the mean the supremum is interior (sigma = |y - mu|) and the deviance is finite.
    assert!(law.unit_deviance(1.3).unwrap() > 0.0);
}

#[test]
fn cauchy_deviance_and_kl_match_the_published_closed_forms() {
    // Non-exponential-family, no mean, no variance: the deviance is `2 ln(1 + z^2)` and the KL of two
    // equal-scale Cauchy laws is `ln(1 + z^2 / 4)` (Chyzak and Nielsen). Fails if the KL were
    // computed as half the deviance, or from a mean-matched member that a Cauchy does not have.
    let sigma = 1.7;
    let residual = law_for(
        F::Cauchy,
        "mu",
        ParameterLink::Identity,
        &[],
        &[("sigma", sigma)],
    );
    let law = ObservationLaw::new(&residual, 0.4, None);
    for y in [-3.0_f64, 0.1, 0.4, 2.2, 9.0] {
        let (dev, kl2) = reference_cauchy_unit_deviance_and_twice_kl(y, 0.4, sigma);
        assert_close(law.unit_deviance(y).unwrap(), dev, 1e-6, "cauchy deviance");
        assert_close(law.twice_kl(y).unwrap(), kl2, 2e-3, "cauchy 2KL");
    }
    assert!(law.variance().is_err(), "a Cauchy has no variance");
}

#[test]
fn the_normal_score_matches_third_party_quantiles() {
    // Values from Python's `statistics.NormalDist().inv_cdf`; the production quantile is a rational
    // approximation, so this bounds its error where it feeds every randomized-PIT score, and the
    // reference's bisection inverse must agree in the bulk.
    let table = [
        (1e-09, -5.997807015007685),
        (0.0001, -3.71901648545568),
        (0.02, -2.0537489106318225),
        (0.3, -0.5244005127080408),
        (0.5, 0.0),
        (0.77, 0.7388468491852136),
        (0.999, 3.090232306167813),
        (0.999999999, 5.997807019601638),
    ];
    for (u, expected) in table {
        let z = mantra_engine::diagnostics::standard_normal_quantile(u);
        assert!(
            (z - expected).abs() < 2e-9 * expected.abs().max(1.0),
            "{u}: {z} vs {expected}"
        );
    }
    for u in [0.02, 0.3, 0.5, 0.77, 0.98] {
        let production = mantra_engine::diagnostics::standard_normal_quantile(u);
        let reference = reference_randomized_pit_score(u, u, 0.5);
        assert!((production - reference).abs() < 1e-5, "{u}");
    }
}

/// The same law under the `UserDefined` tag, so `sample_observation_noise_with_lag` takes the arm a
/// user-authored likelihood takes (no declared sampler).
fn as_user_defined(residual: ResidualError) -> ResidualError {
    match residual {
        ResidualError::Custom(mut custom) => {
            custom.family = LikelihoodFamily::UserDefined;
            ResidualError::Custom(custom)
        }
        other => other,
    }
}

#[test]
fn user_defined_discrete_likelihood_is_sampled_from_its_own_pmf_not_a_gaussian() {
    // Fails under the former Gaussian stand-in: a Gaussian draw is neither integer-valued nor has
    // the Poisson zero mass exp(-lambda).
    let lambda = 2.4_f64;
    let residual = as_user_defined(law_for(F::Poisson, "lambda", ParameterLink::Log, &[], &[]));
    let mut rng = KeyedRng::new(31, None, 0, "user-sampler", "y");
    let n = 60_000;
    let draws: Vec<f64> = (0..n)
        .map(|_| {
            mantra_engine::simulate::sample_observation_noise_with_lag(
                &residual,
                math::ln(lambda),
                None,
                &mut rng,
            )
            .unwrap()
        })
        .collect();
    assert!(draws.iter().all(|y| *y >= 0.0 && *y == y.round()));
    let mut counts = [0usize; 12];
    for y in &draws {
        counts[(*y as usize).min(11)] += 1;
    }
    let mut pmf = math::exp(lambda).recip();
    let mut chi2 = 0.0;
    let mut tail = 1.0;
    for (k, &observed) in counts.iter().enumerate().take(11) {
        let expected = pmf * n as f64;
        chi2 += (observed as f64 - expected).powi(2) / expected;
        tail -= pmf;
        pmf *= lambda / (k as f64 + 1.0);
    }
    chi2 += (counts[11] as f64 - tail * n as f64).powi(2) / (tail * n as f64);
    // 11 degrees of freedom: the 99.9th percentile is 31.3.
    assert!(chi2 < 31.3, "chi-square {chi2}");
}

#[test]
fn user_defined_continuous_likelihood_is_sampled_with_the_exact_gamma_moments() {
    let (alpha, beta) = (2.5_f64, 0.8_f64);
    let residual = as_user_defined(law_for(
        F::Gamma,
        "beta",
        ParameterLink::Log,
        &[],
        &[("alpha", alpha)],
    ));
    let mut rng = KeyedRng::new(32, None, 0, "user-sampler", "y");
    // Each continuous draw relocates and integrates the density (~1 ms), hence the modest n.
    let n = 4_000;
    let draws: Vec<f64> = (0..n)
        .map(|_| {
            mantra_engine::simulate::sample_observation_noise_with_lag(
                &residual,
                math::ln(beta),
                None,
                &mut rng,
            )
            .unwrap()
        })
        .collect();
    let mean = draws.iter().sum::<f64>() / n as f64;
    let var = draws.iter().map(|y| (y - mean).powi(2)).sum::<f64>() / n as f64;
    assert!(draws.iter().all(|y| *y > 0.0));
    let (m, v) = (alpha / beta, alpha / (beta * beta));
    assert!((mean - m).abs() < 0.03 * m, "mean {mean} vs {m}");
    assert!((var - v).abs() < 0.12 * v, "variance {var} vs {v}");
}

#[test]
fn saturated_search_finds_an_interior_maximum_when_the_neighbouring_sample_leaves_the_domain() {
    // A Poisson bound to its rate through the identity link has a domain that ends at zero. With a
    // prediction of 5 and y = 1 the geometric offset grid straddles the maximum at 1 with a sample
    // below zero; reading that infeasible sample as "the supremum is at the boundary" made the
    // deviance unavailable for every prediction a few times larger than the observation.
    for (mu, y) in [(5.0_f64, 1.0_f64), (9.0, 2.0), (30.0, 3.0), (4.0, 0.0)] {
        let residual = law_for(F::Poisson, "lambda", ParameterLink::Identity, &[], &[]);
        let law = ObservationLaw::new(&residual, mu, None);
        let expected = reference_poisson_unit_deviance(y, mu);
        assert_close(law.unit_deviance(y).unwrap(), expected, 1e-9, "deviance");
        assert_close(law.twice_kl(y).unwrap(), expected, 1e-7, "2 KL");
    }
}

/// A user-defined normal law with SD `sigma` and the support it declares (issue #415).
fn user_normal(sigma: f64, declared: Option<mantra_model::CustomSupport>) -> ResidualError {
    match as_user_defined(law_for(
        F::Normal,
        "mu",
        ParameterLink::Identity,
        &[],
        &[("sigma", sigma)],
    )) {
        ResidualError::Custom(mut custom) => {
            custom.declared_support = declared;
            ResidualError::Custom(custom)
        }
        other => other,
    }
}

#[test]
fn a_wide_continuous_density_is_never_taken_for_a_mass_function() {
    // Issue #415: a normal density of SD 2 sums to one over the integers, so the former rule took
    // it for a mass function and drew integers. Undeclared, it is now refused by name, sampler
    // included; declared continuous, it is drawn as the normal it is.
    let undeclared = user_normal(2.0, None);
    let law = ObservationLaw::new(&undeclared, 7.8, None);
    let reason = law.support().expect_err("ambiguous support");
    assert!(
        reason.contains("over the integers and over the half-integers")
            && reason.contains("declare the custom likelihood's `support`"),
        "{reason}"
    );
    let mut rng = KeyedRng::new(415, None, 0, "support", "y");
    let refused = mantra_engine::simulate::sample_observation_noise_with_lag(
        &undeclared,
        7.8,
        None,
        &mut rng,
    )
    .expect_err("an ambiguous law is not sampled")
    .to_string();
    assert!(refused.contains("issue #415"), "{refused}");

    let declared = user_normal(2.0, Some(mantra_model::CustomSupport::Continuous));
    assert_eq!(
        ObservationLaw::new(&declared, 7.8, None).support(),
        Ok(Support::Continuous)
    );
    let n = 1_500;
    let draws: Vec<f64> = (0..n)
        .map(|_| {
            mantra_engine::simulate::sample_observation_noise_with_lag(
                &declared, 7.8, None, &mut rng,
            )
            .unwrap()
        })
        .collect();
    assert!(draws.iter().all(|y| *y != y.round()));
    let mean = draws.iter().sum::<f64>() / n as f64;
    let sd = (draws.iter().map(|y| (y - mean).powi(2)).sum::<f64>() / n as f64).sqrt();
    assert!((mean - 7.8).abs() < 0.2, "mean {mean}");
    assert!((sd - 2.0).abs() < 0.15, "sd {sd}");
}

#[test]
fn an_unambiguous_density_keeps_its_classified_support_and_a_declaration_decides() {
    // A narrow normal does not sum to one over the integers: continuous, as before.
    let narrow = user_normal(0.2, None);
    assert_eq!(
        ObservationLaw::new(&narrow, 7.8, None).support(),
        Ok(Support::Continuous)
    );
    // A user-authored Poisson refuses a non-integer observation, so its half-integer mass is zero:
    // discrete, as before.
    let poisson = as_user_defined(law_for(F::Poisson, "lambda", ParameterLink::Log, &[], &[]));
    assert_eq!(
        ObservationLaw::new(&poisson, math::ln(7.8), None).support(),
        Ok(Support::Discrete)
    );
    // A declaration decides even against the density.
    let declared = user_normal(0.2, Some(mantra_model::CustomSupport::Discrete));
    assert_eq!(
        ObservationLaw::new(&declared, 7.8, None).support(),
        Ok(Support::Discrete)
    );
}

#[test]
fn a_discrete_law_whose_support_starts_away_from_zero_is_enumerated() {
    // Issue #422: the first support point was looked for in -2..=2 only, so a score item coded
    // 10..14 had no table. Fails under that scan (no table) and under a start found without walking
    // down to the first point (a table missing its lowest values).
    for (lower, upper) in [(10.0, 14.0), (-14.0, -10.0), (3.0, 3.5e3)] {
        let mut case = cases()
            .into_iter()
            .find(|c| c.family == F::DiscreteUniform)
            .unwrap();
        case.parameters.insert("lower".into(), lower);
        case.parameters.insert("upper".into(), upper);
        // Both bounds are constants, so no parameter reads the prediction.
        let built = build(case.family, &bindings(&case, None)).unwrap();
        let residual = ResidualError::Custom(Box::new(CompiledCustomLikelihood {
            declared_support: Default::default(),
            family: LikelihoodFamily::Distribution(case.family),
            expected_information: built.expected_information(),
            parameter_ids: Vec::new(),
            parameter_values: Vec::new(),
            observed_nll: built.observed_nll,
            censored_nll: built.censored_nll,
            right_censored_nll: built.right_censored_nll,
            interval_censored_nll: built.interval_censored_nll,
            fisher_weight: built.fisher_weight.ok(),
            expected_observation: built.expected_observation,
            bindings: None,
            mixed: None,
            observed_lag: None,
            hidden_markov: None,
            aggregate: None,
            geometric: None,
        }));
        let table = ObservationLaw::new(&residual, 0.0, None)
            .pmf_table()
            .unwrap();
        let n = (upper - lower) as usize + 1;
        assert_eq!(
            (table.lo, table.probs.len()),
            (lower as i64, n),
            "{lower}..{upper}"
        );
        assert!(table
            .probs
            .iter()
            .all(|p| (p - 1.0 / n as f64).abs() < 1e-12));
        assert!((table.mean() - (lower + upper) / 2.0).abs() < 1e-9);
    }
}

fn example_plan(name: &str) -> mantra_model::ExecutableModelPlan {
    let path = format!(
        "{}/../../examples/models/{name}/model.json",
        env!("CARGO_MANIFEST_DIR")
    );
    mantra_model::load_model_package(&std::fs::read(path).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

#[test]
fn a_record_with_no_law_of_its_own_value_is_refused_by_name() {
    // A Gaussian kind is closed form: no numeric law is built for it.
    let gaussian = ResidualError::Additive { sigma_add: 0.5 };
    assert_eq!(
        ObservationLaw::new(&gaussian, 1.0, None).support(),
        Err("a Gaussian error kind is closed form".to_string())
    );
    // A hidden-Markov record's law is the chain's, decoded over the path.
    let hmm = example_plan("hmm-fev1");
    assert_eq!(
        ObservationLaw::new(hmm.endpoint_residual(0), 1.0, None).support(),
        Err("a hidden-Markov likelihood has no per-record law (use `mantra decode`)".to_string())
    );
    // A time-to-event record is placed at its event time.
    let tte = example_plan("joint-pk-tte-alectinib");
    let index = (0..tte.endpoints.len())
        .find(|&i| {
            matches!(tte.endpoint_residual(i), ResidualError::Custom(c)
                if c.family == LikelihoodFamily::TimeToEvent)
        })
        .expect("the joint model has a time-to-event endpoint");
    assert_eq!(
        ObservationLaw::new(tte.endpoint_residual(index), 1.0, None)
            .with_time(Some(3.0))
            .variance(),
        Err(
            "a time_to_event record is placed at its event time, so it has no law of a value at \
             the record's time"
                .to_string()
        )
    );
}

#[test]
fn a_pit_needs_an_integer_and_a_quantile_a_level_inside_the_unit_interval() {
    let mut document: serde_json::Value = serde_json::from_slice(include_bytes!(
        "../../../fixtures/one_compartment_oral.model.json"
    ))
    .unwrap();
    let science = &mut document["scientific_model"];
    science["endpoints"][0]["likelihood"] = serde_json::json!({
        "kind": "distribution", "family": "poisson",
        "parameters": {"lambda": {"prediction": {"link": "identity"}}}
    });
    science["parameters"]
        .as_array_mut()
        .unwrap()
        .retain(|p| p["role"] != "residual");
    let plan = mantra_model::load_model_package(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap();
    let residual = plan.endpoint_residual(0).clone();
    let law = ObservationLaw::new(&residual, 2.0, None);
    assert_eq!(
        law.pit_interval(1.5),
        Err("observation 1.5 is not an integer".to_string())
    );
    for u in [0.0, 1.0, -0.2, f64::NAN] {
        assert_eq!(
            law.quantile(u),
            Err(format!("quantile level {u} is outside (0, 1)"))
        );
    }
    // P[Y <= 1] = e^-2 (1 + 2) for a Poisson(2): the median is 2, the 0.3 quantile is 1.
    assert_eq!(law.quantile(0.5), Ok(2.0));
    assert_eq!(law.quantile(0.3), Ok(1.0));
}

#[test]
fn a_logit_linked_discrete_law_is_saturated_not_refused_at_an_extreme_linear_predictor() {
    // Issue #443: at a linear predictor of +-800, `expit` rounds to 1 or 0, so `ln theta` and
    // `ln(1 - theta)` gave `-inf` and `0 * ln 0` NaN at both support points, and the integer scan
    // refused with "no mass on the integers". Each law is now finite and saturated.
    let bernoulli = law_for(F::Bernoulli, "theta", ParameterLink::Logit, &[], &[]);
    for (eta, mass_at) in [(800.0, 1), (-800.0, 0)] {
        let table = ObservationLaw::new(&bernoulli, eta, None)
            .pmf_table()
            .unwrap();
        assert_eq!(table.lo, mass_at, "bernoulli at {eta}");
        assert_eq!(table.probs, vec![1.0], "bernoulli at {eta}");
    }
    let binomial = law_for(
        F::Binomial,
        "theta",
        ParameterLink::Logit,
        &[("n", 4.0)],
        &[],
    );
    for (eta, mass_at) in [(800.0, 4), (-800.0, 0)] {
        let table = ObservationLaw::new(&binomial, eta, None)
            .pmf_table()
            .unwrap();
        assert_eq!(
            (table.lo, table.probs.len()),
            (mass_at, 1),
            "binomial at {eta}"
        );
        // `ln C(n, n)` is zero to the rounding of `lgamma`.
        assert_close(table.probs[0], 1.0, 1e-14, "binomial");
    }
    let shifted = law_for(
        F::ShiftedBinomial,
        "theta",
        ParameterLink::Logit,
        &[("n", 3.0)],
        &[],
    );
    for (eta, mass_at) in [(800.0, 4), (-800.0, 1)] {
        let table = ObservationLaw::new(&shifted, eta, None)
            .pmf_table()
            .unwrap();
        assert_eq!(
            (table.lo, table.probs.len()),
            (mass_at, 1),
            "shifted at {eta}"
        );
        // `ln C(n, n)` is zero to the rounding of `lgamma`.
        assert_close(table.probs[0], 1.0, 1e-14, "shifted");
    }
    // A geometric's success probability near one: all mass on zero failures.
    let geometric = law_for(F::Geometric, "p", ParameterLink::Logit, &[], &[]);
    let table = ObservationLaw::new(&geometric, 800.0, None)
        .pmf_table()
        .unwrap();
    assert_eq!((table.lo, table.probs.clone()), (0, vec![1.0]), "geometric");
    // Away from the extremes the stable form is the same law: within rounding of the closed form.
    let law = ObservationLaw::new(&bernoulli, 0.7, None)
        .pmf_table()
        .unwrap();
    let p = 1.0 / (1.0 + math::exp(-0.7));
    assert_close(law.probs[0], 1.0 - p, 1e-15, "bernoulli at 0.7");
    assert_close(law.probs[1], p, 1e-15, "bernoulli at 0.7");
}

#[test]
fn an_ordered_logistic_law_keeps_every_category_finite_far_from_its_cutpoints() {
    // Issue #443: an interior category's `ln(expit(u) - expit(l))` was `ln 0` once both `expit`s
    // rounded to the same value; the difference is now formed in log space.
    let residual = law_for(
        F::OrderedLogistic,
        "eta",
        ParameterLink::Identity,
        &[("c1", -1.0), ("d2", 2.0)],
        &[],
    );
    for (eta, mass_at) in [(800.0, 3), (-800.0, 1)] {
        let table = ObservationLaw::new(&residual, eta, None)
            .pmf_table()
            .unwrap();
        let mode = table.lo + table.probs.iter().position(|p| *p == 1.0).unwrap() as i64;
        assert_eq!(mode, mass_at, "ordered logistic at {eta}");
        assert_eq!(table.probs.iter().sum::<f64>(), 1.0);
    }
    // Interior category probability at a moderate eta, against the closed form.
    let table = ObservationLaw::new(&residual, 0.3, None)
        .pmf_table()
        .unwrap();
    let expit = |x: f64| 1.0 / (1.0 + math::exp(-x));
    let middle = expit(1.0 - 0.3) - expit(-1.0 - 0.3);
    assert_close(
        table.probs[(2 - table.lo) as usize],
        middle,
        1e-14,
        "middle category",
    );
}
