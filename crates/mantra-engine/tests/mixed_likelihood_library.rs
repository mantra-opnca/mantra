//! Issue #82, stage 5: inflation, hurdle and finite-mixture likelihoods.
//!
//! The production expressions (`mantra_model::distributions::mixed::build`) are checked against an
//! independent natural-scale oracle in `mantra-reference` (a plain weighted sum of component
//! probabilities), against its finite-difference derivatives, by normalisation, by reduction to the
//! plain families, and through the production simulator. Each test names the wrong implementation it
//! fails under.

use mantra_model::distributions::mixed::build;
use mantra_model::distributions::{build as build_family, ParameterBinding};
use mantra_model::{
    DistributionFamily as F, ExpectedInformationSupport, MixedComponent, MixedWeight,
    ParameterLink, ResidualError,
};
use mantra_types::math;
use mantra_types::{CensoringDirection, CensoringLimits};
use std::collections::BTreeMap;

#[path = "support/mixed_likelihood_grid.rs"]
mod support;
use support::*;

fn scenario(name: &str) -> Scenario {
    scenarios().into_iter().find(|s| s.name == name).unwrap()
}

fn nll(scenario: &Scenario, params: &Params, y: f64) -> mantra_types::Result<f64> {
    let built = build(&scenario.components).unwrap().built;
    mantra_model::evaluate_likelihood_expression(
        &built.observed_nll,
        &BTreeMap::new(),
        params,
        scenario.prediction,
        Some(y),
        CensoringLimits::NONE,
    )
}

#[test]
fn production_matches_the_independent_oracle() {
    // Fails under a wrong weight normalisation (softmax over the wrong set), a mixed-up component
    // order, a hurdle that forgets to renormalise, or a continuous density added to an atom's mass.
    for s in scenarios() {
        let (nll_error, mean_error) = oracle_errors(&s);
        assert!(nll_error < 1e-10, "{}: nll error {nll_error:e}", s.name);
        assert!(mean_error < 1e-10, "{}: mean error {mean_error:e}", s.name);
    }
}

#[test]
fn every_scenario_is_in_the_scipy_grid_and_matches_it() {
    // A third-party reference (scipy.stats components, scipy.special.softmax weights), so a mistake
    // shared by production and the in-repo oracle cannot pass.
    let grid = scipy_cases();
    for s in scenarios() {
        let (_, y, logp, mean) = grid
            .iter()
            .find(|(name, ..)| name == s.name)
            .unwrap_or_else(|| panic!("{} has no scipy grid case", s.name));
        assert_eq!(*y, s.grid, "{}: grid mismatch", s.name);
        let (nll_error, mean_error) = scipy_errors(&s, y, logp, *mean);
        assert!(nll_error < 1e-10, "{}: nll vs scipy {nll_error:e}", s.name);
        assert!(
            mean_error < 1e-10,
            "{}: mean vs scipy {mean_error:e}",
            s.name
        );
    }
}

#[test]
fn every_mixture_normalises_to_one() {
    // Fails under a mass counted twice (a continuous density beside its atom, or a hurdle whose
    // excluded value keeps base mass) and under weights that do not sum to one.
    for s in scenarios() {
        let residual = normalisation_residual(&s);
        assert!(residual < 1e-4, "{}: |total - 1| = {residual:e}", s.name);
    }
}

#[test]
fn ad_derivatives_to_fourth_order_match_the_oracle() {
    // Differentiates with respect to the prediction and to a residual coordinate (a weight logit, a
    // dispersion or a scale). Fails under a weight that is not differentiated through the
    // log-normaliser, or a support branch that drops a derivative.
    let tolerance = [1e-9, 1e-5, 1e-4, 2e-3, 1e-2];
    for s in scenarios() {
        for wrt in [None, Some(s.wrt)] {
            let errors = ad_errors(&s, wrt);
            for (order, (&error, &limit)) in errors.iter().zip(&tolerance).enumerate() {
                assert!(
                    error < limit,
                    "{} wrt {wrt:?}: order {order} error {error:e} exceeds {limit:e}",
                    s.name
                );
            }
        }
    }
}

#[test]
fn a_vanishing_weight_reduces_to_the_base_family() {
    // The zero-inflated Poisson at logit -> -inf is the Poisson; CUB at logit -> -inf is its binomial
    // component. Fails under an inflation that leaks mass when its weight is zero.
    let zip = scenario("zero_inflated_poisson");
    let mut params = zip.params.clone();
    params.insert(pid("logit_zero"), -60.0);
    let base = build_family(
        F::Poisson,
        &BTreeMap::from([(
            "lambda".to_string(),
            ParameterBinding::Prediction {
                link: ParameterLink::Log,
            },
        )]),
    )
    .unwrap();
    for &y in &zip.grid {
        let mixture = nll(&zip, &params, y).unwrap();
        let plain = mantra_model::evaluate_likelihood_expression(
            &base.observed_nll,
            &BTreeMap::new(),
            &BTreeMap::new(),
            zip.prediction,
            Some(y),
            CensoringLimits::NONE,
        )
        .unwrap();
        assert!(
            (mixture - plain).abs() < 1e-9,
            "y = {y}: {mixture} vs {plain}"
        );
    }

    let cub = scenario("cub");
    let mut params = cub.params.clone();
    params.insert(pid("logit_uniform"), -60.0);
    let base = build_family(
        F::ShiftedBinomial,
        &BTreeMap::from([
            ("n".to_string(), ParameterBinding::Constant { value: 4.0 }),
            (
                "theta".to_string(),
                ParameterBinding::Prediction {
                    link: ParameterLink::Logit,
                },
            ),
        ]),
    )
    .unwrap();
    for &y in &cub.grid {
        let mixture = nll(&cub, &params, y).unwrap();
        let plain = mantra_model::evaluate_likelihood_expression(
            &base.observed_nll,
            &BTreeMap::new(),
            &BTreeMap::new(),
            cub.prediction,
            Some(y),
            CensoringLimits::NONE,
        )
        .unwrap();
        assert!(
            (mixture - plain).abs() < 1e-9,
            "y = {y}: {mixture} vs {plain}"
        );
    }
}

#[test]
fn a_hurdle_is_the_zero_inflated_model_with_the_zero_mass_reparametrised() {
    // ZIP(pi, lambda) has P(0) = pi + (1 - pi) e^-lambda and, for y > 0, (1 - pi) Poisson(y). A
    // hurdle whose zero mass is that P(0) is the same distribution. Fails under a hurdle that does
    // not renormalise the truncated Poisson by 1 - e^-lambda.
    let zip = scenario("zero_inflated_poisson");
    let hurdle = scenario("hurdle_poisson");
    let lambda = math::exp(zip.prediction);
    let pi = 1.0 / (1.0 + math::exp(-zip.params[&pid("logit_zero")]));
    let zero_mass = pi + (1.0 - pi) * math::exp(-lambda);
    let mut params = hurdle.params.clone();
    // The hurdle's reference is the truncated Poisson, so the weight logit is ln(P(0) / (1 - P(0))).
    params.insert(pid("logit_zero"), math::ln(zero_mass / (1.0 - zero_mass)));
    let mut hurdle_at_zip_prediction = hurdle;
    hurdle_at_zip_prediction.prediction = zip.prediction;
    for &y in &zip.grid {
        let a = nll(&zip, &zip.params, y).unwrap();
        let b = nll(&hurdle_at_zip_prediction, &params, y).unwrap();
        assert!((a - b).abs() < 1e-9, "y = {y}: {a} vs {b}");
    }
}

#[test]
fn mixing_weights_are_a_softmax_with_the_reference_at_zero() {
    // Three components: the reference has logit = 0, so w = (1, e^logit0, e^logit1) / sum. Fails under a
    // weight that treats the reference as absent or a normaliser that omits it.
    let s = scenario("zero_one_inflated_beta");
    let w = weights(&s, &s.params);
    let (e0, e1) = (s.params[&pid("logit_zero")], s.params[&pid("logit_one")]);
    let total = 1.0 + math::exp(e0) + math::exp(e1);
    let expected = [1.0 / total, math::exp(e0) / total, math::exp(e1) / total];
    for (a, b) in w.iter().zip(expected) {
        assert!((a - b).abs() < 1e-14, "{w:?} vs {expected:?}");
    }
}

#[test]
fn a_weight_that_depends_on_the_prediction_moves_with_it() {
    // Fails under a weight frozen at the reference prediction.
    let s = scenario("inflation_rising_with_prediction");
    let residual = compile(&s, &s.params);
    let ResidualError::Custom(custom) = residual else {
        panic!("a mixture compiles to a custom likelihood")
    };
    let (a, b) = (s.params[&pid("a")], s.params[&pid("b")]);
    for pred in [-1.0, 0.0, 1.0, 2.5] {
        let w = custom.mixed_weights(pred).unwrap();
        let logit = a + b * pred;
        assert!((w[1] - math::exp(logit) / (1.0 + math::exp(logit))).abs() < 1e-14);
    }
}

#[test]
fn samplers_follow_the_mixture_they_are_named_for() {
    // 200k draws through the production simulation path against the oracle. Fails under a sampler
    // that picks components with the wrong weights or draws the atom from the wrong component.
    for s in scenarios() {
        let check = sampler_check(&s, &s.params, 200_000);
        assert!(
            check.statistic < check.limit,
            "{}: {} = {} exceeds {}",
            s.name,
            check.statistic_name,
            check.statistic,
            check.limit
        );
    }
}

#[test]
fn the_sampler_check_rejects_a_sampler_with_swapped_weights() {
    // The negative control: the same statistic, computed on draws from the mixture with each weight
    // logit negated, must fail the limit the correct sampler passes.
    for (name, key) in [
        ("zero_inflated_poisson", "logit_zero"),
        ("cub", "logit_uniform"),
    ] {
        let s = scenario(name);
        let mut wrong = s.params.clone();
        let v = wrong[&pid(key)];
        wrong.insert(pid(key), -v);
        let check = sampler_check(&s, &wrong, 200_000);
        assert!(
            check.statistic > check.limit,
            "{name}: the check accepted draws from the wrong weights ({})",
            check.statistic
        );
    }
}

#[test]
fn the_hurdle_sampler_never_returns_an_excluded_value_from_its_base() {
    // With the atom's weight driven to zero, a hurdle draws only from the truncated Poisson, which
    // has no zeros. Fails under a hurdle that redraws nothing.
    let s = scenario("hurdle_poisson");
    let mut params = s.params.clone();
    params.insert(pid("logit_zero"), -60.0);
    let residual = compile(&s, &params);
    let mut rng = mantra_engine::rng::KeyedRng::new(5, Some("hurdle"), 0, "S", "h");
    for _ in 0..20_000 {
        let y =
            mantra_engine::simulate::sample_observation_noise(&residual, s.prediction, &mut rng)
                .unwrap();
        assert!(y >= 1.0, "a hurdle base drew {y}");
    }
}

#[test]
fn data_outside_every_components_support_is_a_record_error() {
    // A value no component can produce is a domain error, never a finite likelihood or a filtered
    // record; a value only some components cannot produce is fine.
    let zip = scenario("zero_inflated_poisson");
    for y in [-1.0, 0.5, 2.25] {
        assert!(nll(&zip, &zip.params, y).is_err(), "zip accepted y = {y}");
    }
    let cub = scenario("cub");
    for y in [0.0, 6.0, 2.5] {
        assert!(nll(&cub, &cub.params, y).is_err(), "cub accepted y = {y}");
    }
    let lognormal = scenario("zero_inflated_lognormal");
    assert!(
        nll(&lognormal, &lognormal.params, 0.0).is_ok(),
        "the atom at 0 must be legal"
    );
    assert!(nll(&lognormal, &lognormal.params, -0.5).is_err());
}

/// A hurdle's truncated CDF is not implemented (issue #82, stage 8e's documented remaining gap:
/// summing the excluded mass below a threshold is the same shape of work as the family CDFs
/// themselves), so a mixture with a non-empty `exclude` still rejects censoring outright, unlike a
/// pure inflation/CUB mixture -- see `zero_inflated_poisson_censoring_matches_the_weighted_sum_of_component_cdfs`.
#[test]
fn a_censored_record_on_a_hurdle_is_an_explicit_error() {
    let s = scenario("hurdle_poisson");
    let ResidualError::Custom(custom) = compile(&s, &s.params) else {
        panic!("a mixture compiles to a custom likelihood")
    };
    for direction in [
        CensoringDirection::Left,
        CensoringDirection::Right,
        CensoringDirection::Interval,
    ] {
        let error = custom.censored_slot(direction).unwrap_err().to_string();
        assert!(error.contains("mixed_likelihood"), "{error}");
    }
}

/// Issue #82, stage 8e: a mixture's own CDF is the weight-average of its components' CDFs, so a
/// pure inflation mixture (no `exclude`) now supports censoring once every component's own family
/// does. Reference values are `scipy.stats.poisson` combined by hand with the same softmax weights
/// the scenario declares, computed independently of this crate.
#[test]
fn zero_inflated_poisson_censoring_matches_the_weighted_sum_of_component_cdfs() {
    let s = scenario("zero_inflated_poisson");
    let built = build(&s.components).unwrap().built;
    let left = built
        .censored_nll
        .expect("a pure mixture now has a left-censored branch");
    let right = built
        .right_censored_nll
        .expect("a pure mixture now has a right-censored branch");
    let eval = |expression: &mantra_model::Expression, limits: CensoringLimits| {
        mantra_model::evaluate_likelihood_expression(
            expression,
            &BTreeMap::new(),
            &s.params,
            s.prediction,
            None,
            limits,
        )
        .unwrap()
    };
    // w_poisson = 0.6681877721681662, w_zero = 0.33181222783183395 (softmax of logits [0, -0.7]).
    // P(Y<3) = w_poisson * scipy.stats.poisson(3.2).cdf(2) + w_zero * 1.0 = 0.5856592622213439.
    assert!(
        (eval(&left, CensoringLimits::new(Some(3.0), None))
            - (-math::ln(0.585_659_262_221_343_9_f64)))
        .abs()
            < 1e-9
    );
    // P(Y>3) = w_poisson * scipy.stats.poisson(3.2).sf(3) + w_zero * 0.0 = 0.2655914598302395.
    assert!(
        (eval(&right, CensoringLimits::new(None, Some(3.0)))
            - (-math::ln(0.265_591_459_830_239_5_f64)))
        .abs()
            < 1e-9
    );
}

#[test]
fn expected_information_is_the_exact_expected_score_squared() {
    // The Fisher weight of the prediction, E[(d nll / d pred)^2], evaluated by summation or
    // quadrature at run time, against the oracle's own finite-difference score. Fails under a weight
    // that ignores the mixing, one that drops the atom's mass, or a truncated support.
    for s in scenarios() {
        let production = production_fisher_weight(&s);
        let oracle = oracle_expected_score_squared(&s);
        assert!(
            rel(production, oracle) < 1e-6,
            "{}: production {production} vs oracle {oracle}",
            s.name
        );
        let ResidualError::Custom(custom) = compile(&s, &s.params) else {
            panic!("a mixture compiles to a custom likelihood")
        };
        assert_eq!(
            custom.expected_information,
            ExpectedInformationSupport::Enumerated
        );
    }
}

#[test]
fn a_continuous_mixture_beside_real_line_components_declares_itself_unsupported() {
    let normal = MixedComponent::Distribution {
        family: F::Normal,
        parameters: BTreeMap::from([
            (
                "mu".to_string(),
                ParameterBinding::Prediction {
                    link: ParameterLink::Identity,
                },
            ),
            (
                "sigma".to_string(),
                ParameterBinding::Constant { value: 1.0 },
            ),
        ]),
        exclude: vec![],
        weight: None,
    };
    let built = build(&[normal, point(0.0, logit_weight("a"))]).unwrap();
    assert!(matches!(
        built.expected_information(),
        ExpectedInformationSupport::Unsupported(_)
    ));
}

fn poisson(weight: Option<MixedWeight>) -> MixedComponent {
    MixedComponent::Distribution {
        family: F::Poisson,
        parameters: BTreeMap::from([(
            "lambda".to_string(),
            ParameterBinding::Prediction {
                link: ParameterLink::Log,
            },
        )]),
        exclude: vec![],
        weight,
    }
}

fn point(value: f64, weight: Option<MixedWeight>) -> MixedComponent {
    MixedComponent::PointMass { value, weight }
}

fn logit_weight(name: &str) -> Option<MixedWeight> {
    Some(MixedWeight::Residual { id: pid(name) })
}

fn rejected(components: Vec<MixedComponent>) -> String {
    match build(&components) {
        Ok(_) => panic!("the mixture was accepted"),
        Err(error) => error.to_string(),
    }
}

#[test]
fn ill_formed_mixtures_are_rejected_with_a_reason() {
    assert!(rejected(vec![poisson(None)]).contains("at least two"));
    assert!(rejected(vec![poisson(None), point(0.0, None)]).contains("exactly one"));
    assert!(rejected(vec![
        poisson(logit_weight("a")),
        point(0.0, logit_weight("b"))
    ])
    .contains("exactly one"));
    assert!(
        rejected(vec![point(0.0, None), point(1.0, logit_weight("a")),])
            .contains("distribution component")
    );
    assert!(rejected(vec![
        poisson(None),
        point(0.0, logit_weight("a")),
        point(0.0, logit_weight("b")),
    ])
    .contains("point masses sit at"));
    // One residual coordinate feeding two weights would double-count its coordinate.
    assert!(rejected(vec![
        poisson(None),
        point(0.0, logit_weight("a")),
        point(1.0, logit_weight("a")),
    ])
    .contains("more than once"));
}

#[test]
fn hurdles_need_a_discrete_family_and_a_value_it_can_produce() {
    let normal = MixedComponent::Distribution {
        family: F::Normal,
        parameters: BTreeMap::from([
            (
                "mu".to_string(),
                ParameterBinding::Prediction {
                    link: ParameterLink::Identity,
                },
            ),
            (
                "sigma".to_string(),
                ParameterBinding::Constant { value: 1.0 },
            ),
        ]),
        exclude: vec![0.0],
        weight: None,
    };
    assert!(rejected(vec![normal, point(0.0, logit_weight("a"))]).contains("discrete family"));
    let mut negative = poisson(None);
    if let MixedComponent::Distribution { exclude, .. } = &mut negative {
        exclude.push(-1.0);
    }
    assert!(rejected(vec![negative, point(0.0, logit_weight("a"))]).contains("outside the support"));
}

#[test]
fn a_mixture_cannot_mix_a_mass_with_a_density() {
    let lognormal = MixedComponent::Distribution {
        family: F::Lognormal,
        parameters: BTreeMap::from([
            (
                "mu".to_string(),
                ParameterBinding::Prediction {
                    link: ParameterLink::Identity,
                },
            ),
            (
                "sigma".to_string(),
                ParameterBinding::Constant { value: 1.0 },
            ),
        ]),
        exclude: vec![],
        weight: logit_weight("a"),
    };
    assert!(rejected(vec![poisson(None), lognormal]).contains("discrete and continuous"));
}

#[test]
fn a_mixture_serialises_and_round_trips() {
    // The wire form is stable: a tagged `mixed_likelihood` with `kind`-tagged components.
    let s = scenario("inflation_log_prediction");
    let json = serde_json::to_value(likelihood(&s)).unwrap();
    assert_eq!(json["kind"], "mixed_likelihood");
    assert_eq!(json["components"][0]["kind"], "distribution");
    assert_eq!(json["components"][1]["kind"], "point_mass");
    assert_eq!(
        json["components"][1]["weight"]["linear_in_prediction"]["transform"],
        "log"
    );
    let back: mantra_model::ObservationLikelihood = serde_json::from_value(json).unwrap();
    assert_eq!(back, likelihood(&s));
}
