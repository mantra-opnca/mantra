//! Group tiers beside the nested chain of `hierarchy.rs`: a tier of two correlated effects, whose
//! rule is centred by a search that differences its gradient in two dimensions, and tiers that
//! are not nested, which have no integration order.

mod common;

use common::*;
use mantra_aggregation::objective::Problem;
use mantra_model::RuntimePolicy;
use serde_json::{json, Value};

/// The single-tier package with a second site effect on the volume, correlated with the
/// clearance's, and one small arm, so that the integrand over the tier is broad enough for a
/// rule on the prior to converge.
fn two_effect_tier(kind: &str, order: usize) -> Setup {
    let mut package = read("fixtures/one_compartment_iv_bolus_group_only.model.json");
    let model = &mut package["scientific_model"];
    model["random_effects"][1]["effects"] = json!(["KAPPA_SITE", "KAPPA_V"]);
    model["random_effects"][1]["covariance"] = json!([[0.09, 0.02], [0.02, 0.04]]);
    model["individual_parameters"][1]["expression"] = json!({
        "op": "multiply",
        "args": [
            {"op": "fixed", "id": "V"},
            {"op": "exp", "arg": {"op": "random_effect", "id": "KAPPA_V"}}
        ]
    });
    let (_, mut events) = group_chain();
    events["records"][3]["statistics"]["n"] = json!(2.0);
    let mut request = request(gauss_hermite(5));
    request["shared_rule"] = json!({"kind": kind, "order": order});
    Setup::new(
        &compile(&package),
        &events,
        &description(vec![arm_description("A", json!({"kind": "none"}))]),
        &request,
    )
}

#[test]
fn a_two_effect_tiers_centred_rule_is_the_integral_the_prior_rule_converges_to() {
    let at = |kind: &str, order: usize| {
        let setup = two_effect_tier(kind, order);
        let problem = setup.problem();
        assert_eq!(
            &problem.layout.names[4..],
            [
                "ln_factor(KAPPA_SITE)",
                "factor(KAPPA_V,KAPPA_SITE)",
                "ln_factor(KAPPA_V)"
            ]
        );
        let (evaluation, centres) = problem.refresh(&problem.start().unwrap()).unwrap();
        (evaluation.value, centres)
    };
    let (reference, on_prior) = at("prior_centred", 41);
    let (centred, centres) = at("centred", 9);
    let (coarse, _) = at("prior_centred", 9);
    assert!(
        (centred - reference).abs() < 2e-4,
        "{centred} against {reference}"
    );
    assert!(
        (coarse - reference).abs() > 5.0 * (centred - reference).abs(),
        "{coarse} against {reference}"
    );
    // A rule on the prior stores no centre; the centred one's is off the prior mean in both
    // effects, with a scale that carries their correlation.
    assert!(on_prior.roots[0].is_empty());
    assert_eq!(centres.roots[0].len(), 1);
    let centre = centres.roots[0].values().next().unwrap();
    assert_eq!(centre.centre.len(), 2);
    assert!(centre.centre.iter().all(|c| c.abs() > 0.05), "{centre:?}");
    assert!(centre.scale[1][0].abs() > 0.05 && centre.scale[0][1] == 0.0);
    assert!(centre.scale[0][0] < 1.0 && centre.scale[1][1] < 1.0);
}

#[test]
fn tiers_that_are_not_nested_are_refused_by_name() {
    let (nested, events) = group_chain();
    let mut request: Value = request(gauss_hermite(3));
    request["shared_rule"] = json!({"kind": "centred", "order": 3});
    let setup = Setup::new(
        &nested,
        &events,
        &description(vec![arm_description("A", json!({"kind": "none"}))]),
        &request,
    );
    let mut package = read("validation/r_cli_parity/fixtures/group_chain.model.json");
    let site = &mut package["scientific_model"]["random_effects"][1];
    assert_eq!(site["level"]["group"]["parent"], "STUDY");
    site["level"] = json!({"group": {"covariate": "SITE"}});
    let crossed = compile(&package);
    let policy = RuntimePolicy::default();
    let refused = Problem::new(&crossed, &setup.data, &setup.request, &policy, 0, 1)
        .err()
        .expect("two tiers with no parent have no order")
        .to_string();
    assert!(
        refused.contains(
            "mantra aggregate is defined for nested group tiers, one below another; crossed \
             tiers are not supported"
        ),
        "{refused}"
    );
}
