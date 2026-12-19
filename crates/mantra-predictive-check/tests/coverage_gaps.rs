//! Refusals and edges of the predictive checks no other test of this crate reaches (issue #432):
//! PRED refused on a plan with a population mixture, a FREM block or model-triggered events, or
//! asked of a record the population does not have; the multinomial logit's and the quantile
//! regression's refusals; and the incidence counts' wire rule.

mod support;

use mantra_model::RuntimePolicy;
use mantra_predictive_check::binless::{quantile_spline, weighted_quantile};
use mantra_predictive_check::incidence::OutcomeCounts;
use mantra_predictive_check::multinomial_spline::{fit, CubicBasis};
use mantra_predictive_check::records::{observed_records, with_population_predictions};
use std::collections::BTreeMap;
use support::{fitted, observed, population};

/// The refusal names what the plan has; PRED is never formed with that part of the model at an
/// arbitrary value (docs/vpc.md, "What the check reads, and what it refuses").
#[test]
fn pred_is_refused_by_name_on_a_mixture_a_frem_block_or_model_events() {
    let policy = RuntimePolicy::default();
    let population = population(support::EVENTS);
    let cases: [(&[u8], &str); 3] = [
        (
            include_bytes!(
                "../../../validation/population_mixture/fixtures/two_class_recovery.model.json"
            ),
            "this plan has a population mixture, so its reference is declared: \
             `reference_prediction` `mixture_class`",
        ),
        (
            include_bytes!("../../../fixtures/frem/one_compartment_oral_frem.model.json"),
            "this plan has a FREM covariate block, so its reference is declared: none is built",
        ),
        (
            include_bytes!("../../../validation/model_events/fixtures/rescue.model.json"),
            "this plan has `model_events` rules (PRED would have to follow the doses they \
             generate), so its reference is declared: `reference_prediction` \
             `typical_with_model_events`",
        ),
    ];
    for (model, phrase) in cases {
        let model = fitted(model);
        let error =
            with_population_predictions(&model.plan, &population, &policy, &mut []).unwrap_err();
        assert!(error.contains(phrase), "{phrase}: {error}");
        assert!(
            error.starts_with("a prediction- or reference-corrected check reads the population"),
            "{error}"
        );
    }
}

/// A record the population does not hold has no PRED, and is refused by its subject, row and
/// endpoint rather than given one.
#[test]
fn a_record_with_no_population_prediction_is_refused_by_its_identity() {
    let model = fitted(support::CONTINUOUS);
    let population = population(support::EVENTS);
    let mut records = observed_records(&model.plan, &population).unwrap();
    let endpoint = records[0].endpoint.clone();
    records.push(observed("ghost", 99, &endpoint, 1.0, 2.0));
    let error = with_population_predictions(
        &model.plan,
        &population,
        &RuntimePolicy::default(),
        &mut records,
    )
    .unwrap_err();
    assert_eq!(
        error,
        format!("no population prediction of subject ghost row 99 (endpoint {endpoint})")
    );
}

#[test]
fn the_multinomial_logit_refuses_a_short_basis_no_records_and_a_singular_hessian() {
    assert_eq!(
        CubicBasis::new(0.0, 1.0, 3).unwrap_err(),
        "a cubic P-spline needs at least four coefficients"
    );
    let basis = CubicBasis::new(0.0, 10.0, 6).unwrap();
    assert_eq!(
        fit(&basis, &[], &[], 3, 1.0, false).unwrap_err(),
        "no record to fit"
    );
    // Every record at one x: the data inform one direction of the penalty's null space (the
    // straight lines in x), so no penalty makes the Hessian positive definite.
    let xs = [5.0; 6];
    let categories = [0, 1, 0, 1, 1, 0];
    let error = fit(&basis, &xs, &categories, 2, 1.0, false).unwrap_err();
    assert_eq!(
        error,
        "the penalized Hessian is not positive definite: the records separate the categories \
         along a direction the penalty leaves free"
    );
}

#[test]
fn the_quantile_estimators_have_no_value_without_records() {
    assert_eq!(weighted_quantile(&[], 0.5), None);
    // Weights that sum to zero are no records either.
    assert_eq!(weighted_quantile(&[(1.0, 0.0), (2.0, 0.0)], 0.5), None);
    // And with weight the type 5 analogue: two equal weights put the median between them.
    assert_eq!(weighted_quantile(&[(1.0, 1.0), (3.0, 1.0)], 0.5), Some(2.0));
    assert_eq!(
        quantile_spline(&[], &[], 0.5, 1.0).unwrap_err(),
        "a quantile regression needs records"
    );
}

/// The failure and follow-up counts are written only where they are not zero, and read back to
/// the same counts.
#[test]
fn incidence_counts_write_absent_and_follow_up_only_where_they_are_not_zero() {
    let zero = OutcomeCounts {
        subjects: 4,
        events: vec![2, 1],
        censored: 1,
        ..Default::default()
    };
    let written = serde_json::to_value(&zero).unwrap();
    assert_eq!(
        written,
        serde_json::json!({"subjects": 4, "events": [2, 1], "censored": 1, "prevalent": 0})
    );
    let counted = OutcomeCounts {
        absent: 2,
        follow_up_ended: 3,
        indeterminate: BTreeMap::from([("censored_visit".to_string(), 1)]),
        ..zero
    };
    let written = serde_json::to_value(&counted).unwrap();
    assert_eq!(written["absent"], 2);
    assert_eq!(written["follow_up_ended"], 3);
    assert_eq!(written["indeterminate"]["censored_visit"], 1);
    let back: OutcomeCounts = serde_json::from_value(written).unwrap();
    assert_eq!(back, counted);
}
