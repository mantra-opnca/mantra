//! Issue #366: what a score test says of the virtual subjects its Laplace expected information's
//! conditional-Hessian audit flagged.
//!
//! The model is linear-Gaussian, `y(t) = 10 + (R exp(B (C - 70)) + eta) t + eps`, so a subject's
//! prior-whitened conditional Hessian is `1 + omega^2 sum_t t^2 / sigma^2` whatever was drawn: a
//! threshold between two subjects' values flags every draw of the subjects below it and none of the
//! others, and the counts are known in closed form.
//!
//! - Under `FlaggedDraws::Counted` the evaluation carries `flagged_information`, equal to
//!   `FlaggedInformation::of` the information the same request computes; under a threshold that
//!   flags none it is absent.
//! - Under the default `FlaggedDraws::Fail` a flagged draw is a failed draw and the score test has
//!   no information: refused, naming the count and the first failures.

use mantra_data::{load_event_document, SegmentedPopulation};
use mantra_information::laplace_expected::{
    laplace_expected_information_with_rule, FlaggedDraws, LaplaceDraws, LaplaceInformationForm,
};
use mantra_information::score_test::{
    score_test, FlaggedInformation, ScoreInformationForm, ScoreTestEvaluation, ScoreTestPartition,
};
use mantra_model::{load_model_package, ExecutableModelPlan, MarginalApproximation, RuntimePolicy};
use serde_json::{json, Value};

const DOSE: f64 = 10.0;
const SIGMA: f64 = 0.7;
const OMEGA2: f64 = 0.25;
const VIRTUAL_SUBJECTS: usize = 4;

/// `(subject, covariate, [(time, value)])`.
type Subject = (&'static str, f64, Vec<(f64, f64)>);

fn subjects() -> Vec<Subject> {
    vec![
        (
            "s1",
            52.0,
            vec![(1.0, 11.266), (2.0, 13.437), (4.0, 17.529)],
        ),
        (
            "s2",
            61.0,
            vec![(1.0, 11.667), (3.0, 14.496), (5.0, 17.188)],
        ),
        (
            "s3",
            70.0,
            vec![(0.5, 10.278), (2.0, 12.213), (6.0, 16.037)],
        ),
        (
            "s4",
            83.0,
            vec![(1.0, 12.307), (2.5, 12.163), (4.0, 13.011)],
        ),
        (
            "s5",
            95.0,
            vec![(1.5, 11.084), (3.0, 12.176), (5.0, 16.309)],
        ),
        ("s6", 66.0, vec![(2.0, 12.776), (4.0, 17.398)]),
    ]
}

/// A subject's prior-whitened conditional Hessian, `1 + omega^2 sum t^2 / sigma^2`.
fn whitened_hessian(observations: &[(f64, f64)]) -> f64 {
    1.0 + OMEGA2 * observations.iter().map(|(t, _)| t * t).sum::<f64>() / (SIGMA * SIGMA)
}

fn plan() -> ExecutableModelPlan {
    let document = json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "score-flagged-linear-gaussian",
            "parameters": [
                {"id": "R", "value": 1.5, "unit": {"symbol": "1"}, "domain": "real", "role": "structural"},
                {"id": "B", "value": 0.0, "unit": {"symbol": "1"}, "domain": "real", "role": "structural"},
                {"id": "SIG", "value": SIGMA, "unit": {"symbol": "1"}, "domain": "positive", "role": "residual"}
            ],
            "random_effects": [{"id": "IIV", "effects": ["ETA"], "covariance": [[OMEGA2]]}],
            "individual_parameters": [
                {"id": "r_i", "unit": {"symbol": "1"}, "expression": {"op": "add", "args": [
                    {"op": "multiply", "args": [
                        {"op": "fixed", "id": "R"},
                        {"op": "exp", "arg": {"op": "multiply", "args": [
                            {"op": "fixed", "id": "B"},
                            {"op": "subtract", "left": {"op": "covariate", "id": "C"},
                             "right": {"op": "constant", "value": 70.0}}]}}]},
                    {"op": "random_effect", "id": "ETA"}]}}
            ],
            "components": [{
                "kind": "generic_ode", "id": "PK", "compartments": ["Central"],
                "derivatives": [{"op": "individual", "id": "r_i"}],
                "dosing": {"mode": "direct", "dose_compartment": "Central"}
            }],
            "endpoints": [{"id": "DV", "component": "PK", "prediction": {"compartment": {"id": "Central"}},
                "likelihood": {"kind": "additive_normal", "sigma_add": "SIG"}}]
        },
        "data_bindings": [], "capability_requirements": [], "extensions": {}
    });
    let plan = load_model_package(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap();
    mantra_engine::covariates::bind_series_backed_covariates(plan, &population().declarations)
        .unwrap()
}

fn population() -> SegmentedPopulation {
    let mut records: Vec<Value> = Vec::new();
    let mut row = 0;
    for (subject, covariate, observations) in subjects() {
        records.push(
            json!({"subject": subject, "time": 0.0, "source_row": row, "kind": "dose",
            "administration": "iv", "amount": DOSE}),
        );
        row += 1;
        records.push(json!({"subject": subject, "time": 0.0, "source_row": row,
            "kind": "covariate_value", "covariate": "C", "value": covariate}));
        row += 1;
        for (time, value) in observations {
            records.push(json!({"subject": subject, "time": time, "source_row": row,
                "kind": "observation", "value": value}));
            row += 1;
        }
    }
    let document = json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "covariates": [{"id": "C", "value": {"type": "numeric", "unit": "kg", "lower": 1.0},
            "missingness": {"policy": "forbidden"}}],
        "records": records
    });
    let loaded = load_event_document(&serde_json::to_vec(&document).unwrap()).unwrap();
    mantra_data::compile_event_document(&loaded.document).unwrap()
}

fn policy() -> RuntimePolicy {
    RuntimePolicy {
        eta_tolerance: 1e-12,
        eta_max_iterations: 400,
        ..RuntimePolicy::default()
    }
}

fn draws() -> LaplaceDraws {
    LaplaceDraws {
        virtual_subjects: VIRTUAL_SUBJECTS,
        seed: 366,
        run_id: None,
    }
}

const FORM: LaplaceInformationForm = LaplaceInformationForm::ScoreOuterProduct;

fn evaluate(
    conditional_hessian_flag_below: f64,
    flagged_draws: FlaggedDraws,
) -> mantra_types::Result<ScoreTestEvaluation> {
    score_test(
        &plan(),
        &population(),
        &policy(),
        &ScoreTestPartition::tested(vec!["B".into()]),
        &ScoreInformationForm::LaplaceExpected {
            form: FORM,
            draws: draws(),
            conditional_hessian_flag_below,
            flagged_draws,
        },
        &MarginalApproximation::LaplaceContinuous,
        None,
    )
}

/// A threshold strictly between two subjects' whitened Hessians, with the subjects below it.
fn splitting_threshold() -> (f64, Vec<&'static str>) {
    let mut values: Vec<(f64, &'static str)> = subjects()
        .iter()
        .map(|(subject, _, observations)| (whitened_hessian(observations), *subject))
        .collect();
    values.sort_by(|a, b| a.0.total_cmp(&b.0));
    // The three smallest are flagged; the gap to the fourth is of order one.
    let threshold = 0.5 * (values[2].0 + values[3].0);
    assert!(values[3].0 - values[2].0 > 0.5, "{values:?}");
    let mut below: Vec<&'static str> = values[..3].iter().map(|(_, subject)| *subject).collect();
    below.sort();
    (threshold, below)
}

#[test]
fn a_counted_rule_reports_the_flagged_virtual_subjects_the_information_kept() {
    let (threshold, below) = splitting_threshold();
    let counted = FlaggedDraws::Counted {
        max_information_share: 0.05,
    };
    let evaluation = evaluate(threshold, counted).unwrap();
    let flagged = evaluation
        .flagged_information
        .clone()
        .expect("flagged virtual subjects are reported");
    // The declared rule and threshold, and every virtual subject drawn.
    assert_eq!(flagged.flagged_draws, counted);
    assert_eq!(flagged.conditional_hessian_flag_below, threshold);
    assert_eq!(
        flagged.virtual_subjects,
        subjects().len() * VIRTUAL_SUBJECTS
    );
    // Every draw of a subject below the threshold, and no other: in template and draw order.
    let expected: Vec<(String, usize)> = subjects()
        .iter()
        .filter(|(subject, _, _)| below.contains(subject))
        .flat_map(|(subject, _, _)| (0..VIRTUAL_SUBJECTS).map(|r| (subject.to_string(), r)))
        .collect();
    assert_eq!(expected.len(), 3 * VIRTUAL_SUBJECTS);
    let listed: Vec<(String, usize)> = flagged
        .flagged
        .iter()
        .map(|f| (f.subject.0.clone(), f.draw))
        .collect();
    assert_eq!(listed, expected);
    assert!(flagged
        .flagged
        .iter()
        .all(|f| f.status == "nearly_singular_conditional_hessian"));
    // Half the subjects' draws supply far more than 5% of the information in some direction.
    let share = flagged.information_share.expect("a share with a total");
    assert!(share > 0.05 && share <= 1.0 + 1e-12, "{share}");
    assert_eq!(flagged.unqualified_because.len(), 1);
    assert!(
        flagged.unqualified_because[0].contains(&format!(
            "{} of {} virtual subjects flagged",
            expected.len(),
            subjects().len() * VIRTUAL_SUBJECTS
        )),
        "{:?}",
        flagged.unqualified_because
    );
    // It is the record of the information the same request computes.
    let information = laplace_expected_information_with_rule(
        &plan(),
        &population(),
        &draws(),
        threshold,
        counted,
        &policy(),
        FORM,
    )
    .unwrap();
    assert!(information.failures.is_empty());
    let smallest = information.smallest_prior_whitened_eigenvalue.unwrap();
    let exact = subjects()
        .iter()
        .map(|(_, _, observations)| whitened_hessian(observations))
        .fold(f64::INFINITY, f64::min);
    assert!(
        (smallest - exact).abs() <= 1e-8 * exact,
        "{smallest} {exact}"
    );
    assert_eq!(flagged, FlaggedInformation::of(&information));
    // A flagged draw is kept: the statistic is the unaudited one's.
    let unaudited = evaluate(0.0, counted).unwrap();
    assert!(unaudited.flagged_information.is_none());
    let (kept, plain) = (
        evaluation.result.unwrap().statistic.unwrap(),
        unaudited.result.unwrap().statistic.unwrap(),
    );
    assert!(kept.is_finite() && kept > 0.0);
    assert!((kept - plain).abs() <= 1e-8 * plain.abs(), "{kept} {plain}");
}

#[test]
fn a_bound_the_share_meets_leaves_the_record_qualified_and_no_flag_leaves_none() {
    let (threshold, _) = splitting_threshold();
    // A bound just under one: the flagged half cannot supply all of the information.
    let loose = FlaggedDraws::Counted {
        max_information_share: 0.999_999,
    };
    let flagged = evaluate(threshold, loose)
        .unwrap()
        .flagged_information
        .expect("flagged virtual subjects are reported");
    assert_eq!(flagged.flagged.len(), 3 * VIRTUAL_SUBJECTS);
    assert!(flagged.information_share.unwrap() < 0.999_999);
    assert!(flagged.unqualified_because.is_empty());
    // Below every subject's whitened Hessian (the smallest is above 1) nothing is flagged, under
    // either rule, and the record is absent.
    for rule in [loose, FlaggedDraws::Fail] {
        let evaluation = evaluate(0.9, rule).unwrap();
        assert!(evaluation.flagged_information.is_none());
        assert!(evaluation.result.unwrap().statistic.unwrap().is_finite());
    }
}

#[test]
fn under_the_default_rule_a_flagged_draw_leaves_no_information_and_is_named() {
    let (threshold, below) = splitting_threshold();
    let error = evaluate(threshold, FlaggedDraws::Fail)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains(&format!(
            "score_test: the Laplace expected information has no total: {} of its virtual \
             subjects failed: ",
            3 * VIRTUAL_SUBJECTS
        )),
        "{error}"
    );
    // The first three failures, in template and draw order, each with its status and detail.
    let first = subjects()
        .iter()
        .map(|(subject, _, _)| *subject)
        .find(|subject| below.contains(subject))
        .unwrap();
    let named = error.split("failed: ").nth(1).unwrap();
    let entries: Vec<&str> = named.split("; ").collect();
    assert_eq!(entries.len(), 3, "{error}");
    for (draw, entry) in entries.iter().enumerate() {
        assert!(
            entry.starts_with(&format!(
                "subject {first} draw {draw}: nearly_singular_conditional_hessian ("
            )) && entry.ends_with(')'),
            "{entry}"
        );
    }
    // Every draw flagged: every virtual subject is a failure.
    let error = evaluate(1e9, FlaggedDraws::Fail).unwrap_err().to_string();
    assert!(
        error.contains(&format!(
            "has no total: {} of its virtual subjects failed: subject s1 draw 0: ",
            subjects().len() * VIRTUAL_SUBJECTS
        )),
        "{error}"
    );
}
