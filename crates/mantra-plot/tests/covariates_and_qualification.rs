//! A baseline covariate is read as the event document records it, each subject's own value, and
//! an undeclared one is refused by name; an uncertainty report's qualification becomes an
//! interval's with every reason it is not qualified named.

use mantra_fit::metric_spectrum::MetricOutcome;
use mantra_fit::uncertainty::UncertaintyQualification;
use mantra_plot::random_effects::{baseline_covariate, CovariateValue};
use mantra_plot::uncertainty::qualification_of;
use mantra_plot::Qualification;
use serde_json::json;
use std::path::Path;

fn events(path: &str) -> mantra_data::CanonicalEventDocument {
    let bytes = std::fs::read(
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join(path),
    )
    .unwrap();
    mantra_data::load_event_document(&bytes).unwrap().document
}

#[test]
fn a_numeric_baseline_covariate_is_each_subjects_recorded_value_in_its_unit() {
    let document = events("validation/basic/fixtures/simple_covariate.events.json");
    let wt = baseline_covariate(&document, "WT").unwrap();
    assert_eq!(wt.id, "WT");
    assert_eq!(wt.unit.as_deref(), Some("kg"));
    assert!(wt.levels.is_none());
    for (subject, value) in [("light", 50.0), ("medium", 70.0), ("heavy", 100.0)] {
        assert_eq!(
            wt.values.get(subject),
            Some(&CovariateValue::Number(value)),
            "{subject}"
        );
    }
    assert_eq!(
        baseline_covariate(&document, "AGE").unwrap_err(),
        "the events declare no covariate `AGE` (declared: WT)"
    );
}

#[test]
fn a_categorical_baseline_covariate_keeps_its_declared_levels() {
    let document = events("fixtures/one_compartment_iv_bolus_group_iov.events.json");
    let site = baseline_covariate(&document, "SITE").unwrap();
    assert_eq!(
        site.levels.as_deref(),
        Some(&["S0".to_string(), "S1".to_string()][..])
    );
    assert!(site.unit.is_none());
    assert_eq!(site.values.len(), 4);
    assert_eq!(
        site.values.get("g0s0"),
        Some(&CovariateValue::Level("S0".into()))
    );
    assert_eq!(
        site.values.get("g1s0"),
        Some(&CovariateValue::Level("S1".into()))
    );
    let none = events("fixtures/one_compartment_oral.events.json");
    assert_eq!(
        baseline_covariate(&none, "WT").unwrap_err(),
        "the events declare no covariate `WT` (declared: none)"
    );
}

fn qualification() -> serde_json::Value {
    json!({
        "qualified": true,
        "fit": {"converged": true, "total_subjects": 8, "evaluated_subjects": 8,
                "failed_subjects": 0, "all_subjects_evaluated": true, "no_subject_failures": true,
                "no_boundary_diagnostics": true, "failures": [], "boundary_diagnostics": []},
        "metric": "positive_definite", "draws": null, "d_ofv": null
    })
}

fn reason(value: serde_json::Value) -> String {
    let q: UncertaintyQualification = serde_json::from_value(value).unwrap();
    match qualification_of(&q) {
        Qualification::Unqualified { reason } => reason,
        other => panic!("{other:?}"),
    }
}

#[test]
fn every_reason_a_report_is_not_qualified_is_named() {
    let q: UncertaintyQualification = serde_json::from_value(qualification()).unwrap();
    assert_eq!(qualification_of(&q), Qualification::Qualified);

    let mut bare = qualification();
    bare["qualified"] = json!(false);
    assert_eq!(reason(bare.clone()), "the report is not qualified");

    let mut all = bare;
    all["metric"] = json!("regularized_rank_deficient");
    all["fit"]["converged"] = json!(false);
    all["fit"]["failed_subjects"] = json!(2);
    all["fit"]["boundary_diagnostics"] = json!(["omega near zero", "sigma at bound"]);
    all["draws"] = json!({"failure_fraction": 0.25, "maximum_failure_fraction": 0.1,
                          "failure_fraction_adequate": false});
    all["d_ofv"] = json!({"degrees_of_freedom": 4, "empirical_cdf_direction": "below",
                          "evaluated_draws": 100,
                          "maximum_chi_square_cdf_excess_over_empirical": 0.3,
                          "one_sided_dkw_allowance": 0.1, "cdf_adequate": false,
                          "below_fitted_objective": 3});
    assert_eq!(
        reason(all.clone()),
        "metric rank deficient, covariance set by the ridge; the fit did not converge; 2 subjects failed; 2 boundary diagnostics; 25% of draws failed; the dOFV distribution is not chi-square"
    );
    for (outcome, word) in [
        (
            MetricOutcome::RegularizedIndefinite,
            "metric indefinite, covariance set by the ridge",
        ),
        (
            MetricOutcome::RegularizedIllConditioned,
            "metric ill-conditioned, covariance set by the ridge",
        ),
        (
            MetricOutcome::RegularizedIndeterminate,
            "metric indeterminate, covariance set by the ridge",
        ),
    ] {
        let mut one = qualification();
        one["qualified"] = json!(false);
        one["metric"] = serde_json::to_value(outcome).unwrap();
        assert_eq!(reason(one), word);
    }
    // Adequate draws and dOFV add nothing.
    let mut fine = qualification();
    fine["qualified"] = json!(false);
    fine["draws"] = json!({"failure_fraction": 0.01, "maximum_failure_fraction": 0.1,
                           "failure_fraction_adequate": true});
    fine["d_ofv"] = all["d_ofv"].clone();
    fine["d_ofv"]["cdf_adequate"] = json!(true);
    assert_eq!(reason(fine), "the report is not qualified");
}
