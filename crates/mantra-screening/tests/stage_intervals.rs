//! The parameter intervals a screening records for extension equivalence, read from an
//! occasion-aware fit's uncertainty report (the committed `validation/iov_uncertainty` round
//! trip): every parameter in the report's order, the subject (Omega) and occasion (Pi) variances
//! classed as random-effect variances, and the natural-scale estimate and standard deviation as
//! the report states them.

use mantra_fit::OccasionParameterUncertaintyReport;
use mantra_screening::stages::objective::{occasion_intervals, ParameterIntervalKind};
use serde_json::Value;

fn root(path: &str) -> String {
    format!("{}/../../{path}", env!("CARGO_MANIFEST_DIR"))
}

#[test]
fn an_occasion_report_gives_every_parameter_its_interval_and_class() {
    let bytes = std::fs::read(root(
        "validation/iov_uncertainty/reports/occasion_uncertainty_round_trip.json",
    ))
    .unwrap();
    let report: OccasionParameterUncertaintyReport = serde_json::from_slice(&bytes).unwrap();
    let intervals = occasion_intervals(&report);

    // The same file read as plain JSON, independently of the report's types.
    let raw: Value = serde_json::from_slice(&bytes).unwrap();
    let summaries = raw["parameter_summaries"].as_array().unwrap();
    assert_eq!(intervals.len(), summaries.len());
    for (interval, summary) in intervals.iter().zip(summaries) {
        assert_eq!(
            interval.parameter,
            summary["descriptor"]["parameter"].as_str().unwrap()
        );
        let expected = match summary["descriptor"]["kind"].as_str().unwrap() {
            "fixed_real" => ParameterIntervalKind::Coefficient,
            "omega_variance" | "pi_variance" => ParameterIntervalKind::RandomEffectVariance,
            _ => ParameterIntervalKind::Other,
        };
        assert_eq!(interval.kind, expected, "{}", interval.parameter);
        assert_eq!(
            interval.estimate,
            summary["natural"]["estimate"].as_f64(),
            "{}",
            interval.parameter
        );
        assert_eq!(
            interval.standard_deviation,
            summary["natural"]["standard_deviation"].as_f64(),
            "{}",
            interval.parameter
        );
    }
    let kinds: Vec<(&str, ParameterIntervalKind)> = intervals
        .iter()
        .map(|i| (i.parameter.as_str(), i.kind))
        .collect();
    assert_eq!(
        kinds,
        vec![
            ("CL", ParameterIntervalKind::Other),
            ("V", ParameterIntervalKind::Other),
            (
                "omega_variance[ETA_CL]",
                ParameterIntervalKind::RandomEffectVariance
            ),
            (
                "pi_variance[KAPPA_CL]",
                ParameterIntervalKind::RandomEffectVariance
            ),
            ("SIGMA_ADD", ParameterIntervalKind::Other),
        ]
    );
}
