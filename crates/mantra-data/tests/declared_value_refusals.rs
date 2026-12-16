//! What a declaration of per-subject values, and a record against it, is refused for, by name
//! (issues #52, #60 and #206). Missingness is never inferred from how a value is coded: a value
//! is a declared level or number, or an explicit declared missing state, and absence, a second
//! source of truth or an undeclared state is an error saying which.

use mantra_data::declared_values::{
    CovariateDeclaration, DeclaredValueType, DoseTagDeclaration, DoseTagValue, EventDeclarations,
    MissingnessDeclaration, SeriesDeclaration, SeriesValue, SummaryStatisticDeclaration,
    SummaryStatisticValue,
};
use std::collections::BTreeMap;

fn message<T: std::fmt::Debug>(result: mantra_types::Result<T>) -> String {
    result.expect_err("expected a refusal").to_string()
}

fn numeric(unit: &str, lower: Option<f64>, upper: Option<f64>) -> DeclaredValueType {
    DeclaredValueType::Numeric {
        unit: unit.into(),
        lower,
        upper,
    }
}

fn categorical(levels: &[&str]) -> DeclaredValueType {
    DeclaredValueType::Categorical {
        levels: levels.iter().map(|l| (*l).to_string()).collect(),
    }
}

fn states(names: &[&str]) -> MissingnessDeclaration {
    MissingnessDeclaration::ExplicitStates {
        states: names.iter().map(|s| (*s).to_string()).collect(),
    }
}

fn series(
    id: &str,
    value: DeclaredValueType,
    missingness: MissingnessDeclaration,
) -> SeriesDeclaration {
    SeriesDeclaration {
        id: id.into(),
        value,
        missingness,
    }
}

fn covariate(
    id: &str,
    value: DeclaredValueType,
    missingness: MissingnessDeclaration,
) -> CovariateDeclaration {
    CovariateDeclaration {
        id: id.into(),
        value,
        missingness,
    }
}

fn with_series(declaration: SeriesDeclaration) -> EventDeclarations {
    EventDeclarations {
        series: vec![declaration],
        ..Default::default()
    }
}

fn with_covariate(declaration: CovariateDeclaration) -> EventDeclarations {
    EventDeclarations {
        covariates: vec![declaration],
        ..Default::default()
    }
}

#[test]
fn a_declaration_is_refused_for_each_rule_it_breaks() {
    let cases: Vec<(EventDeclarations, &str)> = vec![
        (
            with_series(series("", DeclaredValueType::Marker, MissingnessDeclaration::Forbidden)),
            "series id '' must be nonempty and unique",
        ),
        (
            EventDeclarations {
                series: vec![
                    series("s", DeclaredValueType::Marker, MissingnessDeclaration::Forbidden),
                    series("s", DeclaredValueType::Marker, MissingnessDeclaration::Forbidden),
                ],
                ..Default::default()
            },
            "series id 's' must be nonempty and unique",
        ),
        (
            with_series(series("s", DeclaredValueType::Marker, states(&["NA"]))),
            "series 's' is a marker series and carries no value, so its missingness must be forbidden",
        ),
        (
            with_series(series("s", categorical(&[]), MissingnessDeclaration::Forbidden)),
            "series 's' levels cannot be empty",
        ),
        (
            with_series(series("s", categorical(&["A", " "]), MissingnessDeclaration::Forbidden)),
            "series 's' levels cannot contain an empty label",
        ),
        (
            with_series(series("s", categorical(&["A", "A"]), MissingnessDeclaration::Forbidden)),
            "series 's' levels contain duplicate label 'A'",
        ),
        (
            with_series(series("s", categorical(&["A", "B"]), states(&["B"]))),
            "series 's' missing state 'B' collides with a declared level",
        ),
        (
            with_series(series("s", numeric(" ", None, None), MissingnessDeclaration::Forbidden)),
            "series 's' numeric unit cannot be empty",
        ),
        (
            with_series(series("s", numeric("mg", Some(f64::NAN), None), MissingnessDeclaration::Forbidden)),
            "series 's' numeric bounds must be finite",
        ),
        (
            with_series(series("s", numeric("mg", Some(5.0), Some(5.0)), MissingnessDeclaration::Forbidden)),
            "series 's' numeric lower bound must be below its upper bound",
        ),
        (
            with_series(series("s", numeric("mg", None, None), states(&[]))),
            "series 's' missing states cannot be empty",
        ),
        (
            EventDeclarations {
                dose_tags: vec![DoseTagDeclaration {
                    id: "".into(),
                    levels: vec!["A".into()],
                    missingness: MissingnessDeclaration::Forbidden,
                }],
                ..Default::default()
            },
            "dose tag id '' must be nonempty and unique",
        ),
        (
            EventDeclarations {
                dose_tags: vec![DoseTagDeclaration {
                    id: "FORM".into(),
                    levels: vec!["TABLET".into()],
                    missingness: states(&["TABLET"]),
                }],
                ..Default::default()
            },
            "dose tag 'FORM' missing state 'TABLET' collides with a declared level",
        ),
        (
            EventDeclarations {
                summary_statistics: vec![
                    SummaryStatisticDeclaration {
                        id: "n".into(),
                        value: numeric("1", None, None),
                        missingness: MissingnessDeclaration::Forbidden,
                    },
                    SummaryStatisticDeclaration {
                        id: "n".into(),
                        value: numeric("1", None, None),
                        missingness: MissingnessDeclaration::Forbidden,
                    },
                ],
                ..Default::default()
            },
            "summary statistic id 'n' must be nonempty and unique",
        ),
        (
            with_covariate(covariate("", categorical(&["A"]), MissingnessDeclaration::Forbidden)),
            "covariate id '' must be nonempty and unique",
        ),
        (
            with_covariate(covariate("sex", categorical(&["M", "F"]), states(&["F"]))),
            "covariate 'sex' missing state 'F' collides with a declared level",
        ),
        (
            with_covariate(covariate("sex", categorical(&["M", "F"]), states(&["M"]))),
            "covariate 'sex' missing state 'M' collides with a declared level",
        ),
    ];
    for (declarations, expected) in cases {
        let error = message(declarations.validate());
        assert!(
            error.starts_with("validation error: ") && error.contains(expected),
            "`{error}` lacks `{expected}`"
        );
    }
}

#[test]
fn a_covariate_record_is_a_level_a_number_in_bounds_or_a_declared_missing_state() {
    let weight = with_covariate(covariate(
        "WT",
        numeric("kg", Some(1.0), Some(400.0)),
        states(&["UNKNOWN"]),
    ));
    let sex = with_covariate(covariate(
        "SEX",
        categorical(&["M", "F"]),
        MissingnessDeclaration::Forbidden,
    ));
    let number = |x: f64| SeriesValue::Number(x);
    let level = |l: &str| SeriesValue::Level(l.into());

    weight
        .validate_covariate_record("WT", Some(&number(70.0)), None)
        .unwrap();
    weight
        .validate_covariate_record("WT", None, Some("UNKNOWN"))
        .unwrap();
    sex.validate_covariate_record("SEX", Some(&level("F")), None)
        .unwrap();

    assert_eq!(
        message(weight.validate_covariate_record("AGE", Some(&number(3.0)), None)),
        "validation error: covariate value references undeclared covariate 'AGE'"
    );
    assert_eq!(
        message(weight.validate_covariate_record("WT", Some(&number(70.0)), Some("UNKNOWN"))),
        "validation error: covariate 'WT' value cannot carry both a value and a missing state"
    );
    assert_eq!(
        message(weight.validate_covariate_record("WT", None, None)),
        "validation error: covariate 'WT' value requires a value or an explicit declared missing state"
    );
    assert_eq!(
        message(weight.validate_covariate_record("WT", None, Some("LOST"))),
        "validation error: covariate 'WT' value has undeclared missing state 'LOST'"
    );
    assert_eq!(
        message(weight.validate_covariate_record("WT", Some(&number(f64::NAN)), None)),
        "validation error: covariate 'WT' value must be finite"
    );
    assert_eq!(
        message(weight.validate_covariate_record("WT", Some(&number(500.0)), None)),
        "validation error: covariate 'WT' value 500 lies outside its declared bounds"
    );
    assert_eq!(
        message(weight.validate_covariate_record("WT", Some(&number(0.5)), None)),
        "validation error: covariate 'WT' value 0.5 lies outside its declared bounds"
    );
    assert_eq!(
        message(weight.validate_covariate_record("WT", Some(&level("heavy")), None)),
        "validation error: covariate 'WT' value is numeric and requires a number"
    );
    assert_eq!(
        message(sex.validate_covariate_record("SEX", Some(&level("X")), None)),
        "validation error: covariate 'SEX' value has undeclared level 'X'"
    );
    assert_eq!(
        message(sex.validate_covariate_record("SEX", Some(&number(1.0)), None)),
        "validation error: covariate 'SEX' value is categorical and requires a string level"
    );
    // A forbidden missingness admits no state at all.
    assert_eq!(
        message(sex.validate_covariate_record("SEX", None, Some("UNKNOWN"))),
        "validation error: covariate 'SEX' value has undeclared missing state 'UNKNOWN'"
    );
}

#[test]
fn a_series_record_is_checked_against_its_declared_type() {
    let number = |x: f64| SeriesValue::Number(x);
    let level = |l: &str| SeriesValue::Level(l.into());
    let marker = with_series(series(
        "DOSEPING",
        DeclaredValueType::Marker,
        MissingnessDeclaration::Forbidden,
    ));
    let conc = with_series(series(
        "CONC",
        numeric("mg/L", Some(0.0), None),
        states(&["BLQ"]),
    ));
    let stage = with_series(series(
        "STAGE",
        categorical(&["I", "II"]),
        MissingnessDeclaration::Forbidden,
    ));

    marker
        .validate_series_record("DOSEPING", None, None)
        .unwrap();
    conc.validate_series_record("CONC", Some(&number(1.5)), None)
        .unwrap();
    conc.validate_series_record("CONC", None, Some("BLQ"))
        .unwrap();
    stage
        .validate_series_record("STAGE", Some(&level("II")), None)
        .unwrap();

    assert_eq!(
        message(marker.validate_series_record("OTHER", None, None)),
        "validation error: series event references undeclared series 'OTHER'"
    );
    assert_eq!(
        message(conc.validate_series_record("CONC", Some(&number(1.0)), Some("BLQ"))),
        "validation error: series 'CONC' event cannot carry both a value and a missing state"
    );
    assert_eq!(
        message(marker.validate_series_record("DOSEPING", Some(&number(1.0)), None)),
        "validation error: series 'DOSEPING' event is a marker and cannot carry a value or missing state"
    );
    assert_eq!(
        message(marker.validate_series_record("DOSEPING", None, Some("NA"))),
        "validation error: series 'DOSEPING' event is a marker and cannot carry a value or missing state"
    );
    assert_eq!(
        message(conc.validate_series_record("CONC", None, None)),
        "validation error: series 'CONC' event requires a value or an explicit declared missing state"
    );
    assert_eq!(
        message(conc.validate_series_record("CONC", None, Some("LOST"))),
        "validation error: series 'CONC' event has undeclared missing state 'LOST'"
    );
    assert_eq!(
        message(conc.validate_series_record("CONC", Some(&number(f64::INFINITY)), None)),
        "validation error: series 'CONC' event numeric value must be finite"
    );
    assert_eq!(
        message(conc.validate_series_record("CONC", Some(&number(-1.0)), None)),
        "validation error: series 'CONC' event value -1 lies outside its declared bounds"
    );
    assert_eq!(
        message(conc.validate_series_record("CONC", Some(&level("high")), None)),
        "validation error: series 'CONC' event is numeric and requires a number"
    );
    assert_eq!(
        message(stage.validate_series_record("STAGE", Some(&level("III")), None)),
        "validation error: series 'STAGE' event has undeclared level 'III'"
    );
    assert_eq!(
        message(stage.validate_series_record("STAGE", Some(&number(2.0)), None)),
        "validation error: series 'STAGE' event is categorical and requires a string level"
    );
}

#[test]
fn a_dose_carries_exactly_the_declared_tags_each_a_level_or_a_declared_missing_state() {
    let declarations = EventDeclarations {
        dose_tags: vec![DoseTagDeclaration {
            id: "FORM".into(),
            levels: vec!["TABLET".into(), "SOLUTION".into()],
            missingness: states(&["UNSPECIFIED"]),
        }],
        ..Default::default()
    };
    let tags = |entries: &[(&str, DoseTagValue)]| -> BTreeMap<String, DoseTagValue> {
        entries
            .iter()
            .map(|(k, v)| ((*k).to_string(), v.clone()))
            .collect()
    };
    let level = |l: &str| DoseTagValue::Level(l.into());
    let missing = |m: &str| DoseTagValue::Missing { missing: m.into() };
    declarations
        .validate_dose_tags(&tags(&[("FORM", level("TABLET"))]))
        .unwrap();
    declarations
        .validate_dose_tags(&tags(&[("FORM", missing("UNSPECIFIED"))]))
        .unwrap();
    assert_eq!(
        message(declarations.validate_dose_tags(&tags(&[("ROUTE", level("ORAL"))]))),
        "validation error: dose carries undeclared tag 'ROUTE'"
    );
    assert!(message(declarations.validate_dose_tags(&tags(&[])))
        .starts_with("validation error: dose lacks declared tag 'FORM'"));
    assert_eq!(
        message(declarations.validate_dose_tags(&tags(&[("FORM", level("PATCH"))]))),
        "validation error: dose tag 'FORM' has undeclared level 'PATCH'"
    );
    assert_eq!(
        message(declarations.validate_dose_tags(&tags(&[("FORM", missing("LOST"))]))),
        "validation error: dose tag 'FORM' has undeclared missing state 'LOST'"
    );
    // The grouping key keeps a missing state apart from a level of the same spelling.
    assert_eq!(level("A").key(), "level:A");
    assert_eq!(missing("A").key(), "missing:A");
    assert_ne!(level("A").key(), missing("A").key());
}

#[test]
fn an_aggregate_record_carries_exactly_the_declared_statistics_in_bounds_or_declared_missing() {
    let declarations = EventDeclarations {
        summary_statistics: vec![
            SummaryStatisticDeclaration {
                id: "n".into(),
                value: numeric("1", Some(1.0), None),
                missingness: MissingnessDeclaration::Forbidden,
            },
            SummaryStatisticDeclaration {
                id: "sd".into(),
                value: numeric("mg/L", Some(0.0), Some(100.0)),
                missingness: states(&["NOT_REPORTED"]),
            },
        ],
        ..Default::default()
    };
    let stats =
        |entries: &[(&str, SummaryStatisticValue)]| -> BTreeMap<String, SummaryStatisticValue> {
            entries
                .iter()
                .map(|(k, v)| ((*k).to_string(), v.clone()))
                .collect()
        };
    let number = SummaryStatisticValue::Number;
    let missing = |m: &str| SummaryStatisticValue::Missing { missing: m.into() };
    declarations
        .validate_summary_statistics(&stats(&[
            ("n", number(30.0)),
            ("sd", missing("NOT_REPORTED")),
        ]))
        .unwrap();
    assert_eq!(number(3.5).number(), Some(3.5));
    assert_eq!(missing("NOT_REPORTED").number(), None);

    assert_eq!(
        message(declarations.validate_summary_statistics(&stats(&[
            ("n", number(30.0)),
            ("sd", number(1.0)),
            ("se", number(1.0))
        ]))),
        "validation error: aggregate observation carries undeclared summary statistic 'se'"
    );
    assert!(
        message(declarations.validate_summary_statistics(&stats(&[("n", number(30.0))])))
            .starts_with(
                "validation error: aggregate observation lacks declared summary statistic 'sd'"
            )
    );
    assert_eq!(
        message(
            declarations.validate_summary_statistics(&stats(&[
                ("n", number(30.0)),
                ("sd", missing("LOST"))
            ]))
        ),
        "validation error: summary statistic 'sd' has undeclared missing state 'LOST'"
    );
    assert_eq!(
        message(
            declarations.validate_summary_statistics(&stats(&[
                ("n", number(f64::NAN)),
                ("sd", number(1.0))
            ]))
        ),
        "validation error: summary statistic 'n' value must be finite"
    );
    assert_eq!(
        message(
            declarations
                .validate_summary_statistics(&stats(&[("n", number(0.0)), ("sd", number(1.0))]))
        ),
        "validation error: summary statistic 'n' value 0 lies outside its declared bounds"
    );
    assert_eq!(
        message(
            declarations
                .validate_summary_statistics(&stats(&[("n", number(30.0)), ("sd", number(101.0))]))
        ),
        "validation error: summary statistic 'sd' value 101 lies outside its declared bounds"
    );
}

#[test]
fn a_covariate_is_resolved_by_exactly_one_record_per_subject() {
    let declarations = with_covariate(covariate(
        "WT",
        numeric("kg", None, None),
        MissingnessDeclaration::Forbidden,
    ));
    let counts = |n: usize| BTreeMap::from([("WT".to_string(), n)]);
    declarations
        .validate_covariates_resolved_once("s1", &counts(1))
        .unwrap();
    assert!(
        message(declarations.validate_covariates_resolved_once("s1", &counts(0)))
            .starts_with("validation error: subject s1 has no value for declared covariate 'WT'")
    );
    assert!(
        message(declarations.validate_covariates_resolved_once("s1", &BTreeMap::new()))
            .contains("has no value for declared covariate 'WT'")
    );
    assert!(
        message(declarations.validate_covariates_resolved_once("s1", &counts(2))).starts_with(
            "validation error: subject s1 carries 2 values for declared covariate 'WT'"
        )
    );
}

/// Issues #187, #206 and #212: a dose tag's missing state may not be one of its levels; a summary
/// statistic and a covariate measured with error are numbers, so a marker or categorical one is
/// refused with its reason; a time-invariant covariate is never a marker; and a measured
/// covariate's id is never also a series, covariate or summary-statistic id. Each refusal names
/// the declaration and the rule, so a validation that accepted any of these, or refused it under
/// another rule's words, fails here.
#[test]
fn a_value_declaration_of_the_wrong_kind_or_a_reused_id_is_refused_by_its_rule() {
    use mantra_data::declared_values::MeasuredCovariateDeclaration;
    let statistic = |id: &str, value: DeclaredValueType| SummaryStatisticDeclaration {
        id: id.into(),
        value,
        missingness: MissingnessDeclaration::Forbidden,
    };
    let measured = |id: &str, value: DeclaredValueType| MeasuredCovariateDeclaration {
        id: id.into(),
        value,
        missingness: MissingnessDeclaration::Forbidden,
    };
    let cases: Vec<(EventDeclarations, &str)> = vec![
        (
            EventDeclarations {
                dose_tags: vec![DoseTagDeclaration {
                    id: "formulation".into(),
                    levels: vec!["tablet".into(), "NA".into()],
                    missingness: states(&["NA"]),
                }],
                ..Default::default()
            },
            "dose tag 'formulation' missing state 'NA' collides with a declared level",
        ),
        (
            EventDeclarations {
                summary_statistics: vec![statistic("n", categorical(&["small", "large"]))],
                ..Default::default()
            },
            "summary statistic 'n' must be numeric: a summary statistic is read as a number",
        ),
        (
            EventDeclarations {
                summary_statistics: vec![statistic("n", DeclaredValueType::Marker)],
                ..Default::default()
            },
            "summary statistic 'n' must be numeric",
        ),
        (
            with_covariate(covariate(
                "SMOKER",
                DeclaredValueType::Marker,
                MissingnessDeclaration::Forbidden,
            )),
            "covariate 'SMOKER' must be numeric or categorical: a marker covariate carries no value",
        ),
        (
            EventDeclarations {
                covariates: vec![covariate(
                    "WT",
                    numeric("kg", Some(0.0), None),
                    MissingnessDeclaration::Forbidden,
                )],
                measured_covariates: vec![measured("WT", numeric("kg", Some(0.0), None))],
                ..Default::default()
            },
            "measured covariate 'WT' is also declared as a series, covariate or summary statistic",
        ),
        (
            EventDeclarations {
                measured_covariates: vec![measured("GENOTYPE", categorical(&["AA", "AB"]))],
                ..Default::default()
            },
            "measured covariate 'GENOTYPE' must be numeric: its measurement model is Gaussian",
        ),
        (
            EventDeclarations {
                measured_covariates: vec![measured("ALB", numeric("g/L", Some(0.0), None))],
                ..Default::default()
            },
            "",
        ),
    ];
    for (declarations, expected) in cases {
        if expected.is_empty() {
            // A numeric measured covariate under its own id is accepted.
            declarations.validate().unwrap();
            continue;
        }
        let error = message(declarations.validate());
        assert!(
            error.starts_with("validation error: ") && error.contains(expected),
            "`{error}` lacks `{expected}`"
        );
    }
}

/// Issue #329: a record's declared value is a finite number inside its declared bounds or a
/// declared missing state. A non-finite number is refused as such, never compared with the bounds
/// (a NaN passes every comparison), and a number inside them is accepted. Fails under a check that
/// tests only the bounds.
#[test]
fn a_record_value_must_be_a_finite_number_inside_its_bounds() {
    use mantra_data::declared_values::{RecordValue, RecordValueDeclaration};
    let declarations = EventDeclarations {
        record_values: vec![RecordValueDeclaration {
            id: "SD".into(),
            value: numeric("mg/L", Some(0.0), Some(10.0)),
            missingness: states(&["not_reported"]),
            endpoints: Vec::new(),
        }],
        ..Default::default()
    };
    declarations.validate().unwrap();
    let record = |value: RecordValue| BTreeMap::from([("SD".to_string(), value)]);
    for value in [f64::NAN, f64::INFINITY] {
        let error =
            message(declarations.validate_record_values(None, &record(RecordValue::Number(value))));
        assert!(
            error.contains("record value 'SD' value must be finite"),
            "{value}: {error}"
        );
    }
    declarations
        .validate_record_values(None, &record(RecordValue::Number(2.5)))
        .unwrap();
    declarations
        .validate_record_values(
            None,
            &record(RecordValue::Missing {
                missing: "not_reported".into(),
            }),
        )
        .unwrap();
}
