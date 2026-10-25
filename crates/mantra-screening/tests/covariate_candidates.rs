//! Issue #85: how a covariate screen's candidates are resolved against the event document before
//! anything is evaluated. Each declared form of each candidate term becomes one
//! `add_covariate_term` operation or a refusal that names what it refuses; these tests read
//! `candidates::expand` directly on a small synthetic event document, so no fit is needed.

use std::collections::BTreeSet;

use mantra_authoring::{CovariateChart, CovariateTerm, EffectEntry, TransformOperation};
use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_screening::covariate_score::candidates::{expand, Candidate, CovariateFacts};
use mantra_screening::covariate_score::{CandidateSpec, ChartSource, FormSpec, KnotSpec};
use serde_json::{json, Value};

/// Four subjects. `WT` varies (50..80), `CONST` is the same for everyone, `SHIFT` takes negative
/// values, `SEX` carries `F` once and `M` three times (`X` is declared and never carried), `ARM`
/// carries only `A`, `MISS` admits a missing state, and `TV`/`STAGE` are series that change within
/// a subject.
fn population() -> SegmentedPopulation {
    let wt = [50.0, 60.0, 70.0, 80.0];
    let sex = ["F", "M", "M", "M"];
    let shift = [-2.0, -1.0, 1.0, 2.0];
    let mut records: Vec<Value> = Vec::new();
    let mut row = 0usize;
    let mut push = |records: &mut Vec<Value>, mut record: Value| {
        record["source_row"] = json!(row);
        row += 1;
        records.push(record);
    };
    for s in 0..4 {
        let subject = format!("s{s}");
        push(
            &mut records,
            json!({"subject": subject, "time": 0.0, "order": 0, "kind": "dose",
                   "administration": "iv", "amount": 100.0}),
        );
        for (covariate, value) in [
            ("WT", json!(wt[s])),
            ("CONST", json!(70.0)),
            ("SHIFT", json!(shift[s])),
            ("SEX", json!(sex[s])),
            ("ARM", json!("A")),
            ("MISS", json!(wt[s])),
        ] {
            push(
                &mut records,
                json!({"subject": subject, "time": 0.0, "kind": "covariate_value",
                       "covariate": covariate, "value": value}),
            );
        }
        for (time, factor) in [(0.5, 1.0), (5.0, 1.1)] {
            push(
                &mut records,
                json!({"subject": subject, "time": time, "kind": "series_event",
                       "series": "TV", "value": wt[s] * factor}),
            );
            push(
                &mut records,
                json!({"subject": subject, "time": time, "kind": "series_event",
                       "series": "STAGE", "value": if time > 1.0 { "late" } else { "early" }}),
            );
        }
        push(
            &mut records,
            json!({"subject": subject, "time": 1.0, "kind": "observation", "value": 1.0}),
        );
    }
    let numeric = |lower: Option<f64>| match lower {
        Some(lower) => json!({"type": "numeric", "unit": "kg", "lower": lower}),
        None => json!({"type": "numeric", "unit": "1"}),
    };
    let forbidden = json!({"policy": "forbidden"});
    let document = json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "covariates": [
            {"id": "WT", "value": numeric(Some(1.0)), "missingness": forbidden},
            {"id": "CONST", "value": numeric(Some(1.0)), "missingness": forbidden},
            {"id": "SHIFT", "value": numeric(None), "missingness": forbidden},
            {"id": "SEX", "value": {"type": "categorical", "levels": ["F", "M", "X"]},
             "missingness": forbidden},
            {"id": "ARM", "value": {"type": "categorical", "levels": ["A", "B"]},
             "missingness": forbidden},
            {"id": "MISS", "value": numeric(Some(1.0)),
             "missingness": {"policy": "explicit_states", "states": ["NA"]}}
        ],
        "series": [
            {"id": "TV", "value": numeric(Some(1.0)), "missingness": forbidden},
            {"id": "STAGE", "value": {"type": "categorical", "levels": ["early", "late"]},
             "missingness": forbidden}
        ],
        "records": records,
    });
    let loaded = load_event_document(&serde_json::to_vec(&document).unwrap()).unwrap();
    compile_event_document(&loaded.document).unwrap()
}

fn spec(covariate: &str, chart: Option<CovariateChart>, forms: Vec<FormSpec>) -> CandidateSpec {
    CandidateSpec {
        individual_parameter: "CL_i".into(),
        covariate: covariate.into(),
        entry: EffectEntry::Multiplicative,
        chart,
        forms,
    }
}

fn run(specs: &[CandidateSpec], declared: &[&str]) -> Vec<Candidate> {
    let individual: BTreeSet<String> = ["CL_i".to_string(), "V_i".to_string()].into();
    let mut declared_ids = individual.clone();
    declared_ids.extend(declared.iter().map(|s| s.to_string()));
    expand(
        specs,
        &population(),
        &individual,
        &BTreeSet::new(),
        &declared_ids,
    )
}

fn refusal(candidate: &Candidate) -> (&str, &str) {
    let r = candidate
        .refusal
        .as_ref()
        .unwrap_or_else(|| panic!("{} was not refused", candidate.id));
    (r.code.as_str(), r.message.as_str())
}

fn linear(reference: Option<f64>) -> FormSpec {
    FormSpec::Linear { reference }
}

#[test]
fn the_facts_of_a_series_covariate_are_every_value_its_subjects_carry() {
    let population = population();
    let tv = CovariateFacts::of(&population, "TV").unwrap();
    assert!(!tv.time_invariant);
    assert_eq!(tv.values.len(), 4);
    assert_eq!(tv.values["s0"].len(), 2);
    let wt = CovariateFacts::of(&population, "WT").unwrap();
    assert!(wt.time_invariant);
    assert_eq!(wt.values["s3"].len(), 1);
    assert!(CovariateFacts::of(&population, "HEIGHT").is_none());
}

#[test]
fn a_numeric_form_is_refused_where_the_data_cannot_carry_it() {
    let candidates = run(
        &[
            spec("CONST", None, vec![linear(None)]),
            spec("TV", None, vec![linear(None)]),
            spec(
                "SHIFT",
                None,
                vec![FormSpec::FractionalPolynomial {
                    powers: vec![0.5],
                    reference: Some(1.0),
                }],
            ),
            spec(
                "WT",
                None,
                vec![FormSpec::RestrictedCubicSpline {
                    knots: KnotSpec::Values {
                        values: vec![-1.0, 60.0, 70.0],
                    },
                    reference: Some(70.0),
                }],
            ),
            spec(
                "TV",
                None,
                vec![FormSpec::RestrictedCubicSpline {
                    knots: KnotSpec::Quantiles {
                        quantiles: vec![0.1, 0.5, 0.9],
                    },
                    reference: Some(70.0),
                }],
            ),
            spec("MISS", None, vec![linear(Some(70.0))]),
        ],
        &[],
    );
    let codes: Vec<&str> = candidates.iter().map(|c| refusal(c).0).collect();
    assert_eq!(
        codes,
        vec![
            "covariate_constant",
            "default_needs_time_invariant_covariate",
            "covariate_outside_chart_domain",
            "covariate_outside_chart_domain",
            "default_needs_time_invariant_covariate",
            "covariate_admits_missing",
        ]
    );
    let messages: Vec<&str> = candidates.iter().map(|c| refusal(c).1).collect();
    assert!(messages[0].contains("fewer than two distinct values"));
    assert!(messages[1].contains("reference value is not one number per subject"));
    // Two of the four subjects carry a non-positive value a fractional polynomial cannot read.
    assert!(messages[2].contains("positive numbers"), "{}", messages[2]);
    assert_eq!(candidates[2].refusal.as_ref().unwrap().subjects, Some(2));
    assert!(
        messages[3].contains("the knot -1 is outside"),
        "{}",
        messages[3]
    );
    assert!(messages[4].contains("quantile knots need one value per subject"));
    assert!(messages[5].contains("\"NA\""), "{}", messages[5]);
    assert!(candidates.iter().all(|c| c.operation.is_none()));
    assert!(candidates.iter().all(|c| c.coefficients.is_empty()));
}

#[test]
fn a_series_covariate_with_a_declared_reference_is_a_candidate() {
    let candidates = run(&[spec("TV", None, vec![linear(Some(70.0))])], &[]);
    let candidate = &candidates[0];
    assert!(candidate.refusal.is_none(), "{:?}", candidate.refusal);
    assert_eq!(candidate.id, "CL_i~TV:linear-log");
    assert_eq!(
        candidate.form.term,
        Some(CovariateTerm::Linear {
            chart: CovariateChart::Log,
            reference: 70.0
        })
    );
    assert_eq!(
        candidate.form.chart_source,
        Some(ChartSource::DeclaredBounds)
    );
    assert!(!candidate.form.reference_from_data);
}

#[test]
fn contrasts_are_refused_by_name_and_resolve_the_most_frequent_level_by_default() {
    let contrasts = |reference: Option<&str>| FormSpec::TreatmentContrasts {
        reference_level: reference.map(String::from),
    };
    let candidates = run(
        &[
            spec("ARM", None, vec![contrasts(None)]),
            spec("SEX", None, vec![contrasts(Some("X"))]),
            spec("STAGE", None, vec![contrasts(None)]),
            spec("SEX", None, vec![contrasts(None)]),
        ],
        &[],
    );
    assert_eq!(refusal(&candidates[0]).0, "fewer_than_two_observed_levels");
    assert!(refusal(&candidates[0])
        .1
        .contains("carry 1 of the declared levels"));
    assert_eq!(refusal(&candidates[1]).0, "fewer_than_two_observed_levels");
    assert!(refusal(&candidates[1]).1.contains("reference level `X`"));
    assert_eq!(
        refusal(&candidates[2]).0,
        "default_needs_time_invariant_covariate"
    );
    assert!(refusal(&candidates[2])
        .1
        .contains("time-invariant categorical"));

    // `M` is carried by three subjects of four; the undeclared-in-data `X` is dropped.
    let sex = &candidates[3];
    assert!(sex.refusal.is_none(), "{:?}", sex.refusal);
    assert_eq!(
        sex.form.term,
        Some(CovariateTerm::TreatmentContrasts {
            levels: vec!["F".into(), "M".into()],
            reference_level: "M".into(),
        })
    );
    assert!(sex.form.reference_from_data);
    assert_eq!(sex.form.dropped_levels, vec!["X".to_string()]);
    assert_eq!(sex.form.chart_source, None);
    // Two observed levels: one contrast coefficient, named by the candidate's place.
    assert_eq!(sex.coefficients, vec!["SCR4_1".to_string()]);
    // The id records the most frequent level only through the term, never the label.
    assert_eq!(sex.id, "CL_i~SEX:contrasts#4");
}

#[test]
fn a_repeated_candidate_gets_a_distinct_id_and_a_taken_coefficient_id_is_refused() {
    let candidates = run(
        &[
            spec("WT", None, vec![linear(None)]),
            spec("WT", None, vec![linear(None)]),
            spec(
                "WT",
                Some(CovariateChart::Identity),
                vec![FormSpec::RestrictedCubicSpline {
                    knots: KnotSpec::Quantiles {
                        quantiles: vec![0.25, 0.5, 0.75],
                    },
                    reference: None,
                }],
            ),
        ],
        &["SCR1_1"],
    );
    let ids: Vec<&str> = candidates.iter().map(|c| c.id.as_str()).collect();
    assert_eq!(
        ids,
        vec![
            "CL_i~WT:linear-log",
            "CL_i~WT:linear-log#2",
            "CL_i~WT:rcs3-identity"
        ]
    );
    // The first candidate's coefficient is already a model parameter.
    let (code, message) = refusal(&candidates[0]);
    assert_eq!(code, "coefficient_id_collision");
    assert!(message.contains("`SCR1_1`"), "{message}");
    assert!(candidates[0].operation.is_none());
    // The repeat is resolved like the first, under its own coefficient, with the median of the
    // subjects' values (65) as its reference.
    let second = &candidates[1];
    assert_eq!(second.coefficients, vec!["SCR2_1".to_string()]);
    assert!(second.form.reference_from_data);
    assert_eq!(
        second.form.term,
        Some(CovariateTerm::Linear {
            chart: CovariateChart::Log,
            reference: 65.0
        })
    );
    match second.operation.as_ref().unwrap() {
        TransformOperation::AddCovariateTerm { coefficients, .. } => {
            assert_eq!(coefficients.len(), 1);
            assert_eq!(coefficients[0].id, "SCR2_1");
            assert_eq!(coefficients[0].value, 0.0);
        }
        other => panic!("{other:?}"),
    }
    // Quantile knots on the identity chart interpolate the sorted subject values 50..80.
    let spline = &candidates[2];
    assert_eq!(spline.form.chart_source, Some(ChartSource::Requested));
    assert_eq!(
        spline.form.knots_in_covariate_units,
        Some(vec![57.5, 65.0, 72.5])
    );
    // Three knots: the linear function and one cubic.
    assert_eq!(
        spline.coefficients,
        vec!["SCR3_1".to_string(), "SCR3_2".to_string()]
    );
}

/// Attribution reads a form against the spline's efficient score and information: a linear term
/// on the spline's chart is its first function, so its projected statistic is `u_0^2 / I_00`; a
/// form with more functions than the spline is not read; a non-spline "spline" or a series
/// covariate gives no attribution.
#[test]
fn attribution_projects_onto_the_spline_and_reads_only_what_it_can() {
    use mantra_screening::covariate_score::attribution::{attribute, Evaluated};
    use mantra_screening::covariate_score::ProjectionRelation;
    let population = population();
    let facts = CovariateFacts::of(&population, "WT").unwrap();
    let spline_term = CovariateTerm::RestrictedCubicSpline {
        chart: CovariateChart::Log,
        knots: [55.0, 65.0, 75.0].map(mantra_types::math::ln).to_vec(),
        reference: 65.0,
    };
    let u = vec![2.0, 1.0];
    let information = vec![vec![4.0, 1.0], vec![1.0, 3.0]];
    // u' I^-1 u with I^-1 = [[3, -1], [-1, 4]] / 11.
    let spline_statistic = 12.0 / 11.0;
    let spline = Evaluated {
        id: "spline",
        term: &spline_term,
        statistic: Some(spline_statistic),
    };
    let linear_term = CovariateTerm::Linear {
        chart: CovariateChart::Log,
        reference: 65.0,
    };
    let wide_term = CovariateTerm::FractionalPolynomial {
        powers: vec![-1.0, 0.5, 2.0],
        reference: 65.0,
    };
    let forms = [
        Evaluated {
            id: "linear",
            term: &linear_term,
            statistic: Some(0.9),
        },
        Evaluated {
            id: "wide",
            term: &wide_term,
            statistic: None,
        },
    ];
    let record = attribute(
        "CL_i",
        "WT",
        EffectEntry::Multiplicative,
        (&spline, &u, &information),
        &forms,
        &facts,
    )
    .unwrap();
    assert_eq!(record.spline, "spline");
    assert_eq!(record.spline_degrees_of_freedom, 2);
    // The three-function form is wider than the spline: not read.
    assert_eq!(record.forms.len(), 1);
    let linear = &record.forms[0];
    assert_eq!(linear.relation, ProjectionRelation::ExactProjection);
    assert_eq!(linear.projected_statistic, Some(1.0));
    assert_eq!(linear.own_statistic, Some(0.9));
    assert!((linear.residual_statistic.unwrap() - 1.0 / 11.0).abs() < 1e-15);
    assert_eq!(linear.residual_degrees_of_freedom, 1);

    // A term that is not a spline, or a covariate that changes within a subject: no attribution.
    let not_a_spline = Evaluated {
        id: "linear",
        term: &linear_term,
        statistic: Some(0.9),
    };
    assert!(attribute(
        "CL_i",
        "WT",
        EffectEntry::Multiplicative,
        (&not_a_spline, &u[..1], &information[..1]),
        &[],
        &facts,
    )
    .is_none());
    let series = CovariateFacts::of(&population, "TV").unwrap();
    assert!(attribute(
        "CL_i",
        "TV",
        EffectEntry::Multiplicative,
        (&spline, &u, &information),
        &forms,
        &series,
    )
    .is_none());
}
