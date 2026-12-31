//! Issue #318: the candidate dictionary of a covariate structure search
//! (`covariate_search::dictionary`). Each test builds the dictionary over a small synthetic
//! population and reads what it holds: the forms' labels and design columns, every refusal by its
//! code and message, and what the `reference` and `marginalize` missing rules record.

mod covariate_search_common;

use covariate_search_common::{all, categorical, model, numeric, population, subjects};
use mantra_data::{SegmentedPopulation, SeriesValue};
use mantra_screening::covariate_search::dictionary::{
    dictionary, CandidatesRequest, Dictionary, LocationAxis,
};
use mantra_screening::covariate_search::missing::CovariateTransform;
use mantra_types::math;
use serde_json::{json, Value};

const N: usize = 8;
const WT: [f64; N] = [50.0, 60.0, 70.0, 80.0, 90.0, 100.0, 110.0, 120.0];
const AGE: [f64; N] = [20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0];
/// A covariate whose spread is larger than its mean: a Gaussian on its own scale puts
/// quadrature nodes below zero.
const WIDE: [f64; N - 1] = [1.0, 2.0, 5.0, 40.0, 100.0, 200.0, 300.0];

/// `WT` and `AGE` complete; `MISS` is `WT` with subject 2 lacking it; `SEX` lacks subject 7;
/// `WIDE` lacks subject 7; `TV` is a series that changes within each subject.
fn events() -> SegmentedPopulation {
    let mut miss = all(&WT);
    miss[2] = None;
    let mut wide = all(&WIDE);
    wide.push(None);
    population(
        N,
        &[
            numeric("WT", Some(1.0), &all(&WT)),
            numeric("AGE", None, &all(&AGE)),
            numeric("MISS", Some(1.0), &miss),
            categorical(
                "SEX",
                &["F", "M"],
                &[
                    Some("F"),
                    Some("M"),
                    Some("M"),
                    Some("F"),
                    Some("M"),
                    Some("M"),
                    Some("F"),
                    None,
                ],
            ),
            numeric("WIDE", Some(0.5), &wide),
        ],
        &[("TV", &WT)],
    )
}

fn axis(parameter: &str, coordinate: &str, chart: &str) -> LocationAxis {
    LocationAxis {
        individual_parameter: parameter.into(),
        coordinate: coordinate.into(),
        chart: chart.into(),
    }
}

fn log_axes() -> Vec<LocationAxis> {
    vec![axis("CL_i", "log_CL", "log"), axis("V_i", "log_V", "log")]
}

fn group(parameter: &str, covariate: &str, entry: &str, forms: Value) -> Value {
    json!({"individual_parameter": parameter, "covariate": covariate, "entry": entry,
           "forms": forms})
}

fn linear(reference: f64) -> Value {
    json!({"kind": "linear", "reference": reference})
}

fn request(groups: Vec<Value>, forced: &[&str], missing: Value) -> CandidatesRequest {
    serde_json::from_value(json!({"groups": groups, "forced": forced, "missing": missing})).unwrap()
}

fn refuse() -> Value {
    json!({"rule": "refuse"})
}

fn build(axes: &[LocationAxis], request: &CandidatesRequest) -> Dictionary {
    dictionary(axes, &subjects(N), &model(), &events(), request).unwrap()
}

fn refusals(dictionary: &Dictionary) -> Vec<(&str, &str, &str)> {
    dictionary
        .refused
        .iter()
        .map(|r| (r.group.as_str(), r.code.as_str(), r.message.as_str()))
        .collect()
}

fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-12 * (1.0 + b.abs()), "{a} against {b}");
}

/// Each form is labelled by its kind, owns the coefficients the expansion numbered, and carries
/// the term's functions of every subject's value; a structure's location moves the group's axis
/// by `beta f(x_i)` and no other.
#[test]
fn forms_carry_their_labels_columns_and_locations() {
    let axes = vec![axis("CL_i", "log_CL", "log"), axis("V_i", "V", "identity")];
    let forms = json!([
        linear(70.0),
        {"kind": "fractional_polynomial", "powers": [0.5], "reference": 70.0},
        {"kind": "restricted_cubic_spline", "reference": 70.0,
         "knots": {"kind": "values", "values": [55.0, 85.0, 115.0]}},
    ]);
    let built = build(
        &axes,
        &request(
            vec![
                group("CL_i", "WT", "multiplicative", forms),
                group("V_i", "AGE", "additive", json!([linear(40.0)])),
            ],
            &[],
            refuse(),
        ),
    );
    assert!(built.refused.is_empty(), "{:#?}", built.refused);
    assert!(built.missing.is_none() && built.nodes.is_empty());
    let weight = &built.groups[0];
    assert_eq!((weight.id.as_str(), weight.axis), ("CL_i~WT", 0));
    let labels: Vec<&str> = weight.forms.iter().map(|f| f.label.as_str()).collect();
    assert_eq!(labels, ["linear", "fp[0.5]", "rcs3"]);
    let ids: Vec<&[String]> = weight
        .forms
        .iter()
        .map(|f| f.coefficients.as_slice())
        .collect();
    assert_eq!(ids[0], ["SCR1_1"]);
    assert_eq!(ids[1], ["SCR2_1"]);
    assert_eq!(ids[2], ["SCR3_1", "SCR3_2"]);
    for (i, wt) in WT.iter().enumerate() {
        // The log chart's coordinate less the reference's.
        assert_eq!(weight.forms[0].columns[i].len(), 1);
        close(weight.forms[0].columns[i][0], math::ln(wt / 70.0));
        // `(x / reference)^p - 1`.
        close(weight.forms[1].columns[i][0], (wt / 70.0).sqrt() - 1.0);
        // The spline's first function is the linear one; three knots add one more.
        assert_eq!(weight.forms[2].columns[i].len(), 2);
        close(weight.forms[2].columns[i][0], math::ln(wt / 70.0));
    }
    // Every function is zero at the reference (subject 2 weighs 70).
    for form in &weight.forms {
        assert!(form.columns[2].iter().all(|v| v.abs() < 1e-14), "{form:?}");
    }
    assert!(weight.forms[2].columns[7][1].abs() > 1e-3);
    // The additive group sits on the identity axis, its column the value less the reference.
    let age = &built.groups[1];
    assert_eq!((age.id.as_str(), age.axis), ("V_i~AGE", 1));
    assert_eq!(age.forms[0].coefficients, ["SCR4_1"]);
    for (i, a) in AGE.iter().enumerate() {
        close(age.forms[0].columns[i][0], a - 40.0);
    }
    assert_eq!(built.full(), vec![3, 1]);
    assert_eq!(built.label(&[2, 1]), "CL_i~WT:fp[0.5] + V_i~AGE:linear");
    assert_eq!(built.label(&[0, 0]), "base");
    // Subject 4 under the fractional polynomial and the age term.
    let columns = built.columns(&[2, 1]);
    assert_eq!(
        built.coefficient_labels(&columns),
        ["CL_i~WT:SCR2_1", "V_i~AGE:SCR4_1"]
    );
    let z = built.location(&[1.0, 2.0], &columns, &[0.5, 0.1], 4);
    close(z[0], 1.0 + 0.5 * ((90.0_f64 / 70.0).sqrt() - 1.0));
    close(z[1], 2.0 + 0.1 * (60.0 - 40.0));
    // With the age group absent, its axis stays at the anchor.
    let z = built.location(&[1.0, 2.0], &built.columns(&[1, 0]), &[2.0], 0);
    close(z[0], 1.0 + 2.0 * math::ln(50.0 / 70.0));
    assert_eq!(z[1], 2.0);
}

/// A multiplicative effect is additive on a log axis only, an additive one on an identity axis
/// only; the refusal names the entry and the axis coordinate.
#[test]
fn an_entry_that_does_not_move_its_axis_additively_is_refused() {
    let axes = vec![axis("CL_i", "CL", "identity"), axis("V_i", "log_V", "log")];
    let built = build(
        &axes,
        &request(
            vec![
                group("CL_i", "WT", "multiplicative", json!([linear(70.0)])),
                group("V_i", "AGE", "additive", json!([linear(40.0)])),
                group("V_i", "WT", "multiplicative", json!([linear(70.0)])),
            ],
            &[],
            refuse(),
        ),
    );
    assert_eq!(
        refusals(&built),
        [
            (
                "CL_i~WT",
                "entry_does_not_match_axis_chart",
                "a Multiplicative entry does not move the axis coordinate `CL` additively"
            ),
            (
                "V_i~AGE",
                "entry_does_not_match_axis_chart",
                "a Additive entry does not move the axis coordinate `log_V` additively"
            ),
        ]
    );
    assert_eq!(built.groups.len(), 1);
    assert_eq!(built.groups[0].id, "V_i~WT");
    // The accepted group keeps the coefficient the expansion numbered it, third of three.
    assert_eq!(built.groups[0].forms[0].coefficients, ["SCR3_1"]);
}

/// A parameter whose variability a `bounded_variability` declaration owns takes the `chart`
/// entry, whatever its axis' chart is called; any other entry on it, and the `chart` entry on
/// any other parameter, are refused by the expansion.
#[test]
fn a_chart_entry_belongs_to_a_bounded_parameter() {
    let mut bounded = model();
    bounded
        .bounded_variability
        .push(mantra_model::BoundedVariabilityDeclaration {
            id: mantra_model::SemanticId("CL_bounded".into()),
            parameter: mantra_model::SemanticId("CL_i".into()),
            effects: Vec::new(),
            form: mantra_model::BoundedVariabilityForm::Exponential,
            chart_terms: Vec::new(),
        });
    let axes = vec![
        axis("CL_i", "logit_CL", "logit"),
        axis("V_i", "log_V", "log"),
    ];
    let built = dictionary(
        &axes,
        &subjects(N),
        &bounded,
        &events(),
        &request(
            vec![
                group("CL_i", "WT", "chart", json!([linear(70.0)])),
                group("CL_i", "AGE", "multiplicative", json!([linear(40.0)])),
                group("V_i", "WT", "chart", json!([linear(70.0)])),
            ],
            &[],
            refuse(),
        ),
    )
    .unwrap();
    let ids: Vec<&str> = built.groups.iter().map(|g| g.id.as_str()).collect();
    assert_eq!(ids, ["CL_i~WT"]);
    close(
        built.groups[0].forms[0].columns[7][0],
        math::ln(120.0 / 70.0),
    );
    let refused = refusals(&built);
    assert_eq!(refused.len(), 2, "{refused:#?}");
    for (refusal, id, names) in [
        (
            refused[0],
            "CL_i~AGE",
            "`CL_i`'s variability is declared by bounded_variability",
        ),
        (
            refused[1],
            "V_i~WT",
            "`V_i` has no bounded_variability declaration",
        ),
    ] {
        assert_eq!((refusal.0, refusal.1), (id, "entry_does_not_fit_parameter"));
        assert!(refusal.2.contains(names), "{}", refusal.2);
    }
}

/// A group declared twice, on a parameter that is no axis, or reading a series is refused by
/// name and leaves the others in the dictionary; a forced group must be one of those.
#[test]
fn groups_that_cannot_join_are_refused_by_name() {
    let groups = || {
        vec![
            group("CL_i", "WT", "multiplicative", json!([linear(70.0)])),
            group("CL_i", "WT", "multiplicative", json!([linear(80.0)])),
            group("Ka_i", "WT", "multiplicative", json!([linear(70.0)])),
            group("CL_i", "TV", "multiplicative", json!([linear(70.0)])),
            group("CL_i", "NOPE", "multiplicative", json!([linear(70.0)])),
            group("V_i", "WT", "multiplicative", json!([linear(70.0)])),
        ]
    };
    let built = build(&log_axes(), &request(groups(), &["V_i~WT"], refuse()));
    let refused = refusals(&built);
    assert_eq!(refused.len(), 4, "{refused:#?}");
    assert_eq!(
        refused[0],
        (
            "CL_i~WT",
            "group_named_twice",
            "the group is declared twice"
        )
    );
    assert_eq!(
        refused[1],
        (
            "Ka_i~WT",
            "parameter_not_a_bank_axis",
            "`Ka_i` is not the individual parameter of a bank axis"
        )
    );
    assert_eq!(
        refused[2],
        (
            "CL_i~TV",
            "covariate_time_varying",
            "`TV` is a series; a bank's candidate maps read time-invariant values only"
        )
    );
    // The expansion refuses an undeclared covariate before the dictionary looks for it.
    assert_eq!(
        (refused[3].0, refused[3].1),
        ("CL_i~NOPE", "covariate_not_declared")
    );
    assert!(refused[3].2.contains("`NOPE`"), "{}", refused[3].2);
    let ids: Vec<&str> = built.groups.iter().map(|g| g.id.as_str()).collect();
    assert_eq!(ids, ["CL_i~WT", "V_i~WT"]);
    // The first declaration of the group named twice is the one kept (reference 70).
    assert!(built.groups[0].forms[0].columns[2][0].abs() < 1e-14);
    // The forced group is marked, kept by the forced-only structure and required of every other.
    assert_eq!(
        built.groups.iter().map(|g| g.forced).collect::<Vec<_>>(),
        [false, true]
    );
    assert_eq!(built.forced_only(), vec![0, 1]);
    assert!(built.admissible(&[1, 1]) && !built.admissible(&[1, 0]));
    // A forced group that was refused is an error, not a silent drop.
    let error = dictionary(
        &log_axes(),
        &subjects(N),
        &model(),
        &events(),
        &request(groups(), &["Ka_i~WT"], refuse()),
    )
    .unwrap_err()
    .to_string();
    assert!(
        error.contains("the forced group `Ka_i~WT` is not in the dictionary"),
        "{error}"
    );
}

/// Under the refusing rule a covariate one of the fitter's subjects carries no value of is
/// refused with the count of such subjects, for every group that reads it.
#[test]
fn the_refusing_rule_counts_the_subjects_lacking_a_covariate() {
    // The fitter holds two subjects the events carry no record of.
    let mut names = subjects(N);
    names.push("ghost_a".into());
    names.push("ghost_b".into());
    let built = dictionary(
        &log_axes(),
        &names,
        &model(),
        &events(),
        &request(
            vec![
                group("CL_i", "WT", "multiplicative", json!([linear(70.0)])),
                group("V_i", "AGE", "multiplicative", json!([linear(40.0)])),
            ],
            &[],
            refuse(),
        ),
    )
    .unwrap();
    assert!(built.groups.is_empty());
    assert_eq!(
        refusals(&built),
        [
            (
                "CL_i~WT",
                "covariate_missing",
                "2 subject(s) carry no value of `WT`"
            ),
            (
                "V_i~AGE",
                "covariate_missing",
                "2 subject(s) carry no value of `AGE`"
            ),
        ]
    );
    assert!(built.missing.is_none());
}

/// The `reference` rule imputes the reference every form of the covariate shares: a number for
/// numeric forms, the reference level for contrasts. The imputed subject's columns are zero, the
/// record names the value and counts the subjects, and the group lists who was imputed.
#[test]
fn the_reference_rule_imputes_the_shared_reference_and_records_it() {
    let built = build(
        &log_axes(),
        &request(
            vec![
                group(
                    "CL_i",
                    "MISS",
                    "multiplicative",
                    json!([{"kind": "fractional_polynomial", "powers": [1.0], "reference": 70.0}]),
                ),
                group("V_i", "MISS", "multiplicative", json!([linear(70.0)])),
                group(
                    "V_i",
                    "SEX",
                    "multiplicative",
                    json!([{"kind": "treatment_contrasts", "reference_level": "M"}]),
                ),
            ],
            &[],
            json!({"rule": "reference"}),
        ),
    );
    assert!(built.refused.is_empty(), "{:#?}", built.refused);
    let record = built.missing.as_ref().unwrap();
    assert_eq!(record.rule, "reference");
    assert!(record.model.is_none());
    let imputed: Vec<(&str, &SeriesValue, usize)> = record
        .imputed
        .iter()
        .map(|e| (e.covariate.as_str(), &e.value, e.subjects))
        .collect();
    assert_eq!(
        imputed,
        [
            ("MISS", &SeriesValue::Number(70.0), 1),
            ("SEX", &SeriesValue::Level("M".into()), 1),
        ]
    );
    // Subject 2 lacks MISS: zero in both groups, and a neighbour is not.
    for g in 0..2 {
        assert_eq!(built.groups[g].missing, [2]);
        assert_eq!(built.groups[g].forms[0].columns[2], [0.0]);
        assert!(!built.observed(g, 2) && built.observed(g, 3));
    }
    close(built.groups[0].forms[0].columns[3][0], 80.0 / 70.0 - 1.0);
    close(
        built.groups[1].forms[0].columns[3][0],
        math::ln(80.0 / 70.0),
    );
    // Subject 7 lacks SEX: the reference level's column, zero; an `F` subject's is one.
    let sex = &built.groups[2];
    assert_eq!(sex.forms[0].label, "contrasts");
    assert_eq!(sex.missing, [7]);
    assert_eq!(sex.forms[0].columns[7], [0.0]);
    assert_eq!(sex.forms[0].columns[0], [1.0]);
    assert_eq!(sex.forms[0].columns[1], [0.0]);
    // No node: an imputation is a value.
    assert!(built.nodes.is_empty());
    assert_eq!(
        built.nodes_for(&built.columns(&[1, 1, 1]), 2),
        [(1.0, None)]
    );
}

/// Forms that share no reference leave nothing to impute: the group is refused naming the
/// declaration that would settle it, and the record imputes nothing for that covariate.
#[test]
fn the_reference_rule_refuses_forms_that_share_no_reference() {
    let built = build(
        &log_axes(),
        &request(
            vec![
                group(
                    "CL_i",
                    "MISS",
                    "multiplicative",
                    json!([
                        linear(60.0),
                        {"kind": "fractional_polynomial", "powers": [0.5], "reference": 80.0}
                    ]),
                ),
                group("V_i", "WT", "multiplicative", json!([linear(70.0)])),
            ],
            &[],
            json!({"rule": "reference"}),
        ),
    );
    assert_eq!(
        refusals(&built),
        [(
            "CL_i~MISS",
            "covariate_reference_ambiguous",
            "1 subject(s) carry no value of `MISS` and its forms share no reference to impute; \
             declare `missing.values.MISS`"
        )]
    );
    let record = built.missing.as_ref().unwrap();
    assert_eq!(record.rule, "reference");
    assert!(record.imputed.is_empty());
    // The complete covariate's group is untouched by the rule.
    assert_eq!(built.groups.len(), 1);
    assert!(built.groups[0].missing.is_empty());
}

/// A declared value is what the lacking subject takes, whatever the forms' references; one that
/// lies outside a form's domain refuses the group with the count of such values over its forms.
#[test]
fn the_reference_rule_takes_a_declared_value_and_refuses_one_outside_the_domain() {
    let forms = || {
        json!([
            linear(60.0),
            {"kind": "restricted_cubic_spline", "reference": 80.0,
             "knots": {"kind": "values", "values": [55.0, 85.0, 115.0]}}
        ])
    };
    let groups = || vec![group("CL_i", "MISS", "multiplicative", forms())];
    let built = build(
        &log_axes(),
        &request(
            groups(),
            &[],
            json!({"rule": "reference", "values": {"MISS": 35.0}}),
        ),
    );
    assert!(built.refused.is_empty(), "{:#?}", built.refused);
    let record = built.missing.as_ref().unwrap();
    assert_eq!(record.imputed.len(), 1);
    assert_eq!(record.imputed[0].value, SeriesValue::Number(35.0));
    assert_eq!(record.imputed[0].subjects, 1);
    close(
        built.groups[0].forms[0].columns[2][0],
        math::ln(35.0 / 60.0),
    );
    close(
        built.groups[0].forms[1].columns[2][0],
        math::ln(35.0 / 80.0),
    );
    // A negative value has no log chart coordinate: one value outside per form.
    let built = build(
        &log_axes(),
        &request(
            groups(),
            &[],
            json!({"rule": "reference", "values": {"MISS": -5.0}}),
        ),
    );
    assert!(built.groups.is_empty());
    assert_eq!(
        refusals(&built),
        [(
            "CL_i~MISS",
            "covariate_out_of_domain",
            "1 subject(s) have a value of `MISS` outside a form's domain"
        )]
    );
}

/// The marginalizing rule does nothing where no subject lacks a covariate of the groups, and its
/// own refusals (an invalid rule, a transform on a covariate that is not continuous) are errors
/// of the request.
#[test]
fn the_marginalizing_rule_is_idle_on_complete_covariates_and_refuses_a_bad_request() {
    let complete = build(
        &log_axes(),
        &request(
            vec![group("CL_i", "WT", "multiplicative", json!([linear(70.0)]))],
            &[],
            json!({"rule": "marginalize"}),
        ),
    );
    assert!(complete.refused.is_empty());
    assert!(complete.missing.is_none() && complete.nodes.is_empty());
    assert!(complete.groups[0].forms[0].node_columns.is_empty());
    close(
        complete.groups[0].forms[0].columns[0][0],
        math::ln(50.0 / 70.0),
    );
    let contrasts = || {
        vec![group(
            "V_i",
            "SEX",
            "multiplicative",
            json!([{"kind": "treatment_contrasts", "reference_level": "M"}]),
        )]
    };
    let error = |missing: Value| {
        dictionary(
            &log_axes(),
            &subjects(N),
            &model(),
            &events(),
            &request(contrasts(), &[], missing),
        )
        .unwrap_err()
        .to_string()
    };
    let transform = error(json!({"rule": "marginalize", "transforms": {"SEX": "log"}}));
    assert!(
        transform
            .contains("a transform is declared for `SEX`, which is not a continuous covariate"),
        "{transform}"
    );
    let nodes = error(json!({"rule": "marginalize", "nodes_per_dimension": 0}));
    assert!(nodes.contains("at least one node per dimension"), "{nodes}");
}

/// A subject lacking a covariate gets nodes; a form is evaluated at each. On the covariate's own
/// scale the Gaussian reaches below zero, where the log chart has no coordinate: the group is
/// refused with the count of such nodes. On the log scale every node is inside, the form keeps
/// each node's functions and their weighted mean, and the subject's locations are read per node.
#[test]
fn the_marginalizing_rule_evaluates_forms_at_the_nodes_or_refuses_nodes_outside_the_domain() {
    let groups = || {
        vec![group(
            "CL_i",
            "WIDE",
            "multiplicative",
            json!([linear(40.0)]),
        )]
    };
    let identity = build(
        &log_axes(),
        &request(groups(), &[], json!({"rule": "marginalize"})),
    );
    let nodes = &identity.nodes[&7];
    assert_eq!(nodes.len(), 5);
    let below = nodes
        .iter()
        .filter(|node| matches!(&node.values["WIDE"], SeriesValue::Number(x) if *x <= 0.0))
        .count();
    assert!(below >= 1, "{nodes:#?}");
    assert!(identity.groups.is_empty());
    assert_eq!(
        refusals(&identity),
        [(
            "CL_i~WIDE",
            "covariate_node_out_of_domain",
            format!(
                "{below} quadrature node value(s) of `WIDE` lie outside a form's domain; declare \
                 a transform that keeps them inside"
            )
            .as_str()
        )]
    );
    assert_eq!(identity.missing.as_ref().unwrap().rule, "marginalize");

    let log = build(
        &log_axes(),
        &request(
            groups(),
            &[],
            json!({"rule": "marginalize", "transforms": {"WIDE": "log"}}),
        ),
    );
    assert!(log.refused.is_empty(), "{:#?}", log.refused);
    let record = log.missing.as_ref().unwrap();
    assert!(record.imputed.is_empty());
    let fitted = record.model.as_ref().unwrap();
    assert_eq!(fitted.continuous, ["WIDE"]);
    assert_eq!(fitted.transforms, [CovariateTransform::Log]);
    assert_eq!((fitted.subjects_marginalized, fitted.nodes), (1, 5));
    // The one covariate's model is the observed logs' mean and (divisor n) variance.
    let logs: Vec<f64> = WIDE.iter().map(|x| math::ln(*x)).collect();
    let mean = logs.iter().sum::<f64>() / logs.len() as f64;
    let variance = logs.iter().map(|l| (l - mean).powi(2)).sum::<f64>() / logs.len() as f64;
    assert!((fitted.mean[0] - mean).abs() < 1e-9);
    assert!((fitted.covariance[0][0] - variance).abs() < 1e-8);

    let group = &log.groups[0];
    assert_eq!(group.missing, [7]);
    let form = &group.forms[0];
    assert_eq!(form.node_columns.keys().copied().collect::<Vec<_>>(), [7]);
    let nodes = &log.nodes[&7];
    let at_nodes = &form.node_columns[&7];
    assert_eq!((nodes.len(), at_nodes.len()), (5, 5));
    let mut weight = 0.0;
    let mut average = 0.0;
    for (node, functions) in nodes.iter().zip(at_nodes) {
        let SeriesValue::Number(x) = node.values["WIDE"] else {
            panic!("a numeric covariate's node is a number")
        };
        close(functions[0], math::ln(x / 40.0));
        weight += node.weight;
        average += node.weight * functions[0];
    }
    close(weight, 1.0);
    // The subject's column is the node-weighted mean, here the model's mean less the reference.
    close(form.columns[7][0], average);
    assert!((average - (mean - math::ln(40.0))).abs() < 1e-9);
    // Its term is averaged over the nodes; an observed subject's is one point.
    let columns = log.columns(&[1]);
    let per_node = log.nodes_for(&columns, 7);
    assert_eq!(per_node.len(), 5);
    for (q, (w, node)) in per_node.iter().enumerate() {
        assert_eq!(*node, Some(q));
        assert_eq!(*w, nodes[q].weight);
        assert_eq!(log.value(&columns[0], 7, *node), at_nodes[q][0]);
    }
    assert_eq!(log.value(&columns[0], 7, None), form.columns[7][0]);
    assert_eq!(log.nodes_for(&columns, 0), [(1.0, None)]);
    // A structure without the group reads none of the lacking covariate: one point.
    assert_eq!(log.nodes_for(&log.columns(&[0]), 7), [(1.0, None)]);
    let locations = log.locations(&[3.0, 4.0], &columns, &[0.5], 7);
    assert_eq!(locations.len(), 5);
    for (q, (w, node, z)) in locations.iter().enumerate() {
        assert_eq!((*w, *node), (nodes[q].weight, Some(q)));
        close(z[0], 3.0 + 0.5 * at_nodes[q][0]);
        assert_eq!(z[1], 4.0);
    }
    // A node of an observed subject is its own value.
    assert_eq!(log.value(&columns[0], 0, Some(3)), form.columns[0][0]);
    close(form.columns[0][0], math::ln(1.0 / 40.0));
}

/// A form of another vocabulary (a sparse-library term) carries neither a covariate term nor an
/// operation, and asking for either names the form instead of writing an empty effect.
#[test]
fn a_form_that_is_no_covariate_term_is_refused_by_its_label() {
    let built = build(
        &log_axes(),
        &request(
            vec![group("CL_i", "WT", "multiplicative", json!([linear(70.0)]))],
            &[],
            refuse(),
        ),
    );
    let mut form = built.groups[0].forms[0].clone();
    assert!(form.covariate_term().is_ok() && form.covariate_operation().is_ok());
    (form.label, form.term, form.operation) = ("sin(WT)".into(), None, None);
    for error in [
        form.covariate_term().unwrap_err().to_string(),
        form.covariate_operation().unwrap_err().to_string(),
    ] {
        assert!(
            error.contains("`sin(WT)` is a library term, not a covariate term"),
            "{error}"
        );
    }
}
