//! The events of a virtual population from a declared request (issue #470,
//! `docs/virtual-population-events.md`): each source's law against its closed form, the realised
//! correlation, draws that move with nothing but their own key, whole subjects resampled, and
//! every question a request leaves open refused by name.

use mantra_data::{CanonicalEventDocument, EventKind, SeriesValue};
use mantra_engine::virtual_population::{
    generate_events, CheckedModel, CovariateSummary, VirtualPopulation, VirtualPopulationRequest,
};
use mantra_model::{special::erf, ExecutableModelPlan};
use mantra_types::math;
use serde_json::{json, Value};
use std::collections::BTreeMap;

const MODEL: &[u8] =
    include_bytes!("../../../validation/basic/fixtures/simple_covariate.model.json");

fn numeric(id: &str, unit: &str, lower: f64, upper: f64, source: Value) -> Value {
    json!({"declaration": {"id": id,
                           "value": {"type": "numeric", "unit": unit, "lower": lower, "upper": upper},
                           "missingness": {"policy": "forbidden"}},
           "source": source})
}

fn categorical(id: &str, levels: &[&str], source: Value) -> Value {
    json!({"declaration": {"id": id, "value": {"type": "categorical", "levels": levels},
                           "missingness": {"policy": "forbidden"}},
           "source": source})
}

fn weight(source: Value) -> Value {
    numeric("WT", "kg", 1.0, 400.0, source)
}

/// `subjects` in one arm with one bolus and three samples.
fn request(subjects: usize, covariates: Value) -> Value {
    json!({
        "schema_version": "mantra.virtual-population-request/v1alpha1",
        "seed": 470,
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "arms": [{"id": "A", "subjects": subjects,
                  "dosing": [{"administration": "iv", "amount": 100.0, "start": 0.0, "doses": 1}],
                  "sampling": [{"times": {"kind": "listed", "times": [1.0, 4.0, 12.0]}}]}],
        "covariates": covariates,
    })
}

fn parsed(request: Value) -> VirtualPopulationRequest {
    serde_json::from_value(request).unwrap()
}

fn generated(request: Value) -> VirtualPopulation {
    generate_events(&parsed(request), None, None).unwrap()
}

fn refusal(request: Value) -> String {
    generate_events(&parsed(request), None, None)
        .unwrap_err()
        .to_string()
}

fn plan() -> (ExecutableModelPlan, CheckedModel) {
    let package = mantra_model::load_model_package(MODEL).unwrap().package;
    let named = CheckedModel {
        id: package.scientific_model.id.0.clone(),
        semantic_hash: package.semantic_hash().unwrap(),
    };
    (package.compile().unwrap(), named)
}

/// Each subject's value of a covariate; a missing state is `None`.
fn values(events: &CanonicalEventDocument, id: &str) -> BTreeMap<String, Option<SeriesValue>> {
    events
        .records
        .iter()
        .filter_map(|record| match &record.event {
            EventKind::CovariateValue {
                covariate, value, ..
            } if covariate == id => Some((record.subject.0.clone(), value.clone())),
            _ => None,
        })
        .collect()
}

fn numbers(events: &CanonicalEventDocument, id: &str) -> Vec<f64> {
    values(events, id)
        .values()
        .map(|value| match value {
            Some(SeriesValue::Number(x)) => *x,
            other => panic!("{id} is {other:?}"),
        })
        .collect()
}

fn mean(x: &[f64]) -> f64 {
    x.iter().sum::<f64>() / x.len() as f64
}

fn sd(x: &[f64]) -> f64 {
    let m = mean(x);
    (x.iter().map(|v| (v - m) * (v - m)).sum::<f64>() / (x.len() - 1) as f64).sqrt()
}

/// The closed form of a truncated normal's mean, a different route from redrawing.
fn truncated_mean(mean: f64, sd: f64, lower: f64, upper: f64) -> f64 {
    let density = |z: f64| math::exp(-0.5 * z * z) / (2.0 * std::f64::consts::PI).sqrt();
    let below = |z: f64| 0.5 * (1.0 + erf(z / std::f64::consts::SQRT_2));
    let (a, b) = ((lower - mean) / sd, (upper - mean) / sd);
    mean + sd * (density(a) - density(b)) / (below(b) - below(a))
}

#[test]
fn each_source_draws_its_declared_law_within_its_bounds() {
    let n = 20_000;
    let made = generated(request(
        n,
        json!([
            numeric(
                "NORMAL",
                "kg",
                60.0,
                95.0,
                json!({"kind": "normal", "mean": 70.0, "sd": 15.0})
            ),
            numeric(
                "LOG",
                "mL/min",
                1.0,
                1000.0,
                json!({"kind": "log_normal", "median": 90.0, "log_sd": 0.3})
            ),
            numeric(
                "FLAT",
                "a",
                18.0,
                80.0,
                json!({"kind": "uniform", "lower": 20.0, "upper": 50.0})
            ),
            numeric(
                "HELD",
                "cm",
                1.0,
                300.0,
                json!({"kind": "fixed", "value": 170.0})
            ),
            categorical(
                "RACE",
                &["x", "y", "z"],
                json!({"kind": "categorical", "probabilities": {"x": 0.2, "y": 0.0, "z": 0.8}})
            ),
        ]),
    ));
    let root = (n as f64).sqrt();
    let normal = numbers(&made.events, "NORMAL");
    assert!(normal.iter().all(|x| (60.0..=95.0).contains(x)));
    // A value moved to its bound, or bounds left unread, would move the mean by far more.
    let expected = truncated_mean(70.0, 15.0, 60.0, 95.0);
    assert!((expected - 70.0).abs() > 4.0);
    assert!((mean(&normal) - expected).abs() < 4.0 * sd(&normal) / root);

    let logs: Vec<f64> = numbers(&made.events, "LOG")
        .iter()
        .map(|x| math::ln(*x))
        .collect();
    assert!((mean(&logs) - math::ln(90.0)).abs() < 4.0 * 0.3 / root);
    assert!((sd(&logs) - 0.3).abs() < 4.0 * 0.3 / (2.0_f64.sqrt() * root));

    let flat = numbers(&made.events, "FLAT");
    assert!((mean(&flat) - 35.0).abs() < 4.0 * sd(&flat) / root);
    assert!((sd(&flat) - 30.0 / 12.0_f64.sqrt()).abs() < 0.1);
    assert!(numbers(&made.events, "HELD").iter().all(|x| *x == 170.0));

    let report = &made.report.covariates;
    // The refused share is one minus the law's mass within the bounds, 0.700.
    let refused = report[0].draws_out_of_bounds as f64;
    assert!(
        (n as f64 / (n as f64 + refused) - 0.700).abs() < 0.01,
        "{refused}"
    );
    assert_eq!(report[1].draws_out_of_bounds, 0);
    let CovariateSummary::Numeric {
        values,
        missing,
        mean: m,
        sd: s,
        ..
    } = &report[0].summary
    else {
        panic!("a numeric covariate");
    };
    assert_eq!((*values, *missing), (n, 0));
    assert!((m.unwrap() - mean(&normal)).abs() < 1e-9 && (s.unwrap() - sd(&normal)).abs() < 1e-9);
    let CovariateSummary::Categorical { counts, .. } = &report[4].summary else {
        panic!("a categorical covariate");
    };
    assert_eq!(counts["y"], 0);
    assert!((counts["x"] as f64 / n as f64 - 0.2).abs() < 4.0 * 0.4 / root);
    assert_eq!(counts.values().sum::<usize>(), n);
}

#[test]
fn a_correlation_and_a_conditioning_covariate_are_realised() {
    let n = 20_000;
    let mut body = request(
        n,
        json!([
            categorical(
                "SEX",
                &["F", "M"],
                json!({"kind": "categorical", "probabilities": {"F": 0.5, "M": 0.5}})
            ),
            numeric(
                "WT",
                "kg",
                1.0,
                1000.0,
                json!({"kind": "by_level", "covariate": "SEX", "sources": {
                "F": {"kind": "log_normal", "median": 60.0, "log_sd": 0.15},
                "M": {"kind": "log_normal", "median": 80.0, "log_sd": 0.15}}})
            ),
            numeric(
                "HT",
                "cm",
                1.0,
                1000.0,
                json!({"kind": "normal", "mean": 170.0, "sd": 10.0})
            ),
            numeric(
                "AGE",
                "a",
                0.0,
                1000.0,
                json!({"kind": "normal", "mean": 500.0, "sd": 10.0})
            ),
        ]),
    );
    body["correlation"] = json!({"covariates": ["HT", "WT", "AGE"],
                                 "matrix": [[1.0, 0.7, -0.4], [0.7, 1.0, 0.0], [-0.4, 0.0, 1.0]]});
    let made = generated(body);
    let (sex, weight, height) = (
        values(&made.events, "SEX"),
        values(&made.events, "WT"),
        values(&made.events, "HT"),
    );
    // Read back from the events: WT's score within its sex against HT's.
    let number = |value: &Option<SeriesValue>| match value {
        Some(SeriesValue::Number(x)) => *x,
        _ => panic!("numeric"),
    };
    let mut by_sex: BTreeMap<&str, Vec<f64>> = BTreeMap::new();
    let mut product = Vec::new();
    for (subject, value) in &weight {
        let (level, median) = match &sex[subject] {
            Some(SeriesValue::Level(level)) if level == "F" => ("F", 60.0_f64),
            _ => ("M", 80.0),
        };
        let score = math::ln(number(value) / median) / 0.15;
        by_sex.entry(level).or_default().push(score);
        product.push(score * (number(&height[subject]) - 170.0) / 10.0);
    }
    let root = (n as f64).sqrt();
    for scores in by_sex.values() {
        assert!(mean(scores).abs() < 4.0 / (scores.len() as f64).sqrt());
    }
    assert!((mean(&product) - 0.7).abs() < 4.0 * 1.3 / root);
    let realised = made.report.correlation.unwrap().realised.unwrap();
    for (i, j, declared) in [(0, 1, 0.7), (0, 2, -0.4), (1, 2, 0.0)] {
        assert!(
            (realised[i][j] - declared).abs() < 4.0 / root,
            "{realised:?}"
        );
        assert_eq!(realised[i][j], realised[j][i]);
    }
}

/// A subject's draw is keyed by its id and the covariate's: another covariate, another arm, more
/// subjects or another order move none of it, and the seed moves all.
#[test]
fn a_draw_moves_with_its_own_key_alone() {
    let draw = json!({"kind": "normal", "mean": 70.0, "sd": 10.0});
    let first = generated(request(8, json!([weight(draw.clone())])));
    let again = generated(request(8, json!([weight(draw.clone())])));
    assert_eq!(first, again);

    let age = numeric(
        "AGE",
        "a",
        0.0,
        120.0,
        json!({"kind": "uniform", "lower": 20.0, "upper": 60.0}),
    );
    let mut wider = request(12, json!([age, weight(draw.clone())]));
    let mut second = wider["arms"][0].clone();
    second["id"] = "B".into();
    wider["arms"].as_array_mut().unwrap().insert(0, second);
    let wider = generated(wider);
    let all = values(&wider.events, "WT");
    for (subject, value) in values(&first.events, "WT") {
        assert_eq!(all[&subject], value, "{subject}");
    }
    assert_ne!(all["A-1"], all["B-1"]);

    let mut reseeded = request(8, json!([weight(draw)]));
    reseeded["seed"] = 471.into();
    let reseeded = generated(reseeded);
    assert_ne!(values(&reseeded.events, "WT"), values(&first.events, "WT"));
}

#[test]
fn an_even_spread_takes_midpoints_over_an_arm_or_the_population() {
    let spread = |over: &str| {
        weight(json!({"kind": "even_spread", "lower": 40.0, "upper": 80.0, "over": over}))
    };
    let of = |over: &str| {
        let mut body = request(
            2,
            json!([
                spread(over),
                categorical("ARM", &["A", "B"], json!({"kind": "arm"}))
            ]),
        );
        let mut second = body["arms"][0].clone();
        second["id"] = "B".into();
        body["arms"].as_array_mut().unwrap().push(second);
        let made = generated(body);
        assert_eq!(
            values(&made.events, "ARM")["B-2"],
            Some(SeriesValue::Level("B".into()))
        );
        numbers(&made.events, "WT")
    };
    assert_eq!(of("arm"), [50.0, 70.0, 50.0, 70.0]);
    assert_eq!(of("population"), [45.0, 55.0, 65.0, 75.0]);
}

/// Whole subjects: the pair of values is one source subject's, a missing state included, and the
/// report names it.
#[test]
fn resampled_covariates_of_a_subject_come_from_one_source_subject() {
    let mut covariates = json!([
        numeric("WT", "kg", 1.0, 400.0, json!({"kind": "resampled"})),
        numeric("AGE", "a", 0.0, 120.0, json!({"kind": "resampled"})),
        numeric(
            "EXTRA",
            "kg",
            0.0,
            9.0,
            json!({"kind": "fixed", "value": 3.0})
        ),
    ]);
    covariates[1]["declaration"]["missingness"] =
        json!({"policy": "explicit_states", "states": ["unknown"]});
    let mut records = Vec::new();
    for i in 0..5 {
        let subject = format!("s{i}");
        let row = records.len();
        records.push(json!({"subject": subject, "time": 0.0, "order": null, "source_row": row,
                            "kind": "covariate_value", "covariate": "WT", "value": 50.0 + i as f64}));
        let mut age = json!({"subject": subject, "time": 0.0, "order": null, "source_row": row + 1,
                             "kind": "covariate_value", "covariate": "AGE"});
        if i == 3 {
            age["missing"] = "unknown".into();
        } else {
            age["value"] = (20.0 + i as f64).into();
        }
        records.push(age);
        records.push(
            json!({"subject": subject, "time": 1.0, "order": null, "source_row": row + 2,
                            "kind": "observation", "value": 9.0}),
        );
    }
    let source = json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "covariates": [covariates[0]["declaration"], covariates[1]["declaration"]],
        "records": records,
    });
    let source: CanonicalEventDocument = serde_json::from_value(source).unwrap();
    let body = request(60, covariates.clone());
    let made = generate_events(&parsed(body.clone()), None, Some(&source)).unwrap();
    let (weights, ages) = (values(&made.events, "WT"), values(&made.events, "AGE"));
    let report = made.report.resampled.as_ref().unwrap();
    assert_eq!(report.source_subjects, 5);
    let mut seen = std::collections::BTreeSet::new();
    for (subject, drawn) in &report.drawn {
        let i: f64 = drawn[1..].parse().unwrap();
        seen.insert(drawn);
        assert_eq!(weights[subject], Some(SeriesValue::Number(50.0 + i)));
        let age = (i != 3.0).then_some(SeriesValue::Number(20.0 + i));
        assert_eq!(ages[subject], age);
    }
    assert_eq!(seen.len(), 5);
    // The source's observations stay its own.
    assert!(!made
        .events
        .records
        .iter()
        .any(|record| matches!(record.event, EventKind::Observation { .. })));
    let CovariateSummary::Numeric {
        values, missing, ..
    } = made.report.covariates[1].summary
    else {
        panic!("a numeric covariate");
    };
    assert!(missing > 0 && values + missing == 60);

    let error = |body: Value, source: Option<&CanonicalEventDocument>| {
        generate_events(&parsed(body), None, source)
            .unwrap_err()
            .to_string()
    };
    assert!(error(body.clone(), None).contains("no event document to draw from"));
    assert!(error(request(3, json!([])), Some(&source)).contains("no covariate is `resampled`"));
    let mut other = body.clone();
    other["covariates"][0]["declaration"]["value"]["unit"] = "g".into();
    assert!(error(other, Some(&source)).contains("`WT` is declared otherwise"));
    let mut other = body;
    other["covariates"][2]["source"] = json!({"kind": "resampled"});
    assert!(error(other, Some(&source)).contains("`EXTRA` is not a covariate of the events"));
}

/// The records are those a hand-written document would hold, in the order the request declares.
#[test]
fn a_regimen_and_a_schedule_are_written_as_ordinary_records() {
    let mut body = request(1, json!([]));
    body["arms"][0]["dosing"] = json!([
        {"administration": "iv", "amount": 50.0, "duration": 2.0, "start": 0.0, "doses": 3, "interval": 12.0}
    ]);
    body["arms"][0]["sampling"] = json!([
        {"endpoint": "CP", "times": {"kind": "grid", "start": 0.0, "end": 24.0, "step": 12.0},
         "at_dose_time": "before"},
        {"endpoint": "PD", "times": {"kind": "listed", "times": [12.0, 30.0]}, "at_dose_time": "after"}
    ]);
    let made = generated(body.clone());
    let compiled = mantra_data::compile_event_document(&made.events).unwrap();
    let seen: Vec<(f64, &str)> = compiled.subjects[0]
        .events
        .iter()
        .filter_map(|record| match &record.event {
            EventKind::Dose { .. } => Some((record.time, "dose")),
            EventKind::MissingObservation => {
                Some((record.time, record.endpoint.as_ref().unwrap().0.as_str()))
            }
            _ => None,
        })
        .collect();
    assert_eq!(
        seen,
        [
            (0.0, "CP"),
            (0.0, "dose"),
            (12.0, "CP"),
            (12.0, "dose"),
            (12.0, "PD"),
            (24.0, "CP"),
            (24.0, "dose"),
            (30.0, "PD"),
        ]
    );
    let arm = &made.report.arms[0];
    assert_eq!((arm.doses_per_subject, arm.samples_per_subject), (3, 5));
    assert_eq!(arm.placeholders_per_subject, 0);

    // Only a request that declares a placeholder writes a value, and the report counts it.
    let mut held = body.clone();
    held["arms"][0]["sampling"][1]["placeholder_value"] = 1.0.into();
    let held = generated(held);
    assert_eq!(held.report.arms[0].placeholders_per_subject, 2);
    for record in &held.events.records {
        if let EventKind::Observation { value } = record.event {
            assert_eq!(
                (value, record.endpoint.as_ref().unwrap().0.as_str()),
                (1.0, "PD")
            );
        }
    }

    body["arms"][0]["sampling"][0]
        .as_object_mut()
        .unwrap()
        .remove("at_dose_time");
    let error = refusal(body);
    assert!(
        error.contains("samples endpoint `CP` at time 0, when a dose is given"),
        "{error}"
    );
}

#[test]
fn a_model_is_given_every_covariate_it_reads_a_route_it_accepts_and_its_endpoints() {
    let (plan, named) = plan();
    let against = |body: Value| {
        generate_events(&parsed(body), Some((&plan, named.clone())), None)
            .map(|made| made.report.model.unwrap().id)
            .map_err(|error| error.to_string())
    };
    let fixed = json!({"kind": "fixed", "value": 70.0});
    let body = request(2, json!([weight(fixed.clone())]));
    assert_eq!(against(body.clone()).unwrap(), named.id);

    let error = against(request(2, json!([]))).unwrap_err();
    assert!(error.contains("WT"), "{error}");
    let labels = categorical("WT", &["light"], json!({"kind": "fixed", "value": "light"}));
    let error = against(request(2, json!([labels]))).unwrap_err();
    assert!(
        error.contains("`WT` is read by the model as a number"),
        "{error}"
    );

    let mut oral = body.clone();
    oral["arms"][0]["dosing"][0]["administration"] = "extravascular".into();
    let error = against(oral).unwrap_err();
    assert!(
        error.contains("arm `A`") && error.contains("does not accept"),
        "{error}"
    );
    let mut endpoint = body.clone();
    endpoint["arms"][0]["sampling"][0]["endpoint"] = "PD".into();
    let error = against(endpoint).unwrap_err();
    assert!(
        error.contains("endpoint `PD`, which the model does not declare"),
        "{error}"
    );

    // The model states no unit for WT, which the report says; an input port states one, and the
    // declared unit is then held to it.
    let made = generate_events(&parsed(body.clone()), Some((&plan, named.clone())), None).unwrap();
    assert_eq!(made.report.covariate_units_not_compared, ["WT"]);
    let mut with_port: Value = serde_json::from_slice(MODEL).unwrap();
    with_port["scientific_model"]["interface"] =
        json!({"inputs": [{"id": "WT_IN", "covariate": "WT", "unit": {"symbol": "1"}}]});
    let with_port = serde_json::to_vec(&with_port).unwrap();
    let with_port = mantra_model::load_model_package(&with_port)
        .unwrap()
        .package;
    let with_port = with_port.compile().unwrap();
    let error = generate_events(&parsed(body), Some((&with_port, named)), None)
        .unwrap_err()
        .to_string();
    assert!(error.contains("reads covariate WT in `1`"), "{error}");
}

#[test]
fn a_request_that_leaves_a_question_open_is_refused_by_name() {
    let normal = json!({"kind": "normal", "mean": 70.0, "sd": 10.0});
    let sex = categorical(
        "SEX",
        &["F", "M"],
        json!({"kind": "categorical", "probabilities": {"F": 0.5, "M": 0.5}}),
    );
    for (covariates, says) in [
        (
            json!([weight(json!({"kind": "normal", "mean": 70.0, "sd": 0.0}))]),
            "is `fixed`",
        ),
        (
            json!([weight(
                json!({"kind": "log_normal", "median": 0.0, "log_sd": 0.1})
            )]),
            "positive median",
        ),
        (
            json!([weight(
                json!({"kind": "uniform", "lower": 0.0, "upper": 50.0})
            )]),
            "leaves the declared bounds",
        ),
        (
            json!([weight(
                json!({"kind": "even_spread", "lower": 50.0, "upper": 50.0, "over": "arm"})
            )]),
            "is empty",
        ),
        (
            json!([weight(json!({"kind": "fixed", "value": 500.0}))]),
            "outside the declared bounds",
        ),
        (
            json!([weight(json!({"kind": "fixed", "value": "heavy"}))]),
            "not declared categorical",
        ),
        // Practically no mass within the bounds: named, not looped on.
        (
            json!([weight(json!({"kind": "normal", "mean": -500.0, "sd": 1.0}))]),
            "all outside the declared bounds",
        ),
        (
            json!([categorical(
                "SEX",
                &["F", "M"],
                json!({"kind": "categorical", "probabilities": {"F": 1.0}})
            )]),
            "every declared level",
        ),
        (
            json!([categorical(
                "SEX",
                &["F", "M"],
                json!({"kind": "categorical", "probabilities": {"F": 0.5, "M": 0.4}})
            )]),
            "sum to one",
        ),
        (
            json!([categorical("SEX", &["F"], normal.clone())]),
            "not declared numeric",
        ),
        (
            json!([categorical("ARM", &["A", "B"], json!({"kind": "arm"}))]),
            "are the arm ids",
        ),
        (
            json!([
                weight(json!({"kind": "by_level", "covariate": "SEX", "sources": {}})),
                sex
            ]),
            "not declared earlier",
        ),
        (
            json!([
                sex,
                weight(json!({"kind": "by_level", "covariate": "SEX", "sources": {"F": normal}}))
            ]),
            "a source for each level",
        ),
        (
            json!([
                sex,
                weight(json!({"kind": "by_level", "covariate": "SEX",
                                   "sources": {"F": normal, "M": {"kind": "resampled"}}}))
            ]),
            "not one a level can have",
        ),
        (
            json!([weight(normal.clone()), weight(normal.clone())]),
            "nonempty and unique",
        ),
    ] {
        let error = refusal(request(2, covariates));
        assert!(error.contains(says), "wanted `{says}`: {error}");
    }

    let pair = json!([
        weight(normal.clone()),
        numeric("AGE", "a", 0.0, 120.0, normal),
        numeric(
            "HELD",
            "kg",
            0.0,
            120.0,
            json!({"kind": "fixed", "value": 3.0})
        ),
    ]);
    for (correlation, says) in [
        (
            json!({"covariates": ["WT"], "matrix": [[1.0]]}),
            "two or more different",
        ),
        (
            json!({"covariates": ["WT", "BMI"], "matrix": [[1.0, 0.0], [0.0, 1.0]]}),
            "`BMI`, which is not",
        ),
        (
            json!({"covariates": ["WT", "HELD"], "matrix": [[1.0, 0.0], [0.0, 1.0]]}),
            "not normal or log-normal",
        ),
        (
            json!({"covariates": ["WT", "AGE"], "matrix": [[1.0, 0.2], [0.3, 1.0]]}),
            "symmetric",
        ),
        (
            json!({"covariates": ["WT", "AGE"], "matrix": [[1.0, 1.2], [1.2, 1.0]]}),
            "not positive definite",
        ),
    ] {
        let mut body = request(2, pair.clone());
        body["correlation"] = correlation;
        let error = refusal(body);
        assert!(error.contains(says), "wanted `{says}`: {error}");
    }

    type Change = fn(&mut Value);
    let changes: [(Change, &str); 11] = [
        (
            |b| b["schema_version"] = "other/v1".into(),
            "unsupported virtual population request",
        ),
        (|b| b["arms"] = json!([]), "at least one arm"),
        (|b| b["arms"][0]["subjects"] = 0.into(), "has no subject"),
        (|b| b["arms"][0]["id"] = " ".into(), "nonempty and unique"),
        (
            |b| b["arms"][0]["dosing"][0]["doses"] = 0.into(),
            "at least one dose",
        ),
        (
            |b| b["arms"][0]["dosing"][0]["doses"] = 2.into(),
            "need an `interval`",
        ),
        (
            |b| b["arms"][0]["dosing"][0]["interval"] = 12.0.into(),
            "no meaning with one dose",
        ),
        (
            |b| b["arms"][0]["sampling"][0]["times"]["times"] = json!([2.0, 1.0]),
            "nonempty and increasing",
        ),
        (
            |b| b["arms"][0]["sampling"][0]["at_dose_time"] = "after".into(),
            "no sample is at a dose's time",
        ),
        (
            |b| {
                let twice = b["arms"][0]["sampling"][0].clone();
                b["arms"][0]["sampling"].as_array_mut().unwrap().push(twice);
            },
            "twice",
        ),
        (
            |b| {
                b["arms"][0]["dosing"] = json!([]);
                b["arms"][0].as_object_mut().unwrap().remove("sampling");
            },
            "would have no record",
        ),
    ];
    for (change, says) in changes {
        let mut body = request(2, json!([]));
        change(&mut body);
        let error = refusal(body);
        assert!(error.contains(says), "wanted `{says}`: {error}");
    }
    // A dose with no amount is the event contract's own refusal.
    let mut body = request(2, json!([]));
    body["arms"][0]["dosing"][0]
        .as_object_mut()
        .unwrap()
        .remove("amount");
    body["arms"][0]["dosing"][0]["duration"] = 2.0.into();
    assert!(generate_events(&parsed(body), None, None).is_err());
}
