//! `mantra aggregate simulate`'s generator, with every variance shrunk until a simulated value is
//! a typical prediction to nine digits, so that what was drawn is read off the value: which row
//! of a roster each individual took, the scale a covariate was drawn on, the time a windowed
//! individual was observed at and the level written for its cell. And with the variances as
//! declared: the reported mean of a log-normal residual, the keyed streams and the threads.

mod common;

use common::*;
use mantra_aggregation::simulate::{simulate, Simulated};
use mantra_model::{ExecutableModelPlan, RuntimePolicy};
use mantra_types::math;
use serde_json::{json, Value};

const SEED: u64 = 207;

fn drawn(setup: &Setup, replicate: usize) -> Vec<Simulated> {
    simulate(&setup.plan, &setup.data, &setup.policy, SEED, replicate).unwrap()
}

/// The typical individual's predictions at the arm's two records, at a given weight.
fn typical(plan: &ExecutableModelPlan, setup: &Setup, weight: Option<f64>) -> Vec<f64> {
    individuals(
        plan,
        &setup.data.arms[0].template,
        &[(1.0, weight)],
        &[1, 2],
        1,
    )[0]
    .1
    .clone()
}

fn one_arm(package: Value, law: Value, sampling: &str, n: f64) -> Setup {
    let mut records = arm_records();
    for record in &mut records[2..] {
        record["statistics"]["n"] = json!(n);
    }
    let mut arm = arm_description("A", law);
    arm["sampling"] = json!(sampling);
    Setup::new(
        &compile(&package),
        &document(records),
        &description(vec![arm]),
        &request(json!({"kind": "plug_in"})),
    )
}

fn roster() -> Value {
    json!({"kind": "empirical", "covariates": ["WT"], "rows": [
        {"values": [50.0], "weight": 0.25},
        {"values": [70.0], "weight": 0.25},
        {"values": [90.0], "weight": 0.25},
        {"values": [110.0], "weight": 0.25}
    ]})
}

#[test]
fn a_roster_takes_each_row_in_turn_and_a_population_draws_them() {
    let enrolled = one_arm(quiet(weight_package()), roster(), "fixed_roster", 4.0);
    let plan = &enrolled.plan;
    let rows: Vec<Vec<f64>> = [50.0, 70.0, 90.0, 110.0]
        .iter()
        .map(|weight| typical(plan, &enrolled, Some(*weight)))
        .collect();
    let average: Vec<f64> = (0..2)
        .map(|t| rows.iter().map(|row| row[t]).sum::<f64>() / 4.0)
        .collect();
    // Four individuals, four rows: every replicate enrols each row once.
    for replicate in 0..6 {
        let simulated = drawn(&enrolled, replicate);
        assert_eq!(simulated.len(), 2);
        for t in 0..2 {
            assert_eq!(simulated[t].subject, "A");
            assert_eq!(simulated[t].source_row, t + 1);
            assert!(
                close(simulated[t].value, average[t], 1e-8),
                "{} {}",
                simulated[t].value,
                average[t]
            );
        }
    }
    // Drawn, four individuals take each row once in fewer than one replicate in ten.
    let population = one_arm(quiet(weight_package()), roster(), "random_population", 4.0);
    let off = (0..6)
        .filter(|replicate| !close(drawn(&population, *replicate)[0].value, average[0], 1e-8))
        .count();
    assert!(off >= 4, "{off}");
    // And every drawn individual is one of the rows: four times the mean is a sum of four.
    let total = 4.0 * drawn(&population, 0)[0].value;
    let mut found = false;
    for a in 0..4 {
        for b in 0..4 {
            for c in 0..4 {
                for d in 0..4 {
                    found |= close(
                        total,
                        rows[a][0] + rows[b][0] + rows[c][0] + rows[d][0],
                        1e-8,
                    );
                }
            }
        }
    }
    assert!(found);
}

#[test]
fn a_covariate_is_drawn_on_its_declared_scale() {
    for (scale, mean, weight) in [("identity", 85.0, 85.0), ("log", 4.5, math::exp(4.5))] {
        let law = json!({
            "kind": "multivariate_normal",
            "covariates": [{"id": "WT", "scale": scale}],
            "mean": [mean],
            "covariance_cholesky": [[1e-10]]
        });
        let setup = one_arm(quiet(weight_package()), law, "random_population", 5.0);
        let expected = typical(&setup.plan, &setup, Some(weight));
        let own = typical(&setup.plan, &setup, None);
        let simulated = drawn(&setup, 0);
        for t in 0..2 {
            assert!(
                close(simulated[t].value, expected[t], 1e-8),
                "{scale}: {} {}",
                simulated[t].value,
                expected[t]
            );
        }
        // The arm's own record of 70 kg was replaced.
        assert!((own[1] - expected[1]).abs() > 1e-2 * own[1]);
    }
}

#[test]
fn a_windowed_individual_is_observed_at_one_of_the_windows_times() {
    let n = 40.0;
    let mut records = arm_records();
    records.pop();
    records[2]["statistics"]["n"] = json!(n);
    let mut arm = arm_description("A", json!({"kind": "none"}));
    arm["windows"] = json!([{"source_row": 1, "times": TIMES, "weights": [0.5, 0.5]}]);
    let plan = compile(&quiet(weight_package()));
    let setup = Setup::new(
        &plan,
        &document(records),
        &description(vec![arm]),
        &request(json!({"kind": "plug_in"})),
    );
    let readings = &setup.data.arms[0].records[0].readings;
    let rows: Vec<usize> = readings.iter().map(|(row, _)| *row).collect();
    let at = individuals(
        &plan,
        &setup.data.arms[0].template,
        &[(1.0, None)],
        &rows,
        1,
    )[0]
    .1
    .clone();
    assert!((at[0] - at[1]).abs() > 0.1);
    let simulated = drawn(&setup, 0);
    assert_eq!(simulated.len(), 1);
    assert_eq!(simulated[0].source_row, 1);
    // The mean of forty individuals, each at one time or the other: a whole number of them at
    // the first, and neither none nor all.
    let early = n * (simulated[0].value - at[1]) / (at[0] - at[1]);
    assert!((early - early.round()).abs() < 1e-6, "{early}");
    assert!(early.round() > 0.0 && early.round() < n, "{early}");
}

#[test]
fn a_cells_level_is_written_into_its_individuals() {
    let mut package = quiet(plain_package());
    let parameter = &mut package["scientific_model"]["individual_parameters"][1];
    let expression = parameter["expression"].take();
    parameter["expression"] = json!({
        "op": "multiply",
        "args": [
            expression,
            {"op": "add", "args": [
                {"op": "constant", "value": 1.0},
                {"op": "categorical_covariate_equals", "id": "SEX", "value": "F"}
            ]}
        ]
    });
    let plan = compile(&package);
    let events = |own: &str| {
        let mut records = arm_records();
        records[1] = json!({
            "subject": "A", "time": 0.0, "order": null, "source_row": 50,
            "kind": "covariate_value", "covariate": "SEX", "value": own
        });
        for record in &mut records[2..] {
            record["statistics"]["n"] = json!(3.0);
        }
        let mut events = document(records);
        events["covariates"] = json!([{
            "id": "SEX", "value": {"type": "categorical", "levels": ["F", "M"]},
            "missingness": {"policy": "forbidden"}
        }]);
        events
    };
    let request = request(json!({"kind": "plug_in"}));
    let with = |own: &str, law: Value| {
        Setup::new(
            &plan,
            &events(own),
            &description(vec![arm_description("A", law)]),
            &request,
        )
    };
    let all = |level: &str| {
        json!({"kind": "categorical", "covariate": "SEX", "cells": [
            {"level": level, "probability": 1.0, "law": {"kind": "none"}}
        ]})
    };
    let women = drawn(&with("F", json!({"kind": "none"})), 0);
    let men = drawn(&with("M", json!({"kind": "none"})), 0);
    // Twice the volume: half the concentration at the first record, to the absorption's order.
    assert!(women[0].value < 0.7 * men[0].value);
    // The arm's own record says the other level; the cell's is the one its individuals carry.
    let written = drawn(&with("M", all("F")), 0);
    let unwritten = drawn(&with("F", all("M")), 0);
    for t in 0..2 {
        assert!(close(written[t].value, women[t].value, 1e-8));
        assert!(close(unwritten[t].value, men[t].value, 1e-8));
    }
}

fn mixed(package: Value, endpoint: Option<&str>) -> Setup {
    let mut records = arm_records();
    records.remove(1);
    records.push(dose("B", 20, 0.0));
    let patient = [(0.5, 2.0), (2.0, 3.3), (8.0, 1.2)];
    for (index, (time, value)) in patient.iter().enumerate() {
        let mut record = observation("B", 21 + index, *time, *value);
        if let Some(endpoint) = endpoint {
            record["endpoint"] = json!(endpoint);
        }
        records.push(record);
    }
    let mut events = document(records);
    events.as_object_mut().unwrap().remove("covariates");
    let mut request = request(json!({"kind": "plug_in"}));
    request["individual_rule"] = json!({"order": 3});
    Setup::new(
        &compile(&package),
        &events,
        &description(vec![arm_description("A", json!({"kind": "none"}))]),
        &request,
    )
}

#[test]
fn every_arm_mean_and_individual_record_is_simulated_under_its_key() {
    for endpoint in [None, Some("DV")] {
        let quiet = mixed(quiet(plain_package()), endpoint);
        let simulated = drawn(&quiet, 0);
        let rows: Vec<(&str, usize)> = simulated
            .iter()
            .map(|value| (value.subject.as_str(), value.source_row))
            .collect();
        assert_eq!(rows, [("A", 1), ("A", 2), ("B", 21), ("B", 22), ("B", 23)]);
        let arm = typical(&quiet.plan, &quiet, None);
        let own = individuals(
            &quiet.plan,
            &quiet.data.individuals[0].subject,
            &[(1.0, None)],
            &[21, 22, 23],
            1,
        )[0]
        .1
        .clone();
        for (value, expected) in simulated.iter().zip(arm.iter().chain(&own)) {
            assert!(close(value.value, *expected, 1e-8), "{value:?} {expected}");
        }
    }

    // With the variances as declared: the same seed and replicate give the same bits at any
    // thread count, and another replicate or seed gives other values.
    let mut setup = mixed(plain_package(), None);
    let first = drawn(&setup, 0);
    for threads in [1, 2, 8] {
        setup.policy = RuntimePolicy {
            num_threads: Some(threads),
            ..RuntimePolicy::default()
        };
        let again = drawn(&setup, 0);
        for (a, b) in first.iter().zip(&again) {
            assert_eq!(a.value.to_bits(), b.value.to_bits());
        }
    }
    let other = drawn(&setup, 1);
    let reseeded = simulate(&setup.plan, &setup.data, &setup.policy, SEED + 1, 0).unwrap();
    for index in 0..first.len() {
        assert_ne!(first[index].value, other[index].value);
        assert_ne!(first[index].value, reseeded[index].value);
    }
    // An arm's mean of 24 is far closer to the typical prediction than one individual is.
    let arm = typical(&setup.plan, &setup, None);
    assert!((first[0].value - arm[0]).abs() < 0.2 * arm[0]);
}

#[test]
fn a_sample_size_that_is_no_count_is_refused_by_name() {
    let setup = one_arm(
        quiet(weight_package()),
        normal_law(),
        "random_population",
        24.5,
    );
    let refused = simulate(&setup.plan, &setup.data, &setup.policy, SEED, 0)
        .unwrap_err()
        .to_string();
    assert!(
        refused.contains("arm 'A': a sample size of 24.5 is not a number of individuals"),
        "{refused}"
    );
}

/// A log-normal residual multiplies the prediction: the mean of many individuals is the
/// prediction times `exp(s^2 / 2)`, where an additive error would leave it at the prediction.
#[test]
fn a_log_normal_residual_is_simulated_about_its_median() {
    let sigma: f64 = 0.5;
    let mut package = quiet(plain_package());
    let model = &mut package["scientific_model"];
    let parameters = model["parameters"].as_array_mut().unwrap();
    parameters.truncate(3);
    parameters.push(json!({
        "id": "SIGMA_LOG", "value": sigma, "unit": {"symbol": "1"},
        "domain": "positive", "role": "residual"
    }));
    model["endpoints"][0]["likelihood"] = json!({"kind": "log_normal", "sigma_log": "SIGMA_LOG"});
    let n = 4000.0;
    let mut records = arm_records();
    records.remove(1);
    for record in &mut records[1..] {
        record["statistics"]["n"] = json!(n);
    }
    let mut events = document(records);
    events.as_object_mut().unwrap().remove("covariates");
    let setup = Setup::new(
        &compile(&package),
        &events,
        &description(vec![arm_description("A", json!({"kind": "none"}))]),
        &request(json!({"kind": "plug_in"})),
    );
    let median = typical(&setup.plan, &setup, None);
    let simulated = drawn(&setup, 0);
    let s2 = sigma * sigma;
    let factor = math::exp(0.5 * s2);
    // The standard error of the mean of 4000 log-normal values, relative to their mean.
    let relative = math::powf(math::exp(s2) - 1.0, 0.5) / math::powf(n, 0.5);
    for t in 0..2 {
        let ratio = simulated[t].value / median[t];
        assert!(
            (ratio - factor).abs() < 5.0 * relative * factor,
            "{ratio} {factor}"
        );
        assert!(ratio - 1.0 > 8.0 * relative, "{ratio}");
    }
}
