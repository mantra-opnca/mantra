//! The law kinds and record shapes beside a single log-normal weight: empirical rosters and
//! populations, mixtures, categorical cells, the identity scale, observation windows and a
//! log-normal residual. Each is held to a plain-f64 integration of the unchanged plan, or to an
//! identity with arms the simpler laws already integrate. The wrong implementations these tell apart: a roster's between-row spread counted
//! as sampling variance (or a population's left out), component weights not multiplied along a
//! path, a level or fixed value not written into the virtual individual, a log slope on an
//! identity covariate, a window's variance without the spread of its times' means, and a
//! log-normal's median reported as its mean.

#![allow(clippy::needless_range_loop)]

mod common;

use common::*;
use mantra_aggregation::objective::{Centres, Problem, RootCentres};
use mantra_aggregation::population::components;
use mantra_aggregation::request::CovariateLaw;
use mantra_model::RuntimePolicy;
use mantra_types::math;
use serde_json::{json, Value};

const ROWS: [(f64, f64); 3] = [(52.0, 0.2), (71.0, 0.5), (96.0, 0.3)];

fn empirical_rows() -> Value {
    let rows: Vec<Value> = ROWS
        .iter()
        .map(|(value, weight)| json!({"values": [value], "weight": weight}))
        .collect();
    json!({"kind": "empirical", "covariates": ["WT"], "rows": rows})
}

fn weight_setup(law: Value, sampling: &str, method: Value) -> Setup {
    let mut arm = arm_description("A", law);
    arm["sampling"] = json!(sampling);
    Setup::new(
        &compile(&weight_package()),
        &document(arm_records()),
        &description(vec![arm]),
        &request(method),
    )
}

#[test]
fn components_multiply_their_weights_along_every_path() {
    let law: CovariateLaw = serde_json::from_value(json!({
        "kind": "categorical", "covariate": "SEX", "cells": [
            {"level": "F", "probability": 0.4, "law": {"kind": "mixture", "components": [
                {"weight": 0.25, "law": normal_law()},
                {"weight": 0.75, "law": {"kind": "empirical", "covariates": ["WT"], "rows": [
                    {"values": [60.0], "weight": 0.5}, {"values": [90.0], "weight": 0.5}
                ]}}
            ]}},
            {"level": "M", "probability": 0.6, "law": {"kind": "none"}}
        ]
    }))
    .unwrap();
    let all = components(&law).unwrap();
    let weights: Vec<f64> = all.iter().map(|component| component.weight).collect();
    let expected = [0.4 * 0.25, 0.4 * 0.75 * 0.5, 0.4 * 0.75 * 0.5, 0.6];
    assert_eq!(weights.len(), 4);
    for (found, expected) in weights.iter().zip(expected) {
        assert!((found - expected).abs() < 1e-15, "{found} {expected}");
    }
    let levels: Vec<&str> = all
        .iter()
        .map(|component| component.levels["SEX"].as_str())
        .collect();
    assert_eq!(levels, ["F", "F", "F", "M"]);
    let normal = all[0].normal.as_ref().unwrap();
    assert_eq!(normal.mean, [MEAN_LOG_WT]);
    assert!((normal.lower[0][0] - SD_LOG_WT).abs() < 1e-15);
    assert!(all[0].fixed.is_empty());
    assert_eq!(all[1].fixed["WT"], 60.0);
    assert_eq!(all[2].fixed["WT"], 90.0);
    assert!(all[1].normal.is_none() && all[3].normal.is_none() && all[3].fixed.is_empty());
}

#[test]
fn an_empirical_population_and_a_fixed_roster_differ_by_the_spread_between_rows() {
    let population = weight_setup(empirical_rows(), "random_population", gauss_hermite(3));
    let roster = weight_setup(empirical_rows(), "fixed_roster", gauss_hermite(3));
    let plan = &population.plan;
    let template = &population.data.arms[0].template;
    // No covariate varies continuously, so none is a coordinate, and each row is one component
    // of 27 nodes over the three subject effects.
    assert!(population.data.arms[0].continuous().is_empty());
    assert_eq!(population.problem().rules.particles(), 3 * 27);

    let all: Vec<(f64, Option<f64>)> = ROWS.iter().map(|(v, w)| (*w, Some(*v))).collect();
    let (mean, covariance) = integrated(&individuals(plan, template, &all, &[1, 2], 3), combined);
    let drawn = &population.moments()[0];
    assert_moments(drawn, &mean, &covariance, 1e-12);

    // The roster's rows are its individuals: only what varies within a row is sampling variance.
    let mut within = vec![vec![0.0; 2]; 2];
    for (value, weight) in ROWS {
        let (_, own) = integrated(
            &individuals(plan, template, &[(1.0, Some(value))], &[1, 2], 3),
            combined,
        );
        for t in 0..2 {
            for s in 0..2 {
                within[t][s] += weight * own[t][s];
            }
        }
    }
    let enrolled = &roster.moments()[0];
    assert_moments(enrolled, &mean, &within, 1e-12);
    assert!(
        covariance[0][0] > 1.02 * within[0][0],
        "{} {}",
        covariance[0][0],
        within[0][0]
    );
}

#[test]
fn a_mixture_of_two_normal_laws_is_the_weighted_union_of_their_nodes() {
    let second = json!({
        "kind": "multivariate_normal",
        "covariates": [{"id": "WT", "scale": "log"}],
        "mean": [4.6],
        "covariance_cholesky": [[0.1]]
    });
    let law = json!({"kind": "mixture", "components": [
        {"weight": 0.3, "law": normal_law()},
        {"weight": 0.7, "law": second}
    ]});
    let setup = weight_setup(law, "random_population", gauss_hermite(3));
    assert_eq!(setup.problem().rules.particles(), 2 * 81);
    assert_eq!(setup.data.arms[0].continuous().len(), 1);
    let mut nodes = Vec::new();
    for (weight, mean, sd) in [(0.3, MEAN_LOG_WT, SD_LOG_WT), (0.7, 4.6, 0.1)] {
        for (w, value) in normal_weights(mean, sd, true, 3) {
            nodes.push((weight * w, value));
        }
    }
    let (mean, covariance) = integrated(
        &individuals(
            &setup.plan,
            &setup.data.arms[0].template,
            &nodes,
            &[1, 2],
            3,
        ),
        combined,
    );
    assert_moments(&setup.moments()[0], &mean, &covariance, 1e-12);
}

#[test]
fn a_normal_law_on_the_identity_scale_is_integrated_as_declared() {
    let law = |form: Value| {
        let mut law = json!({
            "kind": "multivariate_normal",
            "covariates": [{"id": "WT", "scale": "identity"}],
            "mean": [72.0]
        });
        law[form["key"].as_str().unwrap()] = form["value"].clone();
        law
    };
    let by_covariance = weight_setup(
        law(json!({"key": "covariance", "value": [[144.0]]})),
        "random_population",
        gauss_hermite(3),
    );
    let by_factor = weight_setup(
        law(json!({"key": "covariance_cholesky", "value": [[12.0]]})),
        "random_population",
        gauss_hermite(3),
    );
    let (mean, covariance) = integrated(
        &individuals(
            &by_covariance.plan,
            &by_covariance.data.arms[0].template,
            &normal_weights(72.0, 12.0, false, 3),
            &[1, 2],
            3,
        ),
        combined,
    );
    assert_moments(&by_covariance.moments()[0], &mean, &covariance, 1e-12);
    assert_moments(&by_factor.moments()[0], &mean, &covariance, 1e-12);
    // On the log scale the same numbers are another law.
    let log = weight_setup(normal_law(), "random_population", gauss_hermite(3));
    assert!((log.moments()[0].mean[0] - mean[0]).abs() > 1e-3);
}

/// An estimated identity-scale law as coordinates of the fit: the gradient in its mean and
/// factor is the value's.
#[test]
fn the_gradient_reaches_an_identity_scale_laws_coordinates() {
    let mut arm = arm_description(
        "A",
        json!({
            "kind": "multivariate_normal",
            "covariates": [{"id": "WT", "scale": "identity"}],
            "mean": [72.0],
            "covariance": [[144.0]],
            "reported_mean": [70.5]
        }),
    );
    arm["provenance"] = json!({"kind": "estimated", "from": "the arm's baseline table"});
    let mut request = request(gauss_hermite(3));
    request["estimated_law"] = json!("coordinates");
    let setup = Setup::new(
        &compile(&weight_package()),
        &document(arm_records()),
        &description(vec![arm]),
        &request,
    );
    let problem = setup.problem();
    let start = problem.start().unwrap();
    let names = &problem.layout.names;
    assert_eq!(&names[names.len() - 2..], ["A:mean(WT)", "A:ln_factor(WT)"]);
    assert_eq!(start[names.len() - 2], 72.0);
    assert!((start[names.len() - 1] - math::ln(12.0)).abs() < 1e-14);
    let (evaluation, _) = problem.refresh(&start).unwrap();
    for d in names.len() - 2..names.len() {
        let step = 1e-5 * (1.0 + start[d].abs());
        let mut up = start.clone();
        up[d] += step;
        let mut down = start.clone();
        down[d] -= step;
        let difference = (problem.refresh(&up).unwrap().0.value
            - problem.refresh(&down).unwrap().0.value)
            / (2.0 * step);
        assert!(
            close(evaluation.gradient[d], difference, 1e-6),
            "{}: {} against {difference}",
            names[d],
            evaluation.gradient[d]
        );
        assert!(evaluation.gradient[d].abs() > 1e-4, "{}", names[d]);
    }
}

fn sex_package() -> Value {
    let mut package = plain_package();
    let parameter = &mut package["scientific_model"]["individual_parameters"][1];
    let expression = parameter["expression"].take();
    parameter["expression"] = json!({
        "op": "multiply",
        "args": [
            expression,
            {"op": "add", "args": [
                {"op": "constant", "value": 1.0},
                {"op": "multiply", "args": [
                    {"op": "constant", "value": 0.5},
                    {"op": "categorical_covariate_equals", "id": "SEX", "value": "F"}
                ]}
            ]}
        ]
    });
    package
}

fn sex_document(own: &str) -> Value {
    let mut records = arm_records();
    records[1] = json!({
        "subject": "A", "time": 0.0, "order": null, "source_row": 50,
        "kind": "covariate_value", "covariate": "SEX", "value": own
    });
    let mut events = document(records);
    events["covariates"] = json!([{
        "id": "SEX", "value": {"type": "categorical", "levels": ["F", "M"]},
        "missingness": {"policy": "forbidden"}
    }]);
    events
}

/// Cells of a categorical covariate against arms that are all one level: the law's mean is the
/// cells' weighted mean and its covariance carries the spread between them.
#[test]
fn categorical_cells_are_enumerated_with_their_levels_written() {
    let plan = compile(&sex_package());
    let request = request(gauss_hermite(3));
    let none = description(vec![arm_description("A", json!({"kind": "none"}))]);
    let one_level =
        |level: &str| Setup::new(&plan, &sex_document(level), &none, &request).moments()[0].clone();
    let (women, men) = (one_level("F"), one_level("M"));
    // A volume half again as large: the levels are different individuals.
    assert!(women.mean[0] < 0.8 * men.mean[0]);

    let cells = description(vec![arm_description(
        "A",
        json!({"kind": "categorical", "covariate": "SEX", "cells": [
            {"level": "F", "probability": 0.35, "law": {"kind": "none"}},
            {"level": "M", "probability": 0.65, "law": {"kind": "none"}}
        ]}),
    )]);
    // The arm's own record says `M`; the law replaces it in each cell.
    let mixed = Setup::new(&plan, &sex_document("M"), &cells, &request);
    assert_eq!(mixed.problem().rules.particles(), 2 * 27);
    let mut mean = vec![0.0; 2];
    let mut covariance = vec![vec![0.0; 2]; 2];
    for (p, cell) in [(0.35, &women), (0.65, &men)] {
        for t in 0..2 {
            mean[t] += p * cell.mean[t];
            for s in 0..2 {
                covariance[t][s] += p * (cell.covariance[t][s] + cell.mean[t] * cell.mean[s]);
            }
        }
    }
    for t in 0..2 {
        for s in 0..2 {
            covariance[t][s] -= mean[t] * mean[s];
        }
    }
    assert_moments(&mixed.moments()[0], &mean, &covariance, 1e-12);
}

/// A record observed over a window of times is one observation at a time drawn by the weights:
/// its mean is the weighted mean of the times' means, and its variance their weighted second
/// moment less that mean squared.
#[test]
fn a_window_is_a_law_of_the_observation_time() {
    let plan = compile(&weight_package());
    let request = request(gauss_hermite(3));
    let two = Setup::new(
        &plan,
        &document(arm_records()),
        &description(vec![arm_description("A", normal_law())]),
        &request,
    );
    let apart = &two.moments()[0];

    let mut records = arm_records();
    records.pop();
    let mut arm = arm_description("A", normal_law());
    arm["windows"] = json!([{"source_row": 1, "times": TIMES, "weights": [0.3, 0.7]}]);
    let windowed = Setup::new(&plan, &document(records), &description(vec![arm]), &request);
    let record = &windowed.data.arms[0].records[0];
    assert_eq!(record.readings.len(), 2);
    assert_eq!(record.readings[0].1, 0.3);
    // The window's observations are rows of their own, after every row of the events.
    assert!(record.readings.iter().all(|(row, _)| *row > 50));
    let moments = &windowed.moments()[0];
    let mean = 0.3 * apart.mean[0] + 0.7 * apart.mean[1];
    let second = 0.3 * (apart.covariance[0][0] + apart.mean[0] * apart.mean[0])
        + 0.7 * (apart.covariance[1][1] + apart.mean[1] * apart.mean[1]);
    assert_moments(moments, &[mean], &[vec![second - mean * mean]], 1e-12);
    // The two times' means differ, and that spread is most of the window's variance.
    assert!(moments.covariance[0][0] > apart.covariance[0][0].max(apart.covariance[1][1]));
}

fn log_normal_package(sigma: f64) -> Value {
    let mut package = plain_package();
    let model = &mut package["scientific_model"];
    let parameters = model["parameters"].as_array_mut().unwrap();
    parameters.truncate(3);
    parameters.push(json!({
        "id": "SIGMA_LOG", "value": sigma, "unit": {"symbol": "1"},
        "domain": "positive", "role": "residual"
    }));
    model["endpoints"][0]["likelihood"] = json!({"kind": "log_normal", "sigma_log": "SIGMA_LOG"});
    package
}

fn plain_arm() -> Vec<Value> {
    let mut records = arm_records();
    records.remove(1);
    records
}

fn plain_document(records: Vec<Value>) -> Value {
    let mut events = document(records);
    events.as_object_mut().unwrap().remove("covariates");
    events
}

/// A log-normal residual's prediction is the median: the reported mean is `pred exp(s^2 / 2)`
/// and the variance `pred^2 e^(s^2) (e^(s^2) - 1)`, with the gradient in `SIGMA_LOG` the value's.
#[test]
fn a_log_normal_residual_reports_its_mean_and_not_its_median() {
    let sigma: f64 = 0.4;
    let setup = Setup::new(
        &compile(&log_normal_package(sigma)),
        &plain_document(plain_arm()),
        &description(vec![arm_description("A", json!({"kind": "none"}))]),
        &request(gauss_hermite(3)),
    );
    let s2 = sigma * sigma;
    let nodes = individuals(
        &setup.plan,
        &setup.data.arms[0].template,
        &[(1.0, None)],
        &[1, 2],
        3,
    );
    let (mean, covariance) = integrated(&nodes, |p| {
        (
            p * math::exp(0.5 * s2),
            p * p * math::exp(s2) * (math::exp(s2) - 1.0),
        )
    });
    let (median, _) = integrated(&nodes, |p| (p, 0.0));
    assert_moments(&setup.moments()[0], &mean, &covariance, 1e-12);
    assert!(mean[0] > 1.08 * median[0]);

    let problem = setup.problem();
    let start = problem.start().unwrap();
    let (evaluation, _) = problem.refresh(&start).unwrap();
    let names = &problem.layout.names;
    assert_eq!(names[3], "SIGMA_LOG");
    for d in 0..start.len() {
        let step = 1e-5;
        let mut up = start.clone();
        up[d] += step;
        let mut down = start.clone();
        down[d] -= step;
        let difference = (problem.refresh(&up).unwrap().0.value
            - problem.refresh(&down).unwrap().0.value)
            / (2.0 * step);
        assert!(
            close(evaluation.gradient[d], difference, 1e-6),
            "{}: {} against {difference}",
            names[d],
            evaluation.gradient[d]
        );
    }
    assert!(
        evaluation.gradient[3].abs() > 1e-2,
        "{}",
        evaluation.gradient[3]
    );
}

#[test]
fn the_analytical_method_and_a_rule_past_its_budget_are_refused_by_name() {
    let analytical = weight_setup(
        normal_law(),
        "random_population",
        json!({"kind": "analytical"}),
    );
    let problem = analytical.problem();
    let start = problem.start().unwrap();
    for error in [
        problem.moments(&start).unwrap_err(),
        problem.refresh(&start).unwrap_err(),
    ] {
        let text = error.to_string();
        assert!(
            text.contains("arm 'A': analytical: no closed form is proved for this model"),
            "{text}"
        );
    }

    let mut tight = weight_setup(normal_law(), "random_population", gauss_hermite(3));
    tight.request.method =
        serde_json::from_value(json!({"kind": "gauss_hermite", "order": 3, "node_budget": 80}))
            .unwrap();
    let policy = RuntimePolicy::default();
    let refused = Problem::new(&tight.plan, &tight.data, &tight.request, &policy, 0, 1);
    let text = refused.err().expect("81 nodes are past 80").to_string();
    assert!(
        text.contains(
            "arm 'A': gauss_hermite of order 3 over 4 dimensions is past the declared \
             node_budget of 80"
        ),
        "{text}"
    );
    // The audit's doubled rule is given the budget its order needs.
    tight.request.method =
        serde_json::from_value(json!({"kind": "gauss_hermite", "order": 3, "node_budget": 81}))
            .unwrap();
    let doubled = Problem::new(&tight.plan, &tight.data, &tight.request, &policy, 0, 2).unwrap();
    assert_eq!(doubled.rules.particles(), 6 * 6 * 6 * 6);
}

/// Stored centres are read, never assumed: an evaluation with none, or with a root whose rule
/// was never centred, says so.
#[test]
fn a_frozen_evaluation_without_its_centres_is_refused_by_name() {
    let plan = compile(&plain_package());
    let mut records = plain_arm();
    records.push(dose("B", 20, 0.0));
    records.push(observation("B", 21, 2.0, 2.9));
    let mut request = request(gauss_hermite(3));
    request["individual_rule"] = json!({"order": 3});
    let setup = Setup::new(
        &plan,
        &plain_document(records),
        &description(vec![arm_description("A", json!({"kind": "none"}))]),
        &request,
    );
    let problem = setup.problem();
    let start = problem.start().unwrap();
    let none = problem
        .evaluate(&start, &Centres::default())
        .unwrap_err()
        .to_string();
    assert!(
        none.contains("aggregation: the rules have no centres; refresh them first"),
        "{none}"
    );
    let empty = Centres {
        roots: vec![RootCentres::new(); 2],
    };
    let uncentred = problem.evaluate(&start, &empty).unwrap_err().to_string();
    assert!(
        uncentred.contains("subject 'B': its rule has no centre"),
        "{uncentred}"
    );
    let (refreshed, centres) = problem.refresh(&start).unwrap();
    assert_eq!(centres.roots.len(), 2);
    assert!(centres.roots[0].is_empty() && centres.roots[1].len() == 1);
    let frozen = problem.evaluate(&start, &centres).unwrap();
    assert_eq!(frozen.value.to_bits(), refreshed.value.to_bits());
}

/// Two means of one cohort at one time differ only by residual error: with none to speak of
/// they are one number reported twice, and their covariance has no inverse to score them by.
#[test]
fn two_means_that_are_one_number_are_refused_by_name() {
    let mut package = weight_package();
    for parameter in package["scientific_model"]["parameters"]
        .as_array_mut()
        .unwrap()
    {
        if parameter["role"] == "residual" {
            parameter["value"] = json!(1e-10);
        }
    }
    let mut records = arm_records();
    for (order, record) in records[2..].iter_mut().enumerate() {
        record["time"] = json!(TIMES[0]);
        record["order"] = json!(order);
    }
    let setup = Setup::new(
        &compile(&package),
        &document(records),
        &description(vec![arm_description("A", normal_law())]),
        &request(gauss_hermite(3)),
    );
    let problem = setup.problem();
    let start = problem.start().unwrap();
    // The moments are there, and equal: it is the Gaussian law of the two means that is not.
    let moments = &problem.moments(&start).unwrap()[0];
    assert!(close(
        moments.covariance[0][0],
        moments.covariance[0][1],
        1e-14
    ));
    let refused = problem.refresh(&start).unwrap_err().to_string();
    assert!(
        refused.contains("arm 'A': the covariance of its means is not positive definite"),
        "{refused}"
    );
}
