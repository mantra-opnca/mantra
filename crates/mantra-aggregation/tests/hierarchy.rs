//! The objective under a study and an arm tier, with two arms and one subject with individual
//! records in one study: against a trapezoid integration of the closed form (an intravenous
//! bolus, `C = D/V exp(-CL t / V)`) in plain f64. The wrong implementations it tells apart: a
//! study effect integrated per arm instead of once over the study, a study variance divided by
//! `n`, an individual scored outside the study it shares an effect with, and a gradient that is
//! not the frozen rule's.

#![allow(clippy::needless_range_loop)]

use mantra_aggregation::objective::Problem;
use mantra_aggregation::population::resolve;
use mantra_aggregation::request::{AggregationRequest, PopulationDescription};
use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};
use mantra_types::math;
use serde_json::{json, Value};
use std::path::PathBuf;

const TIMES: [f64; 2] = [1.0, 4.0];
const ARMS: [(&str, &str, [f64; 2], f64); 2] = [
    ("arm-a", "S0", [3.6, 1.5], 30.0),
    ("arm-b", "S1", [4.1, 2.3], 18.0),
];
const INDIVIDUAL: [(f64, f64); 3] = [(0.5, 4.6), (2.0, 3.4), (6.0, 1.4)];
const DOSE: f64 = 100.0;
const CL: f64 = 5.0;
const V: f64 = 20.0;
const SIGMA: f64 = 0.3;
const SD_ETA: f64 = 0.2;
const VAR_SITE: f64 = 0.03;
const VAR_STUDY: f64 = 0.09;

fn plan() -> ExecutableModelPlan {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../validation/r_cli_parity/fixtures/group_chain.model.json");
    load_model_package(&std::fs::read(path).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn population() -> SegmentedPopulation {
    let mut records = Vec::new();
    let mut row = 0;
    let mut push = |record: Value| {
        let mut record = record;
        record["source_row"] = json!(row);
        record["order"] = Value::Null;
        row += 1;
        records.push(record);
    };
    let head = |subject: &str, site: &str| {
        vec![
            json!({"subject": subject, "time": 0.0, "kind": "covariate_value", "covariate": "SITE", "value": site}),
            json!({"subject": subject, "time": 0.0, "kind": "covariate_value", "covariate": "STUDY", "value": "T0"}),
            json!({"subject": subject, "time": 0.0, "kind": "dose", "administration": "iv", "amount": DOSE}),
        ]
    };
    for (subject, site, means, n) in ARMS {
        for record in head(subject, site) {
            push(record);
        }
        for (time, mean) in TIMES.iter().zip(means) {
            push(
                json!({"subject": subject, "time": time, "kind": "aggregate_observation",
                        "value": mean, "statistics": {"n": n}}),
            );
        }
    }
    for record in head("patient", "S2") {
        push(record);
    }
    for (time, value) in INDIVIDUAL {
        push(json!({"subject": "patient", "time": time, "kind": "observation", "value": value}));
    }
    let document = json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "covariates": [
            {"id": "SITE", "value": {"type": "categorical", "levels": ["S0", "S1", "S2"]},
             "missingness": {"policy": "forbidden"}},
            {"id": "STUDY", "value": {"type": "categorical", "levels": ["T0"]},
             "missingness": {"policy": "forbidden"}}
        ],
        "summary_statistics": [{
            "id": "n", "value": {"type": "numeric", "unit": "1", "lower": 1.0},
            "missingness": {"policy": "forbidden"}
        }],
        "records": records
    });
    let loaded = load_event_document(&serde_json::to_vec(&document).unwrap()).unwrap();
    compile_event_document(&loaded.document).unwrap()
}

fn description() -> PopulationDescription {
    let arm = |subject: &str| {
        json!({
            "subject": subject,
            "law": {"kind": "none"},
            "provenance": {"kind": "known"},
            "sampling": "random_population",
            "repeated": "same_cohort"
        })
    };
    serde_json::from_value(json!({
        "schema_version": "mantra.population-description/v1alpha1",
        "arms": [arm("arm-a"), arm("arm-b")]
    }))
    .unwrap()
}

fn request(kind: &str, order: usize) -> AggregationRequest {
    serde_json::from_value(json!({
        "schema_version": "mantra.aggregation-request/v1alpha1",
        "method": {"kind": "gauss_hermite", "order": 15, "node_budget": 100},
        "sample_size": "n",
        "shared_rule": {"kind": kind, "order": order},
        "individual_rule": {"order": 15}
    }))
    .unwrap()
}

/// Trapezoid nodes on `[-8, 8]` with the standard normal density in the weight.
fn grid() -> Vec<(f64, f64)> {
    let step = 0.05;
    (0..=320)
        .map(|i| {
            let x = -8.0 + step * i as f64;
            let end = if i == 0 || i == 320 { 0.5 } else { 1.0 };
            (
                x,
                end * step * math::exp(-0.5 * x * x) / math::powf(2.0 * std::f64::consts::PI, 0.5),
            )
        })
        .collect()
}

fn concentration(time: f64, log_cl_shift: f64) -> f64 {
    DOSE / V * math::exp(-CL * math::exp(log_cl_shift) * time / V)
}

/// The study's likelihood by trapezoid rules, on the natural scale.
fn brute() -> f64 {
    let grid = grid();
    let coarse: Vec<(f64, f64)> = grid.iter().step_by(4).map(|(x, w)| (*x, 4.0 * w)).collect();
    let mut total = 0.0;
    for (x_study, w_study) in &coarse {
        let study = math::powf(VAR_STUDY, 0.5) * x_study;
        let mut product = 1.0;
        for (_, _, means, n) in ARMS {
            let mut arm = 0.0;
            for (x_site, w_site) in &coarse {
                let shared = study + math::powf(VAR_SITE, 0.5) * x_site;
                let mut first = [0.0; 2];
                let mut second = [[0.0; 2]; 2];
                for (w, weight) in &grid {
                    let m = [
                        concentration(TIMES[0], shared + SD_ETA * w),
                        concentration(TIMES[1], shared + SD_ETA * w),
                    ];
                    for t in 0..2 {
                        first[t] += weight * m[t];
                        for s in 0..2 {
                            second[t][s] += weight * m[t] * m[s];
                        }
                    }
                }
                let v = |t: usize, s: usize| {
                    (second[t][s] - first[t] * first[s] + if t == s { SIGMA * SIGMA } else { 0.0 })
                        / n
                };
                let determinant = v(0, 0) * v(1, 1) - v(0, 1) * v(1, 0);
                let r = [means[0] - first[0], means[1] - first[1]];
                let quadratic = (v(1, 1) * r[0] * r[0] - 2.0 * v(0, 1) * r[0] * r[1]
                    + v(0, 0) * r[1] * r[1])
                    / determinant;
                arm += w_site * math::exp(-0.5 * quadratic)
                    / (2.0 * std::f64::consts::PI * math::powf(determinant, 0.5));
            }
            product *= arm;
        }
        let mut patient = 0.0;
        for (x_site, w_site) in &coarse {
            let shared = study + math::powf(VAR_SITE, 0.5) * x_site;
            for (w, weight) in &grid {
                let mut density = 1.0;
                for (time, value) in INDIVIDUAL {
                    let residual = (value - concentration(time, shared + SD_ETA * w)) / SIGMA;
                    density *= math::exp(-0.5 * residual * residual)
                        / (SIGMA * math::powf(2.0 * std::f64::consts::PI, 0.5));
                }
                patient += w_site * weight * density;
            }
        }
        total += w_study * product * patient;
    }
    -math::ln(total)
}

#[test]
fn the_nested_rule_is_the_study_integral() {
    let plan = plan();
    let population = population();
    let policy = RuntimePolicy::default();
    let expected = brute();
    let value = |kind: &str, order: usize| {
        let request = request(kind, order);
        let data = resolve(&plan, &population, &description(), &request).unwrap();
        let problem = Problem::new(&plan, &data, &request, &policy, 0, 1).unwrap();
        problem.refresh(&problem.start().unwrap()).unwrap().0.value
    };
    let centred = value("centred", 9);
    assert!(
        (centred - expected).abs() < 1e-6,
        "{centred} against {expected}"
    );
    // On the prior the same nodes miss the integrand: arms of this size are far narrower than
    // the study's prior.
    let prior = value("prior_centred", 9);
    assert!(
        (prior - expected).abs() > 100.0 * (centred - expected).abs().max(1e-9),
        "{prior} against {expected}"
    );
}

#[test]
fn the_gradient_is_the_frozen_rules() {
    let plan = plan();
    let population = population();
    let policy = RuntimePolicy::default();
    let request = request("centred", 5);
    let data = resolve(&plan, &population, &description(), &request).unwrap();
    let problem = Problem::new(&plan, &data, &request, &policy, 0, 1).unwrap();
    let start = problem.start().unwrap();
    let (refreshed, centres) = problem.refresh(&start).unwrap();
    let frozen = problem.evaluate(&start, &centres).unwrap();
    assert_eq!(refreshed.value.to_bits(), frozen.value.to_bits());
    // With each centre followed, the gradient is the re-centred value's.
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
            (refreshed.gradient[d] - difference).abs() < 3e-6 * (1.0 + difference.abs()),
            "{}: {} against {difference}",
            problem.layout.names[d],
            refreshed.gradient[d]
        );
    }
    assert_eq!(problem.layout.names.len(), 6);
    for d in 0..start.len() {
        let step = 1e-5;
        let mut up = start.clone();
        up[d] += step;
        let mut down = start.clone();
        down[d] -= step;
        let difference = (problem.evaluate(&up, &centres).unwrap().value
            - problem.evaluate(&down, &centres).unwrap().value)
            / (2.0 * step);
        assert!(
            (frozen.gradient[d] - difference).abs() < 1e-6 * (1.0 + difference.abs()),
            "{}: {} against {difference}",
            problem.layout.names[d],
            frozen.gradient[d]
        );
        assert!(
            frozen.gradient[d].abs() > 1e-6,
            "{}",
            problem.layout.names[d]
        );
    }
}

#[test]
fn the_nested_objective_does_not_depend_on_the_thread_count() {
    let plan = plan();
    let population = population();
    let request = request("centred", 5);
    let data = resolve(&plan, &population, &description(), &request).unwrap();
    let at = |threads: usize| {
        let policy = RuntimePolicy {
            num_threads: Some(threads),
            ..RuntimePolicy::default()
        };
        let problem = Problem::new(&plan, &data, &request, &policy, 0, 1).unwrap();
        let (evaluation, centres) = problem.refresh(&problem.start().unwrap()).unwrap();
        (evaluation, centres)
    };
    let (one, centres) = at(1);
    for threads in [2, 8] {
        let (other, other_centres) = at(threads);
        assert_eq!(one.value.to_bits(), other.value.to_bits());
        assert_eq!(centres, other_centres);
        for (a, b) in one.gradient.iter().zip(&other.gradient) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }
}
