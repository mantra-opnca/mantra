//! Inputs shared by the tests of refusals, laws, reports and simulation: the one-compartment
//! oral package of `validation/basic` with clearance scaled by weight, one arm `A` reporting two
//! means, and the smallest description and request that resolve them. Every test starts here
//! and changes one thing.

#![allow(dead_code, clippy::needless_range_loop)]

use mantra_aggregation::moments::Moments;
use mantra_aggregation::objective::Problem;
use mantra_aggregation::population::{resolve, write_covariate, Data};
use mantra_aggregation::request::{AggregationRequest, PopulationDescription};
use mantra_data::declared_values::SeriesValue;
use mantra_data::{
    compile_event_document, load_event_document, SegmentedPopulation, SubjectEvents,
};
use mantra_engine::covariates::bind_subject_covariates;
use mantra_engine::simulate_subject;
use mantra_model::gauss_hermite::standard_normal_rule;
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};
use mantra_types::{math, Result};
use serde_json::{json, Value};
use std::path::PathBuf;

pub const MEAN_LOG_WT: f64 = 4.3;
pub const SD_LOG_WT: f64 = 0.2;
pub const TIMES: [f64; 2] = [1.0, 6.0];
pub const REPORTED: [f64; 2] = [3.1, 2.2];
pub const N: f64 = 24.0;

pub fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

pub fn read(path: &str) -> Value {
    serde_json::from_slice(&std::fs::read(root().join(path)).unwrap()).unwrap()
}

pub fn compile(package: &Value) -> ExecutableModelPlan {
    load_model_package(&serde_json::to_vec(package).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

/// `validation/basic`'s package as it is: no covariate.
pub fn plain_package() -> Value {
    read("validation/basic/fixtures/simple_initial.model.json")
}

/// The same with `CL_i` multiplied by `WT / 70`.
pub fn weight_package() -> Value {
    let mut package = plain_package();
    let parameter = &mut package["scientific_model"]["individual_parameters"][0];
    let expression = parameter["expression"].take();
    parameter["expression"] = json!({
        "op": "multiply",
        "args": [
            expression,
            {"op": "divide",
             "numerator": {"op": "covariate", "id": "WT"},
             "denominator": {"op": "constant", "value": 70.0}}
        ]
    });
    package
}

/// A package with every variance and residual scale shrunk until a simulated value is its
/// typical prediction to nine digits.
pub fn quiet(mut package: Value) -> Value {
    let model = &mut package["scientific_model"];
    for parameter in model["parameters"].as_array_mut().unwrap() {
        if parameter["role"] == "residual" {
            parameter["value"] = json!(1e-10);
        }
    }
    for block in model["random_effects"].as_array_mut().unwrap() {
        let size = block["covariance"].as_array().unwrap().len();
        for a in 0..size {
            block["covariance"][a][a] = json!(1e-20);
        }
    }
    package
}

pub fn dose(subject: &str, row: usize, time: f64) -> Value {
    json!({
        "subject": subject, "time": time, "order": 0, "source_row": row,
        "kind": "dose", "administration": "extravascular", "amount": 100.0
    })
}

pub fn weight(subject: &str, row: usize, value: f64) -> Value {
    json!({
        "subject": subject, "time": 0.0, "order": null, "source_row": row,
        "kind": "covariate_value", "covariate": "WT", "value": value
    })
}

pub fn mean(subject: &str, row: usize, time: f64, value: f64, n: f64) -> Value {
    json!({
        "subject": subject, "time": time, "order": null, "source_row": row,
        "kind": "aggregate_observation", "value": value, "statistics": {"n": n}
    })
}

pub fn observation(subject: &str, row: usize, time: f64, value: f64) -> Value {
    json!({
        "subject": subject, "time": time, "order": null, "source_row": row,
        "kind": "observation", "value": value
    })
}

/// Arm `A`: a dose at row 0, its own typical weight at row 50 and its two means at rows 1 and 2.
pub fn arm_records() -> Vec<Value> {
    vec![
        dose("A", 0, 0.0),
        weight("A", 50, 70.0),
        mean("A", 1, TIMES[0], REPORTED[0], N),
        mean("A", 2, TIMES[1], REPORTED[1], N),
    ]
}

/// An events document declaring `WT` and the sample size `n`.
pub fn document(records: Vec<Value>) -> Value {
    json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "covariates": [{
            "id": "WT",
            "value": {"type": "numeric", "unit": "kg", "lower": 1.0, "upper": 400.0},
            "missingness": {"policy": "forbidden"}
        }],
        "summary_statistics": [{
            "id": "n", "value": {"type": "numeric", "unit": "1", "lower": 1.0},
            "missingness": {"policy": "forbidden"}
        }],
        "records": records
    })
}

pub fn events(document: &Value) -> SegmentedPopulation {
    let loaded = load_event_document(&serde_json::to_vec(document).unwrap()).unwrap();
    compile_event_document(&loaded.document).unwrap()
}

pub fn normal_law() -> Value {
    json!({
        "kind": "multivariate_normal",
        "covariates": [{"id": "WT", "scale": "log"}],
        "mean": [MEAN_LOG_WT],
        "covariance": [[SD_LOG_WT * SD_LOG_WT]]
    })
}

pub fn arm_description(subject: &str, law: Value) -> Value {
    json!({
        "subject": subject,
        "law": law,
        "provenance": {"kind": "known"},
        "sampling": "random_population",
        "repeated": "same_cohort"
    })
}

pub fn description(arms: Vec<Value>) -> Value {
    json!({
        "schema_version": "mantra.population-description/v1alpha1",
        "arms": arms
    })
}

pub fn request(method: Value) -> Value {
    json!({
        "schema_version": "mantra.aggregation-request/v1alpha1",
        "method": method,
        "sample_size": "n",
        "seed": 11
    })
}

pub fn gauss_hermite(order: usize) -> Value {
    json!({"kind": "gauss_hermite", "order": order, "node_budget": 10000})
}

pub fn parse_description(value: &Value) -> PopulationDescription {
    serde_json::from_value(value.clone()).unwrap()
}

pub fn parse_request(value: &Value) -> AggregationRequest {
    serde_json::from_value(value.clone()).unwrap()
}

/// Resolves the three documents against `plan`.
pub fn resolved(
    plan: &ExecutableModelPlan,
    document: &Value,
    description: &Value,
    request: &Value,
) -> Result<Data> {
    resolve(
        plan,
        &events(document),
        &parse_description(description),
        &parse_request(request),
    )
}

pub fn close(a: f64, b: f64, tolerance: f64) -> bool {
    (a - b).abs() <= tolerance * (1.0 + a.abs().max(b.abs()))
}

/// A plan with its resolved data and request, from which problems are built.
pub struct Setup {
    pub plan: ExecutableModelPlan,
    pub data: Data,
    pub request: AggregationRequest,
    pub policy: RuntimePolicy,
}

impl Setup {
    pub fn new(
        plan: &ExecutableModelPlan,
        document: &Value,
        description: &Value,
        request: &Value,
    ) -> Self {
        Self {
            plan: plan.clone(),
            data: resolved(plan, document, description, request).unwrap(),
            request: parse_request(request),
            policy: RuntimePolicy::default(),
        }
    }

    /// The problem a fit uses, or the audit's variant of it.
    pub fn variant(&self, replicate: usize, order_factor: usize) -> Problem<'_> {
        Problem::new(
            &self.plan,
            &self.data,
            &self.request,
            &self.policy,
            replicate,
            order_factor,
        )
        .unwrap()
    }

    pub fn problem(&self) -> Problem<'_> {
        self.variant(0, 1)
    }

    /// Every arm's moments at the package's own values.
    pub fn moments(&self) -> Vec<Moments> {
        let problem = self.problem();
        problem.moments(&problem.start().unwrap()).unwrap()
    }
}

/// The typical-and-random individuals of an arm by a plain tensor rule over the subject effects,
/// on the unchanged plan with no derivative pass: for each given `(probability, weight)` of the
/// covariate and each node of the effects, the node's probability and the predictions at `rows`.
pub fn individuals(
    plan: &ExecutableModelPlan,
    template: &SubjectEvents,
    covariate: &[(f64, Option<f64>)],
    rows: &[usize],
    order: usize,
) -> Vec<(f64, Vec<f64>)> {
    let (nodes, weights) = standard_normal_rule(order).unwrap();
    let q = plan.eta_dimension();
    let lower = if q > 0 {
        plan.omega_lower().unwrap().to_vec()
    } else {
        Vec::new()
    };
    let mut out = Vec::new();
    for (probability, value) in covariate {
        let mut subject = template.clone();
        if let Some(value) = value {
            write_covariate(&mut subject, "WT", SeriesValue::Number(*value));
        }
        let bound = bind_subject_covariates(plan, &subject).unwrap();
        let bound = bound.as_ref().unwrap_or(plan);
        let mut index = vec![0usize; q];
        'nodes: loop {
            let u: Vec<f64> = index.iter().map(|i| nodes[*i]).collect();
            let w: f64 = index.iter().map(|i| weights[*i]).product();
            let eta: Vec<f64> = (0..q)
                .map(|a| (0..=a).map(|b| lower[a][b] * u[b]).sum())
                .collect();
            let predictions = simulate_subject(bound, &subject, &eta, Default::default()).unwrap();
            let at: Vec<f64> = rows
                .iter()
                .map(|row| {
                    predictions
                        .iter()
                        .find(|p| p.source_row == *row)
                        .unwrap()
                        .prediction
                })
                .collect();
            out.push((probability * w, at));
            let mut position = q;
            loop {
                if position == 0 {
                    break 'nodes;
                }
                position -= 1;
                index[position] += 1;
                if index[position] < order {
                    break;
                }
                index[position] = 0;
            }
        }
    }
    out
}

/// `E[m]` and `Cov[m] + diag E[v]` over weighted individuals, each prediction reported with mean
/// `reported(p).0` and variance `reported(p).1`.
pub fn integrated(
    individuals: &[(f64, Vec<f64>)],
    reported: impl Fn(f64) -> (f64, f64),
) -> (Vec<f64>, Vec<Vec<f64>>) {
    let records = individuals[0].1.len();
    let mut first = vec![0.0; records];
    let mut second = vec![vec![0.0; records]; records];
    let mut residual = vec![0.0; records];
    for (w, predictions) in individuals {
        let m: Vec<(f64, f64)> = predictions.iter().map(|p| reported(*p)).collect();
        for t in 0..records {
            first[t] += w * m[t].0;
            residual[t] += w * m[t].1;
            for s in 0..records {
                second[t][s] += w * m[t].0 * m[s].0;
            }
        }
    }
    let covariance = (0..records)
        .map(|t| {
            (0..records)
                .map(|s| {
                    second[t][s] - first[t] * first[s] + if t == s { residual[t] } else { 0.0 }
                })
                .collect()
        })
        .collect();
    (first, covariance)
}

/// `validation/basic`'s combined error at its package values.
pub fn combined(prediction: f64) -> (f64, f64) {
    (
        prediction,
        0.04 * 0.04 + 0.045 * 0.045 * prediction * prediction,
    )
}

/// The nodes of a normal law of the weight on the log or the identity scale.
pub fn normal_weights(mean: f64, sd: f64, log: bool, order: usize) -> Vec<(f64, Option<f64>)> {
    let (nodes, weights) = standard_normal_rule(order).unwrap();
    nodes
        .iter()
        .zip(&weights)
        .map(|(x, w)| {
            let located = mean + sd * x;
            (*w, Some(if log { math::exp(located) } else { located }))
        })
        .collect()
}

pub fn assert_moments(moments: &Moments, mean: &[f64], covariance: &[Vec<f64>], tolerance: f64) {
    assert_eq!(moments.mean.len(), mean.len());
    for t in 0..mean.len() {
        assert!(
            close(moments.mean[t], mean[t], tolerance),
            "mean {t}: {} against {}",
            moments.mean[t],
            mean[t]
        );
        for s in 0..mean.len() {
            assert!(
                close(moments.covariance[t][s], covariance[t][s], tolerance),
                "covariance {t} {s}: {} against {}",
                moments.covariance[t][s],
                covariance[t][s]
            );
        }
    }
}

/// The group-chain package with the volume also reading the site's label as a covariate, and
/// one arm in site `S0` of study `T0`.
pub fn group_chain() -> (ExecutableModelPlan, Value) {
    let mut package = read("validation/r_cli_parity/fixtures/group_chain.model.json");
    package["scientific_model"]["individual_parameters"][1]["expression"] = json!({
        "op": "multiply",
        "args": [
            {"op": "fixed", "id": "V"},
            {"op": "add", "args": [
                {"op": "constant", "value": 1.0},
                {"op": "categorical_covariate_equals", "id": "SITE", "value": "S1"}
            ]}
        ]
    });
    let plan = compile(&package);
    let label = |covariate: &str, row: usize, value: &str| {
        json!({"subject": "A", "time": 0.0, "order": null, "source_row": row,
               "kind": "covariate_value", "covariate": covariate, "value": value})
    };
    let events = json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "covariates": [
            {"id": "SITE", "value": {"type": "categorical", "levels": ["S0", "S1"]},
             "missingness": {"policy": "forbidden"}},
            {"id": "STUDY", "value": {"type": "categorical", "levels": ["T0"]},
             "missingness": {"policy": "forbidden"}}
        ],
        "summary_statistics": [{
            "id": "n", "value": {"type": "numeric", "unit": "1", "lower": 1.0},
            "missingness": {"policy": "forbidden"}
        }],
        "records": [
            label("SITE", 0, "S0"),
            label("STUDY", 1, "T0"),
            {"subject": "A", "time": 0.0, "order": null, "source_row": 2,
             "kind": "dose", "administration": "iv", "amount": 100.0},
            mean("A", 3, 1.0, 3.6, 30.0)
        ]
    });
    (plan, events)
}
