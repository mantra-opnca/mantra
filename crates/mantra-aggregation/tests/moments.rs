//! An arm's integrated moments and the objective without a hierarchy, against a plain-f64
//! integration of the unchanged plan (no covariate coordinate, no derivative pass) and central
//! differences of the value. The wrong implementations these tell apart: a covariate column that
//! is not the covariate's, a particle that is not the law's, the spread of individual means left
//! out, records of one cohort scored as independent, and a gradient of some other function.

#![allow(clippy::needless_range_loop)]

use mantra_aggregation::objective::Problem;
use mantra_aggregation::population::{resolve, write_covariate, Data};
use mantra_aggregation::request::{AggregationRequest, PopulationDescription};
use mantra_data::declared_values::SeriesValue;
use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_engine::covariates::bind_subject_covariates;
use mantra_engine::simulate_subject;
use mantra_model::gauss_hermite::standard_normal_rule;
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};
use mantra_types::math;
use serde_json::{json, Value};
use std::path::PathBuf;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

const MEAN_LOG_WT: f64 = 4.3;
const SD_LOG_WT: f64 = 0.2;
const TIMES: [f64; 2] = [1.0, 6.0];
const REPORTED: [f64; 2] = [3.1, 2.2];
const N: f64 = 24.0;

fn plan() -> ExecutableModelPlan {
    let mut package: Value = serde_json::from_slice(
        &std::fs::read(root().join("validation/basic/fixtures/simple_initial.model.json")).unwrap(),
    )
    .unwrap();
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
    load_model_package(&serde_json::to_vec(&package).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn population() -> SegmentedPopulation {
    let mut records = vec![json!({
        "subject": "A", "time": 0.0, "order": 0, "source_row": 0,
        "kind": "dose", "administration": "extravascular", "amount": 100.0
    })];
    // The arm's own record is its reported typical weight; the law replaces it.
    records.push(json!({
        "subject": "A", "time": 0.0, "order": null, "source_row": 50,
        "kind": "covariate_value", "covariate": "WT", "value": 70.0
    }));
    for (index, (time, mean)) in TIMES.iter().zip(REPORTED).enumerate() {
        records.push(json!({
            "subject": "A", "time": time, "order": null, "source_row": index + 1,
            "kind": "aggregate_observation", "value": mean, "statistics": {"n": N}
        }));
    }
    let document = json!({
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
    });
    let loaded = load_event_document(&serde_json::to_vec(&document).unwrap()).unwrap();
    compile_event_document(&loaded.document).unwrap()
}

fn description(sampling: &str) -> PopulationDescription {
    serde_json::from_value(json!({
        "schema_version": "mantra.population-description/v1alpha1",
        "arms": [{
            "subject": "A",
            "law": {
                "kind": "multivariate_normal",
                "covariates": [{"id": "WT", "scale": "log"}],
                "mean": [MEAN_LOG_WT],
                "covariance": [[SD_LOG_WT * SD_LOG_WT]]
            },
            "provenance": {"kind": "known"},
            "sampling": sampling,
            "repeated": "same_cohort"
        }]
    }))
    .unwrap()
}

fn request(method: Value) -> AggregationRequest {
    serde_json::from_value(json!({
        "schema_version": "mantra.aggregation-request/v1alpha1",
        "method": method,
        "sample_size": "n",
        "seed": 11
    }))
    .unwrap()
}

/// The moments by a tensor rule over `(WT, eta)` on the unchanged plan, in plain f64.
fn brute(plan: &ExecutableModelPlan, data: &Data, order: usize) -> (Vec<f64>, Vec<Vec<f64>>) {
    let (nodes, weights) = standard_normal_rule(order).unwrap();
    let lower = plan.omega_lower().unwrap();
    let (add, prop) = (0.04f64, 0.045f64);
    let mut first = [0.0; 2];
    let mut second = [[0.0; 2]; 2];
    let mut residual = [0.0; 2];
    let mut index = [0usize; 4];
    loop {
        let u: Vec<f64> = index.iter().map(|i| nodes[*i]).collect();
        let w: f64 = index.iter().map(|i| weights[*i]).product();
        let mut subject = data.arms[0].template.clone();
        let weight = math::exp(MEAN_LOG_WT + SD_LOG_WT * u[0]);
        write_covariate(&mut subject, "WT", SeriesValue::Number(weight));
        let eta: Vec<f64> = (0..3)
            .map(|a| (0..=a).map(|b| lower[a][b] * u[1 + b]).sum())
            .collect();
        let bound = bind_subject_covariates(plan, &subject).unwrap().unwrap();
        let predictions = simulate_subject(&bound, &subject, &eta, Default::default()).unwrap();
        let m: Vec<f64> = predictions
            .iter()
            .filter(|p| p.source_row == 1 || p.source_row == 2)
            .map(|p| p.prediction)
            .collect();
        assert_eq!(m.len(), 2);
        for t in 0..2 {
            first[t] += w * m[t];
            residual[t] += w * (add * add + prop * prop * m[t] * m[t]);
            for s in 0..2 {
                second[t][s] += w * m[t] * m[s];
            }
        }
        let mut position = 4;
        loop {
            if position == 0 {
                let covariance = (0..2)
                    .map(|t| {
                        (0..2)
                            .map(|s| {
                                second[t][s] - first[t] * first[s]
                                    + if t == s { residual[t] } else { 0.0 }
                            })
                            .collect()
                    })
                    .collect();
                return (first.to_vec(), covariance);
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

fn close(a: f64, b: f64, tolerance: f64) -> bool {
    (a - b).abs() <= tolerance * (1.0 + a.abs().max(b.abs()))
}

#[test]
fn gauss_hermite_moments_are_the_plain_integration() {
    let plan = plan();
    let population = population();
    let request = request(json!({"kind": "gauss_hermite", "order": 5, "node_budget": 1000}));
    let data = resolve(
        &plan,
        &population,
        &description("random_population"),
        &request,
    )
    .unwrap();
    let policy = RuntimePolicy::default();
    let problem = Problem::new(&plan, &data, &request, &policy, 0, 1).unwrap();
    let (evaluation, _) = problem.refresh(&problem.start().unwrap()).unwrap();
    let moments = evaluation.arms[0].moments.as_ref().unwrap();
    let (mean, covariance) = brute(&plan, &data, 5);
    for t in 0..2 {
        assert!(
            close(moments.mean[t], mean[t], 1e-12),
            "{} {}",
            moments.mean[t],
            mean[t]
        );
        for s in 0..2 {
            assert!(
                close(moments.covariance[t][s], covariance[t][s], 1e-11),
                "{} {}",
                moments.covariance[t][s],
                covariance[t][s]
            );
        }
    }
    // The spread of individual means is most of the variance, and the two records of one cohort
    // are correlated: neither is a rounding detail a wrong reduction could hide in.
    assert!(covariance[0][1].abs() > 0.05 * (covariance[0][0] * covariance[1][1]).sqrt());
    assert_eq!(evaluation.particles, 625);

    // The value is the Gaussian law of the two means with that covariance over n.
    let v = [
        [covariance[0][0] / N, covariance[0][1] / N],
        [covariance[1][0] / N, covariance[1][1] / N],
    ];
    let determinant = v[0][0] * v[1][1] - v[0][1] * v[1][0];
    let r = [REPORTED[0] - mean[0], REPORTED[1] - mean[1]];
    let quadratic =
        (v[1][1] * r[0] * r[0] - 2.0 * v[0][1] * r[0] * r[1] + v[0][0] * r[1] * r[1]) / determinant;
    let expected =
        0.5 * (2.0 * math::ln(2.0 * std::f64::consts::PI) + math::ln(determinant) + quadratic);
    assert!(
        close(evaluation.value, expected, 1e-10),
        "{} {expected}",
        evaluation.value
    );
}

fn gradient_matches_differences(method: Value, sampling: &str, tolerance: f64) {
    let plan = plan();
    let population = population();
    let plug_in = method["kind"] == "plug_in";
    let request = request(method);
    let data = resolve(&plan, &population, &description(sampling), &request).unwrap();
    let policy = RuntimePolicy::default();
    let problem = Problem::new(&plan, &data, &request, &policy, 0, 1).unwrap();
    let start = problem.start().unwrap();
    let (evaluation, _) = problem.refresh(&start).unwrap();
    assert_eq!(evaluation.gradient.len(), start.len());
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
            close(evaluation.gradient[d], difference, tolerance),
            "{}: {} against {difference}",
            problem.layout.names[d],
            evaluation.gradient[d]
        );
        // The plug-in reads no covariance at all; every other method reads each one.
        let covariance = problem.layout.names[d].contains("factor(");
        assert_eq!(
            evaluation.gradient[d].abs() > 1e-8,
            !(plug_in && covariance),
            "{}",
            problem.layout.names[d]
        );
    }
}

#[test]
fn the_gradient_is_the_values_under_gauss_hermite() {
    gradient_matches_differences(
        json!({"kind": "gauss_hermite", "order": 3, "node_budget": 100}),
        "random_population",
        1e-6,
    );
}

#[test]
fn the_gradient_is_the_values_under_rqmc() {
    gradient_matches_differences(
        json!({"kind": "rqmc", "points": 64}),
        "random_population",
        1e-6,
    );
}

#[test]
fn the_gradient_is_the_values_under_plug_in() {
    gradient_matches_differences(json!({"kind": "plug_in"}), "random_population", 1e-6);
}

#[test]
fn rqmc_and_the_control_variate_approach_the_rule_and_taylor_does_not_reach_it() {
    let plan = plan();
    let population = population();
    let policy = RuntimePolicy::default();
    let description = description("random_population");
    let moments = |method: Value| {
        let request = request(method);
        let data = resolve(&plan, &population, &description, &request).unwrap();
        let problem = Problem::new(&plan, &data, &request, &policy, 0, 1).unwrap();
        let (evaluation, _) = problem.refresh(&problem.start().unwrap()).unwrap();
        evaluation.arms[0].moments.clone().unwrap()
    };
    let reference = moments(json!({"kind": "gauss_hermite", "order": 7, "node_budget": 3000}));
    let error = |m: &mantra_aggregation::moments::Moments| {
        ((m.mean[0] - reference.mean[0]) / reference.mean[0]).abs()
    };
    let plug_in = moments(json!({"kind": "plug_in"}));
    let second = moments(json!({"kind": "taylor_second"}));
    let rqmc = moments(json!({"kind": "rqmc", "points": 1024}));
    let controlled = moments(json!({"kind": "control_variate", "points": 1024}));
    assert!(error(&plug_in) > 3e-4, "{}", error(&plug_in));
    assert!(error(&second) < error(&plug_in));
    assert!(error(&rqmc) < 2e-3, "{}", error(&rqmc));
    assert!(error(&controlled) < 2e-3, "{}", error(&controlled));
    assert!(
        controlled.variance_ratio.unwrap() > 5.0,
        "{:?}",
        controlled.variance_ratio
    );
    // The plug-in has no spread of individual means: its variance is the residual's alone.
    assert!(plug_in.covariance[0][0] < 0.2 * reference.covariance[0][0]);
    assert!(plug_in.covariance[0][1].abs() < 1e-14);
    // First-order Taylor keeps the plug-in mean and adds the gradient's spread.
    let first = moments(json!({"kind": "taylor_first"}));
    assert_eq!(first.mean, plug_in.mean);
    assert!(first.covariance[0][0] > 0.5 * reference.covariance[0][0]);
}

#[test]
fn the_objective_does_not_depend_on_the_thread_count() {
    let plan = plan();
    let population = population();
    let request = request(json!({"kind": "rqmc", "points": 128}));
    let data = resolve(
        &plan,
        &population,
        &description("random_population"),
        &request,
    )
    .unwrap();
    let at = |threads: usize| {
        let policy = RuntimePolicy {
            num_threads: Some(threads),
            ..RuntimePolicy::default()
        };
        let problem = Problem::new(&plan, &data, &request, &policy, 0, 1).unwrap();
        problem.refresh(&problem.start().unwrap()).unwrap().0
    };
    let one = at(1);
    for threads in [2, 8] {
        let other = at(threads);
        assert_eq!(one.value.to_bits(), other.value.to_bits());
        for (a, b) in one.gradient.iter().zip(&other.gradient) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }
}

/// An estimated law whose parameters are coordinates: the gradient in the law's mean and factor
/// is the value's, with the reported covariate mean scored by its own sampling law.
#[test]
fn the_gradient_reaches_an_estimated_laws_parameters() {
    let plan = plan();
    let population = population();
    let mut request = request(json!({"kind": "gauss_hermite", "order": 3, "node_budget": 100}));
    request.estimated_law = Some(mantra_aggregation::request::EstimatedLaw::Coordinates);
    let description: PopulationDescription = serde_json::from_value(json!({
        "schema_version": "mantra.population-description/v1alpha1",
        "arms": [{
            "subject": "A",
            "law": {
                "kind": "multivariate_normal",
                "covariates": [{"id": "WT", "scale": "log"}],
                "mean": [MEAN_LOG_WT],
                "covariance": [[SD_LOG_WT * SD_LOG_WT]],
                "reported_mean": [MEAN_LOG_WT + 0.03]
            },
            "provenance": {"kind": "estimated", "from": "the arm's baseline table"},
            "sampling": "random_population",
            "repeated": "same_cohort"
        }]
    }))
    .unwrap();
    let data = resolve(&plan, &population, &description, &request).unwrap();
    let policy = RuntimePolicy::default();
    let problem = Problem::new(&plan, &data, &request, &policy, 0, 1).unwrap();
    let start = problem.start().unwrap();
    let names = &problem.layout.names;
    assert_eq!(&names[names.len() - 2..], ["A:mean(WT)", "A:ln_factor(WT)"]);
    let (evaluation, _) = problem.refresh(&start).unwrap();
    for d in names.len() - 2..names.len() {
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
        assert!(evaluation.gradient[d].abs() > 1e-3, "{}", names[d]);
    }
    // Without the reported mean the law is informed by the outcome means alone.
    let mut bare = description.clone();
    if let mantra_aggregation::request::CovariateLaw::MultivariateNormal(normal) =
        &mut bare.arms[0].law
    {
        normal.reported_mean = None;
    }
    let data = resolve(&plan, &population, &bare, &request).unwrap();
    let problem = Problem::new(&plan, &data, &request, &policy, 0, 1).unwrap();
    let (without, _) = problem.refresh(&start).unwrap();
    assert!((without.value - evaluation.value).abs() > 1e-3);
}
