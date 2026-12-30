//! Issue #422: derived metrics of a composite item score (`mantra.derived-metric-request/v1alpha3`)
//! held to the hand-enumeration oracle (`mantra-reference`'s `composite_score.rs`).
//!
//! Each check fails under the plausible wrong implementation it names: the score of the items'
//! expected values for the expected score, an indicator of the expected score for a tail
//! probability, a baseline and follow-up drawn as if unrelated (or the expected change thresholded)
//! for a responder probability, or a realised score off the instrument's lattice.

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_engine::derived_metrics::{
    compute_derived_metrics, DerivedMetricReport, DerivedMetricRequest, MetricOutput, MetricStatus,
};
use mantra_model::score_definition::ScoreDefinition;
use mantra_model::{load_model_package, ExecutableModelPlan, ResidualError, RuntimePolicy};
use mantra_reference::composite_score::{
    bernoulli_logit, ordered_logistic_masses, reference_difference, reference_item_scores,
    reference_score_law, ReferenceItem,
};
use serde_json::{json, Value};

const TIMES: [f64; 3] = [0.0, 0.5, 1.0];

fn example(name: &str) -> String {
    format!(
        "{}/../../examples/models/{name}",
        env!("CARGO_MANIFEST_DIR")
    )
}

/// The ADAS model and the first two subjects of its events.
fn adas() -> (ExecutableModelPlan, SegmentedPopulation) {
    let dir = example("irt-adas-cog-reduced");
    let plan = load_model_package(&std::fs::read(format!("{dir}/model.json")).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap();
    let mut events: Value =
        serde_json::from_slice(&std::fs::read(format!("{dir}/events.json")).unwrap()).unwrap();
    let records = events["records"].as_array_mut().unwrap();
    records.retain(|r| r["subject"] == "s01" || r["subject"] == "s02");
    let document = load_event_document(&serde_json::to_vec(&events).unwrap())
        .unwrap()
        .document;
    (plan, compile_event_document(&document).unwrap())
}

fn score() -> Value {
    json!({
        "schema_version": "mantra.score-definition/v1alpha1",
        "id": "ADAS_REDUCED",
        "unit": "{points}",
        "orientation": "higher_is_worse",
        "items": [
            {"id": "ori", "endpoint": "ORI", "map": {"kind": "identity", "values": [0, 1]}},
            {"id": "nam", "endpoint": "NAM", "map": {"kind": "identity", "values": [0, 1]}},
            {"id": "cmd", "endpoint": "CMD", "map": {"kind": "table",
                "scores": [{"value": 0, "score": 0}, {"value": 1, "score": 2}]}},
            {"id": "prx", "endpoint": "PRX", "map": {"kind": "identity", "values": [0, 1]}},
            {"id": "lng", "endpoint": "LNG", "map": {"kind": "identity", "values": [1, 2, 3, 4]}},
            {"id": "wfd", "endpoint": "WFD", "map": {"kind": "reverse", "values": [1, 2, 3, 4]}}
        ],
        "nodes": [{"id": "total", "op": {"kind": "sum", "offset": -2, "terms": [
            {"of": "ori"}, {"of": "nam"}, {"of": "cmd"}, {"of": "prx"}, {"of": "lng"},
            {"of": "wfd"}]}}],
        "output": "total",
        "support": {"kind": "lattice", "lower": 0, "upper": 13, "step": 1}
    })
}

fn request(trajectory: Value, series: Value, metrics: Value) -> DerivedMetricRequest {
    serde_json::from_value(json!({
        "schema_version": "mantra.derived-metric-request/v1alpha3",
        "target": {"composite": score()},
        "trajectory": trajectory,
        "series": series,
        "metrics": metrics,
        "population": {"kind": "typical"},
    }))
    .unwrap()
}

fn sampled() -> Value {
    json!({"kind": "sampled_prediction", "times": TIMES, "interpolation": "linear_trapezoid"})
}

fn run(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    request: &DerivedMetricRequest,
) -> mantra_types::Result<DerivedMetricReport> {
    compute_derived_metrics(plan, population, request, &RuntimePolicy::default(), "hash")
}

/// Each item endpoint's typical prediction at `TIMES` for subject `s01`, read by an endpoint
/// request (the kernel is not what is checked here).
fn predictions(plan: &ExecutableModelPlan, population: &SegmentedPopulation) -> Vec<Vec<f64>> {
    ["ORI", "NAM", "CMD", "PRX", "LNG", "WFD"]
        .iter()
        .map(|endpoint| {
            let request: DerivedMetricRequest = serde_json::from_value(json!({
                "schema_version": "mantra.derived-metric-request/v1alpha2",
                "target": {"endpoint": endpoint},
                "trajectory": sampled(),
                "metrics": [{"id": "p", "kind": "series_values", "times": TIMES}],
                "population": {"kind": "typical"},
            }))
            .unwrap();
            let report = run(plan, population, &request).unwrap();
            match &report.results[0].metrics[0].output {
                Some(MetricOutput::TimeSeries { points }) => {
                    points.iter().map(|p| p.value.unwrap()).collect()
                }
                other => panic!("{other:?}"),
            }
        })
        .collect()
}

fn parameter(plan: &ExecutableModelPlan, endpoint: &str, id: &str) -> f64 {
    let index = plan
        .endpoints
        .iter()
        .position(|e| e.id.0 == endpoint)
        .unwrap();
    let ResidualError::Custom(custom) = plan.endpoint_residual(index) else {
        panic!("{endpoint}");
    };
    let k = custom.parameter_ids.iter().position(|p| p.0 == id).unwrap();
    custom.parameter_values[k]
}

/// The oracle's items at the predictions of schedule time `k`.
fn oracle_items(
    plan: &ExecutableModelPlan,
    definition: &ScoreDefinition,
    predictions: &[Vec<f64>],
    k: usize,
) -> Vec<ReferenceItem> {
    definition
        .items
        .iter()
        .zip(predictions)
        .map(|(item, p)| {
            let eta = p[k];
            let endpoint = item.endpoint.0.as_str();
            let masses: Vec<(f64, f64)> = if matches!(endpoint, "LNG" | "WFD") {
                let c1 = parameter(plan, endpoint, &format!("C1_{endpoint}"));
                let d2 = parameter(plan, endpoint, &format!("D2_{endpoint}"));
                let d3 = parameter(plan, endpoint, &format!("D3_{endpoint}"));
                ordered_logistic_masses(eta, &[c1, c1 + d2, c1 + d2 + d3])
                    .into_iter()
                    .enumerate()
                    .map(|(m, q)| ((m + 1) as f64, q))
                    .collect()
            } else {
                vec![
                    (0.0, 1.0 - bernoulli_logit(eta)),
                    (1.0, bernoulli_logit(eta)),
                ]
            };
            reference_item_scores(&item.map)
                .into_iter()
                .map(|(value, s)| {
                    (
                        value,
                        s,
                        masses.iter().find(|m| m.0 == value).map_or(0.0, |m| m.1),
                    )
                })
                .collect()
        })
        .collect()
}

fn scalar(report: &DerivedMetricReport, id: &str) -> f64 {
    let metric = report.results[0]
        .metrics
        .iter()
        .find(|m| m.id == id)
        .unwrap();
    assert_eq!(metric.status, MetricStatus::Ok, "{id}: {metric:?}");
    match &metric.output {
        Some(MetricOutput::Scalar { value, .. }) => *value,
        other => panic!("{id}: {other:?}"),
    }
}

fn series(report: &DerivedMetricReport, id: &str) -> Vec<f64> {
    let metric = report.results[0]
        .metrics
        .iter()
        .find(|m| m.id == id)
        .unwrap();
    match &metric.output {
        Some(MetricOutput::TimeSeries { points }) => {
            points.iter().map(|p| p.value.unwrap()).collect()
        }
        other => panic!("{id}: {other:?}"),
    }
}

#[test]
fn the_expected_score_tails_and_responder_probability_are_the_oracle_laws() {
    let (plan, population) = adas();
    let definition: ScoreDefinition = serde_json::from_value(score()).unwrap();
    let request = request(
        sampled(),
        json!([{"id": "change", "transform": {"kind": "absolute_change_from_reference",
            "reference": {"kind": "trajectory_value", "time": 0.0}, "direction": "increase"}}]),
        json!([
            {"id": "expected", "kind": "series_values", "times": TIMES},
            {"id": "expected_change", "series": "change", "kind": "series_values", "times": TIMES},
            {"id": "high", "kind": "probability_of_condition", "time": 1.0,
             "condition": {"comparison": "greater_than_or_equal", "threshold": 5.0}},
            {"id": "responder", "kind": "probability_of_condition", "time": 1.0,
             "condition": {"series": "change", "comparison": "greater_than_or_equal",
                           "threshold": 2.0}}
        ]),
    );
    let report = run(&plan, &population, &request).unwrap();
    assert_eq!(report.endpoint_id.0, "ADAS_REDUCED");
    let predictions = predictions(&plan, &population);
    let laws: Vec<Vec<(f64, f64)>> = (0..TIMES.len())
        .map(|k| {
            reference_score_law(
                &definition,
                &oracle_items(&plan, &definition, &predictions, k),
            )
        })
        .collect();
    let mean = |law: &[(f64, f64)]| law.iter().map(|(v, p)| v * p).sum::<f64>();
    let expected = series(&report, "expected");
    for (k, law) in laws.iter().enumerate() {
        assert!(
            (expected[k] - mean(law)).abs() < 1e-12,
            "E[T({})] = {} against {}",
            TIMES[k],
            expected[k],
            mean(law)
        );
    }
    // The expected change is the difference of expectations.
    let change = series(&report, "expected_change");
    assert!((change[2] - (mean(&laws[2]) - mean(&laws[0]))).abs() < 1e-12);
    let tail = |law: &[(f64, f64)], c: f64| -> f64 {
        law.iter()
            .filter(|(v, _)| *v >= c - 1e-9)
            .map(|(_, p)| p)
            .sum()
    };
    let high = scalar(&report, "high");
    assert!((high - tail(&laws[2], 5.0)).abs() < 1e-13);
    // Not the indicator of the expected score.
    let indicator = if expected[2] >= 5.0 { 1.0 } else { 0.0 };
    assert!(
        high > 0.05 && high < 0.95 && (high - indicator).abs() > 0.05,
        "{high}"
    );
    let responder = scalar(&report, "responder");
    let oracle = tail(&reference_difference(&laws[2], &laws[0]), 2.0);
    assert!(
        (responder - oracle).abs() < 1e-13,
        "{responder} against {oracle}"
    );
    // Thresholding the expected change is a different number.
    assert!(
        change[2] < 2.0 && responder > 0.05,
        "{} {responder}",
        change[2]
    );
}

#[test]
fn a_drawn_assessment_scores_drawn_items_on_the_lattice_and_averages_to_the_expected_score() {
    let (plan, population) = adas();
    let draws = 4000;
    let observed = request(
        json!({"kind": "observed_outcome", "times": TIMES, "interpolation": "linear_trapezoid",
               "noise_draws": draws, "seed": 422}),
        json!([]),
        json!([{"id": "at_one", "kind": "value_at_time", "time": 1.0}]),
    );
    let report = run(&plan, &population, &observed).unwrap();
    let values: Vec<f64> = report
        .results
        .iter()
        .filter(|r| r.subject.0 == "s01")
        .map(|r| match &r.metrics[0].output {
            Some(MetricOutput::Scalar { value, .. }) => *value,
            other => panic!("{other:?}"),
        })
        .collect();
    assert_eq!(values.len(), draws);
    assert!(values
        .iter()
        .all(|v| *v == v.round() && (0.0..=13.0).contains(v)));
    let sampled = run(
        &plan,
        &population,
        &request(
            sampled(),
            json!([]),
            json!([{"id": "at_one", "kind": "value_at_time", "time": 1.0}]),
        ),
    )
    .unwrap();
    let expected = scalar(&sampled, "at_one");
    let average = values.iter().sum::<f64>() / draws as f64;
    let sd = (values.iter().map(|v| (v - average).powi(2)).sum::<f64>() / draws as f64).sqrt();
    assert!(
        (average - expected).abs() < 4.0 * sd / (draws as f64).sqrt(),
        "{average} against {expected}"
    );
    // The same seed draws the same assessments.
    let again = run(&plan, &population, &observed).unwrap();
    assert_eq!(
        serde_json::to_value(&again.results).unwrap(),
        serde_json::to_value(&report.results).unwrap()
    );
}

#[test]
fn what_a_composite_target_cannot_mean_is_refused_by_name() {
    let (plan, population) = adas();
    let refused =
        |request: DerivedMetricRequest| run(&plan, &population, &request).unwrap_err().to_string();
    let continuous = request(
        json!({"kind": "continuous_prediction", "window": {"start": 0.0, "end": 1.0}}),
        json!([]),
        json!([{"id": "m", "kind": "maximum"}]),
    );
    assert!(refused(continuous).contains("has no continuous trajectory"));
    let mut old = request(
        sampled(),
        json!([]),
        json!([{"id": "m", "kind": "value_at_time", "time": 1.0}]),
    );
    old.schema_version = "mantra.derived-metric-request/v1alpha2".into();
    assert!(refused(old).contains("is a mantra.derived-metric-request/v1alpha3 field"));
    let relative = request(
        sampled(),
        json!([{"id": "rel", "transform": {"kind": "relative_change_from_reference",
            "reference": {"kind": "trajectory_value", "time": 0.0}, "direction": "increase"}}]),
        json!([{"id": "p", "kind": "probability_of_condition", "time": 1.0,
                "condition": {"series": "rel", "comparison": "greater_than", "threshold": 0.1}}]),
    );
    assert!(refused(relative).contains("cannot name a derived series"));
    let unknown_endpoint = {
        let mut document = serde_json::to_value(request(
            sampled(),
            json!([]),
            json!([{"id": "m", "kind": "value_at_time", "time": 1.0}]),
        ))
        .unwrap();
        document["target"]["composite"]["items"][0]["endpoint"] = json!("NOPE");
        serde_json::from_value::<DerivedMetricRequest>(document).unwrap()
    };
    assert!(refused(unknown_endpoint).contains("which the model does not declare"));
    // A hidden-Markov endpoint's records share a path: no per-record law to score.
    let hmm =
        load_model_package(&std::fs::read(format!("{}/model.json", example("hmm-fev1"))).unwrap())
            .unwrap()
            .package
            .compile()
            .unwrap();
    let id = hmm.endpoints[0].id.0.clone();
    let mut document = serde_json::to_value(request(
        sampled(),
        json!([]),
        json!([{"id": "m", "kind": "value_at_time", "time": 1.0}]),
    ))
    .unwrap();
    document["target"]["composite"]["items"] =
        json!([{"id": "f", "endpoint": id, "map": {"kind": "identity", "values": [0, 1]}}]);
    document["target"]["composite"]["nodes"] = json!([]);
    document["target"]["composite"]["output"] = json!("f");
    document["target"]["composite"]["support"] = json!({"kind": "bounded", "lower": 0, "upper": 1});
    let error = run(
        &hmm,
        &population,
        &serde_json::from_value::<DerivedMetricRequest>(document).unwrap(),
    )
    .unwrap_err()
    .to_string();
    assert!(
        error.contains("scored with their subject (a hidden-Markov path"),
        "{error}"
    );
}

/// The oracle's items at one assessment's records: the record's own prediction for each item.
fn oracle_items_at(
    plan: &ExecutableModelPlan,
    definition: &ScoreDefinition,
    predictions: &[f64],
) -> Vec<ReferenceItem> {
    let columns: Vec<Vec<f64>> = predictions.iter().map(|p| vec![*p]).collect();
    oracle_items(plan, definition, &columns, 0)
}

#[test]
fn a_simulation_is_scored_from_its_own_draws_with_its_expected_score_and_item_lineage() {
    use mantra_engine::composite_score::{score_simulation, ScoreBudget};
    use mantra_engine::simulate::SimulationConfig;
    use mantra_model::score_definition::{AssessmentStatus, ItemState};
    use mantra_reference::composite_score::reference_score_value;
    let (plan, population) = adas();
    let definition: ScoreDefinition = serde_json::from_value(score()).unwrap();
    let compiled = definition.compile(&plan).unwrap();
    let mut report = mantra_engine::simulate_population_stochastic(
        &plan,
        &population,
        &SimulationConfig {
            seed: 4221,
            replicates: 3,
            ..SimulationConfig::default()
        },
        &RuntimePolicy::default(),
        "hash",
    )
    .unwrap();
    let scored = score_simulation(&plan, &compiled, &report, ScoreBudget::default(), None).unwrap();
    assert_eq!(scored.counts.non_evaluable, 0);
    assert!(scored.counts.complete > 10);
    let endpoints = ["ORI", "NAM", "CMD", "PRX", "LNG", "WFD"];
    for row in &scored.assessments {
        let records: Vec<_> = endpoints
            .iter()
            .map(|e| {
                report
                    .records
                    .iter()
                    .find(|r| {
                        Some(r.replicate) == row.replicate
                            && r.subject.0 == row.subject
                            && r.time == row.time
                            && r.endpoint.as_ref().unwrap().0 == *e
                    })
                    .unwrap()
            })
            .collect();
        // The realised score is the oracle's score of the drawn categories.
        let scores: Vec<f64> = definition
            .items
            .iter()
            .zip(&records)
            .map(|(item, r)| {
                let value = r.simulated_observation.unwrap();
                reference_item_scores(&item.map)
                    .into_iter()
                    .find(|(v, _)| *v == value)
                    .unwrap()
                    .1
            })
            .collect();
        assert_eq!(row.value, Some(reference_score_value(&definition, &scores)));
        for (item, r) in row.items.iter().zip(&records) {
            assert_eq!(item.source_row, Some(r.source_row));
        }
        // The expected score is the oracle's mean at the records' own predictions.
        let predictions: Vec<f64> = records.iter().map(|r| r.prediction).collect();
        let law = reference_score_law(
            &definition,
            &oracle_items_at(&plan, &definition, &predictions),
        );
        let mean: f64 = law.iter().map(|(v, p)| v * p).sum();
        assert!((row.expected.unwrap() - mean).abs() < 1e-12);
    }
    // A missing item record makes its assessment non-evaluable, naming the item's state; a second
    // record of an item at one time is refused, naming both rows.
    let target = report
        .records
        .iter()
        .position(|r| r.replicate == 0 && r.endpoint.as_ref().unwrap().0 == "LNG")
        .unwrap();
    report.records[target].record_state = mantra_engine::PredictionRecordState::Missing;
    let rescored =
        score_simulation(&plan, &compiled, &report, ScoreBudget::default(), None).unwrap();
    assert_eq!(rescored.counts.non_evaluable, 1);
    let row = rescored
        .assessments
        .iter()
        .find(|r| r.status == AssessmentStatus::NonEvaluable)
        .unwrap();
    assert_eq!(row.value, None);
    assert_eq!(row.items[4].state, Some(ItemState::Missing));
    let mut duplicate = report.records[target].clone();
    duplicate.source_row = 99_999;
    report.records.push(duplicate);
    let error = score_simulation(&plan, &compiled, &report, ScoreBudget::default(), None)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("has two records at time") && error.contains("99999"),
        "{error}"
    );
}

#[test]
fn a_request_a_composite_target_cannot_carry_is_refused_before_any_evaluation() {
    let (plan, population) = adas();
    let refused =
        |request: DerivedMetricRequest| run(&plan, &population, &request).unwrap_err().to_string();
    let base = || {
        request(
            sampled(),
            json!([]),
            json!([{"id": "m", "kind": "value_at_time", "time": 1.0}]),
        )
    };
    let mut unknown = base();
    unknown.schema_version = "mantra.derived-metric-request/v9".into();
    let error = refused(unknown);
    assert!(
        error.contains(
            "unsupported derived-metric request schema version mantra.derived-metric-request/v9"
        ),
        "{error}"
    );
    let mut periodic = base();
    periodic.regimen = Some(
        serde_json::from_value(json!({
            "cycle": [{"kind": "dose", "offset": 0.0, "administration": "extravascular",
                       "amount": 1.0}],
            "period": 1.0,
            "burn_in": {"kind": "fixed_cycles", "count": 2}
        }))
        .unwrap(),
    );
    // The periodic layer reads one endpoint; a composite target names none.
    assert_eq!(
        periodic
            .target
            .endpoint("a periodic regimen")
            .unwrap_err()
            .to_string(),
        mantra_types::MantraError::Unsupported(
            "a periodic regimen is not defined for a composite-score target (`ADAS_REDUCED`): it \
             reads one endpoint's trajectory"
                .into()
        )
        .to_string()
    );
    let error = refused(periodic);
    assert!(
        error.contains(
            "a periodic regimen is not defined for a composite-score target (`ADAS_REDUCED`): it \
             certifies one endpoint's steady state"
        ),
        "{error}"
    );
    let with_target = |target: Value| {
        let mut document = serde_json::to_value(base()).unwrap();
        document["target"]
            .as_object_mut()
            .unwrap()
            .extend(target.as_object().unwrap().clone());
        serde_json::from_value::<DerivedMetricRequest>(document).unwrap()
    };
    let error = refused(with_target(json!({"monte_carlo": {"draws": 0, "seed": 1}})));
    assert!(
        error.contains("a composite target's monte_carlo needs at least one draw"),
        "{error}"
    );
    let error = refused(with_target(json!({"enumeration_limit": 0})));
    assert!(
        error.contains("a composite target's enumeration_limit must be at least one"),
        "{error}"
    );
    let error = refused(request(sampled(), json!([]), json!([])));
    assert!(
        error.contains("a derived-metric request needs at least one metric"),
        "{error}"
    );
    // Reporting limits are declared on one endpoint's values, not on a score's categories.
    let error = refused(request(
        json!({"kind": "observed_outcome", "times": TIMES, "interpolation": "linear_trapezoid",
               "noise_draws": 2, "seed": 1, "censoring": {"lloq": 1.0, "policy": "keep_value"}}),
        json!([]),
        json!([{"id": "m", "kind": "value_at_time", "time": 1.0}]),
    ));
    assert!(
        error.contains(
            "composite score `ADAS_REDUCED`: reporting-limit censoring of an observed_outcome is \
             declared on one endpoint's values; a score's items are scored by category"
        ),
        "{error}"
    );
    // No decision gradient is propagated through a score's law.
    let seeded = plan.with_decision_seeds(mantra_model::DecisionSeedLayout {
        dimension: 1,
        fields: Default::default(),
        regimen: None,
    });
    let error = run(&seeded, &population, &base()).unwrap_err().to_string();
    assert!(
        error.contains("decision sensitivities of a composite score are not built"),
        "{error}"
    );
}

#[test]
fn a_decreasing_responder_reads_the_law_of_the_baseline_minus_the_follow_up() {
    let (plan, population) = adas();
    let definition: ScoreDefinition = serde_json::from_value(score()).unwrap();
    let report = run(
        &plan,
        &population,
        &request(
            sampled(),
            json!([{"id": "drop", "transform": {"kind": "absolute_change_from_reference",
                "reference": {"kind": "trajectory_value", "time": 0.0}, "direction": "decrease"}},
                {"id": "avg", "transform": {"kind": "relative_change_from_reference",
                "reference": {"kind": "trajectory_value", "time": 0.0}, "direction": "increase"}}]),
            json!([
                {"id": "improved", "kind": "probability_of_condition", "time": 1.0,
                 "condition": {"series": "drop", "comparison": "greater_than_or_equal",
                               "threshold": 1.0}},
                {"id": "relative", "series": "avg", "kind": "series_values", "times": TIMES}
            ]),
        ),
    )
    .unwrap();
    let predictions = predictions(&plan, &population);
    let law = |k: usize| {
        reference_score_law(
            &definition,
            &oracle_items(&plan, &definition, &predictions, k),
        )
    };
    let oracle: f64 = reference_difference(&law(0), &law(2))
        .iter()
        .filter(|(v, _)| *v >= 1.0 - 1e-9)
        .map(|(_, p)| p)
        .sum();
    let improved = scalar(&report, "improved");
    assert!(
        (improved - oracle).abs() < 1e-13,
        "{improved} against {oracle}"
    );
    // Not the increasing change's tail.
    let worsened: f64 = reference_difference(&law(2), &law(0))
        .iter()
        .filter(|(v, _)| *v >= 1.0 - 1e-9)
        .map(|(_, p)| p)
        .sum();
    assert!((improved - worsened).abs() > 1e-3, "{improved} {worsened}");
    // A relative change of the expected score is a series of expectations, read as such.
    let mean = |law: &[(f64, f64)]| law.iter().map(|(v, p)| v * p).sum::<f64>();
    let relative = series(&report, "relative");
    assert!((relative[2] - (mean(&law(2)) - mean(&law(0))) / mean(&law(0))).abs() < 1e-12);
}

/// The score with an item interaction: not affine, 256 joint outcomes.
fn nonlinear_score() -> Value {
    let mut score = score();
    score["nodes"] = json!([
        {"id": "interaction", "op": {"kind": "product", "factors": ["ori", "lng"]}},
        {"id": "total", "op": {"kind": "sum", "terms": [
            {"of": "interaction"}, {"of": "nam"}, {"of": "cmd"}, {"of": "prx"}, {"of": "wfd"}]}}
    ]);
    score["support"] = json!({"kind": "lattice", "lower": 0, "upper": 13, "step": 1});
    score
}

#[test]
fn a_declared_monte_carlo_score_law_is_named_in_every_metric_it_reaches() {
    let (plan, population) = adas();
    let metrics = json!([
        {"id": "at_one", "kind": "value_at_time", "time": 1.0},
        {"id": "high", "kind": "probability_of_condition", "time": 1.0,
         "condition": {"comparison": "greater_than_or_equal", "threshold": 5.0}}
    ]);
    let with_target = |target: Value| {
        let mut document =
            serde_json::to_value(request(sampled(), json!([]), metrics.clone())).unwrap();
        document["target"] = target;
        serde_json::from_value::<DerivedMetricRequest>(document).unwrap()
    };
    let exact = run(
        &plan,
        &population,
        &with_target(json!({"composite": nonlinear_score()})),
    )
    .unwrap();
    let draws = 4000;
    let estimated = run(
        &plan,
        &population,
        &with_target(
            json!({"composite": nonlinear_score(), "enumeration_limit": 10,
                            "monte_carlo": {"draws": draws, "seed": 4229}}),
        ),
    )
    .unwrap();
    let metric = |report: &DerivedMetricReport, id: &str| {
        report.results[0]
            .metrics
            .iter()
            .find(|m| m.id == id)
            .unwrap()
            .clone()
    };
    for id in ["at_one", "high"] {
        let reason = &metric(&estimated, id).certificate.termination_reason;
        assert!(reason.ends_with(":monte_carlo_score_law"), "{id}: {reason}");
        assert!(!metric(&exact, id)
            .certificate
            .termination_reason
            .contains("monte_carlo"));
    }
    match &metric(&estimated, "high").output {
        Some(MetricOutput::Scalar { basis, .. }) => {
            assert_eq!(basis.as_deref(), Some("monte_carlo_score_law"))
        }
        other => panic!("{other:?}"),
    }
    // The estimate is of the same law: within Monte Carlo error of the exact expectation (the
    // score spans 13 points, so its standard deviation is at most 6.5), and not equal to it.
    let (e, m) = (scalar(&exact, "at_one"), scalar(&estimated, "at_one"));
    assert!((e - m).abs() < 4.0 * 6.5 / (draws as f64).sqrt(), "{e} {m}");
    assert_ne!(e, m);
    // Without a declared estimator the score is refused past the limit.
    let error = run(
        &plan,
        &population,
        &with_target(json!({"composite": nonlinear_score(), "enumeration_limit": 10})),
    )
    .unwrap_err()
    .to_string();
    assert!(
        error.contains("has 256 joint item outcomes, past the enumeration limit of 10"),
        "{error}"
    );
}

#[test]
fn a_simulation_score_keeps_failures_proration_and_a_declared_refusal_of_its_expectation() {
    use mantra_engine::composite_score::{score_simulation, ScoreBudget, UnscoredSubject};
    use mantra_engine::simulate::{SimulationConfig, SimulationErrorKind, SimulationFailure};
    use mantra_model::score_definition::{AssessmentStatus, ItemState};
    let (plan, population) = adas();
    let mut document = score();
    document["incomplete"] = json!({"kind": "prorate", "minimum_answered": 5});
    let prorating = serde_json::from_value::<ScoreDefinition>(document)
        .unwrap()
        .compile(&plan)
        .unwrap();
    let mut report = mantra_engine::simulate_population_stochastic(
        &plan,
        &population,
        &SimulationConfig {
            seed: 4222,
            replicates: 1,
            ..SimulationConfig::default()
        },
        &RuntimePolicy::default(),
        "hash",
    )
    .unwrap();
    // A posterior predictive simulation's replicates are not drawn at the plan's parameters.
    let refused = score_simulation(
        &plan,
        &prorating,
        &report,
        ScoreBudget::default(),
        Some("posterior predictive replicates"),
    )
    .unwrap();
    assert_eq!(
        refused.expected_unavailable.as_deref(),
        Some("posterior predictive replicates")
    );
    assert!(!refused.assessments.is_empty());
    assert!(refused.assessments.iter().all(|a| a.expected.is_none()));
    assert_eq!(refused.counts.complete, refused.assessments.len());

    // One item missing at one assessment is prorated; one item record gone from another leaves
    // it non-evaluable, with no expected score (the item has no prediction there).
    let lng = |time: f64| {
        report
            .records
            .iter()
            .position(|r| {
                r.subject.0 == "s01" && r.time == time && r.endpoint.as_ref().unwrap().0 == "LNG"
            })
            .unwrap()
    };
    let (missing, gone) = (lng(1.0), lng(2.0));
    report.records[missing].record_state = mantra_engine::PredictionRecordState::Missing;
    report.records.remove(gone);
    report.failures.push(SimulationFailure {
        replicate: 0,
        subject: mantra_types::SubjectId("s99".into()),
        error_kind: SimulationErrorKind::PredictionFailed,
        message: "the solver stopped".into(),
        eta: None,
    });
    let scored =
        score_simulation(&plan, &prorating, &report, ScoreBudget::default(), None).unwrap();
    assert_eq!(scored.expected_unavailable, None);
    assert_eq!(scored.counts.prorated, 2);
    assert_eq!(scored.counts.non_evaluable, 0);
    let at = |time: f64| {
        scored
            .assessments
            .iter()
            .find(|a| a.subject == "s01" && a.time == time)
            .unwrap()
    };
    assert_eq!(at(1.0).status, AssessmentStatus::Prorated);
    assert_eq!(at(1.0).items[4].state, Some(ItemState::Missing));
    assert!(at(1.0).expected.is_some());
    assert_eq!(at(2.0).status, AssessmentStatus::Prorated);
    assert_eq!(at(2.0).items[4].state, Some(ItemState::Absent));
    assert_eq!(at(2.0).items[4].source_row, None);
    assert_eq!(at(2.0).expected, None);
    assert!(at(0.0).expected.is_some());
    assert_eq!(
        scored.failures,
        vec![UnscoredSubject {
            replicate: 0,
            subject: "s99".into(),
            reason: "the solver stopped".into(),
        }]
    );
}

#[test]
fn observed_assessments_are_scored_from_the_recorded_items_alone() {
    use mantra_engine::composite_score::score_events;
    use mantra_model::score_definition::AssessmentStatus;
    let dir = example("irt-adas-cog-reduced");
    let plan = load_model_package(&std::fs::read(format!("{dir}/model.json")).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap();
    let mut events: Value =
        serde_json::from_slice(&std::fs::read(format!("{dir}/events.json")).unwrap()).unwrap();
    let records = events["records"].as_array_mut().unwrap();
    // s02 keeps no ORI or NAM record: it has no assessment of a score of those two.
    records.retain(|r| {
        r["subject"] == "s01"
            || (r["subject"] == "s02" && r["endpoint"] != "ORI" && r["endpoint"] != "NAM")
    });
    let expected: Vec<(f64, f64)> = [0.0, 1.0, 2.0, 3.0]
        .iter()
        .map(|t| {
            let value = |endpoint: &str| {
                records
                    .iter()
                    .find(|r| r["endpoint"] == endpoint && r["time"].as_f64() == Some(*t))
                    .unwrap()["value"]
                    .as_f64()
                    .unwrap()
            };
            (*t, value("ORI") + value("NAM"))
        })
        .collect();
    let population = compile_event_document(
        &load_event_document(&serde_json::to_vec(&events).unwrap())
            .unwrap()
            .document,
    )
    .unwrap();
    let mut document = score();
    document["items"] = json!([
        {"id": "ori", "endpoint": "ORI", "map": {"kind": "identity", "values": [0, 1]}},
        {"id": "nam", "endpoint": "NAM", "map": {"kind": "identity", "values": [0, 1]}}
    ]);
    document["nodes"] = json!([{"id": "total", "op": {"kind": "sum", "terms": [
        {"of": "ori"}, {"of": "nam"}]}}]);
    document["support"] = json!({"kind": "lattice", "lower": 0, "upper": 2, "step": 1});
    let score = serde_json::from_value::<ScoreDefinition>(document)
        .unwrap()
        .compile(&plan)
        .unwrap();
    let report = score_events(&plan, &score, &population, "adas", "digest").unwrap();
    assert_eq!(report.source, "events");
    assert_eq!(report.model_id.0, "adas");
    assert_eq!(report.counts.complete, 4);
    let got: Vec<(f64, f64)> = report
        .assessments
        .iter()
        .map(|a| {
            assert_eq!(a.subject, "s01");
            assert_eq!(a.status, AssessmentStatus::Complete);
            assert_eq!(a.expected, None);
            (a.time, a.value.unwrap())
        })
        .collect();
    assert_eq!(got, expected);
    assert!(report
        .expected_unavailable
        .unwrap()
        .starts_with("observed assessments"));
}
