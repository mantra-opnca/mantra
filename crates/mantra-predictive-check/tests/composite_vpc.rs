//! Issue #422: a composite item score checked by the derived-metric VPC
//! (`mantra.derived-metric-vpc-request/v1alpha2`), its assessments scored by hand here.
//!
//! The observed side scores the observed categories and each replicate the categories it drew
//! (never new draws); a non-evaluable assessment is a missing visit, counted; a score id that is an
//! endpoint, a score read as an event time, and a `v1alpha1` request with scores are refused.

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_engine::simulate::SimulationConfig;
use mantra_engine::SimulationReport;
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};
use mantra_predictive_check::derived::{DerivedMetricVpcRequest, ViewSummary};
use mantra_predictive_check::{derived_metric_vpc, VpcSources};
use serde_json::{json, Value};
use std::collections::BTreeMap;

const ITEMS: [&str; 4] = ["ORI", "NAM", "LNG", "WFD"];

fn setup(missing_row: Option<u64>) -> (ExecutableModelPlan, String, SegmentedPopulation, Value) {
    let dir = format!(
        "{}/../../examples/models/irt-adas-cog-reduced",
        env!("CARGO_MANIFEST_DIR")
    );
    let package = load_model_package(&std::fs::read(format!("{dir}/model.json")).unwrap())
        .unwrap()
        .package;
    let hash = package.semantic_hash().unwrap();
    let plan = package.compile().unwrap();
    let mut events: Value =
        serde_json::from_slice(&std::fs::read(format!("{dir}/events.json")).unwrap()).unwrap();
    if let Some(row) = missing_row {
        for r in events["records"].as_array_mut().unwrap() {
            if r["source_row"] == row {
                r.as_object_mut().unwrap().remove("value");
                r["kind"] = json!("missing_observation");
            }
        }
    }
    let document = load_event_document(&serde_json::to_vec(&events).unwrap())
        .unwrap()
        .document;
    (
        plan,
        hash,
        compile_event_document(&document).unwrap(),
        events,
    )
}

fn simulate(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    hash: &str,
) -> SimulationReport {
    mantra_engine::simulate_population_stochastic(
        plan,
        population,
        &SimulationConfig {
            seed: 4222,
            replicates: 7,
            ..SimulationConfig::default()
        },
        &RuntimePolicy::default(),
        hash,
    )
    .unwrap()
}

/// `ORI + NAM + LNG + (5 - WFD)`, on 2..10.
fn score() -> Value {
    json!({
        "schema_version": "mantra.score-definition/v1alpha1",
        "id": "MINI", "unit": "{points}", "orientation": "higher_is_worse",
        "items": [
            {"id": "ori", "endpoint": "ORI", "map": {"kind": "identity", "values": [0, 1]}},
            {"id": "nam", "endpoint": "NAM", "map": {"kind": "identity", "values": [0, 1]}},
            {"id": "lng", "endpoint": "LNG", "map": {"kind": "identity", "values": [1, 2, 3, 4]}},
            {"id": "wfd", "endpoint": "WFD", "map": {"kind": "reverse", "values": [1, 2, 3, 4]}}
        ],
        "nodes": [{"id": "t", "op": {"kind": "sum", "terms": [
            {"of": "ori"}, {"of": "nam"}, {"of": "lng"}, {"of": "wfd"}]}}],
        "output": "t",
        "support": {"kind": "lattice", "lower": 2, "upper": 10, "step": 1}
    })
}

fn hand_score(values: [f64; 4]) -> f64 {
    values[0] + values[1] + values[2] + (5.0 - values[3])
}

fn request() -> DerivedMetricVpcRequest {
    serde_json::from_value(json!({
        "schema_version": "mantra.derived-metric-vpc-request/v1alpha2",
        "scores": [score()],
        "derived": [{"endpoint": "MINI", "interpolation": "linear_trapezoid",
            "series": [{"id": "chg", "transform": {"kind": "absolute_change_from_reference",
                "reference": {"kind": "observed_schedule_value", "time": 0.0},
                "direction": "increase"}}],
            "metrics": [
                {"id": "at3", "kind": "value_at_time", "time": 3.0},
                {"id": "worse", "kind": "condition_at_time", "time": 3.0,
                 "condition": {"series": "chg", "comparison": "greater_than_or_equal",
                               "threshold": 2.0}}]}],
        "views": [
            {"kind": "distribution", "name": "at3", "metric": "at3", "quantiles": [0.5]},
            {"kind": "proportion", "name": "worse", "metric": "worse"}],
        "quantile_type": "type7",
        "interval": 0.9,
        "design_assumptions": "visits as recorded",
        "failure_policy": "keep_in_denominator"
    }))
    .unwrap()
}

fn q7(values: &[f64], p: f64) -> f64 {
    let mut v = values.to_vec();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let h = (v.len() - 1) as f64 * p;
    let lo = h.floor() as usize;
    let hi = (lo + 1).min(v.len() - 1);
    v[lo] + (h - lo as f64) * (v[hi] - v[lo])
}

/// Hand-scored assessments by subject and time, from `(subject, time, endpoint) -> value`.
fn scored(
    values: &BTreeMap<(String, u64, String), Option<f64>>,
) -> BTreeMap<(String, u64), Option<f64>> {
    let mut out = BTreeMap::new();
    for (subject, time, _) in values.keys() {
        let key = (subject.clone(), *time);
        if out.contains_key(&key) {
            continue;
        }
        let item: Vec<Option<f64>> = ITEMS
            .iter()
            .map(|e| values[&(subject.clone(), *time, e.to_string())])
            .collect();
        out.insert(
            key,
            item.iter().all(Option::is_some).then(|| {
                hand_score([
                    item[0].unwrap(),
                    item[1].unwrap(),
                    item[2].unwrap(),
                    item[3].unwrap(),
                ])
            }),
        );
    }
    out
}

fn summary_parts(
    summary: &mantra_predictive_check::derived::DerivedMetricVpcSummary,
) -> (f64, f64, usize, usize) {
    let mut at3 = None;
    let mut worse = None;
    for view in &summary.views {
        match view {
            ViewSummary::Distribution { strata, .. } => {
                at3 = Some((
                    strata[0].quantiles[0].value.observed.unwrap(),
                    strata[0].quantiles[0].value.median.unwrap(),
                ))
            }
            ViewSummary::Proportion { strata, .. } => {
                worse = Some((strata[0].held, strata[0].not_held))
            }
            _ => {}
        }
    }
    let (a, b) = at3.unwrap();
    let (h, n) = worse.unwrap();
    (a, b, h, n)
}

#[test]
fn observed_and_replicate_assessments_are_scored_from_their_own_categories() {
    let (plan, hash, population, events) = setup(None);
    let simulation = simulate(&plan, &population, &hash);
    let summary = derived_metric_vpc(
        VpcSources {
            plan: &plan,
            model_hash: &hash,
            population: &population,
            time_unit: None,
            simulation: &simulation,
            reference: None,
            frem: None,
        },
        &request(),
    )
    .unwrap();
    let observed: BTreeMap<_, _> = events["records"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|r| ITEMS.contains(&r["endpoint"].as_str().unwrap()))
        .map(|r| {
            (
                (
                    r["subject"].as_str().unwrap().to_string(),
                    r["time"].as_f64().unwrap().to_bits(),
                    r["endpoint"].as_str().unwrap().to_string(),
                ),
                r["value"].as_f64(),
            )
        })
        .collect();
    let observed = scored(&observed);
    let at = |table: &BTreeMap<(String, u64), Option<f64>>, t: f64| -> Vec<f64> {
        table
            .iter()
            .filter(|((_, time), _)| *time == t.to_bits())
            .map(|(_, v)| v.unwrap())
            .collect()
    };
    let (observed_median, simulated_median, held, not_held) = summary_parts(&summary);
    assert_eq!(observed_median, q7(&at(&observed, 3.0), 0.5));
    let base: Vec<f64> = at(&observed, 0.0);
    let follow: Vec<f64> = at(&observed, 3.0);
    let worse = base
        .iter()
        .zip(&follow)
        .filter(|(b, f)| *f - *b >= 2.0)
        .count();
    assert_eq!((held, not_held), (worse, base.len() - worse));
    // Each replicate's statistic from its drawn categories, then the median across replicates.
    let mut statistics = Vec::new();
    for replicate in 0..simulation.provenance.replicates {
        let drawn: BTreeMap<_, _> = simulation
            .records
            .iter()
            .filter(|r| r.replicate == replicate)
            .filter(|r| ITEMS.contains(&r.endpoint.as_ref().unwrap().0.as_str()))
            .map(|r| {
                (
                    (
                        r.subject.0.clone(),
                        r.time.to_bits(),
                        r.endpoint.as_ref().unwrap().0.clone(),
                    ),
                    r.simulated_observation,
                )
            })
            .collect();
        statistics.push(q7(&at(&scored(&drawn), 3.0), 0.5));
    }
    assert_eq!(simulated_median, q7(&statistics, 0.5));
    assert!(summary
        .notes
        .iter()
        .any(|n| n.contains("composite score `MINI`")
            && n.contains("120 observed assessments, 0 not evaluable;")));
}

#[test]
fn a_non_evaluable_assessment_is_a_missing_visit_counted_on_its_side() {
    // Source row 0 is subject s01's ORI at time 0.
    let (plan, hash, population, _) = setup(Some(0));
    let simulation = simulate(&plan, &population, &hash);
    let summary = derived_metric_vpc(
        VpcSources {
            plan: &plan,
            model_hash: &hash,
            population: &population,
            time_unit: None,
            simulation: &simulation,
            reference: None,
            frem: None,
        },
        &request(),
    )
    .unwrap();
    assert!(
        summary
            .notes
            .iter()
            .any(|n| n.contains("observed assessments, 1 not evaluable;")),
        "{:?}",
        summary.notes
    );
    // s01 has no baseline: its responder indicator is undecided, never `not held`.
    let (_, _, held, not_held) = summary_parts(&summary);
    assert_eq!(held + not_held, 29);
}

#[test]
fn a_score_named_like_an_endpoint_read_as_an_event_time_or_in_v1alpha1_is_refused() {
    let (plan, hash, population, _) = setup(None);
    let simulation = simulate(&plan, &population, &hash);
    let run = |request: Value| {
        derived_metric_vpc(
            VpcSources {
                plan: &plan,
                model_hash: &hash,
                population: &population,
                time_unit: None,
                simulation: &simulation,
                reference: None,
                frem: None,
            },
            &serde_json::from_value(request).unwrap(),
        )
        .unwrap_err()
    };
    let base = serde_json::to_value(request()).unwrap();
    let mut old = base.clone();
    old["schema_version"] = json!("mantra.derived-metric-vpc-request/v1alpha1");
    assert!(run(old)
        .contains("composite scores are a mantra.derived-metric-vpc-request/v1alpha2 field"));
    let mut clash = base.clone();
    clash["scores"][0]["id"] = json!("LNG");
    clash["derived"][0]["endpoint"] = json!("LNG");
    let error = run(clash);
    assert!(error.contains("has the id of an endpoint"), "{error}");
    let mut as_time = base.clone();
    as_time["derived"][0]["endpoint"] = json!("LNG");
    as_time["follow_up_ends_at"] = json!(["MINI"]);
    let error = run(as_time);
    assert!(
        error.contains("is a composite score, which has assessments, not an event time"),
        "{error}"
    );
}
