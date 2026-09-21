//! Shared scenarios for the hidden-Markov likelihood checks (issue #82, stage 7): the models, the
//! independent all-paths oracle, and subject builders. The oracle enumerates every state path in
//! natural scale from the parameter values alone, so it shares no code with the forward recursion.

#![allow(dead_code)]

use mantra_data::{compile_event_document, load_event_document, SubjectEvents};
use mantra_model::{load_model_package, DistributionFamily as F, ExecutableModelPlan};
use mantra_reference::distributions::reference_log_density;
use serde_json::{json, Value};

/// What a state emits in the oracle.
#[derive(Clone, Debug)]
pub enum Emission {
    /// `Poisson(exp(prediction + shift))`.
    Poisson { shift: f64 },
    /// `Poisson(prediction + shift)` (identity link).
    PoissonIdentity { shift: f64 },
    /// Zero-inflated: a point mass at 0 beside `Poisson(exp(prediction + shift))` with relative
    /// logit `weight_logit` for the Poisson component.
    ZeroInflated { shift: f64, weight_logit: f64 },
}

/// The oracle's view of a chain: relative logits (reference target = 0) and emissions.
#[derive(Clone, Debug)]
pub struct Oracle {
    pub initial_logits: Vec<f64>,
    pub transition_logits: Vec<Vec<f64>>,
    pub emissions: Vec<Emission>,
}

fn softmax(logits: &[f64]) -> Vec<f64> {
    let z: f64 = logits.iter().map(|l| l.exp()).sum();
    logits.iter().map(|l| l.exp() / z).collect()
}

fn poisson_pmf(y: f64, lambda: f64) -> f64 {
    reference_log_density(F::Poisson, y, &[lambda])
        .unwrap()
        .exp()
}

impl Oracle {
    pub fn states(&self) -> usize {
        self.initial_logits.len()
    }

    fn emission_pmf(&self, state: usize, prediction: f64, y: f64) -> f64 {
        match self.emissions[state] {
            Emission::Poisson { shift } => poisson_pmf(y, (prediction + shift).exp()),
            Emission::PoissonIdentity { shift } => poisson_pmf(y, prediction + shift),
            Emission::ZeroInflated {
                shift,
                weight_logit,
            } => {
                let w = softmax(&[0.0, weight_logit])[1];
                let pois = poisson_pmf(y, (prediction + shift).exp());
                if y == 0.0 {
                    (1.0 - w) + w * pois
                } else {
                    w * pois
                }
            }
        }
    }

    /// `-ln sum over all state paths` of the joint probability of `counts` at `predictions`.
    pub fn nll(&self, predictions: &[f64], counts: &[f64]) -> f64 {
        let k = self.states();
        let t = predictions.len();
        assert_eq!(t, counts.len());
        if t == 0 {
            return 0.0;
        }
        let initial = softmax(&self.initial_logits);
        let rows: Vec<Vec<f64>> = self.transition_logits.iter().map(|r| softmax(r)).collect();
        let mut total = 0.0;
        let mut path = vec![0usize; t];
        loop {
            let mut p = initial[path[0]];
            for i in 1..t {
                p *= rows[path[i - 1]][path[i]];
            }
            for i in 0..t {
                p *= self.emission_pmf(path[i], predictions[i], counts[i]);
            }
            total += p;
            let mut digit = t;
            loop {
                if digit == 0 {
                    return -total.ln();
                }
                digit -= 1;
                path[digit] += 1;
                if path[digit] < k {
                    break;
                }
                path[digit] = 0;
            }
        }
    }
}

fn real(id: &str, value: f64) -> Value {
    json!({"id": id, "value": value, "unit": {"symbol": "1"}, "domain": "real", "role": "residual"})
}

fn residual(id: &str) -> Value {
    json!({"residual": {"id": id}})
}

fn constant(value: f64) -> Value {
    json!({"constant": {"value": value}})
}

fn poisson_emission(shift: Value) -> Value {
    json!({"kind": "distribution", "family": "poisson",
        "parameters": {"lambda": {"shifted": {"link": "log", "shift": shift}}}})
}

/// A scenario: the compiled plan and the oracle that must agree with it.
pub struct Scenario {
    pub name: &'static str,
    pub plan: ExecutableModelPlan,
    pub oracle: Oracle,
}

pub fn plan_from(residuals: Vec<Value>, likelihood: Value) -> ExecutableModelPlan {
    let mut document: Value = serde_json::from_slice(include_bytes!(
        "../../../../validation/custom_likelihood/fixtures/one_compartment_negative_binomial.model.json"
    ))
    .unwrap();
    let science = &mut document["scientific_model"];
    let parameters = science["parameters"].as_array_mut().unwrap();
    parameters.retain(|p| p["role"] != "residual");
    parameters.extend(residuals);
    science["endpoints"][0]["likelihood"] = likelihood;
    load_model_package(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

pub const DELTA: f64 = 1.0;
pub const PI_ACTIVE: f64 = -0.5;
pub const T_QA: f64 = -1.5;
pub const T_AQ: f64 = -0.8;

/// `quiet` (reference) and `active` (rate shifted up by `DELTA`).
pub fn two_state() -> Scenario {
    let likelihood = json!({
        "kind": "hidden_markov_likelihood",
        "states": [
            {"id": "quiet", "emission": poisson_emission(constant(0.0))},
            {"id": "active", "emission": poisson_emission(residual("DELTA"))}],
        "initial": [{"state": "quiet"}, {"state": "active", "logit": residual("PI_ACTIVE")}],
        "transitions": [
            {"from": "quiet", "to": [{"state": "quiet"}, {"state": "active", "logit": residual("T_QA")}]},
            {"from": "active", "to": [{"state": "quiet", "logit": residual("T_AQ")}, {"state": "active"}]}]});
    Scenario {
        name: "two_state",
        plan: plan_from(
            vec![
                real("DELTA", DELTA),
                real("PI_ACTIVE", PI_ACTIVE),
                real("T_QA", T_QA),
                real("T_AQ", T_AQ),
            ],
            likelihood,
        ),
        oracle: Oracle {
            initial_logits: vec![0.0, PI_ACTIVE],
            transition_logits: vec![vec![0.0, T_QA], vec![T_AQ, 0.0]],
            emissions: vec![
                Emission::Poisson { shift: 0.0 },
                Emission::Poisson { shift: DELTA },
            ],
        },
    }
}

pub const DELTA_B: f64 = 1.8;
pub const Z: f64 = 0.4;
pub const PI_B: f64 = -1.0;
pub const T_QB: f64 = -2.0;
pub const T_AB: f64 = -1.2;
pub const T_BQ: f64 = -0.6;
pub const T_BA: f64 = -0.9;

/// Three states; the third emits a zero-inflated Poisson (a `mixed_likelihood` emission).
pub fn three_state_mixed() -> Scenario {
    let burst = json!({"kind": "mixed_likelihood", "components": [
        {"kind": "point_mass", "value": 0.0},
        {"kind": "distribution", "family": "poisson",
         "parameters": {"lambda": {"shifted": {"link": "log", "shift": residual("DELTA_B")}}},
         "weight": {"residual": {"id": "Z"}}}]});
    let likelihood = json!({
        "kind": "hidden_markov_likelihood",
        "states": [
            {"id": "quiet", "emission": poisson_emission(constant(0.0))},
            {"id": "active", "emission": poisson_emission(residual("DELTA"))},
            {"id": "burst", "emission": burst}],
        "initial": [{"state": "quiet"},
            {"state": "active", "logit": residual("PI_ACTIVE")},
            {"state": "burst", "logit": residual("PI_B")}],
        "transitions": [
            {"from": "quiet", "to": [{"state": "quiet"},
                {"state": "active", "logit": residual("T_QA")},
                {"state": "burst", "logit": residual("T_QB")}]},
            {"from": "active", "to": [{"state": "quiet", "logit": residual("T_AQ")},
                {"state": "active"},
                {"state": "burst", "logit": residual("T_AB")}]},
            {"from": "burst", "to": [{"state": "quiet", "logit": residual("T_BQ")},
                {"state": "active", "logit": residual("T_BA")},
                {"state": "burst"}]}]});
    Scenario {
        name: "three_state_mixed",
        plan: plan_from(
            vec![
                real("DELTA", DELTA),
                real("DELTA_B", DELTA_B),
                real("Z", Z),
                real("PI_ACTIVE", PI_ACTIVE),
                real("PI_B", PI_B),
                real("T_QA", T_QA),
                real("T_QB", T_QB),
                real("T_AQ", T_AQ),
                real("T_AB", T_AB),
                real("T_BQ", T_BQ),
                real("T_BA", T_BA),
            ],
            likelihood,
        ),
        oracle: Oracle {
            initial_logits: vec![0.0, PI_ACTIVE, PI_B],
            transition_logits: vec![
                vec![0.0, T_QA, T_QB],
                vec![T_AQ, 0.0, T_AB],
                vec![T_BQ, T_BA, 0.0],
            ],
            emissions: vec![
                Emission::Poisson { shift: 0.0 },
                Emission::Poisson { shift: DELTA },
                Emission::ZeroInflated {
                    shift: DELTA_B,
                    weight_logit: Z,
                },
            ],
        },
    }
}

pub fn scenarios() -> Vec<Scenario> {
    vec![two_state(), three_state_mixed()]
}

/// The observation kinds of a subject's records: `(kind, count)`; the count is ignored for
/// `missing`, `censored` and `excluded` kinds beyond being carried.
pub type Pattern = [(&'static str, f64)];

pub const TIMES: [f64; 8] = [0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0, 36.0];

/// One dose and one record per entry of `pattern` (kinds `observation`, `missing_observation`,
/// `excluded_observation`, `censored_observation`).
pub fn subject(pattern: &Pattern) -> SubjectEvents {
    let mut records = vec![
        json!({"subject": "s1", "time": 0.0, "order": 0, "source_row": 0,
        "kind": "extravascular_dose", "amount": 100.0}),
    ];
    for (i, (kind, count)) in pattern.iter().enumerate() {
        let mut record = json!({"subject": "s1", "time": TIMES[i], "order": null,
            "source_row": i + 1, "kind": kind});
        match *kind {
            "observation" => record["value"] = json!(count),
            "excluded_observation" => {
                record["value"] = json!(count);
                record["reason"] = json!("outlier");
            }
            "censored_observation" => record["lloq"] = json!(0.5),
            _ => {}
        }
        records.push(record);
    }
    let document = json!({"schema_version": "mantra.events/v1alpha3",
        "units": {"time": "h", "amount": "mg", "concentration": "1"}, "records": records});
    let loaded = load_event_document(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .document;
    compile_event_document(&loaded).unwrap().subjects.remove(0)
}

pub fn observed(counts: &[f64]) -> Vec<(&'static str, f64)> {
    counts.iter().map(|c| ("observation", *c)).collect()
}

pub const BURST: f64 = 6.0;
pub const SEIZURE_PI: f64 = -0.7;
pub const SEIZURE_T_CB: f64 = -1.4;
pub const SEIZURE_T_BC: f64 = -0.6;

/// A `generic_ode` disease-progression baseline (`Rate`, decaying from `R0` towards `RINF`) whose
/// weekly seizure counts are emitted by a hidden `calm`/`cluster` chain: a cluster adds `BURST`
/// expected seizures to the baseline. This is the seizure worked example's structure.
pub fn seizure_chain() -> Scenario {
    let identity_poisson = |shift: Value| {
        json!({"kind": "distribution", "family": "poisson",
            "parameters": {"lambda": {"shifted": {"link": "identity", "shift": shift}}}})
    };
    let likelihood = json!({
        "kind": "hidden_markov_likelihood",
        "states": [
            {"id": "calm", "emission": identity_poisson(constant(0.0))},
            {"id": "cluster", "emission": identity_poisson(residual("BURST"))}],
        "initial": [{"state": "calm"}, {"state": "cluster", "logit": residual("PI")}],
        "transitions": [
            {"from": "calm", "to": [{"state": "calm"}, {"state": "cluster", "logit": residual("T_CB")}]},
            {"from": "cluster", "to": [{"state": "calm", "logit": residual("T_BC")}, {"state": "cluster"}]}]});
    let mut document: Value = serde_json::from_slice(include_bytes!(
        "../../../../validation/observed_lag_likelihoods/fixtures/seizure_clustering.model.json"
    ))
    .unwrap();
    let science = &mut document["scientific_model"];
    let parameters = science["parameters"].as_array_mut().unwrap();
    parameters.retain(|p| p["role"] != "residual");
    parameters.extend([
        json!({"id": "BURST", "value": BURST, "unit": {"symbol": "1"}, "domain": "positive", "role": "residual"}),
        real("PI", SEIZURE_PI),
        real("T_CB", SEIZURE_T_CB),
        real("T_BC", SEIZURE_T_BC),
    ]);
    science["endpoints"][0]["likelihood"] = likelihood;
    let plan = load_model_package(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap();
    Scenario {
        name: "seizure_chain",
        plan,
        oracle: Oracle {
            initial_logits: vec![0.0, SEIZURE_PI],
            transition_logits: vec![vec![0.0, SEIZURE_T_CB], vec![SEIZURE_T_BC, 0.0]],
            emissions: vec![
                Emission::PoissonIdentity { shift: 0.0 },
                Emission::PoissonIdentity { shift: BURST },
            ],
        },
    }
}

/// The first `count` records of subject `P00` of the seizure events fixture.
pub fn seizure_subject(count: usize) -> SubjectEvents {
    let mut document: Value = serde_json::from_slice(include_bytes!(
        "../../../../validation/observed_lag_likelihoods/fixtures/seizure_clustering.events.json"
    ))
    .unwrap();
    let kept: Vec<Value> = document["records"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|r| r["subject"] == "P00")
        .take(count)
        .cloned()
        .collect();
    document["records"] = json!(kept);
    let loaded = load_event_document(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .document;
    compile_event_document(&loaded).unwrap().subjects.remove(0)
}
