//! Shared scenarios for the hidden-Markov likelihood checks (issue #82, stage 7): the models, the
//! independent all-paths oracle, and subject builders. The oracle enumerates every state path in
//! natural scale from the parameter values alone, so it shares no code with the forward recursion.

#![allow(dead_code)]

use mantra_data::{compile_event_document, load_event_document, SubjectEvents};
use mantra_model::{load_model_package, DistributionFamily as F, ExecutableModelPlan};
use mantra_reference::distributions::{reference_log_cdf, reference_log_density};
use mantra_types::math;
use serde_json::{json, Value};

/// What a state emits in the oracle.
#[derive(Clone, Debug)]
pub enum Emission {
    /// `Poisson(exp(prediction + shift))`.
    Poisson { shift: f64 },
    /// `Normal(prediction + shift, sigma)`: a continuous biomarker, which can be censored.
    Normal { shift: f64, sigma: f64 },
    /// `Poisson(prediction + shift)` (identity link).
    PoissonIdentity { shift: f64 },
    /// Zero-inflated: a point mass at 0 beside `Poisson(exp(prediction + shift))` with relative
    /// logit `weight_logit` for the Poisson component.
    ZeroInflated { shift: f64, weight_logit: f64 },
}

/// One record as the oracle sees it: an observed value, or a censoring region.
#[derive(Clone, Copy, Debug)]
pub enum Obs {
    Value(f64),
    /// `y < lloq`.
    Left(f64),
    /// `y > uloq`.
    Right(f64),
    /// `lloq < y < uloq`.
    Interval(f64, f64),
}

/// The oracle's view of a chain: relative logits (reference target = 0) and emissions.
#[derive(Clone, Debug)]
pub struct Oracle {
    pub initial_logits: Vec<f64>,
    pub transition_logits: Vec<Vec<f64>>,
    pub emissions: Vec<Emission>,
    /// `gap_log1p[j][k]`: coefficient of `ln(1 + dt)` added to the `j -> k` transition logit, `dt` the
    /// time between consecutive scored records. Empty means no gap dependence.
    pub gap_log1p: Vec<Vec<f64>>,
    /// The scored records' times, needed only when `gap_log1p` is non-empty.
    pub times: Vec<f64>,
}

fn softmax(logits: &[f64]) -> Vec<f64> {
    let z: f64 = logits.iter().map(|l| math::exp(*l)).sum();
    logits.iter().map(|l| math::exp(*l) / z).collect()
}

fn poisson_pmf(y: f64, lambda: f64) -> f64 {
    math::exp(reference_log_density(F::Poisson, y, &[lambda]).unwrap())
}

impl Oracle {
    pub fn states(&self) -> usize {
        self.initial_logits.len()
    }

    /// The transition probabilities into record `i` (`i >= 1`): the base logits plus, when the chain has
    /// gap terms, `coefficient * ln(1 + dt)` with `dt` the time since record `i - 1`.
    fn rows_at(&self, i: usize) -> Vec<Vec<f64>> {
        self.transition_logits
            .iter()
            .enumerate()
            .map(|(j, row)| {
                let logits: Vec<f64> = row
                    .iter()
                    .enumerate()
                    .map(|(k, l)| {
                        let coefficient = self
                            .gap_log1p
                            .get(j)
                            .and_then(|r| r.get(k))
                            .copied()
                            .unwrap_or(0.0);
                        if coefficient != 0.0 && i >= 1 {
                            l + coefficient * math::ln_1p(self.times[i] - self.times[i - 1])
                        } else {
                            *l
                        }
                    })
                    .collect();
                softmax(&logits)
            })
            .collect()
    }

    /// The probability (or density) of `obs` in `state` at `prediction`.
    fn emission_mass(&self, state: usize, prediction: f64, obs: Obs) -> f64 {
        if let Emission::Normal { shift, sigma } = self.emissions[state] {
            let params = [prediction + shift, sigma];
            let cdf = |y: f64| {
                math::exp(
                    reference_log_cdf(F::Normal, y, &params)
                        .expect("the normal has a CDF")
                        .unwrap(),
                )
            };
            return match obs {
                Obs::Value(y) => math::exp(reference_log_density(F::Normal, y, &params).unwrap()),
                Obs::Left(l) => cdf(l),
                Obs::Right(u) => 1.0 - cdf(u),
                Obs::Interval(l, u) => cdf(u) - cdf(l),
            };
        }
        let Obs::Value(y) = obs else {
            panic!("a discrete oracle emission has no censored branch")
        };
        match self.emissions[state] {
            Emission::Poisson { shift } => poisson_pmf(y, math::exp(prediction + shift)),
            Emission::PoissonIdentity { shift } => poisson_pmf(y, prediction + shift),
            Emission::ZeroInflated {
                shift,
                weight_logit,
            } => {
                let w = softmax(&[0.0, weight_logit])[1];
                let pois = poisson_pmf(y, math::exp(prediction + shift));
                if y == 0.0 {
                    (1.0 - w) + w * pois
                } else {
                    w * pois
                }
            }
            Emission::Normal { .. } => unreachable!(),
        }
    }

    /// Brute-force posterior of the state at index `at`, over paths of `paths` states in which only the
    /// first `observed` records emit: predicted (`paths = t + 1, observed = t`), filtered
    /// (`observed = t + 1`) and smoothed (`paths = observed = T`) probabilities.
    pub fn state_distribution(
        &self,
        predictions: &[f64],
        obs: &[Obs],
        paths: usize,
        observed: usize,
        at: usize,
    ) -> Vec<f64> {
        let k = self.states();
        let initial = softmax(&self.initial_logits);
        let by_step: Vec<Vec<Vec<f64>>> = (0..paths).map(|i| self.rows_at(i)).collect();
        let mut weights = vec![0.0; k];
        let mut path = vec![0usize; paths];
        loop {
            let mut p = initial[path[0]];
            for i in 1..paths {
                p *= by_step[i][path[i - 1]][path[i]];
            }
            for i in 0..observed {
                p *= self.emission_mass(path[i], predictions[i], obs[i]);
            }
            weights[path[at]] += p;
            let mut digit = paths;
            loop {
                if digit == 0 {
                    let z: f64 = weights.iter().sum();
                    return weights.iter().map(|w| w / z).collect();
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

    /// The most probable whole path and its joint probability with the data, by enumeration.
    pub fn viterbi(&self, predictions: &[f64], obs: &[Obs]) -> (Vec<usize>, f64) {
        let k = self.states();
        let t = predictions.len();
        let initial = softmax(&self.initial_logits);
        let by_step: Vec<Vec<Vec<f64>>> = (0..t).map(|i| self.rows_at(i)).collect();
        let mut best = (vec![0usize; t], f64::NEG_INFINITY);
        let mut path = vec![0usize; t];
        loop {
            let mut p = initial[path[0]];
            for i in 1..t {
                p *= by_step[i][path[i - 1]][path[i]];
            }
            for i in 0..t {
                p *= self.emission_mass(path[i], predictions[i], obs[i]);
            }
            if math::ln(p) > best.1 {
                best = (path.clone(), math::ln(p));
            }
            let mut digit = t;
            loop {
                if digit == 0 {
                    return best;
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

    pub fn nll(&self, predictions: &[f64], counts: &[f64]) -> f64 {
        let obs: Vec<Obs> = counts.iter().map(|c| Obs::Value(*c)).collect();
        self.nll_obs(predictions, &obs)
    }

    /// `-ln sum over all state paths` of the joint probability of `counts` at `predictions`.
    pub fn nll_obs(&self, predictions: &[f64], counts: &[Obs]) -> f64 {
        let k = self.states();
        let t = predictions.len();
        assert_eq!(t, counts.len());
        if t == 0 {
            return 0.0;
        }
        let initial = softmax(&self.initial_logits);
        let by_step: Vec<Vec<Vec<f64>>> = (0..t).map(|i| self.rows_at(i)).collect();
        let mut total = 0.0;
        let mut path = vec![0usize; t];
        loop {
            let mut p = initial[path[0]];
            for i in 1..t {
                p *= by_step[i][path[i - 1]][path[i]];
            }
            for i in 0..t {
                p *= self.emission_mass(path[i], predictions[i], counts[i]);
            }
            total += p;
            let mut digit = t;
            loop {
                if digit == 0 {
                    return -math::ln(total);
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
            gap_log1p: vec![],
            times: vec![],
            initial_logits: vec![0.0, PI_ACTIVE],
            transition_logits: vec![vec![0.0, T_QA], vec![T_AQ, 0.0]],
            emissions: vec![
                Emission::Poisson { shift: 0.0 },
                Emission::Poisson { shift: DELTA },
            ],
        },
    }
}

pub const G_QA: f64 = 0.6;
pub const G_AQ: f64 = -0.5;

/// `two_state` whose transitions also depend on the gap `dt` since the previous scored record:
/// `logit(quiet -> active) = T_QA + G_QA ln(1 + dt)`, `logit(active -> quiet) = T_AQ + G_AQ ln(1 + dt)`.
pub fn two_state_gap() -> Scenario {
    let gap = |id: &str| json!([{"transform": "log1p", "coefficient": {"residual": {"id": id}}}]);
    let likelihood = json!({
        "kind": "hidden_markov_likelihood",
        "states": [
            {"id": "quiet", "emission": poisson_emission(constant(0.0))},
            {"id": "active", "emission": poisson_emission(residual("DELTA"))}],
        "initial": [{"state": "quiet"}, {"state": "active", "logit": residual("PI_ACTIVE")}],
        "transitions": [
            {"from": "quiet", "to": [{"state": "quiet"},
                {"state": "active", "logit": residual("T_QA"), "gap_terms": gap("G_QA")}]},
            {"from": "active", "to": [
                {"state": "quiet", "logit": residual("T_AQ"), "gap_terms": gap("G_AQ")},
                {"state": "active"}]}]});
    Scenario {
        name: "two_state_gap",
        plan: plan_from(
            vec![
                real("DELTA", DELTA),
                real("PI_ACTIVE", PI_ACTIVE),
                real("T_QA", T_QA),
                real("G_QA", G_QA),
                real("T_AQ", T_AQ),
                real("G_AQ", G_AQ),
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
            gap_log1p: vec![vec![0.0, G_QA], vec![G_AQ, 0.0]],
            times: vec![],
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
            gap_log1p: vec![],
            times: vec![],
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

pub const SIGMA: f64 = 0.8;
pub const SHIFT_HIGH: f64 = 3.0;

/// A continuous biomarker: `low` and `high` states, normal emissions at `pred` and `pred + SHIFT_HIGH`
/// with a common `SIG`. A record can be left- or right-censored.
pub fn biomarker() -> Scenario {
    let normal = |shift: Value| {
        json!({"kind": "distribution", "family": "normal",
            "parameters": {"mu": {"shifted": {"link": "identity", "shift": shift}},
                           "sigma": {"residual": {"id": "SIG"}}}})
    };
    let likelihood = json!({
        "kind": "hidden_markov_likelihood",
        "states": [
            {"id": "low", "emission": normal(constant(0.0))},
            {"id": "high", "emission": normal(residual("SHIFT"))}],
        "initial": [{"state": "low"}, {"state": "high", "logit": residual("PI_ACTIVE")}],
        "transitions": [
            {"from": "low", "to": [{"state": "low"}, {"state": "high", "logit": residual("T_QA")}]},
            {"from": "high", "to": [{"state": "low", "logit": residual("T_AQ")}, {"state": "high"}]}]});
    Scenario {
        name: "biomarker",
        plan: plan_from(
            vec![
                real("SHIFT", SHIFT_HIGH),
                json!({"id": "SIG", "value": SIGMA, "unit": {"symbol": "1"}, "domain": "positive", "role": "residual"}),
                real("PI_ACTIVE", PI_ACTIVE),
                real("T_QA", T_QA),
                real("T_AQ", T_AQ),
            ],
            likelihood,
        ),
        oracle: Oracle {
            gap_log1p: vec![],
            times: vec![],
            initial_logits: vec![0.0, PI_ACTIVE],
            transition_logits: vec![vec![0.0, T_QA], vec![T_AQ, 0.0]],
            emissions: vec![
                Emission::Normal {
                    shift: 0.0,
                    sigma: SIGMA,
                },
                Emission::Normal {
                    shift: SHIFT_HIGH,
                    sigma: SIGMA,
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

pub const TIMES: [f64; 40] = [
    0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0, 36.0, 40.0, 44.0, 48.0, 52.0, 56.0, 60.0, 64.0, 68.0,
    72.0, 76.0, 80.0, 84.0, 88.0, 92.0, 96.0, 100.0, 104.0, 108.0, 112.0, 116.0, 120.0, 124.0,
    128.0, 132.0, 136.0, 140.0, 144.0, 148.0, 152.0, 156.0, 160.0, 164.0,
];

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
            "left_censored" => {
                record["kind"] = json!("censored_observation");
                record["lloq"] = json!(count);
            }
            "right_censored" => {
                record["kind"] = json!("censored_observation");
                record["direction"] = json!("right");
                record["uloq"] = json!(count);
            }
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
            gap_log1p: vec![],
            times: vec![],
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

// ---------------------------------------------------------------------------------------------
// An occasion-level (IOV) chain: a kappa on clearance per dosing occasion, a two-state Poisson chain
// running across the occasion switch.
// ---------------------------------------------------------------------------------------------

pub mod occasion {
    use super::*;
    use mantra_data::{compile_events, DoseAdministration, EventKind, EventRecord};
    use mantra_types::SubjectId;

    pub const SHIFT: f64 = 2.0;
    pub const PI: f64 = -0.4;
    pub const T_CB: f64 = -1.1;
    pub const T_BC: f64 = -0.7;

    pub fn oracle() -> Oracle {
        Oracle {
            gap_log1p: vec![],
            times: vec![],
            initial_logits: vec![0.0, PI],
            transition_logits: vec![vec![0.0, T_CB], vec![T_BC, 0.0]],
            emissions: vec![
                Emission::PoissonIdentity { shift: 0.0 },
                Emission::PoissonIdentity { shift: SHIFT },
            ],
        }
    }

    /// The unit a fixture parameter must carry for its individual parameter's declared unit to
    /// check dimensionally (issue #71); everything else in these fixtures is a plain number.
    pub fn param_unit(id: &str) -> &'static str {
        match id {
            "CL" => "L/h",
            "V" => "L",
            "K12" => "1/h",
            _ => "1",
        }
    }

    pub fn param(id: &str, value: f64, role: &str, domain: &str) -> Value {
        json!({"id": id, "value": value, "unit": {"symbol": param_unit(id)}, "domain": domain, "role": role})
    }

    pub fn residual(id: &str) -> Value {
        json!({"residual": {"id": id}})
    }

    pub fn constant(value: f64) -> Value {
        json!({"constant": {"value": value}})
    }

    pub fn hidden_likelihood() -> Value {
        let emission = |shift: Value| {
            json!({"kind": "distribution", "family": "poisson",
            "parameters": {"lambda": {"shifted": {"link": "identity", "shift": shift}}}})
        };
        json!({"kind": "hidden_markov_likelihood",
        "states": [{"id": "calm", "emission": emission(constant(0.0))},
                   {"id": "burst", "emission": emission(residual("SHIFT"))}],
        "initial": [{"state": "calm"}, {"state": "burst", "logit": residual("PI")}],
        "transitions": [
            {"from": "calm", "to": [{"state": "calm"}, {"state": "burst", "logit": residual("T_CB")}]},
            {"from": "burst", "to": [{"state": "calm", "logit": residual("T_BC")}, {"state": "burst"}]}]})
    }

    pub fn document(generic_ode: bool) -> Value {
        let clearance = json!({"op": "multiply", "args": [
        {"op": "fixed", "id": "CL"},
        {"op": "exp", "arg": {"op": "add", "args": [
            {"op": "random_effect", "id": "ETA_CL"},
            {"op": "random_effect", "id": "KAPPA_CL"}]}}]});
        let (component, prediction) = if generic_ode {
            (
                json!({"kind": "generic_ode", "id": "PK", "compartments": ["Central"],
                "derivatives": [{"op": "negate", "arg": {"op": "multiply", "args": [
                    {"op": "divide", "numerator": {"op": "individual", "id": "CL_i"},
                     "denominator": {"op": "individual", "id": "V_i"}},
                    {"op": "state", "id": "Central"}]}}],
                "dosing": {"mode": "direct", "dose_compartment": "Central"}}),
                json!({"compartment": {"id": "Central"}}),
            )
        } else {
            (
                json!({"kind": "one_compartment_linear", "id": "PK", "administration": "iv_bolus",
                   "clearance": "CL_i", "volume": "V_i"}),
                json!("central_concentration"),
            )
        };
        json!({
            "schema_version": "mantra.model-package/v1alpha5",
            "scientific_model": {
                "id": "hmm-occasion",
                "parameters": [
                    param("CL", 4.0, "structural", "positive"),
                    param("V", 20.0, "structural", "positive"),
                    param("SHIFT", SHIFT, "residual", "real"),
                    param("PI", PI, "residual", "real"),
                    param("T_CB", T_CB, "residual", "real"),
                    param("T_BC", T_BC, "residual", "real")],
                "random_effects": [
                    {"id": "IIV", "effects": ["ETA_CL"], "covariance": [[0.09]]},
                    {"id": "IOV", "effects": ["KAPPA_CL"], "covariance": [[0.04]],
                     "level": {"occasion": {
                         "trigger": {"kind": "dose"},
                         "sharing": {"mode": "independent"},
                         "before_first_boundary": "own_occasion"}}}],
                "individual_parameters": [
                    {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": clearance},
                    {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "fixed", "id": "V"}}],
                "components": [component],
                "endpoints": [{"id": "DV", "component": "PK", "prediction": prediction,
                               "likelihood": hidden_likelihood()}]
            },
            "data_bindings": [], "capability_requirements": [], "extensions": {}
        })
    }

    pub fn record(row: usize, time: f64, event: EventKind) -> EventRecord {
        EventRecord {
            record_values: Default::default(),
            nominal_time: None,
            endpoint: None,
            subject: SubjectId("s1".into()),
            time,
            order: None,
            source_row: row,
            event,
        }
    }

    pub fn dose(row: usize, time: f64) -> EventRecord {
        record(
            row,
            time,
            EventKind::Dose {
                administration: DoseAdministration::Iv,
                amount: Some(100.0),
                rate: None,
                duration: None,
                lag: None,
                bioavailability: None,
                tags: Default::default(),
            },
        )
    }

    /// Two dosing occasions; the chain runs across the switch, with a missing record inside.
    pub fn subject() -> SubjectEvents {
        let observed = |row, time, value: f64| record(row, time, EventKind::Observation { value });
        compile_events(&[
            dose(0, 0.0),
            observed(1, 1.0, 4.0),
            observed(2, 2.0, 3.0),
            record(3, 3.0, EventKind::MissingObservation),
            observed(4, 4.0, 2.0),
            dose(5, 6.0),
            observed(6, 7.0, 6.0),
            observed(7, 8.0, 5.0),
            observed(8, 10.0, 3.0),
        ])
        .unwrap()
        .subjects
        .remove(0)
    }

    /// `occasions` dosing occasions, each followed by `records_per_occasion` scored observations
    /// (placeholder values, meant to be overwritten by a simulated draw), for issue #203's
    /// chain-logit data-scaling study. Additive: does not touch the fixed two-occasion `subject()`
    /// other evidence (`hidden_markov_evidence.rs`) depends on.
    pub fn subject_with_occasions(occasions: usize, records_per_occasion: usize) -> SubjectEvents {
        let mut records = Vec::new();
        let mut row = 0usize;
        let mut t = 0.0;
        for _ in 0..occasions {
            records.push(dose(row, t));
            row += 1;
            for _ in 0..records_per_occasion {
                t += 1.0;
                records.push(record(row, t, EventKind::Observation { value: 1.0 }));
                row += 1;
            }
            t += 2.0;
        }
        compile_events(&records).unwrap().subjects.remove(0)
    }

    pub fn compile_plan(document: &Value) -> ExecutableModelPlan {
        load_model_package(&serde_json::to_vec(document).unwrap())
            .unwrap()
            .package
            .compile()
            .unwrap()
    }
}
