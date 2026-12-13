//! Shared generator, model builders and fit helper for the dose-route-set recovery evidence
//! (issue #259), used by `tests/multi_route_recovery.rs` and
//! `examples/multi_route_recovery_evidence.rs` so the committed evidence and the every-commit test
//! exercise identical code.
//!
//! The scenario is an absolute-bioavailability crossover: every subject receives an intravenous
//! bolus, then, after a washout, an oral dose. The route-scoped `dose_values` of one
//! `one_compartment_linear` `routes` declaration puts the bioavailability on the oral route only,
//! which is what lets one model estimate clearance from the intravenous leg and `F` from the oral
//! leg's exposure ratio. The generator is deliberately not production simulation: it draws every
//! random number itself and evaluates the closed forms of the truth.

#![allow(dead_code)]

use super::omega_sigma::{fit, Fitted, Rng};
use mantra_data::{
    compile_events, DoseAdministration, EventKind, EventRecord, SegmentedPopulation,
};
use mantra_model::{load_model_package, ExecutableModelPlan};
use mantra_types::math;
use mantra_types::SubjectId;
use serde_json::{json, Value};

pub const TRUE_CL: f64 = 5.0;
pub const TRUE_V: f64 = 50.0;
pub const TRUE_KA: f64 = 1.2;
pub const TRUE_F: f64 = 0.62;
pub const TRUE_OMEGA: [f64; 3] = [0.09, 0.09, 0.16];
pub const TRUE_SIGMA_ADD: f64 = 0.02;
pub const TRUE_SIGMA_PROP: f64 = 0.10;
pub const IV_DOSE: f64 = 100.0;
pub const ORAL_DOSE: f64 = 200.0;
/// Time of the oral dose in a crossover subject: a washout of ~7 elimination half-lives.
pub const ORAL_AT: f64 = 72.0;
pub const SAMPLING: [f64; 8] = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0];
pub const SUBJECTS: usize = 60;
pub const SEEDS: [u64; 3] = [1, 2, 3];

/// Which legs a cohort contains.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Design {
    /// IV bolus, washout, oral dose: the full crossover.
    Crossover,
    /// Only the intravenous leg.
    IvOnly,
    /// Only the oral leg, at time zero.
    OralOnly,
}

impl Design {
    pub fn name(self) -> &'static str {
        match self {
            Design::Crossover => "crossover",
            Design::IvOnly => "iv_only",
            Design::OralOnly => "oral_only",
        }
    }
}

fn record(subject: &str, row: usize, time: f64, event: EventKind) -> EventRecord {
    EventRecord {
        record_values: Default::default(),
        nominal_time: None,
        endpoint: None,
        subject: SubjectId(subject.to_owned()),
        time,
        order: matches!(event, EventKind::Dose { .. }).then_some(0),
        source_row: row,
        event,
    }
}

fn dose(administration: DoseAdministration, amount: f64) -> EventKind {
    EventKind::Dose {
        administration,
        amount: Some(amount),
        rate: None,
        duration: None,
        lag: None,
        bioavailability: None,
        tags: Default::default(),
    }
}

pub fn cohort(design: Design, seed: u64, subjects: usize) -> SegmentedPopulation {
    let mut rng = Rng::seeded(seed);
    let mut records = Vec::new();
    for index in 0..subjects {
        let name = format!("S{index:03}");
        let cl = TRUE_CL * math::exp(TRUE_OMEGA[0].sqrt() * rng.normal());
        let v = TRUE_V * math::exp(TRUE_OMEGA[1].sqrt() * rng.normal());
        let ka = TRUE_KA * math::exp(TRUE_OMEGA[2].sqrt() * rng.normal());
        let k = cl / v;
        let iv = |t: f64| IV_DOSE / v * math::exp(-k * t);
        let oral = |t: f64| {
            if t <= 0.0 {
                0.0
            } else {
                TRUE_F * ORAL_DOSE * ka / (v * (ka - k)) * (math::exp(-k * t) - math::exp(-ka * t))
            }
        };
        let mut row = 0usize;
        let mut push = |records: &mut Vec<EventRecord>, time: f64, event: EventKind| {
            records.push(record(&name, row, time, event));
            row += 1;
        };
        let legs: &[(f64, bool)] = match design {
            Design::Crossover => &[(0.0, true), (ORAL_AT, false)],
            Design::IvOnly => &[(0.0, true)],
            Design::OralOnly => &[(0.0, false)],
        };
        for &(start, is_iv) in legs {
            push(
                &mut records,
                start,
                dose(
                    if is_iv {
                        DoseAdministration::Iv
                    } else {
                        DoseAdministration::Extravascular
                    },
                    if is_iv { IV_DOSE } else { ORAL_DOSE },
                ),
            );
            for &t in &SAMPLING {
                let time = start + t;
                let truth = match design {
                    Design::Crossover => iv(time) + oral(time - ORAL_AT),
                    Design::IvOnly => iv(time),
                    Design::OralOnly => oral(time),
                };
                let y =
                    truth * (1.0 + TRUE_SIGMA_PROP * rng.normal()) + TRUE_SIGMA_ADD * rng.normal();
                push(
                    &mut records,
                    time,
                    EventKind::Observation { value: y.max(1e-6) },
                );
            }
        }
    }
    compile_events(&records).unwrap()
}

/// Which model a fit uses.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Model {
    /// `routes: {iv, extravascular}` with the bioavailability scoped to the oral route.
    RouteScopedF,
    /// The same `routes` declaration with the bioavailability applied to *both* routes: the
    /// confusion a single model-level `dose_values.bioavailability` would impose.
    FOnBothRoutes,
    /// The legacy oral model with `F` fixed at 1 (not estimated): what a user fitting an
    /// oral-only dataset has to write.
    OralFixedF,
}

impl Model {
    pub fn name(self) -> &'static str {
        match self {
            Model::RouteScopedF => "route_scoped_f",
            Model::FOnBothRoutes => "f_on_both_routes",
            Model::OralFixedF => "oral_fixed_f",
        }
    }

    pub fn document(self) -> Value {
        let f_source = json!({"bioavailability": {"source": "individual", "id": "F_i"}});
        let component = match self {
            Model::RouteScopedF => json!({
                "kind": "one_compartment_linear", "id": "PK", "clearance": "CL_i", "volume": "V_i",
                "routes": {"iv": {},
                           "extravascular": {"absorption_rate": "Ka_i", "dose_values": f_source}}}),
            Model::FOnBothRoutes => json!({
                "kind": "one_compartment_linear", "id": "PK", "clearance": "CL_i", "volume": "V_i",
                "routes": {"iv": {"dose_values": f_source.clone()},
                           "extravascular": {"absorption_rate": "Ka_i", "dose_values": f_source}}}),
            Model::OralFixedF => json!({
                "kind": "one_compartment_linear", "id": "PK", "clearance": "CL_i", "volume": "V_i",
                "administration": "extravascular_first_order", "absorption_rate": "Ka_i"}),
        };
        let with_f = self != Model::OralFixedF;
        let mut parameters = vec![
            json!({"id": "CL", "value": TRUE_CL * 1.3, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"}),
            json!({"id": "V", "value": TRUE_V * 0.8, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"}),
            json!({"id": "Ka", "value": TRUE_KA * 0.7, "unit": {"symbol": "1/h"}, "domain": "positive", "role": "structural"}),
            json!({"id": "SIGMA_ADD", "value": TRUE_SIGMA_ADD * 2.0, "unit": {"symbol": "mg/L"}, "domain": "nonnegative", "role": "residual"}),
            json!({"id": "SIGMA_PROP", "value": TRUE_SIGMA_PROP * 2.0, "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"}),
        ];
        let lognormal = |parameter: &str, eta: &str, symbol: &str| {
            json!({"id": format!("{parameter}_i"), "unit": {"symbol": symbol},
                   "expression": {"op": "multiply", "args": [
                       {"op": "fixed", "id": parameter},
                       {"op": "exp", "arg": {"op": "random_effect", "id": eta}}]}})
        };
        let mut individual = vec![
            lognormal("CL", "ETA_CL", "L/h"),
            lognormal("V", "ETA_V", "L"),
            lognormal("Ka", "ETA_KA", "1/h"),
        ];
        if with_f {
            parameters.push(json!({"id": "F", "value": 0.9, "unit": {"symbol": "1"},
                                   "domain": "positive", "role": "structural"}));
            individual.push(json!({"id": "F_i", "unit": {"symbol": "1"},
                                   "expression": {"op": "fixed", "id": "F"}}));
        }
        json!({
            "schema_version": "mantra.model-package/v1alpha5",
            "scientific_model": {
                "id": format!("crossover-{}", self.name()),
                "parameters": parameters,
                "random_effects": [{"id": "IIV", "effects": ["ETA_CL", "ETA_V", "ETA_KA"],
                    "covariance": [[0.15, 0.0, 0.0], [0.0, 0.15, 0.0], [0.0, 0.0, 0.25]]}],
                "individual_parameters": individual,
                "components": [component],
                "endpoints": [{"id": "conc", "component": "PK",
                               "prediction": "central_concentration",
                               "likelihood": {"kind": "combined_normal",
                                              "sigma_add": "SIGMA_ADD", "sigma_prop": "SIGMA_PROP"}}]
            },
            "data_bindings": [], "capability_requirements": [], "extensions": {}
        })
    }

    pub fn plan(self) -> ExecutableModelPlan {
        load_model_package(serde_json::to_vec(&self.document()).unwrap().as_slice())
            .unwrap()
            .package
            .scientific_model
            .compile()
            .unwrap()
    }
}

/// One fit's estimates.
pub struct Estimate {
    pub seed: u64,
    pub fitted: Fitted,
}

pub fn estimate(model: Model, design: Design, seed: u64, subjects: usize) -> Estimate {
    Estimate {
        seed,
        fitted: fit(&model.plan(), &cohort(design, seed, subjects)),
    }
}
