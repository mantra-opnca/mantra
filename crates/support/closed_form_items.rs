//! One-compartment plans and long irregular dose records for the batched values of issue #480:
//! the multi-route fixture under a chosen residual law, and synthetic subjects.

use mantra_data::{EventKind, SubjectEvents};
use mantra_model::{load_model_package, ExecutableModelPlan};
use serde_json::{json, Value};

/// Uniform numbers in (0, 1), the same on every machine.
pub struct Stream(pub u64);

impl Stream {
    pub fn next(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 12) as f64 + 0.5) / (1u64 << 52) as f64
    }
}

/// `additive`, `proportional`, `combined` or `lognormal` error, or `two endpoints`: `DV` with
/// combined error beside `DV2`, the same amount with lognormal error; with `two_paths`, an absorption
/// rate that takes another expression in the subjects whose covariate `FAST` is one.
pub fn plan(law: &str, two_paths: bool) -> ExecutableModelPlan {
    plan_at(law, two_paths, &[])
}

/// [`plan`] with other values of the named parameters.
pub fn plan_at(law: &str, two_paths: bool, values: &[(&str, f64)]) -> ExecutableModelPlan {
    let text = include_str!("../../fixtures/one_compartment_multi_route.model.json");
    let mut package: Value = serde_json::from_str(text).unwrap();
    let model = &mut package["scientific_model"];
    let parameters = model["parameters"].as_array_mut().unwrap();
    let two_endpoints = law == "two endpoints";
    let first = if two_endpoints { "combined" } else { law };
    let keeps = |id: &str| {
        !id.starts_with("SIGMA")
            || (id == "SIGMA_ADD" && matches!(first, "additive" | "combined"))
            || (id == "SIGMA_PROP" && matches!(first, "proportional" | "combined"))
    };
    parameters.retain(|parameter| keeps(parameter["id"].as_str().unwrap()));
    if law == "lognormal" || two_endpoints {
        parameters.push(
            json!({"id": "SIGMA_LOG", "value": 0.2, "unit": {"symbol": "1"},
            "domain": "nonnegative", "role": "residual"}),
        );
    }
    for (id, value) in values {
        let named = parameters
            .iter_mut()
            .find(|parameter| parameter["id"] == *id);
        named.unwrap()["value"] = json!(value);
    }
    model["endpoints"][0]["likelihood"] = match first {
        "additive" => json!({"kind": "additive_normal", "sigma_add": "SIGMA_ADD"}),
        "proportional" => json!({"kind": "proportional_normal", "sigma_prop": "SIGMA_PROP"}),
        "combined" => {
            json!({"kind": "combined_normal", "sigma_add": "SIGMA_ADD", "sigma_prop": "SIGMA_PROP"})
        }
        "lognormal" => json!({"kind": "log_normal", "sigma_log": "SIGMA_LOG"}),
        other => panic!("no law `{other}`"),
    };
    if two_endpoints {
        let mut second = model["endpoints"][0].clone();
        second["id"] = json!("DV2");
        second["likelihood"] = json!({"kind": "log_normal", "sigma_log": "SIGMA_LOG"});
        model["endpoints"].as_array_mut().unwrap().push(second);
    }
    if two_paths {
        let usual = model["individual_parameters"][2]["expression"].take();
        model["individual_parameters"][2]["expression"] = json!({"op": "select", "cmp": "gt",
            "lhs": {"op": "covariate", "id": "FAST"},
            "rhs": {"op": "constant", "value": 0.5},
            "then": {"op": "fixed", "id": "Ka"}, "otherwise": usual});
    }
    let package = serde_json::to_vec(&package).unwrap();
    load_model_package(&package)
        .unwrap()
        .package
        .compile()
        .unwrap()
}

/// What `subjects` have beside their doses, about one a day at irregular times.
#[derive(Clone, Copy)]
pub struct Records {
    pub doses: usize,
    /// Samples, spread over the doses.
    pub samples: usize,
    /// Intravenous boluses and infusions among the oral doses, samples at a dose's own time, a
    /// missing and an excluded record.
    pub mixed: bool,
    /// Samples of `DV` and `DV2` in turn, for the plan of two endpoints.
    pub two_endpoints: bool,
}

pub fn population(subjects: usize, records: Records, seed: u64) -> Vec<SubjectEvents> {
    let mut stream = Stream(seed);
    let mut rows = Vec::new();
    for at in 0..subjects {
        let subject = format!("s{at}");
        let mut row = |time: f64, order: i32, body: Value| {
            let mut row = json!({"subject": subject, "time": time, "order": order,
                "source_row": rows.len()});
            for (key, value) in body.as_object().unwrap() {
                row[key] = value.clone();
            }
            if records.two_endpoints && body["kind"].as_str().unwrap().ends_with("observation") {
                row["endpoint"] = json!(["DV", "DV2"][rows.len() % 2]);
            }
            rows.push(row);
        };
        let fast = (at % 2) as f64;
        row(
            0.0,
            0,
            json!({"kind": "covariate_value", "covariate": "FAST", "value": fast}),
        );
        let mut sampled = 0;
        for dose in 0..records.doses {
            let time = 24.0 * dose as f64 + 4.0 * stream.next();
            let kind = if records.mixed { dose % 4 } else { 0 };
            row(
                time,
                0,
                match kind {
                    1 => json!({"kind": "dose", "administration": "iv", "amount": 80.0}),
                    2 => json!({"kind": "dose", "administration": "iv", "amount": 100.0,
                        "rate": 50.0, "duration": 2.0}),
                    _ => json!({"kind": "dose", "administration": "extravascular",
                        "amount": 100.0}),
                },
            );
            while sampled * records.doses < (dose + 1) * records.samples {
                sampled += 1;
                let value = 0.5 + 4.0 * stream.next();
                if records.mixed && sampled % 7 == 3 {
                    row(time, 1, json!({"kind": "observation", "value": value}));
                    continue;
                }
                let body = match (records.mixed, sampled % 7) {
                    (true, 5) => json!({"kind": "missing_observation"}),
                    (true, 6) => json!({"kind": "excluded_observation", "value": value,
                        "reason": "haemolysed"}),
                    _ => json!({"kind": "observation", "value": value}),
                };
                // Between this dose and the next, which is 20 hours off at the least.
                let after = 0.25 + (sampled % 5) as f64 * 3.5 + 0.2 * stream.next();
                row(time + after, 1, body);
            }
        }
    }
    let document = json!({"schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "covariates": [{"id": "FAST", "missingness": {"policy": "forbidden"},
            "value": {"type": "numeric", "unit": "1", "lower": 0.0, "upper": 1.0}}],
        "records": rows});
    let document = serde_json::to_vec(&document).unwrap();
    let document = mantra_data::load_event_document(&document)
        .unwrap()
        .document;
    mantra_data::compile_event_document(&document)
        .unwrap()
        .subjects
}

/// `count` random-effect vectors of `width`, end to end, within about two standard deviations.
pub fn effects(count: usize, width: usize, seed: u64) -> Vec<f64> {
    let mut stream = Stream(seed);
    (0..count * width)
        .map(|_| 1.2 * (stream.next() - 0.5))
        .collect()
}

/// Every third observation of `population` made one below a limit, the observation itself.
pub fn censor_every_third(population: &mut [SubjectEvents]) {
    for subject in population {
        let mut seen = 0;
        for record in &mut subject.events {
            if let EventKind::Observation { value } = record.event {
                seen += 1;
                if seen % 3 == 0 {
                    record.event = EventKind::left_censored(value);
                }
            }
        }
    }
}
