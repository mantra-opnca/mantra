//! Bitwise parity guard for the absorption-history kernels (issue #99, Part B).
//!
//! `mammillary_linear` `absorption` dosing and `transit_absorption_linear` keep a subject's dose
//! *history* rather than compartment amounts. Making their per-dose quantities resolvable from the
//! pre-dose state changes how that history is stored and consumed, and the change must leave every
//! model *without* an event-scoped source exactly as it was. This test runs both kernels at every
//! derivative order on models that exercise each absorption model (first-order, zero-order by rate
//! and by duration, parallel pathways, k0ka, k0ka*), event-supplied lag, bioavailability and rate,
//! individual and literal sources, peripheral compartments, overlapping doses and a full reset, and
//! compares a hash of the complete `Debug` rendering of each result (every `f64` printed in its
//! shortest exactly-round-tripping form) with `tests/golden/absorption_history.json`.
//!
//! The golden file was generated from the code *before* the Part B changes. Regenerate only for an
//! intended numerical change: `MANTRA_UPDATE_GOLDEN=1 cargo test -p mantra-engine --test
//! absorption_history_golden`.

use mantra_types::math;

use std::collections::BTreeMap;
use std::path::PathBuf;

use mantra_data::{compile_events, DoseAdministration, EventKind, EventRecord, SubjectEvents};
use mantra_engine::{
    simulate_subject, simulate_subject_with_joint_higher_order_sensitivities,
    simulate_subject_with_joint_second_order_sensitivities,
    simulate_subject_with_joint_third_order_sensitivities,
    simulate_subject_with_second_order_sensitivities, simulate_subject_with_sensitivities,
};
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy, GradingPolicy,
};
use mantra_types::SubjectId;
use serde_json::{json, Value};

fn fixture(name: &str) -> Value {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures")
        .join(name);
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

fn plan_of(document: &Value) -> ExecutableModelPlan {
    load_model_package(&serde_json::to_vec(document).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn source(kind: &str) -> Value {
    match kind {
        "event" => json!({"source": "event"}),
        other => {
            let (tag, rest) = other.split_once(':').unwrap();
            match tag {
                "individual" => json!({"source": "individual", "id": rest}),
                "literal" => json!({"source": "literal", "value": rest.parse::<f64>().unwrap()}),
                _ => panic!("unknown source {other}"),
            }
        }
    }
}

/// Which quantities the event records for each dose.
#[derive(Clone, Copy, Default)]
struct Supplied {
    lag: bool,
    bioavailability: bool,
    rate: bool,
}

struct Case {
    name: &'static str,
    model: Value,
    supplied: Supplied,
    peripheral: bool,
}

fn mammillary_cases() -> Vec<Case> {
    let s = source;
    let cases: Vec<(&str, Value, Supplied)> = vec![
        (
            "first_order",
            json!({"model": "first_order", "amount": s("event"), "rate": s("individual:KA_i"),
                   "lag": s("event"), "bioavailability": s("event")}),
            Supplied {
                lag: true,
                bioavailability: true,
                rate: false,
            },
        ),
        (
            "zero_order_rate",
            json!({"model": "zero_order", "amount": s("event"), "rate": s("event"),
                   "lag": s("individual:TLAG_i"), "bioavailability": s("individual:F_i")}),
            Supplied {
                lag: false,
                bioavailability: false,
                rate: true,
            },
        ),
        (
            "zero_order_duration",
            json!({"model": "zero_order", "amount": s("event"), "duration": s("individual:TK0_i"),
                   "lag": s("event"), "bioavailability": s("event")}),
            Supplied {
                lag: true,
                bioavailability: true,
                rate: false,
            },
        ),
        (
            "parallel",
            json!({"model": "parallel", "amount": s("event"),
                   "bioavailability": s("individual:F_i"),
                   "pathways": [
                       {"kind": "zero_order", "fraction": s("individual:FK0_i"),
                        "duration": s("individual:TK0_i"), "lag": s("individual:TLAG_i")},
                       {"kind": "first_order", "fraction": s("literal:0.35"),
                        "rate": s("individual:KA_i"), "lag": s("literal:1.2")}]}),
            Supplied::default(),
        ),
        (
            "k0ka",
            json!({"model": "k0ka", "amount": s("event"),
                   "zero_order_fraction": s("individual:FK0_i"),
                   "duration": s("individual:TK0_i"), "rate": s("individual:KA_i"),
                   "lag": s("individual:TLAG_i"), "bioavailability": s("individual:F_i")}),
            Supplied::default(),
        ),
        (
            "k0ka_star",
            json!({"model": "k0ka_star", "amount": s("event"),
                   "zero_order_fraction": s("individual:FK0_i"),
                   "duration": s("individual:TK0_i"),
                   "lag": s("event"), "bioavailability": s("event")}),
            Supplied {
                lag: true,
                bioavailability: true,
                rate: false,
            },
        ),
    ];
    let mut out = Vec::new();
    for (name, absorption, supplied) in cases {
        for peripheral in [false, true] {
            if peripheral && !matches!(name, "first_order" | "k0ka" | "parallel") {
                continue;
            }
            let mut document = fixture("mammillary_k0ka.model.json");
            let model = &mut document["scientific_model"];
            model["components"][0]["dosing"]["model"] = absorption.clone();
            model["random_effects"] = json!([{
                "id": "IIV", "effects": ["ETA_CL", "ETA_TK0", "ETA_KA", "ETA_TLAG"],
                "covariance": [[0.09, 0.0, 0.0, 0.0], [0.0, 0.04, 0.0, 0.0],
                               [0.0, 0.0, 0.05, 0.0], [0.0, 0.0, 0.0, 0.02]]}]);
            for parameter in model["individual_parameters"].as_array_mut().unwrap() {
                if parameter["id"] == "CL_i" {
                    parameter["expression"] = json!({"op": "multiply", "args": [
                        {"op": "fixed", "id": "CL"},
                        {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_CL"}}]});
                }
            }
            if peripheral {
                model["parameters"].as_array_mut().unwrap().extend([
                    json!({"id": "Q", "value": 1.5, "unit": {"symbol": "L/h"},
                           "domain": "positive", "role": "structural"}),
                    json!({"id": "V2", "value": 25.0, "unit": {"symbol": "L"},
                           "domain": "positive", "role": "structural"}),
                ]);
                model["individual_parameters"]
                    .as_array_mut()
                    .unwrap()
                    .extend([
                        json!({"id": "Q_i", "unit": {"symbol": "L/h"},
                           "expression": {"op": "fixed", "id": "Q"}}),
                        json!({"id": "V2_i", "unit": {"symbol": "L"},
                           "expression": {"op": "fixed", "id": "V2"}}),
                    ]);
                model["components"][0]["peripherals"] =
                    json!([{"clearance": "Q_i", "volume": "V2_i"}]);
            }
            out.push(Case {
                name: Box::leak(
                    format!(
                        "mammillary/{name}{}",
                        if peripheral { "+peripheral" } else { "" }
                    )
                    .into_boxed_str(),
                ),
                model: document,
                supplied,
                peripheral,
            });
        }
    }
    out
}

fn transit_cases() -> Vec<Case> {
    let mut cases = Vec::new();
    let mut fixed_n3 = fixture("one_compartment_transit_fixed_n.model.json");
    cases.push(("transit/fixed_n3", std::mem::take(&mut fixed_n3)));
    let mut non_integer = fixture("two_compartment_transit_savic.model.json");
    non_integer["scientific_model"]["components"][0]["absorption"]["n"] = json!(2.5);
    cases.push(("transit/fixed_n2.5+peripheral", non_integer));
    cases.push((
        "transit/savic+peripheral",
        fixture("two_compartment_transit_savic.model.json"),
    ));
    cases
        .into_iter()
        .map(|(name, model)| Case {
            name,
            model,
            supplied: Supplied {
                lag: true,
                bioavailability: true,
                rate: false,
            },
            peripheral: false,
        })
        .collect()
}

fn record(row: usize, time: f64, event: EventKind) -> EventRecord {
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

/// Three overlapping extravascular doses, a full reset and a dose after it; observations between.
fn subject(supplied: Supplied) -> SubjectEvents {
    let dose = |row: usize, time: f64, amount: f64, lag: f64, bio: f64, rate: f64| {
        record(
            row,
            time,
            EventKind::Dose {
                administration: DoseAdministration::Extravascular,
                amount: Some(amount),
                rate: supplied.rate.then_some(rate),
                duration: None,
                lag: supplied.lag.then_some(lag),
                bioavailability: supplied.bioavailability.then_some(bio),
                tags: Default::default(),
            },
        )
    };
    let observe = |row: usize, time: f64| record(row, time, EventKind::Observation { value: 1.0 });
    compile_events(&[
        dose(0, 0.0, 100.0, 0.4, 0.9, 20.0),
        observe(1, 0.7),
        observe(2, 2.0),
        observe(3, 5.0),
        dose(4, 6.0, 80.0, 0.6, 0.8, 25.0),
        observe(5, 6.3),
        observe(6, 9.0),
        dose(7, 12.0, 120.0, 0.5, 0.85, 30.0),
        observe(8, 13.0),
        observe(9, 18.0),
        record(
            10,
            20.0,
            EventKind::Reset {
                compartments: Vec::new(),
                assignment: None,
                steady_state: None,
            },
        ),
        observe(11, 21.0),
        dose(12, 24.0, 90.0, 0.3, 0.95, 22.0),
        observe(13, 25.0),
        observe(14, 27.5),
        observe(15, 40.0),
    ])
    .unwrap()
    .subjects
    .remove(0)
}

fn digest(text: &str) -> String {
    // FNV-1a, 64 bit: a stable fingerprint of the exact text.
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for byte in text.bytes() {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{hash:016x}:{}", text.len())
}

fn fingerprint<T: std::fmt::Debug, E: std::fmt::Debug>(result: Result<T, E>) -> String {
    match result {
        // `Prediction.endpoint` (issue #46) is always 0, and `Prediction.uloq`/`lag` (issue #82)
        // and `Prediction.summary` (issue #206) always `None`, for these cases; none of them
        // existed when the goldens were recorded. Stripping their Debug text keeps every recorded
        // digest valid, so agreement still proves every other field is bit-for-bit unchanged.
        // `Prediction.clocks` (issue #303), `Prediction.record_values` (issue #329) and
        // `Prediction.state` (issue #197) are `None` too. The later fields are stripped first:
        // removing `state`, then `record_values`, then `clocks`, then `summary`, restores the exact
        // suffix the next strip expects.
        Ok(value) => digest(
            &format!("{value:?}")
                .replace("endpoint: 0, ", "")
                .replace("uloq: None, ", "")
                .replace(", state: None }", " }")
                .replace(", record_values: None }", " }")
                .replace(", clocks: None }", " }")
                .replace(", summary: None }", " }")
                .replace(", lag: None }", " }"),
        ),
        Err(error) => format!("error:{}", digest(&format!("{error:?}"))),
    }
}

fn golden_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/golden/absorption_history.json")
}

#[test]
fn absorption_history_kernels_reproduce_the_recorded_results_bit_for_bit() {
    let solver = GenericOdeSolverPolicy::default();
    let mut actual = BTreeMap::new();
    for case in mammillary_cases().into_iter().chain(transit_cases()) {
        let plan = plan_of(&case.model);
        let subject = subject(case.supplied);
        let eta: Vec<f64> = (0..plan.eta_dimension())
            .map(|i| 0.11 * (math::sin(i as f64 * 1.9)) + 0.04 - 0.02 * i as f64)
            .collect();
        let mut put = |what: &str, value: String| {
            actual.insert(format!("{}/{what}", case.name), value);
        };
        put(
            "value",
            fingerprint(simulate_subject(&plan, &subject, &eta, solver)),
        );
        put(
            "first_order",
            fingerprint(simulate_subject_with_sensitivities(
                &plan, &subject, &eta, solver,
            )),
        );
        put(
            "second_order",
            fingerprint(simulate_subject_with_second_order_sensitivities(
                &plan, &subject, &eta, solver,
            )),
        );
        put(
            "joint_second_order",
            fingerprint(simulate_subject_with_joint_second_order_sensitivities(
                &plan, &subject, &eta, solver,
            )),
        );
        put(
            "joint_third_order",
            fingerprint(simulate_subject_with_joint_third_order_sensitivities(
                &plan,
                &subject,
                &eta,
                GradingPolicy::Dense,
                solver,
            )),
        );
        put(
            "joint_higher_order",
            fingerprint(simulate_subject_with_joint_higher_order_sensitivities(
                &plan,
                &subject,
                &eta,
                GradingPolicy::HessianVector,
                solver,
            )),
        );
        let _ = case.peripheral;
    }
    let path = golden_path();
    if std::env::var_os("MANTRA_UPDATE_GOLDEN").is_some() {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, serde_json::to_string_pretty(&actual).unwrap() + "\n").unwrap();
        return;
    }
    let expected: BTreeMap<String, String> =
        serde_json::from_slice(&std::fs::read(&path).expect("golden file")).unwrap();
    let mut differences = Vec::new();
    for (key, want) in &expected {
        match actual.get(key) {
            Some(got) if got == want => {}
            Some(got) => differences.push(format!("{key}: recorded {want}, now {got}")),
            None => differences.push(format!("{key}: no longer produced")),
        }
    }
    for key in actual.keys().filter(|key| !expected.contains_key(*key)) {
        differences.push(format!("{key}: not in the golden file"));
    }
    assert!(differences.is_empty(), "{}", differences.join("\n"));
}
