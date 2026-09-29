//! Unit reparameterization evidence (issue #71).
//!
//! One scientific model is authored twice: in `h`, `mg`, `L` and in `min`, `ng`, `mL`. With every
//! number converted by an exact factor the two must predict the same physical concentrations, and
//! either model fed the other's events must be rejected — never evaluated on unconverted scalars.
//! The conversion factors here are written down by hand (not derived from the unit engine) so
//! the check is independent of the implementation it audits.

use mantra_data::{compile_event_document, load_event_document, CanonicalEventUnits};
use mantra_engine::simulate_subject;
use mantra_engine::unit_boundary::validate_plan_against_units;
use mantra_model::{load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy};
use serde_json::{json, Value};

const MODEL: &str = include_str!("../../../fixtures/one_compartment_oral.model.json");
const EVENTS: &str = include_str!("../../../fixtures/one_compartment_oral.events.json");

// 1 h = 60 min; 1 mg = 1e6 ng; 1 L = 1e3 mL; therefore 1 mg/L = 1e3 ng/mL.
const MIN_PER_H: f64 = 60.0;
const NG_PER_MG: f64 = 1.0e6;
const ML_PER_L: f64 = 1.0e3;
const NG_PER_ML_PER_MG_PER_L: f64 = 1.0e3;

fn set_unit(node: &mut Value, symbol: &str) {
    node["unit"] = json!({ "symbol": symbol });
}

/// The oral fixture with an endpoint unit, in `h`/`mg`/`L` (the fixture's own units).
fn model_hours() -> Value {
    let mut model: Value = serde_json::from_str(MODEL).unwrap();
    model["scientific_model"]["endpoints"][0]["unit"] = json!({"symbol": "mg/L"});
    model
}

/// The same model with every parameter re-expressed in `min`, `ng`, `mL`.
fn model_minutes() -> Value {
    let mut model = model_hours();
    let scale = |id: &str| -> (f64, &'static str) {
        match id {
            "CL" => (ML_PER_L / MIN_PER_H, "mL/min"),
            "V" => (ML_PER_L, "mL"),
            "Ka" => (1.0 / MIN_PER_H, "1/min"),
            "SIGMA_ADD" => (NG_PER_ML_PER_MG_PER_L, "ng/mL"),
            _ => (1.0, "1"),
        }
    };
    for parameter in model["scientific_model"]["parameters"]
        .as_array_mut()
        .unwrap()
    {
        let id = parameter["id"].as_str().unwrap().to_string();
        let (factor, unit) = scale(&id);
        parameter["value"] = json!(parameter["value"].as_f64().unwrap() * factor);
        set_unit(parameter, unit);
    }
    for individual in model["scientific_model"]["individual_parameters"]
        .as_array_mut()
        .unwrap()
    {
        let unit = match individual["id"].as_str().unwrap() {
            "CL_i" => "mL/min",
            "V_i" => "mL",
            _ => "1/min",
        };
        set_unit(individual, unit);
    }
    model["scientific_model"]["endpoints"][0]["unit"] = json!({"symbol": "ng/mL"});
    model
}

fn events_hours() -> Value {
    serde_json::from_str(EVENTS).unwrap()
}

fn events_minutes() -> Value {
    let mut events = events_hours();
    events["units"] = json!({"time": "min", "amount": "ng", "concentration": "ng/mL"});
    for record in events["records"].as_array_mut().unwrap() {
        record["time"] = json!(record["time"].as_f64().unwrap() * MIN_PER_H);
        if let Some(amount) = record.get("amount").and_then(Value::as_f64) {
            record["amount"] = json!(amount * NG_PER_MG);
        }
        if let Some(value) = record.get("value").and_then(Value::as_f64) {
            record["value"] = json!(value * NG_PER_ML_PER_MG_PER_L);
        }
    }
    events
}

fn plan(model: &Value) -> ExecutableModelPlan {
    load_model_package(&serde_json::to_vec(model).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn population_and_units(events: &Value) -> (mantra_data::SegmentedPopulation, CanonicalEventUnits) {
    let loaded = load_event_document(&serde_json::to_vec(events).unwrap()).unwrap();
    let units = loaded.document.units.clone().unwrap();
    (compile_event_document(&loaded.document).unwrap(), units)
}

fn predictions(plan: &ExecutableModelPlan, events: &Value) -> Vec<(f64, f64)> {
    let (population, _) = population_and_units(events);
    let mut out = Vec::new();
    for subject in &population.subjects {
        for p in simulate_subject(
            plan,
            subject,
            &[0.0, 0.0, 0.0],
            GenericOdeSolverPolicy::default(),
        )
        .unwrap()
        {
            out.push((p.time, p.prediction));
        }
    }
    out
}

#[test]
fn equivalent_authoring_in_other_units_predicts_the_same_physical_concentrations() {
    let (hours, minutes) = (plan(&model_hours()), plan(&model_minutes()));
    let a = predictions(&hours, &events_hours());
    let b = predictions(&minutes, &events_minutes());
    assert_eq!(a.len(), b.len());
    assert!(a.len() >= 3);
    for ((t_a, c_a), (t_b, c_b)) in a.iter().zip(&b) {
        assert!(
            (t_a * MIN_PER_H - t_b).abs() <= 1e-9 * t_b.abs().max(1.0),
            "time"
        );
        let converted = c_a * NG_PER_ML_PER_MG_PER_L;
        assert!(
            (converted - c_b).abs() <= 1e-9 * converted.abs().max(1e-12),
            "concentration {converted} vs {c_b}"
        );
    }
}

#[test]
fn each_model_accepts_its_own_events_and_rejects_the_other_scale() {
    let (hours, minutes) = (plan(&model_hours()), plan(&model_minutes()));
    let (_, units_h) = population_and_units(&events_hours());
    let (_, units_m) = population_and_units(&events_minutes());
    assert!(validate_plan_against_units(&hours, &units_h).is_ok());
    assert!(validate_plan_against_units(&minutes, &units_m).is_ok());

    // Without an explicit conversion the raw numbers would evaluate — and be wrong by 60x or more.
    let wrong_time = validate_plan_against_units(&hours, &units_m)
        .unwrap_err()
        .to_string();
    assert!(wrong_time.contains("time unit"), "{wrong_time}");
    let wrong_time = validate_plan_against_units(&minutes, &units_h)
        .unwrap_err()
        .to_string();
    assert!(wrong_time.contains("time unit"), "{wrong_time}");
}

#[test]
fn a_single_wrong_scale_in_otherwise_consistent_units_is_caught() {
    // Only the amount is off (mg events against an ng model): time and concentration agree.
    let minutes = plan(&model_minutes());
    let mut events = events_minutes();
    events["units"]["amount"] = json!("mg");
    let (_, units) = population_and_units(&events);
    let error = validate_plan_against_units(&minutes, &units)
        .unwrap_err()
        .to_string();
    assert!(error.contains("amount"), "{error}");
}

#[test]
fn the_unconverted_numbers_really_are_wrong() {
    // Guards the rejection tests above against vacuity: if the hours model *were* fed the minutes
    // events, the predictions would differ grossly, so the boundary check is what protects us.
    let hours = plan(&model_hours());
    let right = predictions(&hours, &events_hours());
    let wrong = predictions(&hours, &events_minutes());
    let worst = right
        .iter()
        .zip(&wrong)
        .map(|((_, a), (_, b))| (a - b).abs() / a.abs().max(1e-12))
        .fold(0.0_f64, f64::max);
    assert!(
        worst > 1.0,
        "unconverted events changed predictions by only {worst}"
    );
}
