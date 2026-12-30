//! Bound resets against a plan (issue #495, `docs/reset-steady-state-conventions.md`): the hand
//! case of the decision record through binding and simulation, and the two refusals that need the
//! model, a reset to zero against a declared initial state and a reset inside a lag the model
//! gives.
//!
//! One compartment, first-order elimination with a half-life of 12 h (`CL / V = ln 2 / 12`),
//! `V = 20 L`, IV bolus doses. Every expected amount is written out by hand.

use mantra_data::{bind_csv, compile_event_document, CanonicalEventDocument, DataBindingProfile};
use mantra_engine::simulate_subject;
use mantra_engine::unit_boundary::validate_events_against_plan;
use mantra_model::{load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy};
use serde_json::{json, Value};

const VOLUME: f64 = 20.0;

/// The fixture with a 12 h half-life; `edit` changes the scientific model before it is compiled.
fn plan(edit: impl FnOnce(&mut Value)) -> ExecutableModelPlan {
    let mut package: Value = serde_json::from_str(include_str!(
        "../../../fixtures/one_compartment_iv_initial_state.model.json"
    ))
    .unwrap();
    let model = &mut package["scientific_model"];
    for parameter in model["parameters"].as_array_mut().unwrap() {
        if parameter["id"] == "CL" {
            parameter["value"] = json!(VOLUME * std::f64::consts::LN_2 / 12.0);
        }
    }
    edit(model);
    load_model_package(&serde_json::to_vec(&package).unwrap())
        .unwrap()
        .package
        .scientific_model
        .compile()
        .unwrap()
}

fn without_initial_state(model: &mut Value) {
    model["components"][0]
        .as_object_mut()
        .unwrap()
        .remove("initial_state");
}

/// The same system on the kernel that takes an infusion as well as a bolus. That kernel asks for a
/// peripheral or a depot; no record here gives an oral dose, so the depot stays empty.
fn with_infusions(model: &mut Value) {
    model["components"][0] = json!({
        "kind": "mammillary_linear", "id": "PK", "central_clearance": "CL_i",
        "central_volume": "V_i", "peripherals": [],
        "dosing": {"mode": "routes", "iv": {}, "extravascular": {"kind": "depot", "depots": [
            {"rate_constant": "Ka_i", "dosing": "bolus", "dose_fraction": null}]}}
    });
    model["individual_parameters"]
        .as_array_mut()
        .unwrap()
        .push(json!({
            "id": "Ka_i", "unit": {"symbol": "1/h"}, "expression": {"op": "constant", "value": 1.0}
        }));
}

fn bound(to: &str, rows: &str) -> CanonicalEventDocument {
    let mut profile: Value = serde_json::from_str(include_str!(
        "../../../fixtures/one_compartment_oral.binding.json"
    ))
    .unwrap();
    profile["event_codes"]["3"] = json!("reset");
    profile["event_codes"]["4"] = json!("reset_then_dose");
    profile["resets"] = json!({"to": to});
    profile["default_route"] = json!("bolus");
    let profile: DataBindingProfile = serde_json::from_value(profile).unwrap();
    let csv = format!("ID,TIME,EVID,AMT,DV,MDV,CENS,LLOQ,ORDER\n{rows}");
    let outcome = bind_csv(&profile, csv.as_bytes());
    outcome
        .document
        .unwrap_or_else(|| panic!("{:?}", outcome.report.diagnostics))
}

/// The amounts (concentration times volume) at the document's observation records, in order.
fn amounts(plan: &ExecutableModelPlan, document: &CanonicalEventDocument) -> Vec<f64> {
    validate_events_against_plan(plan, document).unwrap();
    let population = compile_event_document(document).unwrap();
    simulate_subject(
        plan,
        &population.subjects[0],
        &[0.0, 0.0],
        GenericOdeSolverPolicy::default(),
    )
    .unwrap()
    .iter()
    .map(|prediction| prediction.prediction * VOLUME)
    .collect()
}

#[track_caller]
fn close(found: &[f64], expected: &[f64]) {
    assert_eq!(found.len(), expected.len(), "{found:?}");
    for (found, expected) in found.iter().zip(expected) {
        assert!(
            (found - expected).abs() < 1e-9 * expected.max(1.0),
            "{found} vs {expected}"
        );
    }
}

/// 120 mg at 0 leaves 60 mg at 12 h. A reset-then-dose of 100 mg there holds `0 + 100`, not
/// `60 + 100`: 100 mg just after, 50 mg one half-life later. A wrong order of the row's two
/// records (dose, then reset) would give 0, and no reset 160 and 80.
const RESET_THEN_DOSE: &str = "s1,0,1,120,,1,0,,0\n\
     s1,12,0,,3.0,0,0,,1\n\
     s1,12,4,100,,1,0,,2\n\
     s1,12,0,,5.0,0,0,,9\n\
     s1,24,0,,2.5,0,0,,\n";

#[test]
fn a_reset_then_dose_with_60_mg_left_holds_100_mg() {
    let plan = plan(without_initial_state);
    for to in ["zero", "declared_initial"] {
        close(
            &amounts(&plan, &bound(to, RESET_THEN_DOSE)),
            &[60.0, 100.0, 50.0],
        );
    }
    // A reset row alone empties the compartment, and the dose after it starts from nothing.
    let reset = "s1,0,1,120,,1,0,,0\n\
         s1,12,3,,,1,0,,1\n\
         s1,18,0,,0.1,0,0,,\n\
         s1,24,1,80,,1,0,,0\n\
         s1,36,0,,2.0,0,0,,\n";
    close(&amounts(&plan, &bound("zero", reset)), &[0.0, 40.0]);
}

/// The fixture declares 60 mg in the central compartment at the state start. MANTRA's reset
/// restores it, so the reset-then-dose holds `60 + 100`: the source's meaning has to be that one.
#[test]
fn a_reset_to_zero_is_refused_where_the_model_declares_an_initial_amount() {
    let plan = plan(|_| {});
    let error = validate_events_against_plan(&plan, &bound("zero", RESET_THEN_DOSE))
        .unwrap_err()
        .to_string();
    for part in [
        "resets.to = zero",
        "central",
        "declared_initial",
        "decision 2",
    ] {
        assert!(error.contains(part), "`{error}` lacks `{part}`");
    }
    // 60 + 120 at 0 leaves 90 at 12 h; the reset restores 60 and the dose adds 100.
    close(
        &amounts(&plan, &bound("declared_initial", RESET_THEN_DOSE)),
        &[90.0, 160.0, 80.0],
    );
    // A document with no reset row asks nothing of the plan, whatever it declares.
    let no_reset = bound("zero", "s1,0,1,120,,1,0,,0\ns1,12,0,,3.0,0,0,,\n");
    validate_events_against_plan(&plan, &no_reset).unwrap();
}

#[test]
fn a_reset_inside_a_lag_the_model_gives_is_refused_and_one_after_it_is_bound() {
    let lagged = |lag: Value| {
        plan(move |model| {
            without_initial_state(model);
            model["parameters"].as_array_mut().unwrap().push(json!({
                "id": "TLAG", "value": 3.0, "unit": {"symbol": "h"},
                "domain": "positive", "role": "structural"
            }));
            model["individual_parameters"]
                .as_array_mut()
                .unwrap()
                .push(json!({
                    "id": "TLAG_i", "unit": {"symbol": "h"},
                    "expression": {"op": "fixed", "id": "TLAG"}
                }));
            model["dose_values"] = json!({ "lag": lag });
        })
    };
    let literal = lagged(json!({"source": "literal", "value": 3.0}));
    let rows = |reset_at: f64| {
        format!("s1,0,1,120,,1,0,,0\ns1,{reset_at},3,,,1,0,,\ns1,27,0,,0.1,0,0,,\n")
    };
    let error = validate_events_against_plan(&literal, &bound("zero", &rows(2.0)))
        .unwrap_err()
        .to_string();
    for part in [
        "the reset on row 1 at time 2",
        "dose lag of 3",
        "the dose of row 0 at time 0",
        "decision 3",
    ] {
        assert!(error.contains(part), "`{error}` lacks `{part}`");
    }
    // The dose arrives at 3 h; a reset at 15 h (60 mg left) empties the compartment.
    close(&amounts(&literal, &bound("zero", &rows(15.0))), &[0.0]);

    // A lag that is a parameter moves with it, and this binding does not decide it.
    let parameter = lagged(json!({"source": "individual", "id": "TLAG_i"}));
    let error = validate_events_against_plan(&parameter, &bound("zero", &rows(15.0)))
        .unwrap_err()
        .to_string();
    assert!(error.contains("is the parameter TLAG_i"), "{error}");
}

const DOSING_HEADER: &str = "ID,TIME,EVID,AMT,DV,MDV,CENS,LLOQ,ORDER,RATE,ADDL,II,SS";

/// A NONMEM-style dataset bound under the named set, its steady-state codes declared.
fn coded(route: &str, rows: &str) -> CanonicalEventDocument {
    let mut profile: Value = serde_json::from_str(include_str!(
        "../../../fixtures/one_compartment_oral.binding.json"
    ))
    .unwrap();
    for (key, column) in [
        ("rate", "RATE"),
        ("addl", "ADDL"),
        ("ii", "II"),
        ("ss", "SS"),
    ] {
        profile["columns"][key] = json!(column);
    }
    profile["conventions"] = json!("nonmem-codes/v1");
    profile["steady_state"] =
        json!({"codes": {"0": "none", "1": "replace", "2": "add", "3": "replace_from_current"}});
    profile["default_route"] = json!(route);
    let profile: DataBindingProfile = serde_json::from_value(profile).unwrap();
    let outcome = bind_csv(&profile, format!("{DOSING_HEADER}\n{rows}").as_bytes());
    outcome
        .document
        .unwrap_or_else(|| panic!("{:?}", outcome.report.diagnostics))
}

/// The decision record's table read from rows (issue #495): `k = ln 2 / 12`, so an interval of
/// 12 h halves the amount.
#[test]
fn steady_state_rows_hold_the_amounts_worked_out_by_hand() {
    let plan = plan(with_infusions);
    let k = std::f64::consts::LN_2 / 12.0;
    // SS = 1 over 77 mg given 5 h earlier, then ADDL as ordinary doses: the state stays periodic.
    let amounts_of = |route: &str, rows: &str| amounts(&plan, &coded(route, rows));
    close(
        &amounts_of(
            "bolus",
            "s1,0,1,77,.,1,0,.,2,.,.,.,.\n\
             s1,5,1,100,.,1,0,.,2,.,1,12,1\n\
             s1,5,0,.,1,0,0,.,9,.,.,.,.\n\
             s1,17,0,.,1,0,0,.,0,.,.,.,.\n\
             s1,17,0,.,1,0,0,.,9,.,.,.,.\n\
             s1,29,0,.,1,0,0,.,0,.,.,.,.\n",
        ),
        &[200.0, 100.0, 200.0, 100.0],
    );
    // SS = 2 where 40 mg would have remained, and SS = 3 as SS = 1.
    close(
        &amounts_of(
            "bolus",
            "s1,0,1,80,.,1,0,.,2,.,.,.,.\n\
             s1,12,1,100,.,1,0,.,2,.,.,12,2\n\
             s1,12,0,.,1,0,0,.,9,.,.,.,.\n",
        ),
        &[240.0],
    );
    close(
        &amounts_of(
            "bolus",
            "s1,0,1,80,.,1,0,.,2,.,.,.,.\n\
             s1,12,1,100,.,1,0,.,2,.,.,12,3\n\
             s1,12,0,.,1,0,0,.,9,.,.,.,.\n",
        ),
        &[200.0],
    );
    // 25 mg/h for 4 h every 12 h, at its end; then 25 mg/h for ever, which ends at the row.
    let end = 25.0 / k * (1.0 - mantra_types::math::powf(2.0, -1.0 / 3.0)) / 0.5;
    close(
        &amounts_of(
            "infusion",
            "s1,0,1,100,.,1,0,.,2,25,.,12,1\n\
             s1,4,0,.,1,0,0,.,9,.,.,.,.\n",
        ),
        &[end],
    );
    close(
        &amounts_of(
            "infusion",
            "s1,0,1,0,.,1,0,.,2,25,.,0,1\n\
             s1,0,0,.,1,0,0,.,9,.,.,.,.\n\
             s1,12,0,.,1,0,0,.,9,.,.,.,.\n",
        ),
        &[25.0 / k, 12.5 / k],
    );
}

/// `RATE = -2` leaves the duration to the model: 100 mg over 4 h where it gives one, and refused
/// where it does not, because the kernel would take the dose at once.
#[test]
fn a_model_given_infusion_is_refused_where_the_model_gives_none() {
    let rows = |code: &str| {
        format!(
            "s1,0,1,100,.,1,0,.,2,{code},.,.,.\n\
             s1,4,0,.,1,0,0,.,9,.,.,.,.\n"
        )
    };
    let gives = |quantity: &'static str, value: f64| {
        plan(move |model| {
            with_infusions(model);
            model["components"][0]["dosing"]["iv"]["dose_values"] = json!({
                quantity: {"source": "literal", "value": value}
            });
        })
    };
    let k = std::f64::consts::LN_2 / 12.0;
    let expected = 25.0 / k * (1.0 - mantra_types::math::powf(2.0, -1.0 / 3.0));
    for (code, quantity, value) in [("-2", "duration", 4.0), ("-1", "rate", 25.0)] {
        close(
            &amounts(&gives(quantity, value), &coded("infusion", &rows(code))),
            &[expected],
        );
    }
    for (plan, code, what) in [
        (plan(with_infusions), "-2", "infusion duration"),
        (gives("rate", 25.0), "-2", "infusion duration"),
        (gives("duration", 4.0), "-1", "infusion rate"),
    ] {
        let error = validate_events_against_plan(&plan, &coded("infusion", &rows(code)))
            .unwrap_err()
            .to_string();
        assert!(error.contains(what), "{error}");
        assert!(error.contains("dose_values"), "{error}");
    }
}
