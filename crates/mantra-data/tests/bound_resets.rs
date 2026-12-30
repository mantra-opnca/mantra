//! Bound resets (`EVID` 3 and 4, issue #495; decisions 1 to 4 of
//! `docs/reset-steady-state-conventions.md`): a reset row binds to a canonical reset of every
//! compartment, a reset-then-dose row to two ordered records with the row's lineage, the profile
//! says what the source's reset meant, and what a reset would leave undecided is refused by name
//! with its rows. The expected records are written out by hand.

use mantra_data::{
    bind_csv, DataBindingOutcome, DataBindingProfile, EventKind, ResetDeclaration, ResetTarget,
};
use serde_json::{json, Value};

fn profile() -> Value {
    let mut profile: Value = serde_json::from_str(include_str!(
        "../../../fixtures/one_compartment_oral.binding.json"
    ))
    .unwrap();
    profile["event_codes"]["3"] = json!("reset");
    profile["event_codes"]["4"] = json!("reset_then_dose");
    profile["resets"] = json!({"to": "zero"});
    profile["default_route"] = json!("bolus");
    profile["columns"]["rate"] = json!("RATE");
    profile["columns"]["addl"] = json!("ADDL");
    profile["columns"]["ii"] = json!("II");
    profile
}

fn bind(profile: &Value, csv: &str) -> DataBindingOutcome {
    let profile: DataBindingProfile = serde_json::from_value(profile.clone()).unwrap();
    bind_csv(&profile, csv.as_bytes())
}

#[track_caller]
fn refused(profile: &Value, rows: &str, expected: &[&str]) {
    let outcome = bind(profile, &format!("{HEADER}\n{rows}"));
    assert!(outcome.document.is_none(), "expected a refusal of {rows}");
    let message = &outcome.report.diagnostics[0].message;
    for part in expected {
        assert!(message.contains(part), "`{message}` lacks `{part}`");
    }
}

const HEADER: &str = "ID,TIME,EVID,AMT,DV,MDV,CENS,LLOQ,ORDER,RATE,ADDL,II";

/// `(kind, time, order, source_row)` of every record of the bound document, in its order.
fn shape(outcome: &DataBindingOutcome) -> Vec<(&'static str, f64, Option<i32>, usize)> {
    outcome
        .document
        .as_ref()
        .unwrap_or_else(|| panic!("{:?}", outcome.report.diagnostics))
        .records
        .iter()
        .map(|record| {
            let kind = match &record.event {
                EventKind::Reset {
                    compartments,
                    assignment,
                    steady_state,
                } => {
                    assert!(compartments.is_empty() && assignment.is_none());
                    assert!(steady_state.is_none());
                    "reset"
                }
                EventKind::Dose { .. } => "dose",
                _ => "other",
            };
            (kind, record.time, record.order, record.source_row)
        })
        .collect()
}

#[test]
fn a_reset_row_is_one_reset_and_a_reset_then_dose_row_two_ordered_records_of_its_row() {
    let csv = format!(
        "{HEADER}\n\
         s1,0,1,120,,1,0,,0,,,\n\
         s1,6,0,,4.2,0,0,,,,,\n\
         s1,12,4,100,,1,0,,5,,,\n\
         s1,12,0,,5.0,0,0,,9,,,\n\
         s1,30,3,,,1,0,,,,,\n\
         s1,31,0,,0.1,0,0,,,,,\n"
    );
    let outcome = bind(&profile(), &csv);
    assert_eq!(
        shape(&outcome),
        vec![
            ("dose", 0.0, Some(0), 0),
            ("other", 6.0, None, 1),
            // One row, two records: the reset at the row's order, the dose right after it.
            ("reset", 12.0, Some(5), 2),
            ("dose", 12.0, Some(6), 2),
            ("other", 12.0, Some(9), 3),
            ("reset", 30.0, None, 4),
            ("other", 31.0, None, 5),
        ]
    );
    let document = outcome.document.as_ref().unwrap();
    assert_eq!(
        document.resets,
        Some(ResetDeclaration {
            to: ResetTarget::Zero
        })
    );
    // The dose of the reset-then-dose row is the row's own dose.
    assert!(matches!(
        document.records[3].event,
        EventKind::Dose { amount: Some(amount), .. } if amount == 100.0
    ));
    // Both records of row 2 are in its lineage, with what the binding did.
    let lineage = outcome
        .report
        .lineage
        .iter()
        .find(|entry| entry.source_row == 2)
        .unwrap();
    assert_eq!(lineage.canonical_indices, vec![2, 3]);
    let said = lineage.derivations.join("; ");
    assert!(said.contains("reset_then_dose"), "{said}");
    assert!(said.contains("resets.to = zero"), "{said}");
    assert!(
        said.contains("the reset at order 5, the dose at order 6"),
        "{said}"
    );
}

#[test]
fn a_declared_reset_priority_orders_a_reset_then_dose_row_with_no_order_cell() {
    let mut profile = profile();
    profile["event_priorities"] = json!({"reset": 2, "observation": 8});
    let csv = format!(
        "{HEADER}\n\
         s1,0,1,120,,1,0,,0,,,\n\
         s1,12,4,100,,1,0,,,,,\n\
         s1,12,0,,5.0,0,0,,,,,\n"
    );
    assert_eq!(
        shape(&bind(&profile, &csv)),
        vec![
            ("dose", 0.0, Some(0), 0),
            ("reset", 12.0, Some(2), 1),
            ("dose", 12.0, Some(3), 1),
            ("other", 12.0, Some(8), 2),
        ]
    );
    // With neither an order cell nor a priority, which comes first is not said.
    refused(
        &self::profile(),
        "s1,12,4,100,,1,0,,,,,\n",
        &[
            "reset_then_dose row needs an order",
            "event_priorities.reset",
        ],
    );
}

#[test]
fn what_the_reset_meant_is_declared_or_the_profile_is_refused() {
    let mut silent = profile();
    silent.as_object_mut().unwrap().remove("resets");
    refused(&silent, "s1,0,3,,,1,0,,,,,\n", &["needs `resets.to`"]);

    let mut unused = profile();
    unused["event_codes"] = json!({"0": "observation", "1": "dose"});
    refused(
        &unused,
        "s1,0,1,100,,1,0,,0,,,\n",
        &["`resets` is declared and no EVID class is a reset"],
    );

    // The earlier profile version has no reset class: it is not read as one.
    let mut earlier = profile();
    earlier["schema_version"] = json!("mantra.data-binding/v1alpha1");
    refused(&earlier, "s1,0,3,,,1,0,,,,,\n", &["issue #495"]);

    // A profile that binds no reset is written as it was, and so is its document.
    let plain: DataBindingProfile = serde_json::from_str(include_str!(
        "../../../fixtures/one_compartment_oral.binding.json"
    ))
    .unwrap();
    let written = serde_json::to_value(&plain).unwrap();
    assert!(written.get("resets").is_none());
    assert!(written["event_priorities"].get("reset").is_none());
    let bound = bind_csv(
        &plain,
        b"ID,TIME,EVID,AMT,DV,MDV,CENS,LLOQ,ORDER\ns1,0,1,100,,1,0,,0\n",
    );
    let document = serde_json::to_value(bound.document.unwrap()).unwrap();
    assert!(document.get("resets").is_none());
}

#[test]
fn a_reset_row_carries_no_value_and_no_dose_field() {
    refused(
        &profile(),
        "s1,5,3,,2.0,0,0,,,,,\n",
        &["a reset row carries DV"],
    );
    refused(
        &profile(),
        "s1,5,3,50,,1,0,,,,,\n",
        &["a reset row carries AMT", "reset_then_dose"],
    );
    refused(
        &profile(),
        "s1,5,4,50,2.0,0,0,,1,,,\n",
        &["a reset row carries DV"],
    );
}

#[test]
fn a_reset_while_something_is_still_running_is_refused_with_its_rows() {
    // A 4 h infusion from time 0 (100 at 25 per hour); a reset at 2 falls inside it.
    let mut infused = profile();
    infused["default_route"] = json!("infusion");
    refused(
        &infused,
        "s1,0,1,100,,1,0,,0,25,,\n\
         s1,2,3,,,1,0,,,,,\n",
        &[
            "the reset on row 1 at time 2",
            "infusion of row 0",
            "decision 3",
        ],
    );
    // The same reset once the infusion has ended is bound.
    let ended = bind(
        &infused,
        &format!("{HEADER}\ns1,0,1,100,,1,0,,0,25,,\ns1,4,3,,,1,0,,1,,,\n"),
    );
    assert_eq!(shape(&ended).len(), 2);

    // An infusion whose rate the model gives cannot be placed against the reset by the data.
    refused(
        &infused,
        "s1,0,1,100,,1,0,,0,,,\n\
         s1,30,3,,,1,0,,,,,\n",
        &[
            "whose rate and duration the model gives",
            "state RATE or DUR",
        ],
    );

    // Three repeats every 12 h after a dose at 0: the last is at 36, so a reset at 30 falls
    // before it; one at 40 does not.
    refused(
        &profile(),
        "s1,0,1,100,,1,0,,0,,3,12\n\
         s1,30,4,100,,1,0,,0,,,\n",
        &[
            "the reset on row 1 at time 30",
            "row 0's ADDL",
            "a repeat at time 36",
        ],
    );
    let after = bind(
        &profile(),
        &format!("{HEADER}\ns1,0,1,100,,1,0,,0,,3,12\ns1,40,4,100,,1,0,,0,,,\n"),
    );
    assert_eq!(shape(&after).len(), 6);
}

#[test]
fn time_does_not_go_back_after_a_reset() {
    refused(
        &profile(),
        "s1,0,1,100,,1,0,,0,,,\n\
         s1,24,0,,1.0,0,0,,,,,\n\
         s1,48,4,100,,1,0,,0,,,\n\
         s1,2,0,,3.0,0,0,,,,,\n",
        &[
            "row 3 at time 2 follows the reset on row 2 at time 48",
            "a time column that increases",
            "a separate subject identifier per period",
            "decision 4",
        ],
    );
}
