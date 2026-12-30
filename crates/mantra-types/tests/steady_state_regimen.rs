//! What a steady-state regimen refuses, and which of its infusions still run at the reset
//! (issue #495): held to a table worked out by hand.

use mantra_types::steady_state::{running, SteadyStateRegimen};
use serde_json::{json, Value};

fn regimen(fields: Value) -> SteadyStateRegimen {
    let mut whole = json!({"administration": "iv", "mode": "replace"});
    let fields = fields.as_object().unwrap().clone();
    whole.as_object_mut().unwrap().extend(fields);
    serde_json::from_value(whole).unwrap()
}

#[test]
fn a_regimen_that_means_nothing_is_refused_by_the_field_at_fault() {
    for (fields, words) in [
        (
            json!({"amount": 0.0, "interval": 12.0}),
            "amount must be positive and finite; got 0",
        ),
        (
            json!({"rate": -1.0}),
            "rate must be positive and finite; got -1",
        ),
        (
            json!({"amount": 1.0, "interval": 0.0}),
            "interval must be positive and finite",
        ),
        (
            json!({"amount": 1.0, "interval": 12.0, "lag": -0.5}),
            "lag must be non-negative",
        ),
        (
            json!({"amount": 1.0, "interval": 12.0, "bioavailability": 1.5}),
            "must lie in (0, 1]; got 1.5",
        ),
        (
            json!({"amount": 1.0}),
            "without an interval is a constant infusion",
        ),
        (
            json!({"rate": 1.0, "lag": 1.0}),
            "without an interval is a constant infusion",
        ),
        (
            json!({"amount": 1.0, "interval": 12.0, "lag": 12.0}),
            "lag 12 is not shorter than its interval 12",
        ),
        (
            json!({"amount": 10.0, "rate": 2.0, "duration": 4.0, "interval": 12.0}),
            "are inconsistent",
        ),
        (
            json!({"rate": 2.0, "interval": 12.0}),
            "needs a second of amount, rate and duration",
        ),
        (
            json!({"duration": 2.0, "interval": 12.0}),
            "needs a second of amount, rate and duration",
        ),
        (
            json!({"amount": 1e6, "rate": 1.0, "interval": 1.0}),
            "overlaps itself more than 10000 times",
        ),
    ] {
        let refusal = regimen(fields.clone()).validate().unwrap_err().to_string();
        assert!(refusal.contains(words), "{fields}: {refusal}");
    }
    for fields in [
        json!({"amount": 100.0, "interval": 12.0, "lag": 11.9, "bioavailability": 1.0}),
        json!({"rate": 5.0, "bioavailability": 0.5}),
        json!({"amount": 8.0, "rate": 2.0, "duration": 4.0, "interval": 12.0}),
        // The model gives the amount.
        json!({"interval": 12.0}),
    ] {
        regimen(fields.clone())
            .validate()
            .unwrap_or_else(|error| panic!("{fields}: {error}"));
    }
}

/// An infusion of 20 h every 8 h, an hour late: the implied doses arrived 7, 15 and 23 h before the
/// reset, so two still run, with 13 and 5 h left, at the rate that is absorbed.
#[test]
fn what_still_runs_at_the_reset_is_every_infusion_longer_than_its_age() {
    let two = vec![(2.5, 13.0), (2.5, 5.0)];
    for infusion in [
        json!({"amount": 100.0, "rate": 5.0}),
        json!({"amount": 100.0, "duration": 20.0}),
        json!({"rate": 5.0, "duration": 20.0}),
    ] {
        let mut fields = json!({"interval": 8.0, "lag": 1.0, "bioavailability": 0.5});
        fields
            .as_object_mut()
            .unwrap()
            .extend(infusion.as_object().unwrap().clone());
        let regimen = regimen(fields);
        regimen.validate().unwrap();
        assert_eq!(regimen.infusion(), Some((5.0, 20.0)), "{infusion}");
        assert_eq!(regimen.running_at_reset().unwrap(), two, "{infusion}");
    }
    // One that ends exactly at the reset has ended.
    assert_eq!(running(16.0, 8.0, 0.0).unwrap(), vec![(8.0, 0)]);
    // An instantaneous dose never runs, and a constant infusion ends at the reset.
    for fields in [
        json!({"amount": 100.0, "interval": 8.0}),
        json!({"rate": 5.0}),
    ] {
        assert!(regimen(fields).running_at_reset().unwrap().is_empty());
    }
}
