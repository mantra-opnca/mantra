//! The model-event oracle against hand-computed schedules and solutions (issue #326): every trigger
//! kind it expands, a repeat whose interval moves with the parameter, both lifecycles, the total
//! order, each refusal, and the decay solution across supplied and generated resets.

use mantra_model::model_events::{ModelEventAction, ModelEventRule};
use mantra_reference::model_events::{
    bateman_central, bateman_crossings, decay, schedule, Generated, Inputs, Jet, Supplied,
};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn rules(value: Value) -> Vec<ModelEventRule> {
    serde_json::from_value(value).unwrap()
}

fn after(delay: Value, action: Value) -> Value {
    json!({"delay": delay, "unit": {"symbol": "h"}, "action": action})
}

fn literal(value: f64) -> Value {
    json!({"source": "literal", "value": value})
}

fn breakpoint() -> Value {
    json!({"kind": "breakpoint"})
}

fn record(select: Value) -> Value {
    json!({"kind": "record", "anchor": {"kind": "dose", "basis": "record"}, "select": select})
}

/// Every anchor matches the supplied doses at 12 and 0, in that (positional) order; `TAU` is 3
/// with a unit first derivative.
fn with_inputs<R>(supplied: &[f64], run: impl FnOnce(&Inputs<'_>) -> R) -> R {
    let anchors = |_: &mantra_model::clocks::TimeAnchor| vec![12.0, 0.0];
    let individual = |id: &str| match id {
        "TAU" => Jet {
            value: 3.0,
            d1: 1.0,
            d2: 0.0,
        },
        other => panic!("no individual parameter {other}"),
    };
    let inputs = Inputs {
        state_start: 0.0,
        anchors: &anchors,
        individual: &individual,
        supplied,
        last_record: 20.0,
    };
    run(&inputs)
}

fn summary(schedule: &[Generated]) -> Vec<(String, usize, usize, f64, f64, bool)> {
    schedule
        .iter()
        .map(|event| {
            (
                event.rule.clone(),
                event.ordinal,
                event.firing,
                event.time.value,
                event.time.d1,
                event.beyond_horizon,
            )
        })
        .collect()
}

/// - `each` sorts the matched instants (0 then 12) and fires on both, its events 1 and 2 after each.
/// - `first` and `{index: 2}` count positionally: 12 and 0.
/// - An event trigger with `once` takes the first emitted ordinal-1 event of its parent (at 2).
/// - A rule of lower priority sorts first at a shared time; an event after the last record is
///   beyond the horizon.
#[test]
fn every_trigger_kind_expands_in_the_total_order() {
    let rules = rules(json!([
        {"id": "each", "trigger": record(json!("each")),
         "events": [after(literal(1.0), breakpoint()), after(literal(2.0), breakpoint())]},
        {"id": "first", "trigger": record(json!("first")),
         "events": [after(literal(0.5), breakpoint())]},
        {"id": "second", "trigger": record(json!({"index": 2})),
         "events": [after(literal(0.5), breakpoint())]},
        {"id": "child", "trigger": {"kind": "event", "rule": "each", "ordinal": 1},
         "lifecycle": "once", "events": [after(literal(2.0), breakpoint())]},
        {"id": "early", "trigger": {"kind": "state_start"}, "priority": -1,
         "events": [after(literal(1.0), breakpoint()),
                    after(literal(30.0), breakpoint())]}
    ]));
    let got = with_inputs(&[0.0, 12.0, 20.0], |inputs| schedule(&rules, inputs)).unwrap();
    let want: Vec<(String, usize, usize, f64, f64, bool)> = vec![
        ("second".into(), 0, 0, 0.5, 0.0, false),
        ("early".into(), 0, 0, 1.0, 0.0, false),
        ("each".into(), 0, 0, 1.0, 0.0, false),
        ("each".into(), 1, 0, 2.0, 0.0, false),
        ("child".into(), 0, 0, 4.0, 0.0, false),
        ("first".into(), 0, 0, 12.5, 0.0, false),
        ("each".into(), 0, 1, 13.0, 0.0, false),
        ("each".into(), 1, 1, 14.0, 0.0, false),
        ("early".into(), 1, 0, 30.0, 0.0, true),
    ];
    assert_eq!(summary(&got), want);
}

/// A repeat of count 3 places its events at `delay + k * TAU`, `k = 0, 1, 2`, each moving with
/// `k` times TAU's derivative.
#[test]
fn a_repeat_moves_with_its_interval() {
    let rules = rules(json!([
        {"id": "series", "trigger": {"kind": "state_start"},
         "events": [{"delay": literal(1.0), "unit": {"symbol": "h"}, "action": breakpoint(),
                     "repeat": {"count": 3, "interval": {"source": "individual", "id": "TAU"}}}]}
    ]));
    let got = with_inputs(&[0.0], |inputs| schedule(&rules, inputs)).unwrap();
    let times: Vec<(f64, f64, usize)> = got
        .iter()
        .map(|event| (event.time.value, event.time.d1, event.ordinal))
        .collect();
    assert_eq!(times, vec![(1.0, 0.0, 0), (4.0, 1.0, 1), (7.0, 2.0, 2)]);
}

/// Each refusal names what it refuses.
#[test]
fn the_oracle_refuses_what_the_contract_refuses() {
    let refusal = |value: Value, supplied: &[f64]| {
        let rules = rules(value);
        with_inputs(supplied, |inputs| schedule(&rules, inputs)).unwrap_err()
    };
    let guard = json!({"any": [{"all": [{"cmp": "gt", "lhs": {"op": "constant", "value": 1.0},
                                         "rhs": {"op": "constant", "value": 0.0}}]}]});
    assert!(refusal(
        json!([{"id": "g", "trigger": {"kind": "state_start"}, "guard": guard,
                "events": [after(literal(1.0), breakpoint())]}]),
        &[]
    )
    .contains("guard"));
    assert!(refusal(
        json!([{"id": "t", "trigger": {"kind": "threshold",
                                       "expression": {"op": "state", "id": "A"},
                                       "threshold": literal(20.0), "direction": "falling"},
                "events": [after(literal(1.0), breakpoint())]}]),
        &[]
    )
    .contains("threshold"));
    assert!(refusal(
        json!([{"id": "orphan", "trigger": {"kind": "event", "rule": "nobody", "ordinal": 0},
                "events": [after(literal(1.0), breakpoint())]}]),
        &[]
    )
    .contains("unknown parent nobody"));
    assert!(refusal(
        json!([{"id": "now", "trigger": {"kind": "state_start"},
                "events": [after(literal(0.0), breakpoint())]}]),
        &[]
    )
    .contains("delay of 0"));
    assert!(refusal(
        json!([{"id": "clash", "trigger": {"kind": "state_start"},
                "events": [after(literal(12.0), breakpoint())]}]),
        &[0.0, 12.0]
    )
    .contains("ties with a supplied record at 12"));
    assert!(refusal(
        json!([{"id": "a", "trigger": {"kind": "state_start"},
                "events": [after(literal(2.0), breakpoint())]},
               {"id": "b", "trigger": {"kind": "state_start"},
                "events": [after(literal(2.0), breakpoint())]}]),
        &[]
    )
    .contains("rules a and b tie at 2 with one priority"));
}

fn generated(rule: &str, time: Jet, action: Value, beyond_horizon: bool) -> Generated {
    let action: ModelEventAction = serde_json::from_value(action).unwrap();
    Generated {
        rule: rule.into(),
        position: 0,
        ordinal: 0,
        firing: 0,
        priority: 0,
        time,
        action,
        beyond_horizon,
    }
}

/// `dA/dt = -k A` from 5 at 0 with supplied doses at 0 (10) and 9 (4) and a supplied reset at 8; a
/// generated dose of `2 * F` at a moving 3 (F an individual value of 0.5, so 1), a generated reset
/// at a moving 11, and a generated dose beyond the horizon that is never applied.
#[test]
fn decay_follows_supplied_and_generated_resets() {
    let k = 0.2;
    let supplied = [
        Supplied::Dose {
            time: 0.0,
            amount: 10.0,
        },
        Supplied::Reset { time: 8.0 },
        Supplied::Dose {
            time: 9.0,
            amount: 4.0,
        },
    ];
    let dose_at = Jet {
        value: 3.0,
        d1: 1.0,
        d2: 0.5,
    };
    let reset_at = Jet {
        value: 11.0,
        d1: 2.0,
        d2: 0.0,
    };
    let events = [
        generated(
            "dose",
            dose_at,
            json!({"kind": "dose", "administration": "iv",
                   "amount": {"source": "literal", "value": 2.0},
                   "bioavailability": {"source": "individual", "id": "F"}}),
            false,
        ),
        generated(
            "reset",
            reset_at,
            json!({"kind": "reset", "compartments": "all"}),
            false,
        ),
        generated(
            "late",
            Jet::constant(25.0),
            json!({"kind": "dose", "administration": "iv",
                   "amount": {"source": "literal", "value": 100.0}}),
            true,
        ),
    ];
    let values: BTreeMap<String, f64> = std::iter::once(("F".to_string(), 0.5)).collect();
    let at = |t: f64| decay(k, 5.0, 0.0, &supplied, &events, &values, t);
    let close = |got: f64, want: f64| (got - want).abs() <= 1e-14 * (1.0 + want.abs());
    let e = |x: f64| mantra_types::math::exp(x);

    let seven = at(7.0);
    let moving = e(-k * 4.0);
    assert!(close(seven.value, 15.0 * e(-k * 7.0) + moving), "{seven:?}");
    assert!(close(seven.d1, k * moving), "{seven:?}");
    assert!(
        close(seven.d2, k * k * moving + k * moving * 0.5),
        "{seven:?}"
    );

    let between = at(8.5);
    assert!(close(between.value, 5.0 * e(-k * 0.5)), "{between:?}");
    assert_eq!((between.d1, between.d2), (0.0, 0.0));

    let ten = at(10.0);
    assert!(close(ten.value, 5.0 * e(-k * 2.0) + 4.0 * e(-k)), "{ten:?}");

    let twelve = at(12.0);
    let start = 5.0 * e(-k);
    assert!(close(twelve.value, start), "{twelve:?}");
    assert!(close(twelve.d1, k * start * 2.0), "{twelve:?}");
    assert!(close(twelve.d2, k * k * start * 4.0), "{twelve:?}");

    let past = at(30.0);
    assert!(close(past.value, 5.0 * e(-k * 19.0)), "{past:?}");
}

/// `each` with `once` keeps the earliest matched instant (0, though 12 is listed first); a
/// breakpoint changes nothing in the decay; the Bateman crossings of a level are the instants the
/// course takes that value on each side of its peak, and there are none above the peak.
#[test]
fn once_breakpoints_and_bateman_crossings() {
    let rules = rules(json!([
        {"id": "once", "trigger": record(json!("each")), "lifecycle": "once",
         "events": [after(literal(1.0), breakpoint())]}
    ]));
    let got = with_inputs(&[0.0, 12.0, 20.0], |inputs| schedule(&rules, inputs)).unwrap();
    assert_eq!(summary(&got), vec![("once".into(), 0, 0, 1.0, 0.0, false)]);
    let supplied = [Supplied::Dose {
        time: 0.0,
        amount: 10.0,
    }];
    let k = 0.2;
    let plain = decay(k, 0.0, 0.0, &supplied, &[], &BTreeMap::new(), 5.0);
    let with_breakpoint = decay(k, 0.0, 0.0, &supplied, &got, &BTreeMap::new(), 5.0);
    assert_eq!(plain, with_breakpoint);
    assert_eq!(plain.value, 10.0 * mantra_types::math::exp(-k * 5.0));

    let (ka, ke, dose) = (1.2, 0.15, 100.0);
    let (rising, falling) = bateman_crossings(ka, ke, dose, 40.0).unwrap();
    let peak = mantra_types::math::ln(ka / ke) / (ka - ke);
    assert!(rising < peak && peak < falling, "{rising} {peak} {falling}");
    for t in [rising, falling] {
        let value = bateman_central(ka, ke, dose, t);
        assert!((value - 40.0).abs() <= 1e-12 * 40.0, "{value} at {t}");
    }
    let top = bateman_central(ka, ke, dose, peak);
    assert!(bateman_crossings(ka, ke, dose, top * 1.01).is_none());
}
