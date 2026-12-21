//! Evidence for the delayed driver (issue #22, DDE slice 1): values against the closed form of
//! `y' = b y + a y(t - tau)` and against a converged RK4 method of steps (`mantra-reference`),
//! first order against central differences of the value pass, the named refusals, and the store's
//! bound.

use std::collections::BTreeMap;

use mantra_data::{compile_events, EventKind, EventRecord, SubjectEvents};
use mantra_model::{
    load_model_package, ExecutableModelPlan, ForwardValue, GenericOdeSolverMethod,
    GenericOdeSolverPolicy,
};
use mantra_reference::dde::{rk4_converged, DelaySystem, LinearDelayProblem};
use mantra_types::{math, SemanticId, SubjectId};
use serde_json::{json, Value};

use super::{simulate_subject_delayed_with, store_peak, HistoryPieces, PRODUCTION_PIECES};

/// A one-state package `Y' = <derivative>` with the given parameters, history and initial value.
fn package(
    parameters: Value,
    derivatives: Value,
    compartments: Value,
    history: Value,
    initial: Value,
) -> ExecutableModelPlan {
    let document = json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "dde-slice-1",
            "parameters": parameters,
            "random_effects": [],
            "individual_parameters": [],
            "components": [{
                "kind": "generic_ode",
                "id": "PK",
                "compartments": compartments,
                "derivatives": derivatives,
                "initial_state": initial,
                "history": history,
                "dosing": {"mode": "direct", "dose_compartment": "Y"}
            }],
            "endpoints": [{
                "id": "DV",
                "component": "PK",
                "prediction": {"compartment": {"id": "Y"}},
                "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA"}
            }]
        },
        "capability_requirements": ["pk.generic_ode", "route.iv_bolus"],
        "extensions": {}
    });
    load_model_package(document.to_string().as_bytes())
        .expect("the package loads")
        .package
        .compile()
        .expect("the package compiles")
}

fn parameter(id: &str, value: f64, domain: &str, unit: &str) -> Value {
    json!({"id": id, "value": value, "unit": {"symbol": unit}, "domain": domain, "role": "structural"})
}

fn sigma() -> Value {
    json!({"id": "SIGMA", "value": 0.1, "unit": {"symbol": "mg"}, "domain": "positive", "role": "residual"})
}

fn fixed(id: &str) -> Value {
    json!({"op": "fixed", "id": id})
}

fn state(id: &str) -> Value {
    json!({"op": "state", "id": id})
}

fn delayed(id: &str, lag: Value) -> Value {
    json!({"op": "delayed", "state": id, "lag": lag, "unit": {"symbol": "h"}})
}

fn times(a: Value, b: Value) -> Value {
    json!({"op": "multiply", "args": [a, b]})
}

fn plus(a: Value, b: Value) -> Value {
    json!({"op": "add", "args": [a, b]})
}

/// `Y' = B Y + A Y(t - TAU)`, history `H`, initial `Y0`; the lag a parameter where
/// `parameter_lag`.
fn linear(a: f64, b: f64, tau: f64, h: f64, y0: f64, parameter_lag: bool) -> ExecutableModelPlan {
    let lag = if parameter_lag {
        json!({"source": "fixed", "id": "TAU"})
    } else {
        json!({"source": "literal", "value": tau})
    };
    package(
        json!([
            parameter("A", a, "real", "1/h"),
            parameter("B", b, "real", "1/h"),
            parameter("TAU", tau, "positive", "h"),
            sigma(),
        ]),
        json!([plus(
            times(fixed("B"), state("Y")),
            times(fixed("A"), delayed("Y", lag))
        )]),
        json!(["Y"]),
        json!({"Y": {"kind": "value", "value": {"source": "literal", "value": h}}}),
        json!({"Y": {"source": "literal", "value": y0}}),
    )
}

fn record(row: usize, time: f64, event: EventKind) -> EventRecord {
    EventRecord {
        record_values: Default::default(),
        nominal_time: None,
        endpoint: None,
        subject: SubjectId("s1".into()),
        time,
        order: Some(row as i32),
        source_row: row,
        event,
    }
}

/// Boluses into `Y` and observations at `outputs`.
fn subject(boluses: &[(f64, f64)], outputs: &[f64]) -> SubjectEvents {
    let mut records = Vec::new();
    for &(time, amount) in boluses {
        records.push(record(records.len(), time, EventKind::BolusDose { amount }));
    }
    for &time in outputs {
        records.push(record(
            records.len(),
            time,
            EventKind::Observation { value: 0.0 },
        ));
    }
    compile_events(&records).unwrap().subjects.remove(0)
}

/// Every parameter of `plan` as a carrier, seeded on the parameters named in `seeded` (one
/// direction each, in that order); the others constant.
fn carriers(
    plan: &ExecutableModelPlan,
    values: &[(&str, f64)],
    seeded: &[&str],
) -> BTreeMap<SemanticId, ForwardValue> {
    let _ = plan;
    values
        .iter()
        .map(|(id, value)| {
            let mut derivatives = vec![0.0; seeded.len()];
            if let Some(k) = seeded.iter().position(|s| s == id) {
                derivatives[k] = 1.0;
            }
            (
                SemanticId((*id).into()),
                ForwardValue {
                    value: *value,
                    derivatives,
                },
            )
        })
        .collect()
}

fn policy(method: GenericOdeSolverMethod, rtol: f64) -> GenericOdeSolverPolicy {
    let mut policy = GenericOdeSolverPolicy {
        value_only: method,
        first_order: method,
        ..GenericOdeSolverPolicy::default()
    };
    policy.tolerances.rtol = rtol;
    policy.tolerances.atol = rtol;
    policy
}

/// The predictions of one delayed solve, in record order.
fn solve(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    fixed: &BTreeMap<SemanticId, ForwardValue>,
    value_only: bool,
    method: GenericOdeSolverMethod,
    rtol: f64,
    pieces: HistoryPieces,
) -> mantra_types::Result<Vec<ForwardValue>> {
    solve_with(
        plan,
        subject,
        fixed,
        value_only,
        policy(method, rtol),
        pieces,
    )
}

fn solve_with(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    fixed: &BTreeMap<SemanticId, ForwardValue>,
    value_only: bool,
    policy: GenericOdeSolverPolicy,
    pieces: HistoryPieces,
) -> mantra_types::Result<Vec<ForwardValue>> {
    Ok(simulate_subject_delayed_with(
        plan,
        subject,
        fixed,
        &BTreeMap::new(),
        value_only,
        policy,
        None,
        pieces,
    )?
    .into_iter()
    .map(|(_, carrier)| carrier)
    .collect())
}

const METHODS: [GenericOdeSolverMethod; 2] =
    [GenericOdeSolverMethod::Tsit45, GenericOdeSolverMethod::Bdf];

fn max_error(values: &[ForwardValue], exact: &[f64]) -> f64 {
    values
        .iter()
        .zip(exact)
        .map(|(v, e)| (v.value - e).abs())
        .fold(0.0, f64::max)
}

/// The spike's L0 problem with two boluses: `a = -1.2`, `b = -0.3`, `tau = 1`, history 1,
/// `y(0) = 1.5` (a jump at the start), boluses at 2.3 and 5.1.
struct LinearCase {
    plan: ExecutableModelPlan,
    subject: SubjectEvents,
    outputs: Vec<f64>,
    problem: LinearDelayProblem,
}

fn linear_case() -> LinearCase {
    let (a, b, tau, h, y0) = (-1.2, -0.3, 1.0, 1.0, 1.5);
    let boluses = vec![(2.3, 2.0), (5.1, 1.0)];
    let outputs: Vec<f64> = (1..=40).map(|k| 0.25 * k as f64).collect();
    LinearCase {
        plan: linear(a, b, tau, h, y0, false),
        subject: subject(&boluses, &outputs),
        outputs,
        problem: LinearDelayProblem {
            a,
            b,
            tau,
            history: h,
            initial: y0,
            boluses,
        },
    }
}

fn linear_values() -> Vec<(&'static str, f64)> {
    vec![("A", -1.2), ("B", -0.3), ("TAU", 1.0), ("SIGMA", 0.1)]
}

#[test]
fn values_match_the_closed_form_through_boluses() {
    let case = linear_case();
    let exact = case.problem.values(&case.outputs).unwrap();
    let fixed = carriers(&case.plan, &linear_values(), &[]);
    for method in METHODS {
        let values = solve(
            &case.plan,
            &case.subject,
            &fixed,
            true,
            method,
            1e-10,
            PRODUCTION_PIECES,
        )
        .unwrap();
        assert_eq!(values.len(), case.outputs.len());
        let error = max_error(&values, &exact);
        eprintln!("{method:?}: max error {error:.2e} at rtol 1e-10");
        assert!(
            error < 1e-8,
            "{method:?}: the delayed solve is {error:.2e} from the closed form at rtol 1e-10"
        );
    }
}

/// The owner's ruling: cubic Hermite pieces with a step cap are tried first and kept only if
/// their error follows the tolerance within ~10x at a cost no worse than the quintic store. This
/// measures both against the closed form at rtol 1e-6 to 1e-12 and asserts what was found.
#[test]
fn cubic_with_a_step_cap_against_quintic() {
    let case = linear_case();
    let exact = case.problem.values(&case.outputs).unwrap();
    let fixed = carriers(&case.plan, &linear_values(), &[]);
    let tolerances = [1e-6, 1e-8, 1e-10, 1e-12];
    let mut rows = Vec::new();
    for method in METHODS {
        for &rtol in &tolerances {
            let mut row = vec![format!("{method:?}"), format!("{rtol:.0e}")];
            let mut quintic_cost = 0;
            let mut quintic_error = 0.0;
            let mut measured = Vec::new();
            for pieces in [
                HistoryPieces::Quintic,
                HistoryPieces::Cubic { cap: 0.1 },
                HistoryPieces::Cubic {
                    cap: math::powf(rtol, 0.25),
                },
            ] {
                // The cubic store with a fine cap takes many steps a segment: the budget is
                // raised so the measurement shows the cost rather than a refusal.
                let mut budgeted = policy(method, rtol);
                budgeted.tolerances.step_budget = 10_000_000;
                let values =
                    solve_with(&case.plan, &case.subject, &fixed, true, budgeted, pieces).unwrap();
                let error = max_error(&values, &exact);
                let (_, pushed) = store_peak();
                if pieces == HistoryPieces::Quintic {
                    quintic_cost = pushed;
                    quintic_error = error;
                }
                row.push(format!("{error:.1e} ({pushed})"));
                measured.push((error, pushed));
            }
            rows.push(row);
            if rtol <= 1e-8 {
                // A cap at a tenth of the lag does not follow the tolerance under tsit45 (the
                // cubic is an order below the stepper and its error test cannot see it) ...
                if method == GenericOdeSolverMethod::Tsit45 {
                    assert!(
                        measured[1].0 > 10.0 * quintic_error.max(rtol),
                        "{method:?} at {rtol:e}: cubic {:e}, quintic {quintic_error:e}",
                        measured[1].0
                    );
                }
                // ... and a cap fine enough to follow it costs more than twice the steps.
                assert!(
                    measured[2].1 > 2 * quintic_cost,
                    "{method:?} at {rtol:e}: cubic {} steps, quintic {quintic_cost}",
                    measured[2].1
                );
            }
            assert!(
                quintic_error <= 100.0 * rtol.max(1e-11),
                "{method:?} quintic at {rtol:e}: {quintic_error:e}"
            );
            assert!(quintic_cost > 0);
        }
    }
    eprintln!("method | rtol | quintic | cubic cap 0.1 tau | cubic cap rtol^(1/4) tau");
    for row in rows {
        eprintln!("{}", row.join(" | "));
    }
}

fn divide(numerator: Value, denominator: Value) -> Value {
    json!({"op": "divide", "numerator": numerator, "denominator": denominator})
}

fn negate(arg: Value) -> Value {
    json!({"op": "negate", "arg": arg})
}

fn constant(value: f64) -> Value {
    json!({"op": "constant", "value": value})
}

fn literal_lag(value: f64) -> Value {
    json!({"source": "literal", "value": value})
}

/// `Y' = K0 / (1 + Y(t - 1.25)^2) - KD Y`, history and start 0.5, a bolus of 1 at 2: a nonlinear
/// delayed feedback, against the converged RK4 method of steps. The lags and dose times are exact
/// in binary: the oracle reads its store at `t - tau` unsnapped, so at `2 + 1.3 - 1.3`, a hair
/// below 2, it takes the limit from before the bolus and converges at first order only.
#[test]
fn nonlinear_feedback_matches_the_rk4_oracle() {
    let (k0, kd, tau) = (2.0, 1.0, 1.25);
    let plan = package(
        json!([
            parameter("K0", k0, "positive", "mg/h"),
            parameter("KD", kd, "positive", "1/h"),
            sigma(),
        ]),
        json!([plus(
            divide(
                fixed("K0"),
                plus(
                    constant(1.0),
                    times(
                        delayed("Y", literal_lag(tau)),
                        delayed("Y", literal_lag(tau))
                    )
                )
            ),
            negate(times(fixed("KD"), state("Y")))
        )]),
        json!(["Y"]),
        json!({"Y": {"kind": "value", "value": {"source": "literal", "value": 0.5}}}),
        json!({"Y": {"source": "literal", "value": 0.5}}),
    );
    let outputs: Vec<f64> = (1..=30).map(|k| 0.3 * k as f64 + 0.05).collect();
    let subject = subject(&[(2.0, 1.0)], &outputs);
    let rhs = |_t: f64, x: &[f64], delayed: &[Vec<f64>]| {
        vec![k0 / (1.0 + delayed[0][0] * delayed[0][0]) - kd * x[0]]
    };
    let history = |_t: f64| vec![0.5];
    let system = DelaySystem {
        dimension: 1,
        lags: vec![tau],
        t0: 0.0,
        initial: vec![0.5],
        history: &history,
        rhs: &rhs,
        jumps: vec![(2.0, vec![1.0])],
    };
    let oracle = rk4_converged(&system, 9.5, &outputs, 1e-11, 14).unwrap();
    let exact: Vec<f64> = oracle.values.iter().map(|v| v[0]).collect();
    let fixed = carriers(&plan, &[("K0", k0), ("KD", kd), ("SIGMA", 0.1)], &[]);
    for method in METHODS {
        let values = solve(
            &plan,
            &subject,
            &fixed,
            true,
            method,
            1e-10,
            PRODUCTION_PIECES,
        )
        .unwrap();
        let error = max_error(&values, &exact);
        eprintln!(
            "feedback {method:?}: {error:.2e} (oracle estimate {:.1e})",
            oracle.error_estimate
        );
        assert!(error < 1e-8, "{method:?}: {error:e}");
    }
}

/// `Y' = -A1 Y(t - 1) - A2 Y Y(t - 0.75)`, history and start 1, a bolus at 1.5: two lags whose
/// breakpoints interleave, against the RK4 oracle.
#[test]
fn two_lags_match_the_rk4_oracle() {
    let (a1, a2) = (0.8, 0.5);
    let plan = package(
        json!([
            parameter("A1", a1, "positive", "1/h"),
            parameter("A2", a2, "positive", "1/(mg.h)"),
            sigma(),
        ]),
        json!([negate(plus(
            times(fixed("A1"), delayed("Y", literal_lag(1.0))),
            times(
                fixed("A2"),
                times(state("Y"), delayed("Y", literal_lag(0.75)))
            )
        ))]),
        json!(["Y"]),
        json!({"Y": {"kind": "value", "value": {"source": "literal", "value": 1.0}}}),
        json!({"Y": {"source": "literal", "value": 1.0}}),
    );
    let outputs: Vec<f64> = (1..=24).map(|k| 0.35 * k as f64 + 0.02).collect();
    let subject = subject(&[(1.5, 0.5)], &outputs);
    let rhs = |_t: f64, x: &[f64], delayed: &[Vec<f64>]| {
        vec![-a1 * delayed[0][0] - a2 * x[0] * delayed[1][0]]
    };
    let history = |_t: f64| vec![1.0];
    let system = DelaySystem {
        dimension: 1,
        lags: vec![1.0, 0.75],
        t0: 0.0,
        initial: vec![1.0],
        history: &history,
        rhs: &rhs,
        jumps: vec![(1.5, vec![0.5])],
    };
    let oracle = rk4_converged(&system, 8.5, &outputs, 1e-11, 14).unwrap();
    let exact: Vec<f64> = oracle.values.iter().map(|v| v[0]).collect();
    let fixed = carriers(&plan, &[("A1", a1), ("A2", a2), ("SIGMA", 0.1)], &[]);
    for method in METHODS {
        let values = solve(
            &plan,
            &subject,
            &fixed,
            true,
            method,
            1e-10,
            PRODUCTION_PIECES,
        )
        .unwrap();
        let error = max_error(&values, &exact);
        eprintln!("two lags {method:?}: {error:.2e}");
        assert!(error < 1e-8, "{method:?}: {error:e}");
    }
}

/// The first-order pass against central differences of the value pass, in `A`, `B` and the lag
/// `TAU`: with a continuous start and no dose (nothing jumps through the lag), and with a jump at
/// the start and a bolus (each moves a breakpoint with `TAU`, so the sensitivity needs the jump
/// correction; without it `dy/dTAU` was 0.72 to 1.04 off in the spike).
#[test]
fn first_order_matches_central_differences_with_and_without_jumps() {
    let (a, b, tau, h) = (-1.2, -0.3, 1.0, 1.0);
    let outputs: Vec<f64> = (0..36).map(|k| 0.25 * k as f64 + 0.11).collect();
    for (label, y0, boluses) in [
        ("continuous", h, vec![]),
        ("jumps", 1.5, vec![(2.3, 2.0), (5.1, 1.0)]),
    ] {
        let plan = linear(a, b, tau, h, y0, true);
        let subject = subject(&boluses, &outputs);
        let values = [("A", a), ("B", b), ("TAU", tau), ("SIGMA", 0.1)];
        let seeded = ["A", "B", "TAU"];
        let fixed = carriers(&plan, &values, &seeded);
        for method in METHODS {
            let first = solve(
                &plan,
                &subject,
                &fixed,
                false,
                method,
                1e-10,
                PRODUCTION_PIECES,
            )
            .unwrap();
            let mut worst: f64 = 0.0;
            let mut worst_tau: f64 = 0.0;
            for (d, id) in seeded.iter().enumerate() {
                let at = |shift: f64| {
                    let moved: Vec<(&str, f64)> = values
                        .iter()
                        .map(|(k, v)| (*k, if k == id { v + shift } else { *v }))
                        .collect();
                    solve(
                        &plan,
                        &subject,
                        &carriers(&plan, &moved, &[]),
                        true,
                        method,
                        1e-12,
                        PRODUCTION_PIECES,
                    )
                    .unwrap()
                };
                let step = 1e-5;
                let (up, down) = (at(step), at(-step));
                for (k, value) in first.iter().enumerate() {
                    let difference = (up[k].value - down[k].value) / (2.0 * step);
                    let error =
                        (value.derivatives[d] - difference).abs() / difference.abs().max(1.0);
                    worst = worst.max(error);
                    if *id == "TAU" {
                        worst_tau = worst_tau.max(error);
                    }
                }
            }
            eprintln!("{label} {method:?}: worst {worst:.2e}, in TAU {worst_tau:.2e}");
            assert!(worst < 2e-5, "{label} {method:?}: {worst:e}");
        }
    }
}

/// A record on a breakpoint that the parameter lag moves has no derivative in the lag: the
/// first-order pass refuses it by name; the value pass and a literal lag are unaffected.
#[test]
fn a_record_on_a_moving_breakpoint_is_refused_at_first_order() {
    let (a, b, tau, h) = (-1.2, -0.3, 1.0, 1.0);
    let values = [("A", a), ("B", b), ("TAU", tau), ("SIGMA", 0.1)];
    let subject = subject(&[], &[0.5, 1.0 + 1e-11, 1.7]);
    let plan = linear(a, b, tau, h, 1.5, true);
    let fixed = carriers(&plan, &values, &["TAU"]);
    let method = GenericOdeSolverMethod::Tsit45;
    let error = solve(
        &plan,
        &subject,
        &fixed,
        false,
        method,
        1e-8,
        PRODUCTION_PIECES,
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("no derivative in the lag"), "{error}");
    assert!(solve(
        &plan,
        &subject,
        &fixed,
        true,
        method,
        1e-8,
        PRODUCTION_PIECES
    )
    .is_ok());
    // Outside the band the derivative exists.
    let clear = self::subject(&[], &[0.5, 1.0 + 1e-6, 1.7]);
    assert!(solve(
        &plan,
        &clear,
        &fixed,
        false,
        method,
        1e-8,
        PRODUCTION_PIECES
    )
    .is_ok());
    // A literal lag moves nothing.
    let literal = linear(a, b, tau, h, 1.5, false);
    let fixed = carriers(&literal, &values, &["A"]);
    assert!(solve(
        &literal,
        &subject,
        &fixed,
        false,
        method,
        1e-8,
        PRODUCTION_PIECES
    )
    .is_ok());
}

/// What slice 1 does not carry is refused by name: second and higher order, the steppers
/// other than bdf and tsit45, sensitivities left out of the error test.
#[test]
fn unsupported_orders_and_methods_are_refused_by_name() {
    let case = linear_case();
    let fixed = carriers(&case.plan, &linear_values(), &[]);
    let second = crate::ode::simulate_subject_ode_forward_second_order_probing(
        &case.plan,
        &case.subject,
        &BTreeMap::new(),
        &BTreeMap::new(),
        GenericOdeSolverPolicy::default(),
        crate::telemetry::SolveOrder::Second,
        None,
    )
    .unwrap_err()
    .to_string();
    assert!(
        second.contains("does not carry delayed state reads"),
        "{second}"
    );
    let higher = crate::ode::simulate_subject_ode_forward_higher_order(
        &case.plan,
        &case.subject,
        &BTreeMap::new(),
        &BTreeMap::new(),
        GenericOdeSolverPolicy::default(),
    )
    .unwrap_err()
    .to_string();
    assert!(
        higher.contains("does not carry delayed state reads"),
        "{higher}"
    );
    for method in [
        GenericOdeSolverMethod::Rodas4,
        GenericOdeSolverMethod::Esdirk34,
        GenericOdeSolverMethod::Tsit45Jet,
        GenericOdeSolverMethod::Auto,
    ] {
        let error = solve(
            &case.plan,
            &case.subject,
            &fixed,
            true,
            method,
            1e-8,
            PRODUCTION_PIECES,
        )
        .unwrap_err()
        .to_string();
        assert!(
            error.contains("on bdf or tsit45 only"),
            "{method:?}: {error}"
        );
    }
    let mut excluded = policy(GenericOdeSolverMethod::Bdf, 1e-8);
    excluded.tolerances.sensitivity_error_control = mantra_model::SensitivityErrorControl::Excluded;
    let error = solve_with(
        &case.plan,
        &case.subject,
        &carriers(&case.plan, &linear_values(), &["A"]),
        false,
        excluded,
        PRODUCTION_PIECES,
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("sensitivity_error_control"), "{error}");
    // Through the ordinary entry point, every generic_ode simulation reaches the driver.
    let values = crate::simulate_subject(
        &case.plan,
        &case.subject,
        &[],
        policy(GenericOdeSolverMethod::Tsit45, 1e-10),
    )
    .unwrap();
    let exact = case.problem.values(&case.outputs).unwrap();
    let error = values
        .iter()
        .zip(&exact)
        .map(|(p, e)| (p.prediction - e).abs())
        .fold(0.0, f64::max);
    assert!(error < 1e-8, "{error:e}");
}

/// The store is trimmed behind the lag: over 1000 lags it holds a window's nodes, not the run's.
/// A store that kept every node would hold all of them.
#[test]
fn the_history_store_is_bounded_by_the_lag() {
    let (a, b, tau, h) = (-1.2, -0.3, 1.0, 1.0);
    let plan = linear(a, b, tau, h, 1.0, false);
    let outputs: Vec<f64> = (1..=200).map(|k| 5.0 * k as f64 + 0.3).collect();
    let boluses: Vec<(f64, f64)> = (0..10).map(|k| (100.0 * k as f64 + 50.0, 1.0)).collect();
    let subject = subject(&boluses, &outputs);
    let fixed = carriers(
        &plan,
        &[("A", a), ("B", b), ("TAU", tau), ("SIGMA", 0.1)],
        &[],
    );
    for method in METHODS {
        solve(
            &plan,
            &subject,
            &fixed,
            true,
            method,
            1e-8,
            PRODUCTION_PIECES,
        )
        .unwrap();
        let (peak, pushed) = store_peak();
        eprintln!("{method:?}: peak {peak} nodes of {pushed} pushed");
        assert!(pushed > 1000, "{method:?}: {pushed}");
        assert!(
            peak <= 160,
            "{method:?}: the store held {peak} of {pushed} nodes"
        );
    }
}
