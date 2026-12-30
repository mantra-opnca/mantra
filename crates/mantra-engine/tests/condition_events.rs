//! Issue #479: rules triggered by a condition, each firing where it turns true, wherever the
//! flow, the time or another rule's event takes it.
//!
//! Every model here has the state `A' = -k A` from 10, so each case has a closed form. Its
//! derivatives to fourth order come from the closed form in truncated power series ([`Jet`]). A
//! solver that holds an instant fixed, reads a value at the wrong instant, carries simultaneous
//! assignments out one after the other, or decides a comparison by rounding, fails here.

use mantra_data::{compile_event_document, CanonicalEventDocument, SubjectEvents};
use mantra_engine::{
    simulate_subject, simulate_subject_with_joint_higher_order_sensitivities,
    simulate_subject_with_second_order_sensitivities, simulate_subject_with_sensitivities,
};
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy, GenericOdeTolerances,
    GradingPolicy,
};
use mantra_types::{math, Result};
use serde_json::{json, Value};

// --- The oracle's arithmetic ---------------------------------------------------------------

/// A power series in one variable to fourth order: coefficient `n` is the `n`th derivative over
/// `n!`.
#[derive(Clone, Copy, Debug)]
struct Jet([f64; 5]);

impl Jet {
    fn constant(value: f64) -> Self {
        Self([value, 0.0, 0.0, 0.0, 0.0])
    }
    /// `value * exp(eta)` at `eta = 0`.
    fn lognormal(value: f64) -> Self {
        Self([value, value, value / 2.0, value / 6.0, value / 24.0])
    }
    fn add(self, other: Self) -> Self {
        Self(std::array::from_fn(|n| self.0[n] + other.0[n]))
    }
    fn scale(self, by: f64) -> Self {
        Self(self.0.map(|c| c * by))
    }
    fn subtract(self, other: Self) -> Self {
        self.add(other.scale(-1.0))
    }
    fn times(self, other: Self) -> Self {
        Self(std::array::from_fn(|n| {
            (0..=n).map(|j| self.0[j] * other.0[n - j]).sum()
        }))
    }
    fn over(self, other: Self) -> Self {
        let mut out = [0.0; 5];
        for n in 0..5 {
            let taken: f64 = (0..n).map(|j| out[j] * other.0[n - j]).sum();
            out[n] = (self.0[n] - taken) / other.0[0];
        }
        Self(out)
    }
    /// `n e_n = sum_j j a_j e_(n-j)`.
    fn exp(self) -> Self {
        let mut out = [math::exp(self.0[0]), 0.0, 0.0, 0.0, 0.0];
        for n in 1..5 {
            let sum: f64 = (1..=n).map(|j| j as f64 * self.0[j] * out[n - j]).sum();
            out[n] = sum / n as f64;
        }
        Self(out)
    }
    /// `n a_n = sum_j j l_j a_(n-j)`, solved for `l_n`.
    fn ln(self) -> Self {
        let mut out = [math::ln(self.0[0]), 0.0, 0.0, 0.0, 0.0];
        for n in 1..5 {
            let sum: f64 = (1..n).map(|j| j as f64 * out[j] * self.0[n - j]).sum();
            out[n] = (self.0[n] - sum / n as f64) / self.0[0];
        }
        Self(out)
    }
    /// The value and its four derivatives.
    fn derivatives(self) -> [f64; 5] {
        let factorial = [1.0, 1.0, 2.0, 6.0, 24.0];
        std::array::from_fn(|n| self.0[n] * factorial[n])
    }
}

/// `x exp(-k duration)`.
fn decayed(x: Jet, k: Jet, duration: Jet) -> Jet {
    x.times(k.times(duration).scale(-1.0).exp())
}

// --- The model -----------------------------------------------------------------------------

const K: f64 = 0.3;
const P: f64 = 4.0;

fn number(value: f64) -> Value {
    json!({"op": "constant", "value": value})
}
fn state(id: &str) -> Value {
    json!({"op": "state", "id": id})
}
fn p() -> Value {
    json!({"op": "individual", "id": "P_i"})
}
fn time() -> Value {
    json!({"op": "time", "unit": {"symbol": "h"}})
}
fn times(a: Value, b: Value) -> Value {
    json!({"op": "multiply", "args": [a, b]})
}
fn plus(a: Value, b: Value) -> Value {
    json!({"op": "add", "args": [a, b]})
}
fn compare(cmp: &str, lhs: Value, rhs: Value) -> Value {
    json!({"cmp": cmp, "lhs": lhs, "rhs": rhs})
}

struct Rule(Value);

/// A rule that fires where every one of `all` holds and gives `targets` their amounts at once.
fn rule(id: &str, all: Vec<Value>, targets: Vec<(&str, Value)>) -> Rule {
    let targets: Vec<Value> = targets
        .into_iter()
        .map(|(compartment, value)| json!({"compartment": compartment, "value": value}))
        .collect();
    Rule(json!({
        "id": id,
        "trigger": {
            "kind": "condition",
            "when": {"any": [{"all": all}]},
            "initial_value": true,
            "persistent": true,
        },
        "events": [{
            "delay": {"source": "literal", "value": 0.0},
            "unit": {"symbol": "h"},
            "action": {"kind": "assign", "targets": targets},
        }],
    }))
}

impl Rule {
    fn with(mut self, field: &str, value: Value) -> Self {
        self.0["trigger"][field] = value;
        self
    }
    fn delay(mut self, value: Value) -> Self {
        self.0["events"][0]["delay"] = json!({"source": "expression", "expression": value});
        self
    }
    fn read(mut self, at: &str) -> Self {
        self.0["events"][0]["state_read"] = json!(at);
        self
    }
}

/// `A' = -K_i A` from 10, `B' = db` and `C' = 0` from zero, `K_i = 0.3 exp(ETA_K)`, `P_i = 4
/// exp(ETA_P)`, `A` observed, under `rules`.
fn document(db: Value, rules: Vec<Rule>) -> Value {
    let lognormal = |id: &str, effect: &str| {
        json!({"op": "multiply", "args": [
            {"op": "fixed", "id": id},
            {"op": "exp", "arg": {"op": "random_effect", "id": effect}},
        ]})
    };
    json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "condition-events",
            "parameters": [
                {"id": "K", "value": K, "unit": {"symbol": "1/h"}, "domain": "positive",
                 "role": "structural"},
                {"id": "P", "value": P, "unit": {"symbol": "1"}, "domain": "positive",
                 "role": "structural"},
                {"id": "SIGMA", "value": 0.1, "unit": {"symbol": "mg"}, "domain": "nonnegative",
                 "role": "residual"},
            ],
            "random_effects": [{"id": "IIV", "effects": ["ETA_K", "ETA_P"],
                                "covariance": [[0.09, 0.0], [0.0, 0.04]]}],
            "individual_parameters": [
                {"id": "K_i", "unit": {"symbol": "1/h"}, "expression": lognormal("K", "ETA_K")},
                {"id": "P_i", "unit": {"symbol": "1"}, "expression": lognormal("P", "ETA_P")},
            ],
            "components": [{
                "kind": "generic_ode",
                "id": "PK",
                "compartments": ["A", "B", "C"],
                "derivatives": [
                    {"op": "negate",
                     "arg": times(json!({"op": "individual", "id": "K_i"}), state("A"))},
                    db,
                    number(0.0),
                ],
                "dosing": {"mode": "direct", "dose_compartment": "A"},
                "initial_state": {"A": {"source": "literal", "value": 10.0}},
                "state_units": {"A": {"symbol": "mg"}, "B": {"symbol": "mg"},
                                "C": {"symbol": "mg"}},
            }],
            "endpoints": [{
                "id": "DV",
                "component": "PK",
                "prediction": {"compartment": {"id": "A"}},
                "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA"},
            }],
            "model_events": rules.into_iter().map(|rule| rule.0).collect::<Vec<_>>(),
        },
        "data_bindings": [],
        "capability_requirements": ["pk.generic_ode", "iiv.lognormal"],
        "extensions": {},
    })
}

fn compiled(document: &Value) -> Result<ExecutableModelPlan> {
    load_model_package(&serde_json::to_vec(document).unwrap())?
        .package
        .compile()
}

fn plan(rules: Vec<Rule>) -> ExecutableModelPlan {
    compiled(&document(number(0.0), rules)).unwrap()
}

fn subject(times: &[f64], doses: &[(f64, f64)]) -> SubjectEvents {
    let mut records: Vec<Value> = doses
        .iter()
        .map(|(time, amount)| {
            json!({"subject": "1", "time": time, "order": 0, "kind": "dose",
                   "administration": "iv", "amount": amount})
        })
        .chain(times.iter().map(|time| {
            json!({"subject": "1", "time": time, "order": 1, "kind": "observation", "value": 1.0})
        }))
        .collect();
    records.sort_by(|a, b| {
        a["time"]
            .as_f64()
            .unwrap()
            .total_cmp(&b["time"].as_f64().unwrap())
    });
    for (row, record) in records.iter_mut().enumerate() {
        record["source_row"] = json!(row);
    }
    let document: CanonicalEventDocument = serde_json::from_value(json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg"},
        "records": records,
    }))
    .unwrap();
    compile_event_document(&document)
        .unwrap()
        .subjects
        .remove(0)
}

fn solver() -> GenericOdeSolverPolicy {
    GenericOdeSolverPolicy {
        tolerances: GenericOdeTolerances {
            rtol: 1e-10,
            atol: 1e-12,
            ..GenericOdeTolerances::default()
        },
        ..GenericOdeSolverPolicy::default()
    }
}

fn values(plan: &ExecutableModelPlan, times: &[f64]) -> Result<Vec<f64>> {
    Ok(
        simulate_subject(plan, &subject(times, &[]), &[0.0, 0.0], solver())?
            .into_iter()
            .map(|row| row.prediction)
            .collect(),
    )
}

fn assert_values(plan: &ExecutableModelPlan, times: &[f64], exact: &[f64]) {
    for ((got, exact), time) in values(plan, times).unwrap().iter().zip(exact).zip(times) {
        assert!(
            (got - exact).abs() <= 1e-7 * (1.0 + exact.abs()),
            "A({time}) = {got} against {exact}"
        );
    }
}

fn refusal(plan: &ExecutableModelPlan, times: &[f64]) -> String {
    values(plan, times).unwrap_err().to_string()
}

/// Holds the plan to `exact(k, p, t)` at every order of every carrier, along each random effect.
fn assert_exact(plan: &ExecutableModelPlan, times: &[f64], exact: impl Fn(Jet, Jet, Jet) -> Jet) {
    let subject = subject(times, &[]);
    let eta = [0.0, 0.0];
    let first = simulate_subject_with_sensitivities(plan, &subject, &eta, solver()).unwrap();
    let second =
        simulate_subject_with_second_order_sensitivities(plan, &subject, &eta, solver()).unwrap();
    let fourth = simulate_subject_with_joint_higher_order_sensitivities(
        plan,
        &subject,
        &eta,
        GradingPolicy::Dense,
        solver(),
    )
    .unwrap();
    let fixed = plan.fixed_parameter_ids.len();
    for (row, &time) in times.iter().enumerate() {
        for effect in 0..2 {
            let (k, p) = if effect == 0 {
                (Jet::lognormal(K), Jet::constant(P))
            } else {
                (Jet::constant(K), Jet::lognormal(P))
            };
            let exact = exact(k, p, Jet::constant(time)).derivatives();
            let e = fixed + effect;
            let dual = &fourth[row].dual;
            let found = [
                ("value", 0, dual.value),
                ("first-order carrier", 1, first[row].eta_derivatives[effect]),
                ("second-order gradient", 1, second[row].eta_gradient[effect]),
                (
                    "second-order Hessian",
                    2,
                    second[row].eta_hessian[effect][effect],
                ),
                ("third derivative", 3, dual.d3[[e, e, e]]),
                ("fourth derivative", 4, dual.d4[[e, e, e, e]]),
            ];
            for (what, order, got) in found {
                assert!(
                    (got - exact[order]).abs() <= 1e-5 * (1.0 + exact[order].abs()),
                    "{what} of A({time}) in effect {effect}: {got} against {}",
                    exact[order]
                );
            }
        }
    }
}

// --- What a condition is turned by ---------------------------------------------------------

/// `A` is raised by 5 each time it falls to `P`: at `ln(10/P)/k`, then every `ln((P+5)/P)/k`.
#[test]
fn a_condition_on_the_flow_fires_at_each_crossing_with_its_own_derivatives() {
    let plan = plan(vec![rule(
        "top-up",
        vec![compare("ge", p(), state("A"))],
        vec![("A", plus(state("A"), number(5.0)))],
    )
    .read("before_application")]);
    assert_exact(&plan, &[2.0, 4.0, 8.0, 12.0], |k, p, t| {
        let high = p.add(Jet::constant(5.0));
        let mut at = Jet::constant(10.0).over(p).ln().over(k);
        if t.0[0] < at.0[0] {
            return decayed(Jet::constant(10.0), k, t);
        }
        let between = high.over(p).ln().over(k);
        while at.add(between).0[0] <= t.0[0] {
            at = at.add(between);
        }
        decayed(high, k, t.subtract(at))
    });
}

/// The threshold moves with a parameter and the state does not: `B = t` reaches `P` at `P`.
#[test]
fn an_instant_moves_with_a_parameter_that_the_state_does_not_read() {
    let plan = compiled(&document(
        number(1.0),
        vec![rule(
            "when-b-reaches-p",
            vec![compare("ge", state("B"), p())],
            vec![("A", number(20.0))],
        )],
    ))
    .unwrap();
    assert_exact(&plan, &[3.0, 6.0], |k, p, t| {
        if t.0[0] < p.0[0] {
            decayed(Jet::constant(10.0), k, t)
        } else {
            decayed(Jet::constant(20.0), k, t.subtract(p))
        }
    });
}

/// The same instant under a `threshold` trigger (issue #194): its dose moves with `P`, though no
/// amount in the state before it does. Issue #479 found the crossing located with no derivatives.
#[test]
fn a_threshold_moves_with_a_parameter_that_the_state_does_not_read() {
    let plan = compiled(&document(
        number(1.0),
        vec![Rule(json!({
            "id": "dose-when-b-reaches-p",
            "trigger": {"kind": "threshold", "expression": state("B"), "direction": "rising",
                        "threshold": {"source": "individual", "id": "P_i"}},
            "events": [{
                "delay": {"source": "literal", "value": 0.0},
                "unit": {"symbol": "h"},
                "action": {"kind": "dose", "administration": "iv",
                           "amount": {"source": "literal", "value": 20.0}},
            }],
        }))],
    ))
    .unwrap();
    assert_exact(&plan, &[3.0, 6.0], |k, p, t| {
        let left = decayed(Jet::constant(10.0), k, t);
        if t.0[0] < p.0[0] {
            left
        } else {
            left.add(decayed(Jet::constant(20.0), k, t.subtract(p)))
        }
    });
}

/// The delay reads the amount where the rule fires, and the amount given is read there or where
/// it is given: `d = 0.1 A(P)`, then `2 A(P)` or `2 A(P + d)`.
#[test]
fn a_delay_and_an_amount_are_read_at_their_declared_instants() {
    for read in ["at_trigger", "before_application"] {
        let plan = plan(vec![rule(
            "double",
            vec![compare("ge", time(), p())],
            vec![("A", times(number(2.0), state("A")))],
        )
        .delay(times(number(0.1), state("A")))
        .read(read)]);
        assert_exact(&plan, &[3.9, 4.05, 6.0], |k, p, t| {
            let fired = decayed(Jet::constant(10.0), k, p);
            let due = p.add(fired.scale(0.1));
            if t.0[0] < due.0[0] {
                return decayed(Jet::constant(10.0), k, t);
            }
            let given = if read == "at_trigger" {
                fired
            } else {
                decayed(Jet::constant(10.0), k, due)
            };
            decayed(given.scale(2.0), k, t.subtract(due))
        });
    }
}

/// One rule's event turns another's condition, at the same moving instant.
#[test]
fn an_event_that_turns_another_rules_condition_fires_it_there() {
    let plan = plan(vec![
        rule(
            "halve",
            vec![compare("gt", state("B"), number(0.5))],
            vec![("A", times(number(0.5), state("A")))],
        )
        .read("before_application"),
        rule(
            "mark",
            vec![compare("ge", time(), p())],
            vec![("B", number(1.0))],
        ),
    ]);
    assert_exact(&plan, &[3.0, 6.0], |k, p, t| {
        let whole = decayed(Jet::constant(10.0), k, t);
        whole.scale(if t.0[0] < p.0[0] { 1.0 } else { 0.5 })
    });
}

/// `time > 0` is false at time zero and true just after: the rule fires at zero whatever its
/// condition counted as before. `time >= 0` holds at zero, so there it fires only from false.
#[test]
fn a_condition_at_the_state_start_reads_its_initial_value() {
    let decay = |from: f64| from * math::exp(-K);
    for (cmp, initial, start) in [
        ("gt", true, 20.0),
        ("gt", false, 20.0),
        ("ge", true, 10.0),
        ("ge", false, 20.0),
    ] {
        let plan = plan(vec![rule(
            "start",
            vec![compare(cmp, time(), number(0.0))],
            vec![("A", number(20.0))],
        )
        .with("initial_value", json!(initial))]);
        assert_values(&plan, &[1.0], &[decay(start)]);
    }
}

// --- What is carried out at an instant -----------------------------------------------------

/// Every amount is read before any is given: `A` and `C` change places.
#[test]
fn the_amounts_of_one_event_are_given_at_once() {
    let plan = plan(vec![
        rule(
            "fill",
            vec![compare("ge", time(), number(1.0))],
            vec![("C", number(7.0))],
        ),
        rule(
            "swap",
            vec![compare("ge", time(), number(2.0))],
            vec![("A", state("C")), ("C", state("A"))],
        )
        .read("before_application"),
        rule(
            "swap-back",
            vec![compare("ge", time(), number(3.0))],
            vec![("A", state("C")), ("C", state("A"))],
        )
        .read("before_application"),
    ]);
    let decay = |from: f64, t: f64| from * math::exp(-K * t);
    assert_values(
        &plan,
        &[1.5, 2.5, 4.0],
        &[decay(10.0, 1.5), decay(7.0, 0.5), decay(10.0, 3.0)],
    );
}

/// `B` rises over `[0, 2]` and falls after, so `B > 1` holds over `(1, 3)`. An event due at 4 is
/// dropped where its rule needs the condition to hold still, and given where it does not.
#[test]
fn an_event_whose_condition_turns_false_is_dropped_unless_it_persists() {
    let slope = json!({"op": "select", "cmp": "ge", "lhs": time(), "rhs": number(2.0),
                       "then": number(-1.0), "otherwise": number(1.0)});
    for (persistent, after) in [(true, 20.0), (false, 10.0 * math::exp(-K * 4.0))] {
        let late = rule(
            "late",
            vec![compare("gt", state("B"), number(1.0))],
            vec![("A", number(20.0))],
        )
        .with("persistent", json!(persistent))
        .delay(number(3.0));
        let plan = compiled(&document(slope.clone(), vec![late])).unwrap();
        assert_values(
            &plan,
            &[3.5, 5.0],
            &[10.0 * math::exp(-K * 3.5), after * math::exp(-K)],
        );
    }
}

fn two_at_once(first: Value, second: Value) -> [Rule; 2] {
    let at = || vec![compare("ge", time(), number(2.0))];
    [
        rule("one", at(), vec![("A", first)]).read("before_application"),
        rule("two", at(), vec![("A", second)]).read("before_application"),
    ]
}

/// Two events at one instant: the larger precedence comes first, whatever the order they are
/// written in; with none declared, events whose order matters are refused by name.
#[test]
fn events_due_together_go_by_precedence_or_are_refused() {
    let add = || plus(state("A"), number(4.0));
    let double = || times(number(2.0), state("A"));
    let at_two = 10.0 * math::exp(-2.0 * K);
    for (first, second, after) in [
        (2.0, 1.0, 2.0 * (at_two + 4.0)),
        (1.0, 2.0, 2.0 * at_two + 4.0),
    ] {
        let [one, two] = two_at_once(add(), double());
        let plan = plan(vec![
            one.with("precedence", number(first)),
            two.with("precedence", number(second)),
        ]);
        assert_values(&plan, &[3.0], &[after * math::exp(-K)]);
    }
    let error = refusal(&plan(two_at_once(add(), double()).into()), &[3.0]);
    assert!(
        error.contains("one") && error.contains("two") && error.contains("precedence"),
        "{error}"
    );
}

/// Events whose order does not matter need no precedence: `(A + 4) + 1` is `(A + 1) + 4`. Two
/// that agree at these amounts alone are refused: their derivatives differ.
#[test]
fn events_in_no_declared_order_run_only_where_it_never_matters() {
    let at_two = 10.0 * math::exp(-2.0 * K);
    let plan_of = |a: Value, b: Value| plan(two_at_once(a, b).into());
    let both = plan_of(plus(state("A"), number(4.0)), plus(state("A"), number(1.0)));
    assert_values(&both, &[3.0], &[(at_two + 5.0) * math::exp(-K)]);
    // `x^2 / A(2)` and `2x - A(2)` both leave `A(2)` where it is, and no other amount.
    let here_only = plan_of(
        json!({"op": "divide", "numerator": times(state("A"), state("A")),
               "denominator": number(at_two)}),
        json!({"op": "subtract", "left": times(number(2.0), state("A")),
               "right": number(at_two)}),
    );
    let error = refusal(&here_only, &[3.0]);
    assert!(error.contains("which comes first"), "{error}");
}

// --- What is refused -----------------------------------------------------------------------

/// A record at an instant reads the state after the event. Where that instant moves with a
/// parameter, its derivative there is one-sided and is refused, by name.
#[test]
fn a_record_at_an_instant_reads_the_state_after_it() {
    let fixed = plan(vec![rule(
        "at-two",
        vec![compare("ge", time(), number(2.0))],
        vec![("A", number(20.0))],
    )]);
    assert_values(&fixed, &[2.0], &[20.0]);
    let moving = plan(vec![rule(
        "at-p",
        vec![compare("ge", time(), p())],
        vec![("A", number(20.0))],
    )]);
    let error =
        simulate_subject_with_sensitivities(&moving, &subject(&[P], &[]), &[0.0, 0.0], solver())
            .unwrap_err()
            .to_string();
    assert!(error.contains("one-sided"), "{error}");
}

#[test]
fn a_touch_an_equality_and_a_dose_that_turns_a_condition_are_refused() {
    // `0 > (t - 2)^2` is reached at 2 and never holds.
    let from_two = || json!({"op": "subtract", "left": time(), "right": number(2.0)});
    let touching = plan(vec![rule(
        "touch",
        vec![compare("gt", number(0.0), times(from_two(), from_two()))],
        vec![("A", number(20.0))],
    )]);
    let error = refusal(&touching, &[4.0]);
    assert!(error.contains("turns back"), "{error}");

    let equal = plan(vec![rule(
        "equal",
        vec![compare("eq", state("A"), number(5.0))],
        vec![("A", number(20.0))],
    )]);
    let error = refusal(&equal, &[4.0]);
    assert!(error.contains("equality"), "{error}");

    let dosed = plan(vec![rule(
        "above",
        vec![compare("gt", state("A"), number(12.0))],
        vec![("A", number(1.0))],
    )]);
    let error = simulate_subject(
        &dosed,
        &subject(&[4.0], &[(1.0, 10.0)]),
        &[0.0, 0.0],
        solver(),
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("dose or reset"), "{error}");
    // One that turns nothing is an ordinary dose.
    let row = simulate_subject(
        &dosed,
        &subject(&[4.0], &[(1.0, 2.0)]),
        &[0.0, 0.0],
        solver(),
    )
    .unwrap();
    let exact = 10.0 * math::exp(-4.0 * K) + 2.0 * math::exp(-3.0 * K);
    assert!((row[0].prediction - exact).abs() < 1e-7);
}

/// Rules that set each other off without end are refused, not run until something gives.
#[test]
fn rules_that_never_settle_are_refused() {
    let flip = |id: &str, cmp: Value, to: f64| {
        rule(id, vec![cmp], vec![("B", number(to))]).with("initial_value", json!(false))
    };
    let plan = plan(vec![
        flip("up", compare("ge", number(0.5), state("B")), 1.0),
        flip("down", compare("ge", state("B"), number(0.5)), 0.0),
    ]);
    let error = refusal(&plan, &[4.0]);
    assert!(error.contains("set each other off"), "{error}");
}

/// What a subject's conditions did, as `mantra model-events` states it.
#[test]
fn the_trace_lists_what_was_given_dropped_and_never_reached() {
    let marks = |id: &str, at: f64| {
        rule(
            id,
            vec![compare("ge", time(), number(at))],
            vec![("C", number(at))],
        )
    };
    let plan = plan(vec![
        marks("given", 1.0),
        marks("beyond", 2.0).delay(number(50.0)),
        rule(
            "dropped",
            vec![compare("ge", state("A"), number(5.0))],
            vec![("C", number(9.0))],
        )
        .with("initial_value", json!(false))
        .with("persistent", json!(false))
        .delay(number(3.0)),
    ]);
    let population = mantra_data::SegmentedPopulation {
        subjects: vec![subject(&[4.0], &[])],
        total_records: 1,
        declarations: Default::default(),
    };
    let trace =
        mantra_engine::model_events::trace_population(&plan, &population, &Default::default())
            .unwrap();
    let subject = &trace.subjects[0];
    assert_eq!(subject.status, "resolved", "{:?}", subject.refusal);
    let found: Vec<(&str, String)> = subject
        .events
        .iter()
        .map(|event| {
            (
                event.rule.as_str(),
                serde_json::to_value(event.status).unwrap().to_string(),
            )
        })
        .collect();
    assert_eq!(
        found,
        [
            ("given", "\"applied\"".to_owned()),
            ("dropped", "\"cancelled\"".to_owned()),
            ("beyond", "\"beyond_horizon\"".to_owned()),
        ]
    );
    assert_eq!(
        (subject.applied, subject.cancelled, subject.beyond_horizon),
        (1, 1, 1)
    );
}
