//! Issue #329, slice 3: the equilibrium a declared state start settles to, read through the
//! plan's own solve (`equilibrium.rs`) on systems whose root is known by hand.
//!
//! What has no equilibrium is refused by name before any solve (a closed-form kernel, a hidden
//! quadrature, transit dosing, dynamics that read time); a state whose derivative is the constant
//! zero is a conserved total, and a declared moiety on it repeats it and is dropped; a solve that
//! runs out of steps, or meets dynamics that are not finite, names each attempt it made; and a
//! root below zero is no physical start.

use std::collections::BTreeMap;

use mantra_model::equilibrium::RootAttemptMethod;
use mantra_model::{load_model_package, DualNumber, ExecutableModelPlan, ForwardValue, SemanticId};
use mantra_types::equilibration::{RootMethod, StartEquilibration};
use serde_json::{json, Value};

fn read(path: &str) -> Value {
    let path = format!("{}/../../{path}", env!("CARGO_MANIFEST_DIR"));
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

fn binding() -> Value {
    read("fixtures/reactions/binding.model.json")
}

fn compile(document: &Value) -> ExecutableModelPlan {
    load_model_package(&serde_json::to_vec(document).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn fixed(plan: &ExecutableModelPlan) -> BTreeMap<SemanticId, f64> {
    plan.model
        .parameters
        .iter()
        .map(|p| (p.id.clone(), p.value))
        .collect()
}

fn request(method: RootMethod, max_iterations: usize) -> StartEquilibration {
    StartEquilibration {
        assignment: None,
        method,
        residual_tolerance: 1e-10,
        absolute_floor: 1e-12,
        max_iterations,
        covariates: Default::default(),
    }
}

fn state(id: &str) -> Value {
    json!({"op": "state", "id": id})
}

fn fixed_leaf(id: &str) -> Value {
    json!({"op": "fixed", "id": id})
}

/// The binding system with its declared reactions removed and the three derivatives replaced.
fn without_reactions(derivatives: Value) -> Value {
    let mut document = binding();
    let component = &mut document["scientific_model"]["components"][0];
    component.as_object_mut().unwrap().remove("reactions");
    component["derivatives"] = derivatives;
    document
}

/// `-KOFF x`, a first-order decay of state `x`, in its own units per hour.
fn decay(x: &str) -> Value {
    json!({"op": "negate", "arg": {"op": "multiply", "args": [fixed_leaf("KOFF"), state(x)]}})
}

#[test]
fn a_system_with_no_equilibrium_is_refused_by_name() {
    let refused = |document: &Value, needle: &str| {
        let error = compile(document)
            .conservation_rows()
            .unwrap_err()
            .to_string();
        assert!(error.contains(needle), "{needle}: {error}");
    };
    refused(
        &read("fixtures/one_compartment_oral.model.json"),
        "needs a generic_ode component",
    );
    refused(
        &read("validation/model_composition/fixtures/auc_window_driven_monolith.model.json"),
        "beside an integral-family processed value",
    );
    refused(
        &read("fixtures/generic_ode_transit_fixed_n.model.json"),
        "refused on a transit-dosed generic_ode",
    );
    // `L` decays at a rate scaled by `t / t`: the dynamics read the event time.
    let time = json!({"op": "time", "unit": {"symbol": "h"}});
    let document = without_reactions(json!([
        {"op": "multiply", "args": [decay("L"),
            {"op": "divide", "numerator": time.clone(), "denominator": time}]},
        decay("R"),
        decay("C")
    ]));
    refused(&document, "where the dynamics read the event time");
}

#[test]
fn a_constant_state_is_a_conserved_total_that_a_moiety_on_it_repeats() {
    // A fourth state `T` no reaction touches: its derivative is the constant zero (a total of its
    // own), and the reactions' left null space holds `T` again, which the elimination drops.
    let mut document = binding();
    let component = &mut document["scientific_model"]["components"][0];
    component["compartments"]
        .as_array_mut()
        .unwrap()
        .push(json!("T"));
    component["derivatives"]
        .as_array_mut()
        .unwrap()
        .push(json!({"op": "constant", "value": 0.0}));
    component["state_units"]["T"] = json!({"symbol": "nmol"});
    let plan = compile(&document);
    let rows = plan.conservation_rows().unwrap();
    let sources: Vec<&str> = rows.iter().map(|row| row.source.as_str()).collect();
    assert_eq!(rows.len(), 3, "{sources:?}");
    assert_eq!(sources[0], "the constant state T");
    assert_eq!(rows[0].replaces, 3);
    assert_eq!(rows[0].coefficients, vec![0.0, 0.0, 0.0, 1.0]);
    assert!(sources[1..]
        .iter()
        .all(|s| s.starts_with("the conserved total") && !s.contains('T')));

    // The root keeps T where it started and binds L and R as the closed form does.
    let values = fixed(&plan);
    let (l0, r0, t0) = (6.0, 3.75, 2.0);
    let equilibrium = plan
        .solve_equilibrium(
            &values,
            &BTreeMap::new(),
            &[l0, r0, 0.0, t0],
            &request(RootMethod::Newton, 50),
        )
        .unwrap();
    assert_eq!(equilibrium.root[3], t0);
    let v = values[&SemanticId("V".into())];
    let kd = values[&SemanticId("KOFF".into())] / values[&SemanticId("KON".into())];
    let (a, b) = (l0 / v, r0 / v);
    let s = a + b + kd;
    let c = (s - (s * s - 4.0 * a * b).sqrt()) / 2.0;
    assert!((equilibrium.root[2] / v - c).abs() <= 1e-10 * c);
    // Four states, three totals: one free direction, the binding relaxation.
    assert_eq!(equilibrium.free_spectrum().len(), 1);
}

#[test]
fn a_system_every_state_of_which_is_constant_has_no_free_direction() {
    let zero = json!({"op": "constant", "value": 0.0});
    let plan = compile(&without_reactions(json!([zero, zero, zero])));
    let x0 = [1.0, 2.0, 3.0];
    let equilibrium = plan
        .solve_equilibrium(
            &fixed(&plan),
            &BTreeMap::new(),
            &x0,
            &request(RootMethod::Newton, 5),
        )
        .unwrap();
    assert_eq!(equilibrium.root, x0.to_vec());
    assert_eq!(equilibrium.residual, 0.0);
    assert_eq!(equilibrium.conservation.len(), 3);
    assert!(equilibrium.free_spectrum().is_empty());
}

#[test]
fn a_solve_out_of_steps_names_each_attempt_it_made() {
    let plan = compile(&binding());
    let values = fixed(&plan);
    let x0 = [6.0, 3.75, 0.0];
    let error = plan
        .solve_equilibrium(
            &values,
            &BTreeMap::new(),
            &x0,
            &request(RootMethod::Newton, 1),
        )
        .unwrap_err()
        .to_string();
    assert!(
        error.contains(
            "found no root (newton: numerical failure: Newton reached its 1 steps at a scaled \
             residual of"
        ),
        "{error}"
    );
    assert!(!error.contains("continuation"), "{error}");

    // Under `auto` the continuation runs on the same budget and is named beside Newton.
    let error = plan
        .solve_equilibrium(
            &values,
            &BTreeMap::new(),
            &x0,
            &request(RootMethod::Auto, 1),
        )
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("(newton: numerical failure: Newton reached its 1 steps")
            && error.contains("; continuation: numerical failure: Newton reached its 1 steps"),
        "{error}"
    );

    // With a budget Newton meets, `auto` reports Newton's attempt alone.
    let equilibrium = plan
        .solve_equilibrium(
            &values,
            &BTreeMap::new(),
            &x0,
            &request(RootMethod::Auto, 50),
        )
        .unwrap();
    assert_eq!(equilibrium.attempts.len(), 1);
    assert!(equilibrium.attempts[0].converged);
    let newton_root = equilibrium.root;

    // On three steps Newton stops short, and the continuation's three backward-Euler steps bring
    // the state close enough for its own three Newton steps: the root is Newton's, found by the
    // second attempt, and both attempts are reported.
    let equilibrium = plan
        .solve_equilibrium(
            &values,
            &BTreeMap::new(),
            &x0,
            &request(RootMethod::Auto, 3),
        )
        .unwrap();
    let methods: Vec<(RootAttemptMethod, bool)> = equilibrium
        .attempts
        .iter()
        .map(|a| (a.method.clone(), a.converged))
        .collect();
    assert_eq!(
        methods,
        vec![
            (RootAttemptMethod::Newton, false),
            (RootAttemptMethod::Continuation, true)
        ]
    );
    assert!(equilibrium.attempts[0].failure.is_some());
    for (got, want) in equilibrium.root.iter().zip(&newton_root) {
        assert!(
            (got - want).abs() <= 1e-9 * (1.0 + want.abs()),
            "{got} against {want}"
        );
    }
}

#[test]
fn dynamics_that_are_not_finite_at_the_start_fail_every_attempt() {
    // `L`'s rate is multiplied by `L / L`, which is not finite where `L` starts, at zero: the
    // tape refuses the value, and each attempt (Newton, then under `auto` the continuation) fails
    // on it and is named.
    let ratio = json!({"op": "divide", "numerator": state("L"), "denominator": state("L")});
    let document = without_reactions(json!([
        {"op": "multiply", "args": [decay("L"), ratio]},
        decay("R"),
        decay("C")
    ]));
    let plan = compile(&document);
    let x0 = [0.0, 1.0, 1.0];
    for (method, attempts) in [(RootMethod::Newton, 1), (RootMethod::Auto, 2)] {
        let error = plan
            .solve_equilibrium(&fixed(&plan), &BTreeMap::new(), &x0, &request(method, 20))
            .unwrap_err()
            .to_string();
        assert_eq!(
            error
                .matches("generic_ode tape produced a non-finite value")
                .count(),
            attempts,
            "{error}"
        );
    }
}

#[test]
fn a_root_below_zero_is_no_physical_start() {
    // `L' = -KOFF (L + R0 V)`: linear, its root `L = -R0 V` reached in one Newton step.
    let shifted = json!({"op": "negate", "arg": {"op": "multiply", "args": [
        fixed_leaf("KOFF"),
        {"op": "add", "args": [state("L"),
            {"op": "multiply", "args": [fixed_leaf("R0"), fixed_leaf("V")]}]}]}});
    let plan = compile(&without_reactions(json!([shifted, decay("R"), decay("C")])));
    let values = fixed(&plan);
    let root = -values[&SemanticId("R0".into())] * values[&SemanticId("V".into())];
    let equilibrium = plan
        .solve_equilibrium(
            &values,
            &BTreeMap::new(),
            &[1.0, 1.0, 1.0],
            &request(RootMethod::Newton, 20),
        )
        .unwrap();
    assert!((equilibrium.root[0] - root).abs() <= 1e-12 * root.abs());

    let lift = |map: &BTreeMap<SemanticId, f64>| {
        map.iter()
            .map(|(id, v)| (id.clone(), <ForwardValue as DualNumber>::constant(*v, 0)))
            .collect::<BTreeMap<_, _>>()
    };
    let start: Vec<ForwardValue> = [1.0, 1.0, 1.0]
        .iter()
        .map(|v| <ForwardValue as DualNumber>::constant(*v, 0))
        .collect();
    let error = plan
        .equilibrium_forward(
            &lift(&values),
            &BTreeMap::new(),
            0,
            &start,
            &request(RootMethod::Newton, 20),
        )
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("has state L at -3.75e0, below zero: not a physical start"),
        "{error}"
    );
}

#[test]
fn an_undeclared_assignment_is_named_beside_the_declared_ones() {
    let plan = compile(&binding());
    let error = plan.assignment("wash").unwrap_err().to_string();
    assert!(
        error.contains(
            "names state assignment \"wash\", which the model does not declare (declared: none)"
        ),
        "{error}"
    );

    let mut document = binding();
    document["scientific_model"]["components"][0]["assignments"] = json!([
        {"id": "wash", "values": {"L": {"source": "literal", "value": 0.0}}},
        {"id": "spike", "values": {"R": {"source": "literal", "value": 1.0}}}
    ]);
    let plan = compile(&document);
    assert_eq!(plan.assignment("spike").unwrap().id.0, "spike");
    let error = plan.assignment("rinse").unwrap_err().to_string();
    assert!(error.contains("(declared: wash, spike)"), "{error}");

    // One instant is a state start or a reset, never both.
    let equilibrate = request(RootMethod::Newton, 20);
    let at = mantra_model::clocks::ClockInstant::from(0.0)
        .with_assignment(Some("wash"))
        .with_equilibration(Some(&equilibrate));
    let error = plan
        .initial_state_forward::<ForwardValue>(&BTreeMap::new(), &BTreeMap::new(), 0, at)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("either an equilibrated state start or a reset to a state assignment"),
        "{error}"
    );
}

#[test]
fn the_linear_solver_names_round_trip() {
    use mantra_model::GenericOdeLinearSolver;
    for name in GenericOdeLinearSolver::NAMES {
        let solver = GenericOdeLinearSolver::from_name(name).unwrap();
        assert_eq!(solver.name(), name);
        assert_eq!(solver.is_dense(), name == "dense");
    }
    assert_eq!(GenericOdeLinearSolver::from_name("lu"), None);
}
