//! Issue #329, slice 5: the implicit value-only and first-order solves, and the checkpointed
//! adjoint, on sparse LU (`GenericOdeSolverPolicy::linear_solver`). They give the dense LU solve
//! to the solver's tolerance, never its bits. `auto` decides from the component's structure alone,
//! and `dense`, the default, keeps every result's bits.
//!
//! The network is a chain of 60 saturable transfers into a sink,
//! `x_i' = V x_{i-1} / (K + x_{i-1}) - V x_i / (K + x_i)`. That is at most two nonzeros a row, the
//! pattern of a large reaction network, at the size where a dense factor is the cost. The tail fills over the observation
//! window, and each observation sits 10% off the dense prediction, so every coordinate's
//! derivative is resolved.

use mantra_data::{compile_events, EventKind, EventRecord, SubjectEvents};
use mantra_engine::{
    conditional_nll_adjoint_gradient, simulate_subject, simulate_subject_with_sensitivities,
    telemetry,
};
use mantra_model::{
    load_model_package, CompiledComponent, CompiledOdeComponent, ExecutableModelPlan,
    GenericOdeBackendChoice, GenericOdeLinearSolver, GenericOdeSolverMethod,
    GenericOdeSolverPolicy, SemanticId, SPARSE_LINEAR_SOLVER_MAX_DENSITY,
    SPARSE_LINEAR_SOLVER_MIN_STATES,
};
use mantra_types::SubjectId;
use serde_json::{json, Value};

const STATES: usize = 60;

fn fixed(id: &str) -> Value {
    json!({"op": "fixed", "id": id})
}

fn state(i: usize) -> Value {
    json!({"op": "state", "id": format!("X{i}")})
}

/// `VMAX x / (KM + x)`.
fn saturable(i: usize) -> Value {
    json!({"op": "divide",
           "numerator": {"op": "multiply", "args": [fixed("VMAX"), state(i)]},
           "denominator": {"op": "add", "args": [fixed("KM"), state(i)]}})
}

fn compile(document: &Value) -> ExecutableModelPlan {
    load_model_package(&serde_json::to_vec(document).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn chain() -> ExecutableModelPlan {
    let derivatives: Vec<Value> = (0..STATES)
        .map(|i| {
            if i == 0 {
                json!({"op": "negate", "arg": saturable(0)})
            } else if i == STATES - 1 {
                saturable(i - 1)
            } else {
                json!({"op": "subtract", "left": saturable(i - 1), "right": saturable(i)})
            }
        })
        .collect();
    let compartments: Vec<String> = (0..STATES).map(|i| format!("X{i}")).collect();
    let state_units: serde_json::Map<String, Value> = compartments
        .iter()
        .map(|id| (id.clone(), json!({"symbol": "mg"})))
        .collect();
    let last = format!("X{}", STATES - 1);
    compile(&json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "capability_requirements": ["pk.generic_ode"],
        "data_bindings": [],
        "extensions": {},
        "scientific_model": {
            "id": "saturable-chain",
            "parameters": [
                {"id": "VMAX", "role": "structural", "domain": "positive", "value": 20.0, "unit": {"symbol": "mg/h"}},
                {"id": "KM", "role": "structural", "domain": "positive", "value": 2.0, "unit": {"symbol": "mg"}},
                {"id": "V", "role": "structural", "domain": "positive", "value": 3.0, "unit": {"symbol": "L"}},
                {"id": "PROP", "role": "residual", "domain": "nonnegative", "value": 0.1, "unit": {"symbol": "1"}}
            ],
            "random_effects": [],
            "individual_parameters": [],
            "interface": {"outputs": [{"id": "TAIL", "expression":
                {"op": "divide", "numerator": {"op": "state", "id": last}, "denominator": fixed("V")}}]},
            "components": [{
                "id": "CHAIN", "kind": "generic_ode",
                "compartments": compartments,
                "derivatives": derivatives,
                "dosing": {"mode": "direct", "dose_compartment": "X0"},
                "state_units": state_units
            }],
            "endpoints": [{"id": "TAIL", "component": "CHAIN",
                           "prediction": {"output": {"id": "TAIL"}},
                           "likelihood": {"kind": "proportional_normal", "sigma_prop": "PROP"},
                           "unit": {"symbol": "mg/L"}}]
        }
    }))
}

fn record(row: usize, time: f64, endpoint: Option<&str>, event: EventKind) -> EventRecord {
    EventRecord {
        record_values: Default::default(),
        nominal_time: None,
        endpoint: endpoint.map(|id| SemanticId(id.into())),
        subject: SubjectId("s".into()),
        time,
        order: None,
        source_row: row,
        event,
    }
}

/// The subject's records with each observation at `values[k]`.
fn subject_observing(endpoint: &str, values: &[f64]) -> SubjectEvents {
    let mut records = vec![record(0, 0.0, None, EventKind::BolusDose { amount: 100.0 })];
    for (k, time) in [6.0, 9.0, 12.0, 15.0, 18.0, 24.0].into_iter().enumerate() {
        records.push(record(
            k + 1,
            time,
            Some(endpoint),
            EventKind::Observation { value: values[k] },
        ));
    }
    compile_events(&records).unwrap().subjects.remove(0)
}

/// The subject, observed 10% above and below the dense prediction in turn.
fn subject(plan: &ExecutableModelPlan, endpoint: &str) -> SubjectEvents {
    let placeholder = subject_observing(endpoint, &[1.0; 6]);
    let predictions = simulate_subject(
        plan,
        &placeholder,
        &[],
        solver(GenericOdeSolverMethod::Bdf, GenericOdeLinearSolver::Dense),
    )
    .unwrap();
    let values: Vec<f64> = predictions
        .iter()
        .enumerate()
        .map(|(k, p)| p.prediction * if k % 2 == 0 { 1.1 } else { 0.9 })
        .collect();
    subject_observing(endpoint, &values)
}

fn solver(
    method: GenericOdeSolverMethod,
    linear_solver: GenericOdeLinearSolver,
) -> GenericOdeSolverPolicy {
    let defaults = GenericOdeSolverPolicy::default();
    GenericOdeSolverPolicy {
        backend: GenericOdeBackendChoice::Integrator,
        value_only: method,
        first_order: method,
        linear_solver,
        // ESDIRK34's first-order solve of the chain takes more than the default 5000 steps,
        // under either factorization.
        tolerances: mantra_model::GenericOdeTolerances {
            step_budget: 50_000,
            ..defaults.tolerances
        },
        ..defaults
    }
}

fn kernel(plan: &ExecutableModelPlan) -> &CompiledOdeComponent {
    match &plan.kernel {
        CompiledComponent::GenericOde(ode) => ode,
        _ => unreachable!("a generic_ode plan"),
    }
}

/// Within `tolerance` of each other, relative to the larger value.
fn agree(a: f64, b: f64, tolerance: f64) -> bool {
    (a - b).abs() <= tolerance * a.abs().max(b.abs()).max(1e-8)
}

#[test]
fn the_structural_pattern_decides_auto_before_any_solve() {
    let plan = chain();
    let ode = kernel(&plan);
    // Each row reads its own state and the one before it; the first reads only its own. The
    // diagonal is always in the pattern, the sink's included: the iteration matrix
    // `I - h gamma J` holds it.
    assert_eq!(ode.jacobian_nonzeros(), 2 * STATES - 1);
    const { assert!(STATES >= SPARSE_LINEAR_SOLVER_MIN_STATES) };
    assert!(ode.jacobian_density() <= SPARSE_LINEAR_SOLVER_MAX_DENSITY);
    assert!(ode.solves_sparse(GenericOdeLinearSolver::Auto));
    assert!(ode.solves_sparse(GenericOdeLinearSolver::Sparse));
    assert!(!ode.solves_sparse(GenericOdeLinearSolver::Dense));

    // A three-state system is dense under `auto`, so its solve is the dense one, bit for bit.
    let small = compile(
        &serde_json::from_slice::<Value>(include_bytes!(
            "../../../fixtures/reactions/binding.model.json"
        ))
        .unwrap(),
    );
    // L, R and C each read L, R and C through the binding flux: a full pattern.
    assert_eq!(kernel(&small).jacobian_nonzeros(), 9);
    assert!(!kernel(&small).solves_sparse(GenericOdeLinearSolver::Auto));
    let subject = subject(&small, "COMPLEX");
    let dense = simulate_subject(
        &small,
        &subject,
        &[],
        solver(GenericOdeSolverMethod::Bdf, GenericOdeLinearSolver::Dense),
    )
    .unwrap();
    let auto = simulate_subject(
        &small,
        &subject,
        &[],
        solver(GenericOdeSolverMethod::Bdf, GenericOdeLinearSolver::Auto),
    )
    .unwrap();
    assert_eq!(dense.len(), auto.len());
    for (d, a) in dense.iter().zip(&auto) {
        assert_eq!(d.prediction.to_bits(), a.prediction.to_bits());
    }
}

#[test]
fn bdf_on_sparse_lu_gives_the_dense_solve_to_the_solvers_tolerance() {
    agrees_with_dense(GenericOdeSolverMethod::Bdf);
}

#[test]
#[ignore = "heavy: run with just check-heavy"]
fn rodas4_on_sparse_lu_gives_the_dense_solve_to_the_solvers_tolerance() {
    agrees_with_dense(GenericOdeSolverMethod::Rodas4);
}

#[test]
fn esdirk34_on_sparse_lu_gives_the_dense_solve_to_the_solvers_tolerance() {
    agrees_with_dense(GenericOdeSolverMethod::Esdirk34);
}

/// The value-only and first-order solves of `method` on sparse LU against dense LU.
fn agrees_with_dense(method: GenericOdeSolverMethod) {
    let plan = chain();
    let subject = subject(&plan, "TAIL");
    {
        let dense = simulate_subject(
            &plan,
            &subject,
            &[],
            solver(method, GenericOdeLinearSolver::Dense),
        )
        .unwrap();
        let sparse = simulate_subject(
            &plan,
            &subject,
            &[],
            solver(method, GenericOdeLinearSolver::Sparse),
        )
        .unwrap();
        assert_eq!(dense.len(), sparse.len());
        // The tail is filling at the first observation and full by the last.
        assert!(dense[0].prediction > 0.1 && dense[0].prediction < 10.0);
        assert!(dense[5].prediction > 30.0);
        for (d, s) in dense.iter().zip(&sparse) {
            assert!(
                agree(d.prediction, s.prediction, 1e-5),
                "{method:?} at {}: dense {} sparse {}",
                d.time,
                d.prediction,
                s.prediction
            );
        }
        // The first-order solve: predictions and their derivatives in every coordinate.
        let dense = simulate_subject_with_sensitivities(
            &plan,
            &subject,
            &[],
            solver(method, GenericOdeLinearSolver::Dense),
        )
        .unwrap_or_else(|e| panic!("{method:?}: {e:?}"));
        let sparse = simulate_subject_with_sensitivities(
            &plan,
            &subject,
            &[],
            solver(method, GenericOdeLinearSolver::Sparse),
        )
        .unwrap();
        assert_eq!(dense.len(), sparse.len());
        for (d, s) in dense.iter().zip(&sparse) {
            assert!(agree(
                d.prediction.prediction,
                s.prediction.prediction,
                1e-5
            ));
            let scale = d
                .fixed_log_derivatives
                .iter()
                .fold(0.0_f64, |m, x| m.max(x.abs()));
            assert!(scale > 0.0);
            for (a, b) in d.fixed_log_derivatives.iter().zip(&s.fixed_log_derivatives) {
                assert!(
                    (a - b).abs() <= 1e-4 * scale,
                    "{method:?} at {}: dense {a} sparse {b}",
                    d.prediction.time
                );
            }
        }
    }
}

#[test]
fn the_checkpointed_adjoint_runs_on_sparse_lu() {
    let plan = chain();
    let subject = subject(&plan, "TAIL");
    let dense = conditional_nll_adjoint_gradient(
        &plan,
        &subject,
        &[],
        solver(GenericOdeSolverMethod::Bdf, GenericOdeLinearSolver::Dense),
    )
    .unwrap();
    let sparse = conditional_nll_adjoint_gradient(
        &plan,
        &subject,
        &[],
        solver(GenericOdeSolverMethod::Bdf, GenericOdeLinearSolver::Sparse),
    )
    .unwrap();
    assert_eq!(dense.len(), sparse.len());
    let scale = dense.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    assert!(scale > 0.0);
    for (a, b) in dense.iter().zip(&sparse) {
        assert!((a - b).abs() <= 1e-4 * scale, "dense {a} sparse {b}");
    }
}

const CELLS: usize = 60;

/// A 1D reaction-diffusion field lowered to `CELLS` states, as #22's PDE spike lowers one: each
/// cell exchanges with its neighbours and eliminates saturably,
/// `x_i' = D (x_{i-1} - x_i) + D (x_{i+1} - x_i) - VMAX x_i / (KM + x_i)`, with no flux through
/// either end. Each derivative reads its own state and its two neighbours': a tridiagonal
/// Jacobian.
fn field() -> ExecutableModelPlan {
    let exchange = |from: usize, to: usize| {
        json!({"op": "multiply", "args": [fixed("D"),
            {"op": "subtract", "left": state(from), "right": state(to)}]})
    };
    let derivatives: Vec<Value> = (0..CELLS)
        .map(|i| {
            let mut terms = Vec::new();
            if i > 0 {
                terms.push(exchange(i - 1, i));
            }
            if i + 1 < CELLS {
                terms.push(exchange(i + 1, i));
            }
            let exchanged = if terms.len() == 1 {
                terms.remove(0)
            } else {
                json!({"op": "add", "args": terms})
            };
            json!({"op": "subtract", "left": exchanged, "right": saturable(i)})
        })
        .collect();
    let compartments: Vec<String> = (0..CELLS).map(|i| format!("X{i}")).collect();
    let state_units: serde_json::Map<String, Value> = compartments
        .iter()
        .map(|id| (id.clone(), json!({"symbol": "mg"})))
        .collect();
    compile(&json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "capability_requirements": ["pk.generic_ode"],
        "data_bindings": [],
        "extensions": {},
        "scientific_model": {
            "id": "reaction-diffusion-field",
            "parameters": [
                {"id": "D", "role": "structural", "domain": "positive", "value": 40.0, "unit": {"symbol": "1/h"}},
                {"id": "VMAX", "role": "structural", "domain": "positive", "value": 0.5, "unit": {"symbol": "mg/h"}},
                {"id": "KM", "role": "structural", "domain": "positive", "value": 2.0, "unit": {"symbol": "mg"}},
                {"id": "V", "role": "structural", "domain": "positive", "value": 3.0, "unit": {"symbol": "L"}},
                {"id": "PROP", "role": "residual", "domain": "nonnegative", "value": 0.1, "unit": {"symbol": "1"}}
            ],
            "random_effects": [],
            "individual_parameters": [],
            "interface": {"outputs": [{"id": "PROBE", "expression":
                {"op": "divide", "numerator": state(CELLS / 4), "denominator": fixed("V")}}]},
            "components": [{
                "id": "FIELD", "kind": "generic_ode",
                "compartments": compartments,
                "derivatives": derivatives,
                "dosing": {"mode": "direct", "dose_compartment": "X0"},
                "state_units": state_units
            }],
            "endpoints": [{"id": "PROBE", "component": "FIELD",
                           "prediction": {"output": {"id": "PROBE"}},
                           "likelihood": {"kind": "proportional_normal", "sigma_prop": "PROP"},
                           "unit": {"symbol": "mg/L"}}]
        }
    }))
}

/// diffsol detects the sparse Jacobian's pattern by probing the Jacobian-vector product with a
/// NaN in one state at a time. The tape refuses a non-finite tangent, so the probe used to come
/// back NaN in every row: the pattern was the full square, each Jacobian took one product per
/// state, and the factor was dense. The detected pattern is now the structural one: a tridiagonal
/// pattern colours in three, so a Jacobian takes three products.
#[test]
fn a_lowered_pde_is_factored_over_its_tridiagonal_pattern() {
    let plan = field();
    let ode = kernel(&plan);
    assert_eq!(ode.jacobian_nonzeros(), 3 * CELLS - 2);
    for (i, row) in ode.jacobian_pattern.iter().enumerate() {
        let expected: Vec<usize> = (i.saturating_sub(1)..=(i + 1).min(CELLS - 1)).collect();
        assert_eq!(row[..], expected[..], "row {i}");
    }
    assert!(ode.solves_sparse(GenericOdeLinearSolver::Auto));

    let subject = subject(&plan, "PROBE");
    let (sparse, recorder) = telemetry::record(|| {
        simulate_subject(
            &plan,
            &subject,
            &[],
            solver(GenericOdeSolverMethod::Bdf, GenericOdeLinearSolver::Sparse),
        )
        .unwrap()
    });
    let snapshot = recorder.snapshot();
    let value = snapshot
        .by_order
        .iter()
        .find(|row| row.order == "value")
        .unwrap();
    assert!(value.solves > 0 && value.jacobian_evaluations > 0);
    // Each solve's build probes the product once per state; every other product assembles a
    // Jacobian.
    let probes = (value.solves + value.failed_solves) * CELLS as u64;
    assert!(value.jacobian_products >= probes);
    let per_jacobian =
        (value.jacobian_products - probes) as f64 / value.jacobian_evaluations as f64;
    assert!(
        per_jacobian <= 3.0,
        "{per_jacobian} products per Jacobian ({} products, {} Jacobians, {} solves)",
        value.jacobian_products,
        value.jacobian_evaluations,
        value.solves
    );

    // The same solve as dense LU's to the solver's tolerance, at the value and at first order.
    let dense = simulate_subject(
        &plan,
        &subject,
        &[],
        solver(GenericOdeSolverMethod::Bdf, GenericOdeLinearSolver::Dense),
    )
    .unwrap();
    assert_eq!(dense.len(), sparse.len());
    assert!(dense.iter().all(|d| d.prediction > 1e-3));
    for (d, s) in dense.iter().zip(&sparse) {
        assert!(
            agree(d.prediction, s.prediction, 1e-5),
            "at {}: dense {} sparse {}",
            d.time,
            d.prediction,
            s.prediction
        );
    }
    let dense = simulate_subject_with_sensitivities(
        &plan,
        &subject,
        &[],
        solver(GenericOdeSolverMethod::Bdf, GenericOdeLinearSolver::Dense),
    )
    .unwrap();
    let sparse = simulate_subject_with_sensitivities(
        &plan,
        &subject,
        &[],
        solver(GenericOdeSolverMethod::Bdf, GenericOdeLinearSolver::Sparse),
    )
    .unwrap();
    assert_eq!(dense.len(), sparse.len());
    for (d, s) in dense.iter().zip(&sparse) {
        assert!(agree(
            d.prediction.prediction,
            s.prediction.prediction,
            1e-5
        ));
        let scale = d
            .fixed_log_derivatives
            .iter()
            .fold(0.0_f64, |m, x| m.max(x.abs()));
        for (a, b) in d.fixed_log_derivatives.iter().zip(&s.fixed_log_derivatives) {
            assert!((a - b).abs() <= 1e-4 * scale, "dense {a} sparse {b}");
        }
    }
}
