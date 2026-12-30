//! Issue #329, slice 3: a state start at the dynamics' equilibrium, found by Newton with the
//! declared reactions' conserved totals in place of dependent rows, and differentiated
//! implicitly.
//!
//! `fixtures/reactions/binding.model.json` (`L + R <-> C`, closed) settles where
//! `kon l r = koff c` with `l + c` and `r + c` at their declared totals: the complex concentration
//! is the smaller root of `(a - c)(b - c) = Kd c`, written here, not by any solver. A start that
//! ignored the declaration (the declared state), lost a conserved total (a singular system) or
//! seeded the root as a constant (no derivative) fails.

use mantra_data::{compile_events, EventKind, EventRecord};
use mantra_engine::{
    simulate_subject, simulate_subject_with_joint_higher_order_sensitivities,
    simulate_subject_with_joint_second_order_sensitivities, simulate_subject_with_sensitivities,
};
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeBackendChoice, GenericOdeSolverPolicy,
    GradingPolicy, SemanticId,
};
use mantra_types::equilibration::{RootMethod, StartEquilibration};
use mantra_types::SubjectId;
use serde_json::Value;

const FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../fixtures/reactions/binding.model.json"
);

fn document() -> Value {
    serde_json::from_slice(&std::fs::read(FIXTURE).unwrap()).unwrap()
}

fn compile_document(document: &Value) -> Result<ExecutableModelPlan, String> {
    let package = load_model_package(&serde_json::to_vec(document).unwrap())
        .map_err(|error| error.to_string())?
        .package;
    package.compile().map_err(|error| error.to_string())
}

fn parameter(document: &Value, id: &str) -> f64 {
    document["scientific_model"]["parameters"]
        .as_array()
        .unwrap()
        .iter()
        .find(|p| p["id"] == id)
        .unwrap()["value"]
        .as_f64()
        .unwrap()
}

fn record(
    row: usize,
    time: f64,
    order: Option<i32>,
    endpoint: bool,
    event: EventKind,
) -> EventRecord {
    EventRecord {
        record_values: Default::default(),
        nominal_time: None,
        endpoint: endpoint.then(|| SemanticId("COMPLEX".into())),
        subject: SubjectId("s1".into()),
        time,
        order,
        source_row: row,
        event,
    }
}

fn newton(method: RootMethod) -> StartEquilibration {
    StartEquilibration {
        assignment: None,
        method,
        residual_tolerance: 1e-10,
        absolute_floor: 1e-12,
        max_iterations: 50,
        covariates: Default::default(),
    }
}

/// An equilibrated start at 0, the complex observed there and at 5 h, a full reset at 10 h and
/// the complex observed just after it.
fn records(equilibrate: Option<StartEquilibration>) -> Vec<EventRecord> {
    vec![
        record(0, 0.0, None, false, EventKind::StateStart { equilibrate }),
        record(1, 0.0, None, true, EventKind::Observation { value: 1.0 }),
        record(2, 5.0, None, true, EventKind::Observation { value: 1.0 }),
        record(
            3,
            10.0,
            Some(1),
            false,
            EventKind::Reset {
                compartments: Vec::new(),
                assignment: None,
                steady_state: None,
            },
        ),
        record(
            4,
            10.0,
            Some(2),
            true,
            EventKind::Observation { value: 1.0 },
        ),
    ]
}

fn integrator() -> GenericOdeSolverPolicy {
    GenericOdeSolverPolicy {
        backend: GenericOdeBackendChoice::Integrator,
        ..GenericOdeSolverPolicy::default()
    }
}

/// The closed-form complex concentration and its gradient on the log chart, by parameter id.
fn closed_form(document: &Value) -> (f64, Vec<(&'static str, f64)>) {
    let (a, b) = (parameter(document, "L0"), parameter(document, "R0"));
    let kd = parameter(document, "KOFF") / parameter(document, "KON");
    let s = a + b + kd;
    let c = (s - (s * s - 4.0 * a * b).sqrt()) / 2.0;
    // g(c) = (a - c)(b - c) - Kd c = 0, so dc = -g_p / g_c dp.
    let g_c = -(b - c) - (a - c) - kd;
    let gradient = vec![
        ("L0", -(b - c) * a / g_c),
        ("R0", -(a - c) * b / g_c),
        ("KOFF", c * kd / g_c),
        ("KON", -c * kd / g_c),
        ("V", 0.0),
    ];
    (c, gradient)
}

#[test]
fn the_start_is_the_closed_form_equilibrium_on_both_backends_and_a_reset_restores_the_declared_state(
) {
    let document = document();
    let plan = compile_document(&document).unwrap();
    let (c, _) = closed_form(&document);
    for method in [RootMethod::Newton, RootMethod::Auto] {
        let population = compile_events(&records(Some(newton(method)))).unwrap();
        for policy in [GenericOdeSolverPolicy::default(), integrator()] {
            let predictions =
                simulate_subject(&plan, &population.subjects[0], &[], policy).unwrap();
            let tolerance = if policy.backend == GenericOdeBackendChoice::Integrator {
                1e-6
            } else {
                1e-12
            };
            for prediction in &predictions[..2] {
                assert!(
                    (prediction.prediction - c).abs() <= tolerance * c,
                    "{method:?} {:?} at {}: {} against {c}",
                    policy.backend,
                    prediction.time,
                    prediction.prediction
                );
            }
            // A reset restores the model's declared state, which has no complex.
            assert!(predictions[2].prediction.abs() <= 1e-12, "{predictions:?}");
        }
    }
    // Without the declaration the start is the declared state.
    let population = compile_events(&records(None)).unwrap();
    let predictions = simulate_subject(
        &plan,
        &population.subjects[0],
        &[],
        GenericOdeSolverPolicy::default(),
    )
    .unwrap();
    assert!(predictions[0].prediction.abs() <= 1e-12);
}

#[test]
fn the_start_carries_the_implicit_derivatives_at_every_order() {
    let document = document();
    let plan = compile_document(&document).unwrap();
    let ids: Vec<String> = plan
        .fixed_parameter_ids
        .iter()
        .map(|id| id.0.clone())
        .collect();
    let at = |id: &str| ids.iter().position(|candidate| candidate == id).unwrap();
    let population = compile_events(&records(Some(newton(RootMethod::Newton)))).unwrap();
    let subject = &population.subjects[0];
    let (_, gradient) = closed_form(&document);
    for policy in [GenericOdeSolverPolicy::default(), integrator()] {
        let tolerance = if policy.backend == GenericOdeBackendChoice::Integrator {
            1e-5
        } else {
            1e-10
        };
        let first = simulate_subject_with_sensitivities(&plan, subject, &[], policy).unwrap();
        for (id, want) in &gradient {
            let actual = first[0].fixed_log_derivatives[at(id)];
            assert!(
                (actual - want).abs() <= tolerance * (1.0 + want.abs()),
                "{:?} d/dlog {id}: {actual} against {want}",
                policy.backend
            );
        }
        // The second order against central differences of the closed-form gradient on the log
        // chart, the third against central differences of the second.
        let second =
            simulate_subject_with_joint_second_order_sensitivities(&plan, subject, &[], policy)
                .unwrap()
                .remove(0);
        let higher = simulate_subject_with_joint_higher_order_sensitivities(
            &plan,
            subject,
            &[],
            GradingPolicy::Dense,
            policy,
        )
        .unwrap()
        .remove(0);
        let h = 1e-4;
        let shifted = |id: &str, by: f64| {
            let mut document = document.clone();
            let parameters = document["scientific_model"]["parameters"]
                .as_array_mut()
                .unwrap();
            let entry = parameters.iter_mut().find(|p| p["id"] == id).unwrap();
            entry["value"] =
                (entry["value"].as_f64().unwrap() * mantra_types::math::exp(by)).into();
            document
        };
        for (i, (id_i, _)) in gradient.iter().enumerate() {
            let up = closed_form(&shifted(id_i, h)).1;
            let down = closed_form(&shifted(id_i, -h)).1;
            for (j, (id_j, _)) in gradient.iter().enumerate() {
                let want = (up[j].1 - down[j].1) / (2.0 * h);
                let actual = second.hessian[at(id_i)][at(id_j)];
                assert!(
                    (actual - want).abs() <= 1e-6 * (1.0 + want.abs()) + tolerance,
                    "{:?} d2/dlog {id_i} dlog {id_j}: {actual} against {want} ({i},{j})",
                    policy.backend
                );
                assert!(
                    (higher.dual.d2[at(id_i)][at(id_j)] - actual).abs()
                        <= 1e-9 * (1.0 + actual.abs()),
                    "{:?} higher-order Hessian {id_i} {id_j}",
                    policy.backend
                );
            }
        }
        // Third order: one diagonal entry against differences of the engine's own second order
        // at shifted parameters.
        let kon = at("KON");
        let hessian_at = |by: f64| {
            let plan = compile_document(&shifted("KON", by)).unwrap();
            simulate_subject_with_joint_second_order_sensitivities(&plan, subject, &[], policy)
                .unwrap()
                .remove(0)
                .hessian[kon][kon]
        };
        let want = (hessian_at(h) - hessian_at(-h)) / (2.0 * h);
        let actual = higher.dual.d3[[kon, kon, kon]];
        assert!(
            (actual - want).abs() <= 1e-5 * (1.0 + want.abs()),
            "{:?} d3/dlog KON^3: {actual} against {want}",
            policy.backend
        );
    }
}

#[test]
fn an_undeclared_conserved_total_and_unsupported_paths_are_refused_by_name() {
    // Without the reaction declaration nothing names `l + c` and `r + c`: the system is singular.
    let mut document = document();
    document["scientific_model"]["components"][0]
        .as_object_mut()
        .unwrap()
        .remove("reactions");
    let plan = compile_document(&document).unwrap();
    let population = compile_events(&records(Some(newton(RootMethod::Newton)))).unwrap();
    let error = simulate_subject(
        &plan,
        &population.subjects[0],
        &[],
        GenericOdeSolverPolicy::default(),
    )
    .unwrap_err()
    .to_string();
    assert!(
        error.contains("singular") && error.contains("conserved total"),
        "{error}"
    );

    // The checkpointed adjoint carries the start (issue #329, slice 5): `adjoint_qsp_paths.rs`.
    let plan = compile_document(&self::document()).unwrap();

    // A pre-condition covariate the model does not read.
    let mut request = newton(RootMethod::Newton);
    request.covariates.insert("DRUG".into(), 1.0);
    let population = compile_events(&records(Some(request))).unwrap();
    let error = simulate_subject(
        &plan,
        &population.subjects[0],
        &[],
        GenericOdeSolverPolicy::default(),
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("covariate DRUG"), "{error}");

    // A declaration with a non-positive tolerance is refused when the events load.
    let mut request = newton(RootMethod::Newton);
    request.residual_tolerance = 0.0;
    let error = compile_events(&records(Some(request)))
        .unwrap_err()
        .to_string();
    assert!(error.contains("residual_tolerance"), "{error}");
}

#[test]
fn the_certificate_reads_the_conserved_rows_and_a_stable_free_spectrum() {
    let document = document();
    let plan = compile_document(&document).unwrap();
    let fixed = plan
        .model
        .parameters
        .iter()
        .map(|p| (p.id.clone(), p.value))
        .collect();
    let equilibrium = plan
        .equilibrium_at(
            &fixed,
            &Default::default(),
            0.0,
            &newton(RootMethod::Newton),
        )
        .unwrap();
    assert_eq!(
        equilibrium.conservation.len(),
        2,
        "{:?}",
        equilibrium.conservation
    );
    assert!(equilibrium.residual <= 1e-10);
    // One free direction (three states, two totals): its eigenvalue is the binding relaxation
    // rate, negative.
    let spectrum = equilibrium.free_spectrum();
    assert_eq!(spectrum.len(), 1, "{spectrum:?}");
    let (c, _) = closed_form(&document);
    let (a, b) = (parameter(&document, "L0"), parameter(&document, "R0"));
    let (kon, koff) = (parameter(&document, "KON"), parameter(&document, "KOFF"));
    let rate = -(kon * ((a - c) + (b - c)) + koff);
    assert!(
        (spectrum[0].0 - rate).abs() <= 1e-9 * rate.abs() && spectrum[0].1 == 0.0,
        "{spectrum:?} against {rate}"
    );
}

/// A declared state assignment applied before the root is found (PEtab's pre-equilibration setting
/// a species): `boost` sets the free ligand to `L1 V`, so the equilibrium holds the total
/// `L1 + c`, not `L0 + c`. Its value and its derivative in `L1` are the closed form's with `L1` in
/// place of `L0`, nothing moves with `L0`, and the certificate's solve starts from the same state.
#[test]
fn an_assignment_before_the_root_moves_the_conserved_total() {
    let l1 = 6.0;
    let mut document = document();
    let model = &mut document["scientific_model"];
    model["parameters"]
        .as_array_mut()
        .unwrap()
        .push(serde_json::json!({
        "id": "L1", "value": l1, "unit": {"symbol": "nmol/L"}, "domain": "positive",
        "role": "structural"}));
    model["individual_parameters"]
        .as_array_mut()
        .unwrap()
        .push(serde_json::json!({
            "id": "L1_i", "unit": {"symbol": "nmol"},
            "expression": {"op": "multiply", "args": [
                {"op": "fixed", "id": "L1"}, {"op": "fixed", "id": "V"}]}}));
    model["components"][0]["assignments"] = serde_json::json!([
        {"id": "boost", "values": {"L": {"source": "individual", "id": "L1_i"}}}]);
    let plan = compile_document(&document).unwrap();
    let mut request = newton(RootMethod::Newton);
    request.assignment = Some("boost".into());
    let population = compile_events(&records(Some(request.clone()))).unwrap();
    let subject = &population.subjects[0];

    // The closed form with the ligand total L1.
    let mut boosted = document.clone();
    boosted["scientific_model"]["parameters"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|p| p["id"] == "L0")
        .unwrap()["value"] = l1.into();
    let (c, gradient) = closed_form(&boosted);
    let ids: Vec<String> = plan
        .fixed_parameter_ids
        .iter()
        .map(|id| id.0.clone())
        .collect();
    let at = |id: &str| ids.iter().position(|candidate| candidate == id).unwrap();
    let first =
        simulate_subject_with_sensitivities(&plan, subject, &[], GenericOdeSolverPolicy::default())
            .unwrap();
    assert!(
        (first[0].prediction.prediction - c).abs() <= 1e-10 * c,
        "{} against {c}",
        first[0].prediction.prediction
    );
    for (id, want) in &gradient {
        let id = if *id == "L0" { "L1" } else { id };
        let actual = first[0].fixed_log_derivatives[at(id)];
        assert!(
            (actual - want).abs() <= 1e-10 * (1.0 + want.abs()),
            "d/dlog {id}: {actual} against {want}"
        );
    }
    assert_eq!(first[0].fixed_log_derivatives[at("L0")], 0.0);

    // The certificate's solve, from the same assigned start.
    let fixed = plan
        .model
        .parameters
        .iter()
        .map(|p| (p.id.clone(), p.value))
        .collect();
    let equilibrium = plan
        .equilibrium_at(&fixed, &Default::default(), 0.0, &request)
        .unwrap();
    let complex = equilibrium.states.iter().position(|s| s.0 == "C").unwrap();
    let volume = parameter(&document, "V");
    assert!(
        (equilibrium.root[complex] / volume - c).abs() <= 1e-10 * c,
        "{:?}",
        equilibrium.root
    );
}

/// Issue #479: `L` follows an input that doubles where `switch` turns positive, and `C` follows
/// `L`, both at the rate `KOFF`.
fn step_input(document: &Value, slope: Value, offset: f64) -> Value {
    let mut document = document.clone();
    let fixed = |id: &str| serde_json::json!({"op": "fixed", "id": id});
    let state = |id: &str| serde_json::json!({"op": "state", "id": id});
    let time = serde_json::json!({"op": "multiply", "args": [
        {"op": "time", "unit": {"symbol": "h"}}, slope]});
    let level = serde_json::json!({"op": "select", "cmp": "gt", "lhs": time,
        "rhs": {"op": "constant", "value": offset},
        "then": {"op": "constant", "value": 2.0}, "otherwise": {"op": "constant", "value": 1.0}});
    let follows = |target: Value, id: &str| {
        serde_json::json!({"op": "multiply", "args": [fixed("KOFF"),
            {"op": "subtract", "left": target, "right": state(id)}]})
    };
    let component = &mut document["scientific_model"]["components"][0];
    component.as_object_mut().unwrap().remove("reactions");
    let input = serde_json::json!({"op": "multiply", "args": [level, fixed("L0"), fixed("V")]});
    let full = serde_json::json!({"op": "multiply", "args": [fixed("R0"), fixed("V")]});
    component["derivatives"] = serde_json::json!([
        follows(input, "L"),
        follows(full, "R"),
        follows(state("L"), "C")
    ]);
    document
}

/// The equilibrium of dynamics that only switch in time is the one after their last switch, with
/// no derivative from the instant, and the solve from the start has the switches still to come. A
/// root read at the start's own time gives half of it.
#[test]
fn dynamics_that_only_switch_in_time_start_where_they_settle_after_the_last_switch() {
    let base = document();
    let (k, l0) = (parameter(&base, "KOFF"), parameter(&base, "L0"));
    let one = serde_json::json!({"op": "constant", "value": 1.0});
    // At a literal 3 h, and at an instant that is 3 h at this `KOFF` and moves with it, or sooner
    // by a random effect.
    let rate = serde_json::json!({"op": "fixed", "id": "KOFF"});
    let varied = serde_json::json!({"op": "multiply", "args": [rate.clone(),
        {"op": "exp", "arg": {"op": "random_effect", "id": "ETA"}}]});
    let effect = 0.2;
    for (slope, offset, moves, eta) in [
        (one, 3.0, false, None),
        (rate, 3.0 * k, true, None),
        (varied, 3.0 * k, true, Some(effect)),
    ] {
        let mut document = step_input(&base, slope, offset);
        if eta.is_some() {
            document["scientific_model"]["random_effects"] = serde_json::json!([
                {"id": "IIV", "effects": ["ETA"], "covariance": [[0.04]]}]);
        }
        let sooner = mantra_types::math::exp(-eta.unwrap_or(0.0));
        let eta: Vec<f64> = eta.into_iter().collect();
        let plan = compile_document(&document).unwrap();
        let population = compile_events(&records(Some(newton(RootMethod::Newton)))).unwrap();
        let predictions =
            simulate_subject_with_sensitivities(&plan, &population.subjects[0], &eta, integrator())
                .unwrap();
        // Down towards the first level until 3 h, and up again.
        let exp = mantra_types::math::exp;
        let complex = |k: f64, at: f64| {
            let l = exp(-k * at) - 1.0;
            let c = exp(-k * at) * (1.0 + k * at) - 1.0;
            let after = k * (5.0 - at);
            l0 * (2.0 + exp(-after) * (c + after * l))
        };
        for (found, wanted) in predictions.iter().zip([2.0 * l0, complex(k, 3.0 * sooner)]) {
            let found = found.prediction.prediction;
            assert!(
                (found - wanted).abs() <= 1e-6 * wanted,
                "{found} against {wanted}"
            );
        }
        let at = |id: &str| {
            plan.fixed_parameter_ids
                .iter()
                .position(|candidate| candidate.0 == id)
                .unwrap()
        };
        let start = &predictions[0].fixed_log_derivatives;
        assert!((start[at("L0")] - 2.0 * l0).abs() <= 1e-9 * l0, "{start:?}");
        assert!(start[at("KOFF")].abs() <= 1e-9 * l0, "{start:?}");
        let instant = |k_moved: f64| {
            if moves {
                3.0 * sooner * k / k_moved
            } else {
                3.0
            }
        };
        let h = 1e-5;
        let (up, down) = (k * exp(h), k * exp(-h));
        let wanted = (complex(up, instant(up)) - complex(down, instant(down))) / (2.0 * h);
        let found = predictions[1].fixed_log_derivatives[at("KOFF")];
        assert!(
            (found - wanted).abs() <= 1e-5 * (l0 + wanted.abs()),
            "moves {moves}: {found} against {wanted}"
        );
    }
}
