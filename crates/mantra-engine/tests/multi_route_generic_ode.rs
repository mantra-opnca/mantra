//! A `generic_ode` component with `dosing: {mode: "routes"}` (issue #259, stage 4).
//!
//! Each route lands in its own compartment, and a finite-duration dose of either route adds a
//! constant inflow to *its* compartment's balance, so two routes can infuse two compartments at
//! the same time. The oracles are independent of the route-set code: the legacy single-route
//! `direct`/`transit` dosing (equivalence, bitwise), and the `matrix_exponential` kernel with the
//! same routes (a different integrator, for the dual-inflow case at every derivative order).

use mantra_data::{compile_events, DoseAdministration, EventKind, EventRecord, SubjectEvents};
use mantra_engine::{
    conditional_nll_adjoint_gradient, conditional_nll_joint_gradient_hessian, simulate_subject,
    simulate_subject_with_joint_third_order_sensitivities,
    simulate_subject_with_second_order_sensitivities, simulate_subject_with_sensitivities,
};
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy, GradingPolicy,
};
use mantra_types::math;
use mantra_types::SubjectId;
use serde_json::{json, Value};

use DoseAdministration::{Extravascular as Ev, Iv};

/// The integrator, also for a `generic_ode` compilation proves affine in its state: the tests that
/// call it exercise the integrator's own primitives (the checkpointed adjoint, the directional
/// solves, its batching and tolerances), which the matrix-exponential backend refuses by name
/// (issue #139).
fn integrator() -> mantra_model::GenericOdeSolverPolicy {
    mantra_model::GenericOdeSolverPolicy {
        backend: mantra_model::GenericOdeBackendChoice::Integrator,
        ..mantra_model::GenericOdeSolverPolicy::default()
    }
}

fn fixture(name: &str) -> Value {
    let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures")
        .join(name);
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

fn plan_of(document: &Value) -> ExecutableModelPlan {
    load_model_package(&serde_json::to_vec(document).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn solver() -> GenericOdeSolverPolicy {
    GenericOdeSolverPolicy::default()
}

fn record(row: usize, time: f64, event: EventKind) -> EventRecord {
    EventRecord {
        nominal_time: None,
        endpoint: None,
        subject: SubjectId("s1".into()),
        time,
        order: matches!(event, EventKind::Dose { .. }).then_some(0),
        source_row: row,
        event,
    }
}

const OBSERVATION_TIMES: [f64; 7] = [0.5, 1.5, 3.0, 6.0, 9.0, 14.0, 22.0];

/// `(time, route, finite rate)` doses of 100 mg, then observations spread over the horizon.
fn design(doses: &[(f64, DoseAdministration, Option<f64>)]) -> SubjectEvents {
    design_observing(doses, &OBSERVATION_TIMES)
}

fn design_observing(
    doses: &[(f64, DoseAdministration, Option<f64>)],
    times: &[f64],
) -> SubjectEvents {
    let mut records: Vec<EventRecord> = doses
        .iter()
        .enumerate()
        .map(|(row, &(time, administration, rate))| {
            record(
                row,
                time,
                EventKind::Dose {
                    administration,
                    amount: Some(100.0),
                    rate,
                    duration: None,
                    lag: None,
                    bioavailability: None,
                    tags: Default::default(),
                },
            )
        })
        .collect();
    for (i, time) in times.iter().enumerate() {
        records.push(record(
            doses.len() + i,
            *time,
            EventKind::Observation { value: 20.0 },
        ));
    }
    compile_events(&records).unwrap().subjects.remove(0)
}

fn eta(plan: &ExecutableModelPlan) -> Vec<f64> {
    (0..plan.eta_dimension())
        .map(|i| 0.07 * math::sin(i as f64 + 1.3))
        .collect()
}

fn predictions(plan: &ExecutableModelPlan, subject: &SubjectEvents) -> Vec<f64> {
    simulate_subject(plan, subject, &eta(plan), solver())
        .unwrap()
        .iter()
        .map(|p| p.prediction)
        .collect()
}

/// The routed depot model with its route set replaced by a legacy `direct` dosing mode.
fn direct_into(compartment: &str) -> Value {
    let mut document = fixture("generic_ode_multi_route.model.json");
    document["scientific_model"]["components"][0]["dosing"] =
        json!({"mode": "direct", "dose_compartment": compartment});
    document
}

/// The matrix-exponential kernel with the same compartments and routes (independent integrator).
fn matrix_oracle() -> ExecutableModelPlan {
    plan_of(&fixture(
        "two_compartment_depot_matrix_exponential_multi_route.model.json",
    ))
}

#[test]
fn a_single_route_design_equals_the_legacy_direct_declaration_at_every_derivative_order() {
    // Wrong implementation caught: a dose landing in the wrong compartment, or the legacy
    // landing (everything in the primary compartment) leaking into the route set. The routed
    // model and its legacy counterpart integrate the identical system, so equality is bitwise.
    let routed = plan_of(&fixture("generic_ode_multi_route.model.json"));
    let iv_legacy = plan_of(&direct_into("Central"));
    let ev_legacy = plan_of(&direct_into("Depot"));
    let e = eta(&routed);
    for (route, legacy, finite) in [
        (Iv, &iv_legacy, None),
        (Iv, &iv_legacy, Some(40.0)),
        (Ev, &ev_legacy, None),
        (Ev, &ev_legacy, Some(40.0)),
    ] {
        // The legacy `direct` mode accepts the intravenous tag into its one compartment.
        let routed_design = design(&[(0.0, route, finite)]);
        let legacy_design = design(&[(0.0, Iv, finite)]);
        let what = format!("{route:?} finite={finite:?}");
        assert_eq!(
            predictions(&routed, &routed_design),
            predictions(legacy, &legacy_design),
            "value, {what}"
        );
        let got =
            simulate_subject_with_sensitivities(&routed, &routed_design, &e, solver()).unwrap();
        let want =
            simulate_subject_with_sensitivities(legacy, &legacy_design, &e, solver()).unwrap();
        for (g, w) in got.iter().zip(&want) {
            assert_eq!(g.eta_derivatives, w.eta_derivatives, "first order, {what}");
            assert_eq!(
                g.fixed_log_derivatives, w.fixed_log_derivatives,
                "first order, {what}"
            );
        }
        let got =
            simulate_subject_with_second_order_sensitivities(&routed, &routed_design, &e, solver())
                .unwrap();
        let want =
            simulate_subject_with_second_order_sensitivities(legacy, &legacy_design, &e, solver())
                .unwrap();
        for (g, w) in got.iter().zip(&want) {
            assert_eq!(g.eta_hessian, w.eta_hessian, "second order, {what}");
        }
        let got = simulate_subject_with_joint_third_order_sensitivities(
            &routed,
            &routed_design,
            &e,
            GradingPolicy::Dense,
            solver(),
        )
        .unwrap();
        let want = simulate_subject_with_joint_third_order_sensitivities(
            legacy,
            &legacy_design,
            &e,
            GradingPolicy::Dense,
            solver(),
        )
        .unwrap();
        assert_eq!(got.len(), want.len());
        for (g, w) in got.iter().zip(&want) {
            assert_eq!(
                g.prediction.prediction, w.prediction.prediction,
                "third order, {what}"
            );
        }
    }
    // The two routes really are different compartments.
    assert_ne!(
        predictions(&routed, &design(&[(0.0, Iv, None)])),
        predictions(&routed, &design(&[(0.0, Ev, None)]))
    );
}

#[test]
fn two_routes_infusing_two_compartments_at_once_match_the_matrix_exponential_oracle() {
    // The case the single-target solver could not express: an intravenous infusion into Central
    // and an extravascular infusion into Depot overlapping in time, plus a bolus on each route.
    // Wrong implementation caught: the second inflow dropped, applied to the first compartment,
    // or lost at a derivative order.
    let routed = plan_of(&fixture("generic_ode_multi_route.model.json"));
    let oracle = matrix_oracle();
    let e = eta(&routed);
    let mixed = design(&[
        (0.0, Iv, Some(30.0)),
        (1.0, Ev, Some(25.0)),
        (2.0, Iv, None),
        (5.0, Ev, None),
    ]);
    let tolerance = 1e-5;
    let got = predictions(&routed, &mixed);
    let want = predictions(&oracle, &mixed);
    for (g, w) in got.iter().zip(&want) {
        assert!((g - w).abs() <= tolerance * (1.0 + w.abs()), "{g} vs {w}");
    }
    // First- and second-order eta sensitivities against the oracle's closed forms.
    let got =
        simulate_subject_with_second_order_sensitivities(&routed, &mixed, &e, solver()).unwrap();
    let want =
        simulate_subject_with_second_order_sensitivities(&oracle, &mixed, &e, solver()).unwrap();
    for (g, w) in got.iter().zip(&want) {
        for (a, b) in g.eta_gradient.iter().zip(&w.eta_gradient) {
            assert!(
                (a - b).abs() <= tolerance * (1.0 + b.abs()),
                "gradient {a} vs {b}"
            );
        }
        for (ra, rb) in g.eta_hessian.iter().zip(&w.eta_hessian) {
            for (a, b) in ra.iter().zip(rb) {
                assert!(
                    (a - b).abs() <= tolerance * (1.0 + b.abs()),
                    "hessian {a} vs {b}"
                );
            }
        }
    }
    // The extravascular inflow is present: removing it changes the answer.
    let without = design(&[(0.0, Iv, Some(30.0)), (2.0, Iv, None)]);
    assert!(predictions(&routed, &mixed)
        .iter()
        .zip(predictions(&routed, &without))
        .any(|(a, b)| (a - b).abs() > 1.0));
}

#[test]
fn the_checkpointed_adjoint_follows_both_inflows() {
    // The adjoint hoisted one dose target per chunk; its gradient must now equal the dense
    // forward gradient on a design with two simultaneous inflows (an intravenous infusion into
    // Central and an extravascular infusion into Depot) and a boundary jump on a route. The
    // observations sit near the model's own predictions so the backward solve is well conditioned.
    //
    // A bolus into the first compartment after t = 0 is covered by
    // `the_checkpointed_adjoint_matches_the_dense_gradient_for_a_bolus_after_time_zero` (issue #261).
    let routed = plan_of(&fixture("generic_ode_multi_route.model.json"));
    let e = eta(&routed);
    let doses = [
        (0.0, Iv, Some(30.0)),
        (1.0, Ev, Some(25.0)),
        (2.0, Iv, None),
    ];
    let subject = fitted_design(&routed, &doses);
    // The adjoint supports only the bdf method.
    let bdf = GenericOdeSolverPolicy {
        first_order: mantra_model::GenericOdeSolverMethod::Bdf,
        ..integrator()
    };
    let adjoint = conditional_nll_adjoint_gradient(&routed, &subject, &e, bdf).unwrap();
    let (_, dense, _) = conditional_nll_joint_gradient_hessian(&routed, &subject, &e, bdf).unwrap();
    assert_eq!(adjoint.len(), dense.len());
    for (a, d) in adjoint.iter().zip(&dense) {
        assert!(
            (a - d).abs() <= 1e-4 * (1.0 + d.abs()),
            "adjoint {a} vs dense {d}"
        );
    }
    // The second inflow is part of the gradient: dropping the extravascular infusion moves it.
    let without = fitted_design(&routed, &[(0.0, Iv, Some(30.0)), (2.0, Iv, None)]);
    let moved = conditional_nll_adjoint_gradient(&routed, &without, &e, bdf).unwrap();
    assert!(moved
        .iter()
        .zip(&adjoint)
        .any(|(a, b)| (a - b).abs() > 1e-3 * (1.0 + b.abs())));
}

/// Worst `|adjoint - dense| / (1 + |dense|)` over the gradient, bdf (the adjoint's only method).
fn adjoint_error(plan: &ExecutableModelPlan, subject: &SubjectEvents) -> f64 {
    let e = eta(plan);
    let bdf = GenericOdeSolverPolicy {
        first_order: mantra_model::GenericOdeSolverMethod::Bdf,
        ..integrator()
    };
    let adjoint = conditional_nll_adjoint_gradient(plan, subject, &e, bdf).unwrap();
    let (_, dense, _) = conditional_nll_joint_gradient_hessian(plan, subject, &e, bdf).unwrap();
    assert_eq!(adjoint.len(), dense.len());
    adjoint
        .iter()
        .zip(&dense)
        .map(|(a, d)| (a - d).abs() / (1.0 + d.abs()))
        .fold(0.0, f64::max)
}

#[test]
fn the_checkpointed_adjoint_matches_the_dense_gradient_for_a_bolus_after_time_zero() {
    // Issue #261: a bolus after t = 0 into the first (unobserved depot) compartment gave an
    // adjoint gradient that was wrong by up to ~100% on the unchanged single-route `direct` dosing
    // (a bolus at t = 0 or into Central agreed). Wrong implementation caught: handing the
    // post-t = 0 state jump to diffsol as a root + reset. The cases that failed are the ones with
    // *no observation before the dose* (the dose is then the subject's first record) and
    // observations long after it, so those are the designs asserted here, beside the controls.
    let into_depot = plan_of(&direct_into("Depot"));
    let into_central = plan_of(&direct_into("Central"));
    let routed = plan_of(&fixture("generic_ode_multi_route.model.json"));
    type Doses = Vec<(f64, DoseAdministration, Option<f64>)>;
    let all = OBSERVATION_TIMES.to_vec();
    let late = vec![3.0, 14.0];
    let cases: [(&str, &ExecutableModelPlan, Doses, &Vec<f64>); 10] = [
        (
            "depot bolus at t=0",
            &into_depot,
            vec![(0.0, Iv, None)],
            &all,
        ),
        (
            "depot bolus at t=2",
            &into_depot,
            vec![(2.0, Iv, None)],
            &all,
        ),
        (
            "depot bolus at t=2, late observations",
            &into_depot,
            vec![(2.0, Iv, None)],
            &late,
        ),
        (
            "depot bolus at t=2, one late observation",
            &into_depot,
            vec![(2.0, Iv, None)],
            &vec![14.0],
        ),
        (
            "depot bolus at t=0 and t=2",
            &into_depot,
            vec![(0.0, Iv, None), (2.0, Iv, None)],
            &all,
        ),
        (
            "depot boluses at t=2 and t=5, late observations",
            &into_depot,
            vec![(2.0, Iv, None), (5.0, Iv, None)],
            &late,
        ),
        (
            "central bolus at t=2",
            &into_central,
            vec![(2.0, Iv, None)],
            &late,
        ),
        (
            "routed extravascular bolus at t=2",
            &routed,
            vec![(0.0, Iv, None), (2.0, Ev, None)],
            &all,
        ),
        (
            "routed extravascular bolus after an iv infusion",
            &routed,
            vec![(0.0, Iv, Some(30.0)), (2.0, Ev, None)],
            &late,
        ),
        // Two infusions in force across the bolus: each must keep its own route's compartment.
        (
            "routed bolus across an iv and an extravascular infusion",
            &routed,
            vec![
                (0.0, Iv, Some(30.0)),
                (1.0, Ev, Some(25.0)),
                (2.0, Iv, None),
            ],
            &late,
        ),
    ];
    let mut failures = Vec::new();
    for (name, plan, doses, times) in &cases {
        let subject = fitted_design_observing(plan, doses, times);
        let error = adjoint_error(plan, &subject);
        if error.is_nan() || error > 1e-4 {
            failures.push(format!("{name}: {error:.3e}"));
        }
    }
    assert!(failures.is_empty(), "{failures:?}");
}

#[test]
fn a_transit_route_takes_ev_doses_through_the_transit_input_and_iv_doses_straight_in() {
    // Legacy `transit` absorbs an intravenous bolus through the transit history (preserved,
    // documented); the route set is strict: iv lands in the iv compartment directly.
    let routed = plan_of(&fixture("generic_ode_multi_route_transit.model.json"));
    let direct = {
        let mut document = fixture("generic_ode_multi_route_transit.model.json");
        document["scientific_model"]["components"][0]["dosing"] =
            json!({"mode": "direct", "dose_compartment": "Central"});
        plan_of(&document)
    };
    let legacy_transit = plan_of(&fixture("generic_ode_transit_fixed_n.model.json"));
    // IV bolus: straight into Central, so it equals the legacy direct model and NOT the legacy
    // transit model (which would delay it).
    let iv = design(&[(0.0, Iv, None)]);
    // (The transit-bearing component integrates under tighter tolerances than the direct one, so
    // the two agree to the solver's tolerance, not bitwise.)
    let close = |a: Vec<f64>, b: Vec<f64>| {
        a.iter()
            .zip(&b)
            .all(|(x, y)| (x - y).abs() <= 1e-6 * (1.0 + y.abs()))
    };
    assert!(close(predictions(&routed, &iv), predictions(&direct, &iv)));
    assert!(!close(
        predictions(&routed, &iv),
        predictions(&legacy_transit, &iv)
    ));
    // IV infusion is accepted on the strict route set.
    let iv_infusion = design(&[(0.0, Iv, Some(25.0))]);
    assert!(close(
        predictions(&routed, &iv_infusion),
        predictions(&direct, &iv_infusion)
    ));
    // Extravascular bolus: through the transit input, as the legacy transit model.
    let ev = design(&[(0.0, Ev, None)]);
    assert_eq!(predictions(&routed, &ev), predictions(&legacy_transit, &ev));
    // A crossover is the superposition of the two (the system is linear).
    let mixed = design(&[(0.0, Iv, None), (4.0, Ev, None)]);
    let ev_late = design(&[(4.0, Ev, None)]);
    for ((got, a), b) in predictions(&routed, &mixed)
        .iter()
        .zip(predictions(&direct, &iv))
        .zip(predictions(&legacy_transit, &ev_late))
    {
        assert!(
            (got - (a + b)).abs() <= 1e-6 * (1.0 + (a + b).abs()),
            "{got} vs {}",
            a + b
        );
    }
    // A finite-duration extravascular dose has no transit input and is an explicit error.
    let error = simulate_subject(
        &routed,
        &design(&[(0.0, Ev, Some(25.0))]),
        &eta(&routed),
        solver(),
    )
    .unwrap_err()
    .to_string();
    assert!(
        error.contains("extravascular finite-duration dose event"),
        "{error}"
    );
    assert!(error.contains("continuous-infusion"), "{error}");
}

#[test]
fn route_scoped_sources_apply_to_their_route_only() {
    // A route-scoped bioavailability on the extravascular route scales extravascular doses and
    // leaves intravenous doses alone; the resolving execution path must land each in its own
    // compartment.
    let mut document = fixture("generic_ode_multi_route.model.json");
    document["scientific_model"]["components"][0]["dosing"]["extravascular"]["dose_values"] =
        json!({"bioavailability": {"source": "literal", "value": 0.6}});
    let scaled = plan_of(&document);
    let plain = plan_of(&fixture("generic_ode_multi_route.model.json"));
    let iv = design(&[(0.0, Iv, None)]);
    let ev = design(&[(0.0, Ev, None)]);
    assert_eq!(predictions(&scaled, &iv), predictions(&plain, &iv));
    for (got, base) in predictions(&scaled, &ev)
        .iter()
        .zip(predictions(&plain, &ev))
    {
        assert!(
            (got - 0.6 * base).abs() < 1e-6 * (1.0 + base.abs()),
            "{got} vs {}",
            0.6 * base
        );
    }
    // A directly-dosed generic_ode resolves model-sourced dose values for instantaneous doses
    // only (issue #99): a finite-duration dose under any route-scoped source is an explicit
    // error, never a silently unscaled dose.
    let error = simulate_subject(
        &scaled,
        &design(&[(0.0, Ev, Some(40.0))]),
        &eta(&scaled),
        solver(),
    )
    .unwrap_err()
    .to_string();
    assert!(
        error.contains("instantaneous doses, with or without a lag, not infusions"),
        "{error}"
    );
}

#[test]
fn compile_errors_forms_and_schema_version() {
    let compile = |dosing: Value| {
        let mut document = fixture("generic_ode_multi_route.model.json");
        document["scientific_model"]["components"][0]["dosing"] = dosing;
        load_model_package(&serde_json::to_vec(&document).unwrap())
            .and_then(|loaded| loaded.package.compile())
            .map(|_| ())
            .unwrap_err()
            .to_string()
    };
    assert!(compile(json!({"mode": "routes"})).contains("must declare at least one route"));
    assert!(
        compile(json!({"mode": "routes", "iv": {"compartment": "Nowhere"}}))
            .contains("is not a declared compartment")
    );
    assert!(compile(json!({"mode": "routes", "extravascular":
        {"kind": "direct", "compartment": "Nowhere"}}))
    .contains("is not a declared compartment"));
    // A model-sourced duration on a declared direct route compiles: the infusion enters through
    // the dose input slots (issue #326; a lag is supported since issue #303, Stage 5).
    let mut document = fixture("generic_ode_multi_route.model.json");
    document["scientific_model"]["components"][0]["dosing"] = json!({"mode": "routes",
        "iv": {"compartment": "Central",
               "dose_values": {"duration": {"source": "literal", "value": 0.5}}}});
    let plan = load_model_package(&serde_json::to_vec(&document).unwrap())
        .and_then(|loaded| loaded.package.compile())
        .unwrap();
    assert!(plan.model.has_dose_inputs());
    let mut document = fixture("generic_ode_multi_route.model.json");
    document["schema_version"] = json!("mantra.model-package/v1alpha4");
    let error = load_model_package(&serde_json::to_vec(&document).unwrap())
        .map(|_| ())
        .unwrap_err()
        .to_string();
    assert!(error.contains("cannot declare a dose-route set"), "{error}");
}

/// A design whose observations sit near the model's own predictions, so the conditional
/// objective is well conditioned for the adjoint's backward solve.
fn fitted_design(
    plan: &ExecutableModelPlan,
    doses: &[(f64, DoseAdministration, Option<f64>)],
) -> SubjectEvents {
    fitted_design_observing(plan, doses, &OBSERVATION_TIMES)
}

fn fitted_design_observing(
    plan: &ExecutableModelPlan,
    doses: &[(f64, DoseAdministration, Option<f64>)],
    times: &[f64],
) -> SubjectEvents {
    let template = design_observing(doses, times);
    let predicted = simulate_subject(plan, &template, &eta(plan), solver()).unwrap();
    let mut records: Vec<EventRecord> = template.events.clone();
    let mut next = predicted.iter();
    for record in &mut records {
        if let EventKind::Observation { value } = &mut record.event {
            *value = next.next().unwrap().prediction * 1.05 + 0.1;
        }
    }
    compile_events(&records).unwrap().subjects.remove(0)
}

#[test]
fn every_solver_method_carries_both_inflows() {
    // The per-compartment inflow vector is threaded through every integrator at every order
    // (including the jet-valued Rodas4Jet drivers). Each must agree with the matrix-exponential
    // oracle on a design where two routes infuse two compartments at once.
    use mantra_model::GenericOdeSolverMethod as Method;
    let routed = plan_of(&fixture("generic_ode_multi_route.model.json"));
    let oracle = matrix_oracle();
    let e = eta(&routed);
    let subject = design(&[
        (0.0, Iv, Some(30.0)),
        (1.0, Ev, Some(25.0)),
        (2.0, Iv, None),
    ]);
    let want =
        simulate_subject_with_second_order_sensitivities(&oracle, &subject, &e, solver()).unwrap();
    let close = |a: f64, b: f64, what: &str| {
        assert!(
            (a - b).abs() <= 2e-4 * (1.0 + b.abs()),
            "{what}: {a} vs {b}"
        );
    };
    for method in [
        Method::Bdf,
        Method::Tsit45,
        Method::Esdirk34,
        Method::Rodas4,
        Method::Rodas4Jet,
    ] {
        let policy = GenericOdeSolverPolicy {
            // Rodas4Jet exists only at the derivative orders.
            value_only: if method == Method::Rodas4Jet {
                Method::Rodas4
            } else {
                method
            },
            first_order: method,
            second_order: method,
            higher_order: method,
            ..GenericOdeSolverPolicy::default()
        };
        let what = format!("{method:?}");
        let values = simulate_subject(&routed, &subject, &e, policy).unwrap();
        for (g, w) in values.iter().zip(&want) {
            close(
                g.prediction,
                w.prediction.prediction,
                &format!("{what} value"),
            );
        }
        let first = simulate_subject_with_sensitivities(&routed, &subject, &e, policy).unwrap();
        for (g, w) in first.iter().zip(&want) {
            for (a, b) in g.eta_derivatives.iter().zip(&w.eta_gradient) {
                close(*a, *b, &format!("{what} first order"));
            }
        }
        let second =
            simulate_subject_with_second_order_sensitivities(&routed, &subject, &e, policy)
                .unwrap();
        for (g, w) in second.iter().zip(&want) {
            for (ra, rb) in g.eta_hessian.iter().zip(&w.eta_hessian) {
                for (a, b) in ra.iter().zip(rb) {
                    close(*a, *b, &format!("{what} second order"));
                }
            }
        }
        let third = simulate_subject_with_joint_third_order_sensitivities(
            &routed,
            &subject,
            &e,
            GradingPolicy::Dense,
            policy,
        )
        .unwrap();
        for (g, w) in third.iter().zip(&want) {
            close(
                g.prediction.prediction,
                w.prediction.prediction,
                &format!("{what} third order"),
            );
        }
    }
}

#[test]
fn the_matrix_free_directional_derivative_follows_both_inflows() {
    // The JVP path (issue #128) carries the per-compartment forcing gradient; its directional
    // derivative along a coordinate vector equals the dense gradient component.
    let routed = plan_of(&fixture("generic_ode_multi_route.model.json"));
    let e = eta(&routed);
    let subject = fitted_design(
        &routed,
        &[
            (0.0, Iv, Some(30.0)),
            (1.0, Ev, Some(25.0)),
            (2.0, Iv, None),
        ],
    );
    let (_, dense, _) =
        conditional_nll_joint_gradient_hessian(&routed, &subject, &e, integrator()).unwrap();
    let n = dense.len();
    let directions: Vec<Vec<f64>> = (0..n)
        .map(|i| (0..n).map(|j| if i == j { 1.0 } else { 0.0 }).collect())
        .collect();
    let directional = mantra_engine::conditional_nll_directional_derivative(
        &routed,
        &subject,
        &e,
        &directions,
        integrator(),
    )
    .unwrap();
    for (a, d) in directional.iter().zip(&dense) {
        assert!(
            (a - d).abs() <= 1e-4 * (1.0 + d.abs()),
            "directional {a} vs dense {d}"
        );
    }
}

#[test]
fn the_checkpointed_adjoint_carries_transit_absorption_and_infusion_boundaries_across_its_splits() {
    // The adjoint splits a subject at every dose boundary after t = 0 into chunks that are each
    // one continuous solve. Wrong implementations caught: a chunk that does not carry the transit
    // doses given before it (the gradient after an iv bolus at t = 2 was off by 15 times its own
    // size), an infusion boundary handed to diffsol as a root (its root finder panicked on the
    // transit design below), and diffsol's own constructor of the backward pass on a short chunk
    // that starts with drug on board (boluses 0.01 apart into Central, 0.001 into Depot: its
    // step-size estimate read the forward solution before the chunk's start, and it panicked).
    let transit = plan_of(&fixture("generic_ode_multi_route_transit.model.json"));
    let routed = plan_of(&fixture("generic_ode_multi_route.model.json"));
    let into_central = plan_of(&direct_into("Central"));
    let into_depot = plan_of(&direct_into("Depot"));
    type Doses = Vec<(f64, DoseAdministration, Option<f64>)>;
    let one_minute = Some(100.0 * 60.0);
    let cases: [(&str, &ExecutableModelPlan, Doses); 7] = [
        ("transit dose only", &transit, vec![(0.0, Ev, None)]),
        (
            "transit dose, then an iv bolus at t=2",
            &transit,
            vec![(0.0, Ev, None), (2.0, Iv, None)],
        ),
        (
            "transit dose, then an iv infusion from t=2",
            &transit,
            vec![(0.0, Ev, None), (2.0, Iv, Some(30.0))],
        ),
        (
            "transit doses at t=0 and t=4 across an iv bolus at t=2",
            &transit,
            vec![(0.0, Ev, None), (2.0, Iv, None), (4.0, Ev, None)],
        ),
        (
            "one-minute iv infusion at t=2",
            &routed,
            vec![(0.0, Iv, None), (2.0, Iv, one_minute)],
        ),
        (
            "central boluses at t=2 and 0.01 later",
            &into_central,
            vec![(0.0, Iv, None), (2.0, Iv, None), (2.01, Iv, None)],
        ),
        (
            "depot boluses at t=2 and 0.001 later",
            &into_depot,
            vec![(0.0, Iv, None), (2.0, Iv, None), (2.001, Iv, None)],
        ),
    ];
    let mut failures = Vec::new();
    for (name, plan, doses) in &cases {
        let subject = fitted_design(plan, doses);
        let error = adjoint_error(plan, &subject);
        if error.is_nan() || error > 1e-4 {
            failures.push(format!("{name}: {error:.3e}"));
        }
    }
    // Two infusions starting together after t = 0 (once refused: two roots at one time). Doses
    // at one time need their own orders, which `design` does not give.
    let mut together = fitted_design(
        &routed,
        &[
            (0.0, Iv, None),
            (2.0, Iv, Some(30.0)),
            (4.0, Ev, Some(25.0)),
        ],
    );
    for record in &mut together.events {
        if record.time == 4.0 && matches!(record.event, EventKind::InfusionStart { .. }) {
            record.time = 2.0;
            record.order = Some(1);
        }
    }
    together.events.sort_by(|a, b| a.time.total_cmp(&b.time));
    let error = adjoint_error(&routed, &together);
    if error.is_nan() || error > 1e-4 {
        failures.push(format!(
            "two infusions starting together after t=0: {error:.3e}"
        ));
    }
    assert!(failures.is_empty(), "{failures:?}");
}
