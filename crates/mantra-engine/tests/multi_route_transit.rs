//! A `transit_absorption_linear` component with `routes` (issue #259, stage 5).
//!
//! The legacy declaration absorbs an intravenous bolus through the transit history (a conflation,
//! preserved for existing declarations). A declared route set is strict: extravascular doses enter
//! the transit input, intravenous doses land in `central` with no transit convolution (a bolus, or
//! a finite-duration dose with its closed-form response), and an undeclared route is an explicit
//! error. The oracle for the intravenous response is the `matrix_exponential` kernel on the same
//! disposition, a different algorithm from the transit kernel's spectral convolution.

use mantra_data::{compile_events, DoseAdministration, EventKind, EventRecord, SubjectEvents};
use mantra_engine::occasion_execution::{
    simulate_subject_occasion_aware, simulate_subject_occasion_aware_with_joint_sensitivities,
};
use mantra_engine::occasions::build_subject_schedule;
use mantra_engine::{
    simulate_subject, simulate_subject_with_second_order_sensitivities,
    simulate_subject_with_sensitivities,
};
use mantra_model::{load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy};
use mantra_types::math;
use mantra_types::SubjectId;
use serde_json::{json, Value};

use DoseAdministration::{Extravascular as Ev, Iv};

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
        record_values: Default::default(),
        nominal_time: None,
        endpoint: None,
        subject: SubjectId("s1".into()),
        time,
        order: matches!(event, EventKind::Dose { .. }).then_some(0),
        source_row: row,
        event,
    }
}

struct Dose {
    time: f64,
    route: DoseAdministration,
    /// Finite-duration dose: its duration (the rate is amount / duration).
    finite: Option<f64>,
    lag: Option<f64>,
    bioavailability: Option<f64>,
}

fn dose(time: f64, route: DoseAdministration) -> Dose {
    Dose {
        time,
        route,
        finite: None,
        lag: None,
        bioavailability: None,
    }
}

fn design(doses: &[Dose]) -> SubjectEvents {
    let mut records: Vec<EventRecord> = doses
        .iter()
        .enumerate()
        .map(|(row, d)| {
            record(
                row,
                d.time,
                EventKind::Dose {
                    administration: d.route,
                    amount: Some(100.0),
                    rate: None,
                    duration: d.finite,
                    lag: d.lag,
                    bioavailability: d.bioavailability,
                    tags: Default::default(),
                },
            )
        })
        .collect();
    for (i, time) in [0.7, 1.7, 3.2, 6.7, 9.3, 14.4, 22.1, 36.2]
        .iter()
        .enumerate()
    {
        records.push(record(
            doses.len() + i,
            *time,
            EventKind::Observation { value: 1.0 },
        ));
    }
    compile_events(&records).unwrap().subjects.remove(0)
}

fn predictions(plan: &ExecutableModelPlan, subject: &SubjectEvents, eta: &[f64]) -> Vec<f64> {
    simulate_subject(plan, subject, eta, solver())
        .unwrap()
        .iter()
        .map(|p| p.prediction)
        .collect()
}

fn routed(name: &str) -> ExecutableModelPlan {
    plan_of(&fixture(name))
}

fn legacy(name: &str) -> ExecutableModelPlan {
    let mut document = fixture(name);
    document["scientific_model"]["components"][0]
        .as_object_mut()
        .unwrap()
        .remove("routes");
    plan_of(&document)
}

/// The matrix-exponential model of the transit component's disposition (no absorption): its
/// predictions are central *amounts*.
fn disposition_oracle(name: &str) -> ExecutableModelPlan {
    let mut document = fixture(name);
    let model = &mut document["scientific_model"];
    let component = model["components"][0].clone();
    let peripheral = component["peripherals"]
        .as_array()
        .is_some_and(|p| !p.is_empty());
    let ind = |id: &str| json!({"op": "individual", "id": id});
    let rate = |num: &str, den: &str| json!({"op": "divide", "numerator": ind(num), "denominator": ind(den)});
    let mut individual = model["individual_parameters"].as_array().unwrap().clone();
    let mut push = |id: &str, expression: Value| {
        individual.push(json!({"id": id, "unit": {"symbol": "1/h"}, "expression": expression}));
    };
    push("K10_i", rate("CL_i", "V_i"));
    let (compartments, transfers) = if peripheral {
        push("K12_i", rate("Q_i", "V_i"));
        push("K21_i", rate("Q_i", "V2_i"));
        (
            json!(["Central", "Peripheral"]),
            json!([{"from": "Central", "to": "Peripheral", "rate": "K12_i"},
                   {"from": "Peripheral", "to": "Central", "rate": "K21_i"}]),
        )
    } else {
        (json!(["Central"]), json!([]))
    };
    model["individual_parameters"] = json!(individual);
    model["components"] = json!([{
        "kind": "matrix_exponential", "id": "PK", "compartments": compartments,
        "transfers": transfers,
        "eliminations": [{"compartment": "Central", "rate": "K10_i"}],
        "dose_compartment": "Central"}]);
    model["endpoints"][0]["prediction"] = json!({"compartment": {"id": "Central"}});
    plan_of(&document)
}

fn volume_at(eta: &[f64]) -> f64 {
    20.0 * math::exp(eta[1])
}

const ONE: &str = "one_compartment_transit_multi_route.model.json";
const TWO: &str = "two_compartment_transit_savic_multi_route.model.json";

fn eta_for(plan: &ExecutableModelPlan) -> Vec<f64> {
    (0..plan.eta_dimension())
        .map(|i| 0.06 * math::sin(i as f64 + 1.1))
        .collect()
}

#[test]
fn an_intravenous_bolus_and_infusion_land_in_central_and_match_the_matrix_exponential_oracle() {
    // Wrong implementation caught: the legacy conflation (the iv dose delayed through the transit
    // input), a missing disposition mode, or an infusion integrated with the wrong window.
    let model = routed(ONE);
    let oracle = disposition_oracle(ONE);
    let eta = eta_for(&model);
    let volume = volume_at(&eta);
    let designs: [(&str, Vec<Dose>); 3] = [
        ("bolus", vec![dose(0.0, Iv)]),
        (
            "infusion",
            vec![Dose {
                finite: Some(4.0),
                ..dose(0.5, Iv)
            }],
        ),
        (
            "bolus then infusion then bolus",
            vec![
                dose(0.0, Iv),
                Dose {
                    finite: Some(3.0),
                    ..dose(2.0, Iv)
                },
                dose(10.0, Iv),
            ],
        ),
    ];
    for (name, doses) in designs {
        let subject = design(&doses);
        let got = predictions(&model, &subject, &eta);
        let want = predictions(&oracle, &subject, &eta);
        for (g, w) in got.iter().zip(&want) {
            let w = w / volume;
            assert!(
                (g - w).abs() <= 1e-9 * (1.0 + w.abs()),
                "{name}: {g} vs {w}"
            );
        }
        // The input is visible (not a trivially zero comparison) and is NOT the delayed legacy one.
        assert!(got.iter().any(|v| *v > 0.2), "{name}");
    }
    // The legacy declaration absorbs the same bolus through its transit history: it differs.
    let legacy_plan = legacy(ONE);
    let bolus = design(&[dose(0.0, Iv)]);
    assert_ne!(
        predictions(&model, &bolus, &eta),
        predictions(&legacy_plan, &bolus, &eta)
    );
}

#[test]
fn a_peripheral_disposition_and_a_fitted_shape_agree_with_the_oracle_too() {
    // Two compartments, and a continuous (Savic) shape that the intravenous input does not touch.
    let model = routed(TWO);
    let oracle = disposition_oracle(TWO);
    let eta = eta_for(&model);
    // V = 15 in this fixture.
    let volume = 15.0 * math::exp(eta[1]);
    let subject = design(&[
        dose(0.0, Iv),
        Dose {
            finite: Some(5.0),
            ..dose(3.0, Iv)
        },
    ]);
    let got = predictions(&model, &subject, &eta);
    let want = predictions(&oracle, &subject, &eta);
    for (g, w) in got.iter().zip(&want) {
        let w = w / volume;
        assert!((g - w).abs() <= 1e-9 * (1.0 + w.abs()), "{g} vs {w}");
    }
}

#[test]
fn an_extravascular_only_design_equals_the_legacy_declaration_at_every_order_and_a_crossover_superposes(
) {
    // The extravascular path is unchanged by the route set: bitwise equal to the legacy
    // declaration, and a crossover is the superposition of the two (the system is linear).
    let model = routed(ONE);
    let legacy_plan = legacy(ONE);
    let oracle = disposition_oracle(ONE);
    let eta = eta_for(&model);
    let volume = volume_at(&eta);
    let ev = design(&[dose(0.0, Ev)]);
    assert_eq!(
        predictions(&model, &ev, &eta),
        predictions(&legacy_plan, &ev, &eta)
    );
    let got =
        simulate_subject_with_second_order_sensitivities(&model, &ev, &eta, solver()).unwrap();
    let want = simulate_subject_with_second_order_sensitivities(&legacy_plan, &ev, &eta, solver())
        .unwrap();
    for (g, w) in got.iter().zip(&want) {
        assert_eq!(g.eta_gradient, w.eta_gradient);
        assert_eq!(g.eta_hessian, w.eta_hessian);
    }
    let mixed = design(&[
        dose(0.0, Iv),
        dose(4.0, Ev),
        Dose {
            finite: Some(3.0),
            ..dose(12.0, Iv)
        },
    ]);
    let ev_part = design(&[dose(4.0, Ev)]);
    let iv_part = design(&[
        dose(0.0, Iv),
        Dose {
            finite: Some(3.0),
            ..dose(12.0, Iv)
        },
    ]);
    let mixed_pred = predictions(&model, &mixed, &eta);
    let ev_pred = predictions(&legacy_plan, &ev_part, &eta);
    let iv_pred = predictions(&oracle, &iv_part, &eta);
    for ((m, e), i) in mixed_pred.iter().zip(&ev_pred).zip(&iv_pred) {
        let sum = e + i / volume;
        assert!((m - sum).abs() <= 1e-9 * (1.0 + sum.abs()), "{m} vs {sum}");
    }
}

#[test]
fn intravenous_derivatives_match_finite_differences_at_first_and_second_order() {
    // Wrong implementation caught: an intravenous response whose derivative is dropped or carries
    // the wrong chain rule (the response depends on CL, V and, via the disposition, nothing else).
    let model = routed(ONE);
    let eta = eta_for(&model);
    let subject = design(&[
        dose(0.0, Iv),
        Dose {
            finite: Some(4.0),
            ..dose(6.0, Iv)
        },
    ]);
    let first = simulate_subject_with_sensitivities(&model, &subject, &eta, solver()).unwrap();
    let second =
        simulate_subject_with_second_order_sensitivities(&model, &subject, &eta, solver()).unwrap();
    let step = 1e-5;
    for coordinate in 0..eta.len() {
        let shifted = |sign: f64| {
            let mut e = eta.clone();
            e[coordinate] += sign * step;
            e
        };
        let plus = predictions(&model, &subject, &shifted(1.0));
        let minus = predictions(&model, &subject, &shifted(-1.0));
        let plus_gradient = simulate_subject_with_second_order_sensitivities(
            &model,
            &subject,
            &shifted(1.0),
            solver(),
        )
        .unwrap();
        let minus_gradient = simulate_subject_with_second_order_sensitivities(
            &model,
            &subject,
            &shifted(-1.0),
            solver(),
        )
        .unwrap();
        for record in 0..plus.len() {
            let numeric = (plus[record] - minus[record]) / (2.0 * step);
            let analytic = first[record].eta_derivatives[coordinate];
            assert!(
                (numeric - analytic).abs() <= 1e-6 * (1.0 + analytic.abs()),
                "first order, eta {coordinate}, record {record}: {analytic} vs {numeric}"
            );
            assert!(
                (second[record].eta_gradient[coordinate] - analytic).abs() <= 1e-9,
                "second-order gradient"
            );
            for other in 0..eta.len() {
                let numeric = (plus_gradient[record].eta_gradient[other]
                    - minus_gradient[record].eta_gradient[other])
                    / (2.0 * step);
                let analytic = second[record].eta_hessian[other][coordinate];
                assert!(
                    (numeric - analytic).abs() <= 1e-5 * (1.0 + analytic.abs()),
                    "hessian [{other}][{coordinate}], record {record}: {analytic} vs {numeric}"
                );
            }
        }
    }
}

#[test]
fn undeclared_routes_shapes_and_the_legacy_conflation_are_explicit() {
    let compile_routes = |routes: Value| {
        let mut document = fixture(ONE);
        document["scientific_model"]["components"][0]["routes"] = routes;
        plan_of(&document)
    };
    let eta = vec![0.0; 3];
    // `routes: {}` is the strict extravascular-only declaration: an intravenous dose is refused
    // rather than absorbed, the conflation the legacy component keeps.
    let extravascular_only = compile_routes(json!({}));
    let error = simulate_subject(
        &extravascular_only,
        &design(&[dose(0.0, Iv)]),
        &eta,
        solver(),
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("intravenous bolus dose event"), "{error}");
    assert!(
        error.contains("accepts: extravascular instantaneous"),
        "{error}"
    );
    let legacy_plan = legacy(ONE);
    let iv = design(&[dose(0.0, Iv)]);
    let ev = design(&[dose(0.0, Ev)]);
    assert_eq!(
        predictions(&legacy_plan, &iv, &eta),
        predictions(&legacy_plan, &ev, &eta),
        "the legacy component absorbs an intravenous bolus through the transit input"
    );
    // A finite extravascular dose has no transit-input form, declared or not.
    let model = routed(ONE);
    for plan in [&model, &legacy_plan] {
        let error = simulate_subject(
            plan,
            &design(&[Dose {
                finite: Some(2.0),
                ..dose(0.0, Ev)
            }]),
            &eta,
            solver(),
        )
        .unwrap_err()
        .to_string();
        assert!(
            error.contains("extravascular finite-duration dose event"),
            "{error}"
        );
    }
    // The legacy component still rejects a finite intravenous dose; the route set accepts it.
    let finite_iv = design(&[Dose {
        finite: Some(2.0),
        ..dose(0.0, Iv)
    }]);
    assert!(simulate_subject(&legacy_plan, &finite_iv, &eta, solver()).is_err());
    assert!(simulate_subject(&model, &finite_iv, &eta, solver()).is_ok());
}

#[test]
fn route_scoped_sources_resolve_per_route() {
    // A route-scoped bioavailability on the intravenous route scales intravenous doses only; the
    // extravascular route sources its own amount. Wrong implementation caught: a source applied to
    // the other route, or an intravenous dose routed through the transit history under a source.
    let mut document = fixture(ONE);
    document["scientific_model"]["components"][0]["routes"] = json!({
        "iv": {"dose_values": {"bioavailability": {"source": "literal", "value": 0.5}}},
        "extravascular": {"dose_values": {"amount": {"source": "literal", "value": 80.0}}}});
    let scaled = plan_of(&document);
    let plain = routed(ONE);
    let eta = vec![0.0; 3];
    let iv = design(&[dose(0.0, Iv)]);
    for (g, w) in predictions(&scaled, &iv, &eta)
        .iter()
        .zip(predictions(&plain, &iv, &eta))
    {
        assert!(
            (g - 0.5 * w).abs() <= 1e-12 * (1.0 + w.abs()),
            "{g} vs {}",
            0.5 * w
        );
    }
    // The extravascular amount comes from the route; the recorded 100 mg would conflict, so the
    // dose records none.
    let ev_without_amount = {
        let records = vec![
            record(
                0,
                0.0,
                EventKind::Dose {
                    administration: Ev,
                    amount: None,
                    rate: None,
                    duration: None,
                    lag: None,
                    bioavailability: None,
                    tags: Default::default(),
                },
            ),
            record(1, 3.0, EventKind::Observation { value: 1.0 }),
        ];
        compile_events(&records).unwrap().subjects.remove(0)
    };
    let sourced = predictions(&scaled, &ev_without_amount, &eta);
    let recorded = predictions(
        &plain,
        &compile_events(&[
            record(
                0,
                0.0,
                EventKind::Dose {
                    administration: Ev,
                    amount: Some(80.0),
                    rate: None,
                    duration: None,
                    lag: None,
                    bioavailability: None,
                    tags: Default::default(),
                },
            ),
            record(1, 3.0, EventKind::Observation { value: 1.0 }),
        ])
        .unwrap()
        .subjects
        .remove(0),
        &eta,
    );
    assert_eq!(sourced, recorded);
    // Event data on an intravenous dose: a recorded lag shifts it, a recorded bioavailability
    // scales it, a finite dose carries both.
    let shifted = design(&[Dose {
        lag: Some(1.0),
        ..dose(0.0, Iv)
    }]);
    let later = design(&[dose(1.0, Iv)]);
    // A route-scoped model-sourced intravenous source forces the resolving path; with a plain
    // route set the same data go through the static path. Both give the same answer.
    let resolving = predictions(&scaled, &shifted, &eta);
    let static_path = predictions(&plain, &later, &eta);
    for (g, w) in resolving.iter().zip(&static_path) {
        assert!(
            (g - 0.5 * w).abs() <= 1e-12 * (1.0 + w.abs()),
            "{g} vs {}",
            0.5 * w
        );
    }
    let finite_resolving = predictions(
        &scaled,
        &design(&[Dose {
            finite: Some(4.0),
            ..dose(0.5, Iv)
        }]),
        &eta,
    );
    let finite_static = predictions(
        &plain,
        &design(&[Dose {
            finite: Some(4.0),
            ..dose(0.5, Iv)
        }]),
        &eta,
    );
    for (g, w) in finite_resolving.iter().zip(&finite_static) {
        assert!(
            (g - 0.5 * w).abs() <= 1e-12 * (1.0 + w.abs()),
            "{g} vs {}",
            0.5 * w
        );
    }
}

#[test]
fn compile_errors_and_schema_version() {
    let error = |routes: Value, extra: &dyn Fn(&mut Value)| {
        let mut document = fixture(ONE);
        document["scientific_model"]["components"][0]["routes"] = routes;
        extra(&mut document);
        load_model_package(&serde_json::to_vec(&document).unwrap())
            .and_then(|loaded| loaded.package.compile())
            .map(|_| ())
            .unwrap_err()
            .to_string()
    };
    let nothing = |_: &mut Value| {};
    // Only amount and bioavailability may be model-sourced on the intravenous route.
    let lag = error(
        json!({"iv": {"dose_values": {"lag": {"source": "literal", "value": 0.5}}}}),
        &nothing,
    );
    assert!(lag.contains("routes.iv.dose_values.lag"), "{lag}");
    // Only amount and lag on the extravascular route.
    let bio = error(
        json!({"extravascular": {"dose_values": {"bioavailability":
            {"source": "literal", "value": 0.5}}}}),
        &nothing,
    );
    assert!(
        bio.contains("routes.extravascular.dose_values.bioavailability"),
        "{bio}"
    );
    // A model-level block and a route set conflict.
    let both = error(json!({"iv": {}}), &|document| {
        document["scientific_model"]["dose_values"] =
            json!({"amount": {"source": "literal", "value": 80.0}});
    });
    assert!(
        both.contains("model-level dose_values block cannot be combined"),
        "{both}"
    );
    let mut document = fixture(ONE);
    document["schema_version"] = json!("mantra.model-package/v1alpha4");
    let refused = load_model_package(&serde_json::to_vec(&document).unwrap())
        .map(|_| ())
        .unwrap_err()
        .to_string();
    assert!(
        refused.contains("cannot declare a dose-route set"),
        "{refused}"
    );
}

/// The occasion-aware (staged chain) execution of a route set with all occasion draws at zero must
/// reproduce the ordinary closed-form kernel on the same subject, an independent algorithm (matrix
/// exponential of the explicit stage chain with a constant-inflow column, against the spectral
/// convolution).
#[test]
fn the_staged_chain_carries_intravenous_doses_into_central() {
    let mut document = fixture(ONE);
    document["scientific_model"]["random_effects"]
        .as_array_mut()
        .unwrap()
        .push(
            json!({"id": "IOV", "effects": ["KAPPA_KTR"], "covariance": [[0.04]],
            "level": {"occasion": {"trigger": {"kind": "dose"},
                "sharing": {"mode": "independent"}, "before_first_boundary": "own_occasion"}}}),
        );
    for parameter in document["scientific_model"]["individual_parameters"]
        .as_array_mut()
        .unwrap()
    {
        if parameter["id"] == "KTR_i" {
            parameter["expression"] = json!({"op": "multiply", "args": [
                {"op": "fixed", "id": "KTR"},
                {"op": "exp", "arg": {"op": "add", "args": [
                    {"op": "random_effect", "id": "ETA_KTR"},
                    {"op": "random_effect", "id": "KAPPA_KTR"}]}}]});
        }
    }
    let occasion_model = plan_of(&document);
    let ordinary = routed(ONE);
    let subject = design(&[
        dose(0.0, Iv),
        Dose {
            finite: Some(4.0),
            ..dose(2.5, Iv)
        },
        dose(5.0, Ev),
        dose(11.0, Iv),
    ]);
    let schedule = build_subject_schedule(
        occasion_model
            .occasion_block
            .as_ref()
            .unwrap()
            .observed_rule("test")
            .unwrap(),
        &subject,
    )
    .unwrap();
    // [eta (3); kappa per occasion group]; kappas at zero.
    let latent = vec![0.0; occasion_model.eta_dimension() + schedule.group_count()];
    let staged =
        simulate_subject_occasion_aware(&occasion_model, &subject, &schedule, &latent, solver())
            .unwrap();
    let eta = vec![0.0; ordinary.eta_dimension()];
    let want = predictions(&ordinary, &subject, &eta);
    assert_eq!(staged.len(), want.len());
    for (g, w) in staged.iter().zip(&want) {
        assert!(
            (g.prediction - w).abs() <= 1e-8 * (1.0 + w.abs()),
            "staged {} vs closed form {w}",
            g.prediction
        );
    }
    // The occasion-aware derivative path runs on the same subject.
    simulate_subject_occasion_aware_with_joint_sensitivities(
        &occasion_model,
        &subject,
        &schedule,
        &latent,
        solver(),
    )
    .unwrap();
}
