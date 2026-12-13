//! A `matrix_exponential` component with `routes` (issue #259, stage 4): each route lands in its
//! own compartment. The legacy `dose_compartment` declaration is the oracle: an intravenous dose
//! into the route set equals a legacy model dosed in the intravenous route's compartment, an
//! extravascular dose equals a legacy model dosed in the extravascular route's compartment, and a
//! mixed subject is their superposition (the system is linear).

use mantra_data::{compile_events, DoseAdministration, EventKind, EventRecord, SubjectEvents};
use mantra_engine::{simulate_subject, simulate_subject_with_sensitivities};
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

fn legacy(compartment: &str) -> Value {
    let mut document = fixture("parent_metabolite_multi_route.model.json");
    let component = &mut document["scientific_model"]["components"][0];
    component.as_object_mut().unwrap().remove("routes");
    component["dose_compartment"] = json!(compartment);
    document
}

fn eta(plan: &ExecutableModelPlan) -> Vec<f64> {
    (0..plan.eta_dimension())
        .map(|i| 0.05 * math::sin(i as f64 + 1.0))
        .collect()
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

fn design(doses: &[(f64, DoseAdministration, Option<f64>)]) -> SubjectEvents {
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
    for (i, time) in [1.0, 4.0, 9.0, 14.0, 24.0, 40.0].iter().enumerate() {
        records.push(record(
            doses.len() + i,
            *time,
            EventKind::Observation { value: 1.0 },
        ));
    }
    compile_events(&records).unwrap().subjects.remove(0)
}

fn predictions(plan: &ExecutableModelPlan, subject: &SubjectEvents) -> Vec<f64> {
    simulate_subject(plan, subject, &eta(plan), GenericOdeSolverPolicy::default())
        .unwrap()
        .iter()
        .map(|p| p.prediction)
        .collect()
}

#[test]
fn each_route_lands_in_its_own_compartment_and_a_crossover_superposes() {
    // Wrong implementation caught: both routes landing in one compartment (the legacy
    // `dose_compartment`), the routes swapped, or a finite dose ignoring its route.
    let routed = plan_of(&fixture("parent_metabolite_multi_route.model.json"));
    let iv_legacy = plan_of(&legacy("CentralParent"));
    let oral_legacy = plan_of(&legacy("Gut"));
    for (route, legacy_plan, tag) in [(Iv, &iv_legacy, Iv), (Ev, &oral_legacy, Iv)] {
        // The legacy model accepts the intravenous tag into its one compartment; the route set
        // takes the same dose as the route under test.
        let routed_design = design(&[(0.0, route, None)]);
        let legacy_design = design(&[(0.0, tag, None)]);
        assert_eq!(
            predictions(&routed, &routed_design),
            predictions(legacy_plan, &legacy_design),
            "{route:?}"
        );
        let finite_routed = design(&[(0.0, route, Some(20.0))]);
        let finite_legacy = design(&[(0.0, tag, Some(20.0))]);
        assert_eq!(
            predictions(&routed, &finite_routed),
            predictions(legacy_plan, &finite_legacy),
            "finite {route:?}"
        );
    }
    let mixed = design(&[(0.0, Iv, None), (6.0, Ev, Some(25.0))]);
    let iv_only = predictions(&iv_legacy, &design(&[(0.0, Iv, None)]));
    let oral_only = predictions(&oral_legacy, &design(&[(6.0, Iv, Some(25.0))]));
    for ((got, a), b) in predictions(&routed, &mixed)
        .iter()
        .zip(&iv_only)
        .zip(&oral_only)
    {
        assert!((got - (a + b)).abs() < 1e-10, "{got} vs {}", a + b);
    }
    assert!(oral_only.iter().any(|v| *v > 1e-3));
    // The two routes really differ: a swap would change the answer.
    assert_ne!(
        predictions(&routed, &design(&[(0.0, Iv, None)])),
        predictions(&routed, &design(&[(0.0, Ev, None)]))
    );
}

#[test]
fn first_order_sensitivities_follow_the_route() {
    let routed = plan_of(&fixture("parent_metabolite_multi_route.model.json"));
    let oral_legacy = plan_of(&legacy("Gut"));
    let eta = eta(&routed);
    let solver = GenericOdeSolverPolicy::default();
    let got =
        simulate_subject_with_sensitivities(&routed, &design(&[(0.0, Ev, None)]), &eta, solver)
            .unwrap();
    let want = simulate_subject_with_sensitivities(
        &oral_legacy,
        &design(&[(0.0, Iv, None)]),
        &eta,
        solver,
    )
    .unwrap();
    for (got, want) in got.iter().zip(&want) {
        assert_eq!(got.eta_derivatives, want.eta_derivatives);
        assert_eq!(got.fixed_log_derivatives, want.fixed_log_derivatives);
    }
}

#[test]
fn an_undeclared_route_is_an_explicit_error_and_the_forms_are_exclusive() {
    let only_iv = |routes: Value| {
        let mut document = fixture("parent_metabolite_multi_route.model.json");
        document["scientific_model"]["components"][0]["routes"] = routes;
        document
    };
    let plan = plan_of(&only_iv(json!({"iv": {"compartment": "CentralParent"}})));
    let error = simulate_subject(
        &plan,
        &design(&[(0.0, Ev, None)]),
        &eta(&plan),
        GenericOdeSolverPolicy::default(),
    )
    .unwrap_err()
    .to_string();
    assert!(
        error.contains("extravascular instantaneous dose event"),
        "{error}"
    );
    let compile = |document: Value| {
        load_model_package(&serde_json::to_vec(&document).unwrap())
            .and_then(|loaded| loaded.package.compile())
            .map(|_| ())
            .unwrap_err()
            .to_string()
    };
    let mut both = only_iv(json!({"iv": {"compartment": "CentralParent"}}));
    both["scientific_model"]["components"][0]["dose_compartment"] = json!("Gut");
    assert!(compile(both).contains("declares both `dose_compartment` and `routes`"));
    let mut neither = only_iv(json!({}));
    neither["scientific_model"]["components"][0]
        .as_object_mut()
        .unwrap()
        .remove("routes");
    assert!(compile(neither).contains("must declare `dose_compartment` or `routes`"));
    assert!(compile(only_iv(json!({}))).contains("must declare at least one route"));
    assert!(compile(only_iv(json!({"iv": {"compartment": "Nowhere"}})))
        .contains("not in declared compartments"));
    // Older schema versions cannot carry a route set.
    let mut document = fixture("parent_metabolite_multi_route.model.json");
    document["schema_version"] = json!("mantra.model-package/v1alpha4");
    assert!(compile(document).contains("cannot declare a dose-route set"));
}
