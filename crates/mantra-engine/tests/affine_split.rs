//! The declared affine split (issue #437, `GenericOdeBackendChoice::AffineSplit`): a `generic_ode`
//! component's feed-forward affine block solved in closed form by the matrix exponential, the rest
//! integrated by an explicit jet pair with the block as a known input.
use mantra_data::SubjectEvents;
use mantra_model::{
    ExecutableModelPlan, GenericOdeBackendChoice, GenericOdeSolverMethod, GenericOdeSolverPolicy,
    GenericOdeTolerances, GradingPolicy,
};
use mantra_types::MantraError;

const MM_ORAL: &str = "validation/ferx/cases/mm_oral_ode/mantra/model.template.json";
const MM_ORAL_EVENTS: &str = "validation/ferx/cases/mm_oral_ode/mantra/events.json";

fn root() -> &'static str {
    concat!(env!("CARGO_MANIFEST_DIR"), "/../../")
}

fn compile(package: &[u8]) -> ExecutableModelPlan {
    mantra_model::load_model_package(package)
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn plan(model_file: &str) -> ExecutableModelPlan {
    compile(&std::fs::read(format!("{}{model_file}", root())).unwrap())
}

/// The Michaelis-Menten oral model observed in its depot: the block itself.
fn depot_observed() -> ExecutableModelPlan {
    let mut package: serde_json::Value =
        serde_json::from_slice(&std::fs::read(format!("{}{MM_ORAL}", root())).unwrap()).unwrap();
    package["scientific_model"]["endpoints"][0]["prediction"] =
        serde_json::json!({"compartment": {"id": "Depot"}});
    compile(&serde_json::to_vec(&package).unwrap())
}

fn subjects(events: &serde_json::Value) -> Vec<SubjectEvents> {
    let document = mantra_data::load_event_document(&serde_json::to_vec(events).unwrap())
        .unwrap()
        .document;
    mantra_data::compile_event_document(&document)
        .unwrap()
        .subjects
}

fn mm_subjects() -> Vec<SubjectEvents> {
    let events: serde_json::Value =
        serde_json::from_slice(&std::fs::read(format!("{}{MM_ORAL_EVENTS}", root())).unwrap())
            .unwrap();
    subjects(&events)
}

fn policy(
    method: GenericOdeSolverMethod,
    backend: GenericOdeBackendChoice,
) -> GenericOdeSolverPolicy {
    GenericOdeSolverPolicy {
        value_only: method,
        first_order: method,
        second_order: method,
        higher_order: method,
        backend,
        ..GenericOdeSolverPolicy::default()
    }
}

fn eta(plan: &ExecutableModelPlan) -> Vec<f64> {
    (0..plan.eta_dimension())
        .map(|k| 0.15 * if k % 2 == 0 { 1.0 } else { -1.0 })
        .collect()
}

fn literals(plan: &ExecutableModelPlan) -> Vec<(usize, usize)> {
    let p = plan.fixed_parameter_ids.len();
    vec![(p + plan.eta_dimension(), p)]
}

fn fourth_order(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    solver: GenericOdeSolverPolicy,
) -> Vec<mantra_model::HigherOrderDual> {
    let eta = eta(plan);
    mantra_model::with_graded_literals(GradingPolicy::Hessian, &literals(plan), || {
        mantra_engine::simulate_subject_with_joint_higher_order_sensitivities(
            plan,
            subject,
            &eta,
            GradingPolicy::Hessian,
            solver,
        )
    })
    .unwrap()
    .into_iter()
    .map(|p| p.dual)
    .collect()
}

/// Inspect-level: compilation finds the depot as the Michaelis-Menten oral model's block.
#[test]
fn the_oral_michaelis_menten_model_splits_off_its_depot() {
    let plan = plan(MM_ORAL);
    let split = plan
        .generic_ode_affine_split()
        .unwrap()
        .split()
        .expect("the depot feeds the central compartment and reads nothing else");
    assert_eq!(split.upstream, vec![0]);
}

/// The block is its closed form to rounding at every order, where the integrator at the same
/// tolerance is off by its tolerance: `Depot(t) = D exp(-KA t)` after a bolus, its derivatives
/// those of the closed form. Read through the depot as the endpoint, at a loose tolerance, so a
/// split that integrated the block (or read none of it) fails by orders.
#[test]
fn the_block_is_its_closed_form_at_every_order() {
    let plan = depot_observed();
    let subjects = mm_subjects();
    let loose = GenericOdeTolerances {
        rtol: 1e-4,
        atol: 1e-6,
        ..GenericOdeTolerances::default()
    };
    let mut worst = [0.0f64; 2];
    for method in [
        GenericOdeSolverMethod::Tsit45Jet,
        GenericOdeSolverMethod::Vern7Jet,
    ] {
        for subject in subjects.iter().take(3) {
            let exact = fourth_order(
                &plan,
                subject,
                GenericOdeSolverPolicy {
                    tolerances: GenericOdeTolerances {
                        rtol: 1e-13,
                        atol: 1e-15,
                        step_budget: 1_000_000,
                        ..GenericOdeTolerances::default()
                    },
                    ..policy(
                        GenericOdeSolverMethod::Bdf,
                        GenericOdeBackendChoice::Integrator,
                    )
                },
            );
            let split = fourth_order(
                &plan,
                subject,
                GenericOdeSolverPolicy {
                    tolerances: loose,
                    ..policy(method, GenericOdeBackendChoice::AffineSplit)
                },
            );
            let integrated = fourth_order(
                &plan,
                subject,
                GenericOdeSolverPolicy {
                    tolerances: loose,
                    ..policy(method, GenericOdeBackendChoice::Integrator)
                },
            );
            let scale = exact.iter().fold(0.0f64, |m, d| m.max(d.value.abs()));
            for ((s, i), e) in split.iter().zip(&integrated).zip(&exact) {
                worst[0] = worst[0].max((s.value - e.value).abs() / scale);
                worst[1] = worst[1].max((i.value - e.value).abs() / scale);
                let d4 = e.d4.as_packed_slice();
                let d4_scale = d4.iter().fold(1e-300f64, |m, v| m.max(v.abs()));
                for (x, y) in s.d4.as_packed_slice().iter().zip(d4) {
                    assert!(
                        (x - y).abs() / d4_scale < 1e-9,
                        "{method:?}: fourth-order entry {x} against the closed form's {y}"
                    );
                }
            }
        }
    }
    eprintln!(
        "depot against its closed form at rtol 1e-4: split {:.1e}, integrated {:.1e}",
        worst[0], worst[1]
    );
    assert!(worst[0] < 1e-11, "split {:e}", worst[0]);
    assert!(
        worst[1] > 1e-8,
        "the control: the integrated depot was exact ({:e})",
        worst[1]
    );
}

/// The rest of the state is integrated: at tight tolerances the split's predictions and their
/// fourth-order derivatives are `bdf`'s on the whole state, for both pairs, after a bolus and
/// during an infusion into the block (whose constant inflow takes the general exponential rather
/// than the decay of each compartment).
#[test]
fn at_tight_tolerances_the_split_is_bdf() {
    let plan = plan(MM_ORAL);
    let mut cases: Vec<SubjectEvents> = mm_subjects().into_iter().take(3).collect();
    cases.extend(subjects(&serde_json::json!({
        "schema_version": "mantra.events/v1alpha5",
        "records": [
            {"subject": "inf", "time": 0.0, "order": 0, "source_row": 0, "kind": "dose",
             "administration": "iv", "amount": 200.0, "duration": 3.0},
            {"subject": "inf", "time": 1.0, "order": null, "source_row": 1, "kind": "observation",
             "value": 4.0},
            {"subject": "inf", "time": 2.5, "order": null, "source_row": 2, "kind": "observation",
             "value": 6.0},
            {"subject": "inf", "time": 8.0, "order": null, "source_row": 3, "kind": "observation",
             "value": 3.0}
        ]
    })));
    let tight = GenericOdeTolerances {
        rtol: 1e-12,
        atol: 1e-14,
        step_budget: 1_000_000,
        ..GenericOdeTolerances::default()
    };
    for method in [
        GenericOdeSolverMethod::Tsit45Jet,
        GenericOdeSolverMethod::Vern7Jet,
    ] {
        let mut worst = [0.0f64; 3];
        for subject in &cases {
            let a = fourth_order(
                &plan,
                subject,
                GenericOdeSolverPolicy {
                    tolerances: tight,
                    ..policy(method, GenericOdeBackendChoice::AffineSplit)
                },
            );
            let b = fourth_order(
                &plan,
                subject,
                GenericOdeSolverPolicy {
                    tolerances: tight,
                    ..policy(
                        GenericOdeSolverMethod::Bdf,
                        GenericOdeBackendChoice::Integrator,
                    )
                },
            );
            let largest = |entries: &mut dyn Iterator<Item = f64>| {
                entries.fold(0.0f64, |m, v| m.max(v.abs())).max(1e-300)
            };
            let values = largest(&mut b.iter().map(|d| d.value));
            let gradients = largest(&mut b.iter().flat_map(|d| d.d1.clone()));
            let fourth = largest(&mut b.iter().flat_map(|d| d.d4.as_packed_slice().to_vec()));
            for (a, b) in a.iter().zip(&b) {
                worst[0] = worst[0].max((a.value - b.value).abs() / values);
                for (x, y) in a.d1.iter().zip(&b.d1) {
                    worst[1] = worst[1].max((x - y).abs() / gradients);
                }
                for (x, y) in a.d4.as_packed_slice().iter().zip(b.d4.as_packed_slice()) {
                    worst[2] = worst[2].max((x - y).abs() / fourth);
                }
            }
        }
        eprintln!(
            "{method:?} split against bdf at rtol 1e-12: value {:.1e}, gradient {:.1e}, fourth \
             order {:.1e}",
            worst[0], worst[1], worst[2]
        );
        assert!(worst[0] < 1e-8, "value {:e}", worst[0]);
        assert!(worst[1] < 1e-7, "gradient {:e}", worst[1]);
        assert!(worst[2] < 1e-5, "fourth order {:e}", worst[2]);
    }
}

/// The error test reads the integrated compartments alone, values only, so every order takes the
/// same steps and computes one value, to the bit.
#[test]
fn every_order_under_the_split_computes_one_value() {
    let plan = plan(MM_ORAL);
    let eta = eta(&plan);
    for method in [
        GenericOdeSolverMethod::Tsit45Jet,
        GenericOdeSolverMethod::Vern7Jet,
    ] {
        let solver = policy(method, GenericOdeBackendChoice::AffineSplit);
        for subject in mm_subjects().iter().take(3) {
            let bits =
                |values: Vec<f64>| -> Vec<u64> { values.iter().map(|v| v.to_bits()).collect() };
            let value = bits(
                mantra_engine::simulate_subject(&plan, subject, &eta, solver)
                    .unwrap()
                    .iter()
                    .map(|p| p.prediction)
                    .collect(),
            );
            let first = bits(
                mantra_engine::simulate_subject_with_sensitivities(&plan, subject, &eta, solver)
                    .unwrap()
                    .iter()
                    .map(|p| p.prediction.prediction)
                    .collect(),
            );
            let second = bits(
                mantra_engine::simulate_subject_with_joint_second_order_sensitivities(
                    &plan, subject, &eta, solver,
                )
                .unwrap()
                .iter()
                .map(|p| p.prediction.prediction)
                .collect(),
            );
            let fourth = bits(
                fourth_order(&plan, subject, solver)
                    .iter()
                    .map(|d| d.value)
                    .collect(),
            );
            assert_eq!(value, first, "{method:?}");
            assert_eq!(value, second, "{method:?}");
            assert_eq!(value, fourth, "{method:?}");
        }
    }
}

fn refusal(error: MantraError) -> String {
    match error {
        MantraError::Unsupported(message) => message,
        other => panic!("not a refusal by name: {other:?}"),
    }
}

/// Refused by name: another stepper at some order, a component with no block (affine as a
/// whole), and the checkpointed adjoint, which integrates the whole state.
#[test]
fn the_split_is_refused_by_name_where_it_does_not_run() {
    let plan = plan(MM_ORAL);
    let subject = &mm_subjects()[0];
    let eta = eta(&plan);
    let mixed = GenericOdeSolverPolicy {
        second_order: GenericOdeSolverMethod::Bdf,
        ..policy(
            GenericOdeSolverMethod::Tsit45Jet,
            GenericOdeBackendChoice::AffineSplit,
        )
    };
    let message = refusal(
        mantra_engine::simulate_subject_with_joint_second_order_sensitivities(
            &plan, subject, &eta, mixed,
        )
        .unwrap_err(),
    );
    assert!(
        message.contains("affine_split") && message.contains("second_order"),
        "{message}"
    );

    let affine = self::plan("fixtures/two_compartment_iv_bolus.model.json");
    let affine_subject = &subjects(
        &serde_json::from_slice::<serde_json::Value>(
            &std::fs::read(format!(
                "{}fixtures/two_compartment_iv_bolus.events.json",
                root()
            ))
            .unwrap(),
        )
        .unwrap(),
    )[0];
    let message = refusal(
        mantra_engine::simulate_subject(
            &affine,
            affine_subject,
            &self::eta(&affine),
            policy(
                GenericOdeSolverMethod::Tsit45Jet,
                GenericOdeBackendChoice::AffineSplit,
            ),
        )
        .unwrap_err(),
    );
    assert!(message.contains("affine in its whole state"), "{message}");

    let message = refusal(
        mantra_engine::conditional_nll_adjoint_gradient(
            &plan,
            subject,
            &eta,
            policy(
                GenericOdeSolverMethod::Tsit45Jet,
                GenericOdeBackendChoice::AffineSplit,
            ),
        )
        .unwrap_err(),
    );
    assert!(message.contains("affine_split"), "{message}");
}
