//! `tsit45_jet` (issue #434) and `vern7_jet` (issue #437): the Tsitouras 5(4) and Verner 7(6)
//! pairs over a physical-width jet-valued state, every step decided by the state's value alone.
use mantra_data::SubjectEvents;
use mantra_engine::covariates::{bind_series_backed_covariates, bind_subject_covariates};
use mantra_model::{
    ExecutableModelPlan, GenericOdeSolverMethod, GenericOdeSolverPolicy, GenericOdeTolerances,
    GradingPolicy,
};

const CASES: [(&str, &str); 3] = [
    (
        "fixtures/one_compartment_iv_bolus_michaelis_menten.model.json",
        "fixtures/one_compartment_iv_bolus_michaelis_menten.events.json",
    ),
    (
        "validation/ferx/cases/mm_oral_ode/mantra/model.template.json",
        "validation/ferx/cases/mm_oral_ode/mantra/events.json",
    ),
    (
        "fixtures/neural_hybrid_ode.model.json",
        "fixtures/neural_hybrid_ode.events.json",
    ),
];

fn case(model_file: &str, events_file: &str) -> (ExecutableModelPlan, Vec<SubjectEvents>) {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../");
    let read = |path: &str| std::fs::read(format!("{root}{path}")).unwrap();
    let plan = mantra_model::load_model_package(&read(model_file))
        .unwrap()
        .package
        .compile()
        .unwrap();
    let document = mantra_data::load_event_document(&read(events_file))
        .unwrap()
        .document;
    let population = mantra_data::compile_event_document(&document).unwrap();
    let plan = bind_series_backed_covariates(plan, &population.declarations).unwrap();
    (plan, population.subjects)
}

fn eta(plan: &ExecutableModelPlan) -> Vec<f64> {
    (0..plan.eta_dimension())
        .map(|k| 0.15 * if k % 2 == 0 { 1.0 } else { -1.0 } * (1.0 + 0.1 * k as f64))
        .collect()
}

/// The joint carrier's literal shape: `p + q` coordinates of which the `p` fixed ones are
/// theta-typed.
fn literals(plan: &ExecutableModelPlan) -> Vec<(usize, usize)> {
    let p = plan.fixed_parameter_ids.len();
    vec![(p + plan.eta_dimension(), p)]
}

fn every_order(method: GenericOdeSolverMethod) -> GenericOdeSolverPolicy {
    GenericOdeSolverPolicy {
        value_only: method,
        first_order: method,
        second_order: method,
        higher_order: method,
        ..GenericOdeSolverPolicy::default()
    }
}

/// The value solve and the first-, second-, third- and fourth-order solves take the same steps,
/// so every prediction's value is one number, to the bit, whichever order computed it. Under the
/// default `bdf` the orders differ in the value (each order's augmented error test chooses its
/// own steps), which the control below shows.
#[test]
fn every_order_under_tsit45_jet_computes_one_value() {
    every_order_computes_one_value(GenericOdeSolverMethod::Tsit45Jet);
}

#[test]
fn every_order_under_vern7_jet_computes_one_value() {
    every_order_computes_one_value(GenericOdeSolverMethod::Vern7Jet);
}

fn every_order_computes_one_value(method: GenericOdeSolverMethod) {
    let jet = every_order(method);
    let mut compared = 0usize;
    let mut bdf_differs = false;
    for (model_file, events_file) in CASES {
        let (plan, subjects) = case(model_file, events_file);
        let eta = eta(&plan);
        for subject in subjects.iter().take(4) {
            let bound = bind_subject_covariates(&plan, subject).unwrap();
            let model = bound.as_ref().unwrap_or(&plan);
            let orders = |solver: GenericOdeSolverPolicy| -> Vec<Vec<u64>> {
                let value: Vec<u64> = mantra_engine::simulate_subject(model, subject, &eta, solver)
                    .unwrap()
                    .iter()
                    .map(|p| p.prediction.to_bits())
                    .collect();
                let first: Vec<u64> = mantra_engine::simulate_subject_with_sensitivities(
                    model, subject, &eta, solver,
                )
                .unwrap()
                .iter()
                .map(|p| p.prediction.prediction.to_bits())
                .collect();
                let second: Vec<u64> =
                    mantra_engine::simulate_subject_with_joint_second_order_sensitivities(
                        model, subject, &eta, solver,
                    )
                    .unwrap()
                    .iter()
                    .map(|p| p.prediction.prediction.to_bits())
                    .collect();
                // A graded pass builds its literals in its carrier's shape, as every production
                // pass does (`subject_axis::in_turn`).
                let higher = |grading| -> Vec<u64> {
                    mantra_model::with_graded_literals(grading, &literals(model), || {
                        if grading == GradingPolicy::Gradient {
                            mantra_engine::simulate_subject_with_joint_third_order_sensitivities(
                                model, subject, &eta, grading, solver,
                            )
                        } else {
                            mantra_engine::simulate_subject_with_joint_higher_order_sensitivities(
                                model, subject, &eta, grading, solver,
                            )
                        }
                    })
                    .unwrap()
                    .iter()
                    .map(|p| p.prediction.prediction.to_bits())
                    .collect()
                };
                vec![
                    value,
                    first,
                    second,
                    higher(GradingPolicy::Gradient),
                    higher(GradingPolicy::Hessian),
                ]
            };
            let under_jet = orders(jet);
            for (order, bits) in under_jet.iter().enumerate().skip(1) {
                assert_eq!(
                    bits, &under_jet[0],
                    "{model_file}: order {order}'s values are not the value solve's"
                );
            }
            compared += 1;
            let under_bdf = orders(every_order(GenericOdeSolverMethod::Bdf));
            bdf_differs |= under_bdf.iter().any(|bits| bits != &under_bdf[0]);
        }
    }
    assert!(compared >= 9, "{compared} subjects compared");
    assert!(
        bdf_differs,
        "the control: bdf's orders gave one value everywhere"
    );
}

/// At tight tolerances the method's predictions and their fourth-order derivatives are diffsol's
/// `bdf` ones (an independent implementation of another method) to within what the tolerances
/// leave: the stepper integrates the system it is given.
#[test]
fn tsit45_jet_at_tight_tolerances_is_bdf_at_tight_tolerances() {
    at_tight_tolerances_is_bdf(GenericOdeSolverMethod::Tsit45Jet);
}

#[test]
fn vern7_jet_at_tight_tolerances_is_bdf_at_tight_tolerances() {
    at_tight_tolerances_is_bdf(GenericOdeSolverMethod::Vern7Jet);
}

fn at_tight_tolerances_is_bdf(method: GenericOdeSolverMethod) {
    let tight = GenericOdeTolerances {
        rtol: 1e-12,
        atol: 1e-14,
        deriv_atol_factor: 1.0,
        step_budget: 1_000_000,
        ..GenericOdeSolverPolicy::default().tolerances
    };
    let jet = GenericOdeSolverPolicy {
        tolerances: tight,
        ..every_order(method)
    };
    let bdf = GenericOdeSolverPolicy {
        tolerances: tight,
        ..every_order(GenericOdeSolverMethod::Bdf)
    };
    let mut worst = [0.0f64; 3];
    for (model_file, events_file) in CASES {
        let (plan, subjects) = case(model_file, events_file);
        let eta = eta(&plan);
        for subject in subjects.iter().take(3) {
            let bound = bind_subject_covariates(&plan, subject).unwrap();
            let model = bound.as_ref().unwrap_or(&plan);
            let run = |solver| {
                mantra_model::with_graded_literals(GradingPolicy::Hessian, &literals(model), || {
                    mantra_engine::simulate_subject_with_joint_higher_order_sensitivities(
                        model,
                        subject,
                        &eta,
                        GradingPolicy::Hessian,
                        solver,
                    )
                })
                .unwrap()
            };
            let (a, b) = (run(jet), run(bdf));
            // Each order against its largest entry over the subject's records: a prediction near
            // zero (before an oral dose is absorbed) has no relative error of its own.
            let largest = |entries: &mut dyn Iterator<Item = f64>| {
                entries.fold(0.0f64, |m, v| m.max(v.abs())).max(1e-300)
            };
            let values = largest(&mut b.iter().map(|p| p.dual.value));
            let gradients = largest(&mut b.iter().flat_map(|p| p.dual.d1.clone()));
            let fourth = largest(&mut b.iter().flat_map(|p| p.dual.d4.as_packed_slice().to_vec()));
            for (a, b) in a.iter().zip(&b) {
                let (a, b) = (&a.dual, &b.dual);
                worst[0] = worst[0].max((a.value - b.value).abs() / values);
                for (x, y) in a.d1.iter().zip(&b.d1) {
                    worst[1] = worst[1].max((x - y).abs() / gradients);
                }
                for (x, y) in a.d4.as_packed_slice().iter().zip(b.d4.as_packed_slice()) {
                    worst[2] = worst[2].max((x - y).abs() / fourth);
                }
            }
        }
    }
    eprintln!(
        "{method:?} against bdf at rtol 1e-12: value {:.1e}, gradient {:.1e}, fourth order {:.1e}",
        worst[0], worst[1], worst[2]
    );
    assert!(worst[0] < 1e-8, "value {:e}", worst[0]);
    assert!(worst[1] < 1e-7, "gradient {:e}", worst[1]);
    assert!(worst[2] < 1e-5, "fourth order {:e}", worst[2]);
}

/// The measured order of each pair against a closed form: the two-compartment intravenous
/// `generic_ode`, affine in its state, whose matrix exponential (`GenericOdeBackendChoice::Auto`)
/// is the exact solution, read once a day after the dose so no step is cut short to land on a
/// record. On the integrator, over a tolerance ladder, the prediction's error falls as the number
/// of accepted steps to a power. Where the solution decays, local errors do not accumulate and the
/// power is about `p + 1` (measured 5.9 for Tsitouras 5(4), 9.4 for Verner 7(6), which takes few
/// steps). The weights' order conditions are checked exactly
/// (`explicit_flat::tests::the_vern7_weights_meet_their_order_conditions`); this checks that the
/// drive steps each tableau as written, which a wrong weight or a stage evaluated at the wrong
/// point fails by several orders.
#[test]
fn each_pair_converges_at_its_order_against_the_closed_form() {
    let (plan, _) = case(
        "fixtures/two_compartment_iv_bolus.model.json",
        "fixtures/two_compartment_iv_bolus.events.json",
    );
    // One dose and one record a day later: the steps are the controller's alone, none cut short
    // to land on a record.
    let document = serde_json::json!({
        "schema_version": "mantra.events/v1alpha3",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "records": [
            {"subject": "1", "time": 0.0, "order": 0, "source_row": 0, "kind": "bolus_dose",
             "amount": 100.0},
            {"subject": "1", "time": 24.0, "order": null, "source_row": 1, "kind": "observation",
             "value": 1.0}
        ]
    });
    let document = mantra_data::load_event_document(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .document;
    let subjects = mantra_data::compile_event_document(&document)
        .unwrap()
        .subjects;
    let subject = &subjects[0];
    let eta = eta(&plan);
    let exact: Vec<f64> =
        mantra_engine::simulate_subject(&plan, subject, &eta, GenericOdeSolverPolicy::default())
            .unwrap()
            .iter()
            .map(|p| p.prediction)
            .collect();
    let scale = exact.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let slope = |method: GenericOdeSolverMethod| {
        let mut points = Vec::new();
        for rtol in [1e-6, 1e-7, 1e-8, 1e-9, 1e-10, 1e-11] {
            let policy = GenericOdeSolverPolicy {
                tolerances: GenericOdeTolerances {
                    rtol,
                    atol: rtol * 1e-3,
                    step_budget: 1_000_000,
                    ..GenericOdeSolverPolicy::default().tolerances
                },
                backend: mantra_model::GenericOdeBackendChoice::Integrator,
                ..every_order(method)
            };
            let (rows, recorder) = mantra_engine::telemetry::record(|| {
                mantra_engine::simulate_subject(&plan, subject, &eta, policy).unwrap()
            });
            let steps: u64 = recorder
                .snapshot()
                .by_order
                .iter()
                .map(|order| order.steps)
                .sum();
            let error = rows
                .iter()
                .zip(&exact)
                .fold(0.0f64, |m, (p, e)| m.max((p.prediction - e).abs()))
                / scale;
            points.push((
                mantra_types::math::ln(steps as f64),
                mantra_types::math::ln(error),
            ));
        }
        // The least-squares slope of log error on log steps.
        let n = points.len() as f64;
        let (mx, my) = (
            points.iter().map(|p| p.0).sum::<f64>() / n,
            points.iter().map(|p| p.1).sum::<f64>() / n,
        );
        let sxy: f64 = points.iter().map(|p| (p.0 - mx) * (p.1 - my)).sum();
        let sxx: f64 = points.iter().map(|p| (p.0 - mx).powi(2)).sum();
        -sxy / sxx
    };
    let tsit5 = slope(GenericOdeSolverMethod::Tsit45Jet);
    let vern7 = slope(GenericOdeSolverMethod::Vern7Jet);
    eprintln!("measured order: tsit45_jet {tsit5:.2}, vern7_jet {vern7:.2}");
    assert!((4.5..7.0).contains(&tsit5), "tsit45_jet order {tsit5}");
    assert!((7.0..11.0).contains(&vern7), "vern7_jet order {vern7}");
    assert!(
        vern7 > tsit5 + 2.0,
        "vern7_jet {vern7} against tsit45_jet {tsit5}"
    );
}

/// The jet right-hand side carries no transit input: `vern7_jet` refuses transit dosing by name.
#[test]
fn vern7_jet_refuses_transit_dosing_by_name() {
    let (plan, subjects) = case(
        "fixtures/generic_ode_transit_fixed_n.model.json",
        "fixtures/generic_ode_transit_nonlinear.events.json",
    );
    let eta = eta(&plan);
    let error = mantra_engine::simulate_subject(
        &plan,
        &subjects[0],
        &eta,
        every_order(GenericOdeSolverMethod::Vern7Jet),
    )
    .unwrap_err()
    .to_string();
    assert!(
        error.contains("Vern7Jet") && error.contains("transit"),
        "{error}"
    );
}
