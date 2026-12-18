//! `tsit45_jet` (issue #434): the Tsitouras 5(4) method over a physical-width jet-valued state,
//! its every step decided by the state's value alone.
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
    let jet = every_order(GenericOdeSolverMethod::Tsit45Jet);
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
    let tight = GenericOdeTolerances {
        rtol: 1e-12,
        atol: 1e-14,
        deriv_atol_factor: 1.0,
        step_budget: 1_000_000,
        ..GenericOdeSolverPolicy::default().tolerances
    };
    let jet = GenericOdeSolverPolicy {
        tolerances: tight,
        ..every_order(GenericOdeSolverMethod::Tsit45Jet)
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
        "tsit45_jet against bdf at rtol 1e-12: value {:.1e}, gradient {:.1e}, fourth order {:.1e}",
        worst[0], worst[1], worst[2]
    );
    assert!(worst[0] < 1e-8, "value {:e}", worst[0]);
    assert!(worst[1] < 1e-7, "gradient {:e}", worst[1]);
    assert!(worst[2] < 1e-5, "fourth order {:e}", worst[2]);
}
