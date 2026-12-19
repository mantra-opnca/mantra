//! The explicit jet steppers' lane loop (issue #437): one subject at several points, each point a
//! lane with its own steps. Every lane's result is the per-subject function's, bit for bit.
use std::sync::Arc;

use mantra_data::SubjectEvents;
use mantra_engine::kernel_program::compiled::Interpreter;
use mantra_engine::kernel_program::tape_program::TapePrograms;
use mantra_model::{
    ExecutableModelPlan, GenericOdeBackendChoice, GenericOdeSolverMethod, GenericOdeSolverPolicy,
};

const CASES: [&str; 2] = ["mm_oral_ode", "warfarin_ode_laplace"];

fn root() -> &'static str {
    concat!(env!("CARGO_MANIFEST_DIR"), "/../../")
}

fn case(name: &str) -> (ExecutableModelPlan, Vec<SubjectEvents>) {
    let read = |file: &str| {
        std::fs::read(format!(
            "{}validation/ferx/cases/{name}/mantra/{file}",
            root()
        ))
        .unwrap()
    };
    let plan = mantra_model::load_model_package(&read("model.template.json"))
        .unwrap()
        .package
        .compile()
        .unwrap();
    let document = mantra_data::load_event_document(&read("events.json"))
        .unwrap()
        .document;
    let subjects = mantra_data::compile_event_document(&document)
        .unwrap()
        .subjects;
    (plan, subjects)
}

fn policy(method: GenericOdeSolverMethod) -> GenericOdeSolverPolicy {
    GenericOdeSolverPolicy {
        value_only: method,
        first_order: method,
        second_order: method,
        higher_order: method,
        backend: GenericOdeBackendChoice::Integrator,
        ..GenericOdeSolverPolicy::default()
    }
}

/// Points spread enough that the lanes take different steps.
fn points(q: usize, count: usize) -> Vec<Vec<f64>> {
    (0..count)
        .map(|k| {
            (0..q)
                .map(|j| {
                    0.45 * (k as f64 - 0.5 * count as f64) / count as f64 * (1.0 + j as f64 * 0.3)
                })
                .collect()
        })
        .collect()
}

fn bits(result: &(f64, Vec<f64>, Vec<Vec<f64>>)) -> Vec<u64> {
    std::iter::once(result.0)
        .chain(result.1.iter().copied())
        .chain(result.2.iter().flatten().copied())
        .map(f64::to_bits)
        .collect()
}

/// Whether the recorded right-hand-side programs are in force (`Tsit45Jet` runs its flat drive,
/// and so its lanes, only under them), and the run.
fn under_programs<R>(programs: bool, run: impl FnOnce() -> R) -> R {
    if programs {
        TapePrograms::new(Arc::new(Interpreter)).run(run)
    } else {
        run()
    }
}

#[test]
fn every_lane_is_the_per_subject_function_to_the_bit() {
    under_programs(true, || every_lane_bitwise(true));
    under_programs(false, || every_lane_bitwise(false));
}

fn every_lane_bitwise(programs: bool) {
    for name in CASES {
        let (plan, subjects) = case(name);
        let q = plan.eta_dimension();
        for method in [
            GenericOdeSolverMethod::Tsit45Jet,
            GenericOdeSolverMethod::Vern7Jet,
        ] {
            let solver = policy(method);
            for subject in subjects.iter().take(3) {
                let etas = points(q, 5);
                let refs: Vec<&[f64]> = etas.iter().map(Vec::as_slice).collect();
                for lanes in [2, 4, 8] {
                    for with_prior in [true, false] {
                        let (found, in_lanes) = if with_prior {
                            mantra_engine::lane_passes::conditional_nll_joint_gradient_hessians_at(
                                &plan, subject, &refs, lanes, solver,
                            )
                        } else {
                            mantra_engine::lane_passes::observation_nll_joint_gradient_hessians_at(
                                &plan, subject, &refs, lanes, solver,
                            )
                        };
                        // `Tsit45Jet` with no program takes its carrier drive, which no lane mirrors.
                        let expected = if method == GenericOdeSolverMethod::Tsit45Jet && !programs {
                            0
                        } else {
                            etas.len() - usize::from(etas.len() % lanes == 1)
                        };
                        assert_eq!(
                            in_lanes, expected,
                            "{name} {method:?} {lanes} lanes: every group of two or more points \
                             runs in lanes"
                        );
                        for (eta, found) in etas.iter().zip(found) {
                            let single = if with_prior {
                                mantra_engine::conditional_nll_joint_gradient_hessian(
                                    &plan, subject, eta, solver,
                                )
                            } else {
                                mantra_engine::observation_nll_joint_gradient_hessian(
                                    &plan, subject, eta, solver,
                                )
                            };
                            assert_eq!(
                                bits(&found.unwrap()),
                                bits(&single.unwrap()),
                                "{name} {method:?} {lanes} lanes at {eta:?}"
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn the_lanes_take_their_own_steps() {
    // Lanes that shared one step sequence would all finish in the same round: the busy slots
    // would be every slot.
    let (plan, subjects) = case("mm_oral_ode");
    let solver = policy(GenericOdeSolverMethod::Vern7Jet);
    let etas = points(plan.eta_dimension(), 4);
    let refs: Vec<&[f64]> = etas.iter().map(Vec::as_slice).collect();
    let (_, slots_before, busy_before) = mantra_engine::lane_drive_statistics();
    let (_, in_lanes) = mantra_engine::lane_passes::conditional_nll_joint_gradient_hessians_at(
        &plan,
        &subjects[0],
        &refs,
        4,
        solver,
    );
    let (_, slots, busy) = mantra_engine::lane_drive_statistics();
    assert_eq!(in_lanes, 4);
    assert!(busy - busy_before < slots - slots_before);
}

#[test]
fn a_lane_that_fails_fails_alone_as_its_own_solve_does() {
    let (plan, subjects) = case("mm_oral_ode");
    let solver = policy(GenericOdeSolverMethod::Vern7Jet);
    let q = plan.eta_dimension();
    let mut etas = points(q, 4);
    // A random effect whose individual value overflows: that point's solve refuses it.
    etas[1] = vec![800.0; q];
    let refs: Vec<&[f64]> = etas.iter().map(Vec::as_slice).collect();
    let (found, in_lanes) = mantra_engine::lane_passes::conditional_nll_joint_gradient_hessians_at(
        &plan,
        &subjects[0],
        &refs,
        4,
        solver,
    );
    assert_eq!(in_lanes, 4);
    for (eta, found) in etas.iter().zip(found) {
        let single =
            mantra_engine::conditional_nll_joint_gradient_hessian(&plan, &subjects[0], eta, solver);
        match (found, single) {
            (Ok(found), Ok(single)) => assert_eq!(bits(&found), bits(&single)),
            (Err(found), Err(single)) => assert_eq!(found.to_string(), single.to_string()),
            (found, single) => panic!("{found:?} against {single:?}"),
        }
    }
    let failed = mantra_engine::conditional_nll_joint_gradient_hessian(
        &plan,
        &subjects[0],
        &etas[1],
        solver,
    );
    assert!(failed.is_err(), "the point chosen to fail fails on its own");
}

#[test]
fn a_plan_outside_the_loop_runs_each_point_on_its_own() {
    // `bdf` is not an explicit jet stepper: the loop does not take it, and nothing runs in lanes.
    let (plan, subjects) = case("mm_oral_ode");
    let solver = policy(GenericOdeSolverMethod::Bdf);
    let etas = points(plan.eta_dimension(), 3);
    let refs: Vec<&[f64]> = etas.iter().map(Vec::as_slice).collect();
    let (found, in_lanes) = mantra_engine::lane_passes::conditional_nll_joint_gradient_hessians_at(
        &plan,
        &subjects[0],
        &refs,
        4,
        solver,
    );
    assert_eq!(in_lanes, 0);
    for (eta, found) in etas.iter().zip(found) {
        let single =
            mantra_engine::conditional_nll_joint_gradient_hessian(&plan, &subjects[0], eta, solver);
        assert_eq!(bits(&found.unwrap()), bits(&single.unwrap()));
    }
}
