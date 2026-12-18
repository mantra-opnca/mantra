//! The Laplace closure's fourth- and third-order joint passes with their `generic_ode` tapes
//! run by the interpreter back end (issue #425), against the same passes with none installed, on
//! the `generic_ode` packages of `fixtures/`: the driver's quick check. `mantra-kernel-jit`'s
//! test of the same name holds Cranelift to the walk on every package of the repository.
//!
//! One test in its own binary: installing a back end is once per process, so the passes with
//! none are taken first, then the back end is installed, then the passes run once to queue the
//! branches they meet, and again once every queued branch has compiled.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use mantra_data::{compile_event_document, load_event_document, SubjectEvents};
use mantra_engine::kernel_program::{compiled::Interpreter, higher_order_tapes};
use mantra_model::{load_model_package, ExecutableModelPlan, GradingPolicy, RuntimePolicy};

fn fixture_directories() -> Vec<PathBuf> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    vec![root.join("fixtures")]
}

fn files(directory: &Path, suffix: &str) -> Vec<PathBuf> {
    let mut paths: Vec<_> = std::fs::read_dir(directory)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.to_string_lossy().ends_with(suffix))
        .collect();
    paths.sort();
    paths
}

fn plan(path: &Path) -> Option<ExecutableModelPlan> {
    load_model_package(&std::fs::read(path).unwrap())
        .ok()?
        .package
        .compile()
        .ok()
}

fn subjects(path: &Path) -> Option<Vec<SubjectEvents>> {
    let document = load_event_document(&std::fs::read(path).unwrap()).ok()?;
    Some(compile_event_document(&document.document).ok()?.subjects)
}

/// One pass: the carrier's entries as bits, or the error's text.
type Outcome = Result<Vec<u64>, String>;

/// Every (`generic_ode` package, first subject, effect vector, order, grading) pass, in order,
/// under the default higher-order integrator and under `tsit45_jet` (issue #434), whose drive
/// takes the same programs.
fn passes() -> Vec<(String, Outcome)> {
    let default = RuntimePolicy::default().generic_ode_solver;
    let jet = mantra_model::GenericOdeSolverPolicy {
        higher_order: mantra_model::GenericOdeSolverMethod::Tsit45Jet,
        ..default
    };
    [default, jet]
        .into_iter()
        .flat_map(|solver| {
            let name = format!("{:?}", solver.higher_order);
            passes_under(solver)
                .into_iter()
                .map(move |(pass, outcome)| (format!("{name} {pass}"), outcome))
        })
        .collect()
}

fn passes_under(solver: mantra_model::GenericOdeSolverPolicy) -> Vec<(String, Outcome)> {
    let mut outcomes = Vec::new();
    for directory in fixture_directories() {
        let events: Vec<_> = files(&directory, ".events.json")
            .iter()
            .filter_map(|path| subjects(path))
            .collect();
        for model in files(&directory, ".model.json") {
            let Some(plan) = plan(&model) else { continue };
            if plan.ode_tape_leaf_ids().is_none() {
                continue;
            }
            let q = plan.eta_ids.len();
            // The first subject of the first event document the package scores.
            let Some(subject) =
                events
                    .iter()
                    .filter_map(|subjects| subjects.first())
                    .find(|subject| {
                        mantra_engine::observation_nll_at_eta(&plan, subject, &vec![0.0; q], solver)
                            .is_ok()
                    })
            else {
                continue;
            };
            for scale in [0.31] {
                let eta: Vec<f64> = (0..q)
                    .map(|k| scale * (1.0 + 0.37 * k as f64) * if k % 2 == 0 { 1.0 } else { -1.0 })
                    .collect();
                let p = plan.fixed_parameter_ids.len();
                let r = plan.residual_parameter_count();
                // Dense literals, and the graded ones a Laplace closure builds its pass under
                // (`laplace_literal_shapes`).
                for (order, graded) in [(4, false), (3, false), (4, true), (3, true)] {
                    let policy = if order == 4 {
                        GradingPolicy::Hessian
                    } else {
                        GradingPolicy::Gradient
                    };
                    let literals: &[(usize, usize)] = if graded {
                        &[(p + q, p), (p + r + q, p + r)]
                    } else {
                        &[]
                    };
                    let pass = mantra_model::with_graded_literals(policy, literals, || {
                        if order == 4 {
                            mantra_engine::conditional_nll_joint_higher_order_derivatives(
                                &plan,
                                subject,
                                &eta,
                                GradingPolicy::Hessian,
                                solver,
                            )
                        } else {
                            mantra_engine::conditional_nll_joint_third_order_derivatives(
                                &plan,
                                subject,
                                &eta,
                                GradingPolicy::Gradient,
                                solver,
                            )
                        }
                    });
                    let outcome = pass
                        .map(|jet| {
                            let mut entries = Vec::new();
                            jet.push_entries(&mut entries);
                            entries.iter().map(|entry| entry.to_bits()).collect()
                        })
                        .map_err(|error| error.to_string());
                    outcomes.push((
                        format!("{model:?} order {order} graded {graded} eta {scale}"),
                        outcome,
                    ));
                }
            }
        }
    }
    outcomes
}

/// Fails for a program that differs from the walk at any entry, and for a closure that writes a
/// program's derivatives to the wrong compartment.
#[test]
fn a_higher_order_solve_with_interpreted_tapes_is_the_walks_to_the_bit() {
    let engine = passes();
    assert_eq!(higher_order_tapes::statistics().in_program, 0);

    assert!(higher_order_tapes::install(Arc::new(Interpreter)));
    assert!(!higher_order_tapes::install(Arc::new(Interpreter)));
    let learning = passes();
    higher_order_tapes::wait_for_queued();
    let compiled = passes();
    let statistics = higher_order_tapes::statistics();
    eprintln!("{} passes; {statistics:?}", engine.len());
    for closed in higher_order_tapes::closed_keys() {
        eprintln!("closed: {closed}");
    }

    for ((name, engine), (_, outcome)) in engine.iter().zip(&learning) {
        assert_eq!(engine, outcome, "{name}, while learning");
    }
    for ((name, engine), (_, outcome)) in engine.iter().zip(&compiled) {
        assert_eq!(engine, outcome, "{name}, interpreted");
    }
    // Controls: the tapes did run as programs, and passes under each integrator were compared.
    assert!(engine.iter().filter(|(_, outcome)| outcome.is_ok()).count() >= 20);
    assert!(
        engine
            .iter()
            .filter(|(name, outcome)| name.starts_with("Tsit45Jet") && outcome.is_ok())
            .count()
            >= 10
    );
    assert_eq!(statistics.refused, 0);
    assert!(statistics.compiled >= 4, "{statistics:?}");
    assert!(statistics.in_program >= 1_000, "{statistics:?}");
}
