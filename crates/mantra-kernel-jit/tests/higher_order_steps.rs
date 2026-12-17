//! The Laplace closure's fourth- and third-order joint passes with their one-compartment steps
//! compiled by Cranelift (issue #425), against the same passes with none installed, on every
//! one-compartment and mammillary package of the repository (the kernels these programs step).
//!
//! One test in its own binary: installing a back end is once per process, so the passes with
//! none are taken first, then the back end is installed, then the passes run once to queue the
//! arms they meet, and again once every queued arm has compiled.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use mantra_data::{compile_event_document, load_event_document, SubjectEvents};
use mantra_engine::kernel_program::higher_order_steps;
use mantra_kernel_jit::Cranelift;
use mantra_model::{
    load_model_package, CompiledComponent, ExecutableModelPlan, GradingPolicy, RuntimePolicy,
};

fn fixture_directories() -> Vec<PathBuf> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut directories: Vec<_> = std::fs::read_dir(root.join("validation"))
        .unwrap()
        .map(|entry| entry.unwrap().path().join("fixtures"))
        .chain(std::iter::once(root.join("fixtures")))
        .filter(|directory| directory.is_dir())
        .collect();
    directories.sort();
    directories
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

/// Every (one-compartment or mammillary package, subject, effect vector, order) pass of the sweep, in order.
fn passes() -> Vec<(String, Outcome)> {
    let solver = RuntimePolicy::default().generic_ode_solver;
    let mut outcomes = Vec::new();
    for directory in fixture_directories() {
        let events: Vec<_> = files(&directory, ".events.json")
            .iter()
            .filter_map(|path| subjects(path))
            .collect();
        for model in files(&directory, ".model.json") {
            let Some(plan) = plan(&model) else { continue };
            if !matches!(
                plan.kernel,
                CompiledComponent::OneCompartmentLinear(_) | CompiledComponent::MammillaryLinear(_)
            ) {
                continue;
            }
            let q = plan.eta_ids.len();
            for subject in events.iter().flat_map(|subjects| subjects.iter().take(2)) {
                if mantra_engine::observation_nll_at_eta(&plan, subject, &vec![0.0; q], solver)
                    .is_err()
                {
                    continue;
                }
                for scale in [0.0, 0.31, -1.7] {
                    let eta: Vec<f64> = (0..q)
                        .map(|k| {
                            scale * (1.0 + 0.37 * k as f64) * if k % 2 == 0 { 1.0 } else { -1.0 }
                        })
                        .collect();
                    let p = plan.fixed_parameter_ids.len();
                    let r = plan.residual_parameter_count();
                    // Dense literals, and the graded ones a Laplace closure builds its pass
                    // under (`laplace_literal_shapes`), whose amounts start graded.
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
    }
    outcomes
}

/// Fails for a compiled step that differs from the carrier's own arithmetic at any entry of any
/// order, arm or grading the repository's one-compartment packages reach, and for a driver that
/// writes a step's amounts to the wrong place.
#[test]
#[ignore = "heavy: run with just check-heavy"]
fn a_higher_order_pass_with_compiled_steps_is_the_engines_to_the_bit() {
    assert!(higher_order_steps::installed_backend().is_none());
    let engine = passes();
    assert_eq!(higher_order_steps::statistics().compiled_steps, 0);

    assert!(higher_order_steps::install(Arc::new(Cranelift)));
    let learning = passes();
    higher_order_steps::wait_for_queued();
    let compiled = passes();
    let statistics = higher_order_steps::statistics();
    eprintln!("{} passes; {statistics:?}", engine.len());
    for closed in higher_order_steps::closed_shapes() {
        eprintln!("closed: {closed}");
    }

    for ((name, engine), (_, outcome)) in engine.iter().zip(&learning) {
        assert_eq!(engine, outcome, "{name}, while learning");
    }
    for ((name, engine), (_, outcome)) in engine.iter().zip(&compiled) {
        assert_eq!(engine, outcome, "{name}, compiled");
    }
    // Controls: the steps did run compiled, at both orders, and most of them once compiled.
    assert!(engine.iter().filter(|(_, outcome)| outcome.is_ok()).count() >= 300);
    assert_eq!(statistics.refused, 0);
    assert!(statistics.compiled >= 4, "{statistics:?}");
    assert!(statistics.compiled_steps >= 2_000, "{statistics:?}");
}
