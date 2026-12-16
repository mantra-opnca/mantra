//! Kernel programs against the per-subject functions on the repository's own packages
//! (issue #425).

use mantra_engine::kernel_program::compiled::{
    CompiledSteps, Interpreter, ProgramBackend, RunnableProgram, StepStatistics,
};
use mantra_model::lanes::recorded::ScalarProgram;

#[path = "../../support/kernel_program_sweep.rs"]
mod kernel_program_sweep;
use kernel_program_sweep::sweep;

/// On every package of the repository paired with every event document beside it, at three
/// effect vectors: a program's observation term, its joint gradient, its joint Hessian and its predictions are the
/// per-subject function's to the bit, a point the program does not complete is the per-subject
/// function's result or error, and a plan or subject with no program says why. Fails under a
/// program that seeds its kernel differently from the per-subject pass, scores a record with
/// another source, keeps a row of an earlier point, or orders its rows differently.
#[test]
fn a_program_is_the_per_subject_function_to_the_bit() {
    sweep(None);
}

/// The same sweep with every one-compartment step run through a recorded program where one
/// holds the step's arm (`kernel_program::compiled`), interpreted: the recording, the staging
/// and the driver against the per-subject functions, with no code generator. Fails for a
/// staged program that kept a factor of another interval or of another arm, a driver that
/// wrote back the wrong amounts, and a recording that left an arm unguarded.
/// The sweep with each step shape recorded over every arm, interpreted: one program with no
/// guard per shape. Fails for a recording that answers a decision for the inputs it was made
/// at, and for lane source that is wrong for lanes that disagree.
#[test]
fn a_program_stepped_by_every_arm_programs_is_the_per_subject_function_to_the_bit() {
    let steps = CompiledSteps::every_arm(&Interpreter);
    sweep(Some(&steps));
    let statistics = steps.statistics();
    assert_eq!(statistics.refused, 0);
    assert!(statistics.paths >= 6, "{} shapes", statistics.paths);
    assert!(statistics.compiled_steps >= 20_000);
    // Only a step that met its shape before the shape's program existed was the engine's.
    assert!(
        statistics.engine_steps <= statistics.paths,
        "{} steps by the engine for {} shapes",
        statistics.engine_steps,
        statistics.paths
    );
}

#[test]
fn a_program_stepped_by_recorded_programs_is_the_per_subject_function_to_the_bit() {
    let steps = CompiledSteps::new(&Interpreter);
    sweep(Some(&steps));
    let StepStatistics {
        paths,
        refused,
        compiled_steps,
        engine_steps,
        factors_reused,
        ..
    } = steps.statistics();
    eprintln!(
        "{paths} arms recorded, {compiled_steps} steps by a program ({factors_reused} on \
factors kept from the step before), {engine_steps} by the engine's step"
    );
    // Controls: the steps did run through programs, at several orders and arms, most of them;
    // and intervals recurred, so the kept factors were read.
    assert_eq!(refused, 0);
    assert!(paths >= 12, "{paths} arms");
    assert!(
        compiled_steps >= 20_000,
        "{compiled_steps} steps by a program"
    );
    assert!(
        compiled_steps > 10 * engine_steps,
        "{engine_steps} by the engine"
    );
    assert!(
        factors_reused >= 1_000,
        "{factors_reused} steps reused factors"
    );
}

/// A back end that compiles nothing.
struct Refusing;

impl ProgramBackend for Refusing {
    fn name(&self) -> &'static str {
        "refusing"
    }

    fn compile(
        &self,
        _program: &ScalarProgram,
    ) -> std::result::Result<Box<dyn RunnableProgram>, String> {
        Err("this back end compiles nothing".into())
    }
}

/// A back end's refusal changes no result: every step is the engine's, the refusals are
/// counted, and the sweep's comparisons hold as they do with no back end.
#[test]
fn a_back_end_that_refuses_leaves_every_step_to_the_engine() {
    let steps = CompiledSteps::new(&Refusing);
    assert_eq!(steps.backend(), "refusing");
    assert_eq!(CompiledSteps::new(&Interpreter).backend(), "interpreter");
    sweep(Some(&steps));
    let statistics = steps.statistics();
    assert_eq!(statistics.paths, 0);
    assert_eq!(statistics.compiled_steps, 0);
    assert_eq!(statistics.factors_reused, 0);
    assert!(
        statistics.refused >= 1_000,
        "{} refusals",
        statistics.refused
    );
    assert!(
        statistics.engine_steps >= 100_000,
        "{} steps by the engine",
        statistics.engine_steps
    );
}
