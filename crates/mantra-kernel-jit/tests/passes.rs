//! Kernel programs stepped by machine code against the per-subject functions, on every package
//! of the repository (issue #425): the sweep `mantra-engine` runs through the interpreter, run
//! through Cranelift.

use mantra_engine::kernel_program::compiled::{CompiledSteps, StepStatistics};
use mantra_kernel_jit::Cranelift;

#[path = "../../support/kernel_program_sweep.rs"]
mod kernel_program_sweep;

/// Every program's observation term, gradient, Hessian and predictions are the per-subject
/// function's to the bit with the one-compartment steps compiled. Fails for a lowering that
/// differs from the interpreter on any operation a step performs at any order or arm the
/// repository's packages reach.
#[test]
fn a_program_stepped_by_machine_code_is_the_per_subject_function_to_the_bit() {
    let steps = CompiledSteps::new(&Cranelift);
    kernel_program_sweep::sweep(Some(&steps));
    let StepStatistics {
        paths,
        refused,
        compile_seconds,
        compiled_steps,
        engine_steps,
        factors_reused,
    } = steps.statistics();
    eprintln!(
        "{paths} arms compiled in {compile_seconds:.3} s, {compiled_steps} steps by machine code \
({factors_reused} on factors kept from the step before), {engine_steps} by the engine's step"
    );
    // Controls: the steps did run compiled, at several orders and arms, nearly all of them.
    assert_eq!(refused, 0);
    assert!(paths >= 12, "{paths} arms");
    assert!(compiled_steps >= 20_000, "{compiled_steps} steps compiled");
    assert!(
        compiled_steps > 10 * engine_steps,
        "{engine_steps} by the engine"
    );
    assert!(
        factors_reused >= 1_000,
        "{factors_reused} steps reused factors"
    );
}

/// The same sweep with every step recorded over all of its arms: one program per step shape
/// with no guard, so no step is handed back to the engine once its shape is compiled. Fails for
/// an arm the selection takes wrongly, or a lowering of a selection or mask operation that
/// differs from the interpreter.
#[test]
fn a_program_stepped_by_every_arm_machine_code_is_the_per_subject_function_to_the_bit() {
    let guarded = CompiledSteps::new(&Cranelift);
    kernel_program_sweep::sweep(Some(&guarded));
    let steps = CompiledSteps::every_arm(&Cranelift);
    kernel_program_sweep::sweep(Some(&steps));
    let statistics = steps.statistics();
    eprintln!("every arm: {statistics:?}");
    assert_eq!(statistics.refused, 0);
    // One program per shape, where the guarded form has one per arm met; and only the steps
    // that met a shape before it was compiled were the engine's.
    assert!(statistics.paths >= 6, "{} shapes", statistics.paths);
    assert!(statistics.paths < guarded.statistics().paths);
    assert!(statistics.compiled_steps >= 20_000);
    assert!(
        statistics.engine_steps <= statistics.paths,
        "{} steps by the engine for {} shapes",
        statistics.engine_steps,
        statistics.paths
    );
}
