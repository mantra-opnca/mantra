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
