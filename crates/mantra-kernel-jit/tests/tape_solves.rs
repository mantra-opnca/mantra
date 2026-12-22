//! `generic_ode` solves whose tape runs as compiled code (issue #425) against the same solves
//! walking the tape: on every `generic_ode` package of the repository, bit for bit and error
//! for error.

#[path = "../../support/tape_program_sweep.rs"]
mod tape_program_sweep;

use std::sync::Arc;

use mantra_kernel_jit::Cranelift;

#[test]
fn a_solve_through_compiled_tapes_is_the_solve_through_the_tape_walk() {
    tape_program_sweep::sweep(Arc::new(Cranelift));
}

#[test]
fn a_right_hand_side_that_reads_no_state_runs_compiled_at_its_own_width() {
    tape_program_sweep::package(
        Arc::new(Cranelift),
        tape_program_sweep::STATELESS_MODEL,
        tape_program_sweep::STATELESS_EVENTS,
    );
}

#[test]
fn an_explicit_solve_through_compiled_programs_over_entries_is_the_solve_through_the_walk() {
    tape_program_sweep::sweep_explicit(Arc::new(Cranelift));
}
