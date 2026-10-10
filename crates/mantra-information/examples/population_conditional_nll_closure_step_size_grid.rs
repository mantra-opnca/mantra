//! Step-size error grid for the population-level `conditional_nll`-only implicit-function-theorem
//! closure (`population_conditional_nll_implicit_function_theorem_closure`, issue #25 Phase 1)
//! against an independent finite-difference oracle, for `validation/derivatives/`.
//!
//! The oracle re-optimizes every subject's conditional mode at each perturbed
//! `theta = [fixed_log; residual_log; omega_log_cholesky]` point and sums `conditional_nll`
//! (deliberately *not* `laplace_nll` — this closure excludes the Laplace log-determinant term,
//! see `population_conditional_nll_closure`'s module doc). See
//! `support/closure_step_size_grid.rs` for the oracle and its mode.
//!
//! Run with `cargo run --release -p mantra-information --example
//! population_conditional_nll_closure_step_size_grid -- --mode full` and commit the regenerated
//! `validation/derivatives/reports/population_conditional_nll_closure_step_size_grid.json`
//! whenever the underlying algorithms change enough to move the numbers. `--mode smoke` (the
//! default, run by `just validation`) writes `..._smoke.json` beside it and never the full report.

use mantra_information::population_conditional_nll_implicit_function_theorem_closure;

#[path = "support/closure_step_size_grid.rs"]
mod closure_step_size_grid;
use closure_step_size_grid::{run, Grid, OracleObjective};

fn main() {
    run(Grid {
        objective: OracleObjective::ConditionalNll,
        closure: population_conditional_nll_implicit_function_theorem_closure,
        description: "Step-size error grid: exact population-level conditional_nll-only gradient/Hessian (population_conditional_nll_implicit_function_theorem_closure, step-independent) vs. an independent finite-difference oracle that re-optimizes every subject's conditional mode at each perturbed theta = [fixed_log; residual_log; omega_log_cholesky] and sums conditional_nll (not laplace_nll). Deliberately excludes the Laplace log-determinant term; see population_conditional_nll_closure's module doc.",
        report_stem: "population_conditional_nll_closure_step_size_grid",
        // Measured 3e-10 and under 1e-6 at the best step; declared with over ten times the room.
        gradient_bound: 1e-8,
        hessian_bound: 1e-5,
    });
}
