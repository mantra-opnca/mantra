//! Step-size error grid for the population-level **full** `laplace_nll` implicit-function-theorem
//! closure (`population_laplace_nll_implicit_function_theorem_closure`, issue #27) against an
//! independent finite-difference oracle, for `validation/derivatives/`.
//!
//! The oracle re-optimizes every subject's conditional mode at each perturbed
//! `theta = [fixed_log; residual_log; omega_log_cholesky]` point and sums the Laplace term (the
//! full objective, log-determinant included — unlike
//! `population_conditional_nll_closure_step_size_grid`'s oracle, which deliberately sums only
//! `conditional_nll`). See `support/closure_step_size_grid.rs` for the oracle and its mode.
//!
//! Run with `cargo run --release -p mantra-information --example
//! population_laplace_nll_closure_step_size_grid -- --mode full` and commit the regenerated
//! `validation/derivatives/reports/population_laplace_nll_closure_step_size_grid.json` whenever the
//! underlying algorithms change enough to move the numbers. `--mode smoke` (the default, run by
//! `just validation`) writes `..._smoke.json` beside it and never the full report.

use mantra_information::population_laplace_nll_implicit_function_theorem_closure;

#[path = "support/closure_step_size_grid.rs"]
mod closure_step_size_grid;
use closure_step_size_grid::{run, Grid, OracleObjective};

fn main() {
    run(Grid {
        objective: OracleObjective::LaplaceNll,
        closure: population_laplace_nll_implicit_function_theorem_closure,
        description: "Step-size error grid: exact population-level full laplace_nll gradient/Hessian (population_laplace_nll_implicit_function_theorem_closure, step-independent) vs. an independent finite-difference oracle that re-optimizes every subject's conditional mode at each perturbed theta = [fixed_log; residual_log; omega_log_cholesky] and sums laplace_nll (conditional_nll plus the log-determinant term).",
        report_stem: "population_laplace_nll_closure_step_size_grid",
        // Measured 3e-10 and under 1e-6 at the best step; declared with over ten times the room.
        gradient_bound: 1e-8,
        hessian_bound: 1e-5,
    });
}
