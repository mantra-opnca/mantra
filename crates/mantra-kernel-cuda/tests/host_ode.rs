//! The generated ODE solver, compiled as C by this machine's compiler and run as a back end of
//! the engine's batched solves, against the engine's own solves.
#![cfg(unix)]

#[path = "../support/ode_items.rs"]
mod ode_items;

#[path = "../support/host_c.rs"]
mod host_c;

use std::sync::Arc;

use host_c::HostCompiler;
use mantra_model::GenericOdeSolverMethod;
use ode_items::Pass;

fn hold(name: &'static str, method: GenericOdeSolverMethod, pass: Pass) {
    let backend = Arc::new(HostCompiler {
        name,
        ..Default::default()
    });
    let outcomes = ode_items::outcomes(backend, method, pass, 3, 4);
    let mut solved = 0;
    for outcome in &outcomes {
        println!(
            "{name} {}: {} items, {} different, {:?}",
            outcome.package, outcome.items, outcome.different, outcome.report
        );
        solved += outcome.report.as_ref().map_or(0, |report| report.solved);
    }
    assert!(outcomes.iter().all(|outcome| outcome.different == 0));
    assert!(solved > 0, "no item was solved by the generated source");
}

#[test]
fn tsit45_in_the_generated_source_gives_the_engine_s_bits() {
    hold("tsit45", GenericOdeSolverMethod::Tsit45Jet, Pass::Value);
}

#[test]
fn vern7_in_the_generated_source_gives_the_engine_s_bits() {
    hold("vern7", GenericOdeSolverMethod::Vern7Jet, Pass::Value);
}

#[test]
fn tsit45_s_second_order_passes_are_the_engine_s_bits() {
    let method = GenericOdeSolverMethod::Tsit45Jet;
    hold("tsit45-eta", method, Pass::Eta);
    hold("tsit45-joint", method, Pass::Joint);
}

#[test]
fn vern7_s_second_order_passes_are_the_engine_s_bits() {
    let method = GenericOdeSolverMethod::Vern7Jet;
    hold("vern7-eta", method, Pass::Eta);
    hold("vern7-joint", method, Pass::Joint);
}
