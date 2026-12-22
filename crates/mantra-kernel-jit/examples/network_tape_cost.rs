//! Issue #425: one population gradient whose `generic_ode` tape calls a network, with the tape
//! walked and run as compiled code, in turn in one process. Every timed gradient is asserted to
//! be the walk's, bit for bit. Prints one JSON line.
//!
//! ```text
//! network_tape_cost --model M --events E --arm network_forward|closure_third|closure
//!     [--repeats N] [--threads T] [--higher-order METHOD] [--walked]
//! ```
//!
//! `--walked` installs no back end, so that the peak resident set is the walk's.

use std::sync::Arc;
use std::time::Instant;

use mantra_data::{compile_event_document, load_event_document};
use mantra_engine::kernel_program::higher_order_tapes;
use mantra_information::{
    population_laplace_nll_implicit_adjoint_gradient_network_forward,
    population_laplace_nll_implicit_function_theorem_closure,
};
use mantra_kernel_jit::Cranelift;
use mantra_model::{load_model_package, LogDetHessianModel, RuntimePolicy};
use serde_json::json;

fn peak_resident_bytes() -> u64 {
    #[cfg(unix)]
    {
        let mut usage = std::mem::MaybeUninit::<libc::rusage>::zeroed();
        // SAFETY: getrusage writes a rusage into the pointer it is given.
        let usage = unsafe {
            libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr());
            usage.assume_init()
        };
        // macOS reports bytes, Linux kilobytes.
        usage.ru_maxrss as u64 * if cfg!(target_os = "macos") { 1 } else { 1024 }
    }
    #[cfg(not(unix))]
    {
        0
    }
}

fn argument(args: &[String], name: &str) -> Option<String> {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1).cloned())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let model = argument(&args, "--model").ok_or("--model is required")?;
    let events = argument(&args, "--events").ok_or("--events is required")?;
    let arm = argument(&args, "--arm").ok_or("--arm is required")?;
    let repeats: usize = argument(&args, "--repeats").map_or(Ok(3), |v| v.parse())?;
    let threads: usize = argument(&args, "--threads").map_or(Ok(1), |v| v.parse())?;
    let walked_only = args.iter().any(|a| a == "--walked");
    let document = load_event_document(&std::fs::read(&events)?)?;
    let population = compile_event_document(&document.document)?;
    let plan = mantra_engine::covariates::bind_series_backed_covariates(
        load_model_package(&std::fs::read(&model)?)?
            .package
            .compile()?,
        &population.declarations,
    )?;
    let mut policy = RuntimePolicy {
        num_threads: Some(threads),
        ..RuntimePolicy::default()
    };
    if let Some(method) = argument(&args, "--higher-order") {
        policy.generic_ode_solver.higher_order = serde_json::from_value(json!(method))?;
    }
    if arm == "closure_third" {
        policy.logdet_hessian = LogDetHessianModel::Excluded;
    }
    let gradient = || -> Result<Vec<u64>, Box<dyn std::error::Error>> {
        let values = match arm.as_str() {
            "closure" | "closure_third" => {
                population_laplace_nll_implicit_function_theorem_closure(
                    &plan,
                    &population,
                    &policy,
                )?
                .0
                .gradient
                .values
            }
            "network_forward" => {
                population_laplace_nll_implicit_adjoint_gradient_network_forward(
                    &plan,
                    &population,
                    &policy,
                    None,
                )?
                .gradient
                .gradient
                .values
            }
            other => return Err(format!("unknown arm `{other}`").into()),
        };
        Ok(values.iter().map(|value| value.to_bits()).collect())
    };
    let timed = || -> Result<(Vec<u64>, f64), Box<dyn std::error::Error>> {
        let start = Instant::now();
        let bits = gradient()?;
        Ok((bits, start.elapsed().as_secs_f64()))
    };
    let (want, first) = timed()?;
    let mut walked = Vec::new();
    let mut compiled = Vec::new();
    let mut calls = 0;
    let mut learning = None;
    if !walked_only {
        assert!(higher_order_tapes::install(Arc::new(Cranelift)));
        // A branch is handed over once per solve, so a second pass can meet another.
        for _ in 0..2 {
            let (bits, seconds) = timed()?;
            assert_eq!(bits, want, "a gradient while programs were compiled");
            learning.get_or_insert(seconds);
            higher_order_tapes::wait_for_queued();
        }
    }
    for _ in 0..repeats {
        higher_order_tapes::walk_only(true);
        let (bits, seconds) = timed()?;
        assert_eq!(bits, want, "a repeated walked gradient");
        walked.push(seconds);
        if !walked_only {
            higher_order_tapes::walk_only(false);
            let before = higher_order_tapes::statistics().in_program;
            let (bits, seconds) = timed()?;
            assert_eq!(bits, want, "a compiled gradient");
            compiled.push(seconds);
            calls = higher_order_tapes::statistics().in_program - before;
        }
    }
    let statistics = higher_order_tapes::statistics();
    let programs: Vec<_> = higher_order_tapes::held_programs()
        .iter()
        .map(|held| {
            json!({
                "slots": held.slots,
                "order": held.order,
                "fused": held.fused,
                "looped": held.looped,
                "operations": held.operations,
                "operations_run": held.operations_run,
                "inputs": held.inputs,
                "outputs": held.outputs,
                "blocks": held.blocks.iter().map(|block| json!({
                    "iterations": block.iterations,
                    "continues": block.continues,
                    "operations": block.operations,
                    "calls": block.calls,
                    "divisions": block.divisions,
                    "loads": block.loads,
                    "stores": block.stores,
                })).collect::<Vec<_>>(),
                "record_seconds": held.record_seconds,
                "compile_seconds": held.compile_seconds,
            })
        })
        .collect();
    println!(
        "{}",
        json!({
            "arm": arm,
            "parameters": want.len(),
            "subjects": population.subjects.len(),
            "threads": threads,
            "first_seconds": first,
            "learning_seconds": learning,
            "walked_seconds": walked,
            "compiled_seconds": compiled,
            "calls_in_program": calls,
            "walked_calls_with_programs": statistics.walked,
            "refused": statistics.refused,
            "declined": higher_order_tapes::declined(),
            "closed": higher_order_tapes::closed_keys(),
            "programs": programs,
            "peak_rss_bytes": peak_resident_bytes(),
        })
    );
    Ok(())
}
