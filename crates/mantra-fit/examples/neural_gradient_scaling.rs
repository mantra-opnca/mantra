//! Issue #103: one arm of the network-gradient scaling study (`validation/neural_fit_scaling/`).
//!
//! Evaluates the population `LaplaceContinuous` gradient of one model and data set by one
//! realization, once to warm the mode searches and then `--repeats` times, and prints a JSON line:
//! the wall times, this process's peak resident set, and the gradient itself (so the driver can
//! hold the realizations to one another). One arm per process, so the peak resident set is that
//! arm's alone.
//!
//! ```text
//! cargo run --release -p mantra-fit --example neural_gradient_scaling -- \
//!     --model M --events E --arm closure|forward_jet|network_reverse|network_forward \
//!     [--repeats N] [--threads T] [--higher-order METHOD]
//! ```

use std::time::Instant;

use mantra_data::{compile_event_document, load_event_document};
use mantra_information::{
    population_laplace_nll_implicit_adjoint_gradient_cached_shared,
    population_laplace_nll_implicit_adjoint_gradient_network_forward,
    population_laplace_nll_implicit_adjoint_gradient_network_reverse,
    population_laplace_nll_implicit_function_theorem_closure,
};
use mantra_model::{load_model_package, RuntimePolicy};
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
        let peak = usage.ru_maxrss as u64;
        // macOS reports bytes, Linux kilobytes.
        if cfg!(target_os = "macos") {
            peak
        } else {
            peak * 1024
        }
    }
    #[cfg(not(unix))]
    {
        0
    }
}

/// The parameter names, the gradient and the failed-subject count of one evaluation.
type Evaluation = (Vec<String>, Vec<f64>, usize);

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
    let threads: Option<usize> = argument(&args, "--threads")
        .map(|v| v.parse())
        .transpose()?;
    let document = load_event_document(&std::fs::read(&events)?)?;
    let population = compile_event_document(&document.document)?;
    // A series-backed covariate is bound as `mantra fit` binds it.
    let plan = mantra_engine::covariates::bind_series_backed_covariates(
        load_model_package(&std::fs::read(&model)?)?
            .package
            .compile()?,
        &population.declarations,
    )?;
    let mut policy = RuntimePolicy {
        num_threads: threads,
        ..RuntimePolicy::default()
    };
    if let Some(method) = argument(&args, "--higher-order") {
        policy.generic_ode_solver.higher_order = serde_json::from_value(json!(method))?;
    }
    let gradient = || -> Result<Evaluation, Box<dyn std::error::Error>> {
        Ok(match arm.as_str() {
            "closure" => {
                let (gradient, _) = population_laplace_nll_implicit_function_theorem_closure(
                    &plan,
                    &population,
                    &policy,
                )?;
                // The closure reports no failed subjects of its own; its denominator is the
                // population it was given.
                (gradient.gradient.parameters, gradient.gradient.values, 0)
            }
            "forward_jet" => {
                let adjoint = population_laplace_nll_implicit_adjoint_gradient_cached_shared(
                    &plan,
                    &population,
                    &policy,
                    None,
                    None,
                )?;
                (
                    adjoint.gradient.gradient.parameters,
                    adjoint.gradient.gradient.values,
                    adjoint.failed_subjects.len(),
                )
            }
            "network_reverse" => {
                let adjoint = population_laplace_nll_implicit_adjoint_gradient_network_reverse(
                    &plan,
                    &population,
                    &policy,
                    None,
                )?
                .map_err(|why| format!("no network reduction: {}", why.0))?;
                (
                    adjoint.gradient.gradient.parameters,
                    adjoint.gradient.gradient.values,
                    adjoint.failed_subjects.len(),
                )
            }
            "network_forward" => {
                let adjoint = population_laplace_nll_implicit_adjoint_gradient_network_forward(
                    &plan,
                    &population,
                    &policy,
                    None,
                )?;
                (
                    adjoint.gradient.gradient.parameters,
                    adjoint.gradient.gradient.values,
                    adjoint.failed_subjects.len(),
                )
            }
            other => return Err(format!("unknown arm `{other}`").into()),
        })
    };
    let warm = Instant::now();
    let (names, values, failed) = gradient()?;
    let warm_seconds = warm.elapsed().as_secs_f64();
    let mut seconds = Vec::with_capacity(repeats);
    for _ in 0..repeats {
        let start = Instant::now();
        let (_, again, _) = gradient()?;
        seconds.push(start.elapsed().as_secs_f64());
        if again != values {
            return Err("a repeated evaluation changed the gradient".into());
        }
    }
    println!(
        "{}",
        json!({
            "arm": arm,
            "subjects": population.subjects.len(),
            "failed_subjects": failed,
            "warm_seconds": warm_seconds,
            "seconds": seconds,
            "peak_rss_bytes": peak_resident_bytes(),
            "parameters": names,
            "gradient": values,
        })
    );
    Ok(())
}
