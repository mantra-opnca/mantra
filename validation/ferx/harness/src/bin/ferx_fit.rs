//! FeRx side of the issue #23 optimizer comparison.
//!
//! `ferx_fit MODEL.ferx DATA.csv OPTIMIZER` rewrites only the `[fit_options]` block of the model text
//! (method = laplace, n_agq = 1, the named outer optimizer, covariance = false, one thread unless
//! `FERX_THREADS` says otherwise, a generous iteration budget unless `FERX_MAXITER` says otherwise) and runs FeRx's own `fit` from the file's initial values. Prints one JSON document with
//! the converged flag, FeRx's iteration count, its wall time, the final natural-scale parameters and which
//! optimizer ran. The fitted parameters are re-scored by MANTRA's exact one-node Laplace objective by the
//! runner, so the two tools are compared on one objective.

use ferx_core::api::{fit, prepare_run};
use serde_json::json;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    assert!(args.len() == 4 || args.len() == 6, "usage: ferx_fit MODEL.ferx DATA.csv OPTIMIZER [ODE_RELTOL ODE_ABSTOL]");
    let ode_opts = if args.len() == 6 { format!("  ode_reltol = {}\n  ode_abstol = {}\n", args[4], args[5]) } else { String::new() };
    // Defaults reproduce the single-thread optimizer benchmark exactly; the parallel-efficiency run sets both.
    let threads: usize = std::env::var("FERX_THREADS").ok().map_or(1, |v| v.parse().expect("FERX_THREADS is a positive integer"));
    let maxiter: usize = std::env::var("FERX_MAXITER").ok().map_or(300, |v| v.parse().expect("FERX_MAXITER is a positive integer"));
    assert!(threads >= 1 && maxiter >= 1, "FERX_THREADS and FERX_MAXITER must be positive");
    let text = std::fs::read_to_string(&args[1]).expect("read model");
    // The section header at the start of a line (a comment may mention "[fit_options]").
    let head = match text.lines().position(|l| l.trim_start().starts_with("[fit_options]")) {
        Some(k) => text.lines().take(k).collect::<Vec<_>>().join("\n"),
        None => text.clone(),
    };
    let rewritten = format!(
        "{head}\n[fit_options]\n  method = laplace\n  n_agq = 1\n  optimizer = {}\n  maxiter = {maxiter}\n  covariance = false\n  threads = {threads}\n{ode_opts}",
        args[3]
    );
    let path = std::env::temp_dir().join(format!("ferx_fit_{}_{}.ferx", std::process::id(), args[3]));
    std::fs::write(&path, rewritten).unwrap();
    let run = prepare_run(path.to_str().unwrap(), Some(&args[2])).expect("prepare_run");
    let mut options = run.parsed.fit_options.clone();
    options.threads = Some(threads);
    let t0 = std::time::Instant::now();
    let result = fit(&run.parsed.model, &run.population, &run.init_params, &options);
    let external = t0.elapsed().as_secs_f64();
    let _ = std::fs::remove_file(&path);
    match result {
        Ok(r) => {
            let q = r.omega.nrows();
            println!("{}", serde_json::to_string_pretty(&json!({
                "tool": "ferx-core", "optimizer_requested": args[3], "optimizer": r.optimizer,
                "converged": r.converged, "ofv": r.ofv, "n_iterations": r.n_iterations,
                "wall_time_secs": r.wall_time_secs, "external_wall_secs": external,
                "theta": r.theta, "sigma": r.sigma,
                "omega": (0..q).map(|i| (0..q).map(|j| r.omega[(i, j)]).collect::<Vec<_>>()).collect::<Vec<_>>(),
                "n_threads_used": r.n_threads_used,
            })).unwrap());
        }
        Err(e) => println!("{}", serde_json::to_string_pretty(&json!({"tool": "ferx-core", "optimizer_requested": args[3], "error": e})).unwrap()),
    }
}
