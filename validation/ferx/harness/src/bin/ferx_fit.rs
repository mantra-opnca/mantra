//! FeRx side of the issue #23 optimizer, calibration and multi-start comparisons.
//!
//! `ferx_fit MODEL.ferx DATA.csv OPTIMIZER` rewrites only the `[fit_options]` block of the model text
//! (method = laplace, n_agq = 1, the named outer optimizer, covariance = false, one thread unless
//! `FERX_THREADS` says otherwise, a generous iteration budget unless `FERX_MAXITER` says otherwise) and runs FeRx's own `fit` from the file's initial values. Prints one JSON document with
//! the converged flag, FeRx's iteration count, its wall time, the final natural-scale parameters and which
//! optimizer ran. The fitted parameters are re-scored by MANTRA's exact one-node Laplace objective by the
//! runner, so the two tools are compared on one objective.
//!
//! Optional environment, all off by default so the single-thread optimizer benchmark is unchanged:
//! - `FERX_KEEP_FIT_OPTIONS=1` keeps every other key of the model's own `[fit_options]` (`iov_column`,
//!   `bloq_method`, ...) instead of dropping them; the censored and occasion cases cannot be fitted without them.
//! - `FERX_INIT=init.json` overrides the starting values (`theta`, `omega` as a dense variance matrix, `sigma` as SDs,
//!   `omega_iov`), so every tool starts from the same declared point.
//! - `FERX_NSTARTS=k` / `FERX_SEED=s` set FeRx's own multi-start (`n_starts`, `multi_start_seed`).
//! - `FERX_COVARIANCE=1` runs FeRx's covariance step and reports `se_theta` / `se_sigma` (natural scale, as FeRx reports them).

use ferx_core::api::{fit, prepare_run};
use ferx_core::types::OmegaMatrix;
use nalgebra::DMatrix;
use serde::Deserialize;
use serde_json::json;

#[derive(Deserialize)]
struct Init {
    theta: Option<Vec<f64>>,
    omega: Option<Vec<Vec<f64>>>,
    sigma: Option<Vec<f64>>,
    omega_iov: Option<Vec<Vec<f64>>>,
}

fn env_usize(name: &str) -> Option<usize> {
    std::env::var(name).ok().map(|v| {
        v.parse()
            .unwrap_or_else(|_| panic!("{name} is a non-negative integer"))
    })
}

/// The `[fit_options]` lines of the model text that are not overridden by `overridden` (a key list).
fn preserved_fit_options(text: &str, overridden: &[&str]) -> String {
    let mut inside = false;
    let mut out = String::new();
    for line in text.lines() {
        let trimmed = line.trim_start();
        if trimmed.starts_with("[fit_options]") {
            inside = true;
            continue;
        }
        if inside && trimmed.starts_with('[') {
            inside = false;
        }
        if inside {
            let key = trimmed.split(['=', ' ']).next().unwrap_or("");
            if !trimmed.is_empty() && !trimmed.starts_with('#') && !overridden.contains(&key) {
                out.push_str(line);
                out.push('\n');
            }
        }
    }
    out
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    assert!(
        args.len() == 4 || args.len() == 6,
        "usage: ferx_fit MODEL.ferx DATA.csv OPTIMIZER [ODE_RELTOL ODE_ABSTOL]"
    );
    let ode_opts = if args.len() == 6 {
        format!("  ode_reltol = {}\n  ode_abstol = {}\n", args[4], args[5])
    } else {
        String::new()
    };
    // Defaults reproduce the single-thread optimizer benchmark exactly; the parallel-efficiency run sets both.
    let threads: usize = env_usize("FERX_THREADS").unwrap_or(1);
    let maxiter: usize = env_usize("FERX_MAXITER").unwrap_or(300);
    assert!(
        threads >= 1 && maxiter >= 1,
        "FERX_THREADS and FERX_MAXITER must be positive"
    );
    let n_starts = env_usize("FERX_NSTARTS");
    let seed = env_usize("FERX_SEED");
    let text = std::fs::read_to_string(&args[1]).expect("read model");
    // The section header at the start of a line (a comment may mention "[fit_options]").
    let head = match text
        .lines()
        .position(|l| l.trim_start().starts_with("[fit_options]"))
    {
        Some(k) => text.lines().take(k).collect::<Vec<_>>().join("\n"),
        None => text.clone(),
    };
    let overridden = [
        "method",
        "n_agq",
        "optimizer",
        "maxiter",
        "covariance",
        "threads",
        "ode_reltol",
        "ode_abstol",
        "n_starts",
        "multi_start_seed",
    ];
    let covariance = if std::env::var("FERX_COVARIANCE").is_ok() {
        "true"
    } else {
        "false"
    };
    let kept = if std::env::var("FERX_KEEP_FIT_OPTIONS").is_ok() {
        preserved_fit_options(&text, &overridden)
    } else {
        String::new()
    };
    let multi = match (n_starts, seed) {
        (Some(k), Some(s)) => format!("  n_starts = {k}\n  multi_start_seed = {s}\n"),
        (Some(k), None) => format!("  n_starts = {k}\n"),
        _ => String::new(),
    };
    // Issue #222: `FERX_METHOD` selects FeRx's estimation method: `laplace` (the default, as every
    // earlier study ran), `foce` (interaction off) or `focei` (interaction on). `n_agq = 1` keeps
    // FOCE-I on its own `foce_subject_nll` path rather than a one-node quadrature.
    let method = match std::env::var("FERX_METHOD").ok().as_deref() {
        None | Some("") | Some("laplace") => "laplace",
        Some("foce") => "foce",
        Some("focei") => "focei",
        Some(other) => panic!("FERX_METHOD must be laplace, foce or focei, not {other}"),
    };
    let rewritten = format!(
        "{head}\n[fit_options]\n  method = {method}\n  n_agq = 1\n  optimizer = {}\n  maxiter = {maxiter}\n  covariance = {covariance}\n  threads = {threads}\n{ode_opts}{multi}{kept}",
        args[3]
    );
    let path =
        std::env::temp_dir().join(format!("ferx_fit_{}_{}.ferx", std::process::id(), args[3]));
    std::fs::write(&path, rewritten).unwrap();
    let run = prepare_run(path.to_str().unwrap(), Some(&args[2])).expect("prepare_run");
    let mut options = run.parsed.fit_options.clone();
    options.threads = Some(threads);
    let mut init_params = run.init_params.clone();
    if let Ok(init_path) = std::env::var("FERX_INIT") {
        let init: Init =
            serde_json::from_str(&std::fs::read_to_string(init_path).expect("read FERX_INIT"))
                .expect("parse FERX_INIT");
        if let Some(t) = init.theta {
            assert_eq!(t.len(), init_params.theta.len(), "theta length");
            init_params.theta = t;
        }
        if let Some(s) = init.sigma {
            assert_eq!(s.len(), init_params.sigma.values.len(), "sigma length");
            init_params.sigma.values = s;
        }
        if let Some(o) = init.omega {
            let q = o.len();
            let m = DMatrix::from_fn(q, q, |i, j| o[i][j]);
            // Keep the model's own covariance structure (a dense start of zeros off the diagonal is still a block to estimate).
            init_params.omega = OmegaMatrix::from_matrix_with_mask(
                m,
                init_params.omega.eta_names.clone(),
                init_params.omega.diagonal,
                init_params.omega.free_mask.clone(),
            );
        }
        if let Some(o) = init.omega_iov {
            let q = o.len();
            let m = DMatrix::from_fn(q, q, |i, j| o[i][j]);
            let cur = init_params
                .omega_iov
                .clone()
                .expect("model declares no kappa parameters");
            init_params.omega_iov = Some(OmegaMatrix::from_matrix_with_mask(
                m,
                cur.eta_names.clone(),
                cur.diagonal,
                cur.free_mask.clone(),
            ));
        }
    }
    let t0 = std::time::Instant::now();
    let result = fit(&run.parsed.model, &run.population, &init_params, &options);
    let external = t0.elapsed().as_secs_f64();
    let _ = std::fs::remove_file(&path);
    match result {
        Ok(r) => {
            let q = r.omega.nrows();
            let omega_iov = r.omega_iov.as_ref().map(|o| {
                let k = o.nrows();
                (0..k)
                    .map(|i| (0..k).map(|j| o[(i, j)]).collect::<Vec<_>>())
                    .collect::<Vec<_>>()
            });
            println!("{}", serde_json::to_string_pretty(&json!({
                "tool": "ferx-core", "optimizer_requested": args[3], "optimizer": r.optimizer,
                "converged": r.converged, "ofv": r.ofv, "n_iterations": r.n_iterations,
                "wall_time_secs": r.wall_time_secs, "external_wall_secs": external,
                "theta": r.theta, "sigma": r.sigma,
                "omega": (0..q).map(|i| (0..q).map(|j| r.omega[(i, j)]).collect::<Vec<_>>()).collect::<Vec<_>>(),
                "omega_iov": omega_iov,
                "se_theta": r.se_theta, "se_sigma": r.se_sigma,
                "n_threads_used": r.n_threads_used,
            })).unwrap());
        }
        Err(e) => println!(
            "{}",
            serde_json::to_string_pretty(
                &json!({"tool": "ferx-core", "optimizer_requested": args[3], "error": e.to_string()})
            )
            .unwrap()
        ),
    }
}
