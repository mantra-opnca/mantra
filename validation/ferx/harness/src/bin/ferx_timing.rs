//! FeRx side of the issue #23 efficiency breakdown.
//!
//! `ferx_timing MODEL.ferx DATA.csv INIT.json [ODE_RELTOL ODE_ABSTOL]` times, in process, the pieces FeRx exposes: setup (`prepare_run`: parse
//! and compile), the conditional-mode solves of every subject (`find_ebe`, cold start) and the population exact-anchor Laplace objective given those
//! modes (`agq_population_nll`, n = 1), each once cold and three times warm. FeRx has no public gradient or observed Hessian, so none is timed (its
//! derivatives are finite differences of the objective). `INIT.json` gives the parameters (`theta`, `omega` dense, `sigma`, `omega_iov`).

use ferx_core::api::prepare_run;
use ferx_core::estimation::agq::agq_population_nll;
use ferx_core::estimation::inner_optimizer::find_ebe;
use ferx_core::types::{HessianAnchor, OmegaMatrix};
use nalgebra::DMatrix;
use serde::Deserialize;
use serde_json::json;
use std::time::Instant;

#[derive(Deserialize)]
struct Init {
    theta: Option<Vec<f64>>,
    omega: Option<Vec<Vec<f64>>>,
    sigma: Option<Vec<f64>>,
    omega_iov: Option<Vec<Vec<f64>>>,
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    assert!(
        args.len() == 4 || args.len() == 6,
        "usage: ferx_timing MODEL.ferx DATA.csv INIT.json [ODE_RELTOL ODE_ABSTOL]"
    );
    let mut text = std::fs::read_to_string(&args[1]).expect("read model");
    if args.len() == 6 {
        // Match the ODE tolerance of the MANTRA arm: replace the file's own `ode_reltol` / `ode_abstol` lines.
        text = text
            .lines()
            .map(|l| {
                let t = l.trim_start();
                if t.starts_with("ode_reltol") {
                    format!("  ode_reltol = {}", args[4])
                } else if t.starts_with("ode_abstol") {
                    format!("  ode_abstol = {}", args[5])
                } else {
                    l.to_string()
                }
            })
            .collect::<Vec<_>>()
            .join("\n");
    }
    let path = std::env::temp_dir().join(format!("ferx_timing_{}.ferx", std::process::id()));
    std::fs::write(&path, text).unwrap();
    let t0 = Instant::now();
    let run = prepare_run(path.to_str().unwrap(), Some(&args[2])).expect("prepare_run");
    let setup_seconds = t0.elapsed().as_secs_f64();
    let _ = std::fs::remove_file(&path);
    let init: Init = serde_json::from_str(&std::fs::read_to_string(&args[3]).unwrap()).unwrap();
    let mut params = run.init_params.clone();
    if let Some(t) = init.theta {
        params.theta = t;
    }
    if let Some(s) = init.sigma {
        params.sigma.values = s;
    }
    if let Some(o) = init.omega {
        let q = o.len();
        let m = DMatrix::from_fn(q, q, |i, j| o[i][j]);
        params.omega = OmegaMatrix::from_matrix_with_mask(
            m,
            params.omega.eta_names.clone(),
            params.omega.diagonal,
            params.omega.free_mask.clone(),
        );
    }
    if let Some(o) = init.omega_iov {
        let q = o.len();
        let m = DMatrix::from_fn(q, q, |i, j| o[i][j]);
        let cur = params
            .omega_iov
            .clone()
            .expect("model declares no kappa parameters");
        params.omega_iov = Some(OmegaMatrix::from_matrix_with_mask(
            m,
            cur.eta_names.clone(),
            cur.diagonal,
            cur.free_mask.clone(),
        ));
    }
    let model = &run.parsed.model;
    let mut modes = Vec::new();
    let mut objectives = Vec::new();
    let mut value = f64::NAN;
    for _ in 0..4 {
        let t = Instant::now();
        let ebes: Vec<_> = run
            .population
            .subjects
            .iter()
            .map(|s| find_ebe(model, s, &params, 200, 1e-10, None, None, 1))
            .collect();
        modes.push(t.elapsed().as_secs_f64());
        let etas: Vec<_> = ebes.iter().map(|e| e.eta.clone()).collect();
        let kappas: Vec<_> = ebes.iter().map(|e| e.kappas.clone()).collect();
        let t = Instant::now();
        value = agq_population_nll(
            model,
            &run.population,
            &params,
            &etas,
            &kappas,
            1,
            HessianAnchor::Exact,
        );
        objectives.push(t.elapsed().as_secs_f64());
    }
    println!("{}", serde_json::to_string_pretty(&json!({
        "tool": "ferx-core", "setup_seconds": setup_seconds,
        "mode_solve_cold_seconds": modes[0], "mode_solve_warm_seconds": modes[1..],
        "objective_given_modes_cold_seconds": objectives[0], "objective_given_modes_warm_seconds": objectives[1..],
        "objective_value": value,
        "note": "mode solves are cold-started every call (FeRx's find_ebe without a start); no public gradient or observed Hessian exists",
    })).unwrap());
}
