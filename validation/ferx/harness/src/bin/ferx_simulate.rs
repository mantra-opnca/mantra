//! FeRx data generator for the issue #23 calibration study.
//!
//! `ferx_simulate MODEL.ferx DATA.csv TRUTH.json N_REPLICATES SEED` simulates `N_REPLICATES` datasets from the model and the
//! design (doses, sampling times, covariates, occasions) in `DATA.csv`, at the natural-scale parameters in `TRUTH.json`
//! (`theta`, `omega` as a dense variance matrix, `sigma` as SDs, `omega_iov`), with FeRx's own `simulate_with_seed`. Prints one
//! JSON document `{"replicates": [{"draw": k, "rows": [{"id", "time", "cmt", "value"}]}]}` with the simulated continuous
//! observation of every scheduled observation record, before any censoring: applying a lower limit of quantification is the
//! caller's declared step, so both generators go through the same one.

use ferx_core::api::{prepare_run, simulate_with_seed};
use ferx_core::types::{OmegaMatrix, SimOutcome};
use nalgebra::DMatrix;
use serde::Deserialize;
use serde_json::json;

#[derive(Deserialize)]
struct Truth {
    theta: Vec<f64>,
    omega: Vec<Vec<f64>>,
    sigma: Vec<f64>,
    omega_iov: Option<Vec<Vec<f64>>>,
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    assert!(
        args.len() == 6,
        "usage: ferx_simulate MODEL.ferx DATA.csv TRUTH.json N_REPLICATES SEED"
    );
    let n: usize = args[4].parse().expect("N_REPLICATES");
    let seed: u64 = args[5].parse().expect("SEED");
    let mut run = prepare_run(&args[1], Some(&args[2])).expect("prepare_run");
    let truth: Truth =
        serde_json::from_str(&std::fs::read_to_string(&args[3]).expect("read truth"))
            .expect("parse truth");
    let mut params = run.init_params.clone();
    assert_eq!(truth.theta.len(), params.theta.len(), "theta length");
    params.theta = truth.theta;
    assert_eq!(truth.sigma.len(), params.sigma.values.len(), "sigma length");
    params.sigma.values = truth.sigma;
    let q = truth.omega.len();
    let m = DMatrix::from_fn(q, q, |i, j| truth.omega[i][j]);
    params.omega = OmegaMatrix::from_matrix_with_mask(
        m,
        params.omega.eta_names.clone(),
        params.omega.diagonal,
        params.omega.free_mask.clone(),
    );
    if let Some(o) = truth.omega_iov {
        let k = o.len();
        let m = DMatrix::from_fn(k, k, |i, j| o[i][j]);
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
    // `simulate` takes no fit options, so an ODE model would integrate at the tolerance baked into the compiled model rather than the file's
    // `[fit_options] ode_reltol/ode_abstol`; FeRx documents `sync_ode_solver_opts` as the way to give it the requested accuracy. This does not
    // remove the discrepancy `ferx_simulate_ode_check.py` measures on the Michaelis-Menten case (a tolerance-independent ~2% at 24 h).
    let opts = run.parsed.fit_options.clone();
    run.parsed.model.sync_ode_solver_opts(&opts);
    let results =
        simulate_with_seed(&run.parsed.model, &run.population, &params, n, seed).expect("simulate");
    // `simulate_with_seed` makes one parameter draw and `n` replicates of it (`sim`); key by both so the index base never matters.
    let mut replicates: std::collections::BTreeMap<(usize, usize), Vec<serde_json::Value>> =
        std::collections::BTreeMap::new();
    for r in &results {
        if let SimOutcome::Continuous { value } = r.outcome {
            replicates
                .entry((r.draw, r.sim))
                .or_default()
                .push(json!({"id": r.id, "time": r.time, "cmt": r.cmt, "value": value}));
        }
    }
    assert_eq!(
        replicates.len(),
        n,
        "expected {n} replicates, FeRx returned {}",
        replicates.len()
    );
    let out: Vec<_> = replicates
        .into_values()
        .enumerate()
        .map(|(k, rows)| json!({"draw": k, "rows": rows}))
        .collect();
    println!(
        "{}",
        serde_json::to_string(&json!({"seed": seed, "replicates": out})).unwrap()
    );
}
