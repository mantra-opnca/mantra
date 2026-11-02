//! FeRx side of the issue #225 endpoint comparison.
//!
//! `ferx_endpoint_decomposition MODEL.ferx DATA.csv POINT.json` evaluates FeRx's own
//! `individual_nll` at a declared parameter point and, for each subject, at the random effects the
//! point gives it (`eta`: an object keyed by subject id, the runner passes MANTRA's joint modes).
//! For each observation compartment it prints the subject's term on that compartment's records
//! alone, `individual_nll(those records) - individual_nll(no records)`: FeRx's conditional data
//! negative log-likelihood of one endpoint at the given point, without the `n/2 ln 2 pi` constant
//! FeRx drops (the runner adds it back). No fitting and no mode search.

use ferx_core::api::prepare_run;
use ferx_core::stats::likelihood::individual_nll;
use ferx_core::types::{OmegaMatrix, Subject};
use nalgebra::DMatrix;
use serde::Deserialize;
use serde_json::json;
use std::collections::BTreeMap;

#[derive(Deserialize)]
struct Point {
    theta: Option<Vec<f64>>,
    omega: Option<Vec<Vec<f64>>>,
    sigma: Option<Vec<f64>>,
    eta: BTreeMap<String, Vec<f64>>,
}

/// `subject` with only the observations `keep` selects, every per-observation vector filtered.
fn with_observations(subject: &Subject, keep: impl Fn(usize) -> bool) -> Subject {
    let mut out = subject.clone();
    let n = subject.obs_times.len();
    let indices: Vec<usize> = (0..n).filter(|&i| keep(i)).collect();
    fn pick<T: Clone>(v: &[T], n: usize, indices: &[usize]) -> Vec<T> {
        if v.len() == n {
            indices.iter().map(|&i| v[i].clone()).collect()
        } else {
            v.to_vec()
        }
    }
    out.obs_times = pick(&subject.obs_times, n, &indices);
    out.obs_raw_times = pick(&subject.obs_raw_times, n, &indices);
    out.observations = pick(&subject.observations, n, &indices);
    out.obs_cmts = pick(&subject.obs_cmts, n, &indices);
    out.obs_covariates = pick(&subject.obs_covariates, n, &indices);
    out.cens = pick(&subject.cens, n, &indices);
    out.occasions = pick(&subject.occasions, n, &indices);
    out.obs_l2 = pick(&subject.obs_l2, n, &indices);
    out
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 4 {
        eprintln!("usage: ferx_endpoint_decomposition MODEL.ferx DATA.csv POINT.json");
        std::process::exit(2);
    }
    let run = prepare_run(&args[1], Some(&args[2])).expect("prepare_run");
    let point: Point = serde_json::from_str(&std::fs::read_to_string(&args[3]).unwrap()).unwrap();
    let model = &run.parsed.model;
    let mut params = run.init_params.clone();
    if let Some(t) = &point.theta {
        params.theta = t.clone();
    }
    if let Some(s) = &point.sigma {
        params.sigma.values = s.clone();
    }
    if let Some(o) = &point.omega {
        let q = o.len();
        let m = DMatrix::from_fn(q, q, |i, j| o[i][j]);
        let diagonal = (0..q).all(|i| (0..q).all(|j| i == j || o[i][j] == 0.0));
        let names = params.omega.eta_names.clone();
        params.omega =
            OmegaMatrix::from_matrix_with_mask(m, names, diagonal, params.omega.free_mask.clone());
    }
    let mut subjects = Vec::new();
    for subject in &run.population.subjects {
        let eta = point
            .eta
            .get(&subject.id)
            .unwrap_or_else(|| panic!("no eta for subject {}", subject.id));
        let nll = |s: &Subject| {
            individual_nll(model, s, &params.theta, eta, &params.omega, &params.sigma.values)
        };
        let prior_only = nll(&with_observations(subject, |_| false));
        let mut compartments: Vec<usize> = subject.obs_cmts.clone();
        compartments.sort_unstable();
        compartments.dedup();
        let endpoints: Vec<serde_json::Value> = compartments
            .iter()
            .map(|&cmt| {
                let only = with_observations(subject, |i| subject.obs_cmts[i] == cmt);
                json!({
                    "cmt": cmt,
                    "records": only.obs_times.len(),
                    "data_nll_without_constant": nll(&only) - prior_only,
                })
            })
            .collect();
        subjects.push(json!({
            "subject": subject.id,
            "individual_nll": nll(subject),
            "prior_only": prior_only,
            "endpoints": endpoints,
        }));
    }
    println!("{}", json!({"subjects": subjects}));
}
