//! FeRx side of the issue #23 fixed-point comparison.
//!
//! `ferx-fixed-point MODEL.ferx DATA.csv POINT.json` evaluates FeRx at a declared natural-scale
//! parameter point (no fitting) and prints one JSON document with per-subject conditional
//! quantities and the population exact-anchor Laplace / AGQ objectives.
//!
//! The conditional score and Hessian are central finite differences of FeRx's own
//! `individual_nll` (FeRx exposes no public exact conditional Hessian), so every such row says
//! `h_source = "fd_of_individual_nll"`.

use ferx_core::api::prepare_run;
use ferx_core::estimation::agq::agq_population_nll;
use ferx_core::estimation::inner_optimizer::find_ebe;
use ferx_core::sens::provider::subject_eta_jacobian;
use ferx_core::stats::likelihood::{
    foce_subject_nll, individual_nll, individual_nll_iov, iov_occasion_groups,
};
use ferx_core::types::{HessianAnchor, OmegaMatrix};
use nalgebra::{DMatrix, DVector};
use serde::Deserialize;
use serde_json::json;

#[derive(Deserialize)]
struct Point {
    theta: Option<Vec<f64>>,
    /// Variance (co)variance matrix, row-major.
    omega: Option<Vec<Vec<f64>>>,
    /// Residual SDs.
    sigma: Option<Vec<f64>>,
    /// Inter-occasion (kappa) variance matrix; the model must declare `kappa` parameters.
    omega_iov: Option<Vec<Vec<f64>>>,
    /// "zero" (default), "mode", per-subject etas in population order, or an object keyed by
    /// subject id (the runner passes MANTRA's conditional modes so both tools are evaluated at
    /// the same eta).
    eta: Option<serde_json::Value>,
    #[serde(default)]
    agq_nodes: Vec<usize>,
    /// Optional warm start for FeRx's own conditional-mode search, an object keyed by subject id.
    /// Absent means FeRx's cold start (what a user of `find_ebe` gets). The runner warm-starts
    /// only the finite-difference stencils, so that a cold-start landing in a different
    /// stationary point of one subject cannot corrupt a chart derivative; the point-level
    /// comparison stays cold-started and reports that failure instead.
    ebe_start: Option<serde_json::Value>,
}

fn fd_gradient_hessian(
    f: &dyn Fn(&[f64]) -> f64,
    x: &[f64],
) -> (f64, Vec<f64>, Vec<Vec<f64>>, Vec<f64>) {
    let q = x.len();
    let f0 = f(x);
    // FERX_FD_SCALE scales the base step so the precision sweep in the README is reproducible; the
    // 0.5 default is the sweep's optimum (truncation vs round-off), see ferx_precision_sweeps.json.
    let scale: f64 = std::env::var("FERX_FD_SCALE")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0.5);
    let steps: Vec<f64> = x.iter().map(|v| scale * 1e-3 * (1.0 + v.abs())).collect();
    let at = |d: &[(usize, f64)]| {
        let mut y = x.to_vec();
        for &(i, s) in d {
            y[i] += s;
        }
        f(&y)
    };
    let mut g = vec![0.0; q];
    let mut h = vec![vec![0.0; q]; q];
    for i in 0..q {
        let hi = steps[i];
        // Richardson on the central difference: (4 D(h/2) - D(h)) / 3.
        let d = |s: f64| (at(&[(i, s)]) - at(&[(i, -s)])) / (2.0 * s);
        g[i] = (4.0 * d(hi / 2.0) - d(hi)) / 3.0;
        let dd = |s: f64| (at(&[(i, s)]) - 2.0 * f0 + at(&[(i, -s)])) / (s * s);
        h[i][i] = (4.0 * dd(hi / 2.0) - dd(hi)) / 3.0;
        for j in 0..i {
            let hj = steps[j];
            let c = |a: f64, b: f64| {
                (at(&[(i, a), (j, b)]) - at(&[(i, a), (j, -b)]) - at(&[(i, -a), (j, b)])
                    + at(&[(i, -a), (j, -b)]))
                    / (4.0 * a * b)
            };
            let v = (4.0 * c(hi / 2.0, hj / 2.0) - c(hi, hj)) / 3.0;
            h[i][j] = v;
            h[j][i] = v;
        }
    }
    (f0, g, h, steps)
}

fn logdet(h: &DMatrix<f64>) -> Option<f64> {
    h.clone()
        .cholesky()
        .map(|c| 2.0 * c.l().diagonal().iter().map(|d| d.ln()).sum::<f64>())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 4 {
        eprintln!("usage: ferx-fixed-point MODEL.ferx DATA.csv POINT.json");
        std::process::exit(2);
    }
    let run = prepare_run(&args[1], Some(&args[2])).expect("prepare_run");
    let point: Point = serde_json::from_str(&std::fs::read_to_string(&args[3]).unwrap()).unwrap();
    let model = &run.parsed.model;
    let mut params = run.init_params.clone();
    if let Some(t) = &point.theta {
        assert_eq!(t.len(), params.theta.len(), "theta length");
        params.theta = t.clone();
    }
    if let Some(s) = &point.sigma {
        assert_eq!(s.len(), params.sigma.values.len(), "sigma length");
        params.sigma.values = s.clone();
    }
    if let Some(o) = &point.omega {
        let q = o.len();
        let m = DMatrix::from_fn(q, q, |i, j| o[i][j]);
        let diagonal = (0..q).all(|i| (0..q).all(|j| i == j || o[i][j] == 0.0));
        let mask = DMatrix::from_fn(q, q, |i, j| i == j || o[i][j] != 0.0);
        let names = params.omega.eta_names.clone();
        let _ = mask;
        params.omega =
            OmegaMatrix::from_matrix_with_mask(m, names, diagonal, params.omega.free_mask.clone());
    }

    if let Some(o) = &point.omega_iov {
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
    let n_kappa = params.omega_iov.as_ref().map_or(0, |o| o.matrix.nrows());

    // Inner-solve tolerance; an ODE case may need a looser value than the analytical default.
    let ebe_tol: f64 = std::env::var("FERX_EBE_TOL")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1e-10);
    // FeRx's own default for fits is `inner_restarts = 1` (types.rs FitOptions); restarts apply only to a cold start.
    let restarts: usize = std::env::var("FERX_EBE_RESTARTS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1);
    let mut subjects = Vec::new();
    let mut eta_hats: Vec<DVector<f64>> = Vec::new();
    let mut ebe_kappas: Vec<Vec<DVector<f64>>> = Vec::new();
    let mut jitter_correction = 0.0_f64;
    for (si, s) in run.population.subjects.iter().enumerate() {
        let q_eta_dim = params.omega.matrix.nrows();
        let n_occ = if n_kappa > 0 {
            iov_occasion_groups(s).len()
        } else {
            0
        };
        // Stacked latent [eta; kappa of occasion 0; kappa of occasion 1; ...], FeRx's `stack_mode` order.
        let q = q_eta_dim + n_occ * n_kappa;
        let start: Option<Vec<f64>> = match &point.ebe_start {
            Some(serde_json::Value::Object(map)) => {
                Some(serde_json::from_value(map[&s.id].clone()).unwrap())
            }
            _ => None,
        };
        let ebe = find_ebe(
            model,
            s,
            &params,
            200,
            ebe_tol,
            start.as_deref(),
            None,
            restarts,
        );
        let ebe_stacked: Vec<f64> = ebe
            .eta
            .iter()
            .cloned()
            .chain(ebe.kappas.iter().flat_map(|k| k.iter().cloned()))
            .collect();
        let eta: Vec<f64> = match &point.eta {
            Some(serde_json::Value::String(m)) if m == "mode" => ebe_stacked.clone(),
            Some(serde_json::Value::Array(rows)) => {
                serde_json::from_value(rows[si].clone()).unwrap()
            }
            Some(serde_json::Value::Object(map)) => {
                serde_json::from_value(map[&s.id].clone()).unwrap()
            }
            _ => vec![0.0; q],
        };
        let f = |e: &[f64]| {
            if n_kappa == 0 {
                individual_nll(
                    model,
                    s,
                    &params.theta,
                    e,
                    &params.omega,
                    &params.sigma.values,
                )
            } else {
                let kappas: Vec<Vec<f64>> =
                    e[q_eta_dim..].chunks(n_kappa).map(|c| c.to_vec()).collect();
                individual_nll_iov(
                    model,
                    s,
                    &params.theta,
                    &e[..q_eta_dim],
                    &kappas,
                    &params.omega,
                    params.omega_iov.as_ref(),
                    &params.sigma.values,
                )
            }
        };
        // Issue #222: FeRx's own FOCE (interaction off) and FOCE-I (interaction on) subject terms
        // at its own conditional mode and Jacobian there (`foce_subject_nll`, exact as FeRx
        // computes them), and FO as an *emulation*: FeRx has no FO method, so its FOCE formula
        // is evaluated at eta_hat = 0 with the Jacobian at zero. Each is 1/2 (-2LL) without the
        // n_obs/2 ln 2 pi constant (the runner adds it). Single-level subjects only.
        let lower_laplace = if n_kappa == 0 {
            let foce = |eta_hat: &DVector<f64>, h: &DMatrix<f64>, interaction: bool| {
                foce_subject_nll(
                    model,
                    s,
                    &params.theta,
                    eta_hat,
                    h,
                    &params.omega,
                    &params.sigma.values,
                    &params.residual_correlations,
                    interaction,
                )
            };
            let zeros = DVector::zeros(q_eta_dim);
            let fo = subject_eta_jacobian(model, s, &params.theta, zeros.as_slice())
                .map(|jac| {
                    let rows = jac.len() / q_eta_dim.max(1);
                    let h0 = DMatrix::from_row_slice(rows, q_eta_dim, &jac);
                    foce(&zeros, &h0, false)
                });
            json!({
                "foce": foce(&ebe.eta, &ebe.h_matrix, false),
                "focei": foce(&ebe.eta, &ebe.h_matrix, true),
                "fo_emulation": fo,
                "fo_emulation_unavailable_reason": fo.is_none().then_some(
                    "ferx_core::sens::provider::subject_eta_jacobian has no analytic Jacobian for this model; its finite-difference fallback is private"),
            })
        } else {
            json!({"unavailable_reason": "occasion-level (kappa) subjects: the lower-Laplace arms compare single-level subjects only"})
        };
        let (q_eta, g, h, steps) = fd_gradient_hessian(&f, &eta);
        // Same quantities at the conditional mode: the exact Laplace term needs H there.
        let mode: Vec<f64> = ebe_stacked.clone();
        let (q_mode, g_mode, h_mode, _) = fd_gradient_hessian(&f, &mode);
        let h_mode_m = DMatrix::from_fn(q, q, |i, j| h_mode[i][j]);
        subjects.push(json!({
            "lower_laplace": lower_laplace,
            "subject": s.id, "n_obs": s.obs_times.len(), "n_quantified": s.cens.iter().filter(|c| **c == 0).count(),
            "eta": eta, "q": q_eta, "score": g, "hessian": h, "fd_steps": steps,
            "mode": {"eta": mode, "q": q_mode, "score_fd": g_mode, "hessian": h_mode,
                     "log_det_hessian": logdet(&h_mode_m),
                     "ebe_nll": ebe.nll, "grad_norm": ebe.grad_norm,
                     "converged": ebe.converged, "used_fallback": ebe.used_fallback,
                     "hard_reject": ebe.hard_reject},
        }));
        eta_hats.push(ebe.eta.clone());
        ebe_kappas.push(ebe.kappas.clone());
        // FeRx's `build_proposal` factors H + diag(max(1e-6 |H_ii|, 1e-10)) (agq.rs, documented in its
        // own tests as a systematic offset). Remove exactly that term using FeRx's own mode Hessian.
        let mut jittered = h_mode_m.clone();
        for i in 0..q {
            jittered[(i, i)] += (1e-6 * h_mode_m[(i, i)].abs()).max(1e-10);
        }
        if let (Some(a), Some(b)) = (logdet(&jittered), logdet(&h_mode_m)) {
            jitter_correction += 0.5 * (a - b);
        } else {
            jitter_correction = f64::NAN;
        }
    }
    let kappas: Vec<Vec<DVector<f64>>> = ebe_kappas;
    let laplace_n1 = agq_population_nll(
        model,
        &run.population,
        &params,
        &eta_hats,
        &kappas,
        1,
        HessianAnchor::Exact,
    );
    let mut objectives = vec![json!({
        "objective_id": "laplace_exact_hessian_n1",
        "value": laplace_n1,
        "jitter_correction": jitter_correction,
        "value_jitter_removed": laplace_n1 - jitter_correction})];
    objectives.push(json!({
        "objective_id": "focei_gauss_newton",
        "value": agq_population_nll(model, &run.population, &params, &eta_hats, &kappas, 1, HessianAnchor::GaussNewton)}));
    for k in &point.agq_nodes {
        objectives.push(json!({
            "objective_id": format!("agq_exact_hessian_n{k}"),
            "value": agq_population_nll(model, &run.population, &params, &eta_hats, &kappas, *k, HessianAnchor::Exact)}));
    }
    println!("{}", serde_json::to_string_pretty(&json!({
        "tool": "ferx-core", "ferx_commit": "4a9510fedd1b99a809cd037e2af4b9020a58a778", "inner_restarts": restarts,
        "h_source": "fd_of_individual_nll",
        "theta": params.theta, "sigma": params.sigma.values,
        "omega": (0..params.omega.matrix.nrows()).map(|i| (0..params.omega.matrix.ncols()).map(|j| params.omega.matrix[(i,j)]).collect::<Vec<_>>()).collect::<Vec<_>>(),
        "subjects": subjects, "objectives": objectives,
    })).unwrap());
}
