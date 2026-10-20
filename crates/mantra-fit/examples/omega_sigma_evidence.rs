//! Issue #97: the evidence for the `omega` and `sigma` expression leaves.
//!
//! Writes `validation/omega_sigma_leaves/reports/evidence_{smoke,full}.json` (`--mode smoke` or
//! `--mode full`, or an explicit `--output PATH`):
//!
//! - **derivative_checks** — the exact Laplace gradient and Hessian of a model that reads the leaf
//!   against central differences of the re-optimized Laplace objective, for `omega` in the
//!   variance/covariance and SD/correlation forms and for `sigma`; and the engine's third and
//!   fourth order joint tensors through a `sigma` read against differences of the next-lower order.
//! - **recovery** — the primary evidence: parameter recovery through the default `Rtr` on cohorts
//!   the generator draws itself, for the leaf, its naive control and a wrong-form control.
//! - **equivalence** — the leaf fit is the naive fit reparametrized, at every seed: the estimate
//!   relation and the maximized objective agree to solver precision.
//!
//! `tests/omega_sigma_recovery.rs` asserts the same claims every commit (heavy ones under
//! `just check-heavy`) on the identical `support/omega_sigma.rs` code, so this example only runs on
//! demand to regenerate the committed evidence at a larger scale.
//!
//! Run: `cargo run -p mantra-fit --release --example omega_sigma_evidence -- --mode smoke`
use mantra_types::math;

#[path = "../tests/support/omega_sigma.rs"]
mod support;

use mantra_data::SubjectEvents;
use mantra_engine::{conditional_nll_joint_higher_order_derivatives, evaluate_subject};
use mantra_information::subject_laplace_implicit_function_theorem_closure;
use mantra_manifolds::CovarianceChart;
use mantra_manifolds::SpdPoint;
use mantra_model::{ExecutableModelPlan, GradingPolicy, RuntimePolicy};
use serde_json::{json, Value};
use support::{
    fit, median, omega_cohort, rate_log_variance, sigma_cohort, Fitted, OmegaModel, SigmaModel,
    SUBJECTS, TRUE_CL, TRUE_K_MEAN, TRUE_OMEGA, TRUE_OMEGA_DIAG, TRUE_SIGMA_ADD, TRUE_SIGMA_LN,
    TRUE_SIGMA_PROP, TRUE_V, TRUE_V_MEAN,
};

fn args() -> (bool, Option<String>) {
    let raw: Vec<String> = std::env::args().collect();
    let mut full = false;
    let mut output = None;
    let mut i = 1;
    while i < raw.len() {
        match raw[i].as_str() {
            "--mode" if i + 1 < raw.len() => {
                full = raw[i + 1] == "full";
                i += 2;
            }
            "--output" if i + 1 < raw.len() => {
                output = Some(raw[i + 1].clone());
                i += 2;
            }
            _ => i += 1,
        }
    }
    (full, output)
}

/// `plan` at the `[fixed_log; residual_log; omega_log_cholesky]` coordinate `theta`.
fn at_theta(plan: &ExecutableModelPlan, theta: &[f64]) -> ExecutableModelPlan {
    let p = plan.fixed_parameter_ids.len();
    let r = plan.residual_parameter_ids().len();
    let free = plan.omega_free_dimension();
    let updated = plan
        .with_fixed_log_coordinates(&theta[..p])
        .unwrap()
        .with_residual_log_coordinates(&theta[p..p + r])
        .unwrap();
    let omega = plan.expand_omega_like(
        SpdPoint::from_coordinates(free, &theta[p + r..])
            .unwrap()
            .matrix(),
    );
    updated.with_omega(&omega).unwrap()
}

fn theta_of(plan: &ExecutableModelPlan) -> Vec<f64> {
    let mut theta = plan.fixed_log_coordinates();
    theta.extend(plan.residual_log_coordinates());
    theta.extend(
        plan.free_omega_chart_point()
            .unwrap()
            .coordinates()
            .unwrap(),
    );
    theta
}

/// The exact subject Laplace gradient and Hessian against central differences of the objective
/// that re-optimizes the conditional mode at every perturbed `theta`.
fn closure_check(label: &str, plan: &ExecutableModelPlan, subject: &SubjectEvents) -> Value {
    let policy = RuntimePolicy::default();
    let closure =
        subject_laplace_implicit_function_theorem_closure(plan, subject, &policy).unwrap();
    let theta0 = theta_of(plan);
    let n = theta0.len();
    let objective = |theta: &[f64]| {
        evaluate_subject(&at_theta(plan, theta), subject, &policy)
            .unwrap()
            .laplace_nll
    };
    let h = 1e-4;
    let mut gradient_error = 0.0_f64;
    for c in 0..n {
        let shifted = |sign: f64| {
            let mut x = theta0.clone();
            x[c] += sign * h;
            x
        };
        let fd = (objective(&shifted(1.0)) - objective(&shifted(-1.0))) / (2.0 * h);
        gradient_error = gradient_error.max((closure.gradient[c] - fd).abs() / fd.abs().max(1.0));
    }
    let h2 = 2e-4;
    let mut hessian_error = 0.0_f64;
    for a in 0..n {
        for b in a..n {
            let at = |da: f64, db: f64| {
                let mut x = theta0.clone();
                x[a] += da;
                x[b] += db;
                objective(&x)
            };
            let fd = if a == b {
                (at(h2, 0.0) - 2.0 * at(0.0, 0.0) + at(-h2, 0.0)) / (h2 * h2)
            } else {
                (at(h2, h2) - at(h2, -h2) - at(-h2, h2) + at(-h2, -h2)) / (4.0 * h2 * h2)
            };
            hessian_error =
                hessian_error.max((closure.hessian[a][b] - fd).abs() / fd.abs().max(1.0));
        }
    }
    json!({
        "model": label,
        "coordinates": n,
        "gradient_max_relative_error": gradient_error,
        "hessian_max_relative_error": hessian_error,
    })
}

/// The engine's dense third and fourth order joint tensors through a `sigma` read against central
/// differences of the next-lower order along every joint coordinate.
fn tensor_check(plan: &ExecutableModelPlan, subject: &SubjectEvents) -> Vec<Value> {
    let eta = [0.12, -0.08];
    let p = plan.fixed_parameter_ids.len();
    let r = plan.residual_parameter_ids().len();
    let n = p + r + eta.len();
    let dual_at = |x: &[f64]| {
        let moved = plan
            .with_fixed_log_coordinates(&x[..p])
            .unwrap()
            .with_residual_log_coordinates(&x[p..p + r])
            .unwrap();
        conditional_nll_joint_higher_order_derivatives(
            &moved,
            subject,
            &x[p + r..],
            GradingPolicy::Dense,
            RuntimePolicy::default().generic_ode_solver,
        )
        .unwrap()
    };
    let mut x0 = plan.fixed_log_coordinates();
    x0.extend(plan.residual_log_coordinates());
    x0.extend_from_slice(&eta);
    let centre = dual_at(&x0);
    let h = 1e-4;
    let (mut third, mut fourth) = (0.0_f64, 0.0_f64);
    for l in 0..n {
        let shifted = |sign: f64| {
            let mut x = x0.clone();
            x[l] += sign * h;
            x
        };
        let (up, dn) = (dual_at(&shifted(1.0)), dual_at(&shifted(-1.0)));
        for i in 0..n {
            for j in i..n {
                let fd = (up.d2[i][j] - dn.d2[i][j]) / (2.0 * h);
                let a = centre.d3[[i, j, l]];
                third = third.max((a - fd).abs() / a.abs().max(1.0));
                for k in j..n {
                    let fd = (up.d3[[i, j, k]] - dn.d3[[i, j, k]]) / (2.0 * h);
                    let a = centre.d4[[i, j, k, l]];
                    fourth = fourth.max((a - fd).abs() / a.abs().max(1.0));
                }
            }
        }
    }
    vec![
        json!({"model": "sigma_variance_form", "order": 3, "max_relative_error": third}),
        json!({"model": "sigma_variance_form", "order": 4, "max_relative_error": fourth}),
    ]
}

fn relative_percent(estimate: f64, truth: f64) -> f64 {
    100.0 * (estimate - truth) / truth
}

fn summary(estimates: &[f64], truth: f64) -> Value {
    let mut relative: Vec<f64> = estimates
        .iter()
        .map(|e| relative_percent(*e, truth))
        .collect();
    relative.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = relative.len();
    json!({
        "truth": truth,
        "estimates": estimates,
        "median_bias_pct": median(relative.clone()),
        "q1_bias_pct": relative[n / 4],
        "q3_bias_pct": relative[(3 * n) / 4],
    })
}

fn fit_rows(fits: &[Fitted], key: &str, residual: bool) -> Vec<f64> {
    fits.iter()
        .map(|f| {
            if residual {
                f.residual[key]
            } else {
                f.fixed[key]
            }
        })
        .collect()
}

fn main() {
    let (full, output) = args();
    let seeds: Vec<u64> = (1..=if full { 24 } else { 8 }).collect();

    // Derivative checks at the start plans (away from the optimum, so no gradient vanishes).
    let omega_population = omega_cohort(1, SUBJECTS);
    let sigma_population = sigma_cohort(1, SUBJECTS);
    let omega_subject = &omega_population.subjects[0];
    let sigma_subject = &sigma_population.subjects[0];
    let sigma_plan = SigmaModel::VarianceForm.start_plan();
    let derivative_checks = json!({
        "closure": [
            closure_check("omega_variance_form", &OmegaModel::VarianceForm.start_plan(), omega_subject),
            closure_check("omega_sd_form", &OmegaModel::SdForm.start_plan(), omega_subject),
            closure_check("sigma_variance_form", &sigma_plan, sigma_subject),
        ],
        "tensors": tensor_check(&sigma_plan, sigma_subject),
    });

    // Recovery.
    let omega_cohorts: Vec<_> = seeds.iter().map(|&s| omega_cohort(s, SUBJECTS)).collect();
    let sigma_cohorts: Vec<_> = seeds.iter().map(|&s| sigma_cohort(s, SUBJECTS)).collect();
    let omega_models = [
        OmegaModel::VarianceForm,
        OmegaModel::SdForm,
        OmegaModel::Naive,
        OmegaModel::WrongForm,
    ];
    let sigma_models = [
        SigmaModel::VarianceForm,
        SigmaModel::Naive,
        SigmaModel::WrongForm,
    ];
    let omega_fits: Vec<(OmegaModel, Vec<Fitted>)> = omega_models
        .iter()
        .map(|&model| {
            (
                model,
                omega_cohorts
                    .iter()
                    .map(|population| fit(&model.start_plan(), population))
                    .collect(),
            )
        })
        .collect();
    let sigma_fits: Vec<(SigmaModel, Vec<Fitted>)> = sigma_models
        .iter()
        .map(|&model| {
            (
                model,
                sigma_cohorts
                    .iter()
                    .map(|population| fit(&model.start_plan(), population))
                    .collect(),
            )
        })
        .collect();

    let omega_recovery: Vec<Value> = omega_fits
        .iter()
        .map(|(model, fits)| {
            json!({
                "model": model.name(),
                "K": summary(&fit_rows(fits, "K", false), TRUE_K_MEAN),
                "V": summary(&fit_rows(fits, "V", false), TRUE_V),
                "converged": fits.iter().filter(|f| f.converged).count(),
                "fits": fits.len(),
                "max_gradient_norm": fits.iter().map(|f| f.gradient_norm).fold(0.0_f64, f64::max),
            })
        })
        .collect();
    let sigma_recovery: Vec<Value> = sigma_fits
        .iter()
        .map(|(model, fits)| {
            json!({
                "model": model.name(),
                "V": summary(&fit_rows(fits, "V", false), TRUE_V_MEAN),
                "CL": summary(&fit_rows(fits, "CL", false), TRUE_CL),
                "SIGMA_LN": summary(&fit_rows(fits, "SIGMA_LN", true), TRUE_SIGMA_LN),
                "converged": fits.iter().filter(|f| f.converged).count(),
                "fits": fits.len(),
                "max_gradient_norm": fits.iter().map(|f| f.gradient_norm).fold(0.0_f64, f64::max),
            })
        })
        .collect();

    // Equivalence: leaf vs naive, per seed.
    let by_omega = |m: OmegaModel| &omega_fits.iter().find(|(x, _)| *x == m).unwrap().1;
    let by_sigma = |m: SigmaModel| &sigma_fits.iter().find(|(x, _)| *x == m).unwrap().1;
    let (leaf, sd_form, naive) = (
        by_omega(OmegaModel::VarianceForm),
        by_omega(OmegaModel::SdForm),
        by_omega(OmegaModel::Naive),
    );
    let omega_equivalence: Vec<Value> = (0..seeds.len())
        .map(|i| {
            let omega = [
                [leaf[i].omega[0][0], leaf[i].omega[0][1]],
                [leaf[i].omega[1][0], leaf[i].omega[1][1]],
            ];
            let implied = naive[i].fixed["K"] * math::exp(0.5 * rate_log_variance(&omega));
            json!({
                "seed": seeds[i],
                "reparametrization_relative_error": (leaf[i].fixed["K"] - implied).abs() / implied,
                "objective_difference": (leaf[i].objective - naive[i].objective).abs(),
                "form_relative_difference":
                    (leaf[i].fixed["K"] - sd_form[i].fixed["K"]).abs() / leaf[i].fixed["K"],
            })
        })
        .collect();
    let (leaf, naive, wrong) = (
        by_sigma(SigmaModel::VarianceForm),
        by_sigma(SigmaModel::Naive),
        by_sigma(SigmaModel::WrongForm),
    );
    let sigma_equivalence: Vec<Value> = (0..seeds.len())
        .map(|i| {
            let sigma = naive[i].residual["SIGMA_LN"];
            let implied = naive[i].fixed["V"] * math::exp(-0.5 * sigma * sigma);
            let implied_wrong = naive[i].fixed["V"] * math::exp(-0.5 * sigma);
            json!({
                "seed": seeds[i],
                "reparametrization_relative_error": (leaf[i].fixed["V"] - implied).abs() / implied,
                "wrong_form_reparametrization_relative_error":
                    (wrong[i].fixed["V"] - implied_wrong).abs() / implied_wrong,
                "objective_difference": (leaf[i].objective - naive[i].objective).abs(),
            })
        })
        .collect();

    let report = json!({
        "issue": 97,
        "mode": if full { "full" } else { "smoke" },
        "subjects_per_cohort": SUBJECTS,
        "seeds": seeds,
        "truth": {
            "omega": {
                "V": TRUE_V, "K_MEAN": TRUE_K_MEAN, "omega": TRUE_OMEGA,
                "rate_log_variance": rate_log_variance(&TRUE_OMEGA),
                "sigma_add": TRUE_SIGMA_ADD, "sigma_prop": TRUE_SIGMA_PROP,
            },
            "sigma": {
                "V_mean": TRUE_V_MEAN, "CL": TRUE_CL, "sigma_ln": TRUE_SIGMA_LN,
                "omega_diagonal": TRUE_OMEGA_DIAG,
            },
        },
        "derivative_checks": derivative_checks,
        "recovery": {"omega": omega_recovery, "sigma": sigma_recovery},
        "equivalence": {"omega": omega_equivalence, "sigma": sigma_equivalence},
    });
    let path = output.unwrap_or_else(|| {
        format!(
            "validation/omega_sigma_leaves/reports/evidence_{}.json",
            if full { "full" } else { "smoke" }
        )
    });
    std::fs::create_dir_all(std::path::Path::new(&path).parent().unwrap()).unwrap();
    std::fs::write(&path, serde_json::to_string_pretty(&report).unwrap() + "\n").unwrap();
    println!("wrote {path}");
}
