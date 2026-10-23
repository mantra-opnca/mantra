//! The quadratic separation of predicted laws (issue #50) against its own definition computed by
//! hand from the engine's predictions, and its refusal of a law outside the normal family; the
//! first-order marginal-law separation against an independent closed-form reference.

#![allow(clippy::needless_range_loop)]

mod support;

use mantra_engine::{simulate_subject, PredictionRecordState};
use mantra_model::{load_model_package, ModelPackage};
use mantra_screening::separation::separation;
use mantra_screening::StageStatus;
use serde_json::Value;
use support::*;

fn package_with(edit: impl Fn(&mut Value)) -> ModelPackage {
    let mut value: Value = serde_json::from_slice(&base_model_bytes()).unwrap();
    edit(&mut value);
    load_model_package(&serde_json::to_vec(&value).unwrap())
        .unwrap()
        .package
}

#[test]
fn the_separation_is_the_sum_of_squared_standardized_mean_differences_under_each_law() {
    let (_, population) = base_events();
    let a = package_with(|_| {});
    let b = package_with(|v| {
        v["scientific_model"]["parameters"][1]["value"] = serde_json::json!(40.0); // V doubled
        v["scientific_model"]["parameters"][3]["value"] = serde_json::json!(0.2);
        // SIGMA_ADD
    });
    let plan_a = a.compile().unwrap();
    let plan_b = b.compile().unwrap();
    let solver = mantra_model::RuntimePolicy::default().generic_ode_solver;
    let pair = separation("a", "b", &plan_a, &plan_b, &population, solver);
    assert_eq!(pair.status, StageStatus::Completed, "{pair:?}");

    // By hand: predictions at eta = 0, the normal family's 1/variance under each law.
    let (mut sum_a, mut sum_b, mut records) = (0.0, 0.0, 0u64);
    for subject in &population.subjects {
        let pa = simulate_subject(&plan_a, subject, &[0.0; 3], solver).unwrap();
        let pb = simulate_subject(&plan_b, subject, &[0.0; 3], solver).unwrap();
        for (x, y) in pa.iter().zip(&pb) {
            assert_eq!(x.source_row, y.source_row);
            if x.record_state != PredictionRecordState::Observed {
                continue;
            }
            let d = x.prediction - y.prediction;
            let var_a = plan_a.endpoint_residual(0).variance(x.prediction, None);
            let var_b = plan_b.endpoint_residual(0).variance(y.prediction, None);
            sum_a += d * d / var_a;
            sum_b += d * d / var_b;
            records += 1;
        }
    }
    assert_eq!(pair.records_summed, records);
    assert!((pair.under_law_of_a.unwrap() - sum_a).abs() <= 1e-9 * sum_a.max(1.0));
    assert!((pair.under_law_of_b.unwrap() - sum_b).abs() <= 1e-9 * sum_b.max(1.0));
    let minimum = pair.minimum.unwrap();
    assert!((minimum - sum_a.min(sum_b)).abs() <= 1e-9 * minimum.max(1.0));
    assert!(sum_a > 0.0 && sum_a != sum_b);
    // Symmetric in the pair up to the law each sum is taken under.
    let swapped = separation("b", "a", &plan_b, &plan_a, &population, solver);
    assert_eq!(swapped.under_law_of_a, pair.under_law_of_b);
    assert_eq!(swapped.minimum, pair.minimum);
    // The same law gives zero.
    let same = separation("a", "a", &plan_a, &plan_a, &population, solver);
    assert_eq!(same.minimum, Some(0.0));
}

#[test]
fn a_law_outside_the_normal_family_is_unsupported_by_name() {
    let (_, population) = base_events();
    let a = package_with(|_| {});
    let log_normal = package_with(|v| {
        v["scientific_model"]["endpoints"][0]["likelihood"] =
            serde_json::json!({"kind": "log_normal", "sigma_log": "SIGMA_PROP"});
        v["scientific_model"]["parameters"]
            .as_array_mut()
            .unwrap()
            .retain(|p| p["id"] != "SIGMA_ADD");
    });
    let solver = mantra_model::RuntimePolicy::default().generic_ode_solver;
    let pair = separation(
        "a",
        "ln",
        &a.compile().unwrap(),
        &log_normal.compile().unwrap(),
        &population,
        solver,
    );
    assert_eq!(pair.status, StageStatus::Unsupported);
    assert_eq!(
        pair.reason.as_deref(),
        Some("observation_law_not_normal_family")
    );
    assert!(pair.minimum.is_none());
}

/// The closed-form one-compartment oral concentration after 100 at time zero.
fn oral_concentration(cl: f64, v: f64, ka: f64, t: f64) -> f64 {
    let exp = mantra_types::math::exp;
    let k = cl / v;
    100.0 * ka / (v * (ka - k)) * (exp(-k * t) - exp(-ka * t))
}

/// `x = A^-1 b` by Gaussian elimination with partial pivoting.
fn solve(a: &[Vec<f64>], b: &[f64]) -> Vec<f64> {
    let n = b.len();
    let mut m: Vec<Vec<f64>> = a
        .iter()
        .zip(b)
        .map(|(row, bi)| {
            let mut r = row.clone();
            r.push(*bi);
            r
        })
        .collect();
    for col in 0..n {
        let pivot = (col..n)
            .max_by(|&i, &j| m[i][col].abs().total_cmp(&m[j][col].abs()))
            .unwrap();
        m.swap(col, pivot);
        for row in col + 1..n {
            let f = m[row][col] / m[col][col];
            for k in col..=n {
                m[row][k] -= f * m[col][k];
            }
        }
    }
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut v = m[i][n];
        for k in i + 1..n {
            v -= m[i][k] * x[k];
        }
        x[i] = v / m[i][i];
    }
    x
}

/// The reference first-order marginal law of one subject's observed records under a package:
/// the closed form at eta = 0, its eta Jacobian by central finite differences of the closed form,
/// `J Omega J^T` plus the residual variance on the diagonal.
fn reference_law(package: &ModelPackage, times: &[f64]) -> (Vec<f64>, Vec<Vec<f64>>) {
    let model = &package.scientific_model;
    let value = |id: &str| {
        model
            .parameters
            .iter()
            .find(|p| p.id.0 == id)
            .unwrap()
            .value
    };
    let (cl, v, ka) = (value("CL"), value("V"), value("Ka"));
    let omega = &model.random_effects[0].covariance;
    let exp = mantra_types::math::exp;
    let f = |eta: [f64; 3], t: f64| {
        oral_concentration(cl * exp(eta[0]), v * exp(eta[1]), ka * exp(eta[2]), t)
    };
    let h = 1e-5;
    let plan = package.compile().unwrap();
    let residual = plan.endpoint_residual(0);
    let mean: Vec<f64> = times.iter().map(|t| f([0.0; 3], *t)).collect();
    let jac: Vec<[f64; 3]> = times
        .iter()
        .map(|t| {
            let mut row = [0.0; 3];
            for (a, cell) in row.iter_mut().enumerate() {
                let (mut up, mut down) = ([0.0; 3], [0.0; 3]);
                up[a] = h;
                down[a] = -h;
                *cell = (f(up, *t) - f(down, *t)) / (2.0 * h);
            }
            row
        })
        .collect();
    let n = times.len();
    let mut sigma = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..n {
            for a in 0..3 {
                for b in 0..3 {
                    sigma[i][j] += jac[i][a] * omega[a][b] * jac[j][b];
                }
            }
        }
        sigma[i][i] += residual.variance(mean[i], None);
    }
    (mean, sigma)
}

/// The Gaussian Fisher-Rao quadratic form at the law `(_, s)`, by explicit inverses.
fn reference_form(mean_a: &[f64], s_a: &[Vec<f64>], mean_b: &[f64], s_b: &[Vec<f64>]) -> f64 {
    let n = mean_a.len();
    let d: Vec<f64> = (0..n).map(|i| mean_a[i] - mean_b[i]).collect();
    let mean_term: f64 = solve(s_a, &d).iter().zip(&d).map(|(x, y)| x * y).sum();
    // M = S_a^-1 (S_a - S_b), column by column; then tr(M M).
    let delta: Vec<Vec<f64>> = (0..n)
        .map(|i| (0..n).map(|j| s_a[i][j] - s_b[i][j]).collect())
        .collect();
    let columns: Vec<Vec<f64>> = (0..n)
        .map(|j| solve(s_a, &(0..n).map(|i| delta[i][j]).collect::<Vec<_>>()))
        .collect();
    let mut trace = 0.0;
    for i in 0..n {
        for k in 0..n {
            trace += columns[k][i] * columns[i][k];
        }
    }
    mean_term + 0.5 * trace
}

/// The first-order marginal-law separation (`SeparationLaw::FirstOrderMarginalLaws`) against an
/// independent reference: the closed-form oral concentration, its eta Jacobian by finite
/// differences of the closed form (not the engine's sensitivities) and the quadratic form by
/// Gaussian elimination (not the production Cholesky), on a pair that differs in V, in the
/// residual error and in the V variance.
#[test]
fn the_population_separation_is_the_gaussian_quadratic_form_of_first_order_marginal_laws() {
    use mantra_screening::separation::population_separation;
    let (_, population) = base_events();
    let a = package_with(|_| {});
    let b = package_with(|v| {
        v["scientific_model"]["parameters"][1]["value"] = serde_json::json!(24.0);
        v["scientific_model"]["parameters"][4]["value"] = serde_json::json!(0.08);
        v["scientific_model"]["random_effects"][0]["covariance"][1][1] = serde_json::json!(0.09);
    });
    let (plan_a, plan_b) = (a.compile().unwrap(), b.compile().unwrap());
    let solver = mantra_model::RuntimePolicy::default().generic_ode_solver;
    let pair = population_separation("a", "b", &plan_a, &plan_b, &population, solver);
    assert_eq!(pair.status, StageStatus::Completed, "{pair:?}");
    let (mut under_a, mut under_b, mut records) = (0.0, 0.0, 0u64);
    for subject in &population.subjects {
        let predictions = simulate_subject(&plan_a, subject, &[0.0; 3], solver).unwrap();
        let times: Vec<f64> = predictions
            .iter()
            .filter(|p| p.record_state == PredictionRecordState::Observed)
            .map(|p| p.time)
            .collect();
        let (ma, sa) = reference_law(&a, &times);
        let (mb, sb) = reference_law(&b, &times);
        under_a += reference_form(&ma, &sa, &mb, &sb);
        under_b += reference_form(&mb, &sb, &ma, &sa);
        records += times.len() as u64;
    }
    assert_eq!(pair.records_summed, records);
    let close = |x: f64, y: f64| (x - y).abs() <= 1e-6 * y.abs().max(1.0);
    assert!(
        close(pair.under_law_of_a.unwrap(), under_a),
        "{:?} vs {under_a}",
        pair.under_law_of_a
    );
    assert!(
        close(pair.under_law_of_b.unwrap(), under_b),
        "{:?} vs {under_b}",
        pair.under_law_of_b
    );
    assert!(under_a != under_b);
    let same = population_separation("a", "a", &plan_a, &plan_a, &population, solver);
    assert_eq!(same.minimum, Some(0.0));
}

/// The defect the population separation corrects: two candidates with the same fixed effects and
/// residual error that differ only in a between-subject variance predict the same typical curve,
/// so the eta-zero separation of the predicted laws is exactly zero however informative the data,
/// while the first-order marginal laws differ by their covariances.
#[test]
fn a_variance_difference_is_invisible_at_eta_zero_and_visible_in_the_marginal_law() {
    use mantra_screening::separation::population_separation;
    let (_, population) = base_events();
    let a = package_with(|_| {});
    let b = package_with(|v| {
        v["scientific_model"]["random_effects"][0]["covariance"][1][1] = serde_json::json!(0.2);
    });
    let (plan_a, plan_b) = (a.compile().unwrap(), b.compile().unwrap());
    let solver = mantra_model::RuntimePolicy::default().generic_ode_solver;
    let typical = separation("a", "b", &plan_a, &plan_b, &population, solver);
    assert_eq!(typical.minimum, Some(0.0));
    let marginal = population_separation("a", "b", &plan_a, &plan_b, &population, solver);
    assert!(marginal.minimum.unwrap() > 1.0, "{marginal:?}");
}
