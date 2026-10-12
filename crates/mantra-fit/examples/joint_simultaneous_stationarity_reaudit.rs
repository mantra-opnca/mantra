//! Issue #275: re-audit of the one committed result that was computed with the eigenvalue routine
//! beyond the size it could diagonalize.
//!
//! `joint_simultaneous_step_spike` reports, for every arm on `tier4_moderate`, the smallest and
//! largest eigenvalue of the 13x13 dense Laplace Hessian at the arm's final point
//! (`validation/joint_simultaneous_step/README.md` §3a). Until issue #275
//! `mantra_manifolds::symmetric_eigenvalues` stopped after 100 Jacobi rotations and returned the
//! unconverged diagonal, which at 13x13 is not the spectrum.
//!
//! Re-running the spike would not isolate that: the optimizers have changed since its report was
//! committed, so its arms no longer stop at the same points. This example instead rebuilds each
//! arm's final model from the parameters and Omega the September report records
//! (`reports/joint_simultaneous_step_spike_b264b1da.json`, kept for this), recomputes the Hessian
//! there, and takes its spectrum twice:
//! - with the pre-#275 routine, reproduced here verbatim as a control. Matching the committed
//!   numbers shows the Hessian is the one the report was computed from;
//! - with the converged solver, checked against two invariants no eigensolver is needed for
//!   (the trace and the squared Frobenius norm).
//!
//! The control held bit for bit at `68ed316c`, where issue #275 was resolved; that run is kept as
//! `reports/stationarity_reaudit_68ed316c.{json,md}`. It does not hold on a later tree: the
//! closure that computes the Hessian has changed since (issues #278 and #280), so the same points
//! now have a different Hessian, which is itself a finding (README §3b, issue #279). The report
//! is stamped with the revision it was computed at.
//!
//! On-demand only (`just joint-simultaneous-stationarity-reaudit`), not part of `just validation`.

#![allow(clippy::needless_range_loop)]

use std::fs;
use std::path::{Path, PathBuf};

use mantra_data::{compile_events, load_event_document};
use mantra_information::population_laplace_nll_implicit_function_theorem_closure;
use mantra_manifolds::symmetric_eigenvalues;
use mantra_model::{load_model_package, RuntimePolicy};
use serde_json::json;

#[path = "../../support/evidence_provenance.rs"]
mod evidence_provenance;

/// The September spike report, relative to the repository root: the points this audit rebuilds.
const SOURCE_REPORT: &str =
    "validation/joint_simultaneous_step/reports/joint_simultaneous_step_spike_b264b1da.json";

/// `mantra_manifolds::symmetric_eigenvalues` as it was before issue #275: at most 100 single
/// Jacobi rotations, an absolute stop test, and the diagonal returned whether or not the matrix
/// was diagonal. A control, kept only to reproduce the committed numbers.
fn pre_275_hundred_rotation_diagonal(matrix: &[Vec<f64>]) -> Vec<f64> {
    let n = matrix.len();
    let mut a = matrix.to_vec();
    for _ in 0..100 {
        let mut off_diagonal = 0.0;
        let (mut p, mut q, mut largest) = (0usize, 1usize, 0.0);
        for i in 0..n {
            for j in (i + 1)..n {
                off_diagonal += a[i][j] * a[i][j];
                if a[i][j].abs() > largest {
                    largest = a[i][j].abs();
                    p = i;
                    q = j;
                }
            }
        }
        if off_diagonal.sqrt() < 1e-12 * n as f64 {
            break;
        }
        let theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
        let t = theta.signum() / (theta.abs() + (1.0 + theta * theta).sqrt());
        let t = if theta == 0.0 { 1.0 } else { t };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;
        let app = a[p][p];
        let aqq = a[q][q];
        let apq = a[p][q];
        a[p][p] = c * c * app - 2.0 * s * c * apq + s * s * aqq;
        a[q][q] = s * s * app + 2.0 * s * c * apq + c * c * aqq;
        a[p][q] = 0.0;
        a[q][p] = 0.0;
        for k in 0..n {
            if k != p && k != q {
                let akp = a[k][p];
                let akq = a[k][q];
                a[k][p] = c * akp - s * akq;
                a[p][k] = a[k][p];
                a[k][q] = s * akp + c * akq;
                a[q][k] = a[k][q];
            }
        }
    }
    (0..n).map(|i| a[i][i]).collect()
}

/// Smallest eigenvalue of the correlation matrix of a recorded Omega: unit-free, zero where Omega
/// is singular. It says which of the recorded points lie on the boundary of the positive-definite
/// cone, where the Hessian depends most on how the random effects are eliminated.
fn omega_correlation_min_eigenvalue(omega: &[serde_json::Value]) -> Option<f64> {
    let n = omega.len();
    let cell = |i: usize, j: usize| omega[i][j].as_f64();
    let mut correlation = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..n {
            correlation[i][j] =
                0.5 * (cell(i, j)? + cell(j, i)?) / (cell(i, i)? * cell(j, j)?).sqrt();
        }
    }
    symmetric_eigenvalues(&correlation)
        .ok()
        .map(|values| extremes(&values).0)
}

fn extremes(values: &[f64]) -> (f64, f64) {
    (
        values.iter().copied().fold(f64::INFINITY, f64::min),
        values.iter().copied().fold(f64::NEG_INFINITY, f64::max),
    )
}

fn relative_difference(a: f64, b: f64) -> f64 {
    (a - b).abs() / a.abs().max(b.abs()).max(f64::MIN_POSITIVE)
}

fn main() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let directory = root.join("validation/joint_simultaneous_step/reports");
    let mut report_path = root.join(SOURCE_REPORT);
    let mut source_report = SOURCE_REPORT.to_string();
    let mut output = directory.join("stationarity_reaudit.json");
    let args: Vec<String> = std::env::args().collect();
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--report" => {
                report_path = PathBuf::from(&args[i + 1]);
                source_report = args[i + 1].clone();
                i += 2;
            }
            "--output" => {
                output = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            other => panic!("unknown argument '{other}'"),
        }
    }

    let committed: serde_json::Value =
        serde_json::from_slice(&fs::read(&report_path).unwrap()).unwrap();
    let fixture = committed["fixtures"]
        .as_array()
        .unwrap()
        .iter()
        .find(|fixture| fixture["fixture"] == "tier4_moderate")
        .expect("the committed report has a tier4_moderate fixture");

    let initial: serde_json::Value = serde_json::from_slice(
        &fs::read(root.join(
            "validation/optimizer_scaling/fixtures/tier4_2cmt_mammillary_initial.model.json",
        ))
        .unwrap(),
    )
    .unwrap();
    let events = fs::read(
        root.join("validation/optimizer_scaling/fixtures/tier4_2cmt_mammillary.events.json"),
    )
    .unwrap();
    let population =
        compile_events(&load_event_document(&events).unwrap().document.records).unwrap();
    let policy = RuntimePolicy::default();

    let mut arms = Vec::new();
    for arm in fixture["arms"].as_array().unwrap() {
        let label = arm["arm"].as_str().unwrap();
        let (Some(parameters), Some(omega), Some(stationarity)) = (
            arm["parameters"].as_object(),
            arm["omega"].as_array(),
            arm["stationarity"].as_object(),
        ) else {
            arms.push(json!({"arm": label, "skipped": "the committed arm records no final point or no stationarity audit"}));
            continue;
        };

        // The arm's final model: the fixture's initial package with the committed estimates.
        let mut package = initial.clone();
        for parameter in package["scientific_model"]["parameters"]
            .as_array_mut()
            .unwrap()
        {
            let id = parameter["id"].as_str().unwrap().to_string();
            parameter["value"] = parameters
                .get(&id)
                .unwrap_or_else(|| panic!("{label}: the committed arm has no value for {id}"))
                .clone();
        }
        package["scientific_model"]["random_effects"][0]["covariance"] = json!(omega);
        let plan = load_model_package(&serde_json::to_vec(&package).unwrap())
            .unwrap()
            .package
            .compile()
            .unwrap();

        let (gradient, hessian) =
            population_laplace_nll_implicit_function_theorem_closure(&plan, &population, &policy)
                .unwrap_or_else(|error| panic!("{label}: {error}"));
        let matrix = &hessian.information.values;
        let dimension = matrix.len();
        let gradient_norm = gradient
            .gradient
            .values
            .iter()
            .map(|value| value * value)
            .sum::<f64>()
            .sqrt();

        let (old_min, old_max) = extremes(&pre_275_hundred_rotation_diagonal(matrix));
        let spectrum = symmetric_eigenvalues(matrix).unwrap();
        let (new_min, new_max) = extremes(&spectrum);
        let negative = spectrum.iter().filter(|value| **value < 0.0).count();

        // Solver-independent invariants of the spectrum.
        let trace: f64 = (0..dimension).map(|k| matrix[k][k]).sum();
        let frobenius_squared: f64 = matrix.iter().flatten().map(|value| value * value).sum();
        let trace_error = relative_difference(spectrum.iter().sum::<f64>(), trace);
        let frobenius_error = relative_difference(
            spectrum.iter().map(|value| value * value).sum::<f64>(),
            frobenius_squared,
        );
        assert!(
            frobenius_error < 1e-10,
            "{label}: converged spectrum fails the Frobenius invariant by {frobenius_error:e}"
        );

        // How far the smallest eigenvalue moves when the conditional modes the Hessian is taken
        // at are converged 100 and 10^4 times tighter: the resolution of the Hessian itself.
        let mode_tolerance_sensitivity: Vec<serde_json::Value> = [1e-2, 1e-4]
            .iter()
            .map(|factor| {
                let tight = RuntimePolicy {
                    eta_tolerance: policy.eta_tolerance * factor,
                    eta_max_iterations: policy.eta_max_iterations * 10,
                    ..policy.clone()
                };
                match population_laplace_nll_implicit_function_theorem_closure(
                    &plan,
                    &population,
                    &tight,
                ) {
                    Ok((_, tight_hessian)) => {
                        let (min, max) = extremes(
                            &symmetric_eigenvalues(&tight_hessian.information.values).unwrap(),
                        );
                        json!({"eta_tolerance": tight.eta_tolerance, "hessian_min_eigenvalue": min, "hessian_max_eigenvalue": max})
                    }
                    Err(error) => {
                        json!({"eta_tolerance": tight.eta_tolerance, "error": error.to_string()})
                    }
                }
            })
            .collect();
        let tightest_min = mode_tolerance_sensitivity
            .last()
            .and_then(|row| row["hessian_min_eigenvalue"].as_f64());

        let committed_min = stationarity["hessian_min_eigenvalue"].as_f64().unwrap();
        let committed_max = stationarity["hessian_max_eigenvalue"].as_f64().unwrap();
        let committed_gradient = stationarity["marginal_gradient_norm"].as_f64().unwrap();
        let committed_min_error = (committed_min - new_min) / new_min.abs();
        println!(
            "{label}: gradient {committed_gradient:.3e} recorded, {gradient_norm:.3e} here; smallest eigenvalue {committed_min:.3e} recorded, {old_min:.3e} by the pre-#275 routine here, {new_min:.3e} converged ({negative} negative), {} with the modes 10^4 times tighter",
            tightest_min.map_or("failed".to_string(), |value| format!("{value:.3e}")),
        );
        arms.push(json!({
            "arm": label,
            "converged": arm["converged"],
            "hessian_dimension": dimension,
            "omega_correlation_min_eigenvalue": omega_correlation_min_eigenvalue(omega),
            "committed": {
                "marginal_gradient_norm": committed_gradient,
                "hessian_min_eigenvalue": committed_min,
                "hessian_max_eigenvalue": committed_max,
            },
            "rebuilt_point": {
                "marginal_gradient_norm": gradient_norm,
                "failed_subjects": hessian.failed_subjects.len(),
                "pre_275_routine": {
                    "hessian_min_eigenvalue": old_min,
                    "hessian_max_eigenvalue": old_max,
                    "relative_difference_to_committed_min": relative_difference(old_min, committed_min),
                    "relative_difference_to_committed_max": relative_difference(old_max, committed_max),
                },
                "converged_solver": {
                    "hessian_min_eigenvalue": new_min,
                    "hessian_max_eigenvalue": new_max,
                    "negative_eigenvalues": negative,
                    "spectrum_descending": spectrum,
                    "trace_relative_error": trace_error,
                    "frobenius_squared_relative_error": frobenius_error,
                },
                "eta_tolerance": policy.eta_tolerance,
                "mode_tolerance_sensitivity": mode_tolerance_sensitivity,
            },
            "committed_min_relative_error": committed_min_error,
            "committed_max_relative_error": (committed_max - new_max) / new_max.abs(),
        }));
    }

    let mut report = json!({
        "issue": 275,
        "audit": "joint_simultaneous_stationarity_reaudit",
        "source_report": source_report,
        "fixture": "tier4_moderate",
        "chart": "[fixed_log; residual_log; omega_log_cholesky]",
        "arms": arms,
    });
    evidence_provenance::stamp(&mut report, &root);
    fs::write(&output, serde_json::to_string_pretty(&report).unwrap()).unwrap();
    println!("wrote {}", output.display());
}
