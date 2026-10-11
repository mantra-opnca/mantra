//! Issue #280: the Laplace objective's derivatives in the Omega coordinates as Omega goes singular.
//!
//! One fixture (`validation/basic`), its Omega replaced by `L L^T` with the last Cholesky pivot
//! taken from `1e-1` down to `1e-6` (a smallest eigenvalue from about `1e-2` to `1e-12`). At each,
//! for the dense closure and for the adjoint backend:
//!
//! - the analytic gradient over `theta = [fixed_log; residual_log; omega_log_cholesky]` against a
//!   central difference of the cold population objective (step `1e-4`);
//! - the Hessian (the dense one, and the matrix-free operator applied to each axis) against a
//!   central difference of the dense gradient (step `1e-3`).
//!
//! Writes the rows to the path given as the first argument, or to
//! `validation/omega_conditioning/reports/conditioning.json`. It reads only the public surface that
//! existed before the fix, so `validation/scripts/omega_conditioning_baseline.sh` can build and
//! run this same file at an earlier commit; `plot_omega_conditioning.py` sets the two beside each
//! other.

use std::fs;
use std::path::{Path, PathBuf};

use mantra_data::SegmentedPopulation;
use mantra_engine::evaluate_population;
use mantra_information::{
    population_laplace_nll_implicit_adjoint_gradient,
    population_laplace_nll_implicit_function_theorem_closure, HessianVectorScope,
    PopulationLaplaceHessianVectorOperator,
};
use mantra_manifolds::{symmetric_eigenvalues, MatrixFreeOperator, SpdPoint};
use mantra_model::{
    load_model_package, ExecutableModelPlan, LaplaceGradientBackend, RuntimePolicy,
};
use serde_json::{json, Value};

const GRADIENT_STEP: f64 = 1e-4;
const HESSIAN_STEP: f64 = 1e-3;

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// The fixture with Omega `L L^T`, the last pivot of `L` being `pivot`.
fn model_with_pivot(base: &ExecutableModelPlan, pivot: f64) -> ExecutableModelPlan {
    let lower = [[0.23, 0.0, 0.0], [0.02, 0.17, 0.0], [0.03, 0.01, pivot]];
    let omega: Vec<Vec<f64>> = (0..3)
        .map(|i| {
            (0..3)
                .map(|j| (0..3).map(|k| lower[i][k] * lower[j][k]).sum())
                .collect()
        })
        .collect();
    base.with_omega(&omega).expect("Omega is positive definite")
}

/// `theta = [fixed_log; residual_log; omega_log_cholesky]` of a plan.
fn theta_of(model: &ExecutableModelPlan) -> Vec<f64> {
    let mut theta = model.free_fixed_coordinates();
    theta.extend(model.free_residual_log_coordinates());
    theta.extend(
        SpdPoint::new(model.free_omega_matrix())
            .unwrap()
            .coordinates()
            .unwrap(),
    );
    theta
}

fn model_at(model: &ExecutableModelPlan, theta: &[f64]) -> ExecutableModelPlan {
    let p = model.free_fixed_coordinates().len();
    let r = model.free_residual_log_coordinates().len();
    let q = model.free_omega_matrix().len();
    let omega = SpdPoint::from_coordinates(q, &theta[p + r..]).unwrap();
    model
        .with_free_fixed_coordinates(&theta[..p])
        .unwrap()
        .with_free_residual_log_coordinates(&theta[p..p + r])
        .unwrap()
        .with_omega(&omega.matrix)
        .unwrap()
}

fn central_difference<const N: usize>(
    theta: &[f64],
    step: f64,
    value: impl Fn(&[f64]) -> [Vec<f64>; N],
) -> Vec<[Vec<f64>; N]> {
    (0..theta.len())
        .map(|j| {
            let (mut plus, mut minus) = (theta.to_vec(), theta.to_vec());
            plus[j] += step;
            minus[j] -= step;
            let (a, b) = (value(&plus), value(&minus));
            std::array::from_fn(|n| {
                a[n].iter()
                    .zip(&b[n])
                    .map(|(x, y)| (x - y) / (2.0 * step))
                    .collect()
            })
        })
        .collect()
}

fn largest(values: impl IntoIterator<Item = f64>) -> f64 {
    values.into_iter().fold(0.0, |m: f64, v| m.max(v.abs()))
}

fn row(base: &ExecutableModelPlan, people: &SegmentedPopulation, pivot: f64) -> Value {
    let model = model_with_pivot(base, pivot);
    let theta = theta_of(&model);
    let omega_from = theta.len() - 6;
    let dense_policy = RuntimePolicy::default();
    let adjoint_policy = RuntimePolicy {
        laplace_gradient_backend: LaplaceGradientBackend::ImplicitAdjoint,
        ..RuntimePolicy::default()
    };
    let mut eigenvalues = symmetric_eigenvalues(&model.omega).unwrap();
    eigenvalues.sort_by(|a, b| a.partial_cmp(b).unwrap());

    let objective = |at: &[f64]| {
        evaluate_population(&model_at(&model, at), people, &dense_policy)
            .unwrap()
            .objective
            .unwrap()
    };
    let dense_gradient = |at: &[f64]| {
        population_laplace_nll_implicit_function_theorem_closure(
            &model_at(&model, at),
            people,
            &dense_policy,
        )
        .unwrap()
        .0
        .gradient
        .values
    };
    let (dense, information) =
        population_laplace_nll_implicit_function_theorem_closure(&model, people, &dense_policy)
            .unwrap();
    let dense = dense.gradient.values;
    let adjoint = population_laplace_nll_implicit_adjoint_gradient(&model, people, &adjoint_policy)
        .unwrap()
        .gradient
        .gradient
        .values;
    let finite_gradient: Vec<f64> =
        central_difference(&theta, GRADIENT_STEP, |at| [vec![objective(at)]])
            .into_iter()
            .map(|[column]| column[0])
            .collect();
    let gradient_error = |analytic: &[f64], from: usize| {
        largest((from..theta.len()).map(|j| analytic[j] - finite_gradient[j]))
    };

    let operator = PopulationLaplaceHessianVectorOperator::new_with_scope(
        &model,
        people,
        &adjoint_policy,
        None,
        HessianVectorScope::JointClosureOrder,
    )
    .unwrap();
    let finite_hessian = central_difference(&theta, HESSIAN_STEP, |at| [dense_gradient(at)]);
    let mut dense_hessian_error = 0.0_f64;
    let mut operator_hessian_error = 0.0_f64;
    let mut hessian_scale = 0.0_f64;
    for (j, [finite]) in finite_hessian.iter().enumerate() {
        let mut axis = vec![0.0; theta.len()];
        axis[j] = 1.0;
        let column = operator.apply(&axis).unwrap();
        for i in 0..theta.len() {
            dense_hessian_error =
                dense_hessian_error.max((information.information.values[i][j] - finite[i]).abs());
            operator_hessian_error = operator_hessian_error.max((column[i] - finite[i]).abs());
            hessian_scale = hessian_scale.max(finite[i].abs());
        }
    }

    json!({
        "pivot": pivot,
        "omega_smallest_eigenvalue": eigenvalues[0],
        "omega_condition_number": eigenvalues[eigenvalues.len() - 1] / eigenvalues[0],
        "gradient_scale": largest(finite_gradient.iter().copied()),
        "omega_gradient_scale": largest(finite_gradient[omega_from..].iter().copied()),
        "dense_gradient_error": gradient_error(&dense, 0),
        "dense_omega_gradient_error": gradient_error(&dense, omega_from),
        "dense_other_gradient_error": largest((0..omega_from).map(|j| dense[j] - finite_gradient[j])),
        "adjoint_gradient_error": gradient_error(&adjoint, 0),
        "hessian_scale": hessian_scale,
        "dense_hessian_error": dense_hessian_error,
        "operator_hessian_error": operator_hessian_error,
    })
}

fn main() {
    let out = std::env::args().nth(1).map_or_else(
        || root().join("validation/omega_conditioning/reports/conditioning.json"),
        PathBuf::from,
    );
    let base = load_model_package(
        &fs::read(root().join("validation/basic/fixtures/simple_initial.model.json")).unwrap(),
    )
    .unwrap()
    .package
    .scientific_model
    .compile()
    .unwrap();
    let loaded = mantra_data::load_event_document(
        &fs::read(root().join("validation/basic/fixtures/simple_population.events.json")).unwrap(),
    )
    .unwrap();
    let people = mantra_data::compile_event_document(&loaded.document).unwrap();

    let rows: Vec<Value> = (1..=6)
        .map(|exponent| row(&base, &people, 10f64.powi(-exponent)))
        .collect();
    let report = json!({
        "issue": 280,
        "fixture": "validation/basic/fixtures/simple_initial.model.json with Omega = L L^T, last pivot varied",
        "subjects": people.subjects.len(),
        "gradient_step": GRADIENT_STEP,
        "hessian_step": HESSIAN_STEP,
        "rows": rows,
    });
    fs::create_dir_all(out.parent().unwrap()).unwrap();
    fs::write(&out, serde_json::to_string_pretty(&report).unwrap() + "\n").unwrap();
    println!("wrote {}", out.display());
    for row in report["rows"].as_array().unwrap() {
        println!(
            "  smallest eigenvalue {:.1e}: gradient error dense {:.1e} adjoint {:.1e} (scale {:.1e}); \
             Hessian error dense {:.1e} operator {:.1e} (scale {:.1e})",
            row["omega_smallest_eigenvalue"].as_f64().unwrap(),
            row["dense_gradient_error"].as_f64().unwrap(),
            row["adjoint_gradient_error"].as_f64().unwrap(),
            row["gradient_scale"].as_f64().unwrap(),
            row["dense_hessian_error"].as_f64().unwrap(),
            row["operator_hessian_error"].as_f64().unwrap(),
            row["hessian_scale"].as_f64().unwrap(),
        );
    }
}
