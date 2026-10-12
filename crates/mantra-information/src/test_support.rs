//! Test-only helpers shared by this crate's finite-difference oracles: moving a model along its
//! joint `[fixed_log; residual_log; omega_log_cholesky]` chart and reading that chart back.

use mantra_model::ExecutableModelPlan;

/// The model at joint chart coordinates `theta = [fixed_log; residual_log; omega_log_cholesky]`.
pub(crate) fn model_at_joint_coordinates(
    model: &ExecutableModelPlan,
    theta: &[f64],
) -> ExecutableModelPlan {
    let p = model.fixed_parameter_ids.len();
    let r = model.residual_parameter_ids().len();
    let q = model.eta_dimension();
    let omega = mantra_manifolds::SpdPoint::from_coordinates(q, &theta[p + r..])
        .unwrap()
        .into_matrix();
    model
        .with_fixed_log_coordinates(&theta[..p])
        .unwrap()
        .with_residual_log_coordinates(&theta[p..p + r])
        .unwrap()
        .with_omega(&omega)
        .unwrap()
}

/// The model's current joint chart coordinates (inverse of [`model_at_joint_coordinates`]).
pub(crate) fn joint_coordinates(model: &ExecutableModelPlan) -> Vec<f64> {
    let mut theta = model.fixed_log_coordinates();
    theta.extend(model.residual_log_coordinates());
    theta.extend(
        mantra_manifolds::CovarianceChart::omega_chart_point(model)
            .unwrap()
            .coordinates()
            .unwrap(),
    );
    theta
}
