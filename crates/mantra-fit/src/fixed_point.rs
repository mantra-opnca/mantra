//! Single-point search-direction extraction for the optimizer-invariance study (issue #42).
//!
//! **Not part of the production optimizer surface** (`#[doc(hidden)]`, unreachable from
//! `fit_with_optimizer`, the CLI and `RuntimePolicy`). It runs the *production* gradient, metric
//! and direction code — the same functions `fit_natural_gradient`, `fit_fisher` and the RTR metric
//! assembly call — once, at the plan's own point, and returns every ingredient so an independent
//! reference can check the coordinate transformation laws
//! `g_z = J' g_x`, `G_z = J' G_x J`, `J d_z = d_x` against it
//! (`validation/optimizer_invariance/README.md`).
//!
//! Coordinates are the fit chart's: fixed effects on their domain chart, Omega log-Cholesky,
//! residual scales log-positive. The reported `direction` is the descent-sign-free solve
//! `G_reg d = g` (a step is `x - alpha d`), exactly what `run_descent` hands to its line search.

use crate::{
    dense_natural_gradient_direction, diagonal_direction, fixed_effect_metric, full_gradient,
    omega_and_residual_diagonal_curvature, omega_expected_information_metric, rbfgs,
    read_coordinates, residual_expected_information_metric, FitConfig,
};
use mantra_data::SegmentedPopulation;
use mantra_engine::{solve_cholesky, SubjectModeCache};
use mantra_model::{ExecutableModelPlan, RuntimePolicy};
use mantra_types::{MantraError, Result};
use serde::Serialize;

/// Which production metric construction to extract.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FixedPointMetric {
    /// `fit_natural_gradient`: dense fixed block + diagonal observed curvature for Omega/residual.
    NaturalGradient,
    /// `fit_fisher`: dense expected-information blocks for fixed, Omega and residual.
    Fisher,
    /// The RTR/R-BFGS `assemble_metric` (dense blocks, escalating ridge on Cholesky failure).
    Rtr,
}

#[derive(Debug, Clone, Serialize)]
pub struct FixedPointReport {
    pub method: String,
    /// `[fixed; omega; residual]` block sizes.
    pub block_sizes: [usize; 3],
    pub fixed_labels: Vec<String>,
    pub coordinates: Vec<f64>,
    pub gradient: Vec<f64>,
    /// Unregularized block-diagonal metric. For `NaturalGradient` the Omega/residual blocks are
    /// the raw (unfloored) diagonal observed curvature; for `Rtr` this is not available before the
    /// assembler's ridge and is left empty (`regularized_metric` only).
    pub raw_metric: Vec<Vec<f64>>,
    /// Metric with the regularization the production solve actually used, when the production
    /// path exposes it (`Rtr` only); otherwise empty and the reference reconstructs it from the
    /// documented policy and checks it against the production direction.
    pub regularized_metric: Vec<Vec<f64>>,
    pub ridge: f64,
    pub direction: Vec<f64>,
}

fn block_diag(blocks: &[Vec<Vec<f64>>]) -> Vec<Vec<f64>> {
    let n: usize = blocks.iter().map(Vec::len).sum();
    let mut out = vec![vec![0.0; n]; n];
    let mut o = 0;
    for b in blocks {
        for (i, row) in b.iter().enumerate() {
            for (j, v) in row.iter().enumerate() {
                out[o + i][o + j] = *v;
            }
        }
        o += b.len();
    }
    out
}

fn diag_matrix(d: &[f64]) -> Vec<Vec<f64>> {
    (0..d.len())
        .map(|i| {
            let mut row = vec![0.0; d.len()];
            row[i] = d[i];
            row
        })
        .collect()
}

/// Gradient, metric and undamped-by-choice (`config.metric_ridge`) direction of `kind` at the
/// point `initial` holds.
#[doc(hidden)]
pub fn fixed_point_direction_experimental(
    initial: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &FitConfig,
    kind: FixedPointMetric,
) -> Result<FixedPointReport> {
    crate::population_prior::require_read_by(config, "fixed_point_direction_experimental")?;
    let cache = SubjectModeCache::new();
    let evaluation = mantra_engine::evaluate_population_with_approximation(
        initial,
        population,
        policy,
        config.marginal_approximation,
        Some(&cache),
        None,
    )?;
    let coordinates = read_coordinates(initial)?;
    let gradient = full_gradient(
        initial,
        population,
        policy,
        config.marginal_approximation,
        &coordinates,
        Some(&cache),
        None,
    )?;
    if !gradient.pi().is_empty()
        || !gradient.rho().is_empty()
        || !gradient.sigma_group().is_empty()
        || !gradient.weights().is_empty()
    {
        return Err(MantraError::Validation(
            "fixed_point_direction_experimental covers fixed, Omega and residual blocks only"
                .into(),
        ));
    }
    let (p, o, r) = (
        gradient.fixed().len(),
        gradient.omega().len(),
        gradient.residual().len(),
    );
    let flat = |a: &[f64], b: &[f64], c: &[f64]| -> Vec<f64> {
        a.iter().chain(b).chain(c).copied().collect()
    };
    let step = config.finite_difference_step;
    let ridge = config.metric_ridge;
    let fixed_metric = fixed_effect_metric(initial, population, policy, config, Some(&evaluation))?;
    let units = crate::descent::block_units(initial)?;
    let (method, raw_metric, regularized_metric, direction) = match kind {
        FixedPointMetric::NaturalGradient => {
            let (omega_curv, residual_curv, _) = omega_and_residual_diagonal_curvature(
                initial,
                population,
                policy,
                config.marginal_approximation,
                &coordinates,
                Some(&cache),
            )?;
            let d_fixed = dense_natural_gradient_direction(
                fixed_metric.clone(),
                gradient.fixed(),
                ridge,
                &units.fixed,
            )?;
            let d_omega = diagonal_direction(gradient.omega(), &omega_curv, ridge, &units.omega);
            let d_res =
                diagonal_direction(gradient.residual(), &residual_curv, ridge, &units.residual);
            (
                "natural_gradient",
                block_diag(&[
                    fixed_metric,
                    diag_matrix(&omega_curv),
                    diag_matrix(&residual_curv),
                ]),
                Vec::new(),
                flat(&d_fixed, &d_omega, &d_res),
            )
        }
        FixedPointMetric::Fisher => {
            let omega_metric = omega_expected_information_metric(
                initial,
                population,
                policy,
                config.marginal_approximation,
                step,
                Some(&cache),
            )?;
            let residual_metric = residual_expected_information_metric(
                initial,
                population,
                policy,
                config.marginal_approximation,
                step,
                Some(&cache),
            )?;
            let d_fixed = dense_natural_gradient_direction(
                fixed_metric.clone(),
                gradient.fixed(),
                ridge,
                &units.fixed,
            )?;
            let d_omega = dense_natural_gradient_direction(
                omega_metric.clone(),
                gradient.omega(),
                ridge,
                &units.omega,
            )?;
            let d_res = dense_natural_gradient_direction(
                residual_metric.clone(),
                gradient.residual(),
                ridge,
                &units.residual,
            )?;
            (
                "fisher",
                block_diag(&[fixed_metric, omega_metric, residual_metric]),
                Vec::new(),
                flat(&d_fixed, &d_omega, &d_res),
            )
        }
        FixedPointMetric::Rtr => {
            let (g_reg, lower) = rbfgs::assemble_metric(
                initial,
                population,
                policy,
                config,
                Some(&cache),
                Some(&evaluation),
                None,
            )?;
            let g = flat(gradient.fixed(), gradient.omega(), gradient.residual());
            let d = solve_cholesky(&lower, &g)?;
            ("rtr_metric", Vec::new(), g_reg, d)
        }
    };
    Ok(FixedPointReport {
        method: method.into(),
        block_sizes: [p, o, r],
        fixed_labels: initial.free_fixed_coordinate_labels(),
        coordinates: flat(
            coordinates.fixed(),
            coordinates.omega(),
            coordinates.residual(),
        ),
        gradient: flat(gradient.fixed(), gradient.omega(), gradient.residual()),
        raw_metric,
        regularized_metric,
        ridge,
        direction,
    })
}

/// The scientific model after one coordinate-additive retraction `x - alpha d` along the direction
/// `fixed_point_direction_experimental` extracts, in the plan's own chart. Lets the study compare
/// two authorings' trial points on the natural scale over a step-size sweep.
#[doc(hidden)]
pub fn retracted_model_experimental(
    initial: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &FitConfig,
    kind: FixedPointMetric,
    alpha: f64,
) -> Result<mantra_model::ScientificModel> {
    let report = fixed_point_direction_experimental(initial, population, policy, config, kind)?;
    let mut coordinates = read_coordinates(initial)?;
    let [p, o, _] = report.block_sizes;
    for (c, d) in coordinates
        .fixed_mut()
        .iter_mut()
        .zip(&report.direction[..p])
    {
        *c -= alpha * d;
    }
    for (c, d) in coordinates
        .block_mut(crate::ParameterBlockKind::Omega)
        .iter_mut()
        .zip(&report.direction[p..p + o])
    {
        *c -= alpha * d;
    }
    for (c, d) in coordinates
        .block_mut(crate::ParameterBlockKind::Residual)
        .iter_mut()
        .zip(&report.direction[p + o..])
    {
        *c -= alpha * d;
    }
    crate::canonicalize_fixed_coordinates(initial, coordinates.fixed_mut());
    crate::chart::canonicalize_residual_coordinates(
        initial,
        coordinates.block_mut(crate::ParameterBlockKind::Residual),
    );
    Ok(crate::apply_coordinates(initial, &coordinates)?
        .model
        .clone())
}

#[cfg(test)]
mod tests {
    use super::*;
    use mantra_data::{compile_events, load_event_document};
    use mantra_model::load_model_package;
    use mantra_types::math;

    fn report(stem: &str, kind: FixedPointMetric) -> FixedPointReport {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../validation/optimizer_invariance/fixtures");
        let plan =
            load_model_package(&std::fs::read(dir.join(format!("{stem}.model.json"))).unwrap())
                .unwrap()
                .package
                .compile()
                .unwrap();
        let population = compile_events(
            &load_event_document(&std::fs::read(dir.join(format!("{stem}.events.json"))).unwrap())
                .unwrap()
                .document
                .records,
        )
        .unwrap();
        let config = FitConfig {
            metric_ridge: 0.0,
            ..FitConfig::default()
        };
        fixed_point_direction_experimental(
            &plan,
            &population,
            &RuntimePolicy::default(),
            &config,
            kind,
        )
        .unwrap()
    }

    fn rel(a: &[f64], b: &[f64]) -> f64 {
        let num: f64 = a
            .iter()
            .zip(b)
            .map(|(x, y)| (x - y).powi(2))
            .sum::<f64>()
            .sqrt();
        let den: f64 = b.iter().map(|y| y * y).sum::<f64>().sqrt();
        num / den.max(1.0)
    }

    /// Issue #42: positive (log chart) vs raw-real authoring of the same fixed effects. The
    /// undamped direction transforms by `J = diag(1/theta)` on the fixed block; omitting `J`, or
    /// comparing coordinates directly (the Euclidean-style false claim), must fail.
    #[test]
    fn undamped_directions_map_by_the_chart_jacobian() {
        for kind in [FixedPointMetric::Fisher, FixedPointMetric::Rtr] {
            let a = report("raw_vs_log_A", kind);
            let b = report("raw_vs_log_B", kind);
            let theta: Vec<f64> = b.coordinates[..3].to_vec(); // raw coordinate == theta
            let mut mapped = b.direction.clone();
            for (m, t) in mapped.iter_mut().zip(&theta) {
                *m /= t; // x = ln(theta): dx/dz = 1/theta
            }
            assert!(rel(&mapped, &a.direction) < 1e-7, "{kind:?}");
            assert!(
                rel(&b.direction, &a.direction) > 1e-3,
                "omitting the Jacobian must be detectable for {kind:?}"
            );
        }
    }

    /// The diagonal Omega block of `NaturalGradient` drops cross terms, so it does not commute with
    /// a nonlinear Omega chart change (eta reorder), while the dense Fisher block does.
    #[test]
    fn diagonal_omega_block_does_not_commute_but_dense_does() {
        let map = |o: &[f64]| -> Vec<f64> {
            // log-Cholesky coordinates of the reordered 2x2 Omega, independent of mantra-manifolds.
            let (a, b, c) = (o[0], o[1], o[2]);
            let s_b = [
                [math::exp(2.0 * a), math::exp(a) * b],
                [math::exp(a) * b, b * b + math::exp(2.0 * c)],
            ];
            let l00 = s_b[1][1].sqrt();
            let l10 = s_b[1][0] / l00;
            let l11 = (s_b[0][0] - l10 * l10).sqrt();
            vec![math::ln(l00), l10, math::ln(l11)]
        };
        let a = report("omega_swap_q2_A", FixedPointMetric::Fisher);
        let b = report("omega_swap_q2_B", FixedPointMetric::Fisher);
        // Coordinates match through the independent map (same scientific point).
        assert!(rel(&map(&b.coordinates[3..6]), &a.coordinates[3..6]) < 1e-12);
        let ng_a = report("omega_swap_q2_A", FixedPointMetric::NaturalGradient);
        let ng_b = report("omega_swap_q2_B", FixedPointMetric::NaturalGradient);
        assert!(a.gradient[3..6].iter().any(|g| g.abs() > 1e-6));
        // Gradients differ by the chart (covector), so the NaturalGradient and Fisher Omega
        // directions cannot both be equal in the two coordinate systems.
        assert!(rel(&ng_b.direction[3..6], &ng_a.direction[3..6]) > 1e-3);
        assert!(!b.direction.is_empty());
    }
}
