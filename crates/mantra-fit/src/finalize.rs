//! Turning a finished loop into a [`FitResult`]: the closing evaluation with every failed subject
//! kept in the denominator, the boundary diagnostics, and the metric description.

use crate::block_evaluations::{REGULARIZED_NOT_EXACT, REQUIRED_DAMPING, UNCONVERGED_SEARCH};
use crate::*;
use mantra_data::SegmentedPopulation;
use mantra_engine::{
    compute_population_diagnostics, solve_cholesky, DiagnosticsConfig, MixtureModeCache,
    PopulationEvaluation, SubjectModeCache,
};
use mantra_information::population_observed_hessian_decomposition;
use mantra_manifolds::symmetric_eigenvalues;
use mantra_manifolds::CovarianceChart;
use mantra_model::MarginalApproximation;
use mantra_model::{cholesky, ExecutableModelPlan, ParameterDomain, RuntimePolicy};
use mantra_types::{MantraError, Result, SemanticId};

#[allow(dead_code)]
pub(crate) fn fixed_effect_uncertainty(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    step: f64,
) -> Result<Vec<LegacyParameterUncertainty>> {
    // The observed Hessian is the typed `PopulationObservedHessian` information operator;
    // fitting and information analysis share this one exact algorithm (issue #27) rather than
    // each keeping their own derivative implementation.
    let hessian = population_observed_hessian_decomposition(model, population, policy, step)?
        .information
        .values;
    let lower = cholesky(&hessian).map_err(|_| {
        MantraError::Numerical("observed fixed-effect Hessian is not positive definite".into())
    })?;
    let named_estimates = model.fixed_parameter_values();
    let estimates: Vec<_> = named_estimates.iter().map(|(_, value)| *value).collect();
    let mut result = Vec::with_capacity(estimates.len());
    for i in 0..estimates.len() {
        let mut basis = vec![0.0; estimates.len()];
        basis[i] = 1.0;
        let coord_variance = solve_cholesky(&lower, &basis)?[i];
        if !coord_variance.is_finite() || coord_variance <= 0.0 {
            return Err(MantraError::Numerical(
                "observed covariance has a non-positive diagonal".into(),
            ));
        }
        let coord_se = coord_variance.sqrt();
        let param = model
            .model
            .parameters
            .iter()
            .find(|p| p.id.0 == named_estimates[i].0)
            .expect("compiled parameter");
        let (d1, _, _, _) = param.domain.coordinate_derivatives(estimates[i]);
        let standard_error = d1.abs() * coord_se;
        let rse = if estimates[i].abs() > 0.0 {
            Some(100.0 * standard_error / estimates[i].abs())
        } else {
            None
        };
        result.push(LegacyParameterUncertainty {
            parameter: named_estimates[i].0.clone(),
            estimate: estimates[i],
            standard_error,
            relative_standard_error_percent: rse,
            provenance: observed_uncertainty_provenance(
                "parameter domain chart coordinates",
                "dense fixed-effect block; exact curvature via the implicit function theorem (issue #27)",
                "natural fixed-effect parameter",
                "first-order delta method",
            ),
        });
    }
    Ok(result)
}

/// Labels the natural-scale lower triangle of Omega in row-major order, matching
/// `SpdPoint::natural_lower_triangle_and_coordinate_jacobian`.
#[allow(dead_code)]
pub(crate) fn omega_natural_labels(eta_ids: &[SemanticId]) -> Vec<String> {
    let mut labels = Vec::new();
    for i in 0..eta_ids.len() {
        for j in 0..=i {
            if i == j {
                labels.push(format!("omega_variance[{}]", eta_ids[i].0));
            } else {
                labels.push(format!(
                    "omega_covariance[{},{}]",
                    eta_ids[i].0, eta_ids[j].0
                ));
            }
        }
    }
    labels
}

/// Reports natural-scale variance/covariance uncertainty for Omega. The source covariance is
/// the inverse of the per-coordinate diagonal observed curvature retained by this vertical
/// slice. The full Jacobian through `Omega = L L^T` is nevertheless applied, so every natural
/// entry receives every applicable log-Cholesky-coordinate contribution. Cross-coordinate
/// curvature remains an explicit approximation in the returned provenance.
#[allow(dead_code)]
pub(crate) fn omega_uncertainty(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
) -> Result<Vec<LegacyParameterUncertainty>> {
    let coordinates = read_coordinates(model)?;
    let curvature = block_diagonal_curvature(
        model,
        population,
        policy,
        MarginalApproximation::LaplaceContinuous,
        &coordinates,
        Block::Omega,
        None,
    )?;
    let mut coordinate_variances = Vec::with_capacity(curvature.len());
    for (index, value) in curvature.iter().enumerate() {
        let variance = 1.0 / value;
        if !variance.is_finite() || variance <= 0.0 {
            return Err(MantraError::Numerical(format!(
                "non-positive observed curvature for Omega log-Cholesky coordinate {index}"
            )));
        }
        coordinate_variances.push(variance);
    }

    let point = model.omega_chart_point()?;
    let (estimates, jacobian) = point.natural_lower_triangle_and_coordinate_jacobian()?;
    let labels = omega_natural_labels(&model.eta_ids);
    let mut result = Vec::with_capacity(estimates.len());
    for (row, (label, estimate)) in labels.into_iter().zip(estimates).enumerate() {
        let variance = jacobian[row]
            .iter()
            .zip(&coordinate_variances)
            .map(|(derivative, coordinate_variance)| derivative * derivative * coordinate_variance)
            .sum::<f64>();
        if !variance.is_finite() || variance < 0.0 {
            return Err(MantraError::Numerical(format!(
                "invalid delta-method variance for {label}"
            )));
        }
        let standard_error = variance.sqrt();
        result.push(LegacyParameterUncertainty {
            parameter: label,
            estimate,
            standard_error,
            relative_standard_error_percent: if estimate != 0.0 {
                Some(100.0 * standard_error / estimate.abs())
            } else {
                None
            },
            provenance: observed_uncertainty_provenance(
                "row-major log-Cholesky Omega coordinates",
                "exact diagonal Omega-coordinate curvature (issue #27; cross-coordinate observed curvature still omitted)",
                "natural Omega variance/covariance entry",
                "first-order delta method through Omega = L L^T using the full coordinate-to-entry Jacobian",
            ),
        });
    }
    Ok(result)
}

#[allow(dead_code)]
pub(crate) fn residual_uncertainty(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
) -> Result<Vec<LegacyParameterUncertainty>> {
    let coordinates = read_coordinates(model)?;
    let curvature = block_diagonal_curvature(
        model,
        population,
        policy,
        MarginalApproximation::LaplaceContinuous,
        &coordinates,
        Block::Residual,
        None,
    )?;
    let ids = model.residual_parameter_ids();
    let mut result = Vec::with_capacity(ids.len());
    for (i, id) in ids.into_iter().enumerate() {
        let variance = 1.0 / curvature[i];
        if !variance.is_finite() || variance <= 0.0 {
            return Err(MantraError::Numerical(format!(
                "non-positive observed curvature for residual parameter {}",
                id.0
            )));
        }
        // First-order delta method through the residual's own chart: `dσ/dθ` is `σ` on the log
        // chart but the logit/identity/shifted-log Jacobian for other declared domains.
        let coordinate_se = variance.sqrt();
        let estimate = model.residual_parameter_values()[i].1;
        let standard_error = model.residual_chart_derivatives()[i].0 * coordinate_se;
        result.push(LegacyParameterUncertainty {
            parameter: id.0,
            estimate,
            standard_error,
            relative_standard_error_percent: (estimate != 0.0)
                .then(|| 100.0 * standard_error / estimate.abs()),
            provenance: observed_uncertainty_provenance(
                "residual coordinates on each parameter's declared chart",
                "exact diagonal residual-coordinate curvature (issue #27; cross-coordinate observed curvature still omitted)",
                "natural residual-scale parameter",
                "first-order delta method",
            ),
        });
    }
    Ok(result)
}

/// The one line every fitter writes for latent modes that did not converge at the point it
/// reports (issue #345): `count` of `total` `units`, each named by its latent vector. The
/// single-level fitters add what it may mean for the variance components; a structured fitter
/// states the count alone.
pub(crate) fn non_converged_modes_line(
    count: usize,
    total: usize,
    units: &str,
    latent: &str,
    consequence: bool,
) -> Option<String> {
    (count > 0).then(|| {
        format!(
            "{count} of {total} {units}' {latent} mode did not converge at the fitted point{}",
            if consequence {
                "; Omega, residual, and their uncertainty may reflect an unstable region rather \
                 than a stable optimum"
            } else {
                ""
            }
        )
    })
}

/// A structured fitter's diagnostics at the point it reports (issue #345), in the one order
/// every structured fitter writes them: the optimizer's resolution stop, the latent modes that
/// did not converge, the covariance boundary, the uninformed variance blocks (read only when
/// the boundary is readable) and the covariance pivot floor's refusals.
pub(crate) fn structured_fitted_point_diagnostics(
    model: &ExecutableModelPlan,
    resolution_stop: Option<String>,
    non_converged_modes: Option<String>,
    uninformed: impl FnOnce() -> Vec<String>,
    covariance_pivot_floor: f64,
) -> Result<Vec<String>> {
    let mut diagnostics: Vec<String> = resolution_stop.into_iter().collect();
    diagnostics.extend(non_converged_modes);
    diagnostics.extend(covariance_boundary_diagnostics(model)?);
    diagnostics.extend(uninformed());
    diagnostics.extend(crate::chart::covariance_pivot_floor_diagnostic(
        covariance_pivot_floor,
    ));
    Ok(diagnostics)
}

/// Boundary diagnostics for the fitted product-manifold point. The log-Cholesky and
/// log-positive charts make Omega SPD and the residual scales positive by construction — they
/// cannot land exactly on the boundary — so what is checked here is *practical* proximity to a
/// degenerate covariance structure (a near-singular Omega, a near-perfect IIV correlation, a
/// bounded residual parameter on its bound, or conditional modes that failed to converge
/// at the reported point, which is usually the first symptom of a genuinely degenerate
/// Omega/residual combination rather than an isolated per-subject numerical fluke), the
/// situations that make NONMEM-style boundary warnings useful in practice. Thresholds are
/// heuristic, documented inline, and ratios: none is a bound on a variance's or a scale's own
/// number, which depends on the units the model was written in (issue #278). A variance or
/// residual scale going to zero is reported from the fit's metric instead, where its coordinate's
/// expected information is negligible in chart units.
#[cfg(test)]
pub(crate) fn boundary_diagnostics(
    model: &ExecutableModelPlan,
    population_evaluation: &PopulationEvaluation,
) -> Result<Vec<String>> {
    boundary_diagnostics_under(
        model,
        population_evaluation,
        mantra_model::GenericOdeBackendChoice::Auto,
    )
}

/// [`boundary_diagnostics`] under the run's `generic_ode` backend choice, which decides what a
/// mode stopped at the objective's resolution stopped at (issue #139).
pub(crate) fn boundary_diagnostics_under(
    model: &ExecutableModelPlan,
    population_evaluation: &PopulationEvaluation,
    backend: mantra_model::GenericOdeBackendChoice,
) -> Result<Vec<String>> {
    let mut diagnostics = Vec::new();
    let unconverged = population_evaluation
        .subjects
        .iter()
        .filter(|s| !s.converged)
        .count();
    let total_unconverged = if population_evaluation.subjects.is_empty() {
        population_evaluation.failed_subjects
    } else {
        unconverged
    };
    // Against every subject the evaluation was asked for, failed ones included (issue #349): a
    // population whose every subject failed is "N of N", never "N of 0".
    diagnostics.extend(non_converged_modes_line(
        total_unconverged,
        population_evaluation.total_subjects,
        "subjects",
        "conditional",
        true,
    ));
    let noise_floor = population_evaluation.noise_floor_subjects();
    if noise_floor > 0 {
        // Off `generic_ode` the only resolution a mode search can stop at is the rounding error
        // of the objective, and it is reached above `eta_tolerance` only where the conditional
        // curvature is enormous, so this keeps the warning an unconverged mode used to carry
        // there (issue #273).
        let resolution = if model.is_numerically_integrated(backend) {
            "(generic_ode solver tolerance) with the gradient norm still above eta_tolerance; the \
             mode is as precise as the objective allows and is reported as converged"
        } else {
            "(its rounding error) with the gradient norm still above eta_tolerance; the mode is \
             as precise as the arithmetic allows and is reported as converged, but eta_tolerance \
             is below what the gradient resolves there, which takes a near-singular conditional \
             curvature: Omega, residual, and their uncertainty may reflect a degenerate region \
             rather than a stable optimum"
        };
        diagnostics.push(format!(
            "{} of {} subjects' conditional mode stopped at the objective's numerical resolution {}",
            noise_floor,
            population_evaluation.total_subjects,
            resolution
        ));
    }
    if !population_evaluation.failures.is_empty() {
        diagnostics.push(format!(
            "{} of {} subjects failed numerical evaluation at the fitted point ({}); Omega, \
             residual, and their uncertainty reflect only the accepted subset of the population",
            population_evaluation.failures.len(),
            population_evaluation.total_subjects,
            population_evaluation
                .failures
                .iter()
                .map(|f| f.subject.0.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        ));
    }
    diagnostics.extend(covariance_boundary_diagnostics(model)?);
    Ok(diagnostics)
}

/// The model-only half of [`boundary_diagnostics`] (Omega, Pi, and residual-scale boundary
/// checks), shared with the occasion-aware fitter, whose population evaluation is a different
/// type.
pub(crate) fn covariance_boundary_diagnostics(model: &ExecutableModelPlan) -> Result<Vec<String>> {
    let mut diagnostics = Vec::new();
    // A fixed-effects model (issue #389) has no Omega to be at a boundary.
    let eigenvalues = match model.omega.is_empty() {
        true => Vec::new(),
        false => symmetric_eigenvalues(&model.omega)?,
    };
    let max_eigenvalue = eigenvalues.iter().cloned().fold(f64::MIN, f64::max);
    let min_eigenvalue = eigenvalues.iter().cloned().fold(f64::MAX, f64::min);
    if eigenvalues.is_empty() {
    } else if min_eigenvalue <= 0.0 {
        diagnostics.push(format!(
            "Omega is at the boundary of the positive-definite cone: minimum eigenvalue {min_eigenvalue:.3e} is non-positive"
        ));
    } else if max_eigenvalue / min_eigenvalue > 1e4 {
        diagnostics.push(format!(
            "Omega is near-singular: eigenvalue ratio {:.3e} exceeds 1e4 (min {min_eigenvalue:.3e}, max {max_eigenvalue:.3e})",
            max_eigenvalue / min_eigenvalue
        ));
    }
    for i in 0..model.eta_dimension() {
        for j in (i + 1)..model.eta_dimension() {
            let correlation =
                model.omega[i][j] / (model.omega[i][i].sqrt() * model.omega[j][j].sqrt());
            if correlation.abs() > 0.95 {
                diagnostics.push(format!(
                    "near-boundary IIV correlation {correlation:.3} between {} and {}",
                    model.eta_ids[i].0, model.eta_ids[j].0
                ));
            }
        }
    }
    for (id, value) in model.residual_parameter_values() {
        // A `bounded` residual parameter within `1e-6` of its declared width of either end. That is
        // the one boundary a parameter value states in its own terms. A scale going to zero (a
        // `positive`, `nonnegative` or one-sided parameter) has no such unit: `1e-7` is a collapsed
        // scale for data of order one and an ordinary one for data of order `1e-6`, so it is
        // reported where a fit's metric finds the coordinate uninformed, in chart units (issue
        // #278), not by a threshold on the number here.
        let domain = model
            .model
            .parameters
            .iter()
            .find(|parameter| parameter.id.0 == id)
            .map(|parameter| parameter.domain);
        if let Some(ParameterDomain::Bounded { lower, upper }) = domain {
            let tolerance = 1e-6 * (upper - lower);
            if value - lower < tolerance || upper - value < tolerance {
                diagnostics.push(format!(
                    "residual parameter {id} has collapsed onto its domain boundary ({value:.3e})"
                ));
            }
        }
    }
    if let Some(block) = model.occasion_block.as_ref() {
        // The same three checks over the occasion-level covariance `Pi` (issue #52 Stage 4). The
        // boundary the Stage 2 variance-component estimator hit most often, `Pi` going to zero as
        // a whole, is not a statement about its eigenvalues' own numbers (issue #278): the
        // occasion fitter reports it where its metric finds a Pi coordinate uninformed
        // (`uninformed_occasion_block_diagnostics`).
        let eigenvalues = symmetric_eigenvalues(&block.pi)?;
        let max_eigenvalue = eigenvalues.iter().cloned().fold(f64::MIN, f64::max);
        let min_eigenvalue = eigenvalues.iter().cloned().fold(f64::MAX, f64::min);
        if min_eigenvalue <= 0.0 {
            diagnostics.push(format!(
                "Pi is at the boundary of the positive-definite cone: minimum eigenvalue {min_eigenvalue:.3e} is non-positive"
            ));
        } else if max_eigenvalue / min_eigenvalue > 1e4 {
            diagnostics.push(format!(
                "Pi is near-singular: eigenvalue ratio {:.3e} exceeds 1e4 (min {min_eigenvalue:.3e}, max {max_eigenvalue:.3e})",
                max_eigenvalue / min_eigenvalue
            ));
        }
        for i in 0..block.kappa_ids.len() {
            for j in (i + 1)..block.kappa_ids.len() {
                let correlation = block.pi[i][j] / (block.pi[i][i].sqrt() * block.pi[j][j].sqrt());
                if correlation.abs() > 0.95 {
                    diagnostics.push(format!(
                        "near-boundary IOV correlation {correlation:.3} between {} and {}",
                        block.kappa_ids[i].0, block.kappa_ids[j].0
                    ));
                }
            }
        }
    }
    Ok(diagnostics)
}

/// The report of a metric block that kept its expected information although that has an
/// uninformed coordinate (issue #272, `expected_block_or_empirical_repair`).
fn uninformed_block_diagnostic(
    block: &str,
    usual_cause: &str,
    what_scales_it: &str,
    assemblies: BlockMetricAssemblies,
) -> String {
    format!(
        "the {block} expected-information metric block had a coordinate with negligible \
         information in {} of {} metric assemblies and was kept, because the empirical \
         outer-product-of-scores information had none there either: the data do not inform that \
         coordinate ({usual_cause} is the usual cause); \
         {what_scales_it}",
        assemblies.expected_uninformed,
        assemblies.total()
    )
}

/// What the occasion fitter's metric found uninformed during the fit (issue #278): a covariance
/// coordinate whose expected information is negligible in chart units, counted over the metric
/// assemblies, and a residual one. This is where that fit reports a variance or a residual scale
/// as collapsed, in place of a threshold on the number itself.
pub(crate) fn uninformed_occasion_block_diagnostics() -> Vec<String> {
    let covariance =
        |block: &str, effects: &str, boundary: &str, assemblies: BlockMetricAssemblies| {
            format!(
                "the {block} expected-information metric block had a coordinate with negligible \
             information in {} of {} metric assemblies: the data, as the expected information \
             reads them, do not inform that coordinate (a variance going to zero is the usual \
             cause{boundary}; an effect that enters only through a residual-effect binding, which \
             the mean-sensitivity sandwich cannot see, is the other); its metric entry is the \
             information the {effects} themselves would carry if observed, an upper bound \
             (issues #280, #278)",
                assemblies.expected_uninformed,
                assemblies.total()
            )
        };
    let mut diagnostics = Vec::new();
    let omega = OMEGA_METRIC_ASSEMBLIES.with(|c| *c.borrow());
    if omega.expected_uninformed > 0 {
        diagnostics.push(covariance("Omega", "random effects", "", omega));
    }
    let pi = PI_METRIC_ASSEMBLIES.with(|c| *c.borrow());
    if pi.expected_uninformed > 0 {
        diagnostics.push(covariance(
            "Pi",
            "occasion-level effects",
            ", where the occasion-level block is at its lower boundary and its likelihood-ratio \
             test is the 50:50 chi-square mixture",
            pi,
        ));
    }
    let rho = RHO_METRIC_ASSEMBLIES.with(|c| *c.borrow());
    if rho.expected_uninformed > 0 {
        diagnostics.push(covariance("Rho", "period-level effects", "", rho));
    }
    let residual = RESIDUAL_METRIC_ASSEMBLIES.with(|c| *c.borrow());
    if residual.expected_uninformed > 0 {
        diagnostics.push(format!(
            "the residual-error expected-information metric block had a coordinate with \
             negligible information in {} of {} metric assemblies: the data, as the expected \
             information reads them, do not inform that coordinate (a residual scale going to \
             zero beside another that carries the error is the usual cause); only the metric \
             ridge scales it",
            residual.expected_uninformed,
            residual.total()
        ));
    }
    diagnostics
}

/// One expected-information block with its name and its place in the chart.
pub(crate) type InformationBlockInItsChart =
    (&'static str, crate::chart_units::ChartBlock, Vec<Vec<f64>>);

/// What a fitter that steps in no metric says about a collapsed variance or scale (issue #278).
///
/// A fitter with a Fisher-type metric reports a coordinate its metric found uninformed while it
/// ran. One that assembles no such block (the Euclidean and quasi-Newton optimizers, the diagonal
/// natural-gradient descent, the identity-metric group fitters) has no such rule, and a threshold
/// on the fitted number is a statement about
/// units, so the expected-information blocks are assembled once, at the point the fit reports,
/// and read by the same rule in chart units ([`uninformed_coordinates`]). `blocks` is that
/// assembly, each block with its place in the chart; an assembly that failed is reported as an
/// assessment that could not be made, never as nothing found.
pub(crate) fn uninformed_blocks_at_the_fitted_point(
    model: &ExecutableModelPlan,
    blocks: Result<Vec<InformationBlockInItsChart>>,
) -> Vec<String> {
    let unassessed = |why: String| {
        vec![format!(
            "whether a variance or a residual scale has collapsed could not be assessed at the \
             fitted point: {why}"
        )]
    };
    let blocks = match blocks {
        Ok(blocks) => blocks,
        Err(error) => {
            return unassessed(format!(
                "the expected information could not be assembled there ({error})"
            ))
        }
    };
    let mut diagnostics = Vec::new();
    for (label, block, values) in blocks {
        let units = match crate::chart_units::chart_units_in(model, &[block]) {
            Ok(units) if units.len() == values.len() => units,
            Ok(units) => {
                return unassessed(format!(
                    "the {label} expected-information block has {} coordinates and its chart {}",
                    values.len(),
                    units.len()
                ))
            }
            Err(error) => return unassessed(error.to_string()),
        };
        let uninformed = uninformed_coordinates(&values, &units).len();
        if uninformed > 0 {
            diagnostics.push(format!(
                "at the fitted point {uninformed} of the {} coordinates of the {label} \
                 expected-information block have negligible information in chart units: the \
                 data, as the expected information reads them, do not inform them (a variance or \
                 a scale going to zero is the usual cause; an effect that enters only through a \
                 residual-effect binding, which the mean-sensitivity sandwich cannot see, is the \
                 other). This fitter assembles no such block on its way, so it was assembled \
                 once, at the point it reports, to say so (issue #278)",
                values.len()
            ));
        }
    }
    diagnostics
}

/// [`uninformed_blocks_at_the_fitted_point`] for a single-level fit whose optimizer assembled no
/// metric: the Omega and residual expected-information blocks at the fitted model, each chosen by
/// the rule the metric fitters use (`expected_block_or_empirical_repair`, issue #272), so the
/// empirical scores inform a coordinate the expectation cannot see (a survival family's shape,
/// issue #200) here as they do under `rtr` (issue #390), and only a coordinate neither informs is
/// reported as collapsed.
fn single_level_uninformed_blocks_at_the_fitted_point(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &FitConfig,
    cache: Option<&SubjectModeCache>,
) -> Vec<String> {
    use crate::chart_units::ChartBlock;
    use crate::metric_blocks::{
        empirical_score_omega_metric, empirical_score_residual_metric,
        expected_block_or_empirical_repair,
    };
    thread_local! {
        // The repair's count, which no fit reports: this assembly is an assessment of the point,
        // not a metric the fit stepped with.
        static AT_THE_FITTED_POINT: std::cell::RefCell<BlockMetricAssemblies> =
            const { std::cell::RefCell::new(BlockMetricAssemblies::NONE) };
    }
    let step = config.finite_difference_step;
    let approximation = config.marginal_approximation;
    let blocks = (|| {
        let omega = expected_block_or_empirical_repair(
            mantra_information::expected_information_omega_log_cholesky_metric_cached(
                model, population, policy, step, cache,
            )?
            .values,
            &crate::chart_units::omega_chart_units(model),
            &AT_THE_FITTED_POINT,
            || empirical_score_omega_metric(model, population, policy, approximation, step, cache),
        )?;
        let residual =
            mantra_information::expected_information_residual_log_positive_metric_cached(
                model, population, policy, step, cache,
            )?
            .values;
        let residual = expected_block_or_empirical_repair(
            residual.clone(),
            &crate::chart_units::unit_free(residual.len()),
            &AT_THE_FITTED_POINT,
            || {
                empirical_score_residual_metric(
                    model,
                    population,
                    policy,
                    approximation,
                    step,
                    cache,
                )
            },
        )?;
        Ok(vec![
            ("Omega", ChartBlock::Omega, omega),
            ("residual-error", ChartBlock::Residual, residual),
        ])
    })();
    uninformed_blocks_at_the_fitted_point(model, blocks)
}

/// The closing evaluation of the fitted model under the objective the fit optimized (issue #252):
/// the adaptive Gauss-Hermite grid for a multi-node request (each mixture class integrated on its
/// own grid, warm-started from its own recorded mode), the historical mixture-aware Laplace
/// evaluation otherwise.
fn evaluate_closing_population(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &FitConfig,
    cache: Option<&SubjectModeCache>,
    mixture_cache: Option<&MixtureModeCache>,
) -> Result<(crate::two_start::TwoStartEvaluation, Option<String>)> {
    let warm = crate::two_start::evaluate(model, population, policy, config, cache, mixture_cache)?;
    let warm_objective = warm.objective_value().ok();
    // Issue #392: every subject's mode is searched from the prior mean too, and the lower kept.
    let two_start =
        crate::two_start::two_start_evaluation(model, population, policy, config, warm)?;
    let not_converged = match warm_objective {
        Some(objective) => crate::two_start::not_converged_reason(objective, &two_start)?,
        None => None,
    };
    Ok((two_start, not_converged))
}

/// The closing evaluation of a fit's reported point, with what its two starts found (issue
/// #392): the population it is evaluated on (every subject, or the active ones when captured
/// failures are not retried), the evaluation of that population at each subject's lower mode, the subjects
/// whose two searches disagree, and the line saying the fit is not converged where the kept
/// modes lower the objective the optimizer stopped on.
pub(crate) struct ClosingEvaluation<'p> {
    pub(crate) active_population: std::borrow::Cow<'p, SegmentedPopulation>,
    pub(crate) evaluation: mantra_engine::PopulationEvaluation,
    pub(crate) start_dependent_modes: Vec<crate::conditional_hessian_audit::StartDependentMode>,
    pub(crate) not_converged: Option<String>,
    /// Under a population mixture, the classes' modes in `evaluation` where it is not the warm
    /// evaluation (issue #400).
    pub(crate) mixture_seeds: Option<MixtureModeCache>,
}

/// The closing evaluation of `model` as [`finalize_result`] reports it. An episode fitter runs it
/// before finishing (issue #385: to resume from lower modes it finds) and hands it over, so the
/// evaluation is not repeated.
pub(crate) fn closing_evaluation<'p>(
    model: &ExecutableModelPlan,
    population: &'p SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &FitConfig,
    permanently_excluded: &std::collections::BTreeMap<
        mantra_types::SubjectId,
        mantra_engine::SubjectFailure,
    >,
    cache: Option<&SubjectModeCache>,
    mixture_cache: Option<&MixtureModeCache>,
) -> Result<ClosingEvaluation<'p>> {
    let start_dependent_modes;
    let two_start_not_converged;
    let mixture_seeds;
    let (active_population, evaluation) = if !policy.capture_subject_failures
        || policy.retry_captured_subjects
        || permanently_excluded.is_empty()
    {
        let (two_start, reason) =
            evaluate_closing_population(model, population, policy, config, cache, mixture_cache)?;
        // The caller's own population: nothing to copy, and the streams the run prepared for
        // its subjects serve the closing passes too (issue #17).
        start_dependent_modes = two_start.start_dependent_modes;
        two_start_not_converged = reason;
        mixture_seeds = two_start.mixture_seeds;
        (std::borrow::Cow::Borrowed(population), two_start.evaluation)
    } else {
        let active = population.filter_subjects(|s| !permanently_excluded.contains_key(&s.subject));
        let (two_start, reason) =
            evaluate_closing_population(model, &active, policy, config, cache, mixture_cache)?;
        start_dependent_modes = two_start.start_dependent_modes;
        two_start_not_converged = reason;
        mixture_seeds = two_start.mixture_seeds;
        (std::borrow::Cow::Owned(active), two_start.evaluation)
    };
    Ok(ClosingEvaluation {
        active_population,
        evaluation,
        start_dependent_modes,
        not_converged: two_start_not_converged,
        mixture_seeds,
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn finalize_result(
    method: (&str, &str),
    model: ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &FitConfig,
    converged: bool,
    iterations: Vec<FitIteration>,
    permanently_excluded: &std::collections::BTreeMap<
        mantra_types::SubjectId,
        mantra_engine::SubjectFailure,
    >,
    cache: Option<&SubjectModeCache>,
    mixture_cache: Option<&MixtureModeCache>,
    population_prior: Option<&std::sync::Arc<crate::population_prior::ResolvedPopulationPrior>>,
    closing: Option<ClosingEvaluation<'_>>,
) -> Result<FitResult> {
    // Issue #175: this final re-evaluation of the fitted model, for the returned `FitResult`'s own
    // reporting, must warm-start each mixture class from *its own* recorded mode too — `cache` (the
    // flat, non-mixture `SubjectModeCache`) only ever holds each subject's *MAP*-class eta (the
    // outer `SubjectEvaluation.eta` `record_from_population` records), which is a class-mismatched,
    // sometimes numerically bad seed for every other class. Without `mixture_cache` here, a
    // well-separated fitted mixture's non-MAP classes cold-started from that mismatched seed could
    // fail to reach a positive-definite mode outright at this last, otherwise-unguarded evaluation.
    let ClosingEvaluation {
        active_population,
        evaluation: population_evaluation,
        start_dependent_modes,
        not_converged: two_start_not_converged,
        mixture_seeds: _,
    } = match closing {
        Some(closing) => closing,
        None => closing_evaluation(
            &model,
            population,
            policy,
            config,
            permanently_excluded,
            cache,
            mixture_cache,
        )?,
    };
    let mut population_evaluation = population_evaluation;
    if let std::borrow::Cow::Owned(_) = active_population {
        // The permanently excluded subjects stay in the denominator.
        let eval = &mut population_evaluation;
        eval.total_subjects = population.subjects.len();
        for failure in permanently_excluded.values() {
            eval.failures.push(failure.clone());
        }
        eval.failures.sort_by(|a, b| a.subject.cmp(&b.subject));
        eval.failed_subjects = eval.failures.len();
        if let Some(declaration) = eval.marginal_approximation.as_deref_mut() {
            // A permanently excluded subject stays in the denominator of the declaration too.
            declaration.failed_subjects =
                eval.failures.iter().map(|f| f.subject.0.clone()).collect();
        }
        if !eval.failures.is_empty() {
            eval.status = mantra_engine::PopulationStatus::Failed;
        }
        // The excluded subjects' records are counted, in no term (issue #225).
        mantra_engine::objective_decomposition::attach_population_decomposition(
            &model,
            population,
            eval,
            policy.execution.reduction(),
        )?;
    }

    let mut boundary_diagnostics = boundary_diagnostics_under(
        &model,
        &population_evaluation,
        policy.generic_ode_solver.backend,
    )
    .unwrap_or_else(|error| vec![format!("boundary diagnostics unavailable: {error}")]);
    boundary_diagnostics.extend(crate::chart::covariance_pivot_floor_diagnostic(
        config.covariance_pivot_floor()?,
    ));
    boundary_diagnostics.extend(crate::run_context::fewer_subjects_diagnostic(
        &model, population, config,
    )?);
    let closure_unconverged = closure_unconverged_subjects();
    if !closure_unconverged.is_empty() {
        boundary_diagnostics.push(format!(
            "{} subject(s) {UNCONVERGED_SEARCH} solve during an \
             intermediate gradient/Hessian evaluation while fitting ({}); step directions computed \
             from those evaluations may be inexact even where the final point above converged",
            closure_unconverged.len(),
            closure_unconverged
                .iter()
                .map(|s| s.0.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        ));
    }
    let closure_damped = closure_damped_subjects();
    if !closure_damped.is_empty() {
        boundary_diagnostics.push(format!(
            "{} subject(s) {REQUIRED_DAMPING} the joint eta-Hessian numerically positive \
             definite during an intermediate gradient/Hessian evaluation while fitting ({}); this \
             subject's curvature contribution to that step was {REGULARIZED_NOT_EXACT}",
            closure_damped.len(),
            closure_damped
                .iter()
                .map(|s| s.0.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        ));
    }
    let closure_failed = closure_failed_subjects();
    if !closure_failed.is_empty() {
        boundary_diagnostics.push(format!(
            "{} subject(s) failed evaluation entirely (not merely non-convergence) during an \
             intermediate gradient/Hessian evaluation while fitting ({}); that subject's \
             contribution was dropped from that step's gradient/Hessian, though the final \
             reported point above is checked independently",
            closure_failed.len(),
            closure_failed
                .iter()
                .map(|s| s.0.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        ));
    }
    // How the fit's own metric was built (issue #390): the path, not the point, so never a
    // boundary finding and never a reason to unqualify an uncertainty report.
    let mut fit_metric_provenance = Vec::new();
    let metric_damped = damped_metric_blocks();
    if !metric_damped.is_empty() {
        let max_regularization = metric_damped
            .iter()
            .map(|(_, r)| *r)
            .fold(0.0_f64, f64::max);
        let blocks: std::collections::BTreeSet<&str> =
            metric_damped.iter().map(|(b, _)| *b).collect();
        fit_metric_provenance.push(format!(
            "{} required damping to keep numerically positive definite while assembling the \
             expected-information metric during fitting (max regularization {:.3e}); the \
             affected block's metric contribution to the preconditioner was regularized rather \
             than exact",
            blocks.into_iter().collect::<Vec<_>>().join(", "),
            max_regularization
        ));
    }
    let residual = RESIDUAL_METRIC_ASSEMBLIES.with(|c| *c.borrow());
    let omega = OMEGA_METRIC_ASSEMBLIES.with(|c| *c.borrow());
    let monte_carlo_assemblies = MONTE_CARLO_METRIC_ASSEMBLIES.with(|c| *c.borrow());
    if residual.total() + omega.total() + monte_carlo_assemblies == 0
        && !model.uses_monte_carlo_information()
    {
        // No metric was assembled during this fit, so none could find a coordinate uninformed.
        // The modes the closing evaluation just found are the modes at this model, so the one
        // assembly starts from them; a mixture's classes each have their own, which that
        // evaluation records for the most probable class only, and keep the fit's cache.
        let closing_modes = model.population_mixture.is_none().then(|| {
            let mut modes = SubjectModeCache::new();
            modes.record_from_population(&population_evaluation);
            modes
        });
        boundary_diagnostics.extend(single_level_uninformed_blocks_at_the_fitted_point(
            &model,
            &active_population,
            policy,
            config,
            closing_modes.as_ref().or(cache),
        ));
    }
    if residual.empirical > 0 {
        fit_metric_provenance.push(format!(
            "the residual-error metric block was replaced by the empirical outer-product-of-scores \
             information in {} of {} metric assemblies, because its \
             expected-information block was numerically degenerate there (a residual parameter, \
             e.g. a survival-family shape, the prediction-bound Fisher weight does not depend on; \
             issue #200); that block is an observed-data quantity, not an expectation",
            residual.empirical,
            residual.total()
        ));
    }
    if residual.expected_uninformed > 0 {
        boundary_diagnostics.push(uninformed_block_diagnostic(
            "residual-error",
            "a residual scale going to zero",
            "only the metric ridge scales it",
            residual,
        ));
    }
    if omega.empirical > 0 {
        fit_metric_provenance.push(format!(
            "the Omega metric block was replaced by the empirical outer-product-of-scores \
             information in {} of {} metric assemblies, because its expected-\
             information block was numerically degenerate there (a random effect referenced only \
             by a residual-effect binding has zero mean sensitivity; issue #81 axis 3 phase 11); \
             that block is an observed-data quantity, not an expectation",
            omega.empirical,
            omega.total()
        ));
    }
    if omega.expected_uninformed > 0 {
        boundary_diagnostics.push(uninformed_block_diagnostic(
            "Omega",
            "a variance going to zero",
            "its metric entry is the information the random effects themselves would carry if \
             observed, (N/2) tr(S S) in the basis where Omega is the identity, an upper bound \
             (issue #280)",
            omega,
        ));
    }
    if config.fixed_effect_metric == FixedEffectMetric::Auto {
        let (eta_zero, switched) = auto_fixed_metric_assemblies();
        if switched > 0 {
            fit_metric_provenance.push(format!(
                "fixed_effect_metric = Auto replaced the eta=0 expected-FIM fixed-effect metric \
                 block with conditional Gauss-Newton at the accepted iterate's conditional modes \
                 in {switched} of {} metric assemblies, because the eta=0 block was numerically \
                 rank-deficient there (a fixed parameter the eta=0 linearization carries no \
                 information on, e.g. a random_effect_transforms shape parameter; issue #190)",
                eta_zero + switched
            ));
        }
    }
    // The historical metric description is kept byte-for-byte whenever the eta=0 fixed block was
    // the one actually used throughout (`EtaZeroExpected`, or `Auto` without a switch).
    let used_eta_zero_throughout = match config.fixed_effect_metric {
        FixedEffectMetric::EtaZeroExpected => true,
        FixedEffectMetric::ConditionalGaussNewton => false,
        FixedEffectMetric::Auto => auto_fixed_metric_assemblies().1 == 0,
    };
    if monte_carlo_assemblies > 0 {
        fit_metric_provenance.push(format!(
            "the metric came from the Monte Carlo score outer product in {monte_carlo_assemblies} \
             assemblies ({MONTE_CARLO_METRIC_SAMPLES} simulated population replicates each, seed \
             {MONTE_CARLO_METRIC_SEED}): the likelihood has no usable per-record Fisher weight (a \
             latent chain, or a family with no closed form); the fixed, Omega and residual blocks \
             are the diagonal blocks of that estimate (cross-block information dropped), a noisy \
             preconditioner, not an exact expected information"
        ));
    }
    let failed_draws = MONTE_CARLO_METRIC_FAILED_DRAWS.with(|c| *c.borrow());
    if failed_draws > 0 {
        fit_metric_provenance.push(format!(
            "{failed_draws} simulated subject evaluation(s) failed while assembling the Monte Carlo \
             metric and were left out of its averages (a conditional-mode search that diverged on \
             simulated data); the metric is a preconditioner, so the fit itself is unaffected"
        ));
    }
    if let Some(record) = crate::metric_blocks::take_monte_carlo_block_record() {
        fit_metric_provenance.extend(record.messages);
    }
    let metric = if monte_carlo_assemblies > 0 {
        format!(
            "block_diagonal: Monte Carlo score outer product ({MONTE_CARLO_METRIC_SAMPLES} \
             simulated population replicates per assembly) for fixed effects, Omega \
             (log-Cholesky) and residual coordinates; cross-block information dropped"
        )
    } else if used_eta_zero_throughout {
        method.1.to_string()
    } else {
        format!(
            "{}; fixed-effect metric block overridden by FitConfig::fixed_effect_metric: {}",
            method.1,
            config.fixed_effect_metric.description()
        )
    };
    // A FREM cell table's blocks (issue #302) are each the complete-data information over the
    // cells: the statement says so rather than name a single-plan operator alone.
    let metric = if model.frem().is_some_and(|block| block.categories.is_some())
        && monte_carlo_assemblies == 0
    {
        format!(
            "{metric}; on a FREM cell table (issue #302) each fixed-effect, Omega and residual \
             block is the complete-data information over the cells, a subject taken in its \
             observed cell or over the cells its observed categories allow, weighted by the cell \
             probabilities renormalized over them, and the cell logits take the BHHH weight-block \
             metric"
        )
    } else {
        metric
    };
    let conditional_hessian_audit = crate::conditional_hessian_audit::attach(
        crate::conditional_hessian_audit::audit_blocks(
            &mantra_engine::prior_whitened_curvature::single_level_block_curvatures(
                &model,
                &active_population,
                policy,
                &population_evaluation,
            ),
            &crate::conditional_hessian_audit::AuditContext::single_level(
                &model,
                policy,
                config.marginal_approximation,
                &population_evaluation.objective_name,
                crate::frem_cells::blocks_of_failed_subjects(
                    &model,
                    &active_population,
                    &population_evaluation.failures,
                )?,
            )
            .with_start_dependent_modes(start_dependent_modes),
            config.conditional_hessian_flag_below()?,
        ),
        &mut boundary_diagnostics,
    );
    // Issue #392: a fit whose reported point moved to lower modes stopped on another objective.
    let converged = match two_start_not_converged {
        Some(reason) => {
            boundary_diagnostics.push(reason);
            false
        }
        None => converged,
    };
    let diag_config = DiagnosticsConfig::default();
    // The fitted model's own semantic hash (issue #255: it was the model id), so a reader of the
    // fit's diagnostics can check the model it holds is the fitted one.
    let fitted_hash = mantra_model::scientific_model_semantic_hash(&model.model)?;
    let diagnostics = compute_population_diagnostics(
        &model,
        &active_population,
        &fitted_hash,
        policy,
        &population_evaluation,
        &diag_config,
    );
    // Issue #87: a fit whose diagnostics failed says why, so a reader (a residual plot) names the
    // reason instead of finding nothing.
    let (diagnostics, diagnostics_unavailable) = match diagnostics {
        Ok(report) => (Some(report), None),
        Err(error) => (None, Some(error.to_string())),
    };
    let held = model.held_parameter_request();
    // Issue #22: every fit of a plan with process noise reports whether its process and
    // measurement noise can be told apart, never silently.
    let (process_noise_confounding, process_noise_confounding_unavailable) = if model
        .process_noise()
        .is_some()
    {
        match process_noise_confounding(&model, &active_population, &population_evaluation, policy)
        {
            Ok(report) => (Some(Box::new(report)), None),
            Err(error) => (None, Some(error.to_string())),
        }
    } else {
        (None, None)
    };
    let likelihood = population_evaluation.objective_value()?;
    // A maximum a posteriori fit (issue #202): the objective it minimized is the likelihood plus
    // the declared prior, recorded with its parts.
    let entry_law = crate::entry_selection::closing_record(
        config,
        &model,
        policy,
        &population_evaluation,
        likelihood,
    )?;
    let (objective, metric, population_prior) = match population_prior {
        None => match entry_law.as_ref().and_then(|law| law.selection.as_ref()) {
            Some(parts) => (
                parts.scored - parts.survival_to_entry,
                format!("{metric}{}", crate::entry_selection::METRIC_NOTE),
                None,
            ),
            None => (likelihood, metric, None),
        },
        Some(prior) => {
            let values = prior.factor_values_at_plan(&model)?;
            let record = prior.record(&population_evaluation.objective_name, likelihood, &values);
            (
                record.components.total,
                format!("{metric}{}", crate::population_prior::METRIC_NOTE),
                Some(Box::new(record)),
            )
        }
    };
    Ok(FitResult {
        marginal_approximation: population_evaluation
            .marginal_approximation
            .as_deref()
            .cloned(),
        optimizer: method.0.into(),
        metric,
        objective,
        model: model.model.clone(),
        converged,
        iterations,
        uncertainty: None,
        uncertainty_unavailable: None,
        uncertainty_not_applicable: None,
        boundary_diagnostics,
        fit_metric_provenance,
        diagnostics,
        diagnostics_unavailable,
        population_evaluation,
        held,
        held_zero_form: None,
        laplace_gradient_backend: None,
        gradient_realization: None,
        stopped_at_noise_floor: false,
        stopping_policy: config.stopping.recorded(),
        lanes: None,
        execution: None,
        ode_solver: None,
        conditional_hessian_audit,
        pathway_overlap: None,
        saddle_audit: None,
        global_search: None,
        population_prior,
        entry_law,
        group_lasso: None,
        objective_decomposition: None,
        process_noise_confounding,
        process_noise_confounding_unavailable,
    })
}

/// The confounding report at the fit's conditional modes, over the subjects the evaluation
/// scored (issue #22).
fn process_noise_confounding(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    evaluation: &mantra_engine::PopulationEvaluation,
    policy: &RuntimePolicy,
) -> Result<mantra_engine::sde_kalman::ProcessNoiseConfounding> {
    let mut subjects = Vec::new();
    let mut etas = Vec::new();
    for scored in &evaluation.subjects {
        if let Some(subject) = population
            .subjects
            .iter()
            .find(|subject| subject.subject == scored.subject)
        {
            subjects.push(subject.clone());
            etas.push(scored.eta.clone());
        }
    }
    mantra_engine::sde_kalman::confounding(model, &subjects, &etas, policy.sde_information_route)
}

#[cfg(test)]
mod non_converged_modes_tests {
    use super::non_converged_modes_line;

    /// Every fitter's line, word for word as each wrote its own before issue #345.
    #[test]
    fn every_fitter_states_its_unconverged_modes_in_its_own_words() {
        let cases = [
            (
                ("subjects", "conditional", true),
                "2 of 7 subjects' conditional mode did not converge at the fitted point; Omega, \
                 residual, and their uncertainty may reflect an unstable region rather than a \
                 stable optimum",
            ),
            (
                ("groups", "[kappa_g; eta]", false),
                "2 of 7 groups' [kappa_g; eta] mode did not converge at the fitted point",
            ),
            (
                ("groups", "[kappa_g; latent_1..latent_m]", false),
                "2 of 7 groups' [kappa_g; latent_1..latent_m] mode did not converge at the \
                 fitted point",
            ),
            (
                ("units", "[hub; eta]", false),
                "2 of 7 units' [hub; eta] mode did not converge at the fitted point",
            ),
            (
                ("subjects", "[eta; kappa]", false),
                "2 of 7 subjects' [eta; kappa] mode did not converge at the fitted point",
            ),
        ];
        for ((units, latent, consequence), expected) in cases {
            assert_eq!(
                non_converged_modes_line(2, 7, units, latent, consequence).as_deref(),
                Some(expected)
            );
            assert_eq!(
                non_converged_modes_line(0, 7, units, latent, consequence),
                None
            );
        }
    }
}
