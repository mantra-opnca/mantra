//! What a finished fit reports about boundaries, damping and failed subjects.

use super::support::*;
use crate::*;
use mantra_model::{ExecutableModelPlan, RuntimePolicy};
use mantra_types::math;
use mantra_types::MantraError;

#[test]
fn omega_uncertainty_is_reported_on_the_natural_variance_covariance_scale() {
    let model = perturbed_initial_model();
    let population = truth_population();
    let uncertainty = omega_uncertainty(&model, &population, &RuntimePolicy::default()).unwrap();
    assert_eq!(uncertainty.len(), 3);
    assert_eq!(uncertainty[0].parameter, "omega_variance[ETA_CL]");
    assert_eq!(uncertainty[1].parameter, "omega_covariance[ETA_V,ETA_CL]");
    assert_eq!(uncertainty[2].parameter, "omega_variance[ETA_V]");
    assert!((uncertainty[0].estimate - model.omega[0][0]).abs() < 1e-14);
    assert!((uncertainty[1].estimate - model.omega[1][0]).abs() < 1e-14);
    assert!((uncertainty[2].estimate - model.omega[1][1]).abs() < 1e-14);
    assert!(uncertainty.iter().all(|item| item.standard_error > 0.0));
    assert_eq!(uncertainty[1].relative_standard_error_percent, None);
    assert!(uncertainty.iter().all(|item| {
        item.provenance.objective == "LaplaceContinuous"
            && item.provenance.information_kind == "population observed Hessian"
            && item.provenance.source_chart.contains("log-Cholesky")
            && item.provenance.random_effect_treatment.contains("profiled")
            && item.provenance.approximation.contains("cross-coordinate")
            && item.provenance.report_scale.contains("natural Omega")
            && item.provenance.transformation.contains("Omega = L L^T")
    }));
}

/// The legacy fixed-effect report is the delta method on the observed Hessian of the Laplace
/// objective in the fixed effects' own chart coordinates. The Hessian is rebuilt here from
/// central differences of the objective itself (no closure, no implicit function theorem), and the
/// 2x2 inverse in closed form.
#[test]
fn fixed_effect_uncertainty_is_the_delta_method_on_a_finite_difference_hessian() {
    let model = perturbed_initial_model();
    let population = truth_population();
    let policy = RuntimePolicy::default();
    let report = fixed_effect_uncertainty(&model, &population, &policy, 1e-4).unwrap();
    let values = model.fixed_parameter_values();
    assert_eq!(values.len(), 2);
    assert_eq!(report.len(), 2);

    let objective_at = |x: [f64; 2]| {
        mantra_engine::evaluate_population(
            &model.with_fixed_coordinates(&x).unwrap(),
            &population,
            &policy,
        )
        .unwrap()
        .objective_value()
        .unwrap()
    };
    let centre = [math::ln(values[0].1), math::ln(values[1].1)];
    let h = 5e-3;
    let at = |di: f64, dj: f64| objective_at([centre[0] + di * h, centre[1] + dj * h]);
    let f0 = at(0.0, 0.0);
    let h00 = (at(1.0, 0.0) - 2.0 * f0 + at(-1.0, 0.0)) / (h * h);
    let h11 = (at(0.0, 1.0) - 2.0 * f0 + at(0.0, -1.0)) / (h * h);
    let h01 = (at(1.0, 1.0) - at(1.0, -1.0) - at(-1.0, 1.0) + at(-1.0, -1.0)) / (4.0 * h * h);
    let determinant = h00 * h11 - h01 * h01;
    assert!(determinant > 0.0, "the fixture sits in a convex region");
    let inverse_diagonal = [h11 / determinant, h00 / determinant];

    for i in 0..2 {
        // A positive parameter sits on the log chart, so d(natural)/d(coordinate) is its value.
        let expected = values[i].1 * inverse_diagonal[i].sqrt();
        let row = &report[i];
        assert_eq!(row.parameter, values[i].0);
        assert_eq!(row.estimate, values[i].1);
        assert!(
            (row.standard_error - expected).abs() <= 2e-3 * expected,
            "{}: {} vs {expected}",
            row.parameter,
            row.standard_error
        );
        assert_eq!(
            row.relative_standard_error_percent,
            Some(100.0 * row.standard_error / values[i].1)
        );
        assert_eq!(row.provenance.objective, "LaplaceContinuous");
        assert_eq!(
            row.provenance.information_kind,
            "population observed Hessian"
        );
    }
}

/// The residual report reads the diagonal of the observed curvature in the scale's own chart
/// (log for a positive scale) and takes `1/curvature` as the coordinate variance, without
/// inverting the full Hessian. The curvature is rebuilt from central differences of the
/// objective in `ln(sigma)`.
#[test]
fn residual_uncertainty_is_the_delta_method_on_the_diagonal_curvature_of_the_scale() {
    let model = perturbed_initial_model();
    let population = truth_population();
    let policy = RuntimePolicy::default();
    let report = residual_uncertainty(&model, &population, &policy).unwrap();
    assert_eq!(report.len(), 1);
    let sigma = model.residual_parameter_values()[0].1;
    assert_eq!(report[0].parameter, "SIGMA_ADD");

    let objective_at = |coordinate: f64| {
        mantra_engine::evaluate_population(
            &model.with_residual_log_coordinates(&[coordinate]).unwrap(),
            &population,
            &policy,
        )
        .unwrap()
        .objective_value()
        .unwrap()
    };
    let h = 5e-3;
    let centre = math::ln(sigma);
    let curvature = (objective_at(centre + h) - 2.0 * objective_at(centre)
        + objective_at(centre - h))
        / (h * h);
    assert!(curvature > 0.0);
    let expected = sigma / curvature.sqrt();
    assert!(
        (report[0].standard_error - expected).abs() <= 2e-3 * expected,
        "{} vs {expected}",
        report[0].standard_error
    );
    assert_eq!(report[0].estimate, sigma);
    assert_eq!(
        report[0].relative_standard_error_percent,
        Some(100.0 * report[0].standard_error / sigma)
    );
}

fn evaluated_truth_population(model: &ExecutableModelPlan) -> mantra_engine::PopulationEvaluation {
    mantra_engine::evaluate_population(model, &truth_population(), &RuntimePolicy::default())
        .unwrap()
}

/// The count in "n of m subjects" comes from the subjects that did not converge, and the total is
/// every subject the evaluation was asked for (issue #349).
#[test]
fn boundary_diagnostics_count_the_unconverged_subjects_among_all_subjects() {
    let model = iv_model(TRUTH_CL, TRUTH_V, TRUTH_OMEGA, TRUTH_SIGMA_ADD);
    let mut evaluation = evaluated_truth_population(&model);
    assert_eq!(evaluation.subjects.len(), ETAS.len());
    assert!(boundary_diagnostics(&model, &evaluation)
        .unwrap()
        .is_empty());
    evaluation.subjects[1].converged = false;
    evaluation.subjects[4].converged = false;
    // `failed_subjects` counts something else when subjects are present and must not be read.
    evaluation.failed_subjects = 5;
    let lines = boundary_diagnostics(&model, &evaluation).unwrap();
    assert_eq!(lines.len(), 1, "{lines:?}");
    assert!(
        lines[0].starts_with("2 of 6 subjects' conditional mode did not converge"),
        "{}",
        lines[0]
    );
}

/// A failed subject stays in the line's denominator (issue #349): with two of eight failed the
/// unconverged are counted against eight, and with every subject failed the line reads "8 of 8",
/// never "8 of 0".
#[test]
fn boundary_diagnostics_keep_failed_subjects_in_the_denominator() {
    use mantra_engine::{EvaluationStage, SubjectErrorKind, SubjectFailure};
    let failure = |name: &str| SubjectFailure {
        subject: mantra_types::SubjectId(name.into()),
        stage: EvaluationStage::ConditionalModeSearch,
        error_kind: SubjectErrorKind::NumericalDivergence,
        message: "diverged".into(),
        partial_state: None,
    };
    let model = iv_model(TRUTH_CL, TRUTH_V, TRUTH_OMEGA, TRUTH_SIGMA_ADD);
    let mut partly = evaluated_truth_population(&model);
    partly.subjects[2].converged = false;
    partly.subjects[5].stopped_at_noise_floor = true;
    partly.total_subjects = 8;
    partly.failed_subjects = 2;
    partly.failures = vec![failure("subject-06"), failure("subject-07")];
    let lines = boundary_diagnostics(&model, &partly).unwrap();
    assert!(
        lines[0].starts_with("1 of 8 subjects' conditional mode did not converge"),
        "{lines:?}"
    );
    assert!(
        lines[1].starts_with("1 of 8 subjects' conditional mode stopped at"),
        "{lines:?}"
    );
    assert!(lines[2].starts_with("2 of 8 subjects failed numerical evaluation"));

    let mut all_failed = evaluated_truth_population(&model);
    all_failed.subjects.clear();
    all_failed.total_subjects = 8;
    all_failed.evaluated_subjects = 0;
    all_failed.failed_subjects = 8;
    all_failed.failures = (0..8)
        .map(|i| failure(&format!("subject-{i:02}")))
        .collect();
    let lines = boundary_diagnostics(&model, &all_failed).unwrap();
    assert!(
        lines[0].starts_with("8 of 8 subjects' conditional mode did not converge"),
        "{lines:?}"
    );
    assert!(
        lines.iter().all(|line| !line.contains(" of 0 ")),
        "{lines:?}"
    );
    assert!(lines[1].starts_with("8 of 8 subjects failed numerical evaluation"));
}

/// A mode that stopped at the objective's resolution is reported as converged, and the line says
/// what that resolution is: the solver's tolerance on an integrated `generic_ode`, rounding
/// everywhere else, including a `generic_ode` the matrix exponential runs. The wording follows the
/// backend the run asked for, not the plan's kernel alone.
#[test]
fn boundary_diagnostics_name_the_resolution_a_mode_stopped_at_by_the_backend() {
    use mantra_model::GenericOdeBackendChoice;
    let analytic = iv_model(TRUTH_CL, TRUTH_V, TRUTH_OMEGA, TRUTH_SIGMA_ADD);
    let mut evaluation = evaluated_truth_population(&analytic);
    evaluation.subjects[0].stopped_at_noise_floor = true;
    evaluation.subjects[3].stopped_at_noise_floor = true;
    let lines =
        boundary_diagnostics_under(&analytic, &evaluation, GenericOdeBackendChoice::Auto).unwrap();
    assert_eq!(lines.len(), 1, "{lines:?}");
    assert!(
        lines[0].starts_with(
            "2 of 6 subjects' conditional mode stopped at the objective's numerical resolution (its rounding error)"
        ),
        "{}",
        lines[0]
    );
    assert!(lines[0].contains("eta_tolerance is below what the gradient resolves"));

    let (ode, _) = generic_ode_fixture();
    let integrated =
        boundary_diagnostics_under(&ode, &evaluation, GenericOdeBackendChoice::Integrator).unwrap();
    let noise: Vec<_> = integrated
        .iter()
        .filter(|line| line.contains("numerical resolution"))
        .collect();
    assert_eq!(noise.len(), 1, "{integrated:?}");
    assert!(
        noise[0].contains("(generic_ode solver tolerance)")
            && noise[0].contains("is reported as converged")
            && !noise[0].contains("rounding error"),
        "{}",
        noise[0]
    );
    // Forcing nothing on an affine generic_ode leaves it to the matrix exponential, which is exact
    // to rounding.
    let exponential =
        boundary_diagnostics_under(&ode, &evaluation, GenericOdeBackendChoice::Auto).unwrap();
    assert!(
        exponential
            .iter()
            .any(|line| line.contains("(its rounding error)")),
        "{exponential:?}"
    );
}

/// A failed subject is named, in the order the evaluation lists them, against the population's
/// total, and the line says the covariance reflects only the accepted subset.
#[test]
fn boundary_diagnostics_name_the_subjects_that_failed_numerical_evaluation() {
    use mantra_engine::{EvaluationStage, SubjectErrorKind, SubjectFailure};
    let model = iv_model(TRUTH_CL, TRUTH_V, TRUTH_OMEGA, TRUTH_SIGMA_ADD);
    let mut evaluation = evaluated_truth_population(&model);
    evaluation.total_subjects = 8;
    for name in ["subject-06", "subject-07"] {
        evaluation.failures.push(SubjectFailure {
            subject: mantra_types::SubjectId(name.into()),
            stage: EvaluationStage::ConditionalModeSearch,
            error_kind: SubjectErrorKind::NumericalDivergence,
            message: "diverged".into(),
            partial_state: None,
        });
    }
    let lines = boundary_diagnostics(&model, &evaluation).unwrap();
    assert_eq!(lines.len(), 1, "{lines:?}");
    assert!(
        lines[0].starts_with(
            "2 of 8 subjects failed numerical evaluation at the fitted point (subject-06, subject-07)"
        ),
        "{}",
        lines[0]
    );
    assert!(lines[0].contains("reflect only the accepted subset of the population"));
}

/// A bounded residual parameter is on its boundary when it is within a millionth of the declared
/// width of either end, and only then: a scale near zero on an unbounded-above chart is left to the
/// metric (issue #278), and a bounded one in the middle of its range is silent.
#[test]
fn boundary_diagnostics_flag_a_bounded_residual_parameter_on_its_domain_boundary() {
    use mantra_model::ParameterDomain;
    let at = |value: f64| {
        let mut scientific = iv_model(TRUTH_CL, TRUTH_V, TRUTH_OMEGA, TRUTH_SIGMA_ADD)
            .model
            .clone();
        let sigma = scientific
            .parameters
            .iter_mut()
            .find(|parameter| parameter.id.0 == "SIGMA_ADD")
            .unwrap();
        sigma.domain = ParameterDomain::Bounded {
            lower: 0.0,
            upper: 2.0,
        };
        sigma.value = value;
        let model = scientific.compile().unwrap();
        covariance_boundary_diagnostics(&model).unwrap()
    };
    assert!(at(0.1).is_empty());
    let near_lower = at(1.0e-7);
    assert_eq!(near_lower.len(), 1, "{near_lower:?}");
    assert!(
        near_lower[0]
            .starts_with("residual parameter SIGMA_ADD has collapsed onto its domain boundary"),
        "{}",
        near_lower[0]
    );
    let near_upper = at(2.0 - 1.0e-7);
    assert_eq!(near_upper.len(), 1, "{near_upper:?}");
    // 1e-6 of the width is 2e-6: a value 3e-6 inside the bound is not on it.
    assert!(at(3.0e-6).is_empty());
    assert!(at(2.0 - 3.0e-6).is_empty());
}

/// The occasion fitter says which covariance or residual blocks its metric found uninformed while
/// it ran, from the counters it keeps: one line per block with a nonzero count, each naming the
/// block, the count and the number of assemblies it is out of.
#[test]
fn the_occasion_fitter_names_each_block_its_metric_found_uninformed() {
    let counts = |expected, empirical, expected_uninformed| BlockMetricAssemblies {
        expected,
        empirical,
        expected_uninformed,
    };
    assert!(uninformed_occasion_block_diagnostics().is_empty());
    // A block that was assembled and never found uninformed is not mentioned.
    OMEGA_METRIC_ASSEMBLIES.with(|c| *c.borrow_mut() = counts(7, 1, 0));
    assert!(uninformed_occasion_block_diagnostics().is_empty());

    OMEGA_METRIC_ASSEMBLIES.with(|c| *c.borrow_mut() = counts(3, 0, 2));
    PI_METRIC_ASSEMBLIES.with(|c| *c.borrow_mut() = counts(1, 0, 4));
    RHO_METRIC_ASSEMBLIES.with(|c| *c.borrow_mut() = counts(0, 0, 1));
    RESIDUAL_METRIC_ASSEMBLIES.with(|c| *c.borrow_mut() = counts(5, 0, 2));
    let lines = uninformed_occasion_block_diagnostics();
    assert_eq!(lines.len(), 4, "{lines:#?}");
    assert!(lines[0].starts_with(
        "the Omega expected-information metric block had a coordinate with negligible information \
         in 2 of 5 metric assemblies"
    ));
    assert!(lines[0].contains("the information the random effects themselves would carry"));
    assert!(lines[1].starts_with(
        "the Pi expected-information metric block had a coordinate with negligible information in \
         4 of 5 metric assemblies"
    ));
    assert!(lines[1].contains("50:50 chi-square mixture"));
    assert!(lines[1].contains("the information the occasion-level effects themselves"));
    assert!(lines[2].starts_with(
        "the Rho expected-information metric block had a coordinate with negligible information \
         in 1 of 1 metric assemblies"
    ));
    assert!(lines[2].contains("the information the period-level effects themselves"));
    assert!(lines[3].starts_with(
        "the residual-error expected-information metric block had a coordinate with negligible \
         information in 2 of 7 metric assemblies"
    ));
    assert!(lines[3].ends_with("only the metric ridge scales it"));
}

/// Issue #275: the eigenvalue routine behind this diagnostic used to stop after 100 Jacobi
/// rotations and return the unconverged diagonal, which overstates the smallest eigenvalue and
/// understates the largest. On a 14-dimensional Omega that hid a condition number of 5e4 behind a
/// ratio under the 1e4 threshold. The matrix is `H D H` for a Householder reflector `H`, so its
/// spectrum is `D` by construction: geometric from 1 down to 2e-5. The 100-dimensional case holds
/// the same statement at ten times the size the defect appeared at.
#[test]
#[allow(clippy::needless_range_loop)]
fn boundary_diagnostics_resolve_the_spectrum_of_a_large_omega() {
    for n in [14usize, 100] {
        let spectrum: Vec<f64> = (0..n)
            .map(|k| math::powf(2e-5_f64, k as f64 / (n - 1) as f64))
            .collect();
        let v: Vec<f64> = (0..n).map(|i| 1.0 + 0.37 * i as f64).collect();
        let vv: f64 = v.iter().map(|x| x * x).sum();
        let reflector = |i: usize, j: usize| f64::from(u8::from(i == j)) - 2.0 * v[i] * v[j] / vv;
        let mut omega = vec![vec![0.0; n]; n];
        for i in 0..n {
            for j in i..n {
                let value: f64 = (0..n)
                    .map(|k| reflector(i, k) * spectrum[k] * reflector(k, j))
                    .sum();
                omega[i][j] = value;
                omega[j][i] = value;
            }
        }

        let mut model = iv_model(TRUTH_CL, TRUTH_V, [[0.05, 0.0], [0.0, 0.05]], 0.1);
        model.omega = omega;
        model.eta_ids = (0..n)
            .map(|i| mantra_types::SemanticId(format!("ETA_{i}")))
            .collect();
        let diagnostics = covariance_boundary_diagnostics(&model).unwrap();
        assert!(
            diagnostics.iter().any(|line| line
                == "Omega is near-singular: eigenvalue ratio 5.000e4 exceeds 1e4 (min 2.000e-5, max 1.000e0)"),
            "n={n}: {diagnostics:#?}"
        );
    }
}

#[test]
fn boundary_diagnostics_flag_a_near_singular_omega() {
    let model = iv_model(TRUTH_CL, TRUTH_V, [[0.05, 0.0499], [0.0499, 0.05]], 1e-8);
    let diagnostics = boundary_diagnostics(&model, &converged_population_evaluation()).unwrap();
    assert!(diagnostics
        .iter()
        .any(|line| line.contains("near-boundary IIV correlation")));
}

/// Issue #278: what the model-only diagnostics say does not depend on the units the model was
/// written in. A residual scale of `1e-8` is a collapsed scale for data of order one and an
/// ordinary one for data of order `1e-7`, and a covariance is as near singular at `2^-60` of its
/// units as at one; a threshold on either number said otherwise.
#[test]
fn boundary_diagnostics_do_not_depend_on_the_units_of_a_variance_or_a_scale() {
    let lines = |scale: f64, sigma: f64| {
        let omega = [
            [0.05 * scale, 0.0499 * scale],
            [0.0499 * scale, 0.05 * scale],
        ];
        boundary_diagnostics(
            &iv_model(TRUTH_CL, TRUTH_V, omega, sigma),
            &converged_population_evaluation(),
        )
        .unwrap()
        .into_iter()
        // The eigenvalues are printed, so compare what was flagged, not the numbers.
        .map(|line| line.split(':').next().unwrap_or_default().to_string())
        .collect::<Vec<_>>()
    };
    let reference = lines(1.0, TRUTH_SIGMA_ADD);
    assert!(!reference.is_empty());
    for exponent in [-60, -20, 20, 60] {
        let scale = 2.0_f64.powi(exponent);
        assert_eq!(
            lines(scale, TRUTH_SIGMA_ADD * scale),
            reference,
            "2^{exponent}"
        );
    }
}

/// Issue #278: an optimizer that steps in no metric has no rule that could find a coordinate
/// uninformed while it runs, so the expected information is read once at the point it reports.
/// Without that the collapsed variance below is reported by the metric-based optimizers only.
#[test]
fn an_optimizer_with_no_metric_reports_a_collapsed_variance_from_the_fitted_point() {
    let model = iv_model(
        TRUTH_CL,
        TRUTH_V,
        [[0.09, 0.0], [0.0, 1e-11]],
        TRUTH_SIGMA_ADD,
    );
    let population = truth_population();
    let config = FitConfig {
        max_iterations: 0,
        ..FitConfig::default()
    };
    let at_the_point = |result: &FitResult| {
        result
            .boundary_diagnostics
            .iter()
            .filter(|line| {
                line.starts_with("at the fitted point 1 of the 3 coordinates of the Omega")
            })
            .count()
    };
    for kind in [OptimizerKind::Bfgs, OptimizerKind::Lbfgs] {
        let result = fit_with_optimizer(
            kind,
            &model,
            &population,
            &RuntimePolicy::default(),
            &config,
        )
        .unwrap();
        assert_eq!(
            at_the_point(&result),
            1,
            "{kind:?}: {:#?}",
            result.boundary_diagnostics
        );
    }
    // Where the data inform every coordinate there is nothing to say.
    let informed = iv_model(TRUTH_CL, TRUTH_V, TRUTH_OMEGA, TRUTH_SIGMA_ADD);
    let result = fit_with_optimizer(
        OptimizerKind::Bfgs,
        &informed,
        &population,
        &RuntimePolicy::default(),
        &config,
    )
    .unwrap();
    assert!(
        !result
            .boundary_diagnostics
            .iter()
            .any(|line| line.contains("negligible information")),
        "{:#?}",
        result.boundary_diagnostics
    );
}

/// The assessment says when it could not be made, and reads each block in its own chart units.
#[test]
fn the_fitted_point_assessment_names_what_it_could_not_read() {
    use crate::chart_units::ChartBlock;
    let model = iv_model(TRUTH_CL, TRUTH_V, TRUTH_OMEGA, TRUTH_SIGMA_ADD);
    let failed = uninformed_blocks_at_the_fitted_point(
        &model,
        Err(MantraError::Numerical("no factor".into())),
    );
    assert_eq!(failed.len(), 1);
    assert!(failed[0].contains("could not be assessed") && failed[0].contains("no factor"));
    let wrong_shape = uninformed_blocks_at_the_fitted_point(
        &model,
        Ok(vec![("Omega", ChartBlock::Omega, vec![vec![1.0]])]),
    );
    assert!(
        wrong_shape[0].contains("could not be assessed"),
        "{wrong_shape:?}"
    );
    let informed = vec![
        vec![4.0, 0.0, 0.0],
        vec![0.0, 3.0, 0.0],
        vec![0.0, 0.0, 5.0],
    ];
    assert!(uninformed_blocks_at_the_fitted_point(
        &model,
        Ok(vec![("Omega", ChartBlock::Omega, informed.clone())])
    )
    .is_empty());
    let mut uninformed = informed;
    uninformed[2][2] = 1e-12;
    let lines = uninformed_blocks_at_the_fitted_point(
        &model,
        Ok(vec![("Omega", ChartBlock::Omega, uninformed)]),
    );
    assert_eq!(lines.len(), 1);
    assert!(lines[0].starts_with("at the fitted point 1 of the 3 coordinates of the Omega"));
}

#[test]
fn boundary_diagnostics_are_silent_for_a_well_conditioned_omega() {
    let model = iv_model(TRUTH_CL, TRUTH_V, TRUTH_OMEGA, TRUTH_SIGMA_ADD);
    let diagnostics = boundary_diagnostics(&model, &converged_population_evaluation()).unwrap();
    assert!(
        diagnostics.is_empty(),
        "expected no boundary diagnostics, got {diagnostics:?}"
    );
}

#[test]
fn boundary_diagnostics_flag_unconverged_conditional_modes() {
    let model = iv_model(TRUTH_CL, TRUTH_V, TRUTH_OMEGA, TRUTH_SIGMA_ADD);
    let mut evaluation = converged_population_evaluation();
    evaluation.failed_subjects = 2;
    let diagnostics = boundary_diagnostics(&model, &evaluation).unwrap();
    assert!(diagnostics
        .iter()
        .any(|line| line.contains("did not converge at the fitted point")));
}

/// Issue #154: an unconverged conditional-mode solve inside an *intermediate* outer-iteration
/// gradient/Hessian evaluation (as opposed to the final reported point, which
/// `boundary_diagnostics_flag_unconverged_conditional_modes` above already covers) must also
/// surface in `FitResult.boundary_diagnostics`, not be silently absorbed into the step
/// direction with no trace. `eta_max_iterations: 1` forces genuine non-convergence throughout
/// the run.
#[test]
fn fit_result_flags_unconverged_closure_subjects_seen_during_optimization() {
    let population = truth_population();
    let initial = perturbed_initial_model();
    let policy = RuntimePolicy {
        eta_optimizer: mantra_model::EtaOptimizerMode::FisherScoring,
        eta_max_iterations: 1,
        ..RuntimePolicy::default()
    };
    let config = FitConfig {
        max_iterations: 3,
        ..FitConfig::default()
    };
    let result = fit_fisher(&initial, &population, &policy, &config).unwrap();
    assert!(
        result.boundary_diagnostics.iter().any(|line| line.contains(
            "unconverged conditional-mode solve during an \
                 intermediate gradient/Hessian evaluation"
        )),
        "expected an intermediate-evaluation unconverged-closure diagnostic, got {:?}",
        result.boundary_diagnostics
    );
}

#[test]
fn fit_result_omits_unconverged_closure_diagnostic_on_a_normal_run() {
    let population = truth_population();
    let initial = perturbed_initial_model();
    let policy = RuntimePolicy {
        eta_optimizer: mantra_model::EtaOptimizerMode::FisherScoring,
        ..RuntimePolicy::default()
    };
    let config = FitConfig {
        max_iterations: 3,
        ..FitConfig::default()
    };
    let result = fit_fisher(&initial, &population, &policy, &config).unwrap();
    assert!(
        !result
            .boundary_diagnostics
            .iter()
            .any(|line| line.contains("intermediate gradient/Hessian evaluation")),
        "did not expect an intermediate-evaluation unconverged-closure diagnostic, got {:?}",
        result.boundary_diagnostics
    );
}

/// Issue #276: the collectors behind the three intermediate-evaluation diagnostics are per
/// thread and outlive a fit. The joint simultaneous fit reads them when it finishes and used not
/// to clear them when it starts, so it reported the subjects of whichever fit ran before it on
/// the same thread.
#[test]
fn a_joint_simultaneous_fit_does_not_report_the_fit_before_it() {
    let ghost = [mantra_types::SubjectId("subject-of-an-earlier-fit".into())];
    record_unconverged_closure_subjects(&ghost);
    record_damped_closure_subjects(&ghost);
    record_failed_closure_subjects(&ghost);
    record_damped_metric_block("Omega", 1.0);
    let result = joint_simultaneous::fit_joint_simultaneous_experimental(
        &perturbed_initial_model(),
        &truth_population(),
        &RuntimePolicy::default(),
        &crate::dispatch::joint_simultaneous_production_config(FitConfig {
            max_iterations: 2,
            ..FitConfig::default()
        }),
    )
    .unwrap();
    for line in &result.fit.boundary_diagnostics {
        assert!(
            !line.contains("subject-of-an-earlier-fit") && !line.contains("required damping"),
            "{line}"
        );
    }
}

/// Issue #143's damped Cholesky fallback (`crates/mantra-model`'s `cholesky_with_damping_floor`,
/// exercised directly by `mantra-model`'s own unit tests) must not spuriously report damping
/// on a normal, well-conditioned run — mirrors the unconverged-closure control test above.
#[test]
fn fit_result_omits_damped_closure_diagnostic_on_a_normal_run() {
    let population = truth_population();
    let initial = perturbed_initial_model();
    let policy = RuntimePolicy {
        eta_optimizer: mantra_model::EtaOptimizerMode::FisherScoring,
        ..RuntimePolicy::default()
    };
    let config = FitConfig {
        max_iterations: 3,
        ..FitConfig::default()
    };
    let result = fit_fisher(&initial, &population, &policy, &config).unwrap();
    assert!(
        !result
            .boundary_diagnostics
            .iter()
            .any(|line| line.contains("required damping to keep the joint eta-Hessian")),
        "did not expect a damped-closure diagnostic on a well-conditioned run, got {:?}",
        result.boundary_diagnostics
    );
}

/// Issue #155's damped Cholesky fallback for `variance_component_information_contribution`
/// (exercised via `omega_expected_information_metric`/`residual_expected_information_metric`,
/// which `fit_fisher`'s and `assemble_metric`'s per-outer-iteration metric assembly both call)
/// must not spuriously report damping on a normal, well-conditioned run — mirrors the
/// closure-level control test above.
#[test]
fn fit_result_omits_damped_metric_diagnostic_on_a_normal_run() {
    let population = truth_population();
    let initial = perturbed_initial_model();
    let policy = RuntimePolicy {
        eta_optimizer: mantra_model::EtaOptimizerMode::FisherScoring,
        ..RuntimePolicy::default()
    };
    let config = FitConfig {
        max_iterations: 3,
        ..FitConfig::default()
    };
    let result = fit_fisher(&initial, &population, &policy, &config).unwrap();
    assert!(
        !result
            .boundary_diagnostics
            .iter()
            .any(|line| line.contains("expected-information metric")),
        "did not expect a damped-metric diagnostic on a well-conditioned run, got {:?}",
        result.boundary_diagnostics
    );
}

#[test]
fn fit_result_flags_failed_closure_subjects_seen_during_optimization() {
    use mantra_model::UnidentifiableEtaPolicy;

    let population = low_fisher_info_population();
    let initial = perturbed_initial_model();
    let policy = RuntimePolicy {
        capture_subject_failures: true,
        retry_captured_subjects: false,
        unidentifiable_eta_policy: UnidentifiableEtaPolicy::StrictError,
        identifiability_threshold: 20.0,
        ..RuntimePolicy::default()
    };
    let config = FitConfig {
        max_iterations: 5,
        ..FitConfig::default()
    };
    let result = fit_fisher(&initial, &population, &policy, &config).unwrap();
    assert!(
        result
            .boundary_diagnostics
            .iter()
            .any(|line| line.contains("failed evaluation entirely")),
        "expected a failed-closure-subject diagnostic, got {:?}",
        result.boundary_diagnostics
    );
}

#[test]
fn fit_result_omits_failed_closure_diagnostic_on_a_normal_run() {
    let population = truth_population();
    let initial = perturbed_initial_model();
    let policy = RuntimePolicy {
        eta_optimizer: mantra_model::EtaOptimizerMode::FisherScoring,
        ..RuntimePolicy::default()
    };
    let config = FitConfig {
        max_iterations: 3,
        ..FitConfig::default()
    };
    let result = fit_fisher(&initial, &population, &policy, &config).unwrap();
    assert!(
        !result
            .boundary_diagnostics
            .iter()
            .any(|line| line.contains("failed evaluation entirely")),
        "did not expect a failed-closure diagnostic on a well-conditioned run, got {:?}",
        result.boundary_diagnostics
    );
}

/// Consumption-gap half of issue #157: `PopulationLaplaceAdjointGradient.failed_subjects` was
/// already computed (issue #154's own scaffolding) but never read by the `ImplicitAdjoint`
/// backend branch of `full_gradient` until now.
#[test]
fn fit_result_flags_failed_closure_subjects_via_implicit_adjoint_backend() {
    use mantra_model::{LaplaceGradientBackend, UnidentifiableEtaPolicy};

    let population = low_fisher_info_population();
    let initial = perturbed_initial_model();
    let policy = RuntimePolicy {
        capture_subject_failures: true,
        retry_captured_subjects: false,
        unidentifiable_eta_policy: UnidentifiableEtaPolicy::StrictError,
        identifiability_threshold: 20.0,
        laplace_gradient_backend: LaplaceGradientBackend::ImplicitAdjoint,
        ..RuntimePolicy::default()
    };
    let config = FitConfig {
        max_iterations: 5,
        ..FitConfig::default()
    };
    let result = fit_fisher(&initial, &population, &policy, &config).unwrap();
    assert!(
        result
            .boundary_diagnostics
            .iter()
            .any(|line| line.contains("failed evaluation entirely")),
        "expected a failed-closure-subject diagnostic via the ImplicitAdjoint backend, got {:?}",
        result.boundary_diagnostics
    );
}

/// Issue #200: `rejection_detail` is additive on the wire (an older trace without it still
/// loads, and an iteration without a failure does not serialize the key) and bounded.
#[test]
fn rejection_detail_is_optional_on_the_wire_and_truncated() {
    let old: FitIteration = serde_json::from_str(
        r#"{"iteration":0,"objective":1.0,"gradient_norm":2.0,"step":0.0,
            "rejection_reason":"candidate-evaluation-error"}"#,
    )
    .unwrap();
    assert_eq!(old.rejection_detail, None);
    assert!(!serde_json::to_string(&old)
        .unwrap()
        .contains("rejection_detail"));

    let long = MantraError::Numerical("x".repeat(1000));
    let detail = rejection_detail(&long);
    assert_eq!(detail.chars().count(), REJECTION_DETAIL_MAX_CHARS + 3);
    assert!(detail.ends_with("..."));
    let multibyte = MantraError::Numerical("é".repeat(1000));
    assert!(rejection_detail(&multibyte).ends_with("..."));
    assert_eq!(
        rejection_detail(&MantraError::Numerical("short".into())),
        "numerical failure: short"
    );
}

/// The occasion-level covariance `Pi` takes Omega's three model-only checks (issue #52 Stage 4):
/// a non-positive eigenvalue, an eigenvalue ratio above `1e4`, a correlation above `0.95`, each
/// named with its kappas, and silence for a well-conditioned block.
#[test]
fn boundary_diagnostics_check_the_occasion_covariance_as_they_check_omega() {
    let compiled = mantra_model::load_model_package(include_bytes!(
        "../../../../fixtures/one_compartment_oral_iov_formulation.model.json"
    ))
    .unwrap()
    .package
    .compile()
    .unwrap();
    let with_pi = |pi: [[f64; 2]; 2]| {
        let mut plan = compiled.clone();
        let block = plan.occasion_block.as_mut().unwrap();
        block.kappa_ids = vec![
            mantra_types::SemanticId("KAPPA_CL".into()),
            mantra_types::SemanticId("KAPPA_V".into()),
        ];
        block.pi = pi.iter().map(|row| row.to_vec()).collect();
        covariance_boundary_diagnostics(&plan)
            .unwrap()
            .into_iter()
            .filter(|line| line.contains("Pi") || line.contains("IOV"))
            .collect::<Vec<_>>()
    };
    assert!(with_pi([[0.04, 0.01], [0.01, 0.09]]).is_empty());
    let correlated = with_pi([[0.04, 0.0396], [0.0396, 0.04]]);
    assert_eq!(
        correlated,
        vec!["near-boundary IOV correlation 0.990 between KAPPA_CL and KAPPA_V".to_string()]
    );
    let near_singular = with_pi([[1.0, 0.0], [0.0, 1e-5]]);
    assert_eq!(
        near_singular,
        vec![
            "Pi is near-singular: eigenvalue ratio 1.000e5 exceeds 1e4 (min 1.000e-5, max 1.000e0)"
                .to_string()
        ]
    );
    let indefinite = with_pi([[0.04, 0.05], [0.05, 0.04]]);
    assert!(
        indefinite[0].starts_with(
            "Pi is at the boundary of the positive-definite cone: minimum eigenvalue -1.000e-2"
        ),
        "{indefinite:?}"
    );
    // Its correlation exceeds one, which is reported too.
    assert!(indefinite[1].starts_with("near-boundary IOV correlation 1.250"));
    // Omega's own non-positive eigenvalue is named the same way.
    let mut plan = compiled.clone();
    let q = plan.eta_dimension();
    plan.omega = (0..q)
        .map(|i| (0..q).map(|j| if i == j { 0.04 } else { 0.05 }).collect())
        .collect();
    let lines = covariance_boundary_diagnostics(&plan).unwrap();
    assert!(
        lines[0].starts_with(
            "Omega is at the boundary of the positive-definite cone: minimum eigenvalue"
        ),
        "{lines:?}"
    );
}

/// On a FREM cell table (issue #302) a failed subject stands for one Laplace block per cell its
/// observed categories allow: one where its category is recorded, every cell where it is missing,
/// and one for a subject the population does not hold. Any other plan counts one per failure.
#[test]
fn a_failed_subject_on_a_cell_table_counts_one_block_per_admissible_cell() {
    let plan = mantra_model::load_model_package(include_bytes!(
        "../../../../fixtures/frem/one_compartment_oral_frem_categorical.model.json"
    ))
    .unwrap()
    .package
    .compile()
    .unwrap();
    let document = mantra_data::load_event_document(include_bytes!(
        "../../../../fixtures/frem/one_compartment_oral_frem_categorical.events.json"
    ))
    .unwrap()
    .document;
    let population = mantra_data::compile_event_document(&document).unwrap();
    let plan =
        mantra_engine::covariates::bind_series_backed_covariates(plan, &population.declarations)
            .unwrap();
    let failure = |subject: &str| mantra_engine::SubjectFailure {
        subject: mantra_types::SubjectId(subject.into()),
        stage: mantra_engine::EvaluationStage::ConditionalModeSearch,
        error_kind: mantra_engine::SubjectErrorKind::NumericalDivergence,
        message: String::new(),
        partial_state: None,
    };
    let count = |plan: &ExecutableModelPlan, names: &[&str]| {
        let failures: Vec<_> = names.iter().map(|name| failure(name)).collect();
        crate::frem_cells::blocks_of_failed_subjects(plan, &population, &failures).unwrap()
    };
    // S02 records RACE B; S03's RACE is missing, so all three cells; S99 is not in the population.
    assert_eq!(count(&plan, &["S02"]), 1);
    assert_eq!(count(&plan, &["S03"]), 3);
    assert_eq!(count(&plan, &["S02", "S03", "S99"]), 5);
    // A plan with no categorical covariate counts its failures.
    let plain = iv_model(TRUTH_CL, TRUTH_V, TRUTH_OMEGA, TRUTH_SIGMA_ADD);
    assert_eq!(count(&plain, &["S02", "S03", "S99"]), 3);
    // A cell table whose mixture went missing is refused by name, never read as one cell.
    let mut broken = plan.clone();
    broken.population_mixture = None;
    let error = crate::frem_cells::cell_parts(&broken, &population)
        .map(|_| ())
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("FREM cell table compiled without its cell mixture"),
        "{error}"
    );
}
