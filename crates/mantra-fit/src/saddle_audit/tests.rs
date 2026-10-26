//! The saddle-audit controller on analytic functions (issue #286): the production controller, a
//! closed-form objective and a small reference minimizer of its own (an eigenvalue-modified
//! Newton step with backtracking), never the population optimizers.

use super::analytic::{identity, Analytic};
use super::controller::{whitened, SaddleProblem};
use super::*;
use crate::episode::{EpisodeEnd, EpisodeStop};
use crate::FitConfig;

fn request(policy: SaddlePolicy, max_resets: Option<usize>) -> SaddleAuditRequest {
    SaddleAuditRequest {
        policy,
        metric: Some(SaddleMetric::UnitReference {
            scales: Default::default(),
        }),
        max_resets,
        ..Default::default()
    }
}

fn config(max_iterations: usize) -> FitConfig {
    FitConfig {
        max_iterations,
        ..FitConfig::default()
    }
}

/// Runs the controller from a converged start at the problem's point (the reference minimizer's
/// first episode stops there at once, as a population optimizer does at a stationary start).
fn audit_from_start(
    problem: &mut Analytic,
    request: &SaddleAuditRequest,
    config: &FitConfig,
) -> (EpisodeEnd, SaddleAuditReport) {
    let first = problem.resume(config.max_iterations).unwrap();
    run_controller(problem, request, config, first).unwrap()
}

// f = x^2 - y^2 + y^4: a strict saddle at the origin, minima (0, +-1/sqrt 2) at -1/4.
fn saddle_f(x: &[f64]) -> f64 {
    x[0] * x[0] - x[1] * x[1] + x[1].powi(4)
}
fn saddle_g(x: &[f64]) -> Vec<f64> {
    vec![2.0 * x[0], -2.0 * x[1] + 4.0 * x[1].powi(3)]
}
fn saddle_h(x: &[f64]) -> Vec<Vec<f64>> {
    vec![vec![2.0, 0.0], vec![0.0, -2.0 + 12.0 * x[1] * x[1]]]
}

/// Whether the controller escaped the strict saddle to one of its minima: the claim the saddle
/// test makes, which a wrong implementation has to fail.
fn escapes_the_strict_saddle(problem: &mut Analytic) -> bool {
    let (end, report) =
        audit_from_start(problem, &request(SaddlePolicy::Escape, None), &config(50));
    end.converged
        && report.resets_accepted == 1
        && report.outcome == SaddleOutcome::NoNegativeCurvatureToTolerance
        && (problem.objective() + 0.25).abs() < 1e-12
        && problem.point[0].abs() < 1e-9
        && (problem.point[1].abs() - 0.5_f64.sqrt()).abs() < 1e-9
}

#[test]
fn an_exactly_stationary_strict_saddle_is_escaped_to_a_minimum() {
    let mut problem = Analytic::new(&[0.0, 0.0], saddle_f, saddle_g, saddle_h);
    let (_, report) = audit_from_start(
        &mut problem,
        &request(SaddlePolicy::Escape, None),
        &config(50),
    );
    let first = &report.audits[0];
    assert_eq!(first.trigger, EpisodeStop::Gradient);
    assert_eq!(first.gradient_metric_norm, Some(0.0));
    assert_eq!(
        first.classification,
        CurvatureClassification::NegativeCurvatureDetected
    );
    let evidence = first.curvature.as_ref().unwrap();
    assert_eq!(evidence.eigenvalues, vec![2.0, -2.0]);
    assert_eq!(evidence.witness_curvature, -2.0);
    // The witness is the y axis; at an exact stationary point both signs are tried.
    assert_eq!(evidence.direction[0].value, 0.0);
    assert_eq!(evidence.direction[1].value.abs(), 1.0);
    assert!(evidence.tied_sign);
    // The first radius: s = +-1 along y, f(0, +-1) = 0, a decrease of zero from f = 0 is
    // refused; a quarter of it is accepted with the first sign.
    assert!(!first.trials[0].accepted && !first.trials[1].accepted);
    assert!(first.trials[2].accepted);
    assert_eq!(first.trials[2].sign, 1);
    assert_eq!(first.trials[2].radius, 0.25);
    let mut problem = Analytic::new(&[0.0, 0.0], saddle_f, saddle_g, saddle_h);
    assert!(escapes_the_strict_saddle(&mut problem));
}

#[test]
fn a_positive_curvature_stand_in_for_the_observed_hessian_fails_the_saddle_test() {
    // A positive-definite metric or quasi-Newton matrix in K's place cannot see the saddle.
    let mut problem = Analytic::new(&[0.0, 0.0], saddle_f, saddle_g, saddle_h);
    problem.hessian_replacement = Some(identity(2));
    assert!(!escapes_the_strict_saddle(&mut problem));
    assert_eq!(problem.point, vec![0.0, 0.0]);
}

#[test]
fn a_minimum_is_not_moved_and_its_audit_is_not_a_minimum_certificate_beyond_tolerance() {
    let mut problem = Analytic::new(
        &[0.0, 0.0],
        |x| x[0] * x[0] + 3.0 * x[1] * x[1],
        |x| vec![2.0 * x[0], 6.0 * x[1]],
        |_| vec![vec![2.0, 0.0], vec![0.0, 6.0]],
    );
    let (end, report) = audit_from_start(
        &mut problem,
        &request(SaddlePolicy::Escape, None),
        &config(50),
    );
    assert!(end.converged);
    assert_eq!(report.resets_attempted, 0);
    assert_eq!(
        report.outcome,
        SaddleOutcome::NoNegativeCurvatureToTolerance
    );
    assert_eq!(problem.trials, 0);
}

#[test]
fn a_null_direction_is_reported_near_flat() {
    let mut problem = Analytic::new(
        &[0.0, 0.0],
        |x| x[0] * x[0],
        |x| vec![2.0 * x[0], 0.0],
        |_| vec![vec![2.0, 0.0], vec![0.0, 0.0]],
    );
    let (_, report) = audit_from_start(
        &mut problem,
        &request(SaddlePolicy::Escape, None),
        &config(50),
    );
    assert_eq!(report.outcome, SaddleOutcome::NearFlat);
    assert_eq!(report.resets_attempted, 0);
}

#[test]
fn a_higher_order_saddle_gets_no_minimum_certificate() {
    // f = x^2 - y^4 + y^6 at the origin: a second-order test sees a null, not the saddle.
    let mut problem = Analytic::new(
        &[0.0, 0.0],
        |x| x[0] * x[0] - x[1].powi(4) + x[1].powi(6),
        |x| vec![2.0 * x[0], -4.0 * x[1].powi(3) + 6.0 * x[1].powi(5)],
        |x| {
            vec![
                vec![2.0, 0.0],
                vec![0.0, -12.0 * x[1] * x[1] + 30.0 * x[1].powi(4)],
            ]
        },
    );
    let (_, report) = audit_from_start(
        &mut problem,
        &request(SaddlePolicy::Escape, None),
        &config(50),
    );
    assert_eq!(report.outcome, SaddleOutcome::NearFlat);
    assert_ne!(
        report.outcome,
        SaddleOutcome::NoNegativeCurvatureToTolerance
    );
}

// f = sum_i (-a_i y_i^2 + y_i^4), a = (1, 2, 3): every escape along one axis leaves the others
// exactly stationary, so reaching the minimum takes three resets.
fn chain_f(x: &[f64]) -> f64 {
    x.iter()
        .enumerate()
        .map(|(i, y)| -((i + 1) as f64) * y * y + y.powi(4))
        .sum()
}
fn chain_g(x: &[f64]) -> Vec<f64> {
    x.iter()
        .enumerate()
        .map(|(i, y)| -2.0 * ((i + 1) as f64) * y + 4.0 * y.powi(3))
        .collect()
}
fn chain_h(x: &[f64]) -> Vec<Vec<f64>> {
    let n = x.len();
    let mut h = vec![vec![0.0; n]; n];
    for i in 0..n {
        h[i][i] = -2.0 * ((i + 1) as f64) + 12.0 * x[i] * x[i];
    }
    h
}
const CHAIN_MINIMUM: f64 = -(1.0 + 4.0 + 9.0) / 4.0;

#[test]
fn repeated_resets_reach_the_minimum_one_axis_at_a_time() {
    let mut problem = Analytic::new(&[0.0; 3], chain_f, chain_g, chain_h);
    let (end, report) = audit_from_start(
        &mut problem,
        &request(SaddlePolicy::Escape, Some(3)),
        &config(200),
    );
    assert!(end.converged);
    assert_eq!(report.resets_attempted, 3);
    assert_eq!(report.resets_accepted, 3);
    assert_eq!(report.audits.len(), 4);
    // The most negative curvature first: -6, then -4, then -2.
    let smallest: Vec<f64> = report.audits[..3]
        .iter()
        .map(|audit| {
            *audit
                .curvature
                .as_ref()
                .unwrap()
                .eigenvalues
                .last()
                .unwrap()
        })
        .collect();
    assert_eq!(smallest, vec![-6.0, -4.0, -2.0]);
    assert_eq!(
        report.outcome,
        SaddleOutcome::NoNegativeCurvatureToTolerance
    );
    assert!((problem.objective() - CHAIN_MINIMUM).abs() < 1e-12);
    // Every episode shares one budget: the resumed episodes start where the last one stopped.
    for pair in report.audits.windows(2) {
        let resumed = pair[0].resumed.as_ref().unwrap();
        assert_eq!(
            pair[1].anchor_iteration,
            resumed.first_iteration + resumed.iterations
        );
    }
}

#[test]
fn a_reset_budget_is_never_renewed() {
    for (max_resets, accepted) in [(0, 0), (1, 1), (2, 2)] {
        let mut problem = Analytic::new(&[0.0; 3], chain_f, chain_g, chain_h);
        let (_, report) = audit_from_start(
            &mut problem,
            &request(SaddlePolicy::Escape, Some(max_resets)),
            &config(200),
        );
        assert_eq!(report.resets_attempted, max_resets);
        assert_eq!(report.resets_accepted, accepted);
        assert_eq!(report.outcome, SaddleOutcome::NegativeCurvatureRemains);
    }
}

#[test]
fn the_iteration_budget_spans_every_episode() {
    let mut problem = Analytic::new(&[0.0; 3], chain_f, chain_g, chain_h);
    // One iteration for the start, the rest for the first resumed episode, which runs out.
    let (end, report) = audit_from_start(
        &mut problem,
        &request(SaddlePolicy::Escape, Some(3)),
        &config(3),
    );
    assert!(!end.converged);
    assert_eq!(report.final_stop, EpisodeStop::Budget);
    assert_eq!(problem.iterations, 3);
    assert_eq!(report.resets_accepted, 1);
    assert_eq!(report.outcome, SaddleOutcome::NotAudited);
}

#[test]
fn an_audit_never_moves_the_point() {
    let mut problem = Analytic::new(&[0.0, 0.0], saddle_f, saddle_g, saddle_h);
    let (end, report) = audit_from_start(
        &mut problem,
        &request(SaddlePolicy::Audit, None),
        &config(50),
    );
    assert!(end.converged);
    assert_eq!(report.outcome, SaddleOutcome::NegativeCurvatureRemains);
    assert_eq!(problem.point, vec![0.0, 0.0]);
    assert_eq!(problem.trials, 0);
}

#[test]
fn a_gradient_orthogonal_to_the_negative_direction_tries_both_signs() {
    // Stationary to a loose gate at (0.01, 0): g = (0.02, 0) is orthogonal to the y axis.
    let mut problem = Analytic::new(&[0.01, 0.0], saddle_f, saddle_g, saddle_h);
    let request = SaddleAuditRequest {
        gradient_tolerance: Some(1.0),
        ..request(SaddlePolicy::Escape, None)
    };
    let first = EpisodeEnd::new(true, None, EpisodeStop::Plateau);
    let (_, report) = run_controller(&mut problem, &request, &config(50), first).unwrap();
    let audit = &report.audits[0];
    assert!(audit.stationary);
    assert!(audit.curvature.as_ref().unwrap().tied_sign);
    assert_eq!(audit.trials[0].sign, 1);
    assert_eq!(audit.trials[1].sign, -1);
}

#[test]
fn outside_the_stationarity_gate_negative_curvature_is_reported_not_escaped() {
    let mut problem = Analytic::new(&[0.01, 0.0], saddle_f, saddle_g, saddle_h);
    let request = SaddleAuditRequest {
        gradient_tolerance: Some(1e-3),
        ..request(SaddlePolicy::Escape, None)
    };
    let first = EpisodeEnd::new(true, None, EpisodeStop::Plateau);
    let (_, report) = run_controller(&mut problem, &request, &config(50), first).unwrap();
    assert_eq!(report.outcome, SaddleOutcome::NotStationary);
    assert_eq!(
        report.audits[0].classification,
        CurvatureClassification::NegativeCurvatureDetected
    );
    assert_eq!(report.resets_attempted, 0);
    assert_eq!(problem.point, vec![0.01, 0.0]);
}

// f = -r^2 + r^4, r^2 = y1^2 + y2^2: the negative eigenvalue -2 is repeated at the origin.
fn ring_f(x: &[f64]) -> f64 {
    let r2 = x[0] * x[0] + x[1] * x[1];
    -r2 + r2 * r2
}
fn ring_g(x: &[f64]) -> Vec<f64> {
    let r2 = x[0] * x[0] + x[1] * x[1];
    vec![x[0] * (-2.0 + 4.0 * r2), x[1] * (-2.0 + 4.0 * r2)]
}
fn ring_h(x: &[f64]) -> Vec<Vec<f64>> {
    let r2 = x[0] * x[0] + x[1] * x[1];
    let d = -2.0 + 4.0 * r2;
    vec![
        vec![d + 8.0 * x[0] * x[0], 8.0 * x[0] * x[1]],
        vec![8.0 * x[0] * x[1], d + 8.0 * x[1] * x[1]],
    ]
}

#[test]
fn a_repeated_eigenvalue_gives_a_deterministic_direction() {
    let run = || {
        let mut problem = Analytic::new(&[0.0, 0.0], ring_f, ring_g, ring_h);
        let (_, report) = audit_from_start(
            &mut problem,
            &request(SaddlePolicy::Escape, None),
            &config(50),
        );
        (report, problem.point)
    };
    let (first, point) = run();
    let (second, again) = run();
    assert_eq!(first, second);
    assert_eq!(point, again);
    let evidence = first.audits[0].curvature.as_ref().unwrap();
    assert_eq!(evidence.cluster_size, 2);
    assert_eq!(first.resets_accepted, 1);
}

#[test]
fn within_a_cluster_the_descent_direction_is_followed() {
    // Near enough the origin that the two eigenvalues are within the allowance of each other,
    // the gradient points out along (1, 2); the witness follows its descent.
    let mut problem = Analytic::new(&[1e-8, 2e-8], ring_f, ring_g, ring_h);
    let request = SaddleAuditRequest {
        gradient_tolerance: Some(1.0),
        ..request(SaddlePolicy::Audit, None)
    };
    let first = EpisodeEnd::new(true, None, EpisodeStop::Gradient);
    let (_, report) = run_controller(&mut problem, &request, &config(50), first).unwrap();
    let evidence = report.audits[0].curvature.as_ref().unwrap();
    assert_eq!(evidence.cluster_size, 2);
    let g = ring_g(&[1e-8, 2e-8]);
    let v: Vec<f64> = evidence.direction.iter().map(|c| c.value).collect();
    let cosine = -(v[0] * g[0] + v[1] * g[1])
        / ((v[0] * v[0] + v[1] * v[1]).sqrt() * (g[0] * g[0] + g[1] * g[1]).sqrt());
    assert!((cosine - 1.0).abs() < 1e-9, "cosine {cosine}");
}

#[test]
fn a_nonidentity_metric_gives_the_generalized_eigenpair() {
    // K v = lambda G v, v' G v = 1 for G = [[4, 1], [1, 2]], K = [[1, 3], [3, -2]].
    let g = vec![vec![4.0, 1.0], vec![1.0, 2.0]];
    let k = vec![vec![1.0, 3.0], vec![3.0, -2.0]];
    let lower = mantra_model::cholesky(&g).unwrap();
    let a = whitened(&lower, &k).unwrap();
    let values = mantra_manifolds::symmetric_eigen(&a).unwrap().values;
    // det(K - lambda G) = (1 - 4 lambda)(-2 - 2 lambda) - (3 - lambda)^2
    //                   = 7 lambda^2 + 12 lambda - 11 = 0.
    let discriminant = (144.0_f64 + 4.0 * 7.0 * 11.0).sqrt();
    let expected = [(-12.0 + discriminant) / 14.0, (-12.0 - discriminant) / 14.0];
    for (value, expected) in values.iter().zip(expected) {
        assert!((value - expected).abs() < 1e-12, "{value} vs {expected}");
    }
    // And through the controller: the witness v satisfies v' G v = 1 and v' K v = lambda_min.
    let mut problem = Analytic::new(
        &[0.0, 0.0],
        |x| 0.5 * (x[0] * x[0] + 6.0 * x[0] * x[1] - 2.0 * x[1] * x[1]),
        |x| vec![x[0] + 3.0 * x[1], 3.0 * x[0] - 2.0 * x[1]],
        |_| vec![vec![1.0, 3.0], vec![3.0, -2.0]],
    );
    problem.metric = g.clone();
    let (_, report) = audit_from_start(
        &mut problem,
        &request(SaddlePolicy::Audit, None),
        &config(50),
    );
    let evidence = report.audits[0].curvature.as_ref().unwrap();
    let v: Vec<f64> = evidence.direction.iter().map(|c| c.value).collect();
    let quadratic = |m: &[Vec<f64>]| {
        (0..2)
            .map(|i| (0..2).map(|j| v[i] * m[i][j] * v[j]).sum::<f64>())
            .sum::<f64>()
    };
    assert!((quadratic(&g) - 1.0).abs() < 1e-12);
    assert!((quadratic(&k) - expected[1]).abs() < 1e-12);
}

#[test]
fn a_request_is_validated_by_name() {
    // An undeclared metric is the unit-reference one (issue #286, second decision gate).
    let undeclared_metric = SaddleAuditRequest {
        policy: SaddlePolicy::Escape,
        ..Default::default()
    };
    assert!(undeclared_metric.validate().is_ok());
    assert_eq!(
        undeclared_metric.resolved(&FitConfig::default()).metric,
        SaddleMetric::UnitReference {
            scales: Default::default()
        }
    );
    let audit_with_resets = SaddleAuditRequest {
        max_resets: Some(2),
        ..request(SaddlePolicy::Audit, None)
    };
    assert!(audit_with_resets
        .validate()
        .unwrap_err()
        .to_string()
        .contains("max_resets has no effect under policy audit"));
    let off_with_settings = SaddleAuditRequest {
        max_trials: Some(3),
        ..Default::default()
    };
    assert!(off_with_settings.validate().is_err());
    assert!(SaddleAuditRequest::default().validate().is_ok());
    assert_eq!(SaddleAuditRequest::default().recorded(), None);
    assert_eq!(
        serde_json::to_string(&FitConfig::default()).unwrap(),
        serde_json::to_string(&FitConfig {
            saddle_audit: SaddleAuditRequest::default(),
            ..FitConfig::default()
        })
        .unwrap()
    );
    assert!(!serde_json::to_string(&FitConfig::default())
        .unwrap()
        .contains("saddle"));
}

fn plan(path: &str) -> mantra_model::ExecutableModelPlan {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    mantra_model::load_model_package(&std::fs::read(root.join(path)).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn escape_config(metric: SaddleMetric) -> FitConfig {
    FitConfig {
        saddle_audit: SaddleAuditRequest {
            policy: SaddlePolicy::Escape,
            metric: Some(metric),
            ..Default::default()
        },
        ..FitConfig::default()
    }
}

fn unit_reference(scales: &[(&str, f64)]) -> SaddleMetric {
    SaddleMetric::UnitReference {
        scales: scales
            .iter()
            .map(|(name, value)| (name.to_string(), *value))
            .collect(),
    }
}

#[test]
fn plans_the_audit_does_not_cover_are_refused_by_name() {
    let mixture = plan("validation/population_mixture/fixtures/two_class_recovery.model.json");
    let error = require_supported(&mixture, &escape_config(unit_reference(&[]))).unwrap_err();
    assert!(error.to_string().contains("population_mixture"), "{error}");

    let frem = plan("fixtures/frem/one_compartment_oral_frem.model.json");
    let error = require_supported(&frem, &escape_config(unit_reference(&[]))).unwrap_err();
    assert!(error.to_string().contains("FREM"), "{error}");

    let oral = plan("fixtures/one_compartment_oral.model.json");
    let agq = FitConfig {
        marginal_approximation: mantra_model::MarginalApproximation::from_nodes(3).unwrap(),
        ..escape_config(unit_reference(&[]))
    };
    let error = require_supported(&oral, &agq).unwrap_err();
    assert!(
        error.to_string().contains("AdaptiveGaussHermiteContinuous"),
        "{error}"
    );
    assert!(require_supported(&oral, &escape_config(SaddleMetric::Information)).is_ok());

    let hidden_markov =
        plan("validation/hidden_markov_likelihoods/fixtures/seizure_chain.model.json");
    let error =
        require_supported(&hidden_markov, &escape_config(SaddleMetric::Information)).unwrap_err();
    assert!(error.to_string().contains("Monte Carlo"), "{error}");
}

#[test]
fn a_unit_reference_metric_needs_a_scale_where_the_chart_has_none() {
    // ETA_CL_G is real-domain (identity chart), ETA_CL_H nonnegative (square chart).
    let model = plan("fixtures/one_compartment_oral_tukey_gh.model.json");
    let error = require_supported(&model, &escape_config(unit_reference(&[]))).unwrap_err();
    assert!(error.to_string().contains("ETA_CL_G"), "{error}");
    let error = require_supported(&model, &escape_config(unit_reference(&[("ETA_CL_G", 0.1)])))
        .unwrap_err();
    assert!(error.to_string().contains("ETA_CL_H"), "{error}");
    let both = escape_config(unit_reference(&[("ETA_CL_G", 0.1), ("ETA_CL_H", 0.2)]));
    assert!(require_supported(&model, &both).is_ok());
    // A coordinate with a unit of its own takes none, and an unknown name is refused.
    let error = require_supported(
        &model,
        &escape_config(unit_reference(&[
            ("ETA_CL_G", 0.1),
            ("ETA_CL_H", 0.2),
            ("CL", 2.0),
        ])),
    )
    .unwrap_err();
    assert!(error.to_string().contains("has a unit"), "{error}");
    let error = require_supported(
        &model,
        &escape_config(unit_reference(&[
            ("ETA_CL_G", 0.1),
            ("ETA_CL_H", 0.2),
            ("NOPE", 2.0),
        ])),
    )
    .unwrap_err();
    assert!(error.to_string().contains("NOPE"), "{error}");
    let scales = super::population::unit_reference_scales(
        &model,
        &[("ETA_CL_G".to_string(), 0.1), ("ETA_CL_H".to_string(), 0.2)]
            .into_iter()
            .collect(),
    )
    .unwrap();
    let declared: Vec<(&str, f64)> = scales
        .iter()
        .filter(|coordinate| coordinate.source == "declared")
        .map(|coordinate| (coordinate.coordinate.as_str(), coordinate.scale))
        .collect();
    assert_eq!(declared.len(), 2);
    assert!(declared.iter().any(|(_, scale)| *scale == 0.1));
}
