//! The held-out predictive density (issue #379): on the linear-Gaussian model, whose Laplace term
//! is its exact marginal likelihood, the importance estimate at a point is that marginal and over
//! parameter draws the log of their average; the proposals placed at the exact conditional have
//! constant weights; the report is the same bits at every thread count; failures are named.

#[path = "support/linear_gaussian.rs"]
mod linear_gaussian;
use linear_gaussian::{lmm_data, plan, LMM_MODEL};

use mantra_engine::importance_sampling::ImportanceProposal;
use mantra_fit::geometric_uncertainty::{apply_coordinates_of, coordinates_of};
use mantra_fit::posterior_sampling::{
    held_out_density, HeldOutDensityRequest, HeldOutParameters, HELD_OUT_DENSITY_REQUEST_SCHEMA,
};
use mantra_model::{ExecutableModelPlan, RuntimePolicy};
use mantra_types::math;

fn request(effect_draws: usize) -> HeldOutDensityRequest {
    HeldOutDensityRequest {
        schema_version: HELD_OUT_DENSITY_REQUEST_SCHEMA.into(),
        seed: 379,
        thin: 1,
        effect_draws,
        proposal: ImportanceProposal::StudentT {
            degrees_of_freedom: 4.0,
        },
        proposal_scale: 1.0,
        minimum_effective_sample_size: 50.0,
    }
}

/// Each subject's exact log marginal likelihood at `plan`: minus its Laplace term, exact here.
fn exact(plan: &ExecutableModelPlan, population: &mantra_data::SegmentedPopulation) -> Vec<f64> {
    mantra_engine::evaluate_population(plan, population, &RuntimePolicy::default())
        .unwrap()
        .subjects
        .iter()
        .map(|subject| -subject.laplace_nll)
        .collect()
}

/// Fails under: a prior density in the wrong coordinates, a proposal density in whitened
/// coordinates weighed against draws in the effects', or a missing normalizer.
#[test]
fn at_a_point_it_is_the_exact_marginal_density() {
    let plan = plan(LMM_MODEL);
    let (_, population) = lmm_data(8);
    let report = held_out_density(
        &plan,
        &population,
        &RuntimePolicy::default(),
        HeldOutParameters::Point,
        &request(400),
    )
    .unwrap();
    assert_eq!(report.estimand, "PlugInHeldOutDensity");
    assert_eq!(report.parameter_draws, 1);
    assert!(report.qualified, "{:?}", report.reasons);
    let exact = exact(&plan, &population);
    for (subject, exact) in report.subjects.iter().zip(&exact) {
        assert_eq!(subject.observations, 5);
        assert_eq!(subject.draws, 400);
        // The Student's t proposal is not the conditional's normal: the estimate is within its
        // own standard error's reach of the exact value.
        assert!(
            (subject.log_predictive_density - exact).abs() < 5.0 * subject.standard_error + 1e-9,
            "{}: {} against {exact} +- {}",
            subject.subject.0,
            subject.log_predictive_density,
            subject.standard_error
        );
        assert!(subject.standard_error < 0.05);
    }
    let total: f64 = exact.iter().sum();
    assert!((report.log_predictive_density.unwrap() - total).abs() < 0.2);

    // A normal proposal at the exact conditional: every weight is the marginal itself.
    let normal = HeldOutDensityRequest {
        proposal: ImportanceProposal::Normal,
        ..request(50)
    };
    let report = held_out_density(
        &plan,
        &population,
        &RuntimePolicy::default(),
        HeldOutParameters::Point,
        &normal,
    )
    .unwrap();
    for (subject, exact) in report.subjects.iter().zip(&exact) {
        assert!(
            (subject.log_predictive_density - exact).abs() < 1e-8,
            "{} against {exact}",
            subject.log_predictive_density
        );
        assert!(subject.standard_error < 1e-8);
        assert!((subject.effective_sample_size - 50.0).abs() < 1e-6);
    }
}

/// Fails under: an average of log densities over the draws (not the log of the average), or
/// draws read in the wrong order of coordinates.
#[test]
fn over_draws_it_is_the_log_of_the_average_density() {
    let plan = plan(LMM_MODEL);
    let (_, population) = lmm_data(6);
    let base = coordinates_of(&plan).unwrap();
    let draws: Vec<Vec<f64>> = (0..6)
        .map(|s| {
            base.iter()
                .enumerate()
                .map(|(j, c)| c + 0.25 * math::sin(1.3 * s as f64 + 0.7 * j as f64))
                .collect()
        })
        .collect();
    // Thinned by two: draws 0, 2, 4.
    let thinned = HeldOutDensityRequest {
        thin: 2,
        ..request(600)
    };
    let report = held_out_density(
        &plan,
        &population,
        &RuntimePolicy::default(),
        HeldOutParameters::Draws(&draws),
        &thinned,
    )
    .unwrap();
    assert_eq!(report.estimand, "PosteriorPredictiveHeldOutDensity");
    assert_eq!(report.parameter_draws, 3);
    let per_draw: Vec<Vec<f64>> = [0usize, 2, 4]
        .iter()
        .map(|&s| {
            exact(
                &apply_coordinates_of(&plan, &draws[s]).unwrap(),
                &population,
            )
        })
        .collect();
    let mut gap = 0.0;
    for (i, subject) in report.subjects.iter().enumerate() {
        let terms: Vec<f64> = per_draw.iter().map(|draw| draw[i]).collect();
        let expected = math::log_sum_exp(&terms) - math::ln(3.0);
        let average_of_logs = terms.iter().sum::<f64>() / 3.0;
        assert!(
            (subject.log_predictive_density - expected).abs() < 5.0 * subject.standard_error,
            "{}: {} against {expected} +- {}",
            subject.subject.0,
            subject.log_predictive_density,
            subject.standard_error
        );
        gap += expected - average_of_logs;
        assert_eq!(subject.draws, 1800);
    }
    // Over the subjects the two readings differ by far more than the Monte Carlo error.
    let error = report.monte_carlo_standard_error.unwrap();
    assert!(gap > 5.0 * error, "{gap} against {error}");
    assert!(report
        .notes
        .iter()
        .any(|note| note.contains("autocorrelated")));
}

#[test]
fn the_report_is_the_same_bits_at_every_thread_count() {
    let plan = plan(LMM_MODEL);
    let (_, population) = lmm_data(9);
    let at = |threads: usize| {
        let policy = RuntimePolicy {
            num_threads: Some(threads),
            ..RuntimePolicy::default()
        };
        serde_json::to_string(
            &held_out_density(
                &plan,
                &population,
                &policy,
                HeldOutParameters::Point,
                &request(64),
            )
            .unwrap(),
        )
        .unwrap()
    };
    let one = at(1);
    assert_eq!(one, at(2));
    assert_eq!(one, at(8));
}

#[test]
fn what_it_cannot_read_is_refused_by_name() {
    let plan = plan(LMM_MODEL);
    let (_, population) = lmm_data(3);
    let policy = RuntimePolicy::default();
    let refusal = |parameters: HeldOutParameters, request: &HeldOutDensityRequest| {
        held_out_density(&plan, &population, &policy, parameters, request)
            .unwrap_err()
            .to_string()
    };
    let error = refusal(HeldOutParameters::Draws(&[vec![0.0; 2]]), &request(10));
    assert!(error.contains("not this model's draws"), "{error}");
    let error = refusal(HeldOutParameters::Draws(&[]), &request(10));
    assert!(error.contains("has no draw"), "{error}");
    let error = refusal(HeldOutParameters::Point, &request(0));
    assert!(error.contains("at least one"), "{error}");
    let other = HeldOutDensityRequest {
        schema_version: "mantra.other/v1".into(),
        ..request(10)
    };
    assert!(refusal(HeldOutParameters::Point, &other).contains("schema_version"));
}
