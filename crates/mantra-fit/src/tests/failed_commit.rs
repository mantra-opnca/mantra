//! Issue #270: a candidate the trust region would accept, at which the gradient, Hessian or metric
//! cannot be computed, is a rejected step. The fit stays at the point it had, with the caches it
//! had there, and goes on with a smaller radius.

use super::stopping_policy::Toy;
use super::support::*;
use crate::intrinsic_hessian::IntrinsicProblem;
use crate::occasion_fit::{OccasionFitConfig, OccasionInnerTreatment, OccasionProblem};
use crate::rtr::RtrProblem;
use crate::run_context::FitRunContext;
use crate::trust_region::refresh_fault::{self, Stage};
use crate::trust_region::{run_trust_region, CommitProbe, TrustRegionProblem};
use crate::*;
use mantra_engine::solve_cholesky;
use mantra_information::LogdetGradientCandidate;
use mantra_model::{EtaPredictorMode, RtrCurvature, RuntimePolicy};

/// The loop alone, on `f(x) = x^2 / 2` from `x = 50` with an exact model: the first candidate has
/// agreement ratio one and would double the radius.
#[test]
fn the_loop_rejects_a_step_it_cannot_adopt_and_shrinks_the_radius() {
    let config = FitConfig {
        max_iterations: 100,
        gradient_tolerance: 1e-10,
        ..FitConfig::default()
    };
    let mut clean = Toy::new(1.0, 1.0, 50.0);
    assert!(run_trust_region(&mut clean, &config).unwrap().converged);
    assert_eq!(clean.trace[0].rejection_reason, None);
    assert_eq!(
        clean.trace[1].trust_region_radius,
        Some(2.0 * clean.trace[0].trust_region_radius.unwrap())
    );

    let mut toy = Toy::new(1.0, 1.0, 50.0);
    toy.failing_commits = 2;
    assert!(run_trust_region(&mut toy, &config).unwrap().converged);
    for failed in 0..2 {
        let entry = &toy.trace[failed];
        assert_eq!(
            entry.rejection_reason,
            Some(IterationRejectionReason::CandidateDerivativeError)
        );
        assert_eq!(
            entry.rejection_detail.as_deref(),
            Some("numerical failure: toy refresh failure")
        );
        assert_eq!((entry.step, entry.objective), (0.0, toy.value(50.0)));
        assert_eq!(
            toy.trace[failed + 1].trust_region_radius,
            Some(0.25 * entry.trust_region_radius.unwrap())
        );
    }
    assert_eq!(toy.trace[2].rejection_reason, None);
    assert!(toy.point[0].abs() < 1e-9, "{}", toy.point[0]);
}

fn shown<P: TrustRegionProblem>(problem: &P) -> String {
    let dimension = problem.point().len();
    let hessian = problem.hessian();
    let columns: Vec<Vec<f64>> = (0..dimension)
        .map(|i| {
            let mut unit = vec![0.0; dimension];
            unit[i] = 1.0;
            hessian.apply(&unit).unwrap()
        })
        .collect();
    format!(
        "{:?}",
        (
            problem.point(),
            problem.objective(),
            problem.gradient(),
            problem.metric(),
            problem.metric_factor(),
            columns,
        )
    )
}

pub(super) fn state<P: CommitProbe>(problem: &P) -> (String, String) {
    (shown(problem), problem.hidden_state())
}

/// The point a fraction of the natural-gradient step away from the problem's own.
fn toward_the_optimum<P: TrustRegionProblem>(problem: &P, fraction: f64) -> Vec<f64> {
    let direction = solve_cholesky(problem.metric_factor(), problem.gradient()).unwrap();
    problem
        .point()
        .iter()
        .zip(&direction)
        .map(|(x, d)| x - fraction * d)
        .collect()
}

/// A commit that fails after `stage` leaves everything as a problem that never saw the candidate
/// has it, and the next trial and the next accepted point are that problem's, bit for bit.
pub(super) fn a_failed_commit_changes_nothing<P: CommitProbe>(start: impl Fn() -> P, stage: Stage) {
    let mut failed = start();
    let mut control = start();
    let at_start = state(&control);
    assert_eq!(state(&failed), at_start);
    let first = toward_the_optimum(&control, 0.3);
    let second = toward_the_optimum(&control, 0.2);

    let candidate = failed.evaluate(first.clone()).unwrap();
    refresh_fault::arm(stage);
    let error = failed.commit(candidate, 0).unwrap_err().to_string();
    assert!(
        !refresh_fault::armed(),
        "the commit never reached {stage:?}"
    );
    assert!(error.contains("injected refresh fault"), "{error}");
    assert_eq!(state(&failed), at_start, "{stage:?}");

    let (after_failure, untouched) = (
        failed.evaluate(second.clone()).unwrap(),
        control.evaluate(second).unwrap(),
    );
    assert_eq!(P::trial(&after_failure), P::trial(&untouched), "{stage:?}");
    failed.commit(after_failure, 1).unwrap();
    control.commit(untouched, 1).unwrap();
    assert_eq!(state(&failed), state(&control), "{stage:?}");

    // What the comparison can see: a commit that succeeds changes both halves of the state, and
    // the first candidate, adopted, leads the second trial somewhere else.
    let mut adopted = start();
    let candidate = adopted.evaluate(first).unwrap();
    adopted.commit(candidate, 0).unwrap();
    let moved = state(&adopted);
    assert!(moved.0 != at_start.0 && moved.1 != at_start.1);
}

/// The whole loop on a real problem: the first candidate it would accept cannot be adopted, and
/// the fit goes on from the start point to the optimum the undisturbed fit reaches.
fn a_fit_goes_on_past_a_failed_commit<P: CommitProbe>(start: impl Fn() -> P, config: &FitConfig) {
    let mut clean = start();
    let start_objective = clean.objective();
    assert!(run_trust_region(&mut clean, config).unwrap().converged);
    let first_accept = clean
        .trace()
        .iter()
        .position(|entry| entry.rejection_reason.is_none())
        .unwrap();

    let mut faulted = start();
    refresh_fault::arm(Stage::Metric);
    assert!(run_trust_region(&mut faulted, config).unwrap().converged);
    assert!(!refresh_fault::armed());
    let trace = faulted.trace();
    let entry = &trace[first_accept];
    assert_eq!(
        entry.rejection_reason,
        Some(IterationRejectionReason::CandidateDerivativeError)
    );
    assert!(entry
        .rejection_detail
        .as_deref()
        .unwrap()
        .contains("injected refresh fault"));
    assert_eq!((entry.step, entry.objective), (0.0, start_objective));
    assert_eq!(
        trace[first_accept + 1].trust_region_radius,
        Some(0.25 * entry.trust_region_radius.unwrap())
    );
    assert!(
        (faulted.objective() - clean.objective()).abs() < 1e-6,
        "{} vs {}",
        faulted.objective(),
        clean.objective()
    );
}

#[test]
fn a_failed_commit_leaves_the_default_fit_at_its_point() {
    let population = truth_population();
    let initial = perturbed_initial_model();
    let config = FitConfig {
        max_iterations: 60,
        ..FitConfig::default()
    };
    // The predictor writes mode sensitivities into the cache during the derivative pass, and the
    // adaptive curvature keeps a monitor and a private policy: each is one more thing to put back.
    for policy in [
        RuntimePolicy::default(),
        RuntimePolicy {
            eta_predictor: EtaPredictorMode::AcceptedStep,
            ..RuntimePolicy::default()
        },
        RuntimePolicy {
            rtr_curvature: RtrCurvature::Adaptive,
            ..RuntimePolicy::default()
        },
    ] {
        let start = || RtrProblem::for_fit(&initial, &population, &policy, &config, false).unwrap();
        for stage in [Stage::Derivatives, Stage::Metric] {
            a_failed_commit_changes_nothing(start, stage);
        }
        a_fit_goes_on_past_a_failed_commit(start, &config);
    }
}

/// A population mixture with the predictor on: the derivative pass records each class's mode
/// sensitivities in the per-class cache.
#[test]
fn a_failed_commit_leaves_a_mixture_fit_at_its_point() {
    use crate::rtr::tests::{
        mixture_recovery_fixture, mixture_truth_population, MIXTURE_TRUTH_CL_FAST,
        MIXTURE_TRUTH_CL_SLOW,
    };
    let initial = mixture_recovery_fixture(
        0.8 * MIXTURE_TRUTH_CL_SLOW,
        1.2 * MIXTURE_TRUTH_CL_FAST,
        mantra_model::MixtureWeights::Fixed {
            values: vec![0.5, 0.5],
        },
    );
    let population = mixture_truth_population();
    let policy = RuntimePolicy {
        eta_predictor: EtaPredictorMode::AcceptedStep,
        ..RuntimePolicy::default()
    };
    let config = FitConfig::default();
    let start = || RtrProblem::for_fit(&initial, &population, &policy, &config, false).unwrap();
    for stage in [Stage::Derivatives, Stage::Metric] {
        a_failed_commit_changes_nothing(start, stage);
    }
}

#[test]
fn a_failed_commit_leaves_the_intrinsic_hessian_fit_at_its_point() {
    let population = truth_population();
    let initial = perturbed_initial_model();
    let policy = RuntimePolicy::default();
    let config = FitConfig {
        max_iterations: 60,
        ..FitConfig::default()
    };
    let start = || {
        IntrinsicProblem::start(
            FitRunContext::start(&initial, &population, &policy, &config).unwrap(),
        )
        .unwrap()
    };
    for stage in [Stage::Derivatives, Stage::Metric] {
        a_failed_commit_changes_nothing(start, stage);
    }
}

#[test]
fn a_failed_commit_leaves_the_occasion_fit_at_its_point() {
    let initial = mantra_model::load_model_package(include_bytes!(
        "../../../../validation/iov_lumped_eta/fixtures/initial_occasion.model.json"
    ))
    .unwrap()
    .package
    .compile()
    .unwrap();
    let population = mantra_data::compile_event_document(
        &mantra_data::load_event_document(include_bytes!(
            "../../../../validation/iov_lumped_eta/fixtures/population.events.json"
        ))
        .unwrap()
        .document,
    )
    .unwrap();
    let policy = RuntimePolicy::default();
    for inner in [
        OccasionInnerTreatment::WarmStart,
        OccasionInnerTreatment::WarmStartWithPredictor,
    ] {
        let config = OccasionFitConfig {
            fit: FitConfig::default(),
            inner,
            logdet_gradient: LogdetGradientCandidate::LinearizedModeCentralFiniteDifference {
                step: 1e-4,
            },
            metric_density: Default::default(),
        };
        let start = || OccasionProblem::for_fit(&initial, &population, &policy, &config).unwrap();
        for stage in [Stage::Derivatives, Stage::Metric] {
            a_failed_commit_changes_nothing(start, stage);
        }
    }
}

/// Issue #314: a structured line search whose accepted point cannot be adopted (its metric fails
/// there) ends at the point it had, with the reason in the trace and the problem as it was.
#[test]
fn a_failed_commit_ends_a_structured_line_search_at_the_point_it_had() {
    use crate::structured_line_search::run_structured_line_search;
    use crate::trust_region::ProblemMetric;
    let initial = mantra_model::load_model_package(include_bytes!(
        "../../../../validation/iov_lumped_eta/fixtures/initial_occasion.model.json"
    ))
    .unwrap()
    .package
    .compile()
    .unwrap();
    let population = mantra_data::compile_event_document(
        &mantra_data::load_event_document(include_bytes!(
            "../../../../validation/iov_lumped_eta/fixtures/population.events.json"
        ))
        .unwrap()
        .document,
    )
    .unwrap();
    let policy = RuntimePolicy::default();
    let config = OccasionFitConfig {
        fit: FitConfig::default(),
        inner: OccasionInnerTreatment::WarmStartWithPredictor,
        logdet_gradient: LogdetGradientCandidate::LinearizedModeCentralFiniteDifference {
            step: 1e-4,
        },
        metric_density: Default::default(),
    };
    let start = || {
        OccasionProblem::for_fit_with(
            &initial,
            &population,
            &policy,
            &config,
            ProblemMetric::ExpectedInformation,
        )
        .unwrap()
    };
    let at_start = state(&start());
    let mut faulted = start();
    let start_objective = faulted.objective();
    refresh_fault::arm(Stage::Metric);
    let outcome =
        run_structured_line_search(&mut faulted, &config.fit, OptimizerKind::NaturalGradient)
            .unwrap();
    assert!(!refresh_fault::armed(), "the line search never committed");
    assert!(!outcome.converged);
    assert_eq!(
        outcome.stop,
        crate::episode::EpisodeStop::StoppedAtAcceptedPoint
    );
    let entry = faulted.trace().last().unwrap();
    assert_eq!(
        entry.rejection_reason,
        Some(IterationRejectionReason::CandidateDerivativeError)
    );
    assert!(entry
        .rejection_detail
        .as_deref()
        .unwrap()
        .contains("injected refresh fault"));
    assert_eq!((entry.step, entry.objective), (0.0, start_objective));
    assert_eq!(state(&faulted).0, at_start.0);
    assert_eq!(state(&faulted).1, at_start.1);
}
