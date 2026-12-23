//! Issue #55: the variational stage's amortized schedule, one encoder for every posterior.
//!
//! The model is linear and Gaussian, so the exact marginal likelihood and the exact conditional
//! distributions are known (`mantra-reference`'s, which share no code with the stage), and the gap
//! of an amortized bound can be split: what the encoder misses, and nothing else.

#![allow(clippy::needless_range_loop)]

#[path = "support/linear_gaussian.rs"]
mod linear_gaussian;
use linear_gaussian::{lmm_data, plan, point_of, LMM_MODEL};

use mantra_data::SegmentedPopulation;
use mantra_fit::variational::{
    AdamSettings, DrawRule, EncoderShape, JointOptimizer, ObservationInput, PosteriorStart,
    AMORTIZED_GAUSSIAN_VARIATIONAL_BOUND,
};
use mantra_fit::{
    fit_variational, Amortization, FitConfig, PopulationObjective, VariationalFitResult,
    VariationalPolicy, VariationalSchedule, VariationalStop,
};
use mantra_model::{ExecutableModelPlan, RuntimePolicy};
use mantra_reference::em::{
    reference_linear_gaussian_em_step, reference_linear_gaussian_posterior,
};
use mantra_reference::marginal_likelihood::reference_gaussian_marginal_loglik;

fn amortization() -> Amortization {
    Amortization {
        encoder: EncoderShape {
            width: 8,
            hidden: 8,
            heads: 2,
            layers: 1,
        },
        observation_input: ObservationInput::TypicalDifference,
        reads_doses: false,
        covariates: Vec::new(),
        initial_sd: 0.3,
        adam: AdamSettings {
            learning_rate: 0.01,
            final_learning_rate: 0.0005,
        },
        batch_subjects: None,
        pretraining_iterations: 20,
        warmup_iterations: 300,
        gap_steps: 40,
        start: None,
    }
}

fn rules(iterations: usize, amortization: Amortization) -> VariationalPolicy {
    VariationalPolicy {
        draws: 8,
        draw_rule: DrawRule::Fresh,
        schedule: VariationalSchedule::Joint {
            optimizer: JointOptimizer::Adam,
        },
        posterior_start: PosteriorStart::Prior,
        iterations,
        evaluation_draws: 400,
        amortization: Some(amortization),
        ..VariationalPolicy::default()
    }
}

fn run(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    rules: VariationalPolicy,
    threads: Option<usize>,
) -> mantra_types::Result<VariationalFitResult> {
    let policy = RuntimePolicy {
        num_threads: threads,
        ..RuntimePolicy::default()
    };
    let config = FitConfig {
        population_objective: PopulationObjective::GaussianVariationalBound,
        variational: Some(rules),
        ..FitConfig::default()
    };
    fit_variational(plan, population, &policy, &config)
}

/// Trained, the shared parameters are near the exact maximum-likelihood estimate, the bound is
/// above the exact marginal value at its own point, and what separates them is the measured gap.
#[test]
fn the_amortized_bound_is_the_exact_marginal_value_and_the_encoder_s_gap() {
    let (reference, population) = lmm_data(20);
    let start = plan(LMM_MODEL);
    let fit = run(&start, &population, rules(1500, amortization()), None).unwrap();
    assert_eq!(fit.objective_name, AMORTIZED_GAUSSIAN_VARIATIONAL_BOUND);
    assert_eq!((fit.stop, fit.converged), (VariationalStop::Budget, false));
    let point = point_of(&serde_json::to_value(&fit.model).unwrap());
    let exact = |point: &mantra_reference::em::LinearGaussianPoint| -> f64 {
        -reference
            .iter()
            .map(|s| {
                let mean: Vec<f64> = s
                    .design
                    .iter()
                    .map(|x| x[0] * point.theta[0] + x[1] * point.theta[1])
                    .collect();
                let variance = vec![point.sigma2; s.y.len()];
                reference_gaussian_marginal_loglik(&s.y, &mean, &variance, &s.design, &point.omega)
            })
            .sum::<f64>()
    };
    let mut best = point_of(&serde_json::to_value(&start.model).unwrap());
    let initial = exact(&best);
    for _ in 0..5000 {
        best = reference_linear_gaussian_em_step(&reference, &best);
    }
    let (at_fit, at_best) = (exact(&point), exact(&best));
    let gap = fit.amortization_gap.as_ref().unwrap();
    let (bound, error) = (
        fit.objective.unwrap(),
        fit.objective_standard_error.unwrap(),
    );
    eprintln!(
        "start {initial:.3} fit {at_fit:.3} best {at_best:.3} bound {bound:.3} +- {error:.3} gap {:.3}",
        gap.total
    );
    assert!(at_fit - at_best < 0.05 * (initial - at_best));
    assert!(gap.failures.is_empty() && gap.subjects.iter().all(|(_, own)| *own > -1e-9));
    // The structured family holds the exact conditional distribution, so nothing but the encoder
    // separates the two values.
    assert!(bound - at_fit > -4.0 * error);
    assert!((bound - at_fit - gap.total).abs() < 4.0 * error + 0.1 * gap.total + 0.1);
    // Each posterior is its own subject's: the means follow the exact ones across subjects.
    let k = 2;
    for i in 0..k {
        let sd = point.omega[i][i].sqrt();
        let worst = reference
            .iter()
            .zip(&fit.posteriors)
            .map(|(s, p)| {
                let exact = reference_linear_gaussian_posterior(s, &point);
                let l00 = point.omega[0][0].sqrt();
                let l10 = point.omega[1][0] / l00;
                let l11 = (point.omega[1][1] - l10 * l10).sqrt();
                let eta = [l00 * p.mean[0], l10 * p.mean[0] + l11 * p.mean[1]];
                (point.theta[i] + eta[i] - exact.0[i]).abs() / sd
            })
            .fold(0.0, f64::max);
        eprintln!("effect {i}: worst mean off by {worst:.3} prior SDs");
        assert!(worst < 0.5);
    }
}

#[test]
fn an_amortized_run_in_batches_is_bitwise_the_same_at_any_thread_count() {
    let (_, population) = lmm_data(10);
    let start = plan(LMM_MODEL);
    let batched = Amortization {
        batch_subjects: Some(4),
        pretraining_iterations: 3,
        gap_steps: 3,
        ..amortization()
    };
    let one = run(&start, &population, rules(12, batched.clone()), Some(1)).unwrap();
    // Three batches an epoch, the last of two subjects, each step one evaluation of its batch.
    let read: Vec<usize> = one
        .iterations
        .iter()
        .filter(|t| !t.pretraining)
        .map(|t| t.subject_evaluations)
        .collect();
    assert_eq!(read[..6], [4, 4, 2, 4, 4, 2]);
    let one = serde_json::to_vec(&one).unwrap();
    for threads in [2, 8] {
        let more = run(
            &start,
            &population,
            rules(12, batched.clone()),
            Some(threads),
        )
        .unwrap();
        assert!(
            serde_json::to_vec(&more).unwrap() == one,
            "{threads} threads"
        );
    }
}

/// The pretraining moves the fixed effects alone: with the random effects at zero, a residual scale
/// it moved would take their variance, and the variances then start where they do not recover.
#[test]
fn the_pretraining_moves_the_fixed_effects_alone() {
    let (_, population) = lmm_data(12);
    let start = plan(LMM_MODEL);
    let before = {
        let read = Amortization {
            gap_steps: 0,
            pretraining_iterations: 0,
            ..amortization()
        };
        let trained = run(&start, &population, rules(1, read), None).unwrap();
        trained.amortized_encoder.unwrap().reference_coordinates
    };
    let trained = run(&start, &population, rules(1, amortization()), None).unwrap();
    let after = trained.amortized_encoder.unwrap().reference_coordinates;
    assert!((0..2).all(|i| after[i] != before[i]));
    assert_eq!(after[2..], before[2..]);
}

/// A trained encoder read with no iterations gives the training run's posteriors, moves no
/// parameter, and gives subjects it never saw theirs.
#[test]
fn a_declared_encoder_is_read_without_moving_anything() {
    let (_, population) = lmm_data(12);
    let mut training = population.clone();
    training.subjects.truncate(9);
    let trained = run(&plan(LMM_MODEL), &training, rules(30, amortization()), None).unwrap();
    let fitted = trained.model.compile().unwrap();
    let read = Amortization {
        pretraining_iterations: 0,
        start: trained.amortized_encoder.clone(),
        ..amortization()
    };
    let read_again = read.clone();
    let result = run(&fitted, &population, rules(0, read), None).unwrap();
    assert_eq!(result.amortized_encoder, trained.amortized_encoder);
    assert!(result.iterations.is_empty());
    for (a, b) in trained.coordinates.iter().zip(&result.coordinates) {
        assert!((a - b).abs() < 1e-12, "{a} against {b}");
    }
    assert_eq!(result.posteriors.len(), 12);
    for (a, b) in trained.posteriors.iter().zip(&result.posteriors) {
        for (x, y) in a.mean.iter().zip(&b.mean) {
            assert!((x - y).abs() < 1e-9, "{x} against {y}");
        }
    }
    assert!(result.posteriors[9].mean != result.posteriors[10].mean);

    // One new subject is enough to read, and too few to fit three Omega coordinates.
    let mut one = population.clone();
    one.subjects.drain(..11);
    let alone = run(&fitted, &one, rules(0, read_again), None).unwrap();
    for (x, y) in alone.posteriors[0]
        .mean
        .iter()
        .zip(&result.posteriors[11].mean)
    {
        assert!((x - y).abs() < 1e-9, "{x} against {y}");
    }
    let error = run(&fitted, &one, rules(5, amortization()), None).unwrap_err();
    assert!(error.to_string().contains("only 1 subjects"), "{error}");
}

#[test]
fn an_amortized_request_that_cannot_run_is_refused_by_name() {
    let (_, population) = lmm_data(6);
    let refused = |change: &dyn Fn(&mut VariationalPolicy), expected: &str| {
        let mut rules = rules(5, amortization());
        change(&mut rules);
        let error = run(&plan(LMM_MODEL), &population, rules, None)
            .unwrap_err()
            .to_string();
        assert!(error.contains(expected), "{error}");
    };
    fn own(rules: &mut VariationalPolicy) -> &mut Amortization {
        rules.amortization.as_mut().unwrap()
    }
    refused(
        &|r| {
            r.draw_rule = DrawRule::Fixed;
            r.schedule = VariationalSchedule::Profiled { posterior_steps: 3 };
        },
        "declare the schedule `joint` with `adam`",
    );
    refused(
        &|r| r.posterior_start = PosteriorStart::Laplace,
        "posterior_start: prior",
    );
    refused(&|r| own(r).encoder.heads = 3, "multiple of heads");
    refused(&|r| own(r).batch_subjects = Some(0), "batch_subjects");
    refused(&|r| own(r).initial_sd = 0.0, "initial_sd");
    refused(
        &|r| own(r).covariates = vec!["WT".into()],
        "no numeric value of `WT`",
    );
    refused(&|r| r.iterations = 0, "at least one");
}

/// Without the warm-up the residual scale takes the slope's variance before the encoder reads it:
/// the run ends far above the optimum, and says which effect it lost.
#[test]
fn a_collapsed_effect_is_named() {
    let (_, population) = lmm_data(20);
    let start = plan(LMM_MODEL);
    let run_with = |warmup_iterations| {
        let request = Amortization {
            warmup_iterations,
            gap_steps: 0,
            ..amortization()
        };
        let mut rules = rules(1000, request);
        rules.seed = 4;
        run(&start, &population, rules, None).unwrap()
    };
    let (without, with) = (run_with(0), run_with(300));
    eprintln!("{:?} {:?}", without.objective, with.objective);
    let names = |fit: &VariationalFitResult| {
        let lines = fit.boundary_diagnostics.iter();
        lines.filter(|d| d.contains("along ETA_B")).count()
    };
    assert!(without.objective.unwrap() > with.objective.unwrap() + 10.0);
    assert_eq!((names(&without), names(&with)), (1, 0));
}
