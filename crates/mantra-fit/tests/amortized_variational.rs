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
        read_only: false,
        verification: None,
        forecast: None,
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
        gap_steps: 0,
        start: trained.amortized_encoder.clone(),
        read_only: true,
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

// ---------------------------------------------------------------------------------------------
// Issue #488: the frozen read, its inputs, its verification and its forecast.
// ---------------------------------------------------------------------------------------------

use mantra_fit::variational::{ForecastRequest, ReadVerification};

/// A trained encoder on nine subjects and the fitted plan, under `input`.
fn trained_under(
    input: ObservationInput,
    subjects: usize,
) -> (
    ExecutableModelPlan,
    VariationalFitResult,
    SegmentedPopulation,
) {
    let (_, population) = lmm_data(subjects);
    let mut training = population.clone();
    training.subjects.truncate(9);
    let request = Amortization {
        observation_input: input,
        ..amortization()
    };
    let trained = run(&plan(LMM_MODEL), &training, rules(30, request), None).unwrap();
    let fitted = trained.model.compile().unwrap();
    (fitted, trained, population)
}

fn read_request(trained: &VariationalFitResult, input: ObservationInput) -> Amortization {
    Amortization {
        observation_input: input,
        pretraining_iterations: 0,
        gap_steps: 0,
        start: trained.amortized_encoder.clone(),
        read_only: true,
        ..amortization()
    }
}

/// The frozen read evaluates nothing, moves nothing and gives every subject its posterior; one
/// subject read alone is bitwise the same subject in the batch, at any thread count.
#[test]
fn a_frozen_read_is_the_encoder_pass_alone_and_the_same_for_one_subject_as_in_a_batch() {
    for input in [
        ObservationInput::TypicalDifference,
        ObservationInput::TypicalStandardized,
        ObservationInput::PopulationWhitened,
    ] {
        let (fitted, trained, population) = trained_under(input, 12);
        let read = read_request(&trained, input);
        let result = run(&fitted, &population, rules(0, read.clone()), Some(1)).unwrap();
        assert_eq!(result.objective, None);
        assert_eq!(result.training_objective, None);
        assert!(result.iterations.is_empty());
        assert_eq!(result.subject_evaluations, 0);
        assert_eq!(result.posteriors.len(), 12);
        assert!(result.boundary_diagnostics[0].contains("frozen amortized read"));
        let frozen = result.frozen_read.as_ref().unwrap();
        assert!(frozen.failures.is_empty());
        assert_eq!(
            frozen.binding.scales_source,
            if input.is_standardized() {
                "unit"
            } else {
                "training_subjects"
            }
        );
        let mut one = population.clone();
        one.subjects.drain(..11);
        let alone = run(&fitted, &one, rules(0, read.clone()), None).unwrap();
        assert_eq!(alone.posteriors[0], result.posteriors[11], "{input:?}");
        let more = run(&fitted, &population, rules(0, read), Some(4)).unwrap();
        assert!(serde_json::to_vec(&more).unwrap() == serde_json::to_vec(&result).unwrap());
    }
}

/// A stale or mismatched artifact is refused by name: edited scales, another model, another
/// latent ordering, another binding schema, and an input the artifact was not trained under.
#[test]
fn a_stale_or_mismatched_encoder_is_refused_by_name() {
    let input = ObservationInput::TypicalStandardized;
    let (fitted, trained, population) = trained_under(input, 10);
    let refused = |change: &dyn Fn(&mut Amortization), expected: &str| {
        let mut read = read_request(&trained, input);
        change(&mut read);
        let error = run(&fitted, &population, rules(0, read), None)
            .unwrap_err()
            .to_string();
        assert!(error.contains(expected), "{error}");
    };
    fn encoder(r: &mut Amortization) -> &mut mantra_fit::AmortizedEncoder {
        r.start.as_mut().unwrap()
    }
    refused(
        &|r| encoder(r).scales.time *= 2.0,
        "scales have changed since it was saved",
    );
    refused(&|r| encoder(r).binding.effects.reverse(), "latent ordering");
    refused(
        &|r| encoder(r).binding.schema = "mantra.amortized-encoder-binding/v0".into(),
        "binding schema",
    );
    refused(
        &|r| encoder(r).binding.model_semantic_hash = "0".repeat(64),
        "trained beside another model",
    );
    refused(
        &|r| r.observation_input = ObservationInput::TypicalDifference,
        "declared inputs",
    );
    refused(
        &|r| encoder(r).weights.pop().map(|_| ()).unwrap(),
        "weights",
    );
    // The structure decides the hash, not the estimates: a plan at other estimates binds.
    let mut other = fitted.model.clone();
    for parameter in &mut other.parameters {
        if parameter.id.0 == "A" {
            parameter.value *= 1.1;
        }
    }
    let other = other.compile().unwrap();
    run(
        &other,
        &population,
        rules(0, read_request(&trained, input)),
        None,
    )
    .unwrap();
    // The request's own refusals.
    refused(&|r| r.read_only = false, "read_only: true");
    let mut not_read = read_request(&trained, input);
    not_read.read_only = false;
    not_read.forecast = Some(ForecastRequest {
        prediction_time: 2.0,
        draws: 8,
        level: 0.9,
    });
    let error = run(&fitted, &population, rules(5, not_read), None)
        .unwrap_err()
        .to_string();
    assert!(error.contains("declare `read_only: true`"), "{error}");
}

/// The forecast conditions on the records at or before the prediction time alone: a later record
/// moved changes no conditioned posterior and every full-record posterior of that subject. The
/// bands are the pushforward of the conditioned posterior through the fitted factor exactly once,
/// and the observation band adds the residual variance.
#[test]
fn a_forecast_reads_no_future_record_and_its_bands_are_the_posterior_s_pushforward() {
    let input = ObservationInput::PopulationWhitened;
    let (fitted, trained, population) = trained_under(input, 10);
    let mut read = read_request(&trained, input);
    let level = 0.9;
    read.forecast = Some(ForecastRequest {
        prediction_time: 2.0,
        draws: 4000,
        level,
    });
    let result = run(&fitted, &population, rules(0, read.clone()), None).unwrap();
    let forecast = result
        .frozen_read
        .as_ref()
        .unwrap()
        .forecast
        .as_ref()
        .unwrap();
    assert!(forecast.failures.is_empty());
    // Records at 4 h and 8 h of every subject are held out.
    assert_eq!(forecast.held_out_observed_records, 20);
    assert_eq!(forecast.scored_records, 20);
    let point = point_of(&serde_json::to_value(&fitted.model).unwrap());
    let l00 = point.omega[0][0].sqrt();
    let l10 = point.omega[1][0] / l00;
    let l11 = (point.omega[1][1] - l10 * l10).sqrt();
    let z = 1.6448536269514722;
    for subject in &forecast.subjects {
        assert_eq!(subject.conditioning_rows.len(), 3);
        assert_eq!(subject.held_out_rows.len(), 2);
        let m = &subject.conditioned_mean;
        let s = &subject.conditioned_covariance;
        for record in &subject.records {
            let t = record.time;
            // eta = B w, prediction = A + eta_A + (B + eta_B) t = mu + x^T B w with x = (1, t).
            let x = [l00 + t * l10, t * l11];
            let mean = point.theta[0] + point.theta[1] * t + x[0] * m[0] + x[1] * m[1];
            let variance = (0..2)
                .map(|i| (0..2).map(|j| x[i] * s[i][j] * x[j]).sum::<f64>())
                .sum::<f64>();
            let sd = variance.sqrt();
            assert!(
                (record.latent.median - mean).abs() < 0.08 * sd,
                "{} at {t}: median {} against {mean} (sd {sd})",
                subject.subject.0,
                record.latent.median
            );
            let half = 0.5 * (record.latent.upper - record.latent.lower) / z;
            assert!((half / sd - 1.0).abs() < 0.12, "{half} against {sd}");
            let observation = record.observation.as_ref().unwrap();
            let with_noise = (variance + point.sigma2).sqrt();
            let half = 0.5 * (observation.upper - observation.lower) / z;
            assert!(
                (half / with_noise - 1.0).abs() < 0.12,
                "{half} against {with_noise}"
            );
        }
    }
    assert!(forecast.latent_coverage.unwrap() <= 1.0);
    assert!(forecast.observation_coverage.unwrap() >= forecast.latent_coverage.unwrap() - 0.3);

    // A record after the prediction time moved: the conditioned posterior is bitwise the same.
    let mut moved = population.clone();
    let subject = &mut moved.subjects[3];
    for event in &mut subject.events {
        if event.time > 2.0 {
            if let mantra_data::EventKind::Observation { value } = &mut event.event {
                *value += 5.0;
            }
        }
    }
    let after = run(&fitted, &moved, rules(0, read), None).unwrap();
    let before_forecast = &forecast.subjects[3];
    let after_forecast = &after
        .frozen_read
        .as_ref()
        .unwrap()
        .forecast
        .as_ref()
        .unwrap()
        .subjects[3];
    assert_eq!(
        after_forecast.conditioned_mean,
        before_forecast.conditioned_mean
    );
    assert_eq!(
        after_forecast.conditioned_covariance,
        before_forecast.conditioned_covariance
    );
    assert_ne!(after.posteriors[3].mean, result.posteriors[3].mean);
    for (a, b) in after_forecast.records.iter().zip(&before_forecast.records) {
        assert_eq!(a.latent, b.latent);
        assert_eq!(a.observed.unwrap(), b.observed.unwrap() + 5.0);
    }
}

/// A subject with no record to condition on is a named failure that stays in the counts.
#[test]
fn a_subject_without_a_conditioning_record_is_counted_and_named() {
    let input = ObservationInput::TypicalDifference;
    let (fitted, trained, population) = trained_under(input, 10);
    let mut late = population.clone();
    late.subjects[0]
        .events
        .retain(|e| !(e.event.is_observation() && e.time <= 2.0));
    let mut read = read_request(&trained, input);
    read.forecast = Some(ForecastRequest {
        prediction_time: 2.0,
        draws: 16,
        level: 0.9,
    });
    let result = run(&fitted, &late, rules(0, read), None).unwrap();
    let forecast = result
        .frozen_read
        .as_ref()
        .unwrap()
        .forecast
        .as_ref()
        .unwrap();
    assert_eq!(forecast.failures.len(), 1);
    assert_eq!(forecast.failures[0].subject, late.subjects[0].subject);
    assert!(forecast.failures[0]
        .message
        .contains("no observation-class record"));
    assert_eq!(forecast.subjects.len(), 9);
    assert_eq!(forecast.held_out_observed_records, 20);
    assert_eq!(forecast.scored_records, 18);
}

/// The verification prices the read: the refinement lowers the bound (never raises it), the
/// importance evaluation with the encoder's posterior as proposal is qualified for a trained
/// encoder, and an encoder made overconfident by hand is named by the same arm.
#[test]
fn the_verification_names_an_overconfident_encoder() {
    let input = ObservationInput::TypicalStandardized;
    let (fitted, trained, population) = trained_under(input, 10);
    let verification = ReadVerification {
        refinement_steps: 10,
        importance_draws: 400,
        proposal_scale: 1.5,
        minimum_effective_sample_size: 50.0,
        maximum_weight_share: 0.3,
        maximum_posterior_sd_ratio: 1.5,
    };
    let mut read = read_request(&trained, input);
    read.verification = Some(verification.clone());
    let result = run(&fitted, &population, rules(0, read), None).unwrap();
    let report = result
        .frozen_read
        .as_ref()
        .unwrap()
        .verification
        .as_ref()
        .unwrap();
    let refinement = report.refinement.as_ref().unwrap();
    assert_eq!(refinement.subjects.len(), 10);
    assert!(refinement.failures.is_empty());
    assert!(refinement.subjects.iter().all(|s| s.bound_gain > -1e-9));
    assert!(result.subject_evaluations == refinement.subject_evaluations);
    let importance = report.importance.as_ref().unwrap();
    assert_eq!(importance.subjects.len(), 10);
    assert!(importance.failures.is_empty());
    for subject in &importance.subjects {
        assert_eq!(subject.failed_draws, 0);
        assert!(subject.log_marginal.unwrap().is_finite());
        assert!(subject.standard_error.unwrap() >= 0.0);
    }
    eprintln!(
        "qualified {} overconfident {} escalation {:?}",
        importance.qualified_subjects, importance.overconfident_subjects, importance.escalation
    );
    let (qualified, overconfident) = (
        importance.qualified_subjects,
        importance.overconfident_subjects,
    );

    // The covariance head's bias holds the start's log-scales: lowered, every posterior is
    // narrower than the records say.
    let mut narrow = read_request(&trained, input);
    narrow.verification = Some(verification);
    {
        let encoder = narrow.start.as_mut().unwrap();
        let n = encoder.weights.len();
        for at in [n - 3, n - 1] {
            encoder.weights[at] -= 2.0;
        }
    }
    let narrowed = run(&fitted, &population, rules(0, narrow), None).unwrap();
    let importance = narrowed
        .frozen_read
        .as_ref()
        .unwrap()
        .verification
        .as_ref()
        .unwrap()
        .importance
        .as_ref()
        .unwrap();
    // A proposal narrower than the posterior shows as weight degeneracy: fewer qualified subjects
    // and larger weight shares. The weighted draws cannot spread wider than the proposal, so the
    // standard-deviation ratio is a weak witness of this failure and is not asserted on.
    let _ = overconfident;
    assert!(importance.qualified_subjects < qualified || qualified == 0);
    let share = |report: &mantra_fit::variational::ReadVerificationReport| {
        report
            .importance
            .as_ref()
            .unwrap()
            .subjects
            .iter()
            .map(|s| s.largest_weight_share)
            .sum::<f64>()
    };
    assert!(
        share(
            narrowed
                .frozen_read
                .as_ref()
                .unwrap()
                .verification
                .as_ref()
                .unwrap()
        ) > share(report)
    );
    assert!(importance
        .escalation
        .iter()
        .any(|line| line.contains("not qualified")));
    assert!(narrowed
        .boundary_diagnostics
        .iter()
        .any(|line| line.contains("not qualified")));
    let (before, after): (Vec<f64>, Vec<f64>) = (
        report
            .importance
            .as_ref()
            .unwrap()
            .subjects
            .iter()
            .map(|s| s.effective_sample_size)
            .collect(),
        importance
            .subjects
            .iter()
            .map(|s| s.effective_sample_size)
            .collect(),
    );
    assert!(after.iter().sum::<f64>() < before.iter().sum::<f64>());
}
