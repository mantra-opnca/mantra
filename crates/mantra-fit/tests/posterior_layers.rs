//! Issue #494: the joint posterior where a subject's data are more than its records' term, under
//! `nuts` and `metropolis-gibbs` (`docs/posterior-sampling.md`).
//!
//! For each such plan (continuous, categorical and ordinal FREM covariates; a population mixture
//! with declared and with fitted weights, and with a class covariance of its own; records that
//! read a cell of Omega) the potential is held to its terms written out from the engine's
//! per-class observation term, a FREM plan's covariate term being the one `mantra-engine`'s
//! `frem_*_value` tests hold to an independent oracle; its gradient to central differences over
//! every population coordinate, the class weights' and FREM's included, and the first subjects'
//! latent ones; and a short run to the same bits at one and four threads. A gradient that left out
//! the covariate term, a class's weight, or the Omega read would fail its differences.
//!
//! `metropolis-gibbs` carries a subject's effects and moves its terms one accepted proposal at a
//! time, so each of its draws is held to the joint density written out there from the engine's
//! terms, and its long runs to those of `nuts`, whose state, moves and gradient it shares nothing
//! with. A Gibbs step that drew Omega or a mean given the effects alone would match the first and
//! fail the second.

#[path = "support/layered_plans.rs"]
mod layered;

use layered::{cases, Case};
use mantra_data::SubjectEvents;
use mantra_engine::chain_diagnostics::mcse_mean;
use mantra_engine::conditional_sampler::subject_whitening;
use mantra_engine::covariates::bind_subject_covariates;
use mantra_engine::{bind_mixture_class, frem::admissible_classes, observation_nll_at_eta};
use mantra_fit::population_prior::PopulationPriorDocument;
use mantra_fit::posterior_sampling::gibbs::{run_gibbs_chains, GibbsSettings, GibbsStart};
use mantra_fit::posterior_sampling::nuts::{run_chains, ChainSchedule, NutsSettings};
use mantra_fit::posterior_sampling::PosteriorTarget;
use mantra_fit::{
    fit_posterior_sampling, FitConfig, OptimizerKind, PopulationObjective, PosteriorSamplingPolicy,
};
use mantra_information::MovingBasis;
use mantra_model::{ExecutableModelPlan, RuntimePolicy};
use mantra_types::math;

/// The state every check is made at: off the package's point, no latent vector at zero.
fn state(target: &PosteriorTarget) -> Vec<f64> {
    let mut x = target.start().unwrap();
    for (i, value) in x.iter_mut().enumerate() {
        *value += 0.08 * math::sin(0.9 * i as f64 + 0.3);
    }
    x
}

/// A subject's data given `w`, written out: over the classes it can be of (one without a mixture),
/// `-ln sum_k pi_k exp(-obs_k(B_k w) - cov_k(w))`.
fn written_out(plan: &ExecutableModelPlan, subject: &SubjectEvents, w: &[f64]) -> f64 {
    let of = |plan: &ExecutableModelPlan| {
        let bound = bind_subject_covariates(plan, subject)
            .unwrap()
            .unwrap_or_else(|| plan.clone());
        let eta = MovingBasis::for_omega(plan).unwrap().eta(w);
        let records = observation_nll_at_eta(&bound, subject, &eta, Default::default()).unwrap();
        let covariates = bound
            .frem()
            .map(|_| bound.frem_subject_term().unwrap())
            .and_then(|term| term.map(|term| term.value(w)));
        records + covariates.unwrap_or(0.0)
    };
    let Some(mixture) = &plan.population_mixture else {
        return of(plan);
    };
    let total: f64 = admissible_classes(plan, subject)
        .unwrap()
        .into_iter()
        .map(|k| {
            let class = bind_mixture_class(plan, &mixture.classes[k]).unwrap();
            mixture.weights.values()[k] * math::exp(-of(&class))
        })
        .sum();
    -math::ln(total)
}

#[test]
fn the_potential_is_every_layer_s_terms_written_out() {
    for case in cases() {
        let policy = RuntimePolicy::default();
        let target =
            PosteriorTarget::new(&case.plan, &case.population, &policy, &case.prior, "nuts")
                .unwrap_or_else(|error| panic!("{}: {error}", case.name));
        let x = state(&target);
        let plan = target.plan_at(&x).unwrap();
        let q = target.latent_dimension();
        let expected: f64 = (case.population.subjects.iter().enumerate())
            .map(|(i, subject)| {
                let at = target.population_dimension() + i * q;
                written_out(&plan, subject, &x[at..at + q])
            })
            .sum();
        let value = target.potential(&x).unwrap().likelihood;
        assert!(
            (value - expected).abs() <= 1e-9 * expected.abs().max(1.0),
            "{}: {value} against {expected}",
            case.name
        );
    }
}

#[test]
fn the_gradient_is_the_derivative_of_the_potential_in_every_coordinate() {
    for case in cases() {
        let policy = RuntimePolicy::default();
        let target =
            PosteriorTarget::new(&case.plan, &case.population, &policy, &case.prior, "nuts")
                .unwrap();
        let x = state(&target);
        let found = target.potential_with_gradient(&x).unwrap();
        let value = target.potential(&x).unwrap().total();
        assert!(
            (found.parts.total() - value).abs() <= 1e-9 * value.abs().max(1.0),
            "{}: {} against {value}",
            case.name,
            found.parts.total()
        );
        assert_eq!(target.labels().len(), target.population_dimension());
        for i in 0..target.population_dimension() + 2 * target.latent_dimension() {
            let h = 1e-5;
            let at = |delta: f64| {
                let mut y = x.clone();
                y[i] += delta;
                target.potential(&y).unwrap().total()
            };
            let difference = (at(h) - at(-h)) / (2.0 * h);
            let exact = found.gradient[i];
            let label = target.labels().get(i).map_or("w", |label| label.as_str());
            assert!(
                (difference - exact).abs() <= 2e-5 * (1.0 + exact.abs()),
                "{}: coordinate {i} ({label}): difference {difference}, gradient {exact}",
                case.name
            );
        }
    }
}

fn sampler(
    prior: &PopulationPriorDocument,
    chains: usize,
    warmup: usize,
    draws: usize,
) -> FitConfig {
    FitConfig {
        population_objective: PopulationObjective::BayesianJointContinuous,
        population_prior: Some(Box::new(prior.clone())),
        posterior_sampling: Some(PosteriorSamplingPolicy {
            chains,
            warmup,
            draws,
            ..PosteriorSamplingPolicy::default()
        }),
        ..FitConfig::default()
    }
}

fn sample(
    kernel: OptimizerKind,
    case: &Case,
    config: &FitConfig,
    threads: usize,
) -> mantra_types::Result<String> {
    let policy = RuntimePolicy {
        num_threads: Some(threads),
        ..RuntimePolicy::default()
    };
    fit_posterior_sampling(kernel, &case.plan, &case.population, &policy, config)
        .map(|result| serde_json::to_string(&result).unwrap())
}

#[test]
fn a_run_is_the_same_bits_at_every_thread_count() {
    for case in cases() {
        let config = sampler(&case.prior, 2, 4, 4);
        for kernel in [OptimizerKind::Nuts, OptimizerKind::MetropolisGibbs] {
            let of = |threads| {
                sample(kernel, &case, &config, threads)
                    .unwrap_or_else(|error| panic!("{}: {error}", case.name))
            };
            assert_eq!(of(1), of(4), "{}, {}", case.name, kernel.name());
        }
    }
}

/// A draw keeps a latent vector; where a class has a covariance of its own there is no one set of
/// effects it is, and the class is summed out, so a stage that would keep them says so.
#[test]
fn effects_are_not_kept_where_a_class_has_its_own() {
    let mut cases = cases();
    let case = cases.swap_remove(5);
    let mut config = sampler(&case.prior, 1, 2, 4);
    config.posterior_sampling.as_mut().unwrap().retain_latent = true;
    let error = sample(OptimizerKind::Nuts, &case, &config, 1)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("FAST has a covariance of its own"),
        "{error}"
    );
}

/// `-ln sum_k pi_k p(y | eta, k) p(c_O | eta, k) N(eta; 0, Omega_k)` of one subject at its effects,
/// less the density's `2 pi`s.
fn joint_written_out(plan: &ExecutableModelPlan, subject: &SubjectEvents, eta: &[f64]) -> f64 {
    let of = |plan: &ExecutableModelPlan| {
        let bound = bind_subject_covariates(plan, subject)
            .unwrap()
            .unwrap_or_else(|| plan.clone());
        let whitening = subject_whitening(&bound).unwrap();
        let z = whitening.coordinates(eta).unwrap();
        let covariates = bound
            .frem()
            .and_then(|_| bound.frem_subject_term().unwrap())
            .map_or(0.0, |term| term.value(&z));
        observation_nll_at_eta(&bound, subject, eta, Default::default()).unwrap()
            + covariates
            + 0.5 * z.iter().map(|v| v * v).sum::<f64>()
            + 0.5 * whitening.prior_log_determinant()
    };
    let Some(mixture) = &plan.population_mixture else {
        return of(plan);
    };
    let total: f64 = admissible_classes(plan, subject)
        .unwrap()
        .into_iter()
        .map(|k| {
            let class = bind_mixture_class(plan, &mixture.classes[k]).unwrap();
            mixture.weights.values()[k] * math::exp(-of(&class))
        })
        .sum();
    -math::ln(total)
}

fn schedule(warmup: usize, draws: usize) -> ChainSchedule {
    ChainSchedule {
        seed: 20261231,
        run: "layers".into(),
        warmup,
        draws,
    }
}

#[test]
fn a_gibbs_draw_carries_the_joint_density_written_out_there() {
    for case in cases() {
        let policy = RuntimePolicy::default();
        let target =
            PosteriorTarget::new(&case.plan, &case.population, &policy, &case.prior, "gibbs")
                .unwrap();
        let start = GibbsStart::of_state(&target, &state(&target)).unwrap();
        let settings = GibbsSettings::default();
        let runs = run_gibbs_chains(&target, &settings, &schedule(8, 8), &[start], true, None);
        let run = runs
            .unwrap_or_else(|error| panic!("{}: {error}", case.name))
            .remove(0);
        assert!(run.failures.is_empty(), "{}: {:?}", case.name, run.failures);
        assert!(run.warmup.walk.accepted + run.sampling.walk.accepted > 10);
        for draw in &run.draws {
            let plan = target.plan_at_population(&draw.population).unwrap();
            let effects = draw.latent.as_ref().unwrap();
            let expected: f64 = (case.population.subjects.iter().zip(effects))
                .map(|(subject, eta)| joint_written_out(&plan, subject, eta))
                .sum();
            let found = draw.parts.likelihood + draw.parts.latent;
            assert!(
                (found - expected).abs() <= 1e-8 * expected.abs().max(1.0),
                "{}: {found} against {expected}",
                case.name
            );
        }
    }
}

/// The mean, the spread and the mean's Monte Carlo error of `chains`.
fn summary(chains: &[Vec<f64>]) -> [f64; 3] {
    let n = chains.iter().map(Vec::len).sum::<usize>() as f64;
    let mean = chains.iter().flatten().sum::<f64>() / n;
    let square = chains.iter().flatten().map(|v| (v - mean).powi(2));
    [
        mean,
        (square.sum::<f64>() / n).sqrt(),
        mcse_mean(chains).unwrap(),
    ]
}

/// Two samplers that share the target's terms and nothing of their moves have one posterior. Fails
/// under a proposal scored by part of the target, a move whose reverse is not its own, a conditional
/// drawn exactly that leaves a layer out, and a coordinate the walk cannot move.
fn assert_one_posterior(case: &Case) {
    let began = std::time::Instant::now();
    let policy = RuntimePolicy::default();
    let target =
        PosteriorTarget::new(&case.plan, &case.population, &policy, &case.prior, "layers").unwrap();
    let origin = target.start().unwrap();
    let p = target.population_dimension();
    let nuts = run_chains(
        &target,
        &NutsSettings::default(),
        &schedule(200, 300),
        &vec![origin.clone(); 4],
        None,
    )
    .unwrap();
    let start = GibbsStart::of_state(&target, &origin).unwrap();
    let gibbs = run_gibbs_chains(
        &target,
        &GibbsSettings::default(),
        &schedule(500, 2000),
        &vec![start; 4],
        false,
        None,
    )
    .unwrap();
    for i in 0..p {
        let of_nuts: Vec<Vec<f64>> = (nuts.iter())
            .map(|run| run.draws.iter().map(|draw| draw.q[i]).collect())
            .collect();
        let of_gibbs: Vec<Vec<f64>> = (gibbs.iter())
            .map(|run| run.draws.iter().map(|draw| draw.population[i]).collect())
            .collect();
        let [m0, s0, e0] = summary(&of_nuts);
        let [m1, s1, e1] = summary(&of_gibbs);
        let label = &target.labels()[i];
        let z = (m1 - m0) / (e0 * e0 + e1 * e1).sqrt();
        eprintln!(
            "{} / {label}: {m0:.4} sd {s0:.4} against {m1:.4} sd {s1:.4}, z {z:.2}, \
             error/sd {:.3} {:.3}",
            case.name,
            e0 / s0,
            e1 / s1
        );
        let sd = s0.max(s1);
        assert!(
            z.abs() < 5.0 && (m1 - m0).abs() < 0.3 * sd,
            "{} / {label}: {m0} against {m1}",
            case.name
        );
        assert!(
            (0.7..1.4).contains(&(s1 / s0)),
            "{} / {label}: spread {s0} against {s1}",
            case.name
        );
        // A coordinate the effects hold in place is not sampled, whatever its mean is.
        assert!(
            e1 < 0.15 * s1,
            "{} / {label}: the Gibbs chains' error is {} of the spread",
            case.name,
            e1 / s1
        );
    }
    eprintln!("== {}: {:.1} s", case.name, began.elapsed().as_secs_f64());
}

#[test]
#[ignore = "heavy: run with just check-heavy"]
fn the_two_samplers_have_one_posterior_with_continuous_covariates() {
    assert_one_posterior(&cases()[0]);
}

#[test]
#[ignore = "heavy: run with just check-heavy"]
fn the_two_samplers_have_one_posterior_with_categorical_covariates() {
    assert_one_posterior(&cases()[1]);
}

#[test]
#[ignore = "heavy: run with just check-heavy"]
fn the_two_samplers_have_one_posterior_with_ordinal_covariates() {
    assert_one_posterior(&cases()[2]);
}

#[test]
#[ignore = "heavy: run with just check-heavy"]
fn the_two_samplers_have_one_posterior_with_a_mixture() {
    assert_one_posterior(&cases()[3]);
}

#[test]
#[ignore = "heavy: run with just check-heavy"]
fn the_two_samplers_have_one_posterior_with_fitted_weights() {
    assert_one_posterior(&cases()[4]);
}

#[test]
#[ignore = "heavy: run with just check-heavy"]
fn the_two_samplers_have_one_posterior_with_a_class_covariance() {
    assert_one_posterior(&cases()[5]);
}

#[test]
#[ignore = "heavy: run with just check-heavy"]
fn the_two_samplers_have_one_posterior_with_an_omega_read() {
    assert_one_posterior(&cases()[6]);
}
