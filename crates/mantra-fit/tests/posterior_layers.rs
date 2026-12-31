//! Issue #494: the joint posterior where a subject's data are more than its records' term, under
//! `nuts` (`docs/posterior-sampling.md`).
//!
//! For each such plan (continuous, categorical and ordinal FREM covariates; a population mixture
//! with declared and with fitted weights, and with a class covariance of its own; records that
//! read a cell of Omega) the potential is held to its terms written out from the engine's
//! per-class observation term, a FREM plan's covariate term being the one `mantra-engine`'s
//! `frem_*_value` tests hold to an independent oracle; its gradient to central differences over
//! every population coordinate, the class weights' and FREM's included, and the first subjects'
//! latent ones; and a short run to the same bits at one and four threads. A gradient that left out
//! the covariate term, a class's weight, or the Omega read would fail its differences.

#[path = "support/layered_plans.rs"]
mod layered;

use layered::{cases, Case};
use mantra_data::SubjectEvents;
use mantra_engine::covariates::bind_subject_covariates;
use mantra_engine::{bind_mixture_class, frem::admissible_classes, observation_nll_at_eta};
use mantra_fit::population_prior::PopulationPriorDocument;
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

fn sample(case: &Case, config: &FitConfig, threads: usize) -> mantra_types::Result<String> {
    let policy = RuntimePolicy {
        num_threads: Some(threads),
        ..RuntimePolicy::default()
    };
    fit_posterior_sampling(
        OptimizerKind::Nuts,
        &case.plan,
        &case.population,
        &policy,
        config,
    )
    .map(|result| serde_json::to_string(&result).unwrap())
}

#[test]
fn a_run_is_the_same_bits_at_every_thread_count() {
    for case in cases() {
        let config = sampler(&case.prior, 2, 4, 4);
        let of = |threads| {
            sample(&case, &config, threads).unwrap_or_else(|error| panic!("{}: {error}", case.name))
        };
        assert_eq!(of(1), of(4), "{}", case.name);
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
    let error = sample(&case, &config, 1).unwrap_err().to_string();
    assert!(
        error.contains("FAST has a covariance of its own"),
        "{error}"
    );
}
