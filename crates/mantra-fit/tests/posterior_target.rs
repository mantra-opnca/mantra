//! The joint posterior a sampler moves on (issue #304, `docs/extended-inference.md` section 5):
//! its gradient against central differences of its value over population and latent coordinates,
//! its two evaluations against each other, the same bits at 1, 2 and 8 threads, every refusal by
//! name, and (heavy) NUTS on a linear-Gaussian posterior against its exact population marginal.

#[path = "support/linear_gaussian.rs"]
mod linear_gaussian;
#[path = "support/linear_gaussian_posterior.rs"]
mod linear_gaussian_posterior;
#[path = "support/omega_sigma.rs"]
mod omega_sigma;
#[path = "support/oral_posterior.rs"]
mod oral_posterior;
#[path = "support/tail_posterior.rs"]
mod tail_posterior;
use oral_posterior::{full_prior, plan_with, population, prior, state, ORAL_EVENTS};

use mantra_data::{compile_event_document, load_event_document};
use mantra_fit::population_prior::PopulationPriorDocument;
use mantra_fit::posterior_sampling::PosteriorTarget;
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};
use serde_json::json;

#[test]
fn the_gradient_is_the_derivative_of_the_potential() {
    let plan = plan_with(|_| {});
    let population = population();
    let policy = RuntimePolicy::default();
    let target = PosteriorTarget::new(&plan, &population, &policy, &full_prior(), "nuts").unwrap();
    assert_eq!(target.population_dimension(), 11);
    assert_eq!(target.latent_dimension(), 3);
    let x = state(&target);
    let with_gradient = target.potential_with_gradient(&x).unwrap();
    let value = target.potential(&x).unwrap();
    // The two evaluations are different engine passes over the same terms.
    let total = value.total();
    assert!(
        (with_gradient.parts.total() - total).abs() <= 1e-10 * total.abs(),
        "{} vs {total}",
        with_gradient.parts.total()
    );
    assert_eq!(with_gradient.parts.latent, value.latent);
    assert_eq!(with_gradient.parts.prior, value.prior);
    assert_eq!(with_gradient.parts.jacobian, value.jacobian);
    assert!(value.jacobian != 0.0);
    // Every population coordinate, and the first two subjects' latent ones.
    let checked: Vec<usize> =
        (0..target.population_dimension() + 2 * target.latent_dimension()).collect();
    let h = 1e-5;
    for &i in &checked {
        let at = |delta: f64| {
            let mut y = x.clone();
            y[i] += delta;
            target.potential(&y).unwrap().total()
        };
        let fd = (at(h) - at(-h)) / (2.0 * h);
        let exact = with_gradient.gradient[i];
        assert!(
            (fd - exact).abs() <= 1e-5 * (1.0 + exact.abs()),
            "coordinate {i}: finite difference {fd} against the gradient {exact}"
        );
    }
}

#[test]
fn the_potential_and_its_gradient_are_the_same_bits_at_every_thread_count() {
    let plan = plan_with(|_| {});
    let population = population();
    let policy = RuntimePolicy::default();
    let target = PosteriorTarget::new(&plan, &population, &policy, &full_prior(), "nuts").unwrap();
    let x = state(&target);
    let at = |threads: usize| {
        mantra_exec::scope(Some(threads), || {
            let g = target.potential_with_gradient(&x).unwrap();
            let v = target.potential(&x).unwrap();
            let mut bits: Vec<u64> = g.gradient.iter().map(|value| value.to_bits()).collect();
            bits.push(g.parts.total().to_bits());
            bits.push(v.total().to_bits());
            bits
        })
        .unwrap()
    };
    let one = at(1);
    assert_eq!(one, at(2));
    assert_eq!(one, at(8));
}

#[test]
fn nuts_chains_on_the_posterior_are_the_same_bits_at_every_thread_count() {
    use mantra_fit::posterior_sampling::nuts::{run_chains, ChainSchedule, NutsSettings};
    let plan = plan_with(|_| {});
    let population = population();
    let policy = RuntimePolicy::default();
    let target = PosteriorTarget::new(&plan, &population, &policy, &full_prior(), "nuts").unwrap();
    let starts = vec![target.start().unwrap(), state(&target)];
    let settings = NutsSettings {
        max_depth: 4,
        ..NutsSettings::default()
    };
    let schedule = ChainSchedule {
        seed: 11,
        run: "posterior-target-test".into(),
        warmup: 20,
        draws: 10,
    };
    // The chains fan out on the chain axis and each potential over subjects inside its worker.
    let at = |threads: usize| {
        mantra_exec::scope(Some(threads), || {
            run_chains(&target, &settings, &schedule, &starts, Some(threads))
        })
        .unwrap()
        .unwrap()
    };
    let one = at(1);
    assert_eq!(one, at(2));
    assert_eq!(one, at(8));
    assert!(one.iter().all(|run| run.draws.len() == 10));
    assert_ne!(one[0].draws, one[1].draws);
}

/// A plan that reads a time-invariant covariate (`CL * WT / 70`): the gradient pass binds each
/// subject's covariates as the value pass does (issue #341). Before, it bound none, and every
/// gradient failed on the first covariate leaf, so NUTS could not sample such a model.
#[test]
fn a_covariate_model_has_the_gradient_of_its_potential() {
    let plan = load_model_package(include_bytes!(
        "../../../validation/basic/fixtures/simple_covariate.model.json"
    ))
    .unwrap()
    .package
    .compile()
    .unwrap();
    let population = compile_event_document(
        &load_event_document(include_bytes!(
            "../../../validation/basic/fixtures/simple_covariate.events.json"
        ))
        .unwrap()
        .document,
    )
    .unwrap();
    let document = prior(json!([
        {"kind": "scalar", "parameter": "CL", "measure": "natural",
         "family": {"kind": "lognormal", "mu": 1.0, "sigma": 0.5}},
        {"kind": "scalar", "parameter": "V", "measure": "natural",
         "family": {"kind": "lognormal", "mu": 3.0, "sigma": 0.5}},
        {"kind": "scalar", "parameter": "SIGMA_ADD", "measure": "natural",
         "family": {"kind": "lognormal", "mu": -2.0, "sigma": 0.8}},
        {"kind": "inverse_wishart", "block": "IIV", "effects": ["ETA_CL"],
         "input": {"convention": "mode", "matrix": [[0.1]], "df": 5.0}}
    ]));
    let policy = RuntimePolicy::default();
    let target = PosteriorTarget::new(&plan, &population, &policy, &document, "nuts").unwrap();
    let x = state(&target);
    let with_gradient = target.potential_with_gradient(&x).unwrap();
    let value = target.potential(&x).unwrap().total();
    assert!(
        (with_gradient.parts.total() - value).abs() <= 1e-10 * value.abs(),
        "{} vs {value}",
        with_gradient.parts.total()
    );
    let h = 1e-5;
    for i in 0..x.len() {
        let at = |delta: f64| {
            let mut y = x.clone();
            y[i] += delta;
            target.potential(&y).unwrap().total()
        };
        let fd = (at(h) - at(-h)) / (2.0 * h);
        let exact = with_gradient.gradient[i];
        assert!(
            (fd - exact).abs() <= 1e-5 * (1.0 + exact.abs()),
            "coordinate {i}: finite difference {fd} against the gradient {exact}"
        );
    }
    // Each subject binds its own plan inside its worker: the same bits at every thread count.
    let bits = |threads: usize| {
        mantra_exec::scope(Some(threads), || {
            let g = target.potential_with_gradient(&x).unwrap();
            let mut bits: Vec<u64> = g.gradient.iter().map(|value| value.to_bits()).collect();
            bits.push(g.parts.total().to_bits());
            bits
        })
        .unwrap()
    };
    assert_eq!(bits(1), bits(8));
}

fn refusal(plan: &ExecutableModelPlan, document: &PopulationPriorDocument) -> String {
    let population = population();
    let policy = RuntimePolicy::default();
    PosteriorTarget::new(plan, &population, &policy, document, "nuts")
        .unwrap_err()
        .to_string()
}

#[test]
fn every_refusal_is_by_name() {
    let plan = plan_with(|_| {});
    // A coordinate no factor covers.
    let mut factors = serde_json::to_value(full_prior()).unwrap()["factors"].clone();
    factors.as_array_mut().unwrap().remove(4);
    let error = refusal(&plan, &prior(factors));
    assert!(
        error.contains("nuts") && error.contains("SIGMA_PROP") && error.contains("no default"),
        "{error}"
    );
    // A chart-measure flat on Omega's log-Cholesky chart.
    let mut factors = serde_json::to_value(full_prior()).unwrap()["factors"].clone();
    factors.as_array_mut().unwrap()[5] =
        json!({"kind": "flat", "effects": ["ETA_CL", "ETA_V", "ETA_KA"], "measure": "chart"});
    let error = refusal(&plan, &prior(factors));
    assert!(error.contains("improper"), "{error}");
    // A fixed effect on the square chart.
    let square = plan_with(|package| {
        package["scientific_model"]["parameters"][2]["domain"] = json!("nonnegative");
    });
    let mut factors = serde_json::to_value(full_prior()).unwrap()["factors"].clone();
    factors.as_array_mut().unwrap()[2] = json!({"kind": "scalar", "parameter": "Ka",
        "measure": "chart", "chart": "square_nonnegative",
        "family": {"kind": "normal", "mean": 1.0, "dispersion": {"sd": 0.7}}});
    let error = refusal(&square, &prior(factors));
    assert!(
        error.contains("square chart") && error.contains("Ka"),
        "{error}"
    );
    // A plan the shared M-step's refusals cover: an occasion level.
    let occasions = load_model_package(include_bytes!(
        "../../../fixtures/one_compartment_oral_iov_formulation.model.json"
    ))
    .unwrap()
    .package
    .compile()
    .unwrap();
    let error = refusal(&occasions, &full_prior());
    assert!(error.contains("nuts"), "{error}");
}

/// NUTS on the linear-Gaussian model's joint posterior against an independent random-walk sampler
/// of its exact population marginal: every population coordinate's posterior mean within four
/// combined Monte Carlo standard errors. Before the checks between a trajectory's parts read the
/// old trajectory's edge (they read the inner end of its last subtree), the trajectory a NUTS
/// transition built depended on where in it the transition started, and this posterior's
/// off-diagonal Omega coordinate came out 14 standard errors from the marginal's, with no
/// divergence; the Gaussian and funnel targets of `tests/nuts_kernel.rs` did not show it.
#[test]
#[ignore = "heavy: run with just check-heavy"]
fn nuts_samples_the_exact_marginal_posterior_of_a_linear_gaussian_model() {
    use mantra_engine::chain_diagnostics::mcse_mean;
    use mantra_fit::posterior_sampling::nuts::{run_chains, ChainSchedule, NutsSettings};
    let plan = linear_gaussian::plan(linear_gaussian::LMM_MODEL);
    let (subjects, population) = linear_gaussian::lmm_data(30);
    let policy = RuntimePolicy::default();
    let target = PosteriorTarget::new(
        &plan,
        &population,
        &policy,
        &linear_gaussian_posterior::prior(),
        "nuts",
    )
    .unwrap();
    let chains = 4;
    let starts: Vec<Vec<f64>> = (0..chains)
        .map(|c| {
            let mut x = target.start().unwrap();
            x[0] += 0.05 * c as f64;
            x
        })
        .collect();
    let schedule = ChainSchedule {
        seed: 304,
        run: "nuts-marginal-test".into(),
        warmup: 1000,
        draws: 4000,
    };
    let runs = run_chains(&target, &NutsSettings::default(), &schedule, &starts, None).unwrap();
    for run in &runs {
        assert_eq!(run.sampling.divergences, 0);
        assert_eq!(run.sampling.failed_transitions(), 0);
    }
    let oracle = linear_gaussian_posterior::marginal_random_walk(&subjects, chains);
    for (index, label) in target.labels().iter().enumerate() {
        let of_nuts: Vec<Vec<f64>> = runs
            .iter()
            .map(|run| run.draws.iter().map(|t| t.q[index]).collect())
            .collect();
        let of_oracle: Vec<Vec<f64>> = oracle
            .iter()
            .map(|chain| chain.iter().map(|c| c[index]).collect())
            .collect();
        let mean = |chains: &[Vec<f64>]| {
            let all: Vec<f64> = chains.iter().flatten().copied().collect();
            all.iter().sum::<f64>() / all.len() as f64
        };
        let error =
            (mcse_mean(&of_nuts).unwrap().powi(2) + mcse_mean(&of_oracle).unwrap().powi(2)).sqrt();
        let difference = (mean(&of_nuts) - mean(&of_oracle)).abs();
        eprintln!(
            "{label}: nuts {} oracle {} combined mcse {error}",
            mean(&of_nuts),
            mean(&of_oracle)
        );
        assert!(
            difference < 4.0 * error,
            "{label}: {difference} against {error}"
        );
    }
}

/// Gate GB: where a subject's sample is so far in the tail that its proportional variance
/// underflows, the potential is infinite (a density of zero, which NUTS ends as a divergence), not
/// a failed evaluation; and where every density exists it is the number it was.
#[test]
fn a_subject_of_zero_density_gives_an_infinite_potential() {
    let plan = tail_posterior::plan();
    let population = tail_posterior::population();
    let policy = RuntimePolicy::default();
    let target = PosteriorTarget::new(
        &plan,
        &population,
        &policy,
        &tail_posterior::prior(),
        "nuts",
    )
    .unwrap();
    let mut state = target.start().unwrap();
    let finite = target.potential_with_gradient(&state).unwrap();
    assert!(finite.parts.total().is_finite());
    // Omega is the identity, so subject 0's ETA_CL is its first latent coordinate.
    state[target.population_dimension()] = 3.0;
    let tail = target.potential_with_gradient(&state).unwrap();
    assert_eq!(tail.parts.likelihood, f64::INFINITY);
    assert!(tail.gradient.iter().all(|g| g.is_finite()));
    assert_eq!(target.potential(&state).unwrap().likelihood, f64::INFINITY);
}

/// A left-censored record is part of the target (issue #308): moving its record from a value to a
/// limit changes the potential by the two terms' difference, the tail probability written out, and
/// the gradient stays the potential's.
#[test]
fn a_censored_record_enters_the_target_as_its_tail_probability() {
    let plan = plan_with(|_| {});
    let censored =
        compile_event_document(&load_event_document(ORAL_EVENTS).unwrap().document).unwrap();
    let without = population();
    let policy = RuntimePolicy::default();
    let prior = full_prior();
    let target = PosteriorTarget::new(&plan, &censored, &policy, &prior, "nuts").unwrap();
    let bare = PosteriorTarget::new(&plan, &without, &policy, &prior, "nuts").unwrap();
    let x = state(&target);
    let found = target.potential_with_gradient(&x).unwrap();
    let change = found.parts.likelihood - bare.potential(&x).unwrap().likelihood;
    let at = target.plan_at(&x).unwrap();
    let effects = target.effects_at(&x).unwrap();
    let mut expected = 0.0;
    for (subject, eta) in censored.subjects.iter().zip(&effects) {
        for record in &subject.events {
            let mantra_data::EventKind::CensoredObservation {
                lloq: Some(limit), ..
            } = &record.event
            else {
                continue;
            };
            let value = |id: &str| {
                at.model
                    .parameters
                    .iter()
                    .find(|p| p.id.0 == id)
                    .unwrap()
                    .value
            };
            // The first-order absorption's closed form, one dose at time zero.
            let exp = mantra_types::math::exp;
            let v = value("V") * exp(eta[1]);
            let (k, ka) = (value("CL") * exp(eta[0]) / v, value("Ka") * exp(eta[2]));
            let prediction =
                100.0 * ka / (v * (ka - k)) * (exp(-k * record.time) - exp(-ka * record.time));
            let sd =
                (value("SIGMA_ADD").powi(2) + (value("SIGMA_PROP") * prediction).powi(2)).sqrt();
            expected -= mantra_types::math::ln(mantra_reference::likelihood::reference_normal_cdf(
                (limit - prediction) / sd,
            ));
        }
    }
    assert!(expected > 0.0);
    assert!(
        (change - expected).abs() < 1e-7 * expected.max(1.0),
        "{change} against {expected}"
    );
    for (i, gradient) in found.gradient.iter().enumerate() {
        let at = |delta: f64| {
            let mut moved = x.clone();
            moved[i] += delta;
            target.potential(&moved).unwrap().total()
        };
        let difference = (at(1e-5) - at(-1e-5)) / 2e-5;
        assert!(
            (gradient - difference).abs() <= 1e-5 * (1.0 + gradient.abs()),
            "{i}"
        );
    }
}

/// A structural parameter that reads the residual SD (issue #97) moves with it: the slope of the
/// potential in `SIGMA_LN` holds the predictions' part, which a gradient over the residual error
/// alone would miss.
#[test]
fn a_sigma_read_is_in_the_gradient_of_the_potential() {
    let plan = omega_sigma::SigmaModel::VarianceForm.start_plan();
    let population = omega_sigma::sigma_cohort(1, 5);
    let scalar = |id: &str| {
        json!({"kind": "scalar", "parameter": id, "measure": "chart", "chart": "log_positive",
            "family": {"kind": "normal", "mean": 0.0, "dispersion": {"sd": 3.0}}})
    };
    let document = prior(json!([
        scalar("CL"), scalar("V"), scalar("SIGMA_LN"),
        {"kind": "inverse_wishart", "block": "IIV", "effects": ["ETA_CL", "ETA_V"],
         "input": {"convention": "mode", "matrix": [[0.1, 0.0], [0.0, 0.1]], "df": 6.0}}
    ]));
    let policy = RuntimePolicy::default();
    let target = PosteriorTarget::new(&plan, &population, &policy, &document, "nuts").unwrap();
    let mut x = target.start().unwrap();
    for (i, z) in x[target.population_dimension()..].iter_mut().enumerate() {
        *z = 0.8 - 0.3 * (i % 6) as f64;
    }
    let slope = target.potential_with_gradient(&x).unwrap().gradient;
    for (i, exact) in slope.iter().enumerate() {
        let at = |h: f64| {
            let mut y = x.clone();
            y[i] += h;
            target.potential(&y).unwrap().total()
        };
        let fd = (at(1e-5) - at(-1e-5)) / 2e-5;
        assert!(
            (fd - exact).abs() <= 1e-5 * (1.0 + exact.abs()),
            "coordinate {i}: finite difference {fd} against the gradient {exact}"
        );
    }
}
