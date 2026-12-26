//! Metropolis-within-Gibbs on the oral fixture's posterior (issue #304,
//! `docs/extended-inference.md` section 5): which block moves each coordinate, the same bits at 1,
//! 2 and 8 threads, a run resumed from its checkpoints to the same bits, and (heavy) a linear-Gaussian
//! posterior against an independent sampler of its exact population marginal.

#[path = "support/oral_posterior.rs"]
mod oral_posterior;
use oral_posterior::{full_prior, plan_with, population, prior, state};
#[path = "support/linear_gaussian.rs"]
mod linear_gaussian;
#[path = "support/linear_gaussian_posterior.rs"]
mod linear_gaussian_posterior;

use mantra_engine::chain_diagnostics::mcse_mean;
use mantra_fit::checkpointing::Checkpointing;
use mantra_fit::posterior_sampling::gibbs::{
    run_gibbs_chains, GibbsChainRun, GibbsSettings, GibbsStart,
};
use mantra_fit::posterior_sampling::nuts::ChainSchedule;
use mantra_fit::posterior_sampling::PosteriorTarget;
use mantra_jobs::Checkpoint;
use mantra_model::RuntimePolicy;
use serde_json::json;

fn schedule(warmup: usize, draws: usize) -> ChainSchedule {
    ChainSchedule {
        seed: 304,
        run: "gibbs-test".into(),
        warmup,
        draws,
    }
}

fn starts(target: &PosteriorTarget, chains: usize) -> Vec<GibbsStart> {
    let base = state(target);
    (0..chains)
        .map(|c| {
            let mut x = base.clone();
            for value in x.iter_mut().take(target.population_dimension()) {
                *value += 0.05 * c as f64;
            }
            GibbsStart::of_state(target, &x).unwrap()
        })
        .collect()
}

/// Every float of a run, as bits.
fn bits(runs: &[GibbsChainRun]) -> Vec<Vec<u64>> {
    runs.iter()
        .map(|run| {
            run.draws
                .iter()
                .flat_map(|draw| {
                    let mut bits: Vec<u64> = draw.population.iter().map(|x| x.to_bits()).collect();
                    for eta in draw.latent.iter().flatten() {
                        bits.extend(eta.iter().map(|x| x.to_bits()));
                    }
                    bits.extend(
                        [
                            draw.parts.likelihood,
                            draw.parts.latent,
                            draw.parts.prior,
                            draw.parts.jacobian,
                        ]
                        .map(f64::to_bits),
                    );
                    bits
                })
                .chain(run.walk_scales.iter().map(|(_, s)| s.to_bits()))
                .collect()
        })
        .collect()
}

#[test]
fn each_block_moves_the_coordinates_it_is_exact_for() {
    let plan = plan_with(|_| {});
    let population = population();
    let policy = RuntimePolicy::default();
    let target = PosteriorTarget::new(
        &plan,
        &population,
        &policy,
        &full_prior(),
        "metropolis-gibbs",
    )
    .unwrap();
    let runs = run_gibbs_chains(
        &target,
        &GibbsSettings::default(),
        &schedule(6, 4),
        &starts(&target, 1),
        false,
        None,
    )
    .unwrap();
    let run = &runs[0];
    // CL, V and Ka are mu-referenced on their fit charts, Omega has an inverse-Wishart: only the
    // residual parameters walk.
    let walked: Vec<&str> = run.walk_scales.iter().map(|(l, _)| l.as_str()).collect();
    assert_eq!(walked.len(), 2, "{walked:?}");
    assert!(walked.iter().all(|l| l.contains("SIGMA")), "{walked:?}");
    for (counts, sweeps) in [(&run.warmup, 6), (&run.sampling, 4)] {
        assert_eq!(counts.omega_exact_draws, sweeps);
        assert_eq!(counts.omega_walk.proposed, 0);
        assert_eq!(counts.mean.proposed, sweeps);
        assert_eq!(counts.walk.proposed, 2 * sweeps);
        assert_eq!(counts.failed(), 0);
    }
    assert!(run.failures.is_empty(), "{:?}", run.failures);
    assert_eq!(run.draws.len(), 4);
    assert!(run.draws.iter().all(|d| d.latent.is_none()));

    // A natural-measure flat on Omega instead: no conjugate draw, so Omega walks, with no data
    // evaluation.
    let mut factors = serde_json::to_value(full_prior()).unwrap()["factors"].clone();
    factors.as_array_mut().unwrap()[5] =
        json!({"kind": "flat", "effects": ["ETA_CL", "ETA_V", "ETA_KA"], "measure": "natural"});
    let target = PosteriorTarget::new(
        &plan,
        &population,
        &policy,
        &prior(factors),
        "metropolis-gibbs",
    )
    .unwrap();
    let runs = run_gibbs_chains(
        &target,
        &GibbsSettings::default(),
        &schedule(4, 2),
        &starts(&target, 1),
        false,
        None,
    )
    .unwrap();
    assert_eq!(runs[0].sampling.omega_exact_draws, 0);
    // Six log-Cholesky coordinates, one proposal each per sweep.
    assert_eq!(runs[0].sampling.omega_walk.proposed, 12);
    assert_eq!(runs[0].walk_scales.len(), 8);
}

/// The residual parameters' walks score predictions held from the state's last evaluation (issue
/// #480): no subject is solved for one.
#[test]
fn a_residual_parameter_s_proposals_solve_no_subject() {
    let plan = plan_with(|_| {});
    let population = population();
    let policy = RuntimePolicy::default();
    let prior = full_prior();
    let target =
        PosteriorTarget::new(&plan, &population, &policy, &prior, "metropolis-gibbs").unwrap();
    let starts = starts(&target, 1);
    let settings = GibbsSettings::default();
    let (runs, recorder) = mantra_engine::telemetry::record(|| {
        run_gibbs_chains(&target, &settings, &schedule(6, 4), &starts, false, None).unwrap()
    });
    let subjects = target.subjects() as u64;
    let solved = recorder.execution().conditional_nll_value_calls;
    let [warmup, sampling] = [&runs[0].warmup, &runs[0].sampling];
    assert_eq!(
        [warmup.walk.proposed, sampling.walk.proposed],
        [2 * 6, 2 * 4]
    );
    // Of the reported passes all but the walks' are solves, and the chain's start is one more.
    let passes: u64 = runs[0].subject_passes(target.subjects()).iter().sum();
    assert_eq!(solved, subjects + passes - 20 * subjects);
    // One reading of every subject after each move of Omega and of the mu-referenced coefficients.
    let moves = [
        warmup.omega_exact_draws + warmup.mean.accepted,
        sampling.omega_exact_draws + sampling.mean.accepted,
    ];
    assert_eq!(runs[0].readings, moves);
}

#[test]
fn gibbs_chains_are_the_same_bits_at_every_thread_count() {
    let plan = plan_with(|_| {});
    let population = population();
    let policy = RuntimePolicy::default();
    let target = PosteriorTarget::new(
        &plan,
        &population,
        &policy,
        &full_prior(),
        "metropolis-gibbs",
    )
    .unwrap();
    let starts = starts(&target, 2);
    let at = |threads: usize| {
        mantra_exec::scope(Some(threads), || {
            run_gibbs_chains(
                &target,
                &GibbsSettings::default(),
                &schedule(8, 6),
                &starts,
                true,
                Some(threads),
            )
        })
        .unwrap()
        .unwrap()
    };
    let one = at(1);
    assert_eq!(bits(&one), bits(&at(2)));
    assert_eq!(bits(&one), bits(&at(8)));
    assert_ne!(bits(&one)[0], bits(&one)[1]);
    let subjects = target.subjects();
    assert!(one[0]
        .draws
        .iter()
        .all(|d| d.latent.as_ref().unwrap().len() == subjects));
}

#[test]
fn an_interrupted_gibbs_run_resumes_from_its_checkpoints_to_the_same_bits() {
    let root = std::env::temp_dir().join(format!("mantra-gibbs-resume-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let plan = plan_with(|_| {});
    let population = population();
    let policy = RuntimePolicy::default();
    let target = PosteriorTarget::new(
        &plan,
        &population,
        &policy,
        &full_prior(),
        "metropolis-gibbs",
    )
    .unwrap();
    let starts = starts(&target, 2);
    let run = |checkpointed: bool| {
        let work = || {
            run_gibbs_chains(
                &target,
                &GibbsSettings::default(),
                &schedule(8, 7),
                &starts,
                true,
                None,
            )
            .unwrap()
        };
        if checkpointed {
            let store = Checkpoint::new(&root, "request").unwrap();
            Checkpointing::new(store, 4).unwrap().install(work)
        } else {
            work()
        }
    };
    let plain = run(false);
    assert_eq!(bits(&run(true)), bits(&plain));
    // 15 sweeps in segments of 4: three full ones and one of 3.
    let segment = |chain: usize, k: usize| {
        root.join(format!(
            "request/metropolis-gibbs/gibbs-test/chain-{chain}/segment-{k}.json"
        ))
    };
    for chain in 0..2 {
        assert!((0..4).all(|k| segment(chain, k).exists()));
    }
    // Chain 0 interrupted in the sampling phase, chain 1 in the warm-up.
    std::fs::remove_file(segment(0, 3)).unwrap();
    for k in 1..4 {
        std::fs::remove_file(segment(1, k)).unwrap();
    }
    let resumed = run(true);
    assert_eq!(bits(&resumed), bits(&plain));
    assert_eq!(resumed, plain);
    let _ = std::fs::remove_dir_all(&root);
}

/// The linear-Gaussian model's posterior, whose population marginal is exact in closed form
/// (`y_i ~ N(D_i theta, D_i Omega D_i' + s^2 I)`): Metropolis-within-Gibbs on the joint against an
/// independent random-walk Metropolis on that marginal, written here from the definitions (the
/// prior included, the inverse-Wishart's log-Cholesky Jacobian `2^q prod L_jj^(q-j+2)` by hand).
/// A Student's t prior on `A` puts the mean step's ratio through a prior that is not Gaussian on
/// the chart (here nearly so where the data put `A`). Every population
/// coordinate's posterior mean agrees within four combined Monte Carlo standard errors.
#[test]
#[ignore = "heavy: run with just check-heavy"]
fn metropolis_gibbs_samples_the_exact_marginal_posterior_of_a_linear_gaussian_model() {
    let plan = linear_gaussian::plan(linear_gaussian::LMM_MODEL);
    let (subjects, population) = linear_gaussian::lmm_data(30);
    let policy = RuntimePolicy::default();
    let document = linear_gaussian_posterior::prior();
    let target =
        PosteriorTarget::new(&plan, &population, &policy, &document, "metropolis-gibbs").unwrap();
    let chains = 4;
    let starts: Vec<GibbsStart> = (0..chains)
        .map(|c| {
            let mut x = target.start().unwrap();
            x[0] += 0.05 * c as f64;
            GibbsStart::of_state(&target, &x).unwrap()
        })
        .collect();
    let gibbs = run_gibbs_chains(
        &target,
        &GibbsSettings::default(),
        &schedule(500, 6000),
        &starts,
        false,
        None,
    )
    .unwrap();
    for run in &gibbs {
        assert_eq!(run.sampling.failed(), 0, "{:?}", run.failures);
    }
    let oracle = linear_gaussian_posterior::marginal_random_walk(&subjects, chains);
    for (index, label) in target.labels().iter().enumerate() {
        let of_gibbs: Vec<Vec<f64>> = gibbs
            .iter()
            .map(|run| run.draws.iter().map(|d| d.population[index]).collect())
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
            (mcse_mean(&of_gibbs).unwrap().powi(2) + mcse_mean(&of_oracle).unwrap().powi(2)).sqrt();
        let difference = (mean(&of_gibbs) - mean(&of_oracle)).abs();
        eprintln!(
            "{label}: gibbs {} oracle {} combined mcse {error}",
            mean(&of_gibbs),
            mean(&of_oracle)
        );
        assert!(
            difference < 4.0 * error,
            "{label}: {difference} against {error}"
        );
    }
}
