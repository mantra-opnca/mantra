//! Issue #54: the conditional sampler draws from `p(eta | y)`.
//!
//! On a linear-Gaussian model the conditional distribution is Gaussian in closed form
//! (`mantra-reference`'s `em.rs`), so the chains' moments have an exact target. A sampler with a
//! wrong acceptance ratio (the prior counted twice in the independence kernel, or left out of a
//! walk) fails the moment test by many standard errors.

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_engine::chain_diagnostics::{batch_means_error, split_r_hat};
use mantra_engine::conditional_sampler::{
    subject_whitening, ConditionalChain, SweepKey, SweepSettings, KERNELS,
};
use mantra_model::{load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy};
use mantra_reference::em::{
    reference_linear_gaussian_posterior, LinearGaussianPoint, LinearGaussianSubject,
};
use serde_json::json;
use std::path::PathBuf;

const TIMES: [f64; 4] = [0.5, 1.0, 2.0, 4.0];
const Y: [f64; 4] = [11.9, 12.4, 13.6, 15.1];

fn plan() -> ExecutableModelPlan {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../validation/design_information/fixtures/lmm.model.json");
    load_model_package(&std::fs::read(path).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn population() -> SegmentedPopulation {
    let records: Vec<_> = TIMES
        .iter()
        .zip(Y)
        .enumerate()
        .map(|(row, (t, y))| {
            json!({"subject": "s1", "time": t, "order": null, "source_row": row,
                   "kind": "observation", "value": y})
        })
        .collect();
    let document = json!({"schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"}, "records": records});
    let events = load_event_document(&serde_json::to_vec(&document).unwrap()).unwrap();
    compile_event_document(&events.document).unwrap()
}

/// `chains` chains of `sweeps` kept sweeps after `adaptation` adapting ones: per chain, the
/// latent vectors.
fn run(
    seed: u64,
    chains: usize,
    adaptation: usize,
    sweeps: usize,
) -> (Vec<Vec<Vec<f64>>>, Vec<ConditionalChain>) {
    let plan = plan();
    let population = population();
    let subject = &population.subjects[0];
    let whitening = subject_whitening(&plan).unwrap();
    let solver = GenericOdeSolverPolicy::default();
    let mut draws = Vec::new();
    let mut states = Vec::new();
    for chain_index in 0..chains {
        let mut chain =
            ConditionalChain::start(&plan, subject, &whitening, vec![0.0, 0.0], solver).unwrap();
        let mut kept = Vec::new();
        for iteration in 0..adaptation + sweeps {
            let settings = SweepSettings {
                adapt: iteration < adaptation,
                ..SweepSettings::default()
            };
            let key = SweepKey {
                seed,
                run: "test",
                iteration,
                chain: chain_index,
            };
            chain.sweep(&plan, subject, &whitening, key, &settings, solver);
            if iteration >= adaptation {
                kept.push(chain.eta(&whitening));
            }
        }
        draws.push(kept);
        states.push(chain);
    }
    (draws, states)
}

#[test]
fn the_chains_have_the_exact_posterior_moments_of_a_linear_gaussian_subject() {
    let reference = LinearGaussianSubject {
        design: TIMES.iter().map(|&t| vec![1.0, t]).collect(),
        y: Y.to_vec(),
    };
    let point = LinearGaussianPoint {
        theta: vec![10.0, 0.5],
        omega: vec![vec![1.0, 0.05], vec![0.05, 0.04]],
        sigma2: 0.09,
    };
    let (mean, covariance) = reference_linear_gaussian_posterior(&reference, &point);
    let (draws, states) = run(54, 4, 200, 4000);

    for j in 0..2 {
        let series: Vec<Vec<f64>> = draws
            .iter()
            .map(|chain| chain.iter().map(|eta| eta[j]).collect())
            .collect();
        let n: usize = series.iter().map(Vec::len).sum();
        let got = series.iter().flatten().sum::<f64>() / n as f64;
        let (standard_error, effective) = batch_means_error(&series, 20).unwrap();
        let expected = mean[j] - point.theta[j];
        assert!(
            (got - expected).abs() < 5.0 * standard_error,
            "eta[{j}]: mean {got} against {expected}, standard error {standard_error}"
        );
        // The error is small enough for the test to see a wrong target: the posterior standard
        // deviation is many standard errors.
        assert!(standard_error < 0.1 * covariance[j][j].sqrt());
        assert!(effective > 400.0, "effective sample size {effective}");
        let r_hat = split_r_hat(&series).unwrap();
        assert!(r_hat < 1.05, "split R-hat {r_hat}");
    }
    let all: Vec<&Vec<f64>> = draws.iter().flatten().collect();
    let n = all.len() as f64;
    let centre: Vec<f64> = (0..2)
        .map(|j| all.iter().map(|eta| eta[j]).sum::<f64>() / n)
        .collect();
    for a in 0..2 {
        for b in 0..2 {
            let got = all
                .iter()
                .map(|eta| (eta[a] - centre[a]) * (eta[b] - centre[b]))
                .sum::<f64>()
                / (n - 1.0);
            let scale = (covariance[a][a] * covariance[b][b]).sqrt();
            assert!(
                (got - covariance[a][b]).abs() < 0.08 * scale,
                "covariance[{a}][{b}]: {got} against {}",
                covariance[a][b]
            );
        }
    }
    // Every kernel proposed and accepted, and none failed.
    for chain in &states {
        for (kernel, counts) in KERNELS.iter().zip(&chain.counts) {
            assert!(counts.proposed > 0 && counts.accepted > 0, "{kernel}");
            assert_eq!(counts.failed, 0, "{kernel}");
        }
        let walk = chain.counts[1].acceptance().unwrap();
        assert!(walk > 0.15 && walk < 0.7, "random-walk acceptance {walk}");
    }
}

#[test]
fn a_chain_is_a_function_of_its_key_alone() {
    // The same key gives the same bits whatever ran before it; another seed or another chain
    // index gives another chain.
    let (first, first_states) = run(7, 2, 20, 30);
    let (again, again_states) = run(7, 2, 20, 30);
    assert_eq!(first, again);
    assert_eq!(first_states, again_states);
    assert_ne!(first[0], first[1]);
    let (other, _) = run(8, 1, 20, 30);
    assert_ne!(first[0], other[0]);
}

#[test]
fn a_state_keeps_its_latent_vector_when_the_factor_changes() {
    let plan = plan();
    let population = population();
    let subject = &population.subjects[0];
    let whitening = subject_whitening(&plan).unwrap();
    let solver = GenericOdeSolverPolicy::default();
    let mut chain =
        ConditionalChain::start(&plan, subject, &whitening, vec![0.7, -0.3], solver).unwrap();
    let eta = chain.eta(&whitening);
    let other = mantra_engine::prior_whitening::PriorWhitening::single(vec![
        vec![2.0, 0.0],
        vec![0.3, 0.5],
    ])
    .unwrap();
    chain.rebase(&whitening, &other).unwrap();
    let moved = chain.eta(&other);
    for j in 0..2 {
        assert!((eta[j] - moved[j]).abs() < 1e-14);
    }
    assert!(
        ConditionalChain::start(&plan, subject, &whitening, vec![0.0], solver).is_err(),
        "a state of the wrong dimension is refused"
    );
}
