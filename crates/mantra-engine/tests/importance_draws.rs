//! Issue #304: the importance sampler's draws, as an EM E-step reads them.
//!
//! A sample grown by appending keeps its prefix bit for bit, skipping a stream reaches the same
//! draw, an iterate is its own stream, and the estimate made from the draws is the evaluation's.
//! With the exact posterior of a linear-Gaussian subject as a normal proposal every weight is the
//! subject's marginal likelihood, so a wrong proposal density, a wrong integrand or a prior counted
//! twice shows as a spread of the log weights.

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_engine::conditional_sampler::subject_whitening;
use mantra_engine::importance_sampling::{
    subject_importance_estimate, DrawStatus, ImportanceKey, ImportanceProposal, ImportanceSettings,
    ProposalSampler, SubjectImportanceDraws,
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

fn settings(draws: usize) -> ImportanceSettings {
    ImportanceSettings {
        draws,
        proposal: ImportanceProposal::StudentT {
            degrees_of_freedom: 4.0,
        },
        proposal_scale: 1.2,
    }
}

const CENTRE: [f64; 2] = [0.3, -0.2];

fn covariance() -> Vec<Vec<f64>> {
    vec![vec![0.5, 0.1], vec![0.1, 0.4]]
}

fn sampler(iteration: usize) -> ProposalSampler {
    let key = ImportanceKey {
        seed: 304,
        run: "test",
        iteration,
    };
    ProposalSampler::new(2, &CENTRE, &covariance(), key, &settings(10), "s1").unwrap()
}

fn draw(sampler: &mut ProposalSampler, count: usize, into: &mut SubjectImportanceDraws) {
    let plan = plan();
    let population = population();
    let whitening = subject_whitening(&plan).unwrap();
    sampler.draw(
        &plan,
        &population.subjects[0],
        &whitening,
        GenericOdeSolverPolicy::default(),
        count,
        into,
    );
}

fn bits(draws: &SubjectImportanceDraws) -> Vec<(Vec<u64>, u64, u64)> {
    draws
        .draws
        .iter()
        .map(|d| {
            (
                d.z.iter().map(|v| v.to_bits()).collect(),
                d.log_weight.to_bits(),
                d.observation.to_bits(),
            )
        })
        .collect()
}

#[test]
fn a_grown_sample_keeps_its_prefix_and_a_skip_reaches_the_same_draw() {
    let mut once = SubjectImportanceDraws::default();
    draw(&mut sampler(0), 15, &mut once);

    let mut grown = SubjectImportanceDraws::default();
    let mut appending = sampler(0);
    draw(&mut appending, 10, &mut grown);
    draw(&mut appending, 5, &mut grown);
    assert_eq!(bits(&once), bits(&grown));

    let mut skipped = sampler(0);
    skipped.skip(10);
    let mut tail = SubjectImportanceDraws::default();
    draw(&mut skipped, 5, &mut tail);
    assert_eq!(bits(&once)[10..], bits(&tail)[..]);

    // Another iterate is another stream.
    let mut other = SubjectImportanceDraws::default();
    draw(&mut sampler(1), 15, &mut other);
    assert_ne!(bits(&once), bits(&other));
}

#[test]
fn the_draws_give_the_evaluations_estimate_and_their_own_proposal_density() {
    let plan = plan();
    let population = population();
    let whitening = subject_whitening(&plan).unwrap();
    let key = ImportanceKey {
        seed: 304,
        run: "test",
        iteration: 0,
    };
    let estimate = subject_importance_estimate(
        &plan,
        &population.subjects[0],
        &whitening,
        &CENTRE,
        &covariance(),
        key,
        &settings(40),
        GenericOdeSolverPolicy::default(),
    )
    .unwrap();
    let mut proposal = sampler(0);
    let mut draws = SubjectImportanceDraws::default();
    draw(&mut proposal, 40, &mut draws);
    assert_eq!(draws.estimate("s1").unwrap(), estimate);

    // Each weight is the integrand over the proposal density the sampler reports for its point.
    let half_log_two_pi = 0.5 * mantra_types::math::ln(2.0 * std::f64::consts::PI);
    for d in &draws.draws {
        assert_eq!(d.status, DrawStatus::Weighted);
        let log_integrand =
            -d.observation - 0.5 * d.z.iter().map(|v| v * v).sum::<f64>() - 2.0 * half_log_two_pi;
        let recomputed = log_integrand - proposal.log_density(&d.z).unwrap();
        assert!(
            (recomputed - d.log_weight).abs() < 1e-12 * (1.0 + d.log_weight.abs()),
            "{recomputed} against {}",
            d.log_weight
        );
    }
    let weights = draws.normalized_weights().unwrap();
    assert!((weights.iter().sum::<f64>() - 1.0).abs() < 1e-14);
}

#[test]
fn every_weight_is_the_marginal_likelihood_under_the_exact_posterior() {
    let plan = plan();
    let population = population();
    let whitening = subject_whitening(&plan).unwrap();
    let reference = LinearGaussianSubject {
        design: TIMES.iter().map(|&t| vec![1.0, t]).collect(),
        y: Y.to_vec(),
    };
    let omega = vec![vec![1.0, 0.05], vec![0.05, 0.04]];
    let point = LinearGaussianPoint {
        theta: vec![10.0, 0.5],
        omega: omega.clone(),
        sigma2: 0.09,
    };
    let (mean, posterior) = reference_linear_gaussian_posterior(&reference, &point);
    // In the whitened coordinates z = L^-1 eta, eta = mean - theta.
    let l11 = omega[0][0].sqrt();
    let l21 = omega[1][0] / l11;
    let l22 = (omega[1][1] - l21 * l21).sqrt();
    let inverse = [[1.0 / l11, 0.0], [-l21 / (l11 * l22), 1.0 / l22]];
    let eta: Vec<f64> = (0..2).map(|j| mean[j] - point.theta[j]).collect();
    let centre: Vec<f64> = (0..2)
        .map(|i| (0..2).map(|j| inverse[i][j] * eta[j]).sum())
        .collect();
    let covariance: Vec<Vec<f64>> = (0..2)
        .map(|i| {
            (0..2)
                .map(|j| {
                    (0..2)
                        .map(|a| {
                            (0..2)
                                .map(|b| inverse[i][a] * posterior[a][b] * inverse[j][b])
                                .sum::<f64>()
                        })
                        .sum()
                })
                .collect()
        })
        .collect();
    let key = ImportanceKey {
        seed: 304,
        run: "exact",
        iteration: 0,
    };
    let exact = ImportanceSettings {
        draws: 50,
        proposal: ImportanceProposal::Normal,
        proposal_scale: 1.0,
    };
    let mut proposal = ProposalSampler::new(2, &centre, &covariance, key, &exact, "s1").unwrap();
    let mut draws = SubjectImportanceDraws::default();
    proposal.draw(
        &plan,
        &population.subjects[0],
        &whitening,
        GenericOdeSolverPolicy::default(),
        50,
        &mut draws,
    );
    let first = draws.draws[0].log_weight;
    let spread = draws
        .draws
        .iter()
        .map(|d| (d.log_weight - first).abs())
        .fold(0.0, f64::max);
    assert!(spread < 1e-9, "log weights spread by {spread}");
    let estimate = draws.estimate("s1").unwrap();
    assert!((estimate.effective_sample_size - 50.0).abs() < 1e-6);
}

#[test]
fn a_proposal_of_the_wrong_dimension_or_with_no_factor_is_refused() {
    let key = ImportanceKey {
        seed: 1,
        run: "test",
        iteration: 0,
    };
    assert!(ProposalSampler::new(3, &CENTRE, &covariance(), key, &settings(10), "s1").is_err());
    let singular = vec![vec![1.0, 1.0], vec![1.0, 1.0]];
    assert!(ProposalSampler::new(2, &CENTRE, &singular, key, &settings(10), "s1").is_err());
    assert!(sampler(0).log_density(&[0.0]).is_err());
    assert!(SubjectImportanceDraws::default().estimate("s1").is_err());
    assert!(SubjectImportanceDraws::default()
        .normalized_weights()
        .is_none());
}
