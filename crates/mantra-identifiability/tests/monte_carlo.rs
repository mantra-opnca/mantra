//! Stochastic path (issue #61): the Monte Carlo expected FIM declares its samples and seed,
//! reproduces under a fixed seed, carries an eigenvalue uncertainty, and an eigenvalue whose
//! interval overlaps a cutoff is `indeterminate` rather than rounded to a side.

mod support;

use mantra_identifiability::*;
use support::*;

const MODEL: &str = include_str!("../../../validation/design_sampling/fixtures/oral.model.json");
const EVENTS: &str = include_str!("../../../validation/design_sampling/fixtures/oral.events.json");

fn mc(samples: usize, seed: u64) -> IdentifiabilityRequest {
    request(OperatorSpec::MonteCarloExpectedFim {
        samples,
        seed,
        interval_half_width_se: 2.0,
    })
}

#[test]
fn fixed_seed_reproduces_and_a_different_seed_changes_the_estimate() {
    let (package, population) = load(MODEL, EVENTS);
    let a = run(&package, &population, &mc(40, 7));
    let b = run(&package, &population, &mc(40, 7));
    let c = run(&package, &population, &mc(40, 8));
    let eig =
        |r: &IdentifiabilityReport| r.points[0].spectrum.as_ref().unwrap().eigenvalues.clone();
    assert_eq!(eig(&a), eig(&b));
    assert_ne!(eig(&a), eig(&c));
    let stochastic = a.operator.stochastic.as_ref().unwrap();
    assert_eq!((stochastic.samples, stochastic.seed), (40, 7));
    // every direction carries an uncertainty and no additive attribution is claimed
    let spectrum = a.points[0].spectrum.as_ref().unwrap();
    assert!(spectrum.directions.iter().all(|d| d.uncertainty.is_some()));
    assert!(a.points[0].contributions.is_empty());
    assert!(a.points[0].contributions_unavailable.is_some());
}

#[test]
fn fewer_samples_than_coordinates_cannot_resolve_the_spectrum() {
    let (package, population) = load(MODEL, EVENTS);
    let report = run(&package, &population, &mc(2, 7));
    assert_eq!(report.state, IdentifiabilityState::Indeterminate);
    assert!(report.points[0]
        .diagnostics
        .iter()
        .any(|d| d.message.contains("cannot resolve")));
}

#[test]
fn every_direction_class_follows_its_uncertainty_interval() {
    // With few samples the interval is wide; the report's class must be exactly what the interval
    // allows, never a side picked by the point estimate alone.
    let (package, population) = load(MODEL, EVENTS);
    for samples in [4, 12, 60] {
        let report = run(&package, &population, &mc(samples, 11));
        let spectrum = report.points[0].spectrum.as_ref().unwrap();
        for direction in &spectrum.directions {
            let expected = classify_eigenvalue(
                direction.eigenvalue,
                direction.uncertainty.unwrap(),
                &spectrum.thresholds,
            );
            assert_eq!(
                direction.class, expected,
                "samples {samples}: {direction:?}"
            );
        }
        eprintln!(
            "samples {samples}: classes {:?}",
            spectrum
                .directions
                .iter()
                .map(|d| d.class)
                .collect::<Vec<_>>()
        );
    }
}
