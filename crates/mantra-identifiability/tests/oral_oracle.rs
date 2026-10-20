//! Analytical full-rank fixture (issue #61): the one-compartment oral design's log-chart
//! expected FIM at eta = 0 is `N * sum_t J_t J_t^T / sigma^2` with `J = d C / d log theta`. The
//! oracle differentiates the closed-form concentration by central differences with no MANTRA
//! information code, then takes its eigenvalues with an independent Jacobi routine.

use mantra_types::math;
mod support;

use mantra_identifiability::*;
use mantra_reference::diagnostics::jacobi_eigenvalues_and_vectors;
use support::*;

const MODEL: &str = include_str!("../../../validation/design_sampling/fixtures/oral.model.json");
const EVENTS: &str = include_str!("../../../validation/design_sampling/fixtures/oral.events.json");

fn oracle_eigenvalues(times: &[f64], subjects: usize) -> Vec<f64> {
    let (dose, cl, v, ka, sigma) = (100.0, 4.0, 20.0, 1.2, 0.25);
    let concentration = |p: [f64; 3], t: f64| {
        mantra_reference::one_compartment_oral(
            dose,
            math::exp(p[0]),
            math::exp(p[1]),
            math::exp(p[2]),
            t,
        )
    };
    let base = [math::ln(cl), math::ln(v), math::ln(ka)];
    let h = 1e-6;
    let mut g = vec![vec![0.0; 3]; 3];
    for &t in times {
        let mut jacobian = [0.0; 3];
        for k in 0..3 {
            let (mut up, mut down) = (base, base);
            up[k] += h;
            down[k] -= h;
            jacobian[k] = (concentration(up, t) - concentration(down, t)) / (2.0 * h);
        }
        for i in 0..3 {
            for j in 0..3 {
                g[i][j] += subjects as f64 * jacobian[i] * jacobian[j] / (sigma * sigma);
            }
        }
    }
    let (mut values, _) = jacobi_eigenvalues_and_vectors(&g).unwrap();
    values.sort_by(|a, b| b.partial_cmp(a).unwrap());
    values
}

#[test]
fn eta_zero_spectrum_matches_the_closed_form_oracle() {
    let (package, population) = load(MODEL, EVENTS);
    let subjects = population.subjects.len();
    let report = run(
        &package,
        &population,
        &request(OperatorSpec::EtaZeroExpectedFim),
    );
    let spectrum = report.points[0].spectrum.as_ref().unwrap();
    let oracle = oracle_eigenvalues(&[2.0, 6.0, 12.0], subjects);
    assert_eq!(spectrum.eigenvalues.len(), 3);
    for (got, want) in spectrum.eigenvalues.iter().zip(&oracle) {
        assert!(
            (got - want).abs() <= 1e-5 * want.abs().max(1.0),
            "{got} vs {want}"
        );
    }
    assert_eq!(
        report.state,
        IdentifiabilityState::LocallyIdentifiedAtTestedPoints
    );
    assert_eq!(spectrum.numerical_rank, 3);
    assert_eq!(
        report.points[0].record_counts.get("observed").copied(),
        Some(3 * subjects)
    );
    assert!(report.points[0].decomposition_closure_error.unwrap() < 1e-9);
}

#[test]
fn removing_the_late_samples_keeps_only_the_oracle_predicted_rank() {
    // One observation time gives a rank-one information matrix for any number of subjects: the
    // design alone cannot separate CL, V and Ka.
    let events = single_time_events(EVENTS, 2.0);
    let (package, population) = load(MODEL, &events);
    let report = run(
        &package,
        &population,
        &request(OperatorSpec::EtaZeroExpectedFim),
    );
    let point = &report.points[0];
    let spectrum = point.spectrum.as_ref().unwrap();
    assert_eq!(spectrum.numerical_rank, 1);
    assert_eq!(spectrum.null_dimension, 2);
    assert_eq!(
        report.state,
        IdentifiabilityState::LocallyUnidentifiableUnderDesign
    );
    assert_eq!(point.null_combinations.len(), 2);
    // closed form: the single informed direction is the gradient of C(t) in the log chart
    let oracle = oracle_eigenvalues(&[2.0], population.subjects.len());
    assert!((spectrum.eigenvalues[0] - oracle[0]).abs() <= 1e-5 * oracle[0]);
}

/// Keep only the first observation at `time` in every subject (and all dose records).
pub fn single_time_events(events: &str, time: f64) -> String {
    let mut document: serde_json::Value = serde_json::from_str(events).unwrap();
    let records = document["records"].as_array_mut().unwrap();
    records.retain(|r| r["kind"] != "observation" || r["time"].as_f64() == Some(time));
    document.to_string()
}
