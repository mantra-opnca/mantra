//! Issue #82, stage 3: parameter recovery for the library distributions through the production
//! optimizers. The data are simulated by the exact family samplers at the true parameters
//! (independently of the fit); each fit starts from a perturbed point (2x-3x off the truth on the
//! residual parameters). Over nine independently simulated datasets the *median* estimate must be
//! within 35% of the truth: a likelihood with a wrong normaliser, a wrong parametrisation of the
//! residual parameter or a wrong derivative pulls the estimates away from it, and an optimizer that
//! never moved would sit at the start.

#[path = "support/library_recovery.rs"]
mod support;

use support::{lag_scenarios, mixed_scenarios, residual_model_scenarios, run, scenarios};

const SEEDS: [u64; 9] = [1, 2, 3, 4, 5, 6, 7, 8, 9];

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(|a, b| a.partial_cmp(b).unwrap());
    values[values.len() / 2]
}

#[test]
#[ignore = "heavy: run with just check-heavy"]
fn library_distributions_recover_their_residual_parameters() {
    recover(scenarios(), &SEEDS);
}

#[test]
#[ignore = "heavy: run with just check-heavy"]
fn count_mixtures_recover_their_weight_and_component_parameters() {
    let counts = mixed_scenarios()
        .into_iter()
        .filter(|s| s.family != "zero_inflated_beta")
        .collect();
    recover(counts, &SEEDS);
}

#[test]
#[ignore = "heavy: run with just check-heavy"]
fn a_continuous_mixture_recovers_through_the_quadrature_metric() {
    // The zero-inflated beta's Fisher weight is a quadrature per record, so it runs on three
    // datasets here (the validation README reports all nine).
    let continuous = mixed_scenarios()
        .into_iter()
        .filter(|s| s.family == "zero_inflated_beta")
        .collect();
    recover(continuous, &SEEDS[..3]);
}

#[test]
#[ignore = "heavy: run with just check-heavy"]
fn observed_lag_chains_recover_their_transition_parameters() {
    // Issue #82, stage 6: data simulated by the chain sampler, refit through the default `Rtr`.
    // A lag-blind likelihood cannot recover the persistence or autoregression it never sees. Five
    // datasets here keeps `just check` quick; the validation README reports all nine.
    recover(lag_scenarios(), &SEEDS[..5]);
}

/// Issues #188/#206: the built-in normal-family residual kinds and the aggregate MBMA kind.
///
/// These had been exercised only by `crates/mantra-fit/examples/residual_model_evidence.rs`, which
/// runs in `just validation` rather than `just check` — so a change that broke the fit for one of
/// them (event-declared `n` did, by leaving aggregate records out of the information crate's
/// linearization) got all the way to the validation run before anything said so. Three datasets
/// here keeps `just check` quick; the validation README reports all nine.
#[test]
#[ignore = "heavy: run with just check-heavy"]
fn residual_models_recover_their_residual_parameters() {
    recover(residual_model_scenarios(), &SEEDS[..3]);
}

fn recover(scenarios: Vec<support::Scenario>, seeds: &[u64]) {
    for scenario in scenarios {
        let fits: Vec<_> = seeds.iter().map(|&seed| run(&scenario, seed)).collect();
        // The strict 1e-5 gradient certificate is not always met on the flat Student-t and beta
        // likelihoods (reported in the validation README); every fit must nonetheless end at a
        // stationary point to within 1e-2.
        for r in fits.iter().flatten() {
            assert!(
                r.final_gradient_norm < 1e-2,
                "{}: fit ended with gradient norm {} after {} iterations",
                scenario.label,
                r.final_gradient_norm,
                r.iterations
            );
        }
        for (index, (id, truth, _, start)) in scenario.residuals.iter().enumerate() {
            let estimates: Vec<f64> = fits.iter().map(|f| f[index].estimate).collect();
            let centre = median(estimates.clone());
            let relative = (centre - truth).abs() / truth.abs();
            println!(
                "{:<42} {:<6} truth {:>7.3}  start {:>7.3}  median estimate {:>8.3}  rel.err {:>5.1}%",
                scenario.label,
                id,
                truth,
                start,
                centre,
                100.0 * relative
            );
            assert!(
                relative < 0.35,
                "{}: {id} median estimate {centre} vs truth {truth} (estimates {estimates:?})",
                scenario.label
            );
        }
    }
}

/// The Monte Carlo score metric is not specific to hidden-Markov chains: a family whose closed-form
/// Fisher weight is `Unsupported` (`skew_normal`'s is a structurally different derivation than the
/// trigamma gap issue #82 stage 8 closed for `beta`/`beta_proportion`/`chi_square` -- see
/// `docs/likelihood-library.md`) now fits through the default `Rtr`, where it used to be refused and
/// had to run under a gradient-only optimizer.
#[test]
fn an_unsupported_information_family_fits_through_the_default_rtr_with_the_monte_carlo_metric() {
    use mantra_fit::OptimizerKind;
    let mut scenario = scenarios()
        .into_iter()
        .find(|s| s.family == "skew_normal")
        .unwrap();
    scenario.optimizer = OptimizerKind::Rtr;
    let mut estimates = Vec::new();
    for seed in [1_u64, 2, 3] {
        let rows = run(&scenario, seed);
        estimates.push(rows[0].estimate);
    }
    estimates.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let median = estimates[1];
    assert!(
        (median - 0.3).abs() / 0.3 < 0.3,
        "median OMEGA_SN {median} (estimates {estimates:?}) against the truth 0.3"
    );
}
