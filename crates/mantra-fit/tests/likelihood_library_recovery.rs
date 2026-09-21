//! Issue #82, stage 3: parameter recovery for the library distributions through the production
//! optimizers. The data are simulated by the exact family samplers at the true parameters
//! (independently of the fit); each fit starts from a perturbed point (2x-3x off the truth on the
//! residual parameters). Over nine independently simulated datasets the *median* estimate must be
//! within 35% of the truth: a likelihood with a wrong normaliser, a wrong parametrisation of the
//! residual parameter or a wrong derivative pulls the estimates away from it, and an optimizer that
//! never moved would sit at the start.

#[path = "support/library_recovery.rs"]
mod support;

use support::{run, scenarios};

const SEEDS: [u64; 9] = [1, 2, 3, 4, 5, 6, 7, 8, 9];

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(|a, b| a.partial_cmp(b).unwrap());
    values[values.len() / 2]
}

#[test]
fn library_distributions_recover_their_residual_parameters() {
    for scenario in scenarios() {
        let fits: Vec<_> = SEEDS.iter().map(|&seed| run(&scenario, seed)).collect();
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
            let relative = (centre - truth).abs() / truth;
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
