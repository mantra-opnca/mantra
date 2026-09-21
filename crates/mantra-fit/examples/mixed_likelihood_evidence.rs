//! Issue #82, stage 5: evidence for the mixture / inflation likelihoods.
//!
//! Writes `validation/mixed_likelihoods/reports/evidence.json`: per scenario the accuracy of the production
//! expressions against scipy and the independent oracle, AD derivative errors through fourth order,
//! normalisation residuals, the exact Fisher weight against the oracle's expected score squared,
//! sampler goodness of fit with a swapped-weight negative control, probability curves and sampler
//! histograms for the figures, the Fisher weight over a range of predictions, and parameter recovery
//! through the default `Rtr` optimizer. `validation/scripts/plot_mixed_likelihoods.py` renders the figures and
//! README tables from this file; nothing in the README is typed by hand.

#[path = "../../mantra-engine/tests/support/mixed_likelihood_grid.rs"]
mod grid;
#[path = "../tests/support/library_recovery.rs"]
mod recovery;

use grid::*;
use mantra_model::{MixedComponent, MixedWeight, ResidualError};
use serde_json::{json, Value};

const SAMPLER_DRAWS: usize = 200_000;
const RECOVERY_SEEDS: [u64; 9] = [1, 2, 3, 4, 5, 6, 7, 8, 9];

fn quantile(values: &[f64], q: f64) -> f64 {
    let mut v = values.to_vec();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[((v.len() - 1) as f64 * q).round() as usize]
}

fn describe(scenario: &Scenario) -> Vec<String> {
    scenario
        .components
        .iter()
        .map(|component| match component {
            MixedComponent::Distribution {
                family,
                exclude,
                weight,
                ..
            } => format!(
                "{}{}{}",
                family.name(),
                if exclude.is_empty() {
                    String::new()
                } else {
                    format!(" excluding {exclude:?}")
                },
                weight_text(weight)
            ),
            MixedComponent::PointMass { value, weight } => {
                format!("point mass at {value}{}", weight_text(weight))
            }
        })
        .collect()
}

fn weight_text(weight: &Option<MixedWeight>) -> String {
    let short = |id: &mantra_types::SemanticId| id.0.trim_start_matches("P_").to_string();
    match weight {
        None => " (reference, logit = 0)".into(),
        Some(MixedWeight::Residual { id }) => format!(" (logit = {})", short(id)),
        Some(MixedWeight::Constant { value }) => format!(" (logit = {value})"),
        Some(MixedWeight::LinearInPrediction {
            intercept,
            slope,
            transform,
        }) => format!(
            " (logit = {} + {} * {}pred)",
            short(intercept),
            short(slope),
            match transform {
                mantra_model::PredictionTransform::Identity => "",
                mantra_model::PredictionTransform::Log => "ln ",
            }
        ),
    }
}

/// A flipped-weight copy of the parameters for the sampler negative control: every weight logit
/// (`logit_*`, `a`, `b`) negated.
fn swapped(scenario: &Scenario) -> Params {
    scenario
        .params
        .iter()
        .map(|(id, v)| {
            let weight = id.0.starts_with("P_logit") || id.0 == "P_a" || id.0 == "P_b";
            (id.clone(), if weight { -v } else { *v })
        })
        .collect()
}

fn main() {
    let scipy = scipy_cases();
    let mut scenario_rows = Vec::new();
    let mut curves = Vec::new();
    for s in scenarios() {
        let (_, y, logp, mean) = scipy.iter().find(|(name, ..)| name == s.name).unwrap();
        let (nll_vs_scipy, mean_vs_scipy) = scipy_errors(&s, y, logp, *mean);
        let (nll_vs_oracle, mean_vs_oracle) = oracle_errors(&s);
        let ad_prediction = ad_errors(&s, None);
        let ad_residual = ad_errors(&s, Some(s.wrt));
        let normalisation = normalisation_residual(&s);
        let fisher = production_fisher_weight(&s);
        let fisher_oracle = oracle_expected_score_squared(&s);
        let sampler = sampler_check(&s, &s.params, SAMPLER_DRAWS);
        let control = sampler_check(&s, &swapped(&s), SAMPLER_DRAWS);
        let ResidualError::Custom(custom) = compile(&s, &s.params) else {
            panic!("a mixture compiles to a custom likelihood")
        };
        scenario_rows.push(json!({
            "name": s.name,
            "description": s.description,
            "components": describe(&s),
            "support": match s.sample {
                Sample::Discrete => "counts",
                Sample::Unit => "(0, 1) plus atoms",
                Sample::PositiveLine => "positive half line plus atoms",
            },
            "weights": weights(&s, &s.params),
            "nll_vs_scipy": nll_vs_scipy,
            "mean_vs_scipy": mean_vs_scipy,
            "nll_vs_oracle": nll_vs_oracle,
            "mean_vs_oracle": mean_vs_oracle,
            "normalisation": normalisation,
            "ad_prediction": ad_prediction,
            "ad_residual": ad_residual,
            "ad_residual_parameter": s.wrt,
            "fisher_weight": fisher,
            "fisher_weight_oracle": fisher_oracle,
            "fisher_relative_error": rel(fisher, fisher_oracle),
            "expected_information": format!("{:?}", custom.expected_information),
            "sampler": {
                "statistic": sampler.statistic_name,
                "value": sampler.statistic,
                "limit": sampler.limit,
                "control_value": control.statistic,
            },
        }));

        // Probability curve: the grid for counts, a dense interior grid plus atoms otherwise.
        let interior: Vec<f64> = match s.sample {
            Sample::Discrete => s.grid.clone(),
            Sample::Unit => (1..200).map(|i| f64::from(i) / 200.0).collect(),
            Sample::PositiveLine => (1..240).map(|i| f64::from(i) * 0.03).collect(),
        };
        let draws = sampler_draws(&s, &s.params, SAMPLER_DRAWS);
        let histogram: Value = match s.sample {
            Sample::Discrete => {
                let upper = s.grid.iter().cloned().fold(0.0, f64::max);
                json!({"kind": "counts", "y": s.grid, "observed": s.grid.iter().map(|&k| {
                    draws.iter().filter(|&&d| d == k).count() as f64 / draws.len() as f64
                }).collect::<Vec<_>>(), "upper": upper})
            }
            _ => {
                let (lo, hi, bins) = match s.sample {
                    Sample::Unit => (0.0, 1.0, 40usize),
                    _ => (0.0, 7.2, 40usize),
                };
                let width = (hi - lo) / bins as f64;
                let interior_draws: Vec<f64> = draws
                    .iter()
                    .copied()
                    .filter(|d| !s.atoms.contains(d))
                    .collect();
                let mut counts = vec![0.0; bins];
                for d in &interior_draws {
                    if *d >= lo && *d < hi {
                        counts[((d - lo) / width) as usize] += 1.0;
                    }
                }
                json!({"kind": "density", "lo": lo, "width": width,
                       "density": counts.iter().map(|c| c / (draws.len() as f64 * width)).collect::<Vec<_>>(),
                       "atom_fractions": s.atoms.iter().map(|a| {
                           draws.iter().filter(|&&d| d == *a).count() as f64 / draws.len() as f64
                       }).collect::<Vec<_>>()})
            }
        };
        // The Fisher weight over a range of predictions, production against the oracle.
        let predictions: Vec<f64> = (0..13)
            .map(|i| s.prediction + (f64::from(i) - 6.0) * 0.25)
            .collect();
        let fisher_curve: Vec<Value> = predictions
            .iter()
            .filter_map(|&p| {
                let production = production_fisher_weight_at(&s, p);
                let oracle = oracle_expected_score_squared_at(&s, p);
                (production.is_finite() && oracle.is_finite())
                    .then(|| json!({"prediction": p, "production": production, "oracle": oracle}))
            })
            .collect();
        curves.push(json!({
            "name": s.name,
            "interior": interior,
            "production": interior.iter().map(|&y| production_probability(&s, y)).collect::<Vec<_>>(),
            "oracle": interior.iter().map(|&y| oracle_probability(&s, y)).collect::<Vec<_>>(),
            "atoms": s.atoms,
            "atom_production": s.atoms.iter().map(|&a| production_probability(&s, a)).collect::<Vec<_>>(),
            "atom_oracle": s.atoms.iter().map(|&a| oracle_probability(&s, a)).collect::<Vec<_>>(),
            "histogram": histogram,
            "fisher_curve": fisher_curve,
        }));
    }

    let mut recovery_rows = Vec::new();
    for scenario in recovery::mixed_scenarios() {
        let fits: Vec<_> = RECOVERY_SEEDS
            .iter()
            .map(|&seed| recovery::run(&scenario, seed))
            .collect();
        let converged = fits.iter().filter(|f| f[0].converged).count();
        let max_gradient = fits
            .iter()
            .map(|f| f[0].final_gradient_norm)
            .fold(0.0, f64::max);
        for (index, (id, truth, _, start)) in scenario.residuals.iter().enumerate() {
            let estimates: Vec<f64> = fits.iter().map(|f| f[index].estimate).collect();
            recovery_rows.push(json!({
                "scenario": scenario.label,
                "family": scenario.family,
                "optimizer": format!("{:?}", scenario.optimizer),
                "parameter": id,
                "truth": truth,
                "start": start,
                "estimates": estimates,
                "median": quantile(&estimates, 0.5),
                "q25": quantile(&estimates, 0.25),
                "q75": quantile(&estimates, 0.75),
                "converged": converged,
                "fits": fits.len(),
                "max_final_gradient_norm": max_gradient,
                "subjects": recovery::SUBJECTS,
                "observations": recovery::SUBJECTS * recovery::TIMES.len(),
            }));
        }
    }

    let report = json!({
        "schema": "mantra.mixed-likelihood-evidence/v1",
        "scipy_grid_cases": scipy.len(),
        "sampler_draws": SAMPLER_DRAWS,
        "scenarios": scenario_rows,
        "curves": curves,
        "recovery": recovery_rows,
    });
    let out = std::path::Path::new("validation/mixed_likelihoods/reports/evidence.json");
    std::fs::create_dir_all(out.parent().unwrap()).unwrap();
    std::fs::write(out, serde_json::to_string_pretty(&report).unwrap() + "\n").unwrap();
    println!(
        "wrote {}: {} scenarios, {} recovery rows",
        out.display(),
        scenarios().len(),
        recovery_rows.len()
    );
}
