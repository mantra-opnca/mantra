//! Issue #82, stage 3: evidence for the built-in distribution library.
//!
//! Writes `validation/likelihood_library/reports/evidence.json` (`--mode full`) or
//! `evidence_smoke.json` beside it (`--mode smoke`, the default): per-family accuracy against scipy
//! and the independent oracle, AD derivative errors through fourth order, normalisation residuals,
//! closed-form Fisher-weight checks, sampler goodness of fit, the family coverage matrix, density
//! curves and sampler histograms for the figures, and parameter-recovery fits through the production
//! optimizers. `validation/scripts/plot_likelihood_library.py` renders the figures and README tables
//! from this file; nothing in the README is typed by hand.

use mantra_types::math;
#[path = "../../mantra-engine/tests/support/library_grid.rs"]
mod grid;
#[path = "../tests/support/library_recovery.rs"]
mod recovery;

use grid::*;
use mantra_engine::distribution_sampler::sample_distribution;
use mantra_engine::rng::KeyedRng;
use mantra_model::distributions::build;
use mantra_model::{DistributionFamily as F, ExpectedInformationSupport, ParameterLink};
use serde_json::{json, Value};
use std::collections::BTreeMap;

const FULL_SAMPLER_DRAWS: usize = 200_000;
const SMOKE_SAMPLER_DRAWS: usize = 25_000;
const FULL_RECOVERY_SEEDS: [u64; 9] = [1, 2, 3, 4, 5, 6, 7, 8, 9];
const SMOKE_RECOVERY_SEEDS: [u64; 2] = [1, 2];

fn support_text(family: F) -> &'static str {
    match family {
        F::Normal
        | F::StudentT
        | F::Cauchy
        | F::DoubleExponential
        | F::Logistic
        | F::Gumbel
        | F::SkewNormal => "real line",
        F::Lognormal
        | F::Gamma
        | F::GammaMean
        | F::InvGamma
        | F::ChiSquare
        | F::Weibull
        | F::WeibullPh
        | F::Gompertz
        | F::LogLogistic
        | F::Frechet
        | F::Rayleigh => "y > 0",
        F::Exponential => "y >= 0",
        F::Pareto => "y >= y_min",
        F::Beta | F::BetaProportion => "0 < y < 1",
        F::Poisson | F::NegBinomial2 | F::Geometric => "integer y >= 0",
        F::Binomial | F::BetaBinomial => "integer 0 <= y <= n",
        F::Bernoulli => "y in {0, 1}",
        F::ShiftedBinomial => "integer 1 <= y <= n + 1",
        F::DiscreteUniform => "integer lower <= y <= upper",
        F::OrderedLogistic => "integer 1 <= y <= K",
    }
}

fn sampler_text(family: F) -> &'static str {
    match family {
        F::Normal | F::Lognormal => "Box-Muller normal",
        F::StudentT => "normal / sqrt(chi-square / nu)",
        F::Cauchy
        | F::DoubleExponential
        | F::Logistic
        | F::Gumbel
        | F::Weibull
        | F::WeibullPh
        | F::Gompertz
        | F::LogLogistic
        | F::Frechet
        | F::Rayleigh
        | F::Pareto
        | F::Exponential => "inverse CDF",
        F::SkewNormal => "Azzalini construction",
        F::Gamma | F::GammaMean | F::InvGamma | F::ChiSquare => "Marsaglia-Tsang gamma",
        F::Beta | F::BetaProportion => "gamma ratio",
        F::Poisson => "Knuth / Ahrens-Dieter gamma splitting",
        F::NegBinomial2 => "gamma-Poisson mixture",
        F::Binomial => "Knuth beta splitting",
        F::Bernoulli | F::DiscreteUniform => "uniform inversion",
        F::BetaBinomial => "beta-binomial mixture",
        F::Geometric => "inverse CDF",
        F::ShiftedBinomial => "1 + Knuth beta splitting",
        F::OrderedLogistic => "latent logistic + cutpoints",
    }
}

fn density_curve(case: &Case, points: usize) -> Value {
    let built = build(case.family, &bindings(case, None)).unwrap();
    let density = |y: f64| {
        eval(&built.observed_nll, case, 0.0, Some(y), None)
            .map(|nll| math::exp(-nll))
            .unwrap_or(f64::NAN)
    };
    let (lo, hi) = (
        case.y.iter().cloned().fold(f64::INFINITY, f64::min),
        case.y.iter().cloned().fold(f64::NEG_INFINITY, f64::max),
    );
    let xs: Vec<f64> = if case.family.is_discrete() {
        case.y.clone()
    } else {
        let span = hi - lo;
        (0..points)
            .map(|i| lo - 0.05 * span + 1.1 * span * i as f64 / (points - 1) as f64)
            .collect()
    };
    let ys: Vec<Value> = xs
        .iter()
        .map(|&x| {
            let v = density(x);
            if v.is_finite() {
                json!(v)
            } else {
                Value::Null
            }
        })
        .collect();
    json!({
        "y": xs,
        "production": ys,
        "scipy_y": case.y,
        "scipy": case.logpdf.iter().map(|l| math::exp(*l)).collect::<Vec<_>>(),
    })
}

fn histogram(case: &Case, bins: usize, draws_count: usize) -> Value {
    let canonical = canonical(case);
    let mut rng = KeyedRng::new(11, Some("histogram"), 0, "S", case.family.name());
    let draws: Vec<f64> = (0..draws_count)
        .map(|_| sample_distribution(case.family, &canonical, &mut rng).unwrap())
        .collect();
    let built = build(case.family, &bindings(case, None)).unwrap();
    let density = |y: f64| {
        eval(&built.observed_nll, case, 0.0, Some(y), None)
            .map(|nll| math::exp(-nll))
            .unwrap_or(0.0)
    };
    if case.family.is_discrete() {
        let max = draws.iter().cloned().fold(0.0, f64::max) as usize;
        let mut counts = vec![0.0; max + 1];
        for d in &draws {
            counts[*d as usize] += 1.0 / draws.len() as f64;
        }
        json!({
            "discrete": true,
            "x": (0..=max).map(|k| k as f64).collect::<Vec<_>>(),
            "empirical": counts,
            "theory": (0..=max).map(|k| density(k as f64)).collect::<Vec<_>>(),
        })
    } else {
        let mut sorted = draws.clone();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let lo = sorted[sorted.len() / 200];
        let hi = sorted[sorted.len() - 1 - sorted.len() / 200];
        let width = (hi - lo) / bins as f64;
        let mut counts = vec![0.0; bins];
        for d in &draws {
            if *d >= lo && *d < hi {
                counts[((d - lo) / width) as usize] += 1.0 / (draws.len() as f64 * width);
            }
        }
        let centres: Vec<f64> = (0..bins).map(|i| lo + (i as f64 + 0.5) * width).collect();
        json!({
            "discrete": false,
            "x": centres,
            "empirical": counts,
            "theory": centres.iter().map(|&x| density(x)).collect::<Vec<_>>(),
        })
    }
}

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(|a, b| a.partial_cmp(b).unwrap());
    values[values.len() / 2]
}

fn quantile(values: &[f64], q: f64) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    sorted[((sorted.len() - 1) as f64 * q).round() as usize]
}

fn main() {
    let mut mode = String::from("smoke");
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--mode" => mode = args.next().expect("--mode expects smoke|full"),
            other => panic!("unknown argument '{other}'"),
        }
    }
    assert!(
        mode == "smoke" || mode == "full",
        "--mode expects smoke|full, got '{mode}'"
    );
    let (sampler_draws, recovery_seeds, histogram_draws): (usize, &[u64], usize) =
        if mode == "smoke" {
            (SMOKE_SAMPLER_DRAWS, &SMOKE_RECOVERY_SEEDS, 10_000)
        } else {
            (FULL_SAMPLER_DRAWS, &FULL_RECOVERY_SEEDS, 100_000)
        };

    let cases = cases();
    let mut families: BTreeMap<&'static str, Value> = BTreeMap::new();
    let mut curves = BTreeMap::new();
    let mut histograms = BTreeMap::new();
    for case in &cases {
        let name = case.family.name();
        let production = production_errors(case);
        let ad = ad_errors(case);
        let normalisation = normalisation_residual(case);
        let fisher = fisher_checks(case);
        let sampler = sampler_check(case, sampler_draws);
        let fisher_max = fisher
            .iter()
            .map(|c| (c.weight - c.expected).abs() / c.expected.abs().max(1.0))
            .fold(0.0, f64::max);
        let entry = families.entry(name).or_insert_with(|| {
            json!({
                "family": name,
                "parameters": [],
                "support": support_text(case.family),
                "sampler": sampler_text(case.family),
                "cases": 0,
                "nll_vs_scipy": 0.0, "nll_vs_reference": 0.0,
                "censored_vs_scipy": null, "right_vs_scipy": null,
                "interval_vs_scipy": null, "mean_vs_scipy": null,
                "ad_error": [0.0, 0.0, 0.0, 0.0, 0.0],
                "normalisation": 0.0,
                "fisher": {"closed_form": [], "unsupported": [], "max_relative_error": null},
                "sampler_statistic": 0.0, "sampler_limit": sampler.limit,
                "sampler_statistic_name": sampler.statistic_name,
            })
        });
        let max = |slot: &mut Value, v: f64| {
            *slot = json!(slot.as_f64().unwrap_or(0.0).max(v));
        };
        entry["cases"] = json!(entry["cases"].as_u64().unwrap() + 1);
        max(&mut entry["nll_vs_scipy"], production.nll_vs_scipy);
        max(&mut entry["nll_vs_reference"], production.nll_vs_reference);
        if let Some(v) = production.censored_vs_scipy {
            max(&mut entry["censored_vs_scipy"], v);
        }
        if let Some(v) = production.right_vs_scipy {
            max(&mut entry["right_vs_scipy"], v);
        }
        if let Some(v) = production.interval_vs_scipy {
            max(&mut entry["interval_vs_scipy"], v);
        }
        if let Some(v) = production.mean_vs_scipy {
            max(&mut entry["mean_vs_scipy"], v);
        }
        if let Some(errors) = ad {
            let current: Vec<f64> = entry["ad_error"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap())
                .collect();
            entry["ad_error"] = json!(current
                .iter()
                .zip(errors)
                .map(|(a, b)| a.max(b))
                .collect::<Vec<_>>());
        } else {
            entry["ad_error"] = Value::Null;
        }
        max(&mut entry["normalisation"], normalisation);
        max(&mut entry["sampler_statistic"], sampler.statistic);
        entry["parameters"] = json!(specs(case)
            .iter()
            .map(|s| s.name.clone())
            .collect::<Vec<_>>());
        // Fisher coverage per prediction-bindable parameter.
        let mut closed = Vec::new();
        let mut unsupported = Vec::new();
        for spec in specs(case).iter().filter(|s| !s.constant_only) {
            let built = build(
                case.family,
                &bindings(case, Some((&spec.name, ParameterLink::Identity))),
            )
            .unwrap();
            match built.expected_information() {
                ExpectedInformationSupport::ClosedForm => closed.push(spec.name.clone()),
                _ => unsupported.push(spec.name.clone()),
            }
        }
        entry["fisher"]["closed_form"] = json!(closed);
        entry["fisher"]["unsupported"] = json!(unsupported);
        let previous = entry["fisher"]["max_relative_error"]
            .as_f64()
            .unwrap_or(0.0);
        if !fisher.is_empty() {
            entry["fisher"]["max_relative_error"] = json!(previous.max(fisher_max));
        }
        let built = build(case.family, &bindings(case, None)).unwrap();
        entry["has_censoring"] = json!(
            built.censored_nll.is_some()
                && built.right_censored_nll.is_some()
                && built.interval_censored_nll.is_some()
        );
        entry["has_mean"] = json!(built.expected_observation.is_some());
        if !curves.contains_key(name) {
            curves.insert(name, density_curve(case, 240));
            histograms.insert(name, histogram(case, 60, histogram_draws));
        }
    }

    // Parameter recovery through the production optimizers.
    let mut recovery = Vec::new();
    for scenario in recovery::scenarios() {
        let fits: Vec<_> = recovery_seeds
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
            recovery.push(json!({
                "scenario": scenario.label,
                "family": scenario.family,
                "optimizer": format!("{:?}", scenario.optimizer),
                "parameter": id,
                "truth": truth,
                "start": start,
                "estimates": estimates,
                "median": median(estimates.clone()),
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
        "schema": "mantra.likelihood-library-evidence/v1",
        "mode": mode,
        "scipy_grid_cases": cases.len(),
        "sampler_draws": sampler_draws,
        "families": F::ALL.iter().map(|f| families.get(f.name()).cloned().unwrap()).collect::<Vec<_>>(),
        "curves": curves,
        "histograms": histograms,
        "recovery": recovery,
    });
    // A smoke run writes only the smoke-marked report, never the full study's (issue #273).
    let out = std::path::Path::new(if mode == "smoke" {
        "validation/likelihood_library/reports/evidence_smoke.json"
    } else {
        "validation/likelihood_library/reports/evidence.json"
    });
    std::fs::create_dir_all(out.parent().unwrap()).unwrap();
    std::fs::write(out, serde_json::to_string_pretty(&report).unwrap() + "\n").unwrap();
    println!(
        "wrote {}: {} families, {} grid cases, {} recovery rows",
        out.display(),
        F::ALL.len(),
        cases.len(),
        report["recovery"].as_array().unwrap().len()
    );
}
