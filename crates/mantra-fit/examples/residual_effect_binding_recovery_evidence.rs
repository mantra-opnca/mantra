//! Issue #81 axis 3 (phases 4a/4b/11): parameter recovery for both residual-effect-binding
//! variants, fit end to end via the default `Rtr` optimizer, each with a naive control.
//!
//! Writes `validation/nested_random_effects/reports/residual_effect_binding_recovery_evidence_
//! {smoke,full}.json` (`--mode smoke` or `--mode full`, or an explicit `--output PATH`):
//!
//! - **variant_a** — the dual-purpose case: `ETA_CL` drives both clearance *and* (via the binding)
//!   `SIGMA_PROP`, the between-study residual-heterogeneity scenario the binding grammar was built
//!   for, and the case that most stress-tests the implementation (`pred` and the residual scale
//!   share the same latent coordinate).
//! - **variant_b** — the independent-effect case (phase 11): `ETA_CL` stays purely structural; a
//!   separate, uncorrelated `ETA_SIGMA` is referenced only by the binding, stressing whether any
//!   part of the implementation implicitly assumed the bound effect also drives the mean. A real
//!   `Rtr` metric-degeneracy bug was found and fixed while building this variant (see
//!   `tests/residual_effect_binding_recovery.rs`'s own module doc for the full account) —
//!   `omega_expected_information_metric` now falls back to an empirical-score estimate for an Omega
//!   coordinate with zero mean sensitivity, exactly like the residual block already does (issue
//!   #200) for a shape-independent residual family.
//!
//! Both variants share one naive control: a plain `proportional_normal` model with only `ETA_CL`,
//! no `residual_effects` declared — what an analyst unaware of the heterogeneity would fit either
//! way. Per this project's own testing philosophy, the naive control's systematic bias is the
//! primary evidence that the binding-aware fit is doing real work, not just "doesn't panic" —
//! mirroring issue #206's "+181%" and axis 3 phase 3's own "13.8x" naive-bias findings.
//!
//! `crates/mantra-fit/tests/residual_effect_binding_recovery.rs` already asserts the same
//! bias-tolerance recovery claims every commit on the identical `support/residual_effect_
//! binding.rs` code path (at reduced scale/seeds), so this example only needs to run on demand to
//! regenerate the README's evidence JSON/plot at a larger, more convincing scale — not to catch
//! regressions `just check` would otherwise miss.
//!
//! Run: `cargo run -p mantra-fit --release --example residual_effect_binding_recovery_evidence --
//! --mode smoke`

#[path = "../tests/support/residual_effect_binding.rs"]
mod support;

use mantra_fit::{fit_with_optimizer, FitConfig, OptimizerKind};
use mantra_model::{ExecutableModelPlan, RuntimePolicy, ScientificModel};
use serde_json::json;
use support::{
    binding_model, binding_model_variant_b, naive_model, omega_cl, omega_sigma, param,
    simulate_population, simulate_population_variant_b, TRUE_CL, TRUE_OMEGA_CL, TRUE_OMEGA_SIGMA,
    TRUE_SIGMA_PROP, TRUE_V,
};

#[derive(Clone, Copy)]
enum Mode {
    Smoke,
    Full,
}

/// `--mode smoke|full` and an optional `--output PATH`, mirroring `nested_period_recovery_
/// evidence.rs`'s own convention exactly, including the per-mode default output path so a fast
/// inline smoke run can never clobber the canonical, committed evidence a `-full` recipe produces.
fn args() -> (Mode, Option<String>) {
    let raw: Vec<String> = std::env::args().collect();
    let mut mode = Mode::Smoke;
    let mut output = None;
    let mut i = 1;
    while i < raw.len() {
        match raw[i].as_str() {
            "--mode" if i + 1 < raw.len() => {
                mode = if raw[i + 1] == "full" {
                    Mode::Full
                } else {
                    Mode::Smoke
                };
                i += 2;
            }
            "--output" if i + 1 < raw.len() => {
                output = Some(raw[i + 1].clone());
                i += 2;
            }
            _ => i += 1,
        }
    }
    (mode, output)
}

struct Stats {
    mean_bias_pct: f64,
    rmse: f64,
}

fn summarize(estimates: &[f64], truth: f64) -> Stats {
    let n = estimates.len() as f64;
    let mean_bias_pct = estimates
        .iter()
        .map(|e| (e - truth) / truth * 100.0)
        .sum::<f64>()
        / n;
    let rmse = (estimates.iter().map(|e| (e - truth).powi(2)).sum::<f64>() / n).sqrt();
    Stats {
        mean_bias_pct,
        rmse,
    }
}

fn row(name: &str, estimates: &[f64], truth: f64) -> serde_json::Value {
    let s = summarize(estimates, truth);
    let mean = estimates.iter().sum::<f64>() / estimates.len() as f64;
    json!({
        "parameter": name,
        "truth": truth,
        "mean_estimate": mean,
        "bias_pct": s.mean_bias_pct,
        "rmse": s.rmse,
    })
}

fn fit_one(
    model: ScientificModel,
    population: &mantra_data::SegmentedPopulation,
) -> Option<ScientificModel> {
    let plan: ExecutableModelPlan = model.compile().unwrap();
    let policy = RuntimePolicy::default();
    let config = FitConfig::default();
    let result =
        fit_with_optimizer(OptimizerKind::Rtr, &plan, population, &policy, &config).ok()?;
    result.converged.then_some(result.model)
}

/// Variant A: `ETA_CL` bound directly.
fn variant_a_evidence(seeds: &[u64], n_subjects: usize) -> serde_json::Value {
    let start_cl = TRUE_CL * 1.3;
    let start_v = TRUE_V * 0.8;
    let start_sigma = TRUE_SIGMA_PROP * 1.5;
    let start_omega = TRUE_OMEGA_CL * 1.5;

    let mut binding_cl = Vec::new();
    let mut binding_v = Vec::new();
    let mut binding_sigma = Vec::new();
    let mut binding_omega = Vec::new();
    let mut naive_sigma = Vec::new();
    let mut naive_omega = Vec::new();
    let (mut binding_converged, mut naive_converged) = (0, 0);

    for &seed in seeds {
        let population = simulate_population(0x5e51_1da1_u64.wrapping_add(seed), n_subjects);

        if let Some(fitted) = fit_one(
            binding_model(start_cl, start_v, start_sigma, start_omega),
            &population,
        ) {
            binding_converged += 1;
            binding_cl.push(param(&fitted, "CL"));
            binding_v.push(param(&fitted, "V"));
            binding_sigma.push(param(&fitted, "SIGMA_PROP"));
            binding_omega.push(omega_cl(&fitted));
        }
        if let Some(fitted) = fit_one(
            naive_model(start_cl, start_v, start_sigma, start_omega),
            &population,
        ) {
            naive_converged += 1;
            naive_sigma.push(param(&fitted, "SIGMA_PROP"));
            naive_omega.push(omega_cl(&fitted));
        }
    }

    json!({
        "n_subjects": n_subjects,
        "n_replicates": seeds.len(),
        "binding_aware": {
            "converged": binding_converged,
            "rows": [
                row("CL", &binding_cl, TRUE_CL),
                row("V", &binding_v, TRUE_V),
                row("SIGMA_PROP", &binding_sigma, TRUE_SIGMA_PROP),
                row("OMEGA_CL", &binding_omega, TRUE_OMEGA_CL),
            ],
        },
        "naive_control": {
            "converged": naive_converged,
            "rows": [
                row("SIGMA_PROP", &naive_sigma, TRUE_SIGMA_PROP),
                row("OMEGA_CL", &naive_omega, TRUE_OMEGA_CL),
            ],
        },
    })
}

/// Variant B: an independent `ETA_SIGMA`, referenced only by the binding.
fn variant_b_evidence(seeds: &[u64], n_subjects: usize) -> serde_json::Value {
    let start_cl = TRUE_CL * 1.3;
    let start_v = TRUE_V * 0.8;
    let start_sigma = TRUE_SIGMA_PROP * 1.5;
    let start_omega_cl = TRUE_OMEGA_CL * 1.5;
    let start_omega_sigma = TRUE_OMEGA_SIGMA * 1.5;

    let mut binding_cl = Vec::new();
    let mut binding_v = Vec::new();
    let mut binding_sigma = Vec::new();
    let mut binding_omega_sigma = Vec::new();
    let mut naive_sigma = Vec::new();
    let mut naive_omega_cl = Vec::new();
    let (mut binding_converged, mut naive_converged) = (0, 0);

    for &seed in seeds {
        let population =
            simulate_population_variant_b(0xB000_0000_u64.wrapping_add(seed), n_subjects);

        if let Some(fitted) = fit_one(
            binding_model_variant_b(
                start_cl,
                start_v,
                start_sigma,
                start_omega_cl,
                start_omega_sigma,
            ),
            &population,
        ) {
            binding_converged += 1;
            binding_cl.push(param(&fitted, "CL"));
            binding_v.push(param(&fitted, "V"));
            binding_sigma.push(param(&fitted, "SIGMA_PROP"));
            binding_omega_sigma.push(omega_sigma(&fitted));
        }
        if let Some(fitted) = fit_one(
            naive_model(start_cl, start_v, start_sigma, start_omega_cl),
            &population,
        ) {
            naive_converged += 1;
            naive_sigma.push(param(&fitted, "SIGMA_PROP"));
            naive_omega_cl.push(omega_cl(&fitted));
        }
    }

    json!({
        "n_subjects": n_subjects,
        "n_replicates": seeds.len(),
        "binding_aware": {
            "converged": binding_converged,
            "rows": [
                row("CL", &binding_cl, TRUE_CL),
                row("V", &binding_v, TRUE_V),
                row("SIGMA_PROP", &binding_sigma, TRUE_SIGMA_PROP),
                row("OMEGA_SIGMA", &binding_omega_sigma, TRUE_OMEGA_SIGMA),
            ],
        },
        // OMEGA_CL is the falsifiable prediction this variant's own design makes: since ETA_CL and
        // ETA_SIGMA are genuinely independent, the naive control (which sees only ETA_CL) should
        // not meaningfully bias OMEGA_CL the way variant A's naive control biases it.
        "naive_control": {
            "converged": naive_converged,
            "rows": [
                row("SIGMA_PROP", &naive_sigma, TRUE_SIGMA_PROP),
                row("OMEGA_CL", &naive_omega_cl, TRUE_OMEGA_CL),
            ],
        },
    })
}

fn main() {
    let (mode, output) = args();
    let (seeds, n_subjects_a, n_subjects_b): (Vec<u64>, usize, usize) = match mode {
        Mode::Smoke => (
            (1..=5).collect(),
            support::N_SUBJECTS,
            support::N_SUBJECTS_VARIANT_B,
        ),
        Mode::Full => ((1..=20).collect(), 200, 300),
    };

    let evidence = json!({
        "variant_a": variant_a_evidence(&seeds, n_subjects_a),
        "variant_b": variant_b_evidence(&seeds, n_subjects_b),
    });

    let default_relative = match mode {
        Mode::Smoke => "../../validation/nested_random_effects/reports/residual_effect_binding_recovery_evidence_smoke.json",
        Mode::Full => "../../validation/nested_random_effects/reports/residual_effect_binding_recovery_evidence_full.json",
    };
    let path = match output {
        Some(output) => std::path::PathBuf::from(output),
        None => std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(default_relative),
    };
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(
        &path,
        serde_json::to_string_pretty(&evidence).unwrap() + "\n",
    )
    .unwrap();

    println!("wrote {}", path.display());
    for variant in ["variant_a", "variant_b"] {
        println!("{variant}:");
        for group in ["binding_aware", "naive_control"] {
            for r in evidence[variant][group]["rows"].as_array().unwrap() {
                println!(
                    "  {group:<14} {:<12} true={:8.4}  mean={:8.4}  bias={:7.2}%  rmse={:8.4}",
                    r["parameter"].as_str().unwrap(),
                    r["truth"].as_f64().unwrap(),
                    r["mean_estimate"].as_f64().unwrap(),
                    r["bias_pct"].as_f64().unwrap(),
                    r["rmse"].as_f64().unwrap(),
                );
            }
        }
    }
}
