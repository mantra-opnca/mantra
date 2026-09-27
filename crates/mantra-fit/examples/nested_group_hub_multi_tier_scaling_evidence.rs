//! Issue #81 axis 1 item D1, decision-gate extension: does the 3-tier profiled-Laplace
//! estimator's real, consistent middle-tier (`omega_site`) extra bias
//! (`nested_group_hub_multi_tier_spike.rs`'s own 6-seed finding, -28.3% signed vs. the oracle's
//! -15.3% at `N_STUDIES=3`) shrink as the number of studies grows toward realistic meta-analysis
//! scale — the same question phase 4a-ii already answered for the single-group-tier case (`omega_g`
//! bias dropping from +28.9% at `N_GROUPS=4` to +8.1% at `N_GROUPS=64`, crossing the ~10-15%
//! acceptable band by `N_GROUPS=32`)?
//!
//! Mechanically the same sweep as `nested_group_hub_scaling_evidence.rs`, one nesting level
//! deeper: the same generator/exact-oracle/profiled-Laplace triple
//! (`support/nested_group_hub.rs`'s `*_3tier_sized` functions), swept over `N_STUDIES` at fixed
//! `N_SITES_PER_STUDY`/`N_SUBJECTS_PER_SITE` (the shared module's own constants, unchanged, so
//! every point stays comparable to the already-committed RQ6 `N_STUDIES=3` row), several
//! independently-seeded repeats per point. The `N_STUDIES=3` point's first repeat reuses RQ6's own
//! first seed (`0x81_0081_0081_00D1`) as a direct cross-check against the already-committed table.
//!
//! **Why both vs.-oracle and vs.-truth are reported.** RQ6's own finding required this: at a small
//! `N_STUDIES`, the oracle is the exact MLE of *that one finite sample*, not the true generating
//! value, and carries substantial finite-sample noise of its own — an early single-seed draft of
//! RQ6 mistook oracle sampling noise for estimator bias. Comparing the profiled estimator only to
//! the oracle is the right isolation of *Laplace approximation error* once the oracle's own noise
//! has shrunk (many studies); at few studies, the vs.-truth columns (available only because this is
//! simulated data) are what let a reader distinguish "the profiled estimator is biased relative to
//! the exact marginal" from "this small a sample's exact MLE is itself noisy."
//!
//! **Cost.** The 3-tier oracle/profiled pair is far more expensive per seed than the 2-tier sweep's
//! own (measured ~17.8s/seed at `N_STUDIES=3` in `--release`, scaling linearly in `N_STUDIES` since
//! the outer sum is a plain loop over studies with unchanged per-study cost) — this is why
//! `N_SITES_PER_STUDY`/`N_SUBJECTS_PER_SITE`/`QUAD_ORDER_3TIER` all stay at the shared module's
//! already-trimmed constants rather than the 2-tier sweep's own. Like RQ6 itself, this is
//! hand-written, on-demand evidence, **not** wired into `just validation`'s inline smoke path —
//! run with `just nested-group-hub-multi-tier-scaling-full` (`--mode full`, ~25-30 minutes) or
//! `cargo run --release -p mantra-fit --example nested_group_hub_multi_tier_scaling_evidence --
//! --mode smoke` (~3 minutes) for a quick check.

#[path = "../tests/support/nested_group_hub.rs"]
mod support;

use serde_json::json;
use support::{
    generate_population_3tier_sized, oracle_estimate_3tier_sized,
    profiled_laplace_estimate_3tier_sized, Rng, N_SITES_PER_STUDY, N_SUBJECTS_PER_SITE,
    TRUE_CL_POP, TRUE_OMEGA_S, TRUE_OMEGA_SITE, TRUE_OMEGA_STUDY,
};

#[derive(Clone, Copy)]
enum Mode {
    Smoke,
    Full,
}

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

/// A deterministic, distinct, nonzero seed per `(n_studies, repeat)` pair. `N_STUDIES=3`'s first
/// repeat deliberately reuses RQ6's own first seed, so this sweep's baseline point includes a
/// direct cross-check against the already-committed table rather than only ever seeing fresh seeds.
fn seed_for(n_studies: usize, repeat: usize) -> u64 {
    if n_studies == 3 && repeat == 0 {
        return 0x81_0081_0081_00D1;
    }
    const BASE_SEED: u64 = 0x81_5CA1_AB1E_00D1;
    let candidate = BASE_SEED ^ ((n_studies as u64) << 32) ^ (repeat as u64 + 1);
    if candidate == 0 {
        1
    } else {
        candidate
    }
}

fn mean(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len() as f64
}

fn stddev(values: &[f64], mean: f64) -> f64 {
    if values.len() < 2 {
        return 0.0;
    }
    let variance =
        values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (values.len() - 1) as f64;
    variance.sqrt()
}

fn aggregate(values: &[f64]) -> serde_json::Value {
    let m = mean(values);
    json!({
        "mean": m,
        "min": values.iter().cloned().fold(f64::INFINITY, f64::min),
        "max": values.iter().cloned().fold(f64::NEG_INFINITY, f64::max),
        "stddev": stddev(values, m),
    })
}

/// One sweep point: `repeats` independently-seeded cohorts at a fixed `n_studies`
/// (`n_sites_per_study`/`n_subjects_per_site` held at the shared module's own constants), the exact
/// oracle and profiled-Laplace estimate for each of the 4 parameters, the profiled estimator's
/// relative error against the oracle (isolating Laplace approximation bias, phase-4a-ii's own
/// comparison), and both estimators' signed relative error against the true generating value
/// (RQ6's own comparison, needed to interpret the oracle's own finite-sample noise at low
/// `n_studies`).
fn sweep_point(n_studies: usize, repeats: usize) -> serde_json::Value {
    let truth = [TRUE_CL_POP, TRUE_OMEGA_STUDY, TRUE_OMEGA_SITE, TRUE_OMEGA_S];
    let names = ["cl_pop", "omega_study", "omega_site", "omega_subject"];

    let mut seeds = Vec::with_capacity(repeats);
    let mut oracle: [Vec<f64>; 4] = Default::default();
    let mut profiled: [Vec<f64>; 4] = Default::default();
    let mut oracle_vs_truth_signed: [Vec<f64>; 4] = Default::default();
    let mut profiled_vs_truth_signed: [Vec<f64>; 4] = Default::default();
    let mut profiled_vs_oracle_rel_err: [Vec<f64>; 4] = Default::default();

    for repeat in 0..repeats {
        let seed = seed_for(n_studies, repeat);
        seeds.push(seed);
        let mut rng = Rng::new(seed);
        let subjects = generate_population_3tier_sized(
            &mut rng,
            n_studies,
            N_SITES_PER_STUDY,
            N_SUBJECTS_PER_SITE,
        );

        let o = oracle_estimate_3tier_sized(&subjects, n_studies, N_SITES_PER_STUDY);
        let p = profiled_laplace_estimate_3tier_sized(&subjects, n_studies, N_SITES_PER_STUDY);
        let o = [o.0, o.1, o.2, o.3];
        let p = [p.0, p.1, p.2, p.3];

        for i in 0..4 {
            oracle[i].push(o[i]);
            profiled[i].push(p[i]);
            oracle_vs_truth_signed[i].push((o[i] - truth[i]) / truth[i]);
            profiled_vs_truth_signed[i].push((p[i] - truth[i]) / truth[i]);
            profiled_vs_oracle_rel_err[i].push((p[i] - o[i]).abs() / o[i]);
        }
    }

    let mut per_param = serde_json::Map::new();
    for i in 0..4 {
        per_param.insert(
            names[i].to_string(),
            json!({
                "oracle": oracle[i],
                "profiled": profiled[i],
                "oracle_vs_truth_signed": aggregate(&oracle_vs_truth_signed[i]),
                "profiled_vs_truth_signed": aggregate(&profiled_vs_truth_signed[i]),
                "profiled_vs_oracle_relative_error": aggregate(&profiled_vs_oracle_rel_err[i]),
            }),
        );
    }

    json!({
        "n_studies": n_studies,
        "n_sites_per_study": N_SITES_PER_STUDY,
        "n_subjects_per_site": N_SUBJECTS_PER_SITE,
        "seeds": seeds,
        "parameters": per_param,
    })
}

fn main() {
    let (mode, output) = args();
    let (n_studies_list, repeats): (Vec<usize>, usize) = match mode {
        Mode::Smoke => (vec![3, 12], 2),
        Mode::Full => (vec![3, 6, 12, 24], 6),
    };

    let start = std::time::Instant::now();
    let points: Vec<serde_json::Value> = n_studies_list
        .iter()
        .map(|&n_studies| sweep_point(n_studies, repeats))
        .collect();

    let evidence = json!({
        "description": "Issue #81 axis 1 item D1 decision gate: does the 3-tier profiled-Laplace estimator's middle-tier (omega_site) extra bias vs. the exact oracle (documented at -28.3% signed for N_STUDIES=3 in the RQ6 spike) shrink as N_STUDIES grows toward realistic meta-analysis scale, the way the 2-tier omega_g bias did in phase 4a-ii?",
        "truth": {
            "cl_pop": TRUE_CL_POP,
            "omega_study": TRUE_OMEGA_STUDY,
            "omega_site": TRUE_OMEGA_SITE,
            "omega_subject": TRUE_OMEGA_S,
        },
        "repeats_per_point": repeats,
        "points": points,
        "wall_time_seconds": start.elapsed().as_secs_f64(),
    });

    let default_relative = match mode {
        Mode::Smoke => "../../validation/nested_random_effects/reports/group_hub_multi_tier_scaling_evidence_smoke.json",
        Mode::Full => "../../validation/nested_random_effects/reports/group_hub_multi_tier_scaling_evidence_full.json",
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

    println!(
        "wrote {} in {:.1}s",
        path.display(),
        start.elapsed().as_secs_f64()
    );
    for point in evidence["points"].as_array().unwrap() {
        let n_studies = point["n_studies"].as_u64().unwrap();
        for name in ["omega_study", "omega_site", "omega_subject", "cl_pop"] {
            let p = &point["parameters"][name];
            println!(
                "  N_STUDIES={:<3} {:<14} vs-oracle rel.err mean {:>6.1}%  vs-truth signed: oracle {:>+6.1}%  profiled {:>+6.1}%",
                n_studies,
                name,
                100.0 * p["profiled_vs_oracle_relative_error"]["mean"].as_f64().unwrap(),
                100.0 * p["oracle_vs_truth_signed"]["mean"].as_f64().unwrap(),
                100.0 * p["profiled_vs_truth_signed"]["mean"].as_f64().unwrap(),
            );
        }
    }
}
