//! Issue #81 axis 1 RQ3: does the group-tier variance-component bias the phase 4a spike found
//! (`omega_g` -41.3% low, at `N_GROUPS=4`, vs. a barely-biased `omega_s`) shrink as the number of
//! groups grows toward realistic meta-analysis study counts?
//!
//! Phase 4a checked exactly one `N_GROUPS`/seed combination. This generalizes it one degree: the
//! same generator, exact nested Gauss-Hermite oracle, and profiled two-level Laplace estimator
//! (`support/nested_group_hub.rs`, shared with `tests/nested_group_hub_spike.rs` and
//! `tests/nested_group_hub_profiled_spike.rs`), swept over several `N_GROUPS` values and several
//! independently-seeded repeats per value — a single seed can't distinguish "bias shrinks with
//! `N_GROUPS`" from "this seed happened to land differently."
//!
//! Deliberately excludes the RQ2 joint-MAP estimator: its dense finite-difference
//! Levenberg-Marquardt Newton solve is over a stacked vector of dimension `3 + N_GROUPS +
//! N_SUBJECTS`, so its cost grows roughly cubically in `N_GROUPS` (measured ~0.16s at
//! `N_GROUPS=4`; minutes per replicate by `N_GROUPS=64`), and RQ2's own finding is already
//! answered and committed. The oracle and the profiled-Laplace estimator both do a fixed
//! (3-scalar) coordinate-wise golden-section search whose per-evaluation cost is linear in
//! `N_GROUPS * SUBJECTS_PER_GROUP`, confirmed cheap even at `N_GROUPS=64`.
//!
//! `SUBJECTS_PER_GROUP` stays fixed at the shared module's own constant (3) throughout, so every
//! swept point stays directly comparable to the already-committed phase 4a `N_GROUPS=4` row — one
//! repeat at `N_GROUPS=4` reuses that exact seed (`0x81_0081_0081_0081`) as a direct cross-check.
//!
//! Writes `validation/nested_random_effects/reports/group_hub_scaling_evidence_{smoke,full}.json`
//! (`--mode smoke` or `--mode full`, or an explicit `--output PATH`). `--mode full` is on demand
//! (`just nested-group-hub-scaling-full`), not part of `just validation`'s inline smoke path — see
//! the module doc's own cost estimate. `validation/scripts/plot_nested_group_hub_scaling.py`
//! renders the README table and figure from this file; nothing in the README's evidence block is
//! typed by hand.

#[path = "../tests/support/nested_group_hub.rs"]
mod support;

use serde_json::json;
use support::{
    generate_population_sized, oracle_estimate_sized, profiled_laplace_estimate_sized, Rng,
    SUBJECTS_PER_GROUP, TRUE_CL_POP, TRUE_OMEGA_G, TRUE_OMEGA_S,
};

#[derive(Clone, Copy)]
enum Mode {
    Smoke,
    Full,
}

/// `--mode smoke|full` and an optional `--output PATH` — same parsing shape as
/// `nested_period_recovery_evidence.rs`. Smoke and full write to *different* default paths so
/// `just validation`'s fast inline smoke run can never clobber the canonical, committed evidence
/// `just nested-group-hub-scaling-full` produces.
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

/// A deterministic, distinct, nonzero seed per `(n_groups, repeat)` pair (the shared `Rng`'s
/// xorshift64 has 0 as a fixed point, so seed 0 must be avoided). The first repeat at
/// `N_GROUPS=4` deliberately reuses the two existing spikes' own fixed seed, so this sweep's own
/// `N_GROUPS=4` point includes a direct cross-check against the already-committed phase 4a
/// numbers rather than only ever seeing fresh seeds.
fn seed_for(n_groups: usize, repeat: usize) -> u64 {
    if n_groups == 4 && repeat == 0 {
        return 0x81_0081_0081_0081;
    }
    const BASE_SEED: u64 = 0x81_5CA1_AB1E_0081;
    let candidate = BASE_SEED ^ ((n_groups as u64) << 32) ^ (repeat as u64 + 1);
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

/// One sweep point: `repeats` independently-seeded cohorts at a fixed `n_groups`, the oracle and
/// profiled-Laplace estimate for each, and the profiled estimator's relative error against the
/// oracle (the same comparison phase 4a made, isolating Laplace approximation bias from the
/// finite-sample noise both estimators share on the same generated cohort).
fn sweep_point(n_groups: usize, repeats: usize) -> serde_json::Value {
    let mut seeds = Vec::with_capacity(repeats);
    let mut oracle_cl = Vec::with_capacity(repeats);
    let mut oracle_og = Vec::with_capacity(repeats);
    let mut oracle_os = Vec::with_capacity(repeats);
    let mut profiled_cl = Vec::with_capacity(repeats);
    let mut profiled_og = Vec::with_capacity(repeats);
    let mut profiled_os = Vec::with_capacity(repeats);
    let mut og_rel_err = Vec::with_capacity(repeats);
    let mut os_rel_err = Vec::with_capacity(repeats);
    let mut cl_rel_err = Vec::with_capacity(repeats);

    for repeat in 0..repeats {
        let seed = seed_for(n_groups, repeat);
        seeds.push(seed);
        let mut rng = Rng::new(seed);
        let subjects = generate_population_sized(&mut rng, n_groups, SUBJECTS_PER_GROUP);

        let (o_cl, o_og, o_os) = oracle_estimate_sized(&subjects, n_groups);
        let (p_cl, p_og, p_os) = profiled_laplace_estimate_sized(&subjects, n_groups);

        og_rel_err.push((p_og - o_og).abs() / o_og);
        os_rel_err.push((p_os - o_os).abs() / o_os);
        cl_rel_err.push((p_cl - o_cl).abs() / o_cl);

        oracle_cl.push(o_cl);
        oracle_og.push(o_og);
        oracle_os.push(o_os);
        profiled_cl.push(p_cl);
        profiled_og.push(p_og);
        profiled_os.push(p_os);
    }

    json!({
        "n_groups": n_groups,
        "subjects_per_group": SUBJECTS_PER_GROUP,
        "seeds": seeds,
        "oracle": {"cl_pop": oracle_cl, "omega_g": oracle_og, "omega_s": oracle_os},
        "profiled": {"cl_pop": profiled_cl, "omega_g": profiled_og, "omega_s": profiled_os},
        "profiled_omega_g_relative_error_vs_oracle": aggregate(&og_rel_err),
        "profiled_omega_s_relative_error_vs_oracle": aggregate(&os_rel_err),
        "profiled_cl_pop_relative_error_vs_oracle": aggregate(&cl_rel_err),
        "profiled_omega_g_relative_error_vs_oracle_raw": og_rel_err,
        "profiled_omega_s_relative_error_vs_oracle_raw": os_rel_err,
    })
}

fn main() {
    let (mode, output) = args();
    let (n_groups_list, repeats): (Vec<usize>, usize) = match mode {
        Mode::Smoke => (vec![4, 32], 1),
        Mode::Full => (vec![4, 8, 16, 32, 64], 10),
    };

    let points: Vec<serde_json::Value> = n_groups_list
        .iter()
        .map(|&n_groups| sweep_point(n_groups, repeats))
        .collect();

    let evidence = json!({
        "description": "Issue #81 axis 1 RQ3: does the profiled two-level nested Laplace estimator's group-tier omega_g bias (documented at -41.3% for N_GROUPS=4 in phase 4a) shrink as N_GROUPS grows?",
        "truth": {"cl_pop": TRUE_CL_POP, "omega_g": TRUE_OMEGA_G, "omega_s": TRUE_OMEGA_S},
        "repeats_per_point": repeats,
        "points": points,
    });

    let default_relative = match mode {
        Mode::Smoke => {
            "../../validation/nested_random_effects/reports/group_hub_scaling_evidence_smoke.json"
        }
        Mode::Full => {
            "../../validation/nested_random_effects/reports/group_hub_scaling_evidence_full.json"
        }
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
    for point in evidence["points"].as_array().unwrap() {
        println!(
            "  N_GROUPS={:<3} omega_g rel. err. vs oracle: mean {:.1}% (min {:.1}%, max {:.1}%)  omega_s: mean {:.1}%",
            point["n_groups"].as_u64().unwrap(),
            100.0 * point["profiled_omega_g_relative_error_vs_oracle"]["mean"].as_f64().unwrap(),
            100.0 * point["profiled_omega_g_relative_error_vs_oracle"]["min"].as_f64().unwrap(),
            100.0 * point["profiled_omega_g_relative_error_vs_oracle"]["max"].as_f64().unwrap(),
            100.0 * point["profiled_omega_s_relative_error_vs_oracle"]["mean"].as_f64().unwrap(),
        );
    }
}
