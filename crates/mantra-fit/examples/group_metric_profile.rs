//! Issue #81 axis 1: profiles `GroupMetricField::laplace_nll_at`/`GroupChainMetricField::
//! laplace_nll_at` in isolation on real fixtures, to answer the question the README's own
//! "known limitations" section leaves open — "only worth doing if profiling on a real fixture
//! shows the reused heavier primitives cost real wall-clock time" — for the deferred lighter
//! first-derivative-only/objective-only evaluator (mirroring `OccasionMetricField::laplace_nll_at`,
//! which already is one).
//!
//! Per "time only what you added": this times *only* `laplace_nll_at` calls in isolation, not a
//! whole fit or uncertainty-draw run, since that is the specific cost the lighter evaluator would
//! remove.
//!
//! `cargo run --release -p mantra-fit --example group_metric_profile` (`just group-metric-profile`).
//! It prints each timing and writes `validation/nested_random_effects/reports/
//! group_metric_profile.json`, stamped with the revision it ran at; the README's cost figures are
//! rendered from that report by `validation/scripts/render_nested_random_effects.py`.

#![allow(clippy::needless_range_loop, clippy::type_complexity)]

#[path = "../../support/evidence_provenance.rs"]
mod evidence_provenance;

use std::time::Instant;

use mantra_fit::geometric_uncertainty_group::{GroupExperimentalMetricKind, GroupMetricField};
use mantra_fit::geometric_uncertainty_group_chain::{
    GroupChainExperimentalMetricKind, GroupChainMetricField,
};
use mantra_model::{load_model_package, RuntimePolicy};
use serde_json::{json, Value};

#[path = "../tests/group_chain_fit.rs"]
#[allow(dead_code, unused_imports)]
mod chain_fit;

const SAMPLES: usize = 3;

fn time_calls<F: FnMut() -> f64>(mut call: F, samples: usize) -> (f64, f64, f64, Vec<f64>) {
    let mut durations = Vec::with_capacity(samples);
    for sample in 0..samples {
        let start = Instant::now();
        let value = call();
        let elapsed = start.elapsed().as_secs_f64();
        println!("  sample {}/{samples}: {:.3}s", sample + 1, elapsed);
        use std::io::Write;
        std::io::stdout().flush().ok();
        durations.push(elapsed);
        assert!(
            value.is_finite(),
            "laplace_nll_at must return a finite value"
        );
    }
    let mean = durations.iter().sum::<f64>() / samples as f64;
    let min = durations.iter().cloned().fold(f64::INFINITY, f64::min);
    let max = durations.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    (mean, min, max, durations)
}

fn report(label: &str, mean: f64, min: f64, max: f64) {
    println!(
        "{label}: mean {:.3}s, min {:.3}s, max {:.3}s over {SAMPLES} calls",
        mean, min, max
    );
    for draws in [40usize, 200, 1000] {
        println!(
            "  -> at {draws} draws: ~{:.1}s total ({:.1} min)",
            mean * draws as f64,
            mean * draws as f64 / 60.0
        );
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let output = root.join("validation/nested_random_effects/reports/group_metric_profile.json");
    let mut cases: Vec<Value> = Vec::new();
    let policy = RuntimePolicy {
        eta_tolerance: 1e-8,
        eta_max_iterations: 200,
        ..RuntimePolicy::default()
    };

    // --- Single-tier GroupMetricField, the real MBMA trial-nested worked example (issue #81
    // axis 1 phase 3's real meta-analysis scenario, not a toy) -----------------------------------
    {
        println!("profiling GroupMetricField (MBMA trial-nested)...");
        use std::io::Write;
        std::io::stdout().flush().ok();
        let root =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../validation/mbma/fixtures");
        let model = load_model_package(
            std::fs::read(root.join("biomarker_meta_analysis.trial_nested.model.json"))
                .unwrap()
                .as_slice(),
        )
        .unwrap()
        .package
        .compile()
        .expect("the real MBMA trial-nested worked example compiles");
        assert_eq!(model.group_chain.len(), 1, "single-tier fixture");
        let document = mantra_data::load_event_document(
            std::fs::read(root.join("biomarker_meta_analysis.trial_nested.events.json"))
                .unwrap()
                .as_slice(),
        )
        .unwrap()
        .document;
        let population = mantra_data::compile_event_document(&document).unwrap();

        let field = GroupMetricField::new(
            &model,
            &population,
            &policy,
            GroupExperimentalMetricKind::ExpectedBlockProductWithVarianceComponentCrossTerms,
            1e-5,
            1e-4,
            0.0,
        )
        .unwrap();
        let coordinates = field.coordinates().unwrap();
        let (mean, min, max, seconds) =
            time_calls(|| field.laplace_nll_at(&coordinates).unwrap(), SAMPLES);
        report(
            "GroupMetricField::laplace_nll_at (real MBMA trial-nested, single-tier)",
            mean,
            min,
            max,
        );
        cases.push(json!({
            "case": "mbma_trial_nested_single_tier",
            "field": "GroupMetricField",
            "fixture": "validation/mbma/fixtures/biomarker_meta_analysis.trial_nested",
            "group_tiers": 1,
            "seconds_per_call": seconds,
            "mean_seconds": mean,
            "min_seconds": min,
            "max_seconds": max,
        }));
    }

    // --- Multi-tier GroupChainMetricField, the real 2-tier production fixture (issue #81 axis 1
    // item D1's own production evidence: 4 studies x 3 sites x 4 subjects) ------------------------
    {
        println!("profiling GroupChainMetricField (2-tier, 4 studies x 3 sites x 4 subjects)...");
        use std::io::Write;
        std::io::stdout().flush().ok();
        let population = chain_fit::generate_population(0x81_0081_0081_0D51);
        let truth = chain_fit::group_chain_model(
            chain_fit::TRUE_CL,
            chain_fit::TRUE_V,
            chain_fit::TRUE_SIGMA_ADD,
            chain_fit::TRUE_OMEGA_VAR,
            chain_fit::TRUE_SIGMA_SITE_VAR,
            Some(chain_fit::TRUE_SIGMA_STUDY_VAR),
        )
        .compile()
        .expect("the real 2-tier group_chain fixture compiles");
        assert_eq!(truth.group_chain.len(), 2, "2-tier fixture");

        let field = GroupChainMetricField::new(
            &truth,
            &population,
            &policy,
            GroupChainExperimentalMetricKind::ExpectedBlockProductWithVarianceComponentCrossTerms,
            1e-5,
            1e-4,
            0.0,
        )
        .unwrap();
        let coordinates = field.coordinates().unwrap();
        let (mean, min, max, seconds) =
            time_calls(|| field.laplace_nll_at(&coordinates).unwrap(), SAMPLES);
        report(
            "GroupChainMetricField::laplace_nll_at (real 2-tier, 4 studies x 3 sites x 4 subjects)",
            mean,
            min,
            max,
        );
        cases.push(json!({
            "case": "group_chain_two_tier",
            "field": "GroupChainMetricField",
            "fixture": "crates/mantra-fit/tests/group_chain_fit.rs, 4 studies x 3 sites x 4 subjects",
            "group_tiers": 2,
            "seconds_per_call": seconds,
            "mean_seconds": mean,
            "min_seconds": min,
            "max_seconds": max,
        }));
    }

    let mut evidence = json!({
        "issue": 81,
        "samples": SAMPLES,
        "eta_tolerance": policy.eta_tolerance,
        "eta_max_iterations": policy.eta_max_iterations,
        "cases": cases,
    });
    evidence_provenance::stamp(&mut evidence, &root);
    std::fs::create_dir_all(output.parent().unwrap())?;
    std::fs::write(&output, serde_json::to_string_pretty(&evidence)? + "\n")?;
    println!("{}", output.display());
    Ok(())
}
