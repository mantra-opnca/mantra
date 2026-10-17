//! Issue #81, axis 1 item D1: a multi-tier depth research spike, one nested random-effect level
//! deeper than phase 4a/4a-ii's own single group tier — subject `eta` -> site `kappa_site` ->
//! study `kappa_study`, three latent levels total, two group tiers above subject.
//!
//! Standalone feasibility spike, not a MANTRA model-package capability, same non-goals as every
//! other spike under this directory (does not touch `mantra.model-package`, `compile()`, or any
//! production fit/information path). `RandomEffectLevel::Group`'s own `parent` chain already
//! compiles at any depth today; only `mantra_engine::group_membership::require_single_group_tier`
//! blocks a chain deeper than one tier from reaching a production population-objective/
//! information/fit entry point, because that function's own doc comment names exactly the open
//! question this spike answers: "the profiled two-level Laplace estimator phase 4a/4a-ii validated
//! is exactly two levels deep ... and nothing has characterized a third level's own bias
//! behavior." This spike characterizes it, on a toy scenario and profiled estimator that are a
//! mechanical one-level-deeper generalization of phase 4a's own (`support/nested_group_hub.rs`'s
//! `SubjectData3`/`marginal_nll_3tier_sized`/`profiled_laplace_estimate_3tier_sized`).
//!
//! **The question**: does the *outermost* (study) tier's own variance-component bias behave like
//! phase 4a's single group tier (large at a small tier count), and does compounding a *second*
//! Laplace-on-Laplace level leave the *innermost* (subject) tier's own clean recovery intact the
//! way phase 4a found, or does it introduce a new failure mode there too?
//!
//! **Why this needs several seeds, not one.** An earlier version of this spike compared the
//! profiled estimator only against the exact-marginal oracle on a single seed and read a large
//! oracle/profiled gap as "bias." That reasoning has a hole phase 4a's own single-seed check
//! shares but this spike's first draft did not account for: with only `N_STUDIES=3` studies, the
//! oracle is the exact MLE of *this one finite sample*, not the true generating value — it carries
//! its own substantial finite-sample sampling noise, independent of any Laplace approximation
//! error. On that first seed the "biased" profiled estimate was in fact *closer to the true
//! generating value* than the oracle on 3 of 4 parameters, which a same-direction, same-mechanism
//! bias (the kind phase 4a's log-determinant argument predicts) should not produce. A single seed
//! cannot distinguish "the profiled estimator is biased relative to the exact marginal" from "this
//! one oracle draw happened to land far from the truth" — phase 4a's own single-seed finding had
//! independent support a single seed here lacks (a known theoretical mechanism, the missing/
//! present log-determinant correction, later confirmed by 4a-ii's 10-repeat sweep). This spike
//! instead averages over several independently-seeded cohorts at the same fixed size, comparing
//! both estimators against the *true generating value* (never available to a real fit, but
//! available here since this is simulated data) as well as against each other.
//!
//! **The finding** is stated, with its numbers, in `validation/nested_random_effects/README.md`'s
//! RQ6, rendered from `reports/group_hub_multi_tier_spike.json`, which this test writes (below).
//! It is tier-specific, not the uniform "every tier biased" claim the single-seed draft made: the
//! page reads the per-tier signed errors and the sign-consistency counts off that report.
//!
//! See `validation/nested_random_effects/README.md`'s RQ6 for the full table and the resulting,
//! properly hedged finding. This spike answers the open research question; it does not lift the
//! `require_single_group_tier` guard either way.
//!
//! **Cost.** A third nested profiling level makes this estimator markedly more expensive than
//! phase 4a's own 2-tier spike, and averaging over several seeds multiplies that further, so this
//! test is ignored by `just check` and `just check-heavy` alike: run it with
//! `just nested-group-hub-multi-tier-spike`.

#[path = "../../support/evidence_provenance.rs"]
mod evidence_provenance;
#[path = "support/nested_group_hub.rs"]
mod support;

use support::{
    generate_population_3tier_sized, oracle_estimate_3tier_sized,
    profiled_laplace_estimate_3tier_sized, Rng, N_SITES_PER_STUDY, N_STUDIES, N_SUBJECTS_PER_SITE,
    TRUE_CL_POP, TRUE_OMEGA_S, TRUE_OMEGA_SITE, TRUE_OMEGA_STUDY,
};

const SEEDS: [u64; 6] = [
    0x81_0081_0081_00D1,
    0x81_0081_0081_00D2,
    0x81_0081_0081_00D3,
    0x81_0081_0081_00D4,
    0x81_0081_0081_00D5,
    0x81_0081_0081_00D6,
];

#[test]
#[ignore = "on demand: run with just nested-group-hub-multi-tier-spike"]
fn on_demand_profiled_vs_oracle_bias_across_seeds_is_tier_specific() {
    let truth = [TRUE_CL_POP, TRUE_OMEGA_STUDY, TRUE_OMEGA_SITE, TRUE_OMEGA_S];
    let names = ["CL_pop", "omega_study", "omega_site", "omega_subject"];

    // Per-seed (oracle - truth)/truth and (profiled - truth)/truth, signed — a systematic bias
    // shows up as a consistent sign and magnitude across seeds; sampling noise does not.
    let mut oracle_signed: [Vec<f64>; 4] = Default::default();
    let mut profiled_signed: [Vec<f64>; 4] = Default::default();
    let mut per_seed = Vec::new();

    for &seed in &SEEDS {
        let mut rng = Rng::new(seed);
        let subjects = generate_population_3tier_sized(
            &mut rng,
            N_STUDIES,
            N_SITES_PER_STUDY,
            N_SUBJECTS_PER_SITE,
        );

        let oracle = oracle_estimate_3tier_sized(&subjects, N_STUDIES, N_SITES_PER_STUDY);
        let profiled =
            profiled_laplace_estimate_3tier_sized(&subjects, N_STUDIES, N_SITES_PER_STUDY);
        let oracle = [oracle.0, oracle.1, oracle.2, oracle.3];
        let profiled = [profiled.0, profiled.1, profiled.2, profiled.3];

        println!(
            "seed {seed:#x}: oracle=[{:.4} {:.4} {:.4} {:.4}] profiled=[{:.4} {:.4} {:.4} {:.4}]",
            oracle[0],
            oracle[1],
            oracle[2],
            oracle[3],
            profiled[0],
            profiled[1],
            profiled[2],
            profiled[3],
        );

        per_seed.push(serde_json::json!({
            "seed": format!("{seed:#x}"),
            "oracle": oracle,
            "profiled": profiled,
        }));

        for i in 0..4 {
            // Sanity only: neither estimator should diverge or go non-finite/non-positive — this
            // is not a closeness assertion, since closeness to *what* is exactly the open question
            // multiple seeds are needed to answer.
            assert!(
                oracle[i].is_finite() && oracle[i] > 0.0,
                "{}: oracle {} is non-finite or non-positive at seed {seed:#x}",
                names[i],
                oracle[i]
            );
            assert!(
                profiled[i].is_finite() && profiled[i] > 0.0 && profiled[i] < 10.0 * oracle[i],
                "{}: profiled {} is non-finite, non-positive, or wildly outside the oracle's {} \
                 regime at seed {seed:#x}",
                names[i],
                profiled[i],
                oracle[i]
            );
            oracle_signed[i].push((oracle[i] - truth[i]) / truth[i]);
            profiled_signed[i].push((profiled[i] - truth[i]) / truth[i]);
        }
    }

    println!(
        "\n{:<14} {:>16} {:>16} {:>18}",
        "parameter", "oracle vs truth", "profiled vs truth", "profiled vs oracle"
    );
    for i in 0..4 {
        let mean_abs = |v: &[f64]| v.iter().map(|x| x.abs()).sum::<f64>() / v.len() as f64;
        let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
        let oracle_mean_abs = mean_abs(&oracle_signed[i]);
        let profiled_mean_abs = mean_abs(&profiled_signed[i]);
        let oracle_mean_signed = mean(&oracle_signed[i]);
        let profiled_mean_signed = mean(&profiled_signed[i]);
        // A simple sign-consistency count: how many of the SEEDS.len() seeds have
        // (profiled - oracle) on the same side of zero — a systematic profiled-vs-oracle bias
        // should point the same way almost every time; noise should not.
        let same_sign_count = oracle_signed[i]
            .iter()
            .zip(&profiled_signed[i])
            .filter(|(o, p)| {
                (**p - **o).is_sign_positive()
                    == (profiled_signed[i][0] - oracle_signed[i][0]).is_sign_positive()
            })
            .count();
        println!(
            "{:<14} mean|err|={:>6.1}% (signed {:>+6.1}%)  mean|err|={:>6.1}% (signed {:>+6.1}%)  same-direction {}/{}",
            names[i],
            oracle_mean_abs * 100.0,
            oracle_mean_signed * 100.0,
            profiled_mean_abs * 100.0,
            profiled_mean_signed * 100.0,
            same_sign_count,
            SEEDS.len(),
        );
    }

    // Evidence export for `validation/nested_random_effects/README.md` (RQ6): with
    // `MANTRA_NESTED_GROUP_HUB_REPORT_DIR` set, every seed's estimates are written to
    // `group_hub_multi_tier_spike.json` there, stamped with the revision; the page computes its
    // table from them.
    if let Some(directory) = std::env::var_os("MANTRA_NESTED_GROUP_HUB_REPORT_DIR") {
        let mut report = serde_json::json!({
            "issue": 81,
            "n_studies": N_STUDIES,
            "n_sites_per_study": N_SITES_PER_STUDY,
            "n_subjects_per_site": N_SUBJECTS_PER_SITE,
            "parameters": names,
            "truth": truth,
            "seeds": per_seed,
        });
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        evidence_provenance::stamp(&mut report, &root);
        let directory = std::path::Path::new(&directory);
        std::fs::create_dir_all(directory).unwrap();
        std::fs::write(
            directory.join("group_hub_multi_tier_spike.json"),
            serde_json::to_string_pretty(&report).unwrap() + "\n",
        )
        .unwrap();
    }
}
