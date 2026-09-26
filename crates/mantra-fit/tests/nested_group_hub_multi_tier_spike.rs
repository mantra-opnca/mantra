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
//! **The finding, over 6 seeds at this fixed size**: tier-specific, not the uniform "every tier
//! biased" claim the single-seed draft made. `omega_site` (middle tier) shows a consistent extra
//! downward bias relative to the oracle — profiled below oracle in 6/6 seeds, mean signed error
//! -28.3% (profiled) vs. -15.3% (oracle) relative to truth. `omega_study` (outermost) leans the
//! same way but less cleanly (5/6 seeds), both estimators biased *high* relative to truth (oracle
//! +28.2%, profiled +13.4% mean signed) — the profiled estimate is actually the less-biased one
//! on average here. `omega_subject` (innermost, the tier phase 4a found reliable) shows **no**
//! consistent extra bias: only 2/6 seeds agree on the sign of profiled-vs-oracle, indistinguishable
//! from noise at this seed count. So the answer to the "does it introduce a new failure mode at
//! the innermost tier" question is: not detectably, at 6 seeds — the single-seed draft's claim to
//! the contrary was itself an artifact of that one draw's oracle noise, exactly the risk the
//! "why several seeds" note above describes. The middle tier's consistent extra bias is the one
//! part of the original finding that survives averaging.
//!
//! See `validation/nested_random_effects/README.md`'s RQ6 for the full table and the resulting,
//! properly hedged finding. This spike answers the open research question; it does not lift the
//! `require_single_group_tier` guard either way.
//!
//! **Cost.** A third nested profiling level makes this estimator markedly more expensive than
//! phase 4a's own 2-tier spike, and averaging over several seeds multiplies that further, so this
//! test is `#[ignore]`d rather than added to `just check`'s default `cargo test --workspace`. Run
//! it with: `cargo test -p mantra-fit --test nested_group_hub_multi_tier_spike -- --ignored --nocapture`.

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
#[ignore]
fn profiled_vs_oracle_bias_across_seeds_is_tier_specific() {
    let truth = [TRUE_CL_POP, TRUE_OMEGA_STUDY, TRUE_OMEGA_SITE, TRUE_OMEGA_S];
    let names = ["CL_pop", "omega_study", "omega_site", "omega_subject"];

    // Per-seed (oracle - truth)/truth and (profiled - truth)/truth, signed — a systematic bias
    // shows up as a consistent sign and magnitude across seeds; sampling noise does not.
    let mut oracle_signed: [Vec<f64>; 4] = Default::default();
    let mut profiled_signed: [Vec<f64>; 4] = Default::default();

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
}
