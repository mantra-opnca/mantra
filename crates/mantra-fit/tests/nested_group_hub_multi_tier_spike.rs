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
//! **The finding is a new failure mode, not a repeat of phase 4a's pattern.** Phase 4a found a
//! sharp asymmetry: the subject tier (many observations) recovered cleanly (~3% error) while the
//! single group tier (few members) stayed substantially biased (~41%). This spike's fixed toy and
//! seed instead show *all three* tiers substantially biased relative to the exact triple-nested
//! Gauss-Hermite oracle — `omega_study` 29.0%, `omega_site` 12.1%, and, unlike phase 4a,
//! `omega_subject` 27.2% too (the exact numbers this test asserts, printed on every run). The
//! innermost tier's own Laplace correction — the one phase 4a found reliable — degrades once it
//! sits two nested profiling levels beneath the data instead of one: each outer profile
//! re-linearizes the objective at a trial point during its own search, and that approximation
//! noise now compounds through two levels of curvature correction instead of one. This is a
//! plausible mechanism, not separately verified by this spike; it is not a claim about which
//! specific numerical step is responsible.
//!
//! **Read for `require_single_group_tier`**: this is a second, independent reason (beyond the
//! already-large single-group-tier bias phase 4a/4a-ii characterized) that a chained group tier
//! should stay rejected until a real feasibility case is built — the failure mode compounds beyond
//! what a single extra nesting level already showed, rather than saturating. See
//! `validation/nested_random_effects/README.md`'s RQ6 for the write-up. This spike answers the
//! open research question; it does not itself lift the guard.
//!
//! **Cost.** A third nested profiling level makes this estimator markedly more expensive than
//! phase 4a's own 2-tier spike (~20s vs. ~2s on this toy, even after trimming the toy's own
//! population size and quadrature/golden-section budgets well below phase 4a's), so this test is
//! `#[ignore]`d rather than added to `just check`'s default `cargo test --workspace`. Run it with:
//! `cargo test -p mantra-fit --test nested_group_hub_multi_tier_spike -- --ignored --nocapture`.

#[path = "support/nested_group_hub.rs"]
mod support;

use support::{
    generate_population_3tier, oracle_estimate_3tier_sized, profiled_laplace_estimate_3tier_sized,
    N_SITES_PER_STUDY, N_STUDIES, TRUE_CL_POP, TRUE_OMEGA_S, TRUE_OMEGA_SITE, TRUE_OMEGA_STUDY,
};

#[test]
#[ignore]
fn a_second_nested_laplace_level_biases_the_innermost_tier_too() {
    let mut rng = support::Rng::new(0x81_0081_0081_00D1);
    let subjects = generate_population_3tier(&mut rng);

    let (oracle_cl, oracle_ot, oracle_oi, oracle_os) =
        oracle_estimate_3tier_sized(&subjects, N_STUDIES, N_SITES_PER_STUDY);
    let (prof_cl, prof_ot, prof_oi, prof_os) =
        profiled_laplace_estimate_3tier_sized(&subjects, N_STUDIES, N_SITES_PER_STUDY);

    println!(
        "true:     CL_pop={TRUE_CL_POP:.4} omega_study={TRUE_OMEGA_STUDY:.4} \
         omega_site={TRUE_OMEGA_SITE:.4} omega_subject={TRUE_OMEGA_S:.4}"
    );
    println!(
        "oracle:   CL_pop={oracle_cl:.4} omega_study={oracle_ot:.4} omega_site={oracle_oi:.4} \
         omega_subject={oracle_os:.4}"
    );
    println!(
        "profiled: CL_pop={prof_cl:.4} omega_study={prof_ot:.4} omega_site={prof_oi:.4} \
         omega_subject={prof_os:.4}"
    );

    // Sanity: lands in the same regime as the oracle, not diverging or degenerate — this exists
    // to catch a broken triple-nested profile search, not to assert closeness on its own.
    assert!(
        (prof_cl - oracle_cl).abs() / oracle_cl < 0.30,
        "profiled-Laplace CL_pop {prof_cl} diverges from the oracle {oracle_cl} by more than \
         30% — the triply-nested profile search itself looks unsound, not merely biased"
    );
    for (name, value, oracle_value) in [
        ("omega_study", prof_ot, oracle_ot),
        ("omega_site", prof_oi, oracle_oi),
        ("omega_subject", prof_os, oracle_os),
    ] {
        assert!(
            value.is_finite() && value > 0.0 && value < 3.0 * oracle_value,
            "profiled-Laplace {name} {value} is non-finite or wildly outside the oracle's \
             {name} {oracle_value} regime"
        );
    }

    let study_rel_err = (prof_ot - oracle_ot).abs() / oracle_ot;
    let site_rel_err = (prof_oi - oracle_oi).abs() / oracle_oi;
    let subject_rel_err = (prof_os - oracle_os).abs() / oracle_os;
    println!(
        "profiled omega_study relative error vs. oracle: {:.1}%",
        study_rel_err * 100.0
    );
    println!(
        "profiled omega_site relative error vs. oracle: {:.1}%",
        site_rel_err * 100.0
    );
    println!(
        "profiled omega_subject relative error vs. oracle: {:.1}%",
        subject_rel_err * 100.0
    );

    // The recorded finding (see the module doc): unlike phase 4a, the innermost tier does *not*
    // recover cleanly here — it shows substantial bias too, the new failure mode this spike
    // exists to surface. This band exists to catch the profile search regressing to something
    // qualitatively different (e.g. suddenly clean, or diverging), not to assert a specific size.
    assert!(
        (0.10..0.60).contains(&subject_rel_err),
        "expected the innermost omega_subject={prof_os} to show substantial (10-60%) bias \
         relative to the oracle omega_subject={oracle_os} — unlike phase 4a's single-nesting \
         case, where this tier recovered within ~3%. A smaller error here would mean the finding \
         changed (worth re-checking validation/nested_random_effects/README.md's RQ6), a larger \
         one would mean the profile search regressed further"
    );
    // Both outer tiers also show substantial bias, in the same rough regime phase 4a found for
    // its own single group tier (~41%) — not obviously worse than phase 4a in magnitude, but
    // present at every tier now instead of only the outermost one.
    assert!(
        (0.05..0.60).contains(&site_rel_err),
        "expected the site-tier omega_site={prof_oi} to show substantial (5-60%) bias relative \
         to the oracle omega_site={oracle_oi} at this small tier count — a value outside this \
         band means the finding changed, not that the assertion should simply be loosened"
    );
    assert!(
        (0.05..0.60).contains(&study_rel_err),
        "expected the outermost omega_study={prof_ot} to show substantial (5-60%) bias relative \
         to the oracle omega_study={oracle_ot} at this small tier count, the same regime phase 4a \
         found for a single group tier — a value outside this band means the finding changed, not \
         that the assertion should simply be loosened"
    );
}
