//! Issue #81 axis 1 phase 4b-ii-G: validation evidence for the group-hub production fit path
//! (`population_group_laplace_nll_closure`/`fit_trust_region_group_experimental`), cheap enough to
//! run every `just check`.
//!
//! - **Individual-level nested recovery** (primary): `RandomEffectLevel::Group` is designed for a
//!   `<covariate> > individual` nesting on individual (not necessarily aggregate) data -- study,
//!   site, patient-type, or any other declared categorical covariate. This recovers both the
//!   subject-level and group-level variance against a naive control that has nowhere for the
//!   group-level variance to go but the subject-level one.
//! - **Exact closed-form cross-check**: a model linear in eta and kappa_group, where Laplace is
//!   exact, against the independent dense Gaussian marginal.
//!
//! The expensive real-fixture recovery against the real MBMA trial-nested worked example (a
//! genuinely harder identifiability case: aggregate arm-level summaries carry far less information
//! to separate subject- from group-level variance than the individual-level case above) lives only
//! in `examples/group_hub_mbma_recovery_evidence.rs --mode full` (see
//! `support/group_hub_recovery.rs`'s own module doc for why) and is *not* asserted to converge.

#[path = "support/group_hub_recovery.rs"]
mod support;

use support::{
    exact_group_reference, fit_group, fit_naive, individual_cohort, individual_group_plan,
    individual_naive_plan, INDIVIDUAL_TRUE_CL, INDIVIDUAL_TRUE_GROUP_VARIANCE,
    INDIVIDUAL_TRUE_OMEGA_VARIANCE, INDIVIDUAL_TRUE_V,
};

/// The primary evidence for phase 4b-ii-G: on individual-level data generated under the model's own
/// kernel, `fit_trust_region_group_experimental` recovers both variance components; the naive
/// control (no group block at all) has nowhere for the group-level variance to go but the
/// subject-level one, so it must land measurably more biased there on the *same* data.
#[test]
fn fit_group_separates_subject_and_group_variance_that_the_naive_control_conflates() {
    let population = individual_cohort(0x9E37_79B9_7F4A_7C15, 16, 4);
    // Deliberately off in every block, mirroring `crates/mantra-fit/tests/group_fit.rs`'s own
    // perturbed start.
    let group_plan = individual_group_plan(3.0, INDIVIDUAL_TRUE_V, 0.6, 0.16, 0.25);
    let naive_plan = individual_naive_plan(3.0, INDIVIDUAL_TRUE_V, 0.6, 0.16);

    let group_fitted = fit_group(&group_plan, &population, 60);
    let naive_fitted = fit_naive(&naive_plan, &population, 60);

    assert!(
        group_fitted.converged,
        "the group-aware fit must converge: final gradient norm {}",
        group_fitted.final_gradient_norm
    );
    assert!(
        naive_fitted.converged,
        "the naive fit must converge: final gradient norm {}",
        naive_fitted.final_gradient_norm
    );

    let group_cl = group_fitted.parameter("CL");
    assert!(
        (group_cl - INDIVIDUAL_TRUE_CL).abs() / INDIVIDUAL_TRUE_CL < 0.3,
        "CL should recover within 30% of {INDIVIDUAL_TRUE_CL}: fitted {group_cl}"
    );

    let group_omega = group_fitted.subject_variance();
    let naive_omega = naive_fitted.subject_variance();
    println!(
        "fit-group: CL {group_cl:.3} (truth {INDIVIDUAL_TRUE_CL}), subject variance {group_omega:.4} \
(truth {INDIVIDUAL_TRUE_OMEGA_VARIANCE}), group variance {:.4} (truth {INDIVIDUAL_TRUE_GROUP_VARIANCE})",
        group_fitted.group_variance().unwrap()
    );
    println!(
        "naive control: subject variance {naive_omega:.4} (truth {INDIVIDUAL_TRUE_OMEGA_VARIANCE}) \
-- inflated by the group-level variance it has nowhere else to put"
    );
    assert!(
        (group_omega - INDIVIDUAL_TRUE_OMEGA_VARIANCE).abs()
            < (naive_omega - INDIVIDUAL_TRUE_OMEGA_VARIANCE).abs(),
        "the group-aware fit's subject variance ({group_omega}) must be closer to truth \
({INDIVIDUAL_TRUE_OMEGA_VARIANCE}) than the naive control's ({naive_omega}), which has nowhere \
for the group-level variance to go but the subject-level one"
    );

    let group_variance = group_fitted
        .group_variance()
        .expect("the group-aware fit declares a Group-level block");
    assert!(
        (group_variance - INDIVIDUAL_TRUE_GROUP_VARIANCE).abs() / INDIVIDUAL_TRUE_GROUP_VARIANCE
            < 0.5,
        "group variance should recover within 50% of {INDIVIDUAL_TRUE_GROUP_VARIANCE}: fitted \
{group_variance}"
    );
    assert!(
        naive_fitted.group_variance().is_none(),
        "the naive control declares no group-level block"
    );
}

#[test]
fn joint_laplace_matches_the_exact_gaussian_marginal_on_a_model_linear_in_eta_and_kappa_group() {
    for &(omega, sigma_group) in &[(0.2, 0.15), (0.1, 0.3), (0.3, 0.05)] {
        let result = exact_group_reference(omega, sigma_group, 0.4, 4, 3);
        let difference = (result.laplace_nll - result.reference_nll).abs();
        assert!(
            difference < 1e-4,
            "joint_laplace vs the exact Gaussian marginal: {difference} nats (omega={omega}, \
sigma_group={sigma_group})"
        );
        assert!(
            result.design_matrix_max_abs_kernel_mismatch < 1e-6,
            "hand-built design matrix vs the kernel's own sensitivities: {}",
            result.design_matrix_max_abs_kernel_mismatch
        );
    }
}
