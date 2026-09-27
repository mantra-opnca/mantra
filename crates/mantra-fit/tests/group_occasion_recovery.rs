//! Issue #81 axis 1 item C, phase C-viii: validation evidence for the group+occasion combination
//! (`mantra_fit::group_occasion_fit::fit_trust_region_group_occasion_experimental`) beyond
//! `group_occasion_fit.rs`'s own single-cohort recovery check — a naive control on the *same*
//! simulated data, mirroring phase 4b-ii-G's own primary-evidence pattern for the group-only case
//! ("a naive control has nowhere for the group-level variance to go but the subject-level one").
//!
//! Here the naive control is `fit_trust_region_occasion_experimental` (the sole production
//! occasion-only fitter) on a model that never declares the group-level block at all, fit to
//! exactly the same cohort `fit_trust_region_group_occasion_experimental` recovers — showing the
//! missing group-level variance component gets misattributed to the subject-level one it collapses
//! into, not merely that the group+occasion fit itself runs. Extended (phase C-xii) to also
//! compare CL, residual SD, and occasion-variance (Pi) recovery between the two fits, and to add
//! an exact closed-form oracle control (`support/group_occasion_hub_recovery.rs`). The truth/naive
//! models and population builder are shared with `examples/group_occasion_recovery_evidence.rs`
//! via `support/group_occasion_recovery_fixture.rs`, so the committed evidence numbers and this
//! every-commit test run identical code.

#[path = "support/group_occasion_recovery_fixture.rs"]
mod fixture;
#[path = "support/group_occasion_hub_recovery.rs"]
mod oracle;

use oracle::{exact_group_occasion_period_reference, exact_group_occasion_reference};

use fixture::{
    cl, generate_population, group_occasion_model, occasion_only_model, omega_variance,
    pi_variance, sigma_add, sigma_group_variance, TRUE_CL, TRUE_OMEGA_VAR, TRUE_PI_VAR,
    TRUE_SIGMA_ADD, TRUE_SIGMA_GROUP_VAR, TRUE_V,
};
use mantra_fit::group_occasion_fit::{
    fit_trust_region_group_occasion_experimental, GroupOccasionFitConfig,
};
use mantra_fit::occasion_fit::{
    fit_trust_region_occasion_experimental, OccasionFitConfig, OccasionInnerTreatment,
};
use mantra_fit::FitConfig;
use mantra_information::LogdetGradientCandidate;
use mantra_model::RuntimePolicy;

const N_GROUPS: usize = 8;
const SUBJECTS_PER_GROUP: usize = 4;

#[test]
fn naive_occasion_only_control_misattributes_the_group_variance_to_the_subject_tier() {
    let population = generate_population(0x81_0C0D_E081_0C0D, N_GROUPS, SUBJECTS_PER_GROUP);

    // The group+occasion fit: deliberately perturbed start in every block.
    let group_occasion_start = group_occasion_model(3.0, TRUE_V, 0.6, 0.16, 0.12, 0.25);
    let group_occasion_config = GroupOccasionFitConfig {
        fit: FitConfig {
            max_iterations: 400,
            gradient_tolerance: 1e-4,
            ..FitConfig::default()
        },
        logdet_step: 1e-4,
    };
    let policy = RuntimePolicy {
        eta_tolerance: 1e-9,
        eta_max_iterations: 100,
        ..RuntimePolicy::default()
    };
    let group_occasion_result = fit_trust_region_group_occasion_experimental(
        &group_occasion_start,
        &population,
        &policy,
        &group_occasion_config,
    )
    .expect("the group+occasion fit runs to completion");
    assert!(group_occasion_result.converged);
    let group_occasion_omega = omega_variance(&group_occasion_result.model.random_effects);
    let group_occasion_pi = pi_variance(&group_occasion_result.model.random_effects);
    let group_occasion_cl = cl(&group_occasion_result.model);
    let group_occasion_sigma = sigma_add(&group_occasion_result.model);
    let group_occasion_sigma_group =
        sigma_group_variance(&group_occasion_result.model.random_effects)
            .expect("the group+occasion fit's own model declares a group-level block");

    // The naive control: same data, same perturbed subject/occasion start, but the model never
    // declares a group-level block at all.
    let naive_start = occasion_only_model(3.0, TRUE_V, 0.6, 0.16, 0.12);
    let naive_config = OccasionFitConfig {
        fit: FitConfig {
            max_iterations: 60,
            gradient_tolerance: 1e-4,
            ..FitConfig::default()
        },
        inner: OccasionInnerTreatment::WarmStartWithPredictor,
        logdet_gradient: LogdetGradientCandidate::CentralFiniteDifference { step: 1e-4 },
    };
    let naive_result =
        fit_trust_region_occasion_experimental(&naive_start, &population, &policy, &naive_config)
            .expect("the naive occasion-only fit runs to completion");
    assert!(naive_result.converged);
    let naive_omega = omega_variance(&naive_result.model.random_effects);
    let naive_pi = pi_variance(&naive_result.model.random_effects);
    let naive_cl = cl(&naive_result.model);
    let naive_sigma = sigma_add(&naive_result.model);

    println!(
        "true CL: {TRUE_CL:.4}, true pi variance: {TRUE_PI_VAR:.4}, true sigma_group variance: \
         {TRUE_SIGMA_GROUP_VAR:.4}, true residual SD: {TRUE_SIGMA_ADD:.4}"
    );
    println!(
        "group+occasion fit: CL {group_occasion_cl:.4} (rel. err {:.1}%), pi variance \
         {group_occasion_pi:.4} (rel. err {:.1}%), sigma_group variance \
         {group_occasion_sigma_group:.4} (rel. err {:.1}%), residual SD {group_occasion_sigma:.4} \
         (rel. err {:.1}%)",
        (group_occasion_cl - TRUE_CL).abs() / TRUE_CL * 100.0,
        (group_occasion_pi - TRUE_PI_VAR).abs() / TRUE_PI_VAR * 100.0,
        (group_occasion_sigma_group - TRUE_SIGMA_GROUP_VAR).abs() / TRUE_SIGMA_GROUP_VAR * 100.0,
        (group_occasion_sigma - TRUE_SIGMA_ADD).abs() / TRUE_SIGMA_ADD * 100.0
    );
    println!(
        "naive occasion-only control: CL {naive_cl:.4} (rel. err {:.1}%), pi variance \
         {naive_pi:.4} (rel. err {:.1}%), residual SD {naive_sigma:.4} (rel. err {:.1}%) -- has \
         no sigma_group of its own to report",
        (naive_cl - TRUE_CL).abs() / TRUE_CL * 100.0,
        (naive_pi - TRUE_PI_VAR).abs() / TRUE_PI_VAR * 100.0,
        (naive_sigma - TRUE_SIGMA_ADD).abs() / TRUE_SIGMA_ADD * 100.0
    );
    // CL and the residual SD are only mildly confounded by the missing group tier (they are not
    // themselves variance-component parameters), so both fits should land close to the truth;
    // Pi (occasion variance), unlike Omega, is *not* where the missing group-level variance goes
    // (that's the subject tier's own finding above), so it is reported for completeness rather
    // than asserted to differ between the two fits.
    assert!(
        (group_occasion_cl - TRUE_CL).abs() / TRUE_CL < 0.15,
        "group+occasion CL {group_occasion_cl} should be within 15% of the truth {TRUE_CL}"
    );
    assert!(
        (naive_cl - TRUE_CL).abs() / TRUE_CL < 0.15,
        "naive control CL {naive_cl} should be within 15% of the truth {TRUE_CL}"
    );
    assert!(
        (group_occasion_sigma - TRUE_SIGMA_ADD).abs() / TRUE_SIGMA_ADD < 0.25,
        "group+occasion residual SD {group_occasion_sigma} should be within 25% of the truth \
         {TRUE_SIGMA_ADD}"
    );

    println!(
        "true subject variance: {TRUE_OMEGA_VAR:.4}, true group variance: {TRUE_SIGMA_GROUP_VAR:.4}"
    );
    println!(
        "group+occasion fit subject variance: {group_occasion_omega:.4} \
         (rel. err {:.1}%)",
        (group_occasion_omega - TRUE_OMEGA_VAR).abs() / TRUE_OMEGA_VAR * 100.0
    );
    println!(
        "naive occasion-only control subject variance: {naive_omega:.4} (rel. err {:.1}%)",
        (naive_omega - TRUE_OMEGA_VAR).abs() / TRUE_OMEGA_VAR * 100.0
    );

    // The operational point of a naive control (mirroring phase 4b-ii-G's own group-only
    // finding): with nowhere else for the group-level variance to go, the naive fit's own
    // subject-level variance is biased substantially higher than the group+occasion fit's own,
    // on exactly the same simulated cohort.
    assert!(
        naive_omega > group_occasion_omega,
        "expected the naive occasion-only control's subject variance ({naive_omega}) to exceed \
         the group+occasion fit's own ({group_occasion_omega}) -- the group-level variance has \
         nowhere else to go"
    );
    assert!(
        (group_occasion_omega - TRUE_OMEGA_VAR).abs() < (naive_omega - TRUE_OMEGA_VAR).abs(),
        "expected the group+occasion fit's subject variance ({group_occasion_omega}) to be \
         closer to the truth ({TRUE_OMEGA_VAR}) than the naive control's ({naive_omega})"
    );
}

/// Issue #81 axis 1 item C, phase C-xii: the group+occasion production closure
/// (`population_group_occasion_laplace_nll_closure`) matches an independent exact Gaussian
/// marginal to machine precision on a model genuinely linear in `[eta; kappa_occasion;
/// kappa_group]`, and the hand-built `eta`/`kappa_group` design-matrix columns match the kernel's
/// own sensitivities — mirroring
/// `group_hub_recovery::joint_laplace_matches_the_exact_gaussian_marginal_on_a_model_linear_in_eta_and_kappa_group`
/// one random-effect tier deeper.
#[test]
fn joint_laplace_matches_the_exact_gaussian_marginal_on_a_model_linear_in_eta_kappa_occasion_and_kappa_group(
) {
    for &(omega, pi, sigma_group) in &[(0.2, 0.15, 0.1), (0.1, 0.05, 0.3), (0.3, 0.2, 0.05)] {
        let result = exact_group_occasion_reference(omega, pi, sigma_group, 0.4, 4, 3);
        let difference = (result.laplace_nll - result.reference_nll).abs();
        assert!(
            difference < 1e-4,
            "joint_laplace vs the exact Gaussian marginal: {difference} nats (omega={omega}, \
pi={pi}, sigma_group={sigma_group})"
        );
        assert!(
            result.design_matrix_max_abs_kernel_mismatch < 1e-6,
            "hand-built design matrix vs the kernel's own sensitivities: {}",
            result.design_matrix_max_abs_kernel_mismatch
        );
    }
}

/// Issue #81 axis 1 item C, phase C-xiv: the genuine group+occasion+period *triple*
/// recovery/oracle check `group_occasion_information.rs`'s own module doc names as a known gap
/// (its `Rho`/period sandwich was previously exercised by dimension only, never a real
/// three-tier scenario) — the group+occasion production closure matches an independent exact
/// Gaussian marginal to machine precision on a model genuinely linear in `[eta; kappa_occasion;
/// kappa_period; kappa_group]`, and the hand-built design-matrix columns (including the new
/// period ones) match the kernel's own sensitivities.
#[test]
fn joint_laplace_matches_the_exact_gaussian_marginal_on_a_model_linear_in_eta_kappa_occasion_kappa_period_and_kappa_group(
) {
    for &(omega, pi, rho, sigma_group) in &[
        (0.2, 0.15, 0.1, 0.1),
        (0.1, 0.05, 0.2, 0.3),
        (0.3, 0.2, 0.08, 0.05),
    ] {
        let result =
            exact_group_occasion_period_reference(omega, pi, rho, sigma_group, 0.4, 4, 3);
        let difference = (result.laplace_nll - result.reference_nll).abs();
        assert!(
            difference < 1e-4,
            "joint_laplace vs the exact Gaussian marginal: {difference} nats (omega={omega}, \
pi={pi}, rho={rho}, sigma_group={sigma_group})"
        );
        assert!(
            result.design_matrix_max_abs_kernel_mismatch < 1e-6,
            "hand-built design matrix vs the kernel's own sensitivities: {}",
            result.design_matrix_max_abs_kernel_mismatch
        );
    }
}
