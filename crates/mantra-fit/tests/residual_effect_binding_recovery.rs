//! Issue #81 axis 3 phase 11: real, per-commit parameter-recovery evidence for both residual-
//! effect-binding variants, through the default `Rtr` optimizer — the same claims committed in
//! `validation/nested_random_effects/README.md` (via
//! `examples/residual_effect_binding_recovery_evidence.rs`), at reduced scale (fewer replicates)
//! so this runs as part of `just check` on every commit rather than being evidence produced only on
//! demand. This is what makes the `just validation` recipe a clean redundant-regeneration case
//! rather than an accepted coverage gap: the same generator/model/fit code backs both.
//!
//! **Variant A** (dual-purpose `ETA_CL`) is the scenario the binding grammar was built for.
//! **Variant B** (independent `ETA_SIGMA`) stresses whether any part of the implementation
//! implicitly assumed the bound effect also drives the mean. Per the project's own testing
//! philosophy, each variant's naive control (no `residual_effects` declared) is checked alongside
//! the binding-aware fit — recovery alone is a weak claim without a control that would fail.
//!
//! **A real Rtr bug found and fixed while scoping this phase.** Variant B's binding-aware fit
//! initially froze: `CL`/`V`/`SIGMA_PROP`/`OMEGA_CL` stayed locked at their exact starting values
//! (to 8+ significant digits, every seed) while only the `OMEGA_SIGMA`/correlation entries moved —
//! `Lbfgs` on the identical model/gradient recovered all four normally, ruling out the shared
//! gradient code and pointing at `Rtr`'s own metric/step logic. Root cause: `ETA_SIGMA` has zero
//! mean sensitivity (by Variant B's own design), so `omega_expected_information_metric`'s
//! mean-sensitivity sandwich (`J * dOmega * J^T`) was exactly zero for the `OMEGA_SIGMA`/
//! correlation coordinates — the identical degenerate-block pathology `residual_expected_
//! information_metric` already detects and routes around for a shape-independent residual family
//! (issue #200), just never extended to the Omega block, because no prior scenario had a Subject-
//! level effect with zero mean sensitivity. The Riemannian metric's ridge regularization then
//! turned that exact zero into a near-zero diagonal entry, and dividing the (nonzero) raw gradient
//! by it produced an enormous `grad_riemann` component that swallowed the entire trust-region step
//! budget, leaving nothing for the well-conditioned fixed/residual coordinates. Fixed by adding the
//! same degenerate-block detection and empirical-score-outer-product fallback to
//! `omega_expected_information_metric` that the residual block already had
//! (`expected_information_metric_is_degenerate`/`empirical_score_omega_metric`,
//! `crates/mantra-fit/src/lib.rs`) — this also fixes `NaturalGradient`/`Fisher`'s identical shared
//! metric, not just `Rtr`.
//!
//! A separate, milder and genuinely expected effect remains after that fix: the executable subset
//! has no "declared diagonal-only" structural constraint, so Variant B's `ETA_CL`/`ETA_SIGMA` block
//! still fits a *full* (possibly correlated) 2x2 covariance even though the true generative process
//! is uncorrelated. That cross term is weakly identified at small `N_SUBJECTS`, mildly contaminating
//! the marginal `OMEGA_SIGMA` recovery — `N_SUBJECTS_VARIANT_B` (150) keeps this within a tolerable
//! range (see the looser `OMEGA_SIGMA` bound below) without needing a diagonal-only grammar feature.

#[path = "support/residual_effect_binding.rs"]
mod support;

use mantra_data::SegmentedPopulation;
use mantra_fit::{fit_with_optimizer, FitConfig, FitResult, OptimizerKind};
use mantra_model::{ExecutableModelPlan, RuntimePolicy, ScientificModel};
use support::{
    binding_model, binding_model_variant_b, naive_model, omega_cl, omega_sigma, param,
    simulate_population, simulate_population_variant_b, TRUE_CL, TRUE_OMEGA_CL, TRUE_OMEGA_SIGMA,
    TRUE_SIGMA_PROP, TRUE_V,
};

const SEEDS: [u64; 5] = [1, 2, 3, 4, 5];

fn fit(model: ScientificModel, population: &SegmentedPopulation) -> FitResult {
    let plan: ExecutableModelPlan = model.compile().unwrap();
    let policy = RuntimePolicy::default();
    let config = FitConfig {
        max_iterations: 200,
        ..FitConfig::default()
    };
    fit_with_optimizer(OptimizerKind::Rtr, &plan, population, &policy, &config).unwrap()
}

/// Requires full convergence — the bar for every fit in this file, including Variant B's
/// binding-aware one now that the metric-degeneracy freeze (see the module doc) is fixed.
fn fit_converged(model: ScientificModel, population: &SegmentedPopulation) -> ScientificModel {
    let result = fit(model, population);
    assert!(
        result.converged,
        "fit did not converge: {:?}",
        result.iterations.last()
    );
    result.model
}

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = values.len();
    if n % 2 == 1 {
        values[n / 2]
    } else {
        0.5 * (values[n / 2 - 1] + values[n / 2])
    }
}

fn bias_pct(estimate: f64, truth: f64) -> f64 {
    (estimate - truth) / truth * 100.0
}

/// **Variant A** (dual-purpose `ETA_CL`): the binding-aware fit recovers `SIGMA_PROP`/`OMEGA_CL`
/// with materially less bias than the naive control on the identical replicates.
#[test]
fn variant_a_recovers_sigma_prop_and_omega_cl_better_than_the_naive_control() {
    let start_cl = TRUE_CL * 1.3;
    let start_v = TRUE_V * 0.8;
    let start_sigma = TRUE_SIGMA_PROP * 1.5;
    let start_omega = TRUE_OMEGA_CL * 1.5;

    let mut binding_sigma = Vec::new();
    let mut binding_omega = Vec::new();
    let mut naive_sigma = Vec::new();
    let mut naive_omega = Vec::new();

    for &seed in &SEEDS {
        let population = simulate_population(
            0xA000_0000_0000_0000_u64.wrapping_add(seed),
            support::N_SUBJECTS,
        );

        let binding = fit_converged(
            binding_model(start_cl, start_v, start_sigma, start_omega),
            &population,
        );
        binding_sigma.push(param(&binding, "SIGMA_PROP"));
        binding_omega.push(omega_cl(&binding));

        let naive = fit_converged(
            naive_model(start_cl, start_v, start_sigma, start_omega),
            &population,
        );
        naive_sigma.push(param(&naive, "SIGMA_PROP"));
        naive_omega.push(omega_cl(&naive));
    }

    let binding_sigma_bias = bias_pct(median(binding_sigma), TRUE_SIGMA_PROP).abs();
    let naive_sigma_bias = bias_pct(median(naive_sigma), TRUE_SIGMA_PROP).abs();
    let binding_omega_bias = bias_pct(median(binding_omega), TRUE_OMEGA_CL).abs();
    let naive_omega_bias = bias_pct(median(naive_omega), TRUE_OMEGA_CL).abs();

    println!(
        "variant A: binding SIGMA_PROP bias {binding_sigma_bias:.1}% vs naive \
         {naive_sigma_bias:.1}%; binding OMEGA_CL bias {binding_omega_bias:.1}% vs naive \
         {naive_omega_bias:.1}%"
    );

    assert!(
        binding_sigma_bias < 20.0,
        "binding-aware SIGMA_PROP bias too large: {binding_sigma_bias:.1}%"
    );
    assert!(
        binding_sigma_bias < naive_sigma_bias,
        "binding-aware SIGMA_PROP bias ({binding_sigma_bias:.1}%) should be smaller than the \
         naive control's ({naive_sigma_bias:.1}%)"
    );
    assert!(
        binding_omega_bias < naive_omega_bias,
        "binding-aware OMEGA_CL bias ({binding_omega_bias:.1}%) should be smaller than the naive \
         control's ({naive_omega_bias:.1}%)"
    );
}

/// **Variant B** (independent `ETA_SIGMA`): the binding-aware fit recovers `SIGMA_PROP`/
/// `OMEGA_SIGMA` with materially less bias than the naive control (which has nowhere for the
/// residual-only variance to go but `SIGMA_PROP` itself). The falsifiable prediction this phase's
/// own plan states: because `ETA_CL` and `ETA_SIGMA` are genuinely independent here, the naive
/// control should **not** meaningfully bias `OMEGA_CL` the way variant A's naive control biases it.
#[test]
fn variant_b_recovers_sigma_prop_and_omega_sigma_without_biasing_the_independent_omega_cl() {
    let start_cl = TRUE_CL * 1.3;
    let start_v = TRUE_V * 0.8;
    let start_sigma = TRUE_SIGMA_PROP * 1.5;
    let start_omega_cl = TRUE_OMEGA_CL * 1.5;
    let start_omega_sigma = TRUE_OMEGA_SIGMA * 1.5;

    let mut binding_sigma = Vec::new();
    let mut binding_omega_sigma = Vec::new();
    let mut naive_sigma = Vec::new();
    let mut naive_omega_cl = Vec::new();

    for &seed in &SEEDS {
        let population = simulate_population_variant_b(
            0xB000_0000_0000_0000_u64.wrapping_add(seed),
            support::N_SUBJECTS_VARIANT_B,
        );

        let binding = fit_converged(
            binding_model_variant_b(
                start_cl,
                start_v,
                start_sigma,
                start_omega_cl,
                start_omega_sigma,
            ),
            &population,
        );
        binding_sigma.push(param(&binding, "SIGMA_PROP"));
        binding_omega_sigma.push(omega_sigma(&binding));

        let naive = fit_converged(
            naive_model(start_cl, start_v, start_sigma, start_omega_cl),
            &population,
        );
        naive_sigma.push(param(&naive, "SIGMA_PROP"));
        naive_omega_cl.push(omega_cl(&naive));
    }

    let binding_sigma_bias = bias_pct(median(binding_sigma), TRUE_SIGMA_PROP).abs();
    let naive_sigma_bias = bias_pct(median(naive_sigma), TRUE_SIGMA_PROP).abs();
    let binding_omega_sigma_bias = bias_pct(median(binding_omega_sigma), TRUE_OMEGA_SIGMA).abs();
    let naive_omega_cl_bias = bias_pct(median(naive_omega_cl), TRUE_OMEGA_CL).abs();

    println!(
        "variant B: binding SIGMA_PROP bias {binding_sigma_bias:.1}% vs naive \
         {naive_sigma_bias:.1}%; binding OMEGA_SIGMA bias {binding_omega_sigma_bias:.1}%; naive \
         OMEGA_CL bias {naive_omega_cl_bias:.1}% (should stay small: independent process)"
    );

    assert!(
        binding_sigma_bias < 20.0,
        "binding-aware SIGMA_PROP bias too large: {binding_sigma_bias:.1}%"
    );
    assert!(
        binding_sigma_bias < naive_sigma_bias,
        "binding-aware SIGMA_PROP bias ({binding_sigma_bias:.1}%) should be smaller than the \
         naive control's ({naive_sigma_bias:.1}%)"
    );
    // A looser bound than SIGMA_PROP's: the free (possibly correlated) 2x2 Omega block's cross
    // term is weakly identified against a truly diagonal generative process (see the module doc),
    // which partially contaminates the marginal OMEGA_SIGMA recovery even after the phase 11 fix
    // below resolves the correlation coordinate's own metric degeneracy.
    assert!(
        binding_omega_sigma_bias < 35.0,
        "binding-aware OMEGA_SIGMA bias too large: {binding_omega_sigma_bias:.1}%"
    );
    assert!(
        naive_omega_cl_bias < 20.0,
        "naive control's OMEGA_CL bias should stay small since ETA_CL and ETA_SIGMA are \
         independent, got {naive_omega_cl_bias:.1}%"
    );
}
