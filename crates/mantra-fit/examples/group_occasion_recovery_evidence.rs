//! Quantitative evidence for issue #81 axis 1 item C, phase C-xii: validation evidence for the
//! group+occasion combination (`fit_trust_region_group_occasion_experimental`) beyond
//! `tests/group_occasion_recovery.rs`'s own single-cohort check.
//!
//! Writes `validation/nested_random_effects/reports/group_occasion_recovery_evidence_{smoke,full}.json`
//! (`--mode smoke` or `--mode full`, or an explicit `--output PATH`):
//!
//! - **exact_control** — always computed (cheap): a `generic_ode` ramp linear in `[eta;
//!   kappa_occasion; kappa_group]`, where Laplace is exact, against the independent dense
//!   Gaussian marginal — `support/group_occasion_hub_recovery.rs`'s own oracle.
//! - **recovery** — the naive-control comparison (`tests/group_occasion_recovery.rs`'s own
//!   scenario, generalized to several independently-seeded cohorts and, in `--mode full`, a
//!   larger cohort): `fit_trust_region_group_occasion_experimental` against
//!   `fit_trust_region_occasion_experimental` (no group block at all) on the *same* data, for
//!   CL, subject variance (Omega), occasion variance (Pi), residual SD, and (for the group+
//!   occasion fit only) group variance (Sigma_group).
//!
//! `validation/scripts/plot_group_occasion_recovery.py` renders the README table from this file;
//! nothing in the README's evidence block is typed by hand. The generator, oracle, and model
//! builders are shared with `tests/group_occasion_recovery.rs` via `support/
//! group_occasion_recovery_fixture.rs`/`support/group_occasion_hub_recovery.rs`, so the committed
//! numbers and the every-commit test run identical code.

#[path = "../tests/support/group_occasion_recovery_fixture.rs"]
mod fixture;
#[path = "../tests/support/group_occasion_hub_recovery.rs"]
mod oracle;

use fixture::{
    cl, generate_population, generate_population_with_period, group_occasion_model,
    group_occasion_period_model, median, occasion_only_model, occasion_period_only_model,
    omega_variance, pi_variance, rho_variance, sigma_add, sigma_group_variance, TRUE_CL,
    TRUE_OMEGA_VAR, TRUE_PI_VAR, TRUE_RHO_VAR, TRUE_SIGMA_ADD, TRUE_SIGMA_GROUP_VAR, TRUE_V,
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
use oracle::exact_group_occasion_reference;
use serde_json::json;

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

fn exact_control_evidence() -> serde_json::Value {
    let mut points = Vec::new();
    let mut worst_absolute_difference = 0.0_f64;
    let mut worst_design_mismatch = 0.0_f64;
    for &(omega, pi, sigma_group) in &[(0.2, 0.15, 0.1), (0.1, 0.05, 0.3), (0.3, 0.2, 0.05)] {
        let result = exact_group_occasion_reference(omega, pi, sigma_group, 0.4, 4, 3);
        let difference = result.laplace_nll - result.reference_nll;
        worst_absolute_difference = worst_absolute_difference.max(difference.abs());
        worst_design_mismatch =
            worst_design_mismatch.max(result.design_matrix_max_abs_kernel_mismatch);
        points.push(json!({
            "omega": omega, "pi": pi, "sigma_group": sigma_group,
            "reference_nll": result.reference_nll,
            "joint_laplace_nll": result.laplace_nll,
            "difference": difference,
            "design_matrix_max_abs_kernel_mismatch": result.design_matrix_max_abs_kernel_mismatch,
        }));
    }
    json!({
        "description": "Model linear in eta, kappa_occasion, and kappa_group (generic_ode ramp, additive error): Laplace is exact, so the production group+occasion population value must equal the independent dense Gaussian marginal.",
        "points": points,
        "max_abs_difference": worst_absolute_difference,
        "max_design_matrix_mismatch": worst_design_mismatch,
    })
}

/// Issue #81 axis 1 item C, phase C-xiv: the genuine group+occasion+period *triple* exact
/// control, resolving the gap `group_occasion_information.rs`'s own module doc used to name (the
/// `Rho`/period-tier sandwich previously exercised by dimension only).
fn exact_control_period_evidence() -> serde_json::Value {
    let mut points = Vec::new();
    let mut worst_absolute_difference = 0.0_f64;
    let mut worst_design_mismatch = 0.0_f64;
    for &(omega, pi, rho, sigma_group) in &[
        (0.2, 0.15, 0.1, 0.1),
        (0.1, 0.05, 0.2, 0.3),
        (0.3, 0.2, 0.08, 0.05),
    ] {
        let result =
            oracle::exact_group_occasion_period_reference(omega, pi, rho, sigma_group, 0.4, 4, 3);
        let difference = result.laplace_nll - result.reference_nll;
        worst_absolute_difference = worst_absolute_difference.max(difference.abs());
        worst_design_mismatch =
            worst_design_mismatch.max(result.design_matrix_max_abs_kernel_mismatch);
        points.push(json!({
            "omega": omega, "pi": pi, "rho": rho, "sigma_group": sigma_group,
            "reference_nll": result.reference_nll,
            "joint_laplace_nll": result.laplace_nll,
            "difference": difference,
            "design_matrix_max_abs_kernel_mismatch": result.design_matrix_max_abs_kernel_mismatch,
        }));
    }
    json!({
        "description": "Model linear in eta, kappa_occasion, kappa_period, and kappa_group (generic_ode ramp, additive error, Period nested inside Occasion): Laplace is exact, so the production group+occasion population value must equal the independent dense Gaussian marginal.",
        "points": points,
        "max_abs_difference": worst_absolute_difference,
        "max_design_matrix_mismatch": worst_design_mismatch,
    })
}

struct FitSummary {
    converged: bool,
    cl: f64,
    omega: f64,
    pi: f64,
    sigma_group: Option<f64>,
    sigma: f64,
}

fn fit_group_occasion_summary(
    population: &mantra_data::SegmentedPopulation,
    policy: &RuntimePolicy,
) -> FitSummary {
    let start = group_occasion_model(3.0, TRUE_V, 0.6, 0.16, 0.12, 0.25);
    let config = GroupOccasionFitConfig {
        fit: FitConfig {
            max_iterations: 400,
            gradient_tolerance: 1e-4,
            ..FitConfig::default()
        },
        logdet_step: 1e-4,
    };
    let result = fit_trust_region_group_occasion_experimental(&start, population, policy, &config)
        .expect("the group+occasion fit runs to completion");
    FitSummary {
        converged: result.converged,
        cl: cl(&result.model),
        omega: omega_variance(&result.model.random_effects),
        pi: pi_variance(&result.model.random_effects),
        sigma_group: sigma_group_variance(&result.model.random_effects),
        sigma: sigma_add(&result.model),
    }
}

fn fit_naive_summary(
    population: &mantra_data::SegmentedPopulation,
    policy: &RuntimePolicy,
) -> FitSummary {
    let start = occasion_only_model(3.0, TRUE_V, 0.6, 0.16, 0.12);
    let config = OccasionFitConfig {
        fit: FitConfig {
            max_iterations: 60,
            gradient_tolerance: 1e-4,
            ..FitConfig::default()
        },
        inner: OccasionInnerTreatment::WarmStartWithPredictor,
        logdet_gradient: LogdetGradientCandidate::LinearizedModeCentralFiniteDifference {
            step: 1e-4,
        },
    };
    let result = fit_trust_region_occasion_experimental(&start, population, policy, &config)
        .expect("the naive occasion-only fit runs to completion");
    FitSummary {
        converged: result.converged,
        cl: cl(&result.model),
        omega: omega_variance(&result.model.random_effects),
        pi: pi_variance(&result.model.random_effects),
        sigma_group: None,
        sigma: sigma_add(&result.model),
    }
}

/// Several independently-seeded group+occasion cohorts, `fit_trust_region_group_occasion_
/// experimental` against the naive occasion-only control (no group block at all) on the *same*
/// data — the naive control has nowhere for the group-level variance to go but the subject-level
/// one, so it must land measurably more biased there.
fn recovery_evidence(
    seeds: &[u64],
    n_groups: usize,
    subjects_per_group: usize,
) -> serde_json::Value {
    let policy = RuntimePolicy {
        eta_tolerance: 1e-9,
        eta_max_iterations: 100,
        ..RuntimePolicy::default()
    };
    let (mut group_cl, mut group_omega, mut group_pi, mut group_sigma_group, mut group_sigma) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let (mut naive_cl, mut naive_omega, mut naive_pi, mut naive_sigma) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut converged = 0;
    for &seed in seeds {
        let population = generate_population(seed, n_groups, subjects_per_group);
        let group_fitted = fit_group_occasion_summary(&population, &policy);
        let naive_fitted = fit_naive_summary(&population, &policy);
        converged += usize::from(group_fitted.converged && naive_fitted.converged);
        group_cl.push(group_fitted.cl);
        group_omega.push(group_fitted.omega);
        group_pi.push(group_fitted.pi);
        group_sigma_group.push(
            group_fitted
                .sigma_group
                .expect("the group+occasion fit declares a Group-level block"),
        );
        group_sigma.push(group_fitted.sigma);
        naive_cl.push(naive_fitted.cl);
        naive_omega.push(naive_fitted.omega);
        naive_pi.push(naive_fitted.pi);
        naive_sigma.push(naive_fitted.sigma);
    }
    let (cl_m, omega_m, pi_m, sigma_group_m, sigma_m) = (
        median(group_cl),
        median(group_omega),
        median(group_pi),
        median(group_sigma_group),
        median(group_sigma),
    );
    let (naive_cl_m, naive_omega_m, naive_pi_m, naive_sigma_m) = (
        median(naive_cl),
        median(naive_omega),
        median(naive_pi),
        median(naive_sigma),
    );
    json!({
        "description": "N independently-seeded group+occasion cohorts: fit_trust_region_group_occasion_experimental against the naive occasion-only control (no group block at all) on the *same* data.",
        "n_groups": n_groups,
        "subjects_per_group": subjects_per_group,
        "fits": seeds.len(),
        "converged": converged,
        "truth": {
            "cl": TRUE_CL,
            "subject_variance": TRUE_OMEGA_VAR,
            "occasion_variance": TRUE_PI_VAR,
            "group_variance": TRUE_SIGMA_GROUP_VAR,
            "residual_sd": TRUE_SIGMA_ADD,
        },
        "fit_group_occasion": {
            "cl_median": cl_m,
            "cl_relative_error": (cl_m - TRUE_CL) / TRUE_CL,
            "subject_variance_median": omega_m,
            "subject_variance_relative_error": (omega_m - TRUE_OMEGA_VAR) / TRUE_OMEGA_VAR,
            "occasion_variance_median": pi_m,
            "occasion_variance_relative_error": (pi_m - TRUE_PI_VAR) / TRUE_PI_VAR,
            "group_variance_median": sigma_group_m,
            "group_variance_relative_error":
                (sigma_group_m - TRUE_SIGMA_GROUP_VAR) / TRUE_SIGMA_GROUP_VAR,
            "residual_sd_median": sigma_m,
            "residual_sd_relative_error": (sigma_m - TRUE_SIGMA_ADD) / TRUE_SIGMA_ADD,
        },
        "naive_control": {
            "cl_median": naive_cl_m,
            "cl_relative_error": (naive_cl_m - TRUE_CL) / TRUE_CL,
            "subject_variance_median": naive_omega_m,
            "subject_variance_relative_error": (naive_omega_m - TRUE_OMEGA_VAR) / TRUE_OMEGA_VAR,
            "occasion_variance_median": naive_pi_m,
            "occasion_variance_relative_error": (naive_pi_m - TRUE_PI_VAR) / TRUE_PI_VAR,
            "residual_sd_median": naive_sigma_m,
            "residual_sd_relative_error": (naive_sigma_m - TRUE_SIGMA_ADD) / TRUE_SIGMA_ADD,
        },
    })
}

struct TripleFitSummary {
    converged: bool,
    cl: f64,
    omega: f64,
    pi: f64,
    rho: Option<f64>,
    sigma_group: Option<f64>,
    sigma: f64,
}

fn fit_group_occasion_period_summary(
    population: &mantra_data::SegmentedPopulation,
    policy: &RuntimePolicy,
) -> TripleFitSummary {
    let start = group_occasion_period_model(3.0, TRUE_V, 0.6, 0.16, 0.12, 0.10, 0.25);
    let config = GroupOccasionFitConfig {
        fit: FitConfig {
            max_iterations: 400,
            gradient_tolerance: 1e-4,
            ..FitConfig::default()
        },
        logdet_step: 1e-4,
    };
    let result = fit_trust_region_group_occasion_experimental(&start, population, policy, &config)
        .expect("the group+occasion+period fit runs to completion");
    TripleFitSummary {
        converged: result.converged,
        cl: cl(&result.model),
        omega: omega_variance(&result.model.random_effects),
        pi: pi_variance(&result.model.random_effects),
        rho: rho_variance(&result.model.random_effects),
        sigma_group: sigma_group_variance(&result.model.random_effects),
        sigma: sigma_add(&result.model),
    }
}

/// Naive #1: occasion+period only, no group block (fit via the sole production occasion+period
/// fitter, already period-capable per axis-2 phase 4).
fn fit_naive_occasion_period_summary(
    population: &mantra_data::SegmentedPopulation,
    policy: &RuntimePolicy,
) -> TripleFitSummary {
    let start = occasion_period_only_model(3.0, TRUE_V, 0.6, 0.16, 0.12, 0.10);
    let config = OccasionFitConfig {
        fit: FitConfig {
            max_iterations: 200,
            gradient_tolerance: 1e-4,
            ..FitConfig::default()
        },
        inner: OccasionInnerTreatment::WarmStartWithPredictor,
        logdet_gradient: LogdetGradientCandidate::LinearizedModeCentralFiniteDifference {
            step: 1e-4,
        },
    };
    let result = fit_trust_region_occasion_experimental(&start, population, policy, &config)
        .expect("the naive occasion+period-only fit runs to completion");
    TripleFitSummary {
        converged: result.converged,
        cl: cl(&result.model),
        omega: omega_variance(&result.model.random_effects),
        pi: pi_variance(&result.model.random_effects),
        rho: rho_variance(&result.model.random_effects),
        sigma_group: None,
        sigma: sigma_add(&result.model),
    }
}

/// Naive #2: group+occasion only, no period block (reuses the pair's own truth model/fitter).
fn fit_naive_group_occasion_summary(
    population: &mantra_data::SegmentedPopulation,
    policy: &RuntimePolicy,
) -> TripleFitSummary {
    let start = group_occasion_model(3.0, TRUE_V, 0.6, 0.16, 0.12, 0.25);
    let config = GroupOccasionFitConfig {
        fit: FitConfig {
            max_iterations: 400,
            gradient_tolerance: 1e-4,
            ..FitConfig::default()
        },
        logdet_step: 1e-4,
    };
    let result = fit_trust_region_group_occasion_experimental(&start, population, policy, &config)
        .expect("the naive group+occasion-only fit runs to completion");
    TripleFitSummary {
        converged: result.converged,
        cl: cl(&result.model),
        omega: omega_variance(&result.model.random_effects),
        pi: pi_variance(&result.model.random_effects),
        rho: rho_variance(&result.model.random_effects),
        sigma_group: sigma_group_variance(&result.model.random_effects),
        sigma: sigma_add(&result.model),
    }
}

/// Issue #81 axis 1, phase C-xvi: the deferred recovery evidence from phase C-xiv item (3) — the
/// group+occasion+period *triple*'s own naive-control comparison, beyond the closed-form
/// value-agreement oracle in [`exact_control_period_evidence`]. Two naive controls on the same
/// cohort: dropping the group block (naive #1) or the period block (naive #2), mirroring
/// [`recovery_evidence`]'s own pattern one random-effect tier deeper.
fn recovery_period_evidence(
    seeds: &[u64],
    n_groups: usize,
    subjects_per_group: usize,
) -> serde_json::Value {
    let policy = RuntimePolicy {
        eta_tolerance: 1e-9,
        eta_max_iterations: 100,
        ..RuntimePolicy::default()
    };
    let (mut t_cl, mut t_omega, mut t_pi, mut t_rho, mut t_sigma_group, mut t_sigma) = (
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
    );
    let (mut n1_omega, mut n2_pi) = (Vec::new(), Vec::new());
    let mut converged = 0;
    for &seed in seeds {
        let population = generate_population_with_period(seed, n_groups, subjects_per_group);
        let truth = fit_group_occasion_period_summary(&population, &policy);
        let naive1 = fit_naive_occasion_period_summary(&population, &policy);
        let naive2 = fit_naive_group_occasion_summary(&population, &policy);
        converged += usize::from(truth.converged && naive1.converged && naive2.converged);
        t_cl.push(truth.cl);
        t_omega.push(truth.omega);
        t_pi.push(truth.pi);
        t_rho.push(
            truth
                .rho
                .expect("the truth fit declares a Period-level block"),
        );
        t_sigma_group.push(
            truth
                .sigma_group
                .expect("the truth fit declares a Group-level block"),
        );
        t_sigma.push(truth.sigma);
        n1_omega.push(naive1.omega);
        n2_pi.push(naive2.pi);
    }
    let (cl_m, omega_m, pi_m, rho_m, sigma_group_m, sigma_m) = (
        median(t_cl),
        median(t_omega),
        median(t_pi),
        median(t_rho),
        median(t_sigma_group),
        median(t_sigma),
    );
    let (naive1_omega_m, naive2_pi_m) = (median(n1_omega), median(n2_pi));
    json!({
        "description": "N independently-seeded group+occasion+period cohorts: fit_trust_region_group_occasion_experimental against two naive controls (no group block; no period block) on the *same* data.",
        "n_groups": n_groups,
        "subjects_per_group": subjects_per_group,
        "fits": seeds.len(),
        "converged": converged,
        "truth": {
            "cl": TRUE_CL,
            "subject_variance": TRUE_OMEGA_VAR,
            "occasion_variance": TRUE_PI_VAR,
            "period_variance": TRUE_RHO_VAR,
            "group_variance": TRUE_SIGMA_GROUP_VAR,
            "residual_sd": TRUE_SIGMA_ADD,
        },
        "fit_group_occasion_period": {
            "cl_median": cl_m,
            "cl_relative_error": (cl_m - TRUE_CL) / TRUE_CL,
            "subject_variance_median": omega_m,
            "subject_variance_relative_error": (omega_m - TRUE_OMEGA_VAR) / TRUE_OMEGA_VAR,
            "occasion_variance_median": pi_m,
            "occasion_variance_relative_error": (pi_m - TRUE_PI_VAR) / TRUE_PI_VAR,
            "period_variance_median": rho_m,
            "period_variance_relative_error": (rho_m - TRUE_RHO_VAR) / TRUE_RHO_VAR,
            "group_variance_median": sigma_group_m,
            "group_variance_relative_error":
                (sigma_group_m - TRUE_SIGMA_GROUP_VAR) / TRUE_SIGMA_GROUP_VAR,
            "residual_sd_median": sigma_m,
            "residual_sd_relative_error": (sigma_m - TRUE_SIGMA_ADD) / TRUE_SIGMA_ADD,
        },
        "naive_occasion_period_control": {
            "subject_variance_median": naive1_omega_m,
            "subject_variance_relative_error": (naive1_omega_m - TRUE_OMEGA_VAR) / TRUE_OMEGA_VAR,
        },
        "naive_group_occasion_control": {
            "occasion_variance_median": naive2_pi_m,
            "occasion_variance_relative_error": (naive2_pi_m - TRUE_PI_VAR) / TRUE_PI_VAR,
        },
    })
}

fn main() {
    let (mode, output) = args();
    let (seeds, n_groups, subjects_per_group): (&[u64], usize, usize) = match mode {
        Mode::Smoke => (&[0x81_0C0D_E081_0C0D, 0x1234_5678_9ABC_DEF0], 8, 4),
        Mode::Full => (
            &[
                0x81_0C0D_E081_0C0D,
                0x1234_5678_9ABC_DEF0,
                0xC0FF_EE00_ABCD_EF01,
                0x9E37_79B9_7F4A_7C15,
                0xA5A5_5A5A_1234_5678,
                0xDEAD_BEEF_1234_5678,
            ],
            16,
            6,
        ),
    };
    // The triple's own cohort is larger than the pair's above at every mode: a fourth
    // simultaneously-estimated random-effect tier is harder to identify per subject than the
    // pair's three (`tests/group_occasion_recovery.rs`'s own `naive_controls_misattribute_the_
    // group_and_period_variance` test found the pair's smoke-scale cohort insufficient).
    let (period_seeds, period_n_groups, period_subjects_per_group): (&[u64], usize, usize) =
        match mode {
            Mode::Smoke => (&[0x81_0C0D_E081_0C16, 0x1234_5678_9ABC_DEF0], 12, 6),
            Mode::Full => (
                &[
                    0x81_0C0D_E081_0C16,
                    0x1234_5678_9ABC_DEF0,
                    0xC0FF_EE00_ABCD_EF01,
                    0x9E37_79B9_7F4A_7C15,
                ],
                12,
                6,
            ),
        };
    let evidence = json!({
        "exact_control": exact_control_evidence(),
        "exact_control_period": exact_control_period_evidence(),
        "recovery": recovery_evidence(seeds, n_groups, subjects_per_group),
        "recovery_period": recovery_period_evidence(
            period_seeds,
            period_n_groups,
            period_subjects_per_group,
        ),
    });

    let default_relative = match mode {
        Mode::Smoke => {
            "../../validation/nested_random_effects/reports/group_occasion_recovery_evidence_smoke.json"
        }
        Mode::Full => {
            "../../validation/nested_random_effects/reports/group_occasion_recovery_evidence_full.json"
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
    println!(
        "  exact control: max |difference| = {:.2e} nats (design mismatch {:.2e})",
        evidence["exact_control"]["max_abs_difference"]
            .as_f64()
            .unwrap(),
        evidence["exact_control"]["max_design_matrix_mismatch"]
            .as_f64()
            .unwrap(),
    );
    println!(
        "  exact control (triple, +period): max |difference| = {:.2e} nats (design mismatch {:.2e})",
        evidence["exact_control_period"]["max_abs_difference"]
            .as_f64()
            .unwrap(),
        evidence["exact_control_period"]["max_design_matrix_mismatch"]
            .as_f64()
            .unwrap(),
    );
    let recovery = &evidence["recovery"];
    println!(
        "  recovery: fit-group-occasion subject variance {:.4} ({:+.1}%) vs. naive {:.4} \
         ({:+.1}%); group variance {:.4} ({:+.1}%); {}/{} converged",
        recovery["fit_group_occasion"]["subject_variance_median"]
            .as_f64()
            .unwrap(),
        100.0
            * recovery["fit_group_occasion"]["subject_variance_relative_error"]
                .as_f64()
                .unwrap(),
        recovery["naive_control"]["subject_variance_median"]
            .as_f64()
            .unwrap(),
        100.0
            * recovery["naive_control"]["subject_variance_relative_error"]
                .as_f64()
                .unwrap(),
        recovery["fit_group_occasion"]["group_variance_median"]
            .as_f64()
            .unwrap(),
        100.0
            * recovery["fit_group_occasion"]["group_variance_relative_error"]
                .as_f64()
                .unwrap(),
        recovery["converged"].as_u64().unwrap(),
        recovery["fits"].as_u64().unwrap(),
    );
    let recovery_period = &evidence["recovery_period"];
    println!(
        "  recovery (triple): fit-group-occasion-period subject variance {:.4}, occasion \
         variance {:.4}, period variance {:.4}, group variance {:.4}; naive (no group) subject \
         variance {:.4}; naive (no period) occasion variance {:.4}; {}/{} converged",
        recovery_period["fit_group_occasion_period"]["subject_variance_median"]
            .as_f64()
            .unwrap(),
        recovery_period["fit_group_occasion_period"]["occasion_variance_median"]
            .as_f64()
            .unwrap(),
        recovery_period["fit_group_occasion_period"]["period_variance_median"]
            .as_f64()
            .unwrap(),
        recovery_period["fit_group_occasion_period"]["group_variance_median"]
            .as_f64()
            .unwrap(),
        recovery_period["naive_occasion_period_control"]["subject_variance_median"]
            .as_f64()
            .unwrap(),
        recovery_period["naive_group_occasion_control"]["occasion_variance_median"]
            .as_f64()
            .unwrap(),
        recovery_period["converged"].as_u64().unwrap(),
        recovery_period["fits"].as_u64().unwrap(),
    );
}
