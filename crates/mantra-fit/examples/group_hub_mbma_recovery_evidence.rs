//! Quantitative evidence for issue #81 axis 1 phase 4b-ii-G: validation evidence for the group-hub
//! production fit path (`population_group_laplace_nll_closure`/`fit_trust_region_group_
//! experimental`).
//!
//! Writes `validation/nested_random_effects/reports/group_hub_mbma_recovery_evidence_{smoke,full}.json`
//! (`--mode smoke` or `--mode full`, or an explicit `--output PATH`):
//!
//! - **exact_control** — always computed (cheap): a model linear in eta and kappa_group, where
//!   Laplace is exact, against the independent dense Gaussian marginal — the group-hub sibling of
//!   issue #52/axis 2's own `linear_control`/`exact_reference`.
//! - **individual_recovery** — the **primary** evidence, computed in both modes (cheap: a
//!   closed-form one-compartment kernel, not `generic_ode`): `RandomEffectLevel::Group` is designed
//!   for a `<covariate> > individual` nesting on individual data (study, site, patient-type, or any
//!   other declared categorical covariate), not only the aggregate-data MBMA scenario below.
//!   Several independently-seeded cohorts, `fit_trust_region_group_experimental` against a naive
//!   control with no group block at all — the naive control has nowhere for the group-level
//!   variance to go but the subject-level one, so it must land measurably more biased there on the
//!   *same* data.
//! - **trial_nested_recovery** — **secondary** evidence, `--mode full` only: the real MBMA
//!   trial-nested worked example (4 trials x 5 arms, nonlinear `generic_ode` +
//!   `aggregate_likelihood`, *aggregate* arm-level summaries rather than individual observations).
//!   This is a genuinely harder identifiability case — separating subject-level IIV from
//!   trial-level variance from arm-level *summaries* carries far less information than the
//!   individual-level case above — so this section reports a bounded-iteration fit's progress
//!   honestly rather than asserting convergence. Deliberately **not** computed in `--mode smoke`: a
//!   single real recovery run costs on the order of minutes even bounded (see
//!   `support/group_hub_recovery.rs`'s own module doc and `mantra_fit::group_fit`'s); the real
//!   number is produced on demand by `just group-hub-mbma-recovery-full`.
//!
//! `validation/scripts/plot_group_hub_mbma_recovery.py` renders the README table(s) from this
//! file; nothing in the README's evidence block is typed by hand. The generator, oracle and model
//! builders are shared with `tests/group_hub_recovery.rs`, so the committed numbers and the
//! every-commit test run identical code for `exact_control` and `individual_recovery`.

#[path = "../tests/support/group_hub_recovery.rs"]
mod support;

use serde_json::json;
use support::{
    exact_group_reference, fit_group, fit_naive, individual_cohort, individual_group_plan,
    individual_naive_plan, median, naive_collapsed_plan, trial_nested_plan,
    trial_nested_population, Fitted, INDIVIDUAL_TRUE_CL, INDIVIDUAL_TRUE_GROUP_VARIANCE,
    INDIVIDUAL_TRUE_OMEGA_VARIANCE, INDIVIDUAL_TRUE_V, TRUE_IC50, TRUE_KOUT, TRUE_OMEGA_R0,
    TRUE_OMEGA_TRIAL, TRUE_R0, TRUE_SIGMA_ADD,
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

fn exact_control_evidence() -> serde_json::Value {
    let mut points = Vec::new();
    let mut worst_absolute_difference = 0.0_f64;
    let mut worst_design_mismatch = 0.0_f64;
    for &(omega, sigma_group) in &[(0.2, 0.15), (0.1, 0.3), (0.3, 0.05)] {
        let result = exact_group_reference(omega, sigma_group, 0.4, 4, 3);
        let difference = result.laplace_nll - result.reference_nll;
        worst_absolute_difference = worst_absolute_difference.max(difference.abs());
        worst_design_mismatch =
            worst_design_mismatch.max(result.design_matrix_max_abs_kernel_mismatch);
        points.push(json!({
            "omega": omega, "sigma_group": sigma_group,
            "reference_nll": result.reference_nll,
            "joint_laplace_nll": result.laplace_nll,
            "difference": difference,
            "design_matrix_max_abs_kernel_mismatch": result.design_matrix_max_abs_kernel_mismatch,
        }));
    }
    json!({
        "description": "Model linear in eta and kappa_group (generic_ode ramp, additive error): Laplace is exact, so the production group-hub population value must equal the independent dense Gaussian marginal.",
        "points": points,
        "max_abs_difference": worst_absolute_difference,
        "max_design_matrix_mismatch": worst_design_mismatch,
    })
}

/// The primary evidence: several independently-seeded individual-level `study > individual`
/// cohorts (16 groups x 4 subjects — phase 4a-ii's own scaling evidence found the group-tier bias
/// shrinks sharply past `N_GROUPS ~ 16`, so this size was chosen deliberately, not left at
/// `group_fit.rs`'s smaller 4x3 smoke-test size where the two variance components are only weakly
/// identified), against the naive control on the *same* data.
fn individual_recovery_evidence(seeds: &[u64]) -> serde_json::Value {
    let start_group = || individual_group_plan(3.0, INDIVIDUAL_TRUE_V, 0.6, 0.16, 0.25);
    let start_naive = || individual_naive_plan(3.0, INDIVIDUAL_TRUE_V, 0.6, 0.16);

    let mut group_cl = Vec::new();
    let mut group_omega = Vec::new();
    let mut group_sigma_group = Vec::new();
    let mut naive_omega = Vec::new();
    let mut converged = 0;
    for &seed in seeds {
        let population = individual_cohort(seed, 16, 4);
        let group_fitted = fit_group(&start_group(), &population, 60);
        let naive_fitted = fit_naive(&start_naive(), &population, 60);
        converged += usize::from(group_fitted.converged && naive_fitted.converged);
        group_cl.push(group_fitted.parameter("CL"));
        group_omega.push(group_fitted.subject_variance());
        group_sigma_group.push(
            group_fitted
                .group_variance()
                .expect("the group-aware fit declares a Group-level block"),
        );
        naive_omega.push(naive_fitted.subject_variance());
    }
    let cl = median(group_cl.clone());
    let omega = median(group_omega.clone());
    let sigma_group = median(group_sigma_group.clone());
    let naive_omega_median = median(naive_omega.clone());
    json!({
        "description": "Individual-level study > individual recovery (16 groups x 4 subjects, closed-form one-compartment kernel): fit_trust_region_group_experimental against the naive control (no group block at all) on the *same* data. The naive control has nowhere for the group-level variance to go but the subject-level one.",
        "fits": seeds.len(),
        "converged": converged,
        "truth": {
            "cl": INDIVIDUAL_TRUE_CL,
            "subject_variance": INDIVIDUAL_TRUE_OMEGA_VARIANCE,
            "group_variance": INDIVIDUAL_TRUE_GROUP_VARIANCE,
        },
        "fit_group": {
            "cl_median": cl,
            "cl_relative_error": (cl - INDIVIDUAL_TRUE_CL) / INDIVIDUAL_TRUE_CL,
            "subject_variance_median": omega,
            "subject_variance_relative_error":
                (omega - INDIVIDUAL_TRUE_OMEGA_VARIANCE) / INDIVIDUAL_TRUE_OMEGA_VARIANCE,
            "group_variance_median": sigma_group,
            "group_variance_relative_error":
                (sigma_group - INDIVIDUAL_TRUE_GROUP_VARIANCE) / INDIVIDUAL_TRUE_GROUP_VARIANCE,
        },
        "naive_control": {
            "subject_variance_median": naive_omega_median,
            "subject_variance_relative_error":
                (naive_omega_median - INDIVIDUAL_TRUE_OMEGA_VARIANCE) / INDIVIDUAL_TRUE_OMEGA_VARIANCE,
        },
    })
}

fn fitted_json(label: &str, fitted: &Fitted) -> serde_json::Value {
    let r0 = fitted.parameter("R0");
    let kout = fitted.parameter("KOUT");
    let ic50 = fitted.parameter("IC50");
    let sigma_add = fitted.parameter("SIGMA_ADD");
    let group_variance = fitted.group_variance();
    json!({
        "label": label,
        "converged": fitted.converged,
        "final_gradient_norm": fitted.final_gradient_norm,
        "r0": r0,
        "r0_relative_error": (r0 - TRUE_R0) / TRUE_R0,
        "kout": kout,
        "kout_relative_error": (kout - TRUE_KOUT) / TRUE_KOUT,
        "ic50": ic50,
        "ic50_relative_error": (ic50 - TRUE_IC50) / TRUE_IC50,
        "sigma_add": sigma_add,
        "sigma_add_relative_error": (sigma_add - TRUE_SIGMA_ADD) / TRUE_SIGMA_ADD,
        "omega_r0_variance": fitted.subject_variance(),
        "omega_r0_relative_error":
            (fitted.subject_variance().sqrt() - TRUE_OMEGA_R0) / TRUE_OMEGA_R0,
        "omega_trial_variance": group_variance,
        "omega_trial_relative_error": group_variance.map(|v| {
            (v.sqrt() - TRUE_OMEGA_TRIAL) / TRUE_OMEGA_TRIAL
        }),
    })
}

/// Secondary evidence: the real MBMA trial-nested worked example (aggregate arm-level summaries, a
/// genuinely harder identifiability case than `individual_recovery_evidence` above). Bounded at 10
/// iterations — phase 4b-ii-F's own verification got the gradient norm from ~1200 to 0.82 in 8
/// iterations/~9.5 minutes without fully converging to `RuntimePolicy::default()`'s 1e-5 tolerance —
/// and reported honestly as a partial-progress finding, not asserted to converge.
fn trial_nested_recovery_evidence() -> serde_json::Value {
    let population = trial_nested_population();
    let group_fitted = fit_group(&trial_nested_plan(), &population, 10);
    let naive_fitted = fit_naive(&naive_collapsed_plan(), &population, 100);
    json!({
        "description": "The real MBMA trial-nested worked example (4 trials x 5 arms, nonlinear generic_ode + aggregate_likelihood on *aggregate* arm-level summaries, not individual observations), fit through fit_trust_region_group_experimental at a bounded 10 iterations (not run to convergence -- see this example's own module doc), against the naive collapsed-trial control (the same scenario with no KAPPA_TRIAL block) fit through the ordinary production default (OptimizerKind::Rtr) on the *same* events.",
        "truth": {
            "r0": TRUE_R0, "kout": TRUE_KOUT, "ic50": TRUE_IC50, "sigma_add": TRUE_SIGMA_ADD,
            "omega_r0": TRUE_OMEGA_R0, "omega_trial": TRUE_OMEGA_TRIAL,
        },
        "fits": [
            fitted_json("fit-group (trial-nested, bounded at 10 iterations)", &group_fitted),
            fitted_json("naive collapsed-trial control", &naive_fitted),
        ],
    })
}

fn main() {
    let (mode, output) = args();
    let seeds: &[u64] = match mode {
        Mode::Smoke => &[1, 2],
        Mode::Full => &[1, 2, 3, 4, 5, 6],
    };
    let mut evidence = json!({
        "exact_control": exact_control_evidence(),
        "individual_recovery": individual_recovery_evidence(seeds),
    });
    if matches!(mode, Mode::Full) {
        evidence["trial_nested_recovery"] = trial_nested_recovery_evidence();
    }

    let default_relative = match mode {
        Mode::Smoke => "../../validation/nested_random_effects/reports/group_hub_mbma_recovery_evidence_smoke.json",
        Mode::Full => "../../validation/nested_random_effects/reports/group_hub_mbma_recovery_evidence_full.json",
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
    let individual = &evidence["individual_recovery"];
    println!(
        "  individual recovery: fit-group subject variance {:.4} ({:+.1}%) vs. naive {:.4} ({:+.1}%); group variance {:.4} ({:+.1}%); {}/{} converged",
        individual["fit_group"]["subject_variance_median"].as_f64().unwrap(),
        100.0 * individual["fit_group"]["subject_variance_relative_error"].as_f64().unwrap(),
        individual["naive_control"]["subject_variance_median"].as_f64().unwrap(),
        100.0 * individual["naive_control"]["subject_variance_relative_error"].as_f64().unwrap(),
        individual["fit_group"]["group_variance_median"].as_f64().unwrap(),
        100.0 * individual["fit_group"]["group_variance_relative_error"].as_f64().unwrap(),
        individual["converged"].as_u64().unwrap(),
        individual["fits"].as_u64().unwrap(),
    );
    if let Some(fits) = evidence
        .get("trial_nested_recovery")
        .and_then(|r| r["fits"].as_array())
    {
        for fit in fits {
            println!(
                "  {:<45} R0 {:.2} ({:+.1}%)  omega_trial^2 {}  converged={}  final grad norm {:.3}",
                fit["label"].as_str().unwrap(),
                fit["r0"].as_f64().unwrap(),
                100.0 * fit["r0_relative_error"].as_f64().unwrap(),
                fit["omega_trial_variance"],
                fit["converged"],
                fit["final_gradient_norm"].as_f64().unwrap(),
            );
        }
    }
}
