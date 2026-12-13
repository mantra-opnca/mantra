//! `structural_marginalization` execution evidence for issue #52 Stage 2 (the second
//! latent-treatment strategy after `joint_laplace`): analytically dropping a subject's trailing
//! block of `StructurallyNonInformative` occasion groups before running the Newton search, rather
//! than searching the full `[eta; kappa_group_0; ...; kappa_group_{K-1}]` vector.
//!
//! Three pieces of evidence, all computed through the real production entry points
//! (`mantra_engine::structural_marginalization::evaluate_subject_occasion_aware_structural_marginalization`
//! and `mantra_engine::occasion_execution::evaluate_subject_occasion_aware_laplace`), never a
//! special-cased research shortcut:
//!
//! 1. **RQ1 accuracy vs. sampling density** — the same single-informative-occasion sweep as
//!    `iov_joint_laplace_evidence`, with one additional trailing dosed-but-never-sampled occasion
//!    appended (K=2, group 1 `StructurallyNonInformative`). `structural_marginalization`'s
//!    `laplace_nll` is compared against an independent nested 2D quadrature oracle evaluated on
//!    the truncated (informative-only) view, and against `joint_laplace`'s own `laplace_nll` on
//!    the full, untruncated subject (both should be exactly the same problem's answer).
//! 2. **RQ1 cost axis: dimensionality reduction** — one informative occasion followed by
//!    `m in {0,1,2,4,8}` trailing non-informative occasions. `structural_marginalization`'s
//!    latent width and Newton iteration count should stay flat in `m`; `joint_laplace`'s search
//!    width grows linearly with `m` even though the answer does not change.
//! 3. **Multi-group recovery (K=4, two marginalized)** — two richly-sampled informative occasions
//!    with known kappa, followed by two dosed-but-never-sampled occasions. Checks that recovery of
//!    the informative occasions' own kappa is unaffected by marginalizing the other two, and that
//!    the marginalized groups are correctly identified.
//!
//! Writes `validation/iov/reports/structural_marginalization_evidence.json`;
//! `validation/scripts/plot_iov_structural_marginalization.py` renders it.
use mantra_types::math;

use mantra_data::{DoseAdministration, EventKind, EventRecord, SubjectEvents};
use mantra_engine::occasion_execution::{
    evaluate_subject_occasion_aware_laplace, simulate_subject_occasion_aware,
};
use mantra_engine::occasions::{
    build_subject_schedule, find_marginalizable_boundary, truncate_for_marginalization,
};
use mantra_engine::structural_marginalization::evaluate_subject_occasion_aware_structural_marginalization;
use mantra_model::{
    load_model_package, ExecutableModelPlan, OccasionRule, OccasionSharing, OccasionTrigger,
    PreBoundaryPolicy,
};
use mantra_types::SubjectId;
use serde_json::json;
use std::collections::BTreeMap;
use std::path::PathBuf;

/// Independent reimplementation of the `proportional_normal` per-record NLL, matching
/// `iov_joint_laplace_evidence`'s own copy (a plain binary example cannot call the production
/// crate-private `record_nll_derivatives`).
fn proportional_normal_nll(observed: f64, predicted: f64, sigma_prop: f64) -> f64 {
    let variance = (sigma_prop * predicted).powi(2).max(1e-24);
    let residual = observed - predicted;
    0.5 * (math::ln(2.0 * std::f64::consts::PI * variance) + residual * residual / variance)
}

fn one_compartment_plan(omega: f64, pi: f64) -> ExecutableModelPlan {
    let package = json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "one-compartment-one-eta-one-kappa-marginalization",
            "parameters": [
                {"id": "CL", "value": 4.0, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                {"id": "V", "value": 20.0, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                {"id": "SIGMA_PROP", "value": 0.1, "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"}
            ],
            "random_effects": [
                {"id": "IIV", "effects": ["ETA_CL"], "covariance": [[omega * omega]]},
                {
                    "id": "IOV", "effects": ["KAPPA_CL"], "covariance": [[pi * pi]],
                    "level": {"occasion": {
                        "trigger": {"kind": "dose"},
                        "sharing": {"mode": "independent"},
                        "before_first_boundary": "own_occasion"
                    }}
                }
            ],
            "individual_parameters": [
                {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "multiply", "args": [
                    {"op": "fixed", "id": "CL"},
                    {"op": "exp", "arg": {"op": "add", "args": [
                        {"op": "random_effect", "id": "ETA_CL"},
                        {"op": "random_effect", "id": "KAPPA_CL"}
                    ]}}
                ]}},
                {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "fixed", "id": "V"}}
            ],
            "components": [
                {"kind": "one_compartment_linear", "id": "PK", "administration": "iv_bolus",
                 "clearance": "CL_i", "volume": "V_i"}
            ],
            "endpoints": [
                {"id": "DV", "component": "PK", "prediction": "central_concentration", "likelihood": {"kind": "proportional_normal", "sigma_prop": "SIGMA_PROP"}}
            ]
        },
        "data_bindings": [],
        "capability_requirements": [],
        "extensions": {}
    });
    load_model_package(&serde_json::to_vec(&package).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn dose(time: f64, source_row: usize, amount: f64) -> EventRecord {
    EventRecord {
        record_values: Default::default(),
        nominal_time: None,
        endpoint: None,
        subject: SubjectId("s1".into()),
        time,
        order: None,
        source_row,
        event: EventKind::Dose {
            administration: DoseAdministration::Iv,
            amount: Some(amount),
            rate: None,
            duration: None,
            lag: None,
            bioavailability: None,
            tags: BTreeMap::new(),
        },
    }
}

fn observation(time: f64, source_row: usize, value: f64) -> EventRecord {
    EventRecord {
        record_values: Default::default(),
        nominal_time: None,
        endpoint: None,
        subject: SubjectId("s1".into()),
        time,
        order: None,
        source_row,
        event: EventKind::Observation { value },
    }
}

fn independent_dose_rule() -> OccasionRule {
    OccasionRule {
        trigger: OccasionTrigger::Dose {
            every_nth: None,
            administration_change: false,
            tag_change: None,
        },
        sharing: OccasionSharing::Independent,
        before_first_boundary: PreBoundaryPolicy::OwnOccasion,
        missing_value: None,
    }
}

/// One dose at `t=0` plus `observations` evenly spaced true-concentration samples over a fixed 9h
/// window (the same RQ1 "sampling density" axis as `iov_joint_laplace_evidence`), followed by
/// `trailing` further doses with no observations after any of them — each such occasion classifies
/// `StructurallyNonInformative`.
fn subject_with_trailing_unobserved_occasions(
    observations: usize,
    trailing: usize,
) -> SubjectEvents {
    let mut events = vec![dose(0.0, 0, 100.0)];
    let mut row = 1;
    for i in 1..=observations {
        let time = i as f64 * 9.0 / observations as f64;
        events.push(observation(time, row, 5.0 * math::exp(-0.2 * time)));
        row += 1;
    }
    for occasion in 0..trailing {
        events.push(dose(48.0 * (occasion as f64 + 1.0), row, 100.0));
        row += 1;
    }
    SubjectEvents {
        subject: SubjectId("s1".into()),
        events,
    }
}

fn oracle_nll(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    schedule: &mantra_engine::occasions::SubjectOccasionSchedule,
    omega: f64,
    pi: f64,
) -> f64 {
    let sigma_prop = 0.1;
    let data_nll = |eta: f64, kappa: f64| -> f64 {
        let latent = [eta, kappa];
        simulate_subject_occasion_aware(plan, subject, schedule, &latent, Default::default())
            .unwrap()
            .iter()
            .filter_map(|prediction| {
                prediction.observation.map(|observed| {
                    proportional_normal_nll(observed, prediction.prediction, sigma_prop)
                })
            })
            .sum()
    };
    let omega_chol = [[omega, 0.0], [0.0, pi]];
    let log_likelihood = mantra_reference::marginal_likelihood::reference_marginal_loglik_2d(
        data_nll, omega_chol, 8.0, 200,
    );
    -log_likelihood
}

fn main() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let (omega, pi) = (0.2, 0.15);
    let rule = independent_dose_rule();

    // --- Evidence A: accuracy vs. sampling density, one trailing marginalized occasion ------
    let mut accuracy_sweep = Vec::new();
    for observations in [1usize, 2, 4, 11] {
        let plan = one_compartment_plan(omega, pi);
        let subject = subject_with_trailing_unobserved_occasions(observations, 1);
        let schedule = build_subject_schedule(&rule, &subject).unwrap();
        assert_eq!(schedule.group_count(), 2);

        let marginalized = evaluate_subject_occasion_aware_structural_marginalization(
            &plan,
            &subject,
            &rule,
            &schedule,
            1e-8,
            50,
            Default::default(),
        )
        .unwrap();
        let joint = evaluate_subject_occasion_aware_laplace(
            &plan,
            &subject,
            &schedule,
            1e-8,
            50,
            Default::default(),
        )
        .unwrap();

        let boundary = find_marginalizable_boundary(&schedule).unwrap().unwrap();
        let (truncated_subject, truncated_schedule) =
            truncate_for_marginalization(&subject, &rule, &boundary).unwrap();
        let reference_nll = oracle_nll(&plan, &truncated_subject, &truncated_schedule, omega, pi);
        let relative_error = (marginalized.laplace_nll - reference_nll).abs() / reference_nll.abs();
        let joint_agreement =
            (marginalized.laplace_nll - joint.laplace_nll).abs() / joint.laplace_nll.abs();

        println!(
            "observations={observations}: relative_error={relative_error:.6}, \
joint_laplace_agreement={joint_agreement:.2e} (converged={})",
            marginalized.converged
        );

        accuracy_sweep.push(json!({
            "observations": observations,
            "laplace_nll": marginalized.laplace_nll,
            "reference_nll": reference_nll,
            "relative_error": relative_error,
            "joint_laplace_laplace_nll": joint.laplace_nll,
            "joint_laplace_relative_agreement": joint_agreement,
            "converged": marginalized.converged,
            "reduced_latent_dimension": marginalized.reduced_latent_dimension,
            "full_latent_dimension": marginalized.full_latent_dimension,
        }));
    }

    // --- Evidence B: RQ1 cost axis, dimensionality reduction as trailing groups grow --------
    let mut cost_sweep = Vec::new();
    for trailing in [0usize, 1, 2, 4, 8] {
        let plan = one_compartment_plan(omega, pi);
        let subject = subject_with_trailing_unobserved_occasions(7, trailing);
        let schedule = build_subject_schedule(&rule, &subject).unwrap();
        assert_eq!(schedule.group_count(), 1 + trailing);

        let marginalized = evaluate_subject_occasion_aware_structural_marginalization(
            &plan,
            &subject,
            &rule,
            &schedule,
            1e-8,
            50,
            Default::default(),
        )
        .unwrap();
        let joint = evaluate_subject_occasion_aware_laplace(
            &plan,
            &subject,
            &schedule,
            1e-8,
            50,
            Default::default(),
        )
        .unwrap();
        let laplace_nll_agreement =
            (marginalized.laplace_nll - joint.laplace_nll).abs() / joint.laplace_nll.abs();

        println!(
            "trailing={trailing}: reduced_dim={}, full_dim={}, structural_marginalization_iterations={}, \
joint_laplace_iterations={}",
            marginalized.reduced_latent_dimension,
            marginalized.full_latent_dimension,
            marginalized.iterations,
            joint.iterations
        );

        cost_sweep.push(json!({
            "trailing_non_informative_occasions": trailing,
            "reduced_latent_dimension": marginalized.reduced_latent_dimension,
            "full_latent_dimension": marginalized.full_latent_dimension,
            "structural_marginalization_iterations": marginalized.iterations,
            "joint_laplace_iterations": joint.iterations,
            "laplace_nll_relative_agreement": laplace_nll_agreement,
        }));
    }

    // --- Evidence C: K=4 recovery, two informative occasions and two marginalized -----------
    let true_eta: f64 = 0.05;
    let true_kappas = [0.25, -0.25];
    let cl0 = 4.0;
    let v = 20.0;
    let mut events = Vec::new();
    let mut row = 0usize;
    for (occasion, &kappa) in true_kappas.iter().enumerate() {
        let base_time = occasion as f64 * 24.0;
        events.push(dose(base_time, row, 100.0));
        row += 1;
        let cl = cl0 * math::exp(true_eta + kappa);
        let k = cl / v;
        for i in 1..8 {
            let t = i as f64 * 0.5;
            events.push(observation(
                base_time + t,
                row,
                100.0 / v * math::exp(-k * t),
            ));
            row += 1;
        }
    }
    // Two further dosed-but-never-sampled occasions: structurally non-informative, marginalized.
    for occasion in 2..4 {
        events.push(dose(occasion as f64 * 24.0, row, 100.0));
        row += 1;
    }
    let recovery_subject = SubjectEvents {
        subject: SubjectId("s1".into()),
        events,
    };
    let recovery_plan = one_compartment_plan(omega, pi);
    let recovery_schedule = build_subject_schedule(&rule, &recovery_subject).unwrap();
    assert_eq!(recovery_schedule.group_count(), 4);
    let recovery = evaluate_subject_occasion_aware_structural_marginalization(
        &recovery_plan,
        &recovery_subject,
        &rule,
        &recovery_schedule,
        1e-8,
        100,
        Default::default(),
    )
    .unwrap();
    assert_eq!(recovery.marginalized_groups, vec![2, 3]);
    println!(
        "K=4 recovery (2 marginalized): converged={}, recovered_eta={:.4}, recovered_kappa={:?}, \
marginalized_groups={:?}",
        recovery.converged,
        recovery.mode[0],
        &recovery.mode[1..3],
        recovery.marginalized_groups
    );
    let recovery_report = json!({
        "true_eta": true_eta,
        "true_kappa": true_kappas,
        "recovered_eta": recovery.mode[0],
        "recovered_kappa": recovery.mode[1..3],
        "marginalized_groups": recovery.marginalized_groups,
        "marginalized_group_labels": recovery.marginalized_group_labels,
        "reduced_latent_dimension": recovery.reduced_latent_dimension,
        "full_latent_dimension": recovery.full_latent_dimension,
        "converged": recovery.converged,
        "conditional_nll": recovery.conditional_nll,
        "laplace_nll": recovery.laplace_nll,
    });

    let report = json!({
        "schema_version": "mantra.iov-structural-marginalization-evidence/v1alpha1",
        "omega": omega,
        "pi": pi,
        "accuracy_vs_sampling_density": accuracy_sweep,
        "dimensionality_reduction_vs_trailing_groups": cost_sweep,
        "multi_group_recovery": recovery_report,
    });
    let path = root.join("validation/iov/reports/structural_marginalization_evidence.json");
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(&path, serde_json::to_vec_pretty(&report).unwrap()).unwrap();
    println!("wrote {}", path.display());
}
