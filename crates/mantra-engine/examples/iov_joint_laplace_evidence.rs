//! `joint_laplace` execution evidence for issue #52 Stage 2 (the thin vertical slice and its
//! broadening: value/second-order occasion-aware execution and the Newton mode search, for both
//! Stage 2-supported kernels, one-compartment analytical and `generic_ode`).
//!
//! Three pieces of evidence, all computed through the real production entry points
//! (`mantra_engine::occasion_execution::{evaluate_subject_occasion_aware_laplace,
//! simulate_subject_occasion_aware}`), never a special-cased research shortcut:
//!
//! 1. **RQ1 accuracy vs. sampling density** — a single occasion (K=1), one eta and one kappa on
//!    clearance, sweeping observations-per-occasion over a fixed 9h window. `joint_laplace`'s
//!    Laplace-approximated marginal NLL is compared against an independent nested 2D quadrature
//!    oracle (`mantra_reference::marginal_likelihood::reference_marginal_loglik_2d`), for both
//!    kernels.
//! 2. **Multi-occasion kappa recovery** — K=4 independent occasions with known simulated kappa,
//!    checking that `joint_laplace`'s joint mode recovers each occasion's own kappa (with the
//!    expected MAP shrinkage toward the prior mean under sparse per-occasion data) rather than
//!    confusing occasions with each other.
//! 3. **Cross-kernel mode agreement** — the same single-occasion design evaluated by both kernels;
//!    the recovered `[eta, kappa]` mode must agree closely between the closed-form analytical
//!    kernel and the diffsol-BDF-integrated `generic_ode` kernel (the joint mode, not the absolute
//!    Laplace NLL, which picks up an additive `log(V)` normalizing-constant shift between the two
//!    kernels' different prediction units — amount vs. concentration).
//!
//! Writes `validation/iov/reports/joint_laplace_evidence.json`;
//! `validation/scripts/plot_iov_joint_laplace.py` renders it.
use mantra_types::math;

use mantra_data::{DoseAdministration, EventKind, EventRecord, SubjectEvents};
use mantra_engine::occasion_execution::{
    evaluate_subject_occasion_aware_laplace, simulate_subject_occasion_aware,
};
use mantra_engine::occasions::build_subject_schedule;
use mantra_model::{
    load_model_package, ExecutableModelPlan, OccasionRule, OccasionSharing, OccasionTrigger,
    PreBoundaryPolicy,
};
use mantra_types::SubjectId;
use serde_json::json;
use std::collections::BTreeMap;
use std::path::PathBuf;

/// Independent reimplementation of the `proportional_normal` per-record NLL
/// (`0.5*(ln(2*pi*V) + r^2/V)`, `V = (sigma_prop*pred)^2`) — the same public formula every fixture
/// here declares, reimplemented rather than calling the production (crate-private)
/// `record_nll_derivatives`, since this is a plain binary linking `mantra-engine` as an external
/// crate. Feeds the nested-quadrature oracle's `data_conditional_nll` closure, exactly like the
/// in-crate `laplace_vs_quadrature` test helper's own `data_nll` closure.
fn proportional_normal_nll(observed: f64, predicted: f64, sigma_prop: f64) -> f64 {
    let variance = (sigma_prop * predicted).powi(2).max(1e-24);
    let residual = observed - predicted;
    0.5 * (math::ln(2.0 * std::f64::consts::PI * variance) + residual * residual / variance)
}

fn one_compartment_plan(omega: f64, pi: f64) -> ExecutableModelPlan {
    let package = json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "one-compartment-one-eta-one-kappa",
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

fn generic_ode_plan(omega: f64, pi: f64) -> ExecutableModelPlan {
    let package = json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "generic-ode-one-eta-one-kappa",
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
                {"kind": "generic_ode", "id": "PK", "compartments": ["Central"],
                 "derivatives": [{"op": "negate", "arg": {"op": "multiply", "args": [
                     {"op": "divide", "numerator": {"op": "individual", "id": "CL_i"}, "denominator": {"op": "individual", "id": "V_i"}},
                     {"op": "state", "id": "Central"}
                 ]}}],
                 "dosing": {"mode": "direct", "dose_compartment": "Central"}}
            ],
            "endpoints": [
                {"id": "DV", "component": "PK", "prediction": {"compartment": {"id": "Central"}}, "likelihood": {"kind": "proportional_normal", "sigma_prop": "SIGMA_PROP"}}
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

fn single_occasion_rule() -> OccasionRule {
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
/// window (the RQ1 "sampling density" axis: span held fixed, density varied), generated exactly at
/// the model's own true parameters (`eta=kappa=0`) so the conditional mode should recover near
/// `(0, 0)` up to MAP shrinkage.
fn concentration_subject(observations: usize) -> SubjectEvents {
    SubjectEvents {
        subject: SubjectId("s1".into()),
        events: std::iter::once(dose(0.0, 0, 100.0))
            .chain((1..=observations).map(|i| {
                let time = i as f64 * 9.0 / observations as f64;
                observation(time, i, 5.0 * math::exp(-0.2 * time))
            }))
            .collect(),
    }
}

fn amount_subject(observations: usize) -> SubjectEvents {
    let concentration = concentration_subject(observations);
    SubjectEvents {
        subject: concentration.subject,
        events: concentration
            .events
            .into_iter()
            .map(|mut record| {
                if let EventKind::Observation { value } = &mut record.event {
                    *value *= 20.0; // V, matching both plans' shared volume.
                }
                record
            })
            .collect(),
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

    // --- Evidence A: accuracy vs. sampling density, both kernels ---------------------------
    let mut accuracy_sweep = Vec::new();
    for observations in [1usize, 2, 4, 11] {
        let concentration = concentration_subject(observations);
        let amount = amount_subject(observations);
        let schedule = build_subject_schedule(&single_occasion_rule(), &concentration).unwrap();
        let ode_schedule = build_subject_schedule(&single_occasion_rule(), &amount).unwrap();

        let analytic_plan = one_compartment_plan(omega, pi);
        let ode_plan = generic_ode_plan(omega, pi);

        let analytic_laplace = evaluate_subject_occasion_aware_laplace(
            &analytic_plan,
            &concentration,
            &schedule,
            1e-8,
            50,
            Default::default(),
        )
        .unwrap();
        let ode_laplace = evaluate_subject_occasion_aware_laplace(
            &ode_plan,
            &amount,
            &ode_schedule,
            1e-8,
            50,
            Default::default(),
        )
        .unwrap();

        let analytic_reference = oracle_nll(&analytic_plan, &concentration, &schedule, omega, pi);
        let ode_reference = oracle_nll(&ode_plan, &amount, &ode_schedule, omega, pi);

        let analytic_relative_error =
            (analytic_laplace.laplace_nll - analytic_reference).abs() / analytic_reference.abs();
        let ode_relative_error =
            (ode_laplace.laplace_nll - ode_reference).abs() / ode_reference.abs();

        println!(
            "observations={observations}: analytic relative_error={analytic_relative_error:.5} \
(converged={}), generic_ode relative_error={ode_relative_error:.5} (converged={})",
            analytic_laplace.converged, ode_laplace.converged
        );

        accuracy_sweep.push(json!({
            "observations": observations,
            "analytic": {
                "mode": analytic_laplace.mode,
                "laplace_nll": analytic_laplace.laplace_nll,
                "reference_nll": analytic_reference,
                "relative_error": analytic_relative_error,
                "converged": analytic_laplace.converged,
                "iterations": analytic_laplace.iterations,
            },
            "generic_ode": {
                "mode": ode_laplace.mode,
                "laplace_nll": ode_laplace.laplace_nll,
                "reference_nll": ode_reference,
                "relative_error": ode_relative_error,
                "converged": ode_laplace.converged,
                "iterations": ode_laplace.iterations,
            },
        }));
    }

    // --- Evidence B: multi-occasion kappa recovery (K=4, analytical kernel) -----------------
    let true_eta: f64 = 0.05;
    let true_kappas = [0.25, -0.25, 0.15, -0.15];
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
    let recovery_subject = SubjectEvents {
        subject: SubjectId("s1".into()),
        events,
    };
    let recovery_rule = OccasionRule {
        trigger: OccasionTrigger::Dose {
            every_nth: None,
            administration_change: false,
            tag_change: None,
        },
        sharing: OccasionSharing::Independent,
        before_first_boundary: PreBoundaryPolicy::OwnOccasion,
        missing_value: None,
    };
    let recovery_schedule = build_subject_schedule(&recovery_rule, &recovery_subject).unwrap();
    assert_eq!(recovery_schedule.group_count(), 4);
    let recovery_plan = one_compartment_plan(omega, pi);
    let recovery_laplace = evaluate_subject_occasion_aware_laplace(
        &recovery_plan,
        &recovery_subject,
        &recovery_schedule,
        1e-8,
        100,
        Default::default(),
    )
    .unwrap();
    println!(
        "K=4 recovery: converged={}, recovered_eta={:.4}, recovered_kappa={:?}",
        recovery_laplace.converged,
        recovery_laplace.mode[0],
        &recovery_laplace.mode[1..]
    );
    let recovery = json!({
        "true_eta": true_eta,
        "true_kappa": true_kappas,
        "recovered_eta": recovery_laplace.mode[0],
        "recovered_kappa": recovery_laplace.mode[1..],
        "converged": recovery_laplace.converged,
        "conditional_nll": recovery_laplace.conditional_nll,
        "laplace_nll": recovery_laplace.laplace_nll,
    });

    // --- Evidence C: cross-kernel mode agreement (K=1) ---------------------------------------
    let cross_kernel: Vec<_> = accuracy_sweep
        .iter()
        .map(|entry| {
            let analytic_mode = entry["analytic"]["mode"].clone();
            let ode_mode = entry["generic_ode"]["mode"].clone();
            let max_abs_diff = analytic_mode
                .as_array()
                .unwrap()
                .iter()
                .zip(ode_mode.as_array().unwrap())
                .map(|(a, b)| (a.as_f64().unwrap() - b.as_f64().unwrap()).abs())
                .fold(0.0_f64, f64::max);
            json!({
                "observations": entry["observations"],
                "analytic_mode": analytic_mode,
                "generic_ode_mode": ode_mode,
                "max_abs_mode_difference": max_abs_diff,
            })
        })
        .collect();

    let report = json!({
        "schema_version": "mantra.iov-joint-laplace-evidence/v1alpha1",
        "omega": omega,
        "pi": pi,
        "accuracy_vs_sampling_density": accuracy_sweep,
        "multi_occasion_recovery": recovery,
        "cross_kernel_mode_agreement": cross_kernel,
    });
    let path = root.join("validation/iov/reports/joint_laplace_evidence.json");
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(&path, serde_json::to_vec_pretty(&report).unwrap()).unwrap();
    println!("wrote {}", path.display());
}
