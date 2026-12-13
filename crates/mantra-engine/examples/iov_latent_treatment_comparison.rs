//! RQ1 evidence for issue #52 Stage 2: all five occasion-level latent-treatment strategies —
//! `joint_laplace`, `structural_marginalization`, `shrink_to_prior_mean`, `block_elimination`,
//! and `linearized_kappa` (FO and FOCE) — plus their composition (`composed_latent_treatment`:
//! structural trimming → relative-information screening → `block_elimination` with a fallback to
//! `joint_laplace`) on shared designs, for the one-compartment IV kernel with
//! `CL_i = CL·exp(ETA_CL + KAPPA_CL)` and proportional error.
//!
//! Sections:
//! A. **Carry-over gap** (K=2): an unsampled dose, then a sampled dose `gap` hours later. Group 0
//!    is `CarryOverOnly`. Accuracy against an independent 3D quadrature oracle.
//! B. **Occasion spacing** (K=3, sampled occasions): accuracy against the oracle-free
//!    `joint_laplace` as spacing shrinks and carry-over grows, with `block_elimination`'s dropped
//!    carry-over sensitivity.
//! C. **π sweep** (K=2, occasions that disagree with the typical profile): accuracy against the 3D
//!    oracle as between-occasion variability grows.
//! D. **Shrink threshold** (K=10 sparse every-dose regimen): what `shrink_to_prior_mean` screens
//!    out and what it costs in accuracy, per threshold.
//! E. **Cost vs K**: wall time, searched width, dual width, and iterations as occasions accumulate.
//!
//! Every strategy failure is recorded in the report rather than dropped. Wall times are the
//! minimum over repeats and vary by machine; every other number is deterministic.
//!
//! Writes `validation/iov/reports/latent_treatment_comparison.json`;
//! `validation/scripts/plot_iov_latent_treatments.py` renders it.
use mantra_types::math;

use mantra_data::{DoseAdministration, EventKind, EventRecord, SubjectEvents};
use mantra_engine::block_elimination::{
    evaluate_subject_occasion_aware_block_elimination, BlockSearchDirection,
};
use mantra_engine::composed_latent_treatment::{
    evaluate_subject_occasion_aware_composed, CarryOverCheck, CarryOverTreatment, ComposedCarrier,
    ComposedLatentTreatmentPolicy, ScreeningRule,
};
use mantra_engine::linearized_kappa::{
    evaluate_subject_occasion_aware_linearized_kappa, LinearizationPoint,
};
use mantra_engine::occasion_execution::{
    evaluate_subject_occasion_aware_laplace, simulate_subject_occasion_aware,
};
use mantra_engine::occasions::{build_subject_schedule, SubjectOccasionSchedule};
use mantra_engine::shrink_to_prior_mean::evaluate_subject_occasion_aware_shrink_to_prior_mean;
use mantra_engine::structural_marginalization::evaluate_subject_occasion_aware_structural_marginalization;
use mantra_model::{
    load_model_package, ExecutableModelPlan, OccasionRule, OccasionSharing, OccasionTrigger,
    PreBoundaryPolicy,
};
use mantra_types::SubjectId;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::Instant;

const OMEGA: f64 = 0.2;
const SIGMA_PROP: f64 = 0.1;
const TOLERANCE: f64 = 1e-6;
const MAX_ITERATIONS: usize = 100;
/// `shrink_to_prior_mean`'s threshold in sections A–C and E: well above a washed-out carry-over
/// group's information and well below a sampled group's.
const SHRINK_THRESHOLD: f64 = 1.0;
/// The composed treatment's screening threshold on information relative to the prior precision,
/// and its fallback tolerance on normalized dropped carry-over sensitivity. Evidence settings, not
/// Gate 1 defaults.
const COMPOSED_RELATIVE_THRESHOLD: f64 = 0.01;
const COMPOSED_TOLERANCE: f64 = 0.01;
/// Simpson panels per axis for the 3D oracle, chosen by convergence: the carry-over designs agree
/// with 96–160 panels to ~5e-3 nats at 48, while the pi sweep's narrower posteriors are still off by
/// up to 0.07 at 48 and 0.02 at 72, and converge to ~4e-3 against 128 only at 96. The pi sweep is
/// kept to four values so the example stays near ten seconds of the `just validation` budget.
const CARRY_OVER_INTERVALS: usize = 48;
const PI_SWEEP_INTERVALS: usize = 96;

/// Independent reimplementation of the `proportional_normal` per-record NLL (a binary example
/// cannot call the production crate-private `record_nll_derivatives`).
fn proportional_normal_nll(observed: f64, predicted: f64) -> f64 {
    let variance = (SIGMA_PROP * predicted).powi(2).max(1e-24);
    let residual = observed - predicted;
    0.5 * (math::ln(2.0 * std::f64::consts::PI * variance) + residual * residual / variance)
}

fn plan(pi: f64) -> ExecutableModelPlan {
    let package = json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "iov-latent-treatment-comparison",
            "parameters": [
                {"id": "CL", "value": 4.0, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                {"id": "V", "value": 20.0, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                {"id": "SIGMA_PROP", "value": SIGMA_PROP, "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"}
            ],
            "random_effects": [
                {"id": "IIV", "effects": ["ETA_CL"], "covariance": [[OMEGA * OMEGA]]},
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
                {"id": "DV", "component": "PK", "prediction": "central_concentration",
                 "likelihood": {"kind": "proportional_normal", "sigma_prop": "SIGMA_PROP"}}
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

fn rule() -> OccasionRule {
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

/// `(time, Some(amount))` doses and `(time, None)` samples; sample values follow
/// `scale · 5·exp(-0.2·(t − last dose))`, with `scale` chosen per occasion.
fn subject(records: &[(f64, Option<f64>)], occasion_scale: &[f64]) -> SubjectEvents {
    let mut last_dose = 0.0;
    let mut occasion = 0usize;
    let mut doses_seen = 0usize;
    let events = records
        .iter()
        .enumerate()
        .map(|(row, &(time, amount))| EventRecord {
            record_values: Default::default(),
            nominal_time: None,
            endpoint: None,
            subject: SubjectId("s1".into()),
            time,
            order: None,
            source_row: row,
            event: match amount {
                Some(amount) => {
                    last_dose = time;
                    occasion = doses_seen;
                    doses_seen += 1;
                    EventKind::Dose {
                        administration: DoseAdministration::Iv,
                        amount: Some(amount),
                        rate: None,
                        duration: None,
                        lag: None,
                        bioavailability: None,
                        tags: BTreeMap::new(),
                    }
                }
                None => EventKind::Observation {
                    value: occasion_scale.get(occasion).copied().unwrap_or(1.0)
                        * 5.0
                        * math::exp(-0.2 * (time - last_dose)),
                },
            },
        })
        .collect();
    SubjectEvents {
        subject: SubjectId("s1".into()),
        events,
    }
}

fn repeated_occasions(k: usize, spacing: f64, samples: usize, scale: &[f64]) -> SubjectEvents {
    let mut records = Vec::new();
    for occasion in 0..k {
        let start = occasion as f64 * spacing;
        records.push((start, Some(100.0)));
        for i in 1..=samples {
            records.push((start + i as f64 * 9.0 / samples as f64, None));
        }
    }
    subject(&records, scale)
}

fn oracle_nll_3d(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    schedule: &SubjectOccasionSchedule,
    pi: f64,
    intervals: usize,
) -> f64 {
    let data_nll = |eta: f64, kappa_0: f64, kappa_1: f64| -> f64 {
        simulate_subject_occasion_aware(
            plan,
            subject,
            schedule,
            &[eta, kappa_0, kappa_1],
            Default::default(),
        )
        .unwrap()
        .iter()
        .filter_map(|prediction| {
            prediction
                .observation
                .map(|observed| proportional_normal_nll(observed, prediction.prediction))
        })
        .sum()
    };
    -mantra_reference::marginal_likelihood::reference_marginal_loglik_3d(
        data_nll,
        [[OMEGA, 0.0, 0.0], [0.0, pi, 0.0], [0.0, 0.0, pi]],
        8.0,
        intervals,
    )
}

/// Minimum wall time over `repeats` runs, in microseconds, and the last result.
fn timed<T>(repeats: usize, mut run: impl FnMut() -> T) -> (f64, T) {
    let mut best = f64::INFINITY;
    let mut last = None;
    for _ in 0..repeats {
        let start = Instant::now();
        let value = run();
        best = best.min(start.elapsed().as_secs_f64() * 1e6);
        last = Some(value);
    }
    (best, last.unwrap())
}

/// Runs every strategy on one subject and returns one JSON record per strategy. `repeats`
/// controls timing; failures are recorded as `{"error": ...}`.
fn run_all(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    schedule: &SubjectOccasionSchedule,
    shrink_threshold: f64,
    repeats: usize,
) -> Vec<Value> {
    let q = plan.eta_dimension();
    let n = q + plan.kappa_dimension() * schedule.group_count();
    let mut records = Vec::new();
    let failure = |strategy: &str, error: mantra_types::MantraError| json!({"strategy": strategy, "error": error.to_string()});

    let (micros, result) = timed(repeats, || {
        evaluate_subject_occasion_aware_laplace(
            plan,
            subject,
            schedule,
            TOLERANCE,
            MAX_ITERATIONS,
            Default::default(),
        )
    });
    records.push(match result {
        Ok(r) => json!({
            "strategy": "joint_laplace", "laplace_nll": r.laplace_nll, "converged": r.converged,
            "iterations": r.iterations, "searched_width": n, "dual_width": n,
            "wall_time_us": micros, "eta": r.mode[0],
        }),
        Err(e) => failure("joint_laplace", e),
    });

    let (micros, result) = timed(repeats, || {
        evaluate_subject_occasion_aware_structural_marginalization(
            plan,
            subject,
            &rule(),
            schedule,
            TOLERANCE,
            MAX_ITERATIONS,
            Default::default(),
        )
    });
    records.push(match result {
        Ok(r) => json!({
            "strategy": "structural_marginalization", "laplace_nll": r.laplace_nll,
            "converged": r.converged, "iterations": r.iterations,
            "searched_width": r.reduced_latent_dimension, "dual_width": r.reduced_latent_dimension,
            "wall_time_us": micros, "eta": r.mode[0],
            "marginalized_groups": r.marginalized_groups,
        }),
        Err(e) => failure("structural_marginalization", e),
    });

    let (micros, result) = timed(repeats, || {
        evaluate_subject_occasion_aware_shrink_to_prior_mean(
            plan,
            subject,
            schedule,
            shrink_threshold,
            TOLERANCE,
            MAX_ITERATIONS,
            Default::default(),
        )
    });
    records.push(match result {
        Ok(r) => json!({
            "strategy": "shrink_to_prior_mean", "laplace_nll": r.laplace_nll,
            "converged": r.converged, "iterations": r.iterations,
            "searched_width": r.reduced_latent_dimension, "dual_width": n,
            "wall_time_us": micros, "eta": r.mode[0],
            "threshold": shrink_threshold, "shrunk_coordinates": r.shrunk_coordinates,
            "data_information_diagonal": r.data_information_diagonal,
            "full_gradient_norm": r.full_gradient_norm,
        }),
        Err(e) => failure("shrink_to_prior_mean", e),
    });

    let (micros, result) = timed(repeats, || {
        evaluate_subject_occasion_aware_block_elimination(
            plan,
            subject,
            schedule,
            None,
            BlockSearchDirection::TruncatedHessian,
            TOLERANCE,
            MAX_ITERATIONS,
            Default::default(),
        )
    });
    records.push(match result {
        Ok(r) => json!({
            "strategy": "block_elimination", "laplace_nll": r.laplace_nll,
            "converged": r.converged, "iterations": r.iterations,
            "searched_width": n, "dual_width": r.sensitivity_width,
            "wall_time_us": micros, "eta": r.mode[0],
            "max_dropped_carry_over_sensitivity": r.dropped_carry_over_sensitivity
                .iter().copied().fold(0.0, f64::max),
        }),
        Err(e) => failure("block_elimination", e),
    });

    let policy = ComposedLatentTreatmentPolicy {
        structural_marginalization: true,
        screening: ScreeningRule::RelativeInformation {
            threshold: COMPOSED_RELATIVE_THRESHOLD,
        },
        carry_over: CarryOverTreatment::BlockElimination {
            check: CarryOverCheck::NormalizedSensitivity {
                tolerance: COMPOSED_TOLERANCE,
            },
            direction: BlockSearchDirection::TruncatedHessian,
            mode_guard: None,
        },
    };
    let (micros, result) = timed(repeats, || {
        evaluate_subject_occasion_aware_composed(
            plan,
            subject,
            schedule,
            None,
            &policy,
            TOLERANCE,
            MAX_ITERATIONS,
            Default::default(),
        )
    });
    records.push(match result {
        Ok(r) => json!({
            "strategy": "composed", "laplace_nll": r.laplace_nll, "converged": r.converged,
            "iterations": r.iterations, "searched_width": r.searched_latent_dimension,
            "dual_width": r.sensitivity_width, "wall_time_us": micros, "eta": r.mode[0],
            "carrier": match r.carrier {
                ComposedCarrier::Joint => "joint_laplace",
                ComposedCarrier::BlockElimination => "block_elimination",
            },
            "fell_back": r.fallback.is_some(),
            "fallback": r.fallback.as_ref().map(|reason| format!("{reason:?}")),
            "marginalized_groups": r.marginalized_groups,
            "shrunk_coordinates": r.shrunk_coordinates,
            "max_normalized_dropped_carry_over_sensitivity": r.block_attempt.as_ref()
                .map(|attempt| attempt.max_normalized_dropped_carry_over_sensitivity()),
        }),
        Err(e) => failure("composed", e),
    });

    for (name, point) in [
        ("linearized_kappa_fo", LinearizationPoint::Zero),
        ("linearized_kappa_foce", LinearizationPoint::ConditionalMode),
    ] {
        let (micros, result) = timed(repeats, || {
            evaluate_subject_occasion_aware_linearized_kappa(
                plan,
                subject,
                schedule,
                point,
                TOLERANCE,
                MAX_ITERATIONS,
                Default::default(),
            )
        });
        records.push(match result {
            Ok(r) => json!({
                "strategy": name, "laplace_nll": r.laplace_nll, "converged": r.converged,
                "iterations": r.iterations, "kappa_mode_iterations": r.kappa_mode_iterations,
                "searched_width": q, "dual_width": n, "wall_time_us": micros,
                "eta": r.eta_mode[0],
            }),
            Err(e) => failure(name, e),
        });
    }
    records
}

fn summarize(label: &str, records: &[Value], reference: f64) {
    let parts: Vec<String> = records
        .iter()
        .map(|r| match r["laplace_nll"].as_f64() {
            Some(nll) => format!(
                "{}={:+.4}",
                r["strategy"].as_str().unwrap(),
                nll - reference
            ),
            None => format!("{}=ERR", r["strategy"].as_str().unwrap()),
        })
        .collect();
    println!("{label}: {}", parts.join(" "));
}

fn main() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let rule = rule();

    // --- A: carry-over gap, K=2, vs the 3D oracle ----------------------------------------------
    let pi_a = 0.3;
    let plan_a = plan(pi_a);
    let mut carry_over = Vec::new();
    for gap in [6.0, 9.0, 12.0, 18.0, 24.0, 36.0] {
        let mut records = vec![(0.0, Some(100.0)), (gap, Some(100.0))];
        for i in 1..=6 {
            records.push((gap + i as f64 * 1.5, None));
        }
        let subject = subject(&records, &[1.0, 1.2]);
        let schedule = build_subject_schedule(&rule, &subject).unwrap();
        let oracle = oracle_nll_3d(&plan_a, &subject, &schedule, pi_a, CARRY_OVER_INTERVALS);
        let strategies = run_all(&plan_a, &subject, &schedule, SHRINK_THRESHOLD, 1);
        summarize(&format!("A gap={gap}"), &strategies, oracle);
        carry_over.push(json!({
            "gap_hours": gap,
            "informativeness": schedule.groups.iter().map(|g| g.informativeness).collect::<Vec<_>>(),
            "oracle_nll": oracle,
            "strategies": strategies,
        }));
    }

    // --- B: occasion spacing, K=3, vs joint_laplace -------------------------------------------
    let pi_b = 0.3;
    let plan_b = plan(pi_b);
    let mut spacing_sweep = Vec::new();
    for spacing in [12.0, 16.0, 24.0, 36.0, 72.0, 168.0] {
        let subject = repeated_occasions(3, spacing, 4, &[1.3, 0.8, 1.1]);
        let schedule = build_subject_schedule(&rule, &subject).unwrap();
        let strategies = run_all(&plan_b, &subject, &schedule, SHRINK_THRESHOLD, 1);
        let reference = strategies[0]["laplace_nll"].as_f64().unwrap();
        summarize(&format!("B spacing={spacing}"), &strategies, reference);
        spacing_sweep.push(json!({
            "spacing_hours": spacing,
            "reference": "joint_laplace",
            "reference_nll": reference,
            "strategies": strategies,
        }));
    }

    // --- C: pi sweep, K=2 occasions disagreeing with the typical profile, vs the 3D oracle ----
    let mut pi_sweep = Vec::new();
    for pi in [0.05, 0.1, 0.3, 0.5] {
        let plan_c = plan(pi);
        let subject = repeated_occasions(2, 72.0, 3, &[1.35, 0.7]);
        let schedule = build_subject_schedule(&rule, &subject).unwrap();
        let oracle = oracle_nll_3d(&plan_c, &subject, &schedule, pi, PI_SWEEP_INTERVALS);
        let strategies = run_all(&plan_c, &subject, &schedule, SHRINK_THRESHOLD, 1);
        summarize(&format!("C pi={pi}"), &strategies, oracle);
        pi_sweep.push(json!({
            "pi": pi,
            "oracle_nll": oracle,
            "strategies": strategies,
        }));
    }

    // --- D: shrink threshold on a sparse every-dose regimen (K=10) ----------------------------
    let pi_d = 0.3;
    let plan_d = plan(pi_d);
    // 10 doses q12h; samples only after doses 1, 4, 7, and 10 (two each), so most occasions are
    // carry-over-only and the last few doses' groups carry very different amounts of information.
    let mut records = Vec::new();
    for dose_index in 0..10 {
        let start = dose_index as f64 * 12.0;
        records.push((start, Some(100.0)));
        if [0, 3, 6, 9].contains(&dose_index) {
            records.push((start + 2.0, None));
            records.push((start + 10.0, None));
        }
    }
    let sparse = subject(
        &records,
        &[1.1, 1.0, 1.0, 0.85, 1.0, 1.0, 1.2, 1.0, 1.0, 0.9],
    );
    let sparse_schedule = build_subject_schedule(&rule, &sparse).unwrap();
    let joint_d = evaluate_subject_occasion_aware_laplace(
        &plan_d,
        &sparse,
        &sparse_schedule,
        TOLERANCE,
        MAX_ITERATIONS,
        Default::default(),
    )
    .unwrap();
    let mut threshold_sweep = Vec::new();
    for threshold in [0.0, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0] {
        let result = evaluate_subject_occasion_aware_shrink_to_prior_mean(
            &plan_d,
            &sparse,
            &sparse_schedule,
            threshold,
            TOLERANCE,
            MAX_ITERATIONS,
            Default::default(),
        );
        let entry = match result {
            Ok(r) => {
                println!(
                    "D threshold={threshold}: shrunk={} delta_vs_joint={:+.4}",
                    r.shrunk_coordinates.len(),
                    r.laplace_nll - joint_d.laplace_nll
                );
                json!({
                    "threshold": threshold, "shrunk_count": r.shrunk_coordinates.len(),
                    "shrunk_group_labels": r.shrunk_coordinate_labels,
                    "laplace_nll": r.laplace_nll, "delta_vs_joint_laplace": r.laplace_nll - joint_d.laplace_nll,
                    "searched_width": r.reduced_latent_dimension, "converged": r.converged,
                    "full_gradient_norm": r.full_gradient_norm,
                })
            }
            Err(e) => json!({"threshold": threshold, "error": e.to_string()}),
        };
        threshold_sweep.push(entry);
    }
    let sparse_information = evaluate_subject_occasion_aware_shrink_to_prior_mean(
        &plan_d,
        &sparse,
        &sparse_schedule,
        0.0,
        TOLERANCE,
        MAX_ITERATIONS,
        Default::default(),
    )
    .unwrap()
    .data_information_diagonal;

    // --- E: cost vs K ---------------------------------------------------------------------------
    let plan_e = plan(0.3);
    let mut cost_sweep = Vec::new();
    for k in [1usize, 2, 4, 8, 16] {
        let scale: Vec<f64> = (0..k)
            .map(|i| 1.0 + 0.15 * math::sin((i as f64) * 1.7))
            .collect();
        let subject = repeated_occasions(k, 24.0, 3, &scale);
        let schedule = build_subject_schedule(&rule, &subject).unwrap();
        let strategies = run_all(&plan_e, &subject, &schedule, SHRINK_THRESHOLD, 3);
        let times: Vec<String> = strategies
            .iter()
            .map(|r| {
                format!(
                    "{}={:.0}us",
                    r["strategy"].as_str().unwrap(),
                    r["wall_time_us"].as_f64().unwrap_or(f64::NAN)
                )
            })
            .collect();
        println!("E K={k}: {}", times.join(" "));
        cost_sweep.push(json!({"occasions": k, "strategies": strategies}));
    }

    let report = json!({
        "schema_version": "mantra.iov-latent-treatment-comparison/v1alpha1",
        "model": {"omega": OMEGA, "sigma_prop": SIGMA_PROP, "tolerance": TOLERANCE,
                  "shrink_threshold": SHRINK_THRESHOLD,
                  "composed": {"structural_marginalization": true,
                               "shrink_relative_information_threshold": COMPOSED_RELATIVE_THRESHOLD,
                               "carry_over": "block_elimination",
                               "normalized_dropped_sensitivity_tolerance": COMPOSED_TOLERANCE}},
        "carry_over_gap": {"pi": pi_a, "reference": "3D quadrature oracle", "cases": carry_over},
        "occasion_spacing": {"pi": pi_b, "reference": "joint_laplace", "cases": spacing_sweep},
        "pi_sweep": {"reference": "3D quadrature oracle", "cases": pi_sweep},
        "shrink_threshold": {
            "pi": pi_d,
            "joint_laplace_nll": joint_d.laplace_nll,
            "group_informativeness": sparse_schedule.groups.iter().map(|g| g.informativeness).collect::<Vec<_>>(),
            "data_information_diagonal": sparse_information,
            "cases": threshold_sweep,
        },
        "cost_vs_occasions": {"pi": 0.3, "spacing_hours": 24.0, "samples_per_occasion": 3,
                               "timing": "minimum of 3 runs, machine-dependent", "cases": cost_sweep},
    });
    let path = root.join("validation/iov/reports/latent_treatment_comparison.json");
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(&path, serde_json::to_vec_pretty(&report).unwrap()).unwrap();
    println!("wrote {}", path.display());
}
