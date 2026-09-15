//! Composition evidence for issue #52 Stage 2: `composed_latent_treatment` (structural trimming →
//! screening on information relative to the prior precision → `block_elimination`, falling back
//! to `joint_laplace` above a tolerance on normalized dropped carry-over sensitivity).
//!
//! Sections:
//! A. **Every-dose oral Ka regimen** — the large-scale design's one-compartment oral model
//!    (`CL = 1`, `V = 10`, `Ka = 0.8`, IIV on all three, `q = 3`) with once-daily doses and
//!    independent every-dose IOV on Ka (`r = 1`), for K ∈ {15, 30, 60}. Two subjects per K: *rich*
//!    (dense first and middle days, weekly troughs, a final-day sample) and *sparse* (two troughs
//!    and one opportunistic sample, then unsampled doses to the end). Data are simulated from known
//!    latents with deterministic noise. Every strategy is compared against `joint_laplace` on the
//!    same subject.
//! B. **Relative-information threshold sweep** on the K = 30 subjects (block carrier, no fallback).
//! C. **Diagnostic calibration** — how the normalized dropped sensitivity relates to the actual
//!    `|block_elimination − joint_laplace|` in nats — across the section A subjects and two IV
//!    clearance designs (occasion spacing, and a carry-over gap with off-profile data), and what
//!    each fallback tolerance would have done on those cases.
//!
//! Failures and non-convergence are recorded, never dropped. Wall times are minima over repeats
//! and vary by machine; every other number is deterministic.
//!
//! Writes `validation/iov/reports/composed_latent_treatment_evidence.json`;
//! `validation/scripts/plot_iov_composed_latent_treatment.py` renders it.

use mantra_data::{DoseAdministration, EventKind, EventRecord, SubjectEvents};
use mantra_engine::block_elimination::evaluate_subject_occasion_aware_block_elimination;
use mantra_engine::composed_latent_treatment::{
    evaluate_subject_occasion_aware_composed, CarryOverCheck, CarryOverTreatment, ComposedCarrier,
    ComposedLatentTreatmentPolicy, ComposedLatentTreatmentResult,
};
use mantra_engine::occasion_execution::{
    evaluate_subject_occasion_aware_laplace, simulate_subject_occasion_aware,
};
use mantra_engine::occasions::{build_subject_schedule, SubjectOccasionSchedule};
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

const PI_KA: f64 = 0.3;
const TOLERANCE: f64 = 1e-6;
const MAX_ITERATIONS: usize = 100;
/// Evidence settings, not Gate 1 defaults.
const RELATIVE_THRESHOLD: f64 = 0.01;
const FALLBACK_TOLERANCE: f64 = 0.01;
const TRUE_ETA: [f64; 3] = [0.15, -0.1, 0.2];

fn compile(package: Value) -> ExecutableModelPlan {
    load_model_package(&serde_json::to_vec(&package).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn occasion_level() -> Value {
    json!({"occasion": {
        "trigger": {"kind": "dose"},
        "sharing": {"mode": "independent"},
        "before_first_boundary": "own_occasion"
    }})
}

fn exp_of(fixed: &str, effects: &[&str]) -> Value {
    let terms: Vec<Value> = effects
        .iter()
        .map(|id| json!({"op": "random_effect", "id": id}))
        .collect();
    let exponent = if terms.len() == 1 {
        terms[0].clone()
    } else {
        json!({"op": "add", "args": terms})
    };
    json!({"op": "multiply", "args": [{"op": "fixed", "id": fixed}, {"op": "exp", "arg": exponent}]})
}

fn oral_ka_plan() -> ExecutableModelPlan {
    compile(json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "iov-composed-oral-ka",
            "parameters": [
                {"id": "CL", "value": 1.0, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                {"id": "V", "value": 10.0, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                {"id": "Ka", "value": 0.8, "unit": {"symbol": "1/h"}, "domain": "positive", "role": "structural"},
                {"id": "SIGMA_PROP", "value": 0.1, "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"}
            ],
            "random_effects": [
                {"id": "IIV", "effects": ["ETA_CL", "ETA_V", "ETA_KA"],
                 "covariance": [[0.09, 0.018, 0.0], [0.018, 0.04, 0.0], [0.0, 0.0, 0.04]]},
                {"id": "IOV", "effects": ["KAPPA_KA"], "covariance": [[PI_KA * PI_KA]], "level": occasion_level()}
            ],
            "individual_parameters": [
                {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": exp_of("CL", &["ETA_CL"])},
                {"id": "V_i", "unit": {"symbol": "L"}, "expression": exp_of("V", &["ETA_V"])},
                {"id": "Ka_i", "unit": {"symbol": "1/h"}, "expression": exp_of("Ka", &["ETA_KA", "KAPPA_KA"])}
            ],
            "components": [
                {"kind": "one_compartment_linear", "id": "PK", "administration": "extravascular_first_order",
                 "clearance": "CL_i", "volume": "V_i", "absorption_rate": "Ka_i"}
            ],
            "endpoints": [
                {"id": "DV", "component": "PK", "prediction": "central_concentration",
                 "likelihood": {"kind": "proportional_normal", "sigma_prop": "SIGMA_PROP"}}
            ]
        },
        "data_bindings": [], "capability_requirements": [], "extensions": {}
    }))
}

/// One-compartment IV, `CL_i = 4·exp(ETA_CL + KAPPA_CL)`, `V = 20`, `ω = 0.2`, `π = 0.3`.
fn iv_clearance_plan() -> ExecutableModelPlan {
    compile(json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "iov-composed-iv-clearance",
            "parameters": [
                {"id": "CL", "value": 4.0, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                {"id": "V", "value": 20.0, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                {"id": "SIGMA_PROP", "value": 0.1, "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"}
            ],
            "random_effects": [
                {"id": "IIV", "effects": ["ETA_CL"], "covariance": [[0.04]]},
                {"id": "IOV", "effects": ["KAPPA_CL"], "covariance": [[0.09]], "level": occasion_level()}
            ],
            "individual_parameters": [
                {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": exp_of("CL", &["ETA_CL", "KAPPA_CL"])},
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
        "data_bindings": [], "capability_requirements": [], "extensions": {}
    }))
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

fn record(time: f64, source_row: usize, event: EventKind) -> EventRecord {
    EventRecord {
        subject: SubjectId("s1".into()),
        time,
        order: None,
        source_row,
        event,
    }
}

/// Doses every `interval` hours with `administration`; `(dose index, hours after)` samples with
/// placeholder values, filled in by [`simulate_values`].
fn regimen(
    doses: usize,
    interval: f64,
    administration: DoseAdministration,
    samples: &[(usize, f64)],
) -> SubjectEvents {
    let mut events = Vec::new();
    for d in 0..doses {
        let time = interval * d as f64;
        let row = events.len();
        events.push(record(
            time,
            row,
            EventKind::Dose {
                administration,
                amount: Some(100.0),
                rate: None,
                duration: None,
                lag: None,
                bioavailability: None,
                tags: BTreeMap::new(),
            },
        ));
        let mut own: Vec<f64> = samples
            .iter()
            .filter(|(index, _)| *index == d)
            .map(|(_, hours)| *hours)
            .collect();
        own.sort_by(f64::total_cmp);
        for hours in own {
            let row = events.len();
            events.push(record(
                time + hours,
                row,
                EventKind::Observation { value: 1.0 },
            ));
        }
    }
    SubjectEvents {
        subject: SubjectId("s1".into()),
        events,
    }
}

/// Replaces every observation with the model prediction at `latent`, times deterministic
/// multiplicative noise `1 + noise·sin(2.3·i + phase)`.
fn simulate_values(
    plan: &ExecutableModelPlan,
    mut subject: SubjectEvents,
    latent: &[f64],
    noise: f64,
    phase: f64,
) -> SubjectEvents {
    let schedule = build_subject_schedule(&rule(), &subject).unwrap();
    let predictions =
        simulate_subject_occasion_aware(plan, &subject, &schedule, latent, Default::default())
            .unwrap();
    let mut by_row: BTreeMap<usize, f64> = BTreeMap::new();
    for prediction in predictions {
        if prediction.observation.is_some() {
            by_row.insert(prediction.source_row, prediction.prediction);
        }
    }
    let mut index = 0.0;
    for event in &mut subject.events {
        if let EventKind::Observation { value } = &mut event.event {
            *value = by_row[&event.source_row] * (1.0 + noise * (2.3 * index + phase).sin());
            index += 1.0;
        }
    }
    subject
}

fn true_latent(plan: &ExecutableModelPlan, group_count: usize) -> Vec<f64> {
    let r = plan.kappa_dimension();
    let mut latent = TRUE_ETA[..plan.eta_dimension()].to_vec();
    latent.extend((0..group_count * r).map(|g| PI_KA * (1.7 * g as f64 + 0.4).sin()));
    latent
}

fn oral_subject(design: &str, k: usize) -> SubjectEvents {
    let dense = [0.5, 1.0, 2.0, 4.0, 8.0, 12.0];
    let mut samples: Vec<(usize, f64)> = Vec::new();
    match design {
        "rich" => {
            samples.extend(dense.iter().map(|&h| (0, h)));
            samples.extend(dense.iter().map(|&h| (k / 2, h)));
            samples.extend((6..k).step_by(7).map(|d| (d, 23.5)));
            samples.push((k - 1, 3.0));
        }
        "sparse" => {
            samples.push((k / 4, 23.5));
            samples.push((k / 2, 3.0));
            samples.push((2 * k / 3, 23.5));
        }
        _ => unreachable!(),
    }
    let plan = oral_ka_plan();
    let placeholder = regimen(k, 24.0, DoseAdministration::Extravascular, &samples);
    let latent = true_latent(&plan, k);
    simulate_values(&plan, placeholder, &latent, 0.08, 0.0)
}

fn timed<T>(repeats: usize, mut run: impl FnMut() -> T) -> (f64, T) {
    let mut best = f64::INFINITY;
    let mut last = None;
    for _ in 0..repeats {
        let start = Instant::now();
        let value = run();
        best = best.min(start.elapsed().as_secs_f64() * 1e3);
        last = Some(value);
    }
    (best, last.unwrap())
}

fn policy(threshold: f64, tolerance: f64) -> ComposedLatentTreatmentPolicy {
    ComposedLatentTreatmentPolicy {
        structural_marginalization: true,
        shrink_relative_information_threshold: Some(threshold),
        carry_over: CarryOverTreatment::BlockElimination {
            check: CarryOverCheck::NormalizedSensitivity { tolerance },
        },
    }
}

fn composed_json(
    name: &str,
    result: Result<ComposedLatentTreatmentResult, mantra_types::MantraError>,
    millis: f64,
    reference: f64,
) -> Value {
    match result {
        Ok(r) => json!({
            "strategy": name, "laplace_nll": r.laplace_nll, "delta_vs_joint": r.laplace_nll - reference,
            "converged": r.converged, "iterations": r.iterations, "wall_time_ms": millis,
            "carrier": match r.carrier {
                ComposedCarrier::Joint => "joint_laplace",
                ComposedCarrier::BlockElimination => "block_elimination",
            },
            "fallback": r.fallback.as_ref().map(|reason| format!("{reason:?}")),
            "block_attempt_laplace_nll": r.block_attempt.as_ref().and_then(|a| a.laplace_nll),
            "block_attempt_iterations": r.block_attempt.as_ref().map(|a| a.iterations),
            "max_normalized_dropped_carry_over_sensitivity":
                r.block_attempt.as_ref().map(|a| a.max_normalized_dropped_carry_over_sensitivity()),
            "marginalized_count": r.marginalized_groups.len(),
            "shrunk_count": r.shrunk_coordinates.len(),
            "full_width": r.full_latent_dimension, "reduced_width": r.reduced_latent_dimension,
            "searched_width": r.searched_latent_dimension, "dual_width": r.sensitivity_width,
            "relative_information": r.relative_information,
        }),
        Err(e) => json!({"strategy": name, "error": e.to_string()}),
    }
}

/// Every strategy on one subject, `joint_laplace` first.
fn compare(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    schedule: &SubjectOccasionSchedule,
    repeats: usize,
) -> (Vec<Value>, Option<(f64, f64, bool)>) {
    let n = plan.eta_dimension() + plan.kappa_dimension() * schedule.group_count();
    let mut records = Vec::new();
    let (millis, joint) = timed(repeats, || {
        evaluate_subject_occasion_aware_laplace(
            plan,
            subject,
            schedule,
            TOLERANCE,
            MAX_ITERATIONS,
            Default::default(),
        )
    });
    let reference = match joint {
        Ok(r) => {
            records.push(json!({
                "strategy": "joint_laplace", "laplace_nll": r.laplace_nll, "delta_vs_joint": 0.0,
                "converged": r.converged, "iterations": r.iterations, "wall_time_ms": millis,
                "full_width": n, "searched_width": n, "dual_width": n,
            }));
            r.laplace_nll
        }
        Err(e) => {
            records.push(json!({"strategy": "joint_laplace", "error": e.to_string()}));
            f64::NAN
        }
    };

    let (millis, structural) = timed(repeats, || {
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
    records.push(match structural {
        Ok(r) => json!({
            "strategy": "structural_marginalization", "laplace_nll": r.laplace_nll,
            "delta_vs_joint": r.laplace_nll - reference, "converged": r.converged,
            "iterations": r.iterations, "wall_time_ms": millis,
            "marginalized_count": r.marginalized_groups.len(),
            "searched_width": r.reduced_latent_dimension, "dual_width": r.reduced_latent_dimension,
        }),
        Err(e) => json!({"strategy": "structural_marginalization", "error": e.to_string()}),
    });

    let (millis, block) = timed(repeats, || {
        evaluate_subject_occasion_aware_block_elimination(
            plan,
            subject,
            schedule,
            TOLERANCE,
            MAX_ITERATIONS,
            Default::default(),
        )
    });
    let mut calibration = None;
    records.push(match block {
        Ok(r) => {
            let normalized = r
                .normalized_dropped_carry_over_sensitivity
                .iter()
                .copied()
                .fold(0.0, f64::max);
            calibration = Some((normalized, (r.laplace_nll - reference).abs(), r.converged));
            json!({
                "strategy": "block_elimination", "laplace_nll": r.laplace_nll,
                "delta_vs_joint": r.laplace_nll - reference, "converged": r.converged,
                "iterations": r.iterations, "wall_time_ms": millis,
                "searched_width": n, "dual_width": r.sensitivity_width,
                "max_normalized_dropped_carry_over_sensitivity": normalized,
            })
        }
        Err(e) => json!({"strategy": "block_elimination", "error": e.to_string()}),
    });

    for (name, tolerance) in [
        ("composed", FALLBACK_TOLERANCE),
        ("composed_no_fallback", f64::INFINITY),
    ] {
        let choice = policy(RELATIVE_THRESHOLD, tolerance);
        let (millis, result) = timed(repeats, || {
            evaluate_subject_occasion_aware_composed(
                plan,
                subject,
                schedule,
                &choice,
                TOLERANCE,
                MAX_ITERATIONS,
                Default::default(),
            )
        });
        records.push(composed_json(name, result, millis, reference));
    }
    (records, calibration)
}

fn print_case(label: &str, records: &[Value]) {
    let parts: Vec<String> = records
        .iter()
        .map(|r| match r["laplace_nll"].as_f64() {
            Some(_) => format!(
                "{}: {:+.4} nats {:.1}ms",
                r["strategy"].as_str().unwrap(),
                r["delta_vs_joint"].as_f64().unwrap_or(f64::NAN),
                r["wall_time_ms"].as_f64().unwrap_or(f64::NAN)
            ),
            None => format!("{}: ERR", r["strategy"].as_str().unwrap()),
        })
        .collect();
    println!("{label} | {}", parts.join(" | "));
}

fn main() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let oral = oral_ka_plan();
    let mut calibration_points: Vec<Value> = Vec::new();

    // --- A: every-dose oral Ka regimen ----------------------------------------------------------
    let mut regimen_cases = Vec::new();
    for k in [15usize, 30, 60] {
        for design in ["rich", "sparse"] {
            let subject = oral_subject(design, k);
            let schedule = build_subject_schedule(&rule(), &subject).unwrap();
            let repeats = if k >= 60 { 1 } else { 3 };
            let (strategies, calibration) = compare(&oral, &subject, &schedule, repeats);
            print_case(&format!("A {design} K={k}"), &strategies);
            if let Some((normalized, error, converged)) = calibration {
                calibration_points.push(json!({
                    "family": "oral_ka_every_dose", "case": format!("{design} K={k}"),
                    "max_normalized_dropped_carry_over_sensitivity": normalized,
                    "abs_block_error_nats": error,
                    "block_converged": converged,
                }));
            }
            regimen_cases.push(json!({
                "design": design, "occasions": k,
                "observations": subject.events.iter().filter(|e| matches!(e.event, EventKind::Observation { .. })).count(),
                "group_informativeness": schedule.groups.iter().map(|g| g.informativeness).collect::<Vec<_>>(),
                "timing": format!("minimum of {repeats} run(s), machine-dependent"),
                "strategies": strategies,
            }));
        }
    }

    // --- B: relative-information threshold sweep at K = 30 --------------------------------------
    let mut threshold_sweep = Vec::new();
    for design in ["rich", "sparse"] {
        let subject = oral_subject(design, 30);
        let schedule = build_subject_schedule(&rule(), &subject).unwrap();
        let reference = evaluate_subject_occasion_aware_laplace(
            &oral,
            &subject,
            &schedule,
            TOLERANCE,
            MAX_ITERATIONS,
            Default::default(),
        )
        .unwrap()
        .laplace_nll;
        let mut cases = Vec::new();
        for threshold in [0.0, 0.001, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0] {
            let choice = policy(threshold, f64::INFINITY);
            let (millis, result) = timed(3, || {
                evaluate_subject_occasion_aware_composed(
                    &oral,
                    &subject,
                    &schedule,
                    &choice,
                    TOLERANCE,
                    MAX_ITERATIONS,
                    Default::default(),
                )
            });
            let entry = composed_json("composed_no_fallback", result, millis, reference);
            println!(
                "B {design} threshold={threshold}: shrunk={} delta={:+.4}",
                entry["shrunk_count"],
                entry["delta_vs_joint"].as_f64().unwrap_or(f64::NAN)
            );
            cases.push(json!({"threshold": threshold, "result": entry}));
        }
        threshold_sweep.push(json!({
            "design": design, "occasions": 30, "joint_laplace_nll": reference, "cases": cases,
        }));
    }

    // --- C: diagnostic calibration on IV clearance designs --------------------------------------
    let iv = iv_clearance_plan();
    for spacing in [12.0, 16.0, 24.0, 36.0, 48.0, 72.0, 168.0] {
        let samples: Vec<(usize, f64)> = (0..3)
            .flat_map(|d| (1..=4).map(move |i| (d, 2.25 * i as f64)))
            .collect();
        let placeholder = regimen(3, spacing, DoseAdministration::Iv, &samples);
        let latent = [0.1, 0.25, -0.2, 0.1];
        let subject = simulate_values(&iv, placeholder, &latent, 0.05, 1.0);
        let schedule = build_subject_schedule(&rule(), &subject).unwrap();
        let (strategies, calibration) = compare(&iv, &subject, &schedule, 1);
        print_case(&format!("C spacing={spacing}"), &strategies);
        if let Some((normalized, error, converged)) = calibration {
            calibration_points.push(json!({
                "family": "iv_clearance_spacing", "case": format!("spacing {spacing}h"),
                "max_normalized_dropped_carry_over_sensitivity": normalized,
                "abs_block_error_nats": error,
                "block_converged": converged,
            }));
        }
    }
    for gap in [6.0, 12.0, 18.0, 24.0, 36.0, 48.0, 72.0] {
        // An unsampled dose, then six samples 20% above what the group-1 profile alone predicts.
        let samples: Vec<(usize, f64)> = (1..=6).map(|i| (1, 1.5 * i as f64)).collect();
        let placeholder = regimen(2, gap, DoseAdministration::Iv, &samples);
        let mut subject = simulate_values(&iv, placeholder, &[0.0, 0.0, 0.0], 0.0, 0.0);
        for event in &mut subject.events {
            if let EventKind::Observation { value } = &mut event.event {
                *value *= 1.2;
            }
        }
        let schedule = build_subject_schedule(&rule(), &subject).unwrap();
        let (strategies, calibration) = compare(&iv, &subject, &schedule, 1);
        print_case(&format!("C gap={gap}"), &strategies);
        if let Some((normalized, error, converged)) = calibration {
            calibration_points.push(json!({
                "family": "iv_clearance_carry_over_gap", "case": format!("gap {gap}h"),
                "max_normalized_dropped_carry_over_sensitivity": normalized,
                "abs_block_error_nats": error,
                "block_converged": converged,
            }));
        }
    }
    // A non-converged block result would fall back regardless of the tolerance; it is counted,
    // not used as a calibration point.
    let not_converged = calibration_points
        .iter()
        .filter(|p| !p["block_converged"].as_bool().unwrap())
        .count();
    let points: Vec<(f64, f64)> = calibration_points
        .iter()
        .filter(|p| p["block_converged"].as_bool().unwrap())
        .map(|p| {
            (
                p["max_normalized_dropped_carry_over_sensitivity"]
                    .as_f64()
                    .unwrap(),
                p["abs_block_error_nats"].as_f64().unwrap(),
            )
        })
        .collect();
    let tolerance_sweep: Vec<Value> = [1e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0]
        .iter()
        .map(|&tolerance| {
            let kept: Vec<f64> = points
                .iter()
                .filter(|(normalized, _)| *normalized <= tolerance)
                .map(|(_, error)| *error)
                .collect();
            let worst_kept = kept.iter().copied().fold(0.0, f64::max);
            let rejected_below_1e_2 = points
                .iter()
                .filter(|(normalized, error)| *normalized > tolerance && *error < 1e-2)
                .count();
            println!(
                "C tolerance={tolerance}: kept {}/{} converged block results, worst kept error \
{worst_kept:.4} nats, {rejected_below_1e_2} rejected despite < 0.01 nats",
                kept.len(),
                points.len()
            );
            json!({
                "tolerance": tolerance, "converged_cases": points.len(),
                "block_not_converged": not_converged, "kept_block": kept.len(),
                "fell_back": points.len() - kept.len(), "worst_kept_abs_error_nats": worst_kept,
                "fell_back_despite_error_below_0_01_nats": rejected_below_1e_2,
            })
        })
        .collect();

    let report = json!({
        "schema_version": "mantra.iov-composed-latent-treatment-evidence/v1alpha1",
        "settings": {
            "tolerance": TOLERANCE, "max_iterations": MAX_ITERATIONS,
            "relative_information_threshold": RELATIVE_THRESHOLD,
            "normalized_dropped_sensitivity_tolerance": FALLBACK_TOLERANCE,
            "note": "evidence settings, not Decision Gate 1 defaults",
        },
        "oral_ka_regimen": {
            "model": {"CL": 1.0, "V": 10.0, "Ka": 0.8, "q": 3, "r": 1, "pi_ka": PI_KA,
                      "sigma_prop": 0.1, "dose_interval_hours": 24.0, "true_eta": TRUE_ETA},
            "reference": "joint_laplace",
            "cases": regimen_cases,
        },
        "threshold_sweep": threshold_sweep,
        "diagnostic_calibration": {
            "points": calibration_points,
            "tolerance_sweep": tolerance_sweep,
        },
    });
    let path = root.join("validation/iov/reports/composed_latent_treatment_evidence.json");
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(&path, serde_json::to_vec_pretty(&report).unwrap()).unwrap();
    println!("wrote {}", path.display());
}
