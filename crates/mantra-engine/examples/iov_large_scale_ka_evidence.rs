//! Every-dose Ka IOV on the large-scale cohort for issue #52 Stage 2: the acceptance scenario for
//! "no fuss" IOV. An analyst adds an occasion-level `KAPPA_KA` block that re-rolls at every dose
//! (`π = 0.3`) to the #16 cohort's truth model (300 subjects × 181 once-daily oral doses, `q = 3`,
//! `r = 1`, so `K = 181` and a latent width of 184 per subject), and every latent treatment is run
//! on each subject at the truth fixed effects. Population fitting under IOV is Stage 4; this is the
//! inner, per-subject evaluation only.
//!
//! Two data variants, both built in memory:
//! - **as_is** — the checked-in observations, simulated with no IOV (true `π = 0`);
//! - **resimulated** — the same subjects, doses and sample times, with every observation redrawn
//!   from the truth model plus every-dose `KAPPA_KA` at `π = 0.3` and deterministic combined noise.
//!
//! Strategies: `joint_laplace` (the reference), `structural_marginalization` (Studies 2 and 3; on
//! Study 1 the last sample follows the last-but-one dose, so it is `joint_laplace`),
//! `block_elimination` along both search directions, and the composed treatment with the lookahead-1
//! nats check along both directions, with the full-width nats check (the reference check), and with
//! the full-width carrier (`composed_joint`, which is what any fallback returns and so defines each
//! block attempt's actual error). Evidence settings, not Gate 1 defaults.
//!
//! `--mode smoke` runs one rich Study 1 subject and one sparse Study 3 subject per variant,
//! single-threaded. `--mode full` runs all 300 per variant across threads (values are deterministic;
//! wall times are then measured under parallel load) and adds per-study summaries. Failures and
//! non-convergence are recorded, never dropped.
//!
//! `validation/scripts/plot_iov_large_scale_ka.py` renders the report.
use mantra_types::math;

use mantra_data::{compile_event_document, load_event_document, EventKind, SubjectEvents};
use mantra_engine::block_elimination::{
    evaluate_subject_occasion_aware_block_elimination, BlockSearchDirection,
};
use mantra_engine::composed_latent_treatment::{
    evaluate_subject_occasion_aware_composed, CarryOverCheck, CarryOverErrorEstimate,
    CarryOverTolerance, CarryOverTreatment, ComposedCarrier, ComposedLatentTreatmentPolicy,
    ComposedLatentTreatmentResult, ScreeningRule, PRODUCTION_PER_SWITCH_NATS,
    PRODUCTION_TOLERANCE_FLOOR_NATS,
};
use mantra_engine::occasion_execution::{
    evaluate_subject_occasion_aware_laplace, simulate_subject_occasion_aware,
};
use mantra_engine::occasions::{build_subject_schedule, SubjectOccasionSchedule};
use mantra_engine::structural_marginalization::evaluate_subject_occasion_aware_structural_marginalization;
use mantra_model::{load_model_package, ExecutableModelPlan};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

const PI_KA: f64 = 0.3;
const TOLERANCE: f64 = 1e-6;
const MAX_ITERATIONS: usize = 100;
/// Evidence settings, not Gate 1 defaults.
const RELATIVE_THRESHOLD: f64 = 0.01;
const NATS_TOLERANCE: f64 = 0.01;
/// The per-switch carry-over allowance this measure isolates, matching Gate 1's own choice.
const PER_SWITCH_NATS: f64 = PRODUCTION_PER_SWITCH_NATS;
const TOLERANCE_FLOOR_NATS: f64 = PRODUCTION_TOLERANCE_FLOOR_NATS;
const SMOKE_SUBJECTS: [&str; 2] = ["SUBJ-001", "SUBJ-151"];
const STRATEGIES: [&str; 10] = [
    "joint_laplace",
    "structural_marginalization",
    "block_elimination",
    "block_elimination_jacobian",
    "composed_joint",
    "composed_lookahead_check",
    "composed_lookahead_check_jacobian",
    "composed_full_width_check",
    "composed_per_switch_tolerance",
    "composed_gate1_default",
];

/// The #16 truth model with an every-dose, independent `KAPPA_KA` block added to `Ka_i`.
fn iov_plan(root: &Path) -> ExecutableModelPlan {
    let path = root.join("validation/large_scale/fixtures/sparse_multidose_study.model.json");
    let mut package: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    let model = &mut package["scientific_model"];
    model["id"] = json!("sparse-multidose-truth-every-dose-ka-iov");
    model["random_effects"].as_array_mut().unwrap().push(json!({
        "id": "IOV", "effects": ["KAPPA_KA"], "covariance": [[PI_KA * PI_KA]],
        "level": {"occasion": {
            "trigger": {"kind": "dose"},
            "sharing": {"mode": "independent"},
            "before_first_boundary": "own_occasion"
        }}
    }));
    let ka = model["individual_parameters"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|parameter| parameter["id"] == "Ka_i")
        .expect("Ka_i in the large-scale model");
    ka["expression"] = json!({"op": "multiply", "args": [
        {"op": "fixed", "id": "Ka"},
        {"op": "exp", "arg": {"op": "add", "args": [
            {"op": "random_effect", "id": "ETA_KA"},
            {"op": "random_effect", "id": "KAPPA_KA"}
        ]}}
    ]});
    load_model_package(&serde_json::to_vec(&package).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

/// Study label per subject from the source CSV, cross-checked against the documented ID ranges.
fn studies(root: &Path) -> BTreeMap<String, String> {
    let csv = std::fs::read_to_string(
        root.join("validation/large_scale/fixtures/sparse_multidose_study.csv"),
    )
    .unwrap();
    let mut header = csv.lines().next().unwrap().split(',');
    let study_column = header.clone().position(|c| c == "STUDY").unwrap();
    let id_column = header.position(|c| c == "ID").unwrap();
    let mut map = BTreeMap::new();
    for line in csv.lines().skip(1) {
        let fields: Vec<&str> = line.split(',').collect();
        let (id, study) = (fields[id_column], fields[study_column]);
        let number: usize = id.trim_start_matches("SUBJ-").parse().unwrap();
        let expected = match number {
            1..=50 => "STUDY1",
            51..=150 => "STUDY2",
            151..=300 => "STUDY3",
            _ => panic!("subject {id} outside the documented ID ranges"),
        };
        assert_eq!(
            study, expected,
            "subject {id} study disagrees with its ID range"
        );
        if let Some(previous) = map.insert(id.to_owned(), study.to_owned()) {
            assert_eq!(previous, study, "subject {id} changes study within the CSV");
        }
    }
    map
}

/// True latents for the resimulated variant: `η = L·z` with `Ω = LLᵀ` and a deterministic
/// unit-variance `z` per subject, and `κ_g = π·sin(1.7g + phase)`.
fn true_latent(plan: &ExecutableModelPlan, groups: usize, subject_index: usize) -> Vec<f64> {
    let omega = &plan.omega;
    let q = plan.eta_dimension();
    let mut lower = vec![vec![0.0; q]; q];
    for i in 0..q {
        for j in 0..=i {
            let sum: f64 = (0..j).map(|k| lower[i][k] * lower[j][k]).sum();
            if i == j {
                lower[i][i] = (omega[i][i] - sum).sqrt();
            } else {
                lower[i][j] = (omega[i][j] - sum) / lower[j][j];
            }
        }
    }
    let s = subject_index as f64;
    let z: Vec<f64> = (0..q)
        .map(|j| std::f64::consts::SQRT_2 * math::sin(2.1 * s + 1.3 * j as f64 + 0.7))
        .collect();
    let mut latent: Vec<f64> = (0..q)
        .map(|i| (0..=i).map(|j| lower[i][j] * z[j]).sum())
        .collect();
    let phase = 0.37 * s;
    latent.extend((0..groups).map(|g| PI_KA * math::sin(1.7 * g as f64 + phase)));
    latent
}

/// Replaces every observation with the prediction at `latent` under combined noise
/// `pred·(1 + σ_prop·u₁) + σ_add·u₂`, `u` deterministic in `[−1, 1]`.
fn resimulate(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    schedule: &SubjectOccasionSchedule,
    subject_index: usize,
) -> SubjectEvents {
    let latent = true_latent(plan, schedule.group_count(), subject_index);
    let predictions =
        simulate_subject_occasion_aware(plan, subject, schedule, &latent, Default::default())
            .unwrap();
    let by_row: BTreeMap<usize, f64> = predictions
        .into_iter()
        .filter(|p| p.observation.is_some())
        .map(|p| (p.source_row, p.prediction))
        .collect();
    let sigma = |id: &str| {
        plan.model
            .parameters
            .iter()
            .find(|p| p.id.0 == id)
            .unwrap()
            .value
    };
    let (sigma_add, sigma_prop) = (sigma("SIGMA_ADD"), sigma("SIGMA_PROP"));
    let phase = 0.61 * subject_index as f64;
    let mut subject = subject.clone();
    let mut index = 0.0;
    for event in &mut subject.events {
        if let EventKind::Observation { value } = &mut event.event {
            let prediction = by_row[&event.source_row];
            *value = prediction * (1.0 + sigma_prop * math::sin(2.3 * index + phase))
                + sigma_add * math::sin(1.1 * index + 2.0 * phase);
            index += 1.0;
        }
    }
    subject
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

fn estimate_json(estimate: Option<&CarryOverErrorEstimate>) -> Value {
    match estimate {
        Some(e) => json!({
            "estimated_nats_error": e.estimated_nats_error,
            "newton_decrement_nats": e.newton_decrement_nats, "logdet_nats": e.logdet_nats,
            "free_dimension": e.free_dimension, "damping": e.damping,
            "tail_normalized_dropped_carry_over_sensitivity":
                e.tail_normalized_dropped_carry_over_sensitivity,
        }),
        None => Value::Null,
    }
}

fn quantile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    sorted[((sorted.len() - 1) as f64 * p).round() as usize]
}

/// Summary of kappa information relative to the prior precision (full width, before screening
/// removes anything, is not what the composed result reports: it reports the carrier's own pass).
fn information_json(relative: &[f64]) -> Value {
    let mut sorted = relative.to_vec();
    sorted.sort_by(f64::total_cmp);
    json!({
        "count": sorted.len(),
        "median": quantile(&sorted, 0.5), "p90": quantile(&sorted, 0.9), "max": sorted.last(),
        "below_0_01": sorted.iter().filter(|&&v| v < 0.01).count(),
        "below_0_1": sorted.iter().filter(|&&v| v < 0.1).count(),
        "below_1": sorted.iter().filter(|&&v| v < 1.0).count(),
        "values": sorted,
    })
}

fn composed_json(
    name: &str,
    result: &Result<ComposedLatentTreatmentResult, mantra_types::MantraError>,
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
            "block_attempt_converged": r.block_attempt.as_ref().map(|a| a.converged),
            "block_attempt_iterations": r.block_attempt.as_ref().map(|a| a.iterations),
            "block_attempt_termination": r
                .block_attempt
                .as_ref()
                .and_then(|a| a.termination.map(|t| format!("{t:?}"))),
            "max_normalized_dropped_carry_over_sensitivity":
                r.block_attempt.as_ref().map(|a| a.max_normalized_dropped_carry_over_sensitivity()),
            "block_mode_prior_distance":
                r.block_attempt.as_ref().map(|a| a.max_group_prior_distance),
            "block_mode_prior_distance_group":
                r.block_attempt.as_ref().map(|a| a.max_group_prior_distance_group),
            "estimated_screening_cost_nats":
                r.shrunk_coordinates.iter().map(|&index| {
                    let q = r.reduced_latent_dimension - r.estimated_screening_cost_nats.len();
                    r.estimated_screening_cost_nats[index - q]
                }).sum::<f64>(),
            "carry_over_estimate":
                estimate_json(r.block_attempt.as_ref().and_then(|a| a.carry_over_estimate.as_ref())),
            "marginalized_count": r.marginalized_groups.len(),
            "structural_marginalization_skipped": r.structural_marginalization_skipped,
            "shrunk_count": r.shrunk_coordinates.len(),
            "full_width": r.full_latent_dimension, "reduced_width": r.reduced_latent_dimension,
            "searched_width": r.searched_latent_dimension, "dual_width": r.sensitivity_width,
        }),
        Err(e) => json!({"strategy": name, "error": e.to_string()}),
    }
}

/// Every strategy on one subject.
fn evaluate(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    study: &str,
    repeats: usize,
) -> Value {
    let rule = &plan
        .occasion_block
        .as_ref()
        .unwrap()
        .observed_rule("this example")
        .unwrap();
    let schedule = match build_subject_schedule(rule, subject) {
        Ok(schedule) => schedule,
        Err(e) => {
            return json!({"subject": subject.subject.0, "study": study, "schedule_error": e.to_string()})
        }
    };
    let n = plan.eta_dimension() + plan.kappa_dimension() * schedule.group_count();
    let observations = subject
        .events
        .iter()
        .filter(|e| matches!(e.event, EventKind::Observation { .. }))
        .count();
    let mut records = Vec::new();

    let (millis, joint) = timed(repeats, || {
        evaluate_subject_occasion_aware_laplace(
            plan,
            subject,
            &schedule,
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

    if study != "STUDY1" {
        let (millis, structural) = timed(repeats, || {
            evaluate_subject_occasion_aware_structural_marginalization(
                plan,
                subject,
                rule,
                &schedule,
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
                "full_width": n, "searched_width": r.reduced_latent_dimension,
                "dual_width": r.reduced_latent_dimension,
            }),
            Err(e) => json!({"strategy": "structural_marginalization", "error": e.to_string()}),
        });
    }

    let mut block_modes = Vec::new();
    for (name, direction) in [
        ("block_elimination", BlockSearchDirection::TruncatedHessian),
        (
            "block_elimination_jacobian",
            BlockSearchDirection::LookaheadJacobian,
        ),
    ] {
        let (millis, block) = timed(repeats, || {
            evaluate_subject_occasion_aware_block_elimination(
                plan,
                subject,
                &schedule,
                None,
                direction,
                TOLERANCE,
                MAX_ITERATIONS,
                Default::default(),
            )
        });
        records.push(match &block {
            Ok(r) => json!({
                "strategy": name, "laplace_nll": r.laplace_nll,
                "delta_vs_joint": r.laplace_nll - reference, "converged": r.converged,
                "termination": format!("{:?}", r.termination),
                "iterations": r.iterations, "wall_time_ms": millis,
                "full_width": n, "searched_width": n, "dual_width": r.sensitivity_width,
                "max_normalized_dropped_carry_over_sensitivity": r
                    .normalized_dropped_carry_over_sensitivity
                    .iter()
                    .copied()
                    .fold(0.0, f64::max),
            }),
            Err(e) => json!({"strategy": name, "error": e.to_string()}),
        });
        block_modes.push(block.ok().filter(|r| r.converged).map(|r| r.mode));
    }
    let direction_mode_agreement = match (&block_modes[0], &block_modes[1]) {
        (Some(a), Some(b)) => json!(a
            .iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f64::max)),
        _ => Value::Null,
    };

    let policy = |carry_over| ComposedLatentTreatmentPolicy {
        structural_marginalization: true,
        screening: ScreeningRule::RelativeInformation {
            threshold: RELATIVE_THRESHOLD,
        },
        carry_over,
    };
    // Gate 1's chosen policy itself, so this measure reports what production actually runs.
    let gate1_policy = ComposedLatentTreatmentPolicy::production();
    let lookahead = CarryOverCheck::LookaheadOneStep {
        tolerance: CarryOverTolerance::Absolute {
            nats: NATS_TOLERANCE,
        },
    };
    let contribution_check = CarryOverCheck::LookaheadOneStep {
        tolerance: CarryOverTolerance::PerSwitch {
            per_switch_nats: PER_SWITCH_NATS,
            floor_nats: TOLERANCE_FLOOR_NATS,
        },
    };
    let variants = [
        ("composed_joint", CarryOverTreatment::Joint),
        (
            "composed_lookahead_check",
            CarryOverTreatment::BlockElimination {
                check: lookahead,
                direction: BlockSearchDirection::TruncatedHessian,
                mode_guard: None,
            },
        ),
        (
            "composed_lookahead_check_jacobian",
            CarryOverTreatment::BlockElimination {
                check: lookahead,
                direction: BlockSearchDirection::LookaheadJacobian,
                mode_guard: None,
            },
        ),
        (
            "composed_full_width_check",
            CarryOverTreatment::BlockElimination {
                check: CarryOverCheck::FullWidthOneStep {
                    tolerance: CarryOverTolerance::Absolute {
                        nats: NATS_TOLERANCE,
                    },
                },
                direction: BlockSearchDirection::TruncatedHessian,
                mode_guard: None,
            },
        ),
        // The tolerance form alone, against `composed_lookahead_check_jacobian`: same screening,
        // same direction, no mode guard.
        (
            "composed_per_switch_tolerance",
            CarryOverTreatment::BlockElimination {
                check: contribution_check,
                direction: BlockSearchDirection::LookaheadJacobian,
                mode_guard: None,
            },
        ),
    ];
    let mut screened_joint = f64::NAN;
    let mut information = Value::Null;
    let mut attempts: BTreeMap<&str, ComposedLatentTreatmentResult> = BTreeMap::new();
    let gate1_default = ("composed_gate1_default", gate1_policy.carry_over);
    for (name, carry_over) in variants.into_iter().chain([gate1_default]) {
        let choice = if name == "composed_gate1_default" {
            gate1_policy
        } else {
            policy(carry_over)
        };
        let (millis, result) = timed(repeats, || {
            evaluate_subject_occasion_aware_composed(
                plan,
                subject,
                &schedule,
                None,
                &choice,
                TOLERANCE,
                MAX_ITERATIONS,
                Default::default(),
            )
        });
        records.push(composed_json(name, &result, millis, reference));
        if let Ok(r) = result {
            if name == "composed_joint" {
                screened_joint = r.laplace_nll;
            }
            // The lookahead check's own block carrier reads information off the truncated pass:
            // exactly what screening decides on.
            if name == "composed_lookahead_check" {
                information = information_json(&r.relative_information);
            }
            attempts.insert(name, r);
        }
    }
    // Calibration: each check's block attempt against what its fallback would return.
    let calibration: Vec<Value> = [
        "composed_lookahead_check",
        "composed_lookahead_check_jacobian",
        "composed_full_width_check",
    ]
    .iter()
    .filter_map(|name| {
        let r = attempts.get(name)?;
        let attempt = r.block_attempt.as_ref()?;
        Some(json!({
            "strategy": name,
            "block_converged": attempt.converged,
            "block_error_nats": attempt.laplace_nll.map(|value| value - screened_joint),
            "estimate": estimate_json(attempt.carry_over_estimate.as_ref()),
            "kept": r.carrier == ComposedCarrier::BlockElimination,
        }))
    })
    .collect();

    json!({
        "subject": subject.subject.0, "study": study, "observations": observations,
        "groups": schedule.group_count(), "full_width": n,
        "joint_laplace_nll": reference, "screened_joint_laplace_nll": screened_joint,
        "records": records, "calibration": calibration,
        "block_direction_mode_max_abs_difference": direction_mode_agreement,
        "relative_information": information,
    })
}

fn record<'a>(case: &'a Value, strategy: &str) -> Option<&'a Value> {
    case["records"]
        .as_array()?
        .iter()
        .find(|r| r["strategy"] == strategy)
}

/// Per study and strategy: counts, time distribution, speed-up against joint, accuracy, and the
/// calibration misclassifications of each check. Errors and non-convergence stay in the counts.
fn summarize(cases: &[Value]) -> Value {
    let mut by_study: BTreeMap<String, Vec<&Value>> = BTreeMap::new();
    for case in cases {
        by_study
            .entry(case["study"].as_str().unwrap().to_owned())
            .or_default()
            .push(case);
        by_study.entry("ALL".into()).or_default().push(case);
    }
    let mut out = serde_json::Map::new();
    for (study, cases) in by_study {
        let schedule_errors = cases
            .iter()
            .filter(|c| c.get("schedule_error").is_some())
            .count();
        let mut strategies = serde_json::Map::new();
        for strategy in STRATEGIES {
            let records: Vec<(&Value, &Value)> = cases
                .iter()
                .filter_map(|c| record(c, strategy).map(|r| (*c, r)))
                .collect();
            if records.is_empty() {
                continue;
            }
            let errors = records
                .iter()
                .filter(|(_, r)| r.get("error").is_some())
                .count();
            let not_converged = records
                .iter()
                .filter(|(_, r)| r["converged"] == false)
                .count();
            let mut times: Vec<f64> = records
                .iter()
                .filter_map(|(_, r)| r["wall_time_ms"].as_f64())
                .collect();
            times.sort_by(f64::total_cmp);
            let mut speedups: Vec<f64> = records
                .iter()
                .filter_map(|(c, r)| {
                    Some(
                        record(c, "joint_laplace")?["wall_time_ms"].as_f64()?
                            / r["wall_time_ms"].as_f64()?,
                    )
                })
                .collect();
            speedups.sort_by(f64::total_cmp);
            let worst_abs_delta = records
                .iter()
                .filter_map(|(_, r)| r["delta_vs_joint"].as_f64())
                .fold(0.0, |m: f64, d| {
                    if d.is_nan() || m.is_nan() {
                        f64::NAN
                    } else {
                        m.max(d.abs())
                    }
                });
            // Non-converged values are kept in the counts but reported separately from accuracy.
            let worst_converged_abs_delta = records
                .iter()
                .filter(|(_, r)| r["converged"] == true)
                .filter_map(|(_, r)| r["delta_vs_joint"].as_f64())
                .fold(0.0, |m: f64, d| {
                    if d.is_nan() || m.is_nan() {
                        f64::NAN
                    } else {
                        m.max(d.abs())
                    }
                });
            let mut terminations: BTreeMap<String, usize> = BTreeMap::new();
            for (_, r) in &records {
                let termination = r["termination"]
                    .as_str()
                    .or_else(|| r["block_attempt_termination"].as_str());
                if let Some(termination) = termination {
                    *terminations.entry(termination.to_owned()).or_default() += 1;
                }
            }
            let mut fallbacks: BTreeMap<String, usize> = BTreeMap::new();
            let mut kept = 0;
            for (_, r) in &records {
                match r["fallback"].as_str() {
                    Some(reason) => {
                        let kind = reason.split([' ', '{', '(']).next().unwrap().to_owned();
                        *fallbacks.entry(kind).or_default() += 1;
                    }
                    None if r["carrier"] == "block_elimination" => kept += 1,
                    None => {}
                }
            }
            strategies.insert(
                strategy.into(),
                json!({
                    "subjects": records.len(), "errors": errors, "not_converged": not_converged,
                    "median_ms": quantile(&times, 0.5), "p90_ms": quantile(&times, 0.9),
                    "max_ms": times.last(), "total_ms": times.iter().sum::<f64>(),
                    "median_speedup_vs_joint": quantile(&speedups, 0.5),
                    "min_speedup_vs_joint": speedups.first(),
                    "worst_abs_delta_vs_joint": worst_abs_delta,
                    "worst_converged_abs_delta_vs_joint": worst_converged_abs_delta,
                    "block_terminations": terminations,
                    "block_kept": kept, "fallbacks": fallbacks,
                }),
            );
        }
        let mut checks = serde_json::Map::new();
        for check in [
            "composed_lookahead_check",
            "composed_lookahead_check_jacobian",
            "composed_full_width_check",
        ] {
            let points: Vec<&Value> = cases
                .iter()
                .filter_map(|c| {
                    c["calibration"]
                        .as_array()?
                        .iter()
                        .find(|p| p["strategy"] == check)
                })
                .collect();
            let kept_above = points
                .iter()
                .filter(|p| {
                    p["kept"] == true
                        && p["block_error_nats"]
                            .as_f64()
                            .is_some_and(|e| e.abs() > NATS_TOLERANCE)
                })
                .count();
            let fell_back_below = points
                .iter()
                .filter(|p| {
                    p["kept"] == false
                        && p["block_error_nats"]
                            .as_f64()
                            .is_some_and(|e| e.abs() <= NATS_TOLERANCE)
                })
                .count();
            let worst_kept = points
                .iter()
                .filter(|p| p["kept"] == true)
                .filter_map(|p| p["block_error_nats"].as_f64())
                .fold(0.0, |m: f64, e| m.max(e.abs()));
            checks.insert(
                check.into(),
                json!({
                    "points": points.len(),
                    "kept_although_error_above_tolerance": kept_above,
                    "fell_back_although_error_within_tolerance": fell_back_below,
                    "worst_kept_abs_error_nats": worst_kept,
                }),
            );
        }
        let relative: Vec<f64> = cases
            .iter()
            .filter_map(|c| c["relative_information"]["values"].as_array())
            .flatten()
            .filter_map(Value::as_f64)
            .collect();
        let mut information = information_json(&relative);
        information.as_object_mut().unwrap().remove("values");
        out.insert(
            study,
            json!({
                "subjects": cases.len(), "schedule_errors": schedule_errors,
                "strategies": strategies, "checks": checks,
                "relative_information": information,
            }),
        );
    }
    Value::Object(out)
}

fn print_case(variant: &str, case: &Value) {
    let parts: Vec<String> = case["records"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|r| match r["laplace_nll"].as_f64() {
            Some(_) => format!(
                "{}: {:+.4} {:.0}ms{}",
                r["strategy"].as_str().unwrap(),
                r["delta_vs_joint"].as_f64().unwrap_or(f64::NAN),
                r["wall_time_ms"].as_f64().unwrap_or(f64::NAN),
                if r["fallback"].is_string() {
                    " ‡"
                } else {
                    ""
                }
            ),
            None => format!("{}: ERR", r["strategy"].as_str().unwrap()),
        })
        .collect();
    println!(
        "{variant} {} ({}, {} obs, K={}) | {}",
        case["subject"].as_str().unwrap_or("?"),
        case["study"].as_str().unwrap_or("?"),
        case["observations"],
        case["groups"],
        parts.join(" | ")
    );
}

fn main() {
    let mut mode = String::from("smoke");
    let mut output: Option<PathBuf> = None;
    let mut only: Vec<String> = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--mode" => mode = args.next().expect("--mode expects smoke|full"),
            "--output" => {
                output = Some(PathBuf::from(args.next().expect("--output expects a path")))
            }
            // Restricts the run to named subjects (repeatable), for tracing single cases.
            "--subject" => only.push(args.next().expect("--subject expects a subject id")),
            other => panic!("unknown argument '{other}'"),
        }
    }
    assert!(
        mode == "smoke" || mode == "full",
        "--mode expects smoke|full, got '{mode}'"
    );
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let output = output
        .unwrap_or_else(|| root.join(format!("validation/iov/reports/large_scale_ka_{mode}.json")));

    let plan = iov_plan(&root);
    let rule = plan
        .occasion_block
        .as_ref()
        .unwrap()
        .observed_rule("this example")
        .unwrap()
        .clone();
    let studies = studies(&root);
    let events = load_event_document(
        &std::fs::read(
            root.join("validation/large_scale/fixtures/sparse_multidose_study.events.json"),
        )
        .unwrap(),
    )
    .unwrap();
    let population = compile_event_document(&events.document).unwrap();
    assert_eq!(population.subjects.len(), 300);

    let selected: Vec<(usize, &SubjectEvents)> = population
        .subjects
        .iter()
        .enumerate()
        .filter(|(_, s)| {
            let id = s.subject.0.as_str();
            if only.is_empty() {
                mode == "full" || SMOKE_SUBJECTS.contains(&id)
            } else {
                only.iter().any(|o| o == id)
            }
        })
        .collect();
    let repeats = 1;

    let started = Instant::now();
    let mut variants = serde_json::Map::new();
    for variant in ["as_is", "resimulated"] {
        let subjects: Vec<(SubjectEvents, String)> = selected
            .iter()
            .map(|(index, subject)| {
                let study = studies[&subject.subject.0].clone();
                let data = if variant == "as_is" {
                    (*subject).clone()
                } else {
                    let schedule = build_subject_schedule(&rule, subject).unwrap();
                    resimulate(&plan, subject, &schedule, *index)
                };
                (data, study)
            })
            .collect();
        let run =
            |(subject, study): &(SubjectEvents, String)| evaluate(&plan, subject, study, repeats);
        let cases: Vec<Value> = if mode == "full" {
            mantra_exec::map(mantra_exec::Axis::Subject, &subjects, run)
        } else {
            subjects.iter().map(run).collect()
        };
        for case in &cases {
            if mode == "smoke" || !only.is_empty() {
                print_case(variant, case);
            }
        }
        let summary = summarize(&cases);
        if mode == "full" {
            println!(
                "{variant}: {}",
                serde_json::to_string_pretty(&summary["ALL"]).unwrap()
            );
        }
        variants.insert(variant.into(), json!({"summary": summary, "cases": cases}));
    }

    let report = json!({
        "issue": 52,
        "stage": 2,
        "description": "Every-dose Ka IOV (K = 181) on the #16 large-scale cohort: every latent treatment per subject at the truth fixed effects.",
        "mode": mode,
        "settings": {
            "pi_ka": PI_KA, "tolerance": TOLERANCE, "max_iterations": MAX_ITERATIONS,
            "relative_information_threshold": RELATIVE_THRESHOLD, "nats_tolerance": NATS_TOLERANCE,
            "per_switch_nats": PER_SWITCH_NATS,
            "tolerance_floor_nats": TOLERANCE_FLOOR_NATS,
            "gate1_default_policy": format!("{:?}", ComposedLatentTreatmentPolicy::production()),
            "structural_marginalization": true,
            "threads": if mode == "full" { mantra_exec::current_threads() } else { 1 },
            "wall_time_note": if mode == "full" {
                "per-subject wall times measured with subjects running in parallel; relative comparisons only"
            } else {
                "single-threaded, one run per strategy; machine-dependent"
            },
        },
        "subjects": selected.iter().map(|(_, s)| s.subject.0.clone()).collect::<Vec<_>>(),
        "total_wall_time_s": started.elapsed().as_secs_f64(),
        "variants": variants,
    });
    std::fs::write(
        &output,
        serde_json::to_string_pretty(&report).unwrap() + "\n",
    )
    .unwrap();
    println!("wrote {}", output.display());
}
