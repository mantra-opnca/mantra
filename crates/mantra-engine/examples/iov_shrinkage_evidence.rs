//! Comparison harness for issue #52 Stage 3's five shrinkage/EBE diagnostic candidates
//! (`crate::occasion_diagnostics::KappaShrinkageCandidate`), toward Decision Gate 2.
//!
//! Four designs, all built here from public types only (no dependency on the crate's private
//! `iov_test_support` fixtures, since an example is a separate compilation unit):
//!
//! - **`heterogeneous_k`**: 5 subjects with K=6 occasions each, 1 subject with K=9, every
//!   coordinate `Estimated` (`joint_laplace`, no screening) — exercises `PerIndex`'s low-n guard
//!   (`validation/iov/SHRINKAGE.md` §2) the way `occasion_diagnostics::tests::
//!   per_index_profile_reflects_heterogeneous_k_bucket_membership_and_flags_low_n` does at unit
//!   scale, but through this harness's population-level report.
//! - **`threshold_sweep`**: one subject with two richly-sampled occasions and two sparse
//!   (washout-only) ones, evaluated under `ComposedLatentTreatmentPolicy` at increasing
//!   `ScreeningRule::RelativeInformation` thresholds — exercises `Pooled`'s provenance filter: as
//!   the sparse occasions get pinned, a naive (unfiltered) pool of every reported kappa mode
//!   collapses toward the prior mean and *overstates* shrinkage relative to the
//!   provenance-filtered number this harness also reports.
//! - **`coupled_vs_decoupled`**: issue #52 Stage 2 RQ3's placement contrast (kappa sharing eta's
//!   own parameter vs. not), K=4, `joint_laplace` only (isolates the coupling effect from
//!   screening) — `PosteriorVariance` and `GeometryFirst` on both placements.
//! - **`iov_rich`**: a new Stage 3 design (the plan's "IOV-rich" design) — IV clearance, K=8
//!   occasions, 6 samples/occasion, subjects simulated from *known* kappa draws, so reported
//!   shrinkage/posterior-variance can be checked against actual recovery error, not just internal
//!   consistency. Unlike Stage 2's mostly near-zero-information Ka designs, this one is built to
//!   have genuinely non-degenerate per-occasion information.
//!
//! `--mode smoke` runs small versions of all four designs (a few seconds). `--mode full` widens
//! `iov_rich` and the threshold sweep. Does **not** touch the K=181 large-scale cohort — that is a
//! separate later plan step (cohort-scale evidence), reusing this harness's comparison functions
//! rather than duplicating them.
//!
//! `validation/scripts/verify_iov_shrinkage.py` checks this report; `plot_iov_shrinkage.py`
//! renders it.

use mantra_data::{DoseAdministration, EventKind, EventRecord, SegmentedPopulation, SubjectEvents};
use mantra_engine::composed_latent_treatment::{
    CarryOverTreatment, ComposedLatentTreatmentPolicy, ScreeningRule,
};
use mantra_engine::occasion_diagnostics::{
    compute_occasion_population_diagnostics, GeometryFirstKappaShrinkage, KappaIndexBucket,
    KappaShrinkage, KappaShrinkageCandidate, OccasionPopulationDiagnostics,
    OccasionSubjectKappaDiagnostic, PerIndexKappaShrinkage, PooledKappaShrinkage,
    PosteriorVarianceKappaShrinkage, ProvenanceSummary, StratifiedKappaShrinkage, StratumCell,
};
use mantra_engine::occasion_execution::{
    simulate_subject_occasion_aware, KappaCoordinateProvenance,
};
use mantra_engine::occasion_population::{
    evaluate_population_occasion_aware, OccasionPopulationSettings, OccasionPopulationTreatment,
};
use mantra_engine::occasions::build_subject_schedule;
use mantra_model::{load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy};
use mantra_types::SubjectId;
use serde_json::{json, Value};
use std::path::PathBuf;

const TOLERANCE: f64 = 1e-6;
const MAX_ITERATIONS: usize = 100;

// --- Model and subject construction (public-API equivalents of the crate's private
// --- `iov_test_support`/`occasion_diagnostics::tests` fixtures; an example crate cannot import
// --- those `pub(crate)`/`#[cfg(test)]` items, so this reconstructs the same small designs
// --- directly, following the same JSON-model-package pattern `iov_large_scale_ka_evidence.rs`
// --- already uses). ---------------------------------------------------------------------------

/// One-compartment IV model. `coupled`: `CL_i` carries both `ETA_CL` and `KAPPA` (kappa shares
/// eta's own posterior curvature). Otherwise: `V_i` carries `KAPPA` alone (a parameter eta never
/// touches). Mirrors issue #52 Stage 2 RQ3's `Placement::{SameParameter,DifferentParameter}`
/// contrast (`iov_variance_component_evidence.rs`), rebuilt here since that module is a binary
/// example, not an importable one.
fn iv_plan(coupled: bool, omega: f64, pi: f64) -> ExecutableModelPlan {
    let cl_i = if coupled {
        json!({"op": "multiply", "args": [
            {"op": "fixed", "id": "CL"},
            {"op": "exp", "arg": {"op": "add", "args": [
                {"op": "random_effect", "id": "ETA_CL"},
                {"op": "random_effect", "id": "KAPPA"}
            ]}}
        ]})
    } else {
        json!({"op": "multiply", "args": [
            {"op": "fixed", "id": "CL"},
            {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_CL"}}
        ]})
    };
    let v_i = if coupled {
        json!({"op": "fixed", "id": "V"})
    } else {
        json!({"op": "multiply", "args": [
            {"op": "fixed", "id": "V"},
            {"op": "exp", "arg": {"op": "random_effect", "id": "KAPPA"}}
        ]})
    };
    let package = json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "iov-shrinkage-evidence-iv",
            "parameters": [
                {"id": "CL", "value": 4.0, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                {"id": "V", "value": 20.0, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                {"id": "SIGMA", "value": 0.1, "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"}
            ],
            "random_effects": [
                {"id": "IIV", "effects": ["ETA_CL"], "covariance": [[omega * omega]]},
                {
                    "id": "IOV", "effects": ["KAPPA"], "covariance": [[pi * pi]],
                    "level": {"occasion": {
                        "trigger": {"kind": "dose"},
                        "sharing": {"mode": "independent"},
                        "before_first_boundary": "own_occasion"
                    }}
                }
            ],
            "individual_parameters": [
                {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": cl_i},
                {"id": "V_i", "unit": {"symbol": "L"}, "expression": v_i}
            ],
            "components": [
                {"kind": "one_compartment_linear", "id": "PK", "administration": "iv_bolus",
                 "clearance": "CL_i", "volume": "V_i"}
            ],
            "endpoints": [
                {"id": "DV", "component": "PK", "prediction": "central_concentration",
                 "likelihood": {"kind": "proportional_normal", "sigma_prop": "SIGMA"}}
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
            tags: Default::default(),
        },
    }
}

fn observation(time: f64, source_row: usize, value: f64) -> EventRecord {
    EventRecord {
        subject: SubjectId("s1".into()),
        time,
        order: None,
        source_row,
        event: EventKind::Observation { value },
    }
}

/// A subject built from `(time, Some(amount))` doses and `(time, None)` observations, in order;
/// observation values follow a plausible decaying shape (the exact values do not matter for
/// comparisons across candidates run on the same data).
fn subject_from(records: &[(f64, Option<f64>)], value_scale: f64) -> SubjectEvents {
    let mut last_dose = 0.0;
    let events = records
        .iter()
        .enumerate()
        .map(|(row, &(time, amount))| match amount {
            Some(amount) => {
                last_dose = time;
                dose(time, row, amount)
            }
            None => observation(
                time,
                row,
                value_scale * 5.0 * (-0.2 * (time - last_dose)).exp(),
            ),
        })
        .collect();
    SubjectEvents {
        subject: SubjectId("s1".into()),
        events,
    }
}

fn renamed(mut subject: SubjectEvents, name: &str) -> SubjectEvents {
    subject.subject = SubjectId(name.into());
    for record in &mut subject.events {
        record.subject = subject.subject.clone();
    }
    subject
}

fn population(subjects: Vec<SubjectEvents>) -> SegmentedPopulation {
    SegmentedPopulation {
        total_records: subjects.iter().map(|s| s.events.len()).sum(),
        subjects,
        declarations: Default::default(),
    }
}

/// `count` richly-sampled every-12h IV occasions, every occasion directly observed.
fn subject_with_occasion_count(count: usize) -> SubjectEvents {
    let mut records = Vec::new();
    for occasion in 0..count {
        let start = 12.0 * occasion as f64;
        records.push((start, Some(100.0)));
        records.extend((1..=4).map(|i| (start + 2.0 * i as f64, None)));
    }
    subject_from(&records, 1.0)
}

fn evaluate_joint(
    model: &ExecutableModelPlan,
    pop: &SegmentedPopulation,
) -> mantra_engine::occasion_population::OccasionPopulationEvaluation {
    evaluate_population_occasion_aware(
        model,
        pop,
        &OccasionPopulationSettings {
            treatment: OccasionPopulationTreatment::JointLaplace,
            tolerance: TOLERANCE,
            max_iterations: MAX_ITERATIONS,
            generic_ode_solver: GenericOdeSolverPolicy::default(),
            population_carry_over_budget: None,
        },
    )
    .unwrap()
}

// --- Manual JSON encoding of `occasion_diagnostics`'s report types (none of them derive
// --- `Serialize` — matching this repo's existing evidence-example convention of building `Value`s
// --- by hand from a production struct's fields, e.g. `iov_large_scale_ka_evidence.rs::
// --- composed_json`, rather than adding a serde dependency to research-only production types).----

fn provenance_json(p: &KappaCoordinateProvenance) -> Value {
    match p {
        KappaCoordinateProvenance::Estimated => json!({"kind": "estimated"}),
        KappaCoordinateProvenance::Pinned {
            conditional_prior_variance,
        } => json!({"kind": "pinned", "conditional_prior_variance": conditional_prior_variance}),
        KappaCoordinateProvenance::Marginalized => json!({"kind": "marginalized"}),
    }
}

fn subject_diagnostic_json(entry: &OccasionSubjectKappaDiagnostic) -> Value {
    json!({
        "subject": entry.subject.0, "group": entry.group, "index": entry.index,
        "label": entry.label, "informativeness": format!("{:?}", entry.informativeness),
        "kappa": entry.kappa, "kappa_posterior_variance": entry.kappa_posterior_variance,
        "provenance": entry.provenance.iter().map(provenance_json).collect::<Vec<_>>(),
        "information_distance": entry.information_distance,
    })
}

fn index_bucket_json(bucket: &KappaIndexBucket) -> Value {
    json!({
        "index": bucket.index, "estimated_count": bucket.estimated_count,
        "empirical_mean": bucket.empirical_mean, "empirical_sd": bucket.empirical_sd,
        "sd_shrinkage_percent": bucket.sd_shrinkage_percent,
        "var_shrinkage_percent": bucket.var_shrinkage_percent,
        "pinned_count": bucket.pinned_count, "marginalized_count": bucket.marginalized_count,
        "low_n": bucket.low_n,
    })
}

fn stratum_cell_json(cell: &StratumCell) -> Value {
    match cell {
        StratumCell::Estimated {
            informativeness,
            estimated_count,
            empirical_mean,
            empirical_sd,
            sd_shrinkage_percent,
            var_shrinkage_percent,
        } => json!({
            "kind": "estimated", "informativeness": format!("{informativeness:?}"),
            "estimated_count": estimated_count, "empirical_mean": empirical_mean,
            "empirical_sd": empirical_sd, "sd_shrinkage_percent": sd_shrinkage_percent,
            "var_shrinkage_percent": var_shrinkage_percent,
        }),
        StratumCell::Pinned {
            informativeness,
            pinned_count,
            mean_shrinkage_percent,
        } => json!({
            "kind": "pinned", "informativeness": format!("{informativeness:?}"),
            "pinned_count": pinned_count, "mean_shrinkage_percent": mean_shrinkage_percent,
        }),
        StratumCell::Marginalized {
            informativeness,
            marginalized_count,
        } => json!({
            "kind": "marginalized", "informativeness": format!("{informativeness:?}"),
            "marginalized_count": marginalized_count,
        }),
    }
}

fn geometry_first_json(g: &GeometryFirstKappaShrinkage) -> Value {
    json!({
        "estimated_count": g.estimated_count,
        "estimated_median_information_distance": g.estimated_median_information_distance,
        "estimated_p90_information_distance": g.estimated_p90_information_distance,
        "pinned_count": g.pinned_count,
        "pinned_median_information_distance": g.pinned_median_information_distance,
        "marginalized_count": g.marginalized_count,
        "mixed_provenance_count": g.mixed_provenance_count,
    })
}

fn kappa_shrinkage_json(k: &KappaShrinkage) -> Value {
    match k {
        KappaShrinkage::PosteriorVariance(PosteriorVarianceKappaShrinkage {
            name,
            population_variance,
            estimated_count,
            mean_individual_shrinkage_percent,
            pinned_count,
            pinned_mean_shrinkage_percent,
            marginalized_count,
        }) => json!({
            "candidate": "posterior_variance", "name": name,
            "population_variance": population_variance, "estimated_count": estimated_count,
            "mean_individual_shrinkage_percent": mean_individual_shrinkage_percent,
            "pinned_count": pinned_count,
            "pinned_mean_shrinkage_percent": pinned_mean_shrinkage_percent,
            "marginalized_count": marginalized_count,
        }),
        KappaShrinkage::Pooled(PooledKappaShrinkage {
            name,
            population_variance,
            population_sd,
            estimated_count,
            empirical_mean,
            empirical_sd,
            sd_shrinkage_percent,
            var_shrinkage_percent,
            pinned_count,
            marginalized_count,
        }) => json!({
            "candidate": "pooled", "name": name, "population_variance": population_variance,
            "population_sd": population_sd, "estimated_count": estimated_count,
            "empirical_mean": empirical_mean, "empirical_sd": empirical_sd,
            "sd_shrinkage_percent": sd_shrinkage_percent,
            "var_shrinkage_percent": var_shrinkage_percent,
            "pinned_count": pinned_count, "marginalized_count": marginalized_count,
        }),
        KappaShrinkage::PerIndex(PerIndexKappaShrinkage {
            name,
            population_variance,
            population_sd,
            buckets,
        }) => json!({
            "candidate": "per_index", "name": name, "population_variance": population_variance,
            "population_sd": population_sd,
            "buckets": buckets.iter().map(index_bucket_json).collect::<Vec<_>>(),
        }),
        KappaShrinkage::Stratified(StratifiedKappaShrinkage {
            name,
            population_variance,
            population_sd,
            cells,
        }) => json!({
            "candidate": "stratified", "name": name, "population_variance": population_variance,
            "population_sd": population_sd,
            "cells": cells.iter().map(stratum_cell_json).collect::<Vec<_>>(),
        }),
        KappaShrinkage::GeometryFirst(g) => {
            let mut v = geometry_first_json(g);
            v["candidate"] = json!("geometry_first");
            v
        }
    }
}

fn provenance_summary_json(s: &ProvenanceSummary) -> Value {
    json!({"estimated": s.estimated, "pinned": s.pinned, "marginalized": s.marginalized})
}

fn diagnostics_json(d: &OccasionPopulationDiagnostics) -> Value {
    json!({
        "model_hash": d.model_hash,
        "kappa_shrinkage": d.kappa_shrinkage.iter().map(kappa_shrinkage_json).collect::<Vec<_>>(),
        "subjects": d.subjects.iter().map(subject_diagnostic_json).collect::<Vec<_>>(),
        "provenance_summary": provenance_summary_json(&d.provenance_summary),
    })
}

/// Every candidate, run over the same already-computed `evaluation`.
fn all_candidates_json(
    model: &ExecutableModelPlan,
    pop: &SegmentedPopulation,
    evaluation: &mantra_engine::occasion_population::OccasionPopulationEvaluation,
) -> Value {
    let mut out = serde_json::Map::new();
    for candidate in [
        KappaShrinkageCandidate::PosteriorVariance,
        KappaShrinkageCandidate::Pooled,
        KappaShrinkageCandidate::PerIndex,
        KappaShrinkageCandidate::Stratified,
        KappaShrinkageCandidate::GeometryFirst,
    ] {
        let name = match candidate {
            KappaShrinkageCandidate::PosteriorVariance => "posterior_variance",
            KappaShrinkageCandidate::Pooled => "pooled",
            KappaShrinkageCandidate::PerIndex => "per_index",
            KappaShrinkageCandidate::Stratified => "stratified",
            KappaShrinkageCandidate::GeometryFirst => "geometry_first",
        };
        let report = compute_occasion_population_diagnostics(
            model,
            pop,
            "iov-shrinkage-evidence",
            evaluation,
            candidate,
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        out.insert(name.into(), diagnostics_json(&report));
    }
    Value::Object(out)
}

// --- Design 1: heterogeneous K, exercising PerIndex's low-n guard at harness scale -------------

fn heterogeneous_k_case() -> Value {
    let model = iv_plan(false, 0.3, 0.4);
    let mut subjects: Vec<SubjectEvents> = (0..5)
        .map(|i| renamed(subject_with_occasion_count(6), &format!("s{i}")))
        .collect();
    subjects.push(renamed(subject_with_occasion_count(9), "s-long"));
    let pop = population(subjects);
    let evaluation = evaluate_joint(&model, &pop);
    json!({
        "description": "5 subjects at K=6, 1 subject at K=9, joint_laplace (no screening) — \
    exercises PerIndex's low-n guard at harness scale.",
        "candidates": all_candidates_json(&model, &pop, &evaluation),
    })
}

// --- Design 2: threshold sweep, exercising Pooled's provenance filter --------------------------

/// Two richly-sampled occasions (0h, 24h) and two occasions whose own window has no observations
/// at all (12h, 36h — the last has none afterward either, so it is data-uninformative under any
/// screening rule) — the same design `occasion_diagnostics::tests::
/// pooled_shrinkage_excludes_pinned_coordinates_and_naive_pooling_overstates_shrinkage` already
/// validated pins at least the fully-uninformative trailing occasion (36h) while leaving both rich
/// ones estimated, rebuilt here (that test module is private to the crate).
fn threshold_subject() -> SubjectEvents {
    subject_from(
        &[
            (0.0, Some(100.0)),
            (2.0, None),
            (4.0, None),
            (6.0, None),
            (8.0, None),
            (12.0, Some(100.0)),
            (24.0, Some(100.0)),
            (26.0, None),
            (28.0, None),
            (30.0, None),
            (32.0, None),
            (36.0, Some(100.0)),
        ],
        1.0,
    )
}

fn threshold_sweep_case(thresholds: &[f64]) -> Value {
    let model = iv_plan(false, 0.3, 0.5);
    let pop = population(vec![threshold_subject()]);
    let sweeps: Vec<Value> = thresholds
        .iter()
        .map(|&threshold| {
            let evaluation = evaluate_population_occasion_aware(
                &model,
                &pop,
                &OccasionPopulationSettings {
                    treatment: OccasionPopulationTreatment::Composed(
                        ComposedLatentTreatmentPolicy {
                            structural_marginalization: false,
                            screening: ScreeningRule::RelativeInformation { threshold },
                            carry_over: CarryOverTreatment::Joint,
                        },
                    ),
                    tolerance: TOLERANCE,
                    max_iterations: MAX_ITERATIONS,
                    generic_ode_solver: GenericOdeSolverPolicy::default(),
                    population_carry_over_budget: None,
                },
            )
            .unwrap();
            let report = compute_occasion_population_diagnostics(
                &model,
                &pop,
                "threshold-sweep",
                &evaluation,
                KappaShrinkageCandidate::Pooled,
                GenericOdeSolverPolicy::default(),
            )
            .unwrap();
            let KappaShrinkage::Pooled(stats) = &report.kappa_shrinkage[0] else {
                unreachable!("Pooled candidate always reports a Pooled rollup")
            };
            // Naive: pool every reported kappa mode with no provenance filter at all — the
            // comparison point `validation/iov/SHRINKAGE.md`'s pooled section names.
            let naive_values: Vec<f64> = report.subjects.iter().map(|s| s.kappa[0]).collect();
            let naive_mean = naive_values.iter().sum::<f64>() / naive_values.len() as f64;
            let naive_variance = naive_values
                .iter()
                .map(|v| (v - naive_mean).powi(2))
                .sum::<f64>()
                / (naive_values.len() as f64 - 1.0).max(1.0);
            let naive_sd = naive_variance.sqrt();
            let population_sd = stats.population_sd;
            let naive_sd_shrinkage_percent = if population_sd > 0.0 {
                (1.0 - naive_sd / population_sd) * 100.0
            } else {
                0.0
            };
            json!({
                "threshold": threshold,
                "provenance_summary": provenance_summary_json(&report.provenance_summary),
                "filtered_sd_shrinkage_percent": stats.sd_shrinkage_percent,
                "naive_unfiltered_sd_shrinkage_percent": naive_sd_shrinkage_percent,
            })
        })
        .collect();
    json!({
        "description": "One subject, two rich + two sparse occasions, ComposedLatentTreatmentPolicy \
    at increasing RelativeInformation thresholds — as sparse occasions get pinned, naive (unfiltered) \
    pooling should overstate shrinkage relative to Pooled's provenance-filtered number.",
        "sweep": sweeps,
    })
}

// --- Design 3: coupled vs. decoupled placement (issue #52 Stage 2 RQ3), K=4 ---------------------

fn coupled_vs_decoupled_case() -> Value {
    let mut out = serde_json::Map::new();
    for (label, coupled) in [("kappa_on_cl", true), ("kappa_on_v", false)] {
        let model = iv_plan(coupled, 0.3, 0.3);
        let pop = population(vec![subject_with_occasion_count(4)]);
        let evaluation = evaluate_joint(&model, &pop);
        out.insert(
            label.into(),
            json!({
                "candidates": all_candidates_json(&model, &pop, &evaluation),
            }),
        );
    }
    json!({
        "description": "K=4 richly-sampled IV occasions, joint_laplace (isolates the coupling \
    effect from screening) — kappa sharing eta's own parameter (kappa_on_cl) should shrink less \
    (retain more posterior information) than kappa on a parameter eta never touches (kappa_on_v).",
        "placements": out,
    })
}

// --- Design 4: IOV-rich, known-truth recovery ---------------------------------------------------

/// True kappa draws, deterministic per subject: `κ_g = pi * sin(1.7g + 0.37*subject_index)`.
fn true_kappa(pi: f64, groups: usize, subject_index: usize) -> Vec<f64> {
    let phase = 0.37 * subject_index as f64;
    (0..groups)
        .map(|g| pi * (1.7 * g as f64 + phase).sin())
        .collect()
}

/// Replaces every observation with the model's prediction at `kappa` plus deterministic combined
/// noise (`iov_large_scale_ka_evidence.rs::resimulate`'s pattern, at eta=0 since this design's
/// point is isolating kappa recovery, not eta/kappa confounding).
fn resimulate_known_kappa(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    kappa: &[f64],
    subject_index: usize,
) -> SubjectEvents {
    let rule = &plan.occasion_block.as_ref().unwrap().rule;
    let schedule = build_subject_schedule(rule, subject).unwrap();
    // `simulate_subject_occasion_aware` takes the full `[eta; kappa]` latent vector; eta=0 here
    // since this design isolates kappa recovery, not eta/kappa confounding.
    let mut latent = vec![0.0; plan.eta_dimension()];
    latent.extend_from_slice(kappa);
    let predictions =
        simulate_subject_occasion_aware(plan, subject, &schedule, &latent, Default::default())
            .unwrap();
    let by_row: std::collections::BTreeMap<usize, f64> = predictions
        .into_iter()
        .filter(|p| p.observation.is_some())
        .map(|p| (p.source_row, p.prediction))
        .collect();
    let sigma_prop = plan
        .model
        .parameters
        .iter()
        .find(|p| p.id.0 == "SIGMA")
        .unwrap()
        .value;
    let phase = 0.61 * subject_index as f64;
    let mut subject = subject.clone();
    let mut index = 0.0;
    for event in &mut subject.events {
        if let EventKind::Observation { value } = &mut event.event {
            let prediction = by_row[&event.source_row];
            *value = prediction * (1.0 + sigma_prop * (2.3 * index + phase).sin());
            index += 1.0;
        }
    }
    subject
}

fn iov_rich_case(subject_count: usize) -> Value {
    let pi = 0.4;
    // Kappa on V alone (decoupled from eta), so its whole posterior precision comes from data —
    // the design property this case needs: genuinely non-degenerate per-occasion information,
    // unlike Stage 2's mostly near-zero-information Ka designs.
    let plan = iv_plan(false, 0.3, pi);
    let rule = &plan.occasion_block.as_ref().unwrap().rule;

    let mut subjects = Vec::new();
    let mut truths: Vec<(String, Vec<f64>)> = Vec::new();
    for i in 0..subject_count {
        let base = renamed(subject_with_occasion_count(8), &format!("rich-{i}"));
        let schedule = build_subject_schedule(rule, &base).unwrap();
        let kappa = true_kappa(pi, schedule.group_count(), i);
        let resimulated = resimulate_known_kappa(&plan, &base, &kappa, i);
        truths.push((resimulated.subject.0.clone(), kappa));
        subjects.push(resimulated);
    }
    let pop = population(subjects);
    let evaluation = evaluate_joint(&plan, &pop);

    // Recovery: PosteriorVariance report against the known truth, per (subject, group).
    let report = compute_occasion_population_diagnostics(
        &plan,
        &pop,
        "iov-rich",
        &evaluation,
        KappaShrinkageCandidate::PosteriorVariance,
        GenericOdeSolverPolicy::default(),
    )
    .unwrap();
    let truths_by_subject: std::collections::BTreeMap<String, Vec<f64>> =
        truths.into_iter().collect();
    let recovery: Vec<Value> = report
        .subjects
        .iter()
        .map(|entry| {
            let truth = truths_by_subject[&entry.subject.0][entry.group];
            let recovered = entry.kappa[0];
            let squared_error = (recovered - truth).powi(2);
            json!({
                "subject": entry.subject.0, "group": entry.group,
                "true_kappa": truth, "recovered_kappa": recovered,
                "squared_error": squared_error,
                "posterior_variance": entry.kappa_posterior_variance[0],
            })
        })
        .collect();

    json!({
        "description": format!(
            "{subject_count} subjects, K=8 IV occasions each, 6 samples/occasion, simulated from \
    known kappa draws (pi={pi}) — checks whether lower reported posterior variance corresponds to \
    smaller actual recovery error, not just internal consistency."
        ),
        "candidates": all_candidates_json(&plan, &pop, &evaluation),
        "recovery": recovery,
    })
}

fn main() {
    let mut mode = String::from("smoke");
    let mut output: Option<PathBuf> = None;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--mode" => mode = args.next().expect("--mode expects smoke|full"),
            "--output" => {
                output = Some(PathBuf::from(args.next().expect("--output expects a path")))
            }
            other => panic!("unknown argument '{other}'"),
        }
    }
    assert!(
        mode == "smoke" || mode == "full",
        "--mode expects smoke|full, got '{mode}'"
    );
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let output = output
        .unwrap_or_else(|| root.join(format!("validation/iov/reports/shrinkage_{mode}.json")));

    let thresholds: Vec<f64> = if mode == "smoke" {
        vec![1e-8, 1e-4, 100.0]
    } else {
        vec![1e-8, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1.0, 100.0]
    };
    let iov_rich_subjects = if mode == "smoke" { 8 } else { 30 };

    let report = json!({
        "issue": 52,
        "stage": 3,
        "description": "Comparison of the five shrinkage/EBE diagnostic candidates \
    (KappaShrinkageCandidate) toward Decision Gate 2. Does not cover the K=181 large-scale cohort — \
    that is a separate later plan step.",
        "mode": mode,
        "designs": {
            "heterogeneous_k": heterogeneous_k_case(),
            "threshold_sweep": threshold_sweep_case(&thresholds),
            "coupled_vs_decoupled": coupled_vs_decoupled_case(),
            "iov_rich": iov_rich_case(iov_rich_subjects),
        },
    });
    std::fs::write(
        &output,
        serde_json::to_string_pretty(&report).unwrap() + "\n",
    )
    .unwrap();
    println!("wrote {}", output.display());
}
