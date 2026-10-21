//! The orchestrator end to end on the small space (issue #50): every candidate is in the
//! ledger with every stage recorded, the comparison body is the project's over the fitted
//! candidates, every pair of fitted candidates has a separation, the denominators count what the
//! ledger holds, and the report round-trips.

mod support;

use std::collections::BTreeMap;

use std::collections::BTreeSet;

use mantra_data::load_event_document;
use mantra_model::RuntimePolicy;
use mantra_screening::{screen, Runtime, ScreeningReport, StageStatus};
use serde_json::Value;
use support::*;

fn small_run() -> ScreeningReport {
    let mut request = small_request();
    request.objective.fit.max_iterations = 15;
    request.predictive.in_sample_npde.replicates = 20;
    request.stability.multistart.as_mut().unwrap().starts = 1;
    request.stability.time_window_thinning = Some(mantra_screening::ThinningSpec {
        keep_every: 2,
        seed: 14,
    });
    let bytes = std::fs::read(root().join(BASE_EVENTS)).unwrap();
    let events = load_event_document(&bytes).unwrap().document;
    let (_, population) = base_events();
    let policy = RuntimePolicy {
        num_threads: Some(2),
        ..RuntimePolicy::default()
    };
    let started = std::time::Instant::now();
    let screened = screen(
        &base_model_bytes(),
        &events,
        &population,
        &request,
        &policy,
        &Runtime::default(),
    )
    .unwrap();
    eprintln!("screen took {:.1} s", started.elapsed().as_secs_f64());
    assert!(screened
        .artifacts
        .keys()
        .all(|k| k.starts_with("candidates/cand:")));
    screened.report
}

#[test]
fn the_small_space_is_screened_end_to_end() {
    let report = small_run();
    assert_eq!(report.ledger.len(), 8);
    assert_eq!(report.denominators.planned, 8);
    assert_eq!(report.denominators.compiled, 8);
    assert_eq!(report.denominators.feasible, 8);
    let fitted: Vec<&str> = report
        .ledger
        .iter()
        .filter(|r| r.fitted())
        .map(|r| r.candidate_id.as_str())
        .collect();
    assert_eq!(fitted.len() as u64, report.denominators.fitted);
    assert!(
        fitted.len() >= 6,
        "fewer than six of eight candidates fitted: {:#?}",
        report.failures
    );
    for record in &report.ledger {
        assert_eq!(record.stages.feasibility.status, StageStatus::Completed);
        assert_eq!(
            record.stages.local_geometry.status,
            StageStatus::Completed,
            "{}: {:?}",
            record.candidate_id,
            record.stages.local_geometry.failure
        );
        let local = record.stages.local_geometry.output.as_ref().unwrap();
        assert_eq!(local.information.level, "individual");
        assert_eq!(record.stages.population_geometry.len(), 1);
        if record.fitted() {
            let geometry = &record.stages.population_geometry[0];
            assert_eq!(
                geometry.status,
                StageStatus::Completed,
                "{}: {:?}",
                record.candidate_id,
                geometry.failure
            );
            assert!(geometry
                .output
                .as_ref()
                .unwrap()
                .identifiability_state
                .is_some());
            let objective = record.stages.objective.output.as_ref().unwrap();
            assert_eq!(objective.comparison_result.attempt_id, record.candidate_id);
            let held = &objective.predictive.held_out_leave_subjects_out;
            assert_eq!(held.output.as_ref().unwrap().folds.len(), 4);
            assert_eq!(
                held.output.as_ref().unwrap().protocol,
                "held_out_leave_subjects_out"
            );
            assert_eq!(
                objective
                    .predictive
                    .in_sample_npde
                    .output
                    .as_ref()
                    .unwrap()
                    .protocol,
                "in_sample_npde"
            );
            assert!(record
                .artifacts
                .contains(&format!("candidates/{}.fit.json", record.candidate_id)));
        }
    }
    // The comparison: the base candidate is the reference, every compiled candidate is listed.
    let comparison = report
        .comparison
        .as_ref()
        .expect("the base reference fitted");
    let base = report.universe.base_node().unwrap();
    assert_eq!(comparison.reference, base.candidate_id);
    assert_eq!(comparison.candidates.len(), 8);
    assert_eq!(comparison.counts.compared, fitted.len() as u64);
    assert_eq!(
        report.provenance.reference.as_deref(),
        Some(base.candidate_id.as_str())
    );
    // Every pair of fitted candidates has a separation, each under both laws.
    let n = fitted.len();
    assert_eq!(report.separations.len(), n * (n - 1) / 2);
    let pairs: BTreeSet<(String, String)> = report
        .separations
        .iter()
        .map(|s| (s.a.clone(), s.b.clone()))
        .collect();
    assert_eq!(pairs.len(), report.separations.len());
    for s in &report.separations {
        assert_eq!(s.status, StageStatus::Completed, "{s:?}");
        assert!(s.minimum.unwrap() >= 0.0);
        assert!(s.records_summed > 0);
        assert_eq!(
            s.records_skipped.censored, 0,
            "the basic population has no censored record"
        );
    }
    assert!(!report.separation.is_a_distance);
    // Decisions: the main policy and its two baselines, every candidate classified.
    let decisions = &report.decisions;
    assert_eq!(decisions.main.policy.id, "population_screening_policy");
    assert_eq!(decisions.main.policy.version, 1);
    assert_eq!(decisions.baselines.len(), 2);
    assert_eq!(decisions.baselines[0].policy.id, "objective_only");
    assert_eq!(
        decisions.baselines[1].policy.id,
        "condition_eigenvalue_only"
    );
    assert_eq!(decisions.main.classification.len(), report.ledger.len());
    assert_eq!(decisions.ledger.candidates.len(), report.ledger.len());
    assert_eq!(decisions.ledger.reference, report.provenance.reference);
    assert_eq!(decisions.main.thresholds.objective_margin, Some(3.84));
    assert_eq!(decisions.main.thresholds.separation_threshold, Some(4.0));
    assert!(decisions.baselines[0].separations_used.is_empty());
    assert!(!decisions.main.rationale.is_empty());
    // Recomputable from the frozen ledger alone: the pre-stability decision from the ledger,
    // and the whole set from the report.
    let again = mantra_screening::decide(&decisions.ledger, &small_request().policy);
    assert_eq!(again, decisions.main_before_stability);
    let mut request = small_request();
    request.stability.multistart.as_mut().unwrap().starts = 1;
    request.stability.time_window_thinning = Some(mantra_screening::ThinningSpec {
        keep_every: 2,
        seed: 14,
    });
    let (recomputed, arms) =
        mantra_screening::decide_all(&report, &request.policy, &request.stability);
    assert_eq!(&recomputed, decisions);
    assert_eq!(arms, report.stability);
    // Version 2 is decided from the same report, named on the main decision, on the
    // pre-stability one and on every arm, with the same gates, and the frozen ledger carries
    // the nesting the catalog declares (the one-compartment base nests in the two-compartment
    // proposal on the disposition axis).
    let mut version_two = small_request();
    version_two.policy.version = 2;
    let (v2, v2_arms) =
        mantra_screening::decide_all(&report, &version_two.policy, &version_two.stability);
    assert_eq!(v2.main.policy.version, 2);
    assert_eq!(v2.main_before_stability.policy.version, 2);
    assert_eq!(v2.main.gates_applied, decisions.main.gates_applied);
    assert_eq!(v2_arms.len(), arms.len());
    assert!(v2_arms.iter().all(|a| a.decision.policy.version == 2));
    assert_eq!(v2.ledger.candidates, decisions.ledger.candidates);
    assert_eq!(v2.baselines, decisions.baselines);
    assert!(
        !v2.ledger.nestings.is_empty(),
        "the small space nests on the disposition axis"
    );
    let base_id = &report
        .universe
        .node_for_tuple(&BTreeMap::new())
        .expect("the base tuple")
        .candidate_id;
    let supersets = &v2.ledger.nestings[base_id];
    assert!(
        supersets.iter().all(|s| s != base_id),
        "nothing nests in itself"
    );
    assert!(!supersets.is_empty(), "the base nests in its extensions");
    for s in supersets {
        assert!(
            !v2.ledger.nested(s, base_id),
            "the relation is antisymmetric"
        );
    }
    // The arms: one multistart start, four folds, two residual strata, six proposals left out,
    // one thinning; each decided on its own ledger, every candidate of the arm classified.
    assert_eq!(
        report.stability.len(),
        1 + 4 + 2 + 6 + 1,
        "{:?}",
        report
            .stability
            .iter()
            .map(|a| &a.label)
            .collect::<Vec<_>>()
    );
    for arm in &report.stability {
        assert_eq!(
            arm.decision.classification.len() as u64,
            arm.candidates_in_arm
        );
        assert_eq!(arm.decision.policy.id, "population_screening_policy");
        // An arm's refit flag is the helper's answer for the refits it reads; an arm that reads
        // none is counted on the leader alone.
        let expected = match &arm.declared {
            mantra_screening::ArmDeclaration::SubjectFold { fold, .. } => {
                mantra_screening::fold_refits_converged(&report, *fold)
            }
            mantra_screening::ArmDeclaration::TimeWindowThinning { .. } => {
                mantra_screening::thinning_refits_converged(&report)
            }
            _ => true,
        };
        assert_eq!(arm.refits_converged_in_arm, expected, "{}", arm.label);
    }
    let strata: Vec<&str> = report
        .stability
        .iter()
        .filter(|a| {
            matches!(
                a.declared,
                mantra_screening::ArmDeclaration::ResidualStratum { .. }
            )
        })
        .map(|a| a.label.as_str())
        .collect();
    assert_eq!(
        strata,
        vec!["residual stratum combined", "residual stratum proportional"]
    );
    for record in report.ledger.iter().filter(|r| r.fitted()) {
        let stability = record
            .stages
            .stability
            .output
            .as_ref()
            .expect("fitted candidates refit");
        assert_eq!(stability.multistart.as_ref().unwrap().starts.len(), 1);
        let thinning = stability.thinning.as_ref().unwrap();
        assert!(thinning.kept_observation_records > 0 && thinning.dropped_observation_records > 0);
        assert_eq!(
            thinning.kept_observation_records + thinning.dropped_observation_records,
            64
        );
    }
    eprintln!("main outcome: {:?}", decisions.main.outcome);
    // Round trip.
    let value: Value = serde_json::to_value(&report).unwrap();
    let back: ScreeningReport = serde_json::from_value(value.clone()).unwrap();
    assert_eq!(serde_json::to_value(&back).unwrap(), value);
    assert!(value["universe"]["nodes"][0].get("bytes").is_none());
}
