//! The orchestrator end to end on the small space (issue #50): every candidate is in the
//! ledger with every stage recorded, the comparison body is the project's over the fitted
//! candidates, every pair of fitted candidates has a separation, the denominators count what the
//! ledger holds, and the report round-trips, refuses unknown fields and is the shape of its
//! committed example.

mod support;

use std::collections::BTreeMap;

use std::collections::BTreeSet;

use mantra_data::load_event_document;
use mantra_model::RuntimePolicy;
use mantra_screening::{candidate_artifact, screen, Runtime, ScreeningReport, StageStatus};
use serde_json::Value;
use support::*;

fn small_run_uncached() -> ScreeningReport {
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
        .all(|k| k.starts_with("candidates/cand_")));
    screened.report
}

fn small_run() -> ScreeningReport {
    small_run_uncached()
}

/// The example's run: the small request on its disposition axis alone (two candidates), with
/// every stage and arm kind the small run has, so the committed example stays small.
fn example_run() -> ScreeningReport {
    example_run_with(Some(intended_use()))
}

/// The intended use of the example: the typical concentration 12 h after a 100 mg oral dose,
/// two models equivalent for it within 25%.
fn intended_use() -> mantra_screening::IntendedUseDeclaration {
    mantra_screening::IntendedUseDeclaration {
        summary: mantra_screening::IntendedUseSummary::TypicalPrediction,
        time: 12.0,
        dose: 100.0,
        route: mantra_data::DoseAdministration::Extravascular,
        practical_equivalence_ratio: 1.25,
        rationale: "a trough-like concentration a dosing decision would read".into(),
    }
}

fn example_screened(
    intended: Option<mantra_screening::IntendedUseDeclaration>,
) -> mantra_screening::Screened {
    let mut request = small_request();
    request.intended_use = intended;
    request.proposals.residual.truncate(1);
    request.proposals.iiv.truncate(1);
    request.objective.fit.max_iterations = 15;
    request.predictive.in_sample_npde.replicates = 10;
    request.stability.multistart.as_mut().unwrap().starts = 1;
    request.stability.time_window_thinning = Some(mantra_screening::ThinningSpec {
        keep_every: 2,
        seed: 14,
    });
    let bytes = std::fs::read(root().join(BASE_EVENTS)).unwrap();
    let events = load_event_document(&bytes).unwrap().document;
    let (_, population) = base_events();
    screen(
        &base_model_bytes(),
        &events,
        &population,
        &request,
        &RuntimePolicy::default(),
        &Runtime::default(),
    )
    .unwrap()
}

fn example_run_with(intended: Option<mantra_screening::IntendedUseDeclaration>) -> ScreeningReport {
    example_screened(intended).report
}

/// Every key path of a JSON value, array indices collapsed: the shape of a document.
fn key_paths(value: &Value, prefix: String, out: &mut BTreeSet<String>) {
    match value {
        Value::Object(map) => {
            for (k, v) in map {
                let path = format!("{prefix}/{k}");
                out.insert(path.clone());
                key_paths(v, path, out);
            }
        }
        Value::Array(items) => {
            for v in items {
                key_paths(v, format!("{prefix}/[]"), out);
            }
        }
        _ => {}
    }
}

/// The committed example report (`fixtures/screening/simple_small.screening-report.json`) is
/// what the example's run writes: it loads under the report's own type, re-serializes to its own
/// bytes, holds every key the run's report holds and no other (numbers may differ by platform;
/// the shape may not), and an unknown field anywhere it is tested is refused.
#[test]
fn the_committed_example_report_is_the_shape_of_a_run() {
    let report = example_run();
    let path = root().join("fixtures/screening/simple_small.screening-report.json");
    let mut fresh = serde_json::to_vec_pretty(&report).unwrap();
    fresh.push(b'\n');
    if std::env::var_os("MANTRA_WRITE_SCREENING_FIXTURES").is_some() {
        std::fs::write(&path, &fresh).unwrap();
    }
    let committed = std::fs::read(&path).expect(
        "fixtures/screening/simple_small.screening-report.json; write it with \
         MANTRA_WRITE_SCREENING_FIXTURES=1",
    );
    let loaded: ScreeningReport = serde_json::from_slice(&committed).unwrap();
    let mut again = serde_json::to_vec_pretty(&loaded).unwrap();
    again.push(b'\n');
    assert!(
        again == committed,
        "the committed report does not round-trip canonically"
    );
    let (mut a, mut b) = (BTreeSet::new(), BTreeSet::new());
    key_paths(
        &serde_json::from_slice(&fresh).unwrap(),
        String::new(),
        &mut a,
    );
    key_paths(
        &serde_json::from_slice(&committed).unwrap(),
        String::new(),
        &mut b,
    );
    let missing: Vec<_> = a.difference(&b).collect();
    let extra: Vec<_> = b.difference(&a).collect();
    assert!(
        missing.is_empty() && extra.is_empty(),
        "the committed report's shape differs from a run's (regenerate with \
         MANTRA_WRITE_SCREENING_FIXTURES=1): missing {missing:?}, extra {extra:?}"
    );
    let value: Value = serde_json::from_slice(&committed).unwrap();
    for pointer in [
        "",
        "/provenance",
        "/denominators",
        "/ledger/0",
        "/ledger/0/stages/objective",
        "/decisions/main",
        "/separations/0",
        "/universe",
    ] {
        let mut broken = value.clone();
        broken
            .pointer_mut(pointer)
            .unwrap_or_else(|| panic!("{pointer}"))
            .as_object_mut()
            .unwrap()
            .insert("unlisted".into(), serde_json::json!(1));
        let error = serde_json::from_value::<ScreeningReport>(broken).unwrap_err();
        assert!(
            error.to_string().contains("unknown field"),
            "{pointer}: {error}"
        );
    }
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
                .contains(&candidate_artifact(&record.candidate_id, "fit")));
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
    assert_eq!(
        decisions.main.policy.preset,
        Some(mantra_screening::PolicyPreset::V1)
    );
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
    version_two.policy.preset = Some(mantra_screening::PolicyPreset::V2);
    let (v2, v2_arms) =
        mantra_screening::decide_all(&report, &version_two.policy, &version_two.stability);
    assert_eq!(
        v2.main.policy.preset,
        Some(mantra_screening::PolicyPreset::V2)
    );
    assert_eq!(
        v2.main_before_stability.policy.preset,
        Some(mantra_screening::PolicyPreset::V2)
    );
    assert_eq!(v2.main.gates_applied, decisions.main.gates_applied);
    assert_eq!(v2_arms.len(), arms.len());
    assert!(v2_arms
        .iter()
        .all(|a| a.decision.policy.preset == Some(mantra_screening::PolicyPreset::V2)));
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

/// Censored, missing and excluded records through every stage of a screening (issue #50): the
/// basic population with one record of each state, screened on its disposition axis. Each
/// stage counts the states apart: feasibility counts them, every separation sums the observed
/// records and skips the others by state, the in-sample NPDE names the states it has no value
/// for, and the fits are of the data with those records in their own states.
#[test]
fn censored_missing_and_excluded_records_stay_distinct_through_a_screening() {
    let mut value: Value =
        serde_json::from_slice(&std::fs::read(root().join(BASE_EVENTS)).unwrap()).unwrap();
    let records = value["records"].as_array_mut().unwrap();
    let mut changed = BTreeMap::<&str, usize>::new();
    for (subject, state) in [
        ("simple-01", "censored"),
        ("simple-02", "missing"),
        ("simple-03", "excluded"),
    ] {
        let record = records
            .iter_mut()
            .rev()
            .find(|r| r["subject"] == subject && r["kind"] == "observation")
            .unwrap();
        let object = record.as_object_mut().unwrap();
        let observed = object.remove("value").unwrap();
        match state {
            "censored" => {
                object.insert("kind".into(), serde_json::json!("censored_observation"));
                object.insert(
                    "lloq".into(),
                    serde_json::json!(observed.as_f64().unwrap() * 1.5),
                );
            }
            "missing" => {
                object.insert("kind".into(), serde_json::json!("missing_observation"));
            }
            _ => {
                object.insert("kind".into(), serde_json::json!("excluded_observation"));
                object.insert("value".into(), observed);
                object.insert("reason".into(), serde_json::json!("sample handling"));
            }
        }
        *changed.entry(state).or_default() += 1;
    }
    let loaded = load_event_document(&serde_json::to_vec(&value).unwrap()).unwrap();
    let events = loaded.document;
    let population = mantra_data::compile_event_document(&events).unwrap();
    let mut request = small_request();
    request.base.data_binding.event_fingerprint =
        mantra_data::semantic_fingerprint(&events).unwrap();
    request.proposals.residual.truncate(1);
    request.proposals.iiv.truncate(1);
    request.objective.fit.max_iterations = 15;
    request.predictive.in_sample_npde.replicates = 10;
    request.stability.multistart = None;
    let report = screen(
        &base_model_bytes(),
        &events,
        &population,
        &request,
        &RuntimePolicy::default(),
        &Runtime::default(),
    )
    .unwrap()
    .report;
    let observed_total = 64 - 3;
    for record in &report.ledger {
        let counts = &record
            .stages
            .feasibility
            .output
            .as_ref()
            .unwrap()
            .record_counts;
        assert_eq!(
            (
                counts.observed,
                counts.censored,
                counts.missing,
                counts.excluded
            ),
            (observed_total, 1, 1, 1)
        );
        if let Some(output) = record.stages.objective.output.as_ref() {
            let npde = output.predictive.in_sample_npde.output.as_ref().unwrap();
            for state in ["censored", "missing", "excluded"] {
                assert_eq!(
                    npde.records_without_npde_by_state.get(state),
                    Some(&1),
                    "{}: {:?}",
                    record.candidate_id,
                    npde.records_without_npde_by_state
                );
            }
            assert_eq!(
                npde.records_without_npde_by_state.values().sum::<u64>(),
                npde.records_without_npde
            );
        }
    }
    assert!(!report.separations.is_empty());
    for s in &report.separations {
        assert_eq!(s.status, StageStatus::Completed, "{s:?}");
        assert_eq!(s.records_summed, observed_total);
        assert_eq!(s.records_skipped.censored, 1);
        assert_eq!(s.records_skipped.missing, 1);
        assert_eq!(s.records_skipped.excluded, 1);
        assert_eq!(s.records_skipped.aggregate, 0);
    }
    assert_eq!(changed.len(), 3);
}

/// The intended use is reported and read by no decision (issue #50): with and without the
/// declaration the decisions and the ledger are the same, every fitted candidate has its value,
/// the value is the typical subject's prediction at the declared time, and every policy's
/// retained set has its envelope, practically equivalent exactly where its spread is within the
/// declared ratio.
#[test]
fn the_intended_use_is_reported_and_read_by_no_decision() {
    let screened = example_screened(Some(intended_use()));
    let with = screened.report.clone();
    let without = example_run_with(None);
    assert!(without.intended_use.is_none());
    assert_eq!(
        serde_json::to_value(&with.decisions).unwrap(),
        serde_json::to_value(&without.decisions).unwrap()
    );
    assert_eq!(
        serde_json::to_value(&with.ledger).unwrap(),
        serde_json::to_value(&without.ledger).unwrap()
    );
    assert_ne!(with.request_hash, without.request_hash);
    let report = with.intended_use.as_ref().unwrap();
    let fitted: Vec<&str> = with
        .ledger
        .iter()
        .filter(|r| r.fitted())
        .map(|r| r.candidate_id.as_str())
        .collect();
    assert_eq!(
        report.values.keys().map(String::as_str).collect::<Vec<_>>(),
        fitted
    );
    for (id, value) in &report.values {
        let v = value
            .value
            .unwrap_or_else(|| panic!("{id}: {:?}", value.failure));
        assert!(v > 0.0 && v < 10.0, "{id}: {v}");
    }
    // The one-compartment oral candidate's value is its closed form at the fitted fixed
    // effects: D Ka / (V (Ka - k)) (exp(-k t) - exp(-Ka t)), k = CL / V.
    let base = with
        .ledger
        .iter()
        .find(|r| r.axes.values().any(|p| p == "one_compartment"))
        .unwrap();
    let fitted = mantra_model::load_model_package(
        &screened.artifacts[&candidate_artifact(&base.candidate_id, "fitted.model")],
    )
    .unwrap()
    .package;
    let value_of = |id: &str| {
        fitted
            .scientific_model
            .parameters
            .iter()
            .find(|p| p.id.0 == id)
            .unwrap()
            .value
    };
    let (cl, v, ka) = (value_of("CL"), value_of("V"), value_of("Ka"));
    let k = cl / v;
    let t = 12.0;
    let exp = mantra_types::math::exp;
    let closed = 100.0 * ka / (v * (ka - k)) * (exp(-k * t) - exp(-ka * t));
    let reported = report.values[&base.candidate_id].value.unwrap();
    assert!(
        (reported - closed).abs() <= 1e-9 * closed,
        "{reported} vs the closed form {closed}"
    );
    assert_eq!(report.retained.len(), 1 + with.decisions.baselines.len());
    assert_eq!(report.retained[0].policy, with.decisions.main.policy);
    for envelope in &report.retained {
        if let (Some(lo), Some(hi)) = (envelope.minimum, envelope.maximum) {
            assert!(lo <= hi);
            assert_eq!(
                envelope.practically_equivalent,
                envelope.with_value as usize == envelope.retained.len() && hi / lo <= 1.25
            );
        }
    }
}

/// A version 3 screening computes the first-order marginal-law separation of every pair of
/// fitted candidates beside the eta-zero one and declares it; versions 1 and 2 re-decided on its
/// report are their own decisions, and a version 2 run computes no marginal separation at all,
/// so its report is what it was.
#[test]
fn a_version_three_screening_carries_both_separations() {
    let mut request = small_request();
    request.proposals.iiv.truncate(1);
    request.policy.preset = Some(mantra_screening::PolicyPreset::V3);
    request.policy.separation_threshold = 7.68;
    request.objective.fit.max_iterations = 15;
    request.predictive.in_sample_npde.replicates = 5;
    request.stability.multistart = None;
    let bytes = std::fs::read(root().join(BASE_EVENTS)).unwrap();
    let events = load_event_document(&bytes).unwrap().document;
    let (_, population) = base_events();
    let run = |request: &mantra_screening::ScreeningRequest| {
        screen(
            &base_model_bytes(),
            &events,
            &population,
            request,
            &RuntimePolicy::default(),
            &Runtime::default(),
        )
        .unwrap()
        .report
    };
    let report = run(&request);
    let fitted = report.ledger.iter().filter(|r| r.fitted()).count();
    assert_eq!(
        report.population_separations.len(),
        fitted * (fitted - 1) / 2
    );
    assert_eq!(
        report.population_separation.as_ref().unwrap().name,
        mantra_screening::separation::POPULATION_SEPARATION_NAME
    );
    for (p, e) in report
        .population_separations
        .iter()
        .zip(&report.separations)
    {
        assert_eq!((&p.a, &p.b), (&e.a, &e.b));
        assert_eq!(p.status, StageStatus::Completed, "{p:?}");
        assert_eq!(p.records_summed, e.records_summed);
    }
    assert_eq!(
        report.decisions.main.policy.preset,
        Some(mantra_screening::PolicyPreset::V3)
    );
    let mut v2 = request.clone();
    v2.policy.preset = Some(mantra_screening::PolicyPreset::V2);
    v2.policy.separation_threshold = 4.0;
    let (redecided, _) = mantra_screening::decide_all(&report, &v2.policy, &v2.stability);
    let report_v2 = run(&v2);
    assert!(report_v2.population_separations.is_empty());
    assert!(report_v2.population_separation.is_none());
    assert_eq!(
        serde_json::to_value(&redecided.main_before_stability).unwrap(),
        serde_json::to_value(&report_v2.decisions.main_before_stability).unwrap()
    );
}

/// A version 6 screening records every fitted candidate's parameter intervals in its uncertainty
/// summary, from the candidate's own uncertainty report; a version 5 screening records none, so
/// its report is what it was, and version 5 re-decided on the version 6 report is its own
/// decision.
#[test]
fn a_version_six_screening_records_parameter_intervals() {
    let mut request = small_request();
    request.proposals.iiv.truncate(1);
    request.policy.preset = Some(mantra_screening::PolicyPreset::V6);
    request.policy.separation_threshold = 7.68;
    request.policy.stability_arm_rule = Some(mantra_screening::StabilityArmRule::ContradictionOnly);
    request.policy.nested_extension_band = Some(1.0);
    request.policy.extension_equivalence = Some(mantra_screening::ExtensionEquivalence {
        coefficient_margin: 0.2,
        standard_deviation_margin: 0.2,
    });
    request.objective.fit.max_iterations = 15;
    request.predictive.in_sample_npde.replicates = 5;
    request.stability.multistart = None;
    let bytes = std::fs::read(root().join(BASE_EVENTS)).unwrap();
    let events = load_event_document(&bytes).unwrap().document;
    let (_, population) = base_events();
    let run = |request: &mantra_screening::ScreeningRequest| {
        screen(
            &base_model_bytes(),
            &events,
            &population,
            request,
            &RuntimePolicy::default(),
            &Runtime::default(),
        )
        .unwrap()
    };
    let six = run(&request);
    let summaries: Vec<_> = six
        .report
        .ledger
        .iter()
        .filter_map(|r| {
            r.stages
                .objective
                .output
                .as_ref()
                .and_then(|o| o.uncertainty.output.as_ref())
        })
        .collect();
    assert!(!summaries.is_empty());
    for summary in &summaries {
        assert!(!summary.parameters.is_empty());
        assert!(summary.parameters.iter().any(|p| p.parameter == "CL"
            && p.kind == mantra_screening::stages::objective::ParameterIntervalKind::Other
            && p.estimate.is_some_and(|e| e > 0.0)));
        assert!(summary.parameters.iter().any(|p| p.kind
            == mantra_screening::stages::objective::ParameterIntervalKind::RandomEffectVariance));
    }
    let mut five = request.clone();
    five.policy.preset = Some(mantra_screening::PolicyPreset::V5);
    five.policy.extension_equivalence = None;
    let (redecided, _) = mantra_screening::decide_all(&six.report, &five.policy, &five.stability);
    let report_five = run(&five).report;
    for record in &report_five.ledger {
        if let Some(u) = record
            .stages
            .objective
            .output
            .as_ref()
            .and_then(|o| o.uncertainty.output.as_ref())
        {
            assert!(u.parameters.is_empty());
        }
    }
    assert_eq!(
        serde_json::to_value(&redecided.main_before_stability).unwrap(),
        serde_json::to_value(&report_five.decisions.main_before_stability).unwrap()
    );
}
