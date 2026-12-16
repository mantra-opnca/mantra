//! The decision policies on hand-built ledgers (issue #50): the decision is a function of the
//! frozen ledger and the thresholds alone (the candidates' insertion order moves nothing), every
//! indeterminacy reason is reachable by name, a predeclared equivalence class is one unit, and
//! the baselines decide differently from the main policy where they should.

mod support;

use std::collections::BTreeMap;

use mantra_fit::metric_spectrum::MetricOutcome;
use mantra_identifiability::IdentifiabilityState;
use mantra_screening::separation::{PairSeparation, SkippedRecords};
use mantra_screening::stages::stability::{summarize, StabilityArm};
use mantra_screening::{
    any_transition, apply_stability, arm_is_counted, arms_with_unconverged_refits,
    arms_without_leader, decide, decide_condition_eigenvalue_only, decide_objective_only,
    multistart_arm_value, ArmDeclaration, CandidateEvidence, Classification, DecisionOutcome,
    IndeterminacyReason, Ledger, NestedRole, PolicyGate, StageStatus, StartOutcome,
    UncertaintyDisqualifier,
};
use support::*;

fn good(objective: f64) -> CandidateEvidence {
    CandidateEvidence {
        compiles: true,
        feasible: true,
        fitted: true,
        converged: true,
        stopped_at_noise_floor: false,
        flagged_audit_blocks: 0,
        stopped_short_blocks: 0,
        uncertainty_reported: true,
        uncertainty_qualified: true,
        uncertainty_disqualifiers: Vec::new(),
        metric_outcome: Some(MetricOutcome::PositiveDefinite),
        identifiability_state: Some(IdentifiabilityState::LocallyIdentifiedAtTestedPoints),
        objective: Some(objective),
        ranking_mismatches: Vec::new(),
        compared: true,
        equivalence_class: None,
        parameters: Vec::new(),
    }
}

fn separated(a: &str, b: &str, value: f64) -> (String, PairSeparation) {
    let (x, y) = if a <= b { (a, b) } else { (b, a) };
    (
        format!("{x}|{y}"),
        PairSeparation {
            a: x.into(),
            b: y.into(),
            status: StageStatus::Completed,
            reason: None,
            under_law_of_a: Some(value),
            under_law_of_b: Some(value + 1.0),
            minimum: Some(value),
            records_summed: 10,
            records_skipped: SkippedRecords::default(),
        },
    )
}

fn ledger(
    candidates: Vec<(&str, CandidateEvidence)>,
    separations: Vec<(String, PairSeparation)>,
) -> Ledger {
    Ledger {
        reference: Some("cand:a".into()),
        candidates: candidates
            .into_iter()
            .map(|(id, e)| (id.to_string(), e))
            .collect(),
        separations: separations.into_iter().collect(),
        nestings: BTreeMap::new(),
        population_separations: BTreeMap::new(),
    }
}

fn policy() -> mantra_screening::PolicySpec {
    let mut policy = small_request().policy;
    policy.objective_margin = 2.0;
    policy.separation_threshold = 5.0;
    policy
}

#[test]
fn a_clear_leader_is_preferred_and_the_decision_does_not_depend_on_insertion_order() {
    let candidates = vec![
        ("cand:a", good(100.0)),
        ("cand:b", good(110.0)),
        ("cand:c", good(130.0)),
    ];
    let separations = vec![
        separated("cand:a", "cand:b", 20.0),
        separated("cand:a", "cand:c", 40.0),
        separated("cand:b", "cand:c", 9.0),
    ];
    let decision = decide(&ledger(candidates.clone(), separations.clone()), &policy());
    assert_eq!(
        decision.outcome,
        DecisionOutcome::Preferred {
            candidates: vec!["cand:a".into()],
            class: None
        }
    );
    assert_eq!(decision.classification["cand:a"], Classification::Preferred);
    assert_eq!(
        decision.classification["cand:b"],
        Classification::NotRetained
    );
    assert_eq!(decision.margins.len(), 2);
    assert!(decision.margins.iter().all(|m| m.ahead));
    assert!(decision.separations_used.iter().all(|s| s.above_threshold));
    assert!(decision.reasons.is_empty());
    // Twenty insertion orders, one decision.
    let mut order: Vec<usize> = (0..candidates.len()).collect();
    for round in 0..20u64 {
        // A fixed permutation per round, so the test itself is deterministic.
        order.rotate_left((round % 3) as usize);
        if round % 2 == 1 {
            order.swap(0, 1);
        }
        let shuffled: Vec<(&str, CandidateEvidence)> =
            order.iter().map(|&i| candidates[i].clone()).collect();
        let mut seps = separations.clone();
        seps.reverse();
        let again = decide(&ledger(shuffled, seps), &policy());
        assert_eq!(again, decision, "round {round}");
    }
}

#[test]
fn an_alternative_within_the_margin_or_the_separation_threshold_is_plausible() {
    // Within the margin, separated.
    let decision = decide(
        &ledger(
            vec![("cand:a", good(100.0)), ("cand:b", good(101.0))],
            vec![separated("cand:a", "cand:b", 20.0)],
        ),
        &policy(),
    );
    assert_eq!(
        decision.outcome,
        DecisionOutcome::PlausibleAlternatives {
            leader: Some("cand:a".into()),
            alternatives: vec!["cand:b".into()]
        }
    );
    assert_eq!(
        decision.classification["cand:b"],
        Classification::PlausibleAlternative
    );
    assert!(decision.reasons.is_empty());
    // Ahead by the margin, not separated: the data do not tell the laws apart.
    let decision = decide(
        &ledger(
            vec![("cand:a", good(100.0)), ("cand:b", good(110.0))],
            vec![separated("cand:a", "cand:b", 1.0)],
        ),
        &policy(),
    );
    assert!(matches!(
        decision.outcome,
        DecisionOutcome::PlausibleAlternatives { .. }
    ));
    assert!(!decision.separations_used[0].above_threshold);
    // The objective-only baseline prefers it regardless.
    let baseline = decide_objective_only(
        &ledger(
            vec![("cand:a", good(100.0)), ("cand:b", good(110.0))],
            vec![separated("cand:a", "cand:b", 1.0)],
        ),
        &policy(),
    );
    assert!(matches!(
        baseline.outcome,
        DecisionOutcome::Preferred { .. }
    ));
    assert!(baseline.separations_used.is_empty());
    assert!(!baseline
        .gates_applied
        .contains(&PolicyGate::ExpectedInformationFullRank));
}

#[test]
fn every_indeterminacy_reason_is_reachable_by_name() {
    let p = policy();
    // Nothing passes the gates.
    let mut failed = good(100.0);
    failed.fitted = false;
    failed.objective = None;
    let decision = decide(&ledger(vec![("cand:a", failed.clone())], vec![]), &p);
    assert_eq!(
        decision.reasons,
        vec![IndeterminacyReason::NoCandidatePassedGates]
    );
    assert_eq!(
        decision.classification["cand:a"],
        Classification::NotEvaluated
    );

    // A rank-deficient competitor within the margin.
    let mut deficient = good(100.5);
    deficient.identifiability_state = Some(IdentifiabilityState::LocallyUnidentifiableUnderDesign);
    let decision = decide(
        &ledger(
            vec![("cand:a", good(100.0)), ("cand:b", deficient.clone())],
            vec![separated("cand:a", "cand:b", 20.0)],
        ),
        &p,
    );
    assert_eq!(
        decision.reasons,
        vec![IndeterminacyReason::RankDeficientInformation]
    );
    assert!(matches!(
        decision.outcome,
        DecisionOutcome::GeometricallyIndeterminate { .. }
    ));
    assert_eq!(
        decision.classification["cand:b"],
        Classification::Gated {
            failed_gates: vec![PolicyGate::ExpectedInformationFullRank]
        }
    );
    // The same competitor behind by the margin does not block.
    deficient.objective = Some(130.0);
    let decision = decide(
        &ledger(
            vec![("cand:a", good(100.0)), ("cand:b", deficient)],
            vec![separated("cand:a", "cand:b", 20.0)],
        ),
        &p,
    );
    assert!(decision.reasons.is_empty());
    assert!(matches!(
        decision.outcome,
        DecisionOutcome::Preferred { .. }
    ));

    // Unqualified uncertainty, a non-converged fit, an incommensurate candidate: each within
    // the margin, each its own reason.
    let mut unqualified = good(100.5);
    unqualified.uncertainty_qualified = false;
    unqualified.metric_outcome = Some(MetricOutcome::RegularizedRankDeficient);
    let mut unconverged = good(100.5);
    unconverged.converged = false;
    let mut flagged = good(100.5);
    flagged.flagged_audit_blocks = 1;
    let mut incommensurate = good(100.5);
    incommensurate.ranking_mismatches = vec!["data cut".into()];
    for (candidate, reason) in [
        (unqualified, IndeterminacyReason::UncertaintyUnqualified),
        (unconverged, IndeterminacyReason::FitNotConverged),
        (flagged, IndeterminacyReason::FitNotConverged),
        (incommensurate, IndeterminacyReason::NoCommensuratePair),
    ] {
        let decision = decide(
            &ledger(
                vec![("cand:a", good(100.0)), ("cand:b", candidate)],
                vec![separated("cand:a", "cand:b", 20.0)],
            ),
            &p,
        );
        assert_eq!(decision.reasons, vec![reason], "{:?}", decision.rationale);
    }

    // A separation that could not be computed.
    let (key, mut unsupported) = separated("cand:a", "cand:b", 20.0);
    unsupported.status = StageStatus::Unsupported;
    unsupported.reason = Some("observation_law_not_normal_family".into());
    unsupported.minimum = None;
    let decision = decide(
        &ledger(
            vec![("cand:a", good(100.0)), ("cand:b", good(110.0))],
            vec![(key, unsupported)],
        ),
        &p,
    );
    assert_eq!(
        decision.reasons,
        vec![IndeterminacyReason::SeparationUnsupported]
    );

    // Neither ahead nor separated anywhere.
    let decision = decide(
        &ledger(
            vec![("cand:a", good(100.0)), ("cand:b", good(100.5))],
            vec![separated("cand:a", "cand:b", 0.5)],
        ),
        &p,
    );
    assert_eq!(
        decision.reasons,
        vec![IndeterminacyReason::SeparationBelowThresholdEverywhere]
    );
    if let DecisionOutcome::GeometricallyIndeterminate { retained } = &decision.outcome {
        assert_eq!(retained, &vec!["cand:a".to_string(), "cand:b".to_string()]);
    } else {
        panic!("{:?}", decision.outcome);
    }
}

#[test]
fn an_equivalence_class_is_one_unit() {
    let mut p = policy();
    p.equivalence_classes = vec![];
    let mut a = good(100.0);
    a.equivalence_class = Some("flat".into());
    let mut b = good(100.5);
    b.equivalence_class = Some("flat".into());
    let decision = decide(
        &ledger(
            vec![("cand:a", a), ("cand:b", b), ("cand:c", good(120.0))],
            vec![
                separated("cand:a", "cand:b", 0.1),
                separated("cand:a", "cand:c", 30.0),
                separated("cand:b", "cand:c", 25.0),
            ],
        ),
        &p,
    );
    assert_eq!(
        decision.outcome,
        DecisionOutcome::Preferred {
            candidates: vec!["cand:a".into(), "cand:b".into()],
            class: Some("flat".into())
        }
    );
    assert_eq!(decision.classification["cand:b"], Classification::Preferred);
    assert_eq!(decision.units.len(), 2);
    let class = decision.units.iter().find(|u| u.is_class).unwrap();
    assert_eq!(class.objective, Some(100.0));
    // The separation of the class from the outsider is the minimum over its members.
    assert_eq!(decision.separations_used[0].minimum, Some(25.0));
}

#[test]
fn the_rank_baseline_prefers_a_unique_pass_and_is_indeterminate_without_one() {
    let p = policy();
    let mut deficient = good(90.0);
    deficient.identifiability_state = Some(IdentifiabilityState::WeaklyInformedUnderDesign);
    let decision = decide_condition_eigenvalue_only(
        &ledger(
            vec![("cand:a", good(100.0)), ("cand:b", deficient.clone())],
            vec![],
        ),
        &p,
    );
    assert_eq!(
        decision.outcome,
        DecisionOutcome::Preferred {
            candidates: vec!["cand:a".into()],
            class: None
        }
    );
    let decision = decide_condition_eigenvalue_only(
        &ledger(
            vec![("cand:a", good(100.0)), ("cand:b", good(90.0))],
            vec![],
        ),
        &p,
    );
    assert_eq!(
        decision.outcome,
        DecisionOutcome::PlausibleAlternatives {
            leader: None,
            alternatives: vec!["cand:a".into(), "cand:b".into()]
        }
    );
    assert_eq!(
        decision.reasons,
        vec![IndeterminacyReason::NoUniqueRankPass]
    );
    let decision =
        decide_condition_eigenvalue_only(&ledger(vec![("cand:b", deficient)], vec![]), &p);
    assert_eq!(
        decision.reasons,
        vec![IndeterminacyReason::RankDeficientInformation]
    );
    let _: BTreeMap<String, Classification> = decision.classification;
}

#[test]
fn a_preference_an_arm_moves_becomes_indeterminate_with_the_arm_named() {
    let main = decide(
        &ledger(
            vec![("cand:a", good(100.0)), ("cand:b", good(110.0))],
            vec![separated("cand:a", "cand:b", 20.0)],
        ),
        &policy(),
    );
    assert!(matches!(main.outcome, DecisionOutcome::Preferred { .. }));
    // An arm in which the order flips.
    let flipped = decide(
        &ledger(
            vec![("cand:a", good(110.0)), ("cand:b", good(100.0))],
            vec![separated("cand:a", "cand:b", 20.0)],
        ),
        &policy(),
    );
    let arm = |label: &str, decision: &mantra_screening::PolicyDecision| StabilityArm {
        label: label.into(),
        declared: ArmDeclaration::Multistart {
            start: 0,
            seed: 1,
            chart_radius: 0.3,
        },
        candidates_in_arm: 2,
        decision: decision.clone(),
        summary: summarize(decision),
        transitions: Vec::new(),
        leader_changed: summarize(decision).leader != summarize(&main).leader,
        retained_set_changed: false,
        leader_in_arm: true,
        refits_converged_in_arm: true,
        objective_margin: None,
    };
    let stable = apply_stability(main.clone(), &[arm("same", &main)], None);
    assert_eq!(stable.outcome, main.outcome);
    assert!(stable
        .rationale
        .last()
        .unwrap()
        .starts_with("stable across 1 arm"));
    let moved = apply_stability(
        main.clone(),
        &[arm("same", &main), arm("flip", &flipped)],
        None,
    );
    assert!(matches!(
        moved.outcome,
        DecisionOutcome::GeometricallyIndeterminate { .. }
    ));
    assert_eq!(
        moved.reasons,
        vec![IndeterminacyReason::StabilityTransition]
    );
    assert!(moved
        .rationale
        .iter()
        .any(|r| r.contains("flip") && !r.contains("same")));
    assert_eq!(
        moved.classification["cand:a"],
        Classification::PlausibleAlternative
    );
    // An outcome short of preferred is kept, with the moving arm named.
    let plausible = decide(
        &ledger(
            vec![("cand:a", good(100.0)), ("cand:b", good(101.0))],
            vec![separated("cand:a", "cand:b", 20.0)],
        ),
        &policy(),
    );
    let kept = apply_stability(plausible.clone(), &[arm("flip", &flipped)], None);
    assert_eq!(kept.outcome, plausible.outcome);
    assert!(kept.rationale.last().unwrap().contains("flip"));
    // An arm the leading unit is absent from (its proposal left out) prefers whoever is left; it
    // is reported, never a transition.
    let without_leader = decide(
        &ledger(vec![("cand:b", good(110.0))], Vec::new()),
        &policy(),
    );
    let mut absent = arm("without leader", &without_leader);
    assert!(absent.leader_changed);
    absent.leader_in_arm = false;
    let reported = apply_stability(main.clone(), &[arm("same", &main), absent.clone()], None);
    assert_eq!(reported.outcome, main.outcome);
    assert!(reported.reasons.is_empty());
    assert!(reported
        .rationale
        .iter()
        .any(|r| r.starts_with("1 arm(s) omit the leading unit") && r.contains("without leader")));
    assert!(reported
        .rationale
        .last()
        .unwrap()
        .starts_with("stable across 1 arm(s): same"));
    assert_eq!(
        arms_without_leader(&[absent.clone()]),
        vec!["without leader"]
    );
    // The same arm with the leader present is the transition it looks like.
    absent.leader_in_arm = true;
    let moved = apply_stability(main.clone(), &[absent], None);
    assert!(matches!(
        moved.outcome,
        DecisionOutcome::GeometricallyIndeterminate { .. }
    ));
}

#[test]
fn a_subject_fold_arm_with_an_unconverged_refit_is_reported_not_counted() {
    let main = decide(
        &ledger(
            vec![("cand:a", good(100.0)), ("cand:b", good(110.0))],
            vec![separated("cand:a", "cand:b", 20.0)],
        ),
        &policy(),
    );
    assert!(matches!(main.outcome, DecisionOutcome::Preferred { .. }));
    // A fold arm in which the extension's training refit did not converge within the margin of
    // the leader: the arm reads a gated candidate within the margin, so its outcome is
    // indeterminate where the main decision was preferred.
    let mut unconverged = good(101.0);
    unconverged.converged = false;
    let fold = decide(
        &ledger(
            vec![("cand:a", good(100.0)), ("cand:b", unconverged)],
            vec![separated("cand:a", "cand:b", 20.0)],
        ),
        &policy(),
    );
    let arm =
        |label: &str, decision: &mantra_screening::PolicyDecision, refits: bool| StabilityArm {
            label: label.into(),
            declared: ArmDeclaration::SubjectFold {
                fold: 0,
                held_out_subjects: Vec::new(),
            },
            candidates_in_arm: 2,
            decision: decision.clone(),
            summary: summarize(decision),
            transitions: Vec::new(),
            leader_changed: summarize(decision).leader != summarize(&main).leader,
            retained_set_changed: false,
            leader_in_arm: true,
            refits_converged_in_arm: refits,
            objective_margin: None,
        };
    // With every refit converged the same arm is the transition it looks like.
    let counted = arm("subject fold 0", &fold, true);
    assert!(arm_is_counted(&counted));
    assert_eq!(
        any_transition(std::slice::from_ref(&counted), &main, None),
        vec!["subject fold 0"]
    );
    let moved = apply_stability(main.clone(), &[counted], None);
    assert!(matches!(
        moved.outcome,
        DecisionOutcome::GeometricallyIndeterminate { .. }
    ));
    assert_eq!(
        moved.reasons,
        vec![IndeterminacyReason::StabilityTransition]
    );
    // With a refit that did not converge the arm is reported, not counted.
    let reported_arm = arm("subject fold 0", &fold, false);
    assert!(!arm_is_counted(&reported_arm));
    assert!(any_transition(std::slice::from_ref(&reported_arm), &main, None).is_empty());
    assert_eq!(
        arms_with_unconverged_refits(std::slice::from_ref(&reported_arm)),
        vec!["subject fold 0"]
    );
    let kept = apply_stability(
        main.clone(),
        &[arm("same", &main, true), reported_arm.clone()],
        None,
    );
    assert_eq!(kept.outcome, main.outcome);
    assert!(kept.reasons.is_empty());
    assert!(kept.rationale.iter().any(|r| {
        r.starts_with("1 arm(s) have a refit that did not converge and are reported, not counted")
            && r.contains("subject fold 0")
    }));
    assert_eq!(
        kept.rationale.last().unwrap(),
        "stable across 1 arm(s): same"
    );
    // An arm that fails both tests is one reported arm, not two: the counted denominator is the
    // other arm alone.
    let mut both = reported_arm;
    both.leader_in_arm = false;
    let kept = apply_stability(main.clone(), &[arm("same", &main, true), both], None);
    assert_eq!(
        kept.rationale.last().unwrap(),
        "stable across 1 arm(s): same"
    );
    assert!(kept
        .rationale
        .iter()
        .any(|r| r.starts_with("1 arm(s) omit the leading unit")));
    assert!(kept
        .rationale
        .iter()
        .any(|r| r.starts_with("1 arm(s) have a refit that did not converge")));
}

#[test]
fn a_multistart_arm_replaces_a_fit_only_by_a_start_that_converged() {
    let start = |converged: Option<bool>, objective: Option<f64>| StartOutcome {
        start: 0,
        start_coordinates: BTreeMap::new(),
        converged,
        objective,
        failure: None,
    };
    // Converged elsewhere: the arm takes the start's value, converged.
    assert_eq!(
        multistart_arm_value(Some(100.0), true, Some(&start(Some(true), Some(97.0)))),
        (Some(97.0), true)
    );
    // Not converged within the budget: the main fit's values stay, whatever the start reached.
    assert_eq!(
        multistart_arm_value(Some(100.0), true, Some(&start(Some(false), Some(130.0)))),
        (Some(100.0), true)
    );
    assert_eq!(
        multistart_arm_value(Some(100.0), true, Some(&start(None, Some(130.0)))),
        (Some(100.0), true)
    );
    // Failed or not run: the same.
    assert_eq!(
        multistart_arm_value(Some(100.0), false, Some(&start(None, None))),
        (Some(100.0), false)
    );
    assert_eq!(
        multistart_arm_value(Some(100.0), true, None),
        (Some(100.0), true)
    );
}

fn version_two() -> mantra_screening::PolicySpec {
    let mut policy = policy();
    policy.preset = Some(mantra_screening::PolicyPreset::V2);
    policy
}

fn nested(ledger: &mut Ledger, inner: &str, outers: &[&str]) {
    ledger.nestings.insert(
        inner.to_string(),
        outers.iter().map(|o| o.to_string()).collect(),
    );
}

fn reasons_of(decision: &mantra_screening::PolicyDecision) -> Vec<IndeterminacyReason> {
    decision.reasons.clone()
}

#[test]
fn version_two_prefers_a_class_only_where_every_member_passes() {
    let in_class = |objective: f64| CandidateEvidence {
        equivalence_class: Some("flat".into()),
        ..good(objective)
    };
    let mut gated = in_class(100.5);
    gated.identifiability_state = Some(IdentifiabilityState::LocallyUnidentifiableUnderDesign);
    let separations = vec![separated("a", "c", 25.0), separated("b", "c", 25.0)];
    let ledger_with = |b: CandidateEvidence| {
        ledger(
            vec![("a", in_class(100.0)), ("b", b), ("c", good(120.0))],
            separations.clone(),
        )
    };

    // Version 1 prefers the class on its one passing member; version 2 does not decide, with
    // the gate's own reason, and names the member.
    let one_member = ledger_with(gated.clone());
    let v1 = decide(&one_member, &policy());
    assert_eq!(v1.policy.preset, Some(mantra_screening::PolicyPreset::V1));
    assert_eq!(
        v1.outcome,
        DecisionOutcome::Preferred {
            candidates: vec!["a".into()],
            class: Some("flat".into()),
        }
    );
    let v2 = decide(&one_member, &version_two());
    assert_eq!(v2.policy.preset, Some(mantra_screening::PolicyPreset::V2));
    assert_eq!(
        reasons_of(&v2),
        vec![IndeterminacyReason::RankDeficientInformation]
    );
    assert!(matches!(
        v2.outcome,
        DecisionOutcome::GeometricallyIndeterminate { .. }
    ));
    assert!(v2
        .rationale
        .iter()
        .any(|r| r
            == "b is a member of the leading class flat and fails expected_information_full_rank"));
    assert_eq!(v2.gates_applied, v1.gates_applied);

    // A member that was never fitted: the class cannot be preferred as a whole.
    let mut unfitted = in_class(0.0);
    unfitted.fitted = false;
    unfitted.converged = false;
    unfitted.uncertainty_reported = false;
    unfitted.uncertainty_qualified = false;
    unfitted.objective = None;
    let v2 = decide(&ledger_with(unfitted), &version_two());
    assert_eq!(
        reasons_of(&v2),
        vec![IndeterminacyReason::ClassMemberNotEvaluated]
    );

    // Every member passing: preferred as a whole under both versions.
    let whole = ledger_with(in_class(100.5));
    let v2 = decide(&whole, &version_two());
    assert_eq!(v2.outcome, decide(&whole, &policy()).outcome);
    assert_eq!(
        v2.outcome,
        DecisionOutcome::Preferred {
            candidates: vec!["a".into(), "b".into()],
            class: Some("flat".into()),
        }
    );
}

#[test]
fn version_two_takes_a_passing_extension_within_the_margin_of_its_subset_as_unsupported() {
    // `two` extends `one` (the nesting the catalog declares), fits 0.5 better, and the two laws
    // are barely separated; `other` is far behind and separated from both.
    let separations = vec![
        separated("one", "two", 1.0),
        separated("one", "other", 25.0),
        separated("two", "other", 25.0),
    ];
    let mut within = ledger(
        vec![
            ("one", good(100.5)),
            ("two", good(100.0)),
            ("other", good(130.0)),
        ],
        separations.clone(),
    );
    nested(&mut within, "one", &["two"]);

    let v1 = decide(&within, &policy());
    assert_eq!(
        v1.outcome,
        DecisionOutcome::PlausibleAlternatives {
            leader: Some("two".into()),
            alternatives: vec!["one".into()],
        }
    );
    assert!(v1.nested_pairs.is_empty(), "version 1 reads no nesting");

    let v2 = decide(&within, &version_two());
    assert_eq!(
        v2.outcome,
        DecisionOutcome::Preferred {
            candidates: vec!["one".into()],
            class: None,
        }
    );
    assert_eq!(
        v2.classification["two"],
        Classification::UnsupportedExtension { of: "one".into() }
    );
    assert_eq!(v2.classification["other"], Classification::NotRetained);
    assert_eq!(v2.nested_pairs.len(), 1);
    let pair = &v2.nested_pairs[0];
    assert_eq!(
        (pair.subset.as_str(), pair.superset.as_str()),
        ("one", "two")
    );
    assert_eq!(pair.role, NestedRole::UnsupportedExtension);
    assert!((pair.difference + 0.5).abs() < 1e-12);
    assert!(
        v2.margins.iter().all(|m| m.other == "other"),
        "an unsupported extension is not a competitor: {:?}",
        v2.margins
    );
    assert!(v2.separations_used.iter().all(|s| s.other == "other"));

    // An extension ahead of its subset by the margin is a competitor, decided as version 1
    // does (here the subset is behind but not separated: plausible alternatives).
    let mut ahead = within.clone();
    ahead.candidates.get_mut("two").unwrap().objective = Some(97.0);
    let v1 = decide(&ahead, &policy());
    let v2 = decide(&ahead, &version_two());
    assert_eq!(v2.outcome, v1.outcome);
    assert_eq!(
        v2.outcome,
        DecisionOutcome::PlausibleAlternatives {
            leader: Some("two".into()),
            alternatives: vec!["one".into()],
        }
    );
    assert!(v2.nested_pairs.is_empty());
}

#[test]
fn version_two_lets_an_extension_gated_only_by_information_support_its_subset() {
    let separations = vec![
        separated("one", "two", 1.0),
        separated("one", "other", 25.0),
        separated("two", "other", 25.0),
    ];
    let with_two = |two: CandidateEvidence| {
        let mut ledger = ledger(
            vec![("one", good(100.0)), ("two", two), ("other", good(130.0))],
            separations.clone(),
        );
        nested(&mut ledger, "one", &["two"]);
        ledger
    };
    let preferred_one = DecisionOutcome::Preferred {
        candidates: vec!["one".into()],
        class: None,
    };

    // Rank-deficient within the margin: version 1 blocks, version 2 reads it as support.
    let mut rank_deficient = good(99.5);
    rank_deficient.identifiability_state =
        Some(IdentifiabilityState::LocallyUnidentifiableUnderDesign);
    let ledger_rank = with_two(rank_deficient.clone());
    let v1 = decide(&ledger_rank, &policy());
    assert_eq!(
        reasons_of(&v1),
        vec![IndeterminacyReason::RankDeficientInformation]
    );
    let v2 = decide(&ledger_rank, &version_two());
    assert_eq!(v2.outcome, preferred_one);
    assert_eq!(v2.nested_pairs.len(), 1);
    assert_eq!(v2.nested_pairs[0].role, NestedRole::UninformedExtension);
    assert_eq!(v2.nested_pairs[0].superset, "two");
    assert!(matches!(
        v2.classification["two"],
        Classification::Gated { .. }
    ));
    assert!(v2.rationale.iter().any(|r| r.starts_with(
        "two extends one within the margin and fails only expected_information_full_rank"
    )));

    // Uncertainty unqualified by boundary diagnostics alone (a collapsed variance): support.
    let mut boundary = good(99.5);
    boundary.uncertainty_qualified = false;
    boundary.uncertainty_disqualifiers = vec![UncertaintyDisqualifier::BoundaryDiagnostics];
    assert_eq!(
        decide(&with_two(boundary), &version_two()).outcome,
        preferred_one
    );

    // Unqualified because draws failed: that says nothing about structure, so it blocks.
    let mut draws = good(99.5);
    draws.uncertainty_qualified = false;
    draws.uncertainty_disqualifiers = vec![
        UncertaintyDisqualifier::BoundaryDiagnostics,
        UncertaintyDisqualifier::Draws,
    ];
    assert_eq!(
        reasons_of(&decide(&with_two(draws), &version_two())),
        vec![IndeterminacyReason::UncertaintyUnqualified]
    );

    // Unqualified with no recorded condition (no uncertainty report at all): blocks.
    let mut absent = good(99.5);
    absent.uncertainty_reported = false;
    absent.uncertainty_qualified = false;
    assert_eq!(
        reasons_of(&decide(&with_two(absent), &version_two())),
        vec![IndeterminacyReason::UncertaintyUnqualified]
    );

    // Unconverged: blocks under both versions (owner decision: a fit the budget cut short is
    // not evidence that its structure is uninformed).
    let mut unconverged = rank_deficient.clone();
    unconverged.converged = false;
    let v2 = decide(&with_two(unconverged), &version_two());
    assert!(reasons_of(&v2).contains(&IndeterminacyReason::FitNotConverged));
    assert!(v2.nested_pairs.is_empty());

    // Ahead of the leader by the margin: the data want the structure and it is not identified,
    // which blocks as in version 1.
    let mut ahead = rank_deficient.clone();
    ahead.objective = Some(97.0);
    assert_eq!(
        reasons_of(&decide(&with_two(ahead), &version_two())),
        vec![IndeterminacyReason::RankDeficientInformation]
    );

    // Not nested: a gated candidate within the margin blocks as in version 1.
    let mut unrelated = with_two(rank_deficient);
    unrelated.nestings.clear();
    assert_eq!(
        reasons_of(&decide(&unrelated, &version_two())),
        vec![IndeterminacyReason::RankDeficientInformation]
    );
}

#[test]
fn version_two_keeps_a_chain_of_unsupported_extensions_ahead_of_the_leader_plausible() {
    // one < two < three, each step within the margin of 2, three ahead of one by 3.
    let mut chain = ledger(
        vec![
            ("one", good(100.0)),
            ("two", good(98.5)),
            ("three", good(97.0)),
        ],
        vec![
            separated("one", "two", 1.0),
            separated("one", "three", 1.0),
            separated("three", "two", 1.0),
        ],
    );
    nested(&mut chain, "one", &["three", "two"]);
    nested(&mut chain, "two", &["three"]);
    let v2 = decide(&chain, &version_two());
    assert_eq!(
        v2.outcome,
        DecisionOutcome::PlausibleAlternatives {
            leader: Some("one".into()),
            alternatives: vec!["three".into()],
        }
    );
    assert_eq!(
        v2.classification["two"],
        Classification::UnsupportedExtension { of: "one".into() }
    );
    assert_eq!(
        v2.classification["three"],
        Classification::PlausibleAlternative
    );
    assert!(v2
        .nested_pairs
        .iter()
        .any(|p| p.role == NestedRole::ChainAhead && p.superset == "three"));
    assert!(v2.reasons.is_empty());
}

fn version_three(threshold: f64) -> mantra_screening::PolicySpec {
    let mut policy = policy();
    policy.preset = Some(mantra_screening::PolicyPreset::V3);
    policy.separation_threshold = threshold;
    policy
}

fn with_population(mut ledger: Ledger, separations: Vec<(String, PairSeparation)>) -> Ledger {
    ledger.population_separations = separations.into_iter().collect();
    ledger
}

/// Version 3 keeps a passing extension within the margin of its subset as a competitor where the
/// first-order marginal laws separate the two, which version 2 takes as unsupported: the subset
/// is then not preferred over an extension the data tell apart from it, the decision has
/// plausible alternatives, and the nested pair is recorded as a separated extension. Where the
/// marginal laws do not separate them, version 3 decides as version 2.
#[test]
fn version_three_keeps_a_separated_extension_within_the_margin_as_a_competitor() {
    let predicted = vec![
        separated("one", "two", 1.0),
        separated("one", "other", 25.0),
        separated("two", "other", 25.0),
    ];
    let base = |population: f64| {
        let mut l = with_population(
            ledger(
                vec![
                    ("one", good(100.5)),
                    ("two", good(100.0)),
                    ("other", good(130.0)),
                ],
                predicted.clone(),
            ),
            vec![
                separated("one", "two", population),
                separated("one", "other", 40.0),
                separated("two", "other", 40.0),
            ],
        );
        nested(&mut l, "one", &["two"]);
        l
    };
    let separated_ledger = base(20.0);
    let v2 = decide(&separated_ledger, &version_two());
    assert_eq!(
        v2.outcome,
        DecisionOutcome::Preferred {
            candidates: vec!["one".into()],
            class: None
        }
    );
    let v3 = decide(&separated_ledger, &version_three(7.68));
    assert_eq!(v3.policy.preset, Some(mantra_screening::PolicyPreset::V3));
    assert_eq!(v3.thresholds.separation_threshold, Some(7.68));
    assert_eq!(
        v3.outcome,
        DecisionOutcome::PlausibleAlternatives {
            leader: Some("two".into()),
            alternatives: vec!["one".into()],
        }
    );
    assert!(v3.nested_pairs.iter().any(|p| p.subset == "one"
        && p.superset == "two"
        && p.role == NestedRole::SeparatedExtension));
    assert!(v3.separations_used.iter().all(|u| u.separation.as_deref()
        == Some(mantra_screening::separation::POPULATION_SEPARATION_NAME)));
    // Not separated: version 3 is version 2.
    let close = base(1.0);
    let v3 = decide(&close, &version_three(7.68));
    assert_eq!(v3.outcome, decide(&close, &version_two()).outcome);
    assert!(v3
        .nested_pairs
        .iter()
        .any(|p| p.superset == "two" && p.role == NestedRole::UnsupportedExtension));
    // The threshold is version 3's own: a separation of 20 does not separate at a threshold of 25.
    let v3 = decide(&separated_ledger, &version_three(25.0));
    assert_eq!(
        v3.outcome,
        DecisionOutcome::Preferred {
            candidates: vec!["one".into()],
            class: None
        }
    );
}

/// Version 3 reads the first-order marginal-law separation for every comparison it makes: a
/// leader ahead by the margin whose typical curves are far apart but whose marginal laws are not
/// is not preferred, and an unavailable marginal separation of a nested pair falls back to
/// version 2's rule with a line saying so.
#[test]
fn version_three_reads_the_marginal_separation_and_falls_back_by_name() {
    let l = with_population(
        ledger(
            vec![("a", good(100.0)), ("b", good(110.0))],
            vec![separated("a", "b", 25.0)],
        ),
        vec![separated("a", "b", 1.0)],
    );
    assert!(matches!(
        decide(&l, &version_two()).outcome,
        DecisionOutcome::Preferred { .. }
    ));
    let v3 = decide(&l, &version_three(4.0));
    assert!(
        !matches!(v3.outcome, DecisionOutcome::Preferred { .. }),
        "{:?}",
        v3.outcome
    );
    assert!(v3.separations_used.iter().all(|u| !u.above_threshold));

    // A nested pair without a marginal separation: version 2's rule, said.
    let mut missing = ledger(
        vec![("one", good(100.5)), ("two", good(100.0))],
        vec![separated("one", "two", 1.0)],
    );
    nested(&mut missing, "one", &["two"]);
    let v3 = decide(&missing, &version_three(4.0));
    assert!(v3
        .nested_pairs
        .iter()
        .any(|p| p.superset == "two" && p.role == NestedRole::UnsupportedExtension));
    assert!(
        v3.rationale
            .iter()
            .any(|r| r.contains("the pair is read as not separated")),
        "{:?}",
        v3.rationale
    );
}

/// A preset fills every switch the request leaves undeclared, a declared switch takes its
/// place, and the decision records both.
#[test]
fn a_preset_fills_the_switches_and_a_declared_switch_overrides_it() {
    use mantra_screening::{PolicyPreset, SeparationLaw, StabilityArmRule};
    let mut policy = small_request().policy;
    policy.preset = Some(PolicyPreset::V4);
    let levers = policy.levers().unwrap();
    assert_eq!(levers, PolicyPreset::V4.levers());
    assert_eq!(levers.separation_law, SeparationLaw::FirstOrderMarginalLaws);
    assert_eq!(
        levers.stability_arm_rule,
        StabilityArmRule::ContradictionOnly
    );
    assert!(!levers.uninformed_extensions_read_separation);
    policy.stability_arm_rule = Some(StabilityArmRule::ScaledMargin);
    policy.uninformed_extensions_read_separation = Some(true);
    let levers = policy.levers().unwrap();
    assert_eq!(levers.stability_arm_rule, StabilityArmRule::ScaledMargin);
    assert!(levers.uninformed_extensions_read_separation);
    let decision = decide(&ledger(vec![], vec![]), &policy);
    assert_eq!(decision.policy.preset, Some(PolicyPreset::V4));
    assert_eq!(decision.policy.levers, Some(levers));
    assert_eq!(decision.policy.label(), "population_screening_policy/v4");
    // The presets add one rule at a time.
    let v = PolicyPreset::ALL.map(PolicyPreset::levers);
    assert!(!v[0].nested_parsimony && v[1].nested_parsimony && v[1].class_members_block);
    assert_eq!(v[1].separation_law, SeparationLaw::PredictedLawsAtEtaZero);
    assert!(!v[1].separated_extensions_compete && v[2].separated_extensions_compete);
    assert_eq!(v[2].stability_arm_rule, StabilityArmRule::AnyChange);
    assert_eq!(v[4], v[5]);
    assert!(PolicyPreset::V6.reads_extension_equivalence());
    assert!(!PolicyPreset::V5.reads_extension_equivalence());
}

/// Without a preset every switch is declared, and a request that declares v6's switches and
/// quantities decides every ledger as preset v6 does.
#[test]
fn a_request_without_a_preset_declares_every_switch_and_decides_as_the_preset_it_spells() {
    use mantra_screening::{PolicyPreset, SeparationLaw, StabilityArmRule};
    let catalog = mantra_screening::Catalog::v1();
    let mut request = small_request();
    request.policy.preset = None;
    let error = request.validate(&catalog).unwrap_err().to_string();
    for name in [
        "policy.separation_law",
        "policy.class_members_block",
        "policy.nested_parsimony",
        "policy.stability_arm_rule",
    ] {
        assert!(error.contains(name), "{error}");
    }
    // Nested parsimony off: the switches it governs are not read and need not be declared.
    request.policy.separation_law = Some(SeparationLaw::PredictedLawsAtEtaZero);
    request.policy.class_members_block = Some(false);
    request.policy.nested_parsimony = Some(false);
    request.policy.stability_arm_rule = Some(StabilityArmRule::AnyChange);
    request.validate(&catalog).unwrap();
    // On, they are.
    request.policy.nested_parsimony = Some(true);
    let error = request.validate(&catalog).unwrap_err().to_string();
    assert!(
        error.contains("policy.separated_extensions_compete"),
        "{error}"
    );
    assert!(
        error.contains("policy.uninformed_extensions_read_separation"),
        "{error}"
    );
    let mut spelled = version_six(0.3, 0.3);
    let preset = spelled.clone();
    let levers = PolicyPreset::V6.levers();
    spelled.preset = None;
    spelled.separation_law = Some(levers.separation_law);
    spelled.class_members_block = Some(levers.class_members_block);
    spelled.nested_parsimony = Some(levers.nested_parsimony);
    spelled.separated_extensions_compete = Some(levers.separated_extensions_compete);
    spelled.uninformed_extensions_read_separation =
        Some(levers.uninformed_extensions_read_separation);
    spelled.stability_arm_rule = Some(levers.stability_arm_rule);
    assert_eq!(spelled.levers().unwrap(), levers);
    use mantra_screening::stages::objective::ParameterIntervalKind as K;
    let pair = nested_pair_adding(Some(interval("THETA_WT_CL", K::Coefficient, 0.22, 0.31)));
    let (a, b) = (decide(&pair, &spelled), decide(&pair, &preset));
    assert!(!a.nested_pairs.is_empty());
    assert_eq!(a.policy.preset, None);
    assert_eq!(a.policy.label(), "population_screening_policy");
    assert_eq!(a.policy.levers, b.policy.levers);
    assert_eq!(
        (&a.thresholds, &a.outcome, &a.classification, &a.rationale),
        (&b.thresholds, &b.outcome, &b.classification, &b.rationale)
    );
    assert_eq!(a.nested_pairs, b.nested_pairs);
}

/// A lever read only under nested parsimony is refused where nested parsimony is off; a preset
/// that reads a quantity requires the request to declare it; the quantities are checked.
#[test]
fn levers_without_nested_parsimony_and_undeclared_preset_quantities_are_refused_by_name() {
    use mantra_screening::{ExtensionEquivalence, PolicyPreset};
    let catalog = mantra_screening::Catalog::v1();
    let mut request = small_request();
    request.policy.preset = Some(PolicyPreset::V1);
    request.policy.nested_extension_band = Some(1.0);
    let error = request.validate(&catalog).unwrap_err().to_string();
    assert!(
        error.contains("policy.nested_extension_band acts on nested pairs"),
        "{error}"
    );
    request.policy.nested_extension_band = None;
    request.policy.separated_extensions_compete = Some(true);
    let error = request.validate(&catalog).unwrap_err().to_string();
    assert!(
        error.contains("policy.separated_extensions_compete acts on"),
        "{error}"
    );
    // Off is no lever turned on.
    request.policy.separated_extensions_compete = Some(false);
    request.validate(&catalog).unwrap();
    // Preset v5 reads a band; v6 margins as well.
    let mut request = small_request();
    request.policy.preset = Some(PolicyPreset::V5);
    let error = request.validate(&catalog).unwrap_err().to_string();
    assert!(
        error.contains("preset v5 reads a nested extension band"),
        "{error}"
    );
    let margin = request.policy.objective_margin;
    for band in [-0.1, margin + 0.01, f64::NAN, f64::INFINITY] {
        request.policy.nested_extension_band = Some(band);
        let error = request.validate(&catalog).unwrap_err().to_string();
        assert!(error.contains("at most policy.objective_margin"), "{error}");
    }
    for band in [0.0, 1.0, margin] {
        request.policy.nested_extension_band = Some(band);
        request.validate(&catalog).unwrap();
    }
    request.policy.preset = Some(PolicyPreset::V6);
    let error = request.validate(&catalog).unwrap_err().to_string();
    assert!(
        error.contains("preset v6 reads extension equivalence margins"),
        "{error}"
    );
    for (coefficient, sd) in [
        (0.0, 0.2),
        (0.2, -0.1),
        (f64::NAN, 0.2),
        (0.2, f64::INFINITY),
    ] {
        request.policy.extension_equivalence = Some(ExtensionEquivalence {
            coefficient_margin: coefficient,
            standard_deviation_margin: sd,
        });
        let error = request.validate(&catalog).unwrap_err().to_string();
        assert!(error.contains("finite and positive"), "{error}");
    }
    request.policy.extension_equivalence = Some(ExtensionEquivalence {
        coefficient_margin: 0.2,
        standard_deviation_margin: 0.3,
    });
    request.validate(&catalog).unwrap();
    // A preset that does not read the margins takes them as a declared lever.
    request.policy.preset = Some(PolicyPreset::V4);
    request.validate(&catalog).unwrap();
    // Only the one policy id is implemented.
    request.policy.id = "another_policy".into();
    let error = request.validate(&catalog).unwrap_err().to_string();
    assert!(error.contains("is not implemented"), "{error}");
}

fn version_four(rule: mantra_screening::StabilityArmRule) -> mantra_screening::PolicySpec {
    let mut policy = version_three(7.68);
    policy.preset = Some(mantra_screening::PolicyPreset::V4);
    policy.stability_arm_rule = Some(rule);
    policy
}

/// Under `contradiction_only` an arm moves a preference only where it contradicts it: it leads
/// with another unit, or it retains candidates and none is the main leader. An arm that only
/// loses certainty (the same leader within the margin of another) is reported, not counted;
/// under versions 1 to 3, and under `scaled_margin`, it moves the decision.
#[test]
fn version_four_counts_only_an_arm_that_contradicts_the_preference() {
    use mantra_screening::stages::stability::contradicts;
    use mantra_screening::StabilityArmRule;
    let rule = StabilityArmRule::ContradictionOnly;
    let decided = |a: f64, b: f64| {
        decide(
            &with_population(
                ledger(
                    vec![("cand:a", good(a)), ("cand:b", good(b))],
                    vec![separated("cand:a", "cand:b", 20.0)],
                ),
                vec![separated("cand:a", "cand:b", 20.0)],
            ),
            &version_four(rule),
        )
    };
    let main = decided(100.0, 110.0);
    assert!(matches!(main.outcome, DecisionOutcome::Preferred { .. }));
    assert_eq!(main.policy.levers.unwrap().stability_arm_rule, rule);
    let arm = |label: &str, decision: &mantra_screening::PolicyDecision| {
        let summary = summarize(decision);
        StabilityArm {
            label: label.into(),
            declared: ArmDeclaration::SubjectFold {
                fold: 0,
                held_out_subjects: Vec::new(),
            },
            candidates_in_arm: 2,
            decision: decision.clone(),
            leader_changed: summary.leader != summarize(&main).leader,
            retained_set_changed: summary.retained != summarize(&main).retained,
            summary,
            transitions: Vec::new(),
            leader_in_arm: true,
            refits_converged_in_arm: true,
            objective_margin: None,
        }
    };
    // The same leader, now within the margin of the other: weakened, not contradicted.
    let weakened = arm("weakened", &decided(100.0, 101.0));
    assert!(matches!(
        weakened.decision.outcome,
        DecisionOutcome::PlausibleAlternatives { .. }
    ));
    assert!(!contradicts(&weakened, &main));
    // The other leads: contradicted.
    let flipped = arm("flipped", &decided(110.0, 100.0));
    assert!(contradicts(&flipped, &main));
    let both = [weakened.clone(), flipped.clone()];
    assert_eq!(
        any_transition(&both, &main, None),
        vec!["weakened", "flipped"]
    );
    assert_eq!(any_transition(&both, &main, Some(rule)), vec!["flipped"]);
    assert_eq!(
        any_transition(&both, &main, Some(StabilityArmRule::ScaledMargin)),
        vec!["weakened", "flipped"]
    );
    // Weakened alone keeps the preference and is named as reported.
    let kept = apply_stability(main.clone(), std::slice::from_ref(&weakened), Some(rule));
    assert_eq!(kept.outcome, main.outcome);
    assert!(kept.reasons.is_empty());
    assert!(kept.rationale.iter().any(|r| r.starts_with(
        "1 arm(s) weaken the decision without contradicting it and are reported, not counted \
         (stability arm rule contradiction_only): weakened"
    )));
    // Under every other reading the same arm makes the decision indeterminate.
    for other in [None, Some(StabilityArmRule::ScaledMargin)] {
        let moved = apply_stability(main.clone(), std::slice::from_ref(&weakened), other);
        assert!(matches!(
            moved.outcome,
            DecisionOutcome::GeometricallyIndeterminate { .. }
        ));
        assert_eq!(
            moved.reasons,
            vec![IndeterminacyReason::StabilityTransition]
        );
    }
    // A contradicting arm moves it under the rule too.
    let moved = apply_stability(main.clone(), &both, Some(rule));
    assert!(matches!(
        moved.outcome,
        DecisionOutcome::GeometricallyIndeterminate { .. }
    ));
    // An arm that retains nothing has lost certainty; one that retains only the other has
    // dropped the leader.
    let mut empty = weakened.clone();
    empty.summary.retained.clear();
    empty.summary.leader = None;
    empty.summary.outcome = "geometrically_indeterminate".into();
    assert!(!contradicts(&empty, &main));
    let mut dropped = empty.clone();
    dropped.summary.retained = vec!["cand:b".into()];
    assert!(contradicts(&dropped, &main));
    // A main decision with no leader is contradicted by any change of the arm: a leader, a
    // retained set or an outcome of its own, and by nothing else.
    let mut leaderless = main.clone();
    leaderless.outcome = DecisionOutcome::GeometricallyIndeterminate {
        retained: vec!["cand:a".into(), "cand:b".into()],
    };
    assert_eq!(summarize(&leaderless).leader, None);
    let mut unchanged = arm("unchanged", &leaderless);
    unchanged.leader_changed = false;
    unchanged.retained_set_changed = false;
    assert!(!contradicts(&unchanged, &leaderless));
    let mut led = unchanged.clone();
    led.leader_changed = true;
    assert!(contradicts(&led, &leaderless));
    let mut retained = unchanged.clone();
    retained.retained_set_changed = true;
    assert!(contradicts(&retained, &leaderless));
    let mut outcome = unchanged.clone();
    outcome.summary.outcome = "plausible_alternatives".into();
    assert!(contradicts(&outcome, &leaderless));
}

/// Under `scaled_margin` a subject-fold arm is decided at the request's margin times the fraction
/// of the subjects its training fits keep (the folds partition the subjects), and records that
/// margin; an arm that keeps all of the information, and every arm of an earlier version, is
/// decided at the request's own margin and records none.
#[test]
fn version_four_scales_a_subject_folds_margin_by_the_subjects_it_keeps() {
    use mantra_screening::StabilityArmRule;
    let report: mantra_screening::ScreeningReport = serde_json::from_slice(
        &std::fs::read(root().join("fixtures/screening/simple_small.screening-report.json"))
            .unwrap(),
    )
    .unwrap();
    let request = small_request();
    let folds = report
        .ledger
        .iter()
        .find_map(|r| {
            r.stages
                .objective
                .output
                .as_ref()?
                .predictive
                .held_out_leave_subjects_out
                .output
                .clone()
        })
        .unwrap()
        .folds;
    let all: usize = folds.iter().map(|f| f.held_out_subjects.len()).sum();
    assert!(all > 0 && folds.len() >= 2);
    let mut spec = request.policy.clone();
    spec.preset = Some(mantra_screening::PolicyPreset::V4);
    spec.separation_threshold = 7.68;
    spec.stability_arm_rule = Some(StabilityArmRule::ScaledMargin);
    let (decisions, arms) = mantra_screening::decide_all(&report, &spec, &request.stability);
    let mut scaled = 0;
    for arm in &arms {
        match &arm.declared {
            ArmDeclaration::SubjectFold { fold, .. } => {
                let kept = all - folds[*fold as usize].held_out_subjects.len();
                let expected = spec.objective_margin * kept as f64 / all as f64;
                assert_eq!(arm.objective_margin, Some(expected), "{}", arm.label);
                assert_eq!(arm.decision.thresholds.objective_margin, Some(expected));
                scaled += 1;
            }
            _ => {
                assert_eq!(arm.objective_margin, None, "{}", arm.label);
                assert_eq!(
                    arm.decision.thresholds.objective_margin,
                    Some(spec.objective_margin)
                );
            }
        }
    }
    assert_eq!(scaled, folds.len());
    assert_eq!(
        decisions.main.policy.levers.unwrap().stability_arm_rule,
        StabilityArmRule::ScaledMargin
    );
    // Version 3 on the same report: every arm at the request's margin.
    let mut v3 = spec.clone();
    v3.preset = Some(mantra_screening::PolicyPreset::V3);
    v3.stability_arm_rule = None;
    let (decisions, arms) = mantra_screening::decide_all(&report, &v3, &request.stability);
    assert!(arms.iter().all(|a| a.objective_margin.is_none()));
    assert_eq!(
        decisions.main.policy.levers.unwrap().stability_arm_rule,
        StabilityArmRule::AnyChange
    );
}

fn version_five(band: f64) -> mantra_screening::PolicySpec {
    let mut policy = version_four(mantra_screening::StabilityArmRule::ContradictionOnly);
    policy.preset = Some(mantra_screening::PolicyPreset::V5);
    policy.nested_extension_band = Some(band);
    policy
}

/// Version 5 keeps a passing extension ahead of its subset by at least the band, but not by the
/// margin and not separated from it, as a competitor where version 4 prefers the subset: the
/// decision has plausible alternatives led by the extension, and the pair is recorded as a
/// leaning extension. An extension ahead by less than the band is still unsupported, and at a
/// band equal to the margin version 5 decides every ledger as version 4 does.
#[test]
fn version_five_keeps_an_extension_ahead_by_the_band_as_a_competitor() {
    // The margin is 2.0: "two" extends "one" and is ahead of it by `gain`, not separated.
    let base = |gain: f64| {
        let mut l = with_population(
            ledger(
                vec![
                    ("one", good(100.0)),
                    ("two", good(100.0 - gain)),
                    ("other", good(130.0)),
                ],
                vec![
                    separated("one", "two", 1.0),
                    separated("one", "other", 25.0),
                    separated("two", "other", 25.0),
                ],
            ),
            vec![
                separated("one", "two", 1.0),
                separated("one", "other", 40.0),
                separated("two", "other", 40.0),
            ],
        );
        nested(&mut l, "one", &["two"]);
        l
    };
    let leaning = base(1.5);
    let v4 = decide(
        &leaning,
        &version_four(mantra_screening::StabilityArmRule::ContradictionOnly),
    );
    assert_eq!(
        v4.outcome,
        DecisionOutcome::Preferred {
            candidates: vec!["one".into()],
            class: None
        }
    );
    let v5 = decide(&leaning, &version_five(1.0));
    assert_eq!(v5.policy.preset, Some(mantra_screening::PolicyPreset::V5));
    assert_eq!(v5.thresholds.nested_extension_band, Some(1.0));
    assert_eq!(
        v5.outcome,
        DecisionOutcome::PlausibleAlternatives {
            leader: Some("two".into()),
            alternatives: vec!["one".into()],
        }
    );
    assert!(v5.nested_pairs.iter().any(|p| p.subset == "one"
        && p.superset == "two"
        && p.role == NestedRole::LeaningExtension));
    // At the band exactly, the extension competes; below it, it is unsupported.
    assert!(matches!(
        decide(&base(1.0), &version_five(1.0)).outcome,
        DecisionOutcome::PlausibleAlternatives { .. }
    ));
    let short = decide(&base(0.5), &version_five(1.0));
    assert_eq!(
        short.outcome,
        DecisionOutcome::Preferred {
            candidates: vec!["one".into()],
            class: None
        }
    );
    assert!(short
        .nested_pairs
        .iter()
        .any(|p| p.superset == "two" && p.role == NestedRole::UnsupportedExtension));
    // At the margin, version 5 is version 4 on every ledger here (none has a gated extension),
    // the margin's edge included.
    for gain in [0.0, 0.5, 1.0, 1.5, 1.999, 2.0, 3.0] {
        let l = base(gain);
        let v4 = decide(
            &l,
            &version_four(mantra_screening::StabilityArmRule::ContradictionOnly),
        );
        let v5 = decide(&l, &version_five(2.0));
        assert_eq!(v5.outcome, v4.outcome, "gain {gain}");
        assert_eq!(v5.nested_pairs, v4.nested_pairs, "gain {gain}");
    }
    // An extension ahead by the margin is decided by the margin and separation, as in version 4.
    let ahead = base(3.0);
    assert_eq!(
        decide(&ahead, &version_five(1.0)).outcome,
        decide(
            &ahead,
            &version_four(mantra_screening::StabilityArmRule::ContradictionOnly)
        )
        .outcome
    );
}

/// Version 5 reads the separation before letting a gated extension support its subset as
/// uninformed: an extension within the margin that fails only its uncertainty gate, through a
/// collapsed coordinate, but whose first-order marginal law is separated from its subset's is
/// informed by the data, so its failed gate blocks the preference as any other's does. Where the
/// two are not separated, version 5 reads it as support, as versions 2 to 4 do.
#[test]
fn version_five_lets_only_an_unseparated_gated_extension_support_its_subset() {
    let with_population_separation = |population: f64| {
        let mut boundary = good(99.5);
        boundary.uncertainty_qualified = false;
        boundary.uncertainty_disqualifiers = vec![UncertaintyDisqualifier::BoundaryDiagnostics];
        let mut l = with_population(
            ledger(
                vec![
                    ("one", good(100.0)),
                    ("two", boundary),
                    ("other", good(130.0)),
                ],
                vec![
                    separated("one", "two", 1.0),
                    separated("one", "other", 25.0),
                    separated("two", "other", 25.0),
                ],
            ),
            vec![
                separated("one", "two", population),
                separated("one", "other", 40.0),
                separated("two", "other", 40.0),
            ],
        );
        nested(&mut l, "one", &["two"]);
        l
    };
    let preferred_one = DecisionOutcome::Preferred {
        candidates: vec!["one".into()],
        class: None,
    };
    let four = version_four(mantra_screening::StabilityArmRule::ContradictionOnly);
    let separated_ledger = with_population_separation(20.0);
    let v4 = decide(&separated_ledger, &four);
    assert_eq!(v4.outcome, preferred_one);
    assert_eq!(v4.nested_pairs[0].role, NestedRole::UninformedExtension);
    let v5 = decide(&separated_ledger, &version_five(1.0));
    assert_eq!(
        reasons_of(&v5),
        vec![IndeterminacyReason::UncertaintyUnqualified]
    );
    assert!(v5.nested_pairs.is_empty());
    assert!(
        v5.rationale
            .iter()
            .any(|r| r.contains("but their first-order marginal laws are separated")),
        "{:?}",
        v5.rationale
    );
    // Not separated: support, as in version 4.
    let close = with_population_separation(1.0);
    let v5 = decide(&close, &version_five(1.0));
    assert_eq!(v5.outcome, preferred_one);
    assert_eq!(v5.nested_pairs[0].role, NestedRole::UninformedExtension);
}

fn version_six(coefficient: f64, sd: f64) -> mantra_screening::PolicySpec {
    let mut policy = version_five(1.0);
    policy.preset = Some(mantra_screening::PolicyPreset::V6);
    policy.extension_equivalence = Some(mantra_screening::ExtensionEquivalence {
        coefficient_margin: coefficient,
        standard_deviation_margin: sd,
    });
    policy
}

fn interval(
    parameter: &str,
    kind: mantra_screening::stages::objective::ParameterIntervalKind,
    estimate: f64,
    sd: f64,
) -> mantra_screening::stages::objective::ParameterInterval {
    mantra_screening::stages::objective::ParameterInterval {
        parameter: parameter.into(),
        kind,
        estimate: Some(estimate),
        standard_deviation: Some(sd),
    }
}

/// "two" extends "one" by `added`, within the margin (a gain of 0.3, under version 5's band) and
/// not separated; both share CL. Version 5 prefers "one".
fn nested_pair_adding(
    added: Option<mantra_screening::stages::objective::ParameterInterval>,
) -> mantra_screening::Ledger {
    use mantra_screening::stages::objective::ParameterIntervalKind as K;
    let mut one = good(100.0);
    one.parameters = vec![interval("CL", K::Other, 5.0, 0.2)];
    let mut two = good(99.7);
    two.parameters = vec![interval("CL", K::Other, 5.0, 0.2)];
    two.parameters.extend(added);
    let mut l = with_population(
        ledger(
            vec![("one", one), ("two", two), ("other", good(130.0))],
            vec![
                separated("one", "two", 1.0),
                separated("one", "other", 25.0),
                separated("two", "other", 25.0),
            ],
        ),
        vec![
            separated("one", "two", 1.0),
            separated("one", "other", 40.0),
            separated("two", "other", 40.0),
        ],
    );
    nested(&mut l, "one", &["two"]);
    l
}

/// Version 6 prefers a subset over a passing extension within the margin only where the
/// parameters the extension adds are shown negligible: a coefficient's 95% interval within the
/// coefficient margin, a random-effect variance's upper end within the squared standard-deviation
/// margin. Otherwise the extension stays a competitor. An extension that adds only untested kinds
/// is read as version 5 reads it.
#[test]
fn version_six_prefers_a_subset_only_over_an_extension_shown_negligible() {
    use mantra_screening::stages::objective::ParameterIntervalKind as K;
    let preferred_one = DecisionOutcome::Preferred {
        candidates: vec!["one".into()],
        class: None,
    };
    let six = version_six(0.2, 0.2);
    // A covariate exponent of 0.22 +- 0.31: its interval reaches 0.83, so it is not negligible.
    let wide = nested_pair_adding(Some(interval("THETA_WT_CL", K::Coefficient, 0.22, 0.31)));
    assert_eq!(decide(&wide, &version_five(1.0)).outcome, preferred_one);
    let v6 = decide(&wide, &six);
    assert_eq!(v6.policy.preset, Some(mantra_screening::PolicyPreset::V6));
    assert_eq!(
        v6.thresholds.extension_equivalence,
        six.extension_equivalence
    );
    assert_eq!(
        v6.outcome,
        DecisionOutcome::PlausibleAlternatives {
            leader: Some("two".into()),
            alternatives: vec!["one".into()],
        }
    );
    assert!(v6.nested_pairs.iter().any(|p| p.subset == "one"
        && p.superset == "two"
        && p.role == NestedRole::NotShownNegligibleExtension));
    assert!(
        v6.rationale.iter().any(|r| r.contains("THETA_WT_CL")),
        "{:?}",
        v6.rationale
    );
    // 0.02 +- 0.05 lies within +-0.2 (0.118 at most): negligible, and the subset is preferred.
    let tight = nested_pair_adding(Some(interval("THETA_WT_CL", K::Coefficient, 0.02, 0.05)));
    let v6 = decide(&tight, &six);
    assert_eq!(v6.outcome, preferred_one);
    assert_eq!(v6.nested_pairs[0].role, NestedRole::UnsupportedExtension);
    // The interval is two-sided: -0.15 +- 0.05 reaches -0.248, beyond -0.2.
    let negative = nested_pair_adding(Some(interval("THETA_WT_CL", K::Coefficient, -0.15, 0.05)));
    assert!(matches!(
        decide(&negative, &six).outcome,
        DecisionOutcome::PlausibleAlternatives { .. }
    ));
    // A variance is read through the square root of its interval's upper end: 0.005 + 1.96 *
    // 0.006 = 0.0168, an SD of 0.13, within 0.2 but not within 0.1.
    let variance = nested_pair_adding(Some(interval(
        "omega_variance[ETA_V]",
        K::RandomEffectVariance,
        0.005,
        0.006,
    )));
    assert_eq!(decide(&variance, &six).outcome, preferred_one);
    assert!(matches!(
        decide(&variance, &version_six(0.2, 0.1)).outcome,
        DecisionOutcome::PlausibleAlternatives { .. }
    ));
    // A tested parameter without a standard deviation is not shown negligible.
    let mut unknown = interval("THETA_WT_CL", K::Coefficient, 0.0, 0.0);
    unknown.standard_deviation = None;
    assert!(matches!(
        decide(&nested_pair_adding(Some(unknown)), &six).outcome,
        DecisionOutcome::PlausibleAlternatives { .. }
    ));
    // Untested kinds (a peripheral's Q, however wild) and no added parameter at all: version 5's
    // reading.
    for added in [Some(interval("Q", K::Other, 1e70, 1e73)), None] {
        let l = nested_pair_adding(added);
        assert_eq!(decide(&l, &six), {
            let mut v5 = decide(&l, &version_five(1.0));
            v5.policy.preset = Some(mantra_screening::PolicyPreset::V6);
            v5.thresholds.extension_equivalence = six.extension_equivalence;
            v5
        });
    }
}

/// Version 6 does not let a gated extension whose added parameters are not shown negligible
/// support its subset as uninformed: its failed gates block, as version 5's separated one's do.
#[test]
fn version_six_lets_only_a_negligible_gated_extension_support_its_subset() {
    use mantra_screening::stages::objective::ParameterIntervalKind as K;
    let gated = |added: mantra_screening::stages::objective::ParameterInterval| {
        let mut l = nested_pair_adding(Some(added));
        let two = l.candidates.get_mut("two").unwrap();
        two.uncertainty_qualified = false;
        two.uncertainty_disqualifiers = vec![UncertaintyDisqualifier::BoundaryDiagnostics];
        l
    };
    let wide = gated(interval("THETA_WT_CL", K::Coefficient, 0.69, 0.28));
    let v5 = decide(&wide, &version_five(1.0));
    assert_eq!(v5.nested_pairs[0].role, NestedRole::UninformedExtension);
    let v6 = decide(&wide, &version_six(0.2, 0.2));
    assert_eq!(
        reasons_of(&v6),
        vec![IndeterminacyReason::UncertaintyUnqualified]
    );
    assert_eq!(
        v6.nested_pairs[0].role,
        NestedRole::NotShownNegligibleExtension
    );
    let tight = gated(interval("THETA_WT_CL", K::Coefficient, 0.01, 0.02));
    let v6 = decide(&tight, &version_six(0.2, 0.2));
    assert!(matches!(v6.outcome, DecisionOutcome::Preferred { .. }));
    assert_eq!(v6.nested_pairs[0].role, NestedRole::UninformedExtension);
}
