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
    apply_stability, arms_without_leader, decide, decide_condition_eigenvalue_only,
    decide_objective_only, multistart_arm_value, ArmDeclaration, CandidateEvidence, Classification,
    DecisionOutcome, IndeterminacyReason, Ledger, PolicyGate, StageStatus, StartOutcome,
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
        metric_outcome: Some(MetricOutcome::PositiveDefinite),
        identifiability_state: Some(IdentifiabilityState::LocallyIdentifiedAtTestedPoints),
        objective: Some(objective),
        ranking_mismatches: Vec::new(),
        compared: true,
        equivalence_class: None,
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
    };
    let stable = apply_stability(main.clone(), &[arm("same", &main)]);
    assert_eq!(stable.outcome, main.outcome);
    assert!(stable
        .rationale
        .last()
        .unwrap()
        .starts_with("stable across 1 arm"));
    let moved = apply_stability(main.clone(), &[arm("same", &main), arm("flip", &flipped)]);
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
    let kept = apply_stability(plausible.clone(), &[arm("flip", &flipped)]);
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
    let reported = apply_stability(main.clone(), &[arm("same", &main), absent.clone()]);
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
    let moved = apply_stability(main.clone(), &[absent]);
    assert!(matches!(
        moved.outcome,
        DecisionOutcome::GeometricallyIndeterminate { .. }
    ));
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
