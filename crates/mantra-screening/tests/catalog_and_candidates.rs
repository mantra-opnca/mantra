//! Enumeration under constraints and compositions, the policy's reading of a ledger, the intended
//! use's envelope and the stability arms (issue #50), each on inputs small enough to need no
//! screening: a dry run, a hand-built ledger, or the committed example report.

mod support;

use std::collections::BTreeMap;

use mantra_fit::metric_spectrum::MetricOutcome;
use mantra_identifiability::IdentifiabilityState;
use mantra_model::composition::document::ModelComposition;
use mantra_model::{GenericOdeSolverPolicy, ModelPackage, RuntimePolicy};
use mantra_screening::policy::uncertainty_disqualifiers;
use mantra_screening::separation::{PairSeparation, SkippedRecords};
use mantra_screening::stages::objective::{FitSettings, Qualification};
use mantra_screening::stages::stability::{arms, run_candidate, summarize};
use mantra_screening::{
    apply_stability, decide, dry_run, enumerate, Axis, CandidateEvidence, Catalog, Classification,
    CompatibilityRule, Constraint, Construct, DecisionOutcome, EquivalenceClass, FailureClass,
    IntendedUseDeclaration, IntendedUseSummary, Ledger, Materialization, MultistartSpec,
    PolicyGate, Proposal, RuleKind, ScreeningReport, ScreeningRequest, StabilitySpec, Stage,
    StageStatus, ThinningSpec, UncertaintyDisqualifier,
};
use serde_json::json;
use support::*;

// ---- enumeration -------------------------------------------------------------------------------

#[test]
fn a_tuple_without_a_required_proposal_is_infeasible_and_names_it() {
    let mut request = small_request();
    request.proposals.disposition[1]
        .requires
        .push(Constraint::Proposal {
            id: "proportional".into(),
        });
    let graph = dry_run(&base_model_bytes(), &request).unwrap();
    assert_eq!(graph.counts.enumerated, 8);
    // Two compartments with the combined error, under either IIV proposal.
    assert_eq!(graph.counts.infeasible, 2);
    assert_eq!(graph.counts.compiled, 6);
    let infeasible: Vec<_> = graph
        .nodes
        .iter()
        .filter_map(|n| match &n.materialization {
            Materialization::Infeasible { violated } => Some((n, violated)),
            _ => None,
        })
        .collect();
    assert_eq!(infeasible.len(), 2);
    for (node, violated) in infeasible {
        assert!(node.candidate_id.starts_with("cand:unmaterialized:"));
        assert_eq!(
            node.derivations[0].axes[&Axis::Disposition],
            "two_compartment"
        );
        assert_eq!(node.derivations[0].axes[&Axis::Residual], "combined");
        assert_eq!(violated.len(), 1, "{violated:?}");
        assert_eq!(violated[0].proposal, "two_compartment");
        assert_eq!(violated[0].source, "requires");
        assert_eq!(violated[0].detail, "proposal proportional");
    }
    // Excluding the proposal instead makes the complementary tuples infeasible.
    let mut request = small_request();
    request.proposals.disposition[1]
        .excludes
        .push(Constraint::Proposal {
            id: "proportional".into(),
        });
    let graph = dry_run(&base_model_bytes(), &request).unwrap();
    assert_eq!(graph.counts.infeasible, 2);
    assert!(graph.nodes.iter().all(|n| match &n.materialization {
        Materialization::Infeasible { violated } =>
            violated[0].source == "excludes"
                && n.derivations[0].axes[&Axis::Residual] == "proportional",
        _ => true,
    }));
}

#[test]
fn a_catalog_requires_rule_makes_a_tuple_without_its_target_infeasible() {
    let mut catalog = Catalog::v1();
    catalog.rules.push(CompatibilityRule {
        mechanism: "proportional_normal".into(),
        axis: Axis::Residual,
        kind: RuleKind::Requires,
        target_axis: Axis::Disposition,
        any_of: vec!["two_compartment".into()],
        rationale: "a test rule".into(),
    });
    catalog.validate().unwrap();
    let request = small_request();
    let graph = enumerate(&base_model_bytes(), &request, &catalog).unwrap();
    // The proportional error with the base (one-compartment) disposition, under either IIV.
    assert_eq!(graph.counts.infeasible, 2);
    for node in &graph.nodes {
        let axes = &node.derivations[0].axes;
        let expected_infeasible = axes[&Axis::Residual] == "proportional"
            && axes[&Axis::Disposition] == "one_compartment";
        match &node.materialization {
            Materialization::Infeasible { violated } => {
                assert!(expected_infeasible, "{axes:?}");
                assert_eq!(violated[0].source, "catalog_rule");
                assert_eq!(violated[0].proposal, "proportional");
                assert_eq!(
                    violated[0].detail,
                    "proportional_normal on residual requires one of two_compartment on \
                     disposition (a test rule); the tuple has base"
                );
            }
            other => {
                assert!(!expected_infeasible, "{axes:?}");
                assert!(matches!(other, Materialization::Compiled { .. }));
            }
        }
    }
}

const COMPOSITION: &str = "validation/model_composition/fixtures/pkpd_effect_emax.composition.json";
const PK_CHILD: &str = "validation/model_composition/fixtures/pk_oral_concentration.model.json";
const PD_CHILD: &str = "validation/model_composition/fixtures/pd_effect_emax.model.json";

fn package_at(path: &str) -> ModelPackage {
    mantra_model::load_model_package(&std::fs::read(root().join(path)).unwrap())
        .unwrap()
        .package
}

fn composition_request(children: BTreeMap<String, ModelPackage>) -> ScreeningRequest {
    let document: ModelComposition =
        serde_json::from_slice(&std::fs::read(root().join(COMPOSITION)).unwrap()).unwrap();
    let mut request = small_request();
    request.proposals.disposition = vec![
        base_proposal_of("one_compartment", "the base disposition", "one_compartment"),
        Proposal {
            id: "pkpd".into(),
            mechanism: "two_compartment".into(),
            rationale: "a PK/PD composition replacing the structural component".into(),
            prespecified: true,
            construct: Construct::Composition { document, children },
            requires: vec![],
            excludes: vec![],
            required_data_support: vec![],
            base_mechanism: None,
        },
    ];
    request.proposals.residual.clear();
    request.proposals.iiv.clear();
    request
}

fn children() -> BTreeMap<String, ModelPackage> {
    BTreeMap::from([
        ("pk".to_string(), package_at(PK_CHILD)),
        ("pd".to_string(), package_at(PD_CHILD)),
    ])
}

#[test]
fn a_composition_proposal_materializes_as_its_flattened_package_with_the_record() {
    let request = composition_request(children());
    let graph = dry_run(&base_model_bytes(), &request).unwrap();
    assert_eq!(graph.counts.enumerated, 2);
    let node = graph
        .node_for_tuple(&tuple(&[(Axis::Disposition, "pkpd")]))
        .unwrap();
    let derivation = &node.derivations[0];
    let record = derivation
        .composition
        .as_ref()
        .expect("the flattening record is kept on the derivation");
    assert!(derivation.operations.is_empty());
    assert!(derivation.diff.is_none());
    // The candidate is the flattened composition, not the base.
    let flattened = mantra_model::composition::flatten::flatten(
        match &request.proposals.disposition[1].construct {
            Construct::Composition { document, .. } => document,
            _ => unreachable!(),
        },
        &children(),
    )
    .unwrap();
    assert_eq!(&flattened.record, record);
    let hash = flattened.package.semantic_hash().unwrap();
    assert_ne!(hash, base_model_hash());
    match &node.materialization {
        Materialization::Compiled { semantic_hash, .. } => assert_eq!(*semantic_hash, hash),
        other => panic!("{other:?}"),
    }
    assert_eq!(graph.counts.compiled, 2);
    // The node's bytes are the flattened package.
    let bytes: ModelPackage = serde_json::from_slice(&node.bytes).unwrap();
    assert_eq!(bytes.semantic_hash().unwrap(), hash);
    assert_eq!(
        node.candidate_id,
        mantra_screening::candidate_id_of_hash(&hash)
    );
}

#[test]
fn a_child_package_its_composition_does_not_declare_is_refused_before_enumeration() {
    // Each declared child has its pinned package; an extra one is refused by the request's
    // checks, and so by the dry run, rather than reaching the flattening.
    let mut children = children();
    children.insert("extra".into(), package_at(PK_CHILD));
    let request = composition_request(children);
    let expected = "carries a package for extra, which its composition declares no child for";
    let refused = request.validate(&Catalog::v1()).unwrap_err().to_string();
    assert!(refused.contains(expected), "{refused}");
    let refused = dry_run(&base_model_bytes(), &request)
        .unwrap_err()
        .to_string();
    assert!(refused.contains(expected), "{refused}");
}

// ---- the policy's reading ----------------------------------------------------------------------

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
fn every_gate_word_is_its_serialized_name() {
    let decision = decide(&ledger(vec![("cand:a", good(1.0))], vec![]), &policy());
    assert_eq!(decision.gates_applied.len(), 10);
    for gate in &decision.gates_applied {
        assert_eq!(
            serde_json::to_value(gate).unwrap(),
            json!(gate.word()),
            "{gate:?}"
        );
    }
}

#[test]
fn a_fitted_candidate_within_the_margin_failing_only_a_structural_gate_does_not_block() {
    // `compiles` false on a fitted candidate says nothing about the leader's fit: it is gated
    // out, and no indeterminacy reason is drawn from it.
    let mut odd = good(100.5);
    odd.compiles = false;
    let decision = decide(
        &ledger(
            vec![("cand:a", good(100.0)), ("cand:b", odd)],
            vec![separated("cand:a", "cand:b", 20.0)],
        ),
        &policy(),
    );
    assert_eq!(
        decision.classification["cand:b"],
        Classification::Gated {
            failed_gates: vec![PolicyGate::Compiles]
        }
    );
    assert!(decision.reasons.is_empty(), "{:?}", decision.reasons);
    assert_eq!(
        decision.outcome,
        DecisionOutcome::Preferred {
            candidates: vec!["cand:a".into()],
            class: None
        }
    );
    // The same candidate failing convergence instead blocks the decision by its reason.
    let mut unconverged = good(100.5);
    unconverged.converged = false;
    let decision = decide(
        &ledger(
            vec![("cand:a", good(100.0)), ("cand:b", unconverged)],
            vec![separated("cand:a", "cand:b", 20.0)],
        ),
        &policy(),
    );
    assert!(matches!(
        decision.outcome,
        DecisionOutcome::GeometricallyIndeterminate { .. }
    ));
}

#[test]
fn a_gated_fit_with_no_objective_cannot_be_within_the_margin() {
    let mut empty = good(0.0);
    empty.converged = false;
    empty.objective = None;
    let decision = decide(
        &ledger(vec![("cand:a", good(100.0)), ("cand:c", empty)], vec![]),
        &policy(),
    );
    assert!(decision.reasons.is_empty(), "{:?}", decision.reasons);
    assert_eq!(
        decision.outcome,
        DecisionOutcome::Preferred {
            candidates: vec!["cand:a".into()],
            class: None
        }
    );
    assert!(matches!(
        &decision.classification["cand:c"],
        Classification::Gated { failed_gates } if failed_gates.contains(&PolicyGate::Converged)
    ));
}

fn qualification(
    fit: serde_json::Value,
    draws: serde_json::Value,
    d_ofv: serde_json::Value,
) -> Qualification {
    serde_json::from_value(json!({
        "qualified": false,
        "fit": fit,
        "metric": "positive_definite",
        "draws": draws,
        "d_ofv": d_ofv,
    }))
    .unwrap()
}

fn fit_qualification(no_subject_failures: bool) -> serde_json::Value {
    json!({
        "converged": true, "total_subjects": 8, "evaluated_subjects": 8,
        "failed_subjects": if no_subject_failures { 0 } else { 1 },
        "all_subjects_evaluated": true, "no_subject_failures": no_subject_failures,
        "no_boundary_diagnostics": true, "failures": [], "boundary_diagnostics": []
    })
}

fn d_ofv(cdf_adequate: bool, unconverged_draws: usize) -> serde_json::Value {
    json!({
        "degrees_of_freedom": 3, "empirical_cdf_direction": "upper", "evaluated_draws": 100,
        "maximum_chi_square_cdf_excess_over_empirical": 0.01, "one_sided_dkw_allowance": 0.1,
        "cdf_adequate": cdf_adequate, "below_fitted_objective": 0,
        "unconverged_draws": unconverged_draws
    })
}

#[test]
fn every_unmet_uncertainty_condition_is_named_and_no_other() {
    let adequate_draws = json!({
        "failure_fraction": 0.0, "maximum_failure_fraction": 0.1, "failure_fraction_adequate": true
    });
    let failed_draws = json!({
        "failure_fraction": 0.3, "maximum_failure_fraction": 0.1, "failure_fraction_adequate": false
    });
    let cases = [
        (
            qualification(
                fit_qualification(true),
                adequate_draws.clone(),
                d_ofv(true, 0),
            ),
            vec![],
        ),
        (
            qualification(fit_qualification(false), json!(null), json!(null)),
            vec![UncertaintyDisqualifier::SubjectFailures],
        ),
        (
            qualification(fit_qualification(true), failed_draws, json!(null)),
            vec![UncertaintyDisqualifier::Draws],
        ),
        (
            qualification(fit_qualification(true), json!(null), d_ofv(false, 0)),
            vec![UncertaintyDisqualifier::Dofv],
        ),
        // An adequate distribution with a draw read at a stopped-short search is not adequate.
        (
            qualification(fit_qualification(true), adequate_draws, d_ofv(true, 2)),
            vec![UncertaintyDisqualifier::Dofv],
        ),
    ];
    for (q, expected) in cases {
        assert!(matches!(q, Qualification::Population(_)));
        assert_eq!(uncertainty_disqualifiers(&q), expected, "{q:?}");
    }
}

// ---- the committed example report --------------------------------------------------------------

fn example_report() -> ScreeningReport {
    serde_json::from_slice(
        &std::fs::read(root().join("fixtures/screening/simple_small.screening-report.json"))
            .unwrap(),
    )
    .unwrap()
}

#[test]
fn a_ledger_resolves_each_declared_equivalence_class_to_its_candidates() {
    let report = example_report();
    let mut policy = small_request().policy;
    policy.equivalence_classes = vec![EquivalenceClass {
        id: "disposition".into(),
        rationale: "one or two compartments".into(),
        members: vec![
            tuple(&[(Axis::Disposition, "one_compartment")]),
            tuple(&[(Axis::Disposition, "two_compartment")]),
            // A member no candidate reached resolves to nothing.
            tuple(&[(Axis::Disposition, "three_compartment")]),
        ],
    }];
    let ledger = Ledger::from_report(&report, &policy);
    assert_eq!(ledger.candidates.len(), report.ledger.len());
    for record in &report.ledger {
        assert_eq!(
            ledger.candidates[&record.candidate_id]
                .equivalence_class
                .as_deref(),
            Some("disposition"),
            "{}",
            record.candidate_id
        );
    }
    // Without the class, no candidate carries one.
    let plain = Ledger::from_report(&report, &small_request().policy);
    assert!(plain
        .candidates
        .values()
        .all(|e| e.equivalence_class.is_none()));
}

#[test]
fn a_thinning_arm_reads_a_fit_without_a_thinned_refit_as_not_evaluated() {
    let mut report = example_report();
    let policy = small_request().policy;
    let mut ledger = Ledger::from_report(&report, &policy);
    let ids: Vec<String> = report
        .ledger
        .iter()
        .map(|r| r.candidate_id.clone())
        .collect();
    assert_eq!(ids.len(), 2);
    // The second candidate's thinned refit is absent; a third, never fitted, candidate is in the
    // ledger only.
    report.ledger[1]
        .stages
        .stability
        .output
        .as_mut()
        .unwrap()
        .thinning = None;
    let mut unfitted = good(0.0);
    unfitted.fitted = false;
    unfitted.objective = None;
    ledger.candidates.insert("cand:zzz".into(), unfitted);
    let main = decide(&ledger, &policy);
    let spec = StabilitySpec {
        multistart: Some(MultistartSpec {
            starts: 1,
            seed: 13,
            chart_radius: 0.3,
        }),
        subject_folds: false,
        residual_marginalization: false,
        leave_one_proposal_out: false,
        time_window_thinning: Some(ThinningSpec {
            keep_every: 2,
            seed: 14,
        }),
    };
    let arms = arms(&report, &ledger, &policy, &spec, &main);
    assert_eq!(
        arms.iter().map(|a| a.label.as_str()).collect::<Vec<_>>(),
        vec!["multistart start 0", "time-window thinning"]
    );
    let thinning = &arms[1];
    assert_eq!(thinning.candidates_in_arm, 3);
    assert_eq!(
        thinning.decision.classification[&ids[1]],
        Classification::NotEvaluated
    );
    assert_eq!(
        thinning.decision.classification["cand:zzz"],
        Classification::NotEvaluated
    );
    assert_ne!(
        main.classification[&ids[1]],
        Classification::NotEvaluated,
        "the main decision read the fit"
    );
    // The first candidate's thinned refit is read: its objective, and its convergence (false).
    let first = &report.ledger[0]
        .stages
        .stability
        .output
        .as_ref()
        .unwrap()
        .thinning
        .as_ref()
        .unwrap();
    assert_eq!(first.converged, Some(false));
    assert!(matches!(
        &thinning.decision.classification[&ids[0]],
        Classification::Gated { failed_gates } if failed_gates.contains(&PolicyGate::Converged)
    ));
    // The never-fitted candidate is not evaluated in the multistart arm either.
    assert_eq!(
        arms[0].decision.classification["cand:zzz"],
        Classification::NotEvaluated
    );
}

#[test]
fn a_preferred_class_is_summarized_by_its_class_and_no_arm_leaves_the_decision_as_it_was() {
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
        &policy(),
    );
    let summary = summarize(&decision);
    assert_eq!(summary.outcome, "preferred");
    assert_eq!(summary.leader.as_deref(), Some("class:flat"));
    assert_eq!(summary.retained, vec!["cand:a", "cand:b"]);
    let applied = apply_stability(decision.clone(), &[], None);
    assert_eq!(applied, decision, "no arm, nothing to add or move");
}

#[test]
fn a_stability_refit_the_fitter_refuses_is_a_named_failure_and_no_objective() {
    let package = package_at("fixtures/one_compartment_oral_iov_formulation.model.json");
    let plan = package.compile().unwrap();
    assert!(
        plan.occasion_block.is_some(),
        "the fixture has an occasion-level block"
    );
    let (fingerprint, population) = base_events();
    let request = small_request();
    let config = request
        .objective
        .fit
        .config(request.objective.marginal_approximation);
    // No occasion-aware fitter is declared: every refit of this plan is refused.
    let settings = FitSettings {
        optimizer: request.objective.optimizer,
        config: &config,
        approximation: request.objective.marginal_approximation,
        uncertainty: &request.objective.uncertainty,
        held_out: &request.predictive.held_out,
        npde: &request.predictive.in_sample_npde,
        occasion: None,
        occasion_uncertainty: None,
        record_parameter_intervals: false,
    };
    let spec = StabilitySpec {
        multistart: Some(MultistartSpec {
            starts: 2,
            seed: 13,
            chart_radius: 0.3,
        }),
        time_window_thinning: Some(ThinningSpec {
            keep_every: 2,
            seed: 14,
        }),
        ..StabilitySpec::default()
    };
    let thinned = (population.clone(), 5, 7);
    let record = run_candidate(
        "cand:occasion",
        &plan,
        &population,
        Some(&thinned),
        &RuntimePolicy::default(),
        &settings,
        &spec,
        &fingerprint,
    );
    assert_eq!(record.status, StageStatus::Completed);
    let output = record.output.unwrap();
    let multistart = output.multistart.unwrap();
    assert_eq!(multistart.starts.len(), 2);
    assert_eq!(multistart.best_objective, None);
    for (index, start) in multistart.starts.iter().enumerate() {
        assert_eq!(start.start, index as u64);
        assert_eq!(start.objective, None);
        assert_eq!(start.converged, None);
        assert_eq!(
            start.start_coordinates.len(),
            plan.free_fixed_coordinates().len()
        );
        let failure = start.failure.as_ref().unwrap();
        assert_eq!(failure.candidate, "cand:occasion");
        assert_eq!(failure.stage, Stage::Stability);
        assert_eq!(failure.class, FailureClass::OptimizationNonconvergence);
        assert_eq!(failure.code, "start_fit_error");
        assert_eq!(
            failure.operator_or_objective,
            format!("multistart start {index}")
        );
        assert!(
            failure.message.contains("objective.occasion"),
            "{}",
            failure.message
        );
        assert!(!failure.partial_usable);
    }
    let thinning = output.thinning.unwrap();
    assert_eq!(
        (
            thinning.kept_observation_records,
            thinning.dropped_observation_records
        ),
        (5, 7)
    );
    assert_eq!(thinning.objective, None);
    let failure = thinning.failure.unwrap();
    assert_eq!(failure.code, "thinned_fit_error");
    assert_eq!(failure.operator_or_objective, "time_window_thinning");
    assert!(
        failure.message.contains("objective.occasion"),
        "{}",
        failure.message
    );
}

// ---- the intended use --------------------------------------------------------------------------

fn declaration(route: mantra_data::DoseAdministration) -> IntendedUseDeclaration {
    IntendedUseDeclaration {
        summary: IntendedUseSummary::TypicalPrediction,
        time: 4.0,
        dose: 100.0,
        route,
        practical_equivalence_ratio: 1.25,
        rationale: "the concentration a dosing decision reads".into(),
    }
}

fn base_events_document() -> mantra_data::CanonicalEventDocument {
    mantra_data::load_event_document(&std::fs::read(root().join(BASE_EVENTS)).unwrap())
        .unwrap()
        .document
}

#[test]
fn a_plausible_alternatives_decision_retains_its_leader_and_alternatives_on_the_intended_use() {
    let decision = decide(
        &ledger(
            vec![("cand:a", good(100.0)), ("cand:b", good(101.0))],
            vec![separated("cand:a", "cand:b", 20.0)],
        ),
        &policy(),
    );
    assert!(matches!(
        decision.outcome,
        DecisionOutcome::PlausibleAlternatives { .. }
    ));
    assert_eq!(
        mantra_screening::intended_use::retained_by(&decision),
        vec!["cand:a", "cand:b"]
    );
    let plan = mantra_model::load_model_package(&base_model_bytes())
        .unwrap()
        .package
        .compile()
        .unwrap();
    let plans = BTreeMap::from([
        ("cand:a".to_string(), plan.clone()),
        ("cand:b".to_string(), plan),
    ]);
    let events = base_events_document();
    let report = mantra_screening::intended_use::report(
        &declaration(mantra_data::DoseAdministration::Extravascular),
        &plans,
        &events,
        &[&decision],
        GenericOdeSolverPolicy::default(),
    );
    let value = report.values["cand:a"].value.unwrap();
    assert!(value > 0.0 && value.is_finite(), "{value}");
    assert_eq!(report.values["cand:b"].value, Some(value));
    let envelope = &report.retained[0];
    assert_eq!(envelope.retained, vec!["cand:a", "cand:b"]);
    assert_eq!(envelope.with_value, 2);
    assert_eq!(envelope.spread_ratio, Some(1.0));
    assert!(envelope.practically_equivalent);
}

#[test]
fn an_intended_use_the_model_cannot_predict_is_a_named_failure_and_no_equivalence() {
    let decision = decide(
        &ledger(
            vec![("cand:a", good(100.0)), ("cand:b", good(101.0))],
            vec![separated("cand:a", "cand:b", 20.0)],
        ),
        &policy(),
    );
    let plan = mantra_model::load_model_package(&base_model_bytes())
        .unwrap()
        .package
        .compile()
        .unwrap();
    let plans = BTreeMap::from([("cand:a".to_string(), plan)]);
    // The base declares an oral component: an intravenous dose is not one of its routes.
    let report = mantra_screening::intended_use::report(
        &declaration(mantra_data::DoseAdministration::Iv),
        &plans,
        &base_events_document(),
        &[&decision],
        GenericOdeSolverPolicy::default(),
    );
    let value = &report.values["cand:a"];
    assert_eq!(value.value, None);
    let failure = value.failure.as_deref().unwrap();
    assert!(
        failure.contains("intravenous bolus dose event") && failure.contains("does not accept it"),
        "{failure}"
    );
    assert!(
        !report.values.contains_key("cand:b"),
        "only fitted plans have values"
    );
    let envelope = &report.retained[0];
    assert_eq!(envelope.retained, vec!["cand:a", "cand:b"]);
    assert_eq!(envelope.with_value, 0);
    assert_eq!(envelope.minimum, None);
    assert_eq!(envelope.spread_ratio, None);
    assert!(!envelope.practically_equivalent);
}

#[test]
fn a_composition_that_does_not_flatten_is_a_refused_transform_naming_the_composition() {
    let mut request = composition_request(children());
    if let Construct::Composition { document, .. } = &mut request.proposals.disposition[1].construct
    {
        document.links[0].to.port.0 = "NO_SUCH_PORT".into();
    }
    let graph = dry_run(&base_model_bytes(), &request).unwrap();
    assert_eq!(graph.counts.enumerated, 2);
    assert_eq!(graph.counts.transform_refused, 1);
    let node = graph
        .node_for_tuple(&tuple(&[(Axis::Disposition, "pkpd")]))
        .unwrap();
    match &node.materialization {
        Materialization::TransformRefused { operation, message } => {
            assert_eq!(*operation, None);
            assert!(
                message.starts_with("composition pkpd-effect-emax: "),
                "{message}"
            );
            assert!(message.contains("NO_SUCH_PORT"), "{message}");
        }
        other => panic!("{other:?}"),
    }
    assert!(node.bytes.is_empty());
    // Nothing flattened, so the derivation records no composition.
    assert!(node.derivations[0].composition.is_none());
}

#[test]
fn a_geometrically_indeterminate_decision_retains_what_it_names() {
    let mut decision = decide(
        &ledger(
            vec![("cand:a", good(100.0)), ("cand:b", good(101.0))],
            vec![separated("cand:a", "cand:b", 20.0)],
        ),
        &policy(),
    );
    decision.outcome = DecisionOutcome::GeometricallyIndeterminate {
        retained: vec!["cand:b".into(), "cand:a".into()],
    };
    assert_eq!(
        mantra_screening::intended_use::retained_by(&decision),
        vec!["cand:b", "cand:a"]
    );
}
