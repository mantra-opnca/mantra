//! An independent enumerator (issue #50): a recursive depth-first walk over a small Cartesian
//! model space with its own constraint predicate, its own materialization through the authoring
//! layer and its own hashing, compared with the production odometer on a space that holds an
//! adversarial exclusion, a catalog rule, a duplicate reached by two derivations, a no-op
//! transform, the base tuple and a compilation failure.

mod support;

use std::collections::BTreeMap;

use mantra_authoring::{apply_operations, Gate, TransformOperation};
use mantra_screening::{
    candidate_artifact, dry_run, Axis, Catalog, Materialization, Proposal, Proposals,
    ScreeningRequest,
};
use support::*;

/// The space: disposition {one, two, broken} x elimination {linear_base, mm} x residual
/// {combined, combined_again (no-op), proportional} x iiv {all, no_ka, no_ka_reordered}.
fn adversarial_request() -> ScreeningRequest {
    let mut request = small_request();
    let broken = operations_proposal(
        "broken_volume",
        "two_compartment",
        "a volume that reads an undeclared parameter: loads, does not compile",
        vec![TransformOperation::SetExpression {
            individual: "V_i".into(),
            expression: serde_json::from_value(serde_json::json!({"op": "fixed", "id": "NOPE"}))
                .unwrap(),
        }],
    );
    // Michaelis-Menten elimination on the oral base: the catalog excludes it beside a depot, and
    // the base's input is `base`, so the rule does not fire; its `excludes` on the proposal does.
    let mut mm = operations_proposal(
        "mm",
        "michaelis_menten",
        "saturable elimination",
        vec![TransformOperation::SetComponent {
            component: serde_json::from_value(serde_json::json!({
                "kind": "one_compartment_michaelis_menten", "id": "PK",
                "vmax": "CL_i", "km": "V_i", "volume": "V_i"
            }))
            .unwrap(),
        }],
    );
    mm.excludes = vec![mechanism_constraint(
        Axis::Disposition,
        &["two_compartment"],
    )];
    let combined_again = operations_proposal(
        "combined_again",
        "combined_normal",
        "the base error restated: a no-op",
        vec![TransformOperation::SetResidualError {
            endpoint: "DV".into(),
            likelihood: serde_json::json!({"kind": "combined_normal", "sigma_add": "SIGMA_ADD", "sigma_prop": "SIGMA_PROP"}),
            new_parameters: vec![],
        }],
    );
    let mut reordered = no_iiv_on_ka();
    reordered.id = "no_iiv_ka_reordered".into();
    reordered.rationale = "the same two operations in the other order".into();
    reordered.prespecified = false;
    if let mantra_screening::Construct::Operations { operations } = &mut reordered.construct {
        operations.reverse();
    }
    request.proposals = Proposals {
        disposition: vec![
            base_proposal("one_compartment", "base"),
            two_compartment(),
            broken,
        ],
        elimination: vec![base_proposal("linear", "base"), mm],
        residual: vec![
            base_proposal("combined", "base"),
            combined_again,
            proportional_residual(),
        ],
        iiv: vec![base_proposal("iiv_all", "base"), no_iiv_on_ka(), reordered],
        ..Proposals::default()
    };
    request
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
enum Outcome {
    Compiled(String),
    DoesNotCompile,
    NoOp,
    Infeasible,
}

/// The reference walk: depth first over the axes, each tuple materialized by applying every
/// chosen proposal's operations in order, then hashed.
fn reference_walk(
    base: &[u8],
    request: &ScreeningRequest,
    catalog: &Catalog,
) -> Vec<(String, Outcome)> {
    let axes: Vec<(Axis, &[Proposal])> = Axis::ALL
        .iter()
        .map(|a| (*a, request.proposals.on(*a)))
        .filter(|(_, p)| !p.is_empty())
        .collect();
    let mut out = Vec::new();
    let mut chosen: Vec<(Axis, &Proposal)> = Vec::new();
    walk(base, catalog, &axes, 0, &mut chosen, &mut out);
    out
}

fn walk<'a>(
    base: &[u8],
    catalog: &Catalog,
    axes: &[(Axis, &'a [Proposal])],
    depth: usize,
    chosen: &mut Vec<(Axis, &'a Proposal)>,
    out: &mut Vec<(String, Outcome)>,
) {
    if depth == axes.len() {
        let name = chosen
            .iter()
            .map(|(a, p)| format!("{}={}", a.word(), p.id))
            .collect::<Vec<_>>()
            .join(";");
        out.push((name, materialize_reference(base, catalog, chosen)));
        return;
    }
    for proposal in axes[depth].1 {
        chosen.push((axes[depth].0, proposal));
        walk(base, catalog, axes, depth + 1, chosen, out);
        chosen.pop();
    }
}

fn feasible(catalog: &Catalog, chosen: &[(Axis, &Proposal)]) -> bool {
    let mechanism = |axis: Axis| -> String {
        chosen
            .iter()
            .find(|(a, _)| *a == axis)
            .map_or("base".to_string(), |(_, p)| p.mechanism.clone())
    };
    let holds = |c: &mantra_screening::Constraint| match c {
        mantra_screening::Constraint::Proposal { id } => chosen.iter().any(|(_, p)| p.id == *id),
        mantra_screening::Constraint::Mechanism { axis, any_of } => {
            any_of.contains(&mechanism(*axis))
        }
    };
    chosen.iter().all(|(axis, p)| {
        let rules_ok = catalog.rules.iter().all(|rule| {
            if rule.axis != *axis || rule.mechanism != p.mechanism {
                return true;
            }
            let matched = rule.any_of.contains(&mechanism(rule.target_axis));
            match rule.kind {
                mantra_screening::RuleKind::Requires => matched,
                mantra_screening::RuleKind::Excludes => !matched,
            }
        });
        rules_ok && p.requires.iter().all(holds) && !p.excludes.iter().any(holds)
    })
}

fn materialize_reference(base: &[u8], catalog: &Catalog, chosen: &[(Axis, &Proposal)]) -> Outcome {
    if !feasible(catalog, chosen) {
        return Outcome::Infeasible;
    }
    let mut operations = Vec::new();
    for (_, p) in chosen {
        if let mantra_screening::Construct::Operations { operations: ops } = &p.construct {
            operations.extend(ops.iter().cloned());
        }
    }
    let package = mantra_model::load_model_package(base).unwrap().package;
    let bytes = if operations.is_empty() {
        serde_json::to_vec(&package).unwrap()
    } else {
        match apply_operations(
            &serde_json::to_vec(&package).unwrap(),
            &operations,
            Gate::Load,
        ) {
            Ok(t) => t.bytes,
            Err(e) if e.is_no_op() => return Outcome::NoOp,
            Err(e) => panic!("{e}"),
        }
    };
    let package: mantra_model::ModelPackage = serde_json::from_slice(&bytes).unwrap();
    match package.compile() {
        Ok(_) => Outcome::Compiled(package.semantic_hash().unwrap()),
        Err(_) => Outcome::DoesNotCompile,
    }
}

#[test]
fn the_production_enumerator_matches_an_independent_depth_first_walk() {
    let request = adversarial_request();
    let catalog = Catalog::v1();
    request.validate(&catalog).unwrap();
    let base = base_model_bytes();
    let reference = reference_walk(&base, &request, &catalog);
    let graph = dry_run(&base, &request).unwrap();
    assert_eq!(graph.counts.enumerated as usize, reference.len());
    assert_eq!(reference.len(), 3 * 2 * 3 * 3);

    // Every derivation of the production graph, in its canonical order, with its outcome.
    let mut production: Vec<(String, Outcome)> = Vec::new();
    for node in &graph.nodes {
        for d in &node.derivations {
            let outcome = match &node.materialization {
                Materialization::Compiled { semantic_hash, .. } => {
                    Outcome::Compiled(semantic_hash.clone())
                }
                Materialization::DoesNotCompile { .. } => Outcome::DoesNotCompile,
                Materialization::NoOpTransform => Outcome::NoOp,
                Materialization::Infeasible { .. } => Outcome::Infeasible,
                Materialization::TransformRefused { message, .. } => panic!("{message}"),
            };
            production.push((d.canonical(), outcome));
        }
    }
    let mut sorted_reference = reference.clone();
    sorted_reference.sort();
    production.sort();
    assert_eq!(production, sorted_reference);

    // The walk's first tuples are the odometer's first nodes: the same canonical order.
    let production_order: Vec<String> = graph
        .nodes
        .iter()
        .map(|n| n.derivations[0].canonical())
        .collect();
    let mut seen = std::collections::BTreeSet::new();
    let reference_order: Vec<String> = reference
        .iter()
        .filter(|(name, outcome)| {
            let key = match outcome {
                Outcome::Compiled(hash) => hash.clone(),
                _ => name.clone(),
            };
            seen.insert(key)
        })
        .map(|(name, _)| name.clone())
        .collect();
    assert_eq!(production_order, reference_order);

    // The adversarial cases are each present by name.
    let by_name: BTreeMap<String, Outcome> = reference.into_iter().collect();
    assert_eq!(
        by_name["disposition=two_compartment;elimination=mm;residual=combined;iiv=iiv_all"],
        Outcome::Infeasible,
        "the proposal's own excludes"
    );
    assert_eq!(
        by_name
            ["disposition=one_compartment;elimination=linear;residual=combined_again;iiv=iiv_all"],
        Outcome::NoOp
    );
    assert_eq!(
        by_name["disposition=broken_volume;elimination=linear;residual=combined;iiv=iiv_all"],
        Outcome::DoesNotCompile
    );
    // `one_compartment_michaelis_menten` does not declare the oral base's depot: it compiles or
    // not as the grammar says, and either way the walk and the odometer agree (asserted above).
    // The reordered IIV removal reaches the same package, and so does restating the base
    // residual error beside it (a no-op only on its own): one node, four derivations.
    let duplicate = graph
        .duplicate_classes
        .iter()
        .find(|c| {
            c.derivations.iter().any(|d| d.ends_with("iiv=no_iiv_ka"))
                && c.derivations
                    .iter()
                    .any(|d| d.ends_with("iiv=no_iiv_ka_reordered"))
        })
        .expect("the reordered removal is a duplicate class");
    assert_eq!(
        duplicate.derivations.len(),
        4,
        "{:?}",
        duplicate.derivations
    );
    let node = graph.node(&duplicate.candidate_id).unwrap();
    assert!(node.derivations[0].prespecified);
    assert!(!node.derivations[1].prespecified);
    let infeasible = graph
        .nodes
        .iter()
        .filter(|n| matches!(n.materialization, Materialization::Infeasible { .. }))
        .count();
    assert_eq!(graph.counts.infeasible as usize, infeasible);
    assert!(
        graph.counts.infeasible > 0 && graph.counts.no_op > 0 && graph.counts.does_not_compile > 0
    );
    // The catalog's own rule fires beside the proposal's `excludes` on the same tuple: both are
    // recorded, by source, and the reference predicate agrees (asserted above).
    let rule_hit = graph.nodes.iter().find_map(|n| match &n.materialization {
        Materialization::Infeasible { violated } => violated
            .iter()
            .find(|v| v.source == "catalog_rule")
            .map(|v| (v.proposal.clone(), v.detail.clone(), violated.len())),
        _ => None,
    });
    let (proposal, detail, violations) = rule_hit.expect("the michaelis_menten rule fires");
    assert_eq!(proposal, "mm");
    assert!(
        detail.contains("excludes two_compartment|three_compartment on disposition"),
        "{detail}"
    );
    assert_eq!(
        violations, 2,
        "the catalog rule and the proposal's excludes"
    );
}

/// The ledger of a screening over the adversarial space (issue #50): one record per node of the
/// graph, each duplicate keeping every derivation that reached it, each compiled record's semantic
/// hash the hash of the package the run emitted for it, and every candidate that was not
/// evaluated (infeasible, no-op, not compiling, beam-pruned) present with its stages `not_run` by
/// the reason. The beam keeps the evaluation to one candidate.
#[test]
fn the_ledger_keeps_every_derivation_and_the_hash_of_every_emitted_package() {
    use mantra_data::load_event_document;
    use mantra_model::RuntimePolicy;
    use mantra_screening::{screen, Runtime, SearchPlan, StageStatus};

    let mut request = adversarial_request();
    request.search = SearchPlan::Bounded {
        max_candidates: 54,
        beam: Some(1),
    };
    request.objective.fit.max_iterations = 5;
    request.predictive.in_sample_npde.replicates = 5;
    request.stability.multistart = None;
    let base = base_model_bytes();
    let graph = dry_run(&base, &request).unwrap();
    let bytes = std::fs::read(root().join(BASE_EVENTS)).unwrap();
    let events = load_event_document(&bytes).unwrap().document;
    let (_, population) = base_events();
    let screened = screen(
        &base,
        &events,
        &population,
        &request,
        &RuntimePolicy::default(),
        &Runtime::default(),
    )
    .unwrap();
    let report = &screened.report;
    assert_eq!(report.ledger.len(), graph.nodes.len());
    for (record, node) in report.ledger.iter().zip(&graph.nodes) {
        assert_eq!(record.candidate_id, node.candidate_id);
        assert_eq!(
            record.derivations, node.derivations,
            "{}",
            record.candidate_id
        );
        match &record.materialization {
            Materialization::Compiled { semantic_hash, .. } => {
                let path = candidate_artifact(&record.candidate_id, "model");
                let emitted = mantra_model::load_model_package(&screened.artifacts[&path])
                    .unwrap()
                    .package
                    .semantic_hash()
                    .unwrap();
                assert_eq!(&emitted, semantic_hash, "{path}");
                assert_eq!(record.semantic_hash.as_deref(), Some(emitted.as_str()));
                assert!(
                    record.candidate_id.ends_with(&emitted[..16]),
                    "{} is not named by its hash",
                    record.candidate_id
                );
            }
            other => {
                assert!(record.semantic_hash.is_none() || other.semantic_hash().is_some());
                assert_eq!(record.stages.objective.status, StageStatus::NotRun);
                assert!(!screened
                    .artifacts
                    .contains_key(&candidate_artifact(&record.candidate_id, "model")));
            }
        }
    }
    for class in &graph.duplicate_classes {
        let record = report
            .ledger
            .iter()
            .find(|r| r.candidate_id == class.candidate_id)
            .unwrap();
        let canonical: Vec<String> = record.derivations.iter().map(|d| d.canonical()).collect();
        assert_eq!(canonical, class.derivations, "{}", class.candidate_id);
        assert!(record.derivations.len() >= 2);
    }
    assert!(graph
        .duplicate_classes
        .iter()
        .any(|c| c.derivations.len() == 4));
    let evaluated = report
        .ledger
        .iter()
        .filter(|r| r.stages.objective.status != StageStatus::NotRun)
        .count();
    assert_eq!(evaluated, 1, "the beam evaluates one candidate");
    assert_eq!(
        report.denominators.beam_pruned,
        report.denominators.feasible - 1
    );
}
