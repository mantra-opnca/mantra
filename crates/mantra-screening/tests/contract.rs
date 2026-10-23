//! The screening request and candidate-graph contracts (issue #50): unknown fields are refused,
//! documents round-trip canonically, the typed model space refuses arbitrary patching, and the
//! committed fixture is what the test helper generates.

mod support;

use mantra_authoring::TransformOperation;
use mantra_screening::{
    dry_run, Axis, CandidateGraph, Catalog, Construct, Materialization, ReferenceChoice,
    ScreeningRequest, SearchPlan,
};
use serde_json::{json, Value};
use support::*;

type Mutation = Box<dyn Fn(&mut ScreeningRequest)>;

fn pretty(value: &impl serde::Serialize) -> Vec<u8> {
    let mut bytes = serde_json::to_vec_pretty(value).unwrap();
    bytes.push(b'\n');
    bytes
}

#[test]
fn the_committed_small_request_is_what_the_helper_generates() {
    let request = small_request();
    request.validate(&Catalog::v1()).unwrap();
    let path = root().join("fixtures/screening/simple_small.screening-request.json");
    let expected = pretty(&request);
    if std::env::var_os("MANTRA_WRITE_SCREENING_FIXTURES").is_some() {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, &expected).unwrap();
    }
    let committed = std::fs::read(&path).unwrap_or_default();
    assert!(
        committed == expected,
        "fixtures/screening/simple_small.screening-request.json differs from the helper's request; \
         regenerate with MANTRA_WRITE_SCREENING_FIXTURES=1"
    );
    let reloaded: ScreeningRequest = serde_json::from_slice(&committed).unwrap();
    assert_eq!(reloaded, request);
}

#[test]
fn the_request_round_trips_canonically_and_refuses_unknown_fields() {
    let request = small_request();
    let value = serde_json::to_value(&request).unwrap();
    let back: ScreeningRequest = serde_json::from_value(value.clone()).unwrap();
    assert_eq!(back, request);
    assert_eq!(serde_json::to_value(&back).unwrap(), value);

    for (path, extra) in [
        (vec![], "search_policy"),
        (vec!["base"], "runtime_threads"),
        (vec!["proposals", "disposition", "1"], "beam_weight"),
        (vec!["policy"], "universal_tolerance"),
        (vec!["predictive", "held_out"], "warm_start"),
    ] {
        let mut broken = value.clone();
        let mut cursor = &mut broken;
        for key in &path {
            cursor = match key.parse::<usize>() {
                Ok(index) => &mut cursor[index],
                Err(_) => &mut cursor[*key],
            };
        }
        cursor[extra] = json!(1);
        let error = serde_json::from_value::<ScreeningRequest>(broken).unwrap_err();
        assert!(
            error.to_string().contains("unknown field"),
            "{path:?}.{extra}: {error}"
        );
    }
}

#[test]
fn a_json_patch_is_not_a_screening_operation() {
    let mut request = small_request();
    request.proposals.disposition[1].construct = Construct::Operations {
        operations: vec![TransformOperation::JsonPatch {
            patch: vec![json!({"op": "remove", "path": "/scientific_model/random_effects/0"})],
        }],
    };
    let error = request.validate(&Catalog::v1()).unwrap_err().to_string();
    assert!(
        error.contains("json_patch is not a screening operation"),
        "{error}"
    );
}

#[test]
fn an_operation_outside_its_mechanism_is_refused_by_name() {
    let mut request = small_request();
    // `remove_random_effect` is not an operation of the `two_compartment` mechanism.
    request.proposals.disposition[1].construct = Construct::Operations {
        operations: vec![TransformOperation::RemoveRandomEffect {
            effect: "ETA_KA".into(),
        }],
    };
    let error = request.validate(&Catalog::v1()).unwrap_err().to_string();
    assert!(
        error.contains("remove_random_effect is not an operation of mechanism two_compartment"),
        "{error}"
    );
}

#[test]
fn the_request_refusals_are_named() {
    let catalog = Catalog::v1();
    let cases: Vec<(&str, Mutation)> = vec![
        ("catalog", Box::new(|r| r.catalog.version = 2)),
        (
            "sha256",
            Box::new(|r| r.catalog.sha256 = Some("00".repeat(32))),
        ),
        (
            "proposes nothing",
            Box::new(|r| r.proposals = Default::default()),
        ),
        (
            "declared twice",
            Box::new(|r| r.proposals.residual[1].id = "combined".into()),
        ),
        (
            "which the catalog does not list",
            Box::new(|r| r.proposals.disposition[1].mechanism = "four_compartment".into()),
        ),
        (
            "must be pre_fit_design",
            Box::new(|r| r.local_geometry.identifiability = post_fit_identifiability()),
        ),
        (
            "must be post_fit",
            Box::new(|r| r.population_geometry.identifiability = pre_fit_identifiability()),
        ),
        (
            "must contain fitted",
            Box::new(|r| r.population_geometry.evaluation_points.clear()),
        ),
        (
            "folds must be at least 2",
            Box::new(|r| r.predictive.held_out.folds = 1),
        ),
        (
            "search.max_candidates",
            Box::new(|r| {
                r.search = SearchPlan::Bounded {
                    max_candidates: 0,
                    beam: None,
                }
            }),
        ),
        (
            "not negative",
            Box::new(|r| r.policy.objective_margin = -1.0),
        ),
        (
            "must name ConditionEigenvalueOnly",
            Box::new(|r| r.policy.baselines.pop().map(|_| ()).unwrap_or(())),
        ),
        (
            "which is not declared there",
            Box::new(|r| {
                r.policy.reference = ReferenceChoice::Candidate {
                    axes: tuple(&[(Axis::Disposition, "three_compartment")]),
                }
            }),
        ),
        (
            "declares no base proposal",
            Box::new(|r| {
                r.proposals.residual.remove(0);
            }),
        ),
        (
            "is not implemented",
            Box::new(|r| r.policy.id = "another_policy".into()),
        ),
    ];
    let mut version_two = small_request();
    version_two.policy.preset = Some(mantra_screening::PolicyPreset::V2);
    version_two
        .validate(&catalog)
        .expect("preset v2 is implemented");
    for (expected, mutate) in cases {
        let mut request = small_request();
        mutate(&mut request);
        let error = request.validate(&catalog).unwrap_err().to_string();
        assert!(
            error.contains(expected),
            "expected '{expected}', got: {error}"
        );
    }
}

#[test]
fn the_request_hash_ignores_the_runtime_reference_only() {
    let mut request = small_request();
    let hash = request.hash().unwrap();
    request.runtime = Some(mantra_screening::RuntimeReference {
        runtime_policy: Some("policy.json".into()),
        limits: Default::default(),
    });
    assert_eq!(request.hash().unwrap(), hash);
    request.policy.objective_margin += 1.0;
    assert_ne!(request.hash().unwrap(), hash);
}

#[test]
fn the_dry_run_enumerates_the_small_space() {
    let request = small_request();
    let graph = dry_run(&base_model_bytes(), &request).unwrap();
    assert_eq!(graph.counts.enumerated, 8);
    assert_eq!(graph.counts.compiled, 8);
    assert_eq!(graph.counts.unique_compiled, 8);
    assert!(graph.duplicate_classes.is_empty());
    assert_eq!(graph.base_semantic_hash, base_model_hash());
    let base = graph.base_node().unwrap();
    assert_eq!(
        base.materialization.semantic_hash(),
        Some(base_model_hash().as_str())
    );
    assert!(base.derivations[0].operations.is_empty());
    // Canonical order: disposition slowest, iiv fastest.
    let first: Vec<String> = graph.nodes[..4]
        .iter()
        .map(|n| n.derivations[0].canonical())
        .collect();
    assert_eq!(
        first,
        vec![
            "disposition=one_compartment;residual=combined;iiv=iiv_all",
            "disposition=one_compartment;residual=combined;iiv=no_iiv_ka",
            "disposition=one_compartment;residual=proportional;iiv=iiv_all",
            "disposition=one_compartment;residual=proportional;iiv=no_iiv_ka",
        ]
    );
    let two = graph
        .node_for_tuple(&tuple(&[(Axis::Disposition, "two_compartment")]))
        .unwrap();
    assert!(two.derivations[0].diff.is_some());
    assert_eq!(two.derivations[0].operations.len(), 1);
    assert_eq!(graph.resource_estimate.fits_main, 8);
    assert_eq!(graph.resource_estimate.fits_held_out, 32);
    assert_eq!(graph.resource_estimate.fits_multistart, 16);
    assert_eq!(graph.resource_estimate.information_evaluations, 16);
    // The graph document carries no package bytes and round-trips.
    let value: Value = serde_json::to_value(&graph).unwrap();
    assert!(value["nodes"][0].get("bytes").is_none());
    let back: CandidateGraph = serde_json::from_value(value.clone()).unwrap();
    assert_eq!(serde_json::to_value(&back).unwrap(), value);
    assert!(!graph.nodes[0].bytes.is_empty());
    assert!(back.nodes[0].bytes.is_empty());
}

#[test]
fn the_committed_small_candidate_graph_is_the_dry_run() {
    let graph = dry_run(&base_model_bytes(), &small_request()).unwrap();
    let path = root().join("fixtures/screening/simple_small.candidate-graph.json");
    let expected = pretty(&graph);
    if std::env::var_os("MANTRA_WRITE_SCREENING_FIXTURES").is_some() {
        std::fs::write(&path, &expected).unwrap();
    }
    let committed = std::fs::read(&path).unwrap_or_default();
    assert!(
        committed == expected,
        "fixtures/screening/simple_small.candidate-graph.json differs from the dry run; regenerate \
         with MANTRA_WRITE_SCREENING_FIXTURES=1"
    );
}

#[test]
fn a_base_package_that_is_not_the_pinned_one_is_refused() {
    let mut request = small_request();
    request.base.model_semantic_hash = "ab".repeat(32);
    let error = dry_run(&base_model_bytes(), &request)
        .unwrap_err()
        .to_string();
    assert!(error.contains("the request pins"), "{error}");
}

#[test]
fn a_bounded_search_refuses_a_space_larger_than_its_limit() {
    let mut request = small_request();
    request.search = SearchPlan::Bounded {
        max_candidates: 4,
        beam: None,
    };
    let error = dry_run(&base_model_bytes(), &request)
        .unwrap_err()
        .to_string();
    assert!(error.contains("enumerate 8 tuples"), "{error}");
    request.search = SearchPlan::Bounded {
        max_candidates: 8,
        beam: Some(3),
    };
    let graph = dry_run(&base_model_bytes(), &request).unwrap();
    assert_eq!(graph.counts.enumerated, 8);
}

#[test]
fn every_materialization_outcome_serializes_under_its_own_name() {
    for (m, word) in [
        (
            Materialization::Compiled {
                semantic_hash: "x".into(),
                compilation_notices: vec![],
            },
            "compiled",
        ),
        (
            Materialization::DoesNotCompile {
                semantic_hash: None,
                error: "e".into(),
            },
            "does_not_compile",
        ),
        (
            Materialization::TransformRefused {
                operation: Some(0),
                message: "m".into(),
            },
            "transform_refused",
        ),
        (Materialization::NoOpTransform, "no_op_transform"),
        (
            Materialization::Infeasible { violated: vec![] },
            "infeasible",
        ),
    ] {
        assert_eq!(m.word(), word);
        assert_eq!(serde_json::to_value(&m).unwrap()["outcome"], json!(word));
    }
}
