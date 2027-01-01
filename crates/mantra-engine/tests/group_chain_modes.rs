//! Issue #512: the modes document of a model with nested group tiers.
//!
//! Where each study has one site, the two sites' and studies' effects enter as one sum, and the
//! Laplace value of the two-tier model is exactly that of a model with one tier whose variance is
//! the sum of theirs: the direction that leaves the sum alone carries the prior only. The one-tier
//! model is evaluated by another search, so a lost tier, a prior counted once per member or a mode
//! given to the wrong tier fails here.

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_engine::group_occasion_population::{
    evaluate_population_group_aware, evaluate_population_group_chain_aware, GroupModesEvaluation,
    GroupOccasionPopulationSettings,
};
use mantra_engine::output_trace::{compute_output_traces, EvaluationArtifact, OutputTraceInputs};
use mantra_model::{load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy};
use mantra_types::math;
use serde_json::{json, Value};

const TIERS: &str =
    include_str!("../../../validation/r_cli_parity/fixtures/group_chain.model.json");
const EVENTS: &str =
    include_str!("../../../validation/r_cli_parity/fixtures/group_chain.events.json");

fn compile(model: &Value) -> ExecutableModelPlan {
    load_model_package(&serde_json::to_vec(model).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn population(events: &Value) -> SegmentedPopulation {
    let document = load_event_document(&serde_json::to_vec(events).unwrap())
        .unwrap()
        .document;
    compile_event_document(&document).unwrap()
}

fn settings() -> GroupOccasionPopulationSettings {
    GroupOccasionPopulationSettings {
        tolerance: 1e-10,
        max_iterations: 500,
        generic_ode_solver: GenericOdeSolverPolicy::default(),
        capture_failures: false,
    }
}

/// The events of the first site of each study.
fn one_site_a_study() -> Value {
    let mut events: Value = serde_json::from_str(EVENTS).unwrap();
    let sites: Vec<(Value, String)> = events["records"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|r| r["covariate"] == "SITE")
        .map(|r| (r["subject"].clone(), r["value"].as_str().unwrap().into()))
        .collect();
    events["records"].as_array_mut().unwrap().retain(|record| {
        sites
            .iter()
            .any(|(subject, site)| *subject == record["subject"] && site.ends_with("S0"))
    });
    events
}

#[test]
fn two_tiers_with_one_site_a_study_are_one_tier_with_the_summed_variance() {
    let document: Value = serde_json::from_str(TIERS).unwrap();
    let plan = compile(&document);
    let events = population(&one_site_a_study());
    let nested = evaluate_population_group_chain_aware(&plan, &events, &settings())
        .and_then(|evaluation| evaluation.modes(&plan))
        .unwrap();

    let mut summed = document;
    let science = &mut summed["scientific_model"];
    let effects = science["random_effects"].as_array_mut().unwrap();
    effects.retain(|block| block["id"] != "IOG_SITE");
    effects[1]["covariance"] = json!([[0.12]]);
    science["individual_parameters"][0]["expression"]["args"][1]["arg"]["args"]
        .as_array_mut()
        .unwrap()
        .retain(|arg| arg["id"] != "KAPPA_SITE");
    let summed = compile(&summed);
    let single = evaluate_population_group_aware(&summed, &events, &settings(), None, None)
        .and_then(|evaluation| evaluation.modes(&summed))
        .unwrap();

    let (a, b) = (nested.objective.unwrap(), single.objective.unwrap());
    assert!((a - b).abs() <= 1e-9 * b.abs(), "{a} vs {b}");
    assert_eq!(nested.groups.len(), 3);
    for (two, one) in nested.groups.iter().zip(&single.groups) {
        assert_eq!(two.group_label, one.group_label);
        let [site] = two.nested_groups.as_slice() else {
            panic!("one site a study")
        };
        assert_eq!(site.covariate.0, "SITE");
        // The prior alone divides the sum: in proportion to the variances.
        let total = one.group[0];
        assert!((two.group[0] - 0.75 * total).abs() < 1e-8, "{two:?}");
        assert!((site.group[0] - 0.25 * total).abs() < 1e-8, "{two:?}");
        for (member, alone) in two.subjects.iter().zip(&one.subjects) {
            assert_eq!(member.nested_groups[0].group_label, site.group_label);
            assert!((member.latent[0] - alone.latent[0]).abs() < 1e-8);
        }
    }
    let decomposition = nested.objective_decomposition.as_deref().unwrap();
    assert!(
        decomposition
            .reconciliation
            .as_ref()
            .unwrap()
            .within_tolerance,
        "{decomposition:?}"
    );
}

/// Each subject's clearance at the modes is its own tiers' effects', and the document says the
/// same after it is written and read, at any thread count.
#[test]
fn outputs_read_every_tier_of_a_members_own_groups() {
    let document: Value = serde_json::from_str(TIERS).unwrap();
    let plan = compile(&document);
    let events = population(&serde_json::from_str(EVENTS).unwrap());
    let written = |threads| {
        mantra_exec::scope(Some(threads), || {
            let modes = evaluate_population_group_chain_aware(&plan, &events, &settings())
                .and_then(|evaluation| evaluation.modes(&plan))
                .unwrap();
            serde_json::to_string(&modes).unwrap()
        })
        .unwrap()
    };
    let text = written(1);
    assert!(text == written(2) && text == written(8));
    let modes: GroupModesEvaluation = serde_json::from_str(&text).unwrap();
    assert!(modes
        .groups
        .iter()
        .all(|group| group.nested_groups.len() == 2));

    let request = serde_json::from_value(json!({
        "schema_version": "mantra.output-trace-request/v1alpha1",
        "context": {"kind": "conditional_modes", "source": "population_evaluation"},
        "schedule": {"kind": "times", "values": [1.0], "event_side": "after"},
        "row_quantities": [{"id": "CL", "source": {"kind": "individual_parameter", "parameter": "CL_i"}}],
        "run_quantities": [{"id": "OBJ", "source": {"kind": "population_objective"}}]
    }))
    .unwrap();
    let inputs = |modes| OutputTraceInputs {
        model_hash: "m".into(),
        event_fingerprint: "e".into(),
        solver: GenericOdeSolverPolicy::default(),
        threads: 1,
        evaluation: Some(EvaluationArtifact {
            evaluation: modes,
            model_hash: None,
            event_fingerprint: None,
        }),
    };
    let report = compute_output_traces(&plan, &events, &request, &inputs((&modes).into())).unwrap();
    assert!(!report.rows.is_empty());
    let typical = document["scientific_model"]["parameters"][0]["value"]
        .as_f64()
        .unwrap();
    for row in &report.rows {
        let (group, member) = modes
            .groups
            .iter()
            .find_map(|g| {
                let member = g.subjects.iter().find(|m| m.subject.0 == row.subject)?;
                Some((g, member))
            })
            .unwrap();
        // The fixture names a subject t<study>s<site>m<member>, and a site by both.
        let site = group
            .nested_groups
            .iter()
            .find(|nested| nested.group_label.to_lowercase() == row.subject[..4])
            .unwrap();
        let expected = typical * math::exp(member.latent[0] + site.group[0] + group.group[0]);
        let value = row.values[0].value.unwrap();
        assert!((value - expected).abs() < 1e-12 * expected, "{row:?}");
    }
    assert_eq!(report.run_values[0].value, modes.objective);

    // Modes of another model have no place for a tier's effects.
    let mut lost = modes.clone();
    for group in &mut lost.groups {
        group.nested_groups.clear();
    }
    let refused = compute_output_traces(&plan, &events, &request, &inputs((&lost).into())).unwrap();
    assert_eq!(refused.failed_subjects, events.subjects.len());
    assert!(
        refused
            .failures
            .iter()
            .all(|failure| failure.message.contains("`SITE` effects")),
        "{:?}",
        refused.failures[0]
    );
}
