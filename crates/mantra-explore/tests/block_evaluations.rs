//! Issue #283: a point of a surface exploration whose value was read at a conditional-mode search
//! that stopped short is marked, counted and named in the report; a run whose searches converge
//! says nothing new.
//!
//! The structured cases are `crates/support/indefinite_start.rs`'s ordinary blocks, every one of
//! whose Hessians keeps its factor, explored under searches capped at one step; the single-level
//! case is the checked-in `validation/geometric_uncertainty` population, read the same way.

#[path = "../../support/indefinite_start.rs"]
mod indefinite_start;

use indefinite_start::{capped, Layout, LAYOUTS};
use mantra_data::{compile_events, load_event_document, SegmentedPopulation};
use mantra_explore::*;
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};
use serde_json::{json, Value};

fn lineage() -> Lineage {
    Lineage {
        model_sha256: "m".into(),
        events_sha256: "e".into(),
        request_sha256: "r".into(),
        runtime_policy_sha256: "p".into(),
        engine_version: "test".into(),
    }
}

fn request(axis: &str, nuisance: Value) -> ExplorationRequest {
    serde_json::from_value(json!({
        "schema_version": "mantra.surface-exploration-request/v1alpha1",
        "anchor": {"kind": "model"},
        "axes": [{"coordinate": axis, "range": {"kind": "chart_offset_from_anchor",
                                                  "min": -0.2, "max": 0.2}}],
        "nuisance_treatment": nuisance,
        "evaluands": [{"id": "population_nll", "kind": "laplace_continuous_observed_nll"}],
        "design": {"kind": "tensor_grid", "points_per_axis": 3},
        "summaries": [],
    }))
    .unwrap()
}

fn treatments() -> [(Value, &'static str); 2] {
    [
        (json!({"kind": "held_at_anchor"}), "held at the anchor"),
        (
            json!({"kind": "profiled", "profile": {"max_iterations": 3}}),
            "profiled",
        ),
    ]
}

fn single_level() -> (ExecutableModelPlan, SegmentedPopulation) {
    let plan = load_model_package(include_bytes!(
        "../../../validation/geometric_uncertainty/fixtures/positive_initial.model.json"
    ))
    .unwrap()
    .package
    .compile()
    .unwrap();
    let events = load_event_document(include_bytes!(
        "../../../validation/geometric_uncertainty/fixtures/population.events.json"
    ))
    .unwrap();
    (plan, compile_events(&events.document.records).unwrap())
}

/// Every surface the issue covers: the four structured layouts and the single level, with how
/// many blocks each evaluation has and the chart coordinate of clearance.
fn surfaces() -> Vec<(
    String,
    ExecutableModelPlan,
    SegmentedPopulation,
    usize,
    &'static str,
)> {
    let mut surfaces: Vec<_> = LAYOUTS
        .iter()
        .map(|&layout| {
            (
                format!("{layout:?}"),
                indefinite_start::plan(layout),
                indefinite_start::ordinary_population(layout),
                layout.blocks() - 1,
                "CL",
            )
        })
        .collect();
    let (plan, population) = single_level();
    let subjects = population.subjects.len();
    surfaces.push(("single level".into(), plan, population, subjects, "log_CL"));
    surfaces
}

#[test]
fn a_point_read_at_a_search_that_stopped_short_is_marked_and_counted() {
    for (name, plan, population, blocks, axis) in surfaces() {
        for (nuisance, treatment) in treatments() {
            let at = format!("{name}, {treatment}");
            let exploration = run_exploration(
                &plan,
                &population,
                &request(axis, nuisance),
                &capped(1),
                lineage(),
            )
            .unwrap_or_else(|error| panic!("{at}: {error}"));
            let evaluated: Vec<&PointRecord> = exploration
                .points
                .iter()
                .filter(|point| point.value.is_some())
                .collect();
            assert!(!evaluated.is_empty(), "{at}");
            for point in &evaluated {
                assert_eq!(point.unconverged_blocks.len(), blocks, "{at}: {point:?}");
            }
            let report = &exploration.report;
            assert_eq!(
                report.denominators.unconverged_points,
                evaluated.len(),
                "{at}"
            );
            assert_eq!(report.anchor.unconverged_blocks.len(), blocks, "{at}");
            let record = report.block_evaluations.as_ref().expect(&at);
            assert_eq!(record.total_blocks, blocks, "{at}");
            // The anchor and each evaluated point.
            assert_eq!(
                record.block_evaluations,
                blocks * (1 + evaluated.len()),
                "{at}"
            );
            assert_eq!(
                record.unconverged_block_evaluations, record.block_evaluations,
                "{at}"
            );
            assert!(
                record.messages[0].contains(
                    "during the evaluation of the objective behind the anchor or a point of this \
                     exploration"
                ),
                "{at}: {:?}",
                record.messages
            );
            assert!(
                record.messages[0].ends_with(&format!(
                    "{blocks} of them are unconverged at the anchor too"
                )),
                "{at}: {:?}",
                record.messages
            );
            // The point table carries the marks.
            let table = point_table_ndjson(&exploration.header, &exploration.points).unwrap();
            assert!(table.contains("\"unconverged_blocks\""), "{at}");
        }
    }
}

#[test]
fn a_run_whose_searches_converge_says_nothing_new() {
    for (name, plan, population, _, axis) in surfaces() {
        for (nuisance, treatment) in treatments() {
            let at = format!("{name}, {treatment}");
            let policy = if name == "single level" {
                RuntimePolicy::default()
            } else {
                capped(400)
            };
            let exploration = run_exploration(
                &plan,
                &population,
                &request(axis, nuisance),
                &policy,
                lineage(),
            )
            .unwrap_or_else(|error| panic!("{at}: {error}"));
            let report = serde_json::to_string(&exploration.report).unwrap();
            let table = point_table_ndjson(&exploration.header, &exploration.points).unwrap();
            for field in [
                "unconverged_blocks",
                "unconverged_points",
                "block_evaluations",
            ] {
                assert!(!report.contains(field), "{at}: {field}");
                assert!(!table.contains(field), "{at}: {field}");
            }
        }
    }
}

/// A directional profile reads its points through a rotated frame; the marks are found in the
/// model's chart, where the objective was evaluated.
#[test]
fn a_directional_profile_marks_its_points_through_its_frame() {
    let layout = Layout::Group;
    let blocks = layout.blocks() - 1;
    let request = DirectionalProfileRequest {
        schema_version: DIRECTIONAL_PROFILE_REQUEST_SCHEMA.into(),
        direction: vec![DirectionComponent {
            coordinate: "CL".into(),
            component: 1.0,
        }],
        half_range: 0.2,
        points_per_side: 1,
        profile: ProfilePolicy {
            max_iterations: 3,
            ..ProfilePolicy::default()
        },
        marginal_approximation: Default::default(),
    };
    let run = |policy: &RuntimePolicy| {
        run_directional_profile(
            &indefinite_start::plan(layout),
            &indefinite_start::ordinary_population(layout),
            &request,
            policy,
            lineage(),
        )
        .unwrap()
    };
    let profile = run(&capped(1));
    assert_eq!(profile.points.len(), 3);
    for point in &profile.points {
        assert_eq!(point.unconverged_blocks.len(), blocks, "{point:?}");
    }
    assert_eq!(profile.denominators.unconverged_points, 3);
    assert_eq!(
        profile.block_evaluations.as_ref().unwrap().total_blocks,
        blocks
    );
    let quiet = serde_json::to_string(&run(&capped(400))).unwrap();
    assert!(!quiet.contains("unconverged"), "{quiet}");
    assert!(!quiet.contains("block_evaluations"), "{quiet}");
}
