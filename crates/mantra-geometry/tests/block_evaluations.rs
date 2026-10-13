//! Issue #283: a geometry analysis whose population objective was read at a conditional-mode
//! search that stopped short names the blocks, as the fitters' boundary diagnostics do, and
//! marks each probe branch read at one; an analysis whose searches converge says nothing new.
//!
//! The structured cases are `crates/support/indefinite_start.rs`'s ordinary blocks, every one of
//! whose Hessians keeps its factor, analysed under searches capped at one step; the single-level
//! case is the checked-in `validation/geometric_uncertainty` population, read the same way.

#[path = "../../support/indefinite_start.rs"]
mod indefinite_start;

use indefinite_start::{capped, LAYOUTS};
use mantra_data::{compile_events, load_event_document, SegmentedPopulation};
use mantra_geometry::{analyze_geometry, GeometryReport, GeometryRequest};
use mantra_information::InformationKind;
use mantra_model::{load_model_package, ModelPackage, RuntimePolicy};
use mantra_types::Status;

fn single_level() -> (ModelPackage, SegmentedPopulation) {
    let package = load_model_package(include_bytes!(
        "../../../validation/geometric_uncertainty/fixtures/positive_initial.model.json"
    ))
    .unwrap()
    .package;
    let events = load_event_document(include_bytes!(
        "../../../validation/geometric_uncertainty/fixtures/population.events.json"
    ))
    .unwrap();
    (package, compile_events(&events.document.records).unwrap())
}

/// Every model the issue covers, with how many blocks an evaluation has and a policy whose
/// searches converge on it.
fn models() -> Vec<(
    String,
    ModelPackage,
    SegmentedPopulation,
    usize,
    RuntimePolicy,
)> {
    let mut models: Vec<_> = LAYOUTS
        .iter()
        .map(|&layout| {
            (
                format!("{layout:?}"),
                indefinite_start::package(layout),
                indefinite_start::ordinary_population(layout),
                layout.blocks() - 1,
                capped(400),
            )
        })
        .collect();
    let (package, population) = single_level();
    let subjects = population.subjects.len();
    models.push((
        "single level".into(),
        package,
        population,
        subjects,
        RuntimePolicy::default(),
    ));
    models
}

/// The structured models take the fixed-effect information at latent zero; a plain model the
/// individual one, at eta zero. Neither reads a mode, so only the objective does.
fn analyse(
    package: &ModelPackage,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
) -> GeometryReport {
    let plan = package.compile().unwrap();
    let plain = plan.occasion_block.is_none() && plan.group_chain.is_empty();
    analyze_geometry(
        package,
        population,
        policy,
        &GeometryRequest {
            information_kind: if plain {
                InformationKind::IndividualExpectedFimAtEtaZero
            } else {
                InformationKind::FixedEffectExpectedFimAtLatentZero
            },
            ..GeometryRequest::default()
        },
    )
    .unwrap()
}

#[test]
fn an_analysis_read_at_a_search_that_stopped_short_names_the_blocks() {
    for (name, package, population, blocks, _) in models() {
        let report = analyse(&package, &population, &capped(1));
        let branches: Vec<_> = report
            .weak_direction_probes
            .iter()
            .flat_map(|probe| &probe.branches)
            .filter(|branch| branch.population_objective.is_some())
            .collect();
        assert!(!branches.is_empty(), "{name}: no probe branch has a value");
        for branch in &branches {
            assert_eq!(
                branch.unconverged_blocks.len(),
                blocks,
                "{name}: {branch:?}"
            );
        }
        let record = report.block_evaluations.as_ref().expect(&name);
        assert_eq!(record.total_blocks, blocks, "{name}");
        // The analysed point and every probe branch with a value.
        assert_eq!(
            record.block_evaluations,
            blocks * (1 + branches.len()),
            "{name}"
        );
        assert_eq!(
            record.unconverged_block_evaluations, record.block_evaluations,
            "{name}"
        );
        let sentence = &record.messages[0];
        assert!(
            sentence.contains(
                "had at least one unconverged conditional-mode search during an evaluation of \
                 the objective in this geometry analysis"
            ) && sentence.ends_with(&format!(
                "{blocks} of them are unconverged at the analysed point too"
            )),
            "{name}: {sentence}"
        );
        let diagnostic = report
            .diagnostics
            .iter()
            .find(|diagnostic| diagnostic.code == "laplace_block_search_unconverged")
            .unwrap_or_else(|| panic!("{name}: {:?}", report.diagnostics));
        assert_eq!(&diagnostic.message, sentence, "{name}");
        assert_eq!(diagnostic.status, Status::Warning, "{name}");
        assert_ne!(report.status, Status::Ok, "{name}");
    }
}

#[test]
fn an_analysis_whose_searches_converge_says_nothing_new() {
    for (name, package, population, _, policy) in models() {
        let report = serde_json::to_string(&analyse(&package, &population, &policy)).unwrap();
        for field in [
            "unconverged_blocks",
            "block_evaluations",
            "laplace_block_search_unconverged",
        ] {
            assert!(!report.contains(field), "{name}: {field}");
        }
    }
}
