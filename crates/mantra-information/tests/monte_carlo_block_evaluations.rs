//! Issue #283: a Monte Carlo score information whose replicates' scores were read at a
//! conditional-mode search that stopped short says so, by block and with the count, worded as
//! every other reader of a Laplace evaluation words it; with every search converged it says
//! nothing new.
//!
//! The structured cases simulate from `crates/support/indefinite_start.rs`'s ordinary blocks and
//! score under searches capped at one step; the single-level case the checked-in
//! `validation/geometric_uncertainty` model and design.

#[path = "../../support/indefinite_start.rs"]
mod indefinite_start;

use indefinite_start::{capped, Layout, LAYOUTS};
use mantra_data::{compile_events, load_event_document, SegmentedPopulation};
use mantra_information::{
    monte_carlo_group_chain_score_information, monte_carlo_group_occasion_score_information,
    monte_carlo_group_score_information, monte_carlo_occasion_score_information,
    monte_carlo_score_information, MonteCarloScoreInformation,
};
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};
use mantra_types::Result;

const SAMPLES: usize = 3;
const SEED: u64 = 283;

fn information(
    layout: Layout,
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
) -> Result<MonteCarloScoreInformation> {
    let estimate = match layout {
        Layout::Occasion => monte_carlo_occasion_score_information,
        Layout::Group => monte_carlo_group_score_information,
        Layout::GroupOccasion => monte_carlo_group_occasion_score_information,
        Layout::GroupChain => monte_carlo_group_chain_score_information,
    };
    estimate(plan, population, policy, SAMPLES, SEED)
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

/// Every scored block of every replicate stopped short: the record counts each, names every
/// block, and words the Monte Carlo information's own sentence, which has no reported point.
fn assert_reports_the_stopped_searches(
    information: &MonteCarloScoreInformation,
    blocks: usize,
    at: &str,
) {
    let record = information
        .block_evaluations
        .as_ref()
        .unwrap_or_else(|| panic!("{at}: no record"));
    assert_eq!(record.total_blocks, blocks, "{at}");
    assert!(record.unconverged_block_evaluations > 0, "{at}");
    assert_eq!(
        record.unconverged_block_evaluations, record.block_evaluations,
        "{at}: {record:?}"
    );
    let sentence = record
        .messages
        .iter()
        .find(|message| message.contains("unconverged conditional-mode search"))
        .unwrap_or_else(|| panic!("{at}: {:?}", record.messages));
    assert!(
        sentence.contains(
            "during an evaluation of a simulated replicate's score for the Monte Carlo \
             information"
        ) && sentence.ends_with("may be inexact"),
        "{at}: {sentence}"
    );
}

#[test]
fn a_replicate_scored_at_a_search_that_stopped_short_is_reported() {
    for layout in LAYOUTS {
        let plan = indefinite_start::plan(layout);
        let population = indefinite_start::ordinary_population(layout);
        let at = format!("{layout:?}");
        let stopped = information(layout, &plan, &population, &capped(1))
            .unwrap_or_else(|error| panic!("{at}: {error}"));
        assert_reports_the_stopped_searches(&stopped, layout.blocks() - 1, &at);
        let quiet = information(layout, &plan, &population, &capped(400)).unwrap();
        assert_eq!(quiet.block_evaluations, None, "{at}");
        assert!(!serde_json::to_string(&quiet)
            .unwrap()
            .contains("block_evaluations"));
    }
    let (plan, population) = single_level();
    let stopped =
        monte_carlo_score_information(&plan, &population, &capped(1), SAMPLES, SEED).unwrap();
    assert_reports_the_stopped_searches(&stopped, population.subjects.len(), "single level");
    let quiet =
        monte_carlo_score_information(&plan, &population, &RuntimePolicy::default(), SAMPLES, SEED)
            .unwrap();
    assert_eq!(quiet.block_evaluations, None, "single level");
}
