//! Issue #276: a structured fit that passed through a block whose latent Hessian was damped, or
//! whose mode search stopped short, says so in its result, for each of the four fitters.
//!
//! The population is `crates/support/indefinite_start.rs`'s: with mode searches capped at one
//! step, one block's search stops where its Hessian has the eigenvalue -0.317 in closed form,
//! although the Hessian is positive definite where the search starts and at the mode. A fit of
//! no iterations reports that point, and the audit of issue #271, which reads an undamped factor
//! of its own, says the block is not positive definite there: the construction is what it claims.
//! A fit of thirty iterations walks the block out of the indefinite region, one capped step per
//! evaluation, and reports a point where the same audit finds it positive definite. Nothing at
//! that point says the fit ever stood on a regularised block; its record of evaluations does.

#[path = "../../support/indefinite_start.rs"]
mod indefinite_start;

use indefinite_start::{capped, eigenvalue, first_step, gershgorin_shift, Layout, LAYOUTS};
use mantra_data::SegmentedPopulation;
use mantra_fit::group_chain_fit::{fit_trust_region_group_chain_experimental, GroupChainFitConfig};
use mantra_fit::group_fit::{fit_trust_region_group_experimental, GroupFitConfig};
use mantra_fit::group_occasion_fit::{
    fit_trust_region_group_occasion_experimental, GroupOccasionFitConfig,
};
use mantra_fit::occasion_fit::{
    fit_trust_region_occasion_experimental, OccasionFitConfig, OccasionInnerTreatment,
};
use mantra_fit::FitConfig;
use mantra_information::LogdetGradientCandidate;
use mantra_model::{RuntimePolicy, DAMPING_FLOOR_MARGIN};
use serde_json::Value;

const LOGDET_STEP: f64 = 1e-4;

fn fit(layout: Layout, policy: &RuntimePolicy, config: FitConfig) -> Value {
    fit_with(layout, policy, config, OccasionInnerTreatment::WarmStart)
}

/// `fit`, with the occasion fitter's inner treatment declared (the other fitters have none).
fn fit_with(
    layout: Layout,
    policy: &RuntimePolicy,
    config: FitConfig,
    inner: OccasionInnerTreatment,
) -> Value {
    fit_of(
        &indefinite_start::population(layout),
        layout,
        policy,
        config,
        inner,
    )
}

fn fit_of(
    population: &SegmentedPopulation,
    layout: Layout,
    policy: &RuntimePolicy,
    config: FitConfig,
    inner: OccasionInnerTreatment,
) -> Value {
    let plan = indefinite_start::plan(layout);
    match layout {
        Layout::Occasion => serde_json::to_value(
            fit_trust_region_occasion_experimental(
                &plan,
                population,
                policy,
                &OccasionFitConfig {
                    fit: config,
                    inner,
                    logdet_gradient: LogdetGradientCandidate::CentralFiniteDifference {
                        step: LOGDET_STEP,
                    },
                },
            )
            .unwrap(),
        ),
        Layout::Group => serde_json::to_value(
            fit_trust_region_group_experimental(
                &plan,
                population,
                policy,
                &GroupFitConfig {
                    fit: config,
                    logdet_step: LOGDET_STEP,
                },
            )
            .unwrap(),
        ),
        Layout::GroupOccasion => serde_json::to_value(
            fit_trust_region_group_occasion_experimental(
                &plan,
                population,
                policy,
                &GroupOccasionFitConfig {
                    fit: config,
                    logdet_step: LOGDET_STEP,
                },
            )
            .unwrap(),
        ),
        Layout::GroupChain => serde_json::to_value(
            fit_trust_region_group_chain_experimental(
                &plan,
                population,
                policy,
                &GroupChainFitConfig {
                    fit: config,
                    logdet_step: LOGDET_STEP,
                },
            )
            .unwrap(),
        ),
    }
    .unwrap()
}

/// A fit of `iterations` that lists every block in its audit, so that each block's undamped
/// Hessian at the reported point is in the result whatever its eigenvalue.
fn listing(layout: Layout, policy: &RuntimePolicy, iterations: usize) -> Value {
    fit(
        layout,
        policy,
        FitConfig {
            max_iterations: iterations,
            conditional_hessian_flag_below: Some(1e300),
            ..FitConfig::default()
        },
    )
}

fn named<'a>(list: &'a Value, block: &str) -> &'a Value {
    list.as_array()
        .unwrap()
        .iter()
        .find(|entry| entry["block"] == block)
        .unwrap_or_else(|| panic!("no {block} in {list}"))
}

/// Where each fitter's result keeps what its last evaluation said of the outlying block.
fn reported_block(layout: Layout, result: &Value) -> &Value {
    let block = layout.outlying_block();
    let (list, key) = match layout {
        Layout::Occasion => (
            &result["occasion_population_evaluation"]["subjects"],
            "subject",
        ),
        Layout::Group | Layout::GroupOccasion => (&result["group_closures"], "group_label"),
        Layout::GroupChain => (&result["unit_closures"], "root_label"),
    };
    list.as_array()
        .unwrap()
        .iter()
        .find(|entry| entry[key] == block)
        .unwrap_or_else(|| panic!("{layout:?}: no {block}"))
}

/// The test of the issue: a block that is indefinite where the fit starts and positive definite
/// where it ends is named by the fit that left it there.
#[test]
fn a_block_damped_on_the_way_is_named_by_a_fit_that_ends_where_it_is_positive_definite() {
    let stopped_at = eigenvalue(first_step());
    assert!(stopped_at < -0.3);
    for layout in LAYOUTS {
        let block = layout.outlying_block();
        let shift = gershgorin_shift(layout, first_step()) + DAMPING_FLOOR_MARGIN;

        // No iterations: the fit reports the point its first evaluation stopped at.
        let start = listing(layout, &capped(1), 0);
        let audited = named(&start["conditional_hessian_audit"]["flagged"], block);
        assert_eq!(audited["finding"], "not_positive_definite", "{layout:?}");
        let eigen = audited["smallest_prior_whitened_eigenvalue"]
            .as_f64()
            .unwrap();
        assert!((eigen - stopped_at).abs() < 1e-9, "{layout:?}: {eigen}");
        let record = &start["block_evaluations"];
        // One closure for a group fitter; an objective and a closure for the occasion fitter.
        let evaluations = if layout == Layout::Occasion { 2 } else { 1 };
        assert_eq!(record["total_blocks"], layout.blocks(), "{layout:?}");
        assert_eq!(
            record["block_evaluations"],
            evaluations * layout.blocks(),
            "{layout:?}"
        );
        assert_eq!(record["damped_block_evaluations"], 1, "{layout:?}");
        let entry = named(&record["blocks"], block);
        assert_eq!(entry["damped_evaluations"], 1, "{layout:?}");
        assert_eq!(entry["damped_at_the_reported_point"], true, "{layout:?}");
        // At least the shift of the block's own Hessian where the search stopped; the
        // log-determinant re-solves, a further capped step on, may have needed more.
        let largest = entry["largest_damping"].as_f64().unwrap();
        assert!(
            largest >= shift - 1e-9,
            "{layout:?}: {largest} against {shift}"
        );
        if layout == Layout::Occasion {
            // The occasion fitter's objective is one factorization: exactly that shift.
            assert!((largest - shift).abs() < 1e-9, "{largest} against {shift}");
            let reported = reported_block(layout, &start)["hessian_damping"].as_f64();
            assert!((reported.unwrap() - shift).abs() < 1e-9);
        }

        // Thirty iterations: the block leaves the indefinite region.
        let end = listing(layout, &capped(1), 30);
        assert_ne!(end["model"], start["model"], "{layout:?}: the fit moved");
        let audited = named(&end["conditional_hessian_audit"]["flagged"], block);
        assert_eq!(
            audited["finding"], "nearly_singular",
            "{layout:?}: listed, not indefinite"
        );
        let eigen = audited["smallest_prior_whitened_eigenvalue"]
            .as_f64()
            .unwrap();
        // Positive, by a factor of its own: the eigenvalue that was -0.317 has left the
        // indefinite region (the block's others are one).
        assert!(eigen > 0.5, "{layout:?}: {eigen}");
        assert!(audited["hessian_log_determinant"].is_f64(), "{layout:?}");
        // What the result keeps of the block's last evaluation has no trace of a damping.
        let reported = reported_block(layout, &end);
        if layout == Layout::Occasion {
            assert!(reported.get("hessian_damping").is_none(), "{reported}");
        } else {
            let regularization = &reported["regularization"];
            for key in ["laplace_hessian_damping", "latent_hessian_damping"] {
                assert!(
                    regularization.get(key).is_none(),
                    "{layout:?}: {regularization}"
                );
            }
        }

        // The record does.
        let record = &end["block_evaluations"];
        assert!(
            !record.is_null(),
            "{layout:?}: the fit is silent about its damped block"
        );
        let entry = named(&record["blocks"], block);
        assert!(
            entry["damped_evaluations"].as_u64().unwrap() >= 1,
            "{layout:?}"
        );
        assert!(entry["largest_damping"].as_f64().unwrap() >= shift - 1e-9);
        assert!(
            entry.get("damped_at_the_reported_point").is_none(),
            "{layout:?}"
        );
        assert!(
            record["block_evaluations"].as_u64().unwrap()
                > record["damped_block_evaluations"].as_u64().unwrap()
        );
        // No other block was damped.
        for other in record["blocks"].as_array().unwrap() {
            assert_eq!(
                other.get("damped_evaluations").is_some(),
                other["block"] == block,
                "{layout:?}: {other}"
            );
        }

        // And says so among the boundary diagnostics, before the audit's finding, which stays
        // the last of them.
        let diagnostics: Vec<&str> = end["boundary_diagnostics"]
            .as_array()
            .unwrap()
            .iter()
            .map(|line| line.as_str().unwrap())
            .collect();
        let damped = diagnostics
            .iter()
            .position(|line| line.contains("required damping to keep the joint latent Hessian"))
            .unwrap_or_else(|| panic!("{layout:?}: {diagnostics:?}"));
        assert!(
            diagnostics[damped].contains(&format!(": {block} (")),
            "{layout:?}"
        );
        assert!(diagnostics[damped].contains("none of them is damped at the fitted point"));
        assert_eq!(record["messages"][0], diagnostics[damped], "{layout:?}");
        assert_eq!(
            diagnostics.last().copied(),
            end["conditional_hessian_audit"]["message"].as_str(),
            "{layout:?}"
        );
        assert!(damped < diagnostics.len() - 1, "{layout:?}");
    }
}

/// A search capped at one step has not converged in any evaluation, and the fit says that of
/// every block: the ones that were never damped are named for their searches alone.
#[test]
fn a_search_that_stopped_short_is_counted_in_every_evaluation_it_did() {
    for layout in LAYOUTS {
        let result = listing(layout, &capped(1), 4);
        let record = &result["block_evaluations"];
        assert_eq!(
            record["unconverged_block_evaluations"], record["block_evaluations"],
            "{layout:?}"
        );
        let blocks = record["blocks"].as_array().unwrap();
        assert_eq!(blocks.len(), layout.blocks(), "{layout:?}");
        let each = record["block_evaluations"].as_u64().unwrap() / layout.blocks() as u64;
        for entry in blocks {
            assert_eq!(
                entry["unconverged_evaluations"], each,
                "{layout:?}: {entry}"
            );
            assert_eq!(
                entry["unconverged_at_the_reported_point"], true,
                "{layout:?}"
            );
        }
        let unconverged = result["boundary_diagnostics"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|line| {
                line.as_str()
                    .unwrap()
                    .contains("had at least one unconverged conditional-mode search")
            })
            .count();
        assert_eq!(unconverged, 1, "{layout:?}");
    }
}

/// A fit none of whose evaluations was damped or stopped short has nothing to report: no record
/// in its result and no sentence among its diagnostics. The population is the ordinary blocks
/// alone, with searches let run; and the whole population at its start, where every search
/// converges from the prior mean, the outlying block's included.
#[test]
fn a_fit_whose_searches_converge_reports_nothing() {
    for layout in LAYOUTS {
        let ordinary = indefinite_start::ordinary_population(layout);
        let whole = indefinite_start::population(layout);
        for (population, iterations) in [(&ordinary, 0), (&ordinary, 8), (&whole, 0)] {
            let result = fit_of(
                population,
                layout,
                &capped(400),
                FitConfig {
                    max_iterations: iterations,
                    ..FitConfig::default()
                },
                OccasionInnerTreatment::WarmStart,
            );
            let at = format!(
                "{layout:?}, {} subjects, {iterations} iterations",
                population.subjects.len()
            );
            assert!(
                result.get("block_evaluations").is_none(),
                "{at}: {}",
                result["block_evaluations"]
            );
            for line in result["boundary_diagnostics"].as_array().unwrap() {
                let line = line.as_str().unwrap();
                assert!(
                    !line.contains("required damping") && !line.contains("unconverged"),
                    "{at}: {line}"
                );
            }
        }
    }
}

/// The occasion fitter's record counts one block evaluation per subject for each objective and
/// each closure it evaluated, which its own counters state.
#[test]
fn the_occasion_fitters_count_is_its_counters() {
    let result = listing(Layout::Occasion, &capped(1), 8);
    let counters = &result["counters"];
    let evaluations = counters["objective_evaluations"].as_u64().unwrap()
        + counters["closure_evaluations"].as_u64().unwrap();
    assert!(evaluations > 8);
    assert_eq!(
        result["block_evaluations"]["block_evaluations"],
        evaluations * result["total_subjects"].as_u64().unwrap()
    );
}

/// The inexact-inner treatment caps the closure's searches by declaration and its `optimizer`
/// names the cap, so a closure search that stopped at it is not a finding. The population is the
/// ordinary blocks, where nothing else is: the fit reports nothing.
#[test]
fn a_search_capped_by_the_inexact_inner_treatment_is_not_reported_as_stopped_short() {
    let result = fit_of(
        &indefinite_start::ordinary_population(Layout::Occasion),
        Layout::Occasion,
        &capped(400),
        FitConfig {
            max_iterations: 8,
            ..FitConfig::default()
        },
        OccasionInnerTreatment::InexactInner {
            max_inner_iterations: 1,
        },
    );
    assert_eq!(
        result["optimizer"],
        "trust_region_occasion_experimental[inexact_inner_1]"
    );
    assert!(
        result["counters"]["closure_evaluations"].as_u64().unwrap() > 1,
        "the fit adopted a step, so a closure ran from a predicted seed under the cap"
    );
    assert!(
        result.get("block_evaluations").is_none(),
        "{}",
        result["block_evaluations"]
    );
}
