//! Issue #283: the draw-based uncertainty reports and SIR say when an objective they read came
//! from a conditional-mode search that stopped short.
//!
//! A search that stops short where its block's Hessian has a factor returns a value: a Laplace
//! term read away from the mode, biased by an amount nothing bounds. A report that uses it names
//! the blocks at each draw (or candidate), counts the draws in its dOFV summary, is not qualified
//! while there is one, and carries the shared record and its sentence among its diagnostics.
//!
//! The structured cases are `crates/support/indefinite_start.rs`'s ordinary blocks, every one of
//! whose Hessians keeps its factor, read under searches capped at one step; the fit itself runs
//! with its searches let run, so the fit is quiet and only the reader has anything to say. The
//! single-level case is the checked-in `validation/geometric_uncertainty` fit, read the same way.
//!
//! The same reports say when their expected-information metric counted a censored record as a
//! reported value (issue #53).

#[path = "../../support/indefinite_start.rs"]
mod indefinite_start;

use indefinite_start::{capped, Layout, LAYOUTS};
use mantra_data::{compile_events, load_event_document, EventKind, SegmentedPopulation};
use mantra_fit::group_chain_fit::{fit_trust_region_group_chain, GroupChainFitConfig};
use mantra_fit::group_chain_uncertainty::{
    estimate_group_chain_parameter_uncertainty, GroupChainParameterUncertaintyRequest,
};
use mantra_fit::group_fit::{fit_trust_region_group, GroupFitConfig};
use mantra_fit::group_occasion_fit::{fit_trust_region_group_occasion, GroupOccasionFitConfig};
use mantra_fit::occasion_fit::{
    fit_trust_region_occasion, OccasionFitConfig, OccasionInnerTreatment,
};
use mantra_fit::uncertainty::{DofvQualificationPolicy, MetricOperator, UncertaintyDrawRequest};
use mantra_fit::OptimizerKind;
use mantra_fit::{
    estimate_group_occasion_parameter_uncertainty, estimate_group_parameter_uncertainty,
    estimate_occasion_parameter_uncertainty, estimate_parameter_uncertainty,
    estimate_sir_uncertainty, FitConfig, FitResult, GroupOccasionParameterUncertaintyRequest,
    GroupParameterUncertaintyRequest, OccasionParameterUncertaintyRequest,
    ParameterUncertaintyRequest, SirRequest, SirStage,
};
use mantra_information::LogdetGradientCandidate;
use mantra_model::{load_model_package, ModelPackage, RuntimePolicy};
use serde_json::Value;

const LOGDET_STEP: f64 = 1e-4;
const DRAWS: usize = 6;
const UNCONVERGED: &str = "had at least one unconverged conditional-mode search during an \
                           evaluation of the objective at the fitted point or an uncertainty draw";

fn draws() -> Option<UncertaintyDrawRequest> {
    Some(UncertaintyDrawRequest {
        count: DRAWS,
        ..UncertaintyDrawRequest::default()
    })
}

/// The uncertainty report of `layout`'s ordinary blocks, fitted with searches let run and read
/// under `policy`.
fn structured_report(layout: Layout, policy: &RuntimePolicy) -> Value {
    structured_report_of(
        layout,
        &indefinite_start::ordinary_population(layout),
        policy,
        8,
    )
}

fn structured_report_of(
    layout: Layout,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    max_iterations: usize,
) -> Value {
    let package = indefinite_start::package(layout);
    let plan = package.compile().unwrap();
    let fit_policy = capped(400);
    let fit = FitConfig {
        max_iterations,
        ..FitConfig::default()
    };
    let d_ofv = Some(DofvQualificationPolicy::default());
    let value = |report: mantra_types::Result<Value>| report.unwrap();
    match layout {
        Layout::Occasion => value(
            fit_trust_region_occasion(
                &plan,
                population,
                &fit_policy,
                &OccasionFitConfig {
                    fit,
                    inner: OccasionInnerTreatment::WarmStart,
                    logdet_gradient: LogdetGradientCandidate::CentralFiniteDifference {
                        step: LOGDET_STEP,
                    },
                    metric_density: Default::default(),
                },
            )
            .and_then(|fit| {
                estimate_occasion_parameter_uncertainty(
                    &package,
                    &fit,
                    population,
                    policy,
                    &OccasionParameterUncertaintyRequest {
                        draws: draws(),
                        d_ofv,
                        ..OccasionParameterUncertaintyRequest::default()
                    },
                )
            })
            .map(|report| serde_json::to_value(report).unwrap()),
        ),
        Layout::Group => value(
            fit_trust_region_group(
                &plan,
                population,
                &fit_policy,
                &GroupFitConfig {
                    fit,
                    logdet_step: LOGDET_STEP,
                },
            )
            .and_then(|fit| {
                estimate_group_parameter_uncertainty(
                    &package,
                    &fit,
                    population,
                    policy,
                    &GroupParameterUncertaintyRequest {
                        draws: draws(),
                        d_ofv,
                        ..GroupParameterUncertaintyRequest::default()
                    },
                )
            })
            .map(|report| serde_json::to_value(report).unwrap()),
        ),
        Layout::GroupOccasion => value(
            fit_trust_region_group_occasion(
                &plan,
                population,
                &fit_policy,
                &GroupOccasionFitConfig {
                    fit,
                    logdet_step: LOGDET_STEP,
                },
            )
            .and_then(|fit| {
                estimate_group_occasion_parameter_uncertainty(
                    &package,
                    &fit,
                    population,
                    policy,
                    &GroupOccasionParameterUncertaintyRequest {
                        draws: draws(),
                        d_ofv,
                        ..GroupOccasionParameterUncertaintyRequest::default()
                    },
                )
            })
            .map(|report| serde_json::to_value(report).unwrap()),
        ),
        Layout::GroupChain => value(
            fit_trust_region_group_chain(
                &plan,
                population,
                &fit_policy,
                &GroupChainFitConfig {
                    fit,
                    logdet_step: LOGDET_STEP,
                },
            )
            .and_then(|fit| {
                estimate_group_chain_parameter_uncertainty(
                    &package,
                    &fit,
                    population,
                    policy,
                    &GroupChainParameterUncertaintyRequest {
                        draws: draws(),
                        d_ofv,
                        ..GroupChainParameterUncertaintyRequest::default()
                    },
                )
            })
            .map(|report| serde_json::to_value(report).unwrap()),
        ),
    }
}

/// The checked-in, well-characterized single-level fit and its population.
fn single_level() -> (ModelPackage, FitResult, SegmentedPopulation) {
    let package = load_model_package(include_bytes!(
        "../../../validation/geometric_uncertainty/fixtures/positive_initial.model.json"
    ))
    .unwrap()
    .package;
    let fit: FitResult = serde_json::from_slice(include_bytes!(
        "../../../validation/geometric_uncertainty/reports/positive_fit.json"
    ))
    .unwrap();
    let events = load_event_document(include_bytes!(
        "../../../validation/geometric_uncertainty/fixtures/population.events.json"
    ))
    .unwrap();
    let population = compile_events(&events.document.records).unwrap();
    (package, fit, population)
}

fn single_level_report(policy: &RuntimePolicy) -> Value {
    let (package, fit, population) = single_level();
    serde_json::to_value(
        estimate_parameter_uncertainty(
            &package,
            &fit,
            &population,
            policy,
            &ParameterUncertaintyRequest {
                draws: draws(),
                d_ofv: Some(DofvQualificationPolicy::default()),
                ..ParameterUncertaintyRequest::default()
            },
        )
        .unwrap(),
    )
    .unwrap()
}

/// What every report read at stopped-short searches says: each evaluated draw names its blocks,
/// the dOFV summary counts every draw, the report is not qualified, and the record and its
/// sentence are there, naming every block as still unconverged at the fitted point.
fn assert_reports_the_stopped_searches(report: &Value, blocks: usize, at: &str) {
    let draws = report["draws"].as_array().unwrap();
    let evaluated: Vec<&Value> = draws.iter().filter(|draw| draw["status"] == "ok").collect();
    assert!(!evaluated.is_empty(), "{at}: no draw was evaluated");
    for draw in &evaluated {
        let named = draw["unconverged_blocks"].as_array();
        assert_eq!(named.map(Vec::len), Some(blocks), "{at}: {draw}");
    }
    let d_ofv = &report["qualification"]["d_ofv"];
    assert_eq!(d_ofv["unconverged_draws"], evaluated.len(), "{at}: {d_ofv}");
    assert_eq!(d_ofv["evaluated_draws"], evaluated.len(), "{at}");
    assert_eq!(report["qualification"]["qualified"], false, "{at}");
    let record = &report["block_evaluations"];
    assert_eq!(record["total_blocks"], blocks, "{at}: {record}");
    assert_eq!(
        record["unconverged_block_evaluations"], record["block_evaluations"],
        "{at}"
    );
    // The fitted point and every evaluated draw.
    assert_eq!(
        record["block_evaluations"],
        blocks * (1 + evaluated.len()),
        "{at}"
    );
    for block in record["blocks"].as_array().unwrap() {
        assert_eq!(block["unconverged_at_the_reported_point"], true, "{at}");
    }
    let sentence = record["messages"][0].as_str().unwrap();
    assert!(sentence.contains(UNCONVERGED), "{at}: {sentence}");
    let diagnostic = report["diagnostics"]
        .as_array()
        .unwrap()
        .iter()
        .find(|diagnostic| diagnostic["code"] == "laplace_block_search_unconverged")
        .unwrap_or_else(|| panic!("{at}: {}", report["diagnostics"]));
    assert_eq!(diagnostic["message"], sentence, "{at}");
    assert_eq!(diagnostic["status"], "warning", "{at}");
}

/// A report whose searches converged says nothing new: no field of this issue's is written.
fn assert_quiet(report: &Value, at: &str) {
    let text = report.to_string();
    for field in [
        "unconverged_blocks",
        "unconverged_draws",
        "block_evaluations",
        "laplace_block_search_unconverged",
        "unconverged_candidates",
    ] {
        assert!(!text.contains(field), "{at}: {field} in a quiet report");
    }
}

#[test]
fn structured_uncertainty_draws_name_and_count_a_search_that_stopped_short() {
    for layout in LAYOUTS {
        let blocks = layout.blocks() - 1;
        let report = structured_report(layout, &capped(1));
        assert_reports_the_stopped_searches(&report, blocks, &format!("{layout:?}"));
    }
}

#[test]
fn structured_uncertainty_draws_whose_searches_converge_say_nothing_new() {
    for layout in LAYOUTS {
        let report = structured_report(layout, &capped(400));
        assert_quiet(&report, &format!("{layout:?}"));
    }
}

const CENSORED: &str = "censored_records_counted_as_reported";

/// The first `count` observations of `population`, each now known only to lie below its value.
fn censor(mut population: SegmentedPopulation, count: usize) -> SegmentedPopulation {
    let observed = population
        .subjects
        .iter_mut()
        .flat_map(|subject| &mut subject.events)
        .filter_map(|record| match record.event {
            EventKind::Observation { value } => Some((&mut record.event, value)),
            _ => None,
        });
    let mut changed = 0;
    for (event, value) in observed.take(count) {
        *event = EventKind::left_censored(value);
        changed += 1;
    }
    assert_eq!(changed, count);
    population
}

fn finding<'a>(report: &'a Value, code: &str) -> Option<&'a Value> {
    report["diagnostics"]
        .as_array()
        .unwrap()
        .iter()
        .find(|diagnostic| diagnostic["code"] == code)
}

/// Issue #53: every structured report's metric weights a censored record as a reported value, so
/// the report names how many it did that to; without one it says nothing. These fits are not
/// qualified anyway; that the finding unqualifies a report is held by the occasion and group
/// fitters' heavy round trips.
#[test]
fn a_structured_report_over_censored_records_counts_them() {
    for layout in LAYOUTS {
        let population = indefinite_start::ordinary_population(layout);
        let quiet = structured_report_of(layout, &population, &capped(400), 8);
        assert!(finding(&quiet, CENSORED).is_none(), "{layout:?}");
        let report = structured_report_of(layout, &censor(population, 2), &capped(400), 8);
        let named = finding(&report, CENSORED).unwrap_or_else(|| panic!("{layout:?}"));
        assert_eq!(named["context"]["censored_records"], "2", "{layout:?}");
        assert_eq!(named["status"], "warning", "{layout:?}");
    }
}

/// The single-level operators differ: the expected blocks count a censored record as reported,
/// the observed Hessian (the default) reads the censored likelihood itself.
#[test]
fn only_the_expected_single_level_metric_is_unqualified_by_a_censored_record() {
    let (package, _, population) = single_level();
    let policy = RuntimePolicy::default();
    let report = |population: &SegmentedPopulation, metric_operator| {
        let fit = mantra_fit::fit_with_optimizer(
            OptimizerKind::Rtr,
            &package.compile().unwrap(),
            population,
            &policy,
            &FitConfig::default(),
        )
        .unwrap();
        serde_json::to_value(
            estimate_parameter_uncertainty(
                &package,
                &fit,
                population,
                &policy,
                &ParameterUncertaintyRequest {
                    metric_operator,
                    ..ParameterUncertaintyRequest::default()
                },
            )
            .unwrap(),
        )
        .unwrap()
    };
    let expected = MetricOperator::ExpectedBlockProductInformation;
    let control = report(&population, expected);
    assert_eq!(control["qualification"]["qualified"], true);
    assert!(finding(&control, CENSORED).is_none());

    let censored = censor(population, 1);
    let named = report(&censored, expected);
    assert_eq!(named["qualification"]["qualified"], false);
    let context = &finding(&named, CENSORED).unwrap()["context"];
    assert_eq!(context["censored_records"], "1");
    assert_eq!(context["subjects_with_censored_records"], "1");

    let observed = report(&censored, MetricOperator::FullObservedLaplaceHessian);
    assert_eq!(observed["qualification"]["qualified"], true);
    assert!(finding(&observed, CENSORED).is_none());
}

#[test]
fn single_level_uncertainty_draws_name_and_count_a_search_that_stopped_short() {
    let subjects = single_level().2.subjects.len();
    assert_reports_the_stopped_searches(&single_level_report(&capped(1)), subjects, "single level");
    assert_quiet(
        &single_level_report(&RuntimePolicy::default()),
        "single level",
    );
}

fn sir_report(policy: &RuntimePolicy) -> Value {
    let (package, fit, population) = single_level();
    serde_json::to_value(
        estimate_sir_uncertainty(
            &package,
            &fit,
            &population,
            policy,
            &SirRequest {
                schedule: vec![SirStage {
                    candidates: 12,
                    resamples: 6,
                }],
                ..SirRequest::default()
            },
        )
        .unwrap(),
    )
    .unwrap()
}

/// SIR marks each candidate read at a stopped-short search, counts them, is not qualified, and
/// carries the record; with every search converged it says nothing new.
#[test]
fn sir_names_and_counts_a_candidate_read_at_a_search_that_stopped_short() {
    let subjects = single_level().2.subjects.len();
    let report = sir_report(&capped(1));
    let iteration = &report["iterations"][0];
    let successful = iteration["candidates_successful"].as_u64().unwrap();
    assert!(successful > 0);
    assert_eq!(iteration["candidates_unconverged"], successful);
    assert_eq!(report["candidate_counts"]["unconverged"], successful);
    for candidate in iteration["candidates"].as_array().unwrap() {
        if candidate["disposition"] == "evaluated" {
            assert_eq!(
                candidate["unconverged_blocks"].as_array().map(Vec::len),
                Some(subjects),
                "{candidate}"
            );
        }
    }
    assert_eq!(
        iteration["resample_d_ofv"]["qualification"]["unconverged_draws"],
        6
    );
    assert_eq!(report["status"], "warning");
    assert_eq!(report["uncertainty"]["qualification"]["qualified"], false);
    for draw in report["uncertainty"]["draws"].as_array().unwrap() {
        assert_eq!(
            draw["unconverged_blocks"].as_array().map(Vec::len),
            Some(subjects)
        );
    }
    let record = &report["block_evaluations"];
    assert_eq!(record["total_blocks"], subjects);
    let sentence = record["messages"][0].as_str().unwrap();
    assert!(
        sentence.contains(
            "during an evaluation of the objective at the fitted point or a SIR candidate"
        ),
        "{sentence}"
    );
    assert!(report["diagnostics"]
        .as_array()
        .unwrap()
        .iter()
        .any(|diagnostic| diagnostic["message"] == sentence));
    assert_eq!(report["uncertainty"]["block_evaluations"], *record);

    assert_quiet(&sir_report(&RuntimePolicy::default()), "SIR");
}
