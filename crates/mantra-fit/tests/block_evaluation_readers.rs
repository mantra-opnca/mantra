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
use mantra_fit::observation_limits::ObservationLimitsRequest;
use mantra_fit::occasion_fit::{
    fit_trust_region_occasion, OccasionFitConfig, OccasionInnerTreatment,
};
use mantra_fit::uncertainty::{
    DofvQualificationPolicy, DrawConstruction, MetricOperator, UncertaintyDrawRequest,
};
use mantra_fit::OptimizerKind;
use mantra_fit::{
    estimate_group_occasion_parameter_uncertainty, estimate_group_parameter_uncertainty,
    estimate_occasion_parameter_uncertainty, estimate_parameter_uncertainty,
    estimate_sir_uncertainty, FitConfig, FitResult, GroupOccasionParameterUncertaintyRequest,
    GroupParameterUncertaintyRequest, OccasionParameterUncertaintyRequest,
    ParameterUncertaintyRequest, SirRequest, SirStage,
};
use mantra_information::{LogdetGradientCandidate, ObservationLimit};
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
    structured_report_under(layout, population, policy, max_iterations, None).unwrap()
}

/// [`structured_report_of`] with the limits its records were reported under declared.
fn structured_report_under(
    layout: Layout,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    max_iterations: usize,
    observation_limits: Option<ObservationLimitsRequest>,
) -> mantra_types::Result<Value> {
    let package = indefinite_start::package(layout);
    let plan = package.compile().unwrap();
    let fit_policy = capped(400);
    let fit = FitConfig {
        max_iterations,
        ..FitConfig::default()
    };
    let d_ofv = Some(DofvQualificationPolicy::default());
    match layout {
        Layout::Occasion => fit_trust_region_occasion(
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
                    observation_limits,
                    ..OccasionParameterUncertaintyRequest::default()
                },
            )
        })
        .map(|report| serde_json::to_value(report).unwrap()),
        Layout::Group => fit_trust_region_group(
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
                    observation_limits,
                    ..GroupParameterUncertaintyRequest::default()
                },
            )
        })
        .map(|report| serde_json::to_value(report).unwrap()),
        Layout::GroupOccasion => fit_trust_region_group_occasion(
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
                    observation_limits,
                    ..GroupOccasionParameterUncertaintyRequest::default()
                },
            )
        })
        .map(|report| serde_json::to_value(report).unwrap()),
        Layout::GroupChain => fit_trust_region_group_chain(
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
                    observation_limits,
                    ..GroupChainParameterUncertaintyRequest::default()
                },
            )
        })
        .map(|report| serde_json::to_value(report).unwrap()),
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

/// `population` as an assay with a lower limit reports it, the limit at the `fraction` quantile of
/// its values.
fn reported_under(
    mut population: SegmentedPopulation,
    fraction: f64,
) -> (SegmentedPopulation, f64) {
    let records = population
        .subjects
        .iter_mut()
        .flat_map(|subject| &mut subject.events);
    let mut observed: Vec<(&mut EventKind, f64)> = records
        .filter_map(|record| match record.event {
            EventKind::Observation { value } => Some((&mut record.event, value)),
            _ => None,
        })
        .collect();
    observed.sort_by(|a, b| a.1.total_cmp(&b.1));
    let below = (fraction * observed.len() as f64).ceil() as usize;
    let lloq = observed[below].1;
    for (event, value) in observed {
        if value < lloq {
            *event = EventKind::left_censored(lloq);
        }
    }
    (population, lloq)
}

fn declared(lloq: f64, samples: usize) -> Option<ObservationLimitsRequest> {
    Some(ObservationLimitsRequest {
        limits: vec![ObservationLimit {
            endpoint: None,
            lloq,
            unit: "mg/L".into(),
        }],
        samples,
        seed: 51,
        maximum_relative_monte_carlo_error: 0.2,
    })
}

const LIMITS_UNQUALIFIED: &str = "observation_limits_information_unqualified";

/// Issue #51: with the limits declared, every structured report reads the expected information of
/// the reported records, says what it was estimated from and counts no censored record as
/// reported; a limit the records were not reported under is refused.
#[test]
fn a_structured_report_reads_its_records_under_declared_limits() {
    for layout in LAYOUTS {
        let (population, lloq) = reported_under(indefinite_start::ordinary_population(layout), 0.3);
        let report = |limits| structured_report_under(layout, &population, &capped(400), 8, limits);
        let counted = report(None).unwrap();
        assert!(finding(&counted, CENSORED).is_some(), "{layout:?}");
        assert!(counted.get("observation_limits").is_none(), "{layout:?}");
        let read = report(declared(lloq, 64)).unwrap();
        assert!(finding(&read, CENSORED).is_none(), "{layout:?}");
        let record = &read["observation_limits"];
        assert_eq!(record["batches"], 8, "{layout:?}");
        assert_eq!(record["failed_blocks"], 0, "{layout:?}");
        let blocks = record["scored_blocks"].as_u64().unwrap();
        assert!(blocks > 0 && blocks.is_multiple_of(64), "{layout:?}");
        assert_ne!(read["metric"], counted["metric"], "{layout:?}");
        assert!(
            read["provenance"]["metric"]["expectation"]
                .as_str()
                .unwrap()
                .contains("declared lower limits"),
            "{layout:?}"
        );
        let error = report(declared(0.9 * lloq, 64)).unwrap_err().to_string();
        assert!(error.contains("declared limit"), "{layout:?}: {error}");
    }
}

/// The single-level report under declared limits is qualified, its standard errors are those of
/// the observed Hessian (which reads the censored likelihood itself) within sampling, and what it
/// cannot do it refuses by name.
#[test]
fn a_single_level_report_under_declared_limits_is_qualified() {
    // Proportional error alone: this population's additive part is estimated at zero, which would
    // leave its coordinate uninformed and the report unqualified whatever the limits.
    let mut package: Value = serde_json::from_slice(include_bytes!(
        "../../../validation/geometric_uncertainty/fixtures/positive_initial.model.json"
    ))
    .unwrap();
    let model = &mut package["scientific_model"];
    model["parameters"]
        .as_array_mut()
        .unwrap()
        .retain(|parameter| parameter["id"] != "SIGMA_ADD");
    model["endpoints"][0]["likelihood"] =
        serde_json::json!({"kind": "proportional_normal", "sigma_prop": "SIGMA_PROP"});
    let package = load_model_package(&serde_json::to_vec(&package).unwrap())
        .unwrap()
        .package;
    let (population, lloq) = reported_under(single_level().2, 0.3);
    let policy = RuntimePolicy::default();
    let fit = mantra_fit::fit_with_optimizer(
        OptimizerKind::Rtr,
        &package.compile().unwrap(),
        &population,
        &policy,
        &FitConfig::default(),
    )
    .unwrap();
    let report = |metric_operator, observation_limits, construction| {
        estimate_parameter_uncertainty(
            &package,
            &fit,
            &population,
            &policy,
            &ParameterUncertaintyRequest {
                metric_operator,
                observation_limits,
                draws: construction,
                ..ParameterUncertaintyRequest::default()
            },
        )
        .map(|report| serde_json::to_value(report).unwrap())
    };
    let expected = MetricOperator::ExpectedBlockProductInformation;
    let hessian = MetricOperator::FullObservedLaplaceHessian;
    let read = report(expected, declared(lloq, 256), None).unwrap();
    assert_eq!(read["qualification"]["qualified"], true, "{read}");
    assert!(finding(&read, LIMITS_UNQUALIFIED).is_none());
    let worst = read["observation_limits"]["largest_relative_monte_carlo_error"]
        .as_f64()
        .unwrap();
    assert!(worst > 0.0 && worst < 0.2, "{worst}");
    let errors = |report: &Value| -> Vec<f64> {
        let errors: Vec<f64> = report["parameter_summaries"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|parameter| parameter["relative_standard_error_percent"].as_f64())
            .collect();
        assert!(errors.len() > 3, "{report}");
        errors
    };
    let observed = report(hessian, None, None).unwrap();
    for (a, b) in errors(&read).iter().zip(errors(&observed)) {
        assert!((0.5..2.0).contains(&(a / b)), "{a} vs {b}");
    }

    // Too few replicates for the declared error: still reported, and said not to qualify.
    let mut strict = declared(lloq, 8).unwrap();
    strict.maximum_relative_monte_carlo_error = 1e-6;
    let thin = report(expected, Some(strict), None).unwrap();
    assert_eq!(thin["qualification"]["qualified"], false);
    let message = finding(&thin, LIMITS_UNQUALIFIED).unwrap()["message"].to_string();
    assert!(message.contains("samples"), "{message}");

    let connection = Some(UncertaintyDrawRequest {
        construction: DrawConstruction::ConnectionAware,
        ..UncertaintyDrawRequest::default()
    });
    for (operator, limits, draws, why) in [
        (hessian, declared(lloq, 64), None, "expected_block_product"),
        (expected, declared(lloq, 60), None, "multiple of 8"),
        (expected, declared(lloq, 64), connection, "connection-aware"),
    ] {
        let error = report(operator, limits, draws).unwrap_err().to_string();
        assert!(error.contains(why), "{error}");
    }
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
