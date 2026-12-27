//! Issue #322: the whole analysis on two fits of the simple oral population, with and without a
//! random effect on absorption. Exposure over the dosing interval has a closed form at each fit's
//! estimates (`mantra_reference::mie_be::OralDose`). The wrong implementations it separates:
//! parameters averaged across models, a failed model dropped and the rest renormalized, verdicts
//! averaged, a fit of other records accepted, a result that depends on the thread count.

use std::sync::OnceLock;

use mantra_averaging::report::{DecisionVerdict, ReportStatus};
use mantra_averaging::{
    average_models, inspect, Candidate, Inputs, ModelAveragingReport, ModelAveragingRequest,
    Resolved,
};
use mantra_data::{load_event_document, CanonicalEventDocument, EventKind};
use mantra_discrimination::dataset::fit_model;
use mantra_discrimination::request::FitSpec;
use mantra_fit::AnyFitResult;
use mantra_model::{load_model_package, ModelPackage, RuntimePolicy};
use mantra_project::information_criteria::{aic, estimated_coordinates};
use mantra_reference::mie_be::OralDose;
use mantra_reference::model_averaging as oracle;
use serde_json::{json, Value};

const FIXTURES: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../validation/basic/fixtures"
);

struct Setup {
    packages: [ModelPackage; 2],
    fits: [AnyFitResult; 2],
    events: CanonicalEventDocument,
}

fn package(document: &Value) -> ModelPackage {
    load_model_package(&serde_json::to_vec(document).unwrap())
        .unwrap()
        .package
}

fn setup() -> &'static Setup {
    static SETUP: OnceLock<Setup> = OnceLock::new();
    SETUP.get_or_init(|| {
        let full: Value = serde_json::from_slice(
            &std::fs::read(format!("{FIXTURES}/simple_initial.model.json")).unwrap(),
        )
        .unwrap();
        // The second candidate: no random effect on absorption.
        let mut fixed = full.clone();
        let model = &mut fixed["scientific_model"];
        model["id"] = json!("fixed-absorption");
        model["random_effects"][0]["effects"] = json!(["ETA_CL", "ETA_V"]);
        model["random_effects"][0]["covariance"] = json!([[0.055, 0.0], [0.0, 0.028]]);
        model["individual_parameters"][2]["expression"] = json!({"op": "fixed", "id": "Ka"});
        let events = load_event_document(
            &std::fs::read(format!("{FIXTURES}/simple_population.events.json")).unwrap(),
        )
        .unwrap()
        .document;
        let population = mantra_data::compile_event_document(&events).unwrap();
        let packages = [package(&full), package(&fixed)];
        let fits = [0, 1].map(|i| {
            let fitted = fit_model(
                &packages[i],
                &FitSpec::default(),
                &population,
                &RuntimePolicy::default(),
                None,
            )
            .unwrap();
            assert!(fitted.result.converged());
            fitted.result
        });
        Setup {
            packages,
            fits,
            events,
        }
    })
}

fn request() -> Value {
    json!({
        "schema_version": "mantra.model-averaging-request/v1alpha1",
        "candidates": [
            {"id": "iiv-ka", "model": {"path": "a"}, "fit": {"path": "a.fit"}},
            {"id": "fixed-ka", "model": {"path": "b"}, "fit": {"path": "b.fit"}}
        ],
        "weights": {"method": "aic_relative"},
        "target": {
            "kind": "derived_metric",
            "endpoint": "DV",
            "unit": "mg/L",
            "trajectory": {"kind": "continuous_prediction", "window": {"start": 0.0, "end": 24.0},
                           "event_side": "after"},
            "metric": {"id": "auc", "kind": "integral"},
            "template": {"path": "events"},
            "scenarios": [
                {"id": "placebo", "value": 0.0, "dose": 0.0},
                {"id": "low", "value": 50.0, "dose": 50.0},
                {"id": "high", "value": 200.0, "dose": 200.0}
            ],
            "population": {"kind": "typical"},
            "statistic": {"kind": "mean"}
        },
        "decision": {"kind": "first_scenario", "threshold": 20.0, "direction": "at_least"},
        "seed": 11,
        "prespecification": {"declared": false}
    })
}

fn candidates(fits: [Option<AnyFitResult>; 2]) -> Vec<Candidate> {
    let setup = setup();
    let [a, b] = fits;
    vec![(0, a), (1, b)]
        .into_iter()
        .map(|(i, fit)| Candidate {
            package: setup.packages[i].clone(),
            fit,
            events: None,
        })
        .collect()
}

fn run_with(
    request: &Value,
    candidates: &[Candidate],
    events: &CanonicalEventDocument,
    threads: Option<usize>,
) -> mantra_types::Result<ModelAveragingReport> {
    let request: ModelAveragingRequest = serde_json::from_value(request.clone()).unwrap();
    average_models(&Inputs {
        request: &request,
        candidates,
        events,
        target: &Resolved::DerivedMetric {
            template: setup().events.clone(),
        },
        policy: &RuntimePolicy {
            num_threads: threads,
            ..RuntimePolicy::default()
        },
        checkpoint: None,
    })
}

fn run(request: &Value) -> ModelAveragingReport {
    let fits = setup().fits.clone().map(Some);
    run_with(request, &candidates(fits), &setup().events, None).unwrap()
}

/// Exposure over 24 h at a fit's estimates.
fn exposure(fit: &AnyFitResult, dose: f64) -> f64 {
    let value = |id: &str| {
        fit.model()
            .parameters
            .iter()
            .find(|p| p.id.0 == id)
            .unwrap()
            .value
    };
    OralDose {
        clearance: value("CL"),
        volume: value("V"),
        absorption_rate: value("Ka"),
        bioavailability: 1.0,
        dose,
    }
    .auc(24.0)
}

#[test]
fn the_average_is_the_weighted_answer_of_each_models_own_plan() {
    let setup = setup();
    let report = run(&request());
    assert_eq!(report.status, ReportStatus::Complete, "{report:#?}");
    let aics: Vec<f64> = (0..2)
        .map(|i| {
            let k = estimated_coordinates(&setup.packages[i], None)
                .unwrap()
                .len();
            aic(setup.fits[i].objective(), k)
        })
        .collect();
    // The data prefer one model all but wholly, so declared weights carry the comparison too.
    let mut declared = request();
    declared["weights"] = json!({
        "method": "fixed", "source": "test", "rationale": "both models matter",
        "weights": {"iiv-ka": 0.4, "fixed-ka": 0.6}
    });
    for (report, weights) in [
        (&report, oracle::akaike_weights(&aics)),
        (&run(&declared), vec![0.4, 0.6]),
    ] {
        let combined = report.combined.as_ref().unwrap();
        for ((candidate, weight), expected) in report
            .candidates
            .iter()
            .zip(&combined.weights)
            .zip(&weights)
        {
            assert!((weight - expected).abs() < 1e-12);
            assert_eq!(candidate.weight, Some(*weight));
        }
        for (s, dose) in [0.0, 50.0, 200.0].into_iter().enumerate() {
            let own = [0, 1].map(|i| exposure(&setup.fits[i], dose));
            let expected = weights[0] * own[0] + weights[1] * own[1];
            let found = &combined.outputs[s];
            assert!(
                (found.mean - expected).abs() < 1e-5 * expected.max(1.0),
                "{found:?} {expected}"
            );
            let spread = weights[0] * weights[1] * (own[0] - own[1]).powi(2);
            assert!((found.between_model_variance - spread).abs() < 1e-4 * spread.max(1.0));
            assert_eq!(found.within_model_variance, 0.0);
        }
    }
    let decision = report.decision.unwrap();
    assert_eq!(decision.scenario.as_deref(), Some("high"));
    // Winner only, equal, and each model left out.
    let rules: Vec<&str> = report.sensitivity.iter().map(|s| s.rule.as_str()).collect();
    assert_eq!(
        rules,
        ["winner_only", "equal", "without:iiv-ka", "without:fixed-ka"]
    );
    assert_eq!(report.sensitivity[1].weights, [0.5, 0.5]);
    assert!(report.qualified);
}

#[test]
fn a_decision_reads_the_mixture_and_never_the_models_votes() {
    // The threshold between the two models' answers at the high dose: they disagree, and the
    // declared weights decide by the averaged mean, with each model's own choice beside it.
    let setup = setup();
    let own = [0, 1].map(|i| exposure(&setup.fits[i], 200.0));
    let threshold = 0.5 * (own[0] + own[1]);
    let mut request = request();
    request["decision"]["threshold"] = json!(threshold);
    for heavy in [0usize, 1] {
        let weight = |i: usize| if i == heavy { 0.9 } else { 0.1 };
        request["weights"] = json!({
            "method": "fixed", "source": "test", "rationale": "disagreement",
            "weights": {"iiv-ka": weight(0), "fixed-ka": weight(1)}
        });
        let report = run(&request);
        let meets = |value: f64| value >= threshold;
        for (candidate, value) in report.candidates.iter().zip(own) {
            let word = if meets(value) { "high" } else { "not_met" };
            assert_eq!(candidate.decision.as_deref(), Some(word));
        }
        let averaged = 0.9 * own[heavy] + 0.1 * own[1 - heavy];
        let decision = report.decision.unwrap();
        let expected = if meets(averaged) {
            DecisionVerdict::Met
        } else {
            DecisionVerdict::NotMet
        };
        assert_eq!(decision.verdict, expected, "{decision:?}");
    }
}

#[test]
fn a_failed_candidate_leaves_no_average_unless_declared_exploratory() {
    let setup = setup();
    let population = mantra_data::compile_event_document(&setup.events).unwrap();
    let stopped = FitSpec {
        max_iterations: 1,
        ..FitSpec::default()
    };
    let short = fit_model(
        &setup.packages[1],
        &stopped,
        &population,
        &RuntimePolicy::default(),
        None,
    )
    .unwrap()
    .result;
    assert!(!short.converged());
    let candidates = candidates([Some(setup.fits[0].clone()), Some(short)]);
    let mut request = request();
    request["weights"] = json!({
        "method": "fixed", "source": "test", "rationale": "a failure",
        "weights": {"iiv-ka": 0.3, "fixed-ka": 0.7}
    });
    let report = run_with(&request, &candidates, &setup.events, None).unwrap();
    assert_eq!(report.status, ReportStatus::Incomplete);
    assert!(report.combined.is_none() && report.decision.is_none() && !report.qualified);
    assert!(report.candidates[1].ineligible_because[0].contains("did not converge"));
    assert_eq!(report.candidates[1].weight, Some(0.7));

    request["failures"] = json!({"failed_candidate": "exploratory_survivors"});
    let report = run_with(&request, &candidates, &setup.events, None).unwrap();
    assert_eq!(report.status, ReportStatus::ExploratorySurvivors);
    let combined = report.combined.unwrap();
    assert_eq!(combined.weights, [1.0, 0.0]);
    assert!((combined.removed_weight - 0.7).abs() < 1e-12);
    assert!(!report.qualified);
    assert_eq!(
        report.decision.unwrap().verdict,
        DecisionVerdict::Indeterminate
    );
}

#[test]
fn a_fit_of_other_records_and_a_duplicate_are_refused_by_name() {
    let setup = setup();
    let mut other = setup.events.clone();
    for record in &mut other.records {
        if let EventKind::Observation { value, .. } = &mut record.event {
            *value *= 1.1;
        }
    }
    let fits = setup.fits.clone().map(Some);
    let report = run_with(&request(), &candidates(fits), &other, None).unwrap();
    assert_eq!(report.status, ReportStatus::Incomplete);
    assert!(report.candidates[0].ineligible_because[0].contains("other records"));

    let mut same = candidates(setup.fits.clone().map(Some));
    same[1].package = setup.packages[0].clone();
    same[1].fit = Some(setup.fits[0].clone());
    let error = run_with(&request(), &same, &setup.events, None).unwrap_err();
    assert!(error.to_string().contains("double its weight"), "{error}");

    let mut wrong_unit = request();
    wrong_unit["target"]["endpoint"] = json!("CONC");
    let report = run(&wrong_unit);
    assert!(report.candidates[0].ineligible_because[0].contains("no endpoint `CONC`"));

    // A dry run judges and combines nothing.
    let parsed: ModelAveragingRequest = serde_json::from_value(request()).unwrap();
    let report = inspect(&Inputs {
        request: &parsed,
        candidates: &candidates(setup.fits.clone().map(Some)),
        events: &setup.events,
        target: &Resolved::DerivedMetric {
            template: setup.events.clone(),
        },
        policy: &RuntimePolicy::default(),
        checkpoint: None,
    })
    .unwrap();
    assert!(report.combined.is_none() && report.candidates[0].aic.is_some());
}

#[test]
fn a_bootstrap_selects_by_its_criterion_at_any_thread_count() {
    let setup = setup();
    let mut request = request();
    request["weights"] =
        json!({"method": "bootstrap_selection", "replicates": 6, "criterion": "aic"});
    request["target"]["population"] = json!({"kind": "population", "virtual_subjects": 4});
    request["combination"] = json!("subject_distribution");
    request["failures"] = json!({"max_failed_draw_fraction": 0.9});
    let candidates = candidates(setup.fits.clone().map(Some));
    let run = |threads| run_with(&request, &candidates, &setup.events, Some(threads)).unwrap();
    let report = run(1);
    let coordinates: Vec<usize> = report
        .candidates
        .iter()
        .map(|c| c.estimated_coordinates.len())
        .collect();
    // Five fixed and residual coordinates, and a full 3 x 3 or 2 x 2 covariance.
    assert_eq!(coordinates, [11, 8]);
    let bootstrap = report.bootstrap.as_ref().unwrap();
    assert_eq!((bootstrap.replicates.len(), bootstrap.units), (6, 8));
    let mut chosen = [0usize; 2];
    for one in &bootstrap.replicates {
        let criterion: Vec<Option<f64>> = one.fits.iter().map(|f| f.criterion).collect();
        for (fit, k) in one.fits.iter().zip(&coordinates) {
            if let (Some(value), Some(objective)) = (fit.criterion, fit.objective) {
                assert_eq!(value, aic(objective, *k));
            }
        }
        if one.failure.is_some() {
            assert!(criterion.contains(&None));
            continue;
        }
        let expected = oracle::selected(&criterion, &coordinates).unwrap();
        assert_eq!(one.selected.as_ref(), Some(&report.candidates[expected].id));
        assert!(one.subjects.iter().all(|s| s.len() == 4));
        chosen[expected] += 1;
    }
    let usable = bootstrap.replicates_with_values;
    assert!(usable > 0, "{bootstrap:#?}");
    let combined = report.combined.as_ref().unwrap();
    let frequencies = chosen.map(|count| count as f64 / usable as f64);
    assert_eq!(combined.weights, frequencies);
    let bytes = serde_json::to_vec(&report).unwrap();
    for threads in [2, 8] {
        assert_eq!(
            serde_json::to_vec(&run(threads)).unwrap(),
            bytes,
            "{threads} threads"
        );
    }
}

#[test]
fn a_request_that_mixes_the_procedures_is_refused_by_name() {
    let cases: Vec<(&str, Value, &str)> = vec![
        (
            "/candidates/1/events",
            json!({"path": "own"}),
            "same records only",
        ),
        ("/candidates/1/id", json!("iiv-ka"), "given twice"),
        ("/interval_level", json!(1.0), "interval_level"),
        ("/prespecification/declared", json!(true), "no sha256"),
        (
            "/weights",
            json!({"method": "fixed", "source": "s", "rationale": "r",
                   "weights": {"iiv-ka": 0.5, "fixed-ka": 0.6}}),
            "sum to one",
        ),
        (
            "/weights",
            json!({"method": "fixed", "source": "s", "rationale": "r", "weights": {"iiv-ka": 1.0}}),
            "every candidate",
        ),
        ("/target/scenarios/2/value", json!(10.0), "increasing order"),
        (
            "/target/contrast",
            json!({"reference": "none", "kind": "ratio"}),
            "no scenario",
        ),
    ];
    for (pointer, value, expected) in cases {
        let mut document = request();
        let (parent, key) = pointer.rsplit_once('/').unwrap();
        document
            .pointer_mut(parent)
            .unwrap()
            .as_object_mut()
            .unwrap()
            .insert(key.into(), value);
        let parsed: ModelAveragingRequest = serde_json::from_value(document).unwrap();
        let error = parsed.validate().unwrap_err().to_string();
        assert!(error.contains(expected), "{pointer}: {error}");
    }
    let mut twice = request();
    twice["weights"] =
        json!({"method": "bootstrap_selection", "replicates": 5, "criterion": "aic"});
    twice["parameter_uncertainty"] = json!({"kind": "recorded"});
    let parsed: ModelAveragingRequest = serde_json::from_value(twice).unwrap();
    assert!(parsed
        .validate()
        .unwrap_err()
        .to_string()
        .contains("counted twice"));
}

/// A population target over each fit's recorded parameter draws: the same bits at every thread
/// count, each model's own spread in the result, and a mean that is the closed form averaged over
/// that model's own effects.
#[test]
fn a_population_target_over_recorded_draws_is_the_same_at_any_thread_count() {
    use mantra_fit::{
        record_parameter_uncertainty, ParameterUncertaintyRequest, UncertaintyDrawRequest,
    };
    let setup = setup();
    let population = mantra_data::compile_event_document(&setup.events).unwrap();
    let fits = [0, 1].map(|i| {
        let AnyFitResult::SingleLevel(mut fit) = setup.fits[i].clone() else {
            panic!("a single-level fit");
        };
        let request = ParameterUncertaintyRequest {
            draws: Some(UncertaintyDrawRequest {
                count: 12,
                ..UncertaintyDrawRequest::default()
            }),
            ..ParameterUncertaintyRequest::default()
        };
        let unavailable = record_parameter_uncertainty(
            &setup.packages[i],
            &mut fit,
            &population,
            &RuntimePolicy::default(),
            &request,
        );
        assert_eq!(unavailable, None);
        Some(AnyFitResult::SingleLevel(fit))
    });
    let mut document = request();
    document["target"]["population"] = json!({"kind": "population", "virtual_subjects": 40});
    document["parameter_uncertainty"] = json!({"kind": "recorded", "allow_unqualified": true});
    document["weights"] = json!({
        "method": "fixed", "source": "test", "rationale": "both models matter",
        "weights": {"iiv-ka": 0.4, "fixed-ka": 0.6}
    });
    let at = |threads: usize| {
        let candidates = candidates(fits.clone());
        run_with(&document, &candidates, &setup.events, Some(threads)).unwrap()
    };
    let one = at(1);
    let bits = |report: &ModelAveragingReport| serde_json::to_vec(report).unwrap();
    assert_eq!(bits(&one), bits(&at(2)));
    assert_eq!(bits(&one), bits(&at(8)));
    let combined = one.combined.as_ref().unwrap();
    let high = &combined.outputs[2];
    assert!(high.within_model_variance > 0.0 && high.mean_monte_carlo_error.is_some());
    // 200 mg over CL: the mean of 1 / CL_i over its lognormal effect, to a few percent of the
    // population's and the draws' own spread.
    let expected: f64 = [0.4, 0.6]
        .iter()
        .zip(&setup.fits)
        .map(|(weight, fit)| {
            let variance = fit.model().random_effects[0].covariance[0][0];
            weight * exposure(fit, 200.0) * mantra_types::math::exp(0.5 * variance)
        })
        .sum();
    assert!(
        (high.mean / expected - 1.0).abs() < 0.08,
        "{} against {expected}",
        high.mean
    );
}

/// The setup's events with one time-invariant covariate, `STUDY`, given to each subject.
fn events_by_study(study: impl Fn(usize) -> f64) -> CanonicalEventDocument {
    let mut document = serde_json::to_value(&setup().events).unwrap();
    document["covariates"] = json!([{
        "id": "STUDY", "value": {"type": "numeric", "unit": "1", "lower": 0.0, "upper": 9.0},
        "missingness": {"policy": "forbidden"}
    }]);
    let mut subjects: Vec<String> = Vec::new();
    let mut records = Vec::new();
    for record in document["records"].as_array().unwrap() {
        let id = record["subject"].as_str().unwrap().to_string();
        if !subjects.contains(&id) {
            let value = study(subjects.len());
            records.push(
                json!({"subject": id, "time": 0.0, "order": null, "source_row": 0,
                                    "kind": "covariate_value", "covariate": "STUDY",
                                    "value": value}),
            );
            subjects.push(id);
        }
        records.push(record.clone());
    }
    for (row, record) in records.iter_mut().enumerate() {
        record["source_row"] = json!(row);
    }
    document["records"] = json!(records);
    serde_json::from_value(document).unwrap()
}

/// Two bootstrap samples, each candidate refitted from its package.
fn bootstrap(edit: &Value) -> Value {
    let mut request = request();
    request["weights"] =
        json!({"method": "bootstrap_selection", "replicates": 2, "criterion": "aic"});
    for (key, value) in edit.as_object().unwrap() {
        request["weights"][key] = value.clone();
    }
    request["failures"] = json!({"max_failed_draw_fraction": 0.9});
    request
}

#[test]
fn a_cluster_bootstrap_draws_whole_studies_within_strata() {
    let setup = setup();
    // Four studies of two subjects.
    let events = events_by_study(|i| (i / 2) as f64);
    let by_study = json!({"unit": {"kind": "cluster", "covariate": "STUDY"},
                          "criterion": "bic_subjects"});
    let refits = candidates([None, None]);
    let report = run_with(&bootstrap(&by_study), &refits, &events, None).unwrap();
    let found = report.bootstrap.as_ref().unwrap();
    assert_eq!((found.units, found.replicates.len()), (4, 2));
    let mut fitted = 0;
    for one in &found.replicates {
        for (fit, candidate) in one.fits.iter().zip(&report.candidates) {
            let (Some(value), Some(objective)) = (fit.criterion, fit.objective) else {
                continue;
            };
            // Every sample is four studies of two subjects: eight, whichever were drawn.
            let k = candidate.estimated_coordinates.len() as f64;
            let expected = 2.0 * objective + k * mantra_types::math::ln(8.0);
            assert!((value - expected).abs() < 1e-9 * expected.abs());
            fitted += 1;
        }
    }
    assert!(fitted > 0, "{found:?}");

    let refused = |edit: Value, events: &CanonicalEventDocument| {
        run_with(&bootstrap(&edit), &refits, events, None)
            .unwrap_err()
            .to_string()
    };
    let one = events_by_study(|_| 1.0);
    assert!(refused(by_study.clone(), &one).contains("at least two sampling units"));
    assert!(refused(by_study, &setup.events).contains("has no value of `STUDY`"));
}

#[test]
fn a_replicate_without_a_fit_stays_in_the_denominator() {
    let setup = setup();
    // The second candidate never converges in one iteration.
    let mut request = bootstrap(&json!({}));
    request["candidates"][1]["refit"] = json!({"max_iterations": 1});
    let fits = || candidates([Some(setup.fits[0].clone()), None]);
    let report = run_with(&request, &fits(), &setup.events, None).unwrap();
    assert_eq!(report.status, ReportStatus::Incomplete);
    let found = report.bootstrap.as_ref().unwrap();
    assert_eq!(
        (found.replicates_requested, found.replicates_with_values),
        (2, 0)
    );
    for one in &found.replicates {
        assert!(one
            .failure
            .as_ref()
            .unwrap()
            .contains("no converged fit of"));
        assert!(!one.fits[1].converged && one.selected.is_none());
    }
    assert!(report.unqualified_because[0].contains("2 of 2 replicates have no value"));

    // Declared, the selection is among the fits that converged, and the record names the other.
    request["weights"]["failed_fit"] = json!("select_among_converged");
    let report = run_with(&request, &fits(), &setup.events, None).unwrap();
    let found = report.bootstrap.as_ref().unwrap();
    assert!(found.replicates_with_values > 0, "{found:?}");
    for one in found.replicates.iter().filter(|r| r.failure.is_none()) {
        assert_eq!(one.selected.as_deref(), Some("iiv-ka"));
        assert_eq!(one.fits[1].criterion, None);
    }

    request["candidates"][0]["refit"] = json!({"max_iterations": 1});
    let packages = candidates([None, None]);
    let report = run_with(&request, &packages, &setup.events, None).unwrap();
    for one in &report.bootstrap.unwrap().replicates {
        assert_eq!(one.failure.as_deref(), Some("no candidate converged"));
    }

    // A model that cannot answer the target cannot be selected, so nothing is refitted.
    request["target"]["endpoint"] = json!("CONC");
    let report = run_with(&request, &packages, &setup.events, None).unwrap();
    assert!(report.bootstrap.is_none() && report.combined.is_none());
    assert!(report.unqualified_because[0].contains("cannot be part of the selection"));
}

#[test]
fn an_aic_pool_with_a_failure_has_no_weights_until_survivors_are_declared() {
    let setup = setup();
    let population = mantra_data::compile_event_document(&setup.events).unwrap();
    let stopped = FitSpec {
        max_iterations: 1,
        ..FitSpec::default()
    };
    let policy = RuntimePolicy::default();
    let short = fit_model(&setup.packages[1], &stopped, &population, &policy, None)
        .unwrap()
        .result;
    let candidates = candidates([Some(setup.fits[0].clone()), Some(short)]);
    let mut request = request();
    let report = run_with(&request, &candidates, &setup.events, None).unwrap();
    assert_eq!(report.status, ReportStatus::Incomplete);
    request["failures"] = json!({"failed_candidate": "exploratory_survivors"});
    let report = run_with(&request, &candidates, &setup.events, None).unwrap();
    assert_eq!(report.status, ReportStatus::ExploratorySurvivors);
    assert_eq!(report.combined.as_ref().unwrap().weights, [1.0, 0.0]);
    assert!(!report.qualified);

    // Recorded uncertainty is asked for and this fit has none.
    let mut recorded = self::request();
    recorded["parameter_uncertainty"] = json!({"kind": "recorded"});
    let report = run(&recorded);
    assert_eq!(report.status, ReportStatus::Incomplete);
    assert!(report
        .candidates
        .iter()
        .all(|c| !c.ineligible_because.is_empty()));
}

/// Every statistic and contrast against the virtual subjects' own values, which a mean and a
/// linear kernel give: exposure is proportional to the dose.
#[test]
fn statistics_and_contrasts_are_of_the_same_virtual_subjects() {
    use mantra_averaging::request::TargetSpec;
    use mantra_averaging::target::{scenario_events, DrawAnswer, Target};

    let setup = setup();
    let population = mantra_data::compile_event_document(&setup.events).unwrap();
    let mut package = setup.packages[0].clone();
    package.scientific_model = setup.fits[0].model().clone();
    let plan = mantra_fit::compile_with_held(&package, None, &population).unwrap();
    let answer = |edit: Value| -> DrawAnswer {
        let mut document = request();
        document["target"]["population"] = json!({"kind": "population", "virtual_subjects": 9});
        for (key, value) in edit.as_object().unwrap() {
            document["target"][key] = value.clone();
        }
        let parsed: ModelAveragingRequest = serde_json::from_value(document).unwrap();
        let TargetSpec::DerivedMetric(spec) = &parsed.target else {
            panic!("a metric target");
        };
        let target = Target::new(spec, &setup.events).unwrap();
        target.answer(&plan, "iiv-ka", 11, 0, &RuntimePolicy::default())
    };
    let base = answer(json!({}));
    let subjects = &base.subjects[2];
    assert_eq!(subjects.len(), 9);
    let value = |answer: &DrawAnswer, s: usize| *answer.statistics[s].as_ref().unwrap();
    assert!((value(&base, 2) - subjects.iter().sum::<f64>() / 9.0).abs() < 1e-12);
    let mut sorted = subjects.clone();
    sorted.sort_by(f64::total_cmp);

    let geometric = answer(json!({"statistic": {"kind": "geometric_mean"}}));
    let product: f64 = subjects.iter().product();
    assert!((value(&geometric, 2).powi(9) / product - 1.0).abs() < 1e-12);
    // No exposure without a dose, and no logarithm of it.
    assert!(geometric.statistics[0]
        .as_ref()
        .unwrap_err()
        .contains("no logarithm"));
    // Type 7 of nine values at 0.25 is the third.
    let quarter = answer(json!({"statistic": {"kind": "quantile", "probability": 0.25}}));
    assert_eq!(value(&quarter, 2), sorted[2]);
    for (direction, share) in [("at_least", 6.0 / 9.0), ("at_most", 4.0 / 9.0)] {
        let fraction = answer(json!({"statistic": {
            "kind": "fraction", "threshold": sorted[3], "direction": direction
        }}));
        assert_eq!(value(&fraction, 2), share);
    }
    let ratio = answer(json!({"contrast": {"reference": "low", "kind": "ratio"}}));
    assert!(ratio.subjects[2].iter().all(|r| (r - 4.0).abs() < 1e-6));
    let difference = answer(json!({"contrast": {"reference": "low", "kind": "difference"}}));
    for (found, high) in difference.subjects[2].iter().zip(subjects) {
        assert!((found - 0.75 * high).abs() < 1e-6 * high);
    }
    // A ratio over no exposure has no value, and says whose.
    let none = answer(json!({"contrast": {"reference": "placebo", "kind": "ratio"}}));
    let reason = none.statistics[2].as_ref().unwrap_err();
    assert!(
        reason.contains("virtual subject 0") && reason.contains("not finite"),
        "{reason}"
    );

    // What a scenario cannot set in its template is refused.
    let studies = events_by_study(|_| 1.0);
    let scenario = |edit: Value| serde_json::from_value(edit).unwrap();
    let set = json!({"id": "x", "value": 1.0, "covariates": {"STUDY": 3.0}});
    scenario_events(&studies, &scenario(set.clone())).unwrap();
    let error = scenario_events(&setup.events, &scenario(set)).unwrap_err();
    assert!(error.to_string().contains("given for 0 of the template's"));
    let mut undosed = setup.events.clone();
    undosed
        .records
        .retain(|record| !matches!(record.event, EventKind::Dose { .. }));
    let dosed = json!({"id": "x", "value": 1.0, "dose": 5.0});
    let error = scenario_events(&undosed, &scenario(dosed)).unwrap_err();
    assert!(error.to_string().contains("no dose record to set"));
}

/// Total exposure is the dose over each virtual subject's own clearance, so its log variance is
/// the sum of every tier's variance on clearance. A tier left out, or drawn once for everybody,
/// gives another number.
#[test]
fn every_tier_of_the_random_effects_reaches_the_target() {
    use mantra_averaging::request::TargetSpec;
    use mantra_averaging::target::Target;

    let mut events = setup().events.clone();
    let first = events.records[0].subject.clone();
    events.records.retain(|record| record.subject == first);
    let population = mantra_data::compile_event_document(&events).unwrap();
    for (path, route, variance) in [
        (
            "first_order_gaussian/fixtures/oral_occasion_cl.model.json",
            "extravascular",
            0.09 + 0.09,
        ),
        (
            "nested_random_effects/fixtures/one_compartment_period_recovery.model.json",
            "iv",
            0.04 + 0.01 + 0.01,
        ),
    ] {
        let bytes = std::fs::read(format!("{FIXTURES}/../../{path}")).unwrap();
        let package = load_model_package(&bytes).unwrap().package;
        let plan = mantra_fit::compile_with_held(&package, None, &population).unwrap();
        let clearance = &package.scientific_model.parameters;
        let clearance = clearance.iter().find(|p| p.id.0 == "CL").unwrap().value;
        let mut document = request();
        document["target"]["trajectory"]["window"]["end"] = json!(400.0);
        document["target"]["scenarios"] = json!([{"id": "x", "value": 1.0, "dose": 100.0}]);
        let mut events = events.clone();
        if route == "iv" {
            for record in &mut events.records {
                if let EventKind::Dose { administration, .. } = &mut record.event {
                    *administration = mantra_types::DoseAdministration::Iv;
                }
            }
        }
        let answer = |population: Value| {
            let mut document = document.clone();
            document["target"]["population"] = population;
            let parsed: ModelAveragingRequest = serde_json::from_value(document).unwrap();
            let TargetSpec::DerivedMetric(spec) = &parsed.target else {
                panic!("a metric target");
            };
            let target = Target::new(spec, &events).unwrap();
            assert_eq!(target.outputs(), 1);
            target.answer(&plan, "tiers", 11, 0, &RuntimePolicy::default())
        };
        let typical = answer(json!({"kind": "typical"}));
        let expected = 100.0 / clearance;
        let found = *typical.statistics[0].as_ref().unwrap();
        assert!((found / expected - 1.0).abs() < 1e-3, "{found} {expected}");

        let drawn = answer(json!({"kind": "population", "virtual_subjects": 4000}));
        let logs: Vec<f64> = drawn.subjects[0]
            .iter()
            .map(|v| mantra_types::math::ln(*v))
            .collect();
        let mean = logs.iter().sum::<f64>() / logs.len() as f64;
        let spread = logs.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (logs.len() - 1) as f64;
        // The standard error of a variance over 4000 draws is 2.2% of it.
        assert!(
            (spread / variance - 1.0).abs() < 0.08,
            "{path}: {spread} against {variance}"
        );
    }
}

#[test]
fn a_unit_is_compared_and_declared_weights_take_other_records() {
    let setup = setup();
    // A unit is compared, never converted; a model that declares none is taken on trust and says so.
    let trusted = run(&request());
    assert!(trusted.candidates[0].notes[0].contains("taken on trust"));
    let mut document = serde_json::to_value(&setup.packages[0]).unwrap();
    document["scientific_model"]["endpoints"][0]["unit"] = json!({"symbol": "ng/mL"});
    let package: ModelPackage = serde_json::from_value(document).unwrap();
    let population = mantra_data::compile_event_document(&setup.events).unwrap();
    let plan = mantra_fit::compile_with_held(&setup.packages[0], None, &population).unwrap();
    let parsed: ModelAveragingRequest = serde_json::from_value(request()).unwrap();
    let mantra_averaging::request::TargetSpec::DerivedMetric(spec) = &parsed.target else {
        panic!("a metric target");
    };
    let target = mantra_averaging::target::Target::new(spec, &setup.events).unwrap();
    let error = target.check(&package, &plan).unwrap_err().to_string();
    assert!(error.contains("is in `ng/mL`, not `mg/L`"), "{error}");

    // Declared weights take a model fitted to records of its own, which a criterion refuses.
    let mut other = setup.events.clone();
    for record in &mut other.records {
        if let EventKind::Observation { value, .. } = &mut record.event {
            *value *= 1.1;
        }
    }
    let mut fixed = request();
    fixed["candidates"][1]["events"] = json!({"path": "own"});
    fixed["weights"] = json!({
        "method": "fixed", "source": "test", "rationale": "two studies",
        "weights": {"iiv-ka": 0.5, "fixed-ka": 0.5}
    });
    let mut own = candidates(setup.fits.clone().map(Some));
    own[1].events = Some(other);
    let report = run_with(&fixed, &own, &setup.events, None).unwrap();
    assert_eq!(report.status, ReportStatus::Complete, "{report:#?}");

    let error = run_with(&fixed, &own[..1], &setup.events, None).unwrap_err();
    assert!(error.to_string().contains("one set of files"));
}
