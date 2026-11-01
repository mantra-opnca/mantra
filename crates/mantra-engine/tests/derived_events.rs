//! Issue #255 end to end through `compute_derived_metrics`: baseline-relative responders, censored
//! times to a condition, population responder rates, empirical Bayes sources, exact tail
//! probabilities against simulated observations, denominators and thread invariance. Every
//! expected value is computed here from a closed form, independently of the engine.

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_engine::derived_metrics::{
    compute_derived_metrics, compute_derived_metrics_with_individual_effects,
    compute_derived_metrics_with_parameter_draws, individual_effects_from_diagnostics,
    individual_effects_from_evaluation, DerivedMetricReport, DerivedMetricRequest,
    EventTimeObservation, IndicatorState, MetricOutput, MetricResult, MetricStatus, ParameterDraw,
    ParameterDraws,
};
use mantra_engine::{compute_population_diagnostics, evaluate_population, DiagnosticsConfig};
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};
use mantra_types::math;
use serde_json::{json, Value};

const DOSE: f64 = 100.0;
const CL: f64 = 4.0;
const V: f64 = 20.0;
const KA: f64 = 1.2;

fn oral() -> (ExecutableModelPlan, SegmentedPopulation, String) {
    let package = load_model_package(include_bytes!(
        "../../../fixtures/one_compartment_oral.model.json"
    ))
    .unwrap()
    .package;
    let hash = package.semantic_hash().unwrap();
    let model = package.compile().unwrap();
    let document = load_event_document(include_bytes!(
        "../../../fixtures/one_compartment_oral.events.json"
    ))
    .unwrap()
    .document;
    (model, compile_event_document(&document).unwrap(), hash)
}

fn conc(t: f64) -> f64 {
    let k = CL / V;
    DOSE * KA / (V * (KA - k)) * (math::exp(-k * t) - math::exp(-KA * t))
}

fn request(body: Value) -> DerivedMetricRequest {
    let mut document = json!({
        "schema_version": "mantra.derived-metric-request/v1alpha2",
        "target": {"endpoint": "DV"},
    });
    document
        .as_object_mut()
        .unwrap()
        .extend(body.as_object().unwrap().clone());
    serde_json::from_value(document).unwrap()
}

fn continuous(end: f64) -> Value {
    json!({"kind": "continuous_prediction", "window": {"start": 0.0, "end": end},
           "event_side": "after"})
}

fn run(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    request: &DerivedMetricRequest,
) -> DerivedMetricReport {
    compute_derived_metrics(
        model,
        population,
        request,
        &RuntimePolicy::default(),
        "hash",
    )
    .unwrap()
}

fn metric<'a>(report: &'a DerivedMetricReport, realisation: usize, id: &str) -> &'a MetricResult {
    report.results[realisation]
        .metrics
        .iter()
        .find(|m| m.id == id)
        .unwrap()
}

/// The time after `from` at which `conc` falls to half of `conc(from)`, by bisection on the
/// closed form (the falling limb is monotone after Tmax).
fn half_life_after(from: f64) -> f64 {
    let target = 0.5 * conc(from);
    let (mut lo, mut hi) = (from, 200.0);
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if conc(mid) > target {
            lo = mid
        } else {
            hi = mid
        }
    }
    0.5 * (lo + hi)
}

#[test]
fn a_percent_decrease_from_a_declared_baseline_is_a_responder_and_an_event_time() {
    // Baseline at t = 4 (after Tmax, on the falling limb); "responder" = at least a 50% decrease
    // from baseline. The identity series compared with 50 asks a different question (is the
    // concentration itself above 50 mg/L?) and the request must keep them apart.
    let (model, population, _) = oral();
    let half = half_life_after(4.0);
    let report = run(
        &model,
        &population,
        &request(json!({
            "trajectory": continuous(48.0),
            "series": [{"id": "decrease", "transform": {
                "kind": "percent_change_from_reference", "direction": "decrease",
                "reference": {"kind": "trajectory_value", "time": 4.0}}}],
            "metrics": [
                {"id": "responder_24", "kind": "condition_at_time", "time": 24.0,
                 "condition": {"series": "decrease", "comparison": "greater_than_or_equal",
                               "threshold": 50.0, "unit": "%"}},
                {"id": "responder_6", "kind": "condition_at_time", "time": 6.0,
                 "condition": {"series": "decrease", "comparison": "greater_than_or_equal",
                               "threshold": 50.0}},
                {"id": "raw_above_50", "kind": "condition_at_time", "time": 24.0,
                 "condition": {"comparison": "greater_than_or_equal", "threshold": 50.0}},
                {"id": "time_to_response", "kind": "time_to_condition", "origin": 4.0,
                 "horizon": 48.0,
                 "condition": {"series": "decrease", "comparison": "greater_than_or_equal",
                               "threshold": 50.0}},
                {"id": "never", "kind": "time_to_condition", "origin": 4.0, "horizon": 48.0,
                 "condition": {"series": "decrease", "comparison": "greater_than_or_equal",
                               "threshold": 99.9}},
                {"id": "restricted", "kind": "restricted_event_free_time", "origin": 4.0,
                 "horizon": 48.0,
                 "condition": {"series": "decrease", "comparison": "greater_than_or_equal",
                               "threshold": 99.9}}
            ]
        })),
    );
    let state = |id: &str| match &metric(&report, 0, id).output {
        Some(MetricOutput::Indicator { state, .. }) => *state,
        other => panic!("{id}: {other:?}"),
    };
    assert_eq!(state("responder_24"), IndicatorState::True);
    assert_eq!(state("responder_6"), IndicatorState::False);
    assert_eq!(state("raw_above_50"), IndicatorState::False);
    match &metric(&report, 0, "time_to_response").output {
        Some(MetricOutput::EventTime {
            observation: EventTimeObservation::ExactEvent { time },
            origin,
            horizon,
        }) => {
            assert!(
                (time - (half - 4.0)).abs() < 1e-6,
                "{time} vs {}",
                half - 4.0
            );
            assert_eq!((*origin, *horizon), (4.0, 44.0));
        }
        other => panic!("{other:?}"),
    }
    // conc(48) / conc(4) is about 0.0005: a 99.95% decrease, so 99.9 is reached before 48.
    // Asking for more than the horizon allows is a right-censored observation, never a dropped
    // row: the restricted event-free time is the whole follow-up.
    match &metric(&report, 0, "never").output {
        Some(MetricOutput::EventTime { observation, .. }) => {
            let reached = 1.0 - conc(48.0) / conc(4.0) >= 0.999;
            assert_eq!(
                matches!(observation, EventTimeObservation::RightCensored { .. }),
                !reached
            );
        }
        other => panic!("{other:?}"),
    }
    assert!(metric(&report, 0, "restricted").value.unwrap() <= 44.0);
    // The report resolves every default: prevalence and detection are written out.
    let resolved = serde_json::to_value(&report.provenance.metrics[3].resolved).unwrap();
    assert_eq!(resolved["prevalent"], "already_met");
    assert_eq!(resolved["detection"], "exact");
    assert_eq!(report.provenance.series[0].unit.as_deref(), Some("%"));
}

#[test]
fn a_zero_reference_is_a_typed_status_and_a_v1alpha1_request_cannot_use_series() {
    // At t = 0 the oral concentration is exactly zero: a percent change from it has no value.
    let (model, population, _) = oral();
    let report = run(
        &model,
        &population,
        &request(json!({
            "trajectory": continuous(24.0),
            "series": [{"id": "from_zero", "transform": {
                "kind": "percent_change_from_reference", "direction": "increase",
                "reference": {"kind": "trajectory_value", "time": 0.0, "event_side": "before"}}}],
            "metrics": [{"id": "m", "kind": "condition_at_time", "time": 12.0,
                         "condition": {"series": "from_zero", "comparison": "greater_than",
                                       "threshold": 10.0}}]
        })),
    );
    assert_eq!(metric(&report, 0, "m").status, MetricStatus::ReferenceZero);
    assert!(metric(&report, 0, "m").output.is_none());
    let mut old = request(json!({
        "trajectory": continuous(24.0),
        "metrics": [{"id": "m", "kind": "crossing_count", "threshold": 1.0, "direction": "either"}]
    }));
    old.schema_version = "mantra.derived-metric-request/v1alpha1".into();
    let error = compute_derived_metrics(&model, &population, &old, &RuntimePolicy::default(), "h")
        .unwrap_err()
        .to_string();
    assert!(error.contains("v1alpha2"), "{error}");
}

#[test]
fn a_population_responder_rate_is_not_the_responder_status_of_the_typical_curve() {
    // With between-subject variability, the fraction of realisations above 0.8 mg/L at 10 h (the
    // typical curve is at 0.81 there) is a rate strictly between 0 and 1, while the typical curve
    // is simply above or below.
    let (model, population, _) = oral();
    let body = |population_layer: Value| {
        request(json!({
            "trajectory": continuous(24.0),
            "population": population_layer,
            "summary": {"indicator_interval": {"method": "clopper_pearson", "level": 0.95}},
            "metrics": [{"id": "above", "kind": "condition_at_time", "time": 10.0,
                         "condition": {"comparison": "greater_than", "threshold": 0.8}}]
        }))
    };
    let typical = run(&model, &population, &body(json!({"kind": "typical"})));
    let typical_state = match &metric(&typical, 0, "above").output {
        Some(MetricOutput::Indicator { state, .. }) => *state,
        other => panic!("{other:?}"),
    };
    assert_eq!(typical_state == IndicatorState::True, conc(10.0) > 0.8);
    let draws = run(
        &model,
        &population,
        &body(json!({"kind": "population", "draws": 400, "seed": 7})),
    );
    let summary = draws.population_summaries[0].indicator.as_ref().unwrap();
    let rate = summary.rate.unwrap();
    assert!(rate > 0.2 && rate < 0.8, "{rate}");
    assert_eq!(summary.true_count + summary.false_count, 400);
    let interval = summary.interval.as_ref().unwrap();
    assert!(interval.lower < rate && rate < interval.upper);
    assert_eq!(draws.population_summaries[0].quantity, "indicator");
    assert!(draws.population_summaries[0].quantiles.is_empty());
}

#[test]
fn a_failed_parameter_draw_stays_in_an_indicators_bounds() {
    let (model, population, _) = oral();
    let draws = ParameterDraws {
        draws: vec![
            ParameterDraw {
                source_draw: 0,
                model: Ok(model.clone()),
            },
            ParameterDraw {
                source_draw: 1,
                model: Err("did not converge upstream".into()),
            },
        ],
        source: Default::default(),
    };
    let report = compute_derived_metrics_with_parameter_draws(
        &draws,
        &population,
        &request(json!({
            "trajectory": continuous(24.0),
            "population": {"kind": "parameter_uncertainty", "variability_draws": 5, "seed": 3},
            "metrics": [{"id": "above", "kind": "condition_at_time", "time": 10.0,
                         "condition": {"comparison": "greater_than", "threshold": 0.0}}]
        })),
        &RuntimePolicy {
            capture_subject_failures: true,
            ..RuntimePolicy::default()
        },
        "hash",
    )
    .unwrap();
    let summary = report.population_summaries[0].indicator.as_ref().unwrap();
    assert_eq!(summary.requested, 10);
    assert_eq!(summary.failed_count, 5);
    assert_eq!(summary.true_count, 5);
    assert_eq!(summary.rate, Some(1.0));
    assert_eq!(summary.bounds_over_requested, (0.5, 1.0));
}

#[test]
fn an_ebe_from_an_evaluation_or_diagnostics_reproduces_the_explicit_vector() {
    // The same subject's mode read from a population evaluation and from a diagnostics report
    // gives exactly the metrics of the explicit vector; a wrong model hash, an unknown subject
    // and mislabelled effects are refused.
    let (model, population, hash) = oral();
    let mut evaluation =
        evaluate_population(&model, &population, &RuntimePolicy::default()).unwrap();
    evaluation.source = Some(mantra_engine::EvaluationSource {
        model_hash: hash.clone(),
        event_fingerprint: String::new(),
    });
    let subject = "subject-2";
    let eta = evaluation
        .subjects
        .iter()
        .find(|s| s.subject.0 == subject)
        .unwrap()
        .eta
        .clone();
    let metrics = json!([
        {"id": "auc", "kind": "integral"},
        {"id": "ttc", "kind": "time_to_condition", "origin": 0.0, "origin_event_side": "after",
         "horizon": 24.0, "condition": {"comparison": "greater_than", "threshold": 2.0}}
    ]);
    let explicit = compute_derived_metrics(
        &model,
        &population,
        &request(json!({
            "trajectory": continuous(24.0),
            "population": {"kind": "individual", "source": {"kind": "explicit", "eta": eta}},
            "metrics": metrics
        })),
        &RuntimePolicy::default(),
        &hash,
    )
    .unwrap();
    let ebe_request = request(json!({
        "trajectory": continuous(24.0),
        "population": {"kind": "individual",
                       "source": {"kind": "ebe", "artifact": "evaluation.json", "subject": subject}},
        "metrics": metrics
    }));
    let from_evaluation = individual_effects_from_evaluation(
        &evaluation,
        None,
        &model,
        &hash,
        subject,
        "population_evaluation",
        "sha",
    )
    .unwrap();
    let ebe = compute_derived_metrics_with_individual_effects(
        &model,
        &population,
        &ebe_request,
        &RuntimePolicy::default(),
        &hash,
        &from_evaluation,
    )
    .unwrap();
    let explicit_subject = explicit
        .results
        .iter()
        .find(|r| r.subject.0 == subject)
        .unwrap();
    assert_eq!(ebe.results.len(), 1);
    assert_eq!(ebe.results[0].metrics, explicit_subject.metrics);
    let provenance = ebe.provenance.individual_effects.as_ref().unwrap();
    assert_eq!(provenance.eta_labels, vec!["ETA_CL", "ETA_V", "ETA_KA"]);
    assert_eq!(
        provenance.objective.as_deref(),
        Some(evaluation.objective_name.as_str())
    );

    let diagnostics = compute_population_diagnostics(
        &model,
        &population,
        &hash,
        &RuntimePolicy::default(),
        &evaluation,
        &DiagnosticsConfig::default(),
    )
    .unwrap();
    let from_diagnostics =
        individual_effects_from_diagnostics(&diagnostics, &model, &hash, subject, "sha").unwrap();
    assert_eq!(from_diagnostics.eta, from_evaluation.eta);

    let wrong_hash =
        individual_effects_from_evaluation(&evaluation, None, &model, "other", subject, "e", "s");
    assert!(wrong_hash.unwrap_err().to_string().contains("model hash"));
    assert!(
        individual_effects_from_diagnostics(&diagnostics, &model, &hash, "nobody", "s").is_err()
    );
    let mut relabelled = diagnostics.clone();
    relabelled.eta_shrinkage.swap(0, 1);
    let error = individual_effects_from_diagnostics(&relabelled, &model, &hash, subject, "s")
        .unwrap_err()
        .to_string();
    assert!(error.contains("in order"), "{error}");
}

fn binomial_plan(n: f64) -> ExecutableModelPlan {
    let mut document: Value = serde_json::from_slice(include_bytes!(
        "../../../fixtures/one_compartment_oral.model.json"
    ))
    .unwrap();
    let science = &mut document["scientific_model"];
    science["endpoints"][0]["likelihood"] = json!({
        "kind": "distribution", "family": "binomial",
        "parameters": {"n": {"constant": {"value": n}}, "theta": {"prediction": {"link": "logit"}}}
    });
    science["parameters"]
        .as_array_mut()
        .unwrap()
        .retain(|p| p["role"] != "residual");
    load_model_package(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn binomial_tail(n: u64, p: f64, at_least: u64) -> f64 {
    let mut total = 0.0;
    for k in at_least..=n {
        let mut coefficient = 1.0;
        for j in 0..k {
            coefficient *= (n - j) as f64 / (j + 1) as f64;
        }
        total += coefficient * p.powi(k as i32) * (1.0 - p).powi((n - k) as i32);
    }
    total
}

#[test]
fn an_exact_binomial_tail_matches_its_closed_form_and_simulated_observations() {
    // The endpoint is a count out of 10 with success probability expit(C(t)). The exact
    // `P[Y >= 7]` and `P[Y > 7]` differ by `P[Y = 7]`; thresholding the prediction scale instead
    // (is expit(C) >= 0.7?) answers neither. Simulated observations through the endpoint's own
    // sampler agree with the exact tail to Monte Carlo error.
    let (_, population, _) = oral();
    let plan = binomial_plan(10.0);
    let time = 6.0;
    let p = 1.0 / (1.0 + math::exp(-conc(time)));
    let report = run(
        &plan,
        &population,
        &request(json!({
            "trajectory": {"kind": "sampled_prediction", "times": [1.0, 6.0, 12.0],
                           "interpolation": "linear_trapezoid"},
            "metrics": [
                {"id": "ge7", "kind": "probability_of_condition", "time": 6.0,
                 "condition": {"comparison": "greater_than_or_equal", "threshold": 7.0}},
                {"id": "gt7", "kind": "probability_of_condition", "time": 6.0,
                 "condition": {"comparison": "greater_than", "threshold": 7.0}}
            ]
        })),
    );
    let ge7 = metric(&report, 0, "ge7").value.unwrap();
    let gt7 = metric(&report, 0, "gt7").value.unwrap();
    assert!((ge7 - binomial_tail(10, p, 7)).abs() < 1e-9, "{ge7}");
    assert!((gt7 - binomial_tail(10, p, 8)).abs() < 1e-9, "{gt7}");
    assert!(ge7 > gt7);
    match &metric(&report, 0, "ge7").output {
        Some(MetricOutput::Scalar { basis, .. }) => {
            assert_eq!(basis.as_deref(), Some("exact_conditional_tail"))
        }
        other => panic!("{other:?}"),
    }

    let draws = 4000;
    let observed = run(
        &plan,
        &population,
        &request(json!({
            "trajectory": {"kind": "observed_outcome", "times": [1.0, 6.0, 12.0],
                           "interpolation": "linear_trapezoid", "noise_draws": draws, "seed": 11},
            "metrics": [{"id": "ge7", "kind": "condition_at_time", "time": 6.0,
                         "condition": {"comparison": "greater_than_or_equal", "threshold": 7.0}}]
        })),
    );
    let rate = observed.population_summaries[0]
        .indicator
        .as_ref()
        .unwrap()
        .rate
        .unwrap();
    let se = (ge7 * (1.0 - ge7) / draws as f64).sqrt();
    assert!((rate - ge7).abs() < 4.0 * se, "{rate} vs {ge7} (se {se})");
}

#[test]
fn issue_255_metrics_are_bitwise_invariant_across_thread_counts() {
    let (model, population, _) = oral();
    let body = request(json!({
        "trajectory": continuous(24.0),
        "population": {"kind": "population", "draws": 60, "seed": 5},
        "series": [{"id": "avg", "transform": {"kind": "moving_time_average", "width": 4.0,
                    "alignment": "trailing", "incomplete_window": "shorten_and_report"}}],
        "metrics": [
            {"id": "episodes", "kind": "episodes",
             "condition": {"comparison": "greater_than", "threshold": 2.0},
             "events": {"exit_threshold": 1.5}},
            {"id": "ttc", "kind": "time_to_condition", "origin": 0.0,
             "origin_event_side": "after", "horizon": 24.0,
             "condition": {"series": "avg", "comparison": "greater_than", "threshold": 2.5}},
            {"id": "burden", "kind": "excess_integral", "threshold": 2.0}
        ]
    }));
    let at = |threads| {
        serde_json::to_value(
            compute_derived_metrics(
                &model,
                &population,
                &body,
                &RuntimePolicy {
                    num_threads: Some(threads),
                    ..RuntimePolicy::default()
                },
                "hash",
            )
            .unwrap()
            .results,
        )
        .unwrap()
    };
    assert_eq!(at(1), at(4));
}
