//! A FREM report and a FREM prediction read a fit's uncertainty report (issue #212): its
//! successful draws are evaluated, a failed one is counted and never read, a report made for
//! other coordinates is refused by name, and a coordinate the report does not carry is the
//! fitted model's value.

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_fit::geometric_uncertainty::{ExperimentalMetricKind, PopulationMetricField};
use mantra_fit::{FitResult, ParameterUncertaintyReport, UncertaintyDraw};
use mantra_frem::{
    predict, report, FremPredictionMode, FremPredictionRequest, FremReportRequest,
    FREM_PREDICTION_REQUEST_SCHEMA,
};
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};
use mantra_types::Status;
use serde_json::Value;

const MODEL: &str = include_str!("../../../fixtures/frem/one_compartment_oral_frem.model.json");
const FIT: &str = include_str!("../../../fixtures/frem/one_compartment_oral_frem.fit.json");
const EVENTS: &[u8] =
    include_bytes!("../../../fixtures/frem/one_compartment_oral_frem.events.json");
const REPORT_REQUEST: &str =
    include_str!("../../../fixtures/frem/one_compartment_oral_frem.report-request.json");

fn population() -> SegmentedPopulation {
    compile_event_document(&load_event_document(EVENTS).unwrap().document).unwrap()
}

fn fit() -> FitResult {
    serde_json::from_str(FIT).unwrap()
}

/// The FREM package at the fit's estimates, as `mantra frem report --fit-result` makes it.
fn fitted_package() -> Vec<u8> {
    let mut package = load_model_package(MODEL.as_bytes()).unwrap().package;
    package.scientific_model = fit().model;
    serde_json::to_vec(&package).unwrap()
}

fn plan(population: &SegmentedPopulation) -> ExecutableModelPlan {
    let package = load_model_package(&fitted_package()).unwrap().package;
    let plan = mantra_engine::covariates::bind_series_backed_covariates(
        package.compile().unwrap(),
        &population.declarations,
    )
    .unwrap();
    mantra_engine::frem::bind_frem_declarations(plan, &population.declarations).unwrap()
}

/// The plan's own coordinates (the observed-Laplace-Hessian field's) and their labels.
fn coordinates(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
) -> (Vec<String>, Vec<f64>) {
    let policy = RuntimePolicy::default();
    let field = PopulationMetricField::new(
        plan,
        population,
        &policy,
        ExperimentalMetricKind::ObservedLaplaceHessian,
        1e-5,
        0.0,
    )
    .unwrap();
    (
        field.parameter_names().unwrap(),
        field.coordinates().unwrap(),
    )
}

fn draw(index: usize, coordinates: Option<Vec<f64>>) -> UncertaintyDraw {
    UncertaintyDraw {
        draw: index,
        status: if coordinates.is_some() {
            Status::Ok
        } else {
            Status::Failed
        },
        standard_normal: Vec::new(),
        coordinates,
        natural_values: None,
        objective: None,
        delta_objective: None,
        d_ofv: None,
        error: None,
        unconverged_blocks: Vec::new(),
    }
}

/// The fit's uncertainty report with `draws` in place of its own and the plan's coordinates.
fn uncertainty(
    labels: &[String],
    point: &[f64],
    draws: Vec<UncertaintyDraw>,
) -> ParameterUncertaintyReport {
    let mut report = fit()
        .uncertainty
        .expect("the fixture fit carries its uncertainty");
    report.coordinate_matrix_summary.parameters = labels.to_vec();
    report.fitted_point.coordinates = point.to_vec();
    report.draws = draws;
    report
}

/// Every `{estimate, standard_error, draw_quantiles}` object of a report, in document order.
fn estimates(value: &Value, out: &mut Vec<Value>) {
    match value {
        Value::Object(map) if map.contains_key("estimate") => out.push(value.clone()),
        Value::Object(map) => map.values().for_each(|v| estimates(v, out)),
        Value::Array(items) => items.iter().for_each(|v| estimates(v, out)),
        _ => {}
    }
}

fn estimates_of(report: &mantra_frem::FremReport) -> Vec<Value> {
    let mut out = Vec::new();
    estimates(&serde_json::to_value(report).unwrap(), &mut out);
    out
}

#[test]
fn a_report_reads_each_successful_draw_and_counts_a_failed_one() {
    let population = population();
    let plan = plan(&population);
    let (labels, point) = coordinates(&plan, &population);
    let request: FremReportRequest = serde_json::from_str(REPORT_REQUEST).unwrap();
    let package = fitted_package();
    let alone = report(&package, &population, None, &request).unwrap();
    // Two draws at the fitted point and a failed one between them: every quantile of every
    // quantity is its estimate, and the failure is counted.
    let drawn = uncertainty(
        &labels,
        &point,
        vec![
            draw(0, Some(point.clone())),
            draw(1, None),
            draw(2, Some(point.clone())),
        ],
    );
    let with = report(&package, &population, Some(&drawn), &request).unwrap();
    let summary = with.uncertainty.as_ref().unwrap();
    assert_eq!((summary.draws, summary.failed_draws), (2, 1));
    let (plain, drawn) = (estimates_of(&alone), estimates_of(&with));
    assert_eq!(plain.len(), drawn.len());
    assert!(!drawn.is_empty());
    for (a, b) in plain.iter().zip(&drawn) {
        let estimate = b["estimate"].as_f64().unwrap();
        assert!(
            (a["estimate"].as_f64().unwrap() - estimate).abs() <= 1e-12 * estimate.abs().max(1.0),
            "{a} vs {b}"
        );
        let quantiles = b["draw_quantiles"].as_array().unwrap();
        assert_eq!(quantiles.len(), 3);
        for q in quantiles {
            assert!(
                (q.as_f64().unwrap() - estimate).abs() <= 1e-12 * estimate.abs().max(1.0),
                "{b}"
            );
        }
        assert!(a["draw_quantiles"].is_null());
    }
    // A population parameter the report does not carry is the fitted model's value: dropping
    // `log_CL` from the coordinates leaves every estimate where it was.
    let at = labels.iter().position(|l| l == "log_CL").unwrap();
    let mut held_labels = labels.clone();
    held_labels.remove(at);
    let mut held_point = point.clone();
    held_point.remove(at);
    let mut held = uncertainty(&held_labels, &held_point, Vec::new());
    held.coordinate_matrix_summary.covariance = None;
    let without = report(&package, &population, Some(&held), &request).unwrap();
    for (a, b) in plain.iter().zip(estimates_of(&without)) {
        let estimate = a["estimate"].as_f64().unwrap();
        assert!(
            (b["estimate"].as_f64().unwrap() - estimate).abs() <= 1e-12 * estimate.abs().max(1.0),
            "{a} vs {b}"
        );
        assert!(b["standard_error"].is_null());
    }
}

#[test]
fn a_report_request_names_its_schema_and_the_models_covariates() {
    let population = population();
    let package = fitted_package();
    let wrong = FremReportRequest {
        schema_version: "mantra.frem-report-request/v0".into(),
        ..FremReportRequest::default()
    };
    let message = report(&package, &population, None, &wrong)
        .unwrap_err()
        .to_string();
    assert!(
        message.contains(
            "a FREM report request is mantra.frem-report-request/v1alpha1, not \
             mantra.frem-report-request/v0"
        ),
        "{message}"
    );
    let stranger = FremReportRequest {
        subsets: vec![vec!["WT".into(), "HT".into()]],
        ..FremReportRequest::default()
    };
    let message = report(&package, &population, None, &stranger)
        .unwrap_err()
        .to_string();
    assert!(
        message.contains("HT is not a FREM covariate of the model"),
        "{message}"
    );
    let base = include_bytes!("../../../fixtures/one_compartment_oral.model.json");
    let message = report(base, &population, None, &FremReportRequest::default())
        .unwrap_err()
        .to_string();
    assert!(
        message.contains("the fitted package is not a FREM model"),
        "{message}"
    );
}

fn prediction_request() -> FremPredictionRequest {
    FremPredictionRequest {
        schema_version: FREM_PREDICTION_REQUEST_SCHEMA.into(),
        mode: FremPredictionMode::Prospective,
        cutoff: Some(2.0),
        times: vec![24.0],
        subjects: vec!["S01".into()],
        replicates: 40,
        seed: 3,
        quantile_probabilities: vec![0.5],
    }
}

#[test]
fn a_prediction_takes_the_successful_draws_and_refuses_a_report_of_other_coordinates() {
    let population = population();
    let plan = plan(&population);
    let (labels, point) = coordinates(&plan, &population);
    let policy = RuntimePolicy::default();
    let request = prediction_request();
    let at_fit = predict(&plan, "hash", &population, None, &request, &policy).unwrap();
    // One draw at the fitted point and a failed one: the replicates all take the drawn set,
    // which is the fitted point, so the predictions are the fit's to rounding.
    let drawn = uncertainty(
        &labels,
        &point,
        vec![draw(0, None), draw(1, Some(point.clone()))],
    );
    let with = predict(&plan, "hash", &population, Some(&drawn), &request, &policy).unwrap();
    assert_eq!(with.parameter_draws_failed, 1);
    let (a, b) = (&at_fit.subjects[0], &with.subjects[0]);
    assert_eq!(b.status, Status::Ok);
    assert_eq!(a.predictions.len(), b.predictions.len());
    for (x, y) in a.predictions.iter().zip(&b.predictions) {
        assert_eq!(x.at_mode, y.at_mode);
        assert_eq!(y.replicates, 40);
        let (mx, my) = (x.mean.unwrap(), y.mean.unwrap());
        assert!((mx - my).abs() <= 1e-8 * mx.abs().max(1.0), "{mx} vs {my}");
    }
    // A report over other coordinates.
    let mut other = labels.clone();
    other[0] = "log_Q".into();
    let mismatched = uncertainty(&other, &point, vec![draw(0, Some(point.clone()))]);
    let message = predict(
        &plan,
        "hash",
        &population,
        Some(&mismatched),
        &request,
        &policy,
    )
    .unwrap_err()
    .to_string();
    assert!(
        message.contains("the uncertainty report's coordinates (log_Q,")
            && message.contains("are not the model's (log_CL,"),
        "{message}"
    );
    // Every draw failed.
    let failed = uncertainty(&labels, &point, vec![draw(0, None), draw(1, None)]);
    let message = predict(&plan, "hash", &population, Some(&failed), &request, &policy)
        .unwrap_err()
        .to_string();
    assert!(
        message.contains("the uncertainty report has no successful draw to predict from"),
        "{message}"
    );
}

#[test]
fn a_prediction_request_is_refused_by_the_field_it_gets_wrong() {
    let population = population();
    let plan = plan(&population);
    let policy = RuntimePolicy::default();
    let refuse = |request: FremPredictionRequest, plan: &ExecutableModelPlan, expected: &str| {
        let message = predict(plan, "hash", &population, None, &request, &policy)
            .unwrap_err()
            .to_string();
        assert!(
            message.contains(expected),
            "{message}\n  wanted: {expected}"
        );
    };
    let mut wrong = prediction_request();
    wrong.schema_version = "mantra.frem-prediction-request/v0".into();
    refuse(
        wrong,
        &plan,
        "a FREM prediction request is mantra.frem-prediction-request/v1alpha1, not \
         mantra.frem-prediction-request/v0",
    );
    let mut cutoff = prediction_request();
    cutoff.cutoff = Some(f64::INFINITY);
    refuse(cutoff, &plan, "the cutoff must be finite");
    let mut times = prediction_request();
    times.times = vec![1.0, f64::NAN];
    refuse(times, &plan, "requested prediction times must be finite");
    let mut quantiles = prediction_request();
    quantiles.quantile_probabilities = vec![0.5, 1.5];
    refuse(quantiles, &plan, "quantile probabilities lie in [0, 1]");
    let base = load_model_package(include_bytes!(
        "../../../fixtures/one_compartment_oral.model.json"
    ))
    .unwrap()
    .package
    .compile()
    .unwrap();
    refuse(
        prediction_request(),
        &base,
        "the model has no `frem` section: a FREM prediction conditions on modelled covariates",
    );
}

/// The retained draws (issue #380) are the values the report's quantiles were taken over: every
/// continuous contrast's column, sorted, gives the report's `draw_quantiles`; a failed draw
/// keeps its line with a reason and no values; the report names the artifact by its digest.
#[test]
fn retained_contrast_draws_reproduce_the_reports_quantiles_and_keep_a_failed_draw() {
    use mantra_frem::{
        report_with_draws, FremContrastDraws, FremDrawQuantityKind, FremDrawScale,
        FREM_CONTRAST_DRAWS_SCHEMA,
    };
    let population = population();
    let plan = plan(&population);
    let (labels, point) = coordinates(&plan, &population);
    let mut request: FremReportRequest = serde_json::from_str(REPORT_REQUEST).unwrap();
    let package = fitted_package();
    // Three distinct successful draws and a failed one.
    let moved = |scale: f64| -> Vec<f64> { point.iter().map(|v| v + scale * 0.01).collect() };
    let drawn = uncertainty(
        &labels,
        &point,
        vec![
            draw(0, Some(moved(-1.0))),
            draw(1, None),
            draw(2, Some(moved(0.5))),
            draw(3, Some(moved(2.0))),
        ],
    );
    // Not retained: no artifact, and the report's bytes carry no record of one.
    let (plain, none) = report_with_draws(&package, &population, Some(&drawn), &request).unwrap();
    assert!(none.is_none() && plain.contrast_draws.is_none());
    assert!(!serde_json::to_string(&plain)
        .unwrap()
        .contains("contrast_draws"));

    request.retain_draws = true;
    let (with, draws) = report_with_draws(&package, &population, Some(&drawn), &request).unwrap();
    let draws = draws.expect("retained draws");
    let record = with.contrast_draws.as_ref().expect("the report's record");
    assert_eq!(draws.header.schema_version, FREM_CONTRAST_DRAWS_SCHEMA);
    assert_eq!(draws.header.model_hash, with.model_hash);
    assert_eq!((record.rows, record.failed_draws), (4, 1));
    assert_eq!(record.quantities, draws.header.quantities.len());
    draws.verify(record).unwrap();
    // Retaining changes nothing else of the report.
    let mut without_record = with.clone();
    without_record.contrast_draws = None;
    assert_eq!(without_record, plain);

    // The failed draw keeps its place.
    assert_eq!(
        draws.draws.iter().map(|d| d.draw).collect::<Vec<_>>(),
        [0, 1, 2, 3]
    );
    assert!(draws.draws[1].values.is_none());
    assert!(draws.draws[1].failure.as_ref().unwrap().contains("Failed"));

    // Every continuous contrast of every subset has its shift column, and its quantiles are the
    // report's.
    let probabilities = &with.uncertainty.as_ref().unwrap().quantile_probabilities;
    let mut checked = 0;
    for subset in &with.subsets {
        for effect in &subset.effects {
            for contrast in &effect.contrasts {
                for (scale, estimate) in [
                    (FremDrawScale::Shift, Some(&contrast.shift)),
                    (FremDrawScale::Ratio, contrast.ratio.as_ref()),
                ] {
                    let Some(estimate) = estimate else { continue };
                    let column = draws
                        .header
                        .quantities
                        .iter()
                        .position(|q| {
                            q.kind == FremDrawQuantityKind::Contrast
                                && q.effect == effect.effect
                                && q.covariate == contrast.covariate
                                && q.subset == subset.subset
                                && q.value == Some(contrast.value)
                                && q.scale == scale
                        })
                        .expect("the contrast's column");
                    let mut values: Vec<f64> = draws
                        .draws
                        .iter()
                        .filter_map(|d| d.values.as_ref().map(|v| v[column]))
                        .collect();
                    assert_eq!(values.len(), 3);
                    values.sort_by(f64::total_cmp);
                    let quantiles: Vec<f64> = probabilities
                        .iter()
                        .map(|&p| {
                            mantra_types::quantile::quantile_sorted(
                                &values,
                                p,
                                mantra_types::quantile::QuantileType::Type7,
                            )
                            .unwrap()
                        })
                        .collect();
                    assert_eq!(Some(&quantiles), estimate.draw_quantiles.as_ref());
                    checked += 1;
                }
            }
        }
    }
    assert!(checked > 0);
    assert_eq!(
        checked,
        draws
            .header
            .quantities
            .iter()
            .filter(|q| q.kind == FremDrawQuantityKind::Contrast)
            .count()
    );

    // The artifact round-trips, and a tampered one is refused against the record.
    let text = draws.to_ndjson().unwrap();
    assert_eq!(text.lines().count(), 5);
    let read = FremContrastDraws::from_ndjson(&text).unwrap();
    assert_eq!(read, draws);
    let mut tampered = read.clone();
    tampered.draws[0].values.as_mut().unwrap()[0] += 1.0;
    assert!(tampered
        .verify(record)
        .unwrap_err()
        .to_string()
        .contains("digest"));

    // Without draws there is nothing to retain.
    let empty = uncertainty(&labels, &point, Vec::new());
    for uncertainty in [None, Some(&empty)] {
        let error = report_with_draws(&package, &population, uncertainty, &request).unwrap_err();
        assert!(error.to_string().contains("retain_draws needs"), "{error}");
    }
}
