//! The gradient of each criterion statistic with respect to a shared dose, against the closed
//! form of the one-compartment oral model of `validation/decision`, and the places a gradient
//! must not be reported: ties between realisations, a missing or malformed point, seeds that
//! cannot be keyed. A subject's AUC(0-12) under a dose `d` at 0 h is `d * A(wt)`, so a criterion
//! over twelve subjects differentiates by hand.

use mantra_data::{CanonicalEventDocument, EventKind};
use mantra_design::{
    decision_sensitivities, Assignment, DecisionRequest, DecisionSensitivityReport,
};
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};
use mantra_types::math;
use serde_json::{json, Value};

const WTS: [f64; 12] = [
    6.0, 9.0, 12.0, 16.0, 22.0, 28.0, 35.0, 42.0, 50.0, 58.0, 64.0, 70.0,
];
const DOSE: f64 = 20.0;

fn unit_auc(wt: f64) -> f64 {
    let (cl, v, ka) = (4.0 * math::powf(wt / 70.0, 0.75), 20.0 * wt / 70.0, 1.2);
    let k = cl / v;
    let t = 12.0;
    ka / (v * (ka - k)) * ((1.0 - math::exp(-k * t)) / k - (1.0 - math::exp(-ka * t)) / ka)
}

fn fixtures() -> (ExecutableModelPlan, CanonicalEventDocument, String) {
    let root = format!(
        "{}/../../validation/decision/fixtures",
        env!("CARGO_MANIFEST_DIR")
    );
    let package =
        load_model_package(&std::fs::read(format!("{root}/decision_oral.model.json")).unwrap())
            .unwrap()
            .package;
    let hash = package.semantic_hash().unwrap();
    let model = package.compile().unwrap();
    let document = mantra_data::load_event_document(
        &std::fs::read(format!("{root}/decision_oral.events.json")).unwrap(),
    )
    .unwrap()
    .document;
    (model, document, hash)
}

fn metric() -> Value {
    json!({"target": {"endpoint": "DV"},
           "trajectory": {"kind": "continuous_prediction",
                          "window": {"start": 0.0, "end": 12.0}, "event_side": "after"},
           "metric": {"kind": "integral"}})
}

fn loss(error: &str, target: f64, reduction: &str) -> Value {
    json!({"id": "c", "role": "objective",
           "statistic": {"kind": "target_loss", "metric": metric(), "error": error,
                          "target": target, "reduction": reduction}})
}

fn summary(which: &str) -> Value {
    json!({"id": "c", "role": "objective", "direction": "minimize",
           "statistic": {"kind": "metric_summary", "summary": which, "metric": metric()}})
}

fn request(domain: Value, criterion: Value) -> DecisionRequest {
    serde_json::from_value(json!({
        "schema_version": "mantra.decision-request/v1alpha1",
        "decisions": [{"id": "d", "kind": "event_amount", "selector": {"kind": "all_doses"},
                        "domain": domain, "unit": "mg"}],
        "criteria": [criterion],
        "strategy": {"kind": "optimize"}
    }))
    .unwrap()
}

fn bounded() -> Value {
    json!({"kind": "continuous", "lower": 1.0, "upper": 500.0})
}

fn point(dose: f64) -> Assignment {
    Assignment::from([("d".to_string(), vec![dose])])
}

fn sensitivities(
    request: &DecisionRequest,
    point: Option<&Assignment>,
    edit: impl FnOnce(&mut CanonicalEventDocument),
) -> mantra_types::Result<DecisionSensitivityReport> {
    let (model, mut document, hash) = fixtures();
    edit(&mut document);
    decision_sensitivities(
        &model,
        &document,
        request,
        point,
        &RuntimePolicy::default(),
        &hash,
    )
}

fn gradient(request: &DecisionRequest) -> f64 {
    let report = sensitivities(request, Some(&point(DOSE)), |_| {}).unwrap();
    let criterion = &report.criteria[0];
    assert_eq!(
        format!("{:?}", criterion.status),
        "Differentiable",
        "{:?}",
        criterion.reason
    );
    assert_eq!(criterion.gradient.len(), 1);
    criterion.gradient[0]
}

fn close(got: f64, want: f64) {
    assert!(
        (got - want).abs() <= 1e-5 * want.abs().max(1e-6),
        "gradient {got} vs closed form {want}"
    );
}

fn auc_all() -> Vec<f64> {
    WTS.iter().map(|w| unit_auc(*w)).collect()
}

fn mean(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len() as f64
}

#[test]
fn a_summary_differentiates_to_the_unit_auc_of_the_realisation_that_defines_it() {
    // d/dd of the AUC of one subject is its unit AUC; the mean averages them, the extremes pick
    // one subject, and the median averages the two middle ones (twelve subjects).
    let a = auc_all();
    let mut sorted = a.clone();
    sorted.sort_by(f64::total_cmp);
    close(gradient(&request(bounded(), summary("mean"))), mean(&a));
    close(gradient(&request(bounded(), summary("minimum"))), sorted[0]);
    close(
        gradient(&request(bounded(), summary("maximum"))),
        sorted[11],
    );
    close(
        gradient(&request(bounded(), summary("median"))),
        0.5 * (sorted[5] + sorted[6]),
    );
}

#[test]
fn an_odd_median_differentiates_to_the_middle_realisations_own_unit_auc() {
    let subjects = ["child-02", "child-05", "child-11"];
    let mut criterion = summary("median");
    criterion["scope"] = json!({"kind": "subjects", "subjects": subjects});
    let mut picked = [unit_auc(9.0), unit_auc(22.0), unit_auc(64.0)];
    picked.sort_by(f64::total_cmp);
    close(gradient(&request(bounded(), criterion)), picked[1]);
}

#[test]
fn each_error_kind_and_reduction_differentiates_by_the_chain_rule() {
    let a = auc_all();
    let n = a.len() as f64;
    let target = mean(&a) * DOSE;
    let values: Vec<f64> = a.iter().map(|x| DOSE * x).collect();
    // Absolute error: e_i = d A_i - T, de/dd = A_i.
    let e: Vec<f64> = values.iter().map(|v| v - target).collect();
    let mse = e.iter().map(|x| x * x).sum::<f64>() / n;
    close(
        gradient(&request(
            bounded(),
            loss("absolute", target, "mean_squared_error"),
        )),
        e.iter().zip(&a).map(|(e, a)| 2.0 * e * a).sum::<f64>() / n,
    );
    close(
        gradient(&request(bounded(), loss("absolute", target, "rmse"))),
        e.iter().zip(&a).map(|(e, a)| e * a).sum::<f64>() / (n * mse.sqrt()),
    );
    close(
        gradient(&request(
            bounded(),
            loss("absolute", target, "mean_absolute_error"),
        )),
        e.iter().zip(&a).map(|(e, a)| e.signum() * a).sum::<f64>() / n,
    );
    // Relative error: r_i = e_i / T, dr/dd = A_i / T.
    let r: Vec<f64> = e.iter().map(|e| e / target).collect();
    let rmse = (r.iter().map(|x| x * x).sum::<f64>() / n).sqrt();
    close(
        gradient(&request(bounded(), loss("relative", target, "rmse"))),
        r.iter().zip(&a).map(|(r, a)| r * a / target).sum::<f64>() / (n * rmse),
    );
    // Log ratio: l_i = ln(d A_i / T), dl/dd = 1 / d for every subject.
    let l: Vec<f64> = values.iter().map(|v| math::ln(v / target)).collect();
    close(
        gradient(&request(
            bounded(),
            loss("log_ratio", target, "mean_squared_error"),
        )),
        2.0 * mean(&l) / DOSE,
    );
    let rms = (l.iter().map(|x| x * x).sum::<f64>() / n).sqrt();
    close(
        gradient(&request(bounded(), loss("log_ratio", target, "rmse"))),
        l.iter().sum::<f64>() / DOSE / (n * rms),
    );
}

#[test]
fn a_tie_between_realisations_has_no_gradient_for_an_extremum_or_a_median() {
    // Two subjects given the same weight have the same AUC: the minimum, maximum and median then
    // sit on a tie, where the criterion is piecewise smooth and the gradient is not one number.
    let equal_weights = |document: &mut CanonicalEventDocument| {
        for record in &mut document.records {
            if let EventKind::CovariateValue { value, .. } = &mut record.event {
                if record.subject.0 == "child-02" {
                    *value = Some(mantra_data::SeriesValue::Number(6.0));
                }
            }
        }
    };
    let check = |which: &str, expected: &str| {
        let report = sensitivities(
            &request(bounded(), summary(which)),
            Some(&point(DOSE)),
            equal_weights,
        )
        .unwrap();
        let criterion = &report.criteria[0];
        assert_eq!(
            format!("{:?}", criterion.status),
            "NonDifferentiable",
            "{which}"
        );
        assert_eq!(criterion.reason.as_deref(), Some(expected), "{which}");
        assert!(criterion.gradient.is_empty());
    };
    // child-01 and child-02 are now the two lightest (largest AUC): a tie for the maximum.
    check("maximum", "two realisations tie for the extremum");
    // Median of twelve is the mean of the 6th and 7th order statistics, which are not tied...
    let report = sensitivities(
        &request(bounded(), summary("median")),
        Some(&point(DOSE)),
        equal_weights,
    )
    .unwrap();
    assert_eq!(format!("{:?}", report.criteria[0].status), "Differentiable");
    // ... but moving the tie into the middle makes the median undefined.
    let middle_tie = |document: &mut CanonicalEventDocument| {
        for record in &mut document.records {
            if let EventKind::CovariateValue { value, .. } = &mut record.event {
                // child-06 (28 kg) and child-07 (35 kg) are the 6th and 7th lightest; equal weights
                // give equal AUCs, and with them the two middle order statistics tie.
                if record.subject.0 == "child-07" {
                    *value = Some(mantra_data::SeriesValue::Number(28.0));
                }
            }
        }
    };
    let report = sensitivities(
        &request(bounded(), summary("median")),
        Some(&point(DOSE)),
        middle_tie,
    )
    .unwrap();
    let criterion = &report.criteria[0];
    assert_eq!(format!("{:?}", criterion.status), "NonDifferentiable");
    assert_eq!(
        criterion.reason.as_deref(),
        Some("the median sits on a tie between realisations")
    );
}

#[test]
fn a_point_is_needed_unless_one_continuous_decision_declares_an_initial_value() {
    let no_initial = request(bounded(), summary("mean"));
    let error = sensitivities(&no_initial, None, |_| {})
        .unwrap_err()
        .to_string();
    assert_eq!(
        error,
        "validation error: decision `d` needs an explicit point: only a single continuous decision with an `initial` has a default"
    );
    // With an initial value the default is that value, and the report echoes it as its point.
    let with_initial = request(
        json!({"kind": "continuous", "lower": 1.0, "upper": 500.0, "initial": 35.0}),
        summary("mean"),
    );
    let report = sensitivities(&with_initial, None, |_| {}).unwrap();
    assert_eq!(report.point["d"], vec![35.0]);
    close(report.criteria[0].gradient[0], mean(&auc_all()));
    close(report.criteria[0].value.unwrap(), 35.0 * mean(&auc_all()));
}

#[test]
fn a_point_that_misses_a_decision_or_has_the_wrong_arity_is_refused_by_name() {
    let request = request(bounded(), summary("mean"));
    let empty = Assignment::new();
    assert_eq!(
        sensitivities(&request, Some(&empty), |_| {})
            .unwrap_err()
            .to_string(),
        "validation error: assignment misses decision `d`"
    );
    let two = Assignment::from([("d".to_string(), vec![10.0, 20.0])]);
    assert_eq!(
        sensitivities(&request, Some(&two), |_| {})
            .unwrap_err()
            .to_string(),
        "validation error: decision `d` needs 1 value(s), assignment has 2"
    );
}

#[test]
fn decision_seeds_are_keyed_by_source_row_so_a_shared_row_is_refused() {
    // Seeds identify the record they move by its source row; two decided subjects sharing one
    // would receive each other's seed.
    let shared_row = |document: &mut CanonicalEventDocument| {
        let row = document
            .records
            .iter()
            .find(|r| r.subject.0 == "child-01" && matches!(r.event, EventKind::Dose { .. }))
            .unwrap()
            .source_row;
        for record in &mut document.records {
            if record.subject.0 == "child-02" && matches!(record.event, EventKind::Dose { .. }) {
                record.source_row = row;
            }
        }
    };
    let error = sensitivities(
        &request(bounded(), summary("mean")),
        Some(&point(DOSE)),
        shared_row,
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("is used by subjects"), "{error}");
    assert!(
        error.contains("decision seeds are keyed by source row"),
        "{error}"
    );
}
