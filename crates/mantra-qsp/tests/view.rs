//! `mantra qsp simulate --fit` (issue #329, slice 2, `docs/qsp.md` "Residual and trajectory
//! views"): every measured record at the fit's estimates, its residual tied back to the fit's own
//! objective, a validation experiment's labelled a held-out protocol prediction, and a band only
//! where a measurement law is declared.

use mantra_model::{load_model_package, ModelPackage, RuntimePolicy};
use mantra_qsp::fit::{fit, Outcome};
use mantra_qsp::protocol::Split;
use mantra_qsp::view::{fitted_view, BandMethod, BandRequest, RecordRole, RecordState};
use mantra_qsp::{QspCalibrationRequest, QspFitResult, QspMeasurements, QspProtocol};
use mantra_types::math::ln;
use serde_json::{json, Value};

const EXAMPLE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../examples/models/qsp-ligand-receptor-signal"
);

fn read(name: &str) -> Vec<u8> {
    std::fs::read(format!("{EXAMPLE}/{name}")).unwrap()
}

fn package() -> ModelPackage {
    load_model_package(&read("model.json")).unwrap().package
}

fn protocol() -> QspProtocol {
    serde_json::from_slice(&read("protocol.json")).unwrap()
}

fn measurements() -> QspMeasurements {
    serde_json::from_slice(&read("measurements.json")).unwrap()
}

fn request(name: &str) -> QspCalibrationRequest {
    serde_json::from_slice(&read(name)).unwrap()
}

fn with_meaning(meaning: &str) -> QspCalibrationRequest {
    let mut value: Value = serde_json::from_slice(&read("request-wrc.json")).unwrap();
    value["objective"]["variance_meaning"] = json!(meaning);
    serde_json::from_value(value).unwrap()
}

fn threads(n: usize) -> RuntimePolicy {
    RuntimePolicy {
        num_threads: Some(n),
        ..RuntimePolicy::default()
    }
}

fn fitted(request: &QspCalibrationRequest) -> QspFitResult {
    let result = fit(
        &package(),
        &protocol(),
        &measurements(),
        request,
        &threads(2),
    )
    .unwrap();
    assert_eq!(result.outcome, Outcome::Fitted);
    result
}

fn estimate(result: &QspFitResult, id: &str) -> f64 {
    result
        .estimates
        .iter()
        .find(|e| e.parameter == id)
        .unwrap()
        .value
}

const LN_2PI: f64 = 1.837_877_066_409_345_3;

/// Under the likelihood objective the calibration records' residuals, read with the fitted
/// proportional SDs, give back the fit's own total: the predictions are at the estimates, not the
/// package's values. Every row is present with its state, the validation experiment's labelled a
/// held-out protocol prediction, and the drawn band is the proportional-normal interval.
#[test]
fn the_likelihood_views_residuals_give_back_the_fits_total() {
    let request = request("request.json");
    let result = fitted(&request);
    let view = fitted_view(
        &package(),
        &protocol(),
        &measurements(),
        &request,
        &result,
        None,
        Some(BandRequest {
            level: 0.9,
            draws: 4000,
            seed: 329,
        }),
        mantra_qsp::trajectories::TraceSelection::default(),
        &threads(2),
    )
    .unwrap();
    let records = view.fitted.as_ref().unwrap();
    assert_eq!(records.objective_name, result.header.objective_name);
    assert_eq!(
        records.band.as_ref().unwrap().method,
        BandMethod::MeasurementLawDraws
    );
    let rows = measurements().rows;
    assert_eq!(records.records.len(), rows.len());
    for (record, row) in records.records.iter().zip(&rows) {
        assert_eq!(record.experiment, row.experiment);
        assert_eq!(record.time, row.time);
    }
    let sd = |endpoint: &str| match endpoint {
        "COMPLEX" => estimate(&result, "PROP_C"),
        "SIGNAL" => estimate(&result, "PROP_S"),
        other => panic!("{other}"),
    };
    let mut total = 0.0;
    let mut held_out = 0;
    let z = 1.644_853_626_951_472_2;
    for record in &records.records {
        match record.split {
            Split::Calibration => assert_eq!(record.role, RecordRole::Calibration),
            Split::Validation => {
                assert_eq!(record.role, RecordRole::HeldOutProtocolPrediction);
                held_out += 1;
            }
        }
        if record.state != RecordState::Observed {
            assert!(record.residual.is_none() && record.observation.is_none());
            continue;
        }
        let h = record.prediction.unwrap();
        let sigma = sd(&record.endpoint) * h.abs();
        let r = record.residual.unwrap();
        assert_eq!(r, record.observation.unwrap() - h);
        if record.split == Split::Calibration {
            total += ln(sigma) + 0.5 * (r / sigma).powi(2) + 0.5 * LN_2PI;
        }
        let [lower, upper] = record.band.unwrap();
        for (found, exact) in [(lower, h - z * sigma), (upper, h + z * sigma)] {
            assert!(
                (found - exact).abs() <= 0.08 * z * sigma,
                "{} at {}: {found} against {exact}",
                record.endpoint,
                record.time
            );
        }
    }
    assert!(held_out > 0);
    assert!(records
        .records
        .iter()
        .any(|r| r.state == RecordState::Missing));
    assert!(records
        .records
        .iter()
        .any(|r| r.state == RecordState::Excluded));
    // The fit's total comes from solves that carry derivatives, whose step control differs from
    // the value-only simulation's at the solver's tolerance (rtol 1e-8): the two agree to that,
    // and a view at any other point (the package's values) misses by orders of magnitude.
    let reported = result.total.unwrap();
    assert!(
        (total - reported).abs() <= 1e-6 * reported.abs(),
        "{total} against {reported}"
    );
}

/// Under the residual cost the weighted residuals give back the cost, a band is the closed-form
/// interval under `known_inverse_variance` weights and refused by name under `relative` ones, and
/// the view is the same bytes at 1 and 8 threads.
#[test]
fn the_residual_costs_view_gives_back_the_cost_and_bands_only_known_variances() {
    let request = with_meaning("known_inverse_variance");
    let result = fitted(&request);
    let band = Some(BandRequest {
        level: 0.95,
        draws: 0,
        seed: 0,
    });
    let view = |n: usize| {
        fitted_view(
            &package(),
            &protocol(),
            &measurements(),
            &request,
            &result,
            Some(5),
            band,
            mantra_qsp::trajectories::TraceSelection::default(),
            &threads(n),
        )
        .unwrap()
    };
    let one = view(1);
    assert_eq!(
        serde_json::to_vec(&one).unwrap(),
        serde_json::to_vec(&view(8)).unwrap()
    );
    let records = one.fitted.as_ref().unwrap();
    let declared = records.band.as_ref().unwrap();
    assert_eq!(declared.method, BandMethod::KnownInverseVarianceClosedForm);
    assert!(declared.draws.is_none());
    let cost: f64 = records
        .records
        .iter()
        .filter(|r| r.split == Split::Calibration)
        .filter_map(|r| r.weighted_residual)
        .map(|r| 0.5 * r * r)
        .sum();
    // To the solver's tolerance, as above.
    let reported = result.total.unwrap();
    assert!(
        (cost - reported).abs() <= 1e-6 * reported.abs(),
        "{cost} against {reported}"
    );
    for record in records.records.iter().filter(|r| r.prediction.is_some()) {
        // Log scale, weight 1: exp(ln h -/+ 1.96).
        let h = record.prediction.unwrap();
        let [lower, upper] = record.band.unwrap();
        assert!((ln(lower) - (ln(h) - 1.959_963_984_540_054)).abs() < 1e-12);
        assert!((ln(upper) - (ln(h) + 1.959_963_984_540_054)).abs() < 1e-12);
    }

    let relative = with_meaning("relative");
    let relative_fit = fitted(&relative);
    let refused = fitted_view(
        &package(),
        &protocol(),
        &measurements(),
        &relative,
        &relative_fit,
        None,
        band,
        mantra_qsp::trajectories::TraceSelection::default(),
        &threads(1),
    )
    .unwrap_err()
    .to_string();
    assert!(
        refused.contains("WeightedResidualCost under `relative` weights states none"),
        "{refused}"
    );
}

/// A fit of other inputs is not read as this protocol's: the view refuses it.
#[test]
fn a_fit_of_other_measurements_is_refused() {
    let request = request("request.json");
    let result = fitted(&request);
    let mut other = measurements();
    if let mantra_qsp::measurements::MeasuredRecord::Observation { value } =
        &mut other.rows[0].record
    {
        *value *= 1.5;
    }
    let refused = fitted_view(
        &package(),
        &protocol(),
        &other,
        &request,
        &result,
        None,
        None,
        mantra_qsp::trajectories::TraceSelection::default(),
        &threads(1),
    )
    .unwrap_err()
    .to_string();
    assert!(refused.contains("compiled from other inputs"), "{refused}");
}
