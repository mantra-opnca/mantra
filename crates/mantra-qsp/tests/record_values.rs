//! Declared record values in a QSP calibration (issue #329, `docs/qsp.md` "Known measurement
//! SDs"): a known per-record measurement SD travels from the measurements, through the compiled
//! event document, to the package's likelihood, which reads it with `record_value`. Under
//! `DeterministicMechanisticLikelihood` the value is the Gaussian law with those SDs; a declared
//! missing SD on a scored record is an error, never zero; the drawn band is the record's own law;
//! and measurement data the declared objective does not read is named in the compile report.

use mantra_data::{RecordValue, RecordValueDeclaration};
use mantra_model::{load_model_package, ModelPackage, RuntimePolicy};
use mantra_qsp::compile::{Compiled, Origin};
use mantra_qsp::measurements::MeasuredRecord;
use mantra_qsp::protocol::Split;
use mantra_qsp::view::{fitted_view, BandRequest};
use mantra_qsp::{QspCalibrationRequest, QspMeasurements, QspProtocol};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::sync::OnceLock;

const EXAMPLE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../examples/models/qsp-ligand-receptor-signal"
);

const LN_2PI: f64 = 1.837_877_066_409_345_3;

fn read(name: &str) -> Vec<u8> {
    std::fs::read(format!("{EXAMPLE}/{name}")).unwrap()
}

fn protocol() -> QspProtocol {
    serde_json::from_slice(&read("protocol.json")).unwrap()
}

fn request(name: &str) -> QspCalibrationRequest {
    serde_json::from_slice(&read(name)).unwrap()
}

fn threads(n: usize) -> RuntimePolicy {
    RuntimePolicy {
        num_threads: Some(n),
        ..RuntimePolicy::default()
    }
}

/// The record value an endpoint's likelihood reads.
fn sd_id(endpoint: &str) -> String {
    format!("sd_{}", endpoint.to_lowercase())
}

/// A known SD per measurement row: near the data's own proportional noise (about 8% of the
/// measured value; 0.1 where nothing was measured), varied from row to row so that a value read
/// from the wrong record or endpoint changes the objective.
fn known_sd(index: usize, _endpoint: &str) -> f64 {
    static MEASURED: OnceLock<Vec<Option<f64>>> = OnceLock::new();
    let measured = MEASURED.get_or_init(|| {
        let measurements: QspMeasurements =
            serde_json::from_slice(&read("measurements.json")).unwrap();
        measurements
            .rows
            .iter()
            .map(|row| match row.record {
                MeasuredRecord::Observation { value } => Some(value),
                _ => None,
            })
            .collect()
    });
    let base = measured[index % measured.len()].map_or(0.1, |y| 0.08 * y.abs().max(0.01));
    base * (1.0 + 0.1 * (index % 5) as f64)
}

/// The demonstrator package with no residual parameter: each endpoint's likelihood is the full
/// normal density at the record's own declared SD.
fn known_sd_package() -> ModelPackage {
    let mut document: Value = serde_json::from_slice(&read("model.json")).unwrap();
    let model = &mut document["scientific_model"];
    for endpoint in model["endpoints"].as_array_mut().unwrap() {
        let id = endpoint["id"].as_str().unwrap().to_owned();
        let sd = json!({"op": "record_value", "id": sd_id(&id)});
        let z = json!({"op": "divide",
            "numerator": {"op": "subtract", "left": {"op": "observation"},
                "right": {"op": "prediction"}},
            "denominator": sd});
        endpoint["likelihood"] = json!({
            "kind": "custom",
            "parameters": [],
            "observed_nll": {"op": "add", "args": [
                {"op": "multiply", "args": [{"op": "constant", "value": 0.5}, z.clone(), z]},
                {"op": "log", "arg": sd},
                {"op": "constant", "value": 0.5 * LN_2PI}
            ]},
            "fisher_weight": {"op": "divide", "numerator": {"op": "constant", "value": 1.0},
                "denominator": {"op": "pow", "base": sd,
                    "exponent": {"op": "constant", "value": 2.0}}},
            // A normal density as wide as a SIGNAL record's also sums to one over the integers,
            // so its support is declared (issue #415).
            "support": "continuous"
        });
    }
    model["parameters"]
        .as_array_mut()
        .unwrap()
        .retain(|p| !matches!(p["id"].as_str(), Some("PROP_C" | "PROP_S")));
    load_model_package(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .package
}

fn proportional_package() -> ModelPackage {
    load_model_package(&read("model.json")).unwrap().package
}

/// The demonstrator's measurements, each row carrying its endpoint's known SD.
fn known_sd_measurements() -> QspMeasurements {
    let mut measurements: QspMeasurements =
        serde_json::from_slice(&read("measurements.json")).unwrap();
    measurements.record_values = [("COMPLEX", "nmol/L"), ("SIGNAL", "1")]
        .into_iter()
        .map(|(endpoint, unit)| {
            serde_json::from_value::<RecordValueDeclaration>(json!({
                "id": sd_id(endpoint),
                "value": {"type": "numeric", "unit": unit, "lower": 0.0},
                "missingness": {"policy": "explicit_states", "states": ["NOT_REPORTED"]},
                "endpoints": [endpoint],
            }))
            .unwrap()
        })
        .collect();
    for (index, row) in measurements.rows.iter_mut().enumerate() {
        row.record_values = BTreeMap::from([(
            sd_id(&row.endpoint),
            RecordValue::Number(known_sd(index, &row.endpoint)),
        )]);
    }
    measurements
}

fn compiled(
    package: &ModelPackage,
    measurements: &QspMeasurements,
    request: &QspCalibrationRequest,
) -> Compiled {
    mantra_qsp::compile(package, &protocol(), Some(measurements), Some(request)).unwrap()
}

/// The Gaussian negative log-likelihood of the calibration records with the SDs `sd` gives each
/// measurement row, from the rows and the compiled subjects' predictions, record by record.
fn oracle(
    compiled: &Compiled,
    measurements: &QspMeasurements,
    sd: impl Fn(usize, &str) -> f64,
) -> f64 {
    let rows: BTreeMap<(&str, usize), usize> = compiled
        .report
        .source_rows
        .iter()
        .filter_map(|row| match row.origin {
            Origin::Measurement { index } => Some(((row.subject.as_str(), row.source_row), index)),
            _ => None,
        })
        .collect();
    let mut total = 0.0;
    let mut scored = 0;
    for subject in &compiled.split(Split::Calibration).subjects {
        let bound =
            mantra_engine::covariates::bind_subject_covariates(&compiled.plan, subject).unwrap();
        let plan = bound.as_ref().unwrap_or(&compiled.plan);
        let predictions =
            mantra_engine::simulate_subject(plan, subject, &[], threads(1).generic_ode_solver)
                .unwrap();
        for prediction in predictions {
            let index = rows[&(subject.subject.0.as_str(), prediction.source_row)];
            let row = &measurements.rows[index];
            let MeasuredRecord::Observation { value } = row.record else {
                continue;
            };
            let sd = sd(index, &row.endpoint);
            let z = (value - prediction.prediction) / sd;
            total += 0.5 * z * z + mantra_types::math::ln(sd) + 0.5 * LN_2PI;
            scored += 1;
        }
    }
    assert!(scored > 100, "{scored}");
    total
}

/// The objective reads each record's own SD: it equals the Gaussian law written record by record
/// from the measurement rows, and moves when the SDs move.
#[test]
fn the_likelihood_objective_reads_each_records_known_sd() {
    let package = known_sd_package();
    let measurements = known_sd_measurements();
    let base = compiled(&package, &measurements, &request("request.json"));
    let calibration = base.split(Split::Calibration);
    let value = mantra_engine::evaluate_population(&base.plan, &calibration, &threads(1))
        .unwrap()
        .objective
        .unwrap();
    // The objective's solve carries sensitivities and the oracle's does not, so the two agree to
    // the integrator's tolerance, as the fitted view's residuals do (`tests/view.rs`).
    let tolerance = 1e-6 * value.abs();
    let expected = oracle(&base, &measurements, known_sd);
    assert!(
        (value - expected).abs() <= tolerance,
        "{value} against {expected}"
    );
    // Each row's SD read one row off: far outside that tolerance.
    let shifted = oracle(&base, &measurements, |index, endpoint| {
        known_sd(index + 1, endpoint)
    });
    assert!(
        (value - shifted).abs() > 100.0 * tolerance,
        "{value} against {shifted}"
    );
    // The same records with every SD doubled: a different law, a different value.
    let mut doubled = measurements.clone();
    for row in &mut doubled.rows {
        for value in row.record_values.values_mut() {
            *value = RecordValue::Number(2.0 * value.number().unwrap());
        }
    }
    let other = compiled(&package, &doubled, &request("request.json"));
    let moved = mantra_engine::evaluate_population(
        &other.plan,
        &other.split(Split::Calibration),
        &threads(1),
    )
    .unwrap()
    .objective
    .unwrap();
    assert!((moved - value).abs() > 1.0, "{moved} against {value}");
}

/// A scored record whose SD was declared not reported has no density under this likelihood: the
/// evaluation fails by name rather than reading zero.
#[test]
fn a_scored_record_with_a_missing_sd_is_an_error_never_zero() {
    let package = known_sd_package();
    let mut measurements = known_sd_measurements();
    let index = measurements
        .rows
        .iter()
        .position(|row| matches!(row.record, MeasuredRecord::Observation { .. }))
        .unwrap();
    let id = sd_id(&measurements.rows[index].endpoint);
    measurements.rows[index].record_values = BTreeMap::from([(
        id.clone(),
        RecordValue::Missing {
            missing: "NOT_REPORTED".into(),
        },
    )]);
    let missing = compiled(&package, &measurements, &request("request.json"));
    let evaluation = mantra_engine::evaluate_population(
        &missing.plan,
        &missing.split(Split::Calibration),
        &threads(1),
    );
    let message = match evaluation {
        Err(error) => error.to_string(),
        Ok(evaluation) => format!(
            "{:?} {:?} {:?}",
            evaluation.objective, evaluation.population_failure, evaluation.failures
        ),
    };
    assert!(
        message.contains(&format!("the record_value leaf '{id}'")),
        "{message}"
    );
}

/// A fit under the likelihood objective runs on the known SDs, and its drawn band follows each
/// record's own SD: standardized by it, every record's band edges lie at one place. An
/// endpoint-wide width, or the integer draws a wide continuous law got before issue #415, spread
/// them over orders of magnitude, since the SDs span more than three.
#[test]
fn the_drawn_band_is_each_records_own_law() {
    let package = known_sd_package();
    let measurements = known_sd_measurements();
    let request = request("request.json");
    let result =
        mantra_qsp::fit::fit(&package, &protocol(), &measurements, &request, &threads(2)).unwrap();
    assert_eq!(result.outcome, mantra_qsp::fit::Outcome::Fitted);
    let view = fitted_view(
        &package,
        &protocol(),
        &measurements,
        &request,
        &result,
        None,
        Some(BandRequest {
            level: 0.9,
            // Each draw of a user-authored law inverts its numeric CDF (about 1 ms in a debug
            // build), so few draws per record; the check reads all records together.
            draws: 30,
            seed: 329,
        }),
        mantra_qsp::trajectories::TraceSelection::default(),
        &threads(2),
    )
    .unwrap();
    let records = &view.fitted.as_ref().unwrap().records;
    let (mut lower_edges, mut upper_edges) = (Vec::new(), Vec::new());
    for (index, record) in records.iter().enumerate() {
        let (Some(h), Some([lower, upper])) = (record.prediction, record.band) else {
            continue;
        };
        let sd = known_sd(index, &record.endpoint);
        lower_edges.push((lower - h) / sd);
        upper_edges.push((upper - h) / sd);
    }
    assert!(lower_edges.len() > 100, "{}", lower_edges.len());
    let quartiles = |edges: &mut Vec<f64>| {
        edges.sort_by(f64::total_cmp);
        let at = |p: f64| edges[((edges.len() - 1) as f64 * p).round() as usize];
        (at(0.25), at(0.5), at(0.75))
    };
    // The 5% and 95% quantiles of 30 normal draws sit near -1.6 and 1.6 with a Monte Carlo SD of
    // about 0.4: a median within 0.4 of that and an interquartile range under 1.
    let z = 1.644_853_626_951_472_2;
    for (edges, centre) in [(&mut lower_edges, -z), (&mut upper_edges, z)] {
        let (q1, median, q3) = quartiles(edges);
        assert!((median - centre).abs() < 0.4, "{q1} {median} {q3}");
        assert!(q3 - q1 < 1.0, "{q1} {median} {q3}");
    }
}

/// Measurement data the declared objective does not read is named, never silently dropped: row
/// weights under the likelihood, record values the model does not read, and every record value
/// under the residual cost.
#[test]
fn the_compile_report_names_what_the_objective_does_not_read() {
    let mut measurements = known_sd_measurements();
    measurements.rows[0].weight = Some(4.0);
    measurements.rows[3].weight = Some(2.0);
    let ids = vec![sd_id("COMPLEX"), sd_id("SIGNAL")];

    let reads = compiled(&known_sd_package(), &measurements, &request("request.json"));
    let not_read = reads.report.not_read.unwrap();
    assert_eq!(not_read.objective, "DeterministicMechanisticLikelihood");
    assert_eq!(not_read.row_weights, 2);
    assert!(not_read.record_values.is_empty());

    let ignores = compiled(
        &proportional_package(),
        &measurements,
        &request("request.json"),
    );
    let not_read = ignores.report.not_read.unwrap();
    assert_eq!(not_read.row_weights, 2);
    assert_eq!(not_read.record_values, ids);

    let cost = compiled(
        &proportional_package(),
        &measurements,
        &request("request-wrc.json"),
    );
    let not_read = cost.report.not_read.unwrap();
    assert_eq!(not_read.objective, "WeightedResidualCost");
    assert_eq!(not_read.row_weights, 0);
    assert_eq!(not_read.record_values, ids);

    // Nothing unread: no entry, so a report without record values or row weights keeps its bytes.
    let plain: QspMeasurements = serde_json::from_slice(&read("measurements.json")).unwrap();
    let report = compiled(&proportional_package(), &plain, &request("request.json")).report;
    assert!(report.not_read.is_none());
    assert!(serde_json::to_value(&report)
        .unwrap()
        .get("not_read")
        .is_none());
}

/// A record value is data of a scored record: an individual parameter, a dynamic or anything
/// evaluated before a record exists may not read it.
#[test]
fn only_a_likelihood_reads_a_record_value() {
    let mut document: Value = serde_json::from_slice(&read("model.json")).unwrap();
    document["scientific_model"]["individual_parameters"][0]["expression"] = json!({
        "op": "multiply",
        "args": [{"op": "covariate", "id": "L0"}, {"op": "record_value", "id": "sd_complex"}]
    });
    let refused = load_model_package(&serde_json::to_vec(&document).unwrap())
        .and_then(|loaded| {
            mantra_qsp::compile(
                &loaded.package,
                &protocol(),
                Some(&known_sd_measurements()),
                Some(&request("request.json")),
            )
            .map(|_| ())
        })
        .expect_err("a record value outside a likelihood")
        .to_string();
    assert!(
        refused.contains("record_value, has_record_value) are only valid inside likelihood"),
        "{refused}"
    );
}
