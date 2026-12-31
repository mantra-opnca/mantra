//! The residual table and the minimum-distance fit (issue #501) of an oral one-compartment model,
//! against the closed-form curve and `mantra-reference`'s polyline, which share no code with them.

use mantra_data::{
    compile_event_document, load_event_document, CanonicalEventUnits, SegmentedPopulation,
};
use mantra_geometric_residuals::fit::MINIMUM_DISTANCE_OBJECTIVE;
use mantra_geometric_residuals::report::ProjectionStatus;
use mantra_geometric_residuals::{
    geometric_residuals, GeometricResidualReport, GeometricResidualRequest, Inputs,
};
use mantra_model::{load_model_package, ModelPackage, RuntimePolicy};
use mantra_reference::geometric_distance::{Geometry, Polyline};
use mantra_types::math;
use serde_json::{json, Value};

const TIME_SCALE: f64 = 0.8;
const RESPONSE_SCALE: f64 = 0.5;
const END: f64 = 12.0;
const TIMES: [f64; 7] = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0];
/// Around the curve at `CL = 4, V = 20, Ka = 1.2`, above and below it, the first ones off in time.
const FIRST: [f64; 7] = [1.6, 1.7, 3.4, 3.3, 2.7, 0.8, 0.7];
const SECOND: [f64; 7] = [0.7, 2.4, 2.6, 3.9, 2.1, 1.3, 0.3];

fn curve(p: [f64; 3], t: f64) -> f64 {
    let [cl, v, ka] = p;
    let ke = cl / v;
    100.0 * ka / (v * (ka - ke)) * (math::exp(-ke * t) - math::exp(-ka * t))
}

fn polyline(p: [f64; 3], pieces: usize) -> Polyline {
    let geometry = Geometry {
        time_scale: TIME_SCALE,
        response_scale: RESPONSE_SCALE,
    };
    Polyline::new(0.0, END, pieces, geometry, |t| curve(p, t))
}

fn package(likelihood: Value, sigma_unit: &str) -> ModelPackage {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../fixtures/one_compartment_oral.model.json"
    );
    let mut package: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    let model = &mut package["scientific_model"];
    let parameters = model["parameters"].as_array_mut().unwrap();
    parameters.truncate(3);
    parameters.push(
        json!({"id": "S", "value": 0.4, "unit": {"symbol": sigma_unit},
        "domain": "positive", "role": "residual"}),
    );
    model["endpoints"][0]["unit"] = json!({"symbol": "mg/L"});
    model["endpoints"][0]["likelihood"] = likelihood;
    load_model_package(&serde_json::to_vec(&package).unwrap())
        .unwrap()
        .package
}

fn additive() -> ModelPackage {
    package(json!({"kind": "additive_normal", "sigma_add": "S"}), "mg/L")
}

fn with_law() -> ModelPackage {
    let mut law = scales();
    law["kind"] = json!("geometric_distance");
    law["dispersion"] = json!("S");
    package(law, "1")
}

fn scales() -> Value {
    json!({
        "time_scale": {"value": TIME_SCALE, "unit": {"symbol": "h"}},
        "response_scale": {"value": RESPONSE_SCALE, "unit": {"symbol": "mg/L"}},
        "interval": {"start": 0.0, "end": END, "unit": {"symbol": "h"}},
    })
}

fn declared(dispersion: Option<f64>) -> Value {
    let mut geometry = scales();
    geometry["kind"] = json!("declared");
    if let Some(s) = dispersion {
        geometry["dispersion"] = json!(s);
    }
    json!({
        "schema_version": "mantra.geometric-residual-request/v1alpha1",
        "endpoint": "DV",
        "geometry": geometry,
        "random_effects": "zero",
    })
}

fn events(extra: &[Value]) -> SegmentedPopulation {
    let mut records = Vec::new();
    for (subject, responses) in [("1", FIRST), ("2", SECOND)] {
        let mut row = |time: f64, order: Value, event: Value| {
            let mut record = json!({"subject": subject, "time": time, "order": order,
                "source_row": records.len()});
            record
                .as_object_mut()
                .unwrap()
                .extend(event.as_object().unwrap().clone());
            records.push(record);
        };
        let dose = json!({"kind": "dose", "administration": "extravascular", "amount": 100.0});
        row(0.0, json!(0), dose);
        for (t, y) in TIMES.iter().zip(responses) {
            row(*t, Value::Null, json!({"kind": "observation", "value": y}));
        }
    }
    records.extend(extra.iter().cloned());
    let document = json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "records": records,
    });
    let document = load_event_document(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .document;
    compile_event_document(&document).unwrap()
}

fn run_with(
    package: &ModelPackage,
    population: &SegmentedPopulation,
    request: &Value,
    threads: usize,
) -> Result<GeometricResidualReport, String> {
    let policy = RuntimePolicy {
        num_threads: Some(threads),
        ..RuntimePolicy::default()
    };
    run_under(package, population, request, &policy)
}

fn run_under(
    package: &ModelPackage,
    population: &SegmentedPopulation,
    request: &Value,
    policy: &RuntimePolicy,
) -> Result<GeometricResidualReport, String> {
    let request: GeometricResidualRequest =
        serde_json::from_value(request.clone()).map_err(|e| e.to_string())?;
    let plan = package.scientific_model.compile().unwrap();
    geometric_residuals(&Inputs {
        package,
        plan: &plan,
        population,
        units: &CanonicalEventUnits {
            time: "h".into(),
            amount: "mg".into(),
            concentration: "mg/L".into(),
        },
        request: &request,
        policy,
    })
    .map_err(|e| e.to_string())
}

fn run(package: &ModelPackage, request: &Value) -> Result<GeometricResidualReport, String> {
    run_with(package, &events(&[]), request, 2)
}

#[test]
fn every_record_is_measured_as_the_polyline_measures_it() {
    let report = run(&additive(), &declared(Some(0.9))).unwrap();
    let reference = polyline([4.0, 20.0, 1.2], 40_000);
    let coarse = polyline([4.0, 20.0, 1.2], 3_000);
    assert_eq!(report.records.len(), 14);
    assert_eq!((report.counts.observed, report.counts.measured), (14, 14));
    let mut sum = 0.0;
    for (i, record) in report.records.iter().enumerate() {
        let (d2, _) = reference.nearest(record.time, record.observation);
        sum += d2;
        assert!((record.distance - d2.sqrt()).abs() < 1e-7, "{record:?}");
        assert!((record.prediction - curve([4.0, 20.0, 1.2], record.time)).abs() < 1e-9);
        assert_eq!(
            record.signed_distance < 0.0,
            record.observation < record.prediction
        );
        let (vector, scaled) = (record.vector.unwrap(), record.scaled_vector.unwrap());
        let foot = record.feet[0];
        assert!((foot.time + vector[0] - record.time).abs() < 1e-12);
        assert!((foot.response + vector[1] - record.observation).abs() < 1e-12);
        assert!((foot.response - curve([4.0, 20.0, 1.2], foot.time)).abs() < 1e-7);
        assert!(((scaled[0].powi(2) + scaled[1].powi(2)).sqrt() - record.distance).abs() < 1e-12);
        if record.status == ProjectionStatus::Interior {
            assert!(record.tangential_cosine.unwrap().abs() < 1e-6, "{record:?}");
        }
        // The law's quadrature is the slow part of the reference: one subject's records.
        if i < TIMES.len() {
            let law = record.law.unwrap();
            let moments = coarse.moments(record.time, 0.9, 400);
            assert!((law.log_normalizer - math::ln(moments.normalizer)).abs() < 1e-5);
            assert!((law.mean - moments.mean).abs() < 1e-5);
            assert!((law.standard_deviation - moments.variance.sqrt()).abs() < 1e-5);
            let probability = coarse.cdf(record.time, record.observation, 0.9, 400);
            assert!((law.probability - probability).abs() < 1e-5);
        }
    }
    assert!((report.loss.sum_of_squared_distances.unwrap() - sum).abs() < 1e-5);
}

fn fit_request() -> Value {
    let mut request = declared(None);
    request["minimum_distance_fit"] = json!({
        "estimate": ["CL", "V", "Ka"], "max_iterations": 50, "gradient_tolerance": 1e-7,
    });
    request
}

fn brute_loss(p: [f64; 3]) -> f64 {
    let curve = polyline(p, 20_000);
    [FIRST, SECOND]
        .iter()
        .flat_map(|responses| TIMES.iter().zip(responses))
        .map(|(t, y)| curve.nearest(*t, *y).0)
        .sum()
}

#[test]
fn the_fit_ends_where_the_brute_force_loss_is_least() {
    let report = run(&additive(), &fit_request()).unwrap();
    let fit = report.fit.as_ref().unwrap();
    assert!(fit.converged, "{:?} {:?}", fit.reason, fit.detail);
    assert_eq!(fit.objective, MINIMUM_DISTANCE_OBJECTIVE);
    let p: [f64; 3] = std::array::from_fn(|i| fit.estimates[i].estimate);
    let (least, start) = (brute_loss(p), brute_loss([4.0, 20.0, 1.2]));
    assert!((fit.start_loss.unwrap() - start).abs() < 1e-5);
    assert!((fit.loss.unwrap() - least).abs() < 1e-5);
    // The report squares each record's distance, itself a root: one loss, to rounding.
    let reported = report.loss.sum_of_squared_distances.unwrap();
    assert!((fit.loss.unwrap() - reported).abs() <= 1e-14 * reported);
    assert!(least < start - 0.01, "{least} from {start}");
    for i in 0..3 {
        for factor in [0.97, 1.03] {
            let mut moved = p;
            moved[i] *= factor;
            assert!(brute_loss(moved) > least, "{i} by {factor}");
        }
    }
    // The vertical least-squares curve is another curve, and a worse one by this loss.
    let vertical = |p: [f64; 3]| -> f64 {
        [FIRST, SECOND]
            .iter()
            .flat_map(|responses| TIMES.iter().zip(responses))
            .map(|(t, y)| (y - curve(p, *t)).powi(2))
            .sum()
    };
    let mut step = [0.0; 3];
    for i in 0..3 {
        let (mut up, mut down) = (p, p);
        up[i] *= 1.001;
        down[i] *= 0.999;
        step[i] = (vertical(up) - vertical(down)) / 0.002;
    }
    assert!(step.iter().any(|g| g.abs() > 0.05), "{step:?}");
}

/// Records displaced along the curve's normals have the curve itself as their exact zero.
#[test]
fn a_curve_through_every_record_is_found_from_elsewhere() {
    let truth = [3.0, 25.0, 0.9];
    let mut population = events(&[]);
    for subject in &mut population.subjects {
        for record in &mut subject.events {
            if let mantra_data::EventKind::Observation { value, .. } = &mut record.event {
                *value = curve(truth, record.time);
            }
        }
    }
    let report = run_with(&additive(), &population, &fit_request(), 1).unwrap();
    let fit = report.fit.unwrap();
    assert!(fit.converged, "{:?}", fit.reason);
    assert!(fit.loss.unwrap() < 1e-12);
    for (estimate, truth) in fit.estimates.iter().zip(truth) {
        assert!(
            (estimate.estimate / truth - 1.0).abs() < 1e-5,
            "{estimate:?}"
        );
    }
}

/// The model's own geometry gives what the same numbers declared give, and its dispersion.
#[test]
fn a_model_that_declares_the_law_is_measured_by_it() {
    let mut request = declared(None);
    request["geometry"] = json!({"kind": "model"});
    let own = run(&with_law(), &request).unwrap();
    let stated = run(&additive(), &declared(Some(0.4))).unwrap();
    assert_eq!(own.records, stated.records);
    assert_eq!(own.metric.dispersion, Some(0.4));
}

#[test]
fn a_conditional_mode_draws_each_subject_its_own_curve() {
    let mut request = declared(None);
    let typical = run(&additive(), &request).unwrap();
    request["random_effects"] = json!("conditional_mode");
    let individual = run(&additive(), &request).unwrap();
    let of = |report: &GeometricResidualReport| report.loss.sum_of_squared_distances.unwrap();
    assert!(of(&individual) < of(&typical));
    let at = |subject: usize| individual.records[subject * TIMES.len() + 2].prediction;
    assert!((at(0) - at(1)).abs() > 0.05);
}

#[test]
fn threads_change_nothing() {
    let mut request = fit_request();
    request["geometry"]["dispersion"] = json!(0.5);
    let population = events(&[]);
    let one = run_with(&additive(), &population, &request, 1).unwrap();
    for threads in [2, 8] {
        let many = run_with(&additive(), &population, &request, threads).unwrap();
        assert_eq!(
            serde_json::to_string(&one).unwrap(),
            serde_json::to_string(&many).unwrap()
        );
    }
}

#[test]
fn records_that_are_not_observed_are_counted_and_never_measured() {
    let row = |time: f64, event: Value| {
        let mut record = json!({"subject": "2", "time": time, "order": null, "source_row": 90});
        record
            .as_object_mut()
            .unwrap()
            .extend(event.as_object().unwrap().clone());
        record
    };
    let population = events(&[
        row(3.0, json!({"kind": "missing_observation"})),
        row(
            5.0,
            json!({"kind": "excluded_observation", "value": 9.0, "reason": "haemolysed"}),
        ),
    ]);
    let report = run_with(&additive(), &population, &declared(None), 1).unwrap();
    let counts = report.counts;
    assert_eq!(
        (
            counts.observed,
            counts.measured,
            counts.missing,
            counts.excluded
        ),
        (14, 14, 1, 1)
    );
    assert_eq!(report.records.len(), 14);
    assert_eq!(report.loss, run(&additive(), &declared(None)).unwrap().loss);
}

#[test]
fn what_has_no_such_distance_is_refused_by_name() {
    let refused = |package: &ModelPackage, edit: &dyn Fn(&mut Value)| {
        let mut request = declared(None);
        edit(&mut request);
        run(package, &request).unwrap_err()
    };
    let (additive, with_law) = (additive(), with_law());
    type Edit<'a> = &'a dyn Fn(&mut Value);
    let cases: [(&ModelPackage, Edit<'_>, &str); 11] = [
        (
            &additive,
            &|r| r["endpoint"] = json!("PD"),
            "no such endpoint, only DV",
        ),
        (
            &additive,
            &|r| r["geometry"] = json!({"kind": "model"}),
            "does not declare a geometric_distance likelihood",
        ),
        (&with_law, &|_| (), "declares its own geometric_distance"),
        (
            &additive,
            &|r| {
                r["geometry"]["time_scale"]["unit"]["symbol"] = json!("min");
                r["geometry"]["interval"]["unit"]["symbol"] = json!("min");
            },
            "no conversion is inserted",
        ),
        (
            &additive,
            &|r| r["geometry"]["response_scale"]["unit"]["symbol"] = json!("ug/L"),
            "no conversion is inserted",
        ),
        (
            &additive,
            &|r| r["geometry"]["time_scale"]["value"] = json!(0.0),
            "is not a positive number",
        ),
        (
            &additive,
            &|r| r["geometry"]["dispersion"] = json!(-1.0),
            "the dispersion -1 is not positive",
        ),
        (
            &additive,
            &|r| r["geometry"]["interval"]["end"] = json!(10.0),
            "outside the curve's interval",
        ),
        (
            &additive,
            &|r| {
                *r = fit_request();
                r["random_effects"] = json!("conditional_mode");
            },
            "the loss is over deterministic curves",
        ),
        (
            &additive,
            &|r| {
                *r = fit_request();
                r["minimum_distance_fit"]["estimate"] = json!(["S"]);
            },
            "S is not a structural parameter",
        ),
        (
            &additive,
            &|r| {
                *r = fit_request();
                r["minimum_distance_fit"]["estimate"] = json!(["CL", "CL"]);
            },
            "CL is listed twice",
        ),
    ];
    for (package, edit, words) in cases {
        let message = refused(package, edit);
        assert!(message.contains(words), "{words}: {message}");
    }
    // A second dose bends the curve at once: a nearest point must not cross it unseen.
    let dose = json!({"subject": "1", "time": 6.0, "order": 0, "source_row": 91, "kind": "dose",
        "administration": "extravascular", "amount": 100.0});
    let message = run_with(&additive, &events(&[dose]), &declared(None), 1).unwrap_err();
    assert!(
        message.contains("a dose at 6 is inside the curve's interval"),
        "{message}"
    );
}

/// A subject with nothing observed adds nothing: the loss, its fit and every record are what they
/// are without it.
#[test]
fn a_subject_with_no_record_moves_nothing() {
    let dose = json!({"subject": "3", "time": 0.0, "order": 0, "source_row": 92, "kind": "dose",
        "administration": "extravascular", "amount": 100.0});
    let missing = json!({"subject": "3", "time": 2.0, "order": null, "source_row": 93,
        "kind": "missing_observation"});
    let with = run_with(&additive(), &events(&[dose, missing]), &fit_request(), 2).unwrap();
    let without = run(&additive(), &fit_request()).unwrap();
    assert_eq!(with.records, without.records);
    assert_eq!(with.loss, without.loss);
    assert_eq!(with.fit.unwrap().estimates, without.fit.unwrap().estimates);
    assert_eq!((with.counts.missing, with.counts.observed), (1, 14));
    assert!(with.failures.is_empty());
}

/// A subject that cannot be measured is a failure with its reason, its records stay counted as
/// observed, and there is no sum over the ones that are left.
#[test]
fn a_subject_that_fails_is_counted_and_leaves_no_total() {
    let mut request = declared(None);
    request["random_effects"] = json!("conditional_mode");
    let report = run_under(
        &additive(),
        &events(&[]),
        &request,
        &RuntimePolicy {
            eta_max_iterations: 1,
            ..RuntimePolicy::default()
        },
    )
    .unwrap();
    assert_eq!((report.counts.observed, report.counts.measured), (14, 0));
    assert_eq!(report.failures.len(), 2);
    for failure in &report.failures {
        assert!(
            failure.reason.contains("stopped short after 1 iterations"),
            "{failure:?}"
        );
    }
    assert!(report.records.is_empty() && report.loss.sum_of_squared_distances.is_none());
}

#[test]
fn a_request_that_asks_for_nothing_measurable_is_refused_by_name() {
    type Edit<'a> = &'a dyn Fn(&mut Value);
    let cases: [(Edit<'_>, &str); 4] = [
        (
            &|r| r["schema_version"] = json!("mantra.geometric-residual-request/v2"),
            "expected schema_version mantra.geometric-residual-request/v1alpha1, found",
        ),
        (
            &|r| r["minimum_distance_fit"]["estimate"] = json!([]),
            "no parameter to estimate",
        ),
        (
            &|r| r["minimum_distance_fit"]["gradient_tolerance"] = json!(0.0),
            "the gradient tolerance 0 is not positive",
        ),
        (
            &|r| r["endpoint"] = json!("PD"),
            "no such endpoint, only DV",
        ),
    ];
    for (edit, words) in cases {
        let mut request = fit_request();
        edit(&mut request);
        let message = run(&additive(), &request).unwrap_err();
        assert!(message.contains(words), "{words}: {message}");
    }
    // A count's prediction is its rate, not a value the count can take.
    let counts = package(json!({"kind": "poisson"}), "1");
    let message = run(&counts, &declared(None)).unwrap_err();
    assert!(
        message.contains("a poisson likelihood's need not be"),
        "{message}"
    );
}

/// An observation whose squared distance overflows is a failure of its own record beside the
/// others' distances, at once: against a distance of infinity the search ruled no piece out and
/// halved every one to its last level. A fit that starts there has no loss and says whose it is.
#[test]
fn an_observation_at_no_finite_distance_is_a_named_failure() {
    let far = json!({"subject": "1", "time": 6.0, "order": null, "source_row": 94,
        "kind": "observation", "value": 1e200});
    let population = events(&[far]);
    let report = run_with(&additive(), &population, &declared(None), 1).unwrap();
    assert_eq!((report.counts.observed, report.counts.measured), (15, 14));
    assert_eq!(report.failures.len(), 1);
    assert_eq!(report.failures[0].source_row, Some(94));
    assert!(report.failures[0].reason.contains("no finite value"));
    assert!(report.loss.sum_of_squared_distances.is_none());

    let said = match run_with(&additive(), &population, &fit_request(), 1) {
        Ok(report) => {
            let fit = report.fit.unwrap();
            assert!(!fit.converged && fit.start_loss.is_none(), "{fit:?}");
            format!("{:?}", fit.detail)
        }
        Err(message) => message,
    };
    assert!(
        said.contains("subject 1") && said.contains("no finite value"),
        "{said}"
    );
}

#[test]
fn a_model_with_no_random_effect_has_no_conditional_mode_to_measure_at() {
    let mut model = serde_json::to_value(additive()).unwrap();
    let scientific = &mut model["scientific_model"];
    for individual in scientific["individual_parameters"].as_array_mut().unwrap() {
        let fixed = individual["expression"]["args"][0].clone();
        individual["expression"] = fixed;
    }
    scientific["random_effects"] = json!([]);
    let package = load_model_package(&serde_json::to_vec(&model).unwrap())
        .unwrap()
        .package;
    let mut request = declared(None);
    assert!(run(&package, &request).is_ok());
    request["random_effects"] = json!("conditional_mode");
    let message = run(&package, &request).unwrap_err();
    assert!(message.contains("ask for `zero`"), "{message}");
}
