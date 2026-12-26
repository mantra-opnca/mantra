//! Issue #22, PDE slice 1: a declared 1D reaction-diffusion field lowered to `generic_ode` cells,
//! held to the independent oracles in `mantra_reference::pde` (Fourier series, a manufactured
//! Michaelis-Menten solution, a Robin steady state), with its sensor table, its refusals and the
//! refinement check (`docs/differential-pde.md`).

use mantra_data::{compile_event_document, CanonicalEventDocument, SegmentedPopulation};
use mantra_engine::spatial_refinement::spatial_refinement_check;
use mantra_engine::{evaluate_population, simulate_subject, simulate_subject_with_sensitivities};
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeBackendChoice, GenericOdeLinearSolver,
    GenericOdeSolverMethod, GenericOdeSolverPolicy, RuntimePolicy,
};
use mantra_reference::pde::{
    robin_decay_steady_state_average, Consumption, HeatSeries, ManufacturedSmoothstep,
};
use serde_json::{json, Value};

const LENGTH: f64 = 1.0;
const DIFFUSIVITY: f64 = 0.05;
const RATE: f64 = 0.2;
const VMAX: f64 = 0.5;
const KM: f64 = 1.0;
const TRANSFER: f64 = 0.3;
const EXTERIOR: f64 = 2.0;
const SD: f64 = 0.05;
const TIMES: [f64; 5] = [0.5, 1.0, 2.0, 4.0, 8.0];

fn parameter(id: &str, unit: &str, value: f64, role: &str, domain: &str) -> Value {
    json!({"id": id, "role": role, "domain": domain, "unit": {"symbol": unit}, "value": value})
}
fn fixed(id: &str) -> Value {
    json!({"op": "fixed", "id": id})
}
fn constant(value: f64) -> Value {
    json!({"op": "constant", "value": value})
}
fn field_state() -> Value {
    json!({"op": "state", "id": "FIELD"})
}

/// `-K u`.
fn linear_decay() -> Value {
    json!({"op": "negate", "arg": {"op": "multiply", "args": [fixed("K"), field_state()]}})
}

/// `-VMAX u / (KM + u)`.
fn michaelis_menten() -> Value {
    json!({"op": "negate", "arg": {"op": "divide",
        "numerator": {"op": "multiply", "args": [fixed("VMAX"), field_state()]},
        "denominator": {"op": "add", "args": [fixed("KM"), field_state()]}}})
}

fn zero_flux() -> Value {
    json!({"kind": "zero_flux"})
}

fn point(id: &str, code: i64, x: f64) -> Value {
    json!({"id": id, "code": code, "location": {"kind": "point", "x": x}})
}
fn region(id: &str, code: i64, from: f64, to: f64) -> Value {
    json!({"id": id, "code": code, "location": {"kind": "region", "from": from, "to": to}})
}

/// The convergence sensors: an interior point, a point in the first half cell of the coarse
/// meshes, an aligned and an unaligned region, and the whole domain.
fn convergence_sensors() -> Vec<Value> {
    vec![
        point("P_0_30", 1, 0.30),
        point("P_0_02", 2, 0.02),
        region("A_0_25_0_50", 3, 0.25, 0.50),
        region("A_0_13_0_71", 4, 0.13, 0.71),
        region("A_ALL", 5, 0.0, LENGTH),
    ]
}

#[derive(Clone)]
struct Spec {
    cells: usize,
    left: Value,
    right: Value,
    reaction: Option<Value>,
    initial: Value,
    sensors: Vec<Value>,
    selector: bool,
    parameters: Vec<Value>,
    individual: Vec<Value>,
    random_effects: Value,
    diffusivity: Value,
    coordinate: bool,
}

/// `1 + 3 s^2 - 2 s^3`.
fn smoothstep() -> Value {
    json!({"kind": "polynomial", "coefficients": [1.0, 0.0, 3.0, -2.0]})
}

fn base(cells: usize) -> Spec {
    Spec {
        cells,
        left: zero_flux(),
        right: zero_flux(),
        reaction: Some(linear_decay()),
        initial: smoothstep(),
        sensors: convergence_sensors(),
        selector: true,
        parameters: vec![
            parameter("D", "cm2/h", DIFFUSIVITY, "structural", "positive"),
            parameter("K", "1/h", RATE, "structural", "positive"),
        ],
        individual: Vec::new(),
        random_effects: json!([]),
        diffusivity: fixed("D"),
        coordinate: false,
    }
}

fn package(spec: &Spec) -> Value {
    let mut parameters = spec.parameters.clone();
    parameters.push(parameter("SD", "mg/L", SD, "residual", "nonnegative"));
    let mut field = json!({
        "id": "FIELD",
        "unit": {"symbol": "mg/L"},
        "domain": {"dimension": 1, "geometry": "planar",
                   "extent": {"kind": "fixed", "length": LENGTH}, "unit": {"symbol": "cm"}},
        "mesh": {"kind": "uniform_cell_centred", "cells": spec.cells},
        "diffusivity": spec.diffusivity,
        "initial": spec.initial,
        "boundaries": {"left": spec.left, "right": spec.right},
        "sensors": {"output": "C_FIELD", "sensors": spec.sensors},
    });
    if let Some(reaction) = &spec.reaction {
        field["reaction"] = reaction.clone();
    }
    if spec.selector {
        field["sensors"]["selector"] = json!("sensor");
    }
    if spec.coordinate {
        field["domain"]["coordinate"] = json!("X");
    }
    let capabilities = if spec
        .random_effects
        .as_array()
        .is_some_and(|a| !a.is_empty())
    {
        json!(["pk.generic_ode", "iiv.lognormal"])
    } else {
        json!(["pk.generic_ode"])
    };
    json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "capability_requirements": capabilities,
        "data_bindings": [],
        "extensions": {},
        "scientific_model": {
            "id": format!("field-{}", spec.cells),
            "parameters": parameters,
            "random_effects": spec.random_effects,
            "individual_parameters": spec.individual,
            "components": [],
            "endpoints": [{
                "id": "C", "component": "FIELD", "unit": {"symbol": "mg/L"},
                "prediction": {"output": {"id": "C_FIELD"}},
                "likelihood": {"kind": "additive_normal", "sigma_add": "SD"},
            }],
            "spatial_fields": [field],
        }
    })
}

fn compile(spec: &Spec) -> ExecutableModelPlan {
    let bytes = serde_json::to_vec(&package(spec)).unwrap();
    load_model_package(&bytes)
        .unwrap_or_else(|e| panic!("load: {e}"))
        .package
        .compile()
        .unwrap_or_else(|e| panic!("compile: {e}"))
}

fn compile_error(spec: &Spec) -> String {
    let bytes = serde_json::to_vec(&package(spec)).unwrap();
    match load_model_package(&bytes) {
        Err(error) => error.to_string(),
        Ok(loaded) => loaded.package.compile().unwrap_err().to_string(),
    }
}

/// One subject with a record per `(time, code)`, each selecting its sensor by `code`.
fn events(subject: &str, codes: &[i64], times: &[f64], values: Option<&[f64]>) -> Value {
    let mut records = Vec::new();
    for &time in times {
        for &code in codes {
            let row = records.len();
            let value = values.map_or(0.0, |v| v[row]);
            records.push(json!({
                "time": time, "kind": "observation", "endpoint": "C", "value": value,
                "subject": subject, "source_row": row, "record_values": {"sensor": code},
            }));
        }
    }
    document(records)
}

fn document(records: Vec<Value>) -> Value {
    json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "record_values": [{
            "id": "sensor", "value": {"type": "numeric", "unit": "1"},
            "missingness": {"policy": "forbidden"},
        }],
        "records": records,
    })
}

fn population(document: &Value) -> SegmentedPopulation {
    let document: CanonicalEventDocument = serde_json::from_value(document.clone()).unwrap();
    compile_event_document(&document).unwrap()
}

fn solver(method: GenericOdeSolverMethod, rtol: f64, atol: f64) -> GenericOdeSolverPolicy {
    let mut policy = GenericOdeSolverPolicy {
        value_only: method,
        first_order: method,
        backend: GenericOdeBackendChoice::Integrator,
        linear_solver: GenericOdeLinearSolver::Dense,
        ..GenericOdeSolverPolicy::default()
    };
    policy.tolerances.rtol = rtol;
    policy.tolerances.atol = atol;
    policy
}

fn tight() -> GenericOdeSolverPolicy {
    solver(GenericOdeSolverMethod::Bdf, 1e-11, 1e-13)
}

/// `[code - 1][time]` predictions of one subject that reads every sensor at every time.
fn values(spec: &Spec, times: &[f64], policy: GenericOdeSolverPolicy) -> Vec<Vec<f64>> {
    let plan = compile(spec);
    let codes: Vec<i64> = (1..=spec.sensors.len() as i64).collect();
    let subject = population(&events("1", &codes, times, None))
        .subjects
        .remove(0);
    let mut out = vec![vec![f64::NAN; times.len()]; codes.len()];
    for p in simulate_subject(&plan, &subject, &[], policy).unwrap() {
        let (t, k) = (p.source_row / codes.len(), p.source_row % codes.len());
        out[k][t] = p.prediction;
    }
    out
}

/// The sensors' locations as `(a, b)` for a region and `(x, x)` for a point.
fn location(sensor: &Value) -> (f64, f64) {
    let location = &sensor["location"];
    match location["kind"].as_str().unwrap() {
        "point" => (
            location["x"].as_f64().unwrap(),
            location["x"].as_f64().unwrap(),
        ),
        _ => (
            location["from"].as_f64().unwrap(),
            location["to"].as_f64().unwrap(),
        ),
    }
}

/// The worst absolute error of the aligned region `[0.25, 0.5]` (code 3) against `exact`.
fn aligned_error(spec: &Spec, exact: impl Fn(f64, f64, f64) -> f64) -> f64 {
    let v = values(spec, &TIMES, tight());
    TIMES
        .iter()
        .enumerate()
        .map(|(j, &t)| (v[2][j] - exact(0.25, 0.5, t)).abs())
        .fold(0.0, f64::max)
}

fn order(coarse: f64, fine: f64) -> f64 {
    mantra_types::math::log2(coarse / fine)
}

#[test]
fn zero_flux_linear_decay_converges_at_second_order_to_the_fourier_series() {
    let series = HeatSeries::zero_flux_smoothstep(LENGTH, DIFFUSIVITY, RATE, 1.0, 1.0);
    let exact = |a: f64, b: f64, t: f64| series.average(a, b, t);
    let errors: Vec<f64> = [16, 32, 64]
        .iter()
        .map(|&n| aligned_error(&base(n), exact))
        .collect();
    for pair in errors.windows(2) {
        let p = order(pair[0], pair[1]);
        assert!((1.9..=2.1).contains(&p), "order {p} from {errors:?}");
    }
    // Measured: 1.46e-4, 3.64e-5, 9.09e-6 at 16, 32, 64 cells.
    assert!(errors[2] < 2e-5, "{errors:?}");
    // Every sensor at 64 cells is within the mesh's error of the series.
    let spec = base(64);
    let v = values(&spec, &TIMES, tight());
    for (k, sensor) in spec.sensors.iter().enumerate() {
        let (a, b) = location(sensor);
        for (j, &t) in TIMES.iter().enumerate() {
            let truth = if a == b {
                series.value(a, t)
            } else {
                series.average(a, b, t)
            };
            assert!(
                (v[k][j] - truth).abs() < 2e-3,
                "{} at {t}: {} vs {truth}",
                sensor["id"],
                v[k][j]
            );
        }
    }
}

#[test]
fn dirichlet_parabola_matches_the_fourier_series_and_its_diffusivity_derivative() {
    let spec = Spec {
        left: json!({"kind": "dirichlet", "value": constant(0.0)}),
        right: json!({"kind": "dirichlet", "value": constant(0.0)}),
        initial: json!({"kind": "polynomial", "coefficients": [0.0, 4.0, -4.0]}),
        ..base(64)
    };
    let series = HeatSeries::dirichlet_parabola(LENGTH, DIFFUSIVITY, RATE, 1.0);
    let errors: Vec<f64> = [16, 32, 64]
        .iter()
        .map(|&n| {
            aligned_error(
                &Spec {
                    cells: n,
                    ..spec.clone()
                },
                |a, b, t| series.average(a, b, t),
            )
        })
        .collect();
    for pair in errors.windows(2) {
        let p = order(pair[0], pair[1]);
        assert!((1.9..=2.1).contains(&p), "order {p} from {errors:?}");
    }
    // d/dlog D of each sensor against D times the series' own derivative.
    let plan = compile(&spec);
    let codes: Vec<i64> = (1..=5).collect();
    let subject = population(&events("1", &codes, &TIMES, None))
        .subjects
        .remove(0);
    let column = plan
        .fixed_parameter_ids
        .iter()
        .position(|id| id.0 == "D")
        .unwrap();
    let rows = simulate_subject_with_sensitivities(&plan, &subject, &[], tight()).unwrap();
    assert_eq!(rows.len(), codes.len() * TIMES.len());
    let mut worst = 0.0_f64;
    for row in rows {
        let p = &row.prediction;
        let (t, k) = (p.source_row / codes.len(), p.source_row % codes.len());
        let (a, b) = location(&spec.sensors[k]);
        let exact = if a == b {
            series.d_diffusivity(a, TIMES[t])
        } else {
            series.d_diffusivity_average(a, b, TIMES[t])
        };
        worst = worst.max((row.fixed_log_derivatives[column] - DIFFUSIVITY * exact).abs());
    }
    // Measured: aligned errors 7.36e-4, 1.84e-4, 4.60e-5; worst d/dlogD error 9.2e-5 at 64 cells.
    assert!(errors[2] < 1e-4, "{errors:?}");
    assert!(worst < 2e-4, "worst d/dlogD error {worst}");
}

#[test]
fn manufactured_michaelis_menten_source_converges_at_second_order() {
    // u = exp(-a t) P(x / L) solves du/dt = D u_xx - VMAX u / (KM + u) + f with
    // f = -a u - D u_xx + VMAX u / (KM + u), the source read at each cell centre.
    let a = 0.3;
    let manufactured = ManufacturedSmoothstep {
        length: LENGTH,
        diffusivity: DIFFUSIVITY,
        decay_rate: a,
        offset: 1.0,
        consumption: Consumption::MichaelisMenten { vmax: VMAX, km: KM },
    };
    let s = json!({"op": "divide", "numerator": {"op": "individual", "id": "X"},
                   "denominator": {"op": "individual", "id": "LREF"}});
    let profile = json!({"op": "add", "args": [constant(1.0),
        {"op": "multiply", "args": [constant(3.0), s, s]},
        {"op": "negate", "arg": {"op": "multiply", "args": [constant(2.0), s, s, s]}}]});
    let envelope = json!({"op": "exp", "arg": {"op": "negate", "arg": {"op": "multiply",
        "args": [fixed("A_MS"), {"op": "time", "unit": {"symbol": "h"}}]}}});
    // `UREF`, one mg/L, carries the field's unit onto the dimensionless profile.
    let uref = json!({"op": "individual", "id": "UREF"});
    let um = json!({"op": "multiply", "args": [uref, envelope, profile]});
    let curvature = json!({"op": "divide",
        "numerator": {"op": "subtract", "left": constant(6.0),
                      "right": {"op": "multiply", "args": [constant(12.0), s]}},
        "denominator": {"op": "multiply", "args": [
            {"op": "individual", "id": "LREF"}, {"op": "individual", "id": "LREF"}]}});
    let source = json!({"op": "add", "args": [
        {"op": "negate", "arg": {"op": "multiply", "args": [fixed("A_MS"), um]}},
        {"op": "negate", "arg": {"op": "multiply",
                                 "args": [fixed("D"), uref, envelope, curvature]}},
        {"op": "divide", "numerator": {"op": "multiply", "args": [fixed("VMAX"), um]},
                         "denominator": {"op": "add", "args": [fixed("KM"), um]}},
    ]});
    let spec = |cells| Spec {
        reaction: Some(json!({"op": "add", "args": [michaelis_menten(), source]})),
        coordinate: true,
        parameters: vec![
            parameter("D", "cm2/h", DIFFUSIVITY, "structural", "positive"),
            parameter("VMAX", "mg/L/h", VMAX, "structural", "positive"),
            parameter("KM", "mg/L", KM, "structural", "positive"),
            parameter("A_MS", "1/h", a, "structural", "positive"),
        ],
        individual: vec![
            json!({"id": "LREF", "unit": {"symbol": "cm"}, "expression": constant(LENGTH)}),
            json!({"id": "UREF", "unit": {"symbol": "mg/L"}, "expression": constant(1.0)}),
        ],
        ..base(cells)
    };
    let errors: Vec<f64> = [16, 32, 64]
        .iter()
        .map(|&n| aligned_error(&spec(n), |a, b, t| manufactured.average(a, b, t)))
        .collect();
    for pair in errors.windows(2) {
        let p = order(pair[0], pair[1]);
        assert!((1.9..=2.1).contains(&p), "order {p} from {errors:?}");
    }
    // Measured: 1.42e-4, 3.57e-5, 8.93e-6.
    assert!(errors[2] < 2e-5, "{errors:?}");
}

#[test]
fn robin_zero_flux_decay_reaches_the_closed_form_steady_state() {
    let spec = |cells| Spec {
        left: json!({"kind": "robin", "transfer": fixed("H"), "exterior": constant(EXTERIOR)}),
        initial: json!({"kind": "uniform", "value": 0.0}),
        parameters: vec![
            parameter("D", "cm2/h", DIFFUSIVITY, "structural", "positive"),
            parameter("K", "1/h", RATE, "structural", "positive"),
            parameter("H", "cm/h", TRANSFER, "structural", "positive"),
        ],
        ..base(cells)
    };
    let late = [400.0];
    let errors: Vec<f64> = [16, 32, 64]
        .iter()
        .map(|&n| {
            let v = values(&spec(n), &late, tight());
            (v[2][0]
                - robin_decay_steady_state_average(
                    LENGTH,
                    DIFFUSIVITY,
                    RATE,
                    TRANSFER,
                    EXTERIOR,
                    0.25,
                    0.5,
                ))
            .abs()
        })
        .collect();
    for pair in errors.windows(2) {
        let p = order(pair[0], pair[1]);
        assert!((1.9..=2.1).contains(&p), "order {p} from {errors:?}");
    }
    // Measured: 1.19e-3, 2.98e-4, 7.46e-5.
    assert!(errors[2] < 1.5e-4, "{errors:?}");
}

#[test]
fn zero_flux_pure_diffusion_conserves_the_field_integral() {
    let spec = Spec {
        reaction: None,
        parameters: vec![parameter(
            "D",
            "cm2/h",
            DIFFUSIVITY,
            "structural",
            "positive",
        )],
        ..base(32)
    };
    // The exact initial integral of 1 + 3 s^2 - 2 s^3 over [0, 1] is 1.5.
    let v = values(&spec, &TIMES, tight());
    for &total in &v[4] {
        assert!((total - 1.5).abs() < 1e-12, "{total}");
    }
    // The field moves: the left point rises towards the mean.
    assert!(v[1][4] > v[1][0] + 1e-3, "{:?}", v[1]);
}

#[test]
fn two_sensors_share_one_endpoint_and_each_record_reads_its_own() {
    let both = Spec {
        sensors: vec![point("MID", 7, 0.4), region("EDGE", 3, 0.0, 0.25)],
        ..base(16)
    };
    let plan = compile(&both);
    assert_eq!(plan.endpoints.len(), 1);
    assert_eq!(plan.residual_parameter_ids().len(), 1);
    let subject = population(&events("1", &[7, 3], &TIMES, None))
        .subjects
        .remove(0);
    let predictions = simulate_subject(&plan, &subject, &[], tight()).unwrap();
    // Each sensor alone, as a one-sensor table read without a selector.
    let alone = |sensor: Value| {
        let spec = Spec {
            sensors: vec![sensor],
            selector: false,
            ..base(16)
        };
        let plan = compile(&spec);
        let subject = population(&events("1", &[0], &TIMES, None))
            .subjects
            .remove(0);
        simulate_subject(&plan, &subject, &[], tight())
            .unwrap()
            .into_iter()
            .map(|p| p.prediction)
            .collect::<Vec<_>>()
    };
    let mid = alone(point("MID", 7, 0.4));
    let edge = alone(region("EDGE", 3, 0.0, 0.25));
    for p in &predictions {
        let (t, k) = (p.source_row / 2, p.source_row % 2);
        let expected = if k == 0 { mid[t] } else { edge[t] };
        assert_eq!(
            p.prediction.to_bits(),
            expected.to_bits(),
            "row {}",
            p.source_row
        );
    }
    // The two sensors read different values, so a record reading the wrong one would fail.
    assert!((mid[0] - edge[0]).abs() > 1e-2);

    // A record selecting an undeclared sensor is refused by name.
    let stray = population(&events("1", &[9], &TIMES, None))
        .subjects
        .remove(0);
    let error = simulate_subject(&plan, &stray, &[], tight())
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("selects sensor 9") && error.contains("7 (MID)"),
        "{error}"
    );
}

#[test]
fn a_record_without_its_selector_and_a_dose_are_refused_by_name() {
    let plan = compile(&Spec {
        sensors: vec![point("MID", 1, 0.4), point("SIDE", 2, 0.8)],
        ..base(8)
    });
    let missing = json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "records": [{"time": 1.0, "kind": "observation", "endpoint": "C", "value": 0.0,
                     "subject": "1", "source_row": 0}],
    });
    let subject = population(&missing).subjects.remove(0);
    let error = simulate_subject(&plan, &subject, &[], tight())
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("carries no `sensor` record value"),
        "{error}"
    );

    let mut dosed = events("1", &[1], &[1.0], None);
    dosed["records"].as_array_mut().unwrap().insert(
        0,
        json!({"time": 0.0, "kind": "dose", "administration": "iv",
                          "amount": 1.0, "subject": "1", "source_row": 9}),
    );
    let subject = population(&dosed).subjects.remove(0);
    let error = simulate_subject(&plan, &subject, &[], tight())
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("declares no place a dose lands") && error.contains("FIELD"),
        "{error}"
    );
}

#[test]
fn slice_one_refusals_are_named() {
    let with = |edit: &dyn Fn(&mut Value)| {
        let mut value = package(&base(8));
        edit(&mut value["scientific_model"]["spatial_fields"][0]);
        let bytes = serde_json::to_vec(&value).unwrap();
        match load_model_package(&bytes) {
            Err(error) => error.to_string(),
            Ok(loaded) => loaded.package.compile().unwrap_err().to_string(),
        }
    };
    type Edit = Box<dyn Fn(&mut Value)>;
    let cases: Vec<(&str, Edit)> = vec![
        (
            "2-dimensional",
            Box::new(|f| f["domain"]["dimension"] = json!(2)),
        ),
        (
            "spherical geometry",
            Box::new(|f| f["domain"]["geometry"] = json!("spherical")),
        ),
        (
            "cylindrical geometry",
            Box::new(|f| f["domain"]["geometry"] = json!("cylindrical")),
        ),
        (
            "moving domain",
            Box::new(|f| f["domain"]["extent"] = json!({"kind": "moving", "length": fixed("D")})),
        ),
        (
            "not uniform",
            Box::new(|f| f["mesh"] = json!({"kind": "faces", "faces": [0.0, 0.5, 1.0]})),
        ),
        ("advection", Box::new(|f| f["advection"] = fixed("D"))),
        (
            "diffusivity reads the state",
            Box::new(|f| {
                f["diffusivity"] = json!({"op": "multiply", "args": [fixed("D"), field_state()]})
            }),
        ),
        (
            "diffusivity reads `time`",
            Box::new(|f| {
                f["diffusivity"] = json!({"op": "multiply", "args": [fixed("D"),
                    {"op": "time", "unit": {"symbol": "h"}}]})
            }),
        ),
        (
            "record-bound continuous coordinate",
            Box::new(|f| {
                f["sensors"]["sensors"][0]["location"] =
                    json!({"kind": "record_coordinate", "record_value": "x"})
            }),
        ),
        (
            "outside the domain",
            Box::new(|f| f["sensors"]["sensors"][0]["location"]["x"] = json!(1.5)),
        ),
        (
            "reaction reads the state `OTHER`",
            Box::new(|f| f["reaction"] = json!({"op": "state", "id": "OTHER"})),
        ),
    ];
    for (needle, edit) in cases {
        let error = with(edit.as_ref());
        assert!(error.contains(needle), "{needle}: {error}");
        assert!(
            error.contains("FIELD") || error.contains("spatial"),
            "{error}"
        );
    }
    // A field beside another component.
    let mut value = package(&base(8));
    value["scientific_model"]["components"] = json!([{
        "kind": "generic_ode", "id": "OTHER", "compartments": ["A"],
        "derivatives": [constant(0.0)], "dosing": {"mode": "direct", "dose_compartment": "A"}}]);
    let error = load_model_package(&serde_json::to_vec(&value).unwrap())
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("beside the generic_ode component `OTHER`"),
        "{error}"
    );
    // Too few cells.
    let error = compile_error(&base(1));
    assert!(error.contains("between 2 and 512 cells"), "{error}");
}

#[test]
fn refinement_bound_shrinks_with_the_mesh_and_is_set_against_the_residual_sd() {
    let subject = population(&events("1", &[1, 2, 3, 4, 5], &TIMES, None)).subjects;
    let coarse = spatial_refinement_check(&compile(&base(8)), &subject, tight(), 0.1).unwrap();
    let fine = spatial_refinement_check(&compile(&base(16)), &subject, tight(), 0.1).unwrap();
    assert_eq!(coarse.cells, [8, 16, 32]);
    assert_eq!(coarse.records.len(), 25);
    for record in &coarse.records {
        assert_eq!(record.residual_sd, SD);
        assert!((record.ratio - record.bound / SD).abs() < 1e-15);
        assert_eq!(record.within, record.ratio <= 0.1);
    }
    // The aligned average's bound is a second-order error: it shrinks about fourfold per doubling.
    let aligned = |report: &mantra_engine::spatial_refinement::RefinementReport| {
        report
            .records
            .iter()
            .filter(|r| r.sensor_code == Some(3.0))
            .map(|r| r.bound)
            .fold(0.0, f64::max)
    };
    // Measured: 5.82e-4 at 8 cells, 1.46e-4 at 16 (ratio 4.00); max ratio to the SD 0.146, 0.025.
    let ratio = aligned(&coarse) / aligned(&fine);
    assert!((3.0..=5.0).contains(&ratio), "{ratio}");
    assert!(fine.max_ratio < coarse.max_ratio);
    // The whole-domain average has no spatial error under zero flux: only the time tolerance.
    for record in coarse.records.iter().filter(|r| r.sensor_code == Some(5.0)) {
        assert!(record.bound < 1e-8, "{}", record.bound);
    }
    // The bound is honest: the 8-cell aligned-average error is within it to its own order.
    let series = HeatSeries::zero_flux_smoothstep(LENGTH, DIFFUSIVITY, RATE, 1.0, 1.0);
    for record in coarse.records.iter().filter(|r| r.sensor_code == Some(3.0)) {
        let error = (record.predictions[0] - series.average(0.25, 0.5, record.time)).abs();
        assert!(
            error <= 1.2 * record.bound && error >= 0.8 * record.bound,
            "{error} vs {}",
            record.bound
        );
    }
}

/// A small population with a log-normal random effect on `D`, evaluated by Laplace.
fn population_plan() -> (ExecutableModelPlan, SegmentedPopulation) {
    let spec = Spec {
        sensors: vec![point("MID", 1, 0.3), region("EDGE", 2, 0.0, 0.2)],
        random_effects: json!([{"id": "IIV", "effects": ["ETA_D"], "covariance": [[0.09]]}]),
        individual: vec![json!({"id": "D_I", "unit": {"symbol": "cm2/h"},
            "expression": {"op": "multiply", "args": [fixed("D"),
                {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_D"}}]}})],
        diffusivity: json!({"op": "individual", "id": "D_I"}),
        ..base(12)
    };
    let plan = compile(&spec);
    let mut records = Vec::new();
    for (s, shift) in [("a", 0.02), ("b", -0.03), ("c", 0.01), ("d", 0.04)] {
        for (j, &time) in [1.0, 3.0, 6.0].iter().enumerate() {
            for code in [1, 2] {
                let row = records.len();
                let value = 1.2 + shift - 0.05 * j as f64 + 0.1 * code as f64;
                records.push(json!({
                    "time": time, "kind": "observation", "endpoint": "C", "value": value,
                    "subject": s, "source_row": row, "record_values": {"sensor": code},
                }));
            }
        }
    }
    (plan, population(&document(records)))
}

#[test]
fn population_laplace_evaluation_is_bitwise_identical_across_thread_counts() {
    let (plan, population) = population_plan();
    let run = |threads: usize| {
        let policy = RuntimePolicy {
            num_threads: Some(threads),
            generic_ode_solver: solver(GenericOdeSolverMethod::Bdf, 1e-9, 1e-11),
            ..RuntimePolicy::default()
        };
        evaluate_population(&plan, &population, &policy).unwrap()
    };
    let one = run(1);
    assert_eq!(one.evaluated_subjects, 4, "{:?}", one.failures);
    let objective = one.objective.unwrap();
    assert!(objective.is_finite());
    for threads in [2, 8] {
        let other = run(threads);
        assert_eq!(objective.to_bits(), other.objective.unwrap().to_bits());
        assert_eq!(
            serde_json::to_string(&one).unwrap(),
            serde_json::to_string(&other).unwrap()
        );
    }
}

#[test]
fn a_linear_field_runs_on_the_matrix_exponential_and_agrees_with_the_integrator() {
    let spec = base(16);
    let plan = compile(&spec);
    let mantra_model::CompiledComponent::GenericOde(ode) = &plan.kernel else {
        panic!("a field lowers to a generic_ode");
    };
    assert_eq!(
        ode.backend,
        mantra_model::CompiledGenericOdeBackend::MatrixExponential,
        "a linear reaction-diffusion field is affine in its cells"
    );
    let mut exponential = tight();
    exponential.backend = GenericOdeBackendChoice::Auto;
    let integrated = values(&spec, &TIMES, tight());
    let closed = values(&spec, &TIMES, exponential);
    for (a, b) in integrated.iter().flatten().zip(closed.iter().flatten()) {
        assert!((a - b).abs() < 1e-9, "{a} vs {b}");
    }
}

/// A field is an ordinary `generic_ode` to `rodas4_static_bdf` (issue #483): a nonlinear one's
/// values are a tight `bdf`'s.
#[test]
fn a_field_under_the_fixed_elimination_order_is_a_tight_bdfs() {
    let spec = Spec {
        reaction: Some(michaelis_menten()),
        parameters: vec![
            parameter("D", "cm2/h", DIFFUSIVITY, "structural", "positive"),
            parameter("VMAX", "mg/L/h", VMAX, "structural", "positive"),
            parameter("KM", "mg/L", KM, "structural", "positive"),
        ],
        ..base(32)
    };
    let mut fixed_order = solver(GenericOdeSolverMethod::Rodas4StaticBdf, 1e-9, 1e-12);
    fixed_order.first_order = GenericOdeSolverMethod::Bdf;
    let (values_of, reference) = (
        values(&spec, &TIMES, fixed_order),
        values(&spec, &TIMES, tight()),
    );
    for (ours, exact) in values_of.iter().flatten().zip(reference.iter().flatten()) {
        assert!((ours - exact).abs() < 1e-7, "{ours} against {exact}");
    }
}
