//! Issue #66 stage 3: decision gradients of derived metrics through every kernel, checked against
//! central differences of the *event document* (the decision perturbed in the data and the metric
//! recomputed through the ordinary, unseeded path). The finite difference is the oracle only; the
//! production gradient is the forward-mode decision block.

use mantra_data::{compile_event_document, DoseAdministration};
use mantra_engine::derived_metrics::{
    compute_derived_metrics, BoundaryConvention, BurnInPolicy, CrossingDirection,
    DerivedMetricRequest, EndpointTarget, EventSide, MetricKind, MetricSpec, MetricStatus,
    NumericsPolicy, PeriodicRegimen, PopulationSpec, RegimenAction, SensitivityStatus, TiePolicy,
    TrajectorySpec, Window, DERIVED_METRIC_REQUEST_SCHEMA,
};
use mantra_model::{load_model_package, DecisionSeedLayout, DoseSeedField, RuntimePolicy};
use mantra_types::SemanticId;
use serde_json::{json, Value};
use std::collections::BTreeMap;

/// A fixture's bytes, or for `michaelis_menten_elimination_output` (issue #420) the
/// Michaelis-Menten fixture with its endpoint observing a declared output, the elimination rate
/// `Vmax A / (Km + A)`, a nonlinear function of the state.
fn model_bytes(name: &str) -> Vec<u8> {
    let read = |name: &str| {
        std::fs::read(format!(
            "{}/../../fixtures/{name}.model.json",
            env!("CARGO_MANIFEST_DIR")
        ))
        .unwrap()
    };
    if name != "michaelis_menten_elimination_output" {
        return read(name);
    }
    let mut package: Value =
        serde_json::from_slice(&read("one_compartment_iv_bolus_michaelis_menten")).unwrap();
    let model = &mut package["scientific_model"];
    model["parameters"][2]["unit"] = json!({"symbol": "mg/h"});
    model["interface"] = json!({"outputs": [{
        "id": "ELIMINATION", "unit": {"symbol": "mg/h"},
        "expression": {"op": "divide",
            "numerator": {"op": "multiply", "args": [
                {"op": "individual", "id": "Vmax_i"}, {"op": "state", "id": "Central"}]},
            "denominator": {"op": "add", "args": [
                {"op": "individual", "id": "Km_i"}, {"op": "state", "id": "Central"}]}}}]});
    model["endpoints"][0]["prediction"] = json!({"output": {"id": "ELIMINATION"}});
    serde_json::to_vec(&package).unwrap()
}

fn events(dose: Value) -> String {
    json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "records": [dose]
    })
    .to_string()
}

fn dose(administration: &str, time: f64, extra: Value) -> Value {
    let mut record = json!({
        "subject": "s1", "time": time, "order": 0, "source_row": 0,
        "kind": "dose", "administration": administration
    });
    for (key, value) in extra.as_object().unwrap() {
        record[key] = value.clone();
    }
    record
}

#[derive(Debug)]
struct Reading {
    values: Vec<Option<f64>>,
    times: Vec<Option<f64>>,
    gradients: Vec<Vec<f64>>,
    statuses: Vec<SensitivityStatus>,
    reasons: Vec<Option<String>>,
}

fn metrics(threshold: f64) -> Vec<(&'static str, MetricKind)> {
    vec![
        ("auc", MetricKind::Integral),
        ("cmax", MetricKind::Maximum),
        (
            "c5",
            MetricKind::ValueAtTime {
                time: 5.0,
                event_side: None,
            },
        ),
        (
            "fall",
            MetricKind::FirstCrossing {
                threshold,
                direction: CrossingDirection::Falling,
            },
        ),
        (
            "above",
            MetricKind::DurationAbove {
                threshold,
                boundary: BoundaryConvention::Strict,
            },
        ),
        (
            "below",
            MetricKind::DurationBelow {
                threshold,
                boundary: BoundaryConvention::Strict,
            },
        ),
        (
            "tmax",
            MetricKind::TimeOfMaximum {
                tie: TiePolicy::First,
            },
        ),
    ]
}

/// The metrics every kernel scan checks; the threshold-duration and time-of-extremum rules have
/// their own tests because a boundary extremum (an IV bolus) is refused by design.
const SCAN_IDS: &[&str] = &["auc", "cmax", "c5", "fall"];

fn read(
    model: &str,
    document: &str,
    layout: Option<DecisionSeedLayout>,
    threshold: f64,
) -> Reading {
    read_with(model, document, layout, threshold, metrics(threshold))
}

fn continuous_window() -> TrajectorySpec {
    TrajectorySpec::ContinuousPrediction {
        window: Window {
            start: 0.0,
            end: 24.0,
        },
        event_side: Some(EventSide::After),
        end_event_side: None,
    }
}

#[allow(dead_code)]
fn read_with(
    model: &str,
    document: &str,
    layout: Option<DecisionSeedLayout>,
    threshold: f64,
    metric_list: Vec<(&'static str, MetricKind)>,
) -> Reading {
    read_traj(
        model,
        document,
        layout,
        threshold,
        metric_list,
        continuous_window(),
    )
}

fn read_traj(
    model: &str,
    document: &str,
    layout: Option<DecisionSeedLayout>,
    threshold: f64,
    metric_list: Vec<(&'static str, MetricKind)>,
    trajectory: TrajectorySpec,
) -> Reading {
    read_all(
        model,
        document,
        layout,
        threshold,
        metric_list,
        trajectory,
        None,
    )
}

fn read_all(
    model: &str,
    document: &str,
    layout: Option<DecisionSeedLayout>,
    threshold: f64,
    metric_list: Vec<(&'static str, MetricKind)>,
    trajectory: TrajectorySpec,
    regimen: Option<PeriodicRegimen>,
) -> Reading {
    read_numerics(
        model,
        document,
        layout,
        threshold,
        metric_list,
        trajectory,
        regimen,
        NumericsPolicy::default(),
    )
}

#[allow(clippy::too_many_arguments)]
fn read_numerics(
    model: &str,
    document: &str,
    layout: Option<DecisionSeedLayout>,
    threshold: f64,
    metric_list: Vec<(&'static str, MetricKind)>,
    trajectory: TrajectorySpec,
    regimen: Option<PeriodicRegimen>,
    numerics: NumericsPolicy,
) -> Reading {
    let package = load_model_package(&model_bytes(model)).unwrap().package;
    let hash = package.semantic_hash().unwrap();
    let mut plan = package.compile().unwrap();
    let endpoint = plan.endpoints[0].id.clone();
    let layout_is_seeded = layout.is_some();
    if let Some(layout) = layout {
        plan = plan.with_decision_seeds(layout);
    }
    let document = mantra_data::load_event_document(document.as_bytes())
        .unwrap()
        .document;
    let request = DerivedMetricRequest {
        frem_experiment: None,
        series: Vec::new(),
        summary: None,
        schema_version: DERIVED_METRIC_REQUEST_SCHEMA.into(),
        target: EndpointTarget {
            endpoint: SemanticId(endpoint.0.clone()),
            scale: None,
        }
        .into(),
        trajectory,
        metrics: metric_list
            .into_iter()
            .map(|(id, kind)| MetricSpec {
                series: None,
                id: id.into(),
                kind,
            })
            .collect(),
        population: PopulationSpec::Typical,
        numerics,
        regimen,
    };
    let report = compute_derived_metrics(
        &plan,
        &compile_event_document(&document).unwrap(),
        &request,
        &RuntimePolicy::default(),
        &hash,
    )
    .unwrap();
    let results = &report.results[0].metrics;
    for metric in results {
        if metric.id != "fall" || threshold > 0.0 && layout_is_seeded {
            assert_eq!(metric.status, MetricStatus::Ok, "{}", metric.id);
        }
    }
    Reading {
        values: results.iter().map(|m| m.value).collect(),
        times: results.iter().map(|m| m.time).collect(),
        gradients: results
            .iter()
            .map(|m| {
                m.sensitivity
                    .as_ref()
                    .map(|s| s.gradient.clone())
                    .unwrap_or_default()
            })
            .collect(),
        statuses: results
            .iter()
            .map(|m| {
                m.sensitivity
                    .as_ref()
                    .map_or(SensitivityStatus::NonDifferentiable, |s| s.status)
            })
            .collect(),
        reasons: results
            .iter()
            .map(|m| m.sensitivity.as_ref().and_then(|s| s.reason.clone()))
            .collect(),
    }
}

fn quantity(reading: &Reading, index: usize) -> f64 {
    reading.times[index].or(reading.values[index]).unwrap()
}

/// Compares every differentiable metric's gradient with a central difference of the document.
#[allow(clippy::too_many_arguments)]
fn check(
    model: &str,
    base: Value,
    field: &str,
    seed: DoseSeedField,
    step: f64,
    skip: &[&str],
    tolerance: f64,
) {
    check_ids(model, base, field, seed, step, skip, tolerance, SCAN_IDS);
}

#[allow(clippy::too_many_arguments)]
fn check_ids(
    model: &str,
    base: Value,
    field: &str,
    seed: DoseSeedField,
    step: f64,
    skip: &[&str],
    tolerance: f64,
    ids: &[&str],
) {
    let layout = DecisionSeedLayout {
        dimension: 1,
        fields: BTreeMap::from([((0, seed), vec![1.0])]),
        regimen: None,
    };
    let plain = read(model, &events(base.clone()), None, 0.0_f64.max(1e-300));
    // A falling threshold half-way down from the maximum.
    let threshold = 0.5 * plain.values[1].unwrap();
    let analytic = read(model, &events(base.clone()), Some(layout), threshold);
    let bumped = |delta: f64| {
        let mut record = base.clone();
        let value = record[field].as_f64().unwrap_or(0.0) + delta;
        record[field] = json!(value);
        read(model, &events(record), None, threshold)
    };
    let (up, down) = (bumped(step), bumped(-step));
    for (index, (id, _)) in metrics(threshold).iter().enumerate() {
        if skip.contains(id) || !ids.contains(id) {
            continue;
        }
        let expected = (quantity(&up, index) - quantity(&down, index)) / (2.0 * step);
        assert_eq!(
            analytic.statuses[index],
            SensitivityStatus::Differentiable,
            "{model} {field} {id}: {:?}",
            analytic.reasons[index]
        );
        let got = analytic.gradients[index][0];
        assert!(
            (got - expected).abs() <= tolerance * (1.0 + expected.abs()),
            "{model} d{id}/d{field}: forward-mode {got} vs finite difference {expected}"
        );
    }
}

const BOLUS_MODELS: [(&str, &str); 6] = [
    ("mammillary_two_compartment", "iv"),
    ("two_compartment_iv_bolus", "iv"),
    ("one_compartment_iv_bolus_michaelis_menten", "iv"),
    ("one_compartment_michaelis_menten_multi_dose", "iv"),
    ("one_compartment_zero_order_elimination_multi_dose", "iv"),
    ("two_compartment_matrix_exponential", "iv"),
];

#[test]
fn bolus_amount_gradients_match_finite_differences_on_every_kernel() {
    for (model, administration) in BOLUS_MODELS {
        // Zero-order elimination depletes its compartment at a time that depends on the dose: the
        // gradient trajectory jumps there, and the certificate refuses a gradient quadrature that
        // would not converge rather than reporting one.
        let skip: &[&str] = if model.contains("zero_order") {
            &["auc"]
        } else {
            &[]
        };
        check(
            model,
            dose(administration, 0.0, json!({"amount": 100.0})),
            "amount",
            DoseSeedField::Amount,
            1e-2,
            skip,
            1e-4,
        );
    }
    check(
        "one_compartment_oral",
        dose("extravascular", 0.0, json!({"amount": 100.0})),
        "amount",
        DoseSeedField::Amount,
        1e-2,
        &[],
        1e-4,
    );
    check(
        "one_compartment_transit_fixed_n",
        dose("extravascular", 0.0, json!({"amount": 100.0})),
        "amount",
        DoseSeedField::Amount,
        1e-2,
        &[],
        1e-4,
    );
}

/// Runs `check` and returns the panic message, so one scan reports every failing kernel.
#[allow(clippy::too_many_arguments)]
fn attempt(
    model: &str,
    base: Value,
    field: &str,
    seed: DoseSeedField,
    step: f64,
    skip: &[&str],
    tolerance: f64,
) -> Option<String> {
    let outcome = std::panic::catch_unwind(|| {
        check(model, base, field, seed, step, skip, tolerance);
    });
    outcome.err().map(|payload| {
        payload
            .downcast_ref::<String>()
            .cloned()
            .or_else(|| payload.downcast_ref::<&str>().map(|s| (*s).to_string()))
            .unwrap_or_default()
    })
}

/// The kernels that execute a finite infusion: the ODE kernels (`Direct` dosing) and the matrix
/// exponential. The other analytical kernels are bolus-only or depot-routed by contract.
const INFUSION_MODELS: &[&str] = &[
    "two_compartment_iv_bolus",
    "one_compartment_iv_bolus_michaelis_menten",
    "two_compartment_matrix_exponential",
];

fn all_kernels() -> Vec<(&'static str, &'static str)> {
    let mut all = BOLUS_MODELS.to_vec();
    all.push(("one_compartment_oral", "extravascular"));
    all.push(("one_compartment_transit_fixed_n", "extravascular"));
    all
}

fn scan(
    label: &str,
    base: impl Fn(&str) -> Value,
    field: &str,
    seed: DoseSeedField,
    skip: &[&str],
    supports: &[&str],
) -> Vec<String> {
    let mut failures = Vec::new();
    for (model, administration) in all_kernels() {
        if !supports.is_empty() && !supports.contains(&model) {
            continue;
        }
        let skip: Vec<&str> = if model.contains("zero_order") {
            skip.iter().copied().chain(["auc"]).collect()
        } else {
            skip.to_vec()
        };
        if let Some(message) = attempt(model, base(administration), field, seed, 1e-2, &skip, 1e-4)
        {
            failures.push(format!(
                "[{label}] {model}: {}",
                message.lines().next().unwrap_or("")
            ));
        }
    }
    failures
}

#[test]
fn scan_time_lag_and_infusion_decisions() {
    let mut failures = Vec::new();
    failures.extend(scan(
        "time",
        |adm| dose(adm, 0.5, json!({"amount": 100.0})),
        "time",
        DoseSeedField::Time,
        &["cmax"],
        &[],
    ));
    failures.extend(scan(
        "lag",
        |adm| dose(adm, 0.0, json!({"amount": 100.0, "lag": 0.5})),
        "lag",
        DoseSeedField::Lag,
        &["cmax"],
        &[],
    ));
    failures.extend(scan(
        "infusion amount",
        |adm| dose(adm, 0.0, json!({"amount": 100.0, "duration": 2.0})),
        "amount",
        DoseSeedField::Amount,
        &["cmax"],
        INFUSION_MODELS,
    ));
    failures.extend(scan(
        "infusion duration",
        |adm| dose(adm, 0.0, json!({"amount": 100.0, "duration": 2.0})),
        "duration",
        DoseSeedField::Duration,
        &["cmax"],
        INFUSION_MODELS,
    ));
    failures.extend(scan(
        "infusion rate",
        |adm| dose(adm, 0.0, json!({"rate": 50.0, "duration": 2.0})),
        "rate",
        DoseSeedField::Rate,
        &["cmax"],
        INFUSION_MODELS,
    ));
    assert!(failures.is_empty(), "\n{}", failures.join("\n"));
}

/// Absorption-model `mammillary_linear` (issue #101 shape): the decision block must reach the
/// absorption submodel's dose history, not only the bolus/depot routes. `k0ka_star` is the linked
/// zero-then-first-order model; the event-lag variant takes its lag from the dose record, so a lag
/// decision is live there (elsewhere the lag is a model value and a record lag is inert).
#[test]
fn absorption_model_mammillary_decisions_match_finite_differences() {
    let mut failures = Vec::new();
    for model in [
        "mammillary_k0ka",
        "mammillary_k0ka_linked",
        "mammillary_k0ka_event_lag",
    ] {
        let lag = if model.ends_with("event_lag") {
            json!({"amount": 100.0, "lag": 0.5})
        } else {
            json!({"amount": 100.0})
        };
        let mut cases = vec![
            (
                "amount",
                dose("extravascular", 0.0, lag.clone()),
                "amount",
                DoseSeedField::Amount,
                vec![],
            ),
            (
                "time",
                dose("extravascular", 0.5, lag.clone()),
                "time",
                DoseSeedField::Time,
                vec!["cmax"],
            ),
        ];
        if model.ends_with("event_lag") {
            cases.push((
                "lag",
                dose("extravascular", 0.0, lag.clone()),
                "lag",
                DoseSeedField::Lag,
                vec!["cmax"],
            ));
        }
        for (label, base, field, seed, skip) in cases {
            if let Some(message) = attempt(model, base, field, seed, 1e-2, &skip, 1e-4) {
                failures.push(format!(
                    "[{model} {label}] {}",
                    message.lines().next().unwrap_or("")
                ));
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// Threshold durations and the time of an extremum (issue #66): closed-loop against central
/// differences of the event document. The time of maximum of an oral dose is interior; with a
/// lagged or moved dose it shifts one-for-one, with the amount it does not move (linear kinetics).
#[test]
fn threshold_duration_and_time_of_extremum_match_finite_differences() {
    let mut failures = Vec::new();
    let mut run = |label: &str, model: &str, base: Value, field: &str, seed, ids: &[&str]| {
        let outcome = std::panic::catch_unwind(|| {
            check_ids(model, base, field, seed, 1e-2, &[], 1e-4, ids);
        });
        if let Err(payload) = outcome {
            let message = payload
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| payload.downcast_ref::<&str>().map(|s| (*s).to_string()))
                .unwrap_or_default();
            failures.push(format!(
                "[{label} {model}] {}",
                message.lines().next().unwrap_or("")
            ));
        }
    };
    for model in ["one_compartment_oral", "mammillary_k0ka"] {
        let time_dose = || dose("extravascular", 0.5, json!({"amount": 100.0}));
        run(
            "amount",
            model,
            dose("extravascular", 0.0, json!({"amount": 100.0})),
            "amount",
            DoseSeedField::Amount,
            &["above", "below", "tmax"],
        );
        run(
            "time",
            model,
            time_dose(),
            "time",
            DoseSeedField::Time,
            &["above", "below", "tmax"],
        );
    }
    // A lag that comes from the dose record shifts the whole trajectory, so the time of maximum
    // moves one-for-one with it.
    run(
        "lag",
        "mammillary_k0ka_event_lag",
        dose("extravascular", 0.0, json!({"amount": 100.0, "lag": 0.5})),
        "lag",
        DoseSeedField::Lag,
        &["above", "below", "tmax"],
    );
    // Bolus kernels: the region is entered at the dose (a jump at a fixed or moving event) and left
    // at a smooth falling root.
    for (model, administration) in BOLUS_MODELS {
        if model.contains("zero_order") {
            continue;
        }
        run(
            "bolus amount",
            model,
            dose(administration, 0.0, json!({"amount": 100.0})),
            "amount",
            DoseSeedField::Amount,
            &["above", "below"],
        );
        run(
            "bolus time",
            model,
            dose(administration, 0.5, json!({"amount": 100.0})),
            "time",
            DoseSeedField::Time,
            &["above", "below"],
        );
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// A linearly interpolated sampled-schedule duration: the threshold-crossing intervals' roots move
/// with the samples' decision gradients (issue #66).
#[test]
fn sampled_threshold_duration_matches_finite_differences() {
    let times = vec![0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0];
    let trajectory = || TrajectorySpec::SampledPrediction {
        times: times.clone(),
        interpolation: mantra_engine::derived_metrics::SampleInterpolation::LinearTrapezoid,
        event_side: Some(EventSide::After),
    };
    let kinds = |threshold: f64| {
        vec![
            (
                "above",
                MetricKind::DurationAbove {
                    threshold,
                    boundary: BoundaryConvention::Strict,
                },
            ),
            (
                "below",
                MetricKind::DurationBelow {
                    threshold,
                    boundary: BoundaryConvention::Strict,
                },
            ),
        ]
    };
    for model in ["one_compartment_oral", "mammillary_k0ka"] {
        let base = dose("extravascular", 0.0, json!({"amount": 100.0}));
        // A threshold between the peak and the tail, so the region is entered and left inside the
        // schedule.
        let plain = read_traj(
            model,
            &events(base.clone()),
            None,
            0.0,
            vec![("cmax", MetricKind::Maximum)],
            trajectory(),
        );
        let threshold = 0.5 * plain.values[0].unwrap();
        let layout = DecisionSeedLayout {
            dimension: 1,
            fields: BTreeMap::from([((0, DoseSeedField::Amount), vec![1.0])]),
            regimen: None,
        };
        let analytic = read_traj(
            model,
            &events(base.clone()),
            Some(layout),
            threshold,
            kinds(threshold),
            trajectory(),
        );
        let bumped = |delta: f64| {
            let mut record = base.clone();
            record["amount"] = json!(100.0 + delta);
            read_traj(
                model,
                &events(record),
                None,
                threshold,
                kinds(threshold),
                trajectory(),
            )
        };
        let (up, down) = (bumped(1e-3), bumped(-1e-3));
        for index in 0..2 {
            let expected = (up.values[index].unwrap() - down.values[index].unwrap()) / 2e-3;
            assert_eq!(analytic.statuses[index], SensitivityStatus::Differentiable);
            let got = analytic.gradients[index][0];
            assert!(
                (got - expected).abs() <= 1e-6 * (1.0 + expected.abs()),
                "{model} sampled duration {index}: {got} vs {expected}"
            );
        }
    }
}

/// An extremum on an event is a boundary value, not a stationary point: refused with a reason.
#[test]
fn boundary_time_of_extremum_is_refused() {
    let reading = read_with(
        "two_compartment_iv_bolus",
        &events(dose("iv", 0.0, json!({"amount": 100.0}))),
        Some(DecisionSeedLayout {
            dimension: 1,
            fields: BTreeMap::from([((0, DoseSeedField::Amount), vec![1.0])]),
            regimen: None,
        }),
        1.0,
        vec![(
            "tmax",
            MetricKind::TimeOfMaximum {
                tie: TiePolicy::First,
            },
        )],
    );
    assert_eq!(reading.statuses[0], SensitivityStatus::NonDifferentiable);
    assert!(reading.reasons[0].as_deref().unwrap().contains("boundary"));
}

fn observed(
    times: &[f64],
    censoring: Option<mantra_engine::derived_metrics::ObservationCensoring>,
) -> TrajectorySpec {
    TrajectorySpec::ObservedOutcome {
        times: times.to_vec(),
        interpolation: mantra_engine::derived_metrics::SampleInterpolation::LinearTrapezoid,
        event_side: Some(EventSide::After),
        noise_draws: 1,
        censoring,
        seed: Some(20260929),
    }
}

/// `observed_outcome` (issue #66): with the keyed noise draws held fixed, the sample moves with
/// the prediction by the reparameterisation derivative, so the metric gradient must match central
/// differences of the *document* recomputed on the same stream. Additive (`mammillary_k0ka`) and
/// combined (`one_compartment_oral`) errors; the noise is large enough that a gradient that ignored
/// the proportional part of the draw (`1 + sigma z`) would fail.
#[test]
fn observed_outcome_gradients_match_finite_differences_at_fixed_draws() {
    let times = [0.5, 1.0, 2.0, 4.0, 5.0, 8.0, 12.0, 16.0, 24.0];
    let kinds = |threshold: f64| {
        vec![
            ("auc", MetricKind::Integral),
            ("cmax", MetricKind::Maximum),
            (
                "c5",
                MetricKind::ValueAtTime {
                    time: 5.0,
                    event_side: None,
                },
            ),
            (
                "above",
                MetricKind::DurationAbove {
                    threshold,
                    boundary: BoundaryConvention::Strict,
                },
            ),
        ]
    };
    for model in ["mammillary_k0ka", "one_compartment_oral"] {
        let base = dose("extravascular", 0.0, json!({"amount": 100.0}));
        let plain = read_traj(
            model,
            &events(base.clone()),
            None,
            0.0,
            vec![("cmax", MetricKind::Maximum)],
            observed(&times, None),
        );
        let threshold = 0.5 * plain.values[0].unwrap();
        let layout = DecisionSeedLayout {
            dimension: 1,
            fields: BTreeMap::from([((0, DoseSeedField::Amount), vec![1.0])]),
            regimen: None,
        };
        let analytic = read_traj(
            model,
            &events(base.clone()),
            Some(layout),
            threshold,
            kinds(threshold),
            observed(&times, None),
        );
        let bumped = |delta: f64| {
            let mut record = base.clone();
            record["amount"] = json!(100.0 + delta);
            read_traj(
                model,
                &events(record),
                None,
                threshold,
                kinds(threshold),
                observed(&times, None),
            )
        };
        let (up, down) = (bumped(1e-3), bumped(-1e-3));
        for (index, (id, _)) in kinds(threshold).iter().enumerate() {
            let expected = (up.values[index].unwrap() - down.values[index].unwrap()) / 2e-3;
            assert_eq!(
                analytic.statuses[index],
                SensitivityStatus::Differentiable,
                "{model} {id}: {:?}",
                analytic.reasons[index]
            );
            let got = analytic.gradients[index][0];
            assert!(
                (got - expected).abs() <= 1e-6 * (1.0 + expected.abs()),
                "{model} observed {id}: forward-mode {got} vs finite difference {expected}"
            );
        }
    }
}

/// Reporting-limit censoring makes the retained set piecewise in the decision, so a pathwise
/// derivative would miss the boundary mass: refused, not approximated.
#[test]
fn observed_outcome_with_censoring_has_no_decision_gradient() {
    let censoring = Some(mantra_engine::derived_metrics::ObservationCensoring {
        lloq: Some(0.06),
        uloq: None,
        policy: mantra_engine::derived_metrics::CensoringPolicy::KeepValue,
    });
    let outcome = std::panic::catch_unwind(|| {
        read_traj(
            "mammillary_k0ka",
            &events(dose("extravascular", 0.0, json!({"amount": 100.0}))),
            Some(DecisionSeedLayout {
                dimension: 1,
                fields: BTreeMap::from([((0, DoseSeedField::Amount), vec![1.0])]),
                regimen: None,
            }),
            1.0,
            vec![("auc", MetricKind::Integral)],
            observed(&[1.0, 2.0, 4.0, 8.0], censoring),
        )
    });
    let payload = outcome.expect_err("a censored observed_outcome must be refused");
    let message = payload
        .downcast_ref::<String>()
        .cloned()
        .unwrap_or_default();
    assert!(message.contains("censoring"), "{message}");
}

/// Decisions bound into a periodic regimen's cycle (issue #66): the period, and an action's
/// amount, offset and lag, through `fixed_cycles` and `periodic_convergence`, on kernels that
/// execute a bolus: against central differences of the *regimen* recomputed through the unseeded
/// path. The event document carries no dose (a regimen replaces the scenario's dosing).
fn regimen(
    administration: DoseAdministration,
    period: f64,
    amount: f64,
    offset: f64,
    lag: Option<f64>,
    burn_in: BurnInPolicy,
) -> PeriodicRegimen {
    PeriodicRegimen {
        cycle: vec![
            RegimenAction::Dose {
                offset: 0.0,
                order: None,
                administration,
                amount: Some(amount),
                rate: None,
                duration: None,
                lag,
                bioavailability: None,
            },
            RegimenAction::Dose {
                offset,
                order: None,
                administration,
                amount: Some(0.5 * amount),
                rate: None,
                duration: None,
                lag,
                bioavailability: None,
            },
        ],
        period,
        burn_in,
    }
}

fn regimen_document() -> String {
    json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "records": [{"subject": "s1", "time": 0.0, "order": null, "source_row": 0,
                     "kind": "observation", "value": 1.0}]
    })
    .to_string()
}

#[test]
#[ignore = "heavy: run with just check-heavy"]
fn regimen_decision_gradients_match_finite_differences() {
    let burn_ins = [
        ("fixed", BurnInPolicy::FixedCycles { count: 5 }),
        (
            "converged",
            BurnInPolicy::PeriodicConvergence {
                absolute_tolerance: 1e-8,
                relative_tolerance: 1e-8,
                consecutive_cycles: 2,
                maximum_cycles: 80,
            },
        ),
    ];
    let cases: [(&str, DoseAdministration); 3] = [
        ("one_compartment_oral", DoseAdministration::Extravascular),
        ("two_compartment_iv_bolus", DoseAdministration::Iv),
        ("two_compartment_matrix_exponential", DoseAdministration::Iv),
    ];
    let ids = ["auc", "cmax", "c5", "fall", "above", "below"];
    let mut failures = Vec::new();
    for (model, administration) in cases {
        for (label, burn_in) in &burn_ins {
            // The steady-state search is the slow part: it runs on the analytical and the
            // mammillary kernel, for the coordinates that exercise the gradient certificate (the
            // period moves every earlier cycle; a lag moves the analysed cycle's own doses).
            if *label == "converged" && model == "two_compartment_matrix_exponential" {
                continue;
            }
            let coordinates: &[&str] = if *label == "converged" {
                if model == "one_compartment_oral" {
                    &["period"]
                } else {
                    &["lag"]
                }
            } else {
                &["period", "amount", "offset", "lag"]
            };
            for &coordinate in coordinates {
                let lag = (coordinate == "lag").then_some(0.4);
                let base = |delta: f64| -> PeriodicRegimen {
                    let (mut period, mut amount, mut offset, mut lag_value) =
                        (12.0, 100.0, 5.0, lag);
                    match coordinate {
                        "period" => period += delta,
                        "amount" => amount += delta,
                        "offset" => offset += delta,
                        _ => lag_value = lag_value.map(|l| l + delta),
                    }
                    regimen(
                        administration,
                        period,
                        amount,
                        offset,
                        lag_value,
                        burn_in.clone(),
                    )
                };
                let mut seeds = mantra_model::RegimenSeeds::default();
                match coordinate {
                    "period" => seeds.period = vec![1.0],
                    "amount" => {
                        seeds.fields.insert((0, DoseSeedField::Amount), vec![1.0]);
                        seeds.fields.insert((1, DoseSeedField::Amount), vec![0.5]);
                    }
                    "offset" => {
                        seeds.fields.insert((1, DoseSeedField::Time), vec![1.0]);
                    }
                    _ => {
                        seeds.fields.insert((0, DoseSeedField::Lag), vec![1.0]);
                        seeds.fields.insert((1, DoseSeedField::Lag), vec![1.0]);
                    }
                }
                if seeds.period.is_empty() {
                    seeds.period = vec![0.0];
                }
                let layout = DecisionSeedLayout {
                    dimension: 1,
                    fields: BTreeMap::new(),
                    regimen: Some(seeds),
                };
                let window = |period: f64| TrajectorySpec::ContinuousPrediction {
                    window: Window {
                        start: 0.0,
                        end: period,
                    },
                    event_side: Some(EventSide::After),
                    end_event_side: Some(EventSide::Before),
                };
                let kinds = |threshold: f64| {
                    vec![
                        ("auc", MetricKind::Integral),
                        ("cmax", MetricKind::Maximum),
                        (
                            "c5",
                            MetricKind::ValueAtTime {
                                time: 3.0,
                                event_side: None,
                            },
                        ),
                        (
                            "fall",
                            MetricKind::FirstCrossing {
                                threshold,
                                direction: CrossingDirection::Falling,
                            },
                        ),
                        (
                            "above",
                            MetricKind::DurationAbove {
                                threshold,
                                boundary: BoundaryConvention::Strict,
                            },
                        ),
                        (
                            "below",
                            MetricKind::DurationBelow {
                                threshold,
                                boundary: BoundaryConvention::Strict,
                            },
                        ),
                    ]
                };
                let outcome = std::panic::catch_unwind(|| {
                    let plain = read_all(
                        model,
                        &regimen_document(),
                        None,
                        0.0,
                        vec![("cmax", MetricKind::Maximum)],
                        window(12.0),
                        Some(base(0.0)),
                    );
                    let threshold = 0.5 * plain.values[0].unwrap();
                    let analytic = read_all(
                        model,
                        &regimen_document(),
                        Some(layout.clone()),
                        threshold,
                        kinds(threshold),
                        window(12.0),
                        Some(base(0.0)),
                    );
                    let step = 1e-2;
                    let bumped = |delta: f64| {
                        read_all(
                            model,
                            &regimen_document(),
                            None,
                            threshold,
                            kinds(threshold),
                            window(12.0),
                            Some(base(delta)),
                        )
                    };
                    let (up, down) = (bumped(step), bumped(-step));
                    for (index, (id, _)) in kinds(threshold).iter().enumerate() {
                        // A bolus peak sits on the dose event, which these coordinates move: a
                        // refusal by design (see `boundary_time_of_extremum_is_refused`).
                        let peak_on_moving_event = *id == "cmax"
                            && administration == DoseAdministration::Iv
                            && matches!(coordinate, "offset" | "lag");
                        if !ids.contains(id) || peak_on_moving_event {
                            continue;
                        }
                        let expected =
                            (quantity(&up, index) - quantity(&down, index)) / (2.0 * step);
                        assert_eq!(
                            analytic.statuses[index],
                            SensitivityStatus::Differentiable,
                            "{id}: {:?}",
                            analytic.reasons[index]
                        );
                        let got = analytic.gradients[index][0];
                        assert!(
                            (got - expected).abs() <= 1e-4 * (1.0 + expected.abs()),
                            "d{id}/d{coordinate}: forward-mode {got} vs finite difference {expected}"
                        );
                    }
                });
                if let Err(payload) = outcome {
                    let message = payload
                        .downcast_ref::<String>()
                        .cloned()
                        .or_else(|| payload.downcast_ref::<&str>().map(|s| (*s).to_string()))
                        .unwrap_or_default();
                    failures.push(format!(
                        "[{model} {label} {coordinate}] {}",
                        message.lines().next().unwrap_or("")
                    ));
                }
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// State convergence does not imply gradient convergence (issue #66): a sensitivity to the period
/// carries a `k * exp(-k t)` factor the state does not. Sweeping the cycle cap, there is a cap at
/// which the state has converged but the gradient has not, and it is refused with that reason
/// rather than reported; with room to advance, the gradient is taken from the first cycle where it
/// is itself periodic and matches the finite difference of the converged metric.
#[test]
fn regimen_gradient_is_certified_periodic_not_assumed() {
    let model = "one_compartment_oral";
    let burn_in = |maximum: usize| BurnInPolicy::PeriodicConvergence {
        absolute_tolerance: 1e-12,
        relative_tolerance: 1e-3,
        consecutive_cycles: 1,
        maximum_cycles: maximum,
    };
    let window = || TrajectorySpec::ContinuousPrediction {
        window: Window {
            start: 0.0,
            end: 12.0,
        },
        event_side: Some(EventSide::After),
        end_event_side: Some(EventSide::Before),
    };
    let layout = || DecisionSeedLayout {
        dimension: 1,
        fields: BTreeMap::new(),
        regimen: Some(mantra_model::RegimenSeeds {
            period: vec![1.0],
            fields: BTreeMap::new(),
        }),
    };
    let run = |maximum: usize, period: f64, seeded: bool| {
        let cycle = regimen(
            DoseAdministration::Extravascular,
            period,
            100.0,
            5.0,
            None,
            burn_in(maximum),
        );
        std::panic::catch_unwind(|| {
            read_all(
                model,
                &regimen_document(),
                seeded.then(layout),
                0.0,
                vec![(
                    "auc",
                    MetricKind::ValueAtTime {
                        time: 3.0,
                        event_side: None,
                    },
                )],
                window(),
                Some(cycle),
            )
        })
    };
    let mut refused = None;
    let mut certified = None;
    for maximum in 2..=60 {
        // The state must have converged for the metric to be reported at all.
        let Ok(reading) = run(maximum, 12.0, true) else {
            continue;
        };
        match reading.statuses[0] {
            SensitivityStatus::NonDifferentiable => {
                let reason = reading.reasons[0].clone().unwrap_or_default();
                assert!(reason.contains("periodic steady state"), "{reason}");
                refused.get_or_insert(maximum);
            }
            SensitivityStatus::Differentiable => {
                certified = Some((maximum, reading.gradients[0][0]));
                break;
            }
        }
    }
    assert!(
        refused.is_some(),
        "no cap had a converged state with an unconverged gradient: the certificate is inert"
    );
    let (_, got) = certified.expect("a large enough cap must certify the gradient");
    let converged = |period: f64| {
        let reading = run(60, period, false).unwrap();
        reading.values[0].unwrap()
    };
    let expected = (converged(12.0 + 1e-2) - converged(12.0 - 1e-2)) / 2e-2;
    assert!(
        (got - expected).abs() <= 1e-3 * (1.0 + expected.abs()),
        "certified gradient {got} vs finite difference {expected}"
    );
}

/// A transit-dosed `generic_ode` (issue #66): every dose appends to the input-rate history, whose
/// decision tangent is a time-varying forcing inside the tangent columns' own right-hand side.
/// Against central differences of the event document, on a fixed shape (n = 3) and on a fitted,
/// non-integer shape with a nonlinear ODE (n = 2.5).
#[test]
fn transit_dosed_generic_ode_decisions_match_finite_differences() {
    let mut failures = Vec::new();
    for model in [
        "generic_ode_transit_fixed_n",
        "generic_ode_transit_savic_nonlinear",
    ] {
        let cases: [(&str, Value, &str, DoseSeedField, &[&str]); 3] = [
            (
                "amount",
                dose("extravascular", 0.0, json!({"amount": 100.0})),
                "amount",
                DoseSeedField::Amount,
                &[],
            ),
            (
                "time",
                dose("extravascular", 0.5, json!({"amount": 100.0})),
                "time",
                DoseSeedField::Time,
                &["cmax"],
            ),
            (
                "lag",
                dose("extravascular", 0.0, json!({"amount": 100.0, "lag": 0.5})),
                "lag",
                DoseSeedField::Lag,
                &["cmax"],
            ),
        ];
        for (label, base, field, seed, skip) in cases {
            if let Some(message) = attempt(model, base, field, seed, 1e-2, skip, 1e-4) {
                failures.push(format!(
                    "[{model} {label}] {}",
                    message.lines().next().unwrap_or("")
                ));
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// The transit input-rate density's time derivative is unbounded for n < 2, so a decision that moves
/// a dose time or lag is refused; an amount decision needs no time derivative and is still exact.
/// A finite infusion into transit dosing is the engine's own refusal (no continuous-infusion input).
#[test]
fn transit_dosed_generic_ode_refusals_are_explicit() {
    let model = "generic_ode_transit_shape_1_5";
    assert_eq!(
        attempt(
            model,
            dose("extravascular", 0.0, json!({"amount": 100.0})),
            "amount",
            DoseSeedField::Amount,
            1e-2,
            &["cmax"],
            1e-4,
        ),
        None,
        "an amount decision is exact at any shape"
    );
    let layout = |field| DecisionSeedLayout {
        dimension: 1,
        fields: BTreeMap::from([((0, field), vec![1.0])]),
        regimen: None,
    };
    let refused = |base: Value, field: DoseSeedField, needle: &str| {
        let message = std::panic::catch_unwind(|| {
            read_traj(
                model,
                &events(base),
                Some(layout(field)),
                1.0,
                vec![("auc", MetricKind::Integral)],
                continuous_window(),
            )
        })
        .expect_err("must be refused")
        .downcast_ref::<String>()
        .cloned()
        .unwrap_or_default();
        assert!(message.contains(needle), "{message}");
    };
    refused(
        dose("extravascular", 0.5, json!({"amount": 100.0})),
        DoseSeedField::Time,
        "shape n >= 2",
    );
    refused(
        dose(
            "extravascular",
            0.0,
            json!({"amount": 100.0, "duration": 2.0}),
        ),
        DoseSeedField::Amount,
        "no continuous-infusion input",
    );
}

/// `ode_output_integral` (issue #66): the value is diffsol's own output integral, the decision
/// gradient of the same functional the adaptive quadrature of each gradient component. Against
/// central differences of the value the same method reports, on the `generic_ode` kernels, and on
/// an endpoint that observes a declared output (issue #420).
#[test]
fn ode_output_integral_decision_gradients_match_finite_differences() {
    use mantra_engine::derived_metrics::IntegrationMethod;
    let numerics = || NumericsPolicy {
        integration_method: IntegrationMethod::OdeOutputIntegral,
        ..NumericsPolicy::default()
    };
    let metric_list = || {
        vec![
            ("auc", MetricKind::Integral),
            ("twa", MetricKind::TimeWeightedAverage),
        ]
    };
    for model in [
        "two_compartment_iv_bolus",
        "one_compartment_iv_bolus_michaelis_menten",
        "michaelis_menten_elimination_output",
    ] {
        for (field, seed, base) in [
            (
                "amount",
                DoseSeedField::Amount,
                dose("iv", 0.0, json!({"amount": 100.0})),
            ),
            (
                "time",
                DoseSeedField::Time,
                dose("iv", 0.5, json!({"amount": 100.0})),
            ),
        ] {
            let layout = DecisionSeedLayout {
                dimension: 1,
                fields: BTreeMap::from([((0, seed), vec![1.0])]),
                regimen: None,
            };
            let read = |layout: Option<DecisionSeedLayout>, document: Value| {
                read_numerics(
                    model,
                    &events(document),
                    layout,
                    1.0,
                    metric_list(),
                    continuous_window(),
                    None,
                    numerics(),
                )
            };
            let analytic = read(Some(layout), base.clone());
            let bumped = |delta: f64| {
                let mut record = base.clone();
                record[field] = json!(record[field].as_f64().unwrap_or(0.0) + delta);
                read(None, record)
            };
            let (up, down) = (bumped(1e-2), bumped(-1e-2));
            for (index, id) in ["auc", "twa"].iter().enumerate() {
                let expected = (up.values[index].unwrap() - down.values[index].unwrap()) / 2e-2;
                assert_eq!(
                    analytic.statuses[index],
                    SensitivityStatus::Differentiable,
                    "{model} {field} {id}: {:?}",
                    analytic.reasons[index]
                );
                let got = analytic.gradients[index][0];
                assert!(
                    (got - expected).abs() <= 2e-4 * (1.0 + expected.abs()),
                    "{model} d{id}/d{field}: {got} vs {expected}"
                );
            }
        }
    }
}

/// The log-down interpolation rule (issue #66): a falling sampled segment integrates as the log
/// mean `(y1 - y2) dt / ln(y1 / y2)`, and its decision gradient must be the exact partials of that
/// expression, checked against central differences of the value the same rule reports.
#[test]
fn log_down_sampled_integral_gradient_matches_finite_differences() {
    // No sample sits on the moved dose (t = 0.5): that case is refused, below.
    let times = vec![0.75, 1.0, 2.0, 4.0, 8.0, 12.0, 16.0, 24.0];
    let trajectory = || TrajectorySpec::SampledPrediction {
        times: times.clone(),
        interpolation: mantra_engine::derived_metrics::SampleInterpolation::LinearUpLogDown,
        event_side: Some(EventSide::After),
    };
    let kinds = || {
        vec![
            ("auc", MetricKind::Integral),
            ("twa", MetricKind::TimeWeightedAverage),
        ]
    };
    for model in ["one_compartment_oral", "mammillary_k0ka"] {
        for (field, seed, base) in [
            (
                "amount",
                DoseSeedField::Amount,
                dose("extravascular", 0.0, json!({"amount": 100.0})),
            ),
            (
                "time",
                DoseSeedField::Time,
                dose("extravascular", 0.5, json!({"amount": 100.0})),
            ),
        ] {
            let layout = DecisionSeedLayout {
                dimension: 1,
                fields: BTreeMap::from([((0, seed), vec![1.0])]),
                regimen: None,
            };
            let analytic = read_traj(
                model,
                &events(base.clone()),
                Some(layout),
                1.0,
                kinds(),
                trajectory(),
            );
            let bumped = |delta: f64| {
                let mut record = base.clone();
                record[field] = json!(record[field].as_f64().unwrap_or(0.0) + delta);
                read_traj(model, &events(record), None, 1.0, kinds(), trajectory())
            };
            let (up, down) = (bumped(1e-3), bumped(-1e-3));
            for (index, id) in ["auc", "twa"].iter().enumerate() {
                let expected = (up.values[index].unwrap() - down.values[index].unwrap()) / 2e-3;
                assert_eq!(
                    analytic.statuses[index],
                    SensitivityStatus::Differentiable,
                    "{model} {field} {id}: {:?}",
                    analytic.reasons[index]
                );
                let got = analytic.gradients[index][0];
                assert!(
                    (got - expected).abs() <= 1e-6 * (1.0 + expected.abs()),
                    "{model} d{id}/d{field}: {got} vs {expected}"
                );
            }
        }
    }
}

/// A sample that sits on an event a decision moves reads the state before or after the event
/// depending on which side the moved event lands, so its value is not continuous in the decision:
/// every sampled and observed metric is refused rather than given a one-sided derivative.
#[test]
fn a_sample_on_a_moved_event_has_no_decision_gradient() {
    let base = dose("extravascular", 0.5, json!({"amount": 100.0}));
    let layout = || DecisionSeedLayout {
        dimension: 1,
        fields: BTreeMap::from([((0, DoseSeedField::Time), vec![1.0])]),
        regimen: None,
    };
    let times = [0.5, 1.0, 2.0, 4.0, 8.0];
    for trajectory in [
        TrajectorySpec::SampledPrediction {
            times: times.to_vec(),
            interpolation: mantra_engine::derived_metrics::SampleInterpolation::LinearTrapezoid,
            event_side: Some(EventSide::After),
        },
        observed(&times, None),
    ] {
        let reading = read_traj(
            "one_compartment_oral",
            &events(base.clone()),
            Some(layout()),
            1.0,
            vec![("auc", MetricKind::Integral)],
            trajectory,
        );
        assert_eq!(reading.statuses[0], SensitivityStatus::NonDifferentiable);
        let reason = reading.reasons[0].clone().unwrap_or_default();
        assert!(reason.contains("sits on an event"), "{reason}");
    }
    // The same dose with its amount decided is unaffected: its time is not moved.
    let amount_layout = DecisionSeedLayout {
        dimension: 1,
        fields: BTreeMap::from([((0, DoseSeedField::Amount), vec![1.0])]),
        regimen: None,
    };
    let reading = read_traj(
        "one_compartment_oral",
        &events(base),
        Some(amount_layout),
        1.0,
        vec![("auc", MetricKind::Integral)],
        TrajectorySpec::SampledPrediction {
            times: times.to_vec(),
            interpolation: mantra_engine::derived_metrics::SampleInterpolation::LinearTrapezoid,
            event_side: Some(EventSide::After),
        },
    );
    assert_eq!(reading.statuses[0], SensitivityStatus::Differentiable);
}
