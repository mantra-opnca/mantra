//! End-to-end output-trace requests (issue #100) against closed-form solutions computed here
//! independently of any production formula: the one-compartment oral (Bateman) solution
//! `A_gut = D e^{-Ka t}`, `C = D Ka / (V (Ka - k)) (e^{-k t} - e^{-Ka t})`, `k = CL / V`.

use mantra_data::compile_event_document;
use mantra_engine::output_trace::{
    compute_output_trace_sensitivities, compute_output_traces, EvaluationArtifact,
    OutputTraceInputs, OutputTraceReport, OutputTraceRequest, TraceSensitivityReport, ValueStatus,
};
use mantra_engine::{evaluate_population, PopulationEvaluation};
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy, RuntimePolicy,
};
use mantra_types::math;
use serde_json::json;

const DOSE: f64 = 100.0;
const CL: f64 = 4.0;
const V: f64 = 20.0;
const KA: f64 = 1.2;

fn fixture() -> (
    ExecutableModelPlan,
    mantra_data::SegmentedPopulation,
    String,
    String,
) {
    let package = load_model_package(include_bytes!(
        "../../../fixtures/one_compartment_oral.model.json"
    ))
    .unwrap()
    .package;
    let hash = package.semantic_hash().unwrap();
    let model = package.compile().unwrap();
    let document = mantra_data::load_event_document(include_bytes!(
        "../../../fixtures/one_compartment_oral.events.json"
    ))
    .unwrap()
    .document;
    let fingerprint = mantra_data::semantic_fingerprint(&document).unwrap();
    (
        model,
        compile_event_document(&document).unwrap(),
        hash,
        fingerprint,
    )
}

fn conc(t: f64, cl: f64, v: f64, ka: f64) -> f64 {
    let k = cl / v;
    DOSE * ka / (v * (ka - k)) * (math::exp(-k * t) - math::exp(-ka * t))
}

fn request(value: serde_json::Value) -> OutputTraceRequest {
    serde_json::from_value(value).unwrap()
}

fn run(
    request: &OutputTraceRequest,
    evaluation: Option<&PopulationEvaluation>,
) -> mantra_types::Result<OutputTraceReport> {
    let (plan, population, model_hash, event_fingerprint) = fixture();
    compute_output_traces(
        &plan,
        &population,
        request,
        &OutputTraceInputs {
            model_hash,
            event_fingerprint,
            solver: GenericOdeSolverPolicy::default(),
            threads: 1,
            evaluation: evaluation.map(|evaluation| EvaluationArtifact {
                evaluation: evaluation.into(),
                model_hash: None,
                event_fingerprint: None,
            }),
        },
    )
}

fn value(report: &OutputTraceReport, row: usize, id: &str) -> f64 {
    report.rows[row]
        .values
        .iter()
        .find(|v| v.id.0 == id)
        .and_then(|v| v.value)
        .unwrap_or_else(|| {
            panic!(
                "row {row} has no value for {id}: {:?}",
                report.rows[row].values
            )
        })
}

fn base(schedule: serde_json::Value, quantities: serde_json::Value) -> OutputTraceRequest {
    request(json!({
        "schema_version": "mantra.output-trace-request/v1alpha1",
        "context": {"kind": "typical_for_subject"},
        "schedule": schedule,
        "row_quantities": quantities,
    }))
}

#[test]
fn between_event_times_match_the_bateman_solution() {
    let times = [0.25, 0.75, 3.0, 12.0, 30.0];
    let request = base(
        json!({"kind": "times", "values": times, "event_side": "after"}),
        json!([
            {"id": "gut", "source": {"kind": "state", "compartment": "depot"}},
            {"id": "central", "source": {"kind": "state", "compartment": "central"}},
            {"id": "conc", "source": {"kind": "endpoint_prediction", "endpoint": "DV"}},
        ]),
    );
    let report = run(&request, None).unwrap();
    let subjects = report.requested_rows / times.len();
    assert_eq!(report.rows.len(), subjects * times.len());
    for (i, row) in report.rows.iter().enumerate() {
        let t = row.time;
        assert_eq!(t, times[i % times.len()]);
        let c = conc(t, CL, V, KA);
        assert!(
            (value(&report, i, "conc") - c).abs() < 1e-9 * c.abs().max(1.0),
            "t={t}"
        );
        assert!((value(&report, i, "central") - c * V).abs() < 1e-7, "t={t}");
        assert!(
            (value(&report, i, "gut") - DOSE * math::exp(-KA * t)).abs() < 1e-7,
            "t={t}"
        );
    }
}

#[test]
fn every_observation_class_record_is_a_row_and_repeats_are_kept() {
    let (_, population, _, _) = fixture();
    let observations: usize = population
        .subjects
        .iter()
        .map(|s| s.events.iter().filter(|r| r.event.is_observation()).count())
        .sum();
    let request = base(
        json!({"kind": "events", "selector": {"record_classes": ["observation"]}, "record_side": "after"}),
        json!([{"id": "conc", "source": {"kind": "endpoint_prediction", "endpoint": "DV"}}]),
    );
    let report = run(&request, None).unwrap();
    assert_eq!(report.rows.len(), observations);
    assert!(report
        .rows
        .iter()
        .all(|r| r.source_row.is_some() && r.event_kind.is_some()));
    // Censored records are observation-class and must not be dropped.
    assert!(report
        .rows
        .iter()
        .any(|r| r.event_kind.as_deref() == Some("censored")));
}

#[test]
fn before_and_after_a_dose_boundary_differ_by_the_dose() {
    let request = base(
        json!({"kind": "union", "schedules": [
            {"kind": "times", "values": [0.0], "event_side": "before"},
            {"kind": "times", "values": [0.0], "event_side": "after"}]}),
        json!([{"id": "gut", "source": {"kind": "state", "compartment": "depot"}}]),
    );
    let report = run(&request, None).unwrap();
    assert_eq!(value(&report, 0, "gut"), 0.0);
    assert!((value(&report, 1, "gut") - DOSE).abs() < 1e-9);
    // The union keeps both requested rows per subject.
    assert_eq!(report.requested_rows, report.rows.len());
}

#[test]
fn explicit_latents_change_individual_parameters_and_predictions() {
    let eta = 0.3_f64;
    let (plan, _, _, _) = fixture();
    let ids: Vec<&str> = plan.eta_ids.iter().map(|i| i.0.as_str()).collect();
    let latent = |value: f64| {
        json!(ids
            .iter()
            .map(|id| json!({"level": "subject", "effect": id,
            "value": if *id == "ETA_CL" { value } else { 0.0 }}))
            .collect::<Vec<_>>())
    };
    let quantities = json!([
        {"id": "cl_i", "source": {"kind": "individual_parameter", "parameter": "CL_i"}},
        {"id": "conc", "source": {"kind": "endpoint_prediction", "endpoint": "DV"}},
        {"id": "eta_cl", "source": {"kind": "random_effect", "effect": "ETA_CL"}},
    ]);
    let (_, population, _, _) = fixture();
    let subjects: Vec<_> = population
        .subjects
        .iter()
        .map(|s| json!({"subject": s.subject.0, "values": latent(eta)}))
        .collect();
    let explicit = request(json!({
        "schema_version": "mantra.output-trace-request/v1alpha1",
        "context": {"kind": "explicit_latents", "subjects": subjects},
        "schedule": {"kind": "times", "values": [4.0], "event_side": "after"},
        "row_quantities": quantities,
    }));
    let typical = base(
        json!({"kind": "times", "values": [4.0], "event_side": "after"}),
        quantities,
    );
    let with = run(&explicit, None).unwrap();
    let without = run(&typical, None).unwrap();
    assert!((value(&with, 0, "cl_i") - CL * math::exp(eta)).abs() < 1e-12);
    assert!((value(&without, 0, "cl_i") - CL).abs() < 1e-12);
    assert!((value(&with, 0, "eta_cl") - eta).abs() < 1e-15);
    assert!((value(&with, 0, "conc") - conc(4.0, CL * math::exp(eta), V, KA)).abs() < 1e-9);
    assert!(value(&with, 0, "conc") < value(&without, 0, "conc"));
}

#[test]
fn conditional_modes_reads_the_supplied_evaluation_exactly() {
    let (plan, population, _, _) = fixture();
    let evaluation = evaluate_population(&plan, &population, &RuntimePolicy::default()).unwrap();
    let request = request(json!({
        "schema_version": "mantra.output-trace-request/v1alpha1",
        "context": {"kind": "conditional_modes", "source": "population_evaluation"},
        "schedule": {"kind": "times", "values": [4.0], "event_side": "after"},
        "row_quantities": [
            {"id": "eta_cl", "source": {"kind": "random_effect", "effect": "ETA_CL"}},
            {"id": "conc", "source": {"kind": "endpoint_prediction", "endpoint": "DV"}}],
        "subject_quantities": [
            {"id": "cnll", "source": {"kind": "conditional_nll"}},
            {"id": "lnll", "source": {"kind": "laplace_nll"}}],
        "run_quantities": [{"id": "obj", "source": {"kind": "population_objective"}}],
    }));
    let report = run(&request, Some(&evaluation)).unwrap();
    for (i, subject) in evaluation.subjects.iter().enumerate() {
        let eta_cl = plan.eta_ids.iter().position(|id| id.0 == "ETA_CL").unwrap();
        assert_eq!(value(&report, i, "eta_cl"), subject.eta[eta_cl]);
        let sv = report
            .subject_values
            .iter()
            .find(|s| s.subject == subject.subject.0)
            .unwrap();
        assert_eq!(sv.values[0].value, Some(subject.conditional_nll));
        assert_eq!(sv.values[1].value, Some(subject.laplace_nll));
    }
    assert_eq!(report.run_values[0].value, evaluation.objective);
    // Nonzero EBEs: the fitted-mode trace differs from the typical one.
    let typical = run(
        &base(
            json!({"kind": "times", "values": [4.0], "event_side": "after"}),
            json!([{"id": "conc", "source": {"kind": "endpoint_prediction", "endpoint": "DV"}}]),
        ),
        None,
    )
    .unwrap();
    assert_ne!(value(&report, 0, "conc"), value(&typical, 0, "conc"));
}

#[test]
fn evaluator_owned_quantities_need_a_compatible_source() {
    let mut r = json!({
        "schema_version": "mantra.output-trace-request/v1alpha1",
        "context": {"kind": "typical_for_subject"},
        "schedule": {"kind": "times", "values": [1.0], "event_side": "after"},
        "subject_quantities": [{"id": "x", "source": {"kind": "laplace_nll"}}],
    });
    assert!(run(&request(r.clone()), None).is_err());
    r["context"] = json!({"kind": "conditional_modes", "source": "population_evaluation"});
    assert!(run(&request(r), None).is_err(), "no evaluation supplied");
}

#[test]
fn expression_dag_is_checked() {
    let with = |expr: serde_json::Value, extra: serde_json::Value| {
        let mut quantities = vec![
            json!({"id": "conc", "source": {"kind": "endpoint_prediction", "endpoint": "DV"}}),
        ];
        quantities.push(json!({"id": "e", "source": {"kind": "expression", "expression": expr}}));
        if !extra.is_null() {
            quantities.push(extra);
        }
        base(
            json!({"kind": "times", "values": [1.0], "event_side": "after"}),
            json!(quantities),
        )
    };
    // cycle
    let cycle = with(
        json!({"op": "quantity", "id": "f"}),
        json!({"id": "f", "source": {"kind": "expression", "expression": {"op": "quantity", "id": "e"}}}),
    );
    assert!(run(&cycle, None).unwrap_err().to_string().contains("cycle"));
    // unknown id
    let unknown = with(
        json!({"op": "quantity", "id": "nope"}),
        serde_json::Value::Null,
    );
    assert!(run(&unknown, None)
        .unwrap_err()
        .to_string()
        .contains("unknown"));
    // incompatible units: mg/L + L
    let bad_units = with(
        json!({"op": "add", "args": [{"op": "constant", "value": 1.0, "unit": "mg"}, {"op": "constant", "value": 1.0, "unit": "L"}]}),
        serde_json::Value::Null,
    );
    assert!(run(&bad_units, None)
        .unwrap_err()
        .to_string()
        .contains("incompatible"));
    // compatible: conc (mg/L) + 1 ug/L is fine; value arithmetic is on raw values
    let ok = with(
        json!({"op": "multiply", "args": [{"op": "quantity", "id": "conc"}, {"op": "constant", "value": 1000.0}]}),
        serde_json::Value::Null,
    );
    let report = run(&ok, None).unwrap();
    assert!((value(&report, 0, "e") - 1000.0 * conc(1.0, CL, V, KA)).abs() < 1e-6);
    assert!(report.rows[0]
        .values
        .iter()
        .all(|v| v.status == ValueStatus::Ok));
}

#[test]
fn a_request_change_leaves_model_and_event_identity_unchanged() {
    let a = run(
        &base(
            json!({"kind": "times", "values": [1.0], "event_side": "after"}),
            json!([{"id": "conc", "source": {"kind": "endpoint_prediction", "endpoint": "DV"}}]),
        ),
        None,
    )
    .unwrap();
    let b = run(
        &base(
            json!({"kind": "times", "values": [2.0], "event_side": "after"}),
            json!([{"id": "conc", "source": {"kind": "endpoint_prediction", "endpoint": "DV"}}]),
        ),
        None,
    )
    .unwrap();
    assert_eq!(a.model_hash, b.model_hash);
    assert_eq!(a.event_fingerprint, b.event_fingerprint);
    assert_eq!(a.scenario_fingerprint, b.scenario_fingerprint);
    assert_ne!(a.request_hash, b.request_hash);
}

const KERNEL_PAIRS: &[(&str, &str)] = &[
    ("one_compartment_oral", "one_compartment_oral"),
    ("two_compartment_iv_bolus", "two_compartment_iv_bolus"),
    (
        "two_compartment_matrix_exponential",
        "two_compartment_iv_bolus",
    ),
    ("mammillary_two_compartment", "mammillary_two_compartment"),
    (
        "mammillary_three_compartment",
        "mammillary_three_compartment",
    ),
    ("mammillary_k0ka", "mammillary_k0ka"),
    ("mammillary_dual_absorption", "mammillary_dual_absorption"),
    (
        "mammillary_multi_depot_absorption",
        "mammillary_multi_depot_absorption",
    ),
    (
        "one_compartment_iv_bolus_michaelis_menten",
        "one_compartment_iv_bolus_michaelis_menten",
    ),
    (
        "one_compartment_michaelis_menten_multi_dose",
        "one_compartment_michaelis_menten_multi_dose",
    ),
    (
        "one_compartment_zero_order_elimination_multi_dose",
        "one_compartment_zero_order_elimination_multi_dose",
    ),
    ("one_compartment_transit_fixed_n", "transit_multi_dose"),
    (
        "generic_ode_transit_savic_nonlinear",
        "generic_ode_transit_nonlinear",
    ),
    (
        "parent_metabolite_enterohepatic",
        "parent_metabolite_enterohepatic",
    ),
];

fn load_pair(
    model: &str,
    events: &str,
) -> Option<(
    ExecutableModelPlan,
    mantra_data::SegmentedPopulation,
    String,
    String,
)> {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../fixtures/");
    let package = load_model_package(&std::fs::read(format!("{root}{model}.model.json")).ok()?)
        .ok()?
        .package;
    let hash = package.semantic_hash().unwrap();
    let plan = package.compile().ok()?;
    let document = mantra_data::load_event_document(
        &std::fs::read(format!("{root}{events}.events.json")).ok()?,
    )
    .ok()?
    .document;
    let fingerprint = mantra_data::semantic_fingerprint(&document).unwrap();
    Some((
        plan,
        compile_event_document(&document).unwrap(),
        hash,
        fingerprint,
    ))
}

/// Between-event reads on every executable kernel: observation rows must reproduce the ordinary
/// prediction path, and probing never changes a later read.
#[test]
fn every_kernel_reproduces_ordinary_predictions_at_observation_rows() {
    let mut unsupported = Vec::new();
    for (model, events) in KERNEL_PAIRS {
        let (plan, population, model_hash, event_fingerprint) =
            load_pair(model, events).unwrap_or_else(|| panic!("fixture pair {model}/{events}"));
        let endpoint = plan.endpoints[0].id.0.clone();
        let request = base(
            json!({"kind": "events", "selector": {"record_classes": ["observed"]}, "record_side": "after"}),
            json!([{"id": "y", "source": {"kind": "endpoint_prediction", "endpoint": endpoint}}]),
        );
        let inputs = OutputTraceInputs {
            model_hash,
            event_fingerprint,
            solver: GenericOdeSolverPolicy::default(),
            threads: 1,
            evaluation: None,
        };
        let report = match compute_output_traces(&plan, &population, &request, &inputs) {
            Ok(report) => report,
            Err(error) => {
                unsupported.push(format!("{model}: {error}"));
                continue;
            }
        };
        assert_eq!(report.failed_subjects, 0, "{model}: {:?}", report.failures);
        let eta = vec![0.0; plan.eta_dimension()];
        for subject in &population.subjects {
            let predictions = mantra_engine::simulate_subject_predictions(
                &plan,
                subject,
                &eta,
                GenericOdeSolverPolicy::default(),
            )
            .unwrap();
            for row in report
                .rows
                .iter()
                .filter(|r| r.subject == subject.subject.0)
            {
                let expected = predictions
                    .iter()
                    .find(|p| Some(p.source_row) == row.source_row)
                    .unwrap_or_else(|| {
                        panic!("{model}: no prediction for row {:?}", row.source_row)
                    });
                let got = row.values[0].value.expect("value");
                assert!(
                    (got - expected.prediction).abs() <= 1e-9 * expected.prediction.abs().max(1.0),
                    "{model} t={}: {got} vs {}",
                    row.time,
                    expected.prediction
                );
            }
        }
    }
    assert!(
        unsupported.is_empty(),
        "unsupported kernel/model pairs: {unsupported:#?}"
    );
}

fn run_on(
    model_path: &str,
    events: serde_json::Value,
    request: &OutputTraceRequest,
) -> mantra_types::Result<OutputTraceReport> {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../");
    let package =
        load_model_package(&std::fs::read(std::path::Path::new(root).join(model_path)).unwrap())
            .unwrap()
            .package;
    let model_hash = package.semantic_hash().unwrap();
    let plan = package.compile().unwrap();
    let document = mantra_data::load_event_document(&serde_json::to_vec(&events).unwrap())
        .unwrap()
        .document;
    let event_fingerprint = mantra_data::semantic_fingerprint(&document).unwrap();
    let population = compile_event_document(&document).unwrap();
    let plan =
        mantra_engine::covariates::bind_series_backed_covariates(plan, &population.declarations)
            .unwrap();
    compute_output_traces(
        &plan,
        &population,
        request,
        &OutputTraceInputs {
            model_hash,
            event_fingerprint,
            solver: GenericOdeSolverPolicy::default(),
            threads: 1,
            evaluation: None,
        },
    )
}

fn iv_record(time: f64, order: i64, row: usize, rest: serde_json::Value) -> serde_json::Value {
    let mut record = json!({"subject": "s", "time": time, "order": order, "source_row": row});
    for (k, v) in rest.as_object().unwrap() {
        record[k] = v.clone();
    }
    record
}

#[test]
fn reset_then_dose_at_one_timestamp_is_resolved_by_record_and_by_boundary() {
    let events = json!({
        "schema_version": "mantra.events/v1alpha5",
        "records": [
            iv_record(0.0, 0, 0, json!({"kind": "dose", "administration": "iv", "amount": 100.0})),
            iv_record(2.0, 0, 1, json!({"kind": "reset"})),
            iv_record(2.0, 1, 2, json!({"kind": "dose", "administration": "iv", "amount": 50.0})),
            iv_record(3.0, 0, 3, json!({"kind": "observation", "value": 1.0})),
        ]
    });
    let quantity = json!([{"id": "a", "source": {"kind": "state", "compartment": "Central"}}]);
    let path = "fixtures/two_compartment_iv_bolus.model.json";
    let at = |schedule: serde_json::Value| {
        let r = base(schedule, quantity.clone());
        run_on(path, events.clone(), &r).unwrap()
    };
    // Boundary as a whole: before = state carried in, after = reset then 50 mg dose.
    let before = at(json!({"kind": "times", "values": [2.0], "event_side": "before"}));
    let after = at(json!({"kind": "times", "values": [2.0], "event_side": "after"}));
    assert!(value(&before, 0, "a") > 1.0);
    assert!((value(&after, 0, "a") - 50.0).abs() < 1e-6);
    // Record-relative: right after the reset record, before the dose record, nothing is left;
    // right after the dose record the dose is in.
    let classes = |class: &str, side: &str| {
        at(json!({"kind": "events", "selector": {"record_classes": [class]}, "record_side": side}))
    };
    assert!(value(&classes("reset", "after"), 0, "a").abs() < 1e-9);
    assert!(value(&classes("dose", "before"), 1, "a").abs() < 1e-9);
    assert!((value(&classes("dose", "after"), 1, "a") - 50.0).abs() < 1e-6);
    // The first dose row is at t=0.
    assert!(value(&classes("dose", "before"), 0, "a").abs() < 1e-9);
    assert!((value(&classes("dose", "after"), 0, "a") - 100.0).abs() < 1e-6);
}

#[test]
fn infusion_state_is_continuous_and_tracks_the_running_rate() {
    let events = json!({
        "schema_version": "mantra.events/v1alpha5",
        "records": [
            iv_record(0.0, 0, 0, json!({"kind": "dose", "administration": "iv", "amount": 12.0, "rate": 3.0, "duration": 4.0})),
            iv_record(6.0, 0, 1, json!({"kind": "observation", "value": 1.0})),
        ]
    });
    let request = base(
        json!({"kind": "times", "values": [0.0, 0.5, 4.0, 5.0], "event_side": "after"}),
        json!([{"id": "a", "source": {"kind": "state", "compartment": "Central"}}]),
    );
    let report = run_on(
        "fixtures/two_compartment_iv_bolus.model.json",
        events,
        &request,
    )
    .unwrap();
    // Independent bound: during the infusion the central amount cannot exceed the dose delivered
    // so far (rate * t), and after it stops the total in the system is below the full dose.
    assert!(value(&report, 0, "a").abs() < 1e-12);
    assert!(value(&report, 1, "a") > 0.0 && value(&report, 1, "a") < 3.0 * 0.5);
    assert!(value(&report, 2, "a") < 12.0);
    assert!(value(&report, 3, "a") < value(&report, 2, "a"));
}

#[test]
fn state_reading_event_scoped_parameters_are_evaluated_at_each_row() {
    // F_i = 1 / (1 + (central / V_i) / C50), LAG_i = LAG0 + LAGC * central / V_i, with
    // V = 20, C50 = 2, LAG0 = 0.5, LAGC = 1.5 at the typical individual.
    let request = base(
        json!({"kind": "events", "selector": {"record_classes": ["dose", "observation"]}, "record_side": "before"}),
        json!([
            {"id": "central", "source": {"kind": "state", "compartment": "central"}},
            {"id": "F", "source": {"kind": "individual_parameter", "parameter": "F_i"}},
            {"id": "lag", "source": {"kind": "individual_parameter", "parameter": "LAG_i"}},
        ]),
    );
    let events: serde_json::Value = serde_json::from_slice(
        &std::fs::read(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../validation/state_dependent_dosing/fixtures/iv_state_dependent_dose.events.json"
        ))
        .unwrap(),
    )
    .unwrap();
    let report = run_on(
        "validation/state_dependent_dosing/fixtures/iv_state_dependent_dose.model.json",
        events,
        &request,
    )
    .unwrap();
    assert_eq!(report.failed_subjects, 0);
    let mut distinct = std::collections::BTreeSet::new();
    for (i, _) in report.rows.iter().enumerate() {
        let c = value(&report, i, "central") / V;
        assert!(
            (value(&report, i, "F") - 1.0 / (1.0 + c / 2.0)).abs() < 1e-9,
            "row {i}"
        );
        assert!(
            (value(&report, i, "lag") - (0.5 + 1.5 * c)).abs() < 1e-9,
            "row {i}"
        );
        distinct.insert(value(&report, i, "F").to_bits());
    }
    assert!(
        distinct.len() > 3,
        "event-scoped values must not be carried forward"
    );
}

#[test]
fn a_multi_endpoint_request_never_reads_another_endpoints_prediction() {
    let root = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../validation/multi_endpoint/fixtures/"
    );
    let package = load_model_package(
        &std::fs::read(format!("{root}parent_metabolite_two_endpoint.model.json")).unwrap(),
    )
    .unwrap()
    .package;
    let plan = package.compile().unwrap();
    assert!(plan.endpoints.len() >= 2);
    let ids: Vec<String> = plan.endpoints.iter().map(|e| e.id.0.clone()).collect();
    let document = mantra_data::load_event_document(
        &std::fs::read(format!(
            "{root}parent_metabolite_two_endpoint.population.events.json"
        ))
        .unwrap(),
    )
    .unwrap()
    .document;
    let population = compile_event_document(&document).unwrap();
    let request = base(
        json!({"kind": "times", "values": [2.0, 6.0], "event_side": "after"}),
        json!(ids
            .iter()
            .map(|id| json!({"id": id, "source": {"kind": "endpoint_prediction", "endpoint": id}}))
            .collect::<Vec<_>>()),
    );
    let report = compute_output_traces(
        &plan,
        &population,
        &request,
        &OutputTraceInputs {
            model_hash: package.semantic_hash().unwrap(),
            event_fingerprint: mantra_data::semantic_fingerprint(&document).unwrap(),
            solver: GenericOdeSolverPolicy::default(),
            threads: 1,
            evaluation: None,
        },
    )
    .unwrap();
    assert_eq!(report.failed_subjects, 0);
    // Each endpoint matches the ordinary prediction of a record observed on that endpoint.
    let eta = vec![0.0; plan.eta_dimension()];
    for subject in &population.subjects {
        for (k, id) in ids.iter().enumerate() {
            let probe = compute_output_traces(
                &plan,
                &population,
                &base(
                    json!({"kind": "events", "selector": {"record_classes": ["observation"], "endpoints": [id]}, "record_side": "after"}),
                    json!([{"id": "y", "source": {"kind": "endpoint_prediction", "endpoint": id}}]),
                ),
                &OutputTraceInputs {
                    model_hash: String::new(),
                    event_fingerprint: String::new(),
                    solver: GenericOdeSolverPolicy::default(),
                    threads: 1,
                    evaluation: None,
                },
            )
            .unwrap();
            let predictions = mantra_engine::simulate_subject_predictions(
                &plan,
                subject,
                &eta,
                GenericOdeSolverPolicy::default(),
            )
            .unwrap();
            for row in probe.rows.iter().filter(|r| r.subject == subject.subject.0) {
                let expected = predictions
                    .iter()
                    .find(|p| Some(p.source_row) == row.source_row)
                    .unwrap();
                assert_eq!(expected.endpoint, k);
                let got = row.values[0].value.unwrap();
                assert!(
                    (got - expected.prediction).abs() <= 1e-9 * expected.prediction.abs().max(1.0)
                );
            }
        }
    }
    // The two endpoints are genuinely different readouts at the same time.
    assert_ne!(value(&report, 0, &ids[0]), value(&report, 0, &ids[1]));
}

#[test]
fn series_covariate_changes_are_resolved_before_and_after_a_shared_timestamp() {
    // CL_i = CL (WT/70)^0.75 exp(eta); WT steps 50 -> 80 kg at t = 6, where an observation with
    // a later explicit order shares the timestamp.
    let events = json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "series": [{"id": "WT", "value": {"type": "numeric", "unit": "kg", "lower": 1.0, "upper": 400.0},
                    "missingness": {"policy": "forbidden"}}],
        "records": [
            iv_record(0.0, 0, 0, json!({"kind": "series_event", "series": "WT", "value": 50.0})),
            iv_record(0.0, 1, 1, json!({"kind": "dose", "administration": "iv", "amount": 100.0})),
            iv_record(6.0, 0, 2, json!({"kind": "series_event", "series": "WT", "value": 80.0})),
            iv_record(6.0, 1, 3, json!({"kind": "observation", "value": 1.0})),
        ]
    });
    let cl = |wt: f64| CL * math::powf(wt / 70.0_f64, 0.75);
    let quantity = json!([
        {"id": "cl", "source": {"kind": "individual_parameter", "parameter": "CL_i"}},
        {"id": "conc", "source": {"kind": "endpoint_prediction", "endpoint": "DV"}}]);
    let path =
        "validation/covariates_time_varying/fixtures/oracle_one_compartment_linear.model.json";
    let at = |schedule: serde_json::Value| {
        run_on(path, events.clone(), &base(schedule, quantity.clone())).unwrap()
    };
    let before = at(json!({"kind": "times", "values": [6.0], "event_side": "before"}));
    let after = at(json!({"kind": "times", "values": [6.0], "event_side": "after"}));
    assert!((value(&before, 0, "cl") - cl(50.0)).abs() < 1e-12);
    assert!((value(&after, 0, "cl") - cl(80.0)).abs() < 1e-12);
    // Record-relative: before the WT record sees 50, after it 80; the later observation sees 80
    // even "before" itself, because the series record precedes it in the explicit order.
    let by = |class: &str, side: &str| {
        at(json!({"kind": "events", "selector": {"record_classes": [class]}, "record_side": side}))
    };
    assert!((value(&by("series_event", "before"), 1, "cl") - cl(50.0)).abs() < 1e-12);
    assert!((value(&by("series_event", "after"), 1, "cl") - cl(80.0)).abs() < 1e-12);
    assert!((value(&by("observation", "before"), 0, "cl") - cl(80.0)).abs() < 1e-12);
    // Between the changes the earlier value governs.
    let mid = at(json!({"kind": "times", "values": [3.0], "event_side": "after"}));
    assert!((value(&mid, 0, "cl") - cl(50.0)).abs() < 1e-12);
}

#[test]
fn record_log_likelihood_matches_the_closed_form_normal_density_and_censoring() {
    // combined_normal: variance = SA^2 + (SP f)^2 with SA = 0.05, SP = 0.1.
    let (sa, sp) = (0.05_f64, 0.1_f64);
    let request = base(
        json!({"kind": "events", "selector": {"record_classes": ["observation"]}, "record_side": "after"}),
        json!([
            {"id": "f", "source": {"kind": "endpoint_prediction", "endpoint": "DV"}},
            {"id": "ll", "source": {"kind": "record_log_likelihood", "endpoint": "DV"}}]),
    );
    let report = run(&request, None).unwrap();
    let (_, population, _, _) = fixture();
    let mut checked = 0;
    for subject in &population.subjects {
        for (i, row) in report
            .rows
            .iter()
            .enumerate()
            .filter(|(_, r)| r.subject == subject.subject.0)
        {
            let record = subject
                .events
                .iter()
                .find(|r| Some(r.source_row) == row.source_row)
                .unwrap();
            let f = value(&report, i, "f");
            let variance = sa * sa + (sp * f) * (sp * f);
            if let mantra_data::EventKind::Observation { value: y } = record.event {
                let expected = -0.5 * math::ln(2.0 * std::f64::consts::PI * variance)
                    - 0.5 * (y - f) * (y - f) / variance;
                assert!((value(&report, i, "ll") - expected).abs() < 1e-9, "row {i}");
                checked += 1;
            }
        }
    }
    assert!(checked > 5);
}

#[test]
fn record_log_likelihood_is_rejected_where_the_likelihood_has_no_record_factorization() {
    let request = request(json!({
        "schema_version": "mantra.output-trace-request/v1alpha1",
        "context": {"kind": "typical_for_subject"},
        "schedule": {"kind": "events", "record_side": "after"},
        "row_quantities": [{"id": "ll", "source": {"kind": "record_log_likelihood", "endpoint": "SEIZURES"}}],
    }));
    let package = load_model_package(
        &std::fs::read(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../validation/hidden_markov_likelihoods/fixtures/seizure_chain.model.json"
        ))
        .unwrap(),
    )
    .unwrap()
    .package;
    let plan = package.compile().unwrap();
    let population = mantra_data::SegmentedPopulation {
        subjects: vec![],
        total_records: 0,
        declarations: Default::default(),
    };
    let error = compute_output_traces(
        &plan,
        &population,
        &request,
        &OutputTraceInputs {
            model_hash: String::new(),
            event_fingerprint: String::new(),
            solver: GenericOdeSolverPolicy::default(),
            threads: 1,
            evaluation: None,
        },
    )
    .unwrap_err();
    assert!(error.to_string().contains("hidden-Markov"), "{error}");
}

#[test]
fn transit_absorption_stage_amounts_match_the_erlang_closed_form() {
    // n = 3 stages, KTR = 1.5, doses of 100 mg at 0, 12, 24, ...: each stage holds
    // D e^{-x} x^(j-1)/(j-1)!, x = KTR (t - t_dose), summed over the doses already given.
    let (n, ktr, dose) = (3usize, 1.5_f64, 100.0_f64);
    let times = [0.7, 5.0, 13.0, 30.5];
    let (plan, population, model_hash, event_fingerprint) =
        load_pair("one_compartment_transit_fixed_n", "transit_multi_dose").unwrap();
    let names = plan.kernel.state_read_names();
    assert!(names.contains(&"unabsorbed".to_string()), "{names:?}");
    let mut quantities: Vec<serde_json::Value> = (1..=n)
        .map(|j| json!({"id": format!("s{j}"), "source": {"kind": "state", "compartment": format!("transit_{j}")}}))
        .collect();
    quantities.push(json!({"id": "un", "source": {"kind": "state", "compartment": "unabsorbed"}}));
    quantities
        .push(json!({"id": "central", "source": {"kind": "state", "compartment": "central"}}));
    quantities
        .push(json!({"id": "conc", "source": {"kind": "endpoint_prediction", "endpoint": "DV"}}));
    let request = base(
        json!({"kind": "times", "values": times, "event_side": "after"}),
        json!(quantities),
    );
    let report = compute_output_traces(
        &plan,
        &population,
        &request,
        &OutputTraceInputs {
            model_hash,
            event_fingerprint,
            solver: GenericOdeSolverPolicy::default(),
            threads: 1,
            evaluation: None,
        },
    )
    .unwrap();
    assert_eq!(report.failed_subjects, 0, "{:?}", report.failures);
    for (i, row) in report
        .rows
        .iter()
        .enumerate()
        .filter(|(_, r)| r.subject == "subject-1")
    {
        let t = row.time;
        let mut stage = vec![0.0; n];
        for td in (0..10).map(|k| 12.0 * k as f64).filter(|td| *td <= t) {
            let x = ktr * (t - td);
            let mut term = math::exp(-x);
            for (j, slot) in stage.iter_mut().enumerate() {
                *slot += dose * term;
                term *= x / (j as f64 + 1.0);
            }
        }
        for (j, expected) in stage.iter().enumerate() {
            let got = value(&report, i, &format!("s{}", j + 1));
            assert!(
                (got - expected).abs() < 1e-8 * expected.abs().max(1.0),
                "t={t} stage {}",
                j + 1
            );
        }
        let total: f64 = stage.iter().sum();
        assert!((value(&report, i, "un") - total).abs() < 1e-7, "t={t}");
        assert!((value(&report, i, "central") - value(&report, i, "conc") * 20.0).abs() < 1e-6);
    }
}

#[test]
fn mammillary_absorption_stage_amounts_are_consistent_with_the_prediction() {
    // k0ka absorption (zero-order fraction then first order, with lag), F = 0.8, TLAG = 0.6,
    // one dose of 100 mg at t = 0: nothing has entered any stage or the body before the lag
    // ends; afterwards the unabsorbed sum is the sum of the named stages, is bounded by the
    // delivered amount, decreases, and the central amount is the prediction times V.
    let (plan, population, model_hash, event_fingerprint) =
        load_pair("mammillary_k0ka", "mammillary_k0ka").unwrap();
    let names = plan.kernel.state_read_names();
    let stages: Vec<String> = names
        .iter()
        .filter(|n| !["central", "unabsorbed"].contains(&n.as_str()))
        .cloned()
        .collect();
    assert!(
        !stages.is_empty() && names.contains(&"unabsorbed".to_string()),
        "{names:?}"
    );
    let mut quantities: Vec<serde_json::Value> = stages
        .iter()
        .map(|s| json!({"id": s, "source": {"kind": "state", "compartment": s}}))
        .collect();
    quantities.push(json!({"id": "un", "source": {"kind": "state", "compartment": "unabsorbed"}}));
    quantities
        .push(json!({"id": "central", "source": {"kind": "state", "compartment": "central"}}));
    quantities
        .push(json!({"id": "conc", "source": {"kind": "endpoint_prediction", "endpoint": "DV"}}));
    let times = [0.3, 1.0, 2.0, 4.0, 8.0, 9.9];
    let request = base(
        json!({"kind": "times", "values": times, "event_side": "after"}),
        json!(quantities),
    );
    let report = compute_output_traces(
        &plan,
        &population,
        &request,
        &OutputTraceInputs {
            model_hash,
            event_fingerprint,
            solver: GenericOdeSolverPolicy::default(),
            threads: 1,
            evaluation: None,
        },
    )
    .unwrap();
    assert_eq!(report.failed_subjects, 0, "{:?}", report.failures);
    let first = report.rows[0].subject.clone();
    let mut last_un = f64::INFINITY;
    for (i, row) in report
        .rows
        .iter()
        .enumerate()
        .filter(|(_, r)| r.subject == first)
    {
        let sum: f64 = stages.iter().map(|s| value(&report, i, s)).sum();
        let un = value(&report, i, "un");
        assert!(
            (sum - un).abs() < 1e-9 * un.abs().max(1.0),
            "t={}",
            row.time
        );
        assert!(un <= 0.8 * 100.0 + 1e-9);
        assert!(
            un <= last_un + 1e-9,
            "unabsorbed must decrease after the lag"
        );
        if row.time > 0.6 {
            last_un = un;
        }
        let v = 12.0;
        assert!((value(&report, i, "central") - value(&report, i, "conc") * v).abs() < 1e-7);
        if row.time < 0.6 {
            assert!(un.abs() < 1e-12 && value(&report, i, "central").abs() < 1e-12);
        }
    }
}

#[test]
fn marker_and_categorical_series_are_read_as_of_each_row_and_side() {
    // Marker: CL_i = 4 (1 + 0.4 ADA); ADA is 0 until its first occurrence at t = 6 (the marker
    // record is ordered before the observation sharing that timestamp).
    let marker_events = json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "series": [{"id": "ADA", "value": {"type": "marker"}, "missingness": {"policy": "forbidden"}}],
        "records": [
            iv_record(0.0, 0, 0, json!({"kind": "dose", "administration": "iv", "amount": 100.0})),
            iv_record(6.0, 0, 1, json!({"kind": "series_event", "series": "ADA"})),
            iv_record(6.0, 1, 2, json!({"kind": "observation", "value": 1.0})),
        ]
    });
    let cl_row =
        json!([{"id": "cl", "source": {"kind": "individual_parameter", "parameter": "CL_i"}}]);
    let typical = |path: &str, events: &serde_json::Value, schedule: serde_json::Value| {
        run_on(path, events.clone(), &base(schedule, cl_row.clone())).unwrap()
    };
    let marker = "validation/categorical_covariates/fixtures/truth_marker.model.json";
    let time = |side: &str, t: f64| json!({"kind": "times", "values": [t], "event_side": side});
    assert!(
        (value(
            &typical(marker, &marker_events, time("after", 3.0)),
            0,
            "cl"
        ) - 4.0)
            .abs()
            < 1e-12
    );
    assert!(
        (value(
            &typical(marker, &marker_events, time("before", 6.0)),
            0,
            "cl"
        ) - 4.0)
            .abs()
            < 1e-12
    );
    assert!(
        (value(
            &typical(marker, &marker_events, time("after", 6.0)),
            0,
            "cl"
        ) - 5.6)
            .abs()
            < 1e-12
    );
    let by_record = |side: &str| {
        typical(
            marker,
            &marker_events,
            json!({"kind": "events", "selector": {"record_classes": ["series_event"]}, "record_side": side}),
        )
    };
    assert!((value(&by_record("before"), 0, "cl") - 4.0).abs() < 1e-12);
    assert!((value(&by_record("after"), 0, "cl") - 5.6).abs() < 1e-12);

    // Categorical: FORM A -> B at t = 6; CL_i = 4 * (1 if A else 1.35).
    let form_events = json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "series": [{"id": "FORM", "value": {"type": "categorical", "levels": ["A", "B"]},
                    "missingness": {"policy": "forbidden"}}],
        "records": [
            iv_record(0.0, 0, 0, json!({"kind": "series_event", "series": "FORM", "value": "A"})),
            iv_record(0.0, 1, 1, json!({"kind": "dose", "administration": "iv", "amount": 100.0})),
            iv_record(6.0, 0, 2, json!({"kind": "series_event", "series": "FORM", "value": "B"})),
            iv_record(6.0, 1, 3, json!({"kind": "observation", "value": 1.0})),
        ]
    });
    let form = "validation/categorical_covariates/fixtures/truth_form.model.json";
    assert!((value(&typical(form, &form_events, time("after", 3.0)), 0, "cl") - 4.0).abs() < 1e-12);
    assert!(
        (value(&typical(form, &form_events, time("before", 6.0)), 0, "cl") - 4.0).abs() < 1e-12
    );
    assert!((value(&typical(form, &form_events, time("after", 6.0)), 0, "cl") - 5.4).abs() < 1e-12);
}

#[test]
fn reports_are_bitwise_identical_across_thread_counts() {
    let (plan, population, model_hash, event_fingerprint) = fixture();
    assert!(
        population.subjects.len() > 1,
        "needs several subjects to exercise the pool"
    );
    let req = request(json!({
        "schema_version": "mantra.output-trace-request/v1alpha1",
        "context": {"kind": "typical_for_subject"},
        "schedule": {"kind": "union", "schedules": [
            {"kind": "events", "selector": {"record_classes": ["dose", "observation"]}, "record_side": "after"},
            {"kind": "times", "values": [0.25, 0.5, 1.0, 2.5, 7.0], "event_side": "after"}]},
        "row_quantities": [
            {"id": "depot", "source": {"kind": "state", "compartment": "depot"}},
            {"id": "conc", "source": {"kind": "endpoint_prediction", "endpoint": "DV"}},
            {"id": "cl", "source": {"kind": "individual_parameter", "parameter": "CL_i"}}],
    }));
    let at = |threads: usize| {
        let mut report = compute_output_traces(
            &plan,
            &population,
            &req,
            &OutputTraceInputs {
                model_hash: model_hash.clone(),
                event_fingerprint: event_fingerprint.clone(),
                solver: GenericOdeSolverPolicy::default(),
                threads,
                evaluation: None,
            },
        )
        .unwrap();
        assert_eq!(report.provenance.threads, threads);
        report.provenance.threads = 0;
        serde_json::to_string(&report).unwrap()
    };
    let serial = at(1);
    assert!(serial.contains("subject-2"));
    for threads in [2, 4, 8] {
        assert_eq!(serial, at(threads), "threads = {threads}");
    }
}

#[test]
fn smooth_covariates_are_read_continuously_and_the_closed_form_approximation_is_named() {
    // WT is 50 kg at t = 0 and 90 kg at t = 8; linear interpolation in between.
    let events = json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "series": [{"id": "WT", "value": {"type": "numeric", "unit": "kg", "lower": 1.0, "upper": 400.0},
                    "missingness": {"policy": "forbidden"}}],
        "records": [
            iv_record(0.0, 0, 0, json!({"kind": "series_event", "series": "WT", "value": 50.0})),
            iv_record(0.0, 1, 1, json!({"kind": "dose", "administration": "iv", "amount": 100.0})),
            iv_record(2.0, 0, 2, json!({"kind": "observation", "value": 1.0})),
            iv_record(8.0, 0, 3, json!({"kind": "series_event", "series": "WT", "value": 90.0})),
            iv_record(8.0, 1, 4, json!({"kind": "observation", "value": 1.0})),
        ]
    });
    let cl = |t: f64| CL * math::powf((50.0 + 40.0 * t / 8.0) / 70.0_f64, 0.75);
    let quantity = json!([
        {"id": "cl", "source": {"kind": "individual_parameter", "parameter": "CL_i"}},
        {"id": "conc", "source": {"kind": "endpoint_prediction", "endpoint": "DV"}}]);
    let schedule =
        json!({"kind": "times", "values": [0.0, 1.0, 3.0, 5.5, 8.0], "event_side": "after"});
    for (path, closed_form) in [
        ("validation/covariates_time_varying/fixtures/oracle_smooth_one_compartment_linear.model.json", true),
        ("validation/covariates_time_varying/fixtures/oracle_smooth_generic_ode.model.json", false),
    ] {
        let report = run_on(path, events.clone(), &base(schedule.clone(), quantity.clone())).unwrap();
        for (row, t) in [0.0, 1.0, 3.0, 5.5, 8.0].into_iter().enumerate() {
            assert!((value(&report, row, "cl") - cl(t)).abs() < 1e-12, "{path} t = {t}");
        }
        assert_eq!(
            report.provenance.approximations.is_empty(),
            !closed_form,
            "{path}: the approximation is named exactly for the closed-form kernel"
        );
    }
    // generic_ode integrates the continuous coefficient: adding between-event probes leaves the
    // observation-row prediction unchanged.
    let ode = "validation/covariates_time_varying/fixtures/oracle_smooth_generic_ode.model.json";
    let at_obs = run_on(
        ode,
        events.clone(),
        &base(
            json!({"kind": "events", "selector": {"record_classes": ["observation"]}, "record_side": "after"}),
            quantity.clone(),
        ),
    )
    .unwrap();
    let with_probes = run_on(
        ode,
        events,
        &base(
            json!({"kind": "union", "schedules": [
                {"kind": "events", "selector": {"record_classes": ["observation"]}, "record_side": "after"},
                {"kind": "times", "values": [0.7, 4.1, 6.3], "event_side": "after"}]}),
            quantity,
        ),
    )
    .unwrap();
    for i in 0..2 {
        // Extra stops change the adaptive step sequence, so agreement is to solver tolerance.
        let (a, b) = (value(&at_obs, i, "conc"), value(&with_probes, i, "conc"));
        assert!(((a - b) / a).abs() < 1e-5, "{a} vs {b}");
    }
}

/// Independent one-compartment IV-bolus amount: piecewise-constant clearance per dose-opened
/// occasion, state carried across each boundary (no engine code).
fn bolus_amount(
    t: f64,
    dose_times: &[f64],
    cl_by_occasion: &[f64],
    v: f64,
    at_or_after: bool,
) -> f64 {
    let mut amount = 0.0;
    let mut clock = 0.0;
    let mut k = cl_by_occasion[0] / v;
    for (g, &dose_time) in dose_times.iter().enumerate() {
        let boundary_in_force = if at_or_after {
            dose_time <= t
        } else {
            dose_time < t
        };
        if !boundary_in_force {
            break;
        }
        amount *= math::exp(-k * (dose_time - clock));
        amount += DOSE;
        clock = dose_time;
        k = cl_by_occasion[g] / v;
    }
    amount * math::exp(-k * (t - clock))
}

fn iov_events() -> serde_json::Value {
    json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "records": [
            iv_record(0.0, 0, 0, json!({"kind": "dose", "administration": "iv", "amount": 100.0})),
            iv_record(6.0, 0, 1, json!({"kind": "observation", "value": 1.0})),
            iv_record(12.0, 0, 2, json!({"kind": "dose", "administration": "iv", "amount": 100.0})),
            iv_record(18.0, 0, 3, json!({"kind": "observation", "value": 1.0})),
            iv_record(24.0, 0, 4, json!({"kind": "dose", "administration": "iv", "amount": 100.0})),
            iv_record(30.0, 0, 5, json!({"kind": "observation", "value": 1.0})),
        ]
    })
}

#[test]
fn occasion_levels_are_read_under_the_draw_in_force_at_each_row() {
    let (cl0, v0) = (4.3_f64, 44.0_f64);
    let (eta_v, kappa) = (0.1_f64, [0.3_f64, -0.2, 0.05]);
    let v = v0 * math::exp(eta_v);
    let cl: Vec<f64> = kappa.iter().map(|k| cl0 * math::exp(*k)).collect();
    let quantities = json!([
        {"id": "central", "source": {"kind": "state", "compartment": "central"}},
        {"id": "conc", "source": {"kind": "endpoint_prediction", "endpoint": "DV"}},
        {"id": "cl", "source": {"kind": "individual_parameter", "parameter": "CL_i"}},
        {"id": "kappa", "source": {"kind": "random_effect", "effect": "KAPPA_CL", "level": "occasion"}},
        {"id": "eta_v", "source": {"kind": "random_effect", "effect": "ETA_V"}}]);
    let context = json!({"kind": "explicit_latents", "subjects": [{"subject": "s", "values": [
        {"level": "subject", "effect": "ETA_V", "value": eta_v},
        {"level": "occasion", "effect": "KAPPA_CL", "value": kappa[0], "index": 0},
        {"level": "occasion", "effect": "KAPPA_CL", "value": kappa[1], "index": 1},
        {"level": "occasion", "effect": "KAPPA_CL", "value": kappa[2], "index": 2}]}]});
    let times = [
        (3.0, "after", 0usize),
        (12.0, "before", 0),
        (12.0, "after", 1),
        (30.0, "after", 2),
    ];
    let path = "validation/iov_lumped_eta/fixtures/initial_occasion.model.json";
    let doses = [0.0, 12.0, 24.0];
    for (t, side, group) in times {
        let req = request(json!({
            "schema_version": "mantra.output-trace-request/v1alpha1",
            "context": context,
            "schedule": {"kind": "times", "values": [t], "event_side": side},
            "row_quantities": quantities,
        }));
        let report = run_on(path, iov_events(), &req).unwrap();
        let amount = bolus_amount(t, &doses, &cl, v, side == "after");
        assert!(
            (value(&report, 0, "central") - amount).abs() < 1e-10 * amount.max(1.0),
            "t = {t} {side}"
        );
        assert!(
            (value(&report, 0, "conc") - amount / v).abs() < 1e-10,
            "t = {t} {side}"
        );
        assert!(
            (value(&report, 0, "cl") - cl[group]).abs() < 1e-12,
            "t = {t} {side}"
        );
        assert!((value(&report, 0, "kappa") - kappa[group]).abs() < 1e-15);
        assert!((value(&report, 0, "eta_v") - eta_v).abs() < 1e-15);
        assert_eq!(report.rows[0].occasion_group, Some(group), "t = {t} {side}");
    }
    // Typical: every level is exactly zero.
    let typical = run_on(
        path,
        iov_events(),
        &base(
            json!({"kind": "times", "values": [30.0], "event_side": "after"}),
            quantities.clone(),
        ),
    )
    .unwrap();
    let flat = bolus_amount(30.0, &doses, &[cl0; 3], v0, true);
    assert!((value(&typical, 0, "conc") - flat / v0).abs() < 1e-10);
    assert_eq!(value(&typical, 0, "kappa"), 0.0);
    // A value that is read but not supplied is an error, never a silent zero.
    let partial = json!({"kind": "explicit_latents", "subjects": [{"subject": "s", "values": [
        {"level": "subject", "effect": "ETA_V", "value": eta_v},
        {"level": "occasion", "effect": "KAPPA_CL", "value": 0.1, "index": 0}]}]});
    let req = request(json!({
        "schema_version": "mantra.output-trace-request/v1alpha1",
        "context": partial,
        "schedule": {"kind": "times", "values": [30.0], "event_side": "after"},
        "row_quantities": quantities,
    }));
    let report = run_on(path, iov_events(), &req).unwrap();
    assert_eq!(report.failed_subjects, 1);
    assert!(report.failures[0]
        .message
        .contains("no value for occasion effect"));
    // An occasion-level effect named at the wrong level is rejected up front.
    let wrong = request(json!({
        "schema_version": "mantra.output-trace-request/v1alpha1",
        "context": {"kind": "typical_for_subject"},
        "schedule": {"kind": "times", "values": [1.0], "event_side": "after"},
        "row_quantities": [{"id": "x", "source": {"kind": "random_effect", "effect": "KAPPA_CL", "level": "subject"}}],
    }));
    assert!(run_on(path, iov_events(), &wrong).is_err());
}

#[test]
fn lumped_etas_act_only_in_their_own_occasion_group() {
    let (cl0, v0) = (4.3_f64, 44.0_f64);
    let eta = [
        ("ETA_V", 0.1_f64),
        ("ETA_CL_OCC1", 0.3),
        ("ETA_CL_OCC2", -0.2),
        ("ETA_CL_OCC3", 0.05),
    ];
    let v = v0 * math::exp(0.1_f64);
    let cl: Vec<f64> = eta[1..].iter().map(|(_, e)| cl0 * math::exp(*e)).collect();
    let values: Vec<_> = eta
        .iter()
        .map(|(id, e)| json!({"level": "subject", "effect": id, "value": e}))
        .collect();
    let req = request(json!({
        "schema_version": "mantra.output-trace-request/v1alpha1",
        "context": {"kind": "explicit_latents", "subjects": [{"subject": "s", "values": values}]},
        "schedule": {"kind": "times", "values": [3.0, 12.0, 12.0, 30.0], "event_side": "after"},
        "row_quantities": [
            {"id": "conc", "source": {"kind": "endpoint_prediction", "endpoint": "DV"}},
            {"id": "cl", "source": {"kind": "individual_parameter", "parameter": "CL_i"}},
            {"id": "occ1", "source": {"kind": "random_effect", "effect": "ETA_CL_OCC1"}},
            {"id": "occ2", "source": {"kind": "random_effect", "effect": "ETA_CL_OCC2"}}],
    }));
    let report = run_on(
        "validation/iov_lumped_eta/fixtures/initial_iov_lumped.model.json",
        iov_events(),
        &req,
    )
    .unwrap();
    let doses = [0.0, 12.0, 24.0];
    for (row, (t, group)) in [(3.0, 0usize), (12.0, 1), (12.0, 1), (30.0, 2)]
        .into_iter()
        .enumerate()
    {
        let amount = bolus_amount(t, &doses, &cl, v, true);
        assert!(
            (value(&report, row, "conc") - amount / v).abs() < 1e-10,
            "t = {t}"
        );
        assert!(
            (value(&report, row, "cl") - cl[group]).abs() < 1e-12,
            "t = {t}"
        );
        assert_eq!(report.rows[row].occasion_group, Some(group));
        // The masked eta: only the active group's own eta is non-zero.
        assert_eq!(
            value(&report, row, "occ1"),
            if group == 0 { 0.3 } else { 0.0 }
        );
        assert_eq!(
            value(&report, row, "occ2"),
            if group == 1 { -0.2 } else { 0.0 }
        );
    }
}

fn latent(level: &str, effect: &str, value: f64, index: Option<usize>) -> serde_json::Value {
    let mut v = json!({"level": level, "effect": effect, "value": value});
    if let Some(i) = index {
        v["index"] = json!(i);
    }
    v
}

#[test]
fn group_and_period_levels_are_read_with_their_own_identities() {
    // Group + occasion: CL_i = CL exp(ETA_CL + KAPPA_CL[occasion] + KAPPA_SITE).
    let site_events = json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "covariates": [{"id": "SITE", "value": {"type": "categorical", "levels": ["S0", "S1"]},
                        "missingness": {"policy": "forbidden"}}],
        "records": [
            iv_record(0.0, 0, 0, json!({"kind": "covariate_value", "covariate": "SITE", "value": "S0"})),
            iv_record(0.0, 1, 1, json!({"kind": "dose", "administration": "iv", "amount": 100.0})),
            iv_record(6.0, 0, 2, json!({"kind": "observation", "value": 1.0})),
            iv_record(12.0, 0, 3, json!({"kind": "dose", "administration": "iv", "amount": 100.0})),
            iv_record(18.0, 0, 4, json!({"kind": "observation", "value": 1.0})),
        ]
    });
    let (cl0, v0) = (4.0_f64, 20.0_f64);
    // The covariate record precedes the first dose, but a covariate value carries no state action
    // or likelihood term, so it needs no occasion of its own and joins the first one even under
    // `before_first_boundary: own_occasion`; the doses open groups 0 and 1 — the same schedule
    // ordinary execution builds from the same records.
    let (eta, kappa, site) = (0.1_f64, [0.3_f64, -0.2], 0.25_f64);
    let cl: Vec<f64> = kappa
        .iter()
        .map(|k| cl0 * math::exp(eta + k + site))
        .collect();
    let req = request(json!({
        "schema_version": "mantra.output-trace-request/v1alpha1",
        "context": {"kind": "explicit_latents", "subjects": [{"subject": "s", "values": [
            latent("subject", "ETA_CL", eta, None),
            latent("occasion", "KAPPA_CL", kappa[0], Some(0)),
            latent("occasion", "KAPPA_CL", kappa[1], Some(1)),
            latent("group", "KAPPA_SITE", site, None)]}]},
        "schedule": {"kind": "times", "values": [6.0, 18.0], "event_side": "after"},
        "row_quantities": [
            {"id": "conc", "source": {"kind": "endpoint_prediction", "endpoint": "DV"}},
            {"id": "cl", "source": {"kind": "individual_parameter", "parameter": "CL_i"}},
            {"id": "site", "source": {"kind": "random_effect", "effect": "KAPPA_SITE"}}],
    }));
    let report = run_on(
        "fixtures/one_compartment_iv_bolus_group_iov.model.json",
        site_events,
        &req,
    )
    .unwrap();
    for (row, (t, g)) in [(6.0, 0usize), (18.0, 1)].into_iter().enumerate() {
        let amount = bolus_amount(t, &[0.0, 12.0], &cl, v0, true);
        assert!(
            (value(&report, row, "conc") - amount / v0).abs() < 1e-10,
            "t = {t}"
        );
        assert!((value(&report, row, "cl") - cl[g]).abs() < 1e-12);
        assert_eq!(value(&report, row, "site"), site);
        assert_eq!(report.rows[row].occasion_group, Some(g));
    }

    // Period nested in occasion: CL_i = CL exp(ETA_CL + KAPPA_CL[occasion] + KAPPA_PERIOD[period]);
    // every 2nd dose opens an occasion, every dose a period within it.
    let period_events = json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "records": [
            iv_record(0.0, 0, 0, json!({"kind": "dose", "administration": "iv", "amount": 100.0})),
            iv_record(12.0, 0, 1, json!({"kind": "dose", "administration": "iv", "amount": 100.0})),
            iv_record(24.0, 0, 2, json!({"kind": "dose", "administration": "iv", "amount": 100.0})),
            iv_record(36.0, 0, 3, json!({"kind": "dose", "administration": "iv", "amount": 100.0})),
            iv_record(40.0, 0, 4, json!({"kind": "observation", "value": 1.0})),
        ]
    });
    let cl0 = 3.0_f64;
    let (eta, occ, per) = (0.05_f64, [0.2_f64, -0.1], [0.1_f64, -0.3, 0.15, 0.25]);
    // (time, occasion group, global period group) in force just after each dose.
    let rows = [
        (0.0, 0usize, 0usize),
        (12.0, 0, 1),
        (24.0, 1, 2),
        (36.0, 1, 3),
    ];
    let cl_of = |g: usize, pg: usize| cl0 * math::exp(eta + occ[g] + per[pg]);
    let mut values = vec![latent("subject", "ETA_CL", eta, None)];
    for (g, v) in occ.iter().enumerate() {
        values.push(latent("occasion", "KAPPA_CL", *v, Some(g)));
    }
    for (pg, v) in per.iter().enumerate() {
        values.push(latent("period", "KAPPA_PERIOD", *v, Some(pg)));
    }
    let req = request(json!({
        "schema_version": "mantra.output-trace-request/v1alpha1",
        "context": {"kind": "explicit_latents", "subjects": [{"subject": "s", "values": values}]},
        "schedule": {"kind": "times", "values": [0.0, 12.0, 24.0, 36.0], "event_side": "after"},
        "row_quantities": [
            {"id": "cl", "source": {"kind": "individual_parameter", "parameter": "CL_i"}},
            {"id": "per", "source": {"kind": "random_effect", "effect": "KAPPA_PERIOD", "level": "period"}}],
    }));
    let report = run_on(
        "validation/nested_random_effects/fixtures/one_compartment_period_recovery.model.json",
        period_events,
        &req,
    )
    .unwrap();
    for (row, (_, g, pg)) in rows.into_iter().enumerate() {
        assert!(
            (value(&report, row, "cl") - cl_of(g, pg)).abs() < 1e-12,
            "row {row}"
        );
        assert!((value(&report, row, "per") - per[pg]).abs() < 1e-15);
        assert_eq!(report.rows[row].occasion_group, Some(g), "row {row}");
        assert_eq!(report.rows[row].period_group, Some(pg), "row {row}");
    }
}

#[test]
fn generic_ode_occasion_reads_match_the_analytical_occasion_closed_form() {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../");
    let mut model: serde_json::Value = serde_json::from_slice(
        &std::fs::read(format!(
            "{root}validation/iov_lumped_eta/fixtures/initial_occasion.model.json"
        ))
        .unwrap(),
    )
    .unwrap();
    model["scientific_model"]["components"] = json!([{
        "kind": "generic_ode", "id": "PK", "compartments": ["Central"],
        "derivatives": [{"op": "negate", "arg": {"op": "multiply", "args": [
            {"op": "divide", "numerator": {"op": "individual", "id": "CL_i"},
             "denominator": {"op": "individual", "id": "V_i"}},
            {"op": "state", "id": "Central"}]}}],
        "dosing": {"mode": "direct", "dose_compartment": "Central"}}]);
    model["scientific_model"]["endpoints"][0]["prediction"] =
        json!({"compartment": {"id": "Central"}});
    let relative = format!(
        "{}/mantra-occasion-ode-{}.model.json",
        env!("CARGO_TARGET_TMPDIR"),
        std::process::id()
    );
    let scratch = std::path::PathBuf::from(&relative);
    std::fs::write(&scratch, serde_json::to_vec(&model).unwrap()).unwrap();
    let (cl0, v0) = (4.3_f64, 44.0_f64);
    let (eta_v, kappa) = (0.1_f64, [0.3_f64, -0.2, 0.05]);
    let v = v0 * math::exp(eta_v);
    let cl: Vec<f64> = kappa.iter().map(|k| cl0 * math::exp(*k)).collect();
    let _ = cl0;
    let mut values = vec![latent("subject", "ETA_V", eta_v, None)];
    for (g, k) in kappa.iter().enumerate() {
        values.push(latent("occasion", "KAPPA_CL", *k, Some(g)));
    }
    let req = request(json!({
        "schema_version": "mantra.output-trace-request/v1alpha1",
        "context": {"kind": "explicit_latents", "subjects": [{"subject": "s", "values": values}]},
        "schedule": {"kind": "times", "values": [3.0, 12.0, 12.0, 30.0], "event_side": "after"},
        "row_quantities": [
            {"id": "central", "source": {"kind": "state", "compartment": "Central"}},
            {"id": "cl", "source": {"kind": "individual_parameter", "parameter": "CL_i"}}],
    }));
    let report = run_on(&relative, iov_events(), &req);
    let _ = std::fs::remove_file(&scratch);
    let report = report.unwrap();
    for (row, (t, g)) in [(3.0, 0usize), (12.0, 1), (12.0, 1), (30.0, 2)]
        .into_iter()
        .enumerate()
    {
        let amount = bolus_amount(t, &[0.0, 12.0, 24.0], &cl, v, true);
        let got = value(&report, row, "central");
        assert!(
            ((got - amount) / amount).abs() < 1e-5,
            "t = {t}: {got} vs {amount}"
        );
        assert!((value(&report, row, "cl") - cl[g]).abs() < 1e-12);
        assert_eq!(report.rows[row].occasion_group, Some(g));
    }
}

#[test]
fn group_only_models_are_read_with_the_supplied_group_value() {
    // CL_i = CL exp(ETA_CL + KAPPA_SITE), V constant, no occasion block.
    let events = json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "covariates": [{"id": "SITE", "value": {"type": "categorical", "levels": ["S0", "S1"]},
                        "missingness": {"policy": "forbidden"}}],
        "records": [
            iv_record(0.0, 0, 0, json!({"kind": "covariate_value", "covariate": "SITE", "value": "S0"})),
            iv_record(0.0, 1, 1, json!({"kind": "dose", "administration": "iv", "amount": 100.0})),
            iv_record(6.0, 0, 2, json!({"kind": "observation", "value": 1.0})),
        ]
    });
    let (cl0, v0, eta, site) = (4.0_f64, 20.0_f64, 0.1_f64, 0.25_f64);
    let cl = cl0 * math::exp(eta + site);
    let quantities = json!([
        {"id": "conc", "source": {"kind": "endpoint_prediction", "endpoint": "DV"}},
        {"id": "cl", "source": {"kind": "individual_parameter", "parameter": "CL_i"}},
        {"id": "site", "source": {"kind": "random_effect", "effect": "KAPPA_SITE"}}]);
    let req = request(json!({
        "schema_version": "mantra.output-trace-request/v1alpha1",
        "context": {"kind": "explicit_latents", "subjects": [{"subject": "s", "values": [
            latent("subject", "ETA_CL", eta, None), latent("group", "KAPPA_SITE", site, None)]}]},
        "schedule": {"kind": "times", "values": [6.0], "event_side": "after"},
        "row_quantities": quantities,
    }));
    let path = "fixtures/one_compartment_iv_bolus_group_only.model.json";
    let report = run_on(path, events.clone(), &req).unwrap();
    assert!((value(&report, 0, "conc") - DOSE * math::exp(-cl / v0 * 6.0) / v0).abs() < 1e-10);
    assert!((value(&report, 0, "cl") - cl).abs() < 1e-12);
    assert_eq!(value(&report, 0, "site"), site);
    assert_eq!(report.rows[0].occasion_group, None);
    // Typical zeroes the group effect; an unsupplied group value is an error.
    let typical = run_on(
        path,
        events.clone(),
        &base(
            json!({"kind": "times", "values": [6.0], "event_side": "after"}),
            quantities.clone(),
        ),
    )
    .unwrap();
    assert!((value(&typical, 0, "cl") - cl0).abs() < 1e-12);
    let missing = request(json!({
        "schema_version": "mantra.output-trace-request/v1alpha1",
        "context": {"kind": "explicit_latents", "subjects": [{"subject": "s", "values": [
            latent("subject", "ETA_CL", eta, None)]}]},
        "schedule": {"kind": "times", "values": [6.0], "event_side": "after"},
        "row_quantities": quantities,
    }));
    assert_eq!(run_on(path, events, &missing).unwrap().failed_subjects, 1);
}

/// Writes a scratch model under cargo's per-target test directory and returns its path.
fn scratch_model(name: &str, model: &serde_json::Value) -> String {
    // Tests run in parallel threads of one process: the counter keeps two callers that pass the
    // same `name` from overwriting (and deleting) each other's scratch file.
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let path = format!(
        "{}/mantra-trace-{name}-{}-{}.model.json",
        env!("CARGO_TARGET_TMPDIR"),
        std::process::id(),
        NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    );
    std::fs::write(&path, serde_json::to_vec(model).unwrap()).unwrap();
    path
}

fn with_occasion_kappa(
    mut model: serde_json::Value,
    effect: &str,
    variance: f64,
) -> serde_json::Value {
    model["scientific_model"]["random_effects"]
        .as_array_mut()
        .unwrap()
        .push(
            json!({"id": "IOV", "effects": [effect], "covariance": [[variance]],
            "level": {"occasion": {"trigger": {"kind": "dose"}, "sharing": {"mode": "independent"},
                                   "before_first_boundary": "own_occasion"}}}),
        );
    model
}

/// A native kernel under occasion draws is checked against the `generic_ode` model of the same
/// dynamics, whose occasion execution is an independent implementation (an ODE solver, no shared
/// kernel code): same latents, same events, state amounts at each read.
fn assert_kernel_matches_ode(
    native: serde_json::Value,
    ode: serde_json::Value,
    events: serde_json::Value,
    context: serde_json::Value,
    (native_state, ode_state): (&str, &str),
    times: &[f64],
    tolerance: f64,
) {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../");
    let native_path = scratch_model("native", &native);
    let ode_path = scratch_model("ode", &ode);
    let req = |state: &str| {
        request(json!({
            "schema_version": "mantra.output-trace-request/v1alpha1",
            "context": context,
            "schedule": {"kind": "times", "values": times, "event_side": "after"},
            "row_quantities": [{"id": "amount", "source": {"kind": "state", "compartment": state}}],
        }))
    };
    let a = run_on(&native_path, events.clone(), &req(native_state));
    let b = run_on(&ode_path, events, &req(ode_state));
    let _ = std::fs::remove_file(std::path::Path::new(root).join(native_path));
    let _ = std::fs::remove_file(std::path::Path::new(root).join(ode_path));
    let (a, b) = (a.unwrap(), b.unwrap());
    for (row, t) in times.iter().enumerate() {
        let (x, y) = (value(&a, row, "amount"), value(&b, row, "amount"));
        // Relative to the reference, with an absolute floor: an amount that has all but washed out
        // is below the ODE solver's own absolute tolerance.
        assert!(
            ((x - y) / y.max(1e-12)).abs() < tolerance || (x - y).abs() < 1e-7,
            "t = {t}: native {x} vs ode {y}"
        );
        assert_eq!(a.rows[row].occasion_group, b.rows[row].occasion_group);
    }
}

#[test]
fn michaelis_menten_under_occasion_draws_matches_the_generic_ode_model() {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../");
    let native: serde_json::Value = serde_json::from_slice(
        &std::fs::read(format!(
            "{root}fixtures/one_compartment_michaelis_menten_multi_dose.model.json"
        ))
        .unwrap(),
    )
    .unwrap();
    let vmax_with_kappa = json!({"op": "multiply", "args": [{"op": "fixed", "id": "VMAX"},
        {"op": "exp", "arg": {"op": "add", "args": [
            {"op": "random_effect", "id": "ETA_VMAX"}, {"op": "random_effect", "id": "KAPPA_VMAX"}]}}]});
    let mut native = with_occasion_kappa(native, "KAPPA_VMAX", 0.04);
    native["scientific_model"]["individual_parameters"][0]["expression"] = vmax_with_kappa;
    // The same dynamics as a generic_ode model.
    let mut ode = native.clone();
    ode["scientific_model"]["components"] = json!([{
        "kind": "generic_ode", "id": "PK", "compartments": ["Central"],
        "derivatives": [{"op": "negate", "arg": {"op": "divide",
            "numerator": {"op": "multiply", "args": [{"op": "individual", "id": "Vmax_i"}, {"op": "state", "id": "Central"}]},
            "denominator": {"op": "add", "args": [{"op": "individual", "id": "Km_i"}, {"op": "state", "id": "Central"}]}}}],
        "dosing": {"mode": "direct", "dose_compartment": "Central"}}]);
    ode["scientific_model"]["endpoints"][0]["prediction"] =
        json!({"compartment": {"id": "Central"}});
    let events = json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "records": [
            iv_record(0.0, 0, 0, json!({"kind": "dose", "administration": "iv", "amount": 400.0})),
            iv_record(6.0, 0, 1, json!({"kind": "observation", "value": 1.0})),
            iv_record(12.0, 0, 2, json!({"kind": "dose", "administration": "iv", "amount": 400.0})),
            iv_record(24.0, 0, 3, json!({"kind": "dose", "administration": "iv", "amount": 400.0})),
            iv_record(30.0, 0, 4, json!({"kind": "observation", "value": 1.0})),
        ]
    });
    let context = json!({"kind": "explicit_latents", "subjects": [{"subject": "s", "values": [
        latent("subject", "ETA_VMAX", 0.1, None),
        latent("occasion", "KAPPA_VMAX", 0.3, Some(0)),
        latent("occasion", "KAPPA_VMAX", -0.4, Some(1)),
        latent("occasion", "KAPPA_VMAX", 0.2, Some(2))]}]});
    assert_kernel_matches_ode(
        native,
        ode,
        events,
        context,
        ("central", "Central"),
        &[3.0, 11.99, 12.0, 13.0, 20.0, 24.0, 31.0, 40.0],
        1e-5,
    );
}

fn fixture_model(name: &str) -> serde_json::Value {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../");
    serde_json::from_slice(&std::fs::read(format!("{root}fixtures/{name}.model.json")).unwrap())
        .unwrap()
}

/// `base * exp(eta + kappa)` for an individual parameter.
fn exp_eta_kappa(base: &str, eta: &str, kappa: &str) -> serde_json::Value {
    json!({"op": "multiply", "args": [{"op": "fixed", "id": base},
        {"op": "exp", "arg": {"op": "add", "args": [
            {"op": "random_effect", "id": eta}, {"op": "random_effect", "id": kappa}]}}]})
}

fn set_individual(model: &mut serde_json::Value, id: &str, expression: serde_json::Value) {
    for p in model["scientific_model"]["individual_parameters"]
        .as_array_mut()
        .unwrap()
    {
        if p["id"] == id {
            p["expression"] = expression.clone();
        }
    }
}

fn dose_events(amount: f64, observe: f64) -> serde_json::Value {
    json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "records": [
            iv_record(0.0, 0, 0, json!({"kind": "dose", "administration": "iv", "amount": amount})),
            iv_record(observe, 0, 1, json!({"kind": "observation", "value": 1.0})),
            iv_record(12.0, 0, 2, json!({"kind": "dose", "administration": "iv", "amount": amount})),
            iv_record(24.0, 0, 3, json!({"kind": "dose", "administration": "iv", "amount": amount})),
            iv_record(30.0, 0, 4, json!({"kind": "observation", "value": 1.0})),
        ]
    })
}

fn three_occasion_context(
    eta_id: &str,
    kappa_id: &str,
    eta: f64,
    kappas: [f64; 3],
) -> serde_json::Value {
    let mut values = vec![latent("subject", eta_id, eta, None)];
    for (g, k) in kappas.iter().enumerate() {
        values.push(latent("occasion", kappa_id, *k, Some(g)));
    }
    json!({"kind": "explicit_latents", "subjects": [{"subject": "s", "values": values}]})
}

#[test]
fn zero_order_elimination_under_occasion_draws_matches_the_piecewise_closed_form() {
    let mut model = with_occasion_kappa(
        fixture_model("one_compartment_zero_order_elimination_multi_dose"),
        "KAPPA_K0",
        0.04,
    );
    set_individual(
        &mut model,
        "K0_i",
        exp_eta_kappa("K0", "ETA_K0", "KAPPA_K0"),
    );
    let path = scratch_model("zero", &model);
    let (k0, v, eta, kappa) = (20.0_f64, 50.0_f64, 0.1_f64, [0.3_f64, -0.4, 0.2]);
    let rate: Vec<f64> = kappa.iter().map(|k| k0 * math::exp(eta + k)).collect();
    let times = [3.0, 11.0, 12.0, 15.0, 24.0, 26.0, 40.0];
    let req = request(json!({
        "schema_version": "mantra.output-trace-request/v1alpha1",
        "context": three_occasion_context("ETA_K0", "KAPPA_K0", eta, kappa),
        "schedule": {"kind": "times", "values": times, "event_side": "after"},
        "row_quantities": [
            {"id": "central", "source": {"kind": "state", "compartment": "central"}},
            {"id": "conc", "source": {"kind": "endpoint_prediction", "endpoint": "DV"}}],
    }));
    let report = run_on(&path, dose_events(400.0, 6.0), &req);
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../");
    let _ = std::fs::remove_file(std::path::Path::new(root).join(path));
    let report = report.unwrap();
    // Independent closed form: constant elimination rate per dose-opened occasion, floored at zero.
    let amount_at = |t: f64| {
        let (mut a, mut clock, mut g) = (0.0_f64, 0.0_f64, 0usize);
        for (i, td) in [0.0_f64, 12.0, 24.0].iter().enumerate() {
            if *td > t {
                break;
            }
            a = (a - rate[g] * (td - clock)).max(0.0) + 400.0;
            clock = *td;
            g = i;
        }
        (a - rate[g] * (t - clock)).max(0.0)
    };
    for (row, t) in times.iter().enumerate() {
        let want = amount_at(*t);
        assert!(
            (value(&report, row, "central") - want).abs() < 1e-9,
            "t = {t}"
        );
        assert!(
            (value(&report, row, "conc") - want / v).abs() < 1e-9,
            "t = {t}"
        );
    }
}

#[test]
fn matrix_exponential_and_mammillary_under_occasion_draws_match_the_generic_ode_model() {
    // Matrix exponential: CL_i carries the occasion draw.
    let mut native = with_occasion_kappa(
        fixture_model("two_compartment_matrix_exponential"),
        "KAPPA_CL",
        0.04,
    );
    set_individual(
        &mut native,
        "CL_i",
        exp_eta_kappa("CL", "ETA_CL", "KAPPA_CL"),
    );
    let two_compartment_ode = |central: &str,
                               peripheral: &str,
                               k10: serde_json::Value,
                               k12: serde_json::Value,
                               k21: serde_json::Value| {
        json!([{
            "kind": "generic_ode", "id": "PK", "compartments": [central, peripheral],
            "derivatives": [
                {"op": "add", "args": [
                    {"op": "negate", "arg": {"op": "multiply", "args": [
                        {"op": "add", "args": [k10.clone(), k12.clone()]}, {"op": "state", "id": central}]}},
                    {"op": "multiply", "args": [k21.clone(), {"op": "state", "id": peripheral}]}]},
                {"op": "subtract",
                    "left": {"op": "multiply", "args": [k12, {"op": "state", "id": central}]},
                    "right": {"op": "multiply", "args": [k21, {"op": "state", "id": peripheral}]}}],
            "dosing": {"mode": "direct", "dose_compartment": central}}])
    };
    let ind = |id: &str| json!({"op": "individual", "id": id});
    let mut ode = native.clone();
    ode["scientific_model"]["components"] = two_compartment_ode(
        "Central",
        "Peripheral",
        ind("k10_i"),
        ind("k12_i"),
        ind("k21_i"),
    );
    let events = dose_events(400.0, 6.0);
    let context = three_occasion_context("ETA_CL", "KAPPA_CL", 0.1, [0.3, -0.4, 0.2]);
    let times = [3.0, 11.99, 12.0, 13.0, 20.0, 24.0, 31.0, 40.0];
    assert_kernel_matches_ode(
        native,
        ode,
        events.clone(),
        context.clone(),
        ("Central", "Central"),
        &times,
        1e-5,
    );

    // Mammillary (direct IV bolus, two compartments).
    let mut native = with_occasion_kappa(
        fixture_model("mammillary_two_compartment"),
        "KAPPA_CL",
        0.04,
    );
    set_individual(
        &mut native,
        "CL_i",
        exp_eta_kappa("CL", "ETA_CL", "KAPPA_CL"),
    );
    let rate = |num: &str, den: &str| json!({"op": "divide", "numerator": ind(num), "denominator": ind(den)});
    let mut ode = native.clone();
    ode["scientific_model"]["components"] = two_compartment_ode(
        "Central",
        "Peripheral",
        rate("CL_i", "V_i"),
        rate("Q1_i", "V_i"),
        rate("Q1_i", "V2_i"),
    );
    ode["scientific_model"]["endpoints"][0]["prediction"] =
        json!({"compartment": {"id": "Central"}});
    assert_kernel_matches_ode(
        native,
        ode,
        events,
        context,
        ("central", "Central"),
        &times,
        1e-5,
    );
}

#[test]
fn a_transit_without_a_finite_stage_state_stays_an_explicit_rejection_under_occasion_draws() {
    // A transit chain with a fitted continuous shape (a Gamma density) or more stages than the cap
    // has no finite absorption state, so it is refused at compile time, by kernel name.
    let transit = fixture_model("one_compartment_transit_fixed_n");
    for shape in [json!(2.5), json!(17.0)] {
        let mut model = with_occasion_kappa(transit.clone(), "KAPPA_X", 0.04);
        model["scientific_model"]["components"][0]["absorption"]["n"] = shape;
        let error = serde_json::from_value::<mantra_model::ModelPackage>(model)
            .map_err(|e| e.to_string())
            .and_then(|p| p.compile().map(|_| ()).map_err(|e| e.to_string()))
            .unwrap_err();
        assert!(
            error.contains("transit_absorption_linear") && error.contains("integer number"),
            "{error}"
        );
    }
}

/// The transit stage amounts under occasion draws against the explicit stage chain as a
/// `generic_ode` model: `transit_j` is the chain's `j`-th compartment, and the dose in flight at a
/// boundary follows the next occasion's ktr in both.
#[test]
fn transit_stage_amounts_under_occasion_draws_match_the_generic_ode_chain() {
    let mut native = with_occasion_kappa(
        fixture_model("one_compartment_transit_fixed_n"),
        "KAPPA_KTR",
        0.04,
    );
    native["scientific_model"]["random_effects"][0] =
        json!({"id": "IIV", "effects": ["ETA_KTR"], "covariance": [[0.09]]});
    set_individual(&mut native, "CL_i", json!({"op": "fixed", "id": "CL"}));
    set_individual(&mut native, "V_i", json!({"op": "fixed", "id": "V"}));
    set_individual(
        &mut native,
        "KTR_i",
        exp_eta_kappa("KTR", "ETA_KTR", "KAPPA_KTR"),
    );
    let ind = |id: &str| json!({"op": "individual", "id": id});
    let state = |id: &str| json!({"op": "state", "id": id});
    let ktr_times = |e: serde_json::Value| json!({"op": "multiply", "args": [ind("KTR_i"), e]});
    let between = |a: &str, b: &str| json!({"op": "subtract", "left": state(a), "right": state(b)});
    let mut ode = native.clone();
    ode["scientific_model"]["components"] = json!([{
        "kind": "generic_ode", "id": "PK",
        "compartments": ["Gut1", "Gut2", "Gut3", "Central"],
        "derivatives": [
            {"op": "negate", "arg": ktr_times(state("Gut1"))},
            ktr_times(between("Gut1", "Gut2")),
            ktr_times(between("Gut2", "Gut3")),
            {"op": "subtract", "left": ktr_times(state("Gut3")),
                "right": {"op": "multiply", "args": [
                    {"op": "divide", "numerator": ind("CL_i"), "denominator": ind("V_i")},
                    state("Central")]}}],
        "dosing": {"mode": "direct", "dose_compartment": "Gut1"}}]);
    ode["scientific_model"]["endpoints"][0]["prediction"] =
        json!({"compartment": {"id": "Central"}});
    let events = dose_events(400.0, 6.0);
    let context = three_occasion_context("ETA_KTR", "KAPPA_KTR", 0.1, [0.3, -0.4, 0.2]);
    let times = [3.0, 11.99, 12.0, 13.0, 20.0, 24.0, 31.0, 40.0];
    for (native_state, ode_state) in [
        ("transit_1", "Gut1"),
        ("transit_2", "Gut2"),
        ("transit_3", "Gut3"),
    ] {
        assert_kernel_matches_ode(
            native.clone(),
            ode.clone(),
            events.clone(),
            context.clone(),
            (native_state, ode_state),
            &times,
            1e-5,
        );
    }
    // The central amount: the native kernel reads a concentration (V = 20), the chain an amount.
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../");
    let native_path = scratch_model("transit_native", &native);
    let ode_path = scratch_model("transit_ode", &ode);
    let req = |state: &str| {
        request(json!({
            "schema_version": "mantra.output-trace-request/v1alpha1",
            "context": context,
            "schedule": {"kind": "times", "values": times, "event_side": "after"},
            "row_quantities": [{"id": "amount", "source": {"kind": "state", "compartment": state}}],
        }))
    };
    let a = run_on(&native_path, events.clone(), &req("central"));
    let b = run_on(&ode_path, events, &req("Central"));
    let _ = std::fs::remove_file(std::path::Path::new(root).join(native_path));
    let _ = std::fs::remove_file(std::path::Path::new(root).join(ode_path));
    let (a, b) = (a.unwrap(), b.unwrap());
    for (row, t) in times.iter().enumerate() {
        let (x, y) = (value(&a, row, "amount"), value(&b, row, "amount"));
        assert!(
            ((x - y) / y.max(1e-12)).abs() < 1e-5,
            "t = {t}: staged {x} vs ode {y}"
        );
    }
}

#[test]
fn mammillary_depot_dosing_under_a_zero_occasion_draw_equals_the_plain_kernel() {
    // With every occasion draw exactly zero the occasion path must reproduce the ordinary kernel
    // read for read, including the depot state and its zero-order forcing across dose boundaries.
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../");
    let plain = fixture_model("mammillary_dual_absorption");
    let mut occasion = with_occasion_kappa(plain.clone(), "KAPPA_CL", 0.04);
    set_individual(
        &mut occasion,
        "CL_i",
        exp_eta_kappa("CL", "ETA_CL", "KAPPA_CL"),
    );
    let events: serde_json::Value = serde_json::from_slice(
        &std::fs::read(format!(
            "{root}fixtures/mammillary_dual_absorption.events.json"
        ))
        .unwrap(),
    )
    .unwrap();
    let req = base(
        json!({"kind": "union", "schedules": [
            {"kind": "events", "selector": {"record_classes": ["dose", "observation"]}, "record_side": "after"},
            {"kind": "times", "values": [1.0, 3.3, 9.0, 11.0, 15.5], "event_side": "after"}]}),
        json!([
            {"id": "central", "source": {"kind": "state", "compartment": "central"}},
            {"id": "depot", "source": {"kind": "state", "compartment": "depot_1"}},
            {"id": "conc", "source": {"kind": "endpoint_prediction", "endpoint": "DV"}}]),
    );
    let path = scratch_model("depot-occasion", &occasion);
    let with_occasion = run_on(&path, events.clone(), &req);
    let _ = std::fs::remove_file(std::path::Path::new(root).join(path));
    let path = scratch_model("depot-plain", &plain);
    let without = run_on(&path, events, &req);
    let _ = std::fs::remove_file(std::path::Path::new(root).join(path));
    let (a, b) = (with_occasion.unwrap(), without.unwrap());
    assert_eq!(a.rows.len(), b.rows.len());
    assert_eq!(a.failed_subjects, 0);
    for row in 0..a.rows.len() {
        for id in ["central", "depot", "conc"] {
            let (x, y) = (value(&a, row, id), value(&b, row, id));
            assert!(
                (x - y).abs() <= 1e-10 * y.abs().max(1.0),
                "row {row} {id}: {x} vs {y}"
            );
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Opt-in derived sources (issue #100): component flows, residual scale, covariance cells, AUC.
// ---------------------------------------------------------------------------------------------

fn times_request(
    times: &[f64],
    quantities: serde_json::Value,
    context: serde_json::Value,
) -> OutputTraceRequest {
    request(json!({
        "schema_version": "mantra.output-trace-request/v1alpha1",
        "context": context,
        "schedule": {"kind": "times", "values": times, "event_side": "after"},
        "row_quantities": quantities,
    }))
}

fn typical() -> serde_json::Value {
    json!({"kind": "typical_for_subject"})
}

/// `k*A_central`, `Ka*A_depot` and their difference against the Bateman amounts, written here from
/// the textbook solution and never from the production rate laws.
#[test]
fn component_flows_of_the_oral_kernel_match_the_bateman_fluxes() {
    let times = [0.25, 3.0, 12.0, 30.0];
    let request = times_request(
        &times,
        json!([
            {"id": "elim", "source": {"kind": "component_flow",
                "flow": {"flow": "elimination", "from": "central"}}},
            {"id": "absorb", "source": {"kind": "component_flow",
                "flow": {"flow": "transfer", "from": "depot", "to": "central"}}},
            {"id": "net_central", "source": {"kind": "component_flow",
                "flow": {"flow": "net_internal_rate", "compartment": "central"}}},
            {"id": "net_depot", "source": {"kind": "component_flow",
                "flow": {"flow": "net_internal_rate", "compartment": "depot"}}},
        ]),
        typical(),
    );
    let report = run(&request, None).unwrap();
    assert_eq!(report.failed_rows, 0);
    for (i, row) in report.rows.iter().enumerate() {
        let t = row.time;
        let elim = CL * conc(t, CL, V, KA);
        let absorb = KA * DOSE * math::exp(-KA * t);
        assert!((value(&report, i, "elim") - elim).abs() < 1e-8, "t={t}");
        assert!((value(&report, i, "absorb") - absorb).abs() < 1e-8, "t={t}");
        assert!(
            (value(&report, i, "net_central") - (absorb - elim)).abs() < 1e-8,
            "t={t}"
        );
        assert!(
            (value(&report, i, "net_depot") + absorb).abs() < 1e-8,
            "t={t}"
        );
    }
}

/// Across every kernel that declares flows, the net internal rate of each compartment equals the
/// central time difference of the kernel's own state read. The finite difference shares nothing
/// with the flow definitions, so a wrong rate law, a wrong sign or a missed transfer fails it.
#[test]
fn net_internal_rates_are_the_time_derivative_of_the_state_on_every_kernel() {
    let h = 1e-4;
    let mut checked = Vec::new();
    let mut declared_absent = Vec::new();
    let mut state_hidden = Vec::new();
    for (model, events) in KERNEL_PAIRS {
        let (plan, population, model_hash, event_fingerprint) =
            load_pair(model, events).unwrap_or_else(|| panic!("fixture pair {model}/{events}"));
        let names = plan.kernel.compartment_names();
        let mut quantities = Vec::new();
        for name in &names {
            quantities.push(json!({"id": format!("a_{name}"),
                "source": {"kind": "state", "compartment": name}}));
            quantities.push(json!({"id": format!("r_{name}"),
                "source": {"kind": "component_flow",
                    "flow": {"flow": "net_internal_rate", "compartment": name}}}));
        }
        // The net internal rate excludes dose and infusion input, so read between infusions: those
        // fixtures run one from t = 0 to 4 and again from 10 to 14.
        let t = if ["mammillary_three_compartment", "mammillary_dual_absorption"].contains(model) {
            6.3
        } else {
            1.37
        };
        let request = times_request(&[t - h, t, t + h], json!(quantities), typical());
        let inputs = OutputTraceInputs {
            model_hash,
            event_fingerprint,
            solver: GenericOdeSolverPolicy::default(),
            threads: 1,
            evaluation: None,
        };
        let report = match compute_output_traces(&plan, &population, &request, &inputs) {
            Ok(report) => report,
            Err(error) => {
                assert!(
                    error.to_string().contains("dose history"),
                    "{model}: unexpected rejection {error}"
                );
                declared_absent.push(*model);
                continue;
            }
        };
        assert_eq!(report.failed_rows, 0, "{model}");
        // A kernel whose probe read exposes no state (transit-dosed `generic_ode` keeps a dose
        // history) answers a flow as `unavailable`, exactly as it answers the state itself.
        let state_status = format!("{:?}", report.rows[0].values[0].status);
        let flow_status = format!("{:?}", report.rows[0].values[1].status);
        if state_status == "Unavailable" {
            assert_eq!(flow_status, "Unavailable", "{model}");
            state_hidden.push(*model);
            continue;
        }
        let per_subject = 3;
        for subject in 0..report.rows.len() / per_subject {
            let base = subject * per_subject;
            for name in &names {
                let (lo, hi) = (
                    value(&report, base, &format!("a_{name}")),
                    value(&report, base + 2, &format!("a_{name}")),
                );
                let rate = value(&report, base + 1, &format!("r_{name}"));
                let fd = (hi - lo) / (2.0 * h);
                assert!(
                    (rate - fd).abs() < 1e-5 * fd.abs().max(1.0),
                    "{model} subject {subject} `{name}`: rate {rate} vs finite difference {fd}"
                );
            }
        }
        checked.push(*model);
    }
    assert!(
        checked.contains(&"two_compartment_matrix_exponential")
            && checked.contains(&"mammillary_three_compartment")
            && checked.contains(&"one_compartment_michaelis_menten_multi_dose"),
        "{checked:?}"
    );
    assert!(
        !declared_absent.is_empty(),
        "the dose-history rejection is untested"
    );
}

#[test]
fn named_flows_on_nonlinear_kernels_follow_their_rate_laws_under_occasion_draws() {
    // Michaelis-Menten elimination `Vmax A / (Km + A)` under an occasion draw on Vmax.
    let mut model = with_occasion_kappa(
        fixture_model("one_compartment_michaelis_menten_multi_dose"),
        "KAPPA_VMAX",
        0.04,
    );
    model["scientific_model"]["individual_parameters"][0]["expression"] = json!({
        "op": "multiply", "args": [{"op": "fixed", "id": "VMAX"},
            {"op": "exp", "arg": {"op": "add", "args": [
                {"op": "random_effect", "id": "ETA_VMAX"},
                {"op": "random_effect", "id": "KAPPA_VMAX"}]}}]});
    let path = scratch_model("mm_flow", &model);
    let (eta, kappa) = (0.1_f64, [0.3_f64, -0.4, 0.2]);
    let times = [3.0, 13.0, 31.0];
    let req = request(json!({
        "schema_version": "mantra.output-trace-request/v1alpha1",
        "context": three_occasion_context("ETA_VMAX", "KAPPA_VMAX", eta, kappa),
        "schedule": {"kind": "times", "values": times, "event_side": "after"},
        "row_quantities": [
            {"id": "central", "source": {"kind": "state", "compartment": "central"}},
            {"id": "elim", "source": {"kind": "component_flow",
                "flow": {"flow": "elimination", "from": "central"}}}],
    }));
    let report = run_on(&path, dose_events(400.0, 6.0), &req);
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../");
    let _ = std::fs::remove_file(std::path::Path::new(root).join(path));
    let report = report.unwrap();
    let param = |id: &str| {
        model["scientific_model"]["parameters"]
            .as_array()
            .unwrap()
            .iter()
            .find(|p| p["id"] == id)
            .unwrap()["value"]
            .as_f64()
            .unwrap()
    };
    let (vmax, km) = (param("VMAX"), param("KM"));
    for (row, t) in times.iter().enumerate() {
        // Occasion in force: the dose at 0 opens 0, the dose at 12 opens 1, the dose at 24 opens 2.
        let g = usize::from(*t >= 12.0) + usize::from(*t >= 24.0);
        let a = value(&report, row, "central");
        let want = vmax * math::exp(eta + kappa[g]) * a / (km + a);
        assert!(
            (value(&report, row, "elim") - want).abs() < 1e-9 * want.max(1.0),
            "t={t}: {} vs {want}",
            value(&report, row, "elim")
        );
    }
}

#[test]
fn a_generic_ode_component_answers_only_its_net_internal_rate() {
    let request = times_request(
        &[1.0],
        json!([{"id": "e", "source": {"kind": "component_flow",
            "flow": {"flow": "elimination", "from": "Central"}}}]),
        typical(),
    );
    let (plan, population, model_hash, event_fingerprint) = load_pair(
        "one_compartment_iv_bolus_michaelis_menten",
        "one_compartment_iv_bolus_michaelis_menten",
    )
    .unwrap();
    let error = compute_output_traces(
        &plan,
        &population,
        &request,
        &OutputTraceInputs {
            model_hash,
            event_fingerprint,
            solver: GenericOdeSolverPolicy::default(),
            threads: 1,
            evaluation: None,
        },
    )
    .unwrap_err();
    assert!(error.to_string().contains("net_internal_rate"), "{error}");
}

#[test]
fn flow_requests_name_only_what_the_component_declares() {
    for (flow, needle) in [
        (
            json!({"flow": "transfer", "from": "central", "to": "peripheral_9"}),
            "no transfer",
        ),
        (
            json!({"flow": "elimination", "from": "depot"}),
            "no elimination",
        ),
        (
            json!({"flow": "net_internal_rate", "compartment": "liver"}),
            "not a compartment",
        ),
    ] {
        let request = times_request(
            &[1.0],
            json!([{"id": "f", "source": {"kind": "component_flow", "flow": flow}}]),
            typical(),
        );
        let error = run(&request, None).unwrap_err();
        assert!(error.to_string().contains(needle), "{needle}: {error}");
    }
}

#[test]
fn residual_scale_follows_the_combined_error_model_at_each_prediction() {
    let times = [0.5, 4.0, 20.0];
    let request = times_request(
        &times,
        json!([
            {"id": "conc", "source": {"kind": "endpoint_prediction", "endpoint": "DV"}},
            {"id": "var", "source": {"kind": "residual_scale", "endpoint": "DV", "form": "variance"}},
            {"id": "sd", "source": {"kind": "residual_scale", "endpoint": "DV",
                "form": "standard_deviation"}},
        ]),
        typical(),
    );
    let report = run(&request, None).unwrap();
    for (i, row) in report.rows.iter().enumerate() {
        let c = conc(row.time, CL, V, KA);
        let variance = 0.05_f64.powi(2) + (0.1 * c).powi(2);
        assert!(
            (value(&report, i, "var") - variance).abs() < 1e-12,
            "t={}",
            row.time
        );
        assert!(
            (value(&report, i, "sd") - variance.sqrt()).abs() < 1e-12,
            "t={}",
            row.time
        );
    }
}

/// Units follow the form: SD in the endpoint's unit, variance in its square (checked through the
/// dimension test on a declared unit, since the report prints symbols only where they are exact).
#[test]
fn residual_scale_units_follow_the_form() {
    let mut model = fixture_model("one_compartment_oral");
    model["scientific_model"]["endpoints"][0]["unit"] = json!({"symbol": "mg/L"});
    let path = scratch_model("residual_units", &model);
    let ask = |form: &str, unit: &str| {
        request(json!({
            "schema_version": "mantra.output-trace-request/v1alpha1",
            "context": {"kind": "typical_for_subject"},
            "schedule": {"kind": "times", "values": [1.0], "event_side": "after"},
            "row_quantities": [{"id": "s", "unit": unit, "source": {"kind": "residual_scale",
                "endpoint": "DV", "form": form}}],
        }))
    };
    let events = || {
        serde_json::from_slice::<serde_json::Value>(
            &std::fs::read(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../../fixtures/one_compartment_oral.events.json"
            ))
            .unwrap(),
        )
        .unwrap()
    };
    let sd = run_on(&path, events(), &ask("standard_deviation", "mg/L")).unwrap();
    assert_eq!(sd.rows[0].values[0].unit.as_deref(), Some("mg/L"));
    let variance = run_on(&path, events(), &ask("variance", "mg2/L2")).unwrap();
    assert_eq!(variance.rows[0].values[0].unit.as_deref(), Some("mg2/L2"));
    // The wrong dimension for the form is refused.
    assert!(run_on(&path, events(), &ask("variance", "mg/L")).is_err());
    assert!(run_on(&path, events(), &ask("standard_deviation", "mg2/L2")).is_err());
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../");
    let _ = std::fs::remove_file(std::path::Path::new(root).join(path));
}

#[test]
fn residual_scale_is_rejected_without_a_per_record_scale() {
    let request = request(json!({
        "schema_version": "mantra.output-trace-request/v1alpha1",
        "context": {"kind": "typical_for_subject"},
        "schedule": {"kind": "times", "values": [1.0], "event_side": "after"},
        "row_quantities": [{"id": "s", "source": {"kind": "residual_scale",
            "endpoint": "SEIZURES", "form": "standard_deviation"}}],
    }));
    let hidden = load_model_package(
        &std::fs::read(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../validation/hidden_markov_likelihoods/fixtures/seizure_chain.model.json"
        ))
        .unwrap(),
    )
    .unwrap()
    .package;
    let poisson = load_model_package(
        &std::fs::read(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../validation/custom_likelihood/fixtures/one_compartment_poisson.model.json"
        ))
        .unwrap(),
    )
    .unwrap()
    .package;
    let population = mantra_data::SegmentedPopulation {
        subjects: vec![],
        total_records: 0,
        declarations: Default::default(),
    };
    let inputs = OutputTraceInputs {
        model_hash: String::new(),
        event_fingerprint: String::new(),
        solver: GenericOdeSolverPolicy::default(),
        threads: 1,
        evaluation: None,
    };
    let error = compute_output_traces(&hidden.compile().unwrap(), &population, &request, &inputs)
        .unwrap_err();
    assert!(error.to_string().contains("hidden-Markov"), "{error}");
    let plan = poisson.compile().unwrap();
    let endpoint = plan.endpoints[0].id.0.clone();
    let mut custom = request;
    if let Some(q) = custom.row_quantities.first_mut() {
        q.source = mantra_engine::output_trace::RowSource::ResidualScale {
            endpoint: mantra_types::SemanticId(endpoint),
            form: mantra_engine::output_trace::ResidualScaleForm::StandardDeviation,
        };
    }
    let error = compute_output_traces(&plan, &population, &custom, &inputs).unwrap_err();
    assert!(error.to_string().contains("normal-family"), "{error}");
}

#[test]
fn residual_parameters_and_covariance_cells_are_read_in_their_declared_forms() {
    let cell = |row: &str, col: &str, form: &str| json!({"kind": "covariance_cell", "block": "IIV", "row": row, "col": col, "form": form});
    let request = times_request(
        &[1.0],
        json!([
            {"id": "sig_scale", "source": {"kind": "residual_parameter",
                "parameter": "SIGMA_PROP", "form": "scale"}},
            {"id": "sig_var", "source": {"kind": "residual_parameter",
                "parameter": "SIGMA_ADD", "form": "variance"}},
            {"id": "w_cl", "source": cell("ETA_CL", "ETA_CL", "variance")},
            {"id": "sd_cl", "source": cell("ETA_CL", "ETA_CL", "sd")},
            {"id": "cov", "source": cell("ETA_CL", "ETA_V", "variance")},
            {"id": "corr", "source": cell("ETA_CL", "ETA_V", "sd")},
            {"id": "zero", "source": cell("ETA_CL", "ETA_KA", "variance")},
        ]),
        typical(),
    );
    let report = run(&request, None).unwrap();
    // Declared Omega: diag(0.09, 0.09, 0.16) with Cov(CL, V) = 0.01.
    assert_eq!(value(&report, 0, "sig_scale"), 0.1);
    assert!((value(&report, 0, "sig_var") - 0.0025).abs() < 1e-15);
    assert_eq!(value(&report, 0, "w_cl"), 0.09);
    assert!((value(&report, 0, "sd_cl") - 0.3).abs() < 1e-15);
    assert_eq!(value(&report, 0, "cov"), 0.01);
    assert!((value(&report, 0, "corr") - 0.01 / 0.09).abs() < 1e-15);
    assert_eq!(value(&report, 0, "zero"), 0.0);
    for bad in [
        json!({"kind": "covariance_cell", "block": "NOPE", "row": "ETA_CL", "col": "ETA_CL", "form": "variance"}),
        json!({"kind": "covariance_cell", "block": "IIV", "row": "ETA_X", "col": "ETA_CL", "form": "variance"}),
        json!({"kind": "residual_parameter", "parameter": "CL", "form": "scale"}),
    ] {
        let request = times_request(&[1.0], json!([{"id": "q", "source": bad}]), typical());
        assert!(run(&request, None).is_err());
    }
}

/// `AUC(0,t) = D ka / (V (ka - k)) * [(1 - e^{-kt}) / k - (1 - e^{-ka t}) / ka]`, integrated by hand.
#[test]
fn cumulative_integral_reproduces_the_bateman_auc() {
    let times = [0.5, 3.0, 12.0, 30.0];
    let request = times_request(
        &times,
        json!([{"id": "auc", "source": {"kind": "cumulative_integral", "endpoint": "DV"}}]),
        typical(),
    );
    let report = run(&request, None).unwrap();
    assert_eq!(report.failed_rows, 0);
    let k = CL / V;
    for (i, row) in report.rows.iter().enumerate() {
        let t = row.time;
        let want = DOSE * KA / (V * (KA - k))
            * ((1.0 - math::exp(-k * t)) / k - (1.0 - math::exp(-KA * t)) / KA);
        assert!(
            (value(&report, i, "auc") - want).abs() < 1e-6 * want,
            "t={t}: {} vs {want}",
            value(&report, i, "auc")
        );
    }
}

#[test]
fn cumulative_integral_windows_are_explicit_and_read_an_occasion_model() {
    // A row before the window start has no integral; an explicit start moves the window.
    let request = times_request(
        &[1.0, 5.0],
        json!([{"id": "auc", "source": {"kind": "cumulative_integral", "endpoint": "DV", "from": 2.0}}]),
        typical(),
    );
    let report = run(&request, None).unwrap();
    let first = &report.rows[0].values[0];
    assert_eq!(format!("{:?}", first.status), "Unavailable");
    let k = CL / V;
    let part = |t: f64| {
        DOSE * KA / (V * (KA - k))
            * ((1.0 - math::exp(-k * t)) / k - (1.0 - math::exp(-KA * t)) / KA)
    };
    assert!((value(&report, 1, "auc") - (part(5.0) - part(2.0))).abs() < 1e-6);
    // At its typical values an occasion-level model's integral is the plain model's.
    let model = with_occasion_kappa(fixture_model("one_compartment_oral"), "KAPPA_CL", 0.04);
    let path = scratch_model("auc_occasion", &model);
    let req = times_request(
        &[5.0],
        json!([{"id": "auc", "source": {"kind": "cumulative_integral", "endpoint": "DV"}}]),
        typical(),
    );
    // An oral model takes its dose by its own route.
    let mut events = dose_events(DOSE, 6.0);
    for record in events["records"].as_array_mut().unwrap() {
        if record["kind"] == "dose" {
            record["administration"] = json!("extravascular");
        }
    }
    let report = run_on(&path, events, &req);
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../");
    let _ = std::fs::remove_file(std::path::Path::new(root).join(path));
    assert!((value(&report.unwrap(), 0, "auc") - part(5.0)).abs() < 1e-6);
}

#[test]
fn derived_sources_compose_in_expressions_and_are_absent_unless_requested() {
    // `elim / central` is the elimination rate constant `k = CL / V`, at every row.
    let request = times_request(
        &[2.0, 9.0],
        json!([
            {"id": "elim", "source": {"kind": "component_flow",
                "flow": {"flow": "elimination", "from": "central"}}},
            {"id": "central", "source": {"kind": "state", "compartment": "central"}},
            {"id": "k", "source": {"kind": "expression", "expression": {"op": "divide", "args": [
                {"op": "quantity", "id": "elim"}, {"op": "quantity", "id": "central"}]}}},
        ]),
        typical(),
    );
    let report = run(&request, None).unwrap();
    for i in 0..report.rows.len() {
        assert!((value(&report, i, "k") - CL / V).abs() < 1e-12);
    }
    // A request without the new sources reports none of their values.
    let plain = times_request(
        &[2.0],
        json!([{"id": "c", "source": {"kind": "state", "compartment": "central"}}]),
        typical(),
    );
    assert_eq!(run(&plain, None).unwrap().rows[0].values.len(), 1);
}

// ------------------------------------------------------------ sensitivities (issue #65)

/// Closed-form partial derivatives of the Bateman concentration with respect to the *log* of CL,
/// V and Ka, written from the quotient/product rule on `C = f g h` with `f = D Ka / V`,
/// `g = 1 / (Ka - k)`, `h = e^{-k t} - e^{-Ka t}`; no production formula and no differencing.
fn dconc_dlog(t: f64, cl: f64, v: f64, ka: f64) -> [f64; 3] {
    let k = cl / v;
    let (f, g) = (DOSE * ka / v, 1.0 / (ka - k));
    let h = math::exp(-k * t) - math::exp(-ka * t);
    let c = f * g * h;
    let dk = f * (g * g * h - g * t * math::exp(-k * t));
    let dka = DOSE / v * g * h + f * (-g * g * h + g * t * math::exp(-ka * t));
    [cl * dk / v, -c - k * dk, ka * dka]
}

fn sensitivity_inputs() -> (
    ExecutableModelPlan,
    mantra_data::SegmentedPopulation,
    OutputTraceInputs<'static>,
) {
    let (plan, population, model_hash, event_fingerprint) = fixture();
    (
        plan,
        population,
        OutputTraceInputs {
            model_hash,
            event_fingerprint,
            solver: GenericOdeSolverPolicy::default(),
            threads: 1,
            evaluation: None,
        },
    )
}

fn sensitivity_request(
    context: serde_json::Value,
    schedule: serde_json::Value,
) -> OutputTraceRequest {
    request(json!({
        "schema_version": "mantra.output-trace-request/v1alpha1",
        "context": context,
        "schedule": schedule,
    }))
}

fn sensitivities(request: &OutputTraceRequest) -> mantra_types::Result<TraceSensitivityReport> {
    let (plan, population, inputs) = sensitivity_inputs();
    compute_output_trace_sensitivities(&plan, &population, request, &inputs)
}

#[test]
fn off_event_time_sensitivities_match_the_closed_form_log_derivatives() {
    let times = [0.25, 0.75, 3.0, 12.0, 30.0];
    let report = sensitivities(&sensitivity_request(
        json!({"kind": "typical_for_subject"}),
        json!({"kind": "times", "values": times, "event_side": "after"}),
    ))
    .unwrap();
    assert_eq!(
        report
            .fixed_parameters
            .iter()
            .map(|p| p.0.as_str())
            .collect::<Vec<_>>()[..3],
        ["CL", "V", "Ka"]
    );
    assert_eq!(report.failed_rows, 0);
    for (i, row) in report.rows.iter().enumerate() {
        let t = times[i % times.len()];
        assert_eq!(row.time, t);
        assert_eq!(row.status, ValueStatus::Ok);
        let expected = dconc_dlog(t, CL, V, KA);
        assert!(
            (row.value.unwrap() - conc(t, CL, V, KA)).abs() < 1e-9,
            "t={t}"
        );
        for (j, e) in expected.iter().enumerate() {
            let got = row.fixed_log_derivatives[j];
            assert!(
                (got - e).abs() < 1e-7 * e.abs().max(1.0),
                "t={t} parameter {j}: {got} vs {e}"
            );
            // eta enters each individual parameter as theta * exp(eta): at eta = 0 the eta derivative
            // equals the log-parameter derivative.
            assert!(
                (row.eta_derivatives[j] - e).abs() < 1e-7 * e.abs().max(1.0),
                "t={t} eta {j}"
            );
        }
        // The residual parameters never enter the residual-free prediction.
        assert!(row.fixed_log_derivatives[3..].iter().all(|d| *d == 0.0));
    }
}

#[test]
fn explicit_eta_sensitivities_are_taken_at_the_individual_realisation() {
    let (_, population, _) = sensitivity_inputs();
    let eta: [f64; 3] = [0.3, -0.2, 0.1];
    let subjects: Vec<_> = population
        .subjects
        .iter()
        .map(|s| {
            json!({"subject": s.subject.0, "values": [
                {"effect": "ETA_CL", "level": "subject", "value": eta[0]},
                {"effect": "ETA_V", "level": "subject", "value": eta[1]},
                {"effect": "ETA_KA", "level": "subject", "value": eta[2]},
            ]})
        })
        .collect();
    let times = [1.5, 6.0];
    let report = sensitivities(&sensitivity_request(
        json!({"kind": "explicit_latents", "subjects": subjects}),
        json!({"kind": "times", "values": times, "event_side": "after"}),
    ))
    .unwrap();
    let (cl, v, ka) = (
        CL * math::exp(eta[0]),
        V * math::exp(eta[1]),
        KA * math::exp(eta[2]),
    );
    for (i, row) in report.rows.iter().enumerate() {
        let t = times[i % times.len()];
        // Individual values: d/d log theta of C(theta * exp(eta)) is the partial at the individual
        // parameters, and so is d/d eta.
        let expected = dconc_dlog(t, cl, v, ka);
        for (j, e) in expected.iter().enumerate() {
            assert!((row.fixed_log_derivatives[j] - e).abs() < 1e-7 * e.abs().max(1.0));
            assert!((row.eta_derivatives[j] - e).abs() < 1e-7 * e.abs().max(1.0));
        }
    }
    // A wrong implementation that ignored the realisation would equal the typical curve.
    let typical = dconc_dlog(times[0], CL, V, KA);
    assert!((report.rows[0].fixed_log_derivatives[0] - typical[0]).abs() > 1e-3);
}

#[test]
fn a_probe_at_a_bolus_time_reads_the_side_of_the_boundary_it_names() {
    // Two-compartment mammillary with a 100 mg IV bolus at t = 0 (V = 10 L in the fixture): before the
    // dose nothing is in the body; after it C = D / V and so dC/dlnV = -D / V and dC/dlnCL = 0
    // exactly. Reading the wrong side fails both.
    let (plan, population, model_hash, event_fingerprint) =
        load_pair("mammillary_two_compartment", "mammillary_two_compartment").unwrap();
    let inputs = OutputTraceInputs {
        model_hash,
        event_fingerprint,
        solver: GenericOdeSolverPolicy::default(),
        threads: 1,
        evaluation: None,
    };
    let at_zero = |side: &str| {
        let request = sensitivity_request(
            json!({"kind": "typical_for_subject"}),
            json!({"kind": "times", "values": [0.0], "event_side": side}),
        );
        compute_output_trace_sensitivities(&plan, &population, &request, &inputs).unwrap()
    };
    let v1_index = plan
        .fixed_parameter_ids
        .iter()
        .position(|p| p.0 == "V")
        .unwrap();
    let cl_index = plan
        .fixed_parameter_ids
        .iter()
        .position(|p| p.0 == "CL")
        .unwrap();
    let v1 = plan
        .fixed_parameter_values()
        .into_iter()
        .find(|(id, _)| id == "V")
        .unwrap()
        .1;
    let (before, after) = (at_zero("before"), at_zero("after"));
    let (b, a) = (&before.rows[0], &after.rows[0]);
    assert_eq!(b.value.unwrap(), 0.0);
    assert!(b.fixed_log_derivatives.iter().all(|d| *d == 0.0));
    assert!((a.value.unwrap() - 100.0 / v1).abs() < 1e-9);
    assert!((a.fixed_log_derivatives[v1_index] + 100.0 / v1).abs() < 1e-8);
    assert!(a.fixed_log_derivatives[cl_index].abs() < 1e-12);
}

#[test]
fn every_kernel_probe_gradient_equals_the_ordinary_sensitivity_pass_at_observation_rows() {
    let mut checked = 0;
    let mut unsupported = Vec::new();
    for (model, events) in KERNEL_PAIRS {
        let (plan, population, model_hash, event_fingerprint) =
            load_pair(model, events).unwrap_or_else(|| panic!("fixture pair {model}/{events}"));
        let request = sensitivity_request(
            json!({"kind": "typical_for_subject"}),
            json!({"kind": "events", "selector": {"record_classes": ["observed"]}, "record_side": "after"}),
        );
        let inputs = OutputTraceInputs {
            model_hash,
            event_fingerprint,
            solver: GenericOdeSolverPolicy::default(),
            threads: 1,
            evaluation: None,
        };
        let report = match compute_output_trace_sensitivities(&plan, &population, &request, &inputs)
        {
            Ok(report) => report,
            Err(error) => {
                unsupported.push(format!("{model}: {error}"));
                continue;
            }
        };
        assert_eq!(report.failed_subjects, 0, "{model}: {:?}", report.failures);
        let eta = vec![0.0; plan.eta_dimension()];
        for subject in &population.subjects {
            let reference = mantra_engine::simulate_subject_with_sensitivities(
                &plan,
                subject,
                &eta,
                GenericOdeSolverPolicy::default(),
            )
            .unwrap();
            for row in report
                .rows
                .iter()
                .filter(|r| r.subject == subject.subject.0 && r.endpoint == plan.endpoints[0].id)
            {
                let expected = reference
                    .iter()
                    .find(|p| Some(p.prediction.source_row) == row.source_row)
                    .unwrap_or_else(|| {
                        panic!("{model}: no prediction for row {:?}", row.source_row)
                    });
                assert_eq!(
                    row.fixed_log_derivatives.len(),
                    expected.fixed_log_derivatives.len(),
                    "{model}"
                );
                // Both are the same forward pass, differing only in how the stream is chunked
                // (an extra probe splits a run), so agreement is to solver tolerance.
                let pairs = row
                    .fixed_log_derivatives
                    .iter()
                    .zip(&expected.fixed_log_derivatives)
                    .chain(row.eta_derivatives.iter().zip(&expected.eta_derivatives));
                for (got, want) in pairs {
                    assert!(
                        (got - want).abs() <= 1e-5 * want.abs().max(1.0),
                        "{model} t={}: {got} vs {want}",
                        row.time
                    );
                }
                checked += 1;
            }
        }
    }
    assert!(checked > 0);
    assert!(
        unsupported.is_empty(),
        "unsupported kernel/model pairs: {unsupported:#?}"
    );
}

#[test]
fn probe_gradients_match_central_differences_of_probe_values_between_events() {
    // Independent of the dual-number path: central differences of the trace values (the value-only
    // probe path) with respect to each declared parameter, at times that are not events.
    let (plan, population, inputs) = sensitivity_inputs();
    let times = [0.4, 2.2, 9.0];
    let request = sensitivity_request(
        json!({"kind": "typical_for_subject"}),
        json!({"kind": "times", "values": times, "event_side": "after"}),
    );
    let report = compute_output_trace_sensitivities(&plan, &population, &request, &inputs).unwrap();
    let value_request = base(
        json!({"kind": "times", "values": times, "event_side": "after"}),
        json!([{"id": "c", "source": {"kind": "endpoint_prediction", "endpoint": "DV"}}]),
    );
    let h = 1e-5;
    for (j, id) in ["CL", "V", "Ka"].iter().enumerate() {
        let shifted = |sign: f64| {
            let mut package = load_model_package(include_bytes!(
                "../../../fixtures/one_compartment_oral.model.json"
            ))
            .unwrap()
            .package;
            let parameter = package
                .scientific_model
                .parameters
                .iter_mut()
                .find(|p| p.id.0 == *id)
                .unwrap();
            parameter.value *= math::exp(sign * h);
            let plan = package.compile().unwrap();
            compute_output_traces(&plan, &population, &value_request, &inputs).unwrap()
        };
        let (plus, minus) = (shifted(1.0), shifted(-1.0));
        for (i, row) in report.rows.iter().enumerate() {
            let fd = (value(&plus, i, "c") - value(&minus, i, "c")) / (2.0 * h);
            assert!(
                (row.fixed_log_derivatives[j] - fd).abs() < 1e-6 * fd.abs().max(1.0),
                "{id} t={}: {} vs {fd}",
                row.time,
                row.fixed_log_derivatives[j]
            );
        }
    }
}

/// Plan, population and inputs for a fixture path (relative to the repository root) and an event
/// document, after `mutate` has edited the model package (used to shift one parameter).
fn structured_inputs(
    model_path: &str,
    events: &serde_json::Value,
    mutate: impl Fn(&mut mantra_model::ModelPackage),
) -> (
    ExecutableModelPlan,
    mantra_data::SegmentedPopulation,
    OutputTraceInputs<'static>,
) {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../");
    let mut package =
        load_model_package(&std::fs::read(std::path::Path::new(root).join(model_path)).unwrap())
            .unwrap()
            .package;
    mutate(&mut package);
    let model_hash = package.semantic_hash().unwrap();
    let plan = package.compile().unwrap();
    let document = mantra_data::load_event_document(&serde_json::to_vec(events).unwrap())
        .unwrap()
        .document;
    let event_fingerprint = mantra_data::semantic_fingerprint(&document).unwrap();
    let population = compile_event_document(&document).unwrap();
    let plan =
        mantra_engine::covariates::bind_series_backed_covariates(plan, &population.declarations)
            .unwrap();
    (
        plan,
        population,
        OutputTraceInputs {
            model_hash,
            event_fingerprint,
            solver: GenericOdeSolverPolicy::default(),
            threads: 1,
            evaluation: None,
        },
    )
}

/// The probe gradient of a structured (occasion, group or lumped) model against central differences
/// of the value-only trace path, which shares no derivative code with it: every fixed parameter by
/// shifting its model value, every subject-level eta by shifting its explicit latent. `latents`
/// are `(level, effect, index, value)`; non-zero values keep a wrong slot or sign visible.
fn assert_structured_gradient_matches_finite_differences(
    model_path: &str,
    events: &serde_json::Value,
    latents: &[(&str, &str, Option<usize>, f64)],
    times: &[f64],
) {
    assert_structured_gradient_matches_finite_differences_within(
        model_path, events, latents, times, 1e-5, 1e-6,
    );
}

fn assert_structured_gradient_matches_finite_differences_within(
    model_path: &str,
    events: &serde_json::Value,
    latents: &[(&str, &str, Option<usize>, f64)],
    times: &[f64],
    h: f64,
    tolerance: f64,
) {
    let context = |shift: Option<(usize, f64)>| {
        let values: Vec<_> = latents
            .iter()
            .enumerate()
            .map(|(i, (level, effect, index, value))| {
                let shifted = match shift {
                    Some((at, delta)) if at == i => value + delta,
                    _ => *value,
                };
                latent(level, effect, shifted, *index)
            })
            .collect();
        json!({"kind": "explicit_latents", "subjects": [{"subject": "s", "values": values}]})
    };
    let schedule = json!({"kind": "times", "values": times, "event_side": "after"});
    let value_request = |shift| {
        request(json!({
            "schema_version": "mantra.output-trace-request/v1alpha1",
            "context": context(shift),
            "schedule": schedule,
            "row_quantities": [
                {"id": "c", "source": {"kind": "endpoint_prediction", "endpoint": "DV"}}],
        }))
    };
    let values_at = |plan_mutation: &dyn Fn(&mut mantra_model::ModelPackage),
                     shift: Option<(usize, f64)>| {
        let (plan, population, inputs) = structured_inputs(model_path, events, plan_mutation);
        let report =
            compute_output_traces(&plan, &population, &value_request(shift), &inputs).unwrap();
        (0..report.rows.len())
            .map(|i| value(&report, i, "c"))
            .collect::<Vec<_>>()
    };
    let (plan, population, inputs) = structured_inputs(model_path, events, |_| {});
    let sensitivity_request = request(json!({
        "schema_version": "mantra.output-trace-request/v1alpha1",
        "context": context(None),
        "schedule": schedule,
    }));
    let report =
        compute_output_trace_sensitivities(&plan, &population, &sensitivity_request, &inputs)
            .unwrap();
    assert_eq!(
        report.failed_rows,
        0,
        "{:?} {:?}",
        report.failures,
        report.rows.first()
    );
    let baseline = values_at(&|_| {}, None);
    assert_eq!(report.rows.len(), baseline.len());
    for (i, row) in report.rows.iter().enumerate() {
        // An integrated (`generic_ode`) model's two solves carry independent solver error.
        let agreement = if h > 1e-4 { 1e-5 } else { 1e-10 };
        assert!((row.value.unwrap() - baseline[i]).abs() < agreement * baseline[i].abs().max(1.0));
    }
    let mut checked_nonzero = 0;
    for (j, id) in report.fixed_parameters.iter().enumerate() {
        let shift = |sign: f64| {
            let id = id.0.clone();
            values_at(
                &move |package: &mut mantra_model::ModelPackage| {
                    let parameter = package
                        .scientific_model
                        .parameters
                        .iter_mut()
                        .find(|p| p.id.0 == id)
                        .unwrap();
                    parameter.value *= math::exp(sign * h);
                },
                None,
            )
        };
        let (plus, minus) = (shift(1.0), shift(-1.0));
        for (i, row) in report.rows.iter().enumerate() {
            let fd = (plus[i] - minus[i]) / (2.0 * h);
            let got = row.fixed_log_derivatives[j];
            assert!(
                (got - fd).abs() < tolerance * fd.abs().max(1e-3),
                "{} t={}: {got} vs {fd}",
                id.0,
                row.time
            );
            checked_nonzero += usize::from(fd.abs() > 1e-6);
        }
    }
    for (k, eta) in report.eta_ids.iter().enumerate() {
        let at = latents
            .iter()
            .position(|(level, effect, _, _)| *level == "subject" && *effect == eta.0)
            .unwrap_or_else(|| panic!("no explicit latent for {}", eta.0));
        let plus = values_at(&|_| {}, Some((at, h)));
        let minus = values_at(&|_| {}, Some((at, -h)));
        for (i, row) in report.rows.iter().enumerate() {
            let fd = (plus[i] - minus[i]) / (2.0 * h);
            let got = row.eta_derivatives[k];
            assert!(
                (got - fd).abs() < tolerance * fd.abs().max(1e-3),
                "{} t={}: {got} vs {fd}",
                eta.0,
                row.time
            );
            checked_nonzero += usize::from(fd.abs() > 1e-6);
        }
    }
    // Occasion, period and group coordinates, each a self-describing entry of every row.
    let coordinates: Vec<_> = report.rows[0]
        .latent_derivatives
        .iter()
        .map(|d| (d.level, d.effect.0.clone(), d.index))
        .collect();
    for (c, (level, effect, index)) in coordinates.iter().enumerate() {
        let level = serde_json::to_value(level).unwrap();
        let at = latents
            .iter()
            .position(|(l, e, i, _)| {
                level == json!(l) && *e == effect.as_str() && (*i == *index || index.is_none())
            })
            .unwrap_or_else(|| panic!("no explicit latent for {level} {effect} {index:?}"));
        let plus = values_at(&|_| {}, Some((at, h)));
        let minus = values_at(&|_| {}, Some((at, -h)));
        for (i, row) in report.rows.iter().enumerate() {
            let fd = (plus[i] - minus[i]) / (2.0 * h);
            let got = row.latent_derivatives[c].derivative;
            assert!(
                (got - fd).abs() < tolerance * fd.abs().max(1e-3),
                "{level} {effect} {index:?} t={}: {got} vs {fd}",
                row.time
            );
            checked_nonzero += usize::from(fd.abs() > 1e-6);
        }
    }
    assert!(
        checked_nonzero > times.len(),
        "the check must not be vacuous"
    );
}

#[test]
fn iov_lumped_probe_gradients_match_central_differences() {
    // Four subject etas, three occasion groups: each group's eta acts only in its own occasion, and
    // an earlier group's eta reaches a later probe only through the carried-over state.
    assert_structured_gradient_matches_finite_differences(
        "validation/iov_lumped_eta/fixtures/initial_iov_lumped.model.json",
        &iov_events(),
        &[
            ("subject", "ETA_V", None, 0.1),
            ("subject", "ETA_CL_OCC1", None, 0.3),
            ("subject", "ETA_CL_OCC2", None, -0.2),
            ("subject", "ETA_CL_OCC3", None, 0.05),
        ],
        &[3.0, 7.5, 13.1, 20.0, 25.5, 33.0],
    );
}

#[test]
fn occasion_probe_gradients_match_central_differences_and_carry_over() {
    // CL_i = CL exp(KAPPA_CL[occasion]), V_i = V exp(ETA_V): a probe in a later occasion depends on
    // an earlier occasion's kappa only through the amount carried across the dose.
    let model = "validation/iov_lumped_eta/fixtures/initial_occasion.model.json";
    let latents = [
        ("subject", "ETA_V", None, 0.1),
        ("occasion", "KAPPA_CL", Some(0), 0.3),
        ("occasion", "KAPPA_CL", Some(1), -0.2),
        ("occasion", "KAPPA_CL", Some(2), 0.05),
    ];
    assert_structured_gradient_matches_finite_differences(
        model,
        &iov_events(),
        &latents,
        &[3.0, 7.5, 13.1, 20.0, 25.5, 33.0],
    );
    // The report names each coordinate and the draw in force, and an earlier kappa carries over.
    let (plan, population, inputs) = structured_inputs(model, &iov_events(), |_| {});
    let values: Vec<_> = latents
        .iter()
        .map(|(level, effect, index, v)| latent(level, effect, *v, *index))
        .collect();
    let report = compute_output_trace_sensitivities(
        &plan,
        &population,
        &sensitivity_request(
            json!({"kind": "explicit_latents", "subjects": [{"subject": "s", "values": values}]}),
            json!({"kind": "times", "values": [3.0, 13.1], "event_side": "after"}),
        ),
        &inputs,
    )
    .unwrap();
    let (first, second) = (&report.rows[0], &report.rows[1]);
    assert_eq!(
        (first.occasion_group, second.occasion_group),
        (Some(0), Some(1))
    );
    assert_eq!(first.latent_derivatives.len(), 3);
    let kappa = |row: &mantra_engine::output_trace::TraceSensitivityRow, g: usize| {
        row.latent_derivatives
            .iter()
            .find(|d| d.index == Some(g))
            .unwrap()
            .derivative
    };
    assert!(kappa(first, 0).abs() > 1e-4);
    assert_eq!(
        kappa(first, 1),
        0.0,
        "a later occasion cannot affect an earlier read"
    );
    assert!(
        kappa(second, 0).abs() > 1e-4,
        "occasion-1 kappa carries over"
    );
    assert!(kappa(second, 1).abs() > 1e-4);
}

#[test]
fn group_occasion_and_period_probe_gradients_match_central_differences() {
    let doses = |n: usize| -> Vec<serde_json::Value> {
        (0..n)
            .map(|i| {
                iv_record(
                    12.0 * i as f64,
                    0,
                    i,
                    json!({"kind": "dose", "administration": "iv", "amount": 100.0}),
                )
            })
            .collect()
    };
    // Group + occasion: the group effect is one value per subject, so its derivative accumulates
    // every occasion's contribution.
    let site_events = json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "covariates": [{"id": "SITE", "value": {"type": "categorical", "levels": ["S0", "S1"]},
                        "missingness": {"policy": "forbidden"}}],
        "records": [
            iv_record(0.0, 0, 0, json!({"kind": "covariate_value", "covariate": "SITE", "value": "S0"})),
            iv_record(0.0, 1, 1, json!({"kind": "dose", "administration": "iv", "amount": 100.0})),
            iv_record(6.0, 0, 2, json!({"kind": "observation", "value": 1.0})),
            iv_record(12.0, 0, 3, json!({"kind": "dose", "administration": "iv", "amount": 100.0})),
            iv_record(18.0, 0, 4, json!({"kind": "observation", "value": 1.0})),
        ]
    });
    assert_structured_gradient_matches_finite_differences(
        "fixtures/one_compartment_iv_bolus_group_iov.model.json",
        &site_events,
        &[
            ("subject", "ETA_CL", None, 0.1),
            ("occasion", "KAPPA_CL", Some(0), 0.9),
            ("occasion", "KAPPA_CL", Some(1), 0.3),
            ("occasion", "KAPPA_CL", Some(2), -0.2),
            ("group", "KAPPA_SITE", None, 0.25),
        ],
        &[3.0, 8.5, 14.0, 17.0],
    );
    // Period nested in occasion.
    let mut records = doses(4);
    records.push(iv_record(
        40.0,
        0,
        4,
        json!({"kind": "observation", "value": 1.0}),
    ));
    let period_events = json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "records": records,
    });
    assert_structured_gradient_matches_finite_differences(
        "validation/nested_random_effects/fixtures/one_compartment_period_recovery.model.json",
        &period_events,
        &[
            ("subject", "ETA_CL", None, 0.05),
            ("occasion", "KAPPA_CL", Some(0), 0.2),
            ("occasion", "KAPPA_CL", Some(1), -0.1),
            ("period", "KAPPA_PERIOD", Some(0), 0.1),
            ("period", "KAPPA_PERIOD", Some(1), -0.3),
            ("period", "KAPPA_PERIOD", Some(2), 0.15),
            ("period", "KAPPA_PERIOD", Some(3), 0.25),
        ],
        &[5.0, 13.0, 30.0, 39.0],
    );
}

#[test]
fn generic_ode_occasion_probe_gradients_match_central_differences() {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../");
    let mut model: serde_json::Value = serde_json::from_slice(
        &std::fs::read(format!(
            "{root}validation/iov_lumped_eta/fixtures/initial_occasion.model.json"
        ))
        .unwrap(),
    )
    .unwrap();
    model["scientific_model"]["components"] = json!([{
        "kind": "generic_ode", "id": "PK", "compartments": ["Central"],
        "derivatives": [{"op": "negate", "arg": {"op": "multiply", "args": [
            {"op": "divide", "numerator": {"op": "individual", "id": "CL_i"},
             "denominator": {"op": "individual", "id": "V_i"}},
            {"op": "state", "id": "Central"}]}}],
        "dosing": {"mode": "direct", "dose_compartment": "Central"}}]);
    model["scientific_model"]["endpoints"][0]["prediction"] =
        json!({"compartment": {"id": "Central"}});
    let relative = format!(
        "{}/mantra-occasion-ode-sens-{}.model.json",
        env!("CARGO_TARGET_TMPDIR"),
        std::process::id()
    );
    let scratch = std::path::PathBuf::from(&relative);
    std::fs::write(&scratch, serde_json::to_vec(&model).unwrap()).unwrap();
    assert_structured_gradient_matches_finite_differences_within(
        &relative,
        &iov_events(),
        &[
            ("subject", "ETA_V", None, 0.1),
            ("occasion", "KAPPA_CL", Some(0), 0.3),
            ("occasion", "KAPPA_CL", Some(1), -0.2),
            ("occasion", "KAPPA_CL", Some(2), 0.05),
        ],
        &[3.0, 7.5, 13.1, 20.0, 25.5, 33.0],
        1e-3,
        1e-4,
    );
    let _ = std::fs::remove_file(&scratch);
}

type StructuredCase = (
    &'static str,
    serde_json::Value,
    serde_json::Value,
    [(&'static str, &'static str, Option<usize>, f64); 4],
);

#[test]
fn every_native_kernel_probe_gradient_under_occasion_draws_matches_central_differences() {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../");
    let times = [3.0, 11.5, 13.0, 20.0, 27.0, 40.0];
    let three_kappa = |eta: &'static str, kappa: &'static str| {
        [
            ("subject", eta, None, 0.1),
            ("occasion", kappa, Some(0), 0.3),
            ("occasion", kappa, Some(1), -0.4),
            ("occasion", kappa, Some(2), 0.2),
        ]
    };
    let mut cases: Vec<StructuredCase> = Vec::new();
    // Michaelis-Menten (the occasion draw acts on VMAX).
    let mut mm = with_occasion_kappa(
        fixture_model("one_compartment_michaelis_menten_multi_dose"),
        "KAPPA_VMAX",
        0.04,
    );
    set_individual(
        &mut mm,
        "Vmax_i",
        exp_eta_kappa("VMAX", "ETA_VMAX", "KAPPA_VMAX"),
    );
    cases.push((
        "mm",
        mm,
        dose_events(400.0, 6.0),
        three_kappa("ETA_VMAX", "KAPPA_VMAX"),
    ));
    // Matrix exponential and mammillary (the draw acts on CL).
    for name in [
        "two_compartment_matrix_exponential",
        "mammillary_two_compartment",
    ] {
        let mut native = with_occasion_kappa(fixture_model(name), "KAPPA_CL", 0.04);
        set_individual(
            &mut native,
            "CL_i",
            exp_eta_kappa("CL", "ETA_CL", "KAPPA_CL"),
        );
        cases.push((
            name,
            native,
            dose_events(400.0, 6.0),
            three_kappa("ETA_CL", "KAPPA_CL"),
        ));
    }
    for (name, model, events, latents) in cases {
        let path = scratch_model(name, &model);
        assert_structured_gradient_matches_finite_differences(&path, &events, &latents, &times);
        let _ = std::fs::remove_file(std::path::Path::new(root).join(path));
    }
}

#[test]
fn sensitivity_requests_reject_quantities() {
    let with_quantity = base(
        json!({"kind": "times", "values": [1.0], "event_side": "after"}),
        json!([{"id": "c", "source": {"kind": "endpoint_prediction", "endpoint": "DV"}}]),
    );
    let error = sensitivities(&with_quantity).unwrap_err().to_string();
    assert!(
        error.contains("quantities are not differentiated"),
        "{error}"
    );
}

#[test]
fn group_only_probe_gradients_match_central_differences() {
    // CL_i = CL exp(ETA_CL + KAPPA_SITE): the group effect is a coordinate of its own, and at the
    // supplied values it moves the prediction exactly as eta does.
    let events = json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "covariates": [{"id": "SITE", "value": {"type": "categorical", "levels": ["S0", "S1"]},
                        "missingness": {"policy": "forbidden"}}],
        "records": [
            iv_record(0.0, 0, 0, json!({"kind": "covariate_value", "covariate": "SITE", "value": "S0"})),
            iv_record(0.0, 1, 1, json!({"kind": "dose", "administration": "iv", "amount": 100.0})),
            iv_record(6.0, 0, 2, json!({"kind": "observation", "value": 1.0})),
        ]
    });
    assert_structured_gradient_matches_finite_differences(
        "fixtures/one_compartment_iv_bolus_group_only.model.json",
        &events,
        &[
            ("subject", "ETA_CL", None, 0.1),
            ("group", "KAPPA_SITE", None, 0.25),
        ],
        &[0.5, 3.0, 9.0],
    );
}

/// Declared reactions (issue #329): the reversible `A <-> B` flux and the states against the
/// closed form `A(t) = D (KR + KF e^{-(KF+KR) t}) / (KF + KR)`, written here from the textbook
/// solution; the flux equals B's net rate, and `A + B` is the dose throughout.
#[test]
fn a_declared_reaction_flux_matches_the_reversible_closed_form() {
    let times = [0.0, 0.5, 2.0, 7.0];
    let request = times_request(
        &times,
        json!([
            {"id": "A", "source": {"kind": "state", "compartment": "A"}},
            {"id": "B", "source": {"kind": "state", "compartment": "B"}},
            {"id": "flux", "source": {"kind": "component_flow",
                "flow": {"flow": "reaction", "reaction": "conversion"}}},
            {"id": "net_B", "source": {"kind": "component_flow",
                "flow": {"flow": "net_internal_rate", "compartment": "B"}}},
        ]),
        typical(),
    );
    let events = json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "records": [
            iv_record(0.0, 0, 0, json!({"kind": "dose", "administration": "iv", "amount": 10.0})),
            iv_record(8.0, 1, 1, json!({"kind": "observation", "endpoint": "B_CONC", "value": 1.0})),
        ]
    });
    let report = run_on("fixtures/reactions/reversible.model.json", events, &request).unwrap();
    let (kf, kr, dose) = (0.7, 0.3, 10.0);
    for (row, &t) in times.iter().enumerate() {
        let a = dose * (kr + kf * mantra_types::math::exp(-(kf + kr) * t)) / (kf + kr);
        let b = dose - a;
        let tolerance = 1e-6 * dose;
        assert!(
            (value(&report, row, "A") - a).abs() <= tolerance,
            "A at {t}"
        );
        assert!(
            (value(&report, row, "B") - b).abs() <= tolerance,
            "B at {t}"
        );
        assert!(
            (value(&report, row, "flux") - (kf * a - kr * b)).abs() <= tolerance,
            "flux at {t}"
        );
        assert!((value(&report, row, "flux") - value(&report, row, "net_B")).abs() <= 1e-12);
    }
    // A reaction the component does not declare, and a reaction flux on a component with none.
    let unknown = times_request(
        &[1.0],
        json!([{"id": "f", "source": {"kind": "component_flow",
            "flow": {"flow": "reaction", "reaction": "degradation"}}}]),
        typical(),
    );
    let events = json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "records": [iv_record(0.0, 0, 0, json!({"kind": "dose", "administration": "iv", "amount": 10.0}))]
    });
    let error = run_on("fixtures/reactions/reversible.model.json", events, &unknown)
        .unwrap_err()
        .to_string();
    assert!(error.contains("not a declared reaction"), "{error}");
    let (plan, population, model_hash, event_fingerprint) = load_pair(
        "one_compartment_iv_bolus_michaelis_menten",
        "one_compartment_iv_bolus_michaelis_menten",
    )
    .unwrap();
    let error = compute_output_traces(
        &plan,
        &population,
        &unknown,
        &OutputTraceInputs {
            model_hash,
            event_fingerprint,
            solver: GenericOdeSolverPolicy::default(),
            threads: 1,
            evaluation: None,
        },
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("declares no reactions"), "{error}");
}

/// A zero-order elimination runs at `K0` while the compartment holds drug and stops when it is
/// empty: 100 mg at 20 mg/h is gone at 5 h, so the flow is 20 at 2 h and exactly zero at 6 h.
#[test]
fn a_zero_order_elimination_flow_stops_when_the_compartment_is_empty() {
    let events: serde_json::Value = serde_json::from_slice(
        &std::fs::read(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../fixtures/one_compartment_zero_order_elimination_multi_dose.events.json"
        ))
        .unwrap(),
    )
    .unwrap();
    let request = times_request(
        &[2.0, 6.0],
        json!([
            {"id": "amount", "source": {"kind": "state", "compartment": "central"}},
            {"id": "elim", "source": {"kind": "component_flow",
                "flow": {"flow": "elimination", "from": "central"}}}
        ]),
        typical(),
    );
    let report = run_on(
        "fixtures/one_compartment_zero_order_elimination_multi_dose.model.json",
        events,
        &request,
    )
    .unwrap();
    let subject = |row: usize| report.rows[row].subject.clone();
    assert_eq!(subject(0), subject(1));
    assert!((value(&report, 0, "amount") - 60.0).abs() < 1e-9);
    assert_eq!(value(&report, 0, "elim"), 20.0);
    assert_eq!(value(&report, 1, "amount"), 0.0);
    assert_eq!(value(&report, 1, "elim"), 0.0);
}

/// A component with declared reactions answers a reaction by id or a net rate of one of its
/// compartments, never a transfer or elimination inferred from its derivatives.
#[test]
fn a_reaction_component_refuses_inferred_flows_and_unknown_compartments() {
    let events = json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "records": [iv_record(0.0, 0, 0, json!({"kind": "dose", "administration": "iv", "amount": 10.0}))]
    });
    let refused = |flow: serde_json::Value| {
        let request = times_request(
            &[1.0],
            json!([{"id": "f", "source": {"kind": "component_flow", "flow": flow}}]),
            typical(),
        );
        run_on(
            "fixtures/reactions/reversible.model.json",
            events.clone(),
            &request,
        )
        .unwrap_err()
        .to_string()
    };
    let error = refused(json!({"flow": "elimination", "from": "A"}));
    assert!(
        error.contains(
            "a generic_ode component's flows are its declared reactions; ask for `reaction` by \
             id or for `net_internal_rate` (a transfer is never inferred)"
        ),
        "{error}"
    );
    let error = refused(json!({"flow": "net_internal_rate", "compartment": "Z"}));
    assert!(error.contains("not a compartment"), "{error}");
}
