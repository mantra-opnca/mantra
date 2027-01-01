//! Issue #512: derived metrics of models with occasion, period, lumped and group effects.
//!
//! The reference is closed form and uses no code of the engine: a linear one-compartment disposition
//! moves by exponentials between its changes, and an interval's area is the amount eliminated in it
//! over the clearance in force. An occasion boundary that is no dose, an occasion only an
//! observation makes and effects applied to their neighbour's occasion each fail here.

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_engine::derived_metrics::{
    compute_derived_metrics, compute_derived_metrics_with_individual_effects,
    individual_effects_from_level_evaluation, DerivedMetricReport, DerivedMetricRequest,
};
use mantra_engine::group_occasion_population::{
    evaluate_population_group_occasion_aware, GroupOccasionPopulationSettings,
};
use mantra_engine::output_trace::{compute_output_traces, EvaluationArtifact, OutputTraceInputs};
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy, RuntimePolicy,
};
use mantra_types::math;
use serde_json::{json, Value};

const GROUP_IOV: &str =
    include_str!("../../../fixtures/one_compartment_iv_bolus_group_iov.model.json");
const GROUP_IOV_EVENTS: &str =
    include_str!("../../../fixtures/one_compartment_iv_bolus_group_iov.events.json");
const LUMPED: &str = include_str!("../../../fixtures/one_compartment_oral_iov_lumped.model.json");

const CL: f64 = 4.0;
const V: f64 = 20.0;
const KA: f64 = 1.2;
const DOSE: f64 = 100.0;

fn compile(model: &Value) -> ExecutableModelPlan {
    load_model_package(&serde_json::to_vec(model).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn population(events: &Value) -> SegmentedPopulation {
    let document = load_event_document(&serde_json::to_vec(events).unwrap())
        .unwrap()
        .document;
    compile_event_document(&document).unwrap()
}

fn effect(id: &str) -> Value {
    json!({"op": "random_effect", "id": id})
}

/// The intravenous model with an occasion effect on clearance and one on volume, an occasion at
/// every change of a declared series and no group.
fn by_series() -> Value {
    let mut model: Value = serde_json::from_str(GROUP_IOV).unwrap();
    let science = &mut model["scientific_model"];
    let effects = science["random_effects"].as_array_mut().unwrap();
    effects.truncate(2);
    effects[1]["effects"] = json!(["KAPPA_CL", "KAPPA_V"]);
    effects[1]["covariance"] = json!([[0.03, 0.0], [0.0, 0.05]]);
    effects[1]["level"]["occasion"]["trigger"] =
        json!({"kind": "series_change", "series": "period"});
    science["individual_parameters"][0]["expression"]["args"][1]["arg"] =
        json!({"op": "add", "args": [effect("ETA_CL"), effect("KAPPA_CL")]});
    science["individual_parameters"][1]["expression"] = json!({"op": "multiply", "args": [
        {"op": "fixed", "id": "V"}, {"op": "exp", "arg": effect("KAPPA_V")}]});
    model
}

/// One dose, a sample before it, and a second period declared at `t = 10` without a dose. Its
/// effects come into force at the first record a kernel executes: a missing observation at 10, or
/// without one the sample at 12 (`docs/model-ir.md`, "Occasion-level random effects").
fn by_series_events(executed_at_ten: bool) -> Value {
    let record = |time: f64, order: i32, row: usize, rest: Value| {
        let mut record = json!({"subject": "s1", "time": time, "order": order, "source_row": row});
        for (key, value) in rest.as_object().unwrap() {
            record[key] = value.clone();
        }
        record
    };
    let mut events = json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "series": [{"id": "period", "value": {"type": "categorical", "levels": ["1", "2"]},
                    "missingness": {"policy": "forbidden"}}],
        "records": [
            record(0.0, 0, 0, json!({"kind": "observation", "value": 0.0})),
            record(0.0, 1, 1, json!({"kind": "series_event", "series": "period", "value": "1"})),
            record(0.0, 2, 2, json!({"kind": "dose", "administration": "iv", "amount": DOSE})),
            record(4.0, 0, 3, json!({"kind": "observation", "value": 2.0})),
            record(10.0, 0, 4, json!({"kind": "series_event", "series": "period", "value": "2"})),
            record(12.0, 0, 5, json!({"kind": "observation", "value": 1.0})),
        ]
    });
    if executed_at_ten {
        events["records"].as_array_mut().unwrap().insert(
            5,
            record(10.0, 1, 6, json!({"kind": "missing_observation"})),
        );
    }
    events
}

fn request(start: f64, end: f64, metrics: Value, population: Value) -> DerivedMetricRequest {
    serde_json::from_value(json!({
        "schema_version": "mantra.derived-metric-request/v1alpha2",
        "target": {"endpoint": "DV"},
        "trajectory": {"kind": "continuous_prediction", "window": {"start": start, "end": end},
            "event_side": "after", "end_event_side": "before"},
        "metrics": metrics,
        "population": population,
        "numerics": {"absolute_tolerance": 1e-10, "relative_tolerance": 1e-9,
            "maximum_refinements": 40}
    }))
    .unwrap()
}

fn auc() -> Value {
    json!([{"id": "auc", "kind": "integral"}])
}

fn given(latent: Value) -> Value {
    let mut source = json!({"kind": "explicit"});
    for (key, value) in latent.as_object().unwrap() {
        source[key] = value.clone();
    }
    json!({"kind": "individual", "source": source})
}

fn run(
    plan: &ExecutableModelPlan,
    events: &SegmentedPopulation,
    request: &DerivedMetricRequest,
) -> mantra_types::Result<DerivedMetricReport> {
    compute_derived_metrics(plan, events, request, &RuntimePolicy::default(), "hash")
}

fn trace_inputs(evaluation: Option<EvaluationArtifact<'_>>) -> OutputTraceInputs<'_> {
    OutputTraceInputs {
        model_hash: "hash".into(),
        event_fingerprint: "e".into(),
        solver: GenericOdeSolverPolicy::default(),
        threads: 1,
        evaluation,
    }
}

fn close(value: Option<f64>, exact: f64, tolerance: f64) {
    let value = value.unwrap();
    assert!(
        (value - exact).abs() <= tolerance * exact.abs(),
        "{value} against {exact}"
    );
}

#[test]
fn an_occasion_that_starts_without_a_dose_is_a_boundary_of_the_trajectory() {
    let plan = compile(&by_series());
    let (eta, first, second) = (0.1, [0.2, 0.15], [-0.3, -0.8]);
    // The sample before the dose is an occasion of its own, whose effects reach nothing.
    let population_layer = given(json!({"eta": [eta], "occasion": [[0.9, 0.9], first, second]}));
    let clearance = |kappa: [f64; 2]| CL * math::exp(eta + kappa[0]);
    let volume = |kappa: [f64; 2]| V * math::exp(kappa[1]);
    for (executed_at_ten, switch) in [(true, 10.0), (false, 12.0)] {
        let events = population(&by_series_events(executed_at_ten));
        let at_switch = DOSE * math::exp(-clearance(first) / volume(first) * switch);
        let at_end = at_switch * math::exp(-clearance(second) / volume(second) * (30.0 - switch));
        let whole = run(
            &plan,
            &events,
            &request(0.0, 30.0, auc(), population_layer.clone()),
        )
        .unwrap();
        let area = (DOSE - at_switch) / clearance(first) + (at_switch - at_end) / clearance(second);
        close(whole.results[0].metrics[0].value, area, 1e-8);

        // The volume falls at the switch, so the concentration jumps to its maximum there. A
        // search that does not know of the boundary passes the jump inside one segment.
        let peak = run(
            &plan,
            &events,
            &request(
                switch - 3.0,
                30.0,
                json!([{"id": "cmax", "kind": "maximum"},
                    {"id": "tmax", "kind": "time_of_maximum", "tie": "first"}]),
                population_layer.clone(),
            ),
        )
        .unwrap();
        let metric = &peak.results[0].metrics[0];
        close(metric.value, at_switch / volume(second), 1e-12);
        close(peak.results[0].metrics[1].time, switch, 0.0);
        assert_eq!(metric.certificate.discontinuities_considered, vec![switch]);
    }
}

/// A row names the occasion its value was read under, and its parameters are that occasion's: the
/// second occasion is declared at 10 and no record brings its effects in before the sample at 12.
#[test]
fn an_output_row_reads_its_parameters_under_the_effects_of_its_prediction() {
    let plan = compile(&by_series());
    let events = population(&by_series_events(false));
    let (first, second) = ([0.2, 0.15], [-0.3, -0.8]);
    let latent = |occasion: usize, kappa: [f64; 2]| {
        ["KAPPA_CL", "KAPPA_V"]
            .iter()
            .zip(kappa)
            .map(move |(effect, value)| {
                json!({"level": "occasion", "effect": effect, "index": occasion, "value": value})
            })
            .collect::<Vec<_>>()
    };
    let mut values = vec![json!({"level": "subject", "effect": "ETA_CL", "value": 0.0})];
    values.extend(latent(0, [0.9, 0.9]));
    values.extend(latent(1, first));
    values.extend(latent(2, second));
    let request = serde_json::from_value(json!({
        "schema_version": "mantra.output-trace-request/v1alpha1",
        "context": {"kind": "explicit_latents",
            "subjects": [{"subject": "s1", "values": values}]},
        "schedule": {"kind": "times", "values": [9.0, 11.0, 13.0], "event_side": "after"},
        "row_quantities": [
            {"id": "C", "source": {"kind": "endpoint_prediction", "endpoint": "DV"}},
            {"id": "CL", "source": {"kind": "individual_parameter", "parameter": "CL_i"}},
            {"id": "V", "source": {"kind": "individual_parameter", "parameter": "V_i"}}]
    }))
    .unwrap();
    let report = compute_output_traces(&plan, &events, &request, &trace_inputs(None)).unwrap();
    let value = |row: usize, quantity: usize| report.rows[row].values[quantity].value.unwrap();
    for (row, kappa) in [(0, first), (1, first), (2, second)] {
        close(Some(value(row, 1)), CL * math::exp(kappa[0]), 1e-12);
        close(Some(value(row, 2)), V * math::exp(kappa[1]), 1e-12);
    }
    let decay = math::exp(-2.0 * value(1, 1) / value(1, 2));
    close(Some(value(1, 0)), value(0, 0) * decay, 1e-12);
    assert_eq!(report.rows[1].occasion, report.rows[0].occasion);
}

#[test]
fn a_lumped_effect_acts_in_its_own_occasion_alone() {
    let plan = compile(&serde_json::from_str(LUMPED).unwrap());
    let record = |time: f64, order: i32, row: usize, dose: bool| {
        if dose {
            json!({"subject": "s1", "time": time, "order": order, "source_row": row,
                "kind": "dose", "administration": "extravascular", "amount": DOSE})
        } else {
            json!({"subject": "s1", "time": time, "order": order, "source_row": row,
                "kind": "observation", "value": 1.0})
        }
    };
    let events = population(&json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "records": [record(0.0, 0, 0, false), record(0.0, 1, 1, true),
                    record(4.0, 0, 2, false), record(12.0, 0, 3, true)]
    }));
    // The first occasion is the sample before the dose.
    let effects = [0.7, 0.25, -0.4];
    let population = given(json!({"eta": [0.0, 0.0, effects[0], effects[1], effects[2]]}));
    let end = 20.0;
    let report = run(
        &plan,
        &events,
        &request(
            0.0,
            end,
            json!([{"id": "auc", "kind": "integral"},
                   {"id": "auc_inf", "kind": "integral_to_infinity"}]),
            population,
        ),
    )
    .unwrap();
    let (mut depot, mut central, mut area) = (0.0, 0.0, 0.0);
    for (effect, duration) in [(effects[1], 12.0), (effects[2], end - 12.0)] {
        depot += DOSE;
        let clearance = CL * math::exp(effect);
        let k = clearance / V;
        let before = depot + central;
        let (decay, absorbed) = (math::exp(-k * duration), math::exp(-KA * duration));
        central = central * decay + depot * KA / (KA - k) * (decay - absorbed);
        depot *= absorbed;
        area += (before - depot - central) / clearance;
    }
    let metrics = &report.results[0].metrics;
    close(metrics[0].value, area, 1e-8);
    let tail = (depot + central) / (CL * math::exp(effects[2]));
    close(metrics[1].value, area + tail, 1e-8);
}

fn settings() -> GroupOccasionPopulationSettings {
    GroupOccasionPopulationSettings {
        tolerance: 1e-10,
        max_iterations: 500,
        generic_ode_solver: GenericOdeSolverPolicy::default(),
        capture_failures: false,
    }
}

#[test]
fn a_subjects_modes_at_every_level_give_its_own_metrics_and_the_integral_outputs_reads() {
    let plan = compile(&serde_json::from_str(GROUP_IOV).unwrap());
    let events = population(&serde_json::from_str(GROUP_IOV_EVENTS).unwrap());
    let modes = evaluate_population_group_occasion_aware(&plan, &events, &settings(), None, None)
        .and_then(|evaluation| evaluation.modes(&plan))
        .unwrap();
    let artifact = || EvaluationArtifact {
        evaluation: (&modes).into(),
        model_hash: Some("hash".into()),
        event_fingerprint: None,
    };
    let end = 16.0;
    let traces = compute_output_traces(
        &plan,
        &events,
        &serde_json::from_value(json!({
            "schema_version": "mantra.output-trace-request/v1alpha1",
            "context": {"kind": "conditional_modes", "source": "population_evaluation"},
            "schedule": {"kind": "times", "values": [end], "event_side": "before"},
            "row_quantities": [{"id": "AUC", "source":
                {"kind": "cumulative_integral", "endpoint": "DV", "from": 0.0}}]
        }))
        .unwrap(),
        &trace_inputs(Some(artifact())),
    )
    .unwrap();
    for subject in &events.subjects {
        let id = &subject.subject.0;
        let effects = individual_effects_from_level_evaluation(
            &artifact(),
            &plan,
            "hash",
            subject,
            "population_evaluation",
            "sha",
        )
        .unwrap();
        let population = json!({"kind": "individual",
            "source": {"kind": "ebe", "artifact": "modes.json", "subject": id}});
        let report = compute_derived_metrics_with_individual_effects(
            &plan,
            &events,
            &request(0.0, end, auc(), population),
            &RuntimePolicy::default(),
            "hash",
            &effects,
        )
        .unwrap();
        let provenance = report.provenance.individual_effects.as_ref().unwrap();
        assert_eq!(provenance.occasion.len(), 2);
        assert_eq!(provenance.group.len(), 1);
        let clearance = |occasion: usize| {
            CL * math::exp(
                provenance.eta[0] + provenance.occasion[occasion][0] + provenance.group[0],
            )
        };
        let first = DOSE * math::exp(-clearance(0) / V * 12.0);
        let last = (first + DOSE) * math::exp(-clearance(1) / V * (end - 12.0));
        let area = (DOSE - first) / clearance(0) + (first + DOSE - last) / clearance(1);
        assert_eq!(report.results.len(), 1);
        close(report.results[0].metrics[0].value, area, 1e-8);
        let traced = traces.rows.iter().find(|row| row.subject == *id).unwrap();
        close(traced.values[0].value, area, 1e-6);
    }
}

/// Two doses far enough apart that each one's area is the dose over the clearance of its occasion.
fn two_washed_out_doses() -> Value {
    let mut records = Vec::new();
    for (subject, site) in [("a", "S0"), ("b", "S0"), ("c", "S1")] {
        records.push(json!({"subject": subject, "time": 0.0, "source_row": 0,
            "kind": "covariate_value", "covariate": "SITE", "value": site}));
        for (row, time) in [(1, 0.0), (2, 400.0)] {
            records.push(json!({"subject": subject, "time": time, "source_row": row,
                "kind": "dose", "administration": "iv", "amount": DOSE}));
        }
    }
    let mut events: Value = serde_json::from_str(GROUP_IOV_EVENTS).unwrap();
    events["records"] = records.into();
    events
}

#[test]
fn a_population_draws_each_level_as_the_model_states_it() {
    let plan = compile(&serde_json::from_str(GROUP_IOV).unwrap());
    let events = population(&two_washed_out_doses());
    let draws = 1500;
    let mut log_clearance: Vec<Vec<f64>> = Vec::new();
    for start in [0.0, 400.0] {
        let mut request = request(
            start,
            start + 300.0,
            auc(),
            json!({"kind": "population", "draws": draws, "seed": 11}),
        );
        request.numerics.relative_tolerance = 1e-5;
        request.numerics.absolute_tolerance = 1e-5;
        let written = |threads| {
            let policy = RuntimePolicy {
                num_threads: Some(threads),
                ..RuntimePolicy::default()
            };
            let mut report =
                compute_derived_metrics(&plan, &events, &request, &policy, "hash").unwrap();
            report.provenance.threads = 0;
            report
        };
        let report = written(8);
        if start == 0.0 {
            let bytes = serde_json::to_string(&report).unwrap();
            for threads in [1, 2] {
                assert!(bytes == serde_json::to_string(&written(threads)).unwrap());
            }
            let streams = &report.provenance.rng.as_ref().unwrap().level_purposes;
            assert_eq!(streams.len(), 2, "{streams:?}");
        }
        for subject in ["a", "b", "c"] {
            log_clearance.push(
                report
                    .results
                    .iter()
                    .filter(|result| result.subject.0 == subject)
                    .map(|result| math::ln(DOSE / CL / result.metrics[0].value.unwrap()))
                    .collect(),
            );
        }
    }
    let covariance =
        |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(a, b)| a * b).sum::<f64>() / draws as f64;
    let (own, occasion, site) = (0.04, 0.03, 0.09);
    let [a1, b1, c1, a2, b2, _] = &log_clearance[..] else {
        panic!("three subjects and two occasions");
    };
    for (x, y, expected) in [
        (a1, a1, own + occasion + site),
        (a2, a2, own + occasion + site),
        // The same subject's two occasions share its own effect and its site's.
        (a1, a2, own + site),
        // Two members of one site share the site's effect alone, in either occasion.
        (a1, b1, site),
        (a1, b2, site),
        // Members of two sites share nothing.
        (a1, c1, 0.0),
    ] {
        let found = covariance(x, y);
        // Four Monte Carlo standard errors of a covariance of two normal variables.
        let total: f64 = own + occasion + site;
        let error = 4.0 * ((total * total + expected * expected) / draws as f64).sqrt();
        assert!((found - expected).abs() < error, "{found} for {expected}");
    }
}

#[test]
fn typical_is_zero_at_every_level() {
    let plan = compile(&serde_json::from_str(GROUP_IOV).unwrap());
    let events = population(&two_washed_out_doses());
    let report = run(
        &plan,
        &events,
        &request(0.0, 300.0, auc(), json!({"kind": "typical"})),
    )
    .unwrap();
    assert_eq!(report.results.len(), 3);
    for result in &report.results {
        close(result.metrics[0].value, DOSE / CL, 1e-8);
    }
}

#[test]
fn what_a_model_with_levels_cannot_be_asked_is_refused_with_its_reason() {
    let plan = compile(&by_series());
    let events = population(&by_series_events(true));
    let refused =
        |request: &DerivedMetricRequest| run(&plan, &events, request).unwrap_err().to_string();
    // An effect that is not given is never zero.
    let message = refused(&request(0.0, 30.0, auc(), given(json!({"eta": [0.0]}))));
    assert!(message.contains("3 occasion group(s)"), "{message}");
    let message = refused(&request(
        0.0,
        30.0,
        auc(),
        given(
            json!({"eta": [0.0], "occasion": [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]],
                     "group": [0.1]}),
        ),
    ));
    assert!(message.contains("0 group effect(s)"), "{message}");

    let mut periodic = request(0.0, 12.0, auc(), json!({"kind": "typical"}));
    periodic.regimen = Some(mantra_engine::derived_metrics::PeriodicRegimen {
        cycle: vec![serde_json::from_value(json!({"offset": 0.0, "kind": "dose",
            "administration": "iv", "amount": DOSE}))
        .unwrap()],
        period: 12.0,
        burn_in: mantra_engine::derived_metrics::BurnInPolicy::FixedCycles { count: 2 },
    });
    let message = refused(&periodic);
    assert!(message.contains("which occasion"), "{message}");

    // The tail after the window is not one linear system while another occasion can start.
    let tail = run(
        &plan,
        &events,
        &request(
            0.0,
            8.0,
            json!([{"id": "auc", "kind": "integral_to_infinity"}]),
            json!({"kind": "typical"}),
        ),
    )
    .unwrap();
    let metric = &tail.results[0].metrics[0];
    assert!(metric.value.is_none());
    assert!(
        metric.certificate.termination_reason.contains("at 10"),
        "{}",
        metric.certificate.termination_reason
    );
}
