//! What a check reads of a simulation and of the observed design (issue #87): each record's
//! simulated state from its template's limits, the event-time readings, and a simulation that is
//! not of the design, or not a predictive distribution, refused by name.

mod support;

use mantra_engine::PredictionRecordState;
use mantra_model::RuntimePolicy;
use mantra_predictive_check::records::{
    observed_event_time, observed_records, predictive, simulated_event_time, simulated_value,
    simulated_values, with_population_predictions, EventTime, SimulatedValue,
};
use mantra_predictive_check::vpc::{
    Binning, Correction, FailurePolicy, VpcRequest, XVariable, VPC_REQUEST_SCHEMA,
};
use mantra_types::quantile::QuantileType;
use serde_json::json;
use support::{above, below, config, fitted, observed, other, population, simulate};

#[test]
fn a_drawn_value_is_censored_as_its_template_record_is() {
    let model = fitted(support::CONTINUOUS);
    let population = population(support::EVENTS);
    let simulation = simulate(&model.plan, &population, config(2), &model.hash);
    let template = simulation.records[0].clone();
    assert_eq!(template.record_state, PredictionRecordState::Observed);
    let v = template.simulated_observation.unwrap();
    assert_eq!(simulated_value(&template), SimulatedValue::Value(v));
    let mut censored = template.clone();
    censored.record_state = PredictionRecordState::Censored;
    censored.uloq = Some(v - 1.0);
    assert_eq!(simulated_value(&censored), SimulatedValue::CensoredAbove);
    censored.uloq = Some(v + 1.0);
    assert_eq!(simulated_value(&censored), SimulatedValue::Censored);
    censored.uloq = None;
    assert_eq!(simulated_value(&censored), SimulatedValue::Censored);
    // A `time_to_event` draw right-censored at the end of follow-up is placed there, its time,
    // value and limit all that time (issue #387): it carries its own limit.
    censored.time = v;
    censored.uloq = Some(v);
    assert_eq!(simulated_value(&censored), SimulatedValue::CensoredAt(v));
    assert_eq!(
        simulated_event_time(SimulatedValue::CensoredAt(v), None),
        Ok(Some(EventTime::Censored(v)))
    );
    let mut none = template;
    none.simulated_observation = None;
    assert_eq!(simulated_value(&none), SimulatedValue::Absent);
}

#[test]
fn a_simulation_not_of_the_design_or_not_predictive_is_refused_by_name() {
    let model = fitted(support::CONTINUOUS);
    let population = population(support::EVENTS);
    let records = observed_records(&model.plan, &population).unwrap();
    let simulation = simulate(&model.plan, &population, config(2), &model.hash);
    let read = simulated_values(&simulation, &records, "DV").unwrap();
    assert_eq!((read.replicates, read.grid_records), (2, 0));
    // Every record of the design has a value in each replicate, and only those.
    assert_eq!(read.values.len(), records.len());
    assert!(read
        .values
        .values()
        .all(|v| v.len() == 2 && v.iter().all(|s| matches!(s, SimulatedValue::Value(_)))));
    // A record the design lacks.
    let error = simulated_values(&simulation, &records[1..], "DV").unwrap_err();
    assert_eq!(
        error,
        format!(
            "the simulation has a record (subject {}, row {}, endpoint DV) the observed design does not: \
             the simulation is not of these events",
            records[0].subject, records[0].source_row
        )
    );
    // A replicate beyond those declared.
    let mut beyond = simulation.clone();
    beyond.records[0].replicate = 5;
    assert_eq!(
        simulated_values(&beyond, &records, "DV").unwrap_err(),
        "the simulation has a record of replicate 5 but declares 2 replicates"
    );
    // A record missing from a replicate is absent there.
    let mut missing = simulation.clone();
    missing.records.remove(0);
    let read = simulated_values(&missing, &records, "DV").unwrap();
    let first = &read.values[&records[0].key()];
    assert_eq!(first[0], SimulatedValue::Absent);
    // A simulation that failed as a whole.
    let mut failed = simulation.clone();
    failed.simulation_failure = Some("out of memory".into());
    assert_eq!(
        predictive(&failed).unwrap_err(),
        "the simulation failed as a whole: out of memory"
    );
    let mut noiseless = simulation;
    noiseless.provenance.with_residual_noise = false;
    assert!(predictive(&noiseless)
        .unwrap_err()
        .starts_with("the simulation drew no residual noise: a predictive check compares"));
}

#[test]
fn an_observed_record_reads_as_an_event_time_only_where_it_has_one() {
    let event = observed("a", 1, "T", 0.0, 2.5);
    assert_eq!(observed_event_time(&event), Ok(Some(EventTime::Event(2.5))));
    assert_eq!(
        observed_event_time(&above("a", 1, "T", 0.0, 8.0)),
        Ok(Some(EventTime::Censored(8.0)))
    );
    assert_eq!(
        observed_event_time(&other("a", 1, "T", 0.0, PredictionRecordState::Aggregate)),
        Ok(None)
    );
    let mut interval = below("a", 3, "T", 0.0, 2.0);
    interval.uloq = Some(5.0);
    assert_eq!(
        observed_event_time(&interval).unwrap_err(),
        "subject a source row 3: a left- or interval-censored event time has no treatment (only a right-censored one does)"
    );
    assert_eq!(
        simulated_event_time(SimulatedValue::Value(3.0), None),
        Ok(Some(EventTime::Event(3.0)))
    );
    assert_eq!(
        simulated_event_time(SimulatedValue::CensoredAbove, Some(8.0)),
        Ok(Some(EventTime::Censored(8.0)))
    );
    // Censored above a limit the record does not have: another design's simulation.
    assert_eq!(
        simulated_event_time(SimulatedValue::CensoredAbove, None).unwrap_err(),
        "the simulated event time is censored above a limit, and its record declares no upper \
         limit: the simulation is not of the record's events"
    );
    assert_eq!(
        simulated_event_time(SimulatedValue::Censored, None),
        Ok(None)
    );
    assert_eq!(
        simulated_event_time(SimulatedValue::Unfollowed, None),
        Ok(Some(EventTime::Absent))
    );
    assert_eq!(
        simulated_event_time(SimulatedValue::Absent, None),
        Ok(Some(EventTime::Absent))
    );
}

/// The simple model with a second endpoint of its own residual parameter.
fn two_endpoints() -> Vec<u8> {
    let mut model: serde_json::Value = serde_json::from_slice(support::CONTINUOUS).unwrap();
    let sm = &mut model["scientific_model"];
    sm["parameters"].as_array_mut().unwrap().push(json!({
        "id": "SIGMA_2", "value": 0.1, "unit": {"symbol": "mg/L"}, "domain": "nonnegative", "role": "residual"
    }));
    sm["endpoints"].as_array_mut().unwrap().push(json!({
        "id": "DV2", "component": "PK", "prediction": "central_concentration",
        "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA_2"}
    }));
    serde_json::to_vec(&model).unwrap()
}

#[test]
fn a_model_of_several_endpoints_needs_the_check_to_name_one() {
    let bytes = two_endpoints();
    let model = fitted(&bytes);
    // Every observation names the first endpoint.
    let mut events: serde_json::Value = serde_json::from_slice(support::EVENTS).unwrap();
    for r in events["records"].as_array_mut().unwrap() {
        if r["kind"] == "observation" {
            r["endpoint"] = "DV".into();
        }
    }
    let population = support::population_of(&events);
    let simulation = simulate(&model.plan, &population, config(2), &model.hash);
    let request = VpcRequest {
        schema_version: VPC_REQUEST_SCHEMA.into(),
        endpoint: None,
        x: XVariable::Time,
        binning: Binning::DistinctX { maximum: 20 },
        quantiles: vec![0.5],
        quantile_type: QuantileType::Type7,
        interval: 0.5,
        stratify: None,
        select: None,
        correction: Correction::None,
        reference_prediction: None,
        simulated_lloq: None,
        minimum_records: 1,
        design_assumptions: "as recorded".into(),
        failure_policy: FailurePolicy::KeepInDenominator,
    };
    let error = mantra_predictive_check::vpc(
        support::sources(&model.plan, &model.hash, &population, &simulation),
        &request,
        &RuntimePolicy::default(),
    )
    .unwrap_err();
    assert_eq!(error, "the model has 2 endpoints: name one (DV, DV2)");
    // Named, its records are checked.
    let mut named = request;
    named.endpoint = Some("DV".into());
    let s = mantra_predictive_check::vpc(
        support::sources(&model.plan, &model.hash, &population, &simulation),
        &named,
        &RuntimePolicy::default(),
    )
    .unwrap();
    assert_eq!(s.endpoint, "DV");
    // The observed side is the single-endpoint model's on the same records.
    let single = fitted(support::CONTINUOUS);
    let single_simulation = simulate(&single.plan, &population, config(2), &single.hash);
    let one = mantra_predictive_check::vpc(
        support::sources(&single.plan, &single.hash, &population, &single_simulation),
        &named,
        &RuntimePolicy::default(),
    )
    .unwrap();
    assert_eq!(s.strata[0].points, one.strata[0].points);
    assert_eq!(s.strata[0].points.len(), 64);
}

/// The simple model with its endpoint's likelihood written as a custom negative log-likelihood.
fn custom_likelihood() -> Vec<u8> {
    let mut model: serde_json::Value = serde_json::from_slice(support::CONTINUOUS).unwrap();
    let sd = json!({"op": "add", "args": [
        {"op": "fixed", "id": "SIGMA_ADD"},
        {"op": "multiply", "args": [{"op": "fixed", "id": "SIGMA_PROP"}, {"op": "prediction"}]}
    ]});
    model["scientific_model"]["endpoints"][0]["likelihood"] = json!({
        "kind": "custom",
        "parameters": ["SIGMA_ADD", "SIGMA_PROP"],
        "observed_nll": {"op": "add", "args": [
            {"op": "multiply", "args": [{"op": "constant", "value": 0.5}, {"op": "pow",
                "base": {"op": "divide",
                    "numerator": {"op": "subtract", "left": {"op": "observation"}, "right": {"op": "prediction"}},
                    "denominator": sd.clone()},
                "exponent": {"op": "constant", "value": 2.0}}]},
            {"op": "log", "arg": sd}
        ]}
    });
    serde_json::to_vec(&model).unwrap()
}

#[test]
fn a_custom_likelihood_is_compared_as_a_continuous_variable_and_says_so() {
    let bytes = custom_likelihood();
    let model = fitted(&bytes);
    let population = population(support::EVENTS);
    // The design's simulation, made of the built-in model and carrying the custom one's hash: the
    // check reads the records, not how they were drawn.
    let built_in = fitted(support::CONTINUOUS);
    let mut simulation = simulate(&built_in.plan, &population, config(2), &built_in.hash);
    simulation.model_hash = model.hash.clone();
    let request = VpcRequest {
        schema_version: VPC_REQUEST_SCHEMA.into(),
        endpoint: None,
        x: XVariable::Time,
        binning: Binning::DistinctX { maximum: 20 },
        quantiles: vec![0.5],
        quantile_type: QuantileType::Type7,
        interval: 0.5,
        stratify: None,
        select: None,
        correction: Correction::None,
        reference_prediction: None,
        simulated_lloq: None,
        minimum_records: 1,
        design_assumptions: "as recorded".into(),
        failure_policy: FailurePolicy::KeepInDenominator,
    };
    let s = mantra_predictive_check::vpc(
        support::sources(&model.plan, &model.hash, &population, &simulation),
        &request,
        &RuntimePolicy::default(),
    )
    .unwrap();
    assert!(s.notes.contains(
        &"endpoint `DV` has a custom likelihood, compared as a continuous variable".to_string()
    ));
    assert_eq!(s.sources["model_hash"], model.hash);
}

/// PRED is the prediction at zero random effects only on a single-level plan with no population
/// mixture or FREM block; any other plan is refused by name when PRED is asked for and no
/// reference is declared, as docs/vpc.md states (issue #324: an occasion plan was read with its
/// kappas silently at zero; issue #405: the refusal names the reference to declare). The records
/// themselves are listed on every plan, since an uncorrected check reads no PRED (issue #393).
#[test]
fn a_plan_whose_population_prediction_is_not_defined_is_refused_by_name() {
    let policy = RuntimePolicy::default();
    let cases: [(&[u8], &[u8], &str); 3] = [
        (
            include_bytes!("../../../fixtures/one_compartment_oral_bounded_iov.model.json"),
            include_bytes!("../../../fixtures/one_compartment_oral_iov.events.json"),
            "this plan has occasion-level random effects",
        ),
        (
            include_bytes!("../../../fixtures/one_compartment_iv_bolus_group_iov.model.json"),
            include_bytes!("../../../fixtures/one_compartment_iv_bolus_group_iov.events.json"),
            "this plan has group- and occasion-level random effects",
        ),
        (
            include_bytes!(
                "../../../fixtures/frem/one_compartment_oral_frem_categorical.model.json"
            ),
            include_bytes!(
                "../../../fixtures/frem/one_compartment_oral_frem_categorical.events.json"
            ),
            "this plan has a population mixture",
        ),
    ];
    for (model, events, phrase) in cases {
        let model = fitted(model);
        let population = population(events);
        if model.plan.frem().is_some() {
            let error = observed_records(&model.plan, &population).unwrap_err();
            assert!(error.contains("reads a FREM simulation"), "{error}");
            continue;
        }
        let mut records = observed_records(&model.plan, &population).unwrap();
        let observations = population
            .subjects
            .iter()
            .flat_map(|s| &s.events)
            .filter(|r| r.event.is_observation())
            .count();
        assert_eq!(records.len(), observations);
        assert!(records.iter().all(|r| r.pred.is_none()));
        let error = with_population_predictions(&model.plan, &population, &policy, &mut records)
            .unwrap_err();
        assert!(error.contains(phrase), "{error}");
        // The refusal names the reference to declare (issue #405).
        assert!(
            error.contains("its reference is declared: `reference_prediction` `all_effects_zero`"),
            "{error}"
        );
        assert!(
            error.contains("reads the population prediction (PRED)"),
            "{error}"
        );
        assert!(
            error.contains("An uncorrected check (`correction: none`) reads no PRED"),
            "{error}"
        );
    }
    // The single-level plan the other tests read: the records the model-free listing gives are the
    // rows the model's own predictions carry (state, value, limits), and PRED is the prediction at
    // zero random effects.
    let model = fitted(support::CONTINUOUS);
    let population = population(support::EVENTS);
    let mut records = observed_records(&model.plan, &population).unwrap();
    with_population_predictions(&model.plan, &population, &policy, &mut records).unwrap();
    let zero = vec![0.0; model.plan.eta_dimension()];
    let rows: Vec<_> = population
        .subjects
        .iter()
        .flat_map(|s| {
            mantra_engine::simulate_subject_predictions(
                &model.plan,
                s,
                &zero,
                policy.generic_ode_solver,
            )
            .unwrap()
        })
        .collect();
    assert_eq!(records.len(), rows.len());
    for (r, p) in records.iter().zip(&rows) {
        assert_eq!(
            (
                &r.subject,
                r.source_row,
                r.time,
                r.state,
                r.value,
                r.lloq,
                r.uloq,
                r.pred
            ),
            (
                &p.subject.0,
                p.source_row,
                p.time,
                p.record_state,
                p.observation,
                p.lloq,
                p.uloq,
                Some(p.prediction)
            )
        );
    }
}
