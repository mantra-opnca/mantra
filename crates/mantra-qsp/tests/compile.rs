//! The QSP compile path (issue #329, `docs/qsp.md`): every refusal by name, byte determinism,
//! no loss between the protocol and measurements and what is compiled, and each condition
//! reaching its experiment's trajectory.

use mantra_model::GenericOdeSolverPolicy;
use mantra_model::{load_model_package, ModelPackage};
use mantra_qsp::compile::{compile, subject_id, Compiled, Origin};
use mantra_qsp::measurements::{MeasuredRecord, MeasurementRow, QspMeasurements};
use mantra_qsp::protocol::{Action, InitialStatePolicy, QspProtocol, Split};
use mantra_qsp::request::QspCalibrationRequest;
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

fn edited<T: serde::Serialize + serde::de::DeserializeOwned>(
    value: &T,
    edit: impl FnOnce(&mut Value),
) -> T {
    let mut json = serde_json::to_value(value).unwrap();
    edit(&mut json);
    serde_json::from_value(json).unwrap()
}

fn refusal(
    package: &ModelPackage,
    protocol: &QspProtocol,
    measurements: Option<&QspMeasurements>,
    request: Option<&QspCalibrationRequest>,
) -> String {
    match compile(package, protocol, measurements, request) {
        Ok(_) => panic!("compiled, where a refusal was expected"),
        Err(error) => error.to_string(),
    }
}

fn assert_refused(message: &str, expected: &[&str]) {
    for part in expected {
        assert!(message.contains(part), "`{part}` not in: {message}");
    }
}

#[test]
fn a_package_with_random_effects_is_refused_by_name() {
    let mut document: Value = serde_json::from_slice(&read("model.json")).unwrap();
    document["scientific_model"]["individual_parameters"]
        .as_array_mut()
        .unwrap()
        .push(json!({
            "id": "KS_i",
            "unit": {"symbol": "1/h"},
            "expression": {"op": "multiply", "args": [
                {"op": "fixed", "id": "KS"},
                {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_KS"}}
            ]}
        }));
    document["scientific_model"]["random_effects"] = json!([{
        "id": "IIV", "effects": ["ETA_KS"], "covariance": [[0.04]]
    }]);
    let with_effects = load_model_package(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .package;
    let message = refusal(&with_effects, &protocol(), None, None);
    assert_refused(&message, &["random-effect block", "no random effect"]);
}

#[test]
fn a_protocol_that_does_not_set_what_the_model_reads_is_refused_by_name() {
    // The model reads INHIB; a protocol that never declares it cannot set it.
    let without = edited(&protocol(), |p| {
        p["covariates"]
            .as_array_mut()
            .unwrap()
            .retain(|c| c["id"] != "INHIB");
        for condition in p["conditions"].as_array_mut().unwrap() {
            condition["values"].as_object_mut().unwrap().remove("INHIB");
        }
    });
    assert_refused(
        &refusal(&package(), &without, None, None),
        &["the model reads covariate INHIB", "no condition"],
    );
    // A covariate the conditions set and the model never reads would change nothing.
    let extra = edited(&protocol(), |p| {
        p["covariates"].as_array_mut().unwrap().push(json!({
            "id": "SERUM", "value": {"type": "numeric", "unit": "1"},
            "missingness": {"policy": "forbidden"}
        }));
        for condition in p["conditions"].as_array_mut().unwrap() {
            condition["values"]["SERUM"] = json!(1.0);
        }
    });
    assert_refused(
        &refusal(&package(), &extra, None, None),
        &["covariate SERUM", "never reads"],
    );
    // A condition that leaves a declared covariate unset.
    let unset = edited(&protocol(), |p| {
        p["conditions"][1]["values"]
            .as_object_mut()
            .unwrap()
            .remove("L0");
    });
    assert_refused(
        &refusal(&package(), &unset, None, None),
        &["condition high_ligand sets no value of covariate L0"],
    );
}

#[test]
fn unknown_references_are_refused_by_name() {
    let condition = edited(&protocol(), |p| {
        p["experiments"][0]["condition"] = json!("dark")
    });
    assert_refused(
        &refusal(&package(), &condition, None, None),
        &["experiment low names condition dark"],
    );
    let experiment = edited(&measurements(), |m| {
        m["rows"][0]["experiment"] = json!("ghost")
    });
    assert_refused(
        &refusal(&package(), &protocol(), Some(&experiment), None),
        &["measurement row 0 names experiment ghost"],
    );
    let endpoint = edited(&measurements(), |m| {
        m["rows"][5]["endpoint"] = json!("PHOSPHO")
    });
    assert_refused(
        &refusal(&package(), &protocol(), Some(&endpoint), None),
        &[
            "measurement row 5 names endpoint PHOSPHO",
            "COMPLEX, SIGNAL",
        ],
    );
    let output = edited(&protocol(), |p| {
        p["experiments"][2]["outputs"][0]["endpoint"] = json!("PHOSPHO")
    });
    assert_refused(
        &refusal(&package(), &output, None, None),
        &["experiment high_inhibited's outputs names endpoint PHOSPHO"],
    );
    let other = edited(&measurements(), |m| m["protocol"] = json!("another-panel"));
    assert_refused(
        &refusal(&package(), &protocol(), Some(&other), None),
        &["taken under protocol another-panel"],
    );
}

#[test]
fn ids_that_would_collide_as_subjects_are_refused_by_name() {
    let experiment = edited(&protocol(), |p| p["experiments"][0]["id"] = json!("low#2"));
    assert_refused(
        &refusal(&package(), &experiment, None, None),
        &["experiment id low#2 contains `#`"],
    );
    let replicate = edited(&measurements(), |m| {
        m["rows"][0]["replicate"] = json!("a#b")
    });
    assert_refused(
        &refusal(&package(), &protocol(), Some(&replicate), None),
        &["replicate a#b contains `#`"],
    );
    let twice = edited(&protocol(), |p| {
        let first = p["experiments"][0].clone();
        p["experiments"].as_array_mut().unwrap().push(first);
    });
    assert_refused(
        &refusal(&package(), &twice, None, None),
        &["experiment low is declared twice"],
    );
}

#[test]
fn an_equilibrated_initial_state_declares_every_number() {
    // Slice 3 reads an equilibration (`tests/equilibrium.rs`); none of its numbers is defaulted.
    let mut document = serde_json::to_value(protocol()).unwrap();
    document["experiments"][1]["initial_state"] = json!({"policy": "equilibrated"});
    let error = serde_json::from_value::<QspProtocol>(document)
        .unwrap_err()
        .to_string();
    assert!(error.contains("method"), "{error}");
}

#[test]
fn an_unordered_measurement_at_an_intervention_is_the_event_loaders_refusal() {
    // The trough rows at the re-challenge dose carry an order; without it the pair is ambiguous,
    // and the compile path never invents an order.
    let unordered = edited(&measurements(), |m| {
        for row in m["rows"].as_array_mut().unwrap() {
            row.as_object_mut().unwrap().remove("order");
        }
    });
    assert_refused(
        &refusal(&package(), &protocol(), Some(&unordered), None),
        &[
            "rechallenge#a",
            "ambiguous action/observation ordering at time 24",
        ],
    );
}

#[test]
fn a_residual_cost_refuses_what_it_has_no_term_for() {
    let wrc = request("request-wrc.json");
    let censored = edited(&measurements(), |m| {
        m["rows"][7]["record"] = json!({"kind": "censored_observation", "lloq": 0.05})
    });
    assert_refused(
        &refusal(&package(), &protocol(), Some(&censored), Some(&wrc)),
        &[
            "measurement row 7",
            "is censored",
            "DeterministicMechanisticLikelihood",
        ],
    );
    // The likelihood keeps the censored record.
    compile(
        &package(),
        &protocol(),
        Some(&censored),
        Some(&request("request.json")),
    )
    .unwrap();
    let nonpositive = edited(&measurements(), |m| {
        m["rows"][9]["record"] = json!({"kind": "observation", "value": 0.0})
    });
    assert_refused(
        &refusal(&package(), &protocol(), Some(&nonpositive), Some(&wrc)),
        &["measurement row 9", "has no logarithm"],
    );
    let unweighted = edited(&wrc, |r| {
        r["objective"]["weights"]
            .as_array_mut()
            .unwrap()
            .retain(|w| w["endpoint"] != "SIGNAL")
    });
    assert_refused(
        &refusal(
            &package(),
            &protocol(),
            Some(&measurements()),
            Some(&unweighted),
        ),
        &["endpoint SIGNAL) has no weight"],
    );
    // A record of the validation split is never scored, so it needs no weight and may be
    // censored.
    let validation_only = edited(&measurements(), |m| {
        let rows = m["rows"].as_array_mut().unwrap();
        let index = rows.iter().position(|r| r["experiment"] == "mid").unwrap();
        rows[index]["record"] = json!({"kind": "censored_observation", "lloq": 0.05});
    });
    compile(&package(), &protocol(), Some(&validation_only), Some(&wrc)).unwrap();
}

fn compiled() -> Compiled {
    compile(
        &package(),
        &protocol(),
        Some(&measurements()),
        Some(&request("request.json")),
    )
    .unwrap()
}

/// The example's `events.json` is what the compile path writes from its documents.
#[test]
fn the_examples_events_are_a_fresh_compile() {
    let committed: Value = serde_json::from_slice(&read("events.json")).unwrap();
    assert_eq!(serde_json::to_value(&compiled().events).unwrap(), committed);
}

#[test]
fn compiling_twice_writes_the_same_bytes() {
    let first = compiled();
    let second = compiled();
    assert_eq!(
        serde_json::to_vec(&first.events).unwrap(),
        serde_json::to_vec(&second.events).unwrap()
    );
    assert_eq!(
        serde_json::to_vec(&first.report).unwrap(),
        serde_json::to_vec(&second.report).unwrap()
    );
}

/// Every protocol action and every measurement row is rebuilt from the compiled records and the
/// report alone, and nothing else was written.
#[test]
fn the_compiled_records_rebuild_the_protocol_and_measurements_without_loss() {
    let compiled = compiled();
    let protocol = protocol();
    let measurements = measurements();
    let records: Vec<Value> = serde_json::to_value(&compiled.events).unwrap()["records"]
        .as_array()
        .unwrap()
        .clone();
    assert_eq!(records.len(), compiled.report.source_rows.len());
    let mut rebuilt_rows: Vec<Option<MeasurementRow>> = vec![None; measurements.rows.len()];
    let mut interventions_seen = 0;
    for (record, origin) in records.iter().zip(&compiled.report.source_rows) {
        assert_eq!(record["source_row"], json!(origin.source_row));
        assert_eq!(record["subject"], json!(origin.subject));
        let (experiment, subject) = compiled.experiment_of(&origin.subject).unwrap();
        let declared = protocol.experiment(&experiment.id).unwrap();
        assert_eq!(declared.condition, experiment.condition);
        match &origin.origin {
            Origin::ConditionValue { covariate } => {
                assert_eq!(record["kind"], "covariate_value");
                let condition = protocol.condition(&experiment.condition).unwrap();
                assert_eq!(
                    record["value"],
                    serde_json::to_value(&condition.values[covariate]).unwrap()
                );
            }
            Origin::EquilibrationStart => {
                panic!("the demonstrator declares no equilibrated experiment")
            }
            Origin::Intervention { index } => {
                interventions_seen += 1;
                let intervention = &declared.interventions[*index];
                assert_eq!(record["time"], json!(intervention.time));
                assert_eq!(record["order"], json!(intervention.order));
                let Action::Dose { amount, .. } = &intervention.action else {
                    panic!("the demonstrator's interventions are doses");
                };
                assert_eq!(record["kind"], "dose");
                assert_eq!(record["amount"], json!(amount));
            }
            Origin::Measurement { index } => {
                let mut row = serde_json::Map::new();
                row.insert("experiment".into(), json!(experiment.id));
                row.insert("replicate".into(), json!(subject.replicate));
                row.insert("endpoint".into(), record["endpoint"].clone());
                row.insert("time".into(), record["time"].clone());
                if !record["order"].is_null() {
                    row.insert("order".into(), record["order"].clone());
                }
                let mut kind = record.as_object().unwrap().clone();
                for key in [
                    "subject",
                    "source_row",
                    "time",
                    "order",
                    "endpoint",
                    "nominal_time",
                ] {
                    kind.remove(key);
                }
                row.insert("record".into(), Value::Object(kind));
                assert!(rebuilt_rows[*index].is_none(), "row {index} written twice");
                rebuilt_rows[*index] = Some(serde_json::from_value(Value::Object(row)).unwrap());
            }
        }
    }
    let rebuilt: Vec<MeasurementRow> = rebuilt_rows.into_iter().map(Option::unwrap).collect();
    assert_eq!(rebuilt, measurements.rows);
    let declared: usize = protocol
        .experiments
        .iter()
        .map(|e| {
            let replicates = compiled
                .report
                .experiments
                .iter()
                .find(|c| c.id == e.id)
                .unwrap()
                .subjects
                .len();
            e.interventions.len() * replicates
        })
        .sum();
    assert_eq!(interventions_seen, declared);
    // Every record state is carried, none merged.
    let states: Vec<&str> = measurements.rows.iter().map(|r| r.record.state()).collect();
    assert!(states.contains(&"missing") && states.contains(&"excluded"));
    assert!(matches!(
        measurements.rows[3].record,
        MeasuredRecord::MissingObservation
    ));
}

#[test]
fn the_splits_partition_the_subjects() {
    let compiled = compiled();
    let calibration = compiled.split(Split::Calibration);
    let validation = compiled.split(Split::Validation);
    assert_eq!(
        calibration.subjects.len() + validation.subjects.len(),
        compiled.population.subjects.len()
    );
    assert_eq!(
        validation
            .subjects
            .iter()
            .map(|s| s.subject.0.as_str())
            .collect::<Vec<_>>(),
        ["mid#a"]
    );
    assert!(calibration
        .subjects
        .iter()
        .all(|s| !s.subject.0.starts_with("mid#")));
    assert_eq!(compiled.report.held, ["V"]);
    assert!(compiled.report.digests.request.is_some());
    assert!(!compiled
        .plan
        .fixed_parameter_ids
        .iter()
        .any(|id| id.0 == "V"));
    assert_eq!(
        protocol().experiment("mid").unwrap().initial_state,
        InitialStatePolicy::Declared
    );
}

/// The trajectory of each experiment under its own condition, against scipy's Radau at rtol
/// 1e-10 on the hand-written right-hand side (`validation/qsp_calibration/oracle.py`), at the
/// package's own parameter values: two conditions apart by ligand level and inhibitor, and the
/// re-challenge's trough and post-dose sample. A compile path that dropped a condition, or a
/// simulation that read the covariates of another subject, misses these.
#[test]
fn each_condition_reaches_its_experiments_trajectory() {
    let rows = |experiment: &str, times: &[f64]| -> Vec<Value> {
        times
            .iter()
            .enumerate()
            .flat_map(|(k, &t)| {
                ["COMPLEX", "SIGNAL"]
                    .into_iter()
                    .enumerate()
                    .map(move |(e, endpoint)| {
                        let mut row = json!({
                            "experiment": experiment, "endpoint": endpoint, "time": t,
                            "record": {"kind": "observation", "value": 1.0}
                        });
                        if t == 24.0 && experiment == "rechallenge" {
                            row["order"] = json!(1 + 2 * k + e);
                        }
                        row
                    })
            })
            .collect()
    };
    let mut all = rows("low", &[1.0, 6.0, 24.0]);
    all.extend(rows("high_inhibited", &[1.0, 6.0, 24.0]));
    all.extend(rows("rechallenge", &[24.0, 30.0]));
    let measurements: QspMeasurements = serde_json::from_value(json!({
        "schema_version": mantra_qsp::MEASUREMENTS_SCHEMA,
        "protocol": "ligand-inhibitor-panel",
        "rows": all,
    }))
    .unwrap();
    let compiled = compile(&package(), &protocol(), Some(&measurements), None).unwrap();
    // (subject, time) -> (COMPLEX, SIGNAL), from the oracle.
    let oracle: [(&str, f64, f64, f64); 8] = [
        ("low#1", 1.0, 0.4399936928034256, 0.2555016777525133),
        ("low#1", 6.0, 0.4316467932841579, 1.2707315344978605),
        ("low#1", 24.0, 0.15334246756333442, 0.6359405486653491),
        (
            "high_inhibited#1",
            1.0,
            1.7314134565838684,
            0.2498389709894579,
        ),
        (
            "high_inhibited#1",
            6.0,
            1.7181084503659243,
            0.9505966152956523,
        ),
        (
            "high_inhibited#1",
            24.0,
            1.5779023129852046,
            1.072277874779054,
        ),
        (
            "rechallenge#1",
            24.0,
            0.15334246756331957,
            0.6359405486653249,
        ),
        ("rechallenge#1", 30.0, 1.4323564955163195, 4.10036495167964),
    ];
    let mut checked = 0;
    for subject in &compiled.population.subjects {
        let bound =
            mantra_engine::covariates::bind_subject_covariates(&compiled.plan, subject).unwrap();
        let plan = bound.as_ref().unwrap_or(&compiled.plan);
        let predictions =
            mantra_engine::simulate_subject(plan, subject, &[], GenericOdeSolverPolicy::default())
                .unwrap();
        for prediction in predictions {
            let (_, _, complex, signal) = oracle
                .iter()
                .find(|(s, t, _, _)| *s == subject.subject.0 && *t == prediction.time)
                .unwrap_or_else(|| panic!("no oracle value at {}", prediction.time));
            let expected = if prediction.endpoint == 0 {
                complex
            } else {
                signal
            };
            let relative = (prediction.prediction - expected).abs() / expected.abs();
            assert!(
                relative < 1e-6,
                "{} at {} endpoint {}: {} against {expected}",
                subject.subject.0,
                prediction.time,
                prediction.endpoint,
                prediction.prediction
            );
            checked += 1;
        }
    }
    assert_eq!(checked, 16);
    assert_eq!(subject_id("low", "1"), "low#1");
}

/// Each self-check of the three documents refuses by name, before any model is read.
#[test]
fn each_document_self_check_refuses_by_name() {
    use mantra_qsp::protocol::Intervention;
    let check = |protocol: &QspProtocol, expected: &str| {
        let message = protocol.validate().unwrap_err().to_string();
        assert!(message.contains(expected), "`{expected}` not in: {message}");
    };
    check(
        &edited(&protocol(), |p| {
            p["schema_version"] = json!("mantra.qsp-protocol/v0")
        }),
        "unsupported QSP protocol schema",
    );
    check(
        &edited(&protocol(), |p| {
            p["context_of_use"]["question"] = json!(" ")
        }),
        "states no question",
    );
    check(
        &edited(&protocol(), |p| {
            p["context_of_use"]["intended_outputs"] = json!([])
        }),
        "names no intended output",
    );
    check(
        &edited(&protocol(), |p| {
            let first = p["covariates"][0].clone();
            p["covariates"].as_array_mut().unwrap().push(first);
        }),
        "declares a covariate twice",
    );
    check(
        &edited(&protocol(), |p| {
            let first = p["conditions"][0].clone();
            p["conditions"].as_array_mut().unwrap().push(first);
        }),
        "condition low_ligand is declared twice",
    );
    check(
        &edited(&protocol(), |p| {
            p["conditions"][0]["values"]["PH"] = json!(7.4)
        }),
        "sets covariate PH, which the protocol does not declare",
    );
    check(
        &edited(&protocol(), |p| p["experiments"] = json!([])),
        "declares no experiment",
    );
    check(
        &edited(&protocol(), |p| p["id"] = json!("")),
        "the protocol id is empty",
    );
    let mut nan_intervention = protocol();
    nan_intervention.experiments[0]
        .interventions
        .push(Intervention {
            time: f64::NAN,
            order: None,
            action: Action::StateStart,
        });
    check(&nan_intervention, "intervention at a non-finite time");
    let mut nan_output = protocol();
    nan_output.experiments[1].outputs[0]
        .times
        .push(f64::INFINITY);
    check(
        &nan_output,
        "requests endpoint COMPLEX at a non-finite time",
    );

    let measured = |measurements: &QspMeasurements, expected: &str| {
        let message = measurements.validate(&protocol()).unwrap_err().to_string();
        assert!(message.contains(expected), "`{expected}` not in: {message}");
    };
    measured(
        &edited(&measurements(), |m| m["schema_version"] = json!("x")),
        "unsupported QSP measurements schema",
    );
    let mut nan_time = measurements();
    nan_time.rows[2].time = f64::NAN;
    measured(&nan_time, "measurement row 2 is at a non-finite time");
    measured(
        &edited(&measurements(), |m| m["rows"][4]["weight"] = json!(0.0)),
        "measurement row 4's weight must be positive and finite",
    );
    measured(
        &edited(&measurements(), |m| m["rows"][4]["replicate"] = json!("")),
        "measurement row 4's replicate is empty",
    );

    let requested = |request: &QspCalibrationRequest, expected: &str| {
        let message = request.validate().unwrap_err().to_string();
        assert!(message.contains(expected), "`{expected}` not in: {message}");
    };
    let wrc = request("request-wrc.json");
    requested(
        &edited(&wrc, |r| r["schema_version"] = json!("x")),
        "unsupported QSP calibration request schema",
    );
    requested(
        &edited(&wrc, |r| {
            r["objective"]["weights"][0]["weight"] = json!(-1.0)
        }),
        "the weight of endpoint COMPLEX must be positive and finite",
    );
    requested(
        &edited(&wrc, |r| {
            let first = r["objective"]["weights"][0].clone();
            r["objective"]["weights"]
                .as_array_mut()
                .unwrap()
                .push(first);
        }),
        "endpoint COMPLEX is weighted twice",
    );
    requested(
        &edited(&wrc, |r| {
            r["objective"]["weights"]
                .as_array_mut()
                .unwrap()
                .push(json!({"endpoint": "SIGNAL", "experiment": "low", "weight": 2.0}));
            r["objective"]["weights"]
                .as_array_mut()
                .unwrap()
                .push(json!({"endpoint": "SIGNAL", "experiment": "low", "weight": 3.0}));
        }),
        "endpoint SIGNAL in experiment low is weighted twice",
    );
    // An experiment's own rule comes before the endpoint's general one; the likelihood reads none.
    let specific = edited(&wrc, |r| {
        r["objective"]["weights"]
            .as_array_mut()
            .unwrap()
            .push(json!({"endpoint": "SIGNAL", "experiment": "high", "weight": 4.0}))
    });
    assert_eq!(specific.rule_weight("high", "SIGNAL"), Some(4.0));
    assert_eq!(specific.rule_weight("low", "SIGNAL"), Some(1.0));
    assert_eq!(specific.rule_weight("low", "PHOSPHO"), None);
    assert_eq!(request("request.json").rule_weight("low", "SIGNAL"), None);
    assert_eq!(
        request("request.json").objective.name(),
        "DeterministicMechanisticLikelihood"
    );
    assert_eq!(wrc.objective.name(), "WeightedResidualCost");
    // A weight naming an experiment the protocol does not declare is the compile path's refusal.
    let ghost = edited(&wrc, |r| {
        r["objective"]["weights"]
            .as_array_mut()
            .unwrap()
            .push(json!({"endpoint": "SIGNAL", "experiment": "ghost", "weight": 4.0}))
    });
    assert_refused(
        &refusal(&package(), &protocol(), Some(&measurements()), Some(&ghost)),
        &["a weight names experiment ghost"],
    );
}
