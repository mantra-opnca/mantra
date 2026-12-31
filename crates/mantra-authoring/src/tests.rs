use super::*;
use crate::apply::id_of;
use crate::test_support::{fixture, model_files, root};
use serde_json::{json, Value};

fn apply_operations(
    source: &[u8],
    operations: &[TransformOperation],
) -> Result<Transformed, TransformError> {
    crate::apply_operations(source, operations, Gate::Compile)
}

fn oral() -> Vec<u8> {
    std::fs::read(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../fixtures/one_compartment_oral.model.json"
    ))
    .unwrap()
}

fn param(id: &str, value: f64, unit: &str) -> NewParameter {
    NewParameter {
        id: id.into(),
        value,
        unit: unit.into(),
        domain: "positive".into(),
    }
}

#[test]
fn set_initial_changes_one_value_and_the_diff_says_exactly_that() {
    let out = apply_operations(
        &oral(),
        &[TransformOperation::SetInitial {
            parameter: "CL".into(),
            value: 2.5,
        }],
    )
    .unwrap();
    assert_eq!(out.diff.changes.len(), 1, "{:?}", out.diff);
    let change = &out.diff.changes[0];
    assert_eq!(change.path, "scientific_model.parameters[id=CL].value");
    assert_eq!(change.before, Some(json!(4.0)));
    assert_eq!(change.after, Some(json!(2.5)));
}

#[test]
fn a_no_op_is_refused_and_so_is_an_unknown_parameter() {
    let same = apply_operations(
        &oral(),
        &[TransformOperation::SetInitial {
            parameter: "CL".into(),
            value: 4.0,
        }],
    )
    .unwrap_err();
    assert!(same.message.contains("change nothing"), "{same}");
    let unknown = apply_operations(
        &oral(),
        &[TransformOperation::SetInitial {
            parameter: "CLX".into(),
            value: 1.0,
        }],
    )
    .unwrap_err();
    assert_eq!(unknown.operation, Some(0));
    assert!(unknown.message.contains("CLX"), "{unknown}");
}

#[test]
fn add_peripheral_turns_the_oral_model_into_a_compiling_two_compartment_model() {
    let out = apply_operations(
        &oral(),
        &[TransformOperation::AddPeripheral {
            individuals: None,
            clearance: param("Q", 2.0, "L/h"),
            volume: param("VP", 40.0, "L"),
        }],
    )
    .unwrap();
    let package: Value = serde_json::from_slice(&out.bytes).unwrap();
    let component = &package["scientific_model"]["components"][0];
    assert_eq!(component["kind"], "mammillary_linear");
    assert_eq!(component["central_clearance"], "CL_i");
    assert_eq!(component["dosing"]["depots"][0]["rate_constant"], "Ka_i");
    assert_eq!(component["peripherals"][0]["clearance"], "Q_i");
    let capabilities = package["capability_requirements"].as_array().unwrap();
    assert!(capabilities.contains(&json!("pk.mammillary_n_compartment")));
    assert!(!capabilities.contains(&json!("pk.one_compartment")));
    // The diff names the capabilities removed and added, not the indices that shifted.
    let listed: Vec<(&str, ChangeKind, Option<&Value>)> = out
        .diff
        .changes
        .iter()
        .filter(|c| c.path.starts_with("capability_requirements"))
        .map(|c| {
            (
                c.path.as_str(),
                c.change,
                c.before.as_ref().or(c.after.as_ref()),
            )
        })
        .collect();
    assert!(listed.contains(&(
        "capability_requirements[]",
        ChangeKind::Removed,
        Some(&json!("pk.one_compartment"))
    )));
    assert!(listed.contains(&(
        "capability_requirements[]",
        ChangeKind::Added,
        Some(&json!("pk.depot_absorption"))
    )));
    // A second peripheral on the result is a three-compartment model.
    let three = apply_operations(
        &out.bytes,
        &[TransformOperation::AddPeripheral {
            individuals: None,
            clearance: param("Q2", 1.0, "L/h"),
            volume: param("VP2", 60.0, "L"),
        }],
    )
    .unwrap();
    let package: Value = serde_json::from_slice(&three.bytes).unwrap();
    assert_eq!(
        package["scientific_model"]["components"][0]["peripherals"]
            .as_array()
            .unwrap()
            .len(),
        2
    );
    // A clashing id is refused by name.
    let clash = apply_operations(
        &oral(),
        &[TransformOperation::AddPeripheral {
            individuals: None,
            clearance: param("V", 2.0, "L/h"),
            volume: param("VP", 40.0, "L"),
        }],
    )
    .unwrap_err();
    assert!(clash.message.contains("`V` is already declared"), "{clash}");
}

#[test]
fn set_residual_error_drops_the_parameter_no_likelihood_reads() {
    let out = apply_operations(
        &oral(),
        &[TransformOperation::SetResidualError {
            endpoint: "DV".into(),
            likelihood: json!({"kind": "proportional_normal", "sigma_prop": "SIGMA_PROP"}),
            new_parameters: vec![],
        }],
    )
    .unwrap();
    let package: Value = serde_json::from_slice(&out.bytes).unwrap();
    let ids: Vec<&str> = package["scientific_model"]["parameters"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(id_of)
        .collect();
    assert!(!ids.contains(&"SIGMA_ADD") && ids.contains(&"SIGMA_PROP"));
    let refused = apply_operations(
        &oral(),
        &[TransformOperation::SetResidualError {
            endpoint: "DV".into(),
            likelihood: json!({"kind": "log_normal", "sigma_log": "SIGMA_PROP"}),
            new_parameters: vec![],
        }],
    )
    .unwrap_err();
    assert!(
        refused.message.contains("built-in normal kinds"),
        "{refused}"
    );
}

#[test]
fn a_covariate_effect_multiplies_the_individual_parameter_and_compiles() {
    let out = apply_operations(
        &oral(),
        &[TransformOperation::AddCovariateEffect {
            individual_parameter: "CL_i".into(),
            covariate: "WT".into(),
            form: CovariateForm::Power,
            reference: 70.0,
            coefficient: NewParameter {
                id: "THETA_WT_CL".into(),
                value: 0.75,
                unit: "1".into(),
                domain: "real".into(),
            },
        }],
    )
    .unwrap();
    let package: Value = serde_json::from_slice(&out.bytes).unwrap();
    let args = package["scientific_model"]["individual_parameters"][0]["expression"]["args"]
        .as_array()
        .unwrap();
    assert_eq!(args.last().unwrap()["op"], "pow");
}

#[test]
fn a_json_patch_applies_rfc_6902_and_a_patch_that_breaks_the_model_is_refused() {
    let out = apply_operations(
        &oral(),
        &[TransformOperation::JsonPatch {
            patch: vec![
                json!({"op": "test", "path": "/scientific_model/parameters/0/id", "value": "CL"}),
                json!({"op": "replace", "path": "/scientific_model/parameters/0/value", "value": 3.0}),
            ],
        }],
    )
    .unwrap();
    assert_eq!(out.diff.changes.len(), 1);
    let broken = apply_operations(
        &oral(),
        &[TransformOperation::JsonPatch {
            patch: vec![json!({"op": "remove", "path": "/scientific_model/parameters/0"})],
        }],
    )
    .unwrap_err();
    assert_eq!(broken.operation, None, "{broken}");
    assert!(broken.message.contains("does not"), "{broken}");
}

#[test]
fn set_covariance_writes_both_triangles() {
    let out = apply_operations(
        &oral(),
        &[TransformOperation::SetCovariance {
            row: "ETA_CL".into(),
            column: "ETA_V".into(),
            value: 0.02,
        }],
    )
    .unwrap();
    let package: Value = serde_json::from_slice(&out.bytes).unwrap();
    let c = &package["scientific_model"]["random_effects"][0]["covariance"];
    assert_eq!(c[0][1], json!(0.02));
    assert_eq!(c[1][0], json!(0.02));
}

#[test]
fn the_compile_gate_is_the_project_path() {
    let ops = [TransformOperation::SetInitial {
        parameter: "CL".into(),
        value: 5.0,
    }];
    let direct = crate::apply_operations(&oral(), &ops, Gate::Compile).unwrap();
    let shim = apply_operations(&oral(), &ops).unwrap();
    assert_eq!(direct.bytes, shim.bytes);
    assert!(direct.bytes.ends_with(b"}\n"));
    assert!(direct.compiles);
    assert_eq!(direct.compile_error, None);
    assert_eq!(
        direct.semantic_hash.as_deref(),
        Some(
            mantra_model::load_model_package(&direct.bytes)
                .unwrap()
                .package
                .semantic_hash()
                .unwrap()
                .as_str()
        )
    );
}

#[test]
fn the_load_gate_reports_a_non_compiling_result_instead_of_refusing_it() {
    let ops = [TransformOperation::JsonPatch {
        patch: vec![json!({"op": "remove", "path": "/scientific_model/parameters/0"})],
    }];
    // `load_model_package` validates, so under the compile gate the refusal is the load's, as
    // it was before the vocabulary moved (issue #274).
    let refused = crate::apply_operations(&oral(), &ops, Gate::Compile).unwrap_err();
    assert!(
        refused.message.contains("does not load") && refused.message.contains("CL"),
        "{refused}"
    );
    let reported = crate::apply_operations(&oral(), &ops, Gate::Load).unwrap();
    assert!(!reported.compiles);
    assert!(
        reported
            .compile_error
            .as_deref()
            .unwrap_or("")
            .contains("CL"),
        "{:?}",
        reported.compile_error
    );
    assert_eq!(reported.semantic_hash, None);
    assert_eq!(reported.diff.changes.len(), 1);
    assert_eq!(
        reported.diff.changes[0].path,
        "scientific_model.parameters[id=CL]"
    );
    // The result still loads: a package the grammar refuses is refused under either gate.
    let unloadable = [TransformOperation::JsonPatch {
        patch: vec![json!({"op": "add", "path": "/scientific_model/nonsense", "value": 1})],
    }];
    let err = crate::apply_operations(&oral(), &unloadable, Gate::Load).unwrap_err();
    assert!(err.message.contains("does not load"), "{err}");
}

#[test]
fn a_legacy_package_still_migrates_under_the_load_gate() {
    let legacy = std::fs::read(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../fixtures/one_compartment_oral.model.v1alpha1.json"
    ))
    .unwrap();
    let ops = [TransformOperation::SetInitial {
        parameter: "CL".into(),
        value: 5.0,
    }];
    let loaded = crate::apply_operations(&legacy, &ops, Gate::Load).unwrap();
    let compiled = crate::apply_operations(&legacy, &ops, Gate::Compile).unwrap();
    assert_eq!(loaded.bytes, compiled.bytes);
    let package: Value = serde_json::from_slice(&loaded.bytes).unwrap();
    assert_eq!(
        package["schema_version"],
        json!(mantra_model::MODEL_PACKAGE_SCHEMA)
    );
}

// ---- the authoring vocabulary (issue #59) -----------------------------------------------------

use crate::{DoseSlot, IdClass};
use mantra_model::{DoseValueSource, Expression, ParameterDomain, ParameterRole};

fn load(bytes: &[u8]) -> Value {
    crate::package_document(bytes, Gate::Load).unwrap()
}

fn edit(bytes: &[u8], ops: &[TransformOperation]) -> Transformed {
    crate::apply_operations(bytes, ops, Gate::Load).unwrap_or_else(|e| panic!("{e}"))
}

fn refused(bytes: &[u8], ops: &[TransformOperation]) -> String {
    crate::apply_operations(bytes, ops, Gate::Load)
        .err()
        .map(|e| e.to_string())
        .expect("refused")
}

#[test]
fn every_operation_word_is_its_serde_tag() {
    let expression: Expression =
        serde_json::from_value(json!({"op": "constant", "value": 1.0})).unwrap();
    let component =
        serde_json::from_value(load(&oral())["scientific_model"]["components"][0].clone()).unwrap();
    let endpoint =
        serde_json::from_value(load(&oral())["scientific_model"]["endpoints"][0].clone()).unwrap();
    let ops = vec![
        TransformOperation::SetInitial {
            parameter: "CL".into(),
            value: 1.0,
        },
        TransformOperation::SetCovariance {
            row: "a".into(),
            column: "b".into(),
            value: 0.0,
        },
        TransformOperation::AddPeripheral {
            individuals: None,
            clearance: param("Q", 1.0, "L/h"),
            volume: param("V2", 1.0, "L"),
        },
        TransformOperation::SetResidualError {
            endpoint: "DV".into(),
            likelihood: json!({}),
            new_parameters: vec![],
        },
        TransformOperation::AddCovariateEffect {
            individual_parameter: "CL_i".into(),
            covariate: "WT".into(),
            form: CovariateForm::Power,
            reference: 70.0,
            coefficient: param("B", 0.75, "1"),
        },
        TransformOperation::JsonPatch { patch: vec![] },
        TransformOperation::AddParameter {
            id: "F".into(),
            value: 1.0,
            unit: "1".into(),
            domain: ParameterDomain::Positive,
            role: ParameterRole::Structural,
        },
        TransformOperation::SetParameter {
            id: "F".into(),
            value: Some(1.0),
            unit: None,
            domain: None,
        },
        TransformOperation::RemoveParameter { id: "F".into() },
        TransformOperation::AddRandomEffect {
            effect: "ETA_F".into(),
            block: "IIV".into(),
            variance: 0.1,
        },
        TransformOperation::RemoveRandomEffect {
            effect: "ETA_F".into(),
        },
        TransformOperation::AddIndividual {
            id: "F_i".into(),
            unit: "1".into(),
            expression: expression.clone(),
        },
        TransformOperation::SetExpression {
            individual: "F_i".into(),
            expression,
        },
        TransformOperation::RemoveIndividual { id: "F_i".into() },
        TransformOperation::SetComponent { component },
        TransformOperation::AddEndpoint { endpoint },
        TransformOperation::RemoveEndpoint { id: "DV".into() },
        TransformOperation::Rename {
            class: IdClass::Parameter,
            from: "CL".into(),
            to: "CLR".into(),
        },
        TransformOperation::SetDoseValue {
            slot: DoseSlot::Amount,
            source: DoseValueSource::Event,
        },
        TransformOperation::RelateParameters {
            id: "R".into(),
            relation: mantra_model::parameter_relations::RelationKind::Gt,
            dependent: vec!["Ka".into()],
            source: vec!["KA_REF".into()],
            block: None,
            auxiliary: Some("D".into()),
            form: Some(mantra_model::parameter_relations::RelationForm::Ratio),
        },
        TransformOperation::RemoveRelation { id: "R".into() },
    ];
    // The rest from their wire form, as a request would give them.
    let rule = json!({"trigger": {"kind": "dose"}, "sharing": {"mode": "independent"},
                      "before_first_boundary": "reject"});
    let param = |id: &str| json!({"id": id, "value": 1.0, "unit": "1", "domain": "real"});
    let wire = [
        json!({"kind": "add_covariate_term", "individual_parameter": "CL_i", "covariate": "WT",
               "term": {"kind": "linear", "reference": 70.0, "chart": {"kind": "identity"}},
               "entry": "multiplicative", "coefficients": [param("B")]}),
        json!({"kind": "add_iov_lumped", "id": "L", "individual_parameter": "CL_i",
               "block": "IIV", "rule": rule, "max_groups": 2, "variance": 0.1}),
        json!({"kind": "add_occasion_effect", "effect": "K", "block": "IOV",
               "individual_parameter": "CL_i", "rule": rule, "variance": 0.1}),
        json!({"kind": "add_trajectory", "covariate": "BW", "curve": "BW_i", "unit": "kg",
               "clock": {"op": "time", "unit": {"symbol": "h"}}, "form": {"kind": "linear"},
               "parameters": [param("BW0"), param("BWS")],
               "measurement": {"scale": "identity", "error": param("SIGMA_BW")},
               "output": "BW_OUT", "endpoint": "BW_OBS", "domain": "positive",
               "window": {"start": 0.0, "end": 1.0}, "time_origin": 0.0}),
        json!({"kind": "add_population_mixture", "id": "M", "classes": ["A", "B"],
               "weights": {"kind": "fit", "initial": [0.5, 0.5]},
               "split": [{"parameter": "CL", "values": [1.0, 2.0]}]}),
        json!({"kind": "remove_population_mixture", "keep": "A"}),
        json!({"kind": "add_network", "id": "N",
               "inputs": [{"id": "X", "unit": {"symbol": "L"}, "center": 0.0, "scale": 1.0}],
               "outputs": [{"id": "Y", "unit": {"symbol": "1"}, "transform": "identity",
                            "scale": 1.0}],
               "bias": true, "method": "glorot_uniform", "seed": 1}),
        json!({"kind": "apply_network", "edit": {
            "schema_version": crate::NETWORK_EDIT_SCHEMA, "base_digest": "0", "action": "insert",
            "network": {"id": "N",
                "inputs": [{"id": "X", "unit": {"symbol": "L"}, "center": 0.0, "scale": 1.0}],
                "layers": [{"kind": "dense", "width": 1, "activation": "tanh",
                            "weights": [{"constant": 1.0}]}],
                "outputs": [{"id": "Y", "unit": {"symbol": "1"}, "transform": "identity",
                             "scale": 1.0}]},
            "calls": [{"site": {"kind": "individual_parameter", "id": "CL_i"},
                       "expression": {"op": "constant", "value": 1.0}}]}}),
        json!({"kind": "add_output", "id": "CONC", "unit": "mg/L",
               "expression": {"op": "constant", "value": 1.0}}),
        json!({"kind": "remove_output", "id": "CONC"}),
        json!({"kind": "add_input", "id": "WT_IN", "covariate": "WT", "unit": "kg"}),
        json!({"kind": "remove_input", "id": "WT_IN"}),
        json!({"kind": "add_hidden_chain", "chain": {"id": "C", "states": ["a", "b"],
               "initial": [{"state": "a"}, {"state": "b", "logit": {"constant": {"value": -1.0}}}],
               "transitions": [{"from": "a", "to": [{"state": "a"}, {"state": "b"}]},
                               {"from": "b", "to": [{"state": "a"}, {"state": "b"}]}]}}),
        json!({"kind": "remove_hidden_chain", "id": "C"}),
        json!({"kind": "add_spatial_field", "field": {
            "id": "F", "unit": {"symbol": "mg/L"},
            "domain": {"dimension": 1, "geometry": "planar",
                       "extent": {"kind": "fixed", "length": 1.0}, "unit": {"symbol": "cm"}},
            "mesh": {"kind": "uniform_cell_centred", "cells": 4},
            "diffusivity": {"op": "fixed", "id": "D"},
            "initial": {"kind": "uniform", "value": 1.0},
            "boundaries": {"left": {"kind": "zero_flux"}, "right": {"kind": "zero_flux"}},
            "sensors": {"output": "C_F", "sensors": [
                {"id": "S", "code": 1, "location": {"kind": "point", "x": 0.5}}]}}}),
        json!({"kind": "remove_spatial_field", "id": "F"}),
        json!({"kind": "add_model_event_rule", "rule": {"id": "R",
               "trigger": {"kind": "state_start"}, "events": []}}),
        json!({"kind": "remove_model_event_rule", "id": "R"}),
        json!({"kind": "add_model_event_register", "register": {"id": "G", "initial": 0.0}}),
        json!({"kind": "remove_model_event_register", "id": "G"}),
        json!({"kind": "set_block_structure", "block": "IIV",
               "structure": {"kind": "block_diagonal", "blocks": [["ETA_CL"], ["ETA_V"]]}}),
        json!({"kind": "add_reaction", "reaction": {"id": "loss", "stoichiometry": {"A": -1},
               "rate": {"kind": "expression", "expression": {"op": "constant", "value": 1.0}}}}),
        json!({"kind": "remove_reaction", "id": "loss"}),
        json!({"kind": "derive_derivatives"}),
        json!({"kind": "add_assignment", "assignment": {"id": "wash",
               "values": {"A": {"source": "literal", "value": 0.0}}}}),
        json!({"kind": "remove_assignment", "id": "wash"}),
        json!({"kind": "add_process_noise", "process_noise": {"drivers": ["W"],
               "diffusion": {"A": {"W": {"op": "constant", "value": 0.1}}}}}),
        json!({"kind": "remove_process_noise"}),
        json!({"kind": "set_covariate_imputation", "covariate": "WT",
               "imputation": {"smooth": {"curve": "log"}}}),
        json!({"kind": "set_block_level", "block": "IIV",
               "level": {"group": {"covariate": "SITE"}}}),
    ];
    let mut ops = ops;
    for value in wire {
        ops.push(serde_json::from_value(value.clone()).unwrap_or_else(|e| panic!("{value}: {e}")));
    }
    // One instance per variant: the schema's list of kinds is the instances' list of words.
    let schema = serde_json::to_value(schemars::schema_for!(TransformOperation)).unwrap();
    let mut kinds: Vec<String> = schema["oneOf"]
        .as_array()
        .unwrap()
        .iter()
        .map(|variant| {
            variant["properties"]["kind"]["const"]
                .as_str()
                .or_else(|| variant["properties"]["kind"]["enum"][0].as_str())
                .unwrap()
                .to_string()
        })
        .collect();
    kinds.sort();
    let mut words: Vec<String> = ops.iter().map(|op| op.word().to_string()).collect();
    words.sort();
    assert_eq!(words, kinds, "one instance per variant");
    for op in ops {
        let value = serde_json::to_value(&op).unwrap();
        assert_eq!(value["kind"], json!(op.word()));
        let back: TransformOperation = serde_json::from_value(value).unwrap();
        assert_eq!(back, op);
    }
}

#[test]
fn parameters_are_added_changed_and_removed_by_id() {
    let added = edit(
        &oral(),
        &[TransformOperation::AddParameter {
            id: "F".into(),
            value: 0.9,
            unit: "1".into(),
            domain: ParameterDomain::Bounded {
                lower: 0.0,
                upper: 1.0,
            },
            role: ParameterRole::Structural,
        }],
    );
    assert!(added.compiles);
    let doc: Value = serde_json::from_slice(&added.bytes).unwrap();
    let f = &doc["scientific_model"]["parameters"][5];
    assert_eq!(f["id"], json!("F"));
    assert_eq!(
        f["domain"],
        json!({"bounded": {"lower": 0.0, "upper": 1.0}})
    );
    assert_eq!(f["unit"], json!({"symbol": "1"}));
    assert!(refused(
        &oral(),
        &[TransformOperation::AddParameter {
            id: "ETA_CL".into(),
            value: 1.0,
            unit: "1".into(),
            domain: ParameterDomain::Real,
            role: ParameterRole::Structural,
        }]
    )
    .contains("`ETA_CL` is already declared"));

    let set = edit(
        &added.bytes,
        &[TransformOperation::SetParameter {
            id: "F".into(),
            value: None,
            unit: Some("%".into()),
            domain: Some(ParameterDomain::Positive),
        }],
    );
    let paths: Vec<&str> = set.diff.changes.iter().map(|c| c.path.as_str()).collect();
    assert_eq!(
        paths,
        [
            "scientific_model.parameters[id=F].domain",
            "scientific_model.parameters[id=F].unit.symbol"
        ]
    );
    assert!(refused(
        &added.bytes,
        &[TransformOperation::SetParameter {
            id: "F".into(),
            value: None,
            unit: None,
            domain: None,
        }]
    )
    .contains("names a value, a unit or a domain"));

    let removed = edit(
        &added.bytes,
        &[TransformOperation::RemoveParameter { id: "F".into() }],
    );
    assert!(removed.compiles);
    assert_eq!(removed.diff.changes.len(), 1);
    // Removing a parameter an expression reads is reported, not refused, under the load gate.
    let dangling = edit(
        &oral(),
        &[TransformOperation::RemoveParameter { id: "CL".into() }],
    );
    assert!(!dangling.compiles);
    assert!(dangling.compile_error.unwrap().contains("CL"));
    assert!(refused(
        &oral(),
        &[TransformOperation::RemoveParameter { id: "Q".into() }]
    )
    .contains("no population parameter `Q`"));
}

fn covariance(doc: &Value, block: usize) -> Vec<Vec<f64>> {
    serde_json::from_value(doc["scientific_model"]["random_effects"][block]["covariance"].clone())
        .unwrap()
}

#[test]
fn add_random_effect_grows_the_covariance_with_a_zero_row_and_column() {
    let out = edit(
        &oral(),
        &[TransformOperation::AddRandomEffect {
            effect: "ETA_F".into(),
            block: "IIV".into(),
            variance: 0.04,
        }],
    );
    assert!(out.compiles);
    let doc: Value = serde_json::from_slice(&out.bytes).unwrap();
    assert_eq!(
        doc["scientific_model"]["random_effects"][0]["effects"],
        json!(["ETA_CL", "ETA_V", "ETA_KA", "ETA_F"])
    );
    assert_eq!(
        covariance(&doc, 0),
        vec![
            vec![0.09, 0.01, 0.0, 0.0],
            vec![0.01, 0.09, 0.0, 0.0],
            vec![0.0, 0.0, 0.16, 0.0],
            vec![0.0, 0.0, 0.0, 0.04],
        ]
    );
    // A new block.
    let out = edit(
        &oral(),
        &[TransformOperation::AddRandomEffect {
            effect: "ETA_F".into(),
            block: "IIV2".into(),
            variance: 0.04,
        }],
    );
    let doc: Value = serde_json::from_slice(&out.bytes).unwrap();
    assert_eq!(
        doc["scientific_model"]["random_effects"][1],
        json!({"id": "IIV2", "effects": ["ETA_F"], "covariance": [[0.04]]})
    );
    assert!(refused(
        &oral(),
        &[TransformOperation::AddRandomEffect {
            effect: "ETA_CL".into(),
            block: "IIV".into(),
            variance: 0.04,
        }]
    )
    .contains("already declared"));
    assert!(refused(
        &oral(),
        &[TransformOperation::AddRandomEffect {
            effect: "ETA_F".into(),
            block: "IIV".into(),
            variance: 0.0,
        }]
    )
    .contains("positive and finite"));
    assert!(refused(
        &oral(),
        &[TransformOperation::AddRandomEffect {
            effect: "ETA_F".into(),
            block: "CL".into(),
            variance: 0.1,
        }]
    )
    .contains("not a random-effect block"));

    // A block declared by its factor grows its factor, and the product stays the covariance.
    let factored =
        fixture("validation/positive_definiteness/fixtures/near_singular_omega.factor.model.json");
    let before = load(&factored);
    let (block_index, block) = before["scientific_model"]["random_effects"]
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
        .find(|(_, b)| b.get("covariance_cholesky").is_some())
        .unwrap();
    let block_id = block["id"].as_str().unwrap().to_string();
    let l_before: Vec<Vec<f64>> =
        serde_json::from_value(block["covariance_cholesky"].clone()).unwrap();
    let out = edit(
        &factored,
        &[TransformOperation::AddRandomEffect {
            effect: "ETA_NEW".into(),
            block: block_id,
            variance: 0.25,
        }],
    );
    let doc: Value = serde_json::from_slice(&out.bytes).unwrap();
    let l_after: Vec<Vec<f64>> = serde_json::from_value(
        doc["scientific_model"]["random_effects"][block_index]["covariance_cholesky"].clone(),
    )
    .unwrap();
    let n = l_before.len();
    assert_eq!(l_after.len(), n + 1);
    for (i, row) in l_before.iter().enumerate() {
        assert_eq!(&l_after[i][..n], &row[..]);
        assert_eq!(l_after[i][n], 0.0);
    }
    assert_eq!(l_after[n][..n], vec![0.0; n][..]);
    assert_eq!(l_after[n][n], 0.5);
    assert!(out.compiles, "{:?}", out.compile_error);
}

#[test]
fn remove_random_effect_deletes_its_row_and_column_and_an_emptied_block() {
    let correlated = fixture("fixtures/two_compartment_iv_bolus_correlated_etas.model.json");
    let before = load(&correlated);
    let effects: Vec<String> =
        serde_json::from_value(before["scientific_model"]["random_effects"][0]["effects"].clone())
            .unwrap();
    let c_before = covariance(&before, 0);
    let k = 1;
    let out = edit(
        &correlated,
        &[TransformOperation::RemoveRandomEffect {
            effect: effects[k].clone(),
        }],
    );
    let doc: Value = serde_json::from_slice(&out.bytes).unwrap();
    let c_after = covariance(&doc, 0);
    assert_eq!(c_after.len(), c_before.len() - 1);
    for (i, row) in c_after.iter().enumerate() {
        let bi = if i < k { i } else { i + 1 };
        for (j, v) in row.iter().enumerate() {
            let bj = if j < k { j } else { j + 1 };
            assert_eq!(*v, c_before[bi][bj], "({i},{j})");
        }
    }
    // Removing every effect removes the block.
    let out = edit(
        &oral(),
        &[
            TransformOperation::RemoveRandomEffect {
                effect: "ETA_CL".into(),
            },
            TransformOperation::RemoveRandomEffect {
                effect: "ETA_V".into(),
            },
            TransformOperation::RemoveRandomEffect {
                effect: "ETA_KA".into(),
            },
        ],
    );
    let doc: Value = serde_json::from_slice(&out.bytes).unwrap();
    assert_eq!(doc["scientific_model"]["random_effects"], json!([]));
    assert!(!out.compiles);
    // An effect in a `same` group is refused by name.
    let same = fixture("fixtures/one_compartment_oral_iov_same.model.json");
    let doc = load(&same);
    let group = &doc["scientific_model"]["random_effects"]
        .as_array()
        .unwrap()
        .iter()
        .find(|b| b.get("same").is_some())
        .unwrap()["same"][0];
    let effect = group["source"][0].as_str().unwrap().to_string();
    assert!(
        refused(&same, &[TransformOperation::RemoveRandomEffect { effect }])
            .contains("`same` group")
    );
    assert!(refused(
        &oral(),
        &[TransformOperation::RemoveRandomEffect {
            effect: "ETA_Q".into()
        }]
    )
    .contains("no random effect `ETA_Q`"));
}

#[test]
fn individual_parameters_are_added_changed_and_removed_with_typed_expressions() {
    let expression: Expression = serde_json::from_value(json!({"op": "multiply", "args": [{"op": "fixed", "id": "CL"}, {"op": "constant", "value": 2.0}]})).unwrap();
    let out = edit(
        &oral(),
        &[
            TransformOperation::AddIndividual {
                id: "CL2_i".into(),
                unit: "L/h".into(),
                expression: expression.clone(),
            },
            TransformOperation::SetExpression {
                individual: "CL_i".into(),
                expression,
            },
        ],
    );
    assert!(out.compiles);
    let doc: Value = serde_json::from_slice(&out.bytes).unwrap();
    assert_eq!(
        doc["scientific_model"]["individual_parameters"][3]["id"],
        json!("CL2_i")
    );
    assert_eq!(
        doc["scientific_model"]["individual_parameters"][0]["expression"]["op"],
        json!("multiply")
    );
    let out = edit(
        &out.bytes,
        &[TransformOperation::RemoveIndividual { id: "CL2_i".into() }],
    );
    assert!(out.compiles);
    assert!(refused(
        &oral(),
        &[TransformOperation::RemoveIndividual { id: "Q_i".into() }]
    )
    .contains("no individual parameter `Q_i`"));
}

#[test]
fn set_component_replaces_the_single_component_and_refuses_two() {
    let mut component = load(&oral())["scientific_model"]["components"][0].clone();
    component["administration"] = json!("iv_bolus");
    component.as_object_mut().unwrap().remove("absorption_rate");
    let component = serde_json::from_value(component).unwrap();
    let out = edit(&oral(), &[TransformOperation::SetComponent { component }]);
    assert!(out.compiles, "{:?}", out.compile_error);
    let doc: Value = serde_json::from_slice(&out.bytes).unwrap();
    assert_eq!(
        doc["scientific_model"]["components"]
            .as_array()
            .unwrap()
            .len(),
        1
    );
    assert_eq!(
        doc["scientific_model"]["components"][0]["administration"],
        json!("iv_bolus")
    );
    assert_eq!(
        doc["capability_requirements"],
        json!(["iiv.lognormal", "pk.one_compartment", "route.iv_bolus"])
    );
    // Two components: the grammar executes one, so there is nothing to replace.
    let mut two = load(&oral());
    let first = two["scientific_model"]["components"][0].clone();
    two["scientific_model"]["components"]
        .as_array_mut()
        .unwrap()
        .push(first.clone());
    two["scientific_model"]["components"][1]["id"] = json!("PK2");
    let bytes = serde_json::to_vec(&two).unwrap();
    let component = serde_json::from_value(first).unwrap();
    assert!(
        refused(&bytes, &[TransformOperation::SetComponent { component }])
            .contains("declares 2 structural components")
    );
}

#[test]
fn endpoints_own_disjoint_residual_parameters_and_an_orphan_is_dropped() {
    let two =
        fixture("validation/multi_endpoint/fixtures/parent_metabolite_two_endpoint.model.json");
    let doc = load(&two);
    let mut third = doc["scientific_model"]["endpoints"][0].clone();
    third["id"] = json!("DV3");
    let first_id = doc["scientific_model"]["endpoints"][0]["id"]
        .as_str()
        .unwrap()
        .to_string();
    let endpoint = serde_json::from_value(third).unwrap();
    let message = refused(&two, &[TransformOperation::AddEndpoint { endpoint }]);
    assert!(
        message.contains(&format!("owned by endpoint `{first_id}`")),
        "{message}"
    );
    let residual_before = doc["scientific_model"]["parameters"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|p| p["role"] == "residual")
        .count();
    let out = edit(&two, &[TransformOperation::RemoveEndpoint { id: first_id }]);
    let after: Value = serde_json::from_slice(&out.bytes).unwrap();
    let residual_after = after["scientific_model"]["parameters"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|p| p["role"] == "residual")
        .count();
    assert!(
        residual_after < residual_before,
        "{residual_before} -> {residual_after}"
    );
    assert_eq!(
        after["scientific_model"]["endpoints"]
            .as_array()
            .unwrap()
            .len(),
        1
    );
    assert!(out.compiles, "{:?}", out.compile_error);
}

#[test]
fn a_dose_value_slot_is_set_and_cleared() {
    let out = edit(
        &oral(),
        &[TransformOperation::SetDoseValue {
            slot: DoseSlot::Bioavailability,
            source: DoseValueSource::Individual {
                id: mantra_types::SemanticId("Ka_i".into()),
            },
        }],
    );
    let doc: Value = serde_json::from_slice(&out.bytes).unwrap();
    assert_eq!(
        doc["scientific_model"]["dose_values"],
        json!({"bioavailability": {"source": "individual", "id": "Ka_i"}})
    );
    let cleared = edit(
        &out.bytes,
        &[TransformOperation::SetDoseValue {
            slot: DoseSlot::Bioavailability,
            source: DoseValueSource::Event,
        }],
    );
    let doc: Value = serde_json::from_slice(&cleared.bytes).unwrap();
    assert!(doc["scientific_model"].get("dose_values").is_none());
}

#[test]
fn the_typed_round_trip_changes_no_scientific_model() {
    let mut seen = 0;
    for file in model_files() {
        let bytes = std::fs::read(&file).unwrap();
        let Ok(before) = crate::package_document(&bytes, Gate::Load) else {
            continue;
        };
        seen += 1;
        let mut document = before.clone();
        crate::typed::with_package(&mut document, |_| Ok(())).unwrap();
        assert_eq!(
            document["scientific_model"],
            before["scientific_model"],
            "{}",
            file.display()
        );
    }
    assert!(seen >= 120);
}

#[test]
fn derived_capabilities_are_the_one_compartment_family_s_own_lists() {
    for path in [
        "fixtures/one_compartment_oral.model.json",
        "fixtures/one_compartment_oral_iov_same.model.json",
        "validation/basic/fixtures/simple_covariate.model.json",
        "validation/basic/fixtures/simple_initial.model.json",
    ] {
        let package = mantra_model::load_model_package(&fixture(path))
            .unwrap()
            .package;
        let mut committed = package.capability_requirements.clone();
        committed.sort();
        assert_eq!(
            crate::capabilities::derived_capability_requirements(&package),
            committed,
            "{path}"
        );
    }
}

#[test]
fn rename_reaches_every_position_and_round_trips() {
    let (failures, renames) = round_trip_every_rename(model_files());
    assert!(
        failures.is_empty(),
        "{} failures:\n{}",
        failures.len(),
        failures.join("\n")
    );
    assert!(renames >= 1000, "{renames}");
}

/// The example library (#236) round-trips too: it reads positions no fixture does (#407 found
/// `end_of_follow_up`).
#[test]
fn rename_round_trips_over_the_example_library() {
    let library = crate::test_support::examples().into_iter().map(|e| e.model);
    let (failures, renames) = round_trip_every_rename(library);
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    assert!(renames > 100, "{renames}");
}

/// Renames every declared id of every class in each package there and back, and returns what
/// failed (a refusal, a change in whether it compiles, a round trip that changed the package)
/// with the number of renames made.
fn round_trip_every_rename(
    files: impl IntoIterator<Item = std::path::PathBuf>,
) -> (Vec<String>, usize) {
    // Each package is independent: they are shared out over the execution layer's outer axis and
    // the failures sorted, so the result does not depend on the order they ran in (the test stays
    // in the check tier).
    let files: Vec<std::path::PathBuf> = files.into_iter().collect();
    let parts = mantra_exec::map_outer_items(mantra_exec::Axis::Candidate, None, &files, |file| {
        round_trip_files(std::slice::from_ref(file))
    })
    .unwrap();
    let renames = parts.iter().map(|(_, n)| n).sum();
    let mut failures: Vec<String> = parts.into_iter().flat_map(|(f, _)| f).collect();
    failures.sort();
    (failures, renames)
}

fn round_trip_files(files: &[std::path::PathBuf]) -> (Vec<String>, usize) {
    let classes = IdClass::ALL;
    let mut failures = Vec::new();
    let mut renames = 0;
    for file in files {
        let bytes = std::fs::read(file).unwrap();
        let Ok(before) = crate::package_document(&bytes, Gate::Load) else {
            continue;
        };
        let compiles = serde_json::from_value::<mantra_model::ModelPackage>(before.clone())
            .unwrap()
            .compile()
            .is_ok();
        for class in classes {
            for id in crate::rename::declared_in(&before, class) {
                let to = format!("{id}__r");
                let there = crate::apply_operations(
                    &bytes,
                    &[TransformOperation::Rename {
                        class,
                        from: id.clone(),
                        to: to.clone(),
                    }],
                    Gate::Load,
                );
                let there = match there {
                    Ok(t) => t,
                    Err(e) => {
                        failures.push(format!("{}: {class:?} {id}: {e}", file.display()));
                        continue;
                    }
                };
                if there.compiles != compiles {
                    failures.push(format!(
                        "{}: {class:?} {id}: compiles {} -> {}: {:?}",
                        file.display(),
                        compiles,
                        there.compiles,
                        there.compile_error
                    ));
                }
                let back = match crate::apply_operations(
                    &there.bytes,
                    &[TransformOperation::Rename {
                        class,
                        from: to,
                        to: id.clone(),
                    }],
                    Gate::Load,
                ) {
                    Ok(b) => b,
                    Err(e) => {
                        failures.push(format!("{}: {class:?} {id} back: {e}", file.display()));
                        continue;
                    }
                };
                let after: Value = serde_json::from_slice(&back.bytes).unwrap();
                if after != before {
                    failures.push(format!(
                        "{}: {class:?} {id}: the round trip changed the package",
                        file.display()
                    ));
                }
                renames += 1;
            }
        }
    }
    (failures, renames)
}

/// Every string of every committed package sits at a position the classifier knows (issue #407):
/// an unknown one would leave a rename short and the review's reader listings incomplete. The
/// covariate `end_of_follow_up` reads (#387) was one, and renaming that covariate was refused.
#[test]
fn every_string_of_every_committed_package_is_classified() {
    let library = crate::test_support::examples().into_iter().map(|e| e.model);
    for file in model_files().into_iter().chain(library) {
        let bytes = std::fs::read(&file).unwrap();
        let Ok(document) = crate::package_document(&bytes, Gate::Load) else {
            continue;
        };
        let unknown = crate::rename::unclassified_positions(&document);
        assert!(unknown.is_empty(), "{}: {unknown:?}", file.display());
    }
    let alectinib = crate::test_support::examples()
        .into_iter()
        .find(|e| e.slug == "joint-pk-tte-alectinib")
        .unwrap();
    let out = crate::apply_operations(
        &std::fs::read(alectinib.model).unwrap(),
        &[TransformOperation::Rename {
            class: IdClass::Covariate,
            from: "FU".into(),
            to: "FOLLOW_UP".into(),
        }],
        Gate::Load,
    )
    .unwrap();
    let renamed: Value = serde_json::from_slice(&out.bytes).unwrap();
    assert!(serde_json::to_string(&renamed)
        .unwrap()
        .contains(r#""end_of_follow_up":"FOLLOW_UP""#));
}

#[test]
fn rename_refuses_an_undeclared_or_taken_id_and_leaves_labels_alone() {
    assert!(refused(
        &oral(),
        &[TransformOperation::Rename {
            class: IdClass::Parameter,
            from: "Q".into(),
            to: "R".into()
        }]
    )
    .contains("declares no population parameter `Q`"));
    assert!(refused(
        &oral(),
        &[TransformOperation::Rename {
            class: IdClass::Parameter,
            from: "CL".into(),
            to: "ETA_V".into()
        }]
    )
    .contains("`ETA_V` is already a random effect"));
    assert!(refused(
        &oral(),
        &[TransformOperation::Rename {
            class: IdClass::Parameter,
            from: "CL".into(),
            to: "CL".into()
        }]
    )
    .contains("renamed to itself"));
    // A categorical label equal to a parameter id is a label, not the parameter.
    let mut doc = load(&oral());
    doc["scientific_model"]["individual_parameters"][0]["expression"] = json!({
        "op": "categorical_select", "covariate": "SEX", "cmp": "eq", "value": "CL",
        "then": {"op": "fixed", "id": "CL"}, "otherwise": {"op": "constant", "value": 1.0}
    });
    let bytes = serde_json::to_vec(&doc).unwrap();
    let out = edit(
        &bytes,
        &[TransformOperation::Rename {
            class: IdClass::Parameter,
            from: "CL".into(),
            to: "CLR".into(),
        }],
    );
    let after: Value = serde_json::from_slice(&out.bytes).unwrap();
    let expression = &after["scientific_model"]["individual_parameters"][0]["expression"];
    assert_eq!(expression["value"], json!("CL"));
    assert_eq!(expression["then"]["id"], json!("CLR"));
    assert_eq!(
        after["scientific_model"]["parameters"][0]["id"],
        json!("CLR")
    );
    // A string equal to the id at a position the walk does not classify refuses the rename.
    let mut doc = load(&oral());
    doc["scientific_model"]["parameters"][0]["mystery"] = json!("CL");
    let bytes = serde_json::to_vec(&doc).unwrap();
    let message = crate::rename::rename(
        &mut serde_json::from_slice(&bytes).unwrap(),
        IdClass::Parameter,
        "CL",
        "CLR",
    )
    .unwrap_err();
    assert!(
        message.contains("$.scientific_model.parameters[0].mystery")
            && message.contains("nothing was renamed"),
        "{message}"
    );
}

// ---- the branches the fixtures do not reach -----------------------------------------------------

#[test]
fn a_json_patch_moves_copies_tests_and_names_what_it_cannot_do() {
    let patch = |ops: Value| TransformOperation::JsonPatch {
        patch: ops.as_array().unwrap().clone(),
    };
    let out = edit(
        &oral(),
        &[patch(json!([
            {"op": "copy", "from": "/scientific_model/parameters/0", "path": "/scientific_model/parameters/-"},
            {"op": "replace", "path": "/scientific_model/parameters/5/id", "value": "CL2"},
            {"op": "move", "from": "/scientific_model/parameters/5", "path": "/scientific_model/parameters/0"},
            {"op": "test", "path": "/scientific_model/parameters/0/id", "value": "CL2"},
            {"op": "add", "path": "/extensions/note", "value": "x"},
            {"op": "remove", "path": "/extensions/note"}
        ]))],
    );
    let doc: Value = serde_json::from_slice(&out.bytes).unwrap();
    assert_eq!(doc["scientific_model"]["parameters"][0]["id"], json!("CL2"));
    assert_eq!(doc["scientific_model"]["parameters"][1]["id"], json!("CL"));
    for (ops, message) in [
        (json!([]), "the patch is empty"),
        (json!([{"op": "add", "value": 1}]), "has no path"),
        (
            json!([{"op": "add", "path": "/extensions/x"}]),
            "has no value",
        ),
        (
            json!([{"op": "move", "path": "/extensions/x"}]),
            "has no from",
        ),
        (
            json!([{"op": "copy", "from": "/nothing", "path": "/extensions/x"}]),
            "nothing at from",
        ),
        (
            json!([{"op": "test", "path": "/schema_version", "value": "no"}]),
            "test at `/schema_version` failed",
        ),
        (
            json!([{"op": "teleport", "path": "/x"}]),
            "unknown op `teleport`",
        ),
        (
            json!([{"op": "add", "path": "/scientific_model/parameters/9", "value": 1}]),
            "index 9 is out of range",
        ),
        (
            json!([{"op": "add", "path": "/scientific_model/parameters/x", "value": 1}]),
            "`x` is not an index",
        ),
        (
            json!([{"op": "remove", "path": "/scientific_model/parameters/9"}]),
            "index 9 is out of range",
        ),
        (
            json!([{"op": "remove", "path": "/scientific_model/parameters/x"}]),
            "`x` is not an index",
        ),
        (
            json!([{"op": "add", "path": "/schema_version/x", "value": 1}]),
            "the parent is a scalar",
        ),
        (
            json!([{"op": "remove", "path": "/schema_version/x"}]),
            "the parent is a scalar",
        ),
        (
            json!([{"op": "add", "path": "/schema_version/x/y", "value": 1}]),
            "is inside a scalar",
        ),
        (
            json!([{"op": "add", "path": "/scientific_model/parameters/9/id", "value": 1}]),
            "index 9 is out of range",
        ),
        (
            json!([{"op": "add", "path": "/nothing/x", "value": 1}]),
            "no member `nothing`",
        ),
        (
            json!([{"op": "add", "path": "no-slash", "value": 1}]),
            "is not a JSON pointer",
        ),
    ] {
        let message_found = refused(&oral(), &[patch(ops.clone())]);
        assert!(message_found.contains(message), "{ops}: {message_found}");
    }
}

#[test]
fn add_peripheral_reaches_a_mammillary_and_an_intravenous_component_and_refuses_the_rest() {
    let q = param("Q2", 1.0, "L/h");
    let v = param("V3", 10.0, "L");
    let two = fixture("fixtures/mammillary_two_compartment.model.json");
    let out = edit(
        &two,
        &[TransformOperation::AddPeripheral {
            individuals: None,
            clearance: q.clone(),
            volume: v.clone(),
        }],
    );
    let doc: Value = serde_json::from_slice(&out.bytes).unwrap();
    assert_eq!(
        doc["scientific_model"]["components"][0]["peripherals"]
            .as_array()
            .unwrap()
            .len(),
        2
    );
    assert!(out.compiles, "{:?}", out.compile_error);
    let iv = fixture("validation/basic/fixtures/simple_covariate.model.json");
    let out = edit(
        &iv,
        &[TransformOperation::AddPeripheral {
            individuals: None,
            clearance: q.clone(),
            volume: v.clone(),
        }],
    );
    let doc: Value = serde_json::from_slice(&out.bytes).unwrap();
    assert_eq!(
        doc["scientific_model"]["components"][0]["dosing"],
        json!({"mode": "direct", "route": "iv_bolus"})
    );
    assert!(out.compiles, "{:?}", out.compile_error);
    let mut routes = load(&oral());
    let component = &mut routes["scientific_model"]["components"][0];
    component.as_object_mut().unwrap().remove("administration");
    component.as_object_mut().unwrap().remove("absorption_rate");
    component["routes"] = json!({"iv": {}});
    let bytes = serde_json::to_vec(&routes).unwrap();
    assert!(refused(
        &bytes,
        &[TransformOperation::AddPeripheral {
            individuals: None,
            clearance: q.clone(),
            volume: v.clone()
        }]
    )
    .contains("does not carry"));
    let mut extra = load(&oral());
    extra["scientific_model"]["components"][0]["initial_state"] =
        json!({"Central": {"source": "literal", "value": 1.0}});
    let bytes = serde_json::to_vec(&extra).unwrap();
    assert!(refused(
        &bytes,
        &[TransformOperation::AddPeripheral {
            individuals: None,
            clearance: q.clone(),
            volume: v.clone()
        }]
    )
    .contains("does not carry"));
    let mut two_components = load(&oral());
    let first = two_components["scientific_model"]["components"][0].clone();
    two_components["scientific_model"]["components"]
        .as_array_mut()
        .unwrap()
        .push(first);
    let bytes = serde_json::to_vec(&two_components).unwrap();
    assert!(refused(
        &bytes,
        &[TransformOperation::AddPeripheral {
            individuals: None,
            clearance: q.clone(),
            volume: v.clone()
        }]
    )
    .contains("exactly one"));
    let generic = fixture("fixtures/one_compartment_iv_bolus_michaelis_menten.model.json");
    assert!(refused(
        &generic,
        &[TransformOperation::AddPeripheral {
            individuals: None,
            clearance: q,
            volume: v
        }]
    )
    .contains("generic_ode"));
}

#[test]
fn covariate_effects_come_in_three_forms_and_wrap_a_plain_expression() {
    let coefficient = |id: &str| param(id, 0.1, "1");
    for (form, word) in [
        (CovariateForm::Linear, "add"),
        (CovariateForm::Exponential, "exp"),
        (CovariateForm::Power, "pow"),
    ] {
        let out = edit(
            &oral(),
            &[TransformOperation::AddCovariateEffect {
                individual_parameter: "V_i".into(),
                covariate: "WT".into(),
                form,
                reference: 70.0,
                coefficient: coefficient("B"),
            }],
        );
        let doc: Value = serde_json::from_slice(&out.bytes).unwrap();
        let expression = &doc["scientific_model"]["individual_parameters"][1]["expression"];
        assert_eq!(expression["op"], json!("multiply"));
        assert_eq!(
            expression["args"].as_array().unwrap().last().unwrap()["op"],
            json!(word),
            "{form:?}"
        );
        assert!(out.compiles, "{form:?}: {:?}", out.compile_error);
    }
    assert!(refused(
        &oral(),
        &[TransformOperation::AddCovariateEffect {
            individual_parameter: "V_i".into(),
            covariate: "WT".into(),
            form: CovariateForm::Power,
            reference: 0.0,
            coefficient: coefficient("B"),
        }]
    )
    .contains("divides by its reference"));
    assert!(refused(
        &oral(),
        &[TransformOperation::AddCovariateEffect {
            individual_parameter: "Q_i".into(),
            covariate: "WT".into(),
            form: CovariateForm::Linear,
            reference: 1.0,
            coefficient: coefficient("B"),
        }]
    )
    .contains("no individual parameter `Q_i`"));
}

#[test]
fn random_effects_reach_the_factored_and_structured_blocks_and_their_refusals() {
    // A factored block drops its last effect exactly, and refuses one that is not last.
    let factored =
        fixture("validation/positive_definiteness/fixtures/near_singular_omega.factor.model.json");
    let doc = load(&factored);
    let block = doc["scientific_model"]["random_effects"]
        .as_array()
        .unwrap()
        .iter()
        .find(|b| b.get("covariance_cholesky").is_some())
        .unwrap();
    let effects: Vec<String> = serde_json::from_value(block["effects"].clone()).unwrap();
    let last = effects.last().unwrap().clone();
    let first = effects.first().unwrap().clone();
    if effects.len() > 1 {
        assert!(refused(
            &factored,
            &[TransformOperation::RemoveRandomEffect { effect: first }]
        )
        .contains("not its last"));
    }
    let out = edit(
        &factored,
        &[TransformOperation::RemoveRandomEffect { effect: last }],
    );
    let after: Value = serde_json::from_slice(&out.bytes).unwrap();
    let block_after = after["scientific_model"]["random_effects"]
        .as_array()
        .unwrap()
        .iter()
        .find(|b| b.get("covariance_cholesky").is_some());
    if let Some(block_after) = block_after {
        assert_eq!(
            block_after["covariance_cholesky"].as_array().unwrap().len(),
            effects.len() - 1
        );
    }
    // A block-diagonal structure gains a singleton group and loses an emptied one.
    let structured =
        fixture("validation/model_composition/fixtures/chain_three_monolith.model.json");
    let doc = load(&structured);
    let (index, block) = doc["scientific_model"]["random_effects"]
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
        .find(|(_, b)| b.get("structure").is_some())
        .unwrap();
    let groups_before = block["structure"]["blocks"].as_array().unwrap().len();
    let block_id = block["id"].as_str().unwrap().to_string();
    let out = edit(
        &structured,
        &[TransformOperation::AddRandomEffect {
            effect: "ETA_NEW".into(),
            block: block_id,
            variance: 0.1,
        }],
    );
    let after: Value = serde_json::from_slice(&out.bytes).unwrap();
    let groups = after["scientific_model"]["random_effects"][index]["structure"]["blocks"]
        .as_array()
        .unwrap();
    assert_eq!(groups.len(), groups_before + 1);
    assert_eq!(groups.last().unwrap(), &json!(["ETA_NEW"]));
    let out = edit(
        &out.bytes,
        &[TransformOperation::RemoveRandomEffect {
            effect: "ETA_NEW".into(),
        }],
    );
    let after: Value = serde_json::from_slice(&out.bytes).unwrap();
    assert_eq!(
        after["scientific_model"]["random_effects"][index]["structure"]["blocks"]
            .as_array()
            .unwrap()
            .len(),
        groups_before
    );
    // A lumped-IOV group eta is refused by name.
    let lumped = fixture("fixtures/one_compartment_oral_iov_lumped.model.json");
    let doc = load(&lumped);
    let eta = doc["scientific_model"]["iov_lumped"][0]["group_etas"][0]
        .as_str()
        .unwrap()
        .to_string();
    assert!(refused(
        &lumped,
        &[TransformOperation::RemoveRandomEffect { effect: eta }]
    )
    .contains("iov_lumped"));
    // A block whose covariance and effects disagree is refused rather than grown.
    let mut broken = load(&oral());
    broken["scientific_model"]["random_effects"][0]["covariance"] =
        json!([[0.09, 0.0], [0.0, 0.09]]);
    let bytes = serde_json::to_vec(&broken).unwrap();
    assert!(refused(
        &bytes,
        &[TransformOperation::AddRandomEffect {
            effect: "ETA_F".into(),
            block: "IIV".into(),
            variance: 0.1
        }]
    )
    .contains("covariance of order 2"));
    let mut broken = load(&oral());
    broken["scientific_model"]["random_effects"][0]["covariance_cholesky"] = json!([[0.3]]);
    let bytes = serde_json::to_vec(&broken).unwrap();
    assert!(refused(
        &bytes,
        &[TransformOperation::AddRandomEffect {
            effect: "ETA_F".into(),
            block: "IIV".into(),
            variance: 0.1
        }]
    )
    .contains("Cholesky factor of order 1"));
}

#[test]
fn every_dose_value_slot_is_reachable() {
    use mantra_types::SemanticId;
    let ops: Vec<TransformOperation> = [
        DoseSlot::Amount,
        DoseSlot::Rate,
        DoseSlot::Duration,
        DoseSlot::Lag,
        DoseSlot::Bioavailability,
    ]
    .into_iter()
    .map(|slot| TransformOperation::SetDoseValue {
        slot,
        source: DoseValueSource::Individual {
            id: SemanticId("Ka_i".into()),
        },
    })
    .collect();
    let out = edit(&oral(), &ops);
    let doc: Value = serde_json::from_slice(&out.bytes).unwrap();
    assert_eq!(
        doc["scientific_model"]["dose_values"]
            .as_object()
            .unwrap()
            .len(),
        5
    );
    let out = edit(
        &oral(),
        &[TransformOperation::SetDoseValue {
            slot: DoseSlot::Lag,
            source: DoseValueSource::Literal { value: 0.5 },
        }],
    );
    let doc: Value = serde_json::from_slice(&out.bytes).unwrap();
    assert_eq!(
        doc["scientific_model"]["dose_values"]["lag"],
        json!({"source": "literal", "value": 0.5})
    );
}

#[test]
fn set_residual_error_reaches_its_refusals() {
    assert!(refused(
        &oral(),
        &[TransformOperation::SetResidualError {
            endpoint: "DVX".into(),
            likelihood: json!({"kind": "additive_normal", "sigma_add": "SIGMA_ADD"}),
            new_parameters: vec![],
        }]
    )
    .contains("DVX"));
    assert!(refused(
        &oral(),
        &[TransformOperation::SetResidualError {
            endpoint: "DV".into(),
            likelihood: json!({"kind": "poisson"}),
            new_parameters: vec![],
        }]
    )
    .contains("poisson"));
    assert!(refused(
        &oral(),
        &[TransformOperation::SetCovariance {
            row: "ETA_CL".into(),
            column: "ETA_Q".into(),
            value: 0.0
        }]
    )
    .contains("ETA_Q"));
    let factored =
        fixture("validation/positive_definiteness/fixtures/near_singular_omega.factor.model.json");
    let doc = load(&factored);
    let block = doc["scientific_model"]["random_effects"]
        .as_array()
        .unwrap()
        .iter()
        .find(|b| b.get("covariance_cholesky").is_some())
        .unwrap();
    let effect = block["effects"][0].as_str().unwrap().to_string();
    assert!(refused(
        &factored,
        &[TransformOperation::SetCovariance {
            row: effect.clone(),
            column: effect,
            value: 0.5
        }]
    )
    .contains("is not declared by `covariance`; set its factor with json_patch"));
}

#[test]
fn every_fixture_renders_and_the_optional_sections_show() {
    let mut rendered = 0;
    for file in model_files() {
        let bytes = std::fs::read(&file).unwrap();
        let Ok(document) = crate::package_document(&bytes, Gate::Load) else {
            continue;
        };
        let package: mantra_model::ModelPackage = serde_json::from_value(document).unwrap();
        let text = crate::render::render(&package);
        assert!(
            text.starts_with(&format!("model {} (", package.scientific_model.id.0)),
            "{}",
            file.display()
        );
        assert_eq!(text, crate::render::render(&package), "{}", file.display());
        let described = crate::render::describe(&package);
        assert_eq!(
            described["package"]["scientific_model"]["id"],
            json!(package.scientific_model.id.0)
        );
        rendered += 1;
    }
    assert!(rendered >= 120);
    let same = fixture("fixtures/one_compartment_oral_iov_same.model.json");
    let package = mantra_model::load_model_package(&same).unwrap().package;
    let text = crate::render::render(&package);
    assert!(
        text.contains("    same: ") && text.contains("(subject)"),
        "{text}"
    );
    let occasion = fixture("fixtures/one_compartment_oral_iov_formulation.model.json");
    let package = mantra_model::load_model_package(&occasion).unwrap().package;
    assert!(crate::render::render(&package).contains("(occasion)"));
    let lumped = fixture("fixtures/one_compartment_oral_iov_lumped_and_occasion_block.model.json");
    let package = mantra_model::load_model_package(&lumped).unwrap().package;
    let text = crate::render::render(&package);
    assert!(text.contains("\niov_lumped\n"), "{text}");
    let five = fixture("fixtures/mammillary_five_compartment.model.json");
    let package = mantra_model::load_model_package(&five).unwrap().package;
    let text = crate::render::render(&package);
    assert!(
        text.contains("\nnotices (") && text.contains("inferred_matrix_exponential_backend"),
        "{text}"
    );
    let structured =
        fixture("validation/model_composition/fixtures/chain_three_monolith.model.json");
    let package = mantra_model::load_model_package(&structured)
        .unwrap()
        .package;
    let text = crate::render::render(&package);
    assert!(text.contains("    structure: "), "{text}");
    // A package that does not compile says why, with no hash.
    let skeleton: mantra_model::ModelPackage = serde_json::from_value(json!({
        "schema_version": mantra_model::MODEL_PACKAGE_SCHEMA,
        "scientific_model": {"id": "empty", "parameters": [], "random_effects": [], "individual_parameters": [], "components": [], "endpoints": []},
        "data_bindings": [], "capability_requirements": [], "extensions": {}
    })).unwrap();
    let text = crate::render::render(&skeleton);
    assert!(
        text.contains("compiles: no") && !text.contains("semantic hash"),
        "{text}"
    );
    let described = crate::render::describe(&skeleton);
    assert_eq!(described["compiles"], json!(false));
    assert_eq!(described["semantic_hash"], Value::Null);
}

#[test]
fn the_text_form_reads_scalar_lists_and_names_a_bad_scalar() {
    use crate::expression_text::{parse_value, Declarations};
    let d = Declarations::default();
    let value = parse_value("linear_algebra(function=solve, n=2, matrix=[1.0, 2.0, 3.0, 4.0], vector=[1.0, -1.0], index=0)", &d).unwrap();
    assert_eq!(value["vector"][1], json!({"op": "constant", "value": -1.0}));
    let value = parse_value("constant(3.0)", &d).unwrap();
    assert_eq!(value, json!({"op": "constant", "value": 3.0}));
    let err = parse_value("summary(+)", &d).unwrap_err();
    assert!(
        err.message
            .contains("expected a number, a word, a string or a list"),
        "{err}"
    );
    let err = parse_value("fixed(\"a b\")", &d).unwrap();
    assert_eq!(err["id"], json!("a b"));
    assert_eq!(
        crate::expression_text::print_value(&json!({"op": "fixed", "id": "a b"}), &d),
        "fixed(\"a b\")"
    );
    assert_eq!(
        crate::expression_text::print_value(&json!({"op": "teleport", "x": 1}), &d),
        "{\"op\":\"teleport\",\"x\":1}"
    );
    let err = parse_value("exp(", &d).unwrap_err();
    assert!(err.message.contains("expected an expression"), "{err}");
    let err = parse_value("1e", &d).unwrap_err();
    assert!(
        err.column == 1 || err.message.contains("unexpected"),
        "{err}"
    );
    let err = parse_value("\"a\\", &d).unwrap_err();
    assert!(err.message.contains("unterminated"), "{err}");
}

#[test]
fn rename_classes_have_words_and_a_dangling_result_is_refused() {
    for class in IdClass::ALL {
        assert!(!class.word().is_empty());
    }
    assert!(refused(
        &oral(),
        &[TransformOperation::Rename {
            class: IdClass::State,
            from: "Central".into(),
            to: "C".into()
        }]
    )
    .contains("declares no state"));
    let generic = fixture("fixtures/one_compartment_iv_bolus_michaelis_menten.model.json");
    let out = edit(
        &generic,
        &[TransformOperation::Rename {
            class: IdClass::State,
            from: "Central".into(),
            to: "Amount".into(),
        }],
    );
    assert!(out.compiles, "{:?}", out.compile_error);
    let doc: Value = serde_json::from_slice(&out.bytes).unwrap();
    assert_eq!(
        doc["scientific_model"]["endpoints"][0]["prediction"]["compartment"]["id"],
        json!("Amount")
    );
}

fn per_dose_rule() -> mantra_model::OccasionRule {
    serde_json::from_value(json!({
        "trigger": {"kind": "dose"},
        "sharing": {"mode": "independent"},
        "before_first_boundary": "own_occasion"
    }))
    .unwrap()
}

#[test]
fn add_iov_lumped_adds_tied_occasion_etas_that_compile_to_a_lumped_plan() {
    let out = edit(
        &oral(),
        &[TransformOperation::AddIovLumped {
            effects: None,
            id: "CL_IOV".into(),
            individual_parameter: "CL_i".into(),
            block: "IIV".into(),
            rule: per_dose_rule(),
            max_groups: 3,
            variance: 0.03,
        }],
    );
    assert!(out.compiles, "{:?}", out.compile_error);
    let doc: Value = serde_json::from_slice(&out.bytes).unwrap();
    let block = &doc["scientific_model"]["random_effects"][0];
    assert_eq!(
        block["effects"],
        json!([
            "ETA_CL",
            "ETA_V",
            "ETA_KA",
            "CL_IOV_OCC1",
            "CL_IOV_OCC2",
            "CL_IOV_OCC3"
        ])
    );
    assert_eq!(
        block["same"],
        json!([{"source": ["CL_IOV_OCC1"], "replicas": [["CL_IOV_OCC2"], ["CL_IOV_OCC3"]]}])
    );
    let cov = covariance(&doc, 0);
    for (k, row) in cov.iter().enumerate().skip(3) {
        for (j, cell) in row.iter().enumerate() {
            assert_eq!(*cell, if j == k { 0.03 } else { 0.0 }, "({k}, {j})");
        }
    }
    let declaration = &doc["scientific_model"]["iov_lumped"][0];
    assert_eq!(declaration["id"], "CL_IOV");
    assert_eq!(declaration["parameter"], "CL_i");
    assert_eq!(declaration["max_groups"], 3);
    assert_eq!(
        declaration["group_etas"],
        json!(["CL_IOV_OCC1", "CL_IOV_OCC2", "CL_IOV_OCC3"])
    );
    // The parameter keeps its subject effect and gains the sum of the occasion etas.
    let expression = doc["scientific_model"]["individual_parameters"]
        .as_array()
        .unwrap()
        .iter()
        .find(|p| p["id"] == "CL_i")
        .unwrap()["expression"]
        .to_string();
    for id in ["ETA_CL", "CL_IOV_OCC1", "CL_IOV_OCC2", "CL_IOV_OCC3"] {
        assert!(expression.contains(id), "{expression}");
    }
    let plan = mantra_model::load_model_package(&out.bytes)
        .unwrap()
        .package
        .compile()
        .unwrap();
    assert_eq!(plan.iov_lumped.len(), 1);
    assert!(
        plan.occasion_block.is_none(),
        "lumped etas are subject-level"
    );
    // One occasion group is no inter-occasion variability, and a second declaration of the same
    // id is refused.
    let error = apply_operations(
        &oral(),
        &[TransformOperation::AddIovLumped {
            effects: None,
            id: "CL_IOV".into(),
            individual_parameter: "CL_i".into(),
            block: "IIV".into(),
            rule: per_dose_rule(),
            max_groups: 1,
            variance: 0.03,
        }],
    )
    .unwrap_err();
    assert!(
        error.message.contains("at least two occasion groups"),
        "{error}"
    );
    let op = TransformOperation::AddIovLumped {
        effects: None,
        id: "CL_IOV".into(),
        individual_parameter: "CL_i".into(),
        block: "IIV".into(),
        rule: per_dose_rule(),
        max_groups: 2,
        variance: 0.03,
    };
    let value = serde_json::to_value(&op).unwrap();
    assert_eq!(value["kind"], "add_iov_lumped");
    assert_eq!(
        serde_json::from_value::<TransformOperation>(value).unwrap(),
        op
    );
}

/// The pairs of `block`'s effects whose covariance a fit of the package estimates.
fn free_covariances(bytes: &[u8]) -> Vec<(String, String)> {
    let plan = mantra_model::load_model_package(bytes)
        .unwrap()
        .package
        .compile()
        .unwrap();
    let free = plan.omega_free_indices();
    let name = |i: usize| plan.eta_ids[free[i]].0.clone();
    plan.omega_free_coordinate_entries()
        .into_iter()
        .filter(|(i, j)| i != j)
        .map(|(i, j)| (name(i.min(j)), name(i.max(j))))
        .collect()
}

/// Issue #506: with the block dense, the first occasion's eta covaried with the subject effects and
/// the tied later ones could not. Checking the later ones alone would have passed.
#[test]
fn no_occasion_eta_of_add_iov_lumped_covaries_with_anything() {
    let lumped = |id: &str, individual: &str, block: &str| TransformOperation::AddIovLumped {
        effects: None,
        id: id.into(),
        individual_parameter: individual.into(),
        block: block.into(),
        rule: per_dose_rule(),
        max_groups: 3,
        variance: 0.03,
    };
    let before = free_covariances(&oral());
    assert_eq!(before.len(), 3, "the subject block is dense: {before:?}");
    let structured = TransformOperation::SetBlockStructure {
        block: "IIV".into(),
        structure: Some(
            serde_json::from_value(json!({
                "kind": "block_diagonal", "blocks": [["ETA_CL", "ETA_V", "ETA_KA"]]
            }))
            .unwrap(),
        ),
    };
    // On a dense block, on one that declares a structure, for two parameters, and in a block the
    // operation makes: the subject effects keep what they had and nothing is added.
    let dense = edit(&oral(), &[lumped("CL_IOV", "CL_i", "IIV")]);
    let declared = edit(&oral(), &[structured, lumped("CL_IOV", "CL_i", "IIV")]);
    let two = [
        lumped("CL_IOV", "CL_i", "IIV"),
        lumped("V_IOV", "V_i", "IIV"),
    ];
    assert_eq!(free_covariances(&dense.bytes), before);
    assert!(dense.bytes == declared.bytes, "one structure either way");
    assert_eq!(free_covariances(&edit(&oral(), &two).bytes), before);
    let apart = edit(&oral(), &[lumped("CL_IOV", "CL_i", "IOV")]);
    let doc: Value = serde_json::from_slice(&apart.bytes).unwrap();
    assert_eq!(
        doc["scientific_model"]["random_effects"][1]["structure"]["blocks"],
        json!([["CL_IOV_OCC1"], ["CL_IOV_OCC2"], ["CL_IOV_OCC3"]])
    );
}

#[test]
fn add_occasion_effect_declares_an_occasion_block_that_compiles() {
    let out = edit(
        &oral(),
        &[TransformOperation::AddOccasionEffect {
            effect: "KAPPA_CL".into(),
            block: "IOV".into(),
            individual_parameter: "CL_i".into(),
            rule: per_dose_rule(),
            variance: 0.04,
        }],
    );
    assert!(out.compiles, "{:?}", out.compile_error);
    let doc: Value = serde_json::from_slice(&out.bytes).unwrap();
    let block = &doc["scientific_model"]["random_effects"][1];
    assert_eq!(block["id"], "IOV");
    assert_eq!(block["effects"], json!(["KAPPA_CL"]));
    assert_eq!(block["covariance"], json!([[0.04]]));
    assert_eq!(
        block["level"]["occasion"],
        serde_json::to_value(per_dose_rule()).unwrap()
    );
    let expression = doc["scientific_model"]["individual_parameters"]
        .as_array()
        .unwrap()
        .iter()
        .find(|p| p["id"] == "CL_i")
        .unwrap()["expression"]
        .to_string();
    assert!(
        expression.contains("ETA_CL") && expression.contains("KAPPA_CL"),
        "{expression}"
    );
    let plan = mantra_model::load_model_package(&out.bytes)
        .unwrap()
        .package
        .compile()
        .unwrap();
    assert!(plan.occasion_block.is_some());
    assert_eq!(plan.kappa_dimension(), 1);
    // A second effect joins the block under the same rule; another rule is refused.
    let two = edit(
        &out.bytes,
        &[TransformOperation::AddOccasionEffect {
            effect: "KAPPA_V".into(),
            block: "IOV".into(),
            individual_parameter: "V_i".into(),
            rule: per_dose_rule(),
            variance: 0.02,
        }],
    );
    let doc: Value = serde_json::from_slice(&two.bytes).unwrap();
    assert_eq!(
        doc["scientific_model"]["random_effects"][1]["effects"],
        json!(["KAPPA_CL", "KAPPA_V"])
    );
    let mut other_rule = per_dose_rule();
    other_rule.before_first_boundary = serde_json::from_value(json!("reject")).unwrap();
    let error = refused(
        &out.bytes,
        &[TransformOperation::AddOccasionEffect {
            effect: "KAPPA_V".into(),
            block: "IOV".into(),
            individual_parameter: "V_i".into(),
            rule: other_rule,
            variance: 0.02,
        }],
    );
    assert!(
        error.contains("not an occasion-level block under the given rule"),
        "{error}"
    );
}

fn coefficient(id: &str) -> NewParameter {
    NewParameter {
        id: id.into(),
        value: 0.0,
        unit: "1".into(),
        domain: "real".into(),
    }
}

fn add_term(
    term: CovariateTerm,
    entry: EffectEntry,
    ids: &[&str],
) -> Result<Transformed, TransformError> {
    apply_operations(
        &oral(),
        &[TransformOperation::AddCovariateTerm {
            individual_parameter: "CL_i".into(),
            covariate: "WT".into(),
            term,
            entry,
            coefficients: ids.iter().map(|id| coefficient(id)).collect(),
        }],
    )
}

/// Issue #85: each term compiles with its coefficients, enters as declared, and carries exactly
/// the coefficients its functions need.
#[test]
fn a_covariate_term_adds_its_coefficients_and_enters_as_declared() {
    let spline = CovariateTerm::RestrictedCubicSpline {
        chart: CovariateChart::Log,
        knots: vec![3.9, 4.25, 4.6],
        reference: 70.0,
    };
    let out = add_term(spline.clone(), EffectEntry::Multiplicative, &["S1", "S2"]).unwrap();
    assert!(out.compile_error.is_none(), "{:?}", out.compile_error);
    let package: Value = serde_json::from_slice(&out.bytes).unwrap();
    let args = package["scientific_model"]["individual_parameters"][0]["expression"]["args"]
        .as_array()
        .unwrap();
    let factor = args.last().unwrap();
    assert_eq!(factor["op"], "exp");
    assert_eq!(factor["arg"]["op"], "add");
    assert_eq!(factor["arg"]["args"].as_array().unwrap().len(), 2);
    for id in ["S1", "S2"] {
        let parameter = package["scientific_model"]["parameters"]
            .as_array()
            .unwrap()
            .iter()
            .find(|p| p["id"] == id)
            .unwrap();
        assert_eq!(parameter["value"], 0.0);
        assert_eq!(parameter["domain"], "real");
    }
    let refused = add_term(spline, EffectEntry::Multiplicative, &["S1"]).unwrap_err();
    assert!(refused.message.contains("2 coefficient"), "{refused}");

    let additive = add_term(
        CovariateTerm::Linear {
            chart: CovariateChart::Identity,
            reference: 70.0,
        },
        EffectEntry::Additive,
        &["B"],
    )
    .unwrap();
    let package: Value = serde_json::from_slice(&additive.bytes).unwrap();
    assert_eq!(
        package["scientific_model"]["individual_parameters"][0]["expression"]["op"],
        "add"
    );
}

/// The term's numbers vanish at the reference, the spline is linear beyond its boundary knots,
/// and repeated fractional-polynomial powers take a further `ln x`.
#[test]
fn a_terms_functions_vanish_at_the_reference_and_the_spline_is_natural() {
    let spline = CovariateTerm::RestrictedCubicSpline {
        chart: CovariateChart::Identity,
        knots: vec![1.0, 2.0, 4.0, 7.0],
        reference: 3.0,
    };
    let at = |term: &CovariateTerm, c: f64| term_functions(term, &TermValue::Numeric(c)).unwrap();
    assert!(at(&spline, 3.0).iter().all(|v| v.abs() < 1e-15));
    // Beyond the last knot every function is linear: equal second differences of zero.
    for k in 0..3 {
        let second = at(&spline, 9.0)[k] - 2.0 * at(&spline, 10.0)[k] + at(&spline, 11.0)[k];
        assert!(second.abs() < 1e-10, "function {k}: {second}");
        let before = at(&spline, -3.0)[k] - 2.0 * at(&spline, -2.0)[k] + at(&spline, -1.0)[k];
        assert!(before.abs() < 1e-12, "function {k}: {before}");
    }
    let fp = CovariateTerm::FractionalPolynomial {
        powers: vec![0.5, 0.5],
        reference: 70.0,
    };
    let values = at(&fp, 140.0);
    let x = 2.0_f64;
    assert!((values[0] - (x.sqrt() - 1.0)).abs() < 1e-14);
    assert!((values[1] - x.sqrt() * mantra_types::math::ln(x)).abs() < 1e-14);
    assert!(at(&fp, 70.0).iter().all(|v| v.abs() < 1e-15));
    assert!(term_functions(&fp, &TermValue::Numeric(-1.0)).is_none());
    let logit = CovariateTerm::Linear {
        chart: CovariateChart::Logit {
            lower: 0.0,
            upper: 100.0,
        },
        reference: 50.0,
    };
    assert!(at(&logit, 50.0)[0].abs() < 1e-15);
    assert!(term_functions(&logit, &TermValue::Numeric(100.0)).is_none());
    let contrasts = CovariateTerm::TreatmentContrasts {
        levels: vec!["a".into(), "b".into(), "c".into()],
        reference_level: "b".into(),
    };
    assert_eq!(contrasts.coefficient_count(), 2);
    assert_eq!(
        term_functions(&contrasts, &TermValue::Level("c".into())).unwrap(),
        vec![0.0, 1.0]
    );
    assert_eq!(
        term_functions(&contrasts, &TermValue::Level("b".into())).unwrap(),
        vec![0.0, 0.0]
    );
}

/// What a term cannot express is refused by name, before anything is added.
#[test]
fn a_covariate_term_outside_its_domain_is_refused() {
    let cases = [
        (
            CovariateTerm::Linear {
                chart: CovariateChart::Log,
                reference: 0.0,
            },
            "outside the domain",
        ),
        (
            CovariateTerm::RestrictedCubicSpline {
                chart: CovariateChart::Identity,
                knots: vec![1.0, 1.0, 2.0],
                reference: 1.5,
            },
            "increasing",
        ),
        (
            CovariateTerm::FractionalPolynomial {
                powers: vec![1.0],
                reference: -2.0,
            },
            "divides by its reference",
        ),
        (
            CovariateTerm::TreatmentContrasts {
                levels: vec!["a".into(), "b".into()],
                reference_level: "z".into(),
            },
            "not one of",
        ),
    ];
    for (term, words) in cases {
        let ids: Vec<String> = (0..term.coefficient_count().max(1))
            .map(|i| format!("K{i}"))
            .collect();
        let ids: Vec<&str> = ids.iter().map(String::as_str).collect();
        let refused = add_term(term, EffectEntry::Multiplicative, &ids).unwrap_err();
        assert!(refused.message.contains(words), "{refused}");
    }
}

/// Issue #299: a term enters a bounded-variability parameter on its chart, through the
/// declaration, and the parameter's expression stays `fixed(population)`; every other pairing of
/// entry and parameter is refused by name.
#[test]
fn a_covariate_term_enters_a_bounded_parameter_on_its_chart() {
    let bounded = std::fs::read(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../fixtures/one_compartment_oral_bounded_iiv.model.json"
    ))
    .unwrap();
    let term = |entry| TransformOperation::AddCovariateTerm {
        individual_parameter: "Ka_i".into(),
        covariate: "WT".into(),
        term: CovariateTerm::Linear {
            chart: CovariateChart::Log,
            reference: 70.0,
        },
        entry,
        coefficients: vec![coefficient("THETA_WT_KA")],
    };
    let out = apply_operations(&bounded, &[term(EffectEntry::Chart)]).unwrap();
    let package: Value = serde_json::from_slice(&out.bytes).unwrap();
    let model = &package["scientific_model"];
    let ka = model["individual_parameters"]
        .as_array()
        .unwrap()
        .iter()
        .find(|p| p["id"] == "Ka_i")
        .unwrap();
    assert_eq!(ka["expression"], json!({"op": "fixed", "id": "Ka"}));
    let declaration = model["bounded_variability"]
        .as_array()
        .unwrap()
        .iter()
        .find(|d| d["parameter"] == "Ka_i")
        .unwrap();
    assert_eq!(declaration["chart_terms"].as_array().unwrap().len(), 1);
    let refused = apply_operations(&bounded, &[term(EffectEntry::Multiplicative)]).unwrap_err();
    assert!(refused.message.contains("entry: chart"), "{refused}");
    let plain = apply_operations(
        &oral(),
        &[TransformOperation::AddCovariateTerm {
            individual_parameter: "CL_i".into(),
            covariate: "WT".into(),
            term: CovariateTerm::Linear {
                chart: CovariateChart::Log,
                reference: 70.0,
            },
            entry: EffectEntry::Chart,
            coefficients: vec![coefficient("THETA_WT_CL")],
        }],
    )
    .unwrap_err();
    assert!(plain.message.contains("no bounded_variability"), "{plain}");
}

/// Issue #98: `relate_parameters` declares the auxiliary with the domain, unit and value the
/// relation needs; a later value of a member completes the relation; incompatible values are
/// refused; `remove_relation` leaves the dependent free and takes the auxiliary with it.
#[test]
fn a_relation_is_declared_with_its_derived_auxiliary_and_kept_satisfied() {
    use mantra_model::parameter_relations::{RelationForm, RelationKind};
    let reference = edit(
        &oral(),
        &[TransformOperation::AddParameter {
            id: "KA_REF".into(),
            value: 0.8,
            unit: "1/h".into(),
            domain: mantra_model::ParameterDomain::Positive,
            role: mantra_model::ParameterRole::Structural,
        }],
    );
    let relate = |kind, form| TransformOperation::RelateParameters {
        id: "R".into(),
        relation: kind,
        dependent: vec!["Ka".into()],
        source: vec!["KA_REF".into()],
        block: None,
        auxiliary: Some("D".into()),
        form,
    };
    let related = edit(
        &reference.bytes,
        &[relate(RelationKind::Gt, Some(RelationForm::Ratio))],
    );
    assert!(related.compiles, "{:?}", related.compile_error);
    let document: Value = serde_json::from_slice(&related.bytes).unwrap();
    let parameter = |document: &Value, id: &str| -> Value {
        document["scientific_model"]["parameters"]
            .as_array()
            .unwrap()
            .iter()
            .find(|p| p["id"] == id)
            .cloned()
            .unwrap_or(Value::Null)
    };
    let d = parameter(&document, "D");
    assert_eq!(d["domain"], json!("positive"));
    assert_eq!(d["unit"]["symbol"], json!("1"));
    assert!((d["value"].as_f64().unwrap() - 0.5).abs() < 1e-15);
    // No form where a positive ordering admits two; a dependent below a `gt` source.
    assert!(refused(&reference.bytes, &[relate(RelationKind::Gt, None)]).contains("form"));
    assert!(refused(
        &reference.bytes,
        &[relate(RelationKind::Lt, Some(RelationForm::Ratio))]
    )
    .contains("outside its positive domain"));
    // Moving the source writes the dependent.
    let moved = edit(
        &related.bytes,
        &[TransformOperation::SetInitial {
            parameter: "KA_REF".into(),
            value: 1.0,
        }],
    );
    let document: Value = serde_json::from_slice(&moved.bytes).unwrap();
    assert!((parameter(&document, "Ka")["value"].as_f64().unwrap() - 1.5).abs() < 1e-15);
    // Removing the relation keeps Ka's value and drops D.
    let removed = edit(
        &moved.bytes,
        &[TransformOperation::RemoveRelation { id: "R".into() }],
    );
    let document: Value = serde_json::from_slice(&removed.bytes).unwrap();
    assert!(parameter(&document, "D").is_null());
    assert!(document["scientific_model"]
        .get("parameter_relations")
        .is_none());
    assert!(removed.compiles);
}

fn split_cl(classes: &[&str], values: &[f64]) -> TransformOperation {
    TransformOperation::AddPopulationMixture {
        id: "COHORT".into(),
        classes: classes.iter().map(|c| c.to_string()).collect(),
        weights: mantra_model::MixtureWeights::Fit {
            initial: vec![1.0 / classes.len() as f64; classes.len()],
        },
        split: vec![MixtureSplit {
            ids: None,
            parameter: "CL".into(),
            values: values.to_vec(),
        }],
    }
}

#[test]
fn a_mixture_splits_a_parameter_per_class_and_removing_it_keeps_one_class() {
    // Issue #176: a mixture's class count is a tuning axis, written by typed operations.
    let base = fixture("validation/basic/fixtures/simple_initial.model.json");
    let two = apply_operations(&base, &[split_cl(&["SLOW", "FAST"], &[2.0, 8.0])]).unwrap();
    let model: Value = serde_json::from_slice(&two.bytes).unwrap();
    let ids: Vec<&str> = model["scientific_model"]["parameters"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|p| p["id"].as_str())
        .collect();
    assert!(ids.contains(&"CL_SLOW") && ids.contains(&"CL_FAST") && !ids.contains(&"CL"));
    assert_eq!(
        model["scientific_model"]["population_mixture"]["id"],
        "COHORT"
    );
    let text = model["scientific_model"]["individual_parameters"].to_string();
    assert!(text.contains("mixture_select") && text.contains("CL_FAST"));
    let three = apply_operations(&base, &[split_cl(&["A", "B", "C"], &[2.0, 4.0, 8.0])]).unwrap();
    let model: Value = serde_json::from_slice(&three.bytes).unwrap();
    assert_eq!(
        model["scientific_model"]["population_mixture"]["classes"]
            .as_array()
            .unwrap()
            .len(),
        3
    );

    // Removing it keeps the named class's branch and drops what only the others read.
    let one = apply_operations(
        &two.bytes,
        &[TransformOperation::RemovePopulationMixture {
            keep: "FAST".into(),
        }],
    )
    .unwrap();
    let model: Value = serde_json::from_slice(&one.bytes).unwrap();
    assert!(model["scientific_model"]["population_mixture"].is_null());
    let text = serde_json::to_string(&model["scientific_model"]).unwrap();
    assert!(
        text.contains("CL_FAST") && !text.contains("CL_SLOW") && !text.contains("mixture_select")
    );
    let fixture_model =
        fixture("validation/population_mixture/fixtures/two_class_recovery.model.json");
    let kept = apply_operations(
        &fixture_model,
        &[TransformOperation::RemovePopulationMixture {
            keep: "SLOW".into(),
        }],
    )
    .unwrap();
    let text = String::from_utf8(kept.bytes).unwrap();
    assert!(
        text.contains("CL_SLOW")
            && !text.contains("CL_FAST")
            && !text.contains("mixture_condition")
    );
}

#[test]
fn mixture_operations_refuse_by_name_what_they_cannot_write() {
    let base = fixture("validation/basic/fixtures/simple_initial.model.json");
    let refused = |source: &[u8], op: TransformOperation, says: &str| {
        let error = apply_operations(source, &[op]).unwrap_err().to_string();
        assert!(error.contains(says), "{error}");
    };
    refused(&base, split_cl(&["ONLY"], &[1.0]), "at least two");
    refused(
        &base,
        split_cl(&["A", "B"], &[1.0]),
        "1 values for 2 classes",
    );
    refused(
        &base,
        TransformOperation::AddPopulationMixture {
            id: "COHORT".into(),
            classes: vec!["A".into(), "B".into()],
            weights: mantra_model::MixtureWeights::Fixed {
                values: vec![0.5, 0.5],
            },
            split: vec![MixtureSplit {
                ids: None,
                parameter: "NOPE".into(),
                values: vec![1.0, 2.0],
            }],
        },
        "no population parameter `NOPE`",
    );
    let two = apply_operations(&base, &[split_cl(&["A", "B"], &[2.0, 8.0])]).unwrap();
    refused(
        &two.bytes,
        split_cl(&["C", "D"], &[1.0, 2.0]),
        "already has a population mixture",
    );
    refused(
        &two.bytes,
        TransformOperation::RemovePopulationMixture { keep: "Z".into() },
        "no class `Z`",
    );
    refused(
        &base,
        TransformOperation::RemovePopulationMixture { keep: "A".into() },
        "no population mixture",
    );
}

#[test]
fn an_empty_list_a_result_that_does_not_compile_and_a_no_op_edit_are_refused_by_name() {
    let empty = apply_operations(&oral(), &[]).unwrap_err();
    assert_eq!(
        empty.message,
        "a transformation names at least one operation"
    );
    assert_eq!(empty.operation, None);
    assert!(!empty.is_no_op());

    // Without its only endpoint a model is no revision (the revision gate validates it), but it
    // is a file edit, which reports that the result does not compile.
    let remove = [TransformOperation::RemoveEndpoint { id: "DV".into() }];
    let refused = apply_operations(&oral(), &remove).unwrap_err();
    assert!(
        refused
            .message
            .starts_with("the transformed package does not load: "),
        "{refused}"
    );
    assert!(!refused.is_no_op());
    let edited = crate::apply_operations(&oral(), &remove, Gate::Load).unwrap();
    assert!(!edited.compiles && edited.compile_error.is_some());

    // A no-op is named for its gate, and is the one refusal `is_no_op` recognizes.
    let same = [TransformOperation::SetInitial {
        parameter: "CL".into(),
        value: 4.0,
    }];
    let revision = apply_operations(&oral(), &same).unwrap_err();
    assert!(revision.message.ends_with("a no-op is not a revision"));
    assert!(revision.is_no_op());
    let edit = crate::apply_operations(&oral(), &same, Gate::Load).unwrap_err();
    assert!(edit.message.ends_with("a no-op is not an edit"));
    assert!(edit.is_no_op());
    let unknown = apply_operations(
        &oral(),
        &[TransformOperation::SetInitial {
            parameter: "NOPE".into(),
            value: 1.0,
        }],
    )
    .unwrap_err();
    assert!(!unknown.is_no_op());
}

#[test]
fn the_listing_names_each_random_effect_block_s_level() {
    let bytes = fixture("fixtures/one_compartment_iv_bolus_group_iov.model.json");
    let document = package_document(&bytes, Gate::Load).unwrap();
    let package: mantra_model::ModelPackage = serde_json::from_value(document).unwrap();
    let listing = render::render(&package);
    for line in ["  IIV (subject): ", "  IOV (occasion): ", "  IOG (group): "] {
        assert!(listing.contains(line), "{line} not in\n{listing}");
    }
}

/// Issue #396: every level, covariance structure, imputation and output port a committed model
/// declares (fixtures, validation and the example library) prints in the form its leaf takes, and
/// that form reads back to the declaration.
#[test]
fn every_declaration_with_a_leaf_prints_in_its_form_and_reads_back() {
    /// What class of likelihood a committed model exercises, for the coverage floor below.
    fn likelihood_class(likelihood: &mantra_model::ObservationLikelihood) -> &'static str {
        let kind = serde_json::to_value(likelihood).unwrap()["kind"]
            .as_str()
            .unwrap_or_default()
            .to_string();
        match kind.as_str() {
            "additive_normal"
            | "proportional_normal"
            | "combined_normal"
            | "power_normal"
            | "combined_sd_normal"
            | "log_normal" => "normal",
            "custom" => "custom",
            "hidden_markov_likelihood" | "hidden_markov_member" => "hidden",
            _ => "library",
        }
    }
    use crate::spec_text::{
        parse_imputation, parse_level, parse_structure, print_imputation, print_level,
        print_structure,
    };
    let mut files = model_files();
    for entry in std::fs::read_dir(root().join("examples/models")).unwrap() {
        let path = entry.unwrap().path().join("model.json");
        if path.exists() {
            files.push(path);
        }
    }
    let mut seen = std::collections::BTreeMap::<&str, usize>::new();
    for file in files {
        let Ok(loaded) = mantra_model::load_model_package(&std::fs::read(&file).unwrap()) else {
            continue;
        };
        let model = &loaded.package.scientific_model;
        let at = file.display();
        for block in &model.random_effects {
            let printed = print_level(&block.level);
            assert_eq!(parse_level(&printed).unwrap(), block.level, "{at}");
            *seen.entry("level").or_default() += usize::from(!block.level.is_subject());
            if let Some(structure) = &block.structure {
                let groups = print_structure(structure);
                assert_eq!(
                    parse_structure(&groups).unwrap().as_ref(),
                    Some(structure),
                    "{at}"
                );
                *seen.entry("structure").or_default() += 1;
            }
        }
        for declaration in &model.covariates {
            let printed = print_imputation(&declaration.imputation);
            assert_eq!(
                parse_imputation(&printed).unwrap(),
                declaration.imputation,
                "{at}"
            );
            *seen.entry("imputation").or_default() += 1;
        }
        let d = crate::expression_text::Declarations::of_model(model);
        for port in model.interface.iter().flat_map(|i| &i.outputs) {
            let text = crate::expression_text::print(&port.expression, &d);
            let back = crate::expression_text::parse(&text, &d)
                .unwrap_or_else(|e| panic!("{at}: output {}: `{text}`: {e}", port.id.0));
            assert_eq!(back, port.expression, "{at}: `{text}`");
            *seen.entry("output").or_default() += 1;
        }
        // Likelihoods, shared chains and model-event rules (issue #396): the typed value read
        // back from what `show` prints is the value printed.
        fn round_trip<
            T: serde::Serialize + serde::de::DeserializeOwned + PartialEq + std::fmt::Debug,
        >(
            name: &str,
            value: &T,
            d: &crate::expression_text::Declarations,
            at: &str,
        ) {
            let text = crate::grammar_text::print(name, value, d);
            let back: T = crate::grammar_text::parse(name, &text, d)
                .unwrap_or_else(|e| panic!("{at}: {name} `{text}`: {e}"));
            assert_eq!(
                serde_json::to_value(&back).unwrap(),
                serde_json::to_value(value).unwrap(),
                "{at}: `{text}`"
            );
        }
        let at = at.to_string();
        for endpoint in &model.endpoints {
            round_trip("ObservationLikelihood", &endpoint.likelihood, &d, &at);
            *seen
                .entry(likelihood_class(&endpoint.likelihood))
                .or_default() += 1;
        }
        for chain in &model.hidden_markov_chains {
            round_trip("HiddenMarkovChain", chain, &d, &at);
            *seen.entry("chain").or_default() += 1;
        }
        for rule in &model.model_events {
            round_trip("ModelEventRule", rule, &d, &at);
            *seen.entry("rule").or_default() += 1;
        }
        for register in &model.model_event_registers {
            round_trip("ModelEventRegister", register, &d, &at);
        }
    }
    for (what, least) in [
        ("level", 10),
        ("structure", 5),
        ("imputation", 5),
        ("output", 20),
        ("normal", 50),
        ("library", 10),
        // One since joint-pk-tte-alectinib moved to `time_to_event` (issue #387).
        ("custom", 1),
        ("hidden", 3),
        ("chain", 1),
        ("rule", 3),
    ] {
        assert!(
            seen.get(what).copied().unwrap_or(0) >= least,
            "only {seen:?} declarations seen"
        );
    }
}

/// A field declaration `id` with one sensor on output `output`.
fn spatial_field(id: &str, output: &str) -> Value {
    json!({
        "id": id, "unit": {"symbol": "mg/L"},
        "domain": {"dimension": 1, "geometry": "planar",
                   "extent": {"kind": "fixed", "length": 1.0}, "unit": {"symbol": "cm"}},
        "mesh": {"kind": "uniform_cell_centred", "cells": 4},
        "diffusivity": {"op": "fixed", "id": "D"},
        "initial": {"kind": "uniform", "value": 1.0},
        "boundaries": {"left": {"kind": "zero_flux"}, "right": {"kind": "zero_flux"}},
        "sensors": {"output": output, "sensors": [
            {"id": "S", "code": 1, "location": {"kind": "point", "x": 0.5}}]}
    })
}

fn spatial_operation(value: Value) -> TransformOperation {
    serde_json::from_value(value).unwrap()
}

#[test]
fn a_spatial_field_is_added_and_removed_only_as_the_model_s_one_component() {
    // A model whose one component is a field, observed by one endpoint.
    let field_model = json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "capability_requirements": [], "data_bindings": [], "extensions": {},
        "scientific_model": {
            "id": "field",
            "parameters": [
                {"id": "D", "role": "structural", "domain": "positive",
                 "unit": {"symbol": "cm2/h"}, "value": 0.05},
                {"id": "SD", "role": "residual", "domain": "positive",
                 "unit": {"symbol": "mg/L"}, "value": 0.05}
            ],
            "random_effects": [], "individual_parameters": [], "components": [],
            "endpoints": [{"id": "C", "component": "F", "unit": {"symbol": "mg/L"},
                "prediction": {"output": {"id": "C_F"}},
                "likelihood": {"kind": "additive_normal", "sigma_add": "SD"}}],
            "spatial_fields": [spatial_field("F", "C_F")]
        }
    });
    let source = serde_json::to_vec(&field_model).unwrap();
    let apply = |source: &[u8], op: Value| {
        crate::apply_operations(source, &[spatial_operation(op)], Gate::Load)
    };
    // A second field: slice 1 lowers one.
    let error = apply(
        &source,
        json!({"kind": "add_spatial_field", "field": spatial_field("G", "C_G")}),
    )
    .unwrap_err();
    assert!(
        error
            .message
            .contains("already declares the spatial field `F`"),
        "{error}"
    );
    // A field an endpoint observes is not removed from under it.
    let error = apply(&source, json!({"kind": "remove_spatial_field", "id": "F"})).unwrap_err();
    assert!(
        error
            .message
            .contains("endpoints C observe the spatial field `F`"),
        "{error}"
    );
    // A field the model does not declare.
    let error = apply(
        &source,
        json!({"kind": "remove_spatial_field", "id": "NOPE"}),
    )
    .unwrap_err();
    assert!(
        error.message.contains("declares no spatial field `NOPE`"),
        "{error}"
    );
    // A field beside a compartmental component.
    let error = apply(
        &oral(),
        json!({"kind": "add_spatial_field", "field": spatial_field("F", "C_F")}),
    )
    .unwrap_err();
    assert!(error.message.contains("declares the component"), "{error}");
    // An invalid field is refused by the field's own validation.
    let mut outside = spatial_field("F", "C_F");
    outside["sensors"]["sensors"][0]["location"]["x"] = json!(5.0);
    let mut empty = field_model.clone();
    empty["scientific_model"]["spatial_fields"] = json!([]);
    empty["scientific_model"]["endpoints"] = json!([]);
    let error = apply(
        &serde_json::to_vec(&empty).unwrap(),
        json!({"kind": "add_spatial_field", "field": outside}),
    )
    .unwrap_err();
    assert!(error.message.contains("outside the domain"), "{error}");
}

#[test]
fn an_undeclared_input_and_derivatives_with_no_reactions_are_refused_by_name() {
    let error = crate::apply_operations(
        &oral(),
        &[spatial_operation(
            json!({"kind": "remove_input", "id": "WT_IN"}),
        )],
        Gate::Load,
    )
    .unwrap_err();
    assert!(
        error.message.contains("declares no input `WT_IN`"),
        "{error}"
    );
    let ode = std::fs::read(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../fixtures/generic_ode_multi_route.model.json"
    ))
    .unwrap();
    let error = crate::apply_operations(
        &ode,
        &[spatial_operation(json!({"kind": "derive_derivatives"}))],
        Gate::Load,
    )
    .unwrap_err();
    assert!(
        error
            .message
            .contains("declares no reactions to derive its derivatives from"),
        "{error}"
    );
}

#[test]
fn process_noise_is_removed_and_declared_back_to_the_same_package() {
    let sde = std::fs::read(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../validation/differential_classes/slices/sde/oral_process_noise.model.json"
    ))
    .unwrap();
    let declared: Value = serde_json::from_slice(&sde).unwrap();
    let noise = declared["scientific_model"]["components"][0]["process_noise"].clone();
    let original = apply_operations(
        &sde,
        &[spatial_operation(
            json!({"kind": "set_initial", "parameter": "KA", "value": 1.25}),
        )],
    )
    .unwrap();
    // Removed, the drift compiles as an ODE.
    let removed = apply_operations(
        &original.bytes,
        &[spatial_operation(json!({"kind": "remove_process_noise"}))],
    )
    .unwrap();
    assert!(removed.compiles, "{:?}", removed.compile_error);
    let without: Value = serde_json::from_slice(&removed.bytes).unwrap();
    assert!(without["scientific_model"]["components"][0]
        .get("process_noise")
        .is_none());
    assert_ne!(removed.semantic_hash, original.semantic_hash);
    // Declared back, it is the model it was (the edit refreshes `capability_requirements`, which
    // the fixture leaves empty, so the bytes are not compared).
    let back = apply_operations(
        &removed.bytes,
        &[spatial_operation(
            json!({"kind": "add_process_noise", "process_noise": noise.clone()}),
        )],
    )
    .unwrap();
    assert_eq!(back.semantic_hash, original.semantic_hash);
    let back: Value = serde_json::from_slice(&back.bytes).unwrap();
    assert_eq!(
        back["scientific_model"]["components"][0]["process_noise"],
        declared["scientific_model"]["components"][0]["process_noise"]
    );
    // A second declaration, a removal with none declared and a model with no generic_ode are
    // refused by name.
    let error = apply_operations(
        &original.bytes,
        &[spatial_operation(
            json!({"kind": "add_process_noise", "process_noise": noise.clone()}),
        )],
    )
    .unwrap_err();
    assert!(
        error.message.contains("already declares process noise"),
        "{error}"
    );
    let error = apply_operations(
        &removed.bytes,
        &[spatial_operation(json!({"kind": "remove_process_noise"}))],
    )
    .unwrap_err();
    assert!(
        error.message.contains("declares no process noise"),
        "{error}"
    );
    let error = apply_operations(
        &oral(),
        &[spatial_operation(
            json!({"kind": "add_process_noise", "process_noise": noise}),
        )],
    )
    .unwrap_err();
    assert!(
        error.message.contains("one component is a generic_ode"),
        "{error}"
    );
}
