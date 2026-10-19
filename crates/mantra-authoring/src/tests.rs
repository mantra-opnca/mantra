use super::*;
use crate::apply::id_of;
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
