//! A subject block with a declared block-diagonal structure (issue #34) beside an occasion-level
//! block compiles, and the plan's Omega keeps the structure (found under issue #396: the
//! occasion model's validation view merged the tiers into one block and kept the subject block's
//! groups, which then did not name the occasion effects, so every such model was refused with a
//! message naming an effect the block does not hold). The occasion fitter still refuses a
//! block-diagonal Omega by name (`fit_trust_region_occasion`); the single-level paths and the
//! occasion information read it.

use mantra_model::load_model_package;
use serde_json::{json, Value};

fn structured_occasion_model(iiv_covariance: Value) -> Value {
    let path = format!(
        "{}/../../fixtures/one_compartment_oral.model.json",
        env!("CARGO_MANIFEST_DIR")
    );
    let mut model: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    let science = &mut model["scientific_model"];
    science["random_effects"][0]["covariance"] = iiv_covariance;
    science["random_effects"][0]["structure"] =
        json!({"kind": "block_diagonal", "blocks": [["ETA_CL", "ETA_V"], ["ETA_KA"]]});
    science["random_effects"].as_array_mut().unwrap().push(
        json!({"id": "IOV", "effects": ["KAPPA_CL"], "covariance": [[0.04]],
                     "level": {"occasion": {"trigger": {"kind": "dose"},
                                            "sharing": {"mode": "independent"},
                                            "before_first_boundary": "reject"}}}),
    );
    let cl = &mut science["individual_parameters"][0]["expression"]["args"];
    cl.as_array_mut()
        .unwrap()
        .push(json!({"op": "exp", "arg": {"op": "random_effect", "id": "KAPPA_CL"}}));
    model
}

fn compile(model: &Value) -> Result<mantra_model::ExecutableModelPlan, String> {
    load_model_package(&serde_json::to_vec(model).unwrap())
        .map_err(|e| e.to_string())?
        .package
        .compile()
        .map_err(|e| e.to_string())
}

#[test]
fn a_structured_subject_block_beside_an_occasion_block_compiles_and_keeps_its_groups() {
    let model = structured_occasion_model(json!([
        [0.09, 0.01, 0.0],
        [0.01, 0.09, 0.0],
        [0.0, 0.0, 0.16]
    ]));
    let plan = compile(&model).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(plan.omega_structure, Some(vec![0, 0, 1]));
    // Three coordinates for the two-effect group, one for the singleton.
    assert_eq!(plan.omega_coordinate_dimension(), 4);
    // The subject block's own structure is still checked: a covariance between its groups.
    let crossed = structured_occasion_model(json!([
        [0.09, 0.01, 0.02],
        [0.01, 0.09, 0.0],
        [0.02, 0.0, 0.16]
    ]));
    let error = compile(&crossed).unwrap_err();
    assert!(
        error.contains("between ETA_KA and ETA_CL in different block-diagonal groups"),
        "{error}"
    );
}
