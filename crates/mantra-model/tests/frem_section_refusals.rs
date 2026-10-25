//! What a `frem` section (issue #212) is refused for at compile time, by name: each case edits
//! one field of the committed baseline FREM fixture, whose subject block is `ETA_CL, ETA_V,
//! ETA_KA` followed by the coordinates `Z_WT` (log, reference 70 kg) and `Z_AGE` (identity,
//! reference 40 a), with means `MU_WT` and `MU_AGE`.

use mantra_model::load_model_package;
use serde_json::{json, Value};

const FREM: &str = include_str!("../../../fixtures/frem/one_compartment_oral_frem.model.json");

fn fixture() -> Value {
    serde_json::from_str(FREM).unwrap()
}

/// The error of the fixture after `edit` to its scientific model: loading a package compiles
/// it, so the refusal is the load's (or, where the load admits it, the compile's).
fn refusal(edit: impl FnOnce(&mut Value)) -> String {
    let mut package = fixture();
    edit(&mut package["scientific_model"]);
    match load_model_package(&serde_json::to_vec(&package).unwrap()) {
        Err(error) => error.to_string(),
        Ok(loaded) => loaded
            .package
            .compile()
            .expect_err("the edited package must be refused")
            .to_string(),
    }
}

#[track_caller]
fn assert_refused(expected: &str, edit: impl FnOnce(&mut Value)) {
    let message = refusal(edit);
    assert!(message.contains(expected), "`{message}` lacks `{expected}`");
}

fn subject_block(model: &mut Value) -> &mut Value {
    &mut model["random_effects"][0]
}

#[test]
fn the_fixture_compiles_to_its_joint_block() {
    let plan = load_model_package(FREM.as_bytes())
        .unwrap()
        .package
        .compile()
        .unwrap();
    let block = plan.frem().unwrap();
    assert_eq!((block.response_dimension, block.dimension()), (3, 2));
    assert_eq!(block.means, vec![0.02, 2.0]);
    assert_eq!(
        serde_json::to_value(block.covariates[0].transform).unwrap()["kind"],
        json!("log")
    );
}

#[test]
fn a_section_names_something_to_model_on_subject_level_variability_alone() {
    assert_refused(
        "a `frem` section must name at least one covariate or trajectory",
        |m| m["frem"]["covariates"] = json!([]),
    );
    assert_refused(
        "FREM models only subject-level variability (issue #212): occasion, period and group \
         blocks are out of scope",
        |m| {
            m["random_effects"].as_array_mut().unwrap().push(json!({
                "id": "IOG",
                "effects": ["KAPPA_SITE"],
                "covariance": [[0.09]],
                "level": {"group": {"covariate": "SITE"}}
            }))
        },
    );
    // An occasion block is refused by the same rule, before the occasion pass would merge it
    // into the subject block and refuse a misplaced covariate row instead.
    assert_refused(
        "FREM models only subject-level variability (issue #212): occasion, period and group \
         blocks are out of scope",
        |m| {
            m["random_effects"].as_array_mut().unwrap().push(json!({
                "id": "IOV",
                "effects": ["KAPPA_KA"],
                "covariance": [[0.04]],
                "level": {"occasion": {
                    "trigger": {"kind": "dose", "tag_change": "formulation"},
                    "sharing": {"mode": "pooled_by_key",
                                "key": {"source": "dose_tag", "tag": "formulation"}},
                    "before_first_boundary": "reject"
                }}
            }))
        },
    );
    assert_refused(
        "a FREM model needs exactly one subject-level random-effect block",
        |m| {
            m["random_effects"].as_array_mut().unwrap().push(json!({
                "id": "IIV2", "effects": ["ETA_Q"], "covariance": [[0.01]]
            }))
        },
    );
    assert_refused("FREM with lumped-eta IOV is not supported", |m| {
        m["iov_lumped"] = json!([{
            "id": "CL_IOV", "parameter": "CL_i",
            "rule": {"trigger": {"kind": "dose"}, "sharing": {"mode": "independent"},
                     "before_first_boundary": "own_occasion"},
            "max_groups": 2, "group_etas": ["ETA_CL_OCC1", "ETA_CL_OCC2"]
        }])
    });
}

#[test]
fn the_blocks_trailing_rows_are_the_covariates_after_at_least_one_response_effect() {
    assert_refused(
        "FREM block IIV has 5 effects and 6 covariate coordinates: it needs at least one \
         response effect before them",
        |m| {
            let covariates = m["frem"]["covariates"].as_array_mut().unwrap();
            for name in ["A", "B", "C", "D"] {
                covariates.push(json!({
                    "effect": format!("Z_{name}"), "covariate": name,
                    "transform": {"kind": "identity", "reference": 0.0},
                    "unit": {"symbol": "1"}, "mean": format!("MU_{name}")
                }));
            }
        },
    );
    assert_refused("FREM block IIV declares `same` replication", |m| {
        subject_block(m)["same"] = json!([{"source": ["ETA_CL"], "replicas": [["ETA_V"]]}])
    });
}

#[test]
fn each_covariate_is_named_once_with_its_own_declared_mean() {
    assert_refused("a `frem` section names a covariate more than once", |m| {
        m["frem"]["covariates"][1]["covariate"] = json!("WT")
    });
    assert_refused(
        "FREM mean parameter MU_WT is named by more than one covariate",
        |m| m["frem"]["covariates"][1]["mean"] = json!("MU_WT"),
    );
    assert_refused(
        "FREM covariate WT's reference 0 must be finite, and positive under a log transform",
        |m| m["frem"]["covariates"][0]["transform"]["reference"] = json!(0.0),
    );
    assert_refused(
        "FREM covariate WT names mean parameter MU_HT, which is not declared",
        |m| m["frem"]["covariates"][0]["mean"] = json!("MU_HT"),
    );
    // A log coordinate's mean is dimensionless; the message names the transform.
    assert_refused(
        "FREM mean parameter MU_WT is in kg, but a mean of a log coordinate is in 1",
        |m| {
            let parameters = m["parameters"].as_array_mut().unwrap();
            let mean = parameters.iter_mut().find(|p| p["id"] == "MU_WT").unwrap();
            mean["unit"] = json!({"symbol": "kg"});
        },
    );
    // An identity coordinate whose unit no engine reads cannot be compared with its mean's.
    assert_refused(
        "FREM mean parameter MU_AGE is in a, but a mean of an identity coordinate is in \
         not_a_unit",
        |m| m["frem"]["covariates"][1]["unit"] = json!({"symbol": "not_a_unit"}),
    );
    assert_refused("FREM covariate WT's unit not_a_unit", |m| {
        m["frem"]["covariates"][0]["unit"] = json!({"symbol": "not_a_unit"})
    });
    assert_refused(
        "parameter MU_HT has role 'covariate_mean' but no FREM covariate names it",
        |m| {
            m["parameters"].as_array_mut().unwrap().push(json!({
                "id": "MU_HT", "value": 0.0, "unit": {"symbol": "1"},
                "domain": "real", "role": "covariate_mean"
            }))
        },
    );
}

#[test]
fn a_coordinate_is_never_read_as_a_response_effect_or_driven_as_data() {
    assert_refused(
        "bounded_variability BV_Z names FREM covariate coordinate Z_WT",
        |m| {
            m["bounded_variability"] = json!([{
                "id": "BV_Z", "parameter": "CL_i", "effects": ["Z_WT"], "form": "exponential"
            }])
        },
    );
    assert_refused(
        "residual effect binding RE_Z names FREM covariate coordinate Z_AGE",
        |m| {
            m["residual_effects"] =
                json!([{"id": "RE_Z", "scale": "SIGMA_PROP", "effect": "Z_AGE"}])
        },
    );
    assert_refused("FREM covariate WT also declares a series imputation", |m| {
        m["covariates"] = json!([{"id": "WT", "imputation": "step_forward"}])
    });
    assert_refused("input port wt_in feeds FREM covariate WT", |m| {
        m["interface"] = json!({"inputs": [
            {"id": "wt_in", "covariate": "WT", "unit": {"symbol": "kg"}}
        ]})
    });
}

#[test]
fn a_coordinate_or_response_effect_without_variance_of_its_own_is_refused() {
    // Z_AGE with a zero row: a coordinate with no variance of its own.
    assert_refused(
        "FREM covariate AGE's coordinate has no variance of its own in block IIV",
        |m| {
            let block = subject_block(m);
            block.as_object_mut().unwrap().remove("covariance");
            block["covariance_cholesky"] = json!([
                [0.3, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.3, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.4, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.2, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0]
            ]);
            block["structure"] = json!({"kind": "block_diagonal",
                       "blocks": [["ETA_CL", "ETA_V", "Z_WT", "Z_AGE"], ["ETA_KA"]]});
        },
    );
    assert_refused(
        "FREM block IIV declares response effect ETA_KA with zero variance",
        |m| {
            let block = subject_block(m);
            block.as_object_mut().unwrap().remove("covariance");
            block["covariance_cholesky"] = json!([
                [0.3, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.3, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0],
                [0.1, 0.0, 0.0, 0.2, 0.0],
                [0.0, 1.0, 0.0, 0.5, 9.0]
            ]);
            block["structure"] = json!({"kind": "block_diagonal",
                       "blocks": [["ETA_CL", "ETA_V", "Z_WT", "Z_AGE"], ["ETA_KA"]]});
        },
    );
}
