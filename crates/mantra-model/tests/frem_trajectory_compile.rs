//! A FREM trajectory's declaration against the model it describes (issue #212, Stage 2): each
//! rule a compiled trajectory is held to refuses its plausible violation by name.

use mantra_model::{load_model_package, ExecutableModelPlan};
use mantra_types::SemanticId;
use serde_json::{json, Value};

const MODEL: &str =
    include_str!("../../../validation/frem/longitudinal/fixtures/linear_trajectory.model.json");

fn base() -> Value {
    serde_json::from_str(MODEL).unwrap()
}

fn compile(document: &Value) -> mantra_types::Result<ExecutableModelPlan> {
    load_model_package(&serde_json::to_vec(document).unwrap())?
        .package
        .compile()
}

fn refused(edit: impl FnOnce(&mut Value), message: &str) {
    let mut document = base();
    edit(&mut document);
    let error = compile(&document).expect_err(message).to_string();
    assert!(error.contains(message), "expected `{message}` in: {error}");
}

fn trajectory(document: &mut Value) -> &mut Value {
    &mut document["scientific_model"]["frem"]["trajectories"][0]
}

#[test]
fn a_declared_trajectory_compiles_and_resolves_its_covariate_to_its_endpoint() {
    let plan = compile(&base()).unwrap();
    let trajectory = plan.frem_trajectory("WT").unwrap();
    assert!(trajectory.structural && trajectory.overlapping());
    assert_eq!(trajectory.effects, vec![1, 2]);
    assert_eq!(trajectory.associated_effects, vec![0]);
    let endpoint = plan.endpoint_index(Some(&SemanticId("WT".into()))).unwrap();
    assert_eq!(plan.endpoints[endpoint].id.0, "WT_OBS");
    assert_eq!(endpoint, trajectory.endpoint);
    // The response block is the model's Omega, untouched: a trajectory splits nothing.
    assert_eq!(plan.omega.len(), 3);
    assert!(plan.frem().is_none());
}

#[test]
fn the_association_is_exactly_the_free_cells_between_trajectory_and_response_effects() {
    // Separating the response effect from the trajectory effects makes the association a
    // structural zero, which the declaration must then not claim.
    let separate = |document: &mut Value| {
        let block = &mut document["scientific_model"]["random_effects"][0];
        block["structure"] =
            json!({"kind": "block_diagonal", "blocks": [["ETA_Y"], ["ETA_B0", "ETA_B1"]]});
        block["covariance"] = json!([[0.09, 0.0, 0.0], [0.0, 0.16, -0.004], [0.0, -0.004, 0.0009]]);
    };
    refused(separate, "is a structural zero");
    let mut separated = base();
    separate(&mut separated);
    trajectory(&mut separated)["associated_effects"] = json!([]);
    let plan = compile(&separated).unwrap();
    assert!(!plan.frem_trajectory("WT").unwrap().overlapping());
    refused(
        |document| trajectory(document)["associated_effects"] = json!([]),
        "does not name it",
    );
}

#[test]
fn every_undeclared_or_inadmissible_pathway_is_refused_by_name() {
    refused(
        |document| {
            trajectory(document)["structural"] = json!(false);
            trajectory(document)["structural_parameters"] = json!([]);
        },
        "declare the structural dependence",
    );
    refused(
        |document| trajectory(document)["structural_parameters"] = json!([]),
        "required with `structural: true`",
    );
    refused(
        |document| trajectory(document)["structural_parameters"] = json!(["A1"]),
        "which nothing the response computes reads",
    );
    // The response reading a trajectory effect directly would count it twice.
    refused(
        |document| {
            document["scientific_model"]["individual_parameters"][0]["expression"]["args"][1]
                ["id"] = json!("ETA_B0");
        },
        "reads trajectory effect ETA_B0 directly",
    );
    // Feedback from the response into the trajectory.
    refused(
        |document| {
            document["scientific_model"]["components"][0]["derivatives"][0] = json!({
                "op": "add", "args": [{"op": "individual", "id": "S_i"}, {"op": "state", "id": "R"}]
            });
        },
        "response-to-covariate feedback",
    );
    // A dose into the trajectory.
    refused(
        |document| {
            document["scientific_model"]["components"][0]["dosing"]["iv"]["compartment"] =
                json!("W");
        },
        "a dose route targets trajectory state W",
    );
    // The measured covariate read as known data.
    refused(
        |document| {
            document["scientific_model"]["individual_parameters"][0]["expression"]["args"][0] =
                json!({"op": "covariate", "id": "WT"});
        },
        "reads measured covariate WT as known data",
    );
}

#[test]
fn the_declaration_must_match_what_the_trajectory_is() {
    refused(
        |document| trajectory(document)["effects"] = json!(["ETA_B0"]),
        "must name exactly the effects the trajectory reads",
    );
    refused(
        |document| trajectory(document)["effects"] = json!([]),
        "declares no random effects",
    );
    refused(
        |document| trajectory(document)["scale"] = json!("log"),
        "must be `log_normal`",
    );
    refused(
        |document| {
            trajectory(document)["scale"] = json!("log");
            trajectory(document)["domain"] = json!("real");
        },
        "its domain must be `positive`",
    );
    refused(
        // A numeric origin is a time every subject's state must start at (issue #303); the
        // window is still after it.
        |document| trajectory(document)["time_origin"] = json!(1.0),
        "start at or after the time origin",
    );
    refused(
        |document| trajectory(document)["window"] = json!({"start": 5.0, "end": 1.0}),
        "observation window",
    );
    refused(
        |document| trajectory(document)["state"] = json!("Q"),
        "not a compartment",
    );
    refused(
        |document| {
            document["scientific_model"]["components"][0]["initial_state"] = json!({});
        },
        "declares no `initial_state`",
    );
    refused(
        |document| {
            document["scientific_model"]["endpoints"][0]["prediction"] =
                json!({"output": {"id": "Y_OUT"}});
        },
        "must predict state W itself",
    );
    refused(
        |document| {
            document["scientific_model"]["endpoints"][1]["id"] = json!("WT");
        },
        "has the measured covariate's id",
    );
}

/// A trajectory's origin may name the subject's own state start (issue #303) instead of a time.
#[test]
fn a_trajectory_may_start_at_the_subjects_state_start() {
    use mantra_model::frem_trajectory::{FremTimeAnchor, FremTimeOrigin};
    let mut document = base();
    trajectory(&mut document)["time_origin"] = json!({"anchor": "state_start"});
    let plan = compile(&document).unwrap();
    assert_eq!(
        plan.frem_trajectory("WT").unwrap().time_origin,
        FremTimeOrigin::Anchor {
            anchor: FremTimeAnchor::StateStart
        }
    );
    refused(
        |document| trajectory(document)["time_origin"] = json!({"anchor": "birth"}),
        "time_origin",
    );
}
