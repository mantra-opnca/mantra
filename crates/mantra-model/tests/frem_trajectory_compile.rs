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
    // The derivative still reads both effects, so an empty declaration is a mismatch.
    refused(
        |document| trajectory(document)["effects"] = json!([]),
        "must name exactly the effects the trajectory reads",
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

// Curve trajectories (issue #216): the trajectory is an individual parameter that is an explicit
// function of a clock, observed through an output port that is exactly that parameter.

const CURVE: &str =
    include_str!("../../../validation/covariate_trajectories/fixtures/linear_curve.model.json");

fn curve_base() -> Value {
    serde_json::from_str(CURVE).unwrap()
}

fn curve_refused(edit: impl FnOnce(&mut Value), message: &str) {
    let mut document = curve_base();
    edit(&mut document);
    let error = compile(&document).expect_err(message).to_string();
    assert!(error.contains(message), "expected `{message}` in: {error}");
}

fn individual<'a>(document: &'a mut Value, id: &str) -> &'a mut Value {
    document["scientific_model"]["individual_parameters"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|p| p["id"] == id)
        .unwrap()
}

#[test]
fn a_curve_trajectory_compiles_with_the_same_pathways_as_its_state_version() {
    use mantra_model::frem_trajectory::TrajectorySource;
    let plan = compile(&curve_base()).unwrap();
    let curve = plan.frem_trajectory("WT").unwrap();
    assert_eq!(
        curve.source,
        TrajectorySource::Curve {
            parameter: SemanticId("W_i".into()),
            output: SemanticId("W_OUT".into()),
        }
    );
    assert_eq!(curve.state(), None);
    assert_eq!(curve.curve(), Some(&SemanticId("W_i".into())));
    let state_plan = compile(&base()).unwrap();
    let state = state_plan.frem_trajectory("WT").unwrap();
    assert_eq!(state.state(), Some(&SemanticId("W".into())));
    // The response reads the curve, not the curve's own effects: no double counting, the same
    // effects, association and structural coefficient as the state version.
    assert!(curve.structural && curve.overlapping());
    assert_eq!(curve.effects, state.effects);
    assert_eq!(curve.associated_effects, state.associated_effects);
    assert_eq!(curve.structural_parameters, state.structural_parameters);
    assert_eq!(curve.parameters, state.parameters);
    assert_eq!(
        curve.parameters,
        vec![SemanticId("A0".into()), SemanticId("A1".into())]
    );
    let endpoint = plan.endpoint_index(Some(&SemanticId("WT".into()))).unwrap();
    assert_eq!(plan.endpoints[endpoint].id.0, "WT_OBS");
}

#[test]
fn a_curve_is_held_to_its_own_rules_by_name() {
    curve_refused(
        |document| trajectory(document)["state"] = json!("R"),
        "both a `state` and a `curve`",
    );
    curve_refused(
        |document| {
            trajectory(document)
                .as_object_mut()
                .unwrap()
                .remove("curve");
        },
        "neither a `state` nor a `curve`",
    );
    curve_refused(
        |document| trajectory(document)["curve"] = json!("NOPE"),
        "which is not an individual parameter",
    );
    // The measurement observes the curve itself, never a function of it.
    curve_refused(
        |document| {
            document["scientific_model"]["interface"]["outputs"][0]["expression"] = json!({
                "op": "add",
                "args": [{"op": "individual", "id": "W_i"}, {"op": "constant", "value": 0.0}]
            });
        },
        "must predict an output port that is exactly curve W_i",
    );
    // Only the measurement endpoint observes the curve.
    curve_refused(
        |document| {
            document["scientific_model"]["endpoints"][1]["prediction"] =
                json!({"output": {"id": "W_OUT"}});
        },
        "observes trajectory curve W_i as a response",
    );
    // Feedback: a curve that reads a state is an event-scoped parameter, refused before the
    // trajectory's own rule (which also refuses it) is reached.
    curve_refused(
        |document| {
            individual(document, "W_i")["expression"]["args"][0] =
                json!({"op": "state", "id": "R"});
        },
        "read compartment state",
    );
    // The response reading one of the curve's own parameters reads its effect directly.
    curve_refused(
        |document| {
            document["scientific_model"]["interface"]["outputs"][1]["expression"]["args"][1]
                ["args"][1] = json!({"op": "individual", "id": "W0_i"});
        },
        "reads trajectory effect ETA_B0 directly",
    );
    curve_refused(
        |document| {
            trajectory(document)["structural"] = json!(false);
            trajectory(document)["structural_parameters"] = json!([]);
        },
        "reads trajectory curve W_i but the trajectory declares `structural: false`",
    );
    curve_refused(
        |document| trajectory(document)["effects"] = json!(["ETA_B0"]),
        "but its curve reads",
    );
    curve_refused(
        |document| {
            individual(document, "MU_i")["expression"]["args"][0] =
                json!({"op": "covariate", "id": "WT"});
        },
        "its values are measurements of the trajectory curve W_i",
    );
}

/// A population curve (issue #216): no random effects, its population parameters estimated.
fn population_curve() -> Value {
    let mut document = curve_base();
    for (id, fixed) in [("W0_i", "A0"), ("S_i", "A1")] {
        individual(&mut document, id)["expression"] = json!({"op": "fixed", "id": fixed});
    }
    let block = &mut document["scientific_model"]["random_effects"][0];
    block["effects"] = json!(["ETA_Y"]);
    block["covariance"] = json!([[0.09]]);
    trajectory(&mut document)["effects"] = json!([]);
    trajectory(&mut document)["associated_effects"] = json!([]);
    document
}

#[test]
fn a_population_curve_compiles_while_something_it_reads_is_estimated() {
    use mantra_model::held::{resolve_held_parameters, HeldParameterRequest, HeldTarget};
    let document = population_curve();
    let plan = compile(&document).unwrap();
    let curve = plan.frem_trajectory("WT").unwrap();
    assert!(curve.effects.is_empty() && !curve.overlapping());
    assert_eq!(
        curve.parameters,
        vec![SemanticId("A0".into()), SemanticId("A1".into())]
    );
    let model = load_model_package(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .package
        .scientific_model;
    let hold = |ids: &[&str]| {
        let request = HeldParameterRequest::new(
            ids.iter()
                .map(|id| HeldTarget::Parameter {
                    id: SemanticId((*id).into()),
                })
                .collect(),
        );
        plan.with_held_parameters(&resolve_held_parameters(&model, &request).unwrap())
    };
    hold(&["A0"]).unwrap();
    let error = hold(&["A0", "A1"]).unwrap_err().to_string();
    assert!(
        error.contains("holds every population parameter it reads (A0, A1)"),
        "{error}"
    );
    // A state trajectory with no effects is held to the same rule.
    let mut state = base();
    document_without_trajectory_effects(&mut state);
    let state_plan = compile(&state).unwrap();
    assert_eq!(
        state_plan.frem_trajectory("WT").unwrap().parameters,
        vec![SemanticId("A0".into()), SemanticId("A1".into())]
    );
}

fn document_without_trajectory_effects(document: &mut Value) {
    for (id, fixed) in [("W0_i", "A0"), ("S_i", "A1")] {
        individual(document, id)["expression"] = json!({"op": "fixed", "id": fixed});
    }
    let block = &mut document["scientific_model"]["random_effects"][0];
    block["effects"] = json!(["ETA_Y"]);
    block["covariance"] = json!([[0.09]]);
    trajectory(document)["effects"] = json!([]);
    trajectory(document)["associated_effects"] = json!([]);
}

#[test]
fn a_trajectory_with_nothing_to_estimate_is_refused_and_cannot_be_associated() {
    let mut document = population_curve();
    individual(&mut document, "W_i")["expression"] = json!({"op": "constant", "value": 3.2});
    let error = compile(&document).unwrap_err().to_string();
    assert!(error.contains("is a known function of time"), "{error}");
    let mut associated = population_curve();
    trajectory(&mut associated)["associated_effects"] = json!(["ETA_Y"]);
    let error = compile(&associated).unwrap_err().to_string();
    assert!(
        error.contains("has no random effects to be associated with"),
        "{error}"
    );
}

/// A curve that reads no clock is the flat trajectory, the overlap check's null control: it
/// compiles, and the fit's check is what refuses it.
#[test]
fn a_curve_that_reads_no_clock_compiles() {
    let mut document = curve_base();
    individual(&mut document, "W_i")["expression"] = json!({"op": "individual", "id": "W0_i"});
    individual(&mut document, "S_i")["expression"] = json!({"op": "fixed", "id": "A1"});
    trajectory(&mut document)["effects"] = json!(["ETA_B0"]);
    let block = &mut document["scientific_model"]["random_effects"][0];
    block["effects"] = json!(["ETA_Y", "ETA_B0"]);
    block["covariance"] = json!([[0.09, 0.03], [0.03, 0.16]]);
    let plan = compile(&document).unwrap();
    assert!(plan.frem_trajectory("WT").unwrap().overlapping());
}
