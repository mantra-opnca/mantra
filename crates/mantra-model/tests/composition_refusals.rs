//! Issue #34: what flattening a composition refuses, each by the message it refuses with. The
//! numerical agreement of a flattened composition with a monolith is
//! `validation/model_composition`; these hold the walls around it.

use std::collections::BTreeMap;

use mantra_model::composition::document::ModelComposition;
use mantra_model::composition::flatten::{flatten, FlattenedComposition};
use mantra_model::{load_model_package, ModelPackage, ResidualEffectBinding};
use mantra_types::SemanticId;
use serde_json::{json, Value};

fn root(path: &str) -> String {
    format!("{}/../../{path}", env!("CARGO_MANIFEST_DIR"))
}

fn read(path: &str) -> Value {
    serde_json::from_slice(&std::fs::read(root(path)).unwrap()).unwrap()
}

fn load(value: &Value) -> ModelPackage {
    load_model_package(&serde_json::to_vec(value).unwrap())
        .unwrap()
        .package
}

fn composition(name: &str) -> (Value, BTreeMap<String, Value>) {
    let document = read(&format!(
        "validation/model_composition/fixtures/{name}.composition.json"
    ));
    let children = document["children"]
        .as_array()
        .unwrap()
        .iter()
        .map(|child| {
            (
                child["namespace"].as_str().unwrap().to_string(),
                read(child["source"].as_str().unwrap()),
            )
        })
        .collect();
    (document, children)
}

fn run(
    document: &Value,
    children: &BTreeMap<String, Value>,
) -> mantra_types::Result<FlattenedComposition> {
    let document: ModelComposition = serde_json::from_value(document.clone()).unwrap();
    let packages: BTreeMap<String, ModelPackage> = children
        .iter()
        .map(|(namespace, value)| (namespace.clone(), load(value)))
        .collect();
    flatten(&document, &packages)
}

fn refusal(document: &Value, children: &BTreeMap<String, Value>) -> String {
    run(document, children)
        .expect_err("the composition must be refused")
        .to_string()
}

/// Pins each child to the hash it has now, so a mutation fails for its own reason.
fn repin(document: &mut Value, children: &BTreeMap<String, Value>) {
    for child in document["children"].as_array_mut().unwrap() {
        let namespace = child["namespace"].as_str().unwrap();
        child["semantic_hash"] = json!(load(&children[namespace]).semantic_hash().unwrap());
    }
}

/// A one-child composition over `package`, pinned to it.
fn alone(package: &ModelPackage) -> (ModelComposition, BTreeMap<String, ModelPackage>) {
    let document: ModelComposition = serde_json::from_value(json!({
        "schema_version": "mantra.model-composition/v1alpha1",
        "id": "alone",
        "children": [{"namespace": "m", "semantic_hash": package.semantic_hash().unwrap()}],
    }))
    .unwrap();
    let mut packages = BTreeMap::new();
    packages.insert("m".to_string(), package.clone());
    (document, packages)
}

fn alone_refusal(package: &ModelPackage) -> String {
    let (document, packages) = alone(package);
    flatten(&document, &packages)
        .expect_err("the child must be refused")
        .to_string()
}

fn fixture_package(name: &str) -> ModelPackage {
    load(&read(&format!("fixtures/{name}.model.json")))
}

#[test]
fn a_child_declaring_what_a_composition_does_not_carry_is_refused_by_name() {
    for (fixture, what) in [
        ("one_compartment_oral_shash", "random_effect_transforms"),
        ("one_compartment_oral_bounded_iiv", "bounded_variability"),
        ("one_compartment_oral_iov_lumped", "iov_lumped"),
    ] {
        let message = alone_refusal(&fixture_package(fixture));
        assert!(
            message.contains(&format!(
                "child m declares {what}, which a composition does not yet carry (issue #34)"
            )),
            "{fixture}: {message}"
        );
    }
    let mixture = load(&read(
        "validation/population_mixture/fixtures/two_class_recovery.model.json",
    ));
    assert!(alone_refusal(&mixture).contains("child m declares a population mixture"));
    // The cohort declaration is refused on its own once the mixture beside it is taken away.
    let mut cohort = load(&read(
        "validation/population_mixture/fixtures/study1_cohort.model.json",
    ));
    assert!(cohort.scientific_model.gauss_hermite_cohort.is_some());
    cohort.scientific_model.population_mixture = None;
    assert!(alone_refusal(&cohort).contains("child m declares a gauss_hermite_cohort"));
    let mut with_effects = fixture_package("one_compartment_oral");
    with_effects
        .scientific_model
        .residual_effects
        .push(ResidualEffectBinding {
            id: SemanticId("RE".into()),
            scale: SemanticId("SIGMA_ADD".into()),
            effect: SemanticId("ETA_CL".into()),
        });
    assert!(alone_refusal(&with_effects).contains("child m declares residual_effects"));

    // Issue #329: a child's declared reactions and state assignments are refused by name, never
    // dropped.
    let mut binding = read("fixtures/reactions/binding.model.json");
    // One subject-level block, as a composed child needs: a random effect on the ligand.
    let model = &mut binding["scientific_model"];
    model["random_effects"] = json!([{"id": "IIV", "effects": ["ETA_L"], "covariance": [[0.1]]}]);
    let ligand = model["individual_parameters"][0]["expression"].clone();
    model["individual_parameters"][0]["expression"] = json!({"op": "multiply", "args": [
        ligand, {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_L"}}]});
    let message = alone_refusal(&load(&binding));
    assert!(message.contains("child m declares reactions"), "{message}");
    let component = &mut binding["scientific_model"]["components"][0];
    component.as_object_mut().unwrap().remove("reactions");
    component["assignments"] = json!([
        {"id": "wash", "values": {"L": {"source": "literal", "value": 0.0}}}]);
    let message = alone_refusal(&load(&binding));
    assert!(
        message.contains("child m declares state assignments; a composition does not carry them"),
        "{message}"
    );
}

#[test]
fn only_one_subject_level_random_effect_block_composes() {
    let message = alone_refusal(&fixture_package(
        "one_compartment_oral_iov_lumped_and_occasion_block",
    ));
    // The lumped declaration is named first, before the occasion-level block beside it.
    assert!(
        message.contains("child m declares iov_lumped,"),
        "{message}"
    );
    let message = alone_refusal(&fixture_package("one_compartment_iv_bolus_group_iov"));
    assert!(
        message
            .contains("child m declares a random-effect block other than one subject-level block"),
        "{message}"
    );
}

#[test]
fn a_likelihood_kind_a_composition_cannot_rename_is_refused_by_name() {
    // The refusal reads the endpoint's `kind` alone, so it is raised before anything else about
    // the likelihood is looked at: a minimal document of each kind is enough.
    let kinds = [
        (
            "mixed_likelihood",
            json!({"components": [
                {"kind": "distribution", "family": "poisson",
                 "parameters": {"lambda": {"prediction": {}}}},
                {"kind": "point_mass", "value": 0.0, "weight": {"constant": {"value": 0.0}}}]}),
        ),
        (
            "hidden_markov_likelihood",
            json!({
                "states": [
                    {"id": "quiet", "emission": {"kind": "distribution", "family": "poisson",
                        "parameters": {"lambda": {"prediction": {}}}}},
                    {"id": "active", "emission": {"kind": "distribution", "family": "poisson",
                        "parameters": {"lambda": {"prediction": {}}}}}],
                "initial": [{"state": "quiet"},
                            {"state": "active", "logit": {"constant": {"value": 0.0}}}],
                "transitions": [
                    {"from": "quiet", "to": [{"state": "quiet"},
                        {"state": "active", "logit": {"constant": {"value": 0.0}}}]},
                    {"from": "active", "to": [
                        {"state": "quiet", "logit": {"constant": {"value": 0.0}}},
                        {"state": "active"}]}]
            }),
        ),
        (
            "aggregate_likelihood",
            json!({"terms": [{"id": "mean", "observation": {"kind": "value"},
                              "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA_ADD"}}]}),
        ),
        (
            "observed_lag_likelihood",
            json!({"initial": {"kind": "distribution", "family": "poisson",
                               "parameters": {"lambda": {"prediction": {}}}},
                   "otherwise": {"kind": "distribution", "family": "poisson",
                                 "parameters": {"lambda": {"prediction": {}}}}}),
        ),
    ];
    for (kind, mut body) in kinds {
        body["kind"] = json!(kind);
        let mut package = fixture_package("one_compartment_oral");
        package.scientific_model.endpoints[0].likelihood = serde_json::from_value(body).unwrap();
        let message = alone_refusal(&package);
        assert!(
            message.contains(&format!("child m declares a {kind} likelihood")),
            "{kind}: {message}"
        );
    }
}

#[test]
fn the_supplied_packages_are_exactly_the_declared_children() {
    let (document, mut children) = composition("pkpd_effect_emax");
    children.remove("pd");
    let message = refusal(&document, &children);
    assert!(
        message.contains("the composition declares children")
            && message.contains("but packages were supplied for"),
        "{message}"
    );
}

#[test]
fn a_shared_parameter_must_exist_in_each_member_child() {
    let (mut document, children) = composition("pkpd_effect_emax");
    document["shared_parameters"] = json!([{"id": "K", "value": 0.4, "members": [
        {"child": "pk", "parameter": "NOPE"}, {"child": "pd", "parameter": "KE0"}]}]);
    let message = refusal(&document, &children);
    assert!(
        message.contains(
            "the composition shares parameter NOPE of child pk, which declares no such parameter"
        ),
        "{message}"
    );
}

#[test]
fn members_of_a_shared_parameter_must_agree_in_domain_and_role() {
    let (mut document, mut children) = composition("pkpd_effect_emax");
    document["shared_parameters"] = json!([{"id": "K", "value": 0.4, "members": [
        {"child": "pk", "parameter": "KA"}, {"child": "pd", "parameter": "KE0"}]}]);
    children.get_mut("pd").unwrap()["scientific_model"]["parameters"][0]["unit"] =
        json!({"symbol": "h-1"});
    repin(&mut document, &children);
    run(&document, &children).unwrap();
    let pk_domain = children["pk"]["scientific_model"]["parameters"]
        .as_array()
        .unwrap()
        .iter()
        .find(|p| p["id"] == "KA")
        .unwrap()["domain"]
        .clone();
    assert_ne!(
        pk_domain,
        json!("real"),
        "the fixture's KA is not a real-line parameter"
    );
    children.get_mut("pd").unwrap()["scientific_model"]["parameters"][0]["domain"] = json!("real");
    repin(&mut document, &children);
    let message = refusal(&document, &children);
    assert!(
        message.contains("shared parameter K joins members that differ in domain"),
        "{message}"
    );
}

#[test]
fn a_link_names_ports_its_children_declare_and_feeds_each_input_once() {
    let (document, children) = composition("pkpd_effect_emax");
    let mut unknown_output = document.clone();
    unknown_output["links"][0]["from"]["port"] = json!("NOPE");
    let message = refusal(&unknown_output, &children);
    assert!(
        message.contains("a link reads output pk.NOPE, which child pk does not declare"),
        "{message}"
    );
    let mut unknown_input = document.clone();
    unknown_input["links"][0]["to"]["port"] = json!("NOPE");
    let message = refusal(&unknown_input, &children);
    assert!(
        message.contains("a link feeds input pd.NOPE, which child pd does not declare"),
        "{message}"
    );
    let mut twice = document.clone();
    let link = twice["links"][0].clone();
    twice["links"].as_array_mut().unwrap().push(link);
    let message = refusal(&twice, &children);
    assert!(
        message.contains("is fed by more than one link"),
        "{message}"
    );
}

#[test]
fn several_children_need_a_named_dose_owner_and_only_the_owner_declares_dose_values() {
    let (mut document, mut children) = composition("pkpd_effect_emax");
    document.as_object_mut().unwrap().remove("dosing");
    let message = refusal(&document, &children);
    assert!(
        message.contains("must name the child that receives the doses (`dosing.child`)"),
        "{message}"
    );
    let (document, _) = composition("pkpd_effect_emax");
    children.get_mut("pd").unwrap()["scientific_model"]["components"][0]["dosing"]["iv"]
        ["dose_values"] = json!({"bioavailability": {"source": "literal", "value": 0.5}});
    let mut document = document;
    repin(&mut document, &children);
    let message = refusal(&document, &children);
    assert!(
        message.contains("child pd declares dose values, but child pk receives the doses"),
        "{message}"
    );
}

#[test]
fn a_processing_node_integrates_an_output_its_child_declares() {
    let (mut document, children) = composition("auc_driven");
    let node = document["processing"][0].clone();
    assert_eq!(
        node["kind"], "integral",
        "the fixture's node is an integral"
    );
    document["processing"][0]["from"]["port"] = json!("NOPE");
    let message = refusal(&document, &children);
    assert!(
        message.contains("integrates output")
            && message.contains("NOPE")
            && message.contains("which child")
            && message.contains("does not declare"),
        "{message}"
    );
}
