//! The model without its random effects held at zero (issue #494): what each section that names
//! an effect becomes, and what has no such form. `mantra-fit`'s test of the same name compares
//! the fits.

use mantra_model::held::{resolve_held_parameters, HeldParameterRequest, HeldTarget};
use mantra_model::held_zero_form::HeldZeroForm;
use mantra_model::{load_model_package, ExecutableModelPlan};
use mantra_types::{Result, SemanticId};
use serde_json::{json, Value};

const ORAL: &str = "fixtures/one_compartment_oral.model.json";
const BOUNDED: &str = "fixtures/one_compartment_oral_bounded_iiv.model.json";
const MIXTURE: &str = "validation/population_mixture/fixtures/two_class_recovery.model.json";
const FREM: &str = "fixtures/frem/one_compartment_oral_frem.model.json";
const LUMPED: &str = "fixtures/one_compartment_oral_iov_lumped.model.json";

fn compiled(path: &str, edit: impl FnOnce(&mut Value)) -> ExecutableModelPlan {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut document: Value =
        serde_json::from_slice(&std::fs::read(root.join(path)).unwrap()).unwrap();
    edit(&mut document["scientific_model"]);
    load_model_package(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

/// The subject block's row and column of `effect` set to zero.
fn zero(model: &mut Value, effect: &str) {
    let block = &mut model["random_effects"][0];
    let effects = block["effects"].as_array().unwrap();
    let at = effects.iter().position(|e| e == effect).unwrap();
    let n = effects.len();
    for i in 0..n {
        block["covariance"][at][i] = json!(0.0);
        block["covariance"][i][at] = json!(0.0);
    }
}

fn held(plan: &ExecutableModelPlan, effect: &str) -> Result<ExecutableModelPlan> {
    let request = HeldParameterRequest::new(vec![HeldTarget::RandomEffectGroup {
        block: plan.model.random_effects[0].id.clone(),
        effects: vec![SemanticId(effect.into())],
    }]);
    plan.with_held_parameters(&resolve_held_parameters(&plan.model, &request)?)
}

fn form(plan: &ExecutableModelPlan, effect: &str) -> Result<HeldZeroForm> {
    HeldZeroForm::of(&held(plan, effect)?).map(Option::unwrap)
}

/// The individual values agree with the source's at a zero for the effect.
fn same_individuals(form: &HeldZeroForm, eta: &[f64]) {
    assert_eq!(
        form.plan().individual_values(eta).unwrap(),
        form.source()
            .individual_values(&form.expanded(eta))
            .unwrap()
    );
}

/// The compiled copy is the recompiled model's own: a plan holds two, and a form that wrote one
/// of them would evaluate the other.
#[test]
fn the_plan_is_what_its_model_compiles_to() {
    let form = form(&compiled(ORAL, |m| zero(m, "ETA_KA")), "ETA_KA").unwrap();
    let fresh = form.plan().model.clone().compile().unwrap();
    assert_eq!(form.plan().omega, fresh.omega);
    assert_eq!(form.plan().eta_ids, fresh.eta_ids);
    assert_eq!(form.plan().omega, [[0.09, 0.01], [0.01, 0.09]]);
    same_individuals(&form, &[0.3, -0.2]);
}

/// A fitted model of the form comes back with every value the fit wrote and the zero row; a
/// restore that lost the factor or shifted a row differs.
#[test]
fn a_fitted_model_is_restored_with_its_factor() {
    let form = form(&compiled(ORAL, |m| zero(m, "ETA_V")), "ETA_V").unwrap();
    let mut fitted = form.plan().model.clone();
    fitted.parameters[0].value = 7.5;
    fitted.random_effects[0].covariance = vec![vec![0.04, 0.02], vec![0.02, 0.26]];
    fitted.random_effects[0].covariance_cholesky = Some(vec![vec![0.2, 0.0], vec![0.1, 0.5]]);
    let restored = form.restored(&fitted).unwrap();
    assert_eq!(restored.model.parameters[0].value, 7.5);
    let block = &restored.model.random_effects[0];
    assert_eq!(
        block.covariance,
        [[0.04, 0.0, 0.02], [0.0, 0.0, 0.0], [0.02, 0.0, 0.26]]
    );
    assert_eq!(
        block.covariance_cholesky.as_ref().unwrap()[2],
        [0.1, 0.0, 0.5]
    );
    assert_eq!(restored.held_zero_omega_indices(), [1].into());
}

/// A `bounded_variability` declaration left with no effect is its parameter's own value.
#[test]
fn a_bounded_variability_declaration_loses_the_effect() {
    let form = form(&compiled(BOUNDED, |m| zero(m, "ETA_KA")), "ETA_KA").unwrap();
    let left: Vec<&str> = (form.plan().model.bounded_variability.iter())
        .map(|declared| declared.id.0.as_str())
        .collect();
    assert_eq!(left, ["BV_CL", "BV_V"]);
    let values = form.plan().individual_values(&[0.3, -0.2]).unwrap();
    assert!((values[&SemanticId("Ka_i".into())] - 1.2).abs() < 1e-14);
}

/// A mixture class's own covariance loses the row with the block's, and a class in which the
/// effect varies has no form.
#[test]
fn a_mixture_class_keeps_its_own_covariance() {
    let class = |own: Value| {
        compiled(MIXTURE, |model| {
            zero(model, "ETA_KA");
            let block = model["random_effects"][0]["id"]
                .as_str()
                .unwrap()
                .to_owned();
            model["population_mixture"]["classes"][1]["random_effect_covariance_overrides"] =
                json!({ block: own });
        })
    };
    let zero_there = class(json!([[0.2, 0.0, 0.0], [0.0, 0.3, 0.0], [0.0, 0.0, 0.0]]));
    let form = form(&zero_there, "ETA_KA").unwrap();
    let mixture = form.plan().model.population_mixture.as_ref().unwrap();
    let own = mixture.classes[1]
        .random_effect_covariance_overrides
        .values()
        .next()
        .unwrap();
    assert_eq!(own, &[[0.2, 0.0], [0.0, 0.3]]);
    // A fit's estimate of the class's covariance comes back with the row, and is not its start.
    let mut fitted = form.plan().model.clone();
    let class_of = |model: &mut mantra_model::ScientificModel, value: Vec<Vec<f64>>| {
        let class = &mut model.population_mixture.as_mut().unwrap().classes[1];
        *class
            .random_effect_covariance_overrides
            .values_mut()
            .next()
            .unwrap() = value;
    };
    class_of(&mut fitted, vec![vec![0.5, 0.0], vec![0.0, 0.6]]);
    let restored = form.restored(&fitted).unwrap();
    let own = restored.model.population_mixture.as_ref().unwrap().classes[1]
        .random_effect_covariance_overrides
        .values()
        .next()
        .unwrap();
    assert_eq!(own, &[[0.5, 0.0, 0.0], [0.0, 0.6, 0.0], [0.0, 0.0, 0.0]]);

    let varies = class(json!([[0.2, 0.0, 0.0], [0.0, 0.3, 0.0], [0.0, 0.0, 0.1]]));
    let error = self::form(&varies, "ETA_KA").unwrap_err().to_string();
    assert!(error.contains("mixture class"), "{error}");
}

/// A FREM plan's response effect leaves the joint block, its covariates' rows stay.
#[test]
fn a_frem_response_effect_leaves_the_joint_block() {
    let form = form(&compiled(FREM, |m| zero(m, "ETA_KA")), "ETA_KA").unwrap();
    let effects: Vec<&str> = (form.plan().model.random_effects[0].effects.iter())
        .map(|e| e.0.as_str())
        .collect();
    assert_eq!(effects, ["ETA_CL", "ETA_V", "Z_WT", "Z_AGE"]);
    assert_eq!(
        form.plan().eta_dimension() + 1,
        form.source().eta_dimension()
    );
    let back = form.restored(&form.plan().model.clone()).unwrap();
    assert_eq!(
        back.model.random_effects[0].covariance,
        form.source().model.random_effects[0].covariance
    );
}

/// What ties the effect to a fixed number of others is refused by name.
#[test]
fn a_lumped_occasion_effect_is_refused() {
    let plan = compiled(LUMPED, |model| {
        let block = &mut model["random_effects"][0];
        block.as_object_mut().unwrap().remove("same");
        zero(model, "ETA_CL_OCC2");
    });
    let error = form(&plan, "ETA_CL_OCC2").unwrap_err().to_string();
    assert!(
        error.contains("ETA_CL_OCC2") && error.contains("iov_lumped"),
        "{error}"
    );
}
