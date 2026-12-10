//! Issue #391: a `categorical_condition` in an individual parameter that a `generic_ode` derivative
//! reads compiles, and means what it means anywhere else.
//!
//! The oracle is the same factor written inside the derivative, which compiled before the fix and
//! is held by its own tests (`categorical_condition_desugars_and_is_correct_inside_generic_ode_
//! derivatives`). Moved into `CL_i`, it must give each subject the same conditional negative
//! log-likelihood, and the same gradient and Hessian over `[fixed_log; eta]`, the male factor's
//! coordinate included. The negative control picks the wrong branch and must disagree.

use mantra_data::SubjectEvents;
use mantra_engine::conditional_nll_joint_gradient_hessian;
use mantra_model::{load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy};
use serde_json::{json, Value};

const ROOT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../");
const MODEL: &str = "validation/categorical_covariates/fixtures/truth_sex_generic_ode.model.json";
const EVENTS: &str =
    "validation/categorical_covariates/fixtures/population_sex_generic_ode.events.json";

fn fixture() -> Value {
    serde_json::from_slice(&std::fs::read(format!("{ROOT}{MODEL}")).unwrap()).unwrap()
}

/// The fixture with the sex factor read through `SEXF_i = categorical_condition(SEX, equal_to =
/// LEVEL, 1, SEX_MALE_FACTOR)` in `CL_i`, and the derivative reading `CL_i` alone.
fn through_individual(level: &str) -> Value {
    let mut package = fixture();
    let model = &mut package["scientific_model"];
    let derivative = &mut model["components"][0]["derivatives"][0];
    let factor = derivative["arg"]["args"][1].clone();
    assert_eq!(factor["op"], "categorical_condition");
    *derivative = json!({"op": "negate", "arg": derivative["arg"]["args"][0].clone()});
    let mut condition = factor;
    condition["equal_to"] = json!(level);
    let individuals = model["individual_parameters"].as_array_mut().unwrap();
    individuals.push(json!({"id": "SEXF_i", "unit": {"symbol": "1"}, "expression": condition}));
    let cl = individuals.iter_mut().find(|p| p["id"] == "CL_i").unwrap();
    cl["expression"]["args"][1] = json!({"op": "individual", "id": "SEXF_i"});
    package
}

fn subjects(package: &Value) -> Vec<(ExecutableModelPlan, SubjectEvents)> {
    let plan = load_model_package(&serde_json::to_vec(package).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap();
    let document =
        mantra_data::load_event_document(&std::fs::read(format!("{ROOT}{EVENTS}")).unwrap())
            .unwrap()
            .document;
    let population = mantra_data::compile_event_document(&document).unwrap();
    let plan =
        mantra_engine::covariates::bind_series_backed_covariates(plan, &population.declarations)
            .unwrap();
    population
        .subjects
        .into_iter()
        .map(|subject| {
            let bound = mantra_engine::covariates::bind_subject_covariates(&plan, &subject)
                .unwrap()
                .unwrap_or_else(|| plan.clone());
            (bound, subject)
        })
        .collect()
}

type Derivatives = (f64, Vec<f64>, Vec<Vec<f64>>);

fn evaluate(package: &Value) -> Vec<Derivatives> {
    subjects(package)
        .iter()
        .map(|(plan, subject)| {
            conditional_nll_joint_gradient_hessian(
                plan,
                subject,
                &[0.2],
                GenericOdeSolverPolicy::default(),
            )
            .unwrap()
        })
        .collect()
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-6 * a.abs().max(b.abs()).max(1.0)
}

fn agree(a: &Derivatives, b: &Derivatives) -> bool {
    close(a.0, b.0)
        && a.1.iter().zip(&b.1).all(|(x, y)| close(*x, *y))
        && a.2
            .iter()
            .zip(&b.2)
            .all(|(r, s)| r.iter().zip(s).all(|(x, y)| close(*x, *y)))
}

#[test]
fn a_condition_in_an_individual_parameter_equals_the_same_condition_in_the_derivative() {
    let oracle = evaluate(&fixture());
    let moved = evaluate(&through_individual("F"));
    assert_eq!(oracle.len(), 60);
    for (subject, (a, b)) in oracle.iter().zip(&moved).enumerate() {
        assert!(
            agree(a, b),
            "subject {subject}: in the derivative {a:?}, in CL_i {b:?}"
        );
    }
    // The wrong branch gives every subject the other sex's clearance: the comparison above sees it.
    let wrong = evaluate(&through_individual("M"));
    let disagreeing = oracle
        .iter()
        .zip(&wrong)
        .filter(|(a, b)| !agree(a, b))
        .count();
    assert_eq!(disagreeing, 60, "the wrong branch must move every subject");
}
