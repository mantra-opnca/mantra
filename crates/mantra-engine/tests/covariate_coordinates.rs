//! A covariate carried as a fixed coordinate (issue #207,
//! `ExecutableModelPlan::with_covariate_coordinates`): the derivative columns it adds are the
//! prediction's derivatives in the covariate, and it changes nothing else.
//!
//! The comparison is with central differences of the unchanged plan in the subject's own covariate
//! record, so the wrong implementations it targets are a column that is not the covariate's (a
//! chart applied, a stale value, another subject's value) and a pass that moves the columns it
//! had. The closed-form comparison is `mantra-reference`'s `aggregation` oracle.

use mantra_data::declared_values::SeriesValue;
use mantra_data::{compile_event_document, load_event_document, EventKind, SubjectEvents};
use mantra_engine::covariates::bind_subject_covariates;
use mantra_engine::{
    simulate_subject_with_joint_second_order_sensitivities, PredictionJointSecondOrderSensitivity,
};
use mantra_model::{load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy};
use mantra_types::SemanticId;
use serde_json::{json, Value};
use std::path::PathBuf;

const WEIGHT: f64 = 82.0;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// The fixture's model with its first individual parameter multiplied by `WT / 70`, and its
/// events with `WT` declared and given to every subject.
fn case(model: &str, events: &str) -> (ExecutableModelPlan, Vec<SubjectEvents>) {
    let mut package: Value =
        serde_json::from_slice(&std::fs::read(root().join(model)).unwrap()).unwrap();
    let parameter = &mut package["scientific_model"]["individual_parameters"][0];
    let expression = parameter["expression"].take();
    parameter["expression"] = json!({
        "op": "multiply",
        "args": [
            expression,
            {"op": "divide",
             "numerator": {"op": "covariate", "id": "WT"},
             "denominator": {"op": "constant", "value": 70.0}}
        ]
    });
    let plan = load_model_package(&serde_json::to_vec(&package).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap();

    let mut document: Value =
        serde_json::from_slice(&std::fs::read(root().join(events)).unwrap()).unwrap();
    document["schema_version"] = json!("mantra.events/v1alpha5");
    document["covariates"] = json!([{
        "id": "WT",
        "value": {"type": "numeric", "unit": "kg", "lower": 1.0, "upper": 400.0},
        "missingness": {"policy": "forbidden"}
    }]);
    let records = document["records"].as_array_mut().unwrap();
    for record in records.iter_mut() {
        if record["kind"] == "bolus_dose" {
            record["kind"] = json!("dose");
            record["administration"] = json!("iv");
        }
    }
    let mut subjects: Vec<Value> = Vec::new();
    for record in records.iter() {
        if !subjects.contains(&record["subject"]) {
            subjects.push(record["subject"].clone());
        }
    }
    let mut row = records
        .iter()
        .map(|record| record["source_row"].as_u64().unwrap())
        .max()
        .unwrap();
    for subject in subjects {
        row += 1;
        records.push(json!({
            "subject": subject, "time": 0.0, "order": null, "source_row": row,
            "kind": "covariate_value", "covariate": "WT", "value": WEIGHT
        }));
    }
    let loaded = load_event_document(&serde_json::to_vec(&document).unwrap()).unwrap();
    let population = compile_event_document(&loaded.document).unwrap();
    (plan, population.subjects)
}

fn at_weight(subject: &SubjectEvents, weight: f64) -> SubjectEvents {
    let mut moved = subject.clone();
    let mut written = 0;
    for event in &mut moved.events {
        if let EventKind::CovariateValue { value, .. } = &mut event.event {
            *value = Some(SeriesValue::Number(weight));
            written += 1;
        }
    }
    assert_eq!(written, 1);
    moved
}

/// The pass on the plan bound to the subject's covariates, as every caller of it binds them.
fn sensitivities(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
) -> mantra_types::Result<Vec<PredictionJointSecondOrderSensitivity>> {
    let bound = bind_subject_covariates(plan, subject)?.expect("the model reads a covariate");
    simulate_subject_with_joint_second_order_sensitivities(
        &bound,
        subject,
        eta,
        GenericOdeSolverPolicy::default(),
    )
}

fn close(actual: f64, expected: f64, tolerance: f64, what: &str) {
    let scale = expected.abs().max(1e-6);
    assert!(
        (actual - expected).abs() <= tolerance * scale,
        "{what}: {actual} against {expected}"
    );
}

#[derive(Clone, Copy)]
enum Carried {
    Bitwise,
    WithinSolverTolerance,
}

/// `step` is the central difference's step as a share of the weight, and `tolerance` what its
/// first derivatives are held to (second derivatives to a hundred times that).
fn check(model: &str, events: &str, step: f64, tolerance: f64, carried: Carried) {
    let (plan, subjects) = case(model, events);
    let p = plan.fixed_parameter_ids.len();
    let q = plan.eta_ids.len();
    let coordinates = plan
        .with_covariate_coordinates(&[SemanticId("WT".into())])
        .unwrap();
    assert_eq!(coordinates.fixed_parameter_ids.len(), p + 1);
    let eta = vec![0.17; q];
    // Positions of the plan's own coordinates among the widened ones: `[fixed; WT; eta]`.
    let own: Vec<usize> = (0..p).chain(p + 1..p + 1 + q).collect();
    let h = step * WEIGHT;

    let subject = &subjects[0];
    let pass = |subject: &SubjectEvents| sensitivities(&plan, subject, &eta).unwrap();
    let base = pass(subject);
    let up = pass(&at_weight(subject, WEIGHT + h));
    let down = pass(&at_weight(subject, WEIGHT - h));
    let widened = sensitivities(&coordinates, subject, &eta).unwrap();
    assert_eq!(base.len(), widened.len());
    let mut compared = 0;
    for (index, (base, widened)) in base.iter().zip(&widened).enumerate() {
        // What the pass had is what it has: to the bit on a closed-form kernel, and within the
        // integrator's tolerance where the added column enters its step control.
        let same = |a: f64, b: f64, what: &str| match carried {
            Carried::Bitwise => assert_eq!(a.to_bits(), b.to_bits(), "{what}"),
            Carried::WithinSolverTolerance => {
                if a.abs() > 1e-8 || b.abs() > 1e-8 {
                    close(b, a, 1e-6, what);
                }
            }
        };
        same(
            base.prediction.prediction,
            widened.prediction.prediction,
            "prediction",
        );
        assert_eq!(widened.gradient.len(), p + 1 + q);
        for (a, &i) in own.iter().enumerate() {
            same(base.gradient[a], widened.gradient[i], "gradient");
            for (b, &j) in own.iter().enumerate() {
                same(base.hessian[a][b], widened.hessian[i][j], "hessian");
            }
        }
        if base.prediction.prediction.abs() < 1e-8 {
            continue;
        }
        let (up, down) = (&up[index], &down[index]);
        let first = (up.prediction.prediction - down.prediction.prediction) / (2.0 * h);
        close(widened.gradient[p], first, tolerance, "d prediction / d WT");
        let second = (up.prediction.prediction - 2.0 * base.prediction.prediction
            + down.prediction.prediction)
            / (h * h);
        close(
            widened.hessian[p][p],
            second,
            100.0 * tolerance,
            "d2 prediction / d WT2",
        );
        for (a, &i) in own.iter().enumerate() {
            let mixed = (up.gradient[a] - down.gradient[a]) / (2.0 * h);
            if mixed.abs() < 1e-10 && widened.hessian[p][i].abs() < 1e-10 {
                continue;
            }
            close(widened.hessian[p][i], mixed, tolerance, "mixed derivative");
            close(
                widened.hessian[i][p],
                widened.hessian[p][i],
                1e-12,
                "symmetry",
            );
        }
        compared += 1;
    }
    assert!(compared >= 2, "{model}: {compared} records compared");
}

#[test]
fn analytical_kernel_carries_a_covariate_coordinate() {
    check(
        "validation/basic/fixtures/simple_initial.model.json",
        "validation/basic/fixtures/simple_population.events.json",
        1e-4,
        1e-6,
        Carried::Bitwise,
    );
}

#[test]
fn matrix_exponential_kernel_carries_a_covariate_coordinate() {
    check(
        "fixtures/two_compartment_matrix_exponential.model.json",
        "fixtures/two_compartment_matrix_exponential.events.json",
        1e-4,
        1e-6,
        Carried::Bitwise,
    );
}

#[test]
fn generic_ode_kernel_carries_a_covariate_coordinate() {
    check(
        "fixtures/one_compartment_iv_bolus_michaelis_menten.model.json",
        "fixtures/one_compartment_iv_bolus_michaelis_menten.events.json",
        1e-3,
        1e-4,
        Carried::WithinSolverTolerance,
    );
}

#[test]
fn a_covariate_coordinate_is_refused_where_it_is_not_one_number() {
    let (plan, subjects) = case(
        "validation/basic/fixtures/simple_initial.model.json",
        "validation/basic/fixtures/simple_population.events.json",
    );
    let weight = SemanticId("WT".into());
    let unread = plan
        .with_covariate_coordinates(&[SemanticId("AGE".into())])
        .unwrap_err()
        .to_string();
    assert!(
        unread.contains("not a covariate the model reads"),
        "{unread}"
    );
    let twice = plan
        .with_covariate_coordinates(&[weight.clone(), weight.clone()])
        .unwrap_err()
        .to_string();
    assert!(twice.contains("named twice"), "{twice}");

    // A subject that gives the covariate no value is refused by name, never run at a default.
    let coordinates = plan.with_covariate_coordinates(&[weight]).unwrap();
    let mut silent = subjects[0].clone();
    silent
        .events
        .retain(|event| !matches!(event.event, EventKind::CovariateValue { .. }));
    let refused = sensitivities(&coordinates, &silent, &vec![0.0; plan.eta_ids.len()])
        .unwrap_err()
        .to_string();
    assert!(refused.contains("carried as a coordinate"), "{refused}");
}
