//! The matrix-free operators' products and their refusals:
//!
//! - the weighted-Jacobian operator multiplies `sum_r w_r g_r g_r^T v` and the observed-Hessian
//!   operator `sum_i H_i v`, each checked against the product written out by hand, and each
//!   refuses a vector of the wrong dimension;
//! - the directional Hessian-vector product refuses a direction of the wrong dimension;
//! - the mixture Hessian-vector operator refuses a plan with no mixture, and a vector of the
//!   wrong dimension;
//! - the fixed-effect-block Laplace Hessian-vector operator refuses a plan that reads an `omega`
//!   cell, whose product must be taken along the covariance chart, which the full scope does.

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_information::matrix_free::{
    directional_laplace_hessian_vector_product, MatrixFreeObservedHessian, MatrixFreeOperator,
    MatrixFreeWeightedJacobian, WeightedRecordSensitivity,
};
use mantra_information::{
    HessianVectorScope, InformationKind, PopulationLaplaceHessianVectorOperator,
    PopulationMixtureLaplaceHessianVectorOperator,
};
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};

fn plan_of(bytes: &[u8]) -> ExecutableModelPlan {
    load_model_package(bytes)
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn population_of(bytes: &[u8]) -> SegmentedPopulation {
    compile_event_document(&load_event_document(bytes).unwrap().document).unwrap()
}

fn simple() -> (ExecutableModelPlan, SegmentedPopulation) {
    (
        plan_of(include_bytes!(
            "../../../validation/basic/fixtures/simple_initial.model.json"
        )),
        population_of(include_bytes!(
            "../../../validation/basic/fixtures/simple_population.events.json"
        )),
    )
}

#[test]
fn the_weighted_jacobian_product_is_the_sum_of_weighted_outer_products() {
    let operator = MatrixFreeWeightedJacobian {
        dimension: 2,
        records: vec![
            WeightedRecordSensitivity {
                weight: 2.0,
                gradient: vec![1.0, 3.0],
            },
            WeightedRecordSensitivity {
                weight: 0.5,
                gradient: vec![-2.0, 4.0],
            },
        ],
        parameter_names: vec!["a".into(), "b".into()],
        kind: InformationKind::IndividualExpectedFimAtEtaZero,
    };
    assert_eq!(operator.dimension(), 2);
    // I = 2 [1 3; 3 9] + 0.5 [4 -8; -8 16] = [4 2; 2 26]; I [1, -1] = [2, -24].
    assert_eq!(operator.apply(&[1.0, -1.0]).unwrap(), vec![2.0, -24.0]);
    let error = operator.apply(&[1.0, 2.0, 3.0]).unwrap_err().to_string();
    assert!(
        error.contains("vector dimension mismatch: expected 2, got 3"),
        "{error}"
    );
}

#[test]
fn the_observed_hessian_product_sums_the_subjects_blocks() {
    let operator = MatrixFreeObservedHessian {
        dimension: 2,
        subject_hessians: vec![
            vec![vec![2.0, 1.0], vec![1.0, 3.0]],
            vec![vec![1.0, -1.0], vec![-1.0, 5.0]],
        ],
        parameter_names: vec!["a".into(), "b".into()],
    };
    // H = [3 0; 0 8]; H [2, 0.5] = [6, 4].
    assert_eq!(operator.apply(&[2.0, 0.5]).unwrap(), vec![6.0, 4.0]);
    let error = operator.apply(&[1.0]).unwrap_err().to_string();
    assert!(
        error.contains("vector dimension mismatch: expected 2, got 1"),
        "{error}"
    );
}

#[test]
fn a_direction_of_the_wrong_dimension_is_refused() {
    let (plan, population) = simple();
    let p = plan.fixed_parameter_ids.len();
    let error = directional_laplace_hessian_vector_product(
        &plan,
        &population,
        &RuntimePolicy::default(),
        &vec![1.0; p + 2],
        1e-4,
    )
    .unwrap_err()
    .to_string();
    assert!(
        error.contains(&format!(
            "direction dimension mismatch: expected {p}, got {}",
            p + 2
        )),
        "{error}"
    );
}

#[test]
fn the_mixture_operator_refuses_a_plan_without_a_mixture_and_a_wrong_vector() {
    let (plan, population) = simple();
    let error = PopulationMixtureLaplaceHessianVectorOperator::new(
        &plan,
        &population,
        &RuntimePolicy::default(),
    )
    .err()
    .unwrap()
    .to_string();
    assert!(
        error.contains(
            "PopulationMixtureLaplaceHessianVectorOperator needs a population_mixture-bearing"
        ),
        "{error}"
    );

    let mixture = plan_of(include_bytes!(
        "../../../validation/population_mixture/fixtures/two_class_recovery.model.json"
    ));
    let population = population_of(include_bytes!(
        "../../../fixtures/one_compartment_oral.events.json"
    ));
    let operator = PopulationMixtureLaplaceHessianVectorOperator::new(
        &mixture,
        &population,
        &RuntimePolicy::default(),
    )
    .unwrap();
    let n = operator.dimension();
    assert!(n > 0);
    let error = operator.apply(&vec![0.0; n + 1]).unwrap_err().to_string();
    assert!(
        error.contains(&format!(
            "vector dimension mismatch: expected {n}, got {}",
            n + 1
        )),
        "{error}"
    );
    // The zero direction has the zero product.
    assert!(operator
        .apply(&vec![0.0; n])
        .unwrap()
        .iter()
        .all(|v| *v == 0.0));
}

#[test]
fn the_fixed_effect_block_operator_refuses_an_omega_cell_read() {
    let plan = plan_of(include_bytes!(
        "../../../validation/omega_sigma_leaves/fixtures/omega_mean_scale_variance_form.model.json"
    ));
    let population = population_of(include_bytes!(
        "../../../validation/omega_sigma_leaves/fixtures/omega_mean_scale.events.json"
    ));
    let policy = RuntimePolicy::default();
    let error = PopulationLaplaceHessianVectorOperator::new(&plan, &population, &policy, None)
        .err()
        .unwrap()
        .to_string();
    assert!(
        error.contains(
            "the fixed-effect-block Hessian-vector scope does not support an omega leaf read"
        ),
        "{error}"
    );
    // The joint scope takes the product along the covariance chart.
    assert!(PopulationLaplaceHessianVectorOperator::new_with_scope(
        &plan,
        &population,
        &policy,
        None,
        HessianVectorScope::JointClosureOrder,
    )
    .is_ok());
}
