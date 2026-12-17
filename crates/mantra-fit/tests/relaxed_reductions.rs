//! Issue #17, stage 7: the relaxed numerical mode sums the population objective and its
//! derivatives over subjects as a fixed pairwise tree, and nothing else about a result changes.
//!
//! Every population-level function here reports its per-subject terms beside their sum, so each
//! sum is checked against the tree (or the left fold) of the terms it was given, written out here
//! and not taken from the accumulator under test. The Hessian-vector operator reports no terms; its
//! are taken from one-subject populations.
//!
//! The execution counters are process-global, so the tests of this file take one lock.

#[path = "support/population_mixture.rs"]
mod support;

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_engine::{evaluate_population, evaluate_population_with_approximation};
use mantra_fit::{fit_with_optimizer, FitConfig, FitResult, OptimizerKind};
use mantra_information::{
    population_agq_nll_observed_hessian_cached,
    population_conditional_nll_implicit_function_theorem_closure,
    population_laplace_nll_implicit_adjoint_gradient,
    population_laplace_nll_implicit_function_theorem_closure,
    population_mixture_laplace_nll_implicit_adjoint_gradient_cached,
    population_mixture_laplace_nll_implicit_function_theorem_closure_cached,
    population_observed_hessian_decomposition, HessianVectorScope, MatrixFreeOperator,
    PopulationLaplaceHessianVectorOperator, PopulationMixtureLaplaceHessianVectorOperator,
};
use mantra_model::{
    load_model_package, ExecutableModelPlan, LaplaceGradientBackend, MarginalApproximation,
    RuntimePolicy,
};
use mantra_types::{ExecutionPolicy, NumericalMode, ReductionOrder};
use serde_json::json;
fn fixture() -> (ExecutableModelPlan, SegmentedPopulation) {
    let plan = load_model_package(include_bytes!(
        "../../../validation/basic/fixtures/simple_initial.model.json"
    ))
    .unwrap()
    .package
    .compile()
    .unwrap();
    let population = compile_event_document(
        &load_event_document(include_bytes!(
            "../../../validation/basic/fixtures/simple_population.events.json"
        ))
        .unwrap()
        .document,
    )
    .unwrap();
    (plan, population)
}

/// The first `count` subjects of `population`.
fn first(population: &SegmentedPopulation, count: usize) -> SegmentedPopulation {
    let subjects = population.subjects[..count].to_vec();
    SegmentedPopulation {
        total_records: subjects.iter().map(|subject| subject.events.len()).sum(),
        subjects,
        declarations: population.declarations.clone(),
    }
}

fn policy(mode: NumericalMode, threads: usize) -> RuntimePolicy {
    RuntimePolicy {
        execution: ExecutionPolicy {
            numerical_mode: mode,
            ..ExecutionPolicy::default()
        },
        num_threads: Some(threads),
        ..RuntimePolicy::default()
    }
}

const MODES: [(NumericalMode, ReductionOrder); 2] = [
    (NumericalMode::Strict, ReductionOrder::OrderedLeftFold),
    (NumericalMode::Relaxed, ReductionOrder::PairwiseTree),
];

/// The sum of `terms` in `order`, as the order is defined.
fn sum(order: ReductionOrder, terms: &[f64]) -> f64 {
    match order {
        ReductionOrder::OrderedLeftFold => {
            let mut total = 0.0;
            for term in terms {
                total += term;
            }
            total
        }
        ReductionOrder::PairwiseTree => {
            let mut level = terms.to_vec();
            while level.len() > 1 {
                level = level
                    .chunks(2)
                    .map(|pair| match pair {
                        [left, right] => left + right,
                        [carried] => *carried,
                        _ => unreachable!("chunks of two"),
                    })
                    .collect();
            }
            level.first().copied().unwrap_or(0.0)
        }
    }
}

fn bits(values: &[f64]) -> Vec<u64> {
    values.iter().map(|value| value.to_bits()).collect()
}

fn flat(matrix: &[Vec<f64>]) -> Vec<f64> {
    matrix.iter().flatten().copied().collect()
}

/// Asserts every entry of `total` is the sum in `order` of that entry of `terms`, and returns how
/// many entries the other order would have summed to different bits.
fn assert_summed(order: ReductionOrder, total: &[f64], terms: &[Vec<f64>], what: &str) -> usize {
    let other = match order {
        ReductionOrder::OrderedLeftFold => ReductionOrder::PairwiseTree,
        ReductionOrder::PairwiseTree => ReductionOrder::OrderedLeftFold,
    };
    let mut discriminating = 0;
    for (entry, value) in total.iter().enumerate() {
        let column: Vec<f64> = terms.iter().map(|term| term[entry]).collect();
        assert_eq!(
            value.to_bits(),
            sum(order, &column).to_bits(),
            "{what}, entry {entry}, {order:?} of {} terms",
            terms.len()
        );
        discriminating += usize::from(sum(other, &column).to_bits() != value.to_bits());
    }
    discriminating
}

/// The largest difference between two results, relative to the larger of the pair.
fn relative_difference(left: &[f64], right: &[f64]) -> f64 {
    assert_eq!(left.len(), right.len());
    left.iter()
        .zip(right)
        .map(|(a, b)| (a - b).abs() / a.abs().max(b.abs()).max(f64::MIN_POSITIVE))
        .fold(0.0, f64::max)
}

#[test]
fn the_laplace_objective_and_its_derivatives_are_summed_in_the_declared_order() {
    let (plan, whole) = fixture();
    // Eight subjects is a full tree; seven carries an unpaired term up two levels.
    for count in [8, 7] {
        let population = first(&whole, count);
        let mut discriminating = 0;
        let mut strict_results: Option<Vec<Vec<f64>>> = None;
        for (mode, order) in MODES {
            let policy = policy(mode, 2);
            let recording = mantra_exec::recording::Recording::new();
            let results = recording.run(|| {
                let evaluation = evaluate_population(&plan, &population, &policy).unwrap();
                let terms: Vec<Vec<f64>> = evaluation
                    .subjects
                    .iter()
                    .map(|subject| vec![subject.laplace_nll])
                    .collect();
                let objective = [evaluation.objective.unwrap()];
                discriminating += assert_summed(order, &objective, &terms, "objective");
                // The evaluation that keeps a failed subject in its report sums on a path of its own.
                let capturing = RuntimePolicy {
                    capture_subject_failures: true,
                    ..policy.clone()
                };
                assert_eq!(
                    evaluate_population(&plan, &population, &capturing)
                        .unwrap()
                        .objective
                        .unwrap()
                        .to_bits(),
                    objective[0].to_bits()
                );

                let (gradient, hessian) = population_laplace_nll_implicit_function_theorem_closure(
                    &plan,
                    &population,
                    &policy,
                )
                .unwrap();
                let terms: Vec<Vec<f64>> = gradient
                    .subjects
                    .iter()
                    .map(|subject| subject.values.clone())
                    .collect();
                discriminating +=
                    assert_summed(order, &gradient.gradient.values, &terms, "closure gradient");
                let terms: Vec<Vec<f64>> = hessian
                    .subjects
                    .iter()
                    .map(|subject| flat(&subject.values))
                    .collect();
                let hessian_values = flat(&hessian.information.values);
                discriminating += assert_summed(order, &hessian_values, &terms, "closure Hessian");

                // The closure of the conditional term alone, which leaves the log-determinant out.
                let (conditional_gradient, conditional_hessian) =
                    population_conditional_nll_implicit_function_theorem_closure(
                        &plan,
                        &population,
                        &policy,
                    )
                    .unwrap();
                let terms: Vec<Vec<f64>> = conditional_gradient
                    .subjects
                    .iter()
                    .map(|subject| subject.values.clone())
                    .collect();
                discriminating += assert_summed(
                    order,
                    &conditional_gradient.gradient.values,
                    &terms,
                    "conditional closure gradient",
                );
                let terms: Vec<Vec<f64>> = conditional_hessian
                    .subjects
                    .iter()
                    .map(|subject| flat(&subject.values))
                    .collect();
                discriminating += assert_summed(
                    order,
                    &flat(&conditional_hessian.information.values),
                    &terms,
                    "conditional closure Hessian",
                );

                let adjoint =
                    population_laplace_nll_implicit_adjoint_gradient(&plan, &population, &policy)
                        .unwrap();
                let terms: Vec<Vec<f64>> = adjoint
                    .gradient
                    .subjects
                    .iter()
                    .map(|subject| subject.values.clone())
                    .collect();
                discriminating += assert_summed(
                    order,
                    &adjoint.gradient.gradient.values,
                    &terms,
                    "adjoint gradient",
                );

                let observed =
                    population_observed_hessian_decomposition(&plan, &population, &policy, 1e-4)
                        .unwrap();
                let terms: Vec<Vec<f64>> = observed
                    .subjects
                    .iter()
                    .map(|subject| flat(&subject.values))
                    .collect();
                let observed_values = flat(&observed.information.values);
                discriminating +=
                    assert_summed(order, &observed_values, &terms, "observed Hessian");

                // The Hessian-vector product: each subject's own product is the operator of a
                // population of that subject alone.
                let operator = |population: &SegmentedPopulation| {
                    PopulationLaplaceHessianVectorOperator::new_with_scope(
                        &plan,
                        population,
                        &policy,
                        None,
                        HessianVectorScope::JointClosureOrder,
                    )
                    .unwrap()
                };
                let whole_operator = operator(&population);
                let direction: Vec<f64> = (0..whole_operator.dimension())
                    .map(|index| 0.3 - 0.11 * index as f64)
                    .collect();
                let product = whole_operator
                    .apply_with_logdet_directional_trace(&direction)
                    .unwrap();
                let single: Vec<_> = population
                    .subjects
                    .iter()
                    .map(|subject| {
                        let alone = SegmentedPopulation {
                            total_records: subject.events.len(),
                            subjects: vec![subject.clone()],
                            declarations: population.declarations.clone(),
                        };
                        operator(&alone)
                            .apply_with_logdet_directional_trace(&direction)
                            .unwrap()
                    })
                    .collect();
                let terms: Vec<Vec<f64>> = single.iter().map(|one| one.hvp.clone()).collect();
                discriminating +=
                    assert_summed(order, &product.hvp, &terms, "Hessian-vector product");
                let terms: Vec<Vec<f64>> = single
                    .iter()
                    .map(|one| vec![one.log_determinant_directional_trace])
                    .collect();
                discriminating += assert_summed(
                    order,
                    &[product.log_determinant_directional_trace],
                    &terms,
                    "log-determinant trace",
                );
                vec![
                    objective.to_vec(),
                    gradient.gradient.values.clone(),
                    hessian_values,
                    adjoint.gradient.gradient.values.clone(),
                    observed_values,
                    product.hvp.clone(),
                ]
            });
            // Every sum these calls opened was opened in the order the policy declares.
            let counted = recording.counters();
            let (declared, other) = match order {
                ReductionOrder::OrderedLeftFold => (
                    counted.reductions_left_fold,
                    counted.reductions_pairwise_tree,
                ),
                ReductionOrder::PairwiseTree => (
                    counted.reductions_pairwise_tree,
                    counted.reductions_left_fold,
                ),
            };
            assert!(declared >= 9, "{mode:?}: {counted:?}");
            assert_eq!(other, 0, "{mode:?}: {counted:?}");

            // A relaxed result does not depend on the thread count either.
            for threads in [1, 5] {
                let policy = self::policy(mode, threads);
                let (gradient, hessian) = population_laplace_nll_implicit_function_theorem_closure(
                    &plan,
                    &population,
                    &policy,
                )
                .unwrap();
                assert_eq!(bits(&gradient.gradient.values), bits(&results[1]));
                assert_eq!(bits(&flat(&hessian.information.values)), bits(&results[2]));
                assert_eq!(
                    evaluate_population(&plan, &population, &policy)
                        .unwrap()
                        .objective
                        .unwrap()
                        .to_bits(),
                    results[0][0].to_bits()
                );
            }
            match &strict_results {
                None => strict_results = Some(results),
                Some(strict) => {
                    // The relaxed numbers are the strict ones to rounding, and not their bits.
                    let mut differing = 0;
                    for (strict, relaxed) in strict.iter().zip(&results) {
                        assert!(relative_difference(strict, relaxed) < 1e-11);
                        differing += usize::from(bits(strict) != bits(relaxed));
                    }
                    assert!(differing >= 3, "{count} subjects: {differing}");
                }
            }
        }
        // The control of `assert_summed`: on these terms the two orders are different numbers
        // in many entries, so a sum taken in the wrong order fails above.
        assert!(discriminating >= 20, "{count} subjects: {discriminating}");
    }
}

#[test]
fn the_quadrature_and_mixture_closures_are_summed_in_the_declared_order() {
    let (plan, whole) = fixture();
    let population = first(&whole, 7);
    let mixture_plan =
        support::two_class_mixture_model(4.0, 6.0, json!({"kind": "fit", "initial": [0.4, 0.6]}));
    let mixture_population = first(&support::balanced_truth_population(), 9);
    let mut discriminating = 0;
    for (mode, order) in MODES {
        let policy = policy(mode, 2);
        let recording = mantra_exec::recording::Recording::new();
        recording.run(|| {
            // Adaptive Gauss-Hermite: the objective's own value, and the closure's.
            let approximation = MarginalApproximation::from_nodes(3).unwrap();
            let evaluation = evaluate_population_with_approximation(
                &plan,
                &population,
                &policy,
                approximation,
                None,
                None,
            )
            .unwrap();
            let terms: Vec<Vec<f64>> = evaluation
                .subjects
                .iter()
                .map(|subject| vec![subject.laplace_nll])
                .collect();
            let objective = evaluation.objective.unwrap();
            discriminating += assert_summed(order, &[objective], &terms, "AGQ objective");
            let closure =
                population_agq_nll_observed_hessian_cached(&plan, &population, &policy, 3, None)
                    .unwrap();
            // The closure sums the marginal values of its own node pass, which are the evaluation's
            // to rounding.
            assert!((closure.objective - objective).abs() < 1e-12 * objective.abs());
            let terms: Vec<Vec<f64>> = closure
                .gradient
                .subjects
                .iter()
                .map(|subject| subject.values.clone())
                .collect();
            discriminating += assert_summed(
                order,
                &closure.gradient.gradient.values,
                &terms,
                "AGQ gradient",
            );
            let hessian = closure.hessian.unwrap();
            let terms: Vec<Vec<f64>> = hessian
                .subjects
                .iter()
                .map(|subject| flat(&subject.values))
                .collect();
            discriminating += assert_summed(
                order,
                &flat(&hessian.information.values),
                &terms,
                "AGQ Hessian",
            );

            // A population mixture with fitted weights: the class-marginalized closure, its
            // gradient-only form and its Hessian-vector operator.
            let closure = population_mixture_laplace_nll_implicit_function_theorem_closure_cached(
                &mixture_plan,
                &mixture_population,
                &policy,
                None,
            )
            .unwrap();
            let gradient_terms: Vec<Vec<f64>> = closure
                .gradient
                .subjects
                .iter()
                .map(|subject| subject.values.clone())
                .collect();
            discriminating += assert_summed(
                order,
                &closure.gradient.gradient.values,
                &gradient_terms,
                "mixture gradient",
            );
            let terms: Vec<Vec<f64>> = closure
                .hessian
                .subjects
                .iter()
                .map(|subject| flat(&subject.values))
                .collect();
            discriminating += assert_summed(
                order,
                &flat(&closure.hessian.information.values),
                &terms,
                "mixture Hessian",
            );
            let adjoint = population_mixture_laplace_nll_implicit_adjoint_gradient_cached(
                &mixture_plan,
                &mixture_population,
                &policy,
            )
            .unwrap();
            let terms: Vec<Vec<f64>> = adjoint
                .gradient
                .subjects
                .iter()
                .map(|subject| subject.values.clone())
                .collect();
            discriminating += assert_summed(
                order,
                &adjoint.gradient.gradient.values,
                &terms,
                "mixture adjoint gradient",
            );

            let operator = |population: &SegmentedPopulation| {
                PopulationMixtureLaplaceHessianVectorOperator::new(
                    &mixture_plan,
                    population,
                    &policy,
                )
                .unwrap()
            };
            let whole_operator = operator(&mixture_population);
            let theta = closure.gradient.gradient.values.len();
            // The theta block only: the weight block of the product is not a sum over subjects.
            let mut direction = vec![0.0; whole_operator.dimension()];
            for (index, value) in direction.iter_mut().take(theta).enumerate() {
                *value = 0.2 + 0.07 * index as f64;
            }
            let product = whole_operator.apply(&direction).unwrap();
            let terms: Vec<Vec<f64>> = mixture_population
                .subjects
                .iter()
                .map(|subject| {
                    let alone = SegmentedPopulation {
                        total_records: subject.events.len(),
                        subjects: vec![subject.clone()],
                        declarations: mixture_population.declarations.clone(),
                    };
                    operator(&alone).apply(&direction).unwrap()[..theta].to_vec()
                })
                .collect();
            discriminating += assert_summed(
                order,
                &product[..theta],
                &terms,
                "mixture Hessian-vector product",
            );
        });
        let counted = recording.counters();
        let other = match order {
            ReductionOrder::OrderedLeftFold => counted.reductions_pairwise_tree,
            ReductionOrder::PairwiseTree => counted.reductions_left_fold,
        };
        assert_eq!(other, 0, "{mode:?}: {counted:?}");
    }
    assert!(discriminating >= 20, "{discriminating}");
}

/// A relaxed fit is a fit of the same objective: it ends where the strict fit ends to the
/// optimizer's own tolerance, says which mode it ran under, and is the same at every thread
/// count. The strict fit's result says nothing, so it is the result it was before the mode existed.
#[test]
fn a_relaxed_fit_names_its_mode_and_ends_where_the_strict_fit_does() {
    let (plan, population) = fixture();
    let config = FitConfig {
        max_iterations: 300,
        ..FitConfig::default()
    };
    let adjoint = RuntimePolicy {
        laplace_gradient_backend: LaplaceGradientBackend::ImplicitAdjoint,
        ..RuntimePolicy::default()
    };
    for (optimizer, base) in [
        (OptimizerKind::Rtr, RuntimePolicy::default()),
        (OptimizerKind::Lbfgs, adjoint),
    ] {
        let fit = |mode: NumericalMode, threads: usize| {
            let policy = RuntimePolicy {
                execution: ExecutionPolicy {
                    numerical_mode: mode,
                    ..ExecutionPolicy::default()
                },
                num_threads: Some(threads),
                ..base.clone()
            };
            fit_with_optimizer(optimizer, &plan, &population, &policy, &config).unwrap()
        };
        let strict = fit(NumericalMode::Strict, 2);
        assert_eq!(strict.execution, None);
        assert!(!serde_json::to_string(&strict)
            .unwrap()
            .contains("execution"));

        let recording = mantra_exec::recording::Recording::new();
        let relaxed = recording.run(|| fit(NumericalMode::Relaxed, 2));
        let counted = recording.counters();
        assert!(counted.reductions_pairwise_tree > 0, "{counted:?}");
        assert_eq!(counted.reductions_left_fold, 0, "{counted:?}");

        let written = serde_json::to_value(&relaxed).unwrap();
        assert_eq!(
            written["execution"],
            json!({"numerical_mode": "relaxed", "reduction": "pairwise_tree"})
        );
        assert_eq!(
            serde_json::to_value(fit(NumericalMode::Relaxed, 1)).unwrap(),
            written,
            "{optimizer:?}"
        );
        assert_eq!(
            serde_json::to_value(fit(NumericalMode::Relaxed, 5)).unwrap(),
            written,
            "{optimizer:?}"
        );

        assert!(
            strict.converged && relaxed.converged,
            "{optimizer:?}: {} {} after {} and {} iterations",
            strict.converged,
            relaxed.converged,
            strict.iterations.len(),
            relaxed.iterations.len()
        );
        // The end point as a whole: two sums in different orders can round to the same
        // objective at estimates that differ in their last bits.
        let bits = |fit: &FitResult| -> Vec<u64> {
            std::iter::once(fit.objective)
                .chain(fit.model.parameters.iter().map(|parameter| parameter.value))
                .map(f64::to_bits)
                .collect()
        };
        assert_ne!(
            bits(&strict),
            bits(&relaxed),
            "{optimizer:?}: the relaxed mode reached nothing"
        );
        assert!(
            (strict.objective - relaxed.objective).abs() < 1e-9 * strict.objective.abs(),
            "{optimizer:?}"
        );
        for (strict, relaxed) in strict
            .model
            .parameters
            .iter()
            .zip(&relaxed.model.parameters)
        {
            assert!(
                (strict.value - relaxed.value).abs() < 1e-6 * strict.value.abs(),
                "{optimizer:?}: {} against {}",
                strict.value,
                relaxed.value
            );
        }
    }
}

/// The execution contract's `ColumnSum` is what a population closure does with its subjects'
/// terms: handed those terms as one flat buffer, the host backend returns the closure's own
/// gradient and Hessian bit for bit, in either order. A device backend is held to that outcome.
#[test]
fn the_host_backend_reproduces_a_closure_from_its_subject_terms() {
    use mantra_exec::backend::{dispatch, BatchOperation, BatchRequest, Fallback, HostBackend};
    let (plan, whole) = fixture();
    let population = first(&whole, 7);
    for (mode, order) in MODES {
        let (gradient, hessian) = population_laplace_nll_implicit_function_theorem_closure(
            &plan,
            &population,
            &policy(mode, 2),
        )
        .unwrap();
        let width = gradient.gradient.values.len();
        let gradient_terms: Vec<f64> = gradient
            .subjects
            .iter()
            .flat_map(|subject| subject.values.iter().copied())
            .collect();
        let hessian_terms: Vec<f64> = hessian
            .subjects
            .iter()
            .flat_map(|subject| flat(&subject.values))
            .collect();
        for (width, terms, total) in [
            (width, &gradient_terms, gradient.gradient.values.clone()),
            (
                width * width,
                &hessian_terms,
                flat(&hessian.information.values),
            ),
        ] {
            let request = BatchRequest::new(
                BatchOperation::ColumnSum {
                    width,
                    values: terms,
                },
                order,
            );
            let outcome = dispatch(&HostBackend, &request, Fallback::Refuse).unwrap();
            assert_eq!(outcome.accepted(), population.subjects.len());
            assert_eq!(bits(&outcome.values), bits(&total), "{mode:?}");
        }
    }
}
