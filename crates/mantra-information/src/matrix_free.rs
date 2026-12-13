//! Matrix-free information operators and Hessian-vector products (HVP).
//!
//! Provides linear operator abstractions that evaluate information-vector products
//! `v -> I * v` and Hessian-vector products without assembling dense p x p matrices,
//! running in O(N_records * p) time with minimal auxiliary memory.

use mantra_data::{SegmentedPopulation, SubjectEvents};
use mantra_engine::evaluate_subject;
use mantra_model::{ExecutableModelPlan, GenericOdeSolverPolicy, RuntimePolicy};
use mantra_types::{MantraError, Result};

use crate::population_conditional_nll_closure::population_laplace_nll_implicit_function_theorem_closure;
use crate::{
    classify_record_state, fisher_weight, parameter_names, subject_laplace_hessian, InformationKind,
};

/// Shared matrix-free linear-operator boundary (issue #166): also consumed by `mantra-fit`'s
/// RTR trust-region solver, so it lives in `mantra-manifolds`, which both crates depend on.
pub use mantra_manifolds::MatrixFreeOperator;

/// Sensitivity gradient and Fisher weight for a single contributing record.
#[derive(Debug, Clone, PartialEq)]
pub struct WeightedRecordSensitivity {
    pub weight: f64,
    pub gradient: Vec<f64>,
}

/// Matrix-free representation of a weighted-Jacobian information operator:
/// `I = sum_r weight_r * (gradient_r (x) gradient_r)`.
///
/// Multiplies a vector `v` via:
/// `I * v = sum_r weight_r * gradient_r * (gradient_r^T * v)`
/// evaluating in O(N_records * p) time without forming the `p x p` outer product matrix.
#[derive(Debug, Clone, PartialEq)]
pub struct MatrixFreeWeightedJacobian {
    pub dimension: usize,
    pub records: Vec<WeightedRecordSensitivity>,
    pub parameter_names: Vec<String>,
    pub kind: InformationKind,
}

impl MatrixFreeOperator for MatrixFreeWeightedJacobian {
    fn dimension(&self) -> usize {
        self.dimension
    }

    fn apply(&self, vector: &[f64]) -> Result<Vec<f64>> {
        if vector.len() != self.dimension {
            return Err(MantraError::Validation(format!(
                "vector dimension mismatch: expected {}, got {}",
                self.dimension,
                vector.len()
            )));
        }
        let mut result = vec![0.0; self.dimension];
        for rec in &self.records {
            let alpha: f64 = rec.gradient.iter().zip(vector).map(|(g, v)| g * v).sum();
            let beta = rec.weight * alpha;
            for (out, g) in result.iter_mut().zip(&rec.gradient) {
                *out += beta * g;
            }
        }
        Ok(result)
    }
}

/// Per-subject prediction sensitivities for the matrix-free weighted-Jacobian operator.
///
/// Dispatches through `crate::subject_sensitivities` rather than calling
/// `mantra_engine::simulate_subject_with_sensitivities` directly: that function is permanently
/// guarded against `iov_lumped` models (matching the kappa/Pi occasion path's own first-order-only
/// limits), and every other expected-information operator in this crate already reaches an
/// `iov_lumped` model by routing through this dispatch helper instead of calling the guarded
/// function directly (issue #183 round 3) — this was the one remaining caller that didn't.
fn collect_weighted_jacobian_records<F>(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    eta_at: F,
    kind: InformationKind,
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<MatrixFreeWeightedJacobian>
where
    F: Fn(&SubjectEvents) -> Result<Vec<f64>>,
{
    model.require_expected_information("matrix-free expected information")?;
    let p = model.fixed_parameter_ids.len();
    let mut records = Vec::with_capacity(population.total_records);
    for subject in &population.subjects {
        // Bind this subject's declared covariate and categorical covariate values, if the model
        // reads either (issue #60, Stage 1; issue #187 Stage 3; issue #219) — a provable no-op
        // (no clone, same `model` reference) for every model that reads neither.
        let bound;
        let model = if let Some(plan) =
            mantra_engine::covariates::bind_subject_covariates(model, subject)?
        {
            bound = plan;
            &bound
        } else {
            model
        };
        let eta = eta_at(subject)?;
        let sensitivities = crate::subject_sensitivities(model, subject, &eta, generic_ode_solver)?;
        let base: Vec<_> = sensitivities
            .iter()
            .map(|sensitivity| &sensitivity.prediction)
            .collect();
        for record in &subject.events {
            let (_record_state, included) = classify_record_state(&record.event);
            if included {
                let row = base
                    .iter()
                    .position(|prediction| {
                        mantra_engine::is_record_at(
                            model,
                            record,
                            prediction.source_row,
                            prediction.endpoint,
                        )
                    })
                    .ok_or_else(|| {
                        MantraError::Numerical(format!(
                            "missing prediction for included source row {}",
                            record.source_row
                        ))
                    })?;
                let weight = fisher_weight(
                    model.endpoint_residual(base[row].endpoint),
                    base[row].prediction,
                    &base[row].record_data(),
                )?;
                records.push(WeightedRecordSensitivity {
                    weight,
                    gradient: sensitivities[row].fixed_log_derivatives.clone(),
                });
            }
        }
    }
    Ok(MatrixFreeWeightedJacobian {
        dimension: p,
        records,
        parameter_names: parameter_names(model),
        kind,
    })
}

/// Builds a matrix-free expected FIM operator evaluated at eta=0.
pub fn matrix_free_expected_fim_eta_zero(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<MatrixFreeWeightedJacobian> {
    collect_weighted_jacobian_records(
        model,
        population,
        |_subject: &SubjectEvents| Ok(vec![0.0; model.eta_dimension()]),
        InformationKind::IndividualExpectedFimAtEtaZero,
        generic_ode_solver,
    )
}

/// Builds a matrix-free conditional Gauss-Newton operator evaluated at each subject's conditional mode.
pub fn matrix_free_conditional_gauss_newton(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
) -> Result<MatrixFreeWeightedJacobian> {
    collect_weighted_jacobian_records(
        model,
        population,
        |subject: &SubjectEvents| Ok(evaluate_subject(model, subject, policy)?.eta),
        InformationKind::ConditionalGaussNewton,
        policy.generic_ode_solver,
    )
}

/// Matrix-free population observed Hessian operator.
///
/// Stores per-subject fixed-effect Hessian blocks and computes `H * v = sum_i H_i * v`
/// directly, streaming over subjects.
#[derive(Debug, Clone, PartialEq)]
pub struct MatrixFreeObservedHessian {
    pub dimension: usize,
    pub subject_hessians: Vec<Vec<Vec<f64>>>,
    pub parameter_names: Vec<String>,
}

impl MatrixFreeOperator for MatrixFreeObservedHessian {
    fn dimension(&self) -> usize {
        self.dimension
    }

    fn apply(&self, vector: &[f64]) -> Result<Vec<f64>> {
        if vector.len() != self.dimension {
            return Err(MantraError::Validation(format!(
                "vector dimension mismatch: expected {}, got {}",
                self.dimension,
                vector.len()
            )));
        }
        let mut result = vec![0.0; self.dimension];
        for h in &self.subject_hessians {
            for (i, row) in h.iter().enumerate() {
                let mut sum = 0.0;
                for (val, v) in row.iter().zip(vector) {
                    sum += val * v;
                }
                result[i] += sum;
            }
        }
        Ok(result)
    }
}

/// Builds a matrix-free population observed Hessian operator using exact Laplace curvature.
pub fn matrix_free_population_observed_hessian(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
) -> Result<MatrixFreeObservedHessian> {
    let p = model.fixed_parameter_ids.len();
    let mut subject_hessians = Vec::with_capacity(population.subjects.len());
    for subject in &population.subjects {
        let h = subject_laplace_hessian(model, subject, policy, 1e-4)?;
        subject_hessians.push(h);
    }
    Ok(MatrixFreeObservedHessian {
        dimension: p,
        subject_hessians,
        parameter_names: parameter_names(model),
    })
}

/// Evaluates a directional Hessian-vector product of the population Laplace negative log-likelihood
/// via central differencing of the exact implicit-function-theorem score vector:
/// `H * v approx (score(theta + step * v) - score(theta - step * v)) / (2 * step)`
pub fn directional_laplace_hessian_vector_product(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    direction: &[f64],
    step: f64,
) -> Result<Vec<f64>> {
    let p = model.fixed_parameter_ids.len();
    if direction.len() != p {
        return Err(MantraError::Validation(format!(
            "direction dimension mismatch: expected {}, got {}",
            p,
            direction.len()
        )));
    }
    let h = step.max(1e-7);
    let coords = model.fixed_log_coordinates();

    let plus_coords: Vec<f64> = coords
        .iter()
        .zip(direction)
        .map(|(c, d)| c + h * d)
        .collect();
    let minus_coords: Vec<f64> = coords
        .iter()
        .zip(direction)
        .map(|(c, d)| c - h * d)
        .collect();

    let plus_model = model.with_fixed_log_coordinates(&plus_coords)?;
    let minus_model = model.with_fixed_log_coordinates(&minus_coords)?;

    let plus_closure =
        population_laplace_nll_implicit_function_theorem_closure(&plus_model, population, policy)?;
    let minus_closure =
        population_laplace_nll_implicit_function_theorem_closure(&minus_model, population, policy)?;

    let mut hvp = vec![0.0; p];
    for (val, (p_grad, m_grad)) in hvp.iter_mut().zip(
        plus_closure
            .0
            .gradient
            .values
            .iter()
            .zip(&minus_closure.0.gradient.values),
    ) {
        *val = (p_grad - m_grad) / (2.0 * h);
    }
    Ok(hvp)
}

#[cfg(test)]
#[allow(clippy::needless_range_loop)]
mod tests {
    use super::*;
    use crate::{conditional_gauss_newton, expected_fim_eta_zero, population_observed_hessian};
    use mantra_data::{
        compile_event_document, compile_events, load_event_document, EventKind, EventRecord,
    };
    use mantra_model::load_model_package;
    use mantra_types::SubjectId;

    fn test_fixture() -> (ExecutableModelPlan, SegmentedPopulation) {
        let bytes = include_bytes!("../../../fixtures/one_compartment_oral.model.v1alpha1.json");
        let package = load_model_package(bytes).unwrap().package;
        let plan = package.compile().unwrap();

        let records = vec![
            EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: SubjectId("sub1".into()),
                time: 0.0,
                order: None,
                source_row: 0,
                event: EventKind::ExtravascularDose { amount: 100.0 },
            },
            EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: SubjectId("sub1".into()),
                time: 1.0,
                order: None,
                source_row: 1,
                event: EventKind::Observation { value: 5.2 },
            },
            EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: SubjectId("sub1".into()),
                time: 4.0,
                order: None,
                source_row: 2,
                event: EventKind::Observation { value: 3.1 },
            },
            EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: SubjectId("sub2".into()),
                time: 0.0,
                order: None,
                source_row: 3,
                event: EventKind::ExtravascularDose { amount: 100.0 },
            },
            EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: SubjectId("sub2".into()),
                time: 2.0,
                order: None,
                source_row: 4,
                event: EventKind::Observation { value: 4.0 },
            },
        ];
        let population = compile_events(&records).unwrap();
        (plan, population)
    }

    #[test]
    fn matrix_free_expected_fim_eta_zero_matches_dense_matrix_multiplication() {
        let (model, population) = test_fixture();
        let dense =
            expected_fim_eta_zero(&model, &population, 1e-4, GenericOdeSolverPolicy::default())
                .unwrap();
        let mf = matrix_free_expected_fim_eta_zero(
            &model,
            &population,
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();

        assert_eq!(mf.dimension(), dense.values.len());

        // Test standard basis vectors (dense matrix reconstruction)
        let reconstructed = mf.to_explicit_matrix().unwrap();
        for i in 0..mf.dimension() {
            for j in 0..mf.dimension() {
                assert!(
                    (reconstructed[i][j] - dense.values[i][j]).abs() < 1e-12,
                    "mismatch at ({i}, {j}): reconstructed={}, dense={}",
                    reconstructed[i][j],
                    dense.values[i][j]
                );
            }
        }

        // Test an arbitrary vector
        let v = vec![1.5, -0.8, 0.4];
        let mf_v = mf.apply(&v).unwrap();
        let mut dense_v = vec![0.0; mf.dimension()];
        for i in 0..mf.dimension() {
            for j in 0..mf.dimension() {
                dense_v[i] += dense.values[i][j] * v[j];
            }
            assert!(
                (mf_v[i] - dense_v[i]).abs() < 1e-12,
                "vector apply mismatch at {i}: mf={}, dense={}",
                mf_v[i],
                dense_v[i]
            );
        }
    }

    #[test]
    fn matrix_free_conditional_gauss_newton_matches_dense_matrix_multiplication() {
        let (model, population) = test_fixture();
        let policy = RuntimePolicy::default();
        let dense = conditional_gauss_newton(&model, &population, &policy, 1e-4).unwrap();
        let mf = matrix_free_conditional_gauss_newton(&model, &population, &policy).unwrap();

        assert_eq!(mf.dimension(), dense.values.len());
        let reconstructed = mf.to_explicit_matrix().unwrap();
        for i in 0..mf.dimension() {
            for j in 0..mf.dimension() {
                assert!(
                    (reconstructed[i][j] - dense.values[i][j]).abs() < 1e-12,
                    "mismatch at ({i}, {j}): reconstructed={}, dense={}",
                    reconstructed[i][j],
                    dense.values[i][j]
                );
            }
        }
    }

    fn test_fixture_iov_lumped() -> (ExecutableModelPlan, SegmentedPopulation) {
        let model_bytes =
            include_bytes!("../../../fixtures/one_compartment_oral_iov_lumped.model.json");
        let package = load_model_package(model_bytes).unwrap().package;
        let plan = package.compile().unwrap();

        let events_bytes =
            include_bytes!("../../../fixtures/one_compartment_oral_iov_lumped.events.json");
        let loaded = load_event_document(events_bytes).unwrap();
        let population = compile_event_document(&loaded.document).unwrap();
        (plan, population)
    }

    /// Fails under: `collect_weighted_jacobian_records` calling the permanently-guarded
    /// `simulate_subject_with_sensitivities` directly instead of `crate::subject_sensitivities` —
    /// the bug this test guards against, found while verifying issue #183's optimizer coverage
    /// (round 3's `rtr`-gap fix touched `mantra-information`'s other two call sites but missed
    /// this one). A regression here would surface as `matrix_free_expected_fim_eta_zero` erroring
    /// on an `iov_lumped` model instead of matching the dense operator it's a matrix-free
    /// reformulation of.
    #[test]
    fn matrix_free_expected_fim_eta_zero_reaches_an_iov_lumped_model() {
        let (model, population) = test_fixture_iov_lumped();
        let dense =
            expected_fim_eta_zero(&model, &population, 1e-4, GenericOdeSolverPolicy::default())
                .unwrap();
        let mf = matrix_free_expected_fim_eta_zero(
            &model,
            &population,
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();

        assert_eq!(mf.dimension(), dense.values.len());
        let reconstructed = mf.to_explicit_matrix().unwrap();
        for i in 0..mf.dimension() {
            for j in 0..mf.dimension() {
                assert!(
                    (reconstructed[i][j] - dense.values[i][j]).abs() < 1e-9,
                    "mismatch at ({i}, {j}): reconstructed={}, dense={}",
                    reconstructed[i][j],
                    dense.values[i][j]
                );
            }
        }
    }

    /// Sibling of the test above for `matrix_free_conditional_gauss_newton`, whose call site had
    /// the identical bug.
    #[test]
    fn matrix_free_conditional_gauss_newton_reaches_an_iov_lumped_model() {
        let (model, population) = test_fixture_iov_lumped();
        let policy = RuntimePolicy::default();
        let dense = conditional_gauss_newton(&model, &population, &policy, 1e-4).unwrap();
        let mf = matrix_free_conditional_gauss_newton(&model, &population, &policy).unwrap();

        assert_eq!(mf.dimension(), dense.values.len());
        let reconstructed = mf.to_explicit_matrix().unwrap();
        for i in 0..mf.dimension() {
            for j in 0..mf.dimension() {
                assert!(
                    (reconstructed[i][j] - dense.values[i][j]).abs() < 1e-9,
                    "mismatch at ({i}, {j}): reconstructed={}, dense={}",
                    reconstructed[i][j],
                    dense.values[i][j]
                );
            }
        }
    }

    #[test]
    fn matrix_free_population_observed_hessian_matches_dense_matrix() {
        let (model, population) = test_fixture();
        let policy = RuntimePolicy::default();
        let dense = population_observed_hessian(&model, &population, &policy, 1e-4).unwrap();
        let mf = matrix_free_population_observed_hessian(&model, &population, &policy).unwrap();

        assert_eq!(mf.dimension(), dense.values.len());
        let reconstructed = mf.to_explicit_matrix().unwrap();
        for i in 0..mf.dimension() {
            for j in 0..mf.dimension() {
                assert!(
                    (reconstructed[i][j] - dense.values[i][j]).abs() < 1e-12,
                    "mismatch at ({i}, {j}): reconstructed={}, dense={}",
                    reconstructed[i][j],
                    dense.values[i][j]
                );
            }
        }
    }

    #[test]
    fn directional_hvp_matches_exact_hessian_vector_product() {
        let (model, population) = test_fixture();
        let policy = RuntimePolicy::default();
        let dense = population_observed_hessian(&model, &population, &policy, 1e-4).unwrap();

        let direction = vec![0.5, -0.3, 0.2];
        let mut expected = vec![0.0; dense.values.len()];
        for i in 0..dense.values.len() {
            for j in 0..dense.values.len() {
                expected[i] += dense.values[i][j] * direction[j];
            }
        }

        let fd_hvp = directional_laplace_hessian_vector_product(
            &model,
            &population,
            &policy,
            &direction,
            1e-5,
        )
        .unwrap();

        for i in 0..dense.values.len() {
            let tol = 1e-4 * expected[i].abs().max(1.0);
            assert!(
                (fd_hvp[i] - expected[i]).abs() < tol,
                "directional HVP mismatch at {i}: fd={}, expected={}",
                fd_hvp[i],
                expected[i]
            );
        }
    }
}
