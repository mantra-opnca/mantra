//! The observed Hessian of the single-level `LaplaceContinuous` objective, and its action, by the
//! contracted adjoint (issue #455, `validation/contracted_curvature/`).
//!
//! The population gradient is `F(x, w(x))`, with `F` the program of
//! [`crate::contracted_adjoint`] and `w(x)` each subject's conditional mode. Its derivative along
//! a direction `x'` is that program run on tangents: `x` moving by `x'`, `w` by
//! `w' = -H^-1 Q_wx x'`. The latent Hessian, its factor, the directions `D = B V` and the adjoint
//! `lambda` are computed inside the program and carry their own tangents, so the weight of the
//! log-determinant is differentiated and never held. `Q_wx` is read from the mixed derivatives of
//! the gradient's own sweep, so a direction costs one more pass and no other solve, and several
//! directions share one ([`BLOCK`]).
//!
//! It is the derivative of the discrete gradient on the steps the declared stepper accepted, the
//! convention of [`crate::PopulationLaplaceHessianVectorOperator`] on the same stepper. It assumes
//! the mode is stationary, as every closure here does; a subject whose search stopped short, or
//! whose latent Hessian was damped, is named by [`PopulationContractedCurvature::gradient`].

use std::borrow::Cow;

use mantra_data::{SegmentedPopulation, SubjectEvents};
use mantra_engine::contracted_adjoint::ContractedAdjoint;
use mantra_engine::SubjectModeCache;
use mantra_exec::reduce::Accumulator;
use mantra_model::{ExecutableModelPlan, RuntimePolicy, Tangent};
use mantra_types::{MantraError, Result};

use crate::contracted_adjoint::{contracted_gradient, Assembly, ContractedWork, ModeTangent};
use crate::moving_basis::MovingBasis;
use crate::population_conditional_nll_closure::{
    adjoint_mode, assemble_population_laplace_adjoint_gradient, free_theta_prefix_positions,
    theta_parameter_names,
};
use crate::{
    MatrixFreeOperator, OmegaPrecomputedDerivatives, PopulationLaplaceAdjointGradient,
    SubjectLaplaceAdjointGradient,
};

/// How many columns of a matrix one pass carries.
pub const BLOCK: usize = 8;

/// One subject's point: its mode and how the mode moves.
struct SubjectPoint {
    /// Its place in the population.
    subject: usize,
    eta: Vec<f64>,
    w: Vec<f64>,
    mode: ModeTangent,
}

/// The gradient at a point with what the Hessian's action there needs of each subject; see the
/// module documentation. Coordinates are the closures' free chart, `[fixed; residual; Omega]`.
pub struct PopulationContractedCurvature<'a> {
    model: Cow<'a, ExecutableModelPlan>,
    policy: Cow<'a, RuntimePolicy>,
    prepared: ContractedAdjoint,
    basis: MovingBasis,
    theta_count: usize,
    free_positions: Vec<usize>,
    gradient: PopulationLaplaceAdjointGradient,
    population: Cow<'a, SegmentedPopulation>,
    points: Vec<SubjectPoint>,
    work: ContractedWork,
    /// See [`Assembly::hold_weight`].
    hold_weight: bool,
}

impl<'a> PopulationContractedCurvature<'a> {
    /// Refuses by name what the contracted gradient refuses. A subject that fails is captured or
    /// ends the call as the policy says, and is then in neither the gradient nor the Hessian.
    pub fn new(
        model: &'a ExecutableModelPlan,
        population: &'a SegmentedPopulation,
        policy: &'a RuntimePolicy,
        cache: Option<&SubjectModeCache>,
    ) -> Result<Self> {
        const WHAT: &str = "the contracted adjoint's observed Hessian";
        mantra_engine::reject_population_mixture_for_laplace_derivatives(model, WHAT)?;
        model.reject_held_zero_omega(WHAT)?;
        let prepared = ContractedAdjoint::new(model, policy.generic_ode_solver)?;
        let precomputed = OmegaPrecomputedDerivatives::for_omega(model)?;
        let basis = precomputed.moving_basis()?;
        let names = theta_parameter_names(model);
        let theta_dim = names.len();
        let theta_count = model.fixed_parameter_ids.len() + model.residual_parameter_count();
        let free_positions = free_theta_prefix_positions(model);
        if free_positions.len() + basis.coordinates() != theta_dim {
            return Err(MantraError::Unsupported(format!(
                "{WHAT}: the plan has coordinates beside its parameters and Omega"
            )));
        }
        let one = |subject: &SubjectEvents| -> Result<_> {
            let bound = mantra_engine::covariates::bind_subject_covariates(model, subject)?;
            let model = bound.as_ref().unwrap_or(model);
            let (eta, z, converged) = adjoint_mode(model, subject, policy, cache)?;
            let whitening = precomputed.whitening()?;
            let z = crate::whitened_eta::whitened_mode(&whitening.lower, &eta, z.as_deref())?;
            let w = basis.latent_mode(&z)?;
            let parts = contracted_gradient(
                &prepared,
                model,
                subject,
                &eta,
                &w,
                theta_count,
                &free_positions,
                basis,
                policy,
                true,
            )?;
            let gradient = SubjectLaplaceAdjointGradient {
                subject: subject.subject.clone(),
                eta_hat: eta.clone(),
                gradient: parts
                    .stop
                    .iter()
                    .zip(&parts.correction)
                    .map(|(stop, correction)| stop + correction)
                    .collect(),
                stop_gradient: parts.stop,
                ebe_sensitivity_correction: parts.correction,
                adjoint: basis.eta(&parts.lambda),
                adjoint_solve_relative_residual: parts.adjoint_solve_relative_residual,
                converged,
                eta_hessian_damping: parts.eta_hessian_damping,
            };
            let mode = parts.mode.ok_or_else(|| {
                MantraError::Numerical("the gradient kept no derivative of its mode".into())
            })?;
            Ok((gradient, (eta, w, mode), parts.work))
        };
        let results =
            mantra_engine::prepared::region(&population.subjects, policy.num_threads, || {
                mantra_exec::map(mantra_exec::Axis::Subject, &population.subjects, one)
            })?;
        let mut work = ContractedWork::default();
        let mut points = Vec::with_capacity(results.len());
        let results = population
            .subjects
            .iter()
            .enumerate()
            .zip(results)
            .map(|((index, subject), result)| {
                let result = result.map(|(gradient, (eta, w, mode), own)| {
                    work.add(&own);
                    points.push(SubjectPoint {
                        subject: index,
                        eta,
                        w,
                        mode,
                    });
                    gradient
                });
                (subject.subject.clone(), result)
            })
            .collect();
        let gradient = assemble_population_laplace_adjoint_gradient(
            model, population, &names, theta_dim, policy, results,
        )?;
        let basis = basis.as_ref().clone();
        Ok(Self {
            model: Cow::Borrowed(model),
            policy: Cow::Borrowed(policy),
            prepared,
            basis,
            theta_count,
            free_positions,
            gradient,
            population: Cow::Borrowed(population),
            points,
            work,
            hold_weight: false,
        })
    }

    /// The operator with its own copies of what it was made from, for a caller that keeps it past
    /// the point.
    pub fn into_owned(self) -> PopulationContractedCurvature<'static> {
        PopulationContractedCurvature {
            model: Cow::Owned(self.model.into_owned()),
            policy: Cow::Owned(self.policy.into_owned()),
            prepared: self.prepared,
            basis: self.basis,
            theta_count: self.theta_count,
            free_positions: self.free_positions,
            gradient: self.gradient,
            population: Cow::Owned(self.population.into_owned()),
            points: self.points,
            work: self.work,
            hold_weight: self.hold_weight,
        }
    }

    /// The gradient at the point, with its failed, unconverged and damped subjects.
    pub fn gradient(&self) -> &PopulationLaplaceAdjointGradient {
        &self.gradient
    }

    /// What the gradient's passes did.
    pub fn work(&self) -> &ContractedWork {
        &self.work
    }

    /// A deliberately wrong Hessian, whose log-determinant weight does not move with the point.
    #[doc(hidden)]
    pub fn with_held_weight(mut self) -> Self {
        self.hold_weight = true;
        self
    }

    /// One subject's Hessian times each of `directions`, by coordinate and lane.
    fn subject_action<const K: usize>(
        &self,
        point: &SubjectPoint,
        directions: &[&[f64]; K],
    ) -> Result<Vec<[f64; K]>> {
        let subject = &self.population.subjects[point.subject];
        let bound = mantra_engine::covariates::bind_subject_covariates(&self.model, subject)?;
        let model = bound.as_ref().unwrap_or(&self.model);
        let free = self.free_positions.len();
        let mut theta = vec![[0.0; K]; self.theta_count];
        for (at, &position) in self.free_positions.iter().enumerate() {
            theta[position] = std::array::from_fn(|lane| directions[lane][at]);
        }
        let chart: Vec<Vec<f64>> = directions.iter().map(|d| d[free..].to_vec()).collect();
        let factor: Vec<Vec<Vec<f64>>> = chart.iter().map(|d| self.basis.factor_along(d)).collect();
        let latent: Vec<Vec<f64>> = directions.iter().map(|d| point.mode.along(d)).collect();
        let b: Vec<Vec<Tangent<K>>> = self
            .basis
            .factor()
            .iter()
            .enumerate()
            .map(|(row, entries)| {
                entries
                    .iter()
                    .enumerate()
                    .map(|(column, &value)| Tangent {
                        value,
                        along: std::array::from_fn(|lane| factor[lane][row][column]),
                    })
                    .collect()
            })
            .collect();
        let w: Vec<Tangent<K>> = point
            .w
            .iter()
            .enumerate()
            .map(|(k, &value)| Tangent {
                value,
                along: std::array::from_fn(|lane| latent[lane][k]),
            })
            .collect();
        // `eta = B w`, at the mode's own value.
        let eta: Vec<Tangent<K>> = point
            .eta
            .iter()
            .zip(&b)
            .map(|(&value, row)| {
                let moved = row.iter().zip(&w).fold(
                    Tangent {
                        value: 0.0,
                        along: [0.0; K],
                    },
                    |sum, (b, w)| sum + *b * *w,
                );
                Tangent {
                    value,
                    along: moved.along,
                }
            })
            .collect();
        let parts = Assembly {
            basis: &self.basis,
            b: &b,
            w: &w,
            chart: &chart,
            theta_count: self.theta_count,
            free_positions: &self.free_positions,
            hold_weight: self.hold_weight,
            mode: false,
        }
        .gradient(|contraction| {
            self.prepared.pass_along(
                model,
                subject,
                eta,
                &theta,
                self.policy.generic_ode_solver,
                contraction,
            )
        })?;
        Ok(parts
            .stop
            .iter()
            .zip(&parts.correction)
            .map(|(stop, correction)| (*stop + *correction).along)
            .collect())
    }

    /// The Hessian times each of `directions`, summed over the subjects in their order.
    fn block<const K: usize>(&self, directions: &[&[f64]; K]) -> Result<Vec<Vec<f64>>> {
        let results = mantra_engine::prepared::region(
            &self.population.subjects,
            self.policy.num_threads,
            || {
                mantra_exec::map(mantra_exec::Axis::Subject, &self.points, |point| {
                    self.subject_action(point, directions)
                })
            },
        )?;
        let dimension = self.dimension();
        let mut sum = Accumulator::matrix(self.policy.execution.reduction(), K, dimension);
        for (point, result) in self.points.iter().zip(results) {
            // Its gradient did not fail, so it is in the denominator: the Hessian cannot leave it
            // out by itself.
            let columns = result.map_err(|error| {
                MantraError::Numerical(format!(
                    "subject {}: the observed Hessian by the contracted adjoint failed where the \
                     gradient did not: {error}",
                    self.population.subjects[point.subject].subject.0
                ))
            })?;
            sum.add_with(|sum| {
                for (lane, row) in sum.iter_mut().enumerate() {
                    for (entry, column) in row.iter_mut().zip(&columns) {
                        *entry += column[lane];
                    }
                }
            });
        }
        Ok(sum.finish())
    }

    /// The columns `columns` of the Hessian, [`BLOCK`] to a pass.
    pub fn columns(&self, columns: &[usize]) -> Result<Vec<Vec<f64>>> {
        let dimension = self.dimension();
        if let Some(column) = columns.iter().find(|&&column| column >= dimension) {
            return Err(MantraError::Validation(format!(
                "column {column} of a Hessian over {dimension} coordinates"
            )));
        }
        let mut out = Vec::with_capacity(columns.len());
        for block in columns.chunks(BLOCK) {
            // A short last block is filled with directions that go nowhere.
            let mut directions = vec![vec![0.0; dimension]; BLOCK];
            for (direction, &column) in directions.iter_mut().zip(block) {
                direction[column] = 1.0;
            }
            let lanes: [&[f64]; BLOCK] = std::array::from_fn(|lane| directions[lane].as_slice());
            out.extend(self.block(&lanes)?.into_iter().take(block.len()));
        }
        Ok(out)
    }

    /// The whole matrix as its symmetric part, with the largest entry of what symmetry took off.
    #[allow(clippy::needless_range_loop)] // two mirrored entries at a time
    pub fn matrix(&self) -> Result<(Vec<Vec<f64>>, f64)> {
        let all: Vec<usize> = (0..self.dimension()).collect();
        let mut matrix = self.columns(&all)?;
        let mut asymmetry = 0.0_f64;
        for i in 0..matrix.len() {
            for j in 0..i {
                let half = 0.5 * (matrix[i][j] - matrix[j][i]);
                asymmetry = asymmetry.max(half.abs());
                let mean = 0.5 * (matrix[i][j] + matrix[j][i]);
                matrix[i][j] = mean;
                matrix[j][i] = mean;
            }
        }
        Ok((matrix, asymmetry))
    }
}

impl MatrixFreeOperator for PopulationContractedCurvature<'_> {
    fn dimension(&self) -> usize {
        self.free_positions.len() + self.basis.coordinates()
    }

    fn apply(&self, vector: &[f64]) -> Result<Vec<f64>> {
        if vector.len() != self.dimension() {
            return Err(MantraError::Validation(format!(
                "vector dimension mismatch: expected {}, got {}",
                self.dimension(),
                vector.len()
            )));
        }
        let mut rows = self.block(&[vector])?;
        Ok(rows.swap_remove(0))
    }
}
