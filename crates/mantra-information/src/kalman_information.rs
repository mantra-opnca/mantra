//! The expected information of a plan with process noise (issue #22) as the fitters' metric and
//! the expected-information uncertainty operator read it.
//!
//! Such a plan's records are scored together by the Kalman innovation law, a Gaussian law of the
//! subject's records given its random effects, so no record has a Fisher weight of its own
//! (`ExpectedInformationSupport::ExactSubjectLaw`). The law's expected information is exact and
//! needs no simulation, and every block here is read from it:
//!
//! - [`conditional_fixed_information`]: the fit metric's fixed-effect block, the law's exact
//!   Fisher information `J' S^-1 J + 1/2 tr(S^-1 dS S^-1 dS)` over the free fixed effects on
//!   their charts, conditional on the random effects at zero or at each subject's mode, summed
//!   over subjects. It is what `expected_fim_eta_zero` and the conditional Gauss-Newton block are
//!   for independent records (`J' R^-1 J`), with the records' full covariance `S` in place of the
//!   diagonal `R` and the covariance's own dependence on a fixed effect (a diffusion parameter
//!   moves `S` and not the mean) counted. The route is `RuntimePolicy::sde_information_route`.
//! - [`linearized_marginal_blocks`]: the Omega, residual and (for the uncertainty operator)
//!   fixed-effect blocks of the linearized marginal law at each subject's conditional mode
//!   `eta_hat`: `y ~ N(m(eta_hat) - J eta_hat, V)` with `V = S(eta_hat) + J Omega J'`, `J =
//!   dm/deta`, the same linearization the Omega and residual blocks read for independent records
//!   with `S` in place of the working variance `R`. Each block is that law's Fisher information
//!   `1/2 tr(V^-1 dV_a V^-1 dV_b)` (plus `dm' V^-1 dm` for the fixed effects), with `dV = J dOmega
//!   J'` for an Omega log-Cholesky coordinate, `dS` for a residual coordinate and `dS` for a
//!   fixed effect, read through one factor of `V`. As for every other law it is the reduced
//!   (block-diagonal) information: no cross block, and no fixed effect's reach into `V` through
//!   `J`. `S` is the joint covariance the joint-covariance route builds, whatever the route, since
//!   the marginal law needs it whole.

use std::collections::BTreeMap;

use mantra_data::{SegmentedPopulation, SubjectEvents};
use mantra_engine::{evaluate_subject_seeded, sde_kalman, SubjectModeCache};
use mantra_model::{ExecutableModelPlan, RuntimePolicy};
use mantra_types::{MantraError, Result, SubjectId};

use crate::{add_matrix, subject_axis, zero_matrix};

/// Where [`conditional_fixed_information`] holds each subject's random effects.
#[derive(Debug, Clone, Copy)]
pub enum ConditionalPoint<'a> {
    /// At zero, the population mean (`expected_fim_eta_zero`'s point).
    Zero,
    /// At each subject's conditional mode (the conditional Gauss-Newton block's point); a
    /// subject with no mode in the map is an error.
    Modes(&'a BTreeMap<SubjectId, Vec<f64>>),
}

/// The blocks of the linearized marginal law (see the module documentation), each over the free
/// coordinates of its block on the fitters' charts, summed over the subjects whose mode and law
/// were found.
#[derive(Debug, Clone, PartialEq)]
pub struct KalmanMarginalBlocks {
    /// `dm' V^-1 dm + 1/2 tr(V^-1 dS V^-1 dS)` over the free fixed effects.
    pub fixed: Vec<Vec<f64>>,
    /// `1/2 tr(V^-1 dS V^-1 dS)` over the free residual coordinates.
    pub residual: Vec<Vec<f64>>,
    /// `1/2 tr(V^-1 J dOmega J' V^-1 J dOmega J')` over Omega's free log-Cholesky coordinates.
    pub omega: Vec<Vec<f64>>,
    /// The largest damping any subject's factor of `V` took (zero when none did).
    pub regularization: f64,
}

/// Refuses a plan with no process noise by name: these blocks are the Kalman law's.
fn require_process_noise(model: &ExecutableModelPlan, who: &str) -> Result<()> {
    if sde_kalman::applies(model) {
        Ok(())
    } else {
        Err(MantraError::Validation(format!(
            "{who} is the Kalman innovation law's information and needs a plan with process noise"
        )))
    }
}

/// The fit metric's fixed-effect block for a plan with process noise (module documentation).
pub fn conditional_fixed_information(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    point: ConditionalPoint<'_>,
) -> Result<Vec<Vec<f64>>> {
    require_process_noise(model, "the conditional fixed-effect information")?;
    let free_fixed = model.free_fixed_indices();
    let q = model.eta_dimension();
    let (subject_results, _failed_subjects) = subject_axis::map_subjects(
        population,
        policy,
        "Kalman conditional fixed-effect information",
        |subject| {
            let eta = match point {
                ConditionalPoint::Zero => vec![0.0; q],
                ConditionalPoint::Modes(modes) => {
                    modes.get(&subject.subject).cloned().ok_or_else(|| {
                        MantraError::Validation(format!(
                            "subject {} has no conditional mode to hold its random effects at",
                            subject.subject.0
                        ))
                    })?
                }
            };
            let full = sde_kalman::expected_information(
                model,
                subject,
                &eta,
                policy.sde_information_route,
            )?;
            Ok(free_fixed
                .iter()
                .map(|&a| free_fixed.iter().map(|&b| full[a][b]).collect())
                .collect::<Vec<Vec<f64>>>())
        },
    )?;
    let mut values = zero_matrix(free_fixed.len());
    for (_, subject_values) in subject_results {
        add_matrix(&mut values, &subject_values);
    }
    Ok(values)
}

/// The subject's conditional mode: the one `cache` verified for this plan, else a search seeded
/// from it, as the Omega and residual blocks of independent records find theirs.
fn conditional_mode(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    policy: &RuntimePolicy,
    cache: Option<&SubjectModeCache>,
) -> Result<Vec<f64>> {
    if model.eta_dimension() == 0 {
        return Ok(Vec::new());
    }
    if let Some(eta) = cache.and_then(|c| c.verified_mode(&subject.subject)) {
        return Ok(eta.to_vec());
    }
    let seed = cache.and_then(|c| c.seed_for(&subject.subject));
    let bound = mantra_engine::covariates::bind_subject_covariates(model, subject)?;
    Ok(evaluate_subject_seeded(bound.as_ref().unwrap_or(model), subject, policy, seed)?.eta)
}

/// One subject's blocks and the damping its factor of `V` took.
type SubjectBlocks = (Vec<Vec<f64>>, Vec<Vec<f64>>, Vec<Vec<f64>>, f64);

/// The linearized marginal law's blocks for a plan with process noise (module documentation).
#[allow(clippy::needless_range_loop)]
pub fn linearized_marginal_blocks(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    cache: Option<&SubjectModeCache>,
) -> Result<KalmanMarginalBlocks> {
    require_process_noise(model, "the linearized marginal information")?;
    let p = model.fixed_parameter_ids.len();
    let r = model.residual_parameter_count();
    let q = model.eta_dimension();
    let free_fixed = model.free_fixed_indices();
    let free_residual = model.free_residual_indices();
    let auxiliaries = crate::effect_relation_auxiliary_positions(model, &free_fixed);
    let omega_derivatives = if q == 0 {
        Vec::new()
    } else {
        crate::omega_log_cholesky_natural_derivatives(model)?
    };
    let (fixed_dimension, residual_dimension) = (free_fixed.len(), free_residual.len());
    let omega_dimension = omega_derivatives.len();
    let subject_blocks = |subject: &SubjectEvents| -> Result<SubjectBlocks> {
        let eta = conditional_mode(model, subject, policy, cache)?;
        let law = sde_kalman::records_law(model, subject, &eta)?;
        let m = law.mean.len();
        // `J = dm/deta` and `V = S + J Omega J'`.
        let jacobian: Vec<Vec<f64>> = law
            .mean_jacobian
            .iter()
            .map(|row| row[p + r..p + r + q].to_vec())
            .collect();
        let sandwich = |middle: &[Vec<f64>]| -> Vec<Vec<f64>> {
            let mut out = vec![vec![0.0; m]; m];
            for row in 0..m {
                for column in 0..m {
                    let mut value = 0.0;
                    for k in 0..q {
                        for l in 0..q {
                            value += jacobian[row][k] * middle[k][l] * jacobian[column][l];
                        }
                    }
                    out[row][column] = value;
                }
            }
            out
        };
        let mut covariance = law.covariance.clone();
        if q > 0 {
            add_matrix(&mut covariance, &sandwich(&model.omega));
        }
        let zero = || vec![vec![0.0; m]; m];
        let mut derivatives =
            Vec::with_capacity(fixed_dimension + residual_dimension + omega_dimension);
        for (position, &a) in free_fixed.iter().enumerate() {
            // An effect relation's auxiliary is a covariance coordinate here, with no row.
            derivatives.push(if auxiliaries.contains(&position) {
                zero()
            } else {
                law.covariance_derivatives[a].clone()
            });
        }
        for &a in &free_residual {
            derivatives.push(law.covariance_derivatives[p + a].clone());
        }
        for domega in &omega_derivatives {
            derivatives.push(sandwich(domega));
        }
        let mut mean_jacobian: Vec<Vec<f64>> = law
            .mean_jacobian
            .iter()
            .map(|row| free_fixed.iter().map(|&a| row[a]).collect())
            .collect();
        crate::zero_mean_jacobian_columns(&mut mean_jacobian, &auxiliaries);
        let (information, mean_information, damping) =
            crate::variance_component_and_mean_information_contribution(
                &covariance,
                &derivatives,
                &mean_jacobian,
                fixed_dimension,
            )?;
        let block = |start: usize, dimension: usize| -> Vec<Vec<f64>> {
            information[start..start + dimension]
                .iter()
                .map(|row| row[start..start + dimension].to_vec())
                .collect()
        };
        let mut fixed = block(0, fixed_dimension);
        add_matrix(&mut fixed, &mean_information);
        Ok((
            fixed,
            block(fixed_dimension, residual_dimension),
            block(fixed_dimension + residual_dimension, omega_dimension),
            damping,
        ))
    };
    let (subject_results, _failed_subjects) = subject_axis::map_subjects(
        population,
        policy,
        "Kalman linearized marginal information",
        subject_blocks,
    )?;
    let mut blocks = KalmanMarginalBlocks {
        fixed: zero_matrix(fixed_dimension),
        residual: zero_matrix(residual_dimension),
        omega: zero_matrix(omega_dimension),
        regularization: 0.0,
    };
    for (_, (fixed, residual, omega, damping)) in subject_results {
        add_matrix(&mut blocks.fixed, &fixed);
        add_matrix(&mut blocks.residual, &residual);
        add_matrix(&mut blocks.omega, &omega);
        blocks.regularization = blocks.regularization.max(damping);
    }
    Ok(blocks)
}
