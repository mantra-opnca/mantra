//! `linearized_kappa`: the fifth Stage 2 occasion-level latent-treatment strategy for issue #52
//! (inter-occasion variability).
//!
//! **Closed-form kappa integral.** For fixed eta, predictions are linearized in the whole kappa
//! vector at a reference point `κ₀`: `f(η, κ) ≈ f(η, κ₀) + J(η)(κ − κ₀)`, with `J = ∂f/∂κ` at
//! `(η, κ₀)`. The residual variance is evaluated at the linearized prediction `f(η, κ₀)` (the
//! FOCE-I convention). Integrating `κ ~ N(0, Σ_κ)`, `Σ_κ = I_K ⊗ Π`, is then exact:
//!
//! `y | η ~ N(μ, V)`, `μ = f(η, κ₀) − J κ₀`, `V = diag(R(f(η, κ₀))) + J Σ_κ Jᵀ`,
//!
//! over the included (observed) records. The outer objective is that Gaussian NLL plus the eta
//! prior, and the Laplace approximation is taken over eta alone.
//!
//! **Derivatives.** The objective's gradient in eta is exact. It needs `∂f/∂η`, `∂J/∂η`, and (for
//! FOCE) `∂J/∂κ`, all of which are blocks of the ordinary full-width second-order sensitivity
//! pass. The exact eta Hessian would need third derivatives of the predictions, so the
//! search's curvature and the Laplace `logdet` both use the **expected** information of the
//! Gaussian marginal, `F_jk = ∂μ_jᵀ V⁻¹ ∂μ_k + ½ tr(V⁻¹ ∂V_j V⁻¹ ∂V_k)`, plus `Ω⁻¹`. That is part
//! of this strategy's approximation, alongside the linearization itself.
//!
//! **Variants.** `LinearizationPoint::Zero` (FO) fixes `κ₀ = 0` and never searches kappa.
//! `LinearizationPoint::ConditionalMode` (FOCE) re-linearizes at `κ₀ = κ̂(η)`, the kappa-only
//! conditional mode, at *every* eta the outer search evaluates; the outer gradient then includes
//! `(dκ̂/dη)ᵀ ∂L/∂κ₀`, with `dκ̂/dη = −H_κκ⁻¹ H_κη` from the exact joint Hessian. Two cheaper forms
//! were tried first and rejected, because any `κ₀` held fixed while eta moves makes the eta
//! objective badly wrong far from the linearization point: holding `κ₀` at a `joint_laplace`
//! mode came out less accurate than FO on sparse designs, and alternating eta and kappa searches
//! drifted to implausible fixed points (see `validation/iov/STRATEGIES.md`). FOCE is the accuracy
//! reference for the linearization and is not expected to be cheaper than `joint_laplace`.
//!
//! **Scope.** Additive, proportional, and combined normal residuals only. Log-normal and custom
//! likelihoods, and censored records, are explicit `Unsupported` errors: their marginal over a
//! linearized kappa is not Gaussian in the observation, so this closed form does not apply.

use mantra_data::SubjectEvents;
use mantra_model::{cholesky, ExecutableModelPlan, ResidualError};
use mantra_types::{MantraError, Result};

use crate::latent_prior::LatentPrior;
use crate::occasion_execution::{
    laplace_nll_from, newton_mode_search, occasion_aware_observation_gradient_hessian_and_period,
    occasion_aware_second_order_pass, DenseDampedCholesky, LineSearchMerit, ModeLinearAlgebra,
};
use crate::occasions::SubjectOccasionSchedule;
use crate::prior_whitened_curvature::PriorBlock;
use crate::prior_whitening::PriorWhitening;
use crate::{logdet_from_cholesky, solve_cholesky, PredictionRecordState, SubjectModeCarrier};

/// Where predictions are linearized in kappa.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LinearizationPoint {
    /// FO: `κ₀ = 0`.
    Zero,
    /// FOCE: `κ₀` = the kappa block of the `joint_laplace` conditional mode.
    ConditionalMode,
}

/// The `linearized_kappa` strategy's outcome for one subject (issue #52 Stage 2).
#[derive(Debug, Clone)]
pub struct LinearizedKappaResult {
    pub linearization: LinearizationPoint,
    pub eta_mode: Vec<f64>,
    /// `κ₀`, full kappa width `r·K`.
    pub kappa_reference: Vec<f64>,
    /// The linear-Gaussian posterior mean of kappa at `eta_mode`: `Σ_κ Jᵀ V⁻¹ (y − μ)`.
    pub kappa_posterior_mean: Vec<f64>,
    /// The outer objective at `eta_mode`: marginal-over-kappa NLL plus the eta prior.
    pub conditional_nll: f64,
    pub laplace_nll: f64,
    pub iterations: usize,
    /// The eta search converged and, for FOCE, the inner kappa solve at the reported eta did too.
    pub converged: bool,
    pub gradient_norm: f64,
    /// Kappa-only Newton iterations summed over every outer evaluation (FOCE only; `0` for FO).
    pub kappa_mode_iterations: usize,
    /// The largest diagonal shift a factorization behind `laplace_nll` needed
    /// (`mantra_model::factor_with_damping_floor`), each in its own coordinates: the eta Hessian
    /// of the outer objective at `eta_mode`, whose log-determinant is the Laplace term, and for
    /// FOCE the kappa block at `kappa_reference`, whose factor gives `dκ̂/dη` and so that
    /// Hessian. `0.0` where both have a factor; positive, `laplace_nll` is the regularisation's
    /// (issue #276).
    pub hessian_damping: f64,
}

fn variance_and_derivative(residual: &ResidualError, prediction: f64) -> Result<(f64, f64)> {
    match residual {
        ResidualError::Additive { sigma_add } => Ok((sigma_add.powi(2), 0.0)),
        ResidualError::Proportional { sigma_prop } => Ok((
            residual.variance(prediction, None).max(1e-24),
            2.0 * sigma_prop.powi(2) * prediction,
        )),
        ResidualError::Combined { sigma_prop, .. } => Ok((
            residual.variance(prediction, None).max(1e-24),
            2.0 * sigma_prop.powi(2) * prediction,
        )),
        ResidualError::LogNormal { .. } => Err(MantraError::Unsupported(
            "linearized_kappa supports additive, proportional, and combined normal residuals only \
(issue #52 Stage 2): a log_normal likelihood's marginal over linearized kappa is not Gaussian on the \
observation scale"
                .into(),
        )),
        ResidualError::Power { .. } => Err(MantraError::Unsupported(
            "linearized_kappa supports additive, proportional, and combined normal residuals only \
(issue #52 Stage 2, #188): a power_normal likelihood's marginal over linearized kappa is not Gaussian \
on the observation scale"
                .into(),
        )),
        ResidualError::CombinedSd { .. } => Err(MantraError::Unsupported(
            "linearized_kappa supports additive, proportional, and combined normal residuals only \
(issue #52 Stage 2, #188): a combined_sd_normal likelihood's marginal over linearized kappa is not \
Gaussian on the observation scale"
                .into(),
        )),
        ResidualError::Custom(_) => Err(MantraError::Unsupported(
            "linearized_kappa supports additive, proportional, and combined normal residuals only \
(issue #52 Stage 2): a custom likelihood has no closed-form Gaussian marginal over linearized kappa"
                .into(),
        )),
    }
}

/// Solves `V X = B` column by column for a Cholesky factor of `V`.
fn solve_columns(lower: &[Vec<f64>], columns: &[Vec<f64>]) -> Result<Vec<Vec<f64>>> {
    columns.iter().map(|c| solve_cholesky(lower, c)).collect()
}

fn matmul(a: &[Vec<f64>], b: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let columns = b.first().map_or(0, Vec::len);
    a.iter()
        .map(|row| {
            (0..columns)
                .map(|j| row.iter().zip(b).map(|(x, b_row)| x * b_row[j]).sum())
                .collect()
        })
        .collect()
}

fn transpose(a: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let columns = a.first().map_or(0, Vec::len);
    (0..columns)
        .map(|j| a.iter().map(|row| row[j]).collect())
        .collect()
}

/// Everything the outer objective needs at one eta, for a fixed `κ₀`.
struct LinearizedMarginal {
    carrier: SubjectModeCarrier,
    kappa_posterior_mean: Vec<f64>,
}

/// The outer objective at one eta: the linearized Gaussian marginal of the observations plus
/// eta's own `N(0, Omega)` prior, in the eta basis. The search takes
/// [`linearized_marginal_observation_term`] and adds the prior in the basis where it is the
/// identity (issue #280).
#[cfg(test)]
fn linearized_marginal(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    schedule: &SubjectOccasionSchedule,
    eta: &[f64],
    kappa_reference: &[f64],
    kappa_sensitivity: Option<&[Vec<f64>]>,
    generic_ode_solver: mantra_model::GenericOdeSolverPolicy,
) -> Result<LinearizedMarginal> {
    let mut marginal = linearized_marginal_observation_term(
        model,
        subject,
        schedule,
        eta,
        kappa_reference,
        kappa_sensitivity,
        generic_ode_solver,
    )?;
    LatentPrior::new(model, 0, 0)?.add_to_carrier(eta, &mut marginal.carrier)?;
    Ok(marginal)
}

/// [`linearized_marginal`] without eta's prior: the linearized marginal of the observations
/// alone, with its eta gradient and expected-information curvature.
#[allow(clippy::needless_range_loop)]
fn linearized_marginal_observation_term(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    schedule: &SubjectOccasionSchedule,
    eta: &[f64],
    kappa_reference: &[f64],
    kappa_sensitivity: Option<&[Vec<f64>]>,
    generic_ode_solver: mantra_model::GenericOdeSolverPolicy,
) -> Result<LinearizedMarginal> {
    let q = model.eta_dimension();
    let r = model.kappa_dimension();
    let m = kappa_reference.len();
    let latent: Vec<f64> = eta.iter().chain(kappa_reference).copied().collect();
    // `linearized_kappa` has no period-level extension of its own closed-form kappa integral
    // (issue #81 Stage 2a); a period-block model is rejected explicitly by `split_latent`.
    let pass = occasion_aware_second_order_pass(
        model,
        subject,
        schedule,
        None,
        &latent,
        generic_ode_solver,
        crate::ode::DerivativeScope::Full,
    )?;

    // Per included observation: residual e_i = y_i − μ_i, J rows, dμ/dη, dJ/dη, R, dR/dη.
    let mut residuals = Vec::new();
    let mut jacobian: Vec<Vec<f64>> = Vec::new();
    let mut d_mean: Vec<Vec<f64>> = Vec::new(); // [i][j] = ∂μ_i/∂η_j
    let mut d_jacobian: Vec<Vec<Vec<f64>>> = Vec::new(); // [i][j][a] = ∂J_ia/∂η_j
    let mut variance = Vec::new();
    let mut d_variance: Vec<Vec<f64>> = Vec::new(); // [i][j] = ∂R_i/∂η_j
    let mut predictions = Vec::with_capacity(pass.records.len());
    for record in &pass.records {
        predictions.push(record.prediction.clone());
        match record.prediction.record_state {
            PredictionRecordState::Missing | PredictionRecordState::Excluded => continue,
            PredictionRecordState::Censored => {
                return Err(MantraError::Unsupported(format!(
                    "linearized_kappa does not support censored records (issue #52 Stage 2): \
subject {} has a censored record at source row {}, whose likelihood is not Gaussian in the \
observation",
                    subject.subject.0, record.prediction.source_row
                )))
            }
            PredictionRecordState::Aggregate => {
                return Err(MantraError::Unsupported(format!(
                    "linearized_kappa does not support aggregate (summary-statistic) records (issue #206): subject {} has one at source row {}, whose likelihood scores a summary of an underlying sample rather than being Gaussian in a single observation",
                    subject.subject.0, record.prediction.source_row
                )))
            }
            PredictionRecordState::Observed => {}
        }
        let observation = record
            .prediction
            .observation
            .expect("an observed record carries its observation");
        let f = record.prediction.prediction;
        let g = &record.dual.gradient;
        let h = &record.dual.hessian;
        let (rv, rv_prime) =
            variance_and_derivative(model.endpoint_residual(record.prediction.endpoint), f)?;
        let j_row: Vec<f64> = (0..m).map(|a| g[q + a]).collect();
        let mean = f - j_row
            .iter()
            .zip(kappa_reference)
            .map(|(j, k)| j * k)
            .sum::<f64>();
        // Total derivatives along eta_j, with κ₀ moving as `κ₀(η)` when `kappa_sensitivity`
        // (`[a][j] = dκ₀_a/dη_j`) is given. For a kappa coordinate `c`, `∂μ/∂κ₀_c` loses its
        // `J_ic` term against `∂f/∂κ_c = J_ic`, leaving only `−Σ_b (∂J_ib/∂κ_c) κ₀_b`.
        let slope = |a: usize, j: usize| kappa_sensitivity.map_or(0.0, |s| s[a][j]);
        let dj: Vec<Vec<f64>> = (0..q)
            .map(|j| {
                (0..m)
                    .map(|b| {
                        h[q + b][j] + (0..m).map(|a| slope(a, j) * h[q + b][q + a]).sum::<f64>()
                    })
                    .collect()
            })
            .collect();
        let dmu: Vec<f64> = (0..q)
            .map(|j| {
                let eta_part = g[j]
                    - (0..m)
                        .map(|b| h[q + b][j] * kappa_reference[b])
                        .sum::<f64>();
                let kappa_part: f64 = (0..m)
                    .map(|a| {
                        -slope(a, j)
                            * (0..m)
                                .map(|b| h[q + b][q + a] * kappa_reference[b])
                                .sum::<f64>()
                    })
                    .sum();
                eta_part + kappa_part
            })
            .collect();
        let df: Vec<f64> = (0..q)
            .map(|j| g[j] + (0..m).map(|a| slope(a, j) * g[q + a]).sum::<f64>())
            .collect();
        residuals.push(observation - mean);
        jacobian.push(j_row);
        d_mean.push(dmu);
        d_jacobian.push(dj);
        variance.push(rv);
        d_variance.push(df.iter().map(|d| rv_prime * d).collect());
    }
    let n_obs = residuals.len();

    // Σ_κ = I_K ⊗ Π.
    let pi = model.occasion_block.as_ref().map(|block| &block.pi);
    let sigma_kappa = |a: usize, b: usize| -> f64 {
        match pi {
            Some(pi) if r > 0 && a / r == b / r => pi[a % r][b % r],
            _ => 0.0,
        }
    };
    let sigma: Vec<Vec<f64>> = (0..m)
        .map(|a| (0..m).map(|b| sigma_kappa(a, b)).collect())
        .collect();
    let j_sigma = matmul(&jacobian, &sigma); // N × m
    let mut v = matmul(&j_sigma, &transpose(&jacobian));
    for (i, row) in v.iter_mut().enumerate() {
        row[i] += variance[i];
    }

    let mut gradient = vec![0.0; q];
    let mut hessian = vec![vec![0.0; q]; q];

    if n_obs == 0 {
        return Ok(LinearizedMarginal {
            carrier: SubjectModeCarrier {
                conditional_nll: 0.0,
                gradient,
                hessian,
                predictions,
            },
            kappa_posterior_mean: kappa_reference.to_vec(),
        });
    }

    let v_lower = cholesky(&v)?;
    let alpha = solve_cholesky(&v_lower, &residuals)?; // V⁻¹ e
    let quadratic: f64 = residuals.iter().zip(&alpha).map(|(e, a)| e * a).sum();
    let data_nll = 0.5
        * (n_obs as f64 * (2.0 * std::f64::consts::PI).ln()
            + logdet_from_cholesky(&v_lower)
            + quadratic);

    // ∂V/∂η_j = diag(∂R/∂η_j) + ∂J_j Σ Jᵀ + J Σ ∂J_jᵀ.
    let d_v: Vec<Vec<Vec<f64>>> = (0..q)
        .map(|j| {
            let dj: Vec<Vec<f64>> = d_jacobian.iter().map(|row| row[j].clone()).collect();
            let dj_sigma_jt = matmul(&matmul(&dj, &sigma), &transpose(&jacobian));
            (0..n_obs)
                .map(|a| {
                    (0..n_obs)
                        .map(|b| {
                            dj_sigma_jt[a][b]
                                + dj_sigma_jt[b][a]
                                + if a == b { d_variance[a][j] } else { 0.0 }
                        })
                        .collect()
                })
                .collect()
        })
        .collect();
    // V⁻¹ ∂V_j, as columns solved against V.
    let p_dv: Vec<Vec<Vec<f64>>> = d_v
        .iter()
        .map(|dv| transpose(&solve_columns(&v_lower, &transpose(dv))?).pipe(Ok))
        .collect::<Result<_>>()?;
    let p_dmu: Vec<Vec<f64>> = (0..q)
        .map(|j| {
            let column: Vec<f64> = d_mean.iter().map(|row| row[j]).collect();
            solve_cholesky(&v_lower, &column)
        })
        .collect::<Result<_>>()?;

    for j in 0..q {
        let trace: f64 = (0..n_obs).map(|i| p_dv[j][i][i]).sum();
        let mean_term: f64 = (0..n_obs).map(|i| alpha[i] * d_mean[i][j]).sum();
        let variance_term: f64 = (0..n_obs)
            .map(|a| alpha[a] * (0..n_obs).map(|b| d_v[j][a][b] * alpha[b]).sum::<f64>())
            .sum();
        gradient[j] += 0.5 * trace - mean_term - 0.5 * variance_term;
        for k in 0..q {
            let mean_information: f64 = (0..n_obs).map(|i| d_mean[i][j] * p_dmu[k][i]).sum();
            let variance_information: f64 = (0..n_obs)
                .map(|a| {
                    (0..n_obs)
                        .map(|b| p_dv[j][a][b] * p_dv[k][b][a])
                        .sum::<f64>()
                })
                .sum();
            hessian[j][k] += mean_information + 0.5 * variance_information;
        }
    }

    // Posterior mean of kappa under the linear-Gaussian model `y = μ + Jκ + ε`, `κ ~ N(0, Σ_κ)`:
    // `Σ_κ Jᵀ V⁻¹ (y − μ)`. The prior mean is zero, not `κ₀`.
    let kappa_posterior_mean = (0..m)
        .map(|a| (0..n_obs).map(|i| j_sigma[i][a] * alpha[i]).sum::<f64>())
        .collect();

    Ok(LinearizedMarginal {
        carrier: SubjectModeCarrier {
            conditional_nll: data_nll,
            gradient,
            hessian,
            predictions,
        },
        kappa_posterior_mean,
    })
}

trait Pipe: Sized {
    fn pipe<T>(self, f: impl FnOnce(Self) -> T) -> T {
        f(self)
    }
}
impl<T> Pipe for T {}

/// The kappa-only conditional mode at fixed eta: Newton over the kappa block of the ordinary
/// occasion-aware objective (issue #52 Stage 2), started from `kappa_start`. Also returns
/// `dκ̂/dη = −H_κκ⁻¹ H_κη` from the exact joint Hessian at the mode (implicit function theorem),
/// as `[a][j]`.
#[allow(clippy::too_many_arguments)]
fn kappa_mode_at_fixed_eta(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    schedule: &SubjectOccasionSchedule,
    eta: &[f64],
    kappa_start: Vec<f64>,
    tolerance: f64,
    max_iterations: usize,
    generic_ode_solver: mantra_model::GenericOdeSolverPolicy,
) -> Result<KappaModeAtEta> {
    let q = eta.len();
    let m = kappa_start.len();
    // The observation term over the full latent vector; kappa's own prior `I_K (x) Pi` is added
    // in the basis where it is the identity (issue #280). Eta is held, so its prior is a
    // constant of this search.
    let observation_at = |kappa: &[f64]| {
        let latent: Vec<f64> = eta.iter().chain(kappa).copied().collect();
        occasion_aware_observation_gradient_hessian_and_period(
            model,
            subject,
            schedule,
            None,
            &latent,
            generic_ode_solver,
        )
    };
    let kappa_block = |full: SubjectModeCarrier| SubjectModeCarrier {
        conditional_nll: full.conditional_nll,
        gradient: full.gradient[q..].to_vec(),
        hessian: full.hessian[q..]
            .iter()
            .map(|row| row[q..].to_vec())
            .collect(),
        predictions: full.predictions,
    };
    let whitening = PriorWhitening::new(
        LatentPrior::new(model, schedule.group_count(), 0)?
            .whitening_blocks(0)
            .into_iter()
            .filter(|block| block.offset >= q)
            .map(|block| PriorBlock {
                offset: block.offset - q,
                covariance_lower: block.covariance_lower,
            })
            .collect(),
        m,
    )?;
    // The search's own coordinates (`PriorWhitening::for_search`); the sensitivity below is taken
    // in the whitened basis proper.
    let search = whitening.for_search();
    let start = search.warm_start(&kappa_start)?;
    let outcome = newton_mode_search(
        |w| {
            let kappa = search.latent_from(&start, w);
            Ok(search.conditional_carrier(w, kappa_block(observation_at(&kappa)?)))
        },
        start.coordinates().to_vec(),
        tolerance,
        max_iterations,
        &DenseDampedCholesky,
        LineSearchMerit::ObjectiveValueWithRoundoffSlack,
        None,
        &|gradient| search.latent_gradient_norm(gradient),
    )?;
    let kappa_hat = search.latent_from(&start, &outcome.point);
    let full = observation_at(&kappa_hat)?;
    // `dκ̂/dη = −H_κκ⁻¹ H_κη`, with `H_κκ⁻¹ = L W⁻¹ Lᵀ` from the whitened kappa block; the prior
    // has no kappa-eta block.
    let mut whitened = whitening.curvature(
        &full.hessian[q..]
            .iter()
            .map(|row| row[q..].to_vec())
            .collect::<Vec<_>>(),
    );
    for (i, row) in whitened.iter_mut().enumerate() {
        row[i] += 1.0;
    }
    let mut damping = 0.0;
    let lower = mantra_model::cholesky_with_damping_floor(&whitened, &mut damping)?;
    let columns: Vec<Vec<f64>> = (0..q)
        .map(|j| {
            let rhs: Vec<f64> = (0..m).map(|a| -full.hessian[q + a][j]).collect();
            whitening.latent_solve(&lower, &whitening.covector(&rhs))
        })
        .collect::<Result<_>>()?;
    let sensitivity = (0..m)
        .map(|a| (0..q).map(|j| columns[j][a]).collect())
        .collect();
    Ok(KappaModeAtEta {
        kappa_hat,
        sensitivity,
        iterations: outcome.iterations,
        converged: outcome.converged,
        damping,
    })
}

struct KappaModeAtEta {
    kappa_hat: Vec<f64>,
    /// `[a][j] = dκ̂_a/dη_j`.
    sensitivity: Vec<Vec<f64>>,
    iterations: usize,
    converged: bool,
    /// The diagonal shift the kappa block's factor needed, `sensitivity` being read from it.
    damping: f64,
}

/// Everything one outer evaluation at `eta` produced, for either variant.
struct OuterEvaluation {
    marginal: LinearizedMarginal,
    kappa_reference: Vec<f64>,
}

/// Runs `linearized_kappa` for one subject (issue #52 Stage 2).
///
/// For `LinearizationPoint::ConditionalMode` every outer evaluation at eta first solves for
/// `κ̂(η)` (warm-started from the previous evaluation) and linearizes there, so the outer
/// objective is `L(η; κ̂(η))`. Its gradient is the total derivative through `κ̂(η)`, using
/// `dκ̂/dη` from the implicit function theorem. The inner solve runs at `tolerance · 0.1`, since
/// that gradient is exact only at an exact inner mode.
pub fn evaluate_subject_occasion_aware_linearized_kappa(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    schedule: &SubjectOccasionSchedule,
    linearization: LinearizationPoint,
    tolerance: f64,
    max_iterations: usize,
    generic_ode_solver: mantra_model::GenericOdeSolverPolicy,
) -> Result<LinearizedKappaResult> {
    // Reject unsupported residuals before spending any work.
    for endpoint in &model.endpoints {
        variance_and_derivative(&endpoint.residual, 1.0)?;
    }
    let q = model.eta_dimension();
    let m = model.kappa_dimension() * schedule.group_count();
    let warm_start = std::cell::RefCell::new(vec![0.0; m]);
    let kappa_mode_iterations = std::cell::Cell::new(0usize);
    let inner_converged = std::cell::Cell::new(true);
    let inner_damping = std::cell::Cell::new(0.0_f64);
    let evaluate_outer = |eta: &[f64]| -> Result<OuterEvaluation> {
        match linearization {
            LinearizationPoint::Zero => Ok(OuterEvaluation {
                marginal: linearized_marginal_observation_term(
                    model,
                    subject,
                    schedule,
                    eta,
                    &vec![0.0; m],
                    None,
                    generic_ode_solver,
                )?,
                kappa_reference: vec![0.0; m],
            }),
            LinearizationPoint::ConditionalMode => {
                let KappaModeAtEta {
                    kappa_hat,
                    sensitivity,
                    iterations,
                    converged,
                    damping,
                } = kappa_mode_at_fixed_eta(
                    model,
                    subject,
                    schedule,
                    eta,
                    warm_start.borrow().clone(),
                    tolerance * 0.1,
                    max_iterations,
                    generic_ode_solver,
                )?;
                kappa_mode_iterations.set(kappa_mode_iterations.get() + iterations);
                if !converged {
                    inner_converged.set(false);
                }
                inner_damping.set(inner_damping.get().max(damping));
                *warm_start.borrow_mut() = kappa_hat.clone();
                Ok(OuterEvaluation {
                    marginal: linearized_marginal_observation_term(
                        model,
                        subject,
                        schedule,
                        eta,
                        &kappa_hat,
                        Some(&sensitivity),
                        generic_ode_solver,
                    )?,
                    kappa_reference: kappa_hat,
                })
            }
        }
    };
    // The outer search runs in the basis where eta's prior is the identity (issue #280), in the
    // search's own coordinates (`PriorWhitening::for_search`).
    let whitening =
        PriorWhitening::new(LatentPrior::new(model, 0, 0)?.whitening_blocks(0), q)?.for_search();
    let outcome = newton_mode_search(
        |z| {
            Ok(whitening
                .conditional_carrier(z, evaluate_outer(&whitening.latent(z))?.marginal.carrier))
        },
        vec![0.0; q],
        tolerance,
        max_iterations,
        &DenseDampedCholesky,
        LineSearchMerit::ObjectiveValue,
        None,
        &|gradient| whitening.latent_gradient_norm(gradient),
    )?;
    let outer = DenseDampedCholesky.curvature_terms(&outcome.carrier.hessian, &[])?;
    let logdet = whitening.latent_log_determinant(outer.log_determinant);
    // Re-evaluate at the accepted mode: the last evaluation may have been a rejected trial.
    inner_converged.set(true);
    inner_damping.set(0.0);
    let eta_mode = whitening.latent(&outcome.point);
    let at_mode = evaluate_outer(&eta_mode)?;
    Ok(LinearizedKappaResult {
        linearization,
        laplace_nll: laplace_nll_from(outcome.carrier.conditional_nll, logdet, q),
        conditional_nll: outcome.carrier.conditional_nll,
        eta_mode,
        kappa_reference: at_mode.kappa_reference,
        kappa_posterior_mean: at_mode.marginal.kappa_posterior_mean,
        iterations: outcome.iterations,
        converged: outcome.converged && inner_converged.get(),
        gradient_norm: outcome.gradient_norm,
        kappa_mode_iterations: kappa_mode_iterations.get(),
        hessian_damping: outer.damping.max(inner_damping.get()),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::iov_test_support::*;
    use crate::occasions::build_subject_schedule;

    fn linearized(
        plan: &ExecutableModelPlan,
        subject: &SubjectEvents,
        schedule: &SubjectOccasionSchedule,
        point: LinearizationPoint,
    ) -> LinearizedKappaResult {
        linearized_at(plan, subject, schedule, point, 1e-4)
    }

    fn linearized_at(
        plan: &ExecutableModelPlan,
        subject: &SubjectEvents,
        schedule: &SubjectOccasionSchedule,
        point: LinearizationPoint,
        tolerance: f64,
    ) -> LinearizedKappaResult {
        let result = evaluate_subject_occasion_aware_linearized_kappa(
            plan,
            subject,
            schedule,
            point,
            tolerance,
            100,
            Default::default(),
        )
        .unwrap();
        assert!(result.converged, "{result:?}");
        result
    }

    /// Two ramp occasions: dose 10 at 0, samples at 1..3; dose 10 at 4, samples at 5..7.
    fn ramp_subject() -> SubjectEvents {
        let mut subject = subject_from(
            &[
                (0.0, Some(10.0)),
                (1.0, None),
                (2.0, None),
                (3.0, None),
                (4.0, Some(10.0)),
                (5.0, None),
                (6.0, None),
                (7.0, None),
            ],
            1.0,
        );
        for (event, value) in subject
            .events
            .iter_mut()
            .filter(|e| matches!(e.event, mantra_data::EventKind::Observation { .. }))
            .zip([10.9, 11.3, 12.2, 23.1, 24.4, 25.0])
        {
            event.event = mantra_data::EventKind::Observation { value };
        }
        subject
    }

    #[test]
    fn both_variants_are_exact_for_a_model_linear_in_kappa_with_additive_error() {
        let _guard = crate::telemetry::test_guard();
        let (omega, pi, sigma) = (0.4, 0.3, 0.5);
        let plan = linear_ramp_plan(omega, pi, sigma);
        let subject = ramp_subject();
        let schedule = build_subject_schedule(&every_dose_rule(), &subject).unwrap();
        assert_eq!(schedule.group_count(), 2);
        // Independent closed form: y_i = a_i + X_i·(eta, kappa_0, kappa_1) + eps, so
        // y ~ N(a, X D Xᵀ + σ² I). Occasion 0 ramps from dose 10 at t=0; occasion 1 adds dose 10 at
        // t=4 on top of occasion 0's four hours of ramp.
        let times = [1.0, 2.0, 3.0, 5.0, 6.0, 7.0];
        let observed = [10.9, 11.3, 12.2, 23.1, 24.4, 25.0];
        let rows: Vec<([f64; 3], f64)> = times
            .iter()
            .map(|&t| {
                if t < 4.0 {
                    ([t, t, 0.0], 10.0 + 0.5 * t)
                } else {
                    ([t, 4.0, t - 4.0], 20.0 + 0.5 * t)
                }
            })
            .collect();
        let prior_variance = [omega * omega, pi * pi, pi * pi];
        let covariance: Vec<Vec<f64>> = rows
            .iter()
            .enumerate()
            .map(|(i, (xi, _))| {
                rows.iter()
                    .enumerate()
                    .map(|(j, (xj, _))| {
                        (0..3)
                            .map(|k| xi[k] * prior_variance[k] * xj[k])
                            .sum::<f64>()
                            + if i == j { sigma * sigma } else { 0.0 }
                    })
                    .collect()
            })
            .collect();
        let lower = cholesky(&covariance).unwrap();
        let deviation: Vec<f64> = observed
            .iter()
            .zip(&rows)
            .map(|(y, (_, a))| y - a)
            .collect();
        let solved = solve_cholesky(&lower, &deviation).unwrap();
        let quadratic: f64 = deviation.iter().zip(&solved).map(|(d, x)| d * x).sum();
        let closed_form = 0.5
            * (times.len() as f64 * (2.0 * std::f64::consts::PI).ln()
                + logdet_from_cholesky(&lower)
                + quadratic);
        let fo = linearized(&plan, &subject, &schedule, LinearizationPoint::Zero);
        let foce = linearized(
            &plan,
            &subject,
            &schedule,
            LinearizationPoint::ConditionalMode,
        );
        for (name, result) in [("FO", &fo), ("FOCE", &foce)] {
            assert!(
                (result.laplace_nll - closed_form).abs() < 1e-6,
                "{name}: laplace_nll={} closed_form={closed_form}",
                result.laplace_nll
            );
        }
        assert!(foce.kappa_mode_iterations > 0);
        assert_eq!(fo.kappa_mode_iterations, 0);
    }

    #[test]
    fn exact_eta_gradient_matches_finite_differences_of_both_outer_objectives() {
        let plan = iv_iov_plan(
            Kernel::Analytical,
            0.2,
            &[vec![0.3 * 0.3]],
            Residual::Combined(0.05, 0.1),
        );
        let subject = repeated_occasions_subject(2, 12.0, 4);
        let schedule = build_subject_schedule(&every_dose_rule(), &subject).unwrap();
        // FO-style fixed reference, and FOCE's κ̂(η) with its implicit sensitivity.
        let fixed_reference = [0.15, -0.1];
        let fixed = |eta: f64| {
            linearized_marginal(
                &plan,
                &subject,
                &schedule,
                &[eta],
                &fixed_reference,
                None,
                Default::default(),
            )
            .unwrap()
            .carrier
        };
        let relinearized = |eta: f64| {
            let KappaModeAtEta {
                kappa_hat,
                sensitivity,
                converged,
                ..
            } = kappa_mode_at_fixed_eta(
                &plan,
                &subject,
                &schedule,
                &[eta],
                vec![0.0, 0.0],
                1e-12,
                100,
                Default::default(),
            )
            .unwrap();
            assert!(converged);
            linearized_marginal(
                &plan,
                &subject,
                &schedule,
                &[eta],
                &kappa_hat,
                Some(&sensitivity),
                Default::default(),
            )
            .unwrap()
            .carrier
        };
        let eta = 0.07;
        let h = 1e-5;
        for (name, objective) in [
            ("fixed", &fixed as &dyn Fn(f64) -> SubjectModeCarrier),
            ("relinearized", &relinearized),
        ] {
            let at = objective(eta);
            let finite_difference = (objective(eta + h).conditional_nll
                - objective(eta - h).conditional_nll)
                / (2.0 * h);
            assert!(
                (at.gradient[0] - finite_difference).abs()
                    < 1e-5 * finite_difference.abs().max(1.0),
                "{name}: exact={} finite_difference={finite_difference}",
                at.gradient[0]
            );
            // Expected information is positive and of the same order as the observed curvature.
            let observed = (objective(eta + 1e-3).conditional_nll - 2.0 * at.conditional_nll
                + objective(eta - 1e-3).conditional_nll)
                / 1e-6;
            let expected = at.hessian[0][0];
            assert!(
                expected > 0.0 && observed > 0.0,
                "{name}: {expected} {observed}"
            );
            assert!(
                (expected / observed - 1.0).abs() < 0.5,
                "{name}: expected={expected} observed={observed}"
            );
        }
        // The relinearized gradient really does include the κ̂(η) path: dropping the sensitivity
        // at κ̂(η) must give a different (wrong) gradient.
        let kappa_hat = kappa_mode_at_fixed_eta(
            &plan,
            &subject,
            &schedule,
            &[eta],
            vec![0.0, 0.0],
            1e-12,
            100,
            Default::default(),
        )
        .unwrap()
        .kappa_hat;
        let partial_only = linearized_marginal(
            &plan,
            &subject,
            &schedule,
            &[eta],
            &kappa_hat,
            None,
            Default::default(),
        )
        .unwrap()
        .carrier
        .gradient[0];
        let total = relinearized(eta).gradient[0];
        assert!(
            (partial_only - total).abs() > 1e-3 * total.abs().max(1.0),
            "partial={partial_only} total={total}"
        );
    }

    #[test]
    fn fo_error_grows_with_pi_while_foce_stays_close() {
        let omega = 0.2;
        let subject = repeated_occasions_subject(2, 72.0, 5);
        let mut previous_fo_error = 0.0;
        for pi in [0.1, 0.3, 0.5] {
            let plan = iv_iov_plan(
                Kernel::Analytical,
                omega,
                &[vec![pi * pi]],
                Residual::Proportional(0.1),
            );
            // Make both occasions genuinely different from typical so the kappa posterior moves.
            let mut subject = subject.clone();
            let mut index = 0;
            for event in &mut subject.events {
                if let mantra_data::EventKind::Observation { value } = &mut event.event {
                    *value *= if index < 5 { 1.6 } else { 0.55 };
                    index += 1;
                }
            }
            let schedule = build_subject_schedule(&every_dose_rule(), &subject).unwrap();
            // `joint_laplace` as the reference: on this design it sits within ~0.1 nat of the 3D
            // quadrature oracle at every pi (checked while developing this strategy), while both
            // linearizations are off by up to several nats — and it is far cheaper to run here.
            let reference = crate::occasion_execution::evaluate_subject_occasion_aware_laplace(
                &plan,
                &subject,
                &schedule,
                1e-8,
                50,
                Default::default(),
            )
            .unwrap()
            .laplace_nll;
            let fo = linearized(&plan, &subject, &schedule, LinearizationPoint::Zero);
            let foce = linearized(
                &plan,
                &subject,
                &schedule,
                LinearizationPoint::ConditionalMode,
            );
            let fo_error = (fo.laplace_nll - reference).abs();
            let foce_error = (foce.laplace_nll - reference).abs();
            assert!(foce_error < 0.3, "pi={pi}: FOCE error {foce_error}");
            assert!(
                fo_error > previous_fo_error,
                "pi={pi}: FO error {fo_error} did not grow (previous {previous_fo_error})"
            );
            assert!(
                foce_error <= fo_error,
                "pi={pi}: FOCE error {foce_error} > FO error {fo_error}"
            );
            previous_fo_error = fo_error;
        }
        assert!(
            previous_fo_error > 0.5,
            "FO at pi=0.5 should be substantially off, got {previous_fo_error}"
        );
    }

    #[test]
    fn rejects_log_normal_residuals_and_censored_records() {
        let plan = iv_iov_plan(
            Kernel::Analytical,
            0.2,
            &[vec![0.09]],
            Residual::LogNormal(0.1),
        );
        let subject = repeated_occasions_subject(2, 24.0, 3);
        let schedule = build_subject_schedule(&every_dose_rule(), &subject).unwrap();
        let error = evaluate_subject_occasion_aware_linearized_kappa(
            &plan,
            &subject,
            &schedule,
            LinearizationPoint::Zero,
            1e-6,
            50,
            Default::default(),
        )
        .unwrap_err();
        assert!(
            matches!(&error, MantraError::Unsupported(message) if message.contains("log_normal")),
            "{error:?}"
        );

        let plan = iv_iov_plan(
            Kernel::Analytical,
            0.2,
            &[vec![0.09]],
            Residual::Proportional(0.1),
        );
        let mut subject = repeated_occasions_subject(2, 24.0, 3);
        let last = subject.events.len() - 1;
        subject.events[last].event = mantra_data::EventKind::left_censored(0.1);
        let schedule = build_subject_schedule(&every_dose_rule(), &subject).unwrap();
        let error = evaluate_subject_occasion_aware_linearized_kappa(
            &plan,
            &subject,
            &schedule,
            LinearizationPoint::Zero,
            1e-6,
            50,
            Default::default(),
        )
        .unwrap_err();
        assert!(
            matches!(&error, MantraError::Unsupported(message) if message.contains("censored")),
            "{error:?}"
        );
    }

    #[test]
    fn generic_ode_matches_the_analytical_kernel() {
        let _guard = crate::telemetry::test_guard();
        let pi = vec![vec![0.3 * 0.3]];
        let analytical = iv_iov_plan(Kernel::Analytical, 0.2, &pi, Residual::Additive(0.05));
        let ode = iv_iov_plan(Kernel::GenericOde, 0.2, &pi, Residual::Additive(1.0));
        // Additive: amount-scale sigma is V·concentration-scale sigma, so the two subjects are the
        // same problem up to an ln(V) shift per observation.
        let subject = repeated_occasions_subject(2, 24.0, 4);
        let mut ode_subject = subject.clone();
        for event in &mut ode_subject.events {
            if let mantra_data::EventKind::Observation { value } = &mut event.event {
                *value *= 20.0;
            }
        }
        let schedule = build_subject_schedule(&every_dose_rule(), &subject).unwrap();
        for point in [
            LinearizationPoint::Zero,
            LinearizationPoint::ConditionalMode,
        ] {
            // BDF solves put a noise floor under the ODE kernel's derivatives, so this comparison
            // runs at a tolerance both kernels can actually reach.
            let a = linearized_at(&analytical, &subject, &schedule, point, 1e-3);
            let o = linearized_at(&ode, &ode_subject, &schedule, point, 1e-3);
            assert!(
                (a.eta_mode[0] - o.eta_mode[0]).abs() < 1e-4,
                "{point:?}: analytical={:?} ode={:?}",
                a.eta_mode,
                o.eta_mode
            );
            let shifted = o.laplace_nll - 8.0 * 20.0_f64.ln();
            assert!(
                (a.laplace_nll - shifted).abs() < 1e-3,
                "{point:?}: analytical={} ode(shifted)={shifted}",
                a.laplace_nll
            );
        }
    }
}
