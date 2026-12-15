//! How adequate is the one-node Laplace approximation, subject by subject, from the geometry of
//! the conditional posterior (issue #252).
//!
//! For subject `i` let `Q(eta)` be the normalized conditional negative log density, `eta_hat` its
//! mode, `H = Q''(eta_hat)` the exact conditional Hessian and `Sigma = H^-1`. The Laplace term
//! replaces `Q` by its quadratic model. The leading correction comes from the third and fourth
//! derivatives of `Q` at the mode, contracted with `Sigma` (Tierney-Kass-Kadane / Shun-McCullagh):
//!
//! ```text
//! delta = -1/8 Q_ijkl S^ij S^kl  +  1/8 Q_ijk Q_lmn S^ij S^kl S^mn  +  1/12 Q_ijk Q_lmn S^il S^jm S^kn
//! ln L_marginal ~ ln L_laplace + delta        (so  NLL ~ NLL_laplace - delta)
//! ```
//!
//! In one dimension this is `-Q4/(8 H^2) + 5 Q3^2/(24 H^3)`. The three contractions are
//! invariants of the Hessian-whitened chart `z = L^T (eta - eta_hat)` (`L L^T = Sigma`): they do
//! not depend on which factor `L` is chosen, and the two skewness ones are the squared norms of
//! the whitened third-derivative tensor's full and trace parts.
//!
//! This is a **diagnostic, not a bound and not a node-count selector.** It is an asymptotic
//! first-order expansion: it can be badly wrong where the posterior is far from Gaussian, which is
//! exactly where one would want a number. It costs no extra node: the third and fourth derivatives
//! are the ones the exact Laplace Hessian already builds. When an adaptive Gauss-Hermite grid is
//! requested the measured gain `ln(L_n / L_1)` is reported beside the prediction, so the
//! diagnostic is always checked against what it predicts. The corrected objective
//! `NLL_laplace - delta` is named `LaplaceSecondOrderCorrectedContinuous`; it is **value-only**
//! (its exact gradient needs fifth-order derivatives of `Q`, a derivative order MANTRA does not
//! carry), so no fit, gradient or Hessian consumer accepts it.

use mantra_data::{SegmentedPopulation, SubjectEvents};
use mantra_engine::{
    conditional_nll_joint_higher_order_derivatives, eta_posterior_covariance,
    evaluate_population_with_approximation, evaluate_subject_detailed, SubjectFailure,
};
use mantra_model::{
    ApproximationKind, ExecutableModelPlan, GradingPolicy, MarginalApproximation, RuntimePolicy,
};
use mantra_types::{MantraError, Result, SubjectId};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

pub const LAPLACE_ADEQUACY_REPORT_SCHEMA: &str = "mantra.laplace-adequacy-report/v1alpha1";
/// Objective name of `NLL_laplace - delta`; never accepted by a fit.
pub const CORRECTED_LAPLACE_NAME: &str = "LaplaceSecondOrderCorrectedContinuous";

/// The three contractions of the third/fourth conditional-posterior derivatives with
/// `Sigma = H^-1`, and the correction they give.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SecondOrderCorrection {
    /// `Q_ijkl S^ij S^kl`.
    pub kurtosis_trace: f64,
    /// `Q_ijk Q_lmn S^ij S^kl S^mn` = `|v|^2` in the whitened chart, `v_k = Q_ijk S^ij`.
    pub skewness_trace: f64,
    /// `Q_ijk Q_lmn S^il S^jm S^kn` = the squared Frobenius norm of the whitened tensor.
    pub skewness_full: f64,
}

impl SecondOrderCorrection {
    /// `-1/8` of the kurtosis contraction.
    pub fn kurtosis_term(&self) -> f64 {
        -0.125 * self.kurtosis_trace
    }

    pub fn skewness_trace_term(&self) -> f64 {
        0.125 * self.skewness_trace
    }

    pub fn skewness_full_term(&self) -> f64 {
        self.skewness_full / 12.0
    }

    /// `delta`: the predicted `ln(L_marginal / L_laplace)`.
    pub fn log_marginal_gain(&self) -> f64 {
        self.kurtosis_term() + self.skewness_trace_term() + self.skewness_full_term()
    }
}

/// Contracts symmetric third and fourth derivative tensors (`t3[i][j][k]`, `t4[i][j][k][l]`, full
/// storage) with `sigma = H^-1`.
#[allow(clippy::needless_range_loop)]
pub fn second_order_correction(
    sigma: &[Vec<f64>],
    t3: &[Vec<Vec<f64>>],
    t4: &[Vec<Vec<Vec<f64>>>],
) -> SecondOrderCorrection {
    let q = sigma.len();
    let mut kurtosis_trace = 0.0;
    for i in 0..q {
        for j in 0..q {
            for k in 0..q {
                for l in 0..q {
                    kurtosis_trace += t4[i][j][k][l] * sigma[i][j] * sigma[k][l];
                }
            }
        }
    }
    // v_k = Q_ijk S^ij ; skewness_trace = v' S v
    let mut v = vec![0.0; q];
    for k in 0..q {
        for i in 0..q {
            for j in 0..q {
                v[k] += t3[i][j][k] * sigma[i][j];
            }
        }
    }
    let mut skewness_trace = 0.0;
    for k in 0..q {
        for l in 0..q {
            skewness_trace += v[k] * sigma[k][l] * v[l];
        }
    }
    // Contract `t3` with `sigma` along each of its three axes in turn: a_ijk = Q_lmn S^il S^jm S^kn.
    let mut a = t3.to_vec();
    for axis in 0..3 {
        let mut next = vec![vec![vec![0.0; q]; q]; q];
        for i in 0..q {
            for j in 0..q {
                for k in 0..q {
                    let mut total = 0.0;
                    for m in 0..q {
                        total += match axis {
                            0 => sigma[i][m] * a[m][j][k],
                            1 => sigma[j][m] * a[i][m][k],
                            _ => sigma[k][m] * a[i][j][m],
                        };
                    }
                    next[i][j][k] = total;
                }
            }
        }
        a = next;
    }
    let mut skewness_full = 0.0;
    for i in 0..q {
        for j in 0..q {
            for k in 0..q {
                skewness_full += t3[i][j][k] * a[i][j][k];
            }
        }
    }
    SecondOrderCorrection {
        kurtosis_trace,
        skewness_trace,
        skewness_full,
    }
}

/// One subject's adequacy entry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SubjectLaplaceAdequacy {
    pub subject: SubjectId,
    pub eta_hat: Vec<f64>,
    /// The conditional-mode search converged; the expansion is about this point.
    pub converged: bool,
    pub laplace_nll: f64,
    /// `Q_ijkl S^ij S^kl`.
    pub kurtosis_trace: f64,
    /// `|v|^2` of the whitened third-derivative trace.
    pub skewness_trace: f64,
    /// Squared norm of the whitened third-derivative tensor.
    pub skewness_full: f64,
    /// `-1/8` of the kurtosis contraction.
    pub kurtosis_term: f64,
    pub skewness_trace_term: f64,
    pub skewness_full_term: f64,
    /// `delta`: predicted `ln(L_marginal / L_laplace)`.
    pub predicted_log_marginal_gain: f64,
    /// `laplace_nll - delta`: the value-only `LaplaceSecondOrderCorrectedContinuous` term.
    pub corrected_laplace_nll: f64,
    /// `ln(L_n / L_1)` from the adaptive grid, when one was requested.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub measured_log_marginal_gain: Option<f64>,
    /// The smallest eigenvalue of the subject's prior-whitened conditional Hessian `L^T H L`,
    /// `Omega = L L^T` (issue #271): 1 where the data say nothing about a direction, below 1
    /// where the data term is not concave at the mode, 0 where the Hessian is singular. The
    /// expansion above is about a Gaussian of covariance `H^-1`; as this goes to zero that
    /// Gaussian outgrows the prior, the Laplace term overstates the subject's likelihood by about
    /// half the logarithm of this value, and the expansion is not a correction of it. A fit
    /// reports the same number in its `conditional_hessian_audit` when it is under the fit's
    /// threshold. Absent only from reports written before it was reported.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub smallest_prior_whitened_eigenvalue: Option<f64>,
}

/// Totals over the evaluated subjects, with the measured grid beside them when requested.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct LaplaceAdequacyTotals {
    pub evaluated_subjects: usize,
    pub failed_subjects: usize,
    pub laplace_objective: f64,
    pub predicted_log_marginal_gain: f64,
    pub corrected_objective: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub measured: Option<MeasuredGrid>,
}

/// The adaptive grid the prediction is compared with.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MeasuredGrid {
    pub nodes_per_dimension: usize,
    /// The grid factor of the measured grid (absent: the default).
    #[serde(default, skip_serializing_if = "mantra_model::GridFactor::is_default")]
    pub grid_factor: mantra_model::GridFactor,
    pub nodes_per_subject: usize,
    pub agq_objective: f64,
    pub measured_log_marginal_gain: f64,
    /// Subjects both the prediction and the grid evaluated; every total above and here is over
    /// the subjects each side evaluated, and the sets are reported rather than intersected away.
    pub grid_evaluated_subjects: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct LaplaceAdequacyReport {
    pub schema_version: String,
    pub objective_name: String,
    pub corrected_objective_name: String,
    pub expansion: String,
    pub chart: String,
    pub tensor_source: String,
    pub interpretation: String,
    pub non_claims: String,
    pub subjects: Vec<SubjectLaplaceAdequacy>,
    /// Subjects that failed evaluation; they stay in the denominators.
    pub failures: Vec<SubjectFailure>,
    pub totals: LaplaceAdequacyTotals,
    /// What the approximation does to the population information at this point
    /// (`crate::laplace_information`, issue #53), where it was asked for.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub information: Option<crate::laplace_information::LaplaceInformationComparison>,
    /// The fit whose estimates the report was read at, where it was read at one (`--fit`):
    /// otherwise the package's own values.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fitted_estimates: Option<mantra_engine::simulate::FittedEstimates>,
}

pub(crate) fn reject_scope(model: &ExecutableModelPlan, entry_point: &str) -> Result<()> {
    mantra_engine::reject_fixed_effects_model(model, entry_point)?;
    mantra_engine::reject_occasion_level_random_effects(model, entry_point)?;
    mantra_engine::reject_group_level_random_effects(model, entry_point)?;
    mantra_engine::reject_non_subject_residual_effect_bindings(model, entry_point)?;
    mantra_engine::reject_iov_lumped(model, entry_point)?;
    if model.population_mixture.is_some() {
        return Err(MantraError::Unsupported(format!(
            "{entry_point} does not support population_mixture (each class is its own marginal)"
        )));
    }
    if !model.held_zero_omega_indices().is_empty() {
        return Err(MantraError::Unsupported(format!(
            "{entry_point} does not support held-zero random-effect variances"
        )));
    }
    Ok(())
}

#[allow(clippy::needless_range_loop)]
fn subject_adequacy(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    policy: &RuntimePolicy,
) -> std::result::Result<SubjectLaplaceAdequacy, SubjectFailure> {
    let evaluation = evaluate_subject_detailed(model, subject, policy)?;
    let fail = |message: String| SubjectFailure {
        subject: subject.subject.clone(),
        stage: mantra_engine::EvaluationStage::Predictions,
        error_kind: mantra_engine::SubjectErrorKind::Other,
        message,
        partial_state: None,
    };
    let bound;
    let model = match mantra_engine::covariates::bind_subject_covariates(model, subject) {
        Ok(Some(plan)) => {
            bound = plan;
            &bound
        }
        Ok(None) => model,
        Err(error) => return Err(fail(error.to_string())),
    };
    let eta = evaluation.eta.clone();
    let q = eta.len();
    // The posterior covariance `H^-1` and the prior-whitened curvature, both from the basis
    // where the eta prior is the identity (issue #280): the factor the Laplace value itself is
    // read from, with `H = A + Omega^-1` never formed.
    let sigma = eta_posterior_covariance(model, subject, &eta, policy.generic_ode_solver).map_err(
        |error| {
            fail(format!(
                "the conditional Hessian is not positive definite: {error}"
            ))
        },
    )?;
    let smallest_prior_whitened_eigenvalue =
        mantra_engine::prior_whitened_curvature::subject_mode_curvature(
            model, subject, &eta, policy,
        )
        .map_err(|error| fail(format!("prior-whitened curvature: {error}")))?
        .ok_or_else(|| fail("no random effect is free: there is no Laplace term to probe".into()))?
        .curvature
        .smallest();
    let higher = conditional_nll_joint_higher_order_derivatives(
        model,
        subject,
        &eta,
        GradingPolicy::Hessian,
        policy.generic_ode_solver,
    )
    .map_err(|error| fail(format!("third/fourth-order jet: {error}")))?;
    let p_full = model.fixed_parameter_ids.len();
    let r_full = model.residual_parameter_count();
    let pos = |k: usize| p_full + r_full + k;
    let mut t3 = vec![vec![vec![0.0; q]; q]; q];
    let mut t4 = vec![vec![vec![vec![0.0; q]; q]; q]; q];
    for i in 0..q {
        for j in 0..q {
            for k in 0..q {
                t3[i][j][k] = higher.d3[[pos(i), pos(j), pos(k)]];
                for l in 0..q {
                    t4[i][j][k][l] = higher.d4[[pos(i), pos(j), pos(k), pos(l)]];
                }
            }
        }
    }
    let correction = second_order_correction(&sigma, &t3, &t4);
    let delta = correction.log_marginal_gain();
    Ok(SubjectLaplaceAdequacy {
        subject: subject.subject.clone(),
        eta_hat: eta,
        converged: evaluation.converged,
        laplace_nll: evaluation.laplace_nll,
        kurtosis_trace: correction.kurtosis_trace,
        skewness_trace: correction.skewness_trace,
        skewness_full: correction.skewness_full,
        kurtosis_term: correction.kurtosis_term(),
        skewness_trace_term: correction.skewness_trace_term(),
        skewness_full_term: correction.skewness_full_term(),
        predicted_log_marginal_gain: delta,
        corrected_laplace_nll: evaluation.laplace_nll - delta,
        measured_log_marginal_gain: None,
        smallest_prior_whitened_eigenvalue: Some(smallest_prior_whitened_eigenvalue),
    })
}

/// Per-subject second-order Laplace correction at each subject's conditional mode, with the
/// measured adaptive-grid gain beside it when `agq_nodes` is given (`>= 2`).
pub fn analyze_laplace_adequacy(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    agq: Option<impl Into<mantra_model::AgqSpec>>,
) -> Result<LaplaceAdequacyReport> {
    const ENTRY: &str = "analyze_laplace_adequacy";
    reject_scope(model, ENTRY)?;
    let mut ordered: Vec<&SubjectEvents> = population.subjects.iter().collect();
    ordered.sort_by(|a, b| a.subject.cmp(&b.subject));
    if ordered.is_empty() {
        return Err(MantraError::Validation(
            "population contains zero subjects".into(),
        ));
    }
    let mut subjects = Vec::new();
    let mut failures = Vec::new();
    for subject in ordered {
        match subject_adequacy(model, subject, policy) {
            Ok(entry) => subjects.push(entry),
            Err(failure) => failures.push(failure),
        }
    }
    let measured = match agq {
        None => None,
        Some(spec) => {
            let approximation = MarginalApproximation::from_spec(spec.into())?;
            if let ApproximationKind::Laplace = approximation.kind() {
                return Err(MantraError::Validation(
                    "agq_nodes must be at least 2 to measure a gain over the one-node Laplace term"
                        .into(),
                ));
            }
            let evaluation = evaluate_population_with_approximation(
                model,
                population,
                &RuntimePolicy {
                    capture_subject_failures: true,
                    ..policy.clone()
                },
                approximation,
                None,
                None,
            )?;
            for entry in &mut subjects {
                entry.measured_log_marginal_gain = evaluation
                    .subjects
                    .iter()
                    .find(|s| s.subject == entry.subject)
                    .and_then(|s| s.quadrature.as_ref())
                    .map(|q| q.log_marginal_gain);
            }
            let declaration = evaluation
                .marginal_approximation
                .as_deref()
                .ok_or_else(|| {
                    MantraError::Numerical("an adaptive evaluation carries a declaration".into())
                })?;
            Some(MeasuredGrid {
                nodes_per_dimension: declaration.nodes_per_dimension,
                grid_factor: declaration.grid_factor,
                nodes_per_subject: declaration.nodes_per_subject,
                agq_objective: evaluation.objective.unwrap_or(f64::NAN),
                measured_log_marginal_gain: subjects
                    .iter()
                    .filter_map(|s| s.measured_log_marginal_gain)
                    .sum(),
                grid_evaluated_subjects: evaluation.evaluated_subjects,
            })
        }
    };
    let totals = LaplaceAdequacyTotals {
        evaluated_subjects: subjects.len(),
        failed_subjects: failures.len(),
        laplace_objective: subjects.iter().map(|s| s.laplace_nll).sum(),
        predicted_log_marginal_gain: subjects.iter().map(|s| s.predicted_log_marginal_gain).sum(),
        corrected_objective: subjects.iter().map(|s| s.corrected_laplace_nll).sum(),
        measured,
    };
    Ok(LaplaceAdequacyReport {
        schema_version: LAPLACE_ADEQUACY_REPORT_SCHEMA.into(),
        objective_name: mantra_model::LAPLACE_CONTINUOUS_NAME.into(),
        corrected_objective_name: CORRECTED_LAPLACE_NAME.into(),
        expansion: "first-order (Tierney-Kass-Kadane / Shun-McCullagh) correction to the Laplace \
                    approximation of each subject's marginal integral: -1/8 Q_ijkl S^ij S^kl + \
                    1/8 Q_ijk Q_lmn S^ij S^kl S^mn + 1/12 Q_ijk Q_lmn S^il S^jm S^kn, S = H^-1"
            .into(),
        chart: "Hessian-whitened conditional-posterior chart z = L^T (eta - eta_hat), L L^T = H^-1; \
                the contractions are invariant to the choice of factor L"
            .into(),
        tensor_source: "exact third- and fourth-order derivatives of the normalized conditional \
                        objective Q (prior included) over eta at each conditional mode, from the \
                        Hessian-graded joint jet the exact Laplace Hessian already builds"
            .into(),
        interpretation: "predicted_log_marginal_gain is the predicted ln(L_marginal / L_laplace); \
                         the corrected objective is laplace_nll minus it. A diagnostic of where the \
                         one-node approximation is least adequate, reported beside the measured \
                         adaptive-grid gain when one is requested"
            .into(),
        non_claims: "an asymptotic expansion, not a bound: it can mislead far from Gaussian; it \
                     does not select a node count; LaplaceSecondOrderCorrectedContinuous is \
                     value-only (its gradient needs fifth-order jets) and no fit accepts it; \
                     failed subjects stay in the denominators"
            .into(),
        subjects,
        failures,
        totals,
        information: None,
        fitted_estimates: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use mantra_model::gauss_hermite::nodes_and_weights;
    use mantra_types::math;

    fn identity_tensors(q: usize) -> Vec<Vec<f64>> {
        (0..q)
            .map(|i| (0..q).map(|j| if i == j { 1.0 } else { 0.0 }).collect())
            .collect()
    }

    type Tensor3 = Vec<Vec<Vec<f64>>>;
    type Tensor4 = Vec<Vec<Vec<Vec<f64>>>>;

    /// Symmetrized rank-structured tensors with fixed, distinct entries.
    fn tensors(q: usize) -> (Tensor3, Tensor4) {
        let t3 = |i: usize, j: usize, k: usize| -> f64 {
            let mut idx = [i, j, k];
            idx.sort_unstable();
            math::sin((idx[0] * 7 + idx[1] * 3 + idx[2]) as f64 * 0.37) * 0.8
        };
        let t4 = |i: usize, j: usize, k: usize, l: usize| -> f64 {
            let mut idx = [i, j, k, l];
            idx.sort_unstable();
            math::cos((idx[0] * 11 + idx[1] * 5 + idx[2] * 3 + idx[3]) as f64 * 0.23) * 0.6
        };
        let a = (0..q)
            .map(|i| {
                (0..q)
                    .map(|j| (0..q).map(|k| t3(i, j, k)).collect())
                    .collect()
            })
            .collect();
        let b = (0..q)
            .map(|i| {
                (0..q)
                    .map(|j| {
                        (0..q)
                            .map(|k| (0..q).map(|l| t4(i, j, k, l)).collect())
                            .collect()
                    })
                    .collect()
            })
            .collect();
        (a, b)
    }

    /// `ln int exp(-Q) - ln int exp(-1/2 x'Hx)` for `Q = 1/2 x'Hx + 1/6 T3[x,x,x] + 1/24 T4[x,x,x,x]`
    /// (the tensors carry their own scale) by a tensor Gauss-Hermite rule adapted to `H` (high
    /// order, independent of the expansion). The Gaussian factor is the rule's own weight, so the
    /// quadrature returns exactly `E[exp(-cubic - quartic)]` and the log ratio needs no subtraction.
    #[allow(clippy::needless_range_loop)]
    fn exact_log_ratio(l: &[Vec<f64>], t3: &[Vec<Vec<f64>>], t4: &[Vec<Vec<Vec<f64>>>]) -> f64 {
        let q = l.len();
        let rule = nodes_and_weights(36).unwrap();
        let n = rule.len();
        let mut total = 0.0;
        let mut index = vec![0usize; q];
        loop {
            let z: Vec<f64> = index
                .iter()
                .map(|&i| std::f64::consts::SQRT_2 * rule[i].node)
                .collect();
            let weight: f64 = index.iter().map(|&i| rule[i].weight).product();
            // x = L z; the Gaussian factor of exp(-Q) at x is exp(-|z|^2/2), already in the rule.
            let x: Vec<f64> = (0..q)
                .map(|a| (0..=a).map(|b| l[a][b] * z[b]).sum())
                .collect();
            let mut cubic = 0.0;
            let mut quartic = 0.0;
            for i in 0..q {
                for j in 0..q {
                    for k in 0..q {
                        cubic += t3[i][j][k] * x[i] * x[j] * x[k];
                        for m in 0..q {
                            quartic += t4[i][j][k][m] * x[i] * x[j] * x[k] * x[m];
                        }
                    }
                }
            }
            total += weight * math::exp(-cubic / 6.0 - quartic / 24.0);
            let mut axis = q;
            loop {
                if axis == 0 {
                    return math::ln(total);
                }
                axis -= 1;
                index[axis] += 1;
                if index[axis] < n {
                    break;
                }
                index[axis] = 0;
            }
        }
    }

    fn scaled(t3: &[Vec<Vec<f64>>], t4: &[Vec<Vec<Vec<f64>>>], eps: f64) -> (Tensor3, Tensor4) {
        (
            t3.iter()
                .map(|a| {
                    a.iter()
                        .map(|b| b.iter().map(|v| v * eps).collect())
                        .collect()
                })
                .collect(),
            t4.iter()
                .map(|a| {
                    a.iter()
                        .map(|b| {
                            b.iter()
                                .map(|c| c.iter().map(|v| v * eps * eps).collect())
                                .collect()
                        })
                        .collect()
                })
                .collect(),
        )
    }

    /// The correction is the exact leading term: the error against numerical integration scales
    /// like `eps^4` (the next order), in one and in three dimensions with a non-diagonal Hessian.
    #[test]
    fn correction_is_the_exact_leading_order_term_in_one_and_three_dimensions() {
        for q in [1usize, 3] {
            let identity = identity_tensors(q);
            // A non-diagonal SPD Hessian (identity for q = 1), and Sigma = H^-1 = L L^T.
            let h: Vec<Vec<f64>> = (0..q)
                .map(|i| {
                    (0..q)
                        .map(|j| {
                            identity[i][j] * (1.5 + 0.4 * i as f64)
                                + if i != j {
                                    0.25 / (1.0 + (i + j) as f64)
                                } else {
                                    0.0
                                }
                        })
                        .collect()
                })
                .collect();
            let lower_h = mantra_model::cholesky(&h).unwrap();
            let sigma: Vec<Vec<f64>> = {
                let mut columns = Vec::new();
                for a in 0..q {
                    let mut basis = vec![0.0; q];
                    basis[a] = 1.0;
                    columns.push(mantra_engine::solve_cholesky(&lower_h, &basis).unwrap());
                }
                (0..q)
                    .map(|i| (0..q).map(|j| columns[j][i]).collect())
                    .collect()
            };
            let l = mantra_model::cholesky(&sigma).unwrap();
            let (base3, base4) = tensors(q);
            let mut errors = Vec::new();
            for eps in [0.08, 0.04, 0.02] {
                let (t3, t4) = scaled(&base3, &base4, eps);
                let predicted = second_order_correction(&sigma, &t3, &t4).log_marginal_gain();
                let exact = exact_log_ratio(&l, &t3, &t4);
                errors.push(((exact - predicted).abs(), predicted.abs()));
            }
            // The prediction is of order eps^2 and the error of order eps^4: halving eps cuts the
            // error ~16x (and the prediction ~4x). A wrong coefficient leaves an eps^2 error.
            for pair in errors.windows(2) {
                let error_ratio = pair[0].0 / pair[1].0;
                let prediction_ratio = pair[0].1 / pair[1].1;
                assert!(
                    (11.0..22.0).contains(&error_ratio),
                    "q={q}: error ratio {error_ratio} (errors {errors:?})"
                );
                assert!(
                    (3.5..4.5).contains(&prediction_ratio),
                    "q={q}: prediction ratio {prediction_ratio}"
                );
            }
        }
    }

    #[test]
    fn one_dimensional_formula_is_minus_q4_over_8h2_plus_5q3sq_over_24h3() {
        let (h, q3, q4) = (2.3_f64, 0.7_f64, -0.4_f64);
        let sigma = vec![vec![1.0 / h]];
        let correction =
            second_order_correction(&sigma, &[vec![vec![q3]]], &[vec![vec![vec![q4]]]]);
        let expected = -q4 / (8.0 * h * h) + 5.0 * q3 * q3 / (24.0 * h * h * h);
        assert!((correction.log_marginal_gain() - expected).abs() < 1e-14);
    }

    /// The two skewness contractions are invariants of the whitened chart: a change of the factor
    /// `L` (any rotation of the whitened coordinates) leaves them unchanged. Checked by computing
    /// them in a rotated chart directly.
    #[test]
    fn the_contractions_are_invariants_of_the_whitened_chart() {
        let q = 3;
        let (t3, t4) = tensors(q);
        let sigma = vec![
            vec![0.9, 0.2, -0.1],
            vec![0.2, 0.7, 0.15],
            vec![-0.1, 0.15, 1.1],
        ];
        let reference = second_order_correction(&sigma, &t3, &t4);
        // Linear reparameterization eta' = A eta: Q'_ijk = Q_lmn A^-1..., S' = A S A^T. The
        // contractions must be unchanged.
        let a: [[f64; 3]; 3] = [[1.3, 0.2, 0.0], [-0.4, 0.9, 0.3], [0.1, 0.0, 1.7]];
        let det = a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
            - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
            + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]);
        assert!(det.abs() > 0.1);
        let cof = |r: usize, c: usize| -> f64 {
            let rows: Vec<usize> = (0..3).filter(|&x| x != r).collect();
            let cols: Vec<usize> = (0..3).filter(|&x| x != c).collect();
            let m = a[rows[0]][cols[0]] * a[rows[1]][cols[1]]
                - a[rows[0]][cols[1]] * a[rows[1]][cols[0]];
            if (r + c).is_multiple_of(2) {
                m
            } else {
                -m
            }
        };
        let inv: Vec<Vec<f64>> = (0..3)
            .map(|i| (0..3).map(|j| cof(j, i) / det).collect())
            .collect();
        // sigma' = A sigma A^T
        let sigma2: Vec<Vec<f64>> = (0..3)
            .map(|i| {
                (0..3)
                    .map(|j| {
                        (0..3)
                            .map(|k| (0..3).map(|l| a[i][k] * sigma[k][l] * a[j][l]).sum::<f64>())
                            .sum()
                    })
                    .collect()
            })
            .collect();
        // t3'_ijk = t3_lmn inv[l][i] inv[m][j] inv[n][k]. Only the third-order contractions are
        // checked under reparameterization; the fourth-order one is covered by the
        // numerical-integration test above.
        let mut t3p = vec![vec![vec![0.0; 3]; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                for k in 0..3 {
                    for l in 0..3 {
                        for m in 0..3 {
                            for n in 0..3 {
                                t3p[i][j][k] += t3[l][m][n] * inv[l][i] * inv[m][j] * inv[n][k];
                            }
                        }
                    }
                }
            }
        }
        let moved = second_order_correction(&sigma2, &t3p, &t4);
        assert!(
            (moved.skewness_trace - reference.skewness_trace).abs()
                < 1e-10 * reference.skewness_trace.abs().max(1.0)
        );
        assert!(
            (moved.skewness_full - reference.skewness_full).abs()
                < 1e-10 * reference.skewness_full.abs().max(1.0)
        );
    }
}
