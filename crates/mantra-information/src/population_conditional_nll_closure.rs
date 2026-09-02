//! Population-level fixed/Omega/residual gradient and curvature closure for the
//! `conditional_nll`-only part of the Laplace population objective (issue #25, Phase 1).
//!
//! Deliberately **not** wired into `PopulationObservedHessian`/`SubjectScoreOuterProduct`
//! (this crate) or `mantra-fit`'s `block_gradient`/`block_diagonal_curvature`: those all target
//! the *full* `laplace_nll = conditional_nll + 0.5*logdet(H_i)`, and this module only closes the
//! `conditional_nll` term exactly. The Laplace log-determinant's `theta`-sensitivity needs
//! genuine third-order derivatives of the per-subject conditional objective (differentiating
//! `H_i` along the implicit `eta_hat(theta)` path) — a materially larger piece of machinery,
//! deliberately left as a follow-up rather than half-wired into production. See
//! `docs`/the issue for the full derivation; in short, for `theta = [fixed_log; residual_log;
//! omega_log_cholesky]`:
//!
//! - **Gradient** (envelope theorem): since `grad_eta Q_i = 0` at `eta_hat`,
//!   `d(conditional_nll)/d(theta) = partial(Q_i)/partial(theta)` evaluated at `eta_hat` — exact,
//!   with no `d(eta_hat)/d(theta)` term at all.
//! - **Curvature**: `d(conditional_nll)/d(theta_a)/d(theta_b) = partial²(Q_i)/partial(theta_a)
//!   partial(theta_b) + sum_k partial²(Q_i)/partial(theta_a)partial(eta_k) *
//!   d(eta_hat_k)/d(theta_b)`, needing `d(eta_hat)/d(theta)` (via the implicit function theorem,
//!   from the joint second-order Hessian) but no third derivatives.
//!
//! Composes, rather than re-derives:
//! - `mantra_engine::conditional_nll_joint_gradient_hessian` for the fixed/residual/eta blocks
//!   (structural AD plus closed-form residual-parameter derivatives),
//! - `mantra_engine::eta_prior_omega_natural_derivatives`/`eta_prior_omega_natural_hessian` for
//!   the eta-prior's dependence on Omega's natural-scale entries,
//! - `mantra_manifolds::SpdPoint`'s log-Cholesky chart Jacobian and its second-derivative
//!   extension to chain the Omega block through to log-Cholesky coordinates exactly.

use mantra_data::{SegmentedPopulation, SubjectEvents};
use mantra_engine::{
    conditional_nll_joint_gradient_hessian, eta_prior_omega_natural_derivatives,
    eta_prior_omega_natural_hessian, evaluate_subject, solve_cholesky,
};
use mantra_manifolds::SpdPoint;
use mantra_model::{cholesky, ExecutableModelPlan, RuntimePolicy};
use mantra_types::{Result, SubjectId};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::{
    add_matrix, factorization_status, observation_model_name, subject_only_record_contributions,
    zero_matrix, InformationDecomposition, InformationKind, InformationMatrix,
    SubjectInformationContribution,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PopulationGradientKind {
    PopulationConditionalNllGradientViaImplicitFunctionTheorem,
}

/// The vector-shaped analogue of `InformationMatrix`: same declared-treatment metadata
/// convention (AGENTS.md invariant 1 applies to gradients exactly as it does to information
/// matrices — a quantity's expectation/chart/random-effect treatment must always be stated), but
/// `values` is a vector, not a matrix.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PopulationGradientVector {
    pub kind: PopulationGradientKind,
    pub parameters: Vec<String>,
    pub chart: String,
    pub expectation: String,
    pub random_effect_treatment: String,
    pub observation_model: String,
    pub censoring_treatment: String,
    pub missing_treatment: String,
    pub values: Vec<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SubjectGradientContribution {
    pub subject: SubjectId,
    pub values: Vec<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PopulationGradientDecomposition {
    pub gradient: PopulationGradientVector,
    pub subjects: Vec<SubjectGradientContribution>,
}

/// Names every `theta = [fixed_log; residual_log; omega_log_cholesky]` coordinate from the
/// compiled plan's own semantic ids (fixed/residual) and the Omega chart's row-major
/// `(a,b)` convention (`SpdPoint::coordinates`), mirroring `parameter_names`'s "never assume
/// fixed CL/V/Ka-style names" discipline.
fn theta_parameter_names(model: &ExecutableModelPlan) -> Vec<String> {
    let mut names: Vec<String> = model
        .fixed_parameter_ids
        .iter()
        .map(|id| format!("log_{}", id.0))
        .collect();
    names.extend(
        model
            .residual_parameter_ids()
            .iter()
            .map(|id| format!("log_{}", id.0)),
    );
    let d = model.eta_dimension();
    for a in 0..d {
        for b in 0..=a {
            names.push(format!("omega_log_cholesky_{a}_{b}"));
        }
    }
    names
}

/// One subject's implicit-function-theorem closure: `d(eta_hat)/d(theta)`, and the exact
/// gradient/Hessian of this subject's own `conditional_nll` term with respect to
/// `theta = [fixed_log; residual_log; omega_log_cholesky]`.
pub struct SubjectImplicitFunctionTheoremClosure {
    pub eta_hat: Vec<f64>,
    /// `d(eta_hat)/d(theta)`, `q x theta_dim` (`eta_ids` order, then `theta_parameter_names` order).
    pub eta_theta_sensitivity: Vec<Vec<f64>>,
    pub gradient: Vec<f64>,
    pub hessian: Vec<Vec<f64>>,
}

/// Computes `SubjectImplicitFunctionTheoremClosure` for one subject. See the module doc for the
/// exact math; in short: assembles the joint `theta-theta` Hessian and `theta-eta` cross block
/// (fixed/residual directly from `conditional_nll_joint_gradient_hessian`; Omega via the eta-prior
/// closed forms chained through `SpdPoint`'s chart Jacobian and its second-derivative extension),
/// solves the implicit function theorem against the eta-eta block (`H_i`, bit-identical to
/// `conditional_nll_gradient_hessian`'s), and applies the envelope theorem (gradient) / chain rule
/// (Hessian) to get the exact total-derivative closure.
#[allow(clippy::needless_range_loop)]
pub fn subject_implicit_function_theorem_closure(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    policy: &RuntimePolicy,
) -> Result<SubjectImplicitFunctionTheoremClosure> {
    let evaluation = evaluate_subject(model, subject, policy)?;
    let eta_hat = evaluation.eta;
    let p = model.fixed_parameter_ids.len();
    let r = model.residual_parameter_ids().len();
    let q = eta_hat.len();

    let (_, joint_gradient, joint_hessian) =
        conditional_nll_joint_gradient_hessian(model, subject, &eta_hat)?;

    let omega_point = SpdPoint::new(model.omega.clone())?;
    let (_, omega_jacobian) = omega_point.natural_lower_triangle_and_coordinate_jacobian()?;
    let (_, omega_second) = omega_point.natural_lower_triangle_second_coordinate_derivatives()?;
    let omega_rows = omega_jacobian.len();
    let m = omega_jacobian.first().map_or(0, |row| row.len());

    let (omega_gradient, omega_eta_cross) =
        eta_prior_omega_natural_derivatives(&eta_hat, &model.omega)?;
    let omega_hessian = eta_prior_omega_natural_hessian(&eta_hat, &model.omega)?;

    let theta_dim = p + r + m;
    let mut gradient = vec![0.0; theta_dim];
    let mut hessian = vec![vec![0.0; theta_dim]; theta_dim];
    // `cross[c][k] = d^2(nll)/d(theta_c)/d(eta_k)`, needed both for the implicit function
    // theorem (`d(eta_hat)/d(theta) = -H_i^-1 * cross`) and the Hessian chain rule.
    let mut cross = vec![vec![0.0; q]; theta_dim];

    for i in 0..(p + r) {
        gradient[i] = joint_gradient[i];
        for j in 0..(p + r) {
            hessian[i][j] = joint_hessian[i][j];
        }
        for k in 0..q {
            cross[i][k] = joint_hessian[i][p + r + k];
        }
    }
    for c in 0..m {
        let mut g = 0.0;
        for row in 0..omega_rows {
            g += omega_gradient[row] * omega_jacobian[row][c];
        }
        gradient[p + r + c] = g;
        for k in 0..q {
            let mut value = 0.0;
            for row in 0..omega_rows {
                value += omega_eta_cross[row][k] * omega_jacobian[row][c];
            }
            cross[p + r + c][k] = value;
        }
        for e in 0..m {
            let mut value = 0.0;
            for row_a in 0..omega_rows {
                for row_b in 0..omega_rows {
                    value += omega_hessian[row_a][row_b]
                        * omega_jacobian[row_a][c]
                        * omega_jacobian[row_b][e];
                }
                value += omega_gradient[row_a] * omega_second[row_a][c][e];
            }
            hessian[p + r + c][p + r + e] = value;
        }
    }
    // Fixed/residual <-> Omega cross blocks are exactly zero: Omega only enters `Q_i` through the
    // eta prior, which doesn't touch fixed effects or residual parameters at all.

    let eta_eta: Vec<Vec<f64>> = (0..q)
        .map(|i| joint_hessian[p + r + i][p + r..p + r + q].to_vec())
        .collect();
    let eta_eta_lower = cholesky(&eta_eta)?;
    let mut eta_theta_sensitivity = vec![vec![0.0; theta_dim]; q];
    for c in 0..theta_dim {
        let solved = solve_cholesky(&eta_eta_lower, &cross[c])?;
        for (k, value) in solved.into_iter().enumerate() {
            eta_theta_sensitivity[k][c] = -value;
        }
    }

    let mut total_hessian = vec![vec![0.0; theta_dim]; theta_dim];
    for c in 0..theta_dim {
        for e in 0..theta_dim {
            let mut value = hessian[c][e];
            for k in 0..q {
                value += cross[c][k] * eta_theta_sensitivity[k][e];
            }
            total_hessian[c][e] = value;
        }
    }
    // Symmetrize: the true composite Hessian is symmetric by Clairaut's theorem, but the chain
    // rule as assembled isn't manifestly symmetric in (c, e); this guards against floating-point
    // asymmetry without changing the exact-math answer.
    for c in 0..theta_dim {
        for e in (c + 1)..theta_dim {
            let averaged = 0.5 * (total_hessian[c][e] + total_hessian[e][c]);
            total_hessian[c][e] = averaged;
            total_hessian[e][c] = averaged;
        }
    }

    Ok(SubjectImplicitFunctionTheoremClosure {
        eta_hat,
        eta_theta_sensitivity,
        gradient,
        hessian: total_hessian,
    })
}

/// Exact `d(eta_hat)/d(theta)` for one subject (implicit function theorem), for direct validation
/// or use without also paying for the gradient/Hessian assembly.
pub fn subject_implicit_eta_theta_sensitivity(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    policy: &RuntimePolicy,
) -> Result<(Vec<f64>, Vec<Vec<f64>>)> {
    let closure = subject_implicit_function_theorem_closure(model, subject, policy)?;
    Ok((closure.eta_hat, closure.eta_theta_sensitivity))
}

/// Exact population-level gradient and curvature of the `conditional_nll`-only term of the
/// Laplace objective, summed additively across subjects (same separability `PopulationObservedHessian`
/// relies on). See the module doc for what's deliberately excluded (the Laplace log-determinant
/// term) and why.
pub fn population_conditional_nll_implicit_function_theorem_closure(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
) -> Result<(PopulationGradientDecomposition, InformationDecomposition)> {
    let names = theta_parameter_names(model);
    let theta_dim = names.len();

    let mut gradient_values = vec![0.0; theta_dim];
    let mut hessian_values = zero_matrix(theta_dim);
    let mut gradient_subjects = Vec::with_capacity(population.subjects.len());
    let mut hessian_subjects = Vec::with_capacity(population.subjects.len());
    let mut record_contributions = Vec::with_capacity(population.total_records);

    for subject in &population.subjects {
        let closure = subject_implicit_function_theorem_closure(model, subject, policy)?;
        for (total, value) in gradient_values.iter_mut().zip(&closure.gradient) {
            *total += value;
        }
        add_matrix(&mut hessian_values, &closure.hessian);
        gradient_subjects.push(SubjectGradientContribution {
            subject: subject.subject.clone(),
            values: closure.gradient.clone(),
        });
        hessian_subjects.push(SubjectInformationContribution {
            subject: subject.subject.clone(),
            values: closure.hessian.clone(),
        });
        record_contributions.extend(subject_only_record_contributions(
            subject,
            theta_dim,
            "implicit-function-theorem closure stops at subject granularity; record-level attribution is not defined for a profiled objective's gradient/Hessian",
        ));
    }

    let random_effect_treatment_gradient = "conditional mode differentiated exactly via the \
        envelope theorem (eta_hat's own first-order stationarity removes any explicit \
        d(eta_hat)/d(theta) term from this quantity); excludes the Laplace log-determinant \
        sensitivity term, which requires third-order derivatives of the conditional objective and \
        is deferred to a follow-up"
        .to_string();
    let random_effect_treatment_hessian = "conditional mode differentiated exactly via the \
        implicit function theorem (d(eta_hat)/d(theta), solved from the same exact per-subject \
        Hessian conditional_nll_gradient_hessian produces); excludes the Laplace log-determinant \
        sensitivity term, which requires third-order derivatives of the conditional objective and \
        is deferred to a follow-up"
        .to_string();
    let chart =
        "log-positive (fixed effects, residual parameters); log-cholesky (Omega)".to_string();
    let censoring_treatment = "BLQ/M3 likelihood contribution included via the declared \
        conditional likelihood; not separately decomposed by record for this operator"
        .to_string();
    let missing_treatment =
        "excluded from the likelihood; not separately decomposed by record for this operator"
            .to_string();

    let gradient = PopulationGradientDecomposition {
        gradient: PopulationGradientVector {
            kind:
                PopulationGradientKind::PopulationConditionalNllGradientViaImplicitFunctionTheorem,
            parameters: names.clone(),
            chart: chart.clone(),
            expectation: "none - exact total derivative of the conditional-mode-only term at the \
                realized data and current theta"
                .into(),
            random_effect_treatment: random_effect_treatment_gradient,
            observation_model: observation_model_name(&model.residual).into(),
            censoring_treatment: censoring_treatment.clone(),
            missing_treatment: missing_treatment.clone(),
            values: gradient_values,
        },
        subjects: gradient_subjects,
    };
    let hessian = InformationDecomposition {
        information: InformationMatrix {
            kind: InformationKind::PopulationConditionalNllObservedHessian,
            parameters: names,
            chart,
            expectation: "none - exact total derivative (observed curvature) of the \
                conditional-mode-only term at the realized data and current theta"
                .into(),
            random_effect_treatment: random_effect_treatment_hessian,
            observation_model: observation_model_name(&model.residual).into(),
            censoring_treatment,
            missing_treatment,
            regularization: 0.0,
            factorization_status: factorization_status(&hessian_values),
            values: hessian_values,
        },
        subjects: hessian_subjects,
        records: record_contributions,
    };
    Ok((gradient, hessian))
}
