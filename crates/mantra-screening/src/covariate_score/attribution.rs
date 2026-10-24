//! Which parsimonious form carries a covariate's signal, read from the restricted cubic spline's
//! omnibus score with no fit (issue #85).
//!
//! At the null every term enters through its tangent: the score of a coefficient is the
//! subjects' parameter scores weighted by its function's values. A form whose functions are
//! linear combinations `F = B A` of the spline's functions `B` (with the same entry on the same
//! parameter) is a linear model in the spline's coefficients, so its statistic is the spline's
//! read along `A`:
//!
//! $$
//! T_A = (A^\top u_S)^\top (A^\top I_S A)^{-1} (A^\top u_S),
//! $$
//!
//! and `T_S - T_A`, on `k_S - k_A` degrees of freedom, is what the form leaves unexplained. A
//! linear term on the spline's own chart is the spline's first function, so its projection is
//! exact (`exact_projection`; it reproduces the linear candidate's own statistic). Any other form
//! (a fractional polynomial, a linear term on another chart) is regressed on the spline's
//! functions over the subjects' values and reported with that regression's `R^2`
//! (`approximate_projection`): a statement about the span, not a claim of equality.

use mantra_authoring::{term_functions, CovariateTerm, EffectEntry, TermValue};
use mantra_data::SeriesValue;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::candidates::CovariateFacts;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ProjectionRelation {
    /// The form is the spline's own first function.
    ExactProjection,
    /// The form is regressed on the spline's functions over the subjects' values.
    ApproximateProjection,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FormAttribution {
    pub candidate: String,
    pub relation: ProjectionRelation,
    /// Per function of the form, the `R^2` of its regression on the spline's functions (with an
    /// intercept) over the subjects' values; one for an exact projection.
    pub span_r_squared: Vec<f64>,
    /// `T_A`; absent where `A^T I_S A` does not factor.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub projected_statistic: Option<f64>,
    /// The candidate's own statistic, where it has one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub own_statistic: Option<f64>,
    /// `T_S - T_A`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub residual_statistic: Option<f64>,
    pub residual_degrees_of_freedom: usize,
}

/// The attribution of one covariate's forms on one parameter.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Attribution {
    pub individual_parameter: String,
    pub covariate: String,
    pub entry: EffectEntry,
    /// The spline candidate the forms are read against.
    pub spline: String,
    pub spline_statistic: f64,
    pub spline_degrees_of_freedom: usize,
    pub forms: Vec<FormAttribution>,
}

/// What attribution needs of an evaluated candidate.
pub struct Evaluated<'a> {
    pub id: &'a str,
    pub term: &'a CovariateTerm,
    pub statistic: Option<f64>,
}

fn solve(matrix: &[Vec<f64>], rhs: &[f64]) -> Option<Vec<f64>> {
    let factor = mantra_model::cholesky(matrix).ok()?;
    mantra_engine::solve_cholesky(&factor, rhs).ok()
}

fn quadratic(matrix: &[Vec<f64>], vector: &[f64]) -> Option<f64> {
    let solution = solve(matrix, vector)?;
    Some(vector.iter().zip(&solution).map(|(a, b)| a * b).sum())
}

/// The spline candidate's efficient score and information, and the forms to read against it.
pub fn attribute(
    individual_parameter: &str,
    covariate: &str,
    entry: EffectEntry,
    spline: (&Evaluated<'_>, &[f64], &[Vec<f64>]),
    forms: &[Evaluated<'_>],
    facts: &CovariateFacts,
) -> Option<Attribution> {
    let (spline_candidate, u_s, i_s) = spline;
    let spline_statistic = spline_candidate.statistic?;
    let CovariateTerm::RestrictedCubicSpline {
        chart: spline_chart,
        ..
    } = spline_candidate.term
    else {
        return None;
    };
    let k_s = u_s.len();
    // One value per subject: attribution is over time-invariant covariates.
    if !facts.time_invariant {
        return None;
    }
    let values: Vec<f64> = facts
        .values
        .values()
        .filter_map(|v| match v.first() {
            Some(SeriesValue::Number(x)) => Some(*x),
            _ => None,
        })
        .collect();
    let basis: Vec<Vec<f64>> = values
        .iter()
        .map(|&c| term_functions(spline_candidate.term, &TermValue::Numeric(c)))
        .collect::<Option<_>>()?;
    let mut out = Vec::new();
    for form in forms {
        let k_f = form.term.coefficient_count();
        if k_f > k_s {
            continue;
        }
        let (relation, a, r_squared) = match form.term {
            CovariateTerm::Linear { chart, .. } if chart == spline_chart => {
                let mut a = vec![vec![0.0; k_f]; k_s];
                a[0][0] = 1.0;
                (ProjectionRelation::ExactProjection, a, vec![1.0])
            }
            _ => {
                let functions: Vec<Vec<f64>> = values
                    .iter()
                    .map(|&c| term_functions(form.term, &TermValue::Numeric(c)))
                    .collect::<Option<_>>()?;
                // Least squares of each function on [1, B].
                let design: Vec<Vec<f64>> = basis
                    .iter()
                    .map(|row| std::iter::once(1.0).chain(row.iter().copied()).collect())
                    .collect();
                let width = k_s + 1;
                let normal: Vec<Vec<f64>> = (0..width)
                    .map(|i| {
                        (0..width)
                            .map(|j| design.iter().map(|row| row[i] * row[j]).sum())
                            .collect()
                    })
                    .collect();
                let mut a = vec![vec![0.0; k_f]; k_s];
                let mut r_squared = Vec::with_capacity(k_f);
                for column in 0..k_f {
                    let y: Vec<f64> = functions.iter().map(|row| row[column]).collect();
                    let rhs: Vec<f64> = (0..width)
                        .map(|i| design.iter().zip(&y).map(|(row, v)| row[i] * v).sum())
                        .collect();
                    let beta = solve(&normal, &rhs)?;
                    for (k, row) in a.iter_mut().enumerate() {
                        row[column] = beta[k + 1];
                    }
                    let mean = y.iter().sum::<f64>() / y.len() as f64;
                    let total: f64 = y.iter().map(|v| (v - mean) * (v - mean)).sum();
                    let residual: f64 = design
                        .iter()
                        .zip(&y)
                        .map(|(row, v)| {
                            let fitted: f64 = row.iter().zip(&beta).map(|(x, b)| x * b).sum();
                            (v - fitted) * (v - fitted)
                        })
                        .sum();
                    r_squared.push(if total > 0.0 {
                        1.0 - residual / total
                    } else {
                        0.0
                    });
                }
                (ProjectionRelation::ApproximateProjection, a, r_squared)
            }
        };
        let projected_score: Vec<f64> = (0..k_f)
            .map(|c| (0..k_s).map(|k| a[k][c] * u_s[k]).sum())
            .collect();
        let projected_information: Vec<Vec<f64>> = (0..k_f)
            .map(|c| {
                (0..k_f)
                    .map(|d| {
                        (0..k_s)
                            .map(|k| a[k][c] * (0..k_s).map(|l| i_s[k][l] * a[l][d]).sum::<f64>())
                            .sum()
                    })
                    .collect()
            })
            .collect();
        let projected_statistic = quadratic(&projected_information, &projected_score);
        out.push(FormAttribution {
            candidate: form.id.to_string(),
            relation,
            span_r_squared: r_squared,
            projected_statistic,
            own_statistic: form.statistic,
            residual_statistic: projected_statistic.map(|t| spline_statistic - t),
            residual_degrees_of_freedom: k_s - k_f,
        });
    }
    Some(Attribution {
        individual_parameter: individual_parameter.to_string(),
        covariate: covariate.to_string(),
        entry,
        spline: spline_candidate.id.to_string(),
        spline_statistic,
        spline_degrees_of_freedom: k_s,
        forms: out,
    })
}
