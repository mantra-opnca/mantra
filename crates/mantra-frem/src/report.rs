// Matrices here are indexed by row and column together, as in `moving_basis.rs`.
#![allow(clippy::needless_range_loop)]

//! What a fitted FREM model says about covariate subsets (issue #212).
//!
//! For a subset `S` of the covariates, the response effects given the covariates in `S` are
//! Gaussian with mean `B_S (z_S - mu_S)` and covariance `V_S`,
//!
//! ```text
//! B_S = Omega_RS Omega_SS^-1,      V_S = Omega_RR - Omega_RS Omega_SS^-1 Omega_SR,
//! ```
//!
//! read from the fitted joint block. These are associations conditional on the model, not
//! causal effects: `B_S` for one covariate alone (its marginal effect) and for all of them (each
//! mutually adjusted) are different quantities, and the report names the subset every number is
//! conditional on. Coefficients are per unit of the covariate's coordinate (`z = c - reference`
//! or `ln(c / reference)`); a contrast is the shift `B_S,k h(c)` of moving covariate `k` from its
//! reference to the value `c` with the subset's other covariates held. A parameter is
//! back-transformed only through a mapping the report recognizes (`docs/frem.md`): a log link
//! (`theta * exp(eta)`, or `bounded_variability`'s `exponential` form) reports the conditional
//! median `theta exp(m)` and mean `theta exp(m + V/2)` separately, an identity link (`theta +
//! eta`, `additive`) reports `theta + m`; any other expression stays on the random-effect scale.
//!
//! Uncertainty is the fit's own: the delta method on the fitted point's coordinate covariance,
//! with each quantity's exact first-order derivatives with respect to the coordinates, and,
//! where the uncertainty report carries draws, each quantity at every successful draw (its
//! quantiles), the failed draws counted.

use std::collections::BTreeMap;

use mantra_data::{EventKind, SegmentedPopulation, SeriesValue};
use mantra_fit::ParameterUncertaintyReport;
use mantra_model::frem::FremTransform;
use mantra_model::{
    load_model_package, BoundedVariabilityForm, DualNumber, ExecutableModelPlan, Expression,
    ForwardValue, ParameterDomain,
};
use mantra_types::{MantraError, Result, Status};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

pub const FREM_REPORT_REQUEST_SCHEMA: &str = "mantra.frem-report-request/v1alpha1";
pub const FREM_REPORT_SCHEMA: &str = "mantra.frem-report/v1alpha1";

/// What to report beyond the subsets every report has (none, each covariate alone, all).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FremReportRequest {
    pub schema_version: String,
    /// More subsets, each a list of covariate ids.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub subsets: Vec<Vec<String>>,
    /// The values each covariate's contrasts are taken at, in its declared unit. Omitted for a
    /// covariate, the 5th and 95th percentiles of its recorded values.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub contrasts: BTreeMap<String, Vec<f64>>,
    /// The quantile probabilities of a draw summary.
    #[serde(default = "default_quantiles")]
    pub quantile_probabilities: Vec<f64>,
}

fn default_quantiles() -> Vec<f64> {
    vec![0.025, 0.5, 0.975]
}

impl Default for FremReportRequest {
    fn default() -> Self {
        Self {
            schema_version: FREM_REPORT_REQUEST_SCHEMA.into(),
            subsets: Vec::new(),
            contrasts: BTreeMap::new(),
            quantile_probabilities: default_quantiles(),
        }
    }
}

/// One estimated quantity.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FremEstimate {
    pub estimate: f64,
    /// Delta method on the fit's coordinate covariance; absent without one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub standard_error: Option<f64>,
    /// The quantity's quantiles over the uncertainty report's successful draws, at the request's
    /// probabilities; absent without draws.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub draw_quantiles: Option<Vec<f64>>,
}

/// How a response effect enters its individual parameter, as far as the report recognizes it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum FremParameterLink {
    /// `parameter = theta * exp(eta)`.
    Log { individual: String, theta: String },
    /// `parameter = theta + eta`.
    Identity { individual: String, theta: String },
    /// Not a mapping the report back-transforms through: the random-effect scale only.
    Unrecognized,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FremContrast {
    pub covariate: String,
    /// In the covariate's declared unit.
    pub value: f64,
    /// `B_S,k h(value)`: the shift of the response effect's conditional mean from the covariate's
    /// reference to `value`, the subset's other covariates held.
    pub shift: FremEstimate,
    /// `exp(shift)` under a log link: the ratio of the parameter's conditional median, and of its
    /// conditional mean, between `value` and the reference.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ratio: Option<FremEstimate>,
    /// The parameter's conditional median at `value`, the subset's other covariates at their
    /// means: `theta exp(m)` (log link) or `theta + m` (identity).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub conditional_median: Option<FremEstimate>,
    /// Its conditional mean there: `theta exp(m + V/2)` under a log link.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub conditional_mean: Option<FremEstimate>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FremEffectReport {
    pub effect: String,
    pub link: FremParameterLink,
    /// `B_S` row of this effect, one per covariate of the subset, per unit of its coordinate.
    pub coefficients: Vec<FremEstimate>,
    /// `Omega_rr`, the effect's marginal variance.
    pub marginal_variance: FremEstimate,
    /// `V_S,rr`, its variance given the subset.
    pub remaining_variance: FremEstimate,
    /// `1 - V_S,rr / Omega_rr`.
    pub fraction_explained: FremEstimate,
    pub contrasts: Vec<FremContrast>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FremSubsetReport {
    /// The covariates conditioned on, in the model's order: every number of this subset is
    /// conditional on these together.
    pub subset: Vec<String>,
    /// `none`, `marginal` (one covariate alone), `all`, or `requested`.
    pub kind: String,
    pub effects: Vec<FremEffectReport>,
    /// `V_S` over every response effect.
    pub remaining_covariance: Vec<Vec<f64>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FremReportCovariate {
    pub covariate: String,
    pub effect: String,
    pub transform: FremTransform,
    pub unit: String,
    pub mean: FremEstimate,
    pub contrast_values: Vec<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FremReportUncertainty {
    /// The uncertainty report's own status and whether it was qualified.
    pub status: Status,
    pub qualified: bool,
    pub standard_error: String,
    pub draws: usize,
    pub failed_draws: usize,
    pub quantile_probabilities: Vec<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FremReport {
    pub schema_version: String,
    pub model_hash: String,
    /// What the numbers are, and are not.
    pub interpretation: String,
    pub covariates: Vec<FremReportCovariate>,
    pub subsets: Vec<FremSubsetReport>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uncertainty: Option<FremReportUncertainty>,
}

/// The recognized link of response effect `effect`.
fn link_of(plan: &ExecutableModelPlan, effect: &str) -> FremParameterLink {
    let model = &plan.model;
    for declaration in &model.bounded_variability {
        if declaration.effects.len() == 1 && declaration.effects[0].0 == effect {
            let individual = declaration.parameter.0.clone();
            // The declaration's parameter is authored as `fixed(population)`; a chart term moves
            // the typical value with data, which the report does not back-transform through.
            let population = model
                .individual_parameters
                .iter()
                .find(|p| p.id == declaration.parameter)
                .and_then(|p| match &p.expression {
                    Expression::Fixed { id } => Some(id.0.clone()),
                    _ => None,
                });
            let (Some(theta), true) = (population, declaration.chart_terms.is_empty()) else {
                return FremParameterLink::Unrecognized;
            };
            return match declaration.form {
                BoundedVariabilityForm::Exponential => FremParameterLink::Log { individual, theta },
                BoundedVariabilityForm::Additive => {
                    FremParameterLink::Identity { individual, theta }
                }
                _ => FremParameterLink::Unrecognized,
            };
        }
    }
    let is_effect = |e: &Expression| matches!(e, Expression::RandomEffect { id } if id.0 == effect);
    for parameter in &model.individual_parameters {
        let (op_log, args) = match &parameter.expression {
            Expression::Multiply { args } => (true, args),
            Expression::Add { args } => (false, args),
            _ => continue,
        };
        let [a, b] = &args[..] else { continue };
        for (first, second) in [(a, b), (b, a)] {
            let Expression::Fixed { id } = first else {
                continue;
            };
            let matched = if op_log {
                matches!(second, Expression::Exp { arg } if is_effect(arg))
            } else {
                is_effect(second)
            };
            if matched {
                let individual = parameter.id.0.clone();
                let theta = id.0.clone();
                return if op_log {
                    FremParameterLink::Log { individual, theta }
                } else {
                    FremParameterLink::Identity { individual, theta }
                };
            }
        }
    }
    FremParameterLink::Unrecognized
}

/// The quantile of `values` at `p` (linear interpolation between order statistics).
fn quantile(sorted: &[f64], p: f64) -> f64 {
    let h = p * (sorted.len() - 1) as f64;
    let (lo, hi) = (h.floor() as usize, h.ceil() as usize);
    sorted[lo] + (h - lo as f64) * (sorted[hi] - sorted[lo])
}

/// The quantities of a report, in a fixed order, at a coordinate point (see [`evaluate`]).
struct Layout {
    q: usize,
    k: usize,
    /// Coordinate index of each joint factor cell the chart moves, with whether it is logged.
    cells: Vec<(usize, usize, usize, bool)>,
    /// Coordinate index of each covariate's mean, where it is a coordinate.
    means: Vec<Option<usize>>,
    /// Coordinate index and domain of each fixed effect a link reads.
    thetas: BTreeMap<String, (Option<usize>, ParameterDomain, f64)>,
}

fn layout(plan: &ExecutableModelPlan, labels: &[String]) -> Result<Layout> {
    let block = plan.frem().expect("a FREM plan");
    let q = block.response_dimension;
    let k = block.dimension();
    let index_of = |label: &str| labels.iter().position(|l| l == label);
    let free = plan.omega_free_indices();
    let mut cells = Vec::new();
    for (a, b) in plan.omega_free_coordinate_entries() {
        let label = format!("omega_log_cholesky_{a}_{b}");
        let index = index_of(&label)
            .ok_or_else(|| MantraError::Validation(format!("the coordinates carry no {label}")))?;
        cells.push((index, free[a], free[b], a == b));
    }
    for &(i, j) in &block.factor_entries {
        let label = format!("frem_log_cholesky_{i}_{j}");
        let index = index_of(&label)
            .ok_or_else(|| MantraError::Validation(format!("the coordinates carry no {label}")))?;
        cells.push((index, i, j, i == j));
    }
    let means = block
        .covariates
        .iter()
        .map(|c| index_of(&format!("frem_mean_{}", c.covariate.0)))
        .collect();
    let mut thetas = BTreeMap::new();
    for parameter in &plan.model.parameters {
        let label = parameter.domain.coordinate_label(&parameter.id.0);
        thetas.insert(
            parameter.id.0.clone(),
            (index_of(&label), parameter.domain, parameter.value),
        );
    }
    Ok(Layout {
        q,
        k,
        cells,
        means,
        thetas,
    })
}

/// A generic lower Cholesky factor of a small symmetric matrix.
fn cholesky_generic<T: DualNumber>(matrix: &[Vec<T>]) -> Result<Vec<Vec<T>>> {
    let n = matrix.len();
    let dimension = matrix.first().map_or(0, |row| row[0].dimension());
    let mut lower: Vec<Vec<T>> = (0..n)
        .map(|_| (0..n).map(|_| T::constant(0.0, dimension)).collect())
        .collect();
    for i in 0..n {
        for j in 0..=i {
            let mut value = matrix[i][j].clone();
            for c in 0..j {
                value = value.subtract(&lower[i][c].multiply(&lower[j][c]));
            }
            lower[i][j] = if i == j {
                value.sqrt()?
            } else {
                value.divide(&lower[j][j])
            };
        }
    }
    Ok(lower)
}

/// `x` with `L L' x = y`.
fn solve_generic<T: DualNumber>(lower: &[Vec<T>], y: &[T]) -> Vec<T> {
    let n = y.len();
    let mut forward: Vec<T> = Vec::with_capacity(n);
    for i in 0..n {
        let mut value = y[i].clone();
        for (c, f) in forward.iter().enumerate() {
            value = value.subtract(&lower[i][c].multiply(f));
        }
        forward.push(value.divide(&lower[i][i]));
    }
    let mut x: Vec<T> = forward.clone();
    for i in (0..n).rev() {
        let mut value = forward[i].clone();
        for c in i + 1..n {
            value = value.subtract(&lower[c][i].multiply(&x[c]));
        }
        x[i] = value.divide(&lower[i][i]);
    }
    x
}

/// Every reported quantity at the coordinates `coordinates`, in the order the report reads them.
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
fn evaluate<T: DualNumber>(
    plan: &ExecutableModelPlan,
    layout: &Layout,
    coordinates: &[T],
    subsets: &[Vec<usize>],
    links: &[FremParameterLink],
    contrast_values: &[Vec<f64>],
    dimension: usize,
) -> Result<Vec<T>> {
    let block = plan.frem().expect("a FREM plan");
    let (q, k) = (layout.q, layout.k);
    let n = q + k;
    let constant = |v: f64| T::constant(v, dimension);
    let lee = plan.omega_lower()?;
    let mut joint: Vec<Vec<T>> = (0..n)
        .map(|i| {
            (0..n)
                .map(|j| {
                    constant(if i < q {
                        if j < q {
                            lee[i][j]
                        } else {
                            0.0
                        }
                    } else {
                        block.rows[i - q][j]
                    })
                })
                .collect()
        })
        .collect();
    for &(index, i, j, logged) in &layout.cells {
        joint[i][j] = if logged {
            coordinates[index].exp()
        } else {
            coordinates[index].clone()
        };
    }
    let means: Vec<T> = (0..k)
        .map(|c| match layout.means[c] {
            Some(index) => coordinates[index].clone(),
            None => constant(block.means[c]),
        })
        .collect();
    let omega = |a: usize, b: usize| -> T {
        let mut value = constant(0.0);
        for c in 0..n {
            value = value.add(&joint[a][c].multiply(&joint[b][c]));
        }
        value
    };
    let theta_of = |name: &str| -> T {
        match layout.thetas.get(name) {
            Some((Some(index), ParameterDomain::Positive, _)) => coordinates[*index].exp(),
            Some((Some(index), ParameterDomain::Real, _)) => coordinates[*index].clone(),
            Some((_, _, value)) => constant(*value),
            None => constant(f64::NAN),
        }
    };
    let mut out = Vec::new();
    out.extend(means.iter().cloned());
    for subset in subsets {
        let s = subset.len();
        let omega_ss: Vec<Vec<T>> = subset
            .iter()
            .map(|&a| subset.iter().map(|&b| omega(q + a, q + b)).collect())
            .collect();
        // `B_S` row r = solve(Omega_SS, Omega_Sr)'.
        let rows: Vec<Vec<T>> = if s == 0 {
            vec![Vec::new(); q]
        } else {
            let lower = cholesky_generic(&omega_ss)?;
            (0..q)
                .map(|r| {
                    let column: Vec<T> = subset.iter().map(|&a| omega(q + a, r)).collect();
                    solve_generic(&lower, &column)
                })
                .collect()
        };
        for r in 0..q {
            for coefficient in &rows[r] {
                out.push(coefficient.clone());
            }
            let marginal = omega(r, r);
            let mut remaining = marginal.clone();
            for (position, &a) in subset.iter().enumerate() {
                remaining = remaining.subtract(&rows[r][position].multiply(&omega(q + a, r)));
            }
            out.push(marginal.clone());
            out.push(remaining.clone());
            out.push(constant(1.0).subtract(&remaining.divide(&marginal)));
            for (position, &a) in subset.iter().enumerate() {
                let transform = block.covariates[a].transform;
                for &value in &contrast_values[a] {
                    let z = transform.coordinate(value)?;
                    let shift = rows[r][position].scale(z);
                    out.push(shift.clone());
                    // The conditional mean of the effect at `value`, the subset's other
                    // covariates at their means.
                    let location = rows[r][position].multiply(&constant(z).subtract(&means[a]));
                    match &links[r] {
                        FremParameterLink::Log { theta, .. } => {
                            let theta = theta_of(theta);
                            out.push(shift.exp());
                            out.push(theta.multiply(&location.exp()));
                            out.push(theta.multiply(&location.add(&remaining.scale(0.5)).exp()));
                        }
                        FremParameterLink::Identity { theta, .. } => {
                            out.push(theta_of(theta).add(&location));
                        }
                        FremParameterLink::Unrecognized => {}
                    }
                }
            }
        }
        for a in 0..q {
            for b in 0..q {
                let mut value = omega(a, b);
                for (position, &c) in subset.iter().enumerate() {
                    value = value.subtract(&rows[a][position].multiply(&omega(q + c, b)));
                }
                out.push(value);
            }
        }
    }
    Ok(out)
}

/// The 5th and 95th percentiles of a covariate's recorded values, in its declared unit.
fn default_contrasts(population: &SegmentedPopulation, covariate: &str, scale: f64) -> Vec<f64> {
    let mut values: Vec<f64> = population
        .subjects
        .iter()
        .flat_map(|subject| &subject.events)
        .filter_map(|record| match &record.event {
            EventKind::CovariateValue {
                covariate: id,
                value: Some(SeriesValue::Number(value)),
                ..
            } if id == covariate => Some(scale * value),
            _ => None,
        })
        .collect();
    values.sort_by(f64::total_cmp);
    if values.is_empty() {
        return Vec::new();
    }
    vec![quantile(&values, 0.05), quantile(&values, 0.95)]
}

/// The FREM report of a fitted package (see the module documentation). `population` is the data
/// the fit was made on, for the default contrast values and the recorded units; `uncertainty`,
/// where given, is the fit's parameter uncertainty report.
pub fn report(
    fitted_package: &[u8],
    population: &SegmentedPopulation,
    uncertainty: Option<&ParameterUncertaintyReport>,
    request: &FremReportRequest,
) -> Result<FremReport> {
    if request.schema_version != FREM_REPORT_REQUEST_SCHEMA {
        return Err(MantraError::Validation(format!(
            "a FREM report request is {FREM_REPORT_REQUEST_SCHEMA}, not {}",
            request.schema_version
        )));
    }
    let package = load_model_package(fitted_package)?.package;
    let model_hash = package.semantic_hash()?;
    let plan = mantra_engine::covariates::bind_series_backed_covariates(
        package.compile()?,
        &population.declarations,
    )?;
    let block = plan
        .frem()
        .ok_or_else(|| MantraError::Validation("the fitted package is not a FREM model".into()))?
        .clone();
    let (q, k) = (block.response_dimension, block.dimension());
    let names: Vec<String> = block
        .covariates
        .iter()
        .map(|c| c.covariate.0.clone())
        .collect();
    let mut subsets: Vec<(Vec<usize>, &str)> = vec![(Vec::new(), "none")];
    subsets.extend((0..k).map(|a| (vec![a], "marginal")));
    if k > 1 {
        subsets.push(((0..k).collect(), "all"));
    }
    for requested in &request.subsets {
        let mut indices: Vec<usize> = requested
            .iter()
            .map(|name| {
                names.iter().position(|n| n == name).ok_or_else(|| {
                    MantraError::Validation(format!("{name} is not a FREM covariate of the model"))
                })
            })
            .collect::<Result<_>>()?;
        indices.sort_unstable();
        indices.dedup();
        subsets.push((indices, "requested"));
    }
    let subset_indices: Vec<Vec<usize>> = subsets.iter().map(|(s, _)| s.clone()).collect();
    let links: Vec<FremParameterLink> = plan
        .eta_ids
        .iter()
        .map(|effect| link_of(&plan, &effect.0))
        .collect();
    let contrast_values: Vec<Vec<f64>> = block
        .covariates
        .iter()
        .map(|c| match request.contrasts.get(&c.covariate.0) {
            Some(values) => values.clone(),
            None => default_contrasts(population, &c.covariate.0, c.recorded_scale.unwrap_or(1.0)),
        })
        .collect();

    // The coordinates the uncertainty report is over, or the plan's own (no uncertainty).
    let (labels, point): (Vec<String>, Vec<f64>) = match uncertainty {
        Some(report) => (
            report.coordinate_matrix_summary.parameters.clone(),
            report.fitted_point.coordinates.clone(),
        ),
        None => {
            let policy = mantra_model::RuntimePolicy::default();
            let field = mantra_fit::geometric_uncertainty::PopulationMetricField::new(
                &plan,
                population,
                &policy,
                mantra_fit::geometric_uncertainty::ExperimentalMetricKind::ObservedLaplaceHessian,
                1e-5,
                0.0,
            )?;
            (field.parameter_names()?, field.coordinates()?)
        }
    };
    let layout = layout(&plan, &labels)?;
    let d = point.len();
    let seeded: Vec<ForwardValue> = point
        .iter()
        .enumerate()
        .map(|(i, &value)| {
            let mut gradient = vec![0.0; d];
            gradient[i] = 1.0;
            ForwardValue::with_gradient(value, &gradient).expect("a first-order carrier")
        })
        .collect();
    let values = evaluate(
        &plan,
        &layout,
        &seeded,
        &subset_indices,
        &links,
        &contrast_values,
        d,
    )?;
    let covariance = uncertainty.and_then(|r| r.coordinate_matrix_summary.covariance.clone());
    let standard_error = |value: &ForwardValue| -> Option<f64> {
        let c = covariance.as_ref()?;
        let g = &value.derivatives;
        let variance: f64 = (0..d)
            .map(|i| (0..d).map(|j| g[i] * c[i][j] * g[j]).sum::<f64>())
            .sum();
        Some(variance.max(0.0).sqrt())
    };
    // Each quantity at every successful draw.
    let mut draw_values: Vec<Vec<f64>> = Vec::new();
    let mut failed_draws = 0;
    if let Some(report) = uncertainty {
        for draw in &report.draws {
            let Some(coordinates) = draw
                .coordinates
                .as_ref()
                .filter(|_| draw.status == Status::Ok)
            else {
                failed_draws += 1;
                continue;
            };
            let constants: Vec<ForwardValue> = coordinates
                .iter()
                .map(|&value| ForwardValue::constant(value, 0))
                .collect();
            match evaluate(
                &plan,
                &layout,
                &constants,
                &subset_indices,
                &links,
                &contrast_values,
                0,
            ) {
                Ok(values) => draw_values.push(values.iter().map(|v| v.value).collect()),
                Err(_) => failed_draws += 1,
            }
        }
    }
    let probabilities = &request.quantile_probabilities;
    let estimate_at = |index: usize| -> FremEstimate {
        let value = &values[index];
        let draw_quantiles = (!draw_values.is_empty()).then(|| {
            let mut column: Vec<f64> = draw_values.iter().map(|row| row[index]).collect();
            column.sort_by(f64::total_cmp);
            probabilities
                .iter()
                .map(|&p| quantile(&column, p))
                .collect()
        });
        FremEstimate {
            estimate: value.value,
            standard_error: standard_error(value),
            draw_quantiles,
        }
    };

    let mut cursor = 0;
    let covariates: Vec<FremReportCovariate> = block
        .covariates
        .iter()
        .enumerate()
        .map(|(a, c)| {
            let mean = estimate_at(cursor);
            cursor += 1;
            FremReportCovariate {
                covariate: c.covariate.0.clone(),
                effect: c.effect.0.clone(),
                transform: c.transform,
                unit: c.unit.symbol.clone(),
                mean,
                contrast_values: contrast_values[a].clone(),
            }
        })
        .collect();
    let mut subset_reports = Vec::new();
    for (subset, kind) in &subsets {
        let mut effects = Vec::new();
        for r in 0..q {
            let coefficients: Vec<FremEstimate> = subset
                .iter()
                .map(|_| {
                    let e = estimate_at(cursor);
                    cursor += 1;
                    e
                })
                .collect();
            let marginal_variance = estimate_at(cursor);
            let remaining_variance = estimate_at(cursor + 1);
            let fraction_explained = estimate_at(cursor + 2);
            cursor += 3;
            let mut contrasts = Vec::new();
            for &a in subset {
                for &value in &contrast_values[a] {
                    let shift = estimate_at(cursor);
                    cursor += 1;
                    let (ratio, conditional_median, conditional_mean) = match &links[r] {
                        FremParameterLink::Log { .. } => {
                            let triple = (
                                Some(estimate_at(cursor)),
                                Some(estimate_at(cursor + 1)),
                                Some(estimate_at(cursor + 2)),
                            );
                            cursor += 3;
                            triple
                        }
                        FremParameterLink::Identity { .. } => {
                            let median = estimate_at(cursor);
                            cursor += 1;
                            (None, Some(median.clone()), Some(median))
                        }
                        FremParameterLink::Unrecognized => (None, None, None),
                    };
                    contrasts.push(FremContrast {
                        covariate: names[a].clone(),
                        value,
                        shift,
                        ratio,
                        conditional_median,
                        conditional_mean,
                    });
                }
            }
            effects.push(FremEffectReport {
                effect: plan.eta_ids[r].0.clone(),
                link: links[r].clone(),
                coefficients,
                marginal_variance,
                remaining_variance,
                fraction_explained,
                contrasts,
            });
        }
        let remaining_covariance: Vec<Vec<f64>> = (0..q)
            .map(|a| (0..q).map(|b| values[cursor + a * q + b].value).collect())
            .collect();
        cursor += q * q;
        subset_reports.push(FremSubsetReport {
            subset: subset.iter().map(|&a| names[a].clone()).collect(),
            kind: (*kind).into(),
            effects,
            remaining_covariance,
        });
    }
    debug_assert_eq!(cursor, values.len());
    Ok(FremReport {
        schema_version: FREM_REPORT_SCHEMA.into(),
        model_hash,
        interpretation: "associations conditional on the fitted joint model, not causal effects: \
            each subset's coefficients and remaining variability are conditional on exactly the \
            covariates it names, so a marginal coefficient and a mutually adjusted one are \
            different quantities; coefficients are per unit of each covariate's Gaussian \
            coordinate"
            .into(),
        covariates,
        subsets: subset_reports,
        uncertainty: uncertainty.map(|report| FremReportUncertainty {
            status: report.status,
            qualified: report.qualification.qualified,
            standard_error: "delta method on the fitted point's coordinate covariance, exact \
                first-order derivatives of each quantity"
                .into(),
            draws: draw_values.len(),
            failed_draws,
            quantile_probabilities: probabilities.clone(),
        }),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use mantra_data::{compile_event_document, load_event_document};
    use mantra_reference::frem::reference_frem_conditional_moments;

    const MODEL: &str = include_str!("../../../fixtures/frem/one_compartment_oral_frem.model.json");
    const EVENTS: &str =
        include_str!("../../../fixtures/frem/one_compartment_oral_frem.events.json");

    fn population() -> SegmentedPopulation {
        compile_event_document(&load_event_document(EVENTS.as_bytes()).unwrap().document).unwrap()
    }

    fn joint() -> Vec<Vec<f64>> {
        let document: serde_json::Value = serde_json::from_str(MODEL).unwrap();
        serde_json::from_value(
            document["scientific_model"]["random_effects"][0]["covariance"].clone(),
        )
        .unwrap()
    }

    #[test]
    fn every_subset_is_the_sweep_of_the_joint_block() {
        let report = report(
            MODEL.as_bytes(),
            &population(),
            None,
            &FremReportRequest {
                subsets: vec![vec!["AGE".into(), "WT".into()]],
                ..Default::default()
            },
        )
        .unwrap();
        let kinds: Vec<&str> = report.subsets.iter().map(|s| s.kind.as_str()).collect();
        assert_eq!(kinds, ["none", "marginal", "marginal", "all", "requested"]);
        let omega = joint();
        for subset in &report.subsets {
            let indices: Vec<usize> = subset
                .subset
                .iter()
                .map(|name| if name == "WT" { 0 } else { 1 })
                .collect();
            let (b, v) = reference_frem_conditional_moments(&omega, 3, &indices);
            for (r, effect) in subset.effects.iter().enumerate() {
                for (position, coefficient) in effect.coefficients.iter().enumerate() {
                    assert!((coefficient.estimate - b[r][position]).abs() < 1e-12);
                }
                assert!((effect.remaining_variance.estimate - v[r][r]).abs() < 1e-12);
                for c in 0..3 {
                    assert!((subset.remaining_covariance[r][c] - v[r][c]).abs() < 1e-12);
                }
            }
        }
        // ETA_CL is log-linked through CL; a contrast at a value is `B h(value)`, its ratio the
        // exponential, and the conditional median `CL exp(B (h(c) - mu))`.
        let wt = &report.subsets[1];
        let cl = &wt.effects[0];
        assert_eq!(
            cl.link,
            FremParameterLink::Log {
                individual: "CL_i".into(),
                theta: "CL".into()
            }
        );
        assert_eq!(report.covariates[0].contrast_values.len(), 2);
        let contrast = &cl.contrasts[0];
        let b = cl.coefficients[0].estimate;
        let z = mantra_types::math::ln(contrast.value / 70.0);
        assert!((contrast.shift.estimate - b * z).abs() < 1e-14);
        assert!(
            (contrast.ratio.as_ref().unwrap().estimate - mantra_types::math::exp(b * z)).abs()
                < 1e-14
        );
        let median = 4.0 * mantra_types::math::exp(b * (z - 0.02));
        assert!((contrast.conditional_median.as_ref().unwrap().estimate - median).abs() < 1e-12);
        let mean =
            4.0 * mantra_types::math::exp(b * (z - 0.02) + 0.5 * cl.remaining_variance.estimate);
        assert!((contrast.conditional_mean.as_ref().unwrap().estimate - mean).abs() < 1e-12);
        // The covariates' coordinates do not reach ETA_KA: zero coefficients, nothing explained.
        assert_eq!(wt.effects[2].coefficients[0].estimate, 0.0);
        assert_eq!(wt.effects[2].fraction_explained.estimate, 0.0);
    }

    #[test]
    fn the_delta_methods_derivatives_are_those_of_the_reported_quantities() {
        let package = load_model_package(MODEL.as_bytes()).unwrap().package;
        let population = population();
        let plan = mantra_engine::covariates::bind_series_backed_covariates(
            package.compile().unwrap(),
            &population.declarations,
        )
        .unwrap();
        let policy = mantra_model::RuntimePolicy::default();
        let field = mantra_fit::geometric_uncertainty::PopulationMetricField::new(
            &plan,
            &population,
            &policy,
            mantra_fit::geometric_uncertainty::ExperimentalMetricKind::ObservedLaplaceHessian,
            1e-5,
            0.0,
        )
        .unwrap();
        let labels = field.parameter_names().unwrap();
        let point = field.coordinates().unwrap();
        let layout = layout(&plan, &labels).unwrap();
        let subsets = vec![vec![0], vec![1], vec![0, 1]];
        let links: Vec<FremParameterLink> =
            plan.eta_ids.iter().map(|e| link_of(&plan, &e.0)).collect();
        let contrasts = vec![vec![55.0, 95.0], vec![25.0]];
        let d = point.len();
        let seeded: Vec<ForwardValue> = (0..d)
            .map(|i| {
                let mut g = vec![0.0; d];
                g[i] = 1.0;
                ForwardValue::with_gradient(point[i], &g).unwrap()
            })
            .collect();
        let exact = evaluate(&plan, &layout, &seeded, &subsets, &links, &contrasts, d).unwrap();
        let at = |coordinates: &[f64]| -> Vec<f64> {
            let constants: Vec<ForwardValue> = coordinates
                .iter()
                .map(|&v| ForwardValue::constant(v, 0))
                .collect();
            evaluate(&plan, &layout, &constants, &subsets, &links, &contrasts, 0)
                .unwrap()
                .iter()
                .map(|v| v.value)
                .collect()
        };
        let h = 1e-6;
        for i in 0..d {
            let mut plus = point.clone();
            let mut minus = point.clone();
            plus[i] += h;
            minus[i] -= h;
            let (fp, fm) = (at(&plus), at(&minus));
            for (q, value) in exact.iter().enumerate() {
                let fd = (fp[q] - fm[q]) / (2.0 * h);
                assert!(
                    (fd - value.derivatives[i]).abs() < 1e-6 * value.derivatives[i].abs().max(1.0),
                    "quantity {q}, coordinate {} ({}): {} vs {fd}",
                    i,
                    labels[i],
                    value.derivatives[i]
                );
            }
        }
    }
}
