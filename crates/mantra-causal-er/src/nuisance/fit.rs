//! Fitting a nuisance model by maximum likelihood on its person-interval rows.
//!
//! The optimizer is `mantra_fit::rtr_core`'s Riemannian trust region over one chart factor per
//! parameter (`real` or `log_positive`), stepped in the metric the caller names: the model's
//! expected (Fisher) information by default, its observed Hessian, or the chart's Euclidean metric
//! (issue #281's gate 1). Sums over rows go through `mantra_exec::reduce::Accumulator` in the
//! runtime policy's declared order.

use super::expression::Predictor;
use super::likelihood::{row_term, Family};
use crate::report::{NuisanceCovariance, NuisanceFitReport};
use crate::request::{NuisanceModel, NuisanceSource, ParameterChart};
use mantra_exec::reduce::Accumulator;
use mantra_fit::chart_units::ChartUnit;
use mantra_fit::rtr_core::{
    minimize_on_manifold, ManifoldObjective, MetricFrame, ObjectiveEvaluation, RtrCoreConfig,
};
use mantra_fit::spectrum_without_ridge;
use mantra_manifolds::{ManifoldFactor, ProductManifold, ProductPoint};
use mantra_types::math;
use mantra_types::{MantraError, ReductionOrder, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// The operator a nuisance fit's spectrum and model-based covariance are of.
pub const EXPECTED_INFORMATION_OPERATOR: &str =
    "nuisance_expected_information_given_row_features_in_declared_chart";

/// `A^-1` of a symmetric positive definite matrix: the model crate's Cholesky (its test relative
/// to each pivot's own diagonal entry) and the engine's inverse from that factor.
fn spd_inverse(a: &[Vec<f64>]) -> Result<Vec<Vec<f64>>> {
    mantra_engine::prior_whitening::inverse_from_cholesky(&mantra_model::cholesky(a)?)
}

/// `B M B` for symmetric `B` (no shared dense product exists to reuse).
fn sandwich(bread: &[Vec<f64>], meat: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let n = bread.len();
    let product = |a: &[Vec<f64>], b: &[Vec<f64>]| -> Vec<Vec<f64>> {
        (0..n)
            .map(|i| {
                (0..n)
                    .map(|j| (0..n).map(|k| a[i][k] * b[k][j]).sum())
                    .collect()
            })
            .collect()
    };
    product(&product(bread, meat), bread)
}

/// One row a nuisance model is fit to.
#[derive(Debug, Clone, PartialEq)]
pub struct NuisanceRow {
    /// Index of the subject (the sandwich's cluster).
    pub subject: usize,
    pub features: BTreeMap<String, f64>,
    pub response: f64,
    /// Bootstrap multiplicity (1 for the observed data).
    pub weight: f64,
}

/// The metric a fit steps in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum FitMetric {
    /// The expected (Fisher) information of the declared law given the rows' features.
    #[default]
    ExpectedInformation,
    /// The observed Hessian of the negative log-likelihood.
    ObservedHessian,
    /// The chart coordinates' Euclidean metric.
    Euclidean,
}

/// A nuisance model ready to evaluate: its predictor, family and parameter charts.
#[derive(Debug, Clone)]
pub struct Model {
    pub role: String,
    pub predictor: Predictor,
    pub family: Family,
    pub charts: Vec<ParameterChart>,
    pub start: Vec<f64>,
    pub supplied: Option<Vec<f64>>,
    pub floor: Option<f64>,
}

impl Model {
    pub fn new(
        role: &str,
        model: &NuisanceModel,
        admissible: &std::collections::BTreeSet<String>,
    ) -> Result<Self> {
        let parameters: Vec<String> = model.parameters.iter().map(|p| p.id.clone()).collect();
        let predictor = Predictor::new(role, &model.predictor, &parameters, admissible)?;
        let family = Family::new(&model.family)?;
        let supplied = match &model.source {
            NuisanceSource::Fit => None,
            NuisanceSource::Supplied { values } => {
                Some(parameters.iter().map(|p| values[p]).collect())
            }
        };
        Ok(Self {
            role: role.to_string(),
            predictor,
            family,
            charts: model.parameters.iter().map(|p| p.chart).collect(),
            start: model.parameters.iter().map(|p| p.start).collect(),
            supplied,
            floor: model.simulation_floor,
        })
    }

    pub fn parameters(&self) -> &[String] {
        &self.predictor.parameters
    }

    fn manifold(&self) -> ProductManifold {
        ProductManifold::new(
            self.charts
                .iter()
                .map(|chart| match chart {
                    ParameterChart::Real => ManifoldFactor::Real { dimension: 1 },
                    ParameterChart::LogPositive => ManifoldFactor::LogPositive { dimension: 1 },
                })
                .collect(),
        )
    }

    fn chart_coordinates(&self, natural: &[f64]) -> Vec<f64> {
        natural
            .iter()
            .zip(&self.charts)
            .map(|(x, chart)| match chart {
                ParameterChart::Real => *x,
                ParameterChart::LogPositive => math::ln(*x),
            })
            .collect()
    }

    /// `d natural / d chart` per coordinate: one, or the value on the log chart.
    fn chart_scale(&self, natural: &[f64]) -> Vec<f64> {
        natural
            .iter()
            .zip(&self.charts)
            .map(|(x, chart)| match chart {
                ParameterChart::Real => 1.0,
                ParameterChart::LogPositive => *x,
            })
            .collect()
    }
}

/// Weighted sums over the rows at one point.
pub struct Totals {
    pub value: f64,
    pub gradient: Vec<f64>,
    pub hessian: Vec<Vec<f64>>,
    pub fisher: Vec<Vec<f64>>,
    /// Per-cluster score sums, for the sandwich.
    pub scores: BTreeMap<usize, Vec<f64>>,
}

/// The weighted negative log-likelihood and its derivatives at `theta` over `rows`.
pub fn totals(
    model: &Model,
    theta: &[f64],
    rows: &[NuisanceRow],
    order: ReductionOrder,
) -> Result<Totals> {
    let n = theta.len();
    let terms = mantra_exec::try_map(mantra_exec::Axis::Record, rows, |row| {
        row_term(
            &model.predictor,
            &model.family,
            theta,
            &row.features,
            row.response,
        )
    })?;
    let mut value = Accumulator::new(order, 0.0);
    let mut gradient = Accumulator::new(order, vec![0.0; n]);
    let mut hessian = Accumulator::new(order, vec![vec![0.0; n]; n]);
    let mut fisher = Accumulator::new(order, vec![vec![0.0; n]; n]);
    let mut scores: BTreeMap<usize, Accumulator<Vec<f64>>> = BTreeMap::new();
    for (row, term) in rows.iter().zip(&terms) {
        let w = row.weight;
        value.add(&(w * term.value));
        let g: Vec<f64> = term.gradient.iter().map(|x| w * x).collect();
        gradient.add(&g);
        hessian.add_with(|h| add_scaled(h, &term.hessian, w));
        fisher.add_with(|f| add_scaled(f, &term.fisher, w));
        scores
            .entry(row.subject)
            .or_insert_with(|| Accumulator::new(order, vec![0.0; n]))
            .add(&g);
    }
    Ok(Totals {
        value: value.finish(),
        gradient: gradient.finish(),
        hessian: hessian.finish(),
        fisher: fisher.finish(),
        scores: scores.into_iter().map(|(k, a)| (k, a.finish())).collect(),
    })
}

fn add_scaled(into: &mut [Vec<f64>], term: &[Vec<f64>], w: f64) {
    for (row, source) in into.iter_mut().zip(term) {
        for (x, y) in row.iter_mut().zip(source) {
            *x += w * y;
        }
    }
}

struct Objective<'a> {
    model: &'a Model,
    rows: &'a [NuisanceRow],
    order: ReductionOrder,
    metric: FitMetric,
}

impl ManifoldObjective for Objective<'_> {
    fn evaluate(&mut self, natural: &[f64]) -> Result<ObjectiveEvaluation> {
        match totals(self.model, natural, self.rows, self.order) {
            Ok(t) if t.value.is_finite() => Ok(ObjectiveEvaluation {
                value: Some(t.value),
                feasible: true,
                gradient: t.gradient,
                hessian: Some(t.hessian.clone()),
                metric: match self.metric {
                    FitMetric::ExpectedInformation => Some(t.fisher),
                    FitMetric::ObservedHessian => Some(t.hessian),
                    FitMetric::Euclidean => None,
                },
                note: None,
            }),
            Ok(t) => Ok(ObjectiveEvaluation {
                value: None,
                feasible: false,
                gradient: Vec::new(),
                hessian: None,
                metric: None,
                note: Some(format!("the objective is not finite ({})", t.value)),
            }),
            Err(error) => Ok(ObjectiveEvaluation {
                value: None,
                feasible: false,
                gradient: Vec::new(),
                hessian: None,
                metric: None,
                note: Some(error.to_string()),
            }),
        }
    }
}

/// The fitted (or supplied) parameter values of a model, with its report.
#[derive(Debug, Clone)]
pub struct Fitted {
    pub theta: Vec<f64>,
    pub report: NuisanceFitReport,
}

/// Fits `model` to `rows` (or takes its supplied values) and reports the fit, its metric spectrum
/// before any ridge, and its model-based and subject-clustered sandwich covariances where the
/// metric has full numerical rank.
pub fn fit(
    model: &Model,
    rows: &[NuisanceRow],
    order: ReductionOrder,
    metric: FitMetric,
    max_iterations: usize,
) -> Result<Fitted> {
    if rows.is_empty() {
        return Err(MantraError::Validation(format!(
            "the {} has no eligible row to fit",
            model.role
        )));
    }
    let (theta, converged, iterations, reason) = match &model.supplied {
        Some(values) => (values.clone(), true, 0, "supplied".to_string()),
        None => {
            let manifold = model.manifold();
            let start =
                ProductPoint::from_coordinates(&manifold, &model.chart_coordinates(&model.start))?;
            // The population fits' own stopping tolerances (`FitConfig::default()`).
            let defaults = mantra_fit::FitConfig::default();
            let config = RtrCoreConfig {
                max_iterations,
                gradient_tolerance: defaults.gradient_tolerance,
                objective_tolerance: defaults.objective_tolerance,
                metric_frame: match metric {
                    FitMetric::Euclidean => MetricFrame::Chart,
                    _ => MetricFrame::Natural,
                },
                ..RtrCoreConfig::default()
            };
            let mut objective = Objective {
                model,
                rows,
                order,
                metric,
            };
            // Its iterations report as a nuisance fit's, not a design search's (issue #417).
            let result = mantra_exec::progress::named_loop(
                mantra_exec::progress::Loop::NuisanceFit,
                || minimize_on_manifold(&manifold, &mut objective, &start, &config),
            )?;
            (
                result.natural.clone(),
                result.converged,
                result.iterations.len(),
                format!("{:?}", result.reason),
            )
        }
    };
    let t = totals(model, &theta, rows, order)?;
    let scale = model.chart_scale(&theta);
    let chart_fisher: Vec<Vec<f64>> = (0..theta.len())
        .map(|i| {
            (0..theta.len())
                .map(|j| scale[i] * t.fisher[i][j] * scale[j])
                .collect()
        })
        .collect();
    let units: Vec<ChartUnit> = model
        .charts
        .iter()
        .map(|chart| match chart {
            ParameterChart::Real => ChartUnit::OwnEntry,
            ParameterChart::LogPositive => ChartUnit::ONE,
        })
        .collect();
    let spectrum = spectrum_without_ridge(
        EXPECTED_INFORMATION_OPERATOR,
        model.parameters().to_vec(),
        &chart_fisher,
        &units,
    )?;
    let full_rank = spectrum.outcome.qualifies();
    let covariance = if full_rank {
        let model_based = spd_inverse(&t.fisher)?;
        let cluster = match spd_inverse(&t.hessian) {
            Ok(bread) => {
                let n = theta.len();
                let mut meat = vec![vec![0.0; n]; n];
                for u in t.scores.values() {
                    for i in 0..n {
                        for j in 0..n {
                            meat[i][j] += u[i] * u[j];
                        }
                    }
                }
                Some(sandwich(&bread, &meat))
            }
            Err(_) => None,
        };
        NuisanceCovariance::Available {
            model_based,
            cluster_sandwich: cluster,
        }
    } else {
        NuisanceCovariance::Unavailable {
            reason: format!(
                "the expected information's metric outcome is {:?} ({} numerically zero, {} \
negative of {} directions); no covariance is formed and no ridge is taken",
                spectrum.outcome,
                spectrum.numerically_zero,
                spectrum.negative,
                spectrum.directions.len()
            ),
        }
    };
    let gradient_norm = t.gradient.iter().map(|g| g * g).sum::<f64>().sqrt();
    Ok(Fitted {
        report: NuisanceFitReport {
            role: model.role.clone(),
            source: if model.supplied.is_some() {
                "supplied".into()
            } else {
                "maximum_likelihood".into()
            },
            metric,
            parameters: model.parameters().to_vec(),
            estimates: theta.clone(),
            rows: rows.len(),
            objective: t.value,
            gradient_norm,
            converged,
            iterations,
            stop: reason,
            metric_spectrum: spectrum,
            covariance,
        },
        theta,
    })
}
