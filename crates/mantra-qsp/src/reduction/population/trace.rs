//! The population law as a field of #445's tracer, and the report of a trace.

use std::cell::Cell;

use mantra_data::SegmentedPopulation;
use mantra_information::first_order_gaussian::{gaussian_law_evaluation, GaussianLaw};
use mantra_information::prior_moment_gaussian::{PriorMomentRule, PRIOR_MOMENT_GAUSSIAN_OBJECTIVE};
use mantra_information::{
    first_order_fisher_rao_information, FirstOrderInformationVariant, FirstOrderRecordCounts,
    FirstOrderWant, FirstOrderWhitenedTangents, FIRST_ORDER_GAUSSIAN_OBJECTIVE,
};
use mantra_manifolds::geodesic_forcing;
use mantra_model::{
    min_pivot_fraction_of_factor, ExecutableModelPlan, ModelPackage, RuntimePolicy,
};
use mantra_types::{MantraError, Result};
use serde::{Deserialize, Serialize};

use super::law::{
    compile, design_divergence, gram, laws, select, weighted_rows, Chart, CoordinateKind,
};
use super::request::{ComparatorSettings, FieldSettings, PopulationReductionRequest};
use crate::reduction::trace::{
    decompose, trace_branches, AnchorSpectrum, Branch, BranchStop, MetricField, TracePoint,
};

pub(super) const METRIC_DESCRIPTION: &str =
    "sum over the discovery templates, by weight, of the full expected Fisher information of the \
     first-order Gaussian marginal law of a new subject's observed records (linearized in eta at \
     eta = 0), over the free population chart in chart units; not the information of the nonlinear \
     marginal law";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PopulationTrace {
    /// The law's objective name.
    pub law: String,
    pub metric_description: String,
    pub model_semantic_hash: String,
    pub chart: Vec<PopulationCoordinate>,
    pub templates: Vec<TemplateAccount>,
    /// The singular values of the weighted whitened tangents: square roots of the information's
    /// eigenvalues, in chart units.
    pub anchor: AnchorSpectrum,
    /// The largest entry of `T'T` less the stored information of the same law, over the
    /// information's largest entry.
    pub gram_disagreement: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub comparator: Option<Comparator>,
    pub branches: Vec<PopulationBranch>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PopulationCoordinate {
    pub label: String,
    /// The chart coordinate is this times the traced one.
    pub unit: f64,
    pub anchor: f64,
    pub natural_value: f64,
}

/// A template's records by state: what the law is over, and what it is not.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TemplateAccount {
    pub subject: String,
    pub weight: f64,
    pub records: FirstOrderRecordCounts,
}

/// A branch of the shared tracer. Its lengths and displacements are of the law: `displacement`
/// and `plateau_motion` are `sqrt(2 KL)` of the weighted design.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PopulationBranch {
    pub branch: Branch,
    pub stop: BranchStop,
    /// The largest stencil error of the acceleration along the branch and its refined trace, over
    /// `max(1, |a|)`, both in the metric norm.
    pub max_stencil_error: f64,
    /// Where each coordinate went, at the last accepted point.
    pub movement: Vec<Movement>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Movement {
    pub label: String,
    pub direction: MovementDirection,
    /// In chart units, from the anchor.
    pub change: f64,
    pub natural_value: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MovementDirection {
    /// A positive quantity falling toward zero: at least the declared movement from the anchor,
    /// falling at every point of the window.
    Vanishing,
    Diverging,
    Finite,
}

/// The separately named law's reading of the first-order law's weakest directions at the anchor.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Comparator {
    pub law: String,
    pub points_per_dimension: u8,
    /// Why the comparator has no reading here (its scope, or a failed node).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unavailable: Option<String>,
    pub singular_values: Vec<f64>,
    /// Every direction null under the first-order law, or its weakest where none is.
    pub directions: Vec<ComparatorDirection>,
    /// A direction the first-order law calls null carries information under the comparator.
    pub false_null: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ComparatorDirection {
    pub direction: Vec<f64>,
    /// `sqrt(u' G u)` under each law.
    pub first_order: f64,
    pub comparator: f64,
    pub null_under_first_order: bool,
}

/// The law of the design templates over the chart.
pub(super) struct LawField<'a> {
    pub plan: &'a ExecutableModelPlan,
    pub templates: &'a SegmentedPopulation,
    pub weights: &'a [f64],
    pub chart: &'a Chart,
    pub policy: &'a RuntimePolicy,
}

impl LawField<'_> {
    pub fn at(&self, x: &[f64]) -> Result<(Vec<Vec<f64>>, Vec<FirstOrderWhitenedTangents>)> {
        let moved = self.chart.plan_at(self.plan, x)?;
        let laws = laws(&moved, self.templates, self.policy)?;
        Ok((weighted_rows(&laws, self.weights, &self.chart.units), laws))
    }
}

/// [`LawField`] with one trace's stencil and what it met.
struct TracedField<'a> {
    law: &'a LawField<'a>,
    settings: &'a FieldSettings,
    window: usize,
    step: f64,
    worst: Cell<f64>,
    refusal: Cell<Option<BranchStop>>,
}

impl TracedField<'_> {
    fn movement(&self, points: &[TracePoint]) -> Vec<MovementDirection> {
        let chart = self.law.chart;
        let from = points.len().saturating_sub(self.window + 1);
        (0..chart.labels.len())
            .map(|j| {
                let last = points.last().map_or(0.0, |p| p.coordinates[j]);
                let change = last - chart.anchor[j];
                let monotone = |sign: f64| {
                    points[from..]
                        .windows(2)
                        .all(|pair| sign * (pair[1].coordinates[j] - pair[0].coordinates[j]) > 0.0)
                };
                if chart.kinds[j] != CoordinateKind::Log
                    || change.abs() < self.settings.minimum_movement
                    || points.len() < 2
                {
                    MovementDirection::Finite
                } else if change < 0.0 && monotone(-1.0) {
                    MovementDirection::Vanishing
                } else if change > 0.0 && monotone(1.0) {
                    MovementDirection::Diverging
                } else {
                    MovementDirection::Finite
                }
            })
            .collect()
    }
}

fn norm(values: impl Iterator<Item = f64>) -> f64 {
    values.map(|v| v * v).sum::<f64>().sqrt()
}

impl MetricField for TracedField<'_> {
    type State = Vec<FirstOrderWhitenedTangents>;

    fn labels(&self) -> &[String] {
        &self.law.chart.labels
    }

    fn at(&self, c: &[f64]) -> Result<(Vec<Vec<f64>>, Self::State)> {
        self.law.at(c)
    }

    fn acceleration(&self, c: &[f64], v: &[f64], rank_tolerance: f64) -> Result<Vec<f64>> {
        self.refusal.set(Some(BranchStop::EvaluationRefused));
        let p = c.len();
        let (rows, _) = self.law.at(c)?;
        let (values, vectors) = decompose(&rows, p);
        if values[p - 1] < rank_tolerance * values[0] {
            self.refusal.set(Some(BranchStop::SensitivityCollapse));
            return Err(MantraError::Numerical(
                "the whitened tangents are not resolved at this point (below the rank tolerance)"
                    .into(),
            ));
        }
        let law = self.law;
        let forcing = geodesic_forcing(
            c,
            v,
            self.step,
            |points| match mantra_exec::map_outer_items(
                mantra_exec::Axis::Point,
                None,
                points,
                |x| law.at(x).map(|(rows, _)| rows),
            ) {
                Ok(rows) => rows,
                Err(error) => vec![Err(error)],
            },
        )?;
        // `T'T a = -f` through the decomposition: along each right singular vector `u_k`,
        // `sigma_k (u_k . a) = -(u_k . f) / sigma_k`, which is also the component of `a` in the
        // metric norm.
        let along = |f: &[f64]| -> Vec<f64> {
            values
                .iter()
                .zip(&vectors)
                .map(|(s, u)| u.iter().zip(f).map(|(a, b)| a * b).sum::<f64>() / s)
                .collect()
        };
        let solved = along(&forcing.values);
        let error = norm(along(&forcing.error).into_iter()) / norm(solved.iter().copied()).max(1.0);
        self.worst.set(self.worst.get().max(error));
        if error.is_nan() || error > self.settings.stencil_tolerance {
            self.refusal.set(Some(BranchStop::DerivativeUnresolved));
            return Err(MantraError::Numerical(format!(
                "the metric's derivatives are not resolved here: the stencil's error is \
                 {error:.3e} in the metric norm, above {:.3e}",
                self.settings.stencil_tolerance
            )));
        }
        self.refusal.set(None);
        Ok((0..p)
            .map(|j| {
                -solved
                    .iter()
                    .zip(&values)
                    .zip(&vectors)
                    .map(|((w, s), u)| w / s * u[j])
                    .sum::<f64>()
            })
            .collect())
    }

    fn distance(&self, a: &Self::State, b: &Self::State) -> f64 {
        // The records are the design's at every point, so the laws always compare.
        design_divergence(a, b, self.law.weights)
            .map_or(f64::INFINITY, |kl| (2.0 * kl.max(0.0)).sqrt())
    }

    fn natural_values(&self, c: &[f64]) -> Option<Vec<f64>> {
        Some(self.law.chart.natural(c))
    }

    fn chart_limit(&self, c: &[f64]) -> Option<String> {
        let moved = self.law.chart.plan_at(self.law.plan, c).ok()?;
        if moved.omega_free_dimension() == 0 {
            return None;
        }
        let fraction = min_pivot_fraction_of_factor(moved.free_omega_lower().ok()?);
        (fraction <= self.settings.covariance_pivot_floor).then(|| {
            format!(
                "the random effects' covariance reached a pivot of {fraction:.3e} of its \
                 variance, at or below the declared floor {:.3e},",
                self.settings.covariance_pivot_floor
            )
        })
    }

    fn approaches_limit(&self, points: &[TracePoint]) -> bool {
        self.movement(points)
            .iter()
            .any(|m| *m != MovementDirection::Finite)
    }

    fn max_speed_drift(&self) -> f64 {
        self.settings.max_speed_drift
    }

    fn take_derivative_error(&self) -> f64 {
        self.worst.replace(0.0)
    }

    fn refusal(&self) -> Option<BranchStop> {
        self.refusal.get()
    }
}

/// Traces both branches of the weakest resolved direction of the discovery design's law.
pub fn trace_population(
    package: &ModelPackage,
    discovery: &SegmentedPopulation,
    request: &PopulationReductionRequest,
    policy: &RuntimePolicy,
) -> Result<PopulationTrace> {
    policy.validate()?;
    request.validate()?;
    let plan = compile(package, request.held.as_ref())?;
    let chart = Chart::of(&plan, &request.real_scales)?;
    let templates = select(discovery, request.discovery.iter().map(|t| &t.subject))?;
    let weights: Vec<f64> = request.discovery.iter().map(|t| t.weight).collect();
    let hash = package.semantic_hash()?;
    mantra_exec::scope(policy.num_threads, || {
        let field = LawField {
            plan: &plan,
            templates: &templates,
            weights: &weights,
            chart: &chart,
            policy,
        };
        trace_field(&field, request, hash)
    })?
}

fn trace_field(
    law: &LawField<'_>,
    request: &PopulationReductionRequest,
    model_semantic_hash: String,
) -> Result<PopulationTrace> {
    let chart = law.chart;
    let p = chart.labels.len();
    let accounts = accounts(law)?;
    let (rows, start) = law.at(&chart.anchor).map_err(|error| {
        MantraError::Validation(format!("the anchor's law cannot be evaluated: {error}"))
    })?;
    let gram_disagreement = gram_disagreement(law, &gram(&rows, p))?;
    let traced = |step: f64| TracedField {
        law,
        settings: &request.field,
        window: request.trace.boundary.window,
        step,
        worst: Cell::new(0.0),
        refusal: Cell::new(None),
    };
    let field = traced(request.field.stencil_step);
    // The refined trace halves the stencil as well as tightening the integrator.
    let refined = traced(0.5 * request.field.stencil_step);
    let (anchor, branches) = trace_branches(
        &field,
        &refined,
        &request.trace,
        &chart.anchor,
        &rows,
        &start,
    );
    let comparator = request
        .comparator
        .as_ref()
        .map(|settings| comparator(law, &rows, settings, request.trace.rank_tolerance));
    let natural = chart.natural(&chart.anchor);
    Ok(PopulationTrace {
        law: FIRST_ORDER_GAUSSIAN_OBJECTIVE.into(),
        metric_description: METRIC_DESCRIPTION.into(),
        model_semantic_hash,
        chart: (0..p)
            .map(|j| PopulationCoordinate {
                label: chart.labels[j].clone(),
                unit: chart.units[j],
                anchor: chart.anchor[j],
                natural_value: natural[j],
            })
            .collect(),
        templates: accounts,
        anchor,
        gram_disagreement,
        comparator,
        branches: branches
            .into_iter()
            .map(|traced| {
                let last = traced
                    .branch
                    .points
                    .last()
                    .map_or(&chart.anchor, |p| &p.coordinates);
                let natural = chart.natural(last);
                let movement = field
                    .movement(&traced.branch.points)
                    .into_iter()
                    .enumerate()
                    .map(|(j, direction)| Movement {
                        label: chart.labels[j].clone(),
                        direction,
                        change: last[j] - chart.anchor[j],
                        natural_value: natural[j],
                    })
                    .collect();
                PopulationBranch {
                    branch: traced.branch,
                    stop: traced.stop,
                    max_stencil_error: traced.derivative_error,
                    movement,
                }
            })
            .collect(),
    })
}

/// Every template's records by state. A censored or aggregate record is refused where the law is
/// evaluated.
fn accounts(law: &LawField<'_>) -> Result<Vec<TemplateAccount>> {
    let evaluation = gaussian_law_evaluation(
        law.plan,
        law.templates,
        GaussianLaw::Linearized(mantra_information::linearization::LinearizationPoint::Zero),
        FirstOrderInformationVariant::Full,
        FirstOrderWant::Value,
        law.policy,
    )?;
    if let Some(failure) = evaluation.failures.first() {
        return Err(MantraError::Validation(format!(
            "template {} has no first-order law: {}",
            failure.subject.0, failure.message
        )));
    }
    Ok(evaluation
        .subjects
        .iter()
        .zip(law.weights)
        .map(|(subject, weight)| TemplateAccount {
            subject: subject.subject.0.clone(),
            weight: *weight,
            records: subject.counts,
        })
        .collect())
}

/// The Gram matrix against the stored information of the same law, subject by subject.
fn gram_disagreement(law: &LawField<'_>, gram: &[Vec<f64>]) -> Result<f64> {
    let stored = first_order_fisher_rao_information(
        law.plan,
        law.templates,
        FirstOrderInformationVariant::Full,
        law.policy,
    )?;
    let units = &law.chart.units;
    let mut worst: f64 = 0.0;
    let mut largest: f64 = 0.0;
    for (a, row) in gram.iter().enumerate() {
        for (b, value) in row.iter().enumerate() {
            let total: f64 = stored
                .subjects
                .iter()
                .zip(law.weights)
                .map(|(subject, weight)| weight * subject.values[a][b] * units[a] * units[b])
                .sum();
            worst = worst.max((value - total).abs());
            largest = largest.max(total.abs());
        }
    }
    Ok(if largest > 0.0 { worst / largest } else { 0.0 })
}

fn comparator(
    law: &LawField<'_>,
    rows: &[Vec<f64>],
    settings: &ComparatorSettings,
    rank_tolerance: f64,
) -> Comparator {
    let p = law.chart.labels.len();
    let mut report = Comparator {
        law: PRIOR_MOMENT_GAUSSIAN_OBJECTIVE.into(),
        points_per_dimension: settings.points_per_dimension,
        unavailable: None,
        singular_values: Vec::new(),
        directions: Vec::new(),
        false_null: false,
    };
    let information = match prior_moment_information(law, settings) {
        Ok(information) => information,
        Err(error) => {
            report.unavailable = Some(error.to_string());
            return report;
        }
    };
    // The comparator gives a matrix, not rows: its eigenvalues are roots of information and are
    // reported for scale only; no rank is read from them.
    let (eigenvalues, _) = decompose(&information, p);
    report.singular_values = eigenvalues.iter().map(|e| e.max(0.0).sqrt()).collect();
    let (values, vectors) = decompose(rows, p);
    let nulls = values
        .iter()
        .filter(|s| **s < rank_tolerance * values[0])
        .count();
    for k in p - nulls.max(1)..p {
        let u = &vectors[k];
        let quadratic: f64 = (0..p)
            .map(|a| u[a] * (0..p).map(|b| information[a][b] * u[b]).sum::<f64>())
            .sum();
        let seen = quadratic.max(0.0).sqrt();
        report.false_null |= nulls > 0 && seen >= settings.false_null_above;
        report.directions.push(ComparatorDirection {
            direction: u.clone(),
            first_order: values[k],
            comparator: seen,
            null_under_first_order: nulls > 0,
        });
    }
    report
}

/// The weighted design's information under the prior-moment law, in chart units.
fn prior_moment_information(
    law: &LawField<'_>,
    settings: &ComparatorSettings,
) -> Result<Vec<Vec<f64>>> {
    let rule = PriorMomentRule::new(settings.points_per_dimension)?;
    let units = &law.chart.units;
    let p = units.len();
    let mut total = vec![vec![0.0; p]; p];
    for (subject, weight) in law.templates.subjects.iter().zip(law.weights) {
        let template = SegmentedPopulation {
            subjects: vec![subject.clone()],
            total_records: subject.events.len(),
            declarations: law.templates.declarations.clone(),
        };
        let evaluation = gaussian_law_evaluation(
            law.plan,
            &template,
            GaussianLaw::PriorMoment(rule),
            FirstOrderInformationVariant::Full,
            FirstOrderWant::ValueScoreFisher,
            law.policy,
        )?;
        let Some(fisher) = evaluation.fisher else {
            return Err(MantraError::Numerical(
                evaluation.failures.first().map_or_else(
                    || format!("template {} has no prior-moment law", subject.subject.0),
                    |failure| failure.message.clone(),
                ),
            ));
        };
        for a in 0..p {
            for b in 0..p {
                total[a][b] += weight * fisher.values[a][b] * units[a] * units[b];
            }
        }
    }
    Ok(total)
}
