//! The population law of declared templates as a field over the population chart: each template's
//! first-order Gaussian law, the weighted whitened tangents whose Gram matrix is the design's
//! information, and the divergence between two such laws.

use std::collections::BTreeMap;

use mantra_data::SegmentedPopulation;
use mantra_fit::chart_units::{fixed_chart_units, ChartUnit};
use mantra_information::{first_order_whitened_tangents, FirstOrderWhitenedTangents};
use mantra_manifolds::CovarianceChart;
use mantra_model::{
    held::{resolve_held_parameters, HeldParameterRequest},
    ExecutableModelPlan, ModelPackage, ParameterDomain, RuntimePolicy,
};
use mantra_types::{math, MantraError, Result};
use serde::{Deserialize, Serialize};

use super::request::TemplateWeight;

/// What a coordinate's motion to plus or minus infinity means.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum CoordinateKind {
    /// The logarithm of a natural value: it vanishes or diverges.
    Log,
    /// Anything else: a location, a logit, a covariance factor's strict-lower entry.
    Other,
}

/// The free coordinates of a plan, `[fixed; residual; omega log-Cholesky]`, each divided by its
/// chart unit.
#[derive(Debug, Clone)]
pub(super) struct Chart {
    pub labels: Vec<String>,
    pub units: Vec<f64>,
    pub kinds: Vec<CoordinateKind>,
    pub anchor: Vec<f64>,
}

impl Chart {
    pub fn of(plan: &ExecutableModelPlan, real_scales: &BTreeMap<String, f64>) -> Result<Self> {
        let mut labels = plan.free_fixed_coordinate_labels();
        let mut natural = plan.free_fixed_coordinates();
        let mut units = Vec::new();
        let mut kinds = Vec::new();
        let ids = plan.free_fixed_parameter_ids();
        for (id, unit) in ids.iter().zip(fixed_chart_units(plan)) {
            units.push(match unit {
                ChartUnit::Scale { squared } => squared.sqrt(),
                ChartUnit::OwnEntry => *real_scales.get(&id.0).ok_or_else(|| {
                    MantraError::Validation(format!(
                        "{} is a free real-domain parameter, whose coordinate has no unit of its \
                         own: declare one in `real_scales`",
                        id.0
                    ))
                })?,
            });
            let logged = plan
                .model
                .parameters
                .iter()
                .any(|p| p.id == *id && p.domain == ParameterDomain::Positive);
            kinds.push(if logged {
                CoordinateKind::Log
            } else {
                CoordinateKind::Other
            });
        }
        if let Some(unused) = real_scales
            .keys()
            .find(|name| !ids.iter().any(|id| &id.0 == *name))
        {
            return Err(MantraError::Validation(format!(
                "`real_scales` names {unused}, which is not a free fixed effect"
            )));
        }
        let residual = plan.free_residual_log_coordinates();
        labels.extend(plan.free_residual_coordinate_labels());
        for coordinate in plan.chart_coordinates(&[mantra_model::ChartBlock::Residual]) {
            units.push(1.0);
            kinds.push(if coordinate.is_log() {
                CoordinateKind::Log
            } else {
                CoordinateKind::Other
            });
        }
        natural.extend(residual);
        if plan.omega_free_dimension() > 0 {
            natural.extend(plan.free_omega_chart_point()?.coordinates()?);
            let omega = plan.free_omega_matrix();
            let effects: Vec<String> = plan
                .omega_free_indices()
                .into_iter()
                .map(|i| plan.eta_ids[i].0.clone())
                .collect();
            for (a, b) in plan.omega_free_coordinate_entries() {
                if a == b {
                    labels.push(format!("log_L[{}]", effects[a]));
                    units.push(1.0);
                    kinds.push(CoordinateKind::Log);
                } else {
                    labels.push(format!("L[{},{}]", effects[a], effects[b]));
                    units.push(omega[a][a].sqrt());
                    kinds.push(CoordinateKind::Other);
                }
            }
        }
        if labels.is_empty() || natural.len() != labels.len() {
            return Err(MantraError::Validation(
                "the population law has no free coordinate to trace".into(),
            ));
        }
        let anchor = natural.iter().zip(&units).map(|(c, s)| c / s).collect();
        Ok(Self {
            labels,
            units,
            kinds,
            anchor,
        })
    }

    /// `plan` at the scaled coordinates `x`.
    pub fn plan_at(&self, plan: &ExecutableModelPlan, x: &[f64]) -> Result<ExecutableModelPlan> {
        let c: Vec<f64> = x.iter().zip(&self.units).map(|(x, s)| x * s).collect();
        let p = plan.free_fixed_parameter_ids().len();
        let r = plan.free_residual_indices().len();
        let mut moved = plan.with_free_fixed_coordinates(&c[..p])?;
        if r > 0 {
            moved = moved.with_free_residual_log_coordinates(&c[p..p + r])?;
        }
        if c.len() > p + r {
            moved = moved.with_free_omega_coordinates(&c[p + r..])?;
        }
        Ok(moved)
    }

    /// The standard deviation of a free random effect: the norm of its row of the factor.
    pub fn effect_sd(&self, x: &[f64], effect: &str) -> f64 {
        let row = format!("L[{effect},");
        let diagonal = format!("log_L[{effect}]");
        self.natural(x)
            .iter()
            .zip(&self.labels)
            .filter(|(_, label)| label.starts_with(&row) || **label == diagonal)
            .map(|(value, _)| value * value)
            .sum::<f64>()
            .sqrt()
    }

    /// Each coordinate's natural value: the exponential of a logged one, else the coordinate.
    pub fn natural(&self, x: &[f64]) -> Vec<f64> {
        (0..x.len())
            .map(|j| match self.kinds[j] {
                CoordinateKind::Log => math::exp(x[j] * self.units[j]),
                CoordinateKind::Other => x[j] * self.units[j],
            })
            .collect()
    }
}

pub(super) fn compile(
    package: &ModelPackage,
    held: Option<&HeldParameterRequest>,
) -> Result<ExecutableModelPlan> {
    let plan = package.compile()?;
    match held {
        Some(request) => plan.with_held_parameters(&resolve_held_parameters(
            &package.scientific_model,
            request,
        )?),
        None => Ok(plan),
    }
}

/// The declared templates of `events`, in the declaration's order.
pub(super) fn select(
    events: &SegmentedPopulation,
    subjects: impl Iterator<Item = impl AsRef<str>>,
) -> Result<SegmentedPopulation> {
    let mut selected = Vec::new();
    for name in subjects {
        let subject = events
            .subjects
            .iter()
            .find(|s| s.subject.0 == name.as_ref())
            .ok_or_else(|| {
                MantraError::Validation(format!(
                    "template {} is declared and the events do not hold it",
                    name.as_ref()
                ))
            })?;
        selected.push(subject.clone());
    }
    Ok(SegmentedPopulation {
        total_records: selected.iter().map(|s| s.events.len()).sum(),
        subjects: selected,
        declarations: events.declarations.clone(),
    })
}

/// The templates' laws of a plan. A template that cannot be evaluated is an error: a design's law
/// is never the law of the templates that happened to evaluate.
pub(super) fn laws(
    plan: &ExecutableModelPlan,
    templates: &SegmentedPopulation,
    policy: &RuntimePolicy,
) -> Result<Vec<FirstOrderWhitenedTangents>> {
    let policy = RuntimePolicy {
        capture_subject_failures: false,
        ..policy.clone()
    };
    let (laws, _) = first_order_whitened_tangents(plan, templates, &policy)?;
    if let Some(empty) = laws.iter().find(|law| law.keys.is_empty()) {
        return Err(MantraError::Validation(format!(
            "template {} has no observed record: it has no law to preserve",
            empty.subject.0
        )));
    }
    Ok(laws)
}

/// The rows of the weighted design over the scaled coordinates: `T' T` is the information.
pub(super) fn weighted_rows(
    laws: &[FirstOrderWhitenedTangents],
    weights: &[f64],
    units: &[f64],
) -> Vec<Vec<f64>> {
    laws.iter()
        .zip(weights)
        .flat_map(|(law, weight)| {
            let root = weight.sqrt();
            law.rows
                .iter()
                .map(move |row| row.iter().zip(units).map(|(t, s)| root * t * s).collect())
        })
        .collect()
}

/// `KL(N(m_0, V_0) || N(m_1, V_1))` from the two factors, with the pieces its gradient in the
/// second law reads: `e = L_1^-1 (m_0 - m_1)` and `B = I - L_1^-1 V_0 L_1^-T - e e'`.
pub(super) struct Divergence {
    pub value: f64,
    pub shift: Vec<f64>,
    pub excess: Vec<Vec<f64>>,
}

pub(super) fn divergence(
    from: &FirstOrderWhitenedTangents,
    to: &FirstOrderWhitenedTangents,
) -> Result<Divergence> {
    if from.keys != to.keys {
        return Err(MantraError::Validation(format!(
            "template {}: the two laws are not over the same records",
            from.subject.0
        )));
    }
    let n = from.mean.len();
    let forward = |b: &dyn Fn(usize) -> f64| -> Vec<f64> {
        let mut x = vec![0.0; n];
        for i in 0..n {
            let known: f64 = (0..i).map(|k| to.lower[i][k] * x[k]).sum();
            x[i] = (b(i) - known) / to.lower[i][i];
        }
        x
    };
    let shift = forward(&|i| from.mean[i] - to.mean[i]);
    // M = L_1^-1 L_0, lower triangular, by columns.
    let m: Vec<Vec<f64>> = (0..n).map(|c| forward(&|i| from.lower[i][c])).collect();
    let mut value = 0.0;
    for (c, column) in m.iter().enumerate() {
        // `(t - ln(1 + t)) / 2` at `t = M_cc^2 - 1`, so that equal laws are at zero exactly.
        let t = (column[c] - 1.0) * (column[c] + 1.0);
        value += 0.5 * (t - math::ln_1p(t));
        value += 0.5 * column.iter().skip(c + 1).map(|x| x * x).sum::<f64>();
    }
    value += 0.5 * shift.iter().map(|x| x * x).sum::<f64>();
    let excess = (0..n)
        .map(|i| {
            (0..n)
                .map(|j| {
                    let whitened: f64 = m.iter().map(|column| column[i] * column[j]).sum();
                    f64::from(u8::from(i == j)) - whitened - shift[i] * shift[j]
                })
                .collect()
        })
        .collect();
    Ok(Divergence {
        value,
        shift,
        excess,
    })
}

/// `sum_d a_d KL(from_d || to_d)`.
pub(super) fn design_divergence(
    from: &[FirstOrderWhitenedTangents],
    to: &[FirstOrderWhitenedTangents],
    weights: &[f64],
) -> Result<f64> {
    let mut total = 0.0;
    for ((from, to), weight) in from.iter().zip(to).zip(weights) {
        total += weight * divergence(from, to)?.value;
    }
    Ok(total)
}

pub(super) fn covariance_of(lower: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let n = lower.len();
    (0..n)
        .map(|i| {
            (0..n)
                .map(|j| (0..=i.min(j)).map(|k| lower[i][k] * lower[j][k]).sum())
                .collect()
        })
        .collect()
}

/// A template's first-order Gaussian law and its information over the scaled chart.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TemplateLaw {
    pub subject: String,
    pub mean: Vec<f64>,
    pub covariance: Vec<Vec<f64>>,
    pub coordinates: Vec<String>,
    /// `sum` over the template's whitened tangent rows, unweighted.
    pub information: Vec<Vec<f64>>,
}

/// The laws of `package` on the declared templates of `events`, for a check outside this crate.
pub fn population_laws(
    package: &ModelPackage,
    held: Option<&HeldParameterRequest>,
    real_scales: &BTreeMap<String, f64>,
    events: &SegmentedPopulation,
    templates: &[TemplateWeight],
    policy: &RuntimePolicy,
) -> Result<Vec<TemplateLaw>> {
    let plan = compile(package, held)?;
    let chart = Chart::of(&plan, real_scales)?;
    let selected = select(events, templates.iter().map(|t| &t.subject))?;
    Ok(laws(&plan, &selected, policy)?
        .iter()
        .map(|law| {
            let rows = weighted_rows(std::slice::from_ref(law), &[1.0], &chart.units);
            TemplateLaw {
                subject: law.subject.0.clone(),
                mean: law.mean.clone(),
                covariance: covariance_of(&law.lower),
                coordinates: chart.labels.clone(),
                information: gram(&rows, chart.units.len()),
            }
        })
        .collect())
}

pub(super) fn gram(rows: &[Vec<f64>], p: usize) -> Vec<Vec<f64>> {
    (0..p)
        .map(|a| {
            (0..p)
                .map(|b| rows.iter().map(|row| row[a] * row[b]).sum())
                .collect()
        })
        .collect()
}
