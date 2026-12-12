//! The searched coordinates (issue #306): which chart coordinates of the model are searched, their
//! boxes, the unit each is searched in, and the package's values of the rest.
//!
//! A point of the search is the vector of searched coordinates in the request's order, in chart
//! coordinates. Distances and steps are in chart units: a coordinate is divided by its unit (one
//! for a logged, logit or log-Cholesky diagonal coordinate, the row effect's prior standard
//! deviation at the package's start for a strict-lower log-Cholesky entry, and the declared scale
//! for a `real`-domain fixed effect), so the search does not depend on how a coefficient is
//! written (issue #278).

use mantra_model::ExecutableModelPlan;
use mantra_types::{MantraError, Result};

use crate::chart_units::ChartUnit;
use crate::geometric_uncertainty::PopulationMetricField;

/// The chart a search's coordinates are read in (issue #314): every coordinate's label and the
/// package's value of it, in one order, the plan at a point of that order, and each coordinate's
/// chart unit. A single-level plan's is its population metric field's; an occasion- or
/// group-level plan's is its closure's theta order (`structured::StructuredChart`).
/// The chart a search's coordinates are resolved against: a population model's (the marginal
/// field) or another objective's own (a QSP residual cost, issue #329).
pub trait SearchChart {
    fn parameter_names(&self) -> Result<Vec<String>>;
    fn coordinates(&self) -> Result<Vec<f64>>;
    fn apply_coordinates(&self, coordinates: &[f64]) -> Result<ExecutableModelPlan>;
    /// The chart unit of every coordinate at `plan`, in this chart's order.
    fn chart_units(&self, plan: &ExecutableModelPlan) -> Result<Vec<ChartUnit>>;
}

impl SearchChart for PopulationMetricField<'_> {
    fn parameter_names(&self) -> Result<Vec<String>> {
        PopulationMetricField::parameter_names(self)
    }
    fn coordinates(&self) -> Result<Vec<f64>> {
        PopulationMetricField::coordinates(self)
    }
    fn apply_coordinates(&self, coordinates: &[f64]) -> Result<ExecutableModelPlan> {
        PopulationMetricField::apply_coordinates(self, coordinates)
    }
    fn chart_units(&self, plan: &ExecutableModelPlan) -> Result<Vec<ChartUnit>> {
        crate::chart_units::laplace_closure_chart_units(plan)
    }
}

use super::request::{CoordinateRange, GlobalSearchRequest, SeedPoint};

/// The resolved search space.
#[derive(Debug, Clone, PartialEq)]
pub struct SearchSpace {
    /// Searched labels, in the request's order.
    pub labels: Vec<String>,
    /// Where each searched coordinate sits in the model's full coordinate vector.
    pub plan_index: Vec<usize>,
    pub low: Vec<f64>,
    pub high: Vec<f64>,
    /// The length of one chart unit of each searched coordinate.
    pub unit: Vec<f64>,
    /// The package's value of each searched coordinate.
    pub start: Vec<f64>,
    /// The package's full coordinate vector, every held coordinate included.
    pub full_start: Vec<f64>,
    /// The labels of the model's coordinates that are held.
    pub held: Vec<String>,
    /// The full labels, in the model's order.
    pub full_labels: Vec<String>,
}

impl SearchSpace {
    /// A space with no model behind it (analytic surfaces).
    pub fn analytic(labels: Vec<String>, low: Vec<f64>, high: Vec<f64>, start: Vec<f64>) -> Self {
        let n = labels.len();
        Self {
            plan_index: (0..n).collect(),
            unit: vec![1.0; n],
            full_start: start.clone(),
            held: Vec::new(),
            full_labels: labels.clone(),
            labels,
            low,
            high,
            start,
        }
    }

    pub fn dimension(&self) -> usize {
        self.labels.len()
    }

    pub fn width(&self, j: usize) -> f64 {
        self.high[j] - self.low[j]
    }

    pub fn contains(&self, point: &[f64]) -> bool {
        point
            .iter()
            .enumerate()
            .all(|(j, &x)| x >= self.low[j] && x <= self.high[j])
    }

    /// The Euclidean distance between two points in chart units.
    pub fn distance(&self, a: &[f64], b: &[f64]) -> f64 {
        a.iter()
            .zip(b)
            .zip(&self.unit)
            .map(|((x, y), u)| ((x - y) / u).powi(2))
            .sum::<f64>()
            .sqrt()
    }

    /// The model's full coordinate vector at a point of the search.
    pub fn full(&self, point: &[f64]) -> Vec<f64> {
        let mut full = self.full_start.clone();
        for (j, &index) in self.plan_index.iter().enumerate() {
            full[index] = point[j];
        }
        full
    }

    /// A seed's point, every searched coordinate named once and inside the box; refused by name
    /// otherwise, never clipped.
    pub fn seed_point(&self, seed: &SeedPoint) -> Result<Vec<f64>> {
        let name = seed.provenance.label();
        let mut point = vec![f64::NAN; self.dimension()];
        for value in &seed.values {
            let Some(j) = self.labels.iter().position(|label| *label == value.label) else {
                return Err(MantraError::Validation(format!(
                    "global search: the seed {name} names {}, which is not a searched \
                     coordinate (searched: {})",
                    value.label,
                    self.labels.join(", ")
                )));
            };
            if !point[j].is_nan() {
                return Err(MantraError::Validation(format!(
                    "global search: the seed {name} names {} twice",
                    value.label
                )));
            }
            if !value.value.is_finite() {
                return Err(MantraError::Validation(format!(
                    "global search: the seed {name} has a value of {} that is not finite",
                    value.label
                )));
            }
            if value.value < self.low[j] || value.value > self.high[j] {
                return Err(MantraError::Validation(format!(
                    "global search: seed_outside_box: the seed {name} puts {} at {}, outside its \
                     box [{}, {}]; a seed is never clipped",
                    value.label, value.value, self.low[j], self.high[j]
                )));
            }
            point[j] = value.value;
        }
        if let Some(j) = point.iter().position(|x| x.is_nan()) {
            return Err(MantraError::Validation(format!(
                "global search: the seed {name} gives no value of {}",
                self.labels[j]
            )));
        }
        Ok(point)
    }

    /// Resolves the request's coordinates against the model behind `field`, and refuses a box no
    /// admissible covariance factor lies in.
    pub fn resolve(
        field: &dyn SearchChart,
        plan: &ExecutableModelPlan,
        request: &GlobalSearchRequest,
        covariance_pivot_floor: f64,
    ) -> Result<Self> {
        let full_labels = field.parameter_names()?;
        let full_start = field.coordinates()?;
        let units = field.chart_units(plan)?;
        if units.len() != full_labels.len() || full_start.len() != full_labels.len() {
            return Err(MantraError::Validation(format!(
                "global search: the model's coordinates ({}), values ({}) and chart units ({}) \
                 do not line up",
                full_labels.len(),
                full_start.len(),
                units.len()
            )));
        }
        let mut space = Self {
            labels: Vec::new(),
            plan_index: Vec::new(),
            low: Vec::new(),
            high: Vec::new(),
            unit: Vec::new(),
            start: Vec::new(),
            full_start: full_start.clone(),
            held: Vec::new(),
            full_labels: full_labels.clone(),
        };
        for coordinate in &request.coordinates {
            let Some(index) = full_labels
                .iter()
                .position(|label| *label == coordinate.label)
            else {
                // A parameter relation's dependent (issue #98) is no coordinate; its relation's
                // source and auxiliary are.
                let dependent = plan.model.parameters.iter().find(|p| {
                    plan.is_relation_dependent(&p.id)
                        && p.domain.coordinate_label(&p.id.0) == coordinate.label
                });
                let hint = dependent
                    .and_then(|p| plan.relation_of(&p.id))
                    .map(|relation| {
                        format!(
                            "; {} is the dependent of parameter relation {}, so search its \
                             source or auxiliary",
                            coordinate.label, relation.id.0
                        )
                    })
                    .unwrap_or_default();
                return Err(MantraError::Validation(format!(
                    "global search: the model has no coordinate {} (it has: {}){hint}",
                    coordinate.label,
                    full_labels.join(", ")
                )));
            };
            let start = full_start[index];
            let [low, high] = match coordinate.range {
                CoordinateRange::Absolute(side) => side,
                CoordinateRange::Offset([low, high]) => [start + low, start + high],
            };
            let unit = match (units[index], coordinate.scale) {
                (ChartUnit::OwnEntry, Some(scale)) => scale,
                (ChartUnit::OwnEntry, None) => {
                    return Err(MantraError::Validation(format!(
                        "global search: unitless_real_coordinate: {} is a real-domain fixed \
                         effect on the identity chart and has no unit of its own; declare the \
                         scale it is searched in",
                        coordinate.label
                    )))
                }
                (ChartUnit::Scale { .. }, Some(_)) => {
                    return Err(MantraError::Validation(format!(
                        "global search: {} has a chart unit of its own; a scale is declared only \
                         for a real-domain fixed effect",
                        coordinate.label
                    )))
                }
                (ChartUnit::Scale { squared }, None) => {
                    if !(squared.is_finite() && squared > 0.0) {
                        return Err(MantraError::Validation(format!(
                            "global search: the chart unit of {} is not a positive number at \
                             the package's start ({squared})",
                            coordinate.label
                        )));
                    }
                    squared.sqrt()
                }
            };
            space.labels.push(coordinate.label.clone());
            space.plan_index.push(index);
            space.low.push(low);
            space.high.push(high);
            space.unit.push(unit);
            space.start.push(start);
        }
        space.held = full_labels
            .iter()
            .enumerate()
            .filter(|(index, _)| !space.plan_index.contains(index))
            .map(|(_, label)| label.clone())
            .collect();
        space.require_admissible_covariance(field, covariance_pivot_floor)?;
        Ok(space)
    }

    /// Refuses a box in which no point has a prior covariance above the pivot floor. A row's
    /// relative pivot `L_ii^2 / sum_j L_ij^2` grows with its logged diagonal and shrinks with the
    /// magnitude of each strict-lower entry, and depends on that row alone, so the point with every
    /// searched diagonal at the top of its box and every searched strict-lower entry at the value
    /// of its box nearest zero is the best case of every row at once: the box is admissible exactly
    /// when that point is.
    fn require_admissible_covariance(&self, field: &dyn SearchChart, floor: f64) -> Result<()> {
        let mut best = self.start.clone();
        let mut touches_covariance = false;
        for (j, label) in self.labels.iter().enumerate() {
            // Every covariance factor's log-Cholesky coordinates: Omega's, and on a structured
            // plan Pi's, Rho's and each group tier's (issue #314).
            let Some(cell) = covariance_cell(label) else {
                continue;
            };
            touches_covariance = true;
            let mut parts = cell.split('_');
            let (a, b) = (parts.next(), parts.next());
            best[j] = if a.is_some() && a == b {
                self.high[j]
            } else {
                0.0_f64.clamp(self.low[j], self.high[j])
            };
        }
        if !touches_covariance {
            return Ok(());
        }
        let plan = field.apply_coordinates(&self.full(&best))?;
        if let Some(refusal) = crate::chart::covariance_pivot_refusal(&plan, floor)? {
            return Err(MantraError::Validation(format!(
                "global search: covariance_box_inadmissible: no point of the box has a prior \
                 covariance above the pivot floor; at the box's best case {refusal}"
            )));
        }
        Ok(())
    }
}

/// The `a_b` cell of a log-Cholesky covariance coordinate's label, or `None` for any other
/// coordinate.
fn covariance_cell(label: &str) -> Option<&str> {
    for prefix in [
        "omega_log_cholesky_",
        "pi_log_cholesky_",
        "rho_log_cholesky_",
        "sigma_group_log_cholesky_",
    ] {
        if let Some(cell) = label.strip_prefix(prefix) {
            return Some(cell);
        }
    }
    // A group chain's tiers: `sigma_tier{k}_log_cholesky_a_b`.
    let rest = label.strip_prefix("sigma_tier")?;
    let (tier, cell) = rest.split_once("_log_cholesky_")?;
    tier.parse::<usize>().ok().map(|_| cell)
}
