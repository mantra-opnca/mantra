//! The searched coordinates (issue #306): which chart coordinates of the model are searched, their
//! boxes, the unit each is searched in, and the package's values of the rest.
//!
//! A point of the search is the vector of searched coordinates in the request's order, in chart
//! coordinates. Distances and steps are in chart units: a coordinate is divided by its unit (one
//! for a logged, logit or log-Cholesky diagonal coordinate, the row effect's prior standard
//! deviation at the package's start for a strict-lower log-Cholesky entry, and the declared scale
//! for a `real`-domain fixed effect), so the search does not depend on how a coefficient is
//! written (issue #278).

use mantra_model::chart_coordinate::{
    find_coordinate, labels_of, ChartCoordinate, ChartLaw, CoordinateTarget,
};
use mantra_model::{ExecutableModelPlan, ParameterDomain};
use mantra_types::{MantraError, Result};

use crate::chart_units::ChartUnit;
use crate::geometric_uncertainty::PopulationMetricField;

/// The chart a search's coordinates are read in (issue #314): every coordinate and the package's
/// value of it, in one order, the plan at a point of that order, and each coordinate's
/// chart unit. A single-level plan's is its population metric field's; an occasion- or
/// group-level plan's is its closure's theta order (`structured::StructuredChart`).
/// The chart a search's coordinates are resolved against: a population model's (the marginal
/// field) or another objective's own (a QSP residual cost, issue #329).
pub trait SearchChart {
    /// Every coordinate by what it moves, in the chart's order.
    fn chart_coordinates(&self) -> Result<Vec<ChartCoordinate>>;
    fn coordinates(&self) -> Result<Vec<f64>>;
    fn apply_coordinates(&self, coordinates: &[f64]) -> Result<ExecutableModelPlan>;
    /// The chart unit of every coordinate at `plan`, in this chart's order.
    fn chart_units(&self, plan: &ExecutableModelPlan) -> Result<Vec<ChartUnit>>;
}

impl SearchChart for PopulationMetricField<'_> {
    fn chart_coordinates(&self) -> Result<Vec<ChartCoordinate>> {
        Ok(PopulationMetricField::chart_coordinates(self))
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

use super::request::{GlobalSearchRequest, SeedPoint};

/// The resolved search space.
#[derive(Debug, Clone, PartialEq)]
pub struct SearchSpace {
    /// The searched coordinates, in the request's order.
    pub coordinates: Vec<ChartCoordinate>,
    /// Their labels, for reports.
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
            coordinates: labels
                .iter()
                .map(|label| ChartCoordinate {
                    target: CoordinateTarget::parameter(label.clone()),
                    law: ChartLaw::Domain(ParameterDomain::Real),
                    label: label.clone(),
                })
                .collect(),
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
            let j = find_coordinate(
                &format!("global search: the seed {name}, among the searched coordinates"),
                &self.coordinates,
                None,
                &value.target,
            )?;
            let at = value.value.resolve(&self.coordinates[j]).map_err(|error| {
                MantraError::Validation(format!("global search: the seed {name}: {error}"))
            })?;
            if !point[j].is_nan() {
                return Err(MantraError::Validation(format!(
                    "global search: the seed {name} names {} twice",
                    value.target
                )));
            }
            if at < self.low[j] || at > self.high[j] {
                return Err(MantraError::Validation(format!(
                    "global search: seed_outside_box: the seed {name} puts {} at {}, outside its \
                     box [{}, {}] ({}); a seed is never clipped",
                    value.target,
                    at,
                    self.low[j],
                    self.high[j],
                    self.coordinates[j].scale_name()
                )));
            }
            point[j] = at;
        }
        if let Some(j) = point.iter().position(|x| x.is_nan()) {
            return Err(MantraError::Validation(format!(
                "global search: the seed {name} gives no value of {}",
                self.coordinates[j].target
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
        let full = field.chart_coordinates()?;
        let full_labels = labels_of(&full);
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
            coordinates: Vec::new(),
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
        let context = crate::chart_box::BoxContext {
            prefix: "global search",
            verb: "searched",
        };
        let chart = crate::chart_box::ChartCoordinates {
            plan,
            coordinates: &full,
            start: &full_start,
            units: &units,
        };
        for coordinate in &request.coordinates {
            let crate::chart_box::ResolvedCoordinate {
                index,
                low,
                high,
                unit,
                start,
            } = crate::chart_box::resolve_coordinate(context, &chart, coordinate)?;
            // The request checks this of its own sides; two names of one coordinate it cannot.
            if space.plan_index.contains(&index) {
                return Err(MantraError::Validation(format!(
                    "global search: coordinate {} is named twice",
                    full[index].target
                )));
            }
            space.labels.push(full_labels[index].clone());
            space.coordinates.push(full[index].clone());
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
        for (j, coordinate) in self.coordinates.iter().enumerate() {
            // Every covariance factor's log-Cholesky coordinates: Omega's, and on a structured
            // plan Pi's, Rho's and each group tier's (issue #314).
            best[j] = match coordinate.law {
                ChartLaw::LogStandardDeviation | ChartLaw::LogFactorDiagonal => self.high[j],
                ChartLaw::FactorEntry => 0.0_f64.clamp(self.low[j], self.high[j]),
                ChartLaw::Domain(_) | ChartLaw::LogGap | ChartLaw::LogWeightRatio => continue,
            };
            touches_covariance = true;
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
