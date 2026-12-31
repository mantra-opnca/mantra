//! A declared box of chart coordinates resolved against a model's chart: the one resolver of a
//! `CoordinateBox`'s target, range and unit, shared by a population search (issue #306) and the
//! conventional trust region's box (issue #413).
//!
//! A coordinate is named by the declared thing it moves (`mantra_model::chart_coordinate`, issue
//! #507), and its range states the scale it is on. Its unit is its chart unit (issue #278): one
//! for a logged, logit or log-Cholesky diagonal coordinate, the row effect's prior standard
//! deviation for a strict-lower log-Cholesky entry, and for a `real`-domain fixed effect on the
//! identity chart, which has no unit of its own, the scale the request declares.

use mantra_model::chart_coordinate::{find_coordinate, ChartCoordinate, CoordinateTarget};
use mantra_model::ExecutableModelPlan;
use mantra_types::{MantraError, Result};

use crate::chart_units::ChartUnit;
use crate::global_search::CoordinateBox;

/// Who resolves a box, for its refusals: the prefix of every message (`global search`) and what a
/// coordinate's declared scale is for (`searched`).
#[derive(Debug, Clone, Copy)]
pub(crate) struct BoxContext<'a> {
    pub(crate) prefix: &'a str,
    pub(crate) verb: &'a str,
}

/// The model's chart, as a box is resolved against it: every coordinate, its value at the start
/// and its chart unit, in one order.
pub(crate) struct ChartCoordinates<'a> {
    pub(crate) plan: &'a ExecutableModelPlan,
    pub(crate) coordinates: &'a [ChartCoordinate],
    pub(crate) start: &'a [f64],
    pub(crate) units: &'a [ChartUnit],
}

/// One declared coordinate resolved: where it sits in the chart, its sides (infinite where open)
/// and its unit.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct ResolvedCoordinate {
    pub(crate) index: usize,
    pub(crate) low: f64,
    pub(crate) high: f64,
    pub(crate) unit: f64,
    pub(crate) start: f64,
}

/// The index of `target` in the chart, or a refusal naming the chart's coordinates, or why a
/// declared parameter or effect has none.
pub(crate) fn coordinate_index(
    context: BoxContext<'_>,
    chart: &ChartCoordinates<'_>,
    target: &CoordinateTarget,
) -> Result<usize> {
    find_coordinate(context.prefix, chart.coordinates, Some(chart.plan), target)
}

/// The length of one unit of the coordinate at `index`: its chart unit, or the scale declared for
/// a coordinate with none. A declared scale on a coordinate that has a unit is refused, as is a
/// coordinate with neither.
pub(crate) fn coordinate_unit(
    context: BoxContext<'_>,
    chart: &ChartCoordinates<'_>,
    index: usize,
    scale: Option<f64>,
) -> Result<f64> {
    let name = &chart.coordinates[index].target;
    match (chart.units[index], scale) {
        (ChartUnit::OwnEntry, Some(scale)) => Ok(scale),
        (ChartUnit::OwnEntry, None) => Err(MantraError::Validation(format!(
            "{}: unitless_real_coordinate: {name} is a real-domain fixed effect on the identity \
             chart and has no unit of its own; declare the scale it is {} in",
            context.prefix, context.verb
        ))),
        (ChartUnit::Scale { .. }, Some(_)) => Err(MantraError::Validation(format!(
            "{}: {name} has a chart unit of its own; a scale is declared only for a real-domain \
             fixed effect",
            context.prefix
        ))),
        (ChartUnit::Scale { squared }, None) => {
            if !(squared.is_finite() && squared > 0.0) {
                return Err(MantraError::Validation(format!(
                    "{}: the chart unit of {name} is not a positive number at the package's \
                     start ({squared})",
                    context.prefix
                )));
            }
            Ok(squared.sqrt())
        }
    }
}

/// Resolves one declared coordinate box against the chart.
pub(crate) fn resolve_coordinate(
    context: BoxContext<'_>,
    chart: &ChartCoordinates<'_>,
    coordinate: &CoordinateBox,
) -> Result<ResolvedCoordinate> {
    let index = coordinate_index(context, chart, &coordinate.target)?;
    let start = chart.start[index];
    let [low, high] = coordinate
        .range
        .sides(&chart.coordinates[index], start)
        .map_err(|error| match error {
            MantraError::Validation(text) => {
                MantraError::Validation(format!("{}: {text}", context.prefix))
            }
            other => other,
        })?;
    Ok(ResolvedCoordinate {
        index,
        low: low.unwrap_or(f64::NEG_INFINITY),
        high: high.unwrap_or(f64::INFINITY),
        unit: coordinate_unit(context, chart, index, coordinate.scale)?,
        start,
    })
}
