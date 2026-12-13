//! A declared box of chart coordinates resolved against a model's chart: the one resolver of a
//! `CoordinateBox`'s label, range and unit, shared by a population search (issue #306) and the
//! conventional trust region's box (issue #413).
//!
//! A coordinate is named by its chart label as `mantra explore` names it. Its unit is its chart
//! unit (issue #278): one for a logged, logit or log-Cholesky diagonal coordinate, the row effect's
//! prior standard deviation for a strict-lower log-Cholesky entry, and for a `real`-domain fixed
//! effect on the identity chart, which has no unit of its own, the scale the request declares.

use mantra_model::ExecutableModelPlan;
use mantra_types::{MantraError, Result};

use crate::chart_units::ChartUnit;
use crate::global_search::{CoordinateBox, CoordinateRange};

/// Who resolves a box, for its refusals: the prefix of every message (`global search`) and what a
/// coordinate's declared scale is for (`searched`).
#[derive(Debug, Clone, Copy)]
pub(crate) struct BoxContext<'a> {
    pub(crate) prefix: &'a str,
    pub(crate) verb: &'a str,
}

/// The model's chart, as a box is resolved against it: every coordinate's label, its value at the
/// start and its chart unit, in one order.
pub(crate) struct ChartCoordinates<'a> {
    pub(crate) plan: &'a ExecutableModelPlan,
    pub(crate) labels: &'a [String],
    pub(crate) start: &'a [f64],
    pub(crate) units: &'a [ChartUnit],
}

/// One declared coordinate resolved: where it sits in the chart, its sides and its unit.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct ResolvedCoordinate {
    pub(crate) index: usize,
    pub(crate) low: f64,
    pub(crate) high: f64,
    pub(crate) unit: f64,
    pub(crate) start: f64,
}

/// The index of `label` in the chart, or a refusal naming the chart's coordinates (and, for a
/// parameter relation's dependent, which is no coordinate, its relation's).
pub(crate) fn coordinate_index(
    context: BoxContext<'_>,
    chart: &ChartCoordinates<'_>,
    label: &str,
) -> Result<usize> {
    if let Some(index) = chart.labels.iter().position(|known| known == label) {
        return Ok(index);
    }
    // A parameter relation's dependent (issue #98) is no coordinate; its relation's source and
    // auxiliary are.
    let plan = chart.plan;
    let dependent =
        plan.model.parameters.iter().find(|p| {
            plan.is_relation_dependent(&p.id) && p.domain.coordinate_label(&p.id.0) == label
        });
    let hint = dependent
        .and_then(|p| plan.relation_of(&p.id))
        .map(|relation| {
            format!(
                "; {label} is the dependent of parameter relation {}, so search its source or \
                 auxiliary",
                relation.id.0
            )
        })
        .unwrap_or_default();
    Err(MantraError::Validation(format!(
        "{}: the model has no coordinate {label} (it has: {}){hint}",
        context.prefix,
        chart.labels.join(", ")
    )))
}

/// The length of one unit of the coordinate at `index`: its chart unit, or the scale declared for
/// a coordinate with none. A declared scale on a coordinate that has a unit is refused, as is a
/// coordinate with neither.
pub(crate) fn coordinate_unit(
    context: BoxContext<'_>,
    chart: &ChartCoordinates<'_>,
    index: usize,
    label: &str,
    scale: Option<f64>,
) -> Result<f64> {
    match (chart.units[index], scale) {
        (ChartUnit::OwnEntry, Some(scale)) => Ok(scale),
        (ChartUnit::OwnEntry, None) => Err(MantraError::Validation(format!(
            "{}: unitless_real_coordinate: {label} is a real-domain fixed effect on the identity \
             chart and has no unit of its own; declare the scale it is {} in",
            context.prefix, context.verb
        ))),
        (ChartUnit::Scale { .. }, Some(_)) => Err(MantraError::Validation(format!(
            "{}: {label} has a chart unit of its own; a scale is declared only for a real-domain \
             fixed effect",
            context.prefix
        ))),
        (ChartUnit::Scale { squared }, None) => {
            if !(squared.is_finite() && squared > 0.0) {
                return Err(MantraError::Validation(format!(
                    "{}: the chart unit of {label} is not a positive number at the package's \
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
    let index = coordinate_index(context, chart, &coordinate.label)?;
    let start = chart.start[index];
    let [low, high] = match coordinate.range {
        CoordinateRange::Absolute(side) => side,
        CoordinateRange::Offset([low, high]) => [start + low, start + high],
    };
    let unit = coordinate_unit(context, chart, index, &coordinate.label, coordinate.scale)?;
    Ok(ResolvedCoordinate {
        index,
        low,
        high,
        unit,
        start,
    })
}
