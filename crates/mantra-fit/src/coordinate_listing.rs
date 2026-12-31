//! What a fit of a model would step, before any fit (issue #507): every coordinate of the fit's
//! chart by the declared thing it moves, its scale, its start on both scales and its unit, and,
//! under a trust region's box or a population search's request, the limits that request resolves
//! to. Nothing is evaluated. A request is resolved by the fitter's own resolver, so what this
//! refuses a fit refuses, in the same words.

use mantra_engine::LatentStructure;
use mantra_model::chart_coordinate::{ChartCoordinate, CoordinateTarget};
use mantra_model::ExecutableModelPlan;
use mantra_types::{MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::fmt::Write as _;

use crate::chart_units::ChartUnit;
use crate::conventional_trust_region::{resolve_geometry, ConventionalTrustRegion};
use crate::global_search::structured::StructuredChart;
use crate::global_search::{GlobalSearchRequest, SearchChart, SearchSpace};

pub const MODEL_COORDINATES_SCHEMA: &str = "mantra.model-coordinates/v1alpha1";

/// The request whose limits a listing shows.
#[derive(Debug, Clone, Copy)]
pub enum LimitsOf<'a> {
    Nothing,
    TrustRegion(&'a ConventionalTrustRegion),
    Search(&'a GlobalSearchRequest),
}

/// The coordinates a fit of a model steps.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ModelCoordinates {
    pub schema_version: String,
    /// The model's latent structure, which decides the coordinates' order.
    pub latent_structure: String,
    /// Whose limits the rows carry: `none`, `conventional_trust_region` or `global_search`.
    pub limits_of: String,
    pub coordinates: Vec<CoordinateRow>,
    /// The population parameters no coordinate moves, each with why.
    pub not_estimated: Vec<NotEstimated>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CoordinateRow {
    /// The coordinate as a request names it.
    pub target: CoordinateTarget,
    /// The scale the fit steps it on, in words.
    pub scale: String,
    /// The start in the model's own units (a variance for a variance); absent where no natural
    /// number is a function of this coordinate alone, with why.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub natural_start: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub no_natural_value: Option<String>,
    pub chart_start: f64,
    /// The length of one unit of the coordinate; absent where it has none of its own and a request
    /// must declare a `scale`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit: Option<f64>,
    /// The sides the request declares. A coordinate it does not name has none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub limits: Option<CoordinateLimits>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CoordinateLimits {
    /// `[low, high]` on the chart; `null` where open.
    pub chart: [Option<f64>; 2],
    /// The same limits in the model's own units, low first; absent where the coordinate has no
    /// natural value of its own.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub natural: Option<[Option<f64>; 2]>,
    /// Whether the start is strictly between them.
    pub start_inside: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct NotEstimated {
    pub parameter: String,
    pub reason: String,
}

/// Lists the coordinates a fit of `plan` steps, with the limits of `request`. `plan` already holds
/// what the fit holds.
pub fn model_coordinates(
    plan: &ExecutableModelPlan,
    request: LimitsOf<'_>,
) -> Result<ModelCoordinates> {
    let structure = mantra_engine::latent_structure(plan, "mantra model coordinates")?;
    if structure == LatentStructure::SegmentedOccasion {
        return Err(MantraError::Unsupported(
            "a segmented occasion-level fit has no box and no population search (issue #293), so \
             it has no coordinates to name in one"
                .into(),
        ));
    }
    let chart = StructuredChart {
        structure,
        base: plan,
    };
    let coordinates = chart.chart_coordinates()?;
    let start = chart.coordinates()?;
    let mut units: Vec<Option<f64>> = chart
        .chart_units(plan)?
        .into_iter()
        .map(|unit| match unit {
            ChartUnit::Scale { squared } => Some(squared.sqrt()),
            ChartUnit::OwnEntry => None,
        })
        .collect();
    let mut sides = vec![None; coordinates.len()];
    let limits_of = match request {
        LimitsOf::Nothing => "none",
        LimitsOf::TrustRegion(request) => {
            let geometry = resolve_geometry(&chart, plan, request)?;
            for (index, unit) in geometry.unit.iter().enumerate() {
                units[index] = Some(*unit);
            }
            for (index, low, high) in geometry.bounded() {
                sides[index] = Some([low, high]);
            }
            "conventional_trust_region"
        }
        LimitsOf::Search(request) => {
            let space = SearchSpace::resolve(
                &chart,
                plan,
                request,
                crate::FitConfig::default().covariance_pivot_floor()?,
            )?;
            for (j, &index) in space.plan_index.iter().enumerate() {
                units[index] = Some(space.unit[j]);
                sides[index] = Some([space.low[j], space.high[j]]);
            }
            "global_search"
        }
    };
    let not_estimated = plan
        .model
        .parameters
        .iter()
        .filter(|parameter| {
            let target = CoordinateTarget::parameter(parameter.id.0.clone());
            !coordinates.iter().any(|c| c.is_named_by(&target))
        })
        .map(|parameter| NotEstimated {
            parameter: parameter.id.0.clone(),
            reason: plan
                .why_no_coordinate(&CoordinateTarget::parameter(parameter.id.0.clone()))
                .unwrap_or_else(|| "the fit does not step it".into()),
        })
        .collect();
    Ok(ModelCoordinates {
        schema_version: MODEL_COORDINATES_SCHEMA.into(),
        latent_structure: structure.name().into(),
        limits_of: limits_of.into(),
        coordinates: coordinates
            .iter()
            .enumerate()
            .map(|(index, coordinate)| CoordinateRow {
                target: coordinate.target.clone(),
                scale: coordinate.scale_name().into(),
                natural_start: coordinate.natural(start[index]),
                no_natural_value: coordinate.no_natural_value().map(Into::into),
                chart_start: start[index],
                unit: units[index],
                limits: sides[index].map(|sides| limits(coordinate, sides, start[index])),
            })
            .collect(),
        not_estimated,
    })
}

fn limits(coordinate: &ChartCoordinate, sides: [f64; 2], start: f64) -> CoordinateLimits {
    let natural = coordinate.no_natural_value().is_none().then(|| {
        let [low, high] =
            sides.map(|side| side.is_finite().then(|| coordinate.natural(side)).flatten());
        if coordinate.is_decreasing() {
            [high, low]
        } else {
            [low, high]
        }
    });
    CoordinateLimits {
        chart: sides.map(|side| side.is_finite().then_some(side)),
        natural,
        start_inside: sides[0] < start && start < sides[1],
    }
}

impl ModelCoordinates {
    /// The listing for a person.
    pub fn text(&self) -> String {
        let side = |value: Option<f64>| value.map_or_else(|| "open".to_string(), |v| v.to_string());
        let mut out = format!(
            "{} coordinates a fit steps ({} model)\n",
            self.coordinates.len(),
            self.latent_structure
        );
        for row in &self.coordinates {
            let _ = write!(out, "  {}: {}", row.target, row.scale);
            let _ = match row.natural_start {
                Some(natural) if natural == row.chart_start => {
                    write!(out, ", starts at {natural}")
                }
                Some(natural) => write!(
                    out,
                    ", starts at {natural} ({} on that scale)",
                    row.chart_start
                ),
                None => write!(out, ", starts at {} on that scale", row.chart_start),
            };
            if row.unit.is_none() {
                out.push_str("; has no unit of its own: a request must declare its `scale`");
            }
            if let Some(limits) = &row.limits {
                let [low, high] = limits.chart;
                if let Some([natural_low, natural_high]) = limits.natural {
                    let _ = write!(
                        out,
                        "; limits [{}, {}]",
                        side(natural_low),
                        side(natural_high)
                    );
                }
                let _ = write!(
                    out,
                    "; limits on that scale [{}, {}]",
                    side(low),
                    side(high)
                );
                if !limits.start_inside {
                    out.push_str("; the start is not strictly inside them");
                }
            }
            out.push('\n');
        }
        for row in &self.not_estimated {
            let _ = writeln!(out, "  not estimated: {}: {}", row.parameter, row.reason);
        }
        out
    }
}
