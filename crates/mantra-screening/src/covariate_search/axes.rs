//! The locations a covariate group may move: an individual parameter's population location on
//! the chart its random effect enters. A bank names its axes; an exact backend takes every one
//! the plan proves (issue #365).

use mantra_model::mu_reference::MuChart;
use mantra_model::{ExecutableModelPlan, SemanticId};
use mantra_types::{MantraError, Result};

use super::dictionary::LocationAxis;

/// One proved location: the population parameter, the individual parameter whose location it
/// is, that parameter's random effect (none for a fixed location) and the chart.
#[derive(Debug, Clone, PartialEq)]
pub struct LocatedAxis {
    pub population: String,
    pub individual_parameter: String,
    pub effect: Option<String>,
    pub chart: MuChart,
}

impl LocatedAxis {
    /// The chart's kind (`identity`, `log`, ...).
    pub fn chart_name(&self) -> String {
        serde_json::to_value(self.chart)
            .ok()
            .and_then(|value| {
                value
                    .get("kind")
                    .and_then(|k| k.as_str())
                    .map(str::to_owned)
            })
            .unwrap_or_default()
    }

    /// The dictionary's view of the axis, its coordinate labelled `coordinate`.
    pub fn location_axis(&self, coordinate: String) -> LocationAxis {
        LocationAxis {
            individual_parameter: self.individual_parameter.clone(),
            coordinate,
            chart: self.chart_name(),
        }
    }
}

fn fixed_axis(plan: &ExecutableModelPlan, axis: Option<&str>) -> Vec<LocatedAxis> {
    plan.model
        .individual_parameters
        .iter()
        .filter_map(|individual| {
            mantra_model::mu_reference::fixed_location(
                &plan.model,
                &individual.id,
                &Default::default(),
            )
            .ok()
            .filter(|location| axis.is_none_or(|axis| location.population.0 == axis))
            .map(|location| LocatedAxis {
                population: location.population.0,
                individual_parameter: location.parameter.0,
                effect: None,
                chart: location.chart,
            })
        })
        .collect()
}

/// What the population parameter `axis` locates: a mu-referenced individual parameter
/// (`g(theta) + eta`), or one with no random effect that is `theta` on its chart (`theta`,
/// `theta * F`, `theta + F`). Refused by name otherwise, and where `axis` is in a parameter
/// relation.
pub fn locate_axis(plan: &ExecutableModelPlan, axis: &str) -> Result<LocatedAxis> {
    let located = plan
        .mu_reference
        .referenced
        .iter()
        .find(|reference| reference.population.0 == *axis)
        .map(|reference| LocatedAxis {
            population: axis.to_string(),
            individual_parameter: reference.parameter.0.clone(),
            effect: Some(reference.effect.0.clone()),
            chart: reference.chart,
        })
        .or_else(|| fixed_axis(plan, Some(axis)).into_iter().next());
    let Some(located) = located else {
        let why = plan
            .mu_reference
            .not_referenced
            .iter()
            .map(|not| format!("{} ({:?})", not.parameter.0, not.reason))
            .collect::<Vec<_>>()
            .join(", ");
        return Err(MantraError::Validation(format!(
            "axis_not_population_location: `{axis}` is not proved the population location \
             of an individual parameter (mu-referenced, or a parameter with no random effect \
             that is `theta`, `theta * F` or `theta + F`); parameters not mu-referenced: [{why}]"
        )));
    };
    if plan.relation_of(&SemanticId(axis.to_string())).is_some() {
        return Err(MantraError::Validation(format!(
            "axis_in_relation: `{axis}` is in a parameter relation (issue #98)"
        )));
    }
    Ok(located)
}

/// Every location the plan proves, the mu-referenced ones first (in the analysis' order), then
/// the fixed ones; a parameter in a relation is left out.
pub fn located_axes(plan: &ExecutableModelPlan) -> Vec<LocatedAxis> {
    plan.mu_reference
        .referenced
        .iter()
        .map(|reference| LocatedAxis {
            population: reference.population.0.clone(),
            individual_parameter: reference.parameter.0.clone(),
            effect: Some(reference.effect.0.clone()),
            chart: reference.chart,
        })
        .chain(fixed_axis(plan, None))
        .filter(|axis| {
            plan.relation_of(&SemanticId(axis.population.clone()))
                .is_none()
        })
        .collect()
}
