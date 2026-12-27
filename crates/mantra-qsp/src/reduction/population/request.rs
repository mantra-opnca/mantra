//! What a population reduction declares. No number has a default, and no schema identifier is
//! published: these are the types of a library call, written as JSON only by the study that runs
//! them (`docs/nlme-model-reduction.md`, "What it is not").

use std::collections::BTreeMap;

use mantra_model::held::HeldParameterRequest;
use mantra_types::{MantraError, Result};
use serde::{Deserialize, Serialize};

use crate::reduction::limit::{Approach, Substitution};
use crate::reduction::request::TraceSettings;
use crate::reduction::trace::BranchSign;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PopulationReductionRequest {
    /// Population parameters held at the package's values: no coordinates of the law.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub held: Option<HeldParameterRequest>,
    /// The discovery templates: subjects of the discovery events, each with its design weight.
    pub discovery: Vec<TemplateWeight>,
    /// The chart unit of each free `real`-domain fixed effect, which has none of its own.
    #[serde(default)]
    pub real_scales: BTreeMap<String, f64>,
    /// The tracing budget and boundary rule, #445's. The plateau tolerance and every displacement
    /// are `sqrt(2 KL)` between weighted laws.
    pub trace: TraceSettings,
    pub field: FieldSettings,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub comparator: Option<ComparatorSettings>,
    pub projection: ProjectionSettings,
    /// The largest `sqrt(2 KL)` of the approach sequence's last point.
    pub approach_tolerance: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TemplateWeight {
    pub subject: String,
    pub weight: f64,
}

/// The metric field's derivatives and the limits of its chart.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FieldSettings {
    /// The central stencil's step, in chart units; half of it is taken too.
    pub stencil_step: f64,
    /// The acceleration's stencil error in the metric norm, at most this times
    /// `max(1, |a|)` in the same norm.
    pub stencil_tolerance: f64,
    /// The random effects' smallest pivot fraction (`L_ii^2 / Omega_ii`) a path may reach.
    pub covariance_pivot_floor: f64,
    pub max_speed_drift: f64,
    /// A boundary needs a logged coordinate that moved this far from the anchor, monotonically
    /// over the rule's window.
    pub minimum_movement: f64,
}

/// `PriorMomentGaussianContinuous` at the anchor, a separately named law.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ComparatorSettings {
    /// 3 or 5 (`PriorMomentRule`).
    pub points_per_dimension: u8,
    /// A direction null under the first-order law is a false null where the comparator's
    /// singular value along it is at least this.
    pub false_null_above: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProjectionSettings {
    pub max_iterations: usize,
    /// On the metric norm of the divergence's gradient.
    pub gradient_tolerance: f64,
}

/// A limit read from a branch, as the caller declares it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PopulationLimit {
    /// The branch the limit interprets; absent for a declared control that claims no boundary.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub branch: Option<BranchSign>,
    pub description: String,
    #[serde(default)]
    pub assumptions: Vec<String>,
    #[serde(default)]
    pub substitutions: Vec<Substitution>,
    /// Random effects removed by marginalization.
    #[serde(default)]
    pub dropped_effects: Vec<String>,
    /// Random effects that follow another one exactly.
    #[serde(default)]
    pub merged_effects: Vec<EffectMerge>,
    /// The parent moved toward the limit. An entry may name a random effect the limit removes
    /// (vanishing only): what is scaled is then a dropped effect's standard deviation, and a
    /// merged one's standard deviation given the effect it follows.
    pub approach: Approach,
}

/// The limit of a correlated pair whose second effect has no variance left given the first:
/// `effect = loading * into`, `loading = Cov(effect, into) / Var(into)`. The pair's covariance
/// `(L_11, L_21, L_22)` becomes the retained variance and the loading, a free real parameter.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EffectMerge {
    pub effect: String,
    /// The first effect of the same two-effect block.
    pub into: String,
    /// The new parameter's id, its unit symbol and its chart unit.
    pub loading: String,
    pub unit: String,
    pub scale: f64,
}

/// The held-out templates and what a frozen child must reproduce on each.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PopulationGates {
    pub contexts: Vec<GateContext>,
    /// The forward divergence of a template's joint law.
    pub max_kl: f64,
    /// `|m_child - m_full| / sd_full` at every record.
    pub max_mean_error: f64,
    /// `|ln(sd_child / sd_full)|` at every record.
    pub max_log_sd_ratio: f64,
    /// `|rho_child - rho_full|` over every pair of records.
    pub max_correlation_error: f64,
}

/// Templates that are accepted or refused together.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GateContext {
    pub name: String,
    pub subjects: Vec<String>,
}

fn positive(value: f64) -> bool {
    value.is_finite() && value > 0.0
}

impl PopulationReductionRequest {
    pub fn validate(&self) -> Result<()> {
        if let Some(held) = &self.held {
            held.validate()?;
        }
        if self.discovery.is_empty() || self.discovery.iter().any(|t| !positive(t.weight)) {
            return Err(MantraError::Validation(
                "a population reduction declares at least one discovery template, each with a \
                 positive finite weight"
                    .into(),
            ));
        }
        refuse_repeated(self.discovery.iter().map(|t| t.subject.as_str()))?;
        if self.real_scales.values().any(|scale| !positive(*scale)) {
            return Err(MantraError::Validation(
                "a real-domain coordinate's chart unit is positive and finite".into(),
            ));
        }
        self.trace.validate()?;
        let f = &self.field;
        if !positive(f.stencil_step)
            || !positive(f.stencil_tolerance)
            || !positive(f.max_speed_drift)
            || !positive(f.minimum_movement)
            || !(f.covariance_pivot_floor > 0.0 && f.covariance_pivot_floor < 1.0)
        {
            return Err(MantraError::Validation(
                "the stencil's step and tolerance, the speed drift and the minimum movement are \
                 positive, and the covariance pivot floor is a fraction strictly between 0 and 1"
                    .into(),
            ));
        }
        if self
            .comparator
            .as_ref()
            .is_some_and(|c| !positive(c.false_null_above))
            || self.projection.max_iterations == 0
            || !positive(self.projection.gradient_tolerance)
            || !positive(self.approach_tolerance)
        {
            return Err(MantraError::Validation(
                "the comparator's threshold, the projection's budget and tolerance and the \
                 approach tolerance are positive"
                    .into(),
            ));
        }
        Ok(())
    }
}

impl PopulationGates {
    pub fn validate(&self) -> Result<()> {
        if self.contexts.is_empty() || self.contexts.iter().any(|c| c.subjects.is_empty()) {
            return Err(MantraError::Validation(
                "the gates declare at least one context, each with at least one template".into(),
            ));
        }
        refuse_repeated(
            self.contexts
                .iter()
                .flat_map(|c| c.subjects.iter().map(String::as_str)),
        )?;
        if ![
            self.max_kl,
            self.max_mean_error,
            self.max_log_sd_ratio,
            self.max_correlation_error,
        ]
        .into_iter()
        .all(positive)
        {
            return Err(MantraError::Validation("every gate is positive".into()));
        }
        Ok(())
    }
}

fn refuse_repeated<'a>(names: impl Iterator<Item = &'a str>) -> Result<()> {
    let mut seen = std::collections::BTreeSet::new();
    for name in names {
        if !seen.insert(name) {
            return Err(MantraError::Validation(format!(
                "template {name} is declared twice"
            )));
        }
    }
    Ok(())
}
