//! NPAG on a plan with occasion effects (issue #494, `docs/nonparametric.md` "Occasion effects").
//!
//! The mixing distribution of the subject-level effects is discrete, as everywhere in the stage. An
//! occasion's effects are not part of it: each is a fresh draw of the package's `N(0, Pi)`, and a
//! support over every occasion's effects together would say nothing of an occasion that was not
//! observed. A subject's likelihood at a support point is then
//!
//! ```text
//! Psi_ik = int p(y_i | eta_k, kappa_i) prod_g N(kappa_ig; 0, Pi) dkappa_i
//! ```
//!
//! and `Pi` is a shared parameter, moved with the others by the EM step at fixed support. The
//! complete data are a subject's support point and its occasion effects, so `Pi`'s maximizer is
//! their posterior second moment, pooled over occasions. The stage runs on the plan's single-level
//! form ([`OccasionReplicas`]), one copy of the occasion block per occasion tied by `same`, whose
//! integral is [`NestedGrid`]'s.

use mantra_data::SegmentedPopulation;
use mantra_engine::occasion_integral::NestedGrid;
use mantra_exec::Axis;
use mantra_model::{
    ExecutableModelPlan, RandomEffectLevel, RuntimePolicy, ScientificModel, SemanticId,
};
use mantra_types::{MantraError, ReductionOrder, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::expectation_maximization::occasion_replicas::OccasionReplicas;
use crate::expectation_maximization::{
    closed_form_m_step, LatentPoint, MuDesign, SubjectLatentSet, SufficientStatistics,
    SurrogatePoint,
};

/// The rule the occasion effects are integrated by, as a result names it.
const OCCASION_RULE: &str = "adaptive_gauss_hermite";

/// How the occasion effects were integrated, and what the grid leaves out.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct OccasionIntegralReport {
    pub approximation: String,
    pub nodes_per_effect: usize,
    /// The package's occasion effects, whose law stays Gaussian with the covariance in `model`.
    pub effects: Vec<String>,
    /// The most occasions of a subject. One with fewer has its absent ones at their prior.
    pub occasions: usize,
    /// The nodes of a subject at one support point.
    pub nodes: usize,
    /// Whether the EM step moved the occasion covariance.
    pub covariance_moved: bool,
    /// Subjects at support points, over the reported support, whose mode search stopped short: the
    /// grid is then centred where the search ended.
    pub unconverged_modes: usize,
    /// The log-likelihood at the reported support, weights and parameters with two more nodes an
    /// effect: its distance from `log_likelihood` is what the grid leaves out.
    pub log_likelihood_two_more_nodes: f64,
}

/// An occasion plan in the form the stage runs on.
pub(crate) struct OccasionForm {
    pub(crate) replicas: OccasionReplicas,
    source: ExecutableModelPlan,
    /// The number of subject-level effects: the support's coordinates, which lead the single-level
    /// form's.
    pub(crate) effects: usize,
    occasion_effects: Vec<SemanticId>,
    nodes: usize,
}

/// `value` with every read of an effect of `effects` at zero.
fn at_zero(value: &mut Value, effects: &[SemanticId]) {
    let read = value.get("op").is_some_and(|op| op == "random_effect")
        && value
            .get("id")
            .is_some_and(|id| effects.iter().any(|e| *id == *e.0));
    if read {
        *value = json!({"op": "constant", "value": 0.0});
        return;
    }
    match value {
        Value::Array(items) => items.iter_mut().for_each(|v| at_zero(v, effects)),
        Value::Object(map) => map.values_mut().for_each(|v| at_zero(v, effects)),
        _ => {}
    }
}

/// Whether the level is an occasion's, or a period's inside one.
fn of_occasions(level: &RandomEffectLevel) -> bool {
    matches!(
        level,
        RandomEffectLevel::Occasion(_) | RandomEffectLevel::Period(_)
    )
}

impl OccasionForm {
    /// `plan` and `population` in single-level form, or `None` where the plan has no occasion
    /// effects.
    pub(crate) fn of(
        plan: &ExecutableModelPlan,
        population: &SegmentedPopulation,
        policy: &RuntimePolicy,
        nodes: usize,
        what: &str,
    ) -> Result<Option<Self>> {
        let Some(replicas) = OccasionReplicas::of(plan, population, policy, what)? else {
            return Ok(None);
        };
        let blocks = plan.model.random_effects.iter();
        Ok(Some(Self {
            replicas,
            source: plan.clone(),
            effects: plan.eta_ids.len(),
            occasion_effects: blocks
                .filter(|block| of_occasions(&block.level))
                .flat_map(|block| block.effects.iter().cloned())
                .collect(),
            nodes,
        }))
    }

    /// The free fixed effects a subject-level effect is mu-referenced to, with their values: read
    /// from the model with every occasion effect at zero, where a parameter with both is the
    /// subject effect's own location.
    pub(crate) fn held_as_reference(&self) -> Result<Vec<(SemanticId, f64)>> {
        let json = |e: serde_json::Error| {
            MantraError::Validation(format!("a model without its occasion effects: {e}"))
        };
        let mut model = self.source.model.clone();
        model.random_effects.retain(|b| !of_occasions(&b.level));
        let mut value = serde_json::to_value(&model).map_err(json)?;
        at_zero(&mut value, &self.occasion_effects);
        let without: ScientificModel = serde_json::from_value(value).map_err(json)?;
        let compiled = without.compile()?;
        let analysis = &compiled.mu_reference;
        let values = self.source.free_fixed_coordinates();
        Ok(self
            .source
            .free_fixed_parameter_ids()
            .into_iter()
            .zip(values)
            .filter(|(id, _)| analysis.of_population(id).is_some())
            .map(|(id, value)| (id.clone(), value))
            .collect())
    }

    /// The grid over every occasion's effects, with `more` nodes an effect than declared.
    pub(crate) fn grid(&self, policy: &RuntimePolicy, more: usize) -> Result<NestedGrid> {
        NestedGrid::new(&self.replicas.plan, self.effects, self.nodes + more, policy)
    }

    /// The EM step's expectation at `support` and each subject's `posterior` weights over it:
    /// `plan` at the occasion covariance the moments give, and the points the other shared
    /// parameters' surrogate reads.
    pub(crate) fn expectation(
        &self,
        plan: &ExecutableModelPlan,
        support: &[Vec<f64>],
        posterior: &[Vec<f64>],
        policy: &RuntimePolicy,
        order: ReductionOrder,
    ) -> Result<(ExecutableModelPlan, Vec<Vec<SurrogatePoint>>)> {
        let grid = self.grid(policy, 0)?;
        let q = plan.eta_dimension();
        let unit = |i: usize, j: usize| f64::from(u8::from(i == j && i < self.effects));
        // The support's coordinates are no draw of Omega: identity moments leave its block as it
        // is.
        let spread: Vec<Vec<f64>> = (0..q)
            .map(|i| (0..q).map(|j| unit(i, j)).collect())
            .collect();
        let rows: Vec<usize> = (0..posterior.len()).collect();
        let found = mantra_exec::try_map(Axis::Subject, &rows, |&i| {
            let subject = &self.replicas.population.subjects[i];
            let whole: f64 = posterior[i].iter().sum();
            let mut latent = Vec::new();
            let mut points = Vec::new();
            for (at, share) in support.iter().zip(&posterior[i]).filter(|(_, w)| **w > 0.0) {
                for node in grid.nodes(plan, subject, at, policy)? {
                    let weight = share / whole * node.weight;
                    let mut z = vec![0.0; self.effects];
                    z.extend(node.whitened);
                    latent.push(LatentPoint {
                        z,
                        weight,
                        covariance: Some(spread.clone()),
                    });
                    points.push(SurrogatePoint {
                        eta: at.iter().copied().chain(node.effects).collect(),
                        weight,
                        covariance: None,
                        class: None,
                        predictions: None,
                    });
                }
            }
            let set = SubjectLatentSet::Points {
                subject: subject.subject.clone(),
                points: latent,
            };
            Ok::<_, MantraError>((set, points))
        })?;
        let (sets, points): (Vec<_>, Vec<_>) = found.into_iter().unzip();
        let statistics = SufficientStatistics::accumulate(&sets, plan.omega_lower()?, order)?;
        // No fixed effect moves here: every location is the support's or the surrogate's.
        let mut covariance_alone = plan.clone();
        let parameters = plan.model.parameters.iter();
        covariance_alone.held_fixed_parameter_ids = parameters.map(|p| p.id.clone()).collect();
        let design = MuDesign::new(&covariance_alone, vec![Default::default(); sets.len()]);
        let closed = closed_form_m_step(&covariance_alone, &statistics, &design, order)?;
        Ok((plan.with_free_omega_factor(&closed.free_factor)?, points))
    }

    pub(crate) fn package(&self) -> &ScientificModel {
        &self.source.model
    }

    /// `fitted` in the package's own form, its subject-level covariance the package's: the stage
    /// neither reads nor estimates it.
    pub(crate) fn restored(&self, fitted: &ScientificModel) -> Result<ScientificModel> {
        let mut model = self.replicas.restored(fitted)?;
        let own = &self.source.model.random_effects;
        for (block, own) in model.random_effects.iter_mut().zip(own) {
            if !of_occasions(&block.level) {
                *block = own.clone();
            }
        }
        Ok(model)
    }

    /// The report at the stage's end, `closer` the log-likelihood with two more nodes.
    pub(crate) fn report(
        &self,
        policy: &RuntimePolicy,
        covariance_moved: bool,
        unconverged_modes: usize,
        closer: f64,
    ) -> Result<OccasionIntegralReport> {
        let effects = self.occasion_effects.iter();
        Ok(OccasionIntegralReport {
            approximation: OCCASION_RULE.into(),
            nodes_per_effect: self.nodes,
            effects: effects.map(|id| id.0.clone()).collect(),
            occasions: self.replicas.groups,
            nodes: self.grid(policy, 0)?.points(),
            covariance_moved,
            unconverged_modes,
            log_likelihood_two_more_nodes: closer,
        })
    }
}
