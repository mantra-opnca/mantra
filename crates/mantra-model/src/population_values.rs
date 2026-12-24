//! A plan at new values of its population parameters (issue #304): the free fixed effects,
//! residual parameters and Omega written once, without recompiling where a recompile would
//! change nothing else.
//!
//! A posterior sampler moves the population point at every leapfrog step or population proposal,
//! hundreds of thousands of times a run, where a fitter moves it a few hundred times. Through the
//! three chart setters each point cost three compilations of the package, about 85% of a NUTS
//! step. Values reach a compiled plan in three places only, the source model, `omega` and each
//! endpoint's residual values, for every plan [`ExecutableModelPlan::values_reach_three_fields`]
//! accepts; there the new plan is the old body with those three written and checked as
//! compilation checks them (each domain, the covariance, the kernel's values at `eta = 0`), and every
//! other plan is recompiled once. The free chart setters take the same write, one block each
//! (issue #462): an EM step sets the blocks apart, about nine times an iteration. `tests/population_values.rs`
//! holds the result equal to a full recompile, field by field, on every fixture.

use std::collections::BTreeMap;

use mantra_types::{MantraError, Result, SemanticId};

use crate::{
    resolve_likelihood, validate_block_covariance, ExecutableModelPlan, ObservationLikelihood,
    ResidualError, SharedBody,
};

impl ExecutableModelPlan {
    /// This plan at `fixed` (one coordinate per free fixed parameter), `residual` (one log
    /// coordinate per free residual parameter) and, where given, Omega's free factor: what
    /// [`Self::with_free_fixed_coordinates`], [`Self::with_free_residual_log_coordinates`] and
    /// [`Self::with_free_omega_factor`] give in turn, with one write and no recompilation where
    /// values reach only the model, `omega` and the endpoints' residual values.
    pub fn with_free_population_values(
        &self,
        fixed: &[f64],
        residual: &[f64],
        omega_free_lower: Option<&[Vec<f64>]>,
    ) -> Result<Self> {
        let mut model = self.model.clone();
        self.write_free_fixed_coordinates(&mut model, fixed)?;
        self.write_free_residual_log_coordinates(&mut model, residual)?;
        if let Some(lower) = omega_free_lower {
            self.write_free_omega_factor(&mut model, lower)?;
        }
        if !self.values_reach_three_fields() {
            return self.recompile_carrying(model);
        }
        self.with_values_written(model)
    }

    /// This plan at the values one chart setter wrote into `model` (issue #462): without a
    /// recompile where values reach three fields only, else recompiled. A value the write refuses
    /// goes to the compiler, whose refusal is the one a caller reads.
    pub(crate) fn at_written_values(&self, model: crate::ScientificModel) -> Result<Self> {
        if self.values_reach_three_fields() {
            if let Ok(plan) = self.with_values_written(model.clone()) {
                return Ok(plan);
            }
        }
        self.recompile_carrying(model)
    }

    /// The old body with `model`'s values written into the fields that hold them, checked as
    /// compilation checks them. Only for a plan [`Self::values_reach_three_fields`] accepts.
    fn with_values_written(&self, model: crate::ScientificModel) -> Result<Self> {
        // What compilation checks of values: each parameter in its domain, the subject block's
        // covariance and factor.
        let mut values = BTreeMap::new();
        for parameter in &model.parameters {
            parameter
                .domain
                .validate_value(parameter.value)
                .map_err(|error| {
                    MantraError::Validation(format!(
                        "parameter {} violates its declared domain: {error}",
                        parameter.id.0
                    ))
                })?;
            values.insert(parameter.id.clone(), parameter.value);
        }
        // A fixed-effects model (issue #389) declares no block, and its Omega is 0x0.
        let block = model
            .random_effects
            .iter()
            .find(|block| block.level.is_subject());
        match block {
            Some(block) => validate_block_covariance(block, true)?,
            None if model.random_effects.is_empty() => {}
            None => {
                return Err(MantraError::Validation(
                    "model has no subject-level block".into(),
                ))
            }
        }
        crate::count_plan(crate::PlanCount::ValueUpdate, &crate::PLAN_VALUE_UPDATES);
        // What the body's structure gives is worked out here once, on the body every update starts
        // from, so each update's new body carries it (issue #341).
        self.data_reads();
        self.residual_parameter_id_slice();
        self.individual_tape();
        self.structure_token();
        let mut body = self.shared.body.clone();
        body.omega = block
            .map(|block| block.covariance.clone())
            .unwrap_or_default();
        for endpoint in &mut body.endpoints {
            let authored = model
                .endpoints
                .iter()
                .find(|e| e.id == endpoint.id)
                .ok_or_else(|| MantraError::Numerical("compiled endpoint disappeared".into()))?;
            endpoint.residual = residual_at(&endpoint.residual, &authored.likelihood, &values)?;
        }
        body.model = model;
        let plan = Self {
            shared: std::sync::Arc::new(SharedBody {
                body,
                derived: self.shared.derived.carried_across_values(),
            }),
            binding: self.binding.clone(),
        };
        // And the self-check compilation ends with, at the new values.
        plan.self_check_at_eta_zero()?;
        Ok(plan)
    }

    /// Whether values reach this plan only through its model, `omega` and its endpoints'
    /// residual values: a single subject-level block with no FREM, mixture, occasion, period,
    /// group, lumped occasion, replica, `omega` or `sigma` leaf, relation, model event, processed
    /// value, residual-effect binding or shared hidden chain (whose compiled tables hold its
    /// logits' values, issue #386), and every residual a built-in family or a custom likelihood
    /// whose values are its own parameter list.
    pub fn values_reach_three_fields(&self) -> bool {
        self.frem.is_none()
            && self.frem_trajectories.is_empty()
            && self.population_mixture.is_none()
            && self.occasion_block.is_none()
            && self.period_block.is_none()
            && self.group_chain.is_empty()
            && self.iov_lumped.is_empty()
            && self.omega_replicas.is_empty()
            && self.omega_leaf_values.is_empty()
            && self.sigma_leaf_reads.is_empty()
            && self.parameter_relations.is_empty()
            && self.model_events.is_empty()
            && self.processed.is_empty()
            && self.residual_effect_bindings.is_empty()
            && self.hidden_markov_chains.is_empty()
            && self.endpoints.iter().all(|e| match &e.residual {
                ResidualError::Custom(custom) => {
                    custom.bindings.is_none()
                        && custom.mixed.is_none()
                        && custom.hidden_markov.is_none()
                        && custom.aggregate.is_none()
                }
                _ => true,
            })
    }
}

/// `residual` at `values`: a built-in family resolved from its authored likelihood as
/// compilation resolves it, a custom likelihood's parameter values read by their ids.
fn residual_at(
    residual: &ResidualError,
    authored: &ObservationLikelihood,
    values: &BTreeMap<SemanticId, f64>,
) -> Result<ResidualError> {
    match residual {
        ResidualError::Custom(custom) => {
            let mut custom = custom.clone();
            for (id, value) in custom
                .parameter_ids
                .iter()
                .zip(&mut custom.parameter_values)
            {
                *value = *values.get(id).ok_or_else(|| {
                    MantraError::Validation(format!(
                        "likelihood references unresolved parameter {}",
                        id.0
                    ))
                })?;
            }
            Ok(ResidualError::Custom(custom))
        }
        _ => resolve_likelihood(authored, values),
    }
}
