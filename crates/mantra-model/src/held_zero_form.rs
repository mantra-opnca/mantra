//! A plan without its random effects held at zero (issue #494).
//!
//! An effect whose variance is held at exactly zero is zero for every subject. It has no prior
//! density, so nothing that factors or whitens the whole of Omega takes it. The model without
//! the effect is the same law: every read of the effect is the literal zero, and the effect
//! leaves its block's list, covariance, factor and structure. [`HeldZeroForm`] writes that model,
//! compiles it, carries across what the source plan carried beside its model (the rest of a hold,
//! covariate bindings, execution back ends), and writes a fitted model of it back in the source's
//! own form, with the zero row and column.
//!
//! A read through a declared `random_effect_transforms` entry is the transform's value at zero,
//! which is not zero for a SHASH with a skewness.

use std::collections::{BTreeMap, BTreeSet};

use mantra_types::{MantraError, Result, SemanticId};
use serde_json::{json, Value};

use crate::prior_factors::principal_sub_block_factor;
use crate::{
    substitute_random_effect_transforms, transform_value_expr, CovarianceStructure,
    ExecutableModelPlan, Expression, RandomEffectBlock, ScientificModel, StructuralComponent,
};

/// A plan's form without its effects held at zero.
#[derive(Debug, Clone)]
pub struct HeldZeroForm {
    source: ExecutableModelPlan,
    plan: ExecutableModelPlan,
    /// The positions in the source's `eta_ids` that stay, ascending.
    kept: Vec<usize>,
}

fn refuse<T>(why: impl std::fmt::Display) -> Result<T> {
    Err(MantraError::Unsupported(format!(
        "a random effect held at zero has no form without it here (issue #494): {why}"
    )))
}

fn as_json(value: &impl serde::Serialize, what: &str) -> Result<Value> {
    serde_json::to_value(value).map_err(|e| MantraError::Validation(format!("{what}: {e}")))
}

/// Whether `value` holds `id` as a string or a key.
fn names(value: &Value, id: &str) -> bool {
    match value {
        Value::String(text) => text == id,
        Value::Array(items) => items.iter().any(|v| names(v, id)),
        Value::Object(map) => map.iter().any(|(k, v)| k == id || names(v, id)),
        Value::Null | Value::Bool(_) | Value::Number(_) => false,
    }
}

/// Every read of a removed effect, and of a cell of its row or column of Omega, as a literal zero.
fn read_as_zero(value: &mut Value, removed: &BTreeSet<SemanticId>) -> Result<()> {
    let is_removed = |v: Option<&Value>| {
        v.and_then(Value::as_str)
            .is_some_and(|id| removed.contains(&SemanticId(id.into())))
    };
    let zero = match value.get("op").and_then(Value::as_str) {
        Some("random_effect") => is_removed(value.get("id")),
        Some("omega") if is_removed(value.get("row")) || is_removed(value.get("col")) => {
            if value.get("row") != value.get("col")
                && value.get("form").is_some_and(|form| form == "sd")
            {
                return refuse(format!(
                    "the model reads the correlation of {} and {}, which is undefined at a zero \
                     variance",
                    value["row"], value["col"]
                ));
            }
            true
        }
        _ => false,
    };
    if zero {
        *value = json!({"op": "constant", "value": 0.0});
        return Ok(());
    }
    match value {
        Value::Array(items) => items.iter_mut().try_for_each(|v| read_as_zero(v, removed)),
        Value::Object(map) => map.values_mut().try_for_each(|v| read_as_zero(v, removed)),
        Value::Null | Value::Bool(_) | Value::Number(_) | Value::String(_) => Ok(()),
    }
}

fn restricted(matrix: &[Vec<f64>], kept: &[usize]) -> Vec<Vec<f64>> {
    kept.iter()
        .map(|&i| kept.iter().map(|&j| matrix[i][j]).collect())
        .collect()
}

/// `matrix` over the positions `kept` as one of `n`, zero elsewhere.
fn scattered(matrix: &[Vec<f64>], kept: &[usize], n: usize) -> Vec<Vec<f64>> {
    let mut out = vec![vec![0.0; n]; n];
    for (row, &i) in matrix.iter().zip(kept) {
        for (value, &j) in row.iter().zip(kept) {
            out[i][j] = *value;
        }
    }
    out
}

/// The positions of `block`'s effects that are not removed.
fn kept_of(block: &RandomEffectBlock, removed: &BTreeSet<SemanticId>) -> Vec<usize> {
    (0..block.effects.len())
        .filter(|&i| !removed.contains(&block.effects[i]))
        .collect()
}

/// Drops the removed effects from the subject block, or the block where none is left.
fn drop_from_block(model: &mut ScientificModel, removed: &BTreeSet<SemanticId>) -> Result<()> {
    let Some(position) = model
        .random_effects
        .iter()
        .position(|block| block.level.is_subject())
    else {
        return refuse("the model has no subject-level block");
    };
    let kept = kept_of(&model.random_effects[position], removed);
    let id = model.random_effects[position].id.clone();
    if let Some(mixture) = &mut model.population_mixture {
        for class in &mut mixture.classes {
            let factors = &mut class.random_effect_covariance_cholesky_overrides;
            let products = &mut class.random_effect_covariance_overrides;
            let own = match (factors.get(&id), products.get(&id)) {
                (Some(lower), _) => crate::covariance_from_lower(lower),
                (None, Some(matrix)) => matrix.clone(),
                (None, None) => continue,
            };
            if (0..own.len()).any(|i| !kept.contains(&i) && own[i][i] != 0.0) {
                return refuse(format!(
                    "mixture class {} gives it a variance of its own, so it is not zero in that \
                     class",
                    class.id.0
                ));
            }
            if kept.is_empty() {
                factors.remove(&id);
                products.remove(&id);
                continue;
            }
            if let Some(lower) = factors.get_mut(&id) {
                *lower = principal_sub_block_factor(lower, &kept)?;
            }
            if let Some(matrix) = products.get_mut(&id) {
                *matrix = restricted(matrix, &kept);
            }
        }
    }
    if kept.is_empty() {
        model.random_effects.remove(position);
        if let Some(other) = model.random_effects.first() {
            return refuse(format!(
                "every subject-level effect is held at zero and the effects of block {} are at \
                 another level, which a model without subject effects does not have",
                other.id.0
            ));
        }
        return Ok(());
    }
    let block = &mut model.random_effects[position];
    if let Some(lower) = &block.covariance_cholesky {
        block.covariance_cholesky = Some(principal_sub_block_factor(lower, &kept)?);
    }
    if !block.covariance.is_empty() {
        block.covariance = restricted(&block.covariance, &kept);
    }
    block.effects.retain(|effect| !removed.contains(effect));
    if let Some(CovarianceStructure::BlockDiagonal { blocks }) = &mut block.structure {
        for members in blocks.iter_mut() {
            members.retain(|effect| !removed.contains(effect));
        }
        blocks.retain(|members| !members.is_empty());
        // One group over the whole block declares no structural zero.
        if blocks.len() == 1 {
            block.structure = None;
        }
    }
    Ok(())
}

/// `model` without `removed`.
fn without_effects(
    model: &ScientificModel,
    removed: &BTreeSet<SemanticId>,
) -> Result<ScientificModel> {
    for (section, value) in [
        (
            "an iov_lumped declaration names it as one occasion's effect, of a fixed number",
            as_json(
                &model
                    .iov_lumped
                    .iter()
                    .map(|lumped| &lumped.group_etas)
                    .collect::<Vec<_>>(),
                "iov_lumped",
            )?,
        ),
        (
            "the frem section names it (a trajectory's effect or a covariate's shift of it)",
            as_json(&model.frem, "frem")?,
        ),
        (
            "a parameter relation names it, which ties a variance that is not free",
            as_json(&model.parameter_relations, "parameter_relations")?,
        ),
    ] {
        if let Some(effect) = removed.iter().find(|effect| names(&value, &effect.0)) {
            return refuse(format!("{}: {section}", effect.0));
        }
    }
    let at_zero: BTreeMap<SemanticId, Expression> = model
        .random_effect_transforms
        .iter()
        .filter(|declared| removed.contains(&declared.effect))
        .map(|declared| {
            let zero = Expression::Constant { value: 0.0 };
            (
                declared.effect.clone(),
                transform_value_expr(&declared.transform, zero),
            )
        })
        .collect();
    let mut out = model.clone();
    out.random_effect_transforms
        .retain(|declared| !removed.contains(&declared.effect));
    out.residual_effects
        .retain(|binding| !removed.contains(&binding.effect));
    // A declaration left with no effect is the expression it stands for: its parameter's own
    // where nothing else is on the chart, and the desugared one where a chart term is.
    let expanded = model.desugar_bounded_variability()?.0;
    out.bounded_variability.clear();
    for declared in &model.bounded_variability {
        let mut declared = declared.clone();
        for effect in declared.effects.iter().filter(|e| removed.contains(e)) {
            declared.chart_terms.extend(at_zero.get(effect).cloned());
        }
        declared.effects.retain(|effect| !removed.contains(effect));
        if !declared.effects.is_empty() {
            out.bounded_variability.push(declared);
        } else if !declared.chart_terms.is_empty() {
            let of = |m: &ScientificModel| {
                m.individual_parameters
                    .iter()
                    .position(|p| p.id == declared.parameter)
            };
            if let (Some(to), Some(from)) = (of(&out), of(&expanded)) {
                out.individual_parameters[to].expression =
                    expanded.individual_parameters[from].expression.clone();
            }
        }
    }
    // Where compilation reads a transformed effect through its transform.
    for parameter in &mut out.individual_parameters {
        substitute_random_effect_transforms(&mut parameter.expression, &at_zero);
    }
    for component in &mut out.components {
        if let StructuralComponent::GenericOde { derivatives, .. } = component {
            for derivative in derivatives {
                substitute_random_effect_transforms(derivative, &at_zero);
            }
        }
    }
    drop_from_block(&mut out, removed)?;
    let mut value = as_json(&out, "the model without its effects held at zero")?;
    read_as_zero(&mut value, removed)?;
    serde_json::from_value(value).map_err(|e| {
        MantraError::Validation(format!("the model without its effects held at zero: {e}"))
    })
}

impl HeldZeroForm {
    /// `source` without its subject-level effects held at zero, or `None` where it holds none.
    /// `source` is a population's plan and not one subject's.
    pub fn of(source: &ExecutableModelPlan) -> Result<Option<Self>> {
        let zero = source.held_zero_omega_indices();
        if zero.is_empty() {
            return Ok(None);
        }
        if source.binding.frem.is_some() || !source.covariate_coordinates.is_empty() {
            return refuse("the plan is bound to one subject's covariates");
        }
        let kept: Vec<usize> = (0..source.eta_dimension())
            .filter(|i| !zero.contains(i))
            .collect();
        let removed = zero.iter().map(|&i| source.eta_ids[i].clone()).collect();
        let model = without_effects(&source.model, &removed)?;
        // Everything a recompile of the source carries, its Omega indices then the new ones.
        let mut plan = source.recompile_carrying(model)?;
        let position = |index: usize| {
            kept.binary_search(&index)
                .map_err(|_| MantraError::Validation("a held cell names a removed effect".into()))
        };
        let mut groups = Vec::new();
        for group in source.omega_held.iter().filter(|group| !group.zero) {
            let mut group = group.clone();
            for index in &mut group.indices {
                *index = position(*index)?;
            }
            groups.push(group);
        }
        let mut cells = source.omega_held_cells.clone();
        for cell in &mut cells {
            (cell.i, cell.j) = (position(cell.i)?, position(cell.j)?);
        }
        plan.omega_held = groups;
        plan.omega_held_cells = cells;
        Ok(Some(Self {
            source: source.clone(),
            plan,
            kept,
        }))
    }

    /// The plan without the effects.
    pub fn plan(&self) -> &ExecutableModelPlan {
        &self.plan
    }

    /// The plan the form was made of.
    pub fn source(&self) -> &ExecutableModelPlan {
        &self.source
    }

    /// The effects held at zero, in the source's order.
    pub fn held_at_zero(&self) -> Vec<&SemanticId> {
        (0..self.source.eta_ids.len())
            .filter(|i| !self.kept.contains(i))
            .map(|i| &self.source.eta_ids[i])
            .collect()
    }

    /// A vector over the form's effects as one over the source's, zero at each held one.
    pub fn expanded(&self, eta: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; self.source.eta_ids.len()];
        for (value, &i) in eta.iter().zip(&self.kept) {
            out[i] = *value;
        }
        out
    }

    /// A matrix over the form's effects as one over the source's, zero in each held row and column.
    pub fn expanded_matrix(&self, matrix: &[Vec<f64>]) -> Vec<Vec<f64>> {
        scattered(matrix, &self.kept, self.source.eta_ids.len())
    }

    /// A vector over the source's effects as one over the form's.
    pub fn reduced(&self, eta: &[f64]) -> Vec<f64> {
        self.kept.iter().map(|&i| eta[i]).collect()
    }

    /// The source plan at the values of `fitted`, a model of the form's.
    pub fn restored(&self, fitted: &ScientificModel) -> Result<ExecutableModelPlan> {
        let removed: BTreeSet<SemanticId> = self.held_at_zero().into_iter().cloned().collect();
        let mut model = self.source.model.clone();
        for parameter in &mut model.parameters {
            if let Some(found) = fitted.parameters.iter().find(|p| p.id == parameter.id) {
                parameter.value = found.value;
            }
        }
        for block in &mut model.random_effects {
            let kept = kept_of(block, &removed);
            let n = block.effects.len();
            let Some(found) = fitted.random_effects.iter().find(|b| b.id == block.id) else {
                // Every effect of the block is held at zero, as it is declared.
                continue;
            };
            block.covariance = scattered(&found.covariance, &kept, n);
            block.covariance_cholesky = found
                .covariance_cholesky
                .as_ref()
                .map(|lower| scattered(lower, &kept, n));
        }
        if let (Some(mixture), Some(found)) =
            (&mut model.population_mixture, &fitted.population_mixture)
        {
            mixture.weights = found.weights.clone();
            // A class's own covariance of the block, as the block's.
            for (class, found) in mixture.classes.iter_mut().zip(&found.classes) {
                for (own, fitted) in [
                    (
                        &mut class.random_effect_covariance_cholesky_overrides,
                        &found.random_effect_covariance_cholesky_overrides,
                    ),
                    (
                        &mut class.random_effect_covariance_overrides,
                        &found.random_effect_covariance_overrides,
                    ),
                ] {
                    for (block, matrix) in own {
                        let effects = self
                            .source
                            .model
                            .random_effects
                            .iter()
                            .find(|b| b.id == *block);
                        if let (Some(effects), Some(fitted)) = (effects, fitted.get(block)) {
                            let kept = kept_of(effects, &removed);
                            *matrix = scattered(fitted, &kept, effects.effects.len());
                        }
                    }
                }
            }
        }
        self.source.with_model_values(model)
    }

    /// What a result says of the model its method ran on.
    pub fn note(&self) -> String {
        let names: Vec<&str> = self.held_at_zero().iter().map(|e| e.0.as_str()).collect();
        format!(
            "held at zero: {}. The method ran on the model without {}, each read of it the \
             literal zero; the reported model and random effects state it with a zero variance \
             and a zero for every subject",
            names.join(", "),
            if names.len() == 1 {
                "this random effect"
            } else {
                "these random effects"
            },
        )
    }
}
