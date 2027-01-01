//! Held-parameter declarations (issue #199): a sidecar analysis-request document naming which
//! structural/residual parameters and which whole random-effect blocks or diagonal sub-blocks are
//! held at their model-declared values while the rest of a population fit proceeds.
//!
//! **This is deliberately not part of `ScientificModel`.** The issue is explicit that "fixed
//! effect" (a population parameter, [`crate::ParameterRole::Structural`]) must stay distinct from
//! "held fixed during estimation" — holding is an analysis-time choice, not a scientific claim
//! about the model, so it never touches `semantic_hash()`. The held *value* is always exactly
//! what the model already declares (`PopulationParameter.value` / `RandomEffectBlock.covariance`)
//! — this document names *which* ids are held, never a second copy of a number, so the same model
//! can be fit under different hold sets without ambiguity about which value governs.
//!
//! Resolution ([`resolve_held_parameters`]) lives here, next to [`crate::CovarianceReplicationGroup`]
//! resolution ([`crate::compile`]'s own `resolve_covariance_replication`), because it needs the
//! same access to `RandomEffectBlock` internals (`effects`, `covariance`, `same`) to validate that
//! a held group's cross-covariance to everything outside it is already exactly zero — the same
//! shape of check `same` already makes for its own source/replica sub-blocks. Only whole blocks or
//! diagonal sub-blocks are index exclusions, on every level (subject, occasion, period and, since
//! issue #325, each group tier); an individual interior covariance cell (issue #209) is its own
//! target, [`HeldTarget::CovarianceCell`], a slice of the covariance cone rather than an exclusion
//! (see `docs/model-ir.md`).

use crate::{
    CompiledComponent, ExecutableModelPlan, ParameterRole, RandomEffectBlock, RandomEffectLevel,
    ScientificModel,
};
use mantra_types::math;
use mantra_types::{MantraError, Result, SemanticId};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

pub const HELD_PARAMETER_REQUEST_SCHEMA: &str = "mantra.held-parameter-request/v1alpha1";

/// One declared hold target. `RandomEffectGroup` is restricted to a whole block or a diagonal
/// sub-block (the named `effects`' own covariance among themselves); a single interior covariance
/// cell independent of its row/column is the separate `CovarianceCell` target (issue #209), on its
/// own chart (`mantra_manifolds::CholeskyPattern::with_held_cells`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum HeldTarget {
    /// A structural or residual population parameter, held at `PopulationParameter.value`.
    Parameter { id: SemanticId },
    /// A whole random-effect block, or a diagonal sub-block of one (a subset of its own
    /// `effects`), held at the block's declared `covariance` entries. Covers both subject-level
    /// (Omega) and occasion-level (Pi) blocks.
    RandomEffectGroup {
        block: SemanticId,
        effects: Vec<SemanticId>,
    },
    /// One interior covariance cell of a subject-, occasion- or period-level block (issues #209,
    /// #325): `Cov(effects[0],
    /// effects[1])` held at the block's declared `covariance` entry while the variances of the two
    /// effects, and every other cell of their rows and columns, are fit. Always a *covariance*,
    /// the model's own number: a held correlation is refused (`docs/model-ir.md`, "Held
    /// parameters"). Not a group: the effects are one pair, never a sub-block.
    CovarianceCell {
        block: SemanticId,
        effects: [SemanticId; 2],
    },
    /// The correlation of one interior cell of a subject-level block (issue #325): `Corr(effects[0],
    /// effects[1])` held at the value the block's declared covariance has, `Omega_ij / sqrt(Omega_ii
    /// Omega_jj)`, while both variances and the covariance they make are fit. A global chart
    /// exists only between an effect and the *first* effect of its group (declare that one first,
    /// or hold the covariance), and not beside a held covariance cell; anything else is refused by
    /// name at resolution (`docs/model-ir.md`, "Held parameters").
    CorrelationCell {
        block: SemanticId,
        effects: [SemanticId; 2],
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct HeldParameterRequest {
    pub schema_version: String,
    pub held: Vec<HeldTarget>,
}

impl HeldParameterRequest {
    pub fn new(held: Vec<HeldTarget>) -> Self {
        Self {
            schema_version: HELD_PARAMETER_REQUEST_SCHEMA.into(),
            held,
        }
    }

    /// Structural self-checks only — schema version and internal well-formedness that don't need
    /// a model. Cross-referencing against a specific model (unknown ids, cross-covariance,
    /// conflicts with `same`) happens in [`resolve_held_parameters`], which needs the model.
    pub fn validate(&self) -> Result<()> {
        if self.schema_version != HELD_PARAMETER_REQUEST_SCHEMA {
            return Err(MantraError::Validation(format!(
                "unsupported held-parameter request schema {}",
                self.schema_version
            )));
        }
        if self.held.is_empty() {
            return Err(MantraError::Validation(
                "held-parameter request declares no held targets".into(),
            ));
        }
        for target in &self.held {
            if let HeldTarget::CovarianceCell { effects, .. }
            | HeldTarget::CorrelationCell { effects, .. } = target
            {
                if effects[0] == effects[1] {
                    return Err(MantraError::Validation(format!(
                        "held covariance cell names effect {} twice; its variance is not an \
                         interior cell (hold the effect's group to hold a variance)",
                        effects[0].0
                    )));
                }
            }
            if let HeldTarget::RandomEffectGroup { effects, .. } = target {
                if effects.is_empty() {
                    return Err(MantraError::Validation(
                        "held random-effect group cannot be empty".into(),
                    ));
                }
                let mut seen = BTreeSet::new();
                for id in effects {
                    if !seen.insert(id) {
                        return Err(MantraError::Validation(format!(
                            "held random-effect group repeats effect {}",
                            id.0
                        )));
                    }
                }
            }
        }
        Ok(())
    }
}

/// One resolved, index-based held group within a subject-level (Omega) or occasion-level (Pi)
/// random-effect block. `zero` is `true` exactly when every declared diagonal entry named by
/// `indices` is exactly `0.0` — the deterministic boundary case (issue #199), which needs
/// different treatment downstream (excluded from `Omega^-1`/logdet, not merely from the fitting
/// chart) from a genuinely nonzero held variance.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompiledHeldGroup {
    pub indices: Vec<usize>,
    pub zero: bool,
}

/// One resolved interior covariance cell of a subject-, occasion- or period-level block (issues #209,
/// #325): `i > j`, indices into the compiled plan's `eta_ids` (or the occasion or period block's `kappa_ids`), held at `value`, the model's declared
/// `covariance[i][j]` (or its correlation, issue #325). The value is carried here, not read back from the plan's Omega, which is
/// replaced on every trial iterate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CompiledHeldCell {
    pub i: usize,
    pub j: usize,
    pub value: f64,
    /// Whether `value` is the cell's correlation (issue #325), derived from the declared
    /// covariance at resolution, and not the covariance itself.
    pub correlation: bool,
}

/// What a hold fixes on one group-level tier (issue #325): its held groups and interior cells, indices
/// into the tier's `group_effect_ids`. The tier is the block's position among the model's group-level
/// blocks, the order of `ExecutableModelPlan::group_chain`.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct GroupTierHeld {
    pub groups: Vec<CompiledHeldGroup>,
    pub cells: Vec<CompiledHeldCell>,
}

/// A block whose effects the hold reorders (issue #325): `order[new] = old`, the positions of its
/// declared effects in the order the plan is compiled in. A held correlation beside a later column
/// has no global chart in the declared order (`CholeskyPattern::with_held_cells`); with the pair's
/// shared effect first in its group it is the first-column closed form, so the plan is compiled
/// with that effect first. Every index in the [`HeldParameters`] that carries it is already in the
/// new order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlockReorder {
    pub block: SemanticId,
    pub order: Vec<usize>,
}

/// The fully resolved output of applying a [`HeldParameterRequest`] to a [`ScientificModel`]:
/// structural/residual ids by [`SemanticId`], and Omega/Pi/Rho groups by index into the compiled
/// plan's `eta_ids`/occasion `kappa_ids`/period `kappa_ids`.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct HeldParameters {
    pub structural: BTreeSet<SemanticId>,
    pub residual: BTreeSet<SemanticId>,
    pub omega: Vec<CompiledHeldGroup>,
    /// Interior Omega cells held while their variances are fit (issue #209).
    pub omega_cells: Vec<CompiledHeldCell>,
    pub pi: Vec<CompiledHeldGroup>,
    /// Interior Pi cells held while their variances are fit (issue #325), indices into the
    /// occasion block's `kappa_ids`.
    pub pi_cells: Vec<CompiledHeldCell>,
    /// Period-level (Rho) held groups (issue #81 Stage 2a phase 5e).
    pub rho: Vec<CompiledHeldGroup>,
    /// Interior Rho cells held while their variances are fit (issue #325), indices into the
    /// period block's `kappa_ids`.
    pub rho_cells: Vec<CompiledHeldCell>,
    /// What is held on each group-level tier, keyed by tier (issue #325); a tier with nothing held has
    /// no entry.
    pub group: BTreeMap<usize, GroupTierHeld>,
    /// Held FREM covariate means (issue #212): their chart coordinates are not free.
    pub covariate_mean: BTreeSet<SemanticId>,
    /// Held categorical FREM shifts of covariate coordinates (issue #302); a held shift of a
    /// response effect is a held fixed effect of the compiled model, in `structural`.
    pub covariate_level_shift: BTreeSet<SemanticId>,
    /// Whether the cell table's logits are held (issue #302): all of them or none, since the
    /// cell probabilities are one simplex.
    pub cell_logits: bool,
    /// The blocks whose effects a held correlation reorders (issue #325), applied by
    /// [`ExecutableModelPlan::with_held_parameters`] before anything is held.
    pub reorders: Vec<BlockReorder>,
    /// Held ordinal FREM thresholds (issue #302): all of an ordinal covariate's or none, since
    /// they are one chart (the first and the log gaps).
    pub covariate_threshold: BTreeSet<SemanticId>,
}

/// One covariance tier a hold reaches (issues #209, #325): Omega, Pi, Rho, or a group-level tier by
/// its position among the model's group-level blocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TierKey {
    Omega,
    Pi,
    Rho,
    Group(usize),
}

impl HeldParameters {
    /// What is held on `key`'s tier.
    fn tier(&self, key: TierKey) -> (&[CompiledHeldCell], &[CompiledHeldGroup]) {
        match key {
            TierKey::Omega => (&self.omega_cells, &self.omega),
            TierKey::Pi => (&self.pi_cells, &self.pi),
            TierKey::Rho => (&self.rho_cells, &self.rho),
            TierKey::Group(tier) => self
                .group
                .get(&tier)
                .map_or((&[][..], &[][..]), |held| (&held.cells, &held.groups)),
        }
    }

    fn tier_mut(
        &mut self,
        key: TierKey,
    ) -> (&mut Vec<CompiledHeldCell>, &mut Vec<CompiledHeldGroup>) {
        match key {
            TierKey::Omega => (&mut self.omega_cells, &mut self.omega),
            TierKey::Pi => (&mut self.pi_cells, &mut self.pi),
            TierKey::Rho => (&mut self.rho_cells, &mut self.rho),
            TierKey::Group(tier) => {
                let held = self.group.entry(tier).or_default();
                (&mut held.cells, &mut held.groups)
            }
        }
    }
}

/// The position of group-level block `block` among the model's group-level blocks: its tier of the
/// plan's `group_chain`.
fn group_tier_of(model: &ScientificModel, block: &SemanticId) -> usize {
    model
        .random_effects
        .iter()
        .filter(|b| b.level.is_group())
        .position(|b| b.id == *block)
        .expect("the block is a group-level block of the model")
}

/// The block of `key`'s tier: the first at its level, or the group-level block at its position.
fn tiers_block(model: &ScientificModel, key: TierKey) -> Option<&RandomEffectBlock> {
    match key {
        TierKey::Omega => model.random_effects.iter().find(|b| b.level.is_subject()),
        TierKey::Pi => model
            .random_effects
            .iter()
            .find(|b| b.level.is_occasion_tier()),
        TierKey::Rho => model
            .random_effects
            .iter()
            .find(|b| matches!(b.level, RandomEffectLevel::Period(_))),
        TierKey::Group(tier) => model
            .random_effects
            .iter()
            .filter(|b| b.level.is_group())
            .nth(tier),
    }
}

/// Resolves a [`HeldParameterRequest`] against a [`ScientificModel`], validating every target and
/// rejecting unsupported combinations by name rather than silently ignoring them: unknown ids,
/// duplicate/conflicting selections (an id named twice, or by both a `Parameter` and a
/// `RandomEffectGroup`), a group naming effects from more than one block, a group whose
/// cross-covariance to anything outside it is not already exactly zero in the model, a group
/// mixing zero and nonzero declared diagonal entries (an ambiguous boundary case), and a group
/// that touches a `same`-declared source or replica effect (holding and tying are mutually
/// exclusive for a given effect).
pub fn resolve_held_parameters(
    model: &ScientificModel,
    request: &HeldParameterRequest,
) -> Result<HeldParameters> {
    request.validate()?;

    let structural_ids: BTreeSet<&SemanticId> = model
        .parameters
        .iter()
        .filter(|p| p.role == ParameterRole::Structural)
        .map(|p| &p.id)
        .collect();
    let residual_ids: BTreeSet<&SemanticId> = model
        .parameters
        .iter()
        .filter(|p| p.role == ParameterRole::Residual)
        .map(|p| &p.id)
        .collect();
    let covariate_mean_ids: BTreeSet<&SemanticId> = model
        .parameters
        .iter()
        .filter(|p| p.role == ParameterRole::CovariateMean)
        .map(|p| &p.id)
        .collect();
    // A categorical FREM shift (issue #302) of a continuous covariate's coordinate, as against a
    // response effect's.
    let coordinate_effects: BTreeSet<&SemanticId> = model
        .frem
        .iter()
        .flat_map(|frem| frem.covariates.iter().map(|c| &c.effect))
        .collect();
    let mut coordinate_shift_ids: BTreeSet<&SemanticId> = BTreeSet::new();
    let mut response_shift_ids: BTreeSet<&SemanticId> = BTreeSet::new();
    if let Some(frem) = &model.frem {
        let main = frem.categorical.iter().flat_map(|c| match &c.model {
            crate::frem_categorical::FremCategoricalModel::GeneralLocation { shifts } => {
                shifts.iter().map(|s| &s.parameters).collect::<Vec<_>>()
            }
            crate::frem_categorical::FremCategoricalModel::Threshold { .. } => Vec::new(),
        });
        let interactions = frem
            .interactions
            .iter()
            .flat_map(|i| i.shifts.iter().map(|s| &s.parameters));
        for parameters in main.chain(interactions) {
            for (target, id) in parameters {
                if coordinate_effects.contains(target) {
                    coordinate_shift_ids.insert(id);
                } else {
                    response_shift_ids.insert(id);
                }
            }
        }
    }
    let cell_logit_ids: BTreeSet<&SemanticId> = model
        .parameters
        .iter()
        .filter(|p| p.role == ParameterRole::CovariateCellLogit)
        .map(|p| &p.id)
        .collect();
    let mut held_logits: BTreeSet<&SemanticId> = BTreeSet::new();
    // Each ordinal covariate's thresholds (issue #302).
    let threshold_groups: Vec<Vec<&SemanticId>> = model
        .frem
        .iter()
        .flat_map(|frem| frem.categorical.iter())
        .filter_map(|c| match &c.model {
            crate::frem_categorical::FremCategoricalModel::Threshold { thresholds, .. } => {
                Some(thresholds.iter().collect())
            }
            crate::frem_categorical::FremCategoricalModel::GeneralLocation { .. } => None,
        })
        .collect();

    let mut resolved = HeldParameters::default();
    let mut claimed_scalar: BTreeSet<SemanticId> = BTreeSet::new();
    let mut claimed_effect: BTreeSet<SemanticId> = BTreeSet::new();
    // Effect pairs held as cells (issue #209), by block, to keep each pair once and to keep every
    // cell out of a held group.
    let mut claimed_cells: BTreeSet<(SemanticId, SemanticId, SemanticId)> = BTreeSet::new();

    for target in &request.held {
        match target {
            HeldTarget::Parameter { id } => {
                if !claimed_scalar.insert(id.clone()) {
                    return Err(MantraError::Validation(format!(
                        "held-parameter request names {} more than once",
                        id.0
                    )));
                }
                if let Some(relation) = model
                    .parameter_relations
                    .iter()
                    .find(|relation| relation.block.is_none() && relation.dependent.contains(id))
                {
                    return Err(MantraError::Validation(format!(
                        "held-parameter request names {}, the dependent of parameter relation {} \
                         (issue #98): it is no coordinate; hold its source{}",
                        id.0,
                        relation.id.0,
                        relation
                            .auxiliary
                            .as_ref()
                            .map(|auxiliary| format!(" or its auxiliary {}", auxiliary.0))
                            .unwrap_or_default()
                    )));
                }
                if structural_ids.contains(id) {
                    resolved.structural.insert(id.clone());
                } else if residual_ids.contains(id) {
                    resolved.residual.insert(id.clone());
                } else if covariate_mean_ids.contains(id) {
                    resolved.covariate_mean.insert(id.clone());
                } else if response_shift_ids.contains(id) {
                    resolved.structural.insert(id.clone());
                } else if coordinate_shift_ids.contains(id) {
                    resolved.covariate_level_shift.insert(id.clone());
                } else if cell_logit_ids.contains(id) {
                    held_logits.insert(id);
                } else if threshold_groups.iter().any(|group| group.contains(&id)) {
                    resolved.covariate_threshold.insert(id.clone());
                } else {
                    return Err(MantraError::Validation(format!(
                        "held-parameter request names {}, which is not a structural or residual parameter of this model",
                        id.0
                    )));
                }
            }
            HeldTarget::CovarianceCell { block, effects }
            | HeldTarget::CorrelationCell { block, effects } => {
                let correlation = matches!(target, HeldTarget::CorrelationCell { .. });
                let random_effect_block = model
                    .random_effects
                    .iter()
                    .find(|b| b.id == *block)
                    .ok_or_else(|| {
                        MantraError::Validation(format!(
                            "held-parameter request names random-effect block {}, which this model does not declare",
                            block.0
                        ))
                    })?;
                if !random_effect_block.level.is_subject()
                    && random_effect_block.structure.is_some()
                {
                    return Err(MantraError::Unsupported(format!(
                        "held covariance cell on block {}: an occasion- or period-level block with \
                         a declared structure has no chart for a cell (issue #325)",
                        block.0
                    )));
                }
                if let Some(effect) = model
                    .frem
                    .as_ref()
                    .filter(|_| random_effect_block.level.is_subject())
                    .and_then(|frem| {
                        effects
                            .iter()
                            .find(|effect| frem.covariates.iter().any(|c| c.effect == **effect))
                    })
                {
                    return Err(MantraError::Unsupported(format!(
                        "held covariance cell names FREM covariate coordinate {}; the FREM \
                         block's covariate rows are not Omega cells and cannot be held",
                        effect.0
                    )));
                }
                let response_view = model
                    .frem
                    .as_ref()
                    .filter(|_| random_effect_block.level.is_subject())
                    .map(|frem| crate::frem::response_view(random_effect_block, frem));
                let cell = resolve_held_cell(
                    response_view.as_ref().unwrap_or(random_effect_block),
                    effects,
                    &model.parameter_relations,
                    correlation,
                )?;
                let key = (
                    block.clone(),
                    effects[0].clone().min(effects[1].clone()),
                    effects[0].clone().max(effects[1].clone()),
                );
                if !claimed_cells.insert(key) {
                    return Err(MantraError::Validation(format!(
                        "held-parameter request holds the covariance of {} and {} more than once",
                        effects[0].0, effects[1].0
                    )));
                }
                match &random_effect_block.level {
                    RandomEffectLevel::Subject => resolved.omega_cells.push(cell),
                    RandomEffectLevel::Occasion(_) | RandomEffectLevel::InferredOccasion(_) => {
                        resolved.pi_cells.push(cell)
                    }
                    RandomEffectLevel::Period(_) => resolved.rho_cells.push(cell),
                    RandomEffectLevel::Group { .. } => resolved
                        .group
                        .entry(group_tier_of(model, &random_effect_block.id))
                        .or_default()
                        .cells
                        .push(cell),
                }
            }
            HeldTarget::RandomEffectGroup { block, effects } => {
                let random_effect_block = model
                    .random_effects
                    .iter()
                    .find(|b| b.id == *block)
                    .ok_or_else(|| {
                        MantraError::Validation(format!(
                            "held-parameter request names random-effect block {}, which this model does not declare",
                            block.0
                        ))
                    })?;
                // A FREM block's Omega is its response block (issue #212): a held group is
                // resolved against that, and a covariate coordinate is no Omega effect to hold.
                let response_view = match (&model.frem, random_effect_block.level.is_subject()) {
                    (Some(frem), true) => {
                        if let Some(effect) = effects
                            .iter()
                            .find(|effect| frem.covariates.iter().any(|c| c.effect == **effect))
                        {
                            return Err(MantraError::Unsupported(format!(
                                "held random-effect group names FREM covariate coordinate {};                                  the FREM block's covariate rows are not Omega cells and cannot                                  be held yet — hold the covariate's mean parameter, or the                                  response effects' groups, instead",
                                effect.0
                            )));
                        }
                        Some(crate::frem::response_view(random_effect_block, frem))
                    }
                    _ => None,
                };
                let group = resolve_held_group(
                    response_view.as_ref().unwrap_or(random_effect_block),
                    effects,
                    &mut claimed_effect,
                    &model.parameter_relations,
                )?;
                match &random_effect_block.level {
                    RandomEffectLevel::Subject => resolved.omega.push(group),
                    RandomEffectLevel::Occasion(_) | RandomEffectLevel::InferredOccasion(_) => {
                        resolved.pi.push(group)
                    }
                    // Issue #81 Stage 2a phase 5e: held-Rho support, mirroring held-Pi exactly.
                    RandomEffectLevel::Period(_) => resolved.rho.push(group),
                    RandomEffectLevel::Group { .. } => resolved
                        .group
                        .entry(group_tier_of(model, &random_effect_block.id))
                        .or_default()
                        .groups
                        .push(group),
                }
            }
        }
    }

    // A cell is a coordinate-by-coordinate slice of the free block; an effect already held as a
    // group is no part of it (issue #209). The same on each level that holds one (issue #325).
    let mut tiers: Vec<(TierKey, &RandomEffectBlock)> = Vec::new();
    let mut group_position = 0;
    for block in &model.random_effects {
        match &block.level {
            RandomEffectLevel::Subject => {
                if !tiers.iter().any(|(key, _)| *key == TierKey::Omega) {
                    tiers.push((TierKey::Omega, block));
                }
            }
            RandomEffectLevel::Occasion(_) | RandomEffectLevel::InferredOccasion(_) => {
                if !tiers.iter().any(|(key, _)| *key == TierKey::Pi) {
                    tiers.push((TierKey::Pi, block));
                }
            }
            RandomEffectLevel::Period(_) => {
                if !tiers.iter().any(|(key, _)| *key == TierKey::Rho) {
                    tiers.push((TierKey::Rho, block));
                }
            }
            RandomEffectLevel::Group { .. } => {
                tiers.push((TierKey::Group(group_position), block));
                group_position += 1;
            }
        }
    }
    let keys: Vec<TierKey> = tiers.iter().map(|(key, _)| *key).collect();
    let mut reorders: Vec<(TierKey, Vec<usize>)> = Vec::new();
    for (key, block) in tiers {
        let (cells, groups) = {
            let (cells, groups) = resolved.tier(key);
            (cells.to_vec(), groups.to_vec())
        };
        let (cells, groups) = (cells.as_slice(), groups.as_slice());
        for cell in cells {
            let inside = groups
                .iter()
                .find(|group| group.indices.contains(&cell.i) || group.indices.contains(&cell.j));
            if inside.is_some() {
                return Err(MantraError::Validation(format!(
                    "held-parameter request holds a covariance cell of block {} and also a held \
                     group containing one of its effects; a held group already fixes every cell of \
                     its rows (issue #209)",
                    block.id.0
                )));
            }
        }
        if cells.iter().any(|cell| cell.correlation) {
            // Every held correlation of the block shares one effect, which goes first in its group
            // (issue #325): the pair's second effect is the group's first, the first-column closed
            // form. The group is the declared structure's group of the first pair's effects, and
            // the first effect of it that is a coordinate of the chart is where the shared effect
            // goes; a held group's effects are no part of the free block.
            let correlated: Vec<&CompiledHeldCell> =
                cells.iter().filter(|cell| cell.correlation).collect();
            let mut hubs: BTreeSet<usize> = [correlated[0].i, correlated[0].j].into();
            for cell in &correlated[1..] {
                hubs.retain(|&effect| effect == cell.i || effect == cell.j);
            }
            let Some(&shared) = hubs.iter().next() else {
                return Err(MantraError::Validation(format!(
                    "held correlations of block {} do not share an effect: only one effect can be the \
                     first of its group, which is what a held correlation's chart needs (issue \
                     #325); hold them one effect at a time, or hold the covariances",
                    block.id.0
                )));
            };
            let held_effect = |index: usize| groups.iter().any(|g| g.indices.contains(&index));
            let group: Vec<usize> = match &block.structure {
                Some(crate::CovarianceStructure::BlockDiagonal { blocks }) => blocks
                    .iter()
                    .find(|group| group.contains(&block.effects[shared]))
                    .map(|group| {
                        group
                            .iter()
                            .filter_map(|id| block.effects.iter().position(|e| e == id))
                            .collect()
                    })
                    .unwrap_or_default(),
                None => (0..block.effects.len()).collect(),
            };
            let first = group
                .iter()
                .copied()
                .filter(|&k| !held_effect(k))
                .min()
                .expect("the shared effect is a free member of its group");
            // Where the pair has two candidates, the one already first needs no move.
            let shared = if hubs.contains(&first) { first } else { shared };
            if shared != first {
                if model.frem.is_some() && block.level.is_subject() {
                    return Err(MantraError::Unsupported(format!(
                        "held correlation of block {}: its effects would be reordered, which a \
                         FREM plan's joint block does not allow; declare the shared effect first \
                         (issue #325)",
                        block.id.0
                    )));
                }
                if model.population_mixture.as_ref().is_some_and(|mixture| {
                    mixture.classes.iter().any(|class| {
                        class
                            .random_effect_covariance_overrides
                            .contains_key(&block.id)
                            || class
                                .random_effect_covariance_cholesky_overrides
                                .contains_key(&block.id)
                    })
                }) {
                    return Err(MantraError::Unsupported(format!(
                        "held correlation of block {}: its effects would be reordered, and a mixture \
                         class overrides its covariance by position; declare the shared effect first \
                         (issue #325)",
                        block.id.0
                    )));
                }
                let mut order: Vec<usize> = (0..block.effects.len()).collect();
                order.swap(first, shared);
                reorders.push((key, order));
            }
        }
    }
    for (key, order) in reorders {
        let (cells, groups) = resolved.tier_mut(key);
        let mut new_of = vec![0; order.len()];
        for (new, &old) in order.iter().enumerate() {
            new_of[old] = new;
        }
        for cell in cells.iter_mut() {
            let (a, b) = (new_of[cell.i], new_of[cell.j]);
            (cell.i, cell.j) = (a.max(b), a.min(b));
        }
        cells.sort_by_key(|cell| (cell.i, cell.j));
        for group in groups.iter_mut() {
            for index in group.indices.iter_mut() {
                *index = new_of[*index];
            }
            group.indices.sort_unstable();
        }
        let block = tiers_block(model, key).expect("a reordered tier has its block");
        resolved.reorders.push(BlockReorder {
            block: block.id.clone(),
            order,
        });
    }
    // A correlation's factor entry reads the whole of its row, and a covariance cell reads the entries to
    // its left in its own row: held in one row each would wait on the other (issue #325). Rows are the
    // final ones, after any reorder.
    for key in keys {
        let (cells, _) = resolved.tier(key);
        let conflict = cells.iter().any(|corr| {
            corr.correlation
                && cells
                    .iter()
                    .any(|cell| !cell.correlation && cell.i == corr.i)
        });
        if conflict {
            let block = tiers_block(model, key).expect("a tier with cells has its block");
            return Err(MantraError::Validation(format!(
                "held-parameter request holds a correlation and a covariance cell in one row of \
                 block {}: the correlation's factor entry reads the whole of its row, which the \
                 cell solves in turn; hold them in different rows (a different pair of effects), \
                 or hold the covariances (issue #325)",
                block.id.0
            )));
        }
    }
    if !held_logits.is_empty() {
        if held_logits.len() != cell_logit_ids.len() {
            return Err(MantraError::Unsupported(format!(
                "held-parameter request holds {} of the FREM cell table's {} logits; the cell \
                 probabilities are one simplex, so its logits are held all together or not at \
                 all (issue #302)",
                held_logits.len(),
                cell_logit_ids.len()
            )));
        }
        resolved.cell_logits = true;
    }
    for group in &threshold_groups {
        let held = group
            .iter()
            .filter(|id| resolved.covariate_threshold.contains(**id))
            .count();
        if held != 0 && held != group.len() {
            return Err(MantraError::Unsupported(format!(
                "held-parameter request holds {held} of an ordinal FREM covariate's {} \
                 thresholds; they are one chart, so they are held all together or not at all \
                 (issue #302)",
                group.len()
            )));
        }
    }
    Ok(resolved)
}

/// An error where `id` is tied in `block` by `same` or a #98 relation: holding and tying are
/// mutually exclusive for one effect.
fn refuse_tied_effect(
    block: &RandomEffectBlock,
    id: &SemanticId,
    relations: &[crate::parameter_relations::ParameterRelation],
) -> Result<()> {
    for same_group in &block.same {
        let touches = |ids: &[SemanticId]| ids.iter().any(|x| x == id);
        if touches(&same_group.source) || same_group.replicas.iter().any(|r| touches(r)) {
            return Err(MantraError::Validation(format!(
                "held-parameter request names effect {}, which block {} already ties via `same`; holding and tying are mutually exclusive for one effect",
                id.0, block.id.0
            )));
        }
    }
    // A relation between effects (issue #98) ties its members as `same` does.
    if let Some(relation) = relations.iter().find(|relation| {
        relation.block.as_ref() == Some(&block.id)
            && (relation.dependent.contains(id) || relation.source.contains(id))
    }) {
        return Err(MantraError::Validation(format!(
            "held-parameter request names effect {}, a member of parameter relation {}; \
             holding and relating are mutually exclusive for one effect (hold its auxiliary \
             {} to fix the scale)",
            id.0,
            relation.id.0,
            relation
                .auxiliary
                .as_ref()
                .map(|a| a.0.as_str())
                .unwrap_or("")
        )));
    }
    Ok(())
}

/// Resolves one held covariance cell (issue #209) against `block`: both effects its own, neither
/// tied by `same` or a relation, in one group of a declared block-diagonal structure (a cell
/// across two groups is a structural zero, never held), a nonzero declared variance each, and a
/// declared value the covariance can hold, `|c| < sqrt(v_i v_j)`.
impl ScientificModel {
    /// This model with each random-effect block's effects in the order `base` declares them
    /// (issue #325): a fit that held a correlation beside a later column ran in a reordered plan, and
    /// its model lists the shared effect first. Covariance and declared factor go with the effects;
    /// a block that names other effects than `base`'s is left as it is.
    pub fn in_effect_order_of(&self, base: &ScientificModel) -> Result<ScientificModel> {
        let mut model = self.clone();
        for expected in &base.random_effects {
            let Some(block) = model.random_effects.iter().find(|b| b.id == expected.id) else {
                continue;
            };
            if block.effects == expected.effects {
                continue;
            }
            let order: Option<Vec<usize>> = expected
                .effects
                .iter()
                .map(|id| block.effects.iter().position(|effect| effect == id))
                .collect();
            let Some(order) = order.filter(|order| order.len() == block.effects.len()) else {
                continue;
            };
            reorder_block_effects(
                &mut model,
                &BlockReorder {
                    block: expected.id.clone(),
                    order,
                },
            )?;
        }
        Ok(model)
    }
}

/// `model` with the effects of `reorder.block` in the order `reorder.order` gives (`order[new] =
/// old`), its covariance and declared factor permuted with them (issue #325). The factor of the
/// reordered matrix is the one the declared factor makes by an orthogonal decomposition of its
/// rows, never a re-factoring of the product.
fn reorder_block_effects(model: &mut ScientificModel, reorder: &BlockReorder) -> Result<()> {
    let block = model
        .random_effects
        .iter_mut()
        .find(|block| block.id == reorder.block)
        .ok_or_else(|| {
            MantraError::Validation(format!(
                "no random-effect block {} to reorder",
                reorder.block.0
            ))
        })?;
    let order = &reorder.order;
    if order.len() != block.effects.len() {
        return Err(MantraError::Validation(format!(
            "a reorder of {} effects for block {}, which has {}",
            order.len(),
            block.id.0,
            block.effects.len()
        )));
    }
    let effects: Vec<SemanticId> = order.iter().map(|&k| block.effects[k].clone()).collect();
    let covariance: Vec<Vec<f64>> = order
        .iter()
        .map(|&r| order.iter().map(|&c| block.covariance[r][c]).collect())
        .collect();
    let factor = block
        .covariance_cholesky
        .as_ref()
        .map(|lower| crate::prior_factors::principal_sub_block_factor(lower, order))
        .transpose()?;
    block.effects = effects;
    block.covariance = covariance;
    block.covariance_cholesky = factor;
    Ok(())
}

fn resolve_held_cell(
    block: &RandomEffectBlock,
    effects: &[SemanticId; 2],
    relations: &[crate::parameter_relations::ParameterRelation],
    correlation: bool,
) -> Result<CompiledHeldCell> {
    let mut at = [0usize; 2];
    for (slot, id) in effects.iter().enumerate() {
        at[slot] = block
            .effects
            .iter()
            .position(|effect| effect == id)
            .ok_or_else(|| {
                MantraError::Validation(format!(
                    "held covariance cell names {}, which is not one of block {}'s own effects",
                    id.0, block.id.0
                ))
            })?;
        refuse_tied_effect(block, id, relations)?;
    }
    if let Some(crate::CovarianceStructure::BlockDiagonal { blocks }) = &block.structure {
        if !blocks
            .iter()
            .any(|group| group.contains(&effects[0]) && group.contains(&effects[1]))
        {
            return Err(MantraError::Validation(format!(
                "held covariance cell of {} and {} lies across two groups of block {}'s \
                 block-diagonal structure, where the covariance is a structural zero and is \
                 never estimated",
                effects[0].0, effects[1].0, block.id.0
            )));
        }
    }
    let (i, j) = (at[0].max(at[1]), at[0].min(at[1]));
    let (vi, vj) = (block.covariance[i][i], block.covariance[j][j]);
    if vi <= 0.0 || vj <= 0.0 {
        return Err(MantraError::Validation(format!(
            "held covariance cell of {} and {} needs a positive declared variance for each; \
             hold the zero-variance effect's group instead",
            effects[0].0, effects[1].0
        )));
    }
    let value = block.covariance[i][j];
    if correlation {
        // The correlation of the declared covariance (issue #325), the number held.
        if !value.is_finite() || value * value >= vi * vj {
            return Err(MantraError::Validation(format!(
                "held correlation of {} and {} is declared by the covariance {value} against \
                 variances {vi} and {vj}, which is not a positive definite pair",
                effects[0].0, effects[1].0
            )));
        }
        return Ok(CompiledHeldCell {
            i,
            j,
            value: value / (vi * vj).sqrt(),
            correlation: true,
        });
    }
    if !value.is_finite() || value * value >= vi * vj {
        return Err(MantraError::Validation(format!(
            "held covariance cell of {} and {} is {value} against variances {vi} and {vj}, which \
             is not a positive definite pair",
            effects[0].0, effects[1].0
        )));
    }
    Ok(CompiledHeldCell {
        i,
        j,
        value,
        correlation: false,
    })
}

fn resolve_held_group(
    block: &RandomEffectBlock,
    effects: &[SemanticId],
    claimed_effect: &mut BTreeSet<SemanticId>,
    relations: &[crate::parameter_relations::ParameterRelation],
) -> Result<CompiledHeldGroup> {
    let index_of: BTreeMap<&SemanticId, usize> = block
        .effects
        .iter()
        .enumerate()
        .map(|(index, id)| (id, index))
        .collect();

    let mut indices = Vec::with_capacity(effects.len());
    for id in effects {
        let index = *index_of.get(id).ok_or_else(|| {
            MantraError::Validation(format!(
                "held random-effect group names {}, which is not one of block {}'s own effects",
                id.0, block.id.0
            ))
        })?;
        if !claimed_effect.insert(id.clone()) {
            return Err(MantraError::Validation(format!(
                "held-parameter request names effect {} more than once across all held groups",
                id.0
            )));
        }
        refuse_tied_effect(block, id, relations)?;
        indices.push(index);
    }

    // Cross-covariance to everything outside this group must already be exactly zero.
    for (position, &i) in indices.iter().enumerate() {
        for (other_position, other_id) in block.effects.iter().enumerate() {
            if indices.contains(&other_position) {
                continue;
            }
            let uncorrelated = |cell: f64| {
                crate::covariance_cells_agree(
                    cell,
                    0.0,
                    block.covariance[i][i],
                    block.covariance[other_position][other_position],
                )
            };
            if !uncorrelated(block.covariance[i][other_position])
                || !uncorrelated(block.covariance[other_position][i])
            {
                return Err(MantraError::Validation(format!(
                    "held random-effect group effect {} must have exactly zero covariance with effect {}, which is outside the held group",
                    effects[position].0, other_id.0
                )));
            }
        }
    }

    let diagonal_zero: Vec<bool> = indices
        .iter()
        .map(|&i| block.covariance[i][i] == 0.0)
        .collect();
    let zero = if diagonal_zero.iter().all(|&z| z) {
        true
    } else if diagonal_zero.iter().any(|&z| z) {
        return Err(MantraError::Validation(format!(
            "held random-effect group on block {} mixes exactly-zero and nonzero declared variance across its effects; declare separate groups instead",
            block.id.0
        )));
    } else {
        false
    };

    Ok(CompiledHeldGroup { indices, zero })
}

impl ExecutableModelPlan {
    /// Applies a resolved [`HeldParameters`] to this plan. A lightweight annotation, not a
    /// recompile — held parameters never change `self.model` or its declared values, only which
    /// coordinates the fitting chart and the eta-prior machinery treat as free. Rejects index
    /// bounds/overlap with `omega_replicas` that `resolve_held_parameters` should already have
    /// prevented, as a defense-in-depth invariant check.
    pub fn with_held_parameters(&self, held: &HeldParameters) -> Result<Self> {
        // A held correlation beside a later column is held in the order that puts its shared effect
        // first (issue #325): the plan is recompiled in that order, and the indices the hold carries
        // are already in it.
        if !held.reorders.is_empty() {
            let mut model = self.model.clone();
            for reorder in &held.reorders {
                reorder_block_effects(&mut model, reorder)?;
            }
            let reordered = self.recompile_carrying(model)?;
            let mut rest = held.clone();
            rest.reorders.clear();
            return reordered.with_held_parameters(&rest);
        }
        let eta_n = self.eta_dimension();
        for group in &held.omega {
            for &index in &group.indices {
                if index >= eta_n {
                    return Err(MantraError::Validation(
                        "held Omega group index out of bounds".into(),
                    ));
                }
            }
        }
        let replicated: BTreeSet<usize> = self
            .omega_replicas
            .iter()
            .flat_map(|r| r.replica_indices.iter().copied())
            .collect();
        if held
            .omega
            .iter()
            .flat_map(|g| g.indices.iter())
            .any(|index| replicated.contains(index))
        {
            return Err(MantraError::Validation(
                "held Omega group overlaps a `same`-replicated index".into(),
            ));
        }
        for cell in &held.omega_cells {
            if cell.i >= eta_n || cell.j >= cell.i {
                return Err(MantraError::Validation(
                    "held Omega cell index out of bounds".into(),
                ));
            }
            if replicated.contains(&cell.i) || replicated.contains(&cell.j) {
                return Err(MantraError::Validation(
                    "held Omega cell overlaps a `same`-replicated index".into(),
                ));
            }
        }
        let kappa_n = self.kappa_dimension();
        for group in &held.pi {
            for &index in &group.indices {
                if index >= kappa_n {
                    return Err(MantraError::Validation(
                        "held Pi group index out of bounds".into(),
                    ));
                }
            }
        }
        let period_n = self.period_dimension();
        for group in &held.rho {
            for &index in &group.indices {
                if index >= period_n {
                    return Err(MantraError::Validation(
                        "held Rho group index out of bounds".into(),
                    ));
                }
            }
        }
        for (&tier, tier_held) in &held.group {
            let Some(compiled) = self.group_chain.get(tier) else {
                return Err(MantraError::Validation(format!(
                    "held group tier {tier} is out of range for a group chain of length {}",
                    self.group_chain.len()
                )));
            };
            let width = compiled.group_effect_ids.len();
            if tier_held
                .groups
                .iter()
                .any(|group| group.indices.iter().any(|&index| index >= width))
                || tier_held
                    .cells
                    .iter()
                    .any(|cell| cell.i >= width || cell.j >= cell.i)
            {
                return Err(MantraError::Validation(format!(
                    "a held index of group tier {tier} is out of bounds"
                )));
            }
        }
        // Issue #216: a trajectory with no random effects is estimated only through its
        // population parameters, so holding every one of them leaves a known function of time
        // whose "measurements" would score nothing about the trajectory.
        for trajectory in &self.frem_trajectories {
            if trajectory.effects.is_empty()
                && trajectory
                    .parameters
                    .iter()
                    .all(|id| held.structural.contains(id))
            {
                return Err(MantraError::Validation(format!(
                    "FREM trajectory of {} has no random effects, and the request holds every \
                     population parameter it reads ({}); a trajectory with nothing to estimate \
                     is a known function of time",
                    trajectory.covariate.0,
                    trajectory
                        .parameters
                        .iter()
                        .map(|id| id.0.as_str())
                        .collect::<Vec<_>>()
                        .join(", ")
                )));
            }
        }
        let mut plan = self.clone();
        // Issue #320: a held structural parameter is not a coordinate of the held plan. Seeding
        // makes every parameter outside `fixed_parameter_ids` a constant at its declared value, so
        // no derivative jet carries it; the chart scale over `[fixed; residual]` loses its entry.
        if let Some(scale) = &plan.chart_scale {
            let mut kept = Vec::with_capacity(scale.len());
            for (id, &value) in plan.fixed_parameter_ids.iter().zip(scale) {
                if !held.structural.contains(id) {
                    kept.push(value);
                }
            }
            kept.extend_from_slice(&scale[plan.fixed_parameter_ids.len()..]);
            plan.chart_scale = Some(kept);
        }
        plan.fixed_parameter_ids
            .retain(|id| !held.structural.contains(id));
        plan.held_fixed_parameter_ids = held.structural.clone();
        plan.held_residual_parameter_ids = held.residual.clone();
        plan.omega_held = held.omega.clone();
        plan.omega_held_cells = held.omega_cells.clone();
        plan.pi_held = held.pi.clone();
        plan.pi_held_cells = held.pi_cells.clone();
        plan.rho_held = held.rho.clone();
        plan.rho_held_cells = held.rho_cells.clone();
        plan.group_held = held.group.clone();
        if !held.covariate_mean.is_empty()
            || !held.covariate_level_shift.is_empty()
            || held.cell_logits
            || !held.covariate_threshold.is_empty()
        {
            if plan.frem.is_none() {
                return Err(MantraError::Validation(
                    "held covariate means, shifts or cell logits need a FREM plan".into(),
                ));
            }
            plan.hold_frem_means(&held.covariate_mean);
            plan.hold_frem_shifts(&held.covariate_level_shift);
            plan.hold_frem_thresholds(&held.covariate_threshold);
            if held.cell_logits {
                plan.hold_frem_cell_logits();
            }
        }
        Ok(plan)
    }

    /// Copies this plan's own held-parameter annotations
    /// (`held_fixed_parameter_ids`/`held_residual_parameter_ids`/`omega_held`/`pi_held`) onto a
    /// freshly recompiled sibling plan. **Required** at every `with_*` coordinate mutator that
    /// calls `model.compile()` (`with_fixed_coordinates`, `with_residual_log_coordinates`,
    /// `with_omega`, `with_pi`) — `compile()` always produces empty held fields (it has no
    /// held-parameter request to consult; holding is deliberately outside `ScientificModel`, see
    /// this module's own doc comment), so without this carry-over, a single fitting-coordinate
    /// update would silently drop every held declaration one iteration after
    /// `with_held_parameters` applied it. Indices/ids remain valid across the recompile because
    /// none of those four mutators change `random_effects[].effects`/`parameters[].id` order or
    /// membership — only declared *values*.
    /// Recompiles a model this plan's mutator has written values into and carries the held
    /// annotations across. A mutator moves sources and auxiliaries only, so the parameter
    /// relations' dependents (issue #98) are written from them first.
    pub(crate) fn recompile_carrying(&self, mut model: ScientificModel) -> Result<Self> {
        crate::parameter_relations::write_dependents(&mut model)?;
        Ok(self.carry_held_into(model.compile()?))
    }

    /// This plan at the values `model` declares, recompiled with everything this plan carries
    /// (held parameters, binding): how a checkpoint restores a plan from the package it stored
    /// (issue #304). `model` must declare this plan's parameters and random effects in its
    /// order, values aside; another model is refused.
    pub fn with_model_values(&self, model: ScientificModel) -> Result<Self> {
        let ids = |m: &ScientificModel| {
            m.parameters
                .iter()
                .map(|p| p.id.clone())
                .collect::<Vec<_>>()
        };
        let effects = |m: &ScientificModel| {
            m.random_effects
                .iter()
                .map(|block| block.effects.clone())
                .collect::<Vec<_>>()
        };
        if ids(&model) != ids(&self.model) || effects(&model) != effects(&self.model) {
            return Err(MantraError::Validation(
                "a stored model with other parameters or random effects cannot restore this plan"
                    .into(),
            ));
        }
        self.recompile_carrying(model)
    }

    pub(crate) fn carry_held_into(&self, mut recompiled: Self) -> Self {
        recompiled.held_fixed_parameter_ids = self.held_fixed_parameter_ids.clone();
        // Issue #320: and a held parameter stays out of the coordinates.
        recompiled
            .fixed_parameter_ids
            .retain(|id| !self.held_fixed_parameter_ids.contains(id));
        recompiled.held_residual_parameter_ids = self.held_residual_parameter_ids.clone();
        recompiled.omega_held = self.omega_held.clone();
        recompiled.omega_held_cells = self.omega_held_cells.clone();
        recompiled.pi_held = self.pi_held.clone();
        recompiled.pi_held_cells = self.pi_held_cells.clone();
        recompiled.rho_held = self.rho_held.clone();
        recompiled.rho_held_cells = self.rho_held_cells.clone();
        recompiled.group_held = self.group_held.clone();
        // A fresh `model.compile()` always starts with no resolved covariates (issue #60, Stage
        // 1) — carry the subject's own values across, exactly like the held-parameter fields
        // above, so a perturbed-coordinate plan built from `with_fixed_coordinates`/
        // `with_fixed_log_coordinates` (used by every finite-difference/uncertainty caller) still
        // resolves the same covariate a caller already bound via `with_covariates`.
        //
        // The whole binding is carried, not the covariate map alone (issue #17): the mixture class
        // an evaluation pass is bound to (`with_mixture_class`) is dropped by a fresh `compile()`
        // in exactly the same way, and a class-bound plan that then took a coordinate update
        // failed on its class's unresolved equality leaf. Whatever a binding gains later is
        // carried here without this list being edited.
        recompiled.binding = self.binding.clone();
        // The two analysis-only settings of a plan outlive a recompile for the same reason: a
        // chart scale is laid out over coordinates whose count and order a value update never
        // changes, and decision seeds are laid out over dose records, which the model does not
        // own. Dropping the first is silent: `None` is a scale of one.
        recompiled.chart_scale = self.chart_scale.clone();
        recompiled.decision_seeds = self.decision_seeds.clone();
        // Same reasoning for a series-backed covariate id's binding (issue #60, Stage 2): the
        // *id -> series* mapping, not a value, but equally dropped by a fresh `compile()` and
        // equally needed by every finite-difference/uncertainty caller downstream.
        recompiled.series_backed_covariates = self.series_backed_covariates.clone();
        // Same reasoning again for the categorical sibling (issue #187 Stage 3 follow-up) and the
        // marker item (issue #187 Stage 3's marker item): both are binding-time classifications a
        // fresh `compile()` equally drops, and both are equally needed by every subsequent
        // per-subject bind (`bind_subject_covariates`'s has_covariate_occurred_series default-0.0
        // seeding, and `merged_series_breakpoints`'s per-segment resolution for either kind) —
        // without this, a `mantra fit` optimizer step (which recompiles through exactly this path
        // via `with_free_fixed_coordinates`) silently loses every series-backed categorical or
        // marker covariate's binding on its very first iteration, surfacing as "unresolved fixed
        // parameter or covariate" for a subject with no other value to fall back on (issue #187,
        // Stage 3's remaining item — caught building this capability's validation evidence, not by
        // any test at the time #220/#221 shipped).
        recompiled.series_backed_categorical_covariates =
            self.series_backed_categorical_covariates.clone();
        recompiled.has_covariate_occurred_series = self.has_covariate_occurred_series.clone();
        // Which FREM means a request holds (issue #212) is an annotation like the groups above.
        if let (Some(old), Some(new)) = (&self.frem, &mut recompiled.frem) {
            new.held_means.clone_from(&old.held_means);
            new.held_thresholds.clone_from(&old.held_thresholds);
            // And which categorical shifts (issue #302) it holds.
            if let (Some(old), Some(new)) = (&old.categories, &mut new.categories) {
                new.held_shifts.clone_from(&old.held_shifts);
            }
            // As are the recorded-unit scales a population's declarations gave.
            for (new, old) in new.covariates.iter_mut().zip(&old.covariates) {
                new.recorded_scale = old.recorded_scale;
            }
        }
        // Held cell logits (issue #302) fix the cell table's weights, which a fresh `compile()`
        // synthesizes as fitted again.
        if self
            .frem
            .as_ref()
            .is_some_and(|block| block.categories.is_some())
            && self
                .population_mixture
                .as_ref()
                .is_some_and(|m| matches!(m.weights, crate::MixtureWeights::Fixed { .. }))
        {
            recompiled.hold_frem_cell_logits();
        }
        // The execution backend a plan was set to (`with_mammillary_backend`,
        // `with_generic_ode_backend`) outlives a value update too: a fresh `compile()` resolves the
        // default one again, and a fit of a plan forced onto the other backend silently ran the
        // default one from its first step on (found under issue #139). A value update never
        // changes the structure a backend was chosen or proved for.
        match (&self.kernel, &mut recompiled.kernel) {
            (
                CompiledComponent::MammillaryLinear(old),
                CompiledComponent::MammillaryLinear(new),
            ) => {
                new.backend = old.backend;
            }
            (CompiledComponent::GenericOde(old), CompiledComponent::GenericOde(new))
                if new.affine_state.form().is_some() =>
            {
                std::sync::Arc::make_mut(new).backend = old.backend;
            }
            _ => {}
        }
        recompiled
    }

    /// Every declared structural parameter, held or not, in declaration order (issue #320): what
    /// `fixed_parameter_ids` is on a plan that holds nothing. A report that lists every population
    /// parameter, each held one at its declared value, reads this; a derivative jet is laid out
    /// over `fixed_parameter_ids`, which on a held plan has no held parameter in it.
    ///
    /// A parameter relation's dependent (issue #98) is listed too: it is a declared parameter
    /// with a reported value, but no coordinate.
    pub fn declared_fixed_parameter_ids(&self) -> Vec<SemanticId> {
        if self.held_fixed_parameter_ids.is_empty() && self.parameter_relations.is_empty() {
            return self.fixed_parameter_ids.clone();
        }
        self.model
            .parameters
            .iter()
            .filter(|p| p.role == crate::ParameterRole::Structural)
            .map(|p| p.id.clone())
            .collect()
    }

    /// Positions into [`Self::declared_fixed_parameter_ids`] that are free (issue #320): where a
    /// report over every declared parameter finds each free one's coordinate, in
    /// `fixed_parameter_ids` order.
    pub fn free_declared_fixed_indices(&self) -> Vec<usize> {
        self.declared_fixed_parameter_ids()
            .iter()
            .enumerate()
            .filter(|(_, id)| self.fixed_parameter_ids.contains(*id))
            .filter(|(_, id)| !self.held_fixed_parameter_ids.contains(*id))
            .map(|(i, _)| i)
            .collect()
    }

    /// Whether `id` is the dependent of one of the plan's parameter relations (issue #98).
    pub fn is_relation_dependent(&self, id: &SemanticId) -> bool {
        self.parameter_relations
            .iter()
            .any(|relation| relation.dependents().any(|dependent| dependent == id))
    }

    /// The relation determining `id`, if it is a dependent (issue #98).
    pub fn relation_of(
        &self,
        id: &SemanticId,
    ) -> Option<&crate::parameter_relations::CompiledParameterRelation> {
        self.parameter_relations
            .iter()
            .find(|relation| relation.dependents().any(|dependent| dependent == id))
    }

    /// `fixed_parameter_ids`, minus every id `with_held_parameters` marked held. Declaration
    /// order preserved. Since issue #320 a held plan's `fixed_parameter_ids` has no held id in
    /// it, so this is that list; it stays the name a fitting-coordinate vector is built from.
    pub fn free_fixed_parameter_ids(&self) -> Vec<SemanticId> {
        self.fixed_parameter_ids
            .iter()
            .filter(|id| !self.held_fixed_parameter_ids.contains(id))
            .cloned()
            .collect()
    }

    /// `residual_parameter_ids()`, minus every id `with_held_parameters` marked held. Declaration
    /// order preserved.
    ///
    /// A residual relation's dependent (issue #98) is no coordinate either: its slot moves with its
    /// source and auxiliary.
    pub fn free_residual_parameter_ids(&self) -> Vec<SemanticId> {
        self.residual_parameter_ids()
            .into_iter()
            .filter(|id| !self.held_residual_parameter_ids.contains(id))
            .filter(|id| !self.is_residual_relation_dependent(id))
            .collect()
    }

    /// Positions into `fixed_parameter_ids` (the list every AD-jet consumer differentiates) that
    /// are free (issue #199). Since issue #320 a held plan's `fixed_parameter_ids` has no held id
    /// in it, so every position is free: a jet is as wide as the free coordinates, and a consumer
    /// selecting its free columns selects them all. A report over every declared parameter uses
    /// [`Self::free_declared_fixed_indices`] instead.
    pub fn free_fixed_indices(&self) -> Vec<usize> {
        (0..self.fixed_parameter_ids.len())
            .filter(|&i| {
                !self
                    .held_fixed_parameter_ids
                    .contains(&self.fixed_parameter_ids[i])
            })
            .collect()
    }

    /// The residual analogue of `free_fixed_indices` (issue #199): positions into
    /// `residual_parameter_ids()` that are free.
    pub fn free_residual_indices(&self) -> Vec<usize> {
        let ids = self.residual_parameter_ids();
        (0..ids.len())
            .filter(|&i| !self.held_residual_parameter_ids.contains(&ids[i]))
            .filter(|&i| !self.is_residual_relation_dependent(&ids[i]))
            .collect()
    }

    /// `fixed_coordinates()`, restricted to `free_fixed_parameter_ids()` — the structural block
    /// the *fitting* coordinate vector must be built from once any parameter is held (issue #199).
    /// Held parameters have no coordinate here at all, not merely a zeroed one: excluding a held
    /// id from the vector entirely, rather than including it and never stepping it, is what
    /// guarantees exact preservation through `ParameterDomain::to_coordinate`/`from_coordinate`'s
    /// round trip not being bit-exact in general.
    pub fn free_fixed_coordinates(&self) -> Vec<f64> {
        let full = self.fixed_coordinates();
        self.fixed_parameter_ids
            .iter()
            .zip(full)
            .filter(|(id, _)| !self.held_fixed_parameter_ids.contains(id))
            .map(|(_, coordinate)| coordinate)
            .collect()
    }

    /// `fixed_coordinate_labels()`, restricted to `free_fixed_parameter_ids()` (issue #199).
    pub fn free_fixed_coordinate_labels(&self) -> Vec<String> {
        self.free_fixed_parameter_ids()
            .iter()
            .map(|id| self.compiled_parameter_domain(id).coordinate_label(&id.0))
            .collect()
    }

    /// [`Self::fixed_chart_description`] over the free fixed parameters only, so a report over
    /// `free_fixed_coordinate_labels()` does not describe the chart of a held coordinate it omits
    /// (issue #61).
    pub fn free_fixed_chart_description(&self) -> String {
        self.chart_description(&self.free_fixed_parameter_ids())
    }

    /// `with_fixed_coordinates`, restricted to `free_fixed_parameter_ids()` (issue #199):
    /// `coordinates` must have exactly `free_fixed_parameter_ids().len()` entries, one per free
    /// structural parameter in that order; every held parameter's declared value is left
    /// completely untouched. Carries held annotations forward across the recompile
    /// (`carry_held_into`) — see that method's doc comment for why this is required, not optional.
    pub fn with_free_fixed_coordinates(&self, coordinates: &[f64]) -> Result<Self> {
        let mut model = self.model.clone();
        self.write_free_fixed_coordinates(&mut model, coordinates)?;
        self.at_written_values(model)
    }

    /// Writes `coordinates` (one per free fixed parameter) into `model`'s declared values: the
    /// write [`Self::with_free_fixed_coordinates`] recompiles after.
    pub(crate) fn write_free_fixed_coordinates(
        &self,
        model: &mut ScientificModel,
        coordinates: &[f64],
    ) -> Result<()> {
        let free_ids = self.free_fixed_parameter_ids();
        if coordinates.len() != free_ids.len() {
            return Err(MantraError::Validation(
                "free fixed-effect coordinate dimension mismatch".into(),
            ));
        }
        for (id, &coordinate) in free_ids.iter().zip(coordinates) {
            let parameter = model
                .parameters
                .iter_mut()
                .find(|parameter| parameter.id == *id)
                .ok_or_else(|| MantraError::Numerical("compiled parameter disappeared".into()))?;
            parameter.value = parameter.domain.from_coordinate(coordinate)?;
        }
        Ok(())
    }

    /// `residual_log_coordinates()`, restricted to `free_residual_parameter_ids()` (issue #199).
    /// Same "no coordinate at all for a held id" discipline as `free_fixed_coordinates`.
    pub fn free_residual_log_coordinates(&self) -> Vec<f64> {
        let full = self.residual_log_coordinates();
        self.residual_parameter_ids()
            .into_iter()
            .zip(full)
            .filter(|(id, _)| !self.held_residual_parameter_ids.contains(id))
            .filter(|(id, _)| !self.is_residual_relation_dependent(id))
            .map(|(_, coordinate)| coordinate)
            .collect()
    }

    /// `residual_coordinate_labels()`, restricted to `free_residual_parameter_ids()` (issue #199).
    pub fn free_residual_coordinate_labels(&self) -> Vec<String> {
        self.free_residual_parameter_ids()
            .iter()
            .map(|id| self.residual_coordinate_domain(id).coordinate_label(&id.0))
            .collect()
    }

    /// `with_residual_log_coordinates`, restricted to `free_residual_parameter_ids()` (issue
    /// #199); see `with_free_fixed_coordinates`'s doc comment for the same discipline.
    pub fn with_free_residual_log_coordinates(&self, coordinates: &[f64]) -> Result<Self> {
        let mut model = self.model.clone();
        self.write_free_residual_log_coordinates(&mut model, coordinates)?;
        self.at_written_values(model)
    }

    /// Writes `coordinates` (one per free residual parameter) into `model`'s declared values: the
    /// write [`Self::with_free_residual_log_coordinates`] recompiles after.
    pub(crate) fn write_free_residual_log_coordinates(
        &self,
        model: &mut ScientificModel,
        coordinates: &[f64],
    ) -> Result<()> {
        let free_ids = self.free_residual_parameter_ids();
        if coordinates.len() != free_ids.len() {
            return Err(MantraError::Validation(
                "free residual-error coordinate dimension mismatch".into(),
            ));
        }
        for (id, coordinate) in free_ids.iter().zip(coordinates) {
            let parameter = model
                .parameters
                .iter_mut()
                .find(|parameter| parameter.id == *id)
                .ok_or_else(|| {
                    MantraError::Numerical("compiled residual parameter disappeared".into())
                })?;
            parameter.value = if self.is_residual_relation_auxiliary(id) {
                parameter.domain.from_coordinate(*coordinate)?
            } else {
                match parameter.domain {
                    crate::ParameterDomain::Positive | crate::ParameterDomain::Nonnegative => {
                        math::exp(*coordinate)
                    }
                    _ => parameter.domain.from_coordinate(*coordinate)?,
                }
            };
        }
        Ok(())
    }

    /// Eta indices whose held population variance is exactly zero (issue #199) — the
    /// deterministic boundary case, tagged once by `resolve_held_parameters` reading the
    /// *original*, user-authored covariance and carried by `with_held_parameters`.
    ///
    /// **Deliberately not derived from `self.omega`'s current diagonal** — see
    /// `omega_held_indices`'s doc comment (private, `mantra-model/src/lib.rs`) for why: `omega`
    /// is replaced wholesale on every fitting trial iterate, so a coordinate that is merely
    /// *numerically* zero at some intermediate point during optimization must never be silently
    /// reclassified as deterministic. Only an explicit held-parameter request can mark an index
    /// held-zero.
    ///
    /// A literal zero row/column makes `cholesky(&self.omega)` fail outright, so every consumer
    /// that inverts/log-dets Omega for the actual likelihood math (not merely the fitting chart,
    /// which `omega_free_indices` already excludes these from) must route through
    /// `mantra_engine`'s held-zero-aware Omega machinery using this set rather than inverting
    /// `self.omega` directly. Empty for every plan without a held-zero group — every consumer
    /// that checks this set first is a provable no-op there.
    pub fn held_zero_omega_indices(&self) -> BTreeSet<usize> {
        self.omega_held
            .iter()
            .filter(|group| group.zero)
            .flat_map(|group| group.indices.iter().copied())
            .collect()
    }

    /// Rejects a plan with any held-zero Omega group, by name, for a consumer that does not yet
    /// support the deterministic boundary case (issue #199) — the population-level exact Laplace
    /// closure and its Hessian-vector-product operator, which differentiate Omega's *natural*
    /// entries via `mantra_engine::eta_prior_omega_natural_derivatives` and its siblings. Those
    /// still invert the literal, full `omega` matrix (a genuinely singular direction there would
    /// make `cholesky` fail outright), unlike the per-subject conditional-mode search
    /// (`conditional_nll_gradient_hessian`/`conditional_nll_gradient`/`subject_data_fisher_information`),
    /// which does support held-zero groups end to end. Mirrors
    /// `mantra_engine::reject_occasion_level_random_effects`'s exact pattern: a clear, named
    /// rejection at every independent entry point, never a `cholesky` crash.
    pub fn reject_held_zero_omega(&self, context: &str) -> Result<()> {
        if self.held_zero_omega_indices().is_empty() {
            return Ok(());
        }
        Err(MantraError::Unsupported(format!(
            "{context} does not take a held-zero (deterministic) Omega group (issue #199): its variance is zero, so it has no \
             prior density to factor or whiten here; a model without the effect is the same law"
        )))
    }

    /// The occasion-level analogue of [`Self::reject_held_zero_omega`] (issue #325): a held-zero Pi
    /// group has no factor, so a closure that factors the whole of Pi refuses it by name.
    pub fn reject_held_zero_pi(&self, context: &str) -> Result<()> {
        if !self.pi_held.iter().any(|group| group.zero) {
            return Ok(());
        }
        Err(MantraError::Unsupported(format!(
            "{context} does not take a held-zero (deterministic) Pi group (issue #325): its variance is zero, so it has no \
             prior density to factor or whiten here; a model without the effect is the same law"
        )))
    }

    /// The period-level analogue of [`Self::reject_held_zero_pi`].
    pub fn reject_held_zero_rho(&self, context: &str) -> Result<()> {
        if !self.rho_held.iter().any(|group| group.zero) {
            return Ok(());
        }
        Err(MantraError::Unsupported(format!(
            "{context} does not take a held-zero (deterministic) Rho group (issue #325): its variance is zero, so it has no \
             prior density to factor or whiten here; a model without the effect is the same law"
        )))
    }

    /// The group-level analogue of [`Self::reject_held_zero_pi`] (issue #325).
    pub fn reject_held_zero_group(&self, context: &str) -> Result<()> {
        if !self
            .group_held
            .values()
            .any(|tier| tier.groups.iter().any(|group| group.zero))
        {
            return Ok(());
        }
        Err(MantraError::Unsupported(format!(
            "{context} does not take a held-zero (deterministic) group-level group (issue #325): its variance is zero, so it has no \
             prior density to factor or whiten here; a model without the effect is the same law"
        )))
    }

    /// An explicit error naming `context` where Omega declares a block-diagonal structure (issue
    /// #34): for the consumers whose fit under one has not been verified (the group-, group-
    /// occasion- and group-chain-aware paths, and the segmented fitter). A dense chart there would
    /// estimate the covariances the structure declares zero. The occasion-aware path reads the
    /// plan's own chart, which keeps the zeros, and takes one (issue #512): lumped occasion effects
    /// beside an occasion block always declare a structure.
    pub fn reject_structured_omega(&self, context: &str) -> Result<()> {
        if self.free_omega_structure().is_none() {
            return Ok(());
        }
        Err(MantraError::Unsupported(format!(
            "{context} does not support a block-diagonal Omega structure; the single-level and \
             occasion-level fitters, information and uncertainty do (issue #34)"
        )))
    }

    /// Reconstructs the [`HeldParameterRequest`] that, resolved and applied via
    /// [`Self::with_held_parameters`], produced this plan's own held annotations (issue #199) —
    /// translating indices back to [`SemanticId`]s. Lets a caller downstream of fitting
    /// (`FitResult`, `mantra uncertainty`) carry forward *which* parameters were held without
    /// threading the original request object through every intermediate layer that only has the
    /// resolved plan, not the request that produced it. `None` when nothing is held.
    pub fn held_parameter_request(&self) -> Option<HeldParameterRequest> {
        if !self.has_any_held_parameters() {
            return None;
        }
        let mut held = Vec::new();
        for id in &self.held_fixed_parameter_ids {
            held.push(HeldTarget::Parameter { id: id.clone() });
        }
        for id in &self.held_residual_parameter_ids {
            held.push(HeldTarget::Parameter { id: id.clone() });
        }
        if let Some(frem) = &self.frem {
            for &k in &frem.held_means {
                held.push(HeldTarget::Parameter {
                    id: frem.covariates[k].mean.clone(),
                });
            }
        }
        if !self.omega_held.is_empty() {
            let block_id = self
                .model
                .random_effects
                .iter()
                .find(|block| matches!(block.level, RandomEffectLevel::Subject))
                .map(|block| block.id.clone())
                .expect("a held Omega group requires a subject-level random-effect block");
            for group in &self.omega_held {
                held.push(HeldTarget::RandomEffectGroup {
                    block: block_id.clone(),
                    effects: group
                        .indices
                        .iter()
                        .map(|&index| self.eta_ids[index].clone())
                        .collect(),
                });
            }
        }
        if !self.omega_held_cells.is_empty() {
            let block_id = self
                .model
                .random_effects
                .iter()
                .find(|block| matches!(block.level, RandomEffectLevel::Subject))
                .map(|block| block.id.clone())
                .expect("a held Omega cell requires a subject-level random-effect block");
            for cell in &self.omega_held_cells {
                let effects = [self.eta_ids[cell.j].clone(), self.eta_ids[cell.i].clone()];
                held.push(if cell.correlation {
                    HeldTarget::CorrelationCell {
                        block: block_id.clone(),
                        effects,
                    }
                } else {
                    HeldTarget::CovarianceCell {
                        block: block_id.clone(),
                        effects,
                    }
                });
            }
        }
        if !self.pi_held.is_empty() {
            let block_id = self
                .model
                .random_effects
                .iter()
                .find(|block| block.level.is_occasion_tier())
                .map(|block| block.id.clone())
                .expect("a held Pi group requires an occasion-level random-effect block");
            let occasion_block = self
                .occasion_block
                .as_ref()
                .expect("a held Pi group requires occasion_block");
            for group in &self.pi_held {
                held.push(HeldTarget::RandomEffectGroup {
                    block: block_id.clone(),
                    effects: group
                        .indices
                        .iter()
                        .map(|&index| occasion_block.kappa_ids[index].clone())
                        .collect(),
                });
            }
        }
        let cells = |level: fn(&RandomEffectLevel) -> bool,
                     cells: &[CompiledHeldCell],
                     ids: &[SemanticId],
                     held: &mut Vec<HeldTarget>| {
            if cells.is_empty() {
                return;
            }
            let block_id = self
                .model
                .random_effects
                .iter()
                .find(|block| level(&block.level))
                .map(|block| block.id.clone())
                .expect("a held cell requires its level's random-effect block");
            for cell in cells {
                let effects = [ids[cell.j].clone(), ids[cell.i].clone()];
                held.push(if cell.correlation {
                    HeldTarget::CorrelationCell {
                        block: block_id.clone(),
                        effects,
                    }
                } else {
                    HeldTarget::CovarianceCell {
                        block: block_id.clone(),
                        effects,
                    }
                });
            }
        };
        if let Some(occasion_block) = self.occasion_block.as_ref() {
            cells(
                |level| level.is_occasion_tier(),
                &self.pi_held_cells,
                &occasion_block.kappa_ids,
                &mut held,
            );
        }
        if let Some(period_block) = self.period_block.as_ref() {
            if !self.rho_held.is_empty() {
                let block_id = self
                    .model
                    .random_effects
                    .iter()
                    .find(|block| matches!(block.level, RandomEffectLevel::Period(_)))
                    .map(|block| block.id.clone())
                    .expect("a held Rho group requires a period-level random-effect block");
                for group in &self.rho_held {
                    held.push(HeldTarget::RandomEffectGroup {
                        block: block_id.clone(),
                        effects: group
                            .indices
                            .iter()
                            .map(|&index| period_block.kappa_ids[index].clone())
                            .collect(),
                    });
                }
            }
            cells(
                |level| matches!(level, RandomEffectLevel::Period(_)),
                &self.rho_held_cells,
                &period_block.kappa_ids,
                &mut held,
            );
        }
        let group_blocks: Vec<&RandomEffectBlock> = self
            .model
            .random_effects
            .iter()
            .filter(|block| block.level.is_group())
            .collect();
        for (&tier, tier_held) in &self.group_held {
            let (Some(block), Some(compiled)) =
                (group_blocks.get(tier), self.group_chain.get(tier))
            else {
                continue;
            };
            let ids = &compiled.group_effect_ids;
            for group in &tier_held.groups {
                held.push(HeldTarget::RandomEffectGroup {
                    block: block.id.clone(),
                    effects: group
                        .indices
                        .iter()
                        .map(|&index| ids[index].clone())
                        .collect(),
                });
            }
            for cell in &tier_held.cells {
                let effects = [ids[cell.j].clone(), ids[cell.i].clone()];
                held.push(if cell.correlation {
                    HeldTarget::CorrelationCell {
                        block: block.id.clone(),
                        effects,
                    }
                } else {
                    HeldTarget::CovarianceCell {
                        block: block.id.clone(),
                        effects,
                    }
                });
            }
        }
        Some(HeldParameterRequest::new(held))
    }

    /// `true` if `with_held_parameters` has marked anything on this plan held — structural,
    /// residual, or any Omega/Pi group, zero or nonzero.
    pub fn has_any_held_parameters(&self) -> bool {
        !self.held_fixed_parameter_ids.is_empty()
            || !self.held_residual_parameter_ids.is_empty()
            || !self.omega_held.is_empty()
            || !self.omega_held_cells.is_empty()
            || !self.pi_held.is_empty()
            || !self.pi_held_cells.is_empty()
            || !self.rho_held.is_empty()
            || !self.rho_held_cells.is_empty()
            || !self.group_held.is_empty()
            || self
                .frem
                .as_ref()
                .is_some_and(|frem| !frem.held_means.is_empty())
    }

    /// Rejects a plan with a relation between residual parameters (issue #98), whose dependent is a
    /// residual slot with no coordinate, as a held one is: a closure that lays its residual
    /// coordinates over every slot cannot take it.
    pub fn reject_residual_relations(&self, context: &str) -> Result<()> {
        if !self.residual_fold().is_empty() {
            return Err(MantraError::Unsupported(format!(
                "{context}: lays its residual coordinates over every residual parameter, so a \
                 relation between residual parameters, whose dependent owns no coordinate (issue \
                 #98), cannot reach it; the single-level fitters and their uncertainty reports \
                 take one"
            )));
        }
        Ok(())
    }

    /// Rejects a plan with *any* held parameter — structural, residual, or Omega/Pi, zero or
    /// nonzero — for a consumer that does not yet restrict its own computation to the free
    /// coordinate space (issue #199; the exact Laplace closure and `JointSimultaneous` were both
    /// extended for this by issue #210, so neither calls this guard anymore). This is broader than
    /// [`Self::reject_held_zero_omega`]: while the grammar/compile layer (`resolve_held_parameters`,
    /// `omega_free_indices`, `expand_omega_like`/`expand_pi_like`) and the per-subject
    /// conditional-mode search (`mantra_engine::conditional_nll_gradient_hessian`/
    /// `conditional_nll_gradient`/`subject_data_fisher_information`, including the held-zero case)
    /// correctly support holding end to end, each remaining caller of this guard has its own
    /// distinct gradient/Hessian assembly that still differentiates every structural/residual/Omega
    /// coordinate, held or not, rather than restricting to the free coordinate space — applying a
    /// held declaration through one today would silently misalign a slicing step (a length that no
    /// longer matches that assembly's own output) rather than erroring, which is exactly the
    /// silent-wrong-result class of bug this codebase's invariants forbid. Each such consumer
    /// rejects explicitly here until it is individually extended, rather than exposing the bug.
    pub fn reject_any_held(&self, context: &str) -> Result<()> {
        self.reject_residual_relations(context)?;
        if !self.has_any_held_parameters() {
            return Ok(());
        }
        Err(MantraError::Unsupported(format!(
            "{context}: the population-level exact Laplace closure does not yet restrict its \
             gradient/Hessian to the free coordinate space, so a held-parameter declaration \
             cannot reach it yet (issue #199) — this is explicit scope, not a missing feature \
             check: extending the closure is tracked follow-up work"
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        AdministrationRoute, CovarianceReplicationGroup, Endpoint, Expression, IndividualParameter,
        ObservationLikelihood, PopulationParameter, PredictionSource, StructuralComponent, Unit,
    };

    fn fixed(id: &str) -> Expression {
        Expression::Fixed {
            id: SemanticId(id.into()),
        }
    }

    fn random(id: &str) -> Expression {
        Expression::RandomEffect {
            id: SemanticId(id.into()),
        }
    }

    /// A minimal two-eta model (CL/V structural, ETA_CL/ETA_V diagonal Omega, SIGMA_PROP
    /// residual) with a `same`-conflict effect id available for the conflict test.
    fn base_model() -> ScientificModel {
        ScientificModel {
            unit_definitions: None,
            parameter_relations: Vec::new(),
            model_events: Vec::new(),
            model_event_registers: Vec::new(),
            hidden_markov_chains: Vec::new(),
            networks: Vec::new(),
            spatial_fields: Vec::new(),
            iov_lumped: Vec::new(),
            random_effect_transforms: Vec::new(),
            residual_effects: Vec::new(),
            bounded_variability: Vec::new(),
            frem: None,
            processed_values: Vec::new(),
            dose_values: None,
            population_mixture: None,
            gauss_hermite_cohort: None,
            covariates: Vec::new(),
            id: SemanticId("M".into()),
            parameters: vec![
                PopulationParameter {
                    id: SemanticId("CL".into()),
                    value: 4.0,
                    unit: Unit::new("L/h").unwrap(),
                    domain: crate::ParameterDomain::Positive,
                    role: ParameterRole::Structural,
                },
                PopulationParameter {
                    id: SemanticId("V".into()),
                    value: 20.0,
                    unit: Unit::new("L").unwrap(),
                    domain: crate::ParameterDomain::Positive,
                    role: ParameterRole::Structural,
                },
                PopulationParameter {
                    id: SemanticId("SIGMA_PROP".into()),
                    value: 0.1,
                    unit: Unit::new("1").unwrap(),
                    domain: crate::ParameterDomain::Positive,
                    role: ParameterRole::Residual,
                },
            ],
            random_effects: vec![RandomEffectBlock {
                id: SemanticId("OMEGA".into()),
                effects: vec![SemanticId("ETA_CL".into()), SemanticId("ETA_V".into())],
                covariance: vec![vec![0.09, 0.0], vec![0.0, 0.16]],
                level: Default::default(),
                same: Vec::new(),
                covariance_cholesky: None,
                structure: None,
            }],
            individual_parameters: vec![
                IndividualParameter {
                    id: SemanticId("CL_i".into()),
                    unit: Unit::new("L/h").unwrap(),
                    expression: Expression::Multiply {
                        args: vec![
                            fixed("CL"),
                            Expression::Exp {
                                arg: Box::new(random("ETA_CL")),
                            },
                        ],
                    },
                },
                IndividualParameter {
                    id: SemanticId("V_i".into()),
                    unit: Unit::new("L").unwrap(),
                    expression: Expression::Multiply {
                        args: vec![
                            fixed("V"),
                            Expression::Exp {
                                arg: Box::new(random("ETA_V")),
                            },
                        ],
                    },
                },
            ],
            components: vec![StructuralComponent::OneCompartmentLinear {
                initial_state: Default::default(),
                id: SemanticId("PK".into()),
                administration: Some(AdministrationRoute::IvBolus),
                routes: None,
                clearance: SemanticId("CL_i".into()),
                volume: SemanticId("V_i".into()),
                absorption_rate: None,
            }],
            endpoints: vec![Endpoint {
                unit: None,
                id: SemanticId("DV".into()),
                component: SemanticId("PK".into()),
                prediction: PredictionSource::CentralConcentration,
                likelihood: ObservationLikelihood::ProportionalNormal {
                    sigma_prop: SemanticId("SIGMA_PROP".into()),
                },
            }],
            interface: None,
        }
    }

    #[test]
    fn resolves_a_held_structural_parameter() {
        let model = base_model();
        let request = HeldParameterRequest::new(vec![HeldTarget::Parameter {
            id: SemanticId("CL".into()),
        }]);
        let held = resolve_held_parameters(&model, &request).unwrap();
        assert!(held.structural.contains(&SemanticId("CL".into())));
        assert!(held.residual.is_empty());
        assert!(held.omega.is_empty());
    }

    #[test]
    fn resolves_a_held_residual_parameter() {
        let model = base_model();
        let request = HeldParameterRequest::new(vec![HeldTarget::Parameter {
            id: SemanticId("SIGMA_PROP".into()),
        }]);
        let held = resolve_held_parameters(&model, &request).unwrap();
        assert!(held.residual.contains(&SemanticId("SIGMA_PROP".into())));
    }

    #[test]
    fn rejects_unknown_parameter_id() {
        let model = base_model();
        let request = HeldParameterRequest::new(vec![HeldTarget::Parameter {
            id: SemanticId("NOPE".into()),
        }]);
        let err = resolve_held_parameters(&model, &request).unwrap_err();
        assert!(err.to_string().contains("NOPE"));
    }

    #[test]
    fn rejects_duplicate_selection() {
        let model = base_model();
        let request = HeldParameterRequest::new(vec![
            HeldTarget::Parameter {
                id: SemanticId("CL".into()),
            },
            HeldTarget::Parameter {
                id: SemanticId("CL".into()),
            },
        ]);
        let err = resolve_held_parameters(&model, &request).unwrap_err();
        assert!(err.to_string().contains("more than once"));
    }

    #[test]
    fn resolves_a_held_whole_omega_block_as_nonzero() {
        let model = base_model();
        let request = HeldParameterRequest::new(vec![HeldTarget::RandomEffectGroup {
            block: SemanticId("OMEGA".into()),
            effects: vec![SemanticId("ETA_CL".into())],
        }]);
        let held = resolve_held_parameters(&model, &request).unwrap();
        assert_eq!(held.omega.len(), 1);
        assert_eq!(held.omega[0].indices, vec![0]);
        assert!(!held.omega[0].zero);
    }

    #[test]
    fn resolves_a_held_omega_group_with_zero_declared_variance_as_held_zero() {
        let mut model = base_model();
        model.random_effects[0].covariance = vec![vec![0.0, 0.0], vec![0.0, 0.16]];
        let request = HeldParameterRequest::new(vec![HeldTarget::RandomEffectGroup {
            block: SemanticId("OMEGA".into()),
            effects: vec![SemanticId("ETA_CL".into())],
        }]);
        let held = resolve_held_parameters(&model, &request).unwrap();
        assert!(held.omega[0].zero);
    }

    #[test]
    fn rejects_nonzero_cross_covariance_to_a_free_effect() {
        let mut model = base_model();
        model.random_effects[0].covariance = vec![vec![0.09, 0.02], vec![0.02, 0.16]];
        let request = HeldParameterRequest::new(vec![HeldTarget::RandomEffectGroup {
            block: SemanticId("OMEGA".into()),
            effects: vec![SemanticId("ETA_CL".into())],
        }]);
        let err = resolve_held_parameters(&model, &request).unwrap_err();
        assert!(err.to_string().contains("zero covariance"));
    }

    #[test]
    fn rejects_a_group_conflicting_with_same() {
        let mut model = base_model();
        model.random_effects[0]
            .effects
            .push(SemanticId("ETA_CL2".into()));
        model.random_effects[0].covariance = vec![
            vec![0.09, 0.0, 0.0],
            vec![0.0, 0.16, 0.0],
            vec![0.0, 0.0, 0.09],
        ];
        model.random_effects[0].same = vec![CovarianceReplicationGroup {
            source: vec![SemanticId("ETA_CL".into())],
            replicas: vec![vec![SemanticId("ETA_CL2".into())]],
        }];
        let request = HeldParameterRequest::new(vec![HeldTarget::RandomEffectGroup {
            block: SemanticId("OMEGA".into()),
            effects: vec![SemanticId("ETA_CL".into())],
        }]);
        let err = resolve_held_parameters(&model, &request).unwrap_err();
        assert!(err.to_string().contains("same"));
    }

    #[test]
    fn free_fixed_coordinates_excludes_held_and_with_free_fixed_coordinates_never_touches_it() {
        let model = base_model();
        let plan = model.compile().unwrap();
        let request = HeldParameterRequest::new(vec![HeldTarget::Parameter {
            id: SemanticId("CL".into()),
        }]);
        let held = resolve_held_parameters(&model, &request).unwrap();
        let held_plan = plan.with_held_parameters(&held).unwrap();

        assert_eq!(
            held_plan.free_fixed_parameter_ids(),
            vec![SemanticId("V".into())]
        );
        let free = held_plan.free_fixed_coordinates();
        assert_eq!(free.len(), 1);

        // Move V's coordinate; CL must stay exactly 4.0 (its declared value) throughout, and the
        // held annotation itself must survive the recompile.
        let moved = held_plan
            .with_free_fixed_coordinates(&[free[0] + 0.5])
            .unwrap();
        assert_eq!(moved.held_fixed_parameter_ids.len(), 1);
        let cl_value = moved
            .model
            .parameters
            .iter()
            .find(|p| p.id == SemanticId("CL".into()))
            .unwrap()
            .value;
        assert_eq!(cl_value, 4.0, "held CL must be exactly unchanged");
        let v_value = moved
            .model
            .parameters
            .iter()
            .find(|p| p.id == SemanticId("V".into()))
            .unwrap()
            .value;
        assert!((v_value - 20.0).abs() > 1e-6, "free V must have moved");
    }

    #[test]
    fn free_residual_log_coordinates_excludes_held() {
        let model = base_model();
        let plan = model.compile().unwrap();
        let request = HeldParameterRequest::new(vec![HeldTarget::Parameter {
            id: SemanticId("SIGMA_PROP".into()),
        }]);
        let held = resolve_held_parameters(&model, &request).unwrap();
        let held_plan = plan.with_held_parameters(&held).unwrap();
        assert!(held_plan.free_residual_parameter_ids().is_empty());
        assert!(held_plan.free_residual_log_coordinates().is_empty());
        let moved = held_plan.with_free_residual_log_coordinates(&[]).unwrap();
        let sigma = moved
            .model
            .parameters
            .iter()
            .find(|p| p.id == SemanticId("SIGMA_PROP".into()))
            .unwrap()
            .value;
        assert_eq!(sigma, 0.1, "held SIGMA_PROP must be exactly unchanged");
    }

    #[test]
    fn with_held_parameters_reduces_omega_free_dimension_and_round_trips() {
        let model = base_model();
        let plan = model.compile().unwrap();
        assert_eq!(plan.omega_free_dimension(), 2);
        let request = HeldParameterRequest::new(vec![HeldTarget::RandomEffectGroup {
            block: SemanticId("OMEGA".into()),
            effects: vec![SemanticId("ETA_CL".into())],
        }]);
        let held = resolve_held_parameters(&model, &request).unwrap();
        let held_plan = plan.with_held_parameters(&held).unwrap();
        assert_eq!(held_plan.omega_free_dimension(), 1);
        assert_eq!(held_plan.omega_free_indices(), vec![1]);
        let free = held_plan.free_omega_matrix();
        let expanded = held_plan.expand_omega_like(&free);
        // The held cell (ETA_CL's own variance) must always read back exactly the model's
        // declared value, never the perturbed free matrix.
        assert_eq!(expanded[0][0], 0.09);
        assert_eq!(expanded[1][1], free[0][0]);
        assert_eq!(expanded[0][1], 0.0);
        assert_eq!(expanded[1][0], 0.0);
    }

    /// Regression test for a real bug caught during development: `compile()` always produces
    /// empty held fields (it has no held-parameter request to consult), so `with_fixed_coordinates`/
    /// `with_residual_log_coordinates`/`with_omega`/`with_pi` — every one of which recompiles —
    /// must carry the current plan's held annotations forward, or a held declaration is silently
    /// dropped after exactly one fitting-coordinate update.
    /// Issue #320: a held parameter is not a coordinate of the held plan. Seeding makes it a
    /// constant at its declared value, so no derivative jet carries it, and every recompiling
    /// mutator keeps it out; the declared list still names it for reports.
    #[test]
    fn a_held_parameter_is_no_coordinate_and_no_jet_carries_it() {
        let model = base_model();
        let plan = model.compile().unwrap();
        let request = HeldParameterRequest::new(vec![HeldTarget::Parameter {
            id: SemanticId("CL".into()),
        }]);
        let held = resolve_held_parameters(&model, &request).unwrap();
        let held_plan = plan.with_held_parameters(&held).unwrap();
        assert_eq!(held_plan.fixed_parameter_ids, vec![SemanticId("V".into())]);
        assert_eq!(
            held_plan.declared_fixed_parameter_ids(),
            plan.fixed_parameter_ids
        );
        assert_eq!(held_plan.free_declared_fixed_indices(), vec![1]);
        assert_eq!(held_plan.free_fixed_indices(), vec![0]);

        let eta = vec![0.0; plan.eta_ids.len()];
        let (fixed, _) = held_plan.seed_fixed_and_random(&eta);
        let width = 1 + plan.eta_ids.len();
        let cl = &fixed[&SemanticId("CL".into())];
        assert_eq!(cl.value, 4.0);
        assert_eq!(cl.derivatives.len(), width);
        assert!(cl.derivatives.iter().all(|d| *d == 0.0), "{cl:?}");
        let v = &fixed[&SemanticId("V".into())];
        assert_eq!(v.derivatives.len(), width);
        assert_ne!(v.derivatives[0], 0.0);
        let (unheld, _) = plan.seed_fixed_and_random(&eta);
        assert_eq!(
            unheld[&SemanticId("CL".into())].derivatives.len(),
            width + 1
        );

        let moved = held_plan
            .with_free_fixed_coordinates(&held_plan.free_fixed_coordinates())
            .unwrap();
        assert_eq!(moved.fixed_parameter_ids, held_plan.fixed_parameter_ids);
        let again = moved
            .with_fixed_coordinates(&moved.fixed_coordinates())
            .unwrap();
        assert_eq!(again.fixed_parameter_ids, held_plan.fixed_parameter_ids);
        assert_eq!(
            again.declared_fixed_parameter_ids(),
            plan.fixed_parameter_ids
        );
    }

    #[test]
    fn held_annotations_survive_every_recompiling_mutator() {
        let model = base_model();
        let plan = model.compile().unwrap();
        let request = HeldParameterRequest::new(vec![
            HeldTarget::Parameter {
                id: SemanticId("CL".into()),
            },
            HeldTarget::RandomEffectGroup {
                block: SemanticId("OMEGA".into()),
                effects: vec![SemanticId("ETA_CL".into())],
            },
        ]);
        let held = resolve_held_parameters(&model, &request).unwrap();
        let held_plan = plan.with_held_parameters(&held).unwrap();
        assert_eq!(held_plan.free_fixed_parameter_ids().len(), 1); // V only
        assert_eq!(held_plan.omega_free_dimension(), 1); // ETA_V only

        // with_fixed_coordinates: only V's coordinate moves (CL is held, excluded from the
        // caller's coordinate vector in the real fitting path — here we just move V's own
        // coordinate to confirm the held annotation itself survives, independent of Stage E).
        let free_ids = held_plan.free_fixed_parameter_ids();
        assert_eq!(free_ids, vec![SemanticId("V".into())]);
        let v_coordinate = held_plan
            .fixed_coordinates()
            .get(
                held_plan
                    .fixed_parameter_ids
                    .iter()
                    .position(|id| *id == free_ids[0])
                    .unwrap(),
            )
            .copied()
            .unwrap();
        let after_fixed = held_plan
            .with_fixed_coordinates(&held_plan.fixed_coordinates())
            .unwrap();
        assert_eq!(after_fixed.held_fixed_parameter_ids.len(), 1);
        assert_eq!(after_fixed.omega_held.len(), 1);
        assert_eq!(after_fixed.omega_free_dimension(), 1);
        let _ = v_coordinate;

        // with_omega: the free submatrix moves, held annotation must still be there afterward.
        let free = after_fixed.free_omega_matrix();
        let expanded = after_fixed.expand_omega_like(&free);
        let after_omega = after_fixed.with_omega(&expanded).unwrap();
        assert_eq!(after_omega.held_fixed_parameter_ids.len(), 1);
        assert_eq!(after_omega.omega_held.len(), 1);
        assert_eq!(after_omega.omega_free_dimension(), 1);
        assert_eq!(
            after_omega.omega[0][0], 0.09,
            "held cell must stay exactly the declared value"
        );
    }

    /// An occasion-level (Pi) analogue of `base_model`: the OMEGA block becomes occasion-level
    /// (its ETA_CL_OCC1/2/3-summed individual-parameter expression already exists in
    /// `base_model`), plus a trivial subject-level block, mirroring
    /// `covariance_replication_is_rejected_on_an_occasion_level_block`'s own construction.
    fn occasion_model() -> ScientificModel {
        let mut model = base_model();
        model.random_effects[0].effects = vec![
            SemanticId("ETA_CL_OCC1".into()),
            SemanticId("ETA_CL_OCC2".into()),
            SemanticId("ETA_CL_OCC3".into()),
        ];
        model.random_effects[0].covariance = vec![
            vec![0.02, 0.0, 0.0],
            vec![0.0, 0.02, 0.0],
            vec![0.0, 0.0, 0.02],
        ];
        model.random_effects[0].level = crate::RandomEffectLevel::Occasion(crate::OccasionRule {
            trigger: crate::OccasionTrigger::Dose {
                every_nth: None,
                administration_change: false,
                tag_change: None,
            },
            sharing: crate::OccasionSharing::Independent,
            before_first_boundary: crate::PreBoundaryPolicy::OwnOccasion,
            missing_value: None,
        });
        model.individual_parameters[0].expression = Expression::Multiply {
            args: vec![
                fixed("CL"),
                Expression::Exp {
                    arg: Box::new(Expression::Add {
                        args: vec![
                            random("ETA_CL_OCC1"),
                            random("ETA_CL_OCC2"),
                            random("ETA_CL_OCC3"),
                        ],
                    }),
                },
            ],
        };
        // ETA_V no longer exists in this occasion-level variant (OMEGA's effects became the
        // three occasion etas); V_i becomes a purely fixed-effect parameter.
        model.individual_parameters[1].expression = fixed("V");
        model.random_effects.push(RandomEffectBlock {
            id: SemanticId("IIV".into()),
            effects: vec![SemanticId("ETA_BASE".into())],
            covariance: vec![vec![0.01]],
            level: crate::RandomEffectLevel::Subject,
            same: Vec::new(),
            covariance_cholesky: None,
            structure: None,
        });
        model
    }

    /// `occasion_model()` with a period-level (Rho) block nested inside it (issue #81 Stage 2a
    /// phase 5e), reaching `CL_i` alongside the occasion etas.
    fn period_model() -> ScientificModel {
        let mut model = occasion_model();
        model.individual_parameters[0].expression = Expression::Multiply {
            args: vec![
                fixed("CL"),
                Expression::Exp {
                    arg: Box::new(Expression::Add {
                        args: vec![
                            random("ETA_CL_OCC1"),
                            random("ETA_CL_OCC2"),
                            random("ETA_CL_OCC3"),
                            random("KAPPA_PERIOD1"),
                            random("KAPPA_PERIOD2"),
                        ],
                    }),
                },
            ],
        };
        model.random_effects.push(RandomEffectBlock {
            id: SemanticId("RHO".into()),
            effects: vec![
                SemanticId("KAPPA_PERIOD1".into()),
                SemanticId("KAPPA_PERIOD2".into()),
            ],
            covariance: vec![vec![0.05, 0.0], vec![0.0, 0.05]],
            level: crate::RandomEffectLevel::Period(crate::OccasionRule {
                trigger: crate::OccasionTrigger::Dose {
                    every_nth: None,
                    administration_change: false,
                    tag_change: None,
                },
                sharing: crate::OccasionSharing::Independent,
                before_first_boundary: crate::PreBoundaryPolicy::OwnOccasion,
                missing_value: None,
            }),
            same: Vec::new(),
            covariance_cholesky: None,
            structure: None,
        });
        model
    }

    #[test]
    fn resolves_and_reduces_a_held_pi_group() {
        let model = occasion_model();
        let plan = model.compile().expect("occasion model compiles");
        assert_eq!(plan.pi_free_dimension(), 3);
        let request = HeldParameterRequest::new(vec![HeldTarget::RandomEffectGroup {
            block: SemanticId("OMEGA".into()),
            effects: vec![SemanticId("ETA_CL_OCC1".into())],
        }]);
        let held = resolve_held_parameters(&model, &request).unwrap();
        assert_eq!(held.pi.len(), 1);
        assert_eq!(held.pi[0].indices, vec![0]);
        assert!(!held.pi[0].zero);
        let held_plan = plan.with_held_parameters(&held).unwrap();
        assert_eq!(held_plan.pi_free_dimension(), 2);
        assert_eq!(held_plan.pi_free_indices(), vec![1, 2]);
        let free = held_plan.free_pi_matrix();
        let expanded = held_plan.expand_pi_like(&free);
        assert_eq!(expanded[0][0], 0.02); // held verbatim from the declared model
        assert_eq!(expanded[0][1], 0.0);
        assert_eq!(expanded[1][0], 0.0);
    }

    /// Issue #81 Stage 2a phase 5e: the period-level (Rho) analogue of
    /// `resolves_and_reduces_a_held_pi_group`, one tier deeper.
    #[test]
    fn resolves_and_reduces_a_held_rho_group() {
        let model = period_model();
        let plan = model.compile().expect("period model compiles");
        assert_eq!(plan.rho_free_dimension(), 2);
        let request = HeldParameterRequest::new(vec![HeldTarget::RandomEffectGroup {
            block: SemanticId("RHO".into()),
            effects: vec![SemanticId("KAPPA_PERIOD1".into())],
        }]);
        let held = resolve_held_parameters(&model, &request).unwrap();
        assert_eq!(held.rho.len(), 1);
        assert_eq!(held.rho[0].indices, vec![0]);
        assert!(!held.rho[0].zero);
        let held_plan = plan.with_held_parameters(&held).unwrap();
        assert_eq!(held_plan.rho_free_dimension(), 1);
        assert_eq!(held_plan.rho_free_indices(), vec![1]);
        let free = held_plan.free_rho_matrix();
        let expanded = held_plan.expand_rho_like(&free);
        assert_eq!(expanded[0][0], 0.05); // held verbatim from the declared model
        assert_eq!(expanded[0][1], 0.0);
        assert_eq!(expanded[1][0], 0.0);
        // Holding Rho leaves Pi and Omega both fully free — the three tiers never couple.
        assert_eq!(held_plan.pi_free_dimension(), 3);
        assert_eq!(held_plan.omega_free_dimension(), 1);
    }

    /// Issue #81 Stage 2a phase 5g: a plan with *only* a held Rho group — nothing structural,
    /// residual, Omega, or Pi — still trips `has_any_held_parameters`/`reject_any_held`. Before
    /// this phase, `has_any_held_parameters` never consulted `rho_held` at all, so a held-Rho-
    /// only model would have silently slipped past every consumer that relies on this guard to
    /// know it must not touch a held model at all (issue #199's own boundary, extended one tier).
    #[test]
    fn a_held_rho_only_model_still_trips_the_blanket_held_guard() {
        let model = period_model();
        let plan = model.compile().unwrap();
        assert!(!plan.has_any_held_parameters());
        assert!(plan.reject_any_held("test").is_ok());

        let request = HeldParameterRequest::new(vec![HeldTarget::RandomEffectGroup {
            block: SemanticId("RHO".into()),
            effects: vec![SemanticId("KAPPA_PERIOD1".into())],
        }]);
        let held = resolve_held_parameters(&model, &request).unwrap();
        let held_plan = plan.with_held_parameters(&held).unwrap();
        assert!(held_plan.has_any_held_parameters());
        assert!(held_plan.reject_any_held("test").is_err());
    }

    /// `held_parameter_request()` must reconstruct a request that resolves (against the same
    /// model) to the identical `HeldParameters` the original request produced — the round trip
    /// `FitResult`/`mantra uncertainty` need to carry a held declaration forward from a resolved
    /// plan, since `ScientificModel` itself never carries it.
    #[test]
    fn held_parameter_request_round_trips_a_mixed_structural_and_omega_declaration() {
        let model = base_model();
        let plan = model.compile().unwrap();
        let request = HeldParameterRequest::new(vec![
            HeldTarget::Parameter {
                id: SemanticId("CL".into()),
            },
            HeldTarget::RandomEffectGroup {
                block: SemanticId("OMEGA".into()),
                effects: vec![SemanticId("ETA_CL".into())],
            },
        ]);
        let held = resolve_held_parameters(&model, &request).unwrap();
        let held_plan = plan.with_held_parameters(&held).unwrap();

        let reconstructed = held_plan.held_parameter_request().unwrap();
        let reconstructed_held = resolve_held_parameters(&model, &reconstructed).unwrap();
        assert_eq!(reconstructed_held, held);
    }

    #[test]
    fn held_parameter_request_is_none_when_nothing_is_held() {
        let model = base_model();
        let plan = model.compile().unwrap();
        assert!(plan.held_parameter_request().is_none());
    }

    /// Every coordinate setter recompiles the model, and a fresh compile knows nothing a caller
    /// bound on the plan afterwards. All of it must come back through the one carry point. Before
    /// issue #17 the covariate values did and the mixture class, the chart scale and the decision
    /// seeds did not, which is the control: each of the three assertions failed on that code.
    #[test]
    fn a_recompile_carries_the_binding_and_the_analysis_settings() {
        use crate::{DecisionSeedLayout, DoseSeedField};
        type Setter = fn(&ExecutableModelPlan) -> Result<ExecutableModelPlan>;

        let mut plan = base_model().compile().unwrap();
        plan.binding
            .resolved_covariates
            .insert(SemanticId("WT".into()), 70.0);
        plan.binding
            .resolved_mixture_class
            .insert(SemanticId("CLASS".into()), 1.0);
        plan.chart_scale = Some(vec![1.0, 2.5, 0.5]);
        plan.decision_seeds = Some(DecisionSeedLayout {
            dimension: 1,
            fields: BTreeMap::from([((0, DoseSeedField::Amount), vec![1.0])]),
            regimen: None,
        });
        let setters: [(&str, Setter); 5] = [
            ("with_fixed_coordinates", |plan| {
                plan.with_fixed_coordinates(&plan.fixed_coordinates())
            }),
            ("with_free_fixed_coordinates", |plan| {
                plan.with_free_fixed_coordinates(&plan.free_fixed_coordinates())
            }),
            ("with_residual_log_coordinates", |plan| {
                plan.with_residual_log_coordinates(&plan.residual_log_coordinates())
            }),
            ("with_free_residual_log_coordinates", |plan| {
                plan.with_free_residual_log_coordinates(&plan.free_residual_log_coordinates())
            }),
            ("with_omega", |plan| plan.with_omega(&plan.omega)),
        ];
        for (name, setter) in setters {
            let updated = setter(&plan).unwrap();
            assert_eq!(updated.binding, plan.binding, "{name}: binding");
            assert_eq!(updated.chart_scale, plan.chart_scale, "{name}: chart scale");
            assert_eq!(
                updated.decision_seeds, plan.decision_seeds,
                "{name}: decision seeds"
            );
        }
    }

    fn group(block: &str, effects: &[&str]) -> HeldTarget {
        HeldTarget::RandomEffectGroup {
            block: SemanticId(block.into()),
            effects: effects.iter().map(|e| SemanticId((*e).into())).collect(),
        }
    }

    fn parameter(id: &str) -> HeldTarget {
        HeldTarget::Parameter {
            id: SemanticId(id.into()),
        }
    }

    #[track_caller]
    fn assert_names(error: MantraError, expected: &str) {
        let message = error.to_string();
        assert!(message.contains(expected), "`{message}` lacks `{expected}`");
    }

    #[test]
    fn a_request_is_refused_where_it_is_not_well_formed() {
        let model = base_model();
        let mut wrong = HeldParameterRequest::new(vec![parameter("CL")]);
        wrong.schema_version = "mantra.held-parameter-request/v0".into();
        assert_names(
            resolve_held_parameters(&model, &wrong).unwrap_err(),
            "unsupported held-parameter request schema mantra.held-parameter-request/v0",
        );
        assert_names(
            resolve_held_parameters(&model, &HeldParameterRequest::new(Vec::new())).unwrap_err(),
            "held-parameter request declares no held targets",
        );
        assert_names(
            resolve_held_parameters(
                &model,
                &HeldParameterRequest::new(vec![group("OMEGA", &[])]),
            )
            .unwrap_err(),
            "held random-effect group cannot be empty",
        );
        assert_names(
            resolve_held_parameters(
                &model,
                &HeldParameterRequest::new(vec![group("OMEGA", &["ETA_V", "ETA_V"])]),
            )
            .unwrap_err(),
            "held random-effect group repeats effect ETA_V",
        );
    }

    #[test]
    fn a_held_group_names_a_declared_block_and_each_of_its_own_effects_once() {
        let model = base_model();
        let refuse = |held: Vec<HeldTarget>| {
            resolve_held_parameters(&model, &HeldParameterRequest::new(held)).unwrap_err()
        };
        assert_names(
            refuse(vec![group("PI", &["ETA_CL"])]),
            "names random-effect block PI, which this model does not declare",
        );
        assert_names(
            refuse(vec![group("OMEGA", &["ETA_KA"])]),
            "held random-effect group names ETA_KA, which is not one of block OMEGA's own effects",
        );
        assert_names(
            refuse(vec![
                group("OMEGA", &["ETA_CL"]),
                group("OMEGA", &["ETA_V", "ETA_CL"]),
            ]),
            "names effect ETA_CL more than once across all held groups",
        );
        let mut zero = base_model();
        zero.random_effects[0].covariance[1][1] = 0.0;
        assert_names(
            resolve_held_parameters(
                &zero,
                &HeldParameterRequest::new(vec![group("OMEGA", &["ETA_CL", "ETA_V"])]),
            )
            .unwrap_err(),
            "held random-effect group on block OMEGA mixes exactly-zero and nonzero declared variance",
        );
    }

    /// The group-only fixture with a second group-level effect on `V`, so the tier is a dense 2 x 2
    /// block (issue #325).
    fn two_effect_group_model(cross: f64) -> ScientificModel {
        let mut document: serde_json::Value = serde_json::from_slice(include_bytes!(
            "../../../fixtures/one_compartment_iv_bolus_group_only.model.json"
        ))
        .unwrap();
        let model = &mut document["scientific_model"];
        let block = &mut model["random_effects"][1];
        block["effects"] = serde_json::json!(["KAPPA_SITE", "KAPPA_SITE_V"]);
        block["covariance"] = serde_json::json!([[0.09, cross], [cross, 0.05]]);
        model["individual_parameters"][1]["expression"] = serde_json::json!({
            "op": "multiply",
            "args": [
                {"op": "fixed", "id": "V"},
                {"op": "exp", "arg": {"op": "random_effect", "id": "KAPPA_SITE_V"}}
            ]
        });
        crate::load_model_package(&serde_json::to_vec(&document).unwrap())
            .unwrap()
            .package
            .scientific_model
    }

    /// Issue #325: a group-level group is held on its tier, the effects of the other tier effects
    /// staying free; the request that made it is read back, and a recompiling mutator carries it.
    #[test]
    fn a_held_group_level_group_is_held_on_its_tier() {
        let model = two_effect_group_model(0.0);
        let request = HeldParameterRequest::new(vec![group("IOG", &["KAPPA_SITE_V"])]);
        let held = resolve_held_parameters(&model, &request).unwrap();
        assert_eq!(held.group[&0].groups[0].indices, vec![1]);
        assert!(held.group[&0].cells.is_empty() && held.omega.is_empty() && held.pi.is_empty());
        let plan = model
            .compile()
            .unwrap()
            .with_held_parameters(&held)
            .unwrap();
        assert_eq!(plan.group_free_indices(0), vec![0]);
        assert_eq!(plan.group_coordinate_dimension(0), 1);
        assert_eq!(plan.group_free_coordinate_entries(0), vec![(0, 0)]);
        assert_eq!(plan.held_parameter_request().unwrap(), request);
        let moved = plan.with_free_group_factor(0, &[vec![0.4]]).unwrap();
        assert_eq!(moved.group_held, plan.group_held);
        // The held effect keeps its declared variance, and the free one takes the move's.
        let sigma = &moved.group_chain[0].sigma_group;
        assert_eq!(sigma[1][1], 0.05);
        assert!((sigma[0][0] - 0.16).abs() < 1e-15);
    }

    /// Issue #325: a group-level cell has no coordinate and keeps its number to the bit.
    #[test]
    fn a_held_group_level_cell_has_no_coordinate_and_keeps_its_number() {
        let model = two_effect_group_model(0.02);
        let request = HeldParameterRequest::new(vec![cell("IOG", "KAPPA_SITE", "KAPPA_SITE_V")]);
        let held = resolve_held_parameters(&model, &request).unwrap();
        assert_eq!(held.group[&0].cells.len(), 1);
        assert_eq!(
            (held.group[&0].cells[0].i, held.group[&0].cells[0].j),
            (1, 0)
        );
        assert_eq!(held.group[&0].cells[0].value, 0.02);
        let plan = model
            .compile()
            .unwrap()
            .with_held_parameters(&held)
            .unwrap();
        assert_eq!(plan.group_free_dimension(0), 2);
        assert_eq!(plan.group_coordinate_dimension(0), 2);
        assert_eq!(plan.group_free_coordinate_entries(0), vec![(0, 0), (1, 1)]);
        assert_eq!(plan.group_chain_coordinate_dimension(), 2);
        assert_eq!(plan.held_parameter_request().unwrap(), request);
        // A factor the chart writes: the matrix carries the declared number, not the product's rounding.
        let (l00, l10) = (0.3_f64, 0.02 / 0.3);
        let l11 = (0.05_f64 - l10 * l10).sqrt();
        let moved = plan
            .with_free_group_factor(0, &[vec![l00, 0.0], vec![l10, l11]])
            .unwrap();
        assert_eq!(moved.group_chain[0].sigma_group[1][0], 0.02);
        assert_eq!(moved.group_chain[0].sigma_group[0][1], 0.02);
        assert_eq!(moved.group_held, plan.group_held);
    }

    /// Issue #325: a held correlation of a group-level block is the Omega correlation's chart, and a
    /// later column reorders the tier like any other.
    #[test]
    fn a_held_group_level_correlation_is_held_in_the_order_that_puts_its_effect_first() {
        let model = two_effect_group_model(0.02);
        let request = HeldParameterRequest::new(vec![HeldTarget::CorrelationCell {
            block: SemanticId("IOG".into()),
            effects: [
                SemanticId("KAPPA_SITE".into()),
                SemanticId("KAPPA_SITE_V".into()),
            ],
        }]);
        let held = resolve_held_parameters(&model, &request).unwrap();
        let cell = held.group[&0].cells[0];
        assert!(cell.correlation);
        assert!((cell.value - 0.02 / (0.09_f64 * 0.05).sqrt()).abs() < 1e-15);
        assert!(
            held.reorders.is_empty(),
            "a two-effect pair is already first"
        );
    }

    /// A resolved hold is applied to the plan of the model it was resolved against; applied to
    /// another plan, an index it does not have is refused by the tier it names.
    #[test]
    fn a_resolved_hold_is_refused_by_a_plan_without_its_indices() {
        let base = base_model().compile().unwrap();
        let occasion = occasion_model();
        let pi = resolve_held_parameters(
            &occasion,
            &HeldParameterRequest::new(vec![group("OMEGA", &["ETA_CL_OCC3"])]),
        )
        .unwrap();
        assert_names(
            base.with_held_parameters(&pi).unwrap_err(),
            "held Pi group index out of bounds",
        );
        let period = period_model();
        let rho = resolve_held_parameters(
            &period,
            &HeldParameterRequest::new(vec![group("RHO", &["KAPPA_PERIOD2"])]),
        )
        .unwrap();
        assert_names(
            occasion
                .compile()
                .unwrap()
                .with_held_parameters(&rho)
                .unwrap_err(),
            "held Rho group index out of bounds",
        );
        // ETA_V is index 1; the occasion model's subject block has one effect.
        let omega = resolve_held_parameters(
            &base_model(),
            &HeldParameterRequest::new(vec![group("OMEGA", &["ETA_V"])]),
        )
        .unwrap();
        assert_names(
            occasion
                .compile()
                .unwrap()
                .with_held_parameters(&omega)
                .unwrap_err(),
            "held Omega group index out of bounds",
        );
        // A replica's index on the plan that ties it.
        let mut three = base_model();
        three.random_effects[0]
            .effects
            .push(SemanticId("ETA_CL2".into()));
        three.random_effects[0].covariance = vec![
            vec![0.09, 0.0, 0.0],
            vec![0.0, 0.16, 0.0],
            vec![0.0, 0.0, 0.09],
        ];
        let replica = resolve_held_parameters(
            &three,
            &HeldParameterRequest::new(vec![group("OMEGA", &["ETA_CL2"])]),
        )
        .unwrap();
        let mut tied = three.clone();
        tied.random_effects[0].same = vec![CovarianceReplicationGroup {
            source: vec![SemanticId("ETA_CL".into())],
            replicas: vec![vec![SemanticId("ETA_CL2".into())]],
        }];
        assert_names(
            tied.compile()
                .unwrap()
                .with_held_parameters(&replica)
                .unwrap_err(),
            "held Omega group overlaps a `same`-replicated index",
        );
        // Held covariate means on a plan with no FREM block.
        let frem = crate::load_model_package(include_bytes!(
            "../../../fixtures/frem/one_compartment_oral_frem.model.json"
        ))
        .unwrap()
        .package
        .scientific_model;
        let means =
            resolve_held_parameters(&frem, &HeldParameterRequest::new(vec![parameter("MU_WT")]))
                .unwrap();
        assert!(means.covariate_mean.contains(&SemanticId("MU_WT".into())));
        assert_names(
            base.with_held_parameters(&means).unwrap_err(),
            "held covariate means, shifts or cell logits need a FREM plan",
        );
    }

    /// A held Pi group and a held structural parameter are carried through a coordinate setter's
    /// recompile and read back as the request that made them.
    #[test]
    fn a_held_pi_group_round_trips_through_a_recompile() {
        let model = occasion_model();
        let request = HeldParameterRequest::new(vec![
            parameter("CL"),
            group("OMEGA", &["ETA_CL_OCC2", "ETA_CL_OCC3"]),
        ]);
        let held = resolve_held_parameters(&model, &request).unwrap();
        assert_eq!(held.pi[0].indices, vec![1, 2]);
        let plan = model
            .compile()
            .unwrap()
            .with_held_parameters(&held)
            .unwrap();
        assert_eq!(plan.held_parameter_request().unwrap(), request);
        // `V` is the one free structural parameter: move it, and only it.
        let moved = plan.with_free_fixed_coordinates(&[math::ln(30.0)]).unwrap();
        let value = |plan: &ExecutableModelPlan, id: &str| {
            plan.model
                .parameters
                .iter()
                .find(|p| p.id.0 == id)
                .unwrap()
                .value
        };
        assert!((value(&moved, "V") - 30.0).abs() < 1e-12);
        assert_eq!(value(&moved, "CL"), 4.0);
        assert_eq!(moved.held_parameter_request().unwrap(), request);
        assert_eq!(moved.pi_free_indices(), vec![0]);
        assert_names(
            plan.with_free_fixed_coordinates(&[1.0, 2.0]).unwrap_err(),
            "free fixed-effect coordinate dimension mismatch",
        );
        assert_names(
            plan.with_free_residual_log_coordinates(&[]).unwrap_err(),
            "free residual-error coordinate dimension mismatch",
        );
    }

    #[test]
    fn a_structured_omega_is_refused_by_the_consumer_that_names_itself() {
        let mut model = base_model();
        model.random_effects[0].structure = Some(crate::CovarianceStructure::BlockDiagonal {
            blocks: vec![
                vec![SemanticId("ETA_CL".into())],
                vec![SemanticId("ETA_V".into())],
            ],
        });
        let plan = model.compile().unwrap();
        assert_names(
            plan.reject_structured_omega("the group fitter")
                .unwrap_err(),
            "the group fitter does not support a block-diagonal Omega structure",
        );
        assert!(base_model()
            .compile()
            .unwrap()
            .reject_structured_omega("the group fitter")
            .is_ok());
    }

    fn cell(block: &str, a: &str, b: &str) -> HeldTarget {
        HeldTarget::CovarianceCell {
            block: SemanticId(block.into()),
            effects: [SemanticId(a.into()), SemanticId(b.into())],
        }
    }

    /// `occasion_model()` with a dense Pi, so a cell has a declared number.
    fn dense_occasion_model() -> ScientificModel {
        let mut model = occasion_model();
        model.random_effects[0].covariance = vec![
            vec![0.02, 0.006, 0.0],
            vec![0.006, 0.03, 0.0],
            vec![0.0, 0.0, 0.02],
        ];
        model
    }

    /// Issue #325: a Pi cell is held beside free variances, on the chart's own coordinates: the
    /// plan has one coordinate fewer, the cell is the declared number to the bit at every
    /// coordinate, and the request that made it is read back.
    #[test]
    fn a_held_pi_cell_has_no_coordinate_and_keeps_its_number() {
        let model = dense_occasion_model();
        let request = HeldParameterRequest::new(vec![cell("OMEGA", "ETA_CL_OCC1", "ETA_CL_OCC2")]);
        let held = resolve_held_parameters(&model, &request).unwrap();
        assert_eq!(held.pi_cells.len(), 1);
        assert_eq!((held.pi_cells[0].i, held.pi_cells[0].j), (1, 0));
        assert_eq!(held.pi_cells[0].value, 0.006);
        assert!(held.pi.is_empty() && held.omega_cells.is_empty());
        let plan = model
            .compile()
            .unwrap()
            .with_held_parameters(&held)
            .unwrap();
        // Every effect stays free; only the cell has no coordinate.
        assert_eq!(plan.pi_free_dimension(), 3);
        assert_eq!(plan.pi_coordinate_dimension(), 5);
        assert_eq!(
            plan.pi_free_coordinate_entries(),
            vec![(0, 0), (1, 1), (2, 0), (2, 1), (2, 2)]
        );
        assert_eq!(plan.held_parameter_request().unwrap(), request);
        // A recompiling mutator carries the cell.
        let moved = plan
            .with_free_fixed_coordinates(&[math::ln(31.0), math::ln(5.0)])
            .unwrap();
        assert_eq!(moved.pi_held_cells, plan.pi_held_cells);
    }

    #[test]
    fn a_held_rho_cell_is_the_same_on_the_period_block() {
        let mut model = period_model();
        let rho = model.random_effects.len() - 1;
        model.random_effects[rho].covariance = vec![vec![0.05, 0.01], vec![0.01, 0.04]];
        let request =
            HeldParameterRequest::new(vec![cell("RHO", "KAPPA_PERIOD1", "KAPPA_PERIOD2")]);
        let held = resolve_held_parameters(&model, &request).unwrap();
        assert_eq!(held.rho_cells.len(), 1);
        let plan = model
            .compile()
            .unwrap()
            .with_held_parameters(&held)
            .unwrap();
        assert_eq!(plan.rho_coordinate_dimension(), 2);
        assert_eq!(plan.rho_free_coordinate_entries(), vec![(0, 0), (1, 1)]);
        assert_eq!(plan.held_parameter_request().unwrap(), request);
        // The Pi tier is untouched.
        assert_eq!(plan.pi_coordinate_dimension(), 6);
    }

    #[test]
    fn a_held_pi_cell_is_refused_where_it_has_no_chart() {
        let model = dense_occasion_model();
        // Inside a held group of the same block.
        let error = resolve_held_parameters(
            &model,
            &HeldParameterRequest::new(vec![
                cell("OMEGA", "ETA_CL_OCC1", "ETA_CL_OCC2"),
                group("OMEGA", &["ETA_CL_OCC2"]),
            ]),
        )
        .unwrap_err();
        assert_names(error, "held group");
        // Twice.
        assert_names(
            resolve_held_parameters(
                &model,
                &HeldParameterRequest::new(vec![
                    cell("OMEGA", "ETA_CL_OCC1", "ETA_CL_OCC2"),
                    cell("OMEGA", "ETA_CL_OCC2", "ETA_CL_OCC1"),
                ]),
            )
            .unwrap_err(),
            "more than once",
        );
        // A variance is not an interior cell.
        assert!(
            HeldParameterRequest::new(vec![cell("OMEGA", "ETA_CL_OCC1", "ETA_CL_OCC1")])
                .validate()
                .is_err()
        );
        // A pair that is not positive definite.
        let mut wide = dense_occasion_model();
        wide.random_effects[0].covariance[1][0] = 0.05;
        wide.random_effects[0].covariance[0][1] = 0.05;
        assert_names(
            resolve_held_parameters(
                &wide,
                &HeldParameterRequest::new(vec![cell("OMEGA", "ETA_CL_OCC1", "ETA_CL_OCC2")]),
            )
            .unwrap_err(),
            "not a positive definite pair",
        );
    }

    #[test]
    fn a_held_pi_correlation_is_the_same_rule_as_omegas() {
        let model = dense_occasion_model();
        let correlation = |a: &str, b: &str| HeldTarget::CorrelationCell {
            block: SemanticId("OMEGA".into()),
            effects: [SemanticId(a.into()), SemanticId(b.into())],
        };
        // Beside the group's first effect: held, at the correlation the declaration has.
        let held = resolve_held_parameters(
            &model,
            &HeldParameterRequest::new(vec![correlation("ETA_CL_OCC1", "ETA_CL_OCC2")]),
        )
        .unwrap();
        assert!(held.pi_cells[0].correlation);
        assert!((held.pi_cells[0].value - 0.006 / (0.02f64 * 0.03).sqrt()).abs() < 1e-15);
        // Beside a cell in another row, held: each reads only what is set.
        let held = resolve_held_parameters(
            &model,
            &HeldParameterRequest::new(vec![
                correlation("ETA_CL_OCC1", "ETA_CL_OCC2"),
                cell("OMEGA", "ETA_CL_OCC1", "ETA_CL_OCC3"),
            ]),
        )
        .unwrap();
        assert_eq!(held.pi_cells.len(), 2);
        assert_eq!(held.pi_cells.iter().filter(|c| c.correlation).count(), 1);
        // Beside a cell in the correlation's own row, refused: the entry reads the row the cell solves.
        assert_names(
            resolve_held_parameters(
                &model,
                &HeldParameterRequest::new(vec![
                    correlation("ETA_CL_OCC1", "ETA_CL_OCC3"),
                    cell("OMEGA", "ETA_CL_OCC2", "ETA_CL_OCC3"),
                ]),
            )
            .unwrap_err(),
            "a correlation and a covariance cell in one row",
        );
    }

    /// Issue #325: a Pi correlation beside a later column reorders the occasion block, as Omega's
    /// does, and the request is read back by name from the reordered plan.
    #[test]
    fn a_held_pi_correlation_beside_a_later_column_reorders_the_occasion_block() {
        let mut model = dense_occasion_model();
        model.random_effects[0].covariance[2][1] = 0.004;
        model.random_effects[0].covariance[1][2] = 0.004;
        let request = HeldParameterRequest::new(vec![HeldTarget::CorrelationCell {
            block: SemanticId("OMEGA".into()),
            effects: [
                SemanticId("ETA_CL_OCC3".into()),
                SemanticId("ETA_CL_OCC2".into()),
            ],
        }]);
        let held = resolve_held_parameters(&model, &request).unwrap();
        assert_eq!(held.reorders.len(), 1);
        assert_eq!(held.reorders[0].order, vec![1, 0, 2]);
        assert_eq!(held.pi_cells.len(), 1);
        assert_eq!((held.pi_cells[0].i, held.pi_cells[0].j), (2, 0));
        let plan = model
            .compile()
            .unwrap()
            .with_held_parameters(&held)
            .unwrap();
        let kappas: Vec<&str> = plan
            .occasion_block
            .as_ref()
            .unwrap()
            .kappa_ids
            .iter()
            .map(|id| id.0.as_str())
            .collect();
        assert_eq!(kappas, ["ETA_CL_OCC2", "ETA_CL_OCC1", "ETA_CL_OCC3"]);
        let pi = &plan.occasion_block.as_ref().unwrap().pi;
        assert_eq!((pi[0][0], pi[1][1], pi[2][0]), (0.03, 0.02, 0.004));
        let back = plan.held_parameter_request().unwrap();
        let again = resolve_held_parameters(&plan.model, &back).unwrap();
        assert!(again.reorders.is_empty());
        assert_eq!(again.pi_cells, held.pi_cells);
    }

    #[test]
    fn a_reorder_is_refused_where_a_mixture_class_overrides_the_block_by_position() {
        let mut model = base_model();
        model.random_effects[0].effects = vec![
            SemanticId("ETA_CL".into()),
            SemanticId("ETA_V".into()),
            SemanticId("ETA_KA".into()),
        ];
        model.random_effects[0].covariance = vec![
            vec![0.09, 0.01, 0.0],
            vec![0.01, 0.09, 0.02],
            vec![0.0, 0.02, 0.16],
        ];
        let request = HeldParameterRequest::new(vec![HeldTarget::CorrelationCell {
            block: SemanticId("OMEGA".into()),
            effects: [SemanticId("ETA_KA".into()), SemanticId("ETA_V".into())],
        }]);
        // Without a mixture it reorders...
        assert_eq!(
            resolve_held_parameters(&model, &request)
                .unwrap()
                .reorders
                .len(),
            1
        );
        // ...and a class that overrides the block's covariance, by position, refuses it by name.
        model.population_mixture = Some(crate::PopulationMixture {
            id: SemanticId("MIX".into()),
            classes: ["A", "B"]
                .iter()
                .map(|class| crate::MixtureClass {
                    id: SemanticId((*class).into()),
                    random_effect_covariance_overrides: BTreeMap::from([(
                        SemanticId("OMEGA".into()),
                        model.random_effects[0].covariance.clone(),
                    )]),
                    random_effect_covariance_cholesky_overrides: BTreeMap::new(),
                })
                .collect(),
            weights: crate::MixtureWeights::Fixed {
                values: vec![0.5, 0.5],
            },
        });
        assert_names(
            resolve_held_parameters(&model, &request).unwrap_err(),
            "overrides its covariance by position",
        );
        // A pair that is first already needs no reorder, so the mixture is no obstacle.
        let first = HeldParameterRequest::new(vec![HeldTarget::CorrelationCell {
            block: SemanticId("OMEGA".into()),
            effects: [SemanticId("ETA_V".into()), SemanticId("ETA_CL".into())],
        }]);
        assert!(resolve_held_parameters(&model, &first)
            .unwrap()
            .reorders
            .is_empty());
    }
}
