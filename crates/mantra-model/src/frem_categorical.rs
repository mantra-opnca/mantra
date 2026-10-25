//! Categorical FREM covariates (issue #302): the general location model.
//!
//! A categorical covariate `c` with levels `1..K` and a reference level `r` is a parent of the
//! FREM joint block. Within a category the response effects and the continuous covariate
//! coordinates are jointly Gaussian with the block's shared covariance, and only their mean
//! depends on the category (Olkin & Tate 1961; Schafer 1997):
//!
//! ```text
//! P(c = k) = pi_k,         (eta, z) | c = k ~ N((delta_k^eta, mu + delta_k^z), Omega),   delta_r = 0.
//! ```
//!
//! Several categorical covariates form a **cell table**, the product of their levels. The cell
//! probabilities are saturated: one relative logit per cell other than the reference cell (every
//! covariate at its reference level), so no independence between categorical covariates is
//! assumed. The mean shifts are **additive**: a main effect per covariate and level, plus the
//! interactions the section declares, and a cell's shift is the sum of the terms it matches.
//!
//! **How it compiles.** The cells become the classes of a synthetic `population_mixture`
//! ([`CELL_MIXTURE`]) on the desugared model, with the reference cell last so the mixture's
//! additive-log-ratio chart coordinates are exactly the relative logits. A subject whose cell is
//! observed is evaluated under that class alone, so its term is `ln pi_k` plus the class's
//! evaluation. A subject with a missing category is the exact finite mixture over the cells its
//! observed categories leave possible (`mantra_engine::frem::admissible_classes`). Nothing is
//! imputed.
//!
//! **The response-effect shift is a change of variable.** With `eta' = eta - delta_k^eta`,
//! `(eta', z - mu - delta_k^z) ~ N(0, Omega)` exactly. The prior on the effects the engine
//! integrates stays `N(0, Omega_eta)`, and every whitened basis, mode search and audit is the
//! one every model uses. Each read of a shifted response effect in the model is rewritten to
//! `eta' + delta_k^eta` ([`rewrite_response_shifts`]), and the shift parameters become fixed
//! effects of the desugared model, whose derivatives every closure already takes. The Laplace
//! approximation is translation invariant, so this is the same objective. A subject's reported
//! conditional mode is `eta'`, the effect within its category. The continuous coordinates' shift
//! moves the mean of the FREM term (`CompiledFremBlock::class_means`), and its parameters are
//! FREM chart coordinates beside the means.

use std::collections::{BTreeMap, BTreeSet};

use mantra_types::{math, MantraError, Result, SemanticId, Unit};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::{
    MixtureClass, MixtureWeights, ParameterDomain, ParameterRole, PopulationMixture,
    ScientificModel,
};

/// The id of the synthetic mixture whose classes are the cells.
pub const CELL_MIXTURE: &str = "__frem_cells";

/// One categorical covariate of a FREM section.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FremCategorical {
    /// The time-invariant categorical covariate it models (the event document's id).
    pub covariate: SemanticId,
    /// Its levels, which must be the event document's declared levels.
    pub levels: Vec<String>,
    /// The level every shift is measured from: its shift is zero.
    pub reference: String,
    pub model: FremCategoricalModel,
}

/// How a categorical covariate enters the joint block.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum FremCategoricalModel {
    /// The general location model: a cell probability and an additive mean shift per level.
    GeneralLocation {
        /// One entry per non-reference level that shifts anything; a level, or a target of a
        /// level, left out has a declared shift of zero.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        shifts: Vec<FremLevelShift>,
    },
    /// The latent threshold model, for an ordinal covariate whose `levels` are in their order:
    /// level `k` is observed exactly when the latent Gaussian coordinate `effect` lies in
    /// `(tau_{k-1}, tau_k]`. The coordinate is a trailing row of the joint block, after the
    /// continuous covariates' rows, with mean zero and joint factor diagonal one (what makes the
    /// thresholds identified); `thresholds` are the `K - 1` increasing `covariate_threshold`
    /// parameters. At most two ordinal covariates per model.
    Threshold {
        effect: SemanticId,
        thresholds: Vec<SemanticId>,
    },
}

/// The mean shift of one non-reference level.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FremLevelShift {
    pub level: String,
    /// Target (a response effect of the FREM block, or a continuous covariate coordinate) to its
    /// `covariate_level_shift` parameter.
    pub parameters: BTreeMap<SemanticId, SemanticId>,
}

/// A declared interaction between general-location categorical covariates: shifts of the cells
/// that match a combination of their levels, beyond the sum of the main effects.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FremInteraction {
    pub covariates: Vec<SemanticId>,
    pub shifts: Vec<FremInteractionShift>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FremInteractionShift {
    /// One non-reference level of each of the interaction's covariates.
    pub levels: BTreeMap<SemanticId, String>,
    pub parameters: BTreeMap<SemanticId, SemanticId>,
}

/// The saturated cell table's relative logits.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FremCells {
    /// One `covariate_cell_logit` parameter per cell other than the reference cell:
    /// `logit = ln(pi_cell / pi_reference)`.
    pub logits: Vec<FremCellLogit>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FremCellLogit {
    /// The cell: one level of every general-location categorical covariate.
    pub levels: BTreeMap<SemanticId, String>,
    pub parameter: SemanticId,
}

/// One compiled general-location categorical covariate.
#[derive(Debug, Clone, PartialEq)]
pub struct CompiledFremCategorical {
    pub covariate: SemanticId,
    pub levels: Vec<String>,
    pub reference: usize,
}

/// A shift term: the cells it applies to are those whose level of each named covariate (by
/// index into [`CompiledFremCategories::covariates`]) is the named level. One pair for a main
/// effect, several for an interaction.
pub type ShiftTerm = Vec<(usize, usize)>;

/// One declared shift: a term, its target and its parameter.
#[derive(Debug, Clone, PartialEq)]
pub struct CompiledFremShift {
    pub term: ShiftTerm,
    pub target: ShiftTarget,
    pub parameter: SemanticId,
    /// The parameter's value, for a shift of a covariate coordinate (a FREM chart coordinate).
    pub value: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShiftTarget {
    /// The response effect at this index of the plan's `eta_ids`.
    Response(usize),
    /// The continuous covariate coordinate at this index of the FREM block.
    Coordinate(usize),
}

/// The compiled cell table of a FREM block (see the module documentation).
#[derive(Debug, Clone, PartialEq)]
pub struct CompiledFremCategories {
    pub covariates: Vec<CompiledFremCategorical>,
    /// Each class's cell, one level index per covariate, in class order: the reference cell is
    /// last.
    pub cells: Vec<Vec<usize>>,
    /// The synthetic mixture's class id of each cell.
    pub class_ids: Vec<SemanticId>,
    /// The logit parameter of each class but the last.
    pub logits: Vec<SemanticId>,
    pub shifts: Vec<CompiledFremShift>,
    /// The FREM block's response effects, which [`ShiftTarget::Response`] indexes.
    pub response_effects: Vec<SemanticId>,
    /// The covariate-coordinate shifts that are held (a held-parameter request): not chart
    /// coordinates.
    pub held_shifts: BTreeSet<usize>,
}

impl CompiledFremCategories {
    /// Whether `term` applies to the cell of class `class`.
    pub fn matches(&self, term: &ShiftTerm, class: usize) -> bool {
        term.iter()
            .all(|&(covariate, level)| self.cells[class][covariate] == level)
    }

    /// The covariate-coordinate shifts, in declaration order: `(index into shifts)`.
    pub fn coordinate_shifts(&self) -> Vec<usize> {
        self.shifts
            .iter()
            .enumerate()
            .filter(|(_, shift)| matches!(shift.target, ShiftTarget::Coordinate(_)))
            .map(|(index, _)| index)
            .collect()
    }

    /// The covariate-coordinate shifts that are chart coordinates.
    pub fn free_coordinate_shifts(&self) -> Vec<usize> {
        self.coordinate_shifts()
            .into_iter()
            .filter(|index| !self.held_shifts.contains(index))
            .collect()
    }

    /// The shift of covariate coordinate `row` in class `class`.
    pub fn coordinate_shift(&self, class: usize, row: usize) -> f64 {
        self.shifts
            .iter()
            .filter(|shift| {
                shift.target == ShiftTarget::Coordinate(row) && self.matches(&shift.term, class)
            })
            .map(|shift| shift.value)
            .sum()
    }

    /// The class whose cell is `levels` (one level index per covariate).
    pub fn class_of(&self, levels: &[usize]) -> Option<usize> {
        self.cells.iter().position(|cell| cell == levels)
    }

    /// The cell's label, `COV=level` per covariate joined by `,`.
    pub fn cell_label(&self, class: usize) -> String {
        self.covariates
            .iter()
            .zip(&self.cells[class])
            .map(|(covariate, &level)| {
                format!("{}={}", covariate.covariate.0, covariate.levels[level])
            })
            .collect::<Vec<_>>()
            .join(",")
    }

    /// The cell probabilities from relative logits (one per class but the last).
    pub fn probabilities(logits: &[f64]) -> Vec<f64> {
        let mut terms = logits.to_vec();
        terms.push(0.0);
        let max = terms.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let total: f64 = terms.iter().map(|t| math::exp(t - max)).sum();
        terms.iter().map(|t| math::exp(t - max) / total).collect()
    }

    /// The relative logits of cell probabilities, `ln(p_k / p_last)`.
    pub fn logits_of(probabilities: &[f64]) -> Vec<f64> {
        let last = probabilities[probabilities.len() - 1];
        probabilities[..probabilities.len() - 1]
            .iter()
            .map(|p| math::ln(p / last))
            .collect()
    }
}

fn invalid(message: String) -> MantraError {
    MantraError::Validation(message)
}

/// Every level combination of `sizes`, in odometer order (the last covariate fastest).
fn cell_product(sizes: &[usize]) -> Vec<Vec<usize>> {
    let mut cells = vec![Vec::new()];
    for &size in sizes {
        let mut next = Vec::with_capacity(cells.len() * size);
        for cell in &cells {
            for level in 0..size {
                let mut extended = cell.clone();
                extended.push(level);
                next.push(extended);
            }
        }
        cells = next;
    }
    cells
}

/// What [`compile_categories`] needs to know of the FREM block it joins.
pub(crate) struct BlockContext<'a> {
    /// The response effects, in the plan's `eta_ids` order.
    pub response_effects: &'a [SemanticId],
    /// Each continuous covariate's coordinate effect and its mean's unit.
    pub coordinates: Vec<(&'a SemanticId, Unit)>,
    /// Ids of the continuous covariates (a categorical covariate must not repeat one).
    pub continuous_covariates: BTreeSet<&'a SemanticId>,
}

/// Checks the categorical part of a FREM section and compiles its cell table. `None` when the
/// section declares no categorical covariate.
pub(crate) fn compile_categories(
    model: &ScientificModel,
    categorical: &[FremCategorical],
    interactions: &[FremInteraction],
    cells: Option<&FremCells>,
    context: &BlockContext<'_>,
) -> Result<Option<CompiledFremCategories>> {
    let named_roles = [
        ParameterRole::CovariateLevelShift,
        ParameterRole::CovariateCellLogit,
    ];
    if categorical.is_empty() {
        if !interactions.is_empty() || cells.is_some() {
            return Err(invalid(
                "a `frem` section declares interactions or cells but no categorical covariate"
                    .into(),
            ));
        }
        if let Some(parameter) = model
            .parameters
            .iter()
            .find(|p| named_roles.contains(&p.role))
        {
            return Err(invalid(format!(
                "parameter {} has a categorical FREM role but the `frem` section declares no \
                 categorical covariate",
                parameter.id.0
            )));
        }
        return Ok(None);
    }
    let parameter = |id: &SemanticId| {
        model
            .parameters
            .iter()
            .find(|p| p.id == *id)
            .ok_or_else(|| {
                invalid(format!(
                    "the `frem` section names parameter {}, which is not declared",
                    id.0
                ))
            })
    };
    let mut named: BTreeSet<SemanticId> = BTreeSet::new();
    let mut claim = |id: &SemanticId| -> Result<()> {
        if !named.insert(id.clone()) {
            return Err(invalid(format!(
                "parameter {} is named more than once by the `frem` section",
                id.0
            )));
        }
        Ok(())
    };

    let mut compiled = Vec::with_capacity(categorical.len());
    let mut seen = BTreeSet::new();
    for declaration in categorical {
        let name = &declaration.covariate.0;
        if !seen.insert(&declaration.covariate)
            || context
                .continuous_covariates
                .contains(&declaration.covariate)
        {
            return Err(invalid(format!(
                "a `frem` section names covariate {name} more than once"
            )));
        }
        if declaration.levels.len() < 2 {
            return Err(invalid(format!(
                "categorical FREM covariate {name} declares {} level(s); it needs at least two",
                declaration.levels.len()
            )));
        }
        let unique: BTreeSet<&String> = declaration.levels.iter().collect();
        if unique.len() != declaration.levels.len() {
            return Err(invalid(format!(
                "categorical FREM covariate {name} declares a level more than once"
            )));
        }
        let reference = declaration
            .levels
            .iter()
            .position(|level| *level == declaration.reference)
            .ok_or_else(|| {
                invalid(format!(
                    "categorical FREM covariate {name}'s reference {} is not one of its levels",
                    declaration.reference
                ))
            })?;
        compiled.push(CompiledFremCategorical {
            covariate: declaration.covariate.clone(),
            levels: declaration.levels.clone(),
            reference,
        });
    }
    let level_index = |covariate: usize, level: &str| -> Result<usize> {
        compiled[covariate]
            .levels
            .iter()
            .position(|l| l == level)
            .ok_or_else(|| {
                invalid(format!(
                    "categorical FREM covariate {} has no level {level}",
                    compiled[covariate].covariate.0
                ))
            })
    };
    let covariate_index = |id: &SemanticId| -> Result<usize> {
        compiled
            .iter()
            .position(|c| c.covariate == *id)
            .ok_or_else(|| {
                invalid(format!(
                    "the `frem` section names {} as a categorical covariate, but it declares no \
                     categorical covariate {}",
                    id.0, id.0
                ))
            })
    };
    let target_of = |target: &SemanticId| -> Result<(ShiftTarget, Option<Unit>)> {
        if let Some(index) = context.response_effects.iter().position(|e| e == target) {
            return Ok((ShiftTarget::Response(index), None));
        }
        if let Some(index) = context.coordinates.iter().position(|(e, _)| *e == target) {
            return Ok((
                ShiftTarget::Coordinate(index),
                Some(context.coordinates[index].1.clone()),
            ));
        }
        Err(invalid(format!(
            "a categorical FREM shift targets {}, which is neither a response effect of the FREM \
             block nor a continuous covariate coordinate",
            target.0
        )))
    };
    let mut shifts = Vec::new();
    let mut add_shifts = |term: ShiftTerm,
                          parameters: &BTreeMap<SemanticId, SemanticId>,
                          what: &str,
                          claim: &mut dyn FnMut(&SemanticId) -> Result<()>|
     -> Result<()> {
        for (target, id) in parameters {
            claim(id)?;
            let declared = parameter(id)?;
            if declared.role != ParameterRole::CovariateLevelShift
                || declared.domain != ParameterDomain::Real
            {
                return Err(invalid(format!(
                    "{what}'s shift parameter {} must have role 'covariate_level_shift' and \
                     domain 'real'",
                    id.0
                )));
            }
            let (target, unit) = target_of(target)?;
            if let Some(unit) = unit {
                let agree = match (declared.unit.signature(), unit.signature()) {
                    (Ok(have), Ok(want)) => {
                        have.dimension() == want.dimension()
                            && (have.scale() / want.scale() - 1.0).abs() <= 1e-12
                    }
                    _ => false,
                };
                if !agree {
                    return Err(invalid(format!(
                        "{what}'s shift parameter {} is in {}, but it shifts a coordinate whose \
                         mean is in {}",
                        id.0, declared.unit.symbol, unit.symbol
                    )));
                }
            }
            shifts.push(CompiledFremShift {
                term: term.clone(),
                target,
                parameter: id.clone(),
                value: declared.value,
            });
        }
        Ok(())
    };
    for (covariate, declaration) in categorical.iter().enumerate() {
        let FremCategoricalModel::GeneralLocation { shifts: declared } = &declaration.model else {
            unreachable!("compile_categories is given the general-location covariates");
        };
        let mut levels_seen = BTreeSet::new();
        for shift in declared {
            let level = level_index(covariate, &shift.level)?;
            let what = format!(
                "categorical FREM covariate {} level {}",
                declaration.covariate.0, shift.level
            );
            if level == compiled[covariate].reference {
                return Err(invalid(format!(
                    "{what} is the reference level, whose shift is zero by definition"
                )));
            }
            if !levels_seen.insert(level) {
                return Err(invalid(format!("{what} is listed more than once")));
            }
            add_shifts(
                vec![(covariate, level)],
                &shift.parameters,
                &what,
                &mut claim,
            )?;
        }
    }
    let mut interaction_terms = BTreeSet::new();
    for interaction in interactions {
        let members: Vec<usize> = interaction
            .covariates
            .iter()
            .map(&covariate_index)
            .collect::<Result<_>>()?;
        let distinct: BTreeSet<usize> = members.iter().copied().collect();
        if distinct.len() != members.len() || members.len() < 2 {
            return Err(invalid(
                "a FREM interaction names at least two distinct categorical covariates".into(),
            ));
        }
        for shift in &interaction.shifts {
            let given: BTreeSet<&SemanticId> = shift.levels.keys().collect();
            let wanted: BTreeSet<&SemanticId> = interaction.covariates.iter().collect();
            if given != wanted {
                return Err(invalid(
                    "a FREM interaction shift names one level of each of its interaction's \
                     covariates, and no other"
                        .into(),
                ));
            }
            let mut term: ShiftTerm = Vec::with_capacity(members.len());
            for (id, level) in &shift.levels {
                let covariate = covariate_index(id)?;
                let level = level_index(covariate, level)?;
                if level == compiled[covariate].reference {
                    return Err(invalid(format!(
                        "a FREM interaction shift names reference level {} of {}; an interaction \
                         is between non-reference levels",
                        compiled[covariate].levels[level], id.0
                    )));
                }
                term.push((covariate, level));
            }
            term.sort_unstable();
            if !interaction_terms.insert(term.clone()) {
                return Err(invalid(
                    "a FREM interaction shift is declared more than once".into(),
                ));
            }
            let what = format!(
                "FREM interaction {}",
                shift
                    .levels
                    .iter()
                    .map(|(c, l)| format!("{}={l}", c.0))
                    .collect::<Vec<_>>()
                    .join(",")
            );
            add_shifts(term, &shift.parameters, &what, &mut claim)?;
        }
    }

    // The cell table: odometer order, then the reference cell moved last.
    let sizes: Vec<usize> = compiled.iter().map(|c| c.levels.len()).collect();
    let reference_cell: Vec<usize> = compiled.iter().map(|c| c.reference).collect();
    let mut table: Vec<Vec<usize>> = cell_product(&sizes)
        .into_iter()
        .filter(|cell| *cell != reference_cell)
        .collect();
    table.push(reference_cell);
    let cells = cells.ok_or_else(|| {
        invalid(format!(
            "a `frem` section with categorical covariates declares their cell table's logits \
             (`cells`): {} non-reference cells",
            table.len() - 1
        ))
    })?;
    let mut logits: Vec<Option<SemanticId>> = vec![None; table.len() - 1];
    for logit in &cells.logits {
        let given: BTreeSet<&SemanticId> = logit.levels.keys().collect();
        let wanted: BTreeSet<&SemanticId> = compiled.iter().map(|c| &c.covariate).collect();
        if given != wanted {
            return Err(invalid(format!(
                "FREM cell logit {} names a level of {} covariates; a cell names one level of \
                 every categorical covariate",
                logit.parameter.0,
                given.len()
            )));
        }
        let mut cell = vec![0; compiled.len()];
        for (id, level) in &logit.levels {
            let covariate = covariate_index(id)?;
            cell[covariate] = level_index(covariate, level)?;
        }
        let class = table.iter().position(|c| *c == cell).expect("a full cell");
        if class == table.len() - 1 {
            return Err(invalid(format!(
                "FREM cell logit {} names the reference cell, whose logit is zero by definition",
                logit.parameter.0
            )));
        }
        if logits[class].is_some() {
            return Err(invalid(format!(
                "FREM cell {} has more than one logit",
                logit
                    .levels
                    .iter()
                    .map(|(covariate, level)| format!("{}={level}", covariate.0))
                    .collect::<Vec<_>>()
                    .join(",")
            )));
        }
        claim(&logit.parameter)?;
        let declared = parameter(&logit.parameter)?;
        if declared.role != ParameterRole::CovariateCellLogit
            || declared.domain != ParameterDomain::Real
            || !declared.value.is_finite()
        {
            return Err(invalid(format!(
                "FREM cell logit {} must have role 'covariate_cell_logit', domain 'real' and a \
                 finite value",
                logit.parameter.0
            )));
        }
        let dimensionless = declared.unit.signature().is_ok_and(|s| {
            s.dimension()
                == Unit { symbol: "1".into() }
                    .signature()
                    .expect("1")
                    .dimension()
        });
        if !dimensionless {
            return Err(invalid(format!(
                "FREM cell logit {} is a log-odds and is dimensionless, not {}",
                logit.parameter.0, declared.unit.symbol
            )));
        }
        logits[class] = Some(logit.parameter.clone());
    }
    let logits = logits
        .into_iter()
        .enumerate()
        .map(|(class, logit)| {
            logit.ok_or_else(|| {
                invalid(format!(
                    "FREM cell {} has no logit; the cell table is saturated, so every cell but \
                     the reference cell declares one",
                    table[class]
                        .iter()
                        .zip(&compiled)
                        .map(|(&l, c)| format!("{}={}", c.covariate.0, c.levels[l]))
                        .collect::<Vec<_>>()
                        .join(",")
                ))
            })
        })
        .collect::<Result<Vec<_>>>()?;
    if let Some(orphan) = model
        .parameters
        .iter()
        .find(|p| named_roles.contains(&p.role) && !named.contains(&p.id))
    {
        return Err(invalid(format!(
            "parameter {} has a categorical FREM role but the `frem` section never names it",
            orphan.id.0
        )));
    }
    let mut categories = CompiledFremCategories {
        covariates: compiled,
        cells: table,
        class_ids: Vec::new(),
        logits,
        shifts,
        response_effects: context.response_effects.to_vec(),
        held_shifts: BTreeSet::new(),
    };
    categories.class_ids = (0..categories.cells.len())
        .map(|class| SemanticId(format!("__frem_cell::{}", categories.cell_label(class))))
        .collect();
    Ok(Some(categories))
}

impl CompiledFremCategories {
    /// The synthetic mixture over the cells, at the logits' current values in `model`.
    pub(crate) fn mixture(&self, model: &ScientificModel) -> Result<PopulationMixture> {
        let logits: Vec<f64> = self
            .logits
            .iter()
            .map(|id| {
                model
                    .parameters
                    .iter()
                    .find(|p| p.id == *id)
                    .map(|p| p.value)
                    .expect("checked by compile_categories")
            })
            .collect();
        let probabilities = Self::probabilities(&logits);
        if probabilities.iter().any(|p| !(*p > 0.0 && p.is_finite())) {
            return Err(invalid(format!(
                "FREM cell logits {logits:?} give a cell probability of zero in floating point"
            )));
        }
        Ok(PopulationMixture {
            id: SemanticId(CELL_MIXTURE.into()),
            classes: self
                .class_ids
                .iter()
                .map(|id| MixtureClass {
                    id: id.clone(),
                    random_effect_covariance_overrides: BTreeMap::new(),
                    random_effect_covariance_cholesky_overrides: BTreeMap::new(),
                })
                .collect(),
            weights: MixtureWeights::Fit {
                initial: probabilities,
            },
        })
    }

    /// The class indicator `sum_{cells in term} [class == cell]` as an expression.
    fn indicator(&self, term: &ShiftTerm) -> serde_json::Value {
        let leaves: Vec<serde_json::Value> = (0..self.cells.len())
            .filter(|&class| self.matches(term, class))
            .map(|class| {
                serde_json::json!({
                    "op": "mixture_class_equals",
                    "mixture": CELL_MIXTURE,
                    "class": self.class_ids[class].0,
                })
            })
            .collect();
        if leaves.len() == 1 {
            leaves.into_iter().next().expect("one")
        } else {
            serde_json::json!({"op": "add", "args": leaves})
        }
    }
}

/// The response effects' shifts (see the module documentation): every read of a shifted
/// response effect, at any depth of any expression of `model` (individual parameters,
/// `generic_ode` dynamics, likelihoods, inside a random-effect transform), becomes
/// `eta' + sum_terms [cell in term] delta`, and every shift parameter becomes a structural fixed
/// effect. Runs after the random-effect transforms are desugared, so a transform `h(eta)` becomes
/// `h(eta' + delta)`.
pub(crate) fn rewrite_response_shifts(
    model: &ScientificModel,
    categories: &CompiledFremCategories,
) -> Result<ScientificModel> {
    let response_effects = &categories.response_effects;
    let mut additions: BTreeMap<String, Vec<serde_json::Value>> = BTreeMap::new();
    for shift in &categories.shifts {
        if let ShiftTarget::Response(index) = shift.target {
            additions
                .entry(response_effects[index].0.clone())
                .or_default()
                .push(serde_json::json!({
                    "op": "multiply",
                    "args": [categories.indicator(&shift.term), {"op": "fixed", "id": shift.parameter.0}],
                }));
        }
    }
    let mut rewritten = model.clone();
    for parameter in &mut rewritten.parameters {
        if parameter.role == ParameterRole::CovariateLevelShift
            && categories.shifts.iter().any(|shift| {
                shift.parameter == parameter.id && matches!(shift.target, ShiftTarget::Response(_))
            })
        {
            parameter.role = ParameterRole::Structural;
        }
    }
    if additions.is_empty() {
        return Ok(rewritten);
    }
    let mut value = serde_json::to_value(&rewritten)
        .map_err(|error| MantraError::Serialization(error.to_string()))?;
    rewrite_leaves(&mut value, &additions);
    serde_json::from_value(value).map_err(|error| MantraError::Serialization(error.to_string()))
}

fn rewrite_leaves(
    value: &mut serde_json::Value,
    additions: &BTreeMap<String, Vec<serde_json::Value>>,
) {
    match value {
        serde_json::Value::Object(object) => {
            if object.get("op").and_then(serde_json::Value::as_str) == Some("random_effect") {
                if let Some(terms) = object
                    .get("id")
                    .and_then(serde_json::Value::as_str)
                    .and_then(|id| additions.get(id))
                {
                    let leaf = serde_json::Value::Object(object.clone());
                    let mut args = vec![leaf];
                    args.extend(terms.iter().cloned());
                    *value = serde_json::json!({"op": "add", "args": args});
                    return;
                }
            }
            for child in object.values_mut() {
                rewrite_leaves(child, additions);
            }
        }
        serde_json::Value::Array(items) => {
            for item in items {
                rewrite_leaves(item, additions);
            }
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use crate::{load_model_package, ExecutableModelPlan};
    use serde_json::{json, Value};

    const TUKEY: &str = include_str!("../../../fixtures/one_compartment_oral_tukey_gh.model.json");

    /// The Tukey g-h fixture with a binary categorical FREM covariate shifting `ETA_CL`.
    fn document() -> Value {
        let mut document: Value = serde_json::from_str(TUKEY).unwrap();
        let model = &mut document["scientific_model"];
        let parameters = model["parameters"].as_array_mut().unwrap();
        parameters.push(
            json!({"id": "D_F_CL", "value": 0.3, "unit": {"symbol": "1"},
            "domain": "real", "role": "covariate_level_shift"}),
        );
        parameters.push(
            json!({"id": "LOGIT_F", "value": -0.2, "unit": {"symbol": "1"},
            "domain": "real", "role": "covariate_cell_logit"}),
        );
        model["frem"] = json!({
            "categorical": [{"covariate": "SEX", "levels": ["M", "F"], "reference": "M",
                "model": {"kind": "general_location",
                          "shifts": [{"level": "F", "parameters": {"ETA_CL": "D_F_CL"}}]}}],
            "cells": {"logits": [{"levels": {"SEX": "F"}, "parameter": "LOGIT_F"}]}
        });
        document
    }

    fn compile(document: &Value) -> mantra_types::Result<ExecutableModelPlan> {
        load_model_package(&serde_json::to_vec(document).unwrap())?
            .package
            .compile()
    }

    fn refusal(document: &Value) -> String {
        compile(document).unwrap_err().to_string()
    }

    fn contains_op(value: &Value, op: &str) -> bool {
        match value {
            Value::Object(object) => {
                object.get("op").and_then(Value::as_str) == Some(op)
                    || object.values().any(|child| contains_op(child, op))
            }
            Value::Array(items) => items.iter().any(|item| contains_op(item, op)),
            _ => false,
        }
    }

    #[test]
    fn a_shift_lands_inside_the_random_effect_transform() {
        let plan = compile(&document()).unwrap();
        let clearance = serde_json::to_value(
            &plan.individual_parameter_definitions[&mantra_types::SemanticId("CL_i".into())],
        )
        .unwrap();
        // `h(eta' + delta)`: the class indicator is inside the transform, and nowhere else.
        fn transformed(value: &Value) -> Option<&Value> {
            match value {
                Value::Object(object) => {
                    if object.get("op").and_then(Value::as_str) == Some("transformed_random_effect")
                    {
                        return object.get("transformed");
                    }
                    object.values().find_map(transformed)
                }
                Value::Array(items) => items.iter().find_map(transformed),
                _ => None,
            }
        }
        let inner = transformed(&clearance).expect("the transform is kept");
        assert!(contains_op(inner, "mixture_class_equals"));
        let mut outside = clearance.clone();
        fn strip(value: &mut Value) {
            match value {
                Value::Object(object) => {
                    if object.get("op").and_then(Value::as_str) == Some("transformed_random_effect")
                    {
                        object.remove("transformed");
                    }
                    object.values_mut().for_each(strip);
                }
                Value::Array(items) => items.iter_mut().for_each(strip),
                _ => {}
            }
        }
        strip(&mut outside);
        assert!(!contains_op(&outside, "mixture_class_equals"));
        // The shift is a fixed effect of the compiled model, the logit is not.
        assert!(plan.fixed_parameter_ids.iter().any(|id| id.0 == "D_F_CL"));
        assert!(!plan.fixed_parameter_ids.iter().any(|id| id.0 == "LOGIT_F"));
        // The authored model keeps its own roles and no mixture.
        assert!(plan.model.population_mixture.is_none());
    }

    #[test]
    fn the_section_refuses_what_it_cannot_score_by_name() {
        let mut reference_shift = document();
        reference_shift["scientific_model"]["frem"]["categorical"][0]["model"]["shifts"][0]
            ["level"] = json!("M");
        assert!(refusal(&reference_shift).contains("reference level"));

        let mut no_logit = document();
        no_logit["scientific_model"]["frem"]["cells"]["logits"] = json!([]);
        no_logit["scientific_model"]["parameters"]
            .as_array_mut()
            .unwrap()
            .retain(|p| p["id"] != "LOGIT_F");
        assert!(refusal(&no_logit).contains("has no logit"));

        let mut reference_logit = document();
        reference_logit["scientific_model"]["frem"]["cells"]["logits"][0]["levels"]["SEX"] =
            json!("M");
        assert!(refusal(&reference_logit).contains("reference cell"));

        let mut read = document();
        read["scientific_model"]["individual_parameters"][1]["expression"] = json!({
            "op": "multiply", "args": [{"op": "fixed", "id": "V"}, {"op": "fixed", "id": "D_F_CL"}]});
        assert!(refusal(&read).contains("applies"));

        let mut categorical_read = document();
        categorical_read["scientific_model"]["individual_parameters"][1]["expression"] = json!({
            "op": "categorical_select", "covariate": "SEX", "cmp": "eq", "value": "F",
            "then": {"op": "fixed", "id": "V"}, "otherwise": {"op": "fixed", "id": "Ka"}});
        assert!(refusal(&categorical_read).contains("directly"));

        let mut orphan = document();
        orphan["scientific_model"]["parameters"]
            .as_array_mut()
            .unwrap()
            .push(
                json!({"id": "D_X", "value": 0.0, "unit": {"symbol": "1"}, "domain": "real",
                         "role": "covariate_level_shift"}),
            );
        assert!(refusal(&orphan).contains("never names it"));

        let mut wrong_target = document();
        wrong_target["scientific_model"]["frem"]["categorical"][0]["model"]["shifts"][0]
            ["parameters"] = json!({"CL": "D_F_CL"});
        assert!(refusal(&wrong_target).contains("neither a response effect"));

        let mut one_level = document();
        one_level["scientific_model"]["frem"]["categorical"][0]["levels"] = json!(["M"]);
        assert!(refusal(&one_level).contains("at least two"));

        let mut mixture = document();
        mixture["scientific_model"]["population_mixture"] = json!({"id": "MIX",
            "classes": [{"id": "A"}, {"id": "B"}], "weights": {"kind": "fixed", "values": [0.5, 0.5]}});
        assert!(refusal(&mixture).contains("population mixture"));
    }
}
