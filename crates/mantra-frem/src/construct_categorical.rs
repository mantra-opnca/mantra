//! The categorical covariates of a FREM construction (issue #302): their cell table, its
//! support in the data, and the starting point of the general location model.
//!
//! Every level is read from the event document's declaration, the reference from the request.
//! A cell observed in fewer subjects than the request's `minimum_cell_subjects` is refused by
//! name, never pooled with another. The starting point is read off the data:
//!
//! - each cell's logit is `ln(n_cell / n_reference)`, over the subjects whose cell is observed;
//! - a level's shift of a continuous covariate's coordinate is its mean there minus the
//!   reference level's (a main effect; an interaction starts at zero);
//! - a level's shift of a response effect starts at zero, where the base model is;
//! - the continuous coordinates' means and covariance are then the within-cell ones: each
//!   subject's coordinates less its cell's shifts, over the subjects whose cells are observed.

use std::collections::{BTreeMap, BTreeSet};

use mantra_data::{DeclaredValueType, EventKind, SegmentedPopulation, SeriesValue};
use mantra_model::frem_categorical::{
    FremCategorical, FremCategoricalModel, FremCellLogit, FremCells, FremInteraction,
    FremInteractionShift, FremLevelShift,
};
use mantra_model::SemanticId;
use mantra_types::{math, MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::request::FremConstructionRequest;

fn refuse(message: String) -> MantraError {
    MantraError::Validation(message)
}

/// One categorical covariate as the data have it.
pub(crate) struct CategoricalData {
    pub covariate: String,
    pub levels: Vec<String>,
    pub reference: usize,
    /// Each subject's level, `None` where a declared missing state is recorded.
    pub subjects: Vec<Option<usize>>,
    pub missing: BTreeMap<String, usize>,
}

/// One declared shift of the construction.
pub(crate) struct Shift {
    /// `(categorical covariate, level)` pairs: one for a main effect, several for an interaction.
    pub term: Vec<(usize, usize)>,
    /// The effect it shifts: a response effect, or a continuous covariate's coordinate.
    pub target: String,
    /// The continuous covariate whose coordinate it shifts, where it is one.
    pub coordinate: Option<usize>,
    pub parameter: String,
    pub unit: String,
    pub initial: f64,
}

/// The categorical part of a construction.
pub(crate) struct Categories {
    pub data: Vec<CategoricalData>,
    /// The cell table, reference cell last.
    pub cells: Vec<Vec<usize>>,
    /// Each subject's cell, where every one of its categories is observed.
    pub cell_of_subject: Vec<Option<usize>>,
    pub counts: Vec<usize>,
    pub shifts: Vec<Shift>,
    /// Each non-reference cell's logit parameter and its initial value.
    pub logits: Vec<(String, f64)>,
}

/// What a construction's record says of its categorical covariates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FremCategoricalRecord {
    pub covariate: String,
    pub levels: Vec<String>,
    pub reference: String,
    /// The subjects recording each level.
    pub observed: BTreeMap<String, usize>,
    /// The subjects carrying each declared missing state.
    pub missing: BTreeMap<String, usize>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FremCellRecord {
    pub levels: BTreeMap<String, String>,
    /// The subjects whose every category is observed and is this cell's.
    pub observed_subjects: usize,
    pub initial_probability: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub logit: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FremShiftRecord {
    pub parameter: String,
    pub levels: BTreeMap<String, String>,
    pub target: String,
    pub initial: f64,
}

/// A parameter id from its parts, every character outside `[A-Za-z0-9_]` written as `_`.
fn identifier(parts: &[&str]) -> String {
    parts
        .iter()
        .map(|part| {
            part.chars()
                .map(|c| {
                    if c.is_ascii_alphanumeric() || c == '_' {
                        c
                    } else {
                        '_'
                    }
                })
                .collect::<String>()
        })
        .collect::<Vec<_>>()
        .join("_")
}

fn categorical_data(
    population: &SegmentedPopulation,
    covariate: &str,
    reference: &str,
) -> Result<CategoricalData> {
    if population.declarations.series(covariate).is_some() {
        return Err(refuse(format!(
            "covariate {covariate} is a time-varying series; a baseline FREM covariate is a \
             time-invariant `covariates` declaration"
        )));
    }
    let declaration = population
        .declarations
        .covariate(covariate)
        .ok_or_else(|| {
            refuse(format!(
                "covariate {covariate} is not declared by the event document"
            ))
        })?;
    let DeclaredValueType::Categorical { levels } = &declaration.value else {
        return Err(refuse(format!(
            "covariate {covariate} is requested as categorical, but the event document declares \
             it numeric or a marker; a numeric covariate is a continuous FREM covariate"
        )));
    };
    let reference = levels.iter().position(|l| l == reference).ok_or_else(|| {
        refuse(format!(
            "categorical covariate {covariate}'s reference {reference} is not one of its declared \
             levels {levels:?}"
        ))
    })?;
    let mut subjects = Vec::with_capacity(population.subjects.len());
    let mut missing = BTreeMap::new();
    for subject in &population.subjects {
        let record = subject
            .events
            .iter()
            .find_map(|record| match &record.event {
                EventKind::CovariateValue {
                    covariate: id,
                    value,
                    missing,
                } if id == covariate => Some((value.clone(), missing.clone())),
                _ => None,
            });
        match record {
            Some((Some(SeriesValue::Level(level)), None)) => {
                subjects.push(Some(levels.iter().position(|l| *l == level).ok_or_else(
                    || {
                        refuse(format!(
                            "subject {} records level {level} of {covariate}, which is not \
                             declared",
                            subject.subject.0
                        ))
                    },
                )?));
            }
            Some((None, Some(state))) => {
                *missing.entry(state).or_default() += 1;
                subjects.push(None);
            }
            _ => {
                return Err(refuse(format!(
                    "subject {} has no level or declared missing state for covariate \
                     {covariate}",
                    subject.subject.0
                )))
            }
        }
    }
    Ok(CategoricalData {
        covariate: covariate.into(),
        levels: levels.clone(),
        reference,
        subjects,
        missing,
    })
}

/// Every level combination, the last covariate fastest, with the reference cell moved last.
fn cell_table(data: &[CategoricalData]) -> Vec<Vec<usize>> {
    let mut cells: Vec<Vec<usize>> = vec![Vec::new()];
    for covariate in data {
        cells = cells
            .into_iter()
            .flat_map(|cell| {
                (0..covariate.levels.len()).map(move |level| {
                    let mut cell = cell.clone();
                    cell.push(level);
                    cell
                })
            })
            .collect();
    }
    let reference: Vec<usize> = data.iter().map(|c| c.reference).collect();
    cells.retain(|cell| *cell != reference);
    cells.push(reference);
    cells
}

/// One continuous covariate the categorical shifts may target: its id, its coordinate's effect,
/// the unit of its mean, and its coordinates by subject.
pub(crate) struct Continuous<'a> {
    pub covariate: &'a str,
    pub effect: String,
    pub unit: String,
    pub coordinates: &'a [Option<f64>],
}

/// The categorical part of a construction (see the module documentation); `None` without
/// categorical covariates. `response` are the response effects the shifts target by default.
pub(crate) fn categories(
    population: &SegmentedPopulation,
    request: &FremConstructionRequest,
    response: &[String],
    continuous: &[Continuous<'_>],
    taken: &BTreeSet<String>,
    diagnostics: &mut Vec<String>,
) -> Result<Option<Categories>> {
    let general: Vec<&crate::request::FremCategoricalRequest> = request
        .categorical
        .iter()
        .filter(|c| c.model == crate::request::FremCategoricalRequestModel::GeneralLocation)
        .collect();
    if general.is_empty() {
        if !request.interactions.is_empty() {
            return Err(refuse(
                "an interaction names categorical covariates under the general location model, \
                 and the request has none"
                    .into(),
            ));
        }
        return Ok(None);
    }
    let data: Vec<CategoricalData> = general
        .iter()
        .map(|c| categorical_data(population, &c.covariate, &c.reference))
        .collect::<Result<_>>()?;
    let cells = cell_table(&data);
    let n = population.subjects.len();
    let cell_of_subject: Vec<Option<usize>> = (0..n)
        .map(|s| {
            let levels: Option<Vec<usize>> = data.iter().map(|c| c.subjects[s]).collect();
            levels.and_then(|levels| cells.iter().position(|cell| *cell == levels))
        })
        .collect();
    let mut counts = vec![0usize; cells.len()];
    for cell in cell_of_subject.iter().flatten() {
        counts[*cell] += 1;
    }
    let label = |cell: &[usize]| -> String {
        data.iter()
            .zip(cell)
            .map(|(c, &l)| format!("{}={}", c.covariate, c.levels[l]))
            .collect::<Vec<_>>()
            .join(",")
    };
    for (cell, &count) in cells.iter().zip(&counts) {
        if count < request.minimum_cell_subjects.max(1) {
            return Err(refuse(format!(
                "cell {} is observed in {count} subject(s), fewer than the request's \
                 minimum_cell_subjects ({}): its probability and shifts are not estimable from \
                 the data, and a sparse level is refused, never pooled with another",
                label(cell),
                request.minimum_cell_subjects
            )));
        }
    }

    // Shift targets: response effects or continuous covariates' coordinates, by effect id or by
    // covariate id.
    let target_of = |name: &str| -> Result<(String, Option<usize>)> {
        if response.iter().any(|r| r == name) {
            return Ok((name.to_string(), None));
        }
        if let Some(index) = continuous
            .iter()
            .position(|c| c.effect == name || c.covariate == name)
        {
            return Ok((continuous[index].effect.clone(), Some(index)));
        }
        Err(refuse(format!(
            "a categorical shift targets {name}, which is neither a targeted response effect \
             nor a continuous covariate of the request"
        )))
    };
    let targets_of = |requested: &Option<Vec<String>>| -> Result<Vec<(String, Option<usize>)>> {
        match requested {
            Some(names) => names.iter().map(|name| target_of(name)).collect(),
            None => Ok(response
                .iter()
                .map(|r| (r.clone(), None))
                .chain(
                    continuous
                        .iter()
                        .enumerate()
                        .map(|(index, c)| (c.effect.clone(), Some(index))),
                )
                .collect()),
        }
    };
    let mut used: BTreeSet<String> = taken.clone();
    let mut claim = |id: String| -> Result<String> {
        if !used.insert(id.clone()) {
            return Err(refuse(format!(
                "the parameter id {id} the construction would add is already taken"
            )));
        }
        Ok(id)
    };
    let mut shifts = Vec::new();
    let mut targets_by_covariate = Vec::with_capacity(data.len());
    for (index, (requested, covariate)) in general.iter().zip(&data).enumerate() {
        let targets = targets_of(&requested.shifts)?;
        for level in (0..covariate.levels.len()).filter(|&l| l != covariate.reference) {
            for (target, coordinate) in &targets {
                // A coordinate's shift starts at its level's mean less the reference level's.
                let initial = match coordinate {
                    Some(k) => {
                        let mean_at = |wanted: usize| -> Option<f64> {
                            let values: Vec<f64> = (0..n)
                                .filter(|&s| covariate.subjects[s] == Some(wanted))
                                .filter_map(|s| continuous[*k].coordinates[s])
                                .collect();
                            (!values.is_empty())
                                .then(|| values.iter().sum::<f64>() / values.len() as f64)
                        };
                        match (mean_at(level), mean_at(covariate.reference)) {
                            (Some(here), Some(reference)) => here - reference,
                            _ => {
                                diagnostics.push(format!(
                                    "{} is recorded in no subject of level {} or of the reference \
                                     level of {}: its shift starts at zero",
                                    continuous[*k].covariate,
                                    covariate.levels[level],
                                    covariate.covariate
                                ));
                                0.0
                            }
                        }
                    }
                    None => 0.0,
                };
                shifts.push(Shift {
                    term: vec![(index, level)],
                    target: target.clone(),
                    coordinate: *coordinate,
                    parameter: claim(identifier(&[
                        "D",
                        &covariate.covariate,
                        &covariate.levels[level],
                        target,
                    ]))?,
                    unit: coordinate.map_or_else(|| "1".into(), |k| continuous[k].unit.clone()),
                    initial,
                });
            }
        }
        targets_by_covariate.push(targets);
    }
    for members in &request.interactions {
        let indices: Vec<usize> = members
            .iter()
            .map(|name| {
                data.iter()
                    .position(|c| c.covariate == *name)
                    .ok_or_else(|| {
                        refuse(format!(
                            "an interaction names {name}, which is not a categorical covariate of \
                         the request"
                        ))
                    })
            })
            .collect::<Result<_>>()?;
        let distinct: BTreeSet<usize> = indices.iter().copied().collect();
        if distinct.len() < 2 || distinct.len() != indices.len() {
            return Err(refuse(
                "an interaction names two or more distinct categorical covariates".into(),
            ));
        }
        // The targets every member shifts.
        let targets: Vec<(String, Option<usize>)> = targets_by_covariate[indices[0]]
            .iter()
            .filter(|t| indices.iter().all(|&i| targets_by_covariate[i].contains(t)))
            .cloned()
            .collect();
        let mut combinations: Vec<Vec<(usize, usize)>> = vec![Vec::new()];
        for &i in &indices {
            let (size, reference) = (data[i].levels.len(), data[i].reference);
            combinations = combinations
                .into_iter()
                .flat_map(|term| {
                    (0..size).filter(move |&l| l != reference).map(move |l| {
                        let mut term = term.clone();
                        term.push((i, l));
                        term
                    })
                })
                .collect();
        }
        for mut term in combinations {
            term.sort_unstable();
            for (target, coordinate) in &targets {
                let mut parts: Vec<&str> = vec!["D"];
                for (i, l) in &term {
                    parts.push(&data[*i].covariate);
                    parts.push(&data[*i].levels[*l]);
                }
                parts.push(target);
                shifts.push(Shift {
                    term: term.clone(),
                    target: target.clone(),
                    coordinate: *coordinate,
                    parameter: claim(identifier(&parts))?,
                    unit: coordinate.map_or_else(|| "1".into(), |k| continuous[k].unit.clone()),
                    initial: 0.0,
                });
            }
        }
    }
    let reference_count = counts[cells.len() - 1] as f64;
    let mut logits = Vec::with_capacity(cells.len() - 1);
    for (cell, &count) in cells.iter().zip(&counts).take(cells.len() - 1) {
        let mut parts = vec!["LOGIT"];
        for (c, &l) in data.iter().zip(cell) {
            parts.push(&c.covariate);
            parts.push(&c.levels[l]);
        }
        logits.push((
            claim(identifier(&parts))?,
            math::ln(count as f64 / reference_count),
        ));
    }
    Ok(Some(Categories {
        data,
        cells,
        cell_of_subject,
        counts,
        shifts,
        logits,
    }))
}

impl Categories {
    /// The shift of continuous covariate `k`'s coordinate in cell `cell`.
    fn coordinate_shift(&self, cell: usize, k: usize) -> f64 {
        self.shifts
            .iter()
            .filter(|shift| shift.coordinate == Some(k))
            .filter(|shift| shift.term.iter().all(|&(c, l)| self.cells[cell][c] == l))
            .map(|shift| shift.initial)
            .sum()
    }

    /// Continuous covariate `k`'s coordinates less each subject's cell shift, where every
    /// category of the subject is observed: what the within-cell means and covariance are read
    /// from.
    pub(crate) fn within_cell(&self, k: usize, coordinates: &[Option<f64>]) -> Vec<Option<f64>> {
        coordinates
            .iter()
            .zip(&self.cell_of_subject)
            .map(|(z, cell)| Some(z.as_ref()? - self.coordinate_shift((*cell)?, k)))
            .collect()
    }

    fn levels_of(&self, term: &[(usize, usize)]) -> BTreeMap<SemanticId, String> {
        term.iter()
            .map(|&(c, l)| {
                (
                    SemanticId(self.data[c].covariate.clone()),
                    self.data[c].levels[l].clone(),
                )
            })
            .collect()
    }

    /// The section's `categorical`, `interactions` and `cells`.
    pub(crate) fn declaration(&self) -> (Vec<FremCategorical>, Vec<FremInteraction>, FremCells) {
        let categorical = self
            .data
            .iter()
            .enumerate()
            .map(|(index, c)| {
                let shifts = (0..c.levels.len())
                    .filter(|&l| l != c.reference)
                    .filter_map(|level| {
                        let parameters: BTreeMap<SemanticId, SemanticId> = self
                            .shifts
                            .iter()
                            .filter(|s| s.term == [(index, level)])
                            .map(|s| {
                                (
                                    SemanticId(s.target.clone()),
                                    SemanticId(s.parameter.clone()),
                                )
                            })
                            .collect();
                        (!parameters.is_empty()).then(|| FremLevelShift {
                            level: c.levels[level].clone(),
                            parameters,
                        })
                    })
                    .collect();
                FremCategorical {
                    covariate: SemanticId(c.covariate.clone()),
                    levels: c.levels.clone(),
                    reference: c.levels[c.reference].clone(),
                    model: FremCategoricalModel::GeneralLocation { shifts },
                }
            })
            .collect();
        let mut interactions: BTreeMap<Vec<usize>, Vec<FremInteractionShift>> = BTreeMap::new();
        let mut seen: BTreeSet<Vec<(usize, usize)>> = BTreeSet::new();
        for shift in self.shifts.iter().filter(|s| s.term.len() > 1) {
            if !seen.insert(shift.term.clone()) {
                continue;
            }
            let parameters = self
                .shifts
                .iter()
                .filter(|s| s.term == shift.term)
                .map(|s| {
                    (
                        SemanticId(s.target.clone()),
                        SemanticId(s.parameter.clone()),
                    )
                })
                .collect();
            interactions
                .entry(shift.term.iter().map(|&(c, _)| c).collect())
                .or_default()
                .push(FremInteractionShift {
                    levels: self.levels_of(&shift.term),
                    parameters,
                });
        }
        let interactions = interactions
            .into_iter()
            .map(|(members, shifts)| FremInteraction {
                covariates: members
                    .iter()
                    .map(|&c| SemanticId(self.data[c].covariate.clone()))
                    .collect(),
                shifts,
            })
            .collect();
        let cells = FremCells {
            logits: self
                .cells
                .iter()
                .zip(&self.logits)
                .map(|(cell, (parameter, _))| FremCellLogit {
                    levels: self.levels_of(&cell.iter().copied().enumerate().collect::<Vec<_>>()),
                    parameter: SemanticId(parameter.clone()),
                })
                .collect(),
        };
        (categorical, interactions, cells)
    }

    /// The record's account of the categorical covariates, the cells and the shifts.
    pub(crate) fn records(
        &self,
    ) -> (
        Vec<FremCategoricalRecord>,
        Vec<FremCellRecord>,
        Vec<FremShiftRecord>,
    ) {
        let categorical = self
            .data
            .iter()
            .map(|c| FremCategoricalRecord {
                covariate: c.covariate.clone(),
                levels: c.levels.clone(),
                reference: c.levels[c.reference].clone(),
                observed: c
                    .levels
                    .iter()
                    .enumerate()
                    .map(|(l, level)| {
                        (
                            level.clone(),
                            c.subjects.iter().filter(|s| **s == Some(l)).count(),
                        )
                    })
                    .collect(),
                missing: c.missing.clone(),
            })
            .collect();
        let total: usize = self.counts.iter().sum();
        let cells = self
            .cells
            .iter()
            .enumerate()
            .map(|(index, cell)| FremCellRecord {
                levels: self
                    .levels_of(&cell.iter().copied().enumerate().collect::<Vec<_>>())
                    .into_iter()
                    .map(|(c, l)| (c.0, l))
                    .collect(),
                observed_subjects: self.counts[index],
                initial_probability: self.counts[index] as f64 / total as f64,
                logit: self
                    .logits
                    .get(index)
                    .map(|(parameter, _)| parameter.clone()),
            })
            .collect();
        let shifts = self
            .shifts
            .iter()
            .map(|s| FremShiftRecord {
                parameter: s.parameter.clone(),
                levels: self
                    .levels_of(&s.term)
                    .into_iter()
                    .map(|(c, l)| (c.0, l))
                    .collect(),
                target: s.target.clone(),
                initial: s.initial,
            })
            .collect();
        (categorical, cells, shifts)
    }
}

/// An ordinal covariate of a construction under the latent threshold model (issue #302).
pub(crate) struct Ordinal {
    pub data: CategoricalData,
    pub effect: String,
    /// Each threshold's parameter and its initial value, `Phi^-1` of the level's cumulative
    /// frequency.
    pub thresholds: Vec<(String, f64)>,
}

/// What a construction's record says of an ordinal covariate's thresholds.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FremThresholdRecord {
    pub covariate: String,
    pub parameter: String,
    /// `Phi^-1` of the cumulative frequency of the levels up to this threshold.
    pub initial: f64,
}

/// The request's ordinal covariates (see [`Ordinal`]): each level must be recorded in at least
/// `minimum_cell_subjects` subjects, since a level nobody records has no threshold estimate.
pub(crate) fn ordinals(
    population: &SegmentedPopulation,
    request: &FremConstructionRequest,
    taken: &BTreeSet<String>,
) -> Result<Vec<Ordinal>> {
    let requested: Vec<&crate::request::FremCategoricalRequest> = request
        .categorical
        .iter()
        .filter(|c| c.model == crate::request::FremCategoricalRequestModel::Threshold)
        .collect();
    if requested.len() > 2 {
        return Err(refuse(format!(
            "the request models {} ordinal covariates under the threshold model; their joint \
             interval probability is supported for one and two (issue #302)",
            requested.len()
        )));
    }
    let mut used = taken.clone();
    let mut out = Vec::with_capacity(requested.len());
    for c in requested {
        if c.shifts.is_some() {
            return Err(refuse(format!(
                "ordinal covariate {} is requested under the threshold model, which has no \
                 shifts; it reaches the response through its latent row's covariances",
                c.covariate
            )));
        }
        let data = categorical_data(population, &c.covariate, &c.reference)?;
        let counts: Vec<usize> = (0..data.levels.len())
            .map(|l| data.subjects.iter().filter(|s| **s == Some(l)).count())
            .collect();
        let total: usize = counts.iter().sum();
        for (level, &count) in data.levels.iter().zip(&counts) {
            if count < request.minimum_cell_subjects.max(1) {
                return Err(refuse(format!(
                    "level {level} of ordinal covariate {} is recorded in {count} subject(s), \
                     fewer than the request's minimum_cell_subjects ({}): its thresholds are not \
                     estimable, and a sparse level is refused, never merged with another",
                    c.covariate, request.minimum_cell_subjects
                )));
            }
        }
        let mut cumulative = 0usize;
        let mut thresholds = Vec::with_capacity(counts.len() - 1);
        for (t, &count) in counts.iter().take(counts.len() - 1).enumerate() {
            cumulative += count;
            let id = identifier(&["TAU", &c.covariate, &(t + 1).to_string()]);
            if !used.insert(id.clone()) {
                return Err(refuse(format!(
                    "the parameter id {id} the construction would add is already taken"
                )));
            }
            thresholds.push((
                id,
                mantra_engine::diagnostics::standard_normal_quantile(
                    cumulative as f64 / total as f64,
                ),
            ));
        }
        out.push(Ordinal {
            effect: identifier(&["L", &c.covariate]),
            data,
            thresholds,
        });
    }
    Ok(out)
}

impl Ordinal {
    pub(crate) fn declaration(&self) -> FremCategorical {
        FremCategorical {
            covariate: SemanticId(self.data.covariate.clone()),
            levels: self.data.levels.clone(),
            reference: self.data.levels[self.data.reference].clone(),
            model: FremCategoricalModel::Threshold {
                effect: SemanticId(self.effect.clone()),
                thresholds: self
                    .thresholds
                    .iter()
                    .map(|(id, _)| SemanticId(id.clone()))
                    .collect(),
            },
        }
    }

    pub(crate) fn record(&self) -> (FremCategoricalRecord, Vec<FremThresholdRecord>) {
        let c = &self.data;
        (
            FremCategoricalRecord {
                covariate: c.covariate.clone(),
                levels: c.levels.clone(),
                reference: c.levels[c.reference].clone(),
                observed: c
                    .levels
                    .iter()
                    .enumerate()
                    .map(|(l, level)| {
                        (
                            level.clone(),
                            c.subjects.iter().filter(|s| **s == Some(l)).count(),
                        )
                    })
                    .collect(),
                missing: c.missing.clone(),
            },
            self.thresholds
                .iter()
                .map(|(parameter, initial)| FremThresholdRecord {
                    covariate: c.covariate.clone(),
                    parameter: parameter.clone(),
                    initial: *initial,
                })
                .collect(),
        )
    }
}
