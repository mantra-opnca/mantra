//! The metric of a FREM plan with categorical covariates (issue #302).
//!
//! Such a plan is a mixture over the cells of its categorical covariates, and a mixture's
//! metric is otherwise a Monte Carlo score outer product, which would have to simulate the
//! covariates. It needs none: given its cell, a subject is an ordinary FREM subject, whose
//! expected-information blocks every fitter already assembles. So each block of the metric is the
//! complete-data information over the cells, `sum_i sum_k r_ik I_k(i)`: `I_k(i)` subject `i`'s
//! block on the plan bound to cell `k`, and `r_ik` one for a subject whose cell is observed, or
//! the cell probabilities renormalized over the cells its observed categories allow where a
//! category is missing. Subjects that share a cell and a weight are one sub-population, so each
//! block is assembled once per such group. Like every metric block, it shapes a fitter's step and
//! is reported as nothing.

use std::collections::{BTreeMap, BTreeSet};

use mantra_data::SegmentedPopulation;
use mantra_model::ExecutableModelPlan;
use mantra_types::{MantraError, Result, SubjectId};

/// One group of a cell-weighted metric: the plan bound to a cell, the subjects that share that
/// cell and weight, and the weight.
pub(crate) struct CellPart {
    pub weight: f64,
    pub plan: ExecutableModelPlan,
    pub population: SegmentedPopulation,
}

/// The groups of a cell-weighted metric, or `None` for a plan that is not an unbound FREM cell
/// table.
pub(crate) fn cell_parts(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
) -> Result<Option<Vec<CellPart>>> {
    if model
        .frem()
        .and_then(|block| block.categories.as_ref())
        .is_none()
        || !model.binding.resolved_mixture_class.is_empty()
    {
        return Ok(None);
    }
    let mixture = model.population_mixture.as_ref().ok_or_else(|| {
        MantraError::Validation("a FREM cell table compiled without its cell mixture".into())
    })?;
    let weights = mixture.weights.values();
    let mut groups: BTreeMap<(usize, u64), BTreeSet<SubjectId>> = BTreeMap::new();
    for subject in &population.subjects {
        let admissible = mantra_engine::frem::admissible_classes(model, subject)?;
        let total: f64 = admissible.iter().map(|&k| weights[k]).sum();
        for k in admissible.iter().copied() {
            let weight = if admissible.len() == 1 {
                1.0
            } else {
                weights[k] / total
            };
            groups
                .entry((k, weight.to_bits()))
                .or_default()
                .insert(subject.subject.clone());
        }
    }
    let mut parts = Vec::with_capacity(groups.len());
    for ((class, weight), subjects) in groups {
        let mut plan = mantra_engine::bind_mixture_class(model, &mixture.classes[class])?;
        // Bound to its cell, the plan is an ordinary FREM plan: the cell's indicator leaves are
        // resolved by the binding, and nothing marginalizes over the cells again.
        plan.population_mixture = None;
        parts.push(CellPart {
            weight: f64::from_bits(weight),
            plan,
            population: population.filter_subjects(|s| subjects.contains(&s.subject)),
        });
    }
    Ok(Some(parts))
}

/// `sum_parts weight * block(part)`.
pub(crate) fn weighted_block(
    parts: &[CellPart],
    mut block: impl FnMut(&ExecutableModelPlan, &SegmentedPopulation) -> Result<Vec<Vec<f64>>>,
) -> Result<Vec<Vec<f64>>> {
    let mut total: Vec<Vec<f64>> = Vec::new();
    for part in parts {
        let values = block(&part.plan, &part.population)?;
        if total.is_empty() {
            total = vec![vec![0.0; values.len()]; values.len()];
        }
        for (row, values) in total.iter_mut().zip(&values) {
            for (total, value) in row.iter_mut().zip(values) {
                *total += part.weight * value;
            }
        }
    }
    Ok(total)
}

/// A population evaluation of the unbound cell-table plan, as the plan bound to `part`'s cell
/// sees it: each of the part's subjects' evaluation under that cell, from the mixture detail the
/// unbound evaluation carries. What a metric block that linearizes at the conditional modes
/// reads.
pub(crate) fn cell_evaluation(
    evaluation: &mantra_engine::PopulationEvaluation,
    part: &CellPart,
) -> mantra_engine::PopulationEvaluation {
    let class = part
        .plan
        .frem_bound_class()
        .ok()
        .flatten()
        .and_then(|class| {
            part.plan
                .frem()
                .and_then(|block| block.categories.as_ref())
                .map(|categories| categories.class_ids[class].clone())
        });
    let members: BTreeSet<&SubjectId> = part
        .population
        .subjects
        .iter()
        .map(|s| &s.subject)
        .collect();
    let mut cell = evaluation.clone();
    cell.subjects = evaluation
        .subjects
        .iter()
        .filter(|subject| members.contains(&subject.subject))
        .filter_map(|subject| {
            subject.mixture.as_ref().and_then(|mixture| {
                mixture
                    .classes
                    .iter()
                    .find(|evaluated| Some(&evaluated.class) == class.as_ref())
                    .map(|evaluated| evaluated.evaluation.clone())
            })
        })
        .collect();
    cell
}

/// How many Laplace blocks the failed subjects of an evaluation stand for: one each, except on a
/// FREM cell table, where a subject is one block per cell its observed categories allow.
pub(crate) fn blocks_of_failed_subjects(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    failures: &[mantra_engine::SubjectFailure],
) -> Result<usize> {
    if model
        .frem()
        .and_then(|block| block.categories.as_ref())
        .is_none()
    {
        return Ok(failures.len());
    }
    let mut blocks = 0;
    for failure in failures {
        match population
            .subjects
            .iter()
            .find(|subject| subject.subject == failure.subject)
        {
            Some(subject) => {
                blocks += mantra_engine::frem::admissible_classes(model, subject)?.len()
            }
            None => blocks += 1,
        }
    }
    Ok(blocks)
}
