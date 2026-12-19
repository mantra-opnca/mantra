//! Independent oracle for composite item scores (issue #422).
//!
//! Shares the definition's types with production, never its algorithm: the DAG is evaluated by
//! recursion over the declared ids (no compiled order, no affine form), every law is the brute
//! enumeration of joint item outcomes (no convolution), and item masses come from closed forms
//! here or the reference densities (`distributions.rs`), never from the engine's observation law.

use std::collections::BTreeMap;

use mantra_model::metric_contract::Comparison;
use mantra_model::score_definition::{ScoreDefinition, ScoreMap, ScoreOperation};
use mantra_types::math;

/// One item's categories as `(value, score, probability)`.
pub type ReferenceItem = Vec<(f64, f64, f64)>;

/// The score table of an item, read straight from its declared map.
pub fn reference_item_scores(map: &ScoreMap) -> Vec<(f64, f64)> {
    match map {
        ScoreMap::Identity { values } => values.iter().map(|v| (*v, *v)).collect(),
        ScoreMap::Reverse { values } => {
            let mut lo = f64::INFINITY;
            let mut hi = f64::NEG_INFINITY;
            for v in values {
                lo = lo.min(*v);
                hi = hi.max(*v);
            }
            values.iter().map(|v| (*v, hi - (v - lo))).collect()
        }
        ScoreMap::Table { scores } => scores.iter().map(|s| (s.value, s.score)).collect(),
    }
}

fn value_of(
    definition: &ScoreDefinition,
    id: &str,
    item_scores: &BTreeMap<String, f64>,
    depth: usize,
) -> f64 {
    assert!(depth < 1000, "the oracle met a cycle at `{id}`");
    if let Some(v) = item_scores.get(id) {
        return *v;
    }
    let node = definition
        .nodes
        .iter()
        .find(|n| n.id.0 == id)
        .unwrap_or_else(|| panic!("`{id}` is neither an item nor a node"));
    let read = |x: &str| value_of(definition, x, item_scores, depth + 1);
    match &node.op {
        ScoreOperation::Sum { terms, offset } => {
            let mut total = *offset;
            for term in terms {
                total += term.weight * read(&term.of.0);
            }
            total
        }
        ScoreOperation::Product { factors } => {
            let mut total = 1.0;
            for factor in factors {
                total *= read(&factor.0);
            }
            total
        }
        ScoreOperation::Piecewise {
            condition,
            then,
            otherwise,
        } => {
            let x = read(&condition.of.0);
            let holds = match condition.comparison {
                Comparison::GreaterThan => x > condition.threshold,
                Comparison::GreaterThanOrEqual => x >= condition.threshold,
                Comparison::LessThan => x < condition.threshold,
                Comparison::LessThanOrEqual => x <= condition.threshold,
            };
            read(if holds { &then.0 } else { &otherwise.0 })
        }
        ScoreOperation::Constant { value } => *value,
    }
}

/// The score of one joint outcome, `scores[j]` the score of item `j` (declared order).
pub fn reference_score_value(definition: &ScoreDefinition, scores: &[f64]) -> f64 {
    let item_scores: BTreeMap<String, f64> = definition
        .items
        .iter()
        .zip(scores)
        .map(|(item, s)| (item.id.0.clone(), *s))
        .collect();
    value_of(definition, &definition.output.0, &item_scores, 0)
}

/// The score's law `(value, probability)` by enumerating every joint outcome of independent items
/// (`items[j]` item `j`'s categories, declared order), values ascending; values within `1e-9`
/// relative of each other are one value.
pub fn reference_score_law(
    definition: &ScoreDefinition,
    items: &[ReferenceItem],
) -> Vec<(f64, f64)> {
    let mut atoms = Vec::new();
    let mut index = vec![0usize; items.len()];
    loop {
        let scores: Vec<f64> = index
            .iter()
            .enumerate()
            .map(|(j, &k)| items[j][k].1)
            .collect();
        let p: f64 = index
            .iter()
            .enumerate()
            .map(|(j, &k)| items[j][k].2)
            .product();
        atoms.push((reference_score_value(definition, &scores), p));
        let mut j = 0;
        loop {
            if j == index.len() {
                return collect(atoms);
            }
            index[j] += 1;
            if index[j] < items[j].len() {
                break;
            }
            index[j] = 0;
            j += 1;
        }
    }
}

/// Sorts and merges atoms at one value.
pub fn collect(mut atoms: Vec<(f64, f64)>) -> Vec<(f64, f64)> {
    atoms.sort_by(|a, b| a.0.partial_cmp(&b.0).expect("finite"));
    let mut out: Vec<(f64, f64)> = Vec::new();
    for (v, p) in atoms {
        match out.last_mut() {
            Some(last) if (v - last.0).abs() <= 1e-9 * v.abs().max(last.0.abs()).max(1.0) => {
                last.1 += p
            }
            _ => out.push((v, p)),
        }
    }
    out
}

/// The equal-weight mixture of laws (the law under an integral over effect draws).
pub fn reference_mixture(laws: &[Vec<(f64, f64)>]) -> Vec<(f64, f64)> {
    let w = 1.0 / laws.len() as f64;
    collect(
        laws.iter()
            .flat_map(|law| law.iter().map(move |(v, p)| (*v, p * w)))
            .collect(),
    )
}

/// The law of `follow - base` for two laws independent given their arguments, by enumerating
/// every pair.
pub fn reference_difference(follow: &[(f64, f64)], base: &[(f64, f64)]) -> Vec<(f64, f64)> {
    let mut atoms = Vec::new();
    for (a, p) in follow {
        for (b, q) in base {
            atoms.push((a - b, p * q));
        }
    }
    collect(atoms)
}

fn expit(x: f64) -> f64 {
    1.0 / (1.0 + math::exp(-x))
}

/// Ordered-logistic category masses `P(Y = k)`, `k = 1..=K`, at linear predictor `eta` and
/// increasing cutpoints, in closed form (`expit(eta - c_{k-1}) - expit(eta - c_k)`).
pub fn ordered_logistic_masses(eta: f64, cutpoints: &[f64]) -> Vec<f64> {
    let k = cutpoints.len() + 1;
    (1..=k)
        .map(|m| {
            let above = if m == 1 {
                1.0
            } else {
                expit(eta - cutpoints[m - 2])
            };
            let next = if m == k {
                0.0
            } else {
                expit(eta - cutpoints[m - 1])
            };
            above - next
        })
        .collect()
}

/// `P(Y = 1)` of a Bernoulli-logit item.
pub fn bernoulli_logit(eta: f64) -> f64 {
    expit(eta)
}

/// A three-parameter-logistic binary item's `P(Y = 1)`: a guessing floor `g` from the relative
/// logit `lc` of a point mass at 1 against a Bernoulli-logit component at `eta` (relative logit 0).
pub fn three_parameter_logistic(eta: f64, lc: f64) -> f64 {
    let g = expit(lc);
    g + (1.0 - g) * expit(eta)
}
