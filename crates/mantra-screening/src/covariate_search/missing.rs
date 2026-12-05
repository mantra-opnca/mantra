//! Missing covariate values (`docs/postre.md` section 7, "Missing covariate values"): a request's
//! `candidates.missing` rule.
//!
//! - `refuse` (the default): a group whose covariate a subject lacks is refused by name
//!   (`covariate_missing`).
//! - `reference`: a subject lacking a covariate takes one declared value of it, by default the
//!   reference its forms share, where every form's columns are zero: an imputation, named and
//!   counted in every report that reads the dictionary.
//! - `marginalize` (FREM-like): one joint model of every covariate the groups name. The
//!   continuous ones are jointly Gaussian on declared transforms (identity or log), their mean and
//!   covariance fitted to the observed values by EM for the multivariate normal with missing
//!   data. The categorical ones take their observed level frequencies, independent of the
//!   continuous block: a simplification of FREM's general location model, which would let a
//!   level shift the continuous means. A subject lacking any covariate gets quadrature nodes: the
//!   product Gauss–Hermite rule on the conditional Gaussian of its missing continuous covariates
//!   given its observed ones, times the levels of its missing categorical ones. Its term in the
//!   recycled objective is `-ln sum_q w_q exp(-nll_i(z_iq))`, its surface likelihood averaged over
//!   the nodes, with exact derivatives.
//!
//! Every quantity here is computed in a fixed order from the population alone, so it is the same
//! at every thread count.

use std::collections::{BTreeMap, BTreeSet};

use mantra_data::{EventKind, SegmentedPopulation, SeriesValue};
use mantra_types::{math, MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

pub const DEFAULT_NODES_PER_DIMENSION: usize = 5;
pub const DEFAULT_MAX_NODES: usize = 625;
pub const DEFAULT_EM_TOLERANCE: f64 = 1e-10;
pub const DEFAULT_EM_ITERATIONS: usize = 1000;

/// How a covariate value a subject lacks is treated.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "rule", rename_all = "snake_case", deny_unknown_fields)]
pub enum MissingCovariates {
    /// A group whose covariate a subject lacks is refused by name.
    #[default]
    Refuse,
    /// A subject lacking a covariate takes `values[covariate]`, by default the reference every
    /// form of the covariate shares (no effect for that subject).
    Reference {
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
        values: BTreeMap<String, SeriesValue>,
    },
    /// A subject's term is averaged over the covariate model's conditional distribution of what
    /// it lacks given what it has.
    Marginalize {
        /// The scale a continuous covariate is Gaussian on (default `identity`).
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
        transforms: BTreeMap<String, CovariateTransform>,
        #[serde(default = "default_nodes_per_dimension")]
        nodes_per_dimension: usize,
        /// The most nodes a subject may have; a subject needing more is refused by name.
        #[serde(default = "default_max_nodes")]
        max_nodes: usize,
        #[serde(default = "default_em_tolerance")]
        em_tolerance: f64,
        #[serde(default = "default_em_iterations")]
        em_max_iterations: usize,
    },
}

fn default_nodes_per_dimension() -> usize {
    DEFAULT_NODES_PER_DIMENSION
}

fn default_max_nodes() -> usize {
    DEFAULT_MAX_NODES
}

fn default_em_tolerance() -> f64 {
    DEFAULT_EM_TOLERANCE
}

fn default_em_iterations() -> usize {
    DEFAULT_EM_ITERATIONS
}

impl MissingCovariates {
    pub fn is_refuse(&self) -> bool {
        *self == Self::Refuse
    }

    pub fn name(&self) -> &'static str {
        match self {
            Self::Refuse => "refuse",
            Self::Reference { .. } => "reference",
            Self::Marginalize { .. } => "marginalize",
        }
    }

    pub fn validate(&self) -> Result<()> {
        if let Self::Marginalize {
            nodes_per_dimension,
            max_nodes,
            em_tolerance,
            em_max_iterations,
            ..
        } = self
        {
            if *nodes_per_dimension == 0 || *max_nodes == 0 || *em_max_iterations == 0 {
                return Err(MantraError::Validation(
                    "a marginalizing missing rule needs at least one node per dimension, one \
                     node per subject and one EM iteration"
                        .into(),
                ));
            }
            if !(em_tolerance.is_finite() && *em_tolerance > 0.0) {
                return Err(MantraError::Validation(format!(
                    "the EM tolerance must be positive, not {em_tolerance}"
                )));
            }
        }
        Ok(())
    }
}

/// The scale a continuous covariate is Gaussian on.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CovariateTransform {
    #[default]
    Identity,
    Log,
}

impl CovariateTransform {
    fn forward(self, x: f64) -> Option<f64> {
        match self {
            Self::Identity => Some(x),
            Self::Log => (x > 0.0).then(|| math::ln(x)),
        }
    }

    fn inverse(self, y: f64) -> f64 {
        match self {
            Self::Identity => y,
            Self::Log => math::exp(y),
        }
    }
}

/// One quadrature node of a subject: its weight and the values of the covariates it lacks.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SubjectNode {
    pub weight: f64,
    pub values: BTreeMap<String, SeriesValue>,
}

/// A categorical covariate's observed level frequencies.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct LevelFrequencies {
    pub covariate: String,
    /// `(level, frequency)` in the order the levels sort.
    pub levels: Vec<(String, f64)>,
}

/// The covariate model a marginalizing rule fitted.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CovariateModel {
    /// The continuous covariates, in name order, and the scale each is Gaussian on.
    pub continuous: Vec<String>,
    pub transforms: Vec<CovariateTransform>,
    /// Their mean and covariance on those scales (maximum likelihood, divisor `n`).
    pub mean: Vec<f64>,
    pub covariance: Vec<Vec<f64>>,
    pub em_iterations: usize,
    pub em_converged: bool,
    /// The largest change of a mean or covariance entry in the last iteration.
    pub em_change: f64,
    pub categorical: Vec<LevelFrequencies>,
    /// Subjects lacking at least one covariate, and the nodes they carry together.
    pub subjects_marginalized: usize,
    pub nodes: usize,
    pub note: String,
}

/// What the missing rule did, recorded on the dictionary.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MissingRecord {
    pub rule: String,
    /// Under `reference`: each covariate's imputed value and the subjects that took it.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub imputed: Vec<ImputedCovariate>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<CovariateModel>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ImputedCovariate {
    pub covariate: String,
    pub value: SeriesValue,
    pub subjects: usize,
}

/// The marginalizing rule's result: the model and each lacking subject's nodes (bank order).
pub struct Marginal {
    pub model: CovariateModel,
    pub nodes: BTreeMap<usize, Vec<SubjectNode>>,
}

fn cholesky_solve(lower: &[Vec<f64>], rhs: &[f64]) -> Result<Vec<f64>> {
    mantra_engine::solve_cholesky(lower, rhs)
}

/// EM's result: the mean, the covariance, the iterations taken, whether it met its tolerance and
/// the last iteration's largest change.
pub type EmFit = (Vec<f64>, Vec<Vec<f64>>, usize, bool, f64);

/// EM for the multivariate normal with values missing at random: `(mean, covariance,
/// iterations, converged, last change)`. `rows[i][j]` is subject `i`'s value of covariate `j` on
/// its Gaussian scale, `None` where missing.
pub fn em_multivariate_normal(
    rows: &[Vec<Option<f64>>],
    tolerance: f64,
    max_iterations: usize,
) -> Result<EmFit> {
    let n = rows.len();
    let k = rows.first().map_or(0, Vec::len);
    let mut mean = vec![0.0; k];
    let mut covariance = vec![vec![0.0; k]; k];
    for j in 0..k {
        let observed: Vec<f64> = rows.iter().filter_map(|row| row[j]).collect();
        if observed.len() < 2 {
            return Err(MantraError::Validation(format!(
                "covariate_too_few_values: covariate {j} of the covariate model has {} observed \
                 value(s); its distribution needs at least two",
                observed.len()
            )));
        }
        let m = observed.iter().sum::<f64>() / observed.len() as f64;
        mean[j] = m;
        covariance[j][j] =
            observed.iter().map(|v| (v - m) * (v - m)).sum::<f64>() / observed.len() as f64;
        if covariance[j][j].is_nan() || covariance[j][j] <= 0.0 {
            return Err(MantraError::Validation(format!(
                "covariate_no_spread: covariate {j} of the covariate model has no spread over \
                 its observed values"
            )));
        }
    }
    let mut change = f64::INFINITY;
    for iteration in 1..=max_iterations {
        let mut s1 = vec![0.0; k];
        let mut s2 = vec![vec![0.0; k]; k];
        for row in rows {
            let (filled, conditional, missing) = conditional_fill(row, &mean, &covariance)?;
            for a in 0..k {
                s1[a] += filled[a];
                for b in 0..k {
                    s2[a][b] += filled[a] * filled[b];
                }
            }
            for (x, &a) in missing.iter().enumerate() {
                for (y, &b) in missing.iter().enumerate() {
                    s2[a][b] += conditional[x][y];
                }
            }
        }
        let next_mean: Vec<f64> = s1.iter().map(|v| v / n as f64).collect();
        let next_covariance: Vec<Vec<f64>> = (0..k)
            .map(|a| {
                (0..k)
                    .map(|b| s2[a][b] / n as f64 - next_mean[a] * next_mean[b])
                    .collect()
            })
            .collect();
        change = 0.0_f64;
        for a in 0..k {
            let scale = covariance[a][a].sqrt();
            change = change.max((next_mean[a] - mean[a]).abs() / scale);
            for b in 0..k {
                let scale = (covariance[a][a] * covariance[b][b]).sqrt();
                change = change.max((next_covariance[a][b] - covariance[a][b]).abs() / scale);
            }
        }
        mean = next_mean;
        covariance = next_covariance;
        if change <= tolerance {
            return Ok((mean, covariance, iteration, true, change));
        }
    }
    Ok((mean, covariance, max_iterations, false, change))
}

/// A row with its missing entries at their conditional mean, the conditional covariance of the
/// missing entries and their indices.
#[allow(clippy::type_complexity)]
fn conditional_fill(
    row: &[Option<f64>],
    mean: &[f64],
    covariance: &[Vec<f64>],
) -> Result<(Vec<f64>, Vec<Vec<f64>>, Vec<usize>)> {
    let observed: Vec<usize> = (0..row.len()).filter(|&j| row[j].is_some()).collect();
    let missing: Vec<usize> = (0..row.len()).filter(|&j| row[j].is_none()).collect();
    let mut filled: Vec<f64> = row.iter().zip(mean).map(|(v, m)| v.unwrap_or(*m)).collect();
    if missing.is_empty() {
        return Ok((filled, Vec::new(), missing));
    }
    let mut conditional: Vec<Vec<f64>> = missing
        .iter()
        .map(|&a| missing.iter().map(|&b| covariance[a][b]).collect())
        .collect();
    if !observed.is_empty() {
        let s_oo: Vec<Vec<f64>> = observed
            .iter()
            .map(|&a| observed.iter().map(|&b| covariance[a][b]).collect())
            .collect();
        let lower = mantra_model::cholesky(&s_oo).map_err(|error| {
            MantraError::Numerical(format!(
                "the covariate model's covariance over the observed covariates is not positive \
                 definite: {error}"
            ))
        })?;
        let residual: Vec<f64> = observed
            .iter()
            .map(|&a| row[a].expect("observed") - mean[a])
            .collect();
        let solved = cholesky_solve(&lower, &residual)?;
        // Sigma_oo^-1 Sigma_om, column by missing entry.
        let mut gain: Vec<Vec<f64>> = Vec::with_capacity(missing.len());
        for &m in &missing {
            let column: Vec<f64> = observed.iter().map(|&o| covariance[o][m]).collect();
            gain.push(cholesky_solve(&lower, &column)?);
        }
        // mu_m + Sigma_mo Sigma_oo^-1 (x_o - mu_o), and Sigma_mm - Sigma_mo Sigma_oo^-1 Sigma_om.
        for (x, &m) in missing.iter().enumerate() {
            filled[m] = mean[m]
                + observed
                    .iter()
                    .zip(&solved)
                    .map(|(&o, s)| covariance[m][o] * s)
                    .sum::<f64>();
            for y in 0..missing.len() {
                let correction: f64 = observed
                    .iter()
                    .zip(&gain[y])
                    .map(|(&o, g)| covariance[m][o] * g)
                    .sum();
                conditional[x][y] -= correction;
            }
        }
    }
    Ok((filled, conditional, missing))
}

/// Fits the covariate model and gives every subject lacking a covariate its nodes.
/// `values[c]` is covariate `c`'s value per subject (bank order), `None` where missing.
pub fn marginalize(
    values: &BTreeMap<String, Vec<Option<SeriesValue>>>,
    transforms: &BTreeMap<String, CovariateTransform>,
    nodes_per_dimension: usize,
    max_nodes: usize,
    em_tolerance: f64,
    em_max_iterations: usize,
    subject_names: &[String],
) -> Result<Marginal> {
    let subjects = subject_names.len();
    let mut continuous: Vec<String> = Vec::new();
    let mut categorical: Vec<String> = Vec::new();
    for (covariate, column) in values {
        let numeric = column
            .iter()
            .flatten()
            .all(|v| matches!(v, SeriesValue::Number(_)));
        let levels = column
            .iter()
            .flatten()
            .all(|v| matches!(v, SeriesValue::Level(_)));
        match (numeric, levels) {
            (true, false) | (true, true) => continuous.push(covariate.clone()),
            (false, true) => categorical.push(covariate.clone()),
            (false, false) => {
                return Err(MantraError::Validation(format!(
                    "covariate_mixed_values: `{covariate}` carries both numbers and levels"
                )))
            }
        }
    }
    for name in transforms.keys() {
        if !continuous.contains(name) {
            return Err(MantraError::Validation(format!(
                "a transform is declared for `{name}`, which is not a continuous covariate of the \
                 candidate groups"
            )));
        }
    }
    let scales: Vec<CovariateTransform> = continuous
        .iter()
        .map(|c| transforms.get(c).copied().unwrap_or_default())
        .collect();
    // Rows on the Gaussian scales.
    let mut rows: Vec<Vec<Option<f64>>> = vec![vec![None; continuous.len()]; subjects];
    for (j, covariate) in continuous.iter().enumerate() {
        for (i, value) in values[covariate].iter().enumerate() {
            if let Some(SeriesValue::Number(x)) = value {
                rows[i][j] = Some(scales[j].forward(*x).ok_or_else(|| {
                    MantraError::Validation(format!(
                        "covariate_outside_transform: `{covariate}` is {x} for subject {}, \
                         outside its log transform's domain",
                        subject_names[i]
                    ))
                })?);
            }
        }
    }
    // Two covariates that are one on every subject having both have no conditional distribution
    // given each other. EM approaches that singular estimate geometrically and, stopped at a
    // working tolerance, would still hand a subject lacking both a rule over a covariance that
    // is singular but for the iterations not run: decided here, on the pair's own covariance.
    for a in 0..continuous.len() {
        for b in a + 1..continuous.len() {
            let pairs: Vec<(f64, f64)> = rows
                .iter()
                .filter_map(|row| Some((row[a]?, row[b]?)))
                .collect();
            if pairs.len() < 3 {
                continue;
            }
            let n = pairs.len() as f64;
            let (ma, mb) = (
                pairs.iter().map(|p| p.0).sum::<f64>() / n,
                pairs.iter().map(|p| p.1).sum::<f64>() / n,
            );
            let moment = |f: &dyn Fn(&(f64, f64)) -> f64| pairs.iter().map(f).sum::<f64>() / n;
            let (saa, sab, sbb) = (
                moment(&|p| (p.0 - ma) * (p.0 - ma)),
                moment(&|p| (p.0 - ma) * (p.1 - mb)),
                moment(&|p| (p.1 - mb) * (p.1 - mb)),
            );
            if saa > 0.0
                && sbb > 0.0
                && mantra_model::cholesky(&[vec![saa, sab], vec![sab, sbb]]).is_err()
            {
                return Err(MantraError::Validation(format!(
                    "covariates_collinear: `{}` and `{}` are collinear on the {} subject(s) that \
                     have both, so neither has a distribution given the other; declare one of \
                     them",
                    continuous[a],
                    continuous[b],
                    pairs.len()
                )));
            }
        }
    }
    let (mean, covariance, em_iterations, em_converged, em_change) = if continuous.is_empty() {
        (Vec::new(), Vec::new(), 0, true, 0.0)
    } else {
        em_multivariate_normal(&rows, em_tolerance, em_max_iterations)?
    };
    let mut frequencies: Vec<LevelFrequencies> = Vec::new();
    for covariate in &categorical {
        let mut counts: BTreeMap<String, usize> = BTreeMap::new();
        for value in values[covariate].iter().flatten() {
            if let SeriesValue::Level(level) = value {
                *counts.entry(level.clone()).or_default() += 1;
            }
        }
        let total: usize = counts.values().sum();
        if total == 0 {
            return Err(MantraError::Validation(format!(
                "covariate_too_few_values: `{covariate}` has no observed level"
            )));
        }
        frequencies.push(LevelFrequencies {
            covariate: covariate.clone(),
            levels: counts
                .into_iter()
                .map(|(level, count)| (level, count as f64 / total as f64))
                .collect(),
        });
    }
    let (standard, rule_weights) =
        mantra_model::gauss_hermite::standard_normal_rule(nodes_per_dimension)?;
    let mut nodes: BTreeMap<usize, Vec<SubjectNode>> = BTreeMap::new();
    for i in 0..subjects {
        let lacking_categorical: Vec<&LevelFrequencies> = frequencies
            .iter()
            .filter(|f| values[&f.covariate][i].is_none())
            .collect();
        let missing_continuous: Vec<usize> = (0..continuous.len())
            .filter(|&j| rows[i][j].is_none())
            .collect();
        if missing_continuous.is_empty() && lacking_categorical.is_empty() {
            continue;
        }
        let mut count = 1usize;
        for _ in &missing_continuous {
            count = count.saturating_mul(nodes_per_dimension);
        }
        for f in &lacking_categorical {
            count = count.saturating_mul(f.levels.len());
        }
        if count > max_nodes {
            return Err(MantraError::Validation(format!(
                "missing_too_many_nodes: subject {} lacks {} continuous and {} categorical \
                 covariate(s), {count} nodes, more than max_nodes {max_nodes}",
                subject_names[i],
                missing_continuous.len(),
                lacking_categorical.len()
            )));
        }
        // The continuous part: the conditional Gaussian, whitened by its Cholesky factor.
        let mut continuous_nodes: Vec<(f64, Vec<f64>)> = vec![(1.0, Vec::new())];
        if !missing_continuous.is_empty() {
            let (filled, conditional, missing) = conditional_fill(&rows[i], &mean, &covariance)?;
            debug_assert_eq!(missing, missing_continuous);
            let lower = mantra_model::cholesky(&conditional).map_err(|error| {
                MantraError::Numerical(format!(
                    "subject {}'s conditional covariance of its missing covariates is not \
                     positive definite: {error}",
                    subject_names[i]
                ))
            })?;
            let d = missing.len();
            let mut index = vec![0usize; d];
            continuous_nodes.clear();
            loop {
                let weight: f64 = index.iter().map(|&k| rule_weights[k]).product();
                let z: Vec<f64> = index.iter().map(|&k| standard[k]).collect();
                let y: Vec<f64> = (0..d)
                    .map(|a| filled[missing[a]] + (0..=a).map(|b| lower[a][b] * z[b]).sum::<f64>())
                    .collect();
                continuous_nodes.push((weight, y));
                let mut a = 0;
                loop {
                    if a == d {
                        break;
                    }
                    index[a] += 1;
                    if index[a] < nodes_per_dimension {
                        break;
                    }
                    index[a] = 0;
                    a += 1;
                }
                if a == d {
                    break;
                }
            }
        }
        // The categorical part: every combination of the lacking covariates' levels.
        let mut categorical_nodes: Vec<(f64, Vec<String>)> = vec![(1.0, Vec::new())];
        for f in &lacking_categorical {
            let mut next = Vec::new();
            for (weight, chosen) in &categorical_nodes {
                for (level, frequency) in &f.levels {
                    let mut levels = chosen.clone();
                    levels.push(level.clone());
                    next.push((weight * frequency, levels));
                }
            }
            categorical_nodes = next;
        }
        let mut subject_nodes = Vec::new();
        for (cw, y) in &continuous_nodes {
            for (kw, levels) in &categorical_nodes {
                let mut node_values = BTreeMap::new();
                for (a, &j) in missing_continuous.iter().enumerate() {
                    node_values.insert(
                        continuous[j].clone(),
                        SeriesValue::Number(scales[j].inverse(y[a])),
                    );
                }
                for (f, level) in lacking_categorical.iter().zip(levels) {
                    node_values.insert(f.covariate.clone(), SeriesValue::Level(level.clone()));
                }
                subject_nodes.push(SubjectNode {
                    weight: cw * kw,
                    values: node_values,
                });
            }
        }
        let total: f64 = subject_nodes.iter().map(|n| n.weight).sum();
        for node in &mut subject_nodes {
            node.weight /= total;
        }
        nodes.insert(i, subject_nodes);
    }
    let node_count = nodes.values().map(Vec::len).sum();
    Ok(Marginal {
        model: CovariateModel {
            continuous,
            transforms: scales,
            mean,
            covariance,
            em_iterations,
            em_converged,
            em_change,
            categorical: frequencies,
            subjects_marginalized: nodes.len(),
            nodes: node_count,
            note: "Continuous covariates jointly Gaussian on their declared scales, fitted by EM \
                   to the observed values; categorical covariates by their observed level \
                   frequencies, independent of the continuous block (FREM's general location \
                   model would let a level shift the continuous means). Values are taken as \
                   missing at random."
                .into(),
        },
        nodes,
    })
}

/// `-ln sum_q w_q exp(-l_q)` and the node posteriors `pi_q`.
pub fn marginal_value(weights: &[f64], values: &[f64]) -> (f64, Vec<f64>) {
    let terms: Vec<f64> = weights
        .iter()
        .zip(values)
        .map(|(w, l)| math::ln(*w) - l)
        .collect();
    let total = math::log_sum_exp(&terms);
    let posterior = terms.iter().map(|t| math::exp(t - total)).collect();
    (-total, posterior)
}

/// A copy of `population` holding only `keep` (subject ids; every subject when `None`) with the
/// given covariate values written in: each filled covariate's record set to the value, or added
/// beside the subject's first covariate record where it has none, and each filled covariate's
/// declaration admitting no missing state (every subject kept now has a value).
pub fn filled_population(
    population: &SegmentedPopulation,
    fills: &BTreeMap<String, BTreeMap<String, SeriesValue>>,
    keep: Option<&BTreeSet<String>>,
) -> Result<SegmentedPopulation> {
    let mut out = population.clone();
    if let Some(keep) = keep {
        out.subjects.retain(|s| keep.contains(&s.subject.0));
    }
    let mut filled_covariates: BTreeSet<String> = BTreeSet::new();
    for subject in &mut out.subjects {
        let Some(values) = fills.get(&subject.subject.0) else {
            continue;
        };
        for (covariate, value) in values {
            filled_covariates.insert(covariate.clone());
            let mut found = false;
            for record in &mut subject.events {
                if let EventKind::CovariateValue {
                    covariate: id,
                    value: v,
                    missing,
                } = &mut record.event
                {
                    if id == covariate {
                        *v = Some(value.clone());
                        *missing = None;
                        found = true;
                    }
                }
            }
            if !found {
                let template = subject
                    .events
                    .iter()
                    .position(|r| matches!(r.event, EventKind::CovariateValue { .. }))
                    .ok_or_else(|| {
                        MantraError::Validation(format!(
                            "subject {} carries no covariate record to write `{covariate}` beside",
                            subject.subject.0
                        ))
                    })?;
                let mut record = subject.events[template].clone();
                record.event = EventKind::CovariateValue {
                    covariate: covariate.clone(),
                    value: Some(value.clone()),
                    missing: None,
                };
                subject.events.insert(template + 1, record);
            }
        }
    }
    out.total_records = out.subjects.iter().map(|s| s.events.len()).sum();
    if keep.is_none() || fills.len() == out.subjects.len() {
        for declaration in &mut out.declarations.covariates {
            if filled_covariates.contains(&declaration.id) {
                declaration.missingness = mantra_data::MissingnessDeclaration::Forbidden;
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// With no value missing, EM is the complete-data maximum likelihood estimate in one step.
    #[test]
    fn em_on_complete_data_is_the_sample_moments() {
        let rows: Vec<Vec<Option<f64>>> = (0..20)
            .map(|i| {
                let x = i as f64;
                vec![Some(x), Some(2.0 * x + ((i * 7) % 5) as f64)]
            })
            .collect();
        let (mean, covariance, iterations, converged, _) =
            em_multivariate_normal(&rows, 1e-12, 100).unwrap();
        assert!(converged && iterations <= 2);
        let n = rows.len() as f64;
        let m: Vec<f64> = (0..2)
            .map(|j| rows.iter().map(|r| r[j].unwrap()).sum::<f64>() / n)
            .collect();
        for a in 0..2 {
            assert!((mean[a] - m[a]).abs() < 1e-12);
            for b in 0..2 {
                let c = rows
                    .iter()
                    .map(|r| (r[a].unwrap() - m[a]) * (r[b].unwrap() - m[b]))
                    .sum::<f64>()
                    / n;
                assert!((covariance[a][b] - c).abs() < 1e-10, "{a}{b}");
            }
        }
    }

    /// Monotone missingness (the second covariate missing in some rows) has a closed-form
    /// maximum likelihood estimate (Anderson 1957): the first covariate's moments from every row,
    /// the regression of the second on the first from the complete rows. EM must reach it.
    #[test]
    fn em_with_monotone_missingness_reaches_the_closed_form_estimate() {
        let x: Vec<f64> = (0..40).map(|i| ((i * 13) % 17) as f64 / 3.0).collect();
        let y: Vec<f64> = x
            .iter()
            .enumerate()
            .map(|(i, v)| 1.5 + 0.8 * v + (((i * 7) % 11) as f64 - 5.0) / 4.0)
            .collect();
        let rows: Vec<Vec<Option<f64>>> = (0..40)
            .map(|i| vec![Some(x[i]), (i % 4 != 0).then_some(y[i])])
            .collect();
        let (mean, covariance, _, converged, _) =
            em_multivariate_normal(&rows, 1e-13, 10_000).unwrap();
        assert!(converged);
        let n = x.len() as f64;
        let mx = x.iter().sum::<f64>() / n;
        let vx = x.iter().map(|v| (v - mx) * (v - mx)).sum::<f64>() / n;
        let complete: Vec<usize> = (0..40).filter(|i| i % 4 != 0).collect();
        let nc = complete.len() as f64;
        let mxc = complete.iter().map(|&i| x[i]).sum::<f64>() / nc;
        let myc = complete.iter().map(|&i| y[i]).sum::<f64>() / nc;
        let sxx = complete.iter().map(|&i| (x[i] - mxc).powi(2)).sum::<f64>() / nc;
        let sxy = complete
            .iter()
            .map(|&i| (x[i] - mxc) * (y[i] - myc))
            .sum::<f64>()
            / nc;
        let syy = complete.iter().map(|&i| (y[i] - myc).powi(2)).sum::<f64>() / nc;
        let slope = sxy / sxx;
        let residual = syy - slope * sxy;
        let my = myc + slope * (mx - mxc);
        let vxy = slope * vx;
        let vy = residual + slope * slope * vx;
        assert!((mean[0] - mx).abs() < 1e-9);
        assert!((mean[1] - my).abs() < 1e-8, "{} vs {my}", mean[1]);
        assert!((covariance[0][1] - vxy).abs() < 1e-8);
        assert!((covariance[1][1] - vy).abs() < 1e-8);
    }

    /// The nodes of a subject reproduce its conditional mean and variance.
    #[test]
    fn nodes_carry_the_conditional_moments() {
        let names: Vec<String> = (0..30).map(|i| format!("s{i}")).collect();
        let a: Vec<Option<SeriesValue>> = (0..30)
            .map(|i| Some(SeriesValue::Number(((i * 7) % 13) as f64)))
            .collect();
        let b: Vec<Option<SeriesValue>> = (0..30)
            .map(|i| {
                (i != 3).then(|| {
                    SeriesValue::Number(2.0 + 0.5 * ((i * 7) % 13) as f64 + (i % 3) as f64)
                })
            })
            .collect();
        let values = BTreeMap::from([("A".to_string(), a), ("B".to_string(), b)]);
        let marginal =
            marginalize(&values, &BTreeMap::new(), 5, 625, 1e-12, 10_000, &names).unwrap();
        let nodes = &marginal.nodes[&3];
        assert_eq!(nodes.len(), 5);
        let model = &marginal.model;
        let (m, s) = (&model.mean, &model.covariance);
        let xa = 3.0 * 7.0 % 13.0;
        let cmean = m[1] + s[1][0] / s[0][0] * (xa - m[0]);
        let cvar = s[1][1] - s[1][0] * s[0][1] / s[0][0];
        let value = |n: &SubjectNode| match &n.values["B"] {
            SeriesValue::Number(x) => *x,
            _ => unreachable!(),
        };
        let mean: f64 = nodes.iter().map(|n| n.weight * value(n)).sum();
        let var: f64 = nodes
            .iter()
            .map(|n| n.weight * (value(n) - mean).powi(2))
            .sum();
        assert!((mean - cmean).abs() < 1e-10, "{mean} vs {cmean}");
        assert!((var - cvar).abs() < 1e-10, "{var} vs {cvar}");
        assert!((nodes.iter().map(|n| n.weight).sum::<f64>() - 1.0).abs() < 1e-14);
    }

    #[test]
    fn the_rule_parses_and_defaults() {
        let rule: MissingCovariates =
            serde_json::from_value(serde_json::json!({"rule": "marginalize"})).unwrap();
        match &rule {
            MissingCovariates::Marginalize {
                nodes_per_dimension,
                max_nodes,
                ..
            } => assert_eq!((*nodes_per_dimension, *max_nodes), (5, 625)),
            _ => unreachable!(),
        }
        assert!(MissingCovariates::default().is_refuse());
        let (value, pi) = marginal_value(&[0.5, 0.5], &[1.0, 1.0]);
        assert!((value - 1.0).abs() < 1e-15 && (pi[0] - 0.5).abs() < 1e-15);
    }
}
