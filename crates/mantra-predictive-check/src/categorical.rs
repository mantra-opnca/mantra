//! Categorical VPCs (issue #87, slice 3; `docs/vpc.md`, "Categorical and count endpoints"): for a
//! discrete endpoint, the proportion of a bin's records in each declared category, observed
//! against each replicate's proportion of the same records, summarized across replicates. The
//! bins, strata and x are a continuous VPC's; nothing is a quantile of a category.
//!
//! A replicate's proportion in a bin is over its present values (an absent value, a failed subject
//! simulation, is left out of that replicate's denominator and counted); fewer than
//! `minimum_records` values leave the bin's proportions undefined on that side.

use crate::records::{CheckRecord, RecordKey, SimulatedValue};
use crate::vpc::{
    bin_of, digest, edges_of, quantile_of, sorted, Binning, ExcludedRecord, FailurePolicy,
    Stratify, XVariable,
};
use mantra_engine::PredictionRecordState;
use mantra_types::quantile::QuantileType;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const CATEGORICAL_VPC_REQUEST_SCHEMA: &str = "mantra.categorical-vpc-request/v1alpha1";
pub const CATEGORICAL_VPC_SUMMARY_SCHEMA: &str = "mantra.categorical-vpc-summary/v1alpha1";

/// The categories a record's value falls in.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Categories {
    /// Each declared value its own category; any other value is refused by name.
    Levels { levels: Vec<f64> },
    /// Each count `0, 1, ..., maximum - 1` its own category and `>= maximum` the last.
    Counts { maximum: u32 },
}

impl Categories {
    pub fn labels(&self) -> Vec<String> {
        match self {
            Self::Levels { levels } => levels.iter().map(|l| format!("{l}")).collect(),
            Self::Counts { maximum } => (0..*maximum)
                .map(|k| k.to_string())
                .chain(std::iter::once(format!(">= {maximum}")))
                .collect(),
        }
    }

    /// The category of `value`.
    pub fn of(&self, value: f64) -> Result<usize, String> {
        match self {
            Self::Levels { levels } => levels.iter().position(|l| *l == value).ok_or_else(|| {
                format!("the value {value} is none of the declared levels; declare every level the endpoint takes")
            }),
            Self::Counts { maximum } => {
                if !(value >= 0.0 && value.fract() == 0.0) {
                    return Err(format!("the value {value} is not a count"));
                }
                Ok((value as u64).min(u64::from(*maximum)) as usize)
            }
        }
    }
}

/// `mantra.categorical-vpc-request/v1alpha1`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(title = "mantra categorical VPC request")]
pub struct CategoricalVpcRequest {
    /// Always `mantra.categorical-vpc-request/v1alpha1`.
    pub schema_version: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub endpoint: Option<String>,
    pub x: XVariable,
    /// Edges, equal-count or distinct-x bins; a categorical check has no binless form.
    pub binning: Binning,
    pub categories: Categories,
    /// The sample quantile definition of the interval across replicates and of each bin's x.
    pub quantile_type: QuantileType,
    pub interval: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stratify: Option<Stratify>,
    pub minimum_records: usize,
    pub design_assumptions: String,
    pub failure_policy: FailurePolicy,
}

impl CategoricalVpcRequest {
    pub fn problems(&self) -> Vec<String> {
        let mut out = Vec::new();
        if self.schema_version != CATEGORICAL_VPC_REQUEST_SCHEMA {
            out.push(format!(
                "schema_version: expected {CATEGORICAL_VPC_REQUEST_SCHEMA}, found {}",
                self.schema_version
            ));
        }
        if matches!(self.binning, Binning::Binless { .. }) {
            out.push(
                "binning: a categorical check is binned (edges, equal count or distinct x)".into(),
            );
        }
        if let Binning::Edges { edges, .. } = &self.binning {
            if edges.len() < 2
                || edges
                    .windows(2)
                    .any(|w| w[1].partial_cmp(&w[0]) != Some(std::cmp::Ordering::Greater))
            {
                out.push("binning.edges: at least two strictly increasing edges".into());
            }
        }
        if let Binning::EqualCount { bins: 0 } = self.binning {
            out.push("binning.bins: at least one bin".into());
        }
        match &self.categories {
            Categories::Levels { levels } => {
                if levels.len() < 2 {
                    out.push("categories.levels: at least two".into());
                }
                let mut seen = levels.clone();
                seen.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                if seen.windows(2).any(|w| w[0] == w[1]) || levels.iter().any(|l| !l.is_finite()) {
                    out.push("categories.levels: distinct finite values".into());
                }
            }
            Categories::Counts { maximum } if *maximum == 0 => {
                out.push("categories.maximum: at least one".into())
            }
            Categories::Counts { .. } => {}
        }
        if !(self.interval > 0.0 && self.interval < 1.0) {
            out.push(format!("interval: {} is not in (0, 1)", self.interval));
        }
        if self.minimum_records == 0 {
            out.push("minimum_records: at least one".into());
        }
        if self.design_assumptions.trim().is_empty() {
            out.push(
                "design_assumptions: say what the simulations assume of dosing, sampling and dropout"
                    .into(),
            );
        }
        out
    }
}

/// One category of a bin: the observed proportion and the replicates' median and interval.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CategoryProportion {
    pub category: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observed: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub median: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lower: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub upper: Option<f64>,
    /// Replicates with at least `minimum_records` values in the bin.
    pub defined_replicates: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CategoricalBin {
    pub lower: f64,
    pub upper: f64,
    /// The median x of the bin's records.
    pub x: f64,
    pub records: usize,
    /// Observed records per category.
    pub observed_counts: Vec<usize>,
    pub proportions: Vec<CategoryProportion>,
    /// Simulated values the bin's records should have had over every replicate, and of those the
    /// absent ones (a failed subject simulation, or a value drawn censored).
    pub simulated_expected: usize,
    pub simulated_absent: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CategoricalStratum {
    pub name: String,
    pub bins: Vec<CategoricalBin>,
}

/// `mantra.categorical-vpc-summary/v1alpha1`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(title = "mantra categorical VPC summary")]
pub struct CategoricalVpcSummary {
    pub schema_version: String,
    pub request: CategoricalVpcRequest,
    pub request_digest: String,
    pub endpoint: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub time_unit: Option<String>,
    pub replicates: usize,
    pub categories: Vec<String>,
    pub strata: Vec<CategoricalStratum>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub excluded: Vec<ExcludedRecord>,
    /// Records of other states (censored, missing, excluded, aggregate) in the endpoint.
    pub other_states: BTreeMap<String, usize>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub notes: Vec<String>,
    #[serde(default)]
    pub sources: BTreeMap<String, String>,
}

/// The inputs of a categorical check.
pub struct CategoricalInputs<'a> {
    pub records: &'a [CheckRecord],
    pub x: &'a BTreeMap<RecordKey, f64>,
    pub strata: &'a BTreeMap<RecordKey, String>,
    pub simulated: &'a BTreeMap<RecordKey, Vec<SimulatedValue>>,
    pub replicates: usize,
}

/// The categorical check of `endpoint`'s records.
pub fn summarize(
    request: &CategoricalVpcRequest,
    endpoint: &str,
    inputs: &CategoricalInputs,
) -> Result<CategoricalVpcSummary, String> {
    let problems = request.problems();
    if !problems.is_empty() {
        return Err(format!(
            "the categorical VPC request is invalid: {}",
            problems.join("; ")
        ));
    }
    let labels = request.categories.labels();
    let k = labels.len();
    let mut excluded = Vec::new();
    let mut other_states: BTreeMap<String, usize> = BTreeMap::new();
    let mut compared: Vec<(&CheckRecord, usize)> = Vec::new();
    for r in inputs.records.iter().filter(|r| r.endpoint == endpoint) {
        let value = match (r.state, r.value) {
            (PredictionRecordState::Observed, Some(v)) => v,
            (other, _) => {
                *other_states
                    .entry(format!("{other:?}").to_lowercase())
                    .or_default() += 1;
                continue;
            }
        };
        if !inputs.x.contains_key(&r.key()) {
            excluded.push(ExcludedRecord {
                subject: r.subject.clone(),
                source_row: r.source_row,
                reason: "no dose at or before the record (time after dose)".into(),
            });
            continue;
        }
        let category = request
            .categories
            .of(value)
            .map_err(|e| format!("subject {} source row {}: {e}", r.subject, r.source_row))?;
        compared.push((r, category));
    }
    if compared.is_empty() {
        return Err(format!(
            "the endpoint `{endpoint}` has no observed record to check"
        ));
    }
    let lower_p = (1.0 - request.interval) / 2.0;
    let mut strata_names: Vec<String> = Vec::new();
    for (r, _) in &compared {
        let s = inputs
            .strata
            .get(&r.key())
            .cloned()
            .unwrap_or_else(|| "all".into());
        if !strata_names.contains(&s) {
            strata_names.push(s);
        }
    }
    let mut strata = Vec::new();
    let mut absent_total = 0usize;
    for name in &strata_names {
        let in_stratum: Vec<(&CheckRecord, usize)> = compared
            .iter()
            .copied()
            .filter(|(r, _)| {
                inputs
                    .strata
                    .get(&r.key())
                    .map(String::as_str)
                    .unwrap_or("all")
                    == name
            })
            .collect();
        let xs: Vec<f64> = in_stratum.iter().map(|(r, _)| inputs.x[&r.key()]).collect();
        let (edges, closed, distinct) = edges_of(&request.binning, &xs, request.quantile_type)?;
        let bin_count = if distinct {
            edges.len()
        } else {
            edges.len().saturating_sub(1)
        };
        let mut members: Vec<Vec<(&CheckRecord, usize)>> = vec![Vec::new(); bin_count];
        for (r, c) in &in_stratum {
            match bin_of(inputs.x[&r.key()], &edges, closed, distinct) {
                Some(b) => members[b].push((r, *c)),
                None => excluded.push(ExcludedRecord {
                    subject: r.subject.clone(),
                    source_row: r.source_row,
                    reason: "outside the declared bin edges".into(),
                }),
            }
        }
        let mut bins = Vec::new();
        for (b, records) in members.iter().enumerate() {
            let (lower, upper) = if distinct {
                (edges[b], edges[b])
            } else {
                (edges[b], edges[b + 1])
            };
            let x = quantile_of(
                &sorted(records.iter().map(|(r, _)| inputs.x[&r.key()]).collect()),
                0.5,
                request.quantile_type,
            )
            .unwrap_or(0.5 * (lower + upper));
            let mut observed_counts = vec![0usize; k];
            for (_, c) in records {
                observed_counts[*c] += 1;
            }
            let n = records.len();
            // Each replicate's proportions over its present values.
            let mut per_category: Vec<Vec<f64>> = vec![Vec::new(); k];
            let mut absent = 0usize;
            for rep in 0..inputs.replicates {
                let mut counts = vec![0usize; k];
                let mut present = 0usize;
                for (r, _) in records {
                    match inputs.simulated[&r.key()][rep] {
                        SimulatedValue::Value(v) => {
                            let c = request.categories.of(v).map_err(|e| {
                                format!(
                                    "the simulated value of subject {} source row {} in replicate {rep}: {e}",
                                    r.subject, r.source_row
                                )
                            })?;
                            counts[c] += 1;
                            present += 1;
                        }
                        _ => absent += 1,
                    }
                }
                if present >= request.minimum_records {
                    for c in 0..k {
                        per_category[c].push(counts[c] as f64 / present as f64);
                    }
                }
            }
            if absent > 0 && request.failure_policy == FailurePolicy::Refuse {
                return Err(format!(
                    "{absent} simulated values are absent and the failure policy refuses the check"
                ));
            }
            absent_total += absent;
            let proportions = (0..k)
                .map(|c| {
                    let reps = sorted(per_category[c].clone());
                    CategoryProportion {
                        category: labels[c].clone(),
                        observed: (n >= request.minimum_records)
                            .then(|| observed_counts[c] as f64 / n as f64),
                        median: quantile_of(&reps, 0.5, request.quantile_type),
                        lower: quantile_of(&reps, lower_p, request.quantile_type),
                        upper: quantile_of(&reps, 1.0 - lower_p, request.quantile_type),
                        defined_replicates: reps.len(),
                    }
                })
                .collect();
            bins.push(CategoricalBin {
                lower,
                upper,
                x,
                records: n,
                observed_counts,
                proportions,
                simulated_expected: n * inputs.replicates,
                simulated_absent: absent,
            });
        }
        strata.push(CategoricalStratum {
            name: name.clone(),
            bins,
        });
    }
    let mut notes = Vec::new();
    if absent_total > 0 {
        notes.push(format!(
            "{absent_total} simulated values absent (failed subject simulations), left out of their replicate's proportions and counted"
        ));
    }
    Ok(CategoricalVpcSummary {
        schema_version: CATEGORICAL_VPC_SUMMARY_SCHEMA.into(),
        request: request.clone(),
        request_digest: digest(request),
        endpoint: endpoint.into(),
        time_unit: None,
        replicates: inputs.replicates,
        categories: labels,
        strata,
        excluded,
        other_states,
        notes,
        sources: BTreeMap::new(),
    })
}

#[cfg(test)]
mod tests {
    use super::Categories;

    #[test]
    fn values_fall_in_their_declared_categories() {
        let counts = Categories::Counts { maximum: 3 };
        assert_eq!(counts.labels(), vec!["0", "1", "2", ">= 3"]);
        assert_eq!(counts.of(7.0), Ok(3));
        assert_eq!(counts.of(1.0), Ok(1));
        assert!(counts.of(1.5).is_err());
        let levels = Categories::Levels {
            levels: vec![1.0, 2.0, 3.0],
        };
        assert_eq!(levels.of(2.0), Ok(1));
        assert!(levels
            .of(4.0)
            .unwrap_err()
            .contains("none of the declared levels"));
    }
}
