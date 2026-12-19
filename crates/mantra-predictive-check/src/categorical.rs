//! Categorical VPCs (issue #87, slice 3; `docs/vpc.md`, "Categorical and count endpoints"): for a
//! discrete endpoint, the proportion of a bin's records in each declared category, observed
//! against each replicate's proportion of the same records, summarized across replicates. The
//! bins, strata and x are a continuous VPC's; nothing is a quantile of a category.
//!
//! A replicate's proportion in a bin is over its present values (an absent value, a failed subject
//! simulation, is left out of that replicate's denominator and counted); fewer than
//! `minimum_records` values leave the bin's proportions undefined on that side.
//!
//! A binless check ("Binless categorical checks") forms each category's proportion as a smooth
//! function of x, by kernel-weighted proportions or by a penalized multinomial logit
//! (`multinomial_spline`), for the observed records and for each replicate alike, and summarizes
//! the replicates at grid points.

use crate::binless::silverman;
use crate::multinomial_spline::{self, CubicBasis};
use crate::records::{CheckRecord, RecordKey, SimulatedValue};
use crate::vpc::{
    bin_of, digest, edges_of, quantile_of, sorted, Bandwidth, Binning, Closed, ExcludedRecord,
    FailurePolicy, Stratify, XVariable,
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
    Levels {
        /// The values the endpoint takes, at least two, distinct and finite, in the order the
        /// categories are reported; ascending where `statistic` is `at_least`.
        levels: Vec<f64>,
    },
    /// Each count `0, 1, ..., maximum - 1` its own category and `>= maximum` the last.
    Counts {
        /// The count at and above which every value shares the last category; at least one.
        maximum: u32,
    },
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

/// What a categorical check reports of a bin's (or a grid point's) categories.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CategoricalStatistic {
    /// The proportion in each category.
    #[default]
    Proportion,
    /// For an ordered endpoint (counts, or levels declared ascending), the proportion at or above
    /// each category but the first, `P(Y >= k)`: responders at each level. Summed within each
    /// replicate before the interval across replicates is taken.
    AtLeast,
}

fn is_proportion(s: &CategoricalStatistic) -> bool {
    *s == CategoricalStatistic::Proportion
}

/// How a categorical check groups its records on x, in each stratum.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum CategoricalBinning {
    /// Declared edges, ascending; a record outside them is excluded by name.
    Edges {
        /// The bin edges on x, at least two and strictly increasing.
        edges: Vec<f64>,
        /// Which end of a bin is closed: `left` is `[a, b)` with the last bin `[a, b]`, `right`
        /// the mirror.
        closed: Closed,
    },
    /// `bins` bins with edges at the type-7 quantiles of the stratum's x values, left-closed.
    EqualCount {
        /// The number of bins in each stratum, at least one; tied edges are merged.
        bins: usize,
    },
    /// Each distinct x value its own bin, at most `maximum` of them.
    DistinctX {
        /// The most distinct x values a stratum may have; more refuse the check, naming edges or
        /// equal-count bins instead.
        maximum: usize,
    },
    /// No bins: each category's proportion a smooth function of x, evaluated at `grid_points`
    /// evenly spaced x values from the stratum's least to its greatest.
    Binless {
        /// How the proportions are smoothed over x, the same setting on the observed records and
        /// in every replicate.
        method: CategoricalSmoother,
        /// The number of evenly spaced x values the smooth is read at, from the stratum's least x
        /// to its greatest; at least two.
        grid_points: usize,
    },
}

impl CategoricalBinning {
    /// The binned forms as a continuous check's binning; `None` for a binless check.
    pub fn binned(&self) -> Option<Binning> {
        match self {
            Self::Edges { edges, closed } => Some(Binning::Edges {
                edges: edges.clone(),
                closed: *closed,
            }),
            Self::EqualCount { bins } => Some(Binning::EqualCount { bins: *bins }),
            Self::DistinctX { maximum } => Some(Binning::DistinctX { maximum: *maximum }),
            Self::Binless { .. } => None,
        }
    }
}

/// How a binless categorical check smooths the proportions over x.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum CategoricalSmoother {
    /// At each x, the share of the stratum's Gaussian kernel weight (in x) on the records of
    /// each category, over the present values; Kish's effective number of records is the
    /// denominator `minimum_records` is held to.
    KernelProportion {
        /// The Gaussian kernel's bandwidth in x: declared, or Silverman's rule on the stratum's x.
        bandwidth: Bandwidth,
    },
    /// A multinomial logit whose every category's log-odds is a cubic P-spline with
    /// `coefficients` coefficients on equally spaced knots over the stratum's x range, the
    /// categories' coefficients summing to zero (no reference category), minimizing the negative
    /// log-likelihood plus `lambda / 2` times every category's sum of squared second differences.
    /// `lambda` is chosen on the observed records and used for every replicate.
    PenalizedMultinomialLogit {
        /// The number of cubic P-spline coefficients of each category's log-odds; at least four.
        coefficients: usize,
        /// The smoothing parameter: declared, or chosen by AIC on the observed records.
        lambda: LogitLambda,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum LogitLambda {
    /// One declared smoothing parameter.
    Value {
        /// The smoothing parameter, finite and nonnegative, used for the observed records and
        /// every replicate.
        lambda: f64,
    },
    /// The candidate with the least AIC on the observed records, `2 NLL + 2 edf` with
    /// `edf = tr((H + lambda S)^-1 H)`, `H` the likelihood's information at the fit.
    Aic {
        /// The candidate values, one or more, finite and nonnegative; a choice at the least or
        /// greatest is noted.
        candidates: Vec<f64>,
    },
}

/// `mantra.categorical-vpc-request/v1alpha1`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(title = "mantra categorical VPC request")]
pub struct CategoricalVpcRequest {
    /// Always `mantra.categorical-vpc-request/v1alpha1`.
    pub schema_version: String,
    /// The discrete endpoint checked; required where the model has more than one, absent the
    /// model's only endpoint.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub endpoint: Option<String>,
    /// The x axis: `time`, or `time_after_dose` (a record with no dose at or before it is
    /// excluded by name).
    pub x: XVariable,
    /// Edges, equal-count or distinct-x bins, or a binless smooth.
    pub binning: CategoricalBinning,
    pub categories: Categories,
    /// The proportion in each category (the default) or at or above each.
    #[serde(default, skip_serializing_if = "is_proportion")]
    pub statistic: CategoricalStatistic,
    /// The sample quantile definition of the interval across replicates and of each bin's x.
    pub quantile_type: QuantileType,
    /// The level of the interval of each simulated proportion across replicates, in (0, 1).
    pub interval: f64,
    /// Strata by a subject's baseline covariate, reported in the declaration's order; absent,
    /// every record is in one stratum.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stratify: Option<Stratify>,
    /// The records compared (`docs/vpc.md`, "Selecting records"): a time window, dose numbers
    /// and baseline covariate levels, applied alike to the observed and the simulated side.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub select: Option<crate::selection::RecordSelection>,
    /// Fewer values on a side leave that side's proportions undefined; a binless kernel
    /// proportion holds Kish's effective number of records to it. At least one.
    pub minimum_records: usize,
    /// What the simulations assume of dosing, sampling and dropout, printed on the figure.
    /// Required.
    pub design_assumptions: String,
    /// What an absent simulated value does: `keep_in_denominator` leaves it out of that
    /// replicate's denominator and counts it, `refuse` refuses the check.
    pub failure_policy: FailurePolicy,
}

impl CategoricalVpcRequest {
    /// The labels of what is reported: each category, or `>= ` each category but the first.
    pub fn reported_labels(&self) -> Vec<String> {
        let labels = self.categories.labels();
        match self.statistic {
            CategoricalStatistic::Proportion => labels,
            CategoricalStatistic::AtLeast => match &self.categories {
                Categories::Counts { maximum } => {
                    (1..=*maximum).map(|k| format!(">= {k}")).collect()
                }
                Categories::Levels { .. } => {
                    labels[1..].iter().map(|l| format!(">= {l}")).collect()
                }
            },
        }
    }

    /// What is reported of one side's category proportions.
    fn reported(&self, shares: Vec<f64>) -> Vec<f64> {
        match self.statistic {
            CategoricalStatistic::Proportion => shares,
            CategoricalStatistic::AtLeast => {
                let mut out = vec![0.0; shares.len() - 1];
                let mut tail = 0.0;
                for c in (1..shares.len()).rev() {
                    tail += shares[c];
                    out[c - 1] = tail;
                }
                out
            }
        }
    }

    pub fn problems(&self) -> Vec<String> {
        let mut out = Vec::new();
        if self.schema_version != CATEGORICAL_VPC_REQUEST_SCHEMA {
            out.push(format!(
                "schema_version: expected {CATEGORICAL_VPC_REQUEST_SCHEMA}, found {}",
                self.schema_version
            ));
        }
        if let CategoricalBinning::Binless {
            method,
            grid_points,
        } = &self.binning
        {
            if *grid_points < 2 {
                out.push("binning.grid_points: at least two".into());
            }
            match method {
                CategoricalSmoother::KernelProportion {
                    bandwidth: Bandwidth::Value { h },
                } if !(h.is_finite() && *h > 0.0) => {
                    out.push(format!("binning.method.bandwidth: {h} is not positive"));
                }
                CategoricalSmoother::KernelProportion { .. } => {}
                CategoricalSmoother::PenalizedMultinomialLogit {
                    coefficients,
                    lambda,
                } => {
                    if *coefficients < 4 {
                        out.push(
                            "binning.method.coefficients: a cubic P-spline needs at least four"
                                .into(),
                        );
                    }
                    let candidates = match lambda {
                        LogitLambda::Value { lambda } => vec![*lambda],
                        LogitLambda::Aic { candidates } => candidates.clone(),
                    };
                    if candidates.is_empty() {
                        out.push("binning.method.lambda.candidates: at least one".into());
                    }
                    if candidates.iter().any(|l| !(l.is_finite() && *l >= 0.0)) {
                        out.push(
                            "binning.method.lambda: every smoothing parameter finite and at least zero"
                                .into(),
                        );
                    }
                }
            }
        }
        if let CategoricalBinning::Edges { edges, .. } = &self.binning {
            if edges.len() < 2
                || edges
                    .windows(2)
                    .any(|w| w[1].partial_cmp(&w[0]) != Some(std::cmp::Ordering::Greater))
            {
                out.push("binning.edges: at least two strictly increasing edges".into());
            }
        }
        if let CategoricalBinning::EqualCount { bins: 0 } = self.binning {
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
        if let (CategoricalStatistic::AtLeast, Categories::Levels { levels }) =
            (self.statistic, &self.categories)
        {
            if levels
                .windows(2)
                .any(|w| w[1].partial_cmp(&w[0]) != Some(std::cmp::Ordering::Greater))
            {
                out.push(
                    "statistic: at_least reads ordered categories; declare the levels ascending"
                        .into(),
                );
            }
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
        if let Some(select) = &self.select {
            out.extend(select.problems("select"));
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
    /// Observed records per declared category, whatever the statistic.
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
    /// A binned check's bins; empty for a binless one.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub bins: Vec<CategoricalBin>,
    /// A binless check's curves.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub binless: Option<BinlessCategorical>,
}

/// A binless stratum: the proportions at its grid points and what smoothed them.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BinlessCategorical {
    pub records: usize,
    /// Observed records per category.
    pub observed_counts: Vec<usize>,
    pub points: Vec<CategoricalPoint>,
    pub smoothing: CategoricalSmoothing,
    pub simulated_expected: usize,
    pub simulated_absent: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CategoricalPoint {
    pub x: f64,
    /// Kish's effective number of observed records at x (kernel proportions).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effective_records: Option<f64>,
    pub proportions: Vec<CategoryProportion>,
    /// Why the observed proportions are undefined here, where they are.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observed_undefined: Option<String>,
}

/// What a binless categorical stratum was smoothed with.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CategoricalSmoothing {
    /// `kernel_proportion` or `penalized_multinomial_logit`.
    pub method: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bandwidth: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coefficients: Option<usize>,
    /// The smoothing parameter used.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lambda: Option<f64>,
    /// Each candidate's fit of the observed records.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub criterion: Vec<LogitScore>,
    /// Each replicate's minimized objective, in replicate order; none where it had too few
    /// records or its fit failed.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub replicate_objectives: Vec<Option<f64>>,
    /// Replicates whose fit failed, with the reason; they stay in the requested count and are
    /// left out of the curves' intervals.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub failed_fits: Vec<FailedFit>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct LogitScore {
    pub lambda: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub objective: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub negative_log_likelihood: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub edf: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub aic: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub newton_steps: Option<usize>,
    /// Why the fit failed, where it did.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure: Option<String>,
    /// Categories with no observed record (probability zero, not fitted).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub absent_categories: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FailedFit {
    pub replicate: usize,
    pub reason: String,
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
    /// What each reported proportion is of: a category, or `>= ` a category (`statistic:
    /// at_least`).
    pub categories: Vec<String>,
    pub strata: Vec<CategoricalStratum>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub excluded: Vec<ExcludedRecord>,
    /// Records of other states (censored, missing, excluded, aggregate) in the endpoint.
    pub other_states: BTreeMap<String, usize>,
    /// What the declared selection kept and left out, by reason.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selection: Option<crate::selection::SelectionRecord>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub notes: Vec<String>,
    #[serde(default)]
    pub sources: BTreeMap<String, String>,
    /// A FREM model's experiment and, in the joint experiment, its drawn covariates checked as
    /// their own variables (issue #405).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frem: Option<crate::frem::FremCheck>,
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
    let reported_labels = request.reported_labels();
    let k_out = reported_labels.len();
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
    let strata_names = crate::vpc::order_strata(request.stratify.as_ref(), strata_names);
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
        let binning = match request.binning.binned() {
            Some(binning) => binning,
            None => {
                let CategoricalBinning::Binless {
                    method,
                    grid_points,
                } = &request.binning
                else {
                    unreachable!("only a binless check has no binning")
                };
                let binless = binless_stratum(
                    request,
                    method,
                    *grid_points,
                    &in_stratum,
                    inputs,
                    &labels,
                    &reported_labels,
                )
                .map_err(|e| format!("stratum `{name}`: {e}"))?;
                absent_total += binless.simulated_absent;
                strata.push(CategoricalStratum {
                    name: name.clone(),
                    bins: Vec::new(),
                    binless: Some(binless),
                });
                continue;
            }
        };
        let (edges, closed, distinct) = edges_of(&binning, &xs, request.quantile_type)?;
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
            let mut per_category: Vec<Vec<f64>> = vec![Vec::new(); k_out];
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
                    let shares = counts.iter().map(|c| *c as f64 / present as f64).collect();
                    for (c, v) in request.reported(shares).into_iter().enumerate() {
                        per_category[c].push(v);
                    }
                }
            }
            if absent > 0 && request.failure_policy == FailurePolicy::Refuse {
                return Err(format!(
                    "{absent} simulated values are absent and the failure policy refuses the check"
                ));
            }
            absent_total += absent;
            let observed = (n >= request.minimum_records).then(|| {
                request.reported(
                    observed_counts
                        .iter()
                        .map(|c| *c as f64 / n as f64)
                        .collect(),
                )
            });
            let proportions = (0..k_out)
                .map(|c| {
                    let reps = sorted(per_category[c].clone());
                    CategoryProportion {
                        category: reported_labels[c].clone(),
                        observed: observed.as_ref().map(|o| o[c]),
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
            binless: None,
        });
    }
    let mut notes = Vec::new();
    for stratum in &strata {
        let Some(binless) = &stratum.binless else {
            continue;
        };
        let smoothing = &binless.smoothing;
        if let (Some(used), true) = (smoothing.lambda, smoothing.criterion.len() > 1) {
            let candidates = smoothing.criterion.iter().map(|c| c.lambda);
            let least = candidates.clone().fold(f64::INFINITY, f64::min);
            let most = candidates.fold(f64::NEG_INFINITY, f64::max);
            if used == least || used == most {
                notes.push(format!(
                    "{}: AIC chose lambda {used}, the {} candidate; a wider range may choose another",
                    stratum.name,
                    if used == least { "least" } else { "greatest" }
                ));
            }
        }
        if !smoothing.failed_fits.is_empty() {
            notes.push(format!(
                "{}: {} replicate fits failed ({}); they stay in the replicate count and are left out of the intervals",
                stratum.name,
                smoothing.failed_fits.len(),
                smoothing.failed_fits[0].reason
            ));
        }
    }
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
        categories: reported_labels,
        strata,
        excluded,
        other_states,
        selection: None,
        notes,
        sources: BTreeMap::new(),
        frem: None,
    })
}

/// Kish's effective number of the weights of the records present.
fn kish<'a>(weights: impl Iterator<Item = &'a f64>) -> f64 {
    let (s, s2) = weights.fold((0.0, 0.0), |(s, s2), w| (s + w, s2 + w * w));
    if s2 > 0.0 {
        s * s / s2
    } else {
        0.0
    }
}

/// The kernel-weighted proportions of `values` (a category or absent) at one grid point, and
/// Kish's effective number of the records present.
fn kernel_proportions(values: &[Option<usize>], weights: &[f64], k: usize) -> (Vec<f64>, f64) {
    let mut shares = vec![0.0; k];
    let mut total = 0.0;
    for (v, w) in values.iter().zip(weights) {
        if let Some(c) = v {
            shares[*c] += w;
            total += w;
        }
    }
    let n_eff = kish(
        values
            .iter()
            .zip(weights)
            .filter(|(v, _)| v.is_some())
            .map(|(_, w)| w),
    );
    if total > 0.0 {
        for share in &mut shares {
            *share /= total;
        }
    }
    (shares, n_eff)
}

/// A binless categorical stratum.
fn binless_stratum(
    request: &CategoricalVpcRequest,
    method: &CategoricalSmoother,
    grid_points: usize,
    records: &[(&CheckRecord, usize)],
    inputs: &CategoricalInputs,
    labels: &[String],
    reported_labels: &[String],
) -> Result<BinlessCategorical, String> {
    let k = labels.len();
    let xs: Vec<f64> = records.iter().map(|(r, _)| inputs.x[&r.key()]).collect();
    let observed: Vec<Option<usize>> = records.iter().map(|(_, c)| Some(*c)).collect();
    let mut observed_counts = vec![0usize; k];
    for (_, c) in records {
        observed_counts[*c] += 1;
    }
    let mut replicates: Vec<Vec<Option<usize>>> = Vec::with_capacity(inputs.replicates);
    let mut absent = 0usize;
    for rep in 0..inputs.replicates {
        let mut values = Vec::with_capacity(records.len());
        for (r, _) in records {
            match inputs.simulated[&r.key()][rep] {
                SimulatedValue::Value(v) => {
                    values.push(Some(request.categories.of(v).map_err(|e| {
                        format!(
                        "the simulated value of subject {} source row {} in replicate {rep}: {e}",
                        r.subject, r.source_row
                    )
                    })?))
                }
                _ => {
                    absent += 1;
                    values.push(None);
                }
            }
        }
        replicates.push(values);
    }
    if absent > 0 && request.failure_policy == FailurePolicy::Refuse {
        return Err(format!(
            "{absent} simulated values are absent and the failure policy refuses the check"
        ));
    }
    let (lo, hi) = xs
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), x| {
            (a.min(*x), b.max(*x))
        });
    let grid: Vec<f64> = if lo == hi {
        vec![lo]
    } else {
        (0..grid_points)
            .map(|i| lo + (hi - lo) * i as f64 / (grid_points - 1) as f64)
            .collect()
    };
    let minimum = request.minimum_records;
    // observed[g] and simulated[replicate][g]: the proportions, where defined.
    let mut observed_curve: Vec<Option<Vec<f64>>> = vec![None; grid.len()];
    let mut observed_reason: Vec<Option<String>> = vec![None; grid.len()];
    let mut simulated: Vec<Vec<Option<Vec<f64>>>> = vec![vec![None; grid.len()]; replicates.len()];
    let mut effective_records = vec![None; grid.len()];
    let mut smoothing = CategoricalSmoothing {
        method: String::new(),
        bandwidth: None,
        coefficients: None,
        lambda: None,
        criterion: Vec::new(),
        replicate_objectives: Vec::new(),
        failed_fits: Vec::new(),
    };
    match method {
        CategoricalSmoother::KernelProportion { bandwidth } => {
            let h = match bandwidth {
                Bandwidth::Value { h } => *h,
                Bandwidth::Silverman => silverman(&xs)?,
            };
            smoothing.method = "kernel_proportion".into();
            smoothing.bandwidth = Some(h);
            for (g, at) in grid.iter().enumerate() {
                let weights: Vec<f64> = xs
                    .iter()
                    .map(|x| crate::binless::gaussian(*x, *at, h))
                    .collect();
                let (shares, n_eff) = kernel_proportions(&observed, &weights, k);
                effective_records[g] = Some(n_eff);
                if n_eff < minimum as f64 {
                    observed_reason[g] = Some(format!("fewer than {minimum} effective records"));
                } else {
                    observed_curve[g] = Some(request.reported(shares));
                }
                for (rep, values) in replicates.iter().enumerate() {
                    let (shares, n_eff) = kernel_proportions(values, &weights, k);
                    if n_eff >= minimum as f64 {
                        simulated[rep][g] = Some(request.reported(shares));
                    }
                }
            }
        }
        CategoricalSmoother::PenalizedMultinomialLogit {
            coefficients,
            lambda,
        } => {
            smoothing.method = "penalized_multinomial_logit".into();
            smoothing.coefficients = Some(*coefficients);
            let basis = CubicBasis::new(lo, hi, *coefficients)?;
            let candidates = match lambda {
                LogitLambda::Value { lambda } => vec![*lambda],
                LogitLambda::Aic { candidates } => candidates.clone(),
            };
            let categories: Vec<usize> = records.iter().map(|(_, c)| *c).collect();
            let enough = records.len() >= minimum;
            let mut fits = Vec::new();
            for candidate in &candidates {
                let fit = if enough {
                    multinomial_spline::fit(&basis, &xs, &categories, k, *candidate, true)
                } else {
                    Err(format!("fewer than {minimum} observed records"))
                };
                smoothing.criterion.push(match &fit {
                    Ok(f) => LogitScore {
                        lambda: *candidate,
                        objective: Some(f.objective),
                        negative_log_likelihood: Some(f.negative_log_likelihood),
                        edf: f.edf,
                        aic: f.aic(),
                        newton_steps: Some(f.newton_steps),
                        failure: None,
                        absent_categories: (0..k)
                            .filter(|c| !f.present[*c])
                            .map(|c| labels[c].clone())
                            .collect(),
                    },
                    Err(e) => LogitScore {
                        lambda: *candidate,
                        objective: None,
                        negative_log_likelihood: None,
                        edf: None,
                        aic: None,
                        newton_steps: None,
                        failure: Some(e.clone()),
                        absent_categories: Vec::new(),
                    },
                });
                fits.push(fit);
            }
            // The least AIC (the first of equal ones); a declared value is used as it is.
            let chosen = match lambda {
                LogitLambda::Value { .. } => 0,
                LogitLambda::Aic { .. } => fits
                    .iter()
                    .enumerate()
                    .filter_map(|(i, f)| f.as_ref().ok().and_then(|f| f.aic()).map(|a| (i, a)))
                    .fold(None, |best: Option<(usize, f64)>, (i, a)| match best {
                        Some((_, b)) if b <= a => best,
                        _ => Some((i, a)),
                    })
                    .map(|(i, _)| i)
                    .ok_or_else(|| {
                        format!(
                            "no candidate smoothing parameter fits the observed records: {}",
                            smoothing
                                .criterion
                                .iter()
                                .filter_map(|c| c.failure.clone())
                                .next()
                                .unwrap_or_default()
                        )
                    })?,
            };
            let used = candidates[chosen];
            smoothing.lambda = Some(used);
            match &fits[chosen] {
                Ok(fit) => {
                    for (g, at) in grid.iter().enumerate() {
                        observed_curve[g] = fit.probabilities(*at).map(|p| request.reported(p));
                    }
                }
                Err(e) => {
                    for reason in &mut observed_reason {
                        *reason = Some(e.clone());
                    }
                }
            }
            for (rep, values) in replicates.iter().enumerate() {
                let (x, c): (Vec<f64>, Vec<usize>) = values
                    .iter()
                    .zip(&xs)
                    .filter_map(|(v, x)| v.map(|c| (*x, c)))
                    .unzip();
                if x.len() < minimum {
                    smoothing.replicate_objectives.push(None);
                    continue;
                }
                match multinomial_spline::fit(&basis, &x, &c, k, used, false) {
                    Ok(fit) => {
                        smoothing.replicate_objectives.push(Some(fit.objective));
                        for (g, at) in grid.iter().enumerate() {
                            simulated[rep][g] = fit.probabilities(*at).map(|p| request.reported(p));
                        }
                    }
                    Err(reason) => {
                        smoothing.replicate_objectives.push(None);
                        smoothing.failed_fits.push(FailedFit {
                            replicate: rep,
                            reason,
                        });
                    }
                }
            }
        }
    }
    let lower_p = (1.0 - request.interval) / 2.0;
    let points = grid
        .iter()
        .enumerate()
        .map(|(g, at)| CategoricalPoint {
            x: *at,
            effective_records: effective_records[g],
            proportions: (0..reported_labels.len())
                .map(|c| {
                    let reps = sorted(
                        simulated
                            .iter()
                            .filter_map(|curve| curve[g].as_ref().map(|p| p[c]))
                            .collect(),
                    );
                    CategoryProportion {
                        category: reported_labels[c].clone(),
                        observed: observed_curve[g].as_ref().map(|p| p[c]),
                        median: quantile_of(&reps, 0.5, request.quantile_type),
                        lower: quantile_of(&reps, lower_p, request.quantile_type),
                        upper: quantile_of(&reps, 1.0 - lower_p, request.quantile_type),
                        defined_replicates: reps.len(),
                    }
                })
                .collect(),
            observed_undefined: observed_reason[g].clone(),
        })
        .collect();
    Ok(BinlessCategorical {
        records: records.len(),
        observed_counts,
        points,
        smoothing,
        simulated_expected: records.len() * inputs.replicates,
        simulated_absent: absent,
    })
}

#[cfg(test)]
mod tests {
    use super::{CategoricalStatistic, CategoricalVpcRequest, Categories};

    #[test]
    fn at_least_reports_the_upper_tail_of_each_category_but_the_first() {
        let mut request: CategoricalVpcRequest = serde_json::from_value(serde_json::json!({
            "schema_version": "mantra.categorical-vpc-request/v1alpha1",
            "x": {"kind": "time"},
            "binning": {"kind": "distinct_x", "maximum": 5},
            "categories": {"kind": "counts", "maximum": 3},
            "quantile_type": "type7", "interval": 0.9, "minimum_records": 1,
            "design_assumptions": "test", "failure_policy": "keep_in_denominator"
        }))
        .unwrap();
        assert_eq!(request.statistic, CategoricalStatistic::Proportion);
        request.statistic = CategoricalStatistic::AtLeast;
        assert_eq!(request.reported_labels(), vec![">= 1", ">= 2", ">= 3"]);
        let tail = request.reported(vec![0.1, 0.2, 0.3, 0.4]);
        let expected = [0.9, 0.7, 0.4];
        for (a, b) in tail.iter().zip(expected) {
            assert!((a - b).abs() < 1e-15);
        }
        request.categories = Categories::Levels {
            levels: vec![2.0, 1.0],
        };
        assert!(request.problems().iter().any(|p| p.contains("ascending")));
    }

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
