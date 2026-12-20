//! Visual predictive checks (issue #87, slice 3; `docs/vpc.md`): a declared request, every
//! statistic computed once from the observed records and the simulated replicates of the same
//! design, every denominator kept.
//!
//! In each stratum and bin the observed quantiles are formed from the observed records (a
//! censored record below its limit counted at minus infinity, so a quantile that reaches into
//! censored values is undefined, never imputed); each replicate's quantiles are formed the same
//! way from its simulated values; and the replicates' quantiles are summarized by their median and
//! a declared interval. A failed or absent simulated value stays in the requested denominator and
//! is counted; nothing is invented for it.
//!
//! Corrections: prediction correction after Bergstrand et al. (2011), `Y_pc = lb + (Y - lb)
//! (PRED_bin - lb) / (PRED - lb)` with `PRED_bin` the median population prediction of the bin;
//! reference correction after Ibrahim, Jonsson & Bergstrand (2025), `rcY* = Y PRED_ref / PRED`
//! with `PRED_ref` the population prediction of the record-matched reference dataset, and the
//! optional variability correction on the log scale (see `docs/vpc.md` for the reading taken).

use crate::records::{CheckRecord, RecordKey, SimulatedValue};
use mantra_engine::PredictionRecordState;
use mantra_types::quantile::{quantile_sorted, QuantileType};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const VPC_REQUEST_SCHEMA: &str = "mantra.vpc-request/v1alpha1";
pub const VPC_SUMMARY_SCHEMA: &str = "mantra.vpc-summary/v1alpha1";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum XVariable {
    /// The record's event time.
    Time,
    /// Time since the most recent dose at or before the record (a record with none is excluded
    /// by name).
    TimeAfterDose,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Closed {
    /// `[a, b)`, the last bin `[a, b]`.
    Left,
    /// `(a, b]`, the first bin `[a, b]`.
    Right,
}

/// How records are binned on x, in each stratum.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Binning {
    /// Declared edges, ascending; a record outside them is excluded by name.
    Edges {
        /// The bin edges on x, at least two and strictly increasing.
        edges: Vec<f64>,
        /// Which end of a bin is closed: `left` is `[a, b)` with the last bin `[a, b]`, `right`
        /// the mirror.
        closed: Closed,
    },
    /// `bins` bins with edges at the type-7 quantiles of the stratum's x values (equal counts up
    /// to ties), left-closed.
    EqualCount {
        /// The number of bins in each stratum, at least one; tied edges are merged.
        bins: usize,
    },
    /// Each distinct x value its own bin (a nominal-time design), at most `maximum` of them.
    DistinctX {
        /// The most distinct x values a stratum may have; more refuse the check, naming edges or
        /// equal-count bins instead.
        maximum: usize,
    },
    /// No bins: each percentile a smooth function of x, evaluated at `grid_points` evenly spaced
    /// x values from the stratum's least to its greatest (`docs/vpc.md`, "Binless checks").
    Binless {
        /// How each percentile is smoothed over x, the same setting on the observed records and
        /// in every replicate.
        method: BinlessMethod,
        /// The number of evenly spaced x values the smooth is read at, from the stratum's least x
        /// to its greatest; at least two.
        grid_points: usize,
    },
}

/// How a binless check smooths a percentile over x.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum BinlessMethod {
    /// At each x, the weighted quantile of the stratum's values, Gaussian kernel weights in x.
    KernelQuantile {
        /// The Gaussian kernel's bandwidth in x: declared, or Silverman's rule on the stratum's x.
        bandwidth: Bandwidth,
    },
    /// Additive quantile regression (Jamsen et al. 2018; Koenker, Ng & Portnoy 1994): per
    /// percentile, the piecewise-linear function with knots at the distinct x minimizing the
    /// check loss plus half `lambda` times the total variation of its slope (quantreg's `rqss`
    /// convention), `lambda` chosen on the observed records and used for every replicate.
    AdditiveQuantileRegression {
        /// The smoothing parameter: declared, or chosen per percentile by AIC on the observed
        /// records.
        lambda: Lambda,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Bandwidth {
    /// A declared bandwidth, in x's unit.
    Value {
        /// The bandwidth, positive and finite, in x's unit.
        h: f64,
    },
    /// Silverman's rule of thumb on the stratum's x values: `0.9 min(sd, IQR / 1.34) n^(-1/5)`.
    Silverman,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Lambda {
    /// One declared smoothing parameter for every percentile.
    Value {
        /// The smoothing parameter, finite and nonnegative, used for every percentile and every
        /// replicate.
        lambda: f64,
    },
    /// Per percentile, the candidate with the least AIC on the observed records (quantreg's
    /// `AIC.rqss`: `-2 n (ln(tau (1 - tau)) - 1 - ln(mean check loss)) + 2 edf`, `edf` the
    /// records the fit interpolates).
    Aic {
        /// The candidate values, one or more, finite and nonnegative; a tie goes to the first
        /// listed, and a candidate whose fit interpolates every record has no AIC.
        candidates: Vec<f64>,
    },
}

/// What a binless stratum was smoothed with.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Smoothing {
    /// `kernel_quantile` or `additive_quantile_regression`.
    pub method: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bandwidth: Option<f64>,
    /// Per percentile, the smoothing parameter used and every candidate's criterion.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub lambdas: Vec<QuantileLambda>,
    /// The smoothing parameter of the population predictions' median (prediction correction).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prediction_lambda: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct QuantileLambda {
    pub probability: f64,
    pub lambda: f64,
    /// Each candidate and its AIC on the observed records; none where it is undefined (a fit
    /// with no check loss left).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub criterion: Vec<LambdaScore>,
    /// The minimized objective of the observed records' fit (additive quantile regression).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observed_objective: Option<f64>,
    /// Each replicate's, in replicate order; none where it had too few records. A quantile
    /// regression's minimizer need not be unique, its minimum is.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub replicate_objectives: Vec<Option<f64>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct LambdaScore {
    pub lambda: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub aic: Option<f64>,
}

/// A stratification by a subject's baseline covariate: its declared level, or for a numeric
/// covariate the interval between declared breaks it falls in.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Stratify {
    /// The baseline covariate a subject's stratum is read from: its level, or with `breaks` the
    /// interval its value falls in.
    pub covariate: String,
    /// For a numeric covariate: ascending breaks; strata are `< b1`, `[b1, b2)`, ..., `>= bk`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub breaks: Option<Vec<f64>>,
    /// For a categorical covariate: its levels in the order the strata are reported (issue
    /// #380). A subject at a level not listed is refused by name. Absent: the order the levels
    /// are first met in the records.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub levels: Option<Vec<String>>,
    /// What a subject with no baseline value of the covariate is (issue #380): refused, or a
    /// stratum of its own, named as missing and reported last. Nothing is imputed.
    #[serde(default, skip_serializing_if = "MissingStratum::is_refuse")]
    pub missing: MissingStratum,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum MissingStratum {
    #[default]
    Refuse,
    Stratum,
}

impl MissingStratum {
    fn is_refuse(&self) -> bool {
        *self == Self::Refuse
    }
}

impl Stratify {
    /// The stratum of a subject at `level`.
    pub fn level_name(&self, level: &str) -> String {
        format!("{} = {level}", self.covariate)
    }

    /// The stratum of the subjects with no baseline value.
    pub fn missing_name(&self) -> String {
        format!("{} missing", self.covariate)
    }

    /// The stratum between breaks `index - 1` and `index` (`0`: below the first; the number of
    /// breaks: at or above the last).
    pub fn interval_name(&self, breaks: &[f64], index: usize) -> String {
        match index {
            0 => format!("{} < {}", self.covariate, breaks[0]),
            i if i == breaks.len() => format!("{} >= {}", self.covariate, breaks[i - 1]),
            i => format!("{} in [{}, {})", self.covariate, breaks[i - 1], breaks[i]),
        }
    }

    /// The strata this declaration orders, in its order: the intervals from the lowest, or the
    /// declared levels; the missing stratum is always last.
    fn declared_order(&self) -> Vec<String> {
        match (&self.breaks, &self.levels) {
            (Some(breaks), _) if !breaks.is_empty() => (0..=breaks.len())
                .map(|i| self.interval_name(breaks, i))
                .collect(),
            (_, Some(levels)) => levels.iter().map(|l| self.level_name(l)).collect(),
            _ => Vec::new(),
        }
    }
}

impl Stratify {
    /// What is wrong with the declaration itself, beyond its breaks' order.
    pub fn problems(&self) -> Vec<String> {
        let mut out = Vec::new();
        if self.breaks.is_some() && self.levels.is_some() {
            out.push(
                "stratify: breaks (a numeric covariate) or levels (a categorical one), not both"
                    .into(),
            );
        }
        if let Some(levels) = &self.levels {
            if levels.is_empty() {
                out.push("stratify.levels: at least one level".into());
            }
            if (1..levels.len()).any(|i| levels[..i].contains(&levels[i])) {
                out.push("stratify.levels: each level once".into());
            }
        }
        out
    }
}

/// The strata met in the records, in the order they are reported: the declaration's order
/// (intervals ascending, declared levels as listed), then any other in the order met, then the
/// missing stratum.
pub fn order_strata(stratify: Option<&Stratify>, met: Vec<String>) -> Vec<String> {
    let Some(stratify) = stratify else {
        return met;
    };
    let declared = stratify.declared_order();
    let missing = stratify.missing_name();
    let rank = |name: &String| -> (usize, usize) {
        if *name == missing {
            return (2, 0);
        }
        match declared.iter().position(|d| d == name) {
            Some(i) => (0, i),
            None => (1, 0),
        }
    };
    let mut ordered = met;
    // Stable: strata of one rank keep the order they were met in.
    ordered.sort_by_key(rank);
    ordered
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Correction {
    /// An ordinary VPC.
    None,
    /// Prediction correction (Bergstrand et al. 2011) with the variable's lower bound.
    Prediction {
        /// The variable's lower bound `lb`, finite; a record with `PRED - lb <= 0` has no valid
        /// correction and is excluded by name from both sides.
        lower_bound: f64,
    },
    /// Reference correction (Ibrahim, Jonsson & Bergstrand: PAGE 32 (2024) Abstr 11053, whose
    /// equation numbers are used here; AAPS J 2025 numbers them the other way) against a
    /// record-matched reference dataset, with or without the variability correction.
    Reference {
        /// What the reference dataset fixes (the reference covariates, dose and time), as the
        /// figure states it.
        reference_description: String,
        /// Whether eq. 1 also rescales each record's log-scale spread to the reference
        /// simulations' (`--reference-simulation` then required); `false` is eq. 2 alone.
        variability: bool,
    },
}

impl Correction {
    pub fn name(&self) -> &'static str {
        match self {
            Self::None => "vpc",
            Self::Prediction { .. } => "pcvpc",
            Self::Reference { .. } => "rcvpc",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum FailurePolicy {
    /// A failed replicate's absent values stay in the denominator, counted; its statistics are
    /// formed from the values it has.
    KeepInDenominator,
    /// Any absent simulated value refuses the check.
    Refuse,
}

/// `mantra.vpc-request/v1alpha1`: the definition of a VPC, apart from the model, the data and
/// the renderer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(title = "mantra VPC request")]
pub struct VpcRequest {
    /// Always `mantra.vpc-request/v1alpha1`.
    pub schema_version: String,
    /// The endpoint checked; required where the model has more than one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub endpoint: Option<String>,
    /// The x axis: `time`, or `time_after_dose` (a record with no dose at or before it is
    /// excluded by name).
    pub x: XVariable,
    pub binning: Binning,
    /// The percentiles compared, in (0, 1) (`[0.05, 0.5, 0.95]`).
    pub quantiles: Vec<f64>,
    /// The sample quantile definition, used for every quantile the check forms.
    pub quantile_type: QuantileType,
    /// The level of the interval of each simulated percentile across replicates (`0.9`).
    pub interval: f64,
    /// Strata by a subject's baseline covariate, reported in the declaration's order; absent,
    /// every record is in one stratum.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stratify: Option<Stratify>,
    /// The records compared (`docs/vpc.md`, "Selecting records"): a time window, dose numbers
    /// and baseline covariate levels, applied alike to the observed and the simulated side.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub select: Option<crate::selection::RecordSelection>,
    /// `none`, prediction correction or reference correction. A correction reads population
    /// predictions (PRED): the prediction with every subject-level random effect at zero, unless
    /// `reference_prediction` declares another.
    pub correction: Correction,
    /// The population prediction a corrected check reads, declared where the plan gives PRED more
    /// than one meaning (issue #405; `docs/vpc.md`, "Reference predictions"): occasion, group,
    /// mixture, model-event and hidden-Markov plans. Absent, PRED is the prediction with every
    /// subject-level random effect at zero, defined on a single-level plan with none of those.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference_prediction: Option<ReferencePrediction>,
    /// A limit simulated values below are censored at; the observed side uses each record's own
    /// state and limit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub simulated_lloq: Option<f64>,
    /// Fewer records in a bin leave its quantiles undefined.
    pub minimum_records: usize,
    /// What the simulations assume of dosing, sampling and dropout, printed on the figure
    /// (Hughes, Bergstrand & Keizer 2026: an adaptive design can make a correct model look wrong).
    pub design_assumptions: String,
    /// What an absent simulated value does: `keep_in_denominator` counts it and forms each
    /// replicate's statistics from the values it has, `refuse` refuses the check.
    pub failure_policy: FailurePolicy,
}

/// A declared population prediction of a corrected check (issue #405).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ReferencePrediction {
    /// Every subject-level random effect at zero: PRED of a single-level plan, declared.
    Typical,
    /// Every random effect at zero at every level (subject, occasion, period, group), the doses
    /// as recorded: the plan's own simulation with no effect and no residual drawn.
    AllEffectsZero,
    /// [`Self::AllEffectsZero`] on a plan with model-triggered events: the doses its rules
    /// generate on the typical trajectory, which are not the doses of any observed subject.
    TypicalWithModelEvents,
    /// A population mixture's class `class`, every random effect at zero.
    MixtureClass {
        /// The class, by its declared id.
        class: String,
    },
    /// Each class's prediction at zero random effects, weighted by the class weights.
    MixtureExpected,
    /// A hidden-Markov endpoint's mean emission in state `state`, every random effect at zero.
    HiddenState {
        /// The state, by its declared id.
        state: String,
    },
    /// A hidden-Markov endpoint's mean emission averaged over the chain's state probabilities at
    /// the visit with no record read (its initial distribution carried forward by its
    /// transitions), every random effect at zero.
    ChainMarginal,
}

impl ReferencePrediction {
    pub fn description(&self) -> String {
        match self {
            Self::Typical => "every subject-level random effect at zero".into(),
            Self::AllEffectsZero => {
                "every random effect at zero at every level, the doses as recorded".into()
            }
            Self::TypicalWithModelEvents => {
                "every random effect at zero, with the doses the model's rules generate on that \
                 typical trajectory"
                    .into()
            }
            Self::MixtureClass { class } => {
                format!("mixture class `{class}`, every random effect at zero")
            }
            Self::MixtureExpected => {
                "each mixture class's prediction at zero random effects, weighted by the class \
                 weights"
                    .into()
            }
            Self::HiddenState { state } => {
                format!("the mean emission in state `{state}`, every random effect at zero")
            }
            Self::ChainMarginal => {
                "the mean emission over the chain's state probabilities with no record read, \
                 every random effect at zero"
                    .into()
            }
        }
    }

    /// Whether the reference reads a hidden-Markov chain.
    pub fn reads_chain(&self) -> bool {
        matches!(self, Self::HiddenState { .. } | Self::ChainMarginal)
    }
}

impl VpcRequest {
    pub fn problems(&self) -> Vec<String> {
        let mut out = Vec::new();
        if self.reference_prediction.is_some() && self.correction == Correction::None {
            out.push(
                "reference_prediction: an uncorrected check reads no population prediction; \
                 declare a correction or leave it out"
                    .into(),
            );
        }
        if self.schema_version != VPC_REQUEST_SCHEMA {
            out.push(format!(
                "schema_version: expected {VPC_REQUEST_SCHEMA}, found {}",
                self.schema_version
            ));
        }
        if self.quantiles.is_empty() || self.quantiles.iter().any(|p| !(*p > 0.0 && *p < 1.0)) {
            out.push("quantiles: one or more probabilities in (0, 1)".into());
        }
        if !(self.interval > 0.0 && self.interval < 1.0) {
            out.push(format!("interval: {} is not in (0, 1)", self.interval));
        }
        if self.design_assumptions.trim().is_empty() {
            out.push("design_assumptions: say what the simulations assume of dosing, sampling and dropout".into());
        }
        // As the categorical request holds it: a bin of no record has no percentile (issue #324).
        if self.minimum_records == 0 {
            out.push("minimum_records: at least one".into());
        }
        match &self.binning {
            Binning::Edges { edges, .. } => {
                if edges.len() < 2
                    || edges
                        .windows(2)
                        .any(|w| w[1].partial_cmp(&w[0]) != Some(std::cmp::Ordering::Greater))
                {
                    out.push("binning.edges: at least two strictly increasing edges".into());
                }
            }
            Binning::EqualCount { bins } if *bins == 0 => {
                out.push("binning.bins: at least one bin".into())
            }
            Binning::Binless {
                method,
                grid_points,
            } => {
                if *grid_points < 2 {
                    out.push("binning.grid_points: at least two".into());
                }
                match method {
                    BinlessMethod::KernelQuantile {
                        bandwidth: Bandwidth::Value { h },
                    } if !(h.is_finite() && *h > 0.0) => {
                        out.push(format!("binning.method.bandwidth.h: {h} is not positive"))
                    }
                    BinlessMethod::AdditiveQuantileRegression {
                        lambda: Lambda::Value { lambda },
                    } if !(lambda.is_finite() && *lambda >= 0.0) => out.push(format!(
                        "binning.method.lambda: {lambda} is not nonnegative"
                    )),
                    BinlessMethod::AdditiveQuantileRegression {
                        lambda: Lambda::Aic { candidates },
                    } if candidates.is_empty()
                        || candidates.iter().any(|l| !(l.is_finite() && *l >= 0.0)) =>
                    {
                        out.push(
                            "binning.method.lambda.candidates: one or more nonnegative values"
                                .into(),
                        )
                    }
                    _ => {}
                }
            }
            _ => {}
        }
        if let Correction::Prediction { lower_bound } = &self.correction {
            if !lower_bound.is_finite() {
                out.push("correction.lower_bound: a finite bound".into());
            }
        }
        if let Some(Stratify {
            breaks: Some(b), ..
        }) = &self.stratify
        {
            if b.windows(2)
                .any(|w| w[1].partial_cmp(&w[0]) != Some(std::cmp::Ordering::Greater))
            {
                out.push("stratify.breaks: strictly increasing".into());
            }
        }
        if let Some(stratify) = &self.stratify {
            out.extend(stratify.problems());
        }
        if let Some(select) = &self.select {
            out.extend(select.problems("select"));
        }
        out
    }
}

/// An observed percentile of a bin, or why it has none.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ObservedQuantile {
    pub probability: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub undefined: Option<String>,
}

/// A simulated percentile of a bin across replicates: the median of the replicates' values and
/// the declared interval of them, over the replicates where it is defined.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SimulatedQuantile {
    pub probability: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub median: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lower: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub upper: Option<f64>,
    /// Replicates whose value is defined (not below a limit, not empty).
    pub defined_replicates: usize,
}

/// The fraction of a bin's records below the limit: observed, and the replicates' median and
/// interval.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CensoredFraction {
    pub observed: f64,
    pub simulated_median: f64,
    pub simulated_lower: f64,
    pub simulated_upper: f64,
}

/// The fraction of a bin's records at one point mass of a `mixed_likelihood` with a continuous
/// component (issue #405), on the original scale: observed, and the replicates' median and
/// interval. A continuous component puts no mass at a point, so a value at the atom is the atom's.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AtomFraction {
    /// The point mass's value.
    pub atom: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observed: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub simulated_median: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub simulated_lower: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub simulated_upper: Option<f64>,
}

/// Each atom's fraction among `kept`'s values on the original scale, weighted by `weights` where
/// given (a kernel grid point), observed and in each replicate, then across replicates. A value
/// absent, unfollowed or undefined is out of its replicate's denominator; a censored one is in it
/// (it is not at the atom).
pub(crate) fn atom_fractions(
    atoms: &[f64],
    kept: &[&CheckRecord],
    simulated: &BTreeMap<RecordKey, Vec<SimulatedValue>>,
    replicates: usize,
    weights: Option<&[f64]>,
    kind: QuantileType,
    interval: f64,
) -> Vec<AtomFraction> {
    let lower_p = (1.0 - interval) / 2.0;
    let w = |i: usize| weights.map_or(1.0, |w| w[i]);
    atoms
        .iter()
        .map(|&atom| {
            let (mut at, mut all) = (0.0, 0.0);
            for (i, r) in kept.iter().enumerate() {
                all += w(i);
                if r.state == PredictionRecordState::Observed && r.value == Some(atom) {
                    at += w(i);
                }
            }
            let observed = (all > 0.0).then(|| at / all);
            let rows: Vec<&Vec<SimulatedValue>> =
                kept.iter().map(|r| &simulated[&r.key()]).collect();
            let mut fractions = Vec::new();
            for k in 0..replicates {
                let (mut at, mut all) = (0.0, 0.0);
                for (i, row) in rows.iter().enumerate() {
                    match row[k] {
                        SimulatedValue::Value(y) => {
                            all += w(i);
                            if y == atom {
                                at += w(i);
                            }
                        }
                        SimulatedValue::Censored
                        | SimulatedValue::CensoredAbove
                        | SimulatedValue::CensoredAt(_) => all += w(i),
                        SimulatedValue::Absent
                        | SimulatedValue::Unfollowed
                        | SimulatedValue::Undefined => {}
                    }
                }
                if all > 0.0 {
                    fractions.push(at / all);
                }
            }
            let f = sorted(fractions);
            AtomFraction {
                atom,
                observed,
                simulated_median: quantile_of(&f, 0.5, kind),
                simulated_lower: quantile_of(&f, lower_p, kind),
                simulated_upper: quantile_of(&f, 1.0 - lower_p, kind),
            }
        })
        .collect()
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct VpcBin {
    pub lower: f64,
    pub upper: f64,
    /// The median x of the bin's records: where its statistics are drawn.
    pub x: f64,
    /// The records in the bin; at a binless grid point, the stratum's.
    pub records: usize,
    /// At a kernel-quantile grid point: Kish's effective number of records, `(sum w)^2 / sum w^2`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effective_records: Option<f64>,
    /// Observed records censored on either side (below a limit or above one); the censored
    /// fraction counts only those below.
    pub observed_censored: usize,
    pub observed: Vec<ObservedQuantile>,
    pub simulated: Vec<SimulatedQuantile>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub censored_fraction: Option<CensoredFraction>,
    /// Each point mass's fraction, where the endpoint is a mixture with a continuous component.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub atom_fractions: Vec<AtomFraction>,
    /// Simulated values the bin's records should have had over every replicate.
    pub simulated_expected: usize,
    /// Of those, absent (a failed subject simulation, no value drawn).
    pub simulated_absent: usize,
    pub replicates_with_absent_values: usize,
    /// Simulated values after their subject's follow-up ended (a terminal event of a
    /// derived-metric check): not compared, and not failures.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub simulated_unfollowed: usize,
    /// Derived series values a replicate has no known value of (a censored visit or reference
    /// of a derived-metric check's series view): not compared, and not failures.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub simulated_undefined: usize,
}

/// A compared record on the check's scale: its x, its (corrected) value or none where it is
/// censored, and the record it is.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct VpcPoint {
    pub subject: String,
    pub source_row: usize,
    pub x: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<f64>,
    pub censored: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct VpcStratum {
    pub name: String,
    /// The bins, or a binless check's grid points (each a bin of zero width at its x).
    pub bins: Vec<VpcBin>,
    /// The compared records, on the check's scale.
    pub points: Vec<VpcPoint>,
    /// Simulated values of the stratum's records that are absent, over every replicate.
    pub simulated_absent: usize,
    /// Simulated values after their subject's follow-up ended, over every replicate.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub simulated_unfollowed: usize,
    /// Derived series values with no known value, over every replicate.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub simulated_undefined: usize,
    /// A binless stratum's smoothing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub smoothing: Option<Smoothing>,
}

/// A record left out of the check, and why.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ExcludedRecord {
    pub subject: String,
    pub source_row: usize,
    pub reason: String,
}

/// `mantra.vpc-summary/v1alpha1`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(title = "mantra VPC summary")]
pub struct VpcSummary {
    pub schema_version: String,
    /// `vpc`, `pcvpc` or `rcvpc`: a corrected check is never named an ordinary one.
    pub kind: String,
    pub request: VpcRequest,
    /// `sha256:<hex>` of the request's canonical JSON.
    pub request_digest: String,
    pub endpoint: String,
    /// The events' time unit, where they declare one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub time_unit: Option<String>,
    pub replicates: usize,
    pub strata: Vec<VpcStratum>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub excluded: Vec<ExcludedRecord>,
    /// Records of other states (missing, excluded, aggregate) in the endpoint, not compared.
    pub other_states: BTreeMap<String, usize>,
    /// What the declared selection kept and left out, by reason.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selection: Option<crate::selection::SelectionRecord>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub notes: Vec<String>,
    /// Model, events, simulation and reference identities, filled by the caller.
    #[serde(default)]
    pub sources: BTreeMap<String, String>,
    /// A FREM model's experiment and, in the joint experiment, its drawn covariates checked as
    /// their own variables (issue #405).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frem: Option<crate::frem::FremCheck>,
}

/// The inputs of the computation, resolved from artifacts: the records of the endpoint, their x,
/// their strata, their simulated values, and the reference predictions where the check is
/// reference-corrected.
pub struct VpcInputs<'a> {
    pub records: &'a [CheckRecord],
    pub x: &'a BTreeMap<RecordKey, f64>,
    pub strata: &'a BTreeMap<RecordKey, String>,
    pub simulated: &'a BTreeMap<RecordKey, Vec<SimulatedValue>>,
    pub replicates: usize,
    /// `PRED_ref` per record (reference correction).
    pub reference_pred: Option<&'a BTreeMap<RecordKey, f64>>,
    /// The reference dataset's simulated values per record (the variability correction).
    pub reference_simulated: Option<&'a BTreeMap<RecordKey, Vec<SimulatedValue>>>,
    /// The point masses of a `mixed_likelihood` with a continuous component, whose fractions each
    /// bin reports (issue #405); empty for any other endpoint.
    pub atoms: &'a [f64],
}

fn is_zero(n: &usize) -> bool {
    *n == 0
}

pub(crate) fn sorted(mut values: Vec<f64>) -> Vec<f64> {
    values.sort_by(|a, b| a.partial_cmp(b).expect("no NaN in a check's values"));
    values
}

pub(crate) fn quantile_of(sorted_values: &[f64], p: f64, kind: QuantileType) -> Option<f64> {
    quantile_sorted(sorted_values, p, kind).filter(|v| v.is_finite())
}

/// The bin edges of one stratum's x values.
pub(crate) fn edges_of(
    binning: &Binning,
    xs: &[f64],
    kind: QuantileType,
) -> Result<(Vec<f64>, Closed, bool), String> {
    let xs = sorted(xs.to_vec());
    match binning {
        Binning::Edges { edges, closed } => Ok((edges.clone(), *closed, false)),
        Binning::EqualCount { bins } => {
            if xs.is_empty() {
                return Ok((vec![], Closed::Left, false));
            }
            let mut edges: Vec<f64> = (0..=*bins)
                .map(|i| quantile_sorted(&xs, i as f64 / *bins as f64, kind).expect("non-empty"))
                .collect();
            edges.dedup();
            if edges.len() == 1 {
                edges.push(edges[0]);
            }
            Ok((edges, Closed::Left, false))
        }
        Binning::DistinctX { maximum } => {
            let mut distinct = xs.clone();
            distinct.dedup();
            if distinct.len() > *maximum {
                return Err(format!(
                    "{} distinct x values exceed the declared maximum of {maximum} bins: declare edges or equal-count bins",
                    distinct.len()
                ));
            }
            Ok((distinct, Closed::Left, true))
        }
        Binning::Binless { .. } => unreachable!("a binless check has no edges"),
    }
}

/// The bin index of `x`, or `None` outside the edges.
pub(crate) fn bin_of(x: f64, edges: &[f64], closed: Closed, distinct: bool) -> Option<usize> {
    if distinct {
        return edges.iter().position(|e| *e == x);
    }
    let n = edges.len().checked_sub(1)?;
    if n == 0 || x < edges[0] || x > edges[n] {
        return None;
    }
    Some(match closed {
        Closed::Left => {
            if x == edges[n] {
                n - 1
            } else {
                edges.partition_point(|e| *e <= x) - 1
            }
        }
        Closed::Right => {
            if x == edges[0] {
                0
            } else {
                edges.partition_point(|e| *e < x) - 1
            }
        }
    })
}

/// A record's value on the check's scale: corrected where the check corrects. `None` where the
/// correction has no valid denominator.
struct Corrector<'a> {
    correction: &'a Correction,
    pred_bin: f64,
}

impl Corrector<'_> {
    /// `pred` is `None` only where no correction reads it (`with_population_predictions` fills it
    /// for a corrected check).
    fn apply(&self, y: f64, pred: Option<f64>, pred_ref: Option<f64>) -> Option<f64> {
        match self.correction {
            Correction::None => Some(y),
            Correction::Prediction { lower_bound } => {
                let d = pred? - lower_bound;
                (d.is_finite() && d > 0.0)
                    .then(|| lower_bound + (y - lower_bound) * (self.pred_bin - lower_bound) / d)
            }
            Correction::Reference { .. } => {
                let (pred, r) = (pred?, pred_ref?);
                (pred.is_finite() && pred > 0.0 && r.is_finite()).then(|| y * r / pred)
            }
        }
    }
}

/// A record's PRED as an exclusion reason writes it.
pub(crate) fn pred_text(pred: Option<f64>) -> String {
    pred.map_or_else(|| "not formed".to_string(), |p| p.to_string())
}

pub(crate) fn ln_sd(values: &[f64]) -> Option<f64> {
    let logs: Vec<f64> = values
        .iter()
        .filter(|v| **v > 0.0)
        .map(|v| mantra_types::math::ln(*v))
        .collect();
    if logs.len() < 2 {
        return None;
    }
    let mean = logs.iter().sum::<f64>() / logs.len() as f64;
    Some((logs.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (logs.len() - 1) as f64).sqrt())
}

/// The variability correction (reference correction only): per record, `PRED_ref` and the ratio
/// of the log-scale SDs of the reference dataset's simulated values and of the corrected analysis
/// simulations, over the replicates whose value is not censored by either limit. A record with
/// fewer than two such values on a side has none. `correct` is the reference correction of a value.
pub(crate) fn variability_ratios(
    request: &VpcRequest,
    records: &[&CheckRecord],
    inputs: &VpcInputs,
    correct: impl Fn(f64, &CheckRecord, f64) -> Option<f64>,
) -> BTreeMap<RecordKey, (f64, f64)> {
    let below = |x: f64| request.simulated_lloq.is_some_and(|l| x < l);
    let uncensored = |values: &[SimulatedValue]| -> Vec<f64> {
        values
            .iter()
            .filter_map(|s| match s {
                SimulatedValue::Value(x) if !below(*x) => Some(*x),
                _ => None,
            })
            .collect()
    };
    records
        .iter()
        .filter_map(|r| {
            let pred_ref = inputs.reference_pred?.get(&r.key()).copied()?;
            let reference = uncensored(inputs.reference_simulated?.get(&r.key())?.as_slice());
            let analysis: Vec<f64> = uncensored(&inputs.simulated[&r.key()])
                .into_iter()
                .filter_map(|x| correct(x, r, pred_ref))
                .collect();
            match (ln_sd(&reference), ln_sd(&analysis)) {
                (Some(a), Some(b)) if b > 0.0 && pred_ref > 0.0 => {
                    Some((r.key(), (pred_ref, a / b)))
                }
                _ => None,
            }
        })
        .collect()
}

/// `corrected` scaled about `ln PRED_ref` by its record's variability ratio, where it has one.
pub(crate) fn apply_variability(
    ratios: &BTreeMap<RecordKey, (f64, f64)>,
    r: &CheckRecord,
    corrected: f64,
) -> f64 {
    match ratios.get(&r.key()) {
        Some((pred_ref, ratio)) if corrected > 0.0 => {
            let ln_ref = mantra_types::math::ln(*pred_ref);
            mantra_types::math::exp(ln_ref + (mantra_types::math::ln(corrected) - ln_ref) * ratio)
        }
        _ => corrected,
    }
}

/// The VPC summary of `inputs` under `request`.
pub fn summarize(
    request: &VpcRequest,
    endpoint: &str,
    inputs: &VpcInputs,
) -> Result<VpcSummary, String> {
    let problems = request.problems();
    if !problems.is_empty() {
        return Err(format!(
            "the VPC request is invalid: {}",
            problems.join("; ")
        ));
    }
    let kind = request.quantile_type;
    let mut excluded = Vec::new();
    let mut other_states: BTreeMap<String, usize> = BTreeMap::new();
    let mut notes = Vec::new();
    // The compared records: observations and censored records of the endpoint with an x.
    let mut compared: Vec<&CheckRecord> = Vec::new();
    for r in inputs.records.iter().filter(|r| r.endpoint == endpoint) {
        match r.state {
            PredictionRecordState::Observed | PredictionRecordState::Censored => {}
            other => {
                *other_states
                    .entry(format!("{other:?}").to_lowercase())
                    .or_default() += 1;
                continue;
            }
        }
        if !inputs.x.contains_key(&r.key()) {
            excluded.push(ExcludedRecord {
                subject: r.subject.clone(),
                source_row: r.source_row,
                reason: "no dose at or before the record (time after dose)".into(),
            });
            continue;
        }
        compared.push(r);
    }
    if compared.is_empty() {
        return Err(format!(
            "the endpoint `{endpoint}` has no observed or censored record to check"
        ));
    }
    let censored_below = compared
        .iter()
        .filter(|r| r.state == PredictionRecordState::Censored && r.lloq.is_some())
        .count();
    if censored_below > 0 && request.simulated_lloq.is_none() {
        return Err(format!(
            "{censored_below} observed records are censored below a limit: declare `simulated_lloq`, \
             the limit the simulated values are censored at, so both sides are censored alike"
        ));
    }
    if request.failure_policy == FailurePolicy::Refuse {
        let absent: usize = compared
            .iter()
            .map(|r| {
                inputs.simulated[&r.key()]
                    .iter()
                    .filter(|v| **v == SimulatedValue::Absent)
                    .count()
            })
            .sum();
        if absent > 0 {
            return Err(format!(
                "{absent} simulated values are absent and the failure policy refuses the check"
            ));
        }
    }
    let reference_variability = matches!(
        request.correction,
        Correction::Reference {
            variability: true,
            ..
        }
    );
    if matches!(request.correction, Correction::Reference { .. }) && inputs.reference_pred.is_none()
    {
        return Err(
            "a reference-corrected VPC needs the reference dataset's population predictions".into(),
        );
    }
    if reference_variability && inputs.reference_simulated.is_none() {
        return Err(
            "the reference variability correction needs simulations of the reference dataset"
                .into(),
        );
    }
    let mut strata_names: Vec<String> = Vec::new();
    for r in &compared {
        let s = inputs
            .strata
            .get(&r.key())
            .cloned()
            .unwrap_or_else(|| "all".into());
        if !strata_names.contains(&s) {
            strata_names.push(s);
        }
    }
    let strata_names = order_strata(request.stratify.as_ref(), strata_names);
    let mut without_variability = 0usize;
    let lower_p = (1.0 - request.interval) / 2.0;
    let upper_p = 1.0 - lower_p;
    let mut strata = Vec::new();
    for name in &strata_names {
        let in_stratum: Vec<&CheckRecord> = compared
            .iter()
            .copied()
            .filter(|r| {
                inputs
                    .strata
                    .get(&r.key())
                    .map(String::as_str)
                    .unwrap_or("all")
                    == name
            })
            .collect();
        if let Binning::Binless {
            method,
            grid_points,
        } = &request.binning
        {
            let out = crate::binless::stratum(
                request,
                method,
                *grid_points,
                &in_stratum,
                inputs,
                &mut excluded,
            )?;
            without_variability += out.without_variability;
            strata.push(VpcStratum {
                name: name.clone(),
                bins: out.bins,
                points: out.points,
                simulated_absent: out.simulated_absent,
                simulated_unfollowed: out.simulated_unfollowed,
                simulated_undefined: out.simulated_undefined,
                smoothing: Some(out.smoothing),
            });
            continue;
        }
        let xs: Vec<f64> = in_stratum.iter().map(|r| inputs.x[&r.key()]).collect();
        let (edges, closed, distinct) = edges_of(&request.binning, &xs, kind)?;
        let bin_count = if distinct {
            edges.len()
        } else {
            edges.len().saturating_sub(1)
        };
        let mut members: Vec<Vec<&CheckRecord>> = vec![Vec::new(); bin_count];
        for r in &in_stratum {
            match bin_of(inputs.x[&r.key()], &edges, closed, distinct) {
                Some(b) => members[b].push(r),
                None => excluded.push(ExcludedRecord {
                    subject: r.subject.clone(),
                    source_row: r.source_row,
                    reason: "outside the declared bin edges".into(),
                }),
            }
        }
        let mut bins = Vec::new();
        let mut points = Vec::new();
        for (b, records) in members.iter().enumerate() {
            let (lower, upper) = if distinct {
                (edges[b], edges[b])
            } else {
                (edges[b], edges[b + 1])
            };
            let bin_x = quantile_of(
                &sorted(records.iter().map(|r| inputs.x[&r.key()]).collect()),
                0.5,
                kind,
            )
            .unwrap_or(0.5 * (lower + upper));
            let pred_bin = quantile_of(
                &sorted(
                    records
                        .iter()
                        .filter_map(|r| r.pred)
                        .filter(|p| p.is_finite())
                        .collect(),
                ),
                0.5,
                kind,
            )
            .unwrap_or(f64::NAN);
            let corrector = Corrector {
                correction: &request.correction,
                pred_bin,
            };
            // The records with a valid correction; the rest excluded by name from both sides.
            let mut kept: Vec<&CheckRecord> = Vec::new();
            for r in records {
                let pred_ref = inputs.reference_pred.and_then(|m| m.get(&r.key()).copied());
                if corrector.apply(1.0, r.pred, pred_ref).is_none() {
                    excluded.push(ExcludedRecord {
                        subject: r.subject.clone(),
                        source_row: r.source_row,
                        reason: format!(
                            "no valid {} correction (PRED {}{})",
                            request.correction.name(),
                            pred_text(r.pred),
                            pred_ref
                                .map(|p| format!(", PRED_ref {p}"))
                                .unwrap_or_default()
                        ),
                    });
                    continue;
                }
                kept.push(r);
            }
            let ratios = if reference_variability {
                variability_ratios(request, &kept, inputs, |x, r, pred_ref| {
                    corrector.apply(x, r.pred, Some(pred_ref))
                })
            } else {
                BTreeMap::new()
            };
            if reference_variability {
                without_variability += kept.len() - ratios.len();
            }
            let variability =
                |r: &CheckRecord, corrected: f64| apply_variability(&ratios, r, corrected);
            // Observed.
            let mut observed_values = Vec::new();
            let mut censored = 0usize;
            // Only a record censored below its limit counts toward the censored fraction, as on
            // the simulated side (issue #442); one censored above sits at +inf and is counted in
            // `observed_censored` only.
            let mut below_limit = 0usize;
            for r in &kept {
                let pred_ref = inputs.reference_pred.and_then(|m| m.get(&r.key()).copied());
                match (r.state, r.value) {
                    (PredictionRecordState::Observed, Some(y)) => {
                        let c = variability(
                            r,
                            corrector.apply(y, r.pred, pred_ref).expect("checked above"),
                        );
                        observed_values.push(c);
                        points.push(VpcPoint {
                            subject: r.subject.clone(),
                            source_row: r.source_row,
                            x: inputs.x[&r.key()],
                            value: Some(c),
                            censored: false,
                        });
                    }
                    _ => {
                        censored += 1;
                        points.push(VpcPoint {
                            subject: r.subject.clone(),
                            source_row: r.source_row,
                            x: inputs.x[&r.key()],
                            value: None,
                            censored: true,
                        });
                        // Right-censored (an upper limit only) is above; anything else below.
                        observed_values.push(if r.lloq.is_none() && r.uloq.is_some() {
                            f64::INFINITY
                        } else {
                            below_limit += 1;
                            f64::NEG_INFINITY
                        });
                    }
                }
            }
            let observed_sorted = sorted(observed_values);
            let observed = request
                .quantiles
                .iter()
                .map(|&p| {
                    if observed_sorted.len() < request.minimum_records {
                        return ObservedQuantile {
                            probability: p,
                            value: None,
                            undefined: Some(format!(
                                "fewer than {} records",
                                request.minimum_records
                            )),
                        };
                    }
                    match quantile_of(&observed_sorted, p, kind) {
                        Some(v) => ObservedQuantile {
                            probability: p,
                            value: Some(v),
                            undefined: None,
                        },
                        None => ObservedQuantile {
                            probability: p,
                            value: None,
                            undefined: Some("falls among censored records".into()),
                        },
                    }
                })
                .collect();
            // Simulated: each replicate's statistics first, then across replicates.
            let mut per_quantile: Vec<Vec<f64>> = vec![Vec::new(); request.quantiles.len()];
            let mut fractions = Vec::new();
            let mut absent_total = 0usize;
            let mut unfollowed = 0usize;
            let mut undefined = 0usize;
            let mut replicates_with_absent = 0usize;
            for k in 0..inputs.replicates {
                let mut values = Vec::new();
                let mut absent = 0usize;
                let mut below = 0usize;
                for r in &kept {
                    let pred_ref = inputs.reference_pred.and_then(|m| m.get(&r.key()).copied());
                    match inputs.simulated[&r.key()][k] {
                        // The declared limit censors a simulated value on the original scale,
                        // before any correction, as the observed record's own limit does.
                        SimulatedValue::Value(y)
                            if request.simulated_lloq.is_some_and(|l| y < l) =>
                        {
                            below += 1;
                            values.push(f64::NEG_INFINITY);
                        }
                        SimulatedValue::Value(y) => {
                            let c = corrector.apply(y, r.pred, pred_ref).expect("checked above");
                            values.push(variability(r, c));
                        }
                        SimulatedValue::Censored => {
                            below += 1;
                            values.push(f64::NEG_INFINITY);
                        }
                        SimulatedValue::CensoredAbove | SimulatedValue::CensoredAt(_) => {
                            values.push(f64::INFINITY)
                        }
                        SimulatedValue::Absent => absent += 1,
                        SimulatedValue::Unfollowed => unfollowed += 1,
                        SimulatedValue::Undefined => undefined += 1,
                    }
                }
                absent_total += absent;
                if absent > 0 {
                    replicates_with_absent += 1;
                }
                if !values.is_empty() {
                    fractions.push(below as f64 / values.len() as f64);
                }
                let values = sorted(values);
                if values.len() < request.minimum_records {
                    continue;
                }
                for (i, &p) in request.quantiles.iter().enumerate() {
                    if let Some(v) = quantile_of(&values, p, kind) {
                        per_quantile[i].push(v);
                    }
                }
            }
            let simulated = request
                .quantiles
                .iter()
                .zip(&per_quantile)
                .map(|(&p, values)| {
                    let s = sorted(values.clone());
                    SimulatedQuantile {
                        probability: p,
                        median: quantile_of(&s, 0.5, kind),
                        lower: quantile_of(&s, lower_p, kind),
                        upper: quantile_of(&s, upper_p, kind),
                        defined_replicates: s.len(),
                    }
                })
                .collect();
            let any_censoring = censored > 0 || fractions.iter().any(|f| *f > 0.0);
            let censored_fraction = (any_censoring && !kept.is_empty()).then(|| {
                let f = sorted(fractions.clone());
                CensoredFraction {
                    observed: below_limit as f64 / kept.len() as f64,
                    simulated_median: quantile_of(&f, 0.5, kind).unwrap_or(f64::NAN),
                    simulated_lower: quantile_of(&f, lower_p, kind).unwrap_or(f64::NAN),
                    simulated_upper: quantile_of(&f, upper_p, kind).unwrap_or(f64::NAN),
                }
            });
            bins.push(VpcBin {
                lower,
                upper,
                x: bin_x,
                records: kept.len(),
                effective_records: None,
                observed_censored: censored,
                observed,
                simulated,
                censored_fraction,
                atom_fractions: atom_fractions(
                    inputs.atoms,
                    &kept,
                    inputs.simulated,
                    inputs.replicates,
                    None,
                    kind,
                    request.interval,
                ),
                simulated_expected: kept.len() * inputs.replicates,
                simulated_absent: absent_total,
                replicates_with_absent_values: replicates_with_absent,
                simulated_unfollowed: unfollowed,
                simulated_undefined: undefined,
            });
        }
        strata.push(VpcStratum {
            name: name.clone(),
            simulated_absent: bins.iter().map(|b| b.simulated_absent).sum(),
            simulated_unfollowed: bins.iter().map(|b| b.simulated_unfollowed).sum(),
            simulated_undefined: bins.iter().map(|b| b.simulated_undefined).sum(),
            bins,
            points,
            smoothing: None,
        });
    }
    let unfollowed: usize = strata.iter().map(|s| s.simulated_unfollowed).sum();
    if unfollowed > 0 {
        notes.push(format!(
            "{unfollowed} simulated values come after their subject's follow-up ended (a terminal event) and are not compared"
        ));
    }
    let undefined: usize = strata.iter().map(|s| s.simulated_undefined).sum();
    if undefined > 0 {
        notes.push(format!(
            "{undefined} simulated derived values are not known (a censored visit or reference) and are not compared"
        ));
    }
    let absent: usize = strata.iter().map(|s| s.simulated_absent).sum();
    if absent > 0 {
        notes.push(format!(
            "{absent} simulated values are absent (failed subject simulations); they stay in the denominator and no value is put in their place"
        ));
    }
    if without_variability > 0 {
        notes.push(format!(
            "{without_variability} records have fewer than two positive uncensored simulated values on a side: \
             the variability correction leaves them as the reference correction gives them"
        ));
    }
    if !excluded.is_empty() {
        notes.push(format!(
            "{} records excluded, each named in the summary",
            excluded.len()
        ));
    }
    notes.push(format!(
        "design assumptions: {}",
        request.design_assumptions
    ));
    Ok(VpcSummary {
        schema_version: VPC_SUMMARY_SCHEMA.into(),
        kind: request.correction.name().into(),
        request_digest: digest(request),
        request: request.clone(),
        endpoint: endpoint.into(),
        time_unit: None,
        replicates: inputs.replicates,
        strata,
        excluded,
        other_states,
        selection: None,
        notes,
        sources: BTreeMap::new(),
        frem: None,
    })
}

pub(crate) fn digest<T: Serialize>(value: &T) -> String {
    use sha2::{Digest, Sha256};
    let bytes = serde_json_canonicalizer::to_vec(value).expect("serializes");
    let hex: String = Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    format!("sha256:{hex}")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record(row: usize, time: f64, pred: f64, value: Option<f64>) -> CheckRecord {
        CheckRecord {
            subject: format!("s{row}"),
            source_row: row,
            endpoint: "conc".into(),
            time,
            pred: Some(pred),
            state: if value.is_some() {
                PredictionRecordState::Observed
            } else {
                PredictionRecordState::Censored
            },
            value,
            lloq: value.is_none().then_some(0.1),
            uloq: None,
        }
    }

    fn request(binning: Binning, correction: Correction) -> VpcRequest {
        VpcRequest {
            schema_version: VPC_REQUEST_SCHEMA.into(),
            endpoint: None,
            x: XVariable::Time,
            binning,
            quantiles: vec![0.5],
            quantile_type: QuantileType::Type7,
            interval: 0.5,
            stratify: None,
            select: None,
            correction,
            reference_prediction: None,
            simulated_lloq: None,
            minimum_records: 1,
            design_assumptions: "fixed dosing and sampling as recorded; no dropout".into(),
            failure_policy: FailurePolicy::KeepInDenominator,
        }
    }

    struct Fixture {
        records: Vec<CheckRecord>,
        x: BTreeMap<RecordKey, f64>,
        strata: BTreeMap<RecordKey, String>,
        simulated: BTreeMap<RecordKey, Vec<SimulatedValue>>,
    }

    /// Four records, two at t = 1 and two at t = 2; replicate k simulates each observed value
    /// plus k (so replicate medians are the observed median plus k).
    fn fixture(replicates: usize) -> Fixture {
        let records = vec![
            record(0, 1.0, 2.0, Some(1.0)),
            record(1, 1.0, 4.0, Some(3.0)),
            record(2, 2.0, 1.0, Some(5.0)),
            record(3, 2.0, 1.0, Some(7.0)),
        ];
        let x = records.iter().map(|r| (r.key(), r.time)).collect();
        let simulated = records
            .iter()
            .map(|r| {
                (
                    r.key(),
                    (0..replicates)
                        .map(|k| SimulatedValue::Value(r.value.unwrap() + k as f64))
                        .collect(),
                )
            })
            .collect();
        Fixture {
            records,
            x,
            strata: BTreeMap::new(),
            simulated,
        }
    }

    fn run(f: &Fixture, request: &VpcRequest, replicates: usize) -> Result<VpcSummary, String> {
        summarize(
            request,
            "conc",
            &VpcInputs {
                records: &f.records,
                x: &f.x,
                strata: &f.strata,
                simulated: &f.simulated,
                replicates,
                reference_pred: None,
                reference_simulated: None,
                atoms: &[],
            },
        )
    }

    #[test]
    fn each_replicate_is_summarized_first_then_across_replicates() {
        let f = fixture(5);
        let s = run(
            &f,
            &request(Binning::DistinctX { maximum: 10 }, Correction::None),
            5,
        )
        .unwrap();
        assert_eq!(s.kind, "vpc");
        let bins = &s.strata[0].bins;
        assert_eq!(bins.len(), 2);
        // Bin 1: observed median of {1, 3} is 2; replicate k's median is 2 + k, k = 0..4: the
        // median of {2..6} is 4 and its 25th/75th percentiles (type 7) are 3 and 5.
        assert_eq!(bins[0].observed[0].value, Some(2.0));
        let sim = &bins[0].simulated[0];
        assert_eq!(
            (sim.median, sim.lower, sim.upper),
            (Some(4.0), Some(3.0), Some(5.0))
        );
        assert_eq!(sim.defined_replicates, 5);
        assert_eq!(bins[1].observed[0].value, Some(6.0));
        assert_eq!(bins[0].simulated_expected, 10);
        assert_eq!(bins[0].simulated_absent, 0);
    }

    #[test]
    fn a_quantile_among_censored_records_is_undefined_and_the_fraction_is_counted() {
        let mut f = fixture(3);
        f.records[0] = record(0, 1.0, 2.0, None);
        f.records[1] = record(1, 1.0, 4.0, None);
        let mut r = request(Binning::DistinctX { maximum: 10 }, Correction::None);
        r.simulated_lloq = Some(2.5);
        let s = run(&f, &r, 3).unwrap();
        let bin = &s.strata[0].bins[0];
        assert_eq!(bin.observed[0].value, None);
        assert_eq!(
            bin.observed[0].undefined.as_deref(),
            Some("falls among censored records")
        );
        let fraction = bin.censored_fraction.as_ref().unwrap();
        assert_eq!(fraction.observed, 1.0);
        // Replicate 0 simulates {1, 3}: one below 2.5; replicates 1 and 2 {2, 4} and {3, 5}.
        assert_eq!(
            (
                fraction.simulated_lower,
                fraction.simulated_median,
                fraction.simulated_upper
            ),
            (0.25, 0.5, 0.5)
        );
    }

    #[test]
    fn censored_observations_without_a_declared_simulated_limit_are_refused() {
        let mut f = fixture(3);
        f.records[0] = record(0, 1.0, 2.0, None);
        let error = run(
            &f,
            &request(Binning::DistinctX { maximum: 10 }, Correction::None),
            3,
        )
        .unwrap_err();
        assert!(
            error.contains("1 observed records are censored below a limit"),
            "{error}"
        );
        assert!(error.contains("declare `simulated_lloq`"), "{error}");
    }

    #[test]
    fn prediction_correction_scales_each_value_by_its_bins_median_prediction() {
        let f = fixture(2);
        let s = run(
            &f,
            &request(
                Binning::DistinctX { maximum: 10 },
                Correction::Prediction { lower_bound: 0.0 },
            ),
            2,
        )
        .unwrap();
        assert_eq!(s.kind, "pcvpc");
        // Bin 1: PRED 2 and 4, PRED_bin 3: corrected 1 x 3/2 = 1.5 and 3 x 3/4 = 2.25; median 1.875.
        assert_eq!(s.strata[0].bins[0].observed[0].value, Some(1.875));
        // With a lower bound 0.5: 0.5 + 0.5 x 2.5/1.5 and 0.5 + 2.5 x 2.5/3.5.
        let s = run(
            &f,
            &request(
                Binning::DistinctX { maximum: 10 },
                Correction::Prediction { lower_bound: 0.5 },
            ),
            2,
        )
        .unwrap();
        let want = 0.5 * ((0.5 + 0.5 * 2.5 / 1.5) + (0.5 + 2.5 * 2.5 / 3.5));
        assert!((s.strata[0].bins[0].observed[0].value.unwrap() - want).abs() < 1e-12);
    }

    #[test]
    fn a_record_with_no_valid_correction_is_excluded_by_name_from_both_sides() {
        let mut f = fixture(2);
        f.records[0].pred = Some(0.0);
        let s = run(
            &f,
            &request(
                Binning::DistinctX { maximum: 10 },
                Correction::Prediction { lower_bound: 0.0 },
            ),
            2,
        )
        .unwrap();
        assert_eq!(s.excluded.len(), 1);
        assert!(s.excluded[0]
            .reason
            .starts_with("no valid pcvpc correction"));
        assert_eq!(s.strata[0].bins[0].records, 1);
        assert_eq!(s.strata[0].bins[0].simulated_expected, 2);
    }

    #[test]
    fn absent_values_stay_in_the_denominator_or_refuse_the_check() {
        let mut f = fixture(3);
        let key = f.records[0].key();
        f.simulated.get_mut(&key).unwrap()[1] = SimulatedValue::Absent;
        let s = run(
            &f,
            &request(Binning::DistinctX { maximum: 10 }, Correction::None),
            3,
        )
        .unwrap();
        let bin = &s.strata[0].bins[0];
        assert_eq!(
            (
                bin.simulated_expected,
                bin.simulated_absent,
                bin.replicates_with_absent_values
            ),
            (6, 1, 1)
        );
        assert!(s
            .notes
            .iter()
            .any(|n| n.contains("stay in the denominator")));
        let mut strict = request(Binning::DistinctX { maximum: 10 }, Correction::None);
        strict.failure_policy = FailurePolicy::Refuse;
        assert!(run(&f, &strict, 3)
            .unwrap_err()
            .contains("1 simulated values are absent"));
    }

    #[test]
    fn edges_bin_and_name_what_falls_outside_and_distinct_x_has_a_limit() {
        let f = fixture(2);
        let s = run(
            &f,
            &request(
                Binning::Edges {
                    edges: vec![0.0, 1.5],
                    closed: Closed::Left,
                },
                Correction::None,
            ),
            2,
        )
        .unwrap();
        assert_eq!(s.strata[0].bins.len(), 1);
        assert_eq!(
            s.excluded
                .iter()
                .filter(|e| e.reason == "outside the declared bin edges")
                .count(),
            2
        );
        let s = run(
            &f,
            &request(Binning::EqualCount { bins: 2 }, Correction::None),
            2,
        )
        .unwrap();
        assert_eq!(s.strata[0].bins.iter().map(|b| b.records).sum::<usize>(), 4);
        let error = run(
            &f,
            &request(Binning::DistinctX { maximum: 1 }, Correction::None),
            2,
        )
        .unwrap_err();
        assert!(error.contains("2 distinct x values exceed the declared maximum of 1"));
    }

    #[test]
    fn reference_correction_rescales_by_the_reference_prediction() {
        let f = fixture(2);
        let reference: BTreeMap<RecordKey, f64> =
            f.records.iter().map(|r| (r.key(), 10.0)).collect();
        let r = request(
            Binning::DistinctX { maximum: 10 },
            Correction::Reference {
                reference_description: "70 kg, 100 mg".into(),
                variability: false,
            },
        );
        let s = summarize(
            &r,
            "conc",
            &VpcInputs {
                records: &f.records,
                x: &f.x,
                strata: &f.strata,
                simulated: &f.simulated,
                replicates: 2,
                reference_pred: Some(&reference),
                reference_simulated: None,
                atoms: &[],
            },
        )
        .unwrap();
        assert_eq!(s.kind, "rcvpc");
        // 1 x 10/2 = 5 and 3 x 10/4 = 7.5: median 6.25.
        assert_eq!(s.strata[0].bins[0].observed[0].value, Some(6.25));
        assert!(run(&f, &r, 2)
            .unwrap_err()
            .contains("reference dataset's population predictions"));
    }

    #[test]
    fn a_request_says_what_is_wrong_with_it() {
        let mut r = request(Binning::EqualCount { bins: 0 }, Correction::None);
        r.quantiles = vec![1.5];
        r.design_assumptions = " ".into();
        let problems = r.problems();
        assert_eq!(problems.len(), 3, "{problems:?}");
    }
}
