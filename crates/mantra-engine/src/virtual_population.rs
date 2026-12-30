//! The events of a virtual population from a declared request (issue #470,
//! `docs/virtual-population-events.md`): arms of subjects with their dosing and sampling, and a
//! time-invariant covariate vector per subject. The result is an ordinary event document, read by
//! every command that reads one; the report beside it says what was drawn.
//!
//! Every draw is made on a stream of its own, keyed by the seed, the subject and the covariate, so
//! a subject's values depend on no other subject, on no other covariate outside its correlation
//! block, and on no thread count. Nothing is defaulted: a request that leaves a question open (a
//! sample at a dose's time, a covariate the model reads and the request does not give, a bound the
//! law never meets) is refused by name.

use crate::rng::KeyedRng;
use mantra_data::{
    canonical_hash, compile_event_document, replication::resample_subjects, semantic_fingerprint,
    CanonicalEventDocument, CanonicalEventUnits, CovariateDeclaration, DeclaredValueType,
    DoseAdministration, EventKind, EventRecord, SeriesValue, EVENTS_SCHEMA,
};
use mantra_model::{DoseShape, ExecutableModelPlan};
use mantra_types::{
    math,
    quantile::{quantile_sorted, QuantileType},
    MantraError, Result, SemanticId, SubjectId,
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

pub const VIRTUAL_POPULATION_REQUEST_SCHEMA: &str = "mantra.virtual-population-request/v1alpha1";
pub const VIRTUAL_POPULATION_REPORT_SCHEMA: &str = "mantra.virtual-population-report/v1alpha1";

/// How many draws one subject's value (or correlation block) may take to fall within the declared
/// bounds before the request is refused.
pub const MAXIMUM_DRAWS_PER_VALUE: usize = 10_000;

/// A request for the events of a virtual population. Covariates that change over time, event
/// series, dose tags, resets and record values are outside it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(title = "mantra virtual population request")]
pub struct VirtualPopulationRequest {
    /// Always `mantra.virtual-population-request/v1alpha1`.
    pub schema_version: String,
    /// The seed of every draw.
    pub seed: u64,
    /// The units of the events: every time, amount, rate and duration below is in them.
    pub units: CanonicalEventUnits,
    /// The arms, each with its subjects, dosing and sampling.
    pub arms: Vec<VirtualArm>,
    /// The covariates each subject carries, one value each.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub covariates: Vec<VirtualCovariate>,
    /// The correlation of some of the normal and log-normal covariates. Absent, every covariate
    /// is drawn on its own.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub correlation: Option<CovariateCorrelation>,
}

/// One arm. Its subjects are named `<id>-1`, `<id>-2`, ...
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct VirtualArm {
    /// The arm's id, nonempty and unique.
    pub id: String,
    /// How many subjects the arm has, at least one.
    pub subjects: usize,
    /// The doses of every subject of the arm; an empty list is an arm that is given none.
    pub dosing: Vec<VirtualRegimen>,
    /// The scheduled samples of every subject of the arm, each written as a missing observation.
    /// Absent, the events hold no sample (`simulate --sample-grid` adds a grid of its own).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sampling: Vec<VirtualSampling>,
}

/// A dose, or a series of equal doses.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct VirtualRegimen {
    pub administration: DoseAdministration,
    /// The amount of each dose. With `rate` or `duration` it is an infusion (or a finite
    /// absorption), and two of the three give the third, as on any dose record.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub amount: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rate: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub duration: Option<f64>,
    /// The time of the first dose.
    pub start: f64,
    /// How many doses are given, at least one.
    pub doses: usize,
    /// The time between doses: required with more than one dose, refused with one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interval: Option<f64>,
}

/// The sampling times of one endpoint.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct VirtualSampling {
    /// The model endpoint sampled. It may be left out only for a model with one endpoint.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub endpoint: Option<String>,
    pub times: SamplingTimes,
    /// Whether a sample at the time of a dose is taken before or after it. Required where one is,
    /// and refused where none is.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub at_dose_time: Option<SampleSide>,
    /// Without it each sample is a missing observation. With it each is an observation of this
    /// value, for a reader that moves observations and reads no value (`design-sampling`). It is
    /// data of nobody: a fit would read it as measured.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub placeholder_value: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum SamplingTimes {
    /// The times, increasing.
    Listed { times: Vec<f64> },
    /// `start`, `start + step`, ... up to `end`, as `simulate --sample-grid START:END:STEP`.
    Grid { start: f64, end: f64, step: f64 },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SampleSide {
    Before,
    After,
}

/// A covariate as the events declare it, and where each subject's value comes from.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct VirtualCovariate {
    /// The declaration written into the events: id, type, unit, bounds or levels, missingness.
    pub declaration: CovariateDeclaration,
    pub source: CovariateSource,
}

/// Where a covariate's values come from. A normal or log-normal draw outside the declared bounds
/// is drawn again, so its law is the declared one truncated to them.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum CovariateSource {
    /// A normal law; `mean` and `sd` are those before truncation.
    Normal { mean: f64, sd: f64 },
    /// A log-normal law: the logarithm is normal with mean `ln(median)` and standard deviation
    /// `log_sd`, before truncation.
    LogNormal { median: f64, log_sd: f64 },
    /// A uniform law over `lower` to `upper`, which lie within the declared bounds.
    Uniform { lower: f64, upper: f64 },
    /// One of the declared levels, by its probability. Every level is given one (zero is a
    /// probability) and they sum to one.
    Categorical {
        probabilities: BTreeMap<String, f64>,
    },
    /// The same value for every subject.
    Fixed { value: SeriesValue },
    /// No draw: the `n` subjects of each group take the midpoints of `n` equal parts of the
    /// range, `lower + (upper - lower) (i - 1/2) / n`, in the order of their ids' numbers.
    EvenSpread {
        lower: f64,
        upper: f64,
        over: SpreadGroup,
    },
    /// The subject's arm: the declared levels are the arm ids.
    Arm,
    /// A source per level of a categorical covariate declared earlier in the list (weight by sex,
    /// or by an `arm` covariate). Every level has one, each `normal`, `log_normal`, `uniform`,
    /// `categorical` or `fixed`.
    ByLevel {
        covariate: String,
        sources: BTreeMap<String, CovariateSource>,
    },
    /// The value of a subject drawn with replacement from an existing event document
    /// (`--resample-from`). Every `resampled` covariate of a subject comes from the same drawn
    /// subject, so their observed joint distribution is kept, missing states included. The
    /// document declares the covariate exactly as here.
    Resampled,
}

/// The subjects an even spread is taken over.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SpreadGroup {
    /// Each arm spans the range.
    Arm,
    /// The arms together span it, in the order they are listed.
    Population,
}

/// A correlation of normal and log-normal covariates (or `by_level` ones whose every source is
/// one), on the normal scale and before truncation. A subject's values are drawn again together
/// until all are within their bounds.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CovariateCorrelation {
    /// The covariates' ids, in the matrix's order.
    pub covariates: Vec<String>,
    /// Symmetric and positive definite, with a unit diagonal.
    pub matrix: Vec<Vec<f64>>,
}

/// What a request gave: the seed, the generator and the realised population.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(title = "mantra virtual population report")]
pub struct VirtualPopulationReport {
    /// Always `mantra.virtual-population-report/v1alpha1`.
    pub schema_version: String,
    /// The canonical hash of the request.
    pub request_hash: String,
    pub seed: u64,
    pub rng_algorithm: String,
    /// What each random stream is keyed by.
    pub rng_streams: String,
    /// The semantic fingerprint of the events the report describes.
    pub events_fingerprint: String,
    pub subjects: usize,
    pub records: usize,
    /// The model the request was checked against; absent where none was given.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<CheckedModel>,
    /// Covariates that model reads without stating a unit (an input port states one): the
    /// declared unit of each could not be compared.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub covariate_units_not_compared: Vec<String>,
    pub arms: Vec<ArmReport>,
    pub covariates: Vec<CovariateReport>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub correlation: Option<CorrelationReport>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resampled: Option<ResamplingReport>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CheckedModel {
    pub id: String,
    pub semantic_hash: String,
}

/// One arm's design as written.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ArmReport {
    pub id: String,
    pub subjects: usize,
    pub doses_per_subject: usize,
    pub samples_per_subject: usize,
    /// How many of those samples have the request's `placeholder_value`, which nobody measured.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub placeholders_per_subject: usize,
}

#[allow(clippy::trivially_copy_pass_by_ref)] // serde's signature
fn is_zero(count: &usize) -> bool {
    *count == 0
}

/// One covariate's realised values.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CovariateReport {
    pub id: String,
    /// The source's kind.
    pub source: String,
    /// Draws outside the declared bounds, drawn again: a correlation block's are counted together
    /// and shown on each of its covariates.
    pub draws_out_of_bounds: usize,
    pub summary: CovariateSummary,
    /// By arm, in the arms' order; with one arm it is `summary`.
    pub by_arm: Vec<CovariateSummary>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum CovariateSummary {
    Numeric {
        /// The subjects with a value.
        values: usize,
        /// The subjects with a missing state.
        missing: usize,
        mean: Option<f64>,
        /// The sample standard deviation; absent under two values.
        sd: Option<f64>,
        minimum: Option<f64>,
        /// Type 7 quantiles.
        p05: Option<f64>,
        median: Option<f64>,
        p95: Option<f64>,
        maximum: Option<f64>,
    },
    Categorical {
        values: usize,
        missing: usize,
        /// How many subjects have each declared level.
        counts: BTreeMap<String, usize>,
    },
}

/// A correlation block, declared and realised.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CorrelationReport {
    pub covariates: Vec<String>,
    pub declared: Vec<Vec<f64>>,
    /// The Pearson correlation of the subjects' standard normal scores, after truncation (within
    /// each level for a `by_level` covariate); absent under two subjects.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub realised: Option<Vec<Vec<f64>>>,
}

/// Where the `resampled` covariates came from.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ResamplingReport {
    /// The semantic fingerprint of the document drawn from.
    pub events_fingerprint: String,
    pub source_subjects: usize,
    /// Each virtual subject's source subject.
    pub drawn: BTreeMap<String, String>,
}

/// The events and their report.
#[derive(Debug, Clone, PartialEq)]
pub struct VirtualPopulation {
    pub events: CanonicalEventDocument,
    pub report: VirtualPopulationReport,
}

fn refused<T>(message: String) -> Result<T> {
    Err(MantraError::Validation(message))
}

impl SamplingTimes {
    fn resolve(&self) -> Result<Vec<f64>> {
        match self {
            Self::Listed { times } => {
                if times.is_empty() || times.windows(2).any(|pair| pair[0] >= pair[1]) {
                    return refused("listed sampling times are nonempty and increasing".into());
                }
                Ok(times.clone())
            }
            Self::Grid { start, end, step } => crate::time_grid::TimeGrid {
                start: *start,
                end: *end,
                step: *step,
                endpoint: None,
                first_row: 0,
            }
            .times(),
        }
    }
}

impl VirtualRegimen {
    fn event(&self) -> EventKind {
        EventKind::Dose {
            administration: self.administration,
            amount: self.amount,
            rate: self.rate,
            duration: self.duration,
            lag: None,
            bioavailability: None,
            tags: BTreeMap::new(),
        }
    }

    fn times(&self) -> Result<Vec<f64>> {
        match (self.doses, self.interval) {
            (0, _) => refused(
                "a regimen has at least one dose; an arm given none has an empty `dosing`".into(),
            ),
            (1, None) => Ok(vec![self.start]),
            (1, Some(_)) => refused("an `interval` has no meaning with one dose".into()),
            (_, None) => refused(format!("{} doses need an `interval`", self.doses)),
            (doses, Some(interval)) => {
                if !(interval.is_finite() && interval > 0.0) {
                    return refused("a dosing interval is positive and finite".into());
                }
                Ok((0..doses)
                    .map(|k| self.start + k as f64 * interval)
                    .collect())
            }
        }
    }
}

/// One subject's records without the subject: its times, their order within a time, and events.
struct ArmSchedule {
    doses: usize,
    records: Vec<(f64, i32, Option<SemanticId>, EventKind)>,
}

impl VirtualArm {
    fn schedule(&self) -> Result<ArmSchedule> {
        let context =
            |error: MantraError| MantraError::Validation(format!("arm `{}`: {error}", self.id));
        let mut records = Vec::new();
        for (index, regimen) in self.dosing.iter().enumerate() {
            for time in regimen.times().map_err(context)? {
                // Doses at one time act in the order their regimens are listed.
                records.push((time, index as i32, None, regimen.event()));
            }
        }
        let dose_times: Vec<f64> = records.iter().map(|record| record.0).collect();
        let doses = records.len();
        let mut endpoints = BTreeSet::new();
        for (index, sampling) in self.sampling.iter().enumerate() {
            if !endpoints.insert(&sampling.endpoint) {
                return refused(format!(
                    "arm `{}` samples {} twice; give its times in one entry",
                    self.id,
                    endpoint_name(sampling.endpoint.as_deref())
                ));
            }
            let mut meets_a_dose = false;
            for time in sampling.times.resolve().map_err(context)? {
                let at_dose = dose_times.contains(&time);
                meets_a_dose |= at_dose;
                let index = index as i32;
                let order = match (at_dose, sampling.at_dose_time) {
                    (true, None) => {
                        return refused(format!(
                            "arm `{}` samples {} at time {time}, when a dose is given; say whether \
                             the sample is taken `before` or `after` it (`at_dose_time`)",
                            self.id,
                            endpoint_name(sampling.endpoint.as_deref())
                        ))
                    }
                    (true, Some(SampleSide::Before)) => index - self.sampling.len() as i32,
                    (true, Some(SampleSide::After)) | (false, _) => {
                        self.dosing.len() as i32 + index
                    }
                };
                records.push((
                    time,
                    order,
                    sampling.endpoint.clone().map(SemanticId),
                    sampling
                        .placeholder_value
                        .map_or(EventKind::MissingObservation, |value| {
                            EventKind::Observation { value }
                        }),
                ));
            }
            if sampling.at_dose_time.is_some() && !meets_a_dose {
                return refused(format!(
                    "arm `{}` declares `at_dose_time` for {}, and no sample is at a dose's time",
                    self.id,
                    endpoint_name(sampling.endpoint.as_deref())
                ));
            }
        }
        // Stable, so records of one time and order keep the request's order.
        records.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        Ok(ArmSchedule { doses, records })
    }
}

fn endpoint_name(endpoint: Option<&str>) -> String {
    endpoint.map_or("the model's endpoint".into(), |id| {
        format!("endpoint `{id}`")
    })
}

impl CovariateSource {
    fn kind(&self) -> &'static str {
        match self {
            Self::Normal { .. } => "normal",
            Self::LogNormal { .. } => "log_normal",
            Self::Uniform { .. } => "uniform",
            Self::Categorical { .. } => "categorical",
            Self::Fixed { .. } => "fixed",
            Self::EvenSpread { .. } => "even_spread",
            Self::Arm => "arm",
            Self::ByLevel { .. } => "by_level",
            Self::Resampled => "resampled",
        }
    }

    /// The value at a standard normal score, for the two laws that have one.
    fn at_score(&self, score: f64) -> Option<f64> {
        match self {
            Self::Normal { mean, sd } => Some(mean + sd * score),
            Self::LogNormal { median, log_sd } => {
                Some(math::exp(math::ln(*median) + log_sd * score))
            }
            Self::Uniform { .. }
            | Self::Categorical { .. }
            | Self::Fixed { .. }
            | Self::EvenSpread { .. }
            | Self::Arm
            | Self::ByLevel { .. }
            | Self::Resampled => None,
        }
    }

    fn is_scored(&self) -> bool {
        self.at_score(0.0).is_some()
    }
}

/// Whether a value is one the declaration admits.
fn within(value: &DeclaredValueType, x: f64) -> bool {
    matches!(value, DeclaredValueType::Numeric { lower, upper, .. }
        if x.is_finite() && lower.is_none_or(|l| x >= l) && upper.is_none_or(|u| x <= u))
}

/// Each subject's resampled covariates, by subject and covariate.
type ResampledValues = BTreeMap<String, BTreeMap<String, Drawn>>;

/// One subject's value of a covariate, or the missing state it was drawn with.
#[derive(Debug, Clone, PartialEq)]
enum Drawn {
    Value(SeriesValue),
    Missing(String),
}

struct VirtualSubject<'a> {
    id: String,
    arm: &'a VirtualArm,
    arm_index: usize,
    /// Its place in its arm and in the population, from zero.
    in_arm: usize,
    in_population: usize,
}

/// A subject's drawn values, the draws refused at the bounds by covariate, and its scores in the
/// correlation block.
type SubjectDraws = (BTreeMap<String, Drawn>, BTreeMap<String, usize>, Vec<f64>);

impl VirtualPopulationRequest {
    /// The events' header with no record: what a model is checked against.
    fn header(&self) -> CanonicalEventDocument {
        CanonicalEventDocument {
            schema_version: EVENTS_SCHEMA.into(),
            units: Some(self.units.clone()),
            series: Vec::new(),
            dose_tags: Vec::new(),
            summary_statistics: Vec::new(),
            covariates: self
                .covariates
                .iter()
                .map(|covariate| covariate.declaration.clone())
                .collect(),
            measured_covariates: Vec::new(),
            record_values: Vec::new(),
            timeline: None,
            unit_definitions: None,
            resets: None,
            model_infusions: Vec::new(),
            records: Vec::new(),
        }
    }

    fn resamples(&self) -> bool {
        self.covariates
            .iter()
            .any(|covariate| covariate.source == CovariateSource::Resampled)
    }

    fn block(&self) -> &[String] {
        self.correlation
            .as_ref()
            .map_or(&[], |correlation| &correlation.covariates)
    }

    /// Every rule the request can be held to alone.
    pub fn validate(&self) -> Result<()> {
        if self.schema_version != VIRTUAL_POPULATION_REQUEST_SCHEMA {
            return refused(format!(
                "unsupported virtual population request schema version {} (expected \
                 {VIRTUAL_POPULATION_REQUEST_SCHEMA})",
                self.schema_version
            ));
        }
        self.header().validate_version()?;
        if self.arms.is_empty() {
            return refused("a virtual population has at least one arm".into());
        }
        let mut arms = BTreeSet::new();
        for arm in &self.arms {
            if arm.id.trim().is_empty() || !arms.insert(arm.id.as_str()) {
                return refused(format!("arm id `{}` must be nonempty and unique", arm.id));
            }
            if arm.subjects == 0 {
                return refused(format!("arm `{}` has no subject", arm.id));
            }
            if arm.schedule()?.records.is_empty() && self.covariates.is_empty() {
                return refused(format!(
                    "arm `{}` has no dose, sample or covariate, so its subjects would have no \
                     record",
                    arm.id
                ));
            }
        }
        for (index, covariate) in self.covariates.iter().enumerate() {
            self.validate_source(
                &covariate.source,
                &covariate.declaration,
                &self.covariates[..index],
            )
            .map_err(|error| {
                MantraError::Validation(format!(
                    "covariate `{}`: {error}",
                    covariate.declaration.id
                ))
            })?;
        }
        self.block_factor().map(drop)
    }

    fn validate_source(
        &self,
        source: &CovariateSource,
        declaration: &CovariateDeclaration,
        earlier: &[VirtualCovariate],
    ) -> Result<()> {
        let numeric = || match &declaration.value {
            DeclaredValueType::Numeric { .. } => Ok(()),
            _ => refused(format!(
                "a `{}` source gives a number, and the covariate is not declared numeric",
                source.kind()
            )),
        };
        let levels = || match &declaration.value {
            DeclaredValueType::Categorical { levels } => Ok(levels.iter().collect::<BTreeSet<_>>()),
            _ => refused(format!(
                "a `{}` source gives a level, and the covariate is not declared categorical",
                source.kind()
            )),
        };
        let range = |lower: f64, upper: f64| {
            numeric()?;
            if !(lower.is_finite() && upper.is_finite() && lower < upper) {
                return refused(format!("the range {lower} to {upper} is empty"));
            }
            if !(within(&declaration.value, lower) && within(&declaration.value, upper)) {
                return refused(format!(
                    "the range {lower} to {upper} leaves the declared bounds"
                ));
            }
            Ok(())
        };
        match source {
            CovariateSource::Normal { mean, sd } => {
                numeric()?;
                if !(mean.is_finite() && sd.is_finite() && *sd > 0.0) {
                    return refused(
                        "a normal law has a finite mean and a positive sd; a value without spread \
                         is `fixed`"
                            .into(),
                    );
                }
            }
            CovariateSource::LogNormal { median, log_sd } => {
                numeric()?;
                if !(median.is_finite() && *median > 0.0 && log_sd.is_finite() && *log_sd > 0.0) {
                    return refused(
                        "a log-normal law has a positive median and a positive log_sd; a value \
                         without spread is `fixed`"
                            .into(),
                    );
                }
            }
            CovariateSource::Uniform { lower, upper }
            | CovariateSource::EvenSpread { lower, upper, .. } => range(*lower, *upper)?,
            CovariateSource::Categorical { probabilities } => {
                if levels()? != probabilities.keys().collect() {
                    return refused("`probabilities` gives every declared level one".into());
                }
                let total: f64 = probabilities.values().sum();
                if probabilities.values().any(|p| !(0.0..=1.0).contains(p))
                    || (total - 1.0).abs() > 1e-9
                {
                    return refused(format!(
                        "`probabilities` are between zero and one and sum to one, not {total}"
                    ));
                }
            }
            CovariateSource::Fixed {
                value: SeriesValue::Number(value),
            } => {
                numeric()?;
                if !within(&declaration.value, *value) {
                    return refused(format!("{value} is outside the declared bounds"));
                }
            }
            CovariateSource::Fixed {
                value: SeriesValue::Level(level),
            } => {
                if !levels()?.contains(level) {
                    return refused(format!("`{level}` is not a declared level"));
                }
            }
            CovariateSource::Arm => {
                if levels()? != self.arms.iter().map(|arm| &arm.id).collect() {
                    return refused("an `arm` covariate's declared levels are the arm ids".into());
                }
            }
            CovariateSource::ByLevel { covariate, sources } => {
                let Some(on) = earlier.iter().find(|c| &c.declaration.id == covariate) else {
                    return refused(format!(
                        "`by_level` reads covariate `{covariate}`, which is not declared earlier \
                         in the list"
                    ));
                };
                let DeclaredValueType::Categorical { levels } = &on.declaration.value else {
                    return refused(format!(
                        "`by_level` reads covariate `{covariate}`, which is not categorical"
                    ));
                };
                if levels.iter().collect::<BTreeSet<_>>() != sources.keys().collect() {
                    return refused(format!(
                        "`by_level` gives a source for each level of `{covariate}`"
                    ));
                }
                for (level, inner) in sources {
                    if matches!(
                        inner,
                        CovariateSource::EvenSpread { .. }
                            | CovariateSource::Arm
                            | CovariateSource::ByLevel { .. }
                            | CovariateSource::Resampled
                    ) {
                        return refused(format!(
                            "a `{}` source is not one a level can have (level `{level}`)",
                            inner.kind()
                        ));
                    }
                    self.validate_source(inner, declaration, earlier)
                        .map_err(|error| {
                            MantraError::Validation(format!("level `{level}`: {error}"))
                        })?;
                }
            }
            CovariateSource::Resampled => {}
        }
        Ok(())
    }

    /// The correlation block's lower factor.
    fn block_factor(&self) -> Result<Vec<Vec<f64>>> {
        let Some(CovariateCorrelation { covariates, matrix }) = &self.correlation else {
            return Ok(Vec::new());
        };
        if covariates.len() < 2
            || covariates.iter().collect::<BTreeSet<_>>().len() < covariates.len()
        {
            return refused("a correlation is over two or more different covariates".into());
        }
        for id in covariates {
            let Some(covariate) = self.covariates.iter().find(|c| &c.declaration.id == id) else {
                return refused(format!(
                    "the correlation names `{id}`, which is not a covariate"
                ));
            };
            let scored = match &covariate.source {
                CovariateSource::ByLevel { sources, .. } => {
                    sources.values().all(CovariateSource::is_scored)
                }
                source => source.is_scored(),
            };
            if !scored {
                return refused(format!(
                    "the correlation names `{id}`, whose source is not normal or log-normal"
                ));
            }
        }
        let n = covariates.len();
        let shaped = matrix.len() == n && matrix.iter().all(|row| row.len() == n);
        if !shaped
            || (0..n).any(|i| matrix[i][i] != 1.0 || (0..i).any(|j| matrix[i][j] != matrix[j][i]))
        {
            return refused(format!(
                "a correlation matrix is {n} by {n}, symmetric, with ones on its diagonal"
            ));
        }
        mantra_model::cholesky(matrix).map_err(|error| {
            MantraError::Validation(format!(
                "the correlation matrix is not positive definite ({error})"
            ))
        })
    }

    /// Holds the request to a model: units, the covariates the model reads (each supplied, with
    /// a compatible type and unit), dose routes and endpoints.
    pub fn validate_against(&self, plan: &ExecutableModelPlan) -> Result<()> {
        self.validate()?;
        let header = self.header();
        crate::unit_boundary::validate_events_against_plan(plan, &header)?;
        crate::covariates::bind_series_backed_covariates(plan.clone(), &header.declarations())?;
        for id in plan.covariate_ids() {
            let numeric = header
                .covariates
                .iter()
                .filter(|declaration| declaration.id == id.0)
                .all(|d| matches!(d.value, DeclaredValueType::Numeric { .. }));
            if !numeric {
                return refused(format!(
                    "covariate `{}` is read by the model as a number and is not declared numeric",
                    id.0
                ));
            }
        }
        let table = plan.kernel.route_table();
        for arm in &self.arms {
            let context =
                |error: MantraError| MantraError::Validation(format!("arm `{}`: {error}", arm.id));
            for regimen in &arm.dosing {
                let (instantaneous, finite) = match regimen.administration {
                    DoseAdministration::Iv => (DoseShape::IvBolus, DoseShape::IvInfusion),
                    DoseAdministration::Extravascular => (
                        DoseShape::ExtravascularInstantaneous,
                        DoseShape::ExtravascularFinite,
                    ),
                };
                if regimen.rate.is_some() || regimen.duration.is_some() {
                    table.admit(finite).map_err(context)?;
                } else if !table.accepts(finite) {
                    // With neither, the model may supply the rate or the duration itself.
                    table.admit(instantaneous).map_err(context)?;
                }
            }
            for sampling in &arm.sampling {
                match &sampling.endpoint {
                    None if plan.endpoints.len() > 1 => {
                        return refused(format!(
                            "arm `{}` samples without an `endpoint`, and the model has {}",
                            arm.id,
                            plan.endpoints.len()
                        ))
                    }
                    Some(id) if !plan.endpoints.iter().any(|e| &e.id.0 == id) => {
                        return refused(format!(
                            "arm `{}` samples endpoint `{id}`, which the model does not declare",
                            arm.id
                        ))
                    }
                    None | Some(_) => {}
                }
            }
        }
        Ok(())
    }

    fn subjects(&self) -> Vec<VirtualSubject<'_>> {
        self.arms
            .iter()
            .enumerate()
            .flat_map(|(arm_index, arm)| (0..arm.subjects).map(move |i| (arm_index, arm, i)))
            .enumerate()
            .map(|(in_population, (arm_index, arm, in_arm))| VirtualSubject {
                id: format!("{}-{}", arm.id, in_arm + 1),
                arm,
                arm_index,
                in_arm,
                in_population,
            })
            .collect()
    }

    fn stream(&self, subject: &str, purpose: &str) -> KeyedRng {
        KeyedRng::new(
            self.seed,
            None,
            0,
            subject,
            &format!("virtual_population:{purpose}"),
        )
    }

    /// The source in force for a subject: a `by_level` one's at the subject's level.
    fn resolved_source<'a>(
        &'a self,
        covariate: &'a VirtualCovariate,
        subject: &str,
        values: &BTreeMap<String, Drawn>,
    ) -> Result<&'a CovariateSource> {
        let CovariateSource::ByLevel {
            covariate: on,
            sources,
        } = &covariate.source
        else {
            return Ok(&covariate.source);
        };
        match values.get(on) {
            Some(Drawn::Value(SeriesValue::Level(level))) => Ok(&sources[level]),
            _ => refused(format!(
                "covariate `{}` of subject {subject} is given by the level of `{on}`, which is \
                 missing for the subject drawn",
                covariate.declaration.id
            )),
        }
    }

    fn draw_subject(
        &self,
        subject: &VirtualSubject<'_>,
        factor: &[Vec<f64>],
        resampled: &ResampledValues,
        total: usize,
    ) -> Result<SubjectDraws> {
        let id = subject.id.as_str();
        let mut values: BTreeMap<String, Drawn> = BTreeMap::new();
        let mut rejected = BTreeMap::new();
        for covariate in &self.covariates {
            let name = &covariate.declaration.id;
            if self.block().contains(name) {
                continue;
            }
            let source = self.resolved_source(covariate, id, &values)?;
            let mut rng = self.stream(id, &format!("covariate:{name}"));
            let number = |x: f64| Drawn::Value(SeriesValue::Number(x));
            let level = |x: &str| Drawn::Value(SeriesValue::Level(x.to_string()));
            let drawn = match source {
                CovariateSource::Normal { .. } | CovariateSource::LogNormal { .. } => {
                    let (scores, refusals) =
                        self.draw_scores(id, &[(covariate, source)], &mut [rng], &[vec![1.0]])?;
                    rejected.insert(name.clone(), refusals);
                    number(source.at_score(scores[0]).expect("a scored source"))
                }
                CovariateSource::Uniform { lower, upper } => {
                    number(lower + (upper - lower) * rng.sample_uniform())
                }
                CovariateSource::Categorical { probabilities } => {
                    let u = rng.sample_uniform();
                    let mut below = 0.0;
                    let positive = probabilities.iter().filter(|(_, p)| **p > 0.0);
                    let last = positive
                        .clone()
                        .next_back()
                        .expect("probabilities sum to one");
                    level(
                        positive
                            .clone()
                            .find(|(_, p)| {
                                below += **p;
                                u < below
                            })
                            // The sum may fall short of one by rounding.
                            .unwrap_or(last)
                            .0,
                    )
                }
                CovariateSource::Fixed { value } => Drawn::Value(value.clone()),
                CovariateSource::EvenSpread { lower, upper, over } => {
                    let (index, count) = match over {
                        SpreadGroup::Arm => (subject.in_arm, subject.arm.subjects),
                        SpreadGroup::Population => (subject.in_population, total),
                    };
                    number(lower + (upper - lower) * (index as f64 + 0.5) / count as f64)
                }
                CovariateSource::Arm => level(&subject.arm.id),
                CovariateSource::Resampled => resampled[id][name].clone(),
                CovariateSource::ByLevel { .. } => {
                    unreachable!("a level's source is never `by_level`: `validate_source`")
                }
            };
            values.insert(name.clone(), drawn);
        }
        if factor.is_empty() {
            return Ok((values, rejected, Vec::new()));
        }
        let mut block = Vec::new();
        let mut streams = Vec::new();
        for name in self.block() {
            let covariate = self
                .covariates
                .iter()
                .find(|c| &c.declaration.id == name)
                .expect("`block_factor` found every covariate");
            block.push((covariate, self.resolved_source(covariate, id, &values)?));
            streams.push(self.stream(id, &format!("covariate:{name}")));
        }
        let (scores, refusals) = self.draw_scores(id, &block, &mut streams, factor)?;
        for ((covariate, source), score) in block.iter().zip(&scores) {
            let name = &covariate.declaration.id;
            let value = source.at_score(*score).expect("a scored source");
            values.insert(name.clone(), Drawn::Value(SeriesValue::Number(value)));
            rejected.insert(name.clone(), refusals);
        }
        Ok((values, rejected, scores))
    }

    /// Scores `z = L w` with one normal per covariate's own stream, drawn again until every value
    /// is within its declared bounds.
    fn draw_scores(
        &self,
        subject: &str,
        block: &[(&VirtualCovariate, &CovariateSource)],
        streams: &mut [KeyedRng],
        factor: &[Vec<f64>],
    ) -> Result<(Vec<f64>, usize)> {
        for refusals in 0..MAXIMUM_DRAWS_PER_VALUE {
            let w: Vec<f64> = streams
                .iter_mut()
                .map(KeyedRng::sample_standard_normal)
                .collect();
            let z: Vec<f64> = factor
                .iter()
                .enumerate()
                .map(|(i, row)| (0..=i).map(|j| row[j] * w[j]).sum())
                .collect();
            let admitted = block.iter().zip(&z).all(|((covariate, source), score)| {
                source
                    .at_score(*score)
                    .is_some_and(|x| within(&covariate.declaration.value, x))
            });
            if admitted {
                return Ok((z, refusals));
            }
        }
        let names: Vec<&str> = block
            .iter()
            .map(|(covariate, _)| covariate.declaration.id.as_str())
            .collect();
        refused(format!(
            "subject {subject}: {MAXIMUM_DRAWS_PER_VALUE} draws of `{}` were all outside the \
             declared bounds; the declared law hardly meets them",
            names.join("`, `")
        ))
    }

    /// Each subject's `resampled` covariates from a drawn subject of `source`.
    fn resample(
        &self,
        source: Option<&CanonicalEventDocument>,
        subjects: &[VirtualSubject<'_>],
    ) -> Result<(ResampledValues, Option<ResamplingReport>)> {
        let source = match (self.resamples(), source) {
            (false, None) => return Ok((BTreeMap::new(), None)),
            (true, Some(source)) => source,
            (true, None) => {
                return refused(
                    "a covariate is `resampled`, and no event document to draw from was given \
                     (--resample-from)"
                        .into(),
                )
            }
            (false, Some(_)) => {
                return refused(
                    "an event document to resample was given, and no covariate is `resampled`"
                        .into(),
                )
            }
        };
        // Holds the document to its own rules: one value of each covariate per subject.
        let population = compile_event_document(source)?;
        let wanted: BTreeSet<&str> = self
            .covariates
            .iter()
            .filter(|covariate| covariate.source == CovariateSource::Resampled)
            .map(|covariate| covariate.declaration.id.as_str())
            .collect();
        for covariate in &self.covariates {
            let declaration = &covariate.declaration;
            if !wanted.contains(declaration.id.as_str()) {
                continue;
            }
            match source.covariates.iter().find(|d| d.id == declaration.id) {
                Some(theirs) if theirs == declaration => {}
                Some(_) => {
                    return refused(format!(
                        "covariate `{}` is declared otherwise by the events it is resampled from \
                         (type, unit, bounds, levels and missingness are the same)",
                        declaration.id
                    ))
                }
                None => {
                    return refused(format!(
                        "covariate `{}` is not a covariate of the events it is resampled from",
                        declaration.id
                    ))
                }
            }
        }
        let ids: Vec<&str> = population
            .subjects
            .iter()
            .map(|subject| subject.subject.0.as_str())
            .collect();
        if ids.is_empty() {
            return refused("the events to resample have no subject".into());
        }
        let draws: Vec<(String, String)> = subjects
            .iter()
            .map(|subject| {
                let u = self.stream(&subject.id, "resample").sample_uniform();
                let index = ((u * ids.len() as f64) as usize).min(ids.len() - 1);
                (ids[index].to_string(), subject.id.clone())
            })
            .collect();
        let covariates_only = CanonicalEventDocument {
            records: source
                .records
                .iter()
                .filter(|record| {
                    matches!(&record.event, EventKind::CovariateValue { covariate, .. }
                        if wanted.contains(covariate.as_str()))
                })
                .cloned()
                .collect(),
            ..source.clone()
        };
        let mut values: ResampledValues = BTreeMap::new();
        for record in resample_subjects(&covariates_only, &draws)?.records {
            if let EventKind::CovariateValue {
                covariate,
                value,
                missing,
            } = record.event
            {
                let drawn = match (value, missing) {
                    (Some(value), _) => Drawn::Value(value),
                    (None, state) => Drawn::Missing(state.unwrap_or_default()),
                };
                values
                    .entry(record.subject.0)
                    .or_default()
                    .insert(covariate, drawn);
            }
        }
        Ok((
            values,
            Some(ResamplingReport {
                events_fingerprint: semantic_fingerprint(source)?,
                source_subjects: ids.len(),
                drawn: draws
                    .into_iter()
                    .map(|(source, subject)| (subject, source))
                    .collect(),
            }),
        ))
    }
}

/// The numeric covariates a model reads through no input port, so without stating their unit.
pub fn covariate_units_not_compared(plan: &ExecutableModelPlan) -> Vec<String> {
    let ports = plan.model.interface.iter().flat_map(|i| &i.inputs);
    let stated: BTreeSet<&str> = ports.map(|port| port.covariate.0.as_str()).collect();
    plan.covariate_ids()
        .into_iter()
        .map(|id| id.0)
        .filter(|id| !stated.contains(id.as_str()))
        .collect()
}

/// The events `request` asks for, held to `plan` where one is given, with the document its
/// `resampled` covariates are drawn from.
pub fn generate_events(
    request: &VirtualPopulationRequest,
    plan: Option<(&ExecutableModelPlan, CheckedModel)>,
    resample_from: Option<&CanonicalEventDocument>,
) -> Result<VirtualPopulation> {
    match &plan {
        Some((plan, _)) => request.validate_against(plan)?,
        None => request.validate()?,
    }
    let schedules = request
        .arms
        .iter()
        .map(VirtualArm::schedule)
        .collect::<Result<Vec<_>>>()?;
    let factor = request.block_factor()?;
    let subjects = request.subjects();
    let (resampled, resampling) = request.resample(resample_from, &subjects)?;
    let draws = subjects
        .iter()
        .map(|subject| request.draw_subject(subject, &factor, &resampled, subjects.len()))
        .collect::<Result<Vec<_>>>()?;

    let mut events = request.header();
    for (subject, (values, _, _)) in subjects.iter().zip(&draws) {
        let mut push = |time, order, endpoint, event| {
            events.records.push(EventRecord {
                subject: SubjectId(subject.id.clone()),
                time,
                order,
                source_row: events.records.len(),
                endpoint,
                nominal_time: None,
                record_values: BTreeMap::new(),
                event,
            });
        };
        for covariate in &request.covariates {
            let id = &covariate.declaration.id;
            let (value, missing) = match &values[id] {
                Drawn::Value(value) => (Some(value.clone()), None),
                Drawn::Missing(state) => (None, Some(state.clone())),
            };
            let event = EventKind::CovariateValue {
                covariate: id.clone(),
                value,
                missing,
            };
            push(0.0, None, None, event);
        }
        for (time, order, endpoint, event) in &schedules[subject.arm_index].records {
            push(*time, Some(*order), endpoint.clone(), event.clone());
        }
    }
    compile_event_document(&events)?;

    let covariates = request
        .covariates
        .iter()
        .map(|covariate| {
            let id = &covariate.declaration.id;
            let of_arm = |arm: Option<usize>| {
                let values = subjects
                    .iter()
                    .zip(&draws)
                    .filter(|(subject, _)| arm.is_none_or(|arm| subject.arm_index == arm))
                    .map(|(_, (values, _, _))| &values[id]);
                summarize(&covariate.declaration.value, values)
            };
            CovariateReport {
                id: id.clone(),
                source: covariate.source.kind().to_string(),
                draws_out_of_bounds: draws
                    .iter()
                    .filter_map(|(_, rejected, _)| rejected.get(id))
                    .sum(),
                summary: of_arm(None),
                by_arm: (0..request.arms.len())
                    .map(|arm| of_arm(Some(arm)))
                    .collect(),
            }
        })
        .collect();
    let report = VirtualPopulationReport {
        schema_version: VIRTUAL_POPULATION_REPORT_SCHEMA.into(),
        request_hash: canonical_hash(request)?,
        seed: request.seed,
        rng_algorithm: "ChaCha8".into(),
        rng_streams: "one per (seed, subject, covariate), and one per (seed, subject) for the \
                      subject drawn by a resample"
            .into(),
        events_fingerprint: semantic_fingerprint(&events)?,
        subjects: subjects.len(),
        records: events.records.len(),
        covariate_units_not_compared: plan
            .as_ref()
            .map_or_else(Vec::new, |(plan, _)| covariate_units_not_compared(plan)),
        model: plan.map(|(_, model)| model),
        arms: request
            .arms
            .iter()
            .zip(&schedules)
            .map(|(arm, schedule)| ArmReport {
                id: arm.id.clone(),
                subjects: arm.subjects,
                doses_per_subject: schedule.doses,
                samples_per_subject: schedule.records.len() - schedule.doses,
                placeholders_per_subject: schedule
                    .records
                    .iter()
                    .filter(|(_, _, _, event)| matches!(event, EventKind::Observation { .. }))
                    .count(),
            })
            .collect(),
        covariates,
        correlation: request
            .correlation
            .as_ref()
            .map(|declared| CorrelationReport {
                covariates: declared.covariates.clone(),
                declared: declared.matrix.clone(),
                realised: pearson(
                    &draws
                        .iter()
                        .map(|(_, _, scores)| scores.as_slice())
                        .collect::<Vec<_>>(),
                ),
            }),
        resampled: resampling,
    };
    Ok(VirtualPopulation { events, report })
}

fn summarize<'a>(
    declared: &DeclaredValueType,
    values: impl Iterator<Item = &'a Drawn>,
) -> CovariateSummary {
    let mut numbers = Vec::new();
    let mut counts: BTreeMap<String, usize> = match declared {
        DeclaredValueType::Categorical { levels } => {
            levels.iter().map(|level| (level.clone(), 0)).collect()
        }
        DeclaredValueType::Numeric { .. } | DeclaredValueType::Marker => BTreeMap::new(),
    };
    let mut missing = 0;
    for value in values {
        match value {
            Drawn::Value(SeriesValue::Number(x)) => numbers.push(*x),
            Drawn::Value(SeriesValue::Level(level)) => {
                *counts.entry(level.clone()).or_default() += 1
            }
            Drawn::Missing(_) => missing += 1,
        }
    }
    if matches!(declared, DeclaredValueType::Categorical { .. }) {
        return CovariateSummary::Categorical {
            values: counts.values().sum(),
            missing,
            counts,
        };
    }
    let n = numbers.len();
    let mean = (n > 0).then(|| numbers.iter().sum::<f64>() / n as f64);
    let sd = mean.filter(|_| n > 1).map(|mean| {
        (numbers.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / (n - 1) as f64).sqrt()
    });
    numbers.sort_by(f64::total_cmp);
    let at = |p: f64| quantile_sorted(&numbers, p, QuantileType::Type7);
    CovariateSummary::Numeric {
        values: n,
        missing,
        mean,
        sd,
        minimum: numbers.first().copied(),
        p05: at(0.05),
        median: at(0.5),
        p95: at(0.95),
        maximum: numbers.last().copied(),
    }
}

/// The Pearson correlation matrix of the columns of `rows`.
fn pearson(rows: &[&[f64]]) -> Option<Vec<Vec<f64>>> {
    if rows.len() < 2 {
        return None;
    }
    let columns = rows[0].len();
    let n = rows.len() as f64;
    let means: Vec<f64> = (0..columns)
        .map(|j| rows.iter().map(|row| row[j]).sum::<f64>() / n)
        .collect();
    let cross = |i: usize, j: usize| -> f64 {
        rows.iter()
            .map(|row| (row[i] - means[i]) * (row[j] - means[j]))
            .sum()
    };
    Some(
        (0..columns)
            .map(|i| {
                (0..columns)
                    .map(|j| {
                        if i == j {
                            1.0
                        } else {
                            cross(i, j) / (cross(i, i) * cross(j, j)).sqrt()
                        }
                    })
                    .collect()
            })
            .collect(),
    )
}
