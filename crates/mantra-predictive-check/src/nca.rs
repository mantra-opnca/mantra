//! NCA predictive checks (issue #87, slice 3; `docs/nca-check.md`): one declared NCA recipe run on
//! every observed profile and on the same profile in every simulated replicate, each metric from
//! the provider the request names, every profile that yields no value kept in its denominator
//! with the reason.
//!
//! A profile is the records of one endpoint after one dose of one subject, in a declared window;
//! the records the observed data hold as missing or excluded are left out of the profile on both
//! sides, so each simulated profile has exactly the observed profile's records. Below-limit
//! values are treated by one rule (`BlqRule`) before any provider sees the profile, so two
//! providers of a metric differ only in their algorithms. The summary keeps per-profile values
//! and population statistics apart: each replicate's statistic is formed from its own profiles
//! first, then summarized across replicates.

use crate::records::{RecordKey, SimulatedValue};
use crate::vpc::FailurePolicy;
use mantra_data::{DoseAdministration, EventKind, SegmentedPopulation};
use mantra_engine::derived_metrics::sampled_profile::{self, SampleInterpolation};
use mantra_types::math;
use mantra_types::quantile::{quantile_sorted, QuantileType};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const NCA_REQUEST_SCHEMA: &str = "mantra.nca-check-request/v1alpha1";
pub const NCA_SUMMARY_SCHEMA: &str = "mantra.nca-check-summary/v1alpha1";

/// An NCA metric, by the token opnca and this request share.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum NcaMetric {
    Cmax,
    Tmax,
    Cmin,
    Tmin,
    Clast,
    Tlast,
    Auclast,
    LambdaZ,
    HalfLife,
    AucinfObs,
    AucinfPred,
    PctAucExtrapolated,
    Cl,
    ClF,
    Vz,
    VzF,
    MrtInf,
    Auctau,
    Cavgss,
    FluctuationPct,
    SwingPct,
}

impl NcaMetric {
    /// The request's token, which is opnca's `--metrics` token.
    pub fn token(self) -> String {
        serde_json::to_value(self)
            .ok()
            .and_then(|v| v.as_str().map(str::to_string))
            .expect("a unit variant serializes to its name")
    }

    /// The name opnca's JSON results give the metric.
    pub fn opnca_name(self) -> &'static str {
        match self {
            Self::Cmax => "Cmax",
            Self::Tmax => "Tmax",
            Self::Cmin => "Cmin",
            Self::Tmin => "Tmin",
            Self::Clast => "Clast",
            Self::Tlast => "Tlast",
            Self::Auclast => "AucLast",
            Self::LambdaZ => "LambdaZ",
            Self::HalfLife => "HalfLife",
            Self::AucinfObs => "AucInfObs",
            Self::AucinfPred => "AucInfPred",
            Self::PctAucExtrapolated => "PctAucExtrapolated",
            Self::Cl => "Cl",
            Self::ClF => "ClOverF",
            Self::Vz => "Vz",
            Self::VzF => "VzOverF",
            Self::MrtInf => "MrtInf",
            Self::Auctau => "AucTau",
            Self::Cavgss => "Cavgss",
            Self::FluctuationPct => "FluctuationPct",
            Self::SwingPct => "SwingPct",
        }
    }

    /// Whether MANTRA's sampled reducers compute it.
    pub fn mantra_computes(self) -> bool {
        matches!(
            self,
            Self::Cmax
                | Self::Tmax
                | Self::Cmin
                | Self::Tmin
                | Self::Clast
                | Self::Tlast
                | Self::Auclast
        )
    }

    /// Whether it reads the terminal slope.
    pub fn terminal(self) -> bool {
        matches!(
            self,
            Self::LambdaZ
                | Self::HalfLife
                | Self::AucinfObs
                | Self::AucinfPred
                | Self::PctAucExtrapolated
                | Self::Cl
                | Self::ClF
                | Self::Vz
                | Self::VzF
                | Self::MrtInf
        )
    }

    /// Whether it needs the dosing interval.
    pub fn steady_state(self) -> bool {
        matches!(
            self,
            Self::Auctau | Self::Cavgss | Self::FluctuationPct | Self::SwingPct
        )
    }

    /// Whether it divides by the dose.
    pub fn dose_dependent(self) -> bool {
        matches!(self, Self::Cl | Self::ClF | Self::Vz | Self::VzF)
    }

    /// Whether it is a time, which a geometric mean is not formed of.
    pub fn is_time(self) -> bool {
        matches!(self, Self::Tmax | Self::Tmin | Self::Tlast)
    }
}

/// Who computes a metric.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum Provider {
    /// MANTRA's sampled reducers (`mantra_engine::derived_metrics::sampled_profile`).
    Mantra,
    /// The opnca binary, run as a bounded subprocess (`crate::opnca`).
    Opnca,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MetricRequest {
    pub metric: NcaMetric,
    pub provider: Provider,
}

/// Which time a profile is read on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum NcaTime {
    /// The records' event times, less the dose's.
    Actual,
    /// The records' declared `nominal_time`, less the dose's; a record or dose without one is
    /// refused by name, never filled from the actual time.
    Nominal,
}

/// Which doses start a profile.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum DoseSelection {
    First,
    Last,
    /// One profile per dose.
    Each,
}

/// Where a profile ends.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ProfileEnd {
    /// Before the next dose: `[dose, next dose)`; after the last dose, every later record.
    NextDose,
    /// Every later record of the subject.
    LastRecord,
    /// `[dose, dose + length]`, then also before the next dose.
    Duration { length: f64 },
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ProfileRule {
    pub doses: DoseSelection,
    pub end: ProfileEnd,
}

/// What a below-limit value becomes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum BlqTreatment {
    Exclude,
    Zero,
    HalfLloq,
    LloqOverSqrt2,
}

/// The below-limit rule by position, as opnca's conventional policy reads it: `predose` at or
/// before the dose time, `terminal` after the dose with no quantifiable value later, `postdose`
/// any other.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BlqRule {
    pub predose: BlqTreatment,
    pub postdose: BlqTreatment,
    pub terminal: BlqTreatment,
}

/// The terminal-slope selection, passed to the provider of every terminal metric in full (no
/// provider default decides it).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TerminalRule {
    /// The fewest points a terminal regression uses (3).
    pub minimum_points: usize,
    /// Fits within this of the best adjusted R² prefer more points (1e-4).
    pub adjusted_r2_tolerance: f64,
    /// Leave the maximum out of the regression.
    pub exclude_tmax: bool,
    /// A slope whose fit is below this adjusted R² is not estimable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub minimum_adjusted_r2: Option<f64>,
    /// An extrapolated AUC above this percentage is not estimable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub maximum_extrapolated_percent: Option<f64>,
}

/// An IV-bolus profile with no sample at the dose time.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum IvBolusC0 {
    /// Integrate from the first sample, flagging the profile `leading_area_missing`.
    None,
    /// Add the area from the dose time by a log-linear back-extrapolation from the first two
    /// samples (opnca only).
    BackExtrapolate,
}

/// A population statistic of a metric over the profiles.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Statistic {
    Quantile {
        probability: f64,
    },
    Mean,
    /// Defined where every value is positive.
    GeometricMean,
}

impl Statistic {
    pub fn label(&self) -> String {
        match self {
            Self::Quantile { probability } => format!("p{}", probability * 100.0),
            Self::Mean => "mean".into(),
            Self::GeometricMean => "geometric mean".into(),
        }
    }
}

/// `mantra.nca-check-request/v1alpha1`: one NCA recipe and how it is compared.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(title = "mantra NCA check request")]
pub struct NcaCheckRequest {
    /// Always `mantra.nca-check-request/v1alpha1`.
    pub schema_version: String,
    /// The endpoint profiled; required where the model has more than one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub endpoint: Option<String>,
    pub time: NcaTime,
    pub profiles: ProfileRule,
    pub metrics: Vec<MetricRequest>,
    /// `linear_trapezoid` or `linear_up_log_down` (a fall to a non-positive value linear).
    pub integration: SampleInterpolation,
    pub blq: BlqRule,
    /// Simulated values below it are below the limit there, with it as their limit; the observed
    /// side uses each record's own state and limit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub simulated_lloq: Option<f64>,
    /// Required where a terminal metric is requested.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub terminal: Option<TerminalRule>,
    pub iv_bolus_c0: IvBolusC0,
    /// The dosing interval; required for the steady-state metrics, each profile one interval.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tau: Option<f64>,
    pub statistics: Vec<Statistic>,
    pub quantile_type: QuantileType,
    /// The level of the interval across replicates (`0.9`).
    pub interval: f64,
    /// Fewer estimable profiles leave a statistic undefined.
    pub minimum_profiles: usize,
    /// What the simulations assume of dosing, sampling and dropout.
    pub design_assumptions: String,
    pub failure_policy: FailurePolicy,
}

impl NcaCheckRequest {
    pub fn problems(&self) -> Vec<String> {
        let mut out = Vec::new();
        if self.schema_version != NCA_REQUEST_SCHEMA {
            out.push(format!(
                "schema_version: expected {NCA_REQUEST_SCHEMA}, found {}",
                self.schema_version
            ));
        }
        if self.metrics.is_empty() {
            out.push("metrics: at least one".into());
        }
        let mut seen = std::collections::BTreeSet::new();
        for m in &self.metrics {
            if !seen.insert((m.metric, m.provider)) {
                out.push(format!(
                    "metrics: {} from {:?} is requested twice",
                    m.metric.token(),
                    m.provider
                ));
            }
            if m.provider == Provider::Mantra && !m.metric.mantra_computes() {
                out.push(format!(
                    "metrics: MANTRA's sampled reducers do not compute {} (no terminal slope, dose or \
                     interval metric); name the provider opnca",
                    m.metric.token()
                ));
            }
            if m.metric.terminal() && self.terminal.is_none() {
                out.push(format!(
                    "terminal: {} reads the terminal slope; declare its selection rule",
                    m.metric.token()
                ));
            }
            if m.metric.steady_state() && self.tau.is_none() {
                out.push(format!(
                    "tau: {} is a steady-state metric; declare the dosing interval",
                    m.metric.token()
                ));
            }
            if m.provider == Provider::Mantra
                && self.iv_bolus_c0 == IvBolusC0::BackExtrapolate
                && m.metric == NcaMetric::Auclast
            {
                out.push(
                    "iv_bolus_c0: MANTRA's reducers do not back-extrapolate; take auclast from opnca or declare none"
                        .into(),
                );
            }
        }
        if let Some(t) = &self.terminal {
            if t.minimum_points < 2 {
                out.push("terminal.minimum_points: at least two".into());
            }
            if t.adjusted_r2_tolerance.is_nan() || t.adjusted_r2_tolerance < 0.0 {
                out.push("terminal.adjusted_r2_tolerance: not negative".into());
            }
        }
        if let Some(tau) = self.tau {
            if !(tau > 0.0 && tau.is_finite()) {
                out.push(format!("tau: {tau} is not a positive length"));
            }
        }
        if let ProfileEnd::Duration { length } = self.profiles.end {
            if !(length > 0.0 && length.is_finite()) {
                out.push(format!(
                    "profiles.end.length: {length} is not a positive length"
                ));
            }
        }
        if self.statistics.is_empty() {
            out.push("statistics: at least one".into());
        }
        for s in &self.statistics {
            if let Statistic::Quantile { probability } = s {
                if !(*probability > 0.0 && *probability < 1.0) {
                    out.push(format!(
                        "statistics: probability {probability} is not in (0, 1)"
                    ));
                }
            }
        }
        if !(self.interval > 0.0 && self.interval < 1.0) {
            out.push(format!("interval: {} is not in (0, 1)", self.interval));
        }
        if self.minimum_profiles == 0 {
            out.push("minimum_profiles: at least one".into());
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

/// How a profile's dose was given, as an NCA provider reads it.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Route {
    IvBolus,
    IvInfusion { duration: f64 },
    Extravascular,
}

/// A value of a profile's record before the below-limit rule.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ProfileValue {
    Value(f64),
    Below {
        lloq: Option<f64>,
    },
    /// Above an upper limit: an NCA profile has no treatment for it.
    Above,
}

/// One observed profile: the dose that starts it and its records.
#[derive(Debug, Clone, PartialEq)]
pub struct Profile {
    pub id: String,
    pub subject: String,
    pub dose_index: usize,
    pub dose_time: f64,
    pub dose_amount: Option<f64>,
    pub route: Route,
    /// The records the profile reads, with their time after the dose and observed value.
    pub records: Vec<(RecordKey, f64, ProfileValue)>,
    /// Records in the window the observed data hold as missing or excluded, on both sides left out.
    pub missing: usize,
    pub excluded: usize,
}

struct Dose {
    time: f64,
    nominal: Option<f64>,
    amount: Option<f64>,
    route: Route,
}

fn doses_of(subject: &mantra_data::SubjectEvents) -> Result<Vec<Dose>, String> {
    let mut doses: Vec<Dose> = Vec::new();
    for r in &subject.events {
        let (amount, route) = match &r.event {
            EventKind::Dose {
                administration,
                amount,
                rate,
                duration,
                ..
            } => {
                let amount = amount.or(match (rate, duration) {
                    (Some(rate), Some(d)) => Some(rate * d),
                    _ => None,
                });
                let route = match administration {
                    DoseAdministration::Extravascular => Route::Extravascular,
                    DoseAdministration::Iv => match (duration, rate, amount) {
                        (Some(d), _, _) => Route::IvInfusion { duration: *d },
                        (None, Some(rate), Some(a)) => Route::IvInfusion { duration: a / rate },
                        _ => Route::IvBolus,
                    },
                };
                (amount, route)
            }
            EventKind::BolusDose { amount } => (Some(*amount), Route::IvBolus),
            EventKind::ExtravascularDose { amount } => (Some(*amount), Route::Extravascular),
            EventKind::InfusionStart { .. } => {
                return Err(format!(
                    "subject {} source row {}: a legacy infusion record carries no amount; an NCA \
                     profile needs the dose as a `dose` record",
                    subject.subject.0, r.source_row
                ))
            }
            _ => continue,
        };
        match doses.last_mut() {
            // Records of one dose time make one dose.
            Some(last) if last.time == r.time => {
                if last.route != route {
                    return Err(format!(
                        "subject {} at time {}: doses of different routes at one time make no NCA profile",
                        subject.subject.0, r.time
                    ));
                }
                last.amount = match (last.amount, amount) {
                    (Some(a), Some(b)) => Some(a + b),
                    _ => None,
                };
            }
            _ => doses.push(Dose {
                time: r.time,
                nominal: r.nominal_time,
                amount,
                route,
            }),
        }
    }
    Ok(doses)
}

/// The observed profiles of `endpoint` (`first_endpoint` is the one a record naming none belongs
/// to) under `request`.
pub fn profiles(
    population: &SegmentedPopulation,
    endpoint: &str,
    first_endpoint: &str,
    request: &NcaCheckRequest,
) -> Result<Vec<Profile>, String> {
    let mut out = Vec::new();
    for subject in &population.subjects {
        let doses = doses_of(subject)?;
        let chosen: Vec<usize> = match request.profiles.doses {
            _ if doses.is_empty() => vec![],
            DoseSelection::First => vec![0],
            DoseSelection::Last => vec![doses.len() - 1],
            DoseSelection::Each => (0..doses.len()).collect(),
        };
        for k in chosen {
            let dose = &doses[k];
            let next = doses.get(k + 1).map(|d| d.time);
            // The window `[dose, end)`, or `[dose, end]` where `inclusive`.
            let (end, inclusive) = match request.profiles.end {
                ProfileEnd::NextDose => (next.unwrap_or(f64::INFINITY), false),
                ProfileEnd::LastRecord => (f64::INFINITY, false),
                ProfileEnd::Duration { length } => match next {
                    Some(n) if n <= dose.time + length => (n, false),
                    _ => (dose.time + length, true),
                },
            };
            let mut profile = Profile {
                id: format!("{}#{}", subject.subject.0, k + 1),
                subject: subject.subject.0.clone(),
                dose_index: k + 1,
                dose_time: dose.time,
                dose_amount: dose.amount,
                route: dose.route,
                records: Vec::new(),
                missing: 0,
                excluded: 0,
            };
            for r in &subject.events {
                if !(r.time >= dose.time && (r.time < end || (inclusive && r.time == end))) {
                    continue;
                }
                let record_endpoint = r
                    .endpoint
                    .as_ref()
                    .map(|e| e.0.as_str())
                    .unwrap_or(first_endpoint);
                let value = match &r.event {
                    EventKind::Observation { value } => ProfileValue::Value(*value),
                    EventKind::CensoredObservation {
                        direction, lloq, ..
                    } => match direction {
                        mantra_data::CensoringDirection::Left => ProfileValue::Below { lloq: *lloq },
                        _ => {
                            if record_endpoint == endpoint {
                                return Err(format!(
                                    "subject {} source row {}: a {direction:?}-censored record has no NCA \
                                     treatment (only below-limit records do)",
                                    subject.subject.0, r.source_row
                                ));
                            }
                            continue;
                        }
                    },
                    EventKind::MissingObservation => {
                        if record_endpoint == endpoint {
                            profile.missing += 1;
                        }
                        continue;
                    }
                    EventKind::ExcludedObservation { .. } => {
                        if record_endpoint == endpoint {
                            profile.excluded += 1;
                        }
                        continue;
                    }
                    EventKind::AggregateObservation { .. } if record_endpoint == endpoint => {
                        return Err(format!(
                            "subject {} source row {}: an aggregate record summarizes a sample and is no point \
                             of a concentration profile",
                            subject.subject.0, r.source_row
                        ))
                    }
                    _ => continue,
                };
                if record_endpoint != endpoint {
                    continue;
                }
                let time = match request.time {
                    NcaTime::Actual => r.time - dose.time,
                    NcaTime::Nominal => match (r.nominal_time, dose.nominal) {
                        (Some(t), Some(d)) => t - d,
                        (None, _) => {
                            return Err(format!(
                                "subject {} source row {}: the record has no nominal_time and the check reads \
                                 nominal times",
                                subject.subject.0, r.source_row
                            ))
                        }
                        (_, None) => {
                            return Err(format!(
                                "subject {}: the dose at time {} has no nominal_time and the check reads nominal times",
                                subject.subject.0, dose.time
                            ))
                        }
                    },
                };
                profile.records.push((
                    (
                        subject.subject.0.clone(),
                        r.source_row,
                        endpoint.to_string(),
                    ),
                    time,
                    value,
                ));
            }
            if !profile.records.is_empty() {
                out.push(profile);
            }
        }
    }
    Ok(out)
}

/// What the below-limit rule did to a profile.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BlqCounts {
    pub predose: usize,
    pub postdose: usize,
    pub terminal: usize,
    pub substituted: usize,
    pub excluded: usize,
}

/// A profile's samples after the below-limit rule, or why it has none.
#[derive(Debug, Clone, PartialEq)]
pub struct Treated {
    pub samples: Result<Vec<(f64, f64)>, String>,
    pub blq: BlqCounts,
}

/// Apply `rule` to `values` (time after dose, value), in time order.
pub fn treat(values: &[(f64, ProfileValue)], rule: &BlqRule) -> Treated {
    let mut blq = BlqCounts::default();
    let mut sorted: Vec<(f64, ProfileValue)> = values.to_vec();
    sorted.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    if sorted.iter().any(|v| matches!(v.1, ProfileValue::Above)) {
        return Treated {
            samples: Err("above_upper_limit".into()),
            blq,
        };
    }
    if sorted.windows(2).any(|w| w[0].0 == w[1].0) {
        return Treated {
            samples: Err("duplicate_times".into()),
            blq,
        };
    }
    let quantifiable_after: Vec<bool> = {
        let mut seen = false;
        let mut out = vec![false; sorted.len()];
        for i in (0..sorted.len()).rev() {
            out[i] = seen;
            seen |= matches!(sorted[i].1, ProfileValue::Value(_));
        }
        out
    };
    let mut samples = Vec::with_capacity(sorted.len());
    for (i, (t, v)) in sorted.iter().enumerate() {
        match v {
            ProfileValue::Value(y) => samples.push((*t, *y)),
            ProfileValue::Below { lloq } => {
                let treatment = if *t <= 0.0 {
                    blq.predose += 1;
                    rule.predose
                } else if !quantifiable_after[i] {
                    blq.terminal += 1;
                    rule.terminal
                } else {
                    blq.postdose += 1;
                    rule.postdose
                };
                let limit = || {
                    lloq.filter(|l| l.is_finite() && *l >= 0.0)
                        .ok_or_else(|| "below_limit_without_limit".to_string())
                };
                let value = match treatment {
                    BlqTreatment::Exclude => {
                        blq.excluded += 1;
                        continue;
                    }
                    BlqTreatment::Zero => 0.0,
                    BlqTreatment::HalfLloq => match limit() {
                        Ok(l) => l / 2.0,
                        Err(e) => {
                            return Treated {
                                samples: Err(e),
                                blq,
                            }
                        }
                    },
                    BlqTreatment::LloqOverSqrt2 => match limit() {
                        Ok(l) => l / 2f64.sqrt(),
                        Err(e) => {
                            return Treated {
                                samples: Err(e),
                                blq,
                            }
                        }
                    },
                };
                blq.substituted += 1;
                samples.push((*t, value));
            }
            ProfileValue::Above => unreachable!("refused above"),
        }
    }
    Treated {
        samples: Ok(samples),
        blq,
    }
}

/// One metric of one profile.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MetricValue {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<f64>,
    /// `ok`, or why the profile has no value.
    pub status: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub flags: Vec<String>,
}

impl MetricValue {
    pub fn not_estimable(reason: impl Into<String>) -> Self {
        Self {
            value: None,
            status: reason.into(),
            flags: Vec::new(),
        }
    }
}

/// MANTRA's value of `metric` on a treated profile.
pub fn mantra_metric(
    metric: NcaMetric,
    samples: &[(f64, f64)],
    route: Route,
    interpolation: SampleInterpolation,
) -> MetricValue {
    use sampled_profile as sp;
    let read = |v: sp::SampledValue, time: bool| {
        if v.status != sp::MetricStatus::Ok {
            return MetricValue::not_estimable(v.reason);
        }
        MetricValue {
            value: if time { v.time } else { v.value },
            status: "ok".into(),
            flags: Vec::new(),
        }
    };
    match metric {
        NcaMetric::Cmax => read(sp::maximum(samples), false),
        NcaMetric::Tmax => read(sp::maximum(samples), true),
        NcaMetric::Cmin => read(sp::minimum(samples), false),
        NcaMetric::Tmin => read(sp::minimum(samples), true),
        NcaMetric::Clast => read(sp::last_positive(samples), false),
        NcaMetric::Tlast => read(sp::last_positive(samples), true),
        NcaMetric::Auclast => {
            let last = sp::last_positive(samples);
            let Some(tlast) = last.time.filter(|_| last.status == sp::MetricStatus::Ok) else {
                return read(last, false);
            };
            let to_last: Vec<(f64, f64)> =
                samples.iter().copied().filter(|s| s.0 <= tlast).collect();
            let mut out = if to_last.len() == 1 {
                // One positive sample and nothing before it: no area.
                MetricValue::not_estimable("one_sample_to_tlast")
            } else {
                read(sp::area(&to_last, interpolation), false)
            };
            if route == Route::IvBolus && samples.first().is_some_and(|s| s.0 > 0.0) {
                out.flags.push("leading_area_missing".into());
            }
            out
        }
        other => MetricValue::not_estimable(format!("MANTRA does not compute {}", other.token())),
    }
}

/// A statistic of one side (the observed profiles, or one replicate's).
pub fn statistic(
    values: &[f64],
    statistic: &Statistic,
    quantile_type: QuantileType,
    minimum: usize,
) -> Result<f64, String> {
    if values.len() < minimum {
        return Err(format!(
            "{} estimable profiles, fewer than {minimum}",
            values.len()
        ));
    }
    let n = values.len() as f64;
    match statistic {
        Statistic::Quantile { probability } => {
            let mut v = values.to_vec();
            v.sort_by(|a, b| a.partial_cmp(b).expect("finite values"));
            quantile_sorted(&v, *probability, quantile_type).ok_or_else(|| "no values".into())
        }
        Statistic::Mean => Ok(values.iter().sum::<f64>() / n),
        Statistic::GeometricMean => {
            if values.iter().any(|v| *v <= 0.0) {
                return Err("a value not positive".into());
            }
            Ok(math::exp(
                values.iter().map(|v| math::ln(*v)).sum::<f64>() / n,
            ))
        }
    }
}

/// The observed statistic's place among the replicates': the fraction below, ties counting half.
pub fn percentile_of(observed: f64, replicates: &[f64]) -> Option<f64> {
    if replicates.is_empty() {
        return None;
    }
    let below = replicates.iter().filter(|v| **v < observed).count() as f64;
    let ties = replicates.iter().filter(|v| **v == observed).count() as f64;
    Some((below + 0.5 * ties) / replicates.len() as f64)
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ObservedStatistic {
    pub statistic: Statistic,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub undefined: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SimulatedStatistic {
    pub statistic: Statistic,
    /// Each replicate's statistic, in replicate order; none where it was undefined.
    pub replicate_values: Vec<Option<f64>>,
    pub defined_replicates: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub median: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lower: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub upper: Option<f64>,
    /// The observed statistic's place among the defined replicates' (ties counting half).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observed_percentile: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ProfileCheck {
    pub profile: String,
    pub observed: MetricValue,
    /// Replicates in which the profile had a value.
    pub defined_replicates: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub median: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lower: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub upper: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub percentile: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MetricCheck {
    pub metric: NcaMetric,
    pub provider: Provider,
    pub observed_estimable: usize,
    /// Observed profiles without a value, by reason.
    pub observed_not_estimable: BTreeMap<String, usize>,
    pub observed: Vec<ObservedStatistic>,
    /// Simulated profiles without a value, by reason, over every replicate.
    pub simulated_not_estimable: BTreeMap<String, usize>,
    /// The fewest and most estimable profiles of a replicate.
    pub simulated_estimable_range: [usize; 2],
    pub simulated: Vec<SimulatedStatistic>,
    pub profiles: Vec<ProfileCheck>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ProfileSummary {
    pub id: String,
    pub subject: String,
    pub dose_index: usize,
    pub dose_time: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dose_amount: Option<f64>,
    pub route: Route,
    pub records: usize,
    /// What the below-limit rule did to the observed profile.
    pub blq: BlqCounts,
    pub missing: usize,
    pub excluded: usize,
}

/// What ran a provider.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ProviderRecord {
    pub provider: Provider,
    /// The tool and version (`mantra 0.x`, `opnca 0.1.4`).
    pub version: String,
    /// What the provider was asked: for opnca the arguments it was run with.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub arguments: Vec<String>,
    /// `sha256:` of the profile table handed to the provider.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_digest: Option<String>,
    /// The provider's own digests of its plan and input, where it reports them.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub reported: BTreeMap<String, String>,
}

/// `mantra.nca-check-summary/v1alpha1`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(title = "mantra NCA check summary")]
pub struct NcaCheckSummary {
    pub schema_version: String,
    pub request: NcaCheckRequest,
    pub request_digest: String,
    pub endpoint: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub time_unit: Option<String>,
    pub replicates: usize,
    pub profiles: Vec<ProfileSummary>,
    /// Profile-replicates the simulation has no value for at some record (a failed subject).
    pub absent_simulated_profiles: usize,
    pub metrics: Vec<MetricCheck>,
    pub providers: Vec<ProviderRecord>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub notes: Vec<String>,
    #[serde(default)]
    pub sources: BTreeMap<String, String>,
}

/// One profile in one replicate (replicate `None` is the observed one), ready for a provider.
#[derive(Debug, Clone, PartialEq)]
pub struct ProfileInstance {
    pub profile: usize,
    pub replicate: Option<usize>,
    pub samples: Result<Vec<(f64, f64)>, String>,
}

/// The profile instances of the check: every observed profile, then each again in each replicate.
pub fn instances(
    profiles: &[Profile],
    simulated: &BTreeMap<RecordKey, Vec<SimulatedValue>>,
    replicates: usize,
    request: &NcaCheckRequest,
) -> Result<(Vec<ProfileInstance>, Vec<BlqCounts>, usize), String> {
    let mut out = Vec::new();
    let mut observed_blq = Vec::new();
    for (i, p) in profiles.iter().enumerate() {
        let values: Vec<(f64, ProfileValue)> = p.records.iter().map(|r| (r.1, r.2)).collect();
        let treated = treat(&values, &request.blq);
        observed_blq.push(treated.blq);
        out.push(ProfileInstance {
            profile: i,
            replicate: None,
            samples: treated.samples,
        });
    }
    let mut absent = 0usize;
    for r in 0..replicates {
        for (i, p) in profiles.iter().enumerate() {
            let mut values = Vec::with_capacity(p.records.len());
            let mut missing = false;
            for (key, t, observed) in &p.records {
                let own_lloq = match observed {
                    ProfileValue::Below { lloq } => *lloq,
                    _ => None,
                };
                let v = simulated
                    .get(key)
                    .map(|v| v[r])
                    .unwrap_or(SimulatedValue::Absent);
                values.push((
                    *t,
                    match v {
                        SimulatedValue::Value(y) => match request.simulated_lloq {
                            Some(l) if y < l => ProfileValue::Below { lloq: Some(l) },
                            _ => ProfileValue::Value(y),
                        },
                        SimulatedValue::Censored => ProfileValue::Below {
                            lloq: own_lloq.or(request.simulated_lloq),
                        },
                        SimulatedValue::CensoredAbove | SimulatedValue::CensoredAt(_) => {
                            ProfileValue::Above
                        }
                        // An NCA check reads no terminal event and no derived series:
                        // `Unfollowed` and `Undefined` are never drawn here.
                        SimulatedValue::Absent
                        | SimulatedValue::Unfollowed
                        | SimulatedValue::Undefined => {
                            missing = true;
                            break;
                        }
                    },
                ));
            }
            let samples = if missing {
                if request.failure_policy == FailurePolicy::Refuse {
                    return Err(format!(
                        "profile {} has no simulated value in replicate {r} and the failure policy refuses",
                        p.id
                    ));
                }
                absent += 1;
                Err("simulation_absent".to_string())
            } else {
                treat(&values, &request.blq).samples
            };
            out.push(ProfileInstance {
                profile: i,
                replicate: Some(r),
                samples,
            });
        }
    }
    Ok((out, observed_blq, absent))
}

fn interval_of(values: &[f64], level: f64, kind: QuantileType) -> [Option<f64>; 3] {
    let mut v = values.to_vec();
    v.sort_by(|a, b| a.partial_cmp(b).expect("finite"));
    let lo = (1.0 - level) / 2.0;
    [
        quantile_sorted(&v, 0.5, kind),
        quantile_sorted(&v, lo, kind),
        quantile_sorted(&v, 1.0 - lo, kind),
    ]
}

/// The check of one metric from its values on every instance (indexed as [`instances`] orders
/// them).
pub fn metric_check(
    metric: MetricRequest,
    profiles: &[Profile],
    replicates: usize,
    values: &[MetricValue],
    request: &NcaCheckRequest,
) -> MetricCheck {
    let n = profiles.len();
    let observed = &values[..n];
    let mut observed_not_estimable = BTreeMap::new();
    let observed_values: Vec<f64> = observed
        .iter()
        .filter_map(|v| {
            if v.value.is_none() {
                *observed_not_estimable.entry(v.status.clone()).or_insert(0) += 1;
            }
            v.value
        })
        .collect();
    let mut simulated_not_estimable = BTreeMap::new();
    let mut per_replicate: Vec<Vec<f64>> = Vec::with_capacity(replicates);
    for r in 0..replicates {
        let slice = &values[n * (r + 1)..n * (r + 2)];
        per_replicate.push(
            slice
                .iter()
                .filter_map(|v| {
                    if v.value.is_none() {
                        *simulated_not_estimable.entry(v.status.clone()).or_insert(0) += 1;
                    }
                    v.value
                })
                .collect(),
        );
    }
    let counts: Vec<usize> = per_replicate.iter().map(Vec::len).collect();
    let range = [
        counts.iter().copied().min().unwrap_or(0),
        counts.iter().copied().max().unwrap_or(0),
    ];
    let mut observed_stats = Vec::new();
    let mut simulated_stats = Vec::new();
    for s in &request.statistics {
        let geometric_of_time = matches!(s, Statistic::GeometricMean) && metric.metric.is_time();
        let obs = if geometric_of_time {
            Err("a geometric mean of a time is not formed".to_string())
        } else {
            statistic(
                &observed_values,
                s,
                request.quantile_type,
                request.minimum_profiles,
            )
        };
        let replicate_values: Vec<Option<f64>> = per_replicate
            .iter()
            .map(|v| {
                (!geometric_of_time)
                    .then(|| statistic(v, s, request.quantile_type, request.minimum_profiles).ok())
                    .flatten()
            })
            .collect();
        let defined: Vec<f64> = replicate_values.iter().flatten().copied().collect();
        let [median, lower, upper] = interval_of(&defined, request.interval, request.quantile_type);
        simulated_stats.push(SimulatedStatistic {
            statistic: *s,
            defined_replicates: defined.len(),
            median,
            lower,
            upper,
            observed_percentile: obs.as_ref().ok().and_then(|o| percentile_of(*o, &defined)),
            replicate_values,
        });
        observed_stats.push(match obs {
            Ok(v) => ObservedStatistic {
                statistic: *s,
                value: Some(v),
                undefined: None,
            },
            Err(e) => ObservedStatistic {
                statistic: *s,
                value: None,
                undefined: Some(e),
            },
        });
    }
    let profile_checks = (0..n)
        .map(|i| {
            let sims: Vec<f64> = (0..replicates)
                .filter_map(|r| values[n * (r + 1) + i].value)
                .collect();
            let [median, lower, upper] =
                interval_of(&sims, request.interval, request.quantile_type);
            ProfileCheck {
                profile: profiles[i].id.clone(),
                observed: observed[i].clone(),
                defined_replicates: sims.len(),
                median,
                lower,
                upper,
                percentile: observed[i].value.and_then(|o| percentile_of(o, &sims)),
            }
        })
        .collect();
    MetricCheck {
        metric: metric.metric,
        provider: metric.provider,
        observed_estimable: observed_values.len(),
        observed_not_estimable,
        observed: observed_stats,
        simulated_not_estimable,
        simulated_estimable_range: range,
        simulated: simulated_stats,
        profiles: profile_checks,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rule(t: BlqTreatment) -> BlqRule {
        BlqRule {
            predose: BlqTreatment::Zero,
            postdose: t,
            terminal: BlqTreatment::Exclude,
        }
    }

    #[test]
    fn below_limit_values_are_treated_by_position() {
        let below = ProfileValue::Below { lloq: Some(0.2) };
        let values = [
            (0.0, below),
            (1.0, ProfileValue::Value(3.0)),
            (2.0, below),
            (4.0, ProfileValue::Value(1.0)),
            (8.0, below),
            (12.0, below),
        ];
        let t = treat(&values, &rule(BlqTreatment::HalfLloq));
        assert_eq!(
            t.samples.unwrap(),
            vec![(0.0, 0.0), (1.0, 3.0), (2.0, 0.1), (4.0, 1.0)]
        );
        assert_eq!(
            t.blq,
            BlqCounts {
                predose: 1,
                postdose: 1,
                terminal: 2,
                substituted: 2,
                excluded: 2
            }
        );
        let t = treat(&values, &rule(BlqTreatment::Exclude));
        assert_eq!(t.samples.unwrap().len(), 3);
        let no_limit = [
            (1.0, ProfileValue::Value(1.0)),
            (2.0, ProfileValue::Below { lloq: None }),
            (3.0, ProfileValue::Value(1.0)),
        ];
        assert_eq!(
            treat(&no_limit, &rule(BlqTreatment::HalfLloq)).samples,
            Err("below_limit_without_limit".into())
        );
        let duplicate = [
            (1.0, ProfileValue::Value(1.0)),
            (1.0, ProfileValue::Value(2.0)),
        ];
        assert_eq!(
            treat(&duplicate, &rule(BlqTreatment::Zero)).samples,
            Err("duplicate_times".into())
        );
    }

    #[test]
    fn auclast_stops_at_the_last_positive_sample() {
        let s = [(0.0, 0.0), (1.0, 4.0), (2.0, 2.0), (4.0, 0.0)];
        let auc = mantra_metric(
            NcaMetric::Auclast,
            &s,
            Route::Extravascular,
            SampleInterpolation::LinearTrapezoid,
        );
        assert_eq!(auc.value, Some(2.0 + 3.0));
        let iv = mantra_metric(
            NcaMetric::Auclast,
            &s[1..],
            Route::IvBolus,
            SampleInterpolation::LinearTrapezoid,
        );
        assert_eq!(iv.flags, vec!["leading_area_missing".to_string()]);
    }

    #[test]
    fn statistics_keep_their_denominators() {
        assert_eq!(
            statistic(&[1.0, 2.0], &Statistic::Mean, QuantileType::Type7, 3),
            Err("2 estimable profiles, fewer than 3".into())
        );
        assert!(statistic(
            &[1.0, -1.0],
            &Statistic::GeometricMean,
            QuantileType::Type7,
            1
        )
        .is_err());
        let g = statistic(
            &[1.0, 4.0],
            &Statistic::GeometricMean,
            QuantileType::Type7,
            1,
        )
        .unwrap();
        assert!((g - 2.0).abs() < 1e-15);
        assert_eq!(percentile_of(2.0, &[1.0, 2.0, 3.0, 4.0]), Some(0.375));
    }
}
