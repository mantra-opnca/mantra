//! State-occupancy checks of a hidden-Markov chain (issue #405; `docs/vpc.md`, "Hidden-Markov
//! states"): the share of a bin's visits in each latent state, the observed records decoded at the
//! fitted parameters and each subject's conditional mode, against the same share in each replicate.
//!
//! A replicate's side is one of two declared comparisons, never chosen for the caller:
//!
//! * `decoded_replicates`: each replicate's records decoded exactly as the observed ones are (the
//!   fitted parameters, that replicate subject's own conditional mode, the same rule), so both
//!   sides are decodings and differ only by what the model predicts of the records.
//! * `drawn_paths`: each replicate's drawn latent path, the states the simulation drew. The
//!   observed side is still a decoding, which is pulled toward the states the records favour, so
//!   the two sides differ even where the model is right; the summary says so.
//!
//! A visit is one step of the chain: one scored record of an endpoint with its own chain, or the
//! present members' records at one time of a shared chain (issue #386), counted once. A censored
//! record is a step, as it is in the likelihood; a missing or excluded record takes none. A
//! replicate subject whose simulation, mode search or decoding failed has no visits in that
//! replicate: they are counted absent and the subject is named, never dropped.

use crate::vpc::{
    bin_of, digest, edges_of, quantile_of, sorted, Binning, ExcludedRecord, FailurePolicy,
    Stratify, XVariable,
};
use mantra_engine::hidden_markov_decoding::SubjectDecoding;
use mantra_types::quantile::QuantileType;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const STATE_OCCUPANCY_VPC_REQUEST_SCHEMA: &str = "mantra.state-occupancy-vpc-request/v1alpha1";
pub const STATE_OCCUPANCY_VPC_SUMMARY_SCHEMA: &str = "mantra.state-occupancy-vpc-summary/v1alpha1";

/// What each replicate's states are.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum OccupancyComparison {
    /// Each replicate's records decoded as the observed records are: at the fitted parameters,
    /// each replicate subject's own conditional mode, under the same decoding rule.
    DecodedReplicates,
    /// Each replicate's drawn latent path. The observed side is a decoding, so the two sides
    /// differ even under the right model: a decoding is pulled toward the states the records
    /// favour.
    DrawnPaths,
}

impl OccupancyComparison {
    pub fn description(self) -> &'static str {
        match self {
            Self::DecodedReplicates => {
                "decoded replicates: the states are never observed, so each replicate's records \
                 are decoded exactly as the observed records are (fitted parameters, the replicate \
                 subject's own conditional mode, the same rule)"
            }
            Self::DrawnPaths => {
                "drawn paths: each replicate's states are the path its simulation drew, while the \
                 data's side is decoded from the observed records (the states themselves are never \
                 observed); a decoding is pulled toward the states the records favour, so the two \
                 sides differ even where the model is right"
            }
        }
    }
}

/// How a visit's state is read from a decoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum DecodedState {
    /// The visit's smoothed probability of each state, `P(s_t | y_1..y_T)`: a bin's occupancy is
    /// the sum over its visits.
    Smoothed,
    /// The state on the most probable whole path (Viterbi), counted.
    Viterbi,
}

/// `mantra.state-occupancy-vpc-request/v1alpha1`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(title = "mantra state-occupancy VPC request")]
pub struct StateOccupancyVpcRequest {
    /// Always `mantra.state-occupancy-vpc-request/v1alpha1`.
    pub schema_version: String,
    /// The chain checked: an endpoint with its own `hidden_markov_likelihood`, or a shared
    /// chain's id; required where the model has more than one chain.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chain: Option<String>,
    /// What each replicate's states are. Required: the two answer different questions.
    pub comparison: OccupancyComparison,
    /// How a visit's state is read from a decoding, on the observed side and, under
    /// `decoded_replicates`, in every replicate. Required.
    pub decoding: DecodedState,
    /// The x axis: `time`, or `time_after_dose` (a visit with no dose at or before it is
    /// excluded by name).
    pub x: XVariable,
    /// Edges, equal-count or distinct-x bins of the visits; a binless check is not offered.
    pub binning: Binning,
    /// The sample quantile definition of the interval across replicates and of each bin's x.
    pub quantile_type: QuantileType,
    /// The level of the interval of each simulated share across replicates, in (0, 1).
    pub interval: f64,
    /// Strata by a subject's baseline covariate, in the declaration's order; absent, every visit
    /// is in one stratum.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stratify: Option<Stratify>,
    /// Fewer visits on a side leave that side's shares undefined. At least one.
    pub minimum_visits: usize,
    /// What the simulations assume of dosing, sampling and dropout, printed on the figure.
    /// Required.
    pub design_assumptions: String,
    /// What an absent replicate visit does: `keep_in_denominator` leaves it out of that
    /// replicate's shares and counts it, `refuse` refuses the check.
    pub failure_policy: FailurePolicy,
}

impl StateOccupancyVpcRequest {
    pub fn problems(&self) -> Vec<String> {
        let mut out = Vec::new();
        if self.schema_version != STATE_OCCUPANCY_VPC_REQUEST_SCHEMA {
            out.push(format!(
                "schema_version: expected {STATE_OCCUPANCY_VPC_REQUEST_SCHEMA}, found {}",
                self.schema_version
            ));
        }
        match &self.binning {
            Binning::Binless { .. } => out.push(
                "binning: a state-occupancy check bins its visits (edges, equal_count or distinct_x)"
                    .into(),
            ),
            Binning::Edges { edges, .. } => {
                if edges.len() < 2
                    || edges
                        .windows(2)
                        .any(|w| w[1].partial_cmp(&w[0]) != Some(std::cmp::Ordering::Greater))
                {
                    out.push("binning.edges: at least two strictly increasing edges".into());
                }
            }
            Binning::EqualCount { bins: 0 } => out.push("binning.bins: at least one bin".into()),
            Binning::EqualCount { .. } | Binning::DistinctX { .. } => {}
        }
        if !(self.interval > 0.0 && self.interval < 1.0) {
            out.push(format!("interval: {} is not in (0, 1)", self.interval));
        }
        if self.minimum_visits == 0 {
            out.push("minimum_visits: at least one".into());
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

/// One visit of the chain: its subject and time, the records it is made of (source row and
/// endpoint), and its occupancy (a probability per state, or one state counted).
#[derive(Debug, Clone, PartialEq)]
pub struct Visit {
    pub subject: String,
    pub time: f64,
    pub records: Vec<(usize, String)>,
    pub occupancy: Vec<f64>,
}

/// A replicate's visit: its occupancy, or absent with the reason.
#[derive(Debug, Clone, PartialEq)]
pub enum ReplicateVisit {
    Present(Vec<f64>),
    Absent,
}

/// The visits of one subject's decoding, in time order: records at one time are one visit (a
/// shared chain's members), each record's endpoint the decoding's own or `endpoint` for a chain of
/// one endpoint.
pub fn visits_of(
    subject: &str,
    decoding: &SubjectDecoding,
    states: &[String],
    rule: DecodedState,
    endpoint: &str,
) -> Result<Vec<Visit>, String> {
    let mut visits: Vec<Visit> = Vec::new();
    for record in &decoding.records {
        let occupancy = match rule {
            DecodedState::Smoothed => record.smoothed.clone(),
            DecodedState::Viterbi => {
                let at = states
                    .iter()
                    .position(|s| *s == record.viterbi.0)
                    .ok_or_else(|| {
                        format!(
                            "the decoding names a state `{}` the chain does not declare",
                            record.viterbi.0
                        )
                    })?;
                let mut v = vec![0.0; states.len()];
                v[at] = 1.0;
                v
            }
        };
        let key = (
            record.source_row,
            record
                .endpoint
                .as_ref()
                .map_or_else(|| endpoint.to_string(), |e| e.0.clone()),
        );
        match visits.last_mut() {
            Some(last) if last.time == record.time => last.records.push(key),
            _ => visits.push(Visit {
                subject: subject.to_string(),
                time: record.time,
                records: vec![key],
                occupancy,
            }),
        }
    }
    Ok(visits)
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct OccupancyBin {
    pub lower: f64,
    pub upper: f64,
    /// The median x of the bin's visits.
    pub x: f64,
    pub visits: usize,
    /// The visits' summed occupancy of each state as decoded from the observed records, in
    /// declared state order: an expected count under `smoothed`, a count under `viterbi`. The
    /// states are never observed; this is a decoding at the fitted parameters.
    pub decoded_occupancy: Vec<f64>,
    /// Each state's share of the bin's visits, decoded from the observed records and across
    /// replicates.
    pub shares: Vec<StateShare>,
    /// Replicate visits the bin should have had over every replicate, and of those the absent
    /// ones.
    pub simulated_expected: usize,
    pub simulated_absent: usize,
}

/// One state's share of a bin's visits.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct StateShare {
    pub state: String,
    /// The share decoded from the observed records (absent below `minimum_visits`): an inference
    /// about the latent state, not an observation of it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decoded: Option<f64>,
    /// The replicates' shares, decoded or drawn as `comparison` declares.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub median: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lower: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub upper: Option<f64>,
    /// Replicates with at least `minimum_visits` visits in the bin.
    pub defined_replicates: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct OccupancyStratum {
    pub name: String,
    pub bins: Vec<OccupancyBin>,
}

/// A replicate subject with no visits in that replicate, and why.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FailedReplicateSubject {
    pub replicate: usize,
    pub subject: String,
    pub reason: String,
}

/// `mantra.state-occupancy-vpc-summary/v1alpha1`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(title = "mantra state-occupancy VPC summary")]
pub struct StateOccupancyVpcSummary {
    pub schema_version: String,
    pub request: StateOccupancyVpcRequest,
    pub request_digest: String,
    /// The chain checked: its endpoint, or the shared chain's id.
    pub chain: String,
    /// The endpoints whose records are the chain's visits.
    pub members: Vec<String>,
    /// The chain's states, in declared order.
    pub states: Vec<String>,
    /// What each replicate's states are, in words.
    pub comparison: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub time_unit: Option<String>,
    pub replicates: usize,
    pub strata: Vec<OccupancyStratum>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub excluded: Vec<ExcludedRecord>,
    /// Replicate subjects with no visits in a replicate, with the reason; their visits are
    /// counted absent.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub failed_replicate_subjects: Vec<FailedReplicateSubject>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub notes: Vec<String>,
    #[serde(default)]
    pub sources: BTreeMap<String, String>,
}

/// What [`summarize`] reads: the observed visits with their x (absent: excluded by name) and
/// stratum, and each visit's state in each replicate, in replicate order.
pub struct OccupancyInputs<'a> {
    pub visits: &'a [Visit],
    pub x: &'a [Option<f64>],
    pub strata: &'a [String],
    pub replicate_visits: &'a [Vec<ReplicateVisit>],
    pub replicates: usize,
}

/// The state-occupancy check of `chain`'s visits.
pub fn summarize(
    request: &StateOccupancyVpcRequest,
    chain: &str,
    members: Vec<String>,
    states: &[String],
    inputs: &OccupancyInputs,
) -> Result<StateOccupancyVpcSummary, String> {
    let problems = request.problems();
    if !problems.is_empty() {
        return Err(format!(
            "the state-occupancy VPC request is invalid: {}",
            problems.join("; ")
        ));
    }
    if inputs.visits.is_empty() {
        return Err(format!("the chain `{chain}` has no scored visit to check"));
    }
    let k = states.len();
    let lower_p = (1.0 - request.interval) / 2.0;
    let mut excluded = Vec::new();
    let mut kept: Vec<usize> = Vec::new();
    for (i, visit) in inputs.visits.iter().enumerate() {
        if inputs.x[i].is_some() {
            kept.push(i);
        } else {
            excluded.push(ExcludedRecord {
                subject: visit.subject.clone(),
                source_row: visit.records[0].0,
                reason: "no dose at or before the visit (time after dose)".into(),
            });
        }
    }
    let mut names: Vec<String> = Vec::new();
    for &i in &kept {
        if !names.contains(&inputs.strata[i]) {
            names.push(inputs.strata[i].clone());
        }
    }
    let names = crate::vpc::order_strata(request.stratify.as_ref(), names);
    let mut strata = Vec::new();
    let mut absent_total = 0usize;
    for name in &names {
        let in_stratum: Vec<usize> = kept
            .iter()
            .copied()
            .filter(|&i| inputs.strata[i] == *name)
            .collect();
        let xs: Vec<f64> = in_stratum.iter().map(|&i| inputs.x[i].unwrap()).collect();
        let (edges, closed, distinct) = edges_of(&request.binning, &xs, request.quantile_type)?;
        let bin_count = if distinct {
            edges.len()
        } else {
            edges.len().saturating_sub(1)
        };
        let mut members_of: Vec<Vec<usize>> = vec![Vec::new(); bin_count];
        for &i in &in_stratum {
            match bin_of(inputs.x[i].unwrap(), &edges, closed, distinct) {
                Some(b) => members_of[b].push(i),
                None => excluded.push(ExcludedRecord {
                    subject: inputs.visits[i].subject.clone(),
                    source_row: inputs.visits[i].records[0].0,
                    reason: "outside the declared bin edges".into(),
                }),
            }
        }
        let mut bins = Vec::new();
        for (b, visits) in members_of.iter().enumerate() {
            let (lower, upper) = if distinct {
                (edges[b], edges[b])
            } else {
                (edges[b], edges[b + 1])
            };
            let x = quantile_of(
                &sorted(visits.iter().map(|&i| inputs.x[i].unwrap()).collect()),
                0.5,
                request.quantile_type,
            )
            .unwrap_or(0.5 * (lower + upper));
            let mut decoded_occupancy = vec![0.0; k];
            for &i in visits {
                for (s, p) in inputs.visits[i].occupancy.iter().enumerate() {
                    decoded_occupancy[s] += p;
                }
            }
            let n = visits.len();
            let mut per_state: Vec<Vec<f64>> = vec![Vec::new(); k];
            let mut absent = 0usize;
            for rep in 0..inputs.replicates {
                let mut occupancy = vec![0.0; k];
                let mut present = 0usize;
                for &i in visits {
                    match &inputs.replicate_visits[i][rep] {
                        ReplicateVisit::Present(o) => {
                            for (s, p) in o.iter().enumerate() {
                                occupancy[s] += p;
                            }
                            present += 1;
                        }
                        ReplicateVisit::Absent => absent += 1,
                    }
                }
                if present >= request.minimum_visits {
                    for (s, o) in occupancy.iter().enumerate() {
                        per_state[s].push(o / present as f64);
                    }
                }
            }
            if absent > 0 && request.failure_policy == FailurePolicy::Refuse {
                return Err(format!(
                    "{absent} replicate visits are absent and the failure policy refuses the check"
                ));
            }
            absent_total += absent;
            let shares = (0..k)
                .map(|s| {
                    let reps = sorted(per_state[s].clone());
                    StateShare {
                        state: states[s].clone(),
                        decoded: (n >= request.minimum_visits)
                            .then(|| decoded_occupancy[s] / n as f64),
                        median: quantile_of(&reps, 0.5, request.quantile_type),
                        lower: quantile_of(&reps, lower_p, request.quantile_type),
                        upper: quantile_of(&reps, 1.0 - lower_p, request.quantile_type),
                        defined_replicates: reps.len(),
                    }
                })
                .collect();
            bins.push(OccupancyBin {
                lower,
                upper,
                x,
                visits: n,
                decoded_occupancy,
                shares,
                simulated_expected: n * inputs.replicates,
                simulated_absent: absent,
            });
        }
        strata.push(OccupancyStratum {
            name: name.clone(),
            bins,
        });
    }
    let mut notes = vec![
        format!("comparison: {}", request.comparison.description()),
        match request.decoding {
            DecodedState::Smoothed => {
                "decoding: each visit's smoothed state probabilities, summed over a bin's visits"
                    .to_string()
            }
            DecodedState::Viterbi => {
                "decoding: each visit's state on the most probable whole path (Viterbi), counted"
                    .to_string()
            }
        },
    ];
    if absent_total > 0 {
        notes.push(format!(
            "{absent_total} replicate visits absent (a failed simulation, mode search or decoding), \
             left out of their replicate's shares and counted"
        ));
    }
    Ok(StateOccupancyVpcSummary {
        schema_version: STATE_OCCUPANCY_VPC_SUMMARY_SCHEMA.into(),
        request: request.clone(),
        request_digest: digest(request),
        chain: chain.into(),
        members,
        states: states.to_vec(),
        comparison: request.comparison.description().into(),
        time_unit: None,
        replicates: inputs.replicates,
        strata,
        excluded,
        failed_replicate_subjects: Vec::new(),
        notes,
        sources: BTreeMap::new(),
    })
}
