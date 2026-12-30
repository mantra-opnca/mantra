//! The declared population objective decomposed into its endpoint data terms and its shared terms
//! (issue #225, `docs/objective-decomposition.md`).
//!
//! A subject's Laplace term is
//!
//! ```text
//! L_i = sum_e D_ie + P_i + 1/2 ln|H_i| - q_i/2 ln 2 pi
//! ```
//!
//! where `D_ie` is endpoint `e`'s conditional data negative log-likelihood **at the joint mode**
//! `eta_hat_i` (every endpoint's records at the one mode all of them determine, never the mode
//! endpoint `e` alone would give), `P_i` is the random-effect prior's and the last two terms are the
//! Laplace correction. The endpoint terms are accumulated by the production carriers that compute
//! the objective (`EndpointTerms`, filled beside each record's addition to the observation term),
//! never by a second scoring pass. The shared terms are named by what they are and the level they
//! are added at, and are never divided among endpoints.
//!
//! The decomposition is exact arithmetic regrouped: its parts sum to the objective up to the
//! rounding of two different summation orders, which [`Reconciliation`] states against a declared
//! bound, `2 gamma_n M` for the `n` additions behind either sum and the sum `M` of the magnitudes
//! they add (Higham's `gamma_n = n eps / (1 - n eps)`).

use crate::{PredictionRecordState, SubjectEvaluation};
use mantra_data::{EventKind, SubjectEvents};
use mantra_model::ExecutableModelPlan;
use mantra_types::{MantraError, ReductionOrder, Result, SemanticId};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// The data terms one production carrier accumulated, per endpoint in declaration order: the
/// summed negative log-likelihood, the records scored and the sum of the magnitudes added (for the
/// reconciliation bound). Empty when the carrier that built it records none, which a
/// decomposition reports as [`UnavailableReason::NotRecorded`] rather than as zeros.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct EndpointTerms {
    pub nll: Vec<f64>,
    pub scored: Vec<usize>,
    pub magnitude: Vec<f64>,
    /// A group-level unit's members' own terms, in member order, whose sum this is.
    pub parts: Vec<EndpointTerms>,
}

impl EndpointTerms {
    pub(crate) fn new(endpoints: usize) -> Self {
        Self {
            nll: vec![0.0; endpoints],
            scored: vec![0; endpoints],
            magnitude: vec![0.0; endpoints],
            parts: Vec::new(),
        }
    }

    /// A carrier that does not record endpoint terms.
    pub(crate) fn unrecorded() -> Self {
        Self::default()
    }

    /// One record's term on `endpoint`.
    pub(crate) fn record(&mut self, endpoint: usize, nll: f64) {
        self.block(endpoint, nll, 1);
    }

    /// A term `records` records contribute together (a hidden-Markov endpoint's forward
    /// marginal).
    pub(crate) fn block(&mut self, endpoint: usize, nll: f64, records: usize) {
        if self.nll.is_empty() {
            return;
        }
        self.nll[endpoint] += nll;
        self.scored[endpoint] += records;
        self.magnitude[endpoint] += nll.abs();
    }

    /// The sum of a group-level unit's members' terms, keeping each as a part.
    pub(crate) fn of_members(endpoints: usize, members: Vec<Self>) -> Self {
        let mut sum = Self::new(endpoints);
        for member in &members {
            sum.absorb(member);
        }
        if !sum.nll.is_empty() {
            sum.parts = members;
        }
        sum
    }

    /// Adds another carrier's terms (a group member's into its unit's).
    fn absorb(&mut self, other: &Self) {
        if other.nll.is_empty() {
            *self = Self::unrecorded();
            return;
        }
        if self.nll.is_empty() {
            return;
        }
        for e in 0..self.nll.len() {
            self.nll[e] += other.nll[e];
            self.scored[e] += other.scored[e];
            self.magnitude[e] += other.magnitude[e];
        }
    }

    fn is_recorded(&self, endpoints: usize) -> bool {
        self.nll.len() == endpoints
    }
}

/// How an endpoint's data term is formed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum EndpointAttribution {
    /// The sum of the endpoint's records' own terms.
    PerRecord,
    /// A `hidden_markov_likelihood`'s forward-algorithm marginal over the endpoint's records: one
    /// term for the endpoint, with no per-record share.
    ForwardMarginal,
}

/// An endpoint's observation-class records by state. `scored` is what the production carrier
/// scored, which is `observed + censored + aggregate` whenever the decomposition is available.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EndpointRecordCounts {
    pub observed: usize,
    pub censored: usize,
    pub aggregate: usize,
    pub missing: usize,
    pub excluded: usize,
    pub scored: usize,
}

impl EndpointRecordCounts {
    fn scorable(&self) -> usize {
        self.observed + self.censored + self.aggregate
    }

    fn add(&mut self, other: &Self) {
        self.observed += other.observed;
        self.censored += other.censored;
        self.aggregate += other.aggregate;
        self.missing += other.missing;
        self.excluded += other.excluded;
        self.scored += other.scored;
    }
}

/// What identifies an endpoint's data across runs: its likelihood declaration and the records it
/// scores. Stamped by the CLI and the fit's closing evaluation, never per trial. Two runs' rows
/// are aligned by it, never by position or display name alone.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EndpointFingerprint {
    /// SHA-256 of the endpoint's canonical likelihood declaration.
    pub likelihood_digest: String,
    /// SHA-256 of the endpoint's observation-class records in (subject, source row) order:
    /// time, state, value, limits, exclusion reason and summary statistics.
    pub records_digest: String,
}

/// One endpoint's conditional data term at the joint mode.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EndpointContribution {
    pub endpoint: SemanticId,
    /// The likelihood kind the endpoint was authored with.
    pub likelihood: String,
    pub attribution: EndpointAttribution,
    pub records: EndpointRecordCounts,
    /// `D_e`, the endpoint's conditional data negative log-likelihood at the joint mode. A
    /// density's term may be negative. Zero for an endpoint with no scored record.
    pub data_nll: f64,
    /// `2 D_e`.
    pub data_ofv: f64,
    /// At population level, the records of subjects whose evaluation failed: in no term, and
    /// counted here rather than dropped. Absent when no subject failed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failed_subject_records: Option<EndpointRecordCounts>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fingerprint: Option<EndpointFingerprint>,
}

/// What a shared (non-endpoint) term is.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum SharedTermKind {
    /// The random-effect prior's negative log density at the mode, fully normalized
    /// (`1/2 x' Sigma^-1 x + 1/2 ln|Sigma| + d/2 ln 2 pi` over the level's blocks).
    RandomEffectPrior,
    /// A FREM subject's observed-covariate term `-ln p(z_O | w)` (issue #212).
    FremCovariateTerm,
    /// `1/2 ln|H| - q/2 ln 2 pi` at the mode, `H` the conditional Hessian over the integrated
    /// random effects.
    LaplaceCorrection,
    /// `LaplaceExpectedCurvatureContinuous`'s correction, `1/2 ln|H_E| - q/2 ln 2 pi`.
    ExpectedCurvatureCorrection,
    /// An adaptive Gauss-Hermite marginal minus the conditional objective at the mode.
    QuadratureCorrection,
    /// `L_i - L_ik = -ln w_k + ln P(k | y_i)`: what a population mixture's marginal adds to the
    /// reference class's own term.
    MixtureMarginalization,
    /// A declared population prior's negative log density (issue #202).
    PopulationPrior,
    /// Under the `origin_population` entry law, the log of every subject's marginal probability of
    /// surviving to entry, which the objective is divided by (issue #401).
    SurvivalToEntry,
}

/// The level a shared term is added at.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum TermLevel {
    Subject,
    Occasion,
    Period,
    Group,
    /// A group-level evaluation unit as a whole (its Laplace correction).
    Unit,
    Population,
}

/// The carrier a structured Laplace correction was read from, where it is not the full-width
/// Hessian at the joint mode.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum CorrectionCarrier {
    /// The arrow form of the washout-truncated Hessian at the block-elimination root.
    BlockEliminationTruncated,
    /// The full-width Hessian at the mode lifted from a screened (shrunk) search.
    ShrunkLiftedMode,
}

/// One shared term.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SharedTerm {
    pub term: SharedTermKind,
    pub level: TermLevel,
    /// The group tier of a group-level prior.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tier: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub carrier: Option<CorrectionCarrier>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nodes_per_dimension: Option<usize>,
    pub nll: f64,
    pub ofv: f64,
    /// The dimension the term is over (a prior's effects, a correction's integrated coordinates).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dimension: Option<usize>,
    /// How many prior blocks or evaluation units the term sums: a group prior's is the number of
    /// groups, never the number of members.
    pub blocks: usize,
}

/// A shared term as an evaluation assembles it, with the magnitude its own additions summed.
#[derive(Debug, Clone)]
pub(crate) struct SharedPart {
    pub term: SharedTerm,
    pub magnitude: f64,
}

impl SharedPart {
    pub(crate) fn new(term: SharedTermKind, level: TermLevel, nll: f64, magnitude: f64) -> Self {
        Self {
            term: SharedTerm {
                term,
                level,
                tier: None,
                carrier: None,
                nodes_per_dimension: None,
                nll,
                ofv: 2.0 * nll,
                dimension: None,
                blocks: 1,
            },
            magnitude: magnitude.max(nll.abs()),
        }
    }

    pub(crate) fn dimension(mut self, dimension: usize) -> Self {
        self.term.dimension = Some(dimension);
        self
    }

    pub(crate) fn blocks(mut self, blocks: usize) -> Self {
        self.term.blocks = blocks;
        self
    }

    pub(crate) fn tier(mut self, tier: usize) -> Self {
        self.term.tier = Some(tier);
        self
    }

    pub(crate) fn carrier(mut self, carrier: CorrectionCarrier) -> Self {
        self.term.carrier = Some(carrier);
        self
    }

    pub(crate) fn nodes(mut self, nodes_per_dimension: usize) -> Self {
        self.term.nodes_per_dimension = Some(nodes_per_dimension);
        self
    }

    /// The Laplace correction `1/2 ln|H| - q/2 ln 2 pi` at `level`.
    pub(crate) fn laplace_correction(level: TermLevel, log_determinant: f64, q: usize) -> Self {
        let constant = 0.5 * q as f64 * mantra_types::math::ln(2.0 * std::f64::consts::PI);
        Self::new(
            SharedTermKind::LaplaceCorrection,
            level,
            0.5 * log_determinant - constant,
            0.5 * log_determinant.abs() + constant,
        )
        .dimension(q)
    }
}

/// What a shared term is summed with across units: its kind, level and qualifiers.
fn key_of(t: &SharedTerm) -> SharedKey {
    (t.term, t.level, t.tier, t.carrier, t.nodes_per_dimension)
}

type SharedKey = (
    SharedTermKind,
    TermLevel,
    Option<usize>,
    Option<CorrectionCarrier>,
    Option<usize>,
);

/// The decomposition's parts against the total they decompose.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Reconciliation {
    /// The endpoint data terms plus the shared terms.
    pub sum_of_terms: f64,
    /// The total minus `sum_of_terms`.
    pub residual: f64,
    /// The additions behind the total and the terms, `n` in the bound.
    pub additions: usize,
    /// The sum of the magnitudes those additions add, `M` in the bound.
    pub magnitude: f64,
    /// The declared bound `2 gamma_n M` on `|residual|` from rounding alone.
    pub tolerance: f64,
    pub within_tolerance: bool,
}

impl Reconciliation {
    pub fn of(total: f64, sum_of_terms: f64, additions: usize, magnitude: f64) -> Self {
        let residual = total - sum_of_terms;
        let tolerance = 2.0 * gamma(additions) * magnitude;
        Self {
            sum_of_terms,
            residual,
            additions,
            magnitude,
            tolerance,
            within_tolerance: residual.abs() <= tolerance,
        }
    }
}

/// Higham's `gamma_n = n eps / (1 - n eps)`: the relative rounding bound of `n` additions.
fn gamma(n: usize) -> f64 {
    let ne = n as f64 * f64::EPSILON;
    ne / (1.0 - ne)
}

/// Why a decomposition is not given.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum UnavailableReason {
    /// The objective is a joint Gaussian law of each subject's records (the first-order,
    /// conditional first-order and prior-moment laws): its covariance couples records across
    /// endpoints, so it has no endpoint terms.
    JointGaussianLaw,
    /// A hidden chain shared by several endpoints (issue #386): its forward marginal over the
    /// members' visits does not factorize by endpoint, so it has no endpoint terms.
    SharedHiddenChain,
    /// The carrier that computed the objective scored a different number of an endpoint's records
    /// than the subject has observed, censored and aggregate records.
    ScoredCountMismatch,
    /// The evaluation path did not record endpoint terms.
    NotRecorded,
    /// A subject's decomposition is unavailable, so the population's is.
    SubjectUnavailable,
}

/// Whether a decomposition is given.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum DecompositionStatus {
    Available,
    Unavailable {
        reason: UnavailableReason,
        detail: String,
    },
}

/// One evaluation unit's (a subject's, or a group-level unit's) term of the objective decomposed.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SubjectObjectiveDecomposition {
    pub status: DecompositionStatus,
    /// The unit's term of the population objective, bit for bit (`laplace_nll`).
    pub objective_nll: f64,
    pub objective_ofv: f64,
    /// The conditional objective at the mode: the endpoint terms, the prior and any FREM term.
    pub conditional_nll: f64,
    /// Every declared endpoint in declaration order, those with no records included.
    pub endpoints: Vec<EndpointContribution>,
    pub shared: Vec<SharedTerm>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reconciliation: Option<Reconciliation>,
    /// A group-level unit's members: each one's endpoint terms and the priors added for it. A
    /// member has no Laplace correction of its own, and its terms are not a term of the
    /// objective: the unit's are.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub members: Vec<MemberTerms>,
}

/// A group-level unit's member's terms.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MemberTerms {
    pub subject: mantra_types::SubjectId,
    pub endpoints: Vec<EndpointContribution>,
    pub shared: Vec<SharedTerm>,
}

/// Assembles a unit's decomposition from the carrier's endpoint terms and the shared parts.
/// `counts` are the unit's records by endpoint and state, from its events.
pub(crate) fn unit_decomposition(
    model: &ExecutableModelPlan,
    counts: &[EndpointRecordCounts],
    terms: &EndpointTerms,
    shared: Vec<SharedPart>,
    conditional_nll: f64,
    objective_nll: f64,
) -> SubjectObjectiveDecomposition {
    let endpoints = model.endpoints.len();
    let contributions = match contributions(model, counts, terms) {
        Ok(contributions) => contributions,
        Err((reason, detail)) => {
            return SubjectObjectiveDecomposition {
                status: DecompositionStatus::Unavailable { reason, detail },
                objective_nll,
                objective_ofv: 2.0 * objective_nll,
                conditional_nll,
                endpoints: Vec::new(),
                shared: Vec::new(),
                reconciliation: None,
                members: Vec::new(),
            }
        }
    };
    let sum_of_terms =
        terms.nll.iter().sum::<f64>() + shared.iter().map(|part| part.term.nll).sum::<f64>();
    let additions = terms.scored.iter().sum::<usize>() + endpoints + 2 * shared.len() + 8;
    let magnitude = terms.magnitude.iter().sum::<f64>()
        + shared.iter().map(|part| part.magnitude).sum::<f64>()
        + objective_nll.abs()
        + conditional_nll.abs();
    SubjectObjectiveDecomposition {
        status: DecompositionStatus::Available,
        objective_nll,
        objective_ofv: 2.0 * objective_nll,
        conditional_nll,
        endpoints: contributions,
        shared: shared.into_iter().map(|part| part.term).collect(),
        reconciliation: Some(Reconciliation::of(
            objective_nll,
            sum_of_terms,
            additions,
            magnitude,
        )),
        members: Vec::new(),
    }
}

/// Each endpoint's contribution from a carrier's terms and the records by state, or why there is
/// none.
fn contributions(
    model: &ExecutableModelPlan,
    counts: &[EndpointRecordCounts],
    terms: &EndpointTerms,
) -> std::result::Result<Vec<EndpointContribution>, (UnavailableReason, String)> {
    if let Some(chain) = model.hidden_markov_chains.first() {
        let members: Vec<&str> = chain
            .members
            .iter()
            .map(|member| model.endpoints[member.endpoint].id.0.as_str())
            .collect();
        return Err((
            UnavailableReason::SharedHiddenChain,
            format!(
                "hidden chain {} is shared by endpoints {}: its forward marginal over their visits \
does not factorize by endpoint (issue #386)",
                chain.id.0,
                members.join(", ")
            ),
        ));
    }
    if !terms.is_recorded(model.endpoints.len()) {
        return Err((
            UnavailableReason::NotRecorded,
            "the evaluation path did not record endpoint terms".into(),
        ));
    }
    let mut contributions = Vec::with_capacity(model.endpoints.len());
    for (e, endpoint) in model.endpoints.iter().enumerate() {
        let mut records = counts[e];
        records.scored = terms.scored[e];
        if records.scored != records.scorable() {
            return Err((
                UnavailableReason::ScoredCountMismatch,
                format!(
                    "endpoint {} has {} observed, censored or aggregate records and {} were scored",
                    endpoint.id.0,
                    records.scorable(),
                    records.scored
                ),
            ));
        }
        contributions.push(EndpointContribution {
            endpoint: endpoint.id.clone(),
            likelihood: model.endpoint_likelihood_kind(e).into(),
            attribution: if crate::hidden_markov::is_subject_scored(&endpoint.residual) {
                EndpointAttribution::ForwardMarginal
            } else {
                EndpointAttribution::PerRecord
            },
            records,
            data_nll: terms.nll[e],
            data_ofv: 2.0 * terms.nll[e],
            failed_subject_records: None,
            fingerprint: None,
        });
    }
    Ok(contributions)
}

impl SubjectObjectiveDecomposition {
    /// This decomposition with its objective replaced by `objective_nll`, the shared terms of kind
    /// `replaces` removed and `extra` added: an evaluation that reads a different or a further term
    /// off the one this decomposes (an adaptive Gauss-Hermite grid or an expected curvature in place
    /// of the Laplace correction, a mixture's marginal on top of a class's term).
    pub(crate) fn with_term(
        &self,
        replaces: Option<SharedTermKind>,
        extra: SharedPart,
        objective_nll: f64,
    ) -> Self {
        let mut out = self.clone();
        out.objective_nll = objective_nll;
        out.objective_ofv = 2.0 * objective_nll;
        let Some(previous) = self.reconciliation.as_ref() else {
            return out;
        };
        if let Some(kind) = replaces {
            out.shared.retain(|term| term.term != kind);
        }
        out.shared.push(extra.term);
        let sum_of_terms = out.endpoints.iter().map(|e| e.data_nll).sum::<f64>()
            + out.shared.iter().map(|t| t.nll).sum::<f64>();
        out.reconciliation = Some(Reconciliation::of(
            objective_nll,
            sum_of_terms,
            previous.additions + 4,
            previous.magnitude + extra.magnitude + objective_nll.abs(),
        ));
        out
    }

    /// The sum of the magnitudes behind this decomposition's reconciliation bound.
    fn magnitude(&self) -> f64 {
        self.reconciliation.as_ref().map_or(0.0, |r| r.magnitude)
    }

    fn additions(&self) -> usize {
        self.reconciliation.as_ref().map_or(0, |r| r.additions)
    }
}

/// Each endpoint's observation-class records in `subject` by state, from its events. Dose, reset,
/// covariate and declared-value records belong to no endpoint and are not counted.
pub(crate) fn endpoint_record_counts(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
) -> Result<Vec<EndpointRecordCounts>> {
    let mut counts = vec![EndpointRecordCounts::default(); model.endpoints.len()];
    for record in &subject.events {
        if crate::geometric::is_knot(record.source_row) {
            continue;
        }
        let state = match record.event {
            EventKind::Observation { .. } => PredictionRecordState::Observed,
            EventKind::CensoredObservation { .. } => PredictionRecordState::Censored,
            EventKind::AggregateObservation { .. } => PredictionRecordState::Aggregate,
            EventKind::MissingObservation => PredictionRecordState::Missing,
            EventKind::ExcludedObservation { .. } => PredictionRecordState::Excluded,
            _ => continue,
        };
        let count = &mut counts[model.endpoint_index(record.endpoint.as_ref())?];
        match state {
            PredictionRecordState::Observed => count.observed += 1,
            PredictionRecordState::Censored => count.censored += 1,
            PredictionRecordState::Aggregate => count.aggregate += 1,
            PredictionRecordState::Missing => count.missing += 1,
            PredictionRecordState::Excluded => count.excluded += 1,
        }
    }
    Ok(counts)
}

/// The canonical scale names of a decomposition.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ObjectiveScale {
    /// Always `negative_log_likelihood`: every `*_nll` value.
    pub canonical: String,
    /// Always `two_times_negative_log_likelihood`: every `*_ofv` value, `OFV = 2 NLL`.
    pub ofv: String,
}

impl Default for ObjectiveScale {
    fn default() -> Self {
        Self {
            canonical: "negative_log_likelihood".into(),
            ofv: "two_times_negative_log_likelihood".into(),
        }
    }
}

/// How a population mixture's subjects enter the population tables.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum MixtureAssignment {
    /// Each subject's terms are its MAP class's, plus that class's `mixture_marginalization`.
    MapClass,
}

/// The population objective decomposed.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PopulationObjectiveDecomposition {
    pub status: DecompositionStatus,
    pub objective_name: String,
    pub scale: ObjectiveScale,
    /// The order the subjects' terms were summed in, the objective's own.
    pub reduction: ReductionOrder,
    /// The population objective, bit for bit. Absent exactly when it is.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total_nll: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total_ofv: Option<f64>,
    pub endpoints: Vec<EndpointContribution>,
    pub shared: Vec<SharedTerm>,
    /// The units summed: subjects, or group-level units.
    pub units_in_terms: usize,
    pub total_subjects: usize,
    pub failed_subjects: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mixture_assignment: Option<MixtureAssignment>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reconciliation: Option<Reconciliation>,
}

/// The population decomposition from each unit's, summed in `order` in the given (canonical)
/// order. `failed` are the events of subjects whose evaluation failed, counted and in no term;
/// `objective` is the population objective (`None` where it is undefined, and then so is every
/// total).
#[allow(clippy::too_many_arguments)]
pub fn population_decomposition<'a>(
    model: &ExecutableModelPlan,
    objective_name: &str,
    units: impl IntoIterator<Item = Option<&'a SubjectObjectiveDecomposition>>,
    failed: &[&SubjectEvents],
    objective: Option<f64>,
    order: ReductionOrder,
    total_subjects: usize,
    failed_subjects: usize,
) -> Result<PopulationObjectiveDecomposition> {
    let units: Vec<Option<&SubjectObjectiveDecomposition>> = units.into_iter().collect();
    let mut out = PopulationObjectiveDecomposition {
        status: DecompositionStatus::Available,
        objective_name: objective_name.into(),
        scale: ObjectiveScale::default(),
        reduction: order,
        total_nll: objective,
        total_ofv: objective.map(|value| 2.0 * value),
        endpoints: Vec::new(),
        shared: Vec::new(),
        units_in_terms: units.len(),
        total_subjects,
        failed_subjects,
        mixture_assignment: model
            .population_mixture
            .is_some()
            .then_some(MixtureAssignment::MapClass),
        reconciliation: None,
    };
    let mut available = Vec::with_capacity(units.len());
    for unit in &units {
        match unit {
            Some(d) if d.status == DecompositionStatus::Available => available.push(*d),
            Some(SubjectObjectiveDecomposition {
                status: DecompositionStatus::Unavailable { reason, detail },
                ..
            }) => {
                out.status = DecompositionStatus::Unavailable {
                    reason: UnavailableReason::SubjectUnavailable,
                    detail: format!("{reason:?}: {detail}"),
                };
                return Ok(out);
            }
            _ => {
                out.status = DecompositionStatus::Unavailable {
                    reason: UnavailableReason::NotRecorded,
                    detail: "a unit carries no decomposition".into(),
                };
                return Ok(out);
            }
        }
    }
    let endpoints = model.endpoints.len();
    // Shared terms keyed in the order they first appear in the canonical unit order.
    let mut keys: Vec<SharedKey> = Vec::new();
    let mut template: BTreeMap<SharedKey, SharedTerm> = BTreeMap::new();
    for unit in &available {
        for term in &unit.shared {
            let key = key_of(term);
            if let std::collections::btree_map::Entry::Vacant(entry) = template.entry(key) {
                keys.push(key);
                entry.insert(term.clone());
            }
        }
    }
    let width = endpoints + keys.len();
    let mut sums = mantra_exec::reduce::Accumulator::vector(order, width);
    let mut counts = vec![EndpointRecordCounts::default(); endpoints];
    let mut blocks = vec![0usize; keys.len()];
    let mut dimensions = vec![None::<usize>; keys.len()];
    let mut magnitude = 0.0;
    let mut additions = 0;
    for unit in &available {
        let mut row = vec![0.0; width];
        for (e, contribution) in unit.endpoints.iter().enumerate() {
            row[e] = contribution.data_nll;
            counts[e].add(&contribution.records);
        }
        for term in &unit.shared {
            let key = key_of(term);
            let k = keys
                .iter()
                .position(|known| *known == key)
                .expect("every key was collected");
            row[endpoints + k] += term.nll;
            blocks[k] += term.blocks;
            if let Some(d) = term.dimension {
                dimensions[k] = Some(dimensions[k].unwrap_or(0) + d);
            }
        }
        sums.add_slice(&row);
        magnitude += unit.magnitude();
        additions += unit.additions() + width;
    }
    let sums = sums.finish();
    let mut failed_counts = vec![EndpointRecordCounts::default(); endpoints];
    for subject in failed {
        for (e, count) in endpoint_record_counts(model, subject)?.iter().enumerate() {
            failed_counts[e].add(count);
        }
    }
    out.endpoints = model
        .endpoints
        .iter()
        .enumerate()
        .map(|(e, endpoint)| EndpointContribution {
            endpoint: endpoint.id.clone(),
            likelihood: model.endpoint_likelihood_kind(e).into(),
            attribution: if crate::hidden_markov::is_subject_scored(&endpoint.residual) {
                EndpointAttribution::ForwardMarginal
            } else {
                EndpointAttribution::PerRecord
            },
            records: counts[e],
            data_nll: sums[e],
            data_ofv: 2.0 * sums[e],
            failed_subject_records: (!failed.is_empty()).then_some(failed_counts[e]),
            fingerprint: None,
        })
        .collect();
    out.shared = keys
        .iter()
        .enumerate()
        .map(|(k, key)| {
            let mut term = template[key].clone();
            term.nll = sums[endpoints + k];
            term.ofv = 2.0 * term.nll;
            term.blocks = blocks[k];
            term.dimension = dimensions[k];
            term
        })
        .collect();
    if let Some(total) = objective {
        let sum_of_terms = sums.iter().sum::<f64>();
        magnitude += total.abs();
        out.reconciliation = Some(Reconciliation::of(
            total,
            sum_of_terms,
            additions + width,
            magnitude,
        ));
    }
    Ok(out)
}

/// Sets `evaluation.objective_decomposition` from its subjects' decompositions, in the order they
/// are listed (the canonical order the objective was summed in) and in `order`, the objective's
/// own reduction. Failed subjects' records are counted from `population`. A caller that rewrites
/// an evaluation's subjects or failures (a fit's closing evaluation) calls it again.
pub fn attach_population_decomposition(
    model: &ExecutableModelPlan,
    population: &mantra_data::SegmentedPopulation,
    evaluation: &mut crate::PopulationEvaluation,
    order: ReductionOrder,
) -> Result<()> {
    let failed: Vec<&SubjectEvents> = evaluation
        .failures
        .iter()
        .map(|failure| {
            population
                .subjects
                .iter()
                .find(|s| s.subject == failure.subject)
                .ok_or_else(|| {
                    MantraError::Validation(format!(
                        "failed subject {} is not in the population",
                        failure.subject.0
                    ))
                })
        })
        .collect::<Result<_>>()?;
    let decomposition = population_decomposition(
        model,
        &evaluation.objective_name,
        evaluation
            .subjects
            .iter()
            .map(|s: &SubjectEvaluation| s.objective_decomposition.as_deref()),
        &failed,
        evaluation.objective,
        order,
        evaluation.total_subjects,
        evaluation.failed_subjects,
    )?;
    evaluation.objective_decomposition = Some(Box::new(decomposition));
    // What a reader of the reported modes needs where a relation between effects holds them latent
    // (issue #98).
    evaluation.latent_effects = crate::latent_effect_scales(model);
    Ok(())
}

/// Which parts of a block's prior term a decomposition takes from it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PriorParts {
    Both,
    /// The quadratic only: a searched block of a shrunk search, whose normalization is the full
    /// prior's.
    Quadratic,
    /// The normalization only: a full block whose quadratic a shrunk search's searched blocks
    /// carry. Counted as a block.
    Normalization,
}

/// The level of each of `blocks` in a latent vector `[subject; occasion groups; period groups]`
/// whose first `subject_width` coordinates are subject effects and next `occasion_width`
/// occasion effects, with the parts to take from it.
pub(crate) fn leveled(
    blocks: &[crate::prior_whitening::BlockPriorTerm],
    subject_width: usize,
    occasion_width: usize,
    parts: PriorParts,
) -> Vec<(
    TermLevel,
    PriorParts,
    crate::prior_whitening::BlockPriorTerm,
)> {
    blocks
        .iter()
        .map(|block| {
            let level = if block.offset < subject_width {
                TermLevel::Subject
            } else if block.offset < subject_width + occasion_width {
                TermLevel::Occasion
            } else {
                TermLevel::Period
            };
            (level, parts, *block)
        })
        .collect()
}

/// The prior's terms by level from its leveled blocks. A level with no block has no term.
pub(crate) fn latent_prior_parts(
    blocks: &[(
        TermLevel,
        PriorParts,
        crate::prior_whitening::BlockPriorTerm,
    )],
) -> Vec<SharedPart> {
    let mut parts: Vec<SharedPart> = Vec::new();
    for level in [TermLevel::Subject, TermLevel::Occasion, TermLevel::Period] {
        let mine: Vec<_> = blocks.iter().filter(|(l, ..)| *l == level).collect();
        if mine.is_empty() {
            continue;
        }
        let mut nll = 0.0;
        let mut magnitude = 0.0;
        let mut dimension = 0;
        let mut count = 0;
        for (_, parts, block) in &mine {
            match parts {
                PriorParts::Both => {
                    nll += block.quadratic + block.normalization;
                    dimension += block.dimension;
                    count += 1;
                }
                PriorParts::Quadratic => nll += block.quadratic,
                PriorParts::Normalization => {
                    nll += block.normalization;
                    dimension += block.dimension;
                    count += 1;
                }
            }
            magnitude += block.magnitude;
        }
        parts.push(
            SharedPart::new(SharedTermKind::RandomEffectPrior, level, nll, magnitude)
                .dimension(dimension)
                .blocks(count),
        );
    }
    parts
}

/// A latent block's decomposition (an occasion-aware subject's): its carrier's endpoint terms,
/// the prior by level at the point its conditional objective was read at ([`leveled`]), and its Laplace
/// correction `1/2 ln|H| - n/2 ln 2 pi`, from the carrier `carrier` names where it is not the
/// joint one.
#[allow(clippy::too_many_arguments)]
pub(crate) fn latent_decomposition(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    terms: &EndpointTerms,
    prior: &[(
        TermLevel,
        PriorParts,
        crate::prior_whitening::BlockPriorTerm,
    )],
    log_determinant: f64,
    n: usize,
    carrier: Option<CorrectionCarrier>,
    conditional_nll: f64,
    laplace_nll: f64,
) -> Result<SubjectObjectiveDecomposition> {
    let counts = endpoint_record_counts(model, subject)?;
    let mut shared = latent_prior_parts(prior);
    let mut correction = SharedPart::laplace_correction(TermLevel::Subject, log_determinant, n);
    if let Some(carrier) = carrier {
        correction = correction.carrier(carrier);
    }
    shared.push(correction);
    Ok(unit_decomposition(
        model,
        &counts,
        terms,
        shared,
        conditional_nll,
        laplace_nll,
    ))
}

impl SubjectObjectiveDecomposition {
    /// This decomposition with its record counts taken from `subject`: a composed occasion
    /// evaluation that ran on a subject trimmed of structurally non-informative trailing groups,
    /// whose records are the full subject's. A count the carrier did not score makes it
    /// unavailable, never silently dropped.
    pub(crate) fn recounted(
        mut self,
        model: &ExecutableModelPlan,
        subject: &SubjectEvents,
    ) -> Result<Self> {
        if self.status != DecompositionStatus::Available {
            return Ok(self);
        }
        let counts = endpoint_record_counts(model, subject)?;
        for (endpoint, count) in self.endpoints.iter_mut().zip(counts) {
            let scored = endpoint.records.scored;
            endpoint.records = EndpointRecordCounts { scored, ..count };
            if scored != count.scorable() {
                self.status = DecompositionStatus::Unavailable {
                    reason: UnavailableReason::ScoredCountMismatch,
                    detail: format!(
                        "endpoint {} has {} observed, censored or aggregate records and {} were \
                         scored on the trimmed subject",
                        endpoint.endpoint.0,
                        count.scorable(),
                        scored
                    ),
                };
                self.endpoints.clear();
                self.shared.clear();
                self.reconciliation = None;
                self.members.clear();
                return Ok(self);
            }
        }
        Ok(self)
    }
}

/// Whose prior a block of a group-level unit's latent vector is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BlockOwner {
    /// A group effect's prior at `tier`, added once for the group instance.
    Group { tier: usize },
    /// A member's own prior at `level`.
    Member { member: usize, level: TermLevel },
}

/// A group-level unit's decomposition: the members' endpoint terms summed, each group instance's
/// prior once (by tier), the members' priors by level, and the unit's one Laplace correction;
/// each member's own endpoint terms and priors listed beside them.
#[allow(clippy::too_many_arguments)]
pub(crate) fn group_unit_decomposition(
    model: &ExecutableModelPlan,
    members: &[&SubjectEvents],
    terms: &EndpointTerms,
    prior: &[(BlockOwner, crate::prior_whitening::BlockPriorTerm)],
    log_determinant: f64,
    n: usize,
    conditional_nll: f64,
    laplace_nll: f64,
) -> Result<SubjectObjectiveDecomposition> {
    let endpoints = model.endpoints.len();
    let member_counts: Vec<Vec<EndpointRecordCounts>> = members
        .iter()
        .map(|subject| endpoint_record_counts(model, subject))
        .collect::<Result<_>>()?;
    let mut counts = vec![EndpointRecordCounts::default(); endpoints];
    for member in &member_counts {
        for (total, count) in counts.iter_mut().zip(member) {
            total.add(count);
        }
    }
    // The prior blocks `select` picks, as one term at `level` (and `tier`).
    let collect = |select: &dyn Fn(&BlockOwner) -> bool, level, tier: Option<usize>| {
        let mine: Vec<_> = prior.iter().filter(|(owner, _)| select(owner)).collect();
        (!mine.is_empty()).then(|| {
            let part = SharedPart::new(
                SharedTermKind::RandomEffectPrior,
                level,
                mine.iter()
                    .fold(0.0, |sum, (_, b)| sum + b.quadratic + b.normalization),
                mine.iter().map(|(_, b)| b.magnitude).sum(),
            )
            .dimension(mine.iter().map(|(_, b)| b.dimension).sum())
            .blocks(mine.len());
            match tier {
                Some(tier) => part.tier(tier),
                None => part,
            }
        })
    };
    let mut tiers: Vec<usize> = prior
        .iter()
        .filter_map(|(owner, _)| match owner {
            BlockOwner::Group { tier } => Some(*tier),
            BlockOwner::Member { .. } => None,
        })
        .collect();
    tiers.sort_unstable();
    tiers.dedup();
    let mut shared = Vec::new();
    for tier in tiers {
        shared.extend(collect(
            &|owner| *owner == BlockOwner::Group { tier },
            TermLevel::Group,
            Some(tier),
        ));
    }
    for level in [TermLevel::Subject, TermLevel::Occasion, TermLevel::Period] {
        shared.extend(collect(
            &|owner| matches!(owner, BlockOwner::Member { level: l, .. } if *l == level),
            level,
            None,
        ));
    }
    shared.push(SharedPart::laplace_correction(
        TermLevel::Unit,
        log_determinant,
        n,
    ));
    let mut out = unit_decomposition(model, &counts, terms, shared, conditional_nll, laplace_nll);
    if out.status != DecompositionStatus::Available || terms.parts.len() != members.len() {
        return Ok(out);
    }
    for (index, subject) in members.iter().enumerate() {
        let Ok(endpoints) = contributions(model, &member_counts[index], &terms.parts[index]) else {
            return Ok(out);
        };
        let mut member_shared = Vec::new();
        for level in [TermLevel::Subject, TermLevel::Occasion, TermLevel::Period] {
            member_shared.extend(
                collect(
                    &|owner| {
                        *owner
                            == BlockOwner::Member {
                                member: index,
                                level,
                            }
                    },
                    level,
                    None,
                )
                .map(|part| part.term),
            );
        }
        out.members.push(MemberTerms {
            subject: subject.subject.clone(),
            endpoints,
            shared: member_shared,
        });
    }
    Ok(out)
}

fn sha256_hex(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    Sha256::digest(bytes)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

/// Each endpoint's fingerprint, in declaration order: the digest of its authored likelihood
/// declaration and of its observation-class records in canonical subject order, each record
/// without its source row (as the event fingerprint leaves it out). Two runs' endpoint rows are
/// aligned by these, never by position or name alone.
pub fn endpoint_fingerprints(
    model: &ExecutableModelPlan,
    population: &mantra_data::SegmentedPopulation,
) -> Result<Vec<EndpointFingerprint>> {
    let serialize = |value: &dyn erased::Serialize| -> Result<String> {
        value
            .to_json()
            .map_err(|error| MantraError::Serialization(error.to_string()))
    };
    let mut subjects: Vec<&SubjectEvents> = population.subjects.iter().collect();
    subjects.sort_by(|a, b| a.subject.cmp(&b.subject));
    let mut records: Vec<Vec<String>> = vec![Vec::new(); model.endpoints.len()];
    for subject in subjects {
        for record in &subject.events {
            if !matches!(
                record.event,
                EventKind::Observation { .. }
                    | EventKind::CensoredObservation { .. }
                    | EventKind::AggregateObservation { .. }
                    | EventKind::MissingObservation
                    | EventKind::ExcludedObservation { .. }
            ) {
                continue;
            }
            let mut value = serde_json::to_value(record)
                .map_err(|error| MantraError::Serialization(error.to_string()))?;
            if let Some(object) = value.as_object_mut() {
                object.remove("source_row");
            }
            records[model.endpoint_index(record.endpoint.as_ref())?].push(serialize(&value)?);
        }
    }
    model
        .endpoints
        .iter()
        .zip(records)
        .map(|(endpoint, records)| {
            let likelihood = match model.model.endpoints.iter().find(|e| e.id == endpoint.id) {
                Some(source) => serialize(&source.likelihood)?,
                None => format!("{:?}", endpoint.residual),
            };
            Ok(EndpointFingerprint {
                likelihood_digest: sha256_hex(likelihood.as_bytes()),
                records_digest: sha256_hex(records.join("\n").as_bytes()),
            })
        })
        .collect()
}

mod erased {
    /// A value serialized to JSON text, behind one object-safe signature.
    pub trait Serialize {
        fn to_json(&self) -> serde_json::Result<String>;
    }
    impl<T: serde::Serialize> Serialize for T {
        fn to_json(&self) -> serde_json::Result<String> {
            serde_json::to_string(self)
        }
    }
}

impl PopulationObjectiveDecomposition {
    /// Stamps each endpoint's fingerprint (in declaration order) on this decomposition.
    pub fn stamp_fingerprints(&mut self, fingerprints: &[EndpointFingerprint]) {
        for (endpoint, fingerprint) in self.endpoints.iter_mut().zip(fingerprints) {
            endpoint.fingerprint = Some(fingerprint.clone());
        }
    }
}
