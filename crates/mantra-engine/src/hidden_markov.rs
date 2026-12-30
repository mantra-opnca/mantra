//! The subject-level hidden-Markov forward algorithm (issue #82, stage 7).
//!
//! A `hidden_markov_likelihood` endpoint is not a sum of per-record terms: the subject's likelihood
//! for that endpoint is `p(y_1..y_T) = sum over state paths`, evaluated here in log space by the
//! forward recursion. The recursion is generic over `DualNumber`, so the value, the eta
//! gradient/Hessian (`SecondOrderDual`) and the third/fourth-order tensors (`HigherOrderDual`) all
//! come from this one function; every derivative site builds duals of its own carrier type and calls
//! [`forward_nll`].
//!
//! The chain advances one step per *scored* record. A missing or excluded record contributes neither
//! an emission nor a transition (the chain continues across the gap); a censored record is an
//! explicit error, as it is for every likelihood without a censored branch.

use mantra_types::math;
use std::collections::BTreeMap;

use mantra_model::{
    evaluate_likelihood_expression_forward_with_lag, CensoringLimits, CompiledCustomLikelihood,
    CompiledHiddenState, CompiledHmmCorrelation, CompiledHmmLogit, CompiledStateCorrelation,
    DualNumber, ExecutableModelPlan, LikelihoodFamily, ResidualError, SecondOrderDual,
};
use mantra_types::{MantraError, Result, SemanticId};

use crate::{Prediction, PredictionRecordState};

/// The compiled chain of `residual` when it is a hidden-Markov likelihood.
pub(crate) fn chain(residual: &ResidualError) -> Option<&CompiledCustomLikelihood> {
    match residual {
        ResidualError::Custom(custom)
            if custom.family == LikelihoodFamily::HiddenMarkovLikelihood =>
        {
            Some(custom)
        }
        _ => None,
    }
}

/// Whether `residual` is scored only with a chain: a single-endpoint chain, or a member of a
/// shared one (issue #386).
pub(crate) fn is_hidden_markov(residual: &ResidualError) -> bool {
    matches!(
        residual,
        ResidualError::Custom(custom)
            if matches!(
                custom.family,
                LikelihoodFamily::HiddenMarkovLikelihood | LikelihoodFamily::HiddenMarkovMember
            )
    )
}

/// Whether `residual`'s records are scored together, by a [`Unit`]: a hidden chain, or the distance
/// to the predicted curve (issue #501).
pub(crate) fn is_subject_scored(residual: &ResidualError) -> bool {
    matches!(residual, ResidualError::Custom(custom) if custom.family.is_subject_scored())
}

/// How a refusal names a likelihood [`is_subject_scored`] answers for.
pub(crate) fn kind(residual: &ResidualError) -> &'static str {
    match residual {
        ResidualError::Custom(custom) if custom.geometric.is_some() => {
            "geometric_distance likelihood"
        }
        _ => "hidden-Markov likelihood (hidden_markov_likelihood)",
    }
}

/// The [`kind`] of `model`'s first endpoint scored with its subject, if it has one.
pub(crate) fn subject_scored(model: &ExecutableModelPlan) -> Option<&'static str> {
    model
        .endpoints
        .iter()
        .find(|endpoint| is_subject_scored(&endpoint.residual))
        .map(|endpoint| kind(&endpoint.residual))
}

/// What a scored record tells the chain: an observed value, or a censoring limit (a value known only
/// to lie beyond it). A censored record still steps the chain; its emission is the state's own
/// censored-branch mass.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Obs {
    pub value: Option<f64>,
    pub limits: CensoringLimits,
    /// The record's time, from which the gap since the previous scored record is read.
    pub time: f64,
}

/// The records a chain scores, in the order given: `(position in the input, observation)` for observed
/// and censored records. Missing and excluded records are skipped (no step).
pub(crate) fn scored<'a>(
    predictions: impl IntoIterator<Item = &'a Prediction>,
) -> Result<Vec<(usize, Obs)>> {
    let mut rows = Vec::new();
    for (position, prediction) in predictions.into_iter().enumerate() {
        let obs = match prediction.record_state {
            PredictionRecordState::Excluded | PredictionRecordState::Missing => continue,
            PredictionRecordState::Censored => {
                let limits = prediction.censoring();
                if limits.direction().is_none() {
                    return Err(MantraError::Validation(
                        "a censored record carries no censoring limit".into(),
                    ));
                }
                Obs {
                    value: None,
                    limits,
                    time: prediction.time,
                }
            }
            PredictionRecordState::Aggregate => {
                return Err(MantraError::Unsupported(format!(
                    "a hidden_markov_likelihood cannot score an aggregate (summary-statistic) record (issue #206): source row {} summarizes an underlying sample, and the forward algorithm's emissions are per-observation",
                    prediction.source_row
                )))
            }
            PredictionRecordState::Observed => Obs {
                value: Some(prediction.observation.ok_or_else(|| {
                    MantraError::Validation(
                        "an observed record carries no observation value".into(),
                    )
                })?),
                limits: CensoringLimits::NONE,
                time: prediction.time,
            },
        };
        rows.push((position, obs));
    }
    Ok(rows)
}

/// `ln sum_i exp(t_i)`, shifted by the largest value so nothing overflows.
fn logsumexp<D: DualNumber>(terms: &[D], dimension: usize) -> Result<D> {
    let max = terms
        .iter()
        .map(DualNumber::value)
        .fold(f64::NEG_INFINITY, f64::max);
    let shift = D::constant(max, dimension);
    let mut sum = D::constant(0.0, dimension);
    for term in terms {
        sum = sum.add_owned(&term.subtract(&shift).exp());
    }
    Ok(sum.log()?.add(&shift))
}

/// `g(dt)` of a gap term. A non-positive gap under `log` (two records at one time) is an explicit
/// error, never a silent zero.
pub(crate) fn gap_value(transform: mantra_model::LagTransform, dt: f64) -> Result<f64> {
    use mantra_model::LagTransform;
    match transform {
        LagTransform::Identity => Ok(dt),
        LagTransform::Log if dt > 0.0 => Ok(math::ln(dt)),
        LagTransform::Log1p if dt > -1.0 => Ok(math::ln_1p(dt)),
        _ => Err(MantraError::Numerical(format!(
            "a hidden-Markov gap term received the gap {dt}, outside the domain of its transform"
        ))),
    }
}

/// The transition rows' relative logits at gap `dt`: each base logit plus its gap terms.
fn gap_logit_rows<D: DualNumber>(
    chain: &CompiledCustomLikelihood,
    parameters: &BTreeMap<SemanticId, D>,
    dt: f64,
    dimension: usize,
) -> Result<Vec<Vec<D>>> {
    let hmm = chain.hidden_markov.as_ref().expect("a hidden-Markov chain");
    let lookup = |logit: &CompiledHmmLogit| logit_dual(chain, logit, parameters, dimension);
    let mut rows = Vec::with_capacity(hmm.transition.len());
    for (j, row) in hmm.transition.iter().enumerate() {
        let mut values = Vec::with_capacity(row.len());
        for (k, logit) in row.iter().enumerate() {
            let mut value = lookup(logit)?;
            for term in &hmm.transition_gap[j][k] {
                let g = D::constant(gap_value(term.transform, dt)?, dimension);
                let coefficient = match term.coefficient {
                    mantra_model::CompiledLagCoefficient::Constant(v) => D::constant(v, dimension),
                    mantra_model::CompiledLagCoefficient::Residual(i) => parameters
                        .get(&chain.parameter_ids[i])
                        .cloned()
                        .ok_or_else(|| {
                            MantraError::Validation(
                                "hidden-Markov gap coefficient has no value".into(),
                            )
                        })?,
                };
                value = value.add(&coefficient.multiply(&g));
            }
            values.push(value);
        }
        rows.push(values);
    }
    Ok(rows)
}

/// `ln softmax` of a row of relative logits: `logit_k - logsumexp_j logit_j`.
fn log_softmax<D: DualNumber>(
    logits: &[CompiledHmmLogit],
    custom: &CompiledCustomLikelihood,
    parameters: &BTreeMap<SemanticId, D>,
    dimension: usize,
) -> Result<Vec<D>> {
    let values: Vec<D> = logits
        .iter()
        .map(|logit| logit_dual(custom, logit, parameters, dimension))
        .collect::<Result<_>>()?;
    log_softmax_values(&values, dimension)
}

/// The id a compiled logit is looked up under in a forward pass's parameter map: a residual
/// coordinate's id, or the constant state holding an expression logit (issue #385). `None` for a
/// constant.
fn logit_key<'a>(
    chain: &'a CompiledCustomLikelihood,
    logit: &CompiledHmmLogit,
) -> Option<&'a SemanticId> {
    match logit {
        CompiledHmmLogit::Constant(_) => None,
        CompiledHmmLogit::Residual(index) => Some(&chain.parameter_ids[*index]),
        CompiledHmmLogit::State(index) => chain
            .hidden_markov
            .as_ref()
            .map(|hmm| &hmm.logit_states[*index]),
    }
}

/// A compiled logit as a dual of the pass: a constant, or the dual `parameters` holds for it.
fn logit_dual<D: DualNumber>(
    chain: &CompiledCustomLikelihood,
    logit: &CompiledHmmLogit,
    parameters: &BTreeMap<SemanticId, D>,
    dimension: usize,
) -> Result<D> {
    if let CompiledHmmLogit::Constant(value) = logit {
        return Ok(D::constant(*value, dimension));
    }
    let id = logit_key(chain, logit)
        .ok_or_else(|| MantraError::Validation("a hidden-Markov logit has no key".into()))?;
    parameters.get(id).cloned().ok_or_else(|| {
        MantraError::Validation(format!("hidden-Markov logit {} has no value", id.0))
    })
}

/// A compiled logit at its natural value: a constant, a residual coordinate's value, or the
/// subject's expression logit from `logits` (issue #385).
fn logit_natural(
    chain: &CompiledCustomLikelihood,
    logit: &CompiledHmmLogit,
    logits: &BTreeMap<SemanticId, f64>,
) -> Result<f64> {
    match logit {
        CompiledHmmLogit::Constant(value) => Ok(*value),
        CompiledHmmLogit::Residual(index) => Ok(chain.parameter_values[*index]),
        CompiledHmmLogit::State(_) => {
            let id = logit_key(chain, logit).expect("a state logit has a key");
            logits.get(id).copied().ok_or_else(|| {
                MantraError::Validation(format!(
                    "hidden-Markov logit {} has no value for this subject",
                    id.0
                ))
            })
        }
    }
}

/// The chain's expression-logit states (issue #385), empty when it has none.
pub(crate) fn logit_states(chain: &CompiledCustomLikelihood) -> &[SemanticId] {
    chain
        .hidden_markov
        .as_ref()
        .map_or(&[][..], |hmm| hmm.logit_states.as_slice())
}

fn changed_logit(endpoint: &str) -> MantraError {
    MantraError::Unsupported(format!(
        "endpoint {endpoint}: a hidden chain's expression logit is one value per subject (issue \
#385), and the state holding it changed between the subject's records; a dose or a reset that \
reaches it is not expressed"
    ))
}

/// The subject's expression logits at their values (issue #385), read from the records of one
/// chain's endpoint: every record that carries the state carries the same values, or the subject
/// is refused by name. Empty for a chain with none, or a subject with no record of the endpoint.
pub(crate) fn subject_logits<'a>(
    chain: &CompiledCustomLikelihood,
    endpoint: &str,
    records: impl IntoIterator<Item = &'a Prediction>,
) -> Result<BTreeMap<SemanticId, f64>> {
    let ids = logit_states(chain);
    if ids.is_empty() {
        return Ok(BTreeMap::new());
    }
    let mut found: Option<BTreeMap<SemanticId, f64>> = None;
    for record in records {
        let Some(state) = &record.state else {
            continue;
        };
        let values: BTreeMap<SemanticId, f64> = ids
            .iter()
            .map(|id| {
                state
                    .values
                    .get(id)
                    .copied()
                    .map(|v| (id.clone(), v))
                    .ok_or_else(|| {
                        MantraError::Validation(format!(
                            "endpoint {endpoint}: a record carries no value of logit state {}",
                            id.0
                        ))
                    })
            })
            .collect::<Result<_>>()?;
        match &found {
            None => found = Some(values),
            Some(first) if *first != values => return Err(changed_logit(endpoint)),
            Some(_) => {}
        }
    }
    found.ok_or_else(|| {
        MantraError::Validation(format!(
            "endpoint {endpoint}: no record carries the hidden chain's logit state (issue #385)"
        ))
    })
}

/// Inserts the chain's expression logits (issue #385) into a forward pass's `parameters`, as duals
/// of the pass: `carried` gives the logit states as the first scored record carries them, already
/// in the site's coordinate (mapped as the site maps that record's prediction). The subject's
/// values are checked to be one per subject first. A no-op for a chain with none or no record.
pub(crate) fn insert_logits<'a, D: DualNumber>(
    chain: &CompiledCustomLikelihood,
    endpoint: &str,
    scored: &[&'a Prediction],
    parameters: &mut BTreeMap<SemanticId, D>,
    carried: impl FnOnce(&'a Prediction) -> Result<Vec<D>>,
) -> Result<()> {
    let ids = logit_states(chain);
    let Some(first) = scored.first() else {
        return Ok(());
    };
    if ids.is_empty() {
        return Ok(());
    }
    subject_logits(chain, endpoint, scored.iter().copied())?;
    let duals = carried(first)?;
    if duals.len() != ids.len() {
        return Err(MantraError::Validation(format!(
            "endpoint {endpoint}: the pass carried {} logit states where the chain reads {}",
            duals.len(),
            ids.len()
        )));
    }
    parameters.extend(ids.iter().cloned().zip(duals));
    Ok(())
}

/// A second-order dual restricted to its last `width` slots (a wider joint pass read by an
/// eta-only site).
fn second_tail(dual: &SecondOrderDual, width: usize) -> Result<SecondOrderDual> {
    let n = dual.gradient.len();
    if n < width {
        return Err(MantraError::Validation(format!(
            "a carried logit state has width {n} where the site needs {width}"
        )));
    }
    let start = n - width;
    let mut out = SecondOrderDual::constant(dual.value, width);
    for a in 0..width {
        out.gradient[a] = dual.gradient[start + a];
        for b in 0..width {
            out.hessian[a][b] = dual.hessian[start + a][start + b];
        }
    }
    Ok(out)
}

/// The carried state as second-order duals: a second-order pass's own, or a first-order pass's
/// with the Hessian zero (a gradient-only site that runs the recursion on `SecondOrderDual`).
fn carried_as_second(prediction: &Prediction) -> Result<Vec<SecondOrderDual>> {
    if let Ok(values) = crate::state_likelihood::carried_second(prediction) {
        return Ok(values.to_vec());
    }
    Ok(crate::state_likelihood::carried_first(prediction)?
        .iter()
        .map(|value| {
            let mut dual = SecondOrderDual::constant(value.value, value.derivatives.len());
            dual.gradient.clone_from(&value.derivatives);
            dual
        })
        .collect())
}

fn log_softmax_values<D: DualNumber>(values: &[D], dimension: usize) -> Result<Vec<D>> {
    let norm = logsumexp(values, dimension)?;
    Ok(values.iter().map(|v| v.subtract(&norm)).collect())
}

/// The continuous-time generator matrix `Q` (issue #82, stage 8f): `Q[i][j]` (`i != j`) is the
/// declared rate `i -> j`; `Q[i][i]` is `-sum` of that row, so every row sums to exactly zero by
/// construction (never separately declared or validated -- it cannot drift from the rates it is
/// built from). Does not depend on `dt`, so the caller builds it once per subject, not once per
/// step.
fn generator_matrix<D: DualNumber>(
    chain: &CompiledCustomLikelihood,
    parameters: &BTreeMap<SemanticId, D>,
    dimension: usize,
) -> Result<crate::hidden_markov_generator::Mat<D>> {
    let hmm = chain.hidden_markov.as_ref().expect("a hidden-Markov chain");
    let n = hmm.states.len();
    let lookup = |logit: &CompiledHmmLogit| logit_dual(chain, logit, parameters, dimension);
    let mut q: Vec<Vec<D>> = Vec::with_capacity(n);
    for i in 0..n {
        let mut row = Vec::with_capacity(n);
        let mut row_sum = D::constant(0.0, dimension);
        for j in 0..n {
            if i == j {
                row.push(D::constant(0.0, dimension)); // placeholder; overwritten below.
                continue;
            }
            let rate = lookup(&hmm.transition_rates[i][j])?;
            row_sum = row_sum.add(&rate);
            row.push(rate);
        }
        row[i] = row_sum.scale(-1.0);
        q.push(row);
    }
    Ok(q)
}

/// `ln [exp(Q dt)][from][to]` for every `(from, to)` pair, at the gap `dt` since the previous scored
/// record (issue #82, stage 8f). Recomputed at every step (unlike `Q` itself): `exp(Q dt)` is
/// `dt`-dependent by construction, the continuous-time analogue of a discrete chain's own
/// gap-dependent transition logits.
fn continuous_time_log_transition<D: DualNumber>(
    q: &crate::hidden_markov_generator::Mat<D>,
    dt: f64,
) -> Result<Vec<Vec<D>>> {
    // `!(dt > 0.0)` (not `dt <= 0.0`) deliberately: this must also catch `dt = NaN`, which is
    // neither `> 0.0` nor `<= 0.0` under IEEE-754 comparison.
    #[allow(clippy::neg_cmp_op_on_partial_ord)]
    if !(dt > 0.0) {
        return Err(MantraError::Numerical(format!(
            "a hidden-Markov continuous-time chain received a non-positive gap {dt} between scored \
records"
        )));
    }
    let qt: Vec<Vec<D>> = q
        .iter()
        .map(|row| row.iter().map(|entry| entry.scale(dt)).collect())
        .collect();
    let p = crate::hidden_markov_generator::matrix_exp_dual(&qt)?;
    let n = p.len();
    let mut rows = Vec::with_capacity(n);
    for row in p.iter().take(n) {
        let mut out_row = Vec::with_capacity(n);
        for entry in row.iter().take(n) {
            out_row.push(entry.log()?);
        }
        rows.push(out_row);
    }
    Ok(rows)
}

/// One law of a subject's records together: a forward recursion (issue #386), which is a
/// single-endpoint chain, whose one member is its endpoint, or a chain shared by its member
/// endpoints; or the distance of one endpoint's records to its predicted curve (issue #501).
pub(crate) struct Unit<'a> {
    /// The initial, transition and generator tables, read with the parameters of `owners`.
    pub tables: &'a CompiledCustomLikelihood,
    /// Each member's endpoint and its emission in every state, in the chain's state order.
    pub members: Vec<(usize, &'a [CompiledHiddenState])>,
    /// Who owns the residual parameters the unit reads, with the plan-wide coordinates they take.
    pub owners: Vec<(&'a CompiledCustomLikelihood, std::ops::Range<usize>)>,
    pub correlations: &'a [CompiledHmmCorrelation],
    /// The shared chain's index in the plan; `None` for a single-endpoint chain, whose every
    /// scored record is its own step.
    pub shared: Option<usize>,
    /// The law of a `geometric_distance` endpoint, whose unit has no chain: its one visit holds
    /// the curve's knots, then the scored records.
    pub geometric: Option<&'a mantra_model::geometric_distance::CompiledGeometricDistance>,
    /// The endpoint's or the chain's id, for messages.
    pub label: &'a str,
}

/// Every law of `model` over a subject's records together: its single-endpoint chains and
/// distances in endpoint order, then its shared chains in declared order.
pub(crate) fn units(model: &mantra_model::ExecutableModelPlan) -> Vec<Unit<'_>> {
    let mut units = Vec::new();
    for (index, endpoint) in model.endpoints.iter().enumerate() {
        if let ResidualError::Custom(custom) = &endpoint.residual {
            if let Some(law) = &custom.geometric {
                units.push(Unit {
                    tables: custom,
                    members: vec![(index, &[])],
                    owners: vec![(custom, endpoint.residual_range.clone())],
                    correlations: &[],
                    shared: None,
                    geometric: Some(law),
                    label: &endpoint.id.0,
                });
                continue;
            }
        }
        let Some(custom) = chain(&endpoint.residual) else {
            continue;
        };
        let hmm = custom
            .hidden_markov
            .as_ref()
            .expect("a hidden-Markov chain");
        units.push(Unit {
            tables: custom,
            members: vec![(index, hmm.states.as_slice())],
            owners: vec![(custom, endpoint.residual_range.clone())],
            correlations: &[],
            shared: None,
            geometric: None,
            label: &endpoint.id.0,
        });
    }
    for (index, shared) in model.hidden_markov_chains.iter().enumerate() {
        let mut owners = Vec::with_capacity(shared.members.len() + 1);
        for member in &shared.members {
            let endpoint = &model.endpoints[member.endpoint];
            if let ResidualError::Custom(custom) = &endpoint.residual {
                owners.push((custom.as_ref(), endpoint.residual_range.clone()));
            }
        }
        owners.push((&shared.chain, shared.residual_range.clone()));
        units.push(Unit {
            tables: &shared.chain,
            members: shared
                .members
                .iter()
                .map(|member| (member.endpoint, member.states.as_slice()))
                .collect(),
            owners,
            correlations: &shared.correlations,
            shared: Some(index),
            geometric: None,
            label: &shared.id.0,
        });
    }
    units
}

/// Whether `model` has a hidden chain of either kind.
pub(crate) fn has_chains(model: &mantra_model::ExecutableModelPlan) -> bool {
    model
        .endpoints
        .iter()
        .any(|endpoint| is_hidden_markov(&endpoint.residual))
}

/// Whether `model` has a law of a subject's records together ([`units`]).
pub(crate) fn has_units(model: &mantra_model::ExecutableModelPlan) -> bool {
    model
        .endpoints
        .iter()
        .any(|endpoint| is_subject_scored(&endpoint.residual))
}

/// One scored record of a visit: the member it belongs to, its position in the unit's records,
/// and what it observed.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Entry {
    pub member: usize,
    pub position: usize,
    pub obs: Obs,
}

/// One step of the chain: the scored records of the members at one time (one record for a
/// single-endpoint chain).
#[derive(Debug, Clone)]
pub(crate) struct VisitRows {
    pub time: f64,
    pub entries: Vec<Entry>,
}

/// A visit with each record's prediction as a dual of the pass.
pub(crate) struct Visit<D> {
    pub time: f64,
    pub entries: Vec<(usize, Obs, D)>,
}

impl Unit<'_> {
    /// The position of `endpoint` among the unit's members.
    pub(crate) fn member_of(&self, endpoint: usize) -> Option<usize> {
        self.members.iter().position(|(e, _)| *e == endpoint)
    }

    /// The unit's records among `items`, in their given order.
    pub(crate) fn select<'s, T>(
        &self,
        items: &'s [T],
        prediction: impl Fn(&T) -> &Prediction,
    ) -> Vec<&'s T> {
        items
            .iter()
            .filter(|item| self.member_of(prediction(item).endpoint).is_some())
            .collect()
    }

    /// The unit's visits over its records `predictions` (in subject order): each scored record
    /// is its own step of a single-endpoint chain; a shared chain's scored records at one time are
    /// one visit, two records of one member at one time are refused as ambiguous, and records out
    /// of time order are refused.
    pub(crate) fn visits(&self, predictions: &[&Prediction]) -> Result<Vec<VisitRows>> {
        if let Some(law) = self.geometric {
            return crate::geometric::visit(law, self.label, predictions);
        }
        let rows = scored(predictions.iter().copied())?;
        let mut visits: Vec<VisitRows> = Vec::new();
        for (position, obs) in rows {
            let member = self
                .member_of(predictions[position].endpoint)
                .expect("selected records are members'");
            let entry = Entry {
                member,
                position,
                obs,
            };
            match visits.last_mut() {
                Some(last) if self.shared.is_some() && last.time == obs.time => {
                    if last.entries.iter().any(|e| e.member == member) {
                        return Err(MantraError::Validation(format!(
                            "hidden chain {}: endpoint {} has two scored records at time {}; a \
visit holds at most one record of each member (issue #386)",
                            self.label, self.members[member].0, obs.time
                        )));
                    }
                    last.entries.push(entry);
                }
                Some(last) if self.shared.is_some() && obs.time < last.time => {
                    return Err(MantraError::Validation(format!(
                        "hidden chain {}: records are not in time order ({} after {})",
                        self.label, obs.time, last.time
                    )));
                }
                _ => visits.push(VisitRows {
                    time: obs.time,
                    entries: vec![entry],
                }),
            }
        }
        Ok(visits)
    }

    /// Duals for every residual parameter the unit reads: `make(id, natural value, plan-wide
    /// coordinate)`.
    pub(crate) fn parameters<D>(
        &self,
        mut make: impl FnMut(&SemanticId, f64, usize) -> D,
    ) -> BTreeMap<SemanticId, D> {
        let mut parameters = BTreeMap::new();
        for (owner, range) in &self.owners {
            for (local, (id, natural)) in owner
                .parameter_ids
                .iter()
                .zip(&owner.parameter_values)
                .enumerate()
            {
                parameters.insert(id.clone(), make(id, *natural, range.start + local));
            }
        }
        parameters
    }

    /// The number of residual parameters the unit reads.
    pub(crate) fn parameter_count(&self) -> usize {
        self.owners
            .iter()
            .map(|(owner, _)| owner.parameter_ids.len())
            .sum()
    }

    /// The scored records in visit order, as `insert_logits` reads them.
    pub(crate) fn scored_records<'p>(
        visits: &[VisitRows],
        predictions: &[&'p Prediction],
    ) -> Vec<&'p Prediction> {
        visits
            .iter()
            .flat_map(|visit| visit.entries.iter().map(|e| predictions[e.position]))
            .collect()
    }

    /// The number of records the unit reads: every scored record, and a curve's knots.
    pub(crate) fn entry_count(visits: &[VisitRows]) -> usize {
        visits.iter().map(|visit| visit.entries.len()).sum()
    }

    /// The number of scored records.
    pub(crate) fn record_count(visits: &[VisitRows]) -> usize {
        visits
            .iter()
            .flat_map(|visit| &visit.entries)
            .filter(|entry| entry.obs.value.is_some() || entry.obs.limits.direction().is_some())
            .count()
    }
}

/// `visits` with each record's prediction dual `dual(position)`.
pub(crate) fn with_duals<D>(
    visits: &[VisitRows],
    mut dual: impl FnMut(usize) -> Result<D>,
) -> Result<Vec<Visit<D>>> {
    visits
        .iter()
        .map(|visit| {
            Ok(Visit {
                time: visit.time,
                entries: visit
                    .entries
                    .iter()
                    .map(|e| Ok((e.member, e.obs, dual(e.position)?)))
                    .collect::<Result<_>>()?,
            })
        })
        .collect()
}

/// `-ln f` of one record under one state's emission.
fn emission_nll<D: DualNumber>(
    emission: &CompiledCustomLikelihood,
    obs: &Obs,
    prediction: &D,
    parameters: &BTreeMap<SemanticId, D>,
) -> Result<D> {
    let definitions = BTreeMap::new();
    let (expression, observation) = match obs.value {
        Some(y) => (&emission.observed_nll, Some(y)),
        None => {
            let direction = obs.limits.direction().ok_or_else(|| {
                MantraError::Validation("a censored record carries no censoring limit".into())
            })?;
            (emission.censored_slot(direction)?, None)
        }
    };
    evaluate_likelihood_expression_forward_with_lag(
        expression,
        &definitions,
        parameters,
        prediction,
        observation,
        obs.limits,
        None,
    )
}

/// What a within-state correlation adds to the two members' independent normal terms (issue
/// #386): the bivariate normal's `-ln f` less the product of its margins',
/// `0.5 ln(1 - rho^2) + (rho^2 (z_a^2 + z_b^2) - 2 rho z_a z_b) / (2 (1 - rho^2))`.
fn correlation_term<D: DualNumber>(
    unit: &Unit<'_>,
    correlation: &CompiledStateCorrelation,
    sides: [(&Obs, &D); 2],
    parameters: &BTreeMap<SemanticId, D>,
    dimension: usize,
) -> Result<D> {
    let definitions = BTreeMap::new();
    let mut z = Vec::with_capacity(2);
    for (slot, (obs, prediction)) in sides.iter().enumerate() {
        let y = obs.value.ok_or_else(|| {
            MantraError::Unsupported(format!(
                "hidden chain {}: a censored record of a correlated member has no bivariate \
normal mass (issue #386)",
                unit.label
            ))
        })?;
        let evaluate = |expression| {
            evaluate_likelihood_expression_forward_with_lag(
                expression,
                &definitions,
                parameters,
                *prediction,
                Some(y),
                obs.limits,
                None,
            )
        };
        let mu = evaluate(&correlation.location[slot])?;
        let sigma = evaluate(&correlation.scale[slot])?;
        z.push(D::constant(y, dimension).subtract(&mu).divide(&sigma));
    }
    let rho = logit_dual(unit.tables, &correlation.rho, parameters, dimension)?;
    let rho2 = rho.multiply(&rho);
    let one_minus = D::constant(1.0, dimension).subtract(&rho2);
    let squares = z[0].multiply(&z[0]).add(&z[1].multiply(&z[1]));
    let cross = rho.multiply(&z[0]).multiply(&z[1]).scale(2.0);
    let quadratic = rho2
        .multiply(&squares)
        .subtract(&cross)
        .divide(&one_minus.scale(2.0));
    Ok(one_minus.log()?.scale(0.5).add(&quadratic))
}

/// `-ln` of a visit's emission in state `k`: the product of the present members' emissions, and
/// each declared correlation of two present members.
fn visit_nll<D: DualNumber>(
    unit: &Unit<'_>,
    visit: &Visit<D>,
    k: usize,
    parameters: &BTreeMap<SemanticId, D>,
    dimension: usize,
) -> Result<D> {
    let mut total: Option<D> = None;
    for (member, obs, prediction) in &visit.entries {
        let emission = &unit.members[*member].1[k].emission;
        let term = emission_nll(emission, obs, prediction, parameters)?;
        total = Some(match total {
            None => term,
            Some(sum) => sum.add(&term),
        });
    }
    let total = total.expect("a visit has a record");
    Ok(
        match correlations_nll(unit, visit, k, parameters, dimension)? {
            Some(correlation) => total.add(&correlation),
            None => total,
        },
    )
}

/// What the declared correlations of the pairs present at `visit` add to its independent emission
/// terms in state `k` (issue #386), or `None` when no correlated pair is present.
pub(crate) fn correlations_nll<D: DualNumber>(
    unit: &Unit<'_>,
    visit: &Visit<D>,
    k: usize,
    parameters: &BTreeMap<SemanticId, D>,
    dimension: usize,
) -> Result<Option<D>> {
    let mut total: Option<D> = None;
    for correlation in unit.correlations {
        let Some(state) = &correlation.states[k] else {
            continue;
        };
        let find = |m: usize| visit.entries.iter().find(|(member, _, _)| *member == m);
        if let (Some(a), Some(b)) = (find(correlation.members[0]), find(correlation.members[1])) {
            let term = correlation_term(
                unit,
                state,
                [(&a.1, &a.2), (&b.1, &b.2)],
                parameters,
                dimension,
            )?;
            total = Some(match total {
                None => term,
                Some(sum) => sum.add(&term),
            });
        }
    }
    Ok(total)
}

/// `-ln p(y_1..y_T)` of `unit` over its `visits` (a chain's forward marginal, or the sum of the
/// records' distance laws), with `parameters` holding a dual for every
/// residual parameter the unit reads (and its expression logits). `dimension` is the dual
/// dimension; no visit scores zero.
#[allow(clippy::needless_range_loop)]
pub(crate) fn forward_nll<D: DualNumber>(
    unit: &Unit<'_>,
    visits: &[Visit<D>],
    parameters: &BTreeMap<SemanticId, D>,
    dimension: usize,
) -> Result<D> {
    if visits.is_empty() {
        return Ok(D::constant(0.0, dimension));
    }
    let chain = unit.tables;
    if let Some(law) = unit.geometric {
        return crate::geometric::visit_nll(law, chain, visits, parameters, dimension);
    }
    let hmm = chain.hidden_markov.as_ref().ok_or_else(|| {
        MantraError::Validation("the likelihood is not a hidden-Markov chain".into())
    })?;
    let states = hmm.states.len();
    let log_initial = log_softmax(&hmm.initial, chain, parameters, dimension)?;
    // A continuous-time chain's `Q` does not depend on `dt`, so it is built once per subject; its
    // `exp(Q dt)` is rebuilt every step below (issue #82, stage 8f). A discrete chain's own
    // `log_transition` is likewise built once and reused unless a step has its own gap terms. A
    // continuous-time chain's `hmm.transition` rows are present but empty (one per state, not
    // genuinely absent -- `build()` initializes every discrete row unconditionally), so this must
    // be skipped rather than computed and discarded: `log_softmax` of an empty row is `log(0)`, a
    // domain error, not an empty (and therefore harmless-if-unused) result.
    let generator: Option<crate::hidden_markov_generator::Mat<D>> = if hmm.is_continuous_time() {
        Some(generator_matrix(chain, parameters, dimension)?)
    } else {
        None
    };
    let log_transition: Vec<Vec<D>> = if hmm.is_continuous_time() {
        Vec::new()
    } else {
        hmm.transition
            .iter()
            .map(|row| log_softmax(row, chain, parameters, dimension))
            .collect::<Result<_>>()?
    };
    let mut alpha: Vec<D> = Vec::with_capacity(states);
    for (k, initial) in log_initial.iter().enumerate() {
        alpha.push(initial.subtract(&visit_nll(unit, &visits[0], k, parameters, dimension)?));
    }
    for (step, visit) in visits[1..].iter().enumerate() {
        let step_rows: Option<Vec<Vec<D>>> = if let Some(q) = &generator {
            let dt = visit.time - visits[step].time;
            Some(continuous_time_log_transition(q, dt)?)
        } else if hmm.has_gap_terms() {
            let dt = visit.time - visits[step].time;
            let rows = gap_logit_rows(chain, parameters, dt, dimension)?;
            Some(
                rows.iter()
                    .map(|row| log_softmax_values(row, dimension))
                    .collect::<Result<_>>()?,
            )
        } else {
            None
        };
        let log_transition = step_rows.as_ref().unwrap_or(&log_transition);
        let mut next = Vec::with_capacity(states);
        for k in 0..states {
            let arrivals: Vec<D> = (0..states)
                .map(|j| alpha[j].add(&log_transition[j][k]))
                .collect();
            next.push(
                logsumexp(&arrivals, dimension)?
                    .subtract(&visit_nll(unit, visit, k, parameters, dimension)?),
            );
        }
        alpha = next;
    }
    Ok(logsumexp(&alpha, dimension)?.scale(-1.0))
}

/// The subject's expression logits of `unit` read from its scored records (issue #385), or none
/// when it has no scored record.
fn unit_logits(unit: &Unit<'_>, scored: &[&Prediction]) -> Result<BTreeMap<SemanticId, f64>> {
    if scored.is_empty() {
        return Ok(BTreeMap::new());
    }
    subject_logits(unit.tables, unit.label, scored.iter().copied())
}

/// The value of every chain's forward marginal over `predictions`, summed. Records of other
/// endpoints are ignored (their per-record scores are added by the caller).
pub(crate) fn value_for_plan(
    model: &mantra_model::ExecutableModelPlan,
    predictions: &[Prediction],
) -> Result<f64> {
    let mut total = 0.0;
    for unit in units(model) {
        let members = unit.select(predictions, |p| p);
        let visits = unit.visits(&members)?;
        let mut parameters = unit.parameters(|_, value, _| SecondOrderDual::constant(value, 0));
        let logits = unit_logits(&unit, &Unit::scored_records(&visits, &members))?;
        parameters.extend(
            logits
                .into_iter()
                .map(|(id, value)| (id, SecondOrderDual::constant(value, 0))),
        );
        let visits = with_duals(&visits, |i| {
            Ok(SecondOrderDual::constant(members[i].prediction, 0))
        })?;
        total += forward_nll(&unit, &visits, &parameters, 0)?.value;
    }
    Ok(total)
}

/// Value, eta gradient and eta Hessian (dimension `q`) of every chain's forward marginal, from
/// the second-order prediction sensitivities. Other endpoints' records are ignored. A
/// single-endpoint chain's marginal is also recorded in `endpoints`; a shared chain's has no
/// endpoint term (issue #386).
#[allow(clippy::type_complexity, clippy::needless_range_loop)]
pub(crate) fn eta_second_order(
    model: &mantra_model::ExecutableModelPlan,
    sensitivities: &[crate::PredictionSecondOrderSensitivity],
    q: usize,
    endpoints: &mut crate::objective_decomposition::EndpointTerms,
) -> Result<(f64, Vec<f64>, Vec<Vec<f64>>)> {
    let mut value = 0.0;
    let mut gradient = vec![0.0; q];
    let mut hessian = vec![vec![0.0; q]; q];
    for unit in units(model) {
        let members = unit.select(sensitivities, |s| &s.prediction);
        let predictions: Vec<&Prediction> = members.iter().map(|s| &s.prediction).collect();
        let visits = unit.visits(&predictions)?;
        let mut parameters = unit.parameters(|_, value, _| SecondOrderDual::constant(value, q));
        insert_logits(
            unit.tables,
            unit.label,
            &Unit::scored_records(&visits, &predictions),
            &mut parameters,
            |first| {
                crate::state_likelihood::carried_second(first)?
                    .iter()
                    .map(|dual| second_tail(dual, q))
                    .collect()
            },
        )?;
        let records = Unit::record_count(&visits);
        let visits = with_duals(&visits, |i| {
            let s = members[i];
            Ok(SecondOrderDual {
                value: s.prediction.prediction,
                gradient: s.eta_gradient.clone(),
                hessian: mantra_model::FlatSquare::from_rows(&s.eta_hessian),
            })
        })?;
        let total = forward_nll(&unit, &visits, &parameters, q)?;
        value += total.value;
        // A single-endpoint chain's term is its forward marginal over every scored record (issue
        // #225).
        if unit.shared.is_none() {
            endpoints.block(unit.members[0].0, total.value, records);
        }
        for i in 0..q {
            gradient[i] += total.gradient[i];
            for j in 0..q {
                hessian[i][j] += total.hessian[i][j];
            }
        }
    }
    Ok((value, gradient, hessian))
}

/// Value and eta gradient (dimension `q`) from first-order sensitivities: the forward marginal's
/// gradient by `SecondOrderDual` with the (unused) Hessian carried as zeros.
pub(crate) fn eta_first_order(
    model: &mantra_model::ExecutableModelPlan,
    sensitivities: &[crate::PredictionSensitivity],
    q: usize,
) -> Result<(f64, Vec<f64>)> {
    let mut value = 0.0;
    let mut gradient = vec![0.0; q];
    for unit in units(model) {
        let members = unit.select(sensitivities, |s| &s.prediction);
        let predictions: Vec<&Prediction> = members.iter().map(|s| &s.prediction).collect();
        let visits = unit.visits(&predictions)?;
        let mut parameters = unit.parameters(|_, value, _| SecondOrderDual::constant(value, q));
        insert_logits(
            unit.tables,
            unit.label,
            &Unit::scored_records(&visits, &predictions),
            &mut parameters,
            |first| {
                carried_as_second(first)?
                    .iter()
                    .map(|dual| second_tail(dual, q))
                    .collect()
            },
        )?;
        let visits = with_duals(&visits, |i| {
            let s = members[i];
            let mut dual = SecondOrderDual::constant(s.prediction.prediction, q);
            dual.gradient = s.eta_derivatives.clone();
            Ok(dual)
        })?;
        let total = forward_nll(&unit, &visits, &parameters, q)?;
        value += total.value;
        for (g, d) in gradient.iter_mut().zip(&total.gradient) {
            *g += d;
        }
    }
    Ok((value, gradient))
}

/// One record's prediction with its `[fixed_log; latent]` gradient and Hessian, as the eta-only and
/// the occasion-aware second-order passes both produce them.
pub(crate) struct JointRow<'a> {
    pub prediction: &'a Prediction,
    pub gradient: &'a [f64],
    pub hessian: std::borrow::Cow<'a, mantra_model::FlatSquare>,
}

/// Value, gradient and Hessian in the joint `[fixed_log; residual_log; eta]` coordinate (dimension
/// `p + r + q`) of every chain's forward marginal. Predictions carry their `[fixed; eta]`
/// derivatives (mapped into the joint layout); each residual parameter is a dual on its own chart,
/// exactly as the per-record joint path chains it.
#[allow(clippy::type_complexity, clippy::needless_range_loop)]
pub(crate) fn joint_second_order(
    model: &mantra_model::ExecutableModelPlan,
    sensitivities: &[JointRow<'_>],
    p: usize,
    r: usize,
    q: usize,
) -> Result<(f64, Vec<f64>, Vec<Vec<f64>>)> {
    let n = p + r + q;
    let chart = model.residual_chart_derivatives();
    let struct_index = |k: usize| if k < p { k } else { p + r + (k - p) };
    let mut value = 0.0;
    let mut gradient = vec![0.0; n];
    let mut hessian = vec![vec![0.0; n]; n];
    for unit in units(model) {
        let mut parameters = unit.parameters(|_, natural, a| {
            let mut dual = SecondOrderDual::constant(natural, n);
            dual.gradient[p + a] = chart[a].0;
            dual.hessian[p + a][p + a] = chart[a].1;
            dual
        });
        let members = unit.select(sensitivities, |s| s.prediction);
        let predictions: Vec<&Prediction> = members.iter().map(|s| s.prediction).collect();
        let visits = unit.visits(&predictions)?;
        insert_logits(
            unit.tables,
            unit.label,
            &Unit::scored_records(&visits, &predictions),
            &mut parameters,
            |first| {
                carried_as_second(first)?
                    .iter()
                    .map(|carried| {
                        let carried = second_tail(carried, p + q)?;
                        let mut dual = SecondOrderDual::constant(carried.value, n);
                        for a in 0..p + q {
                            dual.gradient[struct_index(a)] = carried.gradient[a];
                            for b in 0..p + q {
                                dual.hessian[struct_index(a)][struct_index(b)] =
                                    carried.hessian[a][b];
                            }
                        }
                        Ok(dual)
                    })
                    .collect()
            },
        )?;
        let visits = with_duals(&visits, |i| {
            let s = members[i];
            let mut dual = SecondOrderDual::constant(s.prediction.prediction, n);
            for a in 0..p + q {
                dual.gradient[struct_index(a)] = s.gradient[a];
                for b in 0..p + q {
                    dual.hessian[struct_index(a)][struct_index(b)] = s.hessian[a][b];
                }
            }
            Ok(dual)
        })?;
        let total = forward_nll(&unit, &visits, &parameters, n)?;
        value += total.value;
        for i in 0..n {
            gradient[i] += total.gradient[i];
            for j in 0..n {
                hessian[i][j] += total.hessian[i][j];
            }
        }
    }
    Ok((value, gradient, hessian))
}

/// Value and gradient in the joint `[fixed_log; residual_log; eta]` coordinate of every chain's
/// forward marginal, from first-order prediction sensitivities (each row is a prediction with its
/// `[fixed_log; eta]` gradient). Follows `eta_first_order`: the forward recursion runs on
/// `SecondOrderDual` with the unused Hessian carried as zeros, so the gradient is exactly
/// `joint_second_order`'s. A plan without a chain returns zeros without building anything.
#[allow(clippy::type_complexity)]
pub(crate) fn joint_first_order(
    model: &mantra_model::ExecutableModelPlan,
    rows: &[(&Prediction, &[f64])],
    p: usize,
    r: usize,
    q: usize,
) -> Result<(f64, Vec<f64>)> {
    let n = p + r + q;
    if !has_units(model) {
        return Ok((0.0, vec![0.0; n]));
    }
    let joint: Vec<JointRow<'_>> = rows
        .iter()
        .map(|&(prediction, gradient)| JointRow {
            prediction,
            gradient,
            hessian: std::borrow::Cow::Owned(mantra_model::FlatSquare::zeros(gradient.len())),
        })
        .collect();
    let (value, gradient, _) = joint_second_order(model, &joint, p, r, q)?;
    Ok((value, gradient))
}

/// Directional derivatives, one per entry of `directions` (each of length `p + r + q`, in the
/// `[fixed_log; residual; eta]` coordinate), of every chain's forward marginal. The dual dimension
/// is the number of directions: a prediction's gradient is its directional derivatives, a residual
/// parameter's is `chart' * direction[p + a]`.
pub(crate) fn directional(
    model: &mantra_model::ExecutableModelPlan,
    sensitivities: &[crate::PredictionDirectionalSensitivity],
    directions: &[Vec<f64>],
    p: usize,
) -> Result<Vec<f64>> {
    let m = directions.len();
    let chart = model.residual_chart_derivatives();
    let mut result = vec![0.0; m];
    for unit in units(model) {
        let mut parameters = unit.parameters(|_, natural, a| {
            let mut dual = SecondOrderDual::constant(natural, m);
            for (d, direction) in directions.iter().enumerate() {
                dual.gradient[d] = chart[a].0 * direction[p + a];
            }
            dual
        });
        let members = unit.select(sensitivities, |s| &s.prediction);
        let predictions: Vec<&Prediction> = members.iter().map(|s| &s.prediction).collect();
        let visits = unit.visits(&predictions)?;
        insert_logits(
            unit.tables,
            unit.label,
            &Unit::scored_records(&visits, &predictions),
            &mut parameters,
            |first| {
                Ok(crate::state_likelihood::carried_first(first)?
                    .iter()
                    .map(|value| {
                        let mut dual = SecondOrderDual::constant(value.value, m);
                        dual.gradient.clone_from(&value.derivatives);
                        dual
                    })
                    .collect())
            },
        )?;
        let visits = with_duals(&visits, |i| {
            let mut dual = SecondOrderDual::constant(members[i].prediction.prediction, m);
            dual.gradient = members[i].directional_derivatives.clone();
            Ok(dual)
        })?;
        let total = forward_nll(&unit, &visits, &parameters, m)?;
        for (r, g) in result.iter_mut().zip(&total.gradient) {
            *r += g;
        }
    }
    Ok(result)
}

/// The mixed second derivative `d/dv [d nll / d eta_k]` (`v` a fixed-effect direction) of every
/// chain's forward marginal. The carrier is `q` eta columns plus the direction column; only the
/// `(eta_k, v)` Hessian entries are read, and those need just each prediction's eta gradient,
/// direction derivative and eta-direction cross term.
pub(crate) fn eta_theta_cross(
    model: &mantra_model::ExecutableModelPlan,
    sensitivities: &[crate::PredictionConditionalModeDirectionalSensitivity],
    q: usize,
) -> Result<Vec<f64>> {
    let mut cross = vec![0.0; q];
    for unit in units(model) {
        let members = unit.select(sensitivities, |s| &s.prediction);
        let predictions: Vec<&Prediction> = members.iter().map(|s| &s.prediction).collect();
        let visits = unit.visits(&predictions)?;
        let mut parameters = unit.parameters(|_, value, _| SecondOrderDual::constant(value, q + 1));
        // The pass carries the state over `q` eta columns and the direction column, as the
        // prediction's own gradient and cross terms are laid out.
        insert_logits(
            unit.tables,
            unit.label,
            &Unit::scored_records(&visits, &predictions),
            &mut parameters,
            |first| {
                crate::state_likelihood::carried_second(first)?
                    .iter()
                    .map(|dual| second_tail(dual, q + 1))
                    .collect()
            },
        )?;
        let visits = with_duals(&visits, |i| {
            let s = members[i];
            let mut dual = SecondOrderDual::constant(s.prediction.prediction, q + 1);
            for k in 0..q {
                dual.gradient[k] = s.eta_gradient[k];
                dual.hessian[k][q] = s.eta_theta_directional_cross[k];
                dual.hessian[q][k] = s.eta_theta_directional_cross[k];
            }
            dual.gradient[q] = s.theta_directional_derivative;
            Ok(dual)
        })?;
        let total = forward_nll(&unit, &visits, &parameters, q + 1)?;
        for (k, c) in cross.iter_mut().enumerate() {
            *c += total.hessian[k][q];
        }
    }
    Ok(cross)
}

/// What the checkpointed adjoint needs from the chains before its backward sweep: the
/// subject-level `d nll / d prediction` of every scored record (the cotangent seed, which for a
/// chain depends on every record and so cannot be produced record by record), and the
/// residual-coordinate gradient.
pub(crate) struct AdjointSeed {
    /// `(source_row, endpoint)` -> `d nll / d prediction` for a scored hidden-Markov record.
    pub prediction_gradient: std::collections::HashMap<(usize, usize), f64>,
    /// `(plan-wide residual coordinate, d nll / d coordinate)`.
    pub residual_gradient: Vec<(usize, f64)>,
    /// `(source_row, endpoint)` -> `d nll / d state` of the chain's expression-logit states
    /// (issue #385), in `state_reads` order, on the first scored record, which the logit is read
    /// from; the backward sweep carries it to the parameters the logit's expression reads.
    pub state_gradient: std::collections::HashMap<(usize, usize), Vec<f64>>,
}

pub(crate) fn adjoint_seed(
    model: &mantra_model::ExecutableModelPlan,
    predictions: &[Prediction],
) -> Result<AdjointSeed> {
    let chart = model.residual_chart_derivatives();
    let mut seed = AdjointSeed {
        prediction_gradient: std::collections::HashMap::new(),
        residual_gradient: Vec::new(),
        state_gradient: std::collections::HashMap::new(),
    };
    for unit in units(model) {
        let members = unit.select(predictions, |p| p);
        let visits = unit.visits(&members)?;
        let records = Unit::entry_count(&visits);
        let params = unit.parameter_count();
        let logits = logit_states(unit.tables).len();
        let dimension = records + params + logits;
        let mut coordinates = Vec::with_capacity(params);
        let mut parameters = unit.parameters(|_, natural, a| {
            let mut dual = SecondOrderDual::constant(natural, dimension);
            dual.gradient[records + coordinates.len()] = chart[a].0;
            coordinates.push(a);
            dual
        });
        let scored = Unit::scored_records(&visits, &members);
        // Each expression logit is its own slot after the residual ones (issue #385).
        insert_logits(unit.tables, unit.label, &scored, &mut parameters, |first| {
            let state = first.state.as_ref().expect("checked by subject_logits");
            Ok(logit_states(unit.tables)
                .iter()
                .enumerate()
                .map(|(l, id)| {
                    let mut dual = SecondOrderDual::constant(state.values[id], dimension);
                    dual.gradient[records + params + l] = 1.0;
                    dual
                })
                .collect())
        })?;
        let mut slot = 0;
        let mut slots = vec![0; members.len()];
        for visit in &visits {
            for entry in &visit.entries {
                slots[entry.position] = slot;
                slot += 1;
            }
        }
        let duals = with_duals(&visits, |i| {
            let mut dual = SecondOrderDual::constant(members[i].prediction, dimension);
            dual.gradient[slots[i]] = 1.0;
            Ok(dual)
        })?;
        let total = forward_nll(&unit, &duals, &parameters, dimension)?;
        for visit in &visits {
            for entry in &visit.entries {
                let record = members[entry.position];
                seed.prediction_gradient.insert(
                    (record.source_row, record.endpoint),
                    total.gradient[slots[entry.position]],
                );
            }
        }
        for (local, a) in coordinates.iter().enumerate() {
            seed.residual_gradient
                .push((*a, total.gradient[records + local]));
        }
        if let (Some(first), true) = (scored.first(), logits > 0) {
            seed.state_gradient.insert(
                (first.source_row, first.endpoint),
                total.gradient[records + params..].to_vec(),
            );
        }
    }
    Ok(seed)
}

/// Rejects a hidden-Markov endpoint in the arrow-structured (block-eliminated, washout-truncated)
/// occasion paths. Those assume each occasion's random effects couple to the rest of the subject
/// only through the shared eta block; a hidden chain couples every pair of records, hence every pair
/// of occasion blocks, so the truncation would silently drop real curvature.
pub(crate) fn reject_arrow_structured(
    model: &mantra_model::ExecutableModelPlan,
    context: &str,
) -> Result<()> {
    if model
        .endpoints
        .iter()
        .any(|endpoint| is_subject_scored(&endpoint.residual))
    {
        return Err(MantraError::Unsupported(format!(
            "{context} assumes occasion blocks couple only through the shared eta block, but a \
hidden_markov_likelihood couples every pair of records across occasions; use the dense \
occasion-aware carrier"
        )));
    }
    Ok(())
}

/// A row of compiled relative logits at the chain's current natural parameter values and the
/// subject's expression logits `subject` (issue #385).
pub(crate) fn natural_logits(
    chain: &CompiledCustomLikelihood,
    logits: &[CompiledHmmLogit],
    subject: &BTreeMap<SemanticId, f64>,
) -> Result<Vec<f64>> {
    logits
        .iter()
        .map(|logit| logit_natural(chain, logit, subject))
        .collect()
}

/// `softmax` of a row of compiled relative logits at the chain's current natural parameter values
/// and the subject's expression logits.
pub(crate) fn probabilities(
    chain: &CompiledCustomLikelihood,
    logits: &[CompiledHmmLogit],
    subject: &BTreeMap<SemanticId, f64>,
) -> Result<Vec<f64>> {
    let values = natural_logits(chain, logits, subject)?;
    let max = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let total: f64 = values.iter().map(|v| math::exp(v - max)).sum();
    Ok(values.iter().map(|v| math::exp(v - max) / total).collect())
}

/// The natural-scale transition probabilities at gap `dt` (rows sum to one): each base logit plus its
/// gap terms, then softmax -- or, for a continuous-time chain (issue #82, stage 8f), `exp(Q dt)`
/// (`dt = None` reads as `dt = 0`, the identity: only `ChainSampler::new` ever calls this with
/// `None`, as an initial value a continuous-time chain's own `has_gap_terms` guarantees is always
/// discarded in favor of a real `dt` before it is read).
pub(crate) fn transition_probabilities_at(
    chain: &CompiledCustomLikelihood,
    subject: &BTreeMap<SemanticId, f64>,
    dt: Option<f64>,
) -> Result<Vec<Vec<f64>>> {
    let hmm = chain.hidden_markov.as_ref().expect("a hidden-Markov chain");
    if hmm.is_continuous_time() {
        let dimension = 0;
        let constants: BTreeMap<SemanticId, mantra_model::ForwardValue> = chain
            .parameter_ids
            .iter()
            .zip(&chain.parameter_values)
            .chain(subject.iter())
            .map(|(id, value)| {
                (
                    id.clone(),
                    mantra_model::ForwardValue::constant(*value, dimension),
                )
            })
            .collect();
        let q = generator_matrix(chain, &constants, dimension)?;
        let qt: crate::hidden_markov_generator::Mat<mantra_model::ForwardValue> = q
            .iter()
            .map(|row| {
                row.iter()
                    .map(|entry| entry.scale(dt.unwrap_or(0.0)))
                    .collect()
            })
            .collect();
        let p = crate::hidden_markov_generator::matrix_exp_dual(&qt)?;
        return Ok(p
            .iter()
            .map(|row| row.iter().map(|entry| entry.value).collect())
            .collect());
    }
    let mut rows = Vec::with_capacity(hmm.transition.len());
    for (j, row) in hmm.transition.iter().enumerate() {
        let mut values = Vec::with_capacity(row.len());
        for (k, logit) in row.iter().enumerate() {
            let mut value = logit_natural(chain, logit, subject)?;
            if let Some(dt) = dt {
                for term in &hmm.transition_gap[j][k] {
                    let coefficient = match term.coefficient {
                        mantra_model::CompiledLagCoefficient::Constant(v) => v,
                        mantra_model::CompiledLagCoefficient::Residual(i) => {
                            chain.parameter_values[i]
                        }
                    };
                    value += coefficient * gap_value(term.transform, dt)?;
                }
            }
            values.push(value);
        }
        let max = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let total: f64 = values.iter().map(|v| math::exp(v - max)).sum();
        rows.push(values.iter().map(|v| math::exp(v - max) / total).collect());
    }
    Ok(rows)
}

/// A sampler for one chain (a single-endpoint chain or a shared one, issue #386): draws the
/// latent path visit by visit and each record's emission from the current state's own stand-alone
/// likelihood. One step per scored record of a single-endpoint chain, and per visit of a shared
/// one, mirroring the likelihood's rule exactly. The second member of a correlated pair present at
/// a visit is drawn from its normal law conditional on the first's draw, so the pair is the
/// bivariate normal the likelihood scores.
pub(crate) struct ChainSampler {
    chain: CompiledCustomLikelihood,
    /// The subject's expression logits (issue #385).
    logits: BTreeMap<SemanticId, f64>,
    /// `emissions[member][state]`.
    emissions: Vec<Vec<ResidualError>>,
    correlations: Vec<CompiledHmmCorrelation>,
    /// Every parameter the chain reads, at its value, for a correlation's location and scale.
    parameters: BTreeMap<SemanticId, SecondOrderDual>,
    shared: bool,
    initial: Vec<f64>,
    transition: Vec<Vec<f64>>,
    state: Option<usize>,
    previous_time: Option<f64>,
    /// The draws of the current visit: `(member, value, prediction)`.
    visit: Vec<(usize, f64, f64)>,
}

impl ChainSampler {
    pub(crate) fn new(unit: &Unit<'_>, logits: BTreeMap<SemanticId, f64>) -> Result<Self> {
        let chain = unit.tables;
        let hmm = chain.hidden_markov.as_ref().ok_or_else(|| {
            MantraError::Validation("the likelihood is not a hidden-Markov chain".into())
        })?;
        Ok(Self {
            emissions: unit
                .members
                .iter()
                .map(|(_, states)| {
                    states
                        .iter()
                        .map(|state| ResidualError::Custom(state.emission.clone()))
                        .collect()
                })
                .collect(),
            correlations: unit.correlations.to_vec(),
            parameters: unit.parameters(|_, value, _| SecondOrderDual::constant(value, 0)),
            shared: unit.shared.is_some(),
            initial: probabilities(chain, &hmm.initial, &logits)?,
            transition: transition_probabilities_at(chain, &logits, None)?,
            chain: chain.clone(),
            logits,
            state: None,
            previous_time: None,
            visit: Vec::new(),
        })
    }

    /// Errors unless every state can score a record of `member` censored in `direction`: a
    /// template censored record must be simulable *and* scorable, so a discrete emission (no CDF
    /// branch) rejects it.
    pub(crate) fn require_censoring(
        &self,
        member: usize,
        direction: mantra_types::CensoringDirection,
    ) -> Result<()> {
        for emission in &self.emissions[member] {
            if let ResidualError::Custom(custom) = emission {
                custom.censored_slot(direction)?;
            }
        }
        Ok(())
    }

    fn pick(probabilities: &[f64], u: f64) -> usize {
        let mut cumulative = 0.0;
        for (k, p) in probabilities.iter().enumerate() {
            cumulative += p;
            if u < cumulative {
                return k;
            }
        }
        probabilities.len() - 1
    }

    /// `expression` at the parameters' values and `prediction`.
    fn natural(&self, expression: &mantra_model::Expression, prediction: f64) -> Result<f64> {
        Ok(evaluate_likelihood_expression_forward_with_lag(
            expression,
            &BTreeMap::new(),
            &self.parameters,
            &SecondOrderDual::constant(prediction, 0),
            None,
            CensoringLimits::NONE,
            None,
        )?
        .value)
    }

    /// Advances the chain where `time` starts a new step and draws the record's observation of
    /// `member`; returns it with the id of the state that emitted it.
    pub(crate) fn draw(
        &mut self,
        member: usize,
        prediction: f64,
        time: f64,
        rng: &mut crate::rng::KeyedRng,
    ) -> Result<(f64, SemanticId)> {
        let same_visit = self.shared && self.previous_time == Some(time);
        if same_visit && self.visit.iter().any(|(m, _, _)| *m == member) {
            return Err(MantraError::Validation(format!(
                "a hidden chain's member has two scored records at time {time}; a visit holds at \
most one record of each member (issue #386)"
            )));
        }
        if !same_visit {
            let next = match self.state {
                None => Self::pick(&self.initial, rng.sample_uniform()),
                Some(current) => {
                    let has_gap = self
                        .chain
                        .hidden_markov
                        .as_ref()
                        .is_some_and(|hmm| hmm.has_gap_terms());
                    let u = rng.sample_uniform();
                    if has_gap {
                        let dt = time - self.previous_time.expect("a previous scored record");
                        let rows =
                            transition_probabilities_at(&self.chain, &self.logits, Some(dt))?;
                        Self::pick(&rows[current], u)
                    } else {
                        Self::pick(&self.transition[current], u)
                    }
                }
            };
            self.state = Some(next);
            self.previous_time = Some(time);
            self.visit.clear();
        }
        let state = self.state.expect("a state was drawn");
        let mut conditional = None;
        for correlation in &self.correlations {
            let Some(within) = &correlation.states[state] else {
                continue;
            };
            let Some(slot) = correlation.members.iter().position(|m| *m == member) else {
                continue;
            };
            let partner = correlation.members[1 - slot];
            let Some(&(_, y, partner_prediction)) =
                self.visit.iter().find(|(m, _, _)| *m == partner)
            else {
                continue;
            };
            let mu_p = self.natural(&within.location[1 - slot], partner_prediction)?;
            let sigma_p = self.natural(&within.scale[1 - slot], partner_prediction)?;
            let mu = self.natural(&within.location[slot], prediction)?;
            let sigma = self.natural(&within.scale[slot], prediction)?;
            let rho = logit_natural(&self.chain, &within.rho, &self.logits)?;
            let z = rng.sample_standard_normal();
            conditional =
                Some(mu + sigma * (rho * (y - mu_p) / sigma_p + (1.0 - rho * rho).sqrt() * z));
            break;
        }
        let value = match conditional {
            Some(value) => value,
            None => crate::simulate::sample_observation_noise(
                &self.emissions[member][state],
                prediction,
                rng,
            )?,
        };
        self.visit.push((member, value, prediction));
        let id = self.chain.hidden_markov.as_ref().expect("checked").states[state]
            .id
            .clone();
        Ok((value, id))
    }
}
