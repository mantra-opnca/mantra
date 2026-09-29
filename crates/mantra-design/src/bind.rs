//! Binding decisions into events (issue #66). A candidate is materialized in two steps: the
//! request is resolved against the template's typed dose tags, subject ids and declared
//! covariates *once* ([`BindingPlan`]); each candidate then rewrites the resolved records of a
//! clone of the template and runs the ordinary validation/ordering of `mantra-data`. Nothing
//! unresolved ever reaches the engine, and selectors never depend on array position.

use crate::report::{Assignment, BindingSummary};
use crate::request::{
    DecisionDomain, DecisionKind, DecisionPolicy, DecisionVariable, DoseSelector,
};
use mantra_data::{CanonicalEventDocument, DoseTagValue, EventKind, SeriesValue};
use mantra_types::{MantraError, Result, SubjectId};
use std::collections::{BTreeMap, BTreeSet};

const LINEAGE_CAP: usize = 32;

#[derive(Debug, Clone)]
pub(crate) struct ResolvedDecision {
    pub id: String,
    pub kind: DecisionKind,
    pub values: Vec<f64>,
    /// Number of values a candidate must supply: 1, the band count, or 2 policy coefficients.
    pub arity: usize,
    /// The resolved covariate policy, when the variable is one.
    pub policy: Option<DecisionPolicy>,
    /// `Some` for a continuous domain: `(lower, upper, initial)`.
    pub continuous: Option<(f64, f64, Option<f64>)>,
    /// `(record index, band, rank within the subject's matched doses, subject first time)`.
    pub records: Vec<ResolvedRecord>,
}

#[derive(Debug, Clone)]
pub(crate) struct ResolvedRecord {
    pub index: usize,
    pub band: usize,
    pub rank: usize,
    pub first_time: f64,
    /// The subject's declared value of the policy covariate (`NaN` when there is no policy).
    pub covariate: f64,
}

impl ResolvedDecision {
    /// The resolved event quantity of `record` at coordinates `values`, and its gradient in this
    /// decision's coordinates (length `arity`): the explicit chain rule from a coordinate to the
    /// event field it binds to.
    pub fn resolve_value(&self, record: &ResolvedRecord, values: &[f64]) -> (f64, Vec<f64>) {
        let mut gradient = vec![0.0; self.arity];
        if let Some(policy) = &self.policy {
            let (value, g) = policy.value_and_gradient(values, record.covariate);
            gradient.copy_from_slice(&g);
            return (value, gradient);
        }
        gradient[record.band] = match self.kind {
            DecisionKind::DoseInterval => record.rank as f64,
            _ => 1.0,
        };
        let value = match self.kind {
            DecisionKind::DoseInterval => {
                record.first_time + record.rank as f64 * values[record.band]
            }
            _ => values[record.band],
        };
        (value, gradient)
    }

    /// Which event field this decision writes.
    pub fn field(&self) -> mantra_model::DoseSeedField {
        use mantra_model::DoseSeedField as F;
        match self.kind {
            DecisionKind::EventAmount => F::Amount,
            DecisionKind::EventLag => F::Lag,
            DecisionKind::EventTime | DecisionKind::DoseInterval => F::Time,
            DecisionKind::InfusionRate => F::Rate,
            DecisionKind::InfusionDuration => F::Duration,
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) struct BindingPlan {
    pub decisions: Vec<ResolvedDecision>,
    /// Subject -> band, per banded decision id.
    pub subject_bands: BTreeMap<String, BTreeMap<SubjectId, usize>>,
    /// Whether any decision moves event times (needs the simultaneity check).
    moves_times: bool,
    /// Human-readable coordinate names, for resolved-value errors.
    decision_labels: Vec<String>,
}

impl BindingPlan {
    /// Total number of decision coordinates and each decision's first coordinate.
    pub fn coordinate_layout(&self) -> (usize, Vec<usize>) {
        let mut offsets = Vec::new();
        let mut total = 0;
        for decision in &self.decisions {
            offsets.push(total);
            total += decision.arity;
        }
        (total, offsets)
    }
}

fn numeric_covariate(
    template: &CanonicalEventDocument,
) -> BTreeMap<(SubjectId, String), Option<f64>> {
    let mut out = BTreeMap::new();
    for record in &template.records {
        if let EventKind::CovariateValue {
            covariate, value, ..
        } = &record.event
        {
            let number = match value {
                Some(SeriesValue::Number(v)) => Some(*v),
                _ => None,
            };
            out.insert((record.subject.clone(), covariate.clone()), number);
        }
    }
    out
}

fn selector_matches(selector: &DoseSelector, subject: &SubjectId, event: &EventKind) -> bool {
    let EventKind::Dose { tags, .. } = event else {
        return false;
    };
    match selector {
        DoseSelector::AllDoses => true,
        DoseSelector::Subjects { subjects } => subjects.contains(subject),
        DoseSelector::DoseTag { tag, level } => {
            matches!(tags.get(tag), Some(DoseTagValue::Level(l)) if l == level)
        }
    }
}

pub(crate) fn resolve(
    template: &CanonicalEventDocument,
    decisions: &[DecisionVariable],
) -> Result<BindingPlan> {
    let covariates = numeric_covariate(template);
    let mut resolved = Vec::new();
    let mut subject_bands: BTreeMap<String, BTreeMap<SubjectId, usize>> = BTreeMap::new();
    let mut claimed: BTreeMap<(usize, &'static str), String> = BTreeMap::new();
    let mut moves_times = false;
    let mut seen_ids = BTreeSet::new();

    for decision in decisions {
        if !seen_ids.insert(decision.id.clone()) {
            return Err(MantraError::Validation(format!(
                "duplicate decision id `{}`",
                decision.id
            )));
        }
        let values = match &decision.domain {
            DecisionDomain::Discrete { values } => {
                if values.is_empty() {
                    return Err(MantraError::Validation(format!(
                        "decision `{}` has an empty discrete domain",
                        decision.id
                    )));
                }
                for value in values {
                    check_value(decision, *value)?;
                }
                let mut sorted = values.clone();
                sorted.sort_by(f64::total_cmp);
                if sorted.windows(2).any(|w| w[0] == w[1]) {
                    return Err(MantraError::Validation(format!(
                        "decision `{}` lists a duplicate discrete value",
                        decision.id
                    )));
                }
                values.clone()
            }
            DecisionDomain::Continuous {
                lower,
                upper,
                initial,
            } => {
                if !(lower.is_finite() && upper.is_finite() && lower < upper) {
                    return Err(MantraError::Validation(format!(
                        "decision `{}`: a continuous domain needs finite lower < upper",
                        decision.id
                    )));
                }
                if let Some(initial) = initial {
                    if !(initial >= lower && initial <= upper) {
                        return Err(MantraError::Validation(format!(
                            "decision `{}`: initial lies outside [lower, upper]",
                            decision.id
                        )));
                    }
                }
                Vec::new()
            }
        };
        let continuous = match &decision.domain {
            DecisionDomain::Continuous {
                lower,
                upper,
                initial,
            } => Some((*lower, *upper, *initial)),
            DecisionDomain::Discrete { .. } => None,
        };
        if decision.policy.is_some() && decision.bands.is_some() {
            return Err(MantraError::Validation(format!(
                "decision `{}`: `policy` and `bands` are exclusive",
                decision.id
            )));
        }
        let field = match decision.kind {
            DecisionKind::EventAmount => "amount",
            DecisionKind::EventLag => "lag",
            DecisionKind::EventTime | DecisionKind::DoseInterval => "time",
            DecisionKind::InfusionRate => "rate",
            DecisionKind::InfusionDuration => "duration",
        };
        moves_times |= field == "time";

        let bands = decision.bands.as_ref();
        if let Some(bands) = bands {
            if bands.cutpoints.iter().any(|c| !c.is_finite())
                || bands.cutpoints.windows(2).any(|w| w[0] >= w[1])
            {
                return Err(MantraError::Validation(format!(
                    "decision `{}`: band cutpoints must be finite and strictly increasing",
                    decision.id
                )));
            }
            let declared = template
                .covariates
                .iter()
                .find(|declaration| declaration.id == bands.covariate);
            if declared.is_none() {
                return Err(MantraError::Validation(format!(
                    "decision `{}`: covariate `{}` is not declared in the event document",
                    decision.id, bands.covariate
                )));
            }
            let mut map = BTreeMap::new();
            for record in &template.records {
                map.entry(record.subject.clone()).or_insert(0usize);
            }
            for (subject, band) in map.iter_mut() {
                match covariates.get(&(subject.clone(), bands.covariate.clone())) {
                    Some(Some(value)) => *band = bands.band_of(*value),
                    _ => {
                        return Err(MantraError::Validation(format!(
                            "decision `{}`: subject {} has no numeric value for covariate `{}`",
                            decision.id, subject.0, bands.covariate
                        )))
                    }
                }
            }
            subject_bands.insert(decision.id.clone(), map);
        }

        let policy_values = match &decision.policy {
            Some(policy) => {
                if !template
                    .covariates
                    .iter()
                    .any(|declaration| declaration.id == policy.covariate())
                {
                    return Err(MantraError::Validation(format!(
                        "decision `{}`: covariate `{}` is not declared in the event document",
                        decision.id,
                        policy.covariate()
                    )));
                }
                Some(subject_covariate_values(template, policy.covariate())?)
            }
            None => None,
        };

        // Matched dose records, grouped per subject in execution order.
        let mut per_subject: BTreeMap<SubjectId, Vec<usize>> = BTreeMap::new();
        for (index, record) in template.records.iter().enumerate() {
            if selector_matches(&decision.selector, &record.subject, &record.event) {
                per_subject
                    .entry(record.subject.clone())
                    .or_default()
                    .push(index);
            }
        }
        if per_subject.is_empty() {
            return Err(MantraError::Validation(format!(
                "decision `{}`: its selector matches no dose record",
                decision.id
            )));
        }
        let mut records = Vec::new();
        for (subject, mut indices) in per_subject {
            indices.sort_by(|a, b| {
                mantra_data::execution_order(&template.records[*a], &template.records[*b])
            });
            let first_time = template.records[indices[0]].time;
            let band = subject_bands
                .get(&decision.id)
                .map(|m| m[&subject])
                .unwrap_or(0);
            for (rank, index) in indices.into_iter().enumerate() {
                if let Some(other) = claimed.insert((index, field), decision.id.clone()) {
                    return Err(MantraError::Validation(format!(
                        "decisions `{other}` and `{}` both bind the `{field}` of source row {}",
                        decision.id, template.records[index].source_row
                    )));
                }
                records.push(ResolvedRecord {
                    index,
                    band,
                    rank,
                    first_time,
                    covariate: policy_values
                        .as_ref()
                        .map_or(f64::NAN, |values| values[&subject]),
                });
            }
        }
        resolved.push(ResolvedDecision {
            id: decision.id.clone(),
            kind: decision.kind,
            values,
            arity: match (&decision.policy, bands) {
                (Some(_), _) => 2,
                (None, Some(bands)) => bands.band_count(),
                (None, None) => 1,
            },
            policy: decision.policy.clone(),
            continuous,
            records,
        });
    }
    let decision_labels = resolved.iter().map(|d| d.id.clone()).collect();
    Ok(BindingPlan {
        decisions: resolved,
        subject_bands,
        moves_times,
        decision_labels,
    })
}

fn check_value(decision: &DecisionVariable, value: f64) -> Result<()> {
    let ok = match decision.kind {
        DecisionKind::EventAmount
        | DecisionKind::DoseInterval
        | DecisionKind::InfusionRate
        | DecisionKind::InfusionDuration => value.is_finite() && value > 0.0,
        DecisionKind::EventTime | DecisionKind::EventLag => value.is_finite() && value >= 0.0,
    };
    if ok {
        Ok(())
    } else {
        Err(MantraError::Validation(format!(
            "decision `{}`: value {value} is outside the natural domain of {:?}",
            decision.id, decision.kind
        )))
    }
}

/// A policy's resolved value must be admissible for the field it writes (a dose, a rate, a
/// duration are positive; a lag or time non-negative); a candidate that resolves outside fails.
fn check_resolved(
    decision: &ResolvedDecision,
    record: &ResolvedRecord,
    value: f64,
    _labels: &[String],
) -> Result<()> {
    // A resolved interval is a dose *time* (the first dose stays at its own time); the interval
    // coordinate itself is checked on assignment.
    let ok = match decision.kind {
        DecisionKind::EventAmount | DecisionKind::InfusionRate | DecisionKind::InfusionDuration => {
            value.is_finite() && value > 0.0
        }
        DecisionKind::DoseInterval | DecisionKind::EventTime | DecisionKind::EventLag => {
            value.is_finite() && value >= 0.0
        }
    };
    if ok {
        Ok(())
    } else {
        Err(MantraError::Validation(format!(
            "decision `{}` resolves to {value} for the subject at record {}, outside the natural \
domain of {:?}",
            decision.id, record.index, decision.kind
        )))
    }
}

impl BindingPlan {
    /// Materialises one candidate: a rewritten clone of `template` plus per-decision lineage.
    pub fn apply(
        &self,
        template: &CanonicalEventDocument,
        assignment: &Assignment,
    ) -> Result<(CanonicalEventDocument, Vec<BindingSummary>)> {
        let mut document = template.clone();
        let mut summaries = Vec::new();
        for decision in &self.decisions {
            let values = assignment.get(&decision.id).ok_or_else(|| {
                MantraError::Validation(format!("assignment misses decision `{}`", decision.id))
            })?;
            if values.len() != decision.arity {
                return Err(MantraError::Validation(format!(
                    "decision `{}` needs {} value(s), assignment has {}",
                    decision.id,
                    decision.arity,
                    values.len()
                )));
            }
            if decision.policy.is_none() {
                for coordinate in values {
                    let ok = match decision.kind {
                        DecisionKind::EventAmount
                        | DecisionKind::DoseInterval
                        | DecisionKind::InfusionRate
                        | DecisionKind::InfusionDuration => {
                            coordinate.is_finite() && *coordinate > 0.0
                        }
                        DecisionKind::EventTime | DecisionKind::EventLag => {
                            coordinate.is_finite() && *coordinate >= 0.0
                        }
                    };
                    if !ok {
                        return Err(MantraError::Validation(format!(
                            "decision `{}`: value {coordinate} is outside the natural domain of \
{:?}",
                            decision.id, decision.kind
                        )));
                    }
                }
            }
            let mut subjects = BTreeSet::new();
            let mut source_rows = Vec::new();
            for record in &decision.records {
                let (value, _) = decision.resolve_value(record, values);
                check_resolved(decision, record, value, &self.decision_labels)?;
                let target = &mut document.records[record.index];
                match (&decision.kind, &mut target.event) {
                    (
                        DecisionKind::EventAmount,
                        EventKind::Dose {
                            amount,
                            rate,
                            duration,
                            ..
                        },
                    ) => {
                        *amount = Some(value);
                        // Rate and duration fix the amount: keep the duration, derive the rate.
                        if rate.is_some() && duration.is_some() {
                            *rate = None;
                        }
                    }
                    (
                        DecisionKind::InfusionRate,
                        EventKind::Dose {
                            amount,
                            rate,
                            duration,
                            ..
                        },
                    ) => {
                        *rate = Some(value);
                        // Amount and duration fix the rate: drop the amount (`rate x duration`).
                        if amount.is_some() && duration.is_some() {
                            *amount = None;
                        }
                    }
                    (
                        DecisionKind::InfusionDuration,
                        EventKind::Dose {
                            amount,
                            rate,
                            duration,
                            ..
                        },
                    ) => {
                        *duration = Some(value);
                        // Keep the amount and derive the rate; a rate-only record keeps its rate.
                        if amount.is_some() && rate.is_some() {
                            *rate = None;
                        }
                    }
                    (DecisionKind::EventLag, EventKind::Dose { lag, .. }) => *lag = Some(value),
                    (
                        DecisionKind::EventTime | DecisionKind::DoseInterval,
                        EventKind::Dose { .. },
                    ) => target.time = value,
                    _ => {
                        return Err(MantraError::Validation(format!(
                            "decision `{}` resolved to a record that is not a dose",
                            decision.id
                        )))
                    }
                }
                subjects.insert(target.subject.clone());
                if source_rows.len() < LINEAGE_CAP {
                    source_rows.push(target.source_row);
                }
            }
            summaries.push(BindingSummary {
                decision: decision.id.clone(),
                records_rewritten: decision.records.len(),
                subjects: subjects.len(),
                truncated: decision.records.len() > LINEAGE_CAP,
                source_rows,
            });
        }
        if self.moves_times {
            check_simultaneity(&document)?;
        }
        Ok((document, summaries))
    }
}

/// A moved event may not silently land on another state action's instant: simultaneous dose/
/// reset records need explicit `order` on every record involved, exactly as for source data.
fn check_simultaneity(document: &CanonicalEventDocument) -> Result<()> {
    type Action = (f64, Option<i32>, usize);
    let mut by_subject: BTreeMap<&SubjectId, Vec<Action>> = BTreeMap::new();
    for record in &document.records {
        if matches!(
            record.event,
            EventKind::Dose { .. } | EventKind::Reset { .. }
        ) {
            by_subject.entry(&record.subject).or_default().push((
                record.time,
                record.order,
                record.source_row,
            ));
        }
    }
    for (subject, mut actions) in by_subject {
        actions.sort_by(|a, b| a.0.total_cmp(&b.0));
        for pair in actions.windows(2) {
            if pair[0].0 == pair[1].0 && (pair[0].1.is_none() || pair[1].1.is_none()) {
                return Err(MantraError::Validation(format!(
                    "candidate places source rows {} and {} of subject {} at the same time {} \
without explicit order: the event order would be ambiguous",
                    pair[0].2, pair[1].2, subject.0, pair[0].0
                )));
            }
        }
    }
    Ok(())
}

/// Numeric value of a declared covariate for every subject (error if any is missing).
pub(crate) fn subject_covariate_values(
    template: &CanonicalEventDocument,
    covariate: &str,
) -> Result<BTreeMap<SubjectId, f64>> {
    let values = numeric_covariate(template);
    let mut out = BTreeMap::new();
    for record in &template.records {
        if out.contains_key(&record.subject) {
            continue;
        }
        match values.get(&(record.subject.clone(), covariate.to_string())) {
            Some(Some(v)) => {
                out.insert(record.subject.clone(), *v);
            }
            _ => {
                return Err(MantraError::Validation(format!(
                    "subject {} has no numeric value for covariate `{covariate}`",
                    record.subject.0
                )))
            }
        }
    }
    Ok(out)
}
