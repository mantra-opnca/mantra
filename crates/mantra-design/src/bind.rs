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
use mantra_engine::derived_metrics::{PeriodicRegimen, RegimenAction};
use mantra_model::{DoseSeedField, RegimenSeeds};
use mantra_types::{MantraError, Result, SubjectId};
use std::collections::{BTreeMap, BTreeSet};

const LINEAGE_CAP: usize = 32;

/// What of a periodic regimen a decision writes (issue #66): a field of one cycle action, or the
/// period.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum RegimenTarget {
    Action { index: usize, field: DoseSeedField },
    Period,
}

#[derive(Debug, Clone)]
pub(crate) struct ResolvedDecision {
    pub id: String,
    pub kind: DecisionKind,
    /// `Some` when the decision binds into a periodic regimen instead of dose records (then
    /// `records` is empty).
    pub regimen: Option<RegimenTarget>,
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
        DoseSelector::RegimenAction { .. } | DoseSelector::RegimenPeriod => false,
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
    let mut claimed_regimen: BTreeSet<RegimenTarget> = BTreeSet::new();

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
        let regimen = regimen_target(decision)?;
        if let Some(target) = regimen {
            if !claimed_regimen.insert(target) {
                return Err(MantraError::Validation(format!(
                    "decision `{}` binds a regimen field another decision already binds",
                    decision.id
                )));
            }
        } else {
            moves_times |= field == "time";
        }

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

        // Matched dose records, grouped per subject in execution order. A regimen decision names
        // no dose record: it writes a field of the regimen every metric declares.
        let records = if regimen.is_some() {
            Vec::new()
        } else {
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
            records
        };
        resolved.push(ResolvedDecision {
            id: decision.id.clone(),
            kind: decision.kind,
            regimen,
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
            if template.records.iter().any(|record| {
                matches!(
                    record.event,
                    EventKind::Reset {
                        steady_state: Some(_),
                        ..
                    }
                )
            }) {
                let changed: BTreeSet<&SubjectId> = decision
                    .records
                    .iter()
                    .map(|record| &template.records[record.index].subject)
                    .collect();
                mantra_data::refuse_dose_change_at_steady_state(
                    template
                        .records
                        .iter()
                        .filter(|record| changed.contains(&record.subject)),
                    &format!("decision `{}`", decision.id),
                )?;
            }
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

fn seed_field(kind: DecisionKind) -> DoseSeedField {
    use DoseSeedField as F;
    match kind {
        DecisionKind::EventAmount => F::Amount,
        DecisionKind::EventLag => F::Lag,
        DecisionKind::EventTime | DecisionKind::DoseInterval => F::Time,
        DecisionKind::InfusionRate => F::Rate,
        DecisionKind::InfusionDuration => F::Duration,
    }
}

/// The regimen field a decision writes, or `None` when it binds to dose records. A regimen is
/// shared by the whole population, so a banded or policy decision cannot bind into it.
fn regimen_target(decision: &DecisionVariable) -> Result<Option<RegimenTarget>> {
    let target = match &decision.selector {
        DoseSelector::RegimenAction { index } => {
            if decision.kind == DecisionKind::DoseInterval {
                return Err(MantraError::Validation(format!(
                    "decision `{}`: `dose_interval` binds the regimen period (selector \
`regimen_period`), not one action",
                    decision.id
                )));
            }
            RegimenTarget::Action {
                index: *index,
                field: seed_field(decision.kind),
            }
        }
        DoseSelector::RegimenPeriod => {
            if decision.kind != DecisionKind::DoseInterval {
                return Err(MantraError::Validation(format!(
                    "decision `{}`: the regimen period is decided by `dose_interval` only",
                    decision.id
                )));
            }
            RegimenTarget::Period
        }
        _ => return Ok(None),
    };
    if decision.bands.is_some() || decision.policy.is_some() {
        return Err(MantraError::Validation(format!(
            "decision `{}`: a regimen is shared by every subject, so a regimen decision takes one \
value: no `bands`, no `policy`",
            decision.id
        )));
    }
    Ok(Some(target))
}

/// The regimen fields a candidate assigns (issue #66), in decision order.
#[derive(Debug, Clone, Default)]
pub(crate) struct RegimenPatch {
    pub values: Vec<(RegimenTarget, DecisionKind, f64)>,
}

impl RegimenPatch {
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    /// `regimen` with every assigned field written. As for dose records, one of amount, rate and
    /// duration is decided and the others are derived: a decided rate drops an amount that
    /// duration already fixes, a decided amount or duration drops a rate that the other fixes.
    pub fn apply(&self, regimen: &PeriodicRegimen) -> Result<PeriodicRegimen> {
        let mut patched = regimen.clone();
        for (target, kind, value) in &self.values {
            match target {
                RegimenTarget::Period => patched.period = *value,
                RegimenTarget::Action { index, .. } => {
                    let action = patched.cycle.get_mut(*index).ok_or_else(|| {
                        MantraError::Validation(format!(
                            "a decision binds regimen action {index}, but a metric's regimen has \
only {} action(s)",
                            regimen.cycle.len()
                        ))
                    })?;
                    match (kind, action) {
                        (
                            DecisionKind::EventTime,
                            RegimenAction::Dose { offset, .. }
                            | RegimenAction::Reset { offset, .. },
                        ) => *offset = *value,
                        (
                            DecisionKind::EventAmount,
                            RegimenAction::Dose {
                                amount,
                                rate,
                                duration,
                                ..
                            },
                        ) => {
                            *amount = Some(*value);
                            if rate.is_some() && duration.is_some() {
                                *rate = None;
                            }
                        }
                        (
                            DecisionKind::InfusionRate,
                            RegimenAction::Dose {
                                amount,
                                rate,
                                duration,
                                ..
                            },
                        ) => {
                            *rate = Some(*value);
                            if amount.is_some() && duration.is_some() {
                                *amount = None;
                            }
                        }
                        (
                            DecisionKind::InfusionDuration,
                            RegimenAction::Dose {
                                amount,
                                rate,
                                duration,
                                ..
                            },
                        ) => {
                            *duration = Some(*value);
                            if amount.is_some() && rate.is_some() {
                                *rate = None;
                            }
                        }
                        (DecisionKind::EventLag, RegimenAction::Dose { lag, .. }) => {
                            *lag = Some(*value)
                        }
                        _ => {
                            return Err(MantraError::Validation(format!(
                                "a decision binds regimen action {index}, which is a reset: only \
its offset (`event_time`) can be decided"
                            )))
                        }
                    }
                }
            }
        }
        Ok(patched)
    }
}

impl BindingPlan {
    /// Whether any decision binds into a regimen.
    pub fn has_regimen_decisions(&self) -> bool {
        self.decisions.iter().any(|d| d.regimen.is_some())
    }

    /// Fails early when a regimen decision names an action a metric's regimen does not have, or a
    /// field its action kind cannot take (a reset has an offset only), instead of failing every
    /// candidate at evaluation time.
    pub fn validate_regimens<'a>(
        &self,
        regimens: impl Iterator<Item = &'a PeriodicRegimen>,
    ) -> Result<()> {
        let probe = RegimenPatch {
            values: self
                .decisions
                .iter()
                .filter_map(|d| d.regimen.map(|target| (target, d.kind, 1.0)))
                .collect(),
        };
        for regimen in regimens {
            probe.apply(regimen)?;
        }
        Ok(())
    }

    /// The regimen fields `assignment` writes.
    pub fn regimen_patch(&self, assignment: &Assignment) -> Result<RegimenPatch> {
        let mut patch = RegimenPatch::default();
        for decision in &self.decisions {
            let Some(target) = decision.regimen else {
                continue;
            };
            let values = assignment.get(&decision.id).ok_or_else(|| {
                MantraError::Validation(format!("assignment misses decision `{}`", decision.id))
            })?;
            let [value] = values.as_slice() else {
                return Err(MantraError::Validation(format!(
                    "decision `{}` needs 1 value, assignment has {}",
                    decision.id,
                    values.len()
                )));
            };
            patch.values.push((target, decision.kind, *value));
        }
        Ok(patch)
    }

    /// The decision gradients of the regimen fields at coordinate offsets `offsets` of `total`
    /// coordinates (`None` when no decision binds into a regimen): each regimen decision is one
    /// coordinate, so its field's gradient is that coordinate's unit vector.
    pub fn regimen_seeds(&self, offsets: &[usize], total: usize) -> Option<RegimenSeeds> {
        if !self.has_regimen_decisions() {
            return None;
        }
        let mut seeds = RegimenSeeds {
            period: vec![0.0; total],
            fields: BTreeMap::new(),
        };
        for (decision, offset) in self.decisions.iter().zip(offsets) {
            let mut unit = vec![0.0; total];
            unit[*offset] = 1.0;
            match decision.regimen {
                Some(RegimenTarget::Period) => seeds.period = unit,
                Some(RegimenTarget::Action { index, field }) => {
                    seeds.fields.insert((index, field), unit);
                }
                None => {}
            }
        }
        Some(seeds)
    }
}
