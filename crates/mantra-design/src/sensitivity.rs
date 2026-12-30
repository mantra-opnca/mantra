//! Decision sensitivities (issue #66, stage 3): the gradient of every criterion with respect to the
//! decision coordinates, with a differentiability certificate.
//!
//! The decision coordinates are analysis-only. Each resolved dose record's bound field carries the
//! explicit chain-rule gradient from the coordinates (`ResolvedDecision::resolve_value`) into a
//! [`DecisionSeedLayout`]; the seeded plan runs the #64 metrics with the decision block riding the
//! kernels' own event-boundary machinery (`mantra-engine::dose_events`), so no kernel formula is
//! duplicated here. Population reduction then applies the chain rule of the declared statistic to
//! each realisation's metric gradient — `E[loss(metric_i)]`, never `loss(metric(mean curve))`.
//!
//! Nothing smooths a nonsmooth criterion: an attainment rate, a tie, a plateau, a tangential
//! crossing, an extremum on a moved event, and a near-collision of events are
//! `non_differentiable` with a reason.

use crate::bind::ResolvedDecision;
use crate::evaluate::{error_of, CCriterion, CStat, Context, GroupOutput, Key, Slot};
use crate::report::{Assignment, Denominators};
use crate::request::{ErrorKind, ErrorReduction, Summary};
use crate::worlds::aggregate;
use mantra_data::{canonical_hash, compile_event_document, scenario_fingerprint, EventKind};
use mantra_engine::derived_metrics::{MetricSensitivity, SensitivityStatus};
use mantra_model::{DecisionSeedLayout, DoseSeedField};
use mantra_types::{MantraError, Result, SubjectId};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

pub const DECISION_SENSITIVITY_REPORT_SCHEMA: &str = "mantra.decision-sensitivity-report/v1alpha1";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DecisionSensitivityReport {
    pub schema_version: String,
    pub model_hash: String,
    pub request_hash: String,
    /// The candidate scenario the gradient is taken at.
    pub candidate_fingerprint: String,
    pub point: Assignment,
    /// One entry per decision coordinate, in gradient order.
    pub coordinates: Vec<Coordinate>,
    /// Near-collisions found; a subject listed here has every gradient touching it disabled.
    pub topology: Vec<TopologyFinding>,
    pub criteria: Vec<CriterionSensitivity>,
    pub note: String,
    /// The prevalence-weighted virtual population the criteria are taken over (issue #452): each
    /// gradient is the weighted sum of the virtual patients', every weight held fixed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub virtual_population: Option<crate::virtual_population::VirtualPopulationReport>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Coordinate {
    pub index: usize,
    pub decision: String,
    /// `value`, `band_<k>` or a policy coefficient name.
    pub component: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TopologyFinding {
    pub subject: SubjectId,
    pub kind: String,
    pub times: [f64; 2],
    pub gap: f64,
    pub required_gap: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CriterionSensitivity {
    pub id: String,
    pub value: Option<f64>,
    pub status: SensitivityStatus,
    /// `d value / d coordinate`; empty when not differentiable.
    pub gradient: Vec<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    pub denominators: Denominators,
}

fn coordinate_names(decision: &ResolvedDecision, bands: bool) -> Vec<String> {
    match &decision.policy {
        Some(policy) => policy
            .coefficient_names()
            .iter()
            .map(|name| (*name).to_string())
            .collect(),
        None if bands => (0..decision.arity).map(|k| format!("band_{k}")).collect(),
        None => vec!["value".into()],
    }
}

/// Per-realisation `(metric, gradient, weight)` rows: the weight is the realisation's relative
/// weight over a virtual population (issue #452), one otherwise, and is never differentiated.
pub(crate) type MetricRows = Vec<(f64, Vec<f64>, f64)>;

/// One decision point evaluated with sensitivities (issue #66 stages 3-4).
pub(crate) struct PointEval {
    pub fingerprint: String,
    pub topology: Vec<TopologyFinding>,
    pub criteria: Vec<crate::report::CriterionResult>,
    pub gradients: Vec<(SensitivityStatus, Vec<f64>, Option<String>)>,
    /// Per criterion: the differentiable realisation rows `(metric, gradient)`.
    pub rows: Vec<Option<MetricRows>>,
    pub dimension: usize,
}

impl Context<'_> {
    /// The default evaluation point: each unbanded, policy-free continuous decision's `initial`.
    fn default_point(&self) -> Result<Assignment> {
        let mut point = Assignment::new();
        for decision in &self.binding.decisions {
            match (decision.continuous, decision.arity, &decision.policy) {
                (Some((_, _, Some(initial))), 1, None) => {
                    point.insert(decision.id.clone(), vec![initial]);
                }
                _ => {
                    return Err(MantraError::Validation(format!(
                        "decision `{}` needs an explicit point: only a single continuous \
decision with an `initial` has a default",
                        decision.id
                    )))
                }
            }
        }
        Ok(point)
    }

    /// The seed layout of `point`: every resolved record's bound field with its chain-rule
    /// gradient over the full coordinate vector.
    pub(crate) fn seed_layout(&self, point: &Assignment) -> Result<DecisionSeedLayout> {
        let (total, offsets) = self.binding.coordinate_layout();
        let offsets_for_regimen = offsets.clone();
        let mut fields: BTreeMap<(usize, DoseSeedField), Vec<f64>> = BTreeMap::new();
        let mut row_subject: BTreeMap<usize, &SubjectId> = BTreeMap::new();
        for (decision, offset) in self.binding.decisions.iter().zip(offsets) {
            let values = point.get(&decision.id).ok_or_else(|| {
                MantraError::Validation(format!("point misses decision `{}`", decision.id))
            })?;
            if values.len() != decision.arity {
                return Err(MantraError::Validation(format!(
                    "decision `{}` needs {} coordinate(s), the point has {}",
                    decision.id,
                    decision.arity,
                    values.len()
                )));
            }
            for record in &decision.records {
                let document_record = &self.template.records[record.index];
                if let Some(other) =
                    row_subject.insert(document_record.source_row, &document_record.subject)
                {
                    if other != &document_record.subject {
                        return Err(MantraError::Validation(format!(
                            "source row {} is used by subjects {} and {}: decision seeds are \
keyed by source row, which must be unique across the decided subjects",
                            document_record.source_row, other.0, document_record.subject.0
                        )));
                    }
                }
                let (_, local) = decision.resolve_value(record, values);
                if local.iter().all(|g| *g == 0.0) {
                    continue;
                }
                let mut gradient = vec![0.0; total];
                gradient[offset..offset + decision.arity].copy_from_slice(&local);
                fields.insert((document_record.source_row, decision.field()), gradient);
            }
        }
        Ok(DecisionSeedLayout {
            dimension: total,
            fields,
            regimen: self.binding.regimen_seeds(&offsets_for_regimen, total),
        })
    }

    /// Near-collisions in the candidate scenario: two events of one subject closer than the
    /// declared margin with at least one moved by a decision. A gradient across a topology change
    /// (an event order that flips inside the neighbourhood) is not a derivative.
    fn topology_findings(
        &self,
        document: &mantra_data::CanonicalEventDocument,
        layout: &DecisionSeedLayout,
    ) -> Vec<TopologyFinding> {
        let margin = self.request.sensitivity.event_order_margin;
        let mut per_subject: BTreeMap<&SubjectId, Vec<(f64, bool)>> = BTreeMap::new();
        for record in &document.records {
            let moves =
                |field: DoseSeedField| layout.fields.contains_key(&(record.source_row, field));
            match &record.event {
                EventKind::Dose {
                    amount,
                    rate,
                    duration,
                    lag,
                    ..
                } => {
                    let start = record.time + lag.unwrap_or(0.0);
                    let start_moves = moves(DoseSeedField::Time) || moves(DoseSeedField::Lag);
                    per_subject
                        .entry(&record.subject)
                        .or_default()
                        .push((start, start_moves));
                    let length = match (duration, amount, rate) {
                        (Some(d), _, _) => Some(*d),
                        (None, Some(a), Some(r)) => Some(a / r),
                        _ => None,
                    };
                    if let Some(length) = length {
                        let stop_moves = start_moves
                            || moves(DoseSeedField::Duration)
                            || moves(DoseSeedField::Amount)
                            || moves(DoseSeedField::Rate);
                        per_subject
                            .entry(&record.subject)
                            .or_default()
                            .push((start + length, stop_moves));
                    }
                }
                EventKind::Reset { steady_state, .. } => {
                    let times = per_subject.entry(&record.subject).or_default();
                    times.push((record.time, false));
                    // An implied infusion still running at a steady-state reset ends later (#495).
                    if let Some(regimen) = steady_state {
                        times.extend(
                            regimen
                                .running_at_reset()
                                .into_iter()
                                .flatten()
                                .map(|(_, remaining)| (record.time + remaining, false)),
                        );
                    }
                }
                _ => {}
            }
        }
        let mut findings = Vec::new();
        for (subject, mut times) in per_subject {
            times.sort_by(|a, b| a.0.total_cmp(&b.0));
            for pair in times.windows(2) {
                let required = margin * (1.0 + pair[0].0.abs().max(pair[1].0.abs()));
                let gap = pair[1].0 - pair[0].0;
                if (pair[0].1 || pair[1].1) && gap < required {
                    findings.push(TopologyFinding {
                        subject: subject.clone(),
                        kind: "near_collision".into(),
                        times: [pair[0].0, pair[1].0],
                        gap,
                        required_gap: required,
                    });
                }
            }
        }
        findings
    }

    /// Near-collisions inside the regimen every metric declares (issue #66): a cycle action and
    /// another (or the same action one cycle on) closer than the declared margin with at least one
    /// moved by a decision. The regimen is shared, so a finding is reported under the subject
    /// `regimen` and disables every subject's gradient (see `evaluate_point`).
    fn regimen_topology(
        &self,
        regimens: &crate::evaluate::Regimens,
        layout: &DecisionSeedLayout,
    ) -> Vec<TopologyFinding> {
        use mantra_engine::derived_metrics::RegimenAction;
        let Some(seeds) = layout.regimen.as_ref() else {
            return Vec::new();
        };
        let margin = self.request.sensitivity.event_order_margin;
        let period_moves = seeds.period.iter().any(|g| *g != 0.0);
        let moves = |index: usize, field: DoseSeedField| {
            seeds
                .fields
                .get(&(index, field))
                .is_some_and(|g| g.iter().any(|x| *x != 0.0))
        };
        let mut findings = Vec::new();
        for regimen in regimens.iter().flatten() {
            let mut times: Vec<(f64, bool)> = Vec::new();
            for cycle in 0..3 {
                let shift = cycle as f64 * regimen.period;
                let cycle_moves = period_moves && cycle > 0;
                for (index, action) in regimen.cycle.iter().enumerate() {
                    match action {
                        RegimenAction::Reset { offset, .. } => times.push((
                            shift + offset,
                            cycle_moves || moves(index, DoseSeedField::Time),
                        )),
                        RegimenAction::Dose {
                            offset,
                            amount,
                            rate,
                            duration,
                            lag,
                            ..
                        } => {
                            let start = shift + offset + lag.unwrap_or(0.0);
                            let start_moves = cycle_moves
                                || moves(index, DoseSeedField::Time)
                                || moves(index, DoseSeedField::Lag);
                            times.push((start, start_moves));
                            let length = match (duration, amount, rate) {
                                (Some(d), _, _) => Some(*d),
                                (None, Some(a), Some(r)) => Some(a / r),
                                _ => None,
                            };
                            if let Some(length) = length {
                                times.push((
                                    start + length,
                                    start_moves
                                        || moves(index, DoseSeedField::Duration)
                                        || moves(index, DoseSeedField::Amount)
                                        || moves(index, DoseSeedField::Rate),
                                ));
                            }
                        }
                    }
                }
            }
            times.sort_by(|a, b| a.0.total_cmp(&b.0));
            for pair in times.windows(2) {
                let required = margin * (1.0 + pair[0].0.abs().max(pair[1].0.abs()));
                let gap = pair[1].0 - pair[0].0;
                if (pair[0].1 || pair[1].1) && gap < required {
                    findings.push(TopologyFinding {
                        subject: SubjectId("regimen".into()),
                        kind: "near_collision".into(),
                        times: [pair[0].0, pair[1].0],
                        gap,
                        required_gap: required,
                    });
                }
            }
        }
        findings
    }

    /// Values, criterion gradients and per-realisation metric rows at `point`.
    pub(crate) fn evaluate_point(&self, point: &Assignment) -> Result<PointEval> {
        let (document, _bindings) = self.binding.apply(self.template, point)?;
        let population = compile_event_document(&document)?;
        let mut fingerprint = scenario_fingerprint(&population)?;
        let regimens = self.regimens_for(point)?;
        if self.binding.has_regimen_decisions() {
            fingerprint = canonical_hash(&(fingerprint, &regimens))?;
        }
        let layout = self.seed_layout(point)?;
        let mut topology = self.topology_findings(&document, &layout);
        topology.extend(self.regimen_topology(&regimens, &layout));
        let mut disabled: BTreeSet<SubjectId> =
            topology.iter().map(|f| f.subject.clone()).collect();
        if topology.iter().any(|f| f.subject.0 == "regimen") {
            // A shared regimen touches every subject's trajectory.
            disabled.extend(population.subjects.iter().map(|s| s.subject.clone()));
        }
        let world_outputs: Vec<std::result::Result<Vec<GroupOutput>, String>> = self
            .worlds
            .iter()
            .map(|world| match &world.plan {
                Ok(plan) => self
                    .run_groups_on(
                        &plan.with_decision_seeds(layout.clone()),
                        &population,
                        &regimens,
                    )
                    .map_err(|error| format!("{error}")),
                Err(message) => Err(message.clone()),
            })
            .collect();
        if let [Err(error)] = world_outputs.as_slice() {
            return Err(MantraError::Numerical(error.clone()));
        }
        let mut criteria = Vec::new();
        let mut gradients = Vec::new();
        let mut rows = Vec::new();
        for criterion in &self.criteria {
            let result = self.evaluate_criterion_worlds(criterion, &world_outputs);
            let single = world_outputs.len() == 1;
            let gradient = match result.value {
                None => (
                    SensitivityStatus::NonDifferentiable,
                    Vec::new(),
                    result.not_evaluable.clone(),
                ),
                Some(value) if single => {
                    let outputs = world_outputs[0].as_ref().expect("checked above");
                    self.criterion_gradient(criterion, outputs, layout.dimension, &disabled, value)
                }
                Some(_) => {
                    self.world_gradient(criterion, &world_outputs, layout.dimension, &disabled)
                }
            };
            let mut all_rows: MetricRows = Vec::new();
            let mut rows_ok = true;
            for outputs in world_outputs.iter().flatten() {
                match self.criterion_rows(criterion, outputs, layout.dimension, &disabled) {
                    Some(mut r) => all_rows.append(&mut r),
                    None => rows_ok = false,
                }
            }
            rows.push((rows_ok && !all_rows.is_empty()).then_some(all_rows));
            criteria.push(result);
            gradients.push(gradient);
        }
        Ok(PointEval {
            fingerprint,
            topology,
            criteria,
            gradients,
            rows,
            dimension: layout.dimension,
        })
    }

    /// The gradient of a criterion aggregated over several worlds: the aggregate's weights applied
    /// to the members' gradients. A worst-case or CVaR boundary tie has no gradient.
    fn world_gradient(
        &self,
        criterion: &CCriterion,
        worlds: &[std::result::Result<Vec<GroupOutput>, String>],
        dimension: usize,
        disabled: &BTreeSet<SubjectId>,
    ) -> (SensitivityStatus, Vec<f64>, Option<String>) {
        let nondiff = |reason: String| {
            (
                SensitivityStatus::NonDifferentiable,
                Vec::new(),
                Some(reason),
            )
        };
        let mut values = Vec::new();
        let mut per_world = Vec::new();
        for (world, outputs) in self.worlds.iter().zip(worlds) {
            let Ok(outputs) = outputs else {
                return nondiff(format!("world {} failed", world.id));
            };
            let Some(value) = self.evaluate_criterion(criterion, outputs).value else {
                return nondiff(format!("world {} has no value", world.id));
            };
            values.push((world.weight, value));
            per_world.push((outputs, value));
        }
        let agg = aggregate(self.aggregation, &criterion.spec, &values);
        if agg.tie {
            return nondiff(
                "two worlds tie at the worst-case / tail boundary: the aggregate is not \
differentiable there"
                    .into(),
            );
        }
        let mut gradient = vec![0.0; dimension];
        for (member, weight) in agg.members.iter().zip(&agg.weights) {
            let (outputs, value) = per_world[*member];
            let (status, g, reason) =
                self.criterion_gradient(criterion, outputs, dimension, disabled, value);
            if status != SensitivityStatus::Differentiable {
                return nondiff(format!(
                    "world {}: {}",
                    self.worlds[*member].id,
                    reason.unwrap_or_else(|| "not differentiable".into())
                ));
            }
            for (total, x) in gradient.iter_mut().zip(&g) {
                *total += weight * x;
            }
        }
        (SensitivityStatus::Differentiable, gradient, None)
    }

    /// The realisation rows `(metric, d metric / d coordinate)` behind a `target_loss` or
    /// `metric_summary` criterion, when every one is differentiable.
    fn criterion_rows(
        &self,
        criterion: &CCriterion,
        outputs: &[GroupOutput],
        dimension: usize,
        disabled: &BTreeSet<SubjectId>,
    ) -> Option<MetricRows> {
        let slot = match &criterion.stat {
            CStat::TargetLoss { slot, .. } | CStat::Summary { slot, .. } => *slot,
            _ => return None,
        };
        let mut keys = BTreeSet::new();
        keys.extend(outputs[slot.group].values.keys().cloned());
        keys.extend(outputs[slot.group].failed.iter().cloned());
        let mut rows = Vec::new();
        for key in keys.into_iter().filter(|key| {
            criterion
                .scope
                .as_ref()
                .is_none_or(|scope| scope.contains(&SubjectId(key.0.clone())))
        }) {
            let (metric, gradient) = self
                .realisation_gradient(outputs, slot, &key, dimension, disabled)
                .ok()?;
            rows.push((metric, gradient, self.relative_weight(&key)));
        }
        (!rows.is_empty()).then_some(rows)
    }

    /// Criterion values and gradients at `point` (default: the continuous decisions' `initial`).
    pub fn sensitivities(&self, point: Option<&Assignment>) -> Result<DecisionSensitivityReport> {
        let point = match point {
            Some(point) => point.clone(),
            None => self.default_point()?,
        };
        let evaluated = self.evaluate_point(&point)?;
        let criteria = self
            .criteria
            .iter()
            .zip(evaluated.criteria.iter().zip(&evaluated.gradients))
            .map(
                |(criterion, (result, (status, gradient, reason)))| CriterionSensitivity {
                    id: criterion.spec.id.clone(),
                    value: result.value,
                    status: *status,
                    gradient: gradient.clone(),
                    reason: reason.clone(),
                    denominators: result.denominators.clone(),
                },
            )
            .collect();
        let coordinates = self.coordinates();
        Ok(DecisionSensitivityReport {
            schema_version: DECISION_SENSITIVITY_REPORT_SCHEMA.into(),
            model_hash: self.model_hash.to_string(),
            request_hash: canonical_hash(self.request)?,
            candidate_fingerprint: evaluated.fingerprint,
            point,
            coordinates,
            topology: evaluated.topology,
            criteria,
            note: "Gradients are exact forward-mode derivatives of the declared criteria with \
respect to the decision coordinates at the stated point, valid within a neighbourhood whose event \
order is unchanged; nonsmooth criteria are reported as non_differentiable, never smoothed."
                .into(),
            virtual_population: self.vpop.as_ref().map(|layer| layer.report.clone()),
        })
    }

    pub(crate) fn coordinates(&self) -> Vec<Coordinate> {
        let mut coordinates = Vec::new();
        for decision in &self.binding.decisions {
            let banded = self
                .request
                .decisions
                .iter()
                .any(|d| d.id == decision.id && d.bands.is_some());
            for name in coordinate_names(decision, banded) {
                coordinates.push(Coordinate {
                    index: coordinates.len(),
                    decision: decision.id.clone(),
                    component: name,
                });
            }
        }
        coordinates
    }

    fn realisation_gradient(
        &self,
        outputs: &[GroupOutput],
        slot: Slot,
        key: &Key,
        dimension: usize,
        disabled: &BTreeSet<SubjectId>,
    ) -> std::result::Result<(f64, Vec<f64>), String> {
        if disabled.contains(&SubjectId(key.0.clone())) {
            return Err(format!("subject {} has a near-collision of events", key.0));
        }
        let value = self
            .slot_value(outputs, slot, key)
            .ok_or_else(|| format!("realisation of subject {} is not ok", key.0))?;
        let id = &self.groups[slot.group].specs[slot.index].id;
        let sensitivity: &MetricSensitivity = outputs[slot.group]
            .sensitivities
            .get(key)
            .and_then(|metrics| metrics.get(id))
            .ok_or_else(|| "the metric carries no sensitivity".to_string())?;
        if sensitivity.status != SensitivityStatus::Differentiable
            || sensitivity.gradient.len() != dimension
        {
            return Err(format!(
                "subject {}: {}",
                key.0,
                sensitivity
                    .reason
                    .clone()
                    .unwrap_or_else(|| "not differentiable".into())
            ));
        }
        Ok((value, sensitivity.gradient.clone()))
    }

    fn criterion_gradient(
        &self,
        criterion: &CCriterion,
        outputs: &[GroupOutput],
        dimension: usize,
        disabled: &BTreeSet<SubjectId>,
        value: f64,
    ) -> (SensitivityStatus, Vec<f64>, Option<String>) {
        let nondiff = |reason: String| {
            (
                SensitivityStatus::NonDifferentiable,
                Vec::new(),
                Some(reason),
            )
        };
        let slots = Self::criterion_slots(criterion);
        let keys: Vec<Key> = {
            let mut keys = BTreeSet::new();
            for slot in &slots {
                keys.extend(outputs[slot.group].values.keys().cloned());
                keys.extend(outputs[slot.group].failed.iter().cloned());
            }
            keys.into_iter()
                .filter(|key| {
                    criterion
                        .scope
                        .as_ref()
                        .is_none_or(|scope| scope.contains(&SubjectId(key.0.clone())))
                })
                .collect()
        };
        if keys.is_empty() {
            return nondiff("the scope has no realisations".into());
        }
        // Each realisation's weight (issue #452: relative to the VPop's largest; one otherwise) and
        // their sum: the criterion's gradient is `sum r grad / sum r` of its realisations', the
        // weights held fixed. With every weight one, `count` is the realisations' number.
        let count: f64 = keys.iter().map(|k| self.relative_weight(k)).sum();
        match &criterion.stat {
            CStat::Attainment { .. } => nondiff(
                "an indicator-based target-attainment rate is piecewise constant in the decision"
                    .into(),
            ),
            // Issue #255: rates, counts and censored event-time reductions change only by jumps.
            CStat::IndicatorRate { .. } => nondiff(
                "a responder rate is piecewise constant in the decision (a probability_of_condition \
                 summary is the smooth responder probability)"
                    .into(),
            ),
            CStat::Count { .. } => nondiff(
                "a count reduction is piecewise constant in the decision".into(),
            ),
            CStat::EventProbability { .. } => nondiff(
                "an event probability by a time is piecewise constant in the decision".into(),
            ),
            CStat::RestrictedMean { .. } => nondiff(
                "a restricted mean of event-time observations is not differentiated here (the \
                 restricted_event_free_time metric under metric_summary mean is)"
                    .into(),
            ),
            CStat::TargetLoss {
                slot,
                error,
                target,
                reduction,
            } => {
                let mut sum = vec![0.0; dimension];
                for key in &keys {
                    let (metric, gradient) =
                        match self.realisation_gradient(outputs, *slot, key, dimension, disabled) {
                            Ok(pair) => pair,
                            Err(reason) => return nondiff(reason),
                        };
                    let r = self.relative_weight(key);
                    let Some(e) = error_of(*error, metric, *target) else {
                        return nondiff("the error is not defined for a realisation".into());
                    };
                    let d_error = match error {
                        ErrorKind::Absolute => 1.0,
                        ErrorKind::Relative => 1.0 / target,
                        ErrorKind::LogRatio => 1.0 / metric,
                    };
                    let weight = match reduction {
                        ErrorReduction::Rmse => {
                            if value <= 0.0 {
                                return nondiff("an RMSE of exactly zero has no derivative".into());
                            }
                            e * d_error * r / (count * value)
                        }
                        ErrorReduction::MeanSquaredError => 2.0 * e * d_error * r / count,
                        ErrorReduction::MeanAbsoluteError => {
                            if e.abs() <= 1e-12 {
                                return nondiff(
                                    "an absolute error of exactly zero is a kink".into(),
                                );
                            }
                            e.signum() * d_error * r / count
                        }
                    };
                    for (total, g) in sum.iter_mut().zip(&gradient) {
                        *total += weight * g;
                    }
                }
                (SensitivityStatus::Differentiable, sum, None)
            }
            CStat::Summary { slot, summary } => {
                let mut rows: Vec<(f64, Vec<f64>)> = Vec::new();
                let mut weights: Vec<f64> = Vec::new();
                let mut prevalence: Vec<f64> = Vec::new();
                for key in &keys {
                    match self.realisation_gradient(outputs, *slot, key, dimension, disabled) {
                        Ok(pair) => rows.push(pair),
                        Err(reason) => return nondiff(reason),
                    }
                    weights.push(self.relative_weight(key));
                    prevalence.push(self.prevalence_weight(key));
                }
                let strictly_apart =
                    |a: f64, b: f64| (a - b).abs() > 1e-9 * (1.0 + a.abs().max(b.abs()));
                match summary {
                    Summary::Mean => {
                        let mut sum = vec![0.0; dimension];
                        for ((_, gradient), r) in rows.iter().zip(&weights) {
                            for (total, g) in sum.iter_mut().zip(gradient) {
                                *total += g * r / count;
                            }
                        }
                        (SensitivityStatus::Differentiable, sum, None)
                    }
                    Summary::Median if self.vpop.is_some() => {
                        // The weighted median is one realisation's value, whichever the fixed
                        // weights place at half the total: its gradient, where no other
                        // realisation ties it.
                        let values: Vec<f64> = rows.iter().map(|(m, _)| *m).collect();
                        let Some(median) = mantra_types::quantile::weighted_inverse_cdf(
                            &values,
                            &prevalence,
                            0.5,
                        ) else {
                            return nondiff("the weighted median is not defined".into());
                        };
                        let Some(at) = values.iter().position(|v| v.to_bits() == median.to_bits())
                        else {
                            return nondiff("the weighted median is not defined".into());
                        };
                        if values
                            .iter()
                            .enumerate()
                            .any(|(k, v)| k != at && !strictly_apart(*v, median))
                        {
                            return nondiff(
                                "the weighted median sits on a tie between realisations".into(),
                            );
                        }
                        (
                            SensitivityStatus::Differentiable,
                            rows[at].1.clone(),
                            None,
                        )
                    }
                    Summary::Minimum | Summary::Maximum => {
                        rows.sort_by(|a, b| a.0.total_cmp(&b.0));
                        let (best, next) = if matches!(summary, Summary::Minimum) {
                            (0, 1)
                        } else {
                            (rows.len() - 1, rows.len().wrapping_sub(2))
                        };
                        if rows.len() > 1 && !strictly_apart(rows[best].0, rows[next].0) {
                            return nondiff("two realisations tie for the extremum".into());
                        }
                        (
                            SensitivityStatus::Differentiable,
                            rows[best].1.clone(),
                            None,
                        )
                    }
                    Summary::Median => {
                        rows.sort_by(|a, b| a.0.total_cmp(&b.0));
                        let n = rows.len();
                        let (lo, hi) = if n % 2 == 1 {
                            (n / 2, n / 2)
                        } else {
                            (n / 2 - 1, n / 2)
                        };
                        let below = lo.checked_sub(1);
                        let above = (hi + 1 < n).then_some(hi + 1);
                        let tied = below.is_some_and(|b| !strictly_apart(rows[b].0, rows[lo].0))
                            || above.is_some_and(|a| !strictly_apart(rows[a].0, rows[hi].0))
                            || (lo != hi && !strictly_apart(rows[lo].0, rows[hi].0));
                        if tied {
                            return nondiff("the median sits on a tie between realisations".into());
                        }
                        let gradient = (0..dimension)
                            .map(|k| 0.5 * (rows[lo].1[k] + rows[hi].1[k]))
                            .collect();
                        (SensitivityStatus::Differentiable, gradient, None)
                    }
                }
            }
        }
    }
}
