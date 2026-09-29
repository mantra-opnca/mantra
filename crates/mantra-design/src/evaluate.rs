//! The value-only candidate evaluator (issue #66, stage 1) and exact enumeration.
//!
//! One candidate evaluation is one resolved scenario: every criterion of the candidate reads the
//! same materialised events and the same declared subjects/draws. Metrics come from #64
//! (`compute_derived_metrics`); this module only composes them — per-realisation error first,
//! population reduction second, so `E[loss(metric_i)]` is never replaced by `loss(metric(mean
//! curve))`. Failures stay in every denominator.

use crate::bind::{resolve, BindingPlan};
use crate::report::*;
use crate::request::*;
use mantra_data::{
    canonical_hash, compile_event_document, scenario_fingerprint, CanonicalEventDocument,
    SegmentedPopulation,
};
use mantra_engine::derived_metrics::{
    compute_derived_metrics, DerivedMetricRequest, MetricKind, MetricSpec, MetricStatus,
    DERIVED_METRIC_REQUEST_SCHEMA,
};
use mantra_model::{ExecutableModelPlan, RuntimePolicy};
use mantra_types::{MantraError, Result, SubjectId};
use std::collections::{BTreeMap, BTreeSet};

pub(crate) type Key = (String, Option<usize>, Option<usize>, Option<usize>);

pub(crate) struct MetricGroup {
    pub target: mantra_engine::derived_metrics::EndpointTarget,
    pub trajectory: mantra_engine::derived_metrics::TrajectorySpec,
    pub specs: Vec<MetricSpec>,
}

#[derive(Clone, Copy)]
pub(crate) struct Slot {
    pub group: usize,
    pub index: usize,
}

pub(crate) enum CStat {
    TargetLoss {
        slot: Slot,
        error: ErrorKind,
        target: f64,
        reduction: ErrorReduction,
    },
    Summary {
        slot: Slot,
        summary: Summary,
    },
    Attainment {
        conditions: Vec<(Slot, Relation, f64)>,
    },
}

pub(crate) struct CCriterion {
    pub spec: Criterion,
    pub stat: CStat,
    /// `None` = every subject.
    pub scope: Option<BTreeSet<SubjectId>>,
}

pub(crate) struct Context<'a> {
    pub plan: &'a ExecutableModelPlan,
    pub template: &'a CanonicalEventDocument,
    pub request: &'a DecisionRequest,
    pub policy: &'a RuntimePolicy,
    pub model_hash: &'a str,
    pub binding: BindingPlan,
    pub groups: Vec<MetricGroup>,
    pub criteria: Vec<CCriterion>,
}

#[derive(Default)]
pub(crate) struct GroupOutput {
    /// metric id -> value when `ok`, `None` otherwise.
    pub values: BTreeMap<Key, BTreeMap<String, Option<f64>>>,
    pub failed: BTreeSet<Key>,
    /// Decision sensitivities per realisation and metric id, present only when the metrics ran on
    /// a decision-seeded plan (issue #66 stage 3).
    pub sensitivities:
        BTreeMap<Key, BTreeMap<String, mantra_engine::derived_metrics::MetricSensitivity>>,
}

fn unsupported(message: impl Into<String>) -> MantraError {
    MantraError::Unsupported(message.into())
}

fn invalid(message: impl Into<String>) -> MantraError {
    MantraError::Validation(message.into())
}

pub(crate) fn uses_time(kind: &MetricKind) -> bool {
    matches!(
        kind,
        MetricKind::TimeOfMaximum { .. }
            | MetricKind::TimeOfMinimum { .. }
            | MetricKind::FirstCrossing { .. }
    )
}

impl<'a> Context<'a> {
    pub fn build(
        plan: &'a ExecutableModelPlan,
        template: &'a CanonicalEventDocument,
        request: &'a DecisionRequest,
        policy: &'a RuntimePolicy,
        model_hash: &'a str,
    ) -> Result<Self> {
        Self::build_inner(plan, template, request, policy, model_hash, false)
    }

    /// A context for `decision_sensitivities`: continuous domains and policies are legal, and the
    /// strategy is irrelevant.
    pub fn build_for_sensitivity(
        plan: &'a ExecutableModelPlan,
        template: &'a CanonicalEventDocument,
        request: &'a DecisionRequest,
        policy: &'a RuntimePolicy,
        model_hash: &'a str,
    ) -> Result<Self> {
        Self::build_inner(plan, template, request, policy, model_hash, true)
    }

    fn build_inner(
        plan: &'a ExecutableModelPlan,
        template: &'a CanonicalEventDocument,
        request: &'a DecisionRequest,
        policy: &'a RuntimePolicy,
        model_hash: &'a str,
        for_sensitivity: bool,
    ) -> Result<Self> {
        if request.schema_version != DECISION_REQUEST_SCHEMA_ID {
            return Err(invalid(format!(
                "decision request schema_version must be `{DECISION_REQUEST_SCHEMA_ID}`"
            )));
        }
        if request.parameter_treatment != ParameterTreatment::ConditionalPointEstimate {
            return Err(unsupported(
                "only `conditional_point_estimate` parameter treatment is implemented; \
expected/worst-case/scenario treatments are issue #66 stage 5",
            ));
        }
        if matches!(
            request.population,
            mantra_engine::derived_metrics::PopulationSpec::ParameterUncertainty { .. }
        ) {
            return Err(unsupported(
                "population `parameter_uncertainty` needs parameter draws (issue #66, stage 5)",
            ));
        }
        if request.criteria.is_empty() {
            return Err(invalid("a decision request needs at least one criterion"));
        }
        let binding = resolve(template, &request.decisions)?;
        if !for_sensitivity
            && matches!(
                request.strategy,
                Strategy::Enumerate { .. } | Strategy::OrderedBandDp(_)
            )
        {
            if let Some(decision) = binding.decisions.iter().find(|d| d.continuous.is_some()) {
                return Err(unsupported(format!(
                    "decision `{}`: continuous domains cannot be searched by the exact enumeration \
strategies; use a discrete domain, `optimize`, or `--sensitivities`",
                    decision.id
                )));
            }
            if let Some(decision) = binding.decisions.iter().find(|d| d.policy.is_some()) {
                return Err(unsupported(format!(
                    "decision `{}` is a covariate policy over continuous coefficients; exact \
enumeration cannot search it (use `optimize`)",
                    decision.id
                )));
            }
        }

        let mut groups: Vec<MetricGroup> = Vec::new();
        let mut group_keys: Vec<String> = Vec::new();
        let mut slot_for = |metric: &MetricRef| -> Result<Slot> {
            if metric.regimen.is_some() {
                return Err(unsupported(
                    "a periodic `regimen` replaces the scenario's dosing, so no decision can bind \
into it; decisions binding into regimen cycles are not implemented",
                ));
            }
            let key = canonical_hash(&(&metric.target, &metric.trajectory))?;
            let group = match group_keys.iter().position(|k| *k == key) {
                Some(g) => g,
                None => {
                    groups.push(MetricGroup {
                        target: metric.target.clone(),
                        trajectory: metric.trajectory.clone(),
                        specs: Vec::new(),
                    });
                    group_keys.push(key);
                    groups.len() - 1
                }
            };
            let index = groups[group].specs.len();
            groups[group].specs.push(MetricSpec {
                id: format!("m{index}"),
                kind: metric.metric.clone(),
            });
            Ok(Slot { group, index })
        };

        let mut ids = BTreeSet::new();
        let mut criteria = Vec::new();
        for spec in &request.criteria {
            if !ids.insert(spec.id.clone()) {
                return Err(invalid(format!("duplicate criterion id `{}`", spec.id)));
            }
            validate_criterion(spec)?;
            let stat = match &spec.statistic {
                Statistic::TargetLoss {
                    metric,
                    error,
                    target,
                    reduction,
                    ..
                } => {
                    if !target.is_finite() {
                        return Err(invalid(format!(
                            "criterion `{}`: target must be finite",
                            spec.id
                        )));
                    }
                    if matches!(error, ErrorKind::LogRatio) && *target <= 0.0 {
                        return Err(invalid(format!(
                            "criterion `{}`: a log_ratio error needs a positive target",
                            spec.id
                        )));
                    }
                    if matches!(error, ErrorKind::Relative) && *target == 0.0 {
                        return Err(invalid(format!(
                            "criterion `{}`: a relative error needs a non-zero target",
                            spec.id
                        )));
                    }
                    CStat::TargetLoss {
                        slot: slot_for(metric)?,
                        error: *error,
                        target: *target,
                        reduction: *reduction,
                    }
                }
                Statistic::MetricSummary { metric, summary } => CStat::Summary {
                    slot: slot_for(metric)?,
                    summary: *summary,
                },
                Statistic::Attainment { conditions } => {
                    if conditions.is_empty() {
                        return Err(invalid(format!(
                            "criterion `{}`: attainment needs at least one condition",
                            spec.id
                        )));
                    }
                    let mut compiled = Vec::new();
                    for condition in conditions {
                        compiled.push((
                            slot_for(&condition.metric)?,
                            condition.relation,
                            condition.value,
                        ));
                    }
                    CStat::Attainment {
                        conditions: compiled,
                    }
                }
            };
            let scope = resolve_scope(&spec.scope, template, &binding)?;
            criteria.push(CCriterion {
                spec: spec.clone(),
                stat,
                scope,
            });
        }
        validate_combination(request)?;
        match &request.strategy {
            Strategy::Optimize | Strategy::Scan if !for_sensitivity => {
                return Err(unsupported(
                    "`optimize` needs certified decision sensitivities and `scan` is issue #65; \
only `enumerate` and `ordered_band_dp` are implemented",
                ))
            }
            _ => {}
        }
        Ok(Self {
            plan,
            template,
            request,
            policy,
            model_hash,
            binding,
            groups,
            criteria,
        })
    }

    pub fn assignment_arities(&self) -> Vec<(String, usize, Vec<f64>)> {
        self.binding
            .decisions
            .iter()
            .map(|d| (d.id.clone(), d.arity, d.values.clone()))
            .collect()
    }

    /// Materialise + compile one candidate scenario.
    pub fn materialise(
        &self,
        assignment: &Assignment,
    ) -> Result<(SegmentedPopulation, Vec<BindingSummary>, String)> {
        let (document, summaries) = self.binding.apply(self.template, assignment)?;
        let population = compile_event_document(&document)?;
        let fingerprint = scenario_fingerprint(&population)?;
        Ok((population, summaries, fingerprint))
    }

    /// Run every metric group of the request on `population` (already restricted, if wanted).
    pub fn run_groups(&self, population: &SegmentedPopulation) -> Result<Vec<GroupOutput>> {
        self.run_groups_on(self.plan, population)
    }

    /// [`Self::run_groups`] on `plan`, which may be the request's plan with decision seeds.
    pub fn run_groups_on(
        &self,
        plan: &ExecutableModelPlan,
        population: &SegmentedPopulation,
    ) -> Result<Vec<GroupOutput>> {
        let mut outputs = Vec::new();
        for group in &self.groups {
            let request = DerivedMetricRequest {
                schema_version: DERIVED_METRIC_REQUEST_SCHEMA.to_string(),
                target: group.target.clone(),
                trajectory: group.trajectory.clone(),
                metrics: group.specs.clone(),
                population: self.request.population.clone(),
                numerics: self.request.numerics,
                regimen: None,
            };
            let report =
                compute_derived_metrics(plan, population, &request, self.policy, self.model_hash)?;
            let mut output = GroupOutput::default();
            for result in &report.results {
                let key: Key = (
                    result.subject.0.clone(),
                    result.parameter_draw,
                    result.variability_draw,
                    result.noise_draw,
                );
                let mut metrics = BTreeMap::new();
                for (index, spec) in group.specs.iter().enumerate() {
                    let found = result.metrics.iter().find(|m| m.id == spec.id);
                    let value = found.and_then(|metric| {
                        if metric.status != MetricStatus::Ok {
                            None
                        } else if uses_time(&group.specs[index].kind) {
                            metric.time
                        } else {
                            metric.value
                        }
                    });
                    metrics.insert(spec.id.clone(), value.filter(|v| v.is_finite()));
                    if let Some(sensitivity) = found.and_then(|m| m.sensitivity.clone()) {
                        output
                            .sensitivities
                            .entry(key.clone())
                            .or_default()
                            .insert(spec.id.clone(), sensitivity);
                    }
                }
                output.values.insert(key, metrics);
            }
            for failure in &report.failures {
                output.failed.insert((
                    failure.subject.0.clone(),
                    failure.parameter_draw,
                    failure.variability_draw,
                    failure.noise_draw,
                ));
            }
            outputs.push(output);
        }
        Ok(outputs)
    }

    pub fn slot_value(&self, outputs: &[GroupOutput], slot: Slot, key: &Key) -> Option<f64> {
        let group = &outputs[slot.group];
        if group.failed.contains(key) {
            return None;
        }
        group
            .values
            .get(key)?
            .get(&self.groups[slot.group].specs[slot.index].id)
            .copied()
            .flatten()
    }

    fn realisation_keys(&self, outputs: &[GroupOutput], slots: &[Slot]) -> BTreeSet<Key> {
        let mut keys = BTreeSet::new();
        for slot in slots {
            let group = &outputs[slot.group];
            keys.extend(group.values.keys().cloned());
            keys.extend(group.failed.iter().cloned());
        }
        keys
    }

    pub fn criterion_slots(criterion: &CCriterion) -> Vec<Slot> {
        match &criterion.stat {
            CStat::TargetLoss { slot, .. } | CStat::Summary { slot, .. } => vec![*slot],
            CStat::Attainment { conditions } => conditions.iter().map(|c| c.0).collect(),
        }
    }

    pub fn evaluate_criterion(
        &self,
        criterion: &CCriterion,
        outputs: &[GroupOutput],
    ) -> CriterionResult {
        let slots = Self::criterion_slots(criterion);
        let keys: Vec<Key> = self
            .realisation_keys(outputs, &slots)
            .into_iter()
            .filter(|key| {
                criterion
                    .scope
                    .as_ref()
                    .is_none_or(|scope| scope.contains(&SubjectId(key.0.clone())))
            })
            .collect();
        let requested = keys.len();
        let failed = keys
            .iter()
            .filter(|k| slots.iter().any(|s| outputs[s.group].failed.contains(*k)))
            .count();
        let mut not_ok = 0usize;
        let mut values: Vec<f64> = Vec::new();
        let mut attained = 0usize;
        let mut value: Option<f64> = None;
        let mut not_evaluable: Option<String> = None;

        match &criterion.stat {
            CStat::Attainment { conditions } => {
                for key in &keys {
                    let mut all = true;
                    let mut any_missing = false;
                    for (slot, relation, bound) in conditions {
                        match self.slot_value(outputs, *slot, key) {
                            Some(v) => all &= relation.holds(v, *bound),
                            None => {
                                any_missing = true;
                                all = false;
                            }
                        }
                    }
                    if any_missing && !slots.iter().any(|s| outputs[s.group].failed.contains(key)) {
                        not_ok += 1;
                    }
                    if all {
                        attained += 1;
                    }
                }
                if requested == 0 {
                    not_evaluable = Some("the scope has no realisations".into());
                } else {
                    value = Some(attained as f64 / requested as f64);
                }
            }
            CStat::TargetLoss {
                slot,
                error,
                target,
                reduction,
            } => {
                for key in &keys {
                    if outputs[slot.group].failed.contains(key) {
                        continue;
                    }
                    match self
                        .slot_value(outputs, *slot, key)
                        .and_then(|m| error_of(*error, m, *target))
                    {
                        Some(e) => values.push(e),
                        None => not_ok += 1,
                    }
                }
                if requested == 0 {
                    not_evaluable = Some("the scope has no realisations".into());
                } else if failed + not_ok > 0 {
                    not_evaluable = Some(format!(
                        "{failed} failed and {not_ok} not-ok realisation(s) of {requested}: a loss \
over a partial set would silently drop them"
                    ));
                } else {
                    value = Some(reduce_errors(*reduction, &values));
                }
            }
            CStat::Summary { slot, summary } => {
                for key in &keys {
                    if outputs[slot.group].failed.contains(key) {
                        continue;
                    }
                    match self.slot_value(outputs, *slot, key) {
                        Some(m) => values.push(m),
                        None => not_ok += 1,
                    }
                }
                if requested == 0 {
                    not_evaluable = Some("the scope has no realisations".into());
                } else if failed + not_ok > 0 {
                    not_evaluable = Some(format!(
                        "{failed} failed and {not_ok} not-ok realisation(s) of {requested}"
                    ));
                } else {
                    value = Some(summarise(*summary, &mut values));
                }
            }
        }
        let spec = &criterion.spec;
        let mut result = CriterionResult {
            id: spec.id.clone(),
            role: spec.role,
            value,
            relation: spec.relation,
            bound: spec.bound,
            margin: None,
            satisfied: None,
            penalty: None,
            denominators: Denominators {
                requested,
                evaluated: requested - failed,
                failed,
                not_ok,
                summarised: if matches!(criterion.stat, CStat::Attainment { .. }) {
                    requested
                } else {
                    values.len()
                },
            },
            not_evaluable,
        };
        if let (Some(v), Some(relation), Some(bound)) = (value, spec.relation, spec.bound) {
            result.margin = Some(relation.margin(v, bound));
            result.satisfied = Some(relation.holds(v, bound));
            if spec.role == Role::SoftConstraint {
                result.penalty = Some(
                    spec.weight.unwrap_or(0.0) * relation.violation(v, bound)
                        / spec.scale.unwrap_or(1.0),
                );
            }
        }
        result
    }

    pub fn evaluate_candidate(&self, index: usize, assignment: Assignment) -> CandidateResult {
        let mut candidate = CandidateResult {
            index,
            assignment: assignment.clone(),
            fingerprint: None,
            status: CandidateStatus::Failed,
            failure: None,
            bindings: Vec::new(),
            criteria: Vec::new(),
            feasible: false,
            cost: None,
            cost_vector: Vec::new(),
            relative_violation: None,
        };
        let (population, bindings, fingerprint) = match self.materialise(&assignment) {
            Ok(m) => m,
            Err(error) => {
                candidate.failure = Some(format!("materialisation: {error}"));
                return candidate;
            }
        };
        candidate.bindings = bindings;
        candidate.fingerprint = Some(fingerprint);
        let outputs = match self.run_groups(&population) {
            Ok(o) => o,
            Err(error) => {
                candidate.failure = Some(format!("metric evaluation: {error}"));
                return candidate;
            }
        };
        candidate.criteria = self
            .criteria
            .iter()
            .map(|c| self.evaluate_criterion(c, &outputs))
            .collect();
        self.finish(&mut candidate);
        candidate
    }

    /// Combination, feasibility and violation for an already-scored candidate.
    pub fn finish(&self, candidate: &mut CandidateResult) {
        if let Some(bad) = candidate
            .criteria
            .iter()
            .find(|c| c.not_evaluable.is_some())
        {
            candidate.status = CandidateStatus::Failed;
            candidate.failure = Some(format!(
                "criterion `{}` not evaluable: {}",
                bad.id,
                bad.not_evaluable.clone().unwrap_or_default()
            ));
            return;
        }
        candidate.status = CandidateStatus::Evaluated;
        let mut feasible = true;
        let mut violation = 0.0;
        let mut penalty = 0.0;
        for (spec, result) in self.request.criteria.iter().zip(&candidate.criteria) {
            match spec.role {
                Role::HardConstraint => {
                    if result.satisfied != Some(true) {
                        feasible = false;
                        violation += spec
                            .relation
                            .zip(result.value)
                            .zip(spec.bound)
                            .map(|((rel, v), b)| rel.violation(v, b) / b.abs().max(1e-12))
                            .unwrap_or(0.0);
                    }
                }
                Role::SoftConstraint => penalty += result.penalty.unwrap_or(0.0),
                Role::Objective | Role::Report => {}
            }
        }
        candidate.feasible = feasible;
        candidate.relative_violation = Some(violation);
        let mut objectives: Vec<(&Criterion, f64)> = Vec::new();
        for (spec, result) in self.request.criteria.iter().zip(&candidate.criteria) {
            if spec.role == Role::Objective {
                let sign = match objective_direction(spec) {
                    Direction::Minimize => 1.0,
                    Direction::Maximize => -1.0,
                };
                objectives.push((spec, sign * result.value.unwrap_or(f64::NAN)));
            }
        }
        match self.request.combination {
            Combination::ConstrainedObjective => {
                candidate.cost = Some(objectives[0].1 + penalty);
            }
            Combination::Weighted => {
                candidate.cost = Some(
                    objectives
                        .iter()
                        .map(|(s, c)| s.weight.unwrap_or(1.0) * c / s.scale.unwrap_or(1.0))
                        .sum::<f64>()
                        + penalty,
                );
            }
            Combination::Lexicographic => {
                objectives.sort_by_key(|(s, _)| s.priority.unwrap_or(u32::MAX));
                candidate.cost_vector = objectives.iter().map(|(_, c)| *c).collect();
                if let Some(first) = candidate.cost_vector.first_mut() {
                    *first += penalty;
                }
            }
        }
    }
}

pub(crate) fn objective_direction(spec: &Criterion) -> Direction {
    spec.direction.unwrap_or(Direction::Minimize)
}

fn validate_criterion(spec: &Criterion) -> Result<()> {
    match spec.role {
        Role::Objective => {
            if spec.relation.is_some() || spec.bound.is_some() {
                return Err(invalid(format!(
                    "criterion `{}`: an objective takes no relation/bound",
                    spec.id
                )));
            }
            if spec.direction.is_none() && !matches!(spec.statistic, Statistic::TargetLoss { .. }) {
                return Err(invalid(format!(
                    "criterion `{}`: an objective on this statistic needs an explicit direction",
                    spec.id
                )));
            }
        }
        Role::Report => {
            if spec.relation.is_some() || spec.bound.is_some() || spec.direction.is_some() {
                return Err(invalid(format!(
                    "criterion `{}`: a report criterion takes no relation, bound or direction",
                    spec.id
                )));
            }
        }
        Role::HardConstraint | Role::SoftConstraint => {
            if spec.relation.is_none() || spec.bound.is_none() {
                return Err(invalid(format!(
                    "criterion `{}`: a constraint needs `relation` and `bound`",
                    spec.id
                )));
            }
            if !spec.bound.unwrap().is_finite() {
                return Err(invalid(format!(
                    "criterion `{}`: bound must be finite",
                    spec.id
                )));
            }
            if spec.direction.is_some() {
                return Err(invalid(format!(
                    "criterion `{}`: a constraint takes no direction",
                    spec.id
                )));
            }
        }
    }
    if spec.role == Role::SoftConstraint && (spec.weight.is_none() || spec.scale.is_none()) {
        return Err(invalid(format!(
            "criterion `{}`: a soft constraint needs an explicit penalty `weight` and `scale`",
            spec.id
        )));
    }
    for (name, value) in [("weight", spec.weight), ("scale", spec.scale)] {
        if let Some(v) = value {
            if !v.is_finite() || v <= 0.0 {
                return Err(invalid(format!(
                    "criterion `{}`: {name} must be positive and finite",
                    spec.id
                )));
            }
        }
    }
    Ok(())
}

fn validate_combination(request: &DecisionRequest) -> Result<()> {
    let objectives: Vec<&Criterion> = request
        .criteria
        .iter()
        .filter(|c| c.role == Role::Objective)
        .collect();
    match request.combination {
        Combination::ConstrainedObjective => {
            if objectives.len() != 1 {
                return Err(invalid(format!(
                    "`constrained_objective` needs exactly one objective, found {}",
                    objectives.len()
                )));
            }
        }
        Combination::Weighted => {
            if objectives.is_empty() {
                return Err(invalid("`weighted` needs at least one objective"));
            }
            if objectives
                .iter()
                .any(|o| o.weight.is_none() || o.scale.is_none())
            {
                return Err(invalid(
                    "`weighted` needs an explicit `weight` and `scale` on every objective",
                ));
            }
        }
        Combination::Lexicographic => {
            if objectives.is_empty() {
                return Err(invalid("`lexicographic` needs at least one objective"));
            }
            let mut priorities = BTreeSet::new();
            for objective in &objectives {
                let Some(p) = objective.priority else {
                    return Err(invalid(
                        "`lexicographic` needs a `priority` on every objective",
                    ));
                };
                if !priorities.insert(p) {
                    return Err(invalid(format!("duplicate objective priority {p}")));
                }
            }
        }
    }
    Ok(())
}

fn resolve_scope(
    scope: &Scope,
    template: &CanonicalEventDocument,
    binding: &BindingPlan,
) -> Result<Option<BTreeSet<SubjectId>>> {
    let all: BTreeSet<SubjectId> = template.records.iter().map(|r| r.subject.clone()).collect();
    let resolved = match scope {
        Scope::All => return Ok(None),
        Scope::Subjects { subjects } => {
            for subject in subjects {
                if !all.contains(subject) {
                    return Err(invalid(format!("scope names unknown subject {}", subject.0)));
                }
            }
            subjects.iter().cloned().collect()
        }
        Scope::Band { decision, index } => {
            let bands = binding.subject_bands.get(decision).ok_or_else(|| {
                invalid(format!("scope refers to `{decision}`, which is not a banded decision"))
            })?;
            bands
                .iter()
                .filter(|(_, band)| **band == *index)
                .map(|(s, _)| s.clone())
                .collect()
        }
        Scope::DoseTag { tag, level } => template
            .records
            .iter()
            .filter(|r| {
                matches!(&r.event, mantra_data::EventKind::Dose { tags, .. }
                    if matches!(tags.get(tag), Some(mantra_data::DoseTagValue::Level(l)) if l == level))
            })
            .map(|r| r.subject.clone())
            .collect::<BTreeSet<_>>(),
    };
    let resolved: BTreeSet<SubjectId> = resolved;
    if resolved.is_empty() {
        return Err(invalid("a criterion scope resolves to no subject"));
    }
    Ok(Some(resolved))
}

pub(crate) fn error_of(kind: ErrorKind, metric: f64, target: f64) -> Option<f64> {
    let e = match kind {
        ErrorKind::Absolute => metric - target,
        ErrorKind::Relative => (metric - target) / target,
        ErrorKind::LogRatio => {
            if metric <= 0.0 {
                return None;
            }
            (metric / target).ln()
        }
    };
    e.is_finite().then_some(e)
}

pub(crate) fn reduce_errors(reduction: ErrorReduction, errors: &[f64]) -> f64 {
    let n = errors.len() as f64;
    match reduction {
        ErrorReduction::Rmse => (errors.iter().map(|e| e * e).sum::<f64>() / n).sqrt(),
        ErrorReduction::MeanSquaredError => errors.iter().map(|e| e * e).sum::<f64>() / n,
        ErrorReduction::MeanAbsoluteError => errors.iter().map(|e| e.abs()).sum::<f64>() / n,
    }
}

fn summarise(summary: Summary, values: &mut [f64]) -> f64 {
    match summary {
        Summary::Mean => values.iter().sum::<f64>() / values.len() as f64,
        Summary::Minimum => values.iter().cloned().fold(f64::INFINITY, f64::min),
        Summary::Maximum => values.iter().cloned().fold(f64::NEG_INFINITY, f64::max),
        Summary::Median => {
            values.sort_by(f64::total_cmp);
            let n = values.len();
            if n % 2 == 1 {
                values[n / 2]
            } else {
                0.5 * (values[n / 2 - 1] + values[n / 2])
            }
        }
    }
}

/// Every discrete assignment, last decision-slot fastest. Errors (never truncates) when the
/// product exceeds `max_candidates`.
pub(crate) fn enumerate_assignments(
    arities: &[(String, usize, Vec<f64>)],
    max_candidates: usize,
) -> Result<Vec<Assignment>> {
    let mut total: usize = 1;
    for (id, arity, values) in arities {
        for _ in 0..*arity {
            total = total
                .checked_mul(values.len())
                .ok_or_else(|| invalid(format!("candidate count overflows at decision `{id}`")))?;
        }
    }
    if total > max_candidates {
        return Err(invalid(format!(
            "the discrete product has {total} candidates, above `max_candidates` = \
{max_candidates}; raise it deliberately, or use `separable`/`ordered_band_dp` where the loss is \
additive"
        )));
    }
    let slots: Vec<(usize, usize)> = arities
        .iter()
        .enumerate()
        .flat_map(|(d, (_, arity, _))| (0..*arity).map(move |s| (d, s)))
        .collect();
    let mut out = Vec::with_capacity(total);
    for n in 0..total {
        let mut rest = n;
        let mut picks = vec![0usize; slots.len()];
        for (i, (d, _)) in slots.iter().enumerate().rev() {
            let radix = arities[*d].2.len();
            picks[i] = rest % radix;
            rest /= radix;
        }
        let mut assignment = Assignment::new();
        for (i, (d, _)) in slots.iter().enumerate() {
            assignment
                .entry(arities[*d].0.clone())
                .or_default()
                .push(arities[*d].2[picks[i]]);
        }
        out.push(assignment);
    }
    Ok(out)
}

/// Selection among evaluated candidates under the request's combination rule.
pub(crate) fn select(ctx: &Context, candidates: &[CandidateResult]) -> Selection {
    let evaluated: Vec<&CandidateResult> = candidates
        .iter()
        .filter(|c| c.status == CandidateStatus::Evaluated)
        .collect();
    let rule = match ctx.request.combination {
        Combination::ConstrainedObjective => {
            "lowest objective cost (maximised objectives negated) among candidates satisfying \
every hard constraint; first in enumeration order on an exact tie"
        }
        Combination::Weighted => {
            "lowest weighted cost sum(weight*cost/scale)+penalties among feasible candidates; first \
in enumeration order on an exact tie"
        }
        Combination::Lexicographic => {
            "objectives in priority order; a candidate within tie_tolerance of the best at one level \
proceeds to the next; first in enumeration order on an exact tie"
        }
    }
    .to_string();
    let mut selection = Selection {
        status: SelectionStatus::NoEvaluableCandidate,
        selected: None,
        ties: Vec::new(),
        least_infeasible: Vec::new(),
        active_constraints: Vec::new(),
        tightest_constraint: None,
        rule,
    };
    if evaluated.is_empty() {
        return selection;
    }
    let feasible: Vec<&CandidateResult> =
        evaluated.iter().copied().filter(|c| c.feasible).collect();
    if feasible.is_empty() {
        selection.status = SelectionStatus::Infeasible;
        let mut ranked = evaluated.clone();
        ranked.sort_by(|a, b| {
            a.relative_violation
                .unwrap_or(f64::INFINITY)
                .total_cmp(&b.relative_violation.unwrap_or(f64::INFINITY))
                .then(a.index.cmp(&b.index))
        });
        selection.least_infeasible = ranked.iter().take(5).map(|c| c.index).collect();
        return selection;
    }
    let best: &CandidateResult = match ctx.request.combination {
        Combination::Lexicographic => {
            let mut objectives: Vec<&Criterion> = ctx
                .request
                .criteria
                .iter()
                .filter(|c| c.role == Role::Objective)
                .collect();
            objectives.sort_by_key(|o| o.priority.unwrap_or(u32::MAX));
            let mut survivors = feasible.clone();
            for (level, objective) in objectives.iter().enumerate() {
                let min = survivors
                    .iter()
                    .map(|c| c.cost_vector[level])
                    .fold(f64::INFINITY, f64::min);
                let tolerance = objective.tie_tolerance.unwrap_or(0.0);
                survivors.retain(|c| c.cost_vector[level] <= min + tolerance);
            }
            let mut best = survivors[0];
            for c in &survivors {
                if lex_less(&c.cost_vector, &best.cost_vector) {
                    best = c;
                }
            }
            best
        }
        _ => {
            let mut best = feasible[0];
            for c in &feasible {
                if c.cost.unwrap_or(f64::INFINITY) < best.cost.unwrap_or(f64::INFINITY) {
                    best = c;
                }
            }
            best
        }
    };
    selection.status = SelectionStatus::Selected;
    selection.selected = Some(best.index);
    selection.ties = feasible
        .iter()
        .filter(|c| {
            c.index != best.index && c.cost == best.cost && c.cost_vector == best.cost_vector
        })
        .map(|c| c.index)
        .collect();
    let mut tightest: Option<(f64, String)> = None;
    for result in &best.criteria {
        if matches!(result.role, Role::HardConstraint | Role::SoftConstraint) {
            if let (Some(margin), Some(bound)) = (result.margin, result.bound) {
                let scale = bound.abs().max(1.0);
                if margin.abs() <= 1e-6 * scale {
                    selection.active_constraints.push(result.id.clone());
                }
                let relative = margin / scale;
                if tightest.as_ref().is_none_or(|(m, _)| relative < *m) {
                    tightest = Some((relative, result.id.clone()));
                }
            }
        }
    }
    selection.tightest_constraint = tightest.map(|(_, id)| id);
    selection
}

fn lex_less(a: &[f64], b: &[f64]) -> bool {
    for (x, y) in a.iter().zip(b) {
        if x < y {
            return true;
        }
        if x > y {
            return false;
        }
    }
    false
}

pub(crate) const DECISION_REQUEST_SCHEMA_ID: &str = crate::request::DECISION_REQUEST_SCHEMA;
