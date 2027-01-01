//! The value-only candidate evaluator (issue #66, stage 1) and exact enumeration.
//!
//! One candidate evaluation is one resolved scenario: every criterion of the candidate reads the
//! same materialised events and the same declared subjects/draws. Metrics come from #64
//! (`compute_derived_metrics`); this module only composes them — per-realisation error first,
//! population reduction second, so `E[loss(metric_i)]` is never replaced by `loss(metric(mean
//! curve))`. Failures stay in every denominator.
use mantra_types::math;

use crate::bind::{resolve, BindingPlan};
use crate::report::*;
use crate::request::*;
use crate::virtual_population::VirtualPopulationLayer;
use mantra_data::{
    canonical_hash, compile_event_document, scenario_fingerprint, CanonicalEventDocument,
    SegmentedPopulation,
};
use mantra_engine::derived_metrics::{
    compute_derived_metrics, DerivedMetricRequest, EventTimeObservation, IndicatorState,
    MetricOutput, MetricSpec, MetricStatus, OutputKind, DERIVED_METRIC_REQUEST_SCHEMA,
};
use mantra_model::{ExecutableModelPlan, RuntimePolicy};
use mantra_types::quantile::weighted_inverse_cdf;
use mantra_types::{MantraError, Result, SubjectId};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

/// One realisation: subject, parameter draw, variability draw, noise draw and, over a
/// prevalence-weighted virtual population (issue #452), the virtual patient's candidate index.
pub(crate) type Key = (
    String,
    Option<usize>,
    Option<usize>,
    Option<usize>,
    Option<usize>,
);

#[derive(Clone)]
pub(crate) struct MetricGroup {
    pub target: mantra_engine::derived_metrics::MetricTarget,
    pub trajectory: mantra_engine::derived_metrics::TrajectorySpec,
    /// The template periodic regimen of the group's metrics (issue #66); a candidate's regimen
    /// decisions are written into a copy of it (`Context::regimens_for`).
    pub regimen: Option<mantra_engine::derived_metrics::PeriodicRegimen>,
    /// Issue #255: the group's declared derived series.
    pub series: Vec<mantra_engine::derived_metrics::SeriesSpec>,
    pub specs: Vec<MetricSpec>,
}

/// One candidate's regimen per metric group (`None` for a group without a regimen).
pub(crate) type Regimens = Vec<Option<mantra_engine::derived_metrics::PeriodicRegimen>>;

#[derive(Clone, Copy)]
pub(crate) struct Slot {
    pub group: usize,
    pub index: usize,
}

#[derive(Clone)]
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
    /// Issue #255.
    IndicatorRate {
        slot: Slot,
    },
    Count {
        slot: Slot,
        reduction: CountReduction,
    },
    EventProbability {
        slot: Slot,
        time: f64,
    },
    RestrictedMean {
        slot: Slot,
    },
}

#[derive(Clone, Copy)]
pub(crate) enum CountReduction {
    Mean,
    ZeroFraction,
    Quantile(f64),
}

#[derive(Clone)]
pub(crate) struct CCriterion {
    pub spec: Criterion,
    pub stat: CStat,
    /// `None` = every subject.
    pub scope: Option<BTreeSet<SubjectId>>,
}

/// One epistemic world (issue #66 stage 5): a plan with a weight. `conditional_point_estimate` has
/// exactly one; a parameter-draw or scenario treatment has one per draw or scenario. A world whose
/// plan could not be built stays in every denominator.
#[derive(Clone)]
pub(crate) struct World {
    pub id: String,
    pub weight: f64,
    pub plan: std::result::Result<ExecutableModelPlan, String>,
}

/// The aggregation of per-world criterion values.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Aggregation {
    WeightedMean,
    /// The single worst world.
    Worst,
    /// The mean of the worst `ceil(f n)` worlds.
    Cvar(f64),
}

impl Aggregation {
    pub fn name(&self) -> String {
        match self {
            Self::WeightedMean => "weighted_mean".into(),
            Self::Worst => "worst_case".into(),
            Self::Cvar(f) => format!("cvar_{f}"),
        }
    }
}

/// External epistemic inputs of a decision run: the outer parameter draws of a #24 uncertainty
/// report and/or structural scenario models. Passing inputs the request's treatment does not use
/// is an error, never silently ignored.
#[derive(Default, Clone)]
pub struct UncertaintyInputs {
    pub draws: Option<mantra_engine::derived_metrics::ParameterDraws>,
    pub scenarios: Vec<(String, ExecutableModelPlan)>,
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
    pub worlds: Vec<World>,
    pub aggregation: Aggregation,
    pub uncertainty_source: BTreeMap<String, String>,
    /// The prevalence-weighted virtual population every candidate is evaluated over (issue #452):
    /// each realisation is one VP under one subject of the scenario, weighted by the VP's
    /// prevalence weight. `None`: every realisation weighs one.
    pub vpop: Option<Arc<VirtualPopulationLayer>>,
}

/// A criterion before margin/penalty: value, denominators and the reason it is not evaluable.
pub(crate) struct RawCriterion {
    pub value: Option<f64>,
    pub denominators: Denominators,
    /// Issue #420: the not-ok realisations, named up to [`NOT_OK_REALISATIONS_NAMED`].
    pub not_ok_realisations: Vec<NotOkRealisation>,
    pub not_evaluable: Option<String>,
}

/// The not-ok realisations a criterion counts and the first of them it names (issue #420).
#[derive(Default)]
struct NotOkTally {
    count: usize,
    /// Their prevalence weights' sum (issue #452).
    weight: f64,
    named: Vec<NotOkRealisation>,
}

impl NotOkTally {
    fn note(&mut self, weight: f64, realisation: impl FnOnce() -> NotOkRealisation) {
        self.count += 1;
        self.weight += weight;
        if self.named.len() < NOT_OK_REALISATIONS_NAMED {
            self.named.push(realisation());
        }
    }
}

#[derive(Default)]
pub(crate) struct GroupOutput {
    /// metric id -> value when `ok`, `None` otherwise: a scalar's or fraction's value, a time
    /// output's time, `1`/`0` for a true/false indicator (`None` when unknown), a count.
    pub values: BTreeMap<Key, BTreeMap<String, Option<f64>>>,
    /// Issue #255: metric id -> an `ok` event-time observation.
    pub events: BTreeMap<Key, BTreeMap<String, EventTimeObservation>>,
    pub failed: BTreeSet<Key>,
    /// Decision sensitivities per realisation and metric id, present only when the metrics ran on
    /// a decision-seeded plan (issue #66 stage 3).
    pub sensitivities:
        BTreeMap<Key, BTreeMap<String, mantra_engine::derived_metrics::MetricSensitivity>>,
    /// Issue #420: metric id -> what the evaluation said of a metric with no usable value.
    pub not_ok: BTreeMap<Key, BTreeMap<String, NotOkRealisation>>,
    /// Issue #452: why a virtual patient's realisations failed (its plan, or its evaluation).
    pub failure_reasons: BTreeMap<Key, String>,
}

/// A metric as a report names it (issue #420): its kind and what it reads, e.g. `integral of DV`.
fn metric_label(group: &MetricGroup, spec: &MetricSpec) -> String {
    let kind = serde_json::to_value(&spec.kind)
        .ok()
        .and_then(|value| value.get("kind")?.as_str().map(str::to_owned))
        .unwrap_or_else(|| "metric".into());
    match &spec.series {
        Some(series) => format!("{kind} of series {series}"),
        None => format!("{kind} of {}", group.target.id().0),
    }
}

fn unsupported(message: impl Into<String>) -> MantraError {
    MantraError::Unsupported(message.into())
}

fn invalid(message: impl Into<String>) -> MantraError {
    MantraError::Validation(message.into())
}

/// The real number a criterion reads from a metric's typed output (issue #255): a scalar's or
/// fraction's value, a time's time, an indicator as `1`/`0` (none when unknown), a count.
pub(crate) fn reduced_value(output: &MetricOutput) -> Option<f64> {
    match output {
        MetricOutput::Scalar { value, .. } | MetricOutput::Fraction { value, .. } => Some(*value),
        MetricOutput::Time { time, .. } => Some(*time),
        MetricOutput::Indicator { state, .. } => match state {
            IndicatorState::True => Some(1.0),
            IndicatorState::False => Some(0.0),
            IndicatorState::Unknown => None,
        },
        MetricOutput::Count { count, .. } | MetricOutput::Episodes { count, .. } => {
            Some(*count as f64)
        }
        MetricOutput::EventTime { .. } | MetricOutput::TimeSeries { .. } => None,
    }
}

/// The output types a statistic reads, by name.
fn require_output(
    criterion: &str,
    metric: &MetricRef,
    allowed: &[OutputKind],
    statistic: &str,
) -> Result<()> {
    let kind = metric.metric.output_kind();
    if !allowed.contains(&kind) {
        let hint = match kind {
            OutputKind::EventTime => {
                " (an event time is reduced by event_probability or restricted_mean_event_time: \
                 a mean or a loss of event times would drop or misplace the censored ones)"
            }
            OutputKind::Indicator => " (an indicator is reduced by indicator_rate)",
            OutputKind::Count | OutputKind::Episodes => {
                " (a count is reduced by expected_count, zero_event_probability or count_quantile)"
            }
            OutputKind::TimeSeries => " (read one time of a series with value_at_time)",
            _ => "",
        };
        return Err(invalid(format!(
            "criterion `{criterion}`: {statistic} does not read a {} output{hint}",
            kind.quantity()
        )));
    }
    Ok(())
}

const SCALAR_OUTPUTS: [OutputKind; 3] =
    [OutputKind::Scalar, OutputKind::Time, OutputKind::Fraction];

impl<'a> Context<'a> {
    pub fn build(
        plan: &'a ExecutableModelPlan,
        template: &'a CanonicalEventDocument,
        request: &'a DecisionRequest,
        policy: &'a RuntimePolicy,
        model_hash: &'a str,
    ) -> Result<Self> {
        Self::build_inner(
            plan,
            template,
            request,
            policy,
            model_hash,
            false,
            &UncertaintyInputs::default(),
            None,
            None,
        )
    }

    pub fn build_with(
        plan: &'a ExecutableModelPlan,
        template: &'a CanonicalEventDocument,
        request: &'a DecisionRequest,
        policy: &'a RuntimePolicy,
        model_hash: &'a str,
        for_sensitivity: bool,
        inputs: &UncertaintyInputs,
    ) -> Result<Self> {
        Self::build_inner(
            plan,
            template,
            request,
            policy,
            model_hash,
            for_sensitivity,
            inputs,
            None,
            None,
        )
    }

    /// A context whose population layer is a prevalence-weighted virtual population (issue
    /// #452), prepared and checked by `virtual_population::prepare`.
    pub fn build_over_virtual_population(
        plan: &'a ExecutableModelPlan,
        template: &'a CanonicalEventDocument,
        request: &'a DecisionRequest,
        policy: &'a RuntimePolicy,
        model_hash: &'a str,
        for_sensitivity: bool,
        layer: VirtualPopulationLayer,
    ) -> Result<Self> {
        Self::build_inner(
            plan,
            template,
            request,
            policy,
            model_hash,
            for_sensitivity,
            &UncertaintyInputs::default(),
            None,
            Some(Arc::new(layer)),
        )
    }

    /// A context for a modified `request` (other cutpoints, say) over the same plan, template and
    /// epistemic worlds.
    pub fn rebind<'b>(&'b self, request: &'b DecisionRequest) -> Result<Context<'b>> {
        Context::build_inner(
            self.plan,
            self.template,
            request,
            self.policy,
            self.model_hash,
            false,
            &UncertaintyInputs::default(),
            Some((
                self.worlds.clone(),
                self.aggregation,
                self.uncertainty_source.clone(),
            )),
            self.vpop.clone(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn build_inner(
        plan: &'a ExecutableModelPlan,
        template: &'a CanonicalEventDocument,
        request: &'a DecisionRequest,
        policy: &'a RuntimePolicy,
        model_hash: &'a str,
        for_sensitivity: bool,
        inputs: &UncertaintyInputs,
        preset_worlds: Option<(Vec<World>, Aggregation, BTreeMap<String, String>)>,
        vpop: Option<Arc<VirtualPopulationLayer>>,
    ) -> Result<Self> {
        if request.schema_version != DECISION_REQUEST_SCHEMA_ID {
            return Err(invalid(format!(
                "decision request schema_version must be `{DECISION_REQUEST_SCHEMA_ID}`"
            )));
        }
        if let (Some(source), None) = (&request.virtual_population, &vpop) {
            return Err(invalid(format!(
                "the request's population is a virtual population (ledger {}, VPop {}): supply the \
cohort ledger and the VPop report it names (`mantra design --ledger --vpop`)",
                source.ledger_sha256, source.vpop_digest
            )));
        }
        let (worlds, aggregation, uncertainty_source) = match preset_worlds {
            Some(preset) => preset,
            None => build_worlds(plan, request, inputs)?,
        };
        if request.criteria.is_empty() {
            return Err(invalid("a decision request needs at least one criterion"));
        }
        crate::units::validate_units(plan, template, request)?;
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
            let key = if metric.series.is_empty() {
                canonical_hash(&(&metric.target, &metric.trajectory, &metric.regimen))?
            } else {
                canonical_hash(&(
                    &metric.target,
                    &metric.trajectory,
                    &metric.regimen,
                    &metric.series,
                ))?
            };
            let group = match group_keys.iter().position(|k| *k == key) {
                Some(g) => g,
                None => {
                    groups.push(MetricGroup {
                        target: metric.target.clone(),
                        trajectory: metric.trajectory.clone(),
                        regimen: metric.regimen.clone(),
                        series: metric.series.clone(),
                        specs: Vec::new(),
                    });
                    group_keys.push(key);
                    groups.len() - 1
                }
            };
            let index = groups[group].specs.len();
            let mut spec = MetricSpec::new(format!("m{index}"), metric.metric.clone());
            spec.series = metric.metric_series.clone();
            groups[group].specs.push(spec);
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
                    require_output(&spec.id, metric, &SCALAR_OUTPUTS, "target_loss")?;
                    CStat::TargetLoss {
                        slot: slot_for(metric)?,
                        error: *error,
                        target: *target,
                        reduction: *reduction,
                    }
                }
                Statistic::MetricSummary { metric, summary } => {
                    require_output(&spec.id, metric, &SCALAR_OUTPUTS, "metric_summary")?;
                    CStat::Summary {
                        slot: slot_for(metric)?,
                        summary: *summary,
                    }
                }
                Statistic::IndicatorRate { metric } => {
                    require_output(&spec.id, metric, &[OutputKind::Indicator], "indicator_rate")?;
                    CStat::IndicatorRate {
                        slot: slot_for(metric)?,
                    }
                }
                Statistic::ExpectedCount { metric }
                | Statistic::ZeroEventProbability { metric }
                | Statistic::CountQuantile { metric, .. } => {
                    require_output(
                        &spec.id,
                        metric,
                        &[OutputKind::Count, OutputKind::Episodes],
                        "a count reduction",
                    )?;
                    let reduction = match &spec.statistic {
                        Statistic::ExpectedCount { .. } => CountReduction::Mean,
                        Statistic::ZeroEventProbability { .. } => CountReduction::ZeroFraction,
                        Statistic::CountQuantile { probability, .. } => {
                            if !(0.0..=1.0).contains(probability) {
                                return Err(invalid(format!(
                                    "criterion `{}`: a count quantile's probability lies in [0, 1]",
                                    spec.id
                                )));
                            }
                            CountReduction::Quantile(*probability)
                        }
                        _ => unreachable!(),
                    };
                    CStat::Count {
                        slot: slot_for(metric)?,
                        reduction,
                    }
                }
                Statistic::EventProbability { metric, time } => {
                    require_output(
                        &spec.id,
                        metric,
                        &[OutputKind::EventTime],
                        "event_probability",
                    )?;
                    if !(time.is_finite() && *time >= 0.0) {
                        return Err(invalid(format!(
                            "criterion `{}`: event_probability's time is a finite time since origin",
                            spec.id
                        )));
                    }
                    CStat::EventProbability {
                        slot: slot_for(metric)?,
                        time: *time,
                    }
                }
                Statistic::RestrictedMeanEventTime { metric } => {
                    require_output(
                        &spec.id,
                        metric,
                        &[OutputKind::EventTime],
                        "restricted_mean_event_time",
                    )?;
                    CStat::RestrictedMean {
                        slot: slot_for(metric)?,
                    }
                }
                Statistic::Attainment { conditions } => {
                    if conditions.is_empty() {
                        return Err(invalid(format!(
                            "criterion `{}`: attainment needs at least one condition",
                            spec.id
                        )));
                    }
                    let mut compiled = Vec::new();
                    for condition in conditions {
                        require_output(&spec.id, &condition.metric, &SCALAR_OUTPUTS, "attainment")?;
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
        if binding.has_regimen_decisions() && groups.iter().any(|group| group.regimen.is_none()) {
            return Err(invalid(
                "a decision binds into a periodic regimen, so every metric of the request must \
declare one: a metric without a regimen would not depend on the decision",
            ));
        }
        binding.validate_regimens(groups.iter().filter_map(|g| g.regimen.as_ref()))?;
        Ok(Self {
            plan,
            template,
            request,
            policy,
            model_hash,
            binding,
            groups,
            criteria,
            worlds,
            aggregation,
            uncertainty_source,
            vpop,
        })
    }

    /// A realisation's weight relative to the virtual population's largest (issue #452): one
    /// wherever there is no virtual population. Every VPop sum is `sum r x / sum r` in these
    /// units, so a VPop whose weights are all equal sums exactly as the unweighted reduction does.
    pub fn relative_weight(&self, key: &Key) -> f64 {
        match (&self.vpop, key.4) {
            (Some(layer), Some(candidate)) => layer.relative_weight(candidate),
            _ => 1.0,
        }
    }

    /// A realisation's prevalence weight as the VPop report states it; one with no VPop.
    pub fn prevalence_weight(&self, key: &Key) -> f64 {
        match (&self.vpop, key.4) {
            (Some(layer), Some(candidate)) => layer.weight(candidate),
            _ => 1.0,
        }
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
        let mut fingerprint = scenario_fingerprint(&population)?;
        if self.binding.has_regimen_decisions() {
            // The regimen is part of the candidate scenario: two candidates that differ only in a
            // regimen field must not share a fingerprint (nor collide).
            let regimens = self.regimens_for(assignment)?;
            fingerprint = canonical_hash(&(fingerprint, regimens))?;
        }
        Ok((population, summaries, fingerprint))
    }

    /// Each metric group's regimen with `assignment`'s regimen decisions written into it.
    pub fn regimens_for(&self, assignment: &Assignment) -> Result<Regimens> {
        let patch = self.binding.regimen_patch(assignment)?;
        self.groups
            .iter()
            .map(|group| match &group.regimen {
                Some(regimen) if !patch.is_empty() => patch.apply(regimen).map(Some),
                other => Ok(other.clone()),
            })
            .collect()
    }

    /// The population layer every world is evaluated over: under an epistemic treatment the
    /// `parameter_uncertainty` layer's variability draws become the inner `population` layer (the
    /// parameter axis is the set of worlds), so parameter and variability uncertainty stay two
    /// separate axes with keyed, candidate-independent variability streams.
    pub fn inner_population(&self) -> mantra_engine::derived_metrics::PopulationSpec {
        use mantra_engine::derived_metrics::PopulationSpec;
        match &self.request.population {
            PopulationSpec::ParameterUncertainty {
                variability_draws,
                quantiles,
                seed,
            } => PopulationSpec::Population {
                draws: *variability_draws,
                quantiles: quantiles.clone(),
                seed: *seed,
            },
            other => other.clone(),
        }
    }

    /// Every world's group outputs for `population` (a failed world keeps its reason).
    pub fn run_worlds(
        &self,
        population: &SegmentedPopulation,
        regimens: &Regimens,
    ) -> Vec<std::result::Result<Vec<GroupOutput>, String>> {
        self.worlds
            .iter()
            .map(|world| match &world.plan {
                Ok(plan) => self
                    .run_groups_on(plan, population, regimens)
                    .map_err(|error| format!("{error}")),
                Err(message) => Err(message.clone()),
            })
            .collect()
    }

    /// Run every metric group of the request on `population` (already restricted, if wanted) in
    /// the request's single world (the separable and DP strategies need exactly one).
    pub fn run_groups(
        &self,
        population: &SegmentedPopulation,
        regimens: &Regimens,
    ) -> Result<Vec<GroupOutput>> {
        if self.worlds.len() != 1 {
            return Err(unsupported(
                "this strategy evaluates one world; an epistemic treatment with several draws or \
scenarios needs `enumerate` or `optimize`",
            ));
        }
        self.run_groups_on(self.plan, population, regimens)
    }

    /// [`Self::run_groups`] on `plan`, which may be the request's plan with decision seeds.
    ///
    /// Over a virtual population (issue #452) every VP is run on its own plan (the request's plan
    /// with the VP's point as its fixed coordinates, and `plan`'s decision seeds), the VPs side by
    /// side on the candidate axis and collected in their order, and each realisation is keyed by
    /// the VP's candidate index: the same VPs in every candidate, never keyed by the candidate. A
    /// VP whose plan or evaluation fails keeps its realisations, as failed, with the reason.
    pub fn run_groups_on(
        &self,
        plan: &ExecutableModelPlan,
        population: &SegmentedPopulation,
        regimens: &Regimens,
    ) -> Result<Vec<GroupOutput>> {
        let Some(layer) = &self.vpop else {
            return self.run_groups_on_plan(plan, population, regimens);
        };
        let seeds = plan.decision_seeds.clone();
        let per_patient = mantra_exec::map_outer(
            mantra_exec::Axis::Candidate,
            self.policy.num_threads,
            layer.patients.len(),
            |k| match &layer.patients[k].plan {
                Err(reason) => Err(reason.clone()),
                Ok(vp_plan) => match &seeds {
                    Some(layout) => self.run_groups_on_plan(
                        &vp_plan.with_decision_seeds(layout.clone()),
                        population,
                        regimens,
                    ),
                    None => self.run_groups_on_plan(vp_plan, population, regimens),
                }
                .map_err(|error| format!("{error}")),
            },
        )?;
        let mut merged: Vec<GroupOutput> =
            self.groups.iter().map(|_| GroupOutput::default()).collect();
        for (patient, outcome) in layer.patients.iter().zip(per_patient) {
            let vp = Some(patient.candidate);
            let rekey = |key: Key| -> Key { (key.0, key.1, key.2, key.3, vp) };
            match outcome {
                Ok(outputs) => {
                    for (into, from) in merged.iter_mut().zip(outputs) {
                        into.values
                            .extend(from.values.into_iter().map(|(k, v)| (rekey(k), v)));
                        into.events
                            .extend(from.events.into_iter().map(|(k, v)| (rekey(k), v)));
                        into.failed.extend(from.failed.into_iter().map(rekey));
                        into.sensitivities
                            .extend(from.sensitivities.into_iter().map(|(k, v)| (rekey(k), v)));
                        into.not_ok
                            .extend(from.not_ok.into_iter().map(|(k, metrics)| {
                                let metrics = metrics
                                    .into_iter()
                                    .map(|(id, realisation)| {
                                        (
                                            id,
                                            NotOkRealisation {
                                                virtual_patient: vp,
                                                ..realisation
                                            },
                                        )
                                    })
                                    .collect();
                                (rekey(k), metrics)
                            }));
                    }
                }
                Err(reason) => {
                    for into in &mut merged {
                        for subject in &population.subjects {
                            let key: Key = (subject.subject.0.clone(), None, None, None, vp);
                            into.failed.insert(key.clone());
                            into.failure_reasons.insert(key, reason.clone());
                        }
                    }
                }
            }
        }
        Ok(merged)
    }

    /// [`Self::run_groups_on`] on one plan, with no virtual population.
    fn run_groups_on_plan(
        &self,
        plan: &ExecutableModelPlan,
        population: &SegmentedPopulation,
        regimens: &Regimens,
    ) -> Result<Vec<GroupOutput>> {
        let mut outputs = Vec::new();
        for (group, regimen) in self.groups.iter().zip(regimens) {
            let request = DerivedMetricRequest {
                frem_experiment: None,
                // A composite target is a `v1alpha3` field; an endpoint keeps `v1alpha2`.
                schema_version: if group.target.composite().is_some() {
                    mantra_engine::derived_metrics::DERIVED_METRIC_REQUEST_SCHEMA_V1ALPHA3
                        .to_string()
                } else {
                    DERIVED_METRIC_REQUEST_SCHEMA.to_string()
                },
                target: group.target.clone(),
                trajectory: group.trajectory.clone(),
                series: group.series.clone(),
                metrics: group.specs.clone(),
                population: self.inner_population(),
                numerics: self.request.numerics,
                summary: None,
                regimen: regimen.clone(),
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
                    None,
                );
                let mut metrics = BTreeMap::new();
                for spec in &group.specs {
                    let found = result.metrics.iter().find(|m| m.id == spec.id);
                    let ok = found.filter(|metric| metric.status == MetricStatus::Ok);
                    let value = ok
                        .and_then(|metric| metric.output.as_ref())
                        .and_then(reduced_value);
                    if let Some(MetricOutput::EventTime { observation, .. }) =
                        ok.and_then(|metric| metric.output.as_ref())
                    {
                        output
                            .events
                            .entry(key.clone())
                            .or_default()
                            .insert(spec.id.clone(), *observation);
                    }
                    let value = value.filter(|v| v.is_finite());
                    let event = output
                        .events
                        .get(&key)
                        .is_some_and(|events| events.contains_key(&spec.id));
                    if value.is_none() && !event {
                        output.not_ok.entry(key.clone()).or_default().insert(
                            spec.id.clone(),
                            NotOkRealisation {
                                world: None,
                                subject: key.0.clone(),
                                parameter_draw: key.1,
                                variability_draw: key.2,
                                noise_draw: key.3,
                                virtual_patient: key.4,
                                metric: metric_label(group, spec),
                                status: found.map(|metric| metric.status),
                                estimated_error: found
                                    .and_then(|metric| metric.certificate.estimated_error),
                                tolerance: found.map(|metric| metric.certificate.tolerance),
                                termination_reason: found
                                    .map(|metric| metric.certificate.termination_reason.clone()),
                                reason: None,
                            },
                        );
                    }
                    metrics.insert(spec.id.clone(), value);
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
                    None,
                ));
            }
            outputs.push(output);
        }
        Ok(outputs)
    }

    /// A realisation's event-time observation for an event-time metric.
    pub fn event_at(
        &self,
        outputs: &[GroupOutput],
        slot: Slot,
        key: &Key,
    ) -> Option<EventTimeObservation> {
        let group = &outputs[slot.group];
        if group.failed.contains(key) {
            return None;
        }
        group
            .events
            .get(key)?
            .get(&self.groups[slot.group].specs[slot.index].id)
            .copied()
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
            CStat::TargetLoss { slot, .. }
            | CStat::Summary { slot, .. }
            | CStat::IndicatorRate { slot }
            | CStat::Count { slot, .. }
            | CStat::EventProbability { slot, .. }
            | CStat::RestrictedMean { slot } => vec![*slot],
            CStat::Attainment { conditions } => conditions.iter().map(|c| c.0).collect(),
        }
    }

    pub fn evaluate_criterion(
        &self,
        criterion: &CCriterion,
        outputs: &[GroupOutput],
    ) -> CriterionResult {
        self.finalize_criterion(criterion, self.raw_criterion(criterion, outputs))
    }

    pub fn raw_criterion(&self, criterion: &CCriterion, outputs: &[GroupOutput]) -> RawCriterion {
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
        let is_failed = |k: &Key| slots.iter().any(|s| outputs[s.group].failed.contains(k));
        let failed = keys.iter().filter(|k| is_failed(k)).count();
        // Issue #452: every realisation's weight relative to the VPop's largest (one with no VPop),
        // so every rate and mean is `sum r x / sum r`, and with no VPop (or equal weights) each
        // sum is the unweighted one to the bit: `1.0 * x` is `x` and a sum of ones is a count.
        let requested_weight: f64 = keys.iter().map(|k| self.relative_weight(k)).sum();
        let mut not_ok = NotOkTally::default();
        let mut values: Vec<f64> = Vec::new();
        // The relative weight of each value in `values`, and its prevalence weight (the VPop's
        // own, which a weighted quantile reads, as `qsp simulate --vpop` does).
        let mut weights: Vec<f64> = Vec::new();
        let mut prevalence: Vec<f64> = Vec::new();
        let mut attained = 0.0_f64;
        let mut value: Option<f64> = None;
        let mut not_evaluable: Option<String> = None;
        let mut push = |values: &mut Vec<f64>, key: &Key, v: f64| {
            values.push(v);
            weights.push(self.relative_weight(key));
            prevalence.push(self.prevalence_weight(key));
        };

        match &criterion.stat {
            CStat::Attainment { conditions } => {
                for key in &keys {
                    let mut all = true;
                    let mut missing = None;
                    for (slot, relation, bound) in conditions {
                        match self.slot_value(outputs, *slot, key) {
                            Some(v) => all &= relation.holds(v, *bound),
                            None => {
                                missing = missing.or(Some(*slot));
                                all = false;
                            }
                        }
                    }
                    if let Some(slot) = missing {
                        if !is_failed(key) {
                            not_ok.note(self.prevalence_weight(key), || {
                                self.not_ok_realisation(outputs, slot, key)
                            });
                        }
                    }
                    if all {
                        attained += self.relative_weight(key);
                    }
                }
                if requested == 0 {
                    not_evaluable = Some("the scope has no realisations".into());
                } else {
                    value = Some(attained / requested_weight);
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
                    match self.slot_value(outputs, *slot, key) {
                        Some(m) => match error_of(*error, m, *target) {
                            Some(e) => push(&mut values, key, e),
                            None => not_ok.note(self.prevalence_weight(key), || NotOkRealisation {
                                status: Some(MetricStatus::Ok),
                                reason: Some(format!(
                                    "the target loss is not defined at the metric's value {m}"
                                )),
                                ..self.not_ok_realisation(outputs, *slot, key)
                            }),
                        },
                        None => not_ok.note(self.prevalence_weight(key), || {
                            self.not_ok_realisation(outputs, *slot, key)
                        }),
                    }
                }
                if requested == 0 {
                    not_evaluable = Some("the scope has no realisations".into());
                } else if failed + not_ok.count > 0 {
                    not_evaluable = Some(format!(
                        "{failed} failed and {} not-ok realisation(s) of {requested}: a loss \
over a partial set would silently drop them",
                        not_ok.count
                    ));
                } else {
                    value = Some(reduce_errors_weighted(*reduction, &values, &weights));
                }
            }
            CStat::Summary { slot, summary } => {
                for key in &keys {
                    if outputs[slot.group].failed.contains(key) {
                        continue;
                    }
                    match self.slot_value(outputs, *slot, key) {
                        Some(m) => push(&mut values, key, m),
                        None => not_ok.note(self.prevalence_weight(key), || {
                            self.not_ok_realisation(outputs, *slot, key)
                        }),
                    }
                }
                if requested == 0 {
                    not_evaluable = Some("the scope has no realisations".into());
                } else if failed + not_ok.count > 0 {
                    not_evaluable = Some(format!(
                        "{failed} failed and {} not-ok realisation(s) of {requested}",
                        not_ok.count
                    ));
                } else if self.vpop.is_some() && matches!(summary, Summary::Median) {
                    // Over a VPop the median is the weighted empirical distribution's inverse
                    // (`weighted_inverse_cdf`, named in the report), never the unweighted midpoint.
                    value = weighted_inverse_cdf(&values, &prevalence, 0.5);
                } else {
                    value = Some(summarise_weighted(*summary, &mut values, &weights));
                }
            }
            CStat::IndicatorRate { slot } => {
                // As for attainment: a failed, non-ok or unknown realisation is not holding.
                for key in &keys {
                    match self.slot_value(outputs, *slot, key) {
                        Some(v) => {
                            if v == 1.0 {
                                attained += self.relative_weight(key);
                            }
                        }
                        None => {
                            if !outputs[slot.group].failed.contains(key) {
                                not_ok.note(self.prevalence_weight(key), || {
                                    self.not_ok_realisation(outputs, *slot, key)
                                });
                            }
                        }
                    }
                }
                if requested == 0 {
                    not_evaluable = Some("the scope has no realisations".into());
                } else {
                    value = Some(attained / requested_weight);
                }
            }
            CStat::Count { slot, reduction } => {
                for key in &keys {
                    if outputs[slot.group].failed.contains(key) {
                        continue;
                    }
                    match self.slot_value(outputs, *slot, key) {
                        Some(m) => push(&mut values, key, m),
                        None => not_ok.note(self.prevalence_weight(key), || {
                            self.not_ok_realisation(outputs, *slot, key)
                        }),
                    }
                }
                if requested == 0 {
                    not_evaluable = Some("the scope has no realisations".into());
                } else if failed + not_ok.count > 0 {
                    not_evaluable = Some(format!(
                        "{failed} failed and {} not-ok realisation(s) of {requested}",
                        not_ok.count
                    ));
                } else {
                    // A stable sort by value: the values in the order the unweighted reduction
                    // sorts them, each with its own weight.
                    let mut order: Vec<usize> = (0..values.len()).collect();
                    order.sort_by(|a, b| values[*a].total_cmp(&values[*b]));
                    let sorted: Vec<f64> = order.iter().map(|i| values[*i]).collect();
                    let sorted_weights: Vec<f64> = order.iter().map(|i| weights[*i]).collect();
                    let total: f64 = sorted_weights.iter().sum();
                    value = match reduction {
                        CountReduction::Mean => Some(
                            sorted
                                .iter()
                                .zip(&sorted_weights)
                                .map(|(v, w)| w * v)
                                .sum::<f64>()
                                / total,
                        ),
                        CountReduction::ZeroFraction => {
                            let mut zero = 0.0_f64;
                            for (v, w) in sorted.iter().zip(&sorted_weights) {
                                if *v == 0.0 {
                                    zero += w;
                                }
                            }
                            Some(zero / total)
                        }
                        CountReduction::Quantile(p) if self.vpop.is_some() => {
                            weighted_inverse_cdf(&values, &prevalence, *p)
                        }
                        CountReduction::Quantile(p) => {
                            let position = p * (sorted.len() - 1) as f64;
                            let (lo, hi) = (position.floor() as usize, position.ceil() as usize);
                            Some(sorted[lo] + (position - lo as f64) * (sorted[hi] - sorted[lo]))
                        }
                    };
                }
            }
            CStat::EventProbability { slot, time } => {
                let mut undecided = 0usize;
                for key in &keys {
                    if outputs[slot.group].failed.contains(key) {
                        continue;
                    }
                    match self.event_at(outputs, *slot, key) {
                        Some(observation) => match event_by(&observation, *time) {
                            Some(true) => {
                                attained += self.relative_weight(key);
                                push(&mut values, key, 1.0);
                            }
                            Some(false) => push(&mut values, key, 0.0),
                            None => undecided += 1,
                        },
                        None => not_ok.note(self.prevalence_weight(key), || {
                            self.not_ok_realisation(outputs, *slot, key)
                        }),
                    }
                }
                if requested == 0 {
                    not_evaluable = Some("the scope has no realisations".into());
                } else if failed + not_ok.count + undecided > 0 {
                    not_evaluable = Some(format!(
                        "{failed} failed, {} not-ok and {undecided} censored realisation(s) \
                         of {requested} do not decide whether the event happened by {time}",
                        not_ok.count
                    ));
                } else {
                    value = Some(attained / requested_weight);
                }
            }
            CStat::RestrictedMean { slot } => {
                let mut undecided = 0usize;
                for key in &keys {
                    if outputs[slot.group].failed.contains(key) {
                        continue;
                    }
                    match self.event_at(outputs, *slot, key) {
                        Some(observation) => match restricted_time(&observation) {
                            Some(v) => push(&mut values, key, v),
                            None => undecided += 1,
                        },
                        None => not_ok.note(self.prevalence_weight(key), || {
                            self.not_ok_realisation(outputs, *slot, key)
                        }),
                    }
                }
                if requested == 0 {
                    not_evaluable = Some("the scope has no realisations".into());
                } else if failed + not_ok.count + undecided > 0 {
                    not_evaluable = Some(format!(
                        "{failed} failed, {} not-ok and {undecided} interval- or \
                         left-censored realisation(s) of {requested}: the restricted time is \
                         not determined",
                        not_ok.count
                    ));
                } else {
                    value = Some(
                        values.iter().zip(&weights).map(|(v, w)| w * v).sum::<f64>()
                            / weights.iter().sum::<f64>(),
                    );
                }
            }
        }
        let summarised = if matches!(
            criterion.stat,
            CStat::Attainment { .. } | CStat::IndicatorRate { .. }
        ) {
            requested
        } else {
            values.len()
        };
        let weighted = self.vpop.as_ref().map(|_| {
            let sum = |keys: &mut dyn Iterator<Item = &Key>| {
                let mut total = 0.0_f64;
                for key in keys {
                    total += self.prevalence_weight(key);
                }
                total
            };
            let requested_weight = sum(&mut keys.iter());
            WeightedDenominators {
                requested: requested_weight,
                failed: sum(&mut keys.iter().filter(|k| is_failed(k))),
                not_ok: not_ok.weight,
                summarised: if summarised == requested {
                    requested_weight
                } else {
                    let mut total = 0.0_f64;
                    for w in &prevalence {
                        total += w;
                    }
                    total
                },
            }
        });
        if let (Some(reason), true) = (&mut not_evaluable, failed > 0) {
            reason.push_str(&self.failed_patients_note(outputs, &slots, &keys));
        }
        RawCriterion {
            value,
            denominators: Denominators {
                requested,
                evaluated: requested - failed,
                failed,
                not_ok: not_ok.count,
                summarised,
                weights: weighted,
            },
            not_ok_realisations: not_ok.named,
            not_evaluable,
        }
    }

    /// Over a VPop, the failed virtual patients among `keys` by candidate index and the first
    /// one's reason (issue #452); empty with no VPop.
    fn failed_patients_note(
        &self,
        outputs: &[GroupOutput],
        slots: &[Slot],
        keys: &[Key],
    ) -> String {
        if self.vpop.is_none() {
            return String::new();
        }
        let mut patients: BTreeSet<usize> = BTreeSet::new();
        let mut first: Option<String> = None;
        for key in keys {
            for slot in slots {
                let group = &outputs[slot.group];
                if group.failed.contains(key) {
                    if let Some(candidate) = key.4 {
                        patients.insert(candidate);
                    }
                    if first.is_none() {
                        first = group.failure_reasons.get(key).cloned();
                    }
                }
            }
        }
        let listed: Vec<String> = patients
            .iter()
            .take(NOT_OK_REALISATIONS_NAMED)
            .map(|c| c.to_string())
            .collect();
        let mut note = format!(
            "; failed virtual patients by candidate index, each keeping its weight: {}",
            listed.join(", ")
        );
        if let Some(reason) = first {
            note.push_str(&format!(" (the first: {reason})"));
        }
        note
    }

    /// What the evaluation said of `key`'s metric in `slot`, which has no usable value
    /// (issue #420).
    fn not_ok_realisation(
        &self,
        outputs: &[GroupOutput],
        slot: Slot,
        key: &Key,
    ) -> NotOkRealisation {
        let (group, spec) = (
            &self.groups[slot.group],
            &self.groups[slot.group].specs[slot.index],
        );
        outputs[slot.group]
            .not_ok
            .get(key)
            .and_then(|metrics| metrics.get(&spec.id))
            .cloned()
            .unwrap_or_else(|| NotOkRealisation {
                world: None,
                subject: key.0.clone(),
                parameter_draw: key.1,
                variability_draw: key.2,
                noise_draw: key.3,
                virtual_patient: key.4,
                metric: metric_label(group, spec),
                status: None,
                estimated_error: None,
                tolerance: None,
                termination_reason: None,
                reason: None,
            })
    }

    /// Margin, feasibility and penalty of an (already aggregated) criterion value.
    pub fn finalize_criterion(&self, criterion: &CCriterion, raw: RawCriterion) -> CriterionResult {
        let RawCriterion {
            value,
            denominators,
            not_ok_realisations,
            not_evaluable,
        } = raw;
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
            denominators,
            not_ok_realisations,
            not_evaluable,
            by_world: Vec::new(),
            aggregation: None,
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
        let regimens = match self.regimens_for(&assignment) {
            Ok(regimens) => regimens,
            Err(error) => {
                candidate.failure = Some(format!("materialisation: {error}"));
                return candidate;
            }
        };
        let outputs = self.run_worlds(&population, &regimens);
        if let [Err(error)] = outputs.as_slice() {
            candidate.failure = Some(format!("metric evaluation: {error}"));
            return candidate;
        }
        candidate.criteria = self
            .criteria
            .iter()
            .map(|c| self.evaluate_criterion_worlds(c, &outputs))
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
            Combination::Pareto => {
                candidate.cost_vector = objectives.iter().map(|(_, c)| *c).collect();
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

fn build_worlds(
    plan: &ExecutableModelPlan,
    request: &DecisionRequest,
    inputs: &UncertaintyInputs,
) -> Result<(Vec<World>, Aggregation, BTreeMap<String, String>)> {
    use mantra_engine::derived_metrics::PopulationSpec;
    let robustness = &request.robustness;
    let unused_tail = robustness.tail_fraction.is_some()
        && request.parameter_treatment != ParameterTreatment::WorstCaseOverDraws;
    if unused_tail {
        return Err(invalid(
            "`robustness.tail_fraction` applies to `worst_case_over_draws` only",
        ));
    }
    match request.parameter_treatment {
        ParameterTreatment::ConditionalPointEstimate => {
            if inputs.draws.is_some() || !inputs.scenarios.is_empty() {
                return Err(invalid(
                    "parameter draws or scenarios were supplied, but `parameter_treatment` is \
`conditional_point_estimate`: they would be ignored",
                ));
            }
            if matches!(
                request.population,
                PopulationSpec::ParameterUncertainty { .. }
            ) {
                return Err(unsupported(
                    "population `parameter_uncertainty` needs parameter draws: choose \
`expected_over_parameter_draws` or `worst_case_over_draws` and supply a parameter-uncertainty report",
                ));
            }
            if robustness.reoptimize_per_world {
                return Err(invalid(
                    "`reoptimize_per_world` needs an epistemic treatment with more than one world",
                ));
            }
            Ok((
                vec![World {
                    id: "point_estimate".into(),
                    weight: 1.0,
                    plan: Ok(plan.clone()),
                }],
                Aggregation::WeightedMean,
                BTreeMap::new(),
            ))
        }
        ParameterTreatment::ExpectedOverParameterDraws | ParameterTreatment::WorstCaseOverDraws => {
            if !inputs.scenarios.is_empty() {
                return Err(invalid("scenario models apply to `scenario_set` only"));
            }
            let draws = inputs.draws.as_ref().ok_or_else(|| {
                invalid(
                    "an expected/worst-case treatment needs outer parameter draws (the replicate \
models of issue #24): supply a parameter-uncertainty report",
                )
            })?;
            if draws.draws.is_empty() {
                return Err(invalid("the parameter-draw set is empty"));
            }
            let n = draws.draws.len();
            let worlds = draws
                .draws
                .iter()
                .map(|draw| World {
                    id: format!("draw_{}", draw.source_draw),
                    weight: 1.0 / n as f64,
                    plan: draw.model.clone(),
                })
                .collect();
            let aggregation = match request.parameter_treatment {
                ParameterTreatment::ExpectedOverParameterDraws => Aggregation::WeightedMean,
                _ => match robustness.tail_fraction {
                    None => Aggregation::Worst,
                    Some(f) if f > 0.0 && f <= 1.0 => Aggregation::Cvar(f),
                    Some(f) => {
                        return Err(invalid(format!("`tail_fraction` {f} must lie in (0, 1]")))
                    }
                },
            };
            Ok((worlds, aggregation, draws.source.clone()))
        }
        ParameterTreatment::ScenarioSet => {
            if inputs.draws.is_some() {
                return Err(invalid("parameter draws apply to the draw treatments only"));
            }
            if robustness.scenarios.is_empty() || inputs.scenarios.is_empty() {
                return Err(invalid(
                    "`scenario_set` needs declared `robustness.scenarios` weights and the \
matching scenario models",
                ));
            }
            let mut worlds = Vec::new();
            let mut total = 0.0;
            for declared in &robustness.scenarios {
                if !(declared.weight.is_finite() && declared.weight > 0.0) {
                    return Err(invalid(format!(
                        "scenario `{}`: weight must be positive and finite",
                        declared.id
                    )));
                }
                let (_, scenario_plan) = inputs
                    .scenarios
                    .iter()
                    .find(|(id, _)| *id == declared.id)
                    .ok_or_else(|| {
                        invalid(format!("scenario `{}` has no supplied model", declared.id))
                    })?;
                total += declared.weight;
                worlds.push(World {
                    id: declared.id.clone(),
                    weight: declared.weight,
                    plan: Ok(scenario_plan.clone()),
                });
            }
            if let Some((id, _)) = inputs
                .scenarios
                .iter()
                .find(|(id, _)| !robustness.scenarios.iter().any(|s| s.id == *id))
            {
                return Err(invalid(format!(
                    "scenario model `{id}` has no declared weight in `robustness.scenarios`"
                )));
            }
            for world in &mut worlds {
                world.weight /= total;
            }
            let aggregation = match robustness.scenario_rule {
                ScenarioRule::WeightedMean => Aggregation::WeightedMean,
                ScenarioRule::Minimax => Aggregation::Worst,
            };
            Ok((worlds, aggregation, BTreeMap::new()))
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
        Combination::Pareto => {
            if objectives.len() < 2 {
                return Err(invalid(
                    "`pareto` needs at least two objectives: one objective has a single best \
candidate, not a front",
                ));
            }
            if request
                .criteria
                .iter()
                .any(|c| c.role == Role::SoftConstraint)
            {
                return Err(unsupported(
                    "`pareto` does not combine with soft constraints: their penalty would have to \
be allocated to some objective by an undeclared rule; declare a hard constraint instead",
                ));
            }
            if objectives.iter().any(|o| {
                o.direction.is_none() && !matches!(o.statistic, Statistic::TargetLoss { .. })
            }) {
                return Err(invalid(
                    "every `pareto` objective needs an explicit direction",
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
            math::ln(metric / target)
        }
    };
    e.is_finite().then_some(e)
}

/// The population reduction of per-realisation errors under per-realisation weights,
/// `sum w loss(e) / sum w` (issue #452): the loss of each realisation, weighted, never the loss of
/// a weighted mean. With every weight one each sum is the unweighted one to the bit (`1.0 * x` is
/// `x`, and a sum of ones is a count).
pub(crate) fn reduce_errors_weighted(
    reduction: ErrorReduction,
    errors: &[f64],
    weights: &[f64],
) -> f64 {
    let n: f64 = weights.iter().sum();
    match reduction {
        ErrorReduction::Rmse => (errors
            .iter()
            .zip(weights)
            .map(|(e, w)| w * (e * e))
            .sum::<f64>()
            / n)
            .sqrt(),
        ErrorReduction::MeanSquaredError => {
            errors
                .iter()
                .zip(weights)
                .map(|(e, w)| w * (e * e))
                .sum::<f64>()
                / n
        }
        ErrorReduction::MeanAbsoluteError => {
            errors
                .iter()
                .zip(weights)
                .map(|(e, w)| w * e.abs())
                .sum::<f64>()
                / n
        }
    }
}

/// [`summarise`] with a weighted mean (issue #452); the extremes and the unweighted median are
/// unchanged. With every weight one it is [`summarise`] to the bit.
fn summarise_weighted(summary: Summary, values: &mut [f64], weights: &[f64]) -> f64 {
    match summary {
        Summary::Mean => {
            values.iter().zip(weights).map(|(v, w)| w * v).sum::<f64>()
                / weights.iter().sum::<f64>()
        }
        other => summarise(other, values),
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
/// Non-dominated candidate indices (ordered by the first objective) and, for every dominated one,
/// how many candidates dominate it plus one dominator. `a` dominates `b` when it is no worse on
/// every objective and strictly better on one; exact ties both stay on the front.
pub(crate) fn pareto_front(
    feasible: &[&CandidateResult],
) -> (Vec<usize>, Vec<crate::report::DominatedCandidate>) {
    let dominates = |a: &CandidateResult, b: &CandidateResult| {
        a.cost_vector
            .iter()
            .zip(&b.cost_vector)
            .all(|(x, y)| x <= y)
            && a.cost_vector.iter().zip(&b.cost_vector).any(|(x, y)| x < y)
    };
    let mut front = Vec::new();
    let mut dominated = Vec::new();
    for candidate in feasible {
        let dominators: Vec<usize> = feasible
            .iter()
            .filter(|other| dominates(other, candidate))
            .map(|other| other.index)
            .collect();
        match dominators.first() {
            None => front.push(candidate.index),
            Some(example) => dominated.push(crate::report::DominatedCandidate {
                candidate: candidate.index,
                dominated_by: dominators.len(),
                example_dominator: *example,
            }),
        }
    }
    front.sort_by(|a, b| {
        let key = |i: usize| {
            feasible
                .iter()
                .find(|c| c.index == i)
                .and_then(|c| c.cost_vector.first().copied())
                .unwrap_or(f64::INFINITY)
        };
        key(*a).total_cmp(&key(*b)).then(a.cmp(b))
    });
    (front, dominated)
}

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
        Combination::Pareto => {
            "the non-dominated set of the feasible candidates over the declared objectives \
(direction folded in); no scalar weight, no single winner"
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
        front: Vec::new(),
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
    if matches!(ctx.request.combination, Combination::Pareto) {
        selection.status = SelectionStatus::ParetoFront;
        selection.front = pareto_front(&feasible).0;
        return selection;
    }
    let best: &CandidateResult = match ctx.request.combination {
        Combination::Pareto => unreachable!("returned above"),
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

/// Whether an observation's event happened by `time` since origin, `None` when its censoring
/// leaves that undecided.
pub(crate) fn event_by(observation: &EventTimeObservation, time: f64) -> Option<bool> {
    match *observation {
        EventTimeObservation::ExactEvent { time: t }
        | EventTimeObservation::DetectedAtVisit { time: t }
        | EventTimeObservation::Interpolated { time: t } => Some(t <= time),
        EventTimeObservation::AlreadyMetAtStart => Some(true),
        EventTimeObservation::IntervalCensored { lower, upper } => {
            if upper <= time {
                Some(true)
            } else if lower >= time {
                Some(false)
            } else {
                None
            }
        }
        EventTimeObservation::RightCensored { time: c } => (c >= time).then_some(false),
        EventTimeObservation::LeftCensored { upper } => (upper <= time).then_some(true),
    }
}

/// `min(T, censoring time)` of an observation, `None` when censoring leaves it undetermined.
pub(crate) fn restricted_time(observation: &EventTimeObservation) -> Option<f64> {
    match *observation {
        EventTimeObservation::ExactEvent { time }
        | EventTimeObservation::DetectedAtVisit { time }
        | EventTimeObservation::Interpolated { time }
        | EventTimeObservation::RightCensored { time } => Some(time),
        EventTimeObservation::AlreadyMetAtStart => Some(0.0),
        EventTimeObservation::IntervalCensored { .. }
        | EventTimeObservation::LeftCensored { .. } => None,
    }
}

#[cfg(test)]
mod event_time_reductions {
    use super::{event_by, restricted_time};
    use mantra_engine::derived_metrics::EventTimeObservation as O;

    #[test]
    fn an_event_is_decided_by_a_time_only_where_its_censoring_decides_it() {
        // Located events (exact, at a visit or imputed) happened by `time` iff they are at or
        // before it; a prevalent one always has.
        for observed in [
            O::ExactEvent { time: 3.0 },
            O::DetectedAtVisit { time: 3.0 },
            O::Interpolated { time: 3.0 },
        ] {
            assert_eq!(event_by(&observed, 3.0), Some(true), "{observed:?}");
            assert_eq!(event_by(&observed, 2.9), Some(false), "{observed:?}");
        }
        assert_eq!(event_by(&O::AlreadyMetAtStart, 0.0), Some(true));
        // `(lower, upper]` decides only outside the interval.
        let interval = O::IntervalCensored {
            lower: 2.0,
            upper: 4.0,
        };
        assert_eq!(event_by(&interval, 4.0), Some(true));
        assert_eq!(event_by(&interval, 2.0), Some(false));
        assert_eq!(event_by(&interval, 3.0), None);
        // Right-censored at 5: no event by 5 or earlier, unknown after.
        let right = O::RightCensored { time: 5.0 };
        assert_eq!(event_by(&right, 5.0), Some(false));
        assert_eq!(event_by(&right, 5.1), None);
        // Left-censored by 2: an event by 2 or later, unknown before.
        let left = O::LeftCensored { upper: 2.0 };
        assert_eq!(event_by(&left, 2.0), Some(true));
        assert_eq!(event_by(&left, 1.0), None);
    }

    #[test]
    fn a_restricted_time_is_the_event_or_censoring_time_and_undetermined_inside_an_interval() {
        assert_eq!(restricted_time(&O::ExactEvent { time: 1.5 }), Some(1.5));
        assert_eq!(
            restricted_time(&O::DetectedAtVisit { time: 2.0 }),
            Some(2.0)
        );
        assert_eq!(restricted_time(&O::Interpolated { time: 2.5 }), Some(2.5));
        assert_eq!(
            restricted_time(&O::RightCensored { time: 12.0 }),
            Some(12.0)
        );
        assert_eq!(restricted_time(&O::AlreadyMetAtStart), Some(0.0));
        assert_eq!(
            restricted_time(&O::IntervalCensored {
                lower: 1.0,
                upper: 2.0
            }),
            None
        );
        assert_eq!(restricted_time(&O::LeftCensored { upper: 2.0 }), None);
    }
}
