//! Occasion schedules for occasion-level random effects (issue #52).
//!
//! An occasion-level block's rule is resolved against a subject's *compiled* record order
//! `(time, order, source_row)` — before dose lowering, because lag moves a dose's action and
//! lowering synthesizes infusion stops that are not source records. The trigger record and every
//! record ordered after it belong to the new occasion; a record at the same timestamp but ordered
//! before the trigger stays in the previous occasion.
//!
//! The schedule also classifies every occasion group structurally, from the timeline alone and
//! without fitting: a group with no included observation at or after its first record cannot
//! influence any likelihood term, which is the exact precondition for marginalizing its effects
//! analytically rather than estimating them.

use mantra_data::{
    series_event_counts, DeclaredValueType, DoseAdministration, EventDeclarations, EventKind,
    EventRecord, SegmentedPopulation, SeriesValue, SubjectEvents,
};
use mantra_model::{
    ExecutableModelPlan, OccasionKey, OccasionMissingValue, OccasionRule, OccasionSharing,
    OccasionTrigger, PreBoundaryPolicy, RandomEffectBlock, RandomEffectLevel, ScientificModel,
};
use mantra_types::{MantraError, Result, SubjectId};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const OCCASION_SCHEDULE_SCHEMA: &str = "mantra.occasion-schedule/v1alpha1";

/// Label of the group formed by records before a subject's first boundary under
/// `before_first_boundary: own_occasion`.
pub const BEFORE_FIRST_BOUNDARY_LABEL: &str = "<before_first_boundary>";

/// What the timeline alone says about whether a group's effects can reach the likelihood.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum OccasionInformativeness {
    /// No included (observed or censored) observation is ordered at or after the group's first
    /// record, so its effects cannot affect any likelihood term.
    StructurallyNonInformative,
    /// The group contains no included observation, but later observations exist; its effects
    /// can reach the likelihood only through carried-over state or doses.
    CarryOverOnly,
    /// The group contains at least one included observation.
    DirectlyObserved,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Occasion {
    /// Zero-based occasion ordinal within the subject.
    pub ordinal: usize,
    /// The group whose effects this occasion uses.
    pub group: usize,
    pub label: String,
    /// Source row of the trigger record; `None` for the pre-boundary occasion.
    pub trigger_source_row: Option<usize>,
    pub start_time: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct OccasionGroup {
    pub index: usize,
    /// The pooling key, for pooled groups.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub key: Option<String>,
    pub label: String,
    pub occasions: Vec<usize>,
    pub record_count: usize,
    pub dose_count: usize,
    /// Observed or censored records (missing and excluded records contribute no likelihood).
    pub included_observation_count: usize,
    pub informativeness: OccasionInformativeness,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SubjectOccasionSchedule {
    pub subject: SubjectId,
    pub occasions: Vec<Occasion>,
    pub groups: Vec<OccasionGroup>,
    /// The group of each compiled record, parallel to the subject's compiled events.
    pub record_group: Vec<usize>,
    /// The occasion of each compiled record, parallel to the subject's compiled events.
    pub record_occasion: Vec<usize>,
    /// Series events of series the rule does not read, retained and counted.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub unconsumed_series: BTreeMap<String, usize>,
}

impl SubjectOccasionSchedule {
    /// The number of occasion groups, i.e. the number of occasion effect vectors the subject draws.
    pub fn group_count(&self) -> usize {
        self.groups.len()
    }
}

/// Each group's record, dose and included-observation counts and its informativeness, from the
/// group of each record (`record_group`, parallel to the subject's compiled events). Shared by a
/// rule's schedule and a segmentation's ([`SubjectOccasionSchedule::from_cuts`], issue #293).
fn classify_groups(subject: &SubjectEvents, record_group: &[usize], groups: &mut [OccasionGroup]) {
    // The record states that actually contribute a likelihood term, and so make an occasion
    // directly observed: observed, censored and aggregate (issue #206). Missing and excluded
    // records are carried but never scored.
    let included = |event: &EventKind| {
        matches!(
            event,
            EventKind::Observation { .. }
                | EventKind::CensoredObservation { .. }
                | EventKind::AggregateObservation { .. }
        )
    };
    let last_included = subject
        .events
        .iter()
        .rposition(|record| included(&record.event));
    for (index, record) in subject.events.iter().enumerate() {
        let group = &mut groups[record_group[index]];
        group.record_count += 1;
        if matches!(record.event, EventKind::Dose { .. }) {
            group.dose_count += 1;
        }
        if included(&record.event) {
            group.included_observation_count += 1;
        }
    }
    for group in groups.iter_mut() {
        let first_record = record_group.iter().position(|g| *g == group.index);
        group.informativeness = if group.included_observation_count > 0 {
            OccasionInformativeness::DirectlyObserved
        } else if first_record
            .zip(last_included)
            .is_some_and(|(first, last)| last >= first)
        {
            OccasionInformativeness::CarryOverOnly
        } else {
            OccasionInformativeness::StructurallyNonInformative
        };
    }
}

/// The label of a segment of an inferred occasion process (issue #293).
fn segment_label(segment: usize) -> String {
    format!("segment {segment}")
}

impl SubjectOccasionSchedule {
    /// The schedule of one segmentation of an inferred occasion process (issue #293,
    /// `docs/segmented-iov.md` section 5): each cut is the index, in the subject's compiled events,
    /// of the first record of a new segment, so the cut record and every later one belong to the
    /// incoming segment. Cuts are strictly increasing and in `1..n`; no cut gives the one-segment
    /// schedule. Every segment is its own group (no pooling), and every series is unconsumed: a
    /// candidate cut is not a series change.
    pub fn from_cuts(subject: &SubjectEvents, cuts: &[usize]) -> Result<Self> {
        let n = subject.events.len();
        if n == 0 {
            return Err(MantraError::Validation(format!(
                "subject {} has no records to segment",
                subject.subject.0
            )));
        }
        for (position, &cut) in cuts.iter().enumerate() {
            if cut == 0 || cut >= n {
                return Err(MantraError::Validation(format!(
                    "subject {}: a cut at record {cut} leaves an empty segment (cuts lie in 1..{n})",
                    subject.subject.0
                )));
            }
            if position > 0 && cut <= cuts[position - 1] {
                return Err(MantraError::Validation(format!(
                    "subject {}: cuts must be strictly increasing, got {cuts:?}",
                    subject.subject.0
                )));
            }
        }
        let starts: Vec<usize> = std::iter::once(0).chain(cuts.iter().copied()).collect();
        let occasions: Vec<Occasion> = starts
            .iter()
            .enumerate()
            .map(|(segment, &start)| Occasion {
                ordinal: segment,
                group: segment,
                label: segment_label(segment),
                trigger_source_row: (segment > 0).then(|| subject.events[start].source_row),
                start_time: subject.events[start].time,
            })
            .collect();
        let mut groups: Vec<OccasionGroup> = (0..starts.len())
            .map(|segment| OccasionGroup {
                index: segment,
                key: None,
                label: segment_label(segment),
                occasions: vec![segment],
                record_count: 0,
                dose_count: 0,
                included_observation_count: 0,
                informativeness: OccasionInformativeness::StructurallyNonInformative,
            })
            .collect();
        let record_occasion: Vec<usize> = (0..n)
            .map(|index| {
                starts
                    .iter()
                    .rposition(|&start| start <= index)
                    .unwrap_or(0)
            })
            .collect();
        let record_group = record_occasion.clone();
        classify_groups(subject, &record_group, &mut groups);
        Ok(Self {
            subject: subject.subject.clone(),
            occasions,
            groups,
            record_group,
            record_occasion,
            unconsumed_series: series_event_counts(subject),
        })
    }
}

/// A subject's total latent-vector width `p + q + r*K_i` (issue #52 Stage 2): `p` fixed-effect
/// coordinates, `q` subject-level (eta) coordinates, `r` occasion-level (kappa) coordinates per
/// group, `K_i` groups. Pass `fixed_dim = 0` for the eta/kappa-only latent vector `[eta; kappa]`
/// (the shape the inner conditional-mode search over `evaluate_subject_occasion_aware_inner`
/// actually optimizes); the joint NLL/ODE carrier instead passes the real `fixed_dim`.
pub fn subject_latent_width(
    schedule: &SubjectOccasionSchedule,
    fixed_dim: usize,
    eta_dim: usize,
    kappa_dim: usize,
) -> usize {
    fixed_dim + eta_dim + kappa_dim * schedule.group_count()
}

/// The local-to-global slot map for one occasion group's segment (issue #52 Stage 2): a segment
/// is evaluated at local width `fixed_dim + eta_dim + kappa_dim` (`[fixed; eta; kappa_local]`,
/// kappa always trailing like eta), and every prediction's dual is then
/// `.embed(&slot_map, subject_latent_width(...), theta_count)`-ed into the subject's shared
/// global latent width before accumulation. `fixed`/`eta` coordinates map identically (every
/// segment of a subject shares the same fixed/eta slots); `group_index`'s kappa slots land at
/// `fixed_dim + eta_dim + group_index*kappa_dim .. + kappa_dim`, disjoint from every other
/// group's — so a segment's contribution is exactly zero everywhere outside its own group's
/// kappa block and the shared fixed/eta block, which is what makes cross-group accumulation a
/// plain sum with no extra bookkeeping at the call site.
pub fn kappa_slot_map(
    group_index: usize,
    fixed_dim: usize,
    eta_dim: usize,
    kappa_dim: usize,
) -> Vec<usize> {
    let mut slots: Vec<usize> = (0..fixed_dim + eta_dim).collect();
    let kappa_offset = fixed_dim + eta_dim + group_index * kappa_dim;
    slots.extend(kappa_offset..kappa_offset + kappa_dim);
    slots
}

/// As [`subject_latent_width`], with a period-level block's own tier appended after the *entire*
/// kappa block (issue #81 Stage 2a phase 3b): `p + q + r*K + s*M`, where `M =
/// period_schedule.group_count()` is the subject's total *global* period-group count (summed, not
/// multiplied, across occasion instances — `SubjectPeriodSchedule::group_count()`'s own contract).
/// Appending after the whole kappa block rather than interleaving per occasion group keeps every
/// existing [`kappa_slot_map`] index untouched: this is a strictly additive extension of the
/// occasion-only layout, not a re-layout.
pub fn subject_period_latent_width(
    occasion_schedule: &SubjectOccasionSchedule,
    period_schedule: &SubjectPeriodSchedule,
    fixed_dim: usize,
    eta_dim: usize,
    kappa_dim: usize,
    period_dim: usize,
) -> usize {
    subject_latent_width(occasion_schedule, fixed_dim, eta_dim, kappa_dim)
        + period_dim * period_schedule.group_count()
}

/// The local-to-global slot map for one occasion group's kappa *and* one period group's own kappa
/// together (issue #81 Stage 2a phase 3b): a segment is evaluated at local width `fixed_dim +
/// eta_dim + kappa_dim + period_dim` (`[fixed; eta; kappa_local; period_local]`, period trailing
/// kappa like kappa trails eta — the same local-coordinate order
/// `seed_eta_second_order`/`seed_joint_second_order` already build), then `.embed(&slot_map,
/// subject_period_latent_width(...), theta_count)`-ed into the subject's shared, period-extended
/// global width. `occasion_group_index`'s kappa slots land exactly where [`kappa_slot_map`] already
/// puts them; `period_group_index` is the subject-*global* period-group index (already resolved by
/// [`SubjectPeriodSchedule::record_period_group`] / `build_subject_period_schedule`, not a
/// per-occasion-instance-local one) and lands after the *entire* kappa block, at
/// `fixed_dim + eta_dim + kappa_dim*kappa_groups + period_group_index*period_dim`.
pub fn period_slot_map(
    occasion_group_index: usize,
    period_group_index: usize,
    fixed_dim: usize,
    eta_dim: usize,
    kappa_dim: usize,
    kappa_groups: usize,
    period_dim: usize,
) -> Vec<usize> {
    let mut slots = kappa_slot_map(occasion_group_index, fixed_dim, eta_dim, kappa_dim);
    let period_offset =
        fixed_dim + eta_dim + kappa_dim * kappa_groups + period_group_index * period_dim;
    slots.extend(period_offset..period_offset + period_dim);
    slots
}

/// As [`period_slot_map`], with a subject's resolved group vector appended after the *entire*
/// period-extended latent window (issue #81 axis 1 item C: group + occasion/period combination):
/// a segment is evaluated at local width `fixed_dim + eta_dim + kappa_dim + period_dim +
/// group_dim` (`[fixed; eta; kappa_local; period_local; group]`, group always trailing — the same
/// local-coordinate order `seed_eta_second_order`/`seed_joint_second_order` already build with
/// `group` as their last optional block). A group draw is constant across the whole subject
/// (never switches, unlike kappa/period), so it needs no per-(occasion,period)-instance embedding
/// step: every segment's slot map places it at the identical global slots,
/// `fixed_dim + eta_dim + kappa_dim*kappa_groups + period_dim*period_groups .. + group_dim`.
/// `group_dim = 0` degenerates to exactly [`period_slot_map`]'s own output (empty `extend`), which
/// is how every pre-item-C caller stays unaffected.
#[allow(clippy::too_many_arguments)]
pub fn period_slot_map_with_group(
    occasion_group_index: usize,
    period_group_index: usize,
    fixed_dim: usize,
    eta_dim: usize,
    kappa_dim: usize,
    kappa_groups: usize,
    period_dim: usize,
    period_groups: usize,
    group_dim: usize,
) -> Vec<usize> {
    let mut slots = period_slot_map(
        occasion_group_index,
        period_group_index,
        fixed_dim,
        eta_dim,
        kappa_dim,
        kappa_groups,
        period_dim,
    );
    let group_offset = fixed_dim + eta_dim + kappa_dim * kappa_groups + period_dim * period_groups;
    slots.extend(group_offset..group_offset + group_dim);
    slots
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DesignWarning {
    pub code: String,
    pub message: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct OccasionScheduleSummary {
    pub subjects: usize,
    pub total_groups: usize,
    pub total_occasions: usize,
    /// Number of subjects by group count K.
    pub subjects_by_group_count: BTreeMap<usize, usize>,
    pub groups_by_informativeness: BTreeMap<OccasionInformativeness, usize>,
}

/// The `mantra inspect-occasions` report: the resolved schedule for every subject plus
/// design-level warnings. It describes the data-and-rule structure only; it makes no claim about
/// estimability beyond what the timeline structurally implies.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct OccasionScheduleReport {
    pub schema_version: String,
    pub model_id: String,
    pub block_id: String,
    pub effects: Vec<String>,
    pub rule: OccasionRule,
    pub summary: OccasionScheduleSummary,
    pub warnings: Vec<DesignWarning>,
    pub subjects: Vec<SubjectOccasionSchedule>,
}

fn occasion_rule(block: &RandomEffectBlock) -> Result<&OccasionRule> {
    match &block.level {
        RandomEffectLevel::Occasion(rule) => Ok(rule),
        // Issue #293: an inferred block's candidate and posterior schedules are the segmented
        // analysis's (`mantra inspect-segmentation`), never a rule's.
        RandomEffectLevel::InferredOccasion(_) => Err(MantraError::Unsupported(
            "inspect-occasions reads an observed occasion rule; this model's occasion boundaries \
             are inferred (an inferred_occasion block, issue #293): its candidate and posterior \
             schedules are `mantra inspect-segmentation`'s"
                .into(),
        )),
        RandomEffectLevel::Subject
        | RandomEffectLevel::Period(_)
        | RandomEffectLevel::Group { .. } => {
            unreachable!("occasion_block returns occasion-level blocks")
        }
    }
}

/// The series or dose tag a rule reads a value from, if any.
fn read_series(rule: &OccasionRule) -> Option<&str> {
    match (&rule.trigger, &rule.sharing) {
        (OccasionTrigger::SeriesChange { series }, _) => Some(series),
        (
            _,
            OccasionSharing::PooledByKey {
                key: OccasionKey::SeriesValue { series },
            },
        ) => Some(series),
        _ => None,
    }
}

fn read_tag(rule: &OccasionRule) -> Option<&str> {
    match &rule.trigger {
        OccasionTrigger::Dose {
            tag_change: Some(tag),
            ..
        } => Some(tag),
        _ => None,
    }
}

/// Checks a rule against the event declarations it will read (existence, value types, and the
/// explicit missing-value policy).
pub fn validate_rule_against_declarations(
    rule: &OccasionRule,
    declarations: &EventDeclarations,
) -> Result<()> {
    let trigger_series = match &rule.trigger {
        OccasionTrigger::SeriesOccurrence { series } | OccasionTrigger::SeriesChange { series } => {
            Some(series.as_str())
        }
        OccasionTrigger::Dose { .. } => None,
    };
    if let Some(series) = trigger_series {
        let declaration = declarations.series(series).ok_or_else(|| {
            MantraError::Validation(format!(
                "occasion rule reads series '{series}', which the event document does not declare"
            ))
        })?;
        let value_read = matches!(rule.trigger, OccasionTrigger::SeriesChange { .. })
            || matches!(rule.sharing, OccasionSharing::PooledByKey { .. });
        match &declaration.value {
            DeclaredValueType::Marker if value_read => {
                return Err(MantraError::Validation(format!(
                    "occasion rule reads the value of marker series '{series}', which carries none"
                )));
            }
            DeclaredValueType::Numeric { .. }
                if matches!(rule.sharing, OccasionSharing::PooledByKey { .. }) =>
            {
                return Err(MantraError::Validation(format!(
                    "occasion rule pools by numeric series '{series}'; numeric equality is not an occasion key"
                )));
            }
            _ => {}
        }
    }
    if let Some(tag) = read_tag(rule) {
        if declarations.dose_tag(tag).is_none() {
            return Err(MantraError::Validation(format!(
                "occasion rule reads dose tag '{tag}', which the event document does not declare"
            )));
        }
    }
    let missing_capable = read_series(rule)
        .and_then(|series| declarations.series(series))
        .is_some_and(|declaration| declaration.missingness.allows_missing())
        || read_tag(rule)
            .and_then(|tag| declarations.dose_tag(tag))
            .is_some_and(|declaration| declaration.missingness.allows_missing());
    if missing_capable && rule.missing_value.is_none() {
        return Err(MantraError::Validation(
            "occasion rule reads a series or dose tag whose declaration admits missing states, so it must declare missing_value".into(),
        ));
    }
    Ok(())
}

fn series_key(
    value: &Option<SeriesValue>,
    missing: &Option<String>,
    rule: &OccasionRule,
    source_row: usize,
) -> Result<String> {
    match (value, missing) {
        (Some(SeriesValue::Level(level)), None) => Ok(format!("level:{level}")),
        // Exact bit equality: a numeric change trigger compares the declared value, never a
        // tolerance-rounded one.
        (Some(SeriesValue::Number(number)), None) => Ok(format!("number:{:016x}", number.to_bits())),
        (None, Some(state)) => match rule.missing_value {
            Some(OccasionMissingValue::AsLevel) => Ok(format!("missing:{state}")),
            _ => Err(MantraError::Validation(format!(
                "source row {source_row}: occasion rule reads a declared missing state '{state}' under missing_value: reject"
            ))),
        },
        _ => Ok("marker".into()),
    }
}

fn display_key(key: &str) -> String {
    key.strip_prefix("level:")
        .map(str::to_owned)
        .or_else(|| {
            key.strip_prefix("missing:")
                .map(|state| format!("missing({state})"))
        })
        .or_else(|| {
            key.strip_prefix("number:")
                .and_then(|bits| u64::from_str_radix(bits, 16).ok())
                .map(|bits| f64::from_bits(bits).to_string())
        })
        .unwrap_or_else(|| key.to_owned())
}

fn administration_key(administration: DoseAdministration) -> String {
    match administration {
        DoseAdministration::Iv => "administration:iv".into(),
        DoseAdministration::Extravascular => "administration:extravascular".into(),
    }
}

/// Where the occasion the record at `trigger` opens begins: at the record itself, or at the
/// steady-state reset right before it at its time. That reset is the history of the dose that
/// follows it, one row of a dataset, so its implied doses take that dose's occasion (issue #495).
fn opens_at(subject: &SubjectEvents, trigger: usize) -> usize {
    let events = &subject.events;
    let its_history = |before: &usize| {
        matches!(events[trigger].event, EventKind::Dose { .. })
            && events[*before].time == events[trigger].time
            && crate::steady_state::regimen_of(&events[*before]).is_some()
    };
    trigger
        .checked_sub(1)
        .filter(its_history)
        .unwrap_or(trigger)
}

/// Resolves one subject's occasion schedule.
pub fn build_subject_schedule(
    rule: &OccasionRule,
    subject: &SubjectEvents,
) -> Result<SubjectOccasionSchedule> {
    crate::initial_state::refuse_equilibrated_start(subject, "an occasion schedule")?;
    // Pass 1: triggers and their keys, in compiled order.
    let mut triggers: Vec<(usize, Option<String>)> = Vec::new();
    let mut in_force: Option<String> = None;
    let mut dose_ordinal = 0usize;
    let mut previous_dose_key: Option<String> = None;
    for (index, record) in subject.events.iter().enumerate() {
        match (&rule.trigger, &record.event) {
            (
                OccasionTrigger::SeriesOccurrence { series },
                EventKind::SeriesEvent {
                    series: record_series,
                    value,
                    missing,
                },
            ) if record_series == series => {
                let key = match rule.sharing {
                    OccasionSharing::PooledByKey { .. } => {
                        Some(series_key(value, missing, rule, record.source_row)?)
                    }
                    OccasionSharing::Independent => None,
                };
                triggers.push((index, key));
            }
            (
                OccasionTrigger::SeriesChange { series },
                EventKind::SeriesEvent {
                    series: record_series,
                    value,
                    missing,
                },
            ) if record_series == series => {
                let key = series_key(value, missing, rule, record.source_row)?;
                if in_force.as_ref() != Some(&key) {
                    in_force = Some(key.clone());
                    triggers.push((index, Some(key)));
                }
            }
            (
                OccasionTrigger::Dose {
                    every_nth,
                    administration_change,
                    tag_change,
                },
                EventKind::Dose {
                    administration,
                    tags,
                    ..
                },
            ) => {
                let ordinal = dose_ordinal;
                dose_ordinal += 1;
                if let Some(n) = every_nth {
                    if ordinal.is_multiple_of(*n as usize) {
                        triggers.push((index, None));
                    }
                } else if *administration_change {
                    let key = administration_key(*administration);
                    if previous_dose_key.as_ref() != Some(&key) {
                        previous_dose_key = Some(key.clone());
                        triggers.push((index, Some(key)));
                    }
                } else if let Some(tag) = tag_change {
                    let value = tags.get(tag).ok_or_else(|| {
                        MantraError::Validation(format!(
                            "source row {}: dose lacks tag '{tag}' read by the occasion rule",
                            record.source_row
                        ))
                    })?;
                    let key = match value {
                        mantra_data::DoseTagValue::Missing { missing } => {
                            series_key(&None, &Some(missing.clone()), rule, record.source_row)?
                        }
                        level => level.key(),
                    };
                    if previous_dose_key.as_ref() != Some(&key) {
                        previous_dose_key = Some(key.clone());
                        triggers.push((index, Some(key)));
                    }
                } else {
                    triggers.push((index, None));
                }
            }
            _ => {}
        }
    }

    // Pass 2: occasions, including the explicit pre-boundary policy. Only doses and observations
    // need an occasion: a series event or a time-invariant covariate value before the first
    // boundary carries no state action or likelihood term, so it joins the first occasion without
    // invoking the policy (a covariate value was once counted, which refused a `reject` model whose
    // covariate records were ordered before the first dose; found under issue #300).
    let opens: Vec<usize> = triggers
        .iter()
        .map(|(index, _)| opens_at(subject, *index))
        .collect();
    let first_trigger = opens.first().copied();
    // A state start (issue #303) is neither: it says where the state begins. Nor is an output
    // trace's probe (issue #327): it reads the state where it stands and is never a record, so a
    // probe before the first dose joins the first occasion instead of opening one of its own (it
    // once gave the trace one more occasion group than the evaluation it read its modes from).
    let needs_occasion = |record: &mantra_data::EventRecord| {
        !matches!(
            record.event,
            EventKind::SeriesEvent { .. }
                | EventKind::CovariateValue { .. }
                | EventKind::StateStart { .. }
                | EventKind::AnalysisProbe { .. }
        )
    };
    let pre_boundary_rows: Vec<usize> = subject
        .events
        .iter()
        .take(first_trigger.unwrap_or(subject.events.len()))
        .filter(|record| needs_occasion(record))
        .map(|record| record.source_row)
        .collect();
    let has_pre_boundary_records = !pre_boundary_rows.is_empty();
    if first_trigger.is_none() && !has_pre_boundary_records && !subject.events.is_empty() {
        return Err(MantraError::Validation(format!(
            "subject {} has only series events, so no occasion can be formed",
            subject.subject.0
        )));
    }
    let own_pre_boundary = has_pre_boundary_records
        && match rule.before_first_boundary {
            PreBoundaryPolicy::Reject => {
                let rows: Vec<String> = pre_boundary_rows.iter().map(usize::to_string).collect();
                return Err(MantraError::Validation(format!(
                    "subject {} has records before its first occasion boundary (source rows {}) under before_first_boundary: reject",
                    subject.subject.0,
                    rows.join(", ")
                )));
            }
            PreBoundaryPolicy::JoinFirst if first_trigger.is_none() => {
                return Err(MantraError::Validation(format!(
                    "subject {} has no occasion boundary to join under before_first_boundary: join_first",
                    subject.subject.0
                )));
            }
            PreBoundaryPolicy::JoinFirst => false,
            PreBoundaryPolicy::OwnOccasion => true,
        };

    let mut occasions: Vec<Occasion> = Vec::new();
    let mut groups: Vec<OccasionGroup> = Vec::new();
    let mut group_by_key: BTreeMap<String, usize> = BTreeMap::new();
    let new_group = |key: Option<String>, label: String, groups: &mut Vec<OccasionGroup>| {
        groups.push(OccasionGroup {
            index: groups.len(),
            key,
            label,
            occasions: Vec::new(),
            record_count: 0,
            dose_count: 0,
            included_observation_count: 0,
            informativeness: OccasionInformativeness::StructurallyNonInformative,
        });
        groups.len() - 1
    };
    if own_pre_boundary {
        let group = new_group(None, BEFORE_FIRST_BOUNDARY_LABEL.into(), &mut groups);
        occasions.push(Occasion {
            ordinal: 0,
            group,
            label: BEFORE_FIRST_BOUNDARY_LABEL.into(),
            trigger_source_row: None,
            start_time: subject.events[0].time,
        });
    }
    let pooled = matches!(rule.sharing, OccasionSharing::PooledByKey { .. });
    for (trigger, key) in &triggers {
        let record = &subject.events[*trigger];
        let ordinal = occasions.len();
        let label = key
            .as_deref()
            .map(display_key)
            .unwrap_or_else(|| format!("occasion {}", ordinal + 1));
        let group = if pooled {
            let key = key.clone().expect("pooled triggers carry keys");
            match group_by_key.get(&key) {
                Some(group) => *group,
                None => {
                    let group = new_group(Some(key.clone()), label.clone(), &mut groups);
                    group_by_key.insert(key, group);
                    group
                }
            }
        } else {
            new_group(None, label.clone(), &mut groups)
        };
        occasions.push(Occasion {
            ordinal,
            group,
            label,
            trigger_source_row: Some(record.source_row),
            start_time: record.time,
        });
    }

    // Pass 3: record assignment and structural classification.
    let mut record_occasion = Vec::with_capacity(subject.events.len());
    let mut next_trigger = 0usize;
    let mut current: Option<usize> = if own_pre_boundary { Some(0) } else { None };
    let trigger_offset = usize::from(own_pre_boundary);
    for index in 0..subject.events.len() {
        if opens.get(next_trigger) == Some(&index) {
            current = Some(next_trigger + trigger_offset);
            next_trigger += 1;
        }
        // `current` is unset before the first trigger only under join_first or when the
        // pre-boundary records are series events; both join the first occasion.
        record_occasion.push(current.unwrap_or(trigger_offset));
    }
    let record_group: Vec<usize> = record_occasion
        .iter()
        .map(|occasion| occasions[*occasion].group)
        .collect();
    for (occasion, entry) in occasions.iter().enumerate() {
        groups[entry.group].occasions.push(occasion);
    }
    classify_groups(subject, &record_group, &mut groups);

    let read = match &rule.trigger {
        OccasionTrigger::SeriesOccurrence { series } | OccasionTrigger::SeriesChange { series } => {
            Some(series.as_str())
        }
        OccasionTrigger::Dose { .. } => None,
    };
    let unconsumed_series = series_event_counts(subject)
        .into_iter()
        .filter(|(series, _)| Some(series.as_str()) != read)
        .collect();
    Ok(SubjectOccasionSchedule {
        subject: subject.subject.clone(),
        occasions,
        groups,
        record_group,
        record_occasion,
        unconsumed_series,
    })
}

/// A subject's period-level schedule, nested within its occasion schedule (issue #81 Stage 2a):
/// one independent `SubjectOccasionSchedule` per *occasion instance* (ordinal, not pooled
/// occasion group — a period boundary can only open inside one concrete occasion instance's own
/// chronological span), built by re-running `build_subject_schedule` with the period rule against
/// that instance's own contiguous record slice. This reuses the occasion-tier boundary-detection
/// algorithm completely unchanged rather than writing new nested-detection logic: a period's
/// `before_first_boundary`/`every_nth`/etc. are scoped fresh to each occasion instance, exactly as
/// if that instance's own records were a whole subject on their own.
///
/// **Design choice, not yet reopened:** `PooledByKey` sharing for a period-level block pools
/// within one occasion *instance* only, never across different occasion instances (each instance
/// gets its own independent `group_by_key` accumulator via its own `build_subject_schedule` call)
/// — unlike an occasion-level block's own `PooledByKey`, which pools across the whole subject.
/// Cross-instance period pooling (e.g. "period 2 of every occasion shares one draw") is not
/// requested by issue #81 and is not implemented.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SubjectPeriodSchedule {
    pub subject: SubjectId,
    /// One entry per occasion instance (ordinal order), `by_occasion[k]` built from occasion
    /// instance `k`'s own contiguous record slice. An occasion instance with zero records (only
    /// possible for a degenerate empty subject) gets an entry with an empty `groups`.
    pub by_occasion: Vec<SubjectOccasionSchedule>,
    /// The subject-global period-group index of each compiled record, parallel to
    /// `subject.events` exactly like `SubjectOccasionSchedule::record_group` — each occasion
    /// instance's own local group indices are offset by every earlier instance's own group count,
    /// so no two occasion instances' period groups collide.
    pub record_period_group: Vec<usize>,
}

impl SubjectPeriodSchedule {
    /// The total number of period groups across every occasion instance — the subject's period
    /// latent width divisor (`s` per group, `group_count()` groups total), summed rather than
    /// multiplied because different occasion instances may produce different period-group counts.
    pub fn group_count(&self) -> usize {
        self.by_occasion.iter().map(|s| s.group_count()).sum()
    }
}

/// Resolves one subject's period schedule, nested within an already-resolved occasion schedule
/// (issue #81 Stage 2a). `occasion_schedule` must be `subject`'s own occasion schedule (built by
/// `build_subject_schedule(occasion_rule, subject)`) — the caller's, not re-derived here, so a
/// caller that already has it avoids rebuilding it.
pub fn build_subject_period_schedule(
    occasion_schedule: &SubjectOccasionSchedule,
    period_rule: &OccasionRule,
    subject: &SubjectEvents,
) -> Result<SubjectPeriodSchedule> {
    let occasion_count = occasion_schedule.occasions.len();
    let mut by_occasion = Vec::with_capacity(occasion_count);
    let mut record_period_group = vec![0usize; subject.events.len()];
    let mut global_offset = 0usize;
    for ordinal in 0..occasion_count {
        let indices: Vec<usize> = (0..subject.events.len())
            .filter(|&index| occasion_schedule.record_occasion[index] == ordinal)
            .collect();
        let local_schedule = if let (Some(&start), Some(&last)) = (indices.first(), indices.last())
        {
            let segment = SubjectEvents {
                subject: subject.subject.clone(),
                events: subject.events[start..=last].to_vec(),
            };
            let local_schedule = build_subject_schedule(period_rule, &segment)?;
            for (local_index, global_index) in (start..=last).enumerate() {
                record_period_group[global_index] =
                    global_offset + local_schedule.record_group[local_index];
            }
            local_schedule
        } else {
            SubjectOccasionSchedule {
                subject: subject.subject.clone(),
                occasions: Vec::new(),
                groups: Vec::new(),
                record_group: Vec::new(),
                record_occasion: Vec::new(),
                unconsumed_series: BTreeMap::new(),
            }
        };
        global_offset += local_schedule.group_count();
        by_occasion.push(local_schedule);
    }
    Ok(SubjectPeriodSchedule {
        subject: subject.subject.clone(),
        by_occasion,
        record_period_group,
    })
}

/// Builds a subject's occasion schedule from `model.occasion_block`'s own rule, and — when `model`
/// also carries a period-level block — its nested period schedule too (issue #81 Stage 2a phase 4).
/// This is the "build the occasion schedule, then conditionally also build the period schedule"
/// idiom every period-aware production caller needs (the CLI's `simulate` command, phase 3b-v,
/// already repeats it inline); factored here once so `occasion_information.rs`,
/// `occasion_population_closure.rs`, and `occasion_population.rs` don't each re-derive it. Errs if
/// `model` has no occasion-level block at all — every caller of this function already requires one.
pub fn build_subject_schedules_with_period(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
) -> Result<(SubjectOccasionSchedule, Option<SubjectPeriodSchedule>)> {
    let occasion_block = model.occasion_block.as_ref().ok_or_else(|| {
        MantraError::Validation("model has no occasion-level random-effect block".into())
    })?;
    let schedule = build_subject_schedule(
        occasion_block.observed_rule("an occasion-aware evaluation")?,
        subject,
    )?;
    let period_schedule = match &model.period_block {
        Some(period_block) => Some(build_subject_period_schedule(
            &schedule,
            &period_block.rule,
            subject,
        )?),
        None => None,
    };
    Ok((schedule, period_schedule))
}

/// Resolves the occasion schedule of every subject for a model's occasion-level block.
pub fn build_occasion_schedule_report(
    model: &ScientificModel,
    population: &SegmentedPopulation,
) -> Result<OccasionScheduleReport> {
    let block = model.occasion_block()?.ok_or_else(|| {
        MantraError::Validation(format!(
            "model {} declares no occasion-level random-effect block",
            model.id.0
        ))
    })?;
    let rule = occasion_rule(block)?;
    validate_rule_against_declarations(rule, &population.declarations)?;
    let subjects = population
        .subjects
        .iter()
        .map(|subject| build_subject_schedule(rule, subject))
        .collect::<Result<Vec<_>>>()?;

    let mut subjects_by_group_count = BTreeMap::new();
    let mut groups_by_informativeness = BTreeMap::new();
    let mut total_groups = 0;
    let mut total_occasions = 0;
    for schedule in &subjects {
        *subjects_by_group_count
            .entry(schedule.group_count())
            .or_insert(0) += 1;
        total_groups += schedule.group_count();
        total_occasions += schedule.occasions.len();
        for group in &schedule.groups {
            *groups_by_informativeness
                .entry(group.informativeness)
                .or_insert(0) += 1;
        }
    }
    let mut warnings = Vec::new();
    if !subjects.is_empty() && subjects.iter().all(|schedule| schedule.group_count() <= 1) {
        warnings.push(DesignWarning {
            code: "single_group_per_subject".into(),
            message: "every subject has at most one occasion group, so each occasion effect is confounded with the subject effect on the same parameter: within-subject variability is not separable from between-subject variability in this design".into(),
        });
    }
    let non_informative = groups_by_informativeness
        .get(&OccasionInformativeness::StructurallyNonInformative)
        .copied()
        .unwrap_or(0);
    if non_informative > 0 {
        warnings.push(DesignWarning {
            code: "structurally_non_informative_groups".into(),
            message: format!(
                "{non_informative} of {total_groups} occasion groups have no observation at or after their first record; their effects cannot reach the likelihood"
            ),
        });
    }
    let carry_over = groups_by_informativeness
        .get(&OccasionInformativeness::CarryOverOnly)
        .copied()
        .unwrap_or(0);
    if carry_over > 0 {
        warnings.push(DesignWarning {
            code: "carry_over_only_groups".into(),
            message: format!(
                "{carry_over} of {total_groups} occasion groups contain no observation and reach the likelihood only through carried-over state or doses"
            ),
        });
    }
    Ok(OccasionScheduleReport {
        schema_version: OCCASION_SCHEDULE_SCHEMA.into(),
        model_id: model.id.0.clone(),
        block_id: block.id.0.clone(),
        effects: block.effects.iter().map(|id| id.0.clone()).collect(),
        rule: rule.clone(),
        summary: OccasionScheduleSummary {
            subjects: subjects.len(),
            total_groups,
            total_occasions,
            subjects_by_group_count,
            groups_by_informativeness,
        },
        warnings,
        subjects,
    })
}

/// A subject's own trailing block of occasion groups whose effects cannot reach any likelihood
/// term (issue #52 Stage 2, `structural_marginalization`): see
/// [`find_marginalizable_boundary`].
#[derive(Debug, Clone, PartialEq)]
pub struct MarginalizationBoundary {
    /// Index into `subject.events`/`schedule.record_group`: every record at or after this index
    /// belongs to a marginalized group; every record before it does not.
    pub record_boundary: usize,
    /// Marginalized groups' original indices, ascending.
    pub marginalized_groups: Vec<usize>,
}

/// Finds `schedule`'s marginalizable trailing block of `StructurallyNonInformative` groups, if
/// any (issue #52 Stage 2, `structural_marginalization`). `StructurallyNonInformative` groups
/// are always a trailing suffix of the *occasion timeline* (informativeness is classified from a
/// single forward pass over the subject's last included observation, so nothing after it can
/// un-classify a group once no later included observation exists) — but under
/// `OccasionSharing::PooledByKey` they are not always a trailing suffix of the subject's own
/// *records*: a pooled group can own an earlier, directly-observed occasion and a later occasion
/// (pooled back to the same group index) interleaved among the otherwise-marginalizable trailing
/// groups. Truncating in that case would either drop a still-informative record or desync
/// [`build_subject_schedule`]'s adjacency-sensitive trigger detection (`tag_change`,
/// `administration_change`, and `every_nth` all depend on what immediately precedes a kept
/// dose), so this function verifies the trailing-suffix property explicitly and returns an
/// error rather than guessing when it does not hold.
///
/// Returns `Ok(None)` when no group is `StructurallyNonInformative`.
pub fn find_marginalizable_boundary(
    schedule: &SubjectOccasionSchedule,
) -> Result<Option<MarginalizationBoundary>> {
    let marginalized_groups: Vec<usize> = schedule
        .groups
        .iter()
        .filter(|group| {
            group.informativeness == OccasionInformativeness::StructurallyNonInformative
        })
        .map(|group| group.index)
        .collect();
    if marginalized_groups.is_empty() {
        return Ok(None);
    }
    let record_boundary = schedule
        .record_group
        .iter()
        .position(|group| marginalized_groups.contains(group))
        .expect(
            "a StructurallyNonInformative group always owns at least the record that introduced it",
        );
    let interleaved = schedule.record_group[record_boundary..]
        .iter()
        .any(|group| !marginalized_groups.contains(group));
    if interleaved {
        return Err(MantraError::Unsupported(format!(
            "subject {}: occasion groups {marginalized_groups:?} are structurally non-informative \
but their records are interleaved with a still-informative group's later records (a pooled group \
can own occasions on both sides of the cutoff) — structural_marginalization requires the \
non-informative groups to form a genuine trailing suffix of the subject's own records, which this \
subject's design does not",
            schedule.subject.0
        )));
    }
    Ok(Some(MarginalizationBoundary {
        record_boundary,
        marginalized_groups,
    }))
}

/// Drops every record `boundary` attributed to a marginalized group from `subject`'s own
/// compiled event list and rebuilds a schedule over the smaller list via `rule` (needed because
/// `SubjectOccasionSchedule` does not retain the rule that produced it). Safe and well-defined
/// exactly because `boundary` already proved this is a genuine trailing-suffix cut:
/// `build_subject_schedule`'s trigger detection (issue #52 Stage 2) is a single forward scan
/// that only ever consults earlier state, so re-running it on an exact prefix of the original
/// record list reproduces bit-identical groups, labels, and informativeness for every surviving
/// group.
pub fn truncate_for_marginalization(
    subject: &SubjectEvents,
    rule: &OccasionRule,
    boundary: &MarginalizationBoundary,
) -> Result<(SubjectEvents, SubjectOccasionSchedule)> {
    let truncated = SubjectEvents {
        subject: subject.subject.clone(),
        events: subject.events[..boundary.record_boundary].to_vec(),
    };
    let schedule = build_subject_schedule(rule, &truncated)?;
    Ok((truncated, schedule))
}

/// A subject's execution-lowered event stream, with each lowered record's active occasion group
/// (issue #52 Stage 2). `events.len() == record_group.len()`; `record_group[i]` is the group
/// active *at* `events[i]` (a switch record's own entry is the group it switches into).
#[derive(Debug, Clone, PartialEq)]
pub struct LoweredSubject {
    pub events: SubjectEvents,
    pub record_group: Vec<usize>,
}

/// Lowers `subject`'s dose records for execution — exactly [`lower_doses_for_execution`]'s own
/// sort and dose-boundary expansion — and additionally inserts a runtime-only
/// `EventKind::OccasionSwitch { group }` immediately before the first lowered record of each
/// occasion group.
///
/// `schedule` must have been resolved from `subject`'s own *compiled, pre-lowering* records
/// (`build_subject_schedule`'s own contract): this function looks up each lowered record's group
/// by its `source_row`, which lowering always preserves 1:1 from the compiled record it descends
/// from (a finite dose's `InfusionStart` and synthesized `InfusionStop` both carry their source
/// dose's own `source_row`), so no separate time-based recomputation of boundaries is needed here
/// — the already-sorted lowered stream is walked once, and a switch is inserted at every point the
/// group looked up this way changes between consecutive lowered records.
///
/// No switch precedes the very first lowered record: kernel execution starts in that record's own
/// group implicitly (see `mantra_engine::occasion_execution`, issue #52 Stage 2 phase 3).
pub fn lower_for_execution(
    subject: &SubjectEvents,
    schedule: &SubjectOccasionSchedule,
) -> Result<LoweredSubject> {
    if subject.events.len() != schedule.record_group.len() {
        return Err(MantraError::Validation(format!(
            "subject {}: schedule was not resolved from this exact compiled record list ({} records vs {} schedule entries)",
            subject.subject.0,
            subject.events.len(),
            schedule.record_group.len()
        )));
    }
    let group_by_source_row: BTreeMap<usize, usize> = subject
        .events
        .iter()
        .zip(schedule.record_group.iter())
        .map(|(record, &group)| (record.source_row, group))
        .collect();
    let lowered = crate::dose_events::lowered_events(subject)?;
    let mut events = Vec::with_capacity(lowered.events.len());
    let mut record_group = Vec::with_capacity(lowered.events.len());
    let mut active: Option<usize> = None;
    for record in lowered.events.iter().cloned() {
        let group = *group_by_source_row.get(&record.source_row).ok_or_else(|| {
            MantraError::Validation(format!(
                "subject {}: lowered record at source row {} has no occasion schedule entry",
                subject.subject.0, record.source_row
            ))
        })?;
        if active.is_some_and(|current| current != group) {
            events.push(EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: record.subject.clone(),
                time: record.time,
                order: record.order,
                source_row: record.source_row,
                event: EventKind::OccasionSwitch { group },
            });
            record_group.push(group);
        }
        active = Some(group);
        record_group.push(group);
        events.push(record);
    }
    Ok(LoweredSubject {
        events: SubjectEvents {
            subject: subject.subject.clone(),
            events,
        },
        record_group,
    })
}

/// The event stream of an occasion-aware or `iov_lumped` loop (issue #99): the scheduler over the
/// subject's execution stream — statically lowered boundary actions for a model without
/// `dose_values`, nominal `Dose` records for one with them — plus the occasion group of every
/// popped step.
///
/// A step's group is looked up by its source row in the *nominal* schedule, so a dose, its lagged
/// start and its infusion stop all belong to the occasion of the dose record itself, exactly as
/// [`lower_for_execution`] assigns them. The loop owns the group switch (integrate the outgoing
/// interval under the outgoing group's parameters, then reseed) because it is that loop's own
/// derivative bookkeeping; the feed only says which group each step is in.
pub(crate) struct OccasionFeed<'a, T: mantra_model::DualNumber> {
    scheduler: crate::dose_events::EventScheduler<'a, T>,
    group_by_source_row: BTreeMap<usize, usize>,
    /// The subject-global period group of each source row (issue #81 Stage 2a phase 3b), attached
    /// separately via [`Self::with_period_schedule`] rather than threaded through [`Self::new`] —
    /// every existing caller of `new`/`pop`/`group_of` is unaffected by a model gaining a period
    /// block until it opts in. `None` when the feed was never given a period schedule, which
    /// [`Self::period_group_of`] treats exactly like "no period-level block" (always group `0`).
    // Wired in starting Stage 2a phase 3b-iii (`occasion_execution.rs`); unread until then.
    #[allow(dead_code)]
    period_by_source_row: Option<BTreeMap<usize, usize>>,
    subject: SubjectId,
    /// The group in force: the last popped step's, the first record's before that. An event a
    /// rule generates is applied in it (issue #332), and a probe reads under it (issue #512).
    current: usize,
    /// [`Self::current`] for the period tier.
    current_period: usize,
    /// The source rows of the stream's probes, which are in no occasion of their own.
    probes: std::collections::BTreeSet<usize>,
    /// The source row of the stream's first record that is not a probe.
    first_record: Option<usize>,
}

fn is_probe(record: &mantra_data::EventRecord) -> bool {
    matches!(record.event, EventKind::AnalysisProbe { .. })
}

/// Gives every probe of a slice-driven stream the group in force where it reads: the record's
/// before it, or the first record's (issue #512). A kernel switches effects at the first record of
/// an occasion that it executes, and a read is no record of the subject: one that switched them
/// would change the trajectory it reads, by where it was asked for.
fn read_probes_under_the_group_in_force(events: &[mantra_data::EventRecord], groups: &mut [usize]) {
    let Some(mut in_force) = events
        .iter()
        .position(|record| !is_probe(record))
        .map(|first| groups[first])
    else {
        return;
    };
    for (record, group) in events.iter().zip(groups) {
        if is_probe(record) {
            *group = in_force;
        } else {
            in_force = *group;
        }
    }
}

/// For every record of `subject`, a probe-bearing stream, the position of the record whose effects
/// are in force there: its own, and a probe's the last record a kernel executed before it, or the
/// first one ([`read_probes_under_the_group_in_force`]).
pub(crate) fn positions_in_force(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
) -> Result<Vec<usize>> {
    let by_row: BTreeMap<usize, usize> = subject
        .events
        .iter()
        .enumerate()
        .filter(|(_, record)| !is_probe(record))
        .map(|(position, record)| (record.source_row, position))
        .collect();
    let executed = crate::dose_events::events_for_execution(model, subject)?;
    let mut in_force = executed
        .events
        .iter()
        .find(|record| !is_probe(record))
        .and_then(|record| by_row.get(&record.source_row).copied());
    let mut probes: BTreeMap<usize, usize> = BTreeMap::new();
    for record in executed.events.iter() {
        if !is_probe(record) {
            in_force = by_row.get(&record.source_row).copied().or(in_force);
        } else if let Some(position) = in_force {
            probes.insert(record.source_row, position);
        }
    }
    Ok(subject
        .events
        .iter()
        .enumerate()
        .map(|(position, record)| {
            if is_probe(record) {
                probes.get(&record.source_row).copied().unwrap_or(position)
            } else {
                position
            }
        })
        .collect())
}

/// The dose context of each `iov_lumped` group and the group each chain root is in (issue #332).
pub(crate) struct LumpedContexts<'c, T: mantra_model::DualNumber> {
    by_group: Vec<&'c crate::dose_events::DoseContext<T>>,
    roots: crate::ode::RootPairs,
}

impl<'c, T: mantra_model::DualNumber> LumpedContexts<'c, T> {
    /// `stream` and `schedule` as [`OccasionFeed::for_lumped`] takes them.
    pub fn new(
        stream: &crate::prepared::ExecutionStream<'_>,
        subject: &SubjectEvents,
        schedule: &SubjectOccasionSchedule,
        contexts: &'c DoseContexts<T>,
    ) -> Result<Self> {
        let groups: BTreeMap<usize, usize> = subject
            .events
            .iter()
            .zip(schedule.record_group.iter())
            .map(|(record, &group)| (record.source_row, group))
            .collect();
        let steps = stream
            .order()
            .iter()
            .map(|&index| {
                let record = &stream.events[index as usize];
                let group = groups.get(&record.source_row).copied().ok_or_else(|| {
                    MantraError::Validation(format!(
                        "subject {}: execution record at source row {} has no occasion schedule \
                         entry",
                        subject.subject.0, record.source_row
                    ))
                })?;
                Ok((record.time, record.source_row, (group, 0)))
            })
            .collect::<Result<Vec<_>>>()?;
        let by_group = (0..schedule.group_count())
            .map(|group| {
                contexts.of(group, 0).ok_or_else(|| {
                    MantraError::Unsupported(
                        "this iov_lumped execution path does not carry the events a model's \
                         rules generate (issue #332)"
                            .into(),
                    )
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            by_group,
            roots: crate::ode::RootPairs::of_steps(&steps),
        })
    }

    /// The context in force at `root`.
    pub fn at(
        &self,
        root: crate::model_events::ChainRoot,
    ) -> &'c crate::dose_events::DoseContext<T> {
        self.by_group[self.roots.pair(root).0]
    }
}

impl<'a, T: mantra_model::DualNumber> OccasionFeed<'a, T> {
    /// `stream` is `dose_events::events_for_execution(model, subject)`; `subject` and `schedule`
    /// are the compiled subject and the schedule resolved from that same record list.
    pub fn new(
        model: &'a mantra_model::ExecutableModelPlan,
        stream: &'a crate::prepared::ExecutionStream<'_>,
        subject: &SubjectEvents,
        schedule: &SubjectOccasionSchedule,
    ) -> Result<Self> {
        // Compilation runs no rule natively beside an occasion or period block; one that got here
        // would lose its events. A lumped plan's come through `for_lumped`.
        if crate::dose_events::runs_rules_natively(model) {
            return Err(MantraError::Unsupported(
                "the occasion-aware loop of a closed-form kernel does not carry the events a \
                 model's rules generate (issue #332)"
                    .into(),
            ));
        }
        Self::build(model, stream, subject, schedule)
    }

    /// The feed of an `iov_lumped` plan, with what its rules generate queued (issue #332): a chain
    /// reads the effects of the group its root is in, and each event is applied in the group in
    /// force where it falls, which it does not change.
    pub fn for_lumped(
        model: &'a mantra_model::ExecutableModelPlan,
        stream: &'a crate::prepared::ExecutionStream<'_>,
        subject: &SubjectEvents,
        schedule: &SubjectOccasionSchedule,
        contexts: &DoseContexts<T>,
    ) -> Result<Self> {
        let mut feed = Self::build(model, stream, subject, schedule)?;
        if crate::dose_events::runs_rules_natively(model) {
            let lumped = LumpedContexts::new(stream, subject, schedule, contexts)?;
            feed.scheduler
                .queue_generated_events(&|root| lumped.at(root))?;
        }
        Ok(feed)
    }

    fn build(
        model: &'a mantra_model::ExecutableModelPlan,
        stream: &'a crate::prepared::ExecutionStream<'_>,
        subject: &SubjectEvents,
        schedule: &SubjectOccasionSchedule,
    ) -> Result<Self> {
        if subject.events.len() != schedule.record_group.len() {
            return Err(MantraError::Validation(format!(
                "subject {}: schedule was not resolved from this exact compiled record list ({} records vs {} schedule entries)",
                subject.subject.0,
                subject.events.len(),
                schedule.record_group.len()
            )));
        }
        let group_by_source_row = subject
            .events
            .iter()
            .zip(schedule.record_group.iter())
            .map(|(record, &group)| (record.source_row, group))
            .collect();
        let mut feed = Self {
            scheduler: crate::dose_events::EventScheduler::for_groups(model, stream),
            group_by_source_row,
            period_by_source_row: None,
            subject: subject.subject.clone(),
            current: 0,
            current_period: 0,
            probes: stream
                .events
                .iter()
                .filter(|record| is_probe(record))
                .map(|record| record.source_row)
                .collect(),
            first_record: stream
                .order()
                .iter()
                .map(|&index| &stream.events[index as usize])
                .find(|record| !is_probe(record))
                .map(|record| record.source_row),
        };
        // Before anything is queued the next step is the first record.
        if let Some(row) = feed.first_record {
            feed.current = feed.group_of(row)?;
        }
        Ok(feed)
    }

    /// Attaches a period schedule to an already-built feed (issue #81 Stage 2a phase 3b), so
    /// [`Self::period_group_of`]/[`Self::first_period_group`] resolve real period groups instead
    /// of degenerating to `0`. `subject` must be the same compiled record list `period_schedule`
    /// was resolved from (its own `record_period_group`'s own contract) — separate from
    /// [`Self::new`]'s own `subject`/`schedule` pair so a caller with no period-level block never
    /// has to pass anything new at all.
    // Wired in starting Stage 2a phase 3b-iii; unread until then.
    #[allow(dead_code)]
    pub fn with_period_schedule(
        mut self,
        subject: &SubjectEvents,
        period_schedule: &SubjectPeriodSchedule,
    ) -> Result<Self> {
        if subject.events.len() != period_schedule.record_period_group.len() {
            return Err(MantraError::Validation(format!(
                "subject {}: period schedule was not resolved from this exact compiled record list ({} records vs {} schedule entries)",
                subject.subject.0,
                subject.events.len(),
                period_schedule.record_period_group.len()
            )));
        }
        self.period_by_source_row = Some(
            subject
                .events
                .iter()
                .zip(period_schedule.record_period_group.iter())
                .map(|(record, &group)| (record.source_row, group))
                .collect(),
        );
        if let Some(row) = self.first_record {
            self.current_period = self.period_group_of(row)?;
        }
        Ok(self)
    }

    fn group_of(&self, source_row: usize) -> Result<usize> {
        if source_row == crate::dose_events::GENERATED_SOURCE_ROW
            || self.probes.contains(&source_row)
        {
            return Ok(self.current);
        }
        self.group_by_source_row
            .get(&source_row)
            .copied()
            .ok_or_else(|| {
                MantraError::Validation(format!(
                    "subject {}: execution record at source row {source_row} has no occasion schedule entry",
                    self.subject.0
                ))
            })
    }

    /// The period group of `source_row` (issue #81 Stage 2a phase 3b): `0` when no period schedule
    /// was ever attached (period-blind degeneration, mirroring `kappa_dimension() == 0`'s own
    /// contract elsewhere), else the same lookup [`Self::group_of`] does for the occasion tier.
    // Wired in starting Stage 2a phase 3b-iii; unread until then.
    #[allow(dead_code)]
    pub fn period_group_of(&self, source_row: usize) -> Result<usize> {
        match &self.period_by_source_row {
            None => Ok(0),
            Some(_) if self.probes.contains(&source_row) => Ok(self.current_period),
            Some(map) => map.get(&source_row).copied().ok_or_else(|| {
                MantraError::Validation(format!(
                    "subject {}: execution record at source row {source_row} has no period schedule entry",
                    self.subject.0
                ))
            }),
        }
    }

    /// The group of the first step, i.e. the occasion active at time zero (`0` for an empty
    /// stream, which the caller has already returned early for).
    pub fn first_group(&self) -> Result<usize> {
        match self.scheduler.peek_source_row() {
            Some(row) => self.group_of(row),
            None => Ok(0),
        }
    }

    /// As [`Self::first_group`], for the period tier (issue #81 Stage 2a phase 3b).
    // Wired in starting Stage 2a phase 3b-iii; unread until then.
    #[allow(dead_code)]
    pub fn first_period_group(&self) -> Result<usize> {
        match self.scheduler.peek_source_row() {
            Some(row) => self.period_group_of(row),
            None => Ok(0),
        }
    }

    /// As [`crate::dose_events::EventScheduler::changes_due_by`].
    pub fn changes_due_by(&self) -> Option<f64> {
        self.scheduler.changes_due_by()
    }

    /// Pops the next occasion-aware step. A caller that also carries a period schedule (issue #81
    /// Stage 2a phase 3b) looks up `period_group_of(step.source_row)` immediately after — the
    /// combined reseed rule every kernel-execution loop applies is: **reseed whenever
    /// `occasion_group != active_occasion_group OR period_group != active_period_group`**. A period
    /// sub-schedule is rebuilt fresh per occasion *instance* (`build_subject_period_schedule`), so
    /// every occasion-group change forces a new period-group index too (an occasion switch always
    /// implies a period switch), but a period switch does not imply an occasion switch (a period
    /// boundary firing mid-instance changes only the period group) — the OR condition covers both
    /// directions correctly. On any boundary, integrate the outgoing interval under the **old**
    /// `(occasion_group, period_group)` pair exactly as today, then reseed with the **new** pair.
    pub fn pop(&mut self) -> Result<Option<(crate::dose_events::Step<'a, T>, usize)>> {
        let Some(step) = self.scheduler.pop() else {
            return Ok(None);
        };
        let group = self.group_of(step.source_row)?;
        self.current = group;
        if step.source_row != crate::dose_events::GENERATED_SOURCE_ROW {
            self.current_period = self.period_group_of(step.source_row)?;
        }
        Ok(Some((step, group)))
    }

    /// Resolves the popped step against the dose context of its own (occasion group, period
    /// group) pair (issue #197).
    pub fn settle(
        &mut self,
        (group, period): (usize, usize),
        contexts: &DoseContexts<T>,
        slot: crate::dose_events::Slot<'a, T>,
        time: &crate::dose_events::EventTime<T>,
        state: &mut dyn FnMut() -> BTreeMap<mantra_model::SemanticId, T>,
    ) -> Result<Option<crate::dose_events::Slot<'a, T>>> {
        let key = contexts.key(group, period);
        self.scheduler
            .settle_in(key, contexts.get(key), slot, time, state)
    }
}

/// Seeds a kernel's parameter tuple for one (occasion group, period group) pair under the covariate
/// values in force.
pub(crate) type ParamsFn<'s, P> =
    dyn FnMut(usize, usize, &crate::ActiveCovariates) -> Result<P> + 's;

/// Seeds the baseline state for one (occasion group, period group) pair.
/// `time` is the event time the baseline is applied at (issue #303).
pub(crate) type BaselineFn<'s, T> =
    dyn FnMut(usize, usize, mantra_model::clocks::ClockInstant) -> Result<Vec<Option<T>>> + 's;

/// Everything a closed-form kernel's forward loop needs to run under occasion and period draws
/// (issue #100): the schedules, one dose context per occasion group, and the two per-(occasion
/// group, period group) seeds — the kernel's parameter tuple `P` and its baseline state. The loop
/// integrates the outgoing interval under the outgoing pair's parameters, then reseeds both.
pub(crate) struct OccasionDrive<'s, T: mantra_model::DualNumber, P> {
    pub schedule: &'s SubjectOccasionSchedule,
    pub period_schedule: Option<&'s SubjectPeriodSchedule>,
    pub contexts: DoseContexts<T>,
    /// The parameter tuple for an (occasion group, period group) pair under the covariate values
    /// in force (issue #245): a series-backed covariate breakpoint reseeds the same pair with a new
    /// map, so the loop passes its live [`crate::ActiveCovariates`] on every call.
    pub params: Box<ParamsFn<'s, P>>,
    pub baseline: Box<BaselineFn<'s, T>>,
}

/// The event source of a closed-form kernel loop: the ordinary scheduler, or an occasion feed that
/// also says which (occasion group, period group) each step is in. `(0, 0)` for the ordinary one.
pub(crate) enum KernelEvents<'a, T: mantra_model::DualNumber> {
    Plain(crate::dose_events::EventScheduler<'a, T>),
    Occasion(Box<OccasionFeed<'a, T>>),
}

impl<'a, T: mantra_model::DualNumber> KernelEvents<'a, T> {
    /// `events` is the execution stream (`dose_events::events_for_execution`), `subject` the
    /// compiled record list the drive's schedules were resolved from.
    pub fn new<P>(
        model: &'a mantra_model::ExecutableModelPlan,
        events: &'a crate::prepared::ExecutionStream<'_>,
        subject: &SubjectEvents,
        dose_context: Option<&'a crate::dose_events::DoseContext<T>>,
        drive: Option<&OccasionDrive<'_, T, P>>,
    ) -> Result<Self> {
        match drive {
            None => Ok(Self::Plain(crate::dose_events::EventScheduler::new(
                model,
                events,
                dose_context,
            )?)),
            Some(drive) => {
                // Lumped effects beside an occasion block (issue #512) run over the block's own
                // contexts, one per (occasion, period) pair.
                let lumped_alone = !model.iov_lumped.is_empty() && model.occasion_block.is_none();
                let mut feed = if !lumped_alone {
                    OccasionFeed::new(model, events, subject, drive.schedule)?
                } else {
                    OccasionFeed::for_lumped(
                        model,
                        events,
                        subject,
                        drive.schedule,
                        &drive.contexts,
                    )?
                };
                if let Some(period_schedule) = drive.period_schedule {
                    feed = feed.with_period_schedule(subject, period_schedule)?;
                }
                Ok(Self::Occasion(Box::new(feed)))
            }
        }
    }

    /// The (occasion group, period group) of the first step.
    pub fn first_keys(&self) -> Result<(usize, usize)> {
        match self {
            Self::Plain(_) => Ok((0, 0)),
            Self::Occasion(feed) => Ok((feed.first_group()?, feed.first_period_group()?)),
        }
    }

    /// Asks the scheduler to also evaluate these event-scoped parameters at each nominal dose time.
    pub fn request_extras(&mut self, ids: impl IntoIterator<Item = mantra_model::SemanticId>) {
        match self {
            Self::Plain(scheduler) => scheduler.request_extras(ids),
            Self::Occasion(feed) => feed.scheduler.request_extras(ids),
        }
    }

    /// The data time of the step [`Self::pop`] would return next.
    pub fn peek_time(&self) -> Option<f64> {
        match self {
            Self::Plain(scheduler) => scheduler.peek_time(),
            Self::Occasion(feed) => feed.scheduler.peek_time(),
        }
    }

    /// As [`crate::dose_events::EventScheduler::changes_due_by`].
    pub fn changes_due_by(&self) -> Option<f64> {
        match self {
            Self::Plain(scheduler) => scheduler.changes_due_by(),
            Self::Occasion(feed) => feed.changes_due_by(),
        }
    }

    pub fn pop(&mut self) -> Result<Option<(crate::dose_events::Step<'a, T>, usize, usize)>> {
        match self {
            Self::Plain(scheduler) => Ok(scheduler.pop().map(|step| (step, 0, 0))),
            Self::Occasion(feed) => match feed.pop()? {
                None => Ok(None),
                Some((step, group)) => {
                    let period = feed.period_group_of(step.source_row)?;
                    Ok(Some((step, group, period)))
                }
            },
        }
    }

    pub fn settle(
        &mut self,
        pair: (usize, usize),
        drive_contexts: Option<&DoseContexts<T>>,
        slot: crate::dose_events::Slot<'a, T>,
        time: &crate::dose_events::EventTime<T>,
        state: &mut dyn FnMut() -> BTreeMap<mantra_model::SemanticId, T>,
    ) -> Result<Option<crate::dose_events::Slot<'a, T>>> {
        match self {
            Self::Plain(scheduler) => scheduler.settle(slot, time, state),
            Self::Occasion(feed) => {
                let empty = DoseContexts::default();
                feed.settle(pair, drive_contexts.unwrap_or(&empty), slot, time, state)
            }
        }
    }
}

/// The execution stream of a slice-driven loop (the `generic_ode` occasion passes, which batch
/// observation runs) with the occasion group of every record: statically lowered boundary actions
/// for a model without `dose_values`, nominal `Dose` records for one with them (issue #99).
/// Groups come from the record's source row in the nominal schedule, as [`OccasionFeed`]'s do.
pub(crate) struct GroupedStream<'a> {
    pub events: crate::prepared::ExecutionStream<'a>,
    pub groups: Vec<usize>,
}

pub(crate) fn grouped_execution_stream<'a>(
    model: &mantra_model::ExecutableModelPlan,
    subject: &'a SubjectEvents,
    schedule: &SubjectOccasionSchedule,
) -> Result<GroupedStream<'a>> {
    if subject.events.len() != schedule.record_group.len() {
        return Err(MantraError::Validation(format!(
            "subject {}: schedule was not resolved from this exact compiled record list ({} records vs {} schedule entries)",
            subject.subject.0,
            subject.events.len(),
            schedule.record_group.len()
        )));
    }
    let group_by_source_row: BTreeMap<usize, usize> = subject
        .events
        .iter()
        .zip(schedule.record_group.iter())
        .map(|(record, &group)| (record.source_row, group))
        .collect();
    let events = crate::dose_events::events_for_execution(model, subject)?;
    let mut groups = events
        .events
        .iter()
        .map(|record| {
            group_by_source_row
                .get(&record.source_row)
                .copied()
                .ok_or_else(|| {
                    MantraError::Validation(format!(
                        "subject {}: execution record at source row {} has no occasion schedule entry",
                        subject.subject.0, record.source_row
                    ))
                })
        })
        .collect::<Result<Vec<_>>>()?;
    read_probes_under_the_group_in_force(&events.events, &mut groups);
    Ok(GroupedStream { events, groups })
}

/// The period group of every record in `stream` (issue #81 Stage 2a phase 3b), index-aligned with
/// `stream.groups`/`stream.events.events` — the `generic_ode`-kernel sibling of
/// [`OccasionFeed::period_group_of`], added separately from [`GroupedStream`] itself (rather than
/// as one more field `grouped_execution_stream` always populates) so every existing caller of
/// `grouped_execution_stream` is unaffected by a model gaining a period block until it opts in.
/// `subject` must be the same compiled record list `period_schedule` was resolved from. Returns all
/// zeros (period-blind degeneration) when `period_schedule` is `None`, without erroring — a model
/// with no period-level block never needs to call this at all, but doing so anyway is harmless.
// Wired in starting Stage 2a phase 3b-iv (`ode.rs`); unread until then.
#[allow(dead_code)]
pub(crate) fn period_groups_for_stream(
    stream: &GroupedStream<'_>,
    subject: &SubjectEvents,
    period_schedule: Option<&SubjectPeriodSchedule>,
) -> Result<Vec<usize>> {
    let Some(period_schedule) = period_schedule else {
        return Ok(vec![0; stream.events.events.len()]);
    };
    if subject.events.len() != period_schedule.record_period_group.len() {
        return Err(MantraError::Validation(format!(
            "subject {}: period schedule was not resolved from this exact compiled record list ({} records vs {} schedule entries)",
            subject.subject.0,
            subject.events.len(),
            period_schedule.record_period_group.len()
        )));
    }
    let period_by_source_row: BTreeMap<usize, usize> = subject
        .events
        .iter()
        .zip(period_schedule.record_period_group.iter())
        .map(|(record, &group)| (record.source_row, group))
        .collect();
    let mut groups = stream
        .events
        .events
        .iter()
        .map(|record| {
            period_by_source_row
                .get(&record.source_row)
                .copied()
                .ok_or_else(|| {
                    MantraError::Validation(format!(
                        "subject {}: execution record at source row {} has no period schedule entry",
                        subject.subject.0, record.source_row
                    ))
                })
        })
        .collect::<Result<Vec<_>>>()?;
    read_probes_under_the_group_in_force(&stream.events.events, &mut groups);
    Ok(groups)
}

/// One dose context per occasion group, built with `build`, or none at all for a model that
/// resolves no doses at execution time (those keep the static lowering's arithmetic exactly).
pub(crate) fn group_dose_contexts<T: mantra_model::DualNumber>(
    groups: usize,
    mut build: impl FnMut(usize) -> Result<Option<crate::dose_events::DoseContext<T>>>,
) -> Result<Vec<Option<crate::dose_events::DoseContext<T>>>> {
    (0..groups).map(&mut build).collect()
}

/// The dose contexts of an occasion- or period-aware loop (issue #197): one per (occasion group,
/// period group) pair a record of the subject is in, so a dose is resolved under the parameters of
/// the pair of its *nominal* record, period effects included. Without a period schedule there is
/// one per occasion group, at the group's own index, exactly as before. Each context's index is
/// also the key of the scheduler's per-context cache of static dose values.
pub(crate) struct DoseContexts<T: mantra_model::DualNumber> {
    contexts: Vec<Option<crate::dose_events::DoseContext<T>>>,
    /// The index of each pair's context; empty without a period schedule (the index is the
    /// occasion group).
    pairs: BTreeMap<(usize, usize), usize>,
}

impl<T: mantra_model::DualNumber> Default for DoseContexts<T> {
    fn default() -> Self {
        Self {
            contexts: Vec::new(),
            pairs: BTreeMap::new(),
        }
    }
}

impl<T: mantra_model::DualNumber> DoseContexts<T> {
    /// One context per occasion group (`build(group, 0)`), or, with `period_schedule`, one per
    /// (occasion group, period group) pair of `schedule`'s records.
    pub fn build(
        schedule: &SubjectOccasionSchedule,
        period_schedule: Option<&SubjectPeriodSchedule>,
        mut build: impl FnMut(usize, usize) -> Result<Option<crate::dose_events::DoseContext<T>>>,
    ) -> Result<Self> {
        let Some(periods) = period_schedule else {
            let contexts = (0..schedule.group_count())
                .map(|group| build(group, 0))
                .collect::<Result<Vec<_>>>()?;
            return Ok(Self {
                contexts,
                pairs: BTreeMap::new(),
            });
        };
        let mut pairs = BTreeMap::new();
        let mut contexts = Vec::new();
        for (&group, &period) in schedule
            .record_group
            .iter()
            .zip(periods.record_period_group.iter())
        {
            if let std::collections::btree_map::Entry::Vacant(slot) = pairs.entry((group, period)) {
                slot.insert(contexts.len());
                contexts.push(build(group, period)?);
            }
        }
        Ok(Self { contexts, pairs })
    }

    /// From contexts already built per occasion group (no period schedule).
    pub fn by_group(contexts: Vec<Option<crate::dose_events::DoseContext<T>>>) -> Self {
        Self {
            contexts,
            pairs: BTreeMap::new(),
        }
    }

    /// The index of the pair's context (the scheduler's cache key).
    pub fn key(&self, group: usize, period: usize) -> usize {
        if self.pairs.is_empty() {
            group
        } else {
            self.pairs
                .get(&(group, period))
                .copied()
                .unwrap_or(usize::MAX)
        }
    }

    /// The context at `key`; `None` for a model without dose values.
    pub fn get(&self, key: usize) -> Option<&crate::dose_events::DoseContext<T>> {
        self.contexts.get(key).and_then(Option::as_ref)
    }

    /// The context of a pair.
    pub fn of(&self, group: usize, period: usize) -> Option<&crate::dose_events::DoseContext<T>> {
        self.get(self.key(group, period))
    }
}

#[cfg(test)]
mod tests {

    /// Issue #293: a segmentation's schedule at the boundaries an unpooled rule found is that
    /// rule's schedule, groups, counts, informativeness and record assignment alike (labels aside),
    /// and a cut that empties a segment, or cuts out of order, are refused.
    #[test]
    fn a_segmentation_at_a_rule_s_boundaries_is_the_rule_s_schedule() {
        let subject = crate::iov_test_support::subject_from(
            &[
                (0.0, Some(100.0)),
                (1.0, None),
                (4.0, None),
                (24.0, Some(100.0)),
                (25.0, None),
                (30.0, None),
                (48.0, Some(50.0)),
                (60.0, None),
            ],
            1.0,
        );
        let rule =
            build_subject_schedule(&crate::iov_test_support::every_dose_rule(), &subject).unwrap();
        assert_eq!(rule.group_count(), 3);
        let cuts: Vec<usize> = (1..subject.events.len())
            .filter(|&index| rule.record_group[index] != rule.record_group[index - 1])
            .collect();
        let segmented = SubjectOccasionSchedule::from_cuts(&subject, &cuts).unwrap();
        assert_eq!(segmented.record_group, rule.record_group);
        assert_eq!(segmented.record_occasion, rule.record_occasion);
        assert_eq!(segmented.group_count(), rule.group_count());
        for (a, b) in segmented.groups.iter().zip(&rule.groups) {
            assert_eq!(
                (a.index, &a.occasions, a.record_count, a.dose_count),
                (b.index, &b.occasions, b.record_count, b.dose_count)
            );
            assert_eq!(a.included_observation_count, b.included_observation_count);
            assert_eq!(a.informativeness, b.informativeness);
        }
        // The first segment has no trigger by definition (the rule's is the first dose's).
        assert!(segmented.occasions[0].trigger_source_row.is_none());
        for (a, b) in segmented.occasions.iter().zip(&rule.occasions) {
            assert_eq!((a.group, a.start_time), (b.group, b.start_time));
        }
        for (a, b) in segmented.occasions.iter().zip(&rule.occasions).skip(1) {
            assert_eq!(a.trigger_source_row, b.trigger_source_row);
        }
        // No cut: one segment holding every record.
        let whole = SubjectOccasionSchedule::from_cuts(&subject, &[]).unwrap();
        assert_eq!(whole.group_count(), 1);
        assert!(whole.record_group.iter().all(|&group| group == 0));
        for bad in [vec![0], vec![subject.events.len()], vec![4, 4], vec![5, 3]] {
            assert!(
                SubjectOccasionSchedule::from_cuts(&subject, &bad).is_err(),
                "{bad:?}"
            );
        }
    }

    use super::*;
    use mantra_data::{DoseTagValue, EventRecord};

    #[test]
    fn kappa_slot_map_places_fixed_eta_identically_and_each_group_in_its_own_disjoint_block() {
        let (fixed_dim, eta_dim, kappa_dim) = (2, 3, 2);
        let group0 = kappa_slot_map(0, fixed_dim, eta_dim, kappa_dim);
        let group1 = kappa_slot_map(1, fixed_dim, eta_dim, kappa_dim);
        assert_eq!(group0, vec![0, 1, 2, 3, 4, 5, 6]);
        assert_eq!(group1, vec![0, 1, 2, 3, 4, 7, 8]);
        // Shared fixed/eta prefix is identical across groups...
        assert_eq!(group0[..fixed_dim + eta_dim], group1[..fixed_dim + eta_dim]);
        // ...and each group's own kappa slots are disjoint from every other group's.
        let kappa0: std::collections::BTreeSet<_> = group0[fixed_dim + eta_dim..].iter().collect();
        let kappa1: std::collections::BTreeSet<_> = group1[fixed_dim + eta_dim..].iter().collect();
        assert!(kappa0.is_disjoint(&kappa1));
    }

    #[test]
    fn period_slot_map_matches_kappa_slot_map_on_its_shared_prefix_and_adds_a_disjoint_period_block(
    ) {
        let (fixed_dim, eta_dim, kappa_dim, kappa_groups, period_dim) = (2, 3, 2, 2, 1);
        let kappa_only = kappa_slot_map(1, fixed_dim, eta_dim, kappa_dim);
        let joint = period_slot_map(
            1,
            2,
            fixed_dim,
            eta_dim,
            kappa_dim,
            kappa_groups,
            period_dim,
        );
        // The shared fixed/eta/kappa prefix is byte-for-byte identical to the occasion-only slot
        // map (issue #81 Stage 2a phase 3b: appending after the whole kappa block must not
        // perturb a single existing kappa slot index).
        assert_eq!(&joint[..kappa_only.len()], &kappa_only[..]);
        // The period block is appended after the *entire* kappa block (kappa_dim * kappa_groups),
        // not interleaved per occasion group.
        let period_offset = fixed_dim + eta_dim + kappa_dim * kappa_groups + 2 * period_dim;
        assert_eq!(&joint[kappa_only.len()..], [period_offset]);
        // A different period group's own slot is disjoint from this one's.
        let other_period = period_slot_map(
            1,
            0,
            fixed_dim,
            eta_dim,
            kappa_dim,
            kappa_groups,
            period_dim,
        );
        assert_ne!(joint[kappa_only.len()], other_period[kappa_only.len()]);
    }

    #[test]
    fn subject_latent_width_matches_fixed_plus_eta_plus_kappa_times_group_count() {
        let schedule = build_subject_schedule(
            &OccasionRule {
                trigger: OccasionTrigger::Dose {
                    every_nth: None,
                    administration_change: false,
                    tag_change: None,
                },
                sharing: OccasionSharing::Independent,
                before_first_boundary: PreBoundaryPolicy::Reject,
                missing_value: None,
            },
            &SubjectEvents {
                subject: SubjectId("s1".into()),
                events: vec![
                    record(0, 0.0, None, dose(DoseAdministration::Iv, None)),
                    record(1, 12.0, None, dose(DoseAdministration::Iv, None)),
                ],
            },
        )
        .unwrap();
        assert_eq!(schedule.group_count(), 2);
        assert_eq!(subject_latent_width(&schedule, 4, 3, 2), 4 + 3 + 2 * 2);
    }

    #[test]
    fn subject_period_latent_width_adds_period_dim_times_period_group_count() {
        let occasion_schedule = build_subject_schedule(
            &OccasionRule {
                trigger: OccasionTrigger::Dose {
                    every_nth: None,
                    administration_change: false,
                    tag_change: None,
                },
                sharing: OccasionSharing::Independent,
                before_first_boundary: PreBoundaryPolicy::Reject,
                missing_value: None,
            },
            &SubjectEvents {
                subject: SubjectId("s1".into()),
                events: vec![
                    record(0, 0.0, None, dose(DoseAdministration::Iv, None)),
                    record(1, 12.0, None, dose(DoseAdministration::Iv, None)),
                ],
            },
        )
        .unwrap();
        assert_eq!(occasion_schedule.group_count(), 2);
        // A period schedule with 3 total (summed, across both occasion instances) period groups —
        // built by hand rather than via `build_subject_period_schedule`, since only `group_count()`
        // matters for this function.
        let period_schedule = SubjectPeriodSchedule {
            subject: SubjectId("s1".into()),
            by_occasion: vec![
                SubjectOccasionSchedule {
                    subject: SubjectId("s1".into()),
                    occasions: Vec::new(),
                    groups: vec![
                        OccasionGroup {
                            index: 0,
                            key: None,
                            label: String::new(),
                            occasions: Vec::new(),
                            record_count: 0,
                            dose_count: 0,
                            included_observation_count: 0,
                            informativeness: OccasionInformativeness::DirectlyObserved,
                        },
                        OccasionGroup {
                            index: 1,
                            key: None,
                            label: String::new(),
                            occasions: Vec::new(),
                            record_count: 0,
                            dose_count: 0,
                            included_observation_count: 0,
                            informativeness: OccasionInformativeness::DirectlyObserved,
                        },
                    ],
                    record_group: Vec::new(),
                    record_occasion: Vec::new(),
                    unconsumed_series: BTreeMap::new(),
                },
                SubjectOccasionSchedule {
                    subject: SubjectId("s1".into()),
                    occasions: Vec::new(),
                    groups: vec![OccasionGroup {
                        index: 0,
                        key: None,
                        label: String::new(),
                        occasions: Vec::new(),
                        record_count: 0,
                        dose_count: 0,
                        included_observation_count: 0,
                        informativeness: OccasionInformativeness::DirectlyObserved,
                    }],
                    record_group: Vec::new(),
                    record_occasion: Vec::new(),
                    unconsumed_series: BTreeMap::new(),
                },
            ],
            record_period_group: Vec::new(),
        };
        assert_eq!(period_schedule.group_count(), 3);
        let (fixed_dim, eta_dim, kappa_dim, period_dim) = (4, 3, 2, 1);
        assert_eq!(
            subject_period_latent_width(
                &occasion_schedule,
                &period_schedule,
                fixed_dim,
                eta_dim,
                kappa_dim,
                period_dim
            ),
            fixed_dim + eta_dim + kappa_dim * 2 + period_dim * 3
        );
    }

    #[test]
    fn build_subject_period_schedule_numbers_groups_independently_per_occasion_instance() {
        use DoseAdministration::Iv;
        // Two occasion instances, each with its own 2-dose, 2-period timeline (dose/observed,
        // dose/observed) — period trigger is "every dose", so each occasion instance produces
        // exactly 2 local period groups.
        let events = subject(vec![
            record(0, 0.0, None, dose(Iv, None)),
            record(1, 0.5, None, observed()),
            record(2, 1.0, None, dose(Iv, None)),
            record(3, 1.5, None, observed()),
            record(4, 12.0, None, dose(Iv, None)),
            record(5, 12.5, None, observed()),
            record(6, 13.0, None, dose(Iv, None)),
            record(7, 13.5, None, observed()),
        ]);
        // Hand-built occasion schedule: two occasion instances, first 4 records in instance 0,
        // last 4 in instance 1 — decoupled from `build_subject_schedule`'s own occasion-boundary
        // detection (covered by its own tests) so this test targets only the period-nesting logic.
        let occasion_schedule = SubjectOccasionSchedule {
            subject: SubjectId("s1".into()),
            occasions: vec![
                Occasion {
                    ordinal: 0,
                    group: 0,
                    label: "occasion 1".into(),
                    trigger_source_row: Some(0),
                    start_time: 0.0,
                },
                Occasion {
                    ordinal: 1,
                    group: 1,
                    label: "occasion 2".into(),
                    trigger_source_row: Some(4),
                    start_time: 12.0,
                },
            ],
            groups: Vec::new(),
            record_group: Vec::new(),
            record_occasion: vec![0, 0, 0, 0, 1, 1, 1, 1],
            unconsumed_series: BTreeMap::new(),
        };
        let period_rule = rule(
            every_dose(),
            OccasionSharing::Independent,
            PreBoundaryPolicy::Reject,
        );
        let period_schedule =
            build_subject_period_schedule(&occasion_schedule, &period_rule, &events).unwrap();
        assert_eq!(period_schedule.by_occasion.len(), 2);
        assert_eq!(period_schedule.by_occasion[0].group_count(), 2);
        assert_eq!(period_schedule.by_occasion[1].group_count(), 2);
        // Independent per-instance numbering: total is the sum (2 + 2), not a product, and
        // instance 1's local groups [0, 1] are offset by instance 0's own group count (2).
        assert_eq!(period_schedule.group_count(), 4);
        assert_eq!(
            period_schedule.record_period_group,
            [0, 0, 1, 1, 2, 2, 3, 3]
        );
        // `period_groups_for_stream` resolves the same global period groups by source row, for a
        // hand-built `GroupedStream` over the identical record list (issue #81 Stage 2a phase
        // 3b-ii) — the `generic_ode`-kernel sibling of `OccasionFeed::period_group_of`.
        let stream = GroupedStream {
            events: crate::prepared::ExecutionStream::of(&events),
            groups: occasion_schedule.record_occasion.clone(),
        };
        assert_eq!(
            period_groups_for_stream(&stream, &events, Some(&period_schedule)).unwrap(),
            period_schedule.record_period_group
        );
        // Period-blind degeneration: no period schedule at all resolves to all zeros, never an
        // error, exactly like `OccasionFeed::period_group_of`'s own contract.
        assert_eq!(
            period_groups_for_stream(&stream, &events, None).unwrap(),
            vec![0; events.events.len()]
        );
    }

    #[test]
    fn lower_for_execution_inserts_a_switch_before_the_second_groups_first_record_only() {
        use DoseAdministration::Iv;
        let compiled = subject(vec![
            record(0, 0.0, None, dose(Iv, None)),
            record(1, 1.0, None, observed()),
            record(2, 12.0, None, dose(Iv, None)),
            record(3, 13.0, None, observed()),
        ]);
        let schedule = build_subject_schedule(
            &rule(
                every_dose(),
                OccasionSharing::Independent,
                PreBoundaryPolicy::Reject,
            ),
            &compiled,
        )
        .unwrap();
        assert_eq!(schedule.record_group, [0, 0, 1, 1]);
        let lowered = lower_for_execution(&compiled, &schedule).unwrap();
        let kinds: Vec<(&str, usize)> = lowered
            .events
            .events
            .iter()
            .zip(&lowered.record_group)
            .map(|(record, &group)| match &record.event {
                EventKind::BolusDose { .. } => ("bolus_dose", group),
                EventKind::Observation { .. } => ("observed", group),
                EventKind::OccasionSwitch { group } => ("switch", *group),
                other => panic!("unexpected {other:?}"),
            })
            .collect();
        // No switch before the very first record; exactly one switch, immediately before the
        // second group's first (bolus) record, carrying group 1.
        assert_eq!(
            kinds,
            [
                ("bolus_dose", 0),
                ("observed", 0),
                ("switch", 1),
                ("bolus_dose", 1),
                ("observed", 1),
            ]
        );
    }

    #[test]
    fn lower_for_execution_places_the_switch_before_a_finite_doses_infusion_start() {
        use DoseAdministration::Iv;
        // A finite (rate+duration) dose lowers to InfusionStart/InfusionStop, both carrying the
        // same source_row as the compiled dose record; the switch must precede InfusionStart.
        let finite_dose = EventKind::Dose {
            administration: Iv,
            amount: None,
            rate: Some(10.0),
            duration: Some(5.0),
            lag: None,
            bioavailability: None,
            tags: BTreeMap::new(),
        };
        let compiled = subject(vec![
            record(0, 0.0, None, dose(Iv, None)),
            record(1, 1.0, None, observed()),
            record(2, 12.0, None, finite_dose),
            record(3, 20.0, None, observed()),
        ]);
        let schedule = build_subject_schedule(
            &rule(
                every_dose(),
                OccasionSharing::Independent,
                PreBoundaryPolicy::Reject,
            ),
            &compiled,
        )
        .unwrap();
        let lowered = lower_for_execution(&compiled, &schedule).unwrap();
        let kinds: Vec<&str> = lowered
            .events
            .events
            .iter()
            .map(|record| match &record.event {
                EventKind::BolusDose { .. } => "bolus_dose",
                EventKind::Observation { .. } => "observed",
                EventKind::InfusionStart { .. } => "infusion_start",
                EventKind::InfusionStop { .. } => "infusion_stop",
                EventKind::OccasionSwitch { .. } => "switch",
                other => panic!("unexpected {other:?}"),
            })
            .collect();
        assert_eq!(
            kinds,
            [
                "bolus_dose",
                "observed",
                "switch",
                "infusion_start",
                "infusion_stop",
                "observed"
            ]
        );
        // Both the switch and InfusionStart/Stop carry the finite dose's own source_row (2).
        let group1_rows: Vec<usize> = lowered.events.events[2..5]
            .iter()
            .map(|record| record.source_row)
            .collect();
        assert_eq!(group1_rows, [2, 2, 2]);
        assert_eq!(lowered.record_group, [0, 0, 1, 1, 1, 1]);
    }

    #[test]
    fn lower_for_execution_matches_ordinary_lowering_when_there_is_no_occasion_boundary_change() {
        use DoseAdministration::Iv;
        let compiled = subject(vec![
            record(0, 0.0, None, dose(Iv, None)),
            record(1, 1.0, None, observed()),
        ]);
        let schedule = build_subject_schedule(
            &rule(
                every_dose(),
                OccasionSharing::Independent,
                PreBoundaryPolicy::OwnOccasion,
            ),
            &compiled,
        )
        .unwrap();
        assert_eq!(schedule.group_count(), 1);
        let lowered = lower_for_execution(&compiled, &schedule).unwrap();
        let plain = mantra_data::lower_doses_for_execution(&compiled).unwrap();
        assert_eq!(lowered.events, plain);
        assert!(lowered.record_group.iter().all(|&group| group == 0));
    }

    #[test]
    fn lower_for_execution_rejects_a_schedule_resolved_from_a_different_record_list() {
        use DoseAdministration::Iv;
        let compiled = subject(vec![record(0, 0.0, None, dose(Iv, None))]);
        let schedule = build_subject_schedule(
            &rule(
                every_dose(),
                OccasionSharing::Independent,
                PreBoundaryPolicy::Reject,
            ),
            &compiled,
        )
        .unwrap();
        let different = subject(vec![
            record(0, 0.0, None, dose(Iv, None)),
            record(1, 1.0, None, observed()),
        ]);
        assert!(lower_for_execution(&different, &schedule)
            .unwrap_err()
            .to_string()
            .contains("was not resolved from this exact compiled record list"));
    }

    fn record(source_row: usize, time: f64, order: Option<i32>, event: EventKind) -> EventRecord {
        EventRecord {
            record_values: Default::default(),
            nominal_time: None,
            endpoint: None,
            subject: SubjectId("s1".into()),
            time,
            order,
            source_row,
            event,
        }
    }

    fn dose(administration: DoseAdministration, formulation: Option<&str>) -> EventKind {
        let mut tags = BTreeMap::new();
        if let Some(formulation) = formulation {
            tags.insert(
                "formulation".to_owned(),
                DoseTagValue::Level(formulation.into()),
            );
        }
        EventKind::Dose {
            administration,
            amount: Some(100.0),
            rate: None,
            duration: None,
            lag: None,
            bioavailability: None,
            tags,
        }
    }

    fn observed() -> EventKind {
        EventKind::Observation { value: 1.0 }
    }

    fn period(level: &str) -> EventKind {
        EventKind::SeriesEvent {
            series: "period".into(),
            value: Some(SeriesValue::Level(level.into())),
            missing: None,
        }
    }

    fn rule(
        trigger: OccasionTrigger,
        sharing: OccasionSharing,
        before_first_boundary: PreBoundaryPolicy,
    ) -> OccasionRule {
        OccasionRule {
            trigger,
            sharing,
            before_first_boundary,
            missing_value: None,
        }
    }

    fn subject(events: Vec<EventRecord>) -> SubjectEvents {
        SubjectEvents {
            subject: SubjectId("s1".into()),
            events,
        }
    }

    fn every_dose() -> OccasionTrigger {
        OccasionTrigger::Dose {
            every_nth: None,
            administration_change: false,
            tag_change: None,
        }
    }

    /// Formulations A, B, A with one observation after each dose.
    fn formulation_timeline() -> SubjectEvents {
        use DoseAdministration::Extravascular as Ev;
        subject(vec![
            record(0, 0.0, None, dose(Ev, Some("tablet"))),
            record(1, 1.0, None, observed()),
            record(2, 24.0, None, dose(Ev, Some("solution"))),
            record(3, 25.0, None, observed()),
            record(4, 48.0, None, dose(Ev, Some("tablet"))),
            record(5, 49.0, None, observed()),
        ])
    }

    #[test]
    fn period_schedule_nests_under_real_occasion_instances_independent_of_occasion_pooling() {
        // `formulation_timeline()` produces 3 chronological occasion *instances* (tablet, solution,
        // tablet) but, under PooledByKey sharing, only 2 distinct occasion *groups* (the two
        // "tablet" instances share one draw). Period nesting is scoped to instances, not pooled
        // groups: this end-to-end test (real `build_subject_schedule` for the occasion tier, not
        // hand-built) checks the period schedule still produces one period group per instance (3
        // total), not per occasion group (which would wrongly give 2).
        let tag_change = OccasionTrigger::Dose {
            every_nth: None,
            administration_change: false,
            tag_change: Some("formulation".into()),
        };
        let occasion_schedule = build_subject_schedule(
            &rule(
                tag_change,
                OccasionSharing::PooledByKey {
                    key: OccasionKey::DoseTag {
                        tag: "formulation".into(),
                    },
                },
                PreBoundaryPolicy::Reject,
            ),
            &formulation_timeline(),
        )
        .unwrap();
        assert_eq!(occasion_schedule.occasions.len(), 3);
        assert_eq!(occasion_schedule.group_count(), 2);
        let period_rule = rule(
            every_dose(),
            OccasionSharing::Independent,
            PreBoundaryPolicy::Reject,
        );
        let period_schedule = build_subject_period_schedule(
            &occasion_schedule,
            &period_rule,
            &formulation_timeline(),
        )
        .unwrap();
        assert_eq!(period_schedule.by_occasion.len(), 3);
        assert_eq!(period_schedule.group_count(), 3);
        assert_eq!(period_schedule.record_period_group, [0, 0, 1, 1, 2, 2]);
    }

    #[test]
    fn pooled_tag_rule_shares_a_group_when_a_key_returns_but_independent_does_not() {
        let tag_change = OccasionTrigger::Dose {
            every_nth: None,
            administration_change: false,
            tag_change: Some("formulation".into()),
        };
        let pooled = build_subject_schedule(
            &rule(
                tag_change.clone(),
                OccasionSharing::PooledByKey {
                    key: OccasionKey::DoseTag {
                        tag: "formulation".into(),
                    },
                },
                PreBoundaryPolicy::Reject,
            ),
            &formulation_timeline(),
        )
        .unwrap();
        assert_eq!(pooled.occasions.len(), 3);
        assert_eq!(pooled.group_count(), 2);
        assert_eq!(pooled.record_group, [0, 0, 1, 1, 0, 0]);
        assert_eq!(pooled.groups[0].label, "tablet");
        assert_eq!(pooled.groups[0].occasions, [0, 2]);
        let independent = build_subject_schedule(
            &rule(
                tag_change,
                OccasionSharing::Independent,
                PreBoundaryPolicy::Reject,
            ),
            &formulation_timeline(),
        )
        .unwrap();
        assert_eq!(independent.group_count(), 3);
        assert_eq!(independent.record_group, [0, 0, 1, 1, 2, 2]);
    }

    #[test]
    fn observation_order_relative_to_a_simultaneous_trigger_decides_its_occasion() {
        use DoseAdministration::Iv;
        let timeline = |observation_order: i32| {
            subject(vec![
                record(0, 0.0, Some(1), dose(Iv, None)),
                record(1, 12.0, Some(observation_order), observed()),
                record(2, 12.0, Some(1), dose(Iv, None)),
            ])
        };
        let every = rule(
            every_dose(),
            OccasionSharing::Independent,
            PreBoundaryPolicy::Reject,
        );
        // Compiled order sorts by (time, order): a trough ordered before the dose stays in
        // occasion 1; ordered after, it opens occasion 2 with the dose.
        let mut before = timeline(0);
        before
            .events
            .sort_by_key(|record| (record.time as i64, record.order));
        assert_eq!(
            build_subject_schedule(&every, &before)
                .unwrap()
                .record_group,
            [0, 0, 1]
        );
        let mut after = timeline(2);
        after
            .events
            .sort_by_key(|record| (record.time as i64, record.order));
        assert_eq!(
            build_subject_schedule(&every, &after).unwrap().record_group,
            [0, 1, 1]
        );
    }

    #[test]
    fn every_nth_counts_doses_from_the_first() {
        use DoseAdministration::Iv;
        let events = (0..5)
            .flat_map(|k| {
                [
                    record(2 * k, 12.0 * k as f64, None, dose(Iv, None)),
                    record(2 * k + 1, 12.0 * k as f64 + 1.0, None, observed()),
                ]
            })
            .collect();
        let schedule = build_subject_schedule(
            &rule(
                OccasionTrigger::Dose {
                    every_nth: Some(2),
                    administration_change: false,
                    tag_change: None,
                },
                OccasionSharing::Independent,
                PreBoundaryPolicy::Reject,
            ),
            &subject(events),
        )
        .unwrap();
        // Doses 1, 3, 5 open occasions.
        assert_eq!(schedule.record_group, [0, 0, 0, 0, 1, 1, 1, 1, 2, 2]);
    }

    #[test]
    fn administration_change_triggers_only_on_route_changes() {
        use DoseAdministration::{Extravascular as Ev, Iv};
        let schedule = build_subject_schedule(
            &rule(
                OccasionTrigger::Dose {
                    every_nth: None,
                    administration_change: true,
                    tag_change: None,
                },
                OccasionSharing::PooledByKey {
                    key: OccasionKey::Administration,
                },
                PreBoundaryPolicy::Reject,
            ),
            &subject(vec![
                record(0, 0.0, None, dose(Iv, None)),
                record(1, 12.0, None, dose(Iv, None)),
                record(2, 24.0, None, dose(Ev, None)),
                record(3, 36.0, None, dose(Iv, None)),
                record(4, 37.0, None, observed()),
            ]),
        )
        .unwrap();
        assert_eq!(schedule.occasions.len(), 3);
        assert_eq!(schedule.record_group, [0, 0, 1, 0, 0]);
    }

    #[test]
    fn pre_boundary_policies_are_explicit() {
        use DoseAdministration::Iv;
        let timeline = subject(vec![
            record(0, 0.0, None, observed()),
            record(1, 1.0, None, dose(Iv, None)),
            record(2, 2.0, None, observed()),
        ]);
        let with = |policy| {
            build_subject_schedule(
                &rule(every_dose(), OccasionSharing::Independent, policy),
                &timeline,
            )
        };
        assert!(with(PreBoundaryPolicy::Reject)
            .unwrap_err()
            .to_string()
            .contains("source rows 0"));
        let own = with(PreBoundaryPolicy::OwnOccasion).unwrap();
        assert_eq!(own.record_group, [0, 1, 1]);
        assert_eq!(own.groups[0].label, BEFORE_FIRST_BOUNDARY_LABEL);
        let join = with(PreBoundaryPolicy::JoinFirst).unwrap();
        assert_eq!(join.record_group, [0, 0, 0]);
        assert_eq!(join.group_count(), 1);

        // A series event ordered before the first dose needs no occasion of its own.
        let series_first = subject(vec![
            record(0, 0.0, Some(0), period("A")),
            record(1, 0.0, Some(1), dose(Iv, None)),
            record(2, 1.0, None, observed()),
        ]);
        let schedule = build_subject_schedule(
            &rule(
                every_dose(),
                OccasionSharing::Independent,
                PreBoundaryPolicy::Reject,
            ),
            &series_first,
        )
        .unwrap();
        assert_eq!(schedule.record_group, [0, 0, 0]);
        assert_eq!(schedule.unconsumed_series["period"], 1);

        // So does a time-invariant covariate value.
        let covariate_first = subject(vec![
            record(
                0,
                0.0,
                Some(0),
                EventKind::CovariateValue {
                    covariate: "WT".into(),
                    value: Some(mantra_data::SeriesValue::Number(70.0)),
                    missing: None,
                },
            ),
            record(1, 0.0, Some(1), dose(Iv, None)),
            record(2, 1.0, None, observed()),
        ]);
        let schedule = build_subject_schedule(
            &rule(
                every_dose(),
                OccasionSharing::Independent,
                PreBoundaryPolicy::Reject,
            ),
            &covariate_first,
        )
        .unwrap();
        assert_eq!(schedule.record_group, [0, 0, 0]);

        // So does an output trace's probe before the first dose (issue #327): under own_occasion
        // it opened a group of its own, one more than the evaluation without probes had.
        let probe_first = subject(vec![
            record(
                0,
                0.0,
                Some(i32::MIN),
                EventKind::AnalysisProbe {
                    side: mantra_data::AnalysisProbeSide::Before,
                },
            ),
            record(1, 0.0, Some(0), dose(Iv, None)),
            record(2, 1.0, None, observed()),
        ]);
        let schedule = build_subject_schedule(
            &rule(
                every_dose(),
                OccasionSharing::Independent,
                PreBoundaryPolicy::OwnOccasion,
            ),
            &probe_first,
        )
        .unwrap();
        assert_eq!(schedule.group_count(), 1);
        assert_eq!(schedule.record_group, [0, 0, 0]);

        let no_trigger = subject(vec![record(0, 0.0, None, observed())]);
        let without = |policy| {
            build_subject_schedule(
                &rule(every_dose(), OccasionSharing::Independent, policy),
                &no_trigger,
            )
        };
        assert!(without(PreBoundaryPolicy::Reject).is_err());
        assert!(without(PreBoundaryPolicy::JoinFirst)
            .unwrap_err()
            .to_string()
            .contains("no occasion boundary to join"));
        assert_eq!(
            without(PreBoundaryPolicy::OwnOccasion)
                .unwrap()
                .group_count(),
            1
        );
    }

    #[test]
    fn series_change_ignores_repeated_values_and_occurrence_does_not() {
        use DoseAdministration::Iv;
        let timeline = subject(vec![
            record(0, 0.0, Some(0), period("A")),
            record(1, 0.0, Some(1), dose(Iv, None)),
            record(2, 1.0, None, observed()),
            record(3, 24.0, Some(0), period("A")),
            record(4, 24.0, Some(1), dose(Iv, None)),
            record(5, 30.0, None, period("B")),
            record(6, 31.0, None, observed()),
        ]);
        let series = |trigger| {
            build_subject_schedule(
                &rule(
                    trigger,
                    OccasionSharing::Independent,
                    PreBoundaryPolicy::Reject,
                ),
                &timeline,
            )
            .unwrap()
        };
        let change = series(OccasionTrigger::SeriesChange {
            series: "period".into(),
        });
        assert_eq!(change.record_group, [0, 0, 0, 0, 0, 1, 1]);
        assert_eq!(change.groups[1].label, "B");
        let occurrence = series(OccasionTrigger::SeriesOccurrence {
            series: "period".into(),
        });
        assert_eq!(occurrence.record_group, [0, 0, 0, 1, 1, 2, 2]);
    }

    #[test]
    fn informativeness_is_classified_from_the_timeline() {
        use DoseAdministration::Iv;
        let schedule = build_subject_schedule(
            &rule(
                every_dose(),
                OccasionSharing::Independent,
                PreBoundaryPolicy::Reject,
            ),
            &subject(vec![
                record(0, 0.0, None, dose(Iv, None)),
                record(1, 12.0, None, dose(Iv, None)),
                record(2, 13.0, None, EventKind::MissingObservation),
                record(3, 24.0, None, dose(Iv, None)),
                record(4, 25.0, None, observed()),
                record(5, 48.0, None, dose(Iv, None)),
                record(6, 49.0, None, EventKind::left_censored(0.1)),
                record(7, 72.0, None, dose(Iv, None)),
                record(8, 73.0, None, EventKind::MissingObservation),
            ]),
        )
        .unwrap();
        let classes: Vec<_> = schedule
            .groups
            .iter()
            .map(|group| group.informativeness)
            .collect();
        use OccasionInformativeness::*;
        // A missing observation is not included: occasion 2 reaches the likelihood only through
        // carried-over drug, and occasion 5 cannot reach it at all.
        assert_eq!(
            classes,
            [
                CarryOverOnly,
                CarryOverOnly,
                DirectlyObserved,
                DirectlyObserved,
                StructurallyNonInformative
            ]
        );
    }

    #[test]
    fn missing_states_follow_the_declared_policy() {
        let timeline = subject(vec![
            record(0, 0.0, None, period("A")),
            record(
                1,
                5.0,
                None,
                EventKind::SeriesEvent {
                    series: "period".into(),
                    value: None,
                    missing: Some("unrecorded".into()),
                },
            ),
            record(2, 6.0, None, observed()),
        ]);
        let mut change = rule(
            OccasionTrigger::SeriesChange {
                series: "period".into(),
            },
            OccasionSharing::PooledByKey {
                key: OccasionKey::SeriesValue {
                    series: "period".into(),
                },
            },
            PreBoundaryPolicy::Reject,
        );
        change.missing_value = Some(OccasionMissingValue::Reject);
        assert!(build_subject_schedule(&change, &timeline)
            .unwrap_err()
            .to_string()
            .contains("missing_value: reject"));
        change.missing_value = Some(OccasionMissingValue::AsLevel);
        let schedule = build_subject_schedule(&change, &timeline).unwrap();
        assert_eq!(schedule.group_count(), 2);
        assert_eq!(schedule.groups[1].label, "missing(unrecorded)");

        let declarations: EventDeclarations = serde_json::from_value(serde_json::json!({
            "series": [{"id": "period", "value": {"type": "categorical", "levels": ["A", "B"]},
                        "missingness": {"policy": "explicit_states", "states": ["unrecorded"]}},
                       {"id": "visit", "value": {"type": "marker"}, "missingness": {"policy": "forbidden"}},
                       {"id": "weight", "value": {"type": "numeric", "unit": "kg"}, "missingness": {"policy": "forbidden"}}]
        }))
        .unwrap();
        change.missing_value = None;
        assert!(validate_rule_against_declarations(&change, &declarations)
            .unwrap_err()
            .to_string()
            .contains("must declare missing_value"));
        let marker_change = rule(
            OccasionTrigger::SeriesChange {
                series: "visit".into(),
            },
            OccasionSharing::Independent,
            PreBoundaryPolicy::Reject,
        );
        assert!(
            validate_rule_against_declarations(&marker_change, &declarations)
                .unwrap_err()
                .to_string()
                .contains("marker series")
        );
        let numeric_pool = rule(
            OccasionTrigger::SeriesChange {
                series: "weight".into(),
            },
            OccasionSharing::PooledByKey {
                key: OccasionKey::SeriesValue {
                    series: "weight".into(),
                },
            },
            PreBoundaryPolicy::Reject,
        );
        assert!(
            validate_rule_against_declarations(&numeric_pool, &declarations)
                .unwrap_err()
                .to_string()
                .contains("numeric equality")
        );
        let undeclared = rule(
            OccasionTrigger::SeriesOccurrence {
                series: "arm".into(),
            },
            OccasionSharing::Independent,
            PreBoundaryPolicy::Reject,
        );
        assert!(validate_rule_against_declarations(&undeclared, &declarations).is_err());
    }

    /// Same timeline as `informativeness_is_classified_from_the_timeline`: independent sharing,
    /// 5 groups, the last of which (dose at t=72, only a missing observation after it) is
    /// `StructurallyNonInformative` and forms a genuine trailing suffix of the record list.
    fn trailing_non_informative_timeline() -> SubjectEvents {
        use DoseAdministration::Iv;
        subject(vec![
            record(0, 0.0, None, dose(Iv, None)),
            record(1, 12.0, None, dose(Iv, None)),
            record(2, 13.0, None, EventKind::MissingObservation),
            record(3, 24.0, None, dose(Iv, None)),
            record(4, 25.0, None, observed()),
            record(5, 48.0, None, dose(Iv, None)),
            record(6, 49.0, None, EventKind::left_censored(0.1)),
            record(7, 72.0, None, dose(Iv, None)),
            record(8, 73.0, None, EventKind::MissingObservation),
        ])
    }

    fn independent_reject_rule() -> OccasionRule {
        rule(
            every_dose(),
            OccasionSharing::Independent,
            PreBoundaryPolicy::Reject,
        )
    }

    #[test]
    fn find_marginalizable_boundary_identifies_the_trailing_non_informative_group() {
        let schedule = build_subject_schedule(
            &independent_reject_rule(),
            &trailing_non_informative_timeline(),
        )
        .unwrap();
        let boundary = find_marginalizable_boundary(&schedule).unwrap().unwrap();
        assert_eq!(boundary.marginalized_groups, vec![4]);
        // Group 4's first (and only) record is source row 7 at index 7.
        assert_eq!(boundary.record_boundary, 7);
    }

    #[test]
    fn find_marginalizable_boundary_returns_none_when_every_group_is_informative() {
        let schedule = build_subject_schedule(
            &independent_reject_rule(),
            &subject(vec![
                record(0, 0.0, None, dose(DoseAdministration::Iv, None)),
                record(1, 1.0, None, observed()),
            ]),
        )
        .unwrap();
        assert!(find_marginalizable_boundary(&schedule).unwrap().is_none());
    }

    #[test]
    fn find_marginalizable_boundary_returns_none_when_the_subject_has_no_occasions() {
        let schedule =
            build_subject_schedule(&independent_reject_rule(), &subject(Vec::new())).unwrap();
        assert_eq!(schedule.group_count(), 0);
        assert!(find_marginalizable_boundary(&schedule).unwrap().is_none());
    }

    #[test]
    fn find_marginalizable_boundary_rejects_a_pooled_group_interleaved_with_the_marginalizable_suffix(
    ) {
        // Formulations A, B, A pooled by tag: only the first A dose is observed, so group 0
        // ("tablet") is DirectlyObserved overall, but group 1 ("solution") is
        // StructurallyNonInformative — and its records (indices 2-3) sit strictly before group
        // 0's second occasion (indices 4-5), which is exactly the interleaving this function
        // must reject rather than silently truncate.
        use DoseAdministration::Extravascular as Ev;
        let tag_change = OccasionTrigger::Dose {
            every_nth: None,
            administration_change: false,
            tag_change: Some("formulation".into()),
        };
        let pooled_rule = rule(
            tag_change,
            OccasionSharing::PooledByKey {
                key: OccasionKey::DoseTag {
                    tag: "formulation".into(),
                },
            },
            PreBoundaryPolicy::Reject,
        );
        let timeline = subject(vec![
            record(0, 0.0, None, dose(Ev, Some("tablet"))),
            record(1, 1.0, None, observed()),
            record(2, 24.0, None, dose(Ev, Some("solution"))),
            record(3, 25.0, None, EventKind::MissingObservation),
            record(4, 48.0, None, dose(Ev, Some("tablet"))),
            record(5, 49.0, None, EventKind::MissingObservation),
        ]);
        let schedule = build_subject_schedule(&pooled_rule, &timeline).unwrap();
        assert_eq!(schedule.record_group, [0, 0, 1, 1, 0, 0]);
        use OccasionInformativeness::*;
        assert_eq!(
            schedule
                .groups
                .iter()
                .map(|g| g.informativeness)
                .collect::<Vec<_>>(),
            [DirectlyObserved, StructurallyNonInformative]
        );
        let error = find_marginalizable_boundary(&schedule)
            .unwrap_err()
            .to_string();
        assert!(error.contains("interleaved"), "{error}");
    }

    #[test]
    fn truncate_for_marginalization_reproduces_the_original_schedule_for_survivors() {
        let subject_events = trailing_non_informative_timeline();
        let full = build_subject_schedule(&independent_reject_rule(), &subject_events).unwrap();
        let boundary = find_marginalizable_boundary(&full).unwrap().unwrap();
        let (truncated_subject, truncated_schedule) =
            truncate_for_marginalization(&subject_events, &independent_reject_rule(), &boundary)
                .unwrap();
        assert_eq!(truncated_subject.events, subject_events.events[..7]);
        assert_eq!(truncated_schedule.group_count(), 4);
        assert_eq!(truncated_schedule.groups, full.groups[..4]);
        assert_eq!(truncated_schedule.record_group, full.record_group[..7]);
        assert_eq!(
            truncated_schedule.record_occasion,
            full.record_occasion[..7]
        );
        assert_eq!(truncated_schedule.occasions, full.occasions[..4]);
    }

    /// A minimal occasion+period-block plan for [`build_subject_schedules_with_period`]'s own test
    /// (issue #81 Stage 2a phase 4) — real occasion/period wiring, not the synthetic no-op effect.
    fn occasion_and_period_plan() -> ExecutableModelPlan {
        let package = serde_json::json!({
            "schema_version": "mantra.model-package/v1alpha5",
            "scientific_model": {
                "id": "occasions-with-period",
                "parameters": [
                    {"id": "CL", "value": 4.0, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                    {"id": "V", "value": 20.0, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                    {"id": "SIGMA_PROP", "value": 0.1, "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"}
                ],
                "random_effects": [
                    {"id": "IIV", "effects": ["ETA_CL"], "covariance": [[0.09]]},
                    {"id": "IOV", "effects": ["KAPPA_CL"], "covariance": [[0.04]],
                     "level": {"occasion": {
                         "trigger": {"kind": "dose", "every_nth": 2},
                         "sharing": {"mode": "independent"},
                         "before_first_boundary": "own_occasion"}}},
                    {"id": "IOP", "effects": ["KAPPA_PERIOD"], "covariance": [[0.05]],
                     "level": {"period": {
                         "trigger": {"kind": "dose"},
                         "sharing": {"mode": "independent"},
                         "before_first_boundary": "own_occasion"}}}
                ],
                "individual_parameters": [
                    {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "multiply", "args": [
                        {"op": "fixed", "id": "CL"},
                        {"op": "exp", "arg": {"op": "add", "args": [
                            {"op": "add", "args": [
                                {"op": "random_effect", "id": "ETA_CL"},
                                {"op": "random_effect", "id": "KAPPA_CL"}]},
                            {"op": "random_effect", "id": "KAPPA_PERIOD"}]}}]}},
                    {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "fixed", "id": "V"}}
                ],
                "components": [{"kind": "one_compartment_linear", "id": "PK",
                    "administration": "iv_bolus", "clearance": "CL_i", "volume": "V_i"}],
                "endpoints": [
                    {"id": "DV", "component": "PK", "prediction": "central_concentration",
                     "likelihood": {"kind": "proportional_normal", "sigma_prop": "SIGMA_PROP"}}
                ]
            },
            "data_bindings": [], "capability_requirements": [], "extensions": {}
        });
        mantra_model::load_model_package(&serde_json::to_vec(&package).unwrap())
            .unwrap()
            .package
            .compile()
            .unwrap()
    }

    #[test]
    fn build_subject_schedules_with_period_builds_both_schedules_when_a_period_block_is_present() {
        let plan = occasion_and_period_plan();
        // 4 doses at 0, 12, 24, 36; `every_nth: 2` opens a new occasion on doses 1 and 3, and the
        // period block's plain "every dose" trigger opens a second, mid-occasion period group
        // inside each occasion instance — the same shape `occasion_execution.rs`'s own
        // `period_iov_plan`/`period_iov_subject` test fixtures use.
        let subject = SubjectEvents {
            subject: SubjectId("s1".into()),
            events: vec![
                record(0, 0.0, None, dose(DoseAdministration::Iv, None)),
                record(1, 1.0, None, observed()),
                record(2, 12.0, None, dose(DoseAdministration::Iv, None)),
                record(3, 13.0, None, observed()),
                record(4, 24.0, None, dose(DoseAdministration::Iv, None)),
                record(5, 25.0, None, observed()),
                record(6, 36.0, None, dose(DoseAdministration::Iv, None)),
                record(7, 37.0, None, observed()),
            ],
        };
        let (occasion_schedule, period_schedule) =
            build_subject_schedules_with_period(&plan, &subject).unwrap();
        assert_eq!(occasion_schedule.group_count(), 2);
        let period_schedule = period_schedule.unwrap();
        assert_eq!(period_schedule.group_count(), 4);
    }

    #[test]
    fn build_subject_schedules_with_period_returns_none_for_an_occasion_only_model() {
        let plan = mantra_model::load_model_package(include_bytes!(
            "../../../fixtures/one_compartment_oral_iov_formulation.model.json"
        ))
        .unwrap()
        .package
        .compile()
        .unwrap();
        let subject = SubjectEvents {
            subject: SubjectId("s1".into()),
            events: vec![
                record(0, 0.0, None, dose(DoseAdministration::Iv, Some("solution"))),
                record(1, 1.0, None, observed()),
            ],
        };
        let (_, period_schedule) = build_subject_schedules_with_period(&plan, &subject).unwrap();
        assert!(period_schedule.is_none());
    }

    #[test]
    fn build_subject_schedules_with_period_errs_with_no_occasion_block() {
        let plan = mantra_model::load_model_package(include_bytes!(
            "../../../fixtures/one_compartment_oral.model.json"
        ))
        .unwrap()
        .package
        .compile()
        .unwrap();
        let subject = SubjectEvents {
            subject: SubjectId("s1".into()),
            events: vec![record(0, 0.0, None, dose(DoseAdministration::Iv, None))],
        };
        let error = build_subject_schedules_with_period(&plan, &subject)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("no occasion-level random-effect block"),
            "{error}"
        );
    }
}
