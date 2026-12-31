//! The design space of an experimental-design request (issue #49): groups of template subjects
//! sharing an elementary design, their samples (fixed, movable, optional), windows, spacing,
//! allocation and budget; design points, their feasibility and their materialization into event
//! documents; the discrete branches; and the chart each branch is searched on.
//!
//! A design is applied to the canonical event template and nothing else: only the `time` of a
//! sample's template record changes, a left-out optional sample's record is removed (listed in the
//! report with its lineage), and the result goes through `compile_event_document` like any other
//! document. No record is reordered silently: a sample that lands exactly on another record's time
//! needs an explicit `tie_orders` entry, or the design is infeasible.

use std::collections::{BTreeMap, BTreeSet};

use mantra_data::{CanonicalEventDocument, EventKind};
use mantra_manifolds::{
    ManifoldFactor, OrderedSimplexPoint, ProbabilitySimplexPoint, ProductManifold, ProductPoint,
    ProductPointFactor, WindowedSequencePoint, WindowedSequenceSpec,
};
use mantra_types::{MantraError, Result, SubjectId};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::request::{
    AllocationSpec, BudgetSpec, CountLimits, DesignSpaceSpec, GridSpec, GroupDesign, Horizon,
    NamedDesign, SampleRole,
};

/// One sample of a group's elementary design.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Sample {
    pub id: String,
    pub endpoint: Option<String>,
    pub baseline: f64,
    pub role: SampleRole,
    pub windows: Vec<(f64, f64)>,
    pub cost: f64,
    pub lloq: Option<super::request::SampleLimit>,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Group {
    pub id: String,
    pub subjects: Vec<SubjectId>,
    /// `n_g` when the allocation is not optimized.
    pub size: usize,
    pub min_spacing: f64,
    pub count: Option<CountLimits>,
    pub subject_cost: f64,
    pub min_size: usize,
    pub samples: Vec<Sample>,
    /// `rows[subject][sample]`: the template record index of each subject's sample.
    pub rows: Vec<Vec<usize>>,
    /// Sample indices per endpoint, each in baseline order.
    pub sequences: Vec<Vec<usize>>,
}

/// A complete design: per group, each sample's time (`None`: an optional sample left out) and the
/// group's size (fractional in a relaxed allocation).
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct DesignPoint {
    pub groups: Vec<GroupPoint>,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct GroupPoint {
    pub times: Vec<Option<f64>>,
    pub size: f64,
}

/// One template record a design emits, with where it came from (an exact design with a group size
/// other than its template subjects' count clones subjects).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RecordLineage {
    pub subject: String,
    pub source_row: usize,
    pub template_subject: String,
    pub template_source_row: usize,
}

/// A template record a design leaves out (an optional sample it does not take).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RemovedRecord {
    pub group: String,
    pub sample: String,
    pub subject: String,
    pub source_row: usize,
}

/// The discrete choices of one branch: which optional samples are taken and which window each
/// multi-window sample is in.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema)]
pub struct Branch {
    pub id: String,
    /// `included[group][sample]`.
    pub included: Vec<Vec<bool>>,
    /// `window[group][sample]`: the index of the window the sample is searched in.
    pub window: Vec<Vec<usize>>,
}

/// How one block of the search's natural coordinates maps onto the design.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum FactorMap {
    /// Slack times of an ordered simplex: `t_i = lower + floors[0] + ... + floors[i] + s_i`.
    Simplex {
        group: usize,
        samples: Vec<usize>,
        lower: f64,
        floors: Vec<f64>,
        span: f64,
    },
    /// Times of a windowed sequence, directly.
    Windowed {
        group: usize,
        samples: Vec<usize>,
        spec: WindowedSequenceSpec,
    },
    /// Allocation weights `w_g = floor_g + scale * p_g`, `n_g = N w_g`.
    Allocation {
        floors: Vec<f64>,
        scale: f64,
        total: f64,
    },
}

/// The chart a branch is searched on.
#[derive(Debug, Clone)]
pub(crate) struct BranchChart {
    pub manifold: ProductManifold,
    pub maps: Vec<FactorMap>,
    /// The branch's design with every non-searched value filled in (fixed times, left-out samples,
    /// fixed sizes); the searched values are overwritten by [`BranchChart::point`].
    pub template: DesignPoint,
    /// Human-readable labels of the searched times, in order.
    pub labels: Vec<String>,
    /// The same of the groups' weights, which follow them where the allocation is searched.
    pub weight_labels: Vec<String>,
}

pub struct DesignSpace {
    pub(crate) template: CanonicalEventDocument,
    pub(crate) horizon: Horizon,
    pub(crate) groups: Vec<Group>,
    pub(crate) allocation: Option<AllocationSpec>,
    pub(crate) budget: Option<BudgetSpec>,
    pub(crate) grid: Option<GridSpec>,
    pub(crate) tie_orders: BTreeMap<String, i32>,
}

/// Feasibility tolerance on a window, a spacing or a horizon: a time within this of a constraint is
/// on it (and so infeasible, the constraints being open).
const ON_CONSTRAINT: f64 = 0.0;

impl DesignSpace {
    pub fn new(template: &CanonicalEventDocument, spec: &DesignSpaceSpec) -> Result<Self> {
        let bad = |m: String| Err(MantraError::Validation(format!("design: {m}")));
        let h = spec.horizon;
        if !(h.start.is_finite() && h.end.is_finite() && h.start < h.end) {
            return bad(format!(
                "horizon ({}, {}) is not a finite interval",
                h.start, h.end
            ));
        }
        if !(spec.min_spacing.is_finite() && spec.min_spacing >= 0.0) {
            return bad("min_spacing must be finite and nonnegative".into());
        }
        if spec.groups.is_empty() {
            return bad("at least one group is required".into());
        }
        // Each subject's records, in document order.
        let mut by_subject: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
        for (index, record) in template.records.iter().enumerate() {
            by_subject
                .entry(record.subject.0.as_str())
                .or_default()
                .push(index);
        }
        let mut assigned: BTreeSet<String> = BTreeSet::new();
        let mut group_ids = BTreeSet::new();
        let mut sample_ids = BTreeSet::new();
        let mut groups = Vec::with_capacity(spec.groups.len());
        for g in &spec.groups {
            if !group_ids.insert(g.id.clone()) || g.id.trim().is_empty() {
                return bad(format!("group id {:?} is empty or repeated", g.id));
            }
            if g.subjects.is_empty() || g.samples.is_empty() {
                return bad(format!("group {} needs subjects and samples", g.id));
            }
            let min_spacing = g.min_spacing.unwrap_or(spec.min_spacing);
            if !(min_spacing.is_finite() && min_spacing >= 0.0) {
                return bad(format!("group {}: min_spacing must be nonnegative", g.id));
            }
            let mut samples = Vec::with_capacity(g.samples.len());
            for s in &g.samples {
                if !sample_ids.insert(s.id.clone()) || s.id.trim().is_empty() {
                    return bad(format!(
                        "sample id {:?} is empty or repeated (sample ids are unique across the design)",
                        s.id
                    ));
                }
                if !(s.cost.is_finite() && s.cost >= 0.0) || !s.time.is_finite() {
                    return bad(format!(
                        "sample {}: time and cost must be finite, cost nonnegative",
                        s.id
                    ));
                }
                let mut windows: Vec<(f64, f64)> = s.windows.iter().map(|w| (w[0], w[1])).collect();
                windows.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
                for (i, w) in windows.iter().enumerate() {
                    if !(w.0.is_finite() && w.1.is_finite() && w.0 < w.1) {
                        return bad(format!(
                            "sample {}: window {w:?} is not a finite interval",
                            s.id
                        ));
                    }
                    if i > 0 && windows[i - 1].1 > w.0 {
                        return bad(format!(
                            "sample {}: its windows overlap; declare their union",
                            s.id
                        ));
                    }
                }
                if s.role == SampleRole::Fixed && !windows.is_empty() {
                    return bad(format!("sample {} is fixed and has windows", s.id));
                }
                if s.role != SampleRole::Fixed && !(s.time > h.start && s.time < h.end) {
                    return bad(format!(
                        "sample {}'s baseline time {} is not inside the horizon ({}, {})",
                        s.id, s.time, h.start, h.end
                    ));
                }
                samples.push(Sample {
                    id: s.id.clone(),
                    endpoint: s.endpoint.clone(),
                    baseline: s.time,
                    role: s.role,
                    windows,
                    cost: s.cost,
                    lloq: s.lloq.clone(),
                });
            }
            // Per-endpoint sequences in baseline order.
            let mut endpoints: Vec<Option<String>> = Vec::new();
            for s in &samples {
                if !endpoints.contains(&s.endpoint) {
                    endpoints.push(s.endpoint.clone());
                }
            }
            let mut sequences = Vec::new();
            for endpoint in &endpoints {
                let mut seq: Vec<usize> = (0..samples.len())
                    .filter(|&i| &samples[i].endpoint == endpoint)
                    .collect();
                seq.sort_by(|&a, &b| {
                    samples[a]
                        .baseline
                        .partial_cmp(&samples[b].baseline)
                        .unwrap()
                });
                for w in seq.windows(2) {
                    if samples[w[0]].baseline >= samples[w[1]].baseline {
                        return bad(format!(
                            "group {}: samples {} and {} of one endpoint share a baseline time",
                            g.id, samples[w[0]].id, samples[w[1]].id
                        ));
                    }
                }
                sequences.push(seq);
            }
            // Bind every subject's ordinary observations to the samples.
            let mut rows = Vec::with_capacity(g.subjects.len());
            for subject in &g.subjects {
                if !assigned.insert(subject.clone()) {
                    return bad(format!("subject {subject} is in more than one group"));
                }
                let Some(records) = by_subject.get(subject.as_str()) else {
                    return bad(format!("group {}: template has no subject {subject}", g.id));
                };
                let mut row_of = vec![usize::MAX; samples.len()];
                for &index in records {
                    let record = &template.records[index];
                    if !record.event.is_observation() {
                        continue;
                    }
                    if !matches!(record.event, EventKind::Observation { .. }) {
                        return Err(MantraError::Unsupported(format!(
                            "subject {subject} source row {} is a non-ordinary observation record; \
                             design samples are ordinary observations (censored, missing, excluded \
                             and aggregate records are distinct states and are not silently moved \
                             or dropped)",
                            record.source_row
                        )));
                    }
                    let endpoint = record.endpoint.as_ref().map(|e| e.0.clone());
                    let matching = (0..samples.len()).find(|&i| {
                        samples[i].endpoint == endpoint
                            && (samples[i].baseline - record.time).abs() <= 1e-12
                            && row_of[i] == usize::MAX
                    });
                    match matching {
                        Some(i) => row_of[i] = index,
                        None => {
                            return bad(format!(
                            "subject {subject} source row {} (endpoint {endpoint:?}, time {}) is \
                                 not a sample of group {}",
                            record.source_row, record.time, g.id
                        ))
                        }
                    }
                }
                if let Some(i) = row_of.iter().position(|&r| r == usize::MAX) {
                    return bad(format!(
                        "subject {subject} has no observation at sample {}'s time {} (endpoint {:?})",
                        samples[i].id, samples[i].baseline, samples[i].endpoint
                    ));
                }
                rows.push(row_of);
            }
            if let Some(c) = g.sample_count {
                if c.min > c.max || c.max == 0 {
                    return bad(format!("group {}: sample_count limits are empty", g.id));
                }
            }
            let size = g.size.unwrap_or(g.subjects.len());
            if size == 0 {
                return bad(format!("group {} has size 0", g.id));
            }
            if !(g.subject_cost.is_finite() && g.subject_cost >= 0.0) {
                return bad(format!("group {}: subject_cost must be nonnegative", g.id));
            }
            groups.push(Group {
                id: g.id.clone(),
                subjects: g.subjects.iter().map(|s| SubjectId(s.clone())).collect(),
                size,
                min_spacing,
                count: g.sample_count,
                subject_cost: g.subject_cost,
                min_size: g.min_size,
                samples,
                rows,
                sequences,
            });
        }
        for subject in by_subject.keys() {
            if !assigned.contains(*subject) {
                return bad(format!("template subject {subject} is in no group"));
            }
        }
        for id in spec.tie_orders.keys() {
            if !sample_ids.contains(id) {
                return bad(format!("tie_orders names an unknown sample {id}"));
            }
        }
        if let Some(a) = &spec.allocation {
            let floors: usize = groups.iter().map(|g| g.min_size).sum();
            if groups.len() < 2 {
                return bad("an allocation needs at least two groups".into());
            }
            if a.total_subjects == 0 || floors >= a.total_subjects {
                return bad(format!(
                    "allocation total_subjects {} must exceed the sum of the groups' min_size ({floors})",
                    a.total_subjects
                ));
            }
        }
        if let Some(b) = &spec.budget {
            if !(b.total.is_finite() && b.total > 0.0) {
                return bad("budget total must be positive and finite".into());
            }
        }
        if let Some(grid) = &spec.grid {
            if grid.times.is_empty()
                || grid.times.windows(2).any(|w| w[0] >= w[1])
                || grid.times.iter().any(|t| !t.is_finite())
            {
                return bad("grid times must be finite and strictly ascending".into());
            }
        }
        let space = Self {
            template: template.clone(),
            horizon: h,
            groups,
            allocation: spec.allocation.clone(),
            budget: spec.budget,
            grid: spec.grid.clone(),
            tie_orders: spec.tie_orders.clone(),
        };
        Ok(space)
    }

    /// Whether a sample declares a limit of quantification (issue #51).
    pub(crate) fn declares_limits(&self) -> bool {
        self.groups
            .iter()
            .flat_map(|g| &g.samples)
            .any(|s| s.lloq.is_some())
    }

    /// Holds every declared limit to the plan: its endpoint's law, its unit and its value.
    pub(crate) fn check_limits(&self, plan: &mantra_model::ExecutableModelPlan) -> Result<()> {
        let unit = self
            .template
            .units
            .as_ref()
            .map(|units| units.concentration.as_str());
        for sample in self.groups.iter().flat_map(|g| &g.samples) {
            let Some(limit) = &sample.lloq else { continue };
            mantra_information::resolve_limits(
                plan,
                &[mantra_information::ObservationLimit {
                    endpoint: sample.endpoint.clone(),
                    lloq: limit.value,
                    unit: limit.unit.clone(),
                }],
                unit,
            )
            .map_err(|e| match e {
                MantraError::Unsupported(m) => {
                    MantraError::Unsupported(format!("sample {}: {m}", sample.id))
                }
                other => MantraError::Validation(format!("sample {}: {other}", sample.id)),
            })?;
        }
        Ok(())
    }

    /// Makes each record of a sample that declares a limit a slot that carries it, in a document
    /// this space materialized. `lineage` maps an exact design's cloned subjects to the template's.
    pub(crate) fn carry_limits(
        &self,
        document: &mut CanonicalEventDocument,
        lineage: Option<&[RecordLineage]>,
    ) {
        let mut limits: BTreeMap<(&str, usize), f64> = BTreeMap::new();
        for group in &self.groups {
            for (subject, rows) in group.subjects.iter().zip(&group.rows) {
                for (sample, &row) in group.samples.iter().zip(rows) {
                    if let Some(limit) = &sample.lloq {
                        limits.insert(
                            (subject.0.as_str(), self.template.records[row].source_row),
                            limit.value,
                        );
                    }
                }
            }
        }
        for (index, record) in document.records.iter_mut().enumerate() {
            let key = match lineage {
                Some(lineage) => (
                    lineage[index].template_subject.as_str(),
                    lineage[index].template_source_row,
                ),
                None => (record.subject.0.as_str(), record.source_row),
            };
            if let Some(limit) = limits.get(&key) {
                record.event = EventKind::left_censored(*limit);
            }
        }
    }

    pub(crate) fn baseline(&self) -> DesignPoint {
        DesignPoint {
            groups: self
                .groups
                .iter()
                .map(|g| GroupPoint {
                    times: g.samples.iter().map(|s| Some(s.baseline)).collect(),
                    size: g.size as f64,
                })
                .collect(),
        }
    }

    /// Total subjects of a point.
    pub(crate) fn total_size(point: &DesignPoint) -> f64 {
        point.groups.iter().map(|g| g.size).sum()
    }

    pub(crate) fn to_named(&self, point: &DesignPoint, id: &str) -> NamedDesign {
        NamedDesign {
            id: id.into(),
            groups: self
                .groups
                .iter()
                .zip(&point.groups)
                .map(|(g, p)| GroupDesign {
                    group: g.id.clone(),
                    times: g
                        .samples
                        .iter()
                        .zip(&p.times)
                        .filter_map(|(s, t)| t.map(|t| (s.id.clone(), t)))
                        .collect(),
                    size: (p.size.fract() == 0.0).then_some(p.size as usize),
                })
                .collect(),
        }
    }

    pub(crate) fn point_of(&self, design: &NamedDesign) -> Result<DesignPoint> {
        let bad = |m: String| {
            Err(MantraError::Validation(format!(
                "design {}: {m}",
                design.id
            )))
        };
        let mut groups = Vec::with_capacity(self.groups.len());
        for g in &self.groups {
            let Some(d) = design.groups.iter().find(|d| d.group == g.id) else {
                return bad(format!("has no group {}", g.id));
            };
            for id in d.times.keys() {
                if !g.samples.iter().any(|s| &s.id == id) {
                    return bad(format!("group {} has no sample {id}", g.id));
                }
            }
            let mut times = Vec::with_capacity(g.samples.len());
            for s in &g.samples {
                match (d.times.get(&s.id), s.role) {
                    (None, SampleRole::Optional) => times.push(None),
                    (None, _) => {
                        return bad(format!("sample {} is not optional and has no time", s.id))
                    }
                    (Some(&t), SampleRole::Fixed) if (t - s.baseline).abs() > 1e-12 => {
                        return bad(format!(
                            "fixed sample {} is at {t}, not {}",
                            s.id, s.baseline
                        ))
                    }
                    (Some(&t), _) => times.push(Some(t)),
                }
            }
            groups.push(GroupPoint {
                times,
                size: d.size.map_or(g.size as f64, |n| n as f64),
            });
        }
        if design.groups.len() != self.groups.len() {
            return bad("names a group the design space does not have".into());
        }
        Ok(DesignPoint { groups })
    }

    /// Every constraint a point must meet, the first one it violates named. `exact` also asks for
    /// integer sizes summing to the allocation's total.
    pub(crate) fn check(&self, point: &DesignPoint, exact: bool) -> Result<()> {
        let bad = |m: String| Err(MantraError::Validation(format!("infeasible design: {m}")));
        let h = self.horizon;
        let mut cost = 0.0;
        for (g, p) in self.groups.iter().zip(&point.groups) {
            if p.times.len() != g.samples.len() {
                return bad(format!(
                    "group {} has {} times for {} samples",
                    g.id,
                    p.times.len(),
                    g.samples.len()
                ));
            }
            let mut taken = 0usize;
            let mut subject_cost = g.subject_cost;
            for (s, t) in g.samples.iter().zip(&p.times) {
                let Some(t) = *t else {
                    if s.role != SampleRole::Optional {
                        return bad(format!("sample {} is not optional and has no time", s.id));
                    }
                    continue;
                };
                taken += 1;
                subject_cost += s.cost;
                if !t.is_finite() {
                    return bad(format!("sample {} has time {t}", s.id));
                }
                if s.role == SampleRole::Fixed {
                    if t != s.baseline {
                        return bad(format!("fixed sample {} moved to {t}", s.id));
                    }
                    continue;
                }
                if !(t - h.start > ON_CONSTRAINT && h.end - t > ON_CONSTRAINT) {
                    return bad(format!(
                        "sample {} at {t} is outside the horizon ({}, {})",
                        s.id, h.start, h.end
                    ));
                }
                if !s.windows.is_empty() && !s.windows.iter().any(|w| t > w.0 && t < w.1) {
                    return bad(format!(
                        "sample {} at {t} is in none of its windows {:?}",
                        s.id, s.windows
                    ));
                }
            }
            if let Some(c) = g.count {
                if taken < c.min || taken > c.max {
                    return bad(format!(
                        "group {} takes {taken} samples, outside [{}, {}]",
                        g.id, c.min, c.max
                    ));
                }
            }
            for seq in &g.sequences {
                let included: Vec<usize> = seq
                    .iter()
                    .copied()
                    .filter(|&i| p.times[i].is_some())
                    .collect();
                for w in included.windows(2) {
                    let (a, b) = (w[0], w[1]);
                    let (ta, tb) = (p.times[a].unwrap(), p.times[b].unwrap());
                    let both_fixed = g.samples[a].role == SampleRole::Fixed
                        && g.samples[b].role == SampleRole::Fixed;
                    if both_fixed {
                        continue;
                    }
                    if tb - ta <= g.min_spacing || (tb - ta).is_nan() {
                        return bad(format!(
                            "samples {} ({ta}) and {} ({tb}) of group {} are not more than {} apart, in order",
                            g.samples[a].id, g.samples[b].id, g.id, g.min_spacing
                        ));
                    }
                }
            }
            // An allocation may leave a group without subjects (its elementary design unused); a
            // group whose size is fixed has at least one.
            let empty_allowed = self.allocation.is_some() && g.min_size == 0;
            if !(p.size.is_finite() && (p.size > 0.0 || (empty_allowed && p.size == 0.0))) {
                return bad(format!("group {} has size {}", g.id, p.size));
            }
            if self.allocation.is_some() && p.size < g.min_size as f64 {
                return bad(format!(
                    "group {} has size {} below its min_size {}",
                    g.id, p.size, g.min_size
                ));
            }
            if exact && p.size.fract() != 0.0 {
                return bad(format!(
                    "group {} has a fractional size {} in an exact design",
                    g.id, p.size
                ));
            }
            cost += p.size * subject_cost;
        }
        if let Some(a) = &self.allocation {
            let total = Self::total_size(point);
            let n = a.total_subjects as f64;
            if (total - n).abs() > 1e-9 * n {
                return bad(format!(
                    "the groups' sizes sum to {total}, not the allocation's {n}"
                ));
            }
        }
        if let Some(b) = &self.budget {
            if cost > b.total * (1.0 + 1e-12) {
                return bad(format!("costs {cost} over the budget {}", b.total));
            }
        }
        // Collisions with retained records.
        self.materialize(point).map(|_| ())
    }

    /// One subject's cost in group `g` at `point` (its subject cost and its taken samples').
    pub(crate) fn subject_cost(&self, point: &DesignPoint, g: usize) -> f64 {
        let group = &self.groups[g];
        group.subject_cost
            + group
                .samples
                .iter()
                .zip(&point.groups[g].times)
                .filter(|(_, t)| t.is_some())
                .map(|(s, _)| s.cost)
                .sum::<f64>()
    }

    /// The design's cost.
    pub(crate) fn cost(&self, point: &DesignPoint) -> f64 {
        self.groups
            .iter()
            .zip(&point.groups)
            .map(|(g, p)| {
                p.size
                    * (g.subject_cost
                        + g.samples
                            .iter()
                            .zip(&p.times)
                            .filter(|(_, t)| t.is_some())
                            .map(|(s, _)| s.cost)
                            .sum::<f64>())
            })
            .sum()
    }

    /// The template with the point's times (and without its left-out samples), every subject once:
    /// what the information is evaluated on. Group sizes do not enter (they scale the information).
    pub(crate) fn materialize(&self, point: &DesignPoint) -> Result<CanonicalEventDocument> {
        Ok(self.materialize_groups(point, None)?.0)
    }

    /// [`Self::materialize`] restricted to `only` (a group index), with the removed records.
    pub(crate) fn materialize_groups(
        &self,
        point: &DesignPoint,
        only: Option<usize>,
    ) -> Result<(CanonicalEventDocument, Vec<RemovedRecord>)> {
        let mut document = self.template.clone();
        let mut drop: BTreeSet<usize> = BTreeSet::new();
        let mut removed = Vec::new();
        let mut keep_subjects: Option<BTreeSet<&str>> = None;
        for (gi, (g, p)) in self.groups.iter().zip(&point.groups).enumerate() {
            if only.is_some_and(|o| o != gi) {
                continue;
            }
            if only.is_some() {
                keep_subjects = Some(g.subjects.iter().map(|s| s.0.as_str()).collect());
            }
            for (subject_index, rows) in g.rows.iter().enumerate() {
                let subject = &g.subjects[subject_index];
                for (si, (&row, t)) in rows.iter().zip(&p.times).enumerate() {
                    match t {
                        None => {
                            drop.insert(row);
                            removed.push(RemovedRecord {
                                group: g.id.clone(),
                                sample: g.samples[si].id.clone(),
                                subject: subject.0.clone(),
                                source_row: self.template.records[row].source_row,
                            });
                        }
                        Some(t) => {
                            document.records[row].time = *t;
                            if let Some(order) = self.tie_orders.get(&g.samples[si].id) {
                                document.records[row].order = Some(*order);
                            }
                        }
                    }
                }
                // A sample may not land on another record of its subject unless ordered.
                for (si, (&row, t)) in rows.iter().zip(&p.times).enumerate() {
                    let Some(t) = *t else { continue };
                    if g.samples[si].role == SampleRole::Fixed
                        || self.tie_orders.contains_key(&g.samples[si].id)
                    {
                        continue;
                    }
                    let endpoint = &document.records[row].endpoint;
                    for (other, record) in document.records.iter().enumerate() {
                        if other == row || drop.contains(&other) || record.subject != *subject {
                            continue;
                        }
                        let same_endpoint_observation =
                            record.event.is_observation() && &record.endpoint == endpoint;
                        if (!record.event.is_observation() || same_endpoint_observation)
                            && record.time == t
                        {
                            return Err(MantraError::Validation(format!(
                                "infeasible design: sample {} of subject {} lands on source row {} at \
                                 time {t}; declare tie_orders for it to order the two records",
                                g.samples[si].id, subject.0, record.source_row
                            )));
                        }
                    }
                }
            }
        }
        let records = std::mem::take(&mut document.records);
        document.records = records
            .into_iter()
            .enumerate()
            .filter(|(i, r)| {
                !drop.contains(i)
                    && keep_subjects
                        .as_ref()
                        .is_none_or(|keep| keep.contains(r.subject.0.as_str()))
            })
            .map(|(_, r)| r)
            .collect();
        Ok((document, removed))
    }

    /// The exact design as the event document a study would run: every group with exactly its size
    /// in subjects. Where a size equals the group's template subjects the document is the template
    /// with the design's times; otherwise subjects are cloned round-robin from the group's template
    /// subjects as `<group>/<k>` with fresh source rows, every record's lineage kept.
    pub(crate) fn materialize_exact(
        &self,
        point: &DesignPoint,
    ) -> Result<(
        CanonicalEventDocument,
        Vec<RecordLineage>,
        Vec<RemovedRecord>,
    )> {
        self.check(point, true)?;
        let (designed, removed) = self.materialize_groups(point, None)?;
        let identity = self
            .groups
            .iter()
            .zip(&point.groups)
            .all(|(g, p)| p.size as usize == g.subjects.len());
        let lineage_of = |r: &mantra_data::EventRecord| RecordLineage {
            subject: r.subject.0.clone(),
            source_row: r.source_row,
            template_subject: r.subject.0.clone(),
            template_source_row: r.source_row,
        };
        if identity {
            let lineage = designed.records.iter().map(lineage_of).collect();
            return Ok((designed, lineage, removed));
        }
        let mut document = designed.clone();
        document.records.clear();
        let mut lineage = Vec::new();
        let mut next_row = 0usize;
        for (g, p) in self.groups.iter().zip(&point.groups) {
            for k in 0..p.size as usize {
                let template_subject = &g.subjects[k % g.subjects.len()];
                let id = SubjectId(format!("{}/{}", g.id, k + 1));
                for record in designed
                    .records
                    .iter()
                    .filter(|r| &r.subject == template_subject)
                {
                    let mut copy = record.clone();
                    copy.subject = id.clone();
                    copy.source_row = next_row;
                    lineage.push(RecordLineage {
                        subject: id.0.clone(),
                        source_row: next_row,
                        template_subject: template_subject.0.clone(),
                        template_source_row: record.source_row,
                    });
                    next_row += 1;
                    document.records.push(copy);
                }
            }
        }
        Ok((document, lineage, removed))
    }

    // -----------------------------------------------------------------------------------------
    // Branches
    // -----------------------------------------------------------------------------------------

    /// Every branch, or `None` when there are more than `max_branches` (the search then exchanges
    /// optional samples greedily from [`Self::default_branch`]).
    pub(crate) fn branches(&self, max_branches: usize) -> Option<Vec<Branch>> {
        // Each choice: (group, sample, options).
        let mut choices: Vec<(usize, usize, usize, bool)> = Vec::new();
        let mut count: usize = 1;
        for (gi, g) in self.groups.iter().enumerate() {
            for (si, s) in g.samples.iter().enumerate() {
                let windows = s.windows.len().max(1);
                let options = windows + usize::from(s.role == SampleRole::Optional);
                if options > 1 {
                    choices.push((gi, si, options, s.role == SampleRole::Optional));
                    count = count.saturating_mul(options);
                }
            }
        }
        if count > max_branches {
            return None;
        }
        let mut out = Vec::with_capacity(count);
        for mut code in 0..count {
            let mut branch = self.default_branch();
            for &(gi, si, options, optional) in &choices {
                let choice = code % options;
                code /= options;
                if optional && choice == options - 1 {
                    branch.included[gi][si] = false;
                } else {
                    branch.window[gi][si] = choice;
                }
            }
            if self.branch_admissible(&branch) {
                branch.id = self.branch_id(&branch);
                out.push(branch);
            }
        }
        Some(out)
    }

    /// Every optional sample taken; each sample in the window holding its baseline time.
    pub(crate) fn default_branch(&self) -> Branch {
        let mut branch = Branch {
            id: String::new(),
            included: self
                .groups
                .iter()
                .map(|g| vec![true; g.samples.len()])
                .collect(),
            window: self
                .groups
                .iter()
                .map(|g| {
                    g.samples
                        .iter()
                        .map(|s| {
                            s.windows
                                .iter()
                                .position(|w| s.baseline > w.0 && s.baseline < w.1)
                                .unwrap_or(0)
                        })
                        .collect()
                })
                .collect(),
        };
        branch.id = self.branch_id(&branch);
        branch
    }

    pub(crate) fn branch_id(&self, branch: &Branch) -> String {
        let mut parts = Vec::new();
        for (gi, g) in self.groups.iter().enumerate() {
            for (si, s) in g.samples.iter().enumerate() {
                if !branch.included[gi][si] {
                    parts.push(format!("-{}", s.id));
                } else if s.windows.len() > 1 {
                    parts.push(format!("{}@w{}", s.id, branch.window[gi][si] + 1));
                }
            }
        }
        if parts.is_empty() {
            "all".into()
        } else {
            parts.join(",")
        }
    }

    /// The branch meets its count limits and leaves room for every sample (its chart exists).
    pub(crate) fn branch_admissible(&self, branch: &Branch) -> bool {
        for (gi, g) in self.groups.iter().enumerate() {
            let taken = branch.included[gi].iter().filter(|b| **b).count();
            if let Some(c) = g.count {
                if taken < c.min || taken > c.max {
                    return false;
                }
            }
        }
        self.chart(branch).is_ok()
    }

    // -----------------------------------------------------------------------------------------
    // Charts
    // -----------------------------------------------------------------------------------------

    /// The chart a branch is searched on: one factor per run of movable samples between fixed
    /// samples (an ordered simplex on slack times, or a windowed sequence where a window is tighter
    /// than the run's interval), and a probability simplex for the allocation.
    pub(crate) fn chart(&self, branch: &Branch) -> Result<BranchChart> {
        let mut factors = Vec::new();
        let mut maps = Vec::new();
        let mut labels = Vec::new();
        let mut weight_labels = Vec::new();
        let mut template = self.baseline();
        let h = self.horizon;
        for (gi, g) in self.groups.iter().enumerate() {
            for (si, s) in g.samples.iter().enumerate() {
                if !branch.included[gi][si] {
                    template.groups[gi].times[si] = None;
                }
                let _ = s;
            }
            for seq in &g.sequences {
                let included: Vec<usize> = seq
                    .iter()
                    .copied()
                    .filter(|&i| branch.included[gi][i])
                    .collect();
                // Split into runs of non-fixed samples between fixed ones.
                let mut run: Vec<usize> = Vec::new();
                let mut lower = (h.start, false);
                let mut flush = |run: &mut Vec<usize>,
                                 lower: (f64, bool),
                                 upper: (f64, bool)|
                 -> Result<()> {
                    if run.is_empty() {
                        return Ok(());
                    }
                    let k = run.len();
                    let delta = g.min_spacing;
                    let floor_lower = if lower.1 { delta } else { 0.0 };
                    let floor_upper = if upper.1 { delta } else { 0.0 };
                    let windows: Vec<(f64, f64)> = run
                        .iter()
                        .map(|&i| {
                            let s = &g.samples[i];
                            if s.windows.is_empty() {
                                (f64::NEG_INFINITY, f64::INFINITY)
                            } else {
                                s.windows[branch.window[gi][i]]
                            }
                        })
                        .collect();
                    let tight = windows
                        .iter()
                        .any(|w| w.0 > lower.0 + floor_lower || w.1 < upper.0 - floor_upper);
                    if tight {
                        let mut lo: Vec<f64> = windows.iter().map(|w| w.0.max(lower.0)).collect();
                        let mut hi: Vec<f64> = windows.iter().map(|w| w.1.min(upper.0)).collect();
                        lo[0] = lo[0].max(lower.0 + floor_lower);
                        hi[k - 1] = hi[k - 1].min(upper.0 - floor_upper);
                        let spec = WindowedSequenceSpec {
                            lower: lo,
                            upper: hi,
                            gaps: vec![delta; k - 1],
                        };
                        // Validates the feasible set.
                        WindowedSequencePoint::from_coordinates(&spec, &vec![0.0; k])?;
                        factors.push(ManifoldFactor::WindowedSequence { spec: spec.clone() });
                        maps.push(FactorMap::Windowed {
                            group: gi,
                            samples: run.clone(),
                            spec,
                        });
                    } else {
                        let mut floors = vec![delta; k + 1];
                        floors[0] = floor_lower;
                        floors[k] = floor_upper;
                        let span = upper.0 - lower.0 - floors.iter().sum::<f64>();
                        if span.is_nan() || span <= 0.0 {
                            return Err(MantraError::Validation(format!(
                                "group {}: no room for {k} samples between {} and {} at spacing {delta}",
                                g.id, lower.0, upper.0
                            )));
                        }
                        factors.push(ManifoldFactor::OrderedSimplex {
                            max_time: span,
                            count: k,
                        });
                        maps.push(FactorMap::Simplex {
                            group: gi,
                            samples: run.clone(),
                            lower: lower.0,
                            floors,
                            span,
                        });
                    }
                    for &i in run.iter() {
                        labels.push(format!("{}:{}", g.id, g.samples[i].id));
                    }
                    run.clear();
                    Ok(())
                };
                for &i in &included {
                    if g.samples[i].role == SampleRole::Fixed {
                        let t = g.samples[i].baseline;
                        flush(&mut run, lower, (t, true))?;
                        lower = (t, true);
                    } else {
                        run.push(i);
                    }
                }
                flush(&mut run, lower, (h.end, false))?;
            }
        }
        if let Some(a) = &self.allocation {
            let total = a.total_subjects as f64;
            let floors: Vec<f64> = self
                .groups
                .iter()
                .map(|g| g.min_size as f64 / total)
                .collect();
            let scale = 1.0 - floors.iter().sum::<f64>();
            factors.push(ManifoldFactor::ProbabilitySimplex {
                count: self.groups.len(),
            });
            maps.push(FactorMap::Allocation {
                floors,
                scale,
                total,
            });
            for g in &self.groups {
                weight_labels.push(format!("{}:weight", g.id));
            }
        }
        Ok(BranchChart {
            manifold: ProductManifold::new(factors),
            maps,
            template,
            labels,
            weight_labels,
        })
    }
}

impl BranchChart {
    /// The design at the search's natural coordinates.
    pub(crate) fn point(&self, natural: &[f64]) -> DesignPoint {
        let mut point = self.template.clone();
        let mut at = 0;
        for map in &self.maps {
            match map {
                FactorMap::Simplex {
                    group,
                    samples,
                    lower,
                    floors,
                    ..
                } => {
                    let mut offset = *lower;
                    for (k, &si) in samples.iter().enumerate() {
                        offset += floors[k];
                        point.groups[*group].times[si] = Some(offset + natural[at + k]);
                    }
                    at += samples.len();
                }
                FactorMap::Windowed { group, samples, .. } => {
                    for (k, &si) in samples.iter().enumerate() {
                        point.groups[*group].times[si] = Some(natural[at + k]);
                    }
                    at += samples.len();
                }
                FactorMap::Allocation {
                    floors,
                    scale,
                    total,
                } => {
                    for (g, floor) in floors.iter().enumerate() {
                        point.groups[g].size = total * (floor + scale * natural[at + g]);
                    }
                    at += floors.len();
                }
            }
        }
        point
    }

    /// The search point of a design of this branch, `None` when the design is not inside the chart.
    pub(crate) fn product_point(&self, point: &DesignPoint) -> Option<ProductPoint> {
        let mut factors = Vec::with_capacity(self.maps.len());
        for map in &self.maps {
            match map {
                FactorMap::Simplex {
                    group,
                    samples,
                    lower,
                    floors,
                    span,
                } => {
                    let mut offset = *lower;
                    let mut slack = Vec::with_capacity(samples.len());
                    for (k, &si) in samples.iter().enumerate() {
                        offset += floors[k];
                        slack.push(point.groups[*group].times[si]? - offset);
                    }
                    factors.push(ProductPointFactor::OrderedSimplex(
                        OrderedSimplexPoint::new(slack, *span).ok()?,
                    ));
                }
                FactorMap::Windowed {
                    group,
                    samples,
                    spec,
                } => {
                    let times: Option<Vec<f64>> = samples
                        .iter()
                        .map(|&si| point.groups[*group].times[si])
                        .collect();
                    factors.push(ProductPointFactor::WindowedSequence(
                        WindowedSequencePoint::new(times?, spec.clone()).ok()?,
                    ));
                }
                FactorMap::Allocation {
                    floors,
                    scale,
                    total,
                } => {
                    let p: Vec<f64> = floors
                        .iter()
                        .enumerate()
                        .map(|(g, f)| (point.groups[g].size / total - f) / scale)
                        .collect();
                    factors.push(ProductPointFactor::ProbabilitySimplex(
                        ProbabilitySimplexPoint::new(p).ok()?,
                    ));
                }
            }
        }
        Some(ProductPoint { factors })
    }

    /// `point` moved into this chart: each windowed run's times clamped in turn into their feasible
    /// intervals (`1e-3` of each interval inside its ends), each simplex run's slacks floored at `1e-3`
    /// of its span and rescaled to fill it, each weight floored likewise. A start for a branch whose
    /// windows the baseline is not in, never a reported design.
    pub(crate) fn project(&self, point: &DesignPoint) -> Option<ProductPoint> {
        let mut projected = point.clone();
        for map in &self.maps {
            match map {
                FactorMap::Windowed {
                    group,
                    samples,
                    spec,
                } => {
                    let limits = spec.upper_limits();
                    let mut previous: Option<f64> = None;
                    for (k, &si) in samples.iter().enumerate() {
                        let lower = match previous {
                            None => spec.lower[0],
                            Some(t) => spec.lower[k].max(t + spec.gaps[k - 1]),
                        };
                        let span = limits[k] - lower;
                        if span.is_nan() || span <= 0.0 {
                            return None;
                        }
                        let t = point.groups[*group].times[si]?;
                        let t = t.clamp(lower + 1e-3 * span, limits[k] - 1e-3 * span);
                        projected.groups[*group].times[si] = Some(t);
                        previous = Some(t);
                    }
                }
                FactorMap::Simplex {
                    group,
                    samples,
                    lower,
                    floors,
                    span,
                } => {
                    let times: Option<Vec<f64>> = samples
                        .iter()
                        .map(|&si| point.groups[*group].times[si])
                        .collect();
                    let times = times?;
                    let k = samples.len();
                    let mut slack = Vec::with_capacity(k + 1);
                    let mut at = *lower;
                    for (i, t) in times.iter().enumerate() {
                        slack.push((t - at - floors[i]).max(1e-3 * span));
                        at = *t;
                    }
                    let end = *lower + floors.iter().sum::<f64>() + span;
                    slack.push((end - at - floors[k]).max(1e-3 * span));
                    let total: f64 = slack.iter().sum();
                    let mut at = *lower;
                    for (i, &si) in samples.iter().enumerate() {
                        at += floors[i] + slack[i] * span / total;
                        projected.groups[*group].times[si] = Some(at);
                    }
                }
                FactorMap::Allocation {
                    floors,
                    scale,
                    total,
                } => {
                    let p: Vec<f64> = floors
                        .iter()
                        .enumerate()
                        .map(|(g, f)| ((point.groups[g].size / total - f) / scale).max(1e-3))
                        .collect();
                    let sum: f64 = p.iter().sum();
                    for (g, f) in floors.iter().enumerate() {
                        projected.groups[g].size = total * (f + scale * p[g] / sum);
                    }
                }
            }
        }
        self.product_point(&projected)
    }

    /// The point of each factor's chart origin (equal slack, mid-window fractions, equal weights).
    pub(crate) fn centre(&self) -> Result<ProductPoint> {
        ProductPoint::from_coordinates(
            &self.manifold,
            &vec![0.0; self.manifold.total_coordinate_dimension()],
        )
    }

    /// `d Phi / d natural` from the criterion's derivatives in the design's times and sizes.
    pub(crate) fn natural_gradient(&self, d_times: &[Vec<f64>], d_sizes: &[f64]) -> Vec<f64> {
        let mut gradient = Vec::new();
        for map in &self.maps {
            match map {
                FactorMap::Simplex { group, samples, .. }
                | FactorMap::Windowed { group, samples, .. } => {
                    for &si in samples {
                        gradient.push(d_times[*group][si]);
                    }
                }
                FactorMap::Allocation { scale, total, .. } => {
                    for d in d_sizes {
                        gradient.push(total * scale * d);
                    }
                }
            }
        }
        gradient
    }

    /// `(group, sample)` of every searched time, in natural order.
    pub(crate) fn searched_times(&self) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        for map in &self.maps {
            if let FactorMap::Simplex { group, samples, .. }
            | FactorMap::Windowed { group, samples, .. } = map
            {
                out.extend(samples.iter().map(|&s| (*group, s)));
            }
        }
        out
    }
}
