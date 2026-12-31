//! A fit's objective decomposed at its initial point, at every point it accepted and at its final
//! point, with the change between consecutive points (issue #225,
//! `docs/objective-decomposition.md`).
//!
//! A point is recorded when the fit adopts it: the run context's `set_point`/`adopt` for the
//! single-level fitters, a trust-region problem's `commit` for the structured ones, an
//! iteration's adopted evaluation for the iterative two-stage stage. A step undone because the
//! derivatives at it could not be computed is removed again. Each recorded point is labelled with
//! the trace entry that took the step, whichever of the two the optimizer writes first. A
//! rejected trial is never recorded: it is no point of the fit.
//!
//! A change is `after - before`, so a negative change is an improvement. It is given only between
//! two points that summed the same subjects; across a change of the evaluated set it is marked not
//! comparable and has no numbers.

use crate::FitIteration;
use mantra_engine::objective_decomposition::{
    DecompositionStatus, EndpointContribution, PopulationObjectiveDecomposition, SharedTerm,
    SharedTermKind, SubjectObjectiveDecomposition, TermLevel, UnavailableReason,
};
use mantra_types::{SemanticId, SubjectId};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// What a fit's points are.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum TraceKind {
    /// The points an optimizer accepted, each a value of the declared objective.
    OptimizerIterations,
    /// The points an expectation-maximization stage adopted, each a complete evaluation of the
    /// declared objective.
    ExpectationMaximization,
    /// A population search: it accepts no steps from a point, so there are none between the
    /// initial and the final point.
    PopulationSearch,
    /// The joint-simultaneous step: its iterations step a merit over the fixed and random effects
    /// together, so no point between the initial and the final one is a value of the declared
    /// objective.
    JointMerit,
    /// A penalized fit (issue #368): its iterations step the objective plus a penalty, so the
    /// declared objective may rise along the path. A single-level fit records the initial and the
    /// final point; a structured one every point it adopted.
    PenalizedProximal,
}

/// One unit's decomposition at a point.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct UnitDecomposition {
    /// The subject, or the group-level unit's label.
    pub unit: String,
    pub decomposition: SubjectObjectiveDecomposition,
}

/// The decomposition at a point, by unit where the point is the initial or the final one.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PointDecomposition {
    pub population: PopulationObjectiveDecomposition,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub units: Vec<UnitDecomposition>,
    /// A digest of the units summed, so two points are compared only on the same set.
    pub unit_set: String,
}

/// Why the fit adopted a point.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum AcceptanceCause {
    /// An optimizer step it accepted.
    Step,
    /// The same parameters evaluated again with every conditional-mode search started afresh
    /// (issue #34): no step, the objective's own evaluation error.
    ColdReevaluation,
    /// The saddle audit's escape along reliable negative curvature (issue #286).
    SaddleEscape,
    /// The same parameters at the lower conditional modes the closing evaluation's prior-mean
    /// searches found (issues #392, #385): no step; the fit resumes from them.
    LowerModes,
}

/// A point the fit accepted.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AcceptedPoint {
    /// 1 for the first point adopted after the initial one, and so on.
    pub step: usize,
    pub cause: AcceptanceCause,
    /// The trace entry that took the step.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub iteration: Option<usize>,
    pub point: PointDecomposition,
}

/// A point of the fit, as a transition names it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PointLabel {
    Initial,
    Accepted { step: usize },
    Final,
}

/// One endpoint's change between two points.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EndpointDelta {
    pub endpoint: SemanticId,
    pub delta_nll: f64,
    pub delta_ofv: f64,
}

/// One shared term's change between two points.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SharedDelta {
    pub term: SharedTermKind,
    pub level: TermLevel,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tier: Option<usize>,
    pub delta_nll: f64,
    pub delta_ofv: f64,
}

/// The change between two points, `after - before`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Transition {
    pub from: PointLabel,
    pub to: PointLabel,
    pub comparable: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta_total_nll: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta_total_ofv: Option<f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub endpoints: Vec<EndpointDelta>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub shared: Vec<SharedDelta>,
    /// The endpoint and shared changes summed, against the change of the total.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sum_of_deltas: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub residual: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tolerance: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub within_tolerance: Option<bool>,
}

/// A fit's objective decomposed along its path.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FitObjectiveDecomposition {
    pub status: DecompositionStatus,
    pub objective_name: String,
    pub trace_kind: TraceKind,
    /// The model and events the fit ran on, stamped by the CLI with each point's endpoint
    /// fingerprints, so two runs are compared only where their data are the same.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<mantra_engine::EvaluationSource>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub initial: Option<PointDecomposition>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub accepted: Vec<AcceptedPoint>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub final_point: Option<PointDecomposition>,
    /// Initial to the first accepted point, each accepted point to the next, the last to the
    /// final point.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub transitions: Vec<Transition>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub initial_to_final: Option<Transition>,
}

impl FitObjectiveDecomposition {
    /// Stamps the model and events the fit ran on, and each point's endpoint fingerprints.
    pub fn stamp(
        &mut self,
        source: mantra_engine::EvaluationSource,
        fingerprints: &[mantra_engine::objective_decomposition::EndpointFingerprint],
    ) {
        self.source = Some(source);
        let points = self
            .initial
            .iter_mut()
            .chain(self.final_point.iter_mut())
            .chain(self.accepted.iter_mut().map(|a| &mut a.point));
        for point in points {
            point.population.stamp_fingerprints(fingerprints);
        }
    }

    /// A fit whose objective has no decomposition, for `reason`.
    pub fn unavailable(objective_name: &str, reason: UnavailableReason, detail: &str) -> Self {
        Self {
            status: DecompositionStatus::Unavailable {
                reason,
                detail: detail.into(),
            },
            objective_name: objective_name.into(),
            trace_kind: TraceKind::OptimizerIterations,
            source: None,
            initial: None,
            accepted: Vec::new(),
            final_point: None,
            transitions: Vec::new(),
            initial_to_final: None,
        }
    }
}

/// The term a fit's objective adds to the likelihood it evaluates, and its value: a population
/// prior (issue #202) or the survival to entry (issue #401).
pub(crate) type AddedTerm = (SharedTermKind, f64);

/// A point's decomposition with the fit's added term at population level, when it has one: the
/// objective the fit minimizes is the likelihood plus that term.
pub(crate) fn with_added_term(
    mut population: PopulationObjectiveDecomposition,
    added: Option<AddedTerm>,
) -> PopulationObjectiveDecomposition {
    let Some((term, prior)) = added else {
        return population;
    };
    population.shared.push(SharedTerm {
        term,
        level: TermLevel::Population,
        tier: None,
        carrier: None,
        nodes_per_dimension: None,
        nll: prior,
        ofv: 2.0 * prior,
        dimension: None,
        blocks: 1,
    });
    if let Some(total) = population.total_nll.as_mut() {
        *total += prior;
        population.total_ofv = Some(2.0 * *total);
    }
    if let Some(r) = population.reconciliation.as_mut() {
        r.sum_of_terms += prior;
        r.residual = population.total_nll.unwrap_or(f64::NAN) - r.sum_of_terms;
        r.magnitude += 2.0 * prior.abs();
        r.additions += 2;
        r.tolerance = 2.0 * gamma(r.additions) * r.magnitude;
        r.within_tolerance = r.residual.abs() <= r.tolerance;
    }
    population
}

fn gamma(n: usize) -> f64 {
    let ne = n as f64 * f64::EPSILON;
    ne / (1.0 - ne)
}

/// A deterministic digest of a set of unit names, in the order given (FNV-1a).
pub(crate) fn unit_set_digest<'a>(units: impl IntoIterator<Item = &'a str>) -> String {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    let mut count = 0;
    for unit in units {
        for byte in unit.bytes().chain(std::iter::once(0)) {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
        count += 1;
    }
    format!("{hash:016x}:{count}")
}

/// A point of a single-level evaluation: its population decomposition (with the added term) and,
/// for the initial and final points, its subjects'.
pub(crate) fn single_level_point(
    evaluation: &mantra_engine::PopulationEvaluation,
    added: Option<AddedTerm>,
    with_units: bool,
) -> Option<PointDecomposition> {
    let population = evaluation.objective_decomposition.as_deref()?.clone();
    let mut subjects: Vec<&SubjectId> = evaluation.subjects.iter().map(|s| &s.subject).collect();
    subjects.sort();
    Some(PointDecomposition {
        population: with_added_term(population, added),
        units: if with_units {
            evaluation
                .subjects
                .iter()
                .filter_map(|s| {
                    Some(UnitDecomposition {
                        unit: s.subject.0.clone(),
                        decomposition: s.objective_decomposition.as_deref()?.clone(),
                    })
                })
                .collect()
        } else {
            Vec::new()
        },
        unit_set: unit_set_digest(subjects.iter().map(|s| s.0.as_str())),
    })
}

/// The points a fit accepted, as it accepts and undoes them, labelled by the trace entries that
/// took them.
#[derive(Debug, Clone, Default)]
pub(crate) struct AcceptedDecompositions {
    initial: Option<PointDecomposition>,
    accepted: Vec<AcceptedPoint>,
    /// The trace entries recorded so far and whether the last one took a step no point claimed.
    entries: usize,
    unclaimed_entry: Option<usize>,
    /// The cause of the next point adopted, when it is not a step.
    next_cause: Option<AcceptanceCause>,
}

/// Whether a trace entry took a step.
fn took_step(entry: &FitIteration) -> bool {
    entry.step > 0.0 && entry.rejection_reason.is_none()
}

impl AcceptedDecompositions {
    pub(crate) fn new(initial: Option<PointDecomposition>) -> Self {
        Self {
            initial,
            ..Self::default()
        }
    }

    /// Records the point the fit just adopted. An optimizer that wrote the entry taking the step
    /// first labels it with that entry; one that writes it next labels it then.
    pub(crate) fn accept(&mut self, point: Option<PointDecomposition>) {
        let cause = self.next_cause.take().unwrap_or(AcceptanceCause::Step);
        let Some(point) = point else {
            return;
        };
        let iteration = match cause {
            AcceptanceCause::Step => self.unclaimed_entry.take(),
            _ => None,
        };
        self.accepted.push(AcceptedPoint {
            step: self.accepted.len() + 1,
            cause,
            iteration,
            point,
        });
    }

    /// The next point adopted is not a step but `cause`.
    pub(crate) fn next_is(&mut self, cause: AcceptanceCause) {
        self.next_cause = Some(cause);
    }

    /// Labels the point recorded last with `iteration`: a fitter whose trace is its own (the
    /// iterative two-stage stage's).
    pub(crate) fn label_last(&mut self, iteration: usize) {
        if let Some(last) = self.accepted.last_mut() {
            last.iteration = Some(iteration);
        }
    }

    /// Removes the point recorded last: the fit went back to the one before.
    pub(crate) fn revert(&mut self) {
        self.accepted.pop();
    }

    /// Notes a trace entry `entry`, numbered `iteration` in the run.
    pub(crate) fn label(&mut self, entry: &FitIteration) {
        self.entries += 1;
        if !took_step(entry) {
            self.unclaimed_entry = None;
            return;
        }
        match self.accepted.last_mut() {
            Some(last) if last.cause == AcceptanceCause::Step && last.iteration.is_none() => {
                last.iteration = Some(entry.iteration)
            }
            _ => self.unclaimed_entry = Some(entry.iteration),
        }
    }

    /// The decomposition along the path, closed by `final_point`.
    pub(crate) fn finish(
        self,
        objective_name: &str,
        trace_kind: TraceKind,
        final_point: Option<PointDecomposition>,
    ) -> FitObjectiveDecomposition {
        let status = match (&self.initial, &final_point) {
            (Some(_), Some(_)) => DecompositionStatus::Available,
            _ => DecompositionStatus::Unavailable {
                reason: UnavailableReason::NotRecorded,
                detail: "the fit's initial or final point carries no decomposition".into(),
            },
        };
        let mut labelled: Vec<(PointLabel, &PointDecomposition)> = Vec::new();
        if let Some(initial) = &self.initial {
            labelled.push((PointLabel::Initial, initial));
        }
        for accepted in &self.accepted {
            labelled.push((
                PointLabel::Accepted {
                    step: accepted.step,
                },
                &accepted.point,
            ));
        }
        if let Some(final_point) = &final_point {
            labelled.push((PointLabel::Final, final_point));
        }
        let transitions = labelled
            .windows(2)
            .map(|pair| transition(pair[0], pair[1]))
            .collect();
        let initial_to_final = match (&self.initial, &final_point) {
            (Some(initial), Some(last)) => Some(transition(
                (PointLabel::Initial, initial),
                (PointLabel::Final, last),
            )),
            _ => None,
        };
        FitObjectiveDecomposition {
            status,
            objective_name: objective_name.into(),
            trace_kind,
            source: None,
            initial: self.initial,
            accepted: self.accepted,
            final_point,
            transitions,
            initial_to_final,
        }
    }
}

/// What names a shared term: its kind, its level and its tier.
pub type SharedKey = (SharedTermKind, TermLevel, Option<usize>);

pub fn shared_key(term: &SharedTerm) -> SharedKey {
    (term.term, term.level, term.tier)
}

/// The change from `before` to `after`.
pub fn transition(
    (from, before): (PointLabel, &PointDecomposition),
    (to, after): (PointLabel, &PointDecomposition),
) -> Transition {
    let not_comparable = |reason: String| Transition {
        from,
        to,
        comparable: false,
        reason: Some(reason),
        delta_total_nll: None,
        delta_total_ofv: None,
        endpoints: Vec::new(),
        shared: Vec::new(),
        sum_of_deltas: None,
        residual: None,
        tolerance: None,
        within_tolerance: None,
    };
    let (b, a) = (&before.population, &after.population);
    if before.unit_set != after.unit_set {
        return not_comparable("the evaluated units differ between the two points".into());
    }
    if b.status != DecompositionStatus::Available || a.status != DecompositionStatus::Available {
        return not_comparable("a point's decomposition is unavailable".into());
    }
    let (Some(total_before), Some(total_after)) = (b.total_nll, a.total_nll) else {
        return not_comparable("a point has no objective".into());
    };
    let ids_before: Vec<&SemanticId> = b.endpoints.iter().map(|e| &e.endpoint).collect();
    let ids_after: Vec<&SemanticId> = a.endpoints.iter().map(|e| &e.endpoint).collect();
    if ids_before != ids_after {
        return not_comparable("the two points declare different endpoints".into());
    }
    let endpoints: Vec<EndpointDelta> = b
        .endpoints
        .iter()
        .zip(&a.endpoints)
        .map(|(before, after)| {
            let delta = after.data_nll - before.data_nll;
            EndpointDelta {
                endpoint: before.endpoint.clone(),
                delta_nll: delta,
                delta_ofv: 2.0 * delta,
            }
        })
        .collect();
    let mut keys: Vec<SharedKey> = b.shared.iter().map(shared_key).collect();
    for key in a.shared.iter().map(shared_key) {
        if !keys.contains(&key) {
            keys.push(key);
        }
    }
    let value = |terms: &[SharedTerm], key: SharedKey| {
        terms
            .iter()
            .filter(|t| shared_key(t) == key)
            .map(|t| t.nll)
            .sum::<f64>()
    };
    let shared: Vec<SharedDelta> = keys
        .iter()
        .map(|&key| {
            let delta = value(&a.shared, key) - value(&b.shared, key);
            SharedDelta {
                term: key.0,
                level: key.1,
                tier: key.2,
                delta_nll: delta,
                delta_ofv: 2.0 * delta,
            }
        })
        .collect();
    let delta_total = total_after - total_before;
    let sum_of_deltas = endpoints.iter().map(|e| e.delta_nll).sum::<f64>()
        + shared.iter().map(|s| s.delta_nll).sum::<f64>();
    let residual = delta_total - sum_of_deltas;
    // Each point's own bound, and the rounding of the differences and their sum.
    let bound = |p: &PopulationObjectiveDecomposition| {
        p.reconciliation
            .as_ref()
            .map_or(f64::INFINITY, |r| r.tolerance + r.residual.abs())
    };
    let magnitude = a.endpoints.iter().map(|e| e.data_nll.abs()).sum::<f64>()
        + b.endpoints.iter().map(|e| e.data_nll.abs()).sum::<f64>()
        + a.shared.iter().map(|t| t.nll.abs()).sum::<f64>()
        + b.shared.iter().map(|t| t.nll.abs()).sum::<f64>()
        + total_after.abs()
        + total_before.abs();
    let tolerance =
        bound(a) + bound(b) + 2.0 * gamma(endpoints.len() + shared.len() + 4) * magnitude;
    Transition {
        from,
        to,
        comparable: true,
        reason: None,
        delta_total_nll: Some(delta_total),
        delta_total_ofv: Some(2.0 * delta_total),
        endpoints,
        shared,
        sum_of_deltas: Some(sum_of_deltas),
        residual: Some(residual),
        tolerance: Some(tolerance),
        within_tolerance: Some(residual.abs() <= tolerance),
    }
}

/// The final point of a single-level fit: its closing evaluation, with the term its objective
/// added where it had one.
pub(crate) fn final_point(result: &crate::FitResult) -> Option<PointDecomposition> {
    let prior = result.population_prior.as_ref().map(|record| {
        (
            SharedTermKind::PopulationPrior,
            record.components.population_prior,
        )
    });
    let selection = result
        .entry_law
        .as_ref()
        .and_then(|record| record.selection.as_ref())
        .map(|parts| (SharedTermKind::SurvivalToEntry, -parts.survival_to_entry));
    single_level_point(&result.population_evaluation, prior.or(selection), true)
}

/// Closes a single-level fit's path at its result's closing evaluation.
pub(crate) fn close(
    decompositions: AcceptedDecompositions,
    result: &mut crate::FitResult,
    trace_kind: TraceKind,
) {
    let name = result.population_evaluation.objective_name.clone();
    let final_point = final_point(result);
    result.objective_decomposition = Some(Box::new(decompositions.finish(
        &name,
        trace_kind,
        final_point,
    )));
}

/// The declared objective decomposed at a fit's start, for a fitter that does not evaluate it
/// there itself (the joint-simultaneous step, a population search): one evaluation, under the
/// fit's marginal approximation, with the population prior's term where there is one.
pub(crate) fn initial_point_of(
    initial: &mantra_model::ExecutableModelPlan,
    population: &mantra_data::SegmentedPopulation,
    policy: &mantra_model::RuntimePolicy,
    config: &crate::FitConfig,
) -> Option<PointDecomposition> {
    let evaluation = mantra_engine::evaluate_population_with_approximation(
        initial,
        population,
        policy,
        config.marginal_approximation,
        None,
        None,
    )
    .ok()?;
    let prior = match crate::run_context::RunPopulationPrior::of(config, initial).ok()? {
        Some(prior) => Some((
            SharedTermKind::PopulationPrior,
            prior.value_at(initial).ok()?,
        )),
        None => None,
    };
    single_level_point(&evaluation, prior, true)
}

/// Closes the path of a fit that recorded no accepted points of the declared objective.
pub(crate) fn close_without_steps(
    initial: Option<PointDecomposition>,
    result: &mut crate::FitResult,
    trace_kind: TraceKind,
) {
    close(AcceptedDecompositions::new(initial), result, trace_kind);
}

/// A point from a population decomposition and its units' (named), with the prior's term.
pub(crate) fn point_of(
    population: Option<&PopulationObjectiveDecomposition>,
    units: Vec<(String, Option<&SubjectObjectiveDecomposition>)>,
    prior: Option<f64>,
    with_units: bool,
) -> Option<PointDecomposition> {
    let population = population?.clone();
    let mut names: Vec<&str> = units.iter().map(|(name, _)| name.as_str()).collect();
    names.sort_unstable();
    let unit_set = unit_set_digest(names);
    Some(PointDecomposition {
        population: with_added_term(
            population,
            prior.map(|value| (SharedTermKind::PopulationPrior, value)),
        ),
        units: if with_units {
            units
                .iter()
                .filter_map(|(name, d)| {
                    Some(UnitDecomposition {
                        unit: name.clone(),
                        decomposition: (*d)?.clone(),
                    })
                })
                .collect()
        } else {
            Vec::new()
        },
        unit_set,
    })
}

/// A point of an occasion-aware evaluation: its evaluated subjects.
pub(crate) fn occasion_point(
    evaluation: &mantra_engine::occasion_population::OccasionPopulationEvaluation,
    prior: Option<f64>,
    with_units: bool,
) -> Option<PointDecomposition> {
    use mantra_engine::occasion_population::OccasionSubjectOutcome;
    point_of(
        evaluation.objective_decomposition.as_deref(),
        evaluation
            .subjects
            .iter()
            .filter_map(|outcome| match outcome {
                OccasionSubjectOutcome::Evaluated(e) => {
                    Some((e.subject.0.clone(), e.objective_decomposition.as_deref()))
                }
                OccasionSubjectOutcome::Failed(_) => None,
            })
            .collect(),
        prior,
        with_units,
    )
}

/// One endpoint of the input against the endpoint of the other input with the same records.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ComparedEndpoint {
    pub endpoint: String,
    pub against_endpoint: String,
    /// The two endpoints score their records under different likelihood declarations.
    pub likelihood_differs: bool,
    pub data_nll: f64,
    pub against_data_nll: f64,
    /// `data_nll - against_data_nll`: negative where the input's term is lower.
    pub delta_nll: f64,
    pub delta_ofv: f64,
}

/// One shared term of either input against the other's.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ComparedShared {
    pub term: SharedTermKind,
    pub level: TermLevel,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tier: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nll: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub against_nll: Option<f64>,
    /// Absent where only one input has the term.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta_nll: Option<f64>,
}

/// Two population decompositions on the same records, term by term.
#[derive(Debug, Clone, PartialEq)]
pub struct PopulationComparison {
    pub endpoints: Vec<ComparedEndpoint>,
    pub shared: Vec<ComparedShared>,
    pub total_nll: f64,
    pub against_total_nll: f64,
}

/// The decomposition `a` against `b` (named `against` in a refusal): each endpoint of `a` beside
/// the one endpoint of `b` that scores the same records (by fingerprint), each shared term beside
/// its counterpart, and the totals. Refused, with the reason, where an endpoint carries no
/// fingerprint or has no single counterpart, or a side has no objective value. Whether the two are
/// values of one objective on one dataset is the caller's to check.
pub fn compare_populations(
    a: &PopulationObjectiveDecomposition,
    b: &PopulationObjectiveDecomposition,
    against: &str,
) -> std::result::Result<PopulationComparison, String> {
    let (Some(total_a), Some(total_b)) = (a.total_nll, b.total_nll) else {
        return Err("an input has no objective value".into());
    };
    let mut endpoints = Vec::new();
    let mut matched = vec![false; b.endpoints.len()];
    for endpoint in &a.endpoints {
        let Some(fingerprint) = &endpoint.fingerprint else {
            return Err(format!(
                "endpoint {} carries no fingerprint, so its records cannot be identified",
                endpoint.endpoint.0
            ));
        };
        let candidates: Vec<(usize, &EndpointContribution)> = b
            .endpoints
            .iter()
            .enumerate()
            .filter(|(_, other)| {
                other
                    .fingerprint
                    .as_ref()
                    .is_some_and(|f| f.records_digest == fingerprint.records_digest)
            })
            .collect();
        let [(index, other)] = candidates.as_slice() else {
            return Err(format!(
                "endpoint {} has {} counterpart(s) scoring the same records in {against}",
                endpoint.endpoint.0,
                candidates.len(),
            ));
        };
        matched[*index] = true;
        let delta = endpoint.data_nll - other.data_nll;
        endpoints.push(ComparedEndpoint {
            endpoint: endpoint.endpoint.0.clone(),
            against_endpoint: other.endpoint.0.clone(),
            likelihood_differs: other.fingerprint.as_ref().map(|f| &f.likelihood_digest)
                != Some(&fingerprint.likelihood_digest),
            data_nll: endpoint.data_nll,
            against_data_nll: other.data_nll,
            delta_nll: delta,
            delta_ofv: 2.0 * delta,
        });
    }
    if let Some(unmatched) = matched.iter().position(|m| !m) {
        return Err(format!(
            "endpoint {} of {against} has no counterpart scoring the same records",
            b.endpoints[unmatched].endpoint.0
        ));
    }
    let mut keys: Vec<SharedKey> = a.shared.iter().map(shared_key).collect();
    for key in b.shared.iter().map(shared_key) {
        if !keys.contains(&key) {
            keys.push(key);
        }
    }
    let value = |terms: &[SharedTerm], key: SharedKey| {
        let mine: Vec<f64> = terms
            .iter()
            .filter(|t| shared_key(t) == key)
            .map(|t| t.nll)
            .collect();
        (!mine.is_empty()).then(|| mine.iter().sum::<f64>())
    };
    let shared = keys
        .into_iter()
        .map(|key| {
            let (nll, against_nll) = (value(&a.shared, key), value(&b.shared, key));
            ComparedShared {
                term: key.0,
                level: key.1,
                tier: key.2,
                nll,
                against_nll,
                delta_nll: nll.zip(against_nll).map(|(x, y)| x - y),
            }
        })
        .collect();
    Ok(PopulationComparison {
        endpoints,
        shared,
        total_nll: total_a,
        against_total_nll: total_b,
    })
}
