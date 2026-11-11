//! Locating the crossings of a model event rule's threshold (issue #194, stage 4).
//!
//! A threshold trigger fires when a function of the compartment amounts crosses a number, in a
//! direction. The instant is a root of that function along the subject's flow, so it is located on
//! the flow and never sampled at a solver step: this module runs the subject's own value-only solve
//! with runtime probes on a uniform scan of its span, brackets each crossing between two probes,
//! and refines it by bisection against further probes. What a firing causes (the rule's events, and
//! every rule they trigger) changes the trajectory after it, so the crossings are found in time
//! order, each in a solve that already carries every earlier one.
//!
//! Each found firing becomes a runtime marker record of the solved subject and the threshold rule
//! is rewritten, in the plan the solves run, to a rule triggered by its marker: the nested solves
//! are ordinary solves of an ordinary plan with no threshold left in it, so nothing here recurses.
//!
//! The scan is a limit and the page says so: two crossings closer together than one scan cell are
//! not seen, and neither is a crossing within the first cell after a jump of the state. A crossing
//! whose rate is small against the function's scale, or a function that touches the threshold
//! without crossing it, is refused by name rather than located.

use std::collections::BTreeMap;

use mantra_data::{execution_order, EventKind, EventRecord, SubjectEvents};
use mantra_model::clocks::{AnchorSelect, TimeAnchor};
use mantra_model::model_events::{
    CompiledTrigger, CrossingDirection, EventValueSource, RecordSelect, RecordSelectName,
    RuleLifecycle,
};
use mantra_model::{
    DualNumber, ExecutableModelPlan, ForwardValue, GenericOdeSolverPolicy, SemanticId,
};
use mantra_types::{MantraError, Result};

use crate::derived_metrics::probe::{lower_probes_for_execution, AnalysisProbeSide};

/// The most firings one threshold rule may have in a subject.
const MAX_FIRINGS: usize = 1_000;
/// Bisection steps: the bracket of a cell is halved this many times.
const BISECTIONS: usize = 60;

/// The marker series a threshold rule's firings are recorded under in a nested solve.
pub(crate) const MARKER_PREFIX: &str = "__threshold::";

pub(crate) fn marker_series(position: usize) -> String {
    format!("{MARKER_PREFIX}{position}")
}

/// The located firings of every threshold rule of `plan`, by rule position (empty for a rule that
/// is not triggered by a threshold).
pub(crate) fn locate_thresholds(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    fixed: &BTreeMap<SemanticId, ForwardValue>,
    random: &BTreeMap<SemanticId, ForwardValue>,
    solver: GenericOdeSolverPolicy,
) -> Result<Vec<Vec<f64>>> {
    // The located instants are stops of the solve that carries them: they are found to a tolerance
    // well inside the caller's (a crossing found to the solver's own tolerance would put the
    // events that follow it that far from where the state is at the threshold).
    let solver = {
        let mut tight = solver;
        tight.tolerances.rtol = tight.tolerances.rtol.min(1e-10);
        tight.tolerances.atol = tight.tolerances.atol.min(1e-13);
        tight
    };
    let rules = &plan.model_events.rules;
    let mut found: Vec<Vec<f64>> = vec![Vec::new(); rules.len()];
    let thresholds: Vec<usize> = rules
        .iter()
        .enumerate()
        .filter(|(_, rule)| matches!(rule.trigger, CompiledTrigger::Threshold { .. }))
        .map(|(index, _)| index)
        .collect();
    if thresholds.is_empty() {
        return Ok(found);
    }
    let start = subject.state_start();
    let last = subject
        .events
        .iter()
        .filter(|record| !matches!(record.event, EventKind::AnalysisProbe { .. }))
        .map(|record| record.time)
        .fold(f64::NEG_INFINITY, f64::max);
    if !(last > start) {
        return Ok(found);
    }
    // The plan the nested solves run: every threshold rule triggered by its own marker.
    let mut nested = plan.clone();
    for &position in &thresholds {
        nested.model_events.rules[position].trigger = CompiledTrigger::Record {
            anchor: TimeAnchor::Marker {
                series: marker_series(position),
            },
            select: RecordSelect::Named(RecordSelectName::Each),
        };
    }
    let endpoint = plan
        .endpoints
        .first()
        .map(|endpoint| endpoint.id.clone())
        .ok_or_else(|| MantraError::Validation("a threshold needs an endpoint to probe".into()))?;
    let resolution = thresholds
        .iter()
        .map(|&position| match &rules[position].trigger {
            CompiledTrigger::Threshold { resolution, .. } => *resolution as usize,
            _ => unreachable!(),
        })
        .max()
        .unwrap_or(256);
    let span = last - start;
    let grid: Vec<f64> = (1..=resolution)
        .map(|j| start + span * (j as f64) / (resolution as f64))
        .collect();
    let readers: Vec<Reader<'_>> = thresholds
        .iter()
        .map(|&position| Reader::new(plan, position, fixed, random))
        .collect::<Result<_>>()?;
    // Whether each threshold rule is armed, and the time it scans from.
    let mut armed: BTreeMap<usize, bool> = BTreeMap::new();
    let mut scan_from: BTreeMap<usize, f64> = BTreeMap::new();
    let mut total = 0usize;
    loop {
        let probes = probe(
            &nested, subject, &endpoint, &found, &grid, solver, fixed, random,
        )?;
        // The earliest unseen crossing of any threshold rule on this trajectory.
        let mut earliest: Option<(f64, f64, usize)> = None;
        for reader in &readers {
            let position = reader.position;
            let from = scan_from
                .get(&position)
                .copied()
                .unwrap_or(f64::NEG_INFINITY);
            let samples: Vec<(f64, f64)> = probes
                .iter()
                .filter(|(time, _)| *time > from)
                .map(|(time, state)| Ok((*time, reader.signed(state)?)))
                .collect::<Result<_>>()?;
            let scale = samples
                .iter()
                .map(|(_, s)| s.abs())
                .fold(reader.threshold_scale, f64::max);
            let is_armed = armed
                .entry(position)
                .or_insert_with(|| samples.first().is_none_or(|(_, s)| reader.before_side(*s)));
            if let Some((a, b)) = reader.next_bracket(&samples, is_armed, scale)? {
                if earliest.is_none_or(|(ta, _, _)| a < ta) {
                    earliest = Some((a, b, position));
                }
            }
        }
        let Some((a, b, position)) = earliest else {
            return Ok(found);
        };
        let reader = readers
            .iter()
            .find(|reader| reader.position == position)
            .expect("a reader of this rule");
        let root = refine(
            &nested, subject, &endpoint, &found, solver, fixed, random, reader, a, b,
        )?;
        // A function that jumps across the threshold at a record is discontinuous there, not
        // crossing: the located instant is the record's own.
        if let Some(record) = subject.events.iter().find(|record| {
            !matches!(
                record.event,
                EventKind::AnalysisProbe { .. } | EventKind::SeriesEvent { .. }
            ) && (record.time - root).abs() <= 1e-9 * (1.0 + root.abs())
        }) {
            return Err(MantraError::Unsupported(format!(
                "subject {}: model event rule {}: the function crosses the threshold at {root}, \
                 the time of the record at source row {}: it jumps there, which is a discontinuity \
                 and not a crossing (issue #194)",
                subject.subject.0, plan.model_events.rules[position].id.0, record.source_row
            )));
        }
        // Transversality: a rate that vanishes against the function's scale is refused.
        let h = 1e-6 * span;
        let around = probe_times(
            &nested,
            subject,
            &endpoint,
            &found,
            &[root - h, root + h],
            solver,
            fixed,
            random,
        )?;
        let rate = (reader.signed(&around[1].1)? - reader.signed(&around[0].1)?) / (2.0 * h);
        let scale = reader.threshold_scale.max(1e-300);
        if !(rate.abs() * span > 1e-6 * scale) {
            return Err(MantraError::Unsupported(format!(
                "subject {}: model event rule {}: the crossing at {root} is tangential (its rate \
                 {rate:e} is small against the function's scale); a tangential crossing's time \
                 does not move smoothly with the parameters, so it is refused (issue #194)",
                subject.subject.0, plan.model_events.rules[position].id.0
            )));
        }
        found[position].push(root);
        total += 1;
        if found[position].len() > MAX_FIRINGS || total > 10 * MAX_FIRINGS {
            return Err(MantraError::Unsupported(format!(
                "subject {}: model event rule {} fired more than {MAX_FIRINGS} times (issue #194)",
                subject.subject.0, plan.model_events.rules[position].id.0
            )));
        }
        armed.insert(position, false);
        scan_from.insert(position, root);
        if rules[position].lifecycle == RuleLifecycle::Once {
            // A rule that fires once is done; keep it from being scanned again.
            scan_from.insert(position, f64::INFINITY);
        }
    }
}

/// What a threshold rule reads of a state: its signed distance from the threshold.
struct Reader<'a> {
    plan: &'a ExecutableModelPlan,
    position: usize,
    fixed: &'a BTreeMap<SemanticId, ForwardValue>,
    random: &'a BTreeMap<SemanticId, ForwardValue>,
    expression: &'a mantra_model::Expression,
    threshold: f64,
    /// A magnitude to judge "small" against.
    threshold_scale: f64,
    direction: CrossingDirection,
    hysteresis: f64,
}

impl<'a> Reader<'a> {
    fn new(
        plan: &'a ExecutableModelPlan,
        position: usize,
        fixed: &'a BTreeMap<SemanticId, ForwardValue>,
        random: &'a BTreeMap<SemanticId, ForwardValue>,
    ) -> Result<Self> {
        let CompiledTrigger::Threshold {
            expression,
            threshold,
            direction,
            hysteresis,
            ..
        } = &plan.model_events.rules[position].trigger
        else {
            unreachable!("a threshold rule")
        };
        let threshold_value = match threshold {
            EventValueSource::Literal { value } => *value,
            EventValueSource::Individual { id } => plan
                .evaluate_individual_with_state(id, fixed, random, &BTreeMap::new())?
                .value(),
        };
        Ok(Self {
            plan,
            position,
            fixed,
            random,
            expression,
            threshold: threshold_value,
            threshold_scale: threshold_value.abs().max(1e-12),
            direction: *direction,
            hysteresis: *hysteresis,
        })
    }

    /// `expression(state) - threshold`, positive above the threshold.
    fn signed(&self, state: &[f64]) -> Result<f64> {
        let named: BTreeMap<SemanticId, ForwardValue> = self
            .plan
            .kernel
            .compartment_names()
            .into_iter()
            .map(SemanticId)
            .zip(state.iter().map(|v| ForwardValue::constant(*v, 0)))
            .collect();
        let value = self
            .plan
            .evaluate_expression_with_state(self.expression, self.fixed, self.random, &named)?
            .value();
        Ok(value - self.threshold)
    }

    /// Whether a signed value is on the side a firing is approached from.
    fn before_side(&self, signed: f64) -> bool {
        match self.direction {
            CrossingDirection::Rising => signed < 0.0,
            CrossingDirection::Falling => signed > 0.0,
        }
    }

    /// The first pair of consecutive samples that brackets an armed crossing, rearming on the way
    /// when the function has moved back past the threshold by the hysteresis. A function that
    /// touches the threshold without crossing it is refused by name.
    fn next_bracket(
        &self,
        samples: &[(f64, f64)],
        armed: &mut bool,
        scale: f64,
    ) -> Result<Option<(f64, f64)>> {
        let signed_direction = match self.direction {
            CrossingDirection::Rising => 1.0,
            CrossingDirection::Falling => -1.0,
        };
        if *armed {
            if let Some(near) = grazes(samples, signed_direction) {
                return Err(MantraError::Unsupported(format!(
                    "model event rule {}: the function reaches the threshold and turns back within \
                     one scan cell near {near}: a graze is a pair of crossings closer than the scan \
                     resolves and is refused (raise `resolution`, or move the threshold) (issue \
                     #194)",
                    self.plan.model_events.rules[self.position].id.0
                )));
            }
        }
        for window in samples.windows(2) {
            let (ta, a) = window[0];
            let (tb, b) = window[1];
            let (a, b) = (a * signed_direction, b * signed_direction);
            if !*armed {
                // Rearm once the function is back past the threshold by the hysteresis.
                if b <= -self.hysteresis && a <= -self.hysteresis {
                    *armed = true;
                } else if b <= -self.hysteresis {
                    *armed = true;
                }
                continue;
            }
            if a < 0.0 && b >= 0.0 {
                return Ok(Some((ta, tb)));
            }
            // A touch: a local extremum within rounding of the threshold, never crossing it.
            if a < 0.0 && b < 0.0 && b.abs() <= 1e-9 * scale {
                return Err(MantraError::Unsupported(format!(
                    "model event rule {}: the function touches the threshold at about {tb} without \
                     crossing it; a tangential crossing is refused (issue #194)",
                    self.plan.model_events.rules[self.position].id.0
                )));
            }
        }
        Ok(None)
    }
}

/// The nested subject: `subject`, a marker at each found firing of every threshold rule, and the
/// probes at `times`.
fn nested_subject(
    subject: &SubjectEvents,
    endpoint: &SemanticId,
    found: &[Vec<f64>],
    times: &[f64],
) -> SubjectEvents {
    let mut events = subject.events.clone();
    let mut row = events
        .iter()
        .map(|record| record.source_row)
        .max()
        .map_or(0, |max| max + 1)
        + times.len()
        + 1;
    for (position, firings) in found.iter().enumerate() {
        for time in firings {
            events.push(EventRecord {
                nominal_time: None,
                endpoint: None,
                subject: subject.subject.clone(),
                time: *time,
                order: Some(i32::MIN + 1),
                source_row: row,
                event: EventKind::SeriesEvent {
                    series: marker_series(position),
                    value: None,
                    missing: None,
                },
            });
            row += 1;
        }
    }
    events.sort_by(execution_order);
    let with_markers = SubjectEvents {
        subject: subject.subject.clone(),
        events,
    };
    let probes: Vec<(f64, AnalysisProbeSide)> = times
        .iter()
        .map(|time| (*time, AnalysisProbeSide::After))
        .collect();
    lower_probes_for_execution(&with_markers, endpoint, &probes)
}

/// The state at each of `times` (ascending) on the trajectory that carries the found firings.
#[allow(clippy::too_many_arguments)]
fn probe_times(
    nested: &ExecutableModelPlan,
    subject: &SubjectEvents,
    endpoint: &SemanticId,
    found: &[Vec<f64>],
    times: &[f64],
    solver: GenericOdeSolverPolicy,
    fixed: &BTreeMap<SemanticId, ForwardValue>,
    random: &BTreeMap<SemanticId, ForwardValue>,
) -> Result<Vec<(f64, Vec<f64>)>> {
    let solved = nested_subject(subject, endpoint, found, times);
    let mut sink = Vec::new();
    crate::ode::simulate_subject_ode_forward_integrating(
        nested,
        &solved,
        fixed,
        random,
        true,
        solver,
        Some(&mut sink),
        None,
    )?;
    sink.into_iter()
        .map(|point| {
            point
                .state
                .map(|state| (point.time, state))
                .ok_or_else(|| MantraError::Unsupported("a probe carried no state".into()))
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn probe(
    nested: &ExecutableModelPlan,
    subject: &SubjectEvents,
    endpoint: &SemanticId,
    found: &[Vec<f64>],
    grid: &[f64],
    solver: GenericOdeSolverPolicy,
    fixed: &BTreeMap<SemanticId, ForwardValue>,
    random: &BTreeMap<SemanticId, ForwardValue>,
) -> Result<Vec<(f64, Vec<f64>)>> {
    probe_times(
        nested, subject, endpoint, found, grid, solver, fixed, random,
    )
}

/// The root between `a` and `b` (the function has opposite signs there), by bisection.
#[allow(clippy::too_many_arguments)]
fn refine(
    nested: &ExecutableModelPlan,
    subject: &SubjectEvents,
    endpoint: &SemanticId,
    found: &[Vec<f64>],
    solver: GenericOdeSolverPolicy,
    fixed: &BTreeMap<SemanticId, ForwardValue>,
    random: &BTreeMap<SemanticId, ForwardValue>,
    reader: &Reader<'_>,
    mut a: f64,
    mut b: f64,
) -> Result<f64> {
    let direction = match reader.direction {
        CrossingDirection::Rising => 1.0,
        CrossingDirection::Falling => -1.0,
    };
    for _ in 0..BISECTIONS {
        let middle = 0.5 * (a + b);
        if middle <= a || middle >= b {
            break;
        }
        let at = probe_times(
            nested,
            subject,
            endpoint,
            found,
            &[middle],
            solver,
            fixed,
            random,
        )?;
        let signed = reader.signed(&at[0].1)? * direction;
        if signed < 0.0 {
            a = middle;
        } else {
            b = middle;
        }
        if (b - a) <= 1e-13 * (1.0 + b.abs()) {
            break;
        }
    }
    Ok(0.5 * (a + b))
}

#[allow(dead_code)]
fn unused(_: AnchorSelect) {}

/// Where, if anywhere, the signed samples approach the threshold from the near side and turn back
/// within a cell: three consecutive samples on the near side that bend towards the threshold and
/// whose parabola reaches it. A pair of samples sees no sign change there, so it is refused by name.
fn grazes(samples: &[(f64, f64)], signed_direction: f64) -> Option<f64> {
    for triple in samples.windows(3) {
        let (a, b, c) = (
            triple[0].1 * signed_direction,
            triple[1].1 * signed_direction,
            triple[2].1 * signed_direction,
        );
        let curvature = a - 2.0 * b + c;
        if a < 0.0 && b < 0.0 && c < 0.0 && b > a && b > c && curvature < 0.0 {
            let vertex = b - (c - a) * (c - a) / (8.0 * curvature);
            if vertex >= 0.0 {
                return Some(triple[1].0);
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::grazes;

    /// `s(t) = peak - (t - at)^2` sampled every `step`.
    fn parabola(peak: f64, at: f64, step: f64, count: usize) -> Vec<(f64, f64)> {
        (0..count)
            .map(|j| {
                let t = j as f64 * step;
                (t, peak - (t - at) * (t - at))
            })
            .collect()
    }

    #[test]
    fn a_peak_that_reaches_the_threshold_between_samples_is_a_graze() {
        // The samples all lie below the threshold (zero) and the parabola's top is above it.
        let samples = parabola(0.01, 1.2, 0.5, 6);
        assert!(samples.iter().all(|(_, s)| *s < 0.0));
        let near = grazes(&samples, 1.0).expect("a graze");
        assert!((near - 1.0).abs() < 1e-12, "{near}");
    }

    #[test]
    fn a_peak_that_stays_below_the_threshold_is_not() {
        assert!(grazes(&parabola(-0.01, 1.2, 0.5, 6), 1.0).is_none());
    }

    #[test]
    fn a_falling_rule_reads_the_signs_the_other_way() {
        let flipped: Vec<(f64, f64)> = parabola(0.01, 1.2, 0.5, 6)
            .into_iter()
            .map(|(t, s)| (t, -s))
            .collect();
        assert!(grazes(&flipped, -1.0).is_some());
        assert!(grazes(&flipped, 1.0).is_none());
    }
}
