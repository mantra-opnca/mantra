//! The generation loop every search algorithm runs under (issue #306): propose, evaluate in
//! parallel, archive, update, test the stops. The loop owns the budget, the archive, the
//! failure accounting and the stop tests, so neither algorithm can renew a budget, rank a failed
//! candidate or stop on a test of its own.

use std::collections::BTreeMap;

use mantra_types::Result;

use super::candidate::{ranked, Candidate, FailureReason, Origin, Outcome, Work};
use super::objective::{Evaluation, SearchObjective};
use super::report::{GenerationRecord, SearchStop};
use super::request::SearchStops;
use super::space::SearchSpace;
use super::streams::Streams;

/// A candidate an algorithm proposes.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Proposed {
    pub point: Vec<f64>,
    pub origin: Origin,
    /// The box policy mirrored the point into the box.
    pub reflected: bool,
    /// Redraws the box policy took.
    pub redraws: usize,
    /// Still outside the box after its redraws: not evaluated.
    pub outside: bool,
    /// The worker of a cooperative search (issue #453) that proposes it.
    pub worker: Option<usize>,
}

impl Proposed {
    pub(crate) fn at(point: Vec<f64>, origin: Origin) -> Self {
        Self {
            point,
            origin,
            reflected: false,
            redraws: 0,
            outside: false,
            worker: None,
        }
    }
}

/// What an algorithm's update made of a generation.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct Observation {
    /// Why the update was refused, if it was; the algorithm's state is then unchanged.
    pub refused: Option<String>,
    pub operators: BTreeMap<String, f64>,
}

/// The state a search shares between its runs: the archive of every candidate, the budget and
/// the streams of the run under way.
pub(crate) struct SearchContext<'a> {
    pub space: &'a SearchSpace,
    pub streams: Streams,
    pub archive: Vec<Candidate>,
    /// The archive index of the best finite candidate so far.
    pub best_ever: Option<usize>,
    /// Evaluations charged so far, over the whole search.
    pub spent: usize,
    pub total_budget: usize,
    pub pilot: Option<usize>,
    pub restart: usize,
    pub generations: Vec<GenerationRecord>,
    pub record_steps: bool,
    pub steps: Vec<serde_json::Value>,
    pub threads: Option<usize>,
}

impl SearchContext<'_> {
    pub(crate) fn best_ever_value(&self) -> Option<f64> {
        self.best_ever.and_then(|index| self.archive[index].value())
    }

    pub(crate) fn best_ever_point(&self) -> Option<&[f64]> {
        self.best_ever
            .map(|index| self.archive[index].point.as_slice())
    }

    /// The finite candidates of the whole search, in archive order.
    pub(crate) fn finite(&self) -> impl Iterator<Item = &Candidate> {
        self.archive.iter().filter(|c| c.value().is_some())
    }
}

/// A search algorithm under the loop.
pub(crate) trait Algorithm {
    /// The candidates of `generation` of the current run.
    fn propose(&mut self, context: &SearchContext<'_>, generation: usize) -> Result<Vec<Proposed>>;
    /// Updates from `generation`'s candidates, `context.archive[first..]`.
    fn observe(
        &mut self,
        context: &mut SearchContext<'_>,
        generation: usize,
        first: usize,
    ) -> Result<Observation>;
    /// The step the `sigma_collapsed` test reads, in chart units.
    fn step(&self) -> Option<f64>;
    /// Starts a new run, if the algorithm declares restarts and has one left.
    fn restart(&mut self, context: &mut SearchContext<'_>) -> Result<bool>;
    /// Whether the algorithm declares restarts at all.
    fn declares_restarts(&self) -> bool;
}

/// How a run ended: the final stop, and each run's own.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct RunEnd {
    pub stop: SearchStop,
    pub run_stops: Vec<SearchStop>,
}

impl RunEnd {
    /// The owner's rule (issue #306): a search ends as a converged fit when it ended on a declared
    /// stop test (or ran out of restarts after one), never on budget, refusal or failure.
    pub(crate) fn converged(&self) -> bool {
        match self.stop {
            SearchStop::RestartBudgetExhausted => self
                .run_stops
                .last()
                .is_some_and(|stop| stop.is_declared_stop_test()),
            stop => stop.is_declared_stop_test(),
        }
    }
}

fn not_evaluated() -> Evaluation {
    Evaluation {
        outcome: Outcome::Failed {
            reason: FailureReason::OutsideBoxAfterRedraws,
            detail: "outside the box after the declared redraws".into(),
            unconverged_blocks: Vec::new(),
        },
        work: Work::default(),
    }
}

fn mean_pairwise_distance(space: &SearchSpace, points: &[&[f64]]) -> Option<f64> {
    if points.len() < 2 {
        return None;
    }
    let mut total = 0.0;
    let mut pairs = 0usize;
    for i in 0..points.len() {
        for j in i + 1..points.len() {
            total += space.distance(points[i], points[j]);
            pairs += 1;
        }
    }
    Some(total / pairs as f64)
}

/// Live status of a generation (issue #417): read from its record, reaching no result.
fn generation_reported(record: &GenerationRecord) {
    mantra_exec::progress::search(&mantra_exec::progress::SearchEvent::Generation {
        restart: record.restart,
        generation: record.generation,
        best: record.best.unwrap_or(f64::NAN),
        best_ever: record.best_ever.unwrap_or(f64::NAN),
        finite: record.finite,
        failed: record.failed.values().sum(),
    });
}

/// Live status of a run's stop (issue #417), by its report's label.
fn run_stopped(context: &SearchContext<'_>, stop: SearchStop) {
    mantra_exec::progress::search(&mantra_exec::progress::SearchEvent::RunStopped {
        restart: context.restart,
        reason: stop.label(),
    });
}

/// Runs `algorithm` until a stop, charging at most `run_budget` evaluations from what is left of
/// the search's budget.
pub(crate) fn drive(
    algorithm: &mut dyn Algorithm,
    objective: &dyn SearchObjective,
    context: &mut SearchContext<'_>,
    stops: &SearchStops,
    run_budget: usize,
) -> Result<RunEnd> {
    let run_end = (context.spent + run_budget).min(context.total_budget);
    let mut generation = 0usize;
    let mut window: Vec<Option<f64>> = Vec::new();
    let mut refusals = 0usize;
    let mut run_stops = Vec::new();
    loop {
        let remaining = run_end - context.spent;
        if remaining == 0 {
            run_stopped(context, SearchStop::BudgetExhausted);
            run_stops.push(SearchStop::BudgetExhausted);
            return Ok(RunEnd {
                stop: SearchStop::BudgetExhausted,
                run_stops,
            });
        }
        let mut proposed = algorithm.propose(context, generation)?;
        // The budget counts evaluations: a generation that would overrun it is cut to the
        // candidates that fit, which are evaluated and archived, and the run ends.
        let mut partial = false;
        let mut evaluable = 0usize;
        for (index, candidate) in proposed.iter().enumerate() {
            if !candidate.outside {
                evaluable += 1;
                if evaluable > remaining {
                    proposed.truncate(index);
                    partial = true;
                    break;
                }
            }
        }
        // Proven scale profiling (issue #306, stage 6), where the search declares it: a sampled
        // candidate is scored, and archived, at its profiled point, mirrored into the box.
        let profiled = |candidate: &Proposed| {
            let sampled = matches!(
                candidate.origin,
                Origin::Initial | Origin::Offspring | Origin::Immigrant | Origin::PilotInitial
            );
            sampled
                .then(|| objective.profile(&candidate.point))
                .flatten()
                .map(|mut point| {
                    super::box_policy::reflect_point(
                        &mut point,
                        &context.space.low,
                        &context.space.high,
                    );
                    point
                })
        };
        let evaluate = |index: usize| {
            let candidate = &proposed[index];
            if candidate.outside {
                return (None, not_evaluated());
            }
            let profiled = profiled(candidate);
            let evaluation = objective.evaluate(profiled.as_deref().unwrap_or(&candidate.point));
            (profiled, evaluation)
        };
        // The search's first candidate is evaluated alone, so that every subject's execution
        // streams are built once before candidates run side by side (two passes building one
        // subject's stream at once both build it). An execution detail: no value changes.
        let warm = (context.archive.is_empty() && !proposed.is_empty()).then(|| evaluate(0));
        let skip = usize::from(warm.is_some());
        let rest = if objective.evaluates_together() {
            let rest = &proposed[skip..];
            mantra_exec::scope(context.threads, || {
                let profiled: Vec<Option<Vec<f64>>> = rest
                    .iter()
                    .map(|c| (!c.outside).then(|| profiled(c)).flatten())
                    .collect();
                let inside = rest.iter().zip(&profiled).filter(|(c, _)| !c.outside);
                let points: Vec<Vec<f64>> = inside
                    .map(|(c, profiled)| profiled.as_ref().unwrap_or(&c.point).clone())
                    .collect();
                let mut evaluations = objective.evaluate_together(&points)?.into_iter();
                let evaluation = |candidate: &Proposed| match candidate.outside {
                    true => not_evaluated(),
                    false => evaluations.next().expect("one per point"),
                };
                let evaluated: Vec<Evaluation> = rest.iter().map(evaluation).collect();
                Ok::<_, mantra_types::MantraError>(profiled.into_iter().zip(evaluated).collect())
            })??
        } else {
            mantra_exec::map_outer(
                mantra_exec::Axis::Candidate,
                context.threads,
                proposed.len() - skip,
                |index| evaluate(index + skip),
            )?
        };
        let evaluations: Vec<(Option<Vec<f64>>, Evaluation)> =
            warm.into_iter().chain(rest).collect();
        let first = context.archive.len();
        let mut record = GenerationRecord {
            pilot: context.pilot,
            restart: context.restart,
            generation,
            requested: proposed.len(),
            evaluated: 0,
            finite: 0,
            failed: BTreeMap::new(),
            reflected: 0,
            redraws: 0,
            refused: None,
            best: None,
            best_ever: None,
            step: None,
            diversity: None,
            operators: BTreeMap::new(),
        };
        let mut profiled_count = 0usize;
        for (mut candidate, (profiled, evaluation)) in proposed.into_iter().zip(evaluations) {
            if let Some(point) = profiled {
                candidate.point = point;
                profiled_count += 1;
            }
            if evaluation.work.evaluated {
                record.evaluated += 1;
                context.spent += 1;
            }
            record.reflected += usize::from(candidate.reflected);
            record.redraws += candidate.redraws;
            match &evaluation.outcome {
                Outcome::Finite { value } => {
                    record.finite += 1;
                    record.best = Some(record.best.map_or(*value, |best: f64| best.min(*value)));
                }
                Outcome::Failed { reason, .. } => {
                    *record.failed.entry(reason.label().to_string()).or_default() += 1;
                }
            }
            let id = context.archive.len() as u64;
            context.archive.push(Candidate {
                id,
                pilot: context.pilot,
                worker: candidate.worker,
                restart: context.restart,
                generation,
                origin: candidate.origin,
                point: candidate.point,
                outcome: evaluation.outcome,
                work: evaluation.work,
            });
            let index = context.archive.len() - 1;
            let better = match (context.best_ever_value(), context.archive[index].value()) {
                (_, None) => false,
                (None, Some(_)) => true,
                // Ties go to the earlier candidate.
                (Some(best), Some(value)) => value < best,
            };
            if better {
                context.best_ever = Some(index);
            }
        }
        record.best_ever = context.best_ever_value();
        let finite_points: Vec<&[f64]> = context.archive[first..]
            .iter()
            .filter(|c| c.value().is_some())
            .map(|c| c.point.as_slice())
            .collect();
        record.diversity = mean_pairwise_distance(context.space, &finite_points);
        if partial {
            generation_reported(&record);
            context.generations.push(record);
            run_stopped(context, SearchStop::BudgetExhausted);
            run_stops.push(SearchStop::BudgetExhausted);
            return Ok(RunEnd {
                stop: SearchStop::BudgetExhausted,
                run_stops,
            });
        }
        let observation = algorithm.observe(context, generation, first)?;
        record.step = algorithm.step();
        record.operators = observation.operators;
        if profiled_count > 0 {
            record
                .operators
                .insert("scale_profiled".into(), profiled_count as f64);
        }
        if let Some(reason) = observation.refused {
            record.refused = Some(reason);
            refusals += 1;
        } else {
            refusals = 0;
        }
        window.push(record.best);
        if window.len() > stops.flat_window {
            window.remove(0);
        }
        let flat = window.len() == stops.flat_window && window.iter().all(Option::is_some) && {
            let values: Vec<f64> = window.iter().flatten().copied().collect();
            let max = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let min = values.iter().copied().fold(f64::INFINITY, f64::min);
            max - min <= stops.flat_resolution
        };
        generation_reported(&record);
        context.generations.push(record);
        generation += 1;
        let local = if refusals >= stops.max_consecutive_refusals {
            Some(SearchStop::InsufficientFiniteCandidates)
        } else if algorithm
            .step()
            .is_some_and(|step| step < stops.sigma_tolerance)
        {
            Some(SearchStop::SigmaCollapsed)
        } else if flat {
            Some(SearchStop::ObjectiveFlat)
        } else {
            None
        };
        if let Some(stop) = local {
            run_stopped(context, stop);
            run_stops.push(stop);
            // A restart is only taken while budget is left; a run that ends on its own test with
            // nothing left to spend ends the search on that test.
            if run_end > context.spent && algorithm.restart(context)? {
                generation = 0;
                window.clear();
                refusals = 0;
                continue;
            }
            let stop = if algorithm.declares_restarts()
                && stop.is_declared_stop_test()
                && run_end > context.spent
            {
                SearchStop::RestartBudgetExhausted
            } else {
                stop
            };
            return Ok(RunEnd { stop, run_stops });
        }
    }
}

/// The generation's candidates in rank order, as archive indices.
pub(crate) fn ranked_generation(context: &SearchContext<'_>, first: usize) -> Vec<usize> {
    ranked(&context.archive[first..])
        .into_iter()
        .map(|index| first + index)
        .collect()
}
