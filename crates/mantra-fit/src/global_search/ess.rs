//! Enhanced scatter search, eSS (issue #418): an experimental population search, opt-in only.
//!
//! The scatter search of Egea, Martí and Banga (2010) as pyscat 0.1.0 implements it (the reference
//! the issue's measurement ran): a reference set of `refset_size` members built from scored diverse
//! points, half the best and half drawn from the rest; each iteration combines every ordered pair of
//! members in a hyper-rectangle biased towards the better one (Egea, Balsa-Canto, García and Banga
//! 2009), keeps each member's best child, follows an improving child beyond its parent while it
//! keeps improving ("go beyond"), starts a local fit from the best point at iteration
//! `local.first_after` and then every `local.every` iterations from the children ranked by quality
//! and distance to earlier local solutions, replaces a member by its best child where that is
//! lower, and replaces a member stuck for more than `stagnation` iterations, or closer than
//! `proximity` to a better one, by a random point.
//!
//! Under the generation loop each phase of an iteration is one generation: every candidate is
//! scored cold by the fit's objective, and a candidate that cannot be scored is a failed candidate
//! that never becomes a member, a child or a local start. A local fit runs as the request's local
//! optimizer from a point of the search, and its end point is scored cold like every other
//! candidate (`local_solution`). Departures from pyscat, each declared: the diverse points are
//! scrambled Sobol' points, not independent uniforms; a random point that fails is not redrawn
//! (the member it would replace stays, its stagnation count reset); a too-close member is replaced
//! once per iteration, not until no pair is too close. The search declares no stop test: it ends
//! on its evaluation budget, and its result is the request's polish.

use mantra_types::{MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::candidate::Origin;
use super::driver::{Algorithm, Observation, Proposed, SearchContext};
use super::request::{EssSpec, EssWorkerSpec};
use super::space::SearchSpace;
use super::streams::Streams;

/// What a local fit from a point of the search returned.
#[derive(Debug, Clone, PartialEq)]
pub struct LocalSolve {
    /// The fit's end point in the search's coordinates, where it returned one.
    pub point: Option<Vec<f64>>,
    /// The fit's own objective at its end point.
    pub objective: Option<f64>,
    pub converged: bool,
    pub iterations: usize,
    /// Why the fit returned no point.
    pub failure: Option<String>,
}

impl LocalSolve {
    /// A fit that returned no point, with why.
    pub(super) fn failed(failure: String) -> Self {
        Self {
            point: None,
            objective: None,
            converged: false,
            iterations: 0,
            failure: Some(super::objective::truncate(failure)),
        }
    }
}

/// A local optimizer the search runs from its points (`EssSpec::local`).
pub trait LocalSolver: Sync {
    fn solve(&self, start: &[f64]) -> LocalSolve;
    /// The optimizer's name, as the report carries it.
    fn name(&self) -> String;
}

/// One local fit of the search.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct LocalSearchRecord {
    /// The worker that ran it, in a cooperative search (issue #453).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worker: Option<usize>,
    /// The eSS iteration it ran in.
    pub iteration: usize,
    /// `best_ever` (the first local search) or `best_child` (later ones).
    pub start_kind: String,
    pub start: Vec<f64>,
    pub optimizer: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub end: Option<Vec<f64>>,
    /// The local fit's own objective at its end point; the archive holds the cold score.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fit_objective: Option<f64>,
    pub converged: bool,
    pub iterations: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure: Option<String>,
    /// The archive id of the end point's cold score.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub candidate: Option<u64>,
}

#[derive(Debug, Clone, PartialEq)]
struct Member {
    point: Vec<f64>,
    value: f64,
    stuck: usize,
    /// The one member solutions from other workers enter by (issue #453).
    cooperative: bool,
}

#[derive(Debug, Clone, PartialEq)]
struct Child {
    point: Vec<f64>,
    value: f64,
}

/// A member's go-beyond walk: the last improving child and the point it improved on.
#[derive(Debug, Clone, PartialEq)]
struct Walk {
    parent: Vec<f64>,
    child: Vec<f64>,
    child_value: f64,
    factor: f64,
    improvement: usize,
}

/// What a proposal of the current generation is for.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Purpose {
    Diverse,
    Fill,
    Prune(usize),
    Combination(usize),
    GoBeyond(usize),
    Local(usize),
    Stagnation(usize),
}

pub(crate) struct Ess<'a> {
    spec: EssSpec,
    local: Option<&'a dyn LocalSolver>,
    diverse: Vec<Vec<f64>>,
    package_start: Option<Vec<f64>>,
    low: Vec<f64>,
    high: Vec<f64>,
    refset: Vec<Member>,
    iteration: usize,
    best_children: Vec<Option<Child>>,
    walks: Vec<Option<Walk>>,
    last_local: Option<usize>,
    local_solutions: Vec<Vec<f64>>,
    pub(crate) local_records: Vec<LocalSearchRecord>,
    pending: Vec<Purpose>,
    /// Step records for the oracle (`SearchOptions::record_steps`), moved to the context by the
    /// next update.
    steps: Vec<serde_json::Value>,
    /// Whether the refset has been built.
    built: bool,
    /// Phases of the current iteration still to run.
    next: Phase,
    pub(crate) iterations_completed: usize,
    /// The best point this search has scored, ties to the earlier.
    best: Option<(Vec<f64>, f64)>,
    /// What makes it a worker of a cooperative search (issue #453).
    worker: Option<Worker>,
}

struct Worker {
    index: usize,
    streams: Streams,
    /// The iteration it stops at, proposing nothing more until the next exchange moves it.
    pause_at: usize,
    /// The stagnation count of the cooperative member.
    stagnation: usize,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Phase {
    Prune,
    Combine,
    GoBeyond,
    Local,
    Update,
}

impl<'a> Ess<'a> {
    pub(crate) fn new(
        spec: &EssSpec,
        space: &SearchSpace,
        seed: u64,
        local: Option<&'a dyn LocalSolver>,
    ) -> Result<Self> {
        Self::build(spec, space, seed, 0, local)
    }

    /// Worker `index` of a cooperative search: its own diverse points and streams.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn worker(
        spec: &EssSpec,
        space: &SearchSpace,
        seed: u64,
        index: usize,
        streams: Streams,
        stagnation: usize,
        pause_at: usize,
        local: Option<&'a dyn LocalSolver>,
    ) -> Result<Self> {
        Ok(Self {
            worker: Some(Worker {
                index,
                streams,
                pause_at,
                stagnation,
            }),
            ..Self::build(spec, space, seed, index as u64, local)?
        })
    }

    fn build(
        spec: &EssSpec,
        space: &SearchSpace,
        seed: u64,
        replicate: u64,
        local: Option<&'a dyn LocalSolver>,
    ) -> Result<Self> {
        let n = space.dimension();
        if n > mantra_engine::sobol::MAX_DIMENSIONS {
            return Err(MantraError::Validation(format!(
                "global search: the Sobol' sequence covers at most {} dimensions; {n} are \
                 searched",
                mantra_engine::sobol::MAX_DIMENSIONS
            )));
        }
        if spec.local.is_some() && local.is_none() {
            return Err(MantraError::Validation(
                "global search: ess declares a local optimizer, but no local fit can run here \
                 (an analytic surface has no fit)"
                    .into(),
            ));
        }
        let sequence = mantra_engine::sobol::ScrambledSobol::new(n, seed, replicate, true)
            .map_err(|error| MantraError::Validation(error.to_string()))?;
        let diverse = (0..spec.diverse_points as u64)
            .map(|index| {
                let u = sequence.point(index);
                (0..n)
                    .map(|j| space.low[j] + u[j] * space.width(j))
                    .collect()
            })
            .collect();
        Ok(Self {
            spec: spec.clone(),
            local,
            diverse,
            package_start: spec.include_package_start.then(|| space.start.clone()),
            low: space.low.clone(),
            high: space.high.clone(),
            refset: Vec::new(),
            iteration: 0,
            best_children: Vec::new(),
            walks: Vec::new(),
            last_local: None,
            local_solutions: Vec::new(),
            local_records: Vec::new(),
            pending: Vec::new(),
            steps: Vec::new(),
            built: false,
            next: Phase::Prune,
            iterations_completed: 0,
            best: None,
            worker: None,
        })
    }

    fn streams<'c>(&'c self, context: &'c SearchContext<'_>) -> &'c Streams {
        self.worker
            .as_ref()
            .map_or(&context.streams, |worker| &worker.streams)
    }

    pub(super) fn best(&self) -> Option<(Vec<f64>, f64)> {
        self.best.clone()
    }

    pub(super) fn settings(&self) -> EssWorkerSpec {
        self.spec.settings()
    }

    pub(super) fn pause_at(&mut self, iteration: usize) {
        if let Some(worker) = &mut self.worker {
            worker.pause_at = iteration;
        }
    }

    /// Whether the next proposal may run a local fit.
    pub(super) fn may_fit_locally(&self) -> bool {
        self.local.is_some() && matches!(self.next, Phase::GoBeyond | Phase::Local)
    }

    /// Takes a solution another worker scored, unless this one has a lower point already: into the
    /// cooperative member, or in place of the worst one the first time.
    pub(super) fn receive(&mut self, point: &[f64], value: f64) -> bool {
        if self.best.as_ref().is_some_and(|best| best.1 <= value) {
            return false;
        }
        self.sort_refset();
        let labelled = self.refset.iter().position(|member| member.cooperative);
        let Some(slot) = labelled.or(self.refset.len().checked_sub(1)) else {
            return false;
        };
        self.refset[slot] = Member {
            point: point.to_vec(),
            value,
            stuck: 0,
            cooperative: true,
        };
        true
    }

    /// Takes another worker's strategy: the best members stay where the reference set shrinks,
    /// and random points fill it where it grows.
    pub(super) fn adopt(&mut self, settings: &EssWorkerSpec) {
        self.spec.take_settings(settings);
        self.sort_refset();
        self.refset.truncate(self.spec.refset_size);
        self.built = self.refset.len() == self.spec.refset_size;
    }

    fn random_point(
        &self,
        context: &SearchContext<'_>,
        generation: usize,
        index: usize,
    ) -> Vec<f64> {
        let u = self.streams(context).uniforms(
            context.restart,
            generation,
            index,
            "ess_random",
            self.low.len(),
        );
        (0..self.low.len())
            .map(|j| self.low[j] + u[j] * (self.high[j] - self.low[j]))
            .collect()
    }

    fn clip(&self, x: f64, j: usize) -> f64 {
        x.min(self.high[j]).max(self.low[j])
    }

    /// The hyper-rectangle of members `i` and `j` of the sorted refset (Egea et al. 2009,
    /// section 3.2), clipped to the box: `d = (x_j - x_i) / 2`, `alpha = 1` where `i` is the
    /// better, `beta = (|j - i| - 1) / (b - 2)`, corners `x_i - d (1 + alpha beta)` and
    /// `x_i + d (1 - alpha beta)`.
    pub(crate) fn hyper_rectangle(&self, i: usize, j: usize) -> (Vec<f64>, Vec<f64>) {
        let b = self.refset.len();
        let alpha = if i < j { 1.0 } else { -1.0 };
        let beta = (i.abs_diff(j) as f64 - 1.0) / (b as f64 - 2.0);
        let xi = &self.refset[i].point;
        let xj = &self.refset[j].point;
        let mut c1 = Vec::with_capacity(xi.len());
        let mut c2 = Vec::with_capacity(xi.len());
        for k in 0..xi.len() {
            let d = (xj[k] - xi[k]) / 2.0;
            c1.push(self.clip(xi[k] - d * (1.0 + alpha * beta), k));
            c2.push(self.clip(xi[k] + d * (1.0 - alpha * beta), k));
        }
        (c1, c2)
    }

    fn sort_refset(&mut self) {
        // A stable sort: ties keep their order.
        self.refset
            .sort_by(|a, b| a.value.partial_cmp(&b.value).expect("members are finite"));
    }

    fn propose_prune(&mut self, context: &SearchContext<'_>, generation: usize) -> Vec<Proposed> {
        self.sort_refset();
        let mut flagged = Vec::new();
        for j in 1..self.refset.len() {
            let close = (0..j).any(|i| {
                (0..self.low.len()).all(|k| {
                    let width = self.high[k] - self.low[k];
                    ((self.refset[i].point[k] - self.refset[j].point[k]) / width).abs()
                        <= self.spec.proximity
                })
            });
            if close {
                flagged.push(j);
            }
        }
        flagged
            .into_iter()
            .enumerate()
            .map(|(index, member)| {
                self.pending.push(Purpose::Prune(member));
                Proposed::at(
                    self.random_point(context, generation, index),
                    Origin::Replacement,
                )
            })
            .collect()
    }

    fn propose_combinations(
        &mut self,
        context: &SearchContext<'_>,
        generation: usize,
    ) -> Vec<Proposed> {
        // Replacements of too-close members may have unsorted it (pyscat sorts after each).
        self.sort_refset();
        let b = self.refset.len();
        self.best_children = vec![None; b];
        self.walks = vec![None; b];
        let mut proposed = Vec::with_capacity(b * (b - 1));
        let mut children = Vec::new();
        let mut index = 0usize;
        for i in 0..b {
            for j in (0..b).filter(|&j| j != i) {
                let (c1, c2) = self.hyper_rectangle(i, j);
                let u = self.streams(context).uniforms(
                    context.restart,
                    generation,
                    index,
                    "ess_combine",
                    c1.len(),
                );
                let point: Vec<f64> = (0..c1.len())
                    .map(|k| c1[k] + (c2[k] - c1[k]) * u[k])
                    .collect();
                if context.record_steps {
                    children.push(serde_json::json!({ "i": i, "j": j, "u": u, "point": point }));
                }
                self.pending.push(Purpose::Combination(i));
                proposed.push(Proposed::at(point, Origin::Combination));
                index += 1;
            }
        }
        if context.record_steps {
            self.steps.push(serde_json::json!({
                "phase": "combine",
                "iteration": self.iteration,
                "low": self.low,
                "high": self.high,
                "refset": self.refset.iter().map(|m| serde_json::json!({
                    "point": m.point, "value": m.value, "stuck": m.stuck,
                })).collect::<Vec<_>>(),
                "children": children,
            }));
        }
        proposed
    }

    fn propose_go_beyond(
        &mut self,
        context: &SearchContext<'_>,
        generation: usize,
    ) -> Vec<Proposed> {
        let mut proposed = Vec::new();
        for i in 0..self.walks.len() {
            let Some(walk) = &self.walks[i] else {
                continue;
            };
            // Egea et al. 2009, algorithm 1: a box from the child towards and past it, away from
            // its parent, `factor` times the step, clipped to the search box.
            let u = self.streams(context).uniforms(
                context.restart,
                generation,
                i,
                "ess_go_beyond",
                walk.child.len(),
            );
            let point: Vec<f64> = (0..walk.child.len())
                .map(|k| {
                    let low = self.clip(
                        walk.child[k] - (walk.parent[k] - walk.child[k]) * walk.factor,
                        k,
                    );
                    let high = self.clip(walk.child[k], k);
                    low + (high - low) * u[k]
                })
                .collect();
            if context.record_steps {
                self.steps.push(serde_json::json!({
                    "phase": "go_beyond",
                    "iteration": self.iteration,
                    "member": i,
                    "parent": walk.parent,
                    "child": walk.child,
                    "factor": walk.factor,
                    "u": u,
                    "point": point,
                }));
            }
            self.pending.push(Purpose::GoBeyond(i));
            proposed.push(Proposed::at(point, Origin::GoBeyond));
        }
        proposed
    }

    /// The local searches due this iteration, run in turn until one returns a finite objective;
    /// each end point is proposed for its cold score.
    fn propose_local(&mut self) -> Vec<Proposed> {
        let Some(local) = self.local else {
            return Vec::new();
        };
        let Some(spec) = &self.spec.local else {
            return Vec::new();
        };
        if self.local_records.len() >= spec.max_fits {
            return Vec::new();
        }
        let starts: Vec<(&'static str, Vec<f64>)> = if self.iteration == spec.first_after {
            self.best
                .iter()
                .map(|(point, _)| ("best_ever", point.clone()))
                .collect()
        } else if self.iteration > spec.first_after
            && self.iteration - self.last_local.unwrap_or(0) >= spec.every
        {
            self.prioritized_children(spec.balance)
                .into_iter()
                .map(|point| ("best_child", point))
                .collect()
        } else {
            Vec::new()
        };
        let mut proposed = Vec::new();
        for (kind, start) in starts {
            if self.local_records.len() >= spec.max_fits {
                break;
            }
            mantra_exec::progress::search(&mantra_exec::progress::SearchEvent::Polish {
                index: self.local_records.len(),
                of: spec.max_fits,
            });
            let solve = local.solve(&start);
            let record = LocalSearchRecord {
                worker: self.worker.as_ref().map(|worker| worker.index),
                iteration: self.iteration,
                start_kind: kind.into(),
                start,
                optimizer: local.name(),
                end: solve.point.clone(),
                fit_objective: solve.objective,
                converged: solve.converged,
                iterations: solve.iterations,
                failure: solve.failure.clone(),
                candidate: None,
            };
            self.local_records.push(record);
            let finite = solve.objective.is_some_and(f64::is_finite);
            if let (Some(point), true) = (solve.point, finite) {
                self.pending
                    .push(Purpose::Local(self.local_records.len() - 1));
                self.local_solutions.push(point.clone());
                self.last_local = Some(self.iteration);
                proposed.push(Proposed::at(point, Origin::LocalSolution));
                break;
            }
        }
        proposed
    }

    /// The best children in local-search priority (pyscat's
    /// `prioritize_local_search_candidates`): rank by value, rank by distance to the nearest
    /// earlier local solution (farther first), combined `(1 - balance) q + balance d`, lowest
    /// first, ties by member order.
    fn prioritized_children(&self, balance: f64) -> Vec<Vec<f64>> {
        let children: Vec<&Child> = self.best_children.iter().flatten().collect();
        let n = children.len();
        let rank = |keys: &[f64]| -> Vec<usize> {
            let mut order: Vec<usize> = (0..n).collect();
            order.sort_by(|&a, &b| keys[a].partial_cmp(&keys[b]).expect("finite keys"));
            let mut rank = vec![0usize; n];
            for (position, &index) in order.iter().enumerate() {
                rank[index] = position;
            }
            rank
        };
        let values: Vec<f64> = children.iter().map(|c| c.value).collect();
        let quality = rank(&values);
        let distance: Vec<f64> = children
            .iter()
            .map(|child| {
                self.local_solutions
                    .iter()
                    .map(|solution| {
                        child
                            .point
                            .iter()
                            .zip(solution)
                            .map(|(a, b)| (a - b) * (a - b))
                            .sum::<f64>()
                            .sqrt()
                    })
                    .fold(f64::INFINITY, f64::min)
            })
            .map(|d| if d.is_finite() { -d } else { 0.0 })
            .collect();
        let diversity = rank(&distance);
        let mut order: Vec<usize> = (0..n).collect();
        let priority: Vec<f64> = (0..n)
            .map(|k| (1.0 - balance) * quality[k] as f64 + balance * diversity[k] as f64)
            .collect();
        order.sort_by(|&a, &b| priority[a].partial_cmp(&priority[b]).expect("finite"));
        order
            .into_iter()
            .map(|k| children[k].point.clone())
            .collect()
    }

    /// The refset update at the end of an iteration: a member whose best child is lower is
    /// replaced by it; any other is stuck once more, and one stuck more than `stagnation` times
    /// is proposed a random replacement.
    fn update(&mut self, context: &SearchContext<'_>, generation: usize) -> Vec<Proposed> {
        let mut proposed = Vec::new();
        for i in 0..self.refset.len() {
            match &self.best_children[i] {
                Some(child) if child.value < self.refset[i].value => {
                    self.refset[i] = Member {
                        point: child.point.clone(),
                        value: child.value,
                        stuck: 0,
                        cooperative: self.refset[i].cooperative,
                    };
                }
                _ => {
                    self.refset[i].stuck += 1;
                    let stagnation = match &self.worker {
                        Some(worker) if self.refset[i].cooperative => worker.stagnation,
                        _ => self.spec.stagnation,
                    };
                    if self.refset[i].stuck > stagnation {
                        self.pending.push(Purpose::Stagnation(i));
                        proposed.push(Proposed::at(
                            self.random_point(context, generation, i),
                            Origin::Replacement,
                        ));
                    }
                }
            }
        }
        proposed
    }
}

impl Algorithm for Ess<'_> {
    fn propose(&mut self, context: &SearchContext<'_>, generation: usize) -> Result<Vec<Proposed>> {
        self.pending.clear();
        if generation == 0 {
            let mut points = Vec::new();
            if let Some(start) = &self.package_start {
                self.pending.push(Purpose::Diverse);
                points.push(Proposed::at(start.clone(), Origin::PackageStart));
            }
            for point in &self.diverse {
                self.pending.push(Purpose::Diverse);
                points.push(Proposed::at(point.clone(), Origin::Diverse));
            }
            return Ok(points);
        }
        if !self.built {
            let missing = self.spec.refset_size - self.refset.len();
            return Ok((0..missing)
                .map(|index| {
                    self.pending.push(Purpose::Fill);
                    Proposed::at(
                        self.random_point(context, generation, index),
                        Origin::Replacement,
                    )
                })
                .collect());
        }
        // Run the iteration's phases in order until one has candidates to score.
        loop {
            let proposed = match self.next {
                Phase::Prune
                    if self
                        .worker
                        .as_ref()
                        .is_some_and(|worker| self.iteration >= worker.pause_at) =>
                {
                    return Ok(Vec::new());
                }
                Phase::Prune => {
                    self.next = Phase::Combine;
                    self.propose_prune(context, generation)
                }
                Phase::Combine => {
                    self.next = Phase::GoBeyond;
                    self.propose_combinations(context, generation)
                }
                Phase::GoBeyond => {
                    let proposed = self.propose_go_beyond(context, generation);
                    if proposed.is_empty() {
                        self.next = Phase::Local;
                    }
                    proposed
                }
                Phase::Local => {
                    self.next = Phase::Update;
                    self.propose_local()
                }
                Phase::Update => {
                    let proposed = self.update(context, generation);
                    self.iteration += 1;
                    self.iterations_completed += 1;
                    self.next = Phase::Prune;
                    proposed
                }
            };
            if !proposed.is_empty() {
                return Ok(proposed);
            }
        }
    }

    fn observe(
        &mut self,
        context: &mut SearchContext<'_>,
        _generation: usize,
        first: usize,
    ) -> Result<Observation> {
        let mut observation = Observation::default();
        let pending = std::mem::take(&mut self.pending);
        if context.record_steps {
            context.steps.append(&mut self.steps);
        }
        for candidate in &context.archive[first..first + pending.len()] {
            if let Some(value) = candidate.value() {
                if self.best.as_ref().is_none_or(|best| value < best.1) {
                    self.best = Some((candidate.point.clone(), value));
                }
            }
        }
        if matches!(pending.first(), Some(Purpose::Diverse)) {
            // pyscat's `RefSet.from_diverse`: the best half of the scored points, then members
            // drawn without replacement from the rest. A failed point is never drawn.
            let mut finite: Vec<usize> = (first..first + pending.len())
                .filter(|&index| context.archive[index].value().is_some())
                .collect();
            finite.sort_by(|&a, &b| {
                super::candidate::rank_order(&context.archive[a], &context.archive[b])
            });
            let best = (self.spec.refset_size / 2).min(finite.len());
            let mut chosen: Vec<usize> = finite[..best].to_vec();
            let mut rest: Vec<usize> = finite[best..].to_vec();
            let wanted = self.spec.refset_size - best;
            let u =
                self.streams(context)
                    .uniforms(context.restart, 0, 0, "ess_refset_choice", wanted);
            for draw in u.into_iter().take(wanted.min(rest.len())) {
                let pick = ((draw * rest.len() as f64) as usize).min(rest.len() - 1);
                chosen.push(rest.remove(pick));
            }
            self.refset = chosen
                .into_iter()
                .map(|index| Member {
                    point: context.archive[index].point.clone(),
                    value: context.archive[index].value().expect("finite"),
                    stuck: 0,
                    cooperative: false,
                })
                .collect();
            self.built = self.refset.len() == self.spec.refset_size;
            observation
                .operators
                .insert("refset_members".into(), self.refset.len() as f64);
            return Ok(observation);
        }
        let combined = matches!(pending.first(), Some(Purpose::Combination(_)));
        let mut replaced = 0usize;
        let mut improved = 0usize;
        for (offset, purpose) in pending.into_iter().enumerate() {
            let candidate = &context.archive[first + offset];
            let value = candidate.value();
            let point = candidate.point.clone();
            match purpose {
                Purpose::Diverse => unreachable!("handled above"),
                Purpose::Fill => {
                    if let Some(value) = value {
                        self.refset.push(Member {
                            point,
                            value,
                            stuck: 0,
                            cooperative: false,
                        });
                    }
                }
                Purpose::Prune(member) | Purpose::Stagnation(member) => {
                    if let Some(value) = value {
                        self.refset[member] = Member {
                            point,
                            value,
                            stuck: 0,
                            cooperative: self.refset[member].cooperative,
                        };
                        replaced += 1;
                    } else {
                        self.refset[member].stuck = 0;
                    }
                }
                Purpose::Combination(member) => {
                    if let Some(value) = value {
                        let better = self.best_children[member]
                            .as_ref()
                            .is_none_or(|child| value < child.value);
                        if better {
                            self.best_children[member] = Some(Child { point, value });
                        }
                    }
                }
                Purpose::GoBeyond(member) => {
                    let walk = self.walks[member].as_mut().expect("a walk proposed it");
                    walk.improvement += 1;
                    if walk.improvement == 2 {
                        walk.factor *= 2.0;
                        walk.improvement = 0;
                    }
                    match value {
                        Some(value) if value < walk.child_value => {
                            walk.parent = std::mem::replace(&mut walk.child, point.clone());
                            walk.child_value = value;
                            self.best_children[member] = Some(Child { point, value });
                            improved += 1;
                        }
                        _ => self.walks[member] = None,
                    }
                }
                Purpose::Local(record) => {
                    self.local_records[record].candidate = Some(candidate.id);
                }
            }
        }
        if !self.built {
            self.built = self.refset.len() == self.spec.refset_size;
        }
        // After the combinations, each member whose best child is lower than it starts a walk.
        if combined && self.spec.go_beyond {
            for i in 0..self.refset.len() {
                if let Some(child) = &self.best_children[i] {
                    if child.value < self.refset[i].value {
                        self.walks[i] = Some(Walk {
                            parent: self.refset[i].point.clone(),
                            child: child.point.clone(),
                            child_value: child.value,
                            factor: 1.0,
                            improvement: 1,
                        });
                    }
                }
            }
        }
        observation
            .operators
            .insert("iteration".into(), self.iteration as f64);
        if replaced > 0 {
            observation
                .operators
                .insert("replaced".into(), replaced as f64);
        }
        if improved > 0 {
            observation
                .operators
                .insert("go_beyond_improved".into(), improved as f64);
        }
        Ok(observation)
    }

    fn step(&self) -> Option<f64> {
        None
    }

    fn restart(&mut self, _context: &mut SearchContext<'_>) -> Result<bool> {
        Ok(false)
    }

    fn declares_restarts(&self) -> bool {
        false
    }
}
