//! Cooperative scatter search (issue #453, experimental, opt-in): several eSS searches of one box,
//! each with its own declared settings and its own streams, that share their best solutions.
//!
//! The rules are those of saCeSS (Penas, González, Egea, Doallo and Banga 2017), run at
//! synchronization points instead of asynchronously. Every worker is the [`Ess`] of
//! `ess.rs`, unchanged. When every worker has completed `exchange_every` more iterations:
//!
//! 1. Each worker, in index order, offers the best point it has scored itself. An offer lower than
//!    the best known solution by more than the threshold becomes the best known solution; where
//!    offers were lower but none by enough, the threshold is halved.
//! 2. A best known solution that changed is given to every other worker whose own best is not
//!    already lower. It enters the reference set only through one labelled member: the worst member
//!    the first time, the labelled one after.
//! 3. A worker that has received solutions while scoring more than `adapt_after_evaluations`
//!    candidates since its last accepted offer takes the settings of the worker with the highest
//!    score, the number of its accepted offers times the exchange of the last one.
//!
//! Departures from the paper, each declared: workers wait for each other at an exchange, which
//! asynchronous saCeSS exists to avoid, because arrival order would make a result depend on the
//! machine; "time" is the exchange's number, never a clock; the threshold is in the objective's own
//! units, because a likelihood has no zero to take a percentage of; a worker is reconfigured where
//! it received solutions and has gone long without an accepted offer, where the paper's text gives
//! the two conditions as alternatives and summarizes them together.

use std::sync::Mutex;

use mantra_types::Result;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::driver::{Algorithm, Observation, Proposed, SearchContext};
use super::ess::{Ess, LocalSearchRecord, LocalSolver};
use super::request::{EssCooperation, EssSpec, EssWorkerSpec};
use super::space::SearchSpace;
use super::streams::Streams;

/// What became of a worker's offer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum OfferOutcome {
    /// It is the best known solution from here on.
    Accepted,
    /// Lower than the best known solution, by no more than the threshold.
    BelowThreshold,
    /// Not lower than the best known solution.
    NoImprovement,
}

/// One worker's offer at an exchange: the best point it has scored itself.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct WorkerOffer {
    pub worker: usize,
    pub point: Vec<f64>,
    pub value: f64,
    pub outcome: OfferOutcome,
}

/// A worker that took another's settings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct WorkerReconfiguration {
    pub worker: usize,
    /// The worker whose settings it took.
    pub from: usize,
    pub refset_size: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub local_every: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub balance: Option<f64>,
}

/// One exchange between the workers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ExchangeRecord {
    /// Counted from one.
    pub exchange: usize,
    /// The iterations every worker had completed.
    pub iteration: usize,
    /// The threshold the offers were held to, in the objective's units.
    pub threshold: f64,
    /// In worker order. A worker with no scored point offers none.
    pub offers: Vec<WorkerOffer>,
    /// The workers the best known solution was given to, where it changed.
    pub received_by: Vec<usize>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub reconfigured: Vec<WorkerReconfiguration>,
}

/// What the exchanges have counted of a worker.
#[derive(Debug, Clone, Copy, Default)]
struct Standing {
    evaluations: usize,
    accepted: usize,
    /// The exchange of its last accepted offer.
    last_accepted: usize,
    evaluations_since: usize,
    received_since: usize,
}

impl Standing {
    fn score(&self) -> usize {
        self.accepted * self.last_accepted
    }
}

pub(crate) struct Cooperative<'a> {
    spec: EssCooperation,
    /// Locked only by the one task that proposes for its worker.
    workers: Vec<Mutex<Ess<'a>>>,
    standings: Vec<Standing>,
    /// The workers with candidates in the current generation, and how many.
    active: Vec<(usize, usize)>,
    known: Option<f64>,
    threshold: f64,
    next_exchange: usize,
    threads: Option<usize>,
    pub(crate) exchanges: Vec<ExchangeRecord>,
}

impl<'a> Cooperative<'a> {
    pub(crate) fn new(
        base: &EssSpec,
        cooperation: &EssCooperation,
        space: &SearchSpace,
        seed: u64,
        streams: &Streams,
        threads: Option<usize>,
        local: Option<&'a dyn LocalSolver>,
    ) -> Result<Self> {
        let workers = cooperation
            .worker_specs(base)
            .iter()
            .enumerate()
            .map(|(worker, spec)| {
                Ess::worker(
                    spec,
                    space,
                    seed,
                    worker,
                    streams.worker(worker),
                    cooperation.cooperative_stagnation,
                    cooperation.exchange_every,
                    local,
                )
                .map(Mutex::new)
            })
            .collect::<Result<Vec<_>>>()?;
        let count = workers.len();
        Ok(Self {
            spec: cooperation.clone(),
            workers,
            standings: vec![Standing::default(); count],
            active: Vec::new(),
            known: None,
            threshold: cooperation.threshold,
            next_exchange: cooperation.exchange_every,
            threads,
            exchanges: Vec::new(),
        })
    }

    fn ess(&mut self, worker: usize) -> &mut Ess<'a> {
        self.workers[worker]
            .get_mut()
            .expect("a worker that panicked ended the search")
    }

    /// Every worker's local fits, worker by worker, each in the order it ran them.
    pub(crate) fn take_local_records(&mut self) -> Vec<LocalSearchRecord> {
        (0..self.workers.len())
            .flat_map(|worker| std::mem::take(&mut self.ess(worker).local_records))
            .collect()
    }

    /// Each worker as the search left it, for the report's constants.
    pub(crate) fn summary(&mut self) -> Vec<serde_json::Value> {
        (0..self.workers.len())
            .map(|worker| {
                let standing = self.standings[worker];
                let ess = self.ess(worker);
                serde_json::json!({
                    "worker": worker,
                    "iterations_completed": ess.iterations_completed,
                    "evaluations": standing.evaluations,
                    "accepted_offers": standing.accepted,
                    "final_settings": ess.settings(),
                })
            })
            .collect()
    }

    /// The exchange every worker has reached.
    fn exchange(&mut self) {
        let exchange = self.exchanges.len() + 1;
        let threshold = self.threshold;
        let mut offers = Vec::new();
        let mut spread: Option<(usize, Vec<f64>, f64)> = None;
        for worker in 0..self.workers.len() {
            let Some((point, value)) = self.ess(worker).best() else {
                continue;
            };
            let outcome = match self.known {
                Some(known) if value >= known => OfferOutcome::NoImprovement,
                Some(known) if known - value <= threshold => OfferOutcome::BelowThreshold,
                _ => OfferOutcome::Accepted,
            };
            if outcome == OfferOutcome::Accepted {
                self.known = Some(value);
                spread = Some((worker, point.clone(), value));
                let standing = &mut self.standings[worker];
                standing.accepted += 1;
                standing.last_accepted = exchange;
                standing.evaluations_since = 0;
                standing.received_since = 0;
            }
            offers.push(WorkerOffer {
                worker,
                point,
                value,
                outcome,
            });
        }
        let refused = |outcome| offers.iter().any(|offer| offer.outcome == outcome);
        if refused(OfferOutcome::BelowThreshold) && !refused(OfferOutcome::Accepted) {
            self.threshold /= 2.0;
        }
        let mut received_by = Vec::new();
        if let Some((sender, point, value)) = spread {
            for worker in (0..self.workers.len()).filter(|&worker| worker != sender) {
                if self.ess(worker).receive(&point, value) {
                    self.standings[worker].received_since += 1;
                    received_by.push(worker);
                }
            }
        }
        let reconfigured = self.reconfigure();
        self.exchanges.push(ExchangeRecord {
            exchange,
            iteration: self.next_exchange,
            threshold,
            offers,
            received_by,
            reconfigured,
        });
        self.next_exchange += self.spec.exchange_every;
        for worker in 0..self.workers.len() {
            let next = self.next_exchange;
            self.ess(worker).pause_at(next);
        }
    }

    fn reconfigure(&mut self) -> Vec<WorkerReconfiguration> {
        let Some(limit) = self.spec.adapt_after_evaluations else {
            return Vec::new();
        };
        // The highest score, ties to the lower index.
        let top = (0..self.workers.len())
            .rev()
            .max_by_key(|&worker| self.standings[worker].score())
            .expect("there are workers");
        // Read before any worker changes, so the order they are visited in decides nothing.
        let settings = self.ess(top).settings();
        let mut reconfigured = Vec::new();
        for worker in (0..self.workers.len()).filter(|&worker| worker != top) {
            let standing = self.standings[worker];
            if standing.received_since == 0
                || standing.evaluations_since <= limit
                || self.ess(worker).settings().same_strategy(&settings)
            {
                continue;
            }
            self.ess(worker).adopt(&settings);
            self.standings[worker].evaluations_since = 0;
            self.standings[worker].received_since = 0;
            reconfigured.push(WorkerReconfiguration {
                worker,
                from: top,
                refset_size: settings.refset_size,
                local_every: settings.local_every,
                balance: settings.balance,
            });
        }
        reconfigured
    }
}

impl Algorithm for Cooperative<'_> {
    fn propose(&mut self, context: &SearchContext<'_>, generation: usize) -> Result<Vec<Proposed>> {
        loop {
            let count = self.workers.len();
            // Local fits run inside `propose`, so the workers' fits run side by side; without one
            // due, proposing is a few draws.
            let fits = (0..count).any(|worker| self.ess(worker).may_fit_locally());
            let workers = &self.workers;
            let propose = |worker: usize| {
                workers[worker]
                    .lock()
                    .expect("a worker that panicked ended the search")
                    .propose(context, generation)
            };
            let proposals: Vec<Result<Vec<Proposed>>> = if fits {
                mantra_exec::map_outer(mantra_exec::Axis::Candidate, self.threads, count, propose)?
            } else {
                (0..count).map(propose).collect()
            };
            self.active.clear();
            let mut all = Vec::new();
            for (worker, proposed) in proposals.into_iter().enumerate() {
                let proposed = proposed?;
                if !proposed.is_empty() {
                    self.active.push((worker, proposed.len()));
                }
                all.extend(proposed.into_iter().map(|candidate| Proposed {
                    worker: Some(worker),
                    ..candidate
                }));
            }
            if !all.is_empty() {
                return Ok(all);
            }
            // Every worker waits at the synchronization point.
            self.exchange();
        }
    }

    fn observe(
        &mut self,
        context: &mut SearchContext<'_>,
        generation: usize,
        first: usize,
    ) -> Result<Observation> {
        let mut observation = Observation::default();
        let mut offset = first;
        for (worker, count) in std::mem::take(&mut self.active) {
            let recorded = context.steps.len();
            let own = self.ess(worker).observe(context, generation, offset)?;
            for step in &mut context.steps[recorded..] {
                step["worker"] = worker.into();
            }
            for (name, value) in own.operators {
                observation
                    .operators
                    .insert(format!("worker_{worker}_{name}"), value);
            }
            self.standings[worker].evaluations += count;
            self.standings[worker].evaluations_since += count;
            offset += count;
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

impl EssWorkerSpec {
    /// Whether two workers search by the same settings; the diverse points only start a search.
    pub(crate) fn same_strategy(&self, other: &Self) -> bool {
        self.refset_size == other.refset_size
            && self.local_every == other.local_every
            && self.balance == other.balance
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The settings taken are the highest scorer's, by the number of accepted offers times the
    /// exchange of the last one: neither the count nor the recency alone picks the same worker
    /// here. A worker that received nothing, or that has not scored past the limit, keeps its own.
    #[test]
    fn the_settings_taken_are_the_highest_scoring_worker_s() {
        let space = SearchSpace::analytic(
            vec!["x".into(), "y".into()],
            vec![-5.0, -5.0],
            vec![5.0, 5.0],
            vec![0.0, 0.0],
        );
        let worker = |refset_size| EssWorkerSpec {
            refset_size,
            diverse_points: 10,
            local_every: None,
            balance: None,
        };
        let base = EssSpec {
            refset_size: 3,
            diverse_points: 10,
            include_package_start: false,
            go_beyond: true,
            stagnation: 2,
            proximity: 1e-3,
            local: None,
            cooperation: None,
        };
        let cooperation = EssCooperation {
            other_workers: [4, 5, 6, 7, 8].map(worker).to_vec(),
            exchange_every: 1,
            threshold: 0.0,
            cooperative_stagnation: 2,
            adapt_after_evaluations: Some(50),
        };
        let streams = Streams::new(1, "test");
        let mut search =
            Cooperative::new(&base, &cooperation, &space, 1, &streams, None, None).unwrap();
        let standing = |accepted, last_accepted, evaluations_since, received_since| Standing {
            evaluations: 0,
            accepted,
            last_accepted,
            evaluations_since,
            received_since,
        };
        search.standings = vec![
            standing(4, 2, 60, 0),
            standing(3, 4, 0, 0),
            standing(1, 9, 0, 0),
            standing(0, 0, 51, 1),
            standing(0, 0, 50, 1),
            standing(0, 0, 51, 0),
        ];
        let changed = search.reconfigure();
        assert_eq!(changed.len(), 1, "{changed:?}");
        assert_eq!(
            (changed[0].worker, changed[0].from, changed[0].refset_size),
            (3, 1, 4)
        );
        assert_eq!(search.ess(3).settings().refset_size, 4);
        assert_eq!(search.ess(4).settings().refset_size, 7);
    }
}
