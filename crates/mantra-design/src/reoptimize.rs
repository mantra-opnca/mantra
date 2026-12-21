//! Draw-and-reoptimize (issue #66, stage 5): the uncertainty of the *optimizer*, as opposed to the
//! performance uncertainty of one fixed decision.
//!
//! The main strategy chooses one decision against the aggregate over all worlds. Here the same
//! strategy is re-run separately in each world (a parameter draw or a scenario), over the same keyed
//! variability draws, and the report summarises the selected decisions: their empirical distribution
//! (selection frequencies for a discrete choice, the weighted distribution of each coordinate for a
//! continuous one), the regret of the main selection in each world and how often it violates a hard
//! constraint. Its empirical spread is the uncertainty of the optimizer for every decision kind; the
//! implicit/delta covariance (`covariance.rs`) is a separate, opt-in statement about an isolated
//! interior optimum only.

use crate::evaluate::{enumerate_assignments, select, Aggregation, Context};
use crate::report::{
    Assignment, CandidateResult, CandidateStatus, CoordinateSummary, RegretSummary,
    ReoptimizationResult, Selection, SelectionFrequency, WorldReoptimization,
};
use crate::request::Strategy;
use mantra_types::{MantraError, Result};
use std::collections::BTreeMap;

fn quantile(sorted: &[f64], p: f64) -> f64 {
    mantra_types::quantile::quantile_sorted(sorted, p, mantra_types::quantile::QuantileType::Type7)
        .expect("a non-empty sample and a probability in [0, 1]")
}

impl<'a> Context<'a> {
    fn single_world(&self, index: usize) -> Context<'a> {
        self.in_world(crate::evaluate::World {
            weight: 1.0,
            ..self.worlds[index].clone()
        })
    }

    /// This request evaluated in exactly one world.
    pub(crate) fn in_world(&self, world: crate::evaluate::World) -> Context<'a> {
        Context {
            plan: self.plan,
            template: self.template,
            request: self.request,
            policy: self.policy,
            model_hash: self.model_hash,
            binding: self.binding.clone(),
            groups: self.groups.clone(),
            criteria: self.criteria.clone(),
            worlds: vec![world],
            aggregation: Aggregation::WeightedMean,
            uncertainty_source: self.uncertainty_source.clone(),
            vpop: self.vpop.clone(),
        }
    }

    /// The request's strategy in this (single-world) context: the selected candidate.
    fn select_here(&self) -> Result<(Vec<CandidateResult>, Selection)> {
        match &self.request.strategy {
            Strategy::Enumerate {
                max_candidates,
                separable: false,
                ..
            } => {
                let assignments =
                    enumerate_assignments(&self.assignment_arities(), *max_candidates)?;
                let candidates: Vec<CandidateResult> = assignments
                    .into_iter()
                    .enumerate()
                    .map(|(i, a)| self.evaluate_candidate(i, a))
                    .collect();
                let selection = select(self, &candidates);
                Ok((candidates, selection))
            }
            Strategy::Optimize(spec) => {
                let mut spec = spec.clone();
                spec.verify_scan = None;
                let (candidates, selection, _) = self.optimize(&spec)?;
                Ok((candidates, selection))
            }
            Strategy::Scan(spec) => self.scan(spec),
            _ => Err(MantraError::Unsupported(
                "`reoptimize_per_world` supports the `enumerate` (non-separable), `optimize` and \
`scan` strategies"
                    .into(),
            )),
        }
    }

    pub(crate) fn reoptimize_per_world(
        &self,
        candidates: &[CandidateResult],
        selection: &Selection,
    ) -> Result<ReoptimizationResult> {
        let main = selection
            .selected
            .map(|index| candidates[index].assignment.clone())
            .ok_or_else(|| {
                MantraError::Validation(
                    "`reoptimize_per_world` needs a selected main decision to measure regret \
against; the main strategy found none"
                        .into(),
                )
            })?;
        let mut worlds = Vec::new();
        let mut selected: Vec<(f64, Assignment)> = Vec::new();
        let mut regrets: Vec<(f64, f64, String)> = Vec::new();
        let mut infeasible = 0usize;
        let mut evaluated = 0usize;
        for (index, world) in self.worlds.iter().enumerate() {
            if let Err(message) = &world.plan {
                worlds.push(WorldReoptimization {
                    world: world.id.clone(),
                    weight: world.weight,
                    status: format!("failed: {message}"),
                    selected: None,
                    cost: None,
                    main_selection_cost: None,
                    regret: None,
                    main_selection_feasible: None,
                });
                continue;
            }
            let here = self.single_world(index);
            let (world_candidates, world_selection) = here.select_here()?;
            let main_here = here.evaluate_candidate(0, main.clone());
            let (status, chosen, cost) = match world_selection.selected {
                Some(i) => (
                    "selected".to_string(),
                    Some(world_candidates[i].assignment.clone()),
                    world_candidates[i].cost,
                ),
                None => (
                    format!("{:?}", world_selection.status).to_lowercase(),
                    None,
                    None,
                ),
            };
            let main_cost = (main_here.status == CandidateStatus::Evaluated)
                .then_some(main_here.cost)
                .flatten();
            let regret = main_cost.zip(cost).map(|(m, c)| m - c);
            evaluated += 1;
            if main_here.status == CandidateStatus::Evaluated && !main_here.feasible {
                infeasible += 1;
            }
            if let Some(chosen) = &chosen {
                selected.push((world.weight, chosen.clone()));
            }
            if let Some(r) = regret {
                regrets.push((world.weight, r, world.id.clone()));
            }
            worlds.push(WorldReoptimization {
                world: world.id.clone(),
                weight: world.weight,
                status,
                selected: chosen,
                cost,
                main_selection_cost: main_cost,
                regret,
                main_selection_feasible: (main_here.status == CandidateStatus::Evaluated)
                    .then_some(main_here.feasible),
            });
        }
        let mut counts: BTreeMap<String, (Assignment, usize)> = BTreeMap::new();
        for (_, assignment) in &selected {
            let key = serde_json::to_string(assignment).expect("assignment serialises");
            counts
                .entry(key)
                .or_insert_with(|| (assignment.clone(), 0))
                .1 += 1;
        }
        let total = selected.len().max(1) as f64;
        let mut frequencies: Vec<SelectionFrequency> = counts
            .into_values()
            .map(|(assignment, count)| SelectionFrequency {
                assignment,
                count,
                fraction: count as f64 / total,
            })
            .collect();
        frequencies.sort_by_key(|f| std::cmp::Reverse(f.count));
        let mut summaries = Vec::new();
        for coordinate in self.coordinates() {
            let (decision, component) = (coordinate.decision.clone(), coordinate.component.clone());
            let arity_index = self
                .coordinates()
                .iter()
                .filter(|c| c.decision == decision)
                .position(|c| c.component == component)
                .unwrap_or(0);
            let mut values: Vec<(f64, f64)> = selected
                .iter()
                .filter_map(|(w, a)| a.get(&decision).map(|v| (*w, v[arity_index])))
                .collect();
            if values.is_empty() {
                continue;
            }
            let weight_total: f64 = values.iter().map(|v| v.0).sum();
            let mean = values.iter().map(|(w, v)| w * v).sum::<f64>() / weight_total;
            let variance = values
                .iter()
                .map(|(w, v)| w * (v - mean).powi(2))
                .sum::<f64>()
                / weight_total;
            values.sort_by(|a, b| a.1.total_cmp(&b.1));
            let sorted: Vec<f64> = values.iter().map(|v| v.1).collect();
            summaries.push(CoordinateSummary {
                decision,
                component,
                mean,
                standard_deviation: variance.sqrt(),
                quantiles: [0.05, 0.25, 0.5, 0.75, 0.95]
                    .iter()
                    .map(|p| (*p, quantile(&sorted, *p)))
                    .collect(),
            });
        }
        let regret_total: f64 = regrets.iter().map(|r| r.0).sum();
        let regret = RegretSummary {
            mean: (regret_total > 0.0)
                .then(|| regrets.iter().map(|(w, r, _)| w * r).sum::<f64>() / regret_total),
            maximum: regrets
                .iter()
                .map(|r| r.1)
                .fold(None, |m: Option<f64>, x| Some(m.map_or(x, |m| m.max(x)))),
            worst_world: regrets
                .iter()
                .max_by(|a, b| a.1.total_cmp(&b.1))
                .map(|r| r.2.clone()),
        };
        let failed = self.worlds.len() - evaluated;
        Ok(ReoptimizationResult {
            worlds,
            evaluated_worlds: evaluated,
            failed_worlds: failed,
            selection_frequencies: frequencies,
            coordinate_summaries: summaries,
            regret,
            main_selection_infeasible_fraction: if evaluated == 0 {
                0.0
            } else {
                infeasible as f64 / evaluated as f64
            },
            note:
                "Each world re-ran the request's strategy over the same keyed variability draws. \
A failed world stays in the denominator (failed_worlds). Regret is the main selection's cost in a \
world minus that world's own optimum; costs are per world, not aggregated. The empirical spread of \
the selected coordinates is the uncertainty of the optimizer; `robustness.decision_covariance` \
adds a delta covariance where one is valid."
                    .into(),
        })
    }
}
