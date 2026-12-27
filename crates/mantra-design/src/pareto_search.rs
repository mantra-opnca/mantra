//! `pareto_optimize` (issue #350): a nondominated archive of regimens over continuous decisions,
//! with discrete ones enumerated outside it.
//!
//! Each discrete branch is traversed by `mantra_fit::pareto`: one declared objective minimized
//! under a schedule of caps on the others, every criterion and gradient the ordinary evaluator's.
//! Every solve's last point is then an ordinary candidate, scored and tested against the hard
//! constraints exactly as an enumerated one is, and the archive is what no other candidate
//! dominates. The archive approximates the front; it certifies nothing about it. A choice from it,
//! and what fresh draws make of it, are reported apart.

use crate::evaluate::{objective_direction, Context};
use crate::optimize::Layout;
use crate::report::{
    ArchiveChoice, ArchiveDuplicate, ArchiveNormalization, Assignment, CandidateOrigin,
    CandidateResult, CandidateStatus, DominatedCandidate, FreshDrawMember, FreshDrawReport,
    FreshDrawSet, ParetoBranch, ParetoCounts, ParetoSearchResult, Selection, SelectionStatus,
};
use crate::request::{
    ArchiveSelection, Combination, Direction, FreshDrawSpec, OptimizeSpec, ParetoAlgorithm,
    ParetoOptimizeSpec, Relation, Role,
};
use mantra_data::canonical_hash;
use mantra_engine::derived_metrics::{PopulationSpec, SensitivityStatus};
use mantra_fit::pareto::{
    duplicates, nondominated, traverse, Smooth, TraversalConfig, VectorEvaluation, VectorObjective,
    EPSILON_CONSTRAINT_ALGORITHM,
};
use mantra_types::{MantraError, Result};

fn invalid(message: impl Into<String>) -> MantraError {
    MantraError::Validation(message.into())
}

/// One discrete branch as a vector of costs (directions folded in) and constraint excesses.
struct BranchObjective<'a, 'b> {
    ctx: &'a Context<'b>,
    layout: &'a Layout,
    frozen: &'a Assignment,
    objectives: Vec<usize>,
    constraints: Vec<usize>,
}

impl VectorObjective for BranchObjective<'_, '_> {
    fn evaluate(&self, free: &[f64]) -> Result<VectorEvaluation> {
        let point = self.ctx.assemble(self.frozen, free);
        if let Some(message) = self.ctx.policy_range_violation(&point) {
            return Err(MantraError::Numerical(message));
        }
        let evaluated = self.ctx.evaluate_point(&point)?;
        let criteria = &self.ctx.request.criteria;
        let mut note = None;
        let mut smooth = |index: usize, factor: f64, shift: f64| -> Result<Smooth> {
            let result = &evaluated.criteria[index];
            let value = result.value.ok_or_else(|| {
                MantraError::Numerical(format!(
                    "criterion `{}` not evaluable: {}",
                    criteria[index].id,
                    result.not_evaluable.clone().unwrap_or_default()
                ))
            })?;
            let (status, gradient, reason) = &evaluated.gradients[index];
            let gradient = if *status == SensitivityStatus::Differentiable {
                self.layout
                    .free
                    .iter()
                    .map(|i| factor * gradient[*i])
                    .collect()
            } else {
                note.get_or_insert(format!(
                    "criterion `{}` is not differentiable: {}",
                    criteria[index].id,
                    reason.clone().unwrap_or_default()
                ));
                Vec::new()
            };
            Ok(Smooth {
                value: factor * (value - shift),
                gradient,
            })
        };
        let objectives = self
            .objectives
            .iter()
            .map(|i| {
                let sign = match objective_direction(&criteria[*i]) {
                    Direction::Minimize => 1.0,
                    Direction::Maximize => -1.0,
                };
                smooth(*i, sign, 0.0)
            })
            .collect::<Result<_>>()?;
        let constraints = self
            .constraints
            .iter()
            .map(|i| {
                let c = &criteria[*i];
                let (Some(relation), Some(bound)) = (c.relation, c.bound) else {
                    return Err(invalid(format!(
                        "hard constraint `{}` needs a relation and a bound",
                        c.id
                    )));
                };
                let sign = match relation {
                    Relation::LessEqual => 1.0,
                    Relation::GreaterEqual => -1.0,
                };
                let scale = c
                    .scale
                    .unwrap_or(if bound == 0.0 { 1.0 } else { bound.abs() });
                smooth(*i, sign / scale, bound)
            })
            .collect::<Result<_>>()?;
        Ok(VectorEvaluation {
            objectives,
            constraints,
            note,
        })
    }
}

/// How far a member is inside the region others dominate: the largest over them of the smallest
/// scaled improvement, zero for a member nothing dominates.
fn regret(costs: &[Vec<f64>], member: usize, scales: &[f64]) -> f64 {
    costs
        .iter()
        .map(|a| {
            a.iter()
                .zip(&costs[member])
                .zip(scales)
                .map(|((x, y), s)| (y - x) / s)
                .fold(f64::INFINITY, f64::min)
        })
        .fold(0.0, f64::max)
}

impl Context<'_> {
    fn objective_ids(&self) -> Vec<String> {
        self.request
            .criteria
            .iter()
            .filter(|c| c.role == Role::Objective)
            .map(|c| c.id.clone())
            .collect()
    }

    pub(crate) fn pareto_optimize(
        &self,
        spec: &ParetoOptimizeSpec,
    ) -> Result<(
        Vec<CandidateResult>,
        Selection,
        Vec<DominatedCandidate>,
        ParetoSearchResult,
    )> {
        if !matches!(self.request.combination, Combination::Pareto) {
            return Err(invalid(
                "`pareto_optimize` approximates a front, so its request's `combination` is \
`pareto`; use `optimize` for a single optimum",
            ));
        }
        let ids = self.objective_ids();
        let position = |id: &str| {
            ids.iter().position(|o| o == id).ok_or_else(|| {
                invalid(format!(
                    "`{id}` is not an objective of the request (they are {})",
                    ids.join(", ")
                ))
            })
        };
        let ParetoAlgorithm::EpsilonConstraint {
            primary_objective,
            caps_per_objective,
            maximum_subproblems,
            starts_per_subproblem,
        } = &spec.algorithm;
        let primary = position(primary_objective)?;
        if let Some(ArchiveSelection::Weights { weights }) = &spec.selection {
            for id in weights.keys() {
                position(id)?;
            }
            if weights.len() != ids.len() || weights.values().any(|w| !(*w >= 0.0 && w.is_finite()))
            {
                return Err(invalid(
                    "a `weights` selection names every objective once, each with a finite weight \
of zero or more",
                ));
            }
        }
        let fresh = spec
            .verification
            .as_ref()
            .map(|v| self.fresh_requests(v))
            .transpose()?;
        let config = TraversalConfig {
            primary,
            caps_per_objective: *caps_per_objective,
            maximum_subproblems: *maximum_subproblems,
            starts_per_subproblem: *starts_per_subproblem,
            maximum_iterations: spec.max_iterations,
            maximum_multiplier_updates: spec.max_multiplier_updates,
            tolerance: spec.tolerance,
            constraint_margin: spec.constraint_margin,
        };
        let layout = self.free_layout()?;
        let starts: Vec<Vec<f64>> = if spec.starts.is_empty() {
            vec![self.free_of_start(&self.default_start()?)?]
        } else {
            spec.starts
                .iter()
                .map(|s| self.free_of_start(s))
                .collect::<Result<_>>()?
        };
        let (branches, _) = self.branches(&OptimizeSpec {
            max_branches: spec.max_branches,
            ..OptimizeSpec::default()
        })?;
        let of_role = |role: Role| -> Vec<usize> {
            self.request
                .criteria
                .iter()
                .enumerate()
                .filter(|(_, c)| c.role == role)
                .map(|(i, _)| i)
                .collect()
        };
        let mut searched = Vec::new();
        let mut points = Vec::new();
        let mut origins = Vec::new();
        for (index, branch) in branches.iter().enumerate() {
            let objective = BranchObjective {
                ctx: self,
                layout: &layout,
                frozen: &branch.frozen,
                objectives: of_role(Role::Objective),
                constraints: of_role(Role::HardConstraint),
            };
            // A model this path cannot differentiate at all is refused, never a failed candidate.
            if let Err(MantraError::Unsupported(reason)) = objective.evaluate(&starts[0]) {
                return Err(MantraError::Unsupported(format!(
                    "the continuous decision search cannot evaluate this model: {reason}"
                )));
            }
            let traversal = traverse(
                &layout.manifold,
                &objective,
                ids.len(),
                &starts,
                &config,
                self.policy.num_threads,
            )?;
            for (subproblem, s) in traversal.all().enumerate() {
                for (solve, run) in s.solves.iter().enumerate() {
                    if let Some(point) = &run.point {
                        origins.push(CandidateOrigin {
                            candidate: points.len(),
                            branch: index,
                            subproblem,
                            solve,
                        });
                        points.push(self.assemble(&branch.frozen, point));
                    }
                }
            }
            searched.push(ParetoBranch {
                discrete: branch.frozen.clone(),
                traversal,
            });
        }
        let candidates: Vec<CandidateResult> = mantra_exec::map_outer(
            mantra_exec::Axis::Candidate,
            self.policy.num_threads,
            points.len(),
            |i| self.evaluate_candidate(i, points[i].clone()),
        )?;

        // The archive: feasible candidates, each repeat dropped, and what nothing dominates.
        let feasible: Vec<usize> = candidates
            .iter()
            .filter(|c| c.status == CandidateStatus::Evaluated && c.feasible)
            .map(|c| c.index)
            .collect();
        let natural: Vec<Vec<f64>> = feasible
            .iter()
            .map(|i| self.natural_of(&candidates[*i].assignment))
            .collect::<Result<_>>()?;
        let widths = self.coordinate_widths(&natural);
        let first = duplicates(&natural, &widths, spec.archive.deduplication_tolerance);
        let repeated: Vec<ArchiveDuplicate> = first
            .iter()
            .enumerate()
            .filter(|(i, k)| i != *k)
            .map(|(i, k)| ArchiveDuplicate {
                candidate: feasible[i],
                same_as: feasible[*k],
            })
            .collect();
        let distinct: Vec<usize> = first
            .iter()
            .enumerate()
            .filter(|(i, k)| i == *k)
            .map(|(i, _)| feasible[i])
            .collect();
        let costs: Vec<Vec<f64>> = distinct
            .iter()
            .map(|i| candidates[*i].cost_vector.clone())
            .collect();
        let extreme = |pick: fn(f64, f64) -> f64, from: f64| -> Vec<f64> {
            (0..ids.len())
                .map(|k| costs.iter().map(|c| c[k]).fold(from, pick))
                .collect()
        };
        let (ideal, nadir) = if costs.is_empty() {
            (Vec::new(), Vec::new())
        } else {
            (
                extreme(f64::min, f64::INFINITY),
                extreme(f64::max, f64::NEG_INFINITY),
            )
        };
        let scales: Vec<f64> = ideal
            .iter()
            .zip(&nadir)
            .map(|(a, b)| if b > a { b - a } else { 1.0 })
            .collect();
        let by = nondominated(&costs, &scales, spec.archive.dominance_tolerance);
        let mut archive: Vec<usize> = (0..distinct.len()).filter(|i| by[*i].is_none()).collect();
        archive.sort_by(|a, b| {
            costs[*a][primary]
                .total_cmp(&costs[*b][primary])
                .then(a.cmp(b))
        });
        let dominated: Vec<DominatedCandidate> = by
            .iter()
            .enumerate()
            .filter_map(|(i, d)| {
                d.map(|d| DominatedCandidate {
                    candidate: distinct[i],
                    dominated_by: d.count,
                    example_dominator: distinct[d.example],
                })
            })
            .collect();
        let front: Vec<usize> = archive.iter().map(|i| distinct[*i]).collect();
        let selection = Selection {
            status: if !front.is_empty() {
                SelectionStatus::ParetoFront
            } else if candidates
                .iter()
                .any(|c| c.status == CandidateStatus::Evaluated)
            {
                SelectionStatus::Infeasible
            } else {
                SelectionStatus::NoEvaluableCandidate
            },
            selected: None,
            ties: Vec::new(),
            least_infeasible: Vec::new(),
            active_constraints: Vec::new(),
            tightest_constraint: None,
            front: front.clone(),
            rule: "the nondominated archive of the feasible candidates the traversal reached, an \
approximation of the front; a choice from it, where one is declared, is \
`pareto_search.choice`"
                .into(),
        };
        let choice = spec
            .selection
            .as_ref()
            .map(|rule| self.choose(rule, primary, &ids, &front, &candidates))
            .transpose()?;
        let verification = match (&spec.verification, fresh) {
            (Some(v), Some(requests)) => {
                let members: Vec<&CandidateResult> =
                    front.iter().map(|i| &candidates[*i]).collect();
                Some(self.verify_archive(v, &requests, &members, &scales, spec)?)
            }
            _ => None,
        };
        let failed = candidates
            .iter()
            .filter(|c| c.status == CandidateStatus::Failed)
            .count();
        let complete = searched.iter().all(|b| {
            b.traversal.incomplete.is_none() && b.traversal.all().all(|s| s.best.is_some())
        });
        let counts = ParetoCounts {
            subproblems: searched.iter().map(|b| b.traversal.all().count()).sum(),
            subproblems_converged: searched
                .iter()
                .flat_map(|b| b.traversal.all())
                .filter(|s| s.best.is_some())
                .count(),
            attempted: candidates.len(),
            evaluated: candidates.len() - failed,
            failed,
            feasible: feasible.len(),
            duplicate: repeated.len(),
            dominated: dominated.len(),
            nondominated: front.len(),
        };
        let population_digest = canonical_hash(&(
            self.model_hash,
            self.template,
            &self.request.population,
            &self.request.virtual_population,
            &self.request.numerics,
        ))?;
        let result = ParetoSearchResult {
            algorithm: EPSILON_CONSTRAINT_ALGORITHM.into(),
            primary_objective: primary_objective.clone(),
            objectives: ids,
            coordinates: layout
                .free
                .iter()
                .map(|i| self.coordinates()[*i].clone())
                .collect(),
            population_digest,
            branches: searched,
            origins,
            counts,
            normalization: ArchiveNormalization { ideal, nadir },
            duplicates: repeated,
            choice,
            verification,
            every_subproblem_converged: complete,
            note: "A nondominated archive: an approximation of the front, never a certificate of \
it. Traversal objectives are costs, a maximized objective negated. A subproblem whose caps no \
regimen meets is named `infeasible`; one that ended on its budget is not converged, and its last \
point is still a candidate judged like any other."
                .into(),
        };
        Ok((candidates, selection, dominated, result))
    }

    /// Each full coordinate's width: its declared box, or the spread of the points where it has
    /// none (a policy coefficient) or is discrete.
    fn coordinate_widths(&self, points: &[Vec<f64>]) -> Vec<f64> {
        let mut widths = Vec::new();
        for decision in &self.binding.decisions {
            for _ in 0..decision.arity {
                let at = widths.len();
                widths.push(match decision.continuous {
                    Some((l, u, _)) if decision.policy.is_none() => u - l,
                    _ => {
                        let low = points.iter().map(|p| p[at]).fold(f64::INFINITY, f64::min);
                        let high = points
                            .iter()
                            .map(|p| p[at])
                            .fold(f64::NEG_INFINITY, f64::max);
                        if high > low {
                            high - low
                        } else {
                            1.0
                        }
                    }
                });
            }
        }
        widths
    }

    fn choose(
        &self,
        rule: &ArchiveSelection,
        primary: usize,
        ids: &[String],
        front: &[usize],
        candidates: &[CandidateResult],
    ) -> Result<ArchiveChoice> {
        let costs = |i: usize| &candidates[i].cost_vector;
        let lowest = |scored: Vec<(usize, f64)>| {
            scored
                .into_iter()
                .fold(None, |best: Option<(usize, f64)>, (i, s)| match best {
                    Some((_, b)) if b <= s => best,
                    _ => Some((i, s)),
                })
                .map(|(i, _)| i)
        };
        Ok(match rule {
            ArchiveSelection::Weights { weights } => {
                // Normalized over the archive itself: its own ideal and nadir.
                let range = |k: usize| {
                    let low = front
                        .iter()
                        .map(|i| costs(*i)[k])
                        .fold(f64::INFINITY, f64::min);
                    let high = front
                        .iter()
                        .map(|i| costs(*i)[k])
                        .fold(f64::NEG_INFINITY, f64::max);
                    (low, if high > low { high - low } else { 1.0 })
                };
                let ranges: Vec<(f64, f64)> = (0..ids.len()).map(range).collect();
                let scored = front
                    .iter()
                    .map(|i| {
                        let score = ids
                            .iter()
                            .enumerate()
                            .map(|(k, id)| weights[id] * (costs(*i)[k] - ranges[k].0) / ranges[k].1)
                            .sum();
                        (*i, score)
                    })
                    .collect();
                ArchiveChoice {
                    rule: "the lowest weighted sum of the objectives, each scaled from 0 at its \
best to 1 at its worst value in the archive; the first on a tie"
                        .into(),
                    selected: lowest(scored),
                    qualifying: front.to_vec(),
                    reference: None,
                }
            }
            ArchiveSelection::NoWorseThanReference { reference } => {
                let scored = self.evaluate_candidate(candidates.len(), reference.clone());
                if scored.status != CandidateStatus::Evaluated {
                    return Err(invalid(format!(
                        "the reference regimen has no value: {}",
                        scored.failure.unwrap_or_default()
                    )));
                }
                let qualifying: Vec<usize> = front
                    .iter()
                    .copied()
                    .filter(|i| {
                        costs(*i)
                            .iter()
                            .zip(&scored.cost_vector)
                            .all(|(a, b)| a <= b)
                    })
                    .collect();
                ArchiveChoice {
                    rule: "of the members no worse than the reference regimen on every objective, \
exactly and with no penalty in place of the test, the best on the primary objective; none where \
no member qualifies"
                        .into(),
                    selected: lowest(
                        qualifying
                            .iter()
                            .map(|i| (*i, costs(*i)[primary]))
                            .collect(),
                    ),
                    qualifying,
                    reference: Some(scored),
                }
            }
        })
    }

    /// The request over each fresh seed's draws.
    fn fresh_requests(&self, spec: &FreshDrawSpec) -> Result<Vec<crate::request::DecisionRequest>> {
        let PopulationSpec::Population {
            draws,
            quantiles,
            seed,
        } = &self.request.population
        else {
            return Err(invalid(
                "`verification` redraws the population, and this request's `population` has no \
draws: declare `kind: population`, or leave `verification` out",
            ));
        };
        if spec.seeds.is_empty() {
            return Err(invalid("`verification` needs at least one seed"));
        }
        if let Some(own) = seed.filter(|own| spec.seeds.contains(own)) {
            return Err(invalid(format!(
                "`verification` names seed {own}, the search's own: its draws are not fresh"
            )));
        }
        Ok(spec
            .seeds
            .iter()
            .map(|seed| {
                let mut request = self.request.clone();
                request.population = PopulationSpec::Population {
                    draws: spec.draws.unwrap_or(*draws),
                    quantiles: quantiles.clone(),
                    seed: Some(*seed),
                };
                request
            })
            .collect())
    }

    fn verify_archive(
        &self,
        spec: &FreshDrawSpec,
        requests: &[crate::request::DecisionRequest],
        members: &[&CandidateResult],
        scales: &[f64],
        search: &ParetoOptimizeSpec,
    ) -> Result<FreshDrawReport> {
        let mut sets = Vec::new();
        for (request, seed) in requests.iter().zip(&spec.seeds) {
            let fresh = self.rebind(request)?;
            let scored: Vec<CandidateResult> = mantra_exec::map_outer(
                mantra_exec::Axis::Candidate,
                self.policy.num_threads,
                members.len(),
                |i| fresh.evaluate_candidate(members[i].index, members[i].assignment.clone()),
            )?;
            let usable: Vec<usize> = (0..scored.len())
                .filter(|i| scored[*i].status == CandidateStatus::Evaluated && scored[*i].feasible)
                .collect();
            let costs: Vec<Vec<f64>> = usable
                .iter()
                .map(|i| scored[*i].cost_vector.clone())
                .collect();
            let by = nondominated(&costs, scales, search.archive.dominance_tolerance);
            let members = scored
                .into_iter()
                .enumerate()
                .map(|(i, c)| {
                    let at = usable.iter().position(|u| *u == i);
                    FreshDrawMember {
                        candidate: c.index,
                        failure: c.failure.clone(),
                        feasible: c.feasible,
                        violated: c
                            .criteria
                            .iter()
                            .filter(|r| {
                                r.role == Role::HardConstraint && r.satisfied == Some(false)
                            })
                            .map(|r| r.id.clone())
                            .collect(),
                        dominated_by: at
                            .and_then(|a| by[a])
                            .map(|d| members[usable[d.example]].index),
                        regret: at.map(|a| regret(&costs, a, scales)),
                        costs: c.cost_vector,
                    }
                })
                .collect::<Vec<_>>();
            sets.push(FreshDrawSet {
                seed: *seed,
                failed: members.iter().filter(|m| m.failure.is_some()).count(),
                infeasible: members
                    .iter()
                    .filter(|m| m.failure.is_none() && !m.feasible)
                    .count(),
                dominance_reversals: members.iter().filter(|m| m.dominated_by.is_some()).count(),
                members,
            });
        }
        Ok(FreshDrawReport {
            sets,
            note:
                "Each archive member scored again on draws the search never saw. A reversal is a \
member another member dominates there; its regret is the smallest share of the search's objective \
ranges by which a member that dominates it is better on every objective. Failed and infeasible \
members stay in every count."
                    .into(),
        })
    }
}
