//! `mantra qsp pareto` (issue #450, `docs/qsp.md` "Several costs held apart"): a nondominated
//! archive of a calibration whose experiments' or endpoints' residual costs are kept apart instead
//! of summed.
//!
//! Each objective is a `WeightedResidualCost` over its own share of the calibration records; the
//! shares partition them, so the objectives sum to the whole cost. The front is traversed by
//! `mantra_fit::pareto`, the traversal and the dominance rule a dosing decision's archive uses
//! (issue #350), over a declared box of the estimated chart coordinates.
//!
//! An archive says how far one experiment's fit must worsen for another's to improve under this
//! model. It is no posterior and no confidence region: nothing in it is a probability. A member's
//! test is first order at its own point, so the archive approximates the front and certifies
//! nothing about it. The summed cost's own optimum is reported beside it and tested by the same
//! dominance rule, never assumed to be a member.

use crate::compile::{compile, CompilationReport, Origin};
use crate::fit::{refuse_captured_failures, REDUCTION_UNIT};
use crate::measurements::QspMeasurements;
use crate::protocol::{QspProtocol, Split};
use crate::request::{
    Dependence, FailurePolicy, InputDigests, ObjectiveDeclaration, QspCalibrationRequest,
    ResidualTransform, VarianceMeaning, WeightRule, CALIBRATION_REQUEST_SCHEMA,
};
use crate::wrc::{minimize, WeightedResidualCost, WrcStopReason, WrcStopping, WRC_OPTIMIZER};
use mantra_engine::support_likelihood::{sobol_grid, SupportBox};
use mantra_fit::deterministic_calibration::WEIGHTED_RESIDUAL_COST_NAME;
use mantra_fit::global_search::{CoordinateBox, CoordinateRange};
use mantra_fit::pareto::{
    dominates, duplicates, nondominated, traverse, Certificate, DominatedBy, Smooth, SolveStatus,
    Traversal, TraversalConfig, VectorEvaluation, VectorObjective, EPSILON_CONSTRAINT_ALGORITHM,
};
use mantra_fit::OptimizerKind;
use mantra_manifolds::{ManifoldFactor, ProductManifold};
use mantra_model::held::HeldParameterRequest;
use mantra_model::{ModelPackage, RuntimePolicy};
use mantra_types::{ExecutionProvenance, MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

pub const QSP_PARETO_REQUEST_SCHEMA: &str = "mantra.qsp-pareto-request/v1alpha1";
pub const QSP_PARETO_RESULT_SCHEMA: &str = "mantra.qsp-pareto-result/v1alpha1";

/// What the result is, as it states it.
pub const PARETO_CALIBRATION_ESTIMAND: &str =
    "a nondominated archive of the declared residual costs, each held apart: an approximation of \
     their Pareto front under this model, not a posterior and not a confidence region";

fn invalid(message: impl Into<String>) -> MantraError {
    MantraError::Validation(message.into())
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct QspParetoRequest {
    /// Always [`QSP_PARETO_REQUEST_SCHEMA`].
    pub schema_version: String,
    /// The SHA-256 of the exact input files the request was written for, checked when given.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub digests: Option<InputDigests>,
    /// How a record's residual is scored, in every objective alike.
    pub cost: ResidualScoring,
    /// Two or more objectives that partition the calibration experiments' observed records: one
    /// left out, or claimed twice, is refused.
    pub objectives: Vec<CalibrationObjective>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub held: Option<HeldParameterRequest>,
    pub dependence: Dependence,
    pub failure_policy: FailurePolicy,
    /// The box searched: a finite range for every estimated chart coordinate.
    #[serde(rename = "box")]
    pub bounds: Vec<CoordinateBox>,
    pub search: ParetoSearch,
    pub archive: ArchiveTolerances,
}

/// `0.5 * w * (T(y) - T(h))^2` of each record.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ResidualScoring {
    pub transform: ResidualTransform,
    /// As a calibration request's: a measurement row's own `weight` takes precedence.
    pub weights: Vec<WeightRule>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CalibrationObjective {
    pub id: String,
    /// The experiments whose records it holds; absent, every calibration experiment.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub experiments: Option<Vec<String>>,
    /// The endpoints whose records it holds; absent, every endpoint.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub endpoints: Option<Vec<String>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ParetoSearch {
    /// The objective minimized while each other one is held under a cap.
    pub primary_objective: String,
    /// Caps on each other objective, from its best value to its value at the others' optima.
    #[serde(default = "default_caps")]
    pub caps_per_objective: usize,
    #[serde(default = "default_subproblems")]
    pub maximum_subproblems: usize,
    #[serde(default = "default_starts")]
    pub starts_per_subproblem: usize,
    #[serde(default = "default_iterations")]
    pub maximum_iterations: usize,
    /// Scrambled Sobol' points of the box tried as starts beside the package's values.
    #[serde(default)]
    pub additional_starts: usize,
    /// The seed of those points; required with them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
}

fn default_caps() -> usize {
    TraversalConfig::default().caps_per_objective
}
fn default_subproblems() -> usize {
    TraversalConfig::default().maximum_subproblems
}
fn default_starts() -> usize {
    TraversalConfig::default().starts_per_subproblem
}
fn default_iterations() -> usize {
    TraversalConfig::default().maximum_iterations
}

/// The archive's rule. A point dominates another where no objective is worse by more than
/// `dominance`, one is better by more than it, and the sum is better, each objective in units of
/// its range over the single-objective optima.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ArchiveTolerances {
    pub dominance: f64,
    /// Two points are one where every coordinate agrees within this fraction of its box's width.
    pub duplicate: f64,
}

impl QspParetoRequest {
    pub fn validate(&self) -> Result<()> {
        if self.schema_version != QSP_PARETO_REQUEST_SCHEMA {
            return Err(invalid(format!(
                "unsupported QSP Pareto request schema {} (expected {QSP_PARETO_REQUEST_SCHEMA})",
                self.schema_version
            )));
        }
        if self.objectives.len() < 2 {
            return Err(invalid(
                "a Pareto calibration holds at least two objectives apart; one is `mantra qsp fit`",
            ));
        }
        let mut seen = BTreeSet::new();
        for objective in &self.objectives {
            if objective.id.is_empty() || !seen.insert(objective.id.as_str()) {
                return Err(invalid(format!(
                    "objective id `{}` is empty or declared twice",
                    objective.id
                )));
            }
        }
        self.primary()?;
        for (name, value) in [
            ("dominance", self.archive.dominance),
            ("duplicate", self.archive.duplicate),
        ] {
            if !(value.is_finite() && (0.0..1.0).contains(&value)) {
                return Err(invalid(format!(
                    "archive.{name} is a fraction in [0, 1), not {value}"
                )));
            }
        }
        if (self.search.additional_starts > 0) != self.search.seed.is_some() {
            return Err(invalid(
                "`additional_starts` and `seed` are declared together: the seed scrambles the \
                 additional starts and nothing else",
            ));
        }
        Ok(())
    }

    fn primary(&self) -> Result<usize> {
        let id = &self.search.primary_objective;
        self.objectives
            .iter()
            .position(|o| o.id == *id)
            .ok_or_else(|| {
                invalid(format!(
                    "primary_objective `{id}` is not a declared objective"
                ))
            })
    }

    /// The calibration of the summed cost, as the compile path and the cost read one.
    fn calibration(&self) -> QspCalibrationRequest {
        QspCalibrationRequest {
            schema_version: CALIBRATION_REQUEST_SCHEMA.into(),
            digests: self.digests.clone(),
            objective: ObjectiveDeclaration::WeightedResidualCost {
                transform: self.cost.transform,
                variance_meaning: VarianceMeaning::Uninterpreted,
                weights: self.cost.weights.clone(),
            },
            held: self.held.clone(),
            dependence: self.dependence,
            failure_policy: self.failure_policy,
            optimizer: WRC_OPTIMIZER.into(),
            max_iterations: Some(self.search.maximum_iterations),
            predicted_decrease_tolerance: None,
            trust_region_step: Default::default(),
            global_search: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct QspParetoResult {
    pub schema_version: String,
    pub estimand: String,
    /// The law of each objective: a residual cost, never a log likelihood.
    pub objective_name: String,
    pub reduction_unit: String,
    pub algorithm: String,
    pub protocol: String,
    /// The compiled inputs; its `request` digest is this request's.
    pub compilation: CompilationReport,
    pub objectives: Vec<ObjectiveShare>,
    pub coordinates: Vec<SearchedCoordinate>,
    /// The package's residual parameters, which no cost reads.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub residual_parameters_not_read: Vec<String>,
    /// Each objective's best and worst value among the single-objective optima, the units of the
    /// dominance rule; absent where an objective had no converged optimum.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub normalization: Option<Normalization>,
    pub archive_tolerances: ArchiveTolerances,
    /// The archive, in the order of the first objective.
    pub members: Vec<ArchiveMember>,
    /// Converged solutions another one dominates.
    pub dominated: Vec<DominatedSolution>,
    pub counts: SolveCounts,
    /// The optimum of the objectives' sum, held to the same rule; absent without a normalization.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub summed_cost: Option<SummedCost>,
    /// Every subproblem, its starts and how each ended.
    pub traversal: Traversal,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub execution: Option<ExecutionProvenance>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ObjectiveShare {
    pub id: String,
    /// The observed records it scores, by `EXPERIMENT/ENDPOINT`.
    pub records: BTreeMap<String, usize>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SearchedCoordinate {
    pub coordinate: String,
    pub parameter: String,
    pub unit: String,
    /// The box, in the chart coordinate.
    pub lower: f64,
    pub upper: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Normalization {
    pub ideal: Vec<f64>,
    pub nadir: Vec<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ArchiveMember {
    pub id: String,
    /// The objectives' values, in `objectives`' order.
    pub values: Vec<f64>,
    /// The chart coordinates, in `coordinates`' order, and the parameters' natural values.
    pub point: Vec<f64>,
    pub parameters: Vec<f64>,
    /// Coordinates on a side of the box, which holds them there rather than the data.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub at_box: Vec<String>,
    /// The first-order test it met at its own point, in the scaled problem.
    pub certificate: Certificate,
    /// The subproblem it came from: the objective minimized and the caps on the others.
    pub minimized: String,
    pub caps: Vec<Option<f64>>,
    /// Other solutions that reached the same point.
    pub repeats: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DominatedSolution {
    pub values: Vec<f64>,
    pub point: Vec<f64>,
    /// How many archive members dominate it, and the first. Under a positive tolerance dominance
    /// is not transitive, so a solution another dominated one excludes can have no member over it.
    pub dominated_by: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub example: Option<String>,
}

/// Every solve started, by how it ended: only a converged one can enter the archive.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SolveCounts {
    pub subproblems: usize,
    pub subproblems_unsolved: usize,
    pub solves: usize,
    pub converged: usize,
    pub budget: usize,
    pub infeasible: usize,
    pub not_differentiable: usize,
    pub failed: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SummedCost {
    pub converged: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<WrcStopReason>,
    pub total: f64,
    pub values: Vec<f64>,
    pub point: Vec<f64>,
    pub parameters: Vec<f64>,
    pub position: SummedCostPosition,
}

/// Where the summed cost's optimum lies against the archive.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum SummedCostPosition {
    /// No member dominates it.
    NotDominated,
    /// Members dominate it: it is no Pareto point.
    Dominated { count: usize, example: String },
    /// It lies outside the declared box, so the archive says nothing of it.
    OutsideBox,
}

struct Costs<'a, 'b> {
    cost: &'b WeightedResidualCost<'a>,
    groups: usize,
    group_of: &'b BTreeMap<usize, usize>,
}

impl Costs<'_, '_> {
    fn at(&self, z: &[f64]) -> Result<Vec<crate::wrc::PopulationCost>> {
        self.cost
            .evaluate_groups(z, self.groups, &|row| self.group_of[&row])
    }

    fn values(&self, z: &[f64]) -> Result<Vec<f64>> {
        Ok(self.at(z)?.into_iter().map(|c| c.cost).collect())
    }
}

impl VectorObjective for Costs<'_, '_> {
    fn evaluate(&self, natural: &[f64]) -> Result<VectorEvaluation> {
        Ok(VectorEvaluation {
            objectives: self
                .at(natural)?
                .into_iter()
                .map(|c| Smooth {
                    value: c.cost,
                    gradient: c.gradient,
                })
                .collect(),
            constraints: Vec::new(),
            note: None,
        })
    }
}

/// The objective of each scored record, by its source row, and each objective's records. A record
/// in none or in two is refused by its experiment and endpoint.
fn partition(
    request: &QspParetoRequest,
    protocol: &QspProtocol,
    measurements: &QspMeasurements,
    report: &CompilationReport,
    scored: &BTreeSet<usize>,
) -> Result<(BTreeMap<usize, usize>, Vec<ObjectiveShare>)> {
    for objective in &request.objectives {
        for id in objective.experiments.iter().flatten() {
            match protocol.experiment(id) {
                None => {
                    return Err(invalid(format!(
                        "objective `{}` names experiment {id}, which the protocol does not declare",
                        objective.id
                    )))
                }
                Some(e) if e.split != Split::Calibration => {
                    return Err(invalid(format!(
                        "objective `{}` names experiment {id}, a validation experiment: no \
                         objective reads one",
                        objective.id
                    )))
                }
                Some(_) => {}
            }
        }
    }
    let mut shares: Vec<ObjectiveShare> = request
        .objectives
        .iter()
        .map(|o| ObjectiveShare {
            id: o.id.clone(),
            records: BTreeMap::new(),
        })
        .collect();
    let mut group_of = BTreeMap::new();
    for row in &report.source_rows {
        let Origin::Measurement { index } = row.origin else {
            continue;
        };
        if !scored.contains(&row.source_row) {
            continue;
        }
        let measured = &measurements.rows[index];
        let holds = |list: &Option<Vec<String>>, id: &String| {
            list.as_ref().is_none_or(|ids| ids.contains(id))
        };
        let claimed: Vec<usize> = request
            .objectives
            .iter()
            .enumerate()
            .filter(|(_, o)| {
                holds(&o.experiments, &measured.experiment)
                    && holds(&o.endpoints, &measured.endpoint)
            })
            .map(|(g, _)| g)
            .collect();
        let place = format!("{}/{}", measured.experiment, measured.endpoint);
        let &[group] = claimed.as_slice() else {
            return Err(invalid(if claimed.is_empty() {
                format!(
                    "no objective holds the records of {place}: every calibration record belongs \
                     to one objective, so that none is left out unsaid"
                )
            } else {
                format!(
                    "objectives `{}` and `{}` both hold the records of {place}: one counted twice \
                     would weigh twice",
                    request.objectives[claimed[0]].id, request.objectives[claimed[1]].id
                )
            }));
        };
        group_of.insert(row.source_row, group);
        *shares[group].records.entry(place).or_insert(0) += 1;
    }
    if let Some(empty) = shares.iter().find(|s| s.records.is_empty()) {
        return Err(invalid(format!(
            "objective `{}` holds no observed calibration record",
            empty.id
        )));
    }
    Ok((group_of, shares))
}

/// Each coordinate's declared sides, in chart order.
fn resolve_box(
    labels: &[String],
    start: &[f64],
    declared: &[CoordinateBox],
) -> Result<Vec<(f64, f64)>> {
    let mut sides: Vec<Option<(f64, f64)>> = vec![None; labels.len()];
    for one in declared {
        let i = labels.iter().position(|l| *l == one.label).ok_or_else(|| {
            invalid(format!(
                "box: the cost has no estimated coordinate {} (it has: {})",
                one.label,
                labels.join(", ")
            ))
        })?;
        if one.scale.is_some() {
            return Err(invalid(format!(
                "box: {} declares a scale; the traversal measures every coordinate by its box's \
                 width and reads none",
                one.label
            )));
        }
        let (low, high) = match one.range {
            CoordinateRange::Absolute([a, b]) => (a, b),
            CoordinateRange::Offset([a, b]) => (start[i] + a, start[i] + b),
        };
        if !(low.is_finite() && high.is_finite() && low < high) {
            return Err(invalid(format!(
                "box: the range of {} is [{low}, {high}]; it needs finite sides and an interior",
                one.label
            )));
        }
        if !(low..=high).contains(&start[i]) {
            return Err(invalid(format!(
                "box: the package's {} = {} is outside [{low}, {high}]; a start is refused, never \
                 clipped",
                one.label, start[i]
            )));
        }
        if sides[i].replace((low, high)).is_some() {
            return Err(invalid(format!("box: {} is given twice", one.label)));
        }
    }
    labels
        .iter()
        .zip(sides)
        .map(|(l, s)| s.ok_or_else(|| invalid(format!("box: {l} has no range"))))
        .collect()
}

/// Calibrates `protocol` under `request`'s objectives, held apart.
pub fn run(
    package: &ModelPackage,
    protocol: &QspProtocol,
    measurements: &QspMeasurements,
    request: &QspParetoRequest,
    policy: &RuntimePolicy,
) -> Result<QspParetoResult> {
    refuse_captured_failures(policy)?;
    if !policy.execution.ode_gradient.is_forward() {
        return Err(invalid(format!(
            "{WEIGHTED_RESIDUAL_COST_NAME} reads its residuals' Jacobian, which neither adjoint \
             gradient forms (`--ode-gradient`)"
        )));
    }
    request.validate()?;
    let primary = request.primary()?;
    let calibration = request.calibration();
    let mut compiled = compile(package, protocol, Some(measurements), Some(&calibration))?;
    compiled.report.digests.request = Some(crate::compile::digest_of(request)?);
    let population = compiled.split(Split::Calibration);
    let plan = &compiled.plan;
    let cost = WeightedResidualCost::new(
        &compiled,
        plan,
        &population,
        measurements,
        &calibration,
        request.cost.transform,
        policy,
    )?;
    let scored: BTreeSet<usize> = cost
        .records
        .iter()
        .flat_map(|r| r.keys().copied())
        .collect();
    let (group_of, objectives) =
        partition(request, protocol, measurements, &compiled.report, &scored)?;
    let labels = plan.fixed_coordinate_labels();
    let start = plan.fixed_coordinates();
    let sides = resolve_box(&labels, &start, &request.bounds)?;
    let widths: Vec<f64> = sides.iter().map(|(l, u)| u - l).collect();

    let mut starts = vec![start.clone()];
    if let Some(seed) = request.search.seed {
        let region = SupportBox {
            lower: sides.iter().map(|s| s.0).collect(),
            upper: sides.iter().map(|s| s.1).collect(),
        };
        starts.extend(sobol_grid(&region, request.search.additional_starts, seed)?);
    }
    let costs = Costs {
        cost: &cost,
        groups: objectives.len(),
        group_of: &group_of,
    };
    // The package's point must have every objective: a protocol that fails at its own start is
    // named, as `qsp fit` names it.
    costs.values(&start)?;
    let config = TraversalConfig {
        primary,
        caps_per_objective: request.search.caps_per_objective,
        maximum_subproblems: request.search.maximum_subproblems,
        starts_per_subproblem: request.search.starts_per_subproblem,
        maximum_iterations: request.search.maximum_iterations,
        ..TraversalConfig::default()
    };
    let manifold = ProductManifold {
        factors: vec![ManifoldFactor::Bounded {
            bounds: sides.clone(),
        }],
    };
    let traversal = traverse(
        &manifold,
        &costs,
        objectives.len(),
        &starts,
        &config,
        policy.num_threads,
    )?;

    let mut counts = SolveCounts::default();
    for problem in traversal.all() {
        counts.subproblems += 1;
        counts.subproblems_unsolved += usize::from(problem.best.is_none());
        for solve in &problem.solves {
            counts.solves += 1;
            *match solve.status {
                SolveStatus::Converged => &mut counts.converged,
                SolveStatus::Budget => &mut counts.budget,
                SolveStatus::Infeasible => &mut counts.infeasible,
                SolveStatus::NotDifferentiable => &mut counts.not_differentiable,
                SolveStatus::Failed => &mut counts.failed,
            } += 1;
        }
    }

    let natural = |z: &[f64]| -> Result<Vec<f64>> {
        let at = plan.with_free_fixed_coordinates(z)?;
        Ok(at
            .fixed_parameter_ids
            .iter()
            .map(|id| value_of(&at, id))
            .collect())
    };
    let normalization = traversal.incomplete.is_none().then(|| Normalization {
        ideal: traversal.ideal.clone(),
        nadir: traversal.nadir.clone(),
    });
    let mut members = Vec::new();
    let mut dominated = Vec::new();
    let mut summed_cost = None;
    if let Some(range) = &normalization {
        let scales: Vec<f64> = range
            .ideal
            .iter()
            .zip(&range.nadir)
            .map(|(a, b)| if b > a { b - a } else { b.abs().max(1.0) })
            .collect();
        let tolerance = request.archive.dominance;
        let solved: Vec<_> = traversal
            .all()
            .flat_map(|p| p.solves.iter().map(move |s| (p, s)))
            .filter(|(_, s)| s.status == SolveStatus::Converged)
            .filter_map(|(p, s)| Some((p, s, s.point.as_ref()?, s.certificate?)))
            .collect();
        let points: Vec<Vec<f64>> = solved.iter().map(|s| s.2.clone()).collect();
        let first = duplicates(&points, &widths, request.archive.duplicate);
        let kept: Vec<usize> = (0..solved.len()).filter(|i| first[*i] == *i).collect();
        let values: Vec<Vec<f64>> = kept
            .iter()
            .map(|i| solved[*i].1.objectives.clone())
            .collect();
        let verdicts: Vec<Option<DominatedBy>> = nondominated(&values, &scales, tolerance);
        let mut order: Vec<usize> = (0..kept.len()).filter(|k| verdicts[*k].is_none()).collect();
        order.sort_by(|a, b| {
            let by_value = values[*a]
                .iter()
                .zip(&values[*b])
                .map(|(x, y)| x.total_cmp(y));
            by_value
                .fold(std::cmp::Ordering::Equal, std::cmp::Ordering::then)
                .then(a.cmp(b))
        });
        for (n, k) in order.iter().enumerate() {
            let (problem, solve, point, certificate) = solved[kept[*k]];
            members.push(ArchiveMember {
                id: format!("p{:03}", n + 1),
                values: solve.objectives.clone(),
                point: point.clone(),
                parameters: natural(point)?,
                at_box: labels
                    .iter()
                    .zip(point.iter().zip(&sides))
                    .filter(|(_, (x, (l, u)))| (*x - l).min(u - *x) <= 1e-6 * (u - l))
                    .map(|(l, _)| l.clone())
                    .collect(),
                certificate,
                minimized: objectives[problem.minimized].id.clone(),
                caps: problem.caps.clone(),
                repeats: first.iter().filter(|f| **f == kept[*k]).count() - 1,
            });
        }
        // Dominance is asked of the archive itself, so an example is always a member.
        let dominators = |v: &[f64]| -> Vec<&ArchiveMember> {
            members
                .iter()
                .filter(|m| dominates(&m.values, v, &scales, tolerance))
                .collect()
        };
        for (k, verdict) in verdicts.iter().enumerate() {
            if verdict.is_some() {
                let by = dominators(&values[k]);
                dominated.push(DominatedSolution {
                    values: values[k].clone(),
                    point: points[kept[k]].clone(),
                    dominated_by: by.len(),
                    example: by.first().map(|m| m.id.clone()),
                });
            }
        }
        summed_cost = Some(summed(
            request,
            &cost,
            &costs,
            &start,
            &members,
            &sides,
            &natural,
            &dominators,
        )?);
    }
    let residual_parameters_not_read = plan
        .residual_parameter_ids()
        .into_iter()
        .map(|id| id.0)
        .collect();
    let coordinates = labels
        .iter()
        .zip(&plan.fixed_parameter_ids)
        .zip(&sides)
        .map(|((coordinate, id), (lower, upper))| SearchedCoordinate {
            coordinate: coordinate.clone(),
            parameter: id.0.clone(),
            unit: plan
                .model
                .parameters
                .iter()
                .find(|p| p.id == *id)
                .map(|p| p.unit.symbol.clone())
                .unwrap_or_default(),
            lower: *lower,
            upper: *upper,
        })
        .collect();
    Ok(QspParetoResult {
        schema_version: QSP_PARETO_RESULT_SCHEMA.into(),
        estimand: PARETO_CALIBRATION_ESTIMAND.into(),
        objective_name: WEIGHTED_RESIDUAL_COST_NAME.into(),
        reduction_unit: REDUCTION_UNIT.into(),
        algorithm: EPSILON_CONSTRAINT_ALGORITHM.into(),
        protocol: protocol.id.clone(),
        objectives,
        coordinates,
        residual_parameters_not_read,
        normalization,
        archive_tolerances: request.archive,
        members,
        dominated,
        counts,
        summed_cost,
        traversal,
        execution: (!policy.execution.is_default()).then(|| policy.execution.provenance()),
        compilation: compiled.report,
    })
}

fn value_of(plan: &mantra_model::ExecutableModelPlan, id: &mantra_types::SemanticId) -> f64 {
    plan.model
        .parameters
        .iter()
        .find(|p| p.id == *id)
        .map_or(f64::NAN, |p| p.value)
}

/// The summed cost minimized as `qsp fit` minimizes it, from the package's values and from the
/// member with the lowest sum, the lower end kept.
#[allow(clippy::too_many_arguments)]
fn summed<'m>(
    request: &QspParetoRequest,
    cost: &WeightedResidualCost<'_>,
    costs: &Costs<'_, '_>,
    start: &[f64],
    members: &[ArchiveMember],
    sides: &[(f64, f64)],
    natural: &dyn Fn(&[f64]) -> Result<Vec<f64>>,
    dominators: &dyn Fn(&[f64]) -> Vec<&'m ArchiveMember>,
) -> Result<SummedCost> {
    let stopping = WrcStopping {
        max_iterations: Some(request.search.maximum_iterations),
        predicted_decrease_tolerance: None,
    };
    let total = |v: &[f64]| v.iter().sum::<f64>();
    let nearest = members
        .iter()
        .min_by(|a, b| total(&a.values).total_cmp(&total(&b.values)));
    let mut best: Option<(f64, Vec<f64>, crate::wrc::WrcOptimum)> = None;
    for from in std::iter::once(start).chain(nearest.map(|m| m.point.as_slice())) {
        let optimum = minimize(cost, from, &stopping, OptimizerKind::Rtr, None)?;
        let values = costs.values(&optimum.coordinates)?;
        let sum = total(&values);
        if best.as_ref().is_none_or(|(b, _, _)| sum < *b) {
            best = Some((sum, values, optimum));
        }
    }
    let (sum, values, optimum) = best.expect("the package's values are always a start");
    let inside = optimum
        .coordinates
        .iter()
        .zip(sides)
        .all(|(x, (l, u))| l <= x && x <= u);
    let position = if inside {
        let by = dominators(&values);
        match by.first() {
            None => SummedCostPosition::NotDominated,
            Some(m) => SummedCostPosition::Dominated {
                count: by.len(),
                example: m.id.clone(),
            },
        }
    } else {
        SummedCostPosition::OutsideBox
    };
    Ok(SummedCost {
        converged: optimum.converged,
        reason: optimum.reason,
        total: sum,
        values,
        parameters: natural(&optimum.coordinates)?,
        point: optimum.coordinates,
        position,
    })
}
