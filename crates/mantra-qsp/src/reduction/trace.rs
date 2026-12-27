//! Tracing a weak direction of the prediction manifold to a candidate boundary (issue #445): the
//! scaled Jacobian at the anchor by a singular value decomposition, both signs of the weakest
//! resolved direction followed along the geodesic of the pullback metric `G = J'J` in its embedded
//! form `J'J v' = -J' D^2 r[v, v]`, solved through the same decomposition (never the normal
//! equations), and every branch's outcome by name.

use mantra_manifolds::{
    integrate_second_order_path, SecondOrderPathConfig, SecondOrderTermination,
};
use mantra_model::{GenericOdeSolverPolicy, ModelPackage, RuntimePolicy};
use mantra_types::{MantraError, Result};
use nalgebra::{DMatrix, DVector};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::qoi::{Order, QoiKey, QoiModel};
use super::request::{ReductionRequest, TraceSettings};
use crate::protocol::{QspProtocol, Split};

pub const REDUCTION_TRACE_SCHEMA: &str = "mantra.reduction-trace/v1alpha1";

/// The metric's name and what it is.
pub const METRIC_NAME: &str = "prediction_gauss_newton_pullback";
const METRIC_DESCRIPTION: &str = "G = J'J of the scaled design QoIs r_i = h_i / s_i in the plan's \
     fixed chart: deterministic structural predictions, no random effect, fixed scales. It is the \
     expected Fisher information of an independent Gaussian law of the QoIs with constant \
     variances s_i^2 only where that law is declared; tolerances and scales alone carry no \
     likelihood claim.";

/// The input files' digests, as the caller read them.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ReductionInputs {
    pub model_sha256: String,
    pub protocol_sha256: String,
    pub request_sha256: String,
    pub runtime_policy_sha256: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ReductionTrace {
    pub schema_version: String,
    pub inputs: ReductionInputs,
    /// The parent package's semantic hash.
    pub model_semantic_hash: String,
    /// The ODE policy the predictions were solved under.
    pub solver: SolverProvenance,
    pub metric: String,
    pub metric_description: String,
    /// The free coordinates in the order of every vector of this report.
    pub chart: Vec<ChartCoordinate>,
    pub qois: Vec<QoiAnchor>,
    pub anchor: AnchorSpectrum,
    pub branches: Vec<Branch>,
    /// No validation QoI was declared: nothing built from this trace can be accepted.
    pub exploratory: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SolverProvenance {
    pub relative_tolerance: f64,
    pub absolute_tolerance: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ChartCoordinate {
    pub label: String,
    pub parameter: String,
    pub unit: String,
    pub anchor_value: f64,
    pub anchor_coordinate: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct QoiAnchor {
    pub experiment: String,
    pub endpoint: String,
    pub time: f64,
    pub scale: f64,
    pub anchor_prediction: f64,
}

/// The scaled Jacobian's spectrum at the anchor.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AnchorSpectrum {
    /// Descending.
    pub singular_values: Vec<f64>,
    /// The weakest right singular vector, its largest entry positive.
    pub weakest_direction: Vec<f64>,
    /// Smallest over largest singular value.
    pub rank_ratio: f64,
    /// Smallest over second smallest; absent with one coordinate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub separation: Option<f64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum BranchSign {
    /// Along the weakest direction as reported.
    Plus,
    Minus,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum BranchOutcome {
    BoundaryCandidate,
    NoBoundaryWithinBudget,
    ParameterBoxHit,
    RankDeficientAnchor,
    UnresolvedDirection,
    SolverOrDerivativeFailure,
    RefinementDisagreement,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Branch {
    pub sign: BranchSign,
    pub outcome: BranchOutcome,
    pub detail: String,
    /// Affine time reached: the prediction-space arc length at unit metric speed.
    pub length: f64,
    pub accepted_steps: usize,
    pub rejected_steps: usize,
    /// Evaluations of `D^2 r[v, v]` and of the Jacobian at accepted points.
    pub acceleration_evaluations: usize,
    pub point_evaluations: usize,
    /// `max |v'Gv - 1|` over the accepted points.
    pub max_speed_drift: f64,
    pub points: Vec<TracePoint>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub boundary: Option<BoundaryEvidence>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refinement: Option<Refinement>,
}

/// One accepted point of a branch.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TracePoint {
    pub time: f64,
    pub coordinates: Vec<f64>,
    pub velocity: Vec<f64>,
    pub singular_values: Vec<f64>,
    pub weakest_direction: Vec<f64>,
    /// `|r(c) - r(c_0)|`, Euclidean in scaled units.
    pub displacement: f64,
}

/// The point where every clause of the boundary rule held.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BoundaryEvidence {
    pub time: f64,
    pub singular_value_decline: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub separation: Option<f64>,
    pub plateau_motion: f64,
    pub loading_cosine: f64,
    /// Each coordinate's share of the unit chart velocity, and where it went.
    pub loads: Vec<CoordinateLoad>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CoordinateLoad {
    pub label: String,
    pub velocity_load: f64,
    pub weakest_load: f64,
    pub coordinate_change: f64,
    pub value: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Refinement {
    pub refinement_factor: f64,
    pub outcome: BranchOutcome,
    pub length: f64,
    pub accepted_steps: usize,
    /// `|cos|` of the two traces' weakest directions at their boundary points.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub loading_cosine: Option<f64>,
}

/// The `p` singular values (descending) and right singular vectors (in the same order). Fewer
/// rows than coordinates are completed by rows of zeros, so that the null directions they leave
/// are among the vectors, at singular value zero.
pub(crate) fn decompose(jacobian: &[Vec<f64>], p: usize) -> (Vec<f64>, Vec<Vec<f64>>) {
    let n = jacobian.len();
    let matrix = DMatrix::from_fn(n.max(p), p, |i, j| if i < n { jacobian[i][j] } else { 0.0 });
    let mut svd = nalgebra::SVD::new(matrix, false, true);
    svd.sort_by_singular_values();
    let v_t = svd.v_t.expect("asked for V'");
    let values: Vec<f64> = svd.singular_values.iter().copied().collect();
    let vectors = (0..values.len())
        .map(|k| (0..p).map(|j| v_t[(k, j)]).collect())
        .collect();
    (values, vectors)
}

/// `u` with its largest-magnitude entry positive.
pub(super) fn oriented(mut u: Vec<f64>) -> Vec<f64> {
    let largest = u
        .iter()
        .copied()
        .fold(0.0_f64, |m, x| if x.abs() > m.abs() { x } else { m });
    if largest < 0.0 {
        u.iter_mut().for_each(|x| *x = -*x);
    }
    u
}

pub(super) fn norm(u: &[f64]) -> f64 {
    u.iter().map(|x| x * x).sum::<f64>().sqrt()
}

pub(super) fn abs_cosine(a: &[f64], b: &[f64]) -> f64 {
    let dot: f64 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    (dot / (norm(a) * norm(b))).abs()
}

/// The weakest direction of a Jacobian with `p >= 2` columns, or the smallest of one column.
pub(super) fn weakest(values: &[f64], vectors: &[Vec<f64>]) -> (f64, Vec<f64>, Option<f64>) {
    let p = values.len();
    let smallest = values[p - 1];
    let separation = (p >= 2).then(|| smallest / values[p - 2]);
    (smallest, oriented(vectors[p - 1].clone()), separation)
}

/// A metric `G = T'T` over chart coordinates given by its tangent rows, with what a branch reads
/// at a point: the scaled predictions of a protocol (`PredictionField`) or the population laws of
/// a design (`super::population`, issue #446). One tracer integrates either.
pub(super) trait MetricField {
    /// What the plateau and the displacement are distances between.
    type State;
    fn labels(&self) -> &[String];
    /// The tangent rows and the state at `c`.
    fn at(&self, c: &[f64]) -> Result<(Vec<Vec<f64>>, Self::State)>;
    /// The geodesic's `v'` at `(c, v)`; refused where the smallest singular value is below
    /// `rank_tolerance` of the largest.
    fn acceleration(&self, c: &[f64], v: &[f64], rank_tolerance: f64) -> Result<Vec<f64>>;
    fn distance(&self, a: &Self::State, b: &Self::State) -> f64;
    /// Each coordinate's natural value at `c`.
    fn natural_values(&self, c: &[f64]) -> Option<Vec<f64>>;
    /// A limit of the chart other than the box that `c` has reached, by name.
    fn chart_limit(&self, _c: &[f64]) -> Option<String> {
        None
    }
    /// A further clause of the boundary rule, read over the accepted points.
    fn approaches_limit(&self, _points: &[TracePoint]) -> bool {
        true
    }
    /// The largest `|v'Gv - 1|` a path may show.
    fn max_speed_drift(&self) -> f64 {
        f64::INFINITY
    }
    /// The largest error of the field's own derivatives since it was last asked.
    fn take_derivative_error(&self) -> f64 {
        0.0
    }
    /// Why the last acceleration was refused, where the field tells the reasons apart.
    fn refusal(&self) -> Option<BranchStop> {
        None
    }
}

/// Why a branch ended, finer than its [`BranchOutcome`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum BranchStop {
    /// Every clause of the boundary rule held.
    BoundaryRule,
    AffineTimeBudget,
    StepBudget,
    ParameterBox,
    /// The random effects' covariance reached the declared pivot floor.
    CovariancePivotFloor,
    /// The smallest singular value fell below the rank tolerance before the boundary rule held.
    SensitivityCollapse,
    /// The field could not be evaluated.
    EvaluationRefused,
    /// The metric's derivatives did not agree under their own refinement.
    DerivativeUnresolved,
    /// The metric speed drifted past its declared bound.
    SpeedDrift,
    StepUnderflow,
    NonFiniteState,
    AnchorRankDeficient,
    DirectionUnresolved,
    /// The boundary did not survive the refined trace.
    RefinementDisagreed,
}

/// The protocol's scaled predictions as a field: the embedded form of the geodesic equation.
struct PredictionField<'a> {
    model: &'a QoiModel,
    labels: Vec<String>,
    solver: GenericOdeSolverPolicy,
}

impl MetricField for PredictionField<'_> {
    type State = Vec<f64>;

    fn labels(&self) -> &[String] {
        &self.labels
    }

    fn at(&self, c: &[f64]) -> Result<(Vec<Vec<f64>>, Vec<f64>)> {
        let evaluation = self
            .model
            .evaluate(c, Order::Jacobian, self.solver)?
            .complete()?;
        let r = evaluation.scaled(&self.model.keys);
        Ok((evaluation.jacobian, r))
    }

    fn acceleration(&self, c: &[f64], v: &[f64], rank_tolerance: f64) -> Result<Vec<f64>> {
        let p = c.len();
        let evaluation = self
            .model
            .evaluate(c, Order::Directional(v), self.solver)?
            .complete()?;
        let (values, _) = decompose(&evaluation.jacobian, p);
        if values[p - 1] < rank_tolerance * values[0] {
            return Err(MantraError::Numerical(
                "the Jacobian is not resolved at this point (below the rank tolerance)".into(),
            ));
        }
        let n = evaluation.jacobian.len();
        let jacobian = DMatrix::from_fn(n, p, |i, j| evaluation.jacobian[i][j]);
        let rhs = DVector::from_iterator(n, evaluation.second.iter().map(|x| -x));
        let svd = nalgebra::SVD::new(jacobian, true, true);
        let solved = svd
            .solve(&rhs, rank_tolerance * values[0])
            .map_err(|e| MantraError::Numerical(format!("least-squares solve failed: {e}")))?;
        Ok(solved.iter().copied().collect())
    }

    fn distance(&self, a: &Vec<f64>, b: &Vec<f64>) -> f64 {
        norm(&a.iter().zip(b).map(|(a, b)| a - b).collect::<Vec<_>>())
    }

    fn natural_values(&self, c: &[f64]) -> Option<Vec<f64>> {
        let moved = self.model.compiled.plan.with_free_fixed_coordinates(c);
        let values = moved.ok()?.fixed_parameter_values();
        Some(values.into_iter().map(|(_, value)| value).collect())
    }
}

/// Checks the request against the protocol: every design QoI on a calibration experiment, every
/// validation QoI on a validation experiment.
pub(crate) fn check_splits(protocol: &QspProtocol, request: &ReductionRequest) -> Result<()> {
    let split_of = |id: &str| {
        protocol
            .experiments
            .iter()
            .find(|e| e.id == id)
            .map(|e| e.split)
            .ok_or_else(|| {
                MantraError::Validation(format!(
                    "the reduction request names experiment {id}, which the protocol does not \
                     declare"
                ))
            })
    };
    for row in &request.qois {
        if split_of(&row.experiment)? != Split::Calibration {
            return Err(MantraError::Validation(format!(
                "design QoI {} {} at {} is on a validation experiment: the design QoIs are the \
                 protocol's calibration split",
                row.experiment, row.endpoint, row.time
            )));
        }
    }
    for row in &request.validation {
        if split_of(&row.experiment)? != Split::Validation {
            return Err(MantraError::Validation(format!(
                "validation QoI {} {} at {} is on a calibration experiment: held-out QoIs are \
                 the protocol's validation split",
                row.experiment, row.endpoint, row.time
            )));
        }
    }
    Ok(())
}

/// Refuses what the reduction's geometry is not defined for, by name.
pub(crate) fn refuse_unsupported(package: &ModelPackage) -> Result<()> {
    let model = &package.scientific_model;
    if !model.random_effects.is_empty() {
        return Err(MantraError::Validation(
            "the model declares random effects (IIV, IOV or grouped effects): a reduction traces \
             deterministic structural predictions, and a population law has a different \
             geometry (docs/model-reduction.md)"
                .into(),
        ));
    }
    if model.population_mixture.is_some() || model.gauss_hermite_cohort.is_some() {
        return Err(MantraError::Validation(
            "the model declares a population mixture: a reduction traces one deterministic \
             prediction map (docs/model-reduction.md)"
                .into(),
        ));
    }
    Ok(())
}

pub(crate) fn design_keys(request: &ReductionRequest) -> Vec<QoiKey> {
    request
        .qois
        .iter()
        .map(|row| QoiKey {
            experiment: row.experiment.clone(),
            endpoint: row.endpoint.clone(),
            time: row.time,
            scale: row.scale,
        })
        .collect()
}

/// Traces both branches of the weakest direction.
pub fn trace(
    package: &ModelPackage,
    protocol: &QspProtocol,
    request: &ReductionRequest,
    inputs: ReductionInputs,
    policy: &RuntimePolicy,
) -> Result<ReductionTrace> {
    policy.validate()?;
    request.validate()?;
    refuse_unsupported(package)?;
    check_splits(protocol, request)?;
    let model = QoiModel::compile(
        package,
        protocol,
        request.held.as_ref(),
        design_keys(request),
    )?;
    let p = model.compiled.plan.fixed_parameter_ids.len();
    if p == 0 {
        return Err(MantraError::Validation(
            "every parameter is held: there is no free coordinate to trace".into(),
        ));
    }
    let solver = policy.generic_ode_solver;
    mantra_exec::scope(policy.num_threads, || {
        trace_compiled(package, &model, request, inputs, solver)
    })?
}

fn trace_compiled(
    package: &ModelPackage,
    model: &QoiModel,
    request: &ReductionRequest,
    inputs: ReductionInputs,
    solver: GenericOdeSolverPolicy,
) -> Result<ReductionTrace> {
    let plan = &model.compiled.plan;
    let anchor = model.anchor();
    let at_anchor = model
        .evaluate(&anchor, Order::Jacobian, solver)?
        .complete()
        .map_err(|error| {
            MantraError::Validation(format!("the anchor's QoIs cannot be evaluated: {error}"))
        })?;
    let units: Vec<String> = plan
        .fixed_parameter_ids
        .iter()
        .map(|id| {
            plan.model
                .parameters
                .iter()
                .find(|q| &q.id == id)
                .map_or(String::new(), |q| q.unit.symbol.clone())
        })
        .collect();
    let chart = plan
        .fixed_coordinate_labels()
        .into_iter()
        .zip(plan.fixed_parameter_values())
        .zip(&anchor)
        .zip(units)
        .map(
            |(((label, (parameter, value)), coordinate), unit)| ChartCoordinate {
                label,
                parameter,
                unit,
                anchor_value: value,
                anchor_coordinate: *coordinate,
            },
        )
        .collect();
    let qois = model
        .keys
        .iter()
        .zip(&at_anchor.values)
        .map(|(key, value)| QoiAnchor {
            experiment: key.experiment.clone(),
            endpoint: key.endpoint.clone(),
            time: key.time,
            scale: key.scale,
            anchor_prediction: value.expect("complete"),
        })
        .collect();
    let field = PredictionField {
        model,
        labels: model.labels(),
        solver,
    };
    let (spectrum, branches) = trace_branches(
        &field,
        &field,
        &request.trace,
        &anchor,
        &at_anchor.jacobian,
        &at_anchor.scaled(&model.keys),
    );
    let branches = branches.into_iter().map(|traced| traced.branch).collect();
    Ok(ReductionTrace {
        schema_version: REDUCTION_TRACE_SCHEMA.into(),
        inputs,
        model_semantic_hash: package.semantic_hash()?,
        solver: SolverProvenance {
            relative_tolerance: solver.tolerances.rtol,
            absolute_tolerance: solver.tolerances.atol,
        },
        metric: METRIC_NAME.into(),
        metric_description: METRIC_DESCRIPTION.into(),
        chart,
        qois,
        anchor: spectrum,
        branches,
        exploratory: request.validation.is_empty(),
    })
}

/// A branch with why it ended.
pub(super) struct TracedBranch {
    pub branch: Branch,
    pub stop: BranchStop,
    /// [`MetricField::take_derivative_error`] over the branch and its refined trace.
    pub derivative_error: f64,
}

/// The anchor's spectrum and both branches of its weakest resolved direction, each boundary traced
/// again through `refined` with tighter tolerances. `rows` and `start` are `field`'s at `anchor`.
pub(super) fn trace_branches<F: MetricField>(
    field: &F,
    refined: &F,
    settings: &TraceSettings,
    anchor: &[f64],
    rows: &[Vec<f64>],
    start: &F::State,
) -> (AnchorSpectrum, Vec<TracedBranch>) {
    let (values, vectors) = decompose(rows, anchor.len());
    let (smallest, direction, separation) = weakest(&values, &vectors);
    let rank_ratio = if values.first().is_some_and(|largest| *largest > 0.0) {
        smallest / values[0]
    } else {
        0.0
    };
    let refused = |outcome: BranchOutcome, stop: BranchStop, detail: String| {
        [BranchSign::Plus, BranchSign::Minus]
            .into_iter()
            .map(|sign| TracedBranch {
                branch: Branch {
                    sign,
                    outcome,
                    detail: detail.clone(),
                    length: 0.0,
                    accepted_steps: 0,
                    rejected_steps: 0,
                    acceleration_evaluations: 0,
                    point_evaluations: 0,
                    max_speed_drift: 0.0,
                    points: Vec::new(),
                    boundary: None,
                    refinement: None,
                },
                stop,
                derivative_error: 0.0,
            })
            .collect::<Vec<_>>()
    };
    let branches = if rank_ratio < settings.rank_tolerance {
        refused(
            BranchOutcome::RankDeficientAnchor,
            BranchStop::AnchorRankDeficient,
            format!(
                "the anchor's smallest singular value is {rank_ratio:.3e} of its largest, below \
                 the rank tolerance {:.3e}: a structural null direction is a question for the \
                 identifiability diagnostics (`mantra identifiability`, `mantra \
                 structural-identifiability`), not a boundary",
                settings.rank_tolerance
            ),
        )
    } else if separation.is_some_and(|s| s > settings.eigengap) {
        refused(
            BranchOutcome::UnresolvedDirection,
            BranchStop::DirectionUnresolved,
            format!(
                "the smallest singular value is {:.3} of the second smallest, above the declared \
                 eigengap {:.3}: the weakest direction is not resolved from the next",
                separation.unwrap_or(f64::NAN),
                settings.eigengap
            ),
        )
    } else {
        [BranchSign::Plus, BranchSign::Minus]
            .into_iter()
            .map(|sign| {
                let factor = if sign == BranchSign::Plus { 1.0 } else { -1.0 };
                let velocity: Vec<f64> = direction.iter().map(|u| factor * u / smallest).collect();
                let base = run_branch(field, settings, 1.0, anchor, &velocity, start, smallest);
                let mut derivative_error = field.take_derivative_error();
                let mut stop = base.stop;
                let mut branch = base.into_branch(sign, field);
                if branch.outcome == BranchOutcome::BoundaryCandidate {
                    let again = run_branch(
                        refined,
                        settings,
                        settings.refinement_factor,
                        anchor,
                        &velocity,
                        start,
                        smallest,
                    );
                    derivative_error = derivative_error.max(refined.take_derivative_error());
                    let cosine = match (&branch.boundary, again.boundary_direction()) {
                        (Some(_), Some(other)) => Some(abs_cosine(
                            &branch.points.last().expect("a point").weakest_direction,
                            &other,
                        )),
                        _ => None,
                    };
                    let agrees = again.outcome == BranchOutcome::BoundaryCandidate
                        && cosine.is_some_and(|c| c >= settings.loading_agreement);
                    if !agrees {
                        stop = BranchStop::RefinementDisagreed;
                        branch.outcome = BranchOutcome::RefinementDisagreement;
                        branch.detail = format!(
                            "the trace with tolerances {}x tighter ended {:?}{}: the boundary \
                             did not survive refinement",
                            settings.refinement_factor,
                            again.outcome,
                            cosine
                                .map_or(String::new(), |c| format!(" with loading cosine {c:.4}"))
                        );
                    }
                    branch.refinement = Some(Refinement {
                        refinement_factor: settings.refinement_factor,
                        outcome: again.outcome,
                        length: again.length,
                        accepted_steps: again.accepted_steps,
                        loading_cosine: cosine,
                    });
                }
                TracedBranch {
                    branch,
                    stop,
                    derivative_error,
                }
            })
            .collect()
    };
    let spectrum = AnchorSpectrum {
        singular_values: values,
        weakest_direction: direction,
        rank_ratio,
        separation,
    };
    (spectrum, branches)
}

/// One integration of a branch and what its stop test read.
struct BranchRun {
    outcome: BranchOutcome,
    stop: BranchStop,
    detail: String,
    length: f64,
    accepted_steps: usize,
    rejected_steps: usize,
    acceleration_evaluations: usize,
    point_evaluations: usize,
    max_speed_drift: f64,
    points: Vec<TracePoint>,
    boundary: Option<BoundaryEvidence>,
}

impl BranchRun {
    fn boundary_direction(&self) -> Option<Vec<f64>> {
        self.boundary
            .as_ref()
            .and_then(|_| self.points.last().map(|p| p.weakest_direction.clone()))
    }

    fn into_branch<F: MetricField>(self, sign: BranchSign, field: &F) -> Branch {
        let boundary = self.boundary.map(|mut evidence| {
            // Natural values at the boundary point, by the plan's own chart.
            if let Some(point) = self.points.last() {
                if let Some(values) = field.natural_values(&point.coordinates) {
                    for (load, value) in evidence.loads.iter_mut().zip(values) {
                        load.value = value;
                    }
                }
            }
            evidence
        });
        Branch {
            sign,
            outcome: self.outcome,
            detail: self.detail,
            length: self.length,
            accepted_steps: self.accepted_steps,
            rejected_steps: self.rejected_steps,
            acceleration_evaluations: self.acceleration_evaluations,
            point_evaluations: self.point_evaluations,
            max_speed_drift: self.max_speed_drift,
            points: self.points,
            boundary,
            refinement: None,
        }
    }
}

enum Stop {
    Boundary(BoundaryEvidence),
    Box(String),
    ChartLimit(String),
    Resolution(String),
    Drift(String),
    Failure(String),
}

fn run_branch<F: MetricField>(
    field: &F,
    settings: &TraceSettings,
    refinement: f64,
    anchor: &[f64],
    velocity: &[f64],
    start: &F::State,
    anchor_smallest: f64,
) -> BranchRun {
    let p = anchor.len();
    let labels = field.labels();
    let config = SecondOrderPathConfig {
        max_time: settings.max_time,
        initial_step: settings.initial_step,
        relative_tolerance: settings.relative_tolerance / refinement,
        absolute_tolerance: settings.absolute_tolerance / refinement,
        max_steps: settings.max_steps,
        min_step: settings.min_step / refinement,
    };
    let rank_tolerance = settings.rank_tolerance;
    let acceleration = |c: &[f64], v: &[f64]| field.acceleration(c, v, rank_tolerance);
    let mut points: Vec<TracePoint> = Vec::new();
    let mut states: Vec<F::State> = Vec::new();
    let mut stop: Option<Stop> = None;
    let mut drift: f64 = 0.0;
    let mut point_evaluations = 0usize;
    let rule = &settings.boundary;
    let mut stop_test = |sample: &mantra_manifolds::PathSample| -> Option<String> {
        point_evaluations += 1;
        let (rows, state) = match field.at(&sample.coordinates) {
            Ok(at) => at,
            Err(error) => {
                stop = Some(Stop::Failure(format!(
                    "the QoIs could not be evaluated at an accepted point: {error}"
                )));
                return Some("failure".into());
            }
        };
        let (values, vectors) = decompose(&rows, p);
        let (smallest, direction, separation) = weakest(&values, &vectors);
        let jv: f64 = rows
            .iter()
            .map(|row| {
                row.iter()
                    .zip(&sample.velocity)
                    .map(|(a, b)| a * b)
                    .sum::<f64>()
                    .powi(2)
            })
            .sum();
        drift = drift.max((jv - 1.0).abs());
        let displacement = field.distance(&state, start);
        points.push(TracePoint {
            time: sample.time,
            coordinates: sample.coordinates.clone(),
            velocity: sample.velocity.clone(),
            singular_values: values.clone(),
            weakest_direction: direction.clone(),
            displacement,
        });
        states.push(state);
        if let Some(k) = sample
            .coordinates
            .iter()
            .zip(anchor)
            .position(|(c, a)| (c - a).abs() > settings.box_radius)
        {
            stop = Some(Stop::Box(format!(
                "coordinate {} left the box of {} chart units at affine time {:.6}",
                labels[k], settings.box_radius, sample.time
            )));
            return Some("box".into());
        }
        if let Some(limit) = field.chart_limit(&sample.coordinates) {
            stop = Some(Stop::ChartLimit(format!(
                "{limit} at affine time {:.6}",
                sample.time
            )));
            return Some("chart limit".into());
        }
        if drift > field.max_speed_drift() {
            stop = Some(Stop::Drift(format!(
                "the metric speed drifted by {drift:.3e}, past its bound {:.3e}, at affine time \
                 {:.6}",
                field.max_speed_drift(),
                sample.time
            )));
            return Some("drift".into());
        }
        if smallest < rank_tolerance * values[0] {
            stop = Some(Stop::Resolution(format!(
                "the smallest singular value fell to {:.3e} of the largest, below the rank \
                 tolerance, at affine time {:.6} before the boundary rule held",
                smallest / values[0],
                sample.time
            )));
            return Some("resolution".into());
        }
        let decline = smallest / anchor_smallest;
        let k = points.len() - 1;
        if k >= rule.window
            && decline <= rule.singular_value_decline
            && separation.is_none_or(|s| s <= rule.separation)
        {
            let earlier = k - rule.window;
            let motion = field.distance(&states[k], &states[earlier]);
            let cosine = abs_cosine(&direction, &points[earlier].weakest_direction);
            if motion <= rule.plateau_tolerance
                && cosine >= rule.loading_stability
                && field.approaches_limit(&points)
            {
                let speed = norm(&sample.velocity);
                let loads = (0..p)
                    .map(|j| CoordinateLoad {
                        label: labels[j].clone(),
                        velocity_load: sample.velocity[j] / speed,
                        weakest_load: direction[j],
                        coordinate_change: sample.coordinates[j] - anchor[j],
                        value: f64::NAN,
                    })
                    .collect();
                stop = Some(Stop::Boundary(BoundaryEvidence {
                    time: sample.time,
                    singular_value_decline: decline,
                    separation,
                    plateau_motion: motion,
                    loading_cosine: cosine,
                    loads,
                }));
                return Some("boundary".into());
            }
        }
        None
    };
    let path =
        integrate_second_order_path(anchor, velocity, &config, &acceleration, &mut stop_test);
    let mut run = BranchRun {
        outcome: BranchOutcome::NoBoundaryWithinBudget,
        stop: BranchStop::EvaluationRefused,
        detail: String::new(),
        length: 0.0,
        accepted_steps: 0,
        rejected_steps: 0,
        acceleration_evaluations: 0,
        point_evaluations,
        max_speed_drift: drift,
        points,
        boundary: None,
    };
    let path = match path {
        Ok(path) => path,
        Err(error) => {
            run.outcome = BranchOutcome::SolverOrDerivativeFailure;
            run.detail = error.to_string();
            return run;
        }
    };
    run.length = path.achieved_time;
    run.accepted_steps = path.accepted_steps;
    run.rejected_steps = path.rejected_steps;
    run.acceleration_evaluations = path.acceleration_evaluations;
    let failed = BranchOutcome::SolverOrDerivativeFailure;
    let (outcome, stop, detail) = match (path.termination, stop) {
        (SecondOrderTermination::Stopped { .. }, Some(Stop::Boundary(evidence))) => {
            let detail = format!(
                "the boundary rule held at affine time {:.6}: smallest singular value {:.3e} of \
                 its anchor value",
                evidence.time, evidence.singular_value_decline
            );
            run.boundary = Some(evidence);
            (
                BranchOutcome::BoundaryCandidate,
                BranchStop::BoundaryRule,
                detail,
            )
        }
        (SecondOrderTermination::Stopped { .. }, Some(Stop::Box(detail))) => (
            BranchOutcome::ParameterBoxHit,
            BranchStop::ParameterBox,
            detail,
        ),
        (SecondOrderTermination::Stopped { .. }, Some(Stop::ChartLimit(detail))) => (
            BranchOutcome::ParameterBoxHit,
            BranchStop::CovariancePivotFloor,
            detail,
        ),
        (SecondOrderTermination::Stopped { .. }, Some(Stop::Resolution(detail))) => {
            (failed, BranchStop::SensitivityCollapse, detail)
        }
        (SecondOrderTermination::Stopped { .. }, Some(Stop::Drift(detail))) => {
            (failed, BranchStop::SpeedDrift, detail)
        }
        (SecondOrderTermination::Stopped { .. }, Some(Stop::Failure(detail))) => {
            (failed, BranchStop::EvaluationRefused, detail)
        }
        (SecondOrderTermination::Stopped { reason, .. }, None) => {
            (failed, BranchStop::EvaluationRefused, reason)
        }
        (SecondOrderTermination::Completed, _) => (
            BranchOutcome::NoBoundaryWithinBudget,
            BranchStop::AffineTimeBudget,
            format!(
                "the affine-time budget {} was reached with no boundary",
                settings.max_time
            ),
        ),
        (SecondOrderTermination::StepLimit { time }, _) => (
            BranchOutcome::NoBoundaryWithinBudget,
            BranchStop::StepBudget,
            format!(
                "the step budget {} was reached at affine time {time:.6} with no boundary",
                settings.max_steps
            ),
        ),
        (SecondOrderTermination::AccelerationFailure { time, message, .. }, _) => (
            failed,
            field.refusal().unwrap_or(BranchStop::EvaluationRefused),
            format!("the geodesic's acceleration failed at affine time {time:.6}: {message}"),
        ),
        (SecondOrderTermination::NonFiniteState { time }, _) => (
            failed,
            BranchStop::NonFiniteState,
            format!("the geodesic's state was not finite at affine time {time:.6}"),
        ),
        (SecondOrderTermination::StepUnderflow { time, step }, _) => (
            failed,
            BranchStop::StepUnderflow,
            format!(
                "the integrator needed a step of {step:.3e} at affine time {time:.6}, below the \
                 smallest declared, before the boundary rule held"
            ),
        ),
    };
    run.outcome = outcome;
    run.stop = stop;
    run.detail = detail;
    run
}
